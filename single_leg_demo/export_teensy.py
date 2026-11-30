"""Export a trained policy for the Teensy: a C header with every number, plus C code
that runs it, checked against the Python policy.  The firmware contract is TEENSY.md.

    python -m single_leg_demo.export_teensy logs/single_leg_demo/RUN/model_498.pt --out firmware/policy

Writes OUT/policy_params.h (weights, input averages/spreads, leg constants),
OUT/policy.h + OUT/policy.c (policy_act(): 120 inputs -> 4 actions), and
checks the C code against PyTorch on observations recorded from the
simulator (compiled with gcc on this machine).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from single_leg_demo.evaluate import load_policy, saved_env_settings
from single_leg_demo.models import OBS_CLIP
from single_leg_demo.rig_env import RigConfig, SingleLegRigEnv

EPS = 0.01          # rsl-rl EmpiricalNormalization: (x - mean) / (std + 0.01)

POLICY_H = """\
/* Policy for the Gradus single leg: 120 inputs -> 4 servo actions.  See TEENSY.md. */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
#include "policy_params.h"

/* obs: POLICY_N_IN floats, the last POLICY_HISTORY frames oldest first (TEENSY.md).
   act: POLICY_N_OUT floats written, each clipped to [-1, 1]. */
void policy_act(const float *obs, float *act);

#ifdef __cplusplus
}
#endif
"""

POLICY_C = """\
/* Runs the exported MLP exactly as training did: normalize with the training
   statistics, clip to +-POLICY_OBS_CLIP, then Linear-ELU-Linear-ELU-Linear. */
#include <math.h>
#include "policy.h"

static void dense(const float *w, const float *b, const float *x, float *y, int n_in, int n_out, int elu) {
    for (int o = 0; o < n_out; o++) {
        const float *row = w + (long)o * n_in;
        float s = b[o];
        for (int i = 0; i < n_in; i++) s += row[i] * x[i];
        y[o] = (elu && s < 0.0f) ? expm1f(s) : s;
    }
}

void policy_act(const float *obs, float *act) {
    static float x[POLICY_N_IN], h1[POLICY_N_HIDDEN], h2[POLICY_N_HIDDEN];
    for (int i = 0; i < POLICY_N_IN; i++) {
        float v = (obs[i] - POLICY_OBS_MEAN[i]) / (POLICY_OBS_STD[i] + POLICY_OBS_EPS);
        x[i] = v > POLICY_OBS_CLIP ? POLICY_OBS_CLIP : (v < -POLICY_OBS_CLIP ? -POLICY_OBS_CLIP : v);
    }
    dense(POLICY_W0, POLICY_B0, x, h1, POLICY_N_IN, POLICY_N_HIDDEN, 1);
    dense(POLICY_W1, POLICY_B1, h1, h2, POLICY_N_HIDDEN, POLICY_N_HIDDEN, 1);
    dense(POLICY_W2, POLICY_B2, h2, act, POLICY_N_HIDDEN, POLICY_N_OUT, 0);
    for (int o = 0; o < POLICY_N_OUT; o++) act[o] = act[o] > 1.0f ? 1.0f : (act[o] < -1.0f ? -1.0f : act[o]);
}
"""

TEST_C = """\
#include <stdio.h>
#include "policy.h"
int main(void) {
    float obs[POLICY_N_IN], act[POLICY_N_OUT];
    while (1) {
        for (int i = 0; i < POLICY_N_IN; i++) if (scanf("%f", &obs[i]) != 1) return 0;
        policy_act(obs, act);
        for (int o = 0; o < POLICY_N_OUT; o++) printf("%.7g ", act[o]);
        printf("\\n");
    }
}
"""


def arr(name: str, a: np.ndarray, per_line: int = 8) -> str:
    flat = np.asarray(a, dtype=np.float32).ravel()
    body = ",\n".join("  " + ", ".join(f"{v:.9g}f" for v in flat[i:i + per_line])
                      for i in range(0, len(flat), per_line))
    return f"static const float {name}[{len(flat)}] POLICY_FLASH = {{\n{body}\n}};\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt", type=Path)
    p.add_argument("--out", type=Path, default=Path("firmware/policy"))
    p.add_argument("--check-steps", type=int, default=300, help="simulated steps to compare C vs PyTorch on")
    args = p.parse_args()

    settings = saved_env_settings(args.ckpt)
    run_cfg = json.loads((args.ckpt.parent / "config.json").read_text())["environment"]
    cfg = RigConfig(**{**run_cfg, **settings, "num_envs": 1, "num_threads": 1, "dr_enabled": True,
                       "episode_steps": args.check_steps + 5})
    env = SingleLegRigEnv(cfg)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].numpy().ravel()
    std = sd["obs_normalizer._std"].numpy().ravel()
    W = [sd[f"mlp.{i}.weight"].numpy() for i in (0, 2, 4)]
    B = [sd[f"mlp.{i}.bias"].numpy() for i in (0, 2, 4)]
    n_in, n_hidden, n_out = W[0].shape[1], W[0].shape[0], W[2].shape[0]
    assert n_in == env.num_obs and n_out == env.num_actions, (n_in, env.num_obs, n_out, env.num_actions)

    # leg constants the firmware needs, per servo (both cables of a spool share them)
    sc = env.servo_cables if env.servo_cables is not None else np.arange(env.n_servo)[:, None]
    stroke = env.stroke[sc].mean(axis=1)                      # m of cable over the 0..1 pull range
    pull_bias = env.pull_bias_nominal[sc].mean(axis=1)         # pull with the cable just taut, leg straight
    stroke_deg = np.degrees(stroke / cfg.spool_radius)         # spool turn over the 0..1 pull range
    frame = env.hw_frame

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    head = [
        "/* Exported policy: generated by single_leg_demo/export_teensy.py - do not edit.",
        f"   checkpoint: {args.ckpt}",
        f"   leg: servo_layout={cfg.servo_layout} leg_yaw_deg={cfg.leg_yaw_deg} imu_obs={cfg.imu_obs} "
        f"servo_load_obs={cfg.servo_load_obs}",
        "   The firmware contract (input order, units, calibration) is single_leg_demo/TEENSY.md. */",
        "#pragma once",
        "#if defined(__arm__) && defined(TEENSYDUINO)",
        "#include <Arduino.h>",
        "#define POLICY_FLASH PROGMEM",
        "#else",
        "#define POLICY_FLASH",
        "#endif",
        "",
        f"#define POLICY_N_IN {n_in}            /* POLICY_HISTORY frames x POLICY_FRAME values */",
        f"#define POLICY_FRAME {frame}",
        f"#define POLICY_HISTORY {n_in // frame}",
        f"#define POLICY_N_HIDDEN {n_hidden}",
        f"#define POLICY_N_OUT {n_out}            /* servos: inner +X, inner -X, outer +X, outer -X */",
        f"#define POLICY_OBS_EPS {EPS}f",
        f"#define POLICY_OBS_CLIP {OBS_CLIP}f",
        "",
        "/* Inputs (TEENSY.md) */",
        f"#define POLICY_CMD_SCALE {cfg.obs_cmd_scale}f   /* commanded speed input = m/s / this */",
        "",
        "/* Actions -> servo targets (TEENSY.md) */",
        f"#define POLICY_RESIDUAL_SCALE {cfg.residual_scale}f   /* pull = pull_bias + this * action */",
        f"#define POLICY_TARGET_SMOOTHING 0.5f   /* sent = 0.5 * previous sent + 0.5 * new target */",
        f"#define POLICY_DT_S {cfg.control_dt}f",
        f"#define POLICY_SPOOL_RADIUS_M {cfg.spool_radius}f",
        "static const float POLICY_PULL_BIAS[POLICY_N_OUT] = {"
        + ", ".join(f"{v:.6f}f" for v in pull_bias) + "};   /* pull fraction: cable just taut, leg straight */",
        "static const float POLICY_STROKE_M[POLICY_N_OUT] = {"
        + ", ".join(f"{v:.6f}f" for v in stroke) + "};    /* cable over pull 0..1 */",
        "static const float POLICY_STROKE_DEG[POLICY_N_OUT] = {"
        + ", ".join(f"{v:.3f}f" for v in stroke_deg) + "};  /* spool turn over pull 0..1 */",
        "",
        arr("POLICY_OBS_MEAN", mean), arr("POLICY_OBS_STD", std),
        arr("POLICY_W0", W[0]), arr("POLICY_B0", B[0]),
        arr("POLICY_W1", W[1]), arr("POLICY_B1", B[1]),
        arr("POLICY_W2", W[2]), arr("POLICY_B2", B[2]),
    ]
    (out / "policy_params.h").write_text("\n".join(head))
    (out / "policy.h").write_text(POLICY_H)
    (out / "policy.c").write_text(POLICY_C)

    # --- check: C (gcc, float32) against PyTorch on real simulated observations
    policy = load_policy(env, args.ckpt)
    env.reset()
    obs_list, act_ref = [], []
    obs = env.get_observations()
    for _ in range(args.check_steps):
        with torch.no_grad():
            a = policy(obs)
        obs_list.append(obs["policy"][0].numpy().copy())
        act_ref.append(np.clip(a[0].numpy(), -1, 1))
        obs, _, done, _ = env.step(a, auto_reset=True)
    env.close()
    if shutil.which("gcc") is None:
        print("* gcc not found: C code not checked")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "test.c").write_text(TEST_C)
        exe = tmp / "test"
        subprocess.run(["gcc", "-O2", "-std=c99", "-I", str(out), str(tmp / "test.c"), str(out / "policy.c"),
                        "-lm", "-o", str(exe)], check=True)
        stdin = "\n".join(" ".join(f"{v:.9g}" for v in o) for o in obs_list) + "\n"
        res = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True, check=True).stdout
    act_c = np.array([[float(v) for v in line.split()] for line in res.strip().splitlines()])
    diff = np.abs(act_c - np.array(act_ref)).max()
    size_kb = sum(w.size + b.size for w, b in zip(W, B)) * 4 / 1024 + (mean.size + std.size) * 4 / 1024
    print(f"* wrote {out}/policy_params.h, policy.h, policy.c ({size_kb:.0f} KB of parameters)")
    print(f"* C vs PyTorch on {len(obs_list)} simulated steps (randomized physics): "
          f"max action difference {diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("C output does not match PyTorch")


if __name__ == "__main__":
    main()
