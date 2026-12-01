"""Compare policies on the same robots: speed tracking, gait and hardware load.

    python -m single_leg_demo.reward_check.compare \\
        v5="logs/single_leg_demo/v5_s*/model_298.pt" s4="logs/single_leg_demo/s4_s*/model_298.pt"

Each LABEL=PATTERN is one row: every checkpoint the pattern matches (e.g. the
seeds of one experiment), averaged.  Every checkpoint drives the same robots:
nominal physics, and --robots randomized robots drawn from the same seed with
the current RigConfig ranges, half starting each way.  All robots of one
checkpoint run in one batched env, so it is several times faster than
passes.py (which runs one robot at a time).

Per pass (the stretch between command reversals; the first pass, which starts
from rest, is skipped) it measures:

  dist      distance moved / distance asked (1.0 = target speed; above = too fast)
  ±20%      share of passes within 20 % of the target speed (main tracking number)
  err       mean |dist - 1|
  slow/fast share of passes below 0.6 / above 1.4 of the target
  still     share of time the carriage moves < 1 cm/s; wrong: moving backward
  lifts     foot rises above 1 cm, per pass (~0 = dragging the foot)
  limit     share of steps with a cable at >= 95 % of its servo's force limit
  footN     mean per-step peak floor force on the foot (N)
  fail      episodes ended early, with the reason (foot high, bend, rail end, other)
  seeds     dist on randomized robots, per checkpoint (spread between seeds)

--csv writes one row per pass for your own analysis.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import io
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from single_leg_demo.evaluate import load_policy, saved_env_settings
from single_leg_demo.rig_env import FOOT_RADIUS, RigConfig, SingleLegRigEnv, _bend_angle

STILL = 0.01    # m/s
LIFT = 0.01     # m


def run(ckpt: Path, n: int, dr: bool, cmd: float, period: float, steps: int, rail: float,
        seed: int, threads: int) -> tuple[list[dict], list[str]]:
    """Run n robots (half starting each way) for `steps` control steps.
    Returns one dict per pass (first pass skipped) and the failure reason per robot."""
    settings = saved_env_settings(ckpt)
    settings.update(rail_friction=rail, cmd_ramp=0.3)
    env = SingleLegRigEnv(RigConfig(num_envs=n, num_threads=threads, episode_steps=steps + 5,
                                    cmd_min=cmd, cmd_max=cmd, cmd_period=period, cmd_period_jitter=0.0,
                                    cmd_resample=False, reset_noise=0.0, seed=seed, dr_enabled=dr,
                                    **settings))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            policy = load_policy(env, ckpt)
        env.reset()
        for i in range(n):
            env.cmd_sign0[i] = 1.0 if i % 2 == 0 else -1.0
            env.cmd_mag[i] = cmd
            env.cmd_period[i] = period
            env.cmd[i] = 0.0
            env._set_cmd(i)
            env._push_obs(i, fresh=True)
        obs = env.get_observations()
        alive = np.ones(n, bool)
        why = [""] * n
        T = np.full(n, steps)
        x, v, c, fz, lim, ff = (np.zeros((steps, n)) for _ in range(6))
        rail_half, bend_limit = env.cfg["rail_half"], env.cfg["bend_limit"]
        for t in range(steps):
            with torch.no_grad():
                act = policy(obs)
            obs, _, done, extras = env.step(act, auto_reset=False)
            ds = env.datas
            x[t] = [d.qpos[env.slide_qadr] for d in ds]
            v[t] = [d.qvel[0] for d in ds]
            c[t] = env.cmd_raw
            fz[t] = [d.site_xpos[env.tip_id][2] - FOOT_RADIUS for d in ds]
            limit = np.array([-m.actuator_forcerange[:, 0] for m in env.models])
            lim[t] = (env.peak_tension >= 0.95 * limit).any(axis=1)
            ff[t] = env.peak_foot_force
            ended = done.numpy().astype(bool) & alive
            timeout = extras["time_outs"].numpy().astype(bool)
            for i in np.flatnonzero(ended):
                alive[i] = False
                T[i] = t + 1
                if not timeout[i]:
                    d = ds[i]
                    bend = _bend_angle(np.stack([d.qpos[a:a + 4] for a in env.ball_qadr])).max()
                    why[i] = ("foot high" if fz[t, i] + FOOT_RADIUS > env.cfg["foot_lift_limit"]
                              else "bend" if bend > bend_limit
                              else "rail end" if abs(x[t, i]) > 0.98 * rail_half else "other")
            if not alive.any():
                break
    finally:
        env.close()
    passes = []
    for i in range(n):
        cs = c[:T[i], i]
        cut = np.r_[0, np.flatnonzero(np.diff(np.sign(cs))) + 1, T[i]]
        for k, (a, b) in enumerate(zip(cut[:-1], cut[1:])):
            if k == 0 or b - a < 25:
                continue
            sgn = np.sign(cs[a])
            vv = v[a:b, i] * sgn
            passes.append(dict(
                robot=i, pass_=k,
                dist=(x[b - 1, i] - x[a, i]) * sgn / (abs(cs[a]) * (b - a) * env.dt),
                still=float(np.mean(np.abs(vv) <= STILL)), wrong=float(np.mean(vv < -STILL)),
                lifts=int(np.sum(np.diff((fz[a:b, i] > LIFT).astype(int)) == 1)),
                limit=float(lim[a:b, i].mean()), footN=float(ff[a:b, i].mean())))
    return passes, why


def summary(passes: list[dict]) -> dict:
    d = np.array([p["dist"] for p in passes])
    out = {"dist": d.mean(), "within": np.mean(np.abs(d - 1) < 0.2), "err": np.abs(d - 1).mean(),
           "slow": np.mean(d < 0.6), "fast": np.mean(d > 1.4)}
    for k in ("still", "wrong", "lifts", "limit", "footN"):
        out[k] = float(np.mean([p[k] for p in passes]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="+", metavar="LABEL=PATTERN",
                   help="row label and checkpoint glob(s), comma-separated")
    p.add_argument("--robots", type=int, default=64, help="randomized robots (0 = nominal only)")
    p.add_argument("--cmd", type=float, default=0.065, help="target speed, m/s")
    p.add_argument("--period", type=float, default=4.0, help="s per pass")
    p.add_argument("--steps", type=int, default=600, help="control steps per robot (20 ms each)")
    p.add_argument("--rail-friction", type=float, default=3.0, help="N")
    p.add_argument("--seed", type=int, default=777, help="draws the randomized robots")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--csv", type=Path, help="write one row per pass here")
    args = p.parse_args()

    conditions = [("nominal", False, 2)] + ([("randomized", True, args.robots)] if args.robots else [])
    table = {cond: [] for cond, _, _ in conditions}
    rows = []
    for spec in args.groups:
        if "=" not in spec:
            raise SystemExit(f"expected LABEL=PATTERN, got {spec!r}")
        label, patterns = spec.split("=", 1)
        ckpts = sorted({Path(f) for pat in patterns.split(",") for f in glob.glob(pat)})
        if not ckpts:
            raise SystemExit(f"{label}: no checkpoint matches {patterns!r}")
        for cond, dr, n in conditions:
            allp, fails, per_seed = [], Counter(), []
            for ck in ckpts:
                ps, why = run(ck, n, dr, args.cmd, args.period, args.steps, args.rail_friction,
                              args.seed, args.threads)
                allp += ps
                fails.update(w for w in why if w)
                per_seed.append(summary(ps)["dist"])
                rows += [dict(label=label, condition=cond, ckpt=str(ck), **q) for q in ps]
            table[cond].append((label, len(ckpts), n * len(ckpts), summary(allp), fails, per_seed))
            print(f"* {label} {cond}: {len(ckpts)} checkpoint(s) done", flush=True)

    for cond, _, _ in conditions:
        print(f"\n{cond} (target {args.cmd} m/s, rail {args.rail_friction} N, {args.period} s passes)")
        print(f"{'policy':16s} {'ckpts':>5s} {'dist':>5s} {'±20%':>5s} {'err':>5s} {'slow':>5s} {'fast':>5s} "
              f"{'still':>6s} {'wrong':>6s} {'lifts':>5s} {'limit':>6s} {'footN':>6s} {'fail':>9s}  seeds / reasons")
        for label, k, runs, s, fails, per_seed in table[cond]:
            extra = " ".join(f"{d:.2f}" for d in per_seed) if cond == "randomized" and k > 1 else ""
            if fails:
                extra += ("  " if extra else "") + ", ".join(f"{w} {m}" for w, m in fails.items())
            print(f"{label:16s} {k:5d} {s['dist']:5.2f} {s['within']:5.0%} {s['err']:5.2f} {s['slow']:5.0%} "
                  f"{s['fast']:5.0%} {s['still']:6.0%} {s['wrong']:6.0%} {s['lifts']:5.1f} {s['limit']:6.0%} "
                  f"{s['footN']:6.0f} {sum(fails.values()):4d}/{runs:<4d}  {extra}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n* {len(rows)} passes -> {args.csv}")


if __name__ == "__main__":
    main()
