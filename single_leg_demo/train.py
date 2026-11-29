"""PPO training for the demo leg on the one-dimensional sliding rig.

Example::

    python -m single_leg_demo.train --num-envs 64 --iterations 1500

The command is a velocity that flips sign every ``cmd_period`` seconds, so the
policy learns to pump the rail back and forth instead of walking in one
direction.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from single_leg_demo import rewards
from single_leg_demo.clone import install_clone_kl
from single_leg_demo.rig_env import RigConfig, SingleLegRigEnv


def training_config(name: str, steps: int) -> dict:
    return {
        "algorithm": {
            "class_name": "genesis_leg.runner:LegPPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 3e-4,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 4,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 0.5,
        },
        "actor": {
            "class_name": "single_leg_demo.models:ClippedMLPModel",   # clips normalized inputs
            "hidden_dims": [256, 256],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "single_leg_demo.models:ClippedMLPModel",   # clips normalized inputs
            "hidden_dims": [256, 256],
            "activation": "elu",
            "obs_normalization": True,
        },
        # actor: hardware-measurable state; critic: full simulator state (training only)
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "num_steps_per_env": steps,
        "save_interval": 50,
        "run_name": name,
        "logger": "tensorboard",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--steps-per-env", type=int, default=24)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--episode-steps", type=int, default=400)
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--resume", type=Path, default=None,
                   help="continue from a checkpoint; --iterations is additional")
    p.add_argument("--actor-freeze", type=int, default=0,
                   help="with --resume: train only the critic for this many iterations first")
    p.add_argument("--warmup", type=int, default=50,
                   help="iterations at a reduced command before the full range")

    p.add_argument("--entropy-coef", type=float, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--std", type=float, default=None,
                   help="freeze the policy action std at this value")
    p.add_argument("--residual-scale", type=float, default=None)
    p.add_argument("--cmd-min", type=float, default=None)
    p.add_argument("--cmd-max", type=float, default=None)
    p.add_argument("--cmd-period", type=float, default=None)
    p.add_argument("--vel-weight", type=float, default=None)
    p.add_argument("--vel-sigma", type=float, default=None)
    p.add_argument("--vel-l2-weight", type=float, default=None)
    p.add_argument("--progress-weight", type=float, default=None)
    p.add_argument("--action-l2-weight", type=float, default=None)
    p.add_argument("--reset-noise", type=float, default=None)
    p.add_argument("--bend-limit", type=float, default=None)
    p.add_argument("--reward", choices=sorted(rewards.PRESETS), default=rewards.DEFAULT_PRESET,
                   help="reward preset (rewards.py): v1 = the original reward; "
                        "v2 = ramped command + smoothness/damage costs with a curriculum; "
                        "v3 = v2 + free bands so the foot may lift and swing around the side; "
                        "v4 = v3 + speed averaged over ~one stride; "
                        "v5 = v4 + a cost for idling (bursts then pauses) (default)")
    p.add_argument("--kl-clone", type=float, default=0.0, metavar="BETA",
                   help="with --resume from a clone (clone.py): add BETA * KL(clone || policy) "
                        "to the PPO loss so fine-tuning cannot drift far from the clone")
    p.add_argument("--kl-half-life", type=float, default=300.0,
                   help="iterations for the KL weight to halve (0 = constant)")
    p.add_argument("--kl-floor", type=float, default=0.0,
                   help="the KL weight never decays below this")
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                   help="set any RigConfig field, e.g. --set accel_weight=1.0 "
                        "(repeatable; applied after --reward and the flags below)")
    p.add_argument("--vel-avg-tau", type=float, default=None, help="s; 0 = instantaneous speed")
    p.add_argument("--lat-free", type=float, default=None)
    p.add_argument("--foot-free", type=float, default=None)
    p.add_argument("--rail-friction", type=float, default=None, help="N; default keeps rig.xml")
    p.add_argument("--cmd-ramp", type=float, default=None, help="m/s^2; 0 = step command")
    p.add_argument("--rate-weight", type=float, default=None)
    p.add_argument("--accel-weight", type=float, default=None)
    p.add_argument("--shock-weight", type=float, default=None)
    p.add_argument("--tension-limit-weight", type=float, default=None)
    p.add_argument("--bend-limit-weight", type=float, default=None)
    p.add_argument("--impact-weight", type=float, default=None)
    p.add_argument("--slip-weight", type=float, default=None)
    p.add_argument("--curriculum-k0", type=float, default=None, help="1 = no curriculum")
    p.add_argument("--obs-mode", choices=("hardware", "full"), default=None,
                   help="actor observation: hardware sensors (default) or full sim state")
    p.add_argument("--obs-history", type=int, default=None,
                   help="hardware steps stacked for the actor (default 8)")
    p.add_argument("--dr", action="store_true",
                   help="domain randomization (see domain_randomization.md)")
    p.add_argument("--dr-ramp", type=int, default=300,
                   help="iterations to widen randomization from nominal to full (0 = full at once)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment", default="", metavar="NAME",
                   help="a named setup from single_leg_demo/experiments, e.g. aligned_leg/v5 "
                        "(list them: python -m single_leg_demo.experiments)")
    p.add_argument("--wandb", default="", metavar="PROJECT",
                   help="also log to Weights & Biases (needs `wandb login`), e.g. --wandb single-leg")
    p.add_argument("--wandb-entity", default="gradus-rl", help="W&B team or user (default: the team)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    exp, modified = None, []
    if args.experiment:
        from single_leg_demo import experiments
        exp = experiments.load(args.experiment)
        modified = [f"train_cpu.{k}" for k in experiments.apply_train(args, p, exp, "train_cpu")]
        # anything else given on the command line changes the setup: recorded, not hidden
        defaults = vars(p.parse_args([]))
        env_flags = [k for k in ("residual_scale", "cmd_min", "cmd_max", "cmd_period", "vel_weight",
                                 "vel_sigma", "vel_l2_weight", "progress_weight", "action_l2_weight",
                                 "reset_noise", "bend_limit", "cmd_ramp", "rate_weight", "accel_weight",
                                 "shock_weight", "tension_limit_weight", "bend_limit_weight",
                                 "impact_weight", "slip_weight", "curriculum_k0", "lat_free", "foot_free",
                                 "rail_friction", "vel_avg_tau", "obs_mode", "obs_history")
                     if getattr(args, k) is not None]
        modified += env_flags + [f"set {s}" for s in args.set]
        modified += [k for k in ("reward", "dr") if getattr(args, k) != defaults[k]]
    name = args.run_name or (f"{args.experiment.replace('/', '-')}_s{args.seed}" if exp
                             else time.strftime("run_%Y%m%d_%H%M%S"))
    run_dir = Path("logs/single_leg_demo") / name

    cfg = RigConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        episode_steps=args.episode_steps,
        seed=args.seed,
        curriculum_iter_steps=args.steps_per_env,
        dr_enabled=args.dr,
    )
    rewards.apply_preset(cfg, args.reward)
    if exp:
        experiments.apply_env(cfg, exp)
    for key in ("residual_scale", "cmd_min", "cmd_max", "cmd_period",
                "vel_weight", "vel_sigma", "vel_l2_weight", "progress_weight",
                "action_l2_weight", "reset_noise", "bend_limit",
                "cmd_ramp", "rate_weight", "accel_weight", "shock_weight",
                "tension_limit_weight", "bend_limit_weight", "impact_weight",
                "slip_weight", "curriculum_k0", "lat_free", "foot_free", "rail_friction",
                "vel_avg_tau", "obs_mode", "obs_history"):
        value = getattr(args, key)
        if value is not None:
            cfg.__dict__[key] = value
    rewards.apply_overrides(cfg, args.set)
    # Fixed command normaliser for the whole run; keeping it independent of
    # the per-segment sampled magnitude makes the observation well defined.
    cfg.obs_cmd_scale = cfg.cmd_max
    args.dr = cfg.dr_enabled            # the experiment may switch randomization on

    from single_leg_demo.experiments import git_info
    git = git_info()
    if git["dirty"]:
        print("* WARNING: uncommitted changes; this run cannot be reproduced from commit "
              f"{git['commit']} (recorded as dirty)")
    if modified:
        print(f"* WARNING: {args.experiment} changed on the command line: {', '.join(modified)} "
              "(recorded; consider a new experiment file instead)")

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)
    env = SingleLegRigEnv(cfg)

    train_cfg = training_config(name, args.steps_per_env)
    settings = {
        "environment": asdict(cfg),
        "training": train_cfg,
        "device": args.device,
        "experiment": ({"name": exp["name"], "chain": exp["chain"], "modified": modified}
                       if exp else None),
        "git": git,
    }
    run_dir.mkdir(parents=True, exist_ok=True)     # after the config is known to be valid
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))
    print(f"* run: {run_dir}  envs={env.num_envs} obs={env.num_obs} "
          f"({cfg.obs_mode}) critic_obs={env.num_critic_obs} dr={cfg.dr_enabled} "
          f"threads={env.num_threads} device={args.device}")

    if args.wandb:
        # rsl-rl's W&B writer logs to TensorBoard and W&B; it reads the team
        # from WANDB_USERNAME.  Start the run here so it records our settings.
        import os
        import wandb
        os.environ["WANDB_USERNAME"] = args.wandb_entity
        tags = [f"layout:{cfg.servo_layout}", f"reward:{cfg.reward_preset}", "trainer:cpu"]
        tags += (["modified"] if modified else []) + (["dirty"] if git["dirty"] else [])
        wandb.init(project=args.wandb, entity=args.wandb_entity, name=name, config=settings,
                   dir=str(run_dir), group=args.experiment or None,
                   tags=tags + ([f"exp:{args.experiment}"] if exp else []))
        train_cfg["logger"] = {"class_name": "WandbLogWriter", "project_name": args.wandb}

        class _Cfg(dict):        # rsl-rl's W&B writer calls env.cfg.to_dict()
            def to_dict(self):
                return dict(self)
        env.cfg = _Cfg(env.cfg)
    runner = OnPolicyRunner(env, train_cfg, str(run_dir), device=args.device)
    # rsl-rl closes its logger (and the W&B run) whenever learn() returns, but
    # this script calls learn() in chunks (warm-up, randomization ramp): keep
    # it open and close it once, after the final save.
    close_logger = runner.logger.stop_logging_writer
    runner.logger.stop_logging_writer = lambda: None
    open_logger = runner.logger.init_logging_writer

    def open_logger_once():              # and open it once, not again at every chunk
        open_logger()
        runner.logger.init_logging_writer = lambda: None
    runner.logger.init_logging_writer = open_logger_once
    if args.resume:
        runner.load(str(args.resume), map_location=args.device)
        print(f"* resumed {args.resume} at iteration {runner.current_learning_iteration}")
        # keep the cost curriculum where the checkpoint left it
        env.env_steps = runner.current_learning_iteration * args.steps_per_env
    if args.kl_clone > 0:
        if not args.resume:
            raise SystemExit("--kl-clone needs --resume (the checkpoint to stay close to)")
        install_clone_kl(runner.alg, args.kl_clone, args.kl_half_life, args.kl_floor)
        print(f"* KL anchor to {args.resume}: beta {args.kl_clone}, half-life "
              f"{args.kl_half_life} iterations, floor {args.kl_floor} (logged as Loss/symmetry)")
    if args.entropy_coef is not None:
        runner.alg.entropy_coef = args.entropy_coef
    if args.learning_rate is not None:
        runner.alg.learning_rate = args.learning_rate
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = args.learning_rate
    if args.std is not None:
        dist = runner.alg.actor.distribution
        std_param = getattr(dist, "std_param", None)
        if std_param is not None:
            std_param.data.fill_(args.std)
            std_param.requires_grad_(False)
        else:
            dist.std.data.fill_(args.std)
            dist.std.requires_grad_(False)
        print(f"* fixed action std at {args.std}")

    # Domain randomization ramp-up: dr_scale goes 0 -> 1 over --dr-ramp
    # iterations, updated between 50-iteration chunks.  New draws take effect
    # as each env resets.  A resumed run continues at full randomization.
    ramp = args.dr_ramp if (cfg.dr_enabled and not args.resume) else 0
    if cfg.dr_enabled:
        env.cfg["dr_scale"] = 0.0 if ramp > 0 else 1.0
        env.reset()
    trained = [0]   # iterations run so far (rsl_rl's own counter overlaps across learn calls)

    def learn(n: int, init_random: bool = False) -> None:
        done = 0
        while done < n:
            chunk = n - done if ramp <= 0 else min(50, n - done)
            if ramp > 0:
                env.cfg["dr_scale"] = min(1.0, trained[0] / ramp)
                print(f"* dr_scale={env.cfg['dr_scale']:.2f} (iteration {trained[0]})")
            runner.learn(chunk, init_at_random_ep_len=init_random and done == 0)
            done += chunk
            trained[0] += chunk

    if args.actor_freeze > 0 and not args.resume:
        print("* --actor-freeze ignored without --resume")
    full_min, full_max = cfg.cmd_min, cfg.cmd_max
    try:
        if args.resume and args.actor_freeze > 0:
            if args.actor_freeze >= args.iterations:
                raise SystemExit("--actor-freeze must be smaller than --iterations")
            # Fine-tuning a pretrained (e.g. behaviour-cloned) actor: fit the
            # fresh critic first so early advantages are not noise.  The obs
            # normaliser is frozen too, otherwise the "frozen" actor drifts.
            actor = runner.alg.actor
            actor_params = [q for q in actor.parameters() if q.requires_grad]
            for q in actor_params:
                q.requires_grad_(False)
            norm_on = actor.obs_normalization
            actor.obs_normalization = False
            print(f"* critic warm-up: actor frozen for {args.actor_freeze} iterations")
            learn(args.actor_freeze, init_random=True)
            for q in actor_params:
                q.requires_grad_(True)
            actor.obs_normalization = norm_on
            # The adaptive schedule may have raised the LR while KL was ~0.
            lr = args.learning_rate if args.learning_rate is not None else train_cfg["algorithm"]["learning_rate"]
            runner.alg.learning_rate = lr
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = lr
            learn(args.iterations - args.actor_freeze)
        elif args.resume or args.warmup <= 0:
            learn(args.iterations, init_random=True)
        else:
            env.cfg["cmd_min"] = min(0.05, full_min)
            env.cfg["cmd_max"] = min(0.08, full_max)
            first = min(args.warmup, args.iterations)
            print(f"* warmup: {first} iterations at cmd={env.cfg['cmd_min']:.2f}.."
                  f"{env.cfg['cmd_max']:.2f} m/s")
            learn(first, init_random=True)
            remaining = args.iterations - first
            if remaining > 0:
                env.cfg["cmd_min"] = full_min
                env.cfg["cmd_max"] = full_max
                print(f"* full: {remaining} iterations at cmd={full_min:.2f}..{full_max:.2f} m/s")
                learn(remaining)
    finally:
        final = run_dir / f"model_{runner.current_learning_iteration}.pt"
        try:
            runner.save(str(final))
            print(f"* saved {final}")
        except Exception as exc:  # keep the last periodic checkpoint usable
            print(f"* final save failed: {exc}")
        close_logger()
        env.close()


if __name__ == "__main__":
    main()
