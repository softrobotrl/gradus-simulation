# Experiments

For teammates and their coding agents. Read this before running or adding a
training run.

An **experiment** is one named training setup: which leg, which reward, how
much randomization, how long to train. Each lives in one small YAML file in
this folder, grouped in **study folders**, and is named by its path, without
`.yaml`: `aligned_leg/v5` is `aligned_leg/v5.yaml`.

```
python -m single_leg_demo.experiments                    # list every experiment
python -m single_leg_demo.experiments aligned_leg/v5     # show one, fully resolved
python -m single_leg_demo.train     --experiment aligned_leg/v5 --seed 0 --wandb single-leg   # CPU
python -m single_leg_demo.train_mjx --experiment aligned_leg/v5 --seed 0 --wandb single-leg   # GPU (single-leg-mjx branch)
```

## The rules

1. **One file = one frozen setup.** Never edit an experiment file once any run
   of it has been logged, including failed runs: a failure is a result, and
   editing the file silently changes what it means. To try something else,
   add a new file. Editing is fine only before the first logged run.
2. **Build on a base; list only the difference.** A new experiment names the
   one it changes (`base:`) and contains just the changed settings, so a fix to
   the base reaches every experiment built on it before they run.
3. **Name it by what is different:** `aligned_leg/v5_idle2`, not `aligned_v6`
   (that reads as "reward preset v6").
4. **Tweaks go in experiment files, not in new reward presets.** `env:` takes
   any `RigConfig` field, so `idle_weight: 2.0` belongs here. A preset in
   `rewards.py` (v1 to v5) is added only when the team agrees a reward is the
   new standard, as v5 became.
5. **Commit before you run.** Every run records the git commit it ran from,
   so `git checkout <commit>` gets the exact code back, but only if nothing
   was uncommitted. The trainers warn and tag such runs `dirty`.
6. **Don't change settings on the command line.** Anything besides `--seed`,
   `--run-name` and `--wandb` that changes the setup is recorded and tags the
   run `modified`. If it matters, make it a new experiment file instead.
7. **Run at least 3 seeds** (`--seed 0`, `1`, `2`) of every experiment you
   compare, on both sides of the comparison, and only believe a difference that
   is bigger than the spread between seeds. Single seeds of the same setup have
   differed by 0.4 of the asked distance.
8. **Log to W&B** (`--wandb single-leg`, team `gradus-rl`). Runs are grouped by
   experiment and tagged with the leg layout, reward preset, trainer, `dirty`
   and `modified`, so comparing ideas means grouping by experiment there.

## File format

```yaml
description: One line saying what this setup is and how it differs   # required
base: aligned_leg/v5        # optional: the experiment this builds on
env:                        # RigConfig fields (single_leg_demo/rig_env.py); shared by both trainers
  idle_weight: 2.0
train_cpu:                  # train.py options by their command-line names (--num-envs -> num_envs)
  iterations: 1500
train_mjx:                  # train_mjx.py options
  timesteps: 2.0e8
```

`reward_preset` in `env:` applies that preset first, then the other `env:`
fields on top. A misspelt setting is an error, not a silent no-op.

## Studies so far

| Study folder | What it compares |
|---|---|
| `aligned_leg/` | The leg with cable holes on the rail axis (`servo_layout: single_x`, `leg_yaw_deg: 45`): the likely build |
| `diagonal_leg/` | The CAD's diagonal holes (`paired_x`), for comparison |

`*/smoke` experiments only check that training starts and logs on a new
machine. They are not results.
