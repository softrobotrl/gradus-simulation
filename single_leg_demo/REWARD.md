# Reward: single-leg rig

For anyone, person or coding agent, who changes the reward. Code: [rewards.py](rewards.py).

## The task

Move the carriage along the rail at a **target speed** (set by the training script, ±0.05–0.08 m/s,
reversing every 2–3 s in training depending on the experiment; the scoring tools use 4 s passes). There is no
target position.

## Formula

Every control step (20 ms), per robot:

```
reward = Σ  weight × k × term(state)      k = cost curriculum, only on terms marked *
         (costs marked * capped so the step stays ≥ 0, if bound_costs)
         − failure_penalty                if the episode failed (and it ends)
```

- `term(state)` is a function in [rewards.py](rewards.py): positive = good, negative = cost.
- `weight` is a `RigConfig` field ([rig_env.py](rig_env.py)), recorded in every run's `config.json`.
- The reward runs only in simulation, so it may use what no sensor measures (true carriage speed, foot force).
- Speeds are averaged: `v_1s` over ~1 s (`vel_avg_tau`), `v_0.5s` over `idle_tau`. One leg moves the
  carriage in pulses (push, glide, swing), so the instantaneous speed is meaningless for one stride.

## Terms and weights

`—` = off. `× k` = scaled by the cost curriculum. v5 is the default preset. s1–s5 are the simple
rewards tested on 2026-11-29, as experiment files in [experiments/diagonal_leg/](experiments/diagonal_leg/):

| Short name | Experiment | Short name | Experiment |
|---|---|---|---|
| v5 | `diagonal_leg/clone_ft_fade` | s4 | `diagonal_leg/simple_clearance` |
| s1 | `diagonal_leg/simple_speed` | s5a | `diagonal_leg/simple_alive` |
| s2 | `diagonal_leg/simple_idle` | s5b | `diagonal_leg/simple_idle2` |
| s3 | `diagonal_leg/simple_hw` | s5c | `diagonal_leg/simple_idle2_alive` |

| Term | What it measures | v5 | s1 | s2 | s3 | s4 | s5a | s5b | s5c |
|---|---|---|---|---|---|---|---|---|---|
| `vel` speed match | `v_1s` vs target, bell curve of width `vel_sigma` 0.03 m/s, 0..1 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `vel_l2` speed error | squared gap `v_1s` − target | 0.02 | — | — | — | — | — | — | — |
| `prog` progress | `v_1s` ÷ target, 0..1.5 | 0.5 | — | — | — | — | — | — | — |
| `idle` idling | shortfall of `v_0.5s` from target, 0..1 | 1.0 | — | 0.5 | 0.5 | 0.5 | 0.5 | 1.0 (0.3 s) | 1.0 (0.3 s) |
| `rail` rail ends | carriage within 30 % of a rail end | 0.5 | — | — | — | — | — | — | — |
| `foot` foot height | foot above 3 cm (`foot_free`) | 0.3 | — | — | — | — | — | — | — |
| `lat` foot sideways | foot beyond 10 cm (`lat_free`) of the rail line | 0.5 | — | — | — | — | — | — | — |
| `effort` | squared servo pull | 0.02 | — | — | — | — | — | — | — |
| `ten` tension | cable tension | 0.001 | — | — | — | — | — | — | — |
| `action_l2` | policy output before clipping | 0.005 | — | — | — | — | — | — | — |
| `rate` smooth servos * | change of servo targets per step | 0.5 × k | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| `accel` jerk * | abrupt reversals of servo targets | 2.5 × k | — | — | — | — | — | — | — |
| `shock` tension shock * | cable tension jumps (20 N in one step = 1) | 0.8 × k | — | — | — | — | — | — | — |
| `tlim` tension limit * | cables above 70 % of max servo force | 1.0 × k | — | — | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| `blim` bend limit * | joints above 80 % of the bend limit | 1.0 × k | — | — | — | — | — | — | — |
| `impact` foot impact * | foot force above 2× standing load (31 N) | 0.5 × k | — | — | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| `slip` foot slip * | foot sliding while planted | 0.2 × k | — | — | — | — | — | — | — |
| `clearance` | foot lifted 0.2–1.7 cm, 0..1 | — | — | — | — | 0.2 | 0.2 | 0.2 | 0.2 |
| `alive` | 1 every step the episode runs | — | — | — | — | — | 0.4 | — | 0.9 |
| failure penalty | foot > 12 cm, joint > 0.9 rad, or carriage at a rail end; episode ends | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| **terms** | (including failure) | **18** | **3** | **4** | **6** | **7** | **8** | **7** | **8** |

| Setting | v5 | s1–s5 |
|---|---|---|
| Cost curriculum `k = k0^(kd^iteration)` | 0.05 → ~0.3 at iteration 300 → ~0.86 at 1000 | off (`curriculum_k0` 1) |
| Cost cap (`bound_costs`) | on | off |

## Preset history

| Preset | Change | Why |
|---|---|---|
| v1 | original | — |
| v2 | ramped target, smoothness and damage costs with curriculum | protect hardware |
| v3 | foot may lift 3 cm / swing 10 cm sideways for free | the foot must swing around the side to come forward |
| v4 | score `v_1s` instead of instantaneous speed | instantaneous speed ranked every gait below standing still |
| v5 | + `idle` | v4 let policies push hard, then stand still 60–78 % of each pass |

## Change the reward

- **Try a change:** put the weights in an experiment file ([experiments/](experiments/), `env:` takes any
  `RigConfig` field), or for a quick test `train.py --set idle_weight=2.0` (typos are an error).
- **Do not add a preset for a tweak.** A new preset (`"v6"` in `PRESETS`) is only for a reward the team
  agrees is the new standard. Never edit old presets: past runs refer to them.
- **Add a term:**
  1. `def my_term(s, c) -> float` in rewards.py (`s` = `StepState`, `c` = config dict).
  2. `Term("my_term", my_term, "my_term_weight")` in `TERMS`; add `curriculum=True, bounded=True` for a hardware cost.
  3. `my_term_weight: float = 0.0` in `RigConfig` (0 keeps every preset unchanged).
  4. A quantity `StepState` lacks: add it and fill it in `SingleLegRigEnv._reward_one`.
  5. Parameters that only change the reward: add to `REWARD_FIELDS` (lockstep scoring relies on it).
- Each term is logged to TensorBoard as `/r_<name>` (weighted); they sum to `/reward_mean` before the cap
  and failure penalty. `/clipped` = share of steps where the cap applied.

## Check before training (seconds)

```
python -m single_leg_demo.reward_check.preference --compare v5 diagonal_leg/simple_clearance   # walk must beat standing
python -m single_leg_demo.reward_check.lockstep --a v5 --b v5 --set-b my_term_weight=0.5 RUN/model.pt ...
python -m unittest tests.test_single_leg_demo
```

| Check | What it does | Pass |
|---|---|---|
| preference | scores scripted walk, jerky walk, noisy walk, burst walk (1 s on, 1 s off), standing still | walk > standing (else FAIL); walk > the others (else WARN) |
| lockstep | scores trained checkpoints under two rewards on identical motion | a good reward ranks policies by how well they walk |

Passing the preference test is necessary, not sufficient.

## Compare rewards

PPO from scratch has not found a gait, so every reward starts from the same behaviour clone of the scripted
walk ([clone.py](clone.py)) and is judged on whether it improves it. A new reward is a new experiment file
built on `diagonal_leg/clone_ft_fade` (or one of the `simple_*` files), so everything but the reward stays
fixed. Train 3 seeds, then compare on the same robots:

```
python -m single_leg_demo.train --experiment diagonal_leg/simple_clearance --seed 0    # and --seed 1, 2
python -m single_leg_demo.reward_check.compare \
    v5="logs/single_leg_demo/diagonal_leg-clone_ft_fade_s*/model_298.pt" \
    s4="logs/single_leg_demo/diagonal_leg-simple_clearance_s*/model_298.pt"
```

- **Anchor:** `kl_floor: 0` lets the anchor fade. With floor 0.3, every reward stayed identical to the clone.
- **The clone** (`logs/single_leg_demo/clone_hw4/model_0.pt`) is not in git; the commands to make it are in
  `clone_ft_fade.yaml`.
- **[compare.py](reward_check/compare.py)** runs every checkpoint on the same robots (nominal + 64
  randomized), all robots of one checkpoint batched in one env. **[passes.py](reward_check/passes.py)** is the
  older per-pass report: one robot at a time, fewer metrics.
- **Memory:** each training or scoring process reserves several GB; about 9 at once fit in 16 GB of RAM.
- **Judge with these metrics** (compare.py), per 4 s pass, on nominal and randomized physics:

| Metric | Meaning | Good |
|---|---|---|
| distance / asked | distance moved ÷ target × time | 1.0 (above = too fast) |
| within ±20 % | share of passes within 20 % of target speed | high; **main tracking number** |
| still / wrong way | share of time moving < 1 cm/s / backward | low (one leg always pauses during the swing) |
| foot lifts per pass | foot above 1 cm | several; ~0 = dragging |
| cables at force limit | share of steps with a cable ≥ 95 % of its servo's limit | low (servo wear) |
| failures | episodes ended early, and why | 0 |

An average of distance / asked near 1.0 can hide passes that are far too slow and far too fast. Look at
within ±20 % too.

## Results (2026-11-29, diagonal leg, clone fine-tunes, 3 seeds, 64 randomized robots, rail −3 to +0.5 mm)

| Reward | Terms | Distance / asked | Within ±20 % | Still | Foot lifts | Cables at limit | Failures |
|---|---|---|---|---|---|---|---|
| clone (start) | – | 0.70 | 33 % | 59 % | 1.3 | 18 % | 0/64 |
| v5 | 18 | 0.94 | 45 % | 51 % | 2.7 | 21 % | 5/192 |
| s1 | 3 | 0.86 | 37 % | 51 % | 1.8 | 24 % | 7/192 |
| s2 | 4 | 0.95 | 45 % | 51 % | 2.6 | 22 % | 7/192 |
| s3 | 6 | 0.94 | 46 % | 52 % | 2.3 | 16 % | 6/192 |
| s4 | 7 | 0.94 | 48 % | 49 % | 2.8 | 18 % | 6/192 |
| s5a | 8 | 0.94 | 48 % | 49 % | 2.7 | 20 % | 4/192 |
| s5b | 7 | 0.95 | 48 % | 49 % | 3.0 | 20 % | 3/192 |
| s5c | 8 | 0.95 | 45 % | 49 % | 3.1 | 22 % | 7/192 |

Seeds of one reward differ by up to 0.13 in distance / asked, so v5 and s2–s5 are tied. All failures were
classified as rail ends (anything that is not a high foot or an over-bent joint is counted as one). On nominal
physics the fine-tunes run 1.4–1.5× too fast; the stronger, shorter idling cost (s5b, s5c) brings that to 1.3×.

## Lessons

- **Few terms are enough.** s2 (4 terms) walks as well as v5 (18). The idling cost earns its place (s1 without it is worse).
- **`tlim` protects the servos at no cost to walking** (cables at limit 16 % vs 21 %). `impact` never triggered (peaks ~60 N, threshold 62 N).
- **Do not penalise instantaneous stillness.** One leg must stop the carriage during every swing; v1–v3 scored instantaneous speed and preferred standing.
- **Keep the step reward ≥ 0 for a robot that keeps going.** If standing still scores below 0, ending the episode early (−5 once) beats carrying on; `alive` or the cost cap prevents this. In practice `alive` did not change the rail-end failures (s5a 4/192 vs s4 6/192, within noise), so they come from overshooting, not from choosing to fail.
- **Stillness (~50 % on randomized robots) did not move with any reward**, including a doubled idling cost (s5b). It is set by the physics of one leg (the carriage stops during every swing) and by robots that cannot keep up, not by the reward.
- **The policy cannot sense carriage speed** (no IMU, no rail sensor), so it cannot speed up on a sticky rail or slow down on a slippery one. This caps speed tracking for any reward.
- **The fine-tunes walk at one speed** (~0.08 m/s on nominal physics whatever the target), inherited from the scripted gait.
- **The physics sets the ceiling.** Rail height (foot cannot lift below about −2 mm), rail friction (2× halves the speed) and servo gain (0.7× halves it) explain 72 % of speed variation across randomized robots. See [domain_randomization.md](domain_randomization.md).
- **Do not punish the side swing.** The foot must swing around the side to come forward (why `lat_free` and `foot_free` exist).
- **Costs on action changes also charge PPO's exploration noise.** Watch `/r_accel` and `/clipped` early in a run.
