# Running the policy on the Teensy

For the firmware (Derek) and anyone exporting a policy. The policy only works
if the firmware gives it **exactly** the inputs it saw in training: same
order, units and scaling. Get one wrong and nothing crashes; the leg just
does nonsense.

## Export

```
python -m single_leg_demo.export_teensy logs/single_leg_demo/RUN/model_498.pt --out firmware/policy
```

This writes `policy_params.h` (all numbers), `policy.h` and `policy.c`
(`policy_act(obs, act)`), and checks the C code against the Python policy.
The current export (`diagonal_leg-v5_clone_ft_s2/model_498.pt`) matched to
3e-6 on 300 simulated steps. Parameters take 383 KB, kept in flash
(`PROGMEM`). One call is about 100,000 multiply-adds, well under 1 ms on a
Teensy 4.x.

Every value below is a `POLICY_*` constant in `policy_params.h`. Use the
constants, not these numbers, so a new export can't silently disagree.

## Servos

4 servos, in this order everywhere (actions and inputs): **0 inner +X, 1
inner −X, 2 outer +X, 3 outer −X**. +X is the rail's positive direction.
Each double spool pulls the two cables of one ring on one side of the leg.

**Pull fraction** is how the policy measures each spool. 0 means the cable
is just taut with the leg straight. 1 means `POLICY_STROKE_M` (31.4 mm) of
cable reeled in beyond that, which is `POLICY_STROKE_DEG` (133°) of spool
turn on the 13.5 mm spool.

**Calibration at startup:** straighten the leg, wind each spool until its
cable is just taut, and record that AS5600 angle as `zero_deg[s]`. Then:

```
pull_from_angle(s, deg) = (deg - zero_deg[s]) / POLICY_STROKE_DEG[s]     // 0..1
angle_from_pull(s, p)   = zero_deg[s] + p * POLICY_STROKE_DEG[s]
```

## Every 20 ms (`POLICY_DT_S`)

1. **Read** the 4 AS5600 angles, giving `enc[s] = clamp(pull_from_angle(s, deg), 0, 1)`.
2. **Build this step's frame**: 15 values, in this order:

   | Index | Value | How |
   |---|---|---|
   | 0 | commanded speed | `cmd / POLICY_CMD_SCALE` (`cmd` in m/s, signed; see Command below) |
   | 1 | phase sin | `sin(2π · phase)` |
   | 2 | phase cos | `cos(2π · phase)` |
   | 3–6 | previous action | the 4 values `policy_act` returned last step (already within −1..1) |
   | 7–10 | servo target sent last step | `sent[s]`, as a pull fraction (step 5) |
   | 11–14 | encoder position | `enc[s]` from step 1 |

3. **History:** keep the last `POLICY_HISTORY` (8) frames, **oldest first**,
   newest last: 8 × 15 = 120 floats, the `obs` array. At startup, fill all 8
   slots with the first frame.
4. **Run** `policy_act(obs, act)`, giving `act[4]`, each within −1..1.
5. **Turn actions into servo commands:**
   ```
   target[s] = clamp(POLICY_PULL_BIAS[s] + POLICY_RESIDUAL_SCALE * act[s], 0, 1)
   sent[s]   = POLICY_TARGET_SMOOTHING * sent[s] + (1 - POLICY_TARGET_SMOOTHING) * target[s]   // sent starts at POLICY_PULL_BIAS
   angle     = angle_from_pull(s, sent[s])      -> PWM pulse for that angle (servo datasheet)
   ```
   Keep `act` (for index 3–6) and `sent` (for 7–10) for the next frame.

The servo's own internal loop drives to the angle. The policy was trained
with **no extra PID** in the firmware. Adding one changes how the leg
responds, so tell the RL side first.

## Command

The policy follows a back-and-forth speed command, as in training:
- **Speed:** 0.05 to 0.08 m/s. The sign flips every pass. A pass is about 3 s (trained on 2 to 4 s).
- **Ramp:** `cmd` moves toward the target speed by at most `0.3 m/s² × 0.02 s` per step, so a reversal is gradual.
- **Phase:** `phase = (seconds since start / pass length) mod 1`.

## Safety (firmware side)

- Clamp every pulse to the servo's limits, whatever the policy says.
- A stop button that sends every spool back to `POLICY_PULL_BIAS` (just taut).
- No rail encoder: watch the carriage and stop before the rail ends.

## Known risk (check first on Monday)

In simulation, the servo often doesn't reach its target under cable tension:
targets average about 0.15, encoders about 0.015. A real hobby servo holds
position more stiffly, so real encoder readings may sit much closer to the
targets than training ever saw, and the leg may bend more for the same
command. **First test:** send a few fixed targets with the leg on the rail,
and log target vs encoder. If they track closely, report it: the simulator's
servo model needs stiffening and the policy retraining.
