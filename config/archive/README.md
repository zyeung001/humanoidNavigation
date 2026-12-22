# Archived real-robot standing configs

Superseded standing configs, kept because each header records what was tried and why.
**Do not start new training from these.** New standing work is an experiment file in
`config/experiments/`, on top of `config/real_humanoid_stand.yaml`.

In the order they were written:

| File | What it tried |
|------|---------------|
| `real_humanoid_robust.yaml` | Domain, sensor-noise and gain randomization on the first clean policy |
| `real_humanoid_actuator.yaml` | Servo lag from a bench step response (later measured to be too slow) |
| `real_humanoid_smooth.yaml` | A stronger action-rate penalty against chatter |
| `real_humanoid_balanced.yaml` | A symmetric two-foot stance |
| `real_humanoid_residual.yaml` | Bounded corrections around a fixed baseline pose |
| `real_humanoid_residual2.yaml` | The same around a straight, randomized baseline, with on-robot trim |
| `real_humanoid_residual3.yaml` | A per-joint clamp, wider at the waist |
| `real_humanoid_measured.yaml` | The first servo and waist model fitted from the robot (8/14) |
