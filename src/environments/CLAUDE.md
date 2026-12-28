# src/environments/ — Gym Environments + Curriculum

All environments wrap `gymnasium.make("Humanoid-v5")` with custom observation processing, reward shaping, and curriculum advancement.

## Observation Space

| Component | Dims | Notes |
|-----------|------|-------|
| Humanoid-v5 base | 365 | Joint positions, velocities, forces (350 raw + 15 extra) |
| COM features | +6 | Center of mass position (3) + velocity (3) |
| Velocity command | +11 | Walking only: 11-dim command block appended once |
| History stacking | ×4 | Temporal context for velocity estimation |
| **Standing total** | **1484** | (365 + 6) × 4 |
| **Walking total** | **1495** | 1484 + 11 command block |

Command block (11 dims, appended once, not per-frame):
`[vx_cmd, vy_cmd, yaw_cmd, vx_actual, vy_actual, yaw_actual, err_vx, err_vy, err_speed, err_angle, err_yaw]`

## Action Space

17 continuous actions (joint torques), range [-1, 1]. Action smoothing via EMA (`tau` configurable).

## Files

### `standing_env.py` — StandingEnv

Base standing (balance) environment.

**Logging:** every step's info carries each reward term as `reward/<term>` (15 terms; they sum
to the reward) and, on termination, `termination_cause` (`tilt` / `height_low` / `height_high`).

**Scenario hooks** (used by `src/robustness`, inert unless called): `place_robot()` (start pose,
lean about the feet, start velocities; keeps servo-lag and EMA state consistent),
`set_sensor_offsets()` (exact gyro / IMU-tilt / encoder errors), `episode_baseline`,
`actuator_lag_scale`, `debug_print_every` (0 silences the per-500-step line).

**Reward components:**
1. Height reward: Asymmetric piecewise, peak at 1.40m (max 50)
2. Upright: `12 × exp(-8 × error²)` if height ≥ 1.2m
3. Stability: `exp(-2 × angular_momentum)` scaled by height
4. Smoothness: `2.5 × exp(-0.1 × ||joint_vel||²)`
5. Control cost: `-0.005 × ||action||²`
6. Height maintenance: `-150 × velocity` (falling penalty, capped at -15)
7. Recovery bonus: `+50 × velocity × scale` (rising from low height)
8. Sustained bonus: +100 every 100 steps if height_error < 0.08 and height ≥ 1.32m
9. Velocity penalty: `-1.0 × clip(speed - 0.5, 0, 2.0)` (drift penalty)

**Termination:**
- height < 0.75m (fell)
- height > 2.0m (launched)
- |q_w| < 0.6 (tipped over)

**Domain randomization:** mass ±5%, friction ±5% (configurable).
**Random height init:** 30% probability, range [-0.3, 0.1] from target.

### `standing_curriculum.py` — StandingCurriculumEnv(StandingEnv)

6-stage progressive height curriculum:

| Stage | Target | Tolerance | Min Episode Len | Domain Rand |
|-------|--------|-----------|-----------------|-------------|
| 0 | 0.80m | ±0.25m | 80 | None |
| 1 | 1.00m | ±0.20m | 100 | None |
| 2 | 1.15m | ±0.15m | 200 | None |
| 3 | 1.25m | ±0.12m | 400 | Light (±2%) |
| 4 | 1.35m | ±0.10m | 800 | Light (±2%) |
| 5 | 1.40m | ±0.08m | 1200 | Full (±5%) |

**Advancement:** Height within tolerance + episode length ≥ minimum + not fallen + 60% success rate over 20 episodes.

### `real_walking_env.py` — RealWalkingEnv(StandingEnv) (`env_kind: real_walking`)

Walking on the REAL robot body (flex plant, proprioceptive obs, real command chain). A reference
gait (`walk_reference`, one cycle of joint targets + the sole heights it makes, built by
`scripts/build_walk_reference.py`) drives the command; the policy outputs corrections inside the
residual box, which is re-centred on `q_ref(phase)` every step. Zero action = the reference + the
feedback prior. Each episode stands `walk_stand_s` before the gait clock starts.
- **Obs:** the standing obs + `[sin, cos, gait running]` (3), appended after the history stack.
- **Reward terms:** `pose` and `foot` (follow the reference, compared `walk_track_lag_s` late for
  the servo lag), `speed` (COM forward speed EMA vs the reference's), `upright`, `heading`, `alive`,
  `action_rate`, `termination`; and (off by default, on in `walk_step_to_v2`) `progress` (new
  ground under the REAR sole, ratcheted, per reference cycle advance) and `step` (bonus per
  `walk_step_ref_m` a foot lands ahead after clearing `walk_step_clear_m`; `StepTracker`).
- **Friction** (`walk_friction_range`, log-uniform, off by default): one coefficient per episode on
  EVERY contact geom. MuJoCo uses the larger of a pair's two and the floor's is 1.0, so the
  plant's per-geom `rand_friction_range` never made contacts slippery (run 2 trained on ~0.8-1.4).
- **Speed cap** (`walk_progress_max_speed`, m/s, off by default): progress is paid from a credit
  that grows at the cap (up to one cycle's advance). v3, uncapped, slid ~3 cm/s and fell more.
- **Torso** (`walk_torso_rate_weight`, `walk_waist_rate_weight`, off by default): penalise the
  body's roll/pitch rate^2 and the waist joints' speed^2. v4 walked by swinging the waist ~60 deg.
- **Real servo limits:** set `clip_to_servo_limits` (StandingEnv, `servo_limits.py`) for walking.
  The MJCF ranges are wider than what the robot can be sent (knees -90 vs ~-3 deg): without it
  v4 hyperextended its knees to -13 deg.
- **Missed-step termination** (`walk_missed_step_terminate`): the episode ends like a fall
  (cause `missed_step`) when a reference swing's deadline (its end + `walk_step_grace_s`) passes
  without a landed step of that foot. Why: run 1 (`walk_step_to`, no termination) stayed up 24/24
  by SLIDING its feet and never stepped, since the speed/sole terms paid ~97% for it. A soft
  reward cannot price "not stepping" above "safe" against a fall; early termination can.
- **Why a reference:** this body cannot walk statically, and scratch PPO never found standing
  feedback. A trajectory search found the steps (see `config/experiments/walk_step_to.yaml`).

### `periodic_walking_env.py` — PeriodicWalkingEnv(RealWalkingEnv) (`walk_gait: periodic`)

Walking with NO reference motion (`env_kind: real_walking` + `walk_gait: periodic`, config
`walk_periodic`). A `walk_period_s` clock gives each foot a swing window (`walk_swing_frac` of the
cycle, R and L half a cycle apart, either first); the box is centred on the stand pose, so zero action
stands still under the knee law.
- **Reward:** `periodic_terms()`, a pure function of one step's measurements; weights in `DEFAULTS`,
  overridden by `walk_periodic: {name: value}`. Pays for unloading, lift, landing ahead and speed (only as
  far as both feet lifted); charges sway, bob, pelvis roll, loaded foot slip, torso and waist rate.
- **Missed swings:** `walk_missed_swings` in a row without `walk_lift_m` of lift end the episode.
- **Body limits (measured 12/22):** with no ankle, bending the knee more than the hip LOWERS the toe.
  Foot-flat lift is ~1 cm with the pelvis level and ~1 cm more per 2 deg of roll: do not charge
  roll down to zero, and do not ask for more than ~1.5 cm.
- **`walk_reference` (optional, `walk_inward_sole`):** centres the box on that motion instead of the stand
  pose, on the env's clock and faded in over the first cycle. Zero action then steps. Build it with
  `scripts/build_periodic_reference.py`, which shifts it ahead of the clock by the servo lag (~0.3 s).
- **Feet touching:** `feet_touching()` is charged (`touch`), and `sole_heights()` reads <= 0 while it lasts,
  so standing one foot on the other is not a lift.
- **COM, not `qvel[0]`:** the root frame's origin is far from the body, so its velocity mixes in
  pitch and yaw rate. This env differences `subtree_com`.
- **Obs with `privileged_critic`:** the clock sits at 228-230, BEFORE the privileged block; the actor
  reads 231. `foot_loads()`, sole heights, COM velocity and friction go to the critic only.

`gait_metrics.py`: sway, bob, roll and air time of a recorded walk (`eval_walking.py`, `walking_video.py`).

### `walking_env.py` — WalkingEnv(gym.Wrapper)

Command-conditioned walking with velocity tracking.

**Reward:** Uses `RewardCalculator` from `src.core.rewards`. Tracking weight (25.0) is dominant signal.

**Command input:** Generated by `VelocityCommandGenerator`. Pre-normalized to [-1, 1] for policy.

**Perturbations:** Push forces (10-100 N), random height init (15%), random velocity init (±0.3 m/s).

### `walking_curriculum.py` — WalkingCurriculumEnv(WalkingEnv)

3-stage speed curriculum:

| Stage | Max Speed | Dir Diversity | Perturbations | Domain Rand |
|-------|-----------|---------------|---------------|-------------|
| 0 | 0.15 m/s | Forward only | None | None |
| 1 | 0.40 m/s | Limited | Light (10-40 N) | Light (±3%) |
| 2 | 0.80 m/s | Full | Heavy (20-80 N) | Full |

**Advancement (multiple paths, both require yaw gate):**
- Standard: success_rate ≥ 35% AND avg_vel_error < tolerance × 1.3 AND avg_yaw_error < yaw_tolerance
- Length-based: avg_length > 3× minimum AND fall_rate < 10% AND avg_yaw_error < yaw_tolerance

**Yaw error tolerances:** [0.40, 0.35, 0.30, 0.25] rad/s per stage. Prevents advancing with zero yaw accuracy.

**Anti-exploit (Stage 0):** Requires `actual_speed ≥ 0.5 × commanded_speed`. Prevents standing-still from passing.

### `humanoid_velocity_env.py` — Legacy

Older velocity tracking environment. Not used in current training pipeline.
