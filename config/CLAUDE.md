# config/ — Training Configuration

**The step-by-step training recipe lives in [`README.md`](README.md). Read it first.**

## Layout

| File | Purpose |
|------|---------|
| `training_config.yaml` | Base config — defaults for `standing`, `walking`, `maze` |
| `variants/03_yaw.yaml` | Stage 3 override: add yaw control to a walker |
| `variants/04_omni_sustained.yaml` | Stage 4 override: omnidirectional + sustained turning |
| `real_humanoid_stand.yaml` | Real robot: base for every file in `experiments/` |
| `real_humanoid_config.yaml` | Real robot: the first full config (smoke test, jitter tool) |
| `archive/` | Superseded `real_humanoid_*` configs — see its README |
| `variants/archive/` | Research history — see its README, do not use for new training |
| `camera/tags.yaml` | Camera ground truth: AprilTag id -> link, size, mount face; joint pairs vs encoders (`scripts/camera/`) |
| `camera/<phone>.yaml` | Phone intrinsics from `scripts/camera/calibrate_camera.py`, one per phone + video mode |

Stages 1 (standing) and 2 (walking) use `training_config.yaml` directly with no override.

## `experiments/` — new standing variants go HERE, not in another full config copy

An experiment file = `experiment:` (name, `base`, description, hypothesis, tags, optional
`resume: {model, vecnorm, timesteps}`) + `overrides:` (only the keys that change). `base` may
be another experiment (chains merge in order; `resume` is inherited). Its overrides are logged
as `changes.*` in W&B, so the runs table shows what each run changed.

- `stand_baseline` is the CONTROL ARM for the `stand_*` fine-tunes (all resume 195M -> 215M).
- `scratch_base` is the control for the `scratch_*` architecture/observation arms (from
  scratch, 60M; run each with `--seed 1/2/3`).
- `scratch_prior` = scratch_base + `feedback_prior` (a fixed hip-pitch tilt law under the
  policy). scratch_base tied the no-feedback pose (10/17); the law alone scores 74.8.
- `training_scenarios: {mix: {name: weight}, adaptive: <floor>|false, define: {...}}` mixes
  scenarios from `src/robustness/scenarios.py` TRAINING into training episodes.
- One variable per file. obs_history / net_arch changes cannot resume old weights.
- `algo: ppo | ppo_adaptive_kl` (default ppo) + `adaptive_kl: {desired_kl, lr_min, lr_max}`: PPO whose
  LR is set per minibatch from the KL it produces (`src/training/adaptive_kl_ppo.py`); needs
  `target_kl: null`. `clip_range_vf` clips the value update. `privileged_critic: true`: the env appends
  sim truth after the 228 actor dims and the policy's actor reads only those (asymmetric_policy.py;
  export ships the actor alone). `critic_warmup: {warmup_steps, rampup_steps, max_scale, extra_vf_epochs}`
  freezes the actor while a new critic learns (use rampup 0 / max_scale 1 with ppo_adaptive_kl).
- `imu_tilt_rand_deg` (default 0) / `obs_delay_ms: [lo, hi]` (default off): per-episode IMU
  mounting tilt (rotates gravity and gyro) and a fractional sensor-stream delay (not last_action).
  Joint zero offsets are `bias_jpos` (per-episode normal std, rad).
- `lcp_lambda` (default 0; needs `algo: ppo_adaptive_kl`): LCP smoothness, loss += lambda *
  mean ||d mu / d obs_norm||^2 on the action MEAN. `lcp_batch` (default 0 = all): estimate it on
  that many samples per minibatch (same expectation, cheaper). Runs: `flex_plant_v3_lcp1e-3`
  (stopped at 10M: no change in jitter vs v3, the term was ~0.02% of the loss),
  `flex_plant_v3_lcp1e-2` (10x stronger, lcp_batch 1024), `flex_plant_v3_lcp3e-3`.
- `early_stop: {mode: warn|stop|off, after, k_se}` (defaults `warn`, 15M, 2.0): end a run whose
  best checkpoint has not beaten its own start eval by k_se paired SE after `after` steps.
  `warn` only reports; `--no-early-stop` turns it off for one run (e.g. to resume a stopped one).
- `validation_video: {enabled, width, height, fps, checkpoint}` (code defaults: on, except for
  `env_kind: real_turning` / `real_walking`; 960x540; 20 fps; `best`, or `final`): the end-of-run
  video. No YAML needs it; `--no-video` turns it off for one run.
- `walk_step_to` = walking on the real body (`env_kind: real_walking`): PPO corrections around
  `config/gaits/step_to_v1.npz`, with the knee law underneath. No robustness eval: judge it with
  `scripts/eval_walking.py`. Run 1 (11/14) stayed up 24/24 held out but slid instead of
  stepping (0 steps, 0.11 cm/s). `walk_step_to_v2` fixes the reward: a missed step ends the
  episode, plus a step bonus and rear-foot progress in place of the speed term. Run 2 walks
  (17/24 up, ~1 step per cycle); `walk_step_to_v3` fine-tunes it on contact friction 0.3-1.5,
  which slid faster and fell more (67 vs 74 of 120 across the floors); `walk_step_to_v4` adds a
  1.5 cm/s cap on paid progress. `checkpoint_every` saves runs/<run>/checkpoints/<timesteps>/.
  v4 stayed up on 107/120 but the user rejected it on video: it walked by swinging the waist
  (~60 deg) on joint angles the robot cannot reach. `walk_march` replaces it: a new leg-driven
  reference (`config/gaits/march_v1.npz`, waist frozen, knee 21 deg), real servo limits
  (`clip_to_servo_limits`), torso-rate penalties, from scratch.
- `walk_periodic` = walking with no reference motion (`walk_gait: periodic`): a 0.7 s clock and a reward for the
  contact pattern, after the user rejected every reference gait on video. From scratch, on flex_plant_v3's
  PPO; its header has the stop-early rule and the gait numbers it must reach. 60M steps (12/22) never
  lifted a foot: with centred soles a one-foot stance lasts 0.4 s.
- `walk_inward_sole` = `walk_periodic` around a found stepping motion, on
  `models/humanoid_real_v2_soleplate_inward_flex.xml`: the same soles 31 mm further inward. **The robot is
  not built like that**, so nothing trained on it may be deployed until its soles are moved.
  60M steps (12/23): both feet lift, but it falls in ~45% of episodes and leans on the modelled waist spring.
- `walk_normal_feet` = a quick even step (`config/gaits/normal_step_v1.npz`) on the feet the robot has, trained with faults.
  60M steps (12/26): best walk so far in sim (118/120 up, feet lift in 95%+ of swings), but it slides and lands hard. **Not
  for the robot yet**: it falls too often with the robot's own sensing and delay (`scripts/deploy/README.md`, Walking).
- Servo limits: `joint_servo_map.yaml` has the 3D model's limits for the legs and waist since 12/28 (put on the robot
  by `set_cad_limits.py`); the +-30 deg ones before that are `archive/joint_servo_map_30deg.yaml`.
- `clip_to_servo_limits: true` clips every command to `joint_servo_map.yaml` servo_limit, as the
  robot's deploy map does (src/environments/servo_limits.py). Use it for anything that moves far
  from the stance.
- `config/gaits/`: walking references (`.npz`, one cycle) and the step command sequences
  (`.npy`, (T, 17) at 40 Hz) they are built from.

## `training_config.yaml`

Single YAML file with three top-level keys: `standing`, `walking`, and `maze`. Standing and walking share most parameter names but with different values.

## Parameter Groups

### Environment
- `n_envs`: Parallel environments (12 for both)
- `device`: `cuda` or `cpu`
- `max_episode_steps`: 10000 (standing), 5000 (walking)

### Observation Processing
- `obs_history`: Frame stacking count (4)
- `obs_include_com`: Include COM features (+6 dims)
- `obs_feature_norm`: Tanh feature normalization

### Curriculum
- `curriculum_start_stage` / `curriculum_max_stage`: Stage range
- `curriculum_advance_after`: Episodes before advancement check
- `curriculum_success_rate`: Required success rate to advance
- Walking-specific: `curriculum_max_speed_stages` list

### PPO Hyperparameters
- `learning_rate` / `final_learning_rate`: Linear decay schedule
- `n_steps`, `batch_size`, `n_epochs`: Standard PPO
- `clip_range` / `final_clip_range`: Clipping decay
- `ent_coef` / `final_ent_coef`: Entropy coefficient decay
- `gamma`: 0.995 (long horizon)

### Reward Weights (walking-specific)
- `reward_tracking_weight`: Velocity tracking (dominant signal)
- `reward_tracking_bandwidth`: Gaussian kernel sharpness
- `reward_direction_weight`, `reward_height_weight`, etc.
- `reward_arm_posture_weight`: Arm posture penalty

### Network Architecture
- `policy_kwargs.net_arch`: `[512, 512, 256]` for both policy and value
- `activation_fn`: SiLU
- `ortho_init`: Orthogonal initialization

### VecNormalize
- `vecnormalize_clip_obs` / `vecnormalize_clip_reward`
- Standing: 50.0 / 50.0
- Walking: 10.0 / 10.0 (tighter for stability)

## Tuning Guidance

**Safe to adjust:**
- `reward_tracking_weight` / `reward_tracking_bandwidth` — primary walking signal
- `reward_arm_posture_weight` — cosmetic (arm positioning)
- `curriculum_success_rate` — controls advancement speed
- `total_timesteps` — more training time

**Adjust with care:**
- `learning_rate` — too high causes instability, too low stalls
- `ent_coef` — too low kills exploration (agent gets stuck standing)
- `batch_size` / `n_epochs` — controls gradient steps per update (n_epochs × data/batch_size). 2048 batch + 2 epochs = 24 steps (stable). 512 batch + 10 epochs = 480 steps (KL explosion)
- `reward_caps` — affect termination/recovery behavior

**Do not change without understanding implications:**
- `vecnormalize_clip_obs/reward` — affects entire normalization pipeline
- `termination_height_threshold` — too strict kills walking, too loose masks failures
- `obs_history` — changes observation dimensions, breaks saved models
- `policy_kwargs.net_arch` — changes model architecture, breaks saved models
