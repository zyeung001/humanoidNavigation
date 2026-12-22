# Humanoid Navigation

RL (PPO, Stable Baselines3) and MuJoCo for a small 17-servo humanoid that exists: train in sim,
score on a fixed suite, deploy to a Raspberry Pi. Two tracks share the code:

| Track | Robot | Entry points | State |
|-------|-------|--------------|-------|
| **Real robot** (current) | `models/humanoid_real_v2_*.xml`, position servos | `train_standing.py --config config/experiments/*.yaml`, `eval_standing.py`, `robot_run.py` | Standing runs on hardware; walking is sim only, in PR #57 |
| **Humanoid-v5** (earlier) | Gymnasium's torque humanoid | `train_walking.py`, `evaluate.py`, `scripts/nav/` | Stand -> walk -> maze; not the current focus |

Numbers, configs and pitfalls of one track do not carry over to the other. Check which one a
request is about first.

## How we work: every change goes through a pull request

`main` only changes by merging a PR. Nobody commits or pushes to `main` directly.

1. **Start from fresh `main`, on a new branch named for the one thing it does:**
   `git switch main && git pull && git switch -c posture-deadband`
2. **Commit as you go** (a commit per logical step, message = what changed and why) and
   **push at least at the end of every work session**: `git push -u origin <branch>`.
   Work that exists only on this laptop is not backed up and nobody can review it.
3. **Open a PR into `main`** as soon as the branch has something to show
   (`gh pr create --base main`). Keep pushing to the same branch; the PR updates itself.
4. **CI must be green** (`.github/workflows/ci.yml`: `ruff check .` + `python -m pytest`).
   Run both locally before pushing.
5. **Merge** (merge commit, not squash) once CI passes and the user agrees the PR is done,
   then delete the branch. The next piece of work starts again at step 1.

One topic per PR: a reward change, a deploy fix and a new eval script are three PRs.
Hardware runs, evals and training results belong in the PR whose code produced them.

**For agents: the user is learning GitHub, so keep them on this workflow.** Before acting,
and briefly (one line, then help), point it out when a request or the repo state deviates
from it, and offer the PR way:
- asked to commit or push to `main`, or about to start work while `main` is checked out
- uncommitted or unpushed work left from an earlier session (check `git status` first)
- new work starting on a branch that belongs to a different topic, or a PR growing a second topic
- merging with CI red or not yet run, or a branch left behind after its PR merged

Do not commit, push, open or merge PRs unless asked, but when asked to "save" or
"ship" work, the answer is a branch + PR, not a commit on `main`.

## Where things are

| Directory | Purpose |
|-----------|---------|
| [`src/environments/`](src/environments/CLAUDE.md) | Gym envs + curricula, feedback law under the policy (`feedback_prior.py`) |
| [`src/robustness/`](src/robustness/CLAUDE.md) | Scenarios (starts, pushes, faults) for training mixes + the eval suite and its score |
| [`src/training/`](src/training/CLAUDE.md) | Experiment files, run dirs, callbacks, standing -> walking transfer |
| [`src/core/`](src/core/CLAUDE.md), [`src/maze/`](src/maze/CLAUDE.md), [`src/agents/`](src/agents/CLAUDE.md), [`src/utils/`](src/utils/CLAUDE.md) | Rewards + commands; mazes + A*; agent wrappers; plots |
| [`scripts/`](scripts/CLAUDE.md) | Entry points at the top level; `deploy/` (Pi), `debug/`, `camera/`, `model/`, `nav/`, `turning/` |
| [`config/`](config/CLAUDE.md) | Base configs, `experiments/`, `stances/`, robot calibration. `archive/` = superseded, never start from it |
| `models/` | MJCF + meshes, scores (`standing/robustness.csv`, `standing/evals/`). Weights are gitignored |
| `runs/`, `logs/`, `data/` | Gitignored: training runs, hardware logs, videos |
| `docs/`, `hardware/`, `tests/` | Design notes, printable parts, tests |

Where new files go:
- a standing or walking variant for the real robot: `config/experiments/`, only the changed keys
- a one-off tool: the matching `scripts/` subfolder, not the top level
- a design note: `docs/`. Session handoffs (`HANDOFF*.md`, `REVIEW*.md`) stay local, gitignored

## Commands

Run from the repo root. On Windows set `PYTHONUTF8=1` first (scripts print non-cp1252 characters).

```bash
ruff check . && python -m pytest                      # what CI runs

# Real robot: experiment -> score -> compare -> film
python scripts/train_standing.py --config config/experiments/<name>.yaml --wandb online   # --dry-run to check it builds
python scripts/eval_standing.py --run runs/<name>
python scripts/compare_models.py
python scripts/validation_video.py --run runs/<name>

# Hardware run: sync (md5) -> tmux on the Pi -> fetch logs -> diagnose
python scripts/robot_run.py run -- --policy-npz models/<bundle>.npz --residual-config config/stances/knee2.yaml

# Humanoid-v5
python scripts/train_walking.py --from-standing --model models/best_standing_model.zip --timesteps 30000000
python scripts/evaluate.py --task walking --model models/walking/final/final_walking_model.zip --record
python scripts/nav/run_maze_nav.py --maze-type corridor --model models/walking/best/model.zip --record
```

## Key numbers

| | Real robot | Humanoid-v5 |
|---|---|---|
| Actions | 17 position targets, EMA tau 0.3 | 17 joint torques |
| Policy obs | 228 (4 frames, proprioceptive only) | 1484 standing, 1495 walking (+11 command block) |
| Control rate | 40 Hz | see env |
| Height | ~0.75 m, ~2 kg | 1.40 m target |
| Judged by | `eval/score` vs hold-pose and the feedback law | `evaluate.py`, `scripts/nav/eval_nav.py` |

Older notes and models may say 1493: that is the 9-dim command block, before yaw was added
(`scripts/nav/expand_obs_dims.py` converts).

## Pitfalls: real robot

- **Judge by `eval/score`, never by training reward**, and compare on the same suite version and the
  same plant. The bar is the no-feedback pose (what an UNTRAINED net also does), then the feedback
  law alone. A network that does not beat the law does not replace it.
- **Phantom self-collision** (fixed 10/16, suite -> standing-v2): the MJCF excluded the LEFT hip-yaw
  link vs the pelvis but not the right, so sim R_hip_roll sat on a stop the robot does not have.
  Every policy from 8/14 to then braced on it and fell sideways on hardware. If a policy works in
  sim and not on the robot, compare each joint's command vs position in sim first.
- **The older plants are too steady**: use `humanoid_real_v2_soleplate_flex.xml` (servo play, 16 cm
  feet, undamped base). Why: header of `config/experiments/flex_plant.yaml`.
- **Resuming a fine-tune**: LR and clip follow SB3's progress, which starts near 0.1 on a resume, so
  it runs at close to the FINAL lr/clip. (The entropy schedule had a related bug, fixed 10/7: older
  fine-tunes ran at ent_coef ~ -0.024.)
- **Calibration files are written on the Pi** (`imu_calib.yaml`, `joint_servo_map.yaml`):
  `robot_run.py` keeps the Pi's copy unless told otherwise. Do not overwrite either side blindly.

## Pitfalls: Humanoid-v5

- **Missing model file**: `training_config.yaml` sets `xml_file: models/custom_humanoid.xml`, which is
  not in git. `xml_file: null` gives the standard Humanoid-v5.
- **VecNormalize mismatch**: always load the `.pkl` that belongs to the model; standing and walking
  have different obs sizes.
- **log_std explosion**: unclamped it can reach ~9 (std ~8000). The training scripts clamp it.
- **Command stat collapse**: VecNormalize can shrink command variance until the policy cannot see
  commands. `CommandStatsProtectorCallback` re-pins those stats every 10k steps.
- **Standing exploit**: walking Stage 0 requires `actual_speed >= 0.5 x commanded_speed`.
- **Reward scale**: walking rewards were cut 10x; large rewards blow up the PPO KL.
- **Value function**: re-initialize it on standing -> walking transfer.
- **Yaw bandwidth**: `reward_yaw_bandwidth` 4.0 paid 91% of the yaw reward for not turning. Now 10.0,
  and the curriculum also gates on yaw error.
