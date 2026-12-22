# Humanoid Navigation

Reinforcement learning for a small 3D-printed humanoid: train it in MuJoCo, score it on a fixed
set of pushes and faults, and run the result on the real robot.

<img src="docs/images/humanoid_real_v2.png" width="420" alt="MuJoCo model of the 17-servo humanoid">

The robot has 17 servos, stands about 0.75 m tall and weighs about 2 kg. A Raspberry Pi runs the
40 Hz control loop using only NumPy.

## Where the project is now

| Track | Status |
|-------|--------|
| **Real robot, standing** | Runs on hardware. The best controller so far is a small hand-written feedback law on the knees. No PPO policy has beaten it yet. |
| **Real robot, walking** | In progress, in simulation only ([PR #57](https://github.com/zyeung001/humanoidNavigation/pull/57)). |
| **Simulated Humanoid-v5** | The project's first track: stand, walk on command, then find a way through mazes. Not the current focus. |

## What we know so far

Standing controllers are scored by `scripts/eval_standing.py`: 19 scenarios (pushes, kicks, leans,
sensor and servo faults) at fixed seeds. The score is the average percentage of a 15 s test spent
upright, so 100 means it never fell.

| Controller (suite `standing-v2`, original 12 cm feet) | Score |
|---|---|
| Hip feedback law, no network | 74.8 ± 2.7 |
| Hold a straight pose, no feedback | 68.6 ± 3.1 |
| Hold the measured hardware pose, no feedback | 60.9 ± 2.0 |
| PPO, 215M steps | 16.0 ± 0.5 |
| PPO, 195M steps | 14.1 ± 0.7 |

- **The two PPO policies had learned to lean on a bug.** The simulated right hip rested against a
  stop the real robot does not have. They fell sideways on hardware, and in simulation once the bug
  was fixed.
- **Holding still is the bar to beat.** An untrained network scores the same as the straight pose,
  so a policy that cannot beat it is not balancing.
- **A better simulator changed the answer.** The model now includes the play measured in the robot's
  legs and its new 16 cm feet. On that model the hip law makes things worse and a knee law helps.
  Scores on the two models are not comparable.

The full history is in the [pull requests](https://github.com/zyeung001/humanoidNavigation/pulls?q=is%3Apr)
and in the header of each file in `config/experiments/`.

## Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt     # or: make setup   (Linux/macOS, creates .venv)
python -m pytest                    # check the install
```

On Windows, set `PYTHONUTF8=1` first; several scripts print characters the default console
encoding rejects.

## Real robot

```bash
# Train. An experiment file is a base config plus only the keys that change.
python scripts/train_standing.py --config config/experiments/flex_plant_v2.yaml

# Score a run, then rank everything scored so far
python scripts/eval_standing.py --run runs/<name>
python scripts/compare_models.py

# Export the knee law for the robot, then run it from the laptop
python scripts/deploy/export_policy.py --prior-only --pose-from-config \
    --config config/experiments/flex_plant_v2.yaml --out models/kneelaw.npz
python scripts/robot_run.py run -- --policy-npz models/kneelaw.npz \
    --residual-config config/stances/knee2.yaml
```

`robot_run.py` copies the files to the Pi, checks them, runs the controller, then fetches the logs
and writes a report. Read [scripts/deploy/README.md](scripts/deploy/README.md) before powering the
servos.

## Simulated Humanoid-v5: walking and mazes

Standing trains first, walking starts from the standing policy, and a planner (A* plus pure pursuit)
steers the walker through a maze. A second version trains one policy end to end; its design is in
[docs/NAVIGATION_REBUILD_PLAN.md](docs/NAVIGATION_REBUILD_PLAN.md). The training recipe is
[config/README.md](config/README.md).

```bash
python scripts/nav/run_maze_nav.py --maze-type corridor --model models/walking/best/model.zip --record
```

Two things to know on a fresh clone:

- Trained walking weights are not in git, so train a walker before running a maze.
- `config/training_config.yaml` points at `models/custom_humanoid.xml`, which is not in git either.
  Set `xml_file: null` in its `standing:` and `walking:` sections to use the standard Humanoid-v5.

## Layout

| Path | What is in it |
|------|---------------|
| `src/environments/` | Gym environments: standing, walking, turning, mazes |
| `src/robustness/` | The scenarios, the score and the validation video |
| `src/training/` | Experiment files, callbacks, logging, transfer between tasks |
| `src/core/`, `src/maze/` | Rewards and commands; maze generation and planning |
| `scripts/` | Entry points: train, score, compare, film, run the robot |
| `scripts/deploy/` | The code that runs on the Pi, plus calibration tools |
| `scripts/debug/`, `scripts/camera/` | Diagnose a hardware run; measure it from a phone video |
| `scripts/model/`, `scripts/nav/`, `scripts/turning/` | Robot model tools; maze navigation; turning study |
| `config/` | Base configs, experiments, stances, robot calibration |
| `models/` | Robot models (MJCF and meshes) and recorded scores |
| `docs/`, `hardware/`, `tests/` | Design notes; printable parts; tests |

Folders with their own `CLAUDE.md` have the detailed notes. They are written for coding agents and
work just as well for people.

## Contributing

`main` changes only through pull requests, and `ruff check .` and `python -m pytest` must pass.
[CLAUDE.md](CLAUDE.md) has the workflow.
