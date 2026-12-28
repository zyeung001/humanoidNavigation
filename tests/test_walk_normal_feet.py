"""walk_normal_feet: the user's own feet, an even step, the rules kept, and an untrained policy already steps."""

import contextlib
import io

import mujoco
import numpy as np

from src.environments.real_walking_env import make_real_walking_env
from src.environments.servo_limits import real_command_limits
from src.training.experiment import load_experiment

YAML = "config/experiments/walk_normal_feet.yaml"
MIRROR = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 14, 15, 16, 11, 12, 13]                # left <-> right, action order
SIGN = np.array([1, -1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, -1.0])


def _cfg(**over):
    return dict(load_experiment(YAML).task_cfg("standing"), debug_print_every=0, **over)


def test_the_config_keeps_the_rules_it_was_given():
    cfg, old = _cfg(), load_experiment("config/experiments/walk_inward_sole.yaml").task_cfg("standing")
    prior = cfg["feedback_prior"]
    assert {k: v for k, v in prior.items() if k.endswith("knee")} == old["feedback_prior"]
    assert prior["L_hip_roll"] == {k: -v for k, v in prior["R_hip_roll"].items()}
    assert cfg["walk_friction_range"] == [0.3, 1.5] and cfg["clip_to_servo_limits"] is True
    m = mujoco.MjModel.from_xml_path(cfg["xml_file"])
    sole = next(g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "foot_R" and m.geom_contype[g])
    np.testing.assert_allclose(sorted(2 * m.geom_size[sole])[1:], [0.08, 0.16], atol=1e-6)      # the feet on the robot


def test_the_faults_are_on():
    cfg = _cfg()
    mix = cfg["training_scenarios"]["mix"]
    assert cfg["servo_zero_rand"] > 0 and cfg["flex_rand_range"] == [0.85, 1.45] and abs(sum(mix.values()) - 1) < 1e-9
    assert all(mix[k] > 0 for k in ("sensor_faults", "slow_plant", "torso_pushes", "everything"))
    assert cfg["walk_periodic"]["landing"] > 0 and cfg["walk_periodic"]["torso_lean_rate"] > 0


def test_the_step_is_even_left_and_right():
    cfg = _cfg()
    ref = np.load(cfg["walk_reference"])
    q = ref["q"] - np.array(cfg["residual_baseline"])
    half = len(q) // 2
    other = np.roll(q, -half, axis=0)[:, MIRROR] * SIGN
    assert len(q) == 26 and np.degrees(np.abs(q - other)).max() < 3.0            # up to the small trim for the weight
    assert abs(np.degrees(ref["q"][:, 8].mean())) < 2.0
    lo, hi = real_command_limits(cfg["joint_map"], 17)
    assert np.all(ref["q"] >= lo - 1e-5) and np.all(ref["q"] <= hi + 1e-5)


def test_an_untrained_policy_already_steps():
    with contextlib.redirect_stdout(io.StringIO()):
        env = make_real_walking_env(config=_cfg(walk_missed_step_terminate=False))
    lifted, up = np.zeros(2), 0
    for s in range(6):
        np.random.seed(s)
        env.reset(seed=s)
        for _ in range(320):
            _, _, term, _, _ = env.step(np.zeros(17, np.float32))
            if term:
                break
        up += not term
        lifted += env.swing_log.lifted
    assert up >= 2 and lifted.min() >= 8, (up, lifted)
