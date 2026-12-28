"""walk_quiet_lean: the config keeps the rules it was given and an untrained policy already steps."""

import contextlib
import io

import mujoco
import numpy as np
import yaml

from src.environments.real_walking_env import make_real_walking_env
from src.environments.servo_limits import real_command_limits
from src.training.experiment import load_experiment

YAML = "config/experiments/walk_quiet_lean.yaml"


def _cfg(**over):
    return dict(load_experiment(YAML).task_cfg("standing"), debug_print_every=0, **over)


def test_the_config_keeps_the_rules_it_was_given():
    cfg, old = _cfg(), load_experiment("config/experiments/walk_inward_sole.yaml").task_cfg("standing")
    knees = {k: v for k, v in cfg["feedback_prior"].items() if k.endswith("knee")}
    assert knees == old["feedback_prior"] and cfg["feedback_prior_deadband"] == old["feedback_prior_deadband"]
    assert cfg["clip_to_servo_limits"] is True and cfg["walk_friction_range"] == [0.3, 1.5]
    assert cfg["waist_flex_rand_range"][0] <= 1.0 and cfg["waist_flex_rand_range"][1] >= 50.0
    assert cfg["walk_periodic"]["torso_lean"] > 0 and cfg["walk_periodic"]["torso_lean_rate"] > 0
    # the map and the model are one pair, in one joint order
    names = [[j["mjcf"] for j in yaml.safe_load(open(p, encoding="utf-8"))["joints"]]
             for p in (cfg["joint_map"], "config/joint_servo_map.yaml")]
    m = mujoco.MjModel.from_xml_path(cfg["xml_file"])
    assert names[0] == names[1] == [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)]
    # hip-roll feedback is mirrored left to right
    r, le = cfg["feedback_prior"]["R_hip_roll"], cfg["feedback_prior"]["L_hip_roll"]
    assert {k: -v for k, v in r.items()} == le


def test_the_motion_fits_the_robot():
    cfg = _cfg()
    ref = np.load(cfg["walk_reference"])
    lo, hi = real_command_limits(cfg["joint_map"], 17)
    assert ref["q"].shape == (48, 17) and float(ref["period_s"]) == cfg["walk_period_s"] == 1.2
    assert np.all(ref["q"] >= lo - 1e-5) and np.all(ref["q"] <= hi + 1e-5)
    np.testing.assert_allclose(ref["q"][:, [12, 15]], np.tile([-0.262, 0.262], (48, 1)), atol=2e-3)      # arms out
    assert np.abs(np.degrees(ref["q"][:, [3, 7]])).max() < 60                                               # no folded knees


def test_an_untrained_policy_already_steps():
    with contextlib.redirect_stdout(io.StringIO()):
        env = make_real_walking_env(config=_cfg(walk_missed_step_terminate=False))
    lifted, up = np.zeros(2), 0
    for s in range(6):
        np.random.seed(s)
        env.reset(seed=s)
        for _ in range(400):
            _, _, term, _, _ = env.step(np.zeros(17, np.float32))
            if term:
                break
        up += not term
        lifted += env.swing_log.lifted
    assert up >= 3 and lifted.min() >= 5, (up, lifted)
