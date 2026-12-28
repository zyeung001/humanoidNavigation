"""Walking on the same soles mounted 31 mm inward: the model, one foot on the other, and the config."""

import contextlib
import io

import mujoco
import numpy as np
import pytest

from scripts.debug.make_flex_model import build
from src.environments.periodic_walking_env import DEFAULTS, periodic_terms
from src.environments.real_walking_env import make_real_walking_env
from src.training.experiment import load_experiment

YAML = "config/experiments/walk_inward_sole.yaml"
XML = "models/humanoid_real_v2_soleplate_inward_flex.xml"


def _sole(m, side):
    b = m.body(f"foot_{side}").id
    return next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g])


def _env(**over):
    cfg = load_experiment(YAML).task_cfg("standing")
    cfg.update(debug_print_every=0, **over)
    with contextlib.redirect_stdout(io.StringIO()):
        return make_real_walking_env(config=cfg)


@pytest.fixture(scope="module")
def env():
    return _env(walk_stand_s=0.5, obs_noise=False, domain_rand=False, actuator_rand=False, flex_rand_range=None,
                flex_damping_rand_range=None, actuator_profile_jitter=0.0, residual_baseline_rand=0.0,
                walk_friction_range=[1.0, 1.0])


def test_only_the_sole_position_changed():
    old = mujoco.MjModel.from_xml_path("models/humanoid_real_v2_soleplate_flex.xml")
    new = mujoco.MjModel.from_xml_path(XML)
    for side, sign in (("R", 1), ("L", -1)):
        g = _sole(new, side)
        np.testing.assert_allclose(new.geom_size[g], old.geom_size[g])
        np.testing.assert_allclose(new.geom_pos[g] - old.geom_pos[g], [0, sign * 0.031, 0], atol=1e-6)
    np.testing.assert_allclose(new.body_mass, old.body_mass)
    np.testing.assert_allclose(new.jnt_range, old.jnt_range)


def test_the_model_file_is_what_the_script_writes():
    assert build(7.0, 7.0 * 0.177 / 8, sole_in=0.031) == open(XML).read()


def test_the_config_keeps_the_rules_it_was_given():
    cfg = load_experiment(YAML).task_cfg("standing")
    old = load_experiment("config/experiments/walk_periodic.yaml").task_cfg("standing")
    assert cfg["xml_file"] == XML
    for k in ("feedback_prior", "feedback_prior_deadband", "clip_to_servo_limits", "walk_friction_range",
              "action_smoothing_tau", "actuator_profiles"):
        assert cfg[k] == old[k]
    assert cfg["clip_to_servo_limits"] is True and cfg["walk_friction_range"] == [0.3, 1.5]


def test_a_foot_pressed_on_the_other_is_not_lifted():
    env = _env(walk_stand_s=9.0, obs_noise=False, domain_rand=False, walk_friction_range=[0.05, 0.05])
    env.reset(seed=0)
    env.step(np.zeros(17, np.float32))
    assert not env.feet_touching()
    pull = np.zeros(17, np.float32)
    pull[[0, 4]] = 0.25                                      # both hip rolls inward, on a slippery floor
    for _ in range(80):
        _, _, _, _, info = env.step(pull)
        if env.feet_touching():
            break
    assert env.feet_touching() and env.sole_heights().max() <= 0.0 and info["walk_feet_touch"] == 1.0


def test_an_untrained_policy_already_steps(env):
    """Zero action walks the motion under the policy: both feet lift inside their swing windows."""
    np.random.seed(0)
    env.reset(seed=0)
    env._phase0 = 0.0
    for _ in range(int(9 * 1.6 / env._control_dt)):
        _, _, term, _, _ = env.step(np.zeros(17, np.float32))
        if term:
            break
    assert env.swing_log.lifted.min() >= 2, (env.swing_log.lifted, env.swing_log.swings)


def test_touching_feet_cost():
    m = dict(on=1.0, swing=np.zeros(2), load=np.full(2, 0.5), sole_z=np.zeros(2), lift_quality=0.0, speed=0.0,
             lateral_speed=0.0, step_gain=np.zeros(2), tilt_cos=1.0, roll=0.0, sway=0.0, bob=0.0, slip=0.0,
             heading=0.0, torso_rate2=0.0, waist_rate2=0.0, posture2=0.0, action_rate2=0.0, saturation2=0.0)
    assert periodic_terms(m, DEFAULTS)["touch"] == 0.0       # and envs that do not measure it still work
    assert periodic_terms({**m, "touch": 1.0}, DEFAULTS)["touch"] <= -1.0
