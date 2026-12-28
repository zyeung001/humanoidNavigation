"""Servo zero errors, the landing cost and eval_walking's one-problem-at-a-time test: each of them really does something."""

import contextlib
import io

import numpy as np
import pytest

from scripts.eval_walking import FAULTS, NOMINAL, crooked_imu, run_episodes
from src.environments.periodic_walking_env import DEFAULTS, periodic_terms
from src.environments.real_walking_env import make_real_walking_env
from src.training.experiment import load_experiment

ZERO = np.zeros(17, np.float32)


def _cfg(**over):
    return {**load_experiment("config/experiments/walk_quiet_lean.yaml").task_cfg("standing"), "debug_print_every": 0, **over}


def _env(**over):
    with contextlib.redirect_stdout(io.StringIO()):
        return make_real_walking_env(config=_cfg(**over))


def test_a_wrong_servo_zero_moves_the_joint_and_the_robot_cannot_tell():
    env = _env(**{**NOMINAL, "servo_zero_rand": 0.05}, obs_noise=False, walk_stand_s=[2.0, 2.0])
    plain = _env(**{**NOMINAL, "servo_zero_rand": 0.0}, obs_noise=False, walk_stand_s=[2.0, 2.0])
    np.random.seed(3)
    obs, _ = env.reset(seed=3)
    zero = env._servo_zero.copy()
    assert 0.02 < np.abs(zero).mean() < 0.08 and np.abs(zero).max() <= 0.125 + 1e-6
    assert len(obs) == len(plain.reset(seed=3)[0]) + 17 and env.actor_obs_dim == plain.actor_obs_dim   # critic only
    for _ in range(40):
        env.step(ZERO)
        plain.step(ZERO)
    q, q0 = (e.env.unwrapped.data.qpos[e.act_qposadr] for e in (env, plain))
    arms = slice(11, 17)                                          # hardly loaded: they go where they are sent, plus the error
    np.testing.assert_allclose((q - q0)[arms], zero[arms], atol=0.02)
    seen = env._proprioceptive_features()[6:23] + env.default_joint_pos
    np.testing.assert_allclose(seen, q - zero, atol=0.01)         # what it reads misses the error


def test_hard_landings_cost_and_standing_does_not():
    w = {**DEFAULTS, "landing": 0.3}
    m = dict(on=1.0, swing=np.zeros(2), sole_z=np.zeros(2), lift_quality=0.0, speed=0.0, lateral_speed=0.0, step_gain=np.zeros(2),
             tilt_cos=1.0, roll=0.0, sway=0.0, bob=0.0, slip=0.0, heading=0.0, torso_rate2=0.0, waist_rate2=0.0, posture2=0.0,
             action_rate2=0.0, saturation2=0.0)
    cost = [-periodic_terms({**m, "load": np.array(x)}, w)["landing"] for x in ([0.5, 0.5], [1.4, 0.0], [2.5, 0.0], [9.0, 0.0])]
    assert cost[0] == cost[1] == 0.0 and cost[2] == pytest.approx(0.3) and cost[3] == w["cap"]
    assert periodic_terms({**m, "load": np.array([9.0, 0.0])}, DEFAULTS)["landing"] == 0.0                # off unless asked for


def test_crooked_imu_is_a_rotation_by_that_angle():
    for s in range(4):
        r = crooked_imu(5.0, s)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.degrees(np.arccos(-(r @ [0, 0, -1.0])[2])) == pytest.approx(5.0)


@pytest.mark.parametrize("fault", [f for f in FAULTS if f != "nothing wrong"])
def test_every_fault_changes_the_walk(fault):
    a, b = (run_episodes(_cfg(**NOMINAL, **{}) | over, lambda o: ZERO, [5], 3.0)[0] for over in ({}, FAULTS[fault]))
    assert abs(a["dx_m"] - b["dx_m"]) > 1e-4 and np.isfinite(a["landing_p99_bw"]) and a["landing_p99_bw"] > 1.0
