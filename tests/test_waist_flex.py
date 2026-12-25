"""The waist spring varies per robot, and the torso is measured in the world, not at the waist servo."""

import contextlib
import io

import mujoco
import numpy as np
import pytest

from src.environments.real_walking_env import make_real_walking_env
from src.training.experiment import load_experiment


def _env(**over):
    cfg = load_experiment("config/experiments/walk_inward_sole.yaml").task_cfg("standing")
    cfg.update(debug_print_every=0, **over)
    with contextlib.redirect_stdout(io.StringIO()):
        return make_real_walking_env(config=cfg)


def test_waist_stiffness_is_drawn_per_episode_from_nominal():
    env, plain = _env(waist_flex_rand_range=[1.0, 50.0]), _env()
    m = env.env.unwrapped.model
    j = m.joint("waist_flex_roll_j").id
    k0 = plain.env.unwrapped.model.jnt_stiffness[j]
    seen = []
    for s in range(40):
        np.random.seed(s)
        obs, _ = env.reset(seed=s)
        seen.append(m.jnt_stiffness[j] / k0)
        assert obs[-1] == pytest.approx(np.log(seen[-1]), abs=1e-5)       # the critic is told, last entry
        assert m.dof_damping[m.jnt_dofadr[j]] == pytest.approx(
            plain.env.unwrapped.model.dof_damping[m.jnt_dofadr[j]] * np.sqrt(seen[-1]))
    assert min(seen) >= 1.0 and max(seen) <= 50.0 and 3.5 < np.median(seen) < 14.0      # log-uniform: ~7
    assert env.observation_space.shape[0] == plain.observation_space.shape[0] + 1 == len(obs)
    assert env.actor_obs_dim == plain.actor_obs_dim                        # the robot's policy is not told


def test_torso_lean_counts_the_waist_spring():
    env = _env()
    env.reset(seed=0)
    m, d = env.env.unwrapped.model, env.env.unwrapped.data
    d.qpos[3:7], d.qvel[:] = [1, 0, 0, 0], 0.0
    for name in ("Revolute 22", "waist_flex_roll_j"):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = 0.0
    mujoco.mj_forward(m, d)
    at_rest = env.torso_lean()[0]
    d.qpos[m.jnt_qposadr[m.joint("waist_flex_roll_j").id]] = 0.3
    d.qvel[m.jnt_dofadr[m.joint("waist_flex_roll_j").id]] = 1.0
    mujoco.mj_forward(m, d)
    lean, rate = env.torso_lean()
    assert abs(lean - at_rest) == pytest.approx(0.3, abs=0.02) and abs(rate) == pytest.approx(1.0, abs=0.02)
    assert np.sign(rate) == np.sign(lean - at_rest)
