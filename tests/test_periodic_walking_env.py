"""PeriodicWalkingEnv: the clock reaches the actor, and only stepping pays."""

import contextlib
import io

import numpy as np
import pytest

from src.environments.gait_metrics import gait_metrics
from src.environments.periodic_walking_env import (DEFAULTS, PeriodicWalkingEnv, SwingLog, periodic_terms,
                                                   swing_weight)
from src.environments.real_walking_env import PHASE_DIM, make_real_walking_env
from src.environments.servo_limits import real_command_limits
from src.training.experiment import load_experiment

YAML = "config/experiments/walk_periodic.yaml"


def _env(**over):
    cfg = load_experiment(YAML).task_cfg("standing")
    cfg.update(debug_print_every=0, **over)
    with contextlib.redirect_stdout(io.StringIO()):
        return make_real_walking_env(config=cfg)


@pytest.fixture(scope="module")
def env():
    return _env(walk_stand_s=0.5, obs_noise=False)


def test_the_config_keeps_the_rules_it_was_given():
    cfg = load_experiment(YAML).task_cfg("standing")
    assert cfg["feedback_prior"] == {"R_knee": {"pg_x": 0.5, "gyro_y": 0.8}, "L_knee": {"pg_x": 0.5, "gyro_y": 0.8}}
    assert cfg["clip_to_servo_limits"] is True and cfg["walk_friction_range"] == [0.3, 1.5]
    assert cfg["action_smoothing_tau"] == 0.3                # the deployed command filter
    assert cfg["push_enabled"] is False and not cfg.get("critic_warmup")
    assert "walk_reference" not in cfg


def test_swing_windows_alternate_and_never_overlap():
    ph = np.linspace(0, 1, 401)[:-1]
    r = np.array([swing_weight(p, 0.0, 0.4, 0.05) for p in ph])
    left = np.array([swing_weight(p, 0.5, 0.4, 0.05) for p in ph])
    assert r.max() == left.max() == 1.0 and not np.any((r > 0) & (left > 0))
    np.testing.assert_allclose(np.roll(r, 200), left, atol=1e-9)
    assert np.mean((r == 0) & (left == 0)) == pytest.approx(0.2, abs=0.02)   # both feet down


def test_the_actor_sees_the_clock_and_not_the_privileged_block(env):
    """The privileged critic's block is appended after the actor's obs; the clock must land before it."""
    assert isinstance(env, PeriodicWalkingEnv)
    n = env.frozen_obs_dim
    assert env.actor_obs_dim == n + PHASE_DIM == 231
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (231 + env.privileged_dim,)
    assert obs[n + 2] == 0.0                                 # still standing
    for _ in range(30):
        obs, *_ = env.step(np.zeros(17, np.float32))
    ph = 2 * np.pi * env.phase(env.gait_time_s)
    np.testing.assert_allclose(obs[n:n + 3], [np.sin(ph), np.cos(ph), 1.0], atol=1e-5)
    np.testing.assert_allclose(obs[231:], env._privileged_state(), atol=1e-5)


def test_either_foot_can_step_first(env):
    starts = set()
    for s in range(12):
        np.random.seed(s)
        env.reset(seed=s)
        starts.add(env.phase(0.0))
    assert starts == {0.0, 0.5}


def test_commands_stay_inside_the_real_servo_limits(env):
    lo, hi = real_command_limits("config/archive/joint_servo_map_30deg.yaml", 17)
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(40):
        env.step(rng.uniform(-3, 3, 17).astype(np.float32))
        assert np.all(env.prev_action >= lo - 1e-5) and np.all(env.prev_action <= hi + 1e-5)
    assert env._saturation2() > 0.0


def test_foot_loads_add_up_to_the_body_weight():
    e = _env(domain_rand=False, obs_noise=False, walk_stand_s=5.0)
    e.reset(seed=2)
    loads = []
    for _ in range(80):
        e.step(np.zeros(17, np.float32))
        loads.append(e.foot_loads())
    mean = np.mean(loads[40:], axis=0)
    assert mean.sum() == pytest.approx(1.0, abs=0.05) and mean.min() > 0.3


def test_standing_still_ends_as_missed_steps(env):
    """The run-1 exploit: keeping your balance without stepping must not last."""
    np.random.seed(3)
    env.reset(seed=3)
    for k in range(400):
        _, r, term, _, info = env.step(np.zeros(17, np.float32))
        assert r == pytest.approx(sum(v for n, v in info.items() if n.startswith("reward/")), abs=1e-5)
        if term:
            break
    assert term and info["termination_cause"] == "missed_step"
    assert k * env._control_dt < 0.5 + 7 * env.ref.period and info["walk_lifted_R"] == 0


def _still(swing=(0.8, 0.0), **over):
    m = dict(on=1.0, swing=np.array(swing), load=np.array([0.5, 0.5]), sole_z=np.zeros(2), lift_quality=0.0,
             speed=0.0, lateral_speed=0.0, step_gain=np.zeros(2), tilt_cos=1.0, roll=0.0, sway=0.0, bob=0.0,
             slip=0.0, heading=0.0, torso_rate2=0.0, waist_rate2=0.0, posture2=0.0, action_rate2=0.0,
             saturation2=0.0)
    m.update(over)
    return m


def _total(m):
    return sum(periodic_terms(m, DEFAULTS).values())


def test_each_stage_on_the_way_to_a_step_pays_more_than_the_last():
    still = _total(_still())
    shifted = _total(_still(load=np.array([0.2, 0.8]), sway=0.02, roll=np.radians(3), slip=0.02))
    first_mm = _total(_still(load=np.array([0.0, 1.0]), sole_z=np.array([0.003, 0.0]), sway=0.02, roll=np.radians(3)))
    lifted = _total(_still(load=np.array([0.0, 1.0]), sole_z=np.array([0.015, 0.0]), sway=0.02, roll=np.radians(3),
                           lift_quality=1.0, speed=0.06, bob=0.004, torso_rate2=0.25))
    assert 0.0 < still < shifted < first_mm < lifted


def test_a_shuffle_earns_nothing_for_its_speed_and_pays_for_its_slide():
    assert periodic_terms(_still(speed=0.06), DEFAULTS)["speed"] == 0.0
    assert _total(_still(speed=0.06, slip=0.06)) < _total(_still())


@pytest.mark.parametrize("bad", [dict(sway=0.05), dict(bob=0.015), dict(roll=np.radians(12)), dict(slip=0.1),
                                 dict(torso_rate2=1.0)])
def test_what_was_rejected_on_video_costs(bad):
    assert _total(_still(**bad)) < _total(_still()) - 0.3


def test_swing_log_judges_each_window_once():
    log = SwingLog(lift_m=0.005)
    for z in (0.0, 0.008, 0.0):
        log.update([True, False], [z, 0.02])                 # the left foot's lift is outside its window
    log.update([False, True], [0.0, 0.001])
    assert list(log.swings) == [1, 0] and list(log.lifted) == [1, 0]
    log.update([False, False], [0.0, 0.0])
    assert list(log.swings) == [1, 1] and list(log.missed_in_a_row) == [0, 1]


def test_unknown_reward_keys_are_refused():
    with pytest.raises(ValueError):
        _env(walk_periodic={"swai": 1.0})
    with pytest.raises(ValueError):
        _env(walk_gait="hop")


def test_sway_and_bob_ignore_drift():
    t = np.arange(0, 14, 0.025)
    rec = {k: np.zeros(len(t)) for k in ("roll", "waist_roll", "waist_pitch", "torso_rate", "sole_z_L")}
    rec["com_y"] = 0.02 * np.sin(2 * np.pi * t / 0.7) + 0.05 * t           # +-2 cm, walking off sideways
    rec["com_z"] = np.full(len(t), 0.4)
    rec["sole_z_R"] = np.where((t % 0.7) < 0.28, 0.015, 0.0)
    g = gait_metrics(rec, 0.7, 0.025)
    assert g["sway_cm"] == pytest.approx(4.0, abs=0.3) and g["bob_cm"] == pytest.approx(0.0, abs=1e-6)
    slow = gait_metrics({**rec, "com_y": 0.05 * np.sin(2 * np.pi * t / 2.0)}, 0.7, 0.025)
    assert slow["sway_cm"] > 9.0                              # a slow hip sway must not be averaged away
    assert g["air_R_pct"] == pytest.approx(40, abs=3) and g["air_L_pct"] == 0.0
    assert np.isnan(gait_metrics({k: v[:10] for k, v in rec.items()}, 0.7, 0.025)["sway_cm"])


def test_torso_lean_is_charged_beyond_the_free_band_only():
    m = dict(on=1.0, swing=np.zeros(2), load=np.full(2, 0.5), sole_z=np.zeros(2), lift_quality=0.0, speed=0.0,
             lateral_speed=0.0, step_gain=np.zeros(2), tilt_cos=1.0, roll=0.0, sway=0.0, bob=0.0, slip=0.0,
             heading=0.0, torso_rate2=0.0, waist_rate2=0.0, posture2=0.0, action_rate2=0.0, saturation2=0.0)
    w = {**DEFAULTS, "torso_lean": 10.0, "torso_lean_rate": 0.1}
    lean = {**m, "torso_lean": np.radians(28.0), "torso_lean_rate": -2.0}
    assert periodic_terms(lean, DEFAULTS)["torso_lean"] == 0.0          # off unless asked for
    assert periodic_terms({**m, "torso_lean": np.radians(17.0)}, w)["torso_lean"] == 0.0
    assert periodic_terms(lean, w)["torso_lean"] == pytest.approx(-10.0 * np.radians(10.0) ** 2)
    assert periodic_terms(lean, w)["torso_lean_rate"] == pytest.approx(-0.4)
