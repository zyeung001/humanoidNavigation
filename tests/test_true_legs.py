"""walk_true_legs: legs that move as the robot's do, the robot's sensing, and the forward moment it seems to feel."""
import contextlib
import io
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from src.environments.imu_tilt import TiltEstimate
from src.environments.real_walking_env import make_real_walking_env
from src.environments.standing_env import StandingEnv
from src.training.experiment import load_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "deploy"))
import walk_control as wc  # noqa: E402

CFG = str(ROOT / "config" / "experiments" / "walk_true_legs.yaml")
QUIET = dict(domain_rand=False, actuator_rand=False, actuator_profile_jitter=0.0, debug_print_every=0)


def _env(**over):
    cfg = {**load_experiment(CFG).task_cfg("standing"), **QUIET, **over}
    with contextlib.redirect_stdout(io.StringIO()):
        return make_real_walking_env(config=cfg)


def _reset(env, seed=3):
    np.random.seed(seed)
    return env.reset(seed=seed)[0]


def test_hanging_joints_follow_the_step_cycle_as_the_robots_did():
    """12/28, hanging, 0.65 s cycle: hips and knees x0.74-1.02 of the command, 87-119 ms late; waist roll x0.90-0.95, 75-87 ms."""
    env = _env()
    _reset(env)
    m, dt, w = env.env.unwrapped.model, env._control_dt, 2 * np.pi / 0.65
    sub = int(round(dt / m.opt.timestep))
    for j in (0, 2, 3, 4, 6, 7, 8):
        _reset(env)
        d = mujoco.MjData(m)
        d.qpos[2], base = 1.5, None
        base = d.qpos[:7].copy()
        q0, t, q = env.residual_baseline.copy(), np.arange(0, 3.9, dt), []
        env._servo_state = q0.copy()
        for i in range(len(env._lag_buffer)):
            env._lag_buffer[i][:] = q0
        d.qpos[env.act_qposadr] = q0
        for x in t:
            cmd = q0.copy()
            cmd[j] += 0.12 * np.sin(w * x)
            q.append(d.qpos[env.act_qposadr[j]])
            d.ctrl[:] = env._apply_actuator_lag(cmd)
            for _ in range(sub):
                mujoco.mj_step(m, d)
                d.qpos[:7], d.qvel[:6] = base, 0.0
        k = t >= 1.3
        z = 2 * np.mean((np.array(q)[k] - np.mean(np.array(q)[k])) * np.exp(-1j * w * t[k])) / (0.12 * -1j)
        late = -np.angle(z) / w * 1000
        # Hanging, the leg rests on one side of the hip-roll play and swings on its bend: 0.69-0.93 over the range drawn. The looseness
        # was fitted to the robot STANDING (its hips follow, its body hardly rocks), so the hip rolls get a wider band here.
        assert (0.65 if j in (0, 4) else 0.74) <= abs(z) <= 1.05 and 70 <= late <= 120, (j, abs(z), late)


def test_training_tilt_is_the_robots_filter():
    ours, theirs, rng = TiltEstimate(1.0), wc.TiltFilter(1.0), np.random.default_rng(0)
    for _ in range(200):
        a, w = np.array([0.0, 0.0, 1.0]) + 0.4 * rng.standard_normal(3), rng.standard_normal(3)
        np.testing.assert_allclose(ours.update(a, w, 0.025), theirs.update(np.clip(a, -2, 2), w, 0.025), atol=1e-6)


def test_training_tilt_reads_a_still_robot_right_and_is_jolted_by_steps():
    env = _env(obs_noise=False, obs_delay_ms=None, walk_stand_s=[2.0, 2.0], training_scenarios=None)
    _reset(env)
    err = []
    for _ in range(160):
        obs, _, term, _, _ = env.step(np.zeros(17, np.float32))
        true = env._projected_gravity(env.env.unwrapped.data.qpos[3:7])
        est = env._tilt_estimate.g
        err.append(np.degrees(np.arccos(np.clip(true @ est, -1, 1))))
        if term:
            break
    assert np.mean(err[60:80]) < 1.5
    assert max(err[80:]) > 0.3


@pytest.mark.parametrize("yaw", [0.0, 1.2])
def test_the_moment_pitches_forward_fades_in_and_the_critic_sees_it(yaw):
    env = _env(walk_pitch_moment=[0.3, 0.3], walk_stand_s=[0.5, 0.5], walk_twist_moment=[0.1, 0.1])
    obs = _reset(env)
    assert obs.shape == env.observation_space.shape
    assert obs[-1] == pytest.approx(5 * 0.3)                         # the critic's last entry; the actor's part stops before it
    assert env.actor_obs_dim == 228 + 3
    d = env.env.unwrapped.data
    seen = []
    for _ in range(50):
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        env.step(np.zeros(17, np.float32))
        seen.append(d.xfrc_applied[1].copy())
    seen = np.array(seen)
    assert np.all(seen[:19] == 0.0)
    np.testing.assert_allclose(seen[-1], [0, 0, 0, -0.3 * np.sin(yaw), 0.3 * np.cos(yaw), 0.1], atol=0.02)
    _reset(env)
    assert np.all(d.xfrc_applied[1] == 0.0)


def test_the_network_is_off_while_standing_and_fades_in():
    a = np.full(17, 0.05, np.float32)
    env = _env(walk_stand_s=[0.5, 0.5], obs_noise=False)
    ref = _env(walk_stand_s=[0.5, 0.5], obs_noise=False)
    _reset(env)
    _reset(ref)
    diff = []
    for _ in range(50):
        env.step(a)
        ref.step(np.zeros(17, np.float32))
        diff.append(np.abs(env.prev_action - ref.prev_action).max())
    assert max(diff[:19]) == 0.0 and diff[24] < diff[-1] and diff[-1] > 0.02


def test_the_older_configs_are_untouched():
    cfg = load_experiment(str(ROOT / "config" / "experiments" / "walk_normal_feet.yaml")).task_cfg("standing")
    assert not {"hip_play_deg", "hip_bend_nm", "walk_turn_gain", "walk_lean_gain", "walk_twist_moment", "walk_side_weight_mm", "walk_pitch_moment", "obs_tilt_filter_s", "walk_network_fade", "walk_leg_slow_s"} & set(cfg)
    assert cfg["actuator_profiles"] == "config/measured_actuator.yaml"


def test_the_bundle_turns_the_leg_slow_down_off(tmp_path):
    from export_policy import walking_gait
    new, old = walking_gait(CFG), walking_gait(str(ROOT / "config" / "experiments" / "walk_normal_feet.yaml"))
    strip = lambda g: {k[5:]: v for k, v in g.items()}  # noqa: E731
    assert wc.WalkGait(**strip(new)).leg_slow_s == 0.0
    assert wc.WalkGait(**strip(old)).leg_slow_s == wc.LEG_SLOW_S
    g = wc.WalkGait(**strip(new))
    assert (g.turn_gain, g.lean_gain, g.lean_adjust) == tuple(wc.STEADY[k] for k in ("turn_gain", "lean_gain", "lean_adjust"))
    assert not {"gait_turn_gain", "gait_lean_gain"} & set(old) and wc.WalkGait(**strip(old)).lean_gain == 0.0


def test_the_deploy_code_is_this_env_frame_for_frame(monkeypatch):
    """Same sensors in -> the same command out, with the network fading in as the robot fades it."""
    import numpy_policy
    from deploy_standing import ObsBuilder
    from export_policy import prior_deadband, prior_gain, walking_gait
    from sim_real_map import SimRealMap
    rng = np.random.default_rng(0)
    gait = walking_gait(CFG)
    pol = numpy_policy.NumpyPolicy([(rng.normal(0, 0.05, (32, 231)).astype(np.float32), rng.normal(size=32).astype(np.float32))],
                                   rng.normal(0, 0.03, (17, 32)).astype(np.float32), np.zeros(17, np.float32),
                                   np.zeros(231, np.float32), np.ones(231, np.float32), 50.0, 1e-8, prior_gain(CFG), prior_deadband(CFG), gait)
    env = _env(obs_noise=False, obs_encoder_quant=0.0, obs_jvel_clamp=1e3, obs_delay_ms=None, servo_zero_rand=1e-9,
               walk_twist_moment=[0.3, 0.3], walk_pitch_moment=[0.2, 0.2], training_scenarios=None,
               residual_baseline_rand=0.0, walk_missed_step_terminate=False)
    sent, lag = [], StandingEnv._apply_actuator_lag                   # what the servos get: the knee correction is not in prev_action
    monkeypatch.setattr(StandingEnv, "_apply_actuator_lag", lambda self, cmd: (sent.append(np.array(cmd)), lag(self, cmd))[1])
    walked, turned, bent = 0, 0.0, 0.0
    for seed in range(3):
        obs = _reset(env, seed)
        m = SimRealMap(str(ROOT / "config" / "joint_servo_map.yaml"))
        g = wc.WalkGait(**{k[5:]: v for k, v in gait.items()}, left_first=env._phase0 == 0.5)
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, env._control_dt, jvel_alpha=1.0, jvel_clamp=0), g)
        assert ctrl.leg_slow_s == 0.0
        ctrl.builder.last_action = np.zeros(17, np.float32)
        for _ in range(110):
            f = obs[171:228]
            _, applied = ctrl.step(f[:3], f[3:6], f[6:23], env.gait_time_s)
            np.testing.assert_allclose(ctrl.obs, obs[:231], atol=1e-5)
            walked += env.gait_time_s > 0
            obs, _, term, _, _ = env.step(pol.predict(obs[:231]))
            np.testing.assert_allclose(ctrl.builder.last_action, env.prev_action, atol=1e-5)
            np.testing.assert_allclose(applied, sent[-1], atol=1e-5)
            turned, bent = max(turned, abs(env._turn_swing)), max(bent, abs(env._knee_extra))
            if term:
                break
    assert walked > 60 and turned > 0.002 and bent > 0.01


def test_the_loose_model_is_the_true_one_plus_play_and_bend():
    from scripts.model.make_loose_legs import loosen, widen_home
    src = ROOT / "models" / "humanoid_real_cad_true_legs.xml"
    made = widen_home(loosen(src.read_text(encoding="utf-8")), src)
    assert made == (ROOT / "models" / "humanoid_real_cad_loose_legs.xml").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["true", "loose"])
def test_joint_angles_are_measured_from_the_robots_zeros(name):
    """The home keyframe has one number per coordinate: MuJoCo pads a short one silently and shifts every joint after the gap."""
    from sim_real_map import SimRealMap
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / f"humanoid_real_cad_{name}_legs.xml"))
    home = m.key_qpos[0][m.jnt_qposadr[m.actuator_trnid[:, 0]]]
    np.testing.assert_allclose(home, SimRealMap(str(ROOT / "config" / "joint_servo_map.yaml")).default_joint_pos, atol=1e-6)


def test_each_episode_draws_its_own_hips_twist_and_side_weight():
    env = _env()
    m, d = env.env.unwrapped.model, env.env.unwrapped.data
    seen, com = [], {}
    for seed in range(4):
        obs = _reset(env, seed)
        play = np.degrees(m.jnt_range[env._play_ids])
        assert np.all((play[:, 1] >= 1.0) & (play[:, 1] <= 2.0)) and np.allclose(play[:, 0], -play[:, 1])
        k = m.jnt_stiffness[env._bend_ids]
        assert 8.0 <= k[0] <= 12.0 and k[0] == k[1]
        np.testing.assert_allclose(obs[-6:], [*(play[:, 1] - 1.5), (k[0] - 10) / 2, 5 * env._twist, env._side_mm / 10, 5 * env._pitch_moment],
                                   atol=1e-5)
        seen.append((*play[:, 1], k[0], env._twist, env._side_mm))
    assert all(len(set(c)) == 4 for c in zip(*seen))
    for mm in (-10.0, 10.0):                                          # the draw moves the whole robot's weight by that much
        env.side_mm_range = (mm, mm)
        env._draw_body()
        mujoco.mj_forward(m, d)
        com[mm] = d.subtree_com[1][1]
    assert com[10.0] - com[-10.0] == pytest.approx(0.020, abs=5e-4)


def test_a_wrong_gyro_zero_does_not_steer_the_robot():
    env = _env(obs_noise=False, training_scenarios=None, walk_stand_s=[0.5, 0.5], walk_twist_moment=[0, 0], walk_side_weight_mm=[0, 0])
    swing = []
    for bias in (0.0, 0.08):
        _reset(env)
        env.set_sensor_offsets(gyro=[0.0, 0.0, bias])
        env.current_step, start = 0, env.feedback.turned_deg
        for _ in range(40):
            env.step(np.zeros(17, np.float32))
        swing.append(env.feedback.turned_deg - start)
    assert abs(swing[1] - swing[0]) < 1.0                             # 0.08 rad/s would be 2.3 deg by now


def test_scoring_with_the_robots_code_corrects_once(tmp_path, monkeypatch):
    """12/30: the env added its own knee correction on top of WalkController's, and 7 instead of 12 of 24 stayed up."""
    from export_policy import prior_deadband, prior_gain, save_bundle, walking_gait
    from src.robustness.robot_loop import RobotLoop
    out = tmp_path / "zero.npz"
    save_bundle(str(out), dict(n_hidden=np.array(0), out_w=np.zeros((17, 231), np.float32), out_b=np.zeros(17, np.float32),
                               obs_mean=np.zeros(231, np.float32), obs_var=np.ones(231, np.float32), clip_obs=np.array(50.0),
                               epsilon=np.array(1e-8), prior_gain=prior_gain(CFG), prior_deadband=prior_deadband(CFG), **walking_gait(CFG)))
    sent, lag = [], StandingEnv._apply_actuator_lag
    monkeypatch.setattr(StandingEnv, "_apply_actuator_lag", lambda self, cmd: (sent.append(np.array(cmd)), lag(self, cmd))[1])
    env, loop = _env(walk_stand_s=[0.5, 0.5], walk_pitch_moment=[0.3, 0.3]), RobotLoop(str(out))
    loop.attach(env)
    obs, bent = _reset(env), 0.0
    for _ in range(80):
        action = loop(obs)
        obs, _, term, _, _ = env.step(action)
        np.testing.assert_array_equal(sent[-1], loop._sent)
        bent = max(bent, abs(loop.ctrl._adjust))
        if term:
            break
    assert loop.ctrl.lean_gain == 1.0 and bent > 0.2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_training_can_ask_windows_to_stay_awake():
    import ctypes

    from scripts.train_standing import keep_awake
    assert keep_awake()
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000000))      # and let go again
