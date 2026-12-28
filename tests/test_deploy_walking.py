"""Walking on the robot: the deploy code must be the walking env, frame for frame, and must refuse to
walk when the servos would cut the motion short."""
import contextlib
import importlib.util
import io
import json

import numpy as np
import pytest
from test_frame_log import DOFS, MAP, _read, _run, robot  # noqa: F401  (puts scripts/deploy on the path)

import frame_log
import hardware
import numpy_policy
import walk_control as wc
from deploy_standing import ObsBuilder
from sim_real_map import SimRealMap
from src.environments.real_walking_env import make_real_walking_env
from src.environments.servo_limits import real_command_limits
from src.training.experiment import load_experiment

CONFIG = "config/experiments/walk_normal_feet.yaml"
CAD_MAP = "config/joint_servo_map_cad.yaml"
OLD_MAP = "config/archive/joint_servo_map_30deg.yaml"        # the +-30 deg limits, knees stopping at straight


def _export():
    spec = importlib.util.spec_from_file_location("export_policy", "scripts/deploy/export_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """A walking bundle with a small random network: the robot's code, no trained weights needed."""
    ex, rng = _export(), np.random.default_rng(0)
    arrays = dict(n_hidden=np.array(1), h0_w=rng.normal(0, 0.05, (32, 231)).astype(np.float32),
                  h0_b=rng.normal(size=32).astype(np.float32), out_w=rng.normal(0, 0.03, (17, 32)).astype(np.float32),
                  out_b=np.zeros(17, np.float32), obs_mean=np.zeros(231, np.float32), obs_var=np.ones(231, np.float32),
                  clip_obs=np.array(50.0, np.float32), epsilon=np.array(1e-8, np.float32),
                  prior_gain=ex.prior_gain(CONFIG), prior_deadband=ex.prior_deadband(CONFIG), **ex.walking_gait(CONFIG))
    path = tmp_path_factory.mktemp("walk") / "walk.npz"
    ex.save_bundle(str(path), arrays)
    return str(path)


def _gait(pol, **kw):
    return wc.WalkGait(**{k[5:]: v for k, v in pol.gait.items()}, **kw)


def test_the_deploy_code_is_the_walking_env_frame_for_frame(bundle):
    """Same sensors in -> the same 231 inputs and 17 commands out: opening stand, fade-in, whole cycles,
    either foot first. The env's sensor filter is set to what the deploy ObsBuilder does while walking."""
    cfg = dict(load_experiment(CONFIG).task_cfg("standing"), obs_noise=False, obs_filter=True, obs_projgrav_alpha=[1, 1],
               obs_jvel_alpha=[1, 1], obs_encoder_quant=0.0, obs_jvel_clamp=1e3, servo_zero_rand=1e-9,
               residual_baseline_rand=0.0, debug_print_every=0, walk_missed_step_terminate=False)
    with contextlib.redirect_stdout(io.StringIO()):
        env = make_real_walking_env(config=cfg)
    pol, first, walked = numpy_policy.NumpyPolicy.load(bundle), set(), 0
    for seed in range(4):
        np.random.seed(seed)
        obs, _ = env.reset(seed=seed)
        first.add(env._phase0)
        m = SimRealMap(CAD_MAP)
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, env._control_dt, jvel_alpha=1.0, jvel_clamp=0),
                                 _gait(pol, left_first=env._phase0 == 0.5))
        ctrl.builder.last_action = np.zeros(17, np.float32)       # the env starts its filter there
        for _ in range(120):
            f = obs[171:228]                                      # the newest frame of the history
            units, applied = ctrl.step(f[:3], f[3:6], f[6:23], env.gait_time_s)
            np.testing.assert_allclose(ctrl.obs, obs[:231], atol=1e-5)
            walked += env.gait_time_s > 0
            obs, _, term, _, _ = env.step(pol.predict(obs[:231]))
            np.testing.assert_allclose(applied, env.prev_action, atol=1e-5)
            np.testing.assert_array_equal(units, m.rad_to_units(applied))
            if term:
                break
    assert first == {0.0, 0.5} and walked > 60


def test_the_tilt_filter_sees_through_steps_and_follows_a_real_lean():
    dt, f, lean = 0.025, wc.TiltFilter(), 0.0
    jolted, plain, rng = [], [], np.random.default_rng(0)
    for k in range(1200):
        rate = 0.05 * np.cos(2 * np.pi * k * dt / 4.0)            # a slow real pitch, +-1.8 deg
        lean += rate * dt
        up = np.array([-np.sin(lean), 0.0, np.cos(lean)])         # what a still accelerometer reads
        # Measured in the simulated walk (12/28): 0.2 g sideways at the step cycle, and spikes of ~0.3 g.
        jolt = np.array([0.0, 0.2 * np.sin(2 * np.pi * k * dt / 0.65), 0.0]) + rng.normal(0, [0.03, 0.3, 0.35])
        g = f.update(up + jolt, np.array([0.0, rate, 0.0]) + rng.normal(0, 0.03, 3), dt)
        if k > 200:
            jolted.append(np.degrees(np.arccos(np.clip(g @ -up, -1, 1))))
            a = up + jolt
            plain.append(np.degrees(np.arccos(np.clip(a @ up / np.linalg.norm(a), -1, 1))))
    assert np.mean(jolted) < 3.0 < 12.0 < np.mean(plain)
    # Signs, on their own: falling forward (+pitch rate) must move gravity towards +x.
    f = wc.TiltFilter()
    f.update([0, 0, 1], [0, 0, 0], dt)
    assert f.update([0, 0, 1], [0, 1.0, 0], dt)[0] > 0.02
    f = wc.TiltFilter()
    f.update([0, 0, 1], [0, 0, 0], dt)
    assert f.update([0, 0, 1], [-1.0, 0, 0], dt)[1] > 0.02        # rolling left: towards +y


def test_command_limits_are_the_ones_training_uses():
    for path in ("config/joint_servo_map.yaml", CAD_MAP, OLD_MAP):
        lo, hi = SimRealMap(path).command_limits()
        want = real_command_limits(path, 17)
        np.testing.assert_allclose(lo, want[0], atol=1e-6)
        np.testing.assert_allclose(hi, want[1], atol=1e-6)


def test_a_map_that_stops_the_knees_at_straight_is_refused():
    """Servos and map can agree with each other and still be too narrow for the walk."""
    m = SimRealMap(OLD_MAP)
    out = wc.narrow_servos(m, {j.servo_id: tuple(j.servo_limit) for j in m.joints})
    assert len(out) == 2 and "servo 7 (R_knee)" in out[0] and "servo 11 (L_knee)" in out[1]


def test_a_bundle_with_half_a_gait_is_refused(bundle, tmp_path):
    with np.load(bundle) as d:
        arrays = {k: d[k] for k in d.files}
        assert list(d["requires"]) == ["feedback_prior", "prior_deadband", "walk_gait"]
    del arrays["gait_clamp"]
    np.savez(tmp_path / "half.npz", **arrays)
    with pytest.raises(numpy_policy.BundleError, match="gait_clamp"):
        numpy_policy.NumpyPolicy.load(tmp_path / "half.npz")


def test_servo_limits_are_read_high_byte_first():
    bus = hardware.ServoBus()
    bus.read_reg = lambda sid, reg, n: [0x00, 0xCC, 0x02, 0x08] if (sid, reg, n) == (7, 0x09, 4) else None
    assert bus.read_angle_limits(7) == (204, 520) and bus.read_angle_limits(8) is None


# ---- deploy_standing.py, end to end on the fake robot --------------------------------------

def _limits(monkeypatch, path="config/joint_servo_map.yaml"):
    lim = {j.servo_id: tuple(j.servo_limit) for j in SimRealMap(path).joints}
    monkeypatch.setattr(hardware.ServoBus, "read_angle_limits", lambda self, sid: lim[int(sid)])


def _args(bundle, tmp_path, log, *extra):
    return ["--policy-npz", bundle, "--ramp-secs", "0.05", "--stand-secs", "0.3", "--walk-secs", "0.9", "--no-events",
            "--imu-calib", str(tmp_path / "none.yaml"), "--log", str(log), *extra]


def _stop_after(robot, reads):  # noqa: F811
    """Ctrl-C at the n-th accelerometer read; the fake never tips by itself."""
    i2c, real = robot["i2c"], robot["i2c"].read_i2c_block_data
    i2c.tilt_after = 10 ** 9

    def read(addr, reg, n):
        if i2c.accel_reads == reads:
            i2c.accel_reads += 1
            raise KeyboardInterrupt
        return real(addr, reg, n)
    i2c.read_i2c_block_data = read


def test_walking_is_refused_before_torque_when_a_servo_is_too_narrow(bundle, tmp_path, monkeypatch, robot, capsys):  # noqa: F811
    _limits(monkeypatch, OLD_MAP)
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, tmp_path / "w.csv"))
    out = capsys.readouterr().out
    assert "NOT WALKING" in out and "servo 7 (R_knee): allows 204..520" in out and "servo 11 (L_knee)" in out
    assert ("torque", True) not in robot["events"]


@pytest.mark.parametrize("flag", [["--posture", "x.yaml"], ["--residual-config", "config/stances/knee2.yaml"],
                                  ["--hold-pose"], ["--trim", "waist_pitch=1"], ["--tau", "0.5"], ["--gait-speed", "0.5"]])
def test_standing_options_are_refused_with_a_walking_bundle(bundle, tmp_path, monkeypatch, robot, capsys, flag):  # noqa: F811
    _limits(monkeypatch)
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, tmp_path / "w.csv", *flag))
    assert "aborting" in capsys.readouterr().out and not robot["events"]


@pytest.mark.parametrize("motion_only", [False, True])
def test_a_walking_run_stands_walks_stands_and_is_recorded(bundle, tmp_path, monkeypatch, robot, motion_only):  # noqa: F811
    _limits(monkeypatch)
    _stop_after(robot, 75)
    log = tmp_path / "w.csv"
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, log, *(["--motion-only"] if motion_only else [])))
    meta = json.loads(log.with_suffix(".meta.json").read_text())
    console = frame_log.sidecar_path(log, "console.txt").read_text()
    assert meta["mode"] == ("walk_motion_only" if motion_only else "walk")
    assert meta["files"]["source:walk_control.py"]["md5"] and meta["walk"]["period_s"] == 0.65
    assert console.index("first step in") < console.index("[walk] WALKING") < console.index("standing again")
    rows = [r for r in _read(log) if r[f"q_cmd.{DOFS[0]}"] != "nan"]
    t = np.array([float(r["t_wall"]) for r in rows]) - meta["walk"]["gait_start_t_wall"]
    q = np.array([[float(r[f"q_cmd.{d}"]) for d in DOFS] for r in rows])
    base = np.array(meta["walk"]["baseline"])
    assert t[0] < 0 and t[-1] > 0.9
    if motion_only:                                             # exactly the pose, then the motion, then the pose
        np.testing.assert_allclose(q[t < 0], np.tile(base, (np.sum(t < 0), 1)), atol=1e-5)
        assert np.abs(q[t > 0] - base).max() > 0.15
        assert rows[-1][f"q_prior.{DOFS[0]}"] == "nan"
    lo, hi = MAP.lim_lo.copy(), MAP.lim_hi.copy()
    sent = np.array([[float(r[f"u_cmd.{d}"]) for d in DOFS] for r in rows])
    assert np.all(sent >= lo - 0.5) and np.all(sent <= hi + 0.5)
    assert robot["events"][-1] != ("torque", True) and set(robot["bus"]._ser.torque.values()) == {0}


def test_a_fall_while_walking_cuts_the_torque(bundle, tmp_path, monkeypatch, robot):  # noqa: F811
    """The safety cut now reads the filtered tilt: a robot lying down must still trip it."""
    _limits(monkeypatch)
    robot["i2c"].tilt_after = 20
    log = tmp_path / "w.csv"
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, log))
    assert "cutting torque" in frame_log.sidecar_path(log, "console.txt").read_text()
    assert set(robot["bus"]._ser.torque.values()) == {0}


def test_the_robot_in_the_loop_scores_through_the_robots_sensors(bundle):
    from scripts.eval_walking import NOMINAL, run_episodes
    from src.robustness.robot_loop import RobotLoop
    cfg = dict(load_experiment(CONFIG).task_cfg("standing"), **NOMINAL)
    loop = RobotLoop(bundle)
    ep, = run_episodes(cfg, loop, [777000], 1.0)
    a, _, _ = loop._sensors
    assert ep["seed"] == 777000 and np.linalg.norm(a) > 0.1 and np.all(np.abs(a) <= 2.0)
    assert loop.env.prev_action == pytest.approx(loop._sent)
