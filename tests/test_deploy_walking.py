"""Walking on the robot: the deploy code must be the walking env, frame for frame, and must refuse to
walk when the servos would cut the motion short."""
import contextlib
import functools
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
                                 _gait(pol, left_first=env._phase0 == 0.5), fade_network=False,
                                 leg_slow_s=0.0)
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


def test_the_law_stands_and_the_network_fades_in_with_the_steps(bundle):
    m, pol = SimRealMap(CAD_MAP), numpy_policy.NumpyPolicy.load(bundle)
    pg, w, q = np.array([0.05, 0, -1], np.float32), np.array([0, 0.2, 0], np.float32), np.zeros(17, np.float32)

    def command(g, **kw):
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol), **kw)
        out = ctrl.step(pg, w, q, g)[1]
        return out, ctrl
    stand, ctrl = command(-1.0)
    lo, hi = m.command_limits()
    want = np.clip(ctrl.gait.baseline + ctrl.q_prior, lo, hi)               # pose + law, no network
    np.testing.assert_allclose(stand, 0.7 * np.clip(ctrl.gait.baseline, lo, hi) + 0.3 * want, atol=1e-6)
    assert np.abs(command(-1.0, fade_network=False)[0] - stand).max() > 1e-3
    np.testing.assert_array_equal(command(0.7)[0], command(0.7, fade_network=False)[0])      # fully in after a cycle


def test_the_legs_are_slowed_only_while_walking_and_never_jump(bundle):
    m, pol = SimRealMap(CAD_MAP), numpy_policy.NumpyPolicy.load(bundle)
    legs = np.array(["hip" in j.dof or "knee" in j.dof for j in m.joints])
    assert legs.sum() == 8
    s = [np.array([0.05, 0, -1], np.float32), np.array([0, 0.2, 0], np.float32), np.zeros(17, np.float32)]
    times = [-1.0] * 20 + [k * 0.025 for k in range(80)] + [-1.0] * 80
    runs = {}
    for slow in (0.0, wc.LEG_SLOW_S):
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol), leg_slow_s=slow)
        runs[slow] = np.array([ctrl.step(*s, g)[1] for g in times])
    raw, slowed = runs.values()
    np.testing.assert_array_equal(raw[:, ~legs], slowed[:, ~legs])
    np.testing.assert_array_equal(raw[:20], slowed[:20])                    # standing: untouched
    w = slice(60, 100)
    assert np.ptp(slowed[w][:, legs], 0).max() < 0.75 * np.ptp(raw[w][:, legs], 0).max()
    np.testing.assert_allclose(raw[-1], slowed[-1], atol=1e-4)              # and back to the plain command
    assert np.abs(np.diff(slowed, axis=0)).max() <= np.abs(np.diff(raw, axis=0)).max() + 1e-6
    hang = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol), motion_only=True)
    assert hang.leg_slow_s == 0.0


def _leaning(deg):
    return np.array([np.sin(np.radians(deg)), 0.0, -np.cos(np.radians(deg))], np.float32)


def test_the_first_step_waits_for_a_calm_robot_leaning_slightly_back():
    """Leans measured on the robot on 12/28. The gate is a rule from sim; the robot still fell after passing it."""
    still = np.zeros(3)

    def start(lean, gyro=still, secs=1.5, per_deg=0.0):
        s = wc.LeanStart(0.025)
        for _ in range(int(secs / 0.025)):
            s.update(_leaning(lean - per_deg * s.trim), gyro)
        return s
    assert all(start(x).ready for x in (-2.6, -3.7, -2.3))
    assert not any(start(x).ready for x in (1.3, 3.3, 4.9))
    moved = start(1.0, gyro=np.array([0, 0.5, 0]))
    assert not start(-3.0, gyro=np.array([0, 0.5, 0])).ready and moved.trim == 0.0      # a push is not chased
    # Bending the knees leans it back (1.3 deg per deg in sim) until it may start, slowly.
    s = start(-0.5, secs=12, per_deg=1.3)
    assert s.ready and 1.0 < s.trim < 2.5 and -4.5 < s.lean < -1.5
    assert abs(start(3.0, secs=1.0).trim) <= 0.5 + 1e-6
    # On the robot a degree of knee gives ~0.7 deg: good enough at the knee limit must start, not wait forever.
    weak = start(-0.2, secs=20, per_deg=0.7)
    assert weak.ready and weak.trim == 2.5
    far = start(3.0, secs=20, per_deg=0.7)
    assert far.trim == 2.5 and not far.ready and "too far FORWARD" in far.waiting_for()


def test_the_knee_trim_moves_both_knees_and_nothing_else(bundle):
    m, pol = SimRealMap(CAD_MAP), numpy_policy.NumpyPolicy.load(bundle)
    s = [np.array([0.05, 0, -1], np.float32), np.array([0, 0.2, 0], np.float32), np.zeros(17, np.float32)]
    out = []
    for trim in (0.0, 2.0):
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol))
        ctrl.knee_trim_deg = trim
        out.append(np.array([ctrl.step(*s, g)[1] for g in [-1.0] * 10 + [k * 0.025 for k in range(60)]]))
    d, knees = np.degrees(out[1] - out[0]), np.array([j.dof.endswith("_knee") for j in m.joints])
    assert knees.sum() == 2
    np.testing.assert_allclose(d[:, ~knees], 0.0, atol=1e-5)
    np.testing.assert_allclose(d[:, knees], 2.0, atol=1e-3)     # constant, standing and walking: no jump


def test_smaller_steps_and_less_network_are_exactly_that(bundle):
    m, pol = SimRealMap(CAD_MAP), numpy_policy.NumpyPolicy.load(bundle)
    s = [np.array([0.05, 0, -1], np.float32), np.array([0, 0.2, 0], np.float32), np.zeros(17, np.float32)]

    def run(**kw):
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol), leg_slow_s=0.0, **kw)
        return np.array([ctrl.step(*s, g)[1] for g in [-1.0] * 40 + [k * 0.025 for k in range(80)]])
    np.testing.assert_array_equal(run(), run(net_scale=1.0, step_scale=1.0))
    still = run(net_scale=0.0, step_scale=0.0)                  # pose + law: standing, whatever the clock says
    np.testing.assert_allclose(still[40:], np.tile(still[39], (80, 1)), atol=1e-4)
    full, half = run(net_scale=0.0), run(net_scale=0.0, step_scale=0.5)
    j = [d.dof for d in m.joints].index("waist_roll")           # no law on it: the motion alone
    assert np.ptp(half[60:, j]) == pytest.approx(0.5 * np.ptp(full[60:, j]), rel=0.02)
    with pytest.raises(ValueError):
        run(step_scale=1.5)


def test_steady_stepping_bends_the_knees_against_a_lean_either_way_and_keeps_at_it(bundle):
    m, pol = SimRealMap(CAD_MAP), numpy_policy.NumpyPolicy.load(bundle)
    names = [j.dof for j in m.joints]
    knees, waist = [names.index(k) for k in ("R_knee", "L_knee")], names.index("waist_pitch")
    times = [-1.0] * 40 + [k * 0.025 for k in range(80)] + [-1.0] * 60

    def run(lean, **kw):
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol), **{**wc.STEADY, **kw})
        w = np.zeros(3, np.float32), np.zeros(17, np.float32)
        lean = np.broadcast_to(lean, len(times))
        return np.degrees([ctrl.step(_leaning(float(x)), *w, g)[1] for x, g in zip(lean, times)])

    def extra(lean, **kw):
        return run(lean, **kw) - run(lean, lean_gain=0.0)
    for lean in (4.0, -4.0):
        e = extra(lean)
        assert np.abs(e[:40]).max() < 1e-4 and np.abs(np.delete(e, knees, 1)).max() < 1e-4          # only while stepping, only knees
        np.testing.assert_allclose(e[119, knees], lean + 0.5 * lean * 2.0, atol=0.25)                # 1 per deg, and 0.5 a second
        np.testing.assert_allclose(e[-1, knees], 0.25 * lean + 0.5 * lean * 3.5, atol=0.3)            # after them: softer, still adding up
        hard = extra(lean, lean_after=None)
        np.testing.assert_allclose(hard[-1, knees] - e[-1, knees], 0.75 * lean, atol=0.05)            # the 12/29 20:29 version, which rocked
        np.testing.assert_allclose(hard[:120], e[:120], atol=1e-5)                                     # the steps themselves: unchanged
        assert np.abs(np.diff(e, axis=0)).max() < 0.6                                                  # no jump
    back = extra(np.r_[np.full(120, -4.0), np.zeros(60)])
    np.testing.assert_allclose(back[-20:, knees], -4.0, atol=0.4)          # upright again: the 2 s x 0.5 x 4 deg it found stay
    assert extra(30.0).max() <= wc.LEAN_KNEE_MAX_DEG + wc.LEAN_ADJUST_MAX_DEG + 1e-3
    assert extra(-20.0).min() >= -wc.LEAN_BACK_MAX_DEG - wc.LEAN_ADJUST_MAX_DEG - 1e-3
    once = extra(-4.0, lean_adjust=0.0)
    assert np.abs(once).max() < 1e-4                                                                # the older one-way version
    assert np.ptp(run(0.0)[40:, waist]) < 0.05 < 3.0 < np.ptp(run(0.0, hold_waist_pitch=False)[40:, waist])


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


def _args(bundle, tmp_path, log, *extra, start_now=True):
    return [*(["--start-now"] if start_now else []), "--policy-npz", bundle, "--ramp-secs", "0.05", "--stand-secs", "0.3", "--walk-secs", "0.9", "--no-events",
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
                                  ["--hold-pose"], ["--trim", "waist_pitch=1"], ["--tau", "0.5"], ["--gait-speed", "0.5"],
                                  ["--step-size", "2"], ["--steady", "--network", "0.5"]])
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


def test_an_upright_robot_is_not_walked(bundle, tmp_path, monkeypatch, robot):  # noqa: F811
    """The fake robot stands at 0 deg and does not react to its knees: it must keep standing and say why."""
    _limits(monkeypatch)
    _stop_after(robot, 200)
    log = tmp_path / "w.csv"
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, log, start_now=False))
    console = frame_log.sidecar_path(log, "console.txt").read_text()
    assert "[walk] waiting: hips leaning" in console and "WALKING\n" not in console.split("first step in")[1]
    meta = json.loads(log.with_suffix(".meta.json").read_text())
    assert meta["walk"]["lean_ready_deg"] == list(wc.LEAN_READY_DEG) and meta["walk"]["knee_trim_deg"] is None


def test_a_waiting_robot_starts_by_itself_and_the_log_has_the_real_start(bundle, tmp_path, monkeypatch, robot):  # noqa: F811
    """The path the robot runs. The fake robot stands at 0 deg, so the window is moved there."""
    _limits(monkeypatch)
    monkeypatch.setattr(wc, "LeanStart", functools.partial(wc.LeanStart, window=(-1.5, 1.5), calm_s=1.0))
    _stop_after(robot, 130)
    log = tmp_path / "w.csv"
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, log, "--steady", start_now=False))
    console = frame_log.sidecar_path(log, "console.txt").read_text()
    assert console.index("first step in") < console.index("[walk] WALKING") < console.index("started with the hips leaning")
    walk = json.loads(log.with_suffix(".meta.json").read_text())["walk"]
    assert isinstance(walk["knee_trim_deg"], float)
    assert {k: walk[k] for k in wc.STEADY} == wc.STEADY
    rows = [r for r in _read(log) if r[f"q_cmd.{DOFS[0]}"] != "nan"]
    t = np.array([float(r["t_wall"]) for r in rows])
    q = np.array([[float(r[f"q_cmd.{d}"]) for d in DOFS] for r in rows])
    waist = DOFS.index("waist_roll")                            # the law never moves it: only the steps do
    first = t[np.flatnonzero(np.abs(q[:, waist] - walk["baseline"][waist]) > 1e-3)[0]]
    assert first - t[0] > 0.9                                   # calm_s, not the 0.3 s of --stand-secs
    assert -0.03 < first - walk["gait_start_t_wall"] < 0.2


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


@pytest.mark.parametrize("size", [None, 1.0])
def test_steady_steps_can_be_made_bigger(bundle, tmp_path, monkeypatch, robot, size):  # noqa: F811
    _limits(monkeypatch)
    _stop_after(robot, 5)
    log = tmp_path / "w.csv"
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, log, "--steady", *([] if size is None else ["--step-size", str(size)])))
    walk = json.loads(log.with_suffix(".meta.json").read_text())["walk"]
    assert walk["step_scale"] == (size or wc.STEADY["step_scale"]) and walk["net_scale"] == 0.0


def test_a_bundle_says_how_much_its_legs_are_slowed(bundle, tmp_path):
    m, d = SimRealMap(CAD_MAP), {k: v for k, v in np.load(bundle).items() if k not in ("format_version", "requires")}
    fast = str(tmp_path / "fast.npz")
    _export().save_bundle(fast, dict(d, gait_leg_slow_s=np.array(0.0)))
    slow = [wc.WalkController(m, p, ObsBuilder(m, 0.025), _gait(p)).leg_slow_s for p in map(numpy_policy.NumpyPolicy.load, (bundle, fast))]
    assert slow == [wc.LEG_SLOW_S, 0.0]


def _fake_imu(monkeypatch, rate, turning=0.0):
    """A real hardware.IMU whose gyro reads its own zero + `rate` (rad/s, y) and whose accelerometer turns at `turning`."""
    imu, n = hardware.IMU(), [0]
    monkeypatch.setattr(hardware.time, "sleep", lambda s: None)

    def pg():
        n[0] += 1
        a = turning * n[0]
        return np.array([np.sin(a), 0.0, -np.cos(a)], np.float32)
    imu._read_gyro_rads = lambda: np.asarray(hardware.IMU.GYRO_ZERO, np.float32) + np.array([0, rate, 0], np.float32)
    imu.projected_gravity = pg
    return imu


def test_a_gyro_zero_taken_while_the_robot_moved_is_not_used(monkeypatch, capsys):
    zero = np.array(hardware.IMU.GYRO_ZERO)
    np.testing.assert_allclose(_fake_imu(monkeypatch, 0.002).calibrate_gyro_bias(1.5), zero + [0, 0.002, 0], atol=1e-5)
    assert "moving" not in capsys.readouterr().out                             # still: what it measured
    for rate, turning in ((0.0233, 0.0), (0.2, 0.01)):                         # 12/29 18:28 passed the tilt check; one that did not
        np.testing.assert_allclose(_fake_imu(monkeypatch, rate, turning).calibrate_gyro_bias(1.5), zero, atol=1e-6)
        assert "was moving" in capsys.readouterr().out


def test_steady_stepping_steers_back_to_the_heading_it_started_with(bundle):
    m, pol = SimRealMap(CAD_MAP), numpy_policy.NumpyPolicy.load(bundle)
    yaws = [[j.dof for j in m.joints].index(k) for k in ("R_hip_yaw", "L_hip_yaw")]
    times = [-1.0] * 20 + [k * 0.025 for k in range(104)]                      # 4 cycles

    def run(rate_deg_s, **kw):
        ctrl = wc.WalkController(m, pol, ObsBuilder(m, 0.025), _gait(pol), **{**wc.STEADY, **kw})
        w = np.array([0, 0, np.radians(rate_deg_s)], np.float32)
        q = np.degrees([ctrl.step(_leaning(0.0), w, np.zeros(17, np.float32), g)[1] for g in times])
        return ctrl, q - run.base if hasattr(run, "base") else q
    run.base = run(0.0, turn_gain=0.0)[1]
    ctrl, left = run(8.0)
    assert ctrl.turned_deg == pytest.approx(8.0 * 2.6, abs=0.3)                # + = left; nothing counted while standing
    s = np.sin(2 * np.pi * np.array([ctrl.gait.phase(g) for g in times]))
    late = slice(-26, None)
    assert np.dot(left[late, yaws[0]], s[late]) > 1.0 > -1.0 > np.dot(left[late, yaws[1]], s[late])      # R with sin, L against = right turn
    np.testing.assert_allclose(left[:, yaws[0]], -left[:, yaws[1]], atol=1e-3)
    assert np.abs(np.delete(left, yaws, 1)).max() < 1e-3 and np.abs(left[:20]).max() < 1e-6              # only the hip yaws, only stepping
    np.testing.assert_allclose(run(-8.0)[1], -left, atol=1e-2)
    assert np.abs(run(200.0)[1]).max() <= wc.TURN_MAX_DEG + 1e-3
    trim = run(0.0, turn_trim=2.0)[1]
    assert np.dot(trim[late, yaws[0]], s[late]) > 1.0 and np.abs(trim).max() <= 2.0 + 1e-3               # + = right, with no turn measured


def test_a_turn_trim_out_of_range_is_refused(bundle, tmp_path, monkeypatch, robot, capsys):  # noqa: F811
    _limits(monkeypatch)
    _run(monkeypatch, "deploy_standing", _args(bundle, tmp_path, tmp_path / "w.csv", "--steady", "--turn-trim", "20"))
    assert "--turn-trim goes from" in capsys.readouterr().out
