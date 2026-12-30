"""The robot's own walking code, driving the sim: scripts/deploy/{walk_control,deploy_standing}.py + a bundle.

WHY (12/28/2026). walk_normal_feet kept 24 of 24 up in eval_walking.py and 4 of 24 once its tilt came
from an accelerometer, as deploy_standing.py reads it. A walking score that skips the robot's sensing
says nothing about the robot. `eval_walking.py --npz` scores with this in the loop:

  * tilt: specific force at the pelvis in g, clipped to the IMU's +-2 g, + the gyro -> TiltFilter;
  * joints: rounded to encoder steps and differenced by the deploy ObsBuilder;
  * commands: WalkController -> whole servo units -> the sim's servo lag, with today's joint map and
    the limits scripts/deploy/set_cad_limits.py gives the legs and waist;
  * the sensors are LATE_MS old when the servos are written: the Pi reads, thinks and writes one after another.

The env's own sensor errors (gyro bias and noise, encoder bias, a crooked IMU) stay in."""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ACCEL_RANGE_G, ACCEL_NOISE_G = 2.0, 0.01
# Age (ms) of the IMU and of the average joint reading at the average servo write. Measured on the Pi 12/28: IMU
# read 1.8, 17 servo reads 8.3, walking step 2.1, and the writes are the rest of the 22.5 ms a frame takes.
LATE_MS = (16.0, 11.0)
GYRO_BIAS = 0.01                # rad/s, 1 sd: the robot measured < 0.01 on 10/24-25; training used 0.03


def deploy_modules():
    d = str(ROOT / "scripts" / "deploy")
    if d not in sys.path:
        sys.path.insert(0, d)
    import deploy_standing  # noqa: PLC0415
    import numpy_policy  # noqa: PLC0415
    import sim_real_map  # noqa: PLC0415
    import walk_control  # noqa: PLC0415
    return deploy_standing, numpy_policy, sim_real_map, walk_control


def specific_force(model, data) -> np.ndarray:
    """What an accelerometer at the pelvis' centre of mass reads, in g, in the base frame (+1 up at rest)."""
    base = int(model.jnt_bodyid[0])
    r = np.zeros(6)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, base, r, 0)
    return data.xmat[base].reshape(3, 3).T @ r[3:] / abs(float(model.opt.gravity[2]))


class RobotLoop:
    """policy(obs) for eval_walking.run_episodes: ignores the env's obs and runs the robot's code instead."""

    def __init__(self, npz, joint_map=None, stop_s=None, late_ms=LATE_MS, leg_slow_s=0.0,
                 lean_start=False, walk_kw=None):
        self.deploy, npol, srm, self.wc = deploy_modules()
        self.policy = npol.NumpyPolicy.load(npz)
        if self.policy.gait is None:
            raise ValueError(f"{npz} is not a walking bundle")
        self.map = srm.SimRealMap(joint_map or srm.DEFAULT_MAP)
        self.stop_s = stop_s                # gait time (s) at which the operator stops the walk
        self.late_ms = late_ms
        self.leg_slow_s = leg_slow_s        # 0: the training sim's leg joints already lag (see walk_control.py)
        self.walk_kw = dict(walk_kw or {})  # more WalkController settings, e.g. walk_control.STEADY
        self.lean_start = lean_start        # adjust the knees in the opening stand; the env's clock starts the steps
        self.env = None

    def attach(self, env):
        self.env, self._features = env, env._proprioceptive_features
        env._proprioceptive_features = self._sense
        env._process_action = self._command

    def _sense(self):
        """The env's own features (its obs is unused), keeping what the robot's sensors would read."""
        e, f = self.env, self._features()
        u = e.env.unwrapped
        a = specific_force(u.model, u.data) if e.current_step else -e._projected_gravity(u.data.qpos[3:7]).astype(float)
        a = np.clip(a + np.random.normal(0.0, ACCEL_NOISE_G, 3), -ACCEL_RANGE_G, ACCEL_RANGE_G)
        if e._sensor_imu_rotation is not None:
            a = e._sensor_imu_rotation @ a
        q = np.round(self.map.centers + self.map.signs * (f[6:23] + e.default_joint_pos) * self.map.units_per_rad)
        if e.current_step == 0:
            self._start()
        self._frames.append((a, f[3:6].copy(), self.map.units_to_rad(q) - self.map.default_joint_pos))
        self._sensors = self._late(0, self.late_ms[0]), self._late(1, self.late_ms[0]), self._late(2, self.late_ms[1])
        del self._frames[:-8]
        return f

    def _late(self, channel, ms):
        """That channel as it was `ms` ago, between the two frames around it."""
        d = ms / 1000.0 / self.env._control_dt
        i, n = int(d), len(self._frames)
        new, old = self._frames[max(0, n - 1 - i)][channel], self._frames[max(0, n - 2 - i)][channel]
        return new + (d - i) * (old - new)

    def _start(self):
        dt = self.env._control_dt
        self._frames = []
        gait = self.wc.WalkGait(**{k[5:]: v for k, v in self.policy.gait.items()}, left_first=self.env._phase0 == 0.5)
        builder = self.deploy.ObsBuilder(self.map, dt, jvel_alpha=self.wc.JVEL_ALPHA, jvel_clamp=self.wc.JVEL_CLAMP)
        self.tilt = self.wc.TiltFilter()
        self.ctrl = self.wc.WalkController(self.map, self.policy, builder, gait, leg_slow_s=self.leg_slow_s,
                                           **self.walk_kw)
        self.starter = self.wc.LeanStart(
            dt, window=self.wc.STEADY_READY_DEG if self.walk_kw.get("lean_gain") else self.wc.LEAN_READY_DEG) if self.lean_start else None

    def __call__(self, _obs):
        a, w, q = self._sensors
        g = self.env.gait_time_s
        if self.stop_s is not None and g >= self.stop_s:
            g = -1.0
        pg = self.tilt.update(a, w, self.env._control_dt)
        if self.starter is not None and self.env.gait_time_s < 0.0:
            self.ctrl.knee_trim_deg = self.starter.update(pg, w)
        units, _ = self.ctrl.step(pg, w, q, g)
        self._sent = self.map.units_to_rad(units)
        return np.zeros(len(units), dtype=np.float32)

    def _command(self, _action):
        self.env.prev_action = self._sent.copy()
        return self._sent
