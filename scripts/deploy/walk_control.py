#!/usr/bin/env python3
# walk_control.py
"""Walking on the robot: the step clock, the motion under the policy, the tilt filter and the controller.

deploy_standing.py uses these when the policy bundle carries a gait (`gait_*` keys, written by
export_policy.py from the run's config). Everything here repeats PeriodicWalkingEnv + StandingEnv
frame for frame (tests/test_deploy_walking.py compares them) and needs only numpy.

  command = network(obs) + motion(clock) + feedback law
            -> clip to what the servos may be sent -> box around the MOVING motion -> EMA -> clip
  obs     = the standing policy's 228 numbers + [sin, cos, gait running]

THE TILT IS NOT THE ACCELEROMETER (12/28/2026). Standing reads its tilt from the accelerometer alone,
which is right only while nothing accelerates. Every landing jolts it: in sim, walking on that signal
misjudged the tilt by 14 deg on average and kept 4 of 24 robots up, against 24 of 24 on the true tilt.
TiltFilter turns the last estimate with the gyro and lets the accelerometer correct it slowly. It is
LINEAR on purpose: over whole steps the jolts average out, while skipping or normalising the hard ones
keeps a bias. The loop's own 40 Hz is enough (200 Hz sampling scored the same).
WHY 1 s: slower leans on the gyro's zero, faster lets the jolts back in. Paired, the exact hardware sequence
(stand 3 s, walk 5 s, stand 6 s), six conditions x 40 robots, five of them with sensors 25 ms late: 1.0 s 162 of 240 up, 0.5 s 151.
Real landings may jolt harder or softer than sim: compare pg with a video before trusting it.

THE LOOP DELAY COSTS TOO. The Pi works ~22 ms a frame, mostly reading 17 servos one by
one. In sim that takes the same sequence from 39 of 48 up to 29. Reading the IMU last did not help (71 vs 69
of 96). The policy never trained with that delay.
"""

from __future__ import annotations

import numpy as np

PHASE_DIM = 3                   # sin(phase), cos(phase), gait running
KNEE_BACK_DEG = 20.0            # the walk needs this much; in sim 12/12 robots up, 9/12 at 15, 0/12 at 10
JVEL_ALPHA = 1.0                # training had no joint-speed filter; the standing one (0.35) cost 3 of 24
JVEL_CLAMP = 4.0                # rad/s; the walk itself peaks at 2.5


class WalkGait:
    """The clock and the motion. gait time < 0: standing on the baseline, clock stopped."""

    def __init__(self, t, q, period, baseline, clamp, tau=0.3, hz=40.0, left_first=False):
        self.t = np.asarray(t, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float32)
        self.period = float(period)
        self.baseline = np.asarray(baseline, dtype=np.float32)
        self.clamp = np.asarray(clamp, dtype=np.float32)
        self.tau, self.hz = float(tau), float(hz)
        self.phase0 = 0.5 if left_first else 0.0
        n = len(self.baseline)
        if self.q.shape != (len(self.t), n) or self.clamp.shape != (n,):
            raise ValueError(f"gait arrays disagree: t {self.t.shape}, q {self.q.shape}, "
                             f"baseline {self.baseline.shape}, clamp {self.clamp.shape}")
        if not (self.t[0] == 0.0 and np.all(np.diff(self.t) > 0) and self.t[-1] < self.period):
            raise ValueError("gait_t must start at 0, increase, and end before gait_period")

    def phase(self, g: float) -> float:
        return ((max(g, 0.0) % self.period) / self.period + self.phase0) % 1.0

    def features(self, g: float) -> np.ndarray:
        ph = 2.0 * np.pi * self.phase(g)
        return np.array([np.sin(ph), np.cos(ph), 1.0 if g >= 0.0 else 0.0], dtype=np.float32)

    def reference(self, g: float) -> np.ndarray:
        """The motion now, faded in from the baseline over the first cycle."""
        if g < 0.0:
            return self.baseline.copy()
        tt = self.phase(g) * self.period
        t_ext = np.append(self.t, self.period)
        i = int(np.clip(np.searchsorted(t_ext, tt, side="right") - 1, 0, len(self.t) - 1))
        f = (tt - t_ext[i]) / (t_ext[i + 1] - t_ext[i])
        q = ((1 - f) * self.q[i] + f * self.q[(i + 1) % len(self.t)]).astype(np.float32)
        w = min(1.0, g / self.period)
        return ((1.0 - w) * self.baseline + w * q).astype(np.float32)


class TiltFilter:
    """Gravity's direction in the body frame, from the gyro, corrected slowly by the accelerometer."""

    def __init__(self, tau_s: float = 1.0):
        self.tau_s = float(tau_s)
        self.g = None

    def update(self, accel_g, gyro, dt: float) -> np.ndarray:
        """accel_g: specific force, g (+1 up at rest); gyro: rad/s; both in the body frame."""
        a = np.asarray(accel_g, dtype=np.float64)
        if self.g is None:
            self.g = -a / max(float(np.linalg.norm(a)), 1e-6)
        else:
            g = self.g + dt * np.cross(self.g, np.asarray(gyro, dtype=np.float64))
            g = g + min(dt / self.tau_s, 1.0) * (-a - g)
            self.g = g / max(float(np.linalg.norm(g)), 1e-6)
        return self.g.astype(np.float32)


class WalkController:
    """One control frame: sensors + gait time -> servo units, as the walking env turns them into a command.

    `motion_only` plays the motion with no network and no feedback law (for a robot hanging in the air)."""

    def __init__(self, m, policy, builder, gait: WalkGait, motion_only: bool = False):
        self.m, self.policy, self.builder, self.gait = m, policy, builder, gait
        self.motion_only = bool(motion_only)
        self.lo, self.hi = m.command_limits()
        builder.last_action = np.clip(gait.baseline, self.lo, self.hi).astype(np.float32)
        self.q_prior = None
        self.obs = None

    def step(self, proj_grav, ang_vel, jpos, g: float):
        frame = self.builder.frame(proj_grav, ang_vel, jpos)
        self.obs = np.concatenate([self.builder.obs(frame), self.gait.features(g)]).astype(np.float32)
        q_ref = self.gait.reference(g)
        raw = q_ref.copy()
        if not self.motion_only:
            self.q_prior = self.policy.prior_term(frame)
            raw = q_ref + self.policy.predict(self.obs) + self.q_prior
        raw = np.clip(raw, self.lo, self.hi)
        raw = np.clip(raw, q_ref - self.gait.clamp, q_ref + self.gait.clamp)
        tau = self.gait.tau
        applied = np.clip((1.0 - tau) * self.builder.last_action + tau * raw, self.lo, self.hi).astype(np.float32)
        self.builder.last_action = applied
        return self.m.rad_to_units(applied), applied


def narrow_servos(m, eeprom: dict) -> list:
    """Why the servos cannot be trusted to follow `m`, one line per servo; [] = fine.

    eeprom: {servo id: (lo, hi)} as read from the servos, None where one did not answer. A servo clips a
    command past its own limits and reports nothing; with the knees stopping at straight, 0 of 12 stay up."""
    out = []
    knee_lo = np.degrees(m.command_limits()[0])
    for j in m.joints:
        if j.dof.endswith("_knee") and knee_lo[j.idx] > -KNEE_BACK_DEG:
            out.append(f"servo {j.servo_id} ({j.dof}): the servo map stops it at {knee_lo[j.idx]:.0f} deg, "
                       f"the walk needs {-KNEE_BACK_DEG:.0f}")
        lim = eeprom.get(j.servo_id)
        lo, hi = float(m.lim_lo[j.idx]), float(m.lim_hi[j.idx])
        if lim is None:
            out.append(f"servo {j.servo_id} ({j.dof}): its limits could not be read")
        elif lim[0] > lo or lim[1] < hi:
            out.append(f"servo {j.servo_id} ({j.dof}): allows {lim[0]}..{lim[1]}, the servo map says {lo:.0f}..{hi:.0f}")
    return out
