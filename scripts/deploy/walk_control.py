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

THE FEEDBACK LAW STANDS, THE NETWORK WALKS. Before and after the steps the network is off, and it fades in with the
motion over the first cycle. It only ever practised standing for 0.3-1 s at a time, and on the robot (12/28) it stood
57 s but shook: commands 1.14 rad/s rms, 62% of it above 3 Hz, against 0.32 and 11% for the knee law. In sim the
law alone stands with 0.09 instead of 0.41 rad/s, and stand-walk-stand went from 16 to 21 of 24 up. Filtering the
joint speeds instead made the walk worse (12 of 24).

THE LEGS ARE SLOWED DOWN TO WHAT THE NETWORK TRAINED WITH. The sim counts the leg servos' lag twice: the measured
one (measured_actuator.yaml) on top of joints that are already damped (3 N m s/rad against kp 12). Playing the hanging
runs of 12/28 back in sim, the real legs did 0.89 of a 0.65 s cycle ~98 ms late, the sim's 0.37 of it ~245 ms late. So
the network learned to command about twice the motion it wants, the robot did nearly all of it, and it pitched forward
2-3 s into the walk. With the lag counted once (leg damping 1.0, armature 0.02, no extra lag) sim falls the same way,
and LEG_SLOW_S on the leg commands took it from 8 to 39 of 42 up (0.15 s: 37, 0.25 s: 34; weight 0, 5 and 10 mm
forward). A policy trained on corrected joints must run with leg_slow_s=0.

IT STARTS LEANING SLIGHTLY BACK, OR NOT AT ALL. In sim (leg and waist lag counted once) that matters: 33 of 36 up
from -5.5..-1.9 deg, 0 of 12 from +0.6. So LeanStart bends the knees slowly (+ = weight to the heels) while the robot
stands, and the first step waits until it is calm inside LEAN_READY_DEG with at most ~2.5 deg of extra knee.
IT DOES NOT MAKE THE REAL ROBOT WALK. 12/28: four walks started at -3.2..-4.0 deg and every one still pitched forward
from ~0.6 s, to +9..+14 deg by 1.2 s, tipping over its toes until it was caught by hand. Sim does not do this, and
floor friction, foot stiffness (fore-aft and sideways), leg servo stiffness and a weight 0-16 mm forward did not
reproduce it. The cause is not known: a sim score of this controller says nothing about the robot yet.

STEADY STEPPING (STEADY, --steady). 12/29, network off: the robot no longer pitched suddenly, it crept forward with
every step (+3 / +6 / +11 deg at 1.1 / 2 / 3 s) and fell. A constant forward moment of 0.2-0.3 N m on the pelvis during
the steps gives sim the same creep, and with the network on roughly the old falls. What makes that moment on the robot
is not known. Against moments of 0 / 0.2 / 0.35 N m: as before 6 of 12 up; steps at 0.8, the waist not pitching and the
knees bending 1 deg per deg of forward lean 11 of 12. A knee gain of 2 fell without any moment.
ON THE ROBOT (12/29, two runs of 3 s): no forward creep, the lean stayed within -7..+0.3 deg while stepping, but it tipped BACK
at the end, to -12.7 and -7 deg (the feet hold about -9). In sim that is a moment of 0 to -0.1, not +0.2: the forward moment is
not the same in every run. Both had started leaning back (-4.5, -2.0), which guards against a fall --steady does not have. So
it now starts upright (STEADY_READY_DEG) and steers to 0: with moments -0.15 / -0.07 / 0.1 / 0.28 16 of 16 up, 14 of 16 before.
That was not enough (third run): it started at -0.4, stepped 3 s within -5..+2 and fell BACK 2 s after the last step. In all three
runs the steps moved the balance point ~5 deg back, whatever lean they started from, and it stayed there; the correction only
worked forward and stopped with the steps. In sim a moment of -0.1..-0.2 that stays on after the steps does the same. So the knees
now correct both ways, keep doing so while it stands afterwards, and lean_adjust slowly finds the new balance point. Moments
-0.3 / -0.15 / 0 / 0.3, 2 robots each: 8 of 8 up, 6 of 8 before. lean_adjust 0.8 lost one.
IT DID NOT WALK. With that the fourth run stayed within 3 deg while stepping and for 28 s after, but its feet hardly left the floor:
in sim that step, made for slower legs, lifts a whole sole in 0% of the swings and moves 0.3 cm/s. config/gaits/normal_step_v2.npz
was searched on legs as fast as the robot's (bundle with that motion, a zeroed network and gait_leg_slow_s 0). Under --steady,
moments -0.2..0.2, 3 s: size 0.8 15 of 16 up, lifts 26% and 14 cm; size 1.0 18 of 20 up, 55% and 18 cm.
"""

from __future__ import annotations

import numpy as np

PHASE_DIM = 3                   # sin(phase), cos(phase), gait running
KNEE_BACK_DEG = 20.0            # the walk needs this much; in sim 12/12 robots up, 9/12 at 15, 0/12 at 10
JVEL_ALPHA = 1.0                # training had no joint-speed filter; the standing one (0.35) cost 3 of 24
LEG_SLOW_S = 0.20               # s, first-order lag on the hip and knee commands while walking
LEAN_READY_DEG = (-4.5, -1.5)    # forward lean the first step may start from (- = back)
STEADY_READY_DEG = (-2.0, 1.0)   # ... with --steady
STEADY = dict(net_scale=0.0, step_scale=0.8, lean_gain=1.0, lean_adjust=0.5, lean_after=0.25, hold_waist_pitch=True, turn_gain=0.5)
# turn_gain: with nothing attached the robot turned left 24 deg (size 0.8) and 41 deg (1.0) in 3 s (12/29 23:16, 23:17). In sim 1 deg of
# hip-yaw swing in step with sin(phase) turns it ~9 deg in 3 s, either way; a quarter cycle earlier does nearly nothing. A steady
# 0.2 N m twist, 4 robots: 21 deg turned without, 8 with gain 0.3, 0-1 with 0.3-0.5 and turn_trim 2. Gain 1 on the unaveraged heading overcorrects.
# lean_after: on 12/29 20:29 the robot rocked +-4 deg at 1.4 Hz for over a minute after the steps, with lean_gain still 1.0;
# standing before them, without it, it was calm. Sim, gain 0.25 / 1 / 2 / 3 after the steps: pitch rate 1 / 2 / 4 / 7 deg/s rms,
# all up at moments -0.15 and 0.15. Sim rocks far less than the robot (19 deg/s), so it shows the direction, not the size.
LEAN_AIM_DEG, LEAN_KNEE_MAX_DEG, LEAN_TAU_S = 0.0, 12.0, 0.15       # what lean_gain steers to, its limit, its filter
LEAN_BACK_MAX_DEG, LEAN_ADJUST_MAX_DEG = 8.0, 8.0      # limits of the correction against a backward lean, and of lean_adjust
TURN_MAX_DEG = 12.0             # most the hip yaws swing to hold the heading
JVEL_CLAMP = 4.0                # rad/s; the walk itself peaks at 2.5


class WalkGait:
    """The clock and the motion. gait time < 0: standing on the baseline, clock stopped."""

    def __init__(self, t, q, period, baseline, clamp, tau=0.3, hz=40.0, left_first=False, leg_slow_s=LEG_SLOW_S,
                 turn_gain=0.0, lean_gain=0.0, lean_adjust=0.0):
        self.t = np.asarray(t, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float32)
        self.period = float(period)
        self.baseline = np.asarray(baseline, dtype=np.float32)
        self.clamp = np.asarray(clamp, dtype=np.float32)
        self.tau, self.hz = float(tau), float(hz)
        self.leg_slow_s = float(leg_slow_s)     # 0 in bundles trained on joints as fast as the robot's
        # The corrections the network trained on top of (walk_true_legs.yaml): WalkController uses them unless told otherwise.
        self.turn_gain, self.lean_gain, self.lean_adjust = float(turn_gain), float(lean_gain), float(lean_adjust)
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

    def fade(self, g: float) -> float:
        """0 while standing, up to 1 over the first cycle."""
        return 0.0 if g < 0.0 else min(1.0, g / self.period)

    def reference(self, g: float) -> np.ndarray:
        """The motion now, faded in from the baseline over the first cycle."""
        if g < 0.0:
            return self.baseline.copy()
        tt = self.phase(g) * self.period
        t_ext = np.append(self.t, self.period)
        i = int(np.clip(np.searchsorted(t_ext, tt, side="right") - 1, 0, len(self.t) - 1))
        f = (tt - t_ext[i]) / (t_ext[i + 1] - t_ext[i])
        q = ((1 - f) * self.q[i] + f * self.q[(i + 1) % len(self.t)]).astype(np.float32)
        w = self.fade(g)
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


class LeanStart:
    """While the robot stands: how far to bend the knees to lean as the walk needs it, and whether it may take its first step."""

    def __init__(self, dt, window=LEAN_READY_DEG, gain=0.4, max_rate=0.5, trim_deg=(-1.0, 2.5),
                 settled_deg=1.0, calm_rad_s=0.15, calm_s=1.0):
        self.dt, self.window, self.target = float(dt), tuple(window), float(np.mean(window))
        self.gain, self.max_rate, self.trim_deg = float(gain), float(max_rate), tuple(trim_deg)    # 1/s, deg/s, deg
        self.settled_deg = float(settled_deg)    # close enough: leave the knees alone
        self.calm_rad_s, self.need = float(calm_rad_s), int(round(calm_s / dt))
        self.lean, self.trim, self._calm = 0.0, 0.0, 0

    @property
    def ready(self) -> bool:
        return self._calm >= self.need

    def update(self, proj_grav, ang_vel) -> float:
        """One standing frame -> knee trim, deg. Only a calm robot is adjusted, so hands and pushes are not chased."""
        self.lean = float(np.degrees(np.arctan2(proj_grav[0], -proj_grav[2])))
        calm = float(np.max(np.abs(ang_vel))) < self.calm_rad_s
        good = self.window[0] <= self.lean <= self.window[1]
        self._calm = self._calm + 1 if calm and good else 0
        if calm and abs(self.lean - self.target) > self.settled_deg:
            rate = np.clip(self.gain * (self.lean - self.target), -self.max_rate, self.max_rate)
            self.trim = float(np.clip(self.trim + rate * self.dt, *self.trim_deg))
        return self.trim

    def waiting_for(self) -> str:
        """For the person holding the robot. HIPS: the IMU is on the pelvis, and the standing pose holds the upper body 7 deg
        further back, so hips 3 deg forward look like a robot leaning 4 deg back (12/29)."""
        way = "forward" if self.lean > 0 else "back"
        txt = f"hips leaning {abs(self.lean):.1f} deg {way}, knees {self.trim:+.1f} deg"
        if self.window[0] <= self.lean <= self.window[1]:
            return txt + ": good, now it must stay still for a second"
        if self.trim >= self.trim_deg[1] and self.lean > self.window[1]:
            return txt + ": the weight is too far FORWARD to walk. Set it down again, leaning a little back"
        if self.trim <= self.trim_deg[0] and self.lean < self.window[0]:
            return txt + ": the weight is too far BACK to walk. Set it down again, a little further forward"
        return txt + f": adjusting to between {self.window[0]:+g} and {self.window[1]:+g} deg (- = back). Hands off"


class WalkController:
    """One control frame: sensors + gait time -> servo units, as the walking env turns them into a command.

    `motion_only` plays the motion with no network and no feedback law (for a robot hanging in the air).
    `fade_network` False keeps the network on while standing, as in training (for comparing with the env).
    `leg_slow_s` lags the hip and knee commands while walking; None = what the bundle says; 0 for the old training sim, whose joints lag already.
    Never applied to motion_only.
    `net_scale`, `step_scale`: 0..1 of the network and of the motion's size, for finding on the robot (on a safety line)
    which part tips it over. 1 and 1 is the walk as trained.
    `lean_gain`, `lean_adjust`, `turn_gain`: None = what the bundle says (0 in bundles that trained without them).
    `lean_gain`: extra bend of both knees while walking, deg per deg of lean forward of LEAN_AIM_DEG; not slowed.
    `lean_adjust` (1/s): lean_gain works both ways and stays on after the steps, plus a bend that grows this fast per deg of lean.
    `turn_gain`: hold the heading of the first step: swing the hip yaws this many deg per deg turned (gyro, mean of the last
    cycle), at most TURN_MAX_DEG. `turn_trim` (deg): a swing always added, + turns right, for a robot that always turns left.
    `lean_after`: with lean_adjust, the lean_gain it eases to over one cycle after the last step; None = no change.
    `hold_waist_pitch`: leave the waist's fore-aft joint at its standing angle."""

    def __init__(self, m, policy, builder, gait: WalkGait, motion_only: bool = False, fade_network: bool = True,
                 leg_slow_s: float = None, net_scale: float = 1.0, step_scale: float = 1.0,
                 lean_gain: float = None, hold_waist_pitch: bool = False, lean_adjust: float = None,
                 lean_after: float = None, turn_gain: float = None, turn_trim: float = 0.0):
        if not (0.0 <= net_scale <= 1.0 and 0.0 <= step_scale <= 1.0):
            raise ValueError(f"net_scale {net_scale:g} and step_scale {step_scale:g} must be between 0 and 1")
        if lean_gain is None and gait.lean_gain > 0.0 and lean_after is None:
            lean_after = STEADY["lean_after"]           # after the steps the robot stands on the law alone, as with --steady
        lean_gain = gait.lean_gain if lean_gain is None else lean_gain
        lean_adjust = gait.lean_adjust if lean_adjust is None else lean_adjust
        turn_gain = gait.turn_gain if turn_gain is None else turn_gain
        self.net_scale, self.step_scale = float(net_scale), float(step_scale)
        self.lean_gain, self.hold_waist_pitch = float(lean_gain), bool(hold_waist_pitch)
        self._lean, self._lean_w = LEAN_AIM_DEG, 0.0
        self.lean_adjust, self._adjust, self._stepped = float(lean_adjust), 0.0, False
        self.lean_after, self._after = (self.lean_gain if lean_after is None else float(lean_after)), 0.0
        self.turn_gain, self.turn_trim = float(turn_gain), float(turn_trim)
        self.turned_deg, self._turns = 0.0, []                          # + = turned left since the first step
        self.hip_yaws = [[j.dof for j in m.joints].index(k) for k in ("R_hip_yaw", "L_hip_yaw")]
        self.waist_pitch = [j.dof for j in m.joints].index("waist_pitch")
        self.m, self.policy, self.builder, self.gait = m, policy, builder, gait
        self.motion_only, self.fade_network = bool(motion_only), bool(fade_network)
        self.lo, self.hi = m.command_limits()
        builder.last_action = np.clip(gait.baseline, self.lo, self.hi).astype(np.float32)
        self.leg_slow_s = 0.0 if motion_only else float(gait.leg_slow_s if leg_slow_s is None else leg_slow_s)
        self.legs = np.array([("hip" in j.dof or "knee" in j.dof) for j in m.joints])
        self.knees = np.array([j.dof.endswith("_knee") for j in m.joints])
        self.knee_trim_deg = 0.0            # set by LeanStart while standing, kept while walking
        self._lagged = builder.last_action.copy()
        self.sent, self._slow = builder.last_action.copy(), 0.0
        self.q_prior = None
        self.obs = None

    def step(self, proj_grav, ang_vel, jpos, g: float):
        frame = self.builder.frame(proj_grav, ang_vel, jpos)
        self.obs = np.concatenate([self.builder.obs(frame), self.gait.features(g)]).astype(np.float32)
        q_ref = self.gait.reference(g)
        if self.step_scale != 1.0:
            q_ref = (self.gait.baseline + self.step_scale * (q_ref - self.gait.baseline)).astype(np.float32)
        if self.hold_waist_pitch:
            q_ref = q_ref.copy()
            q_ref[self.waist_pitch] = self.gait.baseline[self.waist_pitch]
        q_ref = self._hold_heading(q_ref, proj_grav, ang_vel, g)
        raw = q_ref.copy()
        if not self.motion_only:
            self.q_prior = self.policy.prior_term(frame)
            net = self.gait.fade(g) if self.fade_network else 1.0
            net *= self.net_scale
            raw = q_ref + net * self.policy.predict(self.obs) + self.q_prior
        raw = np.clip(raw, self.lo, self.hi)
        raw = np.clip(raw, q_ref - self.gait.clamp, q_ref + self.gait.clamp)
        tau = self.gait.tau
        applied = np.clip((1.0 - tau) * self.builder.last_action + tau * raw, self.lo, self.hi).astype(np.float32)
        self.builder.last_action = applied
        self._lagged = self._slow_legs(applied, g)
        self.sent = self._lagged
        knee = self.knee_trim_deg + self._lean_knee(proj_grav, g)
        if knee:
            self.sent = np.clip(self._lagged + self.knees * np.radians(knee), self.lo, self.hi).astype(np.float32)
        return self.m.rad_to_units(self.sent), self.sent

    def _hold_heading(self, q_ref, proj_grav, ang_vel, g: float):
        """Turn back towards the heading of the first step."""
        if (self.turn_gain <= 0.0 and not self.turn_trim) or self.motion_only or g < 0.0:
            return q_ref
        up = -np.asarray(proj_grav, dtype=np.float64)
        rate = float(np.dot(ang_vel, up) / max(np.linalg.norm(up), 1e-6))
        self.turned_deg += np.degrees(rate) / self.gait.hz
        self._turns = (self._turns + [self.turned_deg])[-int(round(self.gait.period * self.gait.hz)):]
        swing = np.clip(self.turn_trim + self.turn_gain * np.mean(self._turns), -TURN_MAX_DEG, TURN_MAX_DEG)
        swing = np.radians(swing) * self.gait.fade(g) * np.sin(2.0 * np.pi * self.gait.phase(g))
        q_ref = q_ref.copy()
        q_ref[self.hip_yaws] += np.array([swing, -swing], dtype=np.float32)
        return q_ref

    def _lean_knee(self, proj_grav, g: float) -> float:
        """Extra knee bend (deg) against a lean: in with the steps; out over one cycle after them unless lean_adjust is on."""
        if self.lean_gain <= 0.0 or self.motion_only:
            return 0.0
        dt = 1.0 / self.gait.hz
        lean = float(np.degrees(np.arctan2(proj_grav[0], -proj_grav[2])))
        self._lean += min(dt / LEAN_TAU_S, 1.0) * (lean - self._lean)
        self._stepped = self._stepped or g >= 0.0
        off = self._lean - LEAN_AIM_DEG
        if self.lean_adjust <= 0.0:
            self._lean_w = max(self.gait.fade(g), self._lean_w - dt / self.gait.period)
            return self._lean_w * float(np.clip(self.lean_gain * off, 0.0, LEAN_KNEE_MAX_DEG))
        self._lean_w = max(self.gait.fade(g), self._lean_w)
        if self._stepped:
            self._adjust = float(np.clip(self._adjust + self.lean_adjust * dt * np.clip(off, -6.0, 6.0),
                                         -LEAN_ADJUST_MAX_DEG, LEAN_ADJUST_MAX_DEG))
            self._after = 0.0 if g >= 0.0 else min(1.0, self._after + dt / self.gait.period)
        gain = self.lean_gain + self._after * (self.lean_after - self.lean_gain)
        return self._lean_w * float(np.clip(gain * off, -LEAN_BACK_MAX_DEG, LEAN_KNEE_MAX_DEG)) + self._adjust

    def _slow_legs(self, applied, g: float):
        """The lag comes in with the network and goes out over one cycle after the last step, so nothing jumps."""
        if self.leg_slow_s <= 0.0:
            return applied
        dt = 1.0 / self.gait.hz
        self._slow = max(self.gait.fade(g), self._slow - dt / self.gait.period)
        follow = 1.0 - self._slow * float(np.exp(-dt / self.leg_slow_s))
        return np.where(self.legs, self._lagged + follow * (applied - self._lagged), applied).astype(np.float32)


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
