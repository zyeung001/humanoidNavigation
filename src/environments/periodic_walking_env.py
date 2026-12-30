# periodic_walking_env.py
"""Real-robot walking with NO reference motion: a phase clock says which foot should be in the
air, and the reward pays for that contact pattern, for forward speed made by stepping, and
charges for everything the user rejected on video (sway, bob, foot sliding, torso throwing).

After Siekmann et al. 2021 (arxiv 2011.01387, periodic reward composition): each foot has a swing
window in every cycle; load on the foot is penalised inside it, being off the floor outside it.

WHY (12/22/2026). Every reference gait so far leaned ~8 cm over the stance foot for ~1 s, because
an open-loop search found nothing faster, and the user rejected all of them (hip sway, bobbing,
sliding feet). At a 0.7 s cycle the COM never has to get over the foot: a pendulum 0.417 m high,
0.35 s per step, feet 16 cm apart, sways ~+-2 cm. Holding that needs feedback, which is what RL
can add and the open-loop search could not. It is a gamble: servo lag is ~0.1 s of a 0.35 s step.

WHAT THE BODY ALLOWS (measured 12/22, real command chain, real servo limits):
  * pelvis level, one leg cycled at 0.7 s: the sole's lowest corner rises 0.6 cm at best
    (knee ~0.35 rad), and a bigger knee bend LOWERS it (no ankle: the toe tips down with the shin);
  * with hip flexion = knee flexion (foot flat) the lift is 1 cm level, 2 cm at 2 deg of pelvis
    roll, 3 cm at 4 deg. So pelvis roll is free up to a few degrees, not zero;
  * the old +-0.2 rad residual box cannot lift a foot at all: the legs need ~0.35 (hip), 0.45 (knee);
  * a faster command EMA (0.5, 0.7 instead of 0.3) lifts no higher, so it stays as deployed.

Everything else is RealWalkingEnv's: the plant, sensors, command chain, knee law, servo limits,
friction range, opening stand and obs layout. Its "reference" is the constant standing pose, so a
zero action stands still under the knee law. STANDING STILL MUST NOT PAY (runs 1 and v3 found
that hole): forward speed pays 0 at standstill and only counts as far as both feet really lifted,
and an episode ends when a foot has not lifted for `walk_missed_swings` swings in a row.
"""
from typing import Optional

import numpy as np
from gymnasium.spaces import Box

from .real_walking_env import GaitReference, RealWalkingEnv
from .walk_feedback import WalkFeedback

HIP_YAWS, KNEES = [1, 5], [3, 7]    # R, L in the action order
FLOOR_M = 0.001                # a sole this high is still on the floor (contact softness, 0.2 mm at rest)
PRIV_EXTRA = 8                 # COM velocity 3, sole heights 2, foot loads 2, friction 1

# Reward weights and scales; any of them can be set in the config as walk_periodic: {name: value}.
DEFAULTS = dict(
    alive=1.5,                               # > the costs of clumsy exploration, or falling early wins;
                                             # standing still cannot farm it: missed swings end it
    clearance=2.0, clearance_m=0.015,        # lowest sole corner in swing: sqrt, so the first mm pay most
    swing_force=3.0,                         # load on a foot in its swing window, share of body weight
    stance_air=1.0,                          # foot off the floor outside its swing window
    speed=1.5, speed_cmd=0.06,               # m/s; clipped linear, 0 at standstill
    step=8.0, step_ref_m=0.04,               # at a landing ahead (StepTracker), per step_ref_m
    upright=4.0,                             # (1 - cos tilt)
    roll=60.0, roll_free_deg=3.0,            # pelvis roll beyond the free band, rad^2
    sway=0.2, sway_free_m=0.025,             # COM y about its running mean, per (cm beyond)^2
    bob=0.2, bob_free_m=0.005,               # COM z about its running mean, per (5 mm beyond)^2
    slip=6.0,                                # sole speed on the floor x its load (full from half the
                                             # weight up), per m/s. Unweighted, shifting weight cost as
                                             # much slip as it saved in swing_force: no way off standing
    drift=0.3,                               # sideways COM speed (slow EMA), per speed_cmd^2
    heading=2.0, torso_rate=0.5, waist_rate=0.2,
    posture=1.0,                             # hip yaw, waist, arms away from the stand pose, rad^2
    action_rate=0.5, saturation=0.5,
    torso_lean=0.0, torso_lean_free_deg=18.0,  # the chest's sideways lean in the world beyond the free band, rad^2
    torso_lean_rate=0.0,                     # ... and how fast it leans, (rad/s)^2 (torso_rate is the PELVIS)
    landing=0.0, landing_free=1.5,           # floor force on both feet beyond this many body weights, squared
    touch=1.0,                               # the feet pressing on each other (inward soles, 20 mm apart)
    fall=10.0,
    cap=1.0,                                 # no single cost exceeds this per step
)


def swing_weight(phase, start: float, frac: float, ramp: float) -> float:
    """1 inside the swing window [start, start + frac) of the cycle, 0 outside, with linear ramps
    of width `ramp` inside each end (so a landing a frame early or late is not a cliff)."""
    p = (float(phase) - start) % 1.0
    if p >= frac:
        return 0.0
    return float(min(1.0, p / ramp, (frac - p) / ramp)) if ramp > 0 else 1.0


def periodic_terms(m: dict, w: dict) -> dict:
    """The reward terms from one step's measurements. Pure, so the numbers for standing still or
    an ideal gait can be worked out without simulating them (tests, the table in the YAML).

    m: swing (2,) weights, load (2,) share of body weight, sole_z (2,), lift_quality 0..1,
       speed, lateral_speed, step_gain (2,) m, tilt_cos, roll, sway, bob (m), slip (m/s),
       heading, torso_rate2, waist_rate2, posture2, action_rate2, saturation2, touch (0/1, feet in contact), torso_lean, torso_lean_rate, on (gait running)."""
    on, cap = float(m["on"]), w["cap"]
    s = np.asarray(m["swing"]) * on
    z = np.asarray(m["sole_z"])

    def beyond(x, free, unit):
        return (max(abs(x) - free, 0.0) / unit) ** 2

    v = float(np.clip(m["speed"] / w["speed_cmd"], -0.3, 1.0))
    if v > 0.0:
        v *= m["lift_quality"]                      # a shuffle's speed is worth nothing
    costs = {
        "swing_force": w["swing_force"] * float(np.sum(s * np.clip(m["load"], 0.0, 1.0))),
        "stance_air": w["stance_air"] * on * float(np.sum((1 - s) * np.clip((z - 0.003) / 0.007, 0, 1))),
        "upright": w["upright"] * (1.0 - m["tilt_cos"]),
        "roll": w["roll"] * beyond(m["roll"], np.radians(w["roll_free_deg"]), 1.0),
        "sway": w["sway"] * on * beyond(m["sway"], w["sway_free_m"], 0.01),
        "bob": w["bob"] * on * beyond(m["bob"], w["bob_free_m"], 0.005),
        "slip": w["slip"] * on * m["slip"],        # (the opening stand's settling is not the gait's)
        "drift": w["drift"] * on * (m["lateral_speed"] / w["speed_cmd"]) ** 2,
        "heading": w["heading"] * m["heading"] ** 2,
        "torso_rate": w["torso_rate"] * m["torso_rate2"],
        "waist_rate": w["waist_rate"] * m["waist_rate2"],
        "posture": w["posture"] * m["posture2"],
        "action_rate": w["action_rate"] * m["action_rate2"],
        "saturation": w["saturation"] * m["saturation2"],
        "touch": w["touch"] * float(m.get("touch", 0.0)),
        "torso_lean": w["torso_lean"] * on * beyond(m.get("torso_lean", 0.0), np.radians(w["torso_lean_free_deg"]), 1.0),
        "landing": w["landing"] * on * max(float(np.sum(m["load"])) - w["landing_free"], 0.0) ** 2,
        "torso_lean_rate": w["torso_lean_rate"] * on * m.get("torso_lean_rate", 0.0) ** 2,
    }
    return {
        "alive": w["alive"],
        "clearance": w["clearance"] * float(np.sum(s * np.sqrt(np.clip((z - FLOOR_M) / (w["clearance_m"] - FLOOR_M), 0.0, 1.0)))),
        "speed": w["speed"] * on * v,
        "step": w["step"] * float(np.minimum(np.asarray(m["step_gain"]) / w["step_ref_m"], 1.25).sum()),
        **{k: -min(float(c), cap) for k, c in costs.items()},
    }


class SwingLog:
    """Did each foot lift in its scheduled swings? Judged once, when each swing window closes."""

    def __init__(self, lift_m: float):
        self.lift_m = float(lift_m)
        self.reset()

    def reset(self):
        self.peak = np.zeros(2)            # highest sole so far in the open window
        self.last_peak = np.zeros(2)       # ... in the last closed one
        self.open = np.zeros(2, dtype=bool)
        self.swings = np.zeros(2, dtype=int)
        self.lifted = np.zeros(2, dtype=int)
        self.missed_in_a_row = np.zeros(2, dtype=int)

    def update(self, in_swing, z):
        for i in range(2):
            if in_swing[i]:
                self.peak[i] = max(self.peak[i], z[i]) if self.open[i] else z[i]
                self.open[i] = True
            elif self.open[i]:
                self.open[i] = False
                self.last_peak[i] = self.peak[i]
                self.swings[i] += 1
                up = self.peak[i] >= self.lift_m
                self.lifted[i] += up
                self.missed_in_a_row[i] = 0 if up else self.missed_in_a_row[i] + 1


class PeriodicWalkingEnv(RealWalkingEnv):
    def __init__(self, render_mode: Optional[str] = None, config=None):
        super().__init__(render_mode=render_mode, config=config)
        cfg = self.cfg
        own = dict(cfg.get("walk_periodic") or {})
        unknown = set(own) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"walk_periodic: unknown key(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        self.w = {**DEFAULTS, **{k: float(v) for k, v in own.items()}}
        self.swing_frac = float(cfg.get("walk_swing_frac", 0.4))        # of the cycle, per foot
        if not 0.0 < self.swing_frac <= 0.5:
            raise ValueError("walk_swing_frac must be in (0, 0.5]: one foot is always in stance")
        self.swing_ramp = float(cfg.get("walk_swing_ramp", 0.05))
        self.missed_swings = int(cfg.get("walk_missed_swings", 6))
        self.swing_log = SwingLog(cfg.get("walk_lift_m", 0.005))
        self._phase0 = 0.0
        # A forward pitching moment on the pelvis while it steps, N m, drawn per episode and faded in with the steps.
        # WHY (12/29): the real robot pitches forward in every walk, sim did not; 0.2-0.3 N m makes sim fall as it does.
        # What causes it on the robot is unknown: this is a stand-in, not a measurement.
        pm = cfg.get("walk_pitch_moment")
        self.pitch_moment_range = None if pm is None else (float(pm[0]), float(pm[1]))
        self._pitch_moment = 0.0
        # The robot's own corrections under the network (walk_feedback.py): hip yaws steer, knees work against a lean.
        self.feedback = WalkFeedback(self._control_dt, self.ref.period, cfg.get("walk_turn_gain", 0.0),
                                     cfg.get("walk_lean_gain", 0.0), cfg.get("walk_lean_adjust", 0.0))
        self._turn_swing = self._knee_extra = 0.0
        # Hip-roll servos with gear play and a bend behind them (models/humanoid_real_cad_loose_legs.xml), drawn per episode, a
        # play for each leg and one stiffness for both. This is why the real feet do not lift (scripts/model/make_loose_legs.py).
        self.hip_play_deg, self.hip_bend_nm = cfg.get("hip_play_deg"), cfg.get("hip_bend_nm")
        self._hip_play, self._hip_bend = np.zeros(2), 0.0
        if (self.hip_play_deg is None) != (self.hip_bend_nm is None):
            raise ValueError("hip_play_deg and hip_bend_nm go together")
        if self.hip_play_deg is not None:
            mj = self.env.unwrapped.model
            self._play_ids = np.array([mj.joint(f"loose_play_{f}").id for f in "RL"])      # KeyError: a model with rigid hips
            self._bend_ids = np.array([mj.joint(f"loose_bend_{f}").id for f in "RL"])
            self._bend_damping = float(mj.dof_damping[mj.jnt_dofadr[self._bend_ids[0]]] / mj.jnt_stiffness[self._bend_ids[0]])
        # What made the robot turn (24 and 41 deg left, 12/29) is not known either: a twist on the pelvis while it steps (N m), and
        # the weight off to one side (mm, the whole robot's COM; more wires on its left). Both ways, so it cannot learn one side.
        self.twist_range, self.side_mm_range = cfg.get("walk_twist_moment"), cfg.get("walk_side_weight_mm")
        self._twist = self._side_mm = 0.0
        self._base_ipos = self.env.unwrapped.model.body_ipos[1].copy()
        self._yaw_drift = 0.0
        # The robot stands on the feedback law alone and fades the network in with the steps (walk_control.py).
        self.network_fade = bool(cfg.get("walk_network_fade", False))
        self._foot_ids = np.sort(list(self.model_spec.foot_body_ids)[:2])
        self._priv_waist = self._priv_zero = self._priv_ready = False
        self._gait_lag_s = 0.0                      # nothing to trail: the clock is the gait
        m = self.env.unwrapped.model
        self._weight_n = float(m.body_subtreemass[1] * abs(m.opt.gravity[2]))
        self._quiet_joints = np.array([1, 5] + list(range(8, 17)))      # hip yaws, waist, arms
        if self.privileged_critic:                  # what this reward reads and the actor cannot
            self._priv_waist = bool(self.waist_flex_rand_range)     # the waist's stiffness, when it varies
            self._priv_zero = self.servo_zero_rand > 0.0            # and how far off each servo's zero is
            self._priv_ready = True
            extra = PRIV_EXTRA + int(self._priv_waist) + int(self.pitch_moment_range is not None) + 3 * int(self.hip_play_deg is not None) \
                + int(bool(self.twist_range)) + int(bool(self.side_mm_range)) + (len(self._servo_zero) if self._priv_zero else 0)
            self.privileged_dim += extra
            self.walking_obs_dim += extra
            self.observation_space = Box(low=-np.inf, high=np.inf, shape=(self.walking_obs_dim,),
                                         dtype=np.float32)
        print(f"  PeriodicWalkingEnv: {self.ref.period:.2f} s cycle, each foot in swing "
              f"{self.swing_frac * self.ref.period:.2f} s, {100 * self.w['speed_cmd']:.0f} cm/s asked; "
              f"{'around ' + cfg['walk_reference'] if self._has_motion else 'no reference motion'}")

    def _load_reference(self, cfg) -> GaitReference:
        """The standing pose at every phase: zero action = stand still under the knee law. With
        `walk_reference`, that motion instead (R swings first, as the clock does)."""
        period = float(cfg.get("walk_period_s", 0.7))
        self._has_motion = bool(cfg.get("walk_reference"))
        if self._has_motion:
            ref = super()._load_reference(cfg)
            if abs(ref.period - period) > 1e-6:
                raise ValueError(f"walk_reference has a {ref.period} s cycle, walk_period_s says {period}")
            return ref
        t = np.arange(0.0, period - 1e-9, self._control_dt)
        return GaitReference(t, np.tile(self.residual_baseline, (len(t), 1)), np.zeros((len(t), 2)),
                             period_s=period, advance_m=0.0)

    # ----- clock -----
    def phase(self, gait_time_s: float) -> float:
        return (super().phase(gait_time_s) + self._phase0) % 1.0

    def reference(self, gait_time_s: float):
        """The reference on this env's clock (either foot first), faded in over the first cycle."""
        if gait_time_s < 0.0 or not self._has_motion:
            return super().reference(gait_time_s)
        q, z = self.ref(self.phase(gait_time_s) * self.ref.period)
        w = min(1.0, gait_time_s / self.ref.period)
        return ((1.0 - w) * self.residual_baseline + w * q).astype(np.float32), z, 1.0

    def _steer(self, q_ref):
        if not self._turn_swing:
            return q_ref
        q_ref = np.asarray(q_ref, dtype=np.float32).copy()
        q_ref[HIP_YAWS] += np.array([self._turn_swing, -self._turn_swing], dtype=np.float32)
        return q_ref

    def swing(self) -> np.ndarray:
        """(R, L) swing weights now, 0 while the opening stand lasts."""
        g = self.gait_time_s
        if g < 0.0:
            return np.zeros(2)
        return np.array([swing_weight(self.phase(g), s, self.swing_frac, self.swing_ramp) for s in (0.0, 0.5)])

    # ----- state -----
    def feet_touching(self) -> bool:
        """Is one foot pressing on the other?"""
        d = self.env.unwrapped.data
        pairs = np.sort(self.env.unwrapped.model.geom_bodyid[d.contact.geom[:d.ncon]], axis=1)
        return bool(np.any(np.all(pairs == self._foot_ids, axis=1)))

    def sole_heights(self) -> np.ndarray:
        """As the parent's, but a sole held up by the other foot is not off the floor: a search on
        the inward soles "stepped" by standing one foot on the other (12/23)."""
        z = super().sole_heights()
        return np.minimum(z, 0.0) if self.feet_touching() else z

    def foot_loads(self) -> np.ndarray:
        """Vertical floor force on each foot, share of body weight (R, L)."""
        f = self.env.unwrapped.data.cfrc_ext
        return np.array([max(float(f[b][5]), 0.0) for b in list(self.model_spec.foot_body_ids)[:2]]) / self._weight_n

    def _privileged_state(self) -> np.ndarray:
        com_vel = getattr(self, "_com_vel", np.zeros(3))
        mu = 1.0 if self.friction is None else self.friction
        return np.concatenate([super()._privileged_state(), 5.0 * com_vel, 50.0 * self.sole_heights(),
                               self.foot_loads(), [mu],
                               10.0 * self._servo_zero if getattr(self, "_priv_zero", False) else [],
                               [np.log(self._waist_flex_scale)] if getattr(self, "_priv_waist", False) else [],
                               self._walk_plant()]).astype(np.float32)

    def _walk_plant(self) -> list:
        """What this episode's hips and weight are like, for the critic (the pitching moment stays last)."""
        if not getattr(self, "_priv_ready", False):
            return []
        out = []
        if self.hip_play_deg is not None:
            out += [*(np.degrees(self._hip_play) - 1.5), (self._hip_bend - 10.0) / 2.0]
        if self.twist_range:
            out.append(5.0 * self._twist)
        if self.side_mm_range:
            out.append(self._side_mm / 10.0)
        if self._moment_known():
            out.append(5.0 * self._pitch_moment)
        return out

    def _moment_known(self) -> bool:
        return self.privileged_critic and getattr(self, "pitch_moment_range", None) is not None and self._priv_ready

    def _fade(self) -> float:
        return float(np.clip(self.gait_time_s / self.ref.period, 0.0, 1.0))

    def step(self, action):
        if self.pitch_moment_range is not None or self.twist_range:     # every step: scenarios clear the forces on a body they pushed
            data = self.env.unwrapped.data
            yaw, torque = self._yaw(data.qpos[3:7]), self._pitch_moment * self._fade()
            data.xfrc_applied[1, 3:6] = (-torque * np.sin(yaw), torque * np.cos(yaw), self._twist * self._fade())
        g, (pg, gyro) = self.gait_time_s, np.split(self._prior_signals.astype(np.float64), 2)
        self._turn_swing = self.feedback.turn(pg, gyro - self._gyro_false(), g, self.phase(g))
        self._knee_extra = self.feedback.knee(pg, g)
        if self.network_fade:
            action = self._fade() * np.asarray(action, dtype=np.float32)
        return super().step(action)

    def _gyro_false(self) -> np.ndarray:
        """The part of the gyro reading that is a wrong zero, less the small drift the robot really keeps. The heading is the sum of the
        gyro: with the 0.08 rad/s of the sensor-fault scenario the env would steer itself in circles, which the robot, whose zero is
        checked before every walk (0.0005 rad/s left over 72 s), does not."""
        bias = np.zeros(3)
        if self.obs_noise and self._bias_angvel is not None:
            bias = bias + self._bias_angvel
        if self._sensor_gyro_bias is not None:
            bias = bias + self._sensor_gyro_bias
        return bias - np.array([0.0, 0.0, self._yaw_drift])

    def _apply_actuator_lag(self, cmd):
        """The knee correction goes on after the command (and is not in last_action), as WalkController does it."""
        if self._knee_extra:
            cmd = np.asarray(cmd, dtype=np.float32).copy()
            cmd[KNEES] += self._knee_extra
            cmd = np.clip(cmd, self._cmd_lo, self._cmd_hi).astype(np.float32)
        return super()._apply_actuator_lag(cmd)

    def _draw_body(self):
        """This episode's hip play, bend, twist and side weight."""
        m = self.env.unwrapped.model
        if self.hip_play_deg is not None:
            self._hip_play = np.radians(np.random.uniform(*self.hip_play_deg, size=2))
            self._hip_bend = float(np.random.uniform(*self.hip_bend_nm))
            m.jnt_range[self._play_ids] = np.stack([-self._hip_play, self._hip_play], axis=1)
            m.jnt_stiffness[self._bend_ids] = self._hip_bend
            m.dof_damping[m.jnt_dofadr[self._bend_ids]] = self._bend_damping * self._hip_bend
        if self.twist_range:
            self._twist = float(np.random.uniform(*self.twist_range))
            self.env.unwrapped.data.xfrc_applied[1, 3:6] = 0.0
        if self.side_mm_range:                      # + = to its left
            self._side_mm = float(np.random.uniform(*self.side_mm_range))
            m.body_ipos[1] = self._base_ipos + [0.0, self._side_mm / 1000.0 * float(m.body_subtreemass[1] / m.body_mass[1]), 0.0]
        self._yaw_drift = float(np.random.normal(0.0, 0.002)) if self.obs_noise else 0.0

    def reset(self, seed: Optional[int] = None):
        self._draw_body()
        self.feedback.reset()
        self._turn_swing = self._knee_extra = 0.0
        self._phase0 = float(np.random.randint(2)) * 0.5               # either foot steps first
        if self.pitch_moment_range is not None:
            self._pitch_moment = float(np.random.uniform(*self.pitch_moment_range))
            self.env.unwrapped.data.xfrc_applied[1, 3:6] = 0.0
        self._com_vel = np.zeros(3)
        out = super().reset(seed=seed)
        self._com = self._com_mean = None
        self._v_ema = np.zeros(2)
        self.swing_log.reset()
        return out

    def _track_com(self):
        """COM velocity by differencing (the root's qvel is not the body's: its frame origin sits
        far from it, so every pitch or yaw rate leaks in) and the COM about its running mean."""
        com = np.asarray(self.env.unwrapped.data.subtree_com[1], dtype=np.float64).copy()
        self._com_vel = np.zeros(3) if self._com is None else (com - self._com) / self._control_dt
        self._com = com
        if self._com_mean is None or self.gait_time_s < 0.0:           # still settling onto the floor
            self._com_mean, self._v_ema[:] = com.copy(), 0.0
        a = self._control_dt / (2.0 * self.ref.period)                 # mean over ~2 cycles
        self._com_mean += a * (com - self._com_mean)
        self._v_ema += self._control_dt / self.ref.period * (self._com_vel[:2] - self._v_ema)
        return com - self._com_mean

    # ----- reward -----
    def _saturation2(self) -> float:
        """How far the raw command sat outside what can be sent (box and real servo limits)."""
        lo = np.maximum(self._res_base_ep - self.residual_clamp, self._cmd_lo)
        hi = np.minimum(self._res_base_ep + self.residual_clamp, self._cmd_hi)
        raw = self._prev_raw_action
        return float(np.sum(np.square(np.maximum(lo - raw, 0.0) + np.maximum(raw - hi, 0.0))))

    def _compute_task_reward(self, obs, base_reward, info, action):
        data = self.env.unwrapped.data
        g = self.measure_gait()                     # sole motion, steps, torso: shared with the parent
        dev = self._track_com()
        swing, load, touching = self.swing(), self.foot_loads(), self.feet_touching()
        self.swing_log.update(swing > 0.0, g["z"])
        q = np.asarray(data.qpos[self.act_qposadr])
        quality = float(np.clip(self.swing_log.last_peak / self.w["clearance_m"], 0.0, 1.0).min())
        terms = periodic_terms(dict(
            on=g["on"], swing=swing, load=load, sole_z=g["z"], lift_quality=quality,
            speed=self._v_ema[0], lateral_speed=self._v_ema[1], step_gain=g["step_gain"],
            tilt_cos=g["upright_cos"], roll=g["roll"], sway=dev[1], bob=dev[2],
            slip=float(np.sum(np.linalg.norm(g["moved"], axis=1) * np.minimum(2.0 * load, 1.0))) / self._control_dt,
            heading=g["heading_err"], torso_rate2=g["torso_rate2"], waist_rate2=g["waist_rate2"],
            posture2=float(np.sum(np.square((q - self.residual_baseline)[self._quiet_joints]))),
            action_rate2=float(np.sum(np.square(self._last_action_rate))),
            saturation2=self._saturation2(), touch=touching,
            torso_lean=g["torso_lean"], torso_lean_rate=g["torso_lean_rate"]), self.w)

        cause = self.fall_cause(g["height"], g["upright_cos"])
        if cause is None and self.missed_step_terminate and \
                self.swing_log.missed_in_a_row.max() >= self.missed_swings:
            cause = "missed_step"
        if cause is not None:
            terms["termination"] = -self.w["fall"]
            self._termination_cause = cause
        self._last_reward_terms = {k: float(v) for k, v in terms.items()}
        info.update(self.gait_info(g))
        sl = self.swing_log
        info.update({"walk_feet_touch": float(touching), "walk_floor_force": float(load.sum()), "walk_speed_ema": float(self._v_ema[0]),
                     "walk_swings_R": int(sl.swings[0]), "walk_swings_L": int(sl.swings[1]),
                     "walk_lifted_R": int(sl.lifted[0]), "walk_lifted_L": int(sl.lifted[1])})
        return float(sum(terms.values())), cause is not None
