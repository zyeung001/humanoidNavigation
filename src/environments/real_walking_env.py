# real_walking_env.py
"""Real-robot walking: PPO learns corrections on top of a phase-clocked reference gait.

Built on StandingEnv (the flex plant, the 228-dim proprioceptive obs, the real command chain:
clip -> residual box -> EMA -> dead time -> servo lag), so the body, sensing and action path are
the ones the deployed standing controller runs on. What it adds:

  * a REFERENCE gait, one cycle of joint targets q_ref(phase) and the sole heights it produced
    (`walk_reference`, an .npz from scripts/build_walk_reference.py). The residual box is centred
    on q_ref(phase) every step, so a network that outputs zero walks the reference (plus the
    feedback prior, if one is configured) and the policy's job is the feedback that keeps that
    gait upright on a plant it was not tuned for.
  * the phase as two obs dims, [sin, cos], appended after the history stack (the clock the robot
    would run).
  * a reward for following the reference (joint pose and sole heights) and for the forward speed
    the reference makes, plus upright, heading and smoothness terms.
  * a reward for real forward travel (both off by default, on in walk_step_to_v2):
      - `progress`: the REAR sole's new ground, ratcheted, so standing still, rocking, a
        split stance or a dive earn nothing;
      - `step`: a bonus at each touchdown of a foot that cleared `walk_step_clear_m` in the air
        and landed ahead of both its take-off and its furthest landing, so a slide or a hop in
        place earns nothing.
    and, with `walk_missed_step_terminate`, an episode ends (like a fall) when a step the
    reference lifts a foot for has not been landed `walk_step_grace_s` after its swing ends:
    without it, not stepping is a safe option a fall-averse policy takes (early termination, as
    in DeepMimic).
    WHY (11/14, walk_step_to-1113-2300): with only the speed and sole-height terms, a policy that
    slid its feet and never stepped kept ~97% of the reward (0.5 cm/s target: standing still paid
    95% of the speed term; the swing is 5% of the cycle), stayed up 24/24 held out, and walked
    0.11 cm/s instead of 0.5.

WHY A REFERENCE (11/13/2026, scratchpad walk/ feasibility). This body cannot walk statically: the
legs are hip roll/yaw/pitch + knee with no ankle, hip flexion stops at +0.35 rad and a bent knee
tips the foot toe-down. A trajectory search through the real command chain found that it CAN
step: lean onto one foot over ~1 s, lift the other for ~0.45 s (2-3 cm), land it 5 cm forward.
Plain PPO never found even standing feedback from scratch on this robot (scratch_base tied the
held pose), so the gait is given and RL learns to keep it on its feet.
"""
from typing import Optional

import mujoco
import numpy as np
from gymnasium.spaces import Box

from .standing_env import StandingEnv

PHASE_DIM = 3                  # sin(phase), cos(phase), gait running (0 while standing first)


def sole_boxes(model, foot_body_ids):
    """(geom id, its 8 box corners in the geom frame) for the collision box of each foot (R, L)."""
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    out = []
    for body in list(foot_body_ids)[:2]:
        g = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                 and (model.geom_contype[g] | model.geom_conaffinity[g]))
        out.append((g, corners * model.geom_size[g]))
    return out


def sole_heights(data, boxes) -> np.ndarray:
    """Lowest corner of each sole box above the floor (z = 0), m."""
    return np.array([float((data.geom_xpos[g] + c @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min())
                     for g, c in boxes], dtype=np.float32)


class GaitReference:
    """One periodic cycle of joint targets and sole heights, linearly interpolated in phase."""

    def __init__(self, t, q, foot_z, period_s, advance_m):
        self.t = np.asarray(t, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float32)
        self.foot_z = np.asarray(foot_z, dtype=np.float32)
        self.period = float(period_s)
        self.advance = float(advance_m)
        if self.q.ndim != 2 or len(self.t) != len(self.q) or len(self.t) != len(self.foot_z):
            raise ValueError("reference arrays t, q, foot_z must have the same length")
        if not (self.t[0] == 0.0 and np.all(np.diff(self.t) > 0) and self.t[-1] < self.period):
            raise ValueError("reference t must start at 0, increase, and end before period_s")

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["t"], z["q"], z["foot_z"], z["period_s"], z["advance_m"])

    @property
    def speed(self) -> float:
        """Forward speed the reference makes, m/s."""
        return self.advance / self.period

    def __call__(self, time_s: float):
        """(q_ref, foot_z_ref) at time_s, wrapping every period (the last sample joins the first)."""
        tt = float(time_s) % self.period
        t_ext = np.append(self.t, self.period)
        i = int(np.clip(np.searchsorted(t_ext, tt, side="right") - 1, 0, len(self.t) - 1))
        f = (tt - t_ext[i]) / (t_ext[i + 1] - t_ext[i])
        j = (i + 1) % len(self.t)
        return ((1 - f) * self.q[i] + f * self.q[j]).astype(np.float32), \
               ((1 - f) * self.foot_z[i] + f * self.foot_z[j]).astype(np.float32)


def swing_ends(t, z, clear_m) -> np.ndarray:
    """End times (s, within the cycle) of each stretch where a reference sole is above clear_m."""
    up = np.asarray(z) > clear_m
    ends = [t[i] for i in range(len(t)) if up[i] and not up[(i + 1) % len(t)]]
    return np.array([e + (t[1] - t[0]) for e in ends]) if len(t) > 1 else np.zeros(0)


def steps_due(gait_time_s, deadlines, period_s) -> int:
    """How many reference swings with these deadlines have passed by gait_time_s."""
    if gait_time_s < 0.0 or len(deadlines) == 0:
        return 0
    cycles, tt = divmod(gait_time_s, period_s)
    return int(cycles) * len(deadlines) + int(np.sum(np.asarray(deadlines) <= tt))


def pay_progress(gain_m, credit_m, accrue_m, cap_m):
    """Progress paid under a speed cap (a token bucket): credit grows by accrue_m per step up to
    cap_m, and only gain the credit covers is paid. Returns (paid_m, new credit_m)."""
    credit = min(credit_m + accrue_m, cap_m)
    paid = min(gain_m, credit)
    return paid, credit - paid


class StepTracker:
    """Real steps of each foot, from its sole height and position along the walking direction.

    A foot is in the air from when its sole rises above `lift_m` until it is back below `land_m`.
    A touchdown counts as a step when the sole cleared `clear_m` in between; its gain is how far
    it landed ahead of both where it took off and the furthest it had landed before (so stepping
    back and forth, or sliding forward and then hopping in place, gains nothing)."""

    def __init__(self, n_feet=2, lift_m=0.005, land_m=0.002, clear_m=0.015):
        self.n, self.lift_m, self.land_m, self.clear_m = n_feet, lift_m, land_m, clear_m
        self.reset(np.zeros(n_feet))

    def reset(self, x):
        self.best = np.asarray(x, dtype=np.float64).copy()
        self.air = np.zeros(self.n, dtype=bool)
        self.x_off = self.best.copy()
        self.peak = np.zeros(self.n)
        self.count = np.zeros(self.n, dtype=int)

    def update(self, z, x) -> np.ndarray:
        """Feed one control step; returns each foot's gain (m) if it just landed a step, else 0."""
        gain = np.zeros(self.n)
        for i in range(self.n):
            if not self.air[i]:
                if z[i] > self.lift_m:
                    self.air[i], self.x_off[i], self.peak[i] = True, x[i], z[i]
                continue
            self.peak[i] = max(self.peak[i], z[i])
            if z[i] < self.land_m:
                self.air[i] = False
                if self.peak[i] >= self.clear_m:
                    g = x[i] - max(self.x_off[i], self.best[i])
                    if g > 0.0:
                        gain[i] = g
                        self.count[i] += 1
                self.best[i] = max(self.best[i], x[i])
        return gain


class RealWalkingEnv(StandingEnv):
    def __init__(self, render_mode: Optional[str] = None, config=None):
        super().__init__(render_mode=render_mode, config=config)
        cfg = self.cfg
        if not np.any(self.residual_clamp > 0.0):
            raise ValueError("real_walking needs residual_clamp > 0: the policy acts around q_ref")
        self.ref = self._load_reference(cfg)
        if self.ref.q.shape[1] != self.env.action_space.shape[0]:
            raise ValueError(f"reference has {self.ref.q.shape[1]} joints, the robot "
                             f"{self.env.action_space.shape[0]}")
        # The servos trail the command by ~90 ms (dead time + lag) and the EMA adds ~70 ms, so
        # the joints are compared with the reference this much earlier.
        self.walk_track_lag_s = float(cfg.get("walk_track_lag_s", 0.15))
        self.w_pose = float(cfg.get("walk_pose_weight", 1.0))
        self.k_pose = float(cfg.get("walk_pose_k", 20.0))           # per rad^2, mean over joints
        self.w_foot = float(cfg.get("walk_foot_weight", 2.0))
        self.k_foot = float(cfg.get("walk_foot_k", 2000.0))         # per m^2, summed over feet
        self.w_speed = float(cfg.get("walk_speed_weight", 2.0))
        self.k_speed = float(cfg.get("walk_speed_k", 2000.0))       # per (m/s)^2
        self.speed_tau_s = float(cfg.get("walk_speed_tau_s", 1.0))  # EMA of forward COM velocity
        self.w_up = float(cfg.get("walk_upright_weight", 1.0))
        self.w_heading = float(cfg.get("walk_heading_weight", 0.5))
        self.w_alive = float(cfg.get("walk_alive_bonus", 0.5))
        self.w_rate = float(cfg.get("walk_action_rate_weight", 0.5))
        self.fall_penalty = float(cfg.get("walk_fall_penalty", 10.0))
        # Torso smoothness (off by default). WHY (11/17): v4 walked by throwing its upper body,
        # the waist roll swinging ~60 deg at up to 90 deg/s; the user rejected it on video.
        # torso_rate: base roll/pitch angular velocity^2 (rad/s); waist_rate: waist roll and
        # pitch joint velocity^2.
        self.w_torso_rate = float(cfg.get("walk_torso_rate_weight", 0.0))
        self.w_waist_rate = float(cfg.get("walk_waist_rate_weight", 0.0))
        self._waist_dof = None
        # Foot slip (off by default): a sole on the floor (< walk_slip_contact_m up) that moves
        # sideways or forward costs walk_slip_weight per m/s, summed over the feet. WHY (11/18):
        # walk_march kept the torso quiet but its feet scrubbed ~75 cm SIDEWAYS per 30 s (more
        # than they moved forward); the user asked why the feet slide side to side.
        self.w_slip = float(cfg.get("walk_slip_weight", 0.0))
        self.slip_contact_m = float(cfg.get("walk_slip_contact_m", 0.003))
        # Which sliding is costed: "xy" (any) or "y" (sideways only -- for a gait whose left
        # foot is MEANT to slide forward, like march_v1).
        axes = str(cfg.get("walk_slip_axes", "xy"))
        if axes not in ("xy", "y"):
            raise ValueError(f"walk_slip_axes must be 'xy' or 'y', not {axes!r}")
        self._slip_cols = [0, 1] if axes == "xy" else [1]
        self._sole_xy = None
        # Real forward travel (off by default; see the module docstring). progress pays
        # walk_progress_weight per reference cycle's advance of new rear-sole ground; step pays
        # walk_step_bonus per walk_step_ref_m a foot lands ahead (capped at 1.25 steps).
        self.w_progress = float(cfg.get("walk_progress_weight", 0.0))
        self.w_step = float(cfg.get("walk_step_bonus", 0.0))
        self.step_ref_m = float(cfg.get("walk_step_ref_m", 0.05))
        self.steps = StepTracker(clear_m=float(cfg.get("walk_step_clear_m", 0.015)))
        self._rear_best = 0.0
        self.rear_progress_m = 0.0
        # Speed cap on what progress pays (m/s; None = uncapped). WHY (11/16): uncapped, the v3
        # fine-tune slid ~3 cm/s and fell more on ordinary floors (67 vs run 2's 74 of 120 up
        # across mu 0.3-1.5), all its extra distance being sliding. Above the cap, going faster
        # earns nothing, so staying up wins. Credit carries up to one reference cycle's advance,
        # so the burst of a step or a slide is paid in full at the cap's average speed.
        ms = cfg.get("walk_progress_max_speed")
        self.progress_max_speed = None if ms is None else float(ms)
        self._progress_credit = 0.0
        # One friction coefficient per episode for EVERY contact (floor and robot alike), drawn
        # log-uniform from walk_friction_range. MuJoCo uses the larger of a contact pair's two
        # coefficients, and the floor's is 1.0, so the plant's per-geom friction randomisation
        # (rand_friction_range) never made a contact slipperier than ~0.6-1.0: run 2 trained on
        # mu ~0.8-1.4 and kept 5/12 up at 0.4 (11/15). Setting all of them alike makes the drawn
        # value the contact's. Off (None) by default.
        fr = cfg.get("walk_friction_range")
        self.friction_range = None if fr is None else (float(fr[0]), float(fr[1]))
        m = self.env.unwrapped.model
        self._contact_geoms = np.array([g for g in range(m.ngeom)
                                        if m.geom_contype[g] | m.geom_conaffinity[g]], dtype=int)
        self.friction = None
        self.missed_step_terminate = bool(cfg.get("walk_missed_step_terminate", False))
        grace = float(cfg.get("walk_step_grace_s", 0.5))
        # Deadlines in the cycle (s) by which each foot must have landed each reference swing.
        self.step_deadlines = [swing_ends(self.ref.t, self.ref.foot_z[:, i], self.steps.clear_m)
                               + grace for i in range(2)]
        # Each episode stands this long (s, drawn per episode) before the gait clock starts: the
        # reference was recorded from a settled stance, and the robot spawns a few mm up.
        ss = cfg.get("walk_stand_s", [1.0, 2.0])
        self.walk_stand_s = (float(ss), float(ss)) if np.isscalar(ss) else (float(ss[0]), float(ss[1]))
        self._stand_s = self.walk_stand_s[0]
        self._stand_z = np.zeros(2, dtype=np.float32)
        self._episode_offset = np.zeros_like(self.residual_baseline)
        self._speed_ema = 0.0
        self._yaw0 = 0.0
        self._foot_geoms = None
        self._chest = None
        # The reward counts the gait as running this long after the clock starts: the joints trail
        # the reference by walk_track_lag_s.
        self._gait_lag_s = self.walk_track_lag_s

        # The clock goes after the ACTOR's obs and before the privileged block (if any): the actor
        # reads only the first actor_obs_dim entries, so appended last it would never see it.
        base_dim = int(self.observation_space.shape[0])
        self.walking_obs_dim = base_dim + PHASE_DIM
        self.actor_obs_dim = self.frozen_obs_dim + PHASE_DIM
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(self.walking_obs_dim,),
                                     dtype=np.float32)
        print(f"  RealWalkingEnv: reference {cfg.get('walk_reference', 'none')} (period {self.ref.period:.2f} s, "
              f"{100 * self.ref.advance:.1f} cm/cycle = {100 * self.ref.speed:.1f} cm/s); "
              f"obs {base_dim} + phase {PHASE_DIM} = {self.walking_obs_dim}")

    def _load_reference(self, cfg) -> GaitReference:
        return GaitReference.load(cfg["walk_reference"])

    # ----- time and phase -----
    @property
    def time_s(self) -> float:
        return self.current_step * self._control_dt

    @property
    def gait_time_s(self) -> float:
        """Time on the gait clock: negative while the episode's opening stand lasts."""
        return self.time_s - self._stand_s

    def reference(self, gait_time_s: float):
        """(q_ref, sole heights, gait running) at a gait-clock time; the stance before it starts."""
        if gait_time_s < 0.0:
            return self.residual_baseline.astype(np.float32), self._stand_z, 0.0
        q, z = self.ref(gait_time_s)
        return q, z, 1.0

    def phase(self, gait_time_s: float) -> float:
        """Position in the cycle, 0..1 (held at its start during the opening stand)."""
        return (max(gait_time_s, 0.0) % self.ref.period) / self.ref.period

    def phase_features(self) -> np.ndarray:
        g = self.gait_time_s
        ph = 2.0 * np.pi * self.phase(g)
        return np.array([np.sin(ph), np.cos(ph), 1.0 if g >= 0.0 else 0.0], dtype=np.float32)

    # ----- geometry the reward reads -----
    def sole_heights(self) -> np.ndarray:
        """Lowest point of each sole box above the floor, m (R, L)."""
        if self._foot_geoms is None:
            self._foot_geoms = sole_boxes(self.env.unwrapped.model, self.model_spec.foot_body_ids)
        return sole_heights(self.env.unwrapped.data, self._foot_geoms)

    def sole_xy(self) -> np.ndarray:
        """World (x, y) of each sole box's centre, m, shape (2, 2): (R, L) x (x, y)."""
        self.sole_heights()
        d = self.env.unwrapped.data
        return np.array([d.geom_xpos[g][:2] for g, _ in self._foot_geoms], dtype=np.float64)

    def sole_x(self) -> np.ndarray:
        """Forward (world x) position of each sole box's centre, m (R, L)."""
        self.sole_heights()                                  # builds the geom list once
        d = self.env.unwrapped.data
        return np.array([float(d.geom_xpos[g][0]) for g, _ in self._foot_geoms])

    def torso_lean(self) -> tuple:
        """The chest's sideways lean in the WORLD (rad, + = to its left) and how fast it leans (rad/s). Not the
        waist servo: the passive waist spring bends too, and 12/24 the torso swung ~67 deg while the servo
        said 21."""
        m, d = self.env.unwrapped.model, self.env.unwrapped.data
        if self._chest is None:
            self._chest = m.body("0003_8").id
        up = d.xmat[self._chest].reshape(3, 3)[:, 2]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self._chest, v, 0)
        return float(np.arctan2(up[1], up[2])), -float(v[0])          # + roll about x leans to the right

    @staticmethod
    def _yaw(quat) -> float:
        w, x, y, z = quat
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    # ----- obs -----
    def _process_observation(self, obs: np.ndarray) -> np.ndarray:
        base, n = super()._process_observation(obs), self.frozen_obs_dim
        return np.concatenate([base[:n], self.phase_features(), base[n:]]).astype(np.float32)

    # ----- step / reset -----
    def reset(self, seed: Optional[int] = None):
        # Back to the nominal centre first: StandingEnv.reset only redraws it when
        # residual_baseline_rand > 0, and otherwise it would keep the last episode's q_ref.
        self._episode_offset = np.zeros_like(self.residual_baseline)
        self._res_base_ep = self.residual_baseline.copy()
        out = super().reset(seed=seed)
        # residual_baseline_rand draws a per-episode offset of the box centre; keep it on top of
        # the moving reference instead of letting step() overwrite it.
        self._episode_offset = (self._res_base_ep - self.residual_baseline).astype(np.float32)
        self._speed_ema = 0.0
        self._yaw0 = self._yaw(self.env.unwrapped.data.qpos[3:7])
        self._stand_s = float(np.random.uniform(*self.walk_stand_s))
        if self.friction_range is not None:
            lo, hi = self.friction_range
            self.friction = float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
            self.env.unwrapped.model.geom_friction[self._contact_geoms, 0] = self.friction
        x = self.sole_x()
        self._sole_xy = self.sole_xy()
        self.steps.reset(x)
        self._rear_best = float(x.min())
        self.rear_progress_m = 0.0
        self._progress_credit = 0.0
        # Recompute the first obs: its phase dims were built before this episode's stand length.
        obs, info = out
        obs[self.frozen_obs_dim:self.frozen_obs_dim + PHASE_DIM] = self.phase_features()
        return obs, info

    def step(self, action):
        # As in standing, residual_baseline_rand moves the box, not the command: zero action
        # commands q_ref itself, and the box around it is shifted by this episode's offset.
        q_ref = self._steer(self.reference(self.gait_time_s)[0])
        self._res_base_ep = (q_ref + self._episode_offset).astype(np.float32)
        return super().step(q_ref + np.asarray(action, dtype=np.float32))

    def _steer(self, q_ref):
        """The motion with this step's own corrections in it (PeriodicWalkingEnv: the heading hold)."""
        return q_ref

    @property
    def episode_baseline(self) -> np.ndarray:
        """The pose a zero action commands now: the reference at this instant. (Scenarios start
        the robot here; until the gait clock starts that is the standing pose.)"""
        return self.reference(self.gait_time_s)[0].astype(np.float32)

    # ----- reward -----
    def fall_cause(self, height, upright_cos):
        """Why the robot counts as fallen, or None."""
        return ("height_low" if height < 0.75 else "tilt" if upright_cos < 0.5 else
                "height_high" if height > 2.0 else None)

    def measure_gait(self) -> dict:
        """What the soles, steps and torso did this control step. Call once per step: it advances
        the step tracker, the rear-foot ratchet and the sole positions."""
        data = self.env.unwrapped.data
        on = 1.0 if self.gait_time_s >= self._gait_lag_s else 0.0
        z, x = self.sole_heights(), self.sole_x()
        step_gain = self.steps.update(z, x)
        rear_gain = max(float(x.min()) - self._rear_best, 0.0)
        self._rear_best += rear_gain
        if on:
            self.rear_progress_m += rear_gain
        else:
            step_gain[:] = 0.0
            self.steps.count[:] = 0
        if self._waist_dof is None:
            m = self.env.unwrapped.model
            self._waist_dof = [int(m.jnt_dofadr[m.actuator_trnid[a][0]]) for a in (8, 9)]
        xy = self.sole_xy()
        if self._sole_xy is None:
            self._sole_xy = xy
        moved = np.abs(xy - self._sole_xy) * (z < self.slip_contact_m)[:, None]   # (foot, x/y), m
        self._sole_xy = xy
        quat = data.qpos[3:7]
        grav = self._projected_gravity(quat)
        dyaw = self._yaw(quat) - self._yaw0
        lean, lean_rate = self.torso_lean()
        return dict(on=on, torso_lean=lean, torso_lean_rate=lean_rate, z=z, step_gain=step_gain, rear_gain=rear_gain, moved=moved,
                    height=self._get_height(), upright_cos=-float(grav[2]),
                    roll=float(np.arctan2(-grav[1], -grav[2])),
                    torso_rate2=float(data.qvel[3] ** 2 + data.qvel[4] ** 2),
                    waist_rate2=float(np.sum(np.square(data.qvel[self._waist_dof]))),
                    heading_err=float(np.arctan2(np.sin(dyaw), np.cos(dyaw))))

    def gait_info(self, g: dict) -> dict:
        """The per-step numbers eval_walking.py and walking_video.py judge a gait by."""
        data = self.env.unwrapped.data
        com = data.subtree_com[1]
        return {"walk_heading_err": g["heading_err"], "upright_cos": g["upright_cos"], "height": g["height"],
                "walk_steps_R": int(self.steps.count[0]), "walk_steps_L": int(self.steps.count[1]),
                "walk_rear_progress_m": self.rear_progress_m,
                "walk_torso_rate": float(np.sqrt(g["torso_rate2"])),
                "walk_torso_lean": g["torso_lean"], "walk_torso_lean_rate": abs(g["torso_lean_rate"]),
                "walk_waist_roll": float(data.qpos[self.act_qposadr[8]]),
                "walk_waist_pitch": float(data.qpos[self.act_qposadr[9]]),
                "walk_slide_x_m": float(g["moved"][:, 0].sum()), "walk_slide_y_m": float(g["moved"][:, 1].sum()),
                "walk_pelvis_roll": g["roll"], "walk_com_y": float(com[1]), "walk_com_z": float(com[2]),
                "walk_sole_z_R": float(g["z"][0]), "walk_sole_z_L": float(g["z"][1])}

    def _compute_task_reward(self, obs, base_reward, info, action):
        data = self.env.unwrapped.data
        q_lag, z_ref, _ = self.reference(self.gait_time_s - self.walk_track_lag_s)
        q = np.asarray(data.qpos[self.act_qposadr], dtype=np.float32)
        pose_err = float(np.mean(np.square(q - q_lag)))
        g = self.measure_gait()
        on = g["on"]
        foot_err = float(np.sum(np.square(g["z"] - z_ref)))               # the reference's soles

        a = 1.0 - np.exp(-self._control_dt / max(self.speed_tau_s, 1e-6))
        self._speed_ema += a * (float(data.qvel[0]) - self._speed_ema)
        speed_err = self._speed_ema - on * self.ref.speed
        # New ground under the rear foot, and steps landed (both paid only once the gait runs).
        rear_gain, step_gain = g["rear_gain"], g["step_gain"]
        if on and self.progress_max_speed is not None:
            rear_gain, self._progress_credit = pay_progress(
                rear_gain, self._progress_credit, self.progress_max_speed * self._control_dt,
                self.ref.advance)
        slip_speed = float(np.sum(np.linalg.norm(g["moved"][:, self._slip_cols], axis=1))) / self._control_dt

        terms = {
            "pose": self.w_pose * np.exp(-self.k_pose * pose_err),
            "foot": self.w_foot * np.exp(-self.k_foot * foot_err),
            "speed": self.w_speed * np.exp(-self.k_speed * speed_err ** 2),
            "upright": self.w_up * np.exp(-8.0 * (1.0 - g["upright_cos"]) ** 2),
            "progress": on * self.w_progress * rear_gain / max(self.ref.advance, 1e-3),
            "step": self.w_step * float(np.minimum(step_gain / self.step_ref_m, 1.25).sum()),
            "heading": -self.w_heading * g["heading_err"] ** 2,
            "torso_rate": -self.w_torso_rate * g["torso_rate2"],
            "waist_rate": -self.w_waist_rate * g["waist_rate2"],
            "slip": -self.w_slip * slip_speed,
            "alive": self.w_alive,
            "action_rate": -self.w_rate * float(np.sum(np.square(self._last_action_rate))),
        }
        cause = self.fall_cause(g["height"], g["upright_cos"])
        if cause is None and self.missed_step_terminate and any(
                self.steps.count[i] < steps_due(self.gait_time_s, self.step_deadlines[i], self.ref.period)
                for i in range(2)):
            cause = "missed_step"
        if cause is not None:
            terms["termination"] = -self.fall_penalty
            self._termination_cause = cause
        self._last_reward_terms = {k: float(v) for k, v in terms.items()}
        info.update(self.gait_info(g))
        info.update({"walk_speed_ema": self._speed_ema, "walk_pose_err": pose_err, "walk_foot_err": foot_err})
        return float(sum(terms.values())), cause is not None


def make_real_walking_env(render_mode=None, config=None):
    """`walk_gait: periodic` -> a phase clock and no reference motion (periodic_walking_env.py);
    default -> corrections around the `walk_reference` gait."""
    gait = (config or {}).get("walk_gait", "reference")
    if gait == "periodic":
        from .periodic_walking_env import PeriodicWalkingEnv  # noqa: PLC0415 (it imports this module)
        return PeriodicWalkingEnv(render_mode=render_mode, config=config)
    if gait != "reference":
        raise ValueError(f"walk_gait must be 'reference' or 'periodic', not {gait!r}")
    return RealWalkingEnv(render_mode=render_mode, config=config)
