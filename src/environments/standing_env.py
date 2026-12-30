# standing_env.py


import logging
import os
from collections import deque

import gymnasium as gym
import numpy as np
from typing import Optional
from gymnasium.spaces import Box

from . import feedback_prior
from .imu_tilt import TiltEstimate, specific_force
from .model_spec import introspect_model, is_custom_xml

logger = logging.getLogger(__name__)


class StandingEnv(gym.Wrapper):


    def __init__(self, render_mode: Optional[str] = None, config=None):
        env_id = "Humanoid-v5"
        print(f"Using {env_id} for standing task")

        # Custom MJCF support. When xml_file is unset, the standard Humanoid-v5
        # model is used and the rest of the env behaves byte-identically to the
        # legacy path (so concurrent std-humanoid training is unaffected).
        cfg_local = config or {}
        xml_file = cfg_local.get('xml_file', None)
        make_kwargs = dict(
            render_mode=render_mode,
            exclude_current_positions_from_observation=False,  # Adds +2 dims (x,y)
        )
        if xml_file is not None:
            # Gymnasium's expand_model_path rejects bare relative paths.
            xml_file = os.path.abspath(xml_file)
            make_kwargs['xml_file'] = xml_file
        env = gym.make(env_id, **make_kwargs)
        super().__init__(env)

        # Introspect when a custom xml is loaded; derive obs dim / standing
        # height / scaling so the reward function's literals tuned for the
        # 1.40 m Humanoid-v5 keep working on a robot of any size.
        self.model_spec = introspect_model(xml_file) if is_custom_xml(xml_file) else None
        self._is_custom = self.model_spec is not None
        if self._is_custom:
            ms = self.model_spec
            self.height_scale = ms.standing_com_z / 1.40   # maps real COM-z into the legacy 0..1.6 regime
            self.nominal_qpos_z = ms.standing_qpos_z
            print(f"  Custom model: {ms.xml_file}")
            print(f"    standing_com_z={ms.standing_com_z:.3f}m  qpos_z={ms.standing_qpos_z:+.3f}m")
            print(f"    height_scale={self.height_scale:.3f}  feet={ms.foot_body_ids}  obs_dim={ms.actual_obs_dim}")
        else:
            self.height_scale = 1.0
            self.nominal_qpos_z = 1.40

        # Configuration
        self.cfg = cfg_local
        self.base_target_height = 1.4
        self.max_episode_steps = self.cfg.get('max_episode_steps', 5000)
        self.current_step = 0
        
        self.domain_rand = self.cfg.get('domain_rand', False)
        self.rand_mass_range = self.cfg.get('rand_mass_range', [0.95, 1.05])
        self.rand_friction_range = self.cfg.get('rand_friction_range', [0.95, 1.05])
        # Nominal model params, captured lazily on first domain-rand reset so
        # randomization is applied relative to nominal (not compounded).
        self._nominal_body_mass = None
        self._nominal_geom_friction = None
        self._nominal_body_inertia = None

        # ======== sim2real robustness (all OFF by default => standard path unchanged) ========
        # Observation noise + per-episode sensor BIASES. A real IMU/encoder set has both
        # per-step noise and a constant per-power-cycle offset; the policy must be robust to
        # both or it limit-cycles on hardware. Only affects the proprioceptive obs path.
        self.obs_noise = bool(self.cfg.get('obs_noise', False))
        self.noise_projgrav = float(self.cfg.get('noise_projgrav', 0.02))   # IMU tilt jitter
        self.noise_angvel = float(self.cfg.get('noise_angvel', 0.05))       # gyro noise (rad/s)
        self.noise_jpos = float(self.cfg.get('noise_jpos', 0.005))          # encoder noise (rad)
        self.noise_jvel = float(self.cfg.get('noise_jvel', 0.20))           # finite-diff vel noise
        self.bias_jpos_std = float(self.cfg.get('bias_jpos', 0.015))        # per-ep encoder offset
        self.bias_angvel_std = float(self.cfg.get('bias_angvel', 0.02))     # per-ep gyro bias
        self._bias_jpos = None
        self._bias_angvel = None

        # OBSERVATION FILTER / LATENCY (mirror the deploy ObsBuilder so training sees the SAME
        # delayed, filtered, finite-diff-from-quantized obs the real loop produces). Training
        # otherwise reads exact instantaneous proj_grav/jvel with zero lag, while deploy adds a
        # proj_grav EMA + finite-diff-of-quantized-encoder jvel + jvel EMA -- roughly doubling the
        # balance-loop delay the policy was tuned for, which can drive a ~2 Hz limit cycle. Filter
        # strengths are randomized per episode (observation-latency randomization) so the policy is
        # robust across the bracket that contains the real deploy values. Off by default.
        self.obs_filter = bool(self.cfg.get('obs_filter', False))
        # Per-episode sensor errors a real build has and a single scenario offset does not cover:
        # an IMU glued on up to imu_tilt_rand_deg off true (rotates both gravity and gyro), and
        # the sensor stream arriving obs_delay_ms [lo, hi] late (fractional, linearly
        # interpolated between control frames; last_action is the controller's own and is not
        # delayed). Off by default: 0 / None = byte-identical observation.
        self.imu_tilt_rand_deg = float(self.cfg.get('imu_tilt_rand_deg', 0.0) or 0.0)
        self.obs_delay_ms = self.cfg.get('obs_delay_ms', None)
        self._imu_tilt = None
        self._obs_delay_steps = 0.0
        self._sensor_frames = deque(maxlen=8)
        # Tilt as the walking robot gets it: an accelerometer (which every landing jolts) and the gyro through a
        # filter of this time constant (s), instead of the true tilt. None = the true tilt plus noise.
        tf = self.cfg.get('obs_tilt_filter_s', None)
        self._tilt_estimate = None if tf is None else TiltEstimate(tf)
        self.obs_projgrav_alpha = self.cfg.get('obs_projgrav_alpha', [0.2, 0.5])
        self.obs_jvel_alpha = self.cfg.get('obs_jvel_alpha', [0.2, 0.5])
        self.obs_jvel_finite_diff = bool(self.cfg.get('obs_jvel_finite_diff', True))
        self.obs_encoder_quant = float(self.cfg.get('obs_encoder_quant', 0.005))  # rad/unit
        self.obs_jvel_clamp = float(self.cfg.get('obs_jvel_clamp', 2.5))
        self._obs_pg_ema = None
        self._obs_jvel_ema = None
        self._obs_prev_jpos_q = None
        self._obs_pg_alpha = 0.35
        self._obs_jvel_alpha_ep = 0.35
        # Actuator-gain randomization: real position servos differ from the MJCF kp/kv and vary
        # unit-to-unit. Scale kp/kv per episode so the policy doesn't overfit one plant.
        self.actuator_rand = bool(self.cfg.get('actuator_rand', False))
        self.actuator_rand_range = self.cfg.get('actuator_rand_range', [0.8, 1.2])
        self._nominal_gainprm = None
        self._kp_scale = None          # this episode's per-actuator kp/kv scale (privileged)
        self._lag_delay_ms = None      # this episode's per-joint dead time / time constant
        self._lag_tau_ms = None
        self._flex_scale = (1.0, 1.0)  # this episode's flex stiffness / damping scale
        self._nominal_biasprm = None
        # Servo-play randomization (models/humanoid_real_v2_soleplate_flex.xml): scale the passive
        # foot hinges' stiffness and damping per episode. The play was measured only as a share of
        # the pelvis pitch the encoders miss and a swing period, so the policy gets a range, not
        # one spring. Inert on a model without ankle_flex_* joints.
        self.flex_rand_range = self.cfg.get('flex_rand_range', None)
        self.flex_damping_rand_range = self.cfg.get('flex_damping_rand_range', None)
        self._flex_dofs = None
        # Waist-flex randomization: scale the passive waist spring (waist_flex_roll_j), drawn LOG-uniform per
        # episode, damping with its square root. WHY (12/24): walk_inward_sole walked by timing its torso to the one
        # modelled spring (27 of 40 up; 7 with it 1.5x stiffer, 0 at 4x), and nobody knows the real one: it was
        # fitted before the bracket was reprinted. flex_rand_range does not reach it (feet only).
        self.waist_flex_rand_range = self.cfg.get('waist_flex_rand_range', None)
        self._waist_flex_scale = 1.0
        self._waist_flex_nominal = None
        # Servo zeros measured a little off: every joint really stands this far (rad, 1 sd, drawn per episode, cut at
        # 2.5 sd) from where it was sent, and its encoder, zeroed at the same wrong place, reports the angle it was sent.
        # So the policy never sees it. residual_baseline_rand is not this: it only moves the policy's box.
        self.servo_zero_rand = float(self.cfg.get('servo_zero_rand', 0.0))
        self._servo_zero = np.zeros(17, dtype=np.float32)

        # Actuator LAG model: the dominant sim2real gap for the real robot. Bench step-response
        # (scripts/deploy/servo_step_response.py) measured the SCS servos at ~50 ms dead time +
        # ~120 ms first-order time constant (max ~2.1 rad/s) -- the sim position actuator instead
        # tracks its target the SAME control step. A policy trained on the instant actuator relies
        # on fast corrections the real servo can't follow -> it limit-cycles and falls. This models
        # the real response by feeding the actuator a DELAYED + low-pass-filtered version of the
        # commanded target, randomized per episode (dead time + tau cover unit-to-unit + load).
        # The obs's last_action stays the COMMANDED value and jpos reflects the lagged result, so
        # the policy sees command-vs-actual divergence exactly like hardware. Default off (legacy
        # byte-identical). Training-only: at deploy the REAL servo supplies the lag, so do NOT
        # enable this in the deploy loop (it would double-lag).
        self.actuator_lag = bool(self.cfg.get('actuator_lag', False))
        self.actuator_delay_ms = self.cfg.get('actuator_delay_ms', [30.0, 70.0])
        self.actuator_tau_ms = self.cfg.get('actuator_tau_ms', [90.0, 220.0])
        # PER-SERVO profiles. Without these every joint in sim is the same servo, which is
        # false on this robot: the 8/14 bench sweep measured dead time 41-67 ms and tau
        # 17-94 ms across the 17 joints -- L_elbow is 46+17 ms, waist_pitch 52+57. A single
        # sampled pair trains the policy on a machine that does not exist, and a policy that
        # learns one lag cannot know which joints answer late. Point this at
        # config/measured_actuator.yaml to give each joint its own measured profile,
        # jittered per episode around ITS OWN value rather than across the global spread.
        self.actuator_profiles = self.cfg.get('actuator_profiles', None)
        self.actuator_profile_jitter = float(self.cfg.get('actuator_profile_jitter', 0.3))
        self._prof_delay_ms = None
        self._prof_tau_ms = None
        if self.actuator_lag and self.actuator_profiles:
            self._prof_delay_ms, self._prof_tau_ms = self._load_actuator_profiles(
                self.actuator_profiles)
        self._control_dt = float(self.env.unwrapped.dt)   # 0.025 s (40 Hz) for the real model
        self._lag_buffer = None
        self._servo_state = None
        self._lag_alpha = 1.0
        self._lag_delay_steps = None
        # Multiplies every sampled dead time and time constant. 1.0 is exact, so nothing changes
        # unless a scenario asks for slower servos (src/robustness).
        self.actuator_lag_scale = 1.0

        # Exact sensor errors set by a scenario (set_sensor_offsets). Independent of obs_noise,
        # whose biases are random draws: these are the values a test asks for.
        self._sensor_gyro_bias = None
        self._sensor_imu_rotation = None
        self._sensor_jpos_bias = None

        # The env prints one status line every this many steps. 0 silences it (evaluation runs
        # thousands of episodes).
        self.debug_print_every = int(self.cfg.get('debug_print_every', 500))
        # Filled by _compute_task_reward. A subclass with its own reward (RealTurningEnv)
        # leaves them at these defaults, which step() must tolerate.
        self._last_reward_terms = {}
        self._termination_cause = None

        #Random height initialization for recovery training
        self.random_height_init = self.cfg.get('random_height_init', True)
        self.random_height_prob = self.cfg.get('random_height_prob', 0.3)
        self.random_height_range = self.cfg.get('random_height_range', [-0.3, 0.1])

        # Push-recovery disturbances: random VELOCITY impulses to the root during the episode
        # (and a varied initial root velocity/tilt at reset). Without this, a standing policy
        # only ever sees the perfect setpoint (ang_vel ~ 0) and trains a razor's-edge stabilizer
        # that limit-cycles on hardware the instant a real disturbance kicks it out of that tiny
        # state distribution -- exactly the measured failure (pelvis gyro hit 2.7 rad/s while the
        # bench step-response and obs were all clean). Pushing teaches it to DAMP those excursions.
        # Works for custom models too (unlike random_height_init, which is gated off). Training-only.
        self.push_enabled = bool(self.cfg.get('push_enabled', False))
        self.push_interval_steps = self.cfg.get('push_interval_steps', [50, 150])
        self.push_lin_vel = float(self.cfg.get('push_lin_vel', 0.4))   # m/s impulse on qvel[0:3]
        self.push_ang_vel = float(self.cfg.get('push_ang_vel', 1.5))   # rad/s impulse on qvel[3:6]
        self._push_countdown = 0

        # Balanced two-foot stance reward. The standing reward can be fully earned on a lopsided
        # single-leg pose that the forgiving sim tolerates but the real robot tips off of (the
        # deployed policy learned exactly that -- it froze into an "essentially on one leg" stance).
        # Rewarding even weight on both feet + a COM centered over them pulls the learned NOMINAL
        # stance to a balanced two-foot stand that transfers. Off by default. Custom model only
        # (needs foot_body_ids). Reward-only -- uses sim contact/COM, not in the deployable obs.
        self.stance_balance_weight = float(self.cfg.get('stance_balance_weight', 0.0))
        
        # Reward caps from config
        reward_caps = self.cfg.get('reward_caps', {})
        self.max_height_maintenance_penalty = reward_caps.get('max_height_maintenance_penalty', 15.0)
        self.recovery_bonus_scale = reward_caps.get('recovery_bonus_scale', 50.0)
        self.termination_penalty_constant = reward_caps.get('termination_penalty_constant', 50.0)
        
        self.reward_history = {
            'height': [], 'upright': [], 'velocity': [], 
            'angular': [], 'position': [], 'control': []
        }

        # ======== Enhanced controls (all optional via config) ========
        # Action preprocessing
        self.enable_action_smoothing = bool(self.cfg.get('action_smoothing', False))
        self.action_smoothing_tau = float(self.cfg.get('action_smoothing_tau', 0.5))  # Default 0.5 now
        self.enable_action_symmetry = bool(self.cfg.get('action_symmetry', False))
        self.enable_pd_assist = bool(self.cfg.get('pd_assist', False))
        self.pd_kp = float(self.cfg.get('pd_kp', 0.0))
        self.pd_kd = float(self.cfg.get('pd_kd', 0.0))
        self.prev_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        # Action-rate penalty: discourage high-frequency setpoint jitter (the
        # "taut string" shake). Penalizes ||a_t - a_{t-1}||^2 of the applied
        # (smoothed) action. 0.0 = off, so the legacy std-humanoid path is
        # byte-identical.
        self.action_rate_weight = float(self.cfg.get('action_rate_penalty', 0.0))
        # Saturation cap on the per-step rate penalty. Default 20.0 keeps legacy behavior, but
        # that is far below the standing bonus (~300), so the smoothness signal is negligible and
        # SATURATES during chatter -> no gradient to get smoother (why prior retrains stayed
        # jerky). Raise it (config) when smoothness is the training objective.
        self.action_rate_cap = float(self.cfg.get('action_rate_cap', 20.0))
        self._last_action_rate = np.zeros(self.env.action_space.shape, dtype=np.float32)
        # RAW action-rate penalty: charges the frame-to-frame change of the RAW network output
        # (before the tau-EMA smoothing), unlike action_rate_penalty which charges the already-
        # smoothed action and so lets the network emit jitter the EMA hides. This is the term that
        # actually pressures the policy to be LOW-GAIN -- a sensitivity probe showed it amplifies
        # sensor noise into ~0.1 rad of raw command jitter. 0.0 = off.
        self.raw_action_rate_weight = float(self.cfg.get('raw_action_rate_penalty', 0.0))
        self.raw_action_rate_cap = float(self.cfg.get('raw_action_rate_cap', 100.0))
        self._prev_raw_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        self._last_raw_action_rate = np.zeros(self.env.action_space.shape, dtype=np.float32)

        # SATURATION penalty: charges how far the RAW network output sits OUTSIDE the residual
        # clamp box. Off (0.0) reproduces the old reward exactly.
        #
        # WHY. np.clip is flat, so beyond the box edge the gradient with respect to the action
        # is EXACTLY ZERO. A mean that wanders out therefore gets nothing pulling it back, and
        # with log_std clamped at -2.0 (sigma ~0.135 rad) every sample lands outside too, so the
        # joint freezes wherever it drifted and stops being a controller at all. Measured on
        # final_real_standing_stand (9/5, 110M steps): 7 of 17 joints outside the box on more
        # than half of all frames, waist_yaw on 100% of them at -34 deg against an 11.5 deg
        # clamp, 42.5% of all joint-frames clipped. Posed statically in sim, that raw stance
        # collapses -- tilt 0.085, 25% of weight on the feet -- so it is not a pose the policy
        # is reaching for, it is a dead coordinate. The clip was the only thing standing.
        #
        # raw_action_rate_penalty makes it WORSE, not better: it charges the CHANGE in the raw
        # action, so a mean parked far outside is the cheapest thing the policy can do. The
        # existing penalty actively holds the pathology still.
        #
        # This term is deliberately on the RAW action only. What reaches the actuator is still
        # the clipped value, byte for byte, so enabling this cannot change deployed behaviour --
        # it can only change what the policy is taught to prefer. Quadratic, so the restoring
        # gradient grows with the excursion and a mean 3 clamp-widths out is pulled hardest.
        self.residual_sat_weight = float(self.cfg.get('residual_saturation_penalty', 0.0))
        self.residual_sat_cap = float(self.cfg.get('residual_saturation_cap', 50.0))
        self._last_saturation = np.zeros(self.env.action_space.shape, dtype=np.float32)

        # RESIDUAL mode (PD-baseline + bounded RL corrections): clamp the policy's action to
        # residual_baseline +/- residual_clamp before smoothing. The baseline is the settled
        # standing COMMAND (includes gravity-holding offsets, not just the pose), which stands
        # open-loop on its own; the policy can only nudge around it, so it is structurally
        # unable to command the large excursions that topple the real robot. 0.0 = off.
        # residual_clamp is a scalar OR a per-joint vector. Per-joint exists because the
        # 8/1 hardware run (runN) measured WHERE the policy saturates: waist_yaw pinned at
        # its edge 46% of frames (mean dev -0.171 of a 0.2 box) and waist_pitch 25%, while
        # the legs barely touched their limits (hip yaw 7%, hip roll 3%). The saturation was
        # entirely one-sided -- no joint alternated edges -- so the policy wants sustained
        # authority in a specific direction, in the waist, and only there. Widening every
        # joint to buy that would also hand the legs excursion room they never asked for.
        rc = self.cfg.get('residual_clamp', 0.0)
        self.residual_clamp = np.asarray(rc, dtype=np.float32)
        rb = self.cfg.get('residual_baseline', None)
        self.residual_baseline = (np.zeros(self.env.action_space.shape, dtype=np.float32)
                                  if rb is None else np.asarray(rb, dtype=np.float32))
        if np.any(self.residual_clamp > 0.0):
            assert self.residual_baseline.shape == self.env.action_space.shape, \
                f"residual_baseline shape {self.residual_baseline.shape} != action space"
            if self.residual_clamp.ndim > 0:
                assert self.residual_clamp.shape == self.env.action_space.shape, \
                    f"residual_clamp shape {self.residual_clamp.shape} != action space"
        # Per-episode uniform offset added to the baseline (and its clamp box). The 7/30
        # tether run showed sim's static balance point differs from the real robot's by
        # ~10 deg; training across a family of shifted baselines forces the policy to find
        # true vertical from proj_grav instead of trusting the anchor, and makes small
        # on-robot baseline trims (deploy --trim) in-distribution. 0.0 = off.
        self.residual_baseline_rand = float(self.cfg.get('residual_baseline_rand', 0.0))
        self._res_base_ep = self.residual_baseline.copy()

        # Where commands are clipped: the actuator ctrlrange, and with clip_to_servo_limits
        # also the REAL servo limits the deploy map clips to (servo_limits.py). Off = the
        # ctrlrange only, byte-identical to before.
        self._cmd_lo = self.env.action_space.low.astype(np.float32).copy()
        self._cmd_hi = self.env.action_space.high.astype(np.float32).copy()
        if self.cfg.get('clip_to_servo_limits', False):
            from .servo_limits import real_command_limits
            lo, hi = real_command_limits(self.cfg.get("joint_map", "config/joint_servo_map.yaml"),
                                         int(self.env.action_space.shape[0]))
            self._cmd_lo = np.maximum(self._cmd_lo, lo)
            self._cmd_hi = np.minimum(self._cmd_hi, hi)
            print(f"  Commands clipped to the real servo limits ({self.cfg.get('joint_map', 'config/joint_servo_map.yaml')})")

        # WIDE ACTION SPACE: expose a +-pi Box to the learner instead of the actuator
        # ctrlrange, so SB3 stops clipping actions before this env ever sees them.
        #
        # WHY. SB3 clips every sampled action to action_space before env.step. With the
        # space equal to ctrlrange, any output past a joint stop is cut upstream: it has no
        # effect, so it has no gradient, and residual_saturation_penalty never sees it either
        # -- it only sees what arrives here. Measured 9/24 on final_real_standing_stand
        # (175M): four joints had drifted past their stops unchecked -- R_hip_roll +0.70
        # (stop +0.349), R_elbow -0.69 and L_elbow +0.23 (both past straight), and
        # L_shoulder_roll +0.62 against a ceiling of 0.0 that turned out to be a mis-set range
        # in the MJCF. Every sim tool used model.predict(), which clips to the same stored
        # space, so all four read as fine. The exported .npz does not clip, so the robot ran
        # the true output and railed L_shoulder_roll within 0.2 s of starting.
        #
        # The real limits are still enforced -- here, in _process_action, in deploy order --
        # so this changes what the LEARNER can see, not what the actuator can receive.
        # Requires loading an older model with custom_objects={"action_space": ...}; see
        # train_standing.py.
        if bool(self.cfg.get('wide_action_space', False)):
            n_act = self.env.action_space.shape
            self.action_space = Box(low=-np.pi, high=np.pi, shape=n_act, dtype=np.float32)

        # Yaw-rate damping. Penalizes (base yaw rate)^2 to discourage the slow
        # in-place spin that proprioceptive obs can't correct via heading
        # (projected gravity is yaw-invariant) but CAN sense via the gyro
        # (qvel[5] / base_ang_vel). 0.0 = off (legacy std path byte-identical).
        self.yaw_rate_weight = float(self.cfg.get('yaw_rate_penalty', 0.0))

        # Observation processing
        self.enable_history = int(self.cfg.get('obs_history', 0)) > 0
        self.history_len = int(self.cfg.get('obs_history', 0))
        self.obs_history = []
        self.include_com = bool(self.cfg.get('obs_include_com', False))
        self.feature_norm = bool(self.cfg.get('obs_feature_norm', False))

        # ----- Proprioceptive (deployable) observation -----
        # When True, the observation is rebuilt from ONLY quantities a real robot
        # can measure: base orientation -> projected gravity (IMU), base angular
        # velocity (gyro), joint positions (encoders), joint velocities, and the
        # last applied action. This replaces Humanoid-v5's stock obs, ~400 dims of
        # which (cinert/cvel/cfrc_ext/COM) are privileged sim state with no real
        # sensor. Default False keeps the legacy privileged obs byte-identical.
        self.proprioceptive = bool(self.cfg.get('proprioceptive_obs', False))
        self.include_foot_contact = bool(self.cfg.get('obs_foot_contact', False))
        if self.proprioceptive:
            # COM (subtree_com) is not measurable on hardware -> never include it.
            self.include_com = False
        # Nominal (home-keyframe) joint pose. Proprioceptive joint obs is reported
        # RELATIVE to this, matching the real robot's encoder-minus-home convention
        # (the v2 home keyframe is a bent standing pose, not all-zeros).
        m_unwrapped = self.env.unwrapped.model
        self.n_joints = int(m_unwrapped.nu)
        # Address the ACTUATED joints through their actuators rather than assuming they are
        # the first nu joints after the free joint. They always were, until the measured
        # waist compliance had to be modelled: a passive spring joint inserted mid-tree
        # shifts every qpos index after it, and qpos[7:7+nu] would then silently return a
        # different set of joints -- the policy reading one joint while commanding another,
        # with nothing to notice it. On a rigid model this resolves to exactly the old
        # slice, which is asserted below. (Not on the stock Humanoid-v5, whose
        # first two actuators are swapped relative to its joints: the lookup handles that.)
        self._jnt_of_act = m_unwrapped.actuator_trnid[:, 0]
        self.act_qposadr = m_unwrapped.jnt_qposadr[self._jnt_of_act]
        self.act_dofadr = m_unwrapped.jnt_dofadr[self._jnt_of_act]
        n_passive = int(m_unwrapped.njnt - 1 - self.n_joints)
        if n_passive == 0 and self.model_spec is not None:
            assert np.array_equal(self.act_qposadr, np.arange(7, 7 + self.n_joints)), \
                "actuated joints are not the contiguous block they used to be"
            assert np.array_equal(self.act_dofadr, np.arange(6, 6 + self.n_joints))
        elif n_passive:
            print(f"  Model has {n_passive} passive joint(s); indexing actuated joints "
                  f"via actuator transmission (qpos {list(self.act_qposadr)})")

        if m_unwrapped.nkey > 0:
            self.default_joint_pos = np.asarray(
                m_unwrapped.key_qpos[0][self.act_qposadr], dtype=np.float32
            )
        else:
            self.default_joint_pos = np.zeros(self.n_joints, dtype=np.float32)

        # FEEDBACK PRIOR: a fixed law added to every action, K @ (pg, gyro) of the newest frame
        # the policy saw. See feedback_prior.py for why. None = off, byte-identical.
        self.prior_gain = None
        self._prior_signals = np.zeros(len(feedback_prior.SIGNALS), dtype=np.float32)
        if self.cfg.get('feedback_prior') is not None:
            if not self.proprioceptive:
                raise ValueError("feedback_prior needs proprioceptive_obs: it reads the IMU frame")
            names = feedback_prior.joint_names(self.cfg.get("joint_map", "config/joint_servo_map.yaml"))
            if len(names) != self.n_joints:
                raise ValueError(f"joint map lists {len(names)} joints, the model has {self.n_joints}")
            self.prior_gain = feedback_prior.gain_matrix(self.cfg['feedback_prior'], names)
            print(f"  Feedback prior: {feedback_prior.describe(self.prior_gain, names)}")
        self.prior_deadband = feedback_prior.deadband_vector(self.cfg.get('feedback_prior_deadband'))

        # Humanoid-v5 reports a smaller observation_space than it actually
        # returns (the +15 below is the historical correction for the default
        # capsule model). Custom MJCFs don't have this discrepancy — measure
        # the actual stepped obs dim instead of trusting the magic number.
        base_obs_from_space = int(env.observation_space.shape[0])
        if self.proprioceptive:
            # proj_grav(3) + base_ang_vel(3) + joint_pos(nj) + joint_vel(nj) + last_action(nj)
            base_obs_dim = 6 + 3 * self.n_joints
            if self.include_foot_contact:
                base_obs_dim += 2  # per-foot contact booleans (FSR)
        elif self._is_custom:
            base_obs_dim = self.model_spec.actual_obs_dim
        else:
            base_obs_dim = base_obs_from_space + 15  # Actual observations are 365 dims

        # Calculate dimension after all processing steps
        extra_dim = 6 if self.include_com else 0  # COM pos (3) + COM vel (3)
        feature_dim = base_obs_dim + extra_dim
        
        if self.enable_history:
            # History stacking multiplies dimension
            total_dim = feature_dim * self.history_len
        else:
            total_dim = feature_dim
        
        # FREEZE observation dimension now (before VecNormalize initialization)
        self.frozen_obs_dim = total_dim
        
        # Declare observation space with frozen dimension
        self.observation_space = Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(self.frozen_obs_dim,), 
            dtype=np.float32
        )
        # PRIVILEGED CRITIC: the true sim state (_privileged_state) appended AFTER the actor's
        # observation, for a value function that may know what no robot sensor does. The actor
        # reads only the first actor_obs_dim entries (src/training/asymmetric_policy.py), so
        # what is exported and deployed is unchanged. Off = byte-identical observation.
        self.actor_obs_dim = self.frozen_obs_dim
        self.privileged_critic = bool(self.cfg.get('privileged_critic', False))
        self.privileged_dim = 0
        if self.privileged_critic:
            na = int(self.env.action_space.shape[0])
            self.privileged_dim = 3 + 6 + 3 + 3 * na + 2 + 3
            self.observation_space = Box(low=-np.inf, high=np.inf, dtype=np.float32,
                                         shape=(self.frozen_obs_dim + self.privileged_dim,))
        
        print("Observation space configuration:")
        if self.proprioceptive:
            print(f"  PROPRIOCEPTIVE (deployable) obs: "
                  f"proj_grav(3)+ang_vel(3)+jpos({self.n_joints})+jvel({self.n_joints})"
                  f"+last_action({self.n_joints})"
                  f"{'+foot_contact(2)' if self.include_foot_contact else ''} = {base_obs_dim}")
        print(f"  Base from env.observation_space: {base_obs_from_space}")
        print(f"  + Position inclusion adjustment: +15 -> {base_obs_dim}")
        print(f"  + COM features: {extra_dim} -> {feature_dim}")
        print(f"  x History stack: {self.history_len if self.enable_history else 1}")
        print(f"  = FROZEN dimension: {self.frozen_obs_dim}")
        print(f"  Feature normalization: {self.feature_norm}")
        print(f"  Action smoothing tau: {self.action_smoothing_tau}")
        if np.any(self.residual_clamp > 0.0):
            rc = self.residual_clamp
            desc = (f"{float(rc):.2f}" if rc.ndim == 0
                    else f"per-joint {float(rc.min()):.2f}..{float(rc.max()):.2f}")
            print(f"  RESIDUAL mode: baseline +/- {desc} rad "
                  f"(baseline max|.|={np.abs(self.residual_baseline).max():.3f})")
        print(f"  Random height init: {self.random_height_init} (prob={self.random_height_prob})")
        print(f"  Max height maintenance penalty: {self.max_height_maintenance_penalty}")
        print(f"  Recovery bonus scale: {self.recovery_bonus_scale}")
        print(f"  Termination penalty (constant): {self.termination_penalty_constant}")
    
    def _get_height(self) -> float:
        """Height signal in the legacy 1.40m regime.

        Default humanoid: returns qpos[2] directly (the freejoint z).
        Custom model: returns subtree-COM z scaled by 1.40/standing_com_z, so a
        standing robot reads ~1.40 regardless of its real size and the reward
        function's hardcoded thresholds (0.75, 1.0, 1.2, 1.40, 1.6, 2.0) keep
        their meaning. The COM is also robust to fusion2urdf's scattered body
        frame origins, where qpos[2] would be an arbitrary number.
        """
        if self._is_custom:
            return float(self.env.unwrapped.data.subtree_com[0][2]) / self.height_scale
        return float(self.env.unwrapped.data.qpos[2])

    def reset(self, seed: Optional[int] = None):
        observation, info = self.env.reset(seed=seed)

        default_height = self._get_height()

        self.current_step = 0
        self.prev_height = default_height
        self.target_height = self.base_target_height
        self.prev_action[:] = 0.0
        self._last_action_rate[:] = 0.0
        self.obs_history = []  # Clear history
        
        # Clear reward history
        for key in self.reward_history:
            self.reward_history[key] = []
        
        if self.domain_rand:
            m = self.env.unwrapped.model
            # Capture nominal params once, then randomize RELATIVE to nominal every
            # reset. The old code multiplied the live arrays in place, so the
            # randomization compounded across episodes and mass/friction drifted
            # away over a long run.
            if self._nominal_body_mass is None:
                self._nominal_body_mass = m.body_mass.copy()
                self._nominal_geom_friction = m.geom_friction.copy()
                self._nominal_body_inertia = m.body_inertia.copy()
            mass_scale = np.random.uniform(
                self.rand_mass_range[0], self.rand_mass_range[1], size=m.body_mass.shape)
            m.body_mass[:] = self._nominal_body_mass * mass_scale
            # Inertia has to scale WITH mass. For a rigid body of fixed shape, I is linear
            # in m, so scaling mass alone produced a body up to 20% heavier that was no
            # harder to rotate -- a plant that cannot exist, rather than a plausible
            # variation of the real robot. On a balance task, where every correction is
            # rotational, that is the worst axis to be wrong on.
            m.body_inertia[:] = self._nominal_body_inertia * mass_scale[:, None]
            m.geom_friction[:, 0] = self._nominal_geom_friction[:, 0] * np.random.uniform(
                self.rand_friction_range[0], self.rand_friction_range[1],
                size=m.geom_friction.shape[0]
            )

        if np.any(self.residual_clamp > 0.0) and self.residual_baseline_rand > 0.0:
            self._res_base_ep = (self.residual_baseline + np.random.uniform(
                -self.residual_baseline_rand, self.residual_baseline_rand,
                size=self.residual_baseline.shape)).astype(np.float32)

        # Per-episode constant sensor biases (the offset a real IMU/encoder set holds for a
        # whole power-cycle). Sampled once here, added in _proprioceptive_features.
        if self.obs_noise:
            self._bias_jpos = np.random.normal(0.0, self.bias_jpos_std, size=self.n_joints).astype(np.float32)
            self._bias_angvel = np.random.normal(0.0, self.bias_angvel_std, size=3).astype(np.float32)

        if self.flex_rand_range or self.flex_damping_rand_range:
            m = self.env.unwrapped.model
            if self._flex_dofs is None:
                js = [j for j in range(m.njnt) if m.joint(j).name.startswith("ankle_flex")]
                self._flex_dofs = (np.array(js, dtype=int), m.jnt_stiffness[js].copy(),
                                   m.dof_damping[m.jnt_dofadr[js]].copy())
            js, k0, c0 = self._flex_dofs
            if len(js):
                ks = np.random.uniform(*self.flex_rand_range) if self.flex_rand_range else 1.0
                cs = np.random.uniform(*self.flex_damping_rand_range) if self.flex_damping_rand_range else 1.0
                m.jnt_stiffness[js] = k0 * ks          # one draw per episode: both legs alike
                m.dof_damping[m.jnt_dofadr[js]] = c0 * cs
                self._flex_scale = (float(ks), float(cs))

        if self.waist_flex_rand_range:
            m = self.env.unwrapped.model
            if self._waist_flex_nominal is None:
                j = m.joint("waist_flex_roll_j").id             # KeyError: this model has no waist flex
                self._waist_flex_nominal = (j, float(m.jnt_stiffness[j]), float(m.dof_damping[m.jnt_dofadr[j]]))
            j, k0, c0 = self._waist_flex_nominal
            lo, hi = self.waist_flex_rand_range
            self._waist_flex_scale = float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
            m.jnt_stiffness[j] = k0 * self._waist_flex_scale
            m.dof_damping[m.jnt_dofadr[j]] = c0 * np.sqrt(self._waist_flex_scale)

        if self.servo_zero_rand > 0.0:
            n = int(self.env.action_space.shape[0])
            self._servo_zero = (self.servo_zero_rand * np.clip(np.random.standard_normal(n), -2.5, 2.5)).astype(np.float32)

        # Actuator-gain randomization: scale each position servo's kp/kv per episode, relative
        # to nominal (captured once). gainprm[:,0]=kp, biasprm[:,1]=-kp, biasprm[:,2]=-kv.
        if self.actuator_rand:
            m = self.env.unwrapped.model
            if self._nominal_gainprm is None:
                self._nominal_gainprm = m.actuator_gainprm.copy()
                self._nominal_biasprm = m.actuator_biasprm.copy()
            scale = np.random.uniform(
                self.actuator_rand_range[0], self.actuator_rand_range[1],
                size=m.actuator_gainprm.shape[0]
            )
            m.actuator_gainprm[:, 0] = self._nominal_gainprm[:, 0] * scale
            self._kp_scale = scale.astype(np.float32)
            m.actuator_biasprm[:, 1] = self._nominal_biasprm[:, 1] * scale
            m.actuator_biasprm[:, 2] = self._nominal_biasprm[:, 2] * scale

        # Actuator lag: sample a per-episode dead time + first-order time constant, build the
        # delay line and reset the filter state. Dead time -> integer control-step delay; tau ->
        # discrete first-order coefficient alpha = 1 - exp(-dt/tau).
        if self.actuator_lag:
            dt = self._control_dt
            n = int(self.env.action_space.shape[0])
            if self._prof_delay_ms is not None:
                # Each joint jitters around its OWN measured profile. Randomising across the
                # global 17-joint spread instead would tell the policy that any joint might
                # be any servo, which is exactly the information the measurement removed.
                j = self.actuator_profile_jitter
                delay_ms = self._prof_delay_ms * np.random.uniform(1 - j, 1 + j, n)
                tau_ms = self._prof_tau_ms * np.random.uniform(1 - j, 1 + j, n)
            else:
                delay_ms = np.full(n, np.random.uniform(*self.actuator_delay_ms[:2]))
                tau_ms = np.full(n, np.random.uniform(*self.actuator_tau_ms[:2]))
            delay_ms = delay_ms * self.actuator_lag_scale
            tau_ms = tau_ms * self.actuator_lag_scale
            self._lag_delay_ms, self._lag_tau_ms = delay_ms.astype(np.float32), tau_ms.astype(np.float32)
            self._lag_delay_steps = np.maximum(0, np.round(delay_ms / 1000.0 / dt)).astype(int)
            self._lag_alpha = (1.0 - np.exp(-dt / np.maximum(tau_ms / 1000.0, 1e-4))).astype(np.float32)
            depth = int(self._lag_delay_steps.max()) + 1
            zero = np.zeros(self.env.action_space.shape, dtype=np.float32)
            self._lag_buffer = deque([zero.copy() for _ in range(depth)], maxlen=depth)
            self._servo_state = zero.copy()

        if self.imu_tilt_rand_deg > 0:
            axis = np.random.normal(size=3)
            axis /= np.linalg.norm(axis)
            ang = np.deg2rad(np.random.uniform(-self.imu_tilt_rand_deg, self.imu_tilt_rand_deg))
            k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            self._imu_tilt = (np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k).astype(np.float32)
        if self.obs_delay_ms:
            lo, hi = self.obs_delay_ms
            self._obs_delay_steps = float(np.random.uniform(lo, hi)) / 1000.0 / self._control_dt
        self._sensor_frames.clear()
        if self._tilt_estimate is not None:
            self._tilt_estimate.g = None

        # Observation filter: sample this episode's EMA strengths + reset the filter states, so
        # each episode trains a different obs latency within the bracket (matches deploy ObsBuilder).
        if self.obs_filter:
            self._obs_pg_alpha = float(np.random.uniform(*self.obs_projgrav_alpha))
            self._obs_jvel_alpha_ep = float(np.random.uniform(*self.obs_jvel_alpha))
            self._obs_pg_ema = None
            self._obs_jvel_ema = None
            self._obs_prev_jpos_q = None

        # Push-recovery: schedule the first in-episode shove and (floor-safely, unlike
        # random_height_init) start the episode already moving / slightly tilted so the policy
        # trains across a WIDE state distribution, not just the perfect setpoint. Velocity/tilt
        # only -- height is left untouched so the custom robot isn't pushed through the floor.
        if self.push_enabled:
            lo, hi = self.push_interval_steps
            self._push_countdown = int(np.random.randint(int(lo), int(hi) + 1))
            qvel = self.env.unwrapped.data.qvel
            qvel[0:3] += np.random.uniform(-self.push_lin_vel, self.push_lin_vel, size=3)
            qvel[3:6] += np.random.uniform(-self.push_ang_vel, self.push_ang_vel, size=3)
            quat = self.env.unwrapped.data.qpos[3:7]   # [w,x,y,z]; nudge x/y tilt, renormalize
            quat[1] += np.random.uniform(-0.05, 0.05)
            quat[2] += np.random.uniform(-0.05, 0.05)
            qn = np.linalg.norm(quat)
            if qn > 1e-6:
                quat /= qn
            observation = self.env.unwrapped._get_obs()

        # Random height initialization for recovery training. Skip for custom
        # models: the legacy [0.6, 1.6] clip assumes a 1.40 m-target capsule
        # humanoid and would push a smaller robot through the floor or ceiling.
        if (not self._is_custom) and self.random_height_init and np.random.random() < self.random_height_prob:
            perturb = np.random.uniform(self.random_height_range[0], self.random_height_range[1])
            new_height = default_height + perturb
            # Clamp to reasonable range
            new_height = np.clip(new_height, 0.6, 1.6)
            self.env.unwrapped.data.qpos[2] = new_height
            self.prev_height = new_height

            # Also add small velocity perturbation
            vel_perturb = np.random.uniform(-0.1, 0.1, size=self.env.unwrapped.data.qvel.shape)
            self.env.unwrapped.data.qvel[:] += vel_perturb

            # Re-get observation after perturbation
            observation = self.env.unwrapped._get_obs()
        
        # Process observation with guaranteed dimension
        if self.enable_history or self.include_com or self.feature_norm or self.proprioceptive:
            observation = self._process_observation(observation)

        return observation, info
    
    def step(self, action):
        # Push-recovery: every so many steps, inject a random root velocity impulse mid-episode
        # so the policy must actively DAMP an ang_vel/lin_vel excursion from a stable stand --
        # the skill it needs on hardware. The kick lands in the live sim state and the next
        # env.step integrates it, so the policy feels it through proj_grav/ang_vel like a shove.
        if self.push_enabled:
            self._push_countdown -= 1
            if self._push_countdown <= 0:
                qvel = self.env.unwrapped.data.qvel
                qvel[0:3] += np.random.uniform(-self.push_lin_vel, self.push_lin_vel, size=3)
                qvel[3:6] += np.random.uniform(-self.push_ang_vel, self.push_ang_vel, size=3)
                lo, hi = self.push_interval_steps
                self._push_countdown = int(np.random.randint(int(lo), int(hi) + 1))

        # The prior is added FIRST, so everything after -- clipping, smoothing, every penalty --
        # treats policy + prior exactly as it would a policy that had output the sum.
        if self.prior_gain is not None:
            action = np.asarray(action, dtype=np.float32) + self.prior_gain @ feedback_prior.apply_deadband(
                self._prior_signals, self.prior_deadband)

        # Action preprocessing. Capture the previously-applied (smoothed) action
        # before _process_action overwrites prev_action, so the reward can charge
        # the per-step action rate.
        prev_applied = self.prev_action.copy()
        raw_in = np.asarray(action, dtype=np.float32).ravel()
        self._last_raw_action_rate = raw_in - self._prev_raw_action
        self._prev_raw_action = raw_in.copy()
        # How far outside the clamp box each joint asked to go, this step. Measured against the
        # EPISODE baseline (_res_base_ep), not the nominal one, so residual_baseline_rand shifts
        # the box and the penalty together rather than charging the policy for the randomisation.
        #
        # The box is the residual box INTERSECTED with the joint's ctrlrange -- the region the
        # command can actually reach. On 9/24 four joints had outputs beyond their joint range
        # (R_hip_roll +0.70 against a +0.349 stop, the elbows past straight, L_shoulder_roll
        # +0.62 against a mis-set 0.0 ceiling). Measuring against the residual box alone
        # left [box edge .. joint stop] and everything past the stop penalty-free.
        if self.residual_sat_weight > 0.0 and np.any(self.residual_clamp > 0.0):
            c_lo, c_hi = self.env.action_space.low, self.env.action_space.high
            lo = np.maximum(self._res_base_ep - self.residual_clamp, c_lo)
            hi = np.minimum(self._res_base_ep + self.residual_clamp, c_hi)
            # A baseline so far past a stop that the two do not overlap would make lo > hi;
            # collapse to the reachable point rather than charge an impossible target.
            pin = np.clip(self._res_base_ep, c_lo, c_hi)
            lo, hi = np.where(lo > hi, pin, lo), np.where(lo > hi, pin, hi)
            self._last_saturation = np.maximum(lo - raw_in, 0.0) + np.maximum(raw_in - hi, 0.0)
        proc_action = self._process_action(np.asarray(action, dtype=np.float32))
        self._last_action_rate = proc_action - prev_applied

        # The COMMANDED (smoothed) action is what the obs reports as last_action and what the
        # reward charges for control/rate. The ACTUATOR, however, receives the lagged signal so
        # the resulting joint motion (and thus the jpos obs) trails the command like a real servo.
        actuator_action = self._apply_actuator_lag(proc_action) if self.actuator_lag else proc_action
        if self.servo_zero_rand > 0.0:
            actuator_action = np.clip(actuator_action + self._servo_zero, self.env.action_space.low,
                                      self.env.action_space.high).astype(np.float32)
        observation, base_reward, terminated, truncated, info = self.env.step(actuator_action)
        self.current_step += 1
        
        # Modify reward for standing
        reward, terminated = self._compute_task_reward(observation, base_reward, info, proc_action)
        
        # Override termination for standing to allow indefinite episodes
        truncated = self.current_step >= self.max_episode_steps
        
        # Add task info
        info.update(self._get_task_info())
        for name, value in self._last_reward_terms.items():
            info[f'reward/{name}'] = float(value)
        if terminated:
            info['termination_cause'] = self._termination_cause or 'unknown'

        # Process observation with dimension verification
        if self.enable_history or self.include_com or self.feature_norm or self.proprioceptive:
            observation = self._process_observation(observation)

        return observation, reward, terminated, truncated, info
        
    def _compute_task_reward(self, obs, base_reward, info, action):
        # ========== STATE EXTRACTION ==========
        # _get_height() returns qpos[2] for the default humanoid (legacy
        # behavior) and a scaled subtree-COM z for custom models, so all of
        # the literal thresholds below stay calibrated.
        height = self._get_height()
        root_x, root_y = self.env.unwrapped.data.qpos[0:2]
        quat = self.env.unwrapped.data.qpos[3:7]  # [w, x, y, z] quaternion
        
        linear_vel = self.env.unwrapped.data.qvel[0:3]
        angular_vel = self.env.unwrapped.data.qvel[3:6]
        # Actuated joints only: a passive spring DOF (compliant waist) is not something the
        # policy commands, so charging its motion to the smoothness reward would penalise
        # the policy for the bracket flexing.
        joint_vel = self.env.unwrapped.data.qvel[self.act_dofadr]
        
        # Target height
        target_height = self.base_target_height
        height_error = abs(height - target_height)
        
        # ========== CORE REWARD: ASYMMETRIC HEIGHT REWARD ==========
        if height < 1.0:
            height_reward = -50.0 + 40.0 * np.clip(height / 1.0, 0.0, 1.0)  
        elif height < 1.2:
            height_reward = -10.0 + 15.0 * (height - 1.0) / 0.2  
        elif height < 1.35:
            height_reward = 5.0 + 20.0 * (height - 1.2) / 0.15 
        elif height < 1.45:  # Peak reward zone around 1.40m
            height_reward = 25.0 + 25.0 * (1.0 - abs(height - 1.40) / 0.05)  
        elif height < 1.6:
            height_reward = 40.0 - 15.0 * (height - 1.45) / 0.15  
        else:
            height_reward = 25.0 - 20.0 * np.clip((height - 1.6) / 0.2, 0.0, 1.0)  
        
        # ========== UPRIGHT ORIENTATION REWARD  ==========
        # Yaw-invariant tilt from projected gravity: gz = -1 upright, 0 horizontal.
        # upright_cos = +1 upright, 0 horizontal, -1 inverted. (quat_w was WRONG
        # here: a pure yaw spin shrinks quat_w and falsely reads as tipping.)
        proj_grav = self._projected_gravity(quat)
        upright_cos = -float(proj_grav[2])
        upright_error = 1.0 - upright_cos
        if height >= 1.2:
            upright_reward = 12.0 * np.exp(-8.0 * upright_error**2)  
        elif height >= 1.0:
            upright_reward = 7.0 * np.exp(-8.0 * upright_error**2)  
        else:
            upright_reward = 0.0
        
        # ========== STABILITY REWARD (RESCALED) ==========
        angular_momentum = np.sum(np.square(angular_vel))
        if height >= 1.3:
            stability_reward = 7.0 * np.exp(-2.0 * angular_momentum)
        elif height >= 1.2:
            stability_reward = 5.0 * np.exp(-2.0 * angular_momentum) 
        elif height >= 1.0:
            stability_reward = 2.5 * np.exp(-2.0 * angular_momentum)
        else:
            stability_reward = 0.0
        
        # ========== SMOOTHNESS REWARD ==========
        joint_velocity_magnitude = np.sum(np.square(joint_vel))
        smoothness_reward = 2.5 * np.exp(-0.1 * joint_velocity_magnitude) 
        
        # ========== CONTROL COST ========== 
        control_cost = -0.005 * np.sum(np.square(action))

        # ==========  ACTION-RATE PENALTY (anti-jitter / sim2real smoothness) ==========
        # Charge the squared per-step change in the applied target. Capped so a
        # single transient can't spike PPO's value targets.
        if self.action_rate_weight > 0.0:
            action_rate_penalty = -min(
                self.action_rate_weight * float(np.sum(np.square(self._last_action_rate))),
                self.action_rate_cap,
            )
        else:
            action_rate_penalty = 0.0

        # RAW action-rate penalty: charge the change in the network's pre-smoothing output, the
        # term that actually lowers the policy's noise-amplifying gain (the EMA hides this from the
        # smoothed action_rate_penalty above).
        if self.raw_action_rate_weight > 0.0:
            raw_action_rate_penalty = -min(
                self.raw_action_rate_weight * float(np.sum(np.square(self._last_raw_action_rate))),
                self.raw_action_rate_cap,
            )
        else:
            raw_action_rate_penalty = 0.0

        # ==========  CLAMP-SATURATION PENALTY (keeps the gradient alive) ==========
        # The only term that has any gradient beyond the box edge; see __init__ for why that
        # matters. Capped like the rate penalties so one transient cannot spike value targets.
        if self.residual_sat_weight > 0.0:
            saturation_penalty = -min(
                self.residual_sat_weight * float(np.sum(np.square(self._last_saturation))),
                self.residual_sat_cap,
            )
        else:
            saturation_penalty = 0.0

        # ==========  YAW-RATE DAMPING (anti-spin) ==========
        # angular_vel = qvel[3:6] (base frame); [2] is yaw rate. Penalize its
        # square, capped, so a transient can't spike PPO value targets.
        if self.yaw_rate_weight > 0.0:
            yaw_rate_penalty = -min(
                self.yaw_rate_weight * float(angular_vel[2]) ** 2,
                10.0,
            )
        else:
            yaw_rate_penalty = 0.0

        # ==========  CAPPED HEIGHT MAINTENANCE PENALTY ==========
        height_velocity = height - self.prev_height if hasattr(self, 'prev_height') else 0.0
        if height_velocity < -0.003:  # Losing height
            # CAP the penalty to prevent catastrophic negative rewards
            capped_velocity = np.clip(abs(height_velocity), 0.0, 0.1)
            height_maintenance = -150.0 * capped_velocity  # Max penalty: -15
        elif abs(height_velocity) < 0.003:  
            height_maintenance = 5.0  
        else:  # Gaining height (not penalized)
            height_maintenance = 0.0
        
        # ==========  RECOVERY BONUS ==========
        # Explicitly reward recovering from low heights
        recovery_bonus = 0.0
        if height < 1.0 and height_velocity > 0.01:  # Rising from low height
            # Scale bonus by how low we are (lower = more bonus for rising)
            recovery_scale = (1.0 - height) / 0.4  # 0 at h=1.0, 1.0 at h=0.6
            recovery_bonus = self.recovery_bonus_scale * height_velocity * recovery_scale
        
        # ========== VELOCITY PENALTY  ==========
        speed = np.linalg.norm(linear_vel[:2])  # XY velocity only
        velocity_penalty = -1.0 * np.clip(speed - 0.5, 0.0, 2.0)  
        
        # ========== DURATION BONUS (for indefinite standing) ==========
        # Reward agent for maintaining good standing over long periods
        sustained_bonus = 0.0
        if self.current_step > 0 and self.current_step % 100 == 0:
            if height_error < 0.08 and upright_error < 0.08 and height >= 1.32:
                # Base bonus for 100 steps of good standing
                sustained_bonus = 100.0
                
                # ADDITIONAL: Progressive bonus for longer durations
                if self.current_step >= 500:
                    sustained_bonus += 50.0  # Extra reward past 500 steps
                if self.current_step >= 1000:
                    sustained_bonus += 50.0  # Extra reward past 1000 steps
                if self.current_step >= 2000:
                    sustained_bonus += 100.0  # Big reward for ultra-long standing
        
        # ========== : CONSTANT TERMINATION PENALTY ==========
        # No longer scales with time - removes learned helplessness
        termination_penalty = 0.0
        
        # ========== TERMINATION CONDITIONS ==========
        # Tip-over test uses yaw-invariant tilt (upright_cos < 0.5 ~= >60 deg
        # tilt), NOT quat_w (which fired at ~106 deg of harmless yaw).
        terminate = (
            height < 0.75 or
            height > 2.0 or
            upright_cos < 0.5
        )

        #  Apply CONSTANT termination penalty (not time-dependent)
        if terminate:
            if height < 0.75:  # Fell too low
                termination_penalty = -self.termination_penalty_constant
            elif upright_cos < 0.5:  # Tipped over
                termination_penalty = -self.termination_penalty_constant
            else:  # Other terminations (height too high)
                termination_penalty = -self.termination_penalty_constant * 0.5
        
        # ========== BALANCED TWO-FOOT STANCE (anti one-leg lean) ==========
        # Reward both feet bearing even load AND the COM centered horizontally over the feet, so
        # the nominal standing pose is a symmetric two-foot stand rather than a sim-only one-leg
        # lean. Gated to upright standing; reward-only (sim contact force + COM, not in obs).
        stance_reward = 0.0
        if self.stance_balance_weight > 0.0 and self._is_custom and height >= 1.2:
            data = self.env.unwrapped.data
            fids = list(self.model_spec.foot_body_ids)[:2]
            if len(fids) == 2:
                fL = float(np.linalg.norm(data.cfrc_ext[fids[0]][3:6]))
                fR = float(np.linalg.norm(data.cfrc_ext[fids[1]][3:6]))
                tot = fL + fR
                both_down = 1.0 if (fL > 1.0 and fR > 1.0) else 0.0
                imbalance = abs(fL - fR) / tot if tot > 1.0 else 1.0      # 0=even, 1=one foot
                com_xy = np.asarray(data.subtree_com[0][:2], dtype=np.float64)
                mid_xy = 0.5 * (np.asarray(data.xpos[fids[0]][:2], dtype=np.float64) +
                                np.asarray(data.xpos[fids[1]][:2], dtype=np.float64))
                off = float(np.linalg.norm(com_xy - mid_xy))             # COM offset from feet center
                stance_reward = (self.stance_balance_weight * both_down *
                                 float(np.exp(-4.0 * imbalance)) * float(np.exp(-20.0 * off ** 2)))

        # ========== TOTAL REWARD ==========
        total_reward = (
            height_reward +
            upright_reward +
            stability_reward +
            smoothness_reward +
            control_cost +
            height_maintenance +
            recovery_bonus +
            velocity_penalty +
            sustained_bonus +
            action_rate_penalty +
            raw_action_rate_penalty +
            saturation_penalty +
            yaw_rate_penalty +
            stance_reward +
            termination_penalty
        )
        
        # Update previous height for next step
        self.prev_height = height
        
        # ========== TRACK REWARD COMPONENTS ==========
        self.reward_history['height'].append(height_reward)
        self.reward_history['upright'].append(upright_reward)
        self.reward_history['velocity'].append(stability_reward)
        self.reward_history['control'].append(control_cost)
        
        # Every term, by name, so training logs can show which one is driving the policy. A
        # single total of ~200k per episode says nothing about whether the robot is balancing or
        # farming the sustained bonus.
        self._last_reward_terms = {
            'height': height_reward, 'upright': upright_reward, 'stability': stability_reward,
            'smoothness': smoothness_reward, 'control': control_cost,
            'action_rate': action_rate_penalty, 'raw_action_rate': raw_action_rate_penalty,
            'saturation': saturation_penalty, 'yaw_rate': yaw_rate_penalty,
            'height_maintenance': height_maintenance, 'recovery': recovery_bonus,
            'velocity': velocity_penalty, 'sustained_bonus': sustained_bonus,
            'stance': stance_reward, 'termination': termination_penalty,
        }
        if terminate:
            self._termination_cause = ('height_low' if height < 0.75 else
                                       'tilt' if upright_cos < 0.5 else 'height_high')

        # ========== DEBUG LOGGING  ==========
        if self.debug_print_every and self.current_step % self.debug_print_every == 0:
            print(f"Step {self.current_step:4d}: "
                f"h={height:.3f} (err={height_error:.3f}), "
                f"tilt_cos={upright_cos:.3f}, yaw_rate={float(angular_vel[2]):+.2f}, "
                f"r={total_reward:6.1f} "
                f"[h={height_reward:6.1f}, u={upright_reward:4.1f}, "
                f"stab={stability_reward:4.1f}, recov={recovery_bonus:4.1f}, "
                f"rate={action_rate_penalty:5.1f}, yaw={yaw_rate_penalty:5.1f}, "
                f"stance={stance_reward:4.1f}, bonus={sustained_bonus:.0f}]")
        
        return total_reward, terminate

    # ======== Action and Observation Processing ========

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """Process actions with optional smoothing, symmetry, and PD control."""
        # Joint range FIRST, then the residual box -- the order deploy_standing.py uses
        # (lines ~314-318: clip to range -> residual clamp -> EMA -> clip to range). With a
        # ctrlrange-sized action space SB3 already did this clip upstream, so it is a no-op
        # and old configs are byte-identical. With wide_action_space it is load-bearing:
        # without it an elbow asked for -0.69 would be clamped to -0.2 by the residual box
        # and carried into last_action, while the robot clamps it to 0 at the stop -- the
        # two would feed the policy different observations for the same command.
        low, high = self._cmd_lo, self._cmd_hi
        action = np.clip(action, low, high)
        if np.any(self.residual_clamp > 0.0):
            action = np.clip(action, self._res_base_ep - self.residual_clamp,
                             self._res_base_ep + self.residual_clamp)

        if self.enable_action_symmetry:
            half = action.shape[-1] // 2
            if half > 0:
                left = action[:half]
                right = action[-half:]
                mean_lr = 0.5 * (left + right)
                action[:half] = mean_lr
                action[-half:] = mean_lr

        if self.enable_pd_assist and (self.pd_kp > 0.0 or self.pd_kd > 0.0):
            try:
                qpos = self.env.unwrapped.data.qpos[self.act_qposadr]
                qvel = self.env.unwrapped.data.qvel[self.act_dofadr]
                pd = (-self.pd_kp * qpos) + (-self.pd_kd * qvel)
                action = np.clip(action + pd, -1.0, 1.0)
            except (AttributeError, IndexError):
                pass

        if self.enable_action_smoothing:
            tau = np.clip(self.action_smoothing_tau, 0.0, 1.0)
            action = (1.0 - tau) * self.prev_action + tau * action

        action = np.clip(action, self._cmd_lo, self._cmd_hi)
        self.prev_action = action.copy()
        return action

    def _load_actuator_profiles(self, spec):
        """Per-joint (delay_ms, tau_ms) from a measured profile file, in ACTION order.

        The profile is keyed by joint name; the action vector is ordered by actuator index.
        Getting that correspondence wrong would silently give every joint a neighbour's
        dynamics, so the order is taken from joint_servo_map.yaml -- the same file the deploy
        loop uses to decide which servo an action element drives -- rather than from whatever
        order the profile happens to be written in.

        Joints the profile marks `valid: false` fall back to the global range. waist_roll is
        marked that way on purpose: it is mechanically resonant, its first-order fit does not
        describe it, and its 5.9 ms "dead time" is an artefact of the overshoot.
        """
        import yaml
        path = spec if isinstance(spec, str) else spec.get("path")
        prof = yaml.safe_load(open(path))["joints"]
        map_path = self.cfg.get("joint_map", "config/joint_servo_map.yaml")
        order = [j["dof"] for j in yaml.safe_load(open(map_path))["joints"]]
        n = int(self.env.action_space.shape[0])
        if len(order) != n:
            raise ValueError(f"{map_path} lists {len(order)} joints but the action space is {n}")
        d_mid = float(np.mean(self.actuator_delay_ms[:2]))
        t_mid = float(np.mean(self.actuator_tau_ms[:2]))
        delay = np.full(n, d_mid)
        tau = np.full(n, t_mid)
        used = skipped = 0
        for i, dof in enumerate(order):
            e = prof.get(dof)
            if not e or not e.get("valid", True):
                skipped += 1
                continue
            delay[i] = float(e["delay_ms"])
            tau[i] = float(e["tau_ms"])
            used += 1
        print(f"  Actuator profiles from {path}: {used}/{n} joints measured"
              + (f", {skipped} fell back to the global range" if skipped else ""))
        print(f"    delay {delay.min():.0f}-{delay.max():.0f} ms, tau {tau.min():.0f}-{tau.max():.0f} ms"
              f", jitter +-{100*self.actuator_profile_jitter:.0f}% per episode")
        return delay, tau

    def _apply_actuator_lag(self, cmd: np.ndarray) -> np.ndarray:
        """Model the real servo: dead-time delay then first-order lag toward the command.

        cmd is the commanded (smoothed) target. Returns the value actually sent to the MuJoCo
        actuator this step. The delay line gives transport dead time; the EMA gives the ~120 ms
        mechanical time constant (and, implicitly, the ~2 rad/s slew ceiling). Clipped to the
        action range so the lagged signal is always a valid actuator command."""
        self._lag_buffer.append(cmd.copy())
        # Per-joint dead time: joint i reads the command from its OWN delay_steps[i] ago, so a
        # 46 ms elbow and a 67 ms hip yaw are different servos in the same robot rather than
        # one shared delay line.
        idx = len(self._lag_buffer) - 1 - self._lag_delay_steps
        np.clip(idx, 0, len(self._lag_buffer) - 1, out=idx)
        buf = np.asarray(self._lag_buffer)
        delayed = buf[idx, np.arange(buf.shape[1])]
        self._servo_state = self._servo_state + self._lag_alpha * (delayed - self._servo_state)
        low, high = self.env.action_space.low, self.env.action_space.high
        return np.clip(self._servo_state, low, high).astype(np.float32)

    def _process_observation(self, obs: np.ndarray) -> np.ndarray:
        """Process observation with correct dimension handling."""
        if self.proprioceptive:
            # Rebuild obs from measurable-only signals; ignore the privileged
            # Humanoid-v5 obs entirely.
            feat_vec = self._proprioceptive_features()
            self._prior_signals = feat_vec[:len(feedback_prior.SIGNALS)].copy()
        else:
            features = [obs]

            # Add COM features if enabled
            if self.include_com:
                try:
                    com_pos = self.env.unwrapped.data.subtree_com[0]
                    com_vel = self.env.unwrapped.data.cdof_dot[:3] if hasattr(self.env.unwrapped.data, 'cdof_dot') else self.env.unwrapped.data.qvel[:3]
                    features.append(np.asarray(com_pos, dtype=np.float32))
                    features.append(np.asarray(com_vel, dtype=np.float32))
                except (AttributeError, IndexError) as e:
                    logger.warning("Failed to add COM features: %s", e)

            # Concatenate base + COM features
            feat_vec = np.concatenate([np.atleast_1d(f).ravel() for f in features]).astype(np.float32)

        # Feature normalization
        if self.feature_norm:
            feat_vec = np.tanh(feat_vec * 0.1)

        # History stacking
        if self.enable_history:
            self.obs_history.append(feat_vec)
            
            if len(self.obs_history) > self.history_len:
                self.obs_history = self.obs_history[-self.history_len:]
            
            if len(self.obs_history) < self.history_len:
                pad_count = self.history_len - len(self.obs_history)
                padded = [np.zeros_like(feat_vec) for _ in range(pad_count)] + self.obs_history
            else:
                padded = self.obs_history
            
            feat_vec = np.concatenate(padded, axis=0)

        # Handle dimension mismatch gracefully
        current_dim = feat_vec.shape[0]
        if current_dim != self.frozen_obs_dim:
            if current_dim > self.frozen_obs_dim:
                # Truncate if larger
                feat_vec = feat_vec[:self.frozen_obs_dim]
            else:
                # Pad if smaller
                pad = np.zeros((self.frozen_obs_dim - current_dim,), dtype=np.float32)
                feat_vec = np.concatenate([feat_vec, pad], axis=0)

        if self.privileged_critic:
            feat_vec = np.concatenate([feat_vec, self._privileged_state()])
        return feat_vec

    def _privileged_state(self) -> np.ndarray:
        """The sim truth the critic gets after the actor's observation, each part ~unit scale:
        clean projected gravity (3; no noise, bias, filter or crooked IMU), base velocity (6;
        free-joint qvel, linear world / angular body), the external force being applied this
        step (3; sum of xfrc_applied, N/10 -- the scenario pushes), per-actuator kp scale
        (n; 1 = nominal), per-joint servo dead time (n; ms/50) and time constant (n; ms/100),
        flex stiffness and damping scale (2), and the total gyro error the actor is reading
        through (3; noise bias + scenario offset, rad/s)."""
        d = self.env.unwrapped.data
        na = int(self.env.action_space.shape[0])
        grav = self._projected_gravity(np.asarray(d.qpos[3:7], dtype=np.float64))
        force = np.asarray(d.xfrc_applied[:, 0:3]).sum(axis=0) * 0.1
        kp = self._kp_scale if self._kp_scale is not None else np.ones(na, np.float32)
        delay = (self._lag_delay_ms / 50.0) if self._lag_delay_ms is not None else np.zeros(na, np.float32)
        tau = (self._lag_tau_ms / 100.0) if self._lag_tau_ms is not None else np.zeros(na, np.float32)
        gyro_err = np.zeros(3, np.float32)
        if self.obs_noise and getattr(self, '_bias_angvel', None) is not None:
            gyro_err = gyro_err + self._bias_angvel
        if self._sensor_gyro_bias is not None:
            gyro_err = gyro_err + self._sensor_gyro_bias
        return np.concatenate([grav, np.asarray(d.qvel[0:6]), force, kp, delay, tau,
                               np.asarray(self._flex_scale), gyro_err]).astype(np.float32)

    # ======== Proprioceptive (deployable) observation ========

    @staticmethod
    def _projected_gravity(quat: np.ndarray) -> np.ndarray:
        """Gravity direction expressed in the base body frame.

        World gravity points down ([0,0,-1]); rotating it into the base frame by
        the root orientation gives a 3-vector that is [0,0,-1] when upright and
        tilts as the torso tips. This is the standard sim2real orientation cue and
        is reconstructed on hardware from the IMU's fused orientation.

        quat is MuJoCo order [w, x, y, z].
        Convention check: real IMU accel at rest reads +1g UP, i.e. specific
        force = -projected_gravity. Deployment should feed -accel_normalized here.
        """
        w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        gx = 2.0 * (w * y - x * z)
        gy = -2.0 * (y * z + w * x)
        gz = 2.0 * (x * x + y * y) - 1.0
        return np.array([gx, gy, gz], dtype=np.float32)

    def _foot_contacts(self) -> np.ndarray:
        """Per-foot contact booleans — the signal the FSRs will provide.

        Derived in sim from the foot bodies' external contact force magnitude.
        Defaults off; only used when obs_foot_contact is set.
        """
        data = self.env.unwrapped.data
        ids = self.model_spec.foot_body_ids if self._is_custom else []
        out = []
        for bid in list(ids)[:2]:
            f = float(np.linalg.norm(data.cfrc_ext[bid][3:6]))
            out.append(1.0 if f > 1.0 else 0.0)
        while len(out) < 2:
            out.append(0.0)
        return np.asarray(out, dtype=np.float32)

    def _proprioceptive_features(self) -> np.ndarray:
        """Build the per-frame observation from measurable-only signals.

        Order (must match deployment exactly):
          projected_gravity(3) | base_ang_vel(3) | joint_pos-default(nj) |
          joint_vel(nj) | last_action(nj) | [foot_contact(2)]
        """
        data = self.env.unwrapped.data
        # base orientation -> projected gravity (IMU fused orientation on hardware)
        proj_grav = self._projected_gravity(np.asarray(data.qpos[3:7]))
        if self._tilt_estimate is not None and self.current_step:       # (no acceleration to read before the first step)
            proj_grav = -specific_force(self.env.unwrapped.model, data).astype(np.float32)
        # base angular velocity, free-joint local frame (matches IMU gyro)
        base_ang_vel = np.asarray(data.qvel[3:6], dtype=np.float32)
        # joint angles relative to home pose (encoder-minus-home on hardware)
        jpos = np.asarray(data.qpos[self.act_qposadr], dtype=np.float32) - self.default_joint_pos
        if self.servo_zero_rand > 0.0:
            jpos = jpos - self._servo_zero               # the encoder shares the servo's wrong zero
        # joint velocities (finite-difference of encoders on hardware)
        jvel = np.asarray(data.qvel[self.act_dofadr], dtype=np.float32)
        # last applied (smoothed) action
        last_action = np.asarray(self.prev_action, dtype=np.float32).ravel()

        # sim2real: per-episode bias + per-step Gaussian noise on the measured channels
        # (last_action is internal, left clean). Off unless obs_noise is set.
        if self.obs_noise:
            proj_grav = proj_grav + np.random.normal(0.0, self.noise_projgrav, size=3).astype(np.float32)
            base_ang_vel = base_ang_vel + np.random.normal(0.0, self.noise_angvel, size=3).astype(np.float32)
            jpos = jpos + np.random.normal(0.0, self.noise_jpos, size=self.n_joints).astype(np.float32)
            jvel = jvel + np.random.normal(0.0, self.noise_jvel, size=self.n_joints).astype(np.float32)
            if self._bias_angvel is not None:
                base_ang_vel = base_ang_vel + self._bias_angvel
            if self._bias_jpos is not None:
                jpos = jpos + self._bias_jpos

        # Scenario-chosen sensor errors (set_sensor_offsets): an IMU mounted crooked rotates the
        # gravity it reports; a gyro zeroed while moving reads a constant false rate; an encoder
        # zeroed off-centre reads every angle shifted. None (the default) adds nothing.
        if self._imu_tilt is not None:          # this episode's mounting error (imu_tilt_rand_deg)
            proj_grav = (self._imu_tilt @ proj_grav).astype(np.float32)
            base_ang_vel = (self._imu_tilt @ base_ang_vel).astype(np.float32)
        if self._sensor_imu_rotation is not None:
            proj_grav = (self._sensor_imu_rotation @ proj_grav).astype(np.float32)
        if self._sensor_gyro_bias is not None:
            base_ang_vel = base_ang_vel + self._sensor_gyro_bias
        if self._sensor_jpos_bias is not None:
            jpos = jpos + self._sensor_jpos_bias
        if self._tilt_estimate is not None:
            proj_grav = self._tilt_estimate.update(-proj_grav, base_ang_vel, self._control_dt)

        # Observation filter (applied AFTER noise so the order is "noisy sensor -> filter", exactly
        # like hardware): quantize jpos to encoder resolution, derive jvel as a clamped finite-diff
        # of the quantized jpos (not exact qvel), and EMA-low-pass both jvel and proj_grav. This is
        # the deploy ObsBuilder reproduced in sim so the policy trains in the real, delayed loop.
        if self.obs_filter:
            if self.obs_encoder_quant > 0:
                jpos = np.round(jpos / self.obs_encoder_quant) * self.obs_encoder_quant
            if self.obs_jvel_finite_diff:
                if self._obs_prev_jpos_q is None:
                    raw_jv = np.zeros_like(jvel)
                else:
                    raw_jv = (jpos - self._obs_prev_jpos_q) / self._control_dt
                self._obs_prev_jpos_q = jpos.copy()
                raw_jv = np.clip(raw_jv, -self.obs_jvel_clamp, self.obs_jvel_clamp)
            else:
                raw_jv = jvel
            aj = self._obs_jvel_alpha_ep
            self._obs_jvel_ema = raw_jv if self._obs_jvel_ema is None else \
                ((1.0 - aj) * self._obs_jvel_ema + aj * raw_jv)
            jvel = self._obs_jvel_ema.astype(np.float32)
            ap = self._obs_pg_alpha
            self._obs_pg_ema = proj_grav if self._obs_pg_ema is None else \
                ((1.0 - ap) * self._obs_pg_ema + ap * proj_grav)
            n = float(np.linalg.norm(self._obs_pg_ema))
            proj_grav = (self._obs_pg_ema / n if n > 1e-6 else self._obs_pg_ema).astype(np.float32)

        if self.obs_delay_ms:
            proj_grav, base_ang_vel, jpos, jvel = self._delayed_sensors(proj_grav, base_ang_vel, jpos, jvel)
        feats = [proj_grav, base_ang_vel, jpos, jvel, last_action]
        if self.include_foot_contact:
            feats.append(self._foot_contacts())
        return np.concatenate([np.atleast_1d(f).ravel() for f in feats]).astype(np.float32)

    def _delayed_sensors(self, *channels):
        """The sensor channels as they were _obs_delay_steps control frames ago, linearly
        interpolated between the two frames around it (the oldest kept, right after a reset)."""
        self._sensor_frames.append(tuple(np.asarray(c, np.float32).copy() for c in channels))
        frames, d = self._sensor_frames, self._obs_delay_steps
        i0 = min(int(np.floor(d)), len(frames) - 1)
        i1 = min(i0 + 1, len(frames) - 1)
        w = d - np.floor(d) if i1 != i0 else 0.0
        a, b = frames[-1 - i0], frames[-1 - i1]
        return tuple(((1 - w) * x + w * y).astype(np.float32) for x, y in zip(a, b))

    def _get_task_info(self):
        """Get task-specific information"""
        root_x, root_y = self.env.unwrapped.data.qpos[0:2]
        dist = np.sqrt(root_x**2 + root_y**2)
        return {
            'height': self._get_height(),
            'distance_from_origin': dist,
            'x_position': root_x,
            'y_position': root_y,
            'x_velocity': self.env.unwrapped.data.qvel[0],
            'y_velocity': self.env.unwrapped.data.qvel[1],
            'z_velocity': self.env.unwrapped.data.qvel[2],
            'quaternion_w': self.env.unwrapped.data.qpos[3],
        }

    # ======== Hooks for scenario testing (src/robustness) ========
    # A scenario needs to put the robot somewhere and to make its sensors lie. Both touch state
    # this class keeps consistent with itself (servo lag, command smoothing, obs history), so
    # they live here instead of in the wrapper reaching into private fields.

    @property
    def episode_baseline(self) -> np.ndarray:
        """The pose the residual box is centred on this episode (after residual_baseline_rand).
        Without residual mode it is the home keyframe, the pose the obs measures from."""
        if np.any(self.residual_clamp > 0.0):
            return self._res_base_ep.copy()
        return self.default_joint_pos.copy()

    def set_sensor_offsets(self, gyro=None, imu_rotation=None, jpos=None):
        """Exact, constant sensor errors, until changed. None removes that error.

        gyro: (3,) rad/s added to base_ang_vel. imu_rotation: (3,3) rotation applied to
        proj_grav, an IMU mounted crooked. jpos: (n_joints,) rad added to the joint-angle
        reading, encoder zeros measured off-centre. Applied whether or not obs_noise is on.
        """
        def as_vec(v, n):
            return None if v is None else np.asarray(v, dtype=np.float32).reshape(n)
        self._sensor_gyro_bias = as_vec(gyro, 3)
        self._sensor_jpos_bias = as_vec(jpos, self.n_joints)
        self._sensor_imu_rotation = (None if imu_rotation is None else
                                     np.asarray(imu_rotation, dtype=np.float32).reshape(3, 3))

    def place_robot(self, joint_pos=None, tilt_axis=None, tilt_rad=0.0, base_lin_vel=None,
                    base_ang_vel=None, smoothing_from_zero=False) -> np.ndarray:
        """Edit the start state right after reset(), and return the observation for it.

        joint_pos: actuated joint angles. The servos are placed AT this pose -- the lag model's
            state and the command smoothing start there too -- so the first step does not drag
            every joint back toward the reset pose. smoothing_from_zero instead starts the
            command EMA at zero, which is what deploy_standing.py does on the robot (its
            last_action starts at 0 while the servos sit on the baseline).
        tilt_axis, tilt_rad: lean the whole robot about the point between its feet, as if it
            were let go leaning. It is then re-seated so its lowest point touches the floor.
        base_lin_vel (world, m/s) is added to the root. base_ang_vel (world, rad/s) sets the
            whole robot rotating about the point between its feet -- the root also gets the
            linear velocity that rotation implies. Spinning the root about itself instead
            would swing the feet through the floor at ~0.4 m/s per rad/s.
        """
        import mujoco
        model, data = self.env.unwrapped.model, self.env.unwrapped.data
        if joint_pos is not None:
            q = np.asarray(joint_pos, dtype=np.float32).reshape(self.n_joints)
            data.qpos[self.act_qposadr] = q
            data.qvel[self.act_dofadr] = 0.0
            if self._servo_state is not None:
                self._servo_state[:] = q
                for slot in self._lag_buffer:
                    slot[:] = q
            self.prev_action[:] = 0.0 if smoothing_from_zero else q
            self._prev_raw_action[:] = q
        mujoco.mj_forward(model, data)

        if tilt_axis is not None and tilt_rad != 0.0:
            pivot = self._feet_center(model, data)
            rot = np.zeros(4)
            mujoco.mju_axisAngle2Quat(rot, np.asarray(tilt_axis, dtype=np.float64), float(tilt_rad))
            rmat = np.zeros(9)
            mujoco.mju_quat2Mat(rmat, rot)
            data.qpos[0:3] = pivot + rmat.reshape(3, 3) @ (data.qpos[0:3] - pivot)
            q_new = np.zeros(4)
            mujoco.mju_mulQuat(q_new, rot, np.asarray(data.qpos[3:7], dtype=np.float64))
            data.qpos[3:7] = q_new
            mujoco.mj_forward(model, data)

        if joint_pos is not None or (tilt_axis is not None and tilt_rad != 0.0):
            # Re-seat on the floor: the new pose may have pushed a foot into it or lifted both.
            data.qpos[2] += 1e-4 - self._lowest_collision_z(model, data)
        if base_lin_vel is not None:
            data.qvel[0:3] += np.asarray(base_lin_vel, dtype=np.float64)
        if base_ang_vel is not None:
            mujoco.mj_forward(model, data)
            w = np.asarray(base_ang_vel, dtype=np.float64)
            pivot = self._feet_center(model, data)
            # Free joint: qvel[0:3] is the root's linear velocity in world, qvel[3:6] its
            # angular velocity in its OWN frame.
            data.qvel[0:3] += np.cross(w, data.qpos[0:3] - pivot)
            root = int(model.jnt_bodyid[0])
            data.qvel[3:6] += data.xmat[root].reshape(3, 3).T @ w
        mujoco.mj_forward(model, data)

        # The obs history and filters describe the state before the edit; start them over.
        self.obs_history = []
        self._obs_pg_ema = self._obs_jvel_ema = self._obs_prev_jpos_q = None
        self.prev_height = self._get_height()
        return self._process_observation(self.env.unwrapped._get_obs())

    def _collision_geoms(self, model):
        if getattr(self, '_coll_geoms', None) is None:
            self._coll_geoms = np.array([g for g in range(model.ngeom)
                                         if model.geom_bodyid[g] != 0 and
                                         (model.geom_contype[g] or model.geom_conaffinity[g])])
        return self._coll_geoms

    def _lowest_collision_z(self, model, data) -> float:
        """Lowest point of the robot's collision geometry (corners of each geom's local AABB)."""
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        low = np.inf
        for g in self._collision_geoms(model):
            local = model.geom_aabb[g, :3] + corners * model.geom_aabb[g, 3:]
            world_z = data.geom_xpos[g, 2] + local @ data.geom_xmat[g].reshape(3, 3)[2]
            low = min(low, float(world_z.min()))
        return low

    def _feet_center(self, model, data) -> np.ndarray:
        """Floor point midway between the feet: the pivot a released robot leans about."""
        feet = list(self.model_spec.foot_body_ids)[:2] if self._is_custom else []
        geoms = [g for g in self._collision_geoms(model) if model.geom_bodyid[g] in feet]
        pts = data.geom_xpos[geoms] if geoms else data.subtree_com[:1]
        center = np.asarray(pts, dtype=np.float64).mean(axis=0)
        center[2] = 0.0
        return center

    def get_observation_info(self):
        """Helper method to understand observation space"""
        obs, _ = self.env.reset()
        print("\nObservation Analysis:")
        print(f"Raw observation size: {len(obs)}")
        print(f"Frozen dimension: {self.frozen_obs_dim}")
        print(f"Actual height (qpos[2]): {self.env.unwrapped.data.qpos[2]}")
        print(f"Root quaternion w (qpos[3]): {self.env.unwrapped.data.qpos[3]}")
        print(f"Linear vel x,y,z (qvel[0:3]): {self.env.unwrapped.data.qvel[0:3]}")
        return obs
    
    def get_reward_analysis(self):
        """Analyze reward components over episode"""
        if not any(self.reward_history.values()):
            return None
            
        analysis = {}
        for component, values in self.reward_history.items():
            if values:
                analysis[component] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'total': np.sum(values)
                }
        return analysis


def make_standing_env(render_mode=None, config=None):
    return StandingEnv(render_mode=render_mode, config=config)

