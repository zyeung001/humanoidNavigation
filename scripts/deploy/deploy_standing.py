#!/usr/bin/env python3
# deploy_standing.py
"""
Real-robot inference loop for the proprioceptive standing policy (RUN ON THE PI).

Pipeline (must match src/environments/standing_env.py exactly):
  sensors -> per-frame feature (57) -> 4-frame history (228) -> VecNormalize -> PPO.predict
  -> tau=0.3 action smoothing -> clip to sim range -> rad->units (sign/limit) -> servo write

Per-frame feature order (standing_env._proprioceptive_features):
  proj_grav(3) | base_ang_vel(3) | (jpos - default_joint_pos)(17) | jvel(17) | last_action(17)
History: last 4 frames, LEFT-padded with zeros until filled, concatenated oldest->newest.

Defaults match the deployed model:
  model  models/final_real_standing_model.zip   (19M, tau=0.3)
  vecnorm models/vecnorm_real_standing.pkl
  tau 0.3, control 40 Hz.

  python scripts/deploy/deploy_standing.py --dry-run     # no hardware: load+predict once, print
  python scripts/deploy/deploy_standing.py               # closed loop on the Pi

WALKING. A bundle that carries a gait (export_policy.py on a walking run) switches walking on by itself:
stand on the gait's own pose for --stand-secs, walk --walk-secs, stand again until Ctrl-C (which ramps and
releases: hold the robot first). Clock, motion, tilt filter and command order are in walk_control.py; the
loop, the safety cuts and the recording are the ones below. Order on hardware, robot HANGING for the first two:
  --policy-npz models/walk.npz --motion-only --gait-speed 0.25    the motion alone, slowly
  --policy-npz models/walk.npz --motion-only                      at full speed
  --policy-npz models/walk.npz                                    on the floor, on a slack safety line

Every hardware run is RECORDED by default (frame_log.py, schema 2): logs/<time>_standing.csv
plus .meta.json (config, md5 of every file that shaped the run, gyro bias, host) and
.console.txt (everything printed). --no-log turns it off; --dry-run never logs.

While it runs, single keys on the SSH terminal mark what the operator did or saw (events.py:
f/b/l/r push, x fell, c caught, k kick, m mark, n note) into .events.jsonl, and after the run
(torque off) it asks "what did you see?" -- not after a kill or hangup, and never for more than
2 min. --no-events turns the keys off, --no-prompt the question.
"""

from __future__ import annotations
import argparse
import os
import pickle
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_real_map import SimRealMap, DEFAULT_MAP  # noqa: E402

NJ = 17
FALL_RECORD_S = 1.0   # after a tilt cut, keep recording the sensors this long (torque off)
FRAME = 6 + 3 * NJ          # 57
HISTORY = 4
OBS_DIM = FRAME * HISTORY   # 228


def load_vecnorm_stats(path):
    with open(path, "rb") as f:
        vn = pickle.load(f)
    mean = np.asarray(vn.obs_rms.mean, dtype=np.float32)
    var = np.asarray(vn.obs_rms.var, dtype=np.float32)
    eps = float(getattr(vn, "epsilon", 1e-8))
    clip = float(getattr(vn, "clip_obs", 50.0))
    assert mean.shape[0] == OBS_DIM, f"vecnorm obs dim {mean.shape[0]} != {OBS_DIM}"
    return mean, var, eps, clip


def normalize(obs, mean, var, eps, clip):
    return np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)


class _SB3Backend:
    """Wraps an SB3 PPO model + vecnorm stats to a uniform predict(raw_obs)->action."""

    def __init__(self, model, mean, var, eps, clip):
        self.model, self.mean, self.var, self.eps, self.clip = model, mean, var, eps, clip

    def predict(self, obs):
        z = normalize(obs, self.mean, self.var, self.eps, self.clip)
        return self.model.predict(z, deterministic=True)[0]


class ObsBuilder:
    """Maintains history + finite-diff joint velocity, emits the 228-dim obs."""

    def __init__(self, m: SimRealMap, dt: float, jvel_alpha: float = 0.35,
                 jvel_clamp: float = 2.5, zero_jvel: bool = False):
        self.m = m
        self.dt = dt
        self.jvel_alpha = float(jvel_alpha)
        self.jvel_clamp = float(jvel_clamp)
        self.zero_jvel = bool(zero_jvel)
        self.hist = deque(maxlen=HISTORY)
        self.prev_jpos = None
        self.reject_count = np.zeros(NJ, dtype=np.int32)  # consecutive implausible reads per joint
        self.rejects_total = 0                            # frames-with-a-reject, for --debug
        self.jvel_f = np.zeros(NJ, dtype=np.float32)      # low-passed joint velocity
        self.last_jvel_raw = np.zeros(NJ, dtype=np.float32)  # for --debug
        self.last_action = np.zeros(NJ, dtype=np.float32)  # smoothed target (sim rad), env init=0

    def frame(self, proj_grav, ang_vel, jpos):
        jpos = np.asarray(jpos, dtype=np.float32)
        if self.prev_jpos is None:
            jpos = np.where(np.isfinite(jpos), jpos, 0.0).astype(np.float32)
            raw = np.zeros(NJ, dtype=np.float32)
        else:
            # Plausibility gate on the POSITION itself, not just jvel: a reading that
            # implies |speed| > jvel_clamp (servo hw max ~2.1 rad/s) or a failed read
            # (NaN) is a corrupted reply -- clamping jvel alone still let the garbage
            # position into the jpos obs (the run-B residual oscillation). Hold the
            # last good value; if the same implausible value persists 3 frames it is
            # real motion (e.g. an external shove), so accept it then.
            bad = ~np.isfinite(jpos)
            if self.jvel_clamp > 0:
                bad |= np.abs(np.nan_to_num(jpos) - self.prev_jpos) / self.dt > self.jvel_clamp
            self.reject_count = np.where(bad, self.reject_count + 1, 0)
            hold = bad & (self.reject_count < 3)
            hold |= ~np.isfinite(jpos)           # NaN can never be accepted
            if hold.any():
                self.rejects_total += 1
            jpos = np.where(hold, self.prev_jpos, jpos).astype(np.float32)
            raw = ((jpos - self.prev_jpos) / self.dt).astype(np.float32)
        self.prev_jpos = jpos.copy()
        self.last_jvel_raw = raw   # keep the TRUE finite-diff for --debug (shows bus glitches)
        # Reject non-physical spikes BEFORE filtering: the servos cap at ~2.1 rad/s, so any
        # |jvel| past jvel_clamp is a garbled half-duplex read, not real motion. A single
        # glitched position sample otherwise injects an 8-12 rad/s spike that the policy (which
        # trained on clean near-zero jvel) amplifies into a 40 Hz seizure. Clamp kills it at
        # the source so the low-pass doesn't have to be cranked so hard it goes sluggish.
        jraw = np.clip(raw, -self.jvel_clamp, self.jvel_clamp) if self.jvel_clamp > 0 else raw
        # Low-pass the (clamped) finite-diff velocity. Quantized-encoder differencing at 40 Hz
        # is still noisier than sim; alpha=1.0 disables (raw), lower = smoother.
        a = self.jvel_alpha
        self.jvel_f = ((1.0 - a) * self.jvel_f + a * jraw).astype(np.float32)
        jvel_out = np.zeros(NJ, dtype=np.float32) if self.zero_jvel else self.jvel_f
        return np.concatenate([proj_grav, ang_vel, jpos, jvel_out, self.last_action]).astype(np.float32)

    def obs(self, frame):
        self.hist.append(frame)
        frames = list(self.hist)
        if len(frames) < HISTORY:
            frames = [np.zeros(FRAME, dtype=np.float32)] * (HISTORY - len(frames)) + frames
        return np.concatenate(frames).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "final_real_standing_model.zip"))
    p.add_argument("--vecnorm", default=str(ROOT / "models" / "vecnorm_real_standing.pkl"))
    p.add_argument("--map", default=str(DEFAULT_MAP))
    p.add_argument("--policy-npz", default=None,
                   help="torch-free NumPy policy bundle from export_policy.py. If set, runs with "
                        "numpy only (no torch/SB3/pkl); else loads the SB3 .zip + vecnorm .pkl.")
    p.add_argument("--tau", type=float, default=0.3, help="action smoothing (MUST match training)")
    p.add_argument("--hz", type=float, default=40.0)
    p.add_argument("--ramp-secs", type=float, default=2.0, help="open-loop ramp to home before closed loop")
    p.add_argument("--tilt-cut", type=float, default=0.5, help="hold+cut torque if upright_cos < this (~60deg)")
    p.add_argument("--tilt-debounce", type=int, default=3,
                   help="require upright_cos < tilt-cut for this many CONSECUTIVE frames before "
                        "cutting torque; rejects single-sample IMU/accel-transient glitches.")
    p.add_argument("--projgrav-alpha", type=float, default=0.35,
                   help="EMA low-pass on projected-gravity; 1.0=raw/off, lower=smoother. The IMU "
                        "reports specific force (gravity - body accel), so motion corrupts it; "
                        "gravity is quasi-static for standing, so smoothing rejects the transient.")
    p.add_argument("--jvel-clamp", type=float, default=2.5,
                   help="clamp finite-diff joint velocity to +/- this (rad/s) before the low-pass; "
                        "rejects non-physical spikes from garbled bus reads (servo max ~2.1). 0=off")
    p.add_argument("--max-step-units", type=int, default=80, help="per-joint per-step servo move clamp")
    p.add_argument("--arm-step-units", type=int, default=None,
                   help="tighter per-step move clamp for the ARM servos (12-17) only; defaults to "
                        "--max-step-units. Arms are light and not balance-critical, so throttling "
                        "them kills the whip that pops the horns off without slowing the legs' "
                        "fall-catching. Try 3-5 with legs at 10.")
    p.add_argument("--speed", type=int, default=0, help="servo move speed (0=max)")
    p.add_argument("--jvel-alpha", type=float, default=0.35,
                   help="low-pass on joint-velocity obs (1.0=raw/off, lower=smoother; anti-jitter)")
    p.add_argument("--angvel-alpha", type=float, default=1.0,
                   help="EMA low-pass on the base angular-velocity obs (1.0=raw/off, lower=smoother). "
                        "The angvel channel does double duty: its slow part catches the fall, its fast "
                        "part (amplified by servo lag) drives the limit-cycle jitter. Smoothing keeps "
                        "the fall-catching signal while killing the jitter. Try 0.2-0.3.")
    p.add_argument("--zero-angvel", action="store_true",
                   help="DIAGNOSTIC: feed zeros for the base angular-velocity obs channel. If the "
                        "limit-cycle sway STOPS, the gyro feedback is driving it (likely a flipped "
                        "sign -> anti-damping). If it keeps swaying, the gyro is not the engine.")
    p.add_argument("--zero-jvel", action="store_true",
                   help="DIAGNOSTIC: feed zeros for the joint-velocity obs channel. A sensitivity "
                        "probe shows the policy amplifies jvel noise into ~0.13 rad of command "
                        "jitter; for a standing robot true jvel ~ 0, so if the jitter DROPS with "
                        "jvel zeroed, the noisy finite-diff jvel is the jitter source.")
    p.add_argument("--freeze-after", type=int, default=0,
                   help="DIAGNOSTIC: run closed-loop for N steps to reach the policy's standing "
                        "pose, then FREEZE the command and hold it open-loop (sensors still read "
                        "for the safety cut). A fixed target can't limit-cycle, so this isolates "
                        "static balance from control instability: if the frozen pose HOLDS (stands "
                        "on release), the policy's pose is statically stable and the sway is a "
                        "feedback instability; if it TIPS, the policy's target pose itself is not "
                        "balanced on the real robot (mass/pose mismatch). 0 = off.")
    p.add_argument("--hold-pose", action="store_true",
                   help="DIAGNOSTIC: drive straight to the policy's NOMINAL standing pose (the "
                        "deterministic action at a perfect upright obs == the --dry-run pose) and HOLD "
                        "it open-loop forever (sensors read only for the safety cut). NO closed-loop "
                        "feedback runs, so it cannot limit-cycle/seize -- this is a pure test of "
                        "whether the policy's INTENDED stance is statically balanced on the real "
                        "robot, with the seizure removed entirely. Combine with --lean-back.")
    p.add_argument("--lean-back", type=float, default=0.0,
                   help="DIAGNOSTIC (with --hold-pose or --freeze-after): lean the torso back by this "
                        "many DEGREES at the waist_pitch joint before holding. The policy commands a "
                        "forward-leaning waist (~15 deg past neutral) that drops the real chest mass "
                        "past the toes and tips it. Dial this up until the held pose STANDS unaided to "
                        "measure how much the learned pose over-leans (confirms an upright-posture "
                        "retrain will fix it). Positive = lean back/upright.")
    p.add_argument("--residual-config", default=None,
                   help="YAML with standing.residual_clamp + standing.residual_baseline (e.g. "
                        "config/archive/real_humanoid_residual.yaml). Mirrors training: clamps the raw "
                        "policy action to baseline +/- clamp BEFORE the tau-EMA, and ramps to "
                        "the BASELINE pose (the settled attractor) instead of straight. Use with "
                        "a model TRAINED in residual mode.")
    p.add_argument("--posture", default=None, metavar="YAML",
                   help="slow posture correction (scripts/deploy/posture_control.py): bends the knees to "
                        "keep the weight over the feet when the body leans slowly (a tilted floor, a load, "
                        "the slow forward creep). YAML with a 'posture:' block, e.g. "
                        "config/stances/posture.yaml. It measures its own zero after the loop starts: "
                        "leave the robot untouched for ~3 s after letting go.")
    p.add_argument("--trim", default=None,
                   help="ON-ROBOT static calibration (residual mode only): comma-separated "
                        "joint=degrees offsets added to the residual baseline (shifts the ramp "
                        "target AND the clamp box together), e.g. "
                        "--trim \"R_hip_pitch=-2,L_hip_pitch=-2\" to lean the body 2 deg forward "
                        "or \"R_hip_roll=1,L_hip_roll=1\" for lateral trim. Keep trims small "
                        "(<=3 deg): the policy trained with baseline offsets up to ~3 deg "
                        "(residual_baseline_rand), so small trims are in-distribution. Iterate: "
                        "run, watch which way it leans, trim against it, run again.")
    p.add_argument("--debug", action="store_true", help="print obs/action diagnostics each --debug-every steps")
    p.add_argument("--debug-every", type=int, default=10)
    p.add_argument("--log", nargs="?", const="", default="", metavar="PATH",
                   help="where to record every frame (commanded vs actual, sensors, servo "
                        "load/voltage/temperature, timing). Logging is ON by default and "
                        "auto-names into logs/; give a PATH to choose the file. Costs the loop "
                        "tens of microseconds: the writing happens on a background thread.")
    p.add_argument("--no-log", action="store_true",
                   help="do not record this run (no CSV, meta or console sidecar). A run that "
                        "is not recorded cannot be diagnosed afterwards -- prefer leaving it on.")
    p.add_argument("--no-events", action="store_true",
                   help="do not read operator keys during the run. By default single keys on the "
                        "SSH terminal (f/b/l/r push, x fell, c caught, k kick, m mark, n note) are "
                        "stamped into <log>.events.jsonl with the nearest logged step; the "
                        "terminal is restored on every exit. Needs a terminal (ssh -t).")
    p.add_argument("--no-prompt", action="store_true",
                   help="do not ask for the after-run 'what did you see?' note (or the text of "
                        "any 'n' notes). Skipped anyway when there is no terminal.")
    p.add_argument("--no-servo-telemetry", action="store_true",
                   help="read position only (the old 2-byte read) instead of position + speed + "
                        "load + voltage + temperature in one 8-byte read. Same number of bus "
                        "transactions either way (~+1 ms/frame with telemetry); use this if "
                        "busy_ms shows the loop can no longer hold 40 Hz.")
    p.add_argument("--log-fsr", action="store_true",
                   help="also sample the foot FSRs through the ADS1115 board(s) on a background "
                        "thread and record RAW divider volts (never a force -- the "
                        "calibration is not settled, so store raw and derive later)")
    p.add_argument("--fsr-channels", default="0,1",
                   help="FSR channels in column order: bare AIN pins on 0x48 ('0,1' = left heel, "
                        "left toe, today's wiring) or ADDR:AIN pairs across boards, e.g. "
                        "'0x48:0,0x48:1,0x49:0'. With --fsr-layout the file IS the channel list: "
                        "the default '0,1' is then ignored, and any other value must name the "
                        "same channels in the same order or the run refuses to start.")
    p.add_argument("--fsr-layout", default=None, metavar="YAML",
                   help="FSR channel list WITH each sensor's foot and x/y position (mm) and the "
                        "divider R_fixed, recorded into the meta so a per-foot centre of pressure "
                        "can be computed later, e.g. config/fsr_layout_4per_foot.yaml. Implies "
                        "--log-fsr: a layout given without sampling would record nothing.")
    p.add_argument("--stream", default=None, metavar="HOST:PORT",
                   help="also broadcast each frame over UDP so scripts/debug/live_viewer.py "
                        "can draw the robot live on a machine that has MuJoCo (the Pi does "
                        "not). Fire-and-forget: if nobody is listening the packets are just "
                        "dropped, and a dead viewer can never stall the control loop. "
                        "Needs logging on, since the sink rides on the frame logger.")
    p.add_argument("--require-verified", action="store_true",
                   help="refuse to drive joints whose sign is not bench-verified")
    p.add_argument("--imu-calib", default=str(ROOT / "config" / "imu_calib.yaml"),
                   help="YAML with axis_remap (raw IMU axes -> pelvis/base frame). Identity if missing.")
    w = p.add_argument_group("walking (only with a walking bundle)")
    w.add_argument("--stand-secs", type=float, default=3.0, help="stand this long before the first step")
    w.add_argument("--walk-secs", type=float, default=5.0, help="then walk this long, then stand until Ctrl-C")
    w.add_argument("--motion-only", action="store_true",
                   help="play the stepping motion with no network and no feedback. For a robot HANGING with its "
                        "feet off the floor: on the floor it would fall")
    w.add_argument("--start-now", action="store_true",
                   help="take the first step after --stand-secs whatever the lean (default: wait until the robot is "
                        "still and leans slightly back; leaning forward it falls)")
    w.add_argument("--steady", action="store_true",
                   help="steady stepping: the programmed step at 0.8 size, the waist not pitching, the knees bending "
                        "against a lean, during the steps and after; NOT the trained network (walk_control.STEADY)")
    w.add_argument("--network", type=float, default=1.0, metavar="0..1",
                   help="how much of the trained network to use while walking; 0 = the stepping motion + the balance law")
    w.add_argument("--step-size", type=float, default=None, metavar="0..1", help="size of the stepping motion")
    w.add_argument("--turn-trim", type=float, default=0.0, metavar="DEG",
                   help="with --steady: steer a robot that always turns the same way; + = more to the right, 1 is about 9 deg in 3 s in sim")
    w.add_argument("--gait-speed", type=float, default=1.0, help="with --motion-only: 0.25 = four times slower")
    p.add_argument("--dry-run", action="store_true", help="no hardware: load, predict once with zero sensors, print")
    args = p.parse_args()
    import walk_control as wc  # noqa: E402
    if args.step_size is None:
        args.step_size = wc.STEADY["step_scale"] if args.steady else 1.0

    # Recording starts FIRST, before anything can print or fail: the console is where a run
    # explains itself (warnings, the posture zero, a traceback), and a run that dies loading
    # its policy should still leave that behind.
    log_path = None
    if not args.no_log and not args.dry_run:
        from frame_log import ConsoleTee, default_log_path, sidecar_path  # noqa: E402
        log_path = Path(args.log) if args.log else default_log_path("standing")
        ConsoleTee(sidecar_path(log_path, "console.txt"))   # held by atexit until exit
        print(f"Recording this run -> {log_path}  (+ .meta.json, .console.txt; --no-log to skip)")

    dt = 1.0 / args.hz
    m = SimRealMap(args.map)
    home_units = m.rad_to_units(m.default_joint_pos)

    unverified = m.unverified_idxs()
    if unverified:
        msg = f"[warn] {len(unverified)} joints have UNVERIFIED sign: {unverified} (run verify_signs.py)"
        if args.require_verified:
            print(msg + " -- aborting (--require-verified).")
            return
        print(msg)

    # ---- load policy (numpy bundle OR torch/SB3) ----
    walk = None         # the WalkGait of a walking bundle
    prior_term = None   # frame -> command offset, for a policy trained over a feedback prior
    if args.policy_npz:
        from numpy_policy import NumpyPolicy  # noqa: E402
        npol = NumpyPolicy.load(args.policy_npz)
        want_dim = OBS_DIM
        if npol.gait is not None:
            want_dim += wc.PHASE_DIM
            walk = wc.WalkGait(**{k[len("gait_"):]: v for k, v in npol.gait.items()})
            refused = [f for f, on in (
                ("--residual-config", args.residual_config), ("--trim", args.trim), ("--posture", args.posture),
                ("--hold-pose", args.hold_pose), ("--freeze-after", args.freeze_after), ("--lean-back", args.lean_back),
                ("--zero-angvel", args.zero_angvel), ("--zero-jvel", args.zero_jvel)) if on]
            if refused:
                print(f"{', '.join(refused)}: for standing only; a walking bundle carries its own pose, motion and "
                      "limits -- aborting.")
                return
            if abs(args.tau - walk.tau) > 1e-6 or abs(args.hz - walk.hz) > 1e-6:
                print(f"this walk trained at --tau {walk.tau:g} --hz {walk.hz:g}, not {args.tau:g} / {args.hz:g} -- aborting.")
                return
            if not (0.0 <= args.network <= 1.0 and 0.0 <= args.step_size <= 1.0):
                print("--network and --step-size go from 0 to 1 -- aborting.")
                return
            if args.turn_trim and not (args.steady and abs(args.turn_trim) <= 6.0):
                print("--turn-trim goes from -6 to 6 and needs --steady -- aborting.")
                return
            if args.steady and (args.motion_only or args.network != 1.0):
                print("--steady turns the network off itself: use it without --network and --motion-only -- aborting.")
                return
            if args.gait_speed != 1.0 and not args.motion_only:
                print("--gait-speed only works with --motion-only: the policy balances at the trained speed -- aborting.")
                return
            args.jvel_alpha, args.jvel_clamp, args.angvel_alpha = wc.JVEL_ALPHA, wc.JVEL_CLAMP, 1.0
        elif args.motion_only or args.gait_speed != 1.0 or args.steady or args.network != 1.0 or args.step_size != 1.0:
            print("--motion-only / --gait-speed / --steady / --network / --step-size need a walking bundle -- aborting.")
            return
        assert npol.obs_dim == want_dim, f"npz obs_dim {npol.obs_dim} != {want_dim}"
        infer = npol.predict  # raw obs -> action; normalization baked in
        print(f"Policy: NumPy bundle {args.policy_npz} (no torch/SB3, obs_dim={npol.obs_dim})")
        if npol.prior_gain is not None:
            prior_term = npol.prior_term
            rows, cols = np.nonzero(npol.prior_gain)
            sig = ("pg_x", "pg_y", "pg_z", "gyro_x", "gyro_y", "gyro_z")
            print("FEEDBACK PRIOR (from the npz): " + ", ".join(
                f"{m.joints[i].dof} {npol.prior_gain[i, j]:+g}*{sig[j]}" for i, j in zip(rows, cols)))
            if npol.prior_deadband is not None:
                print("  signal deadband: " + ", ".join(
                    f"{s} {v:g}" for s, v in zip(sig, npol.prior_deadband) if v))
    else:
        from stable_baselines3 import PPO  # noqa: E402
        model = PPO.load(args.model, device="cpu")
        mean, var, eps, clip = load_vecnorm_stats(args.vecnorm)
        infer = _SB3Backend(model, mean, var, eps, clip).predict
        print(f"Policy: SB3 {args.model} + vecnorm (obs_dim={OBS_DIM}, clip={clip})")

    builder = ObsBuilder(m, dt, jvel_alpha=args.jvel_alpha, jvel_clamp=args.jvel_clamp,
                         zero_jvel=args.zero_jvel)

    walker = tilt = starter = None
    if walk is not None:
        tilt = wc.TiltFilter()
        walker = wc.WalkController(m, npol, builder, walk, motion_only=args.motion_only,
                                   **({**wc.STEADY, "step_scale": args.step_size, "turn_trim": args.turn_trim} if args.steady else
                                      dict(net_scale=args.network, step_scale=args.step_size)))
        starter = None if args.motion_only or args.start_now else wc.LeanStart(
            dt, window=wc.STEADY_READY_DEG if walker.lean_gain > 0.0 else wc.LEAN_READY_DEG)
        print(f"WALKING: stand {args.stand_secs:g} s, walk {args.walk_secs:g} s, stand. {walk.period:g} s step cycle"
              + (f" at x{args.gait_speed:g}" if args.gait_speed != 1.0 else "") + ", right foot first. The feedback law stands, the network fades in with the steps." + ("  MOTION ONLY: no balance, the robot must HANG." if args.motion_only else ""))

    res_lo = res_hi = None
    res_baseline = None
    if args.residual_config:
        import yaml  # noqa: E402
        with open(args.residual_config) as f:
            rc = yaml.safe_load(f)["standing"]
        if rc.get("feedback_prior") is not None and prior_term is None:
            print(f"{args.residual_config} trains over a feedback_prior, but this policy carries "
                  "none. Export it with export_policy.py --config <its run config> -- aborting.")
            return
        # scalar OR per-joint vector -- must mirror standing_env.py exactly or deploy clamps
        # to a different box than training did.
        clamp = np.asarray(rc["residual_clamp"], dtype=np.float32)
        assert clamp.ndim == 0 or clamp.shape == (NJ,), \
            f"residual_clamp len {clamp.shape} != {NJ}"
        res_baseline = np.asarray(rc["residual_baseline"], dtype=np.float32)
        assert res_baseline.shape == (NJ,), f"residual_baseline len {res_baseline.shape} != {NJ}"
        if args.trim:
            dofs = [j.dof for j in m.joints]
            for part in args.trim.split(","):
                name, deg = part.split("=")
                name = name.strip()
                assert name in dofs, f"--trim: unknown joint '{name}' (choices: {dofs})"
                res_baseline[dofs.index(name)] += np.deg2rad(float(deg))
                print(f"TRIM: {name} {float(deg):+.1f} deg")
        res_lo = res_baseline - clamp
        res_hi = res_baseline + clamp
        _cd = (f"{float(clamp):.2f}" if clamp.ndim == 0
               else f"per-joint {float(clamp.min()):.2f}..{float(clamp.max()):.2f}")
        print(f"RESIDUAL mode: baseline +/- {_cd} rad from {args.residual_config}")

    # Per-joint residual diagnostics. The debug line's max|act| is a max over all 17 joints,
    # so a saturated run cannot be read: it does not say WHICH joints ride the clamp box or
    # in which direction. That distinction decides the fix -- a policy pinned on a few joints
    # in a consistent direction wants a wider box; one pinned on many joints in alternating
    # directions is chasing a pose the box cannot reach, and widening it only buys bigger
    # excursions. These counters separate the two.
    dofs = [j.dof for j in m.joints]
    sat_hi = np.zeros(NJ, dtype=int)
    sat_lo = np.zeros(NJ, dtype=int)
    dev_sum = np.zeros(NJ, dtype=float)
    n_dev = 0
    EDGE = 0.005   # rad of slack when calling a joint "at the edge"

    posture = None
    if args.posture:
        import yaml  # noqa: E402
        from posture_control import PostureController  # noqa: E402
        with open(args.posture) as f:
            pcfg = yaml.safe_load(f)["posture"]
        posture = PostureController.from_config(pcfg, dt=dt, n_joints=NJ)
        zero_txt = "measured at start" if posture.fixed_zero is None else f"{posture.fixed_zero:+.2f} deg"
        rate_txt = "" if posture.max_rate_deg_s is None else f" at <= {posture.max_rate_deg_s:g} deg/s"
        print(f"POSTURE: knees += {posture.gain:g} x filtered lean beyond {posture.deadband_deg:g} deg (tau "
              f"{posture.tau_s:g} s, zero {zero_txt}, self_tilt {posture.self_tilt:g}), limited to "
              f"{posture.min_deg:+g}..{posture.max_deg:+g} deg{rate_txt}, from {args.posture}")

    # The feedback law's own share of the command, for the frame log: q_cmd is the clipped
    # SUM of policy + law + posture, and only this separates them afterwards.
    law_state = {"q_prior": None}

    def predict_units(proj_grav, ang_vel, jpos):
        frame = builder.frame(proj_grav, ang_vel, jpos)
        obs = builder.obs(frame)
        raw_action = np.asarray(infer(obs), dtype=np.float32).ravel()
        if prior_term is not None:      # StandingEnv.step adds it here too, before any clip
            law_state["q_prior"] = prior_term(frame)
            raw_action = raw_action + law_state["q_prior"]
        if posture is not None:         # sim: PosturePolicy's command, which the env clips the same way
            raw_action = raw_action + posture.offsets(proj_grav)
        # Match StandingEnv._process_action: SB3 clips the action to the space BEFORE the
        # env smooths it, so clip raw -> (residual clamp) -> EMA-smooth -> clip again.
        raw_action = np.clip(raw_action, m.range_lo, m.range_hi)
        if res_lo is not None:
            raw_action = np.clip(raw_action, res_lo, res_hi)
        applied = (1.0 - args.tau) * builder.last_action + args.tau * raw_action
        applied = np.clip(applied, m.range_lo, m.range_hi)
        builder.last_action = applied
        return m.rad_to_units(applied), applied

    def walk_units(proj_grav, ang_vel, jpos, gait_time):
        units, applied = walker.step(proj_grav, ang_vel, jpos, gait_time)
        law_state["q_prior"] = walker.q_prior
        return units, applied

    if args.dry_run and walker is not None:
        pg, av = np.array([0, 0, -1], dtype=np.float32), np.zeros(3, dtype=np.float32)
        lo, hi = np.full(NJ, 9999), np.full(NJ, -9999)
        for k in range(int(3 * walk.period / dt)):      # joints held at the stance: the wiring, not the walk
            units, applied = walk_units(pg, av, walk.baseline - m.default_joint_pos, k * dt)
            lo, hi = np.minimum(lo, units), np.maximum(hi, units)
        print("\n[dry-run] servo units commanded over three step cycles, and what the servo must allow:")
        for i in range(NJ):
            print(f"  {m.joints[i].dof:<18} servo {m.servo_ids[i]:2d}: {lo[i]:4d}..{hi[i]:4d}   "
                  f"within {m.lim_lo[i]:.0f}..{m.lim_hi[i]:.0f}")
        print("\n[dry-run] OK: walking bundle + map wired correctly. No hardware touched.")
        return

    if args.dry_run:
        pg = np.array([0, 0, -1], dtype=np.float32)   # perfectly upright
        av = np.zeros(3, dtype=np.float32)
        jpos = np.zeros(NJ, dtype=np.float32)         # at home (encoder==default -> jpos 0)
        for step in range(HISTORY):                   # fill history
            units, applied = predict_units(pg, av, jpos)
        print("\n[dry-run] first deterministic action (sim rad):")
        print(np.array2string(applied, precision=3, suppress_small=True))
        print("[dry-run] -> servo units:")
        for i in range(NJ):
            print(f"  {m.joints[i].dof:<18} servo {m.servo_ids[i]:2d}: {int(units[i])}")
        print("\n[dry-run] OK: model + vecnorm + map wired correctly. No hardware touched.")
        return

    # ---- hardware ----
    from hardware import ServoBus, IMU, release_on_hangup  # noqa: E402
    release_on_hangup()
    axis_remap = None
    if os.path.exists(args.imu_calib):
        import yaml  # noqa: E402
        with open(args.imu_calib) as f:
            axis_remap = np.asarray(yaml.safe_load(f)["axis_remap"], dtype=np.float32)
        print(f"IMU axis_remap loaded from {args.imu_calib}:\n{axis_remap}")
    # Telemetry only when something records it: --no-log keeps the exact old 2-byte read.
    bus = ServoBus(telemetry=log_path is not None and not args.no_servo_telemetry).connect()
    if bus.telemetry:
        bus.check_telemetry(m.servo_ids)      # torque is still off; falls back loudly if needed
    imu = IMU(axis_remap=axis_remap).connect()
    if walker is not None:
        # Before torque: a servo clips a command past its own limits without a word (0 of 12 stay up in sim).
        narrow = wc.narrow_servos(m, {int(s): bus.read_angle_limits(s) for s in m.servo_ids})
        if narrow:
            print("NOT WALKING: these servos would silently cut the motion short:\n  " + "\n  ".join(narrow)
                  + "\nRun scripts/deploy/set_cad_limits.py first. Torque was never switched on.")
            bus.close()
            imu.close()
            return
    if args.fsr_layout and not args.log_fsr and log_path is not None:
        print(f"[log] --fsr-layout given: sampling the FSRs as if --log-fsr ({args.fsr_layout})")
        args.log_fsr = True

    # ---- frame log (on unless --no-log) ----
    # Started before the ramp so `finally` can always close it, and so a run that dies
    # during startup still leaves its sidecar behind saying what was configured.
    logger = fsr = streamer = None
    if log_path is not None:
        from frame_log import FrameLogger, FsrSampler, files_meta, resolve_fsr  # noqa: E402
        from hardware import TELEMETRY_DECODING  # noqa: E402
        fsr_layout = None
        if args.log_fsr:
            fsr_chans, fsr_layout = resolve_fsr(args.fsr_channels, args.fsr_layout)
            fsr = FsrSampler(channels=fsr_chans)
        mode = (("walk_motion_only" if args.motion_only else "walk") if walker is not None else
                "hold_pose" if args.hold_pose else
                "freeze_after" if args.freeze_after else "closed_loop")
        # Without FSRs the default two fsr_v columns are still written (NaN), as in schema 1.
        logger = FrameLogger(log_path, dofs, n_fsr=len(fsr.channels) if fsr else 2, meta={
            "script": "deploy_standing.py",
            "mode": mode,
            "args": vars(args),        # every CLI value, defaults included
            "hz": args.hz, "tau": args.tau,
            "jvel_alpha": args.jvel_alpha, "jvel_clamp": args.jvel_clamp,
            "zero_jvel": args.zero_jvel, "zero_angvel": args.zero_angvel,
            "angvel_alpha": args.angvel_alpha, "projgrav_alpha": args.projgrav_alpha,
            "max_step_units": args.max_step_units, "arm_step_units": args.arm_step_units,
            "servo_ids": [int(s) for s in m.servo_ids],
            "default_joint_pos": [float(v) for v in m.default_joint_pos],
            "units_per_rad": float(m.units_per_rad),
            "residual_config": args.residual_config, "trim": args.trim,
            "residual_baseline": None if res_baseline is None else res_baseline.tolist(),
            "axis_remap": None if axis_remap is None else axis_remap.tolist(),
            "prior_gain": None if prior_term is None else npol.prior_gain.tolist(),
            "prior_deadband": (None if prior_term is None or npol.prior_deadband is None
                               else npol.prior_deadband.tolist()),
            "posture": None if posture is None else pcfg,
            "walk": None if walk is None else {
                "period_s": walk.period, "stand_s": args.stand_secs, "walk_s": args.walk_secs,
                "motion_only": args.motion_only, "gait_speed": args.gait_speed, "tilt_filter_tau_s": tilt.tau_s, "leg_slow_s": walker.leg_slow_s,
                "net_scale": walker.net_scale, "step_scale": walker.step_scale,
                "lean_gain": walker.lean_gain, "lean_adjust": walker.lean_adjust, "lean_after": walker.lean_after,
                "turn_gain": walker.turn_gain, "turn_trim": walker.turn_trim,
                "hold_waist_pitch": walker.hold_waist_pitch,
                "lean_ready_deg": None if starter is None else list(starter.window),
                "knee_trim_deg": None,          # filled in at the first step
                "baseline": walk.baseline.tolist(), "clamp": walk.clamp.tolist(),
                "gait_start_t_wall": None},     # filled in at the first step: phase = (t_wall - it) / period
            # File hashes, not just a git SHA: the Pi is synced by scp, so the SHA can
            # describe a tree that is not what ran. These identify what actually ran --
            # including this script and every deploy module it imports.
            **files_meta({
                "map": args.map,
                "policy": args.policy_npz or args.model,
                "vecnorm": None if args.policy_npz else args.vecnorm,
                "residual_config": args.residual_config,
                "posture": args.posture,
                "imu_calib": args.imu_calib,
                "fsr_layout": args.fsr_layout if args.log_fsr else None,
                # frame_log.DEPLOY_SOURCES predates events.py; hash it here so a run says
                # which version read its keys.
                "source:events.py": Path(__file__).resolve().parent / "events.py",
            }),
            "servo_telemetry": {
                "enabled": bus.telemetry,
                "requested": not args.no_servo_telemetry,
                # True = the 8-byte read failed its startup check and the run read position
                # only (hardware.ServoBus.check_telemetry); "fallback" says which servo and why.
                "telemetry_fallback": bus.telemetry_fallback is not None,
                "fallback": bus.telemetry_fallback,
                "read": ("one 8-byte read from 0x38 per servo: position, speed, load, voltage, "
                         "temperature" if bus.telemetry else
                         "position only (2 bytes from 0x38); telemetry columns are NaN"),
                "decoding": TELEMETRY_DECODING,
            },
            "fsr": None if fsr_layout is None else fsr_layout,
        })
        if args.stream:
            from frame_log import UdpSink  # noqa: E402
            host, _, port = args.stream.partition(":")
            streamer = UdpSink(host, port or 9870, NJ)
            logger.add_sink(streamer)
            print(f"Streaming frames -> udp://{host}:{port or 9870}")
        print(f"Logging frames -> {log_path}  (+ {log_path.with_suffix('.meta.json')})")
    elif args.stream:
        print("[warn] --stream ignored: it rides on the frame logger, and --no-log is set")

    # ---- operator event markers (events.py) ----
    # A sidecar of the frame log: its steps are the logged frames', matched on the writer
    # thread through a sink, so the control loop does nothing for them. Keys are read from
    # start() on, which is inside the try below so the `finally` always restores the terminal.
    events = None
    if logger is not None and not args.no_events:
        from events import EventRecorder  # noqa: E402
        from frame_log import sidecar_path  # noqa: E402
        events = EventRecorder(sidecar_path(log_path, "events.jsonl"), t0=logger.t0)
        logger.add_sink(events.on_row)
    elif log_path is None and not args.no_events:
        print("[events] off: --no-log (the markers are a sidecar of the frame log)")

    def read_units_or(fallback):
        """read_all with NaN (validation-failed read) replaced by a safe fallback, so a
        dropped reply can't NaN-poison a ramp computation."""
        u = bus.read_all(m.servo_ids)
        return np.where(np.isfinite(u), u, np.asarray(fallback, dtype=float))

    pg_state = {"g": None, "t": None}   # filtered projected gravity + when (closure state)
    av_state = {"w": None}   # EMA-filtered angular velocity (closure state)
    raw_state = {"units": np.full(NJ, np.nan)}   # last raw encoder read, for the frame log

    def read_sensors():
        # IMU is on the pelvis/base body, so proj_grav/ang_vel are already in the obs frame.
        pg = imu.projected_gravity()
        av = imu.angular_velocity()
        # Low-pass the angular velocity: keep the slow fall-catching component, drop the fast
        # jitter the servo lag amplifies into the limit cycle. 1.0 = raw (off).
        aw = args.angvel_alpha
        if av_state["w"] is None or aw >= 1.0:
            av_state["w"] = av
        else:
            av_state["w"] = ((1.0 - aw) * av_state["w"] + aw * av).astype(np.float32)
        av = av_state["w"]
        if tilt is not None:
            # Walking jolts the accelerometer at every landing; see TiltFilter.
            now = time.monotonic()
            step_s = dt if pg_state["t"] is None else min(max(now - pg_state["t"], 0.0), 0.1)
            pg_state["g"], pg_state["t"] = tilt.update(imu.last_accel_g, av, step_s), now
            return pg_state["g"], av, read_joints()
        # EMA low-pass proj_grav and renormalize. The accelerometer reports specific force
        # (gravity - linear accel), so the robot's own motion swings the measured "gravity"
        # direction; gravity is quasi-static while standing, so smoothing rejects that
        # transient (and the false tilt-cuts it caused) without a gyro-fusion sign risk.
        a = args.projgrav_alpha
        if pg_state["g"] is None or a >= 1.0:
            pg_state["g"] = pg
        else:
            g = (1.0 - a) * pg_state["g"] + a * pg
            n = np.linalg.norm(g)
            pg_state["g"] = (g / n).astype(np.float32) if n > 1e-6 else g.astype(np.float32)
        return pg_state["g"], av, read_joints()

    def read_joints():
        units = bus.read_all(m.servo_ids)
        raw_state["units"] = units          # rawest thing on the bus; the frame log stores this
        abs_rad = m.units_to_rad(units)                    # absolute joint angles (sim, 0=straight)
        return (abs_rad - m.default_joint_pos).astype(np.float32)

    nan_j = np.full(NJ, np.nan, dtype=np.float32)

    def log_torque_off(t0, step, loop_ms, pg, av, rej_total, u_cmd=nan_j):
        """Log a frame in which the policy did not command anything: the tilt-cut frame, the
        fall after it, the stop ramp. Sensors as read; q_cmd/jvel_f/q_prior NaN. u_cmd is NaN
        with torque off, or the ramp's target during the stop ramp."""
        fv, fage = fsr.read() if fsr is not None else (None, float("nan"))
        logger.log(t_wall=t0, step=step, loop_ms=loop_ms, busy_ms=(time.time() - t0) * 1000.0,
                   pg=pg, av=av, upright_cos=-float(pg[2]), rej_total=rej_total,
                   u_meas=raw_state["units"], u_cmd=u_cmd, q_cmd=nan_j, jvel_f=nan_j,
                   fsr=fv, fsr_age_ms=fage, acc=imu.last_accel_g, telemetry=bus.last_telemetry)

    def record_fall(step, rej_total, t_prev):
        """After a tilt cut, keep recording for FALL_RECORD_S with torque already off.

        The log exists to explain the event that ended the run, and until 10/25 it stopped one
        frame BEFORE it: the cut frame and the fall were never written. Torque is off, so this
        only reads. It can never raise or start the stop ramp: a sensor fault ends it early,
        and a Ctrl-C (or SSH hangup) here just stops recording -- ramping servos that have
        just been released would stiffen a falling robot again."""
        if logger is None:
            return
        t_end = time.time() + FALL_RECORD_S
        try:
            while time.time() < t_end:
                t0 = time.time()
                try:
                    pg, av, _ = read_sensors()
                    step += 1
                    log_torque_off(t0, step, (t0 - t_prev) * 1000.0, pg, av, rej_total)
                except Exception:
                    return
                t_prev = t0
                time.sleep(max(0.0, dt - (time.time() - t0)))
        except KeyboardInterrupt:
            pass

    # Ramp target = SIM-STRAIGHT: all joints at sim 0 = the per-joint centers. Measured in sim,
    # the balanced policy's settled standing attractor is joints ~= 0 (symmetric to ~0.003 rad,
    # upright, low-gain), where the obs jpos = (0 - default_joint_pos) = -default -- the actual
    # IN-DISTRIBUTION standing observation. default_joint_pos (the keyframe) is only the sim
    # RESET pose; the policy drives away from it to straight. Do NOT ramp to a pose computed from
    # a synthetic jpos=0 obs (the old --dry-run/nominal-pose ramp): that obs corresponds to the
    # robot being AT the keyframe, which the policy does not stand in, so it returns a spurious
    # off-distribution asymmetric command. Starting AT straight puts the robot directly at the
    # settled obs, so the policy should just hold (calm, symmetric) like it does in sim.
    # RESIDUAL mode: ramp to the BASELINE pose instead -- the measured settled attractor of the
    # post-mass-fix model is NOT straight (e.g. one knee at -0.5 rad), so ramping to straight
    # started every run off-attractor and the policy lurched toward its real stance.
    if walk is not None:
        home_units = m.rad_to_units(walk.baseline)      # the pose the walk starts from and returns to
    elif res_baseline is not None:
        home_units = np.clip(m.rad_to_units(res_baseline), m.lim_lo, m.lim_hi)
    else:
        home_units = m.rad_to_units(np.zeros(m.n, dtype=np.float32))

    # Per-joint per-step move clamp: legs/waist at --max-step-units (they need speed to catch a
    # fall), arms (shoulder/elbow) at the tighter --arm-step-units so they can't whip/pop a horn.
    arm_step = args.arm_step_units if args.arm_step_units is not None else args.max_step_units
    step_cap = np.full(NJ, float(args.max_step_units))
    arm_mask = np.array(["shoulder" in j.dof or "elbow" in j.dof for j in m.joints])
    step_cap[arm_mask] = float(arm_step)

    step = 0                  # frame counter; the stop ramp continues it
    try:
        if events is not None:
            events.start()
            logger.update_meta(events=events.summary())   # a run that dies still says so
        print("Enabling torque, calibrating gyro, ramping to home...")
        bus.set_torque(m.servo_ids, True)
        cur = read_units_or(home_units)
        steps = max(1, int(args.ramp_secs / dt))
        for k in range(1, steps + 1):
            u = (cur + (home_units - cur) * k / steps).round().astype(int)
            bus.write_all(m.servo_ids, u, speed=args.speed)
            time.sleep(dt)
        # The gyro zero is measured HERE, so any rotation now poisons the whole run (9/24,
        # 9/26: +0.079 / +0.133 rad/s of false pitch rate from being held unsteadily). The
        # calibration rejects windows where the robot rotated; this tells the operator why.
        print("Hold the robot STILL now -- calibrating the gyro (1.5 s)...", flush=True)
        imu.calibrate_gyro_bias(seconds=1.5)
        if logger is not None:
            # The bias is subtracted from every av sample for the rest of the run, and on
            # 9/24-9/26 a bad one was the whole story -- so the log keeps it.
            logger.update_meta(gyro_bias=[float(v) for v in imu.gyro_bias])

        if tilt is not None:
            tilt.g = None               # start from the accelerometer while the robot is still at rest
        # warm up history with real frames at rest
        for _ in range(HISTORY):
            pg, av, jpos = read_sensors()
            builder.obs(builder.frame(pg, av, jpos))
            time.sleep(dt)

        if args.hold_pose and posture is not None:
            print("[posture] ignored with --hold-pose (an open-loop hold has no feedback)")
            posture = None
        if args.hold_pose:
            # Compute the policy's nominal pose deterministically (synthetic upright + home obs,
            # like --dry-run). Feed it long enough for the tau-EMA to settle to the raw target.
            pg0 = np.array([0, 0, -1], dtype=np.float32)
            av0 = np.zeros(3, dtype=np.float32)
            jp0 = np.zeros(NJ, dtype=np.float32)
            for _ in range(40):
                units, applied = predict_units(pg0, av0, jp0)
            target = np.asarray(units, dtype=int).copy()
            wp = next(i for i, j in enumerate(m.joints) if j.dof == "waist_pitch")
            if args.lean_back != 0.0:
                d = int(round(m.signs[wp] * np.deg2rad(args.lean_back) * m.units_per_rad))
                target[wp] = int(np.clip(target[wp] + d, m.lim_lo[wp], m.lim_hi[wp]))
                print(f"[hold-pose] lean-back {args.lean_back:+.1f} deg: waist_pitch "
                      f"servo {m.servo_ids[wp]} {int(units[wp])} -> {target[wp]}")
            cur = read_units_or(target)
            steps = max(1, int(args.ramp_secs / dt))
            for k in range(1, steps + 1):
                u = (cur + (target - cur) * k / steps).round().astype(int)
                bus.write_all(m.servo_ids, u, speed=args.speed)
                time.sleep(dt)
            print("[hold-pose] HOLDING nominal pose open-loop (NO feedback -- cannot seize). "
                  "Ease your hands away: does it STAND or TIP?")
            # The commanded pose in sim rad, before quantization: the policy's nominal pose,
            # plus the lean-back (rad_to_units adds sign*rad*units_per_rad, so the same degrees
            # in radians). No policy runs here, so jvel_f and q_prior are NaN in the log.
            q_hold = np.asarray(applied, dtype=np.float32).copy()
            if args.lean_back != 0.0:
                q_hold[wp] += np.deg2rad(args.lean_back)
            tilt_bad = 0
            step = 0
            rej_frames = 0
            t_prev = time.time()
            while True:
                t0 = time.time()
                loop_ms = (t0 - t_prev) * 1000.0
                t_prev = t0
                pg, av, jpos = read_sensors()
                upright_cos = -float(pg[2])
                if not np.all(np.isfinite(raw_state["units"])):
                    rej_frames += 1
                if upright_cos < args.tilt_cut:
                    tilt_bad += 1
                    if tilt_bad >= args.tilt_debounce:
                        print(f"\n[SAFETY] upright_cos={upright_cos:.2f} < {args.tilt_cut}: cutting torque.")
                        bus.set_torque(m.servo_ids, False)
                        if logger is not None:     # the cut frame, then the fall itself
                            log_torque_off(t0, step, loop_ms, pg, av, rej_frames)
                            record_fall(step, rej_frames, t0)
                        break
                else:
                    tilt_bad = 0
                bus.write_all(m.servo_ids, target, speed=args.speed)
                if logger is not None:
                    # Until 10/25 a hold-pose run wrote no rows at all: the one test that
                    # asks "does this stance stand?" left nothing to answer it with.
                    fv, fage = fsr.read() if fsr is not None else (None, float("nan"))
                    logger.log(t_wall=t0, step=step, loop_ms=loop_ms,
                               busy_ms=(time.time() - t0) * 1000.0,
                               pg=pg, av=av, upright_cos=upright_cos, rej_total=rej_frames,
                               u_meas=raw_state["units"], u_cmd=target, q_cmd=q_hold,
                               jvel_f=nan_j, fsr=fv, fsr_age_ms=fage,
                               acc=imu.last_accel_g, telemetry=bus.last_telemetry)
                step += 1
                time.sleep(dt)
            return

        print(f"Closed loop running (Ctrl-C to stop). jvel_alpha={args.jvel_alpha}, "
              f"max_step_units={args.max_step_units}, tau={args.tau}")
        if posture is not None:
            posture.reset()
            if posture.fixed_zero is None:
                print("[posture] measuring its zero: let go now and leave the robot untouched for ~3 s",
                      flush=True)
        posture_announced = False
        prev_units = home_units.copy().astype(float)
        prev_applied = builder.last_action.copy()
        # When the first step starts. Real time, so a late frame does not slow the gait; monotonic, because the Pi has
        # no clock battery and a network time sync in mid-walk would jump the step.
        gait_t0 = None
        walk_state = "stand"
        if walker is not None:
            if logger is not None:
                logger.update_meta(walk={**logger.meta["walk"], "gait_start_t_wall": time.time() + args.stand_secs})
            gait_t0 = time.monotonic() + args.stand_secs
            print(f"[walk] first step in {args.stand_secs:g} s" + ("" if starter is None else
                  ", once it stands still and leans slightly back"), flush=True)
        tilt_bad = 0
        step = 0
        frozen_units = None   # set once --freeze-after fires; held thereafter
        loop_ms_ema = dt * 1000.0   # EMA of realized loop period; flags if the bus can't keep 40 Hz
        t_prev = time.time()
        while True:
            t0 = time.time()
            loop_ms = (t0 - t_prev) * 1000.0    # per-frame, so a stall is visible in the log
            loop_ms_ema = 0.9 * loop_ms_ema + 0.1 * loop_ms
            t_prev = t0
            pg, av, jpos = read_sensors()
            if args.zero_angvel:
                av = np.zeros(3, dtype=np.float32)
            t_sense = time.time()

            upright_cos = -float(pg[2])
            # Debounce: only cut after the (filtered) tilt stays past the threshold for
            # several consecutive frames, so a lone glitch sample can't kill a good run.
            if upright_cos < args.tilt_cut:
                tilt_bad += 1
                if tilt_bad >= args.tilt_debounce:
                    print(f"\n[SAFETY] upright_cos={upright_cos:.2f} < {args.tilt_cut} for "
                          f"{tilt_bad} frames: cutting torque.")
                    bus.set_torque(m.servo_ids, False)
                    if logger is not None:         # the cut frame, then the fall itself
                        log_torque_off(t0, step, loop_ms, pg, av, builder.rejects_total)
                        record_fall(step, builder.rejects_total, t0)
                    break
            else:
                tilt_bad = 0

            if args.freeze_after and step >= args.freeze_after:
                if frozen_units is None:
                    frozen_units = prev_units.astype(int).copy()
                    if args.lean_back != 0.0:
                        wp = next(i for i, j in enumerate(m.joints) if j.dof == "waist_pitch")
                        d = int(round(m.signs[wp] * np.deg2rad(args.lean_back) * m.units_per_rad))
                        frozen_units[wp] = int(np.clip(frozen_units[wp] + d, m.lim_lo[wp], m.lim_hi[wp]))
                        print(f"[FREEZE] lean-back {args.lean_back:+.1f} deg: waist_pitch "
                              f"servo {m.servo_ids[wp]} {int(prev_units[wp])} -> {frozen_units[wp]}")
                    print(f"\n[FREEZE] holding the policy's pose open-loop at step {step} "
                          f"(feedback off). Ease your hands away: does it STAND or TIP?")
                units = frozen_units
                applied = prev_applied   # keep debug readout sane
                law_state["q_prior"] = None   # frozen: no law runs
            else:
                if walker is None:
                    units, applied = predict_units(pg, av, jpos)
                else:
                    since = time.monotonic() - gait_t0
                    if starter is not None and walk_state == "stand":
                        walker.knee_trim_deg = starter.update(pg, av)
                        if since >= 0 and not starter.ready:        # not yet: the first step waits with it
                            gait_t0, since = time.monotonic(), -1.0
                            if step % 80 == 0:
                                print(f"[walk] waiting: {starter.waiting_for()}", flush=True)
                    now_state = "stand" if since < 0 else "walk" if since < args.walk_secs else "stopped"
                    if now_state != walk_state:
                        print("[walk] WALKING" if now_state == "walk" else
                              "[walk] standing again: take hold of the robot, then Ctrl-C", flush=True)
                        if now_state == "walk" and starter is not None:
                            print(f"[walk] started with the hips leaning {starter.lean:+.1f} deg (- = back), knees "
                                  f"{starter.trim:+.1f} deg", flush=True)
                            if logger is not None:
                                # In memory only: the file is written when the log closes, never in the loop.
                                logger.meta["walk"].update(knee_trim_deg=starter.trim,
                                                           gait_start_t_wall=time.time() - since)
                        walk_state = now_state
                    units, applied = walk_units(pg, av, jpos, since * args.gait_speed if now_state == "walk" else -1.0)
                # per-step move clamp (rate limit), then write
                units = np.clip(units, prev_units - step_cap, prev_units + step_cap)
                units = np.clip(units, m.lim_lo, m.lim_hi).round().astype(int)
            bus.write_all(m.servo_ids, units, speed=args.speed)
            prev_units = units.astype(float)
            if posture is not None and posture.engaged:
                if not posture_announced:
                    print(f"[posture] zero {posture.zero_deg:+.2f} deg (resting pitch) -> correcting now",
                          flush=True)
                    posture_announced = True
                elif step % 80 == 0:
                    print(f"[posture] lean {posture.filtered_lean - posture.zero_deg:+5.2f} deg   "
                          f"knees {posture.correction:+5.2f} deg", flush=True)

            if logger is not None:
                fv, fage = fsr.read() if fsr is not None else (None, float("nan"))
                pst = None
                if posture is not None:
                    lean_f, zero = posture.filtered_lean, posture.zero_deg
                    pst = (float("nan") if lean_f is None else lean_f,
                           float("nan") if zero is None else zero, posture.correction)
                logger.log(t_wall=t0, step=step, loop_ms=loop_ms,
                           busy_ms=(time.time() - t0) * 1000.0,
                           pg=pg, av=av, upright_cos=upright_cos,
                           rej_total=builder.rejects_total,
                           u_meas=raw_state["units"], u_cmd=units,
                           q_cmd=applied, jvel_f=builder.jvel_f,
                           fsr=fv, fsr_age_ms=fage,
                           acc=imu.last_accel_g, q_prior=law_state["q_prior"],
                           telemetry=bus.last_telemetry, posture=pst)

            if res_baseline is not None:
                dev = np.asarray(applied, dtype=float) - res_baseline
                sat_hi += (dev >= clamp - EDGE)
                sat_lo += (dev <= -clamp + EDGE)
                dev_sum += dev
                n_dev += 1

            if args.debug and step % args.debug_every == 0:
                sense_ms = (t_sense - t0) * 1000.0
                busy_ms = (time.time() - t0) * 1000.0   # sense+predict+write, before sleep
                rate = 1000.0 / loop_ms_ema if loop_ms_ema > 0 else 0.0
                slow = "  <<SLOW: bus-bound, real Hz < target" if busy_ms > dt * 1000.0 else ""
                print(f"[{step:5d}] pg=[{pg[0]:+.2f},{pg[1]:+.2f},{pg[2]:+.2f}] "
                      f"|av|={np.linalg.norm(av):.2f} "
                      f"max|jvel_raw|={np.max(np.abs(builder.last_jvel_raw)):5.1f} "
                      f"max|jvel_f|={np.max(np.abs(builder.jvel_f)):5.1f} "
                      f"max|act|={np.max(np.abs(applied)):.2f} "
                      f"d_act={np.max(np.abs(applied - prev_applied)):.3f} "
                      f"rej={builder.rejects_total} "
                      f"| {rate:4.1f}Hz sense={sense_ms:4.1f}ms busy={busy_ms:4.1f}ms{slow}")
                if res_baseline is not None:
                    dev = np.asarray(applied, dtype=float) - res_baseline
                    top = np.argsort(-np.abs(dev))[:4]
                    print("          resid: "
                          + "  ".join(f"{dofs[i]}{dev[i]:+.2f}" for i in top)
                          + f"   at-edge {int(np.sum(np.abs(dev) >= clamp - EDGE))}/{NJ}")
            prev_applied = applied.copy()
            step += 1

            time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        print("\nStopping: ramping to home and disabling torque.")
        try:
            cur = read_units_or(home_units)
            steps = max(1, int(1.0 / dt))
            t_prev = time.time()
            for k in range(1, steps + 1):
                t0 = time.time()
                u = (cur + (home_units - cur) * k / steps).round().astype(int)
                bus.write_all(m.servo_ids, u, speed=args.speed)
                if logger is not None:
                    # The stop ramp is recorded too: u_cmd = its target, sensors as read. Its
                    # own try, so a sensor fault can only cost rows, never the ramp.
                    try:
                        pg, av, _ = read_sensors()
                        log_torque_off(t0, step, (t0 - t_prev) * 1000.0, pg, av,
                                       builder.rejects_total, u_cmd=u)
                        step += 1
                    except Exception:
                        pass
                t_prev = t0
                time.sleep(max(0.0, dt - (time.time() - t0)))
        except Exception:
            pass
    finally:
        # Torque comes off FIRST, before any logging cleanup: closing the FSR sampler and the
        # writer can take seconds (thread joins, a slow SD card), and a robot that has just
        # been Ctrl-C'd or lost its SSH session must not stay stiff for that long.
        torque_off = False
        try:
            bus.set_torque(m.servo_ids, False)
            torque_off = True
        except Exception as e:
            print(f"[SAFETY] torque-off FAILED ({e!r}); retrying after the log is closed")
        try:
            # The terminal back to normal right after torque-off: everything printed from here
            # on, and the after-run question, needs it. close() never raises.
            if events is not None:
                events.close()
            if fsr is not None:
                fsr.close()
            if streamer is not None:
                print(f"Streamed {streamer.sent} frames ({streamer.errors} send errors)")
                streamer.close()
            if logger is not None:
                written, dropped = logger.close(
                    fsr_errors=None if fsr is None else fsr.errors,
                    stream=None if streamer is None else {"sent": streamer.sent,
                                                          "errors": streamer.errors})
                print(f"\nFrame log: {written} rows -> {logger.path}"
                      + (f"   WARNING: {dropped} rows DROPPED (writer fell behind)" if dropped else "")
                      + (f"   WARNING: {logger.malformed} MALFORMED rows skipped"
                         if logger.malformed else ""))
            if n_dev > 0:
                print(f"\n--- residual saturation summary ({n_dev} frames, clamp {clamp}) ---")
                print(f"{'joint':<18} {'mean dev':>9} {'at +edge':>9} {'at -edge':>9}")
                for i in np.argsort(-(sat_hi + sat_lo)):
                    if sat_hi[i] + sat_lo[i] == 0 and abs(dev_sum[i] / n_dev) < 0.02:
                        continue
                    print(f"{dofs[i]:<18} {dev_sum[i]/n_dev:+9.3f} "
                          f"{100.0*sat_hi[i]/n_dev:8.0f}% {100.0*sat_lo[i]/n_dev:8.0f}%")
        finally:
            try:
                if not torque_off:
                    bus.set_torque(m.servo_ids, False)   # a second failure raises, loudly
                    torque_off = True
            finally:
                bus.close()
                imu.close()
                # Last, after a torque-off retry and with every row on disk: an operator who
                # walks away from the prompt then holds up nothing. Only asked once torque is
                # KNOWN off: after a failed retry the servos may still be stiff, and that
                # traceback must not wait behind "what did you see?" (the events are saved).
                if events is not None:
                    summary = events.finish(prompt=not args.no_prompt and torque_off)
                    if logger is not None:
                        try:
                            logger.update_meta(events=summary)
                        except OSError:
                            pass


if __name__ == "__main__":
    main()
