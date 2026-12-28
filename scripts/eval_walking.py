#!/usr/bin/env python3
"""Score a real_walking policy against its reference gait alone, on the same held-out episodes.

Each episode is one seed of the run's own training randomisation (plant, sensors, lag, start
offsets), `--seconds` long. Both the policy and "reference alone" (zero action: the gait plus the
feedback prior, no network) run the identical episodes, so the difference is paired.

Reported per controller: share of episodes that stay up for the whole test, mean distance walked
(COM, forward), mean forward speed while up, the fall times, and whether it really steps: right
steps landed per episode (sole up past 12 mm, landed ahead; slides do not count) and the new
ground under the rear foot. A policy can stay up by sliding instead of stepping (11/14,
walk_step_to-1113-2300: 24/24 up, 0 steps), so read the steps column with the survival one.
Torso: the p95 body roll/pitch rate and the waist roll/pitch swing (p5-p95) while the gait runs
(the last 1 s before a fall left out). Sliding: how far the soles move while ON the floor per 30 s,
forward (x) and sideways (y), both feet summed -- walk_march's feet scrubbed ~75 cm sideways (11/18).
-- v4 @50M walked by swinging the waist ~60 deg, which survival and steps did not show (11/17).
Gait (12/22), p5-p95 about a mean of whole gait cycles (3 s or more): sway (COM side to side), bob (COM up and
down), pelvis roll swing; and per foot the share of time its whole sole is off the floor, how high
it gets, and for a periodic gait the share of its scheduled swings that really lifted (a sole resting
on the other foot does not count) and the share of time the feet touch each other.

SURVIVAL IS NOT SUCCESS. A periodic gait's zero-action baseline stands still and hardly ever
falls, so "beats the reference" means nothing there: read lifted_pct, sway, bob and slide, then
watch the video (scripts/walking_video.py).

  python scripts/eval_walking.py --run runs/<name>                 # final/ (or best/ if present)
  python scripts/eval_walking.py --config config/experiments/walk_step_to.yaml   # reference only
  python scripts/eval_walking.py --run runs/<name> --friction 0.3 0.5 0.8 1.2 1.5  # per floor

--friction repeats the test at each fixed friction coefficient (floor and robot contacts alike,
walk_friction_range), whatever the run trained on: "works on any floor" is then measured.

--faults adds one real-world problem at a time to an otherwise nominal robot (FAULTS below), then all of
them: what is most likely to go wrong on the hardware. How big each one is, is a guess, except the feet
(0.85 is the loose end of what was measured).

--npz scores the bundle AS THE ROBOT RUNS IT: the deploy code in the loop, tilt from an accelerometer and the
gyro, encoder steps, whole servo units, the robot's joint limits
(src/robustness/robot_loop.py). This is the number that says whether to try it on the robot.

  python scripts/eval_walking.py --run runs/<name> --npz models/<name>.npz --friction 0.3 0.5 0.8 1.2 1.5
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environments.gait_metrics import gait_metrics  # noqa: E402
from src.environments.real_walking_env import make_real_walking_env  # noqa: E402

REC = {"com_y": "walk_com_y", "com_z": "walk_com_z", "roll": "walk_pelvis_roll",
       "waist_roll": "walk_waist_roll", "waist_pitch": "walk_waist_pitch", "torso_rate": "walk_torso_rate",
       "torso_lean": "walk_torso_lean", "torso_lean_rate": "walk_torso_lean_rate",
       "sole_z_R": "walk_sole_z_R", "sole_z_L": "walk_sole_z_L"}


# Nothing wrong: nominal masses, servos and feet, a stiff waist, floor 0.8. (Tiny, not 0, where 0 would drop the
# critic's entry for it: a trained model's observation must keep its size.)
NOMINAL = dict(domain_rand=False, actuator_rand=False, actuator_profile_jitter=0.0, flex_rand_range=[1.0, 1.0],
               flex_damping_rand_range=[1.0, 1.0], residual_baseline_rand=0.0, bias_angvel=0.01,
               waist_flex_rand_range=[10.0, 10.0], servo_zero_rand=1e-9, walk_friction_range=[0.8, 0.8])
FAULTS = {
    "nothing wrong": {},
    "servo zeros off ~2 deg": dict(servo_zero_rand=0.035),
    "soft waist": dict(waist_flex_rand_range=[2.0, 3.0]),
    "loose feet": dict(flex_rand_range=[0.85, 0.9]),
    "weak servos -20%": dict(actuator_rand=True, actuator_rand_range=[0.75, 0.85]),
    "slow servos +30%": dict(eval_lag_scale=1.3),
    "weights +-20%": dict(domain_rand=True, rand_friction_range=[1.0, 1.0]),
    "sensor off": dict(bias_angvel=0.05, eval_imu_tilt_deg=2.5),
    "bumps": dict(push_enabled=True, push_lin_vel=0.05, push_ang_vel=0.15),
}
FAULTS["all at once"] = dict(servo_zero_rand=0.0175, waist_flex_rand_range=[3.0, 50.0], flex_rand_range=[0.85, 1.45], domain_rand=True,
                             actuator_rand=True, actuator_rand_range=[0.8, 1.1], actuator_profile_jitter=0.3, bias_angvel=0.03,
                             eval_imu_tilt_deg=1.5, push_enabled=True, push_lin_vel=0.025, push_ang_vel=0.075,
                             walk_friction_range=[0.4, 1.3])


def crooked_imu(deg, seed):
    """Rotation of an IMU mounted `deg` off level, about a horizontal axis that depends on the seed."""
    a = 2.0 * np.pi * np.random.default_rng(seed).random()
    x, y, t = np.cos(a), np.sin(a), np.radians(deg)
    k = np.array([[0.0, 0.0, y], [0.0, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


def seeded_reset(env, seed):
    """Start held-out episode `seed`, the same whatever ran before it. Twice, because a reset's first
    forward pass still runs on the LAST episode's randomised plant, and that trace grew to 2 cm of
    distance (12/22); the second one follows this episode's own plant."""
    for _ in range(2):
        np.random.seed(seed)
        out = env.reset(seed=seed)
    return out


def run_episodes(cfg, policy, seeds, seconds):
    cfg = dict(cfg)
    tilt, lag = float(cfg.pop("eval_imu_tilt_deg", 0.0)), float(cfg.pop("eval_lag_scale", 1.0))
    with contextlib.redirect_stdout(io.StringIO()):
        # Falls only: a missed step (the v2 training termination) is read from the steps column,
        # so survival means the same thing for every config.
        env = make_real_walking_env(config=dict(cfg, debug_print_every=0, walk_missed_step_terminate=False))
    env.actuator_lag_scale = lag
    if hasattr(policy, "attach"):                   # RobotLoop: the robot's own code and sensors
        policy.attach(env)
    out = []
    for s in seeds:
        if tilt:
            env.set_sensor_offsets(imu_rotation=crooked_imu(tilt, s))
        obs, info = seeded_reset(env, s)
        d = env.env.unwrapped.data
        x0 = float(d.subtree_com[0][0])
        fell = None
        rec = {k: [] for k in REC}
        slide, swings, touch, force = np.zeros(2), [], [], []
        steps = int(round(seconds / env._control_dt))
        for k in range(steps):
            obs, _, term, trunc, info = env.step(policy(obs))
            if env.gait_time_s >= 0.0:
                for name, key in REC.items():
                    rec[name].append(info[key])
                swings.append([info.get(f"walk_{w}_{f}", 0) for w in ("lifted", "swings") for f in "RL"])
                touch.append(info.get("walk_feet_touch", 0.0))
                force.append(info.get("walk_floor_force", np.nan))
                slide += (info["walk_slide_x_m"], info["walk_slide_y_m"])
            if term:
                fell = (k + 1) * env._control_dt
                tail = int(round(1.0 / env._control_dt))     # the fall itself is not the gait
                rec = {name: v[:-tail] for name, v in rec.items()}
                force = force[:-tail]
                swings = swings[:-tail]                      # a foot thrown up by a fall is not a step
                break
            if trunc:
                break
        t_up = fell if fell is not None else seconds
        dx = float(d.subtree_com[0][0]) - x0
        up_n, sw_n = np.split(np.asarray(swings[-1] if swings else [0] * 4), 2)
        lifted = {f"lifted_{f}_pct": 100.0 * float(up_n[i]) / float(sw_n[i]) for i, f in enumerate("RL") if sw_n[i]}
        out.append(dict(seed=s, fell_s=fell, dx_m=dx, speed_mps=dx / max(t_up, 1e-6),
                        steps_R=int(info.get("walk_steps_R", 0)), steps_L=int(info.get("walk_steps_L", 0)),
                        rear_progress_m=float(info.get("walk_rear_progress_m", 0.0)),
                        slide_x_cm_per_30s=float(100 * slide[0] * 30.0 / max(t_up, 1e-6)),
                        slide_y_cm_per_30s=float(100 * slide[1] * 30.0 / max(t_up, 1e-6)),
                        feet_touch_pct=100.0 * float(np.mean(touch)) if touch else 0.0,
                        landing_p99_bw=float(np.percentile(force, 99)) if force else float("nan"),
                        torso_lean_mean_deg=float(np.degrees(np.mean(rec["torso_lean"]))) if rec["torso_lean"] else float("nan"),
                        **gait_metrics(rec, env.ref.period, env._control_dt), **lifted))
    return out


def _load_policy(run, which):
    from src.robustness.policies import SB3Policy
    d = Path(run) / which
    return SB3Policy.load(d / "model.zip", d / "vecnorm.pkl", label=f"{Path(run).name}@{which}")


def _job(job):
    """One chunk of seeds, in a worker process. source: (run, which), ("npz", bundle), or None for zero action."""
    cfg, source, seeds, seconds = job
    import torch
    torch.set_num_threads(1)
    if source is not None and source[0] == "npz":
        from src.robustness.robot_loop import RobotLoop
        return run_episodes(cfg, RobotLoop(source[1]), seeds, seconds)
    zero = np.zeros(17, dtype=np.float32)
    act = (lambda obs: zero) if source is None else _load_policy(*source).act
    return run_episodes(cfg, act, seeds, seconds)


def run_all(jobs, workers):
    """{key: episodes} for {key: (cfg, source, seeds, seconds)}. Every episode is seeded on its
    own, so splitting them over processes changes nothing but the time."""
    chunks = [(k, (c, src, list(part), sec)) for k, (c, src, seeds, sec) in jobs.items()
              for part in np.array_split(seeds, min(len(seeds), max(1, -(-workers // len(jobs))))) if len(part)]
    chunks = [(k, (c, src, [int(x) for x in part], sec)) for k, (c, src, part, sec) in chunks]
    if workers <= 1:
        done = [_job(j) for _, j in chunks]
    else:
        with cf.ProcessPoolExecutor(min(workers, len(chunks))) as pool:
            done = list(pool.map(_job, [j for _, j in chunks]))
    out = {k: [] for k in jobs}
    for (k, _), eps in zip(chunks, done):
        out[k] += eps
    return out


def _mean(eps, key, digits=1):
    v = [e[key] for e in eps if key in e and np.isfinite(e[key])]
    return round(float(np.mean(v)), digits) if v else None


def summary(eps):
    up = np.array([e["fell_s"] is None for e in eps])
    dx = np.array([e["dx_m"] for e in eps])
    return dict(survived=f"{int(up.sum())}/{len(eps)}", survive_rate=float(up.mean()),
                mean_dx_cm=round(100 * float(dx.mean()), 1),
                mean_speed_cm_s=round(100 * float(np.mean([e["speed_mps"] for e in eps])), 2),
                steps_R_per_ep=round(float(np.mean([e["steps_R"] for e in eps])), 2),
                steps_L_per_ep=round(float(np.mean([e["steps_L"] for e in eps])), 2),
                rear_progress_cm=round(100 * float(np.mean([e["rear_progress_m"] for e in eps])), 1),
                **{k: _mean(eps, k) for k in
                   ("lifted_R_pct", "lifted_L_pct", "feet_touch_pct", "air_R_pct", "air_L_pct", "lift_R_cm", "lift_L_cm",
                    "sway_cm", "bob_cm", "pelvis_roll_swing_deg", "torso_lean_swing_deg", "torso_lean_mean_deg", "torso_lean_rate_p95_dps", "landing_p99_bw", "torso_rate_p95_dps",
                    "waist_roll_swing_deg", "waist_pitch_swing_deg", "slide_x_cm_per_30s", "slide_y_cm_per_30s")},
                falls_s=[round(e["fell_s"], 1) for e in eps if e["fell_s"] is not None])


def fault_line(eps):
    s = summary(eps)
    return (f"{s['survived']:>6} | {s['lifted_R_pct'] or 0:3.0f}/{s['lifted_L_pct'] or 0:3.0f} | "
            f"{s['torso_lean_swing_deg'] or 0:3.0f} | {s['landing_p99_bw'] or 0:.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="runs/<name>: its config.yaml and final/ (or --which best)")
    g.add_argument("--config", help="experiment yaml: score the reference alone")
    p.add_argument("--npz", help="with --run: also score this bundle as the robot runs it (its code, sensors and limits)")
    p.add_argument("--which", default="final",
                   help="final, best, or a checkpoint: checkpoints/<timesteps> (checkpoint_every)")
    p.add_argument("--seed", type=int, default=777, help="first held-out seed (training uses others)")
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--friction", type=float, nargs="+",
                   help="repeat at each fixed contact friction coefficient (e.g. 0.3 0.5 0.8 1.2 1.5)")
    p.add_argument("--faults", action="store_true", help="one real-world problem at a time, then all (one line each)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)),
                   help="episodes run in this many processes (same results for any number)")
    p.add_argument("--no-baseline", action="store_true", help="skip the zero-action episodes")
    p.add_argument("--out", help="write the per-episode results here (json)")
    a = p.parse_args()

    if a.run:
        run = Path(a.run)
        cfg = yaml.safe_load(open(run / "config.yaml"))["standing"]
    else:
        from src.training.experiment import load_experiment
        cfg = load_experiment(a.config).task_cfg("standing")
    seeds = list(range(a.seed * 1000, a.seed * 1000 + a.episodes))
    periodic = cfg.get("walk_gait") == "periodic" and not cfg.get("walk_reference")   # no motion under it
    base = "standing still (zero action)" if periodic else "reference alone"
    who = {} if (a.no_baseline and a.run) else {base: None}
    if a.run:
        who[f"{run.name}@{a.which}"] = (str(run), a.which)
    if a.npz:
        from src.robustness.robot_loop import GYRO_BIAS
        who["ON THE ROBOT'S CODE"] = ("npz", a.npz)
        if not a.faults:
            cfg = dict(cfg, bias_angvel=min(float(cfg.get("bias_angvel", 0.0)), GYRO_BIAS))   # what it measured
    if a.faults:
        tests = {t: {**cfg, **NOMINAL, **over} for t, over in FAULTS.items()}
        done = run_all({(t, n): (c, src, seeds, a.seconds) for t, c in tests.items() for n, src in who.items()}, a.workers)
        print("up of all | feet lift R/L % | torso swing deg | landing x weight")
        for t in tests:
            print(f"{t:>24}: " + "   ".join(f"{n}: " + fault_line(done[(t, n)]) for n in who))
        for n in who:
            eps = [e for t in tests for e in done[(t, n)]]
            print(f"TOTAL {n}: {sum(e['fell_s'] is None for e in eps)}/{len(eps)} up")
        if a.out:
            Path(a.out).write_text(json.dumps({t: {n: done[(t, n)] for n in who} for t in tests}, indent=1))
        return
    mus = a.friction or [None]
    jobs = {(mu, name): (cfg if mu is None else dict(cfg, walk_friction_range=[mu, mu]), src, seeds, a.seconds)
            for mu in mus for name, src in who.items()}
    done = run_all(jobs, a.workers)

    every = {}
    for mu in mus:
        if mu is not None:
            print(f"--- friction {mu}")
        results = {name: done[(mu, name)] for name in who}
        for name, eps in results.items():
            print(f"{name:>32}: {json.dumps(summary(eps))}")
        if len(results) == 2 and not periodic and not a.npz:
            ref, got = list(results.values())
            both = [(r["fell_s"] is None, q["fell_s"] is None) for r, q in zip(ref, got)]
            print(f"paired: policy kept up {sum(q and not r for r, q in both)} episodes the reference "
                  f"lost, lost {sum(r and not q for r, q in both)} it kept; distance policy - reference "
                  f"{100 * np.mean([q['dx_m'] - r['dx_m'] for r, q in zip(ref, got)]):+.1f} cm")
        every["as trained" if mu is None else f"friction {mu}"] = results
    if periodic:
        print("Standing still survives, so staying up is not success here: read lifted, sway, bob and "
              "slide, then watch scripts/walking_video.py.")
    if a.out:
        Path(a.out).write_text(json.dumps(every if a.friction else every["as trained"], indent=1))


if __name__ == "__main__":
    main()
