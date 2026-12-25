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


def seeded_reset(env, seed):
    """Start held-out episode `seed`, the same whatever ran before it. Twice, because a reset's first
    forward pass still runs on the LAST episode's randomised plant, and that trace grew to 2 cm of
    distance (12/22); the second one follows this episode's own plant."""
    for _ in range(2):
        np.random.seed(seed)
        out = env.reset(seed=seed)
    return out


def run_episodes(cfg, policy, seeds, seconds):
    with contextlib.redirect_stdout(io.StringIO()):
        # Falls only: a missed step (the v2 training termination) is read from the steps column,
        # so survival means the same thing for every config.
        env = make_real_walking_env(config=dict(cfg, debug_print_every=0, walk_missed_step_terminate=False))
    out = []
    for s in seeds:
        obs, info = seeded_reset(env, s)
        d = env.env.unwrapped.data
        x0 = float(d.subtree_com[0][0])
        fell = None
        rec = {k: [] for k in REC}
        slide, swings, touch = np.zeros(2), [], []
        steps = int(round(seconds / env._control_dt))
        for k in range(steps):
            obs, _, term, trunc, info = env.step(policy(obs))
            if env.gait_time_s >= 0.0:
                for name, key in REC.items():
                    rec[name].append(info[key])
                swings.append([info.get(f"walk_{w}_{f}", 0) for w in ("lifted", "swings") for f in "RL"])
                touch.append(info.get("walk_feet_touch", 0.0))
                slide += (info["walk_slide_x_m"], info["walk_slide_y_m"])
            if term:
                fell = (k + 1) * env._control_dt
                tail = int(round(1.0 / env._control_dt))     # the fall itself is not the gait
                rec = {name: v[:-tail] for name, v in rec.items()}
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
                        **gait_metrics(rec, env.ref.period, env._control_dt), **lifted))
    return out


def _load_policy(run, which):
    from src.robustness.policies import SB3Policy
    d = Path(run) / which
    return SB3Policy.load(d / "model.zip", d / "vecnorm.pkl", label=f"{Path(run).name}@{which}")


def _job(job):
    """One chunk of seeds, in a worker process. source: (run, which), or None for zero action."""
    cfg, source, seeds, seconds = job
    import torch
    torch.set_num_threads(1)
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
                    "sway_cm", "bob_cm", "pelvis_roll_swing_deg", "torso_lean_swing_deg", "torso_lean_rate_p95_dps", "torso_rate_p95_dps",
                    "waist_roll_swing_deg", "waist_pitch_swing_deg", "slide_x_cm_per_30s", "slide_y_cm_per_30s")},
                falls_s=[round(e["fell_s"], 1) for e in eps if e["fell_s"] is not None])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="runs/<name>: its config.yaml and final/ (or --which best)")
    g.add_argument("--config", help="experiment yaml: score the reference alone")
    p.add_argument("--which", default="final",
                   help="final, best, or a checkpoint: checkpoints/<timesteps> (checkpoint_every)")
    p.add_argument("--seed", type=int, default=777, help="first held-out seed (training uses others)")
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--friction", type=float, nargs="+",
                   help="repeat at each fixed contact friction coefficient (e.g. 0.3 0.5 0.8 1.2 1.5)")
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
        if len(results) == 2 and not periodic:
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
