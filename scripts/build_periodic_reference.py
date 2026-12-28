#!/usr/bin/env python3
"""Fit a found one-cycle motion to the periodic env's clock -> a `walk_reference` for `walk_gait: periodic`.

The input .npz holds one cycle of raw joint commands at 40 Hz: q (T, 17) and period_s. The servos lag the command
by ~0.2 s, so a motion drawn on the clock lifts each foot AFTER its swing window and the reward calls
it a missed swing. This replays the motion in the experiment's env (nominal plant, no scenario) at
every whole-step time shift, keeps the one whose lifts land in their windows, and stores the sole
heights and distance per cycle it really makes. Commands are clipped to the servo limits.
With --plants N each shift is judged on N episodes (one is luck when the config varies the waist spring):
the best mean, a fall counting as nothing.

  python scripts/build_periodic_reference.py --config config/experiments/walk_inward_sole.yaml \
      --motion found.npz --out config/gaits/inward_step_v1.npz
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environments.real_walking_env import GaitReference, make_real_walking_env  # noqa: E402
from src.training.experiment import load_experiment  # noqa: E402

NOMINAL = dict(debug_print_every=0, obs_noise=False, domain_rand=False, actuator_rand=False, residual_baseline_rand=0.0,
               flex_rand_range=None, flex_damping_rand_range=None, actuator_profile_jitter=0.0,
               walk_stand_s=0.5, walk_friction_range=[1.0, 1.0], walk_missed_step_terminate=False)
CYCLES = 7


def replay(env, ref, seed=0):
    """(share of clearance inside the swing windows, sole heights over the last cycles, m per cycle, fell)."""
    env.ref = ref
    np.random.seed(seed)
    env.reset(seed=seed)
    env._phase0 = 0.0
    n, z, x, sw = len(ref.t), [], [], []
    for _ in range(int(round(0.5 / env._control_dt)) + CYCLES * n):
        _, _, term, _, _ = env.step(np.zeros(17, np.float32))
        if env.gait_time_s >= 2 * ref.period:
            z.append(np.clip(env.sole_heights(), 0.0, 0.015))
            sw.append(env.swing())
            x.append(float(env.env.unwrapped.data.subtree_com[1][0]))
        if term:
            return 0.0, None, 0.0, True
    z, sw, k = np.array(z), np.array(sw), (len(z) // n) * n
    inside = (z * (sw > 0)).sum(0) - 0.5 * (z * (sw == 0)).sum(0)      # both feet must be on time
    return float(inside.min()), z[:k].reshape(-1, n, 2).mean(0), (x[k - 1] - x[0]) / (k - 1) * n, False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--motion", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--plants", type=int, default=1, help="episodes per time shift")
    a = p.parse_args()
    m = np.load(a.motion)
    period, q = float(m["period_s"]), np.asarray(m["q"], np.float32)
    cfg = load_experiment(a.config).task_cfg("standing")
    cfg.update(NOMINAL, walk_reference=None, walk_period_s=period)
    with contextlib.redirect_stdout(io.StringIO()):
        env = make_real_walking_env(config=cfg)
    env._has_motion = True
    q = np.clip(q, env._cmd_lo, env._cmd_hi)
    t = np.round(np.arange(len(q)) * env._control_dt, 6)
    best = None
    for lead in range(0, int(0.45 / env._control_dt) + 1):
        ref = GaitReference(t, np.roll(q, -lead, axis=0), np.zeros((len(t), 2)), period, 0.0)
        rs = [replay(env, ref, seed) for seed in range(a.plants)]
        up = [r for r in rs if not r[3]]
        print(f"  lead {1000 * lead * env._control_dt:4.0f} ms: in-window clearance {1000 * np.mean([r[0] for r in rs]):7.1f}"
              f"{f'  fell {a.plants - len(up)}/{a.plants}' if len(up) < a.plants else ''}")
        if up:
            r = (float(np.mean([r[0] for r in rs])), np.mean([r[1] for r in up], axis=0), float(np.mean([r[2] for r in up])), False)
            if best is None or r[0] > best[1][0]:
                best = (lead, r)
    if best is None:
        raise SystemExit("the motion falls at every shift")
    lead, (_, z, advance, _) = best
    q = np.roll(q, -lead, axis=0)
    np.savez(a.out, t=t, q=q, foot_z=z.astype(np.float32), period_s=period, advance_m=max(advance, 0.0))
    print(f"wrote {a.out}: {period:g} s cycle, {1000 * lead * env._control_dt:.0f} ms ahead of the clock, soles up to "
          f"{(1000 * z.max(0)).round(1)} mm (R, L), {100 * advance:.1f} cm per cycle, waist roll {np.degrees(np.ptp(q[:, 8])):.0f} deg")


if __name__ == "__main__":
    main()
