#!/usr/bin/env python3
"""Film a real-robot walking policy, in real time, from the side and from the front.

The user judges gaits on video: every gait so far kept its balance and was rejected for how it
looked (torso throws, sliding feet, sway, bobbing). The FRONT camera does not follow the robot
sideways or up and down, so sway and bob are visible against the frame; the SIDE camera follows
it forward over a 10 cm floor grid, so a sliding foot shows. Under them, a strip per foot: the
scheduled swing (grey) and when the whole sole was really off the floor (green).

  python scripts/walking_video.py --run runs/<name>                              # final/
  python scripts/walking_video.py --run runs/<name> --which checkpoints/10000000 --friction 0.3
  python scripts/walking_video.py --config config/experiments/walk_periodic.yaml # zero action

Writes <run>/walk_<which>_mu<friction>_s<seed>.mp4 (or --out) and prints the same gait numbers as
scripts/eval_walking.py for the episode filmed. If the robot falls, the clip ends 1 s later.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_walking import REC, _load_policy, seeded_reset  # noqa: E402
from src.environments.gait_metrics import AIR_M, gait_metrics  # noqa: E402
from src.environments.real_walking_env import make_real_walking_env  # noqa: E402

W, H, STRIP_S = 640, 480, 3.0


def cameras(com):
    import mujoco
    cams = []
    for azimuth in (90.0, 180.0):                    # looking along +y (its right side), and at its face
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.distance, c.elevation, c.azimuth = 1.35, -6.0, azimuth
        c.lookat[:] = (com[0], com[1], 0.36)
        cams.append(c)
    return cams


def draw_grid(scene, x0, y0, half=0.8, step=0.1):
    """Lines on the floor every 10 cm (every 50 cm darker), fixed in the world."""
    import mujoco
    for axis, c in ((0, x0), (1, y0)):
        for i in range(int(np.ceil((c - half) / step)), int((c + half) / step) + 1):
            if scene.ngeom >= scene.maxgeom:
                return
            pos = np.array([x0, y0, 0.0003])
            pos[axis] = i * step
            size = np.array([half, half, 0.0002])
            size[axis] = 0.002 if i % 5 == 0 else 0.001
            shade = 0.25 if i % 5 == 0 else 0.5
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, size, pos,
                                np.eye(3).ravel(), np.array([shade, shade, shade, 1.0], np.float32))
            scene.ngeom += 1


def draw_strip(img, sched, air, dt):
    """The last STRIP_S seconds of both feet, newest at the right."""
    from src.robustness.video import _text
    n = int(STRIP_S / dt)
    y0, x0, w = H + 8, 60, img.shape[1] - 80
    for i, foot in enumerate("RL"):
        y = y0 + 26 * i
        _text(img, foot, (30, y + 16), 0.55, (235, 235, 235))
        for k, (s, a) in enumerate(zip(sched[-n:], air[-n:])):
            xa, xb = x0 + k * w // n, x0 + (k + 1) * w // n
            img[y:y + 20, xa:xb] = (110, 110, 110) if s[i] else (40, 42, 46)
            if a[i]:
                img[y + 5:y + 15, xa:xb] = (90, 210, 110)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--config", help="experiment yaml: film the zero action (the reference gait, or standing)")
    p.add_argument("--which", default="final", help="final, or checkpoints/<timesteps>")
    p.add_argument("--friction", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=777000, help="777000+i is eval_walking.py's episode i")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--fps", type=int, default=20, help="up to 40 (every control step); always real time")
    p.add_argument("--out")
    a = p.parse_args()

    if a.run:
        cfg = yaml.safe_load(open(Path(a.run) / "config.yaml", encoding="utf-8"))["standing"]
        pol = _load_policy(a.run, a.which)
        act, label = pol.act, pol.label
    else:
        from src.training.experiment import load_experiment
        cfg = load_experiment(a.config).task_cfg("standing")
        act, label = (lambda obs: np.zeros(17, dtype=np.float32)), f"{Path(a.config).stem}, zero action"
    out = Path(a.out) if a.out else (Path(a.run) if a.run else ROOT / "runs" / Path(a.config).stem) / \
        f"walk_{a.which.replace('/', '_')}_mu{a.friction:g}_s{a.seed}"

    import mujoco
    from src.robustness.video import _text, gl_available, open_writer
    ok, why = gl_available()
    if not ok:
        raise SystemExit(f"no GL context to render with: {why}")
    with contextlib.redirect_stdout(io.StringIO()):
        env = make_real_walking_env(config=dict(cfg, debug_print_every=0, walk_missed_step_terminate=False,
                                                walk_friction_range=[a.friction, a.friction]))
    obs, info = seeded_reset(env, a.seed)
    m, d, dt = env.env.unwrapped.model, env.env.unwrapped.data, env._control_dt
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    every = max(1, int(round(1.0 / (a.fps * dt))))
    writer, path = open_writer(out, 1.0 / (every * dt), 2 * W, H + 68)
    if writer is None:
        raise SystemExit("no video encoder works here (cv2.VideoWriter)")
    cams = cameras(d.subtree_com[1])
    rec, sched, air, fell, x0 = {k: [] for k in REC}, [], [], None, float(d.subtree_com[1][0])
    with contextlib.closing(mujoco.Renderer(m, height=H, width=W)) as renderer:
        for k in range(int(round(a.seconds / dt))):
            obs, _, term, _, info = env.step(act(obs))
            if fell is None and env.gait_time_s >= 0.0:
                for name, key in REC.items():
                    rec[name].append(info[key])
            z = np.array([info["walk_sole_z_R"], info["walk_sole_z_L"]])
            sched.append(env.swing() > 0.0 if hasattr(env, "swing") else
                         np.asarray(env.reference(env.gait_time_s)[1]) > AIR_M)
            air.append(z > AIR_M)
            if term and fell is None:
                fell = k
            if k % every == 0:
                img = np.zeros((H + 68, 2 * W, 3), np.uint8)
                for i, c in enumerate(cams):
                    c.lookat[0] = float(d.subtree_com[1][0])           # forward only: sway and bob stay visible
                    renderer.update_scene(d, camera=c)
                    draw_grid(renderer.scene, c.lookat[0], cams[0].lookat[1])
                    img[:H, i * W:(i + 1) * W] = renderer.render()
                _text(img, f"{label}   friction {a.friction:g}   {(k + 1) * dt:4.1f} s   "
                           f"{100 * (float(d.subtree_com[1][0]) - x0):+.0f} cm" + ("   FELL" if fell is not None else ""),
                      (12, 24), 0.55, (235, 235, 235), outline=True)
                draw_strip(img, sched, air, dt)
                writer.write(img[:, :, ::-1])
            if fell is not None and k - fell > 1.0 / dt:
                break
    writer.release()
    if fell is not None:
        tail = int(round(1.0 / dt))
        rec = {k: v[:-tail] for k, v in rec.items()}
    print(json.dumps({"fell_s": None if fell is None else round((fell + 1) * dt, 2),
                      **{k: round(v, 1) if np.isfinite(v) else None for k, v in gait_metrics(rec, env.ref.period, dt).items()}}))
    print(path)


if __name__ == "__main__":
    main()
