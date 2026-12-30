#!/usr/bin/env python3
"""humanoid_real_cad_loose_legs.xml = humanoid_real_cad_true_legs.xml with hip-roll servos that are not rigid.

    python scripts/model/make_loose_legs.py            # writes models/humanoid_real_cad_loose_legs.xml

WHY (12/30/2026). The real robot's feet do not lift: its hips swing 6-8 deg as told, but the body rocks ~1 deg from side to side
where the rigid model rocks 6. The user can turn the legs a little by hand without the servo horn moving (gear play). Play of
+-1-2 deg and a bend of 8-12 N m/rad in series with each hip-roll servo give the model the robot's numbers: hips 6-7 deg, 77 ms
late, sagging 2-2.9 deg, rocking 0.4-1.5 deg, the old step lifting 0 mm. Play alone does not, and only the hip roll was
compared with the robot, so only the hip roll has it.

Order: servo joint (what the encoder reads), then loose_play_*, then loose_bend_*, all about the servo's own axis. The env draws the
play and the bend anew every episode (hip_play_deg, hip_bend_nm).

The home keyframe gets a 0 for each new joint. Without that MuJoCo (3.8) says nothing, pads the end with zeros and every joint after
the right hip roll starts in another joint's pose."""
import argparse
import math
import re
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]
HIP_ROLL = {"R": "Revolute 18", "L": "Revolute 24"}
PLAY_DEG, BEND_NM = 1.5, 10.0           # N m/rad
BEND_DAMPING = 0.02                     # s: damping = this x stiffness


def loosen(xml: str, play_deg: float = PLAY_DEG, bend_nm: float = BEND_NM) -> str:
    r = math.radians(play_deg)
    for side, name in HIP_ROLL.items():
        found = re.findall(rf'<joint name="{name}"[^>]*?/>', xml)
        joint = [j for j in found if "axis=" in j]
        if len(joint) != 1:
            raise ValueError(f"{name}: expected one hinge, found {len(joint)}")
        pos, axis = (re.search(rf' {k}="([^"]*)"', joint[0])[1] for k in ("pos", "axis"))
        at = f'pos="{pos}" axis="{axis}"'
        pad = "\n" + " " * 8
        xml = xml.replace(joint[0], joint[0]
                          + f'{pad}<joint name="loose_play_{side}" {at} limited="true" range="{-r:.5f} {r:.5f}" '
                            'solreflimit="0.01 1" solimplimit="0.95 0.99 0.001" stiffness="0.05" damping="0.01" '
                            'armature="0.0005" actuatorfrcrange="-100 100" />'
                          + f'{pad}<joint name="loose_bend_{side}" {at} range="-0.6 0.6" stiffness="{bend_nm:g}" '
                            f'damping="{BEND_DAMPING * bend_nm:g}" armature="0.0005" actuatorfrcrange="-100 100" />', 1)
    return xml


def widen_home(xml: str, src: Path) -> str:
    """The home keyframe with a zero for each new joint, right after its hip roll."""
    model = mujoco.MjModel.from_xml_path(str(src))
    after = [int(model.joint(name).qposadr[0]) for name in HIP_ROLL.values()]
    key = re.search(r'(<key name="home" qpos=")([^"]*)(")', xml)
    q = key[2].split()
    if len(q) != model.nq:
        raise ValueError(f"home has {len(q)} values, {src.name} has {model.nq} coordinates")
    q = [x for i, v in enumerate(q) for x in ([v, "0", "0"] if i in after else [v])]
    return xml.replace(key[0], key[1] + " ".join(q) + key[3], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(ROOT / "models" / "humanoid_real_cad_true_legs.xml"))
    ap.add_argument("--out", default=str(ROOT / "models" / "humanoid_real_cad_loose_legs.xml"))
    a = ap.parse_args()
    src = Path(a.src)
    Path(a.out).write_text(widen_home(loosen(src.read_text(encoding="utf-8")), src), encoding="utf-8", newline="\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
