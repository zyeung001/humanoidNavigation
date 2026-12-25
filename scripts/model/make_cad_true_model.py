#!/usr/bin/env python3
"""Generate the sim body that faces the way the real robot does, with the limits the CAD allows.

WHY (12/24/2026). The user confirmed on the robot: the chest opening is at the BACK, and a thigh swings
past horizontal away from it but only ~40 deg towards it. In the CAD the opening is at +x, so the
CAD's front is -x and its +y leg is the RIGHT one (its part names say so too). Every MJCF so far called
the CAD's +x the front. The legs hid it (they look the same turned by 180 deg), but:
  * the legs and arms disagreed: the right leg and the LEFT arm were on the same side;
  * hip pitch and waist pitch had their long and short directions swapped;
  * the chest was drawn, and weighed, backwards.

WHAT IT DOES to scripts/debug/make_flex_model.py's output:
  1. turns every printed part and servo by 180 deg about the pelvis centre. The turn is baked into the
     geometry: at rest all body frames still point +x forward, so gravity, gyro and heading code is
     unaffected. The electronics do not turn: they were placed by hand, in robot coordinates.
  2. gives each leg chain the other's names (and puts the right leg first), the arms keep theirs.
  3. flips the axis of the joints that bend forward/back or sideways at the waist, so that every
     ACTION INDEX STILL MOVES THE ROBOT THE WAY config/joint_servo_map.yaml's hardware-checked
     signs say (tests/test_cad_true_body.py compares it with the old model joint by joint).
  4. ranges = where the CAD parts collide (sweep of the real shapes, one joint at a time, against its own limb and the
     body) less MARGIN_DEG, cut to what the servo's encoder can hold around its measured centre.
  5. drops one false self-contact (thigh against hip block) the simplified collision shapes cause.
  6. draws the real foot; its mass is added on top (the shins keep theirs).
  7. draws the waist-roll bracket with the part that bends (visual geoms only).

CHECK (12/24). Lean limits measured on the robot (10/24, 16 cm feet): 12 deg forward, 9 back. From the COM over
the soles: 12.1 / 10.5 here (COM 5.8 mm behind their middle), 10.5 / 11.3 before (2.8 mm ahead of it).

  python scripts/model/make_cad_true_model.py
    -> models/humanoid_real_cad_inward.xml   the inward foot (hardware/inward_foot), for walking
       models/humanoid_real_cad_centred.xml  the feet on the robot today, to compare with hardware
       config/joint_servo_map_cad.yaml       joint_servo_map.yaml with these limits

THE ROBOT'S SERVOS STILL HOLD THE OLD, NARROWER LIMITS (EEPROM, scripts/deploy/fix_leg_limits.py). A policy
trained with this map must not be deployed until those are widened too, on the robot, with care.
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.debug.make_flex_model import ZETA_PER_K, build  # noqa: E402

MAP_IN = ROOT / "config/joint_servo_map.yaml"
MAP_OUT = ROOT / "config/joint_servo_map_cad.yaml"
CENTRE = np.array([0.560728, 0.059613])              # pelvis centre, base frame
ELECTRONICS = {"battery", "breadboard", "pi", "dcdc", "motor_ctrl", "terminal"}
MARGIN_DEG = 3.0
SERVO_UNITS = (10, 1013)                              # encoder 0..1023, kept off its ends
# the two leg chains trade names; everything else keeps its own
SWAP = {"0003_9": "0003_1", "0003_11": "0003_3", "0003_4": "0003_10", "0003_2": "0003_5", "foot_R": "foot_L",
        "Revolute 18": "Revolute 24", "Revolute 26": "Revolute 28", "Revolute 23": "Revolute 25",
        "Revolute 21": "Revolute 27", "ankle_flex_R": "ankle_flex_L"}
SWAP.update({v: k for k, v in list(SWAP.items())})
# joints whose axis is flipped back after the turn (hip pitch, knee, waist roll + its flex, waist pitch,
# shoulder pitch, elbow); hip roll, the yaws and shoulder roll come out right by themselves
FLIP = {"Revolute 23", "Revolute 25", "Revolute 21", "Revolute 27", "Revolute 22", "waist_flex_roll_j",
        "Revolute 20", "Revolute 2", "Revolute 4", "Revolute 1", "Revolute 3"}
# first collision, deg from straight, by action index and in its own sign (12/24, CAD shapes, 2 deg steps)
COLLISION_DEG = {0: (-150, 16), 1: (-62, 98), 2: (-42, 122), 3: (-132, 132),
                 4: (-150, 16), 5: (-98, 62), 6: (-42, 122), 7: (-132, 132),
                 8: (-48, 50), 9: (-104, 28), 10: (-112, 110),
                 11: (-126, 126), 12: (-110, 10), 13: (-36, 100),
                 14: (-126, 126), 15: (-10, 110), 16: (-100, 36)}
FEET = {"inward": dict(sole_in=0.031, mass=0.075, mesh="inward_foot"),      # 70.6 cm3; 60-90 g by infill
        "centred": dict(sole_in=0.0, mass=0.070, mesh=None)}                # 64 cm3


def vec(s):
    return np.array(s.split(), float)


def fmt(v):
    return " ".join(f"{x:.6f}".rstrip("0").rstrip(".") if abs(x) > 5e-7 else "0" for x in v)


def turn_quat(q):
    """180 deg about z, then q."""
    w, x, y, z = q
    return np.array([-z, -y, x, w])


def limits(servo_map):
    """{idx: (lo, hi) rad}: CAD collisions less the margin, inside the encoder's range."""
    out = {}
    for j in servo_map["joints"]:
        i, c, upr = int(j["idx"]), float(j["center"]), float(servo_map["units_per_rad"])
        a, b = sorted((u - c) * j["sign"] / upr for u in SERVO_UNITS)
        lo, hi = np.radians(np.array(COLLISION_DEG[i]) + [MARGIN_DEG, -MARGIN_DEG])
        out[i] = (max(lo, a), min(hi, b))
    return out


def turn(body, top):
    """Turn one body's contents by 180 deg about z (about the pelvis centre for the pelvis's own)."""
    def pos(e):
        p = vec(e.get("pos", "0 0 0"))
        p[:2] = 2 * CENTRE - p[:2] if top else -p[:2]
        e.set("pos", fmt(p))

    for e in body:
        if e.tag == "body":
            if e.get("name") in ELECTRONICS:
                if not top:                           # its parent's frame moved: hold it where it was
                    e.set("held", "1")
                continue
            pos(e)
            turn(e, False)
        elif e.tag == "joint" and e.get("type") != "free":
            pos(e)
            a = vec(e.get("axis")) * [-1, -1, 1]
            e.set("axis", fmt(-a if e.get("name") in FLIP else a))
        elif e.tag in ("geom", "inertial"):
            pos(e)
            if e.get("fullinertia"):
                e.set("fullinertia", " ".join(f"{x:.4e}" for x in vec(e.get("fullinertia")) * [1, 1, 1, 1, -1, -1]))
            else:
                e.set("quat", fmt(turn_quat(vec(e.get("quat", "1 0 0 0")))))


def origins(root):
    """Body name -> frame origin at rest (all frames are axis-aligned there)."""
    out = {}

    def walk(b, p):
        p = p + vec(b.get("pos", "0 0 0"))
        out[b.get("name")] = p
        for c in b.findall("body"):
            walk(c, p)
    for b in root.find("worldbody").findall("body"):
        walk(b, np.zeros(3))
    return out


def make(foot="inward", k=7.0, servo_map=None):
    f = FEET[foot]
    servo_map = servo_map or yaml.safe_load(MAP_IN.read_text(encoding="utf-8"))
    root = ET.fromstring(build(k, k * ZETA_PER_K, sole_in=f["sole_in"]))
    base = root.find("worldbody/body")
    before = origins(root)
    turn(base, True)
    for e in base.iter():
        if e.tag in ("body", "joint") and e.get("name") in SWAP:
            e.set("name", SWAP[e.get("name")])
    kids = list(base)                                 # right leg first: qpos order is the action order
    r, le = (next(i for i, e in enumerate(kids) if e.get("name") == n) for n in ("0003_9", "0003_1"))
    kids[r], kids[le] = kids[le], kids[r]
    base[:] = kids
    after, parent = origins(root), {c.get("name"): p.get("name") for p in base.iter("body") for c in p.findall("body")}
    for e in base.iter("body"):
        if e.attrib.pop("held", None):
            e.set("pos", fmt(before[e.get("name")] - after[parent[e.get("name")]]))

    lim = limits(servo_map)
    act = root.find("actuator").findall("position")
    for j in servo_map["joints"]:
        lo, hi = lim[int(j["idx"])]
        rng = f"{lo:.4f} {hi:.4f}"
        next(e for e in base.iter("joint") if e.get("name") == j["mjcf"]).set("range", rng)
        next(e for e in act if e.get("joint") == j["mjcf"]).set("ctrlrange", rng)

    # The boxes and capsules of the thigh and the hip-roll block touch from 68 deg of hip pitch; the real
    # parts first touch at 122, which the range already stops.
    for a, b in (("0003_9", "0003_4"), ("0003_1", "0003_10")):
        ET.SubElement(root.find("contact"), "exclude", body1=a, body2=b)

    if f["mesh"]:
        ET.SubElement(root.find("asset"), "mesh", name=f["mesh"], file=f"{f['mesh']}.stl", scale="0.001 0.001 0.001")
    for side in "RL":
        b = next(e for e in base.iter("body") if e.get("name") == f"foot_{side}")
        inertial = b.find("inertial")
        scale = f["mass"] / float(inertial.get("mass"))
        inertial.set("mass", f"{f['mass']:g}")
        inertial.set("diaginertia", " ".join(f"{x:.6e}" for x in vec(inertial.get("diaginertia")) * scale))
        box, vis = (next(g for g in b.findall("geom") if g.get("class") == c) for c in ("collision", "visual"))
        if f["mesh"]:                                 # STL: shin centre on the floor, +x to the other foot
            half = 0.0025
            p = vec(box.get("pos")) + [0, -f["sole_in"] if side == "R" else f["sole_in"], -half]
            s = np.sqrt(0.5)
            vis.attrib.update(mesh=f["mesh"], pos=fmt(p), quat=fmt([s, 0, 0, s] if side == "R" else [s, 0, 0, -s]))
        else:                                         # the CAD foot drawn there is the old 80 x 80 one
            b.remove(vis)
            ET.SubElement(b, "geom", {"class": "visual", "type": "box", "pos": box.get("pos"),
                                      "quat": box.get("quat"), "size": box.get("size")})
    # The waist spring turns about the roll servo's own axis, so draw the bracket that servo turns on the bending side:
    # bending then looks like the joint turning. Drawn below it, the next servo slid out of its bracket in every video.
    below, bends = (next(e for e in base.iter("body") if e.get("name") == n) for n in ("0003_6", "waist_flex_roll"))
    for g in [g for g in below.findall("geom") if g.get("class") == "visual"]:
        below.remove(g)
        bends.append(g)
    ET.indent(root, "  ")
    note = ("<!-- GENERATED by scripts/model/make_cad_true_model.py: do not edit. Faces the way the robot does "
            f"(chest opening at the back), CAD collision limits, {foot} feet. -->\n")
    return note + ET.tostring(root, encoding="unicode") + "\n"


def make_map():
    """joint_servo_map.yaml with the new limits, line by line so its hardware notes survive."""
    text = MAP_IN.read_text(encoding="utf-8")
    m = yaml.safe_load(text)
    lim = limits(m)
    for j in m["joints"]:
        lo, hi = lim[int(j["idx"])]
        u = sorted(int(np.trunc(x * j["sign"] * m["units_per_rad"])) + int(j["center"]) for x in (lo, hi))
        pat = rf"(- \{{idx: {j['idx']},.*?sim_range: )\[[^\]]*\](.*?servo_limit: )\[[^\]]*\]([^\n]*?\}})[^\n]*"
        text, n = re.subn(pat, rf"\g<1>[{lo:.4f}, {hi:.4f}]\g<2>[{u[0]}, {u[1]}]\g<3>", text)
        assert n == 1, j["dof"]
    head = ("# GENERATED by scripts/model/make_cad_true_model.py from joint_servo_map.yaml: only sim_range and\n"
            "# servo_limit differ (first CAD collision less 3 deg, not the old software limits).\n"
            "# SIM ONLY: the servos' EEPROM still has the old limits. Do not deploy with this map before they match.\n#\n")
    return head + text


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--k", type=float, default=7.0, help="foot-hinge stiffness per leg, N*m/rad")
    a = p.parse_args()
    for foot in FEET:
        out = ROOT / f"models/humanoid_real_cad_{foot}.xml"
        out.write_text(make(foot, a.k), encoding="utf-8", newline="\n")
        print("wrote", out)
    MAP_OUT.write_text(make_map(), encoding="utf-8", newline="\n")
    print("wrote", MAP_OUT)


if __name__ == "__main__":
    main()
