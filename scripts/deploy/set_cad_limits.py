#!/usr/bin/env python3
# set_cad_limits.py  --  RUN ON THE PI
"""Give the 11 leg and waist servos the limits the 3D model allows, in the servos AND in the servo map.

  python3 scripts/deploy/set_cad_limits.py                    # shows what would change, writes nothing
  python3 scripts/deploy/set_cad_limits.py --write            # torque off, back up, write, read back, update the map
  python3 scripts/deploy/set_cad_limits.py --restore FILE     # put a backup back (servos and map)

WHY (12/28/2026). The old limits were +-30 deg placeholders from June, and the knees stopped at straight. The
walk bends the knees 20 deg backward. The user confirmed on the robot that the knees have no stop there.
LIMITS_DEG is where the CAD parts first touch, less 3 deg, moving one joint at a time
(scripts/model/make_cad_true_model.py). It does not know about cables, or about two joints moving at once.

BOTH TOGETHER, or a command is cut short without a word: a servo clips to its own (EEPROM) limits and reports
nothing. So the map is written only after every servo has read back right. Some limits get NARROWER (a hip rolls
13 deg inward, not 30: the feet meet), and a servo standing outside its new range is refused.

THE ARMS ARE LEFT ALONE: the shoulder rolls' direction is unverified (sign_verified: false) and their CAD limits
are one-sided, so a wrong sign would drive an arm into the body; the elbows were bench-confirmed to stop at
straight (6/22); and deploy_arm_reach.py scales its policy by the arm limits.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_real_map import DEFAULT_MAP  # noqa: E402

LIMITS_DEG = {"R_hip_roll": (-147, 13), "R_hip_yaw": (-59, 95), "R_hip_pitch": (-39, 119), "R_knee": (-129, 129),
              "L_hip_roll": (-147, 13), "L_hip_yaw": (-95, 59), "L_hip_pitch": (-39, 119), "L_knee": (-129, 129),
              "waist_roll": (-45, 47), "waist_pitch": (-101, 25), "waist_yaw": (-109, 107)}
UNITS = (10, 1013)              # the encoder's 0..1023, kept off its ends
REG_LOCK, REG_ANGLE_LIMIT = 0x30, 0x09
BACKUPS = Path(__file__).resolve().parents[2] / "config" / "calibration"


def new_limits(m: dict) -> dict:
    """{servo id: (dof, (lo, hi) units, (lo, hi) sim rad)} from the map's own measured centres and signs."""
    out, upr = {}, float(m["units_per_rad"])
    for j in m["joints"]:
        if j["dof"] not in LIMITS_DEG:
            continue
        if not j["sign_verified"]:
            raise ValueError(f"{j['dof']}: its direction is not verified; one-sided limits could be mirrored")
        c = int(j["center"])
        a, b = sorted((u - c) * j["sign"] / upr for u in UNITS)
        lo, hi = np.radians(LIMITS_DEG[j["dof"]])
        lo, hi = max(lo, a), min(hi, b)
        units = tuple(sorted(int(np.trunc(x * j["sign"] * upr)) + c for x in (lo, hi)))
        out[int(j["servo_id"])] = (j["dof"], units, (float(lo), float(hi)))
    if len(out) != len(LIMITS_DEG):
        raise ValueError(f"the map has only {len(out)} of the {len(LIMITS_DEG)} leg and waist joints")
    return out


def map_text(text: str, new: dict) -> str:
    """The map file with those limits; everything else in it, notes included, stays."""
    for sid, (dof, u, r) in new.items():
        pat = rf'(- \{{idx: \d+,[^\n]*?dof: "{dof}"[^\n]*?sim_range: )\[[^\]]*\]([^\n]*?servo_limit: )\[[^\]]*\]'
        text, n = re.subn(pat, rf"\g<1>[{r[0]:.4f}, {r[1]:.4f}]\g<2>[{u[0]}, {u[1]}]", text)
        if n != 1:
            raise ValueError(f"{dof} (servo {sid}): found {n} lines for it in the map")
    return text


def write_limits(bus, sid: int, lo: int, hi: int) -> bool:
    bus.write_reg(sid, REG_LOCK, 0)
    time.sleep(0.01)
    bus.write_reg(sid, REG_ANGLE_LIMIT, [lo >> 8, lo & 0xFF, hi >> 8, hi & 0xFF])
    time.sleep(0.02)
    bus.write_reg(sid, REG_LOCK, 1)
    time.sleep(0.02)
    return bus.read_angle_limits(sid) == (lo, hi)


def save_text(path: Path, text: str):
    """All of the new file or none of it: a half-written map would strand the robot."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def main(argv=None, bus=None):
    p = argparse.ArgumentParser(description="Leg and waist servo limits from the 3D model")
    p.add_argument("--map", default=str(DEFAULT_MAP))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="write them. Without this nothing is changed")
    g.add_argument("--restore", metavar="FILE", help="put back a backup that --write made")
    a = p.parse_args(argv)
    path = Path(a.map)
    text = path.read_text(encoding="utf-8")
    m = yaml.safe_load(text)
    dofs = {int(j["servo_id"]): j["dof"] for j in m["joints"]}
    if a.restore:
        old = yaml.safe_load(Path(a.restore).read_text(encoding="utf-8"))
        target, new_text = {int(s): tuple(v) for s, v in old["limits"].items()}, old["map"]
    else:
        new = new_limits(m)
        target, new_text = {s: v[1] for s, v in new.items()}, map_text(text, new)

    if bus is None:
        from hardware import ServoBus
        bus = ServoBus().connect()
    try:
        now = {s: bus.read_angle_limits(s) for s in target}
        pos = {s: bus.read_pos(s) for s in target}
        bad = []
        print(f"{'servo':>5} {'joint':13} {'position':>8} {'now':>12}    new")
        for s, (lo, hi) in target.items():
            note = "" if now[s] != (lo, hi) else "same"
            if now[s] is None or pos[s] is None:
                note = "NO ANSWER"
            elif not lo <= pos[s] <= hi:
                note = "STANDS OUTSIDE its new range: move it by hand, torque off"
            if note not in ("", "same"):
                bad.append(s)
            shown = "?" if now[s] is None else f"{now[s][0]}..{now[s][1]}"
            print(f"{s:5} {dofs[s]:13} {str(pos[s]):>8} {shown:>12}    {lo}..{hi}  {note}")
        if bad:
            print(f"\nNOTHING WRITTEN: fix servo(s) {bad} first.")
            return 1
        if not (a.write or a.restore):
            print("\nNothing written. Support the robot (its torque goes off), then run again with --write.")
            return 0

        stem = BACKUPS / time.strftime("servo_limits_before_%Y%m%d-%H%M%S.yaml")
        k, backup = 2, stem
        while backup.exists():                   # the Pi has no clock battery, so a name can come round again
            backup, k = stem.with_name(f"{stem.stem}-{k}.yaml"), k + 1
        backup.parent.mkdir(parents=True, exist_ok=True)
        save_text(backup, yaml.safe_dump({"limits": {s: list(v) for s, v in now.items()}, "map": text}))
        print(f"\nOld limits and map saved: {backup}")
        bus.set_torque(sorted(dofs), False)
        failed = [s for s, (lo, hi) in target.items() if now[s] != (lo, hi) and not write_limits(bus, s, lo, hi)]
        if failed:
            print(f"SERVO(S) {failed} DID NOT READ BACK RIGHT. The map is unchanged, so do NOT run the robot: run this "
                  f"again, or undo with --restore {backup}")
            return 1
        save_text(path, new_text)
        print(f"All {len(target)} servos read back right, and {path.name} now has the same limits. Torque is off.")
        return 0
    finally:
        bus.close()


if __name__ == "__main__":
    raise SystemExit(main())
