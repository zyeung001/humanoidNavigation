"""set_cad_limits.py on a fake servo bus: servos and map change together, or not at all."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_frame_log import FakeSerial

sys.path.insert(0, str(Path("scripts/deploy").resolve()))
import hardware  # noqa: E402
import set_cad_limits as tool  # noqa: E402

OLD, NOW, CAD = (Path("config") / f for f in ("archive/joint_servo_map_30deg.yaml", "joint_servo_map.yaml", "joint_servo_map_cad.yaml"))


class Servos(FakeSerial):
    """Servos with angle limits that only take a write while unlocked; `deaf` ones ignore it."""

    def __init__(self, positions, limits, deaf=()):
        super().__init__(positions)
        self.limits, self.deaf, self.open, self.writes = dict(limits), set(deaf), set(), []

    def _table(self, sid):
        t = super()._table(sid)
        lo, hi = self.limits[sid]
        t[0x09:0x0D] = bytes([lo >> 8, lo & 0xFF, hi >> 8, hi & 0xFF])
        return t

    def write(self, pkt):
        super().write(pkt)
        sid, reg, val = pkt[2], pkt[5], list(pkt[6:-1])
        if pkt[4] != 0x03:
            return
        if reg == 0x30:
            (self.open.discard if val[0] else self.open.add)(sid)
        elif reg == 0x09 and sid in self.open and sid not in self.deaf:
            assert self.torque.get(sid) == 0, "limits written with the torque on"
            self.limits[sid] = ((val[0] << 8) | val[1], (val[2] << 8) | val[3])
            self.writes.append(sid)


@pytest.fixture
def pi(tmp_path, monkeypatch):
    """The Pi as it is today: old limits in the servos and in the map, standing straight."""
    monkeypatch.setattr(tool, "BACKUPS", tmp_path / "calibration")
    path = tmp_path / "joint_servo_map.yaml"
    path.write_text(OLD.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    js = yaml.safe_load(path.read_text(encoding="utf-8"))["joints"]
    ser = Servos({j["servo_id"]: j["center"] for j in js}, {j["servo_id"]: tuple(j["servo_limit"]) for j in js})

    def run(*args):
        bus = hardware.ServoBus()
        bus._ser = ser
        return tool.main(["--map", str(path), *args], bus=bus)
    return path, ser, run


def _limits(path):
    return {j["servo_id"]: tuple(j["servo_limit"]) for j in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["joints"]}


def test_write_changes_servos_and_map_together_and_restore_undoes_it(pi, tmp_path):
    path, ser, run = pi
    before, text = dict(ser.limits), path.read_text(encoding="utf-8")
    assert run() == 0                                                   # a look changes nothing
    assert ser.limits == before and path.read_text(encoding="utf-8") == text and not ser.torque
    assert run("--write") == 0
    assert ser.limits == _limits(path) and sorted(ser.writes) == list(range(1, 12)) and not ser.open
    assert all(ser.limits[s] == before[s] for s in range(12, 18))       # the arms keep theirs
    # The Pi ends up with exactly the repo's map, so robot_run.py sees no difference.
    assert path.read_text(encoding="utf-8") == NOW.read_text(encoding="utf-8")
    backup, = (tmp_path / "calibration").iterdir()
    assert run("--restore", str(backup)) == 0
    assert ser.limits == before and path.read_text(encoding="utf-8") == text


def test_a_servo_that_does_not_take_it_leaves_the_map_alone(pi, capsys):
    path, ser, run = pi
    ser.deaf = {7}
    assert run("--write") == 1
    assert "[7] DID NOT READ BACK" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == OLD.read_text(encoding="utf-8")


def test_nothing_is_written_when_a_joint_stands_outside_its_new_range(pi, capsys):
    path, ser, run = pi
    ser.pos[4] = 590                                                    # right hip rolled 27 deg inward
    assert run("--write") == 1
    assert "STANDS OUTSIDE" in capsys.readouterr().out and not ser.writes and not ser.torque


def test_the_limits_are_the_3d_models(pi):
    from scripts.model.make_cad_true_model import COLLISION_DEG, MARGIN_DEG
    js = yaml.safe_load(NOW.read_text(encoding="utf-8"))["joints"]
    for j in js[:11]:
        lo, hi = COLLISION_DEG[j["idx"]]
        assert tool.LIMITS_DEG[j["dof"]] == (lo + MARGIN_DEG, hi - MARGIN_DEG)
    now, cad, old = _limits(NOW), _limits(CAD), _limits(OLD)
    assert all(now[s] == cad[s] for s in range(1, 12)) and all(now[s] == old[s] for s in range(12, 18))


def test_a_joint_with_an_unverified_direction_is_refused():
    m = yaml.safe_load(OLD.read_text(encoding="utf-8"))
    m["joints"][0]["sign_verified"] = False
    with pytest.raises(ValueError, match="not verified"):
        tool.new_limits(m)


def test_every_walk_command_fits_the_new_limits():
    from src.environments.servo_limits import real_command_limits
    lo, hi = real_command_limits(str(NOW), 17)
    q = np.load("config/gaits/normal_step_v1.npz")["q"]
    legs = slice(0, 11)
    assert np.all(q[:, legs] >= lo[legs]) and np.all(q[:, legs] <= hi[legs])
