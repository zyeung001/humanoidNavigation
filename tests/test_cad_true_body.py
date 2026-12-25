"""The sim body that faces the way the robot does: same meaning for every action, right side right, no phantom stops."""

import mujoco
import numpy as np
import pytest
import yaml

from scripts.model.make_cad_true_model import CENTRE, COLLISION_DEG, MAP_OUT, MARGIN_DEG, ROOT, make, make_map
from src.environments.servo_limits import real_command_limits

OLD = "models/humanoid_real_v2_soleplate_inward_flex.xml"
NEW = "models/humanoid_real_cad_inward.xml"
# what each action index moves, seen with the pelvis held still
TIP = ["foot_R"] * 4 + ["foot_L"] * 4 + ["0003_8"] * 3 + ["mount_2"] * 3 + ["mount_3"] * 3


@pytest.fixture(scope="module")
def models():
    return tuple(mujoco.MjModel.from_xml_path(p) for p in (OLD, NEW))


def _pose(m, **q):
    d = mujoco.MjData(m)
    d.qpos[3] = 1.0
    for i, v in q.items():
        d.qpos[m.jnt_qposadr[m.actuator_trnid[int(i[1:]), 0]]] = v
    mujoco.mj_forward(m, d)
    return d


def _servo_contacts(m, d):
    return {tuple(sorted((m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name)))
            for a, b in d.contact.geom[:d.ncon] if m.geom_bodyid[a] and m.geom_bodyid[b]}


def test_the_files_are_what_the_script_writes():
    for foot in ("inward", "centred"):
        assert make(foot) == (ROOT / f"models/humanoid_real_cad_{foot}.xml").read_text(encoding="utf-8")
    assert make_map() == MAP_OUT.read_text(encoding="utf-8")


def test_action_order_and_frames_are_unchanged(models):
    old, new = models
    names = [[m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)] for m in (old, new)]
    assert names[0] == names[1]
    assert list(new.jnt_qposadr[new.actuator_trnid[:, 0]]) == list(old.jnt_qposadr[old.actuator_trnid[:, 0]])
    d = _pose(new)
    np.testing.assert_allclose(d.xmat.reshape(-1, 3, 3), np.tile(np.eye(3), (new.nbody, 1, 1)), atol=1e-6)


@pytest.mark.parametrize("i", range(17))
def test_every_action_still_means_the_same_motion(models, i):
    """The signs were checked on the robot, so +0.2 rad must turn the same part the same way."""
    turn = []
    for m in models:
        a, b = _pose(m), _pose(m, **{f"q{i}": 0.2})
        body = m.body(TIP[i]).id
        R = b.xmat[body].reshape(3, 3) @ a.xmat[body].reshape(3, 3).T
        turn.append(np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2)
    out = np.array(turn)
    # Arms: the right arm hung on the left side before. "Out" stays out, so its roll about x turns round.
    if i in (12, 15):
        out[0] *= -1
    np.testing.assert_allclose(out[1], out[0], atol=6e-3)
    assert np.linalg.norm(out[1]) > 0.19


def test_right_is_right_and_the_opening_is_behind(models):
    d, m = _pose(models[1]), models[1]
    for r, le in (("foot_R", "foot_L"), ("mount_2", "mount_3")):
        assert d.body(r).xipos[1] < CENTRE[1] < d.body(le).xipos[1]
    # arms out: R roll negative, L roll positive
    out = _pose(m, q12=-0.3, q15=0.3)
    assert out.body("mount_2").xipos[1] < d.body("mount_2").xipos[1] - 0.02
    assert out.body("mount_3").xipos[1] > d.body("mount_3").xipos[1] + 0.02
    # the chest is an open box: its mesh has more surface in front (the wall) than behind (the opening)
    g = next(g for g in range(m.ngeom) if m.geom_dataid[g] >= 0 and m.mesh(m.geom_dataid[g]).name == "Component22_1")
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    tri = v[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    x, mid = tri.mean(1)[:, 0], (v[:, 0].min() + v[:, 0].max()) / 2
    assert area[x > mid + 0.02].sum() > 1.5 * area[x < mid - 0.02].sum()
    # a thigh swings past horizontal forwards, ~40 deg backwards (user, on the robot, 12/24)
    lo, hi = np.degrees(m.actuator_ctrlrange[2])
    assert hi > 90 and -45 < lo < -35
    assert _pose(m, q2=0.5).body("foot_R").xpos[0] > d.body("foot_R").xpos[0] + 0.1


def test_the_electronics_did_not_move(models):
    a, b = _pose(models[0]), _pose(models[1])
    for n in ("battery", "breadboard", "pi", "dcdc", "motor_ctrl", "terminal"):
        np.testing.assert_allclose(b.body(n).xpos, a.body(n).xpos, atol=1e-5)


def test_mass(models):
    old, new = models
    assert new.body_mass.sum() == pytest.approx(old.body_mass.sum() + 2 * (0.075 - 0.03), abs=1e-4)
    for n in ("0003_2", "0003_5"):
        assert new.body(n).mass[0] == pytest.approx(old.body(n).mass[0])


def test_limits_agree_everywhere(models):
    m = models[1]
    lo, hi = real_command_limits(str(MAP_OUT), 17)
    np.testing.assert_allclose(m.actuator_ctrlrange, m.jnt_range[m.actuator_trnid[:, 0]], atol=1e-4)
    np.testing.assert_allclose(np.c_[lo, hi], m.actuator_ctrlrange, atol=0.006)          # one servo unit
    for j in yaml.safe_load(MAP_OUT.read_text(encoding="utf-8"))["joints"]:
        assert 0 <= j["servo_limit"][0] < j["center"] < j["servo_limit"][1] <= 1023


def test_no_phantom_stop(models):
    """Inside its limits no joint may run into its own limb or the body: that is what made the sim lean on a
    stop the robot does not have (10/16). The simplified shapes still touch early at the far ends below,
    outside anything standing or walking uses."""
    m = models[1]
    assert not _servo_contacts(m, _pose(m))
    limb = {**{n: "R" for n in ("0003_9", "0003_11", "0003_4", "0003_2", "foot_R")},
            **{n: "L" for n in ("0003_1", "0003_3", "0003_10", "0003_5", "foot_L")},
            **{n: "aR" for n in ("mount_6", "mount_5", "mount_2")}, **{n: "aL" for n in ("mount_1", "mount_4", "mount_3")}}
    far = {0: (-120, 90), 4: (-120, 90), 8: (-44, 44), 9: (-95, 90), 12: (-180, 4), 15: (-3, 180)}     # deg
    bad = {}
    for i in range(17):
        for x in np.linspace(*m.actuator_ctrlrange[i], 41):
            if not far.get(i, (-181, 181))[0] <= np.degrees(x) <= far.get(i, (-181, 181))[1]:
                continue
            hits = [p for p in _servo_contacts(m, _pose(m, **{f"q{i}": x}))
                    if limb.get(p[0], "body") == limb.get(p[1], "body") or "body" in (limb.get(p[0], "body"), limb.get(p[1], "body"))]
            if hits:
                bad.setdefault(i, []).append((round(float(np.degrees(x))), hits[0]))
    assert not bad, bad


def test_lean_limits_lean_the_way_the_robot_does():
    """Measured 10/24 on the 16 cm feet: tips past 12 deg forward and 9 back, so its weight sits behind the
    middle of the soles."""
    m = mujoco.MjModel.from_xml_path("models/humanoid_real_cad_centred.xml")
    d = _pose(m)
    sole = [next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and m.geom_contype[g]) for b in ("foot_R", "foot_L")]
    x, h = d.subtree_com[1][0] - d.geom_xpos[sole][:, 0].mean(), d.subtree_com[1][2] - d.geom_xpos[sole][:, 2].mean()
    fwd, back = np.degrees(np.arctan2([0.08 - x, 0.08 + x], h))
    assert fwd == pytest.approx(12, abs=1.0) and back == pytest.approx(9, abs=2.0) and fwd > back


def test_margin_is_what_the_doc_says():
    assert MARGIN_DEG == 3.0 and len(COLLISION_DEG) == 17


def test_the_waist_bracket_is_drawn_without_a_gap(models):
    """The bracket and the servo above it move together when the waist spring bends, and drawing weighs nothing."""
    m = models[1]
    d = mujoco.MjData(m)
    where = {m.mesh(m.geom_dataid[g]).name: g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    bracket, above = where["XYWaist_1"], where["YZWaist_1"]
    gaps = []
    for bend in (0.0, 0.3):
        d.qpos[3] = 1.0
        d.qpos[m.jnt_qposadr[m.joint("waist_flex_roll_j").id]] = bend
        mujoco.mj_forward(m, d)
        gaps.append(d.geom_xmat[bracket].reshape(3, 3).T @ (d.geom_xpos[above] - d.geom_xpos[bracket]))
    np.testing.assert_allclose(gaps[0], gaps[1], atol=1e-6)
    assert m.body_mass[m.body("waist_flex_roll").id] < 1e-4
