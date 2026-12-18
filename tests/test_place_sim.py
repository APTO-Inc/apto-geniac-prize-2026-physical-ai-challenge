"""Placement and lift in the simulator: mugs set down by physics (``set_mug_pose``, then stepping with the arms still)
or by the scripted expert, scored by the environment. The place points are 20 when the mug is on its coaster
(touching it and nothing else but the robot and other mugs) plus up to 20 by the distance of the base centre (full up
to 1 cm, none from 10 cm), judged at the last step; a fallen mug (tilted 45 degrees or more) or a pinched mug is not
set down. The lift is measured at the mug's lowest point."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from geniac_sim import belt as belt_mod
from geniac_sim import mug_models
from geniac_sim.env import TOUCH_MARGIN_M, GeniacEnv, pair_by_outcome
from geniac_sim.scene import COASTER_RADIUS, COASTER_THICKNESS, TABLE_TOP_Z, quat_z

ZONE = 0.10


# ---------------------------------------------------------------------------------------------------- helpers
def _start(env: GeniacEnv, seed: int = 0) -> np.ndarray:
    """Reset; the action that holds the start pose with both grippers open (the arms stay away from the mugs)."""
    obs, _ = env.reset(seed=seed)
    a = obs["state"].copy()
    a[14:] = 0.0
    return a


def _put(env: GeniacEnv, i: int, pos, quat) -> None:
    env.set_mug_pose(i, pos, quat)
    mujoco.mj_forward(env.model, env.data)


def _run(env: GeniacEnv, a: np.ndarray, steps: int) -> dict:
    info = None
    for _ in range(steps):
        _, _, _, _, info = env.step(a)
    return info


def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _about(axis: str, deg: float) -> np.ndarray:
    h = math.radians(deg) / 2
    v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    return np.array([math.cos(h), *(math.sin(h) * np.array(v))])


def _tilt_deg(q) -> float:
    _, x, y, _ = np.asarray(q) / np.linalg.norm(q)
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def _base_dist(env: GeniacEnv, i: int, j: int) -> float:
    p, _ = env.mug_pose(i)
    c, _ = env.coaster_pose(j)
    return math.hypot(p[0] - c[0], p[1] - c[1])


def _table(env: GeniacEnv) -> np.ndarray:
    return np.array([env.model.geom("cell_white_sheet_col").id])


def _at_rest(env: GeniacEnv, i: int = 0) -> bool:
    v, w = env.mug_velocity(i)
    return bool(np.linalg.norm(v) <= 0.01 and np.linalg.norm(w) <= 0.1)


def _check_scaled(env: GeniacEnv, mug: dict) -> None:
    """Upright, handle and time are scaled by the share of the place points."""
    w = env.scoring
    base = w.w_reach * mug["reached"] + w.w_grasp * mug["grasped"] + w.w_lift * mug["lifted"]
    share = (w.w_place + w.w_upright * mug["upright"] + w.w_handle * mug["handle_frac"]
             + w.w_time * mug["time_frac"])
    assert mug["score"] == pytest.approx(base + mug["place_frac"] * share, abs=1e-5)


def _ramp_points(d: float) -> float:
    return 20.0 * min(1.0, max(0.0, (ZONE - d) / (ZONE - 0.01)))


# ---------------------------------------------------------------------------------------------------- on the coaster
@pytest.mark.parametrize(("offset", "points", "placed"), [
    (0.0, 40.0, True), (0.009, 40.0, True), (0.011, 39.78, False), (0.03, 35.56, False)])
def test_standing_on_the_coaster(offset, points, placed):
    env = GeniacEnv("table", cameras=None)
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0] + offset, c[1], c[2] + COASTER_THICKNESS + 0.0005), quat_z(0.0))
    info = _run(env, a, 30)
    mug = info["mugs"][0]
    assert _tilt_deg(env.mug_pose(0)[1]) < 1.0 and _at_rest(env)
    assert mug["on_coaster"] and mug["placed"] is placed and not mug["reached"]
    assert mug["place_dist"] == pytest.approx(offset, abs=2e-4)
    assert 40.0 * mug["place_frac"] == pytest.approx(points, abs=0.02)
    _check_scaled(env, mug)


@pytest.mark.parametrize("model", ["mug_hex", "teacup", "round_mug", "soup_mug"])
def test_standing_on_the_coaster_alone_overhanging_its_edge(model):
    """Base centre 5.7 cm from the coaster centre, beyond its 5.5 cm edge, the handle toward the centre: the mug
    stands on the coaster alone, its overhanging side clear of the table: 20 + 9.56 points."""
    env = GeniacEnv("table", cameras=None, mugs=model)
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0] + 0.057, c[1], c[2] + COASTER_THICKNESS + 0.0005), quat_z(180.0))
    info = _run(env, a, 30)
    mug = info["mugs"][0]
    assert _tilt_deg(env.mug_pose(0)[1]) < 1.0 and _at_rest(env)
    assert mug["place_dist"] > COASTER_RADIUS and mug["place_dist"] == pytest.approx(0.057, abs=3e-4)
    assert not env._touches(0, _table(env)) and mug["on_coaster"]
    assert 40.0 * mug["place_frac"] == pytest.approx(20.0 + _ramp_points(mug["place_dist"]), abs=1e-3)
    assert 40.0 * mug["place_frac"] == pytest.approx(29.56, abs=0.05)
    _check_scaled(env, mug)


@pytest.mark.parametrize(("model", "offset", "from_table"), [
    ("teacup", 0.07, False), ("round_mug", 0.07, False), ("soup_mug", 0.07, False),
    ("mug_hex", 0.08, True), ("round_mug", 0.08, True)])
def test_straddling_the_rim_with_one_side_on_the_table_gets_only_the_distance_part(model, offset, from_table):
    """Set down across the coaster's rim: tilted a few degrees, resting on the coaster and the table. Not on the
    coaster, so only the distance part; the distance is that of the base centre, not of the tilted mug's centre."""
    env = GeniacEnv("table", cameras=None, mugs=model)
    a = _start(env)
    c, _ = env.coaster_pose(0)
    z = (TABLE_TOP_Z if from_table else c[2] + COASTER_THICKNESS) + 0.0005
    _put(env, 0, (c[0] + offset, c[1], z), quat_z(0.0))
    info = _run(env, a, 45)
    mug = info["mugs"][0]
    p, q = env.mug_pose(0)
    assert 2.0 < _tilt_deg(q) < 15.0 and _at_rest(env)
    assert env._touches(0, env.objects.coaster_geom_array[0]) and env._touches(0, _table(env))
    assert not mug["on_coaster"] and mug["upright"]
    d = _base_dist(env, 0, 0)
    assert mug["place_dist"] == pytest.approx(d, abs=1e-5)
    axis = np.array([2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1])])  # body axis, horizontal part
    centre = p[:2] + 0.5 * mug_models.get(model).height * axis
    c2 = env.coaster_pose(0)[0][:2]
    assert abs(np.linalg.norm(centre - c2) - d) > 0.002  # the mug centre is elsewhere; it does not count
    assert 40.0 * mug["place_frac"] == pytest.approx(_ramp_points(d), abs=1e-3)
    assert 2.0 < 40.0 * mug["place_frac"] < 9.0
    _check_scaled(env, mug)


@pytest.mark.parametrize(("model", "offset", "points"), [
    ("teacup", 0.09, 2.22), ("mug_hex", 0.099, 0.22), ("mug_hex", 0.101, 0.0)])
def test_standing_on_the_table_beside_the_coaster(model, offset, points):
    """Flat on the table, not touching the coaster: the distance part only, nothing from 10 cm."""
    env = GeniacEnv("table", cameras=None, mugs=model)
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0] + offset, c[1], TABLE_TOP_Z + 0.0005), quat_z(0.0))
    info = _run(env, a, 30)
    mug = info["mugs"][0]
    assert _tilt_deg(env.mug_pose(0)[1]) < 1.0 and _at_rest(env)
    assert not env._touches(0, env.objects.coaster_geom_array[0]) and not mug["on_coaster"]
    assert 40.0 * mug["place_frac"] == pytest.approx(points, abs=0.01)
    if offset < ZONE:
        assert mug["place_dist"] == pytest.approx(offset, abs=2e-4) and mug["place_frac"] > 0.0
    else:
        assert mug["place_dist"] is None and mug["place_frac"] == 0.0 and mug["time_to_place_s"] is None
    _check_scaled(env, mug)


# ---------------------------------------------------------------------------------------------------- fallen mugs
# Rotation about the body axis that leaves each model lying on its side on the coaster (the handle then props it);
# low_soup_mug and soup_mug are wider than tall and roll back upright from their side, so they cannot lie there.
LYING = {"mug_hex": 90.0, "round_mug": 90.0, "frame_handle_mug": 180.0}


def _lowest_z(env: GeniacEnv, i: int = 0) -> float:
    """Lowest point of mug i's collision pieces (corners of their bounding boxes)."""
    m, d = env.model, env.data
    low = math.inf
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    for g in env.objects.mug_geoms[i]:
        corners = d.geom_xpos[g] + (m.geom_aabb[g][:3] + signs * m.geom_aabb[g][3:]) @ d.geom_xmat[g].reshape(3, 3).T
        low = min(low, corners[:, 2].min())
    return low


def _drop_fallen(env: GeniacEnv, quat, origin_xy) -> dict:
    """Put mug 0 with orientation ``quat``, its lowest point 5 mm above the coaster top, and let it settle."""
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (origin_xy[0], origin_xy[1], 1.6), quat)
    dz = 1.6 - _lowest_z(env)
    _put(env, 0, (origin_xy[0], origin_xy[1], c[2] + COASTER_THICKNESS + dz + 0.005), quat)
    return _run(env, a, 60)


@pytest.mark.parametrize("model", mug_models.NAMES)
def test_upside_down_on_the_coaster_is_not_placed(model):
    env = GeniacEnv("table", cameras=None, mugs=model)
    env.reset(seed=0)
    c, _ = env.coaster_pose(0)
    info = _drop_fallen(env, _about("x", 180.0), c[:2])
    mug = info["mugs"][0]
    assert _tilt_deg(env.mug_pose(0)[1]) > 170.0 and _at_rest(env) and _base_dist(env, 0, 0) < 0.01
    # upside down over the coaster centre (soup_mug's rim is wider than the coaster and rests on the table around it)
    assert mug["place_frac"] == 0.0 and not mug["on_coaster"] and not mug["upright"]
    assert mug["place_dist"] is None and mug["time_to_place_s"] is None


@pytest.mark.parametrize("model", sorted(LYING))
def test_lying_on_its_side_on_the_coaster_is_not_placed(model):
    env = GeniacEnv("table", cameras=None, mugs=model)
    env.reset(seed=0)
    c, _ = env.coaster_pose(0)
    h = mug_models.get(model).height
    quat = _quat_mul(_about("y", 90.0), _about("z", LYING[model]))  # body axis along +x
    info = _drop_fallen(env, quat, (c[0] - 0.5 * h, c[1]))  # the mug centre over the coaster centre
    mug = info["mugs"][0]
    assert _tilt_deg(env.mug_pose(0)[1]) > 80.0 and _at_rest(env)
    assert env._touches(0, env.objects.coaster_geom_array[0])
    assert mug["place_frac"] == 0.0 and not mug["on_coaster"] and mug["place_dist"] is None


@pytest.mark.parametrize("model", ["low_soup_mug", "soup_mug"])
def test_wide_mugs_do_not_stay_on_their_side(model):
    """The two wide mugs put on their side on the coaster roll back onto their base (so a lying wide mug is never
    at rest): what LYING leaves out."""
    env = GeniacEnv("table", cameras=None, mugs=model)
    env.reset(seed=0)
    c, _ = env.coaster_pose(0)
    h = mug_models.get(model).height
    for spin in (0.0, 90.0, 180.0, 270.0):
        _drop_fallen(env, _quat_mul(_about("y", 90.0), _about("z", spin)), (c[0] - 0.5 * h, c[1]))
        assert _tilt_deg(env.mug_pose(0)[1]) < 45.0


# ---------------------------------------------------------------------------------------------------- touching
def _gap_to(env: GeniacEnv, geoms, i: int = 0) -> float:
    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(env.model, env.data, int(g), int(b), 0.05, fromto)
               for g in geoms for b in env.objects.mug_geoms[i])


@pytest.mark.parametrize("gap", [0.0003, 0.005])
def test_a_mug_touching_another_mug_is_still_on_the_coaster(gap):
    """Mug 0 stands on coaster 0 overhanging its edge (5.7 cm); mug 1 stands on the table beside it, 0.3 mm away
    (touching) or 5 mm away. Another mug beside it changes nothing: mug 0 is on the coaster either way (29.56)."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["mug_hex", "mug_hex"])
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0] + 0.057, c[1], c[2] + COASTER_THICKNESS + 0.0003), quat_z(180.0))
    lo, hi = 0.06, 0.2
    for _ in range(50):  # bisection on the distance between the two mugs' origins
        mid = 0.5 * (lo + hi)
        _put(env, 1, (c[0] + 0.057 + mid, c[1], TABLE_TOP_Z + 0.0003), quat_z(0.0))
        if _gap_to(env, env.objects.mug_geoms[1]) < gap:
            lo = mid
        else:
            hi = mid
    _put(env, 1, (c[0] + 0.057 + hi, c[1], TABLE_TOP_Z + 0.0003), quat_z(0.0))
    info = _run(env, a, 30)
    m0 = info["mugs"][0]
    assert (_gap_to(env, env.objects.mug_geoms[1]) < TOUCH_MARGIN_M) is (gap < TOUCH_MARGIN_M)
    assert m0["coaster"] == 0 and m0["on_coaster"] and _at_rest(env, 0) and _at_rest(env, 1)
    assert 40.0 * m0["place_frac"] == pytest.approx(29.56, abs=0.05)
    assert info["mugs"][1]["on_coaster"] is False  # the mug on the table is not on a coaster
    _check_scaled(env, m0)


def test_a_mug_with_another_mug_stacked_in_it_is_still_on_the_coaster():
    """Mug 1 dropped onto mug 0, which stands on coaster 0: it settles inside mug 0's opening, resting on it. Mug 0
    touches its coaster and mug 1 only: on the coaster, all 40 place points."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["mug_hex", "mug_hex"])
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0], c[1], c[2] + COASTER_THICKNESS + 0.0003), quat_z(0.0))
    _put(env, 1, (c[0], c[1], c[2] + COASTER_THICKNESS + mug_models.get("mug_hex").height + 0.002), quat_z(0.0))
    info = _run(env, a, 45)
    m0, m1 = info["mugs"]
    assert _gap_to(env, env.objects.mug_geoms[1]) < TOUCH_MARGIN_M and _at_rest(env, 0) and _at_rest(env, 1)
    assert env.mug_pose(1)[0][2] > c[2] + 0.05  # mug 1 rests on mug 0, not on the coaster
    assert m0["coaster"] == 0 and m0["on_coaster"] and m0["placed"] and 40.0 * m0["place_frac"] == pytest.approx(40.0)
    assert m1["place_frac"] == 0.0
    _check_scaled(env, m0)


def test_a_mug_across_the_rim_touching_another_mug_is_not_on_the_coaster():
    """Mug 0 rests across coaster 0's rim, one side on the table; mug 1 stands on the table touching it (0.3 mm).
    The table under mug 0 still counts: only the distance part."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["round_mug", "round_mug"])
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0] + 0.07, c[1], c[2] + COASTER_THICKNESS + 0.0005), quat_z(0.0))
    _run(env, a, 45)
    p0 = env.mug_pose(0)[0]
    lo, hi = 0.05, 0.2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        _put(env, 1, (p0[0] + mid, c[1], TABLE_TOP_Z + 0.0003), quat_z(180.0))
        if _gap_to(env, env.objects.mug_geoms[1]) < 0.0003:
            lo = mid
        else:
            hi = mid
    _put(env, 1, (p0[0] + hi, c[1], TABLE_TOP_Z + 0.0003), quat_z(180.0))
    info = _run(env, a, 30)
    m0 = info["mugs"][0]
    assert _gap_to(env, env.objects.mug_geoms[1]) < TOUCH_MARGIN_M and _at_rest(env, 0)
    assert env._touches(0, _table(env)) and env._touches(0, env.objects.coaster_geom_array[0])
    assert 2.0 < _tilt_deg(env.mug_pose(0)[1]) < 15.0
    assert m0["coaster"] == 0 and not m0["on_coaster"]
    assert 40.0 * m0["place_frac"] == pytest.approx(_ramp_points(m0["place_dist"]), abs=1e-3)
    _check_scaled(env, m0)


@pytest.mark.parametrize(("gap", "on"), [(0.0005, False), (0.0009, False), (0.0011, True), (0.002, True)])
def test_touch_margin(gap, on):
    """Touching is a contact or a gap under 1 mm (``TOUCH_MARGIN_M``): a resting mug sits a fraction of a
    millimetre into what it stands on, and a rocking mug lifts off by a fraction of a millimetre for a moment, while a
    gap of 1 mm cannot be seen in any camera image. The coaster is sunk into the table so that its top is ``gap``
    above it; the mug stands flat on the coaster overhanging its edge, its overhanging base ``gap`` above the table
    (a still frame, no stepping)."""
    env = GeniacEnv("table", cameras=None)
    env.reset(seed=0)
    c, _ = env.coaster_pose(0)
    env.set_coaster_pose(0, (c[0], c[1], TABLE_TOP_Z + gap - COASTER_THICKNESS), (1.0, 0.0, 0.0, 0.0))
    _put(env, 0, (c[0] + 0.057, c[1], TABLE_TOP_Z + gap), quat_z(180.0))
    assert _gap_to(env, _table(env)) == pytest.approx(gap, abs=1e-4)
    assert _gap_to(env, env.objects.coaster_geom_array[0]) < 1e-4
    assert env.on_coaster(0, 0) is on


def test_touch_check_measures_every_pair_that_can_touch():
    """``_touches`` measures only the pairs its bounding test lets through; on random poses around the coaster and a
    pallet it gives the same answer for every geom as measuring every pair."""
    rng = np.random.default_rng(0)
    for task, model in (("circle", "mug_hex"), ("table", "round_mug")):
        env = GeniacEnv(task, cameras=None, mugs=model, belt_speed=0 if task == "circle" else None)
        env.reset(seed=0)
        m = env.model
        mug = set(env.objects.mug_geoms[0])
        others = np.array([g for g in range(m.ngeom) if g not in mug and (m.geom_contype[g] or m.geom_conaffinity[g])])
        g_pallet = m.geom("pallet0_geom").id if task == "circle" else None
        fromto = np.zeros(6)
        touching = 0
        for k in range(40):
            c, _ = env.coaster_pose(0)
            near = env.data.geom_xpos[g_pallet][:2] if g_pallet is not None and k % 2 else c[:2]
            pos = (near[0] + rng.uniform(-0.12, 0.12), near[1] + rng.uniform(-0.12, 0.12),
                   TABLE_TOP_Z + rng.uniform(-0.005, 0.04))
            q = rng.normal(size=4)
            _put(env, 0, pos, q / np.linalg.norm(q))
            for g in others:
                brute = any(mujoco.mj_geomDistance(m, env.data, int(g), int(b), TOUCH_MARGIN_M, fromto) < TOUCH_MARGIN_M
                            for b in mug)
                assert env._touches(0, np.array([g])) is brute, (k, m.geom(int(g)).name)
                touching += brute
        assert touching > 20  # the poses do reach the surfaces


# ---------------------------------------------------------------------------------------------------- belt scene
def test_on_a_coaster_in_the_belt_scene_with_the_belt_running():
    env = GeniacEnv("circle", cameras=None)
    a = _start(env)
    c, cq = env.coaster_pose(0)
    _put(env, 0, (c[0], c[1], c[2] + COASTER_THICKNESS + 0.0005), quat_z(math.degrees(2 * math.atan2(cq[3], cq[0]))))
    info = _run(env, a, 30)
    mug = info["mugs"][0]
    assert mug["on_coaster"] and mug["placed"] and mug["place_frac"] == 1.0 and mug["upright"]
    _check_scaled(env, mug)


def test_on_a_coaster_standing_on_a_pallet():
    env = GeniacEnv("circle", cameras=None, belt_speed=0)
    a = _start(env)
    g = env.model.geom("pallet0_geom").id
    p = env.data.geom_xpos[g].copy()
    top = p[2] + env.model.geom_size[g][2]
    env.set_coaster_pose(0, (p[0], p[1], top), (1.0, 0.0, 0.0, 0.0))
    _put(env, 0, (p[0], p[1], top + COASTER_THICKNESS + 0.0005), quat_z(0.0))
    info = _run(env, a, 30)
    mug = info["mugs"][0]
    assert not env._touches(0, np.array([g]))
    assert mug["on_coaster"] and mug["placed"] and 40.0 * mug["place_frac"] == pytest.approx(40.0)


@pytest.mark.parametrize(("gap", "on"), [(0.0003, False), (0.005, True)])
def test_a_mug_on_the_coaster_touching_a_pallet_is_not_on_the_coaster(gap, on):
    """The coaster on the table beside a pallet (the belt stopped); the mug stands flat on it, its side 0.3 mm
    (touching) or 5 mm from the pallet's side."""
    env = GeniacEnv("circle", cameras=None, belt_speed=0)
    a = _start(env)
    g = env.model.geom("pallet0_geom").id
    p = env.data.geom_xpos[g].copy()
    u = np.array(belt_mod.CENTER) - p[:2]
    u /= np.linalg.norm(u)
    yaw = math.degrees(math.atan2(u[1], u[0]))  # the handle away from the pallet

    def place(r: float) -> None:
        xy = p[:2] + u * r
        env.set_coaster_pose(0, (xy[0], xy[1], TABLE_TOP_Z), (1.0, 0.0, 0.0, 0.0))
        _put(env, 0, (xy[0], xy[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0003), quat_z(yaw))

    lo, hi = 0.05, 0.15
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        place(mid)
        if _gap_to(env, [g]) < gap:
            lo = mid
        else:
            hi = mid
    place(hi)
    info = _run(env, a, 30)
    mug = info["mugs"][0]
    assert (_gap_to(env, [g]) < TOUCH_MARGIN_M) is (not on) and _at_rest(env)
    assert mug["on_coaster"] is on
    assert 40.0 * mug["place_frac"] == pytest.approx(40.0 if on else 20.0, abs=0.01)


# ---------------------------------------------------------------------------------------------------- several mugs
def test_pairing_uses_the_base_centre_and_ignores_a_fallen_mug():
    """Coasters 22 cm apart. Mug 0 tilted toward coaster 1 with its base centre 9 cm from coaster 0 (its centre
    9.3 cm from coaster 1); mug 1 upright 9.5 cm from coaster 0 on the other side. By the base centre mug 0 is the
    closer one and takes coaster 0; tilted 45 degrees or more it has fallen over and mug 1 takes it (still frames)."""
    env = GeniacEnv("table", cameras=None, n_mugs=2)
    env.reset(seed=0)
    c0, c1 = np.array([0.47, 0.11, TABLE_TOP_Z]), np.array([0.47, -0.11, TABLE_TOP_Z])
    env.set_coaster_pose(0, c0, (1.0, 0.0, 0.0, 0.0))
    env.set_coaster_pose(1, c1, (1.0, 0.0, 0.0, 0.0))
    env.set_mug_pose(1, (c0[0], c0[1] + 0.095, TABLE_TOP_Z), quat_z(0.0))
    for tilt, mug0_coaster in ((44.0, 0), (44.9, 0), (45.1, 1), (46.0, 1)):
        # tilted about +x: the body axis leans toward -y, toward coaster 1; the base centre at table height, so the
        # mug centre is in the height range of a placement
        _put(env, 0, (c0[0], c0[1] - 0.09, TABLE_TOP_Z), _about("x", tilt))
        centre = env.mug_pose(0)[0][:2] + 0.5 * mug_models.get(env.mug_models[0]).height * np.array(
            [0.0, -math.sin(math.radians(tilt))])
        assert np.linalg.norm(centre - c1[:2]) < 0.095 < np.linalg.norm(centre - c0[:2])
        targets = env.mug_targets()
        assert targets[0] == mug0_coaster and targets[1] == 1 - mug0_coaster, tilt


def test_pairing_gives_the_coaster_to_the_mug_standing_on_it():
    """Two mugs at coaster 0: mug 0 stands on it alone, overhanging its edge with its base centre 6.0 cm from the
    centre; mug 1 rests across the rim on the other side, one side on the table, its base centre 5.8 cm from the
    centre. The pairing with the most place points gives coaster 0 to mug 0 (20 + 8.89 = 28.89), although mug 1 is
    nearer (by distance alone mug 1 would take it, for 9.4)."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["mug_hex", "round_mug"])
    a = _start(env)
    c, _ = env.coaster_pose(0)
    _put(env, 0, (c[0] + 0.060, c[1], c[2] + COASTER_THICKNESS + 0.0003), quat_z(180.0))
    _put(env, 1, (c[0] - 0.058, c[1], c[2] + COASTER_THICKNESS + 0.0003), quat_z(180.0))
    info = _run(env, a, 45)
    m0, m1 = info["mugs"]
    d0, d1 = _base_dist(env, 0, 0), _base_dist(env, 1, 0)
    assert d1 < d0 and 2.0 < _tilt_deg(env.mug_pose(1)[1]) < 15.0 and _at_rest(env, 0) and _at_rest(env, 1)
    assert env.on_coaster(0, 0) and not env.on_coaster(1, 0) and env._touches(1, _table(env))
    assert m0["coaster"] == 0 and m0["on_coaster"] and 40.0 * m0["place_frac"] == pytest.approx(28.89, abs=0.02)
    assert m1["coaster"] == 1 and m1["place_frac"] == 0.0
    # the same scene paired by distance alone: mug 1 takes coaster 0
    dist = np.array([[d0, _base_dist(env, 0, 1)], [d1, _base_dist(env, 1, 1)]])
    assert pair_by_outcome(dist, ZONE) == [1, 0]
    assert pair_by_outcome(dist, ZONE, np.array([[True, False], [False, False]])) == [0, 1]


@pytest.mark.parametrize(("offset", "points"), [(0.099, 0.22), (0.101, 0.0)])
def test_several_mugs_the_10_cm_cut_off(offset, points):
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["mug_hex", "mug_hex"])
    a = _start(env)
    c0, _ = env.coaster_pose(0)
    c1, _ = env.coaster_pose(1)
    _put(env, 0, (c0[0], c0[1], c0[2] + COASTER_THICKNESS + 0.0005), quat_z(0.0))
    u = np.array([0.0, 1.0]) if c1[1] < c0[1] else np.array([0.0, -1.0])  # away from coaster 0
    _put(env, 1, (c1[0] + offset * u[0], c1[1] + offset * u[1], TABLE_TOP_Z + 0.0005), quat_z(0.0))
    info = _run(env, a, 30)
    m0, m1 = info["mugs"]
    assert m0["coaster"] == 0 and m0["placed"] and m1["coaster"] == 1
    assert 40.0 * m1["place_frac"] == pytest.approx(points, abs=0.01) and not m1["on_coaster"]
    assert (m1["place_dist"] is None) is (offset >= ZONE)


# ---------------------------------------------------------------------------------------------------- lift
@pytest.mark.parametrize("model", mug_models.NAMES)
def test_lowest_point_is_that_of_the_collision_shape(model):
    """``mug_lowest_z`` is the lowest point of the mug's collision pieces, as MuJoCo measures them (their distance to
    the floor plane at z = 0); for an upright mug it is the height of its origin, the centre of its bottom."""
    env = GeniacEnv("table", cameras=None, mugs=model)
    env.reset(seed=0)
    m, d = env.model, env.data
    floor = m.geom("floor").id
    fromto = np.zeros(6)
    rng = np.random.default_rng(1)
    for _ in range(10):
        q = rng.normal(size=4)
        _put(env, 0, (0.45, 0.2, 1.3), q / np.linalg.norm(q))
        exact = min(mujoco.mj_geomDistance(m, d, floor, int(g), 5.0, fromto) for g in env.objects.mug_geoms[0])
        assert env.mug_lowest_z(0) == pytest.approx(exact, abs=1e-6)
    _put(env, 0, (0.45, 0.2, 1.3), quat_z(37.0))
    assert env.mug_lowest_z(0) == pytest.approx(1.3, abs=1e-4)


def _settle_on_table(env: GeniacEnv, quat) -> dict:
    """Mug 0 dropped with orientation ``quat`` onto the table 20 cm beside the coaster, left there for 2 s."""
    a = _start(env)
    c, _ = env.coaster_pose(0)
    xy = (c[0], c[1] + (0.2 if c[1] < 0 else -0.2))
    _put(env, 0, (xy[0], xy[1], 1.6), quat)
    dz = 1.6 - _lowest_z(env)
    _put(env, 0, (xy[0], xy[1], TABLE_TOP_Z + dz + 0.005), quat)
    return _run(env, a, 60)


@pytest.mark.parametrize("model", sorted(LYING))
def test_a_mug_lying_on_its_side_on_the_table_is_not_lifted(model):
    env = GeniacEnv("table", cameras=None, mugs=model)
    env.reset(seed=0)
    info = _settle_on_table(env, _quat_mul(_about("y", 90.0), _about("z", LYING[model])))
    assert _tilt_deg(env.mug_pose(0)[1]) > 80.0 and _at_rest(env)
    assert env.mug_pose(0)[0][2] - TABLE_TOP_Z > 0.025  # its origin is well up; its lowest point is on the table
    assert env.mug_lowest_z(0) - TABLE_TOP_Z < 0.001 and not info["lifted"] and info["score"] == 0.0


@pytest.mark.parametrize("model", mug_models.NAMES)
def test_a_mug_upside_down_on_the_table_is_not_lifted(model):
    env = GeniacEnv("table", cameras=None, mugs=model)
    env.reset(seed=0)
    info = _settle_on_table(env, _about("x", 180.0))
    assert _tilt_deg(env.mug_pose(0)[1]) > 170.0 and _at_rest(env)
    assert env.mug_pose(0)[0][2] - TABLE_TOP_Z >= 0.05
    assert env.mug_lowest_z(0) - TABLE_TOP_Z < 0.001 and not info["lifted"] and info["score"] == 0.0


@pytest.mark.parametrize(("origin_h", "lifted"), [(0.045, False), (0.07, True)])
def test_lift_of_a_tilted_mug_is_measured_at_its_lowest_rim(origin_h, lifted):
    """A mug held tilted 30 degrees for 1.5 s (put back at the same pose before every step): its lowest point is a
    rim of its bottom, about 2 cm below the origin. Origin 4.5 cm up: the rim is under 3 cm, no lift (the origin
    alone would count); origin 7 cm up: lifted."""
    env = GeniacEnv("table", cameras=None)
    a = _start(env)
    c, _ = env.coaster_pose(0)
    pos = (c[0], c[1] + (0.2 if c[1] < 0 else -0.2), TABLE_TOP_Z + origin_h)
    lows = []
    info = None
    for _ in range(45):
        _put(env, 0, pos, _about("y", 30.0))
        info = _run(env, a, 1)
        lows.append(env.mug_lowest_z(0) - TABLE_TOP_Z)
        assert env.mug_pose(0)[0][2] - TABLE_TOP_Z > 0.035
    assert (min(lows) >= 0.03) is lifted and (max(lows) < 0.03) is (not lifted)
    assert info["lifted"] is lifted


@pytest.mark.slow
@pytest.mark.parametrize("seed", [8, 9, 12, 18])
def test_mugs_the_expert_knocks_over_are_not_lifted(seed):
    """On these table layouts the expert's hand knocks the mug over without grasping it (on its side on 8, 9 and 18,
    upside down on 12): no lift points."""
    from geniac_sim.experts import make_expert

    env = GeniacEnv("table", cameras=None)
    obs, _ = env.reset(seed=seed)
    expert = make_expert(env)
    expert.reset()
    while True:
        obs, _, _, truncated, info = env.step(expert.act(obs))
        if truncated or expert.done:
            break
    assert _tilt_deg(env.mug_pose(0)[1]) > 80.0 and not info["grasped"]
    assert not info["lifted"] and info["score"] == pytest.approx(env.scoring.w_reach * info["reached"], abs=1e-6)


# ---------------------------------------------------------------------------------------------------- the robot
@pytest.fixture(scope="module")
def expert_run():
    """The scripted expert sets mug_hex down on the coaster (seed 0): its actions, the info after every step, and
    the first step on which the open gripper is around the resting mug without touching it."""
    from geniac_sim.experts import make_expert

    env = GeniacEnv("table", cameras=None, mugs=["mug_hex"])
    obs, _ = env.reset(seed=0)
    expert = make_expert(env)
    expert.reset()
    actions, infos, free = [], [], None
    for k in range(env.max_steps):
        a = np.asarray(expert.act(obs), np.float32).copy()
        actions.append(a)
        obs, _, _, _, info = env.step(a)
        infos.append(info)
        if free is None and info["placed"] and env.gripper_clear(0) and np.allclose(a[14:], 0.0):
            free = k + 1
    assert infos[-1]["placed"] and free is not None
    return env, actions, infos, free


def _replay(env: GeniacEnv, actions, steps: int) -> dict:
    env.reset(seed=0)
    info = None
    for k in range(steps):
        _, _, _, _, info = env.step(actions[min(k, len(actions) - 1)])
    return info


@pytest.mark.slow
def test_robot_touching_the_resting_mug_without_a_pinch_keeps_the_placement(expert_run):
    """From the moment the open gripper is around the set-down mug, the arm turns slowly (joint 1 of the right arm)
    until the robot touches the mug, then holds still: one light touch, no pinch. The placement and the score stay
    those of the expert, which backs off."""
    env, actions, infos, free = expert_run
    _replay(env, actions, free)
    a = actions[free - 1].copy()
    for _ in range(150):
        a[7] += 0.002
        info = _run(env, a, 1)
        if not env.gripper_clear(0):
            break
    assert not env.gripper_clear(0) and not env.grasp_contact(0)
    info = _run(env, a, env.max_steps - env.steps)
    assert not env.gripper_clear(0) and not env.grasp_contact(0) and _at_rest(env)  # still touching at the end
    assert info["placed"] and info["on_coaster"]
    assert info["score"] == pytest.approx(infos[-1]["score"], abs=0.01)


@pytest.mark.slow
def test_robot_pinching_the_mug_on_the_coaster_at_the_last_step_gets_no_placement(expert_run):
    env, actions, _, free = expert_run
    _replay(env, actions, free)
    a = actions[free - 1].copy()
    a[15] = 1.0  # close the right gripper on the resting mug
    info = _run(env, a, 30)
    c, _ = env.coaster_pose(0)
    p, _ = env.mug_pose(0)
    assert env.grasp_contact(0) and _at_rest(env) and _base_dist(env, 0, 0) < 0.01
    assert abs(p[2] - (c[2] + COASTER_THICKNESS)) < 0.001  # still standing on the coaster
    w = env.scoring
    assert info["place_frac"] == 0.0 and info["score"] == pytest.approx(w.w_reach + w.w_grasp + w.w_lift, abs=1e-5)
    a[15] = 0.0  # opened again: set down again, the time counts from the opening
    t_open = (env.steps + 1) / 30
    info = _run(env, a, 30)
    assert info["placed"] and t_open <= info["time_to_place_s"] <= t_open + 0.2


@pytest.mark.slow
def test_released_and_at_rest_on_the_last_step_alone_counts(expert_run):
    """The expert lets the mug drop the last 2.5 cm. An episode that ends on the first step the mug rests on the
    coaster gets the placement; one that ends a step earlier, the mug released but still falling, gets none."""
    _, actions, infos, _ = expert_run
    k = next(i for i, info in enumerate(infos) if info["place_frac"] > 0.0)  # 0-based step index
    for steps, placed in ((k + 1, True), (k, False)):
        short = GeniacEnv("table", cameras=None, mugs=["mug_hex"], episode_s=steps / 30)
        short.reset(seed=0)
        for j in range(steps):
            _, _, _, truncated, info = short.step(actions[j])
        assert truncated and not short.grasp_contact(0)
        assert info["placed"] is placed and _at_rest(short) is placed
        assert info["place_frac"] == (1.0 if placed else 0.0)
        if placed:
            assert info["time_to_place_s"] == pytest.approx(steps / 30, abs=1e-5)


@pytest.mark.slow
def test_set_down_picked_up_and_set_down_again_before_the_end(expert_run):
    """The expert's set-down, then at 26 s its last moves played backwards (the gripper closes on the mug and lifts
    it) and forwards again (lowered and released at about 29 s). The second set-down counts and the time bonus
    counts from it."""
    env, actions, infos, free = expert_run
    back = 340  # a step of the carry, 1.5 s before the set-down
    assert infos[back]["place_frac"] == 0.0 and back < free - 40
    seq = list(actions[:free]) + [actions[free - 1]] * (780 - free)
    seq += [actions[k] for k in range(free - 1, back - 1, -1)] + [actions[k] for k in range(back, free)]
    seq += [actions[free - 1]] * (env.max_steps - len(seq))
    env.reset(seed=0)
    c, _ = env.coaster_pose(0)
    starts, heights, prev = [], [], 0.0
    for k, a in enumerate(seq):
        _, _, _, truncated, info = env.step(a)
        if info["place_frac"] > 0.0 and prev == 0.0:
            starts.append(k)
        prev = info["place_frac"]
        if k >= 780:
            heights.append(env.mug_pose(0)[0][2] - c[2] - COASTER_THICKNESS)
    assert truncated and len(starts) == 2 and starts[1] > 840
    assert max(heights) > 0.03  # picked up again
    assert infos[starts[0]]["placed"] and starts[0] < free  # the first set-down, at about 12.9 s
    t = (starts[1] + 1) / 30
    assert info["placed"] and info["time_to_place_s"] == pytest.approx(t, abs=1e-5)
    assert info["time_frac"] == pytest.approx((30.0 - t) / 20.0, abs=1e-4)  # full by 10 s, none from 30 s
