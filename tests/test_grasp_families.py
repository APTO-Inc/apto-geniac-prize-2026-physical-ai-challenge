"""Grasp families: the registry pose against the experts' targets, the finger opening for a gap, the body pinches of
every model in a scripted demo, a handle pinch and a rim pinch executed by the table expert, the circle expert planning
a handle pinch on its kinematic cells, and the kinematic cells of the default mug's body pinch against the measured
maps. The handle and rim pinches are given to the soup mug in the test."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from geniac_sim import mug_models
from geniac_sim.env import GeniacEnv
from geniac_sim.experts.circle import Maps, _planner, grasp_planner
from geniac_sim.experts.common import grasp_target, gripper_command_for_gap, pad_geometry
from geniac_sim.experts.table import TableExpert
from geniac_sim.rollout import run_expert
from geniac_sim.scene import quat_apply, quat_mul, quat_z, wrap_deg
from geniac_sim.tasks import Pose2D, TableLayout


def test_grasp_pose_matches_the_expert_targets():
    rng = np.random.default_rng(3)
    for _ in range(50):
        g = mug_models.Grasp(float(rng.choice(np.arange(-165, 181, 15))), back=float(rng.uniform(-0.1, 0.1)),
                             height=float(rng.uniform(0.01, 0.12)), family="handle",
                             pitch_deg=float(rng.uniform(0, 90)), side=float(rng.uniform(-0.07, 0.07)),
                             tilt_deg=float(rng.uniform(-30, 30)))
        pos, quat = g.pose()
        yaw = float(rng.uniform(-180, 180))
        mp = np.array([0.4, -0.1, 1.0])
        p, q, a = grasp_target(mp, yaw, g)
        assert p == pytest.approx(mp + quat_apply(quat_z(yaw), pos), abs=1e-9)
        qq = quat_mul(quat_z(yaw), np.array(quat))
        assert abs(float(np.dot(q, qq))) == pytest.approx(1.0, abs=1e-9)
        assert a == pytest.approx(quat_apply(q, (1, 0, 0)), abs=1e-9)


def test_body_grasp_target_is_the_v010_formula():
    """A body pinch's target is computed with the same operations as before the families (bit for bit)."""
    g = mug_models.get("mug_hex").grasps[2]
    mp, yaw = np.array([0.45, 0.12, 1.0095]), 37.0
    p, q, a = grasp_target(mp, yaw, g)
    q0 = quat_z(wrap_deg(yaw - g.alpha_deg))
    x0 = quat_apply(q0, (1, 0, 0))
    p0 = mp - g.back * x0
    p0[2] = mp[2] + g.height
    assert np.array_equal(p, p0) and np.array_equal(q, q0) and np.array_equal(a, x0)


def test_gripper_opens_to_the_grasps_gap():
    env = GeniacEnv("table", cameras=None)
    env.reset(seed=0)
    theta, half, _ = pad_geometry(env)
    assert np.all(np.diff(half) > 0) and 2 * half[-1] == pytest.approx(0.139, abs=0.002)
    cmds = [gripper_command_for_gap(env, "right", gap) for gap in (0.02, 0.04, 0.08, 0.12)]
    assert all(a > b for a, b in zip(cmds, cmds[1:])) and gripper_command_for_gap(env, "right", None) == 0.0
    assert gripper_command_for_gap(env, "left", 0.04) == pytest.approx(cmds[1])
    for gap in (0.04, 0.08):  # the fingers reach the gap in the simulation
        a = env.state().copy()
        a[14] = a[15] = gripper_command_for_gap(env, "right", gap)
        for _ in range(30):
            env.step(a)
        for side in ("left", "right"):
            th = abs(float(env.data.qpos[env.arms[side].finger_qadr]))
            assert 2 * float(np.interp(th, theta, half)) == pytest.approx(gap, abs=0.004)


def _with_grasps(name: str, grasps) -> None:
    mug_models.MODELS[name] = dataclasses.replace(mug_models.get(name), grasps=tuple(grasps))


@pytest.fixture
def restore_registry():
    saved = dict(mug_models.MODELS)
    yield
    mug_models.MODELS.clear()
    mug_models.MODELS.update(saved)


def _forced(env, name: str, alpha: float, heading: float = 0.0):
    yaw = wrap_deg(alpha + heading)
    lay = TableLayout(mugs=[Pose2D(0.50, -0.22, yaw)], coasters=[Pose2D(0.50, -0.04, yaw)], targets=[0],
                      mug_models=[name])
    obs, _ = env.reset(seed=0, options={"layout": lay})
    ex = TableExpert(env, arm="right")
    ex.reset()
    info, grips = None, []
    while not ex.done:
        a = ex.act(obs)
        grips.append(float(a[15]))
        obs, _, _, _, info = env.step(a)
    return ex, info["mugs"][0], grips


HANDLE = (mug_models.Grasp(180.0, back=0.1103, height=0.0473, family="handle", open_gap=0.042),  # soup mug's strap
          mug_models.Grasp(180.0, back=0.1139, height=0.0613, family="handle", open_gap=0.042))


def test_handle_pinch_places_the_mug(restore_registry):
    """Given only pinches across its handle strap, the soup mug is picked from outside the handle (fingers opened to
    the grasp's gap) and placed by the table expert."""
    _with_grasps("soup_mug", HANDLE)
    env = GeniacEnv("table", cameras=None, appearance=False, mugs="soup_mug")
    ex, mg, grips = _forced(env, "soup_mug", 180.0)
    assert ex.info["family"] == "handle" and mg["all_stages"], mg
    u = gripper_command_for_gap(env, "right", ex.grasp.open_gap)
    assert 0.0 < u < 1.0 and sum(abs(g - u) < 1e-5 for g in grips) > 60  # held open at the gap before the close


def test_rim_pinch_from_above_lifts_the_mug(restore_registry):
    """A pinch across the wall at the rim with one finger inside, the gripper pointing down: grasped and lifted."""
    g = mug_models.Grasp(180.0, back=0.0, height=0.1066, family="rim", pitch_deg=90.0, side=0.0595,
                         open_gap=0.023)
    _with_grasps("soup_mug", [g])
    env = GeniacEnv("table", cameras=None, appearance=False, mugs="soup_mug")
    ex, mg, grips = _forced(env, "soup_mug", 180.0)
    assert ex.info["family"] == "rim" and ex.info["pitch_deg"] == 90.0
    assert mg["grasped"] and mg["lifted"], mg


@pytest.mark.slow
def test_kinematic_cells_hold_the_measured_body_cells():
    """For the default mug's body pinch the kinematic cells contain almost every cell of the measured map (they are
    an upper bound: the measured cells also ask for a scripted pick and place that tracks its path)."""
    from geniac_sim.experts.reach import grasp_cells

    env = GeniacEnv("circle", cameras=None)
    env.reset(seed=0)
    cells = grasp_cells(env, mug_models.get("mug_hex").grasps[2], arms=("right",))
    maps = Maps()
    key = lambda r: (round(r[0], 4), round(r[1], 4), r[2])  # noqa: E731
    kin = {key(r): r[3] for r in cells["pick"]["right"]}
    meas = [key(r) for r in maps.pick["right"].tolist() if r[3] > 0.5]
    assert len(kin) == len(maps.pick["right"])
    assert sum(kin[k] for k in meas) >= 0.9 * len(meas)


def test_kinematic_place_holds_the_measured_centre_place_cells():
    """The place is judged by the kinematic reach at the coaster (``PlaceReach``): at the belt's centre, where the
    place cells of ``circle_maps.json`` were measured with scripted demos, it holds every measured cell (and one
    heading more at each end of each arm's range); every position of the one-mug coaster region is reachable by both
    arms at some heading."""
    import json
    import math

    from geniac_sim.experts.circle import MAPS
    from geniac_sim.experts.reach import PlaceReach

    env = GeniacEnv("circle", cameras=None)
    env.reset(seed=0)
    g = mug_models.get("mug_hex").grasps[2]
    place = PlaceReach(env)
    measured = json.loads(MAPS.read_text())["place"]
    heads = np.arange(-165.0, 180.0 + 1e-9, 15.0)
    for arm, rows in measured.items():
        kin = {h for h in heads if place.ok(arm, g, 0.38, 0.0, h)}
        meas = {r[2] for r in rows if r[3]}
        assert meas <= kin and len(kin - meas) <= 2, (arm, sorted(kin), sorted(meas))
    radius = env.task.ranges.coaster_region_radius[0]
    for k in range(12):
        a = 2 * math.pi * k / 12
        x, y = 0.38 + radius * math.cos(a), radius * math.sin(a)
        for arm in ("right", "left"):
            assert any(place.ok(arm, g, x, y, h) for h in heads), (arm, x, y)


@pytest.mark.slow
def test_circle_expert_plans_a_handle_pinch_on_its_cells(restore_registry):
    """On the belt a handle pinch is planned on its own kinematic cells and placed (the seeds where it succeeds on
    macOS, Apple silicon; one miss allowed)."""
    _with_grasps("soup_mug", HANDLE)
    env = GeniacEnv("circle", cameras=None, mugs="soup_mug")
    maps, amap = grasp_planner(env, "soup_mug", 0)
    assert maps is not _planner()[0] and amap.feasible["right"].any()
    results = [run_expert(env, seed) for seed in (2000007, 2000010, 2000012)]
    for r in results:
        plan = r["expert"]["plan"]
        assert plan is not None and plan["family"] == "handle" and plan["grasp"] in (0, 1)
    assert sum(r["success"] for r in results) >= 2, results


@pytest.mark.parametrize("name", ["round_mug", "low_soup_mug", "frame_handle_mug", "soup_mug"])
def test_every_model_is_scripted_with_its_body_pinches(name):
    """The scripts take each model's body pinches from the registry (seeds where they succeed on macOS, Apple
    silicon)."""
    for task, seed in (("table", 1000000), ("circle", 2000004)):
        env = GeniacEnv(task, cameras=None, mugs=name)
        r = run_expert(env, seed)
        info = r["expert"] if task == "table" else r["expert"]["plan"]
        assert r["success"] and r["mugs"][0]["model"] == name and info["family"] == "body", (task, r)
