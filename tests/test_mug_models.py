"""Mug models: the registry against the MJCF files, scenes with any model and mixed models, the "random" choice,
each mug's own height in the scorer, the depth image with the teacup, and the default choice unchanged."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
import torch

from geniac_sim import mug_models
from geniac_sim.cli.common import mug_models_arg, practice_key, practice_seeds
from geniac_sim.env import GeniacEnv, random_pool, scoring_cfg
from geniac_sim.scene import COASTER_THICKNESS, MUG_HEIGHT, TABLE_TOP_Z, quat_z
from geniac_sim.scoring import EpisodeScorer, ScoringCfg, place_height_limit
from geniac_sim.tasks import CircleRanges, TableRanges, spacing_problems


def _collision_points(model: mujoco.MjModel) -> np.ndarray:
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    pts = []
    for g in range(model.ngeom):
        if not model.geom_contype[g] or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(pts)


# ---------------------------------------------------------------------------------------------------- registry
@pytest.mark.parametrize("name", mug_models.NAMES)
def test_registry_entry_matches_its_mjcf(name):
    mm = mug_models.get(name)
    assert mm.name == name and mm.xml.is_file()
    model = mujoco.MjModel.from_xml_path(str(mm.xml))
    body = model.body(name)
    assert model.jnt_type[model.body_jntadr[body.id]] == mujoco.mjtJoint.mjJNT_FREE
    assert model.body_subtreemass[body.id] == pytest.approx(mm.mass, abs=1e-4)
    p = _collision_points(model)
    lo, hi = p.min(0), p.max(0)
    assert lo[2] == pytest.approx(0.0, abs=1e-4)  # origin at the centre of the bottom face
    assert hi[2] == pytest.approx(mm.size[2], abs=1e-3)
    assert 0.0 < mm.height <= mm.size[2] + 1e-3  # the rim; a handle may rise above it
    assert hi - lo == pytest.approx(np.array(mm.size), abs=1.5e-3)
    r = np.hypot(p[:, 0], p[:, 1])
    assert r.max() == pytest.approx(mm.reach, abs=1e-3)
    assert r[p[:, 2] <= 0.005].max() <= mm.low_reach + 1e-3
    # handle along +X: the mug reaches farther along +X than along -X or sideways, and is symmetric in y
    assert hi[0] > -lo[0] + 0.01 and hi[0] > hi[1] + 0.01
    assert hi[1] == pytest.approx(-lo[1], abs=1e-3)
    assert model.body_ipos[body.id][0] > 0.0  # centre of mass toward the handle
    assert mm.grasps and len(set(mm.grasps)) == len(mm.grasps)
    for g in mm.grasps:
        assert g.family in mug_models.FAMILIES and -180.0 < g.alpha_deg <= 180.0
        assert 0.0 < g.height < mm.size[2] + 0.06 and abs(g.back) <= mm.reach + 0.05 and abs(g.side) <= mm.reach + 0.05
        assert g.family != "body" or (g.pitch_deg == 0.0 and g.side == 0.0 and 0.0 < g.height < mm.height
                                      and abs(g.back) < 0.1 and mm.grasp(g.alpha_deg) is g)
    body = [g.alpha_deg for g in mm.grasps if g.family == "body"]
    assert len(set(body)) == len(body)
    # the scene finds the mug, its collision pieces and its materials
    env = GeniacEnv("table", cameras=None, mugs=name)
    assert env.objects.mug_model == [name]
    assert env.model.body(env.objects.mug_body[0]).name == f"mug0/{name}"
    assert len(env.objects.mug_geoms[0]) == int(np.sum(model.geom_contype > 0))
    assert env._appearance.mats_of_mug[0]


def test_default_model_is_the_v010_mug():
    mm = mug_models.get(mug_models.DEFAULT)
    assert mug_models.DEFAULT == "mug_hex" and mm.height == MUG_HEIGHT == ScoringCfg().mug_height == 0.105
    assert [g.alpha_deg for g in mm.grasps] == [-120.0, -60.0, 0.0, 60.0, 120.0, 180.0]
    assert all((g.back, g.height) == (0.022, 0.055) for g in mm.grasps)


@pytest.mark.parametrize("name", mug_models.NAMES)
def test_layout_spacing_fits_every_model(name):
    """Every model fits the layout ranges of one-mug episodes; with several mugs the models "random" draws from fit
    together."""
    mm = mug_models.get(name)
    for ranges in (TableRanges(), CircleRanges()):
        assert spacing_problems(ranges, mm.reach, 1, base_reach=mm.low_reach) == []
        assert random_pool(ranges, 1) == mug_models.NAMES
        for n in (2, 3):
            pool = random_pool(ranges, n)
            if name in pool:
                other = max(mug_models.get(k).reach for k in pool)
                assert spacing_problems(ranges, mm.reach, n, base_reach=mm.low_reach, other_reach=other) == []
    with pytest.raises(ValueError, match="too tight"):
        GeniacEnv("table", cameras=None, n_mugs=2, mugs=name, layout_ranges={"min_mug_mug": 1.5 * mm.reach})


def test_random_draws_from_the_models_that_fit_together():
    """With several mugs "random" draws from the models that fit the layout spacing together: low_soup_mug (82.8 mm
    from the body axis to the handle end) fits two or three on the table (18 cm between mugs) and two on the belt,
    but standing on a coaster 15.5 cm from the centre (the coaster region of three) it reaches a mug passing on the
    belt."""
    four = ("mug_hex", "teacup", "round_mug", "low_soup_mug")
    assert random_pool(TableRanges(), 2) == random_pool(TableRanges(), 3) == random_pool(CircleRanges(), 2) == four
    assert random_pool(CircleRanges(), 3) == ("mug_hex", "teacup", "round_mug")
    m = mug_models.get("low_soup_mug")
    assert m.reach == pytest.approx(0.0828) and 2 * m.reach < TableRanges().min_mug_mug
    assert spacing_problems(CircleRanges(), m.reach, 2, base_reach=m.low_reach, other_reach=m.reach) == []
    assert spacing_problems(CircleRanges(), m.reach, 3, base_reach=m.low_reach, other_reach=m.reach) != []


def test_spacing_rules_depend_on_the_number_of_mugs_and_the_pair():
    """Mug to mug and the coaster region count only with several mugs, for the pair of reaches; a coaster is kept off
    by the reach of the mug's base."""
    t, c = TableRanges(), CircleRanges()
    assert spacing_problems(t, 0.12, 1, base_reach=0.04) == []  # a long handle reaching over the coaster
    assert spacing_problems(t, 0.12, 1, base_reach=0.10) != []  # a base that would stand on it
    assert spacing_problems(t, 0.10, 2, base_reach=0.04, other_reach=0.07) == []
    assert spacing_problems(t, 0.10, 2, base_reach=0.04, other_reach=0.09) != []
    assert spacing_problems(c, 0.12, 1) == []
    assert spacing_problems(c, 0.095, 2, other_reach=0.067) == [] and spacing_problems(c, 0.095, 3, other_reach=0.067)
    # the original rule for every number of mugs is the default
    assert spacing_problems(t, 0.0667) == [] and spacing_problems(t, 0.091) != []


def test_mugs_argument_is_checked():
    for bad in ("cup", ["mug_hex", "cup"], ["mug_hex"]):
        with pytest.raises(ValueError):
            GeniacEnv("table", cameras=None, n_mugs=2, mugs=bad)
    assert mug_models.resolve(None, 2) == ("mug_hex", "mug_hex")
    assert mug_models.resolve("random", 2) == ("random", "random")
    assert mug_models.resolve(["teacup", "random"], 2) == ("teacup", "random")


# ---------------------------------------------------------------------------------------------------- environment
@pytest.mark.parametrize("task", ["table", "circle"])
def test_spaces_are_the_same_for_every_model(task):
    ref = GeniacEnv(task)  # spaces only: nothing is rendered before reset
    for mugs, n in (("teacup", 1), ("random", 1), (["teacup", "mug_hex"], 2), ("random", 3)):
        env = GeniacEnv(task, n_mugs=n, mugs=mugs)
        assert env.observation_space == ref.observation_space and env.action_space == ref.action_space


def _rollout(env, seed: int, steps: int = 40):
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(0)
    a = obs["state"].copy()
    for _ in range(steps):
        a[:14] = obs["state"][:14] + rng.normal(0.0, 0.02, 14)
        obs, _, _, _, last = env.step(a)
    return env.data.qpos.copy(), info, last


@pytest.mark.parametrize("task", ["table", "circle"])
def test_default_choice_is_unchanged(task):
    """mugs=None and mugs="mug_hex" are the same episode, and the layout reads as in v0.1 (no mug_models key)."""
    q1, i1, l1 = _rollout(GeniacEnv(task, cameras=None), 5)
    q2, i2, l2 = _rollout(GeniacEnv(task, cameras=None, mugs="mug_hex"), 5)
    assert np.array_equal(q1, q2) and i1["layout"] == i2["layout"] and "mug_models" not in i1["layout"]
    assert i1["mug_models"] == ["mug_hex"] and l1["mugs"][0]["model"] == "mug_hex" and l1["score"] == l2["score"]


def test_mixed_models_in_one_episode():
    env = GeniacEnv("table", cameras=None, n_mugs=3, mugs=["teacup", "mug_hex", "teacup"])
    obs, info = env.reset(seed=4)
    assert info["mug_models"] == ["teacup", "mug_hex", "teacup"]
    assert info["layout"]["mug_models"] == ["teacup", "mug_hex", "teacup"]
    assert [mg["model"] for mg in info["mugs"]] == info["mug_models"]
    assert [m["model"] for m in env.privileged()["mugs"]] == info["mug_models"]
    assert [env.model.body(b).name for b in env.objects.mug_body] == ["mug0/teacup", "mug1/mug_hex", "mug2/teacup"]
    for k, rgb in enumerate(env.look["mug_rgbs"]):  # each mug gets its colour, whatever its model
        assert env._appearance.mats_of_mug[k]
        for mat in env._appearance.mats_of_mug[k]:
            assert np.allclose(env.model.mat_rgba[mat, :3], rgb)
    # every mug standing on a coaster (mixed heights) is placed and upright
    a = obs["state"].copy()
    a[14:] = 0.0
    for i in range(3):
        c, cq = env.coaster_pose(i)
        yaw = math.degrees(2 * math.atan2(cq[3], cq[0]))
        env.set_mug_pose(i, (c[0], c[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0005), quat_z(yaw))
    for _ in range(40):
        obs, _, _, _, info = env.step(a)
    for mg in info["mugs"]:
        assert mg["placed"] and mg["upright"] and mg["handle_frac"] == pytest.approx(1.0), mg
    assert info["placed"]


def test_random_models_are_drawn_from_the_seed_and_keep_layouts():
    """mugs="random": the same seed gives the same models; the layout and the look are those of the default mugs;
    both models occur; the episode is the one of the drawn models given as a list."""
    for task, n, seeds in (("table", 1, range(300)), ("table", 2, range(150)), ("table", 3, range(100)),
                           ("circle", 1, range(100)), ("circle", 3, range(50))):
        ref = GeniacEnv(task, cameras=None, n_mugs=n)
        rnd = GeniacEnv(task, cameras=None, n_mugs=n, mugs="random")
        seen = set()
        for seed in seeds:
            _, a = ref.reset(seed=seed)
            _, b = rnd.reset(seed=seed)
            lay = dict(b["layout"])
            assert lay.pop("mug_models", ["mug_hex"] * n) == b["mug_models"]
            assert lay == a["layout"], (task, n, seed)
            assert b["appearance"] == a["appearance"]
            seen.update(b["mug_models"])
        assert seen == set(rnd.random_pool), (task, n)
    env = GeniacEnv("table", cameras=None, mugs="random")
    names = {s: tuple(env.reset(seed=s)[1]["mug_models"]) for s in range(20)}
    assert names == {s: tuple(env.reset(seed=s)[1]["mug_models"]) for s in range(20)}
    seed = next(s for s, m in names.items() if m == ("teacup",))
    q1, _, l1 = _rollout(GeniacEnv("table", cameras=None, mugs="random"), seed)
    q2, _, l2 = _rollout(GeniacEnv("table", cameras=None, mugs=["teacup"]), seed)
    assert np.array_equal(q1, q2) and l1["score"] == l2["score"]


def test_switching_models_between_episodes_is_reproducible():
    env = GeniacEnv("circle", cameras=None, n_mugs=2, mugs="random")
    first = [_rollout(env, s, 20)[0] for s in range(6)]
    again = [_rollout(env, s, 20)[0] for s in range(6)]
    for q1, q2 in zip(first, again):
        assert np.array_equal(q1, q2)


def test_a_given_layout_brings_its_models():
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs="random")
    env.reset(seed=8)
    lay = env.layout
    other = GeniacEnv("table", cameras=None, n_mugs=2)
    _, info = other.reset(seed=8, options={"layout": lay})
    assert info["mug_models"] == list(lay.mug_models)


# ---------------------------------------------------------------------------------------------------- scorer
def _scorer_step(scorer, origins, quats, heights=None, coaster=(0.4, 0.0, 1.0), table_z=1.0):
    n = len(origins)
    scorer.update(mug_pos_w=torch.tensor(origins, dtype=torch.float32),
                  mug_quat_w=torch.tensor(quats, dtype=torch.float32),
                  mug_lin_vel_w=torch.zeros(n, 3), mug_ang_vel_w=torch.zeros(n, 3),
                  coaster_pos_w=torch.tensor([coaster] * n, dtype=torch.float32),
                  coaster_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n), table_z=table_z,
                  on_coaster=torch.ones(n, dtype=torch.bool), mug_height=heights)


def test_scorer_uses_each_rows_height():
    """Two rows with different heights, both upright on the coaster: both placed. Tilted about the base centre over
    the coaster centre, each mug's centre moves by its own half height, but the place distance is that of the base
    centre: 0 for both."""
    cfg = scoring_cfg()
    heights = torch.tensor([MUG_HEIGHT, mug_models.get("teacup").height])
    top = 1.0 + cfg.coaster_thickness
    s = EpisodeScorer(cfg, 2, 1 / 30)
    for _ in range(31):
        _scorer_step(s, [(0.4, 0.0, top + 0.0005)] * 2, [(1.0, 0.0, 0.0, 0.0)] * 2, heights)
    r = s.result()
    assert r["placed"].tolist() == [True, True] and r["upright"].tolist() == [True, True]
    tilt = math.radians(12.0)
    q = (math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0)  # 12 deg about y: the centre moves along +x
    s = EpisodeScorer(cfg, 2, 1 / 30)
    for _ in range(31):
        _scorer_step(s, [(0.4, 0.0, top + 0.0005)] * 2, [q] * 2, heights)
    r = s.result()
    assert r["place_dist"].numpy() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert r["placed"].tolist() == [True, True] and r["upright"].tolist() == [True, True]


def test_place_height_limit_keeps_the_margin_above_the_upright_centre():
    cfg = ScoringCfg()
    margin = cfg.place_max_center_height - 0.5 * cfg.mug_height
    for name in mug_models.NAMES:
        h = mug_models.get(name).height
        assert place_height_limit(cfg, h) == pytest.approx(0.5 * h + margin)
    assert place_height_limit(cfg, cfg.mug_height) == cfg.place_max_center_height
    # a teacup standing 2 cm above the coaster top (on something else) is not on the coaster
    h = mug_models.get("teacup").height
    s = EpisodeScorer(cfg, 1, 1 / 30)
    for _ in range(31):
        _scorer_step(s, [(0.4, 0.0, 1.0 + cfg.coaster_thickness + 0.02)], [(1.0, 0.0, 0.0, 0.0)], [h])
    assert not s.result()["placed"].item()


def test_lift_is_measured_from_the_surface_for_any_height():
    cfg = scoring_cfg()
    for h in (MUG_HEIGHT, mug_models.get("teacup").height):
        for dz, lifted in ((cfg.lift_height + 0.001, True), (cfg.lift_height - 0.001, False)):
            s = EpisodeScorer(cfg, 1, 1 / 30)
            for _ in range(31):
                _scorer_step(s, [(0.2, 0.3, 1.0 + dz)], [(1.0, 0.0, 0.0, 0.0)], [h])
            assert s.result()["lifted"].item() is lifted


def test_scorer_height_input_is_checked_and_default_rows_are_unchanged():
    cfg = scoring_cfg()
    s = EpisodeScorer(cfg, 2, 1 / 30)
    with pytest.raises(ValueError):
        _scorer_step(s, [(0.4, 0.0, 1.0)] * 2, [(1.0, 0.0, 0.0, 0.0)] * 2, torch.tensor([0.1, 0.1, 0.1]))
    with pytest.raises(ValueError):
        _scorer_step(s, [(0.4, 0.0, 1.0)] * 2, [(1.0, 0.0, 0.0, 0.0)] * 2, torch.tensor([0.1, -0.1]))
    # rows of the default height give exactly the result without heights
    rng = np.random.default_rng(1)
    a, b = EpisodeScorer(cfg, 2, 1 / 30), EpisodeScorer(cfg, 2, 1 / 30)
    for _ in range(60):
        o = (np.array([0.4, 0.0, 1.0055]) + rng.normal(0, 0.004, (2, 3))).tolist()
        q = np.array([1.0, 0.0, 0.0, 0.0]) + rng.normal(0, 0.03, (2, 4))
        q = (q / np.linalg.norm(q, axis=1, keepdims=True)).tolist()
        _scorer_step(a, o, q)
        _scorer_step(b, o, q, torch.full((2,), MUG_HEIGHT))
    ra, rb = a.result(), b.result()
    for k in ra:
        assert torch.equal(torch.nan_to_num(ra[k], nan=-1.0), torch.nan_to_num(rb[k], nan=-1.0)), k


def test_pairing_uses_each_mugs_height():
    """A teacup held above a coaster, its centre within the default mug's height range but outside its own, does
    not take the coaster from the mug standing on it."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["teacup", "mug_hex"])
    env.reset(seed=11)
    c, cq = env.coaster_pose(1)
    env.set_mug_pose(1, (c[0] + 0.03, c[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0005), quat_z(0.0))
    env.set_mug_pose(0, (c[0] + 0.005, c[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.02), quat_z(0.0))
    mujoco.mj_forward(env.model, env.data)
    assert env.mug_targets()[1] == 1


@pytest.mark.parametrize("offset", [0.009, 0.011])
def test_teacup_on_a_coaster_scores_in_the_environment(offset):
    """Set down with its base centre 0.9 cm from the coaster centre: full placement; 1.1 cm: on the coaster, 39.78 of
    the 40 place points, not a full placement."""
    env = GeniacEnv("table", cameras=None, mugs="teacup", episode_s=2.0)
    obs, _ = env.reset(seed=2)
    c, cq = env.coaster_pose(0)
    yaw = math.degrees(2 * math.atan2(cq[3], cq[0]))
    env.set_mug_pose(0, (c[0] + offset, c[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0005), quat_z(yaw))
    a = obs["state"].copy()
    a[14:] = 0.0
    truncated = False
    while not truncated:
        obs, _, _, truncated, info = env.step(a)
    assert info["on_coaster"] and info["upright"] and info["handle_frac"] == pytest.approx(1.0)
    assert info["place_dist"] == pytest.approx(offset, abs=2e-4) and not info["lifted"]
    assert info["placed"] is (offset < 0.01)
    assert 40.0 * info["place_frac"] == pytest.approx(40.0 if offset < 0.01 else 39.78, abs=0.01)


# ---------------------------------------------------------------------------------------------------- rendering
def test_ceiling_depth_with_the_teacup():
    """The depth image sees the teacup as ray casts do (rim 60 mm above the table)."""
    env = GeniacEnv("table", cameras=("ceiling",), mugs="teacup")
    obs, _ = env.reset(seed=0)
    depth = obs["depth"]["ceiling"]
    assert depth.shape == (600, 960, 1) and env.observation_space.contains(obs)
    m, d = env.model, env.data
    cid = m.camera("camera_ceiling").id
    f = 300 / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    pos, rot = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
    mug = set(env.objects.mug_geoms[0]) | {g for g in range(m.ngeom) if m.geom_bodyid[g] == env.objects.mug_body[0]}
    # project the teacup's rim region into the image and cast rays through those pixels
    p = d.xpos[env.objects.mug_body[0]] + np.array([0.0, 0.0, 0.03])
    v = rot.T @ (p - pos)
    u0, v0 = 480 + f * v[0] / -v[2] - 0.5, 300 - f * v[1] / -v[2] - 0.5
    errs, hits = [], 0
    geomid = np.zeros(1, np.int32)
    for du in range(-30, 31, 3):
        for dv in range(-30, 31, 3):
            u, w = int(round(u0 + du)), int(round(v0 + dv))
            ray = rot @ np.array([(u + 0.5 - 480) / f, -(w + 0.5 - 300) / f, -1.0])
            dist = mujoco.mj_ray(m, d, pos + 0.02 * ray, ray, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, geomid)
            if dist > 0:
                hits += int(geomid[0] in mug)
                errs.append(abs(float(depth[w, u, 0]) - (dist + 0.02) * 1000.0))
    assert hits > 50 and max(errs) < 2.0
    env.close()


# ---------------------------------------------------------------------------------------------------- tools
def test_mug_model_option_and_practice_seeds():
    assert mug_models_arg(None, 2) is None
    assert mug_models_arg(["teacup"], 3) == "teacup"
    assert mug_models_arg(["teacup,mug_hex"], 2) == ["teacup", "mug_hex"]
    assert mug_models_arg(["teacup", "random"], 2) == ["teacup", "random"]
    for bad in (["cup"], ["teacup,mug_hex"]):
        with pytest.raises(SystemExit):
            mug_models_arg(bad, 3)
    assert practice_key("table") == practice_key("table", 1, "mug_hex") == "table"
    assert practice_key("circle", 2, "teacup") == "circle_2mugs_teacup"
    assert practice_key("table", 3, "random") == "table_3mugs_random"
    with pytest.raises(ValueError):
        practice_key("table", 2, ["teacup", "mug_hex"])
    assert mug_models_arg(["soup_mug,round_mug"], 2) == ["soup_mug", "round_mug"]
    old = {practice_key(t, n): practice_seeds(t, n) for t in ("table", "circle") for n in (1, 2, 3)}
    assert old["table"][0] == 1000000 and old["circle_3mugs"][-1] == 2200099  # unchanged
    assert practice_seeds("table", 1, "teacup")[0] == 1010000 and practice_seeds("circle", 3, "teacup")[-1] == 2210099
    per_model = {"teacup": (1, 2, 3), "round_mug": (1, 2, 3), "frame_handle_mug": (1,), "soup_mug": (1,),
                 "random": (1, 2, 3)}
    new = {practice_key(t, n, m): practice_seeds(t, n, m) for t in ("table", "circle") for m, ns in per_model.items()
           for n in ns}
    # low_soup_mug: one to three on the table, one or two on the belt (three on the coaster ring do not fit)
    new.update({practice_key(t, n, "low_soup_mug"): practice_seeds(t, n, "low_soup_mug")
                for t, ns in (("table", (1, 2, 3)), ("circle", (1, 2))) for n in ns})
    assert practice_seeds("table", 1, "low_soup_mug")[0] == 1080000
    assert practice_seeds("circle", 2, "low_soup_mug")[-1] == 2180099
    every = [s for v in list(old.values()) + list(new.values()) for s in v]
    assert all(len(v) == 100 for v in new.values()) and len(every) == len(set(every)) == 3300
    assert practice_seeds("table", 1, "random")[0] == 1070000
    for m in ("frame_handle_mug", "soup_mug"):  # two of them do not fit the layout ranges: no seeds, a clear error
        with pytest.raises(ValueError):
            practice_seeds("table", 2, m)
        with pytest.raises(ValueError, match="too tight"):
            GeniacEnv("table", cameras=None, n_mugs=2, mugs=m)
    with pytest.raises(ValueError):
        practice_seeds("circle", 3, "low_soup_mug")
    with pytest.raises(ValueError, match="too tight"):
        GeniacEnv("circle", cameras=None, n_mugs=3, mugs="low_soup_mug")
    for name in mug_models.NAMES:
        for t in ("table", "circle"):
            env = GeniacEnv(t, cameras=None, mugs=name)
            _, info = env.reset(seed=practice_seeds(t, 1, name)[0])
            assert info["mug_models"] == [name]


@pytest.mark.parametrize("name", mug_models.NAMES)
def test_every_model_on_its_coaster_scores_with_its_own_height(name):
    """Each model set on its coaster at the mark is placed and upright with full handle credit; its centre is
    half its own height above the coaster top."""
    env = GeniacEnv("table", cameras=None, mugs=name, episode_s=2.0)
    obs, _ = env.reset(seed=2)
    c, cq = env.coaster_pose(0)
    yaw = math.degrees(2 * math.atan2(cq[3], cq[0]))
    env.set_mug_pose(0, (c[0], c[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0005), quat_z(yaw))
    a = obs["state"].copy()
    a[14:] = 0.0
    truncated = False
    while not truncated:
        obs, _, _, truncated, info = env.step(a)
    assert info["placed"] and info["upright"] and info["handle_frac"] == pytest.approx(1.0), info
    assert float(env._scene.heights[0]) == pytest.approx(mug_models.get(name).height)
