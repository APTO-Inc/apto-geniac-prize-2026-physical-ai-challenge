"""Episodes with several mugs: layout sampling, pairing of mugs and coasters, per-mug scoring, episode length, time
bonus, appearance, and one-mug behaviour identical to v0.1.0."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geniac_sim import appearance as appearance_mod
from geniac_sim.belt import INNER_EDGE, RADIUS
from geniac_sim.env import GeniacEnv, pair_by_outcome, scoring_cfg
from geniac_sim.rollout import policy_time_limit
from geniac_sim.scene import COASTER_RADIUS, COASTER_THICKNESS, TABLE_TOP_Z, quat_z
from geniac_sim.scoring import ScoringCfg

ZONE = ScoringCfg().place_zero_dist  # 10 cm

# Layouts and appearance of v0.1.0 (git tag v0.1.0) for some seeds: one-mug episodes must stay exactly the same.
V010 = {
    ("table", 0): ({"task": "table", "mugs": [{"x": 0.579158135047747, "y": -0.1542767919961816,
                                               "yaw_deg": -27.728509494610776}],
                    "coasters": [{"x": 0.5372450918434668, "y": -0.31449340823653765, "yaw_deg": 53.29371513142181}],
                    "targets": [0]},
                   {"light_tilt_deg": 20.3159, "light_azimuth_deg": -92.5248, "brightness": 1.0671,
                    "mug_rgb": [0.1467, 0.7123, 0.4513], "table_rgb": [0.6821, 0.7508, 0.7891]}),
    ("table", 7): ({"task": "table", "mugs": [{"x": 0.5515932455002377, "y": -0.37540113806462055,
                                               "yaw_deg": 82.56228007544867}],
                    "coasters": [{"x": 0.5123567123116803, "y": 0.30981312041419773, "yaw_deg": -119.10200831855057}],
                    "targets": [0]},
                   {"light_tilt_deg": 14.4175, "light_azimuth_deg": -158.5649, "brightness": 0.8336,
                    "mug_rgb": [0.4772, 0.4434, 0.307], "table_rgb": [0.6378, 0.7724, 0.6543]}),
    ("table", 1000002): ({"task": "table", "mugs": [{"x": 0.4863408267751856, "y": 0.11021631766394974,
                                                     "yaw_deg": -163.02394997144972}],
                          "coasters": [{"x": 0.4783037054452716, "y": -0.19532576611977792,
                                        "yaw_deg": 131.51504440223005}], "targets": [0]},
                         {"light_tilt_deg": 16.8488, "light_azimuth_deg": -64.4622, "brightness": 0.7349,
                          "mug_rgb": [0.3943, 0.3177, 0.508], "table_rgb": [0.8962, 0.7841, 0.8451]}),
    ("table", 1000057): ({"task": "table", "mugs": [{"x": 0.4391749349033892, "y": -0.16368587626280476,
                                                     "yaw_deg": -16.523665595877347}],
                          "coasters": [{"x": 0.439276507076155, "y": 0.38925101780456894,
                                        "yaw_deg": 179.7535757616218}], "targets": [0]},
                         {"light_tilt_deg": 23.5263, "light_azimuth_deg": -98.2748, "brightness": 0.8626,
                          "mug_rgb": [0.2418, 0.5695, 0.656], "table_rgb": [0.6427, 0.5603, 0.6594]}),
    ("circle", 0): ({"task": "circle", "mugs": [{"start_s": 1.7773954133584746, "handle_deg": -66.11862514122069}],
                     "coasters": [{"x": 0.38, "y": 0.0, "yaw_deg": 80.04333191393714}], "targets": [0],
                     "speed_cm_s": 6.0},
                    {"light_tilt_deg": 20.3159, "light_azimuth_deg": -92.5248, "brightness": 1.0671,
                     "mug_rgb": [0.1467, 0.7123, 0.4513], "table_rgb": [0.6821, 0.7508, 0.7891]}),
    ("circle", 3): ({"task": "circle", "mugs": [{"start_s": 1.0204577478014176, "handle_deg": -43.675793062985036}],
                     "coasters": [{"x": 0.38, "y": 0.0, "yaw_deg": 143.84873890632494}], "targets": [0],
                     "speed_cm_s": 6.0},
                    {"light_tilt_deg": 3.0101, "light_azimuth_deg": 47.705, "brightness": 1.0173,
                     "mug_rgb": [0.5559, 0.1263, 0.3485], "table_rgb": [0.8155, 0.8032, 0.7684]}),
    ("circle", 2000009): ({"task": "circle", "mugs": [{"start_s": 1.3831534116182584,
                                                       "handle_deg": 62.15955139023621}],
                           "coasters": [{"x": 0.38, "y": 0.0, "yaw_deg": 144.89680889909}], "targets": [0],
                           "speed_cm_s": 6.0},
                          {"light_tilt_deg": 24.5965, "light_azimuth_deg": 124.4505, "brightness": 1.2838,
                           "mug_rgb": [0.8085, 0.2193, 0.6897], "table_rgb": [0.6857, 0.763, 0.7916]}),
    ("circle", 2000064): ({"task": "circle", "mugs": [{"start_s": 1.2855405511326277,
                                                       "handle_deg": 166.59236748473026}],
                           "coasters": [{"x": 0.38, "y": 0.0, "yaw_deg": -123.62722892300458}], "targets": [0],
                           "speed_cm_s": 6.0},
                          {"light_tilt_deg": 19.8535, "light_azimuth_deg": 71.0177, "brightness": 1.0861,
                           "mug_rgb": [0.5747, 0.1591, 0.1618], "table_rgb": [0.8168, 0.788, 0.8133]}),
}


# ---------------------------------------------------------------------------------------------------- one mug
@pytest.mark.parametrize("task", ["table", "circle"])
def test_one_mug_layouts_and_appearance_as_v010(task):
    """Layouts as in v0.1.0 (on the belt apart from the coaster's position, now drawn after everything else); the
    default look keeps v0.1.0's mug colour (only the mug colours vary), and appearance="all" gives v0.1.0's full
    look."""
    env = GeniacEnv(task, cameras=None)
    full = GeniacEnv(task, cameras=None, appearance="all")
    for (t, seed), (layout, look) in V010.items():
        if t != task:
            continue
        _, info = env.reset(seed=seed)
        assert _old_coaster_xy(info["layout"], env.task.ranges) == layout, seed
        assert info["appearance"] == {"mug_rgb": look["mug_rgb"]}, seed
        _, info = full.reset(seed=seed)
        assert _old_coaster_xy(info["layout"], env.task.ranges) == layout and info["appearance"] == look, seed


def _old_coaster_xy(layout: dict, ranges) -> dict:
    """A belt layout with its coasters put back to the centre, where the coaster stood in v0.1.0, after checking
    that they stand in their region (everything else of a seed's layout is unchanged); a table layout as it is."""
    if layout["task"] != "circle":
        return layout
    out = {**layout, "coasters": [dict(c) for c in layout["coasters"]]}
    radius = ranges.coaster_region_radius[len(out["coasters"]) - 1]
    for c in out["coasters"]:
        assert math.dist((c["x"], c["y"]), ranges.coaster_xy) <= radius
        c["x"], c["y"] = ranges.coaster_xy
    return out


@pytest.mark.parametrize("task", ["table", "circle"])
def test_policy_interface_same_for_every_number_of_mugs(task):
    spaces = []
    for n in (1, 2, 3):
        env = GeniacEnv(task, n_mugs=n)  # spaces only: nothing is rendered before reset
        spaces.append((env.observation_space, env.action_space))
    for obs_space, act_space in spaces[1:]:
        assert obs_space == spaces[0][0]
        assert act_space == spaces[0][1] and act_space.shape == (16,)
    with pytest.raises(ValueError):
        GeniacEnv(task, cameras=None, n_mugs=4)


# ---------------------------------------------------------------------------------------------------- samplers
def _check_table(lay: dict, r) -> None:
    mugs = [(m["x"], m["y"]) for m in lay["mugs"]]
    coasters = [(c["x"], c["y"]) for c in lay["coasters"]]
    for p in mugs + coasters:
        assert r.x[0] <= p[0] <= r.x[1] and r.y[0] <= p[1] <= r.y[1]
    for a in mugs:
        for c in coasters:
            assert math.dist(a, c) >= r.min_mug_coaster
    for group, d_min in ((mugs, r.min_mug_mug), (coasters, r.min_coaster_coaster)):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                assert math.dist(group[i], group[j]) >= d_min


@pytest.mark.parametrize("n", [2, 3])
def test_table_sampler_keeps_every_distance(n):
    env = GeniacEnv("table", cameras=None, n_mugs=n)
    r = env.task.ranges
    for seed in range(1000):
        _, info = env.reset(seed=seed)
        lay = info["layout"]
        assert len(lay["mugs"]) == len(lay["coasters"]) == n
        _check_table(lay, r)
        assert env.robot_clearance() >= r.spawn_clearance


@pytest.mark.parametrize("n", [1, 2, 3])
def test_circle_sampler_spacing_and_coaster_region(n):
    """The mugs keep their spacing along the belt; every coaster stands in its disc, clear of the belt, and the
    coasters are far enough apart that a mug centre on one coaster is outside every other coaster's 10 cm zone;
    the coasters cover their disc."""
    env = GeniacEnv("circle", cameras=None, n_mugs=n)
    r = env.task.ranges
    length = 2 * math.pi * RADIUS
    radius = r.coaster_region_radius[n - 1]
    assert radius + COASTER_RADIUS <= INNER_EDGE - 0.005  # 5 mm or more between a coaster and the belt
    assert r.min_coaster_coaster >= COASTER_RADIUS + ZONE
    centre = np.array(r.coaster_xy)
    pts_all = []
    for seed in range(1000):
        lay = env.task.sample(np.random.default_rng(seed), env)
        s = [m.start_s for m in lay.mugs]
        for i in range(n):
            for j in range(i + 1, n):
                d = abs(s[i] - s[j]) % length
                assert min(d, length - d) >= r.min_mug_arc
        pts = [np.array([c.x, c.y]) for c in lay.coasters]
        for p in pts:
            assert np.linalg.norm(p - centre) <= radius
        for i in range(n):
            for j in range(i + 1, n):
                assert np.linalg.norm(pts[i] - pts[j]) >= r.min_coaster_coaster
        pts_all += pts
    d = np.array([np.linalg.norm(p - centre) for p in pts_all])
    a = np.array([math.atan2(p[1] - centre[1], p[0] - centre[0]) for p in pts_all])
    assert d.max() > 0.97 * radius and np.histogram(a, bins=8, range=(-math.pi, math.pi))[0].min() > 0.08 * len(a)
    if n == 1:  # uniform over the disc: a quarter of the positions within half the radius
        assert abs(np.mean(d < 0.5 * radius) - 0.25) < 0.03


# Belt layouts with several mugs as drawn when the coasters stood on a ring around the centre (the mugs' start
# positions and handles, the coasters' marks, the belt speed and the models): the coaster positions are drawn after
# these and leave them unchanged.
RING_BELT = {
    (2, None, 2100003): ([(0.18718461354799992, -81.88051963293748), (1.0342644267937002, 46.84026503669645)],
                         [-115.35238139450104, 56.65841455866427], 6.0, ["mug_hex", "mug_hex"]),
    (3, None, 2200005): ([(0.8477760813632697, 82.37432236719154), (1.1318697435064569, 59.681003920371204),
                          (1.4344409983372446, -26.73155880081728)],
                         [7.897013644490034, 72.54179097005587, -57.36618790728633], 6.0, ["mug_hex"] * 3),
    (3, "random", 2270001): ([(0.317831038930771, -147.51359886311633), (1.1259875764337128, 134.86406421735683),
                              (1.4670791380707842, -109.79442846964338)],
                             [-113.43620748444827, 119.49469988186176, 106.22206998917953], 6.0,
                             ["mug_hex", "teacup", "round_mug"]),
}


def test_circle_coaster_positions_leave_the_rest_of_a_seed_unchanged():
    """The coaster positions are the last draws of a belt layout: the mugs, the coaster marks, the belt speed and
    the models of a seed are those drawn with the coaster ring; with a one-mug region of radius 0 the coaster stands
    at the centre, as in v0.1.0; a region that reaches the belt is refused."""
    for (n, mugs, seed), (mug_draws, yaws, speed, models) in RING_BELT.items():
        env = GeniacEnv("circle", cameras=None, n_mugs=n, mugs=mugs)
        _, info = env.reset(seed=seed)
        lay = info["layout"]
        assert [(m["start_s"], m["handle_deg"]) for m in lay["mugs"]] == mug_draws
        assert [c["yaw_deg"] for c in lay["coasters"]] == yaws and lay["speed_cm_s"] == speed
        assert list(env.mug_models) == models
    env = GeniacEnv("circle", cameras=None)
    fixed = GeniacEnv("circle", cameras=None, layout_ranges={"coaster_region_radius": (0.0, 0.13, 0.155)})
    for seed in [s for t, s in V010 if t == "circle"]:
        _, a = env.reset(seed=seed)
        _, b = fixed.reset(seed=seed)
        assert b["layout"] == V010[("circle", seed)][0]
        assert {**a["layout"], "coasters": None} == {**b["layout"], "coasters": None}
    with pytest.raises(ValueError, match="on the belt"):
        GeniacEnv("circle", cameras=None, layout_ranges={"coaster_region_radius": (0.19, 0.13, 0.155)})


@pytest.mark.parametrize("task", ["table", "circle"])
@pytest.mark.parametrize("n", [2, 3])
def test_same_seed_same_layout(task, n):
    env = GeniacEnv(task, cameras=None, n_mugs=n)
    _, a = env.reset(seed=41)
    _, b = env.reset(seed=41)
    _, c = env.reset(seed=42)
    assert a["layout"] == b["layout"] and a["appearance"] == b["appearance"]
    assert c["layout"] != a["layout"]


# ---------------------------------------------------------------------------------------------------- appearance
def test_each_mug_has_its_own_colour_and_the_first_is_unchanged():
    one = appearance_mod.sample(np.random.default_rng(5), appearance_mod.AppearanceRanges())
    three = appearance_mod.sample(np.random.default_rng(5), appearance_mod.AppearanceRanges(), 3)
    assert {k: three[k] for k in one} == one  # light, table and first mug as with one mug
    assert len(three["mug_rgbs"]) == 3 and three["mug_rgbs"][0] == one["mug_rgb"]
    assert three["mug_rgbs"][1] != three["mug_rgbs"][2]
    env = GeniacEnv("table", cameras=None, n_mugs=3)
    _, info = env.reset(seed=3)
    m = env.model
    for k, rgb in enumerate(env.look["mug_rgbs"]):
        for mat in env._appearance.mats_of_mug[k]:
            assert np.allclose(m.mat_rgba[mat, :3], rgb)
    assert len(info["appearance"]["mug_rgbs"]) == 3


# ---------------------------------------------------------------------------------------------------- pairing
def test_pairing_far_mug_never_changes_a_settled_mug():
    rng = np.random.default_rng(0)
    for _ in range(200):
        far = rng.uniform(ZONE, 1.0, 3)  # mug 1 outside every zone, anywhere
        dist = np.array([[0.30, 0.012, 0.40], far, [0.5, 0.6, 0.03]])
        assert pair_by_outcome(dist, ZONE)[0] == 1
        assert pair_by_outcome(dist, ZONE)[2] == 2


def test_pairing_two_mugs_in_one_zone_closer_one_wins():
    dist = np.array([[0.05, 0.50], [0.03, 0.45]])
    assert pair_by_outcome(dist, ZONE) == [1, 0]
    dist = np.array([[0.02, 0.50], [0.05, 0.45]])
    assert pair_by_outcome(dist, ZONE) == [0, 1]


def test_pairing_three_mugs_and_ties():
    dist = np.array([[0.50, 0.40, 0.01], [0.05, 0.30, 0.60], [0.70, 0.80, 0.90]])
    assert pair_by_outcome(dist, ZONE) == [2, 0, 1]
    assert pair_by_outcome(np.full((3, 3), 0.5), ZONE) == [0, 1, 2]  # nothing near a coaster: index order
    # a pairing that takes the nearest coaster for each mug in turn would give mug 0 coaster 0 and mug 1 coaster 1;
    # the smallest sum gives mug 0 coaster 1 and mug 1 coaster 0
    dist = np.array([[0.01, 0.02, 0.5], [0.03, 0.05, 0.5], [0.5, 0.5, 0.5]])
    assert pair_by_outcome(dist, ZONE) == [1, 0, 2]


def test_pairing_zones_of_the_layouts():
    """Table: the coasters' 10 cm zones never overlap. Belt (17 cm apart): they may, but only more than 7 cm from both
    centres; a mug whose base centre is over a coaster is outside every other zone."""
    table, circle = GeniacEnv("table", cameras=None).task.ranges, GeniacEnv("circle", cameras=None).task.ranges
    assert table.min_coaster_coaster > 2 * ZONE
    assert circle.min_coaster_coaster - ZONE > COASTER_RADIUS
    assert scoring_cfg().place_zero_dist == ScoringCfg().place_zero_dist == ZONE


def test_pairing_mug_between_two_coasters():
    # Coasters 17 cm apart (the belt's smallest spacing); mug 0 halfway, 8.5 cm from each, mug 1 far away: mug 0 is
    # scored on the first coaster of equal distance, which gives the same points as the other.
    mid = [[0.085, 0.085], [0.40, 0.40]]
    assert pair_by_outcome(np.array(mid), ZONE) == [0, 1]
    # Slightly nearer the second coaster: it takes that one.
    assert pair_by_outcome(np.array([[0.086, 0.084], [0.40, 0.40]]), ZONE) == [1, 0]
    # Mug 1 set down on the first coaster: mug 0 moves to the second, both keep their own distance.
    assert pair_by_outcome(np.array([[0.084, 0.086], [0.01, 0.18]]), ZONE) == [1, 0]


def test_pairing_two_mugs_near_one_coaster():
    # Mug 0 at 3 cm, mug 1 at 8 cm from coaster 0; coaster 1 is beyond both zones: the closer mug has the coaster.
    assert pair_by_outcome(np.array([[0.03, 0.25], [0.08, 0.30]]), ZONE) == [0, 1]
    assert pair_by_outcome(np.array([[0.08, 0.30], [0.03, 0.25]]), ZONE) == [1, 0]


def test_pairing_gives_the_most_distance_points():
    """With coasters at least 17 cm apart (the smallest spacing of both scenes), the pairing by the smallest sum of
    capped distances is also a pairing with the most points of the distance part (full up to 1 cm, none from
    10 cm)."""
    import itertools

    import torch

    from geniac_sim.scoring import place_fraction

    cfg = ScoringCfg()

    def frac(d):
        return float(place_fraction(torch.tensor(d, dtype=torch.float64), cfg.place_full_dist, cfg.place_zero_dist,
                                    torch.tensor(False), cfg.place_coaster_share)) if d < ZONE else 0.0

    rng = np.random.default_rng(0)
    checked = 0
    while checked < 3000:
        n = int(rng.integers(2, 4))
        coasters = rng.uniform(-0.25, 0.25, (n, 2))
        if any(np.linalg.norm(coasters[i] - coasters[j]) < 0.17 for i in range(n) for j in range(i)):
            continue
        mugs = coasters[rng.integers(0, n, n)] + rng.normal(0.0, 0.05, (n, 2))
        if any(np.linalg.norm(mugs[i] - mugs[j]) < 0.06 for i in range(n) for j in range(i)):
            continue  # two mug centres closer than any two mugs can stand
        dist = np.linalg.norm(mugs[:, None, :] - coasters[None, :, :], axis=-1)
        chosen = pair_by_outcome(dist, ZONE)
        best = max(sum(frac(dist[i, j]) for i, j in enumerate(p)) for p in itertools.permutations(range(n)))
        assert sum(frac(dist[i, j]) for i, j in enumerate(chosen)) == pytest.approx(best, abs=1e-12)
        checked += 1


def _settle_on(env, i: int, j: int, offset=(0.0, 0.0)):
    c, cq = env.coaster_pose(j)
    yaw = math.degrees(2 * math.atan2(cq[3], cq[0]))
    env.set_mug_pose(i, (c[0] + offset[0], c[1] + offset[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0005), quat_z(yaw))


def test_env_pairing_follows_the_outcome_and_ignores_a_carried_mug():
    env = GeniacEnv("table", cameras=None, n_mugs=3)
    env.reset(seed=11)
    assert env.mug_targets() == [0, 1, 2]  # every mug outside every zone at the start (layout spacing)
    _settle_on(env, 0, 2)
    _settle_on(env, 2, 0)
    assert env.mug_targets() == [2, 1, 0]
    # A mug carried over a coaster, closer to its centre than the mug standing on it, does not take the coaster:
    # only a mug within the height range of a placement counts as in the zone.
    _settle_on(env, 0, 2, offset=(0.03, 0.0))
    c, _ = env.coaster_pose(2)
    env.set_mug_pose(1, (c[0] + 0.01, c[1], TABLE_TOP_Z + 0.20), quat_z(0.0))
    assert env.mug_targets() == [2, 1, 0]
    # Set down there, it is the closer of the two and takes it.
    env.set_mug_pose(1, (c[0] + 0.01, c[1], TABLE_TOP_Z + COASTER_THICKNESS + 0.0005), quat_z(0.0))
    assert env.mug_targets()[1] == 2


# ---------------------------------------------------------------------------------------------------- scoring
@pytest.mark.parametrize("n", [1, 2, 3])
def test_episode_length_and_time_bonus_scale_with_mugs(n):
    env = GeniacEnv("table", cameras=None, n_mugs=n)
    assert env.episode_s == 30.0 * n and env.max_steps == 900 * n
    assert (env.scoring.time_full_s, env.scoring.time_zero_s) == (10.0 * n, 30.0 * n)
    assert scoring_cfg({"time_full_s": 5.0}, n).time_full_s == 5.0  # an override is used as given
    assert GeniacEnv("table", cameras=None, n_mugs=n, episode_s=12.0).max_steps == 360
    assert policy_time_limit(env.episode_s) == 60.0 * n


def _run_scenario(n: int, moves: dict, steps: int, seed: int = 11, **kw):
    """Hold the start pose; at step k put mug i on coaster j (moves = {k: [(i, j), ...]}); return the last info."""
    env = GeniacEnv("table", cameras=None, n_mugs=n, episode_s=steps / 30, **kw)
    obs, _ = env.reset(seed=seed)
    a = obs["state"].copy()
    a[14:] = 0.0
    info = None
    for k in range(steps):
        for i, j, *offset in moves.get(k, []):
            _settle_on(env, i, j, *offset)
        obs, _, _, truncated, info = env.step(a)
    assert truncated
    return info


def test_placed_mug_keeps_its_credit_and_time_while_another_waits():
    info = _run_scenario(2, {0: [(0, 1)]}, 75)
    a, b = info["mugs"]
    assert a["placed"] and a["upright"] and a["handle_frac"] == pytest.approx(1.0) and a["coaster"] == 1
    assert a["time_to_place_s"] == pytest.approx(1 / 30, abs=0.07) and a["time_frac"] == pytest.approx(1.0)
    w = env_weights()
    assert a["score"] == pytest.approx(w.w_place + w.w_upright + w.w_handle + w.w_time, abs=1e-5)
    assert b["score"] == 0.0 and b["coaster"] == 0
    assert info["score"] == pytest.approx((a["score"] + b["score"]) / 2)
    assert not info["placed"] and info["place_frac"] == pytest.approx(0.5) and info["time_to_place_s"] is None
    # the second mug placed later leaves the first one's time unchanged
    info2 = _run_scenario(2, {0: [(0, 1)], 45: [(1, 0)]}, 90)
    assert info2["mugs"][0]["time_to_place_s"] == a["time_to_place_s"]
    assert info2["mugs"][1]["time_to_place_s"] == pytest.approx(1.5 + 1 / 30, abs=0.07)
    assert info2["placed"] and info2["time_to_place_s"] == info2["mugs"][1]["time_to_place_s"]


def test_each_mug_earns_its_own_share_of_the_place_points():
    # Mug 0 set down 3.5 cm from the centre of coaster 1 (34.44 of 40 place points); mug 1 8 cm from coaster 0, where
    # it rests slightly tilted on the rim with one side on the table (only the distance part). Upright, handle and
    # time of each mug are scaled by its own share.
    info = _run_scenario(2, {0: [(0, 1, (0.035, 0.0)), (1, 0, (0.08, 0.0))]}, 60)
    w = env_weights()
    a, b = info["mugs"]
    assert [a["coaster"], b["coaster"]] == [1, 0]
    assert 100.0 * w.w_place * a["place_frac"] == pytest.approx(34.44, abs=0.01)
    assert a["on_coaster"] and not b["on_coaster"]
    assert COASTER_RADIUS < b["place_dist"] < ZONE
    assert b["place_frac"] == pytest.approx(0.5 * (ZONE - b["place_dist"]) / (ZONE - 0.01), abs=1e-6)
    for mug in (a, b):
        assert mug["upright"] and mug["time_frac"] == pytest.approx(1.0)
        share = w.w_place + w.w_upright + w.w_handle * mug["handle_frac"] + w.w_time
        assert mug["score"] == pytest.approx(mug["place_frac"] * share, abs=1e-5)
    assert info["score"] == pytest.approx((a["score"] + b["score"]) / 2) and not info["placed"]


def test_swapping_coasters_gives_the_same_score():
    straight = _run_scenario(2, {0: [(0, 0)], 30: [(1, 1)]}, 75)
    swapped = _run_scenario(2, {0: [(0, 1)], 30: [(1, 0)]}, 75)
    assert [m["coaster"] for m in straight["mugs"]] == [0, 1]
    assert [m["coaster"] for m in swapped["mugs"]] == [1, 0]
    assert swapped["score"] == pytest.approx(straight["score"], abs=1e-6) and straight["placed"]
    fixed = _run_scenario(2, {0: [(0, 1)], 30: [(1, 0)]}, 75, pairing="fixed")
    assert fixed["score"] == 0.0  # with pairing="fixed" mug 0 counts only on coaster 0


def test_score_over_mugs_sum():
    mean = _run_scenario(2, {0: [(0, 1)]}, 45)
    total = _run_scenario(2, {0: [(0, 1)]}, 45, score_over_mugs="sum")
    assert total["score"] == pytest.approx(2 * mean["score"])


def env_weights():
    return scoring_cfg()
