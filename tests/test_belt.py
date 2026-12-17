"""Belt speed profiles of the circular belt: the default path, exact travel, reversal, closed-loop speed changes,
determinism, spacing of several mugs, the published belt motions of the evaluation, and the circle expert's handling
of profiles it cannot plan for."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geniac_sim import belt as belt_mod
from geniac_sim.env import GeniacEnv
from geniac_sim.experts.circle import CHANGED, NO_WINDOW, NOT_CONSTANT, NOT_FORWARD
from geniac_sim.rollout import run_expert
from geniac_sim.scene import PHYSICS_DT, SUBSTEPS, tilt_deg

KNOWN_CIRCLE = 0  # the circle expert succeeds on this seed (see test_experts.py)


def _hold(env, seed: int, steps: int, on_step=None):
    """Reset, hold the start pose with open grippers; return the qpos after every step."""
    obs, _ = env.reset(seed=seed)
    a = obs["state"].copy()
    a[14:] = 0.0
    out = []
    for k in range(steps):
        if on_step is not None:
            on_step(k)
        env.step(a)
        out.append(env.data.qpos.copy())
    return np.array(out)


def _pallet_error(env, i: int, pose) -> float:
    """Largest difference of pallet i's joint positions (x, y, yaw) from a pose (x, y, heading) [m, rad]."""
    q = env.data.qpos[env.task.belt.qadr[i]]
    d = q - np.asarray(pose, dtype=np.float64)
    d[2] = (d[2] + math.pi) % (2 * math.pi) - math.pi
    return float(np.max(np.abs(d)))


def _substep_time(k: int) -> float:
    """Time after physics step k (counted from 1) of an episode."""
    return (k // SUBSTEPS) / 30 + PHYSICS_DT * (k % SUBSTEPS)


def _offset_mm(env, i: int) -> float:
    """Horizontal distance of mug i from its pallet centre [mm]."""
    p, _ = env.mug_pose(i)
    x, y, _ = env.task.belt.pose(i, env.steps / 30)
    return 1000.0 * math.hypot(p[0] - x, p[1] - y)


# ---------------------------------------------------------------------------------------------------- default path
@pytest.mark.parametrize("n", [1, 2, 3])
def test_default_is_the_constant_speed_path(n):
    """belt_speed=None runs the layout's constant speed: the same episode, bit for bit, as an explicit constant speed
    or a single knot, and the pallets on the closed-form path s0 + v t at every physics step."""
    seeds = (0, 3, 2000009)
    for seed in seeds:
        env = GeniacEnv("circle", cameras=None, n_mugs=n)
        lay = env.reset(seed=seed)[1]["layout"]
        v = lay["speed_cm_s"] / 100.0
        starts = [m["start_s"] for m in lay["mugs"]]
        track = belt_mod.CircleTrack()
        seen = []
        count = [0]

        def check():  # after every physics step: each pallet at its closed-form pose of that time
            count[0] += 1
            t = _substep_time(count[0])
            for i, s0 in enumerate(starts):
                seen.append(_pallet_error(env, i, track.eval(np.remainder(s0 + v * t, track.L))))

        env.substep_callback = check
        q_none = _hold(env, seed, 150)
        env.substep_callback = None
        assert max(seen) < 1e-7  # integrated from the commanded velocity within each physics step
        q_float = _hold(GeniacEnv("circle", cameras=None, n_mugs=n, belt_speed=v * 100.0), seed, 150)
        q_knot = _hold(GeniacEnv("circle", cameras=None, n_mugs=n, belt_speed=[(0.0, v * 100.0)]), seed, 150)
        assert np.array_equal(q_none, q_float) and np.array_equal(q_none, q_knot)


# ---------------------------------------------------------------------------------------------------- travel
def test_travel_is_the_integral_of_the_profile():
    lin = belt_mod.make_profile([(1.0, 4.0), (3.0, 10.0), (3.0, -2.0), (5.0, 0.0)], 6.0)
    step = belt_mod.make_profile({"knots": [(1.0, 4.0), (3.0, 10.0), (5.0, 0.0)], "interp": "step"}, 6.0)

    def v_lin(t):  # cm/s, by hand
        if t < 1.0:
            return 4.0
        if t < 3.0:
            return 4.0 + 3.0 * (t - 1.0)
        if t < 5.0:
            return -2.0 + (t - 3.0)
        return 0.0

    def v_step(t):
        return 4.0 if t < 3.0 else 10.0 if t < 5.0 else 0.0

    # by hand: 4 * 1 + (4 + 10) / 2 * 2 + (-2 + 0) / 2 * 2 = 16 cm at 5 s, and nothing more after
    assert lin.travel(5.0) == pytest.approx(0.16, abs=1e-12) and lin.travel(9.0) == pytest.approx(0.16, abs=1e-12)
    assert step.travel(5.0) == pytest.approx(0.04 * 3 + 0.10 * 2, abs=1e-12)
    fine = np.linspace(0.0, 7.0, 700_001)
    for prof, v in ((lin, v_lin), (step, v_step)):
        speeds = np.array([v(t) for t in fine]) / 100.0
        numeric = np.concatenate([[0.0], np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * np.diff(fine))])
        assert np.max(np.abs(prof.travel(fine) - numeric)) < 1e-6
        for t in (0.5, 2.0, 3.0, 4.2, 6.0):
            assert prof.speed(t) == pytest.approx(v(t) / 100.0)

    calls = []

    def f(t):
        calls.append(t)
        return 5.0 + 3.0 * math.sin(t)

    sampled = belt_mod.make_profile(f, 6.0)
    t = 2.0 + 0.5 / 30  # in the middle of control step 60
    expect = sum(5.0 + 3.0 * math.sin(k / 30) for k in range(60)) / 30 / 100 + (5.0 + 3.0 * math.sin(2.0)) / 100 * (
        0.5 / 30)
    assert sampled.travel(t) == pytest.approx(expect, abs=1e-12)
    assert sampled.speed(t) == pytest.approx((5.0 + 3.0 * math.sin(2.0)) / 100)
    assert calls == [k / 30 for k in range(61)]  # once per control step, at its start


@pytest.mark.parametrize("profile", [
    [(0.0, 6.0), (1.0, 0.0), (2.0, -9.0)],
    {"knots": [(0.0, 3.0), (0.7, 12.0), (1.4, 0.0), (2.1, -6.0)], "interp": "step"},
    lambda t: 10.0 * math.sin(3.0 * t),
])
def test_pallets_follow_the_integrated_travel(profile):
    """At every physics step each pallet is at its start plus the profile's travel: no drift through stops,
    reversals and steps inside a control step."""
    env = GeniacEnv("circle", cameras=None, n_mugs=2, belt_speed=profile)
    worst = []
    count = [0]

    def check():
        count[0] += 1
        t = _substep_time(count[0])
        for i in range(2):
            worst.append(_pallet_error(env, i, env.task.belt.pose(i, t)))

    env.substep_callback = check
    _hold(env, 4, 120)
    assert max(worst) < 1e-7
    b = env.task.belt
    for i in range(2):
        s = (b.starts[i] + b.travel(4.0)) % b.track.L
        assert _pallet_error(env, i, b.track.eval(s)) < 1e-7
        assert _offset_mm(env, i) < 3.0  # the mug rides its pallet


def test_reversal_moves_the_mug_back():
    env = GeniacEnv("circle", cameras=None, belt_speed=[(0.0, 10.0), (2.0, 10.0), (2.0, -10.0)])
    _, info = env.reset(seed=3)
    s0 = info["layout"]["mugs"][0]["start_s"]
    _hold(env, 3, 120)  # 4 s: 20 cm forward, then 20 cm back
    b = env.task.belt
    assert b.travel(2.0) == pytest.approx(0.20) and b.travel(4.0) == pytest.approx(0.0, abs=1e-12)
    p, _ = env.mug_pose(0)
    x, y, _ = b.track.eval(s0)
    assert math.hypot(p[0] - x, p[1] - y) < 0.003  # back where it started, on its pallet
    assert env.privileged()["belt"]["speed_cm_s"] == pytest.approx(-10.0)


# ---------------------------------------------------------------------------------------------------- closed loop
def test_set_belt_speed_mid_episode():
    env = GeniacEnv("circle", cameras=None)
    obs, _ = env.reset(seed=0)
    a = obs["state"].copy()
    for _ in range(30):
        env.step(a)
    b = env.task.belt
    before = [b.pose(i, 1.0) for i in range(1)]
    env.set_belt_speed(25.0)
    env.set_belt_speed(-10.0)  # a second call at the same step replaces the first
    assert [b.pose(i, 1.0) for i in range(1)] == pytest.approx(before)  # no jump at the change
    assert env.privileged()["belt"]["speed_cm_s"] == pytest.approx(-10.0)
    for _ in range(30):
        env.step(a)
    assert env.privileged()["belt"]["travel_m"] == pytest.approx(0.06 * 1.0 - 0.10 * 1.0, abs=1e-12)
    assert _offset_mm(env, 0) < 3.0
    env.set_belt_speed(0.0)
    for _ in range(15):
        env.step(a)
    assert env.privileged()["belt"]["travel_m"] == pytest.approx(-0.04, abs=1e-12)  # stopped
    env.reset(seed=0)  # reset restores the profile
    assert env.privileged()["belt"]["speed_cm_s"] == pytest.approx(6.0) and env.task.belt.revision == 0
    with pytest.raises(ValueError):
        GeniacEnv("table", cameras=None).set_belt_speed(5.0)


def test_same_profile_same_episode():
    def f(t):
        return 8.0 if int(t * 3) % 2 else -4.0

    runs = []
    for _ in range(2):
        env = GeniacEnv("circle", cameras=None, n_mugs=2, belt_speed=f)
        runs.append(_hold(env, 21, 90, on_step=lambda k, env=env: k == 40 and env.set_belt_speed(12.0)))
    assert np.array_equal(runs[0], runs[1])


def test_several_mugs_keep_their_spacing():
    env = GeniacEnv("circle", cameras=None, n_mugs=3,
                    belt_speed={"knots": [(0.0, 15.0), (1.5, 0.0), (2.5, -15.0)], "interp": "step"})
    _, info = env.reset(seed=8)
    starts = [m["start_s"] for m in info["layout"]["mugs"]]
    _hold(env, 8, 120)
    b = env.task.belt
    for i in range(3):
        assert (b.s_at(i, 4.0) - b.s_at(0, 4.0)) % b.track.L == pytest.approx((starts[i] - starts[0]) % b.track.L)
        assert _offset_mm(env, i) < 3.0


def test_invalid_profiles():
    with pytest.raises(ValueError):
        GeniacEnv("circle", cameras=None, belt_speed=[(1.0, 5.0), (0.5, 5.0)])  # times decrease
    with pytest.raises(ValueError):
        GeniacEnv("circle", cameras=None, belt_speed=float("nan"))
    with pytest.raises(ValueError):
        GeniacEnv("circle", cameras=None, belt_speed={"knots": [(0, 5)], "interp": "cubic"})
    with pytest.raises(ValueError):
        GeniacEnv("circle", cameras=None, belt_speed={"points": [(0, 5)]})
    with pytest.raises(ValueError):
        GeniacEnv("table", cameras=None, belt_speed=5.0)


# ---------------------------------------------------------------------------------------------------- published motions
# The published belt motions of the evaluation, by hand from their description: (time [s], speed [cm/s]) samples and
# the travel at 30 s [cm]. Speed changes start at the stated time and ramp at 50 cm/s² (6 cm/s to 0 in 0.12 s, 6 to
# -6 cm/s in 0.24 s); a symmetric ramp travels as an instant change at its middle.
PUBLISHED = {
    "constant": ([(0.0, 6.0), (15.0, 6.0), (29.9, 6.0)], 6.0 * 30),
    "backward": ([(0.0, -6.0), (15.0, -6.0), (29.9, -6.0)], -6.0 * 30),
    "stop_and_go": ([(2.0, 6.0), (4.06, 3.0), (5.0, 0.0), (6.06, 3.0), (8.0, 6.0), (11.0, 0.0), (14.0, 6.0),
                     (17.0, 0.0), (20.0, 6.0), (23.0, 0.0), (24.06, 3.0), (26.0, 6.0), (29.9, 6.0)],
                    6.0 * (30 - 4 * 2)),  # four stops of 2 s
    "reversal": ([(2.0, 6.0), (5.12, 0.0), (10.0, -6.0), (15.12, 0.0), (20.0, 6.0), (29.9, 6.0)],
                 6.0 * 5.12 - 6.0 * 10.0 + 6.0 * 14.88),  # 60 cm
    "fast": ([(0.0, 30.0), (15.0, 30.0), (29.9, 30.0)], 30.0 * 30),
}


def test_published_profiles_are_the_files_of_the_package():
    assert belt_mod.PROFILE_NAMES == tuple(PUBLISHED)
    for name in PUBLISHED:
        spec = belt_mod.named_profile(name)
        assert spec["interp"] == "linear"  # loads as --belt-profile FILE.json
        # the motions that change over time repeat every 30 s; the constant speeds repeat as they are
        assert set(spec) == ({"knots", "interp", "period"} if name in REPEATING else {"knots", "interp"})
        assert spec.get("period", 30.0) == 30.0
    with pytest.raises(ValueError):
        belt_mod.named_profile("constant.json")


@pytest.mark.parametrize("name", list(PUBLISHED))
def test_published_profile_speeds_ramps_and_travel(name):
    samples, travel_cm = PUBLISHED[name]
    spec = belt_mod.named_profile(name)
    prof = belt_mod.make_profile(spec, 6.0)
    for t, v in samples:
        assert prof.speed(t) == pytest.approx(v / 100.0, abs=1e-12), t
    assert prof.travel(30.0) == pytest.approx(travel_cm / 100.0, abs=1e-12)
    fine = np.linspace(0.0, 90.0, 90_001)  # also the 60 s and 90 s episodes of two and three mugs
    assert max(abs(prof.speed(t)) for t in fine) <= 0.30
    k = np.asarray(spec["knots"], dtype=np.float64)
    dt, dv = np.diff(k[:, 0]), np.diff(k[:, 1])
    assert np.all(dt > 0)  # no instant changes
    assert np.allclose(np.abs(dv[dv != 0] / dt[dv != 0]), 50.0, rtol=1e-9)  # every change ramps at 50 cm/s²
    assert k[-1, 1] == k[0, 1] and prof.speed(30.0) == prof.speed(29.999)  # none at the repeat either


# Every published motion repeats every 30 s: an episode with two (three) mugs runs it two (three) times. By hand from
# the description: stop and go stops for 2 s from 34, 40, 46, 52 s and from 64, 70, 76, 82 s; reversal runs -6 cm/s
# from 35 s and +6 cm/s from 45 s, again from 65 s and 75 s.
REPEATING = ("stop_and_go", "reversal")
LATER = {
    "stop_and_go": [(30.0, 6.0), (33.9, 6.0), (34.06, 3.0), (35.0, 0.0), (36.06, 3.0), (38.0, 6.0), (41.0, 0.0),
                    (44.0, 6.0), (47.0, 0.0), (50.0, 6.0), (53.0, 0.0), (56.0, 6.0), (59.9, 6.0), (60.0, 6.0),
                    (65.0, 0.0), (68.0, 6.0), (71.0, 0.0), (77.0, 0.0), (83.0, 0.0), (86.0, 6.0), (89.9, 6.0)],
    "reversal": [(30.0, 6.0), (34.9, 6.0), (35.12, 0.0), (36.0, -6.0), (44.9, -6.0), (45.12, 0.0), (46.0, 6.0),
                 (59.9, 6.0), (60.0, 6.0), (64.9, 6.0), (66.0, -6.0), (74.9, -6.0), (76.0, 6.0), (89.9, 6.0)],
}


@pytest.mark.parametrize("name", list(PUBLISHED))
def test_published_profile_repeats_every_30_s(name):
    _, travel_cm = PUBLISHED[name]
    prof = belt_mod.make_profile(belt_mod.named_profile(name), 6.0)
    first = np.linspace(0.0, 30.0, 3001, endpoint=False)
    v1 = np.array([prof.speed(t) for t in first])
    for n in (1, 2):  # the second and the third period
        vn = np.array([prof.speed(t + 30.0 * n) for t in first])
        assert np.allclose(vn, v1, rtol=0.0, atol=1e-12)
        assert np.allclose(prof.travel(first + 30.0 * n), prof.travel(first) + n * travel_cm / 100.0, rtol=0.0,
                           atol=1e-12)
    for t, v in LATER.get(name, []):
        assert prof.speed(t) == pytest.approx(v / 100.0, abs=1e-12), t
    assert prof.travel(60.0) == pytest.approx(2 * travel_cm / 100.0, abs=1e-12)
    assert prof.travel(90.0) == pytest.approx(3 * travel_cm / 100.0, abs=1e-12)
    # a motion that changes over time is never constant from some time on (the circle expert does not plan for it)
    assert prof.constant_from(25.0) == (None if name in REPEATING else v1[0])


def test_period_of_a_knot_profile():
    prof = belt_mod.make_profile({"knots": [(0, 4.0), (2, 4.0), (3, 0.0)], "interp": "linear", "period": 5}, 6.0)
    assert prof.describe() == {"knots": [[0.0, 4.0], [2.0, 4.0], [3.0, 0.0]], "interp": "linear", "period": 5.0}
    per = 0.04 * 2 + 0.02  # 10 cm per period
    for t, v, d in ((1.0, 4.0, 0.04), (5.0, 4.0, per), (7.5, 2.0, per + 0.08 + 0.015), (9.0, 0.0, 2 * per),
                    (12.0, 4.0, 2 * per + 0.08)):
        assert prof.speed(t) == pytest.approx(v / 100.0, abs=1e-12), t
        assert prof.travel(t) == pytest.approx(d, abs=1e-12), t
    step = belt_mod.make_profile({"knots": [(0, 4.0), (2, 0.0)], "interp": "step", "period": 4}, 6.0)
    assert step.speed(5.0) == pytest.approx(0.04) and step.speed(7.0) == 0.0
    assert step.travel(10.0) == pytest.approx(0.08 * 2 + 0.08, abs=1e-12)
    for bad in (0, -1, float("inf"), 2.5):  # 2.5: a knot (3 s) after the end of the period
        with pytest.raises(ValueError):
            belt_mod.make_profile({"knots": [(0, 4.0), (3, 0.0)], "period": bad}, 6.0)


def test_published_profile_repeats_with_two_mugs():
    """A 60 s episode with two mugs at the start pose: the stop-and-go belt stops again from 34 s and travels twice
    the 30 s distance; both mugs stay on their pallets."""
    _, travel_cm = PUBLISHED["stop_and_go"]
    env = GeniacEnv("circle", cameras=None, n_mugs=2, belt_speed=belt_mod.named_profile("stop_and_go"))
    speeds = {}

    def on_step(k):
        if k in (1020, 1050, 1230):  # 34, 35 and 41 s
            speeds[k] = env.privileged()["belt"]["speed_cm_s"]

    _hold(env, 5, 1800, on_step)
    assert env.steps == env.max_steps == 1800
    assert speeds[1020] == pytest.approx(6.0) and speeds[1050] == pytest.approx(0.0, abs=1e-12)
    assert speeds[1230] == pytest.approx(0.0, abs=1e-12)
    assert env.privileged()["belt"]["travel_m"] == pytest.approx(2 * travel_cm / 100.0, abs=1e-9)
    assert max(_offset_mm(env, i) for i in range(2)) < 15.0


@pytest.mark.parametrize("name", list(PUBLISHED))
def test_published_profile_in_the_environment(name):
    """30 s with the arms at the start pose: the belt travels the profile's distance and the mug stays on its
    pallet."""
    samples, travel_cm = PUBLISHED[name]
    env = GeniacEnv("circle", cameras=None, belt_speed=belt_mod.named_profile(name))
    _hold(env, 5, 900)
    belt = env.privileged()["belt"]
    assert belt["travel_m"] == pytest.approx(travel_cm / 100.0, abs=1e-9)
    assert belt["speed_cm_s"] == pytest.approx(samples[-1][1])
    assert _offset_mm(env, 0) < 15.0 and tilt_deg(env.mug_pose(0)[1]) < 1.0


def test_tools_take_a_published_profile_by_name(tmp_path):
    from argparse import Namespace

    from geniac_sim.cli.common import belt_speed_arg

    def arg(profile):
        return belt_speed_arg(Namespace(belt_speed=None, belt_profile=profile), "circle")

    assert arg("reversal") == belt_mod.named_profile("reversal")
    own = tmp_path / "own.json"
    own.write_text('{"knots": [[0, 4], [10, 4], [12, 10]], "interp": "linear"}')
    assert arg(str(own)) == {"knots": [[0, 4], [10, 4], [12, 10]], "interp": "linear"}
    with pytest.raises(SystemExit):
        arg("no_such_motion")


# ---------------------------------------------------------------------------------------------------- expert
def test_circle_expert_plans_with_the_current_speed():
    env = GeniacEnv("circle", cameras=None)
    base = run_expert(env, KNOWN_CIRCLE)
    same = run_expert(GeniacEnv("circle", cameras=None, belt_speed=6.0), KNOWN_CIRCLE)
    assert {k: same[k] for k in ("score", "steps", "time_to_place_s")} == {k: base[k] for k in ("score", "steps",
                                                                                                 "time_to_place_s")}
    assert base["skipped"] is None and same["expert"]["plan"] == base["expert"]["plan"]
    # constant from the planning time on (0.5 s): planned with that speed
    later = run_expert(GeniacEnv("circle", cameras=None, belt_speed={"knots": [(0, 2.0), (0.2, 9.0)],
                                                                      "interp": "step"}), KNOWN_CIRCLE)
    assert later["skipped"] in (None, NO_WINDOW)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("profile,reason", [
    (lambda t: 6.0, NOT_CONSTANT),  # a function: the script cannot know that it stays constant
    ([(0.0, 6.0), (20.0, 6.0), (22.0, 9.0)], NOT_CONSTANT),
    (-6.0, NOT_FORWARD),
    (0.0, NOT_FORWARD),
])
def test_circle_expert_skips_profiles_it_cannot_plan(n, profile, reason):
    env = GeniacEnv("circle", cameras=None, n_mugs=n, belt_speed=profile)
    r = run_expert(env, KNOWN_CIRCLE if n == 1 else 2100004)
    assert r["skipped"] == reason and not r["no_grasp_window"] and not r["success"]
    assert r["steps"] <= 20  # decided at the planning time, nothing tried


def test_circle_expert_stops_when_the_speed_changes_after_planning():
    from geniac_sim.experts import make_expert

    env = GeniacEnv("circle", cameras=None)
    obs, _ = env.reset(seed=KNOWN_CIRCLE)
    expert = make_expert(env)
    expert.reset()
    for _ in range(60):
        obs, *_ = env.step(expert.act(obs))
    assert expert.plan is not None and not expert.done
    env.set_belt_speed(6.0)  # the same speed: the plan still fits
    obs, *_ = env.step(expert.act(obs))
    assert not expert.done
    env.set_belt_speed(9.0)
    obs, *_ = env.step(expert.act(obs))
    assert expert.done and expert.skip_reason == CHANGED
