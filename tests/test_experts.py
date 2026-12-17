"""Smoke tests of the scripted experts (no cameras; a few seconds per episode).

The seeds below are ones where the expert succeeds on macOS (Apple silicon). Contact
physics is chaotic, so on another platform a single borderline episode may differ; the tests allow one miss.
"""

from __future__ import annotations

import pytest

from geniac_sim.env import GeniacEnv
from geniac_sim.rollout import run_expert

KNOWN = {"table": [2, 10, 13, 14], "circle": [0, 2, 222, 227]}


@pytest.mark.parametrize("task", ["table", "circle"])
def test_expert_completes_episodes(task):
    env = GeniacEnv(task, cameras=None)
    results = [run_expert(env, seed) for seed in KNOWN[task]]
    assert sum(r["success"] for r in results) >= len(results) - 1, results
    for r in results:
        if r["success"]:
            assert r["score"] >= 0.999 and r["lifted"] and r["placed"] and r["upright"]


def test_expert_is_deterministic():
    env = GeniacEnv("table", cameras=None)
    a, b = run_expert(env, 7), run_expert(env, 7)
    assert {k: a[k] for k in ("score", "steps", "time_to_place_s")} == {k: b[k] for k in ("score", "steps",
                                                                                          "time_to_place_s")}


def test_circle_expert_skips_layouts_without_plan():
    env = GeniacEnv("circle", cameras=None)
    r = run_expert(env, 1)  # no grasp window for this layout: the expert stays home
    assert r["expert"]["plan"] is None and r["score"] == 0.0 and r["steps"] <= 20
    assert r["no_grasp_window"]
    assert not run_expert(env, KNOWN["circle"][0])["no_grasp_window"]
    assert not run_expert(GeniacEnv("table", cameras=None), 0)["no_grasp_window"]


def test_two_mug_table_expert_places_both_and_runs_match_trials():
    """The several-mug expert runs only candidates whose trial on a copy of the simulation succeeded; the run repeats
    the trial, so every mug it started on ends placed."""
    env = GeniacEnv("table", cameras=None, n_mugs=2)
    r = run_expert(env, 1100004)  # both mugs placed on macOS (Apple silicon)
    runs = r["expert"]["runs"]
    assert runs and r["mugs_placed"] == len(runs)
    assert len({run["coaster"] for run in runs}) == len(runs)
    for run in runs:
        assert r["mugs"][run["mug"]]["all_stages"] and r["mugs"][run["mug"]]["coaster"] == run["coaster"]


TEACUP = {"table": [0, 2, 13, 14], "circle": [5, 9, 18, 25]}  # the teacup script succeeds here (macOS, Apple silicon)


@pytest.mark.parametrize("task", ["table", "circle"])
def test_expert_places_the_teacup(task):
    """The scripts take the grasp from the mug model: the teacup is pinched across its round body from any
    heading."""
    env = GeniacEnv(task, cameras=None, mugs="teacup")
    results = [run_expert(env, seed) for seed in TEACUP[task]]
    assert sum(r["success"] for r in results) >= len(results) - 1, results
    for r in results:
        assert r["mugs"][0]["model"] == "teacup" and r["expert"]["model"] == "teacup"
        if r["success"]:
            assert r["score"] >= 0.999 and r["placed"] and r["upright"]


def test_two_mug_expert_with_mixed_models():
    """A teacup and the default mug in one episode: each run uses its mug's grasps, and both end placed."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs=["teacup", "mug_hex"])
    r = run_expert(env, 3)  # both mugs placed on macOS (Apple silicon)
    assert [mg["model"] for mg in r["mugs"]] == ["teacup", "mug_hex"]
    runs = r["expert"]["runs"]
    assert runs and r["mugs_placed"] == len(runs)
    for run in runs:
        assert r["mugs"][run["mug"]]["all_stages"] and r["mugs"][run["mug"]]["coaster"] == run["coaster"]
