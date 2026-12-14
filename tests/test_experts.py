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
