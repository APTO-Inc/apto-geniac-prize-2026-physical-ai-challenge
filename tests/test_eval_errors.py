"""A policy that fails scores 0 for the episode instead of stopping the evaluation."""

from __future__ import annotations

import time

import numpy as np

from geniac_sim.env import GeniacEnv
from geniac_sim.rollout import run_policy


class Hold:
    def reset(self) -> None:
        pass

    def act(self, observation: dict) -> np.ndarray:
        return observation["state"].copy()


class Raises(Hold):
    def act(self, observation: dict) -> np.ndarray:
        raise RuntimeError("boom")


class WrongShape(Hold):
    def act(self, observation: dict) -> np.ndarray:
        return np.zeros(15, dtype=np.float32)


class NotFinite(Hold):
    def act(self, observation: dict) -> np.ndarray:
        a = observation["state"].copy()
        a[0] = np.nan
        return a


class Slow(Hold):
    def act(self, observation: dict) -> np.ndarray:
        time.sleep(0.01)
        return observation["state"].copy()


def _env():
    return GeniacEnv("table", cameras=None, episode_s=1.0)


def test_working_policy_runs_the_whole_episode():
    r = run_policy(_env(), Hold(), seed=0)
    assert r["error"] is None and r["steps"] == 30


def test_errors_score_zero():
    for policy, text in ((Raises(), "raised RuntimeError"), (WrongShape(), "shape"), (NotFinite(), "not finite")):
        r = run_policy(_env(), policy, seed=0)
        assert r["score"] == 0.0 and not r["all_stages"] and text in r["error"], r["error"]


def test_time_limit_scores_zero():
    r = run_policy(_env(), Slow(), seed=0, time_limit_s=0.05)
    assert r["score"] == 0.0 and "exceeded the limit" in r["error"]


class SlowerThanTwoSeconds(Hold):
    def act(self, observation: dict) -> np.ndarray:
        time.sleep(0.08)  # 30 steps: 2.4 s
        return observation["state"].copy()


def test_default_time_limit_scales_with_the_episode_length():
    from geniac_sim.rollout import policy_time_limit

    assert policy_time_limit(30.0) == 60.0 and policy_time_limit(60.0) == 120.0 and policy_time_limit(90.0) == 180.0
    r = run_policy(_env(), SlowerThanTwoSeconds(), seed=0)  # a 1 s episode allows 60 s / 30 = 2 s
    assert r["score"] == 0.0 and "limit of 2 s" in r["error"]
    env = GeniacEnv("table", cameras=None, n_mugs=2, episode_s=1.0)
    r = run_policy(env, Raises(), seed=0)
    assert r["n_mugs"] == 2 and len(r["mugs"]) == 2 and r["mugs_placed"] == 0
