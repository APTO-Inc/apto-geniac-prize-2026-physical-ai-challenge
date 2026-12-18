"""A policy that fails ends its episode instead of stopping the evaluation. The episode is scored as the scene stands
after its last completed step; with no step completed (a failure in reset or in the first act) it scores 0."""

from __future__ import annotations

import time

import numpy as np
import pytest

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


def test_errors_on_the_first_act_score_zero():
    for policy, text, code in ((Raises(), "raised RuntimeError", "raised"), (WrongShape(), "shape", "bad_shape"),
                               (NotFinite(), "not finite", "not_finite")):
        r = run_policy(_env(), policy, seed=0)
        assert r["score"] == 0.0 and not r["all_stages"] and text in r["error"], r["error"]
        assert r["error_code"] == code and r["steps"] == 0


class RaisesInReset(Hold):
    def reset(self) -> None:
        raise RuntimeError("no model")


def test_error_in_reset_scores_zero():
    r = run_policy(_env(), RaisesInReset(), seed=0)
    assert r["score"] == 0.0 and r["steps"] == 0 and r["error_code"] == "raised" and "reset raised" in r["error"]


def test_time_limit_ends_the_episode():
    r = run_policy(_env(), Slow(), seed=0, time_limit_s=0.05)
    assert r["error_code"] == "time_limit" and "exceeded the limit" in r["error"]
    assert 0 < r["steps"] < 30  # the steps before the limit was passed were played; the act over it was not applied


class SlowerThanTwoSeconds(Hold):
    def act(self, observation: dict) -> np.ndarray:
        time.sleep(0.08)  # 30 steps: 2.4 s
        return observation["state"].copy()


def test_default_time_limit_scales_with_the_episode_length():
    from geniac_sim.rollout import policy_time_limit

    assert policy_time_limit(30.0) == 60.0 and policy_time_limit(60.0) == 120.0 and policy_time_limit(90.0) == 180.0
    r = run_policy(_env(), SlowerThanTwoSeconds(), seed=0)  # a 1 s episode allows 60 s / 30 = 2 s
    assert r["error_code"] == "time_limit" and "limit of 2 s" in r["error"] and r["steps"] < 30
    env = GeniacEnv("table", cameras=None, n_mugs=2, episode_s=1.0)
    r = run_policy(env, Raises(), seed=0)
    assert r["n_mugs"] == 2 and len(r["mugs"]) == 2 and r["mugs_placed"] == 0


# ------------------------------------------------------------------------------------------ scored as it stands
class Replay:
    """Plays recorded actions; at step ``fail_at`` it fails in the way given (``raise``, ``bad_shape``, ``slow``)."""

    def __init__(self, actions: list[np.ndarray], fail_at: int | None = None, how: str = "raise"):
        self.actions, self.fail_at, self.how = actions, fail_at, how

    def reset(self) -> None:
        self.k = 0

    def act(self, observation: dict) -> np.ndarray:
        k, self.k = self.k, self.k + 1
        if k == self.fail_at:
            if self.how == "raise":
                raise RuntimeError("boom")
            if self.how == "bad_shape":
                return np.zeros(15, dtype=np.float32)
            time.sleep(0.3)  # "slow": over the time limit the test sets
        return self.actions[min(k, len(self.actions) - 1)]


@pytest.fixture(scope="module")
def expert_episode():
    """The scripted expert on one layout (mug_hex), its actions and its info after every step."""
    from geniac_sim.experts import make_expert

    env = GeniacEnv("table", cameras=None, mugs=["mug_hex"])
    obs, _ = env.reset(seed=0)
    expert = make_expert(env)
    expert.reset()
    actions, infos = [], []
    for _ in range(env.max_steps):
        a = np.asarray(expert.act(obs), np.float32).copy()
        actions.append(a)
        obs, _, _, _, info = env.step(a)
        infos.append(info)
    assert infos[-1]["placed"] and infos[-1]["score"] > 1.4
    return env, actions, infos


def test_failure_on_the_last_act_keeps_the_points(expert_episode):
    env, actions, infos = expert_episode
    full = run_policy(env, Replay(actions), seed=0)
    assert full["error"] is None and full["score"] == pytest.approx(infos[-1]["score"], abs=1e-4)
    r = run_policy(env, Replay(actions, fail_at=env.max_steps - 1), seed=0)
    assert r["error_code"] == "raised" and r["steps"] == env.max_steps - 1
    assert r["placed"] and r["score"] == pytest.approx(infos[-2]["score"], abs=1e-4)
    assert r["score"] == pytest.approx(full["score"], abs=1e-3)  # the mug was set down long before


def test_failure_while_carrying_keeps_reach_grasp_and_lift(expert_episode):
    env, actions, infos = expert_episode
    k = next(i for i, info in enumerate(infos) if info["lifted"]) + 10  # carried, lift earned, not set down yet
    assert not infos[k - 1]["placed"] and infos[k - 1]["place_frac"] == 0.0
    w = env.scoring
    for how, code in (("raise", "raised"), ("bad_shape", "bad_shape")):
        r = run_policy(env, Replay(actions, fail_at=k, how=how), seed=0)
        assert r["error_code"] == code and r["steps"] == k
        assert r["reached"] and r["grasped"] and r["lifted"] and r["place_frac"] == 0.0
        assert r["score"] == pytest.approx(w.w_reach + w.w_grasp + w.w_lift, abs=1e-4)


def test_time_limit_after_the_placement_keeps_the_points(expert_episode):
    env, actions, infos = expert_episode
    placed_at = next(i for i, info in enumerate(infos) if info["placed"])
    k = placed_at + 60
    r = run_policy(env, Replay(actions, fail_at=k, how="slow"), seed=0, time_limit_s=0.25)
    assert r["error_code"] == "time_limit" and r["steps"] == k
    assert r["placed"] and r["score"] == pytest.approx(infos[k - 1]["score"], abs=1e-4)
    assert r["time_to_place_s"] == pytest.approx(infos[-1]["time_to_place_s"], abs=1e-4)
