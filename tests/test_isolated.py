"""The isolated evaluation: the policy in its own process gets the same observations and gives the same results as
in the evaluating process, with several mugs and mug models too."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pytest

from geniac_sim.env import GeniacEnv
from geniac_sim.isolated import LocalIsolatedPolicy, layout_of
from geniac_sim.rollout import run_policy

POLICIES = textwrap.dedent('''
    import numpy as np


    class Hold:
        def reset(self):
            self.start = None

        def act(self, observation):
            if self.start is None:
                self.start = observation["state"].copy()
            return self.start


    class Raises:
        def reset(self):
            pass

        def act(self, observation):
            raise RuntimeError("boom")


    class WrongShape:
        def reset(self):
            pass

        def act(self, observation):
            return np.zeros(15, dtype=np.float32)


    class ExitsAtStep5(Hold):
        def reset(self):
            super().reset()
            self.k = 0

        def act(self, observation):
            self.k += 1
            if self.k == 6:
                import os

                os._exit(3)  # the process dies in the sixth act, after five completed steps
            return super().act(observation)
''')


class Hold:
    def reset(self):
        self.start = None

    def act(self, observation):
        if self.start is None:
            self.start = observation["state"].copy()
        return self.start


@pytest.fixture(scope="module")
def policy_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("policies") / "policies.py"
    path.write_text(POLICIES)
    return path


def test_the_shared_layout_is_the_same_for_every_number_of_mugs_and_model():
    ref = layout_of(GeniacEnv("table").observation_space)
    for task, n, mugs in (("table", 3, None), ("circle", 2, "random"), ("table", 1, "soup_mug")):
        assert layout_of(GeniacEnv(task, n_mugs=n, mugs=mugs).observation_space) == ref


@pytest.mark.parametrize(("task", "n", "mugs", "seed"), [("table", 2, "random", 1170003), ("circle", 1, None, 2000009)])
def test_isolated_policy_gives_the_same_episode(policy_file, task, n, mugs, seed):
    env = GeniacEnv(task, cameras=None, n_mugs=n, mugs=mugs, episode_s=1.0)
    local = run_policy(env, Hold(), seed)
    remote = LocalIsolatedPolicy(env, f"{policy_file}:Hold")
    try:
        # the shared directory is gone once both processes are connected, so a killed evaluator leaves nothing behind
        assert not Path(remote.dir).exists()
        isolated = run_policy(env, remote, seed)
    finally:
        remote.close()
    assert isolated["error"] is None and isolated["steps"] == 30
    for key in ("score", "mug_models", "mugs", "mugs_placed", "n_mugs", "reached", "mean_sq_jerk"):
        assert isolated[key] == local[key], key


@pytest.mark.parametrize(("cls", "code"), [("Raises", "raised"), ("WrongShape", "bad_shape")])
def test_isolated_policy_failure_on_the_first_act_scores_zero_for_every_mug(policy_file, cls, code):
    env = GeniacEnv("table", cameras=None, n_mugs=2, episode_s=1.0)
    remote = LocalIsolatedPolicy(env, f"{policy_file}:{cls}")
    try:
        r = run_policy(env, remote, 0)
        assert r["score"] == 0.0 and r["error_code"] == code and r["n_mugs"] == 2 and len(r["mugs"]) == 2
        r = run_policy(env, remote, 1)  # the policy process still answers after a failed call
        assert r["error_code"] == code
    finally:
        remote.close()


def test_a_dead_policy_process_ends_the_episode_and_the_later_ones_score_zero(policy_file):
    """The episode in which the process dies is scored as it stands after its last completed step (as the same
    policy stopped there in the evaluating process); every later episode fails in reset and scores 0."""
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs="random", episode_s=1.0)
    seed = 1170003
    local = run_policy(GeniacEnv("table", cameras=None, n_mugs=2, mugs="random", episode_s=5 / 30), Hold(), seed)
    remote = LocalIsolatedPolicy(env, f"{policy_file}:ExitsAtStep5")
    try:
        r = run_policy(env, remote, seed)
        assert r["error_code"] == "dead" and r["steps"] == 5
        for key in ("score", "mugs", "mugs_placed", "reached", "mean_sq_jerk"):
            assert r[key] == local[key], key
        later = run_policy(env, remote, seed)
        assert later["error_code"] == "dead" and later["steps"] == 0 and later["score"] == 0.0
    finally:
        remote.close()


def test_reset_and_act_count_as_inference_time():
    """The clock covers the policy's own calls, reset() and every act(); the simulation does not count."""
    class SlowReset(Hold):
        def reset(self):
            import time

            time.sleep(0.3)
            super().reset()

    env = GeniacEnv("table", cameras=None, episode_s=1.0)
    r = run_policy(env, SlowReset(), 0, time_limit_s=0.2)
    assert r["error_code"] == "time_limit" and r["score"] == 0.0
    r = run_policy(env, SlowReset(), 0, time_limit_s=0.5)
    assert r["error"] is None and 0.3 <= r["policy_s"] < 0.5 and r["wall_s"] > r["policy_s"]


def test_isolated_clock_counts_reset(tmp_path):
    """In the isolated path too, a slow reset() in the policy process counts toward the inference time."""
    spec = tmp_path / "slow_reset.py"
    spec.write_text(textwrap.dedent('''
        import time


        class SlowReset:
            def reset(self):
                time.sleep(0.3)

            def act(self, observation):
                return observation["state"].copy()
    '''))
    env = GeniacEnv("table", cameras=None, episode_s=1.0)
    remote = LocalIsolatedPolicy(env, f"{spec}:SlowReset")
    try:
        r = run_policy(env, remote, 0, time_limit_s=0.2)
        assert r["error_code"] == "time_limit"
        r = run_policy(env, remote, 0, time_limit_s=5.0)
        assert r["error"] is None and r["policy_s"] >= 0.3
    finally:
        remote.close()


def test_observation_reaches_the_policy_process_unchanged(tmp_path):
    spec = tmp_path / "echo.py"
    spec.write_text(textwrap.dedent('''
        import numpy as np


        class Echo:
            def reset(self):
                pass

            def act(self, observation):
                img = observation["images"]["wrist_left"]
                d = observation["depth"]["ceiling"]
                return np.concatenate([observation["state"][:13], [img.mean() / 255.0, float(d.mean()) / 1e4,
                                                                    float(img[300, 480, 1])]]).astype(np.float32)
    '''))
    env = GeniacEnv("table", n_mugs=2, cameras=("wrist_left", "ceiling"), episode_s=1 / 30)
    obs, _ = env.reset(seed=4)
    remote = LocalIsolatedPolicy(env, f"{spec}:Echo")
    try:
        remote.write_observation(obs)
        a = remote.act()
    finally:
        remote.close()
    img, d = obs["images"]["wrist_left"], obs["depth"]["ceiling"]
    want = np.concatenate([obs["state"][:13], [img.mean() / 255.0, float(d.mean()) / 1e4, float(img[300, 480, 1])]])
    np.testing.assert_allclose(a, want.astype(np.float32), rtol=0, atol=0)
