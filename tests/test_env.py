"""Environment interface, determinism and rendering."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import geniac_sim
from geniac_sim.cli.common import practice_seeds
from geniac_sim.env import GeniacEnv
from geniac_sim.scene import CAMERAS


def _rollout(env, seed: int, steps: int, rng_seed: int = 0):
    """Reset, then command the current joint positions plus small random offsets each step; return the final qpos and
    the reset info."""
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(rng_seed)
    a = obs["state"].copy()
    for _ in range(steps):
        a[:14] = obs["state"][:14] + rng.normal(0.0, 0.02, 14)
        obs, *_ = env.step(a)
    return env.data.qpos.copy(), info


@pytest.mark.parametrize("task", ["table", "circle"])
def test_spaces_and_info(task):
    env = GeniacEnv(task, cameras=None)
    obs, info = env.reset(seed=3)
    assert env.action_space.shape == (16,)
    assert obs["state"].shape == (16,) and obs["state"].dtype == np.float32
    assert "images" not in obs  # no cameras requested
    assert info["layout"]["task"] == task and info["seed"] == 3
    obs, reward, terminated, truncated, info = env.step(obs["state"])
    for k in ("score", "reached", "grasped", "lifted", "placed", "upright", "handle_frac", "handle_error_deg",
              "time_frac", "all_stages", "time_to_place_s", "mugs"):
        assert k in info
    assert not terminated and not truncated and reward == 0.0
    with pytest.raises(ValueError):
        env.step(np.zeros(15))
    with pytest.raises(ValueError):
        env.step(np.full(16, np.nan))


def test_registered_ids_and_checker():
    from gymnasium.utils.env_checker import check_env

    for task, env_id in geniac_sim.ENV_IDS.items():
        env = gym.make(env_id, cameras=None)
        assert env.unwrapped.task.name == task
        check_env(env.unwrapped, skip_render_check=True)
        env.close()


@pytest.mark.parametrize("task", ["table", "circle"])
def test_same_seed_same_episode(task):
    env = GeniacEnv(task, cameras=None)
    q1, info1 = _rollout(env, 11, 60)
    q2, info2 = _rollout(env, 11, 60)
    assert info1["layout"] == info2["layout"] and info1["appearance"] == info2["appearance"]
    assert np.array_equal(q1, q2)  # bit-identical
    q3, info3 = _rollout(env, 12, 60)
    assert info3["layout"] != info1["layout"]


@pytest.mark.parametrize("task", ["table", "circle"])
def test_rendering_and_appearance_do_not_change_physics(task):
    q_plain, _ = _rollout(GeniacEnv(task, cameras=None, appearance=False), 5, 20)
    env = GeniacEnv(task, cameras=("ceiling", "wrist_right"), appearance=True)
    q_cams, _ = _rollout(env, 5, 20)
    assert np.array_equal(q_plain, q_cams)
    env.close()


def test_images_native_resolution():
    env = GeniacEnv("table")
    obs, _ = env.reset(seed=0)
    assert set(obs["images"]) == set(CAMERAS)
    assert obs["images"]["ceiling"].shape == (600, 960, 3)
    assert obs["images"]["head_left"].shape == (720, 1280, 3)
    assert obs["images"]["wrist_right"].shape == (600, 960, 3)
    assert obs["images"]["head_left"].dtype == np.uint8 and obs["images"]["head_left"].std() > 5
    env.close()


def test_ceiling_depth():
    """The ceiling camera's depth image: uint16 millimetres along the optical axis, as ray casts measure it."""
    import mujoco

    env = GeniacEnv("table", cameras=("ceiling",))
    obs, _ = env.reset(seed=0)
    assert set(obs["depth"]) == {"ceiling"} and env.observation_space.contains(obs)
    depth = obs["depth"]["ceiling"]
    assert depth.shape == (600, 960, 1) and depth.dtype == np.uint16
    m, d = env.model, env.data
    cid = m.camera("camera_ceiling").id
    f = 300 / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    pos, rot = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        u, v = rng.integers(0, 960), rng.integers(0, 600)
        ray = rot @ np.array([(u + 0.5 - 480) / f, -(v + 0.5 - 300) / f, -1.0])  # unit length along the axis
        dist = mujoco.mj_ray(m, d, pos + 0.02 * ray, ray, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1,
                             np.zeros(1, np.int32))  # starts 2 cm out, past the camera's own housing
        if dist > 0:
            errs.append(abs(float(depth[v, u, 0]) - (dist + 0.02) * 1000.0))
    assert len(errs) > 150 and max(errs) < 2.0
    env.close()
    env = GeniacEnv("table", cameras=("wrist_right",))
    obs, _ = env.reset(seed=0)
    assert "depth" not in obs  # only the ceiling camera gives depth
    env.close()


def test_gripper_units():
    env = GeniacEnv("table", cameras=None)
    for arm in env.arms.values():
        assert arm.gripper_to_rad(0.0) == pytest.approx(arm.open)
        assert arm.gripper_to_rad(1.0) == pytest.approx(arm.squeeze)
        assert arm.rad_to_gripper(arm.gripper_to_rad(0.37)) == pytest.approx(0.37)
    obs, _ = env.reset(seed=0)
    assert obs["state"][14:] == pytest.approx([0.0, 0.0], abs=1e-3)  # start: both grippers open


def test_table_layout_ranges_and_spawn_clearance():
    env = GeniacEnv("table", cameras=None)
    r = env.task.ranges
    for seed in range(20):
        _, info = env.reset(seed=seed)
        m, c = info["layout"]["mugs"][0], info["layout"]["coasters"][0]
        for p in (m, c):
            assert r.x[0] <= p["x"] <= r.x[1] and r.y[0] <= p["y"] <= r.y[1]
        assert np.hypot(m["x"] - c["x"], m["y"] - c["y"]) >= r.min_mug_coaster
        assert env.robot_clearance() >= r.spawn_clearance


def test_practice_seeds():
    for task in ("table", "circle"):
        seeds = practice_seeds(task)
        assert len(seeds) == 100 and len(set(seeds)) == 100
