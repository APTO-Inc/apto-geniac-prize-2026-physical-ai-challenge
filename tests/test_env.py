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


# ---------------------------------------------------------------------------------------------------- robot clear
def _robot_touches(env, i: int) -> bool:
    """Any contact between a robot geom and mug i, read from MuJoCo's contact list (independent of gripper_clear)."""
    robot, mug = set(env.robot_geoms), set(env.objects.mug_geoms[i])
    return any((c.geom1 in robot and c.geom2 in mug) or (c.geom2 in robot and c.geom1 in mug)
               for c in env.data.contact[:env.data.ncon])


def _min_pad_distance(env, i: int, pad: int) -> float:
    import mujoco

    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(env.model, env.data, pad, g, 0.05, fromto) for g in env.objects.mug_geoms[i])


def _mug_beside_pad(env, i: int, pad: int, gap: float) -> None:
    """Put mug i upright beside fingertip pad ``pad`` (along +y), its nearest surface ``gap`` from the pad (negative:
    overlapping), and compute positions and contacts."""
    import mujoco

    from geniac_sim.scene import quat_z

    p = env.data.geom_xpos[pad].copy()
    lo, hi = 0.0, 0.2
    for _ in range(60):  # bisection on the centre offset
        mid = 0.5 * (lo + hi)
        env.set_mug_pose(i, (p[0], p[1] + mid, p[2] - 0.05), quat_z(0.0))
        mujoco.mj_forward(env.model, env.data)
        if _min_pad_distance(env, i, pad) < gap:
            lo = mid
        else:
            hi = mid
    env.set_mug_pose(i, (p[0], p[1] + hi, p[2] - 0.05), quat_z(0.0))
    mujoco.mj_forward(env.model, env.data)


@pytest.mark.parametrize("n_mugs", [1, 2])
def test_robot_counts_as_clear_of_a_mug_when_nothing_touches_it(n_mugs):
    """Clear means no contact between a robot geom and the mug; there is no distance requirement (an open hand 1 mm
    away is clear), and with several mugs it is decided per mug."""
    env = GeniacEnv("table", cameras=None, n_mugs=n_mugs)
    env.reset(seed=0)
    pad = env.arms["right"].pads[0]
    i = n_mugs - 1  # with two mugs: mug 1 at the hand, mug 0 where the layout put it
    _mug_beside_pad(env, i, pad, 0.001)
    assert 0.0005 < _min_pad_distance(env, i, pad) < 0.0015
    assert env.gripper_clear(i)
    _mug_beside_pad(env, i, pad, -0.001)  # pressed into the pad: in contact
    assert _min_pad_distance(env, i, pad) < 0.0
    assert not env.gripper_clear(i)
    if n_mugs == 2:
        assert env.gripper_clear(0)


@pytest.mark.slow
def test_mug_set_down_with_the_open_gripper_still_around_it_counts():
    """The scripted expert sets mug_hex down on the coaster and opens the gripper. A policy that then holds still, the
    opened gripper around the mug without touching it, gets the same placement as the expert that backs off."""
    from geniac_sim.experts import make_expert

    env = GeniacEnv("table", cameras=None, mugs=["mug_hex"])
    obs, _ = env.reset(seed=0)
    expert = make_expert(env)
    expert.reset()
    actions, phases, touching, pad_cm = [], [], [], []  # per step: action, phase, contact, nearest pad [cm]
    info = None
    for _ in range(env.max_steps):
        a = expert.act(obs)
        actions.append(np.asarray(a, np.float32).copy())
        phases.append(expert.phase)
        obs, _, _, _, info = env.step(a)
        touching.append(_robot_touches(env, 0))
        pad_cm.append(100 * min(_min_pad_distance(env, 0, pad) for arm in env.arms.values() for pad in arm.pads))
    full = info["score"]
    assert info["placed"] and full > 1.4
    # Hold points: in the carry phase, the gripper commanded fully open (as at the end), nothing touching the mug.
    open_cmd = actions[-1][14:]
    free = [k for k in range(1, len(actions)) if phases[k - 1] == "carry" and not touching[k - 1]
            and np.allclose(actions[k - 1][14:], open_cmd)]
    assert free, "the gripper never opened without contact"
    cuts = [k for k in (free[0], free[0] + 5, free[0] + 15, free[0] + 30, free[0] + 60) if k in free]
    assert len(cuts) >= 3, cuts
    assert min(pad_cm[k - 1] for k in cuts) < 3.0  # the open fingers stay within 3 cm of the mug
    for cut in cuts:
        obs, _ = env.reset(seed=0)
        for k in range(env.max_steps):
            obs, _, _, _, info = env.step(actions[min(k, cut - 1)])
        assert info["placed"], cut
        assert info["score"] == pytest.approx(full, abs=0.01), cut
