"""Mug models and belt speed together: several mugs of mixed models on the circular belt at a speed other than the
default, the default belt path unchanged for every model choice, random models switching compiled scenes under a
speed profile, the full look with mixed models, the several-mug expert's trial copy taking the belt speed, and the
tools taking --mugs, --mug-model and --belt-speed together."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from geniac_sim import belt as belt_mod
from geniac_sim.env import GeniacEnv
from geniac_sim.rollout import run_expert

MIXED = ["teacup", "mug_hex"]
SEED_MIXED_BELT = 2100003  # at 8 cm/s the two-mug script places one of the mugs here (macOS, Apple silicon)


def _hold(env, seed: int, steps: int) -> np.ndarray:
    """Reset, hold the start pose with open grippers; return the qpos after every step."""
    obs, _ = env.reset(seed=seed)
    a = obs["state"].copy()
    a[14:] = 0.0
    out = []
    for _ in range(steps):
        env.step(a)
        out.append(env.data.qpos.copy())
    return np.array(out)


@pytest.mark.parametrize("mugs", [MIXED, "teacup", "random"])
def test_default_belt_speed_is_unchanged_for_every_model_choice(mugs):
    """belt_speed=None and belt_speed=6.0 give the episode of the default belt, bit for bit, with any mug models."""
    for seed in (3, SEED_MIXED_BELT):
        ref = _hold(GeniacEnv("circle", cameras=None, n_mugs=2, mugs=mugs), seed, 60)
        for speed in (None, 6.0):
            q = _hold(GeniacEnv("circle", cameras=None, n_mugs=2, mugs=mugs, belt_speed=speed), seed, 60)
            assert np.array_equal(q, ref), (mugs, seed, speed)


def test_mixed_models_ride_the_belt_at_a_constant_speed():
    """A teacup and the default mug at 9 cm/s: the layout is the one of the default speed, the pallets travel
    9 cm/s, each mug rides its pallet, and the models and the belt are reported."""
    env = GeniacEnv("circle", cameras=None, n_mugs=2, mugs=MIXED, belt_speed=9.0)
    _, info = env.reset(seed=5)
    _, default = GeniacEnv("circle", cameras=None, n_mugs=2, mugs=MIXED).reset(seed=5)
    assert info["layout"] == default["layout"]
    assert info["mug_models"] == MIXED and info["layout"]["mug_models"] == MIXED
    starts = [m["start_s"] for m in info["layout"]["mugs"]]
    _hold(env, 5, 90)
    belt, p = env.task.belt, env.privileged()
    assert belt.model is env.model
    assert p["belt"]["speed_cm_s"] == pytest.approx(9.0) and p["belt"]["travel_m"] == pytest.approx(0.27)
    assert [m["model"] for m in p["mugs"]] == MIXED
    for i, s0 in enumerate(starts):
        assert belt.s_at(i, 3.0) == pytest.approx((s0 + 0.27) % belt.track.L)
        x, y, _ = belt.pose(i, 3.0)
        pos = p["mugs"][i]["pos"]
        assert math.hypot(pos[0] - x, pos[1] - y) < 0.003, (MIXED[i], pos, (x, y))


def test_random_models_keep_the_belt_profile_across_scenes():
    """mugs="random" switches compiled scenes between episodes; every scene gets its own belt, runs the given
    profile, takes set_belt_speed, and reset restores the profile."""
    profile = {"knots": [(0.0, 4.0), (1.0, 10.0)], "interp": "linear"}
    ref = belt_mod.make_profile(profile, 6.0)
    env = GeniacEnv("circle", cameras=None, n_mugs=2, mugs="random", belt_speed=profile)
    seen = set()
    for seed in range(10):
        obs, info = env.reset(seed=seed)
        seen.add(tuple(info["mug_models"]))
        assert env.task.belt.model is env.model
        assert env.privileged()["belt"]["speed_cm_s"] == pytest.approx(4.0)  # the profile, also after a set speed
        a = obs["state"].copy()
        a[14:] = 0.0
        for _ in range(45):
            env.step(a)
        assert env.privileged()["belt"]["travel_m"] == pytest.approx(ref.travel(1.5))
        env.set_belt_speed(-5.0)
        env.step(a)
        assert env.privileged()["belt"]["speed_cm_s"] == pytest.approx(-5.0)
    assert len(seen) > 1


def test_full_look_with_mixed_models():
    """appearance="all" with mixed models: the light, the table and every mug's colour are applied in each compiled
    scene, and the mug colours are those of the default look of the same seed."""
    names = ["teacup", "mug_hex", "teacup"]
    env = GeniacEnv("circle", cameras=["ceiling"], n_mugs=3, mugs=names, appearance="all", belt_speed=8.0)
    obs, info = env.reset(seed=7)
    look = info["appearance"]
    assert {"light_tilt_deg", "light_azimuth_deg", "brightness", "table_rgb", "mug_rgb", "mug_rgbs"} <= set(look)
    for k, rgb in enumerate(env.look["mug_rgbs"]):
        assert env._appearance.mats_of_mug[k]
        for mat in env._appearance.mats_of_mug[k]:
            assert np.allclose(env.model.mat_rgba[mat, :3], rgb)
    assert np.allclose(env.model.mat_rgba[env._appearance.table_mat, :3], env.look["table_rgb"])
    assert obs["images"]["ceiling"].shape == (600, 960, 3)
    _, plain = GeniacEnv("circle", cameras=None, n_mugs=3, mugs=names, belt_speed=8.0).reset(seed=7)
    assert plain["appearance"] == {"mug_rgb": look["mug_rgb"], "mug_rgbs": look["mug_rgbs"]}
    # random models: every compiled scene applies the look of its episode
    env = GeniacEnv("table", cameras=None, n_mugs=2, mugs="random", appearance="all")
    for seed in range(6):
        env.reset(seed=seed)
        tilt, az = math.radians(env.look["light_tilt_deg"]), math.radians(env.look["light_azimuth_deg"])
        want = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt))
        assert np.allclose(env.model.light_dir[env._appearance.light], want)
        assert np.allclose(env.model.mat_rgba[env._appearance.table_mat, :3], env.look["table_rgb"])


def test_two_mug_expert_with_mixed_models_at_a_belt_speed():
    """The several-mug script on the belt at 8 cm/s with a teacup and the default mug: its trial copy runs the same
    mug models at the same belt speed, so every run repeats its trial."""
    from geniac_sim.experts.multi import _TRIAL_ENVS

    env = GeniacEnv("circle", cameras=None, n_mugs=2, mugs=MIXED, belt_speed=8.0)
    r = run_expert(env, SEED_MIXED_BELT)
    assert r["mug_models"] == MIXED and [mg["model"] for mg in r["mugs"]] == MIXED
    assert r["skipped"] is None and r["mugs_placed"] >= 1
    assert "run differed from its trial" not in r["expert"]["skipped"].values()
    for run in r["expert"]["runs"]:
        if run["coaster"] is not None:
            assert r["mugs"][run["mug"]]["all_stages"] and r["mugs"][run["mug"]]["coaster"] == run["coaster"]
    sim = _TRIAL_ENVS[env]
    assert sim.mug_models == env.mug_models
    assert sim.task.belt.describe() == env.task.belt.describe() == {"speed_cm_s": 8.0}


def test_tools_take_mug_models_and_belt_speed_together(tmp_path):
    """geniac-demo and geniac-render with --mugs, --mug-model and --belt-speed: the models and the speed reach the
    environment and the reports."""
    out = tmp_path / "demo.json"
    subprocess.run([sys.executable, "-m", "geniac_sim.cli.demo", "--task", "circle", "--mugs", "2", "--mug-model",
                    "teacup,mug_hex", "--belt-speed", "8", "--episodes", "1", "--seed-start", str(SEED_MIXED_BELT),
                    "--workers", "1", "--out", str(out)], check=True)
    rep = json.loads(out.read_text())
    assert rep["mug_models"] == MIXED and rep["belt_speed"] == 8.0 and rep["n_mugs"] == 2
    r = rep["results"][0]
    ref = run_expert(GeniacEnv("circle", cameras=None, n_mugs=2, mugs=MIXED, belt_speed=8.0), SEED_MIXED_BELT)
    assert r["mug_models"] == MIXED and r["score"] == ref["score"] and r["steps"] == ref["steps"]
    res = subprocess.run([sys.executable, "-m", "geniac_sim.cli.render", "--task", "circle", "--mugs", "2",
                          "--mug-model", "teacup", "--mug-model", "mug_hex", "--belt-speed", "8", "--appearance", "all",
                          "--steps", "1", "--out", str(tmp_path / "renders")], check=True, capture_output=True,
                         text=True)
    assert "mug models: teacup, mug_hex" in res.stdout
    assert (tmp_path / "renders" / "circle_2mugs_teacup-mug_hex_seed0_overview.png").exists()
    bad = subprocess.run([sys.executable, "-m", "geniac_sim.cli.demo", "--task", "table", "--mug-model", "teacup",
                          "--belt-speed", "8", "--episodes", "1"], capture_output=True, text=True)
    assert bad.returncode != 0 and "--task circle only" in bad.stderr


def test_worker_setups_take_mug_models_and_belt_speed():
    """The worker set-ups of geniac-record's screening and of geniac-eval build the environment with both."""
    from geniac_sim.cli import evaluate, record

    record._screen_init("circle", "done", 2, MIXED, 8.0)
    evaluate._init("circle", "random", None, 0, 60.0, 2, MIXED, 8.0)
    for env in (record._W["env"], evaluate._W["env"]):
        assert env.mug_choice == tuple(MIXED) and env.belt_speed == 8.0 and env.n_mugs == 2


def test_record_mixed_models_at_a_belt_speed_reload_and_replay(tmp_path):
    """One two-mug demo with mixed models at 8 cm/s (kept although only the teacup is placed): the summary stores
    the models, the belt speed and the appearance, and the replay with them reproduces the score."""
    root = tmp_path / "rec_mixed_belt"
    subprocess.run([sys.executable, "-m", "geniac_sim.cli.record", "--task", "circle", "--mugs", "2", "--mug-model",
                    "teacup,mug_hex", "--belt-speed", "8", "--demos", "1", "--seed-start", str(SEED_MIXED_BELT),
                    "--keep-failed", "--root", str(root), "--cameras", "ceiling", "--image-downscale", "4",
                    "--workers", "1"], check=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rec = json.loads((root / "geniac_record.json").read_text())
    assert rec["mug_models"] == MIXED and rec["belt_speed"] == 8.0 and rec["appearance"] == "mugs"
    detail = rec["episodes_detail"][0]
    assert detail["layout"]["mug_models"] == MIXED and [mg["model"] for mg in detail["mugs"]] == MIXED
    ds = LeRobotDataset(rec["repo_id"], root=root)
    cols = ds.hf_dataset.with_format("numpy")
    actions, states = np.stack(cols["action"]), np.stack(cols["observation.state"])
    assert len(actions) == detail["steps"]
    env = GeniacEnv("circle", cameras=None, n_mugs=rec["n_mugs"], mugs=rec["mug_models"],
                    belt_speed=rec["belt_speed"], appearance=rec["appearance"])
    obs, _ = env.reset(seed=detail["seed"])
    for k, a in enumerate(actions):
        assert np.array_equal(obs["state"], states[k])
        obs, _, _, _, info = env.step(a)
    assert round(info["score"], 4) == detail["score"] and info["mug_models"] == MIXED
    assert env.privileged()["belt"]["speed_cm_s"] == pytest.approx(8.0)
