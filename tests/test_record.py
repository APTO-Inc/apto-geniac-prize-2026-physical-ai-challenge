"""Recorder end to end: one demo with two small cameras and the ceiling depth, reloaded with LeRobot and replayed
through the env."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

SEED_TWO_MUGS = 1100004  # the two-mug script places both mugs on this seed (macOS, Apple silicon)


def test_record_reload_and_replay(tmp_path):
    root = tmp_path / "rec"
    subprocess.run([sys.executable, "-m", "geniac_sim.cli.record", "--task", "table", "--demos", "1", "--root",
                    str(root), "--cameras", "ceiling,wrist_right", "--image-downscale", "4", "--workers", "1",
                    "--screen-workers", "2"], check=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from geniac_sim.env import GeniacEnv

    rec = json.loads((root / "geniac_record.json").read_text())
    assert rec["episodes"] == 1 and rec["fps"] == 30
    ds = LeRobotDataset(rec["repo_id"], root=root)
    item = ds[0]
    assert tuple(item["observation.images.wrist_right"].shape) == (3, 150, 240)
    assert tuple(item["observation.images.ceiling_depth"].shape) == (1, 150, 240)  # millimetres, as float32
    assert ds.meta.features["observation.images.ceiling_depth"]["info"]["depth_unit"] == "mm"
    assert tuple(item["observation.state"].shape) == (16,) and tuple(item["action"].shape) == (16,)
    cols = ds.hf_dataset.with_format("numpy")
    actions, states = np.stack(cols["action"]), np.stack(cols["observation.state"])
    detail = rec["episodes_detail"][0]
    assert len(actions) == detail["steps"]

    from geniac_sim.images import downscale_depth

    env = GeniacEnv("table", cameras=("ceiling",))
    obs, _ = env.reset(seed=detail["seed"])
    stored = item["observation.images.ceiling_depth"].numpy()[0]
    rendered = downscale_depth(obs["depth"]["ceiling"], 4)[:, :, 0].astype(np.float32)
    # LeRobot's depth encoder quantises to 12 bits (log scale) and the reader rounds to whole millimetres: at the
    # ceiling camera's depths (about 430 to 720 mm) a stored value is at most 1 mm off (measured over whole episodes)
    assert np.abs(stored - rendered).max() <= 1.0
    for k, a in enumerate(actions):
        assert np.array_equal(obs["state"], states[k])  # replay is exact on the recording machine
        obs, _, _, _, info = env.step(a)
    assert round(info["score"], 4) == detail["score"] and info["all_stages"]


def test_record_two_mugs_reload_and_replay(tmp_path):
    """A two-mug demo (60 s episode) is recorded with the same features, and its replay reproduces the score."""
    root = tmp_path / "rec2"
    subprocess.run([sys.executable, "-m", "geniac_sim.cli.record", "--task", "table", "--mugs", "2", "--demos", "1",
                    "--seed-start", str(SEED_TWO_MUGS), "--root", str(root), "--cameras", "wrist_right",
                    "--image-downscale", "4", "--workers", "1", "--screen-workers", "2"], check=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from geniac_sim.env import GeniacEnv

    rec = json.loads((root / "geniac_record.json").read_text())
    assert rec["episodes"] == 1 and rec["n_mugs"] == 2
    detail = rec["episodes_detail"][0]
    assert detail["mugs_placed"] == 2 and detail["steps"] > 900  # longer than a one-mug episode
    ds = LeRobotDataset(rec["repo_id"], root=root)
    assert tuple(ds[0]["observation.images.wrist_right"].shape) == (3, 150, 240)
    from geniac_sim.rollout import task_text

    assert ds[0]["task"] == task_text(2) != task_text(1)
    cols = ds.hf_dataset.with_format("numpy")
    actions, states = np.stack(cols["action"]), np.stack(cols["observation.state"])
    assert len(actions) == detail["steps"]
    env = GeniacEnv("table", cameras=None, n_mugs=rec["n_mugs"])
    obs, _ = env.reset(seed=detail["seed"])
    for k, a in enumerate(actions):
        assert np.array_equal(obs["state"], states[k])
        obs, _, _, _, info = env.step(a)
    assert round(info["score"], 4) == detail["score"] and info["all_stages"]


def test_record_teacup_reload_and_replay(tmp_path):
    """A teacup demo: the summary stores the mug model choice, the layout names the model, and the replay with the
    same choice reproduces the score; the ceiling depth is recorded as with the default mug."""
    root = tmp_path / "rec_teacup"
    subprocess.run([sys.executable, "-m", "geniac_sim.cli.record", "--task", "table", "--mug-model", "teacup",
                    "--demos", "1", "--root", str(root), "--cameras", "ceiling", "--image-downscale", "4",
                    "--workers", "1", "--screen-workers", "2"], check=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from geniac_sim.env import GeniacEnv

    rec = json.loads((root / "geniac_record.json").read_text())
    assert rec["episodes"] == 1 and rec["mug_models"] == "teacup"
    detail = rec["episodes_detail"][0]
    assert detail["layout"]["mug_models"] == ["teacup"] and detail["mugs"][0]["model"] == "teacup"
    ds = LeRobotDataset(rec["repo_id"], root=root)
    assert tuple(ds[0]["observation.images.ceiling_depth"].shape) == (1, 150, 240)
    cols = ds.hf_dataset.with_format("numpy")
    actions, states = np.stack(cols["action"]), np.stack(cols["observation.state"])
    assert len(actions) == detail["steps"]
    env = GeniacEnv("table", cameras=None, mugs=rec["mug_models"])
    obs, _ = env.reset(seed=detail["seed"])
    for k, a in enumerate(actions):
        assert np.array_equal(obs["state"], states[k])
        obs, _, _, _, info = env.step(a)
    assert round(info["score"], 4) == detail["score"] and info["all_stages"] and info["mug_models"] == ["teacup"]


def test_record_new_model_reload_and_replay(tmp_path):
    """A demo of one of the added models (--mug-model low_soup_mug) is recorded, reloaded and replayed exactly."""
    root = tmp_path / "rec_model"
    subprocess.run([sys.executable, "-m", "geniac_sim.cli.record", "--task", "table", "--mug-model", "low_soup_mug",
                    "--demos", "1", "--seed-start", "1000000", "--root", str(root), "--cameras", "wrist_right",
                    "--image-downscale", "4", "--workers", "1", "--screen-workers", "2"], check=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from geniac_sim.env import GeniacEnv

    rec = json.loads((root / "geniac_record.json").read_text())
    assert rec["episodes"] == 1
    detail = rec["episodes_detail"][0]
    ds = LeRobotDataset(rec["repo_id"], root=root)
    cols = ds.hf_dataset.with_format("numpy")
    actions, states = np.stack(cols["action"]), np.stack(cols["observation.state"])
    assert len(actions) == detail["steps"]
    env = GeniacEnv("table", cameras=None, mugs="low_soup_mug")
    obs, info = env.reset(seed=detail["seed"])
    assert info["mug_models"] == ["low_soup_mug"]
    for k, a in enumerate(actions):
        assert np.array_equal(obs["state"], states[k])
        obs, _, _, _, info = env.step(a)
    assert round(info["score"], 4) == detail["score"] and info["all_stages"]
