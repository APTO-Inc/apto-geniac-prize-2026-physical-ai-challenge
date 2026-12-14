"""Recorder end to end: one demo with two small cameras and the ceiling depth, reloaded with LeRobot and replayed
through the env."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np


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
    assert np.abs(stored - rendered).max() <= 2.0  # 12-bit quantization of LeRobot's depth encoder
    for k, a in enumerate(actions):
        assert np.array_equal(obs["state"], states[k])  # replay is exact on the recording machine
        obs, _, _, _, info = env.step(a)
    assert round(info["score"], 4) == detail["score"] and info["all_stages"]
