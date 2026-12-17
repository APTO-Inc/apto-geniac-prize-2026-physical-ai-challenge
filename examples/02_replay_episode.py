"""Replay one recorded demo: read its actions from the LeRobot dataset and send them to the environment with the
same seed. The replay reproduces the recording exactly (same states, same score) on the machine that recorded it.

    uv run python examples/02_replay_episode.py --root data/table_10 --episode 0
    uv run python examples/02_replay_episode.py --root data/table_10 --episode 0 --video replay.mp4
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from geniac_sim.env import GeniacEnv
from geniac_sim.video import Mp4Writer, overview

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="dataset directory written by geniac-record")
ap.add_argument("--episode", type=int, default=0)
ap.add_argument("--video", default="", help="also write an mp4 of the replay")
args = ap.parse_args()

record = json.loads((Path(args.root) / "geniac_record.json").read_text())
detail = next(e for e in record["episodes_detail"] if e["episode_index"] == args.episode)
ds = LeRobotDataset(record["repo_id"], root=args.root)
lo = int(ds.meta.episodes["dataset_from_index"][args.episode])
hi = int(ds.meta.episodes["dataset_to_index"][args.episode])
columns = ds.hf_dataset.select(range(lo, hi)).with_format("numpy")
actions, states = np.stack(columns["action"]), np.stack(columns["observation.state"])
print(f"episode {args.episode}: task {record['task']}, seed {detail['seed']}, {len(actions)} frames, "
      f"recorded score {detail['score']}")

env = GeniacEnv(record["task"], cameras="all" if args.video else None, n_mugs=record.get("n_mugs", 1),
                mugs=record.get("mug_models"),  # the mug model choice of the demos (None: the default model)
                belt_speed=record.get("belt_speed"),  # the belt speed the demos were recorded with (None: default)
                appearance=record.get("appearance", True))
obs, info = env.reset(seed=detail["seed"])
writer = Mp4Writer(args.video) if args.video else None
max_diff = 0.0
for k, action in enumerate(actions):
    max_diff = max(max_diff, float(np.abs(obs["state"] - states[k]).max()))
    if writer:
        writer.add(overview(env, obs["images"]))
    obs, reward, terminated, truncated, info = env.step(action)
if writer:
    writer.close()
print(f"replayed score {info['score']:.4f}; largest state difference to the recording {max_diff:.2e} rad")
