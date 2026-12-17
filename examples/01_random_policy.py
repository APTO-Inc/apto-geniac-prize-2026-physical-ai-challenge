"""The environment loop with a random policy: reset, step to the end (30 s per mug), print the score and save one
camera image.

    uv run python examples/01_random_policy.py
    uv run python examples/01_random_policy.py --task circle --seed 7
    uv run python examples/01_random_policy.py --task table --mugs 2     # two mugs, a 60 s episode
    uv run python examples/01_random_policy.py --mug-model teacup        # the teacup instead of the default mug
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import geniac_sim  # registers geniac/Table-v0 and geniac/Circle-v0

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=("table", "circle"), default="table")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mugs", type=int, default=1, choices=(1, 2, 3))
ap.add_argument("--mug-model", default=None, help="mug model for every mug (e.g. teacup) or random")
args = ap.parse_args()

env = gym.make(geniac_sim.ENV_IDS[args.task], n_mugs=args.mugs, mugs=args.mug_model)
obs, info = env.reset(seed=args.seed)
print("layout:", info["layout"])
print("mug models:", info["mug_models"])
print("state (16):", np.round(obs["state"], 3))
print("images:", {name: img.shape for name, img in obs["images"].items()})

rng = np.random.default_rng(0)
total_reward = 0.0
truncated = False
while not truncated:
    action = obs["state"].copy()  # hold the current pose ...
    action[:14] += rng.normal(0.0, 0.05, 14)  # ... plus small random joint moves [rad]
    action[14:] = rng.uniform(0.0, 1.0, 2)  # random gripper commands (0 open, about 0.66 closed, 1 firm grip)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

print(f"after {info['time_s']:.0f} s: score {info['score']:.3f} (sum of rewards {total_reward:.3f}), "
      f"lifted {info['lifted']}, placed {info['placed']}")
Path("renders").mkdir(exist_ok=True)
Image.fromarray(obs["images"]["head_left"]).save("renders/random_policy_head_left.png")
print("saved renders/random_policy_head_left.png")
env.close()
