"""Open the scene of one episode's start in MuJoCo's interactive viewer.

    geniac-view --task table --seed 0
    geniac-view --task circle --seed 3 --no-appearance

The viewer runs the physics with the robot holding its start pose. The belt does not move in the viewer (the
environment moves it at every step). The viewer's Camera menu switches to the task cameras.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-appearance", action="store_true", help="default look (no appearance randomisation)")
    a = ap.parse_args()
    import mujoco.viewer

    from ..env import GeniacEnv

    env = GeniacEnv(a.task, cameras=None, appearance=not a.no_appearance)
    env.reset(seed=a.seed)
    mujoco.viewer.launch(env.model, env.data)


if __name__ == "__main__":
    main()
