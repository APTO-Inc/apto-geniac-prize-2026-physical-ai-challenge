"""Save the five camera images (4 cameras, stereo head) and an overview of one episode's start, to check the
installation.

    geniac-render --task table --seed 0 --out renders/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15, help="steps to run (holding the start pose) before saving")
    ap.add_argument("--no-appearance", action="store_true", help="default look (no appearance randomisation)")
    ap.add_argument("--out", default="renders")
    a = ap.parse_args()
    from ..env import GeniacEnv
    from ..video import overview

    env = GeniacEnv(a.task, appearance=not a.no_appearance)
    obs, info = env.reset(seed=a.seed)
    for _ in range(a.steps):
        obs, *_ = env.step(obs["state"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cam, img in obs["images"].items():
        Image.fromarray(img).save(out / f"{a.task}_seed{a.seed}_{cam}.png")
    Image.fromarray(overview(env, obs["images"])).save(out / f"{a.task}_seed{a.seed}_overview.png")
    print(f"layout: {info['layout']}\nappearance: {info['appearance']}\nwrote 6 images to {out}/")
    env.close()


if __name__ == "__main__":
    main()
