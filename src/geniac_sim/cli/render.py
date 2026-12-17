"""Save the five camera images (4 cameras, stereo head) and an overview of one episode's start, to check the
installation.

    geniac-render --task table --seed 0 --out renders/
    geniac-render --task circle --mugs 3 --seed 0
    geniac-render --task table --mug-model teacup --seed 0
    geniac-render --task table --mugs 3 --mug-model teacup,mug_hex,teacup --seed 0
    geniac-render --task circle --seed 0 --belt-speed 10
    geniac-render --task table --seed 0 --appearance all     # light and table colour randomised too
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .common import (
    add_appearance_arg,
    add_belt_args,
    add_mugs_arg,
    appearance_arg,
    belt_speed_arg,
    check_belt_task,
    mug_models_arg,
    scene_name,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    add_mugs_arg(ap)
    add_belt_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15, help="steps to run (holding the start pose) before saving")
    add_appearance_arg(ap)
    ap.add_argument("--no-appearance", action="store_true", help="same as --appearance none (Enactic's look)")
    ap.add_argument("--out", default="renders")
    a = ap.parse_args()
    check_belt_task(a, a.task)
    from ..env import GeniacEnv
    from ..video import overview

    mugs = mug_models_arg(a.mug_model, a.mugs)
    env = GeniacEnv(a.task, appearance=appearance_arg(a), n_mugs=a.mugs, mugs=mugs,
                    belt_speed=belt_speed_arg(a, a.task))
    obs, info = env.reset(seed=a.seed)
    for _ in range(a.steps):
        obs, *_ = env.step(obs["state"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{scene_name(a.task, a.mugs, mugs)}_seed{a.seed}"
    for cam, img in obs["images"].items():
        Image.fromarray(img).save(out / f"{name}_{cam}.png")
    Image.fromarray(overview(env, obs["images"])).save(out / f"{name}_overview.png")
    print(f"layout: {info['layout']}\nmug models: {', '.join(info['mug_models'])}\nappearance: {info['appearance']}"
          f"\nwrote 6 images to {out}/")
    env.close()


if __name__ == "__main__":
    main()
