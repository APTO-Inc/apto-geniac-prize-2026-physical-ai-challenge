"""Open the scene of one episode's start in MuJoCo's interactive viewer.

    geniac-view --task table --seed 0
    geniac-view --task circle --seed 3 --no-appearance
    geniac-view --task circle --seed 3 --belt-speed -10
    geniac-view --task table --mugs 2 --seed 0
    geniac-view --task table --mug-model teacup --seed 0

The viewer runs the physics with the robot holding its start pose. On the circular belt the pallets move with the
belt speed (--belt-speed, --belt-profile; default: the layout's) at the viewer's simulation time. The viewer's Camera
menu switches to the task cameras.
"""

from __future__ import annotations

import argparse

from .common import (
    add_appearance_arg,
    add_belt_args,
    add_mugs_arg,
    appearance_arg,
    belt_speed_arg,
    check_belt_task,
    mug_models_arg,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    add_mugs_arg(ap)
    add_belt_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    add_appearance_arg(ap)
    ap.add_argument("--no-appearance", action="store_true", help="same as --appearance none (Enactic's look)")
    a = ap.parse_args()
    check_belt_task(a, a.task)
    import mujoco
    import mujoco.viewer

    from ..env import GeniacEnv
    from ..scene import PHYSICS_DT

    env = GeniacEnv(a.task, cameras=None, appearance=appearance_arg(a), n_mugs=a.mugs,
                    mugs=mug_models_arg(a.mug_model, a.mugs), belt_speed=belt_speed_arg(a, a.task))
    _, info = env.reset(seed=a.seed)
    print(f"mug models: {', '.join(info['mug_models'])}")
    if env.task.name == "circle":
        belt = env.task.belt

        def drive_belt(m, d) -> None:
            # MuJoCo's control callback, called inside every mj_step of the viewer: the pallets at their pose for
            # the simulation time, moving to the next physics step's pose (as the environment does before each step)
            belt.drive(d, belt.step_poses(d.time, PHYSICS_DT, 1), 0, PHYSICS_DT)

        mujoco.set_mjcb_control(drive_belt)
    try:
        mujoco.viewer.launch(env.model, env.data)
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
