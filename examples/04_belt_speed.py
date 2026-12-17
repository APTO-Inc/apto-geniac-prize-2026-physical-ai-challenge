"""Belt speed profiles on the circular belt: a constant speed, stop-and-go and a speed change, each with the random
policy, printing how far the belt and the mug travelled (the mug rides with the belt until a random arm pushes it
off). The constant speed and the speed change only show how to use ``belt_speed``; stop-and-go is the published belt
motion ``stop_and_go`` of the evaluation, read by name. The published belt motions are ``constant``, ``backward``,
``stop_and_go``, ``reversal`` and ``fast`` (``--belt-profile NAME``, ``geniac_sim.belt.named_profile(NAME)``; see the
``docs/task_spec.md``).

    uv run python examples/04_belt_speed.py
    uv run python examples/04_belt_speed.py --seed 3 --video videos/     # another layout, and an mp4 per profile

``GeniacEnv("circle", belt_speed=...)`` takes the belt speed over time in cm/s (positive: counter-clockwise seen from
above, negative: the other way, 0: stopped): a number, a list of (t [s], cm/s) knots (linear between knots, or
``{"knots": [...], "interp": "step"}``), or a function of the time; ``env.set_belt_speed(cm_s)`` changes it between
steps. None (the default) is the layout's constant 6 cm/s.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from geniac_sim.belt import RADIUS, named_profile
from geniac_sim.env import GeniacEnv
from geniac_sim.policy import RandomPolicy


PROFILES = {
    "constant": 8.0,  # cm/s
    "stop_and_go": named_profile("stop_and_go"),  # +6 cm/s, stopping for 2 s from 4, 10, 16 and 22 s; every 30 s
    "speed_change": [(0.0, 4.0), (10.0, 4.0), (12.0, 10.0)],  # 4 cm/s, from 10 s to 12 s up to 10 cm/s, then 10 cm/s
}

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=5, help="layout (default 5: the mug starts far from the arms)")
ap.add_argument("--video", default="", help="directory for one mp4 per profile (renders the cameras: slower)")
args = ap.parse_args()

for name, profile in PROFILES.items():
    env = GeniacEnv("circle", cameras="all" if args.video else None, belt_speed=profile)
    obs, info = env.reset(seed=args.seed)
    policy = RandomPolicy()
    policy.reset()
    writer = None
    if args.video:
        from geniac_sim.video import Mp4Writer, overview

        writer = Mp4Writer(Path(args.video) / f"belt_{name}_seed{args.seed}.mp4")
    cx, cy = env.task.belt.track.cx, env.task.belt.track.cy

    def mug_angle() -> float:
        """The mug's angle around the belt centre [rad] (from the simulator state: for analysis only, a policy never
        gets it)."""
        x, y = env.privileged()["mugs"][0]["pos"][:2]
        return math.atan2(y - cy, x - cx)

    def off_pallet() -> bool:
        """True when the mug is more than 2 cm from the centre of its pallet (e.g. pushed off by an arm)."""
        pallet = env.task.belt.pose(0, env.steps / 30)
        return math.dist(env.privileged()["mugs"][0]["pos"][:2], pallet[:2]) > 0.02

    angle, travel, speeds, left_at = [mug_angle()], [0.0], [], None  # left_at: step at which the mug left its pallet
    truncated = False
    while not truncated:
        speeds.append(env.privileged()["belt"]["speed_cm_s"])  # the speed during the coming step
        if writer:
            writer.add(overview(env, obs["images"]))
        obs, reward, terminated, truncated, info = env.step(policy.act(obs))
        angle.append(mug_angle())
        travel.append(env.privileged()["belt"]["travel_m"])
        if left_at is None and off_pallet():
            left_at = env.steps
    if writer:
        writer.close()
    k = len(angle) - 1 if left_at is None else left_at  # compare the travels while the mug rode its pallet
    mug_cm = float(np.unwrap(angle)[k] - angle[0]) * RADIUS * 100
    where = "to the end" if left_at is None else f"until {left_at / 30:.1f} s, when an arm pushed it off"
    print(f"{name:>12}: belt speed {min(speeds):.1f} to {max(speeds):.1f} cm/s, belt travel {travel[-1] * 100:.1f} cm "
          f"in {info['time_s']:.0f} s; the mug rode its pallet {where}: mug travel around the belt {mug_cm:.1f} cm, "
          f"belt travel {travel[k] * 100:.1f} cm" + (f"; video {writer.path}" if writer else ""))
    env.close()
