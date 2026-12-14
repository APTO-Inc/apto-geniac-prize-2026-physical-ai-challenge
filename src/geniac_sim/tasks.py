"""The two scenes of the task, their layout ranges and their layout samplers.

``table``: the mug and the coaster stand on the table at random positions and rotations.
``circle``: the mug rides a circular belt (radius 0.30 m around (0.38, 0)); the coaster is at the centre.

A layout is everything that differs between episodes apart from appearance: object positions and rotations, and on
the belt the mug's start position (v0.1: the belt runs at 6 cm/s). It is drawn from the ranges below with the
episode's seed, so the same seed always gives the same layout. The ranges are the v0.1 draft; the official ranges
are published with v1.0. Layouts hold lists of mugs and coasters so that scenes with several mugs fit the same
structure (v0.1: one mug and one coaster).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from . import belt as belt_mod
from .scene import TABLE_TOP_Z, SceneSpec, quat_z


@dataclass
class Pose2D:
    x: float
    y: float
    yaw_deg: float  # mug: handle direction; coaster: mark direction (0 = +x, away from the robot; 90 = +y, left)


@dataclass
class BeltMug:
    start_s: float  # position along the circle at t = 0 [m], 0 = point nearest the robot
    handle_deg: float  # handle direction relative to the direction of travel


@dataclass
class TableLayout:
    mugs: list[Pose2D]
    coasters: list[Pose2D]
    targets: list[int]  # coaster index for each mug

    def to_dict(self) -> dict:
        return {"task": "table", **asdict(self)}


@dataclass
class CircleLayout:
    mugs: list[BeltMug]
    coasters: list[Pose2D]
    targets: list[int]
    speed_cm_s: float

    def to_dict(self) -> dict:
        return {"task": "circle", **asdict(self)}


# ---------------------------------------------------------------------------------------------------- ranges
@dataclass
class TableRanges:
    """Draft ranges of the table scene (v0.1)."""

    x: tuple[float, float] = (0.40, 0.59)  # mug and coaster centres [m]: in front of the arms, within reach
    y: tuple[float, float] = (-0.42, 0.42)
    yaw_deg: tuple[float, float] = (-180.0, 180.0)  # mug handle and coaster mark, independent
    min_mug_coaster: float = 0.15  # centre distance [m]
    spawn_clearance: float = 0.01  # objects at least this far from the robot at its start pose [m]


@dataclass
class CircleRanges:
    """Ranges of the circular belt example (v0.1): the belt runs at 6 cm/s."""

    speed_cm_s: tuple[float, float] = (6.0, 6.0)
    start_s: tuple[float, float] = (0.0, 2 * math.pi * belt_mod.RADIUS)  # anywhere on the circle
    handle_deg: tuple[float, float] = (-180.0, 180.0)
    coaster_yaw_deg: tuple[float, float] = (-180.0, 180.0)
    coaster_xy: tuple[float, float] = belt_mod.CENTER


def _ranges(cls, override):
    if override is None:
        return cls()
    if isinstance(override, cls):
        return override
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in dict(override).items()})


# ---------------------------------------------------------------------------------------------------- start poses
# Start pose of both scenes: the arms pulled back toward the robot, out of the placement range, with the wrist
# cameras looking at the table; the lifter at its lowest position (Enactic's "home" keyframe).
START_RIGHT = np.array([-1.2, 0.4, 0.0, 2.4, 0.0, 0.0, 0.0])
MIRROR = np.array([-1, -1, -1, 1, -1, -1, -1], dtype=float)  # left arm = MIRROR * right arm


def set_start_pose(env) -> None:
    """Both arms to the start pose (joint positions and position targets)."""
    for side, q in (("right", START_RIGHT), ("left", START_RIGHT * MIRROR)):
        arm = env.arms[side]
        env.data.qpos[arm.qadr] = q
        env.data.ctrl[arm.act] = q


class TableTask:
    name = "table"
    surface_z = TABLE_TOP_Z  # the scorer's lift height is measured from here

    def __init__(self, ranges=None, n_mugs: int = 1):
        if n_mugs != 1:
            raise NotImplementedError("v0.1 has one mug per episode")
        self.ranges: TableRanges = _ranges(TableRanges, ranges)
        self.n_mugs = n_mugs

    def scene_spec(self) -> SceneSpec:
        return SceneSpec(n_mugs=self.n_mugs, n_coasters=self.n_mugs, belt=False)

    def sample(self, rng: np.random.Generator, env) -> TableLayout:
        r = self.ranges
        for _ in range(10_000):
            mug = rng.uniform(r.x[0], r.x[1]), rng.uniform(r.y[0], r.y[1])
            for _ in range(200):
                coaster = rng.uniform(r.x[0], r.x[1]), rng.uniform(r.y[0], r.y[1])
                if math.dist(mug, coaster) >= r.min_mug_coaster:
                    break
            mug_yaw, coaster_yaw = rng.uniform(r.yaw_deg[0], r.yaw_deg[1], 2)
            lay = TableLayout(mugs=[Pose2D(float(mug[0]), float(mug[1]), float(mug_yaw))],
                              coasters=[Pose2D(float(coaster[0]), float(coaster[1]), float(coaster_yaw))],
                              targets=[0])
            self.reset(env, lay)
            if env.robot_clearance() >= r.spawn_clearance:
                return lay
        raise RuntimeError("no valid layout in 10000 draws: check the layout ranges")

    def reset(self, env, lay: TableLayout) -> None:
        m, d = env.model, env.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        set_start_pose(env)
        for i, p in enumerate(lay.mugs):
            env.set_mug_pose(i, (p.x, p.y, TABLE_TOP_Z + 0.001), quat_z(p.yaw_deg))
        for j, c in enumerate(lay.coasters):
            env.set_coaster_pose(j, (c.x, c.y, TABLE_TOP_Z), quat_z(c.yaw_deg))
        mujoco.mj_forward(m, d)

    def before_step(self, env, t0: float):
        return None

    def before_substep(self, env, plan, k: int) -> None:
        pass


class CircleTask:
    name = "circle"
    surface_z = belt_mod.BELT_TOP

    def __init__(self, ranges=None, n_mugs: int = 1):
        if n_mugs != 1:
            raise NotImplementedError("v0.1 has one mug per episode")
        self.ranges: CircleRanges = _ranges(CircleRanges, ranges)
        self.n_mugs = n_mugs
        self.belt: belt_mod.Belt | None = None

    def scene_spec(self) -> SceneSpec:
        return SceneSpec(n_mugs=self.n_mugs, n_coasters=self.n_mugs, belt=True)

    def sample(self, rng: np.random.Generator, env) -> CircleLayout:
        r = self.ranges
        start = float(rng.uniform(*r.start_s))
        handle = float(rng.uniform(*r.handle_deg))
        coaster_yaw = float(rng.uniform(*r.coaster_yaw_deg))
        speed = float(rng.uniform(*r.speed_cm_s))
        return CircleLayout(mugs=[BeltMug(start, handle)],
                            coasters=[Pose2D(float(r.coaster_xy[0]), float(r.coaster_xy[1]), coaster_yaw)],
                            targets=[0], speed_cm_s=speed)

    def reset(self, env, lay: CircleLayout) -> None:
        m, d = env.model, env.data
        if self.belt is None:
            self.belt = belt_mod.Belt(m, self.n_mugs)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        set_start_pose(env)
        for j, c in enumerate(lay.coasters):
            env.set_coaster_pose(j, (c.x, c.y, TABLE_TOP_Z), quat_z(c.yaw_deg))
        self.belt.configure(lay.speed_cm_s, [mg.start_s for mg in lay.mugs])
        mot = self.belt.motion
        for i, mg in enumerate(lay.mugs):
            x, y, h = self.belt.pose(i, 0.0)
            d.qpos[self.belt.qadr[i]] = (x, y, h)
            d.qvel[self.belt.dadr[i]] = 0.0
            env.set_mug_pose(i, (x, y, belt_mod.BELT_TOP + 0.001), quat_z(math.degrees(h) + mg.handle_deg))
            v = mot.v
            k = 1 / belt_mod.RADIUS
            dadr = env.objects.mug_dadr[i]
            d.qvel[dadr:dadr + 2] = (v * math.cos(h), v * math.sin(h))
            d.qvel[dadr + 5] = v * k
        mujoco.mj_forward(m, d)

    def before_step(self, env, t0: float):
        from .scene import PHYSICS_DT, SUBSTEPS

        return self.belt.step_poses(t0, PHYSICS_DT, SUBSTEPS)

    def before_substep(self, env, plan, k: int) -> None:
        from .scene import PHYSICS_DT

        self.belt.drive(env.data, plan, k, PHYSICS_DT)


def make_task(name: str, ranges=None, n_mugs: int = 1):
    if name == "table":
        return TableTask(ranges, n_mugs)
    if name == "circle":
        return CircleTask(ranges, n_mugs)
    raise ValueError(f"unknown task {name!r}: use 'table' or 'circle'")
