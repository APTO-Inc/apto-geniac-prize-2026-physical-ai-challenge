"""The two scenes of the task, their layout ranges and their layout samplers.

``table``: the mug and the coaster stand on the table at random positions and rotations.
``circle``: the mug rides a circular belt (radius 0.30 m around (0.38, 0)); the coaster stands at a random position
and rotation on the table inside the belt.

A layout is everything that differs between episodes apart from appearance: object positions and rotations, and on
the belt the mug's start position and the belt speed (by default a constant 6 cm/s; ``CircleTask(belt_speed=...)``
replaces it with a speed profile, see ``belt``). It is drawn from the ranges below with the
episode's seed, so the same seed always gives the same layout. Layouts hold lists
of mugs and coasters so that scenes with several mugs fit the same structure. An episode has one to three mugs and
as many coasters (``n_mugs``); any mug may go on any coaster, one mug per coaster (the environment pairs them by the
outcome, see ``GeniacEnv.pairing``).

A layout also names the model of each mug (``mug_models``, see ``mug_models``). The model does not change where the
objects stand: the positions and rotations come from the same draws for every model. The layout's dict has the key
``mug_models`` only when some mug is not the default model, so a layout of the default mugs reads as in v0.1.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from . import belt as belt_mod
from . import mug_models
from .scene import COASTER_RADIUS, TABLE_TOP_Z, SceneSpec, quat_z


@dataclass
class Pose2D:
    x: float
    y: float
    yaw_deg: float  # mug: handle direction; coaster: mark direction (0 = +x, away from the robot; 90 = +y, left)


@dataclass
class BeltMug:
    start_s: float  # position along the circle at t = 0 [m], 0 = point nearest the robot
    handle_deg: float  # handle direction relative to the belt's forward direction (counter-clockwise seen from above)


def _layout_dict(task: str, layout) -> dict:
    d = {"task": task, **asdict(layout)}
    if d["mug_models"] is None or all(m == mug_models.DEFAULT for m in d["mug_models"]):
        del d["mug_models"]
    return d


@dataclass
class TableLayout:
    mugs: list[Pose2D]
    coasters: list[Pose2D]
    targets: list[int]  # coaster index for each mug; used only with GeniacEnv(pairing="fixed")
    mug_models: list[str] | None = None  # model of each mug (None: the default model); set by the environment

    def to_dict(self) -> dict:
        return _layout_dict("table", self)


@dataclass
class CircleLayout:
    mugs: list[BeltMug]
    coasters: list[Pose2D]
    targets: list[int]
    speed_cm_s: float  # constant belt speed of the episode, unless the environment is given a belt_speed
    mug_models: list[str] | None = None

    def to_dict(self) -> dict:
        return _layout_dict("circle", self)


# ---------------------------------------------------------------------------------------------------- ranges
@dataclass
class TableRanges:
    """Default layout ranges of the table scene."""

    x: tuple[float, float] = (0.40, 0.59)  # mug and coaster centres [m]: in front of the arms, within reach
    y: tuple[float, float] = (-0.42, 0.42)
    yaw_deg: tuple[float, float] = (-180.0, 180.0)  # mug handle and coaster mark, independent
    min_mug_coaster: float = 0.15  # centre distance [m], every mug to every coaster
    min_mug_mug: float = 0.18  # centre distance between mugs [m]
    min_coaster_coaster: float = 0.22  # centre distance between coasters [m]: their 10 cm placement zones stay apart
    spawn_clearance: float = 0.01  # objects at least this far from the robot at its start pose [m]


@dataclass
class CircleRanges:
    """Default layout ranges of the circular belt scene. The belt runs at a
    constant 6 cm/s unless the environment is given a belt_speed."""

    speed_cm_s: tuple[float, float] = (6.0, 6.0)
    start_s: tuple[float, float] = (0.0, 2 * math.pi * belt_mod.RADIUS)  # anywhere on the circle
    handle_deg: tuple[float, float] = (-180.0, 180.0)
    coaster_yaw_deg: tuple[float, float] = (-180.0, 180.0)
    coaster_xy: tuple[float, float] = belt_mod.CENTER  # centre of the coasters' region (the belt's centre)
    min_mug_arc: float = 0.25  # distance along the circle between mugs at the start [m]
    # One / two / three mugs: every coaster centre is drawn uniformly over the disc of this radius around coaster_xy
    # [m]. One mug: the coaster stays 5 mm inside the belt's inner edge (0.235 m), 2 cm inside the pallets. Several
    # mugs: a mug standing on a coaster also stays clear of a mug passing on the belt, whatever the handle directions,
    # for the models the episode may have (``spacing_problems``). Radius 0 puts the one coaster of a one-mug episode
    # at coaster_xy (as in 0.1.0).
    coaster_region_radius: tuple[float, float, float] = (0.175, 0.13, 0.155)
    min_coaster_coaster: float = 0.17  # centre distance between coasters [m]: mugs on two coasters never touch


def spacing_problems(ranges, reach: float, n_mugs: int = 3, base_reach: float | None = None,
                     other_reach: float | None = None) -> list[str]:
    """Why the layout ranges do not leave room for a mug whose parts reach ``reach`` [m] from its axis, in episodes
    with ``n_mugs`` mugs (empty when they do): two mugs must not touch whatever their handle directions, nor a mug a
    coaster, nor (on the belt) a mug standing on a coaster a mug passing on the belt.

    ``other_reach``: the largest reach of a model the other mugs of the episode may have (default: ``reach``, the same
    model). ``base_reach``: the reach of the mug's parts no higher than the coaster's top (default: ``reach``): only
    these can touch a coaster (a handle higher up may reach over it). The rules between mugs apply only to episodes
    with several mugs; on the belt the coasters then stand anywhere in the disc ``coaster_region_radius`` of that
    number of mugs, at least ``min_coaster_coaster`` apart."""
    out = []
    other = reach if other_reach is None else other_reach
    low = reach if base_reach is None else base_reach
    if isinstance(ranges, TableRanges):
        if n_mugs > 1 and ranges.min_mug_mug < reach + other:
            out.append(f"min_mug_mug {ranges.min_mug_mug} m is below the two mugs' reaches ({reach + other:.4f} m)")
        if ranges.min_mug_coaster < low + COASTER_RADIUS:
            what = "the mug's reach" if low == reach else "the reach of the mug's base"
            out.append(f"min_mug_coaster {ranges.min_mug_coaster} m is below {what} plus the coaster radius "
                       f"({low + COASTER_RADIUS:.4f} m)")
    elif n_mugs > 1:
        chord = 2 * belt_mod.RADIUS * math.sin(ranges.min_mug_arc / (2 * belt_mod.RADIUS))
        if chord < reach + other:
            out.append(f"min_mug_arc {ranges.min_mug_arc} m leaves the mugs {chord:.4f} m apart, below the two mugs' "
                       f"reaches ({reach + other:.4f} m)")
        region = ranges.coaster_region_radius[min(n_mugs, MAX_MUGS) - 1]
        if region + reach > belt_mod.RADIUS - other:
            out.append(f"a mug on a coaster {region} m from the centre reaches a mug on the belt "
                       f"({region + reach + other:.4f} m > {belt_mod.RADIUS} m)")
        if ranges.min_coaster_coaster < reach + other:
            out.append(f"min_coaster_coaster {ranges.min_coaster_coaster} m is below the two mugs' reaches "
                       f"({reach + other:.4f} m)")
    return out


def _ranges(cls, override):
    if override is None:
        return cls()
    if isinstance(override, cls):
        return override
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in dict(override).items()})


# ---------------------------------------------------------------------------------------------------- start poses
# Start pose of both scenes: the arms pulled back toward the robot, out of the placement range, with the wrist
# cameras looking at the table. The arm joints are set to these values, not to those of Enactic's "home" keyframe; the
# other joints (the lifter at its lowest position, the fingers) are as in that keyframe.
START_RIGHT = np.array([-1.2, 0.4, 0.0, 2.4, 0.0, 0.0, 0.0])
MIRROR = np.array([-1, -1, -1, 1, -1, -1, -1], dtype=float)  # left arm = MIRROR * right arm


def set_start_pose(env) -> None:
    """Both arms to the start pose (joint positions and position targets)."""
    for side, q in (("right", START_RIGHT), ("left", START_RIGHT * MIRROR)):
        arm = env.arms[side]
        env.data.qpos[arm.qadr] = q
        env.data.ctrl[arm.act] = q


MAX_MUGS = 3


def _check_n_mugs(n_mugs: int) -> int:
    if n_mugs not in range(1, MAX_MUGS + 1):
        raise ValueError(f"n_mugs must be 1 to {MAX_MUGS}, got {n_mugs!r}")
    return int(n_mugs)


class TableTask:
    name = "table"
    surface_z = TABLE_TOP_Z  # the scorer's lift height is measured from here

    def __init__(self, ranges=None, n_mugs: int = 1, belt_speed=None):
        if belt_speed is not None:
            raise ValueError("belt_speed applies to the circle task only")
        n_mugs = _check_n_mugs(n_mugs)
        self.ranges: TableRanges = _ranges(TableRanges, ranges)
        self.n_mugs = n_mugs

    def scene_spec(self) -> SceneSpec:
        return SceneSpec(n_mugs=self.n_mugs, n_coasters=self.n_mugs, belt=False)

    def sample(self, rng: np.random.Generator, env) -> TableLayout:
        if self.n_mugs > 1:
            return self._sample_many(rng, env)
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
            if env.spawn_clear(lay, r.spawn_clearance):
                return lay
        raise RuntimeError("no valid layout in 10000 draws: check the layout ranges")

    def _sample_many(self, rng: np.random.Generator, env) -> TableLayout:
        """Several mugs and coasters: positions are drawn one object at a time (mugs first), each redrawn until it
        keeps the minimum distances to the objects already placed; the whole layout is redrawn when an object finds
        no free position or the layout is too close to the robot."""
        r = self.ranges
        n = self.n_mugs
        for _ in range(10_000):
            mugs: list[tuple[float, float]] = []
            coasters: list[tuple[float, float]] = []
            ok = True
            for kind in ("mug",) * n + ("coaster",) * n:
                for _ in range(200):
                    p = float(rng.uniform(r.x[0], r.x[1])), float(rng.uniform(r.y[0], r.y[1]))
                    d_mug = r.min_mug_mug if kind == "mug" else r.min_mug_coaster
                    d_coaster = r.min_mug_coaster if kind == "mug" else r.min_coaster_coaster
                    if (all(math.dist(p, q) >= d_mug for q in mugs)
                            and all(math.dist(p, q) >= d_coaster for q in coasters)):
                        (mugs if kind == "mug" else coasters).append(p)
                        break
                else:
                    ok = False
                    break
            if not ok:
                continue
            yaws = rng.uniform(r.yaw_deg[0], r.yaw_deg[1], 2 * n)
            lay = TableLayout(mugs=[Pose2D(x, y, float(yaws[i])) for i, (x, y) in enumerate(mugs)],
                              coasters=[Pose2D(x, y, float(yaws[n + j])) for j, (x, y) in enumerate(coasters)],
                              targets=list(range(n)))
            if env.spawn_clear(lay, r.spawn_clearance):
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

    def copy_state(self, other) -> None:
        pass


class CircleTask:
    name = "circle"
    surface_z = belt_mod.BELT_TOP

    def __init__(self, ranges=None, n_mugs: int = 1, belt_speed=None):
        """``belt_speed``: None (the layout's constant speed), a number [cm/s], knots or a callable: see ``belt``."""
        n_mugs = _check_n_mugs(n_mugs)
        self.ranges: CircleRanges = _ranges(CircleRanges, ranges)
        self.n_mugs = n_mugs
        region = self.ranges.coaster_region_radius[n_mugs - 1]
        edge = math.dist(self.ranges.coaster_xy, belt_mod.CENTER) + region + COASTER_RADIUS
        if region < 0 or edge > belt_mod.INNER_EDGE:
            raise ValueError(f"coaster_region_radius {region} m around {self.ranges.coaster_xy} puts a coaster on the "
                             f"belt (its edge {edge:.4f} m from the belt's centre, the belt's inner edge "
                             f"{belt_mod.INNER_EDGE:.4f} m)")
        belt_mod.make_profile(belt_speed, self.ranges.speed_cm_s[0])  # check the profile now, not at the first reset
        self.belt_speed = belt_speed
        self.belt: belt_mod.Belt | None = None

    def scene_spec(self) -> SceneSpec:
        return SceneSpec(n_mugs=self.n_mugs, n_coasters=self.n_mugs, belt=True)

    def sample(self, rng: np.random.Generator, env) -> CircleLayout:
        if self.n_mugs > 1:
            return self._sample_many(rng)
        r = self.ranges
        start = float(rng.uniform(*r.start_s))
        handle = float(rng.uniform(*r.handle_deg))
        coaster_yaw = float(rng.uniform(*r.coaster_yaw_deg))
        speed = float(rng.uniform(*r.speed_cm_s))
        (x, y), = self._coaster_positions(rng)
        return CircleLayout(mugs=[BeltMug(start, handle)], coasters=[Pose2D(x, y, coaster_yaw)], targets=[0],
                            speed_cm_s=speed)

    def _coaster_positions(self, rng: np.random.Generator) -> list[tuple[float, float]]:
        """The coaster centres: drawn independently and uniformly over the disc ``coaster_region_radius`` (of this
        number of mugs) around ``coaster_xy``; with several coasters the whole set is drawn again until every two
        are at least ``min_coaster_coaster`` apart. Drawn after everything else of the layout, so that the mugs,
        the coaster marks and the belt speed of a seed are those drawn when the coaster stood at the centre (one
        mug) or on a ring around it (several)."""
        r = self.ranges
        n = self.n_mugs
        R = r.coaster_region_radius[n - 1]
        cx, cy = r.coaster_xy

        def draw() -> tuple[float, float]:
            while True:
                p = float(cx + rng.uniform(-R, R)), float(cy + rng.uniform(-R, R))
                if math.dist(p, (cx, cy)) <= R:
                    return p

        for _ in range(10_000):
            pts = [draw() for _ in range(n)]
            if all(math.dist(pts[i], pts[j]) >= r.min_coaster_coaster for i in range(n) for j in range(i + 1, n)):
                return pts
        raise RuntimeError("no valid coaster positions in 10000 draws: check coaster_region_radius and "
                           "min_coaster_coaster")

    def _sample_many(self, rng: np.random.Generator) -> CircleLayout:
        """Several mugs on the belt, at least ``min_mug_arc`` apart along the circle; the coasters anywhere in their
        region (``_coaster_positions``)."""
        r = self.ranges
        n = self.n_mugs
        length = 2 * math.pi * belt_mod.RADIUS

        def arc(a: float, b: float) -> float:
            d = abs(a - b) % length
            return min(d, length - d)

        starts: list[float] = []
        for _ in range(n):
            for _ in range(10_000):
                s = float(rng.uniform(*r.start_s))
                if all(arc(s, q) >= r.min_mug_arc for q in starts):
                    starts.append(s)
                    break
            else:
                raise RuntimeError("no valid start positions in 10000 draws: check start_s and min_mug_arc")
        handles = rng.uniform(r.handle_deg[0], r.handle_deg[1], n)
        rng.uniform(0.0, 360.0)  # was the angle of a ring of coasters: still drawn, so every seed keeps its draws
        coaster_yaws = rng.uniform(r.coaster_yaw_deg[0], r.coaster_yaw_deg[1], n)
        speed = float(rng.uniform(*r.speed_cm_s))
        coasters = [Pose2D(x, y, float(coaster_yaws[j])) for j, (x, y) in enumerate(self._coaster_positions(rng))]
        return CircleLayout(mugs=[BeltMug(s, float(h)) for s, h in zip(starts, handles)], coasters=coasters,
                            targets=list(range(n)), speed_cm_s=speed)

    def reset(self, env, lay: CircleLayout) -> None:
        m, d = env.model, env.data
        if self.belt is None or self.belt.model is not m:  # one belt per compiled scene (mug models)
            self.belt = belt_mod.Belt(m, self.n_mugs)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        set_start_pose(env)
        for j, c in enumerate(lay.coasters):
            env.set_coaster_pose(j, (c.x, c.y, TABLE_TOP_Z), quat_z(c.yaw_deg))
        self.belt.configure(belt_mod.make_profile(self.belt_speed, lay.speed_cm_s), [mg.start_s for mg in lay.mugs])
        v = self.belt.speed(0.0)  # the mug starts moving with its pallet
        for i, mg in enumerate(lay.mugs):
            x, y, h = self.belt.pose(i, 0.0)
            d.qpos[self.belt.qadr[i]] = (x, y, h)
            d.qvel[self.belt.dadr[i]] = 0.0
            env.set_mug_pose(i, (x, y, belt_mod.BELT_TOP + 0.001), quat_z(math.degrees(h) + mg.handle_deg))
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

    def copy_state(self, other: CircleTask) -> None:
        """Take over the belt state (speed profile and speeds set since reset) of the same scene in another env."""
        self.belt.copy_state(other.belt)


def make_task(name: str, ranges=None, n_mugs: int = 1, belt_speed=None):
    if name == "table":
        return TableTask(ranges, n_mugs, belt_speed)
    if name == "circle":
        return CircleTask(ranges, n_mugs, belt_speed)
    raise ValueError(f"unknown task {name!r}: use 'table' or 'circle'")
