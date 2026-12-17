"""The circular belt: track, mug motion, and the pallets that carry the mugs.

A circle of radius ``RADIUS`` around ``CENTER`` on the table. The travel coordinate ``s`` (metres along the circle)
is 0 at the point nearest the robot; the mug runs counter-clockwise seen from above: near -> right arm's side (-y) ->
far side -> left arm's side (+y).

Each mug rides on a pallet (10 x 10 x 1.5 cm) on x / y slide joints and a yaw hinge. Before every physics step the
pallet's joint positions are set to its point on the path and its joint velocities to that step's displacement, so
the contacts see the belt's velocity and friction carries the mug. The belt itself (the ring) is drawn for the
cameras only.

Belt speed. The belt speed is a signed function of time v(t) [m/s] (positive: the direction above; negative: the
other way; 0: stopped), and every pallet is at its start point plus the belt's travel D(t), the integral of v from 0
to t. D is evaluated at every physics step, so the pallets follow the commanded speed exactly, also within a control
step and through stops and reversals. ``make_profile`` builds v(t) from ``GeniacEnv(belt_speed=...)``:

* None: the layout's constant speed (``CircleLayout.speed_cm_s``, 6 cm/s by default);
* a number [cm/s]: that constant speed;
* a list of (t [s], v [cm/s]) knots, or ``{"knots": [...], "interp": "linear" | "step"}``: linear interpolation
  between the knots (the default) or a step to each knot's speed at its time (two knots at the same time make a step
  in "linear" too); before the first knot the first speed, after the last knot the last speed. With ``"period": P``
  [s] in the dict, the speed over [0, P) repeats every P seconds (the knots lie within [0, P]): v(t) = v(t - nP)
  for nP <= t < (n + 1)P. D(t) is the exact integral of this piecewise linear (or piecewise constant) speed;
* a callable f(t [s]) -> v [cm/s]: called with the start time of every control step (k / 30 s); the belt keeps that
  speed for the step. It must depend on the time only (it may be called ahead of the episode time); for closed-loop
  control use ``GeniacEnv.set_belt_speed``.

``Belt.set_speed`` (``GeniacEnv.set_belt_speed``) replaces the speed from the current time on by a constant, until
the next call; the travel up to that time is kept, so the pallets do not jump.

The five published belt motions of the evaluation are knot files in ``data/belt_profiles/``, named in
``PROFILE_NAMES``; ``named_profile(name)`` gives one as a ``belt_speed`` value (``--belt-profile NAME`` in the tools).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from importlib import resources

import mujoco
import numpy as np

CONTROL_HZ = 30  # a callable speed profile is sampled once per control step, at k / CONTROL_HZ

from .scene import TABLE_TOP_Z

CENTER = (0.38, 0.0)
RADIUS = 0.30
BELT_WIDTH = 0.13
INNER_EDGE = RADIUS - BELT_WIDTH / 2  # the belt's inner edge, from CENTER [m]
BELT_HEIGHT = 0.02
BELT_TOP = TABLE_TOP_Z + BELT_HEIGHT
PALLET_SIZE, PALLET_GAP, PALLET_MASS, PALLET_FRICTION = 0.10, 0.005, 20.0, 0.8


# ---------------------------------------------------------------------------------------------------- scene
def annulus_mesh(cx, cy, r_in, r_out, z0, z1, n=512):
    """Closed ring (top, bottom, outer and inner walls); vertices duplicated per face group for crisp edges."""
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    o_t, i_t, o_b, i_b = (np.stack([cx + r * c, cy + r * s, np.full(n, z)], axis=1)
                          for r, z in ((r_out, z1), (r_in, z1), (r_out, z0), (r_in, z0)))
    verts, faces = [], []

    def band(a_, b_, flip):
        base = sum(len(v) for v in verts)
        verts.extend([a_, b_])
        for k in range(n):
            j = (k + 1) % n
            a0, a1, b0, b1 = base + k, base + j, base + n + k, base + n + j
            for t in ((a0, a1, b1), (a0, b1, b0)):
                faces.append((t[0], t[2], t[1]) if flip else t)

    band(o_t, i_t, False)
    band(o_b, i_b, True)
    band(o_b, o_t, True)
    band(i_b, i_t, False)
    return np.concatenate(verts), np.array(faces)


def add_to_spec(spec: mujoco.MjSpec, n_pallets: int) -> None:
    v, f = annulus_mesh(CENTER[0], CENTER[1], RADIUS - BELT_WIDTH / 2, RADIUS + BELT_WIDTH / 2, TABLE_TOP_Z,
                        TABLE_TOP_Z + BELT_HEIGHT - 0.002)
    mesh = spec.add_mesh(name="belt_ring")
    mesh.uservert = v.reshape(-1).tolist()
    mesh.userface = f.reshape(-1).tolist()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(name="belt_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="belt_ring", contype=0,
                            conaffinity=0, group=2, rgba=[0.12, 0.12, 0.13, 1])
    th = BELT_HEIGHT - PALLET_GAP
    for i in range(n_pallets):
        body = spec.worldbody.add_body(name=f"pallet{i}", pos=[0.0, 0.0, BELT_TOP - th / 2])
        for name, typ, axis in (("x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
                                ("y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                                ("yaw", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])):
            body.add_joint(name=f"pallet{i}_{name}", type=typ, axis=axis, armature=1000.0)
        body.add_geom(name=f"pallet{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[PALLET_SIZE / 2, PALLET_SIZE / 2, th / 2], mass=PALLET_MASS,
                      friction=[PALLET_FRICTION, 0.01, 0.0001], condim=4, solref=[0.005, 1],
                      rgba=[0.55, 0.42, 0.25, 1])


# ---------------------------------------------------------------------------------------------------- track
class CircleTrack:
    """Circle of radius R around (cx, cy); s = 0 at the near point (x = cx - R)."""

    def __init__(self, cx: float = CENTER[0], cy: float = CENTER[1], radius: float = RADIUS):
        self.cx, self.cy, self.R = cx, cy, radius
        self.L = 2.0 * math.pi * radius

    def eval(self, s):
        """Travel coordinate(s) -> x, y, heading of travel [rad]."""
        s = np.remainder(np.asarray(s, dtype=np.float64), self.L)
        a = math.pi + s / self.R
        x = self.cx + self.R * np.cos(a)
        y = self.cy + self.R * np.sin(a)
        h = a + 0.5 * math.pi
        h = np.remainder(h + math.pi, 2 * math.pi) - math.pi
        return x, y, h


class Motion:
    """Mug travel around the circle at a constant belt speed ``v`` > 0 [m/s]: position s(t) and the time to reach each
    point (used by the circle expert's planner)."""

    def __init__(self, track: CircleTrack, speed: float):
        self.track, self.L = track, track.L
        self.v = float(speed)
        self.T = self.L / self.v  # lap time

    def tau_at(self, s):
        """Time to reach travel coordinate(s) s from s = 0."""
        return np.remainder(np.asarray(s, dtype=np.float64), self.L) / self.v

    def s_at(self, s0: float, t):
        """Position at time(s) t of a mug that was at s0 at t = 0 (float for a float t, array for an array)."""
        out = np.remainder(s0 + self.v * np.asarray(t, dtype=np.float64), self.L)
        return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------------------------------- speed
def _out(x: np.ndarray):
    return float(x) if x.ndim == 0 else x


class ConstantSpeed:
    """v(t) = v [m/s]."""

    def __init__(self, v: float):
        self.v = float(v)

    def speed(self, t: float) -> float:
        return self.v

    def travel(self, t):
        return _out(self.v * np.asarray(t, dtype=np.float64))

    def constant_from(self, t: float) -> float | None:
        return self.v

    def describe(self):
        return {"speed_cm_s": self.v * 100.0}


class KnotSpeed:
    """Speed knots (t [s], v [m/s]) with linear or step interpolation; constant before the first and after the last
    knot. With a ``period`` P [s] the speed over [0, P) repeats every P seconds. ``travel`` is the exact integral from
    0."""

    def __init__(self, knots, interp: str = "linear", period: float | None = None):
        if interp not in ("linear", "step"):
            raise ValueError(f'interp must be "linear" or "step", got {interp!r}')
        k = np.asarray(knots, dtype=np.float64)
        if k.ndim != 2 or k.shape[1] != 2 or len(k) == 0:
            raise ValueError("belt speed knots must be a non-empty list of (t_s, cm_s) pairs")
        if not np.all(np.isfinite(k)):
            raise ValueError("belt speed knots must be finite")
        if np.any(np.diff(k[:, 0]) < 0):
            raise ValueError("belt speed knot times must not decrease")
        self.interp = interp
        self.raw = [(float(t), float(v) * 100.0) for t, v in k]  # as given: (s, cm/s)
        t_raw, v_raw = k[:, 0], k[:, 1]
        v0 = self._speed(t_raw, v_raw, 0.0)
        keep = t_raw > 0.0
        self.T = np.concatenate([[0.0], t_raw[keep]])
        self.V = np.concatenate([[v0], v_raw[keep]])
        dT = np.diff(self.T)
        if interp == "linear":
            area = 0.5 * (self.V[:-1] + self.V[1:]) * dT
            self.slope = np.concatenate([np.divide(np.diff(self.V), dT, out=np.zeros_like(dT), where=dT > 0), [0.0]])
        else:
            area = self.V[:-1] * dT
            self.slope = np.zeros(len(self.T))
        self.cum = np.concatenate([[0.0], np.cumsum(area)])  # travel at each knot time
        self.period = None
        if period is not None:
            p = float(period)
            if not (math.isfinite(p) and p > 0.0):
                raise ValueError(f"belt speed period must be a positive number of seconds, got {period!r}")
            if k[-1, 0] > p:
                raise ValueError(f"belt speed knot times must lie within the period ({p} s), got {k[-1, 0]} s")
            self.period = p
            self.period_travel = float(self._travel(np.float64(p)))  # travel over one period

    def _speed(self, T: np.ndarray, V: np.ndarray, t: float) -> float:
        j = int(np.searchsorted(T, t, side="right")) - 1
        if j < 0:
            return float(V[0])
        if self.interp == "step" or j == len(T) - 1:
            return float(V[j])
        return float(V[j] + (V[j + 1] - V[j]) * (t - T[j]) / (T[j + 1] - T[j]))

    def _wrap(self, t: np.ndarray):
        """(whole periods before t, time since the start of t's period); (0, t) without a period and for t < P
        (exactly t, so the first period is the knots' own speed and travel)."""
        if self.period is None:
            return np.zeros_like(t), t
        n, r = np.divmod(t, self.period)  # r = fmod(t, P): exact
        before = t < 0.0
        return np.where(before, 0.0, n), np.where(before, t, r)

    def speed(self, t: float) -> float:
        _, r = self._wrap(np.float64(t))
        return self._speed(self.T, self.V, float(r))

    def _travel(self, t: np.ndarray) -> np.ndarray:
        j = np.clip(np.searchsorted(self.T, t, side="right") - 1, 0, len(self.T) - 1)
        dt = t - self.T[j]
        return self.cum[j] + self.V[j] * dt + 0.5 * self.slope[j] * dt * dt

    def travel(self, t):
        t = np.asarray(t, dtype=np.float64)
        if self.period is None:
            return _out(self._travel(t))
        n, r = self._wrap(t)
        return _out(n * self.period_travel + self._travel(r))

    def constant_from(self, t: float) -> float | None:
        """The speed if it stays the same from t on, else None (with a period: only if it is the same all along)."""
        j = 0 if self.period is not None else max(int(np.searchsorted(self.T, t, side="right")) - 1, 0)
        later = self.V[j:]
        return float(self.V[j]) if np.all(later == self.V[j]) else None

    def describe(self):
        out = {"knots": [list(k) for k in self.raw], "interp": self.interp}
        if self.period is not None:
            out["period"] = self.period
        return out


class SampledSpeed:
    """A callable f(t [s]) -> v [cm/s], evaluated at the start of every control step and held for the step."""

    def __init__(self, f: Callable[[float], float], hz: int = CONTROL_HZ):
        self.f, self.hz = f, hz
        self.v: list[float] = []  # m/s during control step k
        self.cum = [0.0]  # travel at the start of control step k

    def _need(self, k: int) -> None:
        while len(self.v) <= k:
            j = len(self.v)
            val = float(self.f(j / self.hz))
            if not math.isfinite(val):
                raise ValueError(f"belt speed function returned {val!r} at t = {j / self.hz:.4f} s")
            self.v.append(val / 100.0)
            self.cum.append(self.cum[-1] + self.v[-1] / self.hz)

    def _step(self, t):
        return np.maximum(np.floor(np.asarray(t, dtype=np.float64) * self.hz + 1e-9), 0).astype(np.int64)

    def speed(self, t: float) -> float:
        k = int(self._step(t))
        self._need(k)
        return self.v[k]

    def travel(self, t):
        t = np.asarray(t, dtype=np.float64)
        k = self._step(t)
        self._need(int(k.max(initial=0)))
        v, cum = np.asarray(self.v), np.asarray(self.cum)
        return _out(cum[k] + v[k] * (t - k / self.hz))

    def constant_from(self, t: float) -> float | None:
        return None  # unknown for an arbitrary function

    def describe(self):
        return {"function": getattr(self.f, "__name__", "callable")}


def make_profile(spec, default_cm_s: float):
    """The belt speed profile for ``GeniacEnv(belt_speed=spec)``: see the module docstring."""
    if spec is None:
        return ConstantSpeed(default_cm_s / 100.0)
    if callable(spec):
        return SampledSpeed(spec)
    if isinstance(spec, dict):
        unknown = set(spec) - {"knots", "interp", "period"}
        if unknown or "knots" not in spec:
            raise ValueError(f'a belt speed dict needs "knots" (and optionally "interp" and "period"), got keys '
                             f"{sorted(spec)}")
        return KnotSpeed([(t, v / 100.0) for t, v in spec["knots"]], spec.get("interp", "linear"), spec.get("period"))
    if isinstance(spec, (list, tuple)):
        return KnotSpeed([(t, v / 100.0) for t, v in spec])
    v = float(spec)
    if not math.isfinite(v):
        raise ValueError(f"belt speed must be finite, got {spec!r}")
    return ConstantSpeed(v / 100.0)


# The published belt motions of the evaluation, one knot file each in data/belt_profiles/: constant +6 cm/s;
# backward -6 cm/s; stop and go (+6 cm/s, stopping for 2 s from 4, 10, 16 and 22 s); reversal (+6 cm/s, -6 cm/s
# from 5 s, +6 cm/s again from 15 s); fast +30 cm/s. Speed changes start at the stated time and ramp at 50 cm/s².
# Each motion is 30 s long and repeats every 30 s, so episodes with two or three mugs (60 s, 90 s) run it two or three
# times: stop and go and reversal carry "period": 30; the constant speeds repeat as they are.
PROFILE_NAMES = ("constant", "backward", "stop_and_go", "reversal", "fast")


def named_profile(name: str) -> dict:
    """The ``belt_speed`` value of a published belt motion (the knots of ``data/belt_profiles/<name>.json``), e.g.
    ``GeniacEnv("circle", belt_speed=named_profile("reversal"))``."""
    if name not in PROFILE_NAMES:
        raise ValueError(f"unknown belt profile {name!r}; the names are {', '.join(PROFILE_NAMES)}")
    return json.loads(resources.files("geniac_sim").joinpath(f"data/belt_profiles/{name}.json").read_text())


# ---------------------------------------------------------------------------------------------------- belt
class Belt:
    """Drives the pallets of one episode."""

    def __init__(self, model: mujoco.MjModel, n_pallets: int):
        m = self.model = model
        self.qadr = [[m.jnt_qposadr[m.joint(f"pallet{i}_{n}").id] for n in ("x", "y", "yaw")] for i in range(n_pallets)]
        self.dadr = [[m.jnt_dofadr[m.joint(f"pallet{i}_{n}").id] for n in ("x", "y", "yaw")] for i in range(n_pallets)]
        self.track: CircleTrack | None = None
        self.starts: list[float] = []
        # (start time [s], travel at that time [m], profile): the profile given at reset from t = 0, then one constant
        # speed per set_speed call; a segment's travel is its start travel plus its profile's travel since its start.
        self.segments: list[tuple[float, float, object]] = []
        self.revision = 0  # counts set_speed calls since configure (lets a planner notice a change)

    def configure(self, profile, starts: list[float]) -> None:
        self.track = CircleTrack()
        self.segments = [(0.0, 0.0, profile)]
        self.starts = list(starts)
        self.revision = 0

    def copy_state(self, other: Belt) -> None:
        """Take over the speed and the starts of another belt of the same scene (e.g. for a trial on a copy)."""
        self.track = CircleTrack()
        self.segments = list(other.segments)
        self.starts = list(other.starts)
        self.revision = other.revision

    # ------------------------------------------------------------------------------------------------ speed
    def _segment(self, t: float) -> int:
        return max(k for k, seg in enumerate(self.segments) if k == 0 or seg[0] <= t)

    def travel(self, t):
        """Travel D(t) of the belt since t = 0 [m] (signed; float for a float t, array for an array)."""
        base = self.segments[0][2].travel(t)
        if len(self.segments) == 1:
            return base  # the reset profile's own closed form
        t = np.asarray(t, dtype=np.float64)
        out = np.asarray(base, dtype=np.float64)
        for t_k, d_k, prof in self.segments[1:]:
            out = np.where(t >= t_k, d_k + np.asarray(prof.travel(t - t_k)), out)
        return _out(out)

    def speed(self, t: float) -> float:
        """Belt speed at time t [m/s] (from t on: a change at t counts)."""
        t_k, _, prof = self.segments[self._segment(t)]
        return prof.speed(t - t_k)

    def constant_speed_from(self, t: float) -> float | None:
        """The belt speed [m/s] if it stays the same from time t on, else None (also None for a callable profile)."""
        out = None
        for k, (t_k, _, prof) in enumerate(self.segments):
            t_end = self.segments[k + 1][0] if k + 1 < len(self.segments) else math.inf
            if t_end <= t:
                continue
            v = prof.constant_from(max(t, t_k) - t_k)
            if v is None or (out is not None and v != out):
                return None
            out = v
        return out

    def set_speed(self, t: float, v: float) -> None:
        """From time t on, the belt runs at v [m/s] (until the next call). A call at the same time replaces it."""
        if not math.isfinite(v):
            raise ValueError(f"belt speed must be finite, got {v!r}")
        d = float(self.travel(t))
        self.segments = [seg for k, seg in enumerate(self.segments) if k == 0 or seg[0] < t]
        self.segments.append((float(t), d, ConstantSpeed(v)))
        self.revision += 1

    def describe(self):
        """The speed profile given at reset (JSON-friendly), and the speeds set since then."""
        out = dict(self.segments[0][2].describe())
        if len(self.segments) > 1:
            out["set"] = [{"t_s": t_k, "speed_cm_s": prof.v * 100.0} for t_k, _, prof in self.segments[1:]]
        return out

    # ------------------------------------------------------------------------------------------------ poses
    def s_at(self, i: int, t):
        """Travel coordinate of pallet i at time(s) t [m]."""
        return _out(np.remainder(self.starts[i] + np.asarray(self.travel(t)), self.track.L))

    def pose(self, i: int, t: float):
        """(x, y, heading) of pallet i at time t."""
        x, y, h = self.track.eval(self.s_at(i, t))
        return float(x), float(y), float(h)

    def step_poses(self, t0: float, h: float, n: int) -> np.ndarray:
        """Pallet poses (x, y, heading) at t0 + k h for k = 0..n: array (n + 1, pallets, 3)."""
        t = t0 + h * np.arange(n + 1)
        out = np.zeros((n + 1, len(self.starts), 3))
        for i in range(len(self.starts)):
            x, y, hd = self.track.eval(self.s_at(i, t))
            out[:, i] = np.stack([x, y, hd], axis=1)
        return out

    def drive(self, data: mujoco.MjData, poses: np.ndarray, k: int, h: float) -> None:
        """Before physics step k of a control step: pallets at their path pose, moving to the next pose."""
        for i in range(len(self.starts)):
            dq = poses[k + 1, i] - poses[k, i]
            dq[2] = (dq[2] + math.pi) % (2 * math.pi) - math.pi
            data.qpos[self.qadr[i]] = poses[k, i]
            data.qvel[self.dadr[i]] = dq / h
