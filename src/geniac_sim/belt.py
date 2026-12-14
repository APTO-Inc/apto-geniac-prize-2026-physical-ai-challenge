"""The circular belt: track, mug motion, and the pallets that carry the mugs.

A circle of radius ``RADIUS`` around ``CENTER`` on the table. The travel coordinate ``s`` (metres along the circle)
is 0 at the point nearest the robot; the mug runs counter-clockwise seen from above: near -> right arm's side (-y) ->
far side -> left arm's side (+y).

Each mug rides on a pallet (10 x 10 x 1.5 cm) on x / y slide joints and a yaw hinge. Before every physics step the
pallet's joint positions are set to its point on the path and its joint velocities to that step's displacement, so
the contacts see the belt's velocity and friction carries the mug. The belt itself (the ring) is drawn for the
cameras only.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .scene import TABLE_TOP_Z

CENTER = (0.38, 0.0)
RADIUS = 0.30
BELT_WIDTH = 0.13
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
    """Mug travel around the circle at the belt speed ``v`` [m/s]: position s(t) and the time to reach each point."""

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


class Belt:
    """Drives the pallets of one episode."""

    def __init__(self, model: mujoco.MjModel, n_pallets: int):
        m = model
        self.qadr = [[m.jnt_qposadr[m.joint(f"pallet{i}_{n}").id] for n in ("x", "y", "yaw")] for i in range(n_pallets)]
        self.dadr = [[m.jnt_dofadr[m.joint(f"pallet{i}_{n}").id] for n in ("x", "y", "yaw")] for i in range(n_pallets)]
        self.track: CircleTrack | None = None
        self.motion: Motion | None = None
        self.starts: list[float] = []

    def configure(self, speed_cm_s: float, starts: list[float]) -> None:
        self.track = CircleTrack()
        self.motion = Motion(self.track, max(speed_cm_s, 1e-6) / 100.0)
        self.starts = list(starts)

    def pose(self, i: int, t: float):
        """(x, y, heading) of pallet i at time t."""
        x, y, h = self.track.eval(self.motion.s_at(self.starts[i], t))
        return float(x), float(y), float(h)

    def step_poses(self, t0: float, h: float, n: int) -> np.ndarray:
        """Pallet poses (x, y, heading) at t0 + k h for k = 0..n: array (n + 1, pallets, 3)."""
        t = t0 + h * np.arange(n + 1)
        out = np.zeros((n + 1, len(self.starts), 3))
        for i, s0 in enumerate(self.starts):
            x, y, hd = self.track.eval(self.motion.s_at(s0, t))
            out[:, i] = np.stack([x, y, hd], axis=1)
        return out

    def drive(self, data: mujoco.MjData, poses: np.ndarray, k: int, h: float) -> None:
        """Before physics step k of a control step: pallets at their path pose, moving to the next pose."""
        for i in range(len(self.starts)):
            dq = poses[k + 1, i] - poses[k, i]
            dq[2] = (dq[2] + math.pi) % (2 * math.pi) - math.pi
            data.qpos[self.qadr[i]] = poses[k, i]
            data.qvel[self.dadr[i]] = dq / h
