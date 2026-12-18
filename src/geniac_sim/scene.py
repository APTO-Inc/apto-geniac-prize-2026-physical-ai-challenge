"""The MuJoCo scene: Enactic's OpenArm v2 Cell with the task objects, and index helpers for the robot.

The robot and the Cell are Enactic's own MJCF from the ``openarm-mujoco`` package (Apache-2.0), loaded as published:
joint limits, PD gains, friction, collision pieces, lights and camera poses are Enactic's. This module only adds the
task objects (mugs, coasters, and for the belt task the belt and the pallets that carry the mugs) and one grasp-frame
site per gripper (used by the scripted experts). Each mug is one of the models of ``mug_models``.

Frames: world Z up, Cell base at the origin, x away from the robot, y to the robot's left. The table top (white
sheet) is at z = ``TABLE_TOP_Z``. Mug frame: origin at the centre of its bottom face, handle along +X. Coaster frame:
origin at the centre of its bottom face, red mark along +X. Quaternions are (w, x, y, z).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import mujoco
import numpy as np

from . import mug_models

ASSETS = mug_models.ASSETS

TABLE_TOP_Z = 1.0095
PHYSICS_DT = 1.0 / 960.0  # Enactic uses 1 ms; 1/960 s gives exactly 32 physics steps per 30 Hz control step
CONTROL_HZ = 30
SUBSTEPS = round(1.0 / (CONTROL_HZ * PHYSICS_DT))

MUG_HEIGHT = mug_models.get(mug_models.DEFAULT).height  # the default mug model's; each model has its own height
COASTER_THICKNESS = 0.005
COASTER_RADIUS = 0.055

# Camera names in the observation -> camera names in Enactic's MJCF. Resolutions are Enactic's.
CAMERAS = {
    "ceiling": "camera_ceiling",  # 960 x 600
    "head_left": "camera_head_left",  # 1280 x 720 (head stereo camera, left image)
    "head_right": "camera_head_right",  # 1280 x 720 (head stereo camera, right image)
    "wrist_left": "camera_wrist_left",  # 960 x 600
    "wrist_right": "camera_wrist_right",  # 960 x 600
}
DEPTH_CAMERAS = ("ceiling",)  # cameras that also give a depth image (the real ceiling camera is a RealSense D435)

# Grasp frame of each gripper in its ee_base_link: x out of the gripper, y the finger opening direction, z along the
# 55 mm width of the fingers. The scripted experts steer this frame; the policy never sees it.
GRASP_IN_EE_POS = (-0.00143, 0.0, -0.138)
GRASP_IN_EE_QUAT = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)

# Finger joint 1 of each gripper [rad]: fully open, and the command limit 0.4 rad past closed (the fingers touch at 0).
FINGER_OPEN = {"left": 0.7854, "right": -0.7854}
FINGER_SQUEEZE = {"left": -0.4, "right": 0.4}
ARMS = ("left", "right")


@dataclass(frozen=True)
class SceneSpec:
    n_mugs: int = 1
    n_coasters: int = 1
    belt: bool = False  # circular belt with one pallet per mug
    mugs: tuple[str, ...] = ()  # model of each mug (``mug_models``); empty: the default model for every mug

    def mug_model(self, i: int) -> str:
        return self.mugs[i] if self.mugs else mug_models.DEFAULT


def cell_xml() -> str:
    from openarm_mujoco.v2 import openarm_cell_xml

    return openarm_cell_xml()


def build_model(spec: SceneSpec) -> mujoco.MjModel:
    """Compile the Cell with ``spec.n_mugs`` mugs (of the models ``spec.mugs``), ``spec.n_coasters`` coasters and, if
    asked, the belt."""
    # Enactic's cell.xml attaches its assembly with an empty prefix, which MuJoCo warns about; harmless here.
    previous = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(lambda msg: None if "empty prefix" in msg else print(f"MuJoCo warning: {msg}"))
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
            return _build(spec)
    finally:
        mujoco.set_mju_user_warning(previous)


def _build(spec: SceneSpec) -> mujoco.MjModel:
    s = mujoco.MjSpec.from_file(cell_xml())
    s.option.timestep = PHYSICS_DT
    s.visual.global_.offwidth = max(1280, s.visual.global_.offwidth)
    s.visual.global_.offheight = max(720, s.visual.global_.offheight)
    for side in ARMS:
        s.body(f"openarm_{side}_ee_base_link").add_site(
            name=f"{side}_grasp", pos=list(GRASP_IN_EE_POS), quat=list(GRASP_IN_EE_QUAT), size=[0.004] * 3,
            rgba=[0, 1, 0, 1], group=4)
    for i in range(spec.n_mugs):
        _attach(s, spec.mug_model(i), f"mug{i}/", pos=(1.6 + 0.2 * i, 0.0, 0.0))
    for j in range(spec.n_coasters):
        _attach(s, "coaster", f"coaster{j}/", pos=(1.6 + 0.2 * j, 0.6, 0.0))
    if spec.belt:
        from . import belt

        belt.add_to_spec(s, spec.n_mugs)
    return s.compile()


def _attach(s: mujoco.MjSpec, name: str, prefix: str, pos) -> None:
    child = mujoco.MjSpec.from_file(str(ASSETS / name / f"{name}.xml"))
    frame = s.worldbody.add_frame(pos=list(pos))
    s.attach(child, frame=frame, prefix=prefix)


# ---------------------------------------------------------------------------------------------------- indices
class Arm:
    """Indices of one arm and its gripper, and the gripper command conversion."""

    def __init__(self, model: mujoco.MjModel, side: str):
        m = model
        self.side = side
        joints = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in joints])
        self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in joints])
        self.lo = np.array([m.jnt_range[m.joint(n).id][0] for n in joints])
        self.hi = np.array([m.jnt_range[m.joint(n).id][1] for n in joints])
        self.act = np.array([m.actuator(f"{side}_joint{i}_ctrl").id for i in range(1, 8)])
        self.finger_act = m.actuator(f"{side}_finger1_ctrl").id
        self.finger_qadr = m.jnt_qposadr[m.joint(f"openarm_{side}_finger_joint1").id]
        self.site = m.site(f"{side}_grasp").id
        self.pads = [m.geom(f"finger_inner_{side}_collision_00").id, m.geom(f"finger_outer_{side}_collision_00").id]
        # All collision geoms of each finger body (inner, outer): a grasp is both fingers touching the object.
        self.fingers = [{g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == m.geom_bodyid[p]}
                        for p in self.pads]
        prefix = f"openarm_{side}_"
        self.geoms = {g for g in range(m.ngeom)
                      if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(prefix)}
        self.open = FINGER_OPEN[side]
        self.squeeze = FINGER_SQUEEZE[side]

    def gripper_to_rad(self, u: float) -> float:
        """Gripper command (0 = fully open, 1 = squeeze 0.4 rad past closed) -> finger joint target [rad]."""
        return self.open + float(u) * (self.squeeze - self.open)

    def rad_to_gripper(self, q: float) -> float:
        """Finger joint position [rad] -> the same units as the command (0 open, about 0.66 closed)."""
        return (float(q) - self.open) / (self.squeeze - self.open)


class Objects:
    """Indices of the mugs and coasters of a compiled scene. ``mug_model[i]``: the model name of mug i."""

    def __init__(self, model: mujoco.MjModel, spec: SceneSpec):
        m = model
        self.mug_model = [spec.mug_model(i) for i in range(spec.n_mugs)]
        self.mug_body = [m.body(f"mug{i}/{name}").id for i, name in enumerate(self.mug_model)]
        self.mug_qadr = [m.jnt_qposadr[m.body_jntadr[b]] for b in self.mug_body]
        self.mug_dadr = [m.jnt_dofadr[m.body_jntadr[b]] for b in self.mug_body]
        self.mug_geoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
                          for b in self.mug_body]
        self.mug_geom_array = [np.array(gs, dtype=np.int64) for gs in self.mug_geoms]
        # The points that bound each mug's collision shape (mesh vertices, box corners) in their geom frames, and the
        # geom of each point: the lowest of them is the mug's lowest point (``mug_lowest_z``).
        self.mug_points = [_hull_points(m, gs) for gs in self.mug_geoms]
        self.coaster_body = [m.body(f"coaster{j}/coaster").id for j in range(spec.n_coasters)]
        self.coaster_mocap = [m.body_mocapid[b] for b in self.coaster_body]
        self.coaster_geoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
                              for b in self.coaster_body]
        self.coaster_geom_array = [np.array(gs, dtype=np.int64) for gs in self.coaster_geoms]


def _hull_points(m: mujoco.MjModel, geoms: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Points in each geom's frame whose convex hull is the geom's collision shape (mesh vertices; box corners), and
    the geom index of each point."""
    pts, owner = [], []
    for g in geoms:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            p = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            p = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
        else:
            raise ValueError(f"mug collision geom {m.geom(g).name!r}: only meshes and boxes are supported")
        pts.append(np.asarray(p, dtype=np.float64))
        owner.append(np.full(len(p), g, dtype=np.int64))
    return np.concatenate(pts), np.concatenate(owner)


# ---------------------------------------------------------------------------------------------------- math
def quat_z(deg: float) -> np.ndarray:
    h = math.radians(deg) / 2
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


def quat_mul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_apply(q, v) -> np.ndarray:
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(q, dtype=np.float64))
    return r.reshape(3, 3) @ np.asarray(v, dtype=np.float64)


def mat_to_quat(mat9) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat9, dtype=np.float64).reshape(9))
    return q


def yaw_deg(q) -> float:
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def tilt_deg(q) -> float:
    up = quat_apply(q, (0.0, 0.0, 1.0))
    return math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def look_at_camera(eye, target) -> mujoco.MjvCamera:
    """Free camera at ``eye`` looking at ``target`` (world, m); for overview videos only."""
    cam = mujoco.MjvCamera()
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    v = target - eye
    cam.lookat[:] = target
    cam.distance = float(np.linalg.norm(v))
    cam.azimuth = math.degrees(math.atan2(v[1], v[0]))
    cam.elevation = math.degrees(math.asin(v[2] / cam.distance))
    return cam
