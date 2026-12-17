"""Helpers shared by the scripted experts: the mug model's grasps and their targets, the finger opening for a gap,
grasp-frame IK and interpolation."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .. import mug_models
from ..scene import quat_apply, quat_conj, quat_mul, quat_z, wrap_deg

IK_GAIN_PER_QUARTER_STEP = 0.06  # share of the pose error corrected per quarter of a 30 Hz step
IK_GAIN = 1.0 - (1.0 - IK_GAIN_PER_QUARTER_STEP) ** 4.0  # share corrected per 30 Hz step (0.219)

# Raised posture of the right arm (left arm: MIRROR * this): the hand high above the right half of the table
# (grasp frame at about (0.38, -0.12, 1.46), every hand part above z = 1.26 and at y < -0.09). The joint-space moves
# between this posture and the start pose, and between this posture and the circle expert's waiting posture, pass
# over no mug: checked kinematically for mugs at every point of the belt and every point of the table placement range.
RAISED_RIGHT = np.array([0.085, 1.318, 0.372, 2.403, -0.03, -0.172, -0.038])


def model_grasps(env, mug: int, alphas=None, grasps=None, families=None) -> tuple[tuple[int, mug_models.Grasp], ...]:
    """The grasps of mug ``mug``'s model as (index in the model's ``grasps``, grasp), restricted to those with an alpha
    in ``alphas``, an index in ``grasps`` and a family in ``families`` when given."""
    model = mug_models.get(env.mug_models[mug])
    out = tuple((k, g) for k, g in enumerate(model.grasps)
                if (alphas is None or g.alpha_deg in tuple(alphas)) and (grasps is None or k in tuple(grasps))
                and (families is None or g.family in tuple(families)))
    if not out:
        raise ValueError(f"mug model {model.name!r} has no grasp with alpha in {alphas!r}, index in {grasps!r} and "
                         f"family in {families!r}")
    return out


def quat_y(deg: float) -> np.ndarray:
    h = math.radians(deg) / 2
    return np.array([math.cos(h), 0.0, math.sin(h), 0.0])


def grasp_target(mug_p, mug_yaw_deg: float, grasp: mug_models.Grasp):
    """World pose of ``grasp``'s grasp frame for an upright mug at ``mug_p`` (centre of its bottom face) with yaw
    ``mug_yaw_deg``: (position, quaternion, approach direction = the frame's x axis)."""
    hq = quat_z(wrap_deg(mug_yaw_deg - grasp.alpha_deg))
    d = quat_apply(hq, (1, 0, 0))
    p = np.asarray(mug_p, dtype=float) - grasp.back * d
    if grasp.side:
        p = p + grasp.side * quat_apply(hq, (0, 1, 0))
    p[2] = mug_p[2] + grasp.height
    if not grasp.pitch_deg and not grasp.tilt_deg:
        return p, hq, d
    q = hand_turn(hq, grasp)
    return p, q, quat_apply(q, (1, 0, 0))


def hand_turn(hq, grasp: mug_models.Grasp) -> np.ndarray:
    """The grasp frame's orientation from the hand's heading quaternion ``hq``: pitched by the grasp's pitch about
    the closing axis, then turned by its tilt about the pads' width axis."""
    q = quat_mul(hq, quat_y(grasp.pitch_deg)) if grasp.pitch_deg else np.asarray(hq, dtype=float)
    return quat_mul(q, quat_z(grasp.tilt_deg)) if grasp.tilt_deg else q


_PADS: dict = {}


def pad_geometry(env) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The right gripper's finger opening angle [rad, 0 closed] against the half gap between the inner faces of its
    two finger pads and the pads' centre along the approach, both in the grasp frame [m] (the left gripper is its
    mirror image). From the pad meshes at 158 angles, kinematics only."""
    if "table" not in _PADS:
        m = env.model
        d = mujoco.MjData(m)
        arm = env.arms["right"]
        pad = arm.pads[0]
        mesh = m.geom_dataid[pad]
        verts = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        q2 = m.jnt_qposadr[m.joint("openarm_right_finger_joint2").id]
        rows = []
        for th in np.linspace(0.0, 0.7854, 158):
            d.qpos[arm.finger_qadr] = d.qpos[q2] = -th
            mujoco.mj_kinematics(m, d)
            w = verts @ d.geom_xmat[pad].reshape(3, 3).T + d.geom_xpos[pad]  # world
            g = (w - d.site_xpos[arm.site]) @ d.site_xmat[arm.site].reshape(3, 3)  # grasp frame
            rows.append((th, float(np.min(np.abs(g[:, 1]))), float(np.mean(g[:, 0]))))
        t = np.array(rows)
        _PADS["table"] = (t[:, 0], t[:, 1], t[:, 2])
    return _PADS["table"]


def gripper_command_for_gap(env, side: str, gap: float | None) -> float:
    """The gripper command (0 fully open) that leaves ``gap`` [m] between the finger pads; 0 for None."""
    if gap is None:
        return 0.0
    theta, half, _ = pad_geometry(env)
    th = float(np.interp(0.5 * gap, half, theta))
    arm = env.arms[side]
    return float(np.clip(arm.rad_to_gripper(th if arm.open > 0 else -th), 0.0, 1.0))


def quat_error(q_from, q_to) -> np.ndarray:
    """World-frame rotation vector taking orientation q_from to q_to."""
    e = quat_mul(q_to, quat_conj(q_from))
    if e[0] < 0:
        e = -e
    v = e[1:]
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros(3)
    return v / n * 2.0 * math.atan2(n, e[0])


def slerp(q0, q1, s: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    d = min(d, 1.0)
    th = math.acos(d)
    if math.sin(th) < 1e-4:
        q = (1 - s) * q0 + s * q1
    else:
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


def joint_path(waypoints, s: float) -> np.ndarray:
    """Joint positions at s in [0, 1] along a path through ``waypoints``: one minimum-jerk move per leg, legs of
    equal duration (the arm comes to rest at every waypoint)."""
    legs = len(waypoints) - 1
    s = min(max(s, 0.0), 1.0)
    k = min(int(s * legs), legs - 1)
    a, b = np.asarray(waypoints[k], float), np.asarray(waypoints[k + 1], float)
    return a + (b - a) * min_jerk(s * legs - k)


class ArmIK:
    """Damped least-squares IK on one arm's grasp frame, integrated on the commanded joint positions.

    dq = J^+ (feed-forward target motion + gain * clipped measured pose error), so the drives' gravity sag does not
    remain as a steady pose error."""

    def __init__(self, env, side: str):
        self.env, self.arm = env, env.arms[side]
        m = env.model
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.q_cmd = env.data.qpos[self.arm.qadr].copy()
        self.limit_hit = np.zeros(7, dtype=bool)

    def step(self, tp, tq, tp_next, tq_next, gain: float = IK_GAIN, damping: float = 0.05):
        m, d, a = self.env.model, self.env.data, self.arm
        mujoco.mj_jacSite(m, d, self._jp, self._jr, a.site)
        J = np.vstack([self._jp[:, a.dadr], self._jr[:, a.dadr]])
        gp, gq = self.env.grasp_pose(a.side)
        pe = np.asarray(tp) - gp
        re = quat_error(gq, tq)
        fp = np.asarray(tp_next) - np.asarray(tp)
        fr = quat_error(tq, tq_next)
        pn, rn = np.linalg.norm(pe), np.linalg.norm(re)
        e = np.concatenate([fp + gain * pe * (min(pn, 0.10) / max(pn, 1e-9)),
                            fr + gain * re * (min(rn, 0.5) / max(rn, 1e-9))])
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
        q_new = self.q_cmd + dq
        self.limit_hit |= (q_new < a.lo + 1e-4) | (q_new > a.hi - 1e-4)
        self.q_cmd = np.clip(q_new, a.lo, a.hi)
        return pn, rn


def grasp_pose_at(env, side: str, q) -> tuple[np.ndarray, np.ndarray]:
    """Grasp-frame pose (position, quaternion) of one arm at joint positions ``q``, the rest of the robot as now
    (forward kinematics on a scratch copy; the simulation is not touched)."""
    m = env.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.data.qpos
    d.qpos[env.arms[side].qadr] = q
    mujoco.mj_kinematics(m, d)
    s = env.arms[side].site
    q_out = np.zeros(4)
    mujoco.mju_mat2Quat(q_out, d.site_xmat[s])
    return d.site_xpos[s].copy(), q_out


def action_from(env, q_cmd: dict, grip: dict) -> np.ndarray:
    """16-value action from per-arm joint targets and gripper commands."""
    return np.concatenate([q_cmd["left"], q_cmd["right"], [grip["left"], grip["right"]]]).astype(np.float32)
