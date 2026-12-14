"""Helpers shared by the scripted experts: grasp-frame IK and interpolation."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..scene import quat_conj, quat_mul

IK_GAIN_PER_QUARTER_STEP = 0.06  # share of the pose error corrected per quarter of a 30 Hz step
IK_GAIN = 1.0 - (1.0 - IK_GAIN_PER_QUARTER_STEP) ** 4.0  # share corrected per 30 Hz step (0.219)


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


def action_from(env, q_cmd: dict, grip: dict) -> np.ndarray:
    """16-value action from per-arm joint targets and gripper commands."""
    return np.concatenate([q_cmd["left"], q_cmd["right"], [grip["left"], grip["right"]]]).astype(np.float32)
