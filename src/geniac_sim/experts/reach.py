"""Kinematic reach on the circular belt: the circle expert's pick cells for grasps that the measured maps
(``circle_maps.json``, measured with the default mug's body pinch) do not describe, and the place at the coaster for
every grasp.

For one grasp of a mug model and one arm, a pick cell is a mug position on the belt and a hand heading. It is feasible
when damped least-squares IK on a scratch copy of the scene brings the grasp frame, starting from the arm's waiting
posture, to the pre-grasp pose (the approach distance back along the approach), then to the grasp pose and then to the
pose after the lift, each within 1.5 mm and 1 deg, with wrist joints 6 and 7 at least 2 deg inside their limits (the
measured maps' wrist rule), and when at the grasp and pre-grasp poses, with the fingers at the grasp's opening, no part
of that arm penetrates anything but the mug (the table, the Cell, the pallet under the mug, the other arm). The grid is
the measured maps' (their positions, 4 cm apart along the circle; headings every 15 deg). The place (``PlaceReach``)
is judged at the episode's coaster, wherever it stands, and at the exact hand heading the place needs: feasible when
the same IK, from the raised posture, reaches the pose above the coaster and then the pose that sets the mug down
there. Kinematics only: the measured maps also ask for a scripted pick and place that succeeds and tracks its path
within 15 / 20 mm, which this does not check, so these cells are an upper bound of what the script can do (at the
belt's centre the place holds every measured place cell and one heading more at each end of each arm's range).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .. import mug_models
from ..belt import BELT_TOP, CENTER
from ..scene import COASTER_THICKNESS, TABLE_TOP_Z, mat_to_quat
from ..tasks import MIRROR
from .common import IK_GAIN, RAISED_RIGHT, grasp_target, min_jerk, pad_geometry, quat_error, slerp

CELL_XY, CELL_HEADING = 0.04, 15.0
WRIST_MARGIN = math.radians(2.0)
TOL_P, TOL_R = 0.0015, math.radians(1.0)


class ScratchIK:
    """IK of one arm's grasp frame on a private MjData of the scene (the simulation is not touched)."""

    def __init__(self, env, side: str):
        self.env, self.m = env, env.model
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = env.data.qpos
        self.arm = env.arms[side]
        self.lo, self.hi = self.arm.lo.copy(), self.arm.hi.copy()
        self.lo[5:] += WRIST_MARGIN
        self.hi[5:] -= WRIST_MARGIN
        self._jp, self._jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        m = self.m
        mug = {g for gs in env.objects.mug_geoms for g in gs}
        self.own = np.array(sorted(self.arm.geoms))
        self.is_own = np.zeros(m.ngeom, dtype=bool)
        self.is_own[self.own] = True
        self.ignore = np.zeros(m.ngeom, dtype=bool)
        self.ignore[sorted(mug)] = True
        for b in env.objects.mug_body:  # mugs far away: the grasp is checked against everything else
            a = m.jnt_qposadr[m.body_jntadr[b]]
            self.d.qpos[a:a + 3] = (3.0 + 0.3 * b, 3.0, 0.0)
        self.q2 = m.jnt_qposadr[m.joint(f"openarm_{side}_finger_joint2").id]

    def set_fingers(self, theta: float) -> None:
        """Finger opening angle [rad, 0 closed]."""
        th = theta if self.arm.open > 0 else -theta
        self.d.qpos[self.arm.finger_qadr] = self.d.qpos[self.q2] = th

    def solve(self, p, q, seed, iters: int = 80) -> tuple[np.ndarray, bool]:
        m, d, a = self.m, self.d, self.arm
        qa = np.clip(np.asarray(seed, dtype=float), self.lo, self.hi)
        for _ in range(iters):
            d.qpos[a.qadr] = qa
            mujoco.mj_kinematics(m, d)
            pe = np.asarray(p) - d.site_xpos[a.site]
            re = quat_error(mat_to_quat(d.site_xmat[a.site]), q)
            pn, rn = float(np.linalg.norm(pe)), float(np.linalg.norm(re))
            if pn < TOL_P and rn < TOL_R:
                return qa, True
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, self._jp, self._jr, a.site)
            J = np.vstack([self._jp[:, a.dadr], self._jr[:, a.dadr]])
            e = np.concatenate([pe * min(1.0, 0.05 / max(pn, 1e-9)), re * min(1.0, 0.3 / max(rn, 1e-9))])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.02**2 * np.eye(6), e)
            qa = np.clip(qa + dq, self.lo, self.hi)
        d.qpos[a.qadr] = qa
        mujoco.mj_kinematics(m, d)
        pe = np.asarray(p) - d.site_xpos[a.site]
        re = quat_error(mat_to_quat(d.site_xmat[a.site]), q)
        return qa, bool(np.linalg.norm(pe) < TOL_P and np.linalg.norm(re) < TOL_R)

    def penetrates(self) -> bool:
        """Whether, at the current joint positions, a part of this arm penetrates anything but a mug."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        if d.ncon == 0:
            return False
        g = d.contact.geom
        dist = d.contact.dist
        own0, own1 = self.is_own[g[:, 0]], self.is_own[g[:, 1]]
        other = np.where(own0, g[:, 1], g[:, 0])
        hit = (own0 ^ own1) & ~self.ignore[other] & (dist < -0.001)
        return bool(hit.any())

    def follow(self, q0, path) -> tuple[np.ndarray, float, float, bool]:
        """Track ``path`` (one (position, quaternion) target per 30 Hz step) from the joint positions ``q0`` the way
        the experts' ``ArmIK`` does (the target's motion fed forward plus ``IK_GAIN`` of the clipped pose error,
        damping 0.05, the joints clipped to their limits), kinematics only. Returns the final joint positions, the
        position [m] and rotation [rad] errors to the last target, and whether the arm penetrated anything but a
        mug on the way (the Cell's frame, the table, the other arm)."""
        m, d, a = self.m, self.d, self.arm
        q = np.asarray(q0, dtype=float).copy()
        hit = False
        for k, (p, qq) in enumerate(path):
            if not hit:
                d.qpos[a.qadr] = q
                hit = self.penetrates()
            p_nx, q_nx = path[min(k + 1, len(path) - 1)]
            d.qpos[a.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, self._jp, self._jr, a.site)
            J = np.vstack([self._jp[:, a.dadr], self._jr[:, a.dadr]])
            pe = np.asarray(p) - d.site_xpos[a.site]
            re = quat_error(mat_to_quat(d.site_xmat[a.site]), qq)
            pn, rn = float(np.linalg.norm(pe)), float(np.linalg.norm(re))
            e = np.concatenate([np.asarray(p_nx) - np.asarray(p) + IK_GAIN * pe * (min(pn, 0.10) / max(pn, 1e-9)),
                                quat_error(qq, q_nx) + IK_GAIN * re * (min(rn, 0.5) / max(rn, 1e-9))])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(6), e)
            q = np.clip(q + dq, a.lo, a.hi)
        d.qpos[a.qadr] = q
        mujoco.mj_kinematics(m, d)
        p, qq = path[-1]
        return (q, float(np.linalg.norm(np.asarray(p) - d.site_xpos[a.site])),
                float(np.linalg.norm(quat_error(mat_to_quat(d.site_xmat[a.site]), qq))), hit or self.penetrates())

    def chain(self, poses, seed, theta: float, check_first: int = 2) -> tuple[bool, np.ndarray]:
        """Reach ``poses`` one after another from ``seed``; the first ``check_first`` are also checked for
        penetration with the fingers at ``theta``."""
        q = np.asarray(seed, dtype=float)
        self.set_fingers(theta)
        for i, (p, qq) in enumerate(poses):
            q, ok = self.solve(p, qq, q)
            if not ok or (i < check_first and self.penetrates()):
                return False, q
        return True, q


def map_positions() -> tuple[np.ndarray, np.ndarray]:
    """The mug positions of the measured maps' pick cells (4 cm apart along the circle), in order along the belt."""
    from .circle import Maps

    xy = np.unique(Maps().pick["right"][:, :2], axis=0)
    s = np.remainder(np.arctan2(xy[:, 1] - CENTER[1], xy[:, 0] - CENTER[0]) - math.pi, 2 * math.pi)
    xy = xy[np.argsort(s)]
    return xy[:, 0], xy[:, 1]


def _set_pallet(env, ik: ScratchIK, x: float, y: float, h: float) -> None:
    belt = env.task.belt
    if belt is None:
        return
    ik.d.qpos[belt.qadr[0]] = (x, y, h)


def grasp_cells(env, grasp: mug_models.Grasp, arms=("right", "left"), lift: float = 0.12,
                pre_back: float = 0.10) -> dict:
    """Pick cells of ``grasp`` (see the module docstring), as the measured maps' json holds them."""
    from .circle import WAIT_RIGHT

    xs, ys = map_positions()
    headings = np.arange(-165.0, 180.0 + 1e-9, CELL_HEADING)
    theta_open = 0.7854
    if grasp.open_gap is not None:
        th, half, _ = pad_geometry(env)
        theta_open = float(np.interp(0.5 * grasp.open_gap, half, th))
    out = {"note": __doc__.strip().splitlines()[0], "cell_xy": CELL_XY, "cell_heading": CELL_HEADING, "pick": {}}
    for arm in arms:
        wait = WAIT_RIGHT * (1.0 if arm == "right" else MIRROR)
        ik = ScratchIK(env, arm)
        rows = []
        for x, y in zip(xs, ys):
            _set_pallet(env, ik, float(x), float(y), 0.0)
            for h in headings:
                mp = np.array([x, y, BELT_TOP])
                gp, gq, ax = grasp_target(mp, float(h) + grasp.alpha_deg, grasp)
                up = gp + np.array([0.0, 0.0, lift])
                ok, _ = ik.chain([(gp - pre_back * ax, gq), (gp, gq), (up, gq)], wait, theta_open)
                rows.append([float(x), float(y), float(h), int(ok)])
        out["pick"][arm] = rows
    return out


class PlaceReach:
    """Whether an arm can set a mug held with a grasp down on a coaster at (x, y) with the hand at a heading (see the
    module docstring). One scratch IK per arm, made on first use from the environment's current scene."""

    def __init__(self, env, lift: float = 0.12):
        self.env, self.lift = env, lift
        self._ik: dict[str, ScratchIK] = {}

    def ok(self, arm: str, grasp: mug_models.Grasp, x: float, y: float, heading_deg: float) -> bool:
        from .circle import RELEASE_GAP

        ik = self._ik.get(arm)
        if ik is None:
            ik = self._ik[arm] = ScratchIK(self.env, arm)
        raised = RAISED_RIGHT * (1.0 if arm == "right" else MIRROR)
        cp = np.array([x, y, TABLE_TOP_Z + COASTER_THICKNESS + RELEASE_GAP])
        gp, gq, _ = grasp_target(cp, float(heading_deg) + grasp.alpha_deg, grasp)
        ok, _ = ik.chain([(gp + np.array([0.0, 0.0, self.lift]), gq), (gp, gq)], raised, 0.0, check_first=0)
        return ok

    def carry_ok(self, arm: str, grasp: mug_models.Grasp, pick, x: float, y: float, heading_deg: float,
                 n_carry: int, n_lower: int, n_hold: int, tol_p: float = 0.01,
                 tol_r: float = math.radians(5.0)) -> bool:
        """Whether the circle expert's carry ends at the place: the arm's joints at the lifted pose are found by IK
        from the waiting posture through ``pick`` (the pre-grasp, grasp and lifted grasp-frame poses, each
        (position, quaternion)); from there the hand follows, as ``ArmIK`` tracks it, the expert's straight carry
        to the pose above the coaster at the lifted height (``n_carry`` steps), the move down to the place
        (``n_lower`` steps) and the hold there (``n_hold`` steps), ends within ``tol_p`` and ``tol_r`` of the place
        and penetrates nothing but a mug on the way. Near the robot the arm can reach the place from the raised
        posture, but on its way from the lifted pose its wrist may run into the Cell's frame; this catches that."""
        from .circle import RELEASE_GAP, WAIT_RIGHT

        ik = self._ik.get(arm)
        if ik is None:
            ik = self._ik[arm] = ScratchIK(self.env, arm)
        other = "left" if arm == "right" else "right"
        ik.d.qpos[self.env.arms[other].qadr] = RAISED_RIGHT * (1.0 if other == "right" else MIRROR)  # as it is then
        q = WAIT_RIGHT * (1.0 if arm == "right" else MIRROR)
        for p, qq in pick:
            q, _ = ik.solve(p, qq, q)
        top_p, top_q = pick[-1]
        cp = np.array([x, y, TABLE_TOP_Z + COASTER_THICKNESS + RELEASE_GAP])
        place_p, place_q, _ = grasp_target(cp, float(heading_deg) + grasp.alpha_deg, grasp)
        above_p = place_p.copy()
        above_p[2] = top_p[2]
        path = []
        for k in range(1, n_carry + 1):
            sm = min_jerk(k / n_carry)
            path.append((top_p + (above_p - top_p) * sm, slerp(top_q, place_q, sm)))
        for k in range(1, n_lower + 1):
            path.append((above_p + (place_p - above_p) * min_jerk(k / n_lower), place_q))
        path += [(place_p, place_q)] * n_hold
        ik.set_fingers(0.0)
        _, ep, er, hit = ik.follow(q, path)
        return ep <= tol_p and er <= tol_r and not hit


__all__ = ["ScratchIK", "PlaceReach", "grasp_cells", "CELL_XY", "CELL_HEADING"]
