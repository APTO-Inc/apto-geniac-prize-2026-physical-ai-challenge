"""Scripted expert for the table scene (reads the simulator state; for making demos, not a valid submission).

One arm picks the mug with a body pinch across two opposite flats of the hexagon, carries it while turning, sets
it down on the coaster with the handle at the mark, opens and backs off. The arm is the one on the side of the table
where the midpoint of the mug and the coaster lies (``arm="mid"``; y < 0: right arm). Sequence and timings: settle
0.5 s, reach 2.5 s, approach 1.5 s, wait 0.3 s, close 0.8 s, lift 10 cm 1.0 s, hold 1.2 s, carry 3.0 s, lower
1.5 s, wait 0.3 s, open 0.7 s, back off 10 cm 1.2 s, wait 2.0 s (16.5 s in total). Joint targets come from damped
least-squares IK on the grasp frame at 30 Hz.

The grasp direction alpha (gripper heading relative to the handle) is chosen from ``alphas`` (default six: the three
pairs of flats, from either side) so that the larger of the two gripper headings (at the grasp and at the place) is
smallest. The arm turns the mug by at most what its wrist allows, so layouts that need a large turn fail, as do most
layouts with the mug and the coaster on opposite sides (one arm cannot carry across); failed demos are dropped by
the generator.
"""

from __future__ import annotations

import numpy as np

from ..scene import COASTER_THICKNESS, quat_apply, quat_conj, quat_mul, quat_z, wrap_deg, yaw_deg
from .common import ArmIK, action_from, min_jerk, slerp

GRASP_ALPHAS = (-60.0, 0.0, 60.0)  # body pinch across flats, handle clear of the fingers
ALPHAS_6 = (-120.0, -60.0, 0.0, 60.0, 120.0, 180.0)  # at +-120 and 180 the handle passes between the fingers
GRASP_FWD, GRASP_Z = 0.022, 0.055  # grasp frame behind the mug axis and above its base [m]
PRE_BACK, RETREAT_BACK, LIFT_HEIGHT, RELEASE_GAP = 0.10, 0.10, 0.10, 0.004
T = dict(settle=0.5, pre=2.5, approach=1.5, wait=0.3, close=0.8, lift=1.0, hold=1.2, carry=3.0, lower=1.5, wait2=0.3,
         open=0.7, retreat=1.2, end=2.0)
DT = 1.0 / 30.0
FINGER_RAMP_S = 0.3


def best_alpha(mug_yaw: float, coaster_yaw: float, alphas=GRASP_ALPHAS) -> float:
    return min(alphas, key=lambda al: (max(abs(wrap_deg(mug_yaw - al)), abs(wrap_deg(coaster_yaw - al))),
                                       abs(wrap_deg(mug_yaw - al))))


class TableExpert:
    """Call ``reset()`` after ``env.reset()``, then ``act()`` once per step. ``done`` is True after the final wait."""

    def __init__(self, env, alphas=ALPHAS_6, close: float = 1.0, arm: str = "mid", mug: int = 0):
        self.env = env.unwrapped
        self.alphas = tuple(alphas)
        self.close = float(close)  # gripper command when closed (1 = squeeze 0.4 rad past closed)
        self.arm_choice = arm
        self.mug = mug
        self.done = False

    def reset(self) -> None:
        env = self.env
        lay = env.layout
        mug, coaster = lay.mugs[self.mug], lay.coasters[lay.targets[self.mug]]
        if self.arm_choice == "auto":
            self.side = "right" if mug.y < 0 else "left"
        elif self.arm_choice == "mid":
            self.side = "right" if mug.y + coaster.y < 0 else "left"
        else:
            self.side = self.arm_choice
        self.alpha = best_alpha(mug.yaw_deg, coaster.yaw_deg, self.alphas)
        self.coaster_yaw = coaster.yaw_deg
        self.ik = ArmIK(env, self.side)
        self.q_cmd = {s: env.data.qpos[env.arms[s].qadr].copy() for s in ("left", "right")}
        self.grip = {"left": 0.0, "right": 0.0}
        self.done = False
        self.info = {"arm": self.side, "alpha_deg": self.alpha}
        self._gen = self._script()

    def act(self, obs=None) -> np.ndarray:
        if not self.done:
            try:
                next(self._gen)
            except StopIteration:
                self.done = True
        self.q_cmd[self.side] = self.ik.q_cmd
        return action_from(self.env, self.q_cmd, self.grip)

    # ------------------------------------------------------------------------------------------------ script
    def _segment(self, p_a, q_a, p_b, q_b, duration, grip_a=None, grip_b=None):
        n = round(duration / DT)
        for k in range(n):
            s0, s1 = min_jerk(k / n), min_jerk((k + 1) / n)
            self.ik.step(p_a + (p_b - p_a) * s0, slerp(q_a, q_b, s0), p_a + (p_b - p_a) * s1, slerp(q_a, q_b, s1))
            if grip_a is not None:
                self.grip[self.side] = grip_a + (grip_b - grip_a) * min(1.0, (k + 1) * DT / FINGER_RAMP_S)
            yield

    def _script(self):
        env, side = self.env, self.side
        for _ in range(round(T["settle"] / DT)):
            yield
        gp0, gq0 = env.grasp_pose(side)
        mp, mq = env.mug_pose(self.mug)
        g_q = quat_z(wrap_deg(yaw_deg(mq) - self.alpha))
        x_axis = quat_apply(g_q, (1, 0, 0))
        g_p = mp - GRASP_FWD * x_axis
        g_p[2] = mp[2] + GRASP_Z
        pre_p = g_p - PRE_BACK * x_axis
        up_p = gp0.copy()
        up_p[2] += 0.09
        over_p = pre_p.copy()
        over_p[2] = max(up_p[2], pre_p[2])
        yield from self._segment(gp0, gq0, up_p, gq0, 0.6)
        yield from self._segment(up_p, gq0, over_p, g_q, T["pre"] - 1.4)
        yield from self._segment(over_p, g_q, pre_p, g_q, 0.8)
        yield from self._segment(pre_p, g_q, g_p, g_q, T["approach"])
        yield from self._segment(g_p, g_q, g_p, g_q, T["wait"])
        yield from self._segment(g_p, g_q, g_p, g_q, T["close"], 0.0, self.close)
        top_p = g_p.copy()
        top_p[2] += LIFT_HEIGHT
        yield from self._segment(g_p, g_q, top_p, g_q, T["lift"])
        yield from self._segment(top_p, g_q, top_p, g_q, T["hold"])

        # place target from the mug's pose in the hand, measured after the lift
        gp, gq = env.grasp_pose(side)
        mp, mq = env.mug_pose(self.mug)
        rel_p, rel_q = quat_apply(quat_conj(gq), mp - gp), quat_mul(quat_conj(gq), mq)
        cp, _ = env.coaster_pose(env.layout.targets[self.mug])
        goal_p = cp.copy()
        goal_p[2] = cp[2] + COASTER_THICKNESS + RELEASE_GAP
        place_q = quat_mul(quat_z(self.coaster_yaw), quat_conj(rel_q))
        place_p = goal_p - quat_apply(place_q, rel_p)
        above_p = place_p.copy()
        above_p[2] = top_p[2]
        yield from self._segment(top_p, g_q, above_p, place_q, T["carry"])
        yield from self._segment(above_p, place_q, place_p, place_q, T["lower"])
        yield from self._segment(place_p, place_q, place_p, place_q, T["wait2"])
        yield from self._segment(place_p, place_q, place_p, place_q, T["open"], self.close, 0.0)
        back_p = place_p - RETREAT_BACK * quat_apply(place_q, (1, 0, 0))
        yield from self._segment(place_p, place_q, back_p, place_q, T["retreat"])
        yield from self._segment(back_p, place_q, back_p, place_q, T["end"])

