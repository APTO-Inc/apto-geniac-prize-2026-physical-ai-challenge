"""Scripted expert for the table scene (reads the simulator state; for making demos, not a valid submission).

One arm picks the mug with one of the grasps of the mug's model (``mug_models``: for the default mug a body pinch
across two opposite flats of the hexagon), carries it while turning, sets it down on the
coaster with the handle at the mark, opens and backs off. The
arm is the one on the side of the table where the midpoint of the mug and the coaster lies (``arm="mid"``; y < 0:
right arm). Sequence and timings: settle 0.5 s, reach 2.5 s, approach 1.5 s, wait 0.3 s, close 0.8 s, lift 10 cm
1.0 s, hold 1.2 s, carry 3.0 s, lower 1.5 s, wait 0.3 s, open 0.7 s, back off 10 cm 1.2 s, wait 2.0 s (16.5 s in
total). The approach and the back-off run along the grasp's approach direction (for a grasp from above: straight
down and up). The fingers open as wide as the grasp asks (``Grasp.open_gap``; fully by default) before the approach
and after the release, and fully again during the final wait. Joint targets come from damped least-squares IK on the
grasp frame at 30 Hz.

The grasp, and with it the grasp direction alpha (hand heading relative to the handle), is chosen from the mug
model's grasps (for the default mug six: the three pairs of flats, from either side) so that the larger of the two
hand headings (at the grasp and at the place) is smallest; of equal ones the first listed. The arm turns the mug by
at most what its wrist allows, so layouts that need a large turn fail, as do most layouts with the mug and the
coaster on opposite sides (one arm cannot carry across); failed demos are dropped by the generator.
"""

from __future__ import annotations

import numpy as np

from ..scene import COASTER_THICKNESS, quat_apply, quat_conj, quat_mul, quat_z, wrap_deg, yaw_deg
from ..tasks import MIRROR, START_RIGHT
from .common import (
    RAISED_RIGHT,
    ArmIK,
    action_from,
    grasp_pose_at,
    grasp_target,
    gripper_command_for_gap,
    joint_path,
    min_jerk,
    model_grasps,
    slerp,
)

PRE_BACK, RETREAT_BACK, LIFT_HEIGHT, RELEASE_GAP = 0.10, 0.10, 0.10, 0.004
T = dict(settle=0.5, pre=2.5, approach=1.5, wait=0.3, close=0.8, lift=1.0, hold=1.2, carry=3.0, lower=1.5, wait2=0.3,
         open=0.7, retreat=1.2, end=2.0)
DT = 1.0 / 30.0
FINGER_RAMP_S = 0.3
IDLE_RAISE_S = 1.5  # idle_arm="raise": the other arm moves to the raised posture during the first 1.5 s
T_LEAVE, T_SETTLE_RAISED = 1.2, 0.8  # finish="raise": hand up and over to the raised posture, then joints settle
LEAVE_UP = 0.15  # finish="raise": the hand first rises this much above where it backed off to [m]


def best_alpha(mug_yaw: float, coaster_yaw: float, alphas) -> float:
    """Of ``alphas``, the one whose larger gripper heading (at the grasp and at the place) is smallest; then the one
    with the smaller heading at the grasp; then the first."""
    return min(alphas, key=lambda al: (max(abs(wrap_deg(mug_yaw - al)), abs(wrap_deg(coaster_yaw - al))),
                                       abs(wrap_deg(mug_yaw - al))))


def best_grasp(mug_yaw: float, coaster_yaw: float, grasps):
    """Of ``grasps`` ((index, grasp) pairs), the one ``best_alpha`` picks by its alpha; of grasps with that alpha the
    first listed."""
    al = best_alpha(mug_yaw, coaster_yaw, [g.alpha_deg for _, g in grasps])
    return next((k, g) for k, g in grasps if g.alpha_deg == al)


class TableExpert:
    """Call ``reset()`` after ``env.reset()``, then ``act()`` once per step. ``done`` is True after the final wait.

    ``alphas``, ``grasps``, ``families``: use only the mug model's grasps with these alphas, indices (in the model's
    ``grasps``) and families (default: all of them).
    ``mug`` and ``coaster``: the mug to pick and the coaster to put it on (default: the layout's target).
    ``live``: choose the arm and the grasp direction from the current poses instead of the layout (for a mug that
    may have been moved). ``idle_arm``: "stay" keeps the other arm where it is; "raise" moves it to the raised posture
    (``RAISED_RIGHT``) during the first 1.5 s, out of the way of the working arm. ``finish``: "stay" ends beside the
    placed mug with a 2 s wait; "raise" moves the hand up and over to the raised posture's hand pose and settles in
    that posture. ``q_start``: the joint commands of both arms at ``reset()`` (default: the measured joint positions).
    ``to_start_s``: when above 0, the working arm first moves to the start pose in joint space in this time (from the
    raised posture: a move that passes over no mug), and the script runs from there. ``settle_s``: the wait before the
    script moves (default 0.5 s). ``lift_height``: how high the mug is carried [m].
    """

    def __init__(self, env, alphas=None, close: float = 1.0, arm: str = "mid", mug: int = 0,
                 coaster: int | None = None, live: bool = False, idle_arm: str = "stay", finish: str = "stay",
                 q_start: dict | None = None, to_start_s: float = 0.0, settle_s: float = T["settle"],
                 lift_height: float = LIFT_HEIGHT, grasps=None, families=None):
        if idle_arm not in ("stay", "raise") or finish not in ("stay", "raise"):
            raise ValueError("idle_arm and finish must be 'stay' or 'raise'")
        self.env = env.unwrapped
        self.alphas = None if alphas is None else tuple(alphas)
        self.grasp_filter = None if grasps is None else tuple(grasps)
        self.families = None if families is None else tuple(families)
        self.close = float(close)  # gripper command when closed (1 = squeeze 0.4 rad past closed)
        self.arm_choice = arm
        self.mug = mug
        self.coaster = coaster
        self.live = bool(live)
        self.idle_arm = idle_arm
        self.finish = finish
        self.q_start = q_start
        self.to_start_s = float(to_start_s)
        self.settle_s = float(settle_s)
        self.lift_height = float(lift_height)
        self.done = False

    @property
    def current_mug(self) -> int:
        return self.mug

    def reset(self) -> None:
        env = self.env
        lay = env.layout
        self.coaster_index = lay.targets[self.mug] if self.coaster is None else self.coaster
        if self.live:
            mp, mq = env.mug_pose(self.mug)
            cp, cq = env.coaster_pose(self.coaster_index)
            (mug_y, mug_yaw), (coaster_y, coaster_yaw) = (mp[1], yaw_deg(mq)), (cp[1], yaw_deg(cq))
        else:
            mug, coaster = lay.mugs[self.mug], lay.coasters[self.coaster_index]
            (mug_y, mug_yaw), (coaster_y, coaster_yaw) = (mug.y, mug.yaw_deg), (coaster.y, coaster.yaw_deg)
        if self.arm_choice == "auto":
            self.side = "right" if mug_y < 0 else "left"
        elif self.arm_choice == "mid":
            self.side = "right" if mug_y + coaster_y < 0 else "left"
        else:
            self.side = self.arm_choice
        self.other = "left" if self.side == "right" else "right"
        grasps = model_grasps(env, self.mug, self.alphas, self.grasp_filter, self.families)
        self.grasp_index, self.grasp = best_grasp(mug_yaw, coaster_yaw, grasps)
        self.alpha = self.grasp.alpha_deg
        self.u_open = gripper_command_for_gap(env, self.side, self.grasp.open_gap)
        self.coaster_yaw = coaster_yaw
        self.ik = ArmIK(env, self.side)
        if self.q_start is None:
            self.q_cmd = {s: env.data.qpos[env.arms[s].qadr].copy() for s in ("left", "right")}
        else:
            self.q_cmd = {s: np.array(self.q_start[s], dtype=float) for s in ("left", "right")}
            self.ik.q_cmd = self.q_cmd[self.side].copy()
        self.raised = {"right": RAISED_RIGHT.copy(), "left": RAISED_RIGHT * MIRROR}
        self.idle_from = self.q_cmd[self.other].copy()
        self.k = 0
        self.phase = "pick"  # "carry" from the start of the carry on
        self.grip = {"left": 0.0, "right": 0.0}
        self.done = False
        self.info = {"arm": self.side, "alpha_deg": self.alpha, "mug": self.mug, "coaster": self.coaster_index,
                     "model": env.mug_models[self.mug], "grasp": self.grasp_index, "family": self.grasp.family,
                     "pitch_deg": self.grasp.pitch_deg}
        self._gen = self._script()

    def act(self, obs=None) -> np.ndarray:
        if not self.done:
            try:
                next(self._gen)
            except StopIteration:
                self.done = True
        self.q_cmd[self.side] = self.ik.q_cmd
        if self.idle_arm == "raise":
            s = self.k / round(IDLE_RAISE_S / DT)
            self.q_cmd[self.other] = joint_path([self.idle_from, self.raised[self.other]], s)
        self.k += 1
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
        if self.to_start_s > 0:
            q_from = self.ik.q_cmd.copy()
            q_to = START_RIGHT if side == "right" else START_RIGHT * MIRROR
            n = round(self.to_start_s / DT)
            for k in range(n):
                self.ik.q_cmd = q_from + (q_to - q_from) * min_jerk((k + 1) / n)
                yield
        for _ in range(round(self.settle_s / DT)):
            yield
        gp0, gq0 = env.grasp_pose(side)
        mp, mq = env.mug_pose(self.mug)
        g_p, g_q, x_axis = grasp_target(mp, yaw_deg(mq), self.grasp)  # x_axis: the approach direction
        pre_p = g_p - PRE_BACK * x_axis
        up_p = gp0.copy()
        up_p[2] += 0.09
        over_p = pre_p.copy()
        over_p[2] = max(up_p[2], pre_p[2])
        opening = (0.0, self.u_open) if self.u_open else (None, None)  # fingers to the grasp's opening on the way
        yield from self._segment(gp0, gq0, up_p, gq0, 0.6, *opening)
        yield from self._segment(up_p, gq0, over_p, g_q, T["pre"] - 1.4)
        yield from self._segment(over_p, g_q, pre_p, g_q, 0.8)
        yield from self._segment(pre_p, g_q, g_p, g_q, T["approach"])
        yield from self._segment(g_p, g_q, g_p, g_q, T["wait"])
        yield from self._segment(g_p, g_q, g_p, g_q, T["close"], self.u_open, self.close)
        top_p = g_p.copy()
        top_p[2] += self.lift_height
        yield from self._segment(g_p, g_q, top_p, g_q, T["lift"])
        yield from self._segment(top_p, g_q, top_p, g_q, T["hold"])

        # place target from the mug's pose in the hand, measured after the lift
        gp, gq = env.grasp_pose(side)
        mp, mq = env.mug_pose(self.mug)
        rel_p, rel_q = quat_apply(quat_conj(gq), mp - gp), quat_mul(quat_conj(gq), mq)
        cp, _ = env.coaster_pose(self.coaster_index)
        goal_p = cp.copy()
        goal_p[2] = cp[2] + COASTER_THICKNESS + RELEASE_GAP
        place_q = quat_mul(quat_z(self.coaster_yaw), quat_conj(rel_q))
        place_p = goal_p - quat_apply(place_q, rel_p)
        above_p = place_p.copy()
        above_p[2] = top_p[2]
        self.phase = "carry"
        yield from self._segment(top_p, g_q, above_p, place_q, T["carry"])
        yield from self._segment(above_p, place_q, place_p, place_q, T["lower"])
        yield from self._segment(place_p, place_q, place_p, place_q, T["wait2"])
        yield from self._segment(place_p, place_q, place_p, place_q, T["open"], self.close, self.u_open)
        back_p = place_p - RETREAT_BACK * quat_apply(place_q, (1, 0, 0))
        yield from self._segment(place_p, place_q, back_p, place_q, T["retreat"])
        closing = (self.u_open, 0.0) if self.u_open else (None, None)  # fully open once clear of the mug
        if self.finish == "stay":
            yield from self._segment(back_p, place_q, back_p, place_q, T["end"], *closing)
            return
        # up until the fingers are above the placed mug, then over to the raised posture's hand pose; the joints settle
        rest_p, rest_q = grasp_pose_at(env, side, self.raised[side])
        leave_p, _ = env.grasp_pose(side)
        up_p = leave_p + np.array([0.0, 0.0, LEAVE_UP])
        yield from self._segment(leave_p, place_q, up_p, place_q, 0.5 * T_LEAVE, *closing)
        yield from self._segment(up_p, place_q, rest_p, rest_q, 0.5 * T_LEAVE)
        q_from = self.ik.q_cmd.copy()
        n = round(T_SETTLE_RAISED / DT)
        for k in range(n):
            self.ik.q_cmd = q_from + (self.raised[side] - q_from) * min_jerk((k + 1) / n)
            yield

