"""Scripted expert for the circular belt (reads the simulator state; for making demos, not a valid submission).

Both arms wait in a raised posture. At 0.5 s the planner picks the earliest grasp window: an arm, a grasp direction
alpha (gripper heading relative to the handle) and the time the approach starts, such that every mug position from
the start of the approach until halfway through the slow-down after lift-off is a measured feasible pick cell of
that arm at the gripper heading of that moment, and the place heading at the coaster (mark - alpha) is a feasible
place cell (maps in ``circle_maps.json``, measured at belt speed 0). The arm then moves over the
belt, approaches the moving mug turning with it, closes, lifts off while matching the belt speed, carries the mug to
the coaster, sets it down with the handle at the mark, opens, backs off and returns home.

Layouts with no feasible grasp window are skipped by the demo generator (``plan`` is None).
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..belt import BELT_TOP, PALLET_SIZE, CircleTrack, Motion
from ..scene import COASTER_THICKNESS, quat_apply, quat_conj, quat_mul, quat_z, wrap_deg
from ..tasks import MIRROR, START_RIGHT
from .common import ArmIK, action_from, slerp

MAPS = Path(__file__).resolve().parent / "circle_maps.json"
ALPHAS_6 = (-120.0, -60.0, 0.0, 60.0, 120.0, 180.0)  # at +-120 and 180 the handle passes between the open fingers
WAIT_RIGHT = np.array([1.1, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0])  # elbow-up waiting posture
STAGE_Z_MAX = 1.217  # highest gripper height [m] for the move over the belt
GRASP_FWD, GRASP_Z, PRE_BACK, LIFTOFF_DZ, LIFT_HEIGHT = 0.022, 0.055, 0.10, 0.03, 0.12
RETREAT_BACK, RETREAT_UP, RETREAT_MIN_Z, RELEASE_GAP = 0.10, 0.10, 1.30, 0.004
DT = 1.0 / 30.0
FINGER_RAMP_S = 0.3
T_SETTLE = 0.5
DUR = dict(raise_=1.5, over=1.1, down=0.6, approach=1.0, wait=0.2, close=0.6, liftoff=0.4, decel=0.8, hold=1.0,
           carry=3.0, lower=1.5, wait2=0.3, open=0.7, retreat=1.2, home=1.5, end=1.0)
PHASES = ["settle", "raise", "idle", "over", "down", "approach", "wait", "close", "liftoff", "decel", "hold", "carry",
          "lower", "wait2", "open", "retreat", "home", "end"]
P = {n: i for i, n in enumerate(PHASES)}


# ---------------------------------------------------------------------------------------------------- planner
@dataclass
class PlanCfg:
    t_over: float = 1.1
    t_down: float = 0.6
    t_app: float = 1.0
    t_wait: float = 0.2
    t_close: float = 0.6
    t_liftoff: float = 0.4
    t_decel: float = 0.8
    heading_place_max: float = 180.0
    rotation_max: float = 90.0  # largest turn of the gripper (holding the mug) between lift-off and place [deg]


class Maps:
    """Measured pick cells (mug x, y, gripper heading) and place cells (coaster x, y, gripper heading) per arm."""

    def __init__(self, path: Path = MAPS):
        d = json.loads(Path(path).read_text())
        self.pick = {a: np.array(v, dtype=np.float64) for a, v in d["pick"].items()}
        self.place = {a: np.array(v, dtype=np.float64) for a, v in d["place"].items()}
        self.dxy, self.dh = d["cell_xy"], d["cell_heading"]
        self.pdxy, self.pdh = d["place_cell_xy"], d["place_cell_heading"]

    def place_ok(self, arm: str, cx: float, cy: float, hp: float) -> bool:
        t = self.place[arm]
        sub = t[np.abs(_wrap(t[:, 2] - hp)) <= 0.5 * self.pdh + 1e-6]
        if len(sub) == 0:
            return False
        d = np.hypot(sub[:, 0] - cx, sub[:, 1] - cy)
        j = int(np.argmin(d))
        return bool(d[j] <= 0.75 * self.pdxy * math.sqrt(2) and sub[j, 3] > 0.5)


def _wrap(a):
    return np.remainder(np.asarray(a) + 180.0, 360.0) - 180.0


class ArcMap:
    """Pick feasibility resampled along the track: feasible[arm][k, h] for track sample k (every 1 cm) and gripper
    heading h (whole degrees). A sample is feasible at a heading if the nearest map cell (within 0.75 of a cell
    diagonal, nearest heading within half a heading step) is feasible and at least one neighbour cell at that heading
    is too."""

    def __init__(self, maps: Maps, track: CircleTrack, ds: float = 0.01, need: int = 1):
        self.n = int(round(track.L / ds))
        s = np.arange(self.n) * (track.L / self.n)
        x, y, h = track.eval(s)
        self.head = np.degrees(h)
        self.feasible = {}
        for arm, c in maps.pick.items():
            pos, p_inv = np.unique(np.round(c[:, :2], 4) + 0.0, axis=0, return_inverse=True)
            hs, h_inv = np.unique(np.round(c[:, 2], 3), return_inverse=True)
            okc = np.zeros((len(pos), len(hs)), dtype=bool)
            okc[p_inv.reshape(-1), h_inv.reshape(-1)] = c[:, 3] > 0.5
            d_pp = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
            nb = (d_pp > 1e-6) & (d_pp <= 1.5 * maps.dxy)
            nb_ok = (nb[:, :, None] & okc[None, :, :]).sum(1)
            need_ok = okc & (nb_ok >= np.minimum(need, nb.sum(1))[:, None])
            d = np.hypot(pos[None, :, 0] - x[:, None], pos[None, :, 1] - y[:, None])
            pk = d.argmin(1)
            near = d[np.arange(self.n), pk] <= 0.75 * maps.dxy * math.sqrt(2)
            deg = np.arange(360)
            dh = np.abs((hs[None, :] - deg[:, None] + 180.0) % 360.0 - 180.0)
            hk = dh.argmin(1)
            hnear = dh[deg, hk] <= 0.5 * maps.dh + 1e-6
            self.feasible[arm] = need_ok[pk][:, hk] & near[:, None] & hnear[None, :]


def plan_options(amap: ArcMap, motion: Motion, maps: Maps, cfg: PlanCfg, s_now: float, t_now: float, phi_deg: float,
                 coaster_xy, coaster_yaw_deg: float, arms, alphas) -> list[dict]:
    """Feasible (arm, alpha) grasp windows, earliest first (each with the approach start time ``t_app``)."""
    n = amap.n
    s_grid = np.arange(n) * (motion.L / n)
    tau_s = s_grid / motion.v  # time to reach each grid point from s = 0
    T = motion.T
    step_s = T / n  # time to move one grid cell

    def offset(t):
        """Grid index (counting laps) that each grid point reaches after t seconds."""
        return (np.arange(n) + np.floor(t / step_s + 1e-9)).astype(int)

    t_close = cfg.t_app + cfg.t_wait
    t_lift = t_close + cfg.t_close + cfg.t_liftoff
    j_end, j_lift, j_close = offset(t_lift + 0.5 * cfg.t_decel), offset(t_lift), offset(t_close)
    t_ready = t_now + cfg.t_over + cfg.t_down
    tau_now = float(motion.tau_at(s_now))
    out = []
    for arm in arms:
        F = amap.feasible[arm]
        for alpha in alphas:
            h_p = float(wrap_deg(coaster_yaw_deg - alpha))
            if abs(h_p) > cfg.heading_place_max + 1e-6 or not maps.place_ok(arm, coaster_xy[0], coaster_xy[1], h_p):
                continue
            hg = np.remainder(np.round(amap.head + phi_deg - alpha), 360).astype(int)
            ok = F[np.arange(n), hg]
            if not ok.any():
                continue
            bad = np.concatenate([[0], np.cumsum(~np.concatenate([ok, ok, ok]))])
            full = (bad[j_end + 1] - bad[np.arange(n)]) == 0
            h_end = amap.head[np.remainder(j_lift, n)] + phi_deg - alpha
            rot = (h_p - h_end + 180.0) % 360.0 - 180.0
            good = full & (np.abs(rot) <= cfg.rotation_max + 1e-6)
            if not good.any():
                continue
            t_app = t_now + np.remainder(tau_s - tau_now, T)
            t_app = np.where(t_app < t_ready - 1e-6, t_app + T * np.ceil((t_ready - 1e-6 - t_app) / T), t_app)
            t_app = np.where(good, t_app, np.inf)
            b = int(np.argmin(t_app))
            jc = int(np.remainder(j_close[b], n))
            out.append(dict(arm=arm, alpha=float(alpha), t_app=float(t_app[b]), s_app=float(s_grid[b]),
                            s_close=float(s_grid[jc]), h_place=h_p, rotation=float(rot[b])))
    out.sort(key=lambda o: (round(o["t_app"], 2), abs(o["rotation"])))
    return out


# ---------------------------------------------------------------------------------------------------- expert
@functools.cache
def _planner():
    maps = Maps()
    return maps, ArcMap(maps, CircleTrack())


class CircleExpert:
    """Call ``reset()`` after ``env.reset()``, then ``act()`` once per step. ``plan`` is None when no grasp window
    exists (decided at 0.5 s); ``done`` is True once the arm is back home, or right after planning when there is no
    plan."""

    def __init__(self, env, alphas=ALPHAS_6, arms=("right", "left"), close: float = 1.0, mug: int = 0):
        self.env = env.unwrapped
        self.alphas = tuple(alphas)
        self.arm_list = tuple(arms)
        self.close = float(close)
        self.mug = mug
        self.cfg = PlanCfg()

    def reset(self) -> None:
        env = self.env
        lay = env.layout
        self.lay = lay
        self.s0 = lay.mugs[self.mug].start_s
        self.phi = math.radians(lay.mugs[self.mug].handle_deg)
        c = lay.coasters[lay.targets[self.mug]]
        self.cxy, self.cyaw = (c.x, c.y), c.yaw_deg
        self.belt = env.task.belt
        self.home = {"right": START_RIGHT.copy(), "left": START_RIGHT * MIRROR}
        self.wait = {"right": WAIT_RIGHT.copy(), "left": WAIT_RIGHT * MIRROR}
        self.iks = {s: ArmIK(env, s) for s in ("left", "right")}
        self.q_cmd = {s: self.home[s].copy() for s in ("left", "right")}
        self.grip = {"left": 0.0, "right": 0.0}
        self.plan = None
        self.planned = False
        self.done = False
        self.ik = None
        self.info = {"plan": None}
        self.off = np.zeros(2)

    @property
    def expected_end_s(self) -> float | None:
        """When the script ends (arm home), or None without a plan."""
        return None if self.plan is None else self.b[P["end"] + 1] * DT

    # ------------------------------------------------------------------------------------------------ geometry
    def _pallet(self, t):
        return self.belt.pose(self.mug, t)

    def _mug_pred(self, t):
        x, y, h = self._pallet(t)
        c, s = math.cos(h), math.sin(h)
        return np.array([x + c * self.off[0] - s * self.off[1], y + s * self.off[0] + c * self.off[1], BELT_TOP])

    def _measure_off(self, t):
        mp, _ = self.env.mug_pose(self.mug)
        x, y, h = self._pallet(t)
        dx, dy = mp[0] - x, mp[1] - y
        c, s = math.cos(h), math.sin(h)
        self.off = np.clip(np.array([c * dx + s * dy, -s * dx + c * dy]), -PALLET_SIZE / 2, PALLET_SIZE / 2)

    def _heading(self, t):
        """Gripper heading at t [rad]: turns with the mug until the end of the lift-off."""
        t9 = self.b[P["decel"]] * DT
        _, _, h = self._pallet(min(t, t9))
        return h + self.phi - math.radians(self.plan["alpha"])

    def _grasp_moving(self, t):
        h = self._heading(t)
        xa = np.array([math.cos(h), math.sin(h), 0.0])
        p = self._mug_pred(t) - GRASP_FWD * xa
        p[2] += GRASP_Z
        return p, quat_z(math.degrees(h)), xa

    # ------------------------------------------------------------------------------------------------ planning
    def _make_plan(self, n: int) -> bool:
        t_now = n * DT
        self._measure_off(t_now)
        maps, amap = _planner()
        motion = self.belt.motion
        t_pl = t_now + DUR["raise_"]
        s_pl = motion.s_at(self.s0, t_pl)
        opts = plan_options(amap, motion, maps, self.cfg, s_pl, t_pl, math.degrees(self.phi), self.cxy, self.cyaw,
                            self.arm_list, self.alphas)
        if not opts:
            return False
        self.plan = opts[0]
        self.side = self.plan["arm"]
        self.ik = self.iks[self.side]
        self.ik.q_cmd = self.q_cmd[self.side].copy()
        nd = {k: int(round(v / DT)) for k, v in DUR.items()}
        b = [0] * (len(PHASES) + 1)
        b[1] = n
        b[2] = n + nd["raise_"]
        b[3] = max(int(round(self.plan["t_app"] / DT)) - nd["over"] - nd["down"], b[2])
        for k, name in enumerate(PHASES[3:], start=3):
            b[k + 1] = b[k] + nd[name]
        self.b = b
        self.q_from = self.q_cmd[self.side].copy()
        self.info = {"plan": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.plan.items()},
                     "expected_end_s": round(self.expected_end_s, 2)}
        return True

    # ------------------------------------------------------------------------------------------------ targets
    def _targets(self, n: int):
        b = self.b
        ph = min(sum(1 for x in b[1:] if x <= n), len(PHASES) - 1)
        start, length = b[ph], max(b[ph + 1] - b[ph], 1)
        t, tau = n * DT, (n - start) * DT
        s = min(max((n - start) / length, 0.0), 1.0)
        sm = s**3 * (10 - 15 * s + 6 * s * s)
        side = self.side
        js = None
        if ph == P["settle"]:
            js = self.home[side]
        elif ph == P["raise"]:
            js = self.q_from + (self.wait[side] - self.q_from) * sm
        elif ph == P["idle"]:
            js = self.wait[side]
        elif ph == P["home"]:
            js = self.q_park + (self.home[side] - self.q_park) * sm
        elif ph == P["end"]:
            js = self.home[side]
        grip = 0.0
        p = q = None
        if js is None:
            gm, gq, xa = self._grasp_moving(t)
            pre = gm - PRE_BACK * xa
            over = pre.copy()
            over[2] = max(min(self.stage_p[2], STAGE_Z_MAX), pre[2])
            t9 = b[P["decel"]] * DT
            p9, q9, _ = self._grasp_moving(t9)
            p9 = p9.copy()
            p9[2] += LIFTOFF_DZ
            s9 = self.belt.motion.s_at(self.s0, t9)
            x9, y9, th9 = self.belt.track.eval(s9)
            sp9 = self.belt.motion.v
            v9 = np.array([sp9 * math.cos(float(th9)), sp9 * math.sin(float(th9)), 0.0])
            td = DUR["decel"]
            top = p9 + v9 * (0.5 * td)
            top[2] = p9[2] + LIFT_HEIGHT - LIFTOFF_DZ
            self.top_p, self.q9 = top, q9
            if ph == P["over"]:
                p, q = self.stage_p + (over - self.stage_p) * sm, slerp(self.stage_q, gq, sm)
            elif ph == P["down"]:
                p, q = over + (pre - over) * sm, gq
            elif ph == P["approach"]:
                p, q = pre + (gm - pre) * sm, gq
            elif ph in (P["wait"], P["close"]):
                p, q = gm, gq
            elif ph == P["liftoff"]:
                p = gm.copy()
                p[2] += LIFTOFF_DZ * sm
                q = gq
            elif ph == P["decel"]:
                tc = min(tau, td)
                p = p9 + v9 * (tc - tc**2 / (2 * td))
                p[2] = p9[2] + (LIFT_HEIGHT - LIFTOFF_DZ) * sm
                q = q9
            elif ph == P["hold"] or not hasattr(self, "place_p"):
                p, q = top, q9
            if ph >= P["carry"] and hasattr(self, "place_p"):
                if ph == P["carry"]:
                    p, q = top + (self.above_p - top) * sm, slerp(q9, self.place_q, sm)
                elif ph == P["lower"]:
                    p, q = self.above_p + (self.place_p - self.above_p) * sm, self.place_q
                elif ph in (P["wait2"], P["open"]):
                    p, q = self.place_p, self.place_q
                elif ph == P["retreat"]:
                    p, q = self.place_p + (self.back_p - self.place_p) * sm, self.place_q
            ramp = min(tau / FINGER_RAMP_S, 1.0)
            if ph == P["close"]:
                grip = self.close * ramp
            elif P["close"] < ph < P["open"]:
                grip = self.close
            elif ph == P["open"]:
                grip = self.close * (1.0 - ramp)
        return ph, js, p, q, grip

    def _set_place_targets(self):
        env = self.env
        gp, gq = env.grasp_pose(self.side)
        mp, mq = env.mug_pose(self.mug)
        rel_p, rel_q = quat_apply(quat_conj(gq), mp - gp), quat_mul(quat_conj(gq), mq)
        cp, _ = env.coaster_pose(self.lay.targets[self.mug])
        goal_p = cp.copy()
        goal_p[2] = cp[2] + COASTER_THICKNESS + RELEASE_GAP
        self.place_q = quat_mul(quat_z(self.cyaw), quat_conj(rel_q))
        self.place_p = goal_p - quat_apply(self.place_q, rel_p)
        self.above_p = self.place_p.copy()
        self.above_p[2] = self.top_p[2]
        back = self.place_p - RETREAT_BACK * quat_apply(self.place_q, (1, 0, 0))
        back[2] = max(back[2] + RETREAT_UP, RETREAT_MIN_Z)
        self.back_p = back

    # ------------------------------------------------------------------------------------------------ step
    def act(self, obs=None) -> np.ndarray:
        env = self.env
        n = env.steps
        if not self.planned and n >= round(T_SETTLE / DT):
            self.planned = True
            if not self._make_plan(n):
                self.done = True
        if self.plan is not None and not self.done:
            b = self.b
            if n == b[P["over"]] - 1:
                self.stage_p, self.stage_q = env.grasp_pose(self.side)
                self._measure_off(n * DT)
            if n == b[P["home"]] - 1:
                self.q_park = self.ik.q_cmd.copy()
            if n == b[P["hold"] + 1] - 1:
                self._set_place_targets()
            ph, js, p, q, grip = self._targets(n)
            if js is not None:
                self.ik.q_cmd = js.copy()
            else:
                _, _, p_nx, q_nx, _ = self._targets(n + 1)
                if p_nx is None:
                    p_nx, q_nx = p, q
                self.ik.step(p, q, p_nx, q_nx)
            self.q_cmd[self.side] = self.ik.q_cmd.copy()
            self.grip[self.side] = grip
            if n >= b[P["end"] + 1] - 1:
                self.done = True
        return action_from(env, self.q_cmd, self.grip)
