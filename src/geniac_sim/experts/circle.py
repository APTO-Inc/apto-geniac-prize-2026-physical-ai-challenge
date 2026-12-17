"""Scripted expert for the circular belt (reads the simulator state; for making demos, not a valid submission).

At 0.5 s the planner picks the earliest grasp window: an arm, a grasp of the mug's model (``mug_models``; its direction
alpha is the hand heading relative to the handle) and the time the approach starts, such that every mug position from
the start of the approach until halfway through the slow-down after lift-off is a feasible pick cell of that arm and
grasp at the hand heading of that moment, and the arm can set the mug down on the episode's coaster at the place
heading (mark - alpha). For pinches across the body the pick cells are the measured maps in ``circle_maps.json``
(measured at belt speed 0 with the default mug's grasp; they describe where the arm can hold its grasp frame, and are
used for every mug model's body pinches). For the other grasp families (across the handle, across the wall at the rim)
they come from the kinematic reach of that grasp's own pose (``reach``), computed once per grasp and process. The
place is judged by the kinematic reach of the grasp's pose at the coaster, wherever the coaster stands
(``reach.PlaceReach``). Both arms then leave the start pose, whose grippers stand above the near part of the region
inside the belt: the other arm goes to the raised posture (``RAISED_RIGHT``, the hand high above its own half of the
table) and the picking arm passes through it to its waiting posture above the far side of the belt (neither move
passes over a mug on the belt). The picking arm then moves over the belt, approaches the moving mug turning with it,
closes, lifts off while matching the belt speed, carries the mug to the coaster, sets it down with the handle at the
mark, opens, backs off, moves its hand up and over to the raised posture's hand pose and settles in that posture (the
start pose could bring the gripper back next to the placed mug).

Layouts with no feasible grasp window are skipped by the demo generator (``plan`` is None). The planner assumes one
constant forward belt speed: it plans with the belt's speed at the planning time, and when the speed is not known to
stay constant from then on (a profile that changes later, a callable profile) or is not positive, it does not plan
and says why in ``skip_reason``; if the speed is changed after planning (``GeniacEnv.set_belt_speed``), it stops.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import mug_models
from ..belt import BELT_TOP, PALLET_SIZE, CircleTrack, Motion
from ..scene import COASTER_THICKNESS, quat_apply, quat_conj, quat_mul, quat_z, wrap_deg
from ..tasks import MIRROR, START_RIGHT
from .common import (
    RAISED_RIGHT,
    ArmIK,
    action_from,
    grasp_pose_at,
    gripper_command_for_gap,
    hand_turn,
    joint_path,
    model_grasps,
    slerp,
)
from .reach import PlaceReach

MAPS = Path(__file__).resolve().parent / "circle_maps.json"
WAIT_RIGHT = np.array([1.1, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0])  # elbow-up waiting posture
STAGE_Z_MAX = 1.217  # highest gripper height [m] for the move over the belt
PRE_BACK, LIFTOFF_DZ, LIFT_HEIGHT = 0.10, 0.03, 0.12
RETREAT_BACK, RETREAT_UP, RETREAT_MIN_Z, RELEASE_GAP = 0.10, 0.10, 1.30, 0.004
DT = 1.0 / 30.0
FINGER_RAMP_S = 0.3
T_SETTLE = 0.5
DUR = dict(raise_=1.5, over=1.1, down=0.6, approach=1.0, wait=0.2, close=0.6, liftoff=0.4, decel=0.8, hold=1.0,
           carry=3.0, lower=1.5, wait2=0.3, open=0.7, retreat=1.2, leave=1.2, home=0.8, end=1.0)
PHASES = ["settle", "raise", "idle", "over", "down", "approach", "wait", "close", "liftoff", "decel", "hold", "carry",
          "lower", "wait2", "open", "retreat", "leave", "home", "end"]
P = {n: i for i, n in enumerate(PHASES)}
NO_WINDOW = "no grasp window"  # skip_reason of a layout the script cannot pick
NOT_CONSTANT = "belt speed not constant from the planning time on (the script plans for one constant forward speed)"
NOT_FORWARD = "belt stopped or running backwards (the script plans for one constant forward speed)"
CHANGED = "belt speed changed after the script planned"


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
    """Pick cells (mug x, y, gripper heading) per arm: the measured maps (``path``) or cells given as the same dict
    (``cells``). The measured json also holds the place cells measured at the belt's centre, where the coaster stood
    in v0.1.0; the place is judged at the episode's coaster instead (``reach.PlaceReach``)."""

    def __init__(self, path: Path = MAPS, cells: dict | None = None):
        d = json.loads(Path(path).read_text()) if cells is None else cells
        self.pick = {a: np.array(v, dtype=np.float64) for a, v in d["pick"].items()}
        self.dxy, self.dh = d["cell_xy"], d["cell_heading"]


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


def grasp_window_options(motion: Motion, cfg: PlanCfg, s_now: float, t_now: float, phi_deg: float,
                         coaster_yaw_deg: float, arms, grasps, place_ok) -> list[dict]:
    """Feasible (arm, grasp) windows, earliest first (each with the approach start time ``t_app``). ``grasps``: one
    dict per grasp with its index ``grasp``, its ``alpha`` and the pick cells that judge it, ``amap`` (an ``ArcMap``
    of the track, the same number of samples for every grasp). ``place_ok(arm, g, h_p)``: whether the arm can set the
    mug down on the coaster with grasp ``g`` (one of ``grasps``) at the gripper heading ``h_p`` [deg]."""
    if not grasps:
        return []
    amap0 = grasps[0]["amap"]
    n = amap0.n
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
        for g in grasps:
            amap, alpha = g["amap"], g["alpha"]
            F = amap.feasible[arm]
            h_p = float(wrap_deg(coaster_yaw_deg - alpha))
            if abs(h_p) > cfg.heading_place_max + 1e-6:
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
            if not good.any() or not place_ok(arm, g, h_p):  # the place last: it runs IK
                continue
            t_app = t_now + np.remainder(tau_s - tau_now, T)
            t_app = np.where(t_app < t_ready - 1e-6, t_app + T * np.ceil((t_ready - 1e-6 - t_app) / T), t_app)
            t_app = np.where(good, t_app, np.inf)
            b = int(np.argmin(t_app))
            jc = int(np.remainder(j_close[b], n))
            out.append(dict(arm=arm, alpha=float(alpha), grasp=int(g["grasp"]), t_app=float(t_app[b]),
                            s_app=float(s_grid[b]), s_close=float(s_grid[jc]), h_place=h_p, rotation=float(rot[b])))
    out.sort(key=lambda o: (round(o["t_app"], 2), abs(o["rotation"])))
    return out


# ---------------------------------------------------------------------------------------------------- expert
@functools.cache
def _planner():
    maps = Maps()
    return maps, ArcMap(maps, CircleTrack())


_GRASP_CELLS: dict = {}


def grasp_planner(env, model: str, index: int) -> tuple[Maps, ArcMap]:
    """The pick cells that judge grasp ``index`` of mug model ``model``: the measured maps for a pinch across the body,
    else the grasp's kinematic reach (``reach.grasp_cells``), computed on the first call in this process."""
    grasp = mug_models.get(model).grasps[index]
    if grasp.family == "body":
        return _planner()
    key = (model, grasp)
    if key not in _GRASP_CELLS:
        from .reach import grasp_cells

        maps = Maps(cells=grasp_cells(env, grasp))
        _GRASP_CELLS[key] = (maps, ArcMap(maps, CircleTrack()))
    return _GRASP_CELLS[key]


class CircleExpert:
    """Call ``reset()`` after ``env.reset()``, then ``act()`` once per step. ``plan`` is None when no grasp window
    exists (decided at 0.5 s); ``done`` is True once the arm is back in the raised posture, or right after planning
    when there is no plan. ``skip_reason``: why the script does not run the layout (``NO_WINDOW``, or a belt speed it
    cannot plan for), else None.

    ``alphas``, ``grasps``, ``families``: use only the mug model's grasps with these alphas, indices (in the model's
    ``grasps``) and families (default: all of them).
    ``mug`` and ``coaster``: the mug to pick and the coaster to put it on (default: the layout's target).
    ``q_start``: the joint commands of both arms at ``reset()`` (default: the start pose) and ``plan_after_s``: the
    earliest planning time, for running the script from a later point of an episode (as the several-mug expert
    does). ``pick``: use the grasp window of this (arm, grasp index) instead of the earliest one. ``hold_extra_s``:
    hold the lifted mug this much longer before carrying it (lets another mug on the belt pass first)."""

    def __init__(self, env, alphas=None, arms=("right", "left"), close: float = 1.0, mug: int = 0,
                 coaster: int | None = None, q_start: dict | None = None, plan_after_s: float = T_SETTLE,
                 cfg: PlanCfg | None = None, pick: tuple[str, int] | None = None, hold_extra_s: float = 0.0,
                 grasps=None, families=None):
        self.env = env.unwrapped
        self.alphas = None if alphas is None else tuple(alphas)
        self.grasp_filter = None if grasps is None else tuple(grasps)
        self.families = None if families is None else tuple(families)
        self.arm_list = tuple(arms)
        self.close = float(close)
        self.mug = mug
        self.coaster = coaster
        self.q_start = q_start
        self.plan_after_s = float(plan_after_s)
        self.cfg = cfg or PlanCfg()
        self.pick = pick
        self.hold_extra_s = float(hold_extra_s)

    @property
    def current_mug(self) -> int:
        return self.mug

    @property
    def phase(self) -> str | None:
        """The current phase (``PHASES``), or None before planning or without a plan."""
        if self.plan is None:
            return None
        return PHASES[min(sum(1 for x in self.b[1:] if x <= self.env.steps), len(PHASES) - 1)]

    def reset(self) -> None:
        env = self.env
        lay = env.layout
        self.lay = lay
        self.s0 = lay.mugs[self.mug].start_s
        self.phi = math.radians(lay.mugs[self.mug].handle_deg)
        self.coaster_index = lay.targets[self.mug] if self.coaster is None else self.coaster
        self.grasps = model_grasps(env, self.mug, self.alphas, self.grasp_filter, self.families)
        self.grasp = None
        self.u_open = 0.0
        c = lay.coasters[self.coaster_index]
        self.cxy, self.cyaw = (c.x, c.y), c.yaw_deg
        self.belt = env.task.belt
        self.home = {"right": START_RIGHT.copy(), "left": START_RIGHT * MIRROR}
        self.rest = {"right": RAISED_RIGHT.copy(), "left": RAISED_RIGHT * MIRROR}
        self.wait = {"right": WAIT_RIGHT.copy(), "left": WAIT_RIGHT * MIRROR}
        self.iks = {s: ArmIK(env, s) for s in ("left", "right")}
        start = self.q_start or self.home
        self.q_cmd = {s: np.array(start[s], dtype=float) for s in ("left", "right")}
        self.grip = {"left": 0.0, "right": 0.0}
        self.plan = None
        self.planned = False
        self.done = False
        self.skip_reason = None
        self.ik = None
        self.info = {"plan": None}
        self.off = np.zeros(2)

    @property
    def expected_end_s(self) -> float | None:
        """When the script ends (the arm settled in the raised posture), or None without a plan."""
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

    def _heading(self, t, t9=None, alpha=None):
        """Gripper heading at t [rad]: turns with the mug until the end of the lift-off (``t9``; default: the
        plan's)."""
        t9 = self.b[P["decel"]] * DT if t9 is None else t9
        _, _, h = self._pallet(min(t, t9))
        return h + self.phi - math.radians(self.plan["alpha"] if alpha is None else alpha)

    def _grasp_moving(self, t, t9=None, alpha=None, g=None):
        """Grasp-frame target at t (position, quaternion) and the approach direction; for another grasp ``g`` with
        direction ``alpha`` and lift-off end ``t9`` when given (default: the plan's)."""
        h = self._heading(t, t9, alpha)
        xa = np.array([math.cos(h), math.sin(h), 0.0])
        g = self.grasp if g is None else g
        p = self._mug_pred(t) - g.back * xa
        if g.side:
            p += g.side * np.array([-math.sin(h), math.cos(h), 0.0])
        p[2] += g.height
        q = quat_z(math.degrees(h))
        if g.pitch_deg or g.tilt_deg:
            q = hand_turn(q, g)
            xa = quat_apply(q, (1, 0, 0))
        return p, q, xa

    # ------------------------------------------------------------------------------------------------ planning
    def _make_plan(self, n: int) -> bool:
        t_now = n * DT
        self._measure_off(t_now)
        v = self.belt.constant_speed_from(t_now)
        if v is None or v <= 0.0:
            self.options = []
            self.skip_reason = NOT_CONSTANT if v is None else NOT_FORWARD
            return False
        self.t_plan, self.v_plan, self.belt_revision = t_now, v, self.belt.revision
        motion = Motion(self.belt.track, v)
        t_pl = t_now + DUR["raise_"]
        s_pl = self.belt.s_at(self.mug, t_pl)
        model = self.env.mug_models[self.mug]
        cells = []
        for k, g in self.grasps:
            _, amap = grasp_planner(self.env, model, k)
            cells.append(dict(grasp=k, alpha=float(g.alpha_deg), amap=amap, pose=g))
        place = PlaceReach(self.env)
        opts = grasp_window_options(motion, self.cfg, s_pl, t_pl, math.degrees(self.phi), self.cyaw, self.arm_list,
                                    cells, lambda arm, g, h_p: place.ok(arm, g["pose"], *self.cxy, h_p))
        if self.pick is not None:
            opts = [o for o in opts if (o["arm"], o["grasp"]) == tuple(self.pick)]
        grasps = dict(self.grasps)
        self.options = opts = [o for o in opts if self._carry_ok(place, o, grasps[o["grasp"]])]
        if not opts:
            self.skip_reason = NO_WINDOW
            return False
        self.plan = opts[0]
        self.grasp = mug_models.get(model).grasps[self.plan["grasp"]]
        self.plan["family"] = self.grasp.family
        self.side = self.plan["arm"]
        self.u_open = gripper_command_for_gap(self.env, self.side, self.grasp.open_gap)
        self.ik = self.iks[self.side]
        self.ik.q_cmd = self.q_cmd[self.side].copy()
        nd = {k: int(round(v / DT)) for k, v in DUR.items()}
        nd["hold"] += int(round(self.hold_extra_s / DT))
        b = [0] * (len(PHASES) + 1)
        b[1] = n
        b[2] = n + nd["raise_"]
        b[3] = max(int(round(self.plan["t_app"] / DT)) - nd["over"] - nd["down"], b[2])
        for k, name in enumerate(PHASES[3:], start=3):
            b[k + 1] = b[k] + nd[name]
        self.b = b
        self.q_from = self.q_cmd[self.side].copy()
        # the picking arm passes through the raised posture (unless it is there already); the other arm goes to it
        self.raise_path = ([self.q_from, self.wait[self.side]] if self._at(self.q_from, self.rest[self.side])
                           else [self.q_from, self.rest[self.side], self.wait[self.side]])
        self.other = "left" if self.side == "right" else "right"
        self.other_from = self.q_cmd[self.other].copy()
        self.info = {"plan": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.plan.items()},
                     "expected_end_s": round(self.expected_end_s, 2), "model": self.env.mug_models[self.mug]}
        return True

    def _carry_ok(self, place: PlaceReach, o: dict, g: mug_models.Grasp) -> bool:
        """Whether the arm, picking in window ``o`` with grasp ``g``, carries the mug to the place
        (``PlaceReach.carry_ok``), with the poses and durations this script uses."""
        t_app = o["t_app"]
        t9 = t_app + DUR["approach"] + DUR["wait"] + DUR["close"] + DUR["liftoff"]
        gm, gq, xa = self._grasp_moving(t_app, t9, o["alpha"], g)
        gc, qc, _ = self._grasp_moving(t_app + DUR["approach"] + DUR["wait"], t9, o["alpha"], g)
        p9, q9, _ = self._grasp_moving(t9, t9, o["alpha"], g)
        _, _, th9 = self.belt.pose(self.mug, t9)
        top = p9 + self.v_plan * np.array([math.cos(th9), math.sin(th9), 0.0]) * (0.5 * DUR["decel"])
        top[2] = p9[2] + LIFT_HEIGHT
        steps = {k: int(round(DUR[k] / DT)) for k in ("carry", "lower", "wait2")}
        return place.carry_ok(o["arm"], g, [(gm - PRE_BACK * xa, gq), (gc, qc), (top, q9)], *self.cxy,
                              o["h_place"], steps["carry"], steps["lower"], steps["wait2"])

    @staticmethod
    def _at(q, q_ref, tol: float = 1e-3) -> bool:
        return bool(np.max(np.abs(np.asarray(q) - np.asarray(q_ref))) < tol)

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
            js = self.q_from
        elif ph == P["raise"]:
            js = joint_path(self.raise_path, s)
        elif ph == P["idle"]:
            js = self.wait[side]
        elif ph == P["home"]:
            js = self.q_park + (self.rest[side] - self.q_park) * sm
        elif ph == P["end"]:
            js = self.rest[side]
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
            _, _, th9 = self.belt.pose(self.mug, t9)
            sp9 = self.v_plan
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
                elif ph == P["leave"]:  # from where the back-off ended, up and over to the raised posture's hand
                    p, q = self.leave_from + (self.rest_p - self.leave_from) * sm, slerp(self.place_q, self.rest_q, sm)
            ramp = min(tau / FINGER_RAMP_S, 1.0)
            lo = self.u_open  # the grasp's opening (0: fully open) before the close and after the release
            if ph == P["close"]:
                grip = lo + (self.close - lo) * ramp
            elif P["close"] < ph < P["open"]:
                grip = self.close
            elif ph == P["open"]:
                grip = lo + (self.close - lo) * (1.0 - ramp)
            elif lo and ph == P["over"]:
                grip = lo * ramp
            elif lo and (P["over"] < ph < P["close"] or ph == P["retreat"]):
                grip = lo
            elif lo and ph == P["leave"]:
                grip = lo * (1.0 - ramp)
        return ph, js, p, q, grip

    def _set_place_targets(self):
        env = self.env
        gp, gq = env.grasp_pose(self.side)
        mp, mq = env.mug_pose(self.mug)
        rel_p, rel_q = quat_apply(quat_conj(gq), mp - gp), quat_mul(quat_conj(gq), mq)
        cp, _ = env.coaster_pose(self.coaster_index)
        goal_p = cp.copy()
        goal_p[2] = cp[2] + COASTER_THICKNESS + RELEASE_GAP
        self.place_q = quat_mul(quat_z(self.cyaw), quat_conj(rel_q))
        self.place_p = goal_p - quat_apply(self.place_q, rel_p)
        self.above_p = self.place_p.copy()
        self.above_p[2] = self.top_p[2]
        back = self.place_p - RETREAT_BACK * quat_apply(self.place_q, (1, 0, 0))
        back[2] = max(back[2] + RETREAT_UP, RETREAT_MIN_Z)
        self.back_p = back
        self.rest_p, self.rest_q = grasp_pose_at(env, self.side, self.rest[self.side])

    # ------------------------------------------------------------------------------------------------ step
    def act(self, obs=None) -> np.ndarray:
        env = self.env
        n = env.steps
        if not self.planned and n >= round(self.plan_after_s / DT):
            self.planned = True
            if not self._make_plan(n):
                self.done = True
        if (self.plan is not None and not self.done and self.belt.revision != self.belt_revision
                and self.belt.constant_speed_from(self.t_plan) != self.v_plan):
            self.done = True  # the plan no longer fits the belt: hold the last commands
            self.skip_reason = CHANGED
        if self.plan is not None and not self.done:
            b = self.b
            s_other = (n - b[P["raise"]]) / max(b[P["idle"]] - b[P["raise"]], 1)
            self.q_cmd[self.other] = joint_path([self.other_from, self.rest[self.other]], s_other)
            if n == b[P["over"]] - 1:
                self.stage_p, self.stage_q = env.grasp_pose(self.side)
                self._measure_off(n * DT)
            if n == b[P["home"]] - 1:
                self.q_park = self.ik.q_cmd.copy()
            if n == b[P["leave"]] - 1:
                self.leave_from, _ = env.grasp_pose(self.side)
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
