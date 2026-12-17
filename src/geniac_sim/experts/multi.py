"""Scripted experts for episodes with several mugs (read the simulator state; for making demos, not valid
submissions).

The mugs are handled one after another by the one-mug scripts (``TableExpert``, ``CircleExpert``), each from where
the previous one ended. Before each mug the expert tries the candidates (which mug, which coaster, which arm, and on
the belt which grasp window) on a private copy of the simulation, started from the current state, and runs a
candidate only if its trial

* places the mug fully (every stage, full handle credit) on the chosen coaster, and the mug stays settled from then
  on (the leaving hand never comes back within 3 cm of it),
* leaves every mug placed before it placed, with an unchanged time to place,
* touches no other mug with the robot, makes no mug touch another and brings the two arms into no contact.

The simulation is deterministic, so the run repeats the trial exactly. Mugs without such a candidate are skipped
(tried again before each later mug); the expert is ``done`` when no candidate is left.

Table: the trials of all remaining (mug, coaster) pairs, with the arm on the side of their midpoint first and the
other arm second, give a feasibility table; the next pair comes from a largest one-to-one assignment of mugs to
coasters in that table, the mug with the fewest feasible coasters first. The first mug starts from the start pose
and the other arm moves to the raised posture meanwhile; after each mug the arm moves its hand up and over to the
raised posture, and for the next mug the working arm first returns to the start pose (a move that passes over no
mug), so every mug is picked by the one-mug script as designed.

Circle: the grasp windows of all remaining (mug, coaster) pairs, earliest first, are tried until one succeeds (the
one-mug script judges the place at each coaster by the arm's kinematic reach there). When a trial's arm or carried mug
touches another mug after the lift (typically a mug passing on the belt under the forearm while the mug is set down
on a coaster near the belt), the same window is tried again with the lifted mug held 4, 8 and 12 s longer before the
carry.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import weakref

import mujoco
import numpy as np

from ..scene import tilt_deg
from ..tasks import MIRROR, START_RIGHT
from .circle import NO_WINDOW, CircleExpert
from .common import action_from
from .table import TableExpert

_TRIAL_ENVS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
TO_START_S = 1.5  # table: the working arm's move from the raised posture to the start pose before the next mug
ON_PALLET_M, UPRIGHT_DEG = 0.02, 10.0  # a mug counts as available when upright and on its pallet / where it stood


class Trial:
    """Runs a one-mug script on a private copy of the environment, from the environment's current state."""

    def __init__(self, env):
        self.env = env
        sim = _TRIAL_ENVS.get(env)
        if sim is None:
            from ..env import GeniacEnv

            sim = GeniacEnv(env.task.name, cameras=None, appearance=False, layout_ranges=env.task.ranges,
                            scoring=dataclasses.asdict(env.scoring), episode_s=env.episode_s, n_mugs=env.n_mugs,
                            pairing=env.pairing, score_over_mugs=env.score_over_mugs, mugs=env.mug_choice)
            _TRIAL_ENVS[env] = sim
        self.sim = sim
        self.count = 0
        self._indexed = None

    def _index(self) -> None:
        """Geom lookup tables of the copy's current compiled scene (it changes with the mug models)."""
        s = self.sim
        m = s.model
        if self._indexed is m:
            return
        self.side_of = np.zeros(m.ngeom, dtype=np.int8)  # 1: left arm, 2: right arm, 0: anything else
        self.side_of[sorted(s.arms["left"].geoms)] = 1
        self.side_of[sorted(s.arms["right"].geoms)] = 2
        self.mug_of = np.full(m.ngeom, -1, dtype=np.int64)
        for i, gs in enumerate(s.objects.mug_geoms):
            self.mug_of[gs] = i
        self._indexed = m

    def _sync(self) -> None:
        e, s = self.env, self.sim
        if s.layout is not e.layout:  # the layout names the mug models, so the copy uses the same scene
            s.reset(seed=e.seed_used, options={"layout": e.layout})
        self._index()
        s.task.copy_state(e.task)  # the belt speed, including speeds set during the episode
        mujoco.mj_copyData(s.data, s.model, e.data)
        s.steps = e.steps
        s.scorer = copy.deepcopy(e.scorer)
        s._score = e._score
        s._targets = list(e._targets)

    def run(self, make, mug: int, coaster: int, placed: list[int]) -> dict:
        """Run ``make(sim)`` (a one-mug expert for ``mug``) until it is done or the episode ends; report whether it
        succeeded as defined in the module docstring, and why not."""
        self._sync()
        self.count += 1
        s = self.sim
        before = s._info()["mugs"]
        bad: list[str] = []
        phase: list = []

        def watch():  # every physics step: the contacts of the trial
            d = s.data
            if d.ncon == 0:
                return
            g = d.contact.geom
            side, mg_ = self.side_of[g], self.mug_of[g]
            if np.any(side[:, 0] * side[:, 1] == 2):
                bad.append("arm-arm contact")
            if np.any((mg_[:, 0] >= 0) & (mg_[:, 1] >= 0) & (mg_[:, 0] != mg_[:, 1])):
                bad.append("mug-mug contact")
            for a, b in ((0, 1), (1, 0)):
                hit = (mg_[:, a] >= 0) & (mg_[:, a] != mug) & (side[:, b] > 0)
                if np.any(hit):
                    bad.append(f"robot touched mug {int(mg_[hit, a][0])}")

        expert = make(s)
        expert.reset()

        def watch_and_note():
            watch()
            if bad and not phase:
                phase.append(expert.phase)

        s.substep_callback = watch_and_note
        info = None
        settled_at = None
        try:
            while not expert.done and s.steps < s.max_steps:
                _, _, _, _, info = s.step(expert.act(None))
                if not bad and expert.phase == "carry" and not info["mugs"][mug]["lifted"]:
                    bad.append("not lifted")  # the script carries nothing: no need to run the rest
                t_place = info["mugs"][mug]["time_to_place_s"]
                if settled_at is None:
                    settled_at = t_place
                elif t_place != settled_at:  # e.g. the leaving hand came back within 3 cm of the mug
                    bad.append("place interrupted after settling")
                if bad:
                    break
        finally:
            s.substep_callback = None
        if info is None:
            info = s._info()
        mg = info["mugs"][mug]
        if not bad:
            if not (mg["all_stages"] and mg["coaster"] == coaster):
                bad.append("not placed" if not mg["placed"] else "not upright or handle off the mark")
            for i in placed:
                now = info["mugs"][i]
                if not now["all_stages"] or now["time_to_place_s"] != before[i]["time_to_place_s"]:
                    bad.append(f"placed mug {i} disturbed")
        return {"ok": not bad, "why": bad[0] if bad else None, "phase": phase[0] if phase else None,
                "end_step": s.steps, "mug_score": mg["score"]}


class _Sequence:
    """Shared part of the several-mug experts: runs one-mug experts one after another. ``max_trials``: the most
    trial runs before each mug."""

    max_trials_default = 18

    def __init__(self, env, max_trials: int | None = None):
        self.env = env.unwrapped
        self.max_trials = int(max_trials or self.max_trials_default)

    def reset(self) -> None:
        env = self.env
        self.trial = Trial(env)
        self.sub = None
        self.done = False
        self.placed: list[int] = []
        self.skipped: dict[int, str] = {}
        self.runs: list[dict] = []
        self.q_cmd = {"right": START_RIGHT.copy(), "left": START_RIGHT * MIRROR}
        self.grip = {"left": 0.0, "right": 0.0}
        self.info = {"runs": self.runs, "skipped": self.skipped, "trials": 0}

    @property
    def current_mug(self):
        return None if self.sub is None else self.sub.mug

    def act(self, obs=None) -> np.ndarray:
        if self.sub is not None and self.sub.done:
            self._finish_sub()
        if self.sub is None and not self.done:
            self._next()
        if self.sub is not None:
            a = self.sub.act(obs)
            self.q_cmd = {s: np.array(self.sub.q_cmd[s], dtype=float) for s in ("left", "right")}
            self.grip = dict(self.sub.grip)
            return a
        return action_from(self.env, self.q_cmd, self.grip)

    def _finish_sub(self) -> None:
        mug = self.sub.mug
        self.runs[-1]["end_s"] = round(self.env.steps / 30, 2)
        if self.env._info()["mugs"][mug]["all_stages"]:
            self.placed.append(mug)
        else:  # only if the run did not repeat its trial (it does on one machine) or the belt speed was changed
            self.skipped[mug] = getattr(self.sub, "skip_reason", None) or "run differed from its trial"
            self.runs[-1]["coaster"] = None
        self.sub = None

    def _remaining(self):
        mugs = [i for i in range(self.env.n_mugs) if i not in self.placed]
        used = {self.runs[k]["coaster"] for k in range(len(self.runs))}
        coasters = [j for j in range(self.env.n_mugs) if j not in used]
        return mugs, coasters

    def _start(self, make, mug: int, coaster: int, extra: dict) -> None:
        self.sub = make(self.env)
        self.sub.reset()
        self.skipped.pop(mug, None)
        self.runs.append({"mug": mug, "coaster": coaster, "start_s": round(self.env.steps / 30, 2), **extra})

    def _available(self, mugs: list[int], ok) -> list[int]:
        """The mugs for which ``ok(i)`` holds; the others are skipped with the reason ``ok.__doc__``."""
        out = []
        for i in mugs:
            if ok(i):
                out.append(i)
            else:
                self.skipped[i] = ok.__doc__
        return out


class TableSequence(_Sequence):
    """Several mugs on the table: see the module docstring."""

    def _make(self, mug: int, coaster: int, arm: str, first: bool):
        q_start = {s: v.copy() for s, v in self.q_cmd.items()}
        kw = dict(mug=mug, coaster=coaster, arm=arm, live=True, finish="raise", q_start=q_start)
        if first:
            kw.update(idle_arm="raise")
        else:
            kw.update(to_start_s=TO_START_S)
        return lambda env: TableExpert(env, **kw)

    def _upright(self, i: int) -> bool:
        """tipped over"""
        return tilt_deg(self.env.mug_pose(i)[1]) < UPRIGHT_DEG

    def _next(self) -> None:
        env = self.env
        mugs, coasters = self._remaining()
        mugs = self._available(mugs, self._upright)
        first = not self.runs
        feasible: dict[tuple[int, int], tuple[str, dict]] = {}
        why: dict[int, str] = {}
        budget = self.trial.count + self.max_trials
        for i, j in itertools.product(mugs, coasters):
            if self.trial.count >= budget:
                break
            mp, cp = env.mug_pose(i)[0], env.coaster_pose(j)[0]
            mid = "right" if mp[1] + cp[1] < 0 else "left"
            for arm in (mid, "left" if mid == "right" else "right"):
                if self.trial.count >= budget:
                    break
                r = self.trial.run(self._make(i, j, arm, first), i, j, self.placed)
                if r["ok"]:
                    feasible[(i, j)] = (arm, r)
                    break
                why.setdefault(i, r["why"])
        self.info["trials"] = self.trial.count
        if not feasible:
            for i in mugs:
                self.skipped[i] = why.get(i, "no trial left")
            self.done = True
            return
        # largest one-to-one assignment in the feasibility table; its most constrained mug goes first
        best: list[tuple[int, int]] = []
        for perm in itertools.permutations(coasters, min(len(mugs), len(coasters))):
            pairs = [(i, j) for i, j in zip(mugs, perm) if (i, j) in feasible]
            if len(pairs) > len(best):
                best = pairs
        options = {i: sum((i, j) in feasible for j in coasters) for i, _ in best}
        i, j = min(best, key=lambda p: (options[p[0]], feasible[p][1]["end_step"]))
        arm, r = feasible[(i, j)]
        for k in mugs:
            if k not in {p[0] for p in best}:
                self.skipped[k] = why.get(k, "no free coaster")
        self._start(self._make(i, j, arm, first), i, j, {"arm": arm})


class CircleSequence(_Sequence):
    """Several mugs on the circular belt: see the module docstring. ``plan`` is None when the first look finds no
    grasp window for any mug (the demo tools report such layouts as skipped)."""

    max_trials_default = 12
    hold_extra = (0.0, 4.0, 8.0, 12.0)  # [s]: retries of a window whose trial touched another mug after the lift
    after_lift = ("carry", "lower", "wait2", "open", "retreat", "leave", "home", "end")

    def reset(self) -> None:
        super().reset()
        self.planned = False
        self.plan = None
        self.skip_reason = None

    def _on_pallet(self, i: int) -> bool:
        """not on its pallet"""
        env = self.env
        p, q = env.mug_pose(i)
        x, y, _ = env.task.belt.pose(i, env.steps / 30)
        return bool(np.hypot(p[0] - x, p[1] - y) < ON_PALLET_M and tilt_deg(q) < UPRIGHT_DEG)

    def _make(self, mug: int, coaster: int, pick=None, hold_extra_s: float = 0.0):
        q_start = {s: v.copy() for s, v in self.q_cmd.items()}
        t0 = max(self.env.steps / 30, 0.5)
        return lambda env: CircleExpert(env, mug=mug, coaster=coaster, q_start=q_start, plan_after_s=t0, pick=pick,
                                        hold_extra_s=hold_extra_s)

    def _next(self) -> None:
        env = self.env
        mugs, coasters = self._remaining()
        mugs = self._available(mugs, self._on_pallet)
        options = []
        belt_reason = None  # set when the one-mug script cannot plan for the belt speed at all
        for i, j in itertools.product(mugs, coasters):
            probe = self._make(i, j)(env)
            probe.reset()
            probe._make_plan(max(env.steps, round(0.5 * 30)))
            options += [(o["t_app"], i, j, (o["arm"], o["grasp"])) for o in probe.options]
            if probe.skip_reason not in (None, NO_WINDOW):
                belt_reason = probe.skip_reason
        options.sort(key=lambda o: (round(o[0], 2), o[1], o[2]))
        if not self.planned:
            self.planned = True
            self.plan = {"options": len(options)} if options else None
            if not options:
                self.skip_reason = belt_reason or NO_WINDOW
        why: dict[int, str] = {i: belt_reason or NO_WINDOW for i in mugs}
        budget = self.trial.count + self.max_trials
        for _, i, j, pick in options:
            for extra in self.hold_extra:
                if self.trial.count >= budget:
                    break
                r = self.trial.run(self._make(i, j, pick, extra), i, j, self.placed)
                if r["ok"]:
                    self.info["trials"] = self.trial.count
                    self._start(self._make(i, j, pick, extra), i, j,
                                {"arm": pick[0], "grasp": pick[1], "hold_extra_s": extra})
                    return
                if why[i] == NO_WINDOW:
                    why[i] = r["why"]
                if not ("touched" in (r["why"] or "") or "mug-mug" in (r["why"] or "")) or \
                        r["phase"] not in self.after_lift:
                    break
        self.info["trials"] = self.trial.count
        for i in mugs:
            self.skipped[i] = why[i]
        self.done = True

