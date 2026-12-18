"""Gymnasium environment of the task: OpenArm v2 Cell, both arms, 30 Hz, 30 s episodes per mug.

    import gymnasium as gym
    import geniac_sim  # registers the environments

    env = gym.make("geniac/Table-v0")            # or "geniac/Circle-v0"; n_mugs=2 or 3 for several mugs
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step(action)

Several mugs (``n_mugs`` 1 to 3, as many coasters): any mug may go on any coaster, one mug per coaster. The
episode lasts 30 s per mug, the two times of the time bonus grow the same way (full credit by 10 s per mug, none
from 30 s per mug), and the episode score is the mean of the mugs' scores (``score_over_mugs``). The observation and
the action are the same for every number of mugs.

Mug models (``mugs``, see ``mug_models``): None gives every mug the default model (``mug_models.DEFAULT``), a model
name gives every mug that model, a list gives one model (or ``"random"``) per mug, and ``"random"`` draws each mug's
model with the episode's seed from the registered models that fit the layout ranges (``random_pool``: all of them with
one mug). The draw has its own random stream: the layout and the
appearance of a seed are the same whatever the models. The observation and the action are the same for every model.

Circular belt: by default the belt runs at the layout's constant speed (6 cm/s). ``belt_speed`` gives a speed profile
over time instead (signed; see ``geniac_sim.belt``), and ``set_belt_speed`` changes the speed between steps. The belt
speed is the same for every mug model.

Observation (dict):
    obs["state"]   float32 (16,): left arm J1-J7 [rad], right arm J1-J7 [rad], left gripper, right gripper
                   (gripper in command units: 0 = fully open, about 0.66 = fingers closed on nothing)
    obs["images"]  dict of uint8 RGB images, five images from four cameras ("head_left" and "head_right" are the
                   head stereo camera), as (H, W, 3) arrays: "ceiling" (600, 960, 3), "head_left" (720, 1280, 3),
                   "head_right" (720, 1280, 3), "wrist_left" (600, 960, 3), "wrist_right" (600, 960, 3)
    obs["depth"]   dict with the depth image of the ceiling camera (the real cell's ceiling camera is a RealSense
                   D435): "ceiling" uint16 (600, 960, 1), distance along the optical axis in millimetres, the same
                   view and resolution as the ceiling RGB image (as a RealSense depth image aligned to its colour
                   image). Present when the ceiling camera is rendered. The wrist and head cameras give no depth.

Action, float32 (16,), the same order as the state:
    left arm J1-J7 and right arm J1-J7 position targets [rad] (clipped to the joint limits),
    left gripper and right gripper commands in [0, 1] (0 = fully open, 1 = squeeze 0.4 rad past closed).
    Each action is held for 1/30 s (32 physics steps of 1/960 s). The simulation waits for the next action.

Reward: the change of the episode score, so the sum of rewards is the score at the end (0 to 1.5 with the default
weights).
The episode always runs to its end (``truncated`` after 30 s per mug); ``terminated`` is never set, because a mug
that is placed can still be knocked off later and the score is the one at the last step.

``info``: ``score`` and the stage results (``reached``, ``grasped``, ``lifted``, ``placed``, ``on_coaster``,
``place_frac``, ``place_dist``, ``upright``, ``handle_frac``, ``handle_error_deg``, ``time_frac``, ``all_stages``,
``time_to_place_s``) of the scorer, ``mean_sq_jerk``, per-mug results under ``mugs`` (each with the ``coaster`` it is
scored against and its ``model``), and ``step``, ``time_s``, ``seed``, ``task``, ``n_mugs`` and ``mug_models``; after
``reset`` also the ``layout`` and the ``appearance`` of the episode. With several mugs the top-level stage results are
those of the episode: a stage counts when every mug has it, ``place_frac``, ``handle_frac`` and ``time_frac`` are
means over the mugs, and ``place_dist``, ``handle_error_deg`` and ``time_to_place_s`` are the worst mug's (None until
every mug has a value). These are for training and analysis: a policy is evaluated on the observation only.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium import spaces

from . import appearance as appearance_mod
from . import mug_models
from .scene import (
    ARMS,
    CAMERAS,
    COASTER_THICKNESS,
    CONTROL_HZ,
    DEPTH_CAMERAS,
    MUG_HEIGHT,
    SUBSTEPS,
    Arm,
    Objects,
    build_model,
    look_at_camera,
    mat_to_quat,
)
from .scoring import PLACE_PENETRATION_TOL_M, EpisodeScorer, ScoringCfg, place_height_limit
from .tasks import make_task, spacing_problems

EPISODE_S = 30.0  # per mug: an episode with n mugs lasts n times as long
# A mug touches a surface (``on_coaster``) when they are in contact or closer than this [m]. Contacts are soft: a mug
# at rest sits a fraction of a millimetre into what it stands on, and a mug that rocks or slides lifts off by a
# fraction of a millimetre for a moment. 1 mm keeps such a mug touching; a gap of 1 mm cannot be seen in any camera
# image, so a mug counted as not touching the table stands visibly apart from it.
TOUCH_MARGIN_M = 0.001
OVERVIEW_EYE = {"table": ((0.82, 0.0, 1.74), (0.38, 0.0, 1.0)), "circle": ((0.82, 0.0, 1.74), (0.38, 0.0, 1.0))}
PAIRINGS = ("outcome", "fixed")  # "outcome": any mug on any coaster; "fixed": mug i on coaster layout.targets[i]
SCORE_OVER_MUGS = {"mean": np.mean, "sum": np.sum}  # episode score from the mugs' scores


def _without_clip_control_warning(prev):
    """MuJoCo warning handler that drops the macOS notice that reversed depth is unavailable (the depth image is
    still within 0.5 mm of ray casts, see tests/test_env.py) and passes every other warning on."""

    def handler(msg: str) -> None:
        if "ARB_clip_control" in msg:
            return
        if prev is None:
            print(f"WARNING: {msg}", flush=True)
        else:
            prev(msg)

    return handler


def scoring_cfg(overrides: dict | None = None, n_mugs: int = 1) -> ScoringCfg:
    """The scorer's configuration: the published weights and thresholds, with optional overrides (e.g.
    ``{"w_lift": ...}``). Coaster thickness is fixed by the coaster; ``mug_height`` is the default mug
    model's, the height ``place_max_center_height`` refers to (the environment gives the scorer each mug's own height,
    see ``scoring.place_height_limit``). With several mugs the two times of the time bonus grow with the number of mugs,
    like the episode length (full credit by 10 s per mug, none from 30 s per mug); an override of ``time_full_s`` or
    ``time_zero_s`` is used as given."""
    base = ScoringCfg()
    kw = dict(mug_height=MUG_HEIGHT, coaster_thickness=COASTER_THICKNESS,
              time_full_s=base.time_full_s * n_mugs, time_zero_s=base.time_zero_s * n_mugs)
    kw.update(overrides or {})
    return ScoringCfg(**kw)


def pair_by_outcome(dist: np.ndarray, zone: float, on: np.ndarray | None = None, full_dist: float = 0.01,
                    coaster_share: float = 0.5) -> list[int]:
    """Coaster index for each mug from the mug-to-coaster distances ``dist[i][j]`` [m]: the one-to-one pairing with
    the most place points in total. Mug i on coaster j counts ``coaster_share`` when ``on[i][j]`` (it stands on that
    coaster; ``on`` omitted: never), plus the rest times the distance part (1 up to ``full_dist``, falling linearly
    to 0 at ``zone``), and nothing from ``zone`` on, as the scorer counts a mug set down there. Of pairings with
    equal points the one with the smallest sum of distances, each capped at ``zone``, is used, then the first in
    index order. A mug outside every zone therefore never changes the pairing of the others."""
    n = len(dist)
    best, best_key = None, None
    for perm in itertools.permutations(range(n)):
        points = cost = 0.0
        for i, j in enumerate(perm):
            d = float(dist[i][j])
            cost += min(d, zone)
            if d < zone:
                ramp = min(1.0, (zone - d) / (zone - full_dist))
                points += coaster_share * bool(on is not None and on[i][j]) + (1.0 - coaster_share) * ramp
        if (best_key is None or points > best_key[0] + 1e-12
                or (points > best_key[0] - 1e-12 and cost < best_key[1] - 1e-12)):
            best, best_key = perm, (points, cost)
    return list(best)


def random_pool(ranges, n_mugs: int) -> tuple[str, ...]:
    """The models ``"random"`` draws from in episodes with ``n_mugs`` mugs and these layout ranges: every model with
    one mug; with several mugs the models that fit the ranges together (taken in the order of their reach, smallest
    first, while every pair still fits), in the registry's order."""
    pool: list[str] = []
    for name in sorted(mug_models.NAMES, key=lambda n: mug_models.get(n).reach):
        trial = pool + [name]
        other = max(mug_models.get(n).reach for n in trial)
        if all(not spacing_problems(ranges, mug_models.get(n).reach, n_mugs, base_reach=mug_models.get(n).low_reach,
                                    other_reach=other) for n in trial):
            pool = trial
    return tuple(n for n in mug_models.NAMES if n in pool)


class _Scene:
    """One compiled scene (the mug models fixed) with its data and indices."""

    def __init__(self, spec):
        self.spec = spec
        self.model = build_model(spec)
        self.data = mujoco.MjData(self.model)
        self.arms = {side: Arm(self.model, side) for side in ARMS}
        self.objects = Objects(self.model, spec)
        self.robot_geoms = sorted(self.arms["left"].geoms | self.arms["right"].geoms)
        self.robot_geom_array = np.array(self.robot_geoms, dtype=np.int64)
        self.appearance = appearance_mod.Appearance(self.model, spec.n_mugs)
        self.heights = torch.tensor([mug_models.get(n).height for n in self.objects.mug_model], dtype=torch.float32)


class GeniacEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, task: str = "table", cameras="all", appearance: bool | str = True, layout_ranges=None,
                 appearance_ranges=None, scoring: dict | None = None, episode_s: float | None = None,
                 render_mode: str | None = None, n_mugs: int = 1, pairing: str = "outcome",
                 score_over_mugs: str = "mean", mugs=None, belt_speed=None):
        """``episode_s``: episode length [s], by default 30 s per mug (``EPISODE_S``). ``pairing``: which coaster
        each mug is scored against (``PAIRINGS``). ``score_over_mugs``: how the mugs' scores make the episode score
        (``SCORE_OVER_MUGS``; "mean" keeps the episode score between 0 and 1.5). ``mugs``: the mug models (None, a
        model name, ``"random"``, or one entry per mug; see the module docstring). ``appearance``: what varies per
        episode: True or "mugs" the mug colours only, "all" also the light and the table sheet colour, False nothing
        (see ``geniac_sim.appearance``). ``belt_speed`` (circle only): the belt speed over time, signed [cm/s]: None
        (the layout's constant speed, 6 cm/s by default), a number, a list of (t [s], cm/s) knots,
        ``{"knots": [...], "interp": "linear" | "step"}`` or a callable f(t [s]) -> cm/s (see ``geniac_sim.belt``);
        ``set_belt_speed`` changes it between steps."""
        if pairing not in PAIRINGS:
            raise ValueError(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
        if score_over_mugs not in SCORE_OVER_MUGS:
            raise ValueError(f"score_over_mugs must be one of {tuple(SCORE_OVER_MUGS)}, got {score_over_mugs!r}")
        self.pairing = pairing
        self.score_over_mugs = score_over_mugs
        self.belt_speed = belt_speed
        self.task = make_task(task, layout_ranges, n_mugs, belt_speed=belt_speed)
        self.n_mugs = self.task.n_mugs
        self.mug_choice = mug_models.resolve(mugs, self.n_mugs)  # a model name or "random" per mug
        self.random_pool = random_pool(self.task.ranges, self.n_mugs)
        # the models each mug may have; every model is checked against the largest reach the other mugs may have
        possible = [self.random_pool if c == mug_models.RANDOM else (c,) for c in self.mug_choice]
        checked = set()
        for i, names in enumerate(possible):
            others = [mug_models.get(n).reach for j, ns in enumerate(possible) if j != i for n in ns]
            other = max(others) if others else None
            for name in names:
                if (name, other) in checked:
                    continue
                checked.add((name, other))
                mm = mug_models.get(name)
                problems = spacing_problems(self.task.ranges, mm.reach, self.n_mugs, base_reach=mm.low_reach,
                                            other_reach=other)
                if problems:
                    raise ValueError(f"layout ranges too tight for the mug model {name!r}: " + "; ".join(problems))
        self._scenes: dict[tuple[str, ...], _Scene] = {}
        self._renderers: dict = {}
        self.mug_models: tuple[str, ...] = ()
        self._use_models(tuple(mug_models.DEFAULT if c == mug_models.RANDOM else c for c in self.mug_choice))
        if cameras == "all":
            cameras = tuple(CAMERAS)
        self.cameras = tuple(cameras or ())
        for c in self.cameras:
            if c not in CAMERAS:
                raise ValueError(f"unknown camera {c!r}; cameras are {tuple(CAMERAS)}")
        self.appearance_mode = appearance_mod.mode_from(appearance)  # "mugs", "all" or None
        self.appearance_on = self.appearance_mode is not None
        self.appearance_ranges = appearance_mod.ranges_from(appearance_ranges)
        self.scoring = scoring_cfg(scoring, self.n_mugs)
        self.episode_s = EPISODE_S * self.n_mugs if episode_s is None else float(episode_s)
        self.max_steps = int(round(self.episode_s * CONTROL_HZ))
        self.render_mode = render_mode

        m = self.model
        self._res = {c: tuple(int(x) for x in m.cam_resolution[m.camera(CAMERAS[c]).id]) for c in CAMERAS}
        lo = np.concatenate([self.arms["left"].lo, self.arms["right"].lo, [0.0, 0.0]]).astype(np.float32)
        hi = np.concatenate([self.arms["left"].hi, self.arms["right"].hi, [1.0, 1.0]]).astype(np.float32)
        self.action_space = spaces.Box(lo, hi, dtype=np.float32)
        obs_spaces = {"state": spaces.Box(-np.inf, np.inf, (16,), dtype=np.float32)}
        if self.cameras:  # without cameras (fast runs for scripted demos) the observation has no "images"
            obs_spaces["images"] = spaces.Dict({c: spaces.Box(0, 255, (self._res[c][1], self._res[c][0], 3),
                                                              dtype=np.uint8) for c in self.cameras})
        self.depth_cameras = tuple(c for c in DEPTH_CAMERAS if c in self.cameras)
        if self.depth_cameras:
            obs_spaces["depth"] = spaces.Dict({c: spaces.Box(0, 65535, (self._res[c][1], self._res[c][0], 1),
                                                             dtype=np.uint16) for c in self.depth_cameras})
        self.observation_space = spaces.Dict(obs_spaces)
        self.scorer = EpisodeScorer(self.scoring, self.n_mugs, 1.0 / CONTROL_HZ, device="cpu")
        self._fromto = np.zeros(6)
        self.layout = None
        self.look = None
        self.steps = 0
        self.seed_used: int | None = None
        self._last_obs = None
        self._score = 0.0
        self._targets: list[int] = []
        # Called after every physics step (32 per control step) when set, e.g. to watch contacts in analysis tools or
        # in the scripted experts' trial runs. Stepping one physics step at a time gives the same result.
        self.substep_callback = None

    # ------------------------------------------------------------------------------------------------ mug models
    def _activate(self, sc: _Scene) -> None:
        self._scene = sc
        self.spec_scene = sc.spec
        self.model, self.data, self.arms, self.objects = sc.model, sc.data, sc.arms, sc.objects
        self.robot_geoms = sc.robot_geoms
        self._appearance = sc.appearance
        self.mug_models = tuple(sc.objects.mug_model)

    def _scene_for(self, names: tuple[str, ...]) -> _Scene:
        sc = self._scenes.get(names)
        if sc is None:
            sc = self._scenes[names] = _Scene(dataclasses.replace(self.task.scene_spec(), mugs=names))
        return sc

    def _use_models(self, names: tuple[str, ...]) -> None:
        """Switch to the compiled scene with these mug models (compiled on first use and kept). The renderers belong
        to one compiled model, so they are closed and made again on the next render."""
        if names == self.mug_models:
            return
        self.close()
        self._activate(self._scene_for(names))

    def _draw_models(self, rng: np.random.Generator) -> tuple[str, ...]:
        k = rng.integers(0, len(self.random_pool), size=self.n_mugs)
        return tuple(self.random_pool[int(k[i])] if c == mug_models.RANDOM else c
                     for i, c in enumerate(self.mug_choice))

    def spawn_clear(self, layout, clearance: float) -> bool:
        """Whether every mug and coaster of ``layout`` is at least ``clearance`` from the robot at its start pose
        (``robot_clearance``), with this episode's mug models and with the default model. Checking the default model
        too keeps the accepted layouts, and so the layout of each seed, the same for every model, unless a model
        reaches closer to the robot than the default one. Leaves this episode's scene with ``layout`` applied."""
        current = self._scene
        default = (mug_models.DEFAULT,) * self.n_mugs
        ok = True
        for sc in ([current] if self.mug_models == default else [self._scene_for(default), current]):
            self._activate(sc)
            self.task.reset(self, layout)
            if self.robot_clearance() < clearance:
                ok = False
                break
        self._activate(current)
        return ok

    # ------------------------------------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))
        self.seed_used = int(seed)
        # the third stream (the mug models) leaves the first two, and so the layout and the look, as they were
        layout_rng, look_rng, model_rng = (np.random.default_rng(s)
                                           for s in np.random.SeedSequence(self.seed_used).spawn(3))
        options = options or {}
        given = options.get("layout")
        if given is not None and getattr(given, "mug_models", None):
            names = mug_models.resolve(list(given.mug_models), self.n_mugs)
        else:
            names = self._draw_models(model_rng)
        self._use_models(names)
        self.layout = given or self.task.sample(layout_rng, self)
        self.layout.mug_models = list(self.mug_models)
        # The look goes into the model before the task's reset computes the scene: the light direction that is
        # rendered is derived from the model there. Applied afterwards, the first image of an episode would be lit
        # from the previous episode's direction.
        self.look = (appearance_mod.sample(look_rng, self.appearance_ranges, self.n_mugs, self.appearance_mode)
                     if self.appearance_on else None)
        self._appearance.apply(self.model, self.look)
        self.task.reset(self, self.layout)
        self.scorer.reset()
        self.steps = 0
        self._score = 0.0
        self._targets = self.mug_targets()
        obs = self._observe()
        info = self._info(initial=True)
        info["layout"] = self.layout.to_dict()
        info["appearance"] = appearance_mod.describe(self.look)
        return obs, info

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (16,):
            raise ValueError(f"action must have 16 values, got shape {np.shape(action)}")
        if not np.all(np.isfinite(a)):
            raise ValueError("action contains NaN or inf")
        a = np.clip(a, self.action_space.low, self.action_space.high)
        d = self.data
        left, right = self.arms["left"], self.arms["right"]
        d.ctrl[left.act] = a[0:7]
        d.ctrl[right.act] = a[7:14]
        d.ctrl[left.finger_act] = left.gripper_to_rad(a[14])
        d.ctrl[right.finger_act] = right.gripper_to_rad(a[15])
        plan = self.task.before_step(self, self.steps / CONTROL_HZ)
        if plan is None and self.substep_callback is None:
            mujoco.mj_step(self.model, d, nstep=SUBSTEPS)
        else:
            for k in range(SUBSTEPS):
                if plan is not None:
                    self.task.before_substep(self, plan, k)
                mujoco.mj_step(self.model, d)
                if self.substep_callback is not None:
                    self.substep_callback()
        self.steps += 1
        self._score_update(a)
        res = self.scorer.result()
        score = self.episode_score(res)
        reward = score - self._score
        self._score = score
        obs = self._observe()
        truncated = self.steps >= self.max_steps
        return obs, reward, False, truncated, self._info(res)

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        from .video import overview

        return overview(self)

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}

    # ------------------------------------------------------------------------------------------------ observation
    def state(self) -> np.ndarray:
        d = self.data
        left, right = self.arms["left"], self.arms["right"]
        return np.concatenate([d.qpos[left.qadr], d.qpos[right.qadr],
                               [left.rad_to_gripper(d.qpos[left.finger_qadr]),
                                right.rad_to_gripper(d.qpos[right.finger_qadr])]]).astype(np.float32)

    def render_camera(self, name: str) -> np.ndarray:
        """RGB image of one task camera at its native resolution."""
        w, h = self._res[name]
        r = self._renderers.get((w, h))
        if r is None:
            r = self._renderers[(w, h)] = mujoco.Renderer(self.model, h, w)
        r.update_scene(self.data, camera=CAMERAS[name])
        return r.render()

    def render_depth(self, name: str) -> np.ndarray:
        """Depth image of a task camera: uint16 (H, W, 1), distance along the optical axis in millimetres."""
        w, h = self._res[name]
        key = ("depth", w, h)
        r = self._renderers.get(key)
        if r is None:  # its own renderer: depth mode must not leak into the RGB renders of the same size
            prev = mujoco.get_mju_user_warning()
            mujoco.set_mju_user_warning(_without_clip_control_warning(prev))
            try:
                r = self._renderers[key] = mujoco.Renderer(self.model, h, w)
                r.enable_depth_rendering()
                r.update_scene(self.data, camera=CAMERAS[name])
                r.render()
            finally:
                mujoco.set_mju_user_warning(prev)
        r.update_scene(self.data, camera=CAMERAS[name])
        mm = np.rint(r.render() * 1000.0)
        return np.clip(mm, 0, 65535).astype(np.uint16)[:, :, None]

    def render_free(self, eye, target, width: int = 960, height: int = 540) -> np.ndarray:
        """RGB image from a free camera (for videos; never part of the observation)."""
        key = ("free", width, height)
        r = self._renderers.get(key)
        if r is None:
            r = self._renderers[key] = mujoco.Renderer(self.model, height, width)
        r.update_scene(self.data, camera=look_at_camera(eye, target))
        return r.render()

    def _observe(self) -> dict:
        obs = {"state": self.state()}
        if self.cameras:
            obs["images"] = {c: self.render_camera(c) for c in self.cameras}
        if self.depth_cameras:
            obs["depth"] = {c: self.render_depth(c) for c in self.depth_cameras}
        self._last_obs = obs
        return obs

    # ------------------------------------------------------------------------------------------------ scoring
    def episode_score(self, res: dict) -> float:
        """The episode score from the scorer's result: the mugs' scores combined by ``score_over_mugs``."""
        return float(SCORE_OVER_MUGS[self.score_over_mugs](res["score"].numpy().astype(np.float64)))

    def _score_update(self, a: np.ndarray) -> None:
        n = self.n_mugs
        targets, on_pairs = self._pairing()
        self._targets = targets
        mp, mq, lin, ang, cp, cq, on, bottom, reach, grasp = [], [], [], [], [], [], [], [], [], []
        for i in range(n):
            p, q = self.mug_pose(i)
            v, w = self.mug_velocity(i)
            c, cqi = self.coaster_pose(targets[i])
            mp.append(p), mq.append(q), lin.append(v), ang.append(w), cp.append(c), cq.append(cqi)
            if on_pairs is not None:
                on.append(bool(on_pairs[i][targets[i]]))
            else:  # only a mug near its coaster can be set down; farther away the flag does not count
                near = math.hypot(p[0] - c[0], p[1] - c[1]) < self.scoring.place_zero_dist + 0.01
                on.append(near and self.on_coaster(i, targets[i]))
            bottom.append(self.mug_lowest_z(i))
            reach.append(self.fingertip_reached(i))
            grasp.append(self.grasp_contact(i))
        t = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))  # noqa: E731
        b = lambda v: torch.tensor(v, dtype=torch.bool)  # noqa: E731
        self.scorer.update(mug_pos_w=t(mp), mug_quat_w=t(mq), mug_lin_vel_w=t(lin), mug_ang_vel_w=t(ang),
                           coaster_pos_w=t(cp), coaster_quat_w=t(cq), table_z=self.task.surface_z,
                           on_coaster=b(on), reached=b(reach), grasp_contact=b(grasp),
                           action=t(np.tile(a, (n, 1))), mug_height=self._scene.heights, mug_bottom_z=t(bottom))

    def mug_targets(self) -> list[int]:
        """Coaster index each mug is scored against at this step. With ``pairing="outcome"`` (the default) any mug
        may go on any coaster, one mug per coaster: the pairing with the most place points (``pair_by_outcome``),
        from whether each mug stands on each coaster (``on_coaster``) and the distance the scorer uses, from the
        centre of the mug's base (its origin) to the coaster origin in the horizontal plane. A mug whose centre is
        outside the height range of a placement (the scorer's range above the coaster top, for that mug's height),
        or that has fallen over (tilted ``place_max_tilt_deg`` or more), counts as outside the coaster's zone, so a
        mug carried over a coaster or lying next to it does not take it from the mug standing on it."""
        return self._pairing()[0]

    def _pairing(self) -> tuple[list[int], np.ndarray | None]:
        """``mug_targets`` and, with the outcome pairing of several mugs, ``on[i][j]``: mug i stands on coaster j
        (computed for the pairs within the zone, False for the others); None otherwise."""
        n = self.n_mugs
        if n == 1 or self.pairing == "fixed":
            return list(self.layout.targets), None
        cfg = self.scoring
        dist = np.zeros((n, n))
        for i in range(n):
            height = mug_models.get(self.mug_models[i]).height
            h = 0.5 * height
            limit = place_height_limit(cfg, height)
            p, q = self.mug_pose(i)
            _, x, y, _ = q / np.linalg.norm(q)
            axis_z = 1.0 - 2.0 * (x * x + y * y)  # vertical component of the mug's body axis
            cz = p[2] + h * axis_z
            fallen = math.degrees(math.acos(min(1.0, max(-1.0, axis_z)))) >= cfg.place_max_tilt_deg
            for j in range(n):
                c, _ = self.coaster_pose(j)
                above = cz - (c[2] + cfg.coaster_thickness)
                if not fallen and -PLACE_PENETRATION_TOL_M <= above <= limit:  # the base centre's distance
                    dist[i, j] = math.hypot(p[0] - c[0], p[1] - c[1])
                else:
                    dist[i, j] = math.inf
        on = np.zeros((n, n), dtype=bool)
        for i, j in zip(*np.nonzero(dist < cfg.place_zero_dist), strict=True):
            on[i, j] = self.on_coaster(int(i), int(j))
        return pair_by_outcome(dist, cfg.place_zero_dist, on, cfg.place_full_dist, cfg.place_coaster_share), on

    def fingertip_reached(self, i: int) -> bool:
        """True when a fingertip pad of either gripper is within ``reach_dist`` of mug i."""
        m, d = self.model, self.data
        dist = self.scoring.reach_dist
        mug_pos = d.xpos[self.objects.mug_body[i]]
        for arm in self.arms.values():
            for pad in arm.pads:
                if np.linalg.norm(d.geom_xpos[pad] - mug_pos) > 0.25:
                    continue
                for g in self._geoms_near(pad, i, dist):
                    if mujoco.mj_geomDistance(m, d, pad, g, dist, self._fromto) < dist:
                        return True
        return False

    def mug_lowest_z(self, i: int) -> float:
        """World height of the lowest point of mug i's collision shape (for the lift). Uses the positions of the last
        physics step (after ``set_mug_pose`` call ``mujoco.mj_forward`` first)."""
        pts, owner = self.objects.mug_points[i]
        d = self.data
        z = d.geom_xpos[owner, 2] + np.einsum("pk,pk->p", d.geom_xmat[owner, 6:9], pts)
        return float(z.min())

    def on_coaster(self, i: int, j: int) -> bool:
        """True when mug i touches coaster j and touches nothing else except possibly the robot (the arms and
        grippers) and other mugs: not the table, a pallet of the belt or another coaster. Touching: in contact, or
        closer than ``TOUCH_MARGIN_M``. Uses the positions of the last physics step (after ``set_mug_pose`` call
        ``mujoco.mj_forward`` first)."""
        if not self._touches(i, self.objects.coaster_geom_array[j]):
            return False
        others = np.ones(self.model.ngeom, dtype=bool)
        others[self._scene.robot_geom_array] = False
        for mug in self.objects.mug_geom_array:  # its own pieces, and other mugs: a mug beside it does not count
            others[mug] = False
        others[self.objects.coaster_geom_array[j]] = False
        return not self._touches(i, np.flatnonzero(others))

    def _touches(self, i: int, geoms: np.ndarray) -> bool:
        """Whether mug i touches any of ``geoms``: a geom that can collide with a piece of the mug (contype and
        conaffinity) is closer to it than ``TOUCH_MARGIN_M`` (the distance is negative when they penetrate). Only
        pairs that can come that close are measured: the piece's bounding sphere against the geom's bounding box
        (for a plane, its half-space) is a lower bound of their distance."""
        m, d = self.model, self.data
        mug = self.objects.mug_geom_array[i]
        geoms = np.asarray(geoms, dtype=np.int64)
        if len(geoms) == 0:
            return False
        can_collide = (((m.geom_contype[geoms][:, None] & m.geom_conaffinity[mug][None, :]) != 0)
                       | ((m.geom_conaffinity[geoms][:, None] & m.geom_contype[mug][None, :]) != 0))
        # Centres of the mug's pieces in the frame of each geom (geom_xmat maps geom to world).
        rel = d.geom_xpos[mug][None, :, :] - d.geom_xpos[geoms][:, None, :]
        local = np.einsum("gji,gpj->gpi", d.geom_xmat[geoms].reshape(-1, 3, 3), rel)
        aabb = m.geom_aabb[geoms]  # centre and half-sizes of each geom's bounding box, in its frame
        outside = np.maximum(np.abs(local - aabb[:, None, :3]) - aabb[:, None, 3:], 0.0)
        gap = np.linalg.norm(outside, axis=2)
        plane = m.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_PLANE
        gap[plane] = local[plane, :, 2]
        near = can_collide & (gap - m.geom_rbound[mug][None, :] < TOUCH_MARGIN_M)
        for a, b in zip(*np.nonzero(near), strict=True):
            if mujoco.mj_geomDistance(m, d, int(geoms[a]), int(mug[b]), TOUCH_MARGIN_M, self._fromto) < TOUCH_MARGIN_M:
                return True
        return False

    def _geoms_near(self, g0: int, i: int, dist: float) -> np.ndarray:
        """The collision geoms of mug i whose bounding spheres come within ``dist`` of the bounding sphere of geom
        ``g0``; the others are farther than ``dist`` from it (a mug model may have a hundred or more pieces)."""
        m, d = self.model, self.data
        gs = self.objects.mug_geom_array[i]
        gap = np.linalg.norm(d.geom_xpos[gs] - d.geom_xpos[g0], axis=1) - m.geom_rbound[gs] - m.geom_rbound[g0]
        return gs[gap < dist]

    def grasp_contact(self, i: int) -> bool:
        """True when both fingers of one gripper touch mug i."""
        d = self.data
        mug_set = set(self.objects.mug_geoms[i])
        touched = {(side, k): False for side in self.arms for k in (0, 1)}
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 in mug_set:
                other = c.geom2
            elif c.geom2 in mug_set:
                other = c.geom1
            else:
                continue
            for side, arm in self.arms.items():
                for k, finger in enumerate(arm.fingers):
                    if other in finger:
                        touched[(side, k)] = True
        return any(touched[(side, 0)] and touched[(side, 1)] for side in self.arms)

    def gripper_clear(self, i: int) -> bool:
        """True when no robot part touches mug i (no contact between a robot geom and the mug). For analysis only: the
        scorer does not use it (a mug touched lightly by the robot still counts as set down, see ``grasp_contact``)."""
        d = self.data
        mug_geoms = self.objects.mug_geoms[i]
        mug_set = set(mug_geoms)
        robot = set(self.robot_geoms)
        for k in range(d.ncon):
            c = d.contact[k]
            if (c.geom1 in mug_set and c.geom2 in robot) or (c.geom2 in mug_set and c.geom1 in robot):
                return False
        return True

    def _info(self, res=None, initial: bool = False) -> dict:
        if res is None:
            res = self.scorer.result()
        val = lambda x: None if x != x else float(x)  # noqa: E731  NaN -> None
        mugs = [{"reached": bool(res["reached"][i]), "grasped": bool(res["grasped"][i]),
                 "lifted": bool(res["lifted"][i]), "placed": bool(res["placed"][i]),
                 "on_coaster": bool(res["on_coaster"][i]),
                 "place_frac": float(res["place_frac"][i]), "place_dist": val(float(res["place_dist"][i])),
                 "upright": bool(res["upright"][i]), "handle_frac": float(res["handle_frac"][i]),
                 "handle_error_deg": val(float(res["handle_error_deg"][i])), "time_frac": float(res["time_frac"][i]),
                 "all_stages": bool(res["all_stages"][i]), "score": float(res["score"][i]),
                 "time_to_place_s": val(float(res["time_to_place_s"][i]))} for i in range(self.n_mugs)]
        if self.n_mugs == 1:
            top = {k: mugs[0][k] for k in mugs[0] if k != "score"}
        else:  # episode values: a stage counts when every mug has it; fractions are means; distances the worst mug's
            top = {}
            for k in mugs[0]:
                vals = [mg[k] for mg in mugs]
                if k == "score":
                    continue
                if isinstance(vals[0], bool):
                    top[k] = all(vals)
                elif k in ("place_frac", "handle_frac", "time_frac"):
                    top[k] = float(np.mean(vals))
                else:  # place_dist, handle_error_deg, time_to_place_s: None until every mug has a value
                    top[k] = None if any(v is None for v in vals) else max(vals)
        for mg, j, name in zip(mugs, self._targets, self.mug_models):
            mg["coaster"] = int(j)
            mg["model"] = name
        info = {"score": self.episode_score(res), **top,
                "mugs": mugs, "mean_sq_jerk": val(float(res["mean_sq_jerk"][0])), "step": self.steps,
                "time_s": self.steps / CONTROL_HZ, "seed": self.seed_used, "task": self.task.name,
                "n_mugs": self.n_mugs, "mug_models": list(self.mug_models)}
        return info

    # ------------------------------------------------------------------------------------------------ privileged
    # Simulator state for scripted experts, training (e.g. RL rewards) and analysis. Not available to a policy at
    # evaluation.
    def mug_pose(self, i: int = 0):
        a = self.objects.mug_qadr[i]
        q = self.data.qpos
        return q[a:a + 3].copy(), q[a + 3:a + 7].copy()

    def set_mug_pose(self, i: int, pos, quat) -> None:
        a, v = self.objects.mug_qadr[i], self.objects.mug_dadr[i]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat
        self.data.qvel[v:v + 6] = 0.0

    def mug_velocity(self, i: int = 0):
        """Linear and angular velocity of mug i in the world frame."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.objects.mug_body[i], v, 0)
        return v[3:].copy(), v[:3].copy()

    def coaster_pose(self, j: int = 0):
        k = self.objects.coaster_mocap[j]
        return self.data.mocap_pos[k].copy(), self.data.mocap_quat[k].copy()

    def set_coaster_pose(self, j: int, pos, quat) -> None:
        k = self.objects.coaster_mocap[j]
        self.data.mocap_pos[k] = pos
        self.data.mocap_quat[k] = quat

    def grasp_pose(self, side: str):
        s = self.arms[side].site
        return self.data.site_xpos[s].copy(), mat_to_quat(self.data.site_xmat[s])

    def robot_clearance(self) -> float:
        """Smallest distance between the robot and any mug or coaster in the current state [m] (up to 5 cm)."""
        m, d = self.model, self.data
        objs = [g for gs in self.objects.mug_geoms + self.objects.coaster_geoms for g in gs]
        best = 0.05
        for g1 in self.robot_geoms:
            for g2 in objs:
                if np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2]) > 0.35:
                    continue
                best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, 0.05, self._fromto))
        return best

    def privileged(self) -> dict:
        """The elapsed time ``time_s``; for every mug its position ``pos`` (centre of its bottom face) and orientation
        ``quat`` (w, x, y, z), linear velocity ``lin_vel`` [m/s], angular velocity ``ang_vel`` [rad/s] and its
        ``model`` (``mug_models``); for every coaster its ``pos`` and ``quat``; all in the world frame. On the circular
        belt also ``belt``: the current belt speed ``speed_cm_s`` (signed; the speed from this step on) and its travel
        since the start ``travel_m``."""
        out = {"time_s": self.steps / CONTROL_HZ, "mugs": [], "coasters": []}
        for i in range(self.n_mugs):
            p, q = self.mug_pose(i)
            v, w = self.mug_velocity(i)
            out["mugs"].append({"pos": p, "quat": q, "lin_vel": v, "ang_vel": w, "model": self.mug_models[i]})
        for j in range(len(self.objects.coaster_body)):
            p, q = self.coaster_pose(j)
            out["coasters"].append({"pos": p, "quat": q})
        if self.task.name == "circle":
            t = self.steps / CONTROL_HZ
            belt = self.task.belt
            out["belt"] = {"speed_cm_s": belt.speed(t) * 100.0, "travel_m": float(belt.travel(t))}
        return out

    # ------------------------------------------------------------------------------------------------ belt
    def set_belt_speed(self, cm_s: float) -> None:
        """Circular belt: run the belt at ``cm_s`` [cm/s, signed] from the current step on, until the next call (the
        ``belt_speed`` profile no longer applies in this episode; ``reset`` restores it). Call it between steps,
        e.g. every step for closed-loop control. The travel so far is kept, so the mugs' pallets do not jump."""
        if self.task.name != "circle":
            raise ValueError("set_belt_speed applies to the circle task only")
        if self.layout is None:
            raise RuntimeError("call reset() before set_belt_speed()")
        self.task.belt.set_speed(self.steps / CONTROL_HZ, float(cm_s) / 100.0)


def make_env(task: str = "table", **kwargs) -> GeniacEnv:
    """The environment without Gymnasium's wrappers (same as ``gym.make(...).unwrapped``)."""
    return GeniacEnv(task=task, **kwargs)


__all__ = ["GeniacEnv", "make_env", "scoring_cfg", "random_pool", "EPISODE_S"]
