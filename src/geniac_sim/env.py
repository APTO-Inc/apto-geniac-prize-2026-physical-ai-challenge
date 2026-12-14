"""Gymnasium environment of the task: OpenArm v2 Cell, both arms, 30 Hz, 30 s episodes.

    import gymnasium as gym
    import geniac_sim  # registers the environments

    env = gym.make("geniac/Table-v0")            # or "geniac/Circle-v0"
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step(action)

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
The episode always runs to its end (``truncated`` after 30 s); ``terminated`` is never set, because a mug that is
placed can still be knocked off later and the score is the one at the last step.

``info``: ``score`` and the stage results (``reached``, ``grasped``, ``lifted``, ``placed``, ``place_frac``,
``place_dist``, ``upright``,
``handle_frac``, ``handle_error_deg``, ``time_frac``, ``all_stages``, ``time_to_place_s``) of the scorer,
``mean_sq_jerk``, per-mug results under ``mugs``, and ``step``, ``time_s``, ``seed`` and ``task``; after ``reset``
also the ``layout`` and the ``appearance`` of the episode. These are for training and analysis: a policy is
evaluated on the observation only.
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium import spaces

from . import appearance as appearance_mod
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
from .scoring import EpisodeScorer, ScoringCfg
from .tasks import make_task

EPISODE_S = 30.0
PAD_CLEAR_M = 0.03  # a gripper counts as released when its fingertip pads are this far from the mug
OVERVIEW_EYE = {"table": ((0.82, 0.0, 1.74), (0.38, 0.0, 1.0)), "circle": ((0.82, 0.0, 1.74), (0.38, 0.0, 1.0))}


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


def scoring_cfg(overrides: dict | None = None) -> ScoringCfg:
    """The scorer's configuration: v0.1 weights and thresholds, with optional overrides (e.g. ``{"w_lift": ...}``).
    Mug height and coaster thickness are fixed by the objects."""
    kw = dict(mug_height=MUG_HEIGHT, coaster_thickness=COASTER_THICKNESS)
    kw.update(overrides or {})
    return ScoringCfg(**kw)


class GeniacEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, task: str = "table", cameras="all", appearance: bool = True, layout_ranges=None,
                 appearance_ranges=None, scoring: dict | None = None, episode_s: float = EPISODE_S,
                 render_mode: str | None = None):
        self.task = make_task(task, layout_ranges)
        self.spec_scene = self.task.scene_spec()
        self.model = build_model(self.spec_scene)
        self.data = mujoco.MjData(self.model)
        self.arms = {side: Arm(self.model, side) for side in ARMS}
        self.objects = Objects(self.model, self.spec_scene)
        self.n_mugs = self.spec_scene.n_mugs
        self.robot_geoms = sorted(self.arms["left"].geoms | self.arms["right"].geoms)
        if cameras == "all":
            cameras = tuple(CAMERAS)
        self.cameras = tuple(cameras or ())
        for c in self.cameras:
            if c not in CAMERAS:
                raise ValueError(f"unknown camera {c!r}; cameras are {tuple(CAMERAS)}")
        self.appearance_on = bool(appearance)
        self.appearance_ranges = appearance_mod.ranges_from(appearance_ranges)
        self._appearance = appearance_mod.Appearance(self.model)
        self.scoring = scoring_cfg(scoring)
        self.max_steps = int(round(episode_s * CONTROL_HZ))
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
        self._renderers: dict = {}
        self.scorer = EpisodeScorer(self.scoring, self.n_mugs, 1.0 / CONTROL_HZ, device="cpu")
        self._fromto = np.zeros(6)
        self.layout = None
        self.look = None
        self.steps = 0
        self.seed_used: int | None = None
        self._last_obs = None
        self._score = 0.0

    # ------------------------------------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))
        self.seed_used = int(seed)
        layout_rng, look_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(self.seed_used).spawn(2))
        options = options or {}
        self.layout = options.get("layout") or self.task.sample(layout_rng, self)
        self.task.reset(self, self.layout)
        self.look = appearance_mod.sample(look_rng, self.appearance_ranges) if self.appearance_on else None
        self._appearance.apply(self.model, self.look)
        self.scorer.reset()
        self.steps = 0
        self._score = 0.0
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
        if plan is None:
            mujoco.mj_step(self.model, d, nstep=SUBSTEPS)
        else:
            for k in range(SUBSTEPS):
                self.task.before_substep(self, plan, k)
                mujoco.mj_step(self.model, d)
        self.steps += 1
        self._score_update(a)
        res = self.scorer.result()
        score = float(res["score"].mean())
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
    def _score_update(self, a: np.ndarray) -> None:
        n = self.n_mugs
        mp, mq, lin, ang, cp, cq, clear, reach, grasp = [], [], [], [], [], [], [], [], []
        for i in range(n):
            p, q = self.mug_pose(i)
            v, w = self.mug_velocity(i)
            c, cqi = self.coaster_pose(self.layout.targets[i])
            mp.append(p), mq.append(q), lin.append(v), ang.append(w), cp.append(c), cq.append(cqi)
            clear.append(self.gripper_clear(i))
            reach.append(self.fingertip_reached(i))
            grasp.append(self.grasp_contact(i))
        t = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))  # noqa: E731
        b = lambda v: torch.tensor(v, dtype=torch.bool)  # noqa: E731
        self.scorer.update(mug_pos_w=t(mp), mug_quat_w=t(mq), mug_lin_vel_w=t(lin), mug_ang_vel_w=t(ang),
                           coaster_pos_w=t(cp), coaster_quat_w=t(cq), table_z=self.task.surface_z,
                           gripper_clear=b(clear), reached=b(reach), grasp_contact=b(grasp),
                           action=t(np.tile(a, (n, 1))))

    def fingertip_reached(self, i: int) -> bool:
        """True when a fingertip pad of either gripper is within ``reach_dist`` of mug i."""
        m, d = self.model, self.data
        dist = self.scoring.reach_dist
        mug_pos = d.xpos[self.objects.mug_body[i]]
        for arm in self.arms.values():
            for pad in arm.pads:
                if np.linalg.norm(d.geom_xpos[pad] - mug_pos) > 0.25:
                    continue
                for g in self.objects.mug_geoms[i]:
                    if mujoco.mj_geomDistance(m, d, pad, g, dist, self._fromto) < dist:
                        return True
        return False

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
        """True when no robot part touches mug i and every fingertip pad is at least 3 cm from it."""
        m, d = self.model, self.data
        mug_geoms = self.objects.mug_geoms[i]
        mug_set = set(mug_geoms)
        robot = set(self.robot_geoms)
        for k in range(d.ncon):
            c = d.contact[k]
            if (c.geom1 in mug_set and c.geom2 in robot) or (c.geom2 in mug_set and c.geom1 in robot):
                return False
        mug_pos = d.xpos[self.objects.mug_body[i]]
        for arm in self.arms.values():
            for pad in arm.pads:
                if np.linalg.norm(d.geom_xpos[pad] - mug_pos) > 0.25:
                    continue
                for g in mug_geoms:
                    if mujoco.mj_geomDistance(m, d, pad, g, PAD_CLEAR_M, self._fromto) < PAD_CLEAR_M:
                        return False
        return True

    def _info(self, res=None, initial: bool = False) -> dict:
        if res is None:
            res = self.scorer.result()
        val = lambda x: None if x != x else float(x)  # noqa: E731  NaN -> None
        mugs = [{"reached": bool(res["reached"][i]), "grasped": bool(res["grasped"][i]),
                 "lifted": bool(res["lifted"][i]), "placed": bool(res["placed"][i]),
                 "place_frac": float(res["place_frac"][i]), "place_dist": val(float(res["place_dist"][i])),
                 "upright": bool(res["upright"][i]), "handle_frac": float(res["handle_frac"][i]),
                 "handle_error_deg": val(float(res["handle_error_deg"][i])), "time_frac": float(res["time_frac"][i]),
                 "all_stages": bool(res["all_stages"][i]), "score": float(res["score"][i]),
                 "time_to_place_s": val(float(res["time_to_place_s"][i]))} for i in range(self.n_mugs)]
        info = {"score": float(res["score"].mean()), **{k: mugs[0][k] for k in mugs[0] if k != "score"},
                "mugs": mugs, "mean_sq_jerk": val(float(res["mean_sq_jerk"][0])), "step": self.steps,
                "time_s": self.steps / CONTROL_HZ, "seed": self.seed_used, "task": self.task.name}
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
        """Object poses and velocities (world frame) and the elapsed time."""
        out = {"time_s": self.steps / CONTROL_HZ, "mugs": [], "coasters": []}
        for i in range(self.n_mugs):
            p, q = self.mug_pose(i)
            v, w = self.mug_velocity(i)
            out["mugs"].append({"pos": p, "quat": q, "lin_vel": v, "ang_vel": w})
        for j in range(len(self.objects.coaster_body)):
            p, q = self.coaster_pose(j)
            out["coasters"].append({"pos": p, "quat": q})
        return out


def make_env(task: str = "table", **kwargs) -> GeniacEnv:
    """The environment without Gymnasium's wrappers (same as ``gym.make(...).unwrapped``)."""
    return GeniacEnv(task=task, **kwargs)


__all__ = ["GeniacEnv", "make_env", "scoring_cfg", "EPISODE_S"]
