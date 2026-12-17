"""Episode scorer for the mug-on-coaster task.

Task: pick up the mug and place it upright on the coaster, with the handle
pointing at the coaster's direction mark.

The scorer depends only on the trajectory it is fed. It imports only PyTorch
and the standard library, draws no random numbers and reads no simulator
state, so the same trajectory always gets the same score. The environment
calls ``EpisodeScorer.update`` once per control step and
``EpisodeScorer.result`` after every step (the reward is the change of the
score); the episode's score is the result after its last step.

Conventions
-----------
* Tensors are batched over N rows (the environment uses one row per mug),
  float32, on the caller's device.
* World frame with Z up. Metres, seconds. Quaternions are (w, x, y, z).
* Mug frame: origin at the centre of the bottom face, body axis along local
  +Z, handle along local +X. The "mug centre" is the point ``mug_height / 2``
  up the body axis from the origin. Each row may have its own mug height (the
  ``mug_height`` argument of ``EpisodeScorer.update``; ``cfg.mug_height`` for
  every row if it is not given).
* Coaster frame: origin at the centre of the bottom face, direction mark along
  local +X. Its top face is ``coaster_thickness`` above the origin.

Score
-----
::

    score = w_reach * reached + w_grasp * grasped + w_lift * lifted
            + place_frac * (w_place + w_upright * upright + w_handle * handle_frac + w_time * time_frac)

With the default weights the base stages (reach, grasp, lift, place, upright) add up to 1 and the two bonuses
(handle direction, time) to 0.5, so a score is between 0 and 1.5 (x100 for points).

0. Reach and grasp. ``reached`` and ``grasp_contact`` come from the caller on every step: a fingertip pad of
   either gripper within ``reach_dist`` of the mug, and both fingers of one gripper touching the mug. Reach is
   earned on the first such step, grasp once the contact has held for ``grasp_hold_s``. Both are kept for the
   rest of the episode.
1. Lift. The mug origin stays at least ``lift_height`` above the table for
   ``lift_hold_s`` without interruption. Once earned, it is kept for the rest
   of the episode.
2. Place. Judged by the outcome only: it does not need the lift (a mug pushed or slid onto the coaster counts).
   The mug is settled when all of the following are true on every step for
   ``place_hold_s`` without interruption, up to and including the latest step:

   * the mug centre is horizontally closer than ``place_zero_dist`` to the
     coaster origin;
   * the mug centre is between 0 and ``place_max_center_height`` above the
     coaster top (2 mm below 0 is tolerated for contact penetration). The limit
     is for a mug of ``cfg.mug_height``; for a row with another height it moves
     with the upright mug's centre, by half the height difference, so every
     mug has the same margin above its upright centre (``place_height_limit``);
   * the mug is at rest: speed at most ``rest_lin_vel`` and angular speed at
     most ``rest_ang_vel``;
   * ``gripper_clear`` is true: no robot part touches the mug and every
     fingertip pad is at least 3 cm from it.

   ``place_frac`` is 0 unless the mug is settled. It is 1 when the horizontal distance at the latest step is at
   most ``place_full_dist`` (1 cm) and falls linearly to 0 at ``place_zero_dist`` (6 cm), which is also the
   horizontal limit of the settled condition above. ``placed`` (full placement) means ``place_frac`` is 1.
   Upright, handle and time are scaled by ``place_frac``: a mug set down off the centre earns the same fraction of
   them.

   Place is not kept. A mug that is moved or knocked away afterwards
   loses it, together with upright, handle and time.
3. Upright. Needs a settled mug. The mug body axis is tilted less than
   ``upright_tilt_deg`` from vertical.
4. Handle. Needs a settled, upright mug. The error is the unsigned angle between
   the handle direction and the direction mark, both projected on the
   horizontal plane. ``handle_frac`` is 1 up to ``handle_full_deg`` and falls
   linearly to 0 at ``handle_zero_deg``.
5. Time. Needs a settled mug. ``time_frac`` is 1 when ``time_to_place_s`` is at most ``time_full_s`` and falls linearly
   to 0 at ``time_zero_s``.

Hold times are counted in whole control steps: a condition has held for T
seconds once it was true on n consecutive steps with ``n * dt >= T - 1e-6``.

Tie-breakers (reported, not part of the score)
----------------------------------------------
* ``time_to_place_s`` (also the input of the time bonus): the elapsed episode time (number of steps so far times
  ``dt``) at which the current uninterrupted place interval first reached
  ``place_hold_s``.
* ``mean_sq_jerk``: the mean, over time and action dimensions, of the squared
  jerk of the commanded joint targets, where the jerk is their third finite
  difference divided by ``dt ** 3``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

# Tolerance on hold times, so that a hold of exactly the required length passes for any dt.
TIME_EPS_S = 1.0e-6

# How far below the coaster top the mug centre may be and still count as on the coaster.
PLACE_PENETRATION_TOL_M = 0.002


@dataclass(frozen=True)
class ScoringCfg:
    """Thresholds and weights of the score. Metres, seconds, degrees unless noted."""

    # Reach and grasp
    reach_dist: float = 0.02  # fingertip pad to mug surface [m]; used by the caller that computes ``reached``
    grasp_hold_s: float = 0.5

    # Lift
    lift_height: float = 0.05
    lift_hold_s: float = 1.0

    # Place
    place_full_dist: float = 0.01  # full place credit up to this horizontal distance [m]
    place_zero_dist: float = 0.06  # no place credit from this horizontal distance [m]; also the settled limit
    place_hold_s: float = 1.0
    rest_lin_vel: float = 0.01  # m/s
    rest_ang_vel: float = 0.10  # rad/s
    place_max_center_height: float = 0.06  # for a mug of mug_height (upright on the coaster at mug_height / 2)

    # Upright and handle
    upright_tilt_deg: float = 15.0
    handle_full_deg: float = 10.0
    handle_zero_deg: float = 45.0

    # Time bonus
    time_full_s: float = 10.0
    time_zero_s: float = 30.0

    # Object dimensions
    mug_height: float = 0.105  # the default mug model's (scene.MUG_HEIGHT); rows may give their own heights
    coaster_thickness: float = 0.005

    # Weights: base stages (sum 1) and bonuses (handle direction, time)
    w_reach: float = 0.15
    w_grasp: float = 0.25
    w_lift: float = 0.10
    w_place: float = 0.40
    w_upright: float = 0.10
    w_handle: float = 0.25
    w_time: float = 0.25

    @property
    def max_score(self) -> float:
        return self.w_reach + self.w_grasp + self.w_lift + self.w_place + self.w_upright + self.w_handle + self.w_time

    def __post_init__(self) -> None:
        weights = (self.w_reach, self.w_grasp, self.w_lift, self.w_place, self.w_upright, self.w_handle, self.w_time)
        _require(all(w >= 0.0 for w in weights), "weights must not be negative")
        _require(self.reach_dist > 0.0, "reach_dist must be positive")
        _require(
            self.grasp_hold_s >= 0.0 and self.lift_hold_s >= 0.0 and self.place_hold_s >= 0.0,
            "hold times must not be negative",
        )
        _require(0.0 <= self.time_full_s < self.time_zero_s, "need 0 <= time_full_s < time_zero_s")
        _require(self.rest_lin_vel >= 0.0 and self.rest_ang_vel >= 0.0, "rest velocities must not be negative")
        _require(self.mug_height > 0.0, "mug_height must be positive")
        _require(0.0 <= self.place_full_dist < self.place_zero_dist, "need 0 <= place_full_dist < place_zero_dist")
        _require(
            0.0 <= self.coaster_thickness < self.lift_height,
            "lift_height must exceed coaster_thickness, or a mug resting on the coaster would count as lifted",
        )
        _require(
            0.5 * self.mug_height <= self.place_max_center_height,
            "place_max_center_height must be at least mug_height / 2, or an upright mug could not be placed",
        )
        _require(0.0 < self.upright_tilt_deg <= 90.0, "upright_tilt_deg must be in (0, 90]")
        _require(
            0.0 <= self.handle_full_deg < self.handle_zero_deg <= 180.0,
            "need 0 <= handle_full_deg < handle_zero_deg <= 180",
        )


# --------------------------------------------------------------------------- #
# Geometry helpers. Each works on any batch shape (...,).
# --------------------------------------------------------------------------- #


def quat_x_axis(quat: torch.Tensor) -> torch.Tensor:
    """World direction (..., 3) of the local +X axis of a frame with orientation ``quat`` (..., 4)."""
    w, x, y, z = _unit(quat).unbind(dim=-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)


def quat_z_axis(quat: torch.Tensor) -> torch.Tensor:
    """World direction (..., 3) of the local +Z axis of a frame with orientation ``quat`` (..., 4)."""
    w, x, y, z = _unit(quat).unbind(dim=-1)
    return torch.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1)


def tilt_deg(quat: torch.Tensor) -> torch.Tensor:
    """Angle in degrees, in [0, 180], between a frame's +Z axis and world +Z."""
    z_axis = quat_z_axis(quat)
    horizontal = torch.linalg.vector_norm(z_axis[..., :2], dim=-1)
    return torch.rad2deg(torch.atan2(horizontal, z_axis[..., 2]))


def heading_deg(quat: torch.Tensor) -> torch.Tensor:
    """Direction in degrees of a frame's +X axis projected on the horizontal plane.

    0 is world +X and 90 is world +Y. The value is meaningless when the +X axis
    is vertical; the scorer only uses it for an upright mug and a flat coaster.
    """
    x_axis = quat_x_axis(quat)
    return torch.rad2deg(torch.atan2(x_axis[..., 1], x_axis[..., 0]))


def wrap_to_180(angle_deg: torch.Tensor) -> torch.Tensor:
    """Wrap an angle in degrees to [-180, 180)."""
    wrapped = torch.remainder(angle_deg + 180.0, 360.0) - 180.0
    # Rounding can turn an input slightly below -180 into exactly +180; fold it back.
    return torch.where(wrapped >= 180.0, wrapped - 360.0, wrapped)


def horizontal_direction_error_deg(quat_a: torch.Tensor, quat_b: torch.Tensor) -> torch.Tensor:
    """Signed angle in degrees, in [-180, 180), from frame b's +X axis to frame a's +X axis.

    Both axes are projected on the horizontal plane. Positive means a is turned
    counter-clockwise from b when seen from above.
    """
    return wrap_to_180(heading_deg(quat_a) - heading_deg(quat_b))


def place_fraction(dist: torch.Tensor, full_dist: float, zero_dist: float) -> torch.Tensor:
    """Share of the place weight earned for a horizontal mug-coaster distance in metres (for a settled mug)."""
    return ((zero_dist - dist) / (zero_dist - full_dist)).clamp(0.0, 1.0)


def handle_fraction(error_deg: torch.Tensor, full_deg: float, zero_deg: float) -> torch.Tensor:
    """Share of the handle weight earned for an unsigned direction error in degrees."""
    return ((zero_deg - error_deg) / (zero_deg - full_deg)).clamp(0.0, 1.0)


def place_height_limit(cfg: ScoringCfg, mug_height: float | torch.Tensor) -> float | torch.Tensor:
    """Highest mug-centre height above the coaster top that counts as on the coaster, for a mug of ``mug_height``
    (a float or a tensor): ``cfg.place_max_center_height`` for a mug of ``cfg.mug_height``, moved by half the height
    difference for any other height (the same margin above the upright mug's centre)."""
    return cfg.place_max_center_height + 0.5 * (mug_height - cfg.mug_height)


def hold_steps(hold_s: float, dt: float) -> int:
    """Consecutive control steps needed to hold for ``hold_s``: the smallest n >= 1 with n * dt >= hold_s - 1e-6."""
    return max(1, math.ceil((hold_s - TIME_EPS_S) / dt))


# --------------------------------------------------------------------------- #
# Scorer
# --------------------------------------------------------------------------- #


class EpisodeScorer:
    """Scores N parallel episodes. Call ``update`` once per control step.

    The state tensors are allocated once and only changed in place, so the
    scorer can be stepped inside or outside ``torch.inference_mode()``.
    """

    def __init__(self, cfg: ScoringCfg, num_envs: int, dt: float, device: torch.device | str = "cpu") -> None:
        _require(num_envs > 0, "num_envs must be positive")
        _require(dt > 0.0, "dt must be positive")
        self.cfg = cfg
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.grasp_hold_steps = hold_steps(cfg.grasp_hold_s, self.dt)
        self.lift_hold_steps = hold_steps(cfg.lift_hold_s, self.dt)
        self.place_hold_steps = hold_steps(cfg.place_hold_s, self.dt)

        def zeros(dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(num_envs, dtype=dtype, device=self.device)

        self._steps = zeros(torch.long)  # control steps since reset
        self._reached = zeros(torch.bool)  # reach earned (latched)
        self._grasp_steps = zeros(torch.long)  # consecutive steps with both fingers of one gripper on the mug
        self._grasped = zeros(torch.bool)  # grasp earned (latched)
        self._lift_steps = zeros(torch.long)  # consecutive steps at or above lift_height
        self._lifted = zeros(torch.bool)  # lift earned (latched)
        self._place_steps = zeros(torch.long)  # consecutive steps the place condition held
        self._place_dist = zeros(torch.float32)  # horizontal mug-coaster distance at the latest step
        self._tilt_deg = zeros(torch.float32)  # mug tilt at the latest step
        self._handle_error_deg = zeros(torch.float32)  # unsigned handle error at the latest step
        self._action_run = zeros(torch.long)  # consecutive steps with an action
        self._jerk_count = zeros(torch.long)  # jerk samples summed so far
        self._jerk_sq_sum = zeros(torch.float32)  # sum over time of the squared jerk, averaged over action dims
        self._last_actions: list[torch.Tensor] = []  # up to three previous actions, oldest first
        self.reset()

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Start a new episode in the given environments (all of them if ``env_ids`` is None)."""
        if env_ids is None:
            ids: slice | torch.Tensor = slice(None)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self._steps[ids] = 0
        self._reached[ids] = False
        self._grasp_steps[ids] = 0
        self._grasped[ids] = False
        self._lift_steps[ids] = 0
        self._lifted[ids] = False
        self._place_steps[ids] = 0
        self._place_dist[ids] = float("nan")
        self._tilt_deg[ids] = float("nan")
        self._handle_error_deg[ids] = float("nan")
        self._action_run[ids] = 0
        self._jerk_count[ids] = 0
        self._jerk_sq_sum[ids] = 0.0

    @torch.no_grad()
    def update(
        self,
        *,
        mug_pos_w: torch.Tensor,
        mug_quat_w: torch.Tensor,
        mug_lin_vel_w: torch.Tensor,
        mug_ang_vel_w: torch.Tensor,
        coaster_pos_w: torch.Tensor,
        coaster_quat_w: torch.Tensor,
        table_z: float | torch.Tensor,
        gripper_clear: torch.Tensor,
        reached: torch.Tensor | None = None,
        grasp_contact: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        mug_height: float | torch.Tensor | None = None,
    ) -> None:
        """Advance every environment by one control step of length ``dt``.

        Args:
            mug_pos_w: (N, 3) mug origin.
            mug_quat_w: (N, 4) mug orientation.
            mug_lin_vel_w: (N, 3) mug linear velocity in m/s.
            mug_ang_vel_w: (N, 3) mug angular velocity in rad/s.
            coaster_pos_w: (N, 3) coaster origin.
            coaster_quat_w: (N, 4) coaster orientation.
            table_z: height of the table top, a float or an (N,) tensor.
            gripper_clear: (N,) bool, true when no robot part touches the mug and every fingertip pad
                is at least 3 cm from it.
            reached: optional (N,) bool, true when a fingertip pad is within ``reach_dist`` of the mug
                (False if omitted).
            grasp_contact: optional (N,) bool, true when both fingers of one gripper touch the mug
                (False if omitted).
            action: optional (N, A) commanded joint targets, used only for ``mean_sq_jerk``.
                A step without an action restarts the jerk history, so a jerk
                sample never spans a gap.
            mug_height: optional height of each row's mug in m, a float or an (N,) tensor
                (``cfg.mug_height`` if omitted). It sets the mug centre and the place
                height limit (``place_height_limit``); the lift is measured at the mug
                origin and does not depend on it.
        """
        cfg = self.cfg
        n = self.num_envs
        _check_shape("mug_pos_w", mug_pos_w, (n, 3))
        _check_shape("mug_quat_w", mug_quat_w, (n, 4))
        _check_shape("mug_lin_vel_w", mug_lin_vel_w, (n, 3))
        _check_shape("mug_ang_vel_w", mug_ang_vel_w, (n, 3))
        _check_shape("coaster_pos_w", coaster_pos_w, (n, 3))
        _check_shape("coaster_quat_w", coaster_quat_w, (n, 4))
        _check_shape("gripper_clear", gripper_clear, (n,))
        _require(gripper_clear.dtype == torch.bool, "gripper_clear must be a bool tensor")
        flags = {}
        for name, value in (("reached", reached), ("grasp_contact", grasp_contact)):
            if value is None:
                value = torch.zeros(n, dtype=torch.bool, device=self.device)
            _check_shape(name, value, (n,))
            _require(value.dtype == torch.bool, f"{name} must be a bool tensor")
            flags[name] = value
        table_z = torch.as_tensor(table_z, dtype=torch.float32, device=self.device)
        _require(table_z.ndim == 0 or table_z.shape == (n,), f"table_z must be a float or have shape ({n},)")
        if mug_height is None:
            half_height: float | torch.Tensor = 0.5 * cfg.mug_height
            max_center_height: float | torch.Tensor = cfg.place_max_center_height
        else:
            heights = torch.as_tensor(mug_height, dtype=torch.float32, device=self.device)
            _require(heights.ndim == 0 or heights.shape == (n,), f"mug_height must be a float or have shape ({n},)")
            _require(bool((heights > 0.0).all()), "mug_height must be positive")
            half_height = 0.5 * heights if heights.ndim == 0 else (0.5 * heights)[:, None]
            max_center_height = place_height_limit(cfg, heights)
        if action is not None:
            _require(action.ndim == 2 and action.shape[0] == n, f"action must have shape ({n}, A)")
            _require(
                not self._last_actions or action.shape == self._last_actions[-1].shape,
                "action must have the same shape on every step",
            )

        self._steps += 1

        # 0. Reach and grasp: latched; grasp once both fingers of one gripper stayed on the mug long enough.
        self._reached |= flags["reached"]
        self._grasp_steps[:] = torch.where(flags["grasp_contact"], self._grasp_steps + 1, 0)
        self._grasped |= self._grasp_steps >= self.grasp_hold_steps

        # 1. Lift: count consecutive steps at or above lift_height, latch once held long enough.
        height_above_table = mug_pos_w[:, 2] - table_z
        high_enough = height_above_table >= cfg.lift_height
        self._lift_steps[:] = torch.where(high_enough, self._lift_steps + 1, 0)
        self._lifted |= self._lift_steps >= self.lift_hold_steps

        # 2. Place: count consecutive steps the mug rests near the coaster, released (the outcome; no lift needed).
        mug_center = mug_pos_w + half_height * quat_z_axis(mug_quat_w)
        xy_distance = torch.linalg.vector_norm(mug_center[:, :2] - coaster_pos_w[:, :2], dim=-1)
        height_above_coaster = mug_center[:, 2] - (coaster_pos_w[:, 2] + cfg.coaster_thickness)
        self._place_dist[:] = xy_distance
        on_coaster = (
            (xy_distance < cfg.place_zero_dist)
            & (height_above_coaster >= -PLACE_PENETRATION_TOL_M)
            & (height_above_coaster <= max_center_height)
        )
        at_rest = (torch.linalg.vector_norm(mug_lin_vel_w, dim=-1) <= cfg.rest_lin_vel) & (
            torch.linalg.vector_norm(mug_ang_vel_w, dim=-1) <= cfg.rest_ang_vel
        )
        place_condition = on_coaster & at_rest & gripper_clear
        self._place_steps[:] = torch.where(place_condition, self._place_steps + 1, 0)

        # 3. and 4. Upright and handle are judged in result() from the orientation at the latest step.
        self._tilt_deg[:] = tilt_deg(mug_quat_w)
        self._handle_error_deg[:] = horizontal_direction_error_deg(mug_quat_w, coaster_quat_w).abs()

        self._update_jerk(action)

    @property
    def settled_now(self) -> torch.Tensor:
        """(N,) bool: the place condition has held for ``place_hold_s`` up to and including the latest step."""
        return self._place_steps >= self.place_hold_steps

    @property
    def placed_now(self) -> torch.Tensor:
        """(N,) bool: settled within ``place_full_dist`` (full place credit)."""
        return self.settled_now & (self._place_dist <= self.cfg.place_full_dist)

    def result(self) -> dict[str, torch.Tensor]:
        """Score and tie-breakers as of the latest step, each an (N,) tensor.

        Keys: ``reached``, ``grasped``, ``lifted``, ``placed`` (full placement), ``upright`` and
        ``all_stages`` (bool; all stages, full handle credit, time bonus not
        required); ``place_dist`` (horizontal distance in m, NaN unless settled);
        ``handle_error_deg`` (NaN unless settled and upright);
        ``place_frac``, ``handle_frac`` and ``time_frac`` (in [0, 1]); ``score`` (in [0,
        ``cfg.max_score``]); ``time_to_place_s`` (NaN unless settled);
        ``mean_sq_jerk`` (NaN with fewer than 4 consecutive actions); ``steps``
        (int).
        """
        cfg = self.cfg
        nan = torch.full_like(self._tilt_deg, float("nan"))
        zero = torch.zeros_like(self._tilt_deg)

        lifted = self._lifted.clone()
        settled = self.settled_now
        place_frac = torch.where(
            settled, place_fraction(self._place_dist, cfg.place_full_dist, cfg.place_zero_dist), zero
        )
        placed = self.placed_now
        place_dist = torch.where(settled, self._place_dist, nan)
        upright = settled & (self._tilt_deg < cfg.upright_tilt_deg)
        handle_error_deg = torch.where(upright, self._handle_error_deg, nan)
        handle_frac = torch.where(
            upright, handle_fraction(self._handle_error_deg, cfg.handle_full_deg, cfg.handle_zero_deg), zero
        )
        # The current place interval began at step (steps - place_steps + 1), so it
        # reached the hold time place_hold_steps - 1 steps after that.
        place_reached_step = self._steps - self._place_steps + self.place_hold_steps
        time_to_place_s = torch.where(settled, place_reached_step * self.dt, nan)
        time_frac = torch.where(
            settled,
            ((cfg.time_zero_s - place_reached_step * self.dt) / (cfg.time_zero_s - cfg.time_full_s)).clamp(0.0, 1.0),
            zero,
        )

        reached, grasped = self._reached.clone(), self._grasped.clone()
        score = (cfg.w_reach * reached + cfg.w_grasp * grasped + cfg.w_lift * lifted
                 + place_frac * (cfg.w_place + cfg.w_upright * upright + cfg.w_handle * handle_frac
                                 + cfg.w_time * time_frac))
        # Rounding in float32 can leave the sum of all weights slightly above the maximum.
        score = score.clamp(0.0, cfg.max_score)
        all_stages = reached & grasped & lifted & placed & upright & (handle_frac >= 1.0 - 1e-6)

        mean_sq_jerk = torch.where(self._jerk_count > 0, self._jerk_sq_sum / self._jerk_count.clamp(min=1), nan)

        return {
            "reached": reached,
            "grasped": grasped,
            "lifted": lifted,
            "placed": placed,
            "place_frac": place_frac,
            "place_dist": place_dist,
            "upright": upright,
            "handle_error_deg": handle_error_deg,
            "handle_frac": handle_frac,
            "time_frac": time_frac,
            "all_stages": all_stages,
            "score": score,
            "time_to_place_s": time_to_place_s,
            "mean_sq_jerk": mean_sq_jerk,
            "steps": self._steps.clone(),
        }

    def _update_jerk(self, action: torch.Tensor | None) -> None:
        if action is None:
            self._last_actions = []
            self._action_run.zero_()
            return
        self._action_run += 1
        if len(self._last_actions) == 3:
            a3, a2, a1 = self._last_actions  # three, two and one step ago
            jerk = (action - 3.0 * a1 + 3.0 * a2 - a3) / self.dt**3
            jerk_sq = jerk.square().mean(dim=-1)
            # An environment reset fewer than 4 steps ago still has actions of its previous episode in the history.
            valid = self._action_run >= 4
            self._jerk_sq_sum += torch.where(valid, jerk_sq, torch.zeros_like(jerk_sq))
            self._jerk_count += valid
        # Keep a copy: the caller may overwrite its action buffer in place.
        self._last_actions = [*self._last_actions, action.clone()][-3:]


def _unit(quat: torch.Tensor) -> torch.Tensor:
    return quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_shape(name: str, value: torch.Tensor, shape: tuple[int, ...]) -> None:
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
