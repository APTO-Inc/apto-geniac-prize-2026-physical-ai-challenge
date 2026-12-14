"""Running episodes: the scripted expert (for demos) and a policy (for evaluation)."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .experts import make_expert

TASK_TEXT = "Pick up the mug and place it upright on the coaster with the handle pointing at the red mark."
# Provisional limit on a policy's inference time per episode (on average 67 ms per step). The final value comes with
# v1.0.
POLICY_TIME_LIMIT_S = 60.0


def summary(info: dict) -> dict:
    """The per-episode result kept in reports."""
    keys = ("score", "reached", "grasped", "lifted", "placed", "place_frac", "place_dist", "upright", "handle_frac",
            "handle_error_deg", "time_frac", "all_stages", "time_to_place_s", "mean_sq_jerk")
    out = {k: info[k] for k in keys}
    out["score"] = round(out["score"], 4)
    out["handle_frac"] = round(out["handle_frac"], 4)
    out["time_frac"] = round(out["time_frac"], 4)
    out["place_frac"] = round(out["place_frac"], 4)
    for k in ("place_dist", "handle_error_deg", "time_to_place_s", "mean_sq_jerk"):
        if out[k] is not None:
            out[k] = round(out[k], 4)
    return out


def run_expert(env, seed: int, expert_kwargs: dict | None = None, until: str = "done",
               on_frame: Callable[[dict, np.ndarray], None] | None = None) -> dict:
    """One episode of the scripted expert.

    ``until``: "done" stops when the expert's script ends (it ends by holding still for a moment), "end" runs the
    full episode. ``on_frame(obs, action)`` is called before every step with the observation and the action that is
    then held for the next 1/30 s (the pair a dataset frame stores).
    """
    t0 = time.perf_counter()
    obs, info0 = env.reset(seed=seed)
    expert = make_expert(env, **(expert_kwargs or {}))
    expert.reset()
    info = None
    while True:
        action = expert.act(obs)
        if on_frame is not None:
            on_frame(obs, action)
        obs, _, _, truncated, info = env.step(action)
        if truncated or (until == "done" and expert.done):
            break
    # The belt expert plans at 0.5 s; without a grasp window it does nothing for this layout.
    no_window = bool(getattr(expert, "planned", False) and getattr(expert, "plan", True) is None)
    res = {"seed": seed, "task": info["task"], **summary(info), "success": info["all_stages"],
           "no_grasp_window": no_window, "steps": info["step"], "expert": getattr(expert, "info", {}),
           "layout": info0["layout"], "wall_s": round(time.perf_counter() - t0, 2)}
    return res


def failed_summary() -> dict:
    """The result of an episode that ended with a policy error: 0 points, no stage reached."""
    return {"score": 0.0, "reached": False, "grasped": False, "lifted": False, "placed": False, "place_frac": 0.0,
            "place_dist": None, "upright": False,
            "handle_frac": 0.0, "handle_error_deg": None, "time_frac": 0.0, "all_stages": False,
            "time_to_place_s": None, "mean_sq_jerk": None}


def run_policy(env, policy, seed: int, on_frame: Callable | None = None,
               time_limit_s: float = POLICY_TIME_LIMIT_S) -> dict:
    """One full episode of a policy (``policy.reset()`` then ``policy.act(obs)`` every step).

    The episode scores 0 and ``error`` says why when the policy raises an exception, returns anything other than
    16 finite values, or uses more than ``time_limit_s`` of compute in total."""
    t0 = time.perf_counter()
    obs, info0 = env.reset(seed=seed)
    n_act = env.action_space.shape[0]
    t_policy = 0.0
    info = None
    error = None
    try:
        policy.reset()
    except Exception as e:  # noqa: BLE001 - any failure of the policy scores 0
        error = f"reset raised {type(e).__name__}: {e}"
    truncated = False
    while error is None and not truncated:
        tp = time.perf_counter()
        try:
            action = np.asarray(policy.act(obs), dtype=np.float32)
        except Exception as e:  # noqa: BLE001 - any failure of the policy scores 0
            error = f"act raised {type(e).__name__}: {e}"
            break
        t_policy += time.perf_counter() - tp
        if action.shape != (n_act,):
            error = f"act returned shape {action.shape}, expected ({n_act},)"
            break
        if not np.isfinite(action).all():
            error = "act returned a value that is not finite (NaN or inf)"
            break
        if t_policy > time_limit_s:
            error = f"policy compute {t_policy:.2f} s exceeded the limit of {time_limit_s:g} s"
            break
        if on_frame is not None:
            on_frame(obs, action)
        obs, _, _, truncated, info = env.step(action)
    result = failed_summary() if error else summary(info)
    return {"seed": seed, "task": env.task.name, **result, "steps": env.steps, "error": error,
            "layout": info0["layout"], "wall_s": round(time.perf_counter() - t0, 2),
            "policy_s": round(t_policy, 2)}
