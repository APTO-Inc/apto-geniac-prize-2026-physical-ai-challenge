"""Running episodes: the scripted expert (for demos) and a policy (for evaluation)."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .experts import make_expert
from .experts.circle import NO_WINDOW

TASK_TEXT = "Pick up the mug and place it upright on the coaster with the handle pointing at the red mark."
TASK_TEXT_MUGS = ("Pick up each mug and place it upright on a coaster of its own with the handle pointing at the red "
                  "mark.")
# Limit on a policy's inference time (the time spent in reset and act): POLICY_TIME_LIMIT_S per POLICY_TIME_PER_S of
# episode (on average 67 ms per step), so 60 s for one mug (30 s episode), 120 s for two and 180 s for three.
POLICY_TIME_LIMIT_S = 60.0
POLICY_TIME_PER_S = 30.0
EPISODE_KEYS = ("score", "reached", "grasped", "lifted", "placed", "on_coaster", "place_frac", "place_dist", "upright",
                "handle_frac", "handle_error_deg", "time_frac", "all_stages", "time_to_place_s", "mean_sq_jerk")
MUG_KEYS = ("score", "reached", "grasped", "lifted", "placed", "on_coaster", "place_frac", "place_dist", "upright",
            "handle_frac", "handle_error_deg", "time_frac", "all_stages", "time_to_place_s", "coaster", "model")


def task_text(n_mugs: int) -> str:
    """The language instruction stored with recorded demos."""
    return TASK_TEXT if n_mugs == 1 else TASK_TEXT_MUGS


def policy_time_limit(episode_s: float, limit_s: float = POLICY_TIME_LIMIT_S) -> float:
    """The inference-time limit of an episode of ``episode_s`` seconds: ``limit_s`` per ``POLICY_TIME_PER_S``."""
    return limit_s * episode_s / POLICY_TIME_PER_S


def _rounded(d: dict, keys) -> dict:
    out = {k: d[k] for k in keys}
    for k, v in out.items():
        if isinstance(v, float):
            out[k] = round(v, 4)
    return out


def summary(info: dict) -> dict:
    """The per-episode result kept in reports: the episode values (with several mugs: a stage counts when every mug
    has it, fractions are means over the mugs), the number of mugs with every stage (``mugs_placed``), the mug models
    (``mug_models``) and each mug's own values (with its ``model``) under ``mugs``."""
    out = _rounded(info, EPISODE_KEYS)
    out["n_mugs"] = len(info["mugs"])
    out["mug_models"] = list(info["mug_models"])
    out["mugs_placed"] = sum(mg["all_stages"] for mg in info["mugs"])
    out["mugs"] = [_rounded(mg, MUG_KEYS) for mg in info["mugs"]]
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
    # The belt experts plan at 0.5 s; without a grasp window, or with a belt speed they cannot plan for, they do
    # nothing for this layout and say why (skip_reason).
    skipped = getattr(expert, "skip_reason", None)
    res = {"seed": seed, "task": info["task"], **summary(info), "success": info["all_stages"],
           "skipped": skipped, "no_grasp_window": skipped == NO_WINDOW, "steps": info["step"],
           "expert": getattr(expert, "info", {}), "layout": info0["layout"],
           "wall_s": round(time.perf_counter() - t0, 2)}
    return res


def failed_summary(n_mugs: int = 1, models: list[str] | None = None) -> dict:
    """The result of an episode that ended with a policy error before its first step was completed: 0 points, no
    stage reached. ``models``: the mug models of the episode (None for each mug if not given)."""
    models = list(models) if models is not None else [None] * n_mugs
    mug = {"score": 0.0, "reached": False, "grasped": False, "lifted": False, "placed": False, "on_coaster": False,
           "place_frac": 0.0, "place_dist": None, "upright": False, "handle_frac": 0.0, "handle_error_deg": None,
           "time_frac": 0.0, "all_stages": False, "time_to_place_s": None}
    return {**mug, "mean_sq_jerk": None, "n_mugs": n_mugs, "mugs_placed": 0, "mug_models": models,
            "mugs": [{**mug, "coaster": None, "model": models[i]} for i in range(n_mugs)]}


def run_policy(env, policy, seed: int, on_frame: Callable | None = None,
               time_limit_s: float | None = None) -> dict:
    """One full episode of a policy (``policy.reset()`` then ``policy.act(obs)`` every step).

    The episode ends early, and ``error`` says why, when the policy raises an exception, returns anything other
    than 16 finite values, or uses more than ``time_limit_s`` of inference time in total (default:
    ``policy_time_limit`` of the episode length). It is then scored as the scene stands after the last completed
    step (the last step is that one: a mug standing on the coaster then counts as placed); the failed call's action
    is not applied. When no step was completed (the failure is in ``reset()`` or in the first ``act()``), the episode
    scores 0. The inference time is the time spent in the policy's own calls, ``reset()`` and every ``act()``; the
    simulation, the rendering and the scoring are not counted. ``error_code`` is one of ``raised``, ``bad_shape``,
    ``not_finite``, ``time_limit``, ``dead``.

    ``policy`` is a policy object, or an :class:`geniac_sim.isolated.RemotePolicy` for a policy in its own process
    (then the observation is handed over before the clock starts, and the policy's exception text stays in its
    process)."""
    from .isolated import PolicyFailure, RemotePolicy

    if time_limit_s is None:
        time_limit_s = policy_time_limit(env.episode_s)
    remote = isinstance(policy, RemotePolicy)
    t0 = time.perf_counter()
    obs, info0 = env.reset(seed=seed)
    n_act = env.action_space.shape[0]
    t_policy = 0.0
    info = None
    error = code = None
    tp = time.perf_counter()
    try:
        policy.reset()
    except PolicyFailure as e:
        code, error = e.code, _FAILURE_TEXT[e.code].format(call="reset")
    except Exception as e:  # noqa: BLE001 - any failure of the policy ends the episode
        code, error = "raised", f"reset raised {type(e).__name__}: {e}"
    t_policy += time.perf_counter() - tp
    truncated = False
    while error is None and not truncated:
        if remote:
            policy.write_observation(obs)
        tp = time.perf_counter()
        try:
            action = np.asarray(policy.act() if remote else policy.act(obs), dtype=np.float32)
        except PolicyFailure as e:
            code, error = e.code, _FAILURE_TEXT[e.code].format(call="act")
            break
        except Exception as e:  # noqa: BLE001 - any failure of the policy ends the episode
            code, error = "raised", f"act raised {type(e).__name__}: {e}"
            break
        t_policy += time.perf_counter() - tp
        if action.shape != (n_act,):
            code, error = "bad_shape", f"act returned shape {action.shape}, expected ({n_act},)"
            break
        if not np.isfinite(action).all():
            code, error = "not_finite", "act returned a value that is not finite (NaN or inf)"
            break
        if t_policy > time_limit_s:
            code = "time_limit"
            error = f"policy inference time {t_policy:.2f} s exceeded the limit of {time_limit_s:g} s"
            break
        if on_frame is not None:
            on_frame(obs, action)
        obs, _, _, truncated, info = env.step(action)
    # After a failure the episode is scored at its last completed step; with no step completed it scores 0.
    result = failed_summary(env.n_mugs, env.mug_models) if info is None else summary(info)
    # the scripted expert behind --policy expert: why it did not run the layout (e.g. a belt speed it cannot plan for)
    skipped = getattr(getattr(policy, "expert", None), "skip_reason", None)
    return {"seed": seed, "task": env.task.name, **result, "steps": env.steps, "error": error, "error_code": code,
            "skipped": skipped, "layout": info0["layout"], "wall_s": round(time.perf_counter() - t0, 2),
            "policy_s": round(t_policy, 2)}


_FAILURE_TEXT = {
    "raised": "{call} raised an exception (see the policy process's output)",
    "bad_shape": "{call} returned an array that does not have 16 values",
    "dead": "the policy process did not answer {call} (it exited, or the call took longer than the call limit)",
}
