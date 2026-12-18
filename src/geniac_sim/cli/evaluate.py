"""Local evaluation: run a policy on seeds (default: the public practice seeds) and print per-stage and mean scores.

    geniac-eval --policy examples/03_my_policy.py:MyPolicy --task both --episodes 10
    geniac-eval --policy random --task table --episodes 3
    geniac-eval --policy expert --task circle --episodes 20     # the scripted expert, for reference
    geniac-eval --policy examples/03_my_policy.py:MyPolicy --task table --mugs 2   # two mugs, two coasters
    geniac-eval --policy examples/03_my_policy.py:MyPolicy --task table --mug-model random   # mixed mug models
    geniac-eval --policy examples/03_my_policy.py:MyPolicy --task circle --belt-speed 9   # belt at 9 cm/s

Every episode runs its full length (30 s per mug) with all five camera images at full size, as in the official
evaluation; the policy gets only the observation. Scores use the official scoring weights; with several mugs the
episode score is the mean of the mugs' scores. An episode ends early when the policy raises an exception, returns
anything other than 16 finite values, or uses more inference time (in reset and act) than the limit, and is scored
as the scene stands after its last completed step (0 if no step was completed): --time-limit seconds per 30 s of
episode (60 s, so 120 s for two mugs and 180 s for three; the official evaluation measures it on
the evaluation machine). --isolated runs the policy in its own process, as the official evaluation does. The limit
does not apply to --policy expert, a reference that reads the simulator state (with several mugs it tries its
candidates on a copy of the simulation inside act()).
--belt-speed and --belt-profile set the belt speed of the circle episodes (with --task both, of those only).
Results are written to --out as JSON (every episode, with each mug's results and model) and CSV. With --mug-model
the practice seeds are those of that choice (teacup, random).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from .common import (
    add_belt_args,
    add_mugs_arg,
    belt_speed_arg,
    check_belt_task,
    fmt_rate,
    mug_models_arg,
    parse_seeds,
    pool,
    use_bundled_cudnn,
)

_W: dict = {}


def _init(task: str, policy: str, video_dir: str | None, video_n: int, time_limit_per_30s: float,
          n_mugs: int = 1, mugs=None, belt_speed=None, isolated: bool = False) -> None:
    from ..env import GeniacEnv
    from ..policy import load_policy
    from ..rollout import policy_time_limit

    env = GeniacEnv(task, n_mugs=n_mugs, mugs=mugs, belt_speed=belt_speed)
    if isolated:
        import atexit

        from ..isolated import LocalIsolatedPolicy

        loaded = LocalIsolatedPolicy(env, policy)
        atexit.register(loaded.close)
    else:
        loaded = load_policy(policy, env=env)
    _W.update(env=env, policy=loaded, video_dir=video_dir, video_n=video_n,
              time_limit_s=policy_time_limit(env.episode_s, time_limit_per_30s), mugs=mugs)


def _run(job: tuple[int, int]) -> dict:
    from ..rollout import run_policy

    index, seed = job
    env, policy = _W["env"], _W["policy"]
    limit = _W["time_limit_s"]
    if not _W["video_dir"] or index >= _W["video_n"]:
        return run_policy(env, policy, seed, time_limit_s=limit)
    from ..video import Mp4Writer, overview

    from .demo import video_name

    path = Path(_W["video_dir"]) / video_name(env.task.name, env.n_mugs, seed, _W["mugs"])
    with Mp4Writer(path) as w:
        res = run_policy(env, policy, seed, on_frame=lambda obs, a: w.add(overview(env, obs["images"])),
                         time_limit_s=limit)
    res["video"] = str(path)
    return res


STAGES = ("reached", "grasped", "lifted", "placed", "upright", "all_stages")


def report(task: str, rows: list[dict]) -> dict:
    """Counts over the episodes (with several mugs a stage counts for an episode when every mug has it) and, with
    several mugs, the same counts over all mugs under ``per_mug``."""
    n = len(rows)
    placed = [r for r in rows if r["time_to_place_s"] is not None]
    jerk = [r["mean_sq_jerk"] for r in rows if r["mean_sq_jerk"] is not None]
    n_mugs = rows[0]["n_mugs"] if rows else 1
    per_mug = None
    if n_mugs > 1:
        mugs = [mg for r in rows for mg in r["mugs"]]
        per_mug = {"mugs": len(mugs), **{k: sum(bool(mg[k]) for mg in mugs) for k in STAGES},
                   "placed_partly": sum(0.0 < mg["place_frac"] < 1.0 for mg in mugs),
                   "handle_full": sum(mg["handle_frac"] >= 0.999 for mg in mugs),
                   "mean_mugs_placed": round(sum(r["mugs_placed"] for r in rows) / n, 3)}
    per_model: dict[str, dict] = {}
    for r in rows:
        for mg in r["mugs"]:
            pm = per_model.setdefault(mg["model"], {"mugs": 0, "all_stages": 0, "score_sum": 0.0})
            pm["mugs"] += 1
            pm["all_stages"] += int(bool(mg["all_stages"]))
            pm["score_sum"] += mg["score"]
    per_model = {m: {"mugs": v["mugs"], "all_stages": v["all_stages"], "mean_score": round(v["score_sum"] / v["mugs"],
                                                                                         5)}
                 for m, v in sorted(per_model.items(), key=lambda kv: str(kv[0]))}
    return {
        "task": task, "n_mugs": n_mugs, "episodes": n, "mean_score": round(sum(r["score"] for r in rows) / n, 5),
        "reached": sum(r["reached"] for r in rows), "grasped": sum(r["grasped"] for r in rows),
        "lifted": sum(r["lifted"] for r in rows), "placed": sum(r["placed"] for r in rows),
        "placed_partly": sum(0.0 < r["place_frac"] < 1.0 for r in rows),
        "upright": sum(r["upright"] for r in rows), "handle_full": sum(r["handle_frac"] >= 0.999 for r in rows),
        "all_stages": sum(r["all_stages"] for r in rows), "errors": sum(bool(r.get("error")) for r in rows),
        "mean_time_frac": round(sum(r["time_frac"] for r in rows) / n, 4),
        "mean_time_to_place_s": round(sum(r["time_to_place_s"] for r in placed) / len(placed), 3) if placed else None,
        "mean_sq_jerk": round(sum(jerk) / len(jerk), 3) if jerk else None,
        "per_mug": per_mug,
        "per_model": per_model,
    }


def print_report(rep: dict) -> None:
    n = rep["episodes"]
    scene = rep["task"] if rep["n_mugs"] == 1 else f"{rep['task']}, {rep['n_mugs']} mugs"
    print(f"\n== {scene}: {n} episodes ==" + ("  (episode counts: every mug)" if rep["n_mugs"] > 1 else ""))
    print(f"  mean score          {rep['mean_score']:.5f}   (0 to 1.5; x100 for points)")
    print(f"  reached             {fmt_rate(rep['reached'], n)}")
    print(f"  grasped             {fmt_rate(rep['grasped'], n)}")
    print(f"  lifted              {fmt_rate(rep['lifted'], n)}")
    print(f"  placed              {fmt_rate(rep['placed'], n)}   (on the coaster, within 1 cm: all 40 place points)")
    print(f"  placed partly       {fmt_rate(rep['placed_partly'], n)}   (set down within 10 cm, part of the 40)")
    print(f"  upright             {fmt_rate(rep['upright'], n)}")
    print(f"  handle full credit  {fmt_rate(rep['handle_full'], n)}")
    print(f"  all stages          {fmt_rate(rep['all_stages'], n)}   (time bonus not required)")
    print(f"  policy errors       {fmt_rate(rep['errors'], n)}   (an error ends the episode, scored as it stands)")
    print(f"  time bonus          {rep['mean_time_frac']:.4f} of the maximum on average")
    print(f"  tie-breakers: mean time to place {rep['mean_time_to_place_s']} s, mean squared jerk "
          f"{rep['mean_sq_jerk']}")
    pm = rep.get("per_mug")
    if pm:
        k = pm["mugs"]
        print(f"  per mug ({k} mugs): reached {fmt_rate(pm['reached'], k)}, grasped {fmt_rate(pm['grasped'], k)}, "
              f"lifted {fmt_rate(pm['lifted'], k)}, placed {fmt_rate(pm['placed'], k)}, "
              f"placed partly {fmt_rate(pm['placed_partly'], k)}, upright {fmt_rate(pm['upright'], k)}, "
              f"handle full credit {fmt_rate(pm['handle_full'], k)}, all stages {fmt_rate(pm['all_stages'], k)}")
        print(f"  mugs with all stages per episode: {pm['mean_mugs_placed']:.2f} of {rep['n_mugs']} on average")
    if len(rep.get("per_model") or {}) > 1:
        print("  per mug model: " + ", ".join(f"{m} all stages {fmt_rate(v['all_stages'], v['mugs'])} mean score "
                                             f"{v['mean_score']:.4f}" for m, v in rep["per_model"].items()))


def main() -> None:
    use_bundled_cudnn()
    from ..rollout import POLICY_TIME_LIMIT_S

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="random | expert | <file.py>:<Class> | <module>:<Class>")
    ap.add_argument("--task", choices=("table", "circle", "both"), default="table")
    add_mugs_arg(ap)
    add_belt_args(ap)
    ap.add_argument("--seeds", default="practice", help="practice (default; the practice seeds of --mugs), A-B or "
                    "1,2,3")
    ap.add_argument("--episodes", type=int, default=0, help="use the first N seeds (default: all)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes, each with its own policy copy")
    ap.add_argument("--video", type=int, default=0, help="write an mp4 of the first N episodes of each task")
    ap.add_argument("--time-limit", type=float, default=POLICY_TIME_LIMIT_S,
                    help="policy inference time in seconds per 30 s of episode (it scales with the episode length); "
                    "over it the episode ends and is scored at its last completed step (0 = no limit)")
    ap.add_argument("--isolated", action="store_true",
                    help="run the policy in its own process, as the official evaluation does (see geniac_sim.isolated)")
    ap.add_argument("--out", default="eval_results", help="output directory")
    a = ap.parse_args()
    check_belt_task(a, a.task)
    if a.isolated and a.policy in ("random", "expert"):
        ap.error("--isolated needs your own policy class (<file.py>:<Class> or <module>:<Class>)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = ("table", "circle") if a.task == "both" else (a.task,)
    limit = a.time_limit or float("inf")
    if a.policy == "expert" and limit != float("inf"):
        print("note: no inference-time limit for --policy expert (a reference, not a submission)", flush=True)
        limit = float("inf")
    all_rows, reports = [], []
    t0 = time.perf_counter()
    mugs = mug_models_arg(a.mug_model, a.mugs)
    models_label = "" if mugs is None else f", mug model {mugs if isinstance(mugs, str) else ','.join(mugs)}"
    for task in tasks:
        seeds = parse_seeds(a.seeds, task, a.episodes or None, a.mugs, mugs)
        rows = []
        print(f"{task}: {len(seeds)} episodes, {a.mugs} mug{'s' if a.mugs > 1 else ''}{models_label}, "
              f"policy {a.policy}" + (" (isolated)" if a.isolated else ""), flush=True)
        init = (task, a.policy, str(out / "videos") if a.video else None, a.video, limit,
                a.mugs, mugs, belt_speed_arg(a, task), a.isolated)
        with pool(max(1, min(a.workers, len(seeds))), _init, init) as p:
            for r in p.imap(_run, list(enumerate(seeds))):
                rows.append(r)
                placed = f"mugs placed {r['mugs_placed']}/{a.mugs}  " if a.mugs > 1 else ""
                models = "" if mugs is None else f"models {','.join(str(m) for m in r['mug_models'])}  "
                print(f"  seed {r['seed']:>8}  score {r['score']:.4f}  {models}{placed}lifted {int(r['lifted'])} place "
                      f"{r['place_frac']:.2f} upright {int(r['upright'])} handle {r['handle_frac']:.2f}  "
                      f"({r['wall_s']:.0f} s, inference {r['policy_s']:.0f} s)"
                      + (f"  ERROR (episode ended after step {r['steps']}): {r['error']}" if r["error"] else "")
                      + (f"  expert skipped: {r['skipped']}" if r["skipped"] else ""), flush=True)
        reports.append(report(task, rows))
        all_rows += rows
    for rep in reports:
        print_report(rep)
    if len(reports) > 1:
        print(f"\nmean score over all {len(all_rows)} episodes: "
              f"{sum(r['score'] for r in all_rows) / len(all_rows):.5f} (not the official weighting)")
    (out / "results.json").write_text(json.dumps({"policy": a.policy, "seeds": a.seeds, "n_mugs": a.mugs,
                                                  "mug_models": mugs, "belt_speed": belt_speed_arg(a, "circle"),
                                                  "reports": reports,
                                                  "episodes": all_rows, "wall_s": round(time.perf_counter() - t0)},
                                                 indent=1))
    cols = ["task", "n_mugs", "seed", "score", "mugs_placed", "reached", "grasped", "lifted", "placed", "place_frac",
            "place_dist", "upright", "handle_frac", "handle_error_deg", "time_frac", "all_stages", "time_to_place_s",
            "mean_sq_jerk", "wall_s", "policy_s", "error", "mug_models"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "mug_models": ",".join(str(m) for m in r["mug_models"])} for r in all_rows)
    print(f"\nwrote {out / 'results.json'} and {out / 'results.csv'}")


if __name__ == "__main__":
    main()
