"""Local evaluation: run a policy on seeds (default: the public practice seeds) and print per-stage and mean scores.

    geniac-eval --policy examples/03_my_policy.py:MyPolicy --task both --episodes 10
    geniac-eval --policy random --task table --episodes 3
    geniac-eval --policy expert --task circle --episodes 20     # the scripted expert, for reference

Every episode runs the full 30 s with all five camera images at full size, as in the official evaluation; the policy
gets only the observation. Scores use the v0.1 scoring weights (the official weights are published with v1.0).
An episode scores 0 when the policy raises an exception, returns anything other than 16 finite values, or uses more
than --time-limit seconds of compute (provisional limit 60 s per episode; the official limit is measured on the
evaluation machine). Results are written to --out as JSON (every episode) and CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from .common import fmt_rate, parse_seeds, pool, use_bundled_cudnn

_W: dict = {}


def _init(task: str, policy: str, video_dir: str | None, video_n: int, time_limit_s: float) -> None:
    from ..env import GeniacEnv
    from ..policy import load_policy

    env = GeniacEnv(task)
    _W.update(env=env, policy=load_policy(policy, env=env),
              video_dir=video_dir, video_n=video_n, time_limit_s=time_limit_s)


def _run(job: tuple[int, int]) -> dict:
    from ..rollout import run_policy

    index, seed = job
    env, policy = _W["env"], _W["policy"]
    limit = _W["time_limit_s"]
    if not _W["video_dir"] or index >= _W["video_n"]:
        return run_policy(env, policy, seed, time_limit_s=limit)
    from ..video import Mp4Writer, overview

    path = Path(_W["video_dir"]) / f"{env.task.name}_seed{seed}.mp4"
    with Mp4Writer(path) as w:
        res = run_policy(env, policy, seed, on_frame=lambda obs, a: w.add(overview(env, obs["images"])),
                         time_limit_s=limit)
    res["video"] = str(path)
    return res


def report(task: str, rows: list[dict]) -> dict:
    n = len(rows)
    placed = [r for r in rows if r["time_to_place_s"] is not None]
    jerk = [r["mean_sq_jerk"] for r in rows if r["mean_sq_jerk"] is not None]
    return {
        "task": task, "episodes": n, "mean_score": round(sum(r["score"] for r in rows) / n, 5),
        "reached": sum(r["reached"] for r in rows), "grasped": sum(r["grasped"] for r in rows),
        "lifted": sum(r["lifted"] for r in rows), "placed": sum(r["placed"] for r in rows),
        "placed_partly": sum(0.0 < r["place_frac"] < 1.0 for r in rows),
        "upright": sum(r["upright"] for r in rows), "handle_full": sum(r["handle_frac"] >= 0.999 for r in rows),
        "all_stages": sum(r["all_stages"] for r in rows), "errors": sum(bool(r.get("error")) for r in rows),
        "mean_time_frac": round(sum(r["time_frac"] for r in rows) / n, 4),
        "mean_time_to_place_s": round(sum(r["time_to_place_s"] for r in placed) / len(placed), 3) if placed else None,
        "mean_sq_jerk": round(sum(jerk) / len(jerk), 3) if jerk else None,
    }


def print_report(rep: dict) -> None:
    n = rep["episodes"]
    print(f"\n== {rep['task']}: {n} episodes ==")
    print(f"  mean score          {rep['mean_score']:.5f}   (0 to 1.5; x100 for points)")
    print(f"  reached             {fmt_rate(rep['reached'], n)}")
    print(f"  grasped             {fmt_rate(rep['grasped'], n)}")
    print(f"  lifted              {fmt_rate(rep['lifted'], n)}")
    print(f"  placed              {fmt_rate(rep['placed'], n)}   (within 2 cm)")
    print(f"  placed partly       {fmt_rate(rep['placed_partly'], n)}   (2 to 10 cm, partial credit)")
    print(f"  upright             {fmt_rate(rep['upright'], n)}")
    print(f"  handle full credit  {fmt_rate(rep['handle_full'], n)}")
    print(f"  all stages          {fmt_rate(rep['all_stages'], n)}   (time bonus not required)")
    print(f"  policy errors       {fmt_rate(rep['errors'], n)}   (an error scores 0)")
    print(f"  time bonus          {rep['mean_time_frac']:.4f} of the maximum on average")
    print(f"  tie-breakers: mean time to place {rep['mean_time_to_place_s']} s, mean squared jerk "
          f"{rep['mean_sq_jerk']}")


def main() -> None:
    use_bundled_cudnn()
    from ..rollout import POLICY_TIME_LIMIT_S

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="random | expert | <file.py>:<Class> | <module>:<Class>")
    ap.add_argument("--task", choices=("table", "circle", "both"), default="table")
    ap.add_argument("--seeds", default="practice", help="practice (default), A-B or 1,2,3")
    ap.add_argument("--episodes", type=int, default=0, help="use the first N seeds (default: all)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes, each with its own policy copy")
    ap.add_argument("--video", type=int, default=0, help="write an mp4 of the first N episodes of each task")
    ap.add_argument("--time-limit", type=float, default=POLICY_TIME_LIMIT_S,
                    help="policy compute per episode in seconds; over it the episode scores 0 (0 = no limit)")
    ap.add_argument("--out", default="eval_results", help="output directory")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = ("table", "circle") if a.task == "both" else (a.task,)
    all_rows, reports = [], []
    t0 = time.perf_counter()
    for task in tasks:
        seeds = parse_seeds(a.seeds, task, a.episodes or None)
        rows = []
        print(f"{task}: {len(seeds)} episodes, policy {a.policy}", flush=True)
        init = (task, a.policy, str(out / "videos") if a.video else None, a.video, a.time_limit or float("inf"))
        with pool(max(1, min(a.workers, len(seeds))), _init, init) as p:
            for r in p.imap(_run, list(enumerate(seeds))):
                rows.append(r)
                print(f"  seed {r['seed']:>8}  score {r['score']:.4f}  lifted {int(r['lifted'])} place "
                      f"{r['place_frac']:.2f} upright {int(r['upright'])} handle {r['handle_frac']:.2f}  "
                      f"({r['wall_s']:.0f} s, policy {r['policy_s']:.0f} s)"
                      + (f"  ERROR (0 points): {r['error']}" if r["error"] else ""), flush=True)
        reports.append(report(task, rows))
        all_rows += rows
    for rep in reports:
        print_report(rep)
    if len(reports) > 1:
        print(f"\nmean score over all {len(all_rows)} episodes: "
              f"{sum(r['score'] for r in all_rows) / len(all_rows):.5f} (not the official weighting)")
    (out / "results.json").write_text(json.dumps({"policy": a.policy, "seeds": a.seeds, "reports": reports,
                                                  "episodes": all_rows, "wall_s": round(time.perf_counter() - t0)},
                                                 indent=1))
    cols = ["task", "seed", "score", "reached", "grasped", "lifted", "placed", "place_frac", "place_dist", "upright",
            "handle_frac",
            "handle_error_deg", "time_frac", "all_stages", "time_to_place_s", "mean_sq_jerk", "wall_s", "policy_s",
            "error"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nwrote {out / 'results.json'} and {out / 'results.csv'}")


if __name__ == "__main__":
    main()
