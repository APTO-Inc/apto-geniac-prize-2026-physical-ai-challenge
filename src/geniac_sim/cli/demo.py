"""Run the scripted expert on a range of seeds and report the success of each scripted demo.

    geniac-demo --task table --episodes 20
    geniac-demo --task circle --episodes 50 --seed-start 1000
    geniac-demo --task table --episodes 3 --video videos/     # also write an mp4 of each episode

A scripted demo succeeds when every stage is complete with full handle credit (``all_stages``; the time bonus is
not required). On the circular belt, layouts where the script
finds no grasp window are reported as "skipped" (the script does not try them). No cameras are rendered unless
--video is given, so this runs at many times real time. To record demos as a dataset, use geniac-record.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .common import default_workers, fmt_rate, pool

_W: dict = {}


def _init(task: str, video_dir: str | None) -> None:
    from ..env import GeniacEnv

    _W["env"] = GeniacEnv(task, cameras="all" if video_dir else None)
    _W["video_dir"] = video_dir


def _run(seed: int) -> dict:
    from ..rollout import run_expert

    env = _W["env"]
    if not _W["video_dir"]:
        return run_expert(env, seed)
    from ..video import Mp4Writer, overview

    path = Path(_W["video_dir"]) / f"{env.task.name}_seed{seed}.mp4"
    with Mp4Writer(path) as w:
        res = run_expert(env, seed, on_frame=lambda obs, a: w.add(overview(env, obs["images"])))
        w.add(overview(env))
    res["video"] = str(path)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (default: by CPU count)")
    ap.add_argument("--video", default="", help="directory for one mp4 per episode "
                    "(the 5 camera images and a free view)")
    ap.add_argument("--out", default="", help="write the per-episode results to this JSON file")
    a = ap.parse_args()

    seeds = list(range(a.seed_start, a.seed_start + a.episodes))
    workers = a.workers or default_workers(bool(a.video))
    t0 = time.perf_counter()
    results = []
    with pool(min(workers, len(seeds)), _init, (a.task, a.video or None)) as p:
        for r in p.imap(_run, seeds):
            results.append(r)
            if r["no_grasp_window"]:
                print(f"seed {r['seed']:>8}  skipped  (no grasp window for the script)", flush=True)
                continue
            print(f"seed {r['seed']:>8}  {'success' if r['success'] else 'failure':<8} score {r['score']:.3f}  "
                  f"lifted {int(r['lifted'])} placed {int(r['placed'])} upright {int(r['upright'])}  "
                  f"{r['steps'] / 30:.1f} s" + (f"  {r['video']}" if "video" in r else ""), flush=True)
    ok = sum(r["success"] for r in results)
    skipped = sum(r["no_grasp_window"] for r in results)
    print(f"\n{a.task}: {fmt_rate(ok, len(results))} scripted demos succeeded "
          f"(seeds {seeds[0]}-{seeds[-1]}, {time.perf_counter() - t0:.0f} s wall, {workers} processes)"
          + (f"; {skipped} layouts skipped: no grasp window for the script" if skipped else ""))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"task": a.task, "succeeded": ok, "episodes": len(results),
                                           "results": results}, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
