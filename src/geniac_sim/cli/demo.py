"""Run the scripted expert on a range of seeds and report the success of each scripted demo.

    geniac-demo --task table --episodes 20
    geniac-demo --task circle --episodes 50 --seed-start 1000
    geniac-demo --task table --episodes 3 --video videos/     # also write an mp4 of each episode
    geniac-demo --task table --mugs 3 --episodes 20           # three mugs and three coasters
    geniac-demo --task table --mug-model teacup --episodes 20 # the teacup instead of the default mug
    geniac-demo --task table --mugs 2 --mug-model random      # each mug's model drawn from the seed
    geniac-demo --task circle --episodes 20 --belt-speed 9    # the belt at a constant 9 cm/s

A scripted demo succeeds when every stage is complete with full handle credit (``all_stages``; the time bonus is
not required), with several mugs for every mug; the number of mugs placed so is shown too. On the circular belt,
layouts where the script finds no grasp window are reported as "skipped" (the script does not try them); so are all
layouts when the belt speed is not one constant forward speed (the script plans for that only). No cameras are
rendered unless --video is given, so this runs at many times real time. To record demos as a dataset, use
geniac-record.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .common import (
    add_appearance_arg,
    add_belt_args,
    add_mugs_arg,
    appearance_arg,
    belt_speed_arg,
    check_belt_task,
    default_workers,
    fmt_rate,
    mug_models_arg,
    pool,
    scene_name,
)

_W: dict = {}


def _init(task: str, video_dir: str | None, n_mugs: int = 1, mugs=None, belt_speed=None,
          appearance="mugs") -> None:
    from ..env import GeniacEnv

    _W["env"] = GeniacEnv(task, cameras="all" if video_dir else None, n_mugs=n_mugs, mugs=mugs,
                          belt_speed=belt_speed, appearance=appearance)
    _W["video_dir"] = video_dir
    _W["mugs"] = mugs


def video_name(task: str, n_mugs: int, seed: int, mugs=None) -> str:
    return f"{scene_name(task, n_mugs, mugs)}_seed{seed}.mp4"


def models_text(r: dict, mugs) -> str:
    """'models teacup,mug_hex  ' for a run with a mug model choice, else ''."""
    return "" if mugs is None else f"models {','.join(mg['model'] for mg in r['mugs'])}  "


def per_model(results: list[dict]) -> dict[str, tuple[int, int]]:
    """For each mug model: (mugs with every stage, mugs) over the results."""
    out: dict[str, list[int]] = {}
    for r in results:
        for mg in r["mugs"]:
            k = out.setdefault(mg["model"], [0, 0])
            k[0] += int(mg["all_stages"])
            k[1] += 1
    return {m: (k, t) for m, (k, t) in out.items()}


def _run(seed: int) -> dict:
    from ..rollout import run_expert

    env = _W["env"]
    if not _W["video_dir"]:
        return run_expert(env, seed)
    from ..video import Mp4Writer, overview

    path = Path(_W["video_dir"]) / video_name(env.task.name, env.n_mugs, seed, _W["mugs"])
    with Mp4Writer(path) as w:
        res = run_expert(env, seed, on_frame=lambda obs, a: w.add(overview(env, obs["images"])))
        w.add(overview(env))
    res["video"] = str(path)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    add_mugs_arg(ap)
    add_belt_args(ap)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (default: by CPU count)")
    ap.add_argument("--video", default="", help="directory for one mp4 per episode "
                    "(the 5 camera images and a free view)")
    ap.add_argument("--out", default="", help="write the per-episode results to this JSON file")
    add_appearance_arg(ap)
    a = ap.parse_args()
    check_belt_task(a, a.task)
    belt_speed = belt_speed_arg(a, a.task)

    seeds = list(range(a.seed_start, a.seed_start + a.episodes))
    workers = a.workers or default_workers(bool(a.video))
    t0 = time.perf_counter()
    results = []
    n = a.mugs
    mug_choice = mug_models_arg(a.mug_model, n)
    init = (a.task, a.video or None, n, mug_choice, belt_speed, appearance_arg(a))
    with pool(min(workers, len(seeds)), _init, init) as p:
        for r in p.imap(_run, seeds):
            results.append(r)
            models = models_text(r, mug_choice)
            if r["skipped"]:
                why = "no grasp window for the script" if r["no_grasp_window"] else r["skipped"]
                print(f"seed {r['seed']:>8}  skipped  {models}({why})", flush=True)
                continue
            mugs = f"mugs placed {r['mugs_placed']}/{n}  " if n > 1 else ""
            print(f"seed {r['seed']:>8}  {'success' if r['success'] else 'failure':<8} score {r['score']:.3f}  "
                  f"{models}{mugs}lifted {int(r['lifted'])} placed {int(r['placed'])} upright {int(r['upright'])}  "
                  f"{r['steps'] / 30:.1f} s" + (f"  {r['video']}" if "video" in r else ""), flush=True)
    ok = sum(r["success"] for r in results)
    skipped = sum(r["no_grasp_window"] for r in results)
    other = sum(bool(r["skipped"]) and not r["no_grasp_window"] for r in results)
    scene = a.task if n == 1 else f"{a.task}, {n} mugs"
    if mug_choice is not None:
        scene += f", mug model {mug_choice if isinstance(mug_choice, str) else ','.join(mug_choice)}"
    print(f"\n{scene}: {fmt_rate(ok, len(results))} scripted demos succeeded "
          f"(seeds {seeds[0]}-{seeds[-1]}, {time.perf_counter() - t0:.0f} s wall, {workers} processes)"
          + (f"; {skipped} layouts skipped: no grasp window for the script" if skipped else "")
          + (f"; {other} skipped for the belt speed" if other else ""))
    if n > 1:
        print(f"mean score {sum(r['score'] for r in results) / len(results):.4f}, mean mugs placed "
              f"{sum(r['mugs_placed'] for r in results) / len(results):.2f} of {n}")
    by_model = per_model(results)
    if len(by_model) > 1:
        print("per mug model (mugs with every stage): "
              + ", ".join(f"{m} {k} of {t}" for m, (k, t) in sorted(by_model.items())))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"task": a.task, "n_mugs": n, "mug_models": mug_choice,
                                           "belt_speed": belt_speed, "succeeded": ok,
                                           "episodes": len(results), "results": results}, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
