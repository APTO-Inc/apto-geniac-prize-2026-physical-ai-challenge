"""Record scripted demos as a local LeRobot dataset (30 fps).

    geniac-record --task table --demos 50 --root data/table_50
    geniac-record --task circle --demos 20 --root data/circle_20 --seed-start 5000
    geniac-record --task table --demos 10 --root data/small --cameras ceiling,wrist_right --image-downscale 2
    geniac-record --task table --mugs 2 --demos 10 --root data/table_2mugs_10
    geniac-record --task table --mug-model teacup --demos 10 --root data/table_teacup_10
    geniac-record --task circle --demos 10 --root data/circle_9cms --belt-speed 9

The expert first runs on seeds from --seed-start without cameras; failed demos are dropped (--keep-failed keeps
them). The successful seeds are then run again with the cameras and recorded. One frame every 1/30 s:

  observation.state           float32 (16): left J1-J7, right J1-J7 [rad], left gripper, right gripper
  action                      float32 (16): the action sent at that frame and held for the next 1/30 s
  observation.images.<camera> video, RGB: ceiling 960x600, head_left / head_right 1280x720,
                              wrist_left / wrist_right 960x600 (divided by --image-downscale)
  observation.images.ceiling_depth
                              video, depth of the ceiling camera (recorded with the ceiling camera): 960x600x1,
                              millimetres (uint16 in the environment), stored by LeRobot's depth encoder (12-bit,
                              lossless after quantization); divided by --image-downscale (every n-th pixel)

The dataset is written to --root only (nothing is uploaded). A summary of the recorded seeds and results (and the
number of mugs, the mug model choice, the belt speed and the appearance, needed to replay an episode) is saved as
<root>/geniac_record.json. With several mugs (--mugs 2 or 3) a demo counts as successful when every mug is placed,
and the frames carry the instruction for several mugs. --mug-model chooses the mug models (as for geniac-demo).

Appearance: by default the mug colours vary per episode, as in the evaluation; --appearance all also varies the
light and the table sheet colour (augmentation), --appearance none keeps Enactic's look.

Smaller recordings for slow laptops: --cameras (a subset) and --image-downscale 2 or 4. The evaluation always
renders all five camera images at full size: a policy trained on downscaled images must downscale them itself
(geniac_sim.images.downscale, and geniac_sim.images.downscale_depth for the depth image).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .common import (
    add_appearance_arg,
    add_belt_args,
    add_mugs_arg,
    appearance_arg,
    belt_speed_arg,
    check_belt_task,
    default_workers,
    mug_models_arg,
    parse_cameras,
    pool,
)

os.environ.setdefault("TQDM_DISABLE", "1")  # LeRobot's merge step: no progress bars (read when tqdm is imported)

FPS = 30
NAMES = [f"left_joint{i}" for i in range(1, 8)] + [f"right_joint{i}" for i in range(1, 8)] + ["left_gripper",
                                                                                              "right_gripper"]
_W: dict = {}


# ---------------------------------------------------------------------------------------------------- screening
def _screen_init(task: str, until: str, n_mugs: int = 1, mugs=None, belt_speed=None) -> None:
    from ..env import GeniacEnv

    _W["env"] = GeniacEnv(task, cameras=None, n_mugs=n_mugs, mugs=mugs, belt_speed=belt_speed)
    _W["until"] = until


def _screen(seed: int) -> dict:
    from ..rollout import run_expert

    return run_expert(_W["env"], seed, until=_W["until"])


# ---------------------------------------------------------------------------------------------------- recording
def _features(cameras, sizes, downscale: int) -> dict:
    from ..scene import DEPTH_CAMERAS

    f = {"observation.state": {"dtype": "float32", "shape": (16,), "names": NAMES},
         "action": {"dtype": "float32", "shape": (16,), "names": NAMES}}
    for c in cameras:
        w, h = sizes[c]
        f[f"observation.images.{c}"] = {"dtype": "video", "shape": (h // downscale, w // downscale, 3),
                                        "names": ["height", "width", "channels"]}
    for c in DEPTH_CAMERAS:
        if c in cameras:  # as LeRobot's own depth cameras: one channel, flagged as a depth map
            w, h = sizes[c]
            f[f"observation.images.{c}_depth"] = {"dtype": "video", "shape": (h // downscale, w // downscale, 1),
                                                  "names": ["height", "width", "channels"],
                                                  "info": {"is_depth_map": True}}
    return f


def _encoder(vcodec: str, crf: int | None):
    from lerobot.configs.video import RGBEncoderConfig

    kw = {"vcodec": vcodec}
    if crf is not None:
        kw["crf"] = crf
    if vcodec.endswith("_nvenc"):
        kw["extra_options"] = {"bf": 0}  # NVENC's default B-frames do not fit LeRobot's GOP of 2
    return RGBEncoderConfig(**kw)


def _quiet_logs() -> None:
    """No FFmpeg notes per video file and no progress bar per saved episode."""
    import av
    import datasets

    av.logging.set_level(av.logging.ERROR)
    av.logging.set_libav_level(av.logging.ERROR)
    datasets.disable_progress_bars()


def _record_shard(job: dict) -> dict:
    """Record the given seeds into one dataset (one process)."""
    os.environ.setdefault("SVT_LOG", "1")  # SVT-AV1 (the default codec): errors only, not one warning per episode
    from lerobot.configs.video import DepthEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from ..env import GeniacEnv
    from ..images import downscale, downscale_depth
    from ..rollout import run_expert, task_text

    _quiet_logs()
    env = GeniacEnv(job["task"], cameras=job["cameras"], n_mugs=job["n_mugs"], mugs=job["mugs"],
                    belt_speed=job["belt_speed"], appearance=job["appearance"])
    text = task_text(env.n_mugs)
    root = Path(job["root"])
    ds = LeRobotDataset.create(job["repo_id"], FPS, _features(job["cameras"], env._res, job["downscale"]), root=root,
                               robot_type="openarm_v2_cell_mujoco", use_videos=True, streaming_encoding=True,
                               video_backend="pyav", encoder_drop_on_full=False,
                               rgb_encoder=_encoder(job["vcodec"], job["crf"]),
                               depth_encoder=DepthEncoderConfig(  # LeRobot's default, without x265's console log
                                   extra_options={"x265-params": "lossless=1:log-level=error"}))
    out = []
    for seed in job["seeds"]:
        t0 = time.perf_counter()

        def frame(obs, action):
            f = {"task": text, "observation.state": obs["state"], "action": np.asarray(action, np.float32)}
            for c in job["cameras"]:
                f[f"observation.images.{c}"] = downscale(obs["images"][c], job["downscale"])
            for c in obs.get("depth", {}):
                f[f"observation.images.{c}_depth"] = downscale_depth(obs["depth"][c], job["downscale"])
            ds.add_frame(f)

        res = run_expert(env, seed, until=job["until"], on_frame=frame)
        keep = res["success"] or job["keep_failed"]
        if keep:
            ds.save_episode()
        else:
            ds.clear_episode_buffer()  # differs from the screening run: should not happen on one machine
        res.update(recorded=keep, record_s=round(time.perf_counter() - t0, 1))
        out.append(res)
        print(f"[shard {job['shard']}] seed {seed:>8}  {'recorded' if keep else 'DROPPED'}  score {res['score']:.3f}"
              f"  {res['steps']} frames  {res['record_s']:.0f} s", flush=True)
    ds.finalize()
    env.close()
    return {"shard": job["shard"], "root": str(root), "results": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("table", "circle"), default="table")
    add_mugs_arg(ap)
    add_belt_args(ap)
    ap.add_argument("--demos", type=int, default=10, help="number of demos to record")
    ap.add_argument("--root", required=True, help="dataset directory (must not exist, or use --overwrite)")
    ap.add_argument("--repo-id", default="", help="dataset name (default: local/<root directory name>)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--max-seeds", type=int, default=5000, help="give up after trying this many seeds")
    ap.add_argument("--keep-failed", action="store_true", help="record failed demos too (no screening)")
    ap.add_argument("--until", choices=("done", "end"), default="done",
                    help="done: stop when the expert's script ends (it ends by holding still for a moment); "
                    "end: the full episode (30 s per mug)")
    ap.add_argument("--cameras", default="all",
                    help="comma-separated subset of ceiling,head_left,head_right,wrist_left,wrist_right (default: all)")
    ap.add_argument("--image-downscale", type=int, default=1, choices=(1, 2, 4))
    add_appearance_arg(ap)
    ap.add_argument("--vcodec", default="libsvtav1", help="LeRobot video codec: libsvtav1 (LeRobot's default), "
                    "libx264, h264_videotoolbox (Mac), h264_nvenc (NVIDIA)")
    ap.add_argument("--crf", type=int, default=None, help="codec quality (default: LeRobot's)")
    ap.add_argument("--workers", type=int, default=0, help="recording processes (default: up to 4)")
    ap.add_argument("--screen-workers", type=int, default=0, help="screening processes (default: CPU count - 1)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    check_belt_task(a, a.task)
    belt_speed = belt_speed_arg(a, a.task)

    root = Path(a.root)
    if root.exists():
        if not a.overwrite:
            raise SystemExit(f"{root} exists; choose another --root or pass --overwrite")
        shutil.rmtree(root)
    repo_id = a.repo_id or f"local/{root.name}"
    cameras = parse_cameras(a.cameras)
    mugs = mug_models_arg(a.mug_model, a.mugs)
    t_start = time.perf_counter()

    # 1. screening (no cameras)
    screened: list[dict] = []
    if a.keep_failed:
        seeds = list(range(a.seed_start, a.seed_start + a.demos))
    else:
        seeds = []
        sw = a.screen_workers or default_workers(False)
        nxt = a.seed_start
        with pool(sw, _screen_init, (a.task, a.until, a.mugs, mugs, belt_speed)) as p:
            while len(seeds) < a.demos and nxt < a.seed_start + a.max_seeds:
                batch = list(range(nxt, min(nxt + max(2 * sw, 2 * (a.demos - len(seeds))),
                                            a.seed_start + a.max_seeds)))
                nxt = batch[-1] + 1
                for r in p.imap(_screen, batch):
                    if r["skipped"] and not r["no_grasp_window"]:  # the same for every layout: stop here
                        raise SystemExit(f"the scripted expert cannot run with this belt speed: {r['skipped']}")
                    screened.append(r)
                    if r["success"] and len(seeds) < a.demos:
                        seeds.append(r["seed"])
        ok = sum(r["success"] for r in screened)
        print(f"screening: {ok} of {len(screened)} scripted demos succeeded (seeds {a.seed_start}-{nxt - 1}, "
              f"{time.perf_counter() - t_start:.0f} s); recording {len(seeds)}", flush=True)
        if not seeds:
            raise SystemExit("no successful demo found")

    # 2. recording, one dataset per process, merged at the end
    workers = max(1, min(a.workers or default_workers(True), len(seeds)))
    shard_root = root.parent / f".{root.name}_shards" if workers > 1 else None
    jobs = []
    for k in range(workers):
        jobs.append(dict(task=a.task, n_mugs=a.mugs, mugs=mugs, belt_speed=belt_speed, seeds=seeds[k::workers],
                         cameras=cameras, downscale=a.image_downscale, appearance=appearance_arg(a),
                         vcodec=a.vcodec, crf=a.crf, keep_failed=a.keep_failed, until=a.until, shard=k,
                         repo_id=repo_id if workers == 1 else f"local/shard{k}",
                         root=str(root if workers == 1 else shard_root / f"shard{k}")))
    t_rec = time.perf_counter()
    if workers == 1:
        shards = [_record_shard(jobs[0])]
    else:
        if shard_root.exists():
            shutil.rmtree(shard_root)
        with pool(workers) as p:
            shards = p.map(_record_shard, jobs)
        from lerobot.datasets.aggregate import aggregate_datasets

        _quiet_logs()

        roots = [Path(s["root"]) for s in shards]
        aggregate_datasets(repo_ids=[f"local/shard{s['shard']}" for s in shards], aggr_repo_id=repo_id, roots=roots,
                           aggr_root=root)
        shutil.rmtree(shard_root)
    t_rec = time.perf_counter() - t_rec

    # 3. check that the dataset loads, and write the summary
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    item = ds[len(ds) - 1]
    # dataset episode k is the k-th recorded demo (shards are merged in order)
    recorded = [r for s in shards for r in s["results"] if r["recorded"]]
    for k, r in enumerate(recorded):
        r["episode_index"] = k
    size_mb = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6
    import geniac_sim

    summary = {
        "task": a.task, "n_mugs": a.mugs, "mug_models": mugs, "belt_speed": belt_speed, "repo_id": repo_id,
        "root": str(root), "fps": ds.fps,
        "episodes": ds.num_episodes,
        "frames": ds.num_frames, "cameras": list(cameras), "image_downscale": a.image_downscale,
        "appearance": appearance_arg(a), "vcodec": a.vcodec,
        "until": a.until, "size_mb": round(size_mb, 1), "geniac_sim": geniac_sim.__version__,
        "screening": {"tried": len(screened), "succeeded": sum(r["success"] for r in screened)} if screened else None,
        "recorded_seeds": [r["seed"] for r in recorded], "record_wall_s": round(t_rec, 1),
        "image_shapes": {k: list(item[k].shape) for k in item if k.startswith("observation.images")},
        "episodes_detail": recorded,  # episode_index, seed, layout and result of every recorded demo
    }
    (root / "geniac_record.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, indent=1))


if __name__ == "__main__":
    main()
