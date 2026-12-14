"""Helpers shared by the command-line tools."""

from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import sys
from functools import partial
from importlib import resources

from ..scene import CAMERAS


def use_bundled_cudnn() -> None:
    """Restart this command once without the LD_LIBRARY_PATH entries that hold a cuDNN (Linux only).

    PyTorch ships its own cuDNN and opens its parts by name at the first convolution. A system CUDA on
    LD_LIBRARY_PATH (AWS Deep Learning AMIs set one) puts a cuDNN of another version first, and the convolution fails
    with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED. The dynamic loader reads LD_LIBRARY_PATH only when a process
    starts, so the command is run again with the other entries. Call this first in ``main``."""
    if sys.platform != "linux" or not os.environ.get("LD_LIBRARY_PATH"):
        return
    entries = os.environ["LD_LIBRARY_PATH"].split(":")
    dropped = [p for p in entries if p and glob.glob(os.path.join(p, "libcudnn*.so*"))]
    if not dropped:
        return
    env = dict(os.environ)
    keep = [p for p in entries if p not in dropped]
    if any(keep):
        env["LD_LIBRARY_PATH"] = ":".join(keep)
    else:
        env.pop("LD_LIBRARY_PATH")
    print(f"note: ignoring the cuDNN in {', '.join(dropped)} (LD_LIBRARY_PATH); PyTorch uses its own",
          file=sys.stderr, flush=True)
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


def practice_seeds(task: str) -> list[int]:
    return json.loads(resources.files("geniac_sim").joinpath("data/practice_seeds.json").read_text())[task]


def parse_seeds(spec: str, task: str, n: int | None) -> list[int]:
    """``practice`` (the public practice seeds), ``A-B`` (range, inclusive) or ``1,2,3``."""
    if spec == "practice":
        seeds = practice_seeds(task)
    elif "-" in spec and "," not in spec:
        a, b = spec.split("-")
        seeds = list(range(int(a), int(b) + 1))
    else:
        seeds = [int(s) for s in spec.split(",") if s]
    return seeds[:n] if n else seeds


def parse_cameras(spec: str) -> tuple[str, ...]:
    if spec in ("all", ""):
        return tuple(CAMERAS)
    cams = tuple(c.strip() for c in spec.split(",") if c.strip())
    for c in cams:
        if c not in CAMERAS:
            raise SystemExit(f"unknown camera {c!r}; cameras are {', '.join(CAMERAS)}")
    return cams


def default_workers(rendering: bool) -> int:
    n = os.cpu_count() or 2
    # Rendering processes share one GPU (Apple's OpenGL serialises them): more than 4 are slower on a Mac, so the
    # default is at most 4 on every platform.
    if rendering:
        return max(1, min(4, n - 1))
    return max(1, n - 1)


_INIT_ERROR: BaseException | None = None  # set in a worker process whose initializer failed


def _safe_init(initializer, initargs) -> None:
    global _INIT_ERROR
    try:
        if initializer is not None:
            initializer(*initargs)
    except BaseException as e:  # noqa: BLE001 - re-raised by the worker's first task
        _INIT_ERROR = e


def _call(fn, arg):
    if _INIT_ERROR is not None:
        raise _INIT_ERROR
    return fn(arg)


class _Pool:
    """A spawn-context process pool whose initializer errors reach the caller.

    multiprocessing.Pool restarts a worker whose initializer raises, forever, so the caller would wait without an
    error. Here the initializer's exception is kept in the worker and raised by its first task, so ``imap`` and
    ``map`` raise it in the main process."""

    def __init__(self, workers: int, initializer=None, initargs=()):
        self._pool = mp.get_context("spawn").Pool(workers, initializer=_safe_init, initargs=(initializer, initargs))

    def imap(self, fn, iterable):
        return self._pool.imap(partial(_call, fn), iterable)

    def map(self, fn, iterable):
        return self._pool.map(partial(_call, fn), iterable)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._pool.terminate()
        self._pool.join()


def pool(workers: int, initializer=None, initargs=()) -> _Pool:
    return _Pool(workers, initializer, initargs)


def fmt_rate(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.0f}%)" if n else "0/0"
