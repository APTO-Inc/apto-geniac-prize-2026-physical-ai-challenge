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


def practice_key(task: str, n_mugs: int = 1, mugs=None) -> str:
    """The key of the practice seeds in ``data/practice_seeds.json``: ``<scene>`` with the default mug model,
    ``<scene>_<model>`` with one model for every mug (``teacup``) or ``<scene>_random`` with the models drawn per
    episode, each with ``_<n>mugs`` after the scene for two or three mugs."""
    from .. import mug_models

    key = task if n_mugs == 1 else f"{task}_{n_mugs}mugs"
    choice = mug_models.resolve(mugs, n_mugs)
    if len(set(choice)) != 1:
        raise ValueError(f"no practice seeds for the mug models {', '.join(choice)}: give seeds (A-B or 1,2,3)")
    return key if choice[0] == mug_models.DEFAULT else f"{key}_{choice[0]}"


def practice_seeds(task: str, n_mugs: int = 1, mugs=None) -> list[int]:
    """The public practice seeds of a scene with ``n_mugs`` mugs of the models ``mugs`` (as ``GeniacEnv``)."""
    key = practice_key(task, n_mugs, mugs)
    table = json.loads(resources.files("geniac_sim").joinpath("data/practice_seeds.json").read_text())
    if key not in table:
        raise ValueError(f"no practice seeds {key!r}: give seeds (A-B or 1,2,3)")
    return table[key]


def parse_seeds(spec: str, task: str, n: int | None, n_mugs: int = 1, mugs=None) -> list[int]:
    """``practice`` (the public practice seeds), ``A-B`` (range, inclusive) or ``1,2,3``."""
    if spec == "practice":
        try:
            seeds = practice_seeds(task, n_mugs, mugs)
        except ValueError as e:
            raise SystemExit(str(e)) from None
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


def add_mugs_arg(ap) -> None:
    from .. import mug_models

    ap.add_argument("--mugs", type=int, default=1, choices=(1, 2, 3),
                    help="mugs (and as many coasters) per episode; the episode lasts 30 s per mug")
    ap.add_argument("--mug-model", action="append", default=None, metavar="NAME",
                    help=f"mug model: {', '.join(mug_models.NAMES)} or random (drawn per episode from the seed); "
                    f"one for every mug, or one per mug (repeat the option or separate by commas). "
                    f"Default: {mug_models.DEFAULT}")


def mug_models_arg(values: list[str] | None, n_mugs: int):
    """The ``mugs`` argument of ``GeniacEnv`` from the --mug-model values: None, one name (or "random") for every
    mug, or a list with one per mug."""
    from .. import mug_models

    if not values:
        return None
    names = [v.strip() for value in values for v in value.split(",") if v.strip()]
    for name in names:
        if name != mug_models.RANDOM and name not in mug_models.MODELS:
            raise SystemExit(f"unknown mug model {name!r}; models are {', '.join(mug_models.NAMES)} or random")
    if len(names) == 1:
        return names[0]
    if len(names) != n_mugs:
        raise SystemExit(f"--mug-model: give one model for every mug or one per mug ({n_mugs}), got {len(names)}")
    return names


def scene_name(task: str, n_mugs: int, mugs=None) -> str:
    """``table``, ``table_2mugs``, ``table_teacup``, ``table_2mugs_random``, ... for file names and reports."""
    from .. import mug_models

    name = task if n_mugs == 1 else f"{task}_{n_mugs}mugs"
    label = mug_models.label(mugs)
    return f"{name}_{label}" if label else name


def add_appearance_arg(ap) -> None:
    ap.add_argument("--appearance", choices=("mugs", "all", "none"), default="mugs",
                    help="what varies per episode: mugs = the mug colours (default), all = also the light and the "
                    "table sheet colour (for augmentation), none = nothing")


def appearance_arg(a):
    """The ``appearance`` of the environment from --appearance (and --no-appearance where a tool has it)."""
    if getattr(a, "no_appearance", False) or a.appearance == "none":
        return False
    return a.appearance


def add_belt_args(ap) -> None:
    from ..belt import PROFILE_NAMES

    ap.add_argument("--belt-speed", type=float, default=None, metavar="CM_S",
                    help="circle: constant belt speed [cm/s]; negative runs the belt the other way (default: the "
                    "layout's, 6 cm/s)")
    ap.add_argument("--belt-profile", default=None, metavar="NAME|FILE.json",
                    help=f"circle: belt speed over time: a published belt motion of the evaluation "
                    f"({', '.join(PROFILE_NAMES)}) or a JSON file "
                    '{"knots": [[t_s, cm_s], ...], "interp": "linear" or "step"} (optionally "period": P: the '
                    "speed over the first P s repeats every P s)")


def belt_speed_arg(a, task: str):
    """The ``belt_speed`` of the environment from --belt-speed / --belt-profile (None when neither is given, and for
    the table). --belt-profile reads a file of that path, else the published belt motion of that name."""
    if a.belt_speed is not None and a.belt_profile:
        raise SystemExit("give --belt-speed or --belt-profile, not both")
    spec = a.belt_speed
    if a.belt_profile:
        from ..belt import PROFILE_NAMES, named_profile

        if not os.path.exists(a.belt_profile) and a.belt_profile in PROFILE_NAMES:
            spec = named_profile(a.belt_profile)
        else:
            try:
                with open(a.belt_profile) as f:
                    spec = json.load(f)
            except (OSError, ValueError) as e:
                raise SystemExit(f"cannot read --belt-profile {a.belt_profile} (give a JSON file or one of "
                                 f"{', '.join(PROFILE_NAMES)}): {e}") from e
    if spec is None or task != "circle":
        return None
    from ..belt import make_profile

    try:
        make_profile(spec, 6.0)
    except (TypeError, ValueError) as e:
        raise SystemExit(f"invalid belt speed: {e}") from e
    return spec


def check_belt_task(a, task: str) -> None:
    """--belt-speed and --belt-profile need the circle task."""
    if (a.belt_speed is not None or a.belt_profile) and task == "table":
        raise SystemExit("--belt-speed and --belt-profile apply to --task circle only")


def fmt_rate(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.0f}%)" if n else "0/0"
