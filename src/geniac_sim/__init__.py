"""GENIAC-PRIZE 2026 APTO challenge qualifier: MuJoCo task environments for the OpenArm v2 Cell.

Importing the package registers the Gymnasium environments ``geniac/Table-v0`` and ``geniac/Circle-v0``.
"""

import os
import sys

# Headless rendering on Linux: EGL (any GPU). Set MUJOCO_GL=osmesa for machines without a GPU.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from gymnasium.envs.registration import register  # noqa: E402

__version__ = "1.0.0"

register(id="geniac/Table-v0", entry_point="geniac_sim.env:GeniacEnv", kwargs={"task": "table"})
register(id="geniac/Circle-v0", entry_point="geniac_sim.env:GeniacEnv", kwargs={"task": "circle"})

TASKS = ("table", "circle")
ENV_IDS = {"table": "geniac/Table-v0", "circle": "geniac/Circle-v0"}
