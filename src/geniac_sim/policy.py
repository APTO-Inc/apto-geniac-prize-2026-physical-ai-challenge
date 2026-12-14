"""The policy interface used by the local evaluation (provisional until the submission format is published with
v1.0), and ready-made policies.

A policy is any object with two methods::

    class MyPolicy:
        def reset(self) -> None:
            ...  # called at the start of every episode
        def act(self, observation: dict) -> np.ndarray:
            ...  # called every 1/30 s; returns the 16-value action

``observation`` is the environment's observation: ``observation["state"]`` (16 floats) and
``observation["images"][camera]`` (uint8 RGB, native resolution) for the five camera images (4 cameras; the head
camera is a stereo pair, ``head_left`` and ``head_right``), and ``observation["depth"]["ceiling"]`` (uint16
millimetres, the ceiling camera's depth image). Nothing else (no object poses, no layout, no seed) is given to a
policy at evaluation.

``geniac-eval --policy`` accepts ``random``, ``expert`` (the scripted expert, for reference only: it reads the
simulator state), or ``<file.py or module>:<ClassName>`` (your class, constructed without arguments).
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np


class RandomPolicy:
    """Small random joint motions around the current pose and random gripper commands. Shows the interface."""

    def __init__(self, scale: float = 0.05, seed: int = 0):
        self.scale, self.rng = scale, np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, observation: dict) -> np.ndarray:
        a = observation["state"].astype(np.float64).copy()
        a[:14] += self.rng.normal(0.0, self.scale, 14)
        a[14:] = self.rng.uniform(0.0, 1.0, 2)
        return a.astype(np.float32)


class ExpertPolicy:
    """The scripted expert behind the policy interface. It reads the simulator state, so it is a reference, not a
    valid submission."""

    def __init__(self, env, **expert_kwargs):
        from .experts import make_expert

        self.expert = make_expert(env, **expert_kwargs)

    def reset(self) -> None:
        self.expert.reset()

    def act(self, observation: dict) -> np.ndarray:
        return self.expert.act(observation)


def load_policy(spec: str, env=None):
    """Build a policy from a ``--policy`` string (see the module docstring)."""
    if spec == "random":
        return RandomPolicy()
    if spec == "expert":
        return ExpertPolicy(env)
    if ":" in spec:
        where, name = spec.rsplit(":", 1)
        if where.endswith(".py"):
            mod_spec = importlib.util.spec_from_file_location(Path(where).stem, where)
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(where)
        return getattr(module, name)()
    raise ValueError(f"cannot load policy {spec!r}: use random, expert, <file.py>:<Class> or <module>:<Class>")
