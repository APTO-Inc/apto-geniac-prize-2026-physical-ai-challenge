"""Appearance randomisation: light direction and brightness, mug colour, table colour.

Drawn per episode from the episode's seed within ``AppearanceRanges`` (v0.1 draft; the official ranges are published
with v1.0, and evaluation stays inside the published ranges). Only rendering changes: the physics of an episode is
the same with any appearance. The coaster and its red mark keep their colours.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class AppearanceRanges:
    light_tilt_deg: tuple[float, float] = (0.0, 30.0)  # main light direction, from straight down
    light_azimuth_deg: tuple[float, float] = (-180.0, 180.0)
    brightness: tuple[float, float] = (0.7, 1.3)  # factor on Enactic's light intensities
    mug_hue: tuple[float, float] = (0.0, 1.0)  # HSV, each in [0, 1]
    mug_saturation: tuple[float, float] = (0.3, 0.9)
    mug_value: tuple[float, float] = (0.25, 0.85)
    table_hue: tuple[float, float] = (0.0, 1.0)
    table_saturation: tuple[float, float] = (0.0, 0.2)
    table_value: tuple[float, float] = (0.65, 0.97)


def ranges_from(override) -> AppearanceRanges:
    if override is None:
        return AppearanceRanges()
    if isinstance(override, AppearanceRanges):
        return override
    return AppearanceRanges(**{k: tuple(v) for k, v in dict(override).items()})


def sample(rng: np.random.Generator, r: AppearanceRanges) -> dict:
    u = lambda lo_hi: float(rng.uniform(*lo_hi))  # noqa: E731
    look = {"light_tilt_deg": u(r.light_tilt_deg), "light_azimuth_deg": u(r.light_azimuth_deg),
            "brightness": u(r.brightness)}
    look["mug_rgb"] = list(colorsys.hsv_to_rgb(u(r.mug_hue), u(r.mug_saturation), u(r.mug_value)))
    look["table_rgb"] = list(colorsys.hsv_to_rgb(u(r.table_hue), u(r.table_saturation), u(r.table_value)))
    return look


class Appearance:
    """Remembers the model's default look and applies a sampled one (or restores the default)."""

    def __init__(self, model: mujoco.MjModel):
        m = model
        self.light = 0  # Enactic's directional light above the table
        self.default = {
            "light_dir": m.light_dir[self.light].copy(), "light_diffuse": m.light_diffuse[self.light].copy(),
            "light_specular": m.light_specular[self.light].copy(),
            "head_ambient": m.vis.headlight.ambient.copy(), "head_diffuse": m.vis.headlight.diffuse.copy(),
        }
        self.mug_mats = [i for i in range(m.nmat) if m.mat(i).name.startswith("mug") and "mug_hex" in m.mat(i).name]
        self.table_mat = m.mat("cell_white_sheet_mat").id
        self.default["mug_rgba"] = m.mat_rgba[self.mug_mats].copy()
        self.default["table_rgba"] = m.mat_rgba[self.table_mat].copy()

    def apply(self, model: mujoco.MjModel, look: dict | None) -> None:
        m, dft = model, self.default
        if look is None:
            m.light_dir[self.light] = dft["light_dir"]
            m.light_diffuse[self.light] = dft["light_diffuse"]
            m.light_specular[self.light] = dft["light_specular"]
            m.vis.headlight.ambient[:] = dft["head_ambient"]
            m.vis.headlight.diffuse[:] = dft["head_diffuse"]
            m.mat_rgba[self.mug_mats] = dft["mug_rgba"]
            m.mat_rgba[self.table_mat] = dft["table_rgba"]
            return
        tilt, az = math.radians(look["light_tilt_deg"]), math.radians(look["light_azimuth_deg"])
        m.light_dir[self.light] = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt))
        b = look["brightness"]
        m.light_diffuse[self.light] = np.clip(dft["light_diffuse"] * b, 0.0, 1.0)
        m.light_specular[self.light] = np.clip(dft["light_specular"] * b, 0.0, 1.0)
        m.vis.headlight.ambient[:] = np.clip(dft["head_ambient"] * b, 0.0, 1.0)
        m.vis.headlight.diffuse[:] = np.clip(dft["head_diffuse"] * b, 0.0, 1.0)
        for i in self.mug_mats:
            m.mat_rgba[i, :3] = look["mug_rgb"]
        m.mat_rgba[self.table_mat, :3] = look["table_rgb"]


def describe(look: dict | None) -> dict | None:
    return None if look is None else {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v])
                                      for k, v in look.items()}

