"""Appearance randomisation: the mug colours by default; light direction and brightness and the table colour as an
option.

Drawn per episode from the episode's seed within ``AppearanceRanges``. Only rendering changes: the physics of an
episode is the same with any appearance. Modes (``GeniacEnv(appearance=...)``):

* ``True`` or ``"mugs"`` (the default): only the mug colours vary; the light and the table sheet keep the colours of
  Enactic's model;
* ``"all"``: the light direction and brightness and the table sheet colour vary too (for augmentation);
* ``False`` or ``None``: nothing varies.

Every mode draws the same random values in the same order (light, first mug, table, then the other mugs) and only
applies some of them, so a seed gives the same mug colours in every mode, and ``"all"`` gives the full look of
v0.1.0. The coasters and their red marks keep their colours. With several mugs each mug gets its own colour, drawn
after the other values, so the first mug, the light and the table look the same as in a one-mug episode of the same
seed.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass

import mujoco
import numpy as np

MODES = ("mugs", "all")  # what varies: the mug colours only, or the light and the table sheet too
MUG_KEYS = ("mug_rgb", "mug_rgbs")
LIGHT_KEYS = ("light_tilt_deg", "light_azimuth_deg", "brightness")


@dataclass
class AppearanceRanges:
    light_tilt_deg: tuple[float, float] = (0.0, 30.0)  # main light direction, from straight down ("all" only)
    light_azimuth_deg: tuple[float, float] = (-180.0, 180.0)  # ("all" only)
    brightness: tuple[float, float] = (0.7, 1.3)  # factor on Enactic's light intensities ("all" only)
    mug_hue: tuple[float, float] = (0.0, 1.0)  # HSV, each in [0, 1]
    mug_saturation: tuple[float, float] = (0.3, 0.9)
    mug_value: tuple[float, float] = (0.25, 0.85)
    table_hue: tuple[float, float] = (0.0, 1.0)  # ("all" only)
    table_saturation: tuple[float, float] = (0.0, 0.2)  # ("all" only)
    table_value: tuple[float, float] = (0.65, 0.97)  # ("all" only)


def ranges_from(override) -> AppearanceRanges:
    if override is None:
        return AppearanceRanges()
    if isinstance(override, AppearanceRanges):
        return override
    return AppearanceRanges(**{k: tuple(v) for k, v in dict(override).items()})


def mode_from(appearance) -> str | None:
    """The mode of ``GeniacEnv(appearance=...)``: "mugs", "all" or None (no randomisation)."""
    if appearance is True:
        return "mugs"
    if appearance is False or appearance is None:
        return None
    if appearance in MODES:
        return appearance
    raise ValueError(f'appearance must be True / "mugs", "all", or False / None, got {appearance!r}')


def sample(rng: np.random.Generator, r: AppearanceRanges, n_mugs: int = 1, mode: str = "all") -> dict:
    """One episode's look. ``mug_rgb`` is the colour of the first mug; with several mugs ``mug_rgbs`` holds the
    colour of every mug (the first is ``mug_rgb``). The values are always drawn in the same order; with
    ``mode="mugs"`` only the mug colours are kept."""
    u = lambda lo_hi: float(rng.uniform(*lo_hi))  # noqa: E731
    mug = lambda: list(colorsys.hsv_to_rgb(u(r.mug_hue), u(r.mug_saturation), u(r.mug_value)))  # noqa: E731
    look = {"light_tilt_deg": u(r.light_tilt_deg), "light_azimuth_deg": u(r.light_azimuth_deg),
            "brightness": u(r.brightness)}
    look["mug_rgb"] = mug()
    look["table_rgb"] = list(colorsys.hsv_to_rgb(u(r.table_hue), u(r.table_saturation), u(r.table_value)))
    if n_mugs > 1:  # drawn last: the values above are those of a one-mug episode with the same seed
        look["mug_rgbs"] = [look["mug_rgb"]] + [mug() for _ in range(n_mugs - 1)]
    if mode == "mugs":
        look = {k: v for k, v in look.items() if k in MUG_KEYS}
    elif mode != "all":
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return look


class Appearance:
    """Remembers the model's default look and applies a sampled one (or restores the default). A look without the
    light values keeps Enactic's light, one without ``table_rgb`` Enactic's table colour, one without ``mug_rgb``
    the mug model's colour."""

    def __init__(self, model: mujoco.MjModel, n_mugs: int = 1):
        m = model
        self.light = 0  # Enactic's directional light above the table
        self.default = {
            "light_dir": m.light_dir[self.light].copy(), "light_diffuse": m.light_diffuse[self.light].copy(),
            "light_specular": m.light_specular[self.light].copy(),
            "head_ambient": m.vis.headlight.ambient.copy(), "head_diffuse": m.vis.headlight.diffuse.copy(),
        }
        # materials of each mug: those of the visual geoms of the attached mug model ("mug<i>/" prefix), any model
        self.mats_of_mug = [_mug_materials(m, f"mug{k}/") for k in range(n_mugs)]
        self.mug_mats = [i for mats in self.mats_of_mug for i in mats]
        self.table_mat = m.mat("cell_white_sheet_mat").id
        self.default["mug_rgba"] = m.mat_rgba[self.mug_mats].copy()
        self.default["table_rgba"] = m.mat_rgba[self.table_mat].copy()

    def apply(self, model: mujoco.MjModel, look: dict | None) -> None:
        m, dft = model, self.default
        look = look or {}
        if "light_tilt_deg" in look:
            tilt, az = math.radians(look["light_tilt_deg"]), math.radians(look["light_azimuth_deg"])
            m.light_dir[self.light] = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt))
            b = look["brightness"]
            m.light_diffuse[self.light] = np.clip(dft["light_diffuse"] * b, 0.0, 1.0)
            m.light_specular[self.light] = np.clip(dft["light_specular"] * b, 0.0, 1.0)
            m.vis.headlight.ambient[:] = np.clip(dft["head_ambient"] * b, 0.0, 1.0)
            m.vis.headlight.diffuse[:] = np.clip(dft["head_diffuse"] * b, 0.0, 1.0)
        else:
            m.light_dir[self.light] = dft["light_dir"]
            m.light_diffuse[self.light] = dft["light_diffuse"]
            m.light_specular[self.light] = dft["light_specular"]
            m.vis.headlight.ambient[:] = dft["head_ambient"]
            m.vis.headlight.diffuse[:] = dft["head_diffuse"]
        m.mat_rgba[self.mug_mats] = dft["mug_rgba"]
        if "mug_rgb" in look:
            colours = look.get("mug_rgbs") or [look["mug_rgb"]] * len(self.mats_of_mug)
            for mats, rgb in zip(self.mats_of_mug, colours):
                for i in mats:
                    m.mat_rgba[i, :3] = rgb
        m.mat_rgba[self.table_mat] = dft["table_rgba"]
        if "table_rgb" in look:
            m.mat_rgba[self.table_mat, :3] = look["table_rgb"]


def _mug_materials(m: mujoco.MjModel, prefix: str) -> list[int]:
    """Materials (ascending ids) of the geoms of the bodies whose names start with ``prefix``."""
    bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(prefix)}
    return sorted({int(m.geom_matid[g]) for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_matid[g] >= 0})


def describe(look: dict | None) -> dict | None:
    """The look rounded to 4 decimals (for ``info`` and reports)."""

    def rnd(v):
        return round(v, 4) if isinstance(v, float) else [rnd(x) for x in v]

    return None if look is None else {k: rnd(v) for k, v in look.items()}
