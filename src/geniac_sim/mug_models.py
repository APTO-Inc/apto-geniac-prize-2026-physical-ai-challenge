"""The mug models: what the scene, the scorer and the scripted experts need to know about each mug.

A model is a folder ``assets/objects/<name>/`` holding ``<name>.xml`` and its meshes, plus one ``MugModel`` entry in
``MODELS``. The MJCF has one body named ``<name>`` with a free joint, its frame at the centre of the bottom face, the
body axis along +Z and the handle along +X (the convention of the scorer and the layouts). Another model is added by
dropping its folder next to the others and adding one entry below; ``tests/test_mug_models.py`` checks every entry
against its MJCF (mass, height, size, reach, handle direction).

``GeniacEnv(task, mugs=...)`` chooses the models of an episode: None (the default model ``DEFAULT`` for every mug), a
model name (that model for every mug), a list with one entry per mug, or ``"random"`` (each mug's model drawn with the
episode's seed from the models that fit the layout ranges, see ``GeniacEnv.random_pool``; a list may also hold
``"random"`` for single mugs).

Each model lists the grasps the scripted experts may use (``Grasp``): a family (a pinch across the body, across the
handle, or across the wall at the rim with one finger inside), the pose of the grasp frame in the mug frame, and how
far the fingers open before they close. The experts take the pose from here; nothing in them depends on the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets" / "objects"

DEFAULT = "mug_hex"
RANDOM = "random"
FAMILIES = ("body", "handle", "rim")


@dataclass(frozen=True)
class Grasp:
    """One way the scripted experts pinch the mug: the pose of the grasp frame (``scene.GRASP_IN_EE_POS``: x out of
    the gripper, the approach direction; y the finger closing axis; z along the 55 mm width of the finger pads) in the
    mug frame, and the finger opening before the close.

    The pose is built in three steps. The hand is turned about the vertical to the heading ``-alpha_deg`` in the mug
    frame, so that in the world it points along the mug's yaw minus ``alpha_deg`` (0: the gripper comes from the side
    opposite the handle and points along it; 180: it comes from the handle's side). It is then pitched down about its
    closing axis by ``pitch_deg`` (0: gripper horizontal, fingers closing horizontally, pads upright; 90: gripper
    pointing straight down, the pads' width along the heading), and last turned about the pads' width axis by
    ``tilt_deg`` (positive turns the approach toward the closing axis). The grasp frame stands ``back``
    behind the mug's body axis along the heading, ``side`` to
    the left of the heading and ``height`` above the bottom face [m].

    ``family``: "body" (across the body; gripper horizontal), "handle" (across the handle strap: from outside the
    handle at alpha 180, or from above at alpha 0 or 180, the two turns of the hand) or "rim" (across the wall at the
    rim, one finger inside the mug, from above). ``open_gap``: the gap between the finger pads while the gripper
    approaches and after it lets go [m]; None opens the gripper fully (139 mm). The grasps of one model are told apart
    by their index in ``MugModel.grasps``."""

    alpha_deg: float
    back: float
    height: float
    family: str = "body"
    pitch_deg: float = 0.0
    side: float = 0.0
    open_gap: float | None = None
    tilt_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"grasp family must be one of {FAMILIES}, got {self.family!r}")
        if not 0.0 <= self.pitch_deg <= 90.0:
            raise ValueError(f"pitch_deg must be in [0, 90], got {self.pitch_deg!r}")

    def pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """Grasp-frame position [m] and orientation (w, x, y, z) in the mug frame."""
        h, p = math.radians(-self.alpha_deg), math.radians(self.pitch_deg)
        ch, sh = math.cos(h), math.sin(h)
        pos = (-self.back * ch - self.side * sh, -self.back * sh + self.side * ch, self.height)
        # quat_z(h) * quat_y(pitch) * quat_z(tilt)
        cz, sz, cy, sy = math.cos(h / 2), math.sin(h / 2), math.cos(p / 2), math.sin(p / 2)
        w, x, y, z = cz * cy, -sz * sy, cz * sy, sz * cy
        t = math.radians(self.tilt_deg) / 2
        ct, st = math.cos(t), math.sin(t)
        quat = (w * ct - z * st, x * ct + y * st, y * ct - x * st, z * ct + w * st)
        return pos, quat

    def label(self) -> str:
        """Short text for reports, e.g. 'body a-120', 'handle a180 p90'."""
        text = f"{self.family} a{self.alpha_deg:g}"
        text += f" p{self.pitch_deg:g}" if self.pitch_deg else ""
        return text + (f" t{self.tilt_deg:g}" if self.tilt_deg else "")


@dataclass(frozen=True)
class MugModel:
    """``height``: bottom face to rim [m] (the scorer's mug centre is at half of it; a handle may rise above the rim).
    ``mass`` [kg]. ``size``: extent along x (with the handle), y and z [m]. ``reach``: the largest horizontal distance
    of any part of the mug from its body axis [m]. ``base_reach``: the same for the parts no higher than the coaster's
    top (5 mm) above the bottom face [m]. The layout spacing must leave room for both (``tasks.spacing_problems``).
    ``grasps``: the pinches the scripted experts may use."""

    name: str
    description: str
    height: float
    mass: float
    size: tuple[float, float, float]
    reach: float
    grasps: tuple[Grasp, ...]
    base_reach: float | None = None  # None: the same as reach

    @property
    def xml(self) -> Path:
        return ASSETS / self.name / f"{self.name}.xml"

    @property
    def low_reach(self) -> float:
        return self.reach if self.base_reach is None else self.base_reach

    def grasp(self, alpha_deg: float, family: str = "body") -> Grasp:
        """The first grasp of ``family`` with this ``alpha_deg``."""
        for g in self.grasps:
            if g.alpha_deg == alpha_deg and g.family == family:
                return g
        raise ValueError(f"mug model {self.name!r} has no {family} grasp with alpha {alpha_deg!r}")


MODELS: dict[str, MugModel] = {m.name: m for m in (
    MugModel(
        name="mug_hex",
        description="hexagonal body, strap handle, 112 x 80 x 105 mm, 110 g",
        height=0.105, mass=0.110, size=(0.112, 0.080, 0.105), reach=0.0667,
        # Across two opposite flats of the hexagon, from either side; at -120, 120 and 180 the handle passes between
        # the open fingers.
        grasps=tuple(Grasp(a, back=0.022, height=0.055) for a in (-120.0, -60.0, 0.0, 60.0, 120.0, 180.0)),
    ),
    MugModel(
        name="teacup",
        description="round tapered body (radius 25 mm at the bottom, 41 mm at the rim), small loop handle, "
                    "105 x 82 x 60 mm, 105 g, glazed porcelain",
        height=0.060, mass=0.1049, size=(0.105, 0.082, 0.060), reach=0.0639,
        # Across the round body from any heading, every 15 deg; the 55 mm pads, centred 55 mm up, hold the upper
        # half of the cup up to the rim, where it is widest. Around +-90 one finger presses on the handle.
        grasps=tuple(Grasp(float(a), back=0.019, height=0.055) for a in range(-165, 181, 15)),
    ),
    MugModel(
        name="round_mug",
        description="straight round body, loop handle, 108 x 75 x 95 mm, 106 g, friction 0.8",
        height=0.0950, mass=0.1060, size=(0.1080, 0.0750, 0.0950), reach=0.0708,
        base_reach=0.0375,
        # Across the round body from any heading, every 15 deg, pads centred at 55 % of the height and 3 mm past the
        # axis.
        grasps=tuple(Grasp(float(a), back=0.0200, height=0.0522)
                     for a in range(-165, 181, 15)),
    ),
    MugModel(
        name="low_soup_mug",
        description="low wide body, small block handle, 141 x 117 x 72 mm, 448 g, glazed ceramic, friction 0.4",
        height=0.0720, mass=0.4482, size=(0.1409, 0.1167, 0.0720), reach=0.0828,
        base_reach=0.0465,
        # Across the 117 mm body, nearly centred, the gripper fully open (139 mm), pads 3 mm past the axis at 55 % of
        # the height; every 15 deg except 135 deg, where the scripted pick and place failed.
        grasps=tuple(Grasp(float(a), back=0.0114, height=0.0396)
                     for a in (-165.0, -150.0, -135.0, -120.0, -105.0, -90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0,
                               15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 150.0, 165.0, 180.0)),
    ),
    MugModel(
        name="frame_handle_mug",
        description="round body, large angular frame handle, 138 x 84 x 92 mm, 257 g, porcelain, matte glaze, "
                    "friction 0.6",
        height=0.0920, mass=0.2568, size=(0.1378, 0.0838, 0.0920), reach=0.0960,
        base_reach=0.0417,
        # Across the round body, pads 3 mm past the axis, centred at 75 % of the height when the gripper comes from
        # the handle's side or across it (|alpha| >= 90 deg) and at 55 % otherwise; -120, 135 and 150 deg are left
        # out (a finger on the handle).
        grasps=(
            *(Grasp(float(a), back=0.0186, height=0.0690)
              for a in (-165.0, -150.0, -135.0, -105.0, -90.0, 90.0, 105.0, 120.0, 165.0, 180.0)),
            *(Grasp(float(a), back=0.0186, height=0.0506)
              for a in (-75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0)),
        ),
    ),
    MugModel(
        name="soup_mug",
        description="wide bowl narrowing to the foot, loop handle, 152 x 121 x 89 mm, 320 g, porcelain, friction 0.4",
        height=0.0890, mass=0.3198, size=(0.1524, 0.1207, 0.0890), reach=0.0922,
        base_reach=0.0419,
        # Across the 121 mm bowl, centred, the gripper fully open (139 mm), pads 3 mm past the axis at 55 % of the
        # height (75 % at 150 deg); 135 and -120 deg are left out (a finger on the handle).
        grasps=(
            *(Grasp(float(a), back=0.0104, height=0.0490)
              for a in (-165.0, -150.0, -135.0, -105.0, -90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0,
                        45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 165.0, 180.0)),
            *(Grasp(float(a), back=0.0102, height=0.0668)
              for a in (150.0,)),
        ),
    ),
)}

NAMES: tuple[str, ...] = tuple(MODELS)


def get(name: str) -> MugModel:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"unknown mug model {name!r}; models are {', '.join(NAMES)}") from None


def resolve(mugs, n_mugs: int) -> tuple[str, ...]:
    """The model choice of each of ``n_mugs`` mugs from the ``mugs`` argument of ``GeniacEnv``: a model name or
    ``RANDOM`` per mug."""
    if mugs is None:
        return (DEFAULT,) * n_mugs
    if isinstance(mugs, str):
        mugs = [mugs] * n_mugs
    mugs = tuple(mugs)
    if len(mugs) != n_mugs:
        raise ValueError(f"mugs must name one model per mug ({n_mugs}), got {len(mugs)}: {mugs!r}")
    for name in mugs:
        if name != RANDOM:
            get(name)
    return mugs


def label(mugs) -> str:
    """Short text for file names and reports: '' for the default choice, else the names joined by '-'."""
    if mugs is None:
        return ""
    if isinstance(mugs, str):
        return mugs
    names = tuple(mugs)
    return names[0] if len(set(names)) == 1 else "-".join(names)


__all__ = ["DEFAULT", "RANDOM", "FAMILIES", "MODELS", "NAMES", "Grasp", "MugModel", "get", "resolve", "label"]
