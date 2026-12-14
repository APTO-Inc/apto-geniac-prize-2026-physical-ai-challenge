"""Overview images and mp4 files for looking at episodes (not used by the policy or the scorer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .scene import CAMERAS

TILE = (426, 240)  # (width, height) of one tile in the overview


def _tile(img: np.ndarray, label: str | None = None) -> np.ndarray:
    w, h = TILE
    im = Image.fromarray(img)
    scale = min(w / im.width, h / im.height)
    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.BOX)
    out = Image.new("RGB", (w, h))
    out.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    if label:
        from PIL import ImageDraw

        ImageDraw.Draw(out).text((6, 4), label, fill=(255, 255, 0))
    return np.asarray(out)


def overview(env, images: dict | None = None, external: bool = True) -> np.ndarray:
    """3 x 2 grid: the five task camera images and a free view of the scene, with labels (1278 x 480)."""
    from .env import OVERVIEW_EYE

    if images is None:
        last = (env._last_obs or {}).get("images", {})
        images = {c: last[c] if c in last else env.render_camera(c) for c in CAMERAS}
    tiles = [_tile(images[c], c) for c in ("head_left", "head_right", "ceiling", "wrist_left", "wrist_right")]
    if external:
        eye, target = OVERVIEW_EYE[env.task.name]
        tiles.append(_tile(env.render_free(eye, target), f"{env.task.name}  t={env.steps / 30:.1f}s"))
    else:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])


class Mp4Writer:
    """H.264 mp4 at 30 fps via PyAV."""

    def __init__(self, path: str | Path, fps: int = 30, crf: int = 23):
        import av

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": str(crf)}
        self._sized = False

    def add(self, frame: np.ndarray) -> None:
        import av

        h, w = frame.shape[:2]
        h2, w2 = h - h % 2, w - w % 2
        if not self._sized:
            self.stream.width, self.stream.height = w2, h2
            self._sized = True
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame[:h2, :w2]), format="rgb24")
        for pkt in self.stream.encode(vf):
            self.container.mux(pkt)

    def close(self) -> None:
        for pkt in self.stream.encode():
            self.container.mux(pkt)
        self.container.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
