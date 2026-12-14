"""Image helpers for training on smaller images.

The environment always renders camera images at their native resolution, and the evaluation renders all five images
that way. If you record or train on smaller images, shrink them with ``downscale`` both when you record and inside
your policy at evaluation, so the policy sees the same pixels in both.
"""

from __future__ import annotations

import numpy as np


def downscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Shrink an (H, W, 3) uint8 image by an integer factor (mean of each factor x factor block)."""
    if factor == 1:
        return img
    h, w, c = img.shape
    if h % factor or w % factor:
        raise ValueError(f"image {w}x{h} is not divisible by {factor}")
    small = img.reshape(h // factor, factor, w // factor, factor, c).astype(np.float32).mean(axis=(1, 3))
    return np.rint(small).astype(np.uint8)


def downscale_depth(depth: np.ndarray, factor: int) -> np.ndarray:
    """Shrink an (H, W, 1) uint16 depth image by an integer factor, keeping the centre pixel of each block
    (averaging would mix the near and far sides of an edge into a depth that exists nowhere)."""
    if factor == 1:
        return depth
    h, w = depth.shape[:2]
    if h % factor or w % factor:
        raise ValueError(f"depth image {w}x{h} is not divisible by {factor}")
    return np.ascontiguousarray(depth[factor // 2::factor, factor // 2::factor])
