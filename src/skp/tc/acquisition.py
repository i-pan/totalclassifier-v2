"""Simulated axial acquisitions anchored to the original target slice."""

from typing import NamedTuple
import cv2
import numpy as np

GRID = 1.5


class Profile(NamedTuple):
    xy: float
    interval: float
    thickness: float


# Fixed stress tests. Only the final paired control uses known spacing.
SCENARIOS = {
    "clean": None,
    "thin": Profile(0.7, 0.625, 0.75),
    "routine": Profile(0.8, 3, 3),
    "thick": Profile(0.8, 5, 5),
    "head": Profile(0.45, 5, 5),
    "extreme": Profile(0.4, 8, 8),
    "head_corrected": Profile(0.45, 5, 5),
}


def sample_profile(rng):
    u = rng.random()
    if u < 0.40:
        return None
    if u < 0.55:
        xy = rng.uniform(0.4, 1)
        dz = rng.uniform(0.5, 1.5)
        thickness = rng.uniform(dz, min(2 * dz, 2))
    elif u < 0.75:
        xy = rng.uniform(0.55, 1.5)
        dz = rng.uniform(1.5, 3.5)
        thickness = rng.uniform(0.85, 1.2) * dz
    elif u < 0.95:
        xy = rng.uniform(0.35, 0.6) if rng.random() < 0.5 else rng.uniform(0.6, 1.2)
        dz = rng.uniform(3.5, 5.5)
        thickness = rng.uniform(0.85, 1.15) * dz
    else:
        dz = rng.uniform(5.5, 8)
        xy = rng.uniform(dz / 16, 0.65)
        thickness = rng.uniform(5.5, 8)
    return Profile(xy, dz, thickness)


def slab_kernel(thickness):
    # Fractional voxel overlap with a centered rectangular slab.
    radius = max(0, int(np.ceil((thickness / GRID - 1) / 2)))
    pos = np.arange(-radius, radius + 1) * GRID
    overlap = np.minimum(pos + GRID / 2, thickness / 2) - np.maximum(
        pos - GRID / 2, -thickness / 2
    )
    return (overlap / overlap.sum()).astype("f")


def axial(data, i, k, weights):
    radius = len(weights) // 2
    lo = max(0, k - radius)
    hi = min(data.index[i]["shape"][2], k + radius + 1)
    frames = data.read(i, "axial", lo, hi - lo)
    w = weights[lo - k + radius : hi - k + radius].copy()
    for bad in data.manifest["corrupt_axial"].get(i, []):
        if lo <= bad < hi:
            w[bad - lo] = 0
    if w.sum() == 0:
        raise ValueError("Invalid slab center")
    return np.einsum("i,ijk->jk", w / w.sum(), frames["hu"], dtype=np.float32)


def acquire(data, i, p, k, d, profile, mode):
    """Return a plane and its apparent height/width multiplier.
    Geometry alone changes the affine. Resolution alone restores physical extent.
    Combined simulates native array dimensions before model resizing.
    """
    hu = d["hu"][0]
    if p != "axial":
        for z in data.manifest["corrupt_axial"].get(i, []):
            hu[-1 - z] = -1024
    if profile is None:
        return hu, 1.0
    xy, dz, t = profile
    if mode == "geometry":
        return hu, 1.0 if p == "axial" else xy / dz
    if mode not in ("resolution", "combined"):
        raise ValueError(mode)
    weights = slab_kernel(t)
    h, w = hu.shape
    if p == "axial":
        if len(weights) > 1:
            hu = axial(data, i, k, weights)
        if mode == "resolution":
            return hu, 1.0
        rows = max(1, round(h * GRID / xy))
    else:
        if len(weights) > 1:
            hu = cv2.sepFilter2D(
                hu,
                cv2.CV_32F,
                np.ones(1, np.float32),
                weights,
                borderType=cv2.BORDER_REPLICATE,
            )
        rows = max(1, round(h * GRID / dz))
        if mode == "resolution":
            return cv2.resize(cv2.resize(hu, (w, rows)), (w, h)), 1.0
    return cv2.resize(hu, (max(1, round(w * GRID / xy)), rows)), 1.0


def affine(h, w, resize, ratio=1.0, angle=0.0, zoom=1.0, size=256):
    if resize == "stretch":
        ratio = w / h
    elif resize != "fit":
        raise ValueError(resize)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rot = np.array([[c, s * ratio], [-s, c * ratio]])
    extent = np.abs(rot) @ np.array([w, h])
    scale = size / max(extent) * zoom
    linear = rot * scale
    return np.column_stack(
        [linear, (size - 1) / 2 - linear @ np.array([(w - 1) / 2, (h - 1) / 2])]
    ), extent * scale


def render(hu, resize, ratio=1.0, *, size=256):
    matrix, _ = affine(*hu.shape, resize, ratio, size=size)
    image = np.clip(hu.astype("f"), -1000, 1500)
    return (
        (cv2.warpAffine(image, matrix, (size, size), borderValue=-1000) + 1000) / 2500
    )[None]
