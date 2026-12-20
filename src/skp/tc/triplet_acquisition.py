"""Simulate one acquisition for all three views, anchored on the labeled center."""

import cv2
import numpy as np

from skp.tc.acquisition import GRID, Profile, slab_kernel


def profile(seed):
    rng = np.random.default_rng(seed + [10])
    u = rng.random()
    if u < 0.40:
        return None
    xy = rng.uniform(0.4, 1.0)
    if u < 0.65:
        step = thickness = rng.uniform(2, 3)
    elif u < 0.85:
        step = thickness = rng.uniform(4, 5)
    elif u < 0.95:
        thickness = rng.uniform(3, 5)
        step = rng.uniform(0.5, 0.85) * thickness
    else:
        step = rng.uniform(3, 5)
        thickness = rng.uniform(1.5, 0.85 * step)
    return Profile(xy, step, thickness)


def axial_weights(usable, k, drop, acq):
    """Integrate exact slab overlaps. Stop at the first invalid frame on each side."""
    radius = int(np.ceil((acq.interval + acq.thickness / 2) / GRID))
    lo = hi = k
    for _ in range(radius):
        if lo > 0 and usable[lo - 1]:
            lo -= 1
        if hi + 1 < len(usable) and usable[hi + 1]:
            hi += 1
    centers = np.array([-acq.interval, 0, acq.interval])
    missing = (centers < (lo - k) * GRID) | (centers > (hi - k) * GRID) | drop
    missing[1] = False
    centers[missing] = 0
    x = (np.arange(lo, hi + 1) - k) * GRID
    dist = x[None, :] - centers[:, None]
    overlaps = np.maximum(
        0,
        np.minimum(dist + GRID / 2, acq.thickness / 2)
        - np.maximum(dist - GRID / 2, -acq.thickness / 2),
    )
    weights = (overlaps / overlaps.sum(1, keepdims=True)).astype("f")
    return lo, weights, missing


def reformats(hu, indices, acq, restore):
    """Simulate z resolution vertically. Neighbors are spaced along x or y."""
    _, h, w = hu.shape
    rows = max(1, round(h * GRID / acq.interval))
    kernel = slab_kernel(acq.thickness)
    center = hu[indices[1] - indices[0]].astype("f")
    alpha = acq.xy / GRID
    frames = []
    for k in indices:
        f = cv2.addWeighted(
            hu[k - indices[0]], alpha, center, 1 - alpha, 0, dtype=cv2.CV_32F
        )
        f = cv2.sepFilter2D(
            f,
            cv2.CV_32F,
            np.ones(1, np.float32),
            kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        f = cv2.resize(f, (w, rows))
        if restore:
            f = cv2.resize(f, (w, h))
        frames.append(f)
    return np.stack(frames)
