import cv2
from skp.tc.acquisition import acquire, affine, render, sample_profile
import numpy as np
from skp.tc.reader import SliceDataset, Transform
from skp.tc.common import release, PLANES

WINDOWS = (
    (250, 2500),
    (50, 400),
    (-600, 1500),
    (400, 1800),
    (40, 80),
    (60, 150),
    (200, 700),
)
PROBS = (0.30, 0.20, 0.15, 0.15, 0.05, 0.05, 0.05, 0.05)


def window(hu, rng):
    index = rng.choice(8, p=PROBS)
    for _ in range(4):
        if index == 7:
            level = rng.uniform(-500, 500)
            width = np.exp(rng.uniform(np.log(150), np.log(3000)))
        else:
            level, width = WINDOWS[index]
            if rng.random() < 0.5:
                level += rng.uniform(-0.10, 0.10) * width
                width *= rng.uniform(0.8, 1.2)
        lo = level - width / 2
        if min(float(hu.max()), lo + width) - max(float(hu.min()), lo) > 0.02 * width:
            return lo, width
    return -1000, 2500


def augment(
    hu,
    plane,
    rng,
    win_rng,
    random_window,
    resize="fit",
    ratio=1.0,
    *,
    size=256,
    fixed_window=None,
    matrix_out=None,
    noise_rng=None,
    neighbor_noise_seed=None,
):
    if fixed_window is None:
        lo, width = window(hu, win_rng) if random_window else (-1000, 2500)
    else:
        level, width = fixed_window
        lo = level - width / 2
    f = np.clip((hu.astype("f") - float(lo)) / float(width), 0, 1)
    if plane != "axial" and rng.random() < 0.30:
        f = cv2.sepFilter2D(
            f, -1, np.ones(1), cv2.getGaussianKernel(11, rng.uniform(0.4, 1.5))
        )
    if rng.random() < 0.20:
        scale = rng.uniform(0.6, 0.9)
        f = cv2.resize(
            cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            f.shape[::-1],
        )
    h, w = f.shape
    angle = rng.uniform(-7, 7) if rng.random() < 0.5 else 0.0
    zoom = rng.uniform(0.85, 1) if rng.random() < 0.3 else 1.0
    matrix, extent = affine(h, w, resize, ratio, angle, zoom, size)
    if rng.random() < 0.3:
        matrix[:, 2] += rng.uniform(-1, 1, 2) * np.clip(
            (size - extent) / 2, 0, size * 0.05
        )
    if matrix_out is not None:
        matrix_out[:] = matrix
    f = cv2.warpAffine(f, matrix, (size, size))
    if rng.random() < 0.2:
        noise = (rng if noise_rng is None else noise_rng).standard_normal(
            f.shape, dtype=np.float32
        )
        # Preserve D03's RNG position for subsequent shared intensity transforms.
        if neighbor_noise_seed is not None:
            noise = np.random.default_rng(neighbor_noise_seed).standard_normal(
                f.shape, dtype=np.float32
            )
        f += noise * rng.uniform(0.005, 0.025)
        np.clip(f, 0, 1, out=f)
    if rng.random() < 0.15:
        np.power(f, rng.uniform(0.8, 1.25), out=f)
    if rng.random() < 0.5:
        f = np.rint(f * 255) / 255
    if rng.random() < 0.1:
        f = cv2.GaussianBlur(f, (5, 5), rng.uniform(0.3, 0.8))
    return f[None].astype("f", copy=False)


def channel_plan(seed, shuffle="none", arbitrary=0.2):
    """Keep selection independent of slot randomization for paired comparisons."""
    if shuffle not in ("none", "single", "all") or arbitrary not in (0.2, 0.4):
        raise ValueError((shuffle, arbitrary))
    rng = np.random.default_rng(seed + [4])
    u = rng.random()
    if u < 0.4:
        slots = (
            np.random.default_rng(seed + [5]).permutation(4)
            if shuffle == "all"
            else range(4)
        )
        return list(zip(slots, WINDOWS[:4]))
    source = int(rng.integers(4)) if u < 1 - arbitrary else None
    slot = source if source is not None else 0
    if shuffle != "none":
        slot = int(np.random.default_rng(seed + [5]).integers(4))
    return [(slot, WINDOWS[source] if source is not None else None)]


def render_windows(hu, size=256):
    matrix, _ = affine(*hu.shape, "stretch", size=size)
    out = np.empty((4, size, size), dtype="f")
    hu = hu.astype("f")
    for j, (level, width) in enumerate(WINDOWS[:4]):
        f = np.clip((hu - (level - width / 2)) / width, 0, 1)
        cv2.warpAffine(f, matrix, (size, size), dst=out[j])
    return out


def pack_window(x, slot=0):
    """Place a prewindowed [0,1] image into its slot. Missing inputs normalize to zero."""
    if x.ndim != 2 or not 0 <= slot < 4:
        raise ValueError("Expected 2-D input and a slot in [0,3]")
    out = np.full((4, *x.shape), 0.5, dtype="f")
    out[slot] = x
    return out


def acquisition_profile(mode, plane, seed):
    if mode == "none" or (mode == "half_reformats" and plane == "axial"):
        return None
    if (
        mode in ("half", "half_reformats")
        and np.random.default_rng(seed + [3]).random() >= 0.5
    ):
        return None
    return sample_profile(np.random.default_rng(seed + [2]))


class Dataset(SliceDataset):
    collate_fn = None

    def __init__(self, cfg, mode):
        if mode not in ("train", "val"):
            raise ValueError(mode)
        cv2.setNumThreads(1)
        super().__init__(
            release(), role="train" if mode == "train" else "dev", seed=cfg.seed
        )
        self.size = cfg.image_height
        self.channels = cfg.num_input_channels
        if self.size != cfg.image_width or self.channels not in (1, 4):
            raise ValueError("Expected square inputs with one or four channels")
        if (self.channels == 4 or self.size != 256) and cfg.get(
            "resize_mode", "fit"
        ) != "stretch":
            raise ValueError("Input screen requires stretch")
        self.random_window = cfg.random_window
        self.shuffle_slots = cfg.get("shuffle_slots", "none")
        self.arbitrary_window_prob = cfg.get("arbitrary_window_prob", 0.2)
        self.acquisition = cfg.get("acquisition", "none")
        self.resize_mode = cfg.get("resize_mode", "fit")
        if mode == "val":
            self.sample_ids = [
                f"{i}/{p}/{k}"
                for i, p in self.blocks
                for k in range(self.release.index[i]["shape"][PLANES.index(p)])
            ]
            assert len(self.sample_ids) == len(self) == 79690

    def __getitem__(self, key):
        epoch, draw, index = key if isinstance(key, tuple) else (0, 0, key)
        i, p, k = self.locate(index)
        d = self.release.read(i, p, k)
        if self.role == "train":
            seed = [self.seed, epoch, draw, int(index)]
            profile = acquisition_profile(self.acquisition, p, seed)
            mode = (
                "combined"
                if self.acquisition in ("half", "half_reformats")
                else self.acquisition
            )
            hu, ratio = acquire(self.release, i, p, k, d, profile, mode)
            x = np.full((self.channels, self.size, self.size), 0.5, dtype="f")
            plan = (
                channel_plan(seed, self.shuffle_slots, self.arbitrary_window_prob)
                if self.channels == 4
                else [(0, None)]
            )
            # Replaying both RNGs keeps all available channels spatially aligned.
            for slot, fixed in plan:
                x[slot] = augment(
                    hu,
                    p,
                    np.random.default_rng(seed),
                    np.random.default_rng(seed + [1]),
                    self.random_window,
                    self.resize_mode,
                    ratio,
                    size=self.size,
                    fixed_window=fixed,
                )[0]
        elif self.channels == 4:
            x = render_windows(d["hu"][0], self.size)
        elif self.resize_mode == "stretch":
            x = render(d["hu"][0], "stretch", size=self.size)
        else:
            x = Transform().apply(d, self.release)["image"][0]
        return {
            "x": x,
            "y": d["targets"][0].astype("f"),
            "valid": d["valid"][0],
            "plane": PLANES.index(p),
            "sample_id": f"{i}/{p}/{k}",
        }
