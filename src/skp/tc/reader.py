"""Map-style readers with native indexing and training-only, sequence-consistent transforms."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .store import LAYOUT, PLANES, ROOT, object_path, read_frames

DEFAULT_VERSION = "v1.0.0"


class Release:
    """Read exact HU and labels. Low-level reads deliberately allow inspecting ignored data."""

    def __init__(self, version=DEFAULT_VERSION, root=ROOT, expected_sha=None):
        self.root = Path(root)
        self.path = self.root / "versions" / version
        self.version = version
        data = (self.path / "manifest.json").read_bytes()
        self.fingerprint = hashlib.sha256(data).hexdigest()
        if self.fingerprint != (self.path / "SHA256").read_text().split()[0] or (
            expected_sha and expected_sha != self.fingerprint
        ):
            raise ValueError("Manifest fingerprint mismatch")
        self.manifest = json.loads(data)
        if (
            self.manifest["version"] != version
            or self.manifest["schema"] != 1
            or self.manifest["layout"] != LAYOUT
            or tuple(self.manifest["planes"]) != PLANES
        ):
            raise ValueError("Incompatible release")
        self.labels = tuple(self.manifest["labels"])
        self.index = json.loads((self.path / "index.json").read_text())
        self.metadata = {}
        for name in ("studies", "split"):
            with (self.path / "inputs" / (name + ".csv")).open() as f:
                for row in csv.DictReader(f):
                    self.metadata.setdefault(row["image_id"], {}).update(row)
        self._open()

    def _open(self):
        for key in ["usable", "offsets", "targets", "raw", "valid"]:
            setattr(
                self,
                key,
                np.load(self.path / (key + ".npy"), mmap_mode="r", allow_pickle=False),
            )

    def __reduce__(self):
        return (Release, (self.version, self.root, self.fingerprint))

    def bounds(self, i, plane):
        rec = self.index[i]
        axis = PLANES.index(plane)
        shape = rec["shape"]
        start = rec["start"] + sum(shape[:axis])
        return start, start + shape[axis]

    def annotations(self, i, plane, start=0, count=None):
        a, b = self.bounds(i, plane)
        if count is None:
            count = b - a - start
        if start < 0 or count <= 0 or start + count > b - a:
            raise IndexError((i, plane, start, count))
        sl = slice(a + start, a + start + count)
        result = {
            k: np.unpackbits(
                getattr(self, k)[sl], axis=1, count=len(self.labels), bitorder="little"
            ).view(bool)
            for k in ["targets", "valid", "raw"]
        }
        result["usable"] = self.usable[sl].copy()
        return result

    def read(self, i, plane, start=0, count=1):
        result = self.annotations(i, plane, start, count)
        rec = self.index[i]
        nx, ny, nz = rec["shape"]
        hw = {"sagittal": (nz, ny), "coronal": (nz, nx), "axial": (ny, nx)}[plane]
        offset = rec["offset_start"] + sum(rec["shape"][: PLANES.index(plane)]) + start
        result["hu"] = read_frames(
            object_path(self.root, rec["digest"]), self.offsets, offset, count, hw
        )
        result.update(
            image_id=i,
            plane=plane,
            indices=np.arange(start, start + count),
            role=rec["role"],
        )
        return result


def swap_map(labels):
    """Mirror anatomically paired class IDs, including numbered ribs."""
    return np.array(
        [
            labels.index(twin) if twin in labels else j
            for j, k in enumerate(labels)
            for twin in [
                k.replace("left", "right")
                if "left" in k
                else k.replace("right", "left")
            ]
        ]
    )


@dataclass(frozen=True)
class Transform:
    size: int = 256
    window: tuple = (-1000, 1500)
    angle: float = 6.0
    noise: float = 12.0
    z_blur: float = 1.25
    mirror_probability: float = 0.0

    def __post_init__(self):
        if (
            self.size <= 0
            or self.window[1] <= self.window[0]
            or not 0 <= self.mirror_probability <= 1
            or min(self.noise, self.z_blur, self.angle) < 0
        ):
            raise ValueError("Invalid transform parameters")

    def apply(self, sample, release, rng=None):
        """Use a shared spatial map for the clip. A fixed HU window maps to [0,1]."""
        train = rng is not None
        if train and sample["role"] != "train":
            raise ValueError("Augmentation is training only")
        i, plane = sample["image_id"], sample["plane"]
        images = sample["hu"]
        targets = sample["targets"].copy()
        valid = sample["valid"].copy()
        if (
            sample["role"] == "train"
            and plane != "axial"
            and i in release.manifest["corrupt_axial"]
        ):
            images = images.copy()
            for k in release.manifest["corrupt_axial"][i]:
                images[:, -1 - k, :] = -1024
        mirror = (
            train and plane != "sagittal" and rng.random() < self.mirror_probability
        )
        if mirror:
            images = images[:, :, ::-1]
            order = swap_map(release.labels)
            targets = targets[:, order].copy()
            valid = valid[:, order].copy()
            for name in ["atrial_appendage_left", "lung_middle_lobe_right"]:
                valid[:, release.labels.index(name)] = False
        theta = rng.uniform(-self.angle, self.angle) if train else 0.0
        bias = rng.uniform(-20.0, 20.0) if train else 0.0
        noise = rng.uniform(0.0, self.noise) if train else 0.0
        blur = (
            rng.uniform(0.35, self.z_blur)
            if train and self.z_blur > 0.35 and plane != "axial" and rng.random() < 0.35
            else 0.0
        )
        t, h, w = images.shape
        size = self.size
        lo, hi = self.window
        # Fit the entire rotated rectangle. No cropping of positive anatomy.
        c, s = np.abs([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))])
        scale = size / max(w * c + h * s, h * c + w * s)
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), theta, scale)
        matrix[:, 2] += np.array([size - w, size - h]) / 2
        output = np.empty((t, 1, size, size), np.float32)
        for j, frame in enumerate(images):
            f = frame.astype(np.float32)
            np.clip(f, lo, hi, out=f)
            if blur:
                kernel = cv2.getGaussianKernel(9, blur)
                f = cv2.sepFilter2D(f, -1, np.ones(1), kernel)
            if train:
                f += bias
                if noise:
                    f += rng.normal(0, noise, f.shape).astype("f")
            cv2.warpAffine(
                f, matrix, (size, size), dst=output[j, 0], borderValue=float(lo)
            )
        np.clip(output, lo, hi, out=output)
        output -= lo
        output /= hi - lo
        return {
            "image": output,
            "targets": targets.astype(np.float32),
            "valid": valid,
            "indices": sample["indices"].copy(),
            "image_id": i,
            "plane": plane,
            "mirrored": bool(mirror),
        }


def starts_for(usable, length):
    """Return all exact-length starts without a skipped slice or a study boundary."""
    if length > len(usable):
        return np.empty(0, np.int32)
    if length == 1:
        return np.flatnonzero(usable).astype(np.int32)
    bad = np.r_[0, np.cumsum(~usable)]
    return np.flatnonzero(bad[length:] == bad[:-length]).astype(np.int32)


class SliceDataset:
    """PyTorch-compatible map dataset. One item always has a time dimension, even at T=1."""

    def __init__(
        self,
        release=None,
        role="train",
        planes=PLANES,
        length=1,
        transform=Transform(),
        augment=False,
        seed=0,
    ):
        self.release = release if release is not None else Release()
        if role not in ("train", "dev", "reserve", "test") or (
            augment and role != "train"
        ):
            raise ValueError("Invalid dataset role or augmentation")
        if length < 1 or not isinstance(length, int):
            raise ValueError("length must be a positive integer")
        self.role = role
        self.length = length
        self.transform = transform
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.planes = tuple(planes)
        if not self.planes or len(set(self.planes)) != len(self.planes):
            raise ValueError("Choose distinct planes")
        self.ranges = {}
        self.blocks = []
        self.ends = []
        self.starts = []
        total = 0
        for plane in self.planes:
            offset = total
            for i, r in self.release.index.items():
                if r["role"] != role:
                    continue
                a, b = self.release.bounds(i, plane)
                valid = starts_for(self.release.usable[a:b], length)
                if not len(valid):
                    continue
                self.blocks.append((i, plane))
                total += len(valid)
                self.ends.append(total)
                self.starts.append(valid)
            if total == offset:
                raise ValueError(f"No {plane} windows of length {length} in {role}")
            self.ranges[plane] = (offset, total)
        self.ends = np.asarray(self.ends)
        self.starts = np.concatenate(self.starts)

    def __len__(self):
        return len(self.starts)

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return (
            *self.blocks[np.searchsorted(self.ends, index, side="right")],
            int(self.starts[index]),
        )

    def __getitem__(self, index):
        # The sampler passes the epoch and draw ID to persistent workers.
        epoch, draw, index = (
            index if isinstance(index, tuple) else (self.epoch, 0, int(index))
        )
        sample = self.release.read(*self.locate(index), self.length)
        rng = (
            np.random.default_rng([self.seed, epoch, index, draw])
            if self.augment
            else None
        )
        return self.transform.apply(sample, self.release, rng)


class BalancedSampler:
    """Shuffle windows per plane and cycle shorter lists. Every complete round visits each plane."""

    def __init__(self, dataset, rounds=None, seed=0):
        self.ranges = tuple(dataset.ranges.values())
        self.rounds = max(b - a for a, b in self.ranges) if rounds is None else rounds
        if self.rounds < 1:
            raise ValueError("rounds must be positive")
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.rounds * len(self.ranges)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        order = []
        for j in range(self.rounds):
            for k, (a, b) in enumerate(self.ranges):
                if j == 0:
                    order.append(None)
                if j % (b - a) == 0:
                    order[k] = rng.permutation(b - a) + a
            for k in rng.permutation(len(self.ranges)):
                a, b = self.ranges[k]
                yield self.epoch, j, int(order[k][j % (b - a)])
