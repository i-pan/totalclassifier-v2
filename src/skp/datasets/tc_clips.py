"""Aligned training clips and disjoint validation cores with temporal halos."""

from functools import lru_cache
import json
import blosc2
import cv2
import numpy as np
import torch

from skp.datasets.totalclassifier import augment, channel_plan, render_windows, window
from skp.paths import project_path
from skp.tc.common import PLANES, SHA, release
from skp.tc.reader import SliceDataset


@lru_cache(maxsize=128)
def metadata(root, i):
    meta = json.loads((root / (i + ".json")).read_text())
    if meta["sha"] != SHA:
        raise ValueError("Wrong mask release")
    return meta["depth"], meta["offsets"]


def read_layers(root, i, axis, shape, start, count, hw):
    depth, offsets = metadata(root, i)
    n = shape[axis]
    base = sum(shape[:axis]) * depth
    result = np.zeros((depth, count, *hw), dtype=np.uint8)
    with (root / (i + ".bin")).open("rb") as f:
        for j in range(depth):
            first = base + j * n + start
            pos = offsets[first : first + count + 1]
            f.seek(pos[0])
            raw = memoryview(f.read(pos[-1] - pos[0]))
            for t in range(count):
                if pos[t] != pos[t + 1]:
                    blosc2.decompress(
                        raw[pos[t] - pos[0] : pos[t + 1] - pos[0]], dst=result[j, t]
                    )
    return result


def warp_masks(layers, matrix, size):
    out = np.empty((*layers.shape[:2], size, size), dtype=np.uint8)
    for src, dst in zip(layers, out):
        for a, b in zip(src, dst):
            cv2.warpAffine(a, matrix, (size, size), dst=b, flags=cv2.INTER_NEAREST)
    return out


def collate(items):
    items = sorted(items, key=lambda d: len(d["x"]))
    batch = {
        k: torch.from_numpy(np.concatenate([d[k] for d in items]))
        for k in ("x", "y", "valid", "plane")
    }
    batch["sample_id"] = [s for d in items for s in d["sample_id"]]
    batch["lengths"] = [len(d["x"]) for d in items]
    if "left" in items[0]:
        assert len(items) == 1
        batch["left"] = items[0]["left"]
    if "masks" in items[0]:
        # Sparse layer/frame coordinates avoid padding all slices to maximum overlap depth.
        masks = []
        indices = []
        offset = 0
        for d in items:
            for j, layer in enumerate(d["masks"]):
                keep = np.flatnonzero(layer.any((1, 2))) if j else np.arange(len(layer))
                if len(keep):
                    masks.append(layer[keep])
                    indices.extend(keep + offset)
            offset += len(d["x"])
        batch["masks"] = torch.from_numpy(np.concatenate(masks))
        batch["mask_frames"] = torch.tensor(indices, dtype=torch.long)
    return batch


class Dataset:
    collate_fn = staticmethod(collate)

    def __init__(self, cfg, mode):
        cv2.setNumThreads(1)
        blosc2.set_nthreads(1)
        self.cfg = cfg
        self.train = mode == "train"
        self.release = release()
        self.size = cfg.image_height
        if self.train:
            self.views = {
                t: SliceDataset(self.release, "train", length=t)
                for t in sorted(set(cfg.clip_lengths))
            }
            self.ranges = self.views[1].ranges
            if cfg.aux_masks:
                self.root = project_path("SKP_GENERATED_DATA_DIR", "tc_masks_v1")
                if (self.root / "complete").read_text() != SHA:
                    raise ValueError("Mask cache incomplete")
        elif mode == "val":
            halo = cfg.get("temporal_halo", 7)
            self.cores = []
            self.sample_ids = []
            for p in PLANES:
                for i, r in self.release.index.items():
                    if r["role"] != "dev":
                        continue
                    n = r["shape"][PLANES.index(p)]
                    self.sample_ids.extend(f"{i}/{p}/{k}" for k in range(n))
                    for k in range(0, n, cfg.core_size):
                        stop = min(k + cfg.core_size, n)
                        self.cores.append(
                            (i, p, max(0, k - halo), min(n, stop + halo), k, stop)
                        )
            assert len(self.sample_ids) == 79690
        else:
            raise ValueError(mode)

    def __len__(self):
        return len(self.views[1]) if self.train else len(self.cores)

    def locate(self, index, t):
        # Map the native per-plane permutation onto that length's valid start ranks.
        for p, (lo, hi) in self.ranges.items():
            if lo <= index < hi:
                a, b = self.views[t].ranges[p]
                return self.views[t].locate(a + (index - lo) * (b - a) // (hi - lo))
        raise IndexError(index)

    def __getitem__(self, key):
        if self.train:
            epoch, draw, index = key if isinstance(key, tuple) else (0, 0, int(key))
            t = self.cfg.clip_lengths[draw % len(self.cfg.clip_lengths)]
            i, p, start = self.locate(index, t)
            first, stop = start, start + t
        else:
            i, p, start, end, first, stop = self.cores[key]
            t = end - start
        seed = [self.cfg.seed, epoch, draw, int(index)] if self.train else None
        return self.render(i, p, start, t, first, stop, seed)

    def render(self, i, p, start, t, first, stop, seed):
        axis = PLANES.index(p)
        d = self.release.read(i, p, start, t)
        hu = d["hu"]
        core = slice(first - start, stop - start)
        result = {
            "sample_id": [f"{i}/{p}/{k}" for k in range(first, stop)],
            "y": d["targets"][core].astype("f"),
            "valid": d["valid"][core],
            "plane": np.full(stop - first, axis, dtype=np.int64),
        }
        if not self.train:
            result["left"] = first - start
            result["x"] = np.stack([render_windows(h, self.size) for h in hu])
            return result
        assert d["usable"].all()
        if p != "axial":
            for z in self.release.manifest["corrupt_axial"].get(i, []):
                hu[:, -1 - z] = -1024
        x = np.full((t, 4, self.size, self.size), 0.5, dtype="f")
        matrix = np.empty((2, 3), dtype=float)
        for slot, fixed in channel_plan(
            seed, self.cfg.shuffle_slots, self.cfg.arbitrary_window_prob
        ):
            if fixed is None:
                lo, width = window(hu, np.random.default_rng(seed + [1]))
                fixed = (lo + width / 2, width)
            for j, h in enumerate(hu):
                x[j, slot] = augment(
                    h,
                    p,
                    np.random.default_rng(seed),
                    None,
                    True,
                    "stretch",
                    size=self.size,
                    fixed_window=fixed,
                    matrix_out=matrix,
                    noise_rng=np.random.default_rng(seed + [7, j]),
                )[0]
        result["x"] = x
        if self.cfg.aux_masks:
            layers = read_layers(
                self.root,
                i,
                axis,
                self.release.index[i]["shape"],
                start,
                t,
                hu.shape[1:],
            )
            result["masks"] = warp_masks(layers, matrix, self.size)
        return result
