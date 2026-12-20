"""Sample independent centers and fetch native neighbors without crossing stack gaps."""

import numpy as np
from skp.datasets.totalclassifier import (
    Dataset as Single,
    augment,
    channel_plan,
    render_windows,
    window,
)
from skp.tc.common import PLANES
from skp.tc.triplet_acquisition import axial_weights, profile, reformats


def positions(usable, k, drop):
    if drop:
        return k, k, k
    return (
        k - 1 if k > 0 and usable[k - 1] else k,
        k,
        k + 1 if k + 1 < len(usable) and usable[k + 1] else k,
    )


class Dataset(Single):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode)
        assert self.channels == 4 and self.acquisition == "none" and self.random_window
        self.drop = cfg.neighbor_dropout
        self.simulate = cfg.get("triplet_acquisition", False)
        self.reverse_probability = cfg.get("reverse_probability", 0.0)

    def __getitem__(self, key, matrix_out=None):
        epoch, draw, index = key if isinstance(key, tuple) else (0, 0, key)
        i, p, k = self.locate(index)
        seed = [self.seed, epoch, draw, int(index)]
        train = self.role == "train"
        drop = train and np.random.default_rng(seed + [8]).random() < self.drop
        a, b = self.release.bounds(i, p)
        indices = positions(self.release.usable[a:b], k, drop)
        missing = [t == k and j != 1 for j, t in enumerate(indices)]
        lo, _, hi = indices
        acq = profile(seed) if train and self.simulate else None
        if acq and p == "axial":
            lo, weights, missing = axial_weights(self.release.usable[a:b], k, drop, acq)
            hi = lo + weights.shape[1] - 1
        d = self.release.read(i, p, lo, hi - lo + 1)
        hu = d["hu"]
        if train and p != "axial":
            for z in self.release.manifest["corrupt_axial"].get(i, []):
                hu[:, -1 - z] = -1024
        center = k - lo
        if acq:
            if p == "axial":
                hu = np.einsum("ij,jhw->ihw", weights, hu, dtype=np.float32)
            else:
                restore = np.random.default_rng(seed + [11]).random() < 0.5
                hu = reformats(hu, indices, acq, restore)
            views = hu
        else:
            views = [hu[t - lo] for t in indices]
        x = np.empty((3, 4, self.size, self.size), dtype="f")
        if train:
            x.fill(0.5)
            for slot, fixed in channel_plan(
                seed, self.shuffle_slots, self.arbitrary_window_prob
            ):
                if fixed is None:
                    low, width = window(views[1], np.random.default_rng(seed + [1]))
                    fixed = (low + width / 2, width)
                for j in (1, 0, 2):
                    if missing[j]:
                        x[j, slot] = x[1, slot]
                    else:
                        x[j, slot] = augment(
                            views[j],
                            p,
                            np.random.default_rng(seed),
                            None,
                            True,
                            "stretch",
                            size=self.size,
                            fixed_window=fixed,
                            neighbor_noise_seed=None if j == 1 else seed + [9, j],
                            matrix_out=matrix_out if j == 1 else None,
                        )[0]
            if (
                self.reverse_probability
                and np.random.default_rng(seed + [12]).random()
                < self.reverse_probability
            ):
                x = x[::-1].copy()
        else:
            for j in (1, 0, 2):
                x[j] = x[1] if missing[j] else render_windows(views[j], self.size)
        return {
            "x": x,
            "y": d["targets"][center].astype("f"),
            "valid": d["valid"][center],
            "plane": PLANES.index(p),
            "sample_id": f"{i}/{p}/{k}",
        }
