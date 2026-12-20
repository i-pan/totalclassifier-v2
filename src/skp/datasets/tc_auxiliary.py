"""Independently sampled centers with training-only aligned mask layers."""

import blosc2
import numpy as np

from skp.paths import project_path
from skp.tc.common import SHA
from skp.datasets.tc_clips import read_layers, warp_masks, collate
from skp.datasets.tc_triplet import Dataset as Triplet, Single


class Dataset(Triplet):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode)
        self.stack = cfg.stack_neighbors
        if self.role == "train":
            blosc2.set_nthreads(1)
            self.root = project_path("SKP_GENERATED_DATA_DIR", "tc_masks_v1")
            if (self.root / "complete").read_text() != SHA:
                raise ValueError("Wrong or incomplete mask cache")
            self.collate_fn = collate

    def __getitem__(self, key):
        if self.role != "train":
            return (
                super().__getitem__(key)
                if self.stack
                else Single.__getitem__(self, key)
            )
        matrix = np.full((2, 3), np.nan)
        row = super().__getitem__(key, matrix_out=matrix)
        assert np.isfinite(matrix).all()
        i, _, k = row["sample_id"].split("/")
        axis = row["plane"]
        shape = self.release.index[i]["shape"]
        nx, ny, nz = shape
        hw = ((nz, ny), (nz, nx), (ny, nx))[axis]
        layers = read_layers(self.root, i, axis, shape, int(k), 1, hw)
        if not self.stack:
            row["x"] = row["x"][1].copy()
        return dict(
            x=row["x"][None],
            y=row["y"][None],
            valid=row["valid"][None],
            plane=np.array([axis]),
            sample_id=[row["sample_id"]],
            masks=warp_masks(layers, matrix, self.size),
        )
