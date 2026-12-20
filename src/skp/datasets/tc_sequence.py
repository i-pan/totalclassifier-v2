"""Isolated centers and ordered F01 triplets, with a separate halo for the stem."""

import numpy as np
from skp.datasets.tc_mixed import Dataset as Mixed


class Dataset(Mixed):
    def render(self, i, p, start, t, first, stop, seed):
        a, b = self.release.bounds(i, p)
        valid = self.release.usable[a:b]
        # A singleton training example must have no access to other images.
        neighbors = not self.train or t > 1
        lo = start - int(neighbors and start > 0 and valid[start - 1])
        end = start + t
        hi = end + int(neighbors and end < len(valid) and valid[end])
        row = super().render(i, p, lo, hi - lo, first, stop, seed)
        centers = np.arange(start, end) - lo
        indices = (centers[:, None] + np.arange(-1, 2)).clip(0, hi - lo - 1)
        row["x"] = row["x"][indices]
        if not self.train:
            row["left"] = first - start
        return row
