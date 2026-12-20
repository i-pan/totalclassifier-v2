"""Exact passes over native usable slices for mixed center and clip training."""

import numpy as np


def runs(view, plane):
    """Half-open ranges of usable slice ranks, split on study boundaries and holes."""
    lo, hi = view.ranges[plane]
    offsets = np.flatnonzero(np.diff(view.starts[lo:hi]) != 1) + 1 + lo
    boundaries = np.unique(
        np.r_[lo, offsets, view.ends[(view.ends > lo) & (view.ends < hi)], hi]
    )
    return list(zip(boundaries[:-1].tolist(), boundaries[1:].tolist()))


def tiles(spans, lengths, rng):
    blocks = []
    for lo, hi in spans:
        width = int(rng.choice(lengths))
        stop = min(hi, lo + int(rng.integers(1, width + 1)))
        blocks.append((lo, stop - lo))
        blocks.extend((j, min(width, hi - j)) for j in range(stop, hi, width))
    rng.shuffle(blocks)
    return blocks


def stream(spans, lengths, seed, axis, epoch, steps, quota, single):
    """Reconstruct each epoch from its absolute slice offset, including partial tiles."""
    lo, hi = spans[0][0], spans[-1][1]
    cycle, skip = divmod(epoch * steps * quota, hi - lo)
    remaining = steps * quota
    while remaining:
        rng = np.random.default_rng([seed, axis, cycle, int(single), 31415])
        if single:
            order = rng.permutation(hi - lo)
            selected = order[skip : skip + remaining]
            for j in selected:
                yield lo + int(j), 1
            remaining -= len(selected)
        else:
            for start, size in tiles(spans, lengths, rng):
                if skip >= size:
                    skip -= size
                    continue
                take = min(remaining, size - skip)
                yield start + skip, take
                remaining -= take
                skip = 0
                if not remaining:
                    break
        cycle += 1
        skip = 0


def packs(blocks, quota):
    pack = []
    free = quota
    for i, n in blocks:
        while n:
            m = min(n, free)
            pack.append((i, m))
            free -= m
            i += m
            n -= m
            if free == 0:
                yield pack
                pack = []
                free = quota
    if pack:
        raise RuntimeError("Incomplete plane pack")


class CoverageSampler:
    """One item per plane per update. Each item contains both independent and ordered draws."""

    def __init__(self, dataset, cfg):
        self.epoch = 0
        self.steps = cfg.num_iterations_per_epoch
        self.seed = cfg.seed
        self.lengths = tuple(cfg.clip_lengths)
        self.quota = cfg.slice_batch_size // 6
        if (
            cfg.batch_size != 3
            or cfg.slice_batch_size % 6
            or self.quota <= 0
            or min(self.lengths) < 2
        ):
            raise ValueError(
                "Expected three packs, equal stream sizes and clip lengths >=2"
            )
        self.spans = [runs(dataset.views[1], p) for p in dataset.ranges]
        assert len(self.spans) == 3

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.steps * 3

    def __iter__(self):
        streams = []
        for axis, spans in enumerate(self.spans):
            streams.append(
                [
                    packs(
                        stream(
                            spans,
                            self.lengths,
                            self.seed,
                            axis,
                            self.epoch,
                            self.steps,
                            self.quota,
                            single,
                        ),
                        self.quota,
                    )
                    for single in (True, False)
                ]
            )
        for step in range(self.steps):
            for axis, (solo, clips) in enumerate(streams):
                yield self.epoch, step * 3 + axis, next(solo) + next(clips)
