"""Adapter for equal numbers of independently sampled and clip-supervised slices."""

from copy import copy
from skp.datasets.tc_clips import Dataset as Clips, collate


def unpack(packs):
    return collate([clip for pack in packs for clip in pack])


class Dataset(Clips):
    def __init__(self, cfg, mode):
        # Only the rank-to-native map is needed; the sampler provides lengths.
        base = copy(cfg)
        base.clip_lengths = (1,)
        super().__init__(base, mode)
        self.cfg = cfg
        if self.train:
            self.collate_fn = unpack

    def __getitem__(self, key):
        if not self.train:
            return super().__getitem__(key)
        epoch, draw, blocks = key
        pack = []
        for j, (rank, length) in enumerate(blocks):
            i, p, start = self.views[1].locate(rank)
            item = self.render(
                i,
                p,
                start,
                length,
                start,
                start + length,
                [self.cfg.seed, epoch, draw, j, rank],
            )
            pack.append(item)
        return pack
