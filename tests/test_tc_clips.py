from importlib import import_module
from itertools import islice

import numpy as np
import torch

from skp.configs.e01 import cfg
from skp.datasets.tc_clips import Dataset, collate, warp_masks
from skp.models.classification.tc_clips import mask_targets
from skp.tasks.samplers import PlaneSampler


def test_plan():
    for i in range(1, 5):
        c = import_module(f"skp.configs.e0{i}").cfg
        assert c.with_context == (i % 2 == 0) and c.aux_masks == (i > 2)
        assert c.clip_lengths == cfg.clip_lengths and c.tc_control == "d03"
        assert c.batch_size == 24 and c.slice_batch_size == 192
        assert c.num_iterations_per_epoch == 2000 and c.num_epochs == 15
        assert c.arbitrary_window_prob == 0.4 and c.shuffle_slots == "none"
    ds = Dataset(cfg, "train")
    sampler = PlaneSampler(ds, cfg)
    assert len(sampler) == 48000
    for epoch in (0, 14):
        sampler.set_epoch(epoch)
        counts = dict.fromkeys(ds.ranges, 0)
        for _, j, idx in islice(sampler, 24):
            length = cfg.clip_lengths[j % 8]
            i, p, k = ds.locate(idx, length)
            assert ds.release.index[i]["role"] == "train"
            assert ds.release.annotations(i, p, k, length)["usable"].all()
            counts[p] += length
        assert list(counts.values()) == [64, 64, 64]


def test_dev_coverage():
    ds = Dataset(cfg, "val")
    ids = []
    for i, p, a, b, first, stop in ds.cores:
        assert a == max(0, first - 7) and 0 < stop - first <= 128 and b <= stop + 7
        ids.extend(f"{i}/{p}/{k}" for k in range(first, stop))
    assert ids == ds.sample_ids and len(set(ids)) == 79690
    batch = collate([ds[1]])
    assert len(batch["sample_id"]) == len(batch["y"]) == len(batch["valid"])
    assert len(batch["x"]) == sum(batch["lengths"])


def test_mask_overlap_and_affine():
    layers = np.zeros((2, 2, 8, 8), np.uint8)
    layers[:, 1, 1, 1] = [1, 117]
    layers[0, 0, 7, 7] = 55
    matrix = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, 0.0]])
    out = warp_masks(layers, matrix, 8)
    targets = mask_targets(
        torch.from_numpy(out.reshape(-1, 8, 8)), torch.tensor([0, 1, 0, 1]), 2, 117
    )
    assert targets.nonzero().tolist() == [[1, 0, 0, 1], [1, 116, 0, 1]]


def test_mask_validity():
    from skp.models.classification.tc_clips import mask_validity

    targets = torch.tensor([1, 0, 0, 1, 1], dtype=torch.bool).reshape(1, 5, 1, 1)
    y = torch.tensor([[1, 1, 0, 1, 0]])
    valid = torch.tensor([[True, True, True, False, True]])
    assert mask_validity(targets, y, valid).tolist() == [
        [True, False, True, False, False]
    ]
