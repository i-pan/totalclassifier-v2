from importlib import import_module

import numpy as np
import torch
from skp.configs.c08 import cfg as control
from skp.datasets.totalclassifier import WINDOWS, channel_plan
from scripts.tc_window_eval import slot_variants, slot_summary


def test_slot_draws():
    configs = [import_module(f"skp.configs.d0{i}").cfg for i in range(1, 6)]
    for c in configs:
        assert c.tc_control == "c08" and c.num_input_channels == 4
        assert c.backbone == control.backbone and c.target_order == control.target_order
        assert c.seed == control.seed and c.scheduler_params == control.scheduler_params
    counts = np.zeros((5, 3))
    seen = set()
    permutations = set()
    for i in range(2000):
        seed = [42, 0, i, i]
        rng = np.random.default_rng(seed + [4])
        u = rng.random()
        original = channel_plan(seed)
        a, b, c, d, e = [
            channel_plan(seed, k.shuffle_slots, k.arbitrary_window_prob)
            for k in configs
        ]
        for j, plan in enumerate([a, b, c, d, e]):
            counts[j, 0 if len(plan) == 4 else 1 if plan[0][1] else 2] += 1
        if u < 0.4:
            assert e == b
            assert original == a == c == d == list(enumerate(WINDOWS[:4]))
            assert sorted(slot for slot, _ in b) == list(range(4))
            assert [w for _, w in b] == list(WINDOWS[:4])
            permutations.add(tuple(slot for slot, _ in b))
        else:
            slot = int(rng.integers(4))
            assert original == ([(slot, WINDOWS[slot])] if u < 0.8 else [(0, None)])
            assert a == b and a[0][1] == original[0][1]
            assert c == (original if u < 0.6 else [(0, None)])
            assert d == [(a[0][0], c[0][1])]
            assert e == d
            seen.add((a[0][0], a[0][1]))
    assert len(seen) == 20 and len(permutations) == 24
    np.testing.assert_allclose(
        counts / 2000, [[0.4, 0.4, 0.2]] * 2 + [[0.4, 0.2, 0.4]] * 3, atol=0.04
    )


def test_slot_eval():
    x = torch.arange(5.0).reshape(1, 5, 1, 1)
    data = dict(slot_variants(x[:, :4], x[:, 4:]))
    assert len(data) == 21
    for j, name in enumerate(("broad", "soft", "lung", "bone", "brain")):
        for k in range(4):
            image = data[f"{name}_{k}"]
            assert image[0, k].item() == j and (image == 0.5).sum() == 3
    result = slot_summary(
        {key: {"equal": int(key[-1]) / 4} for key in data if key != "all"}
    )
    assert result["brain"] == dict(mean=0.375, worst=0, worst_slot=0, spread=0.75)
