import numpy as np
import torch
from skp.configs.f03 import cfg as f03
from skp.configs.f04 import cfg as f04
from skp.configs.f05 import cfg as f05
from skp.configs.f06 import cfg as f06
from skp.datasets.tc_triplet import Dataset
from skp.metrics.tc import TripletAP
from skp.tc.acquisition import Profile
from skp.tc.triplet_acquisition import axial_weights, profile, reformats


def test_slabs():
    thick = Profile(0.5, 5, 5)
    lo, w, miss = axial_weights([True] * 21, 10, False, thick)
    assert not miss.any()
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_allclose(w[1, 3:8], [0.05, 0.3, 0.3, 0.3, 0.05], atol=1e-6)
    np.testing.assert_allclose(w.sum(0)[1:-1], 0.3)
    assert w[0].argmax() + lo < 10 < w[2].argmax() + lo
    for drop in (False, True):
        lo, w, m = axial_weights([True] * 4 + [False] + [True] * 10, 7, drop, thick)
        assert lo == 5 and m.tolist() == [True, False, drop]
        np.testing.assert_array_equal(w[0], w[1])
        if drop:
            np.testing.assert_array_equal(w[2], w[1])
    lo, w, m = axial_weights([True], 0, False, thick)
    np.testing.assert_array_equal(w, np.ones((3, 1)))


def test_interpolated_neighbors():
    hu = np.broadcast_to(
        np.arange(3, dtype=np.int16)[:, None, None] * 30, (3, 20, 6)
    ).copy()
    for restore in (False, True):
        f = reformats(hu, (5, 6, 7), Profile(0.5, 5, 5), restore)
        assert f.shape == (3, 20 if restore else 6, 6)
        np.testing.assert_allclose(f.mean((1, 2)), [20, 30, 40], atol=1e-4)


def test_paired_inputs():
    datasets = [Dataset(cfg, "train") for cfg in (f03, f04, f05, f06)]
    counts = [0, 0]
    for a, b in datasets[0].ranges.values():
        for j in range(12):
            idx = (a + b) // 2 + j
            seed = [42, 1, j, idx]
            simulated = profile(seed) is not None
            flip = np.random.default_rng(seed + [12]).random() < 0.5
            counts[0] += simulated
            counts[1] += flip
            control, acq, rev, both = [d[1, j, idx] for d in datasets]
            for val in (acq, rev, both):
                assert val["sample_id"] == control["sample_id"]
                for k in ("y", "valid"):
                    np.testing.assert_array_equal(val[k], control[k])
                assert np.isfinite(val["x"]).all()
            step = -1 if flip else 1
            np.testing.assert_array_equal(control["x"][::step], rev["x"])
            np.testing.assert_array_equal(acq["x"][::step], both["x"])
            if not simulated:
                np.testing.assert_array_equal(acq["x"], control["x"])
    assert all(0 < n < 36 for n in counts)
    base, aug = Dataset(f03, "val"), Dataset(f06, "val")
    for i in (1, 23456, 78000):
        np.testing.assert_array_equal(base[i]["x"], aug[i]["x"])


def test_metrics():
    metric = TripletAP(f06)
    y = torch.tensor([[1.0], [0.0]] * 3).expand(6, 117)
    metric.update(
        {"logits": y, "single_logits": y, "reverse_logits": 1 - y},
        {"plane": torch.arange(3).repeat_interleave(2), "y": y},
    )
    scores = metric.compute()
    assert scores["reverse_map_macro"] == 0.5
    assert scores["map_macro"] == scores["single_map_macro"] == 1
