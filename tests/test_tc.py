from itertools import islice
import numpy as np
import torch
from skp.configs.tc_baseline import baseline
from skp.datasets.totalclassifier import Dataset
from skp.tasks.samplers import PlaneSampler
from skp.losses.tc import MaskedBCE
from skp.tc.common import score


def test_release_sampling():
    c = baseline(True)
    d = Dataset(c, "train")
    s = PlaneSampler(d, c)
    assert len(s) == 384000
    keys = list(islice(s, 192))
    assert (
        np.bincount([list(d.ranges).index(d.locate(k)[1]) for _, _, k in keys]).tolist()
        == [64] * 3
    )
    x = d[keys[0]]
    assert x["x"].shape == (1, 256, 256) and x["y"].shape == (117,)
    np.testing.assert_array_equal(d[keys[0]]["x"], x["x"])
    s.set_epoch(1)
    assert next(iter(s))[2] != keys[0][2]
    assert d.release.annotations("s0086", "axial", 389, 1)["valid"].sum() == 116
    a, b = d.release.bounds("s2132", "axial")
    assert not d.release.usable[a:b][49]
    v = Dataset(c, "val")
    w = Dataset(baseline(False), "val")
    assert len(set(v.sample_ids)) == 79690 and v.sample_ids == w.sample_ids
    for k, _ in v.ranges.values():
        np.testing.assert_array_equal(v[k]["x"], w[k]["x"])
        assert v[k]["sample_id"] == v.sample_ids[k]
    for i, r in v.release.index.items():
        if r["role"] == "dev":
            for p in v.ranges:
                assert v.release.annotations(i, p)["valid"].all()


def test_mask():
    z = torch.zeros((1, 2), requires_grad=True)
    loss = MaskedBCE({})(
        {"logits": z}, {"y": torch.ones_like(z), "valid": torch.tensor([[True, False]])}
    )
    loss["loss"].backward()
    assert z.grad.tolist() == [[-0.5, 0.0]]


def test_planes():
    y = np.array([[0, 0], [1, 1]] * 4)
    z = y.copy()
    z[:4, 0] = 1
    m, _ = score(y, z, np.array([0] * 4 + [1] * 2 + [2] * 2), ["x", "vertebrae_L6"])
    assert np.isclose(m["map_macro_116"], 5 / 6)
    assert np.isclose(m["map_macro"], 11 / 12)


def test_geometry_matches_default_broad_input():
    from skp.tc.reference import prepare as original
    from skp.tc.geometry import prepare

    hu = np.random.default_rng(42).integers(-1500, 2100, (3, 361, 97), dtype=np.int16)
    np.testing.assert_allclose(
        prepare(hu, "broad_fit"), original(hu, "broad"), atol=1e-6
    )
    square = hu[:, :97, :]
    for window in ("soft", "broad"):
        np.testing.assert_array_equal(
            prepare(square, window + "_fit"), prepare(square, window + "_stretch")
        )
