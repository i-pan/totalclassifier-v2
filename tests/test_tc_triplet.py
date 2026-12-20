from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn
from skp.configs.d03 import cfg as d03
from skp.configs.f01 import cfg as f01
from skp.configs.f02 import cfg as f02
from skp.datasets.tc_triplet import Dataset, positions
from skp.datasets.totalclassifier import Dataset as Center
from skp.models.classification.tc import Net as Single
from skp.models.classification.tc_triplet import Net


def test_conv_equivalence():
    x = torch.randn(2, 3, 4, 32, 32, dtype=torch.double, requires_grad=True)
    flat = nn.Conv2d(12, 48, 4, stride=4).double()
    depth = nn.Conv3d(4, 48, (3, 4, 4), stride=(1, 4, 4)).double()
    with torch.no_grad():
        depth.weight.copy_(flat.weight.view(48, 3, 4, 4, 4).transpose(1, 2))
        depth.bias.copy_(flat.bias)
    a = flat(x.flatten(1, 2))
    b = depth(x.transpose(1, 2)).squeeze(2)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(
        torch.autograd.grad(a.square().sum(), x)[0],
        torch.autograd.grad(b.square().sum(), x)[0],
    )


def test_bounds():
    a = [True, True, True, False, True]
    assert positions(a, 0, False) == (0, 0, 1)
    assert positions(a, 1, False) == (0, 1, 2)
    assert positions(a, 1, True) == (1, 1, 1)
    assert positions(a, 2, False) == (1, 2, 2)
    assert positions(a, 4, False) == (4, 4, 4)
    assert positions([True], 0, False) == (0, 0, 0)


def test_native_neighbors():
    ds = Dataset(f01, "val")
    old = Center(d03, "val")
    assert ds.sample_ids == old.sample_ids
    for a, b in ds.ranges.values():
        for k in (a, a + 5, b - 1):
            row = ds[k]
            assert row["sample_id"] == old[k]["sample_id"]
            np.testing.assert_array_equal(row["y"], old[k]["y"])
            for j, pos in enumerate((max(k - 1, a), k, min(k + 1, b - 1))):
                np.testing.assert_array_equal(row["x"][j], old[pos]["x"])
    train = Dataset(f01, "train")
    train.drop = 1
    for i in [0, 1, 80, 3500, 72101]:
        x = train[1, 5, i]["x"]
        assert np.array_equal(x[0], x[1]) and np.array_equal(x[2], x[1])


@pytest.mark.parametrize("cfg", [f01, f02])
def test_center_init_and_gradient(cfg):
    cfg = deepcopy(cfg)
    cfg.pretrained = False
    x = torch.rand(3, 3, 4, 64, 64)
    torch.manual_seed(42)
    ref = Single(cfg).eval()
    torch.manual_seed(42)
    model = Net(cfg).eval()
    expected = ref({"x": x[:, 1]})["logits"]
    z = model({"x": x})["logits"]
    torch.testing.assert_close(z, expected)
    z.square().sum().backward()
    opt = torch.optim.SGD(model.parameters(), lr=0.0001)
    opt.step()
    single = model.predict(x[:, 1])
    torch.testing.assert_close(single, model.predict(x[:, 1:2].expand_as(x)))
    assert not torch.equal(model.predict(x), single)


@pytest.mark.parametrize("cfg", [f01, f02])
def test_short_stack_predictions(cfg):
    from skp.tc.triplet import stack_logits

    assert positions([True, True], 0, False) == (0, 0, 1)
    assert positions([True, True], 1, False) == (0, 1, 1)
    cfg = deepcopy(cfg)
    cfg.pretrained = False
    net = Net(cfg).eval()
    # Exercise real neighbor contributions even before any optimizer steps.
    with torch.no_grad():
        stem = net.backbone.stem_0
        if cfg.stem_mode == "stack":
            stem.weight.normal_(std=0.05)
        else:
            stem.depth.weight.normal_(std=0.05)
        frames = torch.rand(2, 4, 64, 64)
        expected = net.predict(torch.stack((frames[[0, 0, 1]], frames[[0, 1, 1]])))
        assert expected.shape == (2, 117)
        torch.testing.assert_close(stack_logits(net, frames), expected)
        torch.testing.assert_close(
            stack_logits(net, frames, 1), expected, atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            stack_logits(net, frames[:1]), net.predict(frames[:1])
        )


def test_short_schedule():
    from skp.configs.f03 import cfg as short

    assert short.num_epochs * short.num_iterations_per_epoch == 20000
    assert short.scheduler_params["warmup_steps"] == 1000
    assert f01.scheduler_params["warmup_steps"] == 1500
    restored = deepcopy(short)
    restored.num_epochs = f01.num_epochs
    restored.scheduler_params["warmup_steps"] = 1500
    assert vars(restored) == vars(f01)
