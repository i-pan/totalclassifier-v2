import numpy as np
import torch

from skp.configs.g03 import cfg
from skp.datasets.tc_sequence import Dataset
from skp.models.classification.tc_sequence import Net


def test_independent_and_overlap():
    ds = Dataset(cfg, "train")
    i, p, start = ds.views[1].locate(15)
    a = ds.render(i, p, start, 1, start, start + 1, [42])
    np.testing.assert_array_equal(a["x"][0, 0], a["x"][0, 1])
    np.testing.assert_array_equal(a["x"][0, 1], a["x"][0, 2])
    b = ds.render(i, p, start, 8, start, start + 8, [42])
    np.testing.assert_array_equal(b["x"][:-1, 1:], b["x"][1:, :2])
    assert len(b["y"]) == len(b["x"]) == 8


def test_temporal_halo_and_bypass():
    net = Net(cfg).eval()
    with torch.no_grad():
        net.context.out.weight.normal_(std=0.1)
        x = torch.randn(1, 280, net.linear.in_features)
        z = net.linear(x)
        y = net.context(x, z)
        torch.testing.assert_close(net.context.chunked(x, z), y)
        grouped = net.correct(x[0], z[0], [1, 1, 139, 139])
        torch.testing.assert_close(grouped[:2], z[0, :2])
        torch.testing.assert_close(
            grouped[2:141], net.context(x[:, 2:141], z[:, 2:141])[0]
        )
