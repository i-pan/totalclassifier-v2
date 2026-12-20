import numpy as np
import torch

from skp.configs.h01 import cfg as h01
from skp.configs.h02 import cfg as h02
from skp.datasets.tc_auxiliary import Dataset
from skp.models.classification.tc_clips import mask_targets
from skp.models.classification.tc_auxiliary import Net
from copy import deepcopy


def test_center_masks_match():
    a, b = [Dataset(c, "train") for c in (h01, h02)]
    keys = [(0, j, lo + 5) for j, (lo, _) in enumerate(a.ranges.values())]
    x, y = [ds.collate_fn([ds[k] for k in keys]) for ds in (a, b)]
    assert x["sample_id"] == y["sample_id"]
    for key in ("y", "valid", "mask_frames", "masks"):
        assert torch.equal(x[key], y[key])
    assert torch.equal(x["x"], y["x"][:, 1])
    t = mask_targets(x["masks"], x["mask_frames"], 3, 117)
    assert t.shape == (3, 117, 64, 64)
    assert not (t.flatten(2).any(-1) & ~x["y"].bool() & x["valid"]).any()
    for c in (h01, h02):
        val = Dataset(c, "val")
        item = val[0]
        assert "masks" not in item and np.isfinite(item["x"]).all()


def test_h02_no_sequence_or_inference_decoder():
    cfg = deepcopy(h02)
    cfg.pretrained = False
    net = Net(cfg).eval()
    assert net.context is None
    with torch.no_grad():
        x = torch.rand(2, 4, 64, 64)
        torch.testing.assert_close(
            net({"x": x})["logits"],
            net({"x": x[:, None].expand(-1, 3, -1, -1, -1)})["logits"],
        )
