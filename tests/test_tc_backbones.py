from importlib import import_module

import pytest
import torch
from skp.configs.a03 import cfg as baseline
from skp.models.classification.tc import Net


@pytest.mark.parametrize("index", range(1, 9))
def test_backbone(index, monkeypatch):
    cfg = import_module(f"skp.configs.b{index:02}").cfg
    for key in (
        "image_height",
        "image_width",
        "target_order",
        "data_provenance",
        "num_epochs",
        "num_iterations_per_epoch",
        "seed",
        "batch_size",
        "random_window",
        "acquisition",
        "resize_mode",
        "loss",
        "optimizer_params",
        "scheduler_params",
        "sampler",
        "val_metric",
        "pretrained",
    ):
        assert getattr(cfg, key) == getattr(baseline, key)
    monkeypatch.setattr(cfg, "pretrained", False)
    net = Net(cfg).eval()
    with torch.no_grad():
        z = net({"x": torch.rand(2, 1, 256, 256)})["logits"]
    assert z.shape == (2, 117) and torch.isfinite(z).all()
