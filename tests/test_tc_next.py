from importlib import import_module

import numpy as np
import pytest
import torch
from skp.datasets.totalclassifier import channel_plan, pack_window, render_windows
from skp.models.classification.tc import Net
from skp.tc.acquisition import affine, render


@pytest.mark.parametrize("index", range(1, 13))
def test_screen(index, monkeypatch):
    cfg = import_module(f"skp.configs.c{index:02}").cfg
    group, column = divmod(index - 1, 4)
    assert cfg.tc_control == ("a03", "b01", "b03", "b07")[column]
    parent = import_module("skp.configs." + cfg.tc_control).cfg
    assert cfg is not parent
    for key in (
        "backbone",
        "seed",
        "target_order",
        "batch_size",
        "loss",
        "acquisition",
        "random_window",
        "resize_mode",
        "num_iterations_per_epoch",
        "num_epochs",
    ):
        assert getattr(cfg, key) == getattr(parent, key)
    size = 192 if group == 0 else 256
    channels = 4 if group == 1 else 1
    assert cfg.image_height == cfg.image_width == size
    assert cfg.num_input_channels == channels
    assert cfg.pool == ("avgmax" if group == 2 else "avg")
    monkeypatch.setattr(cfg, "pretrained", False)
    model = Net(cfg).eval()
    x = torch.rand(1, channels, size, size)
    with torch.no_grad():
        z = model({"x": x})["logits"]
        spatial = model.backbone(x * 2 - 1)[-1].flatten(2)
        v = spatial.mean(-1)
        if group == 2:
            v = torch.cat([v, spatial.max(-1).values], 1)
        torch.testing.assert_close(z, model.linear(v))
        assert z.shape == (1, 117)


def test_windows():
    hu = np.arange(-1500, 1500).reshape(30, 100)
    for size in (192, 256):
        matrix, extent = affine(*hu.shape, "stretch", size=size)
        np.testing.assert_allclose(matrix @ [49.5, 14.5, 1], (size - 1) / 2)
        np.testing.assert_allclose(extent, size)
        x = render_windows(hu, size)
        np.testing.assert_allclose(x[0], render(hu, "stretch", size=size)[0], atol=2e-7)
        for slot in range(4):
            single = pack_window(x[slot], slot)
            assert np.all(single[slot] == x[slot])
            assert np.all(np.delete(single, slot, 0) * 2 - 1 == 0)
    plans = [channel_plan([1, 2, i, 4]) for i in range(200)]
    assert plans == [channel_plan([1, 2, i, 4]) for i in range(200)]
    assert {len(plan) for plan in plans} == {1, 4}
    assert [(0, None)] in plans
    assert {plan[0][0] for plan in plans if len(plan) == 1} == set(range(4))
