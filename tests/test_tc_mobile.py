from copy import deepcopy
from importlib import import_module

import pytest
import torch

from skp.configs.j01 import cfg as student
from skp.models.classification.tc_auxiliary import Net
from skp.losses.tc import MaskedBCE
from skp.tasks.tc_distill import Task


@pytest.mark.parametrize(
    "run,size",
    [
        ("k01", 192),
        ("k02", 256),
        ("k03", 256),
        ("l01", 192),
        ("l02", 224),
        ("l03", 256),
        ("l04", 256),
    ],
)
def test_mobile_auxiliary_and_single(run, size):
    cfg = deepcopy(import_module("skp.configs." + run).cfg)
    assert cfg.image_height == cfg.image_width == size
    assert cfg.target_order == student.target_order and cfg.num_epochs == 10
    assert cfg.scheduler_params == student.scheduler_params
    assert cfg.neighbor_dropout == 0.25 and cfg.task == "tc_distill"
    cfg.pretrained = False
    net = Net(cfg)
    assert net.backbone.feature_info.reduction() == [4, 8, 16, 32]
    stem = net.backbone.stem_0 if run.startswith("l") else net.backbone.conv_stem
    left, center, right = stem.weight.chunk(3, dim=1)
    assert (
        center.shape[1] == 4
        and center.count_nonzero()
        and not (left.count_nonzero() or right.count_nonzero())
    )
    x = torch.rand(2, 3, 4, 64, 64)
    net.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            net({"x": x})["logits"], net({"x": x[:, 1]})["logits"]
        )
    net.train()
    net.set_criterion(MaskedBCE({}))
    b = dict(
        x=x,
        y=torch.zeros(2, 117),
        valid=torch.ones(2, 117, dtype=torch.bool),
        masks=torch.zeros(2, 64, 64, dtype=torch.long),
        mask_frames=torch.arange(2),
    )
    task = Task(cfg)
    task.model = net
    task.teacher = lambda x: torch.ones(2, 117)
    logs = {}
    task.log = lambda k, v, **kw: logs.update({k: v})
    loss = task.training_step(b, 0)
    torch.testing.assert_close(
        loss, 0.5 * (logs["loss_hard"] + logs["loss_distill"]) + 0.25 * logs["loss_aux"]
    )
    loss.backward()
    assert net.aux.head[-1].weight.grad.norm() > 0
    assert net.linear.weight.grad.norm() > 0


@pytest.mark.parametrize("run,parent", [("l03", "j02"), ("l04", "j01")])
def test_matched_auxiliary_distillation(run, parent):
    cfg, control = [import_module("skp.configs." + k).cfg for k in (run, parent)]
    assert cfg.tc_control == parent and cfg.aux_masks and cfg.aux_weight == 0.25
    for key in (
        "batch_size",
        "seed",
        "backbone",
        "image_width",
        "image_height",
        "tc_backbone_args",
        "optimizer_params",
        "scheduler_params",
        "num_epochs",
        "num_workers",
        "num_input_channels",
        "neighbor_dropout",
        "shuffle_slots",
        "arbitrary_window_prob",
        "kd_weight",
        "kd_temperature",
        "kd_chunk",
        "task",
        "metrics",
        "stem_mode",
        "target_order",
        "data_provenance",
    ):
        assert getattr(cfg, key) == getattr(control, key), key
