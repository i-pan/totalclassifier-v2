"""Compare H inputs, logits and gradients against D03 and F01 before the queue starts."""

import sys
from importlib import import_module
from itertools import islice

import numpy as np
import torch
from torch.utils.data import default_collate
from skp.datasets.tc_auxiliary import Dataset
from skp.models.classification.tc_auxiliary import Net
from skp.models.classification.tc_clips import mask_targets
from skp.tasks.samplers import PlaneSampler
from skp.optim import get_optimizer
from skp.losses.tc import MaskedBCE


def check(run):
    cfg = import_module("skp.configs." + run).cfg
    orig = import_module("skp.configs." + cfg.tc_control).cfg
    ds = Dataset(cfg, "train")
    ref = import_module("skp.datasets." + orig.dataset).Dataset(orig, "train")
    keys = list(islice(PlaneSampler(ds, cfg), 192))
    assert keys == list(islice(PlaneSampler(ref, orig), 192))
    b = ds.collate_fn([ds[k] for k in keys])
    for j, k in enumerate(keys):
        a = ref[k]
        assert b["sample_id"][j] == a["sample_id"]
        for key in ("x", "y", "valid"):
            np.testing.assert_array_equal(b[key][j].numpy(), a[key])
    assert b["plane"].bincount().tolist() == [64] * 3
    b = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in b.items()}
    targets = mask_targets(b["masks"], b["mask_frames"], 192, 117)
    present = targets.flatten(2).any(-1)
    assert not (present & b["valid"] & ~b["y"].bool()).any()
    print(
        run,
        "retained",
        int((present & b["valid"]).sum()),
        "of",
        int((b["valid"] & b["y"].bool()).sum()),
    )
    del targets
    torch.manual_seed(cfg.seed)
    control = import_module("skp.models." + orig.model).Net(orig).cuda().eval()
    torch.manual_seed(cfg.seed)
    net = Net(cfg).cuda().eval()
    net.set_criterion(MaskedBCE({}))
    assert net.context is None
    with torch.inference_mode():
        mini = {"x": b["x"][:8]}
        torch.testing.assert_close(
            net(mini)["logits"], control(mini)["logits"], rtol=0, atol=0
        )
    opt = get_optimizer(cfg, net)
    net.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(b, True)
    assert out["loss_aux"].isfinite()
    out["loss"].backward()
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1))
    for module in [net.aux, net.backbone, net.linear]:
        assert any(
            p.grad is not None and p.grad.norm() > 0 for p in module.parameters()
        )
    opt.step()
    net.eval()
    dev = Dataset(cfg, "val")
    devbatch = default_collate([dev[i] for i in range(3)])
    with torch.inference_mode():
        out = net(
            {
                k: v.cuda() if isinstance(v, torch.Tensor) else v
                for k, v in devbatch.items()
            },
            True,
        )
        assert torch.isfinite(out["single_logits"]).all() and "loss_aux" not in out
    print(run, "passed", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    check(sys.argv[1])
