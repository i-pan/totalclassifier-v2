"""Full-size optimizer step and chunked validation check for one E configuration."""

import sys
from importlib import import_module
import hashlib
import torch
from skp.datasets.tc_clips import Dataset, collate
from skp.tasks.samplers import PlaneSampler
from skp.models.classification.tc_clips import Net, mask_targets
from skp.losses.tc import MaskedBCE
from skp.optim import get_optimizer


def check(run):
    cfg = import_module("skp.configs." + run).cfg
    torch.manual_seed(cfg.seed)
    ds = Dataset(cfg, "train")
    it = iter(PlaneSampler(ds, cfg))
    batch = collate([ds[next(it)] for _ in range(cfg.batch_size)])
    assert batch["x"].shape == (192, 4, 256, 256)
    assert batch["plane"].bincount().tolist() == [64] * 3
    print(
        run, hashlib.sha256(batch["x"].numpy().tobytes()).hexdigest(), batch["lengths"]
    )
    batch = {
        k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }
    if cfg.aux_masks:
        t = mask_targets(batch["masks"], batch["mask_frames"], 192, 117)
        present = t.flatten(2).any(-1)
        valid = batch["valid"]
        assert not (present & valid & ~batch["y"].bool()).any()
        print(
            "retained positives",
            int((present & valid).sum()),
            int((batch["y"].bool() & valid).sum()),
        )
    net = Net(cfg).cuda()
    net.set_criterion(MaskedBCE({}))
    opt = get_optimizer(cfg, net)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = net(batch, True)
    assert result["logits"].shape == (192, 117)
    result["loss"].backward()
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1))
    for module in (net.backbone, net.context, net.aux):
        if module is not None:
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in module.parameters()
            )
    opt.step()
    net.eval()
    val = Dataset(cfg, "val")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        b = collate([val[1]])
        b = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in b.items()}
        pred = net(b, True)
        assert torch.isfinite(pred["loss"]) and len(pred["logits"]) == len(
            b["sample_id"]
        )
        assert pred["single_logits"].shape == b["y"].shape
    print(
        run,
        "passed",
        float(result["loss"].detach()),
        "peak GiB",
        torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    check(sys.argv[1])
