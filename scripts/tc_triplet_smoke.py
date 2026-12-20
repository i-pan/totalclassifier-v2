"""Check D03 transfer, matched training centers, both inference modes and neighbor gradients."""

from copy import deepcopy
from importlib import import_module
from itertools import islice
import hashlib
import sys
import torch
from skp.tc.triplet_acquisition import profile
from torch.utils.data import default_collate
from skp.configs.d03 import cfg as control
from skp.datasets.totalclassifier import Dataset as SingleData
from skp.datasets.tc_triplet import Dataset
from skp.models.classification.tc import Net as Single
from skp.models.classification.tc_triplet import Net
from skp.losses.tc import MaskedBCE
from skp.optim import get_optimizer
from skp.tasks.samplers import PlaneSampler


def check(run):
    cfg = import_module("skp.configs." + run).cfg
    baseline = deepcopy(control)
    baseline.image_height = baseline.image_width = cfg.image_height
    baseline.backbone = cfg.backbone
    ds = Dataset(cfg, "train")
    orig = SingleData(baseline, "train")
    keys = list(islice(PlaneSampler(ds, cfg), cfg.batch_size))
    assert keys == list(islice(PlaneSampler(orig, baseline), cfg.batch_size))
    batch = default_collate([ds[k] for k in keys])
    assert batch["plane"].bincount().tolist() == [64] * 3
    for j, key in enumerate(keys):
        old = orig[key]
        assert old["sample_id"] == batch["sample_id"][j]
        for name in ("valid", "y"):
            assert torch.equal(batch[name][j], torch.from_numpy(old[name]))
        epoch, draw, idx = key
        if ds.simulate and profile([cfg.seed, epoch, draw, int(idx)]) is not None:
            continue
        torch.testing.assert_close(
            batch["x"][j, 1], torch.from_numpy(old["x"]), rtol=0, atol=1e-6
        )
    print(
        run, hashlib.sha256(batch["x"].numpy().tobytes()).hexdigest(), batch["x"].shape
    )
    batch = {k: v.cuda() for k, v in batch.items() if isinstance(v, torch.Tensor)}
    torch.manual_seed(cfg.seed)
    base = Single(baseline).cuda().eval()
    torch.manual_seed(cfg.seed)
    net = Net(cfg).cuda().eval()
    net.set_criterion(MaskedBCE({}))
    with torch.no_grad():
        x = batch["x"][:8]
        z = base({"x": x[:, 1]})["logits"]
        for v in (x, x[:, 1]):
            pred = net({"x": v})["logits"]
            print("center init max delta", float((z - pred).abs().max()))
            torch.testing.assert_close(z, pred, atol=1e-4, rtol=1e-4)
    net.train()
    opt = get_optimizer(cfg, net)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(batch, True)
    assert out["logits"].shape == (192, 117) and torch.isfinite(out["loss"])
    out["loss"].backward()
    stem = net.backbone.stem_0
    g = (
        stem.weight.grad.view(stem.out_channels, 3, 4, 4, 4).transpose(0, 1)
        if cfg.stem_mode == "stack"
        else stem.depth.weight.grad.movedim(2, 0)
    )
    assert g.flatten(1).norm(dim=1).gt(0).all()
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1))
    opt.step()
    net.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        val = net({k: v[: cfg.val_batch_size] for k, v in batch.items()}, True)
        if net.score_reverse:
            assert torch.isfinite(val["reverse_logits"]).all()
        assert torch.isfinite(val["single_logits"]).all() and torch.isfinite(
            val["loss"]
        )
    print(
        run,
        "passed",
        float(out["loss"].detach()),
        "peak GiB",
        torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    check(sys.argv[1])
