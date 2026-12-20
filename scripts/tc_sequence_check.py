"""Verify matched G batches, frozen parameter sets, LR scales and F01 equivalence."""

import hashlib
import sys
from importlib import import_module
import torch

from skp.datasets.tc_sequence import Dataset
from skp.datasets.tc_clips import collate
from skp.datasets.tc_triplet import Dataset as Original
from skp.losses.tc import MaskedBCE
from skp.models.classification.tc_sequence import Net, parent_weights, Triplet
from skp.optim import get_optimizer, get_scheduler
from skp.tasks.samplers import CoverageSampler


def gpu(b):
    return {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in b.items()}


def check(name):
    cfg = import_module("skp.configs." + name).cfg
    train = Dataset(cfg, "train")
    it = iter(CoverageSampler(train, cfg))
    batch = train.collate_fn([train[next(it)] for _ in range(3)])
    assert batch["plane"].bincount().tolist() == [64] * 3
    assert batch["x"].shape == (192, 3, 4, 256, 256)
    n = batch["lengths"].count(1)
    assert n >= 96
    for j in (0, 2):
        assert torch.equal(batch["x"][:n, j], batch["x"][:n, 1])
    print(
        name, "matched batch", hashlib.sha256(batch["x"].numpy().tobytes()).hexdigest()
    )
    batch = gpu(batch)
    model = Net(cfg).cuda()
    model.set_criterion(MaskedBCE({}))
    opt = get_optimizer(cfg, model)
    sched = get_scheduler(cfg, opt, train)
    assert sched.total_steps == 10000
    print(
        [
            (g["name"], g["initial_lr"], g["max_lr"], g["final_lr"])
            for g in opt.param_groups
        ]
    )
    original = Triplet(cfg)
    original.load_state_dict(parent_weights(cfg))
    original.cuda().eval()
    dev = Dataset(cfg, "val")
    raw = Original(import_module("skp.configs.f01").cfg, "val")
    assert dev.sample_ids == raw.sample_ids
    # An interior core exercises both the stem halo and temporal context.
    j = next(
        j
        for j, (_, _, a, b, first, last) in enumerate(dev.cores)
        if a > 0 and b - last == cfg.get("temporal_halo", 7)
    )
    val = gpu(collate([dev[j]]))
    start = val["left"]
    ix = raw.sample_ids.index(val["sample_id"][0])
    for k in (0, len(val["y"]) - 1):
        torch.testing.assert_close(
            val["x"][start + k].cpu(), torch.from_numpy(raw[ix + k]["x"])
        )
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(val, True)
        golden = original.predict(val["x"])[start : start + len(val["y"])]
        single = original.predict(val["x"][start : start + len(val["y"]), 1])
        torch.testing.assert_close(out["logits"], golden, rtol=0, atol=0)
        torch.testing.assert_close(out["single_logits"], single, rtol=0, atol=0)
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(batch, True)
    result["loss"].backward()
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1))
    assert not any(p.grad is not None for p in model.linear.parameters())
    assert (
        any(
            p.grad is not None and p.grad.norm() > 0
            for p in model.backbone.parameters()
        )
        != cfg.frozen_encoder
    )
    if cfg.with_context:
        assert model.context.out.weight.grad.norm() > 0
    opt.step()
    if cfg.frozen_encoder:
        assert all(
            torch.equal(model.state_dict()[k], v)
            for k, v in original.state_dict().items()
        )
    print(
        name,
        "passed",
        float(result["loss"].detach()),
        torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    check(sys.argv[1])
