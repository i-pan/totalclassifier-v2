"""Exercise the exact training configuration, native labels and optimizer."""

import sys
from importlib import import_module

import torch
from torch.utils.data import default_collate
from skp.datasets.totalclassifier import Dataset
from skp.losses.tc import MaskedBCE
from skp.models.classification.tc import Net
from skp.optim import get_optimizer


def check(run, device):
    cfg = import_module("skp.configs." + run).cfg
    ds = Dataset(cfg, "train")
    n = cfg.batch_size if device == "cuda" else 12
    b = default_collate([ds[0, j, int(j * len(ds) / n)] for j in range(n)])
    assert set(b["plane"].tolist()) == {0, 1, 2}
    batch = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
    m = Net(cfg).to(device)
    m.set_criterion(MaskedBCE({}))
    opt = get_optimizer(cfg, m)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        result = m(batch, True)
    assert result["logits"].shape == (n, 117) and torch.isfinite(result["loss"])
    result["loss"].backward()
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(), 1))
    opt.step()
    with torch.no_grad():
        assert torch.isfinite(m.eval()(dict(x=batch["x"][:3]))["logits"]).all()
    print(run, cfg.backbone, device, "ok", flush=True)


if __name__ == "__main__":
    for run in sys.argv[2:]:
        check(run, sys.argv[1])
