"""Full-batch preflight for the mobile students with the selected teacher."""

import json
import sys
from importlib import import_module
from itertools import islice
import torch
from skp.datasets.tc_auxiliary import Dataset
from skp.losses.tc import MaskedBCE
from skp.models.classification.tc_auxiliary import Net
from skp.optim import get_optimizer
from skp.paths import project_path
from skp.tasks.samplers import PlaneSampler
from skp.tasks.tc_distill import Teacher, Task


def check(run):
    cfg = import_module("skp.configs." + run).cfg
    cfg.kd_teacher = json.loads(
        project_path("SKP_EXPERIMENTS_DIR", "distill-v100-teacher.json").read_text()
    )
    assert cfg.kd_teacher["run"] == "i07"
    torch.manual_seed(cfg.seed)
    ds = Dataset(cfg, "train")
    keys = list(islice(PlaneSampler(ds, cfg), cfg.batch_size))
    batch = ds.collate_fn([ds[k] for k in keys])
    assert batch["plane"].bincount().tolist() == [64] * 3
    b = {k: v.cuda() for k, v in batch.items() if torch.is_tensor(v)}
    task = Task(cfg)
    task.model = Net(cfg).cuda()
    task.model.set_criterion(MaskedBCE({}))
    assert task.model.backbone.feature_info.reduction() == [4, 8, 16, 32]
    keys_before = list(task.state_dict())
    task.teacher = Teacher(cfg, "cuda")
    assert list(task.state_dict()) == keys_before
    opt = get_optimizer(cfg, task.model)
    task.train()
    logs = {}
    task.log = lambda name, v, **kw: logs.update({name: v.detach().item()})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = task.training_step(b, 0)
    assert all(logs[k] > 0 for k in ["loss_aux", "loss_hard", "loss_distill"])
    assert (
        abs(
            loss.item()
            - (logs["loss_hard"] + logs["loss_distill"]) * 0.5
            - 0.25 * logs["loss_aux"]
        )
        < 1e-5
    )
    loss.backward()
    assert not task.teacher.net.training and all(
        p.grad is None for p in task.teacher.net.parameters()
    )
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(task.model.parameters(), 1))
    backbone = task.model.backbone
    stem = backbone.conv_stem if hasattr(backbone, "conv_stem") else backbone.stem_0
    for module in [stem, task.model.linear, task.model.aux]:
        assert any(
            p.grad is not None and p.grad.norm() > 0 for p in module.parameters()
        )
    opt.step()
    task.eval()
    with torch.inference_mode():
        for x in (b["x"][:3], b["x"][:3, 1]):
            z = task.model({"x": x})["logits"]
            assert z.shape == (3, 117) and torch.isfinite(z).all()
    print(
        run, logs, torch.cuda.max_memory_allocated() / 2**30, "GiB passed", flush=True
    )


if __name__ == "__main__":
    check(sys.argv[1])
