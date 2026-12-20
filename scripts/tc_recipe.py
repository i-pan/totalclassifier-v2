"""Selected-recipe prefetch or one CPU optimization step, with no run creation."""

import argparse
from importlib import import_module
from itertools import islice
import json

import torch
from skp.paths import project_path
from skp.datasets.tc_auxiliary import Dataset
from skp.losses.tc import MaskedBCE
from skp.models.classification.tc_auxiliary import Net
from skp.optim import get_optimizer
from skp.tasks.samplers import PlaneSampler
from skp.tasks.tc_distill import Teacher, Task


def run(name, action):
    cfg = import_module("skp.configs." + name).cfg
    torch.manual_seed(cfg.seed)
    net = Net(cfg)
    if action == "prefetch":
        print(name, cfg.backbone)
        return
    ds = Dataset(cfg, "train")
    batch = ds.collate_fn([ds[i] for i in islice(PlaneSampler(ds, cfg), 3)])
    net.set_criterion(MaskedBCE({}))
    opt = get_optimizer(cfg, net)
    if name == "i07":
        loss = net(batch, return_loss=True)["loss"]
    else:
        cfg.kd_teacher = json.loads(
            project_path("SKP_EXPERIMENTS_DIR", "distill-v100-teacher.json").read_text()
        )
        task = Task(cfg)
        task.model = net
        task.teacher = Teacher(cfg, "cpu")
        task.log = lambda *a, **k: None
        loss = task.training_step(batch, 0)
    loss.backward()
    assert torch.isfinite(loss) and net.linear.weight.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in net.aux.parameters())
    opt.step()
    print(name, "one CPU optimization step passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prefetch", "smoke"])
    parser.add_argument("runs", nargs="+", choices=["i07", "k01", "l02"])
    args = parser.parse_args()
    for name in args.runs:
        run(name, args.action)
