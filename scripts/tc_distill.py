"""Rank final EMA teachers on the internal split, then smoke-test the selected teacher."""

import argparse
from copy import deepcopy
from importlib import import_module
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import default_collate

from skp.datasets.tc_triplet import Dataset
from skp.losses.tc import MaskedBCE
from skp.models.classification.tc_triplet import Net
from skp.optim import get_optimizer
from skp.tasks.samplers import PlaneSampler
from skp.tasks.tc_distill import CANDIDATES, Task, Teacher, directory
from skp.tc.common import PLANES, SHA
from skp.tc.store import sha


def select(candidates):
    cfg = import_module("skp.configs.f03").cfg
    ids = Dataset(cfg, "val").sample_ids
    assert len(ids) == len(set(ids)) == 79690
    planes = np.array([i.split("/")[1] for i in ids])
    scores = {}
    targets = None
    for run in candidates:
        root = directory(run)
        assert (root.parent / "training-complete").exists()
        with np.load(root / "predictions/validation_predictions_final.npz") as f:
            meta = json.loads(str(f["metadata"]))
            assert meta["prediction_weights"] == "ema" and meta["step"] == 20000
            assert (
                meta["activation"] == "identity"
                and meta["data_provenance"]["sha256"] == SHA
            )
            assert (
                meta["target_order"] == cfg.target_order
                and f["sample_ids"].tolist() == ids
            )
            y = f["targets"].astype(bool)
            z = f["predictions"]
        assert y.shape == z.shape == (79690, 117) and np.isfinite(z).all()
        if targets is None:
            targets = y
        else:
            np.testing.assert_array_equal(y, targets)
        scores[run] = float(
            np.mean(
                [
                    average_precision_score(
                        y[planes == p], z[planes == p], average="macro"
                    )
                    for p in PLANES
                ]
            )
        )
        print(run, scores[run], flush=True)
    best = max(scores, key=scores.get)
    return dict(
        run=best,
        dataset=SHA,
        checkpoint_sha256=sha(directory(best) / "checkpoints/last.ckpt"),
        scores=scores,
    )


def check(run, spec, device):
    cfg = deepcopy(import_module("skp.configs." + run).cfg)
    cfg.kd_teacher = spec
    torch.manual_seed(cfg.seed)
    ds = Dataset(cfg, "train")
    n = cfg.batch_size if device == "cuda" else 3
    keys = list(islice(PlaneSampler(ds, cfg), n))
    batch = default_collate([ds[k] for k in keys])
    if n == 192:
        assert batch["plane"].bincount().tolist() == [64] * 3
    b = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
    task = Task(cfg)
    task.model = Net(cfg).to(device)
    task.model.set_criterion(MaskedBCE({}))
    keys_before = list(task.state_dict())
    task.teacher = Teacher(cfg, device)
    assert list(task.state_dict()) == keys_before
    task.train()
    assert not task.teacher.net.training
    opt = get_optimizer(cfg, task.model)
    logs = {}
    task.log = lambda name, v, **kw: logs.update({name: v.detach().item()})
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        loss = task.training_step(b, 0)
    assert torch.isfinite(loss) and logs["loss_distill"] > 0
    loss.backward()
    assert all(p.grad is None for p in task.teacher.net.parameters())
    assert task.model.backbone.stem_0.weight.grad.norm() > 0
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(task.model.parameters(), 1))
    opt.step()
    task.eval()
    with torch.inference_mode():
        x = b["x"][:3]
        assert torch.isfinite(task.model.predict(x)).all()
        assert torch.isfinite(task.model.predict(x[:, 1])).all()
    print(run, spec["run"], n, logs, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["i07", "select", "j01", "j02", "probe"])
    parser.add_argument(
        "--file", type=Path, default=Path("experiments/distill-v100-teacher.json")
    )
    args = parser.parse_args()
    if args.action in ("select", "i07"):
        winner = select(["i07"] if args.action == "i07" else CANDIDATES)
        if args.file.exists():
            old = json.loads(args.file.read_text())
            if any(
                old[k] != winner[k] for k in ("run", "dataset", "checkpoint_sha256")
            ):
                raise ValueError(
                    "Teacher specification already exists for another run or dataset"
                )
        else:
            tmp = args.file.with_suffix(".part")
            tmp.write_text(json.dumps(winner, indent=2))
            tmp.replace(args.file)
        print("selected", winner["run"])
    elif args.action == "probe":
        for run, parent in [("j01", "i05"), ("j02", "i06")]:
            check(run, select([parent]), "cpu")
    else:
        check(args.action, json.loads(args.file.read_text()), "cuda")
