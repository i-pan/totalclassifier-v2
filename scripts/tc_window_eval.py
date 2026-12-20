"""Evaluate each available single window on the four-channel final EMA models."""

import json
import sys
from importlib import import_module

import numpy as np
import torch
from skp.datasets.totalclassifier import WINDOWS, Dataset, render_windows
from skp.models.classification.tc import Net
from skp.paths import project_path
from skp.tc.acquisition import render
from skp.tc.common import PLANES, SHA, score
from skp.tc.store import sha
from torch.utils.data import DataLoader


class WindowDataset(Dataset):
    def __getitem__(self, index):
        i, p, k = self.locate(index)
        d = self.release.read(i, p, k)
        hu = d["hu"][0]
        level, width = WINDOWS[4]
        brain = render((hu.astype("f") - level) * (2500 / width) + 250, "stretch")
        return render_windows(hu), brain, d["targets"][0], f"{i}/{p}/{k}"


def variants(x, brain):
    yield "all", x
    for j, name in enumerate(("broad", "soft", "lung", "bone")):
        single = torch.full_like(x, 0.5)
        single[:, j] = x[:, j]
        yield name, single
        if j:
            unknown = torch.full_like(x, 0.5)
            unknown[:, 0] = x[:, j]
            yield name + "_unknown", unknown
    single = torch.full_like(x, 0.5)
    single[:, :1] = brain
    yield "brain_unknown", single


SOURCES = ("broad", "soft", "lung", "bone", "brain")


def slot_variants(x, brain):
    yield "all", x
    for index, name in enumerate(SOURCES):
        source = brain[:, 0] if name == "brain" else x[:, index]
        for slot in range(4):
            single = torch.full_like(x, 0.5)
            single[:, slot] = source
            yield f"{name}_{slot}", single


def slot_summary(metrics):
    result = {}
    for name in SOURCES:
        values = [metrics[f"{name}_{j}"]["equal"] for j in range(4)]
        result[name] = {
            "mean": float(np.mean(values)),
            "worst": min(values),
            "worst_slot": int(np.argmin(values)),
            "spread": max(values) - min(values),
        }
    return result


@torch.inference_mode()
def evaluate(run, all_slots=False):
    if all_slots:
        assert run in ("c08", "d01", "d02", "d03", "d04", "d05")
    else:
        assert run in ("c05", "c06", "c07", "c08")
    render_inputs = slot_variants if all_slots else variants
    family = "slots-v100" if run.startswith("d") else "inputs-v100"
    cfg = import_module("skp.configs." + run).cfg
    cfg.pretrained = False
    assert cfg.image_height == 256 and cfg.num_input_channels == 4
    base = project_path("SKP_EXPERIMENTS_DIR", run, family, "fixed_split")
    path = base / "checkpoints/last.ckpt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["prediction_weights"] == "ema" and ckpt["global_step"] == 30000
    model = Net(cfg)
    model.load_state_dict(
        {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()},
        strict=True,
    )
    model.cuda().eval()
    with np.load(base / "predictions/validation_predictions_final.npz") as f:
        meta = json.loads(str(f["metadata"]))
        assert meta["prediction_weights"] == "ema" and meta["step"] == 30000
        assert (
            meta["target_order"] == cfg.target_order
            and meta["data_provenance"]["sha256"] == SHA
        )
        ids = f["sample_ids"].tolist()
        y = f["targets"].astype(bool)
        reference = f["predictions"]
    ds = WindowDataset(cfg, "val")
    assert ids == ds.sample_ids
    planes = np.array([PLANES.index(s.split("/")[1]) for s in ids])
    outputs = {}
    start = 0
    for x, b, t, names in DataLoader(
        ds, batch_size=192, num_workers=5, pin_memory=True
    ):
        end = start + len(x)
        assert ids[start:end] == list(names) and np.array_equal(t.numpy(), y[start:end])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for key, v in render_inputs(x.cuda(), b.cuda()):
                if key not in outputs:
                    outputs[key] = np.empty(y.shape, dtype="f")
                outputs[key][start:end] = (
                    model({"x": v})["logits"].float().cpu().numpy()
                )
        start = end
    assert start == len(ids)
    assert (
        torch.from_numpy(outputs["all"]).sigmoid()
        - torch.from_numpy(reference).sigmoid()
    ).abs().mean() < 0.001
    baseline, _ = score(y, reference, planes, cfg.target_order)
    metrics = {}
    for name, z in outputs.items():
        assert np.isfinite(z).all()
        m, _ = score(y, z, planes, cfg.target_order)
        if name == "all":
            assert (
                max(abs(m["map_" + p] - baseline["map_" + p]) for p in PLANES) < 0.001
            )
        m["equal"] = float(np.mean([m["map_" + p] for p in PLANES]))
        metrics[name] = m
        print(run, name, m["equal"], flush=True)
    dest = base / ("slot_metrics.json" if all_slots else "window_metrics.json")
    tmp = dest.with_suffix(".part")
    tmp.write_text(
        json.dumps(
            {
                "run": run,
                "checkpoint_sha256": sha(path),
                "dataset": SHA,
                "metrics": metrics,
                **({"slot_summary": slot_summary(metrics)} if all_slots else {}),
            },
            indent=2,
            allow_nan=False,
        )
    )
    tmp.replace(dest)


if __name__ == "__main__":
    all_slots = sys.argv[1:2] == ["--all-slots"]
    for run in sys.argv[2 if all_slots else 1 :]:
        evaluate(run, all_slots)
