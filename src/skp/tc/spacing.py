"""Fixed development spacing stress tests on matched native slice centers."""

import argparse
import json
import os
from importlib import import_module

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from skp.datasets.totalclassifier import Dataset
from skp.models.classification.tc import Net
from skp.paths import project_path
from skp.tracking import validate_mlflow_tracking
from .acquisition import SCENARIOS, acquire, render
from .common import PLANES, score, SHA


class Stress(Dataset):
    def __init__(self, cfg, name):
        super().__init__(cfg, "val")
        self.scenario = name

    def __getitem__(self, index):
        i, p, k = self.locate(index)
        d = self.release.read(i, p, k)
        profile = SCENARIOS[self.scenario]
        hu, _ = acquire(self.release, i, p, k, d, profile, "combined")
        # Correct the same raw pixels using their original field of view.
        ratio = 1.0
        if self.scenario == "head_corrected":
            h, w = d["hu"][0].shape
            ratio = (h / w) * (hu.shape[1] / hu.shape[0])
        return (
            render(hu, self.resize_mode, ratio),
            d["raw"][0],
            PLANES.index(p),
            f"{i}/{p}/{k}",
        )


def root(run):
    return project_path(
        "SKP_EXPERIMENTS_DIR",
        run,
        "baseline-v100" if run in ("a01", "a02") else "acq-v100",
    )


def choose():
    values = {}
    for name in ["a03", "a04"]:
        obj = json.loads((root(name) / "spacing" / "summary.json").read_text())
        assert obj["sha"] == SHA and set(obj["metrics"]) == set(SCENARIOS)
        values[obj["resize"]] = obj["mean_no_metadata"]
    assert (
        set(values) == {"fit", "stretch"} and np.isfinite(list(values.values())).all()
    )
    return max(values, key=values.get)


def load(run, resize):
    cfg = import_module("skp.configs." + run).cfg
    cfg.pretrained = False
    cfg.resize_mode = resize
    model = Net(cfg)
    base = root(run) / "fixed_split"
    ckpt = torch.load(
        base / "checkpoints/best.ckpt", map_location="cpu", weights_only=False
    )
    assert ckpt["prediction_weights"] == "ema"
    model.load_state_dict(
        {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()},
        strict=True,
    )
    with np.load(base / "predictions/validation_predictions_best.npz") as f:
        m = json.loads(str(f["metadata"]))
        assert (
            m["step"] == ckpt["global_step"] and m["target_order"] == cfg.target_order
        )
        assert m["data_provenance"]["sha256"] == SHA
        ids = f["sample_ids"].tolist()
        y = f["targets"].astype(bool)
        pred = f["predictions"]
    return cfg, model.cuda().eval(), ids, y, pred, m["step"]


@torch.inference_mode()
def evaluate(run, resize, probe):
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    cfg, net, ids, y, ref, step = load(run, resize)
    out = root(run) / "spacing"
    if not probe:
        out.mkdir(exist_ok=True)
        mlflow.log_params(
            dict(
                sha=SHA,
                model=run,
                step=step,
                resize=resize,
                split="dev",
                scenarios=json.dumps(SCENARIOS),
            )
        )
    results = {}
    for name in SCENARIOS:
        ds = Stress(cfg, name)
        assert ids == ds.sample_ids and len(set(ids)) == 79690
        subset = (
            torch.utils.data.Subset(ds, [a + 10 for a, b in ds.ranges.values()])
            if probe
            else ds
        )
        loader = DataLoader(
            subset, batch_size=256, num_workers=0 if probe else 6, pin_memory=True
        )
        rows = []
        planes = []
        start = 0
        for x, t, p, s in loader:
            if not probe:
                assert list(s) == ids[start : start + len(s)]
                np.testing.assert_array_equal(t.numpy(), y[start : start + len(s)])
            start += len(s)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net({"x": x.cuda(non_blocking=True)})["logits"]
            rows.append(z.float().cpu().numpy())
            planes.append(p.numpy())
        z = np.concatenate(rows)
        assert np.isfinite(z).all()
        if probe:
            print(run, name, z.shape, flush=True)
            continue
        assert z.shape == ref.shape
        m, ap = score(y, z, np.concatenate(planes), cfg.target_order)
        if name == "clean":
            diff = np.abs(z - ref)
            print("clean mean absolute logit difference", diff.mean(), flush=True)
            # BF16 convolution kernel choice can vary between launches.
            # Check probabilities and AP against the original best export.
            ref_metrics, _ = score(y, ref, np.concatenate(planes), cfg.target_order)
            mae = (
                (torch.from_numpy(z).sigmoid() - torch.from_numpy(ref).sigmoid())
                .abs()
                .mean()
                .item()
            )
            delta = max(
                abs(m["map_" + plane] - ref_metrics["map_" + plane]) for plane in PLANES
            )
            print(
                "clean probability MAE and largest plane AP change",
                mae,
                delta,
                flush=True,
            )
            assert mae < 0.001 and delta < 0.001
        results[name] = m
        np.savez_compressed(out / (name + ".npz"), predictions=z, ap=ap)
        print(run, name, m, flush=True)
        mlflow.log_metrics({name + "_" + k: v for k, v in m.items()})
    if probe:
        return
    avg = float(
        np.mean([v["map_macro"] for k, v in results.items() if k != "head_corrected"])
    )
    mlflow.log_metric("mean_no_metadata", avg)
    tmp = out / "summary.tmp"
    tmp.write_text(
        json.dumps(
            dict(
                sha=SHA,
                model=run,
                resize=resize,
                step=step,
                metrics=results,
                mean_no_metadata=avg,
            ),
            indent=2,
        )
    )
    tmp.replace(out / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.run == "choose":
        print(choose())
    else:
        run = args.run
        resize = choose() if run == "a06" else ("stretch" if run == "a03" else "fit")
        if args.probe:
            evaluate(run, resize, True)
        else:
            uri = validate_mlflow_tracking(
                os.environ["MLFLOW_TRACKING_URI"], allow_local=False, save_dir=root(run)
            )
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment("totalclassifier")
            with mlflow.start_run(run_name=run + "_spacing"):
                evaluate(run, resize, False)
