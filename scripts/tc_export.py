"""Export trusted local final EMA checkpoints and fit thresholds on dev only."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from skp.models.classification.tc_auxiliary import Net
from skp.paths import project_path
from skp.tc.common import release, PLANES
from skp.datasets.totalclassifier import render_windows
from tc_boxes import bounds, summarize
from totalclassifier import Classifier, digest, render, load_model, predict

RUNS = {"fast": "k01", "balanced": "l02", "large": "i07"}


def calibration(data, root):
    with np.load(root / "predictions/validation_predictions_final.npz") as f:
        m = json.loads(str(f["metadata"]))
        if (
            m["step"],
            m["prediction_weights"],
            m["activation"],
            m["data_provenance"]["sha256"],
            m["target_order"],
        ) != (20000, "ema", "identity", data.fingerprint, list(data.labels)):
            raise ValueError("Wrong prediction metadata")
        y = f["targets"].astype(bool)
        z = f["predictions"].astype(float)
        ids = f["sample_ids"].tolist()
    studies = sorted(i for i, r in data.index.items() if r["role"] == "dev")
    lookup = {name: k for k, name in enumerate(ids)}
    assert len(lookup) == len(ids) == 79690 and np.isfinite(z).all()
    grouped = []
    for i in studies:
        axes = []
        for p in PLANES:
            target = data.annotations(i, p)["raw"]
            idx = [lookup[f"{i}/{p}/{k}"] for k in range(len(target))]
            np.testing.assert_array_equal(y[idx], target)
            axes.append(np.asarray(idx))
        grouped.append(axes)
    truth = np.stack([bounds([y[ix] for ix in axes]) for axes in grouped])
    planes = np.asarray([i.split("/")[1] for i in ids])
    scores = []
    for t in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        pred = z >= np.log(t / (1 - t))
        f1 = []
        for plane in PLANES:
            a, b = y[planes == plane], pred[planes == plane]
            f1.append(np.mean(2 * (a & b).sum(0) / (a.sum(0) + b.sum(0))))
        boxes = np.stack([bounds([pred[ix] for ix in axes]) for axes in grouped])
        scores.append(
            dict(
                threshold=t,
                f1=float(np.mean(f1)),
                **{k: float(np.nanmean(v)) for k, v in summarize(truth, boxes).items()},
            )
        )
    return {
        key: max(scores, key=lambda r: r[metric])["threshold"]
        for key, metric in [("classification", "f1"), ("box", "iou")]
    }, scores


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


@torch.inference_mode()
def export(dest, variants):
    dest.mkdir(parents=True, exist_ok=False)
    data = release()
    report = project_path("SKP_REPORTS_DIR", dest.name)
    report.mkdir(parents=True, exist_ok=True)
    for name in variants:
        run = RUNS[name]
        root = project_path(
            "SKP_EXPERIMENTS_DIR",
            run,
            "scale-v100" if run == "i07" else "mobile-v100",
            "fixed_split",
        )
        thresholds, grid = calibration(data, root)
        save(report / (run + "-calibration.json"), grid)
        cfg = import_module("skp.configs." + run).cfg
        cfg.pretrained = False
        net = Net(cfg).eval()
        checkpoint = root / "checkpoints/last.ckpt"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert (ck["epoch"], ck["global_step"], ck["prediction_weights"]) == (
            9,
            20000,
            "ema",
        )
        state = {k.removeprefix("model."): v for k, v in ck["state_dict"].items()}
        net.load_state_dict(state, strict=True)
        folder = dest / name
        folder.mkdir()
        config = dict(
            run=run,
            labels=data.labels,
            size=cfg.image_height,
            backbone=cfg.backbone,
            args=cfg.tc_backbone_args,
            thresholds=thresholds,
            dataset=data.fingerprint,
            checkpoint=digest(checkpoint),
        )
        save(folder / "config.json", config)
        runtime = Classifier(config).eval()
        runtime.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("aux.")}, strict=True
        )
        save_file(
            {k: v.contiguous() for k, v in runtime.state_dict().items()},
            folder / "model.safetensors",
        )
        for p in PLANES:
            i = next(i for i, r in data.index.items() if r["role"] == "dev")
            frames = data.read(i, p, 3, 3)["hu"]
            x = np.stack([render_windows(f, runtime.size) for f in frames])
            np.testing.assert_allclose(
                x, [render(f, runtime.size) for f in frames], atol=1e-6
            )
            x = torch.from_numpy(x)[None]
            for sample in (x, x[:, 1]):
                torch.testing.assert_close(
                    net({"x": sample})["logits"], runtime(sample)
                )
        print(name, thresholds, flush=True)
        del ck, state, net, runtime
    save(
        dest / "release.json",
        dict(
            version="2.0.0",
            files={
                str(f.relative_to(dest)): dict(bytes=f.stat().st_size, sha256=digest(f))
                for f in dest.glob("*/*")
            },
        ),
    )
    for name in variants:
        net = load_model(name, root=dest)
        z = predict(net, frames[1], logits=True)
        assert z.shape == (117,) and np.isfinite(z).all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=Path)
    parser.add_argument("--variant", choices=RUNS)
    args = parser.parse_args()
    export(
        project_path("SKP_MODELS_DIR", str(args.name)),
        [args.variant] if args.variant else RUNS,
    )
