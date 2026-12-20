"""Evaluate native-grid 3D boxes on the pinned development split only."""

import csv
import json
import sys

import numpy as np
import torch
from skp.paths import project_path
from skp.tc.common import PLANES, SHA, release

REPORTS = project_path("SKP_REPORTS_DIR")
OUT = REPORTS / "boxes"
FAMILIES = {
    **{f"l0{i}": "mobile-v100" for i in (1, 2, 3, 4)},
    **{f"k0{i}": "mobile-v100" for i in (1, 2, 3)},
    **{f"j0{i}": "distill-v100" for i in (1, 2)},
    **{f"i0{i}": "scale-v100" for i in range(1, 9)},
    "a03": "acq-v100",
    **{f"g0{i}": "sequence-v100" for i in range(1, 6)},
    **{f"h0{i}": "auxiliary-v100" for i in range(1, 3)},
    "b07": "backbone-v100",
    "c08": "inputs-v100",
    **{f"d0{i}": "slots-v100" for i in range(1, 6)},
    **{f"e0{i}": "clips-v100" for i in range(1, 5)},
    **{f"f0{i}": "triplet-v100" for i in range(1, 7)},
}


def bounds(axes, paired=False):
    """Return half-open boxes [label, xyz, low/high]. Require evidence on every axis."""
    spans = []
    for mask in axes:
        if paired:
            pairs = mask[1:] & mask[:-1]
            support = np.zeros_like(mask)
            support[:-1] |= pairs
            support[1:] |= pairs
            mask = support
        span = np.stack((mask.argmax(0), len(mask) - mask[::-1].argmax(0)), axis=-1)
        span[~mask.any(0)] = 0
        spans.append(span)
    boxes = np.stack(spans, axis=1)
    boxes[(boxes[:, :, 1] == 0).any(1)] = 0
    return boxes


def overlap(gt, pred):
    def volume(box):
        return (box[..., 1] - box[..., 0]).prod(-1)

    inter = np.maximum(
        0, np.minimum(gt[..., 1], pred[..., 1]) - np.maximum(gt[..., 0], pred[..., 0])
    ).prod(-1)
    union = volume(gt) + volume(pred) - inter
    return np.divide(
        inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0
    )


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def ground_truth(data):
    studies = sorted(i for i, r in data.index.items() if r["role"] == "dev")
    expected = {}
    truth = []
    for i in studies:
        axes = []
        for p in PLANES:
            y = data.annotations(i, p)["raw"]
            axes.append(y)
            expected[i, p] = y
        box = bounds(axes)
        truth.append(box)
    assert len(studies) == 120
    return studies, expected, np.stack(truth)


def summarize(gt, pred):
    pos = gt[..., 1].all(-1)
    found = pred[..., 1].all(-1)
    iou = overlap(gt, pred)

    def avg(x, sel):
        n = sel.sum(0)
        return np.divide((x * sel).sum(0), n, out=np.full(len(n), np.nan), where=n > 0)

    return {
        "iou": avg(iou, pos),
        "recall50": avg(iou >= 0.5, pos),
        "miss": avg(~found, pos),
        "fp_absent": avg(found, ~pos),
    }


def stem(base):
    state = torch.load(
        base / "checkpoints/last.ckpt", map_location="cpu", weights_only=False
    )
    assert state["global_step"] == 30000 and state["prediction_weights"] == "ema"
    w = (
        state["state_dict"]["model.backbone.stem_0.weight"]
        .double()
        .transpose(0, 1)
        .flatten(1)
    )
    assert w.shape[0] == 4
    u = torch.nn.functional.normalize(w)
    cos = (u @ u.T).numpy()[np.triu_indices(4, 1)]
    return dict(
        mean_cosine=cos.mean(),
        min_cosine=cos.min(),
        relative_residual=float((w - w.mean(0)).norm() / w.norm()),
    )


def smooth(z):
    """Within one ordered stack only. Replicate endpoints and preserve singletons."""
    q = np.pad(z.astype(float), ((1, 1), (0, 0)), mode="edge")
    return (q[:-2] + 2 * q[1:-1] + q[2:]) / 4


def evaluate(run, data, studies, expected, gt):
    base = project_path("SKP_EXPERIMENTS_DIR", run, FAMILIES[run], "fixed_split")
    with np.load(base / "predictions/validation_predictions_final.npz") as f:
        meta = json.loads(str(f["metadata"]))
        assert meta["data_provenance"]["sha256"] == SHA and meta[
            "target_order"
        ] == list(data.labels)
        assert (
            meta["step"]
            == (
                10000
                if run.startswith("g")
                else 20000
                if run.startswith(("i", "j", "k", "l"))
                or run in ("f03", "f04", "f05", "f06")
                else 30000
            )
            and meta["prediction_weights"] == "ema"
            and meta["activation"] == "identity"
        )
        ids = f["sample_ids"].tolist()
        y = f["targets"]
        z = f["predictions"]
    lookup = {name: i for i, name in enumerate(ids)}
    assert len(ids) == len(lookup) == sum(map(len, expected.values())) == 79690
    assert y.shape == z.shape == (79690, 117) and np.isfinite(z).all()
    scores = {}
    for (i, p), target in expected.items():
        idx = [lookup[f"{i}/{p}/{k}"] for k in range(len(target))]
        assert np.array_equal(y[idx], target)
        scores[i, p] = z[idx]
    per_label = []
    totals = []
    for t, method in [
        (0.5, "raw"),
        (0.25, "raw"),
        (0.75, "raw"),
        (0.5, "paired"),
        (0.5, "smooth"),
    ]:
        cutoff = np.log(t / (1 - t))
        pred = np.stack(
            [
                bounds(
                    [
                        (smooth(scores[i, p]) if method == "smooth" else scores[i, p])
                        >= cutoff
                        for p in PLANES
                    ],
                    method == "paired",
                )
                for i in studies
            ]
        )
        stats = summarize(gt, pred)
        row = dict(run=run, threshold=t, method=method)
        totals.append({**row, **{k: float(np.nanmean(v)) for k, v in stats.items()}})
        for j, label in enumerate(data.labels):
            per_label.append(
                {
                    **row,
                    "label": label,
                    "support": int(gt[:, j, :, 1].all(-1).sum()),
                    **{k: v[j] for k, v in stats.items()},
                }
            )
    write(OUT / f"{run}-labels.csv", per_label)
    write(OUT / f"{run}-summary.csv", totals)
    if run.startswith(("c", "d")):
        write(OUT / f"{run}-stem.csv", [dict(run=run, **stem(base))])
    print(run, totals[0], flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = release()
    studies, expected, gt = ground_truth(data)
    print("Ground truth verified", len(studies), gt[..., 1].all(-1).sum(), flush=True)
    for run in sys.argv[1:]:
        evaluate(run, data, studies, expected, gt)
