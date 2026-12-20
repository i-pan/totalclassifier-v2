"""Compute local dev metrics directly from each fixed-split final prediction file."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from skp.paths import project_path
from skp.tc.common import release, PLANES
from skp.tc.store import sha
from tc_boxes import bounds, summarize

FIELDS = (
    "run",
    "recipe",
    "source",
    "dataset_sha256",
    "predictions_sha256",
    "step",
    "weights",
    "dev_ap117",
    "box_iou117",
)


def score_export(path, data):
    fingerprint = sha(path)
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        if (
            meta["target_order"] != list(data.labels)
            or meta["data_provenance"]["sha256"] != data.fingerprint
            or meta["activation"] != "identity"
        ):
            raise ValueError(f"Unexpected prediction metadata in {path}")
        ids = f["sample_ids"].tolist()
        y, z = f["targets"], f["predictions"]
    lookup = {name: k for k, name in enumerate(ids)}
    if (
        len(lookup) != len(ids)
        or y.shape != z.shape
        or y.shape != (len(ids), len(data.labels))
        or not np.isfinite(z).all()
    ):
        raise ValueError(f"Invalid or duplicate predictions in {path}")
    truth, boxes = [], []
    planes = [[] for _ in PLANES]
    for study, record in data.index.items():
        if record["role"] != "dev":
            continue
        targets, detected = [], []
        for j, plane in enumerate(PLANES):
            expected = data.annotations(study, plane)["raw"]
            idx = [lookup.pop(f"{study}/{plane}/{k}") for k in range(len(expected))]
            if not np.array_equal(y[idx], expected):
                raise ValueError(f"Wrong dev targets in {path}")
            planes[j].extend(idx)
            targets.append(expected)
            detected.append(z[idx] >= 0)
        truth.append(bounds(targets))
        boxes.append(bounds(detected))
    if lookup or fingerprint != sha(path):
        raise ValueError(f"Unexpected samples or modified predictions in {path}")
    ap = np.mean(
        [average_precision_score(y[ix], z[ix], average="macro") for ix in planes]
    )
    iou = summarize(np.stack(truth), np.stack(boxes))["iou"]
    return dict(
        run=path.parents[3].name,
        recipe=path.parents[2].name,
        source="local_final_predictions",
        dataset_sha256=data.fingerprint,
        predictions_sha256=fingerprint,
        step=meta["step"],
        weights=meta["prediction_weights"],
        dev_ap117=round(100 * float(ap), 4),
        box_iou117=round(100 * float(np.nanmean(iou)), 4),
    )


def rows(root):
    paths = sorted(
        root.glob(
            "[a-l][0-9][0-9]/*/fixed_split/predictions/validation_predictions_final.npz"
        )
    )
    if paths:
        data = release()
        for path in paths:
            yield score_export(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = list(rows(project_path("SKP_EXPERIMENTS_DIR")))
    with args.output.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} local exports to {args.output}")
