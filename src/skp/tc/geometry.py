"""Controlled A00 sensitivity check on long development studies."""

import csv
import os
import cv2
import numpy as np
import mlflow
from .common import release, project_path
from .reference import Published, REV, evaluate


def prepare(hu, mode):
    window, resize = mode.split("_")
    lo, hi = {"soft": (-150, 250), "broad": (-1000, 1500)}[window]
    n, h, w = hu.shape
    sx, sy = 256 / w, 256 / h
    if resize == "fit":
        sx = sy = min(sx, sy)
    matrix = np.array(
        [[sx, 0, 127.5 - (w - 1) * sx / 2], [0, sy, 127.5 - (h - 1) * sy / 2]]
    )
    x = np.empty((n, 256, 256), dtype=np.float32)
    for i, frame in enumerate(hu):
        cv2.warpAffine(
            np.clip(frame.astype("f"), lo, hi),
            matrix,
            (256, 256),
            dst=x[i],
            borderValue=float(lo),
        )
    return (x - lo) / (hi - lo) * 2 - 1


if __name__ == "__main__":
    cv2.setNumThreads(1)
    data = release()
    with (data.path / "inputs" / "split.csv").open() as f:
        studies = {
            r["image_id"]
            for r in csv.DictReader(f)
            if r["role"] == "dev" and r["long"] == "True"
        }
    assert len(studies) == 8
    labels = [name for name in data.labels if name != "vertebrae_L6"]
    model = Published(labels).cuda().eval()
    root = project_path("SKP_EXPERIMENTS_DIR", "a00_geometry", os.environ["TC_RUN"])
    root.mkdir(parents=True, exist_ok=False)
    mlflow.set_experiment("totalclassifier")
    with mlflow.start_run(run_name="a00_geometry_" + root.name):
        mlflow.log_params(
            dict(
                revision=REV,
                dataset=data.fingerprint,
                split="dev_long",
                interpolation="float32 warpAffine",
                chunk=128,
            )
        )
        for mode in ["soft_fit", "broad_fit", "soft_stretch", "broad_stretch"]:
            evaluate(
                mode, data, model, labels, root, subset=studies, preprocess=prepare
            )
