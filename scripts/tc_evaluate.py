"""Single-variant internal or independent external scoring. All inputs are in RAS order."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from skp.paths import project_path
from skp.tc.common import release
from totalclassifier import PLANES, load_model, predict, digest, canonical
from tc_boxes import bounds, summarize


def internal(role, labels):
    ds = release()
    assert tuple(labels) == ds.labels
    for i, r in ds.index.items():
        if r["role"] != role:
            continue
        volume = ds.read(i, "axial", 0, r["shape"][2])["hu"][:, ::-1].transpose(2, 1, 0)
        yield volume, None, [ds.annotations(i, p)["raw"] for p in PLANES]


def external(folder, labels):
    import nibabel as nib

    files = sorted(folder.glob("*/ct.nii.gz"))
    if not files:
        raise ValueError("Expected case/ct.nii.gz and case/mask.nii.gz")
    codes = json.loads((folder / "codes.json").read_text())
    ids = np.array([codes.get(label, -1) for label in labels])
    if (
        (ids == 0).any()
        or len(set(ids[ids > 0])) != (ids > 0).sum()
        or not (ids > 0).any()
    ):
        raise ValueError("Provide unique positive integer label codes")
    for file in files:
        image = canonical(nib.load(file))
        seg = canonical(nib.load(file.with_name("mask.nii.gz")))
        if image.shape != seg.shape or not np.allclose(
            image.affine, seg.affine, atol=1e-4, rtol=0
        ):
            raise ValueError("Mask grid differs from CT")
        mask = np.asanyarray(seg.dataobj)
        if not np.issubdtype(mask.dtype, np.integer) or mask.min() < 0:
            raise ValueError("Expected nonnegative integer mask")
        truth = []
        for axis in range(3):
            y = np.stack(
                [
                    np.isin(ids, np.unique(frame)).astype(np.int8)
                    for frame in np.moveaxis(mask, axis, 0)
                ]
            )
            y[:, ids < 0] = -1
            truth.append(y)
        yield image.get_fdata(dtype=np.float32), image.header.get_zooms(), truth


def report(rows, model):
    result = {"studies": len(rows)}
    arrays = [np.concatenate([r[0][j] for r in rows]) for j in range(3)]
    supported = (arrays[0] >= 0).all(0)
    if not supported.any():
        raise ValueError("No shared labels")
    result["supported"] = int(supported.sum())
    all_ap = []
    for j, p in enumerate(PLANES):
        y = arrays[j]
        z = np.concatenate([r[1][j] for r in rows])
        keep = supported & (y.sum(0) > 0) & (y.sum(0) < len(y))
        if not keep.any():
            raise ValueError("No evaluable labels")
        ap = np.atleast_1d(
            average_precision_score(y[:, keep], z[:, keep], average=None)
        )
        result[p] = dict(
            mean=float(ap.mean()),
            labels=dict(zip(np.array(model.labels)[keep], ap.tolist())),
        )
        all_ap.append(ap.mean())
    result["map"] = float(np.mean(all_ap))
    gt = np.stack([bounds([a[:, supported] > 0 for a in y]) for y, _ in rows])
    threshold = model.thresholds["box"]
    box = np.stack(
        [
            bounds([a[:, supported] >= np.log(threshold / (1 - threshold)) for a in z])
            for _, z in rows
        ]
    )
    result["boxes"] = {}
    for margin in (0, 5, 10):
        pred = box.copy()
        shape = np.array([[len(a) for a in y] for y, _ in rows])[:, None, :]
        found = box[..., 1].all(-1)
        pred[..., 0] = np.maximum(0, pred[..., 0] - margin)
        pred[..., 1] = np.minimum(shape, pred[..., 1] + margin)
        pred[~found] = 0
        stats = summarize(gt, pred)

        def size(b):
            return np.prod(np.maximum(0, b[..., 1] - b[..., 0]), axis=-1)

        inter = size(
            np.stack(
                [
                    np.maximum(gt[..., 0], pred[..., 0]),
                    np.minimum(gt[..., 1], pred[..., 1]),
                ],
                -1,
            )
        )
        pos = size(gt) > 0
        scores = {
            k: float(np.nanmean(v)) if np.isfinite(v).any() else None
            for k, v in stats.items()
        }
        scores.update(
            full_box_coverage=float(np.mean(inter[pos] == size(gt)[pos])),
            mean_box_coverage=float(np.mean(inter[pos] / size(gt)[pos])),
            excess_over_gt=float(
                np.mean((size(pred)[pos] - inter[pos]) / size(gt)[pos])
            ),
        )
        result["boxes"][str(margin)] = scores
    return result


def evaluate(model, cases, mode):
    rows = []
    times = []
    for k, (image, spacing, y) in enumerate(cases, 1):
        slot = {"soft": 1, "lung": 2}.get(mode)
        if slot is not None:
            low, width = (-150, 400) if slot == 1 else (-1350, 1500)
            image = np.clip((image.astype("f") - low) / width, 0, 1)
        start = time.monotonic()
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=model.linear.weight.is_cuda
        ):
            z = predict(
                model,
                image,
                spacing=spacing if mode == "iso" else None,
                slot=slot,
                single=mode == "single",
                logits=True,
            )
        times.append(time.monotonic() - start)
        if any(
            z[p].shape != a.shape or not np.isfinite(z[p]).all()
            for p, a in zip(PLANES, y)
        ):
            raise ValueError("Invalid predictions")
        rows.append((y, [z[p] for p in PLANES]))
        if k % 20 == 0:
            print(k, flush=True)
    result = report(rows, model)
    result["median_seconds"] = float(np.median(times[1:] or times))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("variant")
    p.add_argument("role", choices=["dev", "reserve", "test", "external"])
    p.add_argument("--folder", type=Path)
    p.add_argument(
        "--mode", choices=["native", "iso", "single", "soft", "lung"], default="native"
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    root = project_path("SKP_MODELS_DIR", a.name)
    dest = project_path("SKP_REPORTS_DIR", a.name)
    dest.mkdir(parents=True, exist_ok=True)
    model = load_model(a.variant, root=root, device=a.device)
    cases = (
        external(a.folder, model.labels)
        if a.role == "external"
        else internal(a.role, model.labels)
    )
    metrics = evaluate(model, cases, a.mode)
    metrics.update(
        release=digest(root / "release.json"),
        role=a.role,
        mode=a.mode,
        variant=a.variant,
    )
    with (dest / f"{a.variant}-{a.role}-{a.mode}.json").open("x") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    print(a.variant, a.role, a.mode, metrics["map"], flush=True)
