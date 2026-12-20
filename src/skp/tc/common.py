import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from skp.paths import project_path as project_path
from .reader import Release
from .store import PLANES

from .identity import resolve

DATA_ROOT, SHA = resolve()


def release():
    return Release("v1.0.0", DATA_ROOT, SHA)


def score(y, z, plane, labels):
    rows = []
    auc = []
    for p in range(3):
        ix = plane == p
        if not ix.any():
            continue
        t = y[ix].astype(bool)
        pred = z[ix]
        keep = (t.sum(0) > 0) & (t.sum(0) < len(t))
        ap = np.full(len(labels), np.nan)
        if keep.any():
            ap[keep] = average_precision_score(t[:, keep], pred[:, keep], average=None)
            auc.append(roc_auc_score(t[:, keep], pred[:, keep], average="macro"))
        rows.append(ap)
    a = np.array(rows)
    if not auc:
        return {"map_macro": 0.0}, a
    metrics = {
        f"map_{name}": float(np.nanmean(v))
        for name, v in zip(
            [name for j, name in enumerate(PLANES) if (plane == j).any()], a
        )
    }
    metrics["map_worst_plane"] = min(metrics.values())
    metrics["map_macro"] = np.nanmean(a)
    metrics["map_macro_116"] = np.nanmean(a[:, np.asarray(labels) != "vertebrae_L6"])
    metrics["auroc_macro"] = np.mean(auc)
    return {k: float(v) for k, v in metrics.items()}, a
