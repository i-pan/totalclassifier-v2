"""Compare A00 and SKPv2 development exports on the intersection of label names."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from .common import PLANES, release


def analyze(path, data, studies):
    with np.load(path, allow_pickle=False) as f:
        ids = f["sample_ids"].tolist()
        y = f["targets"]
        if "metadata" in f:
            m = json.loads(str(f["metadata"]))
            assert m["data_provenance"]["sha256"] == data.fingerprint
            labels = m["target_order"]
            z = f["predictions"]
        else:
            labels = f["labels"].tolist()
            z = f["logits"]
    common = [label for label in data.labels if label != "vertebrae_L6"]
    cols = [labels.index(label) for label in common]
    expected = {}
    for i in studies:
        for p in PLANES:
            raw = data.annotations(i, p)["raw"]
            for k, row in enumerate(raw):
                expected[f"{i}/{p}/{k}"] = row
    assert len(ids) == len(expected) == len(set(ids)) and set(ids) == set(expected)
    y, z = y[:, cols].astype(bool), z[:, cols]
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(
        y,
        np.stack([expected[k] for k in ids])[
            :, [data.labels.index(label) for label in common]
        ],
    )
    sid, p, _ = np.array([k.split("/") for k in ids]).T
    for group in (
        "all",
        "fresh",
        "long",
        "extra_long",
        "short",
        "thick",
        "artifact_proxy",
        "under18",
    ):
        members = [
            i
            for i, r in studies.items()
            if group == "all"
            or (
                r["age_group"] == "under18"
                if group == "under18"
                else r[group] == "True"
            )
        ]
        mask = np.isin(sid, members)
        scores = []
        for plane in PLANES:
            ix = mask & (p == plane)
            t = y[ix]
            keep = t.any(0) & ~t.all(0)
            if not keep.any():
                raise ValueError(group)
            a = average_precision_score(t[:, keep], z[ix][:, keep], average=None)
            scores.append((np.mean(a), int(keep.sum())))
        yield [
            path.stem,
            group,
            len(members),
            int(mask.sum()),
            *(round(s * 100, 3) for s, n in scores),
            round(np.mean([s for s, n in scores]) * 100, 3),
            *(n for s, n in scores),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = release()
    with (data.path / "inputs" / "split.csv").open() as f:
        studies = {r["image_id"]: r for r in csv.DictReader(f) if r["role"] == "dev"}
    assert set(studies) == {i for i, r in data.index.items() if r["role"] == "dev"}
    with args.output.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "export",
                "group",
                "studies",
                "slices",
                *PLANES,
                "macro_ap_percent",
                *["supported_" + p for p in PLANES],
            ]
        )
        for path in args.files:
            writer.writerows(analyze(path, data, studies))
