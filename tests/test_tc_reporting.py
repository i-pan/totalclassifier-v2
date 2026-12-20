import json
from types import SimpleNamespace

import numpy as np
import pytest
import tc_ledger
from tc_summary import summarize


def test_local_lineage(tmp_path, monkeypatch):
    archive = tmp_path / "docs/results/atto"
    archive.mkdir(parents=True)
    (archive / "external.csv").write_text("model,iso\nl02,95.55\n")
    assert list(tc_ledger.rows(tmp_path)) == []
    y = np.eye(2, dtype=bool)
    data = SimpleNamespace(
        labels=("a", "b"),
        fingerprint="dataset",
        index={"demo": {"role": "dev"}},
        annotations=lambda *_: {"raw": y},
    )
    monkeypatch.setattr(tc_ledger, "release", lambda: data)
    ids = [f"demo/{p}/{i}" for p in tc_ledger.PLANES for i in range(2)]
    targets = np.tile(y, (3, 1))
    meta = json.dumps(
        dict(
            target_order=data.labels,
            activation="identity",
            data_provenance={"sha256": "dataset"},
            step=5,
            prediction_weights="ema",
        )
    )
    for i, recipe in enumerate(("first", "second")):
        p = tmp_path / "l02" / recipe / "fixed_split/predictions"
        p.mkdir(parents=True)
        z = (targets.astype(float) * 2 - 1) * (-1) ** i
        np.savez(
            p / "validation_predictions_final.npz",
            sample_ids=ids,
            targets=targets,
            predictions=z,
            metadata=meta,
        )
    first, second = tc_ledger.rows(tmp_path)
    assert first["dev_ap117"] == 100 and second["dev_ap117"] == 50
    assert first["box_iou117"] == 100 and second["box_iou117"] == 0
    assert first["predictions_sha256"] != second["predictions_sha256"]
    assert not any(k.startswith(("rsna", "timing")) for k in first)
    np.savez(
        p / "validation_predictions_final.npz",
        sample_ids=ids,
        targets=~targets,
        predictions=z,
        metadata=meta,
    )
    with pytest.raises(ValueError, match="Wrong dev targets"):
        list(tc_ledger.rows(tmp_path))


def test_reject_mixed_summary(tmp_path):
    for role, n, modes in [
        ("dev", 120, ("native", "single", "soft", "lung")),
        ("reserve", 80, ("native",)),
        ("test", 109, ("native",)),
        ("rsna", 200, ("iso",)),
    ]:
        for mode in modes:
            record = dict(
                release="v",
                role=role,
                variant="fast",
                mode=mode,
                studies=n,
                supported=116,
                cohort="other",
                boxes={"0": {}, "5": {}, "10": {}},
                map=0.5,
            )
            for p in tc_ledger.PLANES:
                record[p] = {"mean": 0.5, "labels": {"a": 0.5}}
            (tmp_path / f"fast-{role}-{mode}.json").write_text(json.dumps(record))
    assert len(list(summarize(tmp_path, "v", ["fast"], False))) == 18
    with pytest.raises(ValueError, match="fast-rsna-iso"):
        list(summarize(tmp_path, "v", ["fast"], True))
    with pytest.raises(ValueError, match="fast-dev-native"):
        list(summarize(tmp_path, "wrong", ["fast"], False))
