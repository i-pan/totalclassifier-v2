"""Optional adapter for owners of the original local validation catalog."""

import argparse
import csv
import json
from pathlib import Path

import blosc2
import numpy as np
from skp.paths import project_path
from tc_evaluate import evaluate
from totalclassifier import PLANES, load_model, digest


def catalog(manifest, cache):
    if (
        digest(manifest)
        != "4ccd66543e03af31044ca63d040686faa573234e30b244053343ade476f5daa0"
    ):
        raise ValueError("Expected frozen external holdout")
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    indices = {
        k: v
        for f in cache.glob("*/index.json")
        for k, v in json.loads(f.read_bytes()).items()
    }
    assert len(rows) == len({r["group"] for r in rows}) == 200
    for r in rows:
        path = Path(r["catalog"])
        assert digest(path) == r["catalog_sha256"] and r["split"] == "locked"
        assert path.stem in indices
    return rows, indices


def cases(rows, indices, cache, folder, labels):
    for r in rows:
        path = Path(r["catalog"])
        d = json.loads(path.read_bytes())
        assert d["source"] == r["source"] and d["shape"] == [
            int(r[k]) for k in ["n", "rows", "cols"]
        ]
        assert d["orientation"][0] > 0.9 and d["orientation"][4] > 0.9
        assert np.all(np.diff([f[3][2] for f in d["frames"]]) > 0)
        img = np.empty(d["shape"], dtype="f")
        seen = set()
        for rec in indices[path.stem]["records"]:
            with (cache / r["source"] / rec["shard"]).open("rb") as stream:
                assert len(rec["blocks"]) == rec["hi"] - rec["lo"]
                for k, (offset, length, _) in enumerate(rec["blocks"], rec["lo"]):
                    if k in seen:
                        continue
                    stream.seek(rec["offset"] + offset)
                    buf = blosc2.decompress2(stream.read(length), nthreads=1)
                    pixels = np.frombuffer(buf, dtype=d["dtype"]).reshape(img.shape[1:])
                    scale, bias = d["frames"][k][4:6]
                    np.multiply(pixels, scale, out=img[k], dtype=np.float32)
                    img[k] += bias
                    seen.add(k)
        assert seen == set(range(len(img)))
        base = folder / r["id"]
        meta = json.loads((base / "complete.json").read_text())
        assert (
            meta["catalog_sha256"] == r["catalog_sha256"]
            and digest(base / "counts.npz") == meta["counts_sha256"]
        )
        with np.load(base / "counts.npz") as counts:
            assert tuple(counts["labels"]) == labels
            assert np.array_equal(counts["valid"], np.asarray(labels) != "vertebrae_L6")
            y = [np.sign(counts[p]).astype(np.int8) for p in PLANES]
        spacing = [float(r[k]) for k in ("col_mm", "row_mm", "interval_mm")]
        yield img.T[::-1, ::-1], spacing, [y[0][::-1], y[1][::-1], y[2]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("manifest", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--variant", choices=["fast", "balanced", "large"], required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    rows, indices = catalog(args.manifest, args.cache)
    folder = project_path("SKP_GENERATED_DATA_DIR", "rsna-locked-v1")
    root = project_path("SKP_MODELS_DIR", args.name)
    dest = project_path("SKP_REPORTS_DIR", args.name)
    model = load_model(args.variant, root=root, device="cpu" if args.check else "cuda")
    if args.check:
        for x, s, y in cases(rows[:2], indices, args.cache, folder, model.labels):
            assert x.shape == tuple(map(len, y))
        print("Catalog and sample geometry OK")
    else:
        for i in (0, 1):
            assert (folder / f"lane-{i}.complete").read_text() == digest(args.manifest)
        for mode in ("iso", "native", "single"):
            target = dest / f"{args.variant}-rsna-{mode}.json"
            if target.exists():
                assert json.loads(target.read_text())["release"] == digest(
                    root / "release.json"
                )
                continue
            result = evaluate(
                model, cases(rows, indices, args.cache, folder, model.labels), mode
            )
            result.update(
                release=digest(root / "release.json"),
                cohort=digest(args.manifest),
                variant=args.variant,
                mode=mode,
            )
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
            tmp.replace(target)
            print(args.variant, mode, result["map"], flush=True)
