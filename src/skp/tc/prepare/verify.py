"""Verify a release. Full mode also hashes the shared CT cache."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..identity import BUILD
from ..reader import DEFAULT_VERSION, Release
from .release import check, rows
from ..store import PLANES, object_path, sha


def verify(ds, full=False):
    for file, checksum in ds.manifest["files"].items():
        check(sha(ds.path / file) == checksum, file)
    objects = json.loads((ds.path / "objects.json").read_text())
    check(
        set(objects) == {rec["digest"] for rec in ds.index.values()}, "object registry"
    )
    if full:

        def compare(k):
            check(sha(object_path(ds.root, k)) == objects[k], k)

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(compare, objects))
    inputs = ds.path / "inputs"
    pairs = rows(inputs / "train_ignore_pairs.csv")
    targets = rows(inputs / "train_ignore_targets.csv")
    skips = rows(inputs / "train_skip_slices.csv")
    train_groups = set()
    held = {}
    total = 0
    counts = Counter()
    for i, r in ds.index.items():
        role = r["role"]
        if role != "hold":
            check(r["digest"] not in train_groups, "duplicated CT")
            train_groups.add(r["digest"])
            check(held.setdefault(r["group"], role) == role, i)
        for p in PLANES:
            a, b = ds.bounds(i, p)
            check(a == total and b > a, ("index", i, p))
            total = b
            counts[role] += b - a
            ann = ds.annotations(i, p)
            if role == "hold":
                check(not ann["valid"].any() and not ann["usable"].any(), i)
            elif role != "train":
                check(
                    ann["valid"].all()
                    and ann["usable"].all()
                    and np.array_equal(ann["raw"], ann["targets"]),
                    i,
                )
    check(total == len(ds.usable) == ds.manifest["slices"], "slice total")
    check(len(ds.offsets) == total + len(ds.index), "offset count")
    expected = np.ones((total, len(ds.labels)), bool)
    use = np.ones(total, bool)
    for i, r in ds.index.items():
        if r["role"] == "hold":
            region = slice(r["start"], r["start"] + sum(r["shape"]))
            use[region] = False
    for row in pairs:
        i = row["image_id"]
        rec = ds.index[i]
        expected[
            rec["start"] : rec["start"] + sum(rec["shape"]),
            ds.labels.index(row["label"]),
        ] = False
    for row in skips:
        use[ds.bounds(row["image_id"], row["plane"])[0] + int(row["slice"])] = False
    for row in targets:
        k = ds.bounds(row["image_id"], row["plane"])[0] + int(row["slice"])
        expected[k, ds.labels.index(row["label"])] = False
    expected[~use] = False
    check(np.array_equal(use, ds.usable), "input usability")
    check(
        np.array_equal(np.packbits(expected, axis=1, bitorder="little"), ds.valid),
        "target validity",
    )
    print(ds.version, ds.fingerprint)
    print("Verified", total, "slice rows and", expected.size, "class validity flags.")
    print("Rows by role", dict(counts))
    if full:
        print("Verified all", len(objects), "shared CT file hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    verify(Release(args.version, BUILD), args.full)
