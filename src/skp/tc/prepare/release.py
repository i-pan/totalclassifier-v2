"""Publish a version only after reconciling targets, image offsets, groups and exceptions."""

import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from ..identity import BUILD as ROOT, POLICY as INVENTORY
from skp.paths import project_path
from ..store import LAYOUT, PLANES, object_path, sha

SOURCE = project_path("SKP_SOURCE_DATA_DIR", "Totalsegmentator_dataset_v300")

POLICY = ("split", "train_ignore_pairs", "train_ignore_targets", "train_skip_slices")
ROLES = ("train", "dev", "reserve", "test", "hold")
INV = INVENTORY


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def check(ok, context):
    if not ok:
        raise ValueError(context)


def get_rules(path, roles, labels):
    rules = defaultdict(lambda: defaultdict(list))
    for key in POLICY[1:]:
        seen = set()
        for r in rows(path / (key + ".csv")):
            i = r["image_id"]
            check(roles[i] == "train", (i, key))
            target = labels.index(r["label"]) if "label" in r else None
            if key == "train_ignore_pairs":
                entry = target
            else:
                entry = (PLANES.index(r["plane"]), int(r["slice"]), target)
            check((i, entry) not in seen, (i, key, entry))
            seen.add((i, entry))
            rules[i][key].append(entry)
    return rules


def supervision(proj, shape, rule, role):
    # Keep the original any-nonzero target separately, even for invalid classes.
    raw = (proj & 1).astype(bool)
    y = (proj & 2).astype(bool) if role == "train" else raw.copy()
    valid = np.full_like(y, role != "hold")
    usable = np.full(len(y), role != "hold", bool)
    for j in rule.get("train_ignore_pairs", []):
        valid[:, j] = False
    for key in ("train_skip_slices", "train_ignore_targets"):
        for axis, k, j in rule.get(key, []):
            check(0 <= k < shape[axis], (axis, k, shape))
            row = sum(shape[:axis]) + k
            if key == "train_skip_slices":
                usable[row] = False
                valid[row] = False
            else:
                check(valid[row, j] and y[row, j], ("stale target", axis, k, j))
                valid[row, j] = False
    return raw, y, valid, usable


def assemble(dest, stage, audit, version, notes, parent):
    inputs = dest / "inputs"
    inputs.mkdir()
    for key in POLICY:
        shutil.copyfile(audit / (key + ".csv"), inputs / (key + ".csv"))
    for key in ["studies", "labels"]:
        shutil.copyfile(INV / (key + ".csv"), inputs / (key + ".csv"))
    shutil.copyfile(SOURCE / "meta.csv", inputs / "meta.csv")
    shutil.copyfile(stage / "projection.json", inputs / "projection.json")
    proj_info = json.loads((inputs / "projection.json").read_text())
    classes = rows(inputs / "labels.csv")
    labels = [r["label"] for r in classes]
    check(
        labels == proj_info["labels"] == sorted(set(labels))
        and len(labels) == 117
        and labels[104] == "vertebrae_L6",
        "label order",
    )
    check(
        [int(r["v3_alphabetical_index"]) for r in classes] == list(range(117)),
        "class indices",
    )
    studies = rows(inputs / "studies.csv")
    split = rows(inputs / "split.csv")
    part = {r["image_id"]: r for r in split}
    roles = {i: r["role"] for i, r in part.items()}
    check(
        len(studies)
        == len(split)
        == len(part)
        == len({r["image_id"] for r in studies})
        == 1939,
        "study count",
    )
    check(
        set(roles.values()) == set(ROLES) and set(roles) == set(proj_info["studies"]),
        "study IDs",
    )
    rules = get_rules(inputs, roles, labels)
    total = sum(int(r["n" + a]) for r in studies for a in "xyz")
    packed = {k: np.empty((total, 15), np.uint8) for k in ("raw", "targets", "valid")}
    use = np.zeros(total, bool)
    obj_index = {}
    index = {}
    offsets = []
    stats = defaultdict(Counter)
    groups = {}
    unique = set()
    start = 0
    for r in studies:
        i = r["image_id"]
        role = roles[i]
        digest = r["voxel_sha256"]
        check(
            (role == "test") == (r["split"] == "test")
            and r["split"] == part[i]["split"],
            i,
        )
        if role != "hold":
            check(
                digest not in unique
                and groups.setdefault(part[i]["group"], role) == role,
                ("leak", i),
            )
            unique.add(digest)
        shape = tuple(int(r["n" + a]) for a in "xyz")
        path = object_path(ROOT, digest)
        obj = json.loads(path.with_suffix(".json").read_text())
        off = np.asarray(obj["offsets"], dtype=np.int64)
        check(
            tuple(obj["shape"]) == shape
            and len(off) == 1 + sum(shape)
            and off[0] == 0
            and np.all(np.diff(off) > 0)
            and off[-1] == path.stat().st_size,
            ("cache", i),
        )
        obj_index[digest] = obj["sha256"]
        offsets.append(off)
        source_ct = nib.load(SOURCE / i / "ct.nii.gz")
        check(
            source_ct.shape == shape
            and nib.aff2axcodes(source_ct.affine) == ("R", "A", "S"),
            i,
        )
        index[i] = {
            "start": start,
            "offset_start": start + len(offsets) - 1,
            "shape": shape,
            "role": role,
            "group": part[i]["group"],
            "digest": digest,
            "affine": source_ct.affine.tolist(),
        }
        p = stage / (i + ".npy")
        check(sha(p) == proj_info["studies"][i]["output"], i)
        proj = np.load(p, allow_pickle=False)
        check(
            proj.shape == (sum(shape), 117)
            and proj.dtype == np.uint8
            and not ((proj == 2) | (proj > 3)).any(),
            i,
        )
        raw, y, valid, usable = supervision(proj, shape, rules.get(i, {}), role)
        ix = slice(start, start + len(proj))
        for k, a in zip(packed, (raw, y, valid)):
            packed[k][ix] = np.packbits(a, axis=1, bitorder="little")
        use[ix] = usable
        j = 0
        for plane, n in zip(PLANES, shape):
            z = slice(j, j + n)
            stats[role + "/" + plane].update(
                slices=n,
                usable=int(usable[z].sum()),
                valid_targets=int(valid[z].sum()),
                raw_positive=int(raw[z].sum()),
                valid_positive=int((y[z] & valid[z]).sum()),
                nonbinary_changes=int((raw[z] != y[z]).sum()),
            )
            j += n
        start += len(proj)
    for k, a in dict(**packed, usable=use, offsets=np.concatenate(offsets)).items():
        np.save(dest / (k + ".npy"), a)
    dump(dest / "index.json", index)
    dump(dest / "objects.json", obj_index)
    dump(dest / "summary.json", stats)
    # Freeze the reader and builder that define the semantics of this release.
    code = dest / "recipe"
    code.mkdir()
    for file in [
        Path("pyproject.toml"),
        Path("uv.lock"),
        *Path("src/skp/tc/prepare").glob("*.py"),
        Path("src/skp/tc/prepare/project.cpp"),
        Path("src/skp/tc/store.py"),
        Path("src/skp/tc/identity.py"),
    ]:
        (code / file).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(file, code / file)
    files = {
        str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }
    manifest = {
        "version": version,
        "parent": parent,
        "notes": notes,
        "source": "TotalSegmentator CT v3.0.0",
        "schema": 1,
        "layout": LAYOUT,
        "planes": PLANES,
        "labels": labels,
        "studies": Counter(roles.values()),
        "slices": total,
        "object_bytes": sum(object_path(ROOT, k).stat().st_size for k in obj_index),
        "files": files,
        "corrupt_axial": {"s2132": [49]},
    }
    from ..identity import validate

    validate(dest, manifest)
    dump(dest / "manifest.json", manifest)
    identity = sha(dest / "manifest.json")
    (dest / "SHA256").write_text(identity + "  manifest.json\n")
    return identity


def publish(version, stage, audit, notes, parent=None):
    check(re.fullmatch(r"v\d+\.\d+\.\d+", version), "use vMAJOR.MINOR.PATCH")
    versions = ROOT / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    path = versions / version
    if path.exists():
        raise FileExistsError(f"{version} already exists. Choose a new version.")
    if parent:
        check(re.fullmatch(r"v\d+\.\d+\.\d+", parent), "invalid parent")
        parent = {"version": parent, "sha256": sha(versions / parent / "manifest.json")}
    with TemporaryDirectory(dir=versions) as tmp:
        work = Path(tmp) / version
        work.mkdir()
        digest = assemble(work, stage, audit, version, notes, parent)
        for f in work.rglob("*"):
            if f.is_file():
                os.chmod(f, 0o444)
        work.rename(path)
    print(version, digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version")
    p.add_argument("--stage", type=Path, default=ROOT / "staging" / "v1.0.0")
    p.add_argument("--audit", type=Path, default=INVENTORY)
    p.add_argument("--parent")
    p.add_argument("--notes", required=True)
    publish(**vars(p.parse_args()))
