"""Project every supplied segmentation, including empty files, onto native indices."""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..identity import BUILD as ROOT, POLICY as INVENTORY
from skp.paths import project_path
from ..store import sha

SOURCE = project_path("SKP_SOURCE_DATA_DIR", "Totalsegmentator_dataset_v300")


def init(so):
    global project
    project = ct.CDLL(so).project
    project.argtypes = [ct.c_char_p, ct.c_size_t] + [ct.c_int] * 3 + [ct.c_void_p]


def run(item):
    row, labels, directory = item
    sid = row["image_id"]
    dim = tuple(int(row["n" + a]) for a in "xyz")
    maskdir = SOURCE / sid / "segmentations"
    if sorted(p.name[:-7] for p in maskdir.glob("*.nii.gz")) != labels:
        raise ValueError(sid)
    proj = np.zeros((len(labels), sum(dim)), np.uint8)
    hashes = {}
    for j, name in enumerate(labels):
        raw = (maskdir / (name + ".nii.gz")).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        code = project(
            raw,
            len(raw),
            *dim,
            proj[j].ctypes.data,
        )
        if code:
            raise ValueError((sid, name, code))
    dest = directory / (sid + ".npy")
    np.save(dest, proj.T.copy())
    return sid, {"source": hashes, "output": sha(dest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--stage", default="v1.0.0")
    args = parser.parse_args()
    directory = ROOT / "staging" / args.stage
    directory.mkdir(exist_ok=False, parents=True)
    root = INVENTORY
    with (root / "labels.csv").open() as f:
        labels = [r["label"] for r in csv.DictReader(f)]
    with (root / "studies.csv").open() as f:
        studies = list(csv.DictReader(f))
    jobs = [(r, labels, directory) for r in studies]
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp + "/project.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-l:libdeflate.so.0",
                "-o",
                so,
            ],
            check=True,
        )
        with mp.Pool(args.workers, initializer=init, initargs=(so,)) as pool:
            for n, (sid, a) in enumerate(pool.imap_unordered(run, jobs), 1):
                result[sid] = a
                if n % 100 == 0 or n == len(jobs):
                    print(n, len(jobs), flush=True)
    from ..identity import PINS

    (directory / "projection.json").write_text(
        json.dumps({"labels": labels, "studies": result}, sort_keys=True)
    )

    if sha(directory / "projection.json") != PINS["inputs/projection.json"]:
        raise ValueError(
            "Source masks or projections differ from the audited v3 release"
        )
