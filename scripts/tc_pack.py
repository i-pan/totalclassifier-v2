"""Cache train-only aligned uint8 label layers with exact overlaps."""

import argparse
import ctypes as c
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import blosc2
import numpy as np
from skp.paths import project_path
from skp.tc.common import release, PLANES, SHA
from skp.tc.store import orient, sha

out = project_path("SKP_GENERATED_DATA_DIR", "tc_masks_v1")
source = project_path("SKP_SOURCE_DATA_DIR", "Totalsegmentator_dataset_v300")
data = release()
pins = json.loads((data.path / "inputs/projection.json").read_text())["studies"]


def build(i):
    rec = data.index[i]
    assert rec["role"] == "train"
    target = out / (i + ".bin")
    meta = out / (i + ".json")
    if (
        meta.exists()
        and target.is_file()
        and json.loads(meta.read_text()).get("sha") == SHA
        and json.loads(meta.read_text())["digest"] == sha(target)
    ):
        return
    x, y, z = rec["shape"]
    layers = np.zeros((16, z, y, x), np.uint8)
    seen = np.zeros((117, x + y + z), np.uint8)
    anns = [data.annotations(i, p) for p in PLANES]
    raw = np.concatenate([a["raw"] for a in anns])
    depth = 1
    for j, label in enumerate(data.labels):
        if not raw[:, j].any():
            continue
        src = (source / i / "segmentations" / (label + ".nii.gz")).read_bytes()
        assert hashlib.sha256(src).hexdigest() == pins[i]["source"][label], (i, label)
        level = add(
            src,
            len(src),
            x,
            y,
            z,
            j + 1,
            layers.ctypes.data,
            len(layers),
            seen[j].ctypes.data,
        )
        assert level >= 0, (i, label, level)
        depth = max(depth, level)
    valid = np.concatenate([a["valid"] for a in anns])
    targets = np.concatenate([a["targets"] for a in anns])
    assert np.array_equal(seen.T[valid], targets[valid]), i
    tmp = target.with_suffix(".part")
    offsets = []
    with tmp.open("wb") as f:
        for p in PLANES:
            for layer in layers[:depth]:
                for frame in orient(layer.T, p):
                    offsets.append(f.tell())
                    if frame.any():
                        f.write(
                            blosc2.compress(
                                np.ascontiguousarray(frame),
                                typesize=1,
                                clevel=1,
                                filter=blosc2.Filter.NOFILTER,
                                codec=blosc2.Codec.LZ4,
                            )
                        )
        offsets.append(f.tell())
    tmp.replace(target)
    tmp = meta.with_suffix(".meta")
    tmp.write_text(
        json.dumps(dict(sha=SHA, depth=depth, offsets=offsets, digest=sha(target)))
    )
    tmp.replace(meta)


def init():
    global add
    blosc2.set_nthreads(1)
    add = c.CDLL(str(out / "pack.so")).add_mask
    add.argtypes = [
        c.c_char_p,
        c.c_size_t,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_int,
        c.c_void_p,
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected a positive worker count")
    out.mkdir(exist_ok=True, parents=True)
    marker = out / "complete"
    if marker.exists() and marker.read_text() != SHA:
        raise ValueError("Use a separate generated-data directory for this release")
    if marker.exists():
        marker.unlink()  # Prevent partially repaired caches from being accepted.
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
            str(out / "pack.so"),
        ],
        check=True,
    )
    studies = [i for i, r in data.index.items() if r["role"] == "train"]
    init()
    build(studies[0])
    print("first study verified", len(studies))
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for j, _ in enumerate(pool.map(build, studies), 1):
            if j % 25 == 0:
                print(j, flush=True)
    (out / "complete").write_text(SHA)
    print("complete", len(studies))
