"""Build shared, immutable image objects. Cache hits are verified by checksum."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os

import blosc2
import nibabel as nib
import numpy as np

from ..identity import BUILD as ROOT, POLICY as INVENTORY
from skp.paths import project_path
from ..store import PLANES, object_path, orient, read_frames, sha

SOURCE = project_path("SKP_SOURCE_DATA_DIR", "Totalsegmentator_dataset_v300")


def cache(row):
    blosc2.set_nthreads(1)
    digest = row["voxel_sha256"]
    dest = object_path(ROOT, digest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    info = dest.with_suffix(".json")
    shape = tuple(int(row["n" + a]) for a in "xyz")
    if info.exists():
        old = json.loads(info.read_text())
        if tuple(old["shape"]) != shape or sha(dest) != old["sha256"]:
            raise ValueError(f"Prior object mismatch {dest}")
        return dest.stat().st_size
    src = SOURCE / row["image_id"] / "ct.nii.gz"
    image = nib.load(src)
    a = np.asarray(image.dataobj)
    if (
        a.dtype != np.dtype("<i2")
        or a.shape != shape
        or nib.aff2axcodes(image.affine) != ("R", "A", "S")
        or hashlib.sha256(np.ascontiguousarray(a.T)).hexdigest() != digest
    ):
        raise ValueError(f"Inventory mismatch for {src}")
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    offsets = [0]
    checksum = hashlib.sha256()
    with tmp.open("wb") as stream:
        for plane in PLANES:
            for frame in orient(a, plane):
                buf = blosc2.compress(
                    np.ascontiguousarray(frame),
                    typesize=2,
                    clevel=3,
                    filter=blosc2.Filter.BITSHUFFLE,
                    codec=blosc2.Codec.LZ4,
                )
                stream.write(buf)
                checksum.update(buf)
                offsets.append(offsets[-1] + len(buf))
    start = 0
    index = np.array(offsets, dtype=np.int64)
    for plane in PLANES:
        view = orient(a, plane)
        for j in range(0, len(view), 32):
            group = view[j : j + 32]
            result = read_frames(tmp, index, start + j, len(group), group.shape[1:])
            if not np.array_equal(group, result):
                raise OSError(f"Round trip failed for {src} {plane} {j}")
        start += len(view)
    tmp.replace(dest)
    tmp.write_text(
        json.dumps({"shape": shape, "sha256": checksum.hexdigest(), "offsets": offsets})
    )
    tmp.replace(info)
    return offsets[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with (INVENTORY / "studies.csv").open() as f:
        rows = list(csv.DictReader(f))
    unique = {r["voxel_sha256"]: r for r in rows}
    total = 0
    with mp.Pool(args.workers) as pool:
        for j, n in enumerate(
            pool.imap_unordered(cache, unique.values(), chunksize=1), 1
        ):
            total += n
            if j % 50 == 0 or j == len(unique):
                print(j, len(unique), round(total / 2**30, 2), "GiB", flush=True)
