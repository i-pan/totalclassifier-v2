"""Lossless RAS multi-plane cache. Offsets address one independently compressed image."""

import hashlib
from pathlib import Path

import blosc2
import numpy as np

PLANES = ("sagittal", "coronal", "axial")
LAYOUT = "ras-lz4-v1"
ROOT = Path("data/totalclassifier")
SOURCE = Path("data/Totalsegmentator_dataset_v300")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def orient(xyz, plane):
    # [slice, row, column]. Superior is up in reformats and anterior is up in axial.
    return xyz.transpose(
        {"sagittal": (0, 2, 1), "coronal": (1, 2, 0), "axial": (2, 1, 0)}[plane]
    )[:, ::-1, :]


def object_path(root, digest):
    return root / "objects" / LAYOUT / digest[:2] / (digest + ".tc")


def read_frames(path, offsets, start, count, hw):
    """Read contiguous frames with a single range read and decompress directly to int16."""
    result = np.empty((count, *hw), dtype="<i2")
    pos = offsets[start : start + count + 1]
    if start < 0 or count < 1 or len(pos) != count + 1:
        raise IndexError((start, count))
    with open(path, "rb", buffering=0) as stream:
        stream.seek(int(pos[0]))
        data = memoryview(stream.read(int(pos[-1] - pos[0])))
    if len(data) != pos[-1] - pos[0]:
        raise OSError(f"Short read from {path}")
    rel = pos - pos[0]
    for k, dest in enumerate(result):
        blosc2.decompress(data[rel[k] : rel[k + 1]], dst=dest)
    return result
