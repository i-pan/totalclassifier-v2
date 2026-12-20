"""Validate v1 semantics independently of compression, source snapshots and notes."""

from pathlib import Path
import json
from skp.paths import project_path
from .store import sha

ORIGINAL = "17aa50b1084eb0ff43555a37df2308f0bb254c88b710964ff78e368a03de2d52"
POLICY = Path(__file__).with_name("prepare") / "policy"
BUILD = project_path("SKP_GENERATED_DATA_DIR", "totalclassifier")
VERSION = "v1.0.0"
PINS = {
    "index.json": "64448b458e94f2ea2b1291ea75a453f36be6619862191fbdafa12244f0334a3b",
    "inputs/projection.json": "e6fd78ec471cb88af459567171f7c8729db4565888195645210f0e610472a732",
    "raw.npy": "fab49509b3cc3100b0cba4740147476bbd4a3ed9d8a1e4287528c2998c76135d",
    "targets.npy": "8e9322b7c3655830be898d791dae3f2c9fc98b73b4cad18821ceae52e33eba7c",
    "valid.npy": "92aa3c87a163a0391fbe9481e990d85df0fc375ad45cc05c6015b2bbaa3fd7b4",
    "usable.npy": "353c1504f8534870208279a5b6dd7c11103c2b4ac5de537dd486370e5fac1f6f",
}


def validate(path, manifest):
    import csv

    with (POLICY / "labels.csv").open() as f:
        labels = [r["label"] for r in csv.DictReader(f)]
    if manifest["labels"] != labels or manifest["corrupt_axial"] != {"s2132": [49]}:
        raise ValueError("Different v1 label order or corruption policy")
    for key, expected in PINS.items():
        if manifest["files"].get(key) != expected or sha(path / key) != expected:
            raise ValueError(f"v1 dataset mismatch: {key}")
    for key in ("objects.json", "offsets.npy"):
        if sha(path / key) != manifest["files"][key]:
            raise ValueError(f"Invalid cache index: {key}")


def resolve():
    path = BUILD / "versions" / VERSION
    if (path / "manifest.json").is_file():
        validate(path, json.loads((path / "manifest.json").read_bytes()))
        return BUILD, sha(path / "manifest.json")
    return project_path("SKP_SOURCE_DATA_DIR", "totalclassifier"), ORIGINAL
