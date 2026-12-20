"""Optional independent external benchmark. Run in a separate TotalSegmentator environment."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import os
import nibabel as nib
import numpy as np


def main(root):
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    if version("totalsegmentator") != "2.11.0":
        raise ValueError("Expected TotalSegmentator 2.11.0")
    files = sorted(root.glob("*/ct.nii.gz"))
    if not files:
        raise FileNotFoundError("Expected at least one case/ct.nii.gz")
    codes = {name: int(code) for code, name in class_map["total"].items()}
    if "vertebrae_L6" in codes or len(codes) != 117:
        raise ValueError("Unexpected reference vocabulary")
    output = root / "codes.json"
    if output.exists():
        if json.loads(output.read_text()) != codes:
            raise ValueError("Conflicting class map")
    else:
        if any(f.with_name("mask.nii.gz").exists() for f in files):
            raise FileExistsError("Use a separate empty reference dataset")
        with output.open("x") as f:
            json.dump(codes, f, sort_keys=True, indent=2)
    for f in files:
        target = f.with_name("mask.nii.gz")
        if target.exists():
            continue
        img = nib.as_closest_canonical(nib.load(f))
        if len(img.shape) != 3 or not np.allclose(
            img.affine[:3, :3] / np.array(img.header.get_zooms()), np.eye(3), atol=0.01
        ):
            raise ValueError("Expected orthogonal CT")
        mask = totalsegmentator(
            img,
            task="total",
            device="gpu",
            ml=True,
            fast=False,
            fastest=False,
            nr_thr_saving=1,
            nr_thr_resamp=1,
            quiet=True,
            skip_saving=True,
        )
        if mask.shape != img.shape or not np.allclose(
            mask.affine, img.affine, atol=1e-4, rtol=0
        ):
            raise ValueError("Teacher returned a different grid")
        tmp = f.with_name(".new-mask.nii.gz")
        nib.save(mask, tmp)
        tmp.replace(target)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
