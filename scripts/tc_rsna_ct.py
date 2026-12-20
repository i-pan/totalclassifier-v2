# /// script
# requires-python = ">=3.11"
# dependencies = ["pydicom>=3,<4", "python-gdcm>=3.0", "numpy>=1.26", "nibabel>=5.3", "scipy>=1.12"]
# ///
"""Convert one classic RSNA CT series to a new evaluation case, without DICOM identifiers."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np


def convert(files, stored_hu=False, assume_ct=False):
    import pydicom

    if len(files) < 2:
        raise ValueError("Need at least two .dcm slices from one series")
    pairs = [(pydicom.dcmread(f, stop_before_pixels=True), f) for f in files]
    first = pairs[0][0]
    orient = np.asarray(first.ImageOrientationPatient, float).reshape(2, 3)
    spacing = np.asarray(first.PixelSpacing, float)
    if not np.allclose(orient @ orient.T, np.eye(2), atol=1e-4) or not np.all(
        spacing > 0
    ):
        raise ValueError("Invalid orientation or spacing")
    normal = np.cross(*orient)
    seen = set()
    for ds, _ in pairs:
        if (
            ds.get("Modality", "CT" if assume_ct else "") != "CT"
            or int(ds.get("NumberOfFrames", 1)) != 1
            or ds.PhotometricInterpretation != "MONOCHROME2"
            or ds.SeriesInstanceUID != first.SeriesInstanceUID
            or ds.StudyInstanceUID != first.StudyInstanceUID
            or ds.SOPInstanceUID in seen
            or (ds.Rows, ds.Columns) != (first.Rows, first.Columns)
            or "LOCALIZER" in ds.get("ImageType", [])
            or not np.allclose(ds.PixelSpacing, spacing, atol=1e-4)
            or not np.allclose(ds.ImageOrientationPatient, orient.ravel(), atol=1e-4)
        ):
            raise ValueError(
                "Expected one consistent single-frame monochrome CT series. For verified CT with missing Modality use --assume-ct."
            )
        seen.add(ds.SOPInstanceUID)
    pairs.sort(key=lambda item: np.dot(item[0].ImagePositionPatient, normal))
    pos = np.array([ds.ImagePositionPatient for ds, _ in pairs], float)
    step = (pos[-1] - pos[0]) / (len(pos) - 1)
    dz = step @ normal
    residual = pos - pos[0] - np.arange(len(pos))[:, None] * step
    if not (
        dz > 0
        and np.allclose(np.diff(pos @ normal), dz, rtol=0.1, atol=1e-4)
        and np.max(np.linalg.norm(residual, axis=1)) <= 0.25
    ):
        raise ValueError("Duplicate, irregular or missing positions. Check the series.")
    affine = np.eye(4)
    affine[:3, :] = np.column_stack(
        (orient[0] * spacing[1], orient[1] * spacing[0], step, pos[0])
    )
    affine = np.diag([-1, -1, 1, 1]) @ affine
    hu = np.empty((first.Columns, first.Rows, len(pairs)), np.float32)
    for i, (_, path) in enumerate(pairs):
        ds = pydicom.dcmread(path)
        slope, intercept = (
            (1, 0)
            if stored_hu
            else (float(ds.RescaleSlope), float(ds.RescaleIntercept))
        )
        hu[:, :, i] = ds.pixel_array.T.astype("f") * slope + intercept
    if not np.isfinite(hu).all():
        raise ValueError("Nonfinite HU")
    img = nib.as_closest_canonical(nib.Nifti1Image(hu, affine))
    axes = img.affine[:3, :3]
    if not np.allclose(axes / np.linalg.norm(axes, axis=0), np.eye(3), atol=1e-5):
        # A new physical grid is required for appreciable obliquity or gantry tilt.
        zooms = np.array([spacing[1], spacing[0], dz])[
            np.argsort(nib.orientations.io_orientation(affine)[:, 0])
        ]
        img = resample_to_output(img, voxel_sizes=zooms, order=1, cval=-1024)
        print("Resliced onto an orthogonal grid. Evaluation will use that grid.")
    img.header.set_xyzt_units("mm")
    return img


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "series", type=Path, help="Directory holding one series of .dcm files"
    )
    parser.add_argument("case", type=Path, help="New output case directory")
    parser.add_argument(
        "--stored-hu",
        action="store_true",
        help="Only when stored pixels are already HU",
    )
    parser.add_argument(
        "--assume-ct",
        action="store_true",
        help="Allow absent Modality only for known CT data",
    )
    args = parser.parse_args()
    if args.case.exists():
        parser.error("Case already exists. Use a new output directory.")
    img = convert(sorted(args.series.glob("*.dcm")), args.stored_hu, args.assume_ct)
    args.case.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.case.parent) as tmp:
        out = Path(tmp) / "ct.nii.gz"
        nib.save(img, out)
        args.case.mkdir()
        out.rename(args.case / out.name)
    print(
        "XYZ shape",
        img.shape,
        "spacing (mm)",
        tuple(map(float, img.header.get_zooms())),
    )
