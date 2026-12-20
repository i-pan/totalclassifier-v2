"""Offline, synthetic tests, including C++ projections and geometry."""

import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from skp.tc.prepare import project, cache
from skp.tc.prepare.release import supervision
from skp.tc.store import PLANES, orient, read_frames, object_path
from totalclassifier import canonical, crop, interval, iso, native, predict
from tc_evaluate import report, external


def test_prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path / "out")
    monkeypatch.setattr(cache, "SOURCE", tmp_path)
    monkeypatch.setattr(project, "SOURCE", tmp_path)
    source = tmp_path / "case"
    masks = source / "segmentations"
    masks.mkdir(parents=True)
    vol = np.arange(60, dtype=np.int16).reshape(3, 4, 5) - 20
    digest = hashlib.sha256(vol.tobytes(order="F")).hexdigest()
    row = dict(nx=3, ny=4, nz=5, image_id="case", voxel_sha256=digest)
    nib.save(nib.Nifti1Image(vol, np.eye(4)), source / "ct.nii.gz")
    cache.cache(row)
    path = object_path(cache.ROOT, digest)
    offsets = np.asarray(json.loads(path.with_suffix(".json").read_text())["offsets"])
    start = 0
    for p in PLANES:
        a = orient(vol, p)
        np.testing.assert_array_equal(
            read_frames(path, offsets, start, len(a), a.shape[1:]), a
        )
        start += len(a)
    mask = np.zeros_like(vol, dtype=np.uint8)
    mask[1, 2, 3] = 1
    mask[0, 3, 2] = 2
    nib.save(nib.Nifti1Image(mask, np.eye(4)), masks / "one.nii.gz")
    so = str(tmp_path / "test.so")
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            str(Path(project.__file__).with_suffix(".cpp")),
            "-l:libdeflate.so.0",
            "-o",
            so,
        ],
        check=True,
    )
    project.init(so)
    project.run((row, ["one"], tmp_path))
    proj = np.load(tmp_path / "case.npy")
    raw, y, valid, use = supervision(
        proj, vol.shape, {"train_skip_slices": [(2, 1, None)]}, "train"
    )
    assert np.flatnonzero(raw).tolist() == [0, 1, 5, 6, 9, 10]
    assert np.flatnonzero(y).tolist() == [1, 5, 10]
    assert np.flatnonzero(~valid).tolist() == [8] and not use[8]
    assert np.array_equal(supervision(proj, vol.shape, {}, "test")[1], raw)


def test_geometry_and_crops():
    volume = np.zeros((9, 11, 14), dtype="f")
    model = SimpleNamespace(labels=("a", "b"), thresholds={"box": 0.5})
    probs = {p: np.zeros((n, 2)) for p, n in zip(PLANES, volume.shape)}
    for p in PLANES:
        probs[p][2:5, 0] = 0.8
        probs[p][6:8, 1] = 0.9
    _, s = crop(
        model, volume, probs, ["a", "b"], margin_mm=(1, 2, 3), spacing=(1, 1, 2)
    )
    assert s == (slice(1, 9), slice(0, 10), slice(0, 10))
    _, s = crop(
        model, volume, probs, "a", axes=["axial"], margin_vox=((0, 0, 1), (0, 0, 2))
    )
    assert s == (slice(0, 9), slice(0, 11), slice(1, 7))
    probs["sagittal"][:] = 0
    assert crop(model, volume, probs, "a") is None
    with pytest.raises(ValueError):
        crop(model, volume, probs, "a", axes=["axial"], margin_mm=5)
    v = np.array([0.3, 0.7, 0, 0.3, 0, 0, 0.8])
    assert interval(v, 0.6, 0.2, 1, 2, "all") == (0, 4)
    assert interval(v, 0.6, 0.2, 0, 1, "strongest") == (0, 2)
    image = nib.Nifti1Image(volume, np.diag([-2, -3, 5, 1]))
    ras = canonical(image)
    np.testing.assert_allclose(ras.slicer[s].affine[:3, 3], [-16, -30, 5])
    x = torch.arange(5.0).reshape(1, 5, 1)
    torch.testing.assert_close(native(iso(x, (1.5, 4.5, 1.5)), 5, 4.5), x)


class Tiny(torch.nn.Module):
    size = 16

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):
        if x.ndim == 4:
            x = x[:, None].expand(-1, 3, -1, -1, -1)
        return (x[:, 0, 0].mean((1, 2)) - x[:, 2, 0].mean((1, 2)))[:, None]


def test_context_and_missing():
    model = Tiny().eval()
    x = np.arange(2 * 4 * 5).reshape(2, 4, 5) * 10
    a = predict(model, x, batch_size=1)
    b = predict(model, x, batch_size=4)
    for p, n in zip(PLANES, x.shape):
        np.testing.assert_allclose(a[p], b[p])
        assert a[p].shape == (n, 1)
    assert (a["sagittal"] < 0.5).all()
    assert predict(model, x[0])[0] == 0.5
    with pytest.raises(ValueError):
        predict(model, x[0], slot=1)
    z = predict(model, x, spacing=(0.75, 1.5, 5))
    assert [len(z[p]) for p in PLANES] == list(x.shape)


def test_external_metrics(tmp_path):
    (tmp_path / "codes.json").write_text('{"a":2}')
    mask = np.zeros((3, 5, 7), dtype=np.int16)
    mask[1, 2, 3] = 2
    base = tmp_path / "case"
    base.mkdir()
    for name in ("ct", "mask"):
        nib.save(nib.Nifti1Image(mask, np.eye(4)), base / (name + ".nii.gz"))
    _, _, y = next(external(tmp_path, ("a", "b")))
    assert (y[1][:, 1] == -1).all()
    result = report(
        [(y, [a * 2 - 1 for a in y])],
        SimpleNamespace(labels=("a", "b"), thresholds={"box": 0.5}),
    )
    assert result["map"] == result["boxes"]["0"]["iou"] == 1
    assert result["boxes"]["5"]["excess_over_gt"] == 104
