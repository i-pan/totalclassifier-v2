from importlib import import_module
import numpy as np
import pytest
from skp.datasets.totalclassifier import Dataset
from skp.tc.acquisition import (
    SCENARIOS,
    acquire,
    affine,
    render,
    sample_profile,
    slab_kernel,
)
from skp.tc.common import release
from skp.tc.reader import Transform


def test_slab():
    np.testing.assert_allclose(slab_kernel(5), [0.05, 0.30, 0.30, 0.30, 0.05])
    np.testing.assert_array_equal(slab_kernel(0.625), [1])
    data = release()
    i = "s2132"
    for k in [0, 10, 48]:
        d = data.read(i, "axial", k)
        hu, _ = acquire(data, i, "axial", k, d, SCENARIOS["head"], "resolution")
        weights = slab_kernel(5)
        indices = [j for j in range(k - 2, k + 3) if 0 <= j < 49]
        ref = np.average(
            [data.read(i, "axial", j)["hu"][0] for j in indices],
            axis=0,
            weights=weights[np.array(indices) - k + 2],
        )
        np.testing.assert_allclose(hu, ref, atol=0.001)
        assert hu.shape == d["hu"][0].shape


def test_geometry():
    data = release()
    for plane in ("sagittal", "coronal", "axial"):
        d = data.read("s0002", plane, 4)
        hu = d["hu"][0]
        np.testing.assert_allclose(
            Transform().apply(d, data)["image"][0], render(hu, "fit"), atol=1e-6
        )
        shape = hu.shape
        result, ratio = acquire(
            data, "s0002", plane, 4, d, SCENARIOS["head"], "geometry"
        )
        assert ratio == pytest.approx(1 if plane == "axial" else 0.09)
        assert result.shape == shape
        raw, _ = acquire(data, "s0002", plane, 4, d, SCENARIOS["head"], "combined")
        assert raw.shape == (
            round(shape[0] * 1.5 / (0.45 if plane == "axial" else 5)),
            round(shape[1] * 1.5 / 0.45),
        )
        corrected, _ = acquire(
            data, "s0002", plane, 4, d, SCENARIOS["head"], "resolution"
        )
        assert corrected.shape == shape
        for mode in ("fit", "stretch"):
            m, extent = affine(*shape, mode, ratio, 7)
            assert max(extent) == pytest.approx(256)
            np.testing.assert_allclose(
                m @ [(shape[1] - 1) / 2, (shape[0] - 1) / 2, 1], [127.5, 127.5]
            )


def test_profiles():
    rng = np.random.default_rng(3)
    profiles = [sample_profile(rng) for _ in range(5000)]
    assert 0.37 < profiles.count(None) / len(profiles) < 0.43
    assert all(
        0.35 <= p.xy <= 1.5
        and 0.5 <= p.interval <= 8
        and 0.5 <= p.thickness <= 8
        and p.interval / p.xy <= 16
        for p in profiles
        if p
    )


@pytest.mark.parametrize("name", ["a03", "a04", "a05", "a06"])
def test_dataset(name):
    cfg = import_module("skp.configs." + name).cfg
    for mode in ["train", "val"]:
        d = Dataset(cfg, mode)
        for a, b in d.ranges.values():
            idx = (a + b) // 2
            key = (1, 3, idx) if mode == "train" else idx
            row = d[key]
            assert (
                row["x"].shape == (1, 256, 256)
                and 0 <= row["x"].min() <= row["x"].max() <= 1
            )
            np.testing.assert_array_equal(row["x"], d[key]["x"])
            i, p, k = d.locate(idx)
            orig = d.release.annotations(i, p, k, 1)
            np.testing.assert_array_equal(row["y"], orig["targets"][0])
            np.testing.assert_array_equal(row["valid"], orig["valid"][0])


def test_pick_resize(tmp_path, monkeypatch):
    import json
    from skp.tc import spacing

    monkeypatch.setattr(spacing, "root", lambda name: tmp_path / name)
    for name, mode, value in [("a03", "stretch", 0.7), ("a04", "fit", 0.8)]:
        folder = tmp_path / name / "spacing"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(
            json.dumps(
                dict(
                    sha=spacing.SHA,
                    metrics=SCENARIOS,
                    resize=mode,
                    mean_no_metadata=value,
                )
            )
        )
    assert spacing.choose() == "fit"


def test_queue_dependencies(tmp_path):
    from pathlib import Path
    import subprocess

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    queue = Path("scripts/tc_acq_queue.sh").resolve()
    (scripts / "tc_spacing.sh").write_text(
        "if [[ $1 == choose ]]; then echo fit; else mkdir -p experiments/$1/acq-v100/spacing; echo ok > experiments/$1/acq-v100/spacing/summary.json; fi\n"
    )
    (scripts / "tc_acq_train.sh").write_text(
        'echo "$CUDA_VISIBLE_DEVICES $*" >> training-order\n'
    )
    for first in ("a03", "a04"):
        folder = tmp_path / "experiments" / first / "acq-v100"
        folder.mkdir(parents=True)
        (folder / "training-complete").touch()
        subprocess.run(["bash", str(queue), first], cwd=tmp_path, check=True)
    assert (tmp_path / "training-order").read_text().splitlines() == [
        "0 a05",
        "1 a06 --resize_mode fit",
    ]
