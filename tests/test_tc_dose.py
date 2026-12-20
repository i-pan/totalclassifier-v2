from skp.datasets.totalclassifier import acquisition_profile as profile


def test_paired_profiles():
    counts = [0, 0]
    for i in range(2000):
        seed = [42, 0, i, i]
        half = profile("half", "axial", seed)
        full = profile("combined", "axial", seed)
        assert half is None or half == full
        assert profile("half_reformats", "axial", seed) is None
        for plane in ("sagittal", "coronal"):
            assert profile("half_reformats", plane, seed) == half
        counts[0] += half is not None
        counts[1] += full is not None
    assert 535 < counts[0] < 665
    assert 1120 < counts[1] < 1280
