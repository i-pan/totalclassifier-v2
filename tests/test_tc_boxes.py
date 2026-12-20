import numpy as np
from scripts.tc_boxes import bounds, overlap, summarize, smooth


def test_bounds():
    mask = np.zeros((9, 8, 7, 2), bool)
    mask[0, 1, 2, 0] = True
    mask[8, 4:6, 5:7, 0] = True
    mask[3, 4, 5, 1] = True
    axes = [mask.any(tuple(k for k in range(3) if k != j)) for j in range(3)]
    box = bounds(axes)
    assert box.tolist() == [[[0, 9], [1, 6], [2, 7]], [[3, 4], [4, 5], [5, 6]]]
    assert np.all(overlap(box, box) == 1)
    assert not bounds(axes, True).any()
    axes[0][:, 0] = False
    assert not bounds(axes)[0].any()


def test_misses_false_boxes_and_intersection():
    box = np.array([[[0, 2], [0, 2], [0, 2]]])
    shifted = box + 1
    assert np.isclose(overlap(box, shifted)[0], 1 / 15)
    assert overlap(box, box + 2)[0] == 0
    absent = np.zeros_like(box)
    m = summarize(
        np.stack([box, box, absent, absent]), np.stack([box, absent, box, absent])
    )
    assert all(v[0] == 0.5 for v in m.values())


def test_smooth_and_pair():
    x = np.array([[1.0], [-1.0], [1.0], [1.0], [-1.0]])
    np.testing.assert_array_equal(smooth(x[:1]), x[:1])
    np.testing.assert_array_equal(smooth(x).ravel(), [0.5, 0, 0.5, 0.5, -0.5])
    assert bounds([x > 0] * 3, True).tolist() == [[[2, 4]] * 3]
