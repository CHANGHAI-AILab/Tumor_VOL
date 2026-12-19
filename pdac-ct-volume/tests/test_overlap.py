import numpy as np

from pdac_volume.overlap import dice, hd95


def test_identical():
    a = np.zeros((20, 20, 20), bool)
    a[5:15, 5:15, 5:15] = True
    assert dice(a, a) == 1.0
    assert hd95(a, a, (1, 1, 1)) == 0.0


def test_shifted_box():
    a = np.zeros((30, 30, 30), bool)
    b = np.zeros_like(a)
    a[5:15, 5:15, 5:15] = True
    b[5:15, 5:15, 8:18] = True  # shift 3 voxels along x
    assert np.isclose(dice(a, b), 2 * 700 / 2000)
    assert np.isclose(hd95(a, b, (1.0, 1.0, 2.0)), 3 * 2.0)  # x spacing 2 mm


def test_empty():
    a = np.zeros((5, 5, 5), bool)
    assert np.isnan(hd95(a, a, (1, 1, 1)))
