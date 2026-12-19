"""Synthetic tests with analytically known answers; no patient data."""
import numpy as np
import SimpleITK as sitk

from pdac_volume import measure_mask


def _img(arr, spacing=(1.0, 1.0, 1.0)):
    im = sitk.GetImageFromArray(arr.astype(np.uint8))
    im.SetSpacing(spacing)
    return im


def test_box_volume_and_diameter():
    a = np.zeros((20, 40, 50), np.uint8)
    a[5:15, 10:30, 10:40] = 1  # z=10, y=20, x=30 voxels
    m = measure_mask(_img(a, (0.5, 0.8, 2.0)))
    assert m.voxels == 10 * 20 * 30
    assert np.isclose(m.volume_cm3, 6000 * 0.5 * 0.8 * 2.0 / 1000)
    # in-plane box 15 mm (x) by 16 mm (y): diagonal
    assert np.isclose(m.max_axial_diameter_mm, np.hypot(30 * 0.5, 20 * 0.8))
    assert np.isclose(m.max_3d_diameter_mm, np.sqrt((30 * 0.5) ** 2 + (20 * 0.8) ** 2 + (10 * 2.0) ** 2))


def test_tall_object_does_not_inflate_axial_diameter():
    a = np.zeros((100, 20, 20), np.uint8)
    a[:, 8:12, 8:12] = 1  # 100 mm long in z, 4x4 mm in-plane
    m = measure_mask(_img(a))
    assert np.isclose(m.max_axial_diameter_mm, np.hypot(4, 4))
    assert np.isclose(m.max_3d_diameter_mm, np.sqrt(100 ** 2 + 4 ** 2 + 4 ** 2))


def test_sphere():
    r, s = 15.0, 0.5
    n = int(2 * r / s) + 4
    g = (np.indices((n, n, n)) - n / 2 + 0.5) * s
    a = (g ** 2).sum(0) <= r ** 2
    m = measure_mask(_img(a, (s, s, s)))
    assert abs(m.volume_cm3 - 4 / 3 * np.pi * r ** 3 / 1000) / (4 / 3 * np.pi * r ** 3 / 1000) < 0.01
    assert abs(m.max_axial_diameter_mm - 2 * r) < 2 * s


def test_label_selection_and_empty():
    a = np.zeros((5, 5, 5), np.uint8)
    a[1:3, 1:3, 1:3] = 2
    assert measure_mask(_img(a), label=1).voxels == 0
    assert "empty_mask" in measure_mask(_img(a), label=1).warnings
    assert measure_mask(_img(a), label=2).voxels == 8
