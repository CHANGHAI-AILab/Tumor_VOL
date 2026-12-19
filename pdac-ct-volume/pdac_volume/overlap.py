"""Overlap and boundary agreement between two binary masks on the same grid.

Dice = 2|A∩B| / (|A| + |B|).
HD95 (mm) follows the MedPy convention: the maximum of the two directed
95th-percentile surface distances, computed in physical units from the
voxel spacing. Surfaces are foreground voxels with a background 6-neighbour.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def _surface(a: np.ndarray) -> np.ndarray:
    return a & ~binary_erosion(a, structure=generate_binary_structure(3, 1))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def hd95(a: np.ndarray, b: np.ndarray, spacing_zyx) -> float:
    a, b = a.astype(bool), b.astype(bool)
    if not a.any() or not b.any():
        return float("nan")
    sa, sb = _surface(a), _surface(b)
    dta = distance_transform_edt(~sa, sampling=spacing_zyx)
    dtb = distance_transform_edt(~sb, sampling=spacing_zyx)
    return float(max(np.percentile(dtb[sa], 95), np.percentile(dta[sb], 95)))


def compare_masks(path_a: str, path_b: str, label: int | None = None) -> dict:
    ia, ib = sitk.ReadImage(str(path_a)), sitk.ReadImage(str(path_b))
    if ia.GetSize() != ib.GetSize() or not np.allclose(ia.GetSpacing(), ib.GetSpacing(), atol=1e-3):
        raise ValueError("masks are not on the same voxel grid")
    a, b = sitk.GetArrayFromImage(ia), sitk.GetArrayFromImage(ib)
    a, b = (a > 0, b > 0) if label is None else (a == label, b == label)
    return {"dice": dice(a, b), "hd95_mm": hd95(a, b, ia.GetSpacing()[::-1])}
