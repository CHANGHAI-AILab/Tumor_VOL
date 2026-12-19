"""Physical tumor volume and maximum axial diameter from a binary NIfTI mask.

Volume: voxel count x |det(direction * diag(spacing))| (mm^3) / 1000 -> cm^3.
Maximum axial diameter: largest in-plane Feret diameter (mm) over all slices
perpendicular to the patient superior-inferior axis, using voxel corner points
so a single voxel has a non-zero extent. This is a mask-derived reference value;
it is not the radiologist-read axial diameter reported in the manuscript.
Maximum 3-D diameter: largest distance between any two tumor voxel corners
(any direction), for multiplanar sensitivity analyses.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_erosion
from scipy.spatial import ConvexHull, QhullError


@dataclass
class Measurement:
    voxels: int
    spacing_x_mm: float
    spacing_y_mm: float
    spacing_z_mm: float
    volume_cm3: float
    max_axial_diameter_mm: float
    axial_slice_index: int | None
    max_3d_diameter_mm: float
    axial_axis: str
    warnings: str

    def as_dict(self) -> dict:
        return asdict(self)


def _axial_axis(direction: np.ndarray) -> int:
    """Index (in SimpleITK x,y,z order) of the image axis closest to patient S-I."""
    return int(np.argmax(np.abs(direction[2, :])))


def _max_feret_mm(points_mm: np.ndarray) -> float:
    if len(points_mm) < 2:
        return 0.0
    try:
        pts = points_mm[ConvexHull(points_mm).vertices]
    except (QhullError, ValueError):
        pts = np.unique(points_mm, axis=0)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    return float(d.max())


def measure_mask(mask: sitk.Image, label: int | None = None) -> Measurement:
    """label=None treats every non-zero voxel as tumor."""
    arr = sitk.GetArrayViewFromImage(mask)  # z, y, x
    fg = arr > 0 if label is None else arr == label
    spacing = np.array(mask.GetSpacing(), dtype=float)
    direction = np.array(mask.GetDirection(), dtype=float).reshape(3, 3)
    warnings = []
    if not np.allclose(np.abs(direction), np.eye(3), atol=1e-3):
        warnings.append("oblique_direction")
    voxel_mm3 = abs(np.linalg.det(direction * spacing))
    n = int(fg.sum())
    volume_cm3 = n * voxel_mm3 / 1000.0

    ax = _axial_axis(direction)  # 0=x, 1=y, 2=z in ITK order
    if ax != 2:
        warnings.append(f"axial_is_itk_axis_{'xyz'[ax]}")
    arr_axis = 2 - ax  # numpy axis
    in_plane = [i for i in range(3) if i != ax]  # ITK axes spanning the slice

    best, best_idx = 0.0, None
    if n:
        corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float) - 0.5
        for k in np.nonzero(fg.any(axis=tuple(i for i in range(3) if i != arr_axis)))[0]:
            sl = np.take(fg, k, axis=arr_axis)  # 2-D, numpy order of remaining axes
            # interior pixels cannot be hull vertices; keep the boundary only
            rc = np.argwhere(sl & ~binary_erosion(sl)).astype(float)
            # numpy remaining axes are reversed ITK in-plane axes
            ij = rc[:, ::-1]
            pts = (ij[:, None, :] + corners[None]).reshape(-1, 2)
            # physical in-plane coordinates via the 2x2 sub-matrix of direction*spacing
            m = (direction * spacing)[:, in_plane]
            phys = pts @ m.T
            # project out S-I component so oblique stacks are measured in-plane
            phys[:, 2] = 0.0
            d = _max_feret_mm(phys)
            if d > best:
                best, best_idx = d, int(k)
    else:
        warnings.append("empty_mask")

    best3d = 0.0
    if n:
        surf = fg & ~binary_erosion(fg)
        kji = np.argwhere(surf).astype(float)[:, ::-1]  # ITK x, y, z index order
        cube = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) - 0.5
        pts = (kji[:, None, :] + cube[None]).reshape(-1, 3) @ (direction * spacing).T
        best3d = _max_feret_mm(pts)

    return Measurement(
        voxels=n,
        spacing_x_mm=float(spacing[0]),
        spacing_y_mm=float(spacing[1]),
        spacing_z_mm=float(spacing[2]),
        volume_cm3=volume_cm3,
        max_axial_diameter_mm=best,
        axial_slice_index=best_idx,
        max_3d_diameter_mm=best3d,
        axial_axis="xyz"[ax],
        warnings=";".join(warnings),
    )


def measure_file(path: str, label: int | None = None) -> Measurement:
    return measure_mask(sitk.ReadImage(str(path)), label=label)
