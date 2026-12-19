"""Write a synthetic CT and tumor mask with known volume/diameter for smoke tests.

The ellipsoid has semi-axes 20 x 15 x 12 mm (x, y, z):
  volume = 4/3*pi*20*15*12 mm^3 = 15.08 cm^3, maximum axial diameter = 40 mm.
"""
import argparse
import os

import numpy as np
import SimpleITK as sitk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new folder outside the repository")
    a = ap.parse_args()
    os.makedirs(a.out)
    sp = (0.7, 0.7, 1.0)
    shape_zyx = (72, 144, 144)
    z, y, x = np.indices(shape_zyx).astype(float)
    cz, cy, cx = [(s - 1) / 2 for s in shape_zyx]
    ell = ((x - cx) * sp[0] / 20) ** 2 + ((y - cy) * sp[1] / 15) ** 2 + ((z - cz) * sp[2] / 12) ** 2 <= 1
    rng = np.random.default_rng(0)
    ct = rng.normal(40, 10, shape_zyx).astype(np.int16)
    ct[ell] = 90
    for arr, name in ((ct, "ct/synthetic_0000.nii.gz"), (ell.astype(np.uint8), "reference/synthetic.nii.gz")):
        im = sitk.GetImageFromArray(arr)
        im.SetSpacing(sp)
        path = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(path))
        sitk.WriteImage(im, path)
    print("expected volume_cm3 ~= 15.08, max_axial_diameter_cm ~= 4.0 (+ up to one voxel, corner convention)")


if __name__ == "__main__":
    main()
