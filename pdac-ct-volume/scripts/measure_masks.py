"""Measure volume and maximum axial diameter for every mask in a folder.

Usage:
    python scripts/measure_masks.py --masks MASK_DIR --out results.csv [--label 1]
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pdac_volume import measure_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, help="folder with *.nii.gz masks")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--label", type=int, default=None, help="tumor label; default: any non-zero voxel")
    a = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(os.path.join(a.masks, "*.nii.gz"))):
        m = measure_file(p, label=a.label).as_dict()
        m["case_id"] = os.path.basename(p)[: -len(".nii.gz")]
        rows.append(m)
    df = pd.DataFrame(rows)
    df["max_axial_diameter_cm"] = df["max_axial_diameter_mm"] / 10
    cols = ["case_id", "volume_cm3", "max_axial_diameter_cm", "voxels",
            "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "axial_slice_index", "warnings"]
    df[cols].to_csv(a.out, index=False)
    print(f"{len(df)} masks -> {a.out}")


if __name__ == "__main__":
    main()
