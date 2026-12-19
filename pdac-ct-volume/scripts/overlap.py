"""Dice and HD95 between paired masks with identical file names in two folders.

Usage:
    python scripts/overlap.py --ref manual_reference/ --test reviewed_masks/ --out overlap.csv
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pdac_volume.overlap import compare_masks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", type=int, default=None)
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.ref, "*.nii.gz"))):
        q = os.path.join(a.test, os.path.basename(p))
        if not os.path.exists(q):
            print(f"missing in --test: {os.path.basename(p)}")
            continue
        r = compare_masks(p, q, a.label)
        r["case_id"] = os.path.basename(p)[: -len(".nii.gz")]
        rows.append(r)
    df = pd.DataFrame(rows)[["case_id", "dice", "hd95_mm"]]
    df.to_csv(a.out, index=False)
    print(f"{len(df)} pairs; median Dice {df.dice.median():.3f}; median HD95 {df.hd95_mm.median():.2f} mm")


if __name__ == "__main__":
    main()
