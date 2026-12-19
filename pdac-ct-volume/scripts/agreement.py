"""Volume agreement between two measurement columns of a CSV.

Run the two analyses separately, as described in the manuscript:
  1) automated/reviewed mask vs independent manual reference (original 100-case sample)
  2) reader 1 vs reader 2 reviewing the same initial masks (700 / 846 cases)

Column --a is the reference for the relative difference |b - a| / a.
Both the analytic (McGraw-Wong) and percentile-bootstrap ICC CIs are printed;
report which one is used.

Usage:
    python scripts/agreement.py --csv data.csv --a reader1_cm3 --b reader2_cm3 [--strata group] [--n-boot 2000]
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pdac_volume import agreement as ag  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--strata", default=None, help="column for stratified bootstrap and per-group ICC")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2021)
    a = p.parse_args()

    df = pd.read_csv(a.csv).dropna(subset=[a.a, a.b])
    x, y = df[a.a].to_numpy(), df[a.b].to_numpy()
    strata = df[a.strata].to_numpy() if a.strata else None
    icc_fn = lambda u, v: ag.icc_a1(u, v)["icc"]  # noqa: E731
    res = {
        "icc_a1": ag.icc_a1(x, y),
        "icc_a1_bootstrap_ci": ag.bootstrap_ci(icc_fn, x, y, a.n_boot, a.seed, strata=strata),
        "bland_altman": ag.bland_altman(x, y),
        "bland_altman_log": ag.bland_altman(x, y, log=True),
        "median_abs_rel_diff": ag.median_abs_rel_diff(x, y),
        "median_abs_rel_diff_bootstrap_ci": ag.bootstrap_ci(ag.median_abs_rel_diff, x, y, a.n_boot, a.seed, strata=strata),
        "volume_group_20_36": ag.group_agreement(x, y),
        "params": {"n_boot": a.n_boot, "seed": a.seed, "strata": a.strata},
    }
    if a.strata:
        res["icc_by_stratum"] = {str(s): ag.icc_a1(g[a.a].to_numpy(), g[a.b].to_numpy()) for s, g in df.groupby(a.strata)}
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
