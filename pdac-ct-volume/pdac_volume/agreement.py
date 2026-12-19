"""Agreement statistics for paired volume measurements.

ICC(A,1): two-way random effects, absolute agreement, single rater
(McGraw & Wong 1996; Shrout-Fleiss ICC(2,1)), with the F-distribution CI.
Bland-Altman on the raw or log scale, and a case-resampling bootstrap.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def icc_a1(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    data = np.column_stack([x, y]).astype(float)
    n, k = data.shape
    gm = data.mean()
    ssr = k * ((data.mean(1) - gm) ** 2).sum()
    ssc = n * ((data.mean(0) - gm) ** 2).sum()
    sse = ((data - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)

    if mse == 0:  # identical ratings
        return {"icc": float(icc), "ci_low": float("nan"), "ci_high": float("nan"), "n": n}
    # McGraw & Wong (1996) CI for ICC(A,1)
    fj = msc / mse
    vn = (k - 1) * (n - 1) * (k * icc * fj + n * (1 + (k - 1) * icc) - k * icc) ** 2
    vd = (n - 1) * k ** 2 * icc ** 2 * fj ** 2 + (n * (1 + (k - 1) * icc) - k * icc) ** 2
    v = vn / vd
    fu = stats.f.ppf(1 - alpha / 2, n - 1, v)
    fl = stats.f.ppf(1 - alpha / 2, v, n - 1)
    lo = n * (msr - fu * mse) / (fu * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (fl * msr - mse) / (k * msc + (k * n - k - n) * mse + n * fl * msr)
    return {"icc": icc, "ci_low": lo, "ci_high": hi, "n": n}


def bland_altman(x: np.ndarray, y: np.ndarray, log: bool = False) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if log:
        x, y = np.log(x), np.log(y)
    d = y - x
    bias, sd = d.mean(), d.std(ddof=1)
    out = {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd, "n": len(d)}
    if log:  # report as ratio y/x
        out.update({k + "_ratio": float(np.exp(out[k])) for k in ("bias", "loa_low", "loa_high")})
    return out


def median_abs_rel_diff(x: np.ndarray, y: np.ndarray, denominator: str = "reference") -> float:
    """|y - x| / x (``reference``, as reported in the manuscript) or / mean(x, y) (``mean``)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    denom = x if denominator == "reference" else (x + y) / 2
    return float(np.median(np.abs(y - x) / denom))


def bootstrap_ci(fn, x, y, n_boot: int = 2000, seed: int = 2021, alpha: float = 0.05, strata=None) -> tuple:
    """Percentile CI for fn(x, y) resampling cases (within strata if given)."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    groups = [np.arange(len(x))] if strata is None else [np.flatnonzero(np.asarray(strata) == s) for s in np.unique(strata)]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        vals.append(fn(x[idx], y[idx]))
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


def group_agreement(x, y, cuts=(20.0, 36.0)) -> dict:
    gx, gy = np.digitize(x, cuts), np.digitize(y, cuts)
    from sklearn.metrics import cohen_kappa_score  # optional dependency
    return {"same_group": int((gx == gy).sum()), "n": len(gx),
            "weighted_kappa": float(cohen_kappa_score(gx, gy, weights="linear"))}
