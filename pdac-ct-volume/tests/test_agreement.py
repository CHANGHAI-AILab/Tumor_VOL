import numpy as np

from pdac_volume import agreement as ag


def test_icc_perfect_and_noisy():
    rng = np.random.default_rng(0)
    x = rng.lognormal(3, 0.6, 300)
    assert np.isclose(ag.icc_a1(x, x)["icc"], 1.0)
    r = ag.icc_a1(x, x * rng.normal(1, 0.05, 300))
    assert 0.9 < r["icc"] < 1.0 and r["ci_low"] < r["icc"] < r["ci_high"]


def test_icc_penalises_systematic_bias():
    x = np.linspace(5, 80, 200)
    assert ag.icc_a1(x, x + 10)["icc"] < ag.icc_a1(x, x)["icc"]


def test_bland_altman():
    x = np.array([10.0, 20, 30, 40])
    r = ag.bland_altman(x, x + 2)
    assert np.isclose(r["bias"], 2) and np.isclose(r["sd"], 0)
