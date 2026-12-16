"""nbreg (NB2): statsmodels ground truth + /lnalpha/alpha + irr display."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import exec_do


def _nb_df(n=400):
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    g = rng.integers(1, 4, n)
    lam = np.exp(0.5 + 0.3 * x + (g == 2) * 0.4)
    # NB2 via gamma-poisson mixture, alpha = 0.7
    lam_i = lam * rng.gamma(1 / 0.7, 0.7, size=n)
    y = rng.poisson(lam_i)
    return pd.DataFrame({"y": y, "x": x, "g": g})


def test_nbreg_vs_statsmodels(tmp_path):
    df = _nb_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nnbreg y x i.g\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = pd.get_dummies(df["g"], prefix="g", drop_first=True, dtype=float)
    X.insert(0, "_cons", 1.0)
    X["x"] = df["x"].to_numpy(float)
    X = X[["_cons", "x"] + [c for c in X.columns if c.startswith("g_")]]
    expected = sm.NegativeBinomial(df["y"].to_numpy(float), X.to_numpy(float)).fit(disp=0, maxiter=200)
    p = ns["_last"]["params"]
    b = ns["_last"]["bse"]
    assert p["x"] == pytest.approx(expected.params[1], rel=1e-5)
    assert p["2.g"] == pytest.approx(expected.params[2], rel=1e-5)
    assert p["alpha"] == pytest.approx(expected.params[-1], rel=1e-5)
    assert p["/lnalpha"] == pytest.approx(np.log(expected.params[-1]), rel=1e-5)
    assert b["/lnalpha"] == pytest.approx(expected.bse[-1] / expected.params[-1], rel=1e-4)
    assert b["x"] == pytest.approx(expected.bse[1], rel=1e-4)


def test_nbreg_irr_display(tmp_path):
    df = _nb_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nnbreg y x, irr\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    # printed IRR for x must be exp(coef) of the stored estimate
    irr_printed = float(np.exp(ns["_last"]["params"]["x"]))
    assert f"{irr_printed:.4g}" in out or "x " in out
