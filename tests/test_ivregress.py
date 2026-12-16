"""ivregress 2SLS/LIML: independent matrix ground truth in-test."""

import numpy as np
import pytest

from conftest import exec_do


def _iv_df(n=300):
    rng = np.random.default_rng(7)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x_ex = rng.normal(size=n)
    v = rng.normal(size=n)
    endog = 0.5 * x_ex + z1 + 0.3 * z2 + v
    y = 1.0 + 2.0 * endog + 0.5 * x_ex + rng.normal(size=n)
    import pandas as pd

    return pd.DataFrame({"y": y, "endog": endog, "x": x_ex, "z1": z1, "z2": z2, "g": rng.integers(1, 6, n)})


def _expected_2sls(df):
    y = df["y"].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df["endog"], df["x"]])  # cons, endog, x (specs order)
    Z = np.column_stack([np.ones(len(df)), df["x"], df["z1"], df["z2"]])
    Pz = Z @ np.linalg.pinv(Z)
    XtPzX = X.T @ Pz @ X
    beta = np.linalg.solve(XtPzX, X.T @ Pz @ y)
    e = y - X @ beta
    V = (e @ e / len(df)) * np.linalg.inv(XtPzX)
    return beta, np.sqrt(np.diag(V))


def test_ivregress_2sls(tmp_path):
    df = _iv_df()
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nivregress 2sls y x (endog = z1 z2)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    beta, se = _expected_2sls(df)
    p = ns["_last"]["params"]
    b = ns["_last"]["bse"]
    # specs order: endog, x, _cons
    assert p["endog"] == pytest.approx(beta[1], rel=1e-8)
    assert p["x"] == pytest.approx(beta[2], rel=1e-8)
    assert p["_cons"] == pytest.approx(beta[0], rel=1e-8)
    assert b["endog"] == pytest.approx(se[1], rel=1e-6)


def test_ivregress_robust_and_cluster(tmp_path):
    df = _iv_df()
    y = df["y"].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df["endog"], df["x"]])
    Z = np.column_stack([np.ones(len(df)), df["x"], df["z1"], df["z2"]])
    Pz = Z @ np.linalg.pinv(Z)
    PzX = Pz @ X
    XtPzX = X.T @ PzX
    beta = np.linalg.solve(XtPzX, PzX.T @ y)
    e = y - X @ beta
    Ainv = np.linalg.inv(XtPzX)
    meat_r = PzX.T @ (PzX * (e**2)[:, None])
    V_r = Ainv @ meat_r @ Ainv
    groups = df["g"].to_numpy()
    scores = PzX * e[:, None]
    import pandas as pd

    meat_c = pd.DataFrame(scores).groupby(groups).sum().to_numpy()
    meat_c = meat_c.T @ meat_c
    G = len(np.unique(groups))
    V_c = (G / (G - 1)) * (Ainv @ meat_c @ Ainv)

    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nivregress 2sls y x (endog = z1 z2), vce(robust)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["bse"]["endog"] == pytest.approx(np.sqrt(V_r[1, 1]), rel=1e-6)

    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nivregress 2sls y x (endog = z1 z2), vce(cluster g)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["bse"]["endog"] == pytest.approx(np.sqrt(V_c[1, 1]), rel=1e-6)


def test_ivregress_gmm_unverified(tmp_path):
    df = _iv_df()
    _, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nivregress gmm y x (endog = z1 z2)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count >= 1
