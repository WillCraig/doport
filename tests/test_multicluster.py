"""Two-way clustering (Cameron-Gelbach-Miller) for linear models."""

import numpy as np
import pandas as pd
import pytest

from conftest import exec_do


def _df2(n=600):
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "a": rng.integers(1, 13, n),
            "b": rng.integers(1, 8, n),
            "id": rng.integers(1, 40, n),
        }
    )
    df["y"] = 1.0 + 2.0 * df["x"] + rng.normal(size=n)
    return df


def _cgm_se(X, y, ka, kb):
    """Independent CGM two-way clustered SEs (Stata-style corrections)."""
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    scores = X * e[:, None]

    def vc(keys):
        if isinstance(keys, tuple):
            g = pd.DataFrame(scores).groupby([np.asarray(keys[0]), np.asarray(keys[1])]).sum().to_numpy()
        else:
            g = pd.DataFrame(scores).groupby(np.asarray(keys)).sum().to_numpy()
        G = len(g)
        corr = (G / (G - 1)) * ((n - 1) / (n - k))
        return corr * (bread @ (g.T @ g) @ bread)

    V = vc(ka) + vc(kb) - vc((ka, kb))
    return beta, np.sqrt(np.diag(V))


def test_reg_twoway_cluster(tmp_path):
    df = _df2()
    X = np.column_stack([np.ones(len(df)), df["x"]])
    beta, se = _cgm_se(X, df["y"].to_numpy(float), df["a"].to_numpy(), df["b"].to_numpy())
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreg y x, cluster(a b)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["params"]["x"] == pytest.approx(beta[1], rel=1e-8)
    assert ns["_last"]["bse"]["x"] == pytest.approx(se[1], rel=1e-8)
    assert ns["_last"]["bse"]["_cons"] == pytest.approx(se[0], rel=1e-8)


def test_reg_twoway_via_vce(tmp_path):
    df = _df2()
    X = np.column_stack([np.ones(len(df)), df["x"]])
    _, se = _cgm_se(X, df["y"].to_numpy(float), df["a"].to_numpy(), df["b"].to_numpy())
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreg y x, vce(cluster a b)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["bse"]["x"] == pytest.approx(se[1], rel=1e-8)


def test_areg_twoway_cluster(tmp_path):
    df = _df2()
    # LSDV design mirroring runtime: _cons, x, id dummies (drop first level)
    dums = pd.get_dummies(df["id"], prefix="id", drop_first=True, dtype=float)
    Xdf = pd.concat(
        [pd.DataFrame({"_cons": 1.0, "x": df["x"].to_numpy(float)}), dums.reset_index(drop=True)],
        axis=1,
    )
    _, se = _cgm_se(
        Xdf.to_numpy(float), df["y"].to_numpy(float), df["a"].to_numpy(), df["b"].to_numpy()
    )
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nareg y x, absorb(id) cluster(a b)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["bse"]["x"] == pytest.approx(se[1], rel=1e-6)


def test_twoway_cluster_nonlinear_unverified(tmp_path):
    df = _df2()
    df["bin"] = (df["y"] > 1).astype(float)
    _, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nlogit bin x, cluster(a b)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count >= 1


def test_cluster_three_vars_unverified(tmp_path):
    df = _df2()
    _, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreg y x, cluster(a b id)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count >= 1


def test_reg_twoway_cluster_matches_pyfixest(tmp_path):
    """Cross-check CGM two-way VCE against pyfixest (independent implementation).

    Provenance: pyfixest 0.70.1. pyfixest's default ssc uses G_df="min" (the
    smallest cluster count for every dimension), which differs from Stata's
    per-dimension G/(G-1) correction; ssc(G_df="conventional", k_fixef="none")
    makes it use each dimension's own cluster count, matching doport/Stata.
    """
    pf = pytest.importorskip("pyfixest")
    df = _df2()
    fit = pf.feols(
        "y ~ x",
        data=df,
        vcov={"CRV1": "a + b"},
        ssc=pf.ssc(G_df="conventional", k_fixef="none"),
    )
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreg y x, cluster(a b)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    se = fit.se()
    assert ns["_last"]["bse"]["x"] == pytest.approx(float(se["x"]), rel=1e-8)
    assert ns["_last"]["bse"]["_cons"] == pytest.approx(float(se["Intercept"]), rel=1e-8)


def test_reghdfe_twoway_cluster(tmp_path):
    df = _df2()
    # LSDV design mirroring runtime: _cons, x, id dummies (drop first level)
    dums = pd.get_dummies(df["id"], prefix="id", drop_first=True, dtype=float)
    Xdf = pd.concat(
        [pd.DataFrame({"_cons": 1.0, "x": df["x"].to_numpy(float)}), dums.reset_index(drop=True)],
        axis=1,
    )
    _, se = _cgm_se(
        Xdf.to_numpy(float), df["y"].to_numpy(float), df["a"].to_numpy(), df["b"].to_numpy()
    )
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreghdfe y x, absorb(id) cluster(a b)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["bse"]["x"] == pytest.approx(se[1], rel=1e-6)
