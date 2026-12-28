"""`jackknife:` prefix — leave-one-out standard errors and covariance.

Ground truth is computed independently with numpy least squares and the
pseudovalue variance formula from Stata [R] jackknife.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import exec_do


def _data(seed=4, n=24):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.5 + 0.8 * x1 - 0.4 * x2 + rng.normal(scale=0.7, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _oracle(df, y="y", xs=("x1", "x2")):
    X = np.column_stack([np.ones(len(df)), df[list(xs)].to_numpy(float)])
    yv = df[y].to_numpy(float)
    theta = _ols(yv, X)
    reps = []
    for i in range(len(df)):
        mask = np.arange(len(df)) != i
        reps.append(_ols(yv[mask], X[mask]))
    reps = np.array(reps)
    n = len(df)
    pseudo = n * theta[None, :] - (n - 1.0) * reps
    pbar = pseudo.mean(axis=0)
    V = ((pseudo - pbar).T @ (pseudo - pbar)) / (n * (n - 1.0))
    return theta, reps, V


def test_jackknife_regress_matches_independent_oracle(tmp_path):
    df = _data()
    theta, _reps, V = _oracle(df)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\njackknife: regress y x1 x2\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["jackknife"] == len(df)
    assert r["df_resid"] == len(df) - 1
    assert r["params"].loc["x1"] == pytest.approx(theta[1], rel=1e-12)
    assert r["params"].loc["x2"] == pytest.approx(theta[2], rel=1e-12)
    assert r["params"].loc["_cons"] == pytest.approx(theta[0], rel=1e-12)
    for i, nm in enumerate(("_cons", "x1", "x2")):
        assert r["bse"][nm] == pytest.approx(np.sqrt(V[i, i]), rel=1e-10)
    assert r["cov"].loc["x1", "x2"] == pytest.approx(V[1, 2], rel=1e-10)
    assert r["vce"] == "jackknife"
    assert "Jackknife results" in out
    assert "Replications = 24" in out
    assert "Jackknife std. err." in out
    # no per-replication regression tables leaked into output
    assert out.count("Linear regression") == 1


def test_jackknife_mse_formula(tmp_path):
    df = _data(seed=9)
    _theta, reps, _V = _oracle(df)
    n = len(df)
    V_mse = ((n - 1.0) / n) * ((reps - reps.mean(axis=0)).T @ (reps - reps.mean(axis=0)))
    ns, _out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\njackknife, mse: regress y x1 x2\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["jackknife_mse"] is True
    for i, nm in enumerate(("_cons", "x1", "x2")):
        assert r["bse"][nm] == pytest.approx(np.sqrt(V_mse[i, i]), rel=1e-10)


def test_jackknife_restores_dataframe_and_e_results(tmp_path):
    df = _data()
    src = (
        'use "in.dta", clear\n'
        "regress y x1\n"
        "jackknife: regress y x1 x2\n"
        'display "N=" _N\n'
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    assert len(ns["df"]) == len(df)
    assert ns["_e"]["N"] == len(df)
    assert ns["_estimates"]["__last__"] is ns["_last"]
    assert out.strip().endswith("N= 24")


def test_jackknife_gates_unsupported_forms(tmp_path):
    df = _data()
    df["w"] = 1.0
    df["grp"] = np.arange(len(df)) % 4
    for line in (
        "jackknife diff=(_b[x1]): regress y x1",
        "jackknife sd=r(sd), rclass: summarize y",
        "jackknife, cluster(grp): regress y x1",
        "jackknife: regress y x1 if x2 > 0",
        "jackknife: regress y x1 [pweight=w]",
        "jackknife: regress y x1, vce(robust)",
        "jackknife: logit y x1",
        "jackknife: summarize y",
        "jackknife: quietly regress y x1",
    ):
        src = f'use "in.dta", clear\n{line}\n'
        _ns, _out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
        assert res.unverified_count >= 1, line


def test_jackknife_missing_values_fail_loudly(tmp_path):
    df = _data()
    df.loc[3, "x2"] = np.nan
    with pytest.raises(RuntimeError, match="missing values"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\njackknife: regress y x1 x2\n',
            dataframes={"in.dta": df},
        )
