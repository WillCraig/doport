"""xtlogit, fe (Chamberlain conditional logit): independent ground truth.

The reference implementation enumerates every outcome subset per group,
optimizes the conditional log-likelihood with scipy BFGS, and gets SEs
from a finite-difference Hessian -- a different optimizer and subset
bookkeeping from the runtime's Newton iteration.
"""

import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from conftest import exec_do


def _panel(n=120, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        Ti = int(rng.integers(3, 8))
        a = rng.normal(scale=1.2)
        z = float(rng.integers(0, 2))
        for t in range(Ti):
            x = float(rng.integers(0, 2))
            w = rng.normal() + 0.1 * t
            eta = a - 1.0 + 0.8 * x + 0.5 * w
            p = 1 / (1 + np.exp(-eta))
            y = float(rng.random() < p)
            rows.append({"id": i, "year": 2000 + t, "y": y, "x": x, "w": w, "z": z})
    # all-equal groups: must be omitted by the conditional likelihood
    for i, yv in [(900, 1.0), (901, 1.0), (902, 0.0)]:
        for t in range(4):
            rows.append({"id": i, "year": 2000 + t, "y": yv, "x": float(t % 2), "w": 0.1 * t, "z": 1.0})
    return pd.DataFrame(rows)


def _gt_clogit(df, yvar, xvars, panel):
    sub = df.dropna(subset=[yvar] + xvars + [panel]).copy()
    groups = []
    nobs_used = 0
    for _, gdf in sub.groupby(panel):
        yv = gdf[yvar].to_numpy(dtype=float)
        T = len(yv)
        m = int(yv.sum())
        if m == 0 or m == T:
            continue
        nobs_used += T
        Xg = gdf[xvars].to_numpy(dtype=float)
        S = np.array([Xg[list(c)].sum(axis=0) for c in combinations(range(T), m)])
        groups.append((S, Xg.T @ yv))

    def nll(beta):
        val = 0.0
        for S, Xty in groups:
            eta = S @ beta
            mx = float(eta.max())
            val -= float(beta @ Xty) - (mx + np.log(np.exp(eta - mx).sum()))
        return val

    def grad(beta):
        g = np.zeros_like(beta)
        for S, Xty in groups:
            eta = S @ beta
            w = np.exp(eta - eta.max())
            w /= w.sum()
            g -= Xty - S.T @ w
        return g

    K = len(xvars)
    opt = minimize(nll, np.zeros(K), jac=grad, method="BFGS", options={"gtol": 1e-10})
    beta = opt.x
    H = np.zeros((K, K))
    for j in range(K):
        h = 1e-6 * (1.0 + abs(beta[j]))
        bp = beta.copy()
        bp[j] += h
        bm = beta.copy()
        bm[j] -= h
        H[:, j] = (grad(bp) - grad(bm)) / (2 * h)
    cov = np.linalg.inv(0.5 * (H + H.T))
    return beta, np.sqrt(np.diag(cov)), nobs_used


def test_xtlogit_fe_vs_ground_truth(tmp_path):
    df = _panel()
    beta, bse, nobs_used = _gt_clogit(df, "y", ["x", "w"], "id")
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w z, fe\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    params = ns["_last"]["params"]
    ses = ns["_last"]["bse"]
    assert list(params.index) == ["x", "w"]
    for j, nm in enumerate(["x", "w"]):
        assert abs(float(params[nm]) - beta[j]) <= 1e-6 * (1 + abs(beta[j]))
        assert abs(float(ses[nm]) - bse[j]) <= 1e-5 * (1 + abs(bse[j]))
    # time-invariant z absorbed; all-equal groups omitted
    assert ns["_last"]["dropped"] == ["z"]
    assert "z omitted because of collinearity" in out
    assert ns["_last"]["nobs"] == nobs_used


def test_xtlogit_fe_i_option(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtlogit y x w, fe i(id)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert "x" in ns["_last"]["params"]


def test_xtlogit_fe_or_display(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w, fe or\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    ex = float(np.exp(float(ns["_last"]["params"]["x"])))
    m = re.search(r"^x (\S+)", out, flags=re.M)
    assert m and abs(ex - float(m.group(1))) <= 1e-5 * ex


def test_xtlogit_fe_predict_xb(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w, fe\npredict xbhat, xb\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert "xbhat" in ns["df"].columns


def test_xtlogit_fe_predict_pr_unsupported(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w, fe\npredict phat, pr\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_xtlogit_re_unsupported(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w, re\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_xtlogit_bare_is_re_unsupported(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_xtlogit_fe_weighted_unsupported(tmp_path):
    df = _panel()
    df["wt"] = 1.0
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w [pw=wt], fe\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_xtlogit_fe_vce_robust_unsupported(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x w, fe vce(robust)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1
