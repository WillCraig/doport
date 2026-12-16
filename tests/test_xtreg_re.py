"""xtreg, re (Swamy-Arora GLS): independent pandas/statsmodels ground truth."""

import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

from conftest import exec_do


def _has_num(out, v, rel=1e-5):
    tol = rel * max(1.0, abs(float(v)))
    return any(
        abs(float(m) - float(v)) <= tol
        for m in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", out)
    )


def _panel(n=250, seed=13):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        Ti = int(rng.integers(1, 9))
        u = rng.normal(scale=0.7)
        z = float(rng.integers(0, 2))
        for t in range(Ti):
            x = rng.normal() + 0.2 * t
            y = 1.0 + 2.0 * x + 0.5 * z + u + rng.normal(scale=0.9)
            rows.append({"id": i, "year": 2000 + t, "y": y, "x": x, "z": z})
    return pd.DataFrame(rows)


def _gt_re(df, yvar, xvars, panel, add_const=True):
    sub = df.dropna(subset=[yvar] + xvars + [panel]).copy()
    g = sub.groupby(panel)
    X = sub[xvars].astype(float)
    y = sub[yvar].astype(float)
    Xd = X - X.groupby(sub[panel]).transform("mean")
    yd = y - y.groupby(sub[panel]).transform("mean")
    keepw = [c for c in xvars if Xd[c].abs().sum() > 0]
    fitw = sm.OLS(yd, Xd[keepw]).fit()
    s2e = float(fitw.ssr / (len(sub) - g.ngroups - len(keepw)))
    ym = y.groupby(sub[panel]).mean()
    Xm = X.groupby(sub[panel]).mean()
    Xb = sm.add_constant(Xm, has_constant="add") if add_const else Xm
    fitb = sm.OLS(ym, Xb).fit()
    Ti = g.size().astype(float)
    Tbar = len(Ti) / float((1 / Ti).sum())
    K = Xb.shape[1]
    s2u = max(float(fitb.ssr) / (len(Ti) - K) - s2e / Tbar, 0.0)
    theta_g = 1 - np.sqrt(s2e / (s2e + Ti * s2u))
    theta = sub[panel].map(theta_g).to_numpy()
    Xs = X.to_numpy() - theta[:, None] * Xm.loc[sub[panel]].to_numpy()
    if add_const:
        Xs = np.column_stack([1 - theta, Xs])
    ys = y.to_numpy() - theta * sub[panel].map(ym).to_numpy()
    fit = sm.OLS(ys, Xs).fit()
    names = (["_cons"] if add_const else []) + list(xvars)
    params = dict(zip(names, fit.params))
    bse = dict(zip(names, np.sqrt(np.diag(fit.cov_params()))))
    return params, bse, float(np.sqrt(s2u)), float(np.sqrt(s2e))


def _check_re(out, df, add_const=True):
    params, bse, su, se = _gt_re(df, "y", ["x", "z"], "id", add_const=add_const)
    for nm in params:
        assert _has_num(out, params[nm]), nm
        assert _has_num(out, bse[nm]), nm
    assert _has_num(out, su)
    assert _has_num(out, se)
    assert "sigma_u" in out and "sigma_e" in out


def test_xtreg_re_vs_ground_truth(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtreg y x z, re\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _check_re(out, df)


def test_xtreg_default_is_re(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtreg y x z\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _check_re(out, df)


def test_xtreg_re_nocons(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtreg y x z, re nocons\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _check_re(out, df, add_const=False)


def test_xtreg_re_vce_robust_unsupported(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtreg y x z, re vce(robust)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_xtreg_fe_and_re_conflict_unsupported(tmp_path):
    df = _panel()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtreg y x z, fe re\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1
