"""lincom: linear combinations of coefficients vs statsmodels ground truth."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as st

from conftest import exec_do


def _fmt(v):
    return "%.6g" % float(v)


def _combo(fit, weights):
    names = list(fit.params.index)
    b = fit.params.to_numpy(dtype=float)
    V = fit.cov_params().to_numpy(dtype=float)
    c = np.array([weights.get(nm, 0.0) for nm in names], dtype=float)
    est = float(c @ b)
    se = float(np.sqrt(c @ V @ c))
    return est, se


def _reg_df(n=300):
    rng = np.random.default_rng(11)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 1.0 + 2.0 * x1 - x2 + 0.5 * x3 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


def _logit_df(n=400):
    rng = np.random.default_rng(5)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.2 + 0.8 * x1 - 0.5 * x2)))
    y = rng.binomial(1, p)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_lincom_difference_t(tmp_path):
    df = _reg_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nlincom x2 - x1\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.OLS(df["y"], sm.add_constant(df[["x1", "x2", "x3"]])).fit()
    est, se = _combo(fit, {"x2": 1.0, "x1": -1.0})
    crit = st.t.ppf(0.975, fit.df_resid)
    for v in (est, se, est - crit * se, est + crit * se):
        assert _fmt(v) in out
    assert "P>|t|" in out


def test_lincom_weighted_and_b_syntax(tmp_path):
    df = _reg_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\n'
        "lincom 3*x1 + 500*x3\nlincom _b[x2] - _b[x1]\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.OLS(df["y"], sm.add_constant(df[["x1", "x2", "x3"]])).fit()
    crit = st.t.ppf(0.975, fit.df_resid)
    for weights in ({"x1": 3.0, "x3": 500.0}, {"x2": 1.0, "x1": -1.0}):
        est, se = _combo(fit, weights)
        for v in (est, se, est - crit * se, est + crit * se):
            assert _fmt(v) in out


def test_lincom_level90(tmp_path):
    df = _reg_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nlincom x2 - x1, level(90)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.OLS(df["y"], sm.add_constant(df[["x1", "x2", "x3"]])).fit()
    est, se = _combo(fit, {"x2": 1.0, "x1": -1.0})
    crit90 = st.t.ppf(0.95, fit.df_resid)
    assert _fmt(est - crit90 * se) in out
    assert _fmt(est + crit90 * se) in out
    assert "[90% Conf. Interval]" in out


def test_lincom_or_after_logit(tmp_path):
    df = _logit_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nlogit y x1 x2\nlincom x1 + x2, or\nlincom x1 - x2\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.Logit(df["y"], sm.add_constant(df[["x1", "x2"]])).fit(disp=0)
    zcrit = st.norm.ppf(0.975)
    est, se = _combo(fit, {"x1": 1.0, "x2": 1.0})
    odds = float(np.exp(est))
    for v in (odds, odds * se, float(np.exp(est - zcrit * se)), float(np.exp(est + zcrit * se))):
        assert _fmt(v) in out
    assert "Odds ratio" in out
    # plain lincom after logit is z-based on the log scale
    est2, se2 = _combo(fit, {"x1": 1.0, "x2": -1.0})
    assert _fmt(est2 - zcrit * se2) in out
    assert "P>|z|" in out


def test_lincom_nonlinear_unverified(tmp_path):
    df = _reg_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nlincom x2/x1\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1
    assert "UNVERIFIED" in res.code


def test_lincom_unknown_coef_raises(tmp_path):
    df = _reg_df()
    with pytest.raises(ValueError, match="not identified"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nregress y x1 x2\nlincom x2 + x9\n',
            dataframes={"in.dta": df},
        )
