"""glm (binomial/poisson) and cloglog: statsmodels GLM params + Hessian SEs."""

import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from statsmodels.genmod.families import Binomial, Poisson, links

from conftest import exec_do


def _has_num(out, v, rel=1e-5):
    tol = rel * max(1.0, abs(float(v)))
    return any(
        abs(float(m) - float(v)) <= tol
        for m in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", out)
    )


def _ll_total(beta, X, s, m, link, family):
    eta = X @ beta
    mu = link.inverse(eta)
    if family == "binomial":
        mu = np.clip(mu, 1e-12, 1 - 1e-12)
        return float(np.sum(s * np.log(mu) + (m - s) * np.log(1 - mu)))
    mu = np.clip(mu, 1e-12, None)
    return float(np.sum(s * np.log(mu) - mu))


def _se_hess(beta, X, s, m, link, family):
    beta = np.asarray(beta, dtype=float)
    k = len(beta)
    H = np.zeros((k, k))
    hs = 1e-5 * (1.0 + np.abs(beta))
    for i in range(k):
        for j in range(k):
            ei = np.zeros(k)
            ei[i] = hs[i]
            ej = np.zeros(k)
            ej[j] = hs[j]
            fpp = _ll_total(beta + ei + ej, X, s, m, link, family)
            fpm = _ll_total(beta + ei - ej, X, s, m, link, family)
            fmp = _ll_total(beta - ei + ej, X, s, m, link, family)
            fmm = _ll_total(beta - ei - ej, X, s, m, link, family)
            H[i, j] = (fpp - fpm - fmp + fmm) / (4 * hs[i] * hs[j])
    return np.sqrt(np.diag(np.linalg.inv(-H)))


def _gt(fit, X, s, m, link, family):
    """Params/SEs: params from the statsmodels fit, SEs from a finite-diff Hessian."""
    beta = np.asarray(fit.params, dtype=float)
    return beta, _se_hess(beta, X, s, m, link, family)


def _assert_gt(out, fit, X, s, m, link, family):
    beta, se = _gt(fit, X, s, m, link, family)
    for b, v in zip(beta, se):
        assert _has_num(out, b)
        assert _has_num(out, v)


def _design(df):
    return sm.add_constant(df[["x", "z"]].astype(float))


def test_cloglog_vs_gt(tmp_path):
    rng = np.random.default_rng(21)
    n = 400
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    eta = -0.5 + 0.8 * x - 0.4 * z
    p = 1 - np.exp(-np.exp(eta))
    y = rng.binomial(1, p).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "z": z})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\ncloglog y x z\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = _design(df)
    link = links.CLogLog()
    fit = sm.GLM(y, X, family=Binomial(link=link)).fit()
    _assert_gt(out, fit, X.to_numpy(float), y, np.ones(n), link, "binomial")
    assert _has_num(out, fit.llf)


def test_cloglog_recodes_nonzero(tmp_path):
    rng = np.random.default_rng(23)
    n = 400
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    eta = -0.5 + 0.8 * x - 0.4 * z
    p = 1 - np.exp(-np.exp(eta))
    ybin = rng.binomial(1, p)
    y = ybin + rng.binomial(1, 0.5, size=n) * ybin  # values in {0,1,2}; 2 = success
    df = pd.DataFrame({"y": y.astype(float), "x": x, "z": z})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\ncloglog y x z\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = _design(df)
    link = links.CLogLog()
    fit = sm.GLM((y != 0).astype(float), X, family=Binomial(link=link)).fit()
    _assert_gt(out, fit, X.to_numpy(float), (y != 0).astype(float), np.ones(n), link, "binomial")


def test_glm_binomial_denom_cloglog(tmp_path):
    rng = np.random.default_rng(29)
    n = 120
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    trials = rng.integers(5, 40, size=n).astype(float)
    eta = -1.0 + 0.6 * x + 0.3 * z
    p = 1 - np.exp(-np.exp(eta))
    r = rng.binomial(trials.astype(int), p).astype(float)
    df = pd.DataFrame({"r": r, "n": trials, "x": x, "z": z})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nglm r x z, family(binomial n) link(cloglog)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = _design(df)
    link = links.CLogLog()
    endog = np.column_stack([r, trials - r])
    fit = sm.GLM(endog, X, family=Binomial(link=link)).fit()
    _assert_gt(out, fit, X.to_numpy(float), r, trials, link, "binomial")
    assert _has_num(out, fit.llf)
    assert _has_num(out, fit.deviance)


def test_glm_poisson_power_and_identity(tmp_path):
    rng = np.random.default_rng(31)
    n = 300
    x = rng.uniform(0, 2, size=n)
    z = rng.normal(size=n)
    mu_pow = (1.2 + 0.3 * x + 0.1 * z) ** 2
    y = rng.poisson(mu_pow).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "z": z})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nglm y x z, family(poisson) link(power 0.5)\n'
        "glm y x z, family(poisson) link(identity)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = _design(df)
    Xv = X.to_numpy(float)
    link_id = links.Identity()
    fit_id = sm.GLM(y, X, family=Poisson(link=link_id)).fit()
    _assert_gt(out, fit_id, Xv, y, np.ones(n), link_id, "poisson")
    # Power link: GT from direct maximisation of the test-side
    # log-likelihood (Nelder-Mead, robust to the invalid eta region).
    link_pw = links.Power(power=0.5)
    b0 = np.array([np.sqrt(y.mean()), 0.0, 0.0])

    def _negll_pw(b):
        if not np.all(np.isfinite(link_pw.inverse(Xv @ b))):
            return 1e100
        return -_ll_total(b, Xv, y, np.ones(n), link_pw, "poisson")

    opt = minimize(_negll_pw, b0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000})
    beta_pw = opt.x
    se_pw = _se_hess(beta_pw, Xv, y, np.ones(n), link_pw, "poisson")
    for b, v in zip(beta_pw, se_pw):
        assert _has_num(out, b)
        assert _has_num(out, v)


def test_glm_poisson_exposure(tmp_path):
    rng = np.random.default_rng(37)
    n = 300
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    e = rng.uniform(0.5, 3.0, size=n)
    y = rng.poisson(np.exp(0.3 + 0.5 * x - 0.2 * z) * e).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "e": e})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nglm y x z, family(poisson) exposure(e)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = _design(df)
    link = links.Log()
    fit = sm.GLM(y, X, family=Poisson(link=link), offset=np.log(e)).fit()
    beta, se = _gt(fit, X.to_numpy(float), y, np.ones(n), link, "poisson")
    # GT above ignores the offset in eta; refit Hessian with offset-adjusted eta
    Xv = X.to_numpy(float)
    off = np.log(e)

    def ll_off(b):
        eta = Xv @ b + off
        mu = np.clip(np.exp(eta), 1e-12, None)
        return float(np.sum(y * np.log(mu) - mu))

    k = len(beta)
    H = np.zeros((k, k))
    hs = 1e-5 * (1.0 + np.abs(beta))
    for i in range(k):
        for j in range(k):
            ei = np.zeros(k)
            ei[i] = hs[i]
            ej = np.zeros(k)
            ej[j] = hs[j]
            H[i, j] = (ll_off(beta + ei + ej) - ll_off(beta + ei - ej)
                       - ll_off(beta - ei + ej) + ll_off(beta - ei - ej)) / (4 * hs[i] * hs[j])
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    for b, v in zip(beta, se):
        assert _has_num(out, b)
        assert _has_num(out, v)


def test_glm_gaussian_matches_ols_ground_truth(tmp_path):
    rng = np.random.default_rng(47)
    n = 120
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 1.5 + 0.7 * x - 0.4 * z + rng.normal(scale=1.8, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nglm y x z\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = np.column_stack([np.ones(n), x, z])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    rss = float(resid @ resid)
    k = X.shape[1]
    scale = rss / (n - k)
    cov = scale * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    llf = -0.5 * n * (np.log(2.0 * np.pi * rss / n) + 1.0)
    for v in list(beta) + list(se):
        assert _has_num(out, float(v))
    for v in (scale, llf, rss):
        assert _has_num(out, float(v))
    assert ns["_last"]["glm_family"] == "gaussian"
    assert ns["_last"]["glm_link"] == "identity"

    # family(normal) is a Stata synonym; link(identity) is explicit; noconstant.
    ns2, out2, res2 = exec_do(
        tmp_path,
        'use "in.dta", clear\nglm y x z, family(normal) link(identity) noconstant\n',
        dataframes={"in.dta": df},
    )
    assert res2.unverified_count == 0
    Xc = np.column_stack([x, z])
    beta_c = np.linalg.solve(Xc.T @ Xc, Xc.T @ y)
    resid_c = y - Xc @ beta_c
    rss_c = float(resid_c @ resid_c)
    scale_c = rss_c / (n - Xc.shape[1])
    se_c = np.sqrt(np.diag(scale_c * np.linalg.inv(Xc.T @ Xc)))
    for v in list(beta_c) + list(se_c) + [scale_c]:
        assert _has_num(out2, float(v))


def test_glm_unsupported_forms(tmp_path):
    rng = np.random.default_rng(41)
    df = pd.DataFrame({"y": rng.normal(size=50), "x": rng.normal(size=50), "w": 1.0})
    for src in (
        'use "in.dta", clear\nglm y x, family(gamma) link(log)\n',
        'use "in.dta", clear\nglm y x, family(igaussian)\n',
        'use "in.dta", clear\nglm y x, family(gaussian) link(log)\n',
        'use "in.dta", clear\nglm y x, family(gaussian) link(power 0.5)\n',
        'use "in.dta", clear\nglm y x [aw=w], family(gaussian)\n',
        'use "in.dta", clear\nglm y x, family(gaussian) offset(x)\n',
        'use "in.dta", clear\nglm y x, family(gaussian x)\n',
        'use "in.dta", clear\nglm y x, family(poisson) vce(robust)\n',
        'use "in.dta", clear\nglm y x, family(poisson) link(opower 0)\n',
    ):
        ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
        assert res.unverified_count == 1, src
