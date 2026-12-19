"""xtlogit / xtlogit, re (random-effects logit): independent ground truth.

The reference implementation integrates out the Gaussian panel effect with
high-order non-adaptive Gauss-Hermite quadrature (80 points), optimizes the
marginal likelihood with scipy BFGS, and gets SEs from a finite-difference
Hessian -- a different quadrature rule and optimizer from the runtime's
adaptive 12-point quadrature and analytic-gradient maximization.
"""

import re

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp

from conftest import exec_do


def _panel(n=90, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        Ti = int(rng.integers(3, 9))
        a = rng.normal(scale=1.0)
        z = float(rng.integers(0, 2))
        for t in range(Ti):
            x = rng.normal() + 0.1 * t
            eta = a - 0.7 + 0.8 * x + 0.5 * z
            y = float(rng.random() < 1.0 / (1.0 + np.exp(-eta)))
            rows.append({"id": i, "year": 2000 + t, "y": y, "x": x, "z": z})
    return pd.DataFrame(rows)


def _gt_re_logit(df, yvar, xvars, panel, add_const=True, M=60, nonadaptive=True):
    """Independent marginal MLE of the random-effects logit model."""
    sub = df.dropna(subset=[yvar] + xvars + [panel]).reset_index(drop=True)
    names = xvars + (["_cons"] if add_const else [])
    X = np.column_stack(
        [sub[v].to_numpy(dtype=float) for v in xvars]
        + ([np.ones(len(sub))] if add_const else [])
    )
    y = sub[yvar].to_numpy(dtype=float)
    grouped = [g for _, g in sub.groupby(panel, sort=False)]
    G = len(grouped)
    Tmax = max(len(g) for g in grouped)
    K = X.shape[1]
    Xp = np.zeros((G, Tmax, K))
    yp = np.zeros((G, Tmax))
    mask = np.zeros((G, Tmax))
    for gi, g in enumerate(grouped):
        idx = g.index.to_numpy()
        n = len(idx)
        Xp[gi, :n, :] = X[idx]
        yp[gi, :n] = y[idx]
        mask[gi, :n] = 1.0
    sign = 1.0 - 2.0 * yp  # (G,T)
    nodes, weights = np.polynomial.hermite.hermgauss(M)
    logw = np.log(weights) - 0.5 * np.log(np.pi)
    nodes2 = nodes * nodes

    def loglik(theta):
        beta = theta[:-1]
        sigma = np.exp(0.5 * theta[-1])
        eta = Xp @ beta  # (G,T)
        if nonadaptive:
            z = eta[:, :, None] + np.sqrt(2.0) * sigma * nodes[None, None, :]
            logF = -np.logaddexp(0.0, sign[:, :, None] * z) * mask[:, :, None]
            logprod = logF.sum(axis=1)  # (G,M)
            return float(np.sum(logsumexp(logw[None, :] + logprod, axis=1)))
        mu = np.zeros(G)
        sd = np.ones(G)
        for _ in range(200):
            tau = np.sqrt(2.0) * sd[:, None] * nodes[None, :] + mu[:, None]  # (G,M)
            z = eta[:, :, None] + tau[:, None, :]
            logF = -np.logaddexp(0.0, sign[:, :, None] * z) * mask[:, :, None]
            logprod = logF.sum(axis=1)
            logpost = logw[None, :] + nodes2[None, :] - tau * tau / (2.0 * sigma * sigma) + logprod
            ll = logsumexp(logpost, axis=1)
            p = np.exp(logpost - ll[:, None])
            mu_new = (p * tau).sum(axis=1)
            sd_new = np.sqrt(np.maximum((p * (tau - mu_new[:, None]) ** 2).sum(axis=1), 1e-300))
            ch = max(float(np.max(np.abs(mu_new - mu))), float(np.max(np.abs(sd_new - sd))))
            mu, sd = mu_new, sd_new
            if ch < 1e-12:
                break
        tau = np.sqrt(2.0) * sd[:, None] * nodes[None, :] + mu[:, None]
        z = eta[:, :, None] + tau[:, None, :]
        logF = -np.logaddexp(0.0, sign[:, :, None] * z) * mask[:, :, None]
        logprod = logF.sum(axis=1)
        logpost = logw[None, :] + nodes2[None, :] - tau * tau / (2.0 * sigma * sigma) + logprod
        return float(np.sum(logsumexp(logpost, axis=1) + np.log(np.sqrt(2.0) * sd)))

    def grad(theta, h=1e-5):
        g = np.zeros_like(theta)
        for i in range(len(theta)):
            e = np.zeros_like(theta)
            e[i] = h
            g[i] = (loglik(theta + e) - loglik(theta - e)) / (2.0 * h)
        return g

    theta = np.zeros(K + 1)
    D = len(theta)
    h = 1e-4

    def hessian(th, step):
        H = np.zeros((D, D))
        f0 = loglik(th)
        for i in range(D):
            ei = np.zeros(D)
            ei[i] = step
            H[i, i] = (loglik(th + ei) - 2 * f0 + loglik(th - ei)) / (step * step)
            for j in range(i + 1, D):
                ej = np.zeros(D)
                ej[j] = step
                H[i, j] = H[j, i] = (
                    loglik(th + ei + ej)
                    - loglik(th + ei - ej)
                    - loglik(th - ei + ej)
                    + loglik(th - ei - ej)
                ) / (4 * step * step)
        return H

    opt = minimize(lambda t: -loglik(t), theta, method="BFGS", options={"gtol": 1e-7, "maxiter": 500})
    theta = opt.x
    if np.max(np.abs(grad(theta))) > 1e-4:
        opt = minimize(
            lambda t: -loglik(t),
            theta,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000},
        )
        theta = opt.x
    f0 = loglik(theta)
    H = hessian(theta, h)
    V = np.linalg.inv(-H)
    se = np.sqrt(np.diag(V))
    s2 = float(np.exp(theta[-1]))
    rho = s2 / (s2 + np.pi ** 2 / 3.0)
    return {
        "params": dict(zip(names, theta[:-1])),
        "bse": dict(zip(names, se[:-1])),
        "lnsig2u": float(theta[-1]),
        "lnsig2u_se": float(se[-1]),
        "sigma_u": float(np.exp(0.5 * theta[-1])),
        "sigma_u_se": float(0.5 * np.exp(0.5 * theta[-1]) * se[-1]),
        "rho": float(rho),
        "rho_se": float(rho * (1.0 - rho) * se[-1]),
        "llf": float(f0),
    }


def _check_against(ns, out, gt, rel=2e-3, abs_tol=2e-4):
    last = ns["_last"]
    for nm, val in gt["params"].items():
        got = float(last["params"][nm])
        assert abs(got - val) <= abs_tol + rel * abs(val), (nm, got, val)
        got_se = float(last["bse"][nm])
        assert abs(got_se - gt["bse"][nm]) <= abs_tol + rel * abs(gt["bse"][nm]), (nm, got_se, gt["bse"][nm])
    for key, rkey in (("lnsig2u", "ln_sig2u"), ("sigma_u", "sigma_u"), ("rho", "rho")):
        got = float(last[rkey])
        assert abs(got - gt[key]) <= abs_tol + rel * abs(gt[key]), (key, got, gt[key])
    for key, rkey in (("lnsig2u_se", "ln_sig2u_se"), ("sigma_u_se", "sigma_u_se"), ("rho_se", "rho_se")):
        got = float(last[rkey])
        assert abs(got - gt[key]) <= abs_tol + rel * abs(gt[key]), (key, got, gt[key])


def test_xtlogit_re_vs_ground_truth(tmp_path):
    df = _panel()
    gt = _gt_re_logit(df, "y", ["x", "z"], "id")
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x z, re\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _check_against(ns, out, gt)


def test_xtlogit_bare_defaults_to_re(tmp_path):
    df = _panel(seed=6)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x z\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    last = ns["_last"]
    assert last["cmd_name"] == "xtlogit, re"
    assert "lnsig2u" in out and "sigma_u" in out and "rho" in out
    assert "LR test of rho=0" in out


def test_xtlogit_re_i_option_and_nocons(tmp_path):
    df = _panel(seed=7)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtlogit y x z, re i(id) nocons\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert "_cons" not in ns["_last"]["params"].index
    assert list(ns["_last"]["params"].index) == ["x", "z"]
    ns2, out2, res2 = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtlogit y x z, re i(id)\n',
        dataframes={"in.dta": df},
    )
    assert res2.unverified_count == 0
    assert "_cons" in ns2["_last"]["params"].index


def test_xtlogit_re_ghermite_vs_ground_truth(tmp_path):
    df = _panel(seed=8)
    M = 20
    gt = _gt_re_logit(df, "y", ["x", "z"], "id", M=M, nonadaptive=True)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x z, re intmethod(ghermite) intpoints(20)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert ns["_last"]["intmethod"] == "ghermite" and ns["_last"]["n_quad"] == 20
    _check_against(ns, out, gt, rel=1e-3, abs_tol=2e-4)


def test_xtlogit_re_or_display(tmp_path):
    df = _panel(seed=9)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x z, re or\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    ex = float(np.exp(float(ns["_last"]["params"]["x"])))
    m = re.search(r"^x (\S+)", out, flags=re.M)
    assert m and abs(ex - float(m.group(1))) <= 1e-5 * ex


def test_xtlogit_re_predict_xb(tmp_path):
    df = _panel(seed=10)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x z, re\npredict xbhat, xb\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert "xbhat" in ns["df"].columns
    assert ns["df"]["xbhat"].notna().all()


def test_xtlogit_re_unsupported_options(tmp_path):
    df = _panel(seed=11)
    cases = [
        "xtlogit y x z, pa\n",
        "xtlogit y x z, re vce(robust)\n",
        "xtlogit y x z, fe re\n",
        "xtlogit y x z, fe intpoints(8)\n",
        "xtlogit y z, re intmethod(bad)\n",
        "xtlogit y z, re intpoints(x)\n",
    ]
    for opts in cases:
        ns, out, res = exec_do(
            tmp_path,
            'use "in.dta", clear\nxtset id year\n' + opts,
            dataframes={"in.dta": df},
        )
        assert res.unverified_count == 1, opts
    dfw = df.copy()
    dfw["wt"] = 1.0
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nxtset id year\nxtlogit y x z [pw=wt], re\n',
        dataframes={"in.dta": dfw},
    )
    assert res.unverified_count == 1


def test_xtlogit_re_nonbinary_dependent_rejected(tmp_path):
    df = _panel(seed=12)
    df["y"] = df["y"] + 2
    with pytest.raises(ValueError, match="binary"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nxtset id year\nxtlogit y x z, re\n',
            dataframes={"in.dta": df},
        )
