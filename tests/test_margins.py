"""margins extensions: interaction cells, over(), multi-var at(), ## expansion.

Ground truth is computed independently here with statsmodels: counterfactual
predictions on manually-built dummy designs plus numeric delta-method SEs.
"""

import itertools
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

from conftest import exec_do


def _has_num(out, v, rel=1e-5):
    """True if some number printed in `out` matches v (tolerant of %.6g rounding)."""
    tol = rel * max(1.0, abs(float(v)))
    return any(
        abs(float(m) - float(v)) <= tol
        for m in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", out)
    )


def _df(n=300):
    rng = np.random.default_rng(7)
    a = rng.integers(0, 2, n)
    b = rng.integers(1, 4, n)
    x = rng.normal(size=n)
    eta = -1 + 0.7 * a + (b == 2) * 0.3 - (b == 3) * 0.8 + 0.5 * a * (b == 2) + 0.4 * x
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return pd.DataFrame({"y": y, "a": a, "b": b, "x": x})


def _design(df):
    a1 = (df["a"] == 1).astype(float)
    b2 = (df["b"] == 2).astype(float)
    b3 = (df["b"] == 3).astype(float)
    return pd.DataFrame(
        {
            "const": 1.0,
            "a1": a1,
            "b2": b2,
            "b3": b3,
            "a1b2": a1 * b2,
            "a1b3": a1 * b3,
            "x": df["x"].astype(float),
        }
    )


def _fit(df):
    return sm.Logit(df["y"], _design(df)).fit(disp=0)


def _pred_mean(params, df_sub, settings):
    d = df_sub.copy()
    for k, v in settings.items():
        d[k] = v
    X = _design(d)
    p = 1 / (1 + np.exp(-(X.to_numpy() @ np.asarray(params, dtype=float))))
    return float(p.mean())


def _margin_gt(fit, df_sub, settings):
    params = fit.params.astype(float)
    est = _pred_mean(params, df_sub, settings)
    grad = []
    for nm in params.index:
        p2 = params.copy()
        h = 1e-6 * (1.0 + abs(float(params[nm])))
        p2[nm] = float(params[nm]) + h
        grad.append((_pred_mean(p2, df_sub, settings) - est) / h)
    g = np.array(grad)
    se = float(np.sqrt(max(g @ fit.cov_params().to_numpy() @ g, 0.0)))
    return est, se


def _assert_margin(out, fit, df_sub, settings):
    est, se = _margin_gt(fit, df_sub, settings)
    crit = float(st.norm.ppf(0.975))
    for v in (est, se, est - crit * se, est + crit * se):
        assert _has_num(out, v), f"{settings}: {v} not in margins output"


MODEL = 'logit y i.a i.b i.a#i.b x\n'


def test_margins_interaction_cells(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins a#b\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = _fit(df)
    for av, bv in itertools.product([0, 1], [1, 2, 3]):
        _assert_margin(out, fit, df, {"a": av, "b": bv})


def test_margins_over_at(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins, over(a) at(a=(0 1))\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = _fit(df)
    for over_lev in (0, 1):
        sub = df[df["a"] == over_lev]
        for av in (0, 1):
            _assert_margin(out, fit, sub, {"a": av})


def test_margins_over_plain(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins, over(b)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = _fit(df)
    for bv in (1, 2, 3):
        _assert_margin(out, fit, df[df["b"] == bv], {})


def test_margins_multiple_tokens_and_expand(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins a b\nmargins a##b\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = _fit(df)
    for av in (0, 1):
        _assert_margin(out, fit, df, {"a": av})
    for bv in (1, 2, 3):
        _assert_margin(out, fit, df, {"b": bv})
    _assert_margin(out, fit, df, {"a": 1, "b": 3})


def test_margins_at_multi_and_var_at(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL
        + "margins, at(a=(0 1) b=(1 2))\nmargins i.a, at(b=1 x=0)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = _fit(df)
    for av, bv in itertools.product([0, 1], [1, 2]):
        _assert_margin(out, fit, df, {"a": av, "b": bv})
    for av in (0, 1):
        _assert_margin(out, fit, df, {"a": av, "b": 1, "x": 0.0})


def test_margins_dydx_over(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins, dydx(x) over(a)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert "Over: a=" in out
    fit = _fit(df)
    params = fit.params.astype(float)

    def _ame_gt(sub):
        def ame(prm):
            d1 = sub.copy()
            h = 1e-6 * (1.0 + d1["x"].astype(float).abs())
            d1["x"] = d1["x"].astype(float) + h
            d2 = sub.copy()
            d2["x"] = d2["x"].astype(float) - h
            eta1 = _design(d1).to_numpy() @ np.asarray(prm, dtype=float)
            eta2 = _design(d2).to_numpy() @ np.asarray(prm, dtype=float)
            p1 = 1 / (1 + np.exp(-eta1))
            p2 = 1 / (1 + np.exp(-eta2))
            return float((((p1 - p2) / (2 * h.values)).mean()))
        est = ame(params)
        grad = []
        for nm in params.index:
            pp = params.copy()
            hh = 1e-6 * (1.0 + abs(float(params[nm])))
            pp[nm] = float(params[nm]) + hh
            grad.append((ame(pp) - est) / hh)
        g = np.array(grad)
        se = float(np.sqrt(max(g @ fit.cov_params().to_numpy() @ g, 0.0)))
        return est, se

    for av in (0, 1):
        est, se = _ame_gt(df[df["a"] == av])
        crit = float(st.norm.ppf(0.975))
        for v in (est, se, est - crit * se, est + crit * se):
            assert _has_num(out, v)


def test_margins_dydx_at_unsupported(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins, dydx(x) at(b=1)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_logistic_or_and_poisson_irr_display(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nlogistic y i.a i.b i.a#i.b x\n'
        "poisson y i.a x, irr\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    lfit = _fit(df)
    # odds ratios for the two main-effect dummies are printed exponentiated
    for nm in ("a1", "b2", "b3"):
        assert _has_num(out, np.exp(lfit.params[nm]))
    pfit = sm.Poisson(df["y"], sm.add_constant(pd.DataFrame({"a1": (df["a"] == 1).astype(float), "x": df["x"]}))).fit(disp=0)
    assert _has_num(out, np.exp(pfit.params["a1"]))
    assert _has_num(out, np.exp(pfit.params["x"]))


def _lin_df():
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x": rng.normal(size=n),
            "z": rng.integers(0, 2, n).astype(float),
        }
    )
    df["y"] = 1 + 2 * df["x"] + 3 * df["z"] + rng.normal(size=n)
    return df


def _ols_gt(df):
    y = df["y"].to_numpy(float)
    X = np.column_stack([df["x"], df["z"], np.ones(len(df))])
    r = sm.OLS(y, X).fit()
    return r.params, np.asarray(r.cov_params())


def test_margins_at_numlist_range(tmp_path):
    df = _lin_df()
    beta, _ = _ols_gt(df)
    src = 'use "in.dta", clear\nreg y x z\nmargins, at(x=(0(1)5))\n'
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    for v in range(6):
        gt = beta[0] * v + beta[1] * df["z"].mean() + beta[2]
        assert _has_num(out, gt, rel=1e-4), (v, gt, out)


def test_margins_at_stat_forms(tmp_path):
    df = _lin_df()
    beta, _ = _ols_gt(df)
    src = 'use "in.dta", clear\nreg y x z\nmargins, at((mean) x (median) z)\n'
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    gt = beta[0] * df["x"].mean() + beta[1] * df["z"].median() + beta[2]
    assert _has_num(out, gt, rel=1e-4)


def test_margins_atmeans_and_bare(tmp_path):
    df = _lin_df()
    beta, V = _ols_gt(df)
    src = 'use "in.dta", clear\nreg y x z\nmargins, atmeans\n'
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    gt = beta[0] * df["x"].mean() + beta[1] * df["z"].mean() + beta[2]
    assert _has_num(out, gt, rel=1e-4)
    src = 'use "in.dta", clear\nreg y x z\nmargins\n'
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    # overall predictive mean after OLS = mean of y; SE from delta method
    g = np.array([df["x"].mean(), df["z"].mean(), 1.0])
    se = float(np.sqrt(g @ V @ g))
    assert _has_num(out, float(df["y"].mean()), rel=1e-4)
    assert _has_num(out, se, rel=1e-3)


def test_margins_subpop(tmp_path):
    df = _lin_df()
    beta, V = _ols_gt(df)
    for sub in ("subpop(if z==1)", "subpop(z)"):
        src = f'use "in.dta", clear\nreg y x z\nmargins, {sub}\n'
        ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
        assert res.unverified_count == 0, sub
        subdf = df[df["z"] == 1]
        g = np.array([subdf["x"].mean(), 1.0, 1.0])  # z fixed at 1 in subpop rows... z col mean = 1
        gt = float(beta[0] * subdf["x"].mean() + beta[1] * 1.0 + beta[2])
        se = float(np.sqrt(g @ V @ g))
        assert _has_num(out, gt, rel=1e-4), sub
        assert _has_num(out, se, rel=1e-3), sub


def test_margins_vce_unconditional_gate(tmp_path):
    df = _lin_df()
    src = 'use "in.dta", clear\nreg y x z\nmargins, vce(unconditional) subpop(z)\n'
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1


def _factor_diff_gt(fit, df_sub, var, lev, base):
    """Brute-force average discrete change from base for a factor variable."""
    params = fit.params.astype(float)

    def diff(prm):
        return _pred_mean(prm, df_sub, {var: lev}) - _pred_mean(prm, df_sub, {var: base})

    est = diff(params)
    grad = []
    for nm in params.index:
        p2 = params.copy()
        h = 1e-6 * (1.0 + abs(float(params[nm])))
        p2[nm] = float(params[nm]) + h
        grad.append((diff(p2) - est) / h)
    g = np.array(grad)
    se = float(np.sqrt(max(g @ fit.cov_params().to_numpy() @ g, 0.0)))
    return est, se


def test_margins_dydx_factor_interactions(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL
        + "margins, dydx(a)\nmargins, dydx(b)\nmargins, dydx(x a)\nmargins, dydx(*)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = _fit(df)
    crit = float(st.norm.ppf(0.975))
    for lev, base in ((1, 0),):
        est, se = _factor_diff_gt(fit, df, "a", lev, base)
        for v in (est, se, est - crit * se, est + crit * se):
            assert _has_num(out, v)
    for lev in (2, 3):
        est, se = _factor_diff_gt(fit, df, "b", lev, 1)
        for v in (est, se, est - crit * se, est + crit * se):
            assert _has_num(out, v)
    assert "1.a " in out and "2.b " in out and "3.b " in out
    assert "dydx(x)" in out


def test_margins_dydx_factor_over(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins, dydx(a) over(b)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert "Over: b=" in out
    fit = _fit(df)
    crit = float(st.norm.ppf(0.975))
    for bv in (1, 2, 3):
        est, se = _factor_diff_gt(fit, df[df["b"] == bv], "a", 1, 0)
        for v in (est, se, est - crit * se, est + crit * se):
            assert _has_num(out, v)


def test_margins_dydx_interaction_term_unsupported(tmp_path):
    df = _df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n' + MODEL + "margins, dydx(a#b)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_margins_njabrm_race_gender_union_interaction(tmp_path):
    rng = np.random.default_rng(11)
    n = 400
    race_gender = rng.integers(0, 3, n)
    union = rng.integers(0, 2, n)
    x = rng.normal(size=n)
    eta = (
        -0.5
        + 0.6 * (race_gender == 1)
        - 0.3 * (race_gender == 2)
        + 0.4 * union
        + 0.5 * (race_gender == 1) * union
        - 0.2 * (race_gender == 2) * union
        + 0.3 * x
    )
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    df = pd.DataFrame(
        {"y": y, "race_gender": race_gender, "union": union, "x": x}
    )
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n'
        "logit y i.race_gender##i.union x\n"
        "margins race_gender#i.union\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0

    def design(d):
        rg1 = (d["race_gender"] == 1).astype(float)
        rg2 = (d["race_gender"] == 2).astype(float)
        u1 = (d["union"] == 1).astype(float)
        return pd.DataFrame(
            {
                "const": 1.0,
                "rg1": rg1,
                "rg2": rg2,
                "u1": u1,
                "rg1u1": rg1 * u1,
                "rg2u1": rg2 * u1,
                "x": d["x"].astype(float),
            }
        )

    fit = sm.Logit(df["y"], design(df)).fit(disp=0)
    params = fit.params.astype(float)
    crit = float(st.norm.ppf(0.975))

    def pred_mean(prm, settings):
        d = df.copy()
        for k, v in settings.items():
            d[k] = v
        X = design(d)
        p = 1 / (1 + np.exp(-(X.to_numpy() @ np.asarray(prm, dtype=float))))
        return float(p.mean())

    for rg in (0, 1, 2):
        for u in (0, 1):
            settings = {"race_gender": rg, "union": u}
            est = pred_mean(params, settings)
            grad = []
            for nm in params.index:
                p2 = params.copy()
                h = 1e-6 * (1.0 + abs(float(params[nm])))
                p2[nm] = float(params[nm]) + h
                grad.append((pred_mean(p2, settings) - est) / h)
            g = np.array(grad)
            se = float(np.sqrt(max(g @ fit.cov_params().to_numpy() @ g, 0.0)))
            for v in (est, se, est - crit * se, est + crit * se):
                assert _has_num(out, v), (settings, v)


def test_margins_after_fe_unsupported(tmp_path):
    df = _lin_df()
    df["id"] = np.repeat(np.arange(30), 10)
    cases = [
        "areg y x z, absorb(id)\nmargins, dydx(x)\n",
        "reghdfe y x z, absorb(id)\nmargins\n",
        "xtset id\nxtreg y x z, fe\nmargins, dydx(x)\n",
    ]
    for src in cases:
        ns, out, res = exec_do(
            tmp_path,
            'use "in.dta", clear\n' + src,
            dataframes={"in.dta": df},
        )
        assert res.unverified_count == 1, src
