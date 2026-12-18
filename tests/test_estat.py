"""estat subset: estat ic (information criteria) and estat vif (regress) vs statsmodels."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import exec_do


def _fmt(v):
    return "%.6g" % float(v)


def _reg_df(n=300, seed=11):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = 0.7 * x1 + rng.normal(scale=0.5, size=n)
    x3 = -0.3 * x1 + 0.8 * x2 + rng.normal(scale=0.4, size=n)
    y = 1.0 + 2.0 * x1 - x2 + 0.5 * x3 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


def _vif_ground_truth(df, y, xs):
    sub = df[[y] + xs].dropna()
    out = {}
    for v in xs:
        X = sm.add_constant(sub[[w for w in xs if w != v]])
        fit = sm.OLS(sub[v], X).fit()
        out[v] = 1.0 / (1.0 - fit.rsquared)
    return out


def _ols_llf(y, fitted):
    y = np.asarray(y, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    n = len(y)
    rss = float(((y - fitted) ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    llf = -0.5 * n * (np.log(2 * np.pi) + np.log(rss / n) + 1.0)
    ll0 = -0.5 * n * (np.log(2 * np.pi) + np.log(tss / n) + 1.0)
    return llf, ll0


def test_estat_vif_ground_truth(tmp_path):
    df = _reg_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nquietly regress y x1 x2 x3\nestat vif\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    xs = ["x1", "x2", "x3"]
    vifs = _vif_ground_truth(df, "y", xs)
    expected_order = sorted(xs, key=lambda v: (-vifs[v], xs.index(v)))
    positions = []
    for v in expected_order:
        line = f"{v} {vifs[v]:.2f} {1.0 / vifs[v]:.6f}"
        assert line in out
        positions.append(out.index(line))
    assert positions == sorted(positions)
    assert f"Mean VIF {np.mean(list(vifs.values())):.2f}" in out
    # estat vif leaves the estimation results untouched
    fit = sm.OLS(df["y"], sm.add_constant(df[xs])).fit()
    for nm in xs:
        assert ns["_last"]["params"][nm] == pytest.approx(fit.params[nm], rel=1e-9)
    assert ns["_last"]["params"]["_cons"] == pytest.approx(fit.params["const"], rel=1e-9)


def test_estat_ic_ols_ground_truth_and_options(tmp_path):
    df = _reg_df()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n'
        "quietly regress y x1 x2 x3\n"
        "estat ic\n"
        "estat ic, aiccorrected\n"
        "estat ic, aicconsistent\n"
        "estat ic, all\n"
        "estat ic, n(500) df(10) all\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.OLS(df["y"], sm.add_constant(df[["x1", "x2", "x3"]])).fit()
    llf, ll0 = _ols_llf(df["y"], fit.fittedvalues)
    n = len(df)
    k = 4.0
    aic = -2 * llf + 2 * k
    bic = -2 * llf + k * np.log(n)
    aicc = aic + 2 * k * (k + 1) / (n - k - 1)
    caic = -2 * llf + k * (np.log(n) + 1)

    def _has_all(vals):
        return all(_fmt(v) in out for v in vals)

    assert _has_all([ll0, llf, aic, bic, aicc, caic])
    assert "AICc BIC" in out
    assert "CAIC BIC" in out
    # explicit n()/df() override all criteria
    N2, k2 = 500.0, 10.0
    aic2 = -2 * llf + 2 * k2
    bic2 = -2 * llf + k2 * np.log(N2)
    aicc2 = aic2 + 2 * k2 * (k2 + 1) / (N2 - k2 - 1)
    caic2 = -2 * llf + k2 * (np.log(N2) + 1)
    assert _has_all([aic2, bic2, aicc2, caic2])
    assert f". 500 {_fmt(ll0)} {_fmt(llf)} 10\n" in out
    # estat ic leaves the estimation results untouched
    for nm in ["x1", "x2", "x3"]:
        assert ns["_last"]["params"][nm] == pytest.approx(fit.params[nm], rel=1e-9)
    assert ns["_last"]["params"]["_cons"] == pytest.approx(fit.params["const"], rel=1e-9)


def test_estat_ic_logit_ground_truth(tmp_path):
    rng = np.random.default_rng(5)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.2 + 0.8 * x1 - 0.5 * x2)))
    y = rng.binomial(1, p)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    _, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nquietly logit y x1 x2\nestat ic\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.Logit(df["y"], sm.add_constant(df[["x1", "x2"]])).fit(disp=0)
    k = len(fit.params)
    aic = -2 * fit.llf + 2 * k
    bic = -2 * fit.llf + k * np.log(n)
    for v in (fit.llnull, fit.llf, aic, bic):
        assert _fmt(v) in out


def test_estat_ic_nbreg_df_excludes_derived_alpha(tmp_path):
    rng = np.random.default_rng(7)
    n = 300
    x1 = rng.normal(size=n)
    mu = np.exp(0.2 + 0.5 * x1)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    df = pd.DataFrame({"y": y, "x1": x1})
    _, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nquietly nbreg y x1\nestat ic\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    fit = sm.NegativeBinomial(df["y"], sm.add_constant(df[["x1"]])).fit(disp=0, maxiter=200)
    k = len(fit.params)  # slope + constant + log alpha (alpha is a derived row)
    aic = -2 * fit.llf + 2 * k
    bic = -2 * fit.llf + k * np.log(n)
    for v in (fit.llf, aic, bic):
        assert _fmt(v) in out


@pytest.mark.parametrize(
    "stmt",
    [
        "estat",
        "estat gof",
        "estat summarize",
        "estat vce",
        "estat classification",
    ],
)
def test_estat_unknown_subcommands_unverified(tmp_path, stmt):
    src = 'use "in.dta", clear\nregress y x1 x2\n' + stmt + "\n"
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": _reg_df()})
    assert res.unverified_count == 1
    assert "UNVERIFIED" in res.code


@pytest.mark.parametrize(
    "stmt",
    [
        "estat ic, foo",
        "estat ic, all aiccorrected",
        "estat ic, all aicconsistent",
        "estat ic, aiccorrected aicconsistent",
        "estat ic, n(abc)",
        "estat ic, n(0)",
        "estat ic, df(abc)",
        "estat ic, df(0)",
        "estat ic 4",
        "estat vif, uncentered",
        "estat vif foo",
    ],
)
def test_estat_unsupported_forms_unverified(tmp_path, stmt):
    src = 'use "in.dta", clear\nregress y x1 x2\n' + stmt + "\n"
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": _reg_df()})
    assert res.unverified_count == 1
    assert "UNVERIFIED" in res.code


def test_estat_vif_requires_intercept_and_unweighted(tmp_path):
    df = _reg_df().assign(w=[1.0, 2.0] * 150)
    df_bin = df.assign(y=(df["y"] > df["y"].median()).astype(float))
    with pytest.raises(ValueError, match="intercept"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nregress y x1 x2, nocons\nestat vif\n',
            dataframes={"in.dta": df},
        )
    with pytest.raises(ValueError, match="unweighted"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nregress y x1 x2 [aw=w]\nestat vif\n',
            dataframes={"in.dta": df},
        )
    with pytest.raises(ValueError, match="estat vif"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nlogit y x1 x2\nestat vif\n',
            dataframes={"in.dta": df_bin},
        )


def test_estat_ic_rejects_unsupported_models(tmp_path):
    df = _reg_df().assign(w=[1.0, 2.0] * 150)
    with pytest.raises(ValueError, match="weighted"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nregress y x1 x2 [aw=w]\nestat ic\n',
            dataframes={"in.dta": df},
        )
    with pytest.raises(ValueError, match="estat ic"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nregress y x1 x2\nnlcom _b[x1], post\nestat ic\n',
            dataframes={"in.dta": df},
        )


def test_suest_remains_unverified(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "regress y x1 x2\n"
        "estimates store m1\n"
        "suest m1, vce(robust)\n"
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": _reg_df()})
    assert res.unverified_count == 1
    assert "unsupported command 'suest'" in res.code
