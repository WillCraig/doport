"""nlcom: delta-method SEs vs analytic-gradient ground truth (statsmodels OLS)."""

import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from conftest import exec_do


def _data(n=200, seed=11):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.random(n)
    y = 1.0 + 2.0 * x1 + 0.5 * x2 - 3.0 * x3 + rng.normal(scale=0.8, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


def _gt(df):
    names = ["x1", "x2", "x3", "_cons"]
    X = df[["x1", "x2", "x3"]].astype(float).copy()
    X["_cons"] = 1.0
    fit = sm.OLS(df["y"].astype(float), X).fit()
    b = {nm: float(fit.params.to_numpy()[i]) for i, nm in enumerate(names)}
    V = pd.DataFrame(np.asarray(fit.cov_params(), dtype=float), index=names, columns=names)
    return b, V


def _se(V, grad):
    names = list(V.index)
    g = np.array([grad.get(nm, 0.0) for nm in names])
    return float(np.sqrt(g @ V.to_numpy(dtype=float) @ g))


def test_nlcom_ratio_gt(tmp_path):
    df = _data()
    b, V = _gt(df)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom _b[x2]/_b[x1]\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    est = b["x2"] / b["x1"]
    se = _se(V, {"x1": -b["x2"] / b["x1"] ** 2, "x2": 1.0 / b["x1"]})
    A, rn, cn = ns["_r"]["b"]
    assert A[0, 0] == pytest.approx(est, rel=1e-9)
    Vest = ns["_r"]["V"][0]
    assert float(np.sqrt(Vest[0, 0])) == pytest.approx(se, rel=1e-6)
    assert "_nl_1: _b[x2]/_b[x1]" in out


def test_nlcom_functions_gt(tmp_path):
    df = _data()
    b, V = _gt(df)
    cases = [
        ("exp(_b[x1])", float(np.exp(b["x1"])), {"x1": float(np.exp(b["x1"]))}),
        ("_b[x1]^2 + _b[x2]", b["x1"] ** 2 + b["x2"], {"x1": 2 * b["x1"], "x2": 1.0}),
        ("_b[x1]*_b[x3]", b["x1"] * b["x3"], {"x1": b["x3"], "x3": b["x1"]}),
        ("normal(_b[x2])", float(stats.norm.cdf(b["x2"])), {"x2": float(stats.norm.pdf(b["x2"]))}),
        ("ln(abs(_b[x3]))", float(np.log(abs(b["x3"]))), {"x3": 1.0 / b["x3"]}),
        ("-3*_b[_cons] + _b[x1]/2", -3 * b["_cons"] + b["x1"] / 2, {"_cons": -3.0, "x1": 0.5}),
    ]
    for expr, est, grad in cases:
        ns, out, res = exec_do(
            tmp_path,
            f'use "in.dta", clear\nregress y x1 x2 x3\nnlcom {expr}\n',
            dataframes={"in.dta": df},
        )
        assert res.unverified_count == 0, expr
        A = ns["_r"]["b"][0]
        assert A[0, 0] == pytest.approx(est, rel=1e-9), expr
        Vest = ns["_r"]["V"][0]
        assert float(np.sqrt(Vest[0, 0])) == pytest.approx(_se(V, grad), rel=1e-6), expr


def test_nlcom_multi_named_post_gt(tmp_path):
    df = _data()
    b, V = _gt(df)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\n'
        "nlcom (r21:_b[x2]/_b[x1]) (r31:_b[x3]/_b[x1]), post\n"
        "test _b[r21] = 1\n"
        "nlcom\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    params = ns["_last"]["params"]
    assert list(params.index) == ["r21", "r31"]
    assert float(params["r21"]) == pytest.approx(b["x2"] / b["x1"], rel=1e-9)
    assert float(params["r31"]) == pytest.approx(b["x3"] / b["x1"], rel=1e-9)
    se21 = _se(V, {"x1": -b["x2"] / b["x1"] ** 2, "x2": 1.0 / b["x1"]})
    # delta-method covariance between the two ratios
    g21 = {"x1": -b["x2"] / b["x1"] ** 2, "x2": 1.0 / b["x1"]}
    g31 = {"x1": -b["x3"] / b["x1"] ** 2, "x3": 1.0 / b["x1"]}
    names = list(V.index)
    gv21 = np.array([g21.get(nm, 0.0) for nm in names])
    gv31 = np.array([g31.get(nm, 0.0) for nm in names])
    cov_exp = float(gv21 @ V.to_numpy(dtype=float) @ gv31)
    Vest = ns["_last"]["cov"]
    assert float(Vest.loc["r21", "r31"]) == pytest.approx(cov_exp, rel=1e-6)
    assert float(ns["_last"]["bse"]["r21"]) == pytest.approx(se21, rel=1e-6)
    # test _b[r21] = 1: chi2 = ((est-1)/se)^2
    chi2 = ((b["x2"] / b["x1"] - 1.0) / se21) ** 2
    m = re.search(r"chi2\(1\)\s+(\S+)", out)
    assert m and abs(float(m.group(1)) - chi2) <= 1e-5 * max(1.0, chi2)
    # bare redisplay prints the table once more without expression header lines
    assert out.count("r21: _b[x2]/_b[x1]") == 1


def test_nlcom_df_option_t(tmp_path):
    df = _data()
    b, V = _gt(df)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom _b[x2]/_b[x1], df(10) post\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    est = float(ns["_last"]["params"]["_nl_1"])
    se = float(ns["_last"]["bse"]["_nl_1"])
    pv = float(ns["_last"]["pvalues"]["_nl_1"])
    assert pv == pytest.approx(2 * stats.t.sf(abs(est / se), 10), rel=1e-9)
    assert "P>|t|" in out


def test_nlcom_eform_display(tmp_path):
    df = _data()
    b, V = _gt(df)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom _b[x1], eform\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    assert f"{float(np.exp(b['x1'])):.6g}" in out


def test_nlcom_bare_without_post_unsupported(tmp_path):
    df = _data()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_nlcom_eq_form_unsupported(tmp_path):
    df = _data()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom _b[y:x2]/_b[x1]\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_nlcom_unknown_function_unsupported(tmp_path):
    df = _data()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom foo(_b[x1])\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_nlcom_bare_names_unsupported(tmp_path):
    df = _data()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom x2/x1\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1


def test_nlcom_iterate_accepted(tmp_path):
    df = _data()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nregress y x1 x2 x3\nnlcom _b[x2]/_b[x1], iterate(5)\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
