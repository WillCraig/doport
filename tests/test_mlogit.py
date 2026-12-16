"""mlogit: statsmodels MNLogit ground truth (base outcome as reference)."""

import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import exec_do


def _has_num(out, v, rel=1e-5):
    tol = rel * max(1.0, abs(float(v)))
    return any(
        abs(float(m) - float(v)) <= tol
        for m in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", out)
    )


def _sample(rng_seed=43, n=600):
    rng = np.random.default_rng(rng_seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    eta2 = -0.5 + 0.8 * x - 0.3 * z
    eta3 = 0.3 - 0.6 * x + 0.5 * z
    e = np.column_stack([np.ones(n), np.exp(eta2), np.exp(eta3)])
    p = e / e.sum(axis=1, keepdims=True)
    y = np.array([rng.choice([1, 2, 3], p=row) for row in p], dtype=float)
    return pd.DataFrame({"y": y, "x": x, "z": z})


def _gt(df, base):
    """MNLogit with the Stata base outcome remapped to reference (index 0)."""
    y = df["y"].to_numpy(float)
    cats = sorted(set(y.tolist()))
    others = [c for c in cats if c != base]
    order = [base] + others
    mp = {c: i for i, c in enumerate(order)}
    yr = np.array([mp[v] for v in y])
    X = np.column_stack([df["x"].to_numpy(float), df["z"].to_numpy(float), np.ones(len(df))])
    r = sm.MNLogit(yr, X).fit(disp=0)
    P = np.asarray(r.params).reshape(3, len(others))
    S = np.asarray(r.bse).reshape(3, len(others))
    return P, S, float(r.llf)


def _assert_gt(out, df, base, rrr=False):
    P, S, llf = _gt(df, base)
    if rrr:
        P = np.exp(P)
        S = P * S
    for v in np.ravel(P):
        assert _has_num(out, v)
    for v in np.ravel(S):
        assert _has_num(out, v)
    assert _has_num(out, llf)


def test_mlogit_default_base(tmp_path):
    df = _sample()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmlogit y x z\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _assert_gt(out, df, 1.0)


def test_mlogit_baseoutcome_and_rrr(tmp_path):
    df = _sample()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmlogit y x z, baseoutcome(2)\nmlogit, rrr\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _assert_gt(out, df, 2.0)
    _assert_gt(out, df, 2.0, rrr=True)


def test_mlogit_rrr_redisplay(tmp_path):
    df = _sample()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmlogit y x z\nmlogit, rrr\n',
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    _assert_gt(out, df, 1.0, rrr=True)


def test_mlogit_bad_baseoutcome_raises(tmp_path):
    df = _sample()
    with pytest.raises(RuntimeError):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nmlogit y x z, baseoutcome(99)\n',
            dataframes={"in.dta": df},
        )


def test_mlogit_unsupported(tmp_path):
    df = _sample()
    df["w"] = 1.0
    for src in (
        'use "in.dta", clear\nmlogit y x z [fw=w]\n',
        'use "in.dta", clear\nmlogit y x z\npredict p\n',
        'use "in.dta", clear\nmlogit y x z\nmargins\n',
        'use "in.dta", clear\nmlogit y x z\nlincom x\n',
    ):
        ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
        assert res.unverified_count == 1, src
