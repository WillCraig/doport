"""Survey estimation (svyset + svy: prefix), issue #12.

Single-stage designs with Taylor-linearized VCE. Ground truth computed
independently in numpy (point estimates via statsmodels where noted).
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from conftest import exec_do


def _design_df(seed=42, strata_ids=(1, 2), psus=(1, 2, 3, 4), per=6):
    rng = np.random.default_rng(seed)
    rows = []
    for s in strata_ids:
        for p in psus:
            for _ in range(per):
                x = rng.normal()
                rows.append(
                    {
                        "y": 1 + 2 * x + rng.normal(),
                        "x": x,
                        "w": rng.uniform(0.5, 2.5),
                        "str": float(s),
                        "psu": float(p),
                    }
                )
    return pd.DataFrame(rows)


def _lin_vce(scores, bread, df, strata="str", psu="psu", fpc=None):
    """Independent linearization: meat from PSU totals within strata."""
    k = scores.shape[1]
    meat = np.zeros((k, k))
    n_psu = 0
    strata_vals = df[strata].to_numpy() if strata else np.zeros(len(df))
    for h in pd.unique(strata_vals):
        idx = np.where(strata_vals == h)[0]
        totals = {}
        for i in idx:
            key = df[psu].iloc[i] if psu else i
            totals[key] = totals.get(key, np.zeros(k)) + scores[i]
        T = np.array(list(totals.values()))
        m = len(T)
        n_psu += m
        dev = T - T.mean(axis=0)
        contrib = (m / (m - 1)) * (dev.T @ dev)
        if fpc:
            M = float(df[fpc].iloc[idx].iloc[0])
            contrib = contrib * (1 - m / M)
        meat += contrib
    return bread @ meat @ bread


def test_svy_reg(tmp_path):
    df = _design_df()
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: reg y x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    X = np.column_stack([df["x"].to_numpy(float), np.ones(len(df))])
    w = df["w"].to_numpy(float)
    yv = df["y"].to_numpy(float)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = bread @ (X * w[:, None]).T @ yv
    e = yv - X @ beta
    V = _lin_vce(X * (w * e)[:, None], bread, df)
    r = ns["_estimates"]["__last__"]
    assert r["params"]["x"] == pytest.approx(beta[0], rel=1e-9)
    assert r["bse"]["x"] == pytest.approx(np.sqrt(V[0, 0]), rel=1e-9)
    assert r["bse"]["_cons"] == pytest.approx(np.sqrt(V[1, 1]), rel=1e-9)
    assert r["df_resid"] == 8 - 2  # 8 PSUs - 2 strata


def test_svy_logit_poisson_probit(tmp_path):
    rng = np.random.default_rng(7)
    rows = []
    for s in (1, 2, 3):
        for p in (1, 2, 3):
            for _ in range(15):
                x = rng.normal()
                rows.append({"x": x, "w": rng.uniform(0.5, 2.0), "str": float(s), "psu": float(p)})
    df = pd.DataFrame(rows)
    df["ybin"] = (rng.uniform(size=len(df)) < 1 / (1 + np.exp(-(0.3 + df["x"])))).astype(float)
    df["ycnt"] = rng.poisson(np.exp(0.5 + 0.4 * df["x"]))
    X = np.column_stack([np.ones(len(df)), df["x"].to_numpy(float)])
    w = df["w"].to_numpy(float)

    # logit GT
    gl = sm.GLM(df["ybin"], X, family=sm.families.Binomial(), freq_weights=w).fit(disp=0)
    mu = gl.predict(X)
    bread = np.linalg.inv(X.T @ (X * (w * mu * (1 - mu))[:, None]))
    V = _lin_vce(X * (w * (df["ybin"].to_numpy(float) - mu))[:, None], bread, df)
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: logit ybin x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_estimates"]["__last__"]
    assert r["bse"]["x"] == pytest.approx(np.sqrt(V[1, 1]), rel=1e-6)
    assert r["df_resid"] == 9 - 3

    # poisson GT
    gp = sm.GLM(df["ycnt"], X, family=sm.families.Poisson(), freq_weights=w).fit(disp=0)
    mu = gp.predict(X)
    bread = np.linalg.inv(X.T @ (X * (w * mu)[:, None]))
    V = _lin_vce(X * (w * (df["ycnt"].to_numpy(float) - mu))[:, None], bread, df)
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: poisson ycnt x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_estimates"]["__last__"]
    assert r["bse"]["x"] == pytest.approx(np.sqrt(V[1, 1]), rel=1e-6)

    # probit GT
    gb = sm.GLM(df["ybin"], X, family=sm.families.Binomial(link=sm.families.links.Probit()), freq_weights=w).fit(disp=0)
    mu = np.clip(gb.predict(X), 1e-12, 1 - 1e-12)
    eta = X @ gb.params
    phi = stats.norm.pdf(eta)
    info_w = w * phi**2 / (mu * (1 - mu))
    bread = np.linalg.inv(X.T @ (X * info_w[:, None]))
    V = _lin_vce(X * (w * (df["ybin"].to_numpy(float) - mu) * phi / (mu * (1 - mu)))[:, None], bread, df)
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: probit ybin x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_estimates"]["__last__"]
    # 1e-5: GLM convergence path differs slightly with column ordering
    assert r["bse"]["x"] == pytest.approx(np.sqrt(V[1, 1]), rel=1e-5)


def test_svy_fpc_and_singleton(tmp_path):
    df = _design_df()
    df["fpcv"] = df["str"].map({1.0: 20.0, 2.0: 40.0})
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str) fpc(fpcv)\nsvy: reg y x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    X = np.column_stack([df["x"].to_numpy(float), np.ones(len(df))])
    w = df["w"].to_numpy(float)
    yv = df["y"].to_numpy(float)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = bread @ (X * w[:, None]).T @ yv
    e = yv - X @ beta
    V = _lin_vce(X * (w * e)[:, None], bread, df, fpc="fpcv")
    r = ns["_estimates"]["__last__"]
    assert r["bse"]["x"] == pytest.approx(np.sqrt(V[0, 0]), rel=1e-9)

    # singleton stratum: default singleunit(missing) -> NaN SEs
    df1 = _design_df(strata_ids=(1,), psus=(1, 2))
    df1 = pd.concat(
        [df1, _design_df(seed=9, strata_ids=(2,), psus=(1,), per=6)], ignore_index=True
    )
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: reg y x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df1})
    assert res.unverified_count == 0
    assert np.isnan(ns["_estimates"]["__last__"]["bse"]["x"])

    # certainty: singleton stratum contributes zero
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str) singleunit(certainty)\nsvy: reg y x\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df1})
    assert res.unverified_count == 0
    assert np.isfinite(ns["_estimates"]["__last__"]["bse"]["x"])


def test_svy_gates(tmp_path):
    df = _design_df()
    # unsupported family under svy:
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: nbreg y x\n'
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # explicit weights with svy::
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: reg y x [pw=w]\n'
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # subpop option:
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy, subpop(x): reg y x\n'
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # multi-stage svyset (no svy: command after it, so execution completes):
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str) || x\n'
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # svy: with no design set fails loudly at runtime
    src = 'use "in.dta", clear\nsvy: reg y x\n'
    with pytest.raises(RuntimeError, match="svyset"):
        exec_do(tmp_path, src, dataframes={"in.dta": df})
