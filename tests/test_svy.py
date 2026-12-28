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
    # unsupported svy option:
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy, dof(10): reg y x\n'
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # malformed subpop specs:
    for spec in ("subpop()", "subpop(x if)", "subpop(x == 1)"):
        src = f'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy, {spec}: reg y x\n'
        _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
        assert res.unverified_count >= 1, spec
    # multi-stage svyset (no svy: command after it, so execution completes):
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str) || x\n'
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # svy: with no design set fails loudly at runtime
    src = 'use "in.dta", clear\nsvy: reg y x\n'
    with pytest.raises(RuntimeError, match="svyset"):
        exec_do(tmp_path, src, dataframes={"in.dta": df})


def _subpop_df(seed=7):
    df = _design_df(seed=seed, strata_ids=(1, 2), psus=(1, 2, 3, 4), per=8)
    rng = np.random.default_rng(seed + 100)
    df["S"] = np.where(rng.random(len(df)) < 0.65, 1.0, 0.0)
    # guarantee members in both strata; leave PSU 4 of stratum 1 with no
    # subpopulation observations (still counts in the default design df)
    df.loc[(df["str"] == 1) & (df["psu"] == 1), "S"] = 1.0
    df.loc[(df["str"] == 2) & (df["psu"] == 1), "S"] = 1.0
    df.loc[(df["str"] == 1) & (df["psu"] == 4), "S"] = 0.0
    outside = df["S"] == 0
    # missing outcome/regressor outside the subpopulation: the whole design
    # row stays in the estimation sample (zero score), per [SVY] subpop()
    df.loc[outside & (df["str"] == 1) & (df["psu"] == 1), "y"] = np.nan
    df.loc[outside & (df["str"] == 2) & (df["psu"] == 2), "x"] = np.nan
    # missing model value inside the subpopulation: dropped from estimation
    in_pop = df["S"] == 1
    idx_in = df.index[in_pop & (df["str"] == 1) & (df["psu"] == 2)][0]
    df.loc[idx_in, "y"] = np.nan
    # uncertain subpopulation status (missing varname): dropped entirely
    idx_miss = df.index[(df["str"] == 2) & (df["psu"] == 2)][0]
    df.loc[idx_miss, "S"] = np.nan
    return df


def _subpop_oracle_reg(df, y="y", x="x", sub="S", weight="w", strata="str", psu="psu"):
    """Independent numpy oracle for svy, subpop(): fit on subpop rows, linearize
    over the full estimation sample with zero scores outside the subpopulation."""
    design_ok = df[weight].notna() & df[strata].notna() & df[psu].notna()
    status_ok = df[sub].notna()
    in_pop = status_ok & (df[sub] != 0)
    model_ok = df[y].notna() & df[x].notna()
    design_mask = design_ok & status_ok
    fit_mask = design_mask & in_pop & model_ok
    est_mask = design_mask & ((~in_pop) | model_ok)
    strata_with = set(df.loc[fit_mask, strata].dropna())
    fit_mask = fit_mask & df[strata].isin(strata_with)
    est_mask = est_mask & df[strata].isin(strata_with)
    est_df = df.loc[est_mask].reset_index(drop=True)
    fit_pos = fit_mask.loc[est_mask].to_numpy(dtype=bool)
    Xf = np.column_stack([df.loc[fit_mask, x].to_numpy(float), np.ones(int(fit_mask.sum()))])
    yf = df.loc[fit_mask, y].to_numpy(float)
    wf = df.loc[fit_mask, weight].to_numpy(float)
    bread = np.linalg.inv(Xf.T @ (Xf * wf[:, None]))
    beta = bread @ (Xf * wf[:, None]).T @ yf
    ef = yf - Xf @ beta
    scores = np.zeros((len(est_df), 2))
    scores[fit_pos] = Xf * (wf * ef)[:, None]
    V = _lin_vce(scores, bread, est_df, strata=strata, psu=psu)
    n_psu = sum(est_df.loc[est_df[strata] == h, psu].nunique() for h in est_df[strata].unique())
    subpop_npsu = sum(
        df.loc[fit_mask & (df[strata] == h), psu].nunique() for h in df.loc[est_mask, strata].unique()
    )
    return {
        "beta": beta,
        "se": np.sqrt(np.diag(V)),
        "n_est": int(est_mask.sum()),
        "n_sub": int(fit_mask.sum()),
        "df_r": float(n_psu - est_df[strata].nunique()),
        "subpop_npsu": int(subpop_npsu),
        "subpop_size": float(wf.sum()),
    }


def test_svy_subpop_var_full_design(tmp_path):
    df = _subpop_df()
    gt = _subpop_oracle_reg(df)
    src = (
        'use "in.dta", clear\n'
        "svyset psu [pweight=w], strata(str)\n"
        "svy, subpop(S): reg y x\n"
        "local nsub = e(N_sub)\n"
        "local npsu = e(N_subpsu)\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["params"]["x"] == pytest.approx(gt["beta"][0], rel=1e-8)
    assert r["params"]["_cons"] == pytest.approx(gt["beta"][1], rel=1e-8)
    assert r["bse"]["x"] == pytest.approx(gt["se"][0], rel=1e-8)
    assert r["bse"]["_cons"] == pytest.approx(gt["se"][1], rel=1e-8)
    assert r["nobs"] == gt["n_est"]
    assert r["subpop_nobs"] == gt["n_sub"]
    assert r["subpop_npsu"] == gt["subpop_npsu"]
    assert r["subpop_size"] == pytest.approx(gt["subpop_size"])
    assert r["df_resid"] == gt["df_r"]
    assert ns["_e"]["N_sub"] == gt["n_sub"]
    assert ns["_e"]["N_subpsu"] == gt["subpop_npsu"]

    # The full-design SE must differ from restricting the sample to subpop rows
    fit_mask = df["S"].notna() & (df["S"] != 0) & df["y"].notna() & df["x"].notna()
    sub = df.loc[fit_mask].reset_index(drop=True)
    X = np.column_stack([sub["x"].to_numpy(float), np.ones(len(sub))])
    w = sub["w"].to_numpy(float)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = bread @ (X * w[:, None]).T @ sub["y"].to_numpy(float)
    e = sub["y"].to_numpy(float) - X @ beta
    V_naive = _lin_vce(X * (w * e)[:, None], bread, sub)
    assert not np.isclose(gt["se"][0], np.sqrt(V_naive[0, 0]), rtol=1e-3)


def test_svy_subpop_if_omits_empty_stratum(tmp_path):
    df = _design_df(seed=5)
    df["grp"] = 0.0
    df.loc[(df["str"] == 1) & (df["psu"] <= 2), "grp"] = 4.0
    gt_df = df.copy()
    gt_df["S"] = (df["grp"] == 4).astype(float)
    gt = _subpop_oracle_reg(gt_df)
    assert gt["df_r"] == 4 - 1  # 4 PSUs in stratum 1, stratum 2 has no subpop
    src = (
        'use "in.dta", clear\n'
        "svyset psu [pweight=w], strata(str)\n"
        "svy, subpop(if grp == 4): reg y x\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["params"]["x"] == pytest.approx(gt["beta"][0], rel=1e-8)
    assert r["bse"]["x"] == pytest.approx(gt["se"][0], rel=1e-8)
    assert r["nobs"] == gt["n_est"]
    assert r["subpop_nobs"] == gt["n_sub"]
    assert r["df_resid"] == gt["df_r"]


def test_svy_subpop_if_varname_and_combined(tmp_path):
    df = _design_df(seed=11)
    n = len(df)
    df["S"] = ((np.arange(n) % 3) != 0).astype(float)
    df["flag"] = (df["x"] > 0).astype(float)
    gt = _subpop_oracle_reg(df)
    src = (
        'use "in.dta", clear\n'
        "svyset psu [pweight=w], strata(str)\n"
        "svy, subpop(S): reg y x\n"
        "estimates store a\n"
        "svy, subpop(if S == 1): reg y x\n"
        "estimates store b\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    for key in ("a", "b"):
        r = ns["_estimates"][key]
        assert r["params"]["x"] == pytest.approx(gt["beta"][0], rel=1e-8)
        assert r["bse"]["x"] == pytest.approx(gt["se"][0], rel=1e-8)
        assert r["nobs"] == gt["n_est"]
        assert r["subpop_nobs"] == gt["n_sub"]

    comb = df.copy()
    comb["S"] = comb["S"] * comb["flag"]
    gt_comb = _subpop_oracle_reg(comb)
    src = (
        'use "in.dta", clear\n'
        "svyset psu [pweight=w], strata(str)\n"
        "svy, subpop(S if flag == 1): reg y x\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["params"]["x"] == pytest.approx(gt_comb["beta"][0], rel=1e-8)
    assert r["bse"]["x"] == pytest.approx(gt_comb["se"][0], rel=1e-8)
    assert r["nobs"] == gt_comb["n_est"]
    assert r["subpop_nobs"] == gt_comb["n_sub"]


def test_mean_plain_vs_numpy_oracle(tmp_path):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(5, 2, 60), "b": rng.normal(-1, 1, 60)})
    df.loc[3, "a"] = np.nan  # row drops from the joint estimation sample
    df.loc[7, "b"] = np.nan
    sub = df.dropna()
    X = sub[["a", "b"]].to_numpy(float)
    V = np.cov(X, rowvar=False, ddof=1) / len(sub)
    src = 'use "in.dta", clear\nmean a b\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["nobs"] == len(sub)
    assert r["df_resid"] == len(sub) - 1
    assert r["params"]["a"] == pytest.approx(sub["a"].mean(), rel=1e-12)
    assert r["params"]["b"] == pytest.approx(sub["b"].mean(), rel=1e-12)
    assert r["bse"]["a"] == pytest.approx(np.sqrt(V[0, 0]), rel=1e-12)
    assert r["cov"].loc["a", "b"] == pytest.approx(V[0, 1], rel=1e-12)
    assert ns["_e"]["N"] == len(sub)


def test_svy_mean_vs_independent_linearization(tmp_path):
    df = _design_df()
    df["z"] = df["x"] * 2 + 1
    w = df["w"].to_numpy(float)
    Xv = df[["y", "z"]].to_numpy(float)
    W = w.sum()
    b = (Xv * w[:, None]).sum(axis=0) / W
    V = _lin_vce((Xv - b) * w[:, None], np.eye(2) / W, df)
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy: mean y z\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["params"]["y"] == pytest.approx(b[0], rel=1e-12)
    assert r["params"]["z"] == pytest.approx(b[1], rel=1e-12)
    assert r["bse"]["y"] == pytest.approx(np.sqrt(V[0, 0]), rel=1e-12)
    assert r["bse"]["z"] == pytest.approx(np.sqrt(V[1, 1]), rel=1e-12)
    assert r["cov"].loc["y", "z"] == pytest.approx(V[0, 1], rel=1e-12)
    assert r["df_resid"] == 8 - 2
    # lincom off the stored result uses the joint VCE
    src += "lincom y - z\n"
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    se_diff = np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    lincom_line = [ln for ln in out.splitlines() if ln.startswith("(1)")]
    assert lincom_line, out
    nums = [float(tok) for tok in lincom_line[-1].split()[1:]]
    assert nums[0] == pytest.approx(b[0] - b[1], rel=1e-4)
    assert nums[1] == pytest.approx(se_diff, rel=1e-4)


def test_svy_mean_subpop_full_design(tmp_path):
    df = _design_df(seed=11, per=8)
    df["S"] = ((np.arange(len(df)) % 3) != 0).astype(float)
    design_ok = df[["w", "str", "psu"]].notna().all(axis=1) & df["S"].notna()
    in_pop = df["S"] != 0
    model_ok = df["y"].notna()
    fit_mask = design_ok & in_pop & model_ok
    est_mask = design_ok & ((~in_pop) | model_ok)
    fit_pos = fit_mask.loc[est_mask].to_numpy(dtype=bool)
    est_df = df.loc[est_mask].reset_index(drop=True)
    wf = df.loc[fit_mask, "w"].to_numpy(float)
    yf = df.loc[fit_mask, "y"].to_numpy(float)
    W = wf.sum()
    b = float((wf * yf).sum() / W)
    scores = np.zeros((len(est_df), 1))
    scores[fit_pos, 0] = wf * (yf - b)
    V = _lin_vce(scores, np.array([[1.0 / W]]), est_df)
    src = 'use "in.dta", clear\nsvyset psu [pweight=w], strata(str)\nsvy, subpop(S): mean y\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["params"]["y"] == pytest.approx(b, rel=1e-12)
    assert r["bse"]["y"] == pytest.approx(np.sqrt(V[0, 0]), rel=1e-12)
    assert r["nobs"] == int(est_mask.sum())
    assert r["subpop_nobs"] == int(fit_mask.sum())
    assert r["df_resid"] == 8 - 2


def test_mean_gates(tmp_path):
    df = _design_df()
    # weights on plain mean stay UNVERIFIED in this slice
    _, _, res = exec_do(tmp_path, 'use "in.dta", clear\nmean y [aweight=w]\n', dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # unsupported option
    _, _, res = exec_do(tmp_path, 'use "in.dta", clear\nmean y, over(str)\n', dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # predict after mean is not a thing
    _, _, res = exec_do(tmp_path, 'use "in.dta", clear\nmean y\npredict phat\n', dataframes={"in.dta": df})
    assert res.unverified_count >= 1
    # svy: mean with no design fails loudly at runtime
    with pytest.raises(RuntimeError, match="svyset"):
        exec_do(tmp_path, 'use "in.dta", clear\nsvy: mean y\n', dataframes={"in.dta": df})


def test_svy_subpop_logit_full_design(tmp_path):
    df = _design_df(seed=13, strata_ids=(1, 2), psus=(1, 2, 3, 4), per=10)
    df["S"] = ((np.arange(len(df)) % 4) != 0).astype(float)
    df["ybin"] = (df["y"] > 1).astype(float)
    design_ok = df[["w", "str", "psu"]].notna().all(axis=1) & df["S"].notna()
    in_pop = df["S"] != 0
    model_ok = df["ybin"].notna() & df["x"].notna()
    fit_mask = design_ok & in_pop & model_ok
    est_mask = design_ok & ((~in_pop) | model_ok)
    fit_pos = fit_mask.loc[est_mask].to_numpy(dtype=bool)
    est_df = df.loc[est_mask].reset_index(drop=True)
    Xf = np.column_stack([np.ones(int(fit_mask.sum())), df.loc[fit_mask, "x"].to_numpy(float)])
    yf = df.loc[fit_mask, "ybin"].to_numpy(float)
    wf = df.loc[fit_mask, "w"].to_numpy(float)
    gl = sm.GLM(yf, Xf, family=sm.families.Binomial(), freq_weights=wf).fit(disp=0)
    mu = gl.predict(Xf)
    bread = np.linalg.inv(Xf.T @ (Xf * (wf * mu * (1 - mu))[:, None]))
    scores = np.zeros((len(est_df), 2))
    scores[fit_pos] = Xf * (wf * (yf - mu))[:, None]
    V = _lin_vce(scores, bread, est_df)
    src = (
        'use "in.dta", clear\n'
        "svyset psu [pweight=w], strata(str)\n"
        "svy, subpop(S): logit ybin x\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    r = ns["_last"]
    assert r["params"]["x"] == pytest.approx(float(gl.params[1]), rel=1e-6)
    assert r["bse"]["x"] == pytest.approx(np.sqrt(V[1, 1]), rel=1e-5)
    assert r["nobs"] == int(est_mask.sum())
    assert r["subpop_nobs"] == int(fit_mask.sum())
    assert r["df_resid"] == 8 - 2
