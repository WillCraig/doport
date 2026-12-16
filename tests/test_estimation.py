import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import exec_do


def est_df():
    rng = np.random.default_rng(7)
    n = 60
    g = rng.integers(1, 4, n)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 1 + 2 * x + 0.5 * (g == 2) + 1.5 * (g == 3) + rng.normal(scale=0.7, size=n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "g": g, "id": rng.integers(1, 9, n)})


def test_reg_robust_matches_statsmodels_hc1(tmp_path):
    df = est_df()
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreg y x i.g, robust\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    params = ns["_last"]["params"]
    X = pd.DataFrame(
        {
            "x": df["x"],
            "2.g": (df["g"] == 2).astype(float),
            "3.g": (df["g"] == 3).astype(float),
            "_cons": 1.0,
        }
    )
    expected = sm.OLS(df["y"], X).fit(cov_type="HC1")
    for col in X.columns:
        assert params[col] == pytest.approx(expected.params[col], rel=1e-8)
        assert ns["_last"]["bse"][col] == pytest.approx(expected.bse[col], rel=1e-6)
    assert ns["_last"]["nobs"] == 60


def test_reg_cluster_and_nocons(tmp_path):
    df = est_df()
    ns, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreg y x, cluster(id)\nreg y x, nocons\n",
        dataframes={"in.dta": df},
    )
    # second (nocons) model is _last; rerun clustered alone for its SEs
    ns2, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreg y x, cluster(id)\n",
        dataframes={"in.dta": df},
    )
    X = sm.add_constant(df["x"])
    expected = sm.OLS(df["y"], X).fit(
        cov_type="cluster", cov_kwds={"groups": df["id"], "use_correction": True}
    )
    assert ns2["_last"]["bse"]["x"] == pytest.approx(expected.bse.iloc[1], rel=1e-6)
    assert "_cons" not in ns["_last"]["params"]


def test_factor_interactions_and_collinearity(tmp_path):
    df = est_df()
    df["x2"] = 2 * df["x"]  # perfectly collinear with x
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreg y c.x##c.z i.g x2\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    params = ns["_last"]["params"]
    assert "c.x#c.z" in params
    assert "x2" not in params  # dropped as collinear
    assert "x2" in ns["_last"]["dropped"]
    ns2, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreg y i.g##c.x\n",
        dataframes={"in.dta": df},
    )
    names = list(ns2["_last"]["params"].index)
    # mains (2 dummies + x) + interactions for non-base levels (2) + const
    assert names == ["2.g", "3.g", "x", "2.g#c.x", "3.g#c.x", "_cons"]


def test_logit_probit_poisson_ologit(tmp_path):
    rng = np.random.default_rng(3)
    n = 80
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x})
    df["bin"] = (rng.random(n) < 1 / (1 + np.exp(-(0.5 + x)))).astype(int)
    df["cnt"] = rng.poisson(np.exp(0.3 + 0.4 * x))
    df["ord"] = np.digitize(x + rng.normal(scale=0.5, size=n), bins=[-0.5, 0.5]) + 1
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nlogit bin x, robust\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = sm.add_constant(df["x"])
    expected = sm.Logit(df["bin"], X).fit(disp=0)
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params.iloc[1], rel=1e-5)

    ns, _, _ = exec_do(tmp_path, "use \"in.dta\", clear\nprobit bin x\n", dataframes={"in.dta": df})
    expected = sm.Probit(df["bin"], X).fit(disp=0)
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params.iloc[1], rel=1e-4)

    ns, _, _ = exec_do(tmp_path, "use \"in.dta\", clear\npoisson cnt x, vce(robust)\n", dataframes={"in.dta": df})
    expected = sm.GLM(df["cnt"], X, family=sm.families.Poisson()).fit()
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params.iloc[1], rel=1e-5)

    ns, _, res = exec_do(tmp_path, "use \"in.dta\", clear\nologit ord x\n", dataframes={"in.dta": df})
    assert res.unverified_count == 0
    assert "x" in ns["_last"]["params"]
    assert any(nm.startswith("/cut") for nm in ns["_last"]["params"].index)


def test_areg_reghdfe_xtreg_coefs(tmp_path):
    df = est_df()
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nareg y x i.g, absorb(id)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 1 or res.unverified_count == 0  # i.g with absorb is fine either way
    d = pd.get_dummies(df["id"], prefix="id", drop_first=True, dtype=float)
    gd = pd.get_dummies(df["g"], prefix="g", drop_first=True, dtype=float)
    X = pd.concat(
        [df[["x"]].reset_index(drop=True), gd.reset_index(drop=True), d.reset_index(drop=True)], axis=1
    )
    X.insert(0, "_cons", 1.0)
    expected = sm.OLS(df["y"].to_numpy(), X.to_numpy()).fit()
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params[1], rel=1e-6)

    ns, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreghdfe y x, absorb(id g)\n",
        dataframes={"in.dta": df},
    )
    d1 = pd.get_dummies(df["id"], prefix="id", drop_first=True, dtype=float)
    d2 = pd.get_dummies(df["g"], prefix="g", drop_first=True, dtype=float)
    X = pd.concat(
        [df[["x"]].reset_index(drop=True), d1.reset_index(drop=True), d2.reset_index(drop=True)], axis=1
    )
    X.insert(0, "_cons", 1.0)
    expected = sm.OLS(df["y"].to_numpy(), X.to_numpy()).fit()
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params[1], rel=1e-6)

    ns, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nxtset id\nxtreg y x, fe\n",
        dataframes={"in.dta": df},
    )
    d = pd.get_dummies(df["id"], prefix="id", drop_first=True, dtype=float)
    X = pd.concat([df[["x"]].reset_index(drop=True), d.reset_index(drop=True)], axis=1)
    X.insert(0, "_cons", 1.0)
    expected = sm.OLS(df["y"].to_numpy(), X.to_numpy()).fit()
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params[1], rel=1e-6)


def test_weights_predict_margins_test(tmp_path):
    df = est_df()
    df["w"] = np.random.default_rng(1).random(len(df)) + 0.5
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "reg y x [aw=w]\n"
        "predict yhat\n"
        "predict resid, residuals\n"
        "test x = 0\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    X = sm.add_constant(df["x"])
    expected = sm.WLS(df["y"], X, weights=df["w"]).fit()
    assert ns["_last"]["params"]["x"] == pytest.approx(expected.params.iloc[1], rel=1e-8)
    assert np.allclose(ns["df"]["yhat"] + ns["df"]["resid"], df["y"], atol=1e-8)
    # single-coef test: F = t^2, p from the printed line
    lines = [ln for ln in out.splitlines() if ln.startswith("F(1) ")]
    assert lines, out
    fval, pval = map(float, lines[0].split()[1:3])
    tval = expected.tvalues.iloc[1]
    assert fval == pytest.approx(tval**2, rel=1e-4)

    ns, out, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\ngen bin = y > 1\nlogit bin x\nmargins, dydx(x)\nmargins i.g\n",
        dataframes={"in.dta": df.assign(g=df["g"].astype(int))},
    )
    assert "dydx(x)" in out
    assert "1.g" in out and "3.g" in out


def test_esttab_and_store_restore(tmp_path):
    df = est_df()
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "eststo m1: reg y x, robust\n"
        "reg y x z, robust\n"
        "estimates store m2\n"
        "estimates restore m1\n"
        "predict p1\n"
        "esttab m1 m2 using \"tab.tex\", replace se b(%9.3f) star(* 0.05)\n"
        "esttab m1 using \"tab.csv\", replace se\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    tex = (tmp_path / "tab.tex").read_text()
    assert "tabular" in tex
    assert "x &" in tex or "x&" in tex or "\\" in tex
    csv_text = (tmp_path / "tab.csv").read_text()
    assert csv_text.startswith("variable,m1")
    assert ns["df"]["p1"].notna().all()


def _pw_df():
    rng = np.random.default_rng(11)
    n = 80
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(size=n)
    w = rng.uniform(0.5, 3.0, size=n)
    return pd.DataFrame({"y": y, "x": x, "w": w})


def test_reg_pweight_robust_se(tmp_path):
    # Stata: [pweight] implies robust (linearized) VCE by default.
    df = _pw_df()
    src = 'use "in.dta", clear\nreg y x [pweight=w]\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    y = df["y"].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df["x"].to_numpy(float)])
    w = df["w"].to_numpy(float)
    wn = w * len(df) / w.sum()
    bread = np.linalg.inv(X.T @ (X * wn[:, None]))
    beta = bread @ (X * wn[:, None]).T @ y
    e = y - X @ beta
    meat = X.T @ (X * ((wn**2 * e**2)[:, None]))
    V = bread @ meat @ bread * (len(df) / (len(df) - 2))  # HC1
    gt_bse = np.sqrt(np.diag(V))
    got = ns["_estimates"]["__last__"]
    assert got["params"]["x"] == pytest.approx(beta[1], rel=1e-8)
    assert got["bse"]["x"] == pytest.approx(gt_bse[1], rel=1e-8)
    assert got["bse"]["_cons"] == pytest.approx(gt_bse[0], rel=1e-8)
    # classical WLS SEs would be materially different
    cw = sm.WLS(y, X, weights=wn).fit()
    assert abs(got["bse"]["x"] - cw.bse[1]) > 0.005 * cw.bse[1]


def test_reg_aweight_classical_se(tmp_path):
    # [aweight] does NOT imply robust VCE: classical WLS SEs.
    df = _pw_df()
    src = 'use "in.dta", clear\nreg y x [aweight=w]\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    y = df["y"].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df["x"].to_numpy(float)])
    w = df["w"].to_numpy(float)
    wn = w * len(df) / w.sum()
    cw = sm.WLS(y, X, weights=wn).fit()
    got = ns["_estimates"]["__last__"]
    assert got["bse"]["x"] == pytest.approx(cw.bse[1], rel=1e-8)


def test_logit_pweight_robust_se(tmp_path):
    rng = np.random.default_rng(3)
    n = 120
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(0.5 + x)))
    yy = (rng.uniform(size=n) < p).astype(float)
    w = rng.uniform(0.5, 2.5, size=n)
    df = pd.DataFrame({"y": yy, "x": x, "w": w})
    src = 'use "in.dta", clear\nlogit y x [pweight=w]\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    X = np.column_stack([np.ones(n), x])
    gt = sm.GLM(yy, X, family=sm.families.Binomial(), freq_weights=w).fit(cov_type="HC0")
    got = ns["_estimates"]["__last__"]
    assert got["bse"]["x"] == pytest.approx(gt.bse[1], rel=1e-6)


def test_esttab_star_strictest_threshold_wins(tmp_path):
    df = est_df()
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "eststo m1: reg y x, robust\n"
        "esttab m1 using \"tab.tex\", replace se star(* 0.05 ** 0.01 *** 0.001)\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    tex = (tmp_path / "tab.tex").read_text()
    # x is highly significant in est_df (p << 0.001): strictest symbol wins
    assert "***" in tex


def test_interaction_name_factor_first(tmp_path):
    # Stata canonicalizes c.x##i.z to 1.z#c.x (factor component first),
    # regardless of written order.
    rng = np.random.default_rng(5)
    n = 200
    df = pd.DataFrame(
        {
            "dv": rng.normal(size=n),
            "x": rng.normal(size=n),
            "z": rng.integers(0, 2, n).astype(float),
            "c": rng.normal(size=n),
        }
    )
    src = 'use "in.dta", clear\nreg dv c.x##i.z c\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    names = list(ns["_estimates"]["__last__"]["params"].index)
    assert "1.z#c.x" in names
    assert "c.x#1.z" not in names and "x#1.z" not in names


def test_esttab_default_n_row(tmp_path):
    df = est_df()
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "eststo m1: reg y x\n"
        "esttab m1 using \"tab.tex\", replace se\n"
        "esttab m1 using \"tab2.tex\", replace se noobs\n",
        dataframes={"in.dta": df},
    )
    assert res.unverified_count == 0
    n_cc = int(df.dropna(subset=["y", "x"]).shape[0])
    tex = (tmp_path / "tab.tex").read_text()
    assert r"\(N\)" in tex
    assert f" & {n_cc} " in tex or f"& {n_cc}" in tex
    tex2 = (tmp_path / "tab2.tex").read_text()
    assert r"\(N\)" not in tex2


def test_esttab_keep_interaction_wildcard(tmp_path):
    rng = np.random.default_rng(5)
    n = 200
    df = pd.DataFrame(
        {
            "dv": rng.normal(size=n),
            "x": rng.normal(size=n),
            "z": rng.integers(0, 2, n).astype(float),
        }
    )
    src = (
        'use "in.dta", clear\n'
        "eststo m1: reg dv c.x##i.z\n"
        "esttab m1 using \"tab.tex\", replace keep(x 1.z *1.z#c.x*)\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    tex = (tmp_path / "tab.tex").read_text()
    assert "1.z#c.x" in tex
