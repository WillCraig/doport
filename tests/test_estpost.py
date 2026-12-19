"""estpost tabstat, estadd local/scalar, esttab cells() (tabstat subset)."""

import numpy as np
import pandas as pd
import pytest

from conftest import exec_do, sample_df


def test_estpost_tabstat_cells_tex(tmp_path):
    df = sample_df()
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat x y, c(stat) stat(mean sd count)\n"
        'esttab using "t.tex", replace cells("mean(fmt(2)) sd(fmt(2)) count") title("Ignored")\n'
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    text = (tmp_path / "t.tex").read_text()
    assert f"{df['x'].mean():.2f}" in text
    assert f"{df['x'].std(ddof=1):.2f}" in text
    assert f"{df['y'].mean():.2f}" in text
    assert "7" in text  # count of non-missing x
    assert ns["_last"]["family"] == "tabstat"
    assert ns["_last"]["stats"]["mean"]["x"] == pytest.approx(df["x"].mean())


def test_estpost_tabstat_weighted(tmp_path):
    df = sample_df().assign(w=[1.0, 2, 1, 1, 2, 1, 1, 3])
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat y [aw=w], c(stat) stat(mean)\n"
        'esttab using "t.tex", replace cells("mean(fmt(3))")\n'
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    expected = float(np.average(df["y"], weights=df["w"]))
    assert ns["_last"]["stats"]["mean"]["y"] == pytest.approx(expected)
    assert f"{expected:.3f}" in (tmp_path / "t.tex").read_text()


def test_estadd_local_and_scalar_in_esttab(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x, robust\n"
        'estadd local Occupation "\\checkmark"\n'
        "estadd scalar extra = 42\n"
        'esttab using "t.tex", replace scalars("Occupation Occupation" "extra Extra")\n'
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    text = (tmp_path / "t.tex").read_text()
    assert "\\checkmark" in text
    assert "42" in text
    assert ns["_last"]["locals"]["Occupation"] == "\\checkmark"
    assert ns["_last"]["scalars"]["extra"] == 42.0


def test_esttab_cells_after_regress_unverified(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        'esttab using "t.tex", cells("mean")\n'
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count >= 1


def test_estpost_by_unverified(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat y, by(g) c(stat) stat(mean)\n"
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count >= 1


def test_estpost_tabstat_all_stats_pandas_ground_truth(tmp_path):
    df = sample_df()
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat x y, c(stat) stat(mean sd count min max sum median)\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    stats = ns["_last"]["stats"]
    assert set(stats) == {"mean", "sd", "count", "min", "max", "sum", "median"}
    for v in ("x", "y"):
        s = pd.to_numeric(df[v], errors="coerce")
        assert stats["mean"][v] == pytest.approx(s.mean())
        assert stats["sd"][v] == pytest.approx(s.std(ddof=1))
        assert stats["count"][v] == float(s.notna().sum())
        assert stats["min"][v] == pytest.approx(s.min())
        assert stats["max"][v] == pytest.approx(s.max())
        assert stats["sum"][v] == pytest.approx(s.sum())
        assert stats["median"][v] == pytest.approx(s.median())


def test_estpost_tabstat_full_option_names_and_default_stat(tmp_path):
    df = sample_df()
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat y, columns(statistics)\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    assert set(ns["_last"]["stats"]) == {"mean"}
    assert ns["_last"]["stats"]["mean"]["y"] == pytest.approx(df["y"].mean())

    src2 = (
        'use "in.dta", clear\n'
        "estpost tabstat y, columns(statistics) statistics(mean sd)\n"
    )
    ns2, _, res2 = exec_do(tmp_path, src2, dataframes={"in.dta": df})
    assert res2.unverified_count == 0
    assert set(ns2["_last"]["stats"]) == {"mean", "sd"}
    assert ns2["_last"]["stats"]["sd"]["y"] == pytest.approx(df["y"].std(ddof=1))


@pytest.mark.parametrize(
    "stmt",
    [
        "estpost tabstat y",
        "estpost tabstat y, c(col) stat(mean)",
        "estpost tabstat y, c(stat) stat(variance)",
        "estpost tabstat y, c(stat) stat(mean) level(90)",
        "estpost tabstat y, c(stat) stat(mean) listwise",
    ],
)
def test_estpost_tabstat_unsupported_forms_unverified(tmp_path, stmt):
    src = 'use "in.dta", clear\n' + stmt + "\n"
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 1


def test_estadd_scalar_and_local_colon_target(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "eststo m1: reg y x\n"
        "eststo m2: reg y x, robust\n"
        "estadd scalar extra = 42 : m1\n"
        'estadd local note "yes" : m2\n'
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    m1 = ns["_estimates"]["m1"]
    m2 = ns["_estimates"]["m2"]
    assert m1["scalars"]["extra"] == 42.0
    assert "extra" not in m2.get("scalars", {})
    assert m2["locals"]["note"] == "yes"
    assert "note" not in m1.get("locals", {})


def test_estadd_scalar_unsupported_target_unverified(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "estadd scalar extra = 42 : *\n"
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 1


def test_esttab_cells_scalars_and_default_n(tmp_path):
    df = sample_df()
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat x y, c(stat) stat(mean sd count)\n"
        'estadd local mark "\\checkmark"\n'
        "estadd scalar extra = 12.5\n"
        'esttab using "t.tex", replace cells("mean(fmt(2)) sd(fmt(2))") '
        'scalars("mark Mark" "extra Extra")\n'
        'esttab using "t.csv", replace cells("mean(fmt(2))") '
        'scalars("extra Extra") noobs\n'
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    text = (tmp_path / "t.tex").read_text()
    assert f"{df['x'].mean():.2f}" in text
    assert "Mark & \\checkmark \\\\" in text
    assert "Extra & 12.5 \\\\" in text
    assert r"\(N\) & 7 \\" in text  # min non-missing count across x (7) and y (8)
    csv_text = (tmp_path / "t.csv").read_text()
    assert "Extra,12.5" in csv_text
    assert "N," not in csv_text


def test_esttab_cells_noobs_suppresses_n(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat x y, c(stat) stat(mean sd)\n"
        'esttab using "t.tex", replace cells("mean(fmt(2))") noobs\n'
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert r"\(N\)" not in (tmp_path / "t.tex").read_text()


def test_estpost_tabstat_wildcard_weighted_label_collabels_table1(tmp_path):
    """NJABRM Table 1 pattern: `estpost tabstat varlist [aw=w], c(stat)` with
    a wildcard varlist, then `esttab cells(...) label collabels(...)`."""
    df = sample_df().assign(
        anybreak=[0.0, 1.0, 1.0, 0.0, 1.0, 1.0, np.nan, 1.0],
        shiftlength=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, np.nan],
        union=[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        acs_weight=[1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.5, 2.0],
    )
    labels = {
        "anybreak": "Has access to paid break",
        "shiftlength": "Shift length (hours)",
        "union": "Union member",
    }
    df.to_stata(tmp_path / "in.dta", write_index=False, variable_labels=labels)
    src = (
        'use "in.dta", clear\n'
        "estpost tabstat anybreak shift* union [aw=acs_weight], c(stat) stat(mean sd)\n"
        'esttab using "table1.tex", replace cells("mean(fmt(2)) sd(fmt(2))") ///\n'
        '    label nonumber booktabs title("Descriptives for Model Covariates") ///\n'
        '    collabels("Mean or Proportion" "Std Dev")\n'
    )
    ns, _, res = exec_do(tmp_path, src)
    assert res.unverified_count == 0
    assert ns["_last"]["vars"] == ["anybreak", "shiftlength", "union"]
    text = (tmp_path / "table1.tex").read_text()
    assert " & Mean or Proportion & Std Dev \\\\" in text
    for var, label in labels.items():
        vals = df[var]
        w = df["acs_weight"]
        ok = vals.notna() & w.notna()
        v, wt = vals[ok].to_numpy(dtype=float), w[ok].to_numpy(dtype=float)
        n = len(v)
        mean = float(np.average(v, weights=wt))
        wn = wt * (n / wt.sum())
        sd = float(np.sqrt(((wn * (v - mean) ** 2).sum()) / (n - 1)))
        assert f"{label} & {mean:.2f} & {sd:.2f} \\\\" in text
    assert "anybreak" not in text and "shiftlength" not in text and "union" not in text
