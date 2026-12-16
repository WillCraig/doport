"""estpost tabstat, estadd local/scalar, esttab cells() (tabstat subset)."""

import numpy as np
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
