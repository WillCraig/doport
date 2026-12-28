"""Matrix commands, ereturn post, syntax namelist, gettoken/tempname,
and an appendmodels-style integration test (issue #7).

Ground truth is computed independently in numpy/statsmodels.
"""

import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import exec_do, sample_df


def _nums(text):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", text)]


def _has_num(text, val, rel=2e-3):
    return any(abs(v - val) <= rel * max(1.0, abs(val)) for v in _nums(text))


def test_matrix_create_concat_subscript(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "mat A = J(2,2,1)\n"
        "mat B = J(2,1,5)\n"
        "mat C = (A , B)\n"
        "mat D = (C \\ J(1,3,9))\n"
        "mat E = D[1..2,2..3]\n"
        "mat F = D[3,1]\n"
        "mat G = nullmat(H)\n"
        "mat G = (G , F)\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    mats = ns["_matrices"]
    np.testing.assert_allclose(mats["C"][0], [[1, 1, 5], [1, 1, 5]])
    np.testing.assert_allclose(
        mats["D"][0], [[1, 1, 5], [1, 1, 5], [9, 9, 9]]
    )
    np.testing.assert_allclose(mats["E"][0], [[1, 5], [1, 5]])
    np.testing.assert_allclose(mats["F"][0], [[9]])
    np.testing.assert_allclose(mats["G"][0], [[9]])


def test_matrix_list_and_sizes(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "mat A = J(2,3,7)\n"
        "mat list A\n"
        "local r = rowsof(A)\n"
        "local c = colsof(A)\n"
        'local miss = colnumb(A,"nope")\n'
        "display \"r=`r' c=`c' miss=`miss'\"\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert _has_num(out, 7.0)
    assert "r=2 c=3" in out
    assert "miss=." in out  # Stata missing for colnumb of absent name


def test_e_matrix_after_regress(tmp_path):
    df = sample_df().dropna().reset_index(drop=True)
    src = 'use "in.dta", clear\nreg y x\nmat B = e(b)\nmat V = e(V)\n'
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    X = sm.add_constant(df["x"].to_numpy(float))
    r = sm.OLS(df["y"].to_numpy(float), X).fit()
    B, brn, bcn = ns["_matrices"]["B"]
    assert brn == ["y"]
    assert bcn == ["y:x", "y:_cons"]
    # statsmodels add_constant puts the constant first; Stata e(b) puts
    # _cons last.
    np.testing.assert_allclose(B[0], [r.params[1], r.params[0]], rtol=1e-6)
    V = ns["_matrices"]["V"][0]
    cov = np.asarray(r.cov_params())
    np.testing.assert_allclose(V, cov[np.ix_([1, 0], [1, 0])], rtol=1e-5)


def test_ereturn_post_and_esttab(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "mat b = (2.5, -1.25)\n"
        "mat V = J(2,2,0)\n"
        "eret post b V\n"
        "esttab, se noconstant noobs nonotes nodepvars\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    posted = ns["_estimates"]["__last__"]
    assert posted["params"].iloc[0] == pytest.approx(2.5)
    assert posted["params"].iloc[1] == pytest.approx(-1.25)
    assert posted["bse"].iloc[0] == 0.0  # sqrt of zero V diagonal
    assert _has_num(out, 2.5)


def test_gettoken_and_tempname(tmp_path):
    src = (
        'use "in.dta", clear\n'
        'local s "alpha beta gamma"\n'
        "gettoken first rest : s\n"
        "gettoken only : s\n"
        "display \"[`first'][`rest'][`only']\"\n"
        "tempname T\n"
        "capt confirm matrix `T'\n"
        "local r1 = _rc\n"
        "display \"rc=`r1'\"\n"
        "mat `T' = J(1,1,3)\n"
        "capt confirm matrix `T'\n"
        "local r2 = _rc\n"
        "display \"rc=`r2':`T'\"\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "[alpha][beta gamma][alpha]" in out
    assert "rc=1" in out  # before creation: confirm fails under capt
    assert "rc=0" in out  # after creation: confirm succeeds


def test_program_without_define_syntax_namelist_drop(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "program greet, eclass\n"
        "syntax namelist\n"
        "foreach nm of local namelist {\n"
        '    display "hi `nm\'"\n'
        "}\n"
        "end\n"
        "greet one two\n"
        "program drop greet\n"
        "greet three\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert "hi one" in out and "hi two" in out
    assert "hi three" not in out  # dropped program no longer callable
    assert res.unverified_count >= 1  # call to dropped program is UNVERIFIED


_APPENDMODELS = '''
program appendmodels, eclass
    syntax namelist
    tempname b V tmp
    foreach name of local namelist {
        qui est restore `name'
        mat `tmp' = e(b)
        local eq1: coleq `tmp'
        gettoken eq1 : eq1
        mat `tmp' = `tmp'[1,"`eq1':"]
        local cons = colnumb(`tmp',"_cons")
        if `cons'<. & `cons'>1 {
            mat `tmp' = `tmp'[1,1..`cons'-1]
        }
        mat `b' = nullmat(`b') , `tmp'
        mat `tmp' = e(V)
        mat `tmp' = `tmp'["`eq1':","`eq1':"]
        if `cons'<. & `cons'>1 {
            mat `tmp' = `tmp'[1..`cons'-1,1..`cons'-1]
        }
        capt confirm matrix `V'
        if _rc {
            mat `V' = `tmp'
        }
        else {
            mat `V' = ( `V' , J(rowsof(`V'),colsof(`tmp'),0) ) \\ ( J(rowsof(`tmp'),colsof(`V'),0) , `tmp' )
        }
    }
    local names: colfullnames `b'
    mat coln `V' = `names'
    mat rown `V' = `names'
    eret post `b' `V'
    eret local cmd "appebd"
end
'''


def _append_df():
    rng = np.random.default_rng(7)
    n = 200
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )
    df["y"] = 1 + 2 * df["x1"] + 0.5 * df["c"] + rng.normal(size=n)
    return df


def test_appendmodels_program(tmp_path):
    df = _append_df()
    src = (
        'use "in.dta", clear\n'
        "est clear\n"
        "eststo m1: qui reg y x1 c\n"
        "eststo m2: qui reg y x2 c\n"
        + _APPENDMODELS
        + "eststo both: appendmodels m1 m2\n"
        "esttab both, keep(x1 x2) se noconstant not noobs nonotes nodepvars\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    for xi in ("x1", "x2"):
        X = sm.add_constant(df[[xi, "c"]].to_numpy(float))
        r = sm.OLS(df["y"].to_numpy(float), X).fit()
        assert _has_num(out, r.params[1]), (xi, r.params[1], out)
        assert _has_num(out, r.bse[1]), (xi, r.bse[1], out)
    both = ns["_estimates"]["both"]
    assert both["params"]["x1"] == pytest.approx(
        sm.OLS(df["y"], sm.add_constant(df[["x1", "c"]])).fit().params.iloc[1]
    )


def test_appendmodels_no_constant(tmp_path):
    # colnumb(_cons) is missing in nocons models: the _cons-trimming
    # branch must be skipped, values still appended.
    df = _append_df()
    src = (
        'use "in.dta", clear\n'
        "est clear\n"
        "eststo m1: qui reg y x1, noconstant\n"
        "eststo m2: qui reg y x2, noconstant\n"
        + _APPENDMODELS
        + "eststo both: appendmodels m1 m2\n"
        "esttab both, keep(x1 x2) se not noobs nonotes nodepvars\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": df})
    assert res.unverified_count == 0
    for xi in ("x1", "x2"):
        r = sm.OLS(df["y"], df[[xi]]).fit()
        assert _has_num(out, r.params.iloc[0]), (xi, out)


def test_local_snapshots_volatile_value(tmp_path):
    # Stata macros snapshot text at assignment: n1 must keep the first
    # model's N even after a second regression changes e(N).
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "local n1 = e(N)\n"
        "reg y x if x < 3\n"
        "local n2 = e(N)\n"
        "display \"n1=`n1' n2=`n2'\"\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "n1=7 n2=2" in out


def test_local_e_N(tmp_path):
    src = 'use "in.dta", clear\nreg y x\nlocal n = e(N)\ndisplay "N=`n\'"\n'
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    n_cc = int(sample_df().dropna(subset=["y", "x"]).shape[0])
    assert f"N={n_cc}" in out
