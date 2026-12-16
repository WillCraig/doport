import pandas as pd

from conftest import exec_do, sample_df
from doport.parser import split_do_file


def texts(src):
    return [s.text for s in split_do_file(src) if not s.is_block]


def test_comments_and_continuations():
    src = (
        "* full line comment\n"
        "gen a = 1 // trailing comment\n"
        "/* block\ncomment */ gen b = 2\n"
        "gen c = a + /// continuation\n"
        "    b\n"
        "gen d = c /// trailing comment after continuation marker\n"
        "    + 1\n"
    )
    stmts = [" ".join(s.split()) for s in texts(src)]
    assert stmts == ["gen a = 1", "gen b = 2", "gen c = a + b", "gen d = c + 1"]


def test_delimit_semicolon():
    src = "gen a = 1; gen b = 2\n#delimit ;\ngen c = 3; gen d = 4;\n#delimit\n"
    stmts = texts(src)
    assert "gen c = 3" in stmts
    assert "gen d = 4" in stmts


def test_star_in_string_not_comment(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\ndisplay "a * b"\n',
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    assert "a * b" in out


def test_expression_precedence_and_functions(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "gen a = 1 + 2 * 3 ^ 2\n"
        "gen b = abs(-x) + floor(2.7) + round(2.5)\n"
        "gen c = cond(x > 3, 10, 20)\n"
        "gen d = min(x, y) + ln(exp(1))\n"
        "gen e = inrange(x, 2, 5)\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert df["a"].iloc[0] == 19
    assert df["b"].iloc[0] == 1 + 2 + 3
    assert list(df["c"])[:4] == [20, 20, 20, 10]
    assert df["e"].iloc[0] == 0 and df["e"].iloc[3] == 1


def test_missing_value_semantics(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "gen hi = x > 5\n"          # missing x (row 7) counts as > 5 in Stata
        "gen ismiss = x == .\n"
        "gen div0 = x / 0\n"
        "gen nmiss = missing(x)\n"
        "gen big = x > 100\n",
        dataframes={"in.dta": sample_df()},
    )
    df = ns["df"]
    assert bool(df["hi"].iloc[6]) is True
    assert bool(df["ismiss"].iloc[6]) is True
    assert bool(df["ismiss"].iloc[0]) is False
    assert pd.isna(df["div0"].iloc[0])
    assert bool(df["nmiss"].iloc[6]) is True


def test_macros_local_global_and_loops(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "local k = 2 + 3\n"
        "global mult 10\n"
        "gen a = `k' * $mult\n"
        "foreach v in x y {\n"
        "  gen `v'2 = `v' * 2\n"
        "}\n"
        "forvalues i = 1/3 {\n"
        "  gen f`i' = x + `i'\n"
        "}\n"
        "local greeting \"hello\"\n"
        "display \"`greeting'\"\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert df["a"].iloc[0] == 50
    assert "x2" in df and "y2" in df and "f3" in df
    assert df["f3"].iloc[0] == 4
    assert "hello" in out


def test_bare_estimation_scalars(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nreg y x\nlocal n = e(N)\ngen nn = `n'\ndisplay _b[x]\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    assert ns["df"]["nn"].iloc[0] == 7  # one missing x dropped


def test_unsupported_is_unverified_not_partial(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\ngraph twoway scatter y x\nivreg y (x = g)\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 2
    assert "# UNVERIFIED" in res.code
    assert "graph twoway scatter y x" in res.code


def test_else_block_execution(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "sum x\n"
        'if (r(max) > 5) {\n display "big"\n}\n'
        'else {\n display "small"\n}\n'
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "big" in out
    assert "small" not in out


def test_else_if_chain_execution(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "sum x\n"
        'if (r(max) > 100) {\n display "huge"\n} else if (r(max) > 5) {\n display "big"\n'
        '} else if (r(max) > 1) {\n display "some"\n} else {\n display "tiny"\n}\n'
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "big" in out
    assert "huge" not in out and "some" not in out and "tiny" not in out
