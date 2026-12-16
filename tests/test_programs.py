"""User programs (program define ... end), v1 inlining subset."""

from conftest import exec_do, sample_df


def test_program_positional_arg(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "program define dbl\n"
        "gen `1'_dbl = `1' * 2\n"
        "end\n"
        "dbl x\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    got = list(ns["df"]["x_dbl"])
    assert got[:6] == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    assert got[6] != got[6]  # NaN propagates from x
    assert got[7] == 16.0


def test_program_args_names_and_local_restore(tmp_path):
    src = (
        "local who \"outer\"\n"
        'use "in.dta", clear\n'
        "program define show\n"
        "args what\n"
        "local who \"inner\"\n"
        "display \"`what'\"\n"
        "end\n"
        "show hello\n"
        "display \"`who'\"\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "hello" in out
    assert "outer" in out  # program-local `who` must not leak to caller


def test_program_body_not_executed_at_define(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "program define mk\n"
        "gen made = 1\n"
        "end\n"
        "sum x\n"
    )
    ns, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "made" not in ns["df"]


def test_program_define_with_options_unverified(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "program define mk, rclass\n"
        "gen made = 1\n"
        "end\n"
        "mk\n"
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count >= 1


def test_program_with_exit_unverified(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "program define mk\n"
        "gen made = 1\n"
        "exit\n"
        "end\n"
        "mk\n"
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count >= 1


def test_program_local_does_not_clobber_caller_py_local(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "local who = e(N)\n"
        "program define setter\n"
        "local who = 999\n"
        "end\n"
        "setter\n"
        "display \"who=`who'\"\n"
    )
    ns, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "who=7" in out
    assert "who=999" not in out
