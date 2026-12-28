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


def test_program_caller_local_invisible_inside_callee(tmp_path):
    # Stata programs have their own local namespace: a caller local that
    # was not passed as an argument reads as empty inside the callee.
    src = (
        'local who "outer"\n'
        'use "in.dta", clear\n'
        "program define peek\n"
        "display \"inside=[`who']\"\n"
        "end\n"
        "peek\n"
        "display \"outside=[`who']\"\n"
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "inside=[]" in out
    assert "outside=[outer]" in out


def test_program_caller_dynamic_local_invisible_inside_callee(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "local dyn = e(N)\n"
        "program define peekdyn\n"
        "display \"dyninside=[`dyn']\"\n"
        "end\n"
        "peekdyn\n"
        "display \"dynoutside=[`dyn']\"\n"
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "dyninside=[]" in out
    assert "dynoutside=[7]" in out


def test_program_callee_local_does_not_leak_to_caller(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "program define setter2\n"
        "local leaked = e(N)\n"
        "display \"in=[`leaked']\"\n"
        "end\n"
        "setter2\n"
        "display \"after=[`leaked']\"\n"
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "in=[7]" in out
    assert "after=[]" in out


def test_program_global_modified_inside_persists(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "program define gset\n"
        "global gval = e(N)\n"
        "end\n"
        "gset\n"
        "display \"g=[$gval]\"\n"
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "g=[7]" in out


def test_program_nested_calls_keep_frames(tmp_path):
    src = (
        'local who "top"\n'
        'use "in.dta", clear\n'
        "program define inner2\n"
        "display \"inner=[`who']\"\n"
        "end\n"
        "program define outer2\n"
        'local who "mid"\n'
        "inner2\n"
        "display \"mid=[`who']\"\n"
        "end\n"
        "outer2\n"
        "display \"top=[`who']\"\n"
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "inner=[]" in out
    assert "mid=[mid]" in out
    assert "top=[top]" in out


def test_program_drop_all(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "program define mk2\n"
        "gen made2 = 1\n"
        "end\n"
        "program drop _all\n"
        "mk2\n"
    )
    _, _, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count >= 1  # mk2 no longer defined


def test_program_frame_restored_when_callee_errors_under_capture(tmp_path):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "local dyn = e(N)\n"
        "program define boom\n"
        "local dyn = 999\n"
        "gen zz = nosuchvar + 1\n"
        "end\n"
        "capture boom\n"
        "if _rc {\n"
        "display \"rcset dyn=[`dyn']\"\n"
        "}\n"
    )
    _, out, res = exec_do(tmp_path, src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "rcset dyn=[7]" in out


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
