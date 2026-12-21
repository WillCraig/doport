"""While loops: `while (cond) { ... }` with loop-carried locals.

Ground truths are computed with plain Python loops in each test (the Stata
semantics being checked), never by re-running the generated code's helpers.
"""

from conftest import sample_df


def test_counter_local_accumulates(run):
    src = """
use d.dta, clear
local i = 1
local s = 0
while `i' <= 5 {
    local s = `s' + `i'
    local i = `i' + 1
}
gen total = `s'
gen final_i = `i'
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    i, s = 1, 0
    while i <= 5:
        s += i
        i += 1
    df = ns["df"]
    assert (df["total"] == s).all()
    # after the loop, Stata leaves `i' at the first value failing the condition
    assert (df["final_i"] == i).all()


def test_body_sees_current_local_each_iteration(run):
    src = """
use d.dta, clear
gen acc = 0
local i = 1
while (`i' <= 3) {
    replace acc = acc + `i'
    local i = `i' + 1
}
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    expected = 0
    for i in (1, 2, 3):
        expected += i
    assert (ns["df"]["acc"] == expected).all()


def test_zero_iterations_keeps_preloop_value(run):
    src = """
use d.dta, clear
local k = 7
while `k' < 0 {
    local k = 99
}
gen kval = `k'
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    assert (ns["df"]["kval"] == 7).all()


def test_downward_counter_with_step(run):
    src = """
use d.dta, clear
local i = 10
local s = 0
while `i' > 0 {
    local s = `s' + `i'
    local i = `i' - 3
}
gen total = `s'
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    i, s = 10, 0
    while i > 0:
        s += i
        i -= 3
    assert (ns["df"]["total"] == s).all()


def test_nested_while(run):
    src = """
use d.dta, clear
local i = 1
local s = 0
while `i' <= 3 {
    local j = 1
    while `j' <= `i' {
        local s = `s' + 1
        local j = `j' + 1
    }
    local i = `i' + 1
}
gen total = `s'
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    s = 0
    for i in (1, 2, 3):
        j = 1
        while j <= i:
            s += 1
            j += 1
    assert (ns["df"]["total"] == s).all()


def test_while_with_if_else_inside(run):
    src = """
use d.dta, clear
local i = 1
local evens = 0
local odds = 0
while `i' <= 6 {
    if mod(`i', 2) == 0 {
        local evens = `evens' + `i'
    }
    else {
        local odds = `odds' + `i'
    }
    local i = `i' + 1
}
gen ev = `evens'
gen od = `odds'
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    assert (ns["df"]["ev"] == 2 + 4 + 6).all()
    assert (ns["df"]["od"] == 1 + 3 + 5).all()


def test_string_condition_and_accumulation(run):
    src = """
use d.dta, clear
local s ""
while "`s'" != "aaa" {
    local s "`s'a"
}
gen sval = "`s'"
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    assert (ns["df"]["sval"] == "aaa").all()


def test_bound_from_dynamic_local(run):
    # _N is a runtime value (number of obs), so `lim' is a dynamic local.
    src = """
use d.dta, clear
local lim = _N - 5
local i = 0
while `i' < `lim' {
    local i = `i' + 1
}
gen done = `i'
"""
    data = sample_df()
    ns, _out, res = run(src, dataframes={"d.dta": data})
    assert not res.unverified, res.code
    assert (ns["df"]["done"] == len(data) - 5).all()


def test_continue_skips_and_break_exits(run):
    src = """
use d.dta, clear
local i = 0
local s = 0
while `i' < 100 {
    local i = `i' + 1
    if `i' == 3 {
        continue
    }
    if `i' > 5 {
        continue, break
    }
    local s = `s' + `i'
}
gen total = `s'
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    i, s = 0, 0
    while i < 100:
        i += 1
        if i == 3:
            continue
        if i > 5:
            break
        s += i
    assert (ns["df"]["total"] == s).all()


def test_global_loop_carried(run):
    src = """
use d.dta, clear
global g = 1
while $g <= 4 {
    global g = $g + 1
}
gen gval = $g
"""
    ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert not res.unverified, res.code
    assert (ns["df"]["gval"] == 5).all()


def test_convergence_loop_on_data(run):
    # Repeatedly halve a column a fixed (local-driven) number of times;
    # ground truth is the same halving done directly with pandas.
    src = """
use d.dta, clear
local i = 1
while `i' <= 3 {
    replace x = x / 2
    local i = `i' + 1
}
"""
    data = sample_df()
    ns, _out, res = run(src, dataframes={"d.dta": data})
    assert not res.unverified, res.code
    expected = data["x"] / 8.0
    got = ns["df"]["x"]
    both_missing = got.isna() & expected.isna()
    assert (((got - expected).abs() < 1e-12) | both_missing).all()


def test_continue_outside_loop_is_unverified(run):
    src = """
use d.dta, clear
continue
"""
    _ns, _out, res = run(src, dataframes={"d.dta": sample_df()})
    assert res.unverified, res.code
