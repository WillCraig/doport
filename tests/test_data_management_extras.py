"""mvdecode/mvencode, contract, fillin, joinby.

Hand-computed expected frames for the documented Stata subsets in the Stata
[D] manuals (mvencode/mvdecode, contract, fillin, joinby). Missing-value codes
.a-.z are not representable in pandas, so extended missings are rejected as
Unsupported rather than guessed.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import exec_do


def _assert_frame(df, expected, sort_by=None):
    if sort_by:
        df = df.sort_values(sort_by).reset_index(drop=True)
        expected = expected.sort_values(sort_by).reset_index(drop=True)
    assert list(df.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False
    )


def test_mvdecode_all_ignores_strings(tmp_path):
    frame = pd.DataFrame({"x": [1.0, 99.0, 2.0], "s": ["a", "99", "b"]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmvdecode _all, mv(99)\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame({"x": [1.0, np.nan, 2.0], "s": ["a", "99", "b"]})
    _assert_frame(ns["df"], expected)


def test_mvdecode_ranges_rules_if_and_in(tmp_path):
    frame = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "x": [99.0, 100.0, 101.0, 102.0, 100.5],
            "y": [99.0, 2.0, 3.0, 2.0, 99.0],
        }
    )
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\n'
        "mvdecode x, mv(100/102)\n"
        "mvdecode y if id != 2 in 1/5, mv(99=.\\ 2=.)\n",
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "x": [99.0, np.nan, np.nan, np.nan, 100.5],
            "y": [np.nan, 2.0, 3.0, np.nan, np.nan],
        }
    )
    expected["id"] = expected["id"].astype(float)
    _assert_frame(ns["df"], expected)


def test_mvencode_all_and_explicit_missing_rule(tmp_path):
    frame = pd.DataFrame({"x": [np.nan, 5.0, np.nan, 6.0], "s": ["a", "b", "c", "d"]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmvencode _all, mv(-99)\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame({"x": [-99.0, 5.0, -99.0, 6.0], "s": ["a", "b", "c", "d"]})
    _assert_frame(ns["df"], expected)


def test_mvencode_explicit_rule_if_in_and_override(tmp_path):
    frame = pd.DataFrame({"id": [1, 2, 3, 4], "x": [np.nan, 5.0, np.nan, 7.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmvencode x if id <= 2 in 1/4, mv(.=0)\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame({"id": [1, 2, 3, 4], "x": [0.0, 5.0, np.nan, 7.0]})
    expected["id"] = expected["id"].astype(float)
    _assert_frame(ns["df"], expected)

    ns2, _, res2 = exec_do(
        tmp_path,
        'use "in.dta", clear\nmvencode x, mv(5) override\n',
        dataframes={"in.dta": frame},
    )
    assert res2.unverified_count == 0
    expected2 = pd.DataFrame({"id": [1, 2, 3, 4], "x": [5.0, 5.0, 5.0, 7.0]})
    expected2["id"] = expected2["id"].astype(float)
    _assert_frame(ns2["df"], expected2)

    with pytest.raises(ValueError, match="already used"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nmvencode x, mv(5)\n',
            dataframes={"in.dta": frame},
        )


def test_contract_basic_default_and_named_freq(tmp_path):
    frame = pd.DataFrame({"id": [1.0, 1.0, 2.0, 2.0, 2.0, 3.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\ncontract id\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame({"id": [1.0, 2.0, 3.0], "_freq": [2, 3, 1]})
    _assert_frame(ns["df"], expected)

    frame2 = pd.DataFrame({"g": [1, 1, 2, 2, 2], "s": ["x", "y", "x", "x", "x"]})
    ns2, _, res2 = exec_do(
        tmp_path,
        'use "in.dta", clear\ncontract g s, freq(n)\n',
        dataframes={"in.dta": frame2},
    )
    assert res2.unverified_count == 0
    expected2 = pd.DataFrame({"g": [1, 1, 2], "s": ["x", "y", "x"], "n": [1, 1, 3]})
    _assert_frame(ns2["df"], expected2)


def test_contract_nomiss_zero_and_if(tmp_path):
    frame = pd.DataFrame({"g": [1.0, 1.0, 2.0, np.nan], "h": [10.0, 20.0, 10.0, 10.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\ncontract g h, freq(n) nomiss zero\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame(
        {"g": [1.0, 1.0, 2.0, 2.0], "h": [10.0, 20.0, 10.0, 20.0], "n": [1, 1, 1, 0]}
    )
    _assert_frame(ns["df"], expected)

    ns2, _, res2 = exec_do(
        tmp_path,
        'use "in.dta", clear\ncontract g if h == 10, freq(n)\n',
        dataframes={"in.dta": frame},
    )
    assert res2.unverified_count == 0
    expected2 = pd.DataFrame({"g": [1.0, 2.0, np.nan], "n": [1, 1, 1]})
    _assert_frame(ns2["df"], expected2)

    frame3 = pd.DataFrame({"g": [1.0, 1.0, np.nan]})
    ns3, _, res3 = exec_do(
        tmp_path,
        'use "in.dta", clear\ncontract g\n',
        dataframes={"in.dta": frame3},
    )
    assert res3.unverified_count == 0
    _assert_frame(ns3["df"], pd.DataFrame({"g": [1.0, np.nan], "_freq": [2, 1]}))


def test_fillin_basic(tmp_path):
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "y", "x"], "val": [10.0, 20.0, 30.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nfillin a b\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame(
        {
            "a": [1, 1, 2, 2],
            "b": ["x", "y", "x", "y"],
            "val": [10.0, 20.0, 30.0, np.nan],
            "_fillin": [0, 0, 0, 1],
        }
    )
    _assert_frame(ns["df"], expected)


def test_fillin_treats_missing_as_level_and_sorts_last(tmp_path):
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"], "val": [10.0, 20.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nfillin a b\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame(
        {
            "a": [1.0, 1.0, np.nan, np.nan],
            "b": ["x", "y", "x", "y"],
            "val": [10.0, np.nan, np.nan, 20.0],
            "_fillin": [0, 1, 1, 0],
        }
    )
    _assert_frame(ns["df"], expected)


def test_joinby_cross_product_master_wins_and_unmatched_dropped(tmp_path):
    master = pd.DataFrame(
        {
            "id": [1, 1, 2, 4],
            "m": ["m1", "m2", "m3", "m4"],
            "w": [10.0, 11.0, 20.0, 40.0],
        }
    )
    using = pd.DataFrame(
        {
            "id": [1, 1, 1, 2, 3],
            "u": ["u1", "u2", "u3", "u4", "u5"],
            "w": [100.0, 101.0, 102.0, 200.0, 300.0],
        }
    )
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\njoinby id using "u.dta"\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame(
        {
            "id": [1, 1, 1, 1, 1, 1, 2],
            "m": ["m1", "m1", "m1", "m2", "m2", "m2", "m3"],
            "w": [10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 20.0],
            "u": ["u1", "u2", "u3", "u1", "u2", "u3", "u4"],
        }
    )
    _assert_frame(ns["df"], expected, sort_by=["id", "m", "u"])


def test_joinby_omitted_varlist_uses_common_variables(tmp_path):
    master = pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0]})
    using = pd.DataFrame({"id": [1, 1, 3], "y": [100.0, 101.0, 300.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\njoinby using "u.dta"\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 0
    expected = pd.DataFrame({"id": [1, 1], "x": [10.0, 10.0], "y": [100.0, 101.0]})
    _assert_frame(ns["df"], expected, sort_by=["id", "y"])


def test_new_commands_reject_unsupported_forms(tmp_path):
    src = (
        "mvdecode x, mv(99=.a)\n"
        "mvencode x, mv(.a=99)\n"
        "mvencode x, mv(else=99)\n"
        "contract x, percent(p)\n"
        "fillin x, clear\n"
        'joinby id using "u.dta", unmatched(both)\n'
    )
    ns, _, res = exec_do(tmp_path, src)
    assert res.unverified_count == 6
