"""merge update/replace and m:m positional matching.

Update semantics mirror Stata [D] merge Examples 6-8 (overlap1/overlap2):
code 5 = nonmissing conflict (master kept under update, using wins under
replace, code unchanged), code 4 = missing updated, code 3 = matched.
Note: Stata distinguishes extended missings (.a) from plain missing (.);
pandas cannot, so missing->missingtag changes do not count as updates here.
"""

import numpy as np
import pandas as pd

from conftest import exec_do


def _frames():
    master = pd.DataFrame(
        {
            "id": [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 10],
            "seq": [1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 1],
            "x1": [1, 1, 1, np.nan, np.nan, np.nan, 1, 1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 5],
            "x2": [1, np.nan, 2, 2, 1, 2, 1, 2, 1, 2, np.nan, 1, np.nan, np.nan, 8],
        }
    )
    using = pd.DataFrame(
        {
            "id": [1, 2, 3, 20],
            "bar": [11, 12, 14, 18],
            "x1": [1, np.nan, np.nan, 1],
            "x2": [1, 1, np.nan, 1],
        }
    )
    return master, using


def _assert_col(df, name, expected):
    got = df[name].tolist()
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        if e is None:
            assert pd.isna(g), (name, got, expected)
        elif isinstance(e, str):
            assert g == e
        else:
            assert float(g) == float(e)


CODES = [3, 4, 5, 5, 3, 5, 3, 5, 3, 5, 3, 3, 3, 3, 1, 2]


def test_merge_update(tmp_path):
    master, using = _frames()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmerge m:1 id using "u.dta", update\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    _assert_col(df, "_merge", CODES)
    _assert_col(df, "x1", [1, 1, 1, 1, None, None, 1, 1, None, None, None, None, None, None, 5, 1])
    _assert_col(df, "x2", [1, 1, 2, 2, 1, 2, 1, 2, 1, 2, None, 1, None, None, 8, 1])
    _assert_col(df, "bar", [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, None, 18])


def test_merge_update_replace(tmp_path):
    master, using = _frames()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmerge m:1 id using "u.dta", update replace\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    # codes classify the same as update-only; conflict values now from using
    _assert_col(df, "_merge", CODES)
    _assert_col(df, "x2", [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, None, 1, None, None, 8, 1])
    _assert_col(df, "x1", [1, 1, 1, 1, None, None, 1, 1, None, None, None, None, None, None, 5, 1])


def test_merge_mm_positional(tmp_path):
    master = pd.DataFrame({"id": [1, 1, 2], "a": ["m1", "m2", "m3"]})
    using = pd.DataFrame({"id": [1, 1, 1], "b": ["u1", "u2", "u3"]})
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmerge m:m id using "u.dta"\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    # positional pairing within id=1; last master recycled for u3; id=2 master-only
    _assert_col(df, "a", ["m1", "m2", "m2", "m3"])
    _assert_col(df, "b", ["u1", "u2", "u3", None])
    _assert_col(df, "_merge", [3, 3, 3, 1])


def test_merge_keep_numeric_and_generate(tmp_path):
    master, using = _frames()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmerge m:1 id using "u.dta", update keep(3 4 5) generate(mm)\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert "_merge" not in df.columns
    assert len(df) == 14
    assert set(int(v) for v in df["mm"].tolist()) <= {3, 4, 5}


def test_merge_replace_without_update_unverified(tmp_path):
    master, using = _frames()
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nmerge m:1 id using "u.dta", replace\n',
        dataframes={"in.dta": master, "u.dta": using},
    )
    assert res.unverified_count == 1
