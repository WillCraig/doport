"""reshape long/wide: j() values subsets, @ stubs, string/underscore j,
multi-stub, omitted j(), bare reversal, constancy/duplicate errors.

Expected frames are written out literally (the inc/sex example is the
Stata 18 [D] reshape manual's p.4 table); pandas melt/pivot ground truth
cross-checks the larger cases.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import exec_do


def _inc_wide():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "sex": [0, 1, 0],
            "inc80": [5000, 2000, 3000],
            "inc81": [5500, 2200, 2000],
            "inc82": [6000, 3300, 1000],
        }
    )


def _inc_long():
    return pd.DataFrame(
        {
            "id": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "year": [80, 81, 82, 80, 81, 82, 80, 81, 82],
            "sex": [0, 0, 0, 1, 1, 1, 0, 0, 0],
            "inc": [5000, 5500, 6000, 2000, 2200, 3300, 3000, 2000, 1000],
        }
    )


def _assert_frame(df, expected):
    assert list(df.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False
    )


def test_reshape_long_manual_example(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year)\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 0
    _assert_frame(ns["df"], _inc_long())


def test_reshape_wide_manual_example(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape wide inc, i(id) j(year)\n',
        dataframes={"in.dta": _inc_long()},
    )
    assert res.unverified_count == 0
    _assert_frame(ns["df"], _inc_wide())


def test_reshape_long_values_subset_range(tmp_path):
    wide = _inc_wide()
    wide["inc83"] = [6500, 3400, 1100]
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year 80-82)\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    # inc83 (j outside the subset) passes through as a carried variable,
    # constant within id -- the manual's inc2 example (p.12)
    exp = _inc_long()
    exp.insert(3, "inc83", [6500, 6500, 6500, 3400, 3400, 3400, 1100, 1100, 1100])
    _assert_frame(ns["df"], exp)


def test_reshape_long_values_subset_list(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year 82 80)\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 0
    exp = _inc_long()
    exp = exp[exp["year"] != 81].reset_index(drop=True)
    # inc81 not selected by j(values): carried through unchanged
    exp.insert(3, "inc81", [5500, 5500, 2200, 2200, 2000, 2000])
    _assert_frame(ns["df"], exp)


def test_reshape_wide_values_subset(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape wide inc, i(id) j(year 81 82)\n',
        dataframes={"in.dta": _inc_long()},
    )
    assert res.unverified_count == 0
    exp = _inc_wide().drop(columns=["inc80"])
    _assert_frame(ns["df"], exp)


def test_reshape_long_at_stub(tmp_path):
    wide = pd.DataFrame({"id": [1, 2], "v1ar": [10, 30], "v2ar": [20, 40]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long v@ar, i(id) j(tvar)\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    exp = pd.DataFrame(
        {"id": [1, 1, 2, 2], "tvar": [1, 2, 1, 2], "var": [10, 20, 30, 40]}
    )
    _assert_frame(ns["df"], exp)


def test_reshape_wide_at_stub(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape wide stu@b, i(id) j(j)\n',
        dataframes={
            "in.dta": pd.DataFrame(
                {"id": [1, 1, 2, 2], "j": [1, 2, 1, 2], "stub": [10, 20, 30, 40]}
            )
        },
    )
    assert res.unverified_count == 0
    exp = pd.DataFrame({"id": [1, 2], "stu1b": [10, 30], "stu2b": [20, 40]})
    _assert_frame(ns["df"], exp)


def test_reshape_long_multi_stub(tmp_path):
    wide = _inc_wide()
    wide["earn80"] = [100, 200, 300]
    wide["earn81"] = [110, 210, 310]
    wide["earn82"] = [120, 220, 320]
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc earn, i(id) j(year)\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    exp = _inc_long()
    exp["earn"] = [100, 110, 120, 200, 210, 220, 300, 310, 320]
    _assert_frame(ns["df"], exp)


def test_reshape_long_string_j(tmp_path):
    wide = pd.DataFrame({"id": [1, 2], "sex": [0, 1], "incM": [10, 30], "incF": [20, 40]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(sexlab) string\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert list(df.columns) == ["id", "sexlab", "sex", "inc"]
    assert sorted(df["sexlab"].astype(str).tolist()) == ["F", "F", "M", "M"]
    got = df.sort_values(["id", "sexlab"]).reset_index(drop=True)
    exp = pd.DataFrame(
        {
            "id": [1, 1, 2, 2],
            "sexlab": ["F", "M", "F", "M"],
            "sex": [0, 0, 1, 1],
            "inc": [20, 10, 40, 30],
        }
    )
    pd.testing.assert_frame_equal(got, exp, check_dtype=False)


def test_reshape_long_string_at_stub(tmp_path):
    wide = pd.DataFrame({"id": [1, 2], "incMome": [10, 30], "incFome": [20, 40]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc@ome, i(id) j(sex) string\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    df = ns["df"].sort_values(["id", "sex"]).reset_index(drop=True)
    exp = pd.DataFrame(
        {"id": [1, 1, 2, 2], "sex": ["F", "M", "F", "M"], "income": [20, 10, 40, 30]}
    )
    pd.testing.assert_frame_equal(df, exp, check_dtype=False)


def test_reshape_long_underscore(tmp_path):
    wide = pd.DataFrame({"id": [1, 2], "inc_80": [10, 30], "inc_81": [20, 40]})
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year) underscore\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    exp = pd.DataFrame({"id": [1, 1, 2, 2], "year": [80, 81, 80, 81], "inc": [10, 20, 30, 40]})
    _assert_frame(ns["df"], exp)


def test_reshape_long_j_omitted_defaults_to_j(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id)\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 0
    exp = _inc_long().rename(columns={"year": "j"})
    _assert_frame(ns["df"], exp)


def test_reshape_bare_reversal(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year)\nreshape wide\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 0
    _assert_frame(ns["df"], _inc_wide())
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year)\nreshape wide\nreshape long\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 0
    _assert_frame(ns["df"], _inc_long())


def test_reshape_bare_without_prior_raises(tmp_path):
    with pytest.raises(ValueError, match="preceding reshape"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nreshape long\n',
            dataframes={"in.dta": _inc_wide()},
        )


def test_reshape_long_nonconstant_other_raises(tmp_path):
    lng = _inc_long()
    lng.loc[1, "sex"] = 9
    with pytest.raises(ValueError, match="not constant within"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nreshape wide inc, i(id) j(year)\n',
            dataframes={"in.dta": lng},
        )


def test_reshape_wide_duplicates_raise(tmp_path):
    lng = pd.concat([_inc_long(), _inc_long().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="uniquely identify"):
        exec_do(
            tmp_path,
            'use "in.dta", clear\nreshape wide inc, i(id) j(year)\n',
            dataframes={"in.dta": lng},
        )


def test_reshape_long_missing_values_created(tmp_path):
    # id 3 has no 1982 subobservation: wide cell is missing in long->wide->long
    lng = _inc_long()
    lng = lng[~((lng["id"] == 3) & (lng["year"] == 82))].reset_index(drop=True)
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape wide inc, i(id) j(year)\nreshape long inc, i(id) j(year)\n',
        dataframes={"in.dta": lng},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    cell = df[(df["id"] == 3) & (df["year"] == 82)]["inc"]
    assert len(cell) == 1 and pd.isna(cell.iloc[0])


def test_reshape_long_needs_i_unsupported(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, j(year)\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 1


def test_reshape_error_command_unsupported(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape error\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 1


def test_reshape_favor_unsupported(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc, i(id) j(year) favor(speed)\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 1


def test_reshape_if_qualifier_unsupported(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long inc if id > 1, i(id) j(year)\n',
        dataframes={"in.dta": _inc_wide()},
    )
    assert res.unverified_count == 1


def test_reshape_long_vs_pandas_melt_gt(tmp_path):
    rng = np.random.default_rng(3)
    n = 40
    wide = {"id": np.arange(n), "grp": rng.integers(0, 3, n)}
    for t in range(1970, 1975):
        wide[f"y{t}"] = rng.normal(size=n)
        wide[f"x{t}"] = rng.normal(size=n)
    wide = pd.DataFrame(wide)
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long y x, i(id) j(year)\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    gt = wide.melt(id_vars=["id", "grp"], value_vars=[c for c in wide if c[0] in "yx"],
                   var_name="__c", value_name="__v")
    # independent GT: split merged melt by stub family
    frames = []
    for stub in ("y", "x"):
        cols = [f"{stub}{t}" for t in range(1970, 1975)]
        m = wide.melt(id_vars=["id", "grp"], value_vars=cols, var_name="__c", value_name=stub)
        m["year"] = m["__c"].str[1:].astype(int)
        frames.append(m.drop(columns="__c"))
    gt = frames[0].merge(frames[1], on=["id", "grp", "year"])
    gt = gt[["id", "year", "grp", "y", "x"]].sort_values(["id", "year"]).reset_index(drop=True)
    got = ns["df"].sort_values(["id", "year"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, gt, check_dtype=False)


def test_reshape_wide_pre_existing_j_vs_pandas_pivot_gt(tmp_path):
    rng = np.random.default_rng(11)
    n = 30
    ids = np.repeat(np.arange(n), 4)
    grp = np.repeat(rng.integers(0, 2, n), 4)
    t = np.tile([1970, 1980, 1990, 2000], n)
    lng = pd.DataFrame(
        {
            "id": ids,
            "grp": grp,
            "t": t,
            "z": ids % 2,
            "y": rng.normal(size=n * 4),
            "x": rng.integers(0, 5, n * 4),
        }
    )
    # drop some (i, j) cells so the pivot has missing entries
    lng = lng.drop(index=rng.choice(len(lng), 8, replace=False)).reset_index(drop=True)
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape wide y x, i(id grp) j(t)\n',
        dataframes={"in.dta": lng},
    )
    assert res.unverified_count == 0
    # independent GT: pandas pivot of the existing j variable, one frame per stub
    frames = []
    for stub in ("y", "x"):
        p = lng.pivot(index=["id", "grp"], columns="t", values=stub)
        p.columns = [f"{stub}{v}" for v in p.columns]
        frames.append(p)
    gt = pd.concat(frames, axis=1).reset_index()
    gt = gt.merge(lng[["id", "grp", "z"]].drop_duplicates(), on=["id", "grp"])
    levels = sorted(lng["t"].unique())
    cols = ["id", "grp", "z"] + [f"y{v}" for v in levels] + [f"x{v}" for v in levels]
    gt = gt[cols].sort_values(["id", "grp"]).reset_index(drop=True)
    got = ns["df"].sort_values(["id", "grp"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, gt, check_dtype=False)


def test_reshape_long_grouped_i_vs_pandas_melt_gt(tmp_path):
    rng = np.random.default_rng(12)
    n = 25
    years = list(range(1970, 1975))
    wide = {
        "id": np.arange(n),
        "grp": rng.integers(0, 2, n),
        "z": rng.normal(size=n),
    }
    for t in years:
        wide[f"y{t}"] = rng.normal(size=n)
        wide[f"x{t}"] = rng.normal(size=n)
    wide = pd.DataFrame(wide)
    ns, _, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nreshape long y x, i(id grp) j(year)\n',
        dataframes={"in.dta": wide},
    )
    assert res.unverified_count == 0
    frames = []
    for stub in ("y", "x"):
        cols = [f"{stub}{t}" for t in years]
        m = wide.melt(id_vars=["id", "grp", "z"], value_vars=cols, var_name="__c", value_name=stub)
        m["year"] = m["__c"].str[1:].astype(int)
        frames.append(m.drop(columns="__c"))
    gt = frames[0].merge(frames[1], on=["id", "grp", "z", "year"])
    gt = gt[["id", "grp", "year", "z", "y", "x"]].sort_values(["id", "grp", "year"]).reset_index(drop=True)
    got = ns["df"].sort_values(["id", "grp", "year"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, gt, check_dtype=False)
