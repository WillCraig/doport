import pandas as pd
import pytest

from conftest import exec_do, sample_df


def test_use_save_gen_replace(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "gen z = x * 2 if x > 2\n"
        "replace z = 99 if x == .\n"
        "gen n = _n\n"
        "gen total = _N\n"
        "save \"out.dta\", replace\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert pd.isna(df["z"].iloc[0])  # if-condition not met: missing
    assert df["z"].iloc[2] == 6
    assert df["z"].iloc[6] == 99
    assert list(df["n"]) == list(range(1, 9))
    assert list(df["total"]) == [8] * 8
    saved = pd.read_stata(tmp_path / "out.dta")
    assert "z" in saved.columns


def test_gen_in_range(tmp_path):
    ns, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\ngen first3 = 1 in 1/3\ngen last = 1 in l\n",
        dataframes={"in.dta": sample_df()},
    )
    df = ns["df"]
    assert list(df["first3"].fillna(0).astype(int)) == [1, 1, 1, 0, 0, 0, 0, 0]
    assert df["last"].iloc[-1] == 1


def test_egen_functions(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "egen my = mean(y), by(g)\n"
        "egen rm = rowmean(x y)\n"
        "egen rc = rowcount(x y)\n"
        "egen grp = group(g s)\n"
        "egen tg = tag(g)\n"
        "egen cnt = count(x), by(g)\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert df["my"].iloc[0] == pytest.approx(df.loc[df.g == 1, "y"].mean())
    assert pd.isna(df["rm"].iloc[6]) is False  # y present, x missing -> rowmean over y
    assert df["rm"].iloc[6] == pytest.approx(14.0)
    assert df["rc"].iloc[6] == 1
    assert df["tg"].iloc[0] == 1 and df["tg"].iloc[1] == 0
    assert df["grp"].nunique() == len(df.groupby(["g", "s"]))


def test_drop_keep_rename_sort(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "rename s sector\n"
        "sort x\n"
        "gen pos = _n\n"
        "keep if g == 2\n"
        "drop id\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert "sector" in df and "id" not in df
    assert set(df["g"]) == {2}
    # pos was assigned after `sort x`, so within the kept g==2 rows the
    # positions are the sorted-x ranks 4..8 in ascending order
    assert list(df["pos"]) == [4, 5, 6, 7]


def test_recode_encode_decode_destring(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "label define lab 1 \"Low\" 2 \"High\"\n"
        "recode g (1 = 10) (2 = 20)\n"
        "encode s, gen(sc)\n"
        "gen num = cond(g == 10, 1, 2)\n"
        "label values num lab\n"
        "decode num, gen(numlab)\n"
        "gen xs = string(x)\n"
        "destring xs, gen(xn)\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert set(df["g"]) == {10, 20}
    assert df["sc"].iloc[0] == 1  # "aa" sorts first
    assert df["numlab"].iloc[0] == "Low"
    assert df["xn"].iloc[1] == 2.0
    assert pd.isna(df["xn"].iloc[6])


def test_merge_append(tmp_path):
    other = pd.DataFrame({"id": [1, 2, 3, 9], "w": [10.0, 20, 30, 90]})
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "save \"copy.dta\", replace\n"
        "merge 1:1 id using \"other.dta\", nogenerate\n"
        "gen wr = w\n"
        "keep if id <= 3\n"
        "append using \"copy.dta\"\n"
        "count\n",
        dataframes={"in.dta": sample_df(), "other.dta": other},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert len(df) == 11  # 3 kept + 8 appended


def test_merge_conflict_raises(tmp_path):
    dup = pd.DataFrame({"id": [1, 1], "w": [1.0, 2.0]})
    with pytest.raises(ValueError, match="merge conflict"):
        exec_do(
            tmp_path,
            "use \"in.dta\", clear\nmerge 1:1 id using \"dup.dta\"\n",
            dataframes={"in.dta": sample_df(), "dup.dta": dup},
        )


def test_collapse_reshape_duplicates_preserve(tmp_path):
    wide = pd.DataFrame(
        {
            "id": [1, 1, 2, 2],
            "yr": [2000, 2001, 2000, 2001],
            "val": [5.0, 6, 7, 8],
        }
    )
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\n"
        "reshape wide val, i(id) j(yr)\n"
        "summarize val2000\n"
        "reshape long val, i(id) j(yr)\n"
        "duplicates drop id yr\n"
        "preserve\n"
        "keep if id == 1\n"
        "restore\n"
        "count\n",
        dataframes={"in.dta": wide},
    )
    # reshape wide then long is supported; duplicates drop is a no-op here
    assert res.unverified_count == 0
    assert len(ns["df"]) == 4


def test_collapse_by(tmp_path):
    ns, _, _ = exec_do(
        tmp_path,
        "use \"in.dta\", clear\ncollapse (mean) y (count) x, by(g)\n",
        dataframes={"in.dta": sample_df()},
    )
    df = ns["df"]
    assert list(df["g"]) == [1, 2]
    assert df.loc[df.g == 1, "y"].iloc[0] == pytest.approx(
        sample_df().loc[sample_df().g == 1, "y"].mean()
    )


def test_import_delimited_and_tabulate(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        "clear\n"
        "import delimited \"in.csv\", clear varnames(1) stringcols(s)\n"
        "tabulate g, gen(dum)\n"
        "tabulate g s\n"
        "summarize y\n",
        csvs={"in.csv": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    assert list(df["s"]) == list(sample_df()["s"])
    assert "dum1" in df and "dum2" in df
    assert df["dum1"].sum() == 4


def test_bysort_prefix(tmp_path):
    ns, _, res = exec_do(
        tmp_path,
        "use \"in.dta\", clear\nbysort g: gen seq = _n\negen cumcheck = mean(x), by(g)\n",
        dataframes={"in.dta": sample_df()},
    )
    assert res.unverified_count == 0
    df = ns["df"]
    # bysort leaves data sorted by g; seq runs 1..n within group
    assert list(df["g"]) == sorted(df["g"])
    assert list(df.groupby("g")["seq"].apply(list).explode()) == [1, 2, 3, 4, 1, 2, 3, 4]


def test_set_seed_and_display(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        "set seed 12345\ndisplay \"hello\"\nuse \"in.dta\", clear\ngen r = .\n",
        dataframes={"in.dta": sample_df()},
    )
    assert "hello" in out
    # set seed reseeds numpy; the next np.random.rand() in the session is
    # not observable after exec, so just check no error and _M-free run.
    assert res.unverified_count == 0


def test_wildcard_varlist_from_known_columns(tmp_path):
    frame = sample_df().assign(x1=[1.0, 2, 3, 4, 5, 6, 7, 8], x2=[2.0] * 8)
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nsummarize x*\nforeach v of varlist x* {\n gen `v\'_dbl = `v\' * 2\n}\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    assert "x1" in out and "x2" in out
    df = ns["df"]
    assert list(df["x1_dbl"]) == [2.0, 4, 6, 8, 10, 12, 14, 16]
    assert list(df["x2_dbl"]) == [4.0] * 8


def test_list_basic_if_sepby(tmp_path):
    frame = pd.DataFrame(
        {
            "g": [1, 1, 2, 2],
            "x": [10.0, 20.0, 30.0, float("nan")],
            "s": ["a", "b", "c", "d"],
        }
    )
    ns, out, res = exec_do(
        tmp_path,
        'use "in.dta", clear\nlist g x s, sepby(g)\nlist x if g == 2\n',
        dataframes={"in.dta": frame},
    )
    assert res.unverified_count == 0
    lines = out.splitlines()
    assert lines[0] == "g x s"
    assert "1 10 a" in lines or any(line.startswith("1 10") for line in lines)
    # sepby inserts a blank line between groups
    assert "" in lines
    # if-qualified list shows only group 2 values (30 and missing)
    assert "30" in out
