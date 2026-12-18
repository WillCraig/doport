"""Graph subset: twoway scatter/line/connected/bar, histogram, graph export.

Tests assert on the data handed to matplotlib artists (offsets, line x/y,
bar geometry, histogram bar edges/heights) against independently computed
expected values from pandas/numpy, plus that export files are written.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import exec_do


def _base_df():
    return pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0],
            "g": [1, 2, 1, 2, 1],
            "w": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )


def _run_dir(tmp_path, name, src, dataframes=None):
    d = tmp_path / name
    d.mkdir()
    return exec_do(d, src, dataframes=dataframes)


def test_twoway_scatter_if_in_and_missing_values(tmp_path):
    df = _base_df()
    df.loc[2, "y"] = np.nan  # (x=3, y=.) is dropped
    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'graph twoway scatter y x if g == 1, title("ignored display option")\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    fig = ns["_graph_state"]["fig"]
    ax = fig.axes[0]
    offsets = ax.collections[0].get_offsets()
    expected = df[(df["g"] == 1) & df["x"].notna() & df["y"].notna()]
    np.testing.assert_allclose(offsets[:, 0], expected["x"].to_numpy())
    np.testing.assert_allclose(offsets[:, 1], expected["y"].to_numpy())

    ns2, _, res2 = _run_dir(
        tmp_path,
        "in",
        'use "d.dta", clear\n'
        'scatter y x in 2/4\n',
        dataframes={"d.dta": _base_df()},
    )
    assert res2.unverified_count == 0
    offsets2 = ns2["_graph_state"]["fig"].axes[0].collections[0].get_offsets()
    expected_in = _base_df().iloc[1:4]
    np.testing.assert_allclose(offsets2[:, 0], expected_in["x"].to_numpy())
    np.testing.assert_allclose(offsets2[:, 1], expected_in["y"].to_numpy())


def test_twoway_line_sort_missing_and_connected(tmp_path):
    df = pd.DataFrame({"x": [3.0, 1.0, 4.0, 2.0, 5.0, 6.0],
                       "y": [30.0, 10.0, np.nan, 20.0, 50.0, 60.0]})

    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'twoway line y x, sort\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    line = ns["_graph_state"]["fig"].axes[0].lines[0]
    valid = df.dropna(subset=["x", "y"]).sort_values("x", kind="mergesort")
    np.testing.assert_allclose(line.get_xdata(), valid["x"].to_numpy())
    np.testing.assert_allclose(line.get_ydata(), valid["y"].to_numpy())

    # Default cmissing(y): missing rows are ignored, preserving dataset order.
    ns_ord, _, _ = _run_dir(
        tmp_path,
        "order",
        'use "d.dta", clear\n'
        'line y x\n',
        dataframes={"d.dta": df},
    )
    line_ord = ns_ord["_graph_state"]["fig"].axes[0].lines[0]
    valid_orig = df.dropna(subset=["x", "y"])
    np.testing.assert_allclose(line_ord.get_xdata(), valid_orig["x"].to_numpy())
    np.testing.assert_allclose(line_ord.get_ydata(), valid_orig["y"].to_numpy())

    # cmissing(n): keep missing positions as breaks (NaN) when sorted.
    ns_n, _, res_n = _run_dir(
        tmp_path,
        "cmissing_n",
        'use "d.dta", clear\n'
        'twoway connected y x, sort cmissing(n)\n',
        dataframes={"d.dta": df},
    )
    assert res_n.unverified_count == 0
    conn = ns_n["_graph_state"]["fig"].axes[0].lines[0]
    sorted_df = df.sort_values("x", kind="mergesort")
    np.testing.assert_allclose(conn.get_xdata(), sorted_df["x"].to_numpy())
    ygot = np.asarray(conn.get_ydata(), dtype=float)
    yexp = sorted_df["y"].to_numpy(dtype=float)
    assert np.array_equal(np.isnan(ygot), np.isnan(yexp))
    np.testing.assert_allclose(ygot[~np.isnan(ygot)], yexp[~np.isnan(yexp)])
    assert conn.get_marker() not in (None, "None", "")


def test_twoway_bar_base_barwidth_baroffset_horizontal(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [5.0, 8.0, 6.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'twoway bar y x\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    patches = ns["_graph_state"]["fig"].axes[0].patches
    # All positive: default base is the y value closest to 0 (the minimum, 5).
    assert [p.get_height() for p in patches] == pytest.approx([0.0, 3.0, 1.0])
    assert [p.get_y() for p in patches] == pytest.approx([5.0, 5.0, 5.0])
    assert [p.get_x() for p in patches] == pytest.approx([0.5, 1.5, 2.5])
    assert [p.get_width() for p in patches] == pytest.approx([1.0, 1.0, 1.0])

    dfh = pd.DataFrame({"x": [0.0, 2.0, 4.0], "y": [10.0, 20.0, 15.0]})
    ns2, _, res2 = _run_dir(
        tmp_path,
        "horiz",
        'use "d.dta", clear\n'
        'twoway bar y x, base(5) barwidth(0.8) baroffset(0.5) horizontal\n',
        dataframes={"d.dta": dfh},
    )
    assert res2.unverified_count == 0
    patches2 = ns2["_graph_state"]["fig"].axes[0].patches
    # Horizontal: x positions are yvar-base, y positions xvar+offset*width.
    assert [p.get_x() for p in patches2] == pytest.approx([5.0, 5.0, 5.0])
    assert [p.get_width() for p in patches2] == pytest.approx([5.0, 15.0, 10.0])
    assert [p.get_y() for p in patches2] == pytest.approx([0.0, 2.0, 4.0])
    assert [p.get_height() for p in patches2] == pytest.approx([0.8, 0.8, 0.8])


def test_histogram_default_density_and_scales(tmp_path):
    df = pd.DataFrame({"x": np.arange(1.0, 11.0)})
    # N=10 -> min(sqrt(10), 10*log10(10)) truncated = 3 bins.
    edges = np.array([1.0, 4.0, 7.0, 10.0])
    counts, _ = np.histogram(df["x"].to_numpy(), bins=edges)
    width = (10.0 - 1.0) / 3.0
    expected_heights = counts / (len(df) * width)

    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'histogram x\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    patches = ns["_graph_state"]["fig"].axes[0].patches
    assert len(patches) == 3
    assert [p.get_x() for p in patches] == pytest.approx(edges[:-1])
    assert [p.get_width() for p in patches] == pytest.approx([width] * 3)
    assert [p.get_height() for p in patches] == pytest.approx(expected_heights)

    scales = {
        "frequency": counts.astype(float),
        "fraction": counts / len(df),
        "percent": 100.0 * counts / len(df),
        "density": expected_heights,
    }
    for scale, heights in scales.items():
        ns_s, _, res_s = _run_dir(
            tmp_path,
            scale,
            f'use "d.dta", clear\nhistogram x, {scale}\n',
            dataframes={"d.dta": df},
        )
        assert res_s.unverified_count == 0
        ps = ns_s["_graph_state"]["fig"].axes[0].patches
        assert [p.get_height() for p in ps] == pytest.approx(heights)


def test_histogram_bins_width_start_if_and_alias(tmp_path):
    df = pd.DataFrame({"x": np.arange(1.0, 11.0)})

    ns, _, res = _run_dir(
        tmp_path,
        "bins",
        'use "d.dta", clear\n'
        'hist x, bins(4) freq\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    edges = np.linspace(1.0, 10.0, 5)
    counts, _ = np.histogram(df["x"].to_numpy(), bins=edges)
    patches = ns["_graph_state"]["fig"].axes[0].patches
    assert [p.get_x() for p in patches] == pytest.approx(edges[:-1])
    assert [p.get_width() for p in patches] == pytest.approx(np.diff(edges))
    assert [p.get_height() for p in patches] == pytest.approx(counts)

    ns2, _, res2 = _run_dir(
        tmp_path,
        "width",
        'use "d.dta", clear\n'
        'histogram x, width(4) start(1) frequency\n',
        dataframes={"d.dta": df},
    )
    assert res2.unverified_count == 0
    # width(4) from start(1): ceil((10-1)/4)=3 bins, edges 1,5,9,13.
    edges_w = np.array([1.0, 5.0, 9.0, 13.0])
    counts_w, _ = np.histogram(df["x"].to_numpy(), bins=edges_w)
    ps2 = ns2["_graph_state"]["fig"].axes[0].patches
    assert [p.get_x() for p in ps2] == pytest.approx(edges_w[:-1])
    assert [p.get_height() for p in ps2] == pytest.approx(counts_w)

    df_s = pd.DataFrame({"x": [2.0, 3.0, 4.0, 5.0]})
    ns3, _, res3 = _run_dir(
        tmp_path,
        "start",
        'use "d.dta", clear\n'
        'histogram x if x <= 4, bins(2) start(0) frequency\n',
        dataframes={"d.dta": df_s},
    )
    assert res3.unverified_count == 0
    # start(0) to max(4) over 2 bins: edges 0,2,4; if x<=4 keeps 2,3,4.
    edges_s = np.array([0.0, 2.0, 4.0])
    counts_s, _ = np.histogram(np.array([2.0, 3.0, 4.0]), bins=edges_s)
    ps3 = ns3["_graph_state"]["fig"].axes[0].patches
    assert [p.get_x() for p in ps3] == pytest.approx(edges_s[:-1])
    assert [p.get_height() for p in ps3] == pytest.approx(counts_s)


def test_graph_export_files_and_replace(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 3.0]})
    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'twoway scatter y x\n'
        'graph export "scatter.png", replace\n'
        'graph export "scatter.pdf", replace\n'
        'graph export "scatter.svg", replace\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    png = (tmp_path / "scatter.png").read_bytes()
    pdf = (tmp_path / "scatter.pdf").read_bytes()
    svg = (tmp_path / "scatter.svg").read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 500
    assert pdf.startswith(b"%PDF") and len(pdf) > 500
    assert b"<svg" in svg and len(svg) > 500

    offsets = ns["_graph_state"]["fig"].axes[0].collections[0].get_offsets()
    np.testing.assert_allclose(offsets[:, 0], df["x"].to_numpy())
    np.testing.assert_allclose(offsets[:, 1], df["y"].to_numpy())

    with pytest.raises(FileExistsError, match="already exists"):
        exec_do(
            tmp_path,
            'use "d.dta", clear\n'
            'twoway scatter y x\n'
            'graph export "scatter.png"\n',
            dataframes={"d.dta": df},
        )

    with pytest.raises(RuntimeError, match="no graph"):
        exec_do(tmp_path, 'graph export "none.png", replace\n')


@pytest.mark.parametrize(
    "src",
    [
        "twoway lfit y x\n",
        "twoway scatter y x || line y x\n",
        "twoway scatter y x, by(g)\n",
        "twoway scatter y x [aweight=w]\n",
        "twoway line y x, sort(x)\n",
        "twoway line y x, cmissing(z)\n",
        "twoway bar y x, vertical horizontal\n",
        "histogram x, discrete\n",
        "histogram x, normal\n",
        "histogram x, bins(4) width(1)\n",
        "histogram x, density frequency\n",
        "histogram x, gap(20)\n",
        "histogram x [fweight=w]\n",
        "graph bar (mean) y, over(x)\n",
        'graph export "fig.gif", replace\n',
        'graph save "fig.gph", replace\n',
    ],
)
def test_graph_unsupported_forms_unverified(tmp_path, src):
    from doport import translate_text

    res = translate_text('use "d.dta", clear\n' + src)
    assert res.unverified_count >= 1
