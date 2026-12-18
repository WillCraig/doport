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
        "coefplot, drop(_cons)\n",
        "coefplot missing_est\n",
        "marginsplot, noci\n",
        "marginsplot i.b\n",
    ],
)
def test_graph_unsupported_forms_unverified(tmp_path, src):
    from doport import translate_text

    res = translate_text('use "d.dta", clear\n' + src)
    assert res.unverified_count >= 1


def _ols_ground_truth(y, X):
    """Independent OLS fit (numpy lstsq) -> (names, params, bse, df_resid)."""
    Xa = np.column_stack([np.ones(len(y)), X])
    n, k = Xa.shape
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    resid = y - Xa @ beta
    sigma2 = float(resid @ resid) / (n - k)
    cov = sigma2 * np.linalg.inv(Xa.T @ Xa)
    return beta, np.sqrt(np.diag(cov)), n - k


def test_coefplot_last_and_stored_estimates_data_and_export(tmp_path):
    from scipy import stats as st

    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "z": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        "y": [2.1, 4.0, 5.8, 8.2, 9.9, 12.1],
    })
    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'reg y x\n'
        'estimates store m1\n'
        'reg y x z\n'
        'estimates store m2\n'
        'coefplot m1 m2, title("ignored display option")\n'
        'graph export "coef.png", replace\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    assert (tmp_path / "coef.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    y = df["y"].to_numpy(dtype=float)
    b1, se1, df1 = _ols_ground_truth(y, df[["x"]].to_numpy(dtype=float))
    b2, se2, df2 = _ols_ground_truth(y, df[["x", "z"]].to_numpy(dtype=float))
    names1 = ["x", "_cons"]
    names2 = ["x", "z", "_cons"]
    all_names = []
    for nm in names1 + names2:
        if nm not in all_names:
            all_names.append(nm)

    ax = ns["_graph_state"]["fig"].axes[0]
    spacing = 0.16
    crit1 = float(st.t.ppf(0.975, df1))
    crit2 = float(st.t.ppf(0.975, df2))
    # Ground-truth beta order is [intercept, x(, z)]; map to Stata param names.
    gt1 = {"_cons": (b1[0], se1[0]), "x": (b1[1], se1[1])}
    gt2 = {"_cons": (b2[0], se2[0]), "x": (b2[1], se2[1]), "z": (b2[2], se2[2])}
    beta1 = np.array([gt1[nm][0] for nm in names1])
    bse1 = np.array([gt1[nm][1] for nm in names1])
    beta2 = np.array([gt2[nm][0] for nm in names2])
    bse2 = np.array([gt2[nm][1] for nm in names2])
    expected = [
        (names1, beta1, bse1, crit1, -spacing / 2),
        (names2, beta2, bse2, crit2, spacing / 2),
    ]
    assert len(ax.lines) >= 3  # two model marker lines + axvline(0)
    for mi, (names, beta, bse, crit, offset) in enumerate(expected):
        line = ax.lines[mi]
        np.testing.assert_allclose(line.get_xdata(), beta)
        exp_y = [all_names.index(nm) + offset for nm in names]
        np.testing.assert_allclose(line.get_ydata(), exp_y)
        segs = ax.collections[mi].get_segments()
        assert len(segs) == len(names)
        for si, nm in enumerate(names):
            lo, hi = beta[si] - crit * bse[si], beta[si] + crit * bse[si]
            np.testing.assert_allclose(segs[si][0], [lo, exp_y[si]])
            np.testing.assert_allclose(segs[si][1], [hi, exp_y[si]])
    assert [t.get_text() for t in ax.get_yticklabels()] == all_names

    # Bare coefplot plots the last (restored/estimated) model's coefficients.
    ns_last, _, res_last = _run_dir(
        tmp_path,
        "last",
        'use "d.dta", clear\n'
        'reg y x\n'
        'coefplot\n',
        dataframes={"d.dta": df},
    )
    assert res_last.unverified_count == 0
    ax_last = ns_last["_graph_state"]["fig"].axes[0]
    np.testing.assert_allclose(ax_last.lines[0].get_xdata(), beta1)
    np.testing.assert_allclose(ax_last.lines[0].get_ydata(), [0.0, 1.0])


def test_marginsplot_categorical_margins_data(tmp_path):
    from scipy.special import expit
    import statsmodels.api as sm

    rng = np.random.default_rng(11)
    n = 120
    b = rng.integers(1, 4, n).astype(float)
    x = rng.normal(size=n)
    eta = -0.8 + (b == 2) * 0.7 - (b == 3) * 0.5 + 0.6 * x
    y = rng.binomial(1, expit(eta))
    df = pd.DataFrame({"y": y.astype(float), "b": b, "x": x})

    ns, out, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'logit y i.b x\n'
        'margins i.b\n'
        'marginsplot\n'
        'graph export "margins.png", replace\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    assert (tmp_path / "margins.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    X = np.column_stack([
        np.ones(n),
        (df["b"].to_numpy() == 2).astype(float),
        (df["b"].to_numpy() == 3).astype(float),
        df["x"].to_numpy(dtype=float),
    ])
    fit = sm.Logit(df["y"].to_numpy(dtype=float), X).fit(disp=0)
    beta = fit.params
    V = fit.cov_params()
    ests, ses = [], []
    for lev in (1, 2, 3):
        Xl = X.copy()
        Xl[:, 1] = 1.0 if lev == 2 else 0.0
        Xl[:, 2] = 1.0 if lev == 3 else 0.0
        p = expit(Xl @ beta)
        est = float(p.mean())
        g = (p * (1 - p))[:, None] * Xl
        grad = g.mean(axis=0)
        se = float(np.sqrt(grad @ V @ grad))
        ests.append(est)
        ses.append(se)

    ax = ns["_graph_state"]["fig"].axes[0]
    line = ax.lines[0]
    np.testing.assert_allclose(line.get_ydata(), ests, rtol=1e-5)
    np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0, 2.0])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "3"]
    segs = ax.collections[0].get_segments()
    assert len(segs) == 3
    crit = 1.959963984540054
    for i, (est, se) in enumerate(zip(ests, ses)):
        np.testing.assert_allclose(segs[i][0], [float(i), est - crit * se], rtol=1e-5)
        np.testing.assert_allclose(segs[i][1], [float(i), est + crit * se], rtol=1e-5)


def test_marginsplot_over_series_and_dydx_single_point(tmp_path):
    from scipy.special import expit
    import statsmodels.api as sm

    rng = np.random.default_rng(23)
    n = 160
    b = rng.integers(1, 4, n).astype(float)
    g = rng.integers(0, 2, n).astype(float)
    x = rng.normal(size=n)
    eta = -0.5 + (b == 2) * 0.6 - (b == 3) * 0.4 + 0.5 * g + 0.4 * x
    y = rng.binomial(1, expit(eta))
    df = pd.DataFrame({"y": y.astype(float), "b": b, "g": g, "x": x})

    ns, _, res = exec_do(
        tmp_path,
        'use "d.dta", clear\n'
        'logit y i.b g x\n'
        'margins i.b, over(g)\n'
        'marginsplot\n',
        dataframes={"d.dta": df},
    )
    assert res.unverified_count == 0
    X = np.column_stack([
        np.ones(n),
        (df["b"].to_numpy() == 2).astype(float),
        (df["b"].to_numpy() == 3).astype(float),
        df["g"].to_numpy(dtype=float),
        df["x"].to_numpy(dtype=float),
    ])
    fit = sm.Logit(df["y"].to_numpy(dtype=float), X).fit(disp=0)
    beta = fit.params
    ax = ns["_graph_state"]["fig"].axes[0]
    assert len(ax.lines) == 2
    for gi, gval in enumerate((0.0, 1.0)):
        mask = df["g"].to_numpy() == gval
        exp = []
        for lev in (1, 2, 3):
            Xl = X[mask].copy()
            Xl[:, 1] = 1.0 if lev == 2 else 0.0
            Xl[:, 2] = 1.0 if lev == 3 else 0.0
            exp.append(float(expit(Xl @ beta).mean()))
        np.testing.assert_allclose(ax.lines[gi].get_ydata(), exp, rtol=1e-5)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.0, 1.0, 2.0])

    ns_d, _, res_d = _run_dir(
        tmp_path,
        "dydx",
        'use "d.dta", clear\n'
        'reg y x g\n'
        'margins, dydx(x)\n'
        'marginsplot\n',
        dataframes={"d.dta": df},
    )
    assert res_d.unverified_count == 0
    beta, bse, dfr = _ols_ground_truth(
        df["y"].to_numpy(dtype=float), df[["x", "g"]].to_numpy(dtype=float)
    )
    ax_d = ns_d["_graph_state"]["fig"].axes[0]
    np.testing.assert_allclose(ax_d.lines[0].get_ydata(), [beta[1]], rtol=1e-5)
    np.testing.assert_allclose(ax_d.lines[0].get_xdata(), [0.0])
    crit = 1.959963984540054
    seg = ax_d.collections[0].get_segments()[0]
    np.testing.assert_allclose(seg[0][1], beta[1] - crit * bse[1], rtol=1e-5)
    np.testing.assert_allclose(seg[1][1], beta[1] + crit * bse[1], rtol=1e-5)
