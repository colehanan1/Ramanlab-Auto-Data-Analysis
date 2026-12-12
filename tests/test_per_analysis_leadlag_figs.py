"""M: figure rules (spec §18) and the simulation-gate guard on plot."""
from __future__ import annotations

import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import _leadlag_fixtures as fx  # noqa: E402
from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style as fst  # noqa: E402
from per_analysis import leadlag_sim as sim  # noqa: E402
from scripts.analysis import per_leadlag as pl  # noqa: E402
from scripts.analysis import per_leadlag_figs as figs  # noqa: E402


SENSITIVITY = {"pass": False, "n_reps": 100, "recovery_csv": "M_sim_recovery_stored_abd_speed.csv",
               "statistics": {"A_median": dict(max_abs_bias=0.03, bias_range=[-0.03, -0.01], pooled_coverage=0.99),
                              "B_trial_median": dict(max_abs_bias=0.15, bias_range=[-0.15, -0.11],
                                                     pooled_coverage=0.93),
                              "B_coupling_peak": dict(max_abs_bias=0.39, bias_range=[-0.39, -0.14],
                                                      pooled_coverage=0.95)}}
for _st, _v in SENSITIVITY["statistics"].items():
    _v["pass"] = _st != "B_coupling_peak"


def _fake_gate(root, passed=True, sensitivity=None):
    rows = [dict(statistic=s, true_lag=L, estimate=L, ci_lo=L - 0.5, ci_hi=L + 0.5)
            for s in sim.GATED for L in sim.SHIFTS for _ in range(5)]
    tab, gate = sim.evaluate_gate(pd.DataFrame(rows))
    out = root / "M_lead_lag"
    tab.to_csv(out / "M_sim_recovery.csv", index=False)
    gate.update(n_reps=5, shifts=list(sim.SHIFTS), noise={"phi": 0.5, "sigma": 0.01},
                scale_eu_per_deg=0.03, n_pool_flies=40, n_pool_trials=160, commit="test",
                replicate_version=sim.REPLICATE_VERSION, n_flies_rep=20, max_trials_per_fly=sim.MAX_TRIALS_PER_FLY,
                gating=True, b_abd_speed="matched", deviation=pl.B_DEVIATION, sensitivity_stored_abd_speed=sensitivity,
                pool_cohorts=list(pl.SIM_POOL_COHORTS), b_segment_s=[-10.0, 10.0])
    gate["pass"] = bool(passed)
    (out / "M_sim_gate.json").write_text(json.dumps(gate))


@pytest.fixture(scope="module")
def analyzed(tmp_path_factory):
    root = tmp_path_factory.mktemp("m_figs")
    mp = pytest.MonkeyPatch()
    fx.build_and_analyze(root, mp, with_3oct=True, extra_odor=True, n_flies_3oct=3)   # every 3Oct cell underpowered
    _fake_gate(root)
    yield root
    mp.undo()


def _text(fig):
    fig.draw_without_rendering()                                   # fills tick labels set by formatters
    return " | ".join(" ".join(t.get_text().split()) for t in fig.findobj(Text) if t.get_visible())


def _colors(fig):
    cs = []
    for ax in fig.axes:
        for ln in ax.lines:
            cs += [ln.get_color(), ln.get_markerfacecolor(), ln.get_markeredgecolor()]
        for c in ax.collections:
            cs += list(c.get_facecolors()) + list(c.get_edgecolors())
        cs += [x for pa in ax.patches for x in (pa.get_facecolor(), pa.get_edgecolor())]
    return {to_hex(c) for c in cs if not (isinstance(c, str) and c == "none")}


def _check_rules(fig):
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert texts and min(t.get_fontsize() for t in texts) >= 9
    head = " ".join(t.get_text() for t in fig.texts)
    assert "flies" in head or "replicates" in head
    boxes = [tuple(np.round(ax.get_position().bounds, 4)) for ax in fig.axes if ax.get_visible()]
    assert len(boxes) == len(set(boxes)), "twin axes are not allowed in M"
    for ax in fig.axes:
        ss = ax.get_subplotspec()
        if not (ax.get_visible() and ax.has_data()) or ss is None:
            continue
        if ss.is_last_row():
            assert ax.get_xlabel().strip()
        if ss.is_first_col():
            assert ax.get_ylabel().strip()


@pytest.mark.parametrize("height", [6.0, 14.0, 26.0])
def test_header_subtitle_sits_above_the_axes_on_tall_figures(height):
    fig = plt.figure(figsize=(12, height))
    top = figs._header(fig, "Title", "n = 1 flies " + "word " * 60, height)
    sub = fig.texts[-1]
    assert sub.get_position()[1] * height > top * height + 0.3       # subtitle starts above the axes area
    ax = fig.add_axes([0.1, 0.1, 0.8, top - 0.1 - 0.02 / height])
    ax.set_title("panel title", pad=8)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert ax.title.get_window_extent(rend).y1 < sub.get_window_extent(rend).y0
    plt.close(fig)


@pytest.mark.parametrize("fig_id", list(figs.FIGURES))
def test_every_figure_follows_the_rules(analyzed, fig_id):
    fig = figs.make(fig_id, pl.plot_inputs(pl.paths(analyzed), [fig_id]))
    _check_rules(fig)
    plt.close(fig)


def test_m1_keeps_reference_labels_off_the_data_and_names_sample_and_filter(tmp_path):
    """§18: the coverage panel's reference lines are named in its legend, not as text over the markers; the
    subtitle gives each replicate's sample and estimator B's one speed filter (Task 10)."""
    (tmp_path / "M_lead_lag").mkdir()
    _fake_gate(tmp_path)
    fig = figs.make("M1", pl.plot_inputs(pl.paths(tmp_path), ["M1"]))
    cov = next(ax for ax in fig.axes if "coverage" in ax.get_title())
    assert not [t for t in cov.texts if t.get_visible() and t.get_text().strip()]
    labels = " | ".join(t.get_text() for t in cov.get_legend().get_texts())
    assert "gate 0.90" in labels and "nominal 0.95" in labels
    head = " ".join(" ".join(t.get_text() for t in fig.texts).split())
    assert "20 flies" in head and "9 trials" in head and "0.1 s median" in head
    plt.close(fig)


def test_m1_reports_the_spec_abd_speed_sensitivity_below_the_panels(tmp_path):
    """Coordinator ruling: the gate with the spec's abd_speed is a sensitivity row that M1 states, not gates."""
    (tmp_path / "M_lead_lag").mkdir()
    _fake_gate(tmp_path, sensitivity=SENSITIVITY)
    fig = figs.make("M1", pl.plot_inputs(pl.paths(tmp_path), ["M1"]))
    _check_rules(fig)
    note = " ".join(" ".join(t.get_text() for t in fig.texts).split())
    assert "Sensitivity, not gated" in note and "abd_speed" in note and "section 10" in note
    assert "−0.39 to −0.14" in note and "would fail" in note and "M_sim_recovery_stored_abd_speed.csv" in note
    fig.draw_without_rendering()
    panels_bottom = min(ax.get_tightbbox().y0 for ax in fig.axes)
    note_box = next(t for t in fig.texts if "Sensitivity, not gated" in t.get_text()).get_window_extent()
    assert note_box.y1 <= panels_bottom                                     # below the axes, never over data
    plt.close(fig)
    _fake_gate(tmp_path)
    fig = figs.make("M1", pl.plot_inputs(pl.paths(tmp_path), ["M1"]))
    assert "Sensitivity, not gated" not in " ".join(t.get_text() for t in fig.texts)
    plt.close(fig)


def test_group_colors_come_from_fig_style():
    assert set(figs.GROUP_KEY.values()) <= set(fst.GROUP)
    assert figs.set_color("odor10sp") == figs.set_color("odor10sp_control") == fst.GROUP[figs.GROUP_KEY["starved"]]
    assert {figs.set_color(s) for s in pl.SENS_SETS} == {fst.GROUP[figs.GROUP_KEY["unstarved"]]}   # D1
    assert figs.set_color("3oct_july") == fst.GROUP[figs.GROUP_KEY["3oct"]]


@pytest.mark.parametrize("fig_id", ["M2", "M3", "M4", "M5"])
def test_underpowered_cells_drawn_grey_and_labelled(analyzed, fig_id):          # Review Focus 3
    inputs = pl.plot_inputs(pl.paths(analyzed), [fig_id])
    if fig_id == "M4":                                                            # trial counts
        r = inputs["pooled"].query("set == '3oct_july' and segment == 'span'").iloc[0]
        want = {f"underpowered (n = {r.n_trials} trials, {r.n_flies} flies)"}
    else:                                                                         # the table's own verdicts
        key, q = {"M2": ("primary", "set == '3oct_july'"), "M3": ("conditions", "set == '3oct_july'"),
                  "M5": ("peaks", "set == '3oct_july' and segment == 'span' and statistic == 'trial_peak_median'")}[fig_id]
        want = set(inputs[key].query(q).verdict)
    assert want and all(w.startswith("underpowered") for w in want)
    fig = figs.make(fig_id, inputs)
    text = _text(fig)
    assert all(w in text for w in want), want
    assert to_hex(fst.GROUP["3oct_july"]) not in _colors(fig)                     # grey, never the set colour
    plt.close(fig)


@pytest.mark.parametrize("fig_id", ["M2", "M3", "M4", "M5", "M6"])
def test_three_sensitivity_sets_are_labelled(analyzed, fig_id):                  # D1
    fig = figs.make(fig_id, pl.plot_inputs(pl.paths(analyzed), [fig_id]))
    text = _text(fig)
    assert all(lab in text for lab in cd.SENSITIVITY_SET_LABELS.values()), fig_id
    if fig_id == "M2":
        assert "starved, after training vs unstarved, naive" in text
    plt.close(fig)


def test_plot_refuses_real_figures_without_a_passing_gate(analyzed, tmp_path):
    root = tmp_path / "r"
    shutil.copytree(analyzed, root)
    out = root / "M_lead_lag"
    pngs = lambda: {p.name for p in out.glob("M[0-6]_*.png")}           # noqa: E731
    (out / "M_sim_gate.json").unlink()
    assert pl.main(["plot", "--root", str(root)]) == 2 and pngs() == {figs.FIGURES["M1"]}
    _fake_gate(root, passed=False)
    assert pl.main(["plot", "--root", str(root)]) == 2
    assert pl.main(["plot", "--root", str(root), "--only", "M1"]) == 0
    _fake_gate(root, passed=True)
    assert pl.main(["plot", "--root", str(root)]) == 0 and pngs() == set(figs.FIGURES.values())


def test_m1_key_sits_below_the_panels_and_the_subtitle_names_pool_and_window(tmp_path):
    """§18 (Task 10): the recovery panels' key ran into the x = 0 line; it is one figure legend below the panels,
    above the sensitivity note.  The subtitle names the pool's trials and estimator B's window (data rules)."""
    (tmp_path / "M_lead_lag").mkdir()
    _fake_gate(tmp_path, sensitivity=SENSITIVITY)
    fig = figs.make("M1", pl.plot_inputs(pl.paths(tmp_path), ["M1"]))
    fig.draw_without_rendering()
    rec_axes = [ax for ax in fig.axes if ax.get_title() in figs.STAT_TITLE.values()]
    assert len(rec_axes) == 3 and not [t for ax in rec_axes for t in ax.texts if t.get_text().strip()]
    assert len(fig.legends) == 1
    labels = " | ".join(t.get_text() for t in fig.legends[0].get_texts())
    assert "identity" in labels and "±0.25 frame" in labels and "SD over replicates" in labels
    key = fig.legends[0].get_window_extent()
    assert key.y1 <= min(ax.get_tightbbox().y0 for ax in fig.axes)
    assert next(t for t in fig.texts if "Sensitivity, not gated" in t.get_text()).get_window_extent().y1 <= key.y0
    head = " ".join(" ".join(t.get_text() for t in fig.texts).split())
    assert "Odor10sP T + C testing and Sensitivity pre- and post-exposure trials" in head
    assert "B: −10..+10 s" in head
    plt.close(fig)


def test_m6_key_explains_the_band_and_missing_markers(analyzed):
    fig = figs.make("M6", pl.plot_inputs(pl.paths(analyzed), ["M6"]))
    text = _text(fig)
    assert "simultaneous within resolution" in text and "no marker = underpowered" in text
    plt.close(fig)


# ------------------------------------------------------------------ Analyses review round 2
def _reference_lines(ax):
    """Vertical/horizontal straight reference lines and the +-50 ms band of one axes, as pixel boxes."""
    boxes = []
    for ln in ax.lines:
        x, y = (np.asarray(v, float) for v in ln.get_data())
        if len(x) == 2 and (x[0] == x[1] or y[0] == y[1]):
            boxes.append(ln.get_window_extent())
    for pa in ax.patches:
        if hasattr(pa, "get_width") and abs(pa.get_width() - 2 * figs.RES_MS) < 1e-9:
            boxes.append(pa.get_window_extent())
    return boxes


def _crossing_texts(fig):
    """Texts drawn inside an axes that touch a reference line or the +-50 ms band and are not boxed labels."""
    fig.draw_without_rendering()
    rend = fig.canvas.get_renderer()
    bad = []
    for ax in fig.axes:
        refs = _reference_lines(ax)
        for t in ax.texts:
            if not (t.get_visible() and t.get_text().strip()):
                continue
            bb = t.get_window_extent(rend)
            if bb.x1 < ax.bbox.x0 or bb.x0 > ax.bbox.x1:
                continue                                                      # beside the axes, not over it
            if t.get_gid() == figs.UNDER_GID and t.get_bbox_patch() is not None:
                continue                                                      # boxed label on a no-data cell
            if any(bb.x0 < r.x1 and bb.x1 > r.x0 and bb.y0 < r.y1 and bb.y1 > r.y0 for r in refs):
                bad.append(" ".join(t.get_text().split()))
    return bad


@pytest.mark.parametrize("fig_id", ["M2", "M3", "M4", "M5"])
def test_no_text_sits_on_a_reference_line_or_the_band(analyzed, fig_id):          # §18.5, round 2 item 6
    fig = figs.make(fig_id, pl.plot_inputs(pl.paths(analyzed), [fig_id]))
    assert not _crossing_texts(fig)
    plt.close(fig)


def test_underpowered_labels_carry_a_white_box(analyzed):
    for fig_id in ("M2", "M3", "M4", "M5"):
        fig = figs.make(fig_id, pl.plot_inputs(pl.paths(analyzed), [fig_id]))
        fig.draw_without_rendering()
        labels = [t for ax in fig.axes for t in ax.texts if t.get_text().startswith("underpowered")
                  and ax.bbox.x0 <= t.get_window_extent().x0 <= ax.bbox.x1]          # not the verdict beside a row
        assert labels and all(t.get_gid() == figs.UNDER_GID and t.get_bbox_patch() is not None for t in labels), fig_id
        plt.close(fig)


def test_m2_sets_each_median_beside_its_jitter_null_and_names_the_tests(analyzed):   # round 2 items 1, 7
    inputs = pl.plot_inputs(pl.paths(analyzed), ["M2"])
    fig = figs.make("M2", inputs)
    text = _text(fig)
    jit = inputs["jitter"].query("tested").dropna(subset=["null_median_lo_ms", "null_median_hi_ms"])  # r3: floor
    assert len(jit)
    for r in jit.itertuples():
        assert f"[{r.null_median_lo_ms:+.0f}, {r.null_median_hi_ms:+.0f}] ms" in text
    assert "the median is inside" in text or "the median is outside" in text
    n_gt, n_j = len(inputs["group_tests"]), len(inputs["jitter"])
    assert f"p (Holm) across the {n_gt} rows of M_group_tests.csv" in text
    assert f"across the {n_j} rows of M_jitter_null.csv" in text
    assert "label permutation on ranks" in text and "odor-adjusted" in text
    assert "interval-jitter null" in text and "Does the abdomen start moving" not in text
    plt.close(fig)


def test_m4_legend_explains_the_peak_triangle_and_the_cluster_bar(analyzed):
    fig = figs.make("M4", pl.plot_inputs(pl.paths(analyzed), ["M4"]))
    leg = fig.legends[0]
    labels = " | ".join(t.get_text() for t in leg.get_texts())
    assert "triangle" in labels and "95 % CI" in labels and "cluster" in labels
    assert any(h.get_marker() == "^" for h in leg.legend_handles)
    plt.close(fig)


def test_m6_states_n_in_every_panel(analyzed):                                   # §4.1 / §18.1, round 2 item 5
    inputs = pl.plot_inputs(pl.paths(analyzed), ["M6"])
    vs = inputs["vs"]
    fig = figs.make("M6", inputs)
    fig.draw_without_rendering()
    labels = [ax.get_xlabel() for ax in fig.axes if ax.get_xlabel() and ax.get_xlabel().startswith("lag (ms)")]
    assert len(labels) == 2 * len(figs._panel_groups(vs))
    for lab in labels:
        assert "trials" in lab and "flies" in lab and lab.count("M:") == 1
    assert sum("G2:" in lab for lab in labels) == len(labels) // 2             # the (b) row only
    c3 = vs[vs.source.str.startswith("C3")]
    ticks = " | ".join(t.get_text() for ax in fig.axes for t in ax.get_yticklabels())
    for r in c3.itertuples():
        assert f"C3 {int(r.n)} events / {int(r.n_flies)} flies" in ticks, r
    plt.close(fig)


# ------------------------------------------------------------------ Analyses review round 3
SHARE = "share of PER events with an abdomen onset within 100 ms"


def test_m2_share_line_names_its_own_denominator(analyzed):                        # Analyses r3 item 1
    inputs = pl.plot_inputs(pl.paths(analyzed), ["M2"])
    fig = figs.make("M2", inputs)
    text = _text(fig)
    assert "pairs within 100 ms" not in text
    jit = inputs["jitter"].query("tested")
    assert len(jit)
    for r in jit.itertuples():                       # the share's n is the jitter cell's PER events, not the pairs
        assert (f"{SHARE}: {100 * r.obs_sync:.0f} % of {r.n_events} PER events ({r.n_flies} flies) vs null "
                f"{100 * r.null_sync_mean:.0f} %") in text, (r.set, r.kind)
    for r in inputs["primary"].query("not underpowered").itertuples():
        assert f"{r.n} paired events, {r.n_flies} flies" in text, (r.set, r.kind)
    plt.close(fig)


def test_m2_rows_without_a_median_keep_their_share_test(analyzed):                  # Analyses r3 item 1
    """A row whose pairs are below the floor (no median, no jitter-null median range) but whose PER events
    are not still prints its share test, with its own n, and never a NaN."""
    import re
    inputs = pl.plot_inputs(pl.paths(analyzed), ["M2"])
    prim, jit = inputs["primary"].copy(), inputs["jitter"].copy()
    cell = (prim.set == "odor10sp_control") & (prim.kind == "extension")
    jcell = (jit.set == "odor10sp_control") & (jit.kind == "extension")
    assert bool(jit.loc[jcell, "tested"].iloc[0])
    prim.loc[cell, "underpowered"] = True
    prim.loc[cell, "verdict"] = "underpowered (n = 8 events, 4 flies)"
    prim.loc[cell, ["median_ms", "ci_lo_ms", "ci_hi_ms"]] = np.nan
    jit.loc[jcell, ["n_pairs", "n_pair_flies"]] = [8, 4]
    jit.loc[jcell, ["obs_median_ms", "null_median_lo_ms", "null_median_hi_ms"]] = np.nan
    fig = figs.make("M2", dict(inputs, primary=prim, jitter=jit))
    text = _text(fig)
    r = jit[jcell].iloc[0]
    assert "underpowered (n = 8 events, 4 flies)" in text
    assert f"{SHARE}: {100 * r.obs_sync:.0f} % of {r.n_events} PER events ({r.n_flies} flies)" in text
    assert not re.search(r"\bnan\b", text, flags=re.IGNORECASE)
    plt.close(fig)


def test_m3_names_each_block_span_and_spells_out_the_windows(analyzed):            # Analyses r3 item 2
    fig = figs.make("M3", pl.plot_inputs(pl.paths(analyzed), ["M3"]))
    fig.draw_without_rendering()
    ticks = [" ".join(t.get_text().split()) for t in fig.axes[0].get_yticklabels()]
    for header in ("Cohort and phase PER onsets −10 to 35 s (whole trace)",
                   "Odor10sP: trained vs control PER onsets −10 to 35 s (whole trace)",
                   "Window around odor onset PER onsets −10 to 35 s, by window",
                   "Odor (shared by all sets) PER onsets −10 to 10 s"):
        assert header in ticks, header
    o10, post = pl.set_label("odor10sp", pl.m_trials(cd.load_trials())), "Sensitivity, Post-exposure"
    for want in (f"{o10} before odor (−10 to 0 s)", f"{o10} start of odor (0 to 3 s)",
                 f"{o10} rest of odor (3 to 10 s)", f"{o10} after odor (10 to 35 s)",
                 f"{post} rest of odor (3 to 30 s)", f"{post} after odor (30 to 35 s)"):
        assert want in ticks, want
    assert not [t for t in ticks if "onset_0_3" in t or t.split()[-1] in ("before", "during", "after")]
    head = " ".join(" ".join(t.get_text() for t in fig.texts).split())
    assert "odor rows count PER onsets −10 to 10 s" in head and "the whole trace (−10 to 35 s)" in head
    plt.close(fig)


def test_tables_and_footers_carry_the_trial_table_test_dates(analyzed):            # Fix1212
    """The Odor10sP label in the analyze tables and the date confound in every footer come from the trial table
    M analyses (fixture dates, unlike the real ones), never from a typed-in range."""
    tr = pl.m_trials(cd.load_trials())
    o10_days, sens_days = cd.date_range_text(tr, "odor10sp"), cd.date_range_text(tr, "sensitivity")
    o10 = f"{cd.COHORTS['odor10sp'].label} ({o10_days})"
    out = analyzed / "M_lead_lag"
    for name in ("M_primary_lags.csv", "M_jitter_null.csv", "M_lags_by_condition.csv", "M_window_tests.csv",
                 "M_xcorr_pooled.csv", "M_xcorr_peaks.csv", "M_xcorr_clusters.csv"):
        df = pd.read_csv(out / name)
        assert df.loc[df["set"] == "odor10sp", "label"].eq(o10).all() and (df["set"] == "odor10sp").any(), name
    g = pd.read_csv(out / "M_group_tests.csv")
    assert {o10, f"{o10}, control only"} <= set(g["label_a"])
    for fig_id in ("M2", "M3", "M4", "M5", "M6"):
        fig = figs.make(fig_id, pl.plot_inputs(pl.paths(analyzed), [fig_id]))
        text = " ".join(" ".join(t.get_text() for t in fig.texts).split())
        assert f"Odor10sP tested {o10_days}, Sensitivity {sens_days}: no shared test day" in text, fig_id
        plt.close(fig)


def _real_sized_m2_inputs(inputs):
    """The real data's widest share line (Sensitivity pre tuck: 327 PER events, 135 flies) in every tested row:
    the fixture's 2-digit counts leave the text short enough to pass where the real figure failed."""
    jit = inputs["jitter"].copy()
    jit.loc[jit["tested"].astype(bool), ["n_events", "n_flies"]] = [327, 135]
    return dict(inputs, jitter=jit)


def _production_fonts():
    """The fonts the hand-run CLI draws with: a fresh process's rc file.  The suite's conftest imports
    envelope_visuals, which switches every later figure to Arial, narrower than the CLI's DejaVu Sans, so a
    layout test drawn in the suite's font passes where the real PNG overlaps."""
    fresh = matplotlib.rc_params()
    return matplotlib.rc_context({k: fresh[k] for k in ("font.family", "font.sans-serif", "font.size")})


@pytest.mark.parametrize("fig_id", ["M2", "M3", "M4", "M5", "M6"])
def test_footer_clears_the_text_above_it_and_the_legend_below(analyzed, fig_id):     # Fix1212, §18.5
    """The data-read test dates (ISO, as long as the real ones) lengthen the footer; drawn in the CLI's fonts it
    must stay inside the figure, at least 0.1 in below every text above it (tick and axis labels) and clear of the
    legend below it."""
    inputs = _real_sized_m2_inputs(pl.plot_inputs(pl.paths(analyzed), ["M2"])) if fig_id == "M2" else \
        pl.plot_inputs(pl.paths(analyzed), [fig_id])
    with _production_fonts():
        fig = figs.make(fig_id, inputs)
        fig.draw_without_rendering()
        rend = fig.canvas.get_renderer()
        foot = next(t for t in fig.texts if t.get_text().startswith("Odor10sP has no pre-test"))
        fb = foot.get_window_extent(rend)
        assert fb.x0 >= fig.bbox.x0 and fb.x1 <= fig.bbox.x1 - 0.1 * fig.dpi, fig_id
        others = [t for t in fig.findobj(Text) if t is not foot and t.get_visible() and t.get_text().strip()]
        for t in others:
            b = t.get_window_extent(rend)
            if b.x1 <= fb.x0 or b.x0 >= fb.x1 or b.width == 0:
                continue
            if b.y0 + b.y1 > fb.y0 + fb.y1:                                       # above the footer
                assert b.y0 - fb.y1 >= 0.1 * fig.dpi, \
                    f"{fig_id}: '{t.get_text()[:40]}' {(b.y0 - fb.y1) / fig.dpi:.2f} in above the footer"
            else:                                                                 # the legend below it
                assert fb.y0 - b.y1 >= 0.05 * fig.dpi, f"{fig_id}: '{t.get_text()[:40]}' touches the footer"
        plt.close(fig)


def test_m2_right_hand_text_clears_the_next_panel_and_the_figure_edge(analyzed):  # Analyses r3 item 1, §18.5
    """The share line made the right-hand text longer: on the real data the tuck column's text ran into the
    extension panel's spine and tick marks.  Each column's text must end clear of what lies to its right (the
    next panel, or the figure's edge), and the text blocks of neighbouring rows must not touch."""
    inputs = _real_sized_m2_inputs(pl.plot_inputs(pl.paths(analyzed), ["M2"]))
    with _production_fonts():
        fig = figs.make("M2", inputs)
        fig.draw_without_rendering()
        rend = fig.canvas.get_renderer()
        tuck, ext = (next(ax for ax in fig.axes if ax.get_title() == f"{k} onsets") for k in ("tuck", "extension"))
        for ax, limit in ((tuck, ext.bbox.x0), (ext, fig.bbox.x1)):
            right = [t for t in ax.texts if t.get_window_extent(rend).x0 > ax.bbox.x1]
            assert len(right) == len(inputs["primary"]) // 2
            assert any("of 327 PER events (135 flies)" in " ".join(t.get_text().split()) for t in right)
            gap = min(limit - t.get_window_extent(rend).x1 for t in right)
            assert gap >= 0.15 * fig.dpi, f"{ax.get_title()}: gap {gap / fig.dpi:.2f} in"
            boxes = sorted((t.get_window_extent(rend) for t in right), key=lambda b: -b.y1)
            for upper, lower in zip(boxes, boxes[1:]):
                assert upper.y0 - lower.y1 >= 0.1 * fig.dpi, f"{ax.get_title()}: row texts touch"
        plt.close(fig)


# ------------------------------------------------------------------ Critic review round 2
def test_m6_row_labels_give_each_plotted_marker_its_own_n(analyzed):              # Critic r2 item 1, §4.1 / §18.8
    inputs = pl.plot_inputs(pl.paths(analyzed), ["M6"])
    vs = inputs["vs"]
    fig = figs.make("M6", inputs)
    fig.draw_without_rendering()
    ticks = " | ".join(t.get_text() for ax in fig.axes for t in ax.get_yticklabels())
    plotted = vs[np.isfinite(vs["median_ms"].astype(float))]
    seen = set()
    for src, tag in (("M detector", "M det"), ("M refined", "M ref"), ("C3", "C3")):
        for r in plotted[plotted.source.str.startswith(src)].itertuples():
            assert f"{tag} {int(r.n)} events / {int(r.n_flies)} flies" in ticks, (src, r)
            seen.add(src)
    assert seen == {"M detector", "M refined", "C3"}
    plt.close(fig)


def test_m0_titles_name_both_fits_and_the_subtitle_defines_dbic(analyzed):       # Critic r2 item 2, §18.8
    inputs = pl.plot_inputs(pl.paths(analyzed), ["M0"])
    fig = figs.make("M0", inputs)
    fig.draw_without_rendering()
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles
    for t in titles:
        assert "ΔBIC PER " in t and " / abdomen " in t, t
    head = " ".join(t.get_text() for t in fig.texts)
    assert "ΔBIC = hinge vs flat-line fit; kept when ≥ 6" in head
    plt.close(fig)
