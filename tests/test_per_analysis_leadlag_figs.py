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
    jit = inputs["jitter"].query("tested")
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
