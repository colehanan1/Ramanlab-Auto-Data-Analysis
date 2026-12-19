"""Per-fly PER traces when every odor is presented TWICE in each panel.

The IAA-PrePost10sP protocol runs each vial twice per panel, so a fly has four
traces per odor: pre 1, pre 2, post 1, post 2. This figure draws all four
individually (never averaged) on one axes per odor, in the colours the
by-presentation bars use: pre red / orange, post blue / green.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scripts.analysis.prepost_repeats_comparison as ppr
import scripts.analysis.prepost_repeats_traces as ppt
import scripts.analysis.pretest_vs_test_traces as pvt


DS = "IAA-PrePost10sP-Training-24-1"


def _wide(rows, n=8):
    """Tiny wide table: dir_val_0..n-1 hold a constant per row."""
    records = []
    for ds, fly, num, label, value in rows:
        rec = {"dataset": ds, "fly": fly, "fly_number": num,
               "trial_type": label.split("_")[0], "trial_label": label,
               "fps": 1.0, "trace_len": n}
        rec.update({f"dir_val_{i}": float(value) for i in range(n)})
        records.append(rec)
    return pd.DataFrame.from_records(records)


def _both_panels(values=(10.0, 20.0, 30.0, 40.0)):
    """One fly, one odor, two pre and two post presentations."""
    pre1, pre2, post1, post2 = values
    pre = _wide([
        (DS, "december_14_batch_3_rig_2", "1", "pretest_2_hexanol-0.1", pre1),
        (DS, "december_14_batch_3_rig_2", "1", "pretest_11_hexanol-0.1", pre2),
    ])
    post = _wide([
        (DS, "december_14_batch_3_rig_2", "1", "testing_2_hexanol-0.1", post1),
        (DS, "december_14_batch_3_rig_2", "1", "testing_11_hexanol-0.1", post2),
    ])
    return pre, post


# ── colours ────────────────────────────────────────────────────────────────


def test_colours_are_the_by_presentation_bars_colours():
    """One source of truth: the traces and the bars must not drift apart."""
    assert ppt.PRE_COLORS == (ppr.PRE_1, ppr.PRE_2)
    assert ppt.POST_COLORS == (ppr.POST_1, ppr.POST_2)


# ── pairing: every presentation kept, in order ─────────────────────────────


def test_both_presentations_are_kept_in_trial_order():
    pre, post = _both_panels()
    flies = ppt.pair_flies(pre, post)
    assert len(flies) == 1
    fly = flies[0]
    assert [t.trial_label for t in fly.pre["Hexanol 0.1"]] == [
        "pretest_2_hexanol-0.1", "pretest_11_hexanol-0.1"
    ]
    assert [t.trial_label for t in fly.post["Hexanol 0.1"]] == [
        "testing_2_hexanol-0.1", "testing_11_hexanol-0.1"
    ]
    # Trial 11 sorts after trial 2: numeric, not lexical.
    assert [float(t.env[0]) for t in fly.pre["Hexanol 0.1"]] == [10.0, 20.0]


def test_a_restarted_session_keeps_only_the_first_n_presentations():
    pre = _wide([
        (DS, "fly_a", "1", "pretest_2_hexanol-0.1", 10.0),
        (DS, "fly_a", "1", "pretest_11_hexanol-0.1", 20.0),
        (DS, "fly_a", "1", "pretest_19_hexanol-0.1", 99.0),  # aborted-restart orphan
    ])
    post = _wide([(DS, "fly_a", "1", "testing_2_hexanol-0.1", 30.0)])
    flies = ppt.pair_flies(pre, post, n_presentations=2)
    assert [float(t.env[0]) for t in flies[0].pre["Hexanol 0.1"]] == [10.0, 20.0]


def test_rows_are_the_cohort_odor_union_in_natural_order():
    pre = _wide([
        (DS, "fly_a", "1", "pretest_1_hexanol-0.1", 10.0),
        (DS, "fly_a", "1", "pretest_2_3-octonol-0.1", 10.0),
        (DS, "fly_b", "1", "pretest_1_hexanol-0.1", 10.0),
    ])
    post = _wide([
        (DS, "fly_a", "1", "testing_1_hexanol-0.1", 20.0),
        (DS, "fly_b", "1", "testing_1_hexanol-0.1", 20.0),
    ])
    flies = ppt.pair_flies(pre, post)
    assert [f.odors for f in flies] == [["3-Octanol 0.1", "Hexanol 0.1"]] * 2
    # fly_b never saw 3-octanol: the row exists and is empty.
    by_fly = {f.fly: f for f in flies}
    assert by_fly["fly_b"].pre.get("3-Octanol 0.1", []) == []


def test_only_flies_with_both_phases_are_drawn():
    pre = _wide([(DS, "fly_a", "1", "pretest_1_hexanol-0.1", 10.0),
                 (DS, "pre_only", "1", "pretest_1_hexanol-0.1", 10.0)])
    post = _wide([(DS, "fly_a", "1", "testing_1_hexanol-0.1", 20.0),
                  (DS, "post_only", "1", "testing_1_hexanol-0.1", 20.0)])
    assert [f.fly for f in ppt.pair_flies(pre, post)] == ["fly_a"]


def test_cohorts_narrows_the_datasets():
    pre = _wide([(DS, "fly_a", "1", "pretest_1_hexanol-0.1", 10.0),
                 ("Other-Cohort-1-1", "fly_z", "1", "pretest_1_hexanol-0.1", 10.0)])
    post = _wide([(DS, "fly_a", "1", "testing_1_hexanol-0.1", 20.0),
                  ("Other-Cohort-1-1", "fly_z", "1", "testing_1_hexanol-0.1", 20.0)])
    assert [f.fly for f in ppt.pair_flies(pre, post, cohorts=[DS])] == ["fly_a"]


def test_light_only_trials_get_no_row():
    pre = _wide([(DS, "fly_a", "1", "pretest_1_hexanol-0.1", 10.0),
                 (DS, "fly_a", "1", "pretest_17_lightonly", 10.0)])
    post = _wide([(DS, "fly_a", "1", "testing_1_hexanol-0.1", 20.0),
                  (DS, "fly_a", "1", "testing_17_lightonly", 20.0)])
    assert ppt.pair_flies(pre, post)[0].odors == ["Hexanol 0.1"]


def test_scores_are_attached_per_presentation(tmp_path: Path):
    pre, post = _both_panels()
    csv = tmp_path / "model_predictions.csv"
    pd.DataFrame.from_records([
        {"dataset": DS, "fly": "december_14_batch_3_rig_2", "fly_number": "1",
         "trial_label": "pretest_2_hexanol-0.1", "score": 0},
        {"dataset": DS, "fly": "december_14_batch_3_rig_2", "fly_number": "1",
         "trial_label": "pretest_11_hexanol-0.1", "score": 3},
    ]).to_csv(csv, index=False)
    flies = ppt.pair_flies(pre, post, scores=pvt.load_scores(csv))
    assert [t.score for t in flies[0].pre["Hexanol 0.1"]] == [0, 3]
    assert [t.score for t in flies[0].post["Hexanol 0.1"]] == [None, None]


# ── figure ─────────────────────────────────────────────────────────────────


def _line_colours(ax):
    return [line.get_color() for line in ax.get_lines()]


def test_a_full_row_draws_four_individual_traces_in_order():
    pre, post = _both_panels()
    fly = ppt.pair_flies(pre, post)[0]
    fig = ppt.build_figure(fly, ppt.TraceStyle())
    try:
        ax = np.atleast_1d(fig.axes[0])[0]
        assert _line_colours(ax) == [
            ppt.PRE_COLORS[0], ppt.PRE_COLORS[1],
            ppt.POST_COLORS[0], ppt.POST_COLORS[1],
        ]
        # Four separate traces, never an average: each keeps its own level.
        assert sorted(float(line.get_ydata()[0]) for line in ax.get_lines()) == [
            10.0, 20.0, 30.0, 40.0
        ]
    finally:
        plt.close(fig)


def test_a_half_present_row_draws_only_what_was_recorded():
    pre = _wide([(DS, "fly_a", "1", "pretest_2_hexanol-0.1", 10.0)])
    post = _wide([(DS, "fly_a", "1", "testing_2_hexanol-0.1", 30.0),
                  (DS, "fly_a", "1", "testing_11_hexanol-0.1", 40.0)])
    fly = ppt.pair_flies(pre, post)[0]
    fig = ppt.build_figure(fly, ppt.TraceStyle())
    try:
        ax = fig.axes[0]
        assert _line_colours(ax) == [
            ppt.PRE_COLORS[0], ppt.POST_COLORS[0], ppt.POST_COLORS[1]
        ]
    finally:
        plt.close(fig)


def test_the_legend_names_all_four_presentations():
    pre, post = _both_panels()
    fly = ppt.pair_flies(pre, post)[0]
    fig = ppt.build_figure(fly, ppt.TraceStyle())
    try:
        texts = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert any("1st" in t and "re" in t for t in texts)
        assert sum("1st" in t or "2nd" in t for t in texts) == 4
    finally:
        plt.close(fig)


# ── cache ──────────────────────────────────────────────────────────────────


def test_fingerprint_follows_the_second_presentation_too():
    """A cache that only watched presentation 1 would keep a stale figure."""
    style = ppt.TraceStyle()
    base = ppt.pair_flies(*_both_panels((10.0, 20.0, 30.0, 40.0)))[0]
    changed = ppt.pair_flies(*_both_panels((10.0, 21.0, 30.0, 40.0)))[0]
    assert ppt.fly_fingerprint(base, style, "code") != \
        ppt.fly_fingerprint(changed, style, "code")
    same = ppt.pair_flies(*_both_panels((10.0, 20.0, 30.0, 40.0)))[0]
    assert ppt.fly_fingerprint(base, style, "code") == \
        ppt.fly_fingerprint(same, style, "code")


def test_render_changed_writes_one_png_per_fly_then_keeps_it(tmp_path: Path):
    pre, post = _both_panels()
    flies = ppt.pair_flies(pre, post)
    style = ppt.TraceStyle()
    drawn, kept = ppt.render_changed(flies, tmp_path, style, "code")
    assert (drawn, kept) == (1, 0)
    pngs = sorted(p.name for p in tmp_path.rglob("*.png"))
    assert pngs == ["december_14_batch_3_rig_2_fly1_pre_vs_post_repeat_traces.png"]
    assert ppt.render_changed(flies, tmp_path, style, "code") == (0, 1)


def test_output_path_sits_under_the_dataset_folder(tmp_path: Path):
    pre, post = _both_panels()
    fly = ppt.pair_flies(pre, post)[0]
    path = ppt.output_path(tmp_path, fly)
    assert path.parent.name == DS


def _wide_timed(rows, n=8):
    """Like ``_wide``, with a per-trial odor window from the rig sidecar."""
    df = _wide([r[:5] for r in rows], n=n)
    df["trial_odor_on_s"] = [r[5] for r in rows]
    df["trial_odor_off_s"] = [r[6] for r in rows]
    return df


def _odor_bands(ax):
    """``(start, end)`` of every shaded odor band on an axes.

    ``axvspan`` draws a Rectangle on a blended transform: x is data, y is
    axes-fraction, so the span is read off x/width, not the path vertices.
    """
    return sorted(
        (round(float(p.get_x()), 1), round(float(p.get_x() + p.get_width()), 1))
        for p in ax.patches
    )


def test_one_band_when_every_presentation_shares_the_odor_window():
    pre = _wide_timed([(DS, "fly_a", "1", "pretest_2_hexanol-0.1", 10.0, 3.0, 4.0),
                       (DS, "fly_a", "1", "pretest_11_hexanol-0.1", 20.0, 3.0, 4.0)])
    post = _wide_timed([(DS, "fly_a", "1", "testing_2_hexanol-0.1", 30.0, 3.0, 4.0)])
    fig = ppt.build_figure(ppt.pair_flies(pre, post)[0], ppt.TraceStyle())
    try:
        assert _odor_bands(fig.axes[0]) == [(3.0, 4.0)]
    finally:
        plt.close(fig)


def test_differing_windows_are_shaded_separately_not_merged():
    """Merging 1-2 s and 6-7 s into 1-7 s would shade 4 s of nothing as odor."""
    pre = _wide_timed([(DS, "fly_a", "1", "pretest_2_hexanol-0.1", 10.0, 1.0, 2.0),
                       (DS, "fly_a", "1", "pretest_11_hexanol-0.1", 20.0, 6.0, 7.0)])
    post = _wide_timed([(DS, "fly_a", "1", "testing_2_hexanol-0.1", 30.0, 1.0, 2.0)])
    fig = ppt.build_figure(ppt.pair_flies(pre, post)[0], ppt.TraceStyle())
    try:
        assert _odor_bands(fig.axes[0]) == [(1.0, 2.0), (6.0, 7.0)]
    finally:
        plt.close(fig)
