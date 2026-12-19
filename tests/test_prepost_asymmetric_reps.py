"""The two Repeats figure sets on a panel with UNEQUAL pre/post repetitions.

Benz-Pre1Post2Train10sP-Training-24-0.1 (PiCode config_v2_B_pre1post2.yaml,
first batches 2026-12-18) shows every odor ONCE in the pre-test and TWICE in
the post-test — `pretest_repeats: 1`, `posttest_repeats: 2`. Both Repeats
steps were written for the 2+2 IAA/hexanol panels:

  * ``complete_flies`` kept a (fly, odor) only with exactly 2 in BOTH phases,
    so every pair of this cohort was dropped and the figure rendered at n=0;
  * ``plot_by_presentation`` hardcoded four bars, the 4th of which has no data;
  * the traces step capped both phases with one ``n_presentations``.

The counts are now per phase. Everything a figure *draws* is derived from the
data that survived the filter, so a 1+2 cohort draws three bars and three
trace colours without a second code path. The defaults stay 2+2, so the three
older cohorts are untouched — pinned below.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from scripts.analysis import prepost_repeats_comparison as pr  # noqa: E402

BENZ = "Benz-Pre1Post2Train10sP-Training-24-0.1"
ODORS = ["Benzaldehyde-0.1", "Hexanol-0.1", "ParaffinOil-100"]


def _frame(score_fn, *, n_flies=6, n_pre=1, n_post=2, dataset=BENZ):
    """Pre-test: ODORS x n_pre rounds. Post-test: ODORS x n_post rounds."""
    rows = []
    for f in range(1, n_flies + 1):
        for phase, tt, reps in (("pre", "pretest", n_pre), ("post", "testing", n_post)):
            i = 0
            for rnd in range(1, reps + 1):
                for od in ODORS:
                    i += 1
                    rows.append(dict(dataset=dataset, fly="december_18_batch_1_rig_2",
                                     fly_number=f, trial_type=tt,
                                     trial_label=f"{tt}_{i}_{od}",
                                     score=score_fn(f, phase, od, rnd)))
        rows.append(dict(dataset=dataset, fly="december_18_batch_1_rig_2", fly_number=f,
                         trial_type="testing", trial_label="testing_17_LightOnly", score=5))
    return pd.DataFrame(rows)


# ── the completeness filter ────────────────────────────────────────────────
def test_the_default_still_demands_two_and_two():
    """Regression: the IAA/hexanol cohorts must keep their old filter."""
    trials = pr.load_trials(_frame(lambda *a: 0, n_pre=1, n_post=2))
    kept, dropped = pr.complete_flies(trials)
    assert kept.empty, "a 1+2 panel is not complete under the 2+2 default"
    assert dropped == 6 * len(ODORS)


def test_one_pre_two_post_is_complete_when_asked_for():
    trials = pr.load_trials(_frame(lambda *a: 0, n_pre=1, n_post=2))
    kept, dropped = pr.complete_flies(trials, n_pre=1, n_post=2)
    assert dropped == 0
    assert not kept.empty
    counts = kept.groupby(pr.KEY + ["odor", "phase"]).size().unstack("phase")
    assert (counts["pre"] == 1).all() and (counts["post"] == 2).all()


def test_a_fly_missing_its_single_pre_trial_is_dropped():
    """One pre rep means one missing trial costs the whole fly-odor pair."""
    df = _frame(lambda *a: 0, n_pre=1, n_post=2)
    drop = df.index[(df.fly_number == 2) & (df.trial_label == "pretest_1_Benzaldehyde-0.1")]
    kept, dropped = pr.complete_flies(pr.load_trials(df.drop(index=drop)), n_pre=1, n_post=2)
    assert dropped == 1
    left = kept[kept.odor.str.startswith("Benzaldehyde")]
    # _load_scores canonicalises fly_number to a string (canon_fly_number).
    assert set(left["fly_number"]) == {"1", "3", "4", "5", "6"}


def test_an_orphan_extra_post_trial_still_drops_that_pair():
    """An aborted-restart duplicate gives 3 post presentations, not 2."""
    df = _frame(lambda *a: 0, n_pre=1, n_post=2)
    extra = df[(df.fly_number == 1) & (df.trial_label == "testing_1_Benzaldehyde-0.1")].copy()
    extra["trial_label"] = "testing_20_Benzaldehyde-0.1"
    kept, dropped = pr.complete_flies(pr.load_trials(pd.concat([df, extra])),
                                      n_pre=1, n_post=2)
    assert dropped == 1
    assert 1 not in set(kept.loc[kept.odor.str.startswith("Benzaldehyde"), "fly_number"])


# ── the bars the figure draws ──────────────────────────────────────────────
def test_three_bars_for_one_pre_two_post_in_draw_order():
    trials, _ = pr.complete_flies(pr.load_trials(_frame(lambda *a: 0, n_pre=1, n_post=2)),
                                  n_pre=1, n_post=2)
    bars = pr.presentation_bars(pr.presentation_summary(trials))
    assert [(ph, p) for ph, p, _c, _l in bars] == [("pre", 1), ("post", 1), ("post", 2)]
    assert [c for _ph, _p, c, _l in bars] == [pr.PRE_1, pr.POST_1, pr.POST_2]
    assert [l for *_x, l in bars] == ["Pre-test, trial 1", "Post-test, trial 1",
                                      "Post-test, trial 2"]


def test_four_bars_survive_for_a_two_and_two_panel():
    trials, _ = pr.complete_flies(pr.load_trials(_frame(lambda *a: 0, n_pre=2, n_post=2)))
    bars = pr.presentation_bars(pr.presentation_summary(trials))
    assert [(ph, p) for ph, p, _c, _l in bars] == [("pre", 1), ("pre", 2),
                                                   ("post", 1), ("post", 2)]
    assert [c for _ph, _p, c, _l in bars] == [pr.PRE_1, pr.PRE_2, pr.POST_1, pr.POST_2]


# ── what the single pre trial does to the paired statistics ────────────────
def test_a_single_pre_trial_makes_each_flys_pre_rate_all_or_nothing():
    """Pre is 0 or 100 %; post is 0, 50 or 100 %. The change still steps by 50."""
    def score(f, phase, od, rnd):
        if not od.startswith("Benzaldehyde"):
            return 0
        if phase == "pre":
            return 3 if f <= 2 else 0          # 2 of 6 respond on the one pre trial
        return 3 if (f <= 4 or rnd == 2) else 0
    trials, _ = pr.complete_flies(pr.load_trials(_frame(score, n_pre=1, n_post=2)),
                                  n_pre=1, n_post=2)
    rates = pr.per_fly_rates(trials)
    benz = rates[rates.odor.str.startswith("Benzaldehyde")].set_index("fly_number")
    assert set(benz["pre"].unique()) <= {0.0, 100.0}
    assert benz.loc["1", "pre"] == 100.0 and benz.loc["1", "post"] == 100.0
    assert benz.loc["5", "pre"] == 0.0 and benz.loc["5", "post"] == 50.0
    assert set(np.round(benz["diff"]).unique()) <= {-100.0, -50.0, 0.0, 50.0, 100.0}


def test_paired_bars_pool_the_right_number_of_trials_per_phase():
    """Pre pools 1 trial per fly, post pools 2 — never a mean of per-fly means."""
    def score(f, phase, od, rnd):
        return 3 if od.startswith("Benzaldehyde") and phase == "post" and rnd == 1 else 0
    trials, _ = pr.complete_flies(pr.load_trials(_frame(score, n_pre=1, n_post=2)),
                                  n_pre=1, n_post=2)
    paired = pr.paired_summary(trials, pr.per_fly_rates(trials))
    row = paired[paired.odor.str.startswith("Benzaldehyde")].iloc[0]
    assert row.pre_trials == 6 and row.post_trials == 12
    assert row.pre_k == 0 and row.post_k == 6
    assert row.post_pct == pytest.approx(50.0)   # 6 of 12 trials, pooled


# ── the per-phase counts reach the figure text ─────────────────────────────
def test_render_writes_three_bar_figures_for_the_benz_panel(tmp_path):
    trials = pr.load_trials(_frame(lambda f, ph, od, r: 3 if f <= 3 else 0,
                                   n_pre=1, n_post=2))
    made = pr.render_dataset(trials, dataset=BENZ, out_dir=tmp_path, reps=(1, 2))
    assert [p.name for p in made] == [f"{pr._safe_dirname(BENZ)}_by_presentation.png",
                                      f"{pr._safe_dirname(BENZ)}_paired.png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in made)
    pres = pd.read_csv(tmp_path / f"{pr._safe_dirname(BENZ)}_by_presentation.csv")
    assert sorted(map(tuple, pres[["phase", "presentation"]].drop_duplicates().values.tolist())) \
        == [("post", 1), ("post", 2), ("pre", 1)]


def test_render_skips_the_benz_panel_under_the_two_and_two_default(tmp_path, capsys):
    trials = pr.load_trials(_frame(lambda *a: 0, n_pre=1, n_post=2))
    assert pr.render_dataset(trials, dataset=BENZ, out_dir=tmp_path) == []
    assert "2 pre + 2 post" in capsys.readouterr().out


# ── the per-dataset repetition map ─────────────────────────────────────────
def test_presentations_flag_parses_per_dataset_counts():
    got = pr.parse_presentations([f"{BENZ}=1,2", "IAA-PrePost10sP-Training-24-1=2,2"])
    assert got[BENZ] == (1, 2)
    assert got["IAA-PrePost10sP-Training-24-1"] == (2, 2)


def test_an_unlisted_dataset_keeps_the_two_and_two_default():
    got = pr.parse_presentations([f"{BENZ}=1,2"])
    assert pr.reps_for("Hex-PrePost10sTrain10sP-Training-24-0.1", got) == (2, 2)
    assert pr.reps_for(BENZ, got) == (1, 2)


@pytest.mark.parametrize("bad", ["no-equals-sign", f"{BENZ}=1", f"{BENZ}=1,2,3",
                                 f"{BENZ}=0,2", f"{BENZ}=a,b"])
def test_a_malformed_presentations_flag_is_refused(bad):
    """Silently defaulting to 2+2 would render an empty figure set."""
    with pytest.raises(ValueError):
        pr.parse_presentations([bad])


# ── the per-fly traces ─────────────────────────────────────────────────────
IAA = "IAA-PrePost10sP-Training-24-1"


def _wide(rows, n=8):
    """Tiny wide table, as tests/test_prepost_repeats_traces.py builds it."""
    records = []
    for ds, fly, num, label, value in rows:
        rec = {"dataset": ds, "fly": fly, "fly_number": num,
               "trial_type": label.split("_")[0], "trial_label": label,
               "fps": 1.0, "trace_len": n}
        rec.update({f"dir_val_{i}": float(value) for i in range(n)})
        records.append(rec)
    return pd.DataFrame.from_records(records)


def _benz_and_iaa_panels():
    """Benz fly: 1 pre + 2 post. IAA fly: 2 pre + 2 post. Both in one frame."""
    pre = _wide([
        (BENZ, "december_18_batch_1_rig_2", "1", "pretest_1_benzaldehyde-0.1", 10.0),
        (IAA, "december_14_batch_3_rig_2", "1", "pretest_2_benzaldehyde-0.1", 11.0),
        (IAA, "december_14_batch_3_rig_2", "1", "pretest_11_benzaldehyde-0.1", 12.0),
    ])
    post = _wide([
        (BENZ, "december_18_batch_1_rig_2", "1", "testing_1_benzaldehyde-0.1", 20.0),
        (BENZ, "december_18_batch_1_rig_2", "1", "testing_10_benzaldehyde-0.1", 30.0),
        (IAA, "december_14_batch_3_rig_2", "1", "testing_2_benzaldehyde-0.1", 21.0),
        (IAA, "december_14_batch_3_rig_2", "1", "testing_11_benzaldehyde-0.1", 22.0),
    ])
    return pre, post


def test_traces_keep_one_pre_and_two_post_for_the_benz_cohort():
    """Per-dataset caps: the 1+2 and 2+2 cohorts can share one invocation."""
    ppt = pytest.importorskip("scripts.analysis.prepost_repeats_traces")
    pre, post = _benz_and_iaa_panels()
    flies = {f.dataset: f for f in
             ppt.pair_flies(pre, post, presentations={BENZ: (1, 2)})}
    benz, iaa = flies[BENZ], flies[IAA]
    odor = "Benzaldehyde 0.1"
    assert [float(t.env[0]) for t in benz.pre[odor]] == [10.0]
    assert [float(t.env[0]) for t in benz.post[odor]] == [20.0, 30.0]
    # the 2+2 cohort in the same frame is untouched
    assert [float(t.env[0]) for t in iaa.pre[odor]] == [11.0, 12.0]
    assert [float(t.env[0]) for t in iaa.post[odor]] == [21.0, 22.0]


def test_the_legend_names_only_the_presentations_the_fly_has():
    """A 4-entry legend on a 1+2 fly would advertise a trace that is not drawn."""
    ppt = pytest.importorskip("scripts.analysis.prepost_repeats_traces")
    plt = pytest.importorskip("matplotlib.pyplot")
    pre, post = _benz_and_iaa_panels()
    benz = next(f for f in ppt.pair_flies(pre, post, presentations={BENZ: (1, 2)})
                if f.dataset == BENZ)
    fig = ppt.build_figure(benz, ppt.TraceStyle())
    try:
        texts = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert sum("1st" in t or "2nd" in t for t in texts) == 3
        assert not any("Pre" in t and "2nd" in t for t in texts)
    finally:
        plt.close(fig)
