"""coupling_qc regression checks, QC counts/figure, and the per_coupling_data CLI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from per_analysis import coupling_qc as qc


def _j_rows(keys, **over):
    base = dict(dataset="D", batch="b1", fly_number="1", eye_px=40.0, odor_on_s=30.0, odor_off_s=60.0, fps=40.0)
    return pd.DataFrame([{**base, "trial_key": k, "distances_path": f"/raw/{k}.parquet", **over} for k in keys])


def test_j_identity_check_separates_stale_inputs_from_real_mismatches(tmp_path):
    keys = np.array(["a", "b", "c"])
    base = np.zeros((3, 1800), np.float32)
    base[:, :5] = np.nan
    np.savez(tmp_path / "j.npz", keys=keys, per=base, abdomen=base, abd_dist=base)
    mine = {"keys": keys, "per_eu": base.copy(), "abd_speed": base.copy(), "abd_dist": base.copy()}
    mine["per_eu"][1:, 100] = 0.5
    today = {"b": (mine["per_eu"][1], base[1], base[1])}            # b: today's J agrees with us; c does not
    kw = dict(ours=_j_rows(keys).assign(geometry_path=None), j_index=_j_rows(keys))
    r = qc.check_j_identity(mine, tmp_path / "j.npz", recompute=lambda row: today.get(row["trial_key"]), **kw)
    assert not r["passed"] and r["stale_keys"] == ["b"] and "c" in r["detail"]
    r = qc.check_j_identity({**mine, "per_eu": base}, tmp_path / "j.npz", recompute=lambda row: None, **kw)
    assert r["passed"] and r["observed"].startswith("3/3")
    r = qc.check_j_identity({k: v[:2] for k, v in mine.items()}, tmp_path / "j.npz", recompute=lambda row: None, **kw)
    assert not r["passed"] and "missing" in r["detail"]


def test_j_identity_check_fails_on_an_index_field_even_when_recompute_agrees(tmp_path):
    keys = np.array(["a"])
    base = np.zeros((1, 1800), np.float32)
    np.savez(tmp_path / "j.npz", keys=keys, per=base, abdomen=base, abd_dist=base)
    mine = {"keys": keys, "per_eu": base + 0.5, "abd_speed": base.copy(), "abd_dist": base.copy()}
    seen = []

    def recompute(row):                                              # a recompute on OUR row would agree with us
        seen.append(row["eye_px"])
        return mine["per_eu"][0], base[0], base[0]

    r = qc.check_j_identity(mine, tmp_path / "j.npz", ours=_j_rows(keys, eye_px=41.0).assign(geometry_path=None),
                            j_index=_j_rows(keys), recompute=recompute)
    assert not r["passed"] and r["stale_keys"] == [] and "eye_px" in r["detail"] and "a" in r["detail"]
    assert seen in ([], [40.0])                                      # never called with our row


def test_roster_check_compares_fly_sets_and_unusable_keys(tmp_path):
    roster = tmp_path / "roster.csv"
    pd.DataFrame({"dataset": ["3Oct-Control-24-0.1"] * 2 + ["3Oct-Training-24-0.1"],
                  "batch": ["july_26_batch_1", "july_26_batch_1", "july_30_batch_1_rig_3"],
                  "fly_number": [1, 2, 1]}).to_csv(roster, index=False)
    rows = pd.DataFrame({"dataset": ["3Oct-Control-24-0.1"] * 3 + ["3Oct-Training-24-0.1"],
                         "batch": ["july_26_batch_1"] * 3 + ["july_30_batch_1_rig_3"],
                         "fly_number": ["01", "1", "2", "1"]})            # trial rows, not flies; "01" is fly 1
    unusable = {("3Oct-Training-24-0.1", "july_30_batch_1_rig_3", "1"): "clipped"}
    got = {r["check"]: r for r in qc.check_roster(rows, roster, unusable=unusable)}
    assert set(got) == {"A6 3oct_july roster = roster.csv", "X2 ABDOMEN_UNUSABLE flies are in roster.csv"}
    assert all(r["passed"] and r["gating"] for r in got.values())
    short, longer = tmp_path / "short.csv", tmp_path / "longer.csv"
    pd.read_csv(roster).iloc[1:].to_csv(short, index=False)            # drops july_26_batch_1 fly 1
    pd.concat([pd.read_csv(roster), pd.DataFrame({"dataset": ["3Oct-Control-24-0.1"], "batch": ["july_27_batch_1"],
                                                  "fly_number": [5]})]).to_csv(longer, index=False)
    a6 = "A6 3oct_july roster = roster.csv"
    r = {x["check"]: x for x in qc.check_roster(rows, short, unusable=unusable)}[a6]
    assert not r["passed"] and "extra" in r["detail"] and "july_26_batch_1/fly1" in r["detail"]
    r = {x["check"]: x for x in qc.check_roster(rows, longer, unusable=unusable)}[a6]
    assert not r["passed"] and "missing" in r["detail"] and "july_27_batch_1/fly5" in r["detail"]
    typo = {**unusable, ("3Oct-Training-24-0.1", "july_99_batch_1", "4"): "typo"}
    got = {r["check"]: r for r in qc.check_roster(rows, roster, unusable=typo)}
    assert not got["X2 ABDOMEN_UNUSABLE flies are in roster.csv"]["passed"]
    assert not any(r["passed"] for r in qc.check_roster(rows, tmp_path / "absent.csv", unusable=unusable))


def test_bend_sign_check_fails_on_a_flipped_trial():
    tr = pd.DataFrame({"trial_key": ["k1", "k2", "k3", "k4"], "cohort": "odor10sp", "rig": [1, 2, 3, 3],
                       "date": "2026-12-04", "has_abdomen": [True, True, True, False],
                       "bend_sign": pd.array([1, 1, pd.NA, pd.NA], dtype="Int64")})
    r = qc.check_bend_sign(tr)
    assert r["passed"] and r["gating"] and r["observed"] == "2 +1, 0 -1, 1 undetermined of 3 trials with abdomen"
    r = qc.check_bend_sign(tr.assign(bend_sign=pd.array([1, -1, pd.NA, pd.NA], dtype="Int64")))
    assert not r["passed"] and "k2" in r["detail"] and "rig 2" in r["detail"]


def test_tip_frame_check_uses_finite_samples_only():
    ap_, dv, dist = np.array([[3.0, np.nan]]), np.array([[4.0, 1.0]]), np.array([[5.0, 2.0]])
    assert qc.check_tip_frame({"tip_ap": ap_, "tip_dv": dv, "abd_dist": dist})["passed"]
    assert not qc.check_tip_frame({"tip_ap": ap_, "tip_dv": dv, "abd_dist": dist + 0.01})["passed"]


def test_invariants_catch_flagged_light_pair_eye_and_duplicate_keys():
    good = pd.DataFrame({"trial_key": ["k1", "k2"], "dataset": ["IAA-Odor10sP-Control-24-1"] * 2, "batch": ["b"] * 2,
                         "fly_number": ["1", "2"], "trial_label": ["testing_1_hexanol-0.1"] * 2,
                         "eye_px": [40.0, 41.0]})
    assert all(r["passed"] for r in qc.check_invariants(good, flagged=set()))
    bad = pd.concat([good, good.assign(dataset="IAA-PairFirst-Control-1-1", trial_label="testing_17_lightonly",
                                       eye_px=0.0)])
    failed = {r["check"] for r in qc.check_invariants(bad, flagged={("IAA-Odor10sP-Control-24-1", "b", "1")})
              if not r["passed"]}
    assert failed == {"A3 no flagged fly", "A3 no light-only trial", "A3 no Pair dataset", "A3 eye_px > 0",
                      "A3 trial_key unique"}


def test_count_checks_compare_odor10sp_literals_and_the_j2_index():
    tr = pd.DataFrame({"trial_key": [f"k{i}" for i in range(6)], "cohort": ["odor10sp"] * 2 + ["sensitivity"] * 4,
                       "phase": "testing", "fly_id": ["a", "a", "s1", "s1", "s2", "s3"],
                       "has_abdomen": [True, False, True, True, True, False]})
    j2 = pd.DataFrame({"trial_key": ["k2", "k3", "k4"], "dataset": "IAA-Sensitivity-1-1", "fly_id": ["s1", "s1", "s2"]})
    rows = {r["check"]: r for r in qc.check_counts(tr, j2, odor10sp_expected=(2, 1))}
    assert all(r["passed"] for r in rows.values()) and len(rows) == 3
    rows = {r["check"]: r for r in qc.check_counts(tr, j2.iloc[:2], odor10sp_expected=(2, 1))}
    assert not rows["A2 Sensitivity trials with abdomen = J2"]["passed"]


def test_tuck_check_matches_onsets_trial_by_trial():
    clear = pd.DataFrame({"trial_key": ["k1", "k1", "k2"], "t_rel": [1.0, -20.0, 5.0], "tuck": [True] * 3})
    ev = pd.DataFrame({"trial_key": ["k1", "k1", "k2"], "kind": "tuck", "onset_s": [1.01, -20.0, 5.0]})
    summ = pd.DataFrame({"trial_key": ["k1", "k2", "k3"], "tucked_onset": [True, False, False]})
    tr = pd.DataFrame({"trial_key": ["k1", "k2", "k3"], "cohort": "odor10sp", "tuck_onset": [True, False, False]})
    assert all(r["passed"] for r in qc.check_tucks(tr, ev, clear, summ))
    assert not all(r["passed"] for r in qc.check_tucks(tr, ev.assign(onset_s=[1.2, -20.0, 5.0]), clear, summ))


def _tuck_inputs(**part_a_over):
    """clear_tucks.csv written with older eye sizes; ours and Part A's index rows read today's tables."""
    clear = pd.DataFrame({"trial_key": ["f1/testing_1", "f2/testing_1"], "t_rel": [1.0, 5.0], "tuck": True,
                          "eye_px": [50.0, 42.0], "odor_on_s": 30.0, "fps": 40.0,
                          "distances_path": ["/p/f1_1", "/p/f2_1"]})
    summ = pd.DataFrame({"trial_key": ["f1/testing_1", "f2/testing_1", "f3/testing_1"], "tucked_onset": [True, False, False]})
    tr = pd.DataFrame({"trial_key": ["f1/testing_1", "f2/testing_1", "f3/testing_1"], "cohort": "odor10sp",
                       "tuck_onset": [True, False, False], "eye_px": [44.0, 42.0, 40.0], "odor_on_s": 30.0,
                       "fps": 40.0, "distances_path": ["/p/f1_1", "/p/f2_1", "/p/f3_1"]})
    part_a = tr[["trial_key", "eye_px", "odor_on_s", "fps", "distances_path"]].assign(**part_a_over)
    return clear, summ, tr, part_a


def test_tuck_check_separates_stale_part_a_inputs_from_real_mismatches():
    clear, summ, tr, part_a = _tuck_inputs()
    ev = pd.DataFrame({"trial_key": ["f1/testing_1", "f1/testing_1", "f2/testing_1", "f3/testing_1"], "kind": "tuck",
                       "onset_s": [-7.0, 1.0, 5.0, 9.0]})
    today = {"f1/testing_1": [1.0, -7.0], "f2/testing_1": [5.0], "f3/testing_1": []}   # f1: Part A today agrees; f3 not
    seen = []

    def recompute(row):
        seen.append(row["trial_key"])
        return np.array(today[row["trial_key"]])

    a2 = "A2 tucks = clear_tucks.csv"
    r = {x["check"]: x for x in qc.check_tucks(tr, ev, clear, summ, part_a_index=part_a, recompute=recompute)}[a2]
    assert not r["passed"] and r["stale_keys"] == ["f1/testing_1"] and "mismatched: f3/testing_1" in r["detail"]
    assert "f1/testing_1 (eye_px clear_tucks.csv=50.0 today=44.0)" in r["detail"]
    assert sorted(seen) == ["f1/testing_1", "f3/testing_1"]                      # only where the stored file differs
    r = {x["check"]: x for x in qc.check_tucks(tr, ev.iloc[:3], clear, summ, part_a_index=part_a,
                                               recompute=recompute)}[a2]
    assert r["passed"] and r["expected"] == ("2 tucks in 2 trials (clear_tucks.csv), onsets within 0.0125 s; "
                                             "stale Part A inputs listed")
    assert r["observed"] == ("3 tucks in 2 trials; 2/3 trials equal to clear_tucks.csv; 1 stale Part A input; "
                             "0 mismatched; 0 index-field differences")
    r = {x["check"]: x for x in qc.check_tucks(tr, ev.iloc[:3], clear, summ)}[a2]   # no recompute: a difference fails
    assert not r["passed"] and r["stale_keys"] == [] and "mismatched: f1/testing_1" in r["detail"]


def test_tuck_check_fails_on_an_index_field_even_when_recompute_agrees():
    clear, summ, tr, part_a = _tuck_inputs(eye_px=[45.0, 42.0, 40.0])             # Part A reads a different eye size
    ev = pd.DataFrame({"trial_key": ["f1/testing_1", "f1/testing_1", "f2/testing_1"], "kind": "tuck",
                       "onset_s": [-7.0, 1.0, 5.0]})
    seen = []

    def recompute(row):                                                # a recompute agreeing with us must not rescue f1
        seen.append(row["trial_key"])
        return np.array([-7.0, 1.0])

    r = qc.check_tucks(tr, ev, clear, summ, part_a_index=part_a, recompute=recompute)[0]
    assert not r["passed"] and r["stale_keys"] == [] and seen == []
    assert "index: f1/testing_1: eye_px ours=44.0 Part A=45.0" in r["detail"]


def test_part_a_reference_uses_part_a_tucks_and_eye_lookup():
    """The CLI turns Part A's own events into the A2 recompute: tucks only, onsets from odor onset."""
    from pathlib import Path
    from scripts.analysis import per_coupling_data as cli
    ev_a = pd.DataFrame({"trial_key": ["D/b_rig_2/fly1/testing_1"] * 2, "onset_s": [31.0, 40.0],
                         "odor_on_s": 30.0, "tuck": [True, False]})
    idx_a = pd.DataFrame({"trial_key": ["D/b_rig_2/fly1/testing_1", "D/b_rig_2/fly2/testing_1"], "dataset": "D",
                          "batch": "b_rig_2", "fly_number": ["1", "2"], "odor_on_s": 30.0, "fps": 40.0,
                          "distances_path": [Path("/p/1"), Path("/p/2")]})
    eyes = pd.DataFrame({"dataset": ["D", "E"], "batch": ["b_rig_2", "c_rig_2"], "rig": [2, 2],
                         "fly_number": ["1", "1"], "eye_px": [40.0, 50.0]})
    part_a, recompute = cli.part_a_reference(ev_a, idx_a, eyes)
    assert part_a["eye_px"].tolist() == [40.0, 45.0]                  # fly 2: its rig's median, as Part A looks it up
    assert part_a["distances_path"].tolist() == ["/p/1", "/p/2"]
    assert recompute({"trial_key": "D/b_rig_2/fly1/testing_1"}).tolist() == [1.0]
    assert recompute({"trial_key": "D/b_rig_2/fly2/testing_1"}).tolist() == []
    assert recompute({"trial_key": "D/b_rig_2/fly9/testing_1"}) is None


def test_odor_duration_table_counts_paraffin_clicks_and_other_off_nominal_trials():
    tr = pd.DataFrame({"cohort": ["sensitivity"] * 4 + ["odor10sp"],
                       "odor": ["paraffinoil-100"] * 3 + ["isoamylacetate-1"] * 2,
                       "odor_dur_s": [0.025, 30.0, 30.4, 30.6, 10.0]})     # nominal 30 s and 10 s
    t = qc.odor_duration_table(tr).set_index(["cohort", "odor"])
    assert t.loc[("sensitivity", "paraffinoil-100"), ["n_trials", "n_off_nominal"]].tolist() == [3, 1]
    assert t.loc[("sensitivity", "isoamylacetate-1"), "n_off_nominal"] == 1
    assert t.loc[("odor10sp", "isoamylacetate-1"), "n_off_nominal"] == 0


def _qc_trials():
    rows = [dict(cohort="odor10sp", phase="testing", odor="isoamylacetate-1", odor_label="IAA", fly_id=f"f{i}",
                 has_abdomen=True, score=2) for i in range(10) for _ in range(2)]
    rows += [dict(cohort="odor10sp", phase="testing", odor="hexanol-0.1", odor_label="Hexanol", fly_id=f"f{i}",
                  has_abdomen=True, score=pd.NA) for i in range(5) for _ in range(5)]
    return pd.DataFrame(rows)


def test_qc_counts_flag_cells_below_the_floor():
    c = qc.qc_counts(_qc_trials()).set_index("odor")
    assert (c.loc["isoamylacetate-1", "n_trials_abdomen"], c.loc["isoamylacetate-1", "n_flies_abdomen"]) == (20, 10)
    assert not c.loc["isoamylacetate-1", "underpowered"] and c.loc["hexanol-0.1", "underpowered"]
    assert c.loc["hexanol-0.1", "n_scored"] == 0


def test_qc_title_states_how_many_cells_reach_the_floor():
    assert qc.qc_title(qc.qc_counts(_qc_trials())) == (
        "1 of 2 cohort × phase × odor cells reach 8 flies and 20 trials with abdomen tracking")


def test_set_counts_report_pre_post_and_pooled():
    tr = pd.DataFrame({"cohort": ["sensitivity"] * 5 + ["odor10sp"],
                       "phase": ["pretest", "pretest", "testing", "testing", "testing", "testing"],
                       "odor": ["hexanol-0.1", "isoamylacetate-1", "hexanol-0.1", "hexanol-0.1", "isoamylacetate-1",
                                "hexanol-0.1"],
                       "fly_id": ["s1", "s2", "s1", "s2", "s2", "o1"],
                       "has_abdomen": [True, True, True, False, True, True]})
    c = qc.set_counts(tr).set_index(["set", "odor"])
    assert list(dict.fromkeys(c.index.get_level_values("set"))) == ["pre", "post", "pooled"]
    cols = ["n_trials", "n_flies", "n_trials_abdomen", "n_flies_abdomen"]
    assert c.loc[("pre", "all odors"), cols].tolist() == [2, 2, 2, 2]
    assert c.loc[("post", "all odors"), cols].tolist() == [3, 2, 2, 2]
    assert c.loc[("post", "hexanol-0.1"), cols].tolist() == [2, 2, 1, 1]
    assert c.loc[("pooled", "all odors"), cols].tolist() == [5, 2, 4, 2] and c.loc[("pooled", "all odors"), "underpowered"]


def test_plot_qc_writes_a_200_dpi_png(tmp_path):
    out = qc.plot_qc(qc.qc_counts(_qc_trials()), tmp_path / "coupling_qc.png")
    assert out.exists() and round(Image.open(out).info["dpi"][0]) == 200


def _plot_trials():
    """Three cohorts as on the real build: Odor10sP has no pre-test; the series holds two of its levels."""
    rows = []

    def add(cohort, phase, odor, label, flies, per_fly, starve_h):
        rows.extend(dict(cohort=cohort, phase=phase, odor=odor, odor_label=label, fly_id=f, has_abdomen=True,
                         score=1, starve_h=starve_h) for f in flies for _ in range(per_fly))

    for ph in ("pretest", "testing"):
        add("sensitivity", ph, "isoamylacetate-1", "IAA", [f"s{i}" for i in range(205)], 1, 1.0)
        add("sensitivity", ph, "paraffinoil-100", "Paraffin oil (solvent)", [f"s{i}" for i in range(106)], 1, 1.0)
        for h, n in ((12.0, 22), (18.0, 14)):
            add("iaa_starve_series", ph, "isoamylacetate-1", "IAA", [f"q{h:g}-{i}" for i in range(n)], 1, h)
    add("odor10sp", "testing", "isoamylacetate-1", "IAA", [f"o{i}" for i in range(5)], 60, 24.0)   # long, underpowered
    add("odor10sp", "testing", "hexanol-0.1", "Hexanol", [f"o{i}" for i in range(46)], 1, 24.0)
    return pd.DataFrame(rows)


def test_qc_totals_count_each_fly_once_per_panel_and_overall():
    t = qc.qc_totals(_plot_trials()).set_index(["cohort", "phase"])
    cols = ["n_trials", "n_flies", "n_trials_abdomen", "n_flies_abdomen"]
    assert t.loc[("sensitivity", "pretest"), cols].tolist() == [311, 205, 311, 205]
    assert t.loc[("odor10sp", "testing"), cols].tolist() == [346, 46, 346, 46]
    assert t.loc[("iaa_starve_series", "testing"), "starve_h"] == "12, 18"
    assert t.index[-1] == ("all", "all") and t.loc[("all", "all"), cols].tolist() == [1040, 287, 1040, 287]


def test_plot_qc_keeps_labels_inside_panels_and_the_legend_off_the_data(tmp_path, monkeypatch):
    """§18 rules 1, 3, 5 and 8 on the drawn figure: n trials and flies per panel and overall, every panel
    names its odors, direct labels stay inside their panel, the legend covers no panel and no header text."""
    shown = []
    monkeypatch.setattr(qc.fs, "save", lambda fig, path: shown.append(fig) or path)
    tr = _plot_trials()
    qc.plot_qc(qc.qc_counts(tr), tmp_path / "qc.png", totals=qc.qc_totals(tr), day_window=("09:40", "16:20"))
    fig = shown[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    header = [fig._suptitle.get_window_extent(r), *(t.get_window_extent(r) for t in fig.texts)]
    subtitle = " ".join(t.get_text() for t in fig.texts)
    assert "1040 trials" in subtitle and "287 flies" in subtitle and "09:40" in subtitle
    legend = fig.legends[0].get_window_extent(r)
    assert not any(legend.overlaps(b) for b in [*(ax.get_window_extent(r) for ax in fig.axes), *header])
    n_lines = []
    for ax in fig.axes:
        box = ax.get_window_extent(r)
        note = [a for a in ax.texts if getattr(a, "xycoords", None) == "axes fraction"]
        if not ax.patches:                                             # Odor10sP has no pre-test panel
            continue
        assert len(note) == 1 and not note[0].get_window_extent(r).overlaps(ax._left_title.get_window_extent(r))
        assert not any(legend.overlaps(t.get_window_extent(r)) for t in (ax._left_title, note[0]))
        n_lines.append(note[0].get_text())
        assert "IAA" in [t.get_text() for t in ax.get_yticklabels()]
        lo, hi = sorted(ax.get_ylim())
        assert all(lo < y < hi for y in ax.get_yticks())
        for a in ax.texts:
            if getattr(a, "xycoords", None) == "data":
                assert a.get_window_extent(r).x1 <= box.x1 + 0.5, a.get_text()
    assert len(n_lines) == 5 and all("trials" in s and "flies" in s for s in n_lines)
    assert sum("12, 18 h" in s for s in n_lines) == 2 and sum("day window" in s for s in n_lines) == 4


def test_plot_qc_says_pre_and_post_exposure_for_sensitivity_and_marks_absent_odors(tmp_path, monkeypatch):
    """User wording (2026-10-28): *-Sensitivity-* panels are Pre-exposure / Post-exposure; a light-trained
    cohort keeps post-training wording. An odor a cohort never ran says so instead of a blank row."""
    shown = []
    monkeypatch.setattr(qc.fs, "save", lambda fig, path: shown.append(fig) or path)
    tr = _plot_trials()
    qc.plot_qc(qc.qc_counts(tr), tmp_path / "qc.png", totals=qc.qc_totals(tr))
    titles = [ax._left_title.get_text() for ax in shown[0].axes]
    assert titles == ["Unstarved · Sensitivity · Pre-exposure", "Unstarved · Sensitivity · Post-exposure",
                      "IAA-Sensitivity starvation series · Pre-exposure",
                      "IAA-Sensitivity starvation series · Post-exposure",
                      "Starved · Odor10sP · pre-test", "Starved · Odor10sP · post-training test"]   # Fix1212: no month tag
    legend = [t.get_text() for t in shown[0].legends[0].get_texts()]
    assert legend[:3] == ["Unstarved · Sensitivity", "IAA-Sensitivity starvation series", "Starved · Odor10sP"]
    texts = [t.get_text() for ax in shown[0].axes for t in ax.texts]
    assert "no pre-test in this cohort" in texts and texts.count("no trials") == 7


def test_cli_qc_writes_counts_totals_sets_and_the_figure(monkeypatch, tmp_path):
    from scripts.analysis import per_coupling_data as cli
    monkeypatch.setattr(cli.cd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "_meta", lambda: {"day_window": ["09:40", "16:20"],
                                               "cohorts": {"odor10sp": {}, "sensitivity": {}, "iaa_starve_series": {}}})
    monkeypatch.setattr(cli.cd, "load_trials", lambda cohorts: _plot_trials())
    cli.main(["qc"])
    names = {"coupling_qc_counts.csv", "coupling_qc_totals.csv", "coupling_sensitivity_sets.csv", "coupling_qc.png"}
    assert names <= {p.name for p in tmp_path.iterdir()}
    t = pd.read_csv(tmp_path / "coupling_qc_totals.csv")
    assert t.iloc[-1][["cohort", "phase", "n_flies"]].tolist() == ["all", "all", 287]


def test_cli_build_passes_cohorts_and_workers(monkeypatch):
    from scripts.analysis import per_coupling_data as cli
    seen = {}
    monkeypatch.setattr(cli.cd, "build",
                        lambda cohorts, *, workers, out_dir: seen.update(c=tuple(cohorts), w=workers) or {"cohorts": {}})
    cli.main(["build", "--cohorts", "odor10sp", "iaa_starve_series", "--workers", "1"])
    assert seen == {"c": ("odor10sp", "iaa_starve_series"), "w": 1}


def test_cli_check_exits_1_when_a_gating_check_fails(monkeypatch, tmp_path):
    from scripts.analysis import per_coupling_data as cli
    monkeypatch.setattr(cli.cd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_checks", lambda: [dict(check="A3 eye_px > 0", expected="all > 0", observed="1 not",
                                                         passed=False, gating=True, detail="")])
    with pytest.raises(SystemExit) as e:
        cli.main(["check"])
    assert e.value.code == 1 and (tmp_path / "coupling_checks.csv").exists()


def test_window_info_row_compares_window_objects_without_iterating_them():
    """The real-data run crashed on tuple(Window): a Window is a dataclass, not a pair."""
    from scripts.analysis import per_coupling_data as cli
    row = cli.window_info_row()
    assert row["check"] == "info J2 window" and row["gating"] is False and row["passed"] is True
    assert row["observed"] in ("True", "False") and "09:40" in row["detail"]


def test_plot_qc_legend_uses_the_colours_of_the_marks_and_reserves_grey_for_underpowered(tmp_path, monkeypatch):   # Data r2
    from matplotlib.colors import to_hex
    shown = []
    monkeypatch.setattr(qc.fs, "save", lambda fig, path: shown.append(fig) or path)
    tr = _plot_trials()
    qc.plot_qc(qc.qc_counts(tr), tmp_path / "qc.png", totals=qc.qc_totals(tr))
    leg = shown[0].legends[0]
    swatches = []
    for h in leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles:
        swatches += list(h) if isinstance(h, tuple) else [h]
    legend_cols = {to_hex(p.get_facecolor()[:3]) for p in swatches}
    bar_cols = {to_hex(p.get_facecolor()[:3]) for ax in shown[0].axes for p in ax.patches}
    assert to_hex(qc.fs.TEXT) not in legend_cols and "#adadad" not in legend_cols       # no neutral key swatch
    assert legend_cols - {to_hex(qc.fs.NULL)} <= bar_cols                              # every other swatch is on a bar
    texts = [t.get_text() for t in leg.get_texts()]
    assert sum(to_hex(p.get_facecolor()[:3]) == to_hex(qc.fs.NULL) for p in swatches) == 1
    assert any(t.startswith("underpowered") for t in texts)
    assert "all trials" in leg.get_title().get_text() and "abdomen tracking" in leg.get_title().get_text()


@pytest.mark.parametrize("passed", [True, False])
def test_cli_all_draws_the_qc_figure_with_the_matplotlib_state_a_lone_qc_run_sees(monkeypatch, tmp_path, passed):
    """Data r3: check A1 runs J's one_trial, which imports fbpipe.plot_style and so sets Arial and 300 dpi for the
    whole process. ``all`` drew the QC figure in Arial and ``qc`` alone in DejaVu Sans: one commit, two PNGs."""
    import matplotlib
    from scripts.analysis import per_coupling_data as cli
    meta = {"day_window": ["09:40", "16:20"], "cohorts": {"odor10sp": {}, "sensitivity": {}, "iaa_starve_series": {}}}
    monkeypatch.setattr(cli.cd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "_meta", lambda: meta)
    monkeypatch.setattr(cli, "cmd_build", lambda a: meta)
    monkeypatch.setattr(cli.cd, "load_trials", lambda cohorts: _plot_trials())

    def checks_that_set_rc_like_j():
        matplotlib.rcParams.update({"font.family": ["Arial"], "font.sans-serif": ["Arial"], "figure.dpi": 300.0})
        return [dict(check="A3 eye_px > 0", expected="all > 0", observed="0 not", passed=passed, gating=True,
                     detail="")]

    monkeypatch.setattr(cli, "run_checks", checks_that_set_rc_like_j)
    seen = {}
    monkeypatch.setattr(cli.qc, "plot_qc", lambda counts, path, **kw: seen.update(
        family=list(matplotlib.rcParams["font.family"]), dpi=matplotlib.rcParams["figure.dpi"]) or path)
    lone_qc = {"family": ["sans-serif"], "dpi": 100.0}
    with matplotlib.rc_context({"font.family": lone_qc["family"], "figure.dpi": lone_qc["dpi"]}):   # no leak if RED
        if passed:
            cli.main(["all"])
        else:
            with pytest.raises(SystemExit):
                cli.main(["all"])
    assert seen == lone_qc
