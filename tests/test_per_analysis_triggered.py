"""Tests for per_analysis.triggered (branch L: event-triggered averages at 40 fps)."""
import json

import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fig_style as st
from per_analysis import triggered as tg
from scripts.analysis import per_triggered as pt


def _trials(rows):
    df = pd.DataFrame(rows)
    df["trial_key"] = [f"{r['fly_id']}/{r['phase']}_{i}" for i, r in enumerate(rows)]
    df["starved"] = df["cohort"] != "sensitivity"
    df["has_abdomen"] = df["has_abdomen"].astype("boolean")
    return df


def test_event_windows_put_an_impulse_exactly_at_its_lag():
    tr = np.zeros((1, cd.N_FRAMES), np.float32)
    tr[0, cd.ONSET_FRAME + 40 + 8] = 1.0                     # event at +1.0 s, impulse 8 frames (200 ms) later
    w = tg.event_windows(tr, np.array([0]), np.array([1.0]))
    assert w.shape == (1, 201)
    assert tg.TAU[np.nanargmax(w[0])] == pytest.approx(0.200)
    assert np.nansum(w) == 1.0


def test_event_windows_past_the_trace_end_are_nan():
    w = tg.event_windows(np.ones((1, cd.N_FRAMES)), np.array([0]), np.array([34.0]))
    assert np.isnan(w[0, tg.TAU > 0.975 + 1e-9]).all() and np.isfinite(w[0, tg.TAU <= 0.975 + 1e-9]).all()


def test_event_windows_negative_row_is_nan():
    w = tg.event_windows(np.ones((1, cd.N_FRAMES)), np.array([-1]), np.array([1.0]))
    assert np.isnan(w).all()


def test_light_filter_keeps_timing_and_nan_pattern():
    x = np.zeros((1, 50)); x[0, 20:] = 5.0; x[0, 30] = 40.0; x[0, 35] = np.nan
    y = tg.light_filter(x)
    assert y[0, 19] == 0.0 and y[0, 20] == 5.0                # a step edge does not move
    assert y[0, 30] == 5.0                                    # a one-frame glitch is removed
    assert np.isnan(y[0, 35]) and np.isfinite(y[0, [34, 36]]).all()


def test_rebase_subtracts_minus1_to_minus02_mean_for_bend_only():
    w = np.tile(np.where(tg.TAU < 0, 3.0, 10.0), (2, 1))
    assert np.allclose(tg.rebase(w, "abd_bend_rel")[:, tg.TAU >= 0], 7.0)
    assert np.allclose(tg.rebase(w, "abd_dist"), w)
    w[1, (tg.TAU >= -1.0) & (tg.TAU < -0.2)] = np.nan
    assert np.isnan(tg.rebase(w, "abd_bend_rel")[1]).all()


def test_fill_gaps_interpolates_interior_and_drops_sparse_rows():
    w = np.tile(np.arange(10, dtype=float), (2, 1))
    w[0, [0, 4, 5]] = np.nan
    w[1, :5] = np.nan
    f, keep = tg.fill_gaps(w, min_frac=0.6)
    assert keep.tolist() == [True, False]
    assert f[0].tolist() == [1, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_select_events_eligibility_and_reasons():
    t = _trials([dict(cohort="odor10sp", group="trained", phase="testing", odor="A", fly_id="f1", odor_dur_s=10.0, has_abdomen=True),
                 dict(cohort="sensitivity", group="unstarved", phase="testing", odor="A", fly_id="f2", odor_dur_s=30.0, has_abdomen=True),
                 dict(cohort="sensitivity", group="unstarved", phase="pretest", odor="A", fly_id="f2", odor_dur_s=30.0, has_abdomen=True),
                 dict(cohort="odor10sp", group="control", phase="testing", odor="A", fly_id="f3", odor_dur_s=10.0, has_abdomen=False),
                 dict(cohort="sensitivity", group="unstarved", phase="testing", odor="A", fly_id="f4", odor_dur_s=29.0, has_abdomen=True),
                 dict(cohort="odor10sp", group="control", phase="testing", odor="A", fly_id="f5", odor_dur_s=10.125, has_abdomen=True),
                 dict(cohort="sensitivity", group="unstarved", phase="pretest", odor="A", fly_id="f4", odor_dur_s=0.025, has_abdomen=True)])
    k = t["trial_key"].tolist()
    ev = pd.DataFrame(dict(trial_key=[k[0], k[0], k[0], k[1], k[1], k[2], k[3], k[4], k[5], k[6]], kind="tuck",
                           onset_s=[-8.0, -8.1, 31.9, 12.0, 30.5, 1.0, 1.0, 29.5, 10.05, 12.0], direction=None,
                           window="before"))
    s = tg.select_events(ev, tg.analysis_trials(t), "tuck").sort_values("event_id")
    # The pre-test trial is in the set (pooled). The nominal odor_s decides (cd.COHORTS): 29.5 s is inside the 10-30 s
    # part of a 30 s odor although 29.0 s was measured; 10.05 s is past a 10 s odor although 10.125 s was measured;
    # a one-frame paraffin window (0.025 s) leaves the rule on.
    assert s["reason"].tolist() == ["", "outside_trace", "", "odor_past_10s", "", "", "not_in_set",
                                    "odor_past_10s", "", "odor_past_10s"]
    assert s["eligible"].tolist() == [r == "" for r in s["reason"]]


def test_sensitivity_sets_are_three_groups_from_the_shared_selector():
    rows = [dict(cohort="odor10sp", group="control", phase="testing", odor=o, fly_id="o1", odor_dur_s=10.0,
                 has_abdomen=True) for o in "AB"]
    rows += [dict(cohort="sensitivity", group="unstarved", phase=ph, odor=o, fly_id="s1", odor_dur_s=30.0,
                  has_abdomen=True) for ph, odors in (("testing", "AB"), ("pretest", "A")) for o in odors]
    t = _trials(rows)
    atr = tg.analysis_trials(t)
    assert tg.shared_odors(t) == ["A"] and set(atr["odor"]) == {"A"}    # B has no pre-test trial: dropped everywhere
    assert list(tg.SENS_GROUPS.values()) == list(cd.SENSITIVITY_SETS) == ["pre", "post", "pooled"]
    for g, which in tg.SENS_GROUPS.items():
        assert np.array_equal(tg.group_mask(atr, "groups", g), cd.sensitivity_set_mask(atr, which).to_numpy())
    assert [int(tg.group_mask(atr, "groups", g).sum()) for g in tg.SENS_GROUPS] == [1, 1, 2]


def test_3oct_is_its_own_group_and_does_not_change_the_odor_set():
    base = [dict(cohort=c, group=g, phase=ph, odor=o, fly_id=f"{c}{i}", odor_dur_s=d, has_abdomen=True)
            for c, g, ph, d in (("odor10sp", "trained", "testing", 10.0), ("sensitivity", "unstarved", "pretest", 30.0),
                                ("sensitivity", "unstarved", "testing", 30.0))
            for i in range(2) for o in ("A", "B")]
    oct3 = [dict(cohort="3oct_july", group="trained", phase="testing", odor=o, fly_id=f"j{i}", odor_dur_s=30.0,
                 has_abdomen=True) for i in range(2) for o in ("A", "C")]
    a2, a3 = tg.analysis_trials(_trials(base)), tg.analysis_trials(_trials(base + oct3))
    assert tg.shared_odors(a2) == tg.shared_odors(a3) == ["A", "B"]
    assert set(a3.loc[a3["cohort"].eq("3oct_july"), "odor"]) == {"A"}
    assert tg.split_groups(a3, "groups") == ["odor10sp", "3oct_july", *tg.SENS_GROUPS]
    assert tg.group_mask(a3, "groups", "odor10sp").sum() == 4        # 3Oct never pooled into Odor10sP


# ---------------------------------------------------------------- Task 2: nulls, bands, cluster tests
def _synthetic(n_flies, lag_s, seed, n_odors=4):
    rng = np.random.default_rng(seed)
    rows, ev_rows = [], []
    for f in range(n_flies):
        for o in range(n_odors):
            rows.append(dict(cohort="odor10sp", group="trained" if f % 2 == 0 else "control", phase="testing",
                             odor=f"odor{o}", fly_id=f"fly{f}", odor_dur_s=10.0, has_abdomen=True))
    atr = _trials(rows)
    n = len(atr)
    offs = rng.normal(0, 2, n_flies)
    amp = rng.normal(5, 2, n_flies)
    fi = np.array([int(k[3:]) for k in atr["fly_id"]])
    T = cd.T
    trace = rng.normal(0, 1.5, (n, cd.N_FRAMES)) + offs[fi][:, None] \
        - amp[fi][:, None] * np.exp(-(T - 0.7) ** 2 / (2 * 0.3 ** 2))[None, :]
    for i in range(n):
        for onset in rng.uniform(0, 1, 2):
            ev_rows.append(dict(trial_key=atr["trial_key"][i], kind="tuck", direction=None, onset_s=onset,
                                window="onset_0_3"))
            if lag_s is not None:
                trace[i] += 8 * np.exp(-(T - onset - lag_s) ** 2 / (2 * 0.1 ** 2))
    ev = tg.select_events(pd.DataFrame(ev_rows), atr, "tuck")
    return atr, ev[ev["eligible"]].reset_index(drop=True), trace


def test_interval_jitter_stays_in_its_1s_interval_aligned_to_odor_onset():
    on = np.array([-7.95, -0.01, 0.0, 0.99, 9.5, 31.2])
    j = np.stack([tg.interval_jitter(on, np.random.default_rng(s)) for s in range(200)])
    assert (np.floor(j) == np.floor(on)).all()
    assert j.std(0).min() > 0.2


def test_partner_matrix_never_same_fly_and_minus1_for_single_fly_stratum():
    rows = [dict(cohort="odor10sp", group="trained", phase="testing", odor="A", fly_id=f, odor_dur_s=10.0,
                 has_abdomen=True) for f in ("a", "b", "c")]
    rows.append(dict(cohort="odor10sp", group="trained", phase="testing", odor="Z", fly_id="a", odor_dur_s=10.0,
                     has_abdomen=True))
    t = _trials(rows)
    P = tg.partner_matrix(t, n=50, seed=0)
    fl = t["fly_id"].to_numpy()
    assert P.shape == (50, 4)
    assert (fl[P[:, :3]] != fl[:3]).all()
    assert (P[:, 3] == -1).all()


def test_null_windows_take_partner_rows_and_nan_without_partner():
    trace = np.arange(3.0)[:, None] * np.ones((3, cd.N_FRAMES))
    out = tg.null_windows(trace, np.array([0, 2]), np.array([1.0, 1.0]), "abd_dist",
                          partners=np.array([[1, 0, -1]]), n_jitter=5, seed=0)
    assert np.allclose(out["shuffle_event"][0], 1.0) and np.isnan(out["shuffle_event"][1]).all()
    assert np.allclose(out["jitter_event"][0], 0.0) and np.allclose(out["jitter_event"][1], 2.0)
    assert out["shuffle_pooled"].shape == (1, 201) and out["jitter_pooled"].shape == (5, 201)


def test_powered_floor():
    assert not tg.powered(19, 30) and not tg.powered(20, 7) and tg.powered(20, 8)


def test_band_mean_pools_events_not_fly_means():
    v = np.vstack([np.zeros(201), np.full((3, 201), 4.0)])
    mean, lo, hi = tg.band(v, np.array(["a", "b", "b", "b"]), n_boot=200, seed=0)
    assert np.allclose(mean, 3.0)
    assert (lo <= mean + 1e-9).all() and (hi >= mean - 1e-9).all()


def test_vs_null_p_is_one_when_no_cluster_forms(monkeypatch):
    monkeypatch.setattr(tg.fs, "cluster_perm_test", lambda *a, **k: [])
    r = tg.vs_null(np.zeros((30, 201)), np.zeros((30, 201)), np.repeat(np.arange(10), 3), np.arange(30) // 2,
                   n_perm=10, seed=0)
    assert r["p"] == 1.0 and r["clusters"] == []
    assert (r["n_events"], r["n_trials"], r["n_flies"]) == (30, 15, 10)


def test_injected_200ms_abdomen_response_is_recovered_and_detected():
    atr, ev, trace = _synthetic(n_flies=24, lag_s=0.2, seed=1)
    r = tg.analyze_cell(tg.light_filter(trace), atr, ev, "abd_bend_rel", partners=tg.partner_matrix(atr, 20, 0),
                        n_jitter=20, n_boot=200, n_perm=1000, seed=0)
    t_peak, v_peak = tg.peak(r["mean"] - r["shuffle_mean"])
    assert abs(t_peak - 0.200) <= 0.025 and v_peak > 0
    assert r["vs_shuffle"]["p"] < 0.05
    assert any(c["start_s"] <= 0.2 <= c["stop_s"] for c in r["vs_shuffle"]["clusters"] if c["p"] < 0.05)


def test_shared_onset_locking_without_coupling_is_not_flagged_by_the_shuffle_null():
    flagged = 0
    for s in range(200):
        atr, ev, trace = _synthetic(n_flies=16, lag_s=None, seed=s)
        r = tg.analyze_cell(tg.light_filter(trace), atr, ev, "abd_bend_rel", partners=tg.partner_matrix(atr, 20, s),
                            n_jitter=2, n_boot=20, n_perm=500, seed=s)
        flagged += r["vs_shuffle"]["p"] < 0.05
    print("flagged", flagged)
    assert flagged <= 14


def test_compare_groups_detects_a_planted_group_difference():
    rng = np.random.default_rng(3)
    bump = 2.0 * np.exp(-(tg.TAU - 0.5) ** 2 / (2 * 0.2 ** 2))
    fa, fb = np.repeat(np.arange(12), 3), np.repeat(np.arange(12, 24), 3)
    r = tg.compare_groups(rng.normal(0, 1, (36, 201)) + bump, fa, np.arange(36),
                          rng.normal(0, 1, (36, 201)), fb, np.arange(36, 72), n_perm=1000, seed=0)
    assert r["p"] < 0.05 and r["effect"] > 0 and r["effect_lo"] > 0
    assert (r["n_events_a"], r["n_trials_a"], r["n_flies_a"], r["n_flies_b"]) == (36, 36, 12, 12)


def test_c1_style_uses_c1_baseline_and_event_sem():
    w = np.vstack([np.where(tg.TAU < -0.5, 0.0, 2.0), np.where(tg.TAU < -0.5, 0.0, 4.0)])
    m, sem = tg.c1_style(w)
    assert np.allclose(m[tg.TAU >= 0], 3.0) and np.allclose(sem[tg.TAU >= 0], 1.0)


# ---------------------------------------------------------------- Task 3: cells, checkpoints, Holm, build/analyze
FAST = pt.Params(n_boot=20, n_null=5, n_perm=50, seed=0)


def _window_of(onset, odor_s):
    return "before" if onset < 0 else "onset_0_3" if onset < 3 else "during" if onset < odor_s else "after"


def _synthetic_dataset(n_sens=16, seed=0):
    """16 Odor10sP flies (trained/control alternating) + ``n_sens`` Sensitivity flies, 4 shared odors, one
    trial per fly x odor (x phase for Sensitivity), one event of each kind per trial, N(0, 1) traces."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(16):
        for o in range(4):
            rows.append(dict(cohort="odor10sp", group="trained" if f % 2 == 0 else "control", phase="testing",
                             odor=f"odor{o}", fly_id=f"od{f}", odor_dur_s=10.0, has_abdomen=True))
    for f in range(n_sens):
        for ph in ("pretest", "testing"):
            for o in range(4):
                rows.append(dict(cohort="sensitivity", group="unstarved", phase=ph, odor=f"odor{o}",
                                 fly_id=f"se{f}", odor_dur_s=30.0, has_abdomen=True))
    trials = _trials(rows)
    ev = []
    for r in trials.itertuples():
        odor_s = cd.COHORTS[r.cohort].odor_s
        for kind, direction in (("extension", None), ("tuck", None), ("abd_move", "up"), ("abd_move", "down")):
            on = float(rng.uniform(-5, 8))
            ev.append(dict(trial_key=r.trial_key, kind=kind, direction=direction, onset_s=on,
                           window=_window_of(on, odor_s)))
    traces = {s: rng.normal(0, 1, (len(trials), cd.N_FRAMES)).astype(np.float32) for s in pt.SIGNALS}
    return trials, pd.DataFrame(ev), traces


def _c1_events(ev):
    """C1's columns for the first 10 eligible tucks and extensions of each C1 group's L trials."""
    ev = ev[ev["eligible"] & ev["trigger"].isin(["tuck", "extension"])]
    label = np.where(ev["cohort"].eq("sensitivity"), "Unstarved",
                     np.where(ev["group"].eq("trained"), "Odor10sP Trained", "Odor10sP Control"))
    ev = ev.assign(c1_group=label)
    out = []
    for (trig, g), sub in ev.groupby(["trigger", "c1_group"], sort=False):
        out.append(pd.DataFrame(dict(trial_key=sub["trial_key"], onset_s=sub["onset_s"], kind=trig, group=g,
                                     fly_id=sub["fly_id"])).head(10))
    return pd.concat(out, ignore_index=True)


def _run(tmp_path, **kw):
    trials, events, traces = _synthetic_dataset(**kw)
    atr, ev = pt.build(trials, events, out_dir=tmp_path / "out", data_dir=tmp_path / "data")
    return atr, ev, traces, dict(out_dir=tmp_path / "out", cache_dir=tmp_path / "cells", params=FAST, workers=1,
                                 c1_events=None)


def test_build_counts_every_selected_event_once(tmp_path):
    atr, ev, _, _ = _run(tmp_path)
    counts = pd.read_csv(tmp_path / "out" / "L_event_counts.csv")
    assert counts["n_events"].sum() == len(ev) and set(ev["trigger"]) == set(tg.TRIGGERS)
    assert {"phase", "n_trials", "n_flies"} <= set(counts.columns)
    assert (tmp_path / "data" / "L_events.parquet").exists() and (tmp_path / "data" / "L_trials.parquet").exists()


def test_plan_cells_mark_the_primary_cells_derived_from_primary(tmp_path, monkeypatch):
    atr, ev, _, _ = _run(tmp_path)
    cells = pt.plan_cells(atr, ev)
    assert pt.PRIMARY_GROUPS == ("odor10sp", *tg.SENS_GROUPS)
    assert {c["cell_id"] for c in cells if c["primary"]} == set(pt.primary_cell_ids()) == {
        f"{pt.PRIMARY[0]}|groups|{g}|all|{pt.PRIMARY[1]}" for g in pt.PRIMARY_GROUPS}
    assert all(c["signal"] == tg.MAIN[c["trigger"]] for c in cells if c["split"] in ("window", "odor"))
    assert {c["group"] for c in cells if c["split"] == "trained_vs_control"} == {"trained", "control"}
    assert all(c["signal"] == tg.CONTEXT[c["trigger"]] for c in cells if c["role"] == "context")
    assert len({c["figure"] for c in cells}) == 16
    monkeypatch.setattr(pt, "PRIMARY", ("extension", "abd_dist"))             # one switch moves the primary
    assert {c["cell_id"] for c in pt.plan_cells(atr, ev) if c["primary"]} == {
        f"extension|groups|{g}|all|abd_dist" for g in pt.PRIMARY_GROUPS}
    assert pt.control_check_id() == "extension|trained_vs_control|control|all|abd_dist"


def test_add_holm_corrects_within_each_family():
    t = pd.DataFrame(dict(family=["primary"] * 4 + ["L1_x"] * 3, p=[0.01, 0.04, 0.03, 0.02, 0.01, 0.02, 0.5]))
    assert np.allclose(pt.add_holm(t)["p_holm"], [0.04, 0.06, 0.06, 0.06, 0.03, 0.04, 0.5])


def test_cache_is_reset_when_parameters_change(tmp_path):
    pt.ensure_cache(tmp_path, pt.Params(n_boot=10), code="c")
    (tmp_path / "x.npz").write_bytes(b"0")
    pt.ensure_cache(tmp_path, pt.Params(n_boot=10), code="c")
    assert (tmp_path / "x.npz").exists()
    pt.ensure_cache(tmp_path, pt.Params(n_boot=20), code="c")
    assert not (tmp_path / "x.npz").exists()


def test_cache_is_reset_when_the_code_changes(tmp_path):
    src, cells = tmp_path / "triggered.py", tmp_path / "cells"
    src.write_text("A = 1\n")
    pt.ensure_cache(cells, pt.Params(), code=pt.code_hash([src]))
    (cells / "x.npz").write_bytes(b"0")
    pt.ensure_cache(cells, pt.Params(), code=pt.code_hash([src]))
    assert (cells / "x.npz").exists()
    src.write_text("A = 2\n")                                                 # a fix-loop edit
    pt.ensure_cache(cells, pt.Params(), code=pt.code_hash([src]))
    assert not (cells / "x.npz").exists()
    assert json.loads((cells / "_params.json").read_text())["code"] == pt.code_hash([src])
    assert [p.name for p in pt.CODE_FILES] == ["triggered.py", "per_triggered.py", "fly_stats.py"]
    assert all(p.exists() for p in pt.CODE_FILES)


def test_analyze_resumes_from_cached_cells(tmp_path, monkeypatch):
    atr, ev, traces, kw = _run(tmp_path)
    first = pt.analyze(atr, ev, traces, **kw)

    def boom(*a, **k):
        raise AssertionError("recomputed a cached cell")
    monkeypatch.setattr(pt.tg, "analyze_cell", boom)
    second = pt.analyze(atr, ev, traces, **kw)
    pd.testing.assert_frame_equal(first["L_tests"], second["L_tests"])


def test_analyze_holm_families_n_trials_and_the_control_check(tmp_path):
    atr, ev, traces, kw = _run(tmp_path)
    r = pt.analyze(atr, ev, traces, **{**kw, "c1_events": _c1_events(ev)})
    t, prim = r["L_tests"], r["L_primary"]
    fam = t[t["family"].eq("primary")]
    assert len(fam) == len(pt.PRIMARY_GROUPS) == 4 and fam["comparison"].eq("vs_shuffle_null").all()
    assert set(fam["group_a"]) == set(pt.PRIMARY_GROUPS) and fam["primary"].all() and t["primary"].sum() == 4
    jit = (t["trigger"].eq(pt.PRIMARY[0]) & t["split"].eq("groups") & t["signal"].eq(pt.PRIMARY[1])
           & t["group_a"].isin(pt.PRIMARY_GROUPS) & t["comparison"].eq("vs_jitter_null"))
    assert jit.sum() == 4 and t.loc[jit, "family"].eq(pt.FIGURE["groups"].format(trigger=pt.PRIMARY[0])).all()
    assert list(prim["group_a"]) == list(pt.PRIMARY_GROUPS)
    assert prim[["n_events_a", "n_trials_a", "n_flies_a", "jitter_p", "jitter_effect", "peak_s"]].notna().all().all()
    ctl = prim.set_index("group_a")["control_p"]
    assert pd.notna(ctl["odor10sp"]) and ctl.drop("odor10sp").isna().all()
    assert {"n_trials_a", "n_trials_b"} <= set(t.columns) & set(prim.columns) and (t["n_trials_a"] <= t["n_events_a"]).all()
    assert "n_trials" in r["L_underpowered_cells"].columns
    c1 = r["L5_comparison_with_C1"]
    want = _c1_events(ev).groupby(["kind", "group"])["trial_key"].nunique()
    assert {"c1_n_trials", "l_n_trials", "l_group"} <= set(c1.columns) and c1["l_n_trials"].gt(0).all()
    assert all(row.c1_n_trials == want[(row.trigger, row.c1_group)] for row in c1.itertuples())


def test_underpowered_cell_is_listed_and_not_tested(tmp_path):
    atr, ev, traces, kw = _run(tmp_path, n_sens=5)                       # every Sensitivity set: 5 flies < 8
    r = pt.analyze(atr, ev, traces, **kw)
    up = r["L_underpowered_cells"]                                       # also holds 0-event cells ("after" window)
    assert set(tg.SENS_GROUPS) <= set(up["group"]) and (up["n_trials"] <= up["n_events"]).all()
    assert up.loc[up["split"].eq("groups") & up["group"].isin(tg.SENS_GROUPS), "n_trials"].gt(0).all()
    t = r["L_tests"]
    assert not (t["group_a"].isin(tg.SENS_GROUPS) | t["group_b"].isin(tg.SENS_GROUPS)).any()
    assert (tmp_path / "out" / "L_underpowered_cells.csv").exists()


def test_between_tests_skip_after_window_underpowered_and_shared_flies():
    rng = np.random.default_rng(0)
    cells = [dict(cell_id=f"tuck|window|{g}|{w}|abd_bend_rel", figure="L3_tuck_by_window", trigger="tuck",
                  split="window", group=g, stratum=w, signal="abd_bend_rel", role="response", primary=False)
             for g in ("odor10sp", "sensitivity_pre", "sensitivity_post") for w in ("onset_0_3", "after", "before")]
    results = {c["cell_id"]: dict(powered=not (c["group"] == "sensitivity_post" and c["stratum"] == "before"),
                                  d_shuffle=rng.normal(size=(24, 201)), trial_rows=np.arange(24),
                                  flies=np.repeat(np.arange(8) + (0 if c["group"] == "odor10sp" else 100), 3))
               for c in cells}                                     # the two Sensitivity sets share flies 100-107
    out = pt.between_tests(results, cells, FAST)
    assert sorted((t["stratum"], t["group_a"], t["group_b"]) for t in out) == [
        ("before", "odor10sp", "sensitivity_pre"), ("onset_0_3", "odor10sp", "sensitivity_post"),
        ("onset_0_3", "odor10sp", "sensitivity_pre")]


def test_between_tests_add_the_control_only_check_to_l1():
    rng = np.random.default_rng(1)
    trig, sig = pt.PRIMARY
    flies = {"odor10sp": np.arange(16), "trained": np.arange(0, 16, 2), "control": np.arange(1, 16, 2),
             **{g: np.arange(100, 108) for g in tg.SENS_GROUPS}}
    cells = [dict(cell_id=f"{trig}|{sp}|{g}|all|{sig}", figure=pt.FIGURE[sp].format(trigger=trig), trigger=trig,
                  split=sp, group=g, stratum="all", signal=sig, role="response", primary=False)
             for sp, gs in (("groups", ("odor10sp", *tg.SENS_GROUPS)), ("trained_vs_control", ("trained", "control")))
             for g in gs]
    results = {c["cell_id"]: dict(powered=True, d_shuffle=rng.normal(size=(3 * len(flies[c["group"]]), 201)),
                                  flies=np.repeat(flies[c["group"]], 3),
                                  trial_rows=np.arange(3 * len(flies[c["group"]])))
               for c in cells}
    out = pd.DataFrame(pt.between_tests(results, cells, FAST))
    l1 = pt.FIGURE["groups"].format(trigger=trig)
    ctl = out[out["group_a"].eq("odor10sp_control")]
    assert sorted(ctl["group_b"]) == sorted(tg.SENS_GROUPS) and ctl["family"].eq(l1).all()
    assert out["figure"].eq(l1).sum() == 6                     # Odor10sP and its control, each vs the three sets
    assert out["figure"].eq(pt.FIGURE["trained_vs_control"].format(trigger=trig)).sum() == 1


# ---------------------------------------------------------------------------------------------- Task 4: figures
def _expected_figures():                     # a function: pt.primary_figure_name does not exist before Task 4
    return ({pt.primary_figure_name(), "L5_comparison_with_C1.png"} |
            {pt.FIGURE[s].format(trigger=t) + ".png" for s in pt.FIGURE for t in tg.TRIGGERS})


def _all_text(fig):
    return " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))


def test_plot_writes_every_figure_from_a_synthetic_run(tmp_path):
    atr, ev, traces, kw = _run(tmp_path, n_sens=5)
    pt.analyze(atr, ev, traces, **{**kw, "c1_events": _c1_events(ev)})
    paths = pt.plot(tmp_path / "out")
    want = _expected_figures()
    assert {p.name for p in paths} == want and len(want) == 18
    assert all(p.stat().st_size > 10_000 for p in paths)
    up = pd.read_csv(tmp_path / "out" / "L_underpowered_cells.csv")
    assert (up.loc[up["split"].eq("odor"), "action"] == "omitted (odor below floor)").all()


def test_figure_text_is_at_least_9pt_and_compared_panels_share_y(tmp_path):
    atr, ev, traces, kw = _run(tmp_path)
    r = pt.analyze(atr, ev, traces, **kw)
    fig = pt.fig_groups(r["L_curves"], r["L_tests"], "tuck", "groups")
    assert min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text()) >= 9
    n = len(tg.split_groups(atr, "groups"))                                  # Odor10sP + the three Sensitivity sets
    axes = [a for a in fig.axes if a.get_visible()]
    assert n == 4 and len(axes) % n == 0
    for row in range(len(axes) // n):
        assert len({axes[n * row + i].get_ylim() for i in range(n)}) == 1
    plt.close("all")


def test_underpowered_panel_is_greyed_and_labelled(tmp_path):
    atr, ev, traces, kw = _run(tmp_path, n_sens=5)                           # 20 tucks per pre / post set, 5 flies
    r = pt.analyze(atr, ev, traces, **kw)
    fig = pt.fig_groups(r["L_curves"], r["L_tests"], "tuck", "groups")
    assert any("underpowered (n = 20 events, 5 flies)" in a.get_title(loc="left") for a in fig.axes)
    plt.close("all")


def test_null_lines_carry_a_validated_grey_and_a_line_style(tmp_path, monkeypatch):
    # dataviz validator, 2026-12-11: node <dataviz base>/scripts/validate_palette.js "<colours>" --mode light --pairs all
    # (CVD separation / normal-vision floor lines; worst all-pairs dE):
    #   "#e87ba4,#9a9a9a"          CVD 3.6 (deutan) FAIL, normal 14.4 FAIL  -> trained panels cannot use NULL
    #   "#4f9fe0,#9a9a9a"          CVD 10.6 (protan) PASS, normal 12.5 FAIL -> control panels cannot use NULL
    #   "#e87ba4,#666666,#000000"  CVD 15.2 (protan) PASS, normal 25.0 PASS (trained: TEXT2 nulls, black bar / C1 line)
    #   "#4f9fe0,#666666,#000000"  CVD 19.8 (deutan) PASS, normal 21.1 PASS (control)
    #   "#1f6fb2,#666666"          CVD 12.1 (protan) PASS, normal 13.0 FAIL -> Odor10sP keeps NULL
    #   "#9f003e,#666666"          CVD 6.7 (deutan) WARN, normal 19.0 PASS  -> 3Oct July keeps NULL
    #   "#1f6fb2,#9a9a9a,#000000"  CVD 16.9 (protan) PASS, normal 20.3 PASS (Odor10sP)
    #   "#c4541a,#9a9a9a,#000000"  CVD 14.9 (deutan) PASS, normal 18.9 PASS (the Sensitivity sets, also in L5)
    #   "#9f003e,#9a9a9a,#000000"  CVD 22.9 (deutan) PASS, normal 29.7 PASS (3Oct July)
    # Every run ends "FAILED" only through the neutrals' chroma-floor FAIL (#9a9a9a, #666666, #000000) and #000000's
    # lightness-band FAIL, expected for greys and black; contrast WARN (< 3:1) for #e87ba4 2.69, #4f9fe0 2.85 and
    # #9a9a9a 2.81 is met by the group-labelled panel titles and the legend naming each null by its line style.
    assert pt.null_color("trained") == pt.null_color("control") == st.TEXT2
    assert all(pt.null_color(g) == st.NULL for g in ("odor10sp", "3oct_july", *tg.SENS_GROUPS))
    atr, ev, traces, kw = _run(tmp_path)
    r = pt.analyze(atr, ev, traces, **{**kw, "c1_events": _c1_events(ev)})
    figs = [pt.fig_primary(r["L_curves"], r["L_tests"]),
            pt.fig_groups(r["L_curves"], r["L_tests"], "tuck", "groups"),
            pt.fig_groups(r["L_curves"], r["L_tests"], "tuck", "trained_vs_control"),
            pt.fig_c1(r["L_curves"], r["L5_comparison_with_C1"])]
    style, seen = {"shuffle_null": "--", "jitter_null": ":"}, set()
    for fig in figs:
        for ax in fig.axes:
            for line in (ln for ln in ax.lines if ln.get_gid() in style):
                assert matplotlib.colors.to_hex(line.get_color()) == pt.null_color(ax.get_gid())
                assert line.get_linestyle() == style[line.get_gid()]
                seen.add((ax.get_gid(), line.get_gid()))
            assert all(c.get_hatch() for c in ax.collections if c.get_gid() == "shuffle_null_band")
    assert {("trained", "shuffle_null"), ("control", "jitter_null"), ("odor10sp", "shuffle_null"),
            ("sensitivity_pre", "jitter_null")} <= seen
    assert pt.TRIGGER_WORDS[pt.PRIMARY[0]] in _all_text(figs[0])
    monkeypatch.setattr(pt, "PRIMARY", ("extension", "abd_dist"))             # the one switch renames L0
    assert pt.primary_figure_name() == "L0_primary_extension_abd_dist.png"
    assert "a proboscis extension" in _all_text(pt.fig_primary(r["L_curves"], r["L_tests"]))
    plt.close("all")


def test_significance_label_stays_inside_the_axes_for_a_late_wide_cluster():
    # real-data review (Task 5): a cluster of 0..3 s put its p label left of the bar, past the y axis and over its ticks
    import types
    tau = np.linspace(-2, 3, 201)
    z = np.zeros(201)
    idx = {("tuck", "groups", "odor10sp", "all", "abd_dist", "observed"): pd.DataFrame(
        dict(t_s=tau, mean=z, lo=z - 1, hi=z + 1, n_events=30, n_trials=30, n_flies=12, powered=True))}
    v = types.SimpleNamespace(p_holm=0.019, best_start_s=-0.4, best_stop_s=3.0)
    tl = {("tuck", "groups", "odor10sp", "all", "abd_dist", "vs_shuffle_null"): v}
    fig, ax = plt.subplots(figsize=(3, 3))
    pt._draw_panel(ax, idx, tl, "tuck", "groups", "odor10sp", "all", "abd_dist")
    fig.canvas.draw()
    box = ax.get_window_extent()
    txt = [t for t in ax.texts if "p_holm" in t.get_text()][0]
    assert txt.get_window_extent().x0 >= box.x0 - 1
    plt.close("all")


# ---------------------------------------------------------------------------------------------- Analyses review round 2
def test_abdomen_panels_carry_the_pooled_median_over_events(tmp_path):
    # ruling R3: solid curve and tests stay the mean; abdomen panels add the pooled median as a thin line
    atr, ev, traces, kw = _run(tmp_path)
    r = pt.analyze(atr, ev, traces, **{**kw, "c1_events": _c1_events(ev)})
    c = r["L_curves"]
    med = c[c["curve"] == "observed_median"]
    assert len(med) and set(med["signal"]) <= {"abd_bend_rel", "abd_dist", "abd_speed"}
    assert not c[c["signal"].isin(["per_eu", "per_speed"])]["curve"].eq("observed_median").any()
    obs = c[c["curve"] == "observed"]
    assert set(med["signal"]) == set(obs.loc[obs["signal"].str.startswith("abd_"), "signal"])
    figs = [pt.fig_primary(c, r["L_tests"]),
            pt.fig_groups(c, r["L_tests"], "tuck", "groups"),
            pt.fig_groups(c, r["L_tests"], "abd_up", "groups"),
            pt.fig_c1(c, r["L5_comparison_with_C1"])]
    n_med = 0
    for fig in figs:
        for ax in fig.axes:
            has_obs = any(ln.get_gid() == "observed" for ln in ax.lines)
            powered = bool(ax.collections) and any(co.get_gid() == "observed_band" for co in ax.collections)
            lines = [ln for ln in ax.lines if ln.get_gid() == "observed_median"]
            if powered and ax.get_ylabel().startswith("abdomen") or lines:
                n_med += len(lines)
            assert has_obs or not lines
    assert n_med > 0
    assert "pooled median over events" in _all_text(figs[0])
    # an observed_median line sits in every abdomen-signal panel of the tuck figure's response rows
    fig = figs[1]
    abd_rows = [a for a in fig.axes if a.get_ylabel().startswith("abdomen") and a.get_visible()]
    assert abd_rows and all(any(ln.get_gid() == "observed_median" for ln in a.lines)
                            for a in abd_rows if any(co.get_gid() == "observed_band" for co in a.collections))
    plt.close("all")


def test_c1_comparison_figure_draws_no_jitter_null(tmp_path):
    atr, ev, traces, kw = _run(tmp_path)
    r = pt.analyze(atr, ev, traces, **{**kw, "c1_events": _c1_events(ev)})
    fig = pt.fig_c1(r["L_curves"], r["L5_comparison_with_C1"])
    assert not [ln for ax in fig.axes for ln in ax.lines if ln.get_gid() == "jitter_null"]
    assert [ln for ax in fig.axes for ln in ax.lines if ln.get_gid() == "c1_circular_null"]
    plt.close("all")


def test_odor10sp_caption_names_trained_and_control_pooled():
    assert "trained-starved" not in pt._SENS_NOTE
    assert "starved-after-training (trained + control) vs unstarved-naive" in pt._SENS_NOTE


def test_p_labels_never_round_a_significant_p_up_to_0_05():
    assert pt._fmt_p(0.049975) != "p_holm = 0.050" and "0.0499" in pt._fmt_p(0.049975)
    assert pt._fmt_p(0.0004) == "p_holm < 0.001"
    assert pt._fmt_p(0.019).endswith("0.0190") or "0.019" in pt._fmt_p(0.019)


def test_fallback_significance_label_has_a_white_box_over_the_data():
    import types
    tau = np.linspace(-2, 3, 201)
    z = np.zeros(201)
    idx = {("tuck", "groups", "odor10sp", "all", "abd_speed", "observed"): pd.DataFrame(
        dict(t_s=tau, mean=z, lo=z - 1, hi=z + 1, n_events=30, n_trials=30, n_flies=12, powered=True))}
    v = types.SimpleNamespace(p_holm=0.021, best_start_s=-1.9, best_stop_s=2.99)
    tl = {("tuck", "groups", "odor10sp", "all", "abd_speed", "vs_shuffle_null"): v}
    fig, ax = plt.subplots(figsize=(3, 3))
    pt._draw_panel(ax, idx, tl, "tuck", "groups", "odor10sp", "all", "abd_speed")
    txt = [t for t in ax.texts if "p_holm" in t.get_text()][0]
    patch = txt.get_bbox_patch()
    assert patch is not None and matplotlib.colors.to_hex(patch.get_facecolor()) == "#ffffff"
    plt.close("all")


# ---------------------------------------------------------------------------------------------- Analyses review round 3
@pytest.fixture
def plot_rc():
    """The settings `per_triggered.py plot` draws with: matplotlib's defaults (DejaVu Sans, 100 dpi). conftest imports
    envelope_visuals, which switches the whole suite to Arial at 300 dpi, where a p label measures narrower."""
    keys = ("figure.dpi", "font.family", "font.sans-serif", "font.size")
    with matplotlib.rc_context({k: matplotlib.rcParamsDefault[k] for k in keys}):
        yield


def _label_case(layout, key, curves, p, start, stop):
    """One powered panel with a significance bar, drawn in a real figure layout ("L3": 4 x 4, "L1": 4 x 3) or a narrow
    3-inch figure, then given its y-limits as the figure functions do."""
    import types
    tau = np.linspace(-2, 3, 201)
    idx = {(*key, name): pd.DataFrame(dict(t_s=tau, mean=m, lo=lo, hi=hi, n_events=30, n_trials=30, n_flies=12,
                                           powered=True))
           for name, (m, lo, hi) in curves.items()}
    tl = {(*key, "vs_shuffle_null"): types.SimpleNamespace(p_holm=p, best_start_s=start, best_stop_s=stop)}
    if layout == "narrow":
        fig, ax = plt.subplots(figsize=(3, 3))
    else:
        fig, axes = pt._new_figure(4, {"L3": 4, "L1": 3}[layout], "title", "subtitle")
        ax = axes[-1][0]
    rng = pt._draw_panel(ax, idx, tl, *key)
    pt._set_ylim([ax], [rng])
    fig.canvas.draw()
    labels = [t for t in ax.texts if t.get_text().startswith("p_holm")]
    assert len(labels) == 1
    return fig, ax, labels[0]


@pytest.mark.parametrize("layout", ["L3", "narrow"])
def test_four_digit_p_label_left_of_a_wide_bar_starts_inside_the_axes(layout, plot_rc):
    # review round 3: 'p_holm = 0.0135' left of a -0.25..3.0 s bar ran past the left spine and blanked it (L3 extension,
    # 'before odor' panels): the label width was a fixed 1.7 s, but a 4-digit p is wider
    z = np.zeros(201)
    key = ("extension", "window", "sensitivity_pre", "before", "abd_bend_rel")
    fig, ax, txt = _label_case(layout, key, {"observed": (z, z - 1, z + 1)}, 0.0135, -0.25, 3.0)
    box = ax.get_window_extent()
    assert txt.get_text() == "p_holm = 0.0135"
    assert txt.get_window_extent().x0 >= box.x0
    patch = txt.get_bbox_patch().get_window_extent()                 # the white box, not only the glyphs
    assert box.x0 <= patch.x0 and patch.x1 <= box.x1
    plt.close("all")


@pytest.mark.parametrize("layout", ["L1", "narrow"])
def test_fallback_p_label_sits_below_every_drawn_line(layout, plot_rc):
    # review round 3: with no room beside the bar the label went to y = 0.10 of the axes, and its white box hid the
    # pooled-median line from about 1.3 to 3 s (L1 extension, row 'abdomen speed', panel Odor10sP)
    z = np.zeros(201)
    key = ("extension", "groups", "odor10sp", "all", "abd_speed")
    curves = {"observed": (z + 20, z + 12, z + 28), "observed_median": (z + 5, z + 5, z + 5),   # median = lowest line
              "shuffle_null": (z + 14, z + 10, z + 18), "jitter_null": (z + 16, z + 16, z + 16)}
    fig, ax, txt = _label_case(layout, key, curves, 0.021, -0.55, 2.97)
    lab = txt.get_bbox_patch().get_window_extent()
    box = ax.get_window_extent()
    assert box.x0 <= lab.x0 and lab.x1 <= box.x1 and box.y0 <= lab.y0
    drawn = [ln for ln in ax.lines if ln.get_gid() not in (None, "significance_bar")]   # gid None: onset / zero lines
    assert {ln.get_gid() for ln in drawn} == {"observed", "observed_median", "shuffle_null", "jitter_null"}
    for ln in drawn:
        y = ln.get_transform().transform(ln.get_xydata())[:, 1]
        assert lab.y1 < np.nanmin(y) or lab.y0 > np.nanmax(y), ln.get_gid()
    for co in ax.collections:                                         # the observed and shuffle-null bands too
        y = np.concatenate([co.get_transform().transform(pa.vertices)[:, 1] for pa in co.get_paths()])
        assert lab.y1 < np.nanmin(y), co.get_gid()
    bar = [ln for ln in ax.lines if ln.get_gid() == "significance_bar"][0]
    bar_top = bar.get_transform().transform(bar.get_xydata())[:, 1].max() + bar.get_linewidth() / 2 * fig.dpi / 72
    assert lab.y0 >= bar_top                                         # the label sits above the bar, not on it
    plt.close("all")


@pytest.mark.parametrize("layout", ["L1", "L3", "narrow"])
@pytest.mark.parametrize("start, stop, side", [(-1.5, 0.0, "right"), (2.4, 3.0, "left")])
def test_p_label_beside_the_bar_clears_the_bottom_spine(layout, start, stop, side, plot_rc):
    # review round 3, check of the redrawn PNGs: a label centred on a bar at 3 % of the axes height reached 2.8 px below
    # the axes, and its white box blanked the bottom spine and the tick under it (L1 abd_down, pre and pooled panels).
    # The left-of-bar case starts at 2.4 s: a label left of a bar from 1.0 s would cross the event-onset line, so it
    # now goes above the bar (test_p_label_keeps_off_the_event_onset_line); 2.4 s leaves room left of the bar and
    # right of 0 s for the widest (narrow-figure) label, 2.24 s with its box
    z = np.zeros(201)
    key = ("abd_down", "groups", "sensitivity_pre", "all", "per_eu")
    fig, ax, txt = _label_case(layout, key, {"observed": (z, z - 1, z + 1)}, 0.045, start, stop)
    assert (txt.get_ha(), txt.get_va()) == ({"right": "left", "left": "right"}[side], "center")   # beside the bar
    box = ax.get_window_extent()
    spine_top = box.y0 + ax.spines["bottom"].get_linewidth() / 2 * fig.dpi / 72
    assert txt.get_bbox_patch().get_window_extent().y0 >= spine_top
    bar = [ln for ln in ax.lines if ln.get_gid() == "significance_bar"][0]
    bar_y = bar.get_transform().transform(bar.get_xydata())[:, 1]
    assert bar_y.min() - bar.get_linewidth() / 2 * fig.dpi / 72 >= spine_top
    plt.close("all")


@pytest.mark.parametrize("layout", ["L1", "L3", "narrow"])
@pytest.mark.parametrize("start, stop", [(-2.0, -0.35), (0.075, 2.275), (1.35, 2.275), (0.05, 3.0)])
def test_p_label_keeps_off_the_event_onset_line(layout, start, stop, plot_rc):
    # review round 3, check of the redrawn PNGs: a label beside a bar that ends just before 0 s (L1 abd_down, -2.0 to
    # -0.35 s) or starts just after it (L3 tuck onset window, L2 extension control, L1 extension post) put its white box
    # over the foot of the event-onset line in 12 panels. The label keeps off that line, and stays inside the axes,
    # above the bottom spine, off the bar and below the data.
    z = np.zeros(201)
    key = ("abd_down", "groups", "sensitivity_pre", "all", "per_eu")
    fig, ax, txt = _label_case(layout, key, {"observed": (z, z - 1, z + 1)}, 0.0285, start, stop)
    lab = txt.get_bbox_patch().get_window_extent()
    box = ax.get_window_extent()
    onset = [ln for ln in ax.lines if ln.get_gid() is None and np.allclose(np.asarray(ln.get_xdata(), float), 0.0)]
    assert len(onset) == 1                                           # the event-onset line, x = 0 s
    x_on = ax.transData.transform((0.0, 0.0))[0]
    half = onset[0].get_linewidth() / 2 * fig.dpi / 72
    assert lab.x1 <= x_on - half or lab.x0 >= x_on + half
    assert box.x0 <= lab.x0 and lab.x1 <= box.x1
    assert lab.y0 >= box.y0 + ax.spines["bottom"].get_linewidth() / 2 * fig.dpi / 72
    bar = [ln for ln in ax.lines if ln.get_gid() == "significance_bar"][0]
    bxy = bar.get_transform().transform(bar.get_xydata())
    bw = bar.get_linewidth() / 2 * fig.dpi / 72
    assert (lab.x1 <= bxy[:, 0].min() or lab.x0 >= bxy[:, 0].max()
            or lab.y0 >= bxy[:, 1].max() + bw or lab.y1 <= bxy[:, 1].min() - bw)      # not on the bar
    obs = [ln for ln in ax.lines if ln.get_gid() == "observed"][0]
    assert lab.y1 < obs.get_transform().transform(obs.get_xydata())[:, 1].min()
    band = np.concatenate([co.get_transform().transform(pa.vertices)[:, 1] for co in ax.collections
                           for pa in co.get_paths()])
    assert lab.y1 < band.min()
    plt.close("all")


def test_group_titles_carry_the_month_free_cohort_label():
    """Fix1212: L's panel titles come from cd.COHORTS and never carry a month tag; dates come from the data."""
    import re
    for g in ("odor10sp", "sensitivity"):
        title = pt.group_label(g)
        assert title == cd.COHORTS[g].label
        assert not re.search(r"\((Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\)", title)
    assert pt.group_label("odor10sp") == "Starved · Odor10sP"
    assert pt.group_label("sensitivity") == "Unstarved · Sensitivity"


def test_triggered_code_has_no_typed_test_dates():
    """Fix1212: no hand-typed 2026 dates or month words in L's code; cd.date_range_text supplies dates."""
    import pathlib, re
    root = pathlib.Path(__file__).resolve().parents[1]
    for rel in ("scripts/analysis/per_triggered.py", "src/per_analysis/triggered.py"):
        text = (root / rel).read_text()
        assert not re.search(r"\b20\d\d-\d\d-\d\d\b|\b(Oct|Nov|Dec)\b", text), rel
