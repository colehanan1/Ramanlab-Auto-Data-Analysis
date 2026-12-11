"""Tests for per_analysis.triggered (branch L: event-triggered averages at 40 fps)."""
import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import triggered as tg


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
