"""M: per-trial lead-lag between abdomen and proboscis (spec §10)."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from per_analysis import abdomen_phase as ap
from per_analysis import coupling_data as cd
from per_analysis import leadlag as ll

FPS = 40.0


def test_branch0_interface_contract():
    from per_analysis import fig_style as fst
    from per_analysis import fly_stats as fs
    assert (cd.FPS, cd.PRE_S, cd.POST_S, cd.N_FRAMES, cd.ONSET_FRAME) == (40.0, 10.0, 35.0, 1800, 400)
    assert cd.T.shape == (1800,) and cd.T[0] == -10.0 and cd.T[400] == 0.0
    assert {"odor10sp", "sensitivity", "3oct_july"} <= set(cd.COHORTS)
    assert cd.SENSITIVITY_SETS == {"pre": ("pretest",), "post": ("testing",), "pooled": ("pretest", "testing")}
    assert set(cd.SENSITIVITY_SET_LABELS) == set(cd.SENSITIVITY_SETS)
    for fn, names in [(cd.load_trials, ["cohorts"]), (cd.load_traces, ["keys", "signals"]),
                      (cd.load_events, ["kinds"]), (cd.starved_contrast_mask, ["trials"]),
                      (cd.sensitivity_set_mask, ["trials", "which", "cohorts"]),
                      (cd.contrast_set_mask, ["trials", "which"]), (cd.window_of, ["t_s", "odor_s"]),
                      (fs.hier_bootstrap, ["values", "flies", "stat", "n_boot", "seed"]),
                      (fs.hier_ci, ["values", "flies", "level"]),
                      (fs.fly_perm_test, ["values", "flies", "labels", "n_perm", "strata", "seed"]),
                      (fs.fly_sign_flip, ["values", "flies", "n_perm", "seed"]),
                      (fs.cluster_perm_test, ["a", "flies_a", "b", "flies_b", "n_perm", "threshold", "tail", "seed"]),
                      (fs.matched_shuffle_partner, ["trials", "by", "seed"])]:
        assert set(names) <= set(inspect.signature(fn).parameters), fn.__name__
    assert callable(fs.holm)
    for name in ("ABD", "PER", "TEXT", "TEXT2", "NULL", "GROUP", "CATEGORICAL", "ALL_PAIRS_SLOTS", "figure_header",
                 "n_text", "style_axes", "save"):
        assert hasattr(fst, name), name


def _ramp(onset, *, ramp_s=0.3, amp=1.0, noise=0.0, seed=0, n=1800):
    t = -10.0 + np.arange(n) / FPS
    y = amp * np.clip((t - onset) / ramp_s, 0.0, 1.0)
    return y + (np.random.default_rng(seed).normal(0, noise, n) if noise else 0.0)


def test_fit_onset_finds_subframe_onset_of_ramp_then_plateau():
    for true in (2.0, 2.0 + 0.4 / FPS, 2.0 - 0.7 / FPS):
        for det in (true - 4 / FPS, true + 3 / FPS):            # detector a few frames off
            f = ll.fit_onset(_ramp(true), det)
            assert f.ok and f.reason == ""
            assert abs(f.onset_s - true) * FPS <= 0.1


def test_fit_onset_fast_downward_step_even_with_a_late_detector():
    for det in (1.0, 1.0 + 8 / FPS):                            # 3-frame drop; detector 0 or 8 frames late
        f = ll.fit_onset(_ramp(1.0, ramp_s=0.075, amp=-0.4), det)
        assert f.ok and f.slope < 0 and abs(f.onset_s - 1.0) * FPS <= 0.1


def test_fit_onset_unbiased_under_noise():
    err = [ll.fit_onset(_ramp(5.0, amp=0.5, noise=0.03, seed=s), 5.0).onset_s - 5.0 for s in range(200)]
    assert abs(np.mean(err)) * FPS <= 0.25


def test_fit_onset_rejects_noise_and_constant():
    fits = [ll.fit_onset(np.random.default_rng(s).normal(0, 0.05, 1800), 5.0) for s in range(100)]
    assert np.mean([f.ok for f in fits]) <= 0.10
    assert all(f.reason == "dbic_below" and f.dbic < ll.DBIC_MIN for f in fits if not f.ok)
    g = ll.fit_onset(np.ones(1800), 5.0)
    assert not g.ok and g.reason == "flat"


def test_fit_onset_dbic_matches_definition():
    y = _ramp(3.0, amp=0.5, noise=0.05, seed=3)
    f = ll.fit_onset(y, 3.0)
    t = -10.0 + np.arange(1800) / FPS
    m = (t >= f.t_start - 1e-9) & (t <= f.t_end + 1e-9) & np.isfinite(y)
    fit = f.level + f.slope * np.clip(t[m] - f.onset_s, 0, None)
    rss1, rss0 = np.sum((y[m] - fit) ** 2), np.sum((y[m] - y[m].mean()) ** 2)
    assert f.n == m.sum()
    assert f.dbic == pytest.approx(m.sum() * np.log(rss0 / rss1) - 2 * np.log(m.sum()), rel=1e-6)


def test_fit_onset_rejects_sparse_window():            # Review Focus 1
    y = _ramp(3.0)
    i0 = int(round(13.0 * FPS))
    y[i0 - 20:i0 - 7] = np.nan                         # 13 of 41 window samples missing (32 %)
    f = ll.fit_onset(y, 3.0)
    assert not f.ok and f.reason == "insufficient_data"


def test_fit_onset_clips_at_trace_edges():             # Review Focus 2
    f = ll.fit_onset(_ramp(-9.9), -9.9)                # 16 of 41 window samples before the trace
    assert not f.ok and f.reason == "insufficient_data"
    g = ll.fit_onset(_ramp(34.6, ramp_s=0.2), 34.6)    # 5 of 41 samples past the end (12 %)
    assert g.ok and abs(g.onset_s - 34.6) * FPS <= 0.1


def test_fit_onset_refuses_detector_onsets_outside_the_trace():   # Review Focus 2
    y = _ramp(5.0, amp=0.5, noise=0.01, seed=4)        # a real ramp at +5 s that a wrapped window would find
    for det in (-25.0, -11.0, 37.0):                   # detector events span about -30..+40 s (plan 0 note 3)
        f = ll.fit_onset(y, det)
        assert not f.ok and f.reason == "insufficient_data" and np.isnan(f.onset_s)


def _ev(rows):
    df = pd.DataFrame(rows, columns=["trial_key", "kind", "onset_s", "onset_ref_s", "fit_ok", "direction", "window"])
    return df.assign(event_id=np.arange(len(df)))


def test_pair_events_nearest_onset_and_lag_sign():
    ev = _ev([("k1", "tuck", 2.0, 2.01, True, None, "onset_0_3"),
              ("k1", "abd_move", 1.7, 1.72, True, "down", "onset_0_3"),
              ("k1", "abd_move", 2.6, 2.60, True, "up", "onset_0_3"),
              ("k2", "abd_move", 2.0, 2.00, True, "up", "onset_0_3")])     # other trial: never paired
    p = ll.pair_events(ev)
    assert list(p.columns) == ll.PAIR_COLUMNS and len(p) == 1
    r = p.iloc[0]
    assert r.status == "kept" and r.kept and r.abd_direction == "down"
    assert r.det_lag_s == pytest.approx(-0.3) and r.lag_s == pytest.approx(1.72 - 2.01)   # < 0: abdomen first


def test_pair_events_tolerance_tie_and_failures():
    ev = _ev([("k", "extension", 10.0, 10.0, True, None, "during"),
              ("k", "abd_move", 11.2, 11.2, True, "up", "during"),           # 1.2 s away: no pair
              ("k", "extension", 20.0, 20.0, True, None, "after"),
              ("k", "abd_move", 19.5, 19.5, True, "up", "after"),            # tie at 0.5 s: earlier wins
              ("k", "abd_move", 20.5, 20.5, False, "down", "after"),
              ("k", "tuck", 30.0, 30.0, False, None, "after"),
              ("k", "abd_move", 30.1, 30.1, False, "down", "after"),
              ("k", "tuck", 25.0, 25.0, False, None, "after"),
              ("k", "abd_move", 25.2, 25.2, True, "up", "after"),
              ("k", "tuck", 5.0, 5.0, True, None, "after"),
              ("k", "abd_move", 5.3, 5.3, False, "up", "after")])
    p = ll.pair_events(ev).set_index("per_onset_s")
    assert p.loc[10.0, "status"] == "no_abdomen_onset" and np.isnan(p.loc[10.0, "lag_s"])
    assert p.loc[20.0, "abd_onset_s"] == 19.5 and p.loc[20.0, "status"] == "kept"
    assert p.loc[30.0, "status"] == "both_fits_failed" and not p.loc[30.0, "kept"]
    assert np.isnan(p.loc[30.0, "lag_s"]) and p.loc[30.0, "det_lag_s"] == pytest.approx(0.1)
    assert p.loc[25.0, "status"] == "per_fit_failed" and p.loc[5.0, "status"] == "abd_fit_failed"


def test_refine_events_fits_per_on_per_eu_and_moves_on_bend():
    t = cd.T
    tr = dict(keys=np.array(["k"]), per_eu=(-0.4 * np.clip((t - 2.0) / 0.1, 0, 1))[None],
              abd_bend=(20.0 * np.clip((t - 1.5) / 0.4, 0, 1))[None])
    ev = pd.DataFrame(dict(trial_key=["k", "k", "zz"], kind=["tuck", "abd_move", "tuck"], onset_s=[2.05, 1.45, 3.0]))
    r = ll.refine_events(ev, tr)
    assert r.loc[0, "fit_ok"] and r.loc[0, "onset_ref_s"] == pytest.approx(2.0, abs=0.1 / FPS)
    assert r.loc[1, "fit_ok"] and r.loc[1, "onset_ref_s"] == pytest.approx(1.5, abs=0.1 / FPS)
    assert not r.loc[2, "fit_ok"] and r.loc[2, "fit_reason"] == "no_trace"


def test_event_counts_long_format():
    tr = pd.DataFrame(dict(trial_key=["k1", "k2"], cohort=["odor10sp", "sensitivity"], phase="testing",
                           group=["control", "unstarved"], fly_id=["f1", "f2"]))
    pairs = pd.DataFrame(dict(trial_key=["k1", "k1", "k2"], kind=["tuck", "tuck", "extension"],
                              status=["kept", "abd_fit_failed", "kept"]))
    refined = pd.DataFrame(dict(trial_key=["k1", "k2", "k2"], kind="abd_move", fit_ok=[True, False, False],
                                fit_reason=["", "dbic_below", "insufficient_data"]))
    outside = pd.DataFrame(dict(trial_key=["k1", "k2"], kind=["tuck", "abd_move"], onset_s=[-25.0, 37.0]))
    c = ll.event_counts(pairs, refined, tr, outside=outside)
    assert list(c.columns) == ll.COUNT_COLUMNS

    def n(**k):
        return int(c.loc[np.logical_and.reduce([c[a] == b for a, b in k.items()]), "n_events"].sum())
    assert n(cohort="odor10sp", kind="tuck", status="kept") == 1
    assert n(cohort="odor10sp", kind="tuck", status="abd_fit_failed") == 1
    assert n(cohort="odor10sp", kind="abd_move", status="fit_ok") == 1
    assert n(cohort="sensitivity", kind="abd_move", status="dbic_below") == 1
    assert n(cohort="odor10sp", kind="tuck", status=ll.OUTSIDE_TRACE) == 1          # Review Focus 2
    assert n(cohort="sensitivity", kind="abd_move", status=ll.OUTSIDE_TRACE) == 1
    assert ll.event_counts(pairs, refined, tr).status.ne(ll.OUTSIDE_TRACE).all()


@pytest.mark.parametrize("m,lo,hi,want", [
    (-20, -60, 30, "simultaneous within resolution"), (49.9, 10, 90, "simultaneous within resolution"),
    (-49.9, -90, -10, "simultaneous within resolution"), (50, 10, 90, "PER first"),       # both sides of ±50
    (-50, -90, -10, "abdomen first"), (-50, -90, 5, "unresolved"), (120, 60, 180, "PER first"),
    (np.nan, np.nan, np.nan, "not estimated")])
def test_lag_verdict(m, lo, hi, want):
    assert ll.lag_verdict(m, lo, hi) == want


def _nested(n_flies, per_fly, mu_s, fly_sd, ev_sd, seed, prefix="f"):
    rng = np.random.default_rng(seed)
    flies = np.array([f"{prefix}{i}" for i in range(n_flies)]).repeat(per_fly)
    lags = mu_s + rng.normal(0, fly_sd, n_flies).repeat(per_fly) + rng.normal(0, ev_sd, n_flies * per_fly)
    return lags, flies


def test_lag_summary_estimates_and_fractions():
    lags, flies = _nested(20, 6, -0.12, 0.02, 0.04, 0)
    s = ll.lag_summary(lags, flies, n_boot=500)
    assert list(s) == ll.SUMMARY_KEYS and not s["underpowered"] and (s["n"], s["n_flies"]) == (120, 20)
    assert s["median_ms"] == pytest.approx(np.median(lags) * 1000) and abs(s["median_ms"] + 120) < 30
    assert s["ci_lo_ms"] < s["median_ms"] < s["ci_hi_ms"]
    assert s["frac_abd_first"] == pytest.approx(np.mean(lags <= -0.05))
    assert s["frac_abd_first"] + s["frac_simultaneous"] + s["frac_per_first"] == pytest.approx(1.0)
    assert s["verdict"] == "abdomen first"


def test_lag_summary_ci_is_fly_level():                 # trials of one fly are not independent
    lags, flies = _nested(10, 10, 0.0, 0.10, 0.005, 1)
    s = ll.lag_summary(lags, flies, n_boot=1000)
    naive = np.percentile([np.median(np.random.default_rng(i).choice(lags, lags.size)) for i in range(1000)],
                          [2.5, 97.5]) * 1000
    assert (s["ci_hi_ms"] - s["ci_lo_ms"]) > 1.5 * (naive[1] - naive[0])


def test_lag_summary_underpowered_has_no_estimate():    # Review Focus 3
    for n_flies, per in ((7, 10), (10, 1)):
        lags, flies = _nested(n_flies, per, 0.0, 0.01, 0.01, 2)
        s = ll.lag_summary(lags, flies, n_boot=100)
        assert s["underpowered"] and np.isnan(s["median_ms"]) and np.isnan(s["ci_lo_ms"])
        assert s["verdict"] == f"underpowered (n = {n_flies * per} events, {n_flies} flies)"
    e = ll.lag_summary(np.array([]), np.array([]), n_boot=100)
    assert e["underpowered"] and e["n"] == 0


def test_odor_adjusted_removes_odor_medians():
    out = ll.odor_adjusted(np.array([0.1, 0.2, 0.3, -0.5, -0.4]), np.array(["a", "a", "a", "b", "b"]))
    np.testing.assert_allclose(out, [-0.1, 0.0, 0.1, -0.05, 0.05])


def test_hier_bootstrap_accepts_an_index_statistic():   # contract for median_diff_stat
    from per_analysis import fly_stats as fs
    flies = np.repeat([f"f{i}" for i in range(10)], 4)
    lag = np.where(np.arange(40) % 2 == 0, 0.0, -0.1)
    boot = fs.hier_bootstrap(np.arange(40, dtype=float), flies, stat=ll.median_diff_stat(lag, np.arange(40) % 2 == 1),
                             n_boot=200, seed=0)
    assert np.shape(boot) == (200,) and np.allclose(np.nanmedian(boot), -0.1)


def _two(a, fa, b, fb):
    return np.r_[a, b], np.r_[fa, fb], np.r_[["a"] * a.size, ["b"] * b.size]


def test_group_test_detects_shift_and_is_calibrated():
    a, fa = _nested(12, 6, -0.15, 0.02, 0.04, 3)
    b, fb = _nested(12, 6, 0.0, 0.02, 0.04, 4, prefix="g")
    r = ll.group_test(*_two(a, fa, b, fb), order=("a", "b"), n_boot=500, n_perm=2000)
    assert list(r) == ll.GROUP_TEST_KEYS and r["tested"] and r["p_perm"] < 0.01 and r["diff_basis"] == "raw"
    assert abs(r["diff_ms"] + 150) < 40 and r["diff_hi_ms"] < 0
    ps = []
    for s in range(30):
        a, fa = _nested(12, 6, 0.0, 0.02, 0.04, 100 + s)
        b, fb = _nested(12, 6, 0.0, 0.02, 0.04, 200 + s, prefix="g")
        ps.append(ll.group_test(*_two(a, fa, b, fb), order=("a", "b"), n_boot=50, n_perm=500, seed=s)["p_perm"])
    assert np.mean(np.array(ps) < 0.05) <= 0.2


def test_group_test_skips_underpowered_group():         # Review Focus 3
    a, fa = _nested(12, 6, 0.0, 0.02, 0.04, 6)
    b, fb = _nested(5, 6, 0.0, 0.02, 0.04, 7, prefix="g")
    r = ll.group_test(*_two(a, fa, b, fb), order=("a", "b"), n_boot=100, n_perm=100)
    assert not r["tested"] and np.isnan(r["p_perm"]) and r["note"].startswith("underpowered")


def test_group_test_odor_adjusted_diff_ignores_the_odor_mix():   # issue 5: report what is tested
    shift = {"o1": -0.2, "o2": 0.2}                                 # odors differ, groups do not
    oa = np.tile(["o1", "o1", "o1", "o2"], 24)                      # 12 flies x 8 events: a is 75 % o1,
    ob = np.tile(["o1", "o2", "o2", "o2"], 24)                      # b is 25 % o1
    cover, diffs = [], []
    for s in range(20):
        a, fa = _nested(12, 8, 0.0, 0.01, 0.03, 300 + s)
        b, fb = _nested(12, 8, 0.0, 0.01, 0.03, 400 + s, prefix="g")
        a, b = a + np.vectorize(shift.get)(oa), b + np.vectorize(shift.get)(ob)
        r = ll.group_test(*_two(a, fa, b, fb), order=("a", "b"), odor=np.r_[oa, ob], n_boot=200, n_perm=200, seed=s)
        cover.append(r["diff_lo_ms"] <= 0 <= r["diff_hi_ms"])
        diffs.append(r["diff_ms"])
    assert r["diff_basis"] == "odor-adjusted" and r["raw_median_a_ms"] < -150 and r["raw_median_b_ms"] > 150
    assert abs(np.mean(diffs)) < 10 and np.mean(cover) >= 0.8
    raw = ll.group_test(*_two(a, fa, b, fb), order=("a", "b"), n_boot=200, n_perm=200)
    assert raw["diff_basis"] == "raw" and raw["diff_ms"] < -300   # without odor= the mix alone moves the medians


def test_window_test_paired_within_fly():
    rng = np.random.default_rng(8)
    flies = np.repeat([f"f{i}" for i in range(12)], 6)
    win = np.tile(["before", "before", "before", "onset_0_3", "during", "during"], 12)
    lags = (rng.normal(0, 0.02, 72) + np.where(win == "before", 0.0, -0.10)
            + np.repeat(rng.normal(0, 0.1, 12), 6))
    r = ll.window_test(lags, flies, win, n_boot=500, n_perm=2000)
    assert list(r) == ll.WINDOW_TEST_KEYS and r["tested"] and r["n_flies"] == 12 and r["p_signflip"] < 0.01
    assert abs(r["diff_ms"] + 100) < 25 and r["diff_hi_ms"] < 0
    keep = ~((flies == "f0") & (win != "before"))       # f0 has no "during" events left
    assert ll.window_test(lags[keep], flies[keep], win[keep], n_boot=100, n_perm=100)["n_flies"] == 11


def _sync_data(n_trials, rng, *, locked, n_flies=12):
    rows_p, rows_m = [], []
    for i in range(n_trials):
        for b in (-5.0, 0.0):                            # shared coarse timing: two 1-s bins
            tp = b + rng.uniform(0, 1)
            tm = tp + rng.normal(0, 0.01) if locked else b + rng.uniform(0, 1)
            rows_p.append((f"t{i}", f"f{i % n_flies}", tp, tp))
            rows_m.append((f"t{i}", tm, tm, True))
    return (pd.DataFrame(rows_p, columns=["trial_key", "fly_id", "onset_s", "onset_ref_s"]),
            pd.DataFrame(rows_m, columns=["trial_key", "onset_s", "onset_ref_s", "fit_ok"]))


def test_jitter_onsets_stay_in_their_bin():
    x = np.array([-9.99, -0.2, 0.0, 0.7, 12.3])
    j = ll.jitter_onsets(x, np.random.default_rng(0))
    assert np.array_equal(np.floor(j), np.floor(x)) and not np.allclose(j, x)


def test_jitter_null_detects_fine_synchrony():
    r = ll.jitter_null(*_sync_data(60, np.random.default_rng(0), locked=True), n_jitter=300)
    assert list(r) == ll.JITTER_KEYS and r["tested"] and not r["underpowered"] and (r["n_events"], r["n_flies"]) == (120, 12)
    assert r["p_sync"] < 0.01 and r["obs_sync"] > r["null_sync_hi"]


def test_jitter_null_underpowered_is_not_tested():               # Review Focus 3
    for n_trials, n_flies in ((40, 5), (8, 8)):                   # 80 events from 5 flies; 16 events from 8 flies
        r = ll.jitter_null(*_sync_data(n_trials, np.random.default_rng(3), locked=True, n_flies=n_flies), n_jitter=50)
        assert r["underpowered"] and not r["tested"] and (r["n_events"], r["n_flies"]) == (2 * n_trials, n_flies)
        assert np.isnan(r["p_sync"]) and np.isnan(r["obs_sync"]) and np.isnan(r["null_sync_hi"])
        assert (r["n_pairs"], r["n_pair_flies"]) == (2 * n_trials, n_flies)     # every event locked: all paired


def test_jitter_null_calibrated_under_coarse_comodulation():
    rng = np.random.default_rng(1)
    ps = [ll.jitter_null(*_sync_data(40, rng, locked=False), n_jitter=200, seed=s)["p_sync"] for s in range(100)]
    assert np.mean(np.array(ps) < 0.05) <= 0.10


def test_jitter_null_observed_matches_pair_events():
    per, mv = _sync_data(30, np.random.default_rng(2), locked=True)
    mv.loc[::4, "fit_ok"] = False
    ev = pd.concat([per.assign(kind="tuck", fit_ok=True), mv.assign(kind="abd_move")], ignore_index=True)
    ev = ev.assign(direction=None, window="before", event_id=np.arange(len(ev)))
    p = ll.pair_events(ev)
    want = np.mean(p.kept & (p.lag_s.abs() <= ll.SYNC_S))
    assert ll.jitter_null(per, mv, n_jitter=50)["obs_sync"] == pytest.approx(want)


def _events_by_fly(spec):
    """``spec``: {fly: [(PER onset s, abdomen onset s or None), ...]}; one trial per fly, every fit ok."""
    rows_p, rows_m = [], []
    for f, evs in spec.items():
        for tp, tm in evs:
            rows_p.append((f"t_{f}", f, tp, tp))
            if tm is not None:
                rows_m.append((f"t_{f}", tm, tm, True))
    return (pd.DataFrame(rows_p, columns=["trial_key", "fly_id", "onset_s", "onset_ref_s"]),
            pd.DataFrame(rows_m, columns=["trial_key", "onset_s", "onset_ref_s", "fit_ok"]))


def test_jitter_share_counts_every_per_event_not_only_the_pairs():              # Analyses r3 item 1
    # each fly: a PER event with an abdomen onset 50 ms later (synced), one 500 ms later (paired, not synced)
    # and one with no abdomen onset within 1 s (unpaired) -> 30 PER events, 20 pairs, 10 synced
    spec = {f"f{i}": [(-8.4, -8.35), (-4.4, -3.9), (2.4, None)] for i in range(10)}
    r = ll.jitter_null(*_events_by_fly(spec), n_jitter=20)
    assert r["tested"] and (r["n_events"], r["n_flies"]) == (30, 10)
    assert (r["n_pairs"], r["n_pair_flies"]) == (20, 10)
    assert r["obs_sync"] == pytest.approx(10 / 30)          # the denominator is every PER event; over pairs: 0.5
    assert r["obs_median_ms"] == pytest.approx(275.0)       # median of 10 x 50 ms and 10 x 500 ms
    assert np.isfinite(r["null_median_lo_ms"]) and np.isfinite(r["null_median_hi_ms"])


def test_jitter_median_needs_the_floor_in_pairs_not_only_in_per_events():       # Analyses r3 item 1
    few_pairs = {f"f{i}": [(-8.4, -8.35), (-4.4, None), (2.4, None)] for i in range(10)}          # 10 pairs, 10 flies
    few_flies = {f"f{i}": ([(-8.4, -8.35), (-4.4, -3.9), (2.4, 2.45)] if i < 7
                           else [(-8.4, None), (-4.4, None), (2.4, None)]) for i in range(10)}  # 21 pairs, 7 flies
    for spec, pairs in ((few_pairs, (10, 10)), (few_flies, (21, 7))):
        r = ll.jitter_null(*_events_by_fly(spec), n_jitter=20)
        assert r["tested"] and np.isfinite(r["p_sync"]) and (r["n_events"], r["n_flies"]) == (30, 10)   # share: own n
        assert (r["n_pairs"], r["n_pair_flies"]) == pairs
        assert all(np.isnan(r[k]) for k in ("obs_median_ms", "null_median_lo_ms", "null_median_hi_ms")), pairs


# ---------------------------------------------------------------- estimator B (Task 5)
def test_batch_lagged_corr_matches_lagged_corr_with_nans():   # Review Focus 1
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(6, 300)), rng.normal(size=(6, 300))
    Y[:, 5:] += 0.8 * X[:, :-5]
    X[rng.random(X.shape) < 0.1] = np.nan
    Y[rng.random(Y.shape) < 0.1] = np.nan
    X[5] = 1.0                                                  # constant row -> NaN
    lags, R = ll.batch_lagged_corr(X, Y, 12)
    for i in range(6):
        np.testing.assert_allclose(R[i], ap.lagged_corr(X[i], Y[i], 12)[1], equal_nan=True, atol=1e-12)
    assert lags[np.nanargmax(R[0])] == 5 and np.isnan(R[5]).all()


def test_prewhiten_pair_whitens_and_keeps_the_shift():
    rng = np.random.default_rng(1)
    e = rng.normal(size=(20, 2000))
    x = np.zeros_like(e)
    for k in range(2, 2000):
        x[:, k] = 1.2 * x[:, k - 1] - 0.4 * x[:, k - 2] + e[:, k]
    y = np.roll(x, 3, axis=1) + 0.3 * rng.normal(size=x.shape)    # y lags x by 3 samples
    xw, yw = ll.prewhiten_pair(x, y)
    assert np.isnan(xw[:, :ll.AR_ORDER]).all()
    _, acf = ll.batch_lagged_corr(xw, xw, 3)
    assert np.nanmax(np.abs(acf[:, 4:])) < 0.1                    # lags 1..3 whitened
    lags, R = ll.batch_lagged_corr(xw, yw, 10)
    assert lags[np.nanargmax(np.nanmean(R, 0))] == 3


def test_parabolic_peak_subframe_edge_and_nan():             # Review Focus 1
    lags = np.arange(-5, 6)
    R = np.vstack([-(lags - 1.3) ** 2, lags.astype(float), np.full(11, np.nan)])
    p = ll.parabolic_peak(R, lags)
    assert p.loc[0, "peak_lag"] == pytest.approx(1.3) and not p.loc[0, "edge"]
    assert p.loc[1, "peak_lag"] == 5 and p.loc[1, "edge"]
    assert np.isnan(p.loc[2, "peak_lag"]) and not p.loc[2, "edge"]


def _strata(n_fly, per_fly, odor="o"):
    return pd.DataFrame(dict(fly_id=np.repeat([f"f{i}" for i in range(n_fly)], per_fly),
                             cohort="x", phase="testing", odor=odor))


def test_null_partners_other_fly_same_stratum_or_minus_one():  # Review Focus 4
    tr = pd.DataFrame(dict(fly_id=["a", "a", "b", "b", "c", "c"], cohort="x", phase="testing",
                           odor=["o1", "o2", "o1", "o2", "o3", "o3"]))
    P = ll.null_partners(tr, n_null=5)
    assert P.shape == (5, 6) and (P[:, 4:] == -1).all()           # o3 has one fly only
    for d in range(5):
        for i in range(4):
            j = P[d, i]
            assert tr.fly_id[j] != tr.fly_id[i] and tr.odor[j] == tr.odor[i]
    R = ll.correlograms(np.ones((6, 1800)), np.ones((6, 1800)), seg=(-10, 10), partner=P[0])
    assert np.isnan(R[4:]).all()


def test_coupling_is_zero_under_shared_onset_locking():
    rng = np.random.default_rng(2)
    tr = _strata(16, 4)
    bump = lambda c: np.exp(-0.5 * ((cd.T - c) / 0.3) ** 2)       # noqa: E731
    per = 3 * bump(0.5)[None] + rng.normal(0, 0.5, (64, 1800))   # both locked to odor onset,
    abd = 3 * bump(0.9)[None] + rng.normal(0, 0.5, (64, 1800))   # no within-trial coupling
    obs = ll.correlograms(per, abd, seg=(-10, 10), prewhiten=False)
    P = ll.null_partners(tr, n_null=10)
    null = np.nanmean([ll.correlograms(per, abd, seg=(-10, 10), partner=P[d], prewhiten=False)
                       for d in range(10)], 0)
    raw_peak = np.nanmax(np.nanmean(obs, 0))
    c = ll.pooled_curve(obs - null, tr.fly_id.to_numpy(), n_boot=300)
    assert raw_peak > 0.05 and np.nanmax(np.abs(c["mean"])) < 0.25 * raw_peak


def test_coupling_peak_recovers_within_trial_coupling():
    rng = np.random.default_rng(3)
    tr = _strata(16, 16)
    bursts = np.zeros((256, 1800))
    for i in range(256):
        for c in rng.integers(50, 1750, 15):
            bursts[i, c - 6:c + 7] += np.hanning(13)
    per = bursts + rng.normal(0, 0.3, bursts.shape)
    abd = np.roll(bursts, 4, axis=1) + rng.normal(0, 0.3, bursts.shape)    # abdomen 4 frames after PER
    obs = ll.correlograms(per, abd, seg=(-10, 10))
    null = ll.correlograms(per, abd, seg=(-10, 10), partner=ll.null_partners(tr, n_null=1)[0])
    c = ll.pooled_curve(obs - null, tr.fly_id.to_numpy(), n_boot=300)
    pk = ll.curve_peak(c["mean"], c["boot"], np.arange(-40, 41))
    assert abs(pk["lag"] - 4) <= 0.25 and pk["lo"] <= pk["lag"] <= pk["hi"] and pk["hi"] - pk["lo"] < 1.0
