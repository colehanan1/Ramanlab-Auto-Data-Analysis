"""R: phase portraits (spec §15), module functions."""
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import phase_portraits as pp
from _portraits_fixtures import FPS, ON, T, TS, W, bump, synth_flies, trials_table



def test_consumed_interface_matches_plan_0():
    import inspect
    from per_analysis import fig_style as st
    assert (cd.FPS, cd.ONSET_FRAME, cd.N_FRAMES) == (40.0, 400, 1800) and cd.T[400] == 0.0
    assert [cd.COHORTS[c].label for c in ("odor10sp", "sensitivity", "3oct_july")] == [
        "Starved · Odor10sP", "Unstarved · Sensitivity", "Starved · 3Oct July (old glue)"]
    assert cd.SENSITIVITY_SETS == {"pre": ("pretest",), "post": ("testing",), "pooled": ("pretest", "testing")}
    assert list(cd.SENSITIVITY_SET_LABELS) == ["pre", "post", "pooled"]
    assert {pp.IAA, pp.PARAFFIN} <= set(cd.ODOR_LABELS) and "acv" not in cd.ODOR_LABELS          # F1
    for f, names in [(cd.load_trials, ["cohorts"]), (cd.load_traces, ["keys", "signals"]),
                     (cd.sensitivity_set_mask, ["trials", "which", "cohorts"]),
                     (cd.contrast_set_mask, ["trials", "which"]),
                     (fs.hier_bootstrap, ["values", "flies", "stat", "n_boot", "seed"]),
                     (fs.hier_counts, ["flies", "n_boot", "seed"]),
                     (fs.matched_shuffle_partner, ["trials", "by", "seed"]),
                     (st.twin_per_abdomen, ["ax", "t", "abd", "per", "abd_label", "per_label", "abd_name", "per_name"])]:
        assert [p for p in inspect.signature(f).parameters if p in names] == names
    assert {"odor10sp", "sensitivity", "3oct_july", "trained", "control"} <= set(st.GROUP)
    for name in ("ABD", "PER", "TEXT", "TEXT2", "NULL", "figure_header", "n_text", "shade_odor", "style_axes", "save"):
        assert hasattr(st, name)
    y, f = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 0.0], [9.0, 1.0]]), np.array(["a", "a", "b", "b"])
    C = fs.hier_counts(f, n_boot=30, seed=2)
    med = fs.hier_bootstrap(y, f, stat=np.nanmedian, n_boot=30, seed=2)               # generic path
    mean = fs.hier_bootstrap(y, f, n_boot=30, seed=2)                                  # fast path, same draws
    for k in (0, 29):
        rows = y[np.repeat(np.arange(4), C[k])]
        assert np.allclose(med[k], np.median(rows, 0)) and np.allclose(mean[k], rows.mean(0))
    tr = pd.DataFrame({"fly_id": ["f1", "f1", "f2"], "cohort": "c", "phase": "testing", "odor": ["o1", "o9", "o1"]})
    assert fs.matched_shuffle_partner(tr, seed=0).tolist() == [2, -1, 0]               # -1: no partner

def test_signed_area_abdomen_lagging_200ms_is_negative():          # spec §15 acceptance
    a_lag = pp.signed_area(0.8 * bump(T[W] - 0.2), bump(T[W]))
    a_lead = pp.signed_area(0.8 * bump(T[W] + 0.2), bump(T[W]))
    assert a_lag < -0.2 and a_lead > 0.2                           # -0.242 / +0.242 eye widths^2
    assert abs(a_lag + a_lead) < 0.01 * abs(a_lag)                  # swapping who leads flips the sign

def test_signed_area_zero_lag_is_zero():                            # spec §15 acceptance
    assert abs(pp.signed_area(0.8 * bump(T[W]), bump(T[W]))) < 1e-12

def test_signed_area_orientation_chord_nan_and_rows():
    assert pp.signed_area([0, 1, 1, 0], [0, 0, 1, 1]) == pytest.approx(1.0)       # counter-clockwise
    assert pp.signed_area([0, 1, 1], [0, 0, 1]) == pytest.approx(0.5)             # open path + chord
    assert np.isnan(pp.signed_area([0, 1, np.nan, 0], [0, 0, 1, 1]))
    assert np.isnan(pp.signed_area([0, 1], [0, 1]))
    r = pp.signed_area(np.array([[0, 1, 1, 0.], [0, 1, 1, 0.]]), np.array([[0, 0, 1, 1.], [1, 1, 0, 0.]]))
    assert r.shape == (2,) and r[0] == pytest.approx(1.0) and r[1] == pytest.approx(-1.0)

def test_normalized_area_sense_label_and_floor():
    assert pp.normalized_area([0, 2, 2, 0], [0, 0, 3, 3]) == pytest.approx(1.0)
    assert np.isnan(pp.normalized_area([0, 1, 2], [1, 1, 1]))
    assert pp.sense_label(0.01, 0.2) == "abdomen leads" and pp.sense_label(-0.2, -0.01) == "PER leads"
    assert pp.sense_label(-0.1, 0.1) == pp.sense_label(np.nan, np.nan) == "no consistent lead (CI includes 0)"
    assert pp.sense_label(0.01, 0.2, per_dir_ok=False) == "no consistent PER direction"
    assert pp.sense_label(0.01, 0.2, abd_rises=False) == "abdomen median falls: no lead read"
    assert pp.sense_label(0.01, 0.2, per_dir_ok=False, abd_rises=False) == "no consistent PER direction"
    g = pp.SENSES[4]
    assert pp.no_lead_note([("A", "PER leads"), ("B", pp.SENSES[2])]) == ""          # "CI includes 0" is a reading
    assert pp.no_lead_note([("A", "PER leads"), ("B", g)]) == f"not a lead difference (B: {g})"
    assert pp.no_lead_note([("A", pp.SENSES[3]), ("B", g)]) == (
        f"not a lead difference (A: {pp.SENSES[3]}); not a lead difference (B: {g})")
    assert pp.floor_ok(20, 8) and not pp.floor_ok(19, 8) and not pp.floor_ok(200, 7)
    assert list(pp.window_frames(T, pp.AREA_WIN_S)[[0, -1]]) == [400, 800]
    assert list(pp.window_frames(T, pp.BASE_WIN_S)[[0, -1]]) == [320, 400]

def test_lead_follows_the_per_deflection():                       # review item 1, test (1)
    x = 0.8 * bump(T + 0.2)                                        # the abdomen moves 0.2 s before the PER
    for sign in (1.0, -1.0):                                       # a PER extension, then a PER dip
        y = sign * bump(T)
        raw = pp.signed_area(x[W], y[W])
        assert pp.excursion_sign(y, T) == sign and np.sign(raw) == sign       # a dip mirrors the drawn loop ...
        lead = pp.lead("lead_area", x, y, T)
        assert lead == pytest.approx(0.2417, abs=5e-4)                         # ... the lead stays the same
        assert pp.sense_label(lead, lead) == "abdomen leads"
        assert pp.lead("lead_narea", x, y, T) == pytest.approx(pp.lead("lead_narea", x, bump(T), T))
    assert pp.excursion_integral(-bump(T), T) == pytest.approx(-np.e, abs=0.01)  # integral of the bump over 0-10 s
    assert pp.excursion_sign(np.stack([bump(T), -bump(T)]), T).tolist() == [1.0, -1.0]
    assert np.isnan(pp.excursion_sign(np.zeros_like(T), T))                     # a flat curve has no direction
    with pytest.raises(ValueError):
        pp.lead("area", x, bump(T), T)

def test_ellipse_95_matches_known_covariance():
    rng = np.random.default_rng(1)
    cov = np.array([[4.0, 1.0], [1.0, 1.0]])
    pts = rng.multivariate_normal([2.0, -1.0], cov, 20000)
    c, ax, ang = pp.ellipse_95(pts)
    assert np.allclose(c, [2.0, -1.0], atol=0.05)
    assert np.allclose(ax, np.sqrt(5.991464547107979 * np.sort(np.linalg.eigvalsh(cov))[::-1]), rtol=0.03)
    th = np.deg2rad(ang)
    u, v = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ (pts - c).T
    assert 0.94 <= np.mean((u / ax[0]) ** 2 + (v / ax[1]) ** 2 <= 1) <= 0.96
    assert np.isnan(pp.ellipse_95(np.full((5, 2), np.nan))[0]).all()


def test_trial_xcorr_equals_lagged_corr_row_by_row():
    from per_analysis.abdomen_phase import lagged_corr
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 120)); b = np.roll(a, 3, axis=1) + rng.normal(scale=0.5, size=a.shape)
    a[rng.random(a.shape) < 0.2] = np.nan; b[rng.random(b.shape) < 0.2] = np.nan
    a[5] = 2.0                                                    # constant row: NaN, as lagged_corr
    lags, r = pp.trial_xcorr(a, b, 20)
    assert r.shape == (6, 41) and list(lags) == list(range(-20, 21))
    for i in range(6):
        ref = lagged_corr(a[i], b[i], 20)[1]
        assert np.array_equal(np.isnan(r[i]), np.isnan(ref)) and np.allclose(r[i], ref, atol=1e-9, equal_nan=True)


def test_trial_xcorr_recovers_abdomen_lag_of_200ms():
    rng = np.random.default_rng(2)
    j = rng.uniform(-0.1, 0.1, 30)[:, None]                       # onset jitter shared within a trial
    per = bump(T[None, W] - j) + rng.normal(scale=0.05, size=(30, W.sum()))
    abd = 0.8 * bump(T[None, W] - j - 0.2) + rng.normal(scale=0.05, size=(30, W.sum()))
    lags, r = pp.trial_xcorr(per, abd, 120)
    lag_s, r_pk, edge = pp.peak_lag(lags, np.nanmean(r, 0), 40.0)
    assert abs(lag_s - 0.2) <= 0.025 and r_pk > 0.5 and edge is False


def test_peak_lag_flags_edge_and_all_nan():
    lags = np.arange(-3, 4)
    assert pp.peak_lag(lags, np.arange(7.0), 40.0)[2] is True
    lag_s, r, edge = pp.peak_lag(lags, np.array([0, 1, 5, 2, 1, 0, 0.]), 40.0)
    assert lag_s == pytest.approx(-1 / 40) and r == 5 and edge is False
    assert np.isnan(pp.peak_lag(lags, np.full(7, np.nan), 40.0)[0])


def test_delay_control_is_the_loop_a_pure_delay_draws():
    y = bump(T); x = 0.1 + 0.8 * bump(T - 0.2)
    sel = np.flatnonzero(W)
    xc, alpha, beta = pp.delay_control(x, y, sel, 8)               # 8 frames = 200 ms, abdomen follows
    assert np.allclose(xc, x[sel], atol=1e-9) and alpha == pytest.approx(0.1) and beta == pytest.approx(0.8)
    assert pp.signed_area(xc, y[sel]) < 0                          # rising PER: clockwise = PER leads
    x0, _, _ = pp.delay_control(x, y, sel, 0)
    assert abs(pp.signed_area(x0, y[sel])) < 1e-12                 # no delay: a line, no loop


def test_pooled_mean_and_median_pool_every_trial():
    a = np.array([[0.0, 1.0], [4.0, np.nan], [4.0, 3.0], [4.0, np.nan]])
    assert np.allclose(pp.pooled_mean(a), [3.0, 2.0])               # fly means (0 and 4) would give 2.0
    assert np.allclose(pp.pooled_median(a), [4.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for f in (pp.pooled_mean, pp.pooled_median):
            assert np.isnan(f(np.full((3, 2), np.nan))).all() and f(np.empty((0, 4))).shape == (4,)


def test_cell_bootstrap_shares_the_draws_of_both_signals():         # F6: median x, mean y, one count matrix
    X, Y, F = synth_flies(8, 5, 0.2, seed=7)
    X[3, 200:] += 5.0                                                # an outlier trial: the median ignores it
    b = pp.cell_bootstrap(X, Y, F, t=TS, n_boot=50, seed=3, ellipse_times=pp.ELLIPSE_TIMES_S)
    C = fs.hier_counts(F, n_boot=50, seed=3)
    aw = pp.window_frames(TS, pp.AREA_WIN_S)
    for k in (0, 17, 49):
        rows = np.repeat(np.arange(len(F)), C[k])
        xr, yr = np.nanmedian(X[rows][:, aw], 0), np.nanmean(Y[rows][:, aw], 0)
        assert b["area"][k] == pytest.approx(pp.signed_area(xr, yr))
        assert b["narea"][k] == pytest.approx(pp.normalized_area(xr, yr))
    assert b["ellipse_pts"].shape == (50, 4, 2) and b["per_exc"].shape == (50,)


def test_cell_bootstrap_lagging_abdomen_reads_per_leads_and_zero_lag_is_flat():
    X, Y, F = synth_flies(12, 10, 0.2, seed=5)
    b = pp.cell_bootstrap(X, Y, F, t=TS, n_boot=400, seed=1)
    s = pp.excursion_sign(pp.pooled_mean(Y), TS)
    lo, hi, n = pp.ci_from_reps(s * b["area"])
    lead = pp.lead("lead_area", pp.pooled_median(X), pp.pooled_mean(Y), TS)
    assert s == 1 and lead < 0 and hi < 0 and n == 400              # scratch: -0.329, CI [-0.401, -0.266]
    assert pp.sense_label(lo, hi) == "PER leads"
    X0, Y0, F0 = synth_flies(12, 10, 0.0, seed=6)
    assert abs(pp.lead("lead_area", pp.pooled_median(X0), pp.pooled_mean(Y0), TS)) < 0.1 * abs(lead)


def test_ci_needs_95_percent_valid_replicates():
    reps = np.r_[np.arange(96.0), [np.nan] * 4]
    lo, hi, n = pp.ci_from_reps(reps)
    assert n == 96 and lo == pytest.approx(np.percentile(np.arange(96.0), 2.5))
    assert np.isnan(pp.ci_from_reps(np.r_[np.arange(94.0), [np.nan] * 6])[0])
    X, Y, F = synth_flies(8, 5, 0.2, seed=7)
    aw = pp.window_frames(TS, pp.AREA_WIN_S)
    X[np.isin(F, ["f0", "f1", "f2", "f3", "f4", "f5"]), aw[10]] = np.nan   # ~10 % of replicates draw only these flies
    b = pp.cell_bootstrap(X, Y, F, t=TS, n_boot=400, seed=2)
    lo, hi, n = pp.ci_from_reps(b["area"])
    assert n < 0.95 * 400 and np.isnan(lo) and np.isnan(hi)          # scratch: 361 valid


def test_between_area_test_finds_a_planted_difference_and_holds_its_size():
    Xa, Ya, Fa = synth_flies(8, 10, 0.2, seed=11)
    Xb, Yb, Fb = synth_flies(8, 10, -0.2, seed=12)
    X, Y = np.vstack([Xa, Xb]), np.vstack([Ya, Yb])
    units = np.r_[Fa, np.char.add("b", Fb)]
    labels = np.repeat(["A", "B"], len(Fa))
    r = pp.between_area_test(X, Y, units, labels, t=TS, a="A", b="B", n_perm=999, seed=0)
    assert r["d"] < 0 and r["p"] <= 0.003 and r["n_units_a"] == r["n_units_b"] == 8 and r["n_valid"] == 999
    ps = []
    for i in range(200):                                              # no planted difference: size ~ 5 %
        Xa, Ya, Fa = synth_flies(8, 10, 0.2, seed=1000 + 2 * i)
        Xb, Yb, Fb = synth_flies(8, 10, 0.2, seed=1001 + 2 * i)
        ps.append(pp.between_area_test(np.vstack([Xa, Xb]), np.vstack([Ya, Yb]), units, labels,
                                       t=TS, a="A", b="B", n_perm=199, seed=i)["p"])
    assert np.mean(np.array(ps) < 0.05) <= 0.09                     # scratch: 0.045


def _flies_with_lag_spread(n_flies, sd, seed, n_trials=6):
    """n_flies flies, each with its own abdomen lag ~ N(0.2, sd): same mean lead, a chosen between-fly spread."""
    r = np.random.default_rng(seed)
    X, Y, F = [], [], []
    for i in range(n_flies):
        x, y, _ = synth_flies(1, n_trials, float(r.normal(0.2, sd)), seed=int(r.integers(1e9)))
        X.append(x); Y.append(y); F += [f"f{i}"] * n_trials
    return np.vstack(X), np.vstack(Y), np.array(F)


def test_between_area_test_holds_its_size_with_unequal_n_and_unequal_spread():   # Analyses review round 2, item 1
    """8 wide flies against 40 tight ones, one true mean: the old label-permutation test rejected ~30 % at 5 %."""
    ps = []
    for i in range(60):
        Xa, Ya, Fa = _flies_with_lag_spread(8, 0.25, 10 * i)
        Xb, Yb, Fb = _flies_with_lag_spread(40, 0.02, 10 * i + 1)
        r = pp.between_area_test(np.vstack([Xa, Xb]), np.vstack([Ya, Yb]), np.r_[Fa, np.char.add("b", Fb)],
                                 np.r_[np.repeat("A", len(Fa)), np.repeat("B", len(Fb))],
                                 t=TS, a="A", b="B", n_perm=199, seed=i)
        ps.append(r["p"])
    assert np.mean(np.array(ps) < 0.05) <= 0.07                       # scratch: 0.04 new, 0.30 permutation


def test_between_area_p_and_ci_agree():                               # the p reads the replicates the CI reads
    reps = np.random.default_rng(0).normal(0.3, 0.1, 4000)
    p, n = pp.boot_p_two_sided(reps)
    lo, hi, _ = pp.ci_from_reps(reps)
    assert n == 4000 and p < 0.05 and lo > 0
    p2, _ = pp.boot_p_two_sided(reps - 0.3)
    lo2, hi2, _ = pp.ci_from_reps(reps - 0.3)
    assert p2 > 0.9 and lo2 < 0 < hi2


def test_between_lead_narea_ignores_the_per_direction():            # review item 1, test (2)
    Xa, Ya, Fa = synth_flies(8, 10, -0.2, seed=31)                    # same timing (the abdomen 0.2 s first) ...
    Xb, Yb, Fb = synth_flies(8, 10, -0.2, seed=32, amp_y=-1.0)        # ... but group B's PER dips
    aw = pp.window_frames(TS, pp.AREA_WIN_S)
    raw = [pp.signed_area(pp.pooled_median(X)[aw], pp.pooled_mean(Y)[aw]) for X, Y in ((Xa, Ya), (Xb, Yb))]
    assert raw[0] > 0 > raw[1]                                        # scratch: +0.233 / -0.299
    r = pp.between_area_test(np.vstack([Xa, Xb]), np.vstack([Ya, Yb]), np.r_[Fa, np.char.add("b", Fb)],
                             np.repeat(["A", "B"], len(Fa)), t=TS, a="A", b="B", n_perm=199, seed=0,
                             statistic="lead_narea")
    assert r["est_a"] > 0 and r["est_b"] > 0 and r["p"] > 0.05        # scratch: 0.278 / 0.273, p 0.895


def test_between_area_test_rejects_labels_that_vary_within_a_unit():
    X, Y, F = synth_flies(4, 4, 0.2, seed=3)
    lab = np.where(np.arange(len(F)) % 2 == 0, "A", "B")
    with pytest.raises(ValueError):
        pp.between_area_test(X, Y, F, lab, t=TS, a="A", b="B", n_perm=10)
    with pytest.raises(ValueError):
        pp.between_area_test(X, Y, F, np.full(len(F), "C"), t=TS, a="A", b="B", n_perm=10)


def test_permute_within_keeps_each_flys_count():
    F = np.repeat(["f0", "f1", "f2"], [4, 6, 3])
    is_a = np.array([1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1], bool)
    P = pp.permute_within(F, is_a, 500, seed=0)
    assert P.shape == (500, 13) and P.dtype == bool
    for f in ("f0", "f1", "f2"):
        m = F == f
        assert (P[:, m].sum(1) == is_a[m].sum()).all()
    assert P[:, F == "f2"].all() and len({r.tobytes() for r in P}) > 50


def test_within_area_test_and_diff_bootstrap_find_a_planted_within_fly_split():
    Xa, Ya, Fa = synth_flies(10, 6, 0.2, seed=21)
    Xb, Yb, Fb = synth_flies(10, 6, -0.2, seed=22)
    X, Y, F = np.vstack([Xa, Xb]), np.vstack([Ya, Yb]), np.r_[Fa, Fb]  # every fly has 6 A and 6 B trials
    lab = np.repeat(["A", "B"], len(Fa))
    r = pp.within_area_test(X, Y, F, lab, t=TS, a="A", b="B", n_perm=999, seed=0)        # lead_narea
    assert r["d"] < 0 and r["p"] <= 0.003 and r["n_mixed_units"] == 10                   # scratch: d -0.523
    d = pp.within_diff_bootstrap(X, Y, F, lab == "A", t=TS, n_boot=300, seed=1)
    lo, hi, _ = pp.ci_from_reps(d)
    assert d.shape == (300,) and hi < 0


def test_within_lead_narea_ignores_a_pure_amplitude_split():         # review item 4
    Xa, Ya, Fa = synth_flies(10, 6, 0.2, seed=41)
    X, Y, F = np.vstack([Xa, Xa]), np.vstack([Ya, 0.3 * Ya]), np.r_[Fa, Fa]   # B = A with its PER scaled by 0.3
    lab = np.repeat(["A", "B"], len(Fa))
    n = pp.within_area_test(X, Y, F, lab, t=TS, a="A", b="B", n_perm=199, seed=0, statistic="lead_narea")
    assert n["d"] == pytest.approx(0, abs=1e-12) and n["p"] > 0.05                      # scratch: p 1.0
    a = pp.within_area_test(X, Y, F, lab, t=TS, a="A", b="B", n_perm=199, seed=0, statistic="lead_area")
    assert a["d"] < 0 and a["p"] <= 0.05                       # the amplitude-scaled area differs by construction


def test_r_trials_keeps_the_d1_pool_and_refuses_unknown_odors():
    t = trials_table(with_3oct=True)
    r = pp.r_trials(t)
    assert r["has_abdomen"].all() and set(r["cohort"]) == {"odor10sp", "sensitivity", "3oct_july"}
    assert {c: set(g) for c, g in r.groupby("cohort")["phase"]} == {
        "odor10sp": {"testing"}, "3oct_july": {"testing"}, "sensitivity": {"pretest", "testing"}}   # D1
    assert list(r["trial_key"]) == sorted(r["trial_key"]) and list(r.index) == list(range(len(r)))
    assert len(r) == 160 + 320 + 64 and len(pp.r_trials(trials_table())) == 480
    assert r.loc[r["cohort"] == "3oct_july", "fly_id"].nunique() == 16    # the PER-only fly drops out (F4)
    for s in cd.SENSITIVITY_SETS:                                          # the arms are plan 0's selector
        assert np.array_equal(pp.arm_mask(r, f"sensitivity_{s}"), cd.sensitivity_set_mask(r, s).to_numpy())
    stale = t.copy()
    stale.loc[stale["cohort"].eq("3oct_july") & stale["odor"].eq(pp.IAA), "odor"] = "acv"
    with pytest.raises(ValueError, match="acv"):
        pp.r_trials(stale)                                                 # F1: a stale layer stops here

def test_pool_counts_report_what_has_abdomen_removed():                     # review item 7; F4
    pc = pp.pool_counts(trials_table(with_3oct=True)).set_index("arm")
    assert list(pc.index) == list(pp.R_ARMS) and list(pc.columns) == pp.POOL_COLUMNS[1:]
    cols = ["n_trials_loaded", "n_trials_no_abdomen", "n_trials_kept", "n_flies_kept"]
    assert pc.loc["odor10sp", cols].tolist() == [161, 1, 160, 16]           # the first fly's extra PER-only row
    assert pc.loc["sensitivity_pooled", ["phases", *cols]].tolist() == ["pretest+testing", 321, 1, 320, 16]
    j = pc.loc["3oct_july"]
    assert (j["n_trials_loaded"], j["n_flies_loaded"], j["n_trials_no_abdomen"], j["n_trials_kept"]) == (69, 17, 5, 64)
    assert j["n_flies_dropped"] == 1 and j["flies_dropped"] == "3Oct-Training-24-0.1/july_18_batch_1/fly1"
    assert pc.loc["odor10sp", "flies_dropped"] == "" and pc.loc["sensitivity_pre", "sset"] == "pre"
    assert list(pp.pool_counts(trials_table())["arm"]) == list(pp.R_ARMS[:4])     # no 3Oct rows, no 3Oct arm

def test_shared_odors_drop_paraffin_and_one_sided_odors():
    r = pp.r_trials(trials_table(with_3oct=True))
    assert pp.shared_odors(r) == ["3-octonol-0.1", "hexanol-0.1", "isoamylacetate-1"]   # linalool: unstarved only
    assert pp.shared_odors(r[r["cohort"] == "sensitivity"]) == [
        "3-octonol-0.1", "hexanol-0.1", "isoamylacetate-1", "linalool-1"]
    assert pp.shared_odors(r[r["cohort"] == "3oct_july"]) == [
        "3-octonol-0.1", "hexanol-0.1", "isoamylacetate-1"]                             # acv = IAA 1 % (F1)

def test_odor_notes_come_from_the_trial_rows():
    r = pp.r_trials(trials_table(with_3oct=True))
    assert pp.odor_notes(r) == {"3oct_july": "no paraffin trial; acv channel = IAA 1 %"}
    assert pp.odor_notes(pp.r_trials(trials_table())) == {}
    alias = r.copy()
    alias.loc[alias["odor"].eq("3-octonol-0.1") & alias["cohort"].eq("sensitivity"), "odor_raw"] = " 3-Octanol-0.1"
    assert pp.odor_notes(alias) == pp.odor_notes(r)                        # an alias is no renamed channel

def test_cell_masks_levels_odor_sets_and_missing_labels():
    r = pp.r_trials(trials_table())
    sh = pp.shared_odors(r)
    cells = {c.cell_id: c for c in pp.plan_cells(r)}
    m = lambda cid: pp.cell_mask(r, cells[cid], sh)
    pooled = m("cohort|odor10sp|all|pooled")
    assert pooled.sum() == 16 * 8 and not r.loc[pooled, "odor"].eq(pp.PARAFFIN).any()
    assert [m(f"cohort|sensitivity_{s}|all|pooled").sum() for s in cd.SENSITIVITY_SETS] == [96, 96, 192]
    assert set(r.loc[m("cohort|sensitivity_pre|all|pooled"), "phase"]) == {"pretest"}
    no_iaa = m("check|odor10sp|all|no_iaa")
    assert no_iaa.sum() == 16 * 4 and not r.loc[no_iaa, "odor"].eq(pp.IAA).any()
    resp, non = m("responded|odor10sp|responder|pooled"), m("responded|odor10sp|non_responder|pooled")
    na = r["responded"].isna().to_numpy() & pooled
    assert na.sum() == 1 and not (resp & non).any() and ((resp | non) == (pooled & ~na)).all()
    assert m("training|odor10sp|trained|pooled").sum() == 8 * 8
    assert m("odor|sensitivity_pooled|all|paraffinoil-100").sum() == 16 * 4
    assert m("odor|odor10sp|all|isoamylacetate-1").sum() == 16 * 4

def test_plan_cells_is_arm_driven():
    ids = [c.cell_id for c in pp.plan_cells(pp.r_trials(trials_table()))]
    assert len(ids) == len(set(ids)) == 42 and not any("3oct_july" in i for i in ids)
    assert "training|sensitivity_post|trained|pooled" not in ids and "check|sensitivity_pre|all|no_iaa" in ids
    assert "odor|odor10sp|all|paraffinoil-100" in ids and "odor|sensitivity_post|all|linalool-1" not in ids
    cells3 = pp.plan_cells(pp.r_trials(trials_table(with_3oct=True)))
    ids3 = [c.cell_id for c in cells3]
    assert [i for i in ids3 if "3oct_july" not in i] == ids                     # same cells, same order
    assert len(ids3) == 52 and "odor|3oct_july|all|isoamylacetate-1" in ids3    # acv = IAA 1 % (F1)
    assert "odor|3oct_july|all|paraffinoil-100" not in ids3
    lab = {c.cell_id: c.label for c in cells3}
    assert lab["cohort|sensitivity_pre|all|pooled"] == \
        "Unstarved · Sensitivity · Pre-exposure (naive) · real odors pooled"
    assert lab["responded|odor10sp|responder|pooled"] == "Starved · Odor10sP · PER response · real odors pooled"
    assert lab["odor|3oct_july|all|isoamylacetate-1"] == "Starved · 3Oct July (old glue) · IAA"

def test_plan_contrasts_kinds_units_and_tables():
    sets = list(cd.SENSITIVITY_SETS)
    cs = {c.test_id: c for c in pp.plan_contrasts(pp.plan_cells(pp.r_trials(trials_table())))}
    assert [k for k, c in cs.items() if c.table == "primary"] == [f"starved_vs_unstarved_{s}" for s in sets]
    p = cs["starved_vs_unstarved_pre"]
    assert (p.cell_a, p.cell_b, p.kind, p.unit, p.statistic) == (
        "cohort|odor10sp|all|pooled", "cohort|sensitivity_pre|all|pooled", "between", "fly", "lead_area")
    assert cs["starved_vs_unstarved_shape_post"].statistic == "lead_narea"
    r = cs["sensitivity_pooled_responders_vs_non_responders"]
    assert (r.kind, r.unit, r.statistic) == ("within", "trial", "lead_narea")      # review item 4
    assert cs["odor10sp_onset_tuck_vs_no_onset_tuck"].statistic == "lead_narea"
    assert sum(c.table == "tests" for c in cs.values()) == 18
    assert sorted(k for k, c in cs.items() if c.table == "by_odor") == sorted(
        f"{o}_starved_vs_unstarved_{s}" for s in sets
        for o in ("3-octonol-0.1", "hexanol-0.1", "isoamylacetate-1", "paraffinoil-100"))
    cs3 = {c.test_id: c for c in pp.plan_contrasts(pp.plan_cells(pp.r_trials(trials_table(with_3oct=True))))}
    assert cs3["3oct_july_trained_vs_control"].unit == "batch" and cs3["odor10sp_trained_vs_control"].unit == "fly"
    assert {"3oct_july_vs_odor10sp", *(f"3oct_july_vs_sensitivity_{s}" for s in sets)} <= set(cs3)
    assert sum(c.table == "tests" for c in cs3.values()) == 25 and all(cs3[k] == cs[k] for k in cs)


# ---------------------------------------------------------------------------
# Task 5: summarize_cell
# ---------------------------------------------------------------------------

def cell_inputs(n_flies, n_trials, lag_s, seed, **kw):
    """Synthetic flies over the store window, their per-trial correlograms and a zero null of 3 draws."""
    X, Y, F = synth_flies(n_flies, n_trials, lag_s, seed, **kw)
    aw = pp.window_frames(TS, pp.AREA_WIN_S)
    lags, xc = pp.trial_xcorr(Y[:, aw], X[:, aw], 120)
    return X, Y, F, xc, np.zeros((3, *xc.shape)), lags

def test_summarize_cell_recovers_the_lag_and_the_pure_delay_loop():
    X, Y, F, xc, null, lags = cell_inputs(12, 10, 0.2, seed=5)
    s = pp.summarize_cell(X, Y, F, TS, xc, null, lags, n_boot=300, seed=1)
    assert s["powered"] is True and (s["n_trials"], s["n_flies"]) == (120, 12)
    assert s["per_dir"] == 1 and s["abd_dir"] == 1 and s["per_exc_lo"] > 0
    assert s["lead_area"] < 0 and s["lead_area_hi"] < 0 and s["sense"] == "PER leads"
    assert s["lead_area"] == pytest.approx(s["area"]) and s["lead_narea"] == pytest.approx(s["narea"])
    assert abs(s["xc_lag_s"] - 0.2) <= 0.025 and s["xc_at_edge"] is False and s["xc_r"] > 0.5
    assert s["xc_lag_lo_s"] <= s["xc_lag_s"] <= s["xc_lag_hi_s"] and s["xc_above_null"] is True
    assert (s["xc_raw_lag_s"], s["xc_raw_r"]) == pytest.approx((s["xc_lag_s"], s["xc_r"]))   # s = +1: raw = corrected
    assert s["control_note"] == "" and s["delay_beta"] > 0
    assert 0.8 < s["area_delay"] / s["area"] < 1.25          # a pure delay draws this loop
    aw = pp.window_frames(TS, pp.AREA_WIN_S)
    assert s["per_range_eu"] == pytest.approx(np.ptp(s["y_mean"][aw]))
    assert s["abd_range_eu"] == pytest.approx(np.ptp(s["x_median"][aw]))
    assert s["ell_center"].shape == (4, 2) and np.isfinite(s["ell_axes"]).all()

def test_summarize_cell_underpowered_or_empty_keeps_only_display_curves():
    X, Y, F, xc, null, lags = cell_inputs(7, 10, 0.2, seed=3)           # 70 trials, 7 flies < 8
    s = pp.summarize_cell(X, Y, F, TS, xc, null, lags, n_boot=50, seed=0)
    assert set(s) == set(pp.SCALAR_KEYS) | set(pp.ARRAY_KEYS)
    assert s["powered"] is False and s["note"] == "underpowered (n = 70 trials, 7 flies)" and s["sense"] == ""
    assert all(np.isnan(s[k]) for k in ("area", "lead_area", "lead_area_lo", "lead_area_hi", "lead_narea", "per_dir",
                                         "per_range_eu", "abd_range_eu", "xc_lag_s", "xc_r", "xc_raw_r", "area_delay"))
    assert s["control_note"] == pp.CONTROL_NOTES["underpowered"] and s["lead_area_reps"].shape == (0,)
    assert np.isfinite(s["x_median"]).all() and s["fly_x"].shape == (7, TS.size)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = pp.summarize_cell(X[:0], Y[:0], F[:0], TS, xc[:0], null[:, :0], lags, n_boot=50, seed=0)
    assert e["n_trials"] == 0 and np.isnan(e["x_median"]).all() and np.isnan(e["xc_mean"]).all()
    assert e["note"] == "underpowered (n = 0 trials, 0 flies)"

@pytest.mark.parametrize("case", ["edge", "negative"])
def test_no_delay_control_without_an_interior_positive_peak(case):
    X, Y, F, xc, null, lags = cell_inputs(10, 4, 0.2, seed=8)
    shape = {"edge": np.linspace(-0.5, 0.5, lags.size),                     # rises to the +3 s edge
             "negative": -0.5 + 0.3 * np.exp(-(lags / 40.0) ** 2)}[case]     # interior peak, r = -0.2
    s = pp.summarize_cell(X, Y, F, TS, np.tile(shape, (len(F), 1)), null, lags, n_boot=50, seed=0)
    assert s["powered"] is True and np.isfinite(s["area"])
    assert np.isnan(s["area_delay"]) and np.isnan(s["delay_x"]).all()
    assert s["control_note"] == pp.CONTROL_NOTES["edge" if case == "edge" else "no_peak"]
    assert s["xc_at_edge"] is (case == "edge")

def test_summarize_cell_display_curves_follow_the_median_and_mean_rule():          # F6
    X, Y, F, xc, null, lags = cell_inputs(9, 3, 0.2, seed=4)
    keep = ~((F == "f1") & (np.arange(len(F)) % 3 > 0))                    # fly f1 keeps 1 of its 3 trials
    X, Y, F, xc, null = X[keep], Y[keep], F[keep], xc[keep], null[:, keep]
    Y[F == "f1"] += 1.0                                                      # pooled mean != mean of fly means
    s = pp.summarize_cell(X, Y, F, TS, xc, null, lags, n_boot=50, seed=0)
    assert np.allclose(s["x_median"], np.median(X, 0)) and np.allclose(s["y_mean"], Y.mean(0))
    flies = np.unique(F)
    assert list(s["fly_ids"]) == list(flies)
    assert np.allclose(s["fly_x"], [np.median(X[F == f], 0) for f in flies])
    assert np.allclose(s["fly_y"], [Y[F == f].mean(0) for f in flies])
    assert not np.allclose(s["y_mean"], np.mean([Y[F == f].mean(0) for f in flies], 0))
    assert np.allclose(s["xc_mean"], np.nanmean(xc, 0), equal_nan=True) and np.allclose(s["xc_null_mean"], 0)
    assert "x_mean" not in s

def test_summarize_cell_area_uses_the_abdomen_median_not_the_mean():               # F6: an outlier trial
    X, Y, F, xc, null, lags = cell_inputs(10, 6, 0.2, seed=9)
    X[4] += 3.0 * (TS > 0.5)                                                   # one trial's abdomen jumps away
    s = pp.summarize_cell(X, Y, F, TS, xc, null, lags, n_boot=50, seed=0)
    aw = pp.window_frames(TS, pp.AREA_WIN_S)
    med = pp.signed_area(np.nanmedian(X, 0)[aw], np.nanmean(Y, 0)[aw])
    assert s["area"] == pytest.approx(med)
    assert abs(s["area"] - pp.signed_area(np.nanmean(X, 0)[aw], np.nanmean(Y, 0)[aw])) > 0.1 * abs(med)

@pytest.mark.parametrize("case", ["flat_per", "abdomen_falls"])
def test_summarize_cell_reads_no_lead_without_a_per_direction_or_a_rising_abdomen(case):   # Review Focus 2
    X, Y, F, xc, null, lags = cell_inputs(10, 6, 0.2, seed=13, amp_y=0.0 if case == "flat_per" else 1.0)
    if case == "abdomen_falls":
        X = 1.0 - X                                                            # the abdomen median falls
    s = pp.summarize_cell(X, Y, F, TS, xc, null, lags, n_boot=100, seed=0)
    assert s["powered"] is True
    if case == "flat_per":
        assert s["per_exc_lo"] < 0 < s["per_exc_hi"] and s["sense"] == "no consistent PER direction"
    else:                                                      # without the guard this reads "abdomen leads"
        assert s["abd_dir"] == -1 and s["per_dir"] == 1 and s["sense"] == "abdomen median falls: no lead read"


def test_cohort_facts_come_from_the_trial_tables():          # Critic review round 2, item 5
    day = trials_table()
    day["date"] = np.where(day["cohort"] == "odor10sp", "2026-12-03", "2026-11-02")
    day.loc[day.index[: len(day) // 2], "date"] = "2026-11-01"
    day["start_hour"] = 12.0 + day["trial_pos"] / 100
    day["in_window"] = True
    allh = pd.concat([day, day[day["cohort"] == "sensitivity"].head(3).assign(
        fly_id="extra/fly", in_window=False, start_hour=19.25)], ignore_index=True)
    facts = pp.cohort_facts(day, allh).set_index("cohort")
    assert list(pp.cohort_facts(day, allh).columns) == pp.COHORT_FACT_COLUMNS
    s = facts.loc["sensitivity"]
    m = day["cohort"].eq("sensitivity") & day["phase"].isin(["pretest", "testing"])
    assert s["n_flies_in_window"] == day.loc[m, "fly_id"].nunique()
    assert s["n_flies_all_hours"] == s["n_flies_in_window"] + 1
    assert s["date_first"] <= s["date_last"] and s["date_first"] in set(day["date"])
    assert re.fullmatch(r"\d\d:\d\d", s["first_trial_start_min"]) and s["first_trial_start_min"] <= s["first_trial_start_max"]
    assert "oct" not in " ".join(facts.index)


def test_cohort_label_is_branch_0_label_verbatim_with_no_month_strip():       # open-items fix 2026-12-12 r1
    import inspect
    for c in cd.COHORTS:
        assert pp.cohort_label(c) == cd.COHORTS[c].label
        assert "(Dec)" not in pp.cohort_label(c) and "(Nov)" not in pp.cohort_label(c)
    assert ".replace(" not in inspect.getsource(pp.cohort_label)             # the month strip was dead after the merge
