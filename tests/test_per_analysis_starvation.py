import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

import _coupling_fixtures as fx
from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import starvation as sv
from scripts.analysis import per_starvation as ps
from _starvation_fixtures import SERIES_ODORS, empty_flags, july_scores_for, make_layer, make_roster, write_roster


def _series(**kw):
    return sv.attach_window(sv.series_set(make_layer(**kw)["trials"]), make_roster())


@pytest.fixture(autouse=True)
def _config(tmp_path, monkeypatch):
    """Hermetic: the day window and the 3Oct odor remap come from a temp config, never from config_new.yaml."""
    y = tmp_path / "config_new.yaml"
    y.write_text(yaml.safe_dump({
        "analysis": {"b2b_pair_figures": {"windows": [{"start": "09:40", "end": "16:20"}]}},
        "dataset_overrides": {ds: {"odor_remap": dict(fx.REMAP_3OCT)}
                              for ds in ("3Oct-Training-24-0.1", "3Oct-Control-24-0.1")}}))
    monkeypatch.setattr(sv.cd, "operative_config", lambda: y)


def test_day_window_reads_the_operative_config(tmp_path, monkeypatch):
    y = tmp_path / "c.yaml"
    y.write_text('analysis:\n  b2b_pair_figures:\n    windows:\n      - {start: "10:00", end: "15:00"}\n')
    monkeypatch.setattr(sv.cd, "operative_config", lambda: y)                # never config.CONFIG_YAML
    assert sv.day_window() == ("10:00", "15:00")


def test_session_of_strips_only_the_rig_suffix():
    assert sv.session_of("october_10_batch_2_rig_3") == "october_10_batch_2"
    assert sv.session_of("october_10_batch_2") == "october_10_batch_2"
    assert sv.session_of("july_20_batch_1_rig_2") == "july_20_batch_1"
    assert sv.hours_of("IAA-Sensitivity-18-1") == 18 and sv.hours_of("IAA-Sensitivity-1-1") == 1


def test_series_set_takes_the_1h_level_from_sensitivity_once_and_drops_pre_oct6():
    s = sv.series_set(make_layer()["trials"])
    assert sorted(s["level"].unique()) == [1, 6, 12, 18, 24, 30]
    one = s[s["level"] == 1]
    assert set(one["cohort"]) == {"sensitivity"} and set(one["dataset"]) == {"IAA-Sensitivity-1-1"}
    assert not s["batch"].str.startswith("september").any()
    assert s.attrs["dropped_before_first_date"] == 3 * 14
    assert s["trial_key"].is_unique and "Hex-Sensitivity-1-0.1" not in set(s["dataset"])


def test_series_set_splits_a_session_run_at_two_levels():
    s = sv.series_set(make_layer()["trials"])
    oct10 = s[s["session"] == "october_10_batch_2"]
    assert sorted(oct10["unit"].unique()) == ["IAA-Sensitivity-18-1|october_10_batch_2",
                                              "IAA-Sensitivity-6-1|october_10_batch_2"]
    assert s.groupby("unit")["level"].nunique().eq(1).all() and s.groupby("unit")["date"].nunique().eq(1).all()


def test_series_set_rejects_a_duplicated_1h_level_and_unknown_hours():
    t = make_layer()["trials"]
    one = t[t["dataset"] == "IAA-Sensitivity-1-1"]
    with pytest.raises(ValueError, match="IAA-Sensitivity-1-1"):
        sv.series_set(pd.concat([t, one.head(1).assign(cohort="iaa_starve_series")]))
    with pytest.raises(ValueError, match="duplicate"):
        sv.series_set(pd.concat([t, one.head(1)]))
    odd = t[t["cohort"] == "iaa_starve_series"].head(1).assign(starve_h=9, trial_key="x/y/fly1/pretest_1")
    with pytest.raises(ValueError, match="level"):
        sv.series_set(pd.concat([t, odd]))


def test_attach_window_marks_day_sessions_and_refuses_unknown_flies():
    s = _series()
    per_unit = s.groupby("unit")["in_window"].agg(["min", "max"])
    assert (per_unit["min"] == per_unit["max"]).all()
    assert not s.loc[s["unit"] == "IAA-Sensitivity-1-1|october_12_batch_2", "in_window"].any()   # 17:26
    assert s.loc[s["unit"] == "IAA-Sensitivity-12-1|october_06_batch_1", "in_window"].all()     # 09:47
    raw = sv.series_set(make_layer()["trials"])
    with pytest.raises(ValueError, match="roster"):
        sv.attach_window(raw, make_roster().iloc[1:])
    with pytest.raises(ValueError, match="in_window"):
        sv.attach_window(raw.assign(in_window=True), make_roster())


def test_views_report_all_hours_unavailable_without_out_of_window_rows():
    full = _series()
    assert sv.views_available(full) == {"day_window": True, "all_hours": True}
    assert len(sv.view_rows(full, "all_hours")) > len(sv.view_rows(full, "day_window"))
    day = _series(with_out_of_window=False)
    assert sv.views_available(day) == {"day_window": True, "all_hours": False}
    with pytest.raises(ValueError, match="all-hours"):
        sv.view_rows(day, "all_hours")
    assert sorted(sv.view_rows(day, "day_window")["level"].unique()) == [1, 12, 18]


def test_day_window_removal_matches_the_design():
    r = sv.day_window_removal(make_roster()).set_index("level")
    assert r.loc[1, ["n_flies_all", "n_flies_day"]].tolist() == [24, 16]
    assert r.loc[1, "pct_removed"] == pytest.approx(100 / 3)
    assert r.loc[[1, 6, 12, 18, 24, 30], "check_all_hours"].tolist() == [True, True, False, False, True, True]
    assert r.loc[18, ["n_flies_all", "n_flies_day"]].tolist() == [21, 17]
    assert "september" not in ";".join(r["sessions"])
    assert "october_12_batch_2 17:26" in r.loc[1, "sessions"]


def test_sets_come_from_the_shared_selector(monkeypatch):
    s = _series()
    calls, real = [], sv.cd.sensitivity_set_mask

    def spy(trials, which, *, cohorts=("sensitivity",)):
        calls.append((which, tuple(cohorts)))
        return real(trials, which, cohorts=cohorts)
    monkeypatch.setattr(sv.cd, "sensitivity_set_mask", spy)                 # D1: one selector, never re-derived
    assert sv.SETS == tuple(sv.cd.SENSITIVITY_SETS) == ("pre", "post", "pooled")
    n = {w: len(sv.set_rows(s, w)) for w in sv.SETS}
    assert n["pooled"] == n["pre"] + n["post"] == len(s)
    assert set(sv.set_rows(s, "pre")["phase"]) == {"pretest"}
    assert calls == [(w, sv.SET_COHORTS) for w in sv.SETS] + [("pre", sv.SET_COHORTS)]
    with pytest.raises(ValueError, match="unknown Sensitivity set"):
        sv.set_rows(s, "naive")


def test_level_counts_and_unit_table_tabulate_the_design():
    s = _series()
    c = sv.level_counts(s).set_index(["view", "set", "level"])
    assert c.loc[("all_hours", "pre", 30), ["n_flies", "n_trials", "n_sessions", "n_dates", "powered"]
                 ].tolist() == [7, 49, 1, 1, False]
    assert c.loc[("all_hours", "pooled", 30), "n_trials"] == 98
    assert c.loc[("all_hours", "pre", 1), "dates"] == "2026-10-09;2026-10-12"
    assert c.loc[("all_hours", "post", 6), ["n_rig_folders", "n_sessions"]].tolist() == [2, 2]
    assert c.loc[("day_window", "post", 1), "n_flies"] == 16
    assert ("day_window", "pre", 6) not in c.index
    u = sv.unit_table(s).set_index("unit")
    assert len(u) == 14 and u.loc["IAA-Sensitivity-1-1|october_12_batch_2", "first_pretest"] == "17:26"
    assert u.loc["IAA-Sensitivity-1-1|october_12_batch_2", "window_state"] == "none"      # Analyses r3: 3 states


from per_analysis import coupling_data as cd


PRE = (cd.T >= -10) & (cd.T < 0)
ODOR = (cd.T >= 0) & (cd.T < 10)


def _tr(n=1):
    return {s: np.zeros((n, cd.N_FRAMES), np.float32) for s in sv.TRACE_SIGNALS}


def _tt(n=1, responded=True):
    return pd.DataFrame(dict(trial_key=[f"k{i}" for i in range(n)], rest_per_eu=0.5, responded=responded,
                             tuck_onset=False))


def _ev(rows):
    return pd.DataFrame(rows, columns=["trial_key", "kind", "onset_s"])


def test_abdomen_pre_measures_known_answers():
    tr = _tr()
    tr["abd_moving"][0, np.flatnonzero(PRE)[:100]] = 1
    tr["abd_speed"][0, PRE] = 2.0
    tr["abd_speed"][0, ODOR] = 5.0
    tr["abd_bend"][0, PRE] = np.linspace(0, 100, 400)
    ev = _ev([("k0", "abd_move", s) for s in (-10.0, -9.5, -0.01, 0.0, -10.01, 12.0)])
    m = sv.trial_measures(_tt(), tr, ev).iloc[0]
    assert m["pre_frac_moving"] == pytest.approx(0.25)
    assert m["pre_abd_speed"] == pytest.approx(2.0)
    assert m["pre_moves_per_min"] == pytest.approx(18.0)                 # 3 onsets in [-10, 0), x 6
    assert m["pre_bend_range"] == pytest.approx(90.0, abs=1e-3)
    assert m["evoked_abd_change"] == pytest.approx(3.0)


def test_measures_are_nan_below_half_coverage():
    tr = _tr()
    pre = np.flatnonzero(PRE)
    for s in ("abd_speed", "abd_bend", "abd_moving"):
        tr[s][0, pre[150:]] = np.nan                                      # 150 of 400 finite
    tr["per_eu"][0, pre[:201]] = np.nan                                   # 199 of 400 finite
    m = sv.trial_measures(_tt(), tr, _ev([])).iloc[0]
    for k in ("pre_frac_moving", "pre_abd_speed", "pre_moves_per_min", "pre_bend_range", "evoked_abd_change",
              "pre_per_path", "pre_ext_per_min"):
        assert np.isnan(m[k]), k
    assert m["abd_cov_pre"] == pytest.approx(0.375) and m["per_cov_pre"] == pytest.approx(0.4975)
    assert m["ext_10s"] == 0.0 and m["rest_per_eu"] == 0.5 and m["responded"] == 1.0


def test_proboscis_measures_known_answers():
    tr = _tr()
    tr["per_speed"][0, PRE] = 0.04
    ev = _ev([("k0", "extension", s) for s in (-5.0, 0.0, 9.99, 10.0)])
    m = sv.trial_measures(_tt(), tr, ev).iloc[0]
    assert m["pre_per_path"] == pytest.approx(0.04, rel=1e-5)
    assert m["pre_ext_per_min"] == pytest.approx(6.0)
    assert m["ext_10s"] == 1.0


def test_ext_10s_counts_only_the_first_10s_and_needs_coverage():
    tr = _tr(2)
    tr["per_eu"][1, ODOR] = np.nan
    ev = _ev([("k0", "extension", 10.0), ("k1", "extension", 2.0)])
    m = sv.trial_measures(_tt(2), tr, ev)
    assert m["ext_10s"].iloc[0] == 0.0 and np.isnan(m["ext_10s"].iloc[1])


def test_t3_measures_read_nothing_after_10s():
    rng = np.random.default_rng(0)
    tr = {s: rng.random((3, cd.N_FRAMES)).astype(np.float32) for s in sv.TRACE_SIGNALS}
    ev = _ev([(f"k{i}", k, s) for i in range(3) for k in ("extension", "abd_move") for s in (-4.0, 1.0, 9.0)])
    a = sv.trial_measures(_tt(3), tr, ev)
    late = {s: v.copy() for s, v in tr.items()}
    for v in late.values():
        v[:, cd.T >= 10] = 1e6
    ev2 = pd.concat([ev, _ev([(f"k{i}", k, 12.0) for i in range(3) for k in ("extension", "abd_move")])])
    b = sv.trial_measures(_tt(3), late, ev2)
    pd.testing.assert_frame_equal(a[list(sv.T3_MEASURES)], b[list(sv.T3_MEASURES)])
    assert "responded" not in sv.T3_MEASURES and "ext_10s" in sv.T3_MEASURES and len(sv.T3_MEASURES) == 10
    assert all(sv.MEASURE_INFO[k].end_s <= 10.0 for k in sv.T3_MEASURES)
    assert [k for k in sv.MEASURES if sv.MEASURE_INFO[k].part == "abdomen"] == [
        "pre_frac_moving", "pre_abd_speed", "pre_moves_per_min", "pre_bend_range", "evoked_abd_change"]


def test_trial_measures_keep_row_order_pass_nan_scores_and_need_every_signal():
    tr = _tr(2)
    tr["abd_speed"][1, PRE] = 7.0
    m = sv.trial_measures(_tt(2, responded=[True, None]), tr, _ev([]))
    assert m["trial_key"].tolist() == ["k0", "k1"] and m["pre_abd_speed"].tolist() == [0.0, 7.0]
    assert m["responded"].iloc[0] == 1.0 and np.isnan(m["responded"].iloc[1])
    del tr["per_speed"]
    with pytest.raises(KeyError, match="per_speed"):
        sv.trial_measures(_tt(2), tr, _ev([]))


DAY = [("a", "06", 12), ("c", "07", 18), ("e", "08", 18), ("g", "09", 12), ("h", "09", 1), ("j", "10", 18),
       ("m", "12", 1)]                                                   # the day-window design: only Oct 9 mixes
ALL = DAY + [("b", "06", 24), ("d", "07", 24), ("f", "08", 30), ("i", "09", 6), ("k", "10", 6), ("l", "10", 18),
             ("n", "12", 1)]                                             # the all-hours design


def _units(design, n=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(u, d, h, h + rng.normal(0, 0.01)) for u, d, h in design for _ in range(n)]   # a perfect trend
    u, d, h, v = map(np.array, zip(*rows))
    return v, h, u, d


def test_distinct_assignments_counts_multisets_within_dates():
    lv = pd.Series({u: h for u, _, h in ALL})
    st = pd.Series({u: d for u, d, _ in ALL})
    assert sv.distinct_assignments(lv, st) == 144                         # 2 * 2 * 2 * 3! * 3 * 1
    day = [u for u, _, _ in DAY]
    assert sv.distinct_assignments(lv[day], st[day]) == 2
    assert sv.distinct_assignments(lv, pd.Series("all", index=lv.index)) == 75_675_600


def test_trend_test_enumerates_exactly_and_reports_p_min():
    v, h, u, d = _units(DAY)
    r = sv.stratified_trend_test(v, h, u, d)
    assert r["exact"] and r["n_distinct"] == 2 and r["p_min"] == 0.5 and r["p"] == 0.5
    assert r["rho"] == pytest.approx(stats.spearmanr(v, h)[0])
    assert (r["n_units"], r["n_strata_mixed"], r["n_trials"]) == (7, 1, 70)
    ru = sv.stratified_trend_test(v, h, u, None)
    assert ru["exact"] and ru["n_distinct"] == 210 and ru["p"] < 0.01
    ra = sv.stratified_trend_test(*_units(ALL))
    assert ra["exact"] and ra["n_distinct"] == 144 and ra["p"] == pytest.approx(1 / 144)


def test_trend_test_rejects_units_with_two_levels_or_dates():
    with pytest.raises(ValueError, match="two levels"):
        sv.stratified_trend_test(np.arange(4.0), np.array([1, 1, 6, 12]), np.array(["u1", "u1", "u2", "u2"]),
                                 np.array(["d1"] * 4))
    with pytest.raises(ValueError, match="two strata"):
        sv.stratified_trend_test(np.arange(4.0), np.array([1, 1, 6, 6]), np.array(["u1", "u1", "u2", "u2"]),
                                 np.array(["d1", "d2", "d1", "d1"]))
    r = sv.stratified_trend_test(np.array([1.0, 2.0]), np.array([6, 6]), np.array(["a", "b"]), np.array(["d", "d"]))
    assert np.isnan(r["p"]) and np.isnan(r["rho"])


def test_simulate_series_has_the_october_layout():
    s = sv.simulate_series(seed=1)
    assert len(s) == 1008 and s["unit"].nunique() == 18 and s["date"].nunique() == 6
    lv = s.groupby("date")["hours"].apply(lambda x: tuple(sorted(set(x))))
    assert set(lv[["d1", "d2", "d3"]]) == {(1, 6, 12)} and set(lv[["d4", "d5", "d6"]]) == {(18, 24, 30)}


def test_trend_ci_resamples_flies_within_levels():
    rng = np.random.default_rng(0)
    rows = [(lv, f"{lv}f{f}", lv / 30 + fe + rng.normal(0, 1))
            for lv in (1, 6, 12, 18, 24, 30) for f, fe in enumerate(rng.normal(0, 0.5, 6)) for _ in range(7)]
    h, fl, v = map(np.array, zip(*rows))
    lo, hi = sv.trend_ci(v, h, fl, n_boot=200, seed=0)
    assert lo < stats.spearmanr(v, h)[0] < hi and sv.trend_ci(v, h, fl, n_boot=200, seed=0) == (lo, hi)
    one = np.array(["solo"] * 2 + [f"f{i}" for i in range(16)])              # one level is a single fly
    assert np.isfinite(sv.trend_ci(np.arange(18.0), np.array([1] * 2 + [24] * 16), one, n_boot=100)).all()
    assert np.isnan(sv.trend_ci(np.arange(3.0), np.array([6, 6, 6]), np.array(["a", "b", "c"]), n_boot=20)).all()


def test_trend_test_uses_monte_carlo_above_the_limit_and_is_seeded():
    s = sv.simulate_series(seed=3)
    r = sv.stratified_trend_test(s["value"], s["hours"], s["unit"], s["date"], n_perm=499, seed=1)
    assert not r["exact"] and r["n_distinct"] == 6 ** 6 and r["p_min"] == pytest.approx(1 / 500)
    assert 1 / 500 <= r["p"] <= 1.0
    assert sv.stratified_trend_test(s["value"], s["hours"], s["unit"], s["date"], n_perm=499, seed=1) == r


def test_trend_test_detects_a_planted_trend():
    c = sv.calibrate(n_sims=50, beta=3.0, n_perm=199, seed=0)
    assert c["reject_stratified"] >= 0.9


def test_trend_test_holds_5_percent_without_a_trend_even_under_a_date_confound():
    plain = sv.calibrate(n_sims=300, beta=0.0, confound=0.0, n_perm=199, seed=0)
    assert 0.015 <= plain["reject_stratified"] <= 0.09
    conf = sv.calibrate(n_sims=300, beta=0.0, confound=2.0, date_sd=0.3, n_perm=199, seed=1000)
    assert 0.015 <= conf["reject_stratified"] <= 0.09                    # dates controlled
    assert conf["reject_unstratified"] >= 0.5                             # why the date stratification is needed


def test_level_table_pools_trials_and_greys_underpowered_levels():
    s = _series()
    pre = s[s["phase"] == "pretest"].copy()
    pre["x"] = 0.0
    f1 = pre.loc[pre["level"] == 1, "fly_id"].iloc[0]
    pre = pre[~((pre["fly_id"] == f1) & (pre["trial_num"] > 2))].copy()   # this fly keeps 2 trials
    pre.loc[pre["fly_id"] == f1, "x"] = 10.0
    lt = sv.level_table(pre, "x", n_boot=50, seed=0).set_index("level")
    n1 = int((pre["level"] == 1).sum())
    assert lt.loc[1, "n_trials"] == n1 == 24 * 7 - 5
    assert lt.loc[1, "mean"] == pytest.approx(20.0 / n1)                  # pooled over trials, not 10 / 24 flies
    assert lt.loc[1, "lo"] <= lt.loc[1, "mean"] <= lt.loc[1, "hi"]
    assert lt.loc[30, ["n_flies", "n_trials", "powered"]].tolist() == [7, 49, False]
    assert np.isnan(lt.loc[30, "lo"]) and np.isnan(lt.loc[30, "hi"])
    st = sv.session_table(pre, "x")
    assert st["unit"].is_unique and len(st) == pre["unit"].nunique() == 14




def _batched(batch_sd=0.0, effect=10.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(8):                                                    # 4 trained, 4 control batches
        g = "trained" if b < 4 else "control"
        be = rng.normal(0, batch_sd)
        rows += [(f"b{b}", f"b{b}f{f}", g, (effect if g == "trained" else 0.0) + be + rng.normal(0, 0.1))
                 for f in range(3) for _ in range(5)]
    b, f, g, v = map(np.array, zip(*rows))
    return v, f, b, g


def test_window_means_respect_bounds_and_coverage():
    x = np.zeros((2, cd.N_FRAMES))
    x[0, (cd.T >= 0) & (cd.T < 2)] = 4.0
    x[1, (cd.T >= 10) & (cd.T < 30)] = np.nan
    w = sv.window_means(x)
    assert w.shape == (2, 5) and w[0].tolist() == [0.0, 4.0, 0.0, 0.0, 0.0]
    assert np.isnan(w[1, 4]) and np.isfinite(w[1, :4]).all()


def test_trace_curve_bins_smooths_and_uses_the_named_statistic():
    x = np.zeros((3, cd.N_FRAMES))
    x[0, 1000:1004] = 15.0                                                # one 0.1 s bin of one trial
    t, mean = sv.trace_curve(x, "mean")
    assert len(t) == 450 and t[0] == pytest.approx(-9.9625)
    assert mean[250] == pytest.approx(1.0) and mean.sum() == pytest.approx(5.0)   # 15 / 3 over 5 bins
    assert np.allclose(sv.trace_curve(x, "median")[1], 0.0)


def test_presentation_sets_number_repeated_odors_and_name_the_trained_odor():
    t = make_layer(with_3oct=True)["trials"]
    o = t[t["cohort"] == "3oct_july"].reset_index(drop=True)
    sets = sv.presentation_sets(o)
    assert len(sets) == 9 and sets["all"].all()
    assert sets["3-octonol-0.1 #1"].sum() == 43 and set(o.loc[sets["3-octonol-0.1 #1"], "trial_num"]) == {1}
    assert set(o.loc[sets["3-octonol-0.1 #2"], "trial_num"]) == {8}
    assert set(sv.t2_test_masks(o)) == set(sv.T2_TEST_SETS)
    with pytest.raises(ValueError, match="3-octonol-0.1"):
        sv.t2_test_masks(o.assign(odor="hexanol-0.1"))


def test_batch_contrast_permutes_batches_not_flies():
    v, f, b, g = _batched()
    r = sv.batch_contrast(v, f, b, g, n_perm=2000, n_boot=200, n_perm_mdd=200, seed=0)
    assert r["diff"] == pytest.approx(10.0, abs=0.1) and r["lo"] > 9.5 and r["powered"]
    assert r["p"] > 0.01                                     # 70 batch assignments; a fly-level test gives ~1/2001
    assert r["p"] == fs.fly_perm_test(v, b, g, n_perm=2000, seed=0)
    assert r["n_distinct"] == 70
    assert (r["n_batches_trained"], r["n_flies_trained"], r["n_trials_trained"]) == (4, 12, 60)


def test_mdd_grows_with_batch_to_batch_variation():
    v0, _, b0, g0 = _batched(batch_sd=0.0, effect=0.0)
    v2, _, b2, g2 = _batched(batch_sd=2.0, effect=0.0)
    a = sv.mdd_batch(v0, b0, g0, n_perm=500, seed=0)
    c = sv.mdd_batch(v2, b2, g2, n_perm=500, seed=0)
    assert 0 < a < c < np.inf


def test_t3_odor_table_is_the_intersection_of_the_series_and_every_placed_group():
    t = make_layer(with_3oct=True)["trials"]
    ref = sv.series_set(t)
    placed = {"odor10sp": t[t["cohort"] == "odor10sp"], "3oct_july": t[t["cohort"] == "3oct_july"]}
    tab = sv.t3_odor_table(ref, placed).set_index("odor")
    assert sorted(tab.index[tab["used"]]) == sorted(SERIES_ODORS) and int(tab["used"].sum()) == 7
    assert tab.loc["isoamylacetate-1", ["in_series", "in_odor10sp", "in_3oct_july", "used"]].all()   # acv = IAA (F1)
    assert tab.loc["paraffinoil-100", "in_odor10sp"] and not tab.loc["paraffinoil-100", "used"]
    assert "acv" not in tab.index                                         # the layer's odor is canonical


def test_placement_table_places_groups_next_to_the_24h_level():
    s = _series()
    ref = s[s["phase"] == "testing"].assign(m=0.25)
    ref.loc[ref["level"] == 1, "m"] = 0.75
    t = make_layer()["trials"]
    o = t[t["cohort"] == "odor10sp"].assign(m=1.0)
    odors = sorted(set(ref["odor"]))
    p = sv.placement_table(ref, {"odor10sp": o}, odors=odors, measures=("m",), n_boot=50, seed=0)
    a = p[p["odor"] == "all"]
    lv = a[a["kind"] == "series_level"].set_index("x_hours")
    assert lv.loc[24.0, "mean"] == pytest.approx(0.25) and lv.loc[1.0, "mean"] == pytest.approx(0.75)
    assert not lv.loc[30.0, "powered"] and np.isnan(lv.loc[30.0, "lo"])
    g = a[a["name"] == "odor10sp"].iloc[0]
    assert g["x_hours"] == 24.0 and g["mean"] == pytest.approx(1.0) and g["n_trials"] == 16 * 8   # IAA twice
    assert g["diff_vs_24h"] == pytest.approx(0.75)
    assert g["diff_lo"] == pytest.approx(0.75) and g["diff_hi"] == pytest.approx(0.75)   # constant data
    assert set(p["odors"]) == {";".join(odors)} and "paraffinoil-100" not in g["odors"]


def test_placement_table_has_an_odor_stratum_and_all_pools_trials():
    s = _series()
    ref = s[s["phase"] == "testing"].assign(m=0.0)
    t = make_layer()["trials"]
    o = t[t["cohort"] == "odor10sp"]
    o = o.assign(m=(o["odor"] == "isoamylacetate-1").astype(float))     # only the IAA trials score 1
    odors = sorted(set(ref["odor"]))
    p = sv.placement_table(ref, {"odor10sp": o}, odors=odors, measures=("m",), n_boot=50, seed=0)
    assert set(p["odor"]) == set(odors) | {"all"}
    for od in odors + ["all"]:
        assert set(p.loc[p["odor"] == od, "name"]) == {"1 h", "6 h", "12 h", "18 h", "24 h", "30 h", "odor10sp"}
    g = p[p["name"] == "odor10sp"].set_index("odor")
    assert g.loc["all", "mean"] == pytest.approx(2 / 8) and g.loc["all", "n_trials"] == 128   # Σ/N, not a mean of odor means
    assert g.loc["isoamylacetate-1", ["mean", "n_trials", "n_flies"]].tolist() == [1.0, 32, 16]
    assert g.loc["hexanol-0.1", "n_trials"] == 16 and not g.loc["hexanol-0.1", "powered"]   # 16 trials < 20
    assert g.loc["all", "powered"] and np.isnan(g.loc["hexanol-0.1", "diff_vs_24h"])
    lv24 = p[p["name"] == "24 h"].set_index("odor")
    assert lv24.loc["isoamylacetate-1", "n_trials"] == 16 and not lv24.loc["isoamylacetate-1", "powered"]
    assert np.isnan(g.loc["isoamylacetate-1", "diff_vs_24h"])           # the 24 h cell is below the floor
    assert set(g["composition"]) == {"7 odors, 8 trials per fly (IAA twice)"}
    assert set(lv24["composition"]) == {"7 odors, 7 trials per fly (none repeated)"}
    both = s[s["cohort"] == "sensitivity"]                               # pre-test + post-test: every odor twice
    assert sv.odor_composition(both, odors) == "7 odors, 14 trials per fly (every odor twice)"


# --- Task 7: CLI score-july and build ---
LABELS8 = ["testing_1_3-octonol", "testing_2_acv", "testing_3_benzaldehyde", "testing_4_citral",
           "testing_5_ethylbutyrate", "testing_6_hexanol", "testing_7_linalool", "testing_8_3-octonol"]
PUB = ["3-Octanol (0.1%) 1", "Isoamyl Acetate (1%)", "Benzaldehyde (0.1%)", "Citral (1%)", "Ethyl Butyrate (1%)",
       "Hexanol (0.1%)", "Linalool (1%)", "3-Octanol (0.1%) 2"]


def _build(tmp_path, *, with_out_of_window=True, with_3oct=False, oct3_per_only=False, scores="auto", **kw):
    lay = make_layer(with_out_of_window=with_out_of_window, with_3oct=with_3oct, oct3_per_only=oct3_per_only)
    if isinstance(scores, str):
        scores = july_scores_for(lay["trials"]) if with_3oct else None
    return ps.build(lay["trials"], lay["events"], make_roster(), lay["traces"], out_dir=tmp_path / "out",
                    data_dir=tmp_path / "data", july_scores=scores, flagged_csv=empty_flags(tmp_path),
                    roster_csv=write_roster(lay["trials"], tmp_path / "roster.csv"), **kw)


def test_build_writes_measures_counts_and_units(tmp_path):
    r = _build(tmp_path)
    assert r["status"] == 0 and r["views"] == {"day_window": True, "all_hours": True}
    m = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    assert m["trial_key"].is_unique and set(sv.MEASURES) <= set(m.columns)
    assert set(m["cohort"]) == {"iaa_starve_series", "sensitivity", "odor10sp"}
    c = m[m["in_contrast"]]
    assert set(c.loc[c["cohort"] == "sensitivity", "phase"]) == {"pretest", "testing"}   # all three sets (D1)
    assert set(c.loc[c["cohort"] == "odor10sp", "phase"]) == {"testing"}
    assert m.loc[m["in_series"], "level"].notna().all() and m.loc[~m["in_series"], "level"].isna().all()
    for f in ("T1_day_window_removal.csv", "T1_level_counts.csv", "T1_units.csv"):
        assert (tmp_path / "out" / f).exists(), f
    rem = pd.read_csv(tmp_path / "out" / "T1_day_window_removal.csv").set_index("level")
    assert rem.loc[1, ["n_flies_all", "n_flies_layer_all", "n_flies_day"]].tolist() == [24, 24, 16]


def test_build_stops_without_out_of_window_rows(tmp_path):
    r = _build(tmp_path, with_out_of_window=False)
    assert r["status"] == ps.EXIT_DAY_ONLY
    assert (tmp_path / "out" / "T1_day_window_removal.csv").exists()
    assert not (tmp_path / "data" / "T_trial_measures.parquet").exists()
    r2 = _build(tmp_path, with_out_of_window=False, allow_day_window_only=True)
    assert r2["status"] == 0 and r2["views"] == {"day_window": True, "all_hours": False}
    assert set(pd.read_csv(tmp_path / "out" / "T1_level_counts.csv")["view"]) == {"day_window"}


def test_build_with_3oct_crosschecks_scores_and_keeps_the_layer_source(tmp_path):
    lay = make_layer(with_3oct=True)
    assert _build(tmp_path, with_3oct=True)["status"] == 0
    m = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    o = m[m["cohort"] == "3oct_july"].set_index("trial_key")
    t = lay["trials"].set_index("trial_key").loc[o.index]
    assert len(o) == 344 and o["responded"].notna().all()
    assert o["score_source"].tolist() == t["score_source"].tolist() and (o["score"] == t["score"]).all()
    x = pd.read_csv(tmp_path / "data" / "T_july_crosscheck.csv")
    assert len(x) == 344 and x["match"].all()
    ro = pd.read_csv(tmp_path / "out" / "T2_roster.csv").set_index("group")
    assert ro["n_flies"].to_dict() == {"control": 20, "trained": 23}
    r2 = _build(tmp_path / "b", with_3oct=True, scores=None)                     # score-july never ran
    assert r2["status"] == ps.EXIT_3OCT
    m2 = pd.read_parquet(tmp_path / "b" / "data" / "T_trial_measures.parquet")
    assert "3oct_july" not in set(m2["cohort"]) and (tmp_path / "b" / "out" / "T1_level_counts.csv").exists()
    bad = july_scores_for(lay["trials"])
    bad.loc[bad.index[0], "score"] += 1
    assert _build(tmp_path / "c", with_3oct=True, scores=bad)["status"] == ps.EXIT_3OCT
    x3 = pd.read_csv(tmp_path / "c" / "data" / "T_july_crosscheck.csv")   # written for the coordinator
    assert len(x3) == 344 and int((~x3["match"].astype(bool)).sum()) == 1


def _layer_loaders(monkeypatch, tmp_path, built=("odor10sp", "sensitivity", "iaa_starve_series")):
    lay = make_layer()

    def all_hours(cohorts=None):                                         # plan 0's loader, every clock time
        for c in cohorts:
            if c not in built:
                raise ValueError(f"cohort {c} not built: run scripts/analysis/per_coupling_data.py build --cohorts {c}")
        return lay["trials"][lay["trials"]["cohort"].isin(cohorts)].reset_index(drop=True)

    def day_only(cohorts=None):
        raise AssertionError("cmd_build must read every clock time (cd.load_trials_all_hours)")
    monkeypatch.setattr(ps.cd, "load_trials_all_hours", all_hours)
    monkeypatch.setattr(ps.cd, "load_trials", day_only)
    monkeypatch.setattr(ps.cd, "load_events", lambda kinds=None: lay["events"][lay["events"]["kind"].isin(kinds)])
    monkeypatch.setattr(ps.cd, "load_traces", lambda keys=None, signals=None: lay["traces"](list(keys), list(signals)))
    monkeypatch.setattr(ps.td, "load_roster", lambda *a, **k: make_roster())
    monkeypatch.setattr(ps, "OUT", tmp_path / "out")
    monkeypatch.setattr(ps, "DATA", tmp_path / "data")


def test_cmd_build_reads_every_clock_time_and_stops_without_the_series(tmp_path, monkeypatch):
    _layer_loaders(monkeypatch, tmp_path)
    assert ps.main(["build"]) == 0
    m = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    assert m.loc[m["in_series"], "level"].nunique() == 6                    # 6, 24 and 30 h only exist at all hours
    _layer_loaders(monkeypatch, tmp_path / "b", built=("odor10sp", "sensitivity"))
    assert ps.main(["build"]) == ps.EXIT_NO_SERIES
    assert not (tmp_path / "b" / "data" / "T_trial_measures.parquet").exists()


def _score_july_inputs(tmp_path):
    flies = [("3Oct-Training-24-0.1", "july_20_batch_2", 1, False),
             ("3Oct-Training-24-0.1", "july_24_batch_2_rig_3", 1, True),
             ("3Oct-Control-24-0.1", "july_26_batch_1", 1, False)]
    wide = pd.DataFrame([dict(dataset=d, fly=b, fly_number=n, trial_label=lab, trial_type="testing", frozen=fr,
                              env_0=0.0) for d, b, n, fr in flies for lab in LABELS8 + ["testing_9_lightonly"]])
    wide.to_parquet(tmp_path / "wide.parquet")
    live = wide[~wide["frozen"] & ~wide["trial_label"].str.contains("light")]
    live[["dataset", "fly", "fly_number", "trial_label"]].assign(score=3).to_csv(tmp_path / "live.csv", index=False)
    every = wide[~wide["trial_label"].str.contains("light")]                # frozen rows included, like the real file
    every[["dataset", "fly", "fly_number", "trial_label"]].assign(score=3).to_csv(tmp_path / "x.csv", index=False)
    cols = "odor,is_trained,mean_train,sem_train,n_train,mean_ctrl,sem_ctrl,n_ctrl,p_value,p_holm\n"
    (tmp_path / "m.csv").write_text(cols + "".join(f"{o},False,3.0,0,2,3.0,0,1,1,1\n" for o in PUB))
    (tmp_path / "p.csv").write_text(cols + "".join(f"{o},False,100.0,0,2,100.0,0,1,1,1\n" for o in PUB))
    pd.DataFrame([dict(dataset=d, batch=b, fly_number=n) for d, b, n, _ in flies]).to_csv(
        tmp_path / "roster.csv", index=False)


def _const3(cmd):
    a = dict(zip(cmd[2::2], cmd[3::2]))
    out = pd.read_csv(a["--data-csv"])[["dataset", "fly", "fly_number", "trial_label"]]
    out.assign(score=3, prediction=1).to_csv(a["--output-csv"], index=False)


def test_score_july_cmd_writes_scores_and_every_check(tmp_path):
    _score_july_inputs(tmp_path)
    kw = dict(wide_path=tmp_path / "wide.parquet", pubfig_csvs=(tmp_path / "m.csv", tmp_path / "p.csv"),
              out_dir=tmp_path / "out", data_dir=tmp_path / "data", settings=(Path("/m.json"), 2), runner=_const3,
              cli=Path("/x"), flagged_csv=empty_flags(tmp_path), roster_csv=tmp_path / "roster.csv")
    assert ps.score_july_cmd(live_csv=tmp_path / "live.csv", crosscheck_csv=tmp_path / "x.csv", **kw) == 0
    s = pd.read_csv(tmp_path / "data" / "T_3oct_july_scores.csv")
    assert len(s) == 24 and s["score"].eq(3).all() and int(s["frozen"].sum()) == 8
    chk = pd.read_csv(tmp_path / "out" / "T2_scoring_check.csv")
    assert len(chk) == 16 and chk["match"].all()
    assert pd.read_csv(tmp_path / "out" / "T2_pubfig_check.csv")["match"].all()
    x = pd.read_csv(tmp_path / "out" / "T2_crosscheck.csv")
    assert len(x) == 24 and x["match"].all()                             # every row, frozen ones included
    assert ps.score_july_cmd(live_csv=tmp_path / "live.csv", crosscheck_csv=tmp_path / "live.csv", **kw) == \
        ps.EXIT_SCORING                                                     # 8 frozen rows missing from it
    pd.read_csv(tmp_path / "live.csv").assign(score=2).to_csv(tmp_path / "live2.csv", index=False)
    assert ps.score_july_cmd(live_csv=tmp_path / "live2.csv", crosscheck_csv=None, **kw) == ps.EXIT_SCORING


def test_score_july_cmd_refuses_a_roster_mismatch_before_scoring(tmp_path, capsys):
    _score_july_inputs(tmp_path)
    r = pd.read_csv(tmp_path / "roster.csv")
    r.loc[0, "fly_number"] = 2                                           # same count, another fly
    r.to_csv(tmp_path / "roster.csv", index=False)
    calls = []
    status = ps.score_july_cmd(wide_path=tmp_path / "wide.parquet", live_csv=tmp_path / "live.csv",
                               pubfig_csvs=(tmp_path / "m.csv", tmp_path / "p.csv"), out_dir=tmp_path / "out",
                               data_dir=tmp_path / "data", settings=(Path("/m.json"), 2), runner=calls.append,
                               cli=Path("/x"), flagged_csv=empty_flags(tmp_path), crosscheck_csv=None,
                               roster_csv=tmp_path / "roster.csv")
    assert status == ps.EXIT_SCORING and calls == []                      # the scorer never ran
    assert not (tmp_path / "data" / "T_3oct_july_scores.csv").exists()
    out = capsys.readouterr().out
    assert "missing 3Oct-Training-24-0.1/july_20_batch_2/fly2" in out
    assert "extra 3Oct-Training-24-0.1/july_20_batch_2/fly1" in out


# --- Task 8: CLI analyze ---
FAST = ps.Params(n_boot=30, n_perm=99, n_perm_mdd=99, n_sims=20, n_perm_sim=49, seed=0)
N_DISTINCT = {"day_window": 2, "all_hours": 144}         # the fixture's distinct within-date assignments (Task 3)


def _other(view):
    return next(v for v in sv.VIEWS if v != view)


def _analyzed(tmp_path, **kw):
    _build(tmp_path, **kw)
    lay = make_layer(with_out_of_window=kw.get("with_out_of_window", True), with_3oct=kw.get("with_3oct", False),
                     oct3_per_only=kw.get("oct3_per_only", False))
    meas = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    return ps.analyze(meas, lay["traces"], out_dir=tmp_path / "out", cache_dir=tmp_path / "cells", params=FAST,
                      workers=1)


def test_analyze_writes_every_t1_t3_table_and_the_primary_family(tmp_path):
    r = _analyzed(tmp_path)
    for f in ("T1_levels", "T1_sessions", "T1_trend_tests", "T1_primary", "T1_calibration", "T3_placement",
              "T3_odor_set"):
        assert (tmp_path / "out" / f"{f}.csv").exists(), f
    t = r["T1_trend_tests"]
    assert len(t) == 2 * 3 * 2 * len(sv.MEASURES)                       # views x sets x (date, none) x measures
    assert t["exploratory"].all() and t[["rho_lo", "rho_hi"]].notna().all().all()   # D2: every p exploratory
    view, k = sv.PRIMARY_VIEW, N_DISTINCT[sv.PRIMARY_VIEW]                 # read, never typed: the user may flip it
    assert "primary" not in t.columns and not t["family"].eq("primary").any()      # R4/D2: neither view is primary
    p = t[t["three_set"] & (t["view"] == view)]
    assert p["set"].tolist() == list(sv.SETS) and set(p["family"]) == {f"T1|date|{view}|{sv.PRIMARY_MEASURE}"}
    assert set(zip(p["measure"], p["view"], p["stratified"].astype(bool))) == {(sv.PRIMARY_MEASURE, view, True)}
    assert np.allclose(p["p_holm"], fs.holm(p["p"].to_numpy()))       # Holm across the three sets (D1)
    twin = t[t["three_set"] & (t["view"] == _other(view))]
    assert set(twin["family"]) == {f"T1|date|{_other(view)}|{sv.PRIMARY_MEASURE}"}
    assert np.allclose(twin["p_holm"], fs.holm(twin["p"].to_numpy()))
    assert set(zip(p["n_distinct"], p["p_min"], p["exact"].astype(bool))) == {(k, 1 / k, True)}
    for v in sv.VIEWS:
        assert set(t.loc[t["stratified"] & (t["view"] == v), "n_distinct"]) == {N_DISTINCT[v]}
    pr = r["T1_primary"]
    assert pr["role"].tolist() == ["descriptive"] * 6
    assert pr["view"].tolist() == [view] * 3 + [_other(view)] * 3 and pr["set"].tolist() == list(sv.SETS) * 2
    assert pr["set_label"].tolist() == [cd.SENSITIVITY_SET_LABELS[s] for s in sv.SETS] * 2
    assert set(r["T1_calibration"]["scenario"]) == set(ps.SCENARIOS)
    assert not (tmp_path / "out" / "T2_tests.csv").exists()
    pl = r["T3_placement"]
    assert set(pl["name"]) >= {"odor10sp", "odor10sp_control", "sensitivity_pre", "sensitivity_post",
                               "sensitivity_pooled"}
    assert (pl["view"] == "all_hours").all() and set(pl["odor"]) == set(SERIES_ODORS) | {"all"}


def test_add_holm_adjusts_within_each_family():
    t = pd.DataFrame(dict(family=["T1|date|day_window|pre_frac_moving"] * 3 + ["T1|date|day_window|pre"] * 2,
                          p=[0.03, 0.01, 0.04, 0.01, 0.04]))
    assert np.allclose(ps.add_holm(t)["p_holm"], [0.06, 0.03, 0.06, 0.02, 0.04])


def test_analyze_resumes_from_cached_cells(tmp_path, monkeypatch):
    first = _analyzed(tmp_path)

    def boom(*a, **k):
        raise AssertionError("recomputed a cached cell")
    for name in ("stratified_trend_test", "trend_ci", "level_table", "calibrate", "placement_table"):
        monkeypatch.setattr(ps.sv, name, boom)
    meas = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    second = ps.analyze(meas, make_layer()["traces"], out_dir=tmp_path / "out", cache_dir=tmp_path / "cells",
                        params=FAST, workers=1)
    pd.testing.assert_frame_equal(first["T1_trend_tests"], second["T1_trend_tests"])
    pd.testing.assert_frame_equal(first["T3_placement"], second["T3_placement"])


def test_cache_is_reset_when_parameters_change(tmp_path):
    ps.ensure_cache(tmp_path, ps.Params(n_boot=10))
    (tmp_path / "x.json").write_text("{}")
    ps.ensure_cache(tmp_path, ps.Params(n_boot=10))
    assert (tmp_path / "x.json").exists()
    ps.ensure_cache(tmp_path, ps.Params(n_boot=20))
    assert not (tmp_path / "x.json").exists() and (tmp_path / "_params.json").exists()


def test_analyze_with_3oct_writes_t2_tables_with_batch_tests(tmp_path):
    r = _analyzed(tmp_path, with_3oct=True)
    t2 = r["T2_tests"]
    fams = {"T2_measures"} | {f"T2_windows|{s}|{o}" for s in sv.T2_SIGNALS for o in sv.T2_TEST_SETS}
    assert set(t2["family"]) == fams and set(t2["part"]) == {"abdomen", "per"}
    assert len(t2) == len(sv.MEASURES) + len(sv.T2_SIGNALS) * len(sv.T2_TEST_SETS) * len(sv.T2_WINDOWS)
    assert (t2["n_batches_trained"] == 11).all() and (t2["n_batches_control"] == 10).all()
    assert (t2["n_distinct"] == 352_716).all() and (t2["mdd"] > 0).all()
    assert "exploratory" in t2.columns and t2["exploratory"].astype(bool).all()      # R5: its own exploratory family
    assert pd.read_csv(tmp_path / "out" / "T2_tests.csv")["exploratory"].astype(bool).all()
    c = r["T2_curves"]
    assert c["odor_set"].nunique() == 9 and set(c["group"]) == {"trained", "control"}
    allp = c[(c["signal"] == "per_eu") & (c["odor_set"] == "all")].groupby("group")[["n_flies", "n_batches"]].first()
    assert allp.to_dict("index") == {"control": {"n_flies": 20, "n_batches": 10},
                                     "trained": {"n_flies": 23, "n_batches": 11}}
    assert set(c.loc[c["signal"] == "per_eu", "stat"]) == {"mean"}
    assert set(c.loc[c["signal"] != "per_eu", "stat"]) == {"median"}
    assert "3oct_july" in set(r["T3_placement"]["name"])
    odor_set = r["T3_odor_set"].set_index("odor")
    assert int(odor_set["used"].sum()) == 7 and odor_set.loc["isoamylacetate-1", "in_3oct_july"]   # acv = IAA


def test_analyze_skips_all_hours_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(ps.sv, "PRIMARY_VIEW", "all_hours")             # the recommended view, absent from this layer
    r = _analyzed(tmp_path, with_out_of_window=False, allow_day_window_only=True)
    assert set(r["T1_trend_tests"]["view"]) == {"day_window"}
    pr = r["T1_primary"]
    assert pr["role"].tolist() == ["descriptive"] * 3 and set(pr["view"]) == {"day_window"}   # falls back, never empty
    assert (r["T3_placement"]["view"] == "day_window").all()
    meta = json.loads((tmp_path / "out" / "T_run_meta.json").read_text())
    assert meta["views"]["all_hours"] is False
    assert (meta["descriptive"]["first_view"], meta["descriptive"]["requested_first_view"]) == ("day_window", "all_hours")


def test_primary_view_is_one_switch_and_is_not_cached(tmp_path, monkeypatch):
    _analyzed(tmp_path)

    def boom(*a, **k):
        raise AssertionError("recomputed a cached cell")
    for name in ("stratified_trend_test", "trend_ci", "level_table", "calibrate", "placement_table"):
        monkeypatch.setattr(ps.sv, name, boom)
    old = sv.PRIMARY_VIEW
    new = _other(old)                                                     # whichever view the default is not
    monkeypatch.setattr(ps.sv, "PRIMARY_VIEW", new)
    meas = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    r = ps.analyze(meas, make_layer()["traces"], out_dir=tmp_path / "out", cache_dir=tmp_path / "cells",
                   params=FAST, workers=1)                                # same cache: nothing recomputed
    t = r["T1_trend_tests"].set_index("test_id")
    p = t[t["three_set"]]
    assert set(p["view"]) == {new, old} and set(p["family"]) == {f"T1|date|{v}|{sv.PRIMARY_MEASURE}" for v in (new, old)}
    pr = r["T1_primary"]
    assert set(pr["role"]) == {"descriptive"} and pr["view"].tolist()[:3] == [new] * 3     # the switch only orders rows
    assert pr["view"].tolist()[3:] == [old] * 3
    meta = json.loads((tmp_path / "out" / "T_run_meta.json").read_text())
    assert "primary" not in meta
    assert meta["descriptive"]["first_view"] == new == meta["descriptive"]["requested_first_view"]
    assert meta["descriptive"]["confirmatory"] is False


def test_per_only_3oct_flies_keep_per_rows_and_drop_from_abdomen_rows(tmp_path):
    r = _analyzed(tmp_path, with_3oct=True, oct3_per_only=True)
    t2 = r["T2_tests"]
    ab, per = t2[t2["part"] == "abdomen"], t2[t2["part"] == "per"]
    assert len(ab) == 5 + 2 * 2 * 5 and len(per) == 6 + 1 * 2 * 5        # measures + signals x test sets x windows
    assert (ab["n_batches_control"] == 9).all() and (ab["n_distinct"] == 167_960).all()
    assert (per["n_batches_control"] == 10).all() and (per["n_distinct"] == 352_716).all()
    assert (t2["n_batches_trained"] == 11).all()
    first = ab[ab["test_set"] == "3-octonol-0.1 #1"]
    assert len(first) == 10 and (first["n_trials_control"] == 19).all() and not first["powered"].any()
    assert first[["p", "mdd", "p_holm"]].isna().all().all()                  # greyed: no test, no MDD
    ro = pd.read_csv(tmp_path / "out" / "T2_roster.csv").set_index("group")
    assert ro.loc["control", "per_only_flies"] == "3Oct-Control-24-0.1/july_26_batch_1/fly1"
    assert ro.loc["control", ["n_flies", "n_flies_abdomen", "n_batches_abdomen"]].tolist() == [20, 19, 9]


def test_cmd_analyze_needs_build_first_and_runs_in_a_pool(tmp_path, monkeypatch):
    _layer_loaders(monkeypatch, tmp_path)
    assert ps.main(["analyze"]) == 2                                      # no T_trial_measures.parquet yet
    assert ps.main(["build"]) == 0
    monkeypatch.setattr(ps.sv, "calibrate", lambda **k: dict(beta=0, confound=0, date_sd=1, n_sims=1, n_perm=1,
                                                             reject_stratified=0, reject_unstratified=0))
    assert ps.main(["analyze", "--workers", "2", "--n-boot", "20", "--n-perm", "49"]) == 0
    t = pd.read_csv(tmp_path / "out" / "T1_trend_tests.csv")
    assert len(t) == 2 * 3 * 2 * len(sv.MEASURES)
    meta = json.loads((tmp_path / "out" / "T_run_meta.json").read_text())
    assert meta["params"]["n_boot"] == 20 and len(meta["params"]["data_meta"]) == 40


# ---------------------------------------------------------------------------------------------- figures (plot)
import re  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402

from per_analysis import fig_style as st  # noqa: E402

T1_FIGS = {"T1_design.png", "T1_summary.png"} | {f"T1_{m}.png" for m in sv.MEASURES}
T3_FIGS = {"T3_placement.png"} | {f"T3_by_odor_{m}.png" for m in sv.T3_MEASURES}
T2_FIGS = {"T2_traces_speed.png", "T2_traces_distance.png", "T2_traces_by_odor_speed.png",
           "T2_traces_by_odor_distance.png", "T2_windows.png", "T2_measures.png"}
NOTE = "6, 24 and 30 h ran only 17:41–18:46"                             # the fixture copies the real times


def _texts(fig):
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text()]


def test_plot_writes_every_figure_without_3oct(tmp_path):
    _analyzed(tmp_path)
    paths = ps.plot(tmp_path / "out")
    assert {p.name for p in paths} == T1_FIGS | T3_FIGS and len(paths) == 24
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_plot_adds_the_t2_figures_with_3oct_and_per_only_flies(tmp_path):
    r = _analyzed(tmp_path, with_3oct=True, oct3_per_only=True)
    assert {p.name for p in ps.plot(tmp_path / "out")} == T1_FIGS | T3_FIGS | T2_FIGS
    f = ps.fig_t2_windows(r["T2_tests"], r["T2_curves"])
    notes = [s for s in _texts(f) if s.startswith("underpowered (control n = ")]
    assert notes == ["underpowered (control n = 19 trials, 19 flies)"] * 2  # abdomen x 3-octanol #1, greyed (F4)
    plt.close(f)


def test_every_figure_has_a_question_title_n_and_no_t1_test_claim(tmp_path):
    _analyzed(tmp_path, with_3oct=True, oct3_per_only=True)
    part_n = ps.t2_n_text(pd.read_csv(tmp_path / "out" / "T2_curves.csv"))
    assert part_n == ("abdomen n = 168 / 152 trials, 21 / 19 flies, 11 / 9 batches; "
                      "PER n = 184 / 160 trials, 23 / 20 flies, 11 / 10 batches (trained / control)")   # F4
    seen = set()
    for name, fig in ps.figures(tmp_path / "out"):
        title, sub = fig.t_header
        assert fig.get_suptitle() == title and title.endswith("?") and "n = " in sub, name
        if name.startswith("T2_"):
            assert "trained vs control (batch-confounded)" in title and "tested after training" in sub, name
            assert part_n in sub and "batches" in sub, name              # n per group and per part (B7)
            assert "exploratory (3Oct July is its own family, R5)" in sub, name
        if name.startswith("T2_traces"):
            assert "0.1 s bins, 0.5 s running mean" in sub and "median across trials" in sub, name
        if name.startswith("T1_") and name != "T1_design.png":
            assert "no confirmatory test" in sub, name                    # D2
            assert all("exploratory" in s for s in _texts(fig) if re.search(r"\bp\s*[=(:]", s)), name
        if name.startswith(("T1_", "T3_")):
            assert NOTE in sub, name                                     # the time-of-day mix is named (D2)
        seen.add(name)
        plt.close(fig)
    assert seen == T1_FIGS | T3_FIGS | T2_FIGS


def test_measure_figure_has_a_set_by_view_grid_shared_y_and_greyed_levels(tmp_path):
    r = _analyzed(tmp_path)
    fig = ps.fig_measure(r["T1_levels"], r["T1_sessions"], r["T1_trend_tests"], "pre_frac_moving",
                         {"day_window": True, "all_hours": True}, note=NOTE)
    assert min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text()) >= 9
    assert len(fig.axes) == 6 and len({a.get_ylim() for a in fig.axes}) == 1
    firsts = [a.get_title(loc="left").splitlines()[0] for a in fig.axes]
    assert firsts == [f"{ps.SET_TITLE[s]} · {v}" for s in sv.SETS for v in ("day window", "all hours")]   # D1
    assert any("underpowered (n = 7 flies, 49 trials)" in s for s in _texts(fig))
    plt.close(fig)


def test_summary_figure_names_each_sets_n_in_each_view(tmp_path):
    r = _analyzed(tmp_path)
    counts = pd.read_csv(tmp_path / "out" / "T1_level_counts.csv")
    n = counts.groupby(["view", "set"])[["n_trials", "n_flies"]].sum()   # a fly belongs to one level
    assert n.loc[("all_hours", "pre")].tolist() == [672, 96] and n.loc[("day_window", "pooled")].tolist() == [686, 49]
    fig = ps.fig_summary(r["T1_trend_tests"], counts, {"day_window": True, "all_hours": True}, note=NOTE)
    titles = [a.get_title(loc="left") for a in fig.axes]
    assert [s.splitlines()[0] for s in titles] == ["day window", "all hours"]
    for title, view in zip(titles, ("day_window", "all_hours")):
        for s in sv.SETS:                                                 # D1: every set's n in every view
            t, f = (int(x) for x in n.loc[(view, s)])
            assert f"{ps.SET_TITLE[s]}: {st.n_text(t, f)}" in title, (view, s)
    plt.close(fig)


def test_placement_figure_tells_the_sensitivity_sets_apart_without_colour(tmp_path):
    r = _analyzed(tmp_path)
    f = ps.fig_placement(r["T3_placement"], r["T3_odor_set"], note=NOTE)
    leg = f.legends[0]
    rows = {t.get_text(): h for t, h in zip(leg.get_texts(), leg.legend_handles)}
    sens = {lab: h for lab, h in rows.items() if lab.startswith("Sensitivity")}
    assert len(sens) == 3 and len({h.get_marker() for h in sens.values()}) == 3     # marker and label (D1)
    assert all(any(cd.SENSITIVITY_SET_LABELS[s] in lab for lab in sens) for s in sv.SETS)
    assert any("(IAA twice)" in lab for lab in rows)                    # odor composition named (§4.1)
    plt.close(f)


def test_by_odor_figure_gives_every_cell_its_n_in_every_panel(tmp_path):
    pl = _analyzed(tmp_path)["T3_placement"]
    for m in sv.T3_MEASURES:                                              # every T3_by_odor_<measure>.png
        f = ps.fig_placement_by_odor(pl, m, note=NOTE)
        blocks = {a.get_title(loc="left"): "\n".join(t.get_text() for t in a.texts)
                  for a in f.axes if a.get_title(loc="left")}
        assert set(blocks) == {cd.ODOR_LABELS[o] for o in SERIES_ODORS} | {"all odors"}, m
        for odor, cells in pl[pl["measure"] == m].groupby("odor"):        # B5: each panel's own n, cell by cell
            block = blocks["all odors" if odor == "all" else cd.ODOR_LABELS[odor]]
            for name, t, fl in cells[["name", "n_trials", "n_flies"]].itertuples(index=False):
                assert f"{ps.CELL_SHORT[name]} {int(t)}/{int(fl)}" in block, (m, odor, name)
        if m == sv.PRIMARY_MEASURE:                                       # not the all-odor n
            assert "Odor10sP 32/16" in blocks["IAA"] and "Odor10sP 128/16" in blocks["all odors"]
        assert "n = " not in " ".join(t.get_text() for t in f.legends[0].get_texts()), m
        plt.close(f)


def test_header_note_and_group_colours(tmp_path):
    fig = plt.figure()
    with pytest.raises(ValueError, match="question"):
        ps._header(fig, "Starvation and movement", "n = 4 trials, 2 flies")
    with pytest.raises(ValueError, match="n = "):
        ps._header(fig, "Does it change?", "pooled means")
    ps._header(fig, "Does it change?", "pooled means; n = 4 trials, 2 flies")
    assert fig.t_header == ("Does it change?", "pooled means; n = 4 trials, 2 flies")
    assert fig.get_suptitle() == "Does it change?"
    plt.close(fig)
    removal = sv.day_window_removal(make_roster())
    assert ps.time_of_day_note(removal) == NOTE
    assert ps.time_of_day_note(removal.assign(n_flies_day=removal["n_flies_all"])) == ""
    assert {ps.group_color(f"sensitivity_{s}") for s in sv.SETS} == {st.GROUP["sensitivity"]}
    assert ps.group_color("odor10sp_control") == st.GROUP["odor10sp"]
    with pytest.raises(KeyError):
        ps.group_color("series")


def test_t2_trace_figure_puts_per_on_a_twin_axis(tmp_path):
    r = _analyzed(tmp_path, with_3oct=True)
    f = ps.fig_t2_traces(r["T2_curves"], "abd_speed", by_odor=False)
    assert len(f.axes) == 4                                               # trained, control and their PER twins
    assert any("PER" in a.get_ylabel() for a in f.axes)
    plt.close(f)


# ------------------------------------------------------------------------------ Analyses review round 2 (figures)
def _ax_texts(ax):
    return [t.get_text() for t in ax.texts]


def test_placement_figure_labels_the_underpowered_level_and_drops_the_in_plot_hour_labels(tmp_path):
    r = _analyzed(tmp_path)
    f = ps.fig_placement(r["T3_placement"], r["T3_odor_set"], note=NOTE)
    panels = [a for a in f.axes if a.get_title(loc="left")]
    assert panels
    for a in panels:                                               # s4.1 floor label in every panel; no clutter label
        assert any(s.startswith("30 h: underpowered (n = 7 flies, 49 trials)") for s in _ax_texts(a)), a.get_title(loc="left")
        assert not {"24 h", "30 h"} & set(_ax_texts(a))
    plt.close(f)
    pl = r["T3_placement"]
    f = ps.fig_placement_by_odor(pl, sv.PRIMARY_MEASURE, note=NOTE)
    for a in f.axes:
        assert not {"24 h", "30 h"} & set(_ax_texts(a))
    plt.close(f)


def test_exploratory_p_is_never_printed_as_zero_and_pooled_p_is_flagged_anticonservative(tmp_path):
    assert ps.fmt_p(1 / 10001, p_min=1 / 10001) == "≤ 0.0001"
    assert ps.fmt_p(0.0004, p_min=1 / 10001) == "0.0004"
    assert ps.fmt_p(0.0512, p_min=1 / 10001) == "0.051"
    assert ps.fmt_p(0.5, p_min=0.5) == "≤ 0.5" and ps.fmt_p(1.0, p_min=0.5) == "1.00"
    r = _analyzed(tmp_path)
    counts = pd.read_csv(tmp_path / "out" / "T1_level_counts.csv")
    t = r["T1_trend_tests"].copy()
    t.loc[~t["stratified"].astype(bool), "p"] = 1 / 10001            # a Monte Carlo p at its floor
    t.loc[~t["stratified"].astype(bool), "p_min"] = 1 / 10001
    fig = ps.fig_measure(r["T1_levels"], r["T1_sessions"], t, "pre_frac_moving", {"day_window": True, "all_hours": True},
                         note=NOTE, calibration=r["T1_calibration"])
    txt = " ".join(_texts(fig))
    p_lines = [ln for s_ in _texts(fig) for ln in s_.splitlines() if ln.startswith("exploratory p")]
    assert p_lines and not any(re.search(r"\b0\.00\b(?!\d)", ln) for ln in p_lines)
    assert any("sessions pooled \u2264 0.0001" in ln for ln in p_lines)
    assert "ignores date" in txt and "anti-conservative" in txt
    null = r["T1_calibration"].set_index("scenario").loc["null", "reject_unstratified"]
    assert f"{100 * null:.1f} %" in txt
    plt.close(fig)


def _zero_line(ax):
    return [ln for ln in ax.lines if ln.get_color() == st.NULL and list(ln.get_ydata()) == [0, 0]]


def _null_entries(fig):
    """(text, handle) of every figure-legend entry that names the zero line."""
    return [(t.get_text(), h) for leg in fig.legends for t, h in zip(leg.get_texts(), leg.legend_handles)
            if "no change" in t.get_text()]


def test_null_and_zero_lines_are_drawn_and_labelled(tmp_path):
    # Analyses r3: the zero line is named by a legend entry drawn like the line, never by text on the data near 0.
    r = _analyzed(tmp_path)
    views = {"day_window": True, "all_hours": True}
    fig = ps.fig_measure(r["T1_levels"], r["T1_sessions"], r["T1_trend_tests"], "evoked_abd_change", views, note=NOTE)
    assert all(_zero_line(a) for a in fig.axes[:6])
    [(text, handle)] = _null_entries(fig)
    assert text == "no change (0 deg/s)" and handle.get_color() == st.NULL
    assert not any("no change" in s for a in fig.axes for s in _ax_texts(a))
    plt.close(fig)
    fig = ps.fig_measure(r["T1_levels"], r["T1_sessions"], r["T1_trend_tests"], "pre_frac_moving", views, note=NOTE)
    assert not any(_zero_line(a) for a in fig.axes) and not _null_entries(fig)
    plt.close(fig)
    counts = pd.read_csv(tmp_path / "out" / "T1_level_counts.csv")
    fig = ps.fig_summary(r["T1_trend_tests"], counts, views, note=NOTE)
    assert all("no trend" in _ax_texts(a) for a in fig.axes)
    plt.close(fig)
    f = ps.fig_placement(r["T3_placement"], r["T3_odor_set"], note=NOTE)
    ev = [a for a in f.axes if a.get_title(loc="left") == sv.MEASURE_INFO["evoked_abd_change"].label]
    assert len(ev) == 1 and _zero_line(ev[0]) and len(_null_entries(f)) == 1
    assert not any(_zero_line(a) for a in f.axes if a.get_visible() and a is not ev[0])
    assert not any("no change" in s for a in f.axes for s in _ax_texts(a))
    plt.close(f)
    f = ps.fig_placement_by_odor(r["T3_placement"], "evoked_abd_change", note=NOTE)
    assert all(_zero_line(a) for a in f.axes if a.get_visible()) and len(_null_entries(f)) == 1
    assert not any("no change" in s for a in f.axes for s in _ax_texts(a))
    plt.close(f)


def test_t3_caption_says_the_one_hour_level_is_inside_the_sensitivity_markers(tmp_path):
    r = _analyzed(tmp_path)
    f = ps.fig_placement(r["T3_placement"], r["T3_odor_set"], note=NOTE)
    sub = f.t_header[1]
    assert "1 h level" in sub and "also inside" in sub and "Sensitivity" in sub
    assert len(sub) < 900
    plt.close(f)
    f = ps.fig_placement_by_odor(r["T3_placement"], sv.PRIMARY_MEASURE, note=NOTE)
    assert "also inside" in f.t_header[1]
    plt.close(f)


def test_every_t1_measure_figure_quotes_the_null_false_positive_rate_from_the_csv(tmp_path):
    r = _analyzed(tmp_path)                                    # figures() reads T1_calibration.csv back: "null" must survive
    null = r["T1_calibration"].set_index("scenario").loc["null", "reject_unstratified"]
    got = {n: f.t_header[1] for n, f in ps.figures(tmp_path / "out") if n.startswith("T1_") and n not in
           ("T1_design.png", "T1_summary.png")}
    assert got and all(f"false positives {100 * null:.1f} % under the null" in s for s in got.values())
    plt.close("all")


# ------------------------------------------------------------------------------ Analyses review round 3
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

STRADDLE_UNIT = "IAA-Sensitivity-18-1|october_08_batch_1"
STRADDLE_EARLY = ("1", "2", "3")          # of its 8 flies: one rig folder that started before 09:40


def _straddle(trials, roster):
    """The fixture with october_08_batch_1 (18 h, 8 flies, 10:20) split across the 09:40 window start, as the real
    Oct 8 and Oct 10 18 h sessions are (rig folders 09:36 / 09:58 / 10:12 and 09:28 / 09:43 / 10:00): flies 1-3
    started their pre-test at 09:30, flies 4-8 at 10:20. The layer's in_window and the roster agree."""
    t, r = trials.copy(), roster.copy()
    r.loc[(r["batch"] == "october_08_batch_1") & r["fly_number"].isin(STRADDLE_EARLY),
          "first_pretest"] = pd.Timestamp("2026-10-08 09:30")
    t.loc[(t["batch"] == "october_08_batch_1") & t["fly_number"].isin(STRADDLE_EARLY), "in_window"] = False
    return t, r


def _built_straddle(tmp_path):
    lay = make_layer()
    trials, roster = _straddle(lay["trials"], make_roster())
    r = ps.build(trials, lay["events"], roster, lay["traces"], out_dir=tmp_path / "out", data_dir=tmp_path / "data",
                 flagged_csv=empty_flags(tmp_path), roster_csv=write_roster(trials, tmp_path / "roster.csv"))
    assert r["status"] == 0
    return lay


def _analyzed_straddle(tmp_path):
    lay = _built_straddle(tmp_path)
    meas = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    return ps.analyze(meas, lay["traces"], out_dir=tmp_path / "out", cache_dir=tmp_path / "cells", params=FAST,
                      workers=1)


def test_a_session_straddling_the_window_start_is_partly_inside_with_its_inside_flies():
    trials, roster = _straddle(make_layer()["trials"], make_roster())
    s = sv.attach_window(sv.series_set(trials), roster)
    u = sv.unit_table(s).set_index("unit")
    assert u.loc[STRADDLE_UNIT, ["window_state", "n_flies", "n_flies_day", "first_pretest"]].tolist() == [
        "part", 8, 5, "09:30"]
    assert u.loc["IAA-Sensitivity-12-1|october_06_batch_1", ["window_state", "n_flies_day"]].tolist() == ["all", 8]
    assert u.loc["IAA-Sensitivity-1-1|october_12_batch_2", ["window_state", "n_flies_day"]].tolist() == ["none", 0]
    assert set(u["window_state"]) == {"all", "part", "none"} and "in_window" not in u.columns   # no 2-state flag
    rm = sv.day_window_removal(roster).set_index("level")
    assert u.groupby("level")["n_flies_day"].sum().to_dict() == rm["n_flies_day"].to_dict()   # agrees with the table
    x = s.assign(x=1.0)
    every = sv.session_table(x, "x").set_index("unit")
    assert every.loc[STRADDLE_UNIT, ["window_state", "n_flies", "n_flies_day"]].tolist() == ["part", 8, 5]
    day = sv.session_table(x[x["in_window"]], "x").set_index("unit")
    assert day.loc[STRADDLE_UNIT, ["window_state", "n_flies", "n_flies_day"]].tolist() == ["all", 5, 5]
    assert "in_window" not in every.columns


def test_design_figure_half_fills_a_partly_inside_session_and_counts_its_inside_flies(tmp_path):
    _built_straddle(tmp_path)
    units = pd.read_csv(tmp_path / "out" / "T1_units.csv")
    removal = pd.read_csv(tmp_path / "out" / "T1_day_window_removal.csv")
    fig = ps.fig_design(units, removal)
    ax = fig.axes[0]
    notes = {t.get_text(): t for t in ax.texts}
    part = [s for s in notes if "in window" in s]
    assert part == ["18 h · 8 flies\n(5 in window)"]                     # the label names the flies inside
    x, y = notes[part[0]].xy
    marks = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert [ln.get_fillstyle() for ln in marks if (ln.get_xdata()[0], ln.get_ydata()[0]) == (x, y)] == ["left"]
    assert sum(ln.get_fillstyle() == "left" for ln in marks) == 1        # only this session is half-filled
    inside = int(units["n_flies_day"].sum())
    assert inside == int(removal["n_flies_day"].sum())
    sub = fig.t_header[1]
    assert "half-filled" in sub and f"({inside} inside the day window)" in sub
    assert any("partly inside" in t.get_text() for t in ax.get_legend().get_texts())
    plt.close(fig)


def _ticks(ax):
    """(x centre, line style) of every session tick (one horizontal hlines segment, 1.6 h long) in ``ax``."""
    out = []
    for c in ax.collections:
        if not isinstance(c, LineCollection):
            continue
        for seg in c.get_segments():
            (x0, y0), (x1, y1) = seg[0], seg[-1]
            if y0 == y1 and abs((x1 - x0) - 1.6) < 1e-9:
                out.append((round((x0 + x1) / 2, 6), _dash(c.get_linestyle()[0])))
    return out


def _dash(style):
    offset, seq = style
    return (float(offset), None if seq is None else tuple(float(v) for v in seq))


def _ls(style):
    return _dash(LineCollection([], linestyles=style, linewidths=1.0).get_linestyle()[0])


def test_measure_figure_draws_partly_inside_sessions_in_their_own_style_and_never_says_evening(tmp_path):
    r = _analyzed_straddle(tmp_path)
    s = r["T1_sessions"]
    assert set(s.loc[s["view"] == "day_window", "window_state"]) == {"all"}
    assert set(s.loc[s["view"] == "all_hours", "window_state"]) == {"all", "part", "none"}
    fig = ps.fig_measure(r["T1_levels"], r["T1_sessions"], r["T1_trend_tests"], "pre_frac_moving",
                         {"day_window": True, "all_hours": True}, note=NOTE)
    part, out = _ls(ps.TICK_LS["part"]), _ls(ps.TICK_LS["none"])
    assert len({_ls(v) for v in ps.TICK_LS.values()}) == 3                # three states, three styles
    for ax in fig.axes:
        ticks = _ticks(ax)
        day = ax.get_title(loc="left").splitlines()[0].endswith("day window")
        assert [x for x, ls in ticks if ls == part] == ([] if day else [18.0]), ax.get_title(loc="left")
        assert (not day) or not [x for x, ls in ticks if ls == out]
    assert not any("evening" in t for t in _texts(fig))                   # the styles say what they encode
    assert any("partly inside" in t.get_text() for t in fig.legends[0].get_texts())
    plt.close(fig)


def test_bumping_a_cell_kind_version_recomputes_only_that_kind_with_the_same_numbers(tmp_path, monkeypatch):
    first = _analyzed(tmp_path)
    kinds, real = [], ps._compute

    def spy(spec, params, seed):
        kinds.append(spec["kind"])
        return real(spec, params, seed)
    monkeypatch.setattr(ps, "_compute", spy)
    monkeypatch.setitem(ps.CELL_VERSION, "levels", ps.CELL_VERSION.get("levels", 1) + 1)   # its records changed
    meas = pd.read_parquet(tmp_path / "data" / "T_trial_measures.parquet")
    second = ps.analyze(meas, make_layer()["traces"], out_dir=tmp_path / "out", cache_dir=tmp_path / "cells",
                        params=FAST, workers=1)
    assert kinds == ["levels"] * (len(sv.VIEWS) * len(sv.SETS) * len(sv.MEASURES))
    for name in ("T1_levels", "T1_sessions", "T1_trend_tests", "T3_placement"):
        pd.testing.assert_frame_equal(first[name], second[name])          # same seed: same numbers


def _data_boxes(ax):
    """Display boxes of every marker (points, error-bar caps) and every error-bar line in ``ax``."""
    boxes, px = [], ax.figure.dpi / 72.0
    for ln in ax.lines:
        if not ln.get_visible() or ln.get_marker() in (None, "None", "", " "):
            continue
        r = ln.get_markersize() * px / 2
        xy = ln.get_transform().transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float))
        boxes += [Bbox.from_extents(a - r, b - r, a + r, b + r) for a, b in xy if np.isfinite(a) and np.isfinite(b)]
    for c in ax.collections:
        if isinstance(c, LineCollection) and c.get_visible():
            for seg in c.get_segments():
                p = c.get_transform().transform(np.asarray(seg, dtype=float))
                boxes.append(Bbox.from_extents(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
    return boxes


def test_no_change_label_sits_on_no_marker_or_error_bar_in_the_per_odor_figure(tmp_path):
    pl = _analyzed(tmp_path)["T3_placement"]
    f = ps.fig_placement_by_odor(pl, "evoked_abd_change", note=NOTE)
    f.canvas.draw()
    rend = f.canvas.get_renderer()
    labels = [t for t in f.findobj(matplotlib.text.Text) if t.get_visible() and "no change" in t.get_text()]
    assert labels                                                         # the zero line is still named (s18.6)
    data = [b for a in f.axes if a.get_visible() for b in _data_boxes(a)]
    assert data
    for t in labels:
        bb = t.get_window_extent(rend)
        assert not [b for b in data if bb.overlaps(b)], t.get_text()
    plt.close(f)


# --- open-items fix 2026-12-12 r1: no month tags; dates come from the data (cd.date_range_text) -------------
def test_placed_labels_carry_no_month_tag_and_the_date_range_comes_from_the_data():
    import re
    s = _series()
    ref = s[s["phase"] == "testing"].assign(m=0.25)
    t = make_layer(with_3oct=True)["trials"]
    o = t[t["cohort"] == "odor10sp"].assign(m=1.0)
    j = t[t["cohort"] == "3oct_july"].assign(m=1.0)
    odors = sorted(set(ref["odor"]))
    p = sv.placement_table(ref, {"odor10sp": o, "3oct_july": j}, odors=odors, measures=("m",), n_boot=20, seed=0)
    month = re.compile(r"\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b|Oct.Nov")
    for name, rows in (("odor10sp", o), ("3oct_july", j)):
        lab = p.loc[p["name"] == name, "label"].iloc[0]
        assert not month.search(lab), lab
        assert cd.date_range_text(rows, rows["cohort"].iloc[0]) in lab, lab
    assert not any(month.search(v[1]) for v in sv.PLACED.values())


def test_t3_title_has_no_month_tag():
    pl = pd.DataFrame({"name": ["odor10sp"]})
    assert "(Dec)" not in ps._t3_title(pl, False)
