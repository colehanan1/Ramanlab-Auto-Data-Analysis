import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

import _coupling_fixtures as fx
from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import starvation as sv
from _starvation_fixtures import SERIES_ODORS, make_layer, make_roster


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
    assert not u.loc["IAA-Sensitivity-1-1|october_12_batch_2", "in_window"]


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
