import numpy as np
import pandas as pd
import pytest
import yaml

import _coupling_fixtures as fx
from per_analysis import starvation as sv
from _starvation_fixtures import make_layer, make_roster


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
