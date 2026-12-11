"""Roster and trial index for the PER-retraction (tuck) analysis."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from per_analysis import tuck_data as td


def test_rig_of():
    assert td.rig_of("december_07_batch_1_rig_3") == 3
    assert td.rig_of("december_07_batch_1_rig_2") == 2
    assert td.rig_of("december_07_batch_1") == 1


def _flags(tmp_path: Path) -> Path:
    p = tmp_path / "flags.csv"
    p.write_text('dataset,fly,fly_number,"FLY-State(1, 0, -1)",comment\n'
                 "D,b1,1,1,kept\nD,b1,2,0,male\nD,b1,3,-1,nrlight\n")
    return p


def _wide(rows):
    base = dict(dataset="D", fly="b1", trial_type="testing", trial_odor_on_s=30.1,
                trial_odor_off_s=40.1, trial_light_on_s=float("nan"), fps=40.0,
                frozen=False, trace_len=2805)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_flag_states(tmp_path):
    wide = _wide([dict(fly_number=n, trial_label="testing_1_isoamylacetate-1") for n in (1, 2, 3, 4)])
    roster = td.roster_from_wide(wide, flagged_csv=_flags(tmp_path))
    assert sorted(roster["fly_number"].astype(int)) == [1, 4]   # state 1 kept, absent kept


def test_frozen_rows_excluded(tmp_path):
    wide = _wide([dict(fly_number=1, trial_label="testing_1_isoamylacetate-1", frozen=True),
                  dict(fly_number=4, trial_label="testing_1_isoamylacetate-1")])
    roster = td.roster_from_wide(wide, flagged_csv=_flags(tmp_path))
    assert list(roster["fly_number"].astype(int)) == [4]


def test_orphan_duplicate_trial_keeps_longest(tmp_path):
    wide = _wide([dict(fly_number=4, trial_label="testing_3_citral-1", trace_len=400),
                  dict(fly_number=4, trial_label="testing_3_citral-1", trace_len=2805)])
    idx = td.index_from_wide(wide, flagged_csv=_flags(tmp_path))
    assert len(idx) == 1 and int(idx["trace_len"].iloc[0]) == 2805
    assert int(idx["trial_num"].iloc[0]) == 3 and idx["odor"].iloc[0] == "citral-1"


def test_window_uses_first_pretest():
    starts = [dt.datetime(2026, 11, 3, h, m) for h, m in ((9, 39), (9, 40), (16, 19), (16, 20))]
    got = td.in_window(pd.Series(starts), ("09:40", "16:20"))
    assert list(got) == [False, True, True, False]
    assert not td.in_window(pd.Series([None]), ("09:40", "16:20")).iloc[0]


def test_eye_scale_prefers_fly_then_rig(tmp_path):
    import json
    for rig_batch, fly, val in (("b_rig_2", 1, 40.0), ("c_rig_2", 1, 44.0), ("d", 1, 50.0)):
        g = tmp_path / "D" / rig_batch / "geometry"
        g.mkdir(parents=True)
        (g / f"fly{fly}_geometry_stats.json").write_text(json.dumps({"x": {"eye_scale_px": val}}))
    table = td.eye_scale_table(tmp_path)
    assert td.eye_scale(table, "D", "b_rig_2", "1") == 40.0          # the fly's own value
    assert td.eye_scale(table, "D", "e_rig_2", "1") == 42.0          # rig 2 median fallback
    assert td.eye_scale(table, "D", "f_rig_3", "1") != td.eye_scale(table, "D", "f_rig_3", "1")  # no rig-3 data -> NaN


def test_forward_axis_points_away_from_anchor():
    import numpy as np
    left = pd.DataFrame(dict(x_class1=[640.0], y_class1=[250.0], x_class0=[615.0], y_class0=[200.0],
                             eye_live_x=[np.nan], eye_live_y=[np.nan], x_anchor=[0.0], distance_0_1=[50.0]))
    right = left.assign(x_class1=[590.0], x_anchor=[1080.0])
    assert td.tip_signals(left)[0][0] == 25.0      # anchor left: tip further right = forward
    assert td.tip_signals(right)[0][0] == 25.0     # mirrored rig: tip further left = forward
    assert td.tip_signals(left)[1][0] == 50.0


def test_read_signals_without_live_eye_columns(tmp_path):
    f = tmp_path / "x_fly1_distances.parquet"
    pd.DataFrame(dict(x_class1=[640.0], y_class1=[250.0], x_class0=[615.0], y_class0=[200.0],
                      x_anchor=[0.0], distance_0_1=[50.0])).to_parquet(f)
    d = td.read_signals(f)
    assert td.tip_signals(d)[0][0] == 25.0


def test_per_signal_is_distance_times_production_angle_multiplier():
    d = pd.DataFrame(dict(distance_0_1=[50.0, 50.0, 50.0], angle_centered_pct=[-20.0, 0.0, 100.0]))
    got = td.per_signal(d)
    assert got[0] == 50.0 and got[1] == 50.0 and got[2] == pytest.approx(100.0)


def test_light_only_trials_are_dropped_from_every_analysis():
    import pandas as pd
    from per_analysis.tuck_data import drop_light_only
    idx = pd.DataFrame({"trial_label": ["testing_9_isoamylacetate-1", "testing_10_lightonly",
                                        "testing_17_LightOnly", "testing_3_citral-1"]})
    assert list(drop_light_only(idx)["trial_label"]) == ["testing_9_isoamylacetate-1", "testing_3_citral-1"]


def test_include_frozen_keeps_frozen_rows(tmp_path):
    wide = _wide([dict(fly_number=1, trial_label="testing_1_isoamylacetate-1", frozen=True),
                  dict(fly_number=4, trial_label="testing_1_isoamylacetate-1")])
    roster = td.roster_from_wide(wide, flagged_csv=_flags(tmp_path), include_frozen=True)
    assert sorted(roster["fly_number"].astype(int)) == [1, 4]


def test_load_roster_and_trial_index_pass_include_frozen(tmp_path, monkeypatch):
    wide = _wide([dict(fly_number=1, trial_label="testing_1_isoamylacetate-1", frozen=True),
                  dict(fly_number=4, trial_label="testing_1_isoamylacetate-1")])
    monkeypatch.setattr(td, "load_wide", lambda phases, datasets: wide)
    monkeypatch.setattr(td, "_first_ts", lambda *a, **k: None)
    monkeypatch.setattr(td, "distances_path", lambda *a, **k: None)
    monkeypatch.setattr(td, "FLAGGED_CSV", _flags(tmp_path))
    assert list(td.load_roster(["D"])["fly_number"].astype(int)) == [4]
    roster = td.load_roster(["D"], include_frozen=True)
    assert sorted(roster["fly_number"].astype(int)) == [1, 4]
    assert sorted(td.trial_index(roster, include_frozen=True)["fly_number"].astype(int)) == [1, 4]
    assert list(td.trial_index(roster)["fly_number"].astype(int)) == [4]
