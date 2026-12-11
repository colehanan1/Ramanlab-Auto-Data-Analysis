"""coupling_data.trial_record: J-identical PER/abdomen traces, body-frame tip, events, trial columns."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import _coupling_fixtures as fx
from per_analysis import abdomen_coupling as ac, coupling_data as cd, tuck_data as td
from per_analysis.tucks import ClearParams, detect_clear_tucks

P = ClearParams()
ABD = ("abd_bend", "abd_bend_rel", "abd_speed", "abd_dist", "tip_ap", "tip_dv", "abd_moving")


def test_worker_matches_j_one_trial(tmp_path, monkeypatch):                     # acceptance 1 in miniature
    from scripts.analysis import per_abdomen_odor_split as j
    monkeypatch.setattr(td, "ABDOMEN_ROOT", tmp_path / "abd")
    row = fx.make_trial(tmp_path, per_bumps=[(35.0, 2.0, 25.0)], tip_moves=[(33.0, 36.0, 12.0)])
    tr = cd.trial_record(row, P)["traces"]
    _, per, abd, dist = j.one_trial(row)
    for mine, theirs in ((tr["per_eu"], per), (tr["abd_speed"], abd), (tr["abd_dist"], dist)):
        assert np.array_equal(np.isnan(mine), np.isnan(theirs)) and np.nanmax(np.abs(mine - theirs)) <= 1e-6


def test_tip_body_frame_rotates_the_tip_displacement(tmp_path):              # acceptance 4 in miniature
    tr = cd.trial_record(fx.make_trial(tmp_path, tip_moves=[(33.0, 36.0, 12.0), (40.0, 41.0, -6.0)]), P)["traces"]
    ok = np.isfinite(tr["tip_ap"]) & np.isfinite(tr["tip_dv"]) & np.isfinite(tr["abd_dist"])
    assert ok.sum() > 1000
    assert np.max(np.abs(np.hypot(tr["tip_ap"][ok], tr["tip_dv"][ok]) - tr["abd_dist"][ok])) <= 1e-3


@pytest.mark.parametrize("mirrored", [False, True])
def test_tip_dv_is_positive_where_the_bend_increases(tmp_path, mirrored):
    tr = cd.trial_record(fx.make_trial(tmp_path, tip_moves=[(33.0, 36.0, 12.0)], mirrored=mirrored), P)["traces"]
    i = cd.ONSET_FRAME + int(4.5 * cd.FPS)                                   # 34.5 s, mid-move
    assert tr["tip_dv"][i] == pytest.approx(12.0 / 40.0, abs=1e-3) and tr["tip_ap"][i] == pytest.approx(0.0, abs=1e-3)
    assert tr["abd_bend_rel"][i] == pytest.approx(12.0, abs=0.5)


def test_per_speed_is_the_gradient_of_the_5_frame_median_of_per_eu(tmp_path):
    tr = cd.trial_record(fx.make_trial(tmp_path, per_bumps=[(31.0, 1.0, 20.0)]), P)["traces"]
    want = np.abs(np.gradient(ac._smooth(tr["per_eu"].astype(float), 40.0, 0.1), 1 / 40.0))
    assert np.array_equal(np.isnan(want), np.isnan(tr["per_speed"]))
    assert np.nanmax(np.abs(want - tr["per_speed"])) <= 1e-4


def test_abd_moving_marks_movement_spans_and_is_nan_without_speed(tmp_path):
    tr = cd.trial_record(fx.make_trial(tmp_path, tip_moves=[(33.0, 36.0, 15.0)]), P)["traces"]
    assert np.nanmax(tr["abd_moving"][(cd.T > 3.5) & (cd.T < 5.5)]) == 1.0
    assert np.nanmax(tr["abd_moving"][cd.T < -1]) == 0.0
    assert np.array_equal(np.isnan(tr["abd_moving"]), np.isnan(tr["abd_speed"]))


def test_events_and_trial_columns(tmp_path):
    row = fx.make_trial(tmp_path, per_bumps=[(22.0, 1.0, 25.0)], per_dips=[(31.0, 1.5, 0.4)],
                        tip_moves=[(33.0, 36.0, 15.0)])
    d = td.read_signals(row["distances_path"])
    raw = detect_clear_tucks(td.per_signal(d), d["distance_0_1"].to_numpy(float), 40.0, 30.0, 40.0, P)
    assert raw["tuck"].sum() == 1                       # the fixture's dip is a clear tuck to the frozen detector
    rec = cd.trial_record(row, P)
    ev = pd.DataFrame(rec["events"])
    assert tuple(ev.columns) == cd.EVENT_COLUMNS
    ext = ev[ev["kind"] == "extension"].iloc[0]
    assert ext["onset_s"] == pytest.approx(-8.0, abs=0.2) and ext["window"] == "before" and ext["amp"] > 0.25
    tuck = ev[ev["kind"] == "tuck"].iloc[0]
    assert tuck["onset_s"] == pytest.approx(1.0, abs=0.2) and tuck["window"] == "onset_0_3"
    assert pd.isna(tuck["direction"]) and tuck["end_s"] > tuck["peak_s"] >= tuck["onset_s"]
    mv = ev[ev["kind"] == "abd_move"].iloc[0]
    assert mv["direction"] == "up" and mv["onset_s"] == pytest.approx(3.0, abs=0.3) and mv["window"] == "during"
    c = rec["cols"]
    assert (c["n_ext_pre"], c["n_tucks_pre"], c["tuck_onset"], c["tuck_odor"], c["has_abdomen"]) == (1, 0, True, True, True)
    assert c["first_tuck_s"] == pytest.approx(1.0, abs=0.2) and c["rest_per_eu"] == pytest.approx(60.0 / 40.0, abs=0.5 / 40.0)  # _mode adds half a 0.5 px bin


def test_foreign_frames_and_missing_stats_give_nan_not_errors(tmp_path):
    row = fx.make_trial(tmp_path, tip_moves=[(33.0, 36.0, 15.0)], foreign=[(34.0, 34.5)], stats=False)
    tr = cd.trial_record(row, P)["traces"]
    i = cd.ONSET_FRAME + int(4.2 * cd.FPS)                                   # 34.2 s: a neighbour-abdomen frame
    assert np.isnan(tr["abd_bend"][i]) and np.isnan(tr["abd_dist"][i])
    assert np.isnan(tr["tip_ap"]).all() and np.isnan(tr["tip_dv"]).all()     # no stats JSON -> no resting tip
    assert np.isfinite(tr["abd_dist"]).sum() > 1000


def test_no_geometry_gives_per_only_trial(tmp_path):
    rec = cd.trial_record(fx.make_trial(tmp_path, geometry=False), P)
    assert rec["cols"]["has_abdomen"] is False and np.isnan(rec["cols"]["abd_frac_finite"])
    assert all(np.isnan(rec["traces"][s]).all() for s in ABD) and np.isfinite(rec["traces"]["per_eu"]).all()
    assert not [e for e in rec["events"] if e["kind"] == "abd_move"]


def test_low_abdomen_coverage_is_not_has_abdomen(tmp_path):
    rec = cd.trial_record(fx.make_trial(tmp_path, foreign=[(0.0, 40.0)]), P)       # 57 % of frames foreign
    assert rec["cols"]["has_abdomen"] is False and rec["cols"]["abd_frac_finite"] < 0.5
    assert all(np.isnan(rec["traces"][s]).all() for s in ABD)


def test_bad_fps_eye_or_file_drop_the_trial_with_a_reason(tmp_path):
    row = fx.make_trial(tmp_path)
    assert cd.trial_record({**row, "fps": 30.0}, P)["drop"] == "fps"
    assert cd.trial_record({**row, "eye_px": 0.0}, P)["drop"] == "eye"
    assert cd.trial_record({**row, "distances_path": str(tmp_path / "none.parquet")}, P)["drop"] == "unreadable"
    assert cd.trial_record(row, P)["drop"] is None


@pytest.mark.parametrize("mirrored, flipped, want", [(False, False, (1, 1)), (True, False, (-1, 1)),
                                                     (False, True, (1, -1))])
def test_ventral_side_and_bend_sign(tmp_path, mirrored, flipped, want):
    # bend_sign = (side the bend grows toward) x ventral_side; +1 = the bend is signed by the body (Facts)
    row = fx.make_trial(tmp_path, tip_moves=[(33.0, 36.0, 12.0)], mirrored=mirrored, bend_flipped=flipped)
    c = cd.trial_record(row, P)["cols"]
    assert (c["ventral_side"], c["bend_sign"]) == want


def test_no_proboscis_leaves_the_bend_sign_undetermined(tmp_path):
    c = cd.trial_record(fx.make_trial(tmp_path, proboscis=False), P)["cols"]
    assert c["ventral_side"] is None and c["bend_sign"] is None and c["has_abdomen"] is True


def test_listed_unusable_fly_is_per_only_but_keeps_its_coverage(tmp_path):
    row = fx.make_trial(tmp_path, tip_moves=[(33.0, 36.0, 15.0)], abdomen_unusable="abdomen clipped by the frame edge")
    rec = cd.trial_record(row, P)
    c = rec["cols"]
    assert c["has_abdomen"] is False and c["abd_frac_finite"] > 0.9 and c["geometry_path"] is not None
    assert c["ventral_side"] is None and c["bend_sign"] is None
    assert all(np.isnan(rec["traces"][s]).all() for s in ABD) and np.isfinite(rec["traces"]["per_eu"]).all()
    assert not [e for e in rec["events"] if e["kind"] == "abd_move"]


def test_load_detector_params_reads_the_json_at_call_time(tmp_path, monkeypatch):
    f = tmp_path / "p.json"
    f.write_text('{"depth_eu": 0.2}')
    assert cd.load_detector_params(f).depth_eu == 0.2
    monkeypatch.setattr(cd, "DETECTOR_PARAMS", f)
    assert cd.load_detector_params() == ClearParams(depth_eu=0.2)
