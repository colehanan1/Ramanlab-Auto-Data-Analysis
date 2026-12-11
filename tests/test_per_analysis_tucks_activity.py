"""Parts D/E: resting proboscis position and pre-odor activity (``per_analysis.activity``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from per_analysis import activity as act
from per_analysis.tucks import ClearParams

FPS = 40.0
EYE = 45.0


def _ramp(x, a, b, v0, v1):
    """Linear move from v0 to v1 over frames [a, b) in place, then hold v1."""
    x[a:b] = np.linspace(v0, v1, b - a)
    x[b:] = v1
    return x


def test_jitter_path_near_zero():
    rng = np.random.default_rng(0)
    dist = 60.0 + rng.normal(0.0, 0.03, int(60 * FPS))
    out = act.trial_activity(dist, dist.copy(), FPS, [(0.0, 30.0)], EYE, odor_on_s=30.0)
    assert out["path_eu_per_s"] < 0.01
    assert out["ext_per_min"] == 0
    assert out["tuck_per_min"] == 0


def test_path_counts_a_real_movement():
    # one 9 px extension and back inside a 30 s window: path ~ 18 px -> 0.6 px/s
    dist = np.full(int(60 * FPS), 60.0)
    dist[400:480] = 69.0
    out = act.trial_activity(dist, dist.copy(), FPS, [(0.0, 30.0)], EYE, odor_on_s=30.0)
    assert out["path_px_per_s"] == pytest.approx(18.0 / 30.0, rel=0.1)
    assert out["path_eu_per_s"] == pytest.approx(out["path_px_per_s"] / EYE)
    assert out["ext_per_min"] == pytest.approx(2.0)          # one extension in 0.5 min


def test_light_excluded_from_pre_window():
    assert act.pre_intervals(30.0, 10.0, 20.0) == [(0.0, 10.0), (20.0, 30.0)]
    assert act.pre_intervals(30.0, np.nan, np.nan) == [(0.0, 30.0)]
    assert act.pre_intervals(30.0, 35.0, 45.0) == [(0.0, 30.0)]    # light after odor onset: untouched
    assert act.pre_intervals(30.0, 10.0, np.nan) == [(0.0, 10.0)]  # unknown light end: cut at light on
    # big movement only while the light is on -> no activity in the pre window
    dist = np.full(int(60 * FPS), 60.0)
    for k in range(int(11 * FPS), int(19 * FPS), 40):
        dist[k:k + 20] = 75.0
    out = act.trial_activity(dist, dist.copy(), FPS, act.pre_intervals(30.0, 10.0, 20.0), EYE, odor_on_s=30.0)
    assert out["path_px_per_s"] == pytest.approx(0.0, abs=1e-9)
    assert out["ext_per_min"] == 0
    assert out["window_s"] == pytest.approx(20.0, abs=0.05)


def test_first_trial_flag():
    idx = pd.DataFrame({
        "fly_id": ["a", "a", "a", "a", "b", "b", "b"],
        "phase": ["testing", "pretest", "testing", "pretest", "testing", "training", "testing"],
        "trial_num": [1, 2, 2, 1, 2, 1, 1],
    })
    flag = act.first_trial_flags(idx)
    assert flag.tolist() == [False, False, False, True, False, True, False]


def test_missing_geometry_gives_nan(tmp_path):
    out = act.abdomen_activity(None, [(0.0, 30.0)])
    assert np.isnan(out["curls_per_min"]) and np.isnan(out["angle_range_5_95"])
    out = act.abdomen_activity(tmp_path / "nope_geometry.parquet", [(0.0, 30.0)])
    assert np.isnan(out["curls_per_min"]) and np.isnan(out["angle_range_5_95"])
    assert act.geometry_path(tmp_path / "b_testing_1" / "b_testing_1_fly1_distances.parquet",
                             "DS", "b_rig_2", "1", root=tmp_path) is None


def test_abdomen_curls_and_range(tmp_path):
    n = int(60 * FPS)
    t = np.arange(n) / FPS
    bend = np.full(n, 20.0)
    bend[200:240] = 35.0            # 1.0 s curl (+15 deg): counts
    bend[600:606] = 35.0            # 0.15 s blip: below curl_min_s
    bend[1400:1480] = 35.0          # after odor onset (30 s): outside
    angle = 180.0 - bend
    g = pd.DataFrame({"timestamp": t, "abdomen_bend_deg": bend, "abdomen_angle_deg": angle,
                      "abdomen_angle_pct": np.zeros(n), "eye_x": 100.0, "eye_y": 200.0})
    p = tmp_path / "x_testing_1_fly1_geometry.parquet"
    g.to_parquet(p)
    out = act.abdomen_activity(p, [(0.0, 30.0)], eye_xy=(102.0, 199.0))
    assert out["curls_per_min"] == pytest.approx(2.0)          # 1 curl / 0.5 min
    assert out["angle_range_5_95"] == pytest.approx(0.0, abs=1e-6)     # curl frames < 5 % of the window
    assert out["abd_slot_ok"]
    # neighbour-abdomen frames (angle_pct blanked) are dropped; a far-off eye = wrong slot -> NaN
    out = act.abdomen_activity(p, [(0.0, 30.0)], eye_xy=(300.0, 199.0))
    assert np.isnan(out["curls_per_min"]) and out["abd_slot_ok"] is False


def test_rest_is_mode_not_mean_when_a_per_fills_part_of_the_window():
    dist = np.full(int(60 * FPS), 50.0)
    dist[int(18 * FPS):int(28 * FPS)] = 80.0           # a 10 s PER inside the 30 s window
    out = act.trial_activity(dist, dist.copy(), FPS, [(0.0, 30.0)], EYE, odor_on_s=30.0)
    assert out["rest_px"] == pytest.approx(50.0, abs=0.5)   # the mean would be 60
    assert out["rest_eu"] == pytest.approx(out["rest_px"] / EYE)
    assert out["rest_per_px"] == pytest.approx(50.0, abs=0.5)


def test_sparse_window_is_insufficient():
    dist = np.full(int(60 * FPS), 50.0)
    dist[: int(10 * FPS)] = np.nan                     # 33 % of the window missing
    out = act.trial_activity(dist, dist.copy(), FPS, [(0.0, 30.0)], EYE, odor_on_s=30.0)
    assert out["insufficient"] and np.isnan(out["rest_px"]) and np.isnan(out["path_eu_per_s"])


def test_tucks_counted_only_when_they_start_in_the_window():
    per = np.full(int(60 * FPS), 50.0)
    per[int(12 * FPS):int(16 * FPS)] = 35.0            # clear tuck: 15 px = 0.33 eu, 4 s
    per[int(35 * FPS):int(40 * FPS)] = 35.0            # during odor: not pre-odor
    out = act.trial_activity(per.copy(), per, FPS, [(0.0, 30.0)], EYE, odor_on_s=30.0, params=ClearParams())
    assert out["tuck_per_min"] == pytest.approx(2.0)   # 1 tuck / 0.5 min


def test_per_fly_value_is_median_over_trials():
    t = pd.DataFrame({"fly_id": ["A", "A", "A", "B"], "rest_px": [1.0, 2.0, 10.0, 3.0],
                      "first_trial": [True, False, False, True], "odor_set": [True, True, True, True],
                      "group": ["s", "s", "s", "u"]})
    pf = act.per_fly_values(t, ["rest_px"], view="all")
    assert pf.set_index("fly_id")["rest_px"].to_dict() == {"A": 2.0, "B": 3.0}
    assert pf.set_index("fly_id")["n_trials"].to_dict() == {"A": 3, "B": 1}
    first = act.per_fly_values(t, ["rest_px"], view="first").set_index("fly_id")["rest_px"]
    assert first.to_dict() == {"A": 1.0, "B": 3.0}


def test_compare_groups_holm_and_permutation():
    rng = np.random.default_rng(1)
    pf = pd.DataFrame({"fly_id": [f"f{i}" for i in range(40)],
                       "grp": ["a"] * 20 + ["b"] * 20,
                       "m1": np.r_[rng.normal(0, 1, 20), rng.normal(3, 1, 20)],
                       "m2": rng.normal(0, 1, 40)})
    res = act.compare_groups(pf, "grp", "a", "b", ["m1", "m2"], n_perm=2000).set_index("measure")
    assert res.loc["m1", "p_mw"] < 0.001 and res.loc["m1", "p_perm"] < 0.01
    assert res.loc["m2", "p_mw"] > 0.01
    assert (res["p_mw_holm"] >= res["p_mw"]).all()
    assert res.loc["m1", "n_a"] == 20 and res.loc["m1", "n_b"] == 20


def test_hour_bin():
    assert act.hour_bin(11.9) == "10-12" and act.hour_bin(12.0) == "12-14" and act.hour_bin(np.nan) == ""


def test_compare_groups_skips_tiny_groups():
    pf = pd.DataFrame({"grp": ["a"] * 2 + ["b"] * 20, "m": np.arange(22.0)})
    res = act.compare_groups(pf, "grp", "a", "b", ["m"], n_perm=200, min_n=5)
    assert np.isnan(res.loc[0, "p_mw"]) and np.isnan(res.loc[0, "p_perm"]) and res.loc[0, "n_a"] == 2
