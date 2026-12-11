"""Part C: proboscis events (tucks, extensions) vs abdomen movement."""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis.abdomen_coupling import (curl_onsets, curl_within, event_triggered, extension_events,
                                           match_geometry_fly, null_triggered)

FPS = 40.0


def _geom(path, eye, n=400):
    pd.DataFrame(dict(timestamp=np.arange(n) / FPS, eye_x=eye[0], eye_y=eye[1],
                      abdomen_bend_deg=np.full(n, 30.0), abdomen_angle_deg=np.full(n, 150.0),
                      abdomen_angle_pct=np.full(n, 10.0))).to_parquet(path)


def test_fly_match_by_eye_position(tmp_path):
    trial = "b_testing_1"
    g = tmp_path / "geometry" / trial
    g.mkdir(parents=True)
    _geom(g / f"{trial}_fly1_geometry.parquet", (500, 200))     # slots swapped vs production
    _geom(g / f"{trial}_fly2_geometry.parquet", (100, 200))
    assert match_geometry_fly((102, 199), g, 1).name == f"{trial}_fly2_geometry.parquet"
    assert match_geometry_fly((498, 203), g, 1).name == f"{trial}_fly1_geometry.parquet"
    assert match_geometry_fly((300, 200), g, 1) is None                  # > 25 px from every slot
    assert match_geometry_fly((100, 200), tmp_path / "nope", 1) is None  # no geometry folder


def _signal_with_bumps(onsets, n=4000, rise=20.0, dur=0.5):
    t = np.arange(n) / FPS
    v = np.full(n, 30.0)
    for o in onsets:
        v[(t >= o) & (t < o + dur)] += rise
    return t, v


def test_triggered_alignment():
    events = pd.DataFrame(dict(trial_key=["k"] * 3, onset_s=[10.0, 40.0, 70.0]))
    t, v = _signal_with_bumps([10.5, 40.5, 70.5])
    tr = event_triggered(events, {"k": (t, v)}, half_window_s=3.0, dt=0.025)
    assert set(tr["event_id"]) == {0, 1, 2}
    m = tr.groupby("t_rel")["value"].mean()
    peak = m[m == m.max()].index
    assert peak.min() >= 0.5 - 1e-9 and peak.max() < 1.0
    assert np.isclose(m.loc[np.isclose(m.index, -1.0)].iloc[0], 30.0)


def test_triggered_window_past_trial_edge_is_nan():
    events = pd.DataFrame(dict(trial_key=["k"], onset_s=[1.0]))
    t, v = _signal_with_bumps([])
    tr = event_triggered(events, {"k": (t, v)}, half_window_s=3.0, dt=0.5)
    assert tr.loc[tr["t_rel"] < -1.0, "value"].isna().all()
    assert tr.loc[tr["t_rel"] >= 0, "value"].notna().all()


def test_null_destroys_alignment():
    on = list(np.arange(5.0, 95.0, 6.0))
    events = pd.DataFrame(dict(trial_key=["k"] * len(on), onset_s=on))
    t, v = _signal_with_bumps([o + 0.5 for o in on], dur=0.25)
    obs = event_triggered(events, {"k": (t, v)}, half_window_s=2.0, dt=0.025).groupby("t_rel")["value"].mean()
    null = null_triggered(events, {"k": (t, v)}, half_window_s=2.0, dt=0.025, n_shifts=50, seed=0)
    at = null.loc[np.isclose(null["t_rel"], obs.idxmax())].iloc[0]
    assert obs.max() > at["hi"]                       # the aligned peak is outside the null band
    assert at["mean"] < 30.0 + 0.5 * 20.0             # and the null mean is flattened


def test_curl_onsets_and_within():
    t, bend = _signal_with_bumps([12.0, 50.0])
    on = curl_onsets(t, bend, rise_deg=10.0, min_s=0.3)
    assert np.allclose(on, [12.0, 50.0], atol=0.05)
    events = pd.DataFrame(dict(trial_key=["k", "k", "k"], onset_s=[12.5, 49.6, 80.0]))
    r = curl_within(events, {"k": on}, tol_s=1.0)
    assert list(r["curl"]) == [True, True, False]
    assert np.isclose(r["lag_s"].iloc[0], -0.5)      # negative = abdomen first
    assert np.isclose(r["lag_s"].iloc[1], 0.4)
    assert np.isnan(r["lag_s"].iloc[2])


def test_extension_events_need_size_and_duration():
    n = 4000
    d = np.full(n, 40.0)
    d[800:840] += 20.0          # 1.0 s, 20 px = 0.5 eu: an extension
    d[2000:2004] += 20.0        # 0.1 s: too short
    d[3000:3080] += 5.0         # 0.125 eu: too small
    on = extension_events(d, FPS, rest=40.0, eye_px=40.0)
    assert np.allclose(on, [20.0], atol=0.05)


def test_load_abdomen_uses_frame_clock_of_production(tmp_path):
    from per_analysis.abdomen_coupling import load_abdomen
    n = 2400
    p = tmp_path / "g.parquet"
    pd.DataFrame(dict(frame=np.arange(n), timestamp=np.arange(n) / 39.0,      # camera ran at 39 fps
                      abdomen_bend_deg=np.full(n, 30.0))).to_parquet(p)
    a = load_abdomen(p, fps=40.0)                                             # production: frame / 40
    assert np.isclose(a["t"][1200], 30.0)
    assert np.isclose(load_abdomen(p)["t"][1200], 1200 / 39.0)                # no fps: timestamp


def test_null_band_is_baselined_per_event():
    rng = np.random.default_rng(3)
    n, on = 4000, list(np.arange(5.0, 95.0, 6.0))
    t = np.arange(n) / FPS
    v = np.cumsum(rng.normal(0, 0.5, n))                                      # drifting level
    events = pd.DataFrame(dict(trial_key=["k"] * len(on), onset_s=on))
    raw = null_triggered(events, {"k": (t, v)}, half_window_s=2.0, dt=0.025, n_shifts=100, seed=0)
    based = null_triggered(events, {"k": (t, v)}, half_window_s=2.0, dt=0.025, n_shifts=100, seed=0,
                           baseline=(-2.0, -0.5))
    at = lambda d: d.loc[np.isclose(d["t_rel"], 1.0)].iloc[0]  # noqa: E731
    assert at(based)["hi"] - at(based)["lo"] < 0.6 * (at(raw)["hi"] - at(raw)["lo"])
    assert abs(based.loc[(based["t_rel"] >= -2) & (based["t_rel"] < -0.5), "mean"].mean()) < 1e-6


def test_fast_null_hit_rate_matches_curl_within():
    from per_analysis.abdomen_coupling import hit_rate
    curls = {"a": np.array([5.0, 20.0]), "b": np.array([3.0])}
    ev = pd.DataFrame(dict(trial_key=["a", "a", "b", "b"], onset_s=[5.5, 12.0, 2.2, 9.0]))
    slow = curl_within(ev, curls, tol_s=1.0)["curl"].mean()
    assert np.isclose(hit_rate(ev["trial_key"].to_numpy(), ev["onset_s"].to_numpy(float), curls, tol_s=1.0), slow)


# ── abdomen movement: up or down from rest, until it is back at rest (user rule 2026-12-09) ──
def _bend(*segs):
    """Concatenate (seconds, start_deg, end_deg) linear segments at FPS, plus +-1 deg noise."""
    parts = [np.linspace(a, b, int(round(s * FPS)), endpoint=False) for s, a, b in segs]
    x = np.concatenate(parts)
    return np.arange(len(x)) / FPS, x + np.random.default_rng(0).uniform(-1, 1, len(x))


def test_movement_up_bump_spans_from_leaving_rest_to_return():
    from per_analysis.abdomen_coupling import movement_spans
    t, b = _bend((10, 0, 0), (0.5, 0, 30), (1, 30, 30), (0.5, 30, 0), (10, 0, 0))
    sp = movement_spans(t, b)
    assert len(sp) == 1
    s0, s1 = sp[0]
    assert 9.9 <= s0 <= 10.2 and 11.8 <= s1 <= 12.2      # not where it crosses 10 deg


def test_movement_dip_then_curl_then_low_plateau_is_one_movement():
    from per_analysis.abdomen_coupling import movement_spans
    t, b = _bend((10, 0, 0), (0.5, 0, -20), (0.5, -20, -20), (0.5, -20, 40), (1, 40, 40),
                 (0.3, 40, -12), (3, -12, -12), (1, -12, 0), (10, 0, 0))
    sp = movement_spans(t, b)
    assert len(sp) == 1
    s0, s1 = sp[0]
    assert s0 <= 10.2 and s1 >= 16.5                       # through the slow return


def test_movement_ignores_noise_and_short_blips():
    from per_analysis.abdomen_coupling import movement_spans
    t, b = _bend((10, 0, 0), (0.1, 0, 25), (0.1, 25, 0), (10, 0, 0))
    assert movement_spans(t, b) == []


def test_movement_two_separate_moves():
    from per_analysis.abdomen_coupling import movement_spans
    t, b = _bend((5, 0, 0), (0.3, 0, -25), (1, -25, -25), (0.3, -25, 0), (5, 0, 0),
                 (0.3, 0, 30), (1, 30, 30), (0.3, 30, 0), (5, 0, 0))
    assert len(movement_spans(t, b)) == 2


def test_movement_rest_is_resting_level_not_median():
    from per_analysis.abdomen_coupling import movement_spans
    # moving 45 % of the trial: the median sits inside the movement, the rest level does not
    t, b = _bend((11, 0, 0), (0.5, 0, 35), (8, 35, 35), (0.5, 35, 0), (0.5, 0, 0))
    sp = movement_spans(t, b)
    assert len(sp) == 1 and 10.8 <= sp[0][0] <= 11.2


def test_movement_rest_follows_a_level_shift_across_the_movement():
    from per_analysis.abdomen_coupling import movement_spans
    # resting at -5 before, the fly settles at 0 after: start at the dip, not 5 s early
    t, b = _bend((10, -5, -5), (0.5, -5, -25), (0.5, -25, 30), (1, 30, 30), (0.5, 30, 0), (20, 0, 0))
    sp = movement_spans(t, b)
    assert len(sp) == 1 and 9.8 <= sp[0][0] <= 10.3 and sp[0][1] <= 12.8


def test_load_abdomen_returns_points_nan_on_neighbour_frames(tmp_path):
    from per_analysis.abdomen_coupling import load_abdomen
    n = 6
    pct = np.full(n, 10.0)
    pct[3] = np.nan                                                  # frame 3: a neighbour's abdomen
    p = tmp_path / "g.parquet"
    pd.DataFrame(dict(frame=np.arange(n), timestamp=np.arange(n) / FPS, abdomen_bend_deg=np.full(n, 30.0),
                      abdomen_angle_pct=pct, abdomen_tip_disp_px=np.full(n, 5.0), tip_x=np.full(n, 130.0),
                      tip_y=np.full(n, 10.0), abdomen_x=np.full(n, 100.0), abdomen_y=np.zeros(n),
                      eye_x=np.zeros(n), eye_y=np.zeros(n), proboscis_x=np.full(n, -20.0),
                      proboscis_y=np.full(n, 30.0))).to_parquet(p)
    a = load_abdomen(p, fps=FPS)
    for k in ("tip_x", "tip_y", "abd_x", "abd_y"):
        assert np.isnan(a[k][3]) and np.isfinite(a[k][2])
    assert np.isfinite(a["eye_x"][3]) and np.isnan(a["bend"][3]) and np.isnan(a["tip_disp"][3])
    assert a["pro_x"][3] == -20.0 and a["pro_y"][3] == 30.0


def test_load_abdomen_without_point_columns_gives_nan_points(tmp_path):
    from per_analysis.abdomen_coupling import load_abdomen
    p = tmp_path / "g.parquet"
    pd.DataFrame(dict(frame=np.arange(4), timestamp=np.arange(4) / FPS, abdomen_bend_deg=np.ones(4))).to_parquet(p)
    a = load_abdomen(p, fps=FPS)
    assert all(len(a[k]) == 4 and np.isnan(a[k]).all()
               for k in ("tip_x", "tip_y", "abd_x", "abd_y", "eye_x", "eye_y", "pro_x", "pro_y"))


def test_extension_runs_carry_the_extension_onsets():
    from per_analysis.abdomen_coupling import extension_runs
    d = np.full(800, 50.0)
    d[200:240] = 70.0                                                # a 1 s extension
    d[500:505] = 70.0                                                # a 0.125 s blip: too short
    runs = extension_runs(d, FPS, 50.0, 40.0)
    assert runs.shape == (1, 2) and runs[0, 1] > runs[0, 0]
    assert np.allclose(runs[:, 0] / FPS, extension_events(d, FPS, 50.0, 40.0))
