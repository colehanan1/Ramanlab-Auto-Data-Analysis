"""Tuck (proboscis pulled in tighter than rest) and extension detector on raw eye->tip px."""
from __future__ import annotations

import numpy as np
import pytest

from per_analysis.tucks import TuckParams, detect_events, nan_fraction, trial_rest

FPS, EYE, P = 40.0, 50.0, TuckParams()
REST_WIN = (20.0, 30.0)


def flat(seconds=70.0, level=50.0):
    return np.full(int(seconds * FPS), level, dtype=float)


def add_sawtooth(x, t0, depth, recover_s=8.0, drop_frames=2):
    i0 = int(round(t0 * FPS))
    base = x[i0 - 1]
    for k in range(drop_frames):
        x[i0 + k] = base - depth * (k + 1) / drop_frames
    n = int(recover_s * FPS)
    lo = base - depth
    for k in range(n):
        j = i0 + drop_frames + k
        if j < len(x):
            x[j] = min(x[j], lo + depth * k / n)
    return x


def tucks(ev):
    return ev[ev["kind"] == "tuck"].reset_index(drop=True)


def test_step_sawtooth_is_one_tuck():
    x = add_sawtooth(flat(), 31.0, 8.0)
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 1
    assert abs(ev.loc[0, "onset_s"] - 31.0) <= 0.05
    assert ev.loc[0, "depth_px"] == pytest.approx(8.0, abs=0.5)
    assert ev.loc[0, "depth_eu"] == pytest.approx(8.0 / EYE, abs=0.01)
    assert bool(ev.loc[0, "at_rest_before"])


def test_second_tuck_during_recovery():
    x = add_sawtooth(flat(), 31.0, 8.0)
    x = add_sawtooth(x, 35.0, 6.0)
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 2
    assert abs(ev.loc[1, "onset_s"] - 35.0) <= 0.05
    assert not bool(ev.loc[1, "at_rest_before"])


def test_per_return_not_a_tuck():
    x = flat()
    i0, i1 = int(31 * FPS), int(33 * FPS)
    x[i0:i1] = 80.0
    ev = detect_events(x, FPS, REST_WIN, P, EYE)
    assert (ev["kind"] == "extension").sum() == 1
    assert (ev["kind"] == "tuck").sum() == 0


def test_single_frame_glitch():
    x = flat()
    x[int(31 * FPS)] = 30.0
    ev = detect_events(x, FPS, REST_WIN, P, EYE)
    assert (ev["kind"] == "tuck").sum() == 0
    assert "glitch" in set(ev.loc[ev["kind"] == "rejected", "reject_reason"])


def test_slow_drift():
    x = flat()
    i0, n = int(31 * FPS), int(10 * FPS)
    x[i0:i0 + n] = 50.0 - 8.0 * np.arange(n) / n
    x[i0 + n:] = 42.0
    ev = detect_events(x, FPS, REST_WIN, P, EYE)
    assert (ev["kind"] == "tuck").sum() == 0
    assert "slow_drift" in set(ev.loc[ev["kind"] == "rejected", "reject_reason"])


def test_already_tucked():
    x = flat()
    x[: int(12 * FPS)] = 42.0                      # sits 8 px in at the start, rest (20-30 s) is 50
    x = add_sawtooth(x, 5.0, 6.0, recover_s=1.0)    # tucks again from there
    x[int(5 * FPS) + 42: int(12 * FPS)] = 42.0
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 1 and not bool(ev.loc[0, "at_rest_before"])


def test_rest_ignores_a_tuck_inside_the_window():
    x = add_sawtooth(flat(), 24.0, 10.0, recover_s=5.0)
    assert trial_rest(x, FPS, REST_WIN, P, EYE) == pytest.approx(50.0, abs=0.2)


def test_sparse_tracking():
    x = flat()
    x[int(20 * FPS): int(23 * FPS)] = np.nan
    assert nan_fraction(x, FPS, REST_WIN) == pytest.approx(0.30, abs=0.01)


def test_toward_anchor_extension_is_not_a_tuck():
    fwd = add_sawtooth(flat(level=20.0), 31.0, 8.0, recover_s=2.0)   # tip swings back ...
    dist = flat()
    dist[int(31 * FPS): int(33 * FPS)] = 70.0                         # ... while the proboscis extends
    ev = detect_events(fwd, FPS, REST_WIN, P, EYE, dist_px=dist)
    assert (ev["kind"] == "tuck").sum() == 0
    assert "toward_anchor_extension" in set(ev.loc[ev["kind"] == "rejected", "reject_reason"])
    assert (ev["kind"] == "extension").sum() == 1


def test_backward_swing_with_small_distance_drop_is_a_tuck():
    fwd = add_sawtooth(flat(level=20.0), 31.0, 7.0)
    dist = add_sawtooth(flat(), 31.0, 2.5)
    ev = tucks(detect_events(fwd, FPS, REST_WIN, P, EYE, dist_px=dist))
    assert len(ev) == 1 and abs(ev.loc[0, "onset_s"] - 31.0) <= 0.05


def test_long_pull_in_is_one_tuck_with_its_duration():
    x = flat(seconds=90.0, level=90.0)
    i0 = int(48.5 * FPS)
    x[i0: i0 + 12] = np.linspace(90, 60, 12)          # 0.3 s descent
    x[i0 + 12: int(76 * FPS)] = 62.0                    # stays in ~27 s
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 1
    assert 48.4 <= ev.loc[0, "onset_s"] <= 48.6
    assert ev.loc[0, "duration_s"] == pytest.approx(27.2, abs=0.6)


def test_small_dip_then_main_pull_in_is_one_tuck():
    x = flat(level=90.0)
    x[int(47.8 * FPS): int(48.0 * FPS)] = 84.0          # brief first dip ...
    i0 = int(48.4 * FPS)
    x[i0: i0 + 8] = np.linspace(90, 58, 8)              # ... then the real pull-in
    x[i0 + 8: int(70 * FPS)] = 60.0
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 1 and 47.7 <= ev.loc[0, "onset_s"] <= 48.5


def test_tuck_right_after_a_per_counts():
    x = flat()
    x[int(31 * FPS): int(33 * FPS)] = 80.0              # PER ...
    i0 = int(33 * FPS)
    x[i0: int(38 * FPS)] = 40.0                         # ... straight into a pull-in below rest
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 1 and bool(ev.loc[0, "after_extension"])


def test_tuck_lasts_until_back_at_rest_not_just_partway():
    x = flat(seconds=90.0, level=90.0)
    i0 = int(40.0 * FPS)
    x[i0: i0 + 8] = np.linspace(90, 65, 8)                    # fast pull-in, 0.5 eu deep
    x[i0 + 8: int(45.0 * FPS)] = 65.0                         # held 5 s
    x[int(45.0 * FPS): int(51.0 * FPS)] = 86.0                # partly back: still 0.08 eu tucked for 6 s
    ev = tucks(detect_events(x, FPS, REST_WIN, P, EYE))
    assert len(ev) == 1
    assert ev.loc[0, "duration_s"] == pytest.approx(11.0, abs=0.3)
