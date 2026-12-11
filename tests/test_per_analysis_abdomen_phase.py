"""PER events vs abdomen movement phase (user request 2026-12-09)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis.abdomen_phase import (classify_event, extension_spans, lagged_corr, movement_table,
                                        shift_moves)

FPS = 40.0


def _sig(n_s, *segs, base=0.0):
    x = np.full(int(n_s * FPS), base, float)
    for a, b, v in segs:
        x[int(a * FPS):int(b * FPS)] = v
    return x


def test_extension_spans_onset_peak_end():
    eye = 50.0
    d = _sig(40, (10, 11, 60.0), (11, 12, 100.0), (12, 13, 60.0), base=50.0)  # rest 50 px
    sp = extension_spans(d, FPS, 50.0, eye)
    assert len(sp) == 1
    r = sp.iloc[0]
    assert 9.8 <= r.onset_s <= 10.3 and 11.0 <= r.peak_s <= 12.0 and 12.8 <= r.end_s <= 13.3
    assert abs(r.peak_eu - 1.0) < 0.05


def _bend(*segs):
    parts = [np.linspace(a, b, int(round(s * FPS)), endpoint=False) for s, a, b in segs]
    x = np.concatenate(parts)
    return np.arange(len(x)) / FPS, x


def test_movement_table_direction_is_first_big_deviation():
    t, b = _bend((10, 0, 0), (0.5, 0, -20), (0.5, -20, -20), (0.5, -20, 40), (2, 40, 40), (0.5, 40, 0), (10, 0, 0))
    mv, rest, speed = movement_table(t, b)
    assert len(mv) == 1 and mv.iloc[0].direction == "down"
    assert mv.iloc[0].max_up > 30 and mv.iloc[0].max_down < -15
    # held phase = the 40-deg plateau; return starts after the last near-peak sample
    assert 13.4 <= mv.iloc[0].return_start_s <= 14.1


def _mv(start, end, ret, direction="up"):
    return pd.DataFrame([dict(start_s=start, end_s=end, return_start_s=ret, direction=direction,
                              max_up=30.0, max_down=-5.0)])


def test_classify_starts_together():
    assert classify_event(10.3, 11.0, _mv(10.0, 15.0, 13.0), still=lambda s: False) == "starts together"


def test_classify_abdomen_starts_at_per_end():
    # PER 10-13 s; abdomen leaves rest at 12.8 s (as the PER comes down)
    assert classify_event(10.0, 13.0, _mv(12.8, 18.0, 16.0), still=lambda s: False) == "abdomen starts at PER end"


def test_classify_inside_held_curl_and_moving():
    mv = _mv(5.0, 20.0, 17.0)
    assert classify_event(10.0, 11.0, mv, still=lambda s: True) == "inside: abdomen held"
    assert classify_event(10.0, 11.0, mv, still=lambda s: False) == "inside: abdomen moving"


def test_classify_returning_to_rest():
    mv = _mv(5.0, 20.0, 17.0)
    assert classify_event(18.0, 19.0, mv, still=lambda s: False) == "abdomen returning to rest"
    assert classify_event(20.5, 21.0, mv, still=lambda s: False) == "abdomen returning to rest"  # just after end


def test_classify_none():
    assert classify_event(30.0, 31.0, _mv(5.0, 20.0, 17.0), still=lambda s: False) == "no abdomen movement"
    assert classify_event(30.0, 31.0, _mv(5.0, 20.0, 17.0).iloc[:0], still=lambda s: False) == "no abdomen movement"


def test_shift_moves_wraps_and_splits():
    mv = _mv(50.0, 58.0, 56.0)
    s = shift_moves(mv, 5.0, 60.0)
    assert len(s) == 2
    assert np.isclose(s["start_s"].min(), 0.0) and np.isclose(s["start_s"].max(), 55.0)


def test_lagged_corr_finds_the_lag():
    rng = np.random.default_rng(1)
    a = rng.normal(size=4000)
    b = np.roll(a, 20)                       # b lags a by 20 samples
    lags, r = lagged_corr(a, b, 40)
    assert lags[np.argmax(r)] == 20 and r.max() > 0.95
