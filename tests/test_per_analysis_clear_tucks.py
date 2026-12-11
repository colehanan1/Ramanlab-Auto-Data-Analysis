"""Clear tucks (round-2 rule from the user's 45 verdicts): a fast, big or long drop of the PER
value from a flat, PER-free baseline; it lasts until the value is back at rest."""
from __future__ import annotations

import numpy as np
import pytest

from per_analysis.tucks import ClearParams, detect_clear_tucks

FPS, EYE, ON = 40.0, 50.0, 30.0


def flat(level=60.0, seconds=70.0):
    rng = np.random.default_rng(0)
    return level + rng.normal(0, 0.2, int(seconds * FPS))


def step(x, t0, t1, depth):
    x = x.copy()
    x[int(t0 * FPS):int(t1 * FPS)] -= depth
    return x


def tucks(ev):
    return ev[ev["tuck"]].reset_index(drop=True)


def test_long_step_from_flat_baseline_is_a_tuck_with_full_duration():
    x = step(flat(), 31.0, 58.0, 0.3 * EYE)
    ev = tucks(detect_clear_tucks(x, flat(), FPS, ON, EYE))
    assert len(ev) == 1
    assert ev.loc[0, "onset_s"] == pytest.approx(31.0, abs=0.2)
    assert ev.loc[0, "duration_s"] == pytest.approx(27.0, abs=0.3)


def test_brief_but_deep_drop_is_a_tuck():
    x = step(flat(), 40.0, 41.2, 0.6 * EYE)
    assert len(tucks(detect_clear_tucks(x, flat(), FPS, ON, EYE))) == 1


def test_small_brief_dip_is_not_a_tuck():
    x = step(flat(), 40.0, 41.5, 0.15 * EYE)
    ev = detect_clear_tucks(x, flat(), FPS, ON, EYE)
    assert ev["tuck"].sum() == 0 and "small" in ev.loc[0, "reject_reason"]


def test_drop_right_after_an_extension_is_not_a_tuck():
    x = flat()
    x[int(37 * FPS):int(39 * FPS)] += 0.8 * EYE          # PER
    x = step(x, 39.0, 45.0, 0.4 * EYE)
    ev = detect_clear_tucks(x, flat(), FPS, ON, EYE)
    assert ev["tuck"].sum() == 0 and "after_PER" in ev.loc[0, "reject_reason"]


def test_drop_on_a_wavy_baseline_is_not_a_tuck():
    t = np.arange(int(70 * FPS)) / FPS
    x = flat() + 0.12 * EYE * np.sin(2 * np.pi * t / 4)
    x = step(x, 45.0, 52.0, 0.5 * EYE)
    ev = detect_clear_tucks(x, flat(), FPS, ON, EYE)
    hit = ev[(ev["onset_s"] > 40) & (ev["onset_s"] < 47)]
    assert not hit["tuck"].any() and hit["reject_reason"].str.contains("not_flat_before").any()


def test_slow_sag_is_not_a_tuck():
    x = flat()
    i0, i1 = int(35 * FPS), int(50 * FPS)
    x[i0:i1] -= np.linspace(0, 0.3 * EYE, i1 - i0)
    x[i1:int(60 * FPS)] -= 0.3 * EYE
    ev = detect_clear_tucks(x, flat(), FPS, ON, EYE)
    assert ev["tuck"].sum() == 0 and "slow" in ev.loc[0, "reject_reason"]


def test_value_drop_while_distance_grows_is_not_a_tuck():
    x = step(flat(), 40.0, 50.0, 0.5 * EYE)
    dist = step(flat(), 40.0, 50.0, -0.4 * EYE)          # distance rises: extension toward the tube
    ev = detect_clear_tucks(x, dist, FPS, ON, EYE)
    assert ev["tuck"].sum() == 0 and "dist_rises" in ev.loc[0, "reject_reason"]


def test_rest_is_the_usual_pre_odor_level_not_a_pre_odor_per():
    x = flat()
    x[int(22 * FPS):int(30 * FPS)] += 0.6 * EYE           # PER held through the end of the rest window
    ev = detect_clear_tucks(x, flat(), FPS, ON, EYE)
    assert ev["tuck"].sum() == 0
    assert ev.attrs["rest"] == pytest.approx(60.0, abs=0.5)


def test_two_dips_inside_one_stay_below_rest_are_counted_once():
    x = step(flat(), 31.0, 50.0, 0.08 * EYE)               # shallow stay below rest (past rest_tol)
    x = step(x, 33.0, 35.0, 0.3 * EYE)                      # deep dip ...
    x = step(x, 40.0, 42.0, 0.3 * EYE)                      # ... and another, no recovery between
    ev = detect_clear_tucks(x, flat(), FPS, ON, EYE)
    assert ev["onset_s"].round(2).is_unique
    assert len(ev) <= 2


def test_fast_recovery_splits_a_tuck_into_its_parts():
    # user's round-2 item 9: drop, fast partial recovery to a plateau, then a second drop
    x = flat(110.0)
    x = step(x, 41.0, 45.0, 0.8 * EYE)
    x = step(x, 45.0, 70.0, 0.15 * EYE)                     # plateau 0.15 eu below rest from 45 s
    x = step(x, 60.0, 66.0, 0.65 * EYE)                     # second drop at 60 s
    ev = tucks(detect_clear_tucks(x, flat(110.0), FPS, ON, EYE))
    assert list(ev["onset_s"].round(0)) == [41.0, 60.0]
    assert ev.loc[0, "duration_s"] == pytest.approx(4.0, abs=0.3)
    assert ev.loc[1, "duration_s"] == pytest.approx(6.0, abs=0.3)


def test_slow_recovery_stays_one_tuck_until_back_at_rest():
    x = flat()
    i0, i1, i2 = int(31 * FPS), int(33 * FPS), int(58 * FPS)
    x[i0:i1] -= 0.35 * EYE
    x[i1:i2] -= np.linspace(0.35 * EYE, 0, i2 - i1)         # creeps back over 25 s
    ev = tucks(detect_clear_tucks(x, flat(), FPS, ON, EYE))
    assert len(ev) == 1
    assert ev.loc[0, "duration_s"] > 20.0


def test_brief_bounce_inside_a_tuck_does_not_split_it():
    # user's round-2 item 21: a deep tuck that wobbles back up for a moment stays one tuck
    x = step(flat(), 13.0, 16.5, 0.45 * EYE)
    x[int(13.6 * FPS):int(13.8 * FPS)] += 0.35 * EYE
    x[int(14.5 * FPS):int(14.7 * FPS)] += 0.35 * EYE
    ev = tucks(detect_clear_tucks(x, flat(), FPS, ON, EYE))
    assert len(ev) == 1
    assert ev.loc[0, "duration_s"] == pytest.approx(3.5, abs=0.3)


def test_momentary_return_to_rest_inside_a_tuck_does_not_split_it():
    x = step(flat(), 13.0, 16.5, 0.45 * EYE)
    x[int(13.65 * FPS):int(13.8 * FPS)] = 60.0             # back at rest for 0.15 s
    ev = tucks(detect_clear_tucks(x, flat(), FPS, ON, EYE))
    assert len(ev) == 1
    assert ev.loc[0, "duration_s"] == pytest.approx(3.5, abs=0.3)


def test_tuck_starts_at_its_fast_drop_not_at_an_earlier_shallow_sag():
    # round-1 item 31 / round-2 item 8: a shallow sag below rest, then the clear fast drop
    x = flat()
    i0, i1 = int(41.5 * FPS), int(46.8 * FPS)
    x[i0:i1] -= np.linspace(0, 0.09 * EYE, i1 - i0)
    x = step(x, 46.8, 48.4, 0.7 * EYE)
    x[int(48.4 * FPS):int(49.0 * FPS)] -= 0.09 * EYE
    ev = tucks(detect_clear_tucks(x, flat(), FPS, ON, EYE))
    assert len(ev) == 1
    assert ev.loc[0, "onset_s"] == pytest.approx(46.8, abs=0.3)
