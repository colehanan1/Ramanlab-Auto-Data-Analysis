"""Part A: tucks per trial window (windows follow each trial's own odor timing); pooled rates."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from per_analysis.tuck_metrics import WINDOW_ORDER, rates, window_table


def idx(**kw):
    row = dict(trial_key="f1/testing_1", fly_id="f1", odor_on_s=30.1, odor_off_s=40.1, light_on_s=np.nan,
               trial_end_s=70.0, odor="citral-1")
    row.update(kw)
    return pd.DataFrame([row])


def ev(onset, end, key="f1/testing_1"):
    return pd.DataFrame([dict(trial_key=key, onset_s=onset, end_s=end, tuck=True)])


def cell(t, w):
    return t[t["window"] == w].iloc[0]


def test_event_at_30_6_in_onset_0_1():
    t = window_table(ev(30.6, 33.0), idx())
    assert cell(t, "onset_0_1")["tucked"]
    assert t["tucked"].sum() == 1
    assert list(t["window"]) == WINDOW_ORDER


def test_window_follows_trial_timing():
    t = window_table(ev(28.4, 30.0), idx(odor_on_s=28.0, odor_off_s=38.0))
    assert cell(t, "onset_0_1")["tucked"]
    assert not cell(t, "base_B")["tucked"]


def test_tuck_in_the_odor_body_and_after_odor():
    t = window_table(pd.concat([ev(35.0, 37.0), ev(45.0, 47.0), ev(62.0, 64.0)]), idx())
    assert cell(t, "odor_3_end")["tucked"]
    assert cell(t, "after_1_10")["tucked"]
    assert cell(t, "after_late")["tucked"]
    assert cell(t, "after_late")["window_len_s"] == pytest.approx(70.0 - 50.1)


def test_already_tucked_not_at_risk():
    t = window_table(ev(25.0, 36.0), idx())
    c = cell(t, "onset_0_1")
    assert not c["at_risk"] and not c["tucked"]
    assert cell(t, "base_B")["tucked"]


def test_insufficient_window_excluded():
    nan = np.zeros(int(70 * 40), bool)
    nan[int(30.1 * 40):int(31.1 * 40)] = True                 # onset_0_1 fully missing
    t = window_table(ev(50.0, 52.0), idx(), nan_masks={"f1/testing_1": (nan, 40.0)})
    assert cell(t, "onset_0_1")["insufficient"]
    assert not cell(t, "base_B")["insufficient"]
    r = rates(t, ["window"])
    assert r.set_index("window").loc["onset_0_1", "n_trials"] == 0


def test_rate_is_pooled_not_mean_of_flies():
    rows = [dict(fly_id="A", window="w", tucked=True, at_risk=True, insufficient=False)]
    rows += [dict(fly_id="B", window="w", tucked=False, at_risk=True, insufficient=False)] * 9
    r = rates(pd.DataFrame(rows), ["window"])
    assert r.iloc[0]["rate"] == pytest.approx(10.0)            # percent: 1 of 10 trials, not (100 + 0) / 2
    assert r.iloc[0]["n_trials"] == 10 and r.iloc[0]["n_flies"] == 2


def test_at_risk_rate_drops_already_tucked_trials():
    rows = [dict(fly_id="A", window="w", tucked=True, at_risk=True, insufficient=False),
            dict(fly_id="B", window="w", tucked=False, at_risk=False, insufficient=False)]
    r = rates(pd.DataFrame(rows), ["window"], at_risk=True)
    assert r.iloc[0]["rate"] == pytest.approx(100.0) and r.iloc[0]["n_trials"] == 1
