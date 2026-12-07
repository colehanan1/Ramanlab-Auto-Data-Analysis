"""dataset_mean_comparisons drew every pair's odor window at the pipeline-wide
30-60 s (2026-11-30). The 10 s IAA protocol presents odor at ~30-40 s, so its
figures shaded 20 s of air as odor. The window now comes from the pair's own
trials whenever they disagree with the passed one by more than a second; the
30 s cohorts keep the exact passed values, so their figures do not move.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.analysis.dataset_mean_traces_tvc import resolve_odor_window  # noqa: E402


def _rows(dataset, on, off, labels=("testing_1_iaa", "testing_2_citral")):
    return pd.DataFrame({
        "dataset": dataset, "trial_label": list(labels),
        "trial_odor_on_s": on, "trial_odor_off_s": off,
    })


def test_10s_protocol_gets_its_recorded_window():
    df = pd.concat([_rows("T", 29.98, 40.03), _rows("C", 29.9, 39.9)])
    assert resolve_odor_window(df, ["T", "C"], 30.0, 60.0) == (29.9, 40.0)


def test_30s_cohort_keeps_the_passed_values_exactly():
    df = pd.concat([_rows("T", 30.04, 60.1), _rows("C", 29.95, 59.97)])
    assert resolve_odor_window(df, ["T", "C"], 30.0, 60.0) == (30.0, 60.0)


def test_light_only_trials_do_not_move_the_window():
    df = pd.concat([
        _rows("T", 30.0, 40.0),
        _rows("T", 10.0, 35.0, labels=("testing_10_lightonly", "testing_10_LightOnly")),
        _rows("T", 30.0, 40.0, labels=("testing_3_hex", "testing_4_lin")),
    ])
    assert resolve_odor_window(df, ["T"], 30.0, 60.0) == (30.0, 40.0)


def test_other_datasets_are_ignored():
    df = pd.concat([_rows("T", 30.0, 60.0), _rows("X", 15.0, 25.0)])
    assert resolve_odor_window(df, ["T", None], 30.0, 60.0) == (30.0, 60.0)


@pytest.mark.parametrize("df", [
    pd.DataFrame({"dataset": ["T"], "trial_label": ["testing_1"]}),       # no timing columns
    _rows("Z", 30.0, 40.0),                                               # no rows for the pair
])
def test_falls_back_to_the_passed_window(df):
    assert resolve_odor_window(df, ["T"], 30.0, 60.0) == (30.0, 60.0)
