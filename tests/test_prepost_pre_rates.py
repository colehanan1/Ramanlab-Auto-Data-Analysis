"""Pre-test response rate per odor, normal vs Combined window (user 2026-12-18)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.analysis import prepost_pre_rates as ppr  # noqa: E402


def _trials(rows):
    """rows: (fly, odor, phase, presentation, responded)."""
    df = pd.DataFrame(rows, columns=["fly", "odor", "phase", "presentation", "responded"])
    df["dataset_canon"] = "D"
    df["fly_number"] = "1"
    return df


def test_by_presentation_pools_every_dataset_and_keeps_pre_1_and_2_apart():
    t = _trials([
        ("a", "A", "pre", 1, True), ("a", "A", "pre", 2, False),
        ("b", "A", "pre", 1, True), ("b", "A", "pre", 2, True),
        ("a", "B", "pre", 1, False), ("a", "B", "pre", 2, False),
        ("b", "B", "pre", 1, False), ("b", "B", "pre", 2, True),
        ("a", "A", "post", 1, True), ("b", "B", "post", 1, True),   # post ignored
    ])
    other = t.assign(dataset_canon="E")                             # a 2nd dataset, same fly names
    r = ppr.pre_by_presentation(pd.concat([t, other], ignore_index=True))
    # odor order: pooled pre % (both presentations), highest first
    assert r["odor"].drop_duplicates().tolist() == ["A", "B"]
    a1 = r[(r["odor"] == "A") & (r["presentation"] == 1)].iloc[0]
    a2 = r[(r["odor"] == "A") & (r["presentation"] == 2)].iloc[0]
    assert (a1["k"], a1["n"]) == (4, 4)     # D/a, D/b, E/a, E/b: flies stay distinct
    assert (a2["k"], a2["n"]) == (2, 4)
    assert a1["pct"] == pytest.approx(100.0) and a2["pct"] == pytest.approx(50.0)
    assert a1["n_flies"] == 4


def test_windows_are_normal_then_combined():
    assert [w.label for w in ppr.WINDOWS] == ["Normal", "Combined"]


# ── the asymmetric benz cohort (user 2026-12-21) ───────────────────────────
BENZ = "Benz-Pre1Post2Train10sP-Training-24-0.1"


def test_benz_is_one_of_the_default_cohorts():
    assert BENZ in ppr.DEFAULT_DATASETS
    assert len(ppr.DEFAULT_DATASETS) == 4


def test_benz_declares_one_pre_and_two_post_reps():
    """Under the 2+2 default complete_flies() drops all 13 of its flies."""
    assert ppr.REPS[BENZ] == (1, 2)


def test_every_other_cohort_keeps_the_symmetric_default():
    for ds in ppr.DEFAULT_DATASETS:
        if ds != BENZ:
            assert ppr.reps_for(ds) == (2, 2), ds


def test_a_one_pre_cohort_lands_in_pre_1_only():
    """Pooling benz lifts pre-1's n without touching pre-2 (user's choice)."""
    two = _trials([
        ("a", "A", "pre", 1, True), ("a", "A", "pre", 2, False),
        ("b", "A", "pre", 1, False), ("b", "A", "pre", 2, False),
    ])
    one = _trials([("c", "A", "pre", 1, True), ("d", "A", "pre", 1, True)])
    one["dataset_canon"] = BENZ
    r = ppr.pre_by_presentation(pd.concat([two, one], ignore_index=True))
    first = r[(r["odor"] == "A") & (r["presentation"] == 1)].iloc[0]
    second = r[(r["odor"] == "A") & (r["presentation"] == 2)].iloc[0]
    assert (first["k"], first["n"]) == (3, 4)   # 1 of 2 symmetric + both benz
    assert (second["k"], second["n"]) == (0, 2)  # benz contributes nothing here
    assert first["n_flies"] == 4 and second["n_flies"] == 2
