"""Part A / Part C cohort branching (per_analysis.tuck_timing): the repeated-odor trial pick, the
reference-odor skip, the odor-length histogram span, group naming, and the per-odor group test.
The Odor10sP case is pinned against the published A7 / A9 CSVs when they are on disk."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from per_analysis import cohort as co  # noqa: E402
from per_analysis import tuck_timing as tt  # noqa: E402

ODOR10SP = co.get_cohort("odor10sp")
OCT = co.get_cohort("3oct-july")
PUBLISHED = co.PER_RETRACTIONS


def _pt(rows):
    df = pd.DataFrame(rows, columns=["fly_id", "group", "odor", "trial_pos", "tucked_odor"])
    return df.assign(tucked_onset=df["tucked_odor"], insufficient=False)


def test_hist_bins_follow_odor_length():
    b10 = tt.onset_hist_bins(ODOR10SP.odor_s)
    assert np.array_equal(b10, np.arange(-30, 40.5, 1.0))          # the original Odor10sP figure
    b30 = tt.onset_hist_bins(OCT.odor_s)
    assert b30[0] == -30 and b30[-1] == 60 and np.allclose(np.diff(b30), 1.0)


def test_repeat_file_stem():
    assert tt.repeat_file_stem(ODOR10SP) == "A9_iaa_trial1_vs_trial9"
    assert tt.repeat_file_stem(OCT) == "A9_3oct_trial1_vs_trial8"


def test_repeat_mcnemar_picks_cohort_trials_and_odor():
    rows = [
        # fly A: tucked at 1, not at 8 -> only_trial1
        ("A", "Training", "3-octonol", 1, True), ("A", "Training", "3-octonol", 8, False),
        ("A", "Training", "hexanol", 9, True),                     # trial 9 is ignored for 3oct
        # fly B: not at 1, tucked at 8 -> only_trial8
        ("B", "Control", "3-octonol", 1, False), ("B", "Control", "3-octonol", 8, True),
        # fly C: both tucked
        ("C", "Control", "3-octonol", 1, True), ("C", "Control", "3-octonol", 8, True),
        # fly D: trial 8 is another odor -> dropped (needs both trials of the repeated odor)
        ("D", "Training", "3-octonol", 1, True), ("D", "Training", "acv", 8, False),
    ]
    got = tt.repeat_odor_mcnemar(_pt(rows), OCT.trained_odor, OCT.repeat_trials).set_index("group")
    assert list(got.columns) == ["n_flies", "tucked_trial1", "tucked_trial8", "only_trial1", "only_trial8",
                                 "mcnemar_exact_p"]
    assert got.loc["all", "n_flies"] == 3
    assert (got.loc["all", "only_trial1"], got.loc["all", "only_trial8"]) == (1, 1)
    assert got.loc["all", "mcnemar_exact_p"] == pytest.approx(1.0)
    assert got.loc["Training", "n_flies"] == 1 and got.loc["Control", "n_flies"] == 2


def test_repeat_mcnemar_shuffled_first_slot_uses_each_flys_earlier_presentation():
    rows = [  # first 3-Oct test shuffled into slots 1-8 (a = 0), second always at 9
        ("A", "Training", "3-octonol-0.1", 3, True), ("A", "Training", "3-octonol-0.1", 9, False),
        ("B", "Control", "3-octonol-0.1", 6, False), ("B", "Control", "3-octonol-0.1", 9, True),
        ("C", "Control", "3-octonol-0.1", 1, True), ("C", "Control", "3-octonol-0.1", 9, True),
        ("D", "Training", "3-octonol-0.1", 9, True),                       # no first test -> dropped
    ]
    got = tt.repeat_odor_mcnemar(_pt(rows), "3-oct", (0, 9)).set_index("group")
    assert list(got.columns) == ["n_flies", "tucked_trial0", "tucked_trial9", "only_trial0", "only_trial9",
                                 "mcnemar_exact_p"]
    assert got.loc["all", "n_flies"] == 3
    assert (got.loc["all", "only_trial0"], got.loc["all", "only_trial9"]) == (1, 1)
    assert tt.repeat_file_stem(__import__("per_analysis.cohort", fromlist=["x"]).get_cohort("3oct-odor30s10sp")) \
        == "A9_3oct_first_vs_trial9"


def test_insufficient_trials_leave_the_pair():
    pt = _pt([("A", "Training", "3-octonol", 1, True), ("A", "Training", "3-octonol", 8, False)])
    pt.loc[1, "insufficient"] = True
    got = tt.repeat_odor_mcnemar(pt, "3-oct", (1, 8))
    assert got.loc[got["group"] == "all", "n_flies"].item() == 0


def test_no_reference_odor_skips_a7():
    pt = _pt([("A", "Training", "3-octonol", 1, True), ("B", "Control", "acv", 2, False)])
    assert tt.onset_vs_reference(pt, OCT.reference_odor) is None


def test_reference_odor_table():
    pt = _pt([("A", "Training", "citral-1", 2, True), ("A", "Training", "paraffinoil-100", 3, False),
              ("B", "Control", "citral-1", 2, True), ("B", "Control", "paraffinoil-100", 3, False)])
    got = tt.onset_vs_reference(pt, "paraffinoil-100")
    assert list(got["odor"]) == ["citral-1"] and got["onset_tucks"].item() == "2/2"
    assert "p_holm" in got


def test_coupling_group_names():
    assert list(tt.coupling_groups(ODOR10SP)) == ["Odor10sP Trained", "Odor10sP Control", "Unstarved"]
    ds = pd.Series(["3Oct-Training-24-0.1", "3Oct-Control-24-0.1", "Hex-Sensitivity-1-0.1"])
    assert list(tt.coupling_group_of(ds, OCT)) == ["3Oct July Trained", "3Oct July Control", "Unstarved"]


def test_group_perm_pools_trials_not_fly_means():
    # Training: fly a 1/1, fly b 0/3 -> pooled 25 %; mean of fly means would be 50 %
    d = pd.DataFrame(dict(fly_id=["a", "b", "b", "b", "c", "d"], group=["Training"] * 4 + ["Control"] * 2,
                          v=[1, 0, 0, 0, 0, 0]))
    r = tt.group_diff_perm(d, "v", n_perm=200)
    assert r["diff_pp"] == pytest.approx(25.0)
    assert 0 < r["p"] <= 1


def test_odor_group_tests_give_every_odor_a_p():
    rng = np.random.default_rng(0)
    rows = [(f"f{i}", "Training" if i < 6 else "Control", od, k, bool(rng.random() < 0.3))
            for i in range(12) for k, od in enumerate(["acv", "citral", "3-octonol"], 1)]
    got = tt.odor_group_tests(_pt(rows), n_perm=200)
    assert sorted(got["odor"]) == ["3-octonol", "acv", "citral"]
    assert got["p_perm"].notna().all() and got["p_holm"].notna().all()
    assert (got["p_holm"] >= got["p_perm"] - 1e-12).all()


@pytest.mark.skipif(not (PUBLISHED / "_data" / "trial_tuck_summary.csv").exists(), reason="results not on disk")
def test_odor10sp_a7_a9_reproduce_published():
    pt = pd.read_csv(PUBLISHED / "_data" / "trial_tuck_summary.csv")
    a9 = tt.repeat_odor_mcnemar(pt, ODOR10SP.trained_odor, ODOR10SP.repeat_trials)
    pub9 = pd.read_csv(PUBLISHED / "A_timing" / "A9_iaa_trial1_vs_trial9.csv")
    pd.testing.assert_frame_equal(a9.reset_index(drop=True), pub9, check_dtype=False)
    a7 = tt.onset_vs_reference(pt, ODOR10SP.reference_odor)
    pub7 = pd.read_csv(PUBLISHED / "A_timing" / "A7_onset_odor_vs_paraffin.csv")
    pd.testing.assert_frame_equal(a7.reset_index(drop=True), pub7, check_dtype=False)


def test_default_cohort_still_odor10sp(monkeypatch):
    monkeypatch.delenv("PER_COHORT", raising=False)
    c = co.get_cohort()
    assert tt.repeat_file_stem(c) == "A9_iaa_trial1_vs_trial9"
    assert replace(c).reference_odor == "paraffinoil-100"


# ------------------------------------------------------------------ pooled starved ----
POOL = co.get_cohort("starved-pooled")


def test_pooled_coupling_groups_use_every_pair():
    ds = pd.Series(["3Oct-Training-24-0.1", "IAA-Odor10sP-Control-24-1", "3Oct-Odor30s10sP-Training-24-0.1",
                    "Hex-Sensitivity-1-0.1"])
    assert list(tt.coupling_group_of(ds, POOL)) == ["Starved pooled Trained", "Starved pooled Control",
                                                    "Starved pooled Trained", "Unstarved"]


def test_group_perm_within_strata_keeps_each_stratum_balanced():
    # stratum A: all Training tucks; stratum B: nothing. Permuting within strata can only move labels
    # inside A, so the observed difference is reached by every relabelling that keeps A's split.
    d = pd.DataFrame(dict(fly_id=list("abcdefgh"), group=["Training", "Training", "Control", "Control"] * 2,
                          pair=list("AAAABBBB"), v=[1, 1, 0, 0, 0, 0, 0, 0]))
    free = tt.group_diff_perm(d, "v", n_perm=500)
    within = tt.group_diff_perm(d, "v", n_perm=500, strata="pair")
    assert free["diff_pp"] == within["diff_pp"] == pytest.approx(50.0)
    assert 0 < within["p"] <= 1 and 0 < free["p"] <= 1


def test_window_table_caps_only_the_odor_window():
    from per_analysis.tuck_metrics import window_table
    idx = pd.DataFrame(dict(trial_key=["t"], odor_on_s=[30.0], odor_off_s=[60.0], trial_end_s=[90.0]))
    ev = pd.DataFrame(dict(trial_key=["t"], onset_s=[50.0], end_s=[52.0], tuck=[True]))
    full = window_table(ev, idx).set_index("window")
    cap = window_table(ev, idx, odor_cap_s=10.0).set_index("window")
    assert full.loc["odor_3_end", "tucked"] and not cap.loc["odor_3_end", "tucked"]
    assert cap.loc["odor_3_end", "win_end_s"] == 40.0
    assert cap.loc["offset", "win_start_s"] == full.loc["offset", "win_start_s"] == 59.0
