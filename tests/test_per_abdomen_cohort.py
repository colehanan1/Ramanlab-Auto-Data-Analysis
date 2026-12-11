"""Cohort branching in the abdomen-phase (G), abdomen-during-odor (J) and PER-size (K) scripts:
odor-name aliasing, model-score fallback, group labels, odor-window coverage and the K event sets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from per_analysis import cohort as co  # noqa: E402

pab = pytest.importorskip("per_abdomen_phase")
pao = pytest.importorskip("per_abdomen_odor")

OCT = co.get_cohort("3oct-july")
O10 = co.get_cohort("odor10sp")


# ------------------------------------------------------------------ odor names ----
def test_3oct_odor_alias_maps_bare_labels_to_the_sensitivity_panel_keys():
    assert OCT.canon_odor("acv") == "isoamylacetate-1"           # config_new odor_remap: ACV -> IAA (1%)
    assert OCT.canon_odor("3-octonol") == "3-octonol-0.1"
    assert {OCT.canon_odor(o) for o in ("benzaldehyde", "citral", "ethylbutyrate", "hexanol", "linalool")} == {
        "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1", "hexanol-0.1", "linalool-1"}
    # every alias target is an odor the J tables know
    assert {t for _, t in OCT.odor_alias} <= {o for o, _ in pao.ODORS}


def test_odor_alias_leaves_unknown_and_default_cohort_labels_alone():
    assert OCT.canon_odor("isoamylacetate-1") == "isoamylacetate-1"
    assert O10.canon_odor("acv") == "acv" and O10.odor_alias == () and O10.model_scores_csv is None


# --------------------------------------------------------------- model scores ----
def _scores(rows):
    return pd.DataFrame(rows, columns=["dataset", "fly", "fly_number", "trial_label", "score"])


def test_cohort_score_file_wins_for_its_datasets_and_production_fills_the_rest():
    prod = _scores([("3Oct-Training-24-0.1", "july_20_batch_1", "1", "testing_1_3-octonol", 0),   # stale
                    ("3Oct-Training-24-0.1", "july_20_batch_1", "1", "testing_2_acv", 2),         # not in extra
                    ("Hex-Sensitivity-1-0.1", "nov_01_batch_1", "1", "pretest_1_hexanol-0.1", 3)])
    extra = _scores([("3Oct-Training-24-0.1", "july_20_batch_1", "1", "testing_1_3-octonol", 4),
                     ("Hex-Sensitivity-1-0.1", "nov_01_batch_1", "1", "pretest_1_hexanol-0.1", -1)])  # other ds
    got = pab.merge_model_scores(prod, extra, OCT.datasets).set_index("trial_label")["score"]
    assert len(got) == 3
    assert got["testing_1_3-octonol"] == 4          # cohort file wins
    assert got["testing_2_acv"] == 2                # production fallback for a trial the cohort file lacks
    assert got["pretest_1_hexanol-0.1"] == 3        # other datasets: production only, never the cohort file


def test_no_cohort_score_file_returns_production_unchanged():
    prod = _scores([("A", "b", "1", "testing_1_x", 1)])
    assert pab.merge_model_scores(prod, None, OCT.datasets).equals(prod)


# ---------------------------------------------------------------- group labels ----
def test_group_labels_follow_the_cohort():
    assert pab.group_of("3Oct-Training-24-0.1", OCT) == "3Oct July Trained"
    assert pab.group_of("3Oct-Control-24-0.1", OCT) == "3Oct July Control"
    assert pab.group_of("IAA-Odor10sP-Training-24-1", O10) == "Odor10sP Trained"
    assert pab.group_of("Hex-Sensitivity-1-0.1", OCT) == "Sensitivity"
    assert pab.group_of("IAA-PairFirst-Control-1-1", OCT) == "Pair"


# ---------------------------------------------------------------- odor windows ----
def test_starved_window_coverage_depends_on_the_cohort_odor_length():
    assert pao.starved_covers(10.0, odor_s=10.0)          # first 10 s of a 10 s puff
    assert not pao.starved_covers(30.0, odor_s=10.0)      # Odor10sP: no whole-30 s / 10-30 s window
    assert pao.starved_covers(30.0, odor_s=30.0)          # 3Oct July: 30 s odor, same as Sensitivity
    assert "30 s for every group" in pao.odor_len_note(30.0)
    assert pao.odor_len_note(10.0).startswith("10 s for starved")


def test_pooled_table_without_starved_paraffin_skips_only_that_test():
    """3Oct July has no paraffin trials: the starved odor-vs-paraffin test is NaN, the unstarved one runs."""
    rng = np.random.default_rng(0)
    rows, speed = [], {}
    for g, starved, odors in (("s", True, ["citral-1", "hexanol-0.1"]),
                              ("u", False, ["citral-1", "paraffinoil-100"])):
        for f in range(8):
            for o in odors:
                k = f"{g}{f}/{o}"
                speed[k] = rng.gamma(2.0, 8.0, 900)           # 90 s at 10 Hz
                rows.append(dict(trial_key=k, starved=starved, odor=o, odor_on_s=30.0, fly_id=f"{g}{f}"))
    _, t, st = pao.j_pooled_table(pd.DataFrame(rows), speed)
    s = t[t["group"].eq("starved")]
    u = t[t["group"].eq("unstarved") & t["window"].ne("10 s before")]
    assert s["omp_p"].isna().all() and s["paraffin_trials"].eq(0).all()
    assert u["omp_p"].notna().all()
    assert np.isfinite(st["before_p"])


# --------------------------------------------------------------------- K sets ----
def _ev():
    return pd.DataFrame(dict(dataset=["3Oct-Training-24-0.1", "3Oct-Control-24-0.1", "Hex-Sensitivity-1-0.1",
                                      "IAA-Odor10sP-Training-24-1"]))


def test_k_sets_default_cohort_keeps_two_sets():
    names = [n for n, _ in pao.k_sets(O10)]
    assert names == ["Sensitivity (4 cohorts)", "Odor10sP (trained + control)"]


def test_k_sets_other_cohort_adds_trained_and_control_rows():
    sets = dict(pao.k_sets(OCT))
    assert list(sets) == ["Sensitivity (4 cohorts)", "3Oct July (trained + control)", "3Oct July trained",
                          "3Oct July control"]
    e = _ev()
    assert sets["3Oct July (trained + control)"](e).tolist() == [True, True, False, False]
    assert sets["3Oct July trained"](e).tolist() == [True, False, False, False]
    assert sets["3Oct July control"](e).tolist() == [False, True, False, False]
    assert sets["Sensitivity (4 cohorts)"](e).tolist() == [False, False, True, False]


# ------------------------------------------- J11/J12 simple figures (odor split) ----
pos_ = pytest.importorskip("per_abdomen_odor_split")


def test_dual_trials_takes_the_cohorts_starved_pair_not_a_hardcoded_odor10sp_prefix(tmp_path, monkeypatch):
    pd.DataFrame(dict(
        trial_key=["a", "b", "c", "d"],
        dataset=[OCT.training, O10.training, "IAA-Sensitivity-1-1", OCT.control],
        phase=["testing", "testing", "pretest", "testing"], odor=["citral-1"] * 4, fly_id=list("wxyz"),
        odor_on_s=[30.0, 10.0, 30.0, 30.0], odor_off_s=[60.0, 20.0, 60.0, 60.0],
    )).to_csv(tmp_path / "abdomen_phase_trials.csv", index=False)
    monkeypatch.setattr(pos_, "DATA", tmp_path)
    monkeypatch.setattr(pos_, "STARVED", (OCT.training, OCT.control))
    t = pos_._dual_trials("pretest")
    assert set(t["trial_key"]) == {"a", "c", "d"}                 # 3Oct pair + Sensitivity, not Odor10sP
    assert t.set_index("trial_key")["odor_dur_s"].to_dict() == {"a": 30.0, "c": 30.0, "d": 30.0}


def test_split_starved_pair_defaults_to_the_active_cohort():
    assert tuple(pos_.STARVED) == tuple(pao.ODOR10SP)
