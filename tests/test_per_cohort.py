"""The PER_COHORT switch: default stays Odor10sP; a roster cohort keeps exactly its roster flies
(frozen or not) and leaves every other dataset on the normal unfrozen + unflagged rules."""
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from per_analysis import cohort as co  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402


def test_default_cohort_is_odor10sp(monkeypatch):
    monkeypatch.delenv("PER_COHORT", raising=False)
    c = co.get_cohort()
    assert c.datasets == ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"]
    assert c.results_root == co.PER_RETRACTIONS and c.roster_csv is None
    assert c.repeat_trials == (1, 9) and c.odor_s == 10.0


def test_3oct_july_profile():
    c = co.get_cohort("3oct-july")
    assert c.datasets == ["3Oct-Training-24-0.1", "3Oct-Control-24-0.1"]
    assert c.results_root == co.PER_RETRACTIONS / "3Oct-July"
    assert c.repeat_trials == (1, 8) and c.odor_s == 30.0 and c.reference_odor is None


def _wide():
    rows = [  # dataset, fly, fly_number, frozen
        ("3Oct-Training-24-0.1", "july_20_batch_2", "1", True),     # roster, frozen -> kept
        ("3Oct-Training-24-0.1", "july_20_batch_2", "2", False),    # not in roster -> dropped
        ("3Oct-Control-24-0.1", "july_21_batch_1", "1", False),     # not in roster -> dropped
        ("Hex-Sensitivity-1-0.1", "nov_01_batch_1", "1", False),    # other dataset, unfrozen -> kept
        ("Hex-Sensitivity-1-0.1", "nov_01_batch_1", "2", True),     # other dataset, frozen -> dropped
    ]
    df = pd.DataFrame(rows, columns=["dataset", "fly", "fly_number", "frozen"])
    return df.assign(trial_label="testing_1_hexanol", trace_len=100)


def test_roster_cohort_filters_only_its_datasets(tmp_path, monkeypatch):
    roster = tmp_path / "roster.csv"
    pd.DataFrame([("3Oct-Training-24-0.1", "july_20_batch_2", "1")],
                 columns=["dataset", "batch", "fly_number"]).to_csv(roster, index=False)
    c = replace(co.get_cohort("3oct-july"), roster_csv=roster)
    monkeypatch.setattr(td, "load_flagged_fly_exclusions", lambda _p: set())
    got = td.index_from_wide(_wide(), cohort=c)
    assert sorted(got["fly_id"]) == ["3Oct-Training-24-0.1/july_20_batch_2/fly1",
                                     "Hex-Sensitivity-1-0.1/nov_01_batch_1/fly1"]


def test_no_roster_keeps_old_rules(monkeypatch):
    monkeypatch.setattr(td, "load_flagged_fly_exclusions", lambda _p: set())
    got = td.index_from_wide(_wide(), cohort=co.get_cohort("odor10sp"))
    assert len(got) == 3   # the three unfrozen rows


def test_3oct_odor30s10sp_profile():
    c = co.get_cohort("3oct-odor30s10sp")
    assert c.datasets == ["3Oct-Odor30s10sP-Training-24-0.1", "3Oct-Odor30s10sP-Control-24-0.1"]
    assert c.results_root == co.PER_RETRACTIONS / "3Oct-Odor30s10sP"
    # 3-Octanol: one test shuffled into slots 1-8 (0 = not fixed), the other always trial 9
    assert c.repeat_trials == (0, 9) and c.odor_s == 10.0 and c.reference_odor == "paraffinoil-100"
    assert c.roster_csv is None and c.odor_alias == () and c.model_scores_csv is None
    assert c.trained_odor == "3-oct"


# ------------------------------------------------------------------ pooled starved ----
def test_pooled_cohort_holds_the_three_pairs():
    c = co.get_cohort("starved-pooled")
    assert c.results_root == co.PER_RETRACTIONS / "Starved-Pooled"
    assert [p.key for p in c.pairs] == ["odor10sp", "3oct-odor30s10sp", "3oct-july"]
    assert set(c.trainings) == {"IAA-Odor10sP-Training-24-1", "3Oct-Odor30s10sP-Training-24-0.1",
                                "3Oct-Training-24-0.1"}
    assert set(c.controls) == {"IAA-Odor10sP-Control-24-1", "3Oct-Odor30s10sP-Control-24-0.1",
                               "3Oct-Control-24-0.1"}
    assert sorted(c.datasets) == sorted(c.trainings + c.controls)
    assert c.pair_of("3Oct-Control-24-0.1") == "3Oct July" and c.pair_of("IAA-Odor10sP-Training-24-1") == "Odor10sP"
    assert c.member_of("3Oct-Training-24-0.1").trained_odor == "3-oct"
    assert c.member_of("IAA-Odor10sP-Control-24-1").trained_odor == "isoamyl"
    assert c.canon_odor("acv") == "isoamylacetate-1" and c.canon_odor("hexanol-0.1") == "hexanol-0.1"
    assert c.odor_s == 10.0                     # the odor time all three pairs share
    assert c.is_pooled and not co.get_cohort("odor10sp").is_pooled


def test_single_cohorts_are_their_own_only_pair():
    c = co.get_cohort("odor10sp")
    assert c.pairs == (c,) and c.trainings == (c.training,) and c.controls == (c.control,)
    assert c.datasets == [c.training, c.control]


def test_pooled_roster_applies_only_to_the_july_datasets(tmp_path, monkeypatch):
    roster = tmp_path / "roster.csv"
    pd.DataFrame([("3Oct-Training-24-0.1", "july_20_batch_2", "1")],
                 columns=["dataset", "batch", "fly_number"]).to_csv(roster, index=False)
    p = co.get_cohort("starved-pooled")
    july = replace(p.member_of("3Oct-Training-24-0.1"), roster_csv=roster)
    c = replace(p, members=tuple(july if m.key == "3oct-july" else m for m in p.members))
    monkeypatch.setattr(td, "load_flagged_fly_exclusions", lambda _p: set())
    w = pd.DataFrame([("3Oct-Training-24-0.1", "july_20_batch_2", "1", True),
                      ("3Oct-Training-24-0.1", "july_20_batch_2", "2", False),
                      ("IAA-Odor10sP-Training-24-1", "december_01_batch_1", "1", False),
                      ("IAA-Odor10sP-Training-24-1", "december_01_batch_1", "2", True)],
                     columns=["dataset", "fly", "fly_number", "frozen"]).assign(
        trial_label="testing_1_hexanol", trace_len=100)
    got = td.index_from_wide(w, cohort=c)
    assert sorted(got["fly_id"]) == ["3Oct-Training-24-0.1/july_20_batch_2/fly1",
                                     "IAA-Odor10sP-Training-24-1/december_01_batch_1/fly1"]
