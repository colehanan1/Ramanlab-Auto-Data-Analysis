"""per_rest_activity.py (Parts D/E) under the PER_COHORT switch: the Odor10sP defaults stay as they
were; 3Oct July gets its own labels/overlay, no Nov/Dec era split, a categorical date axis for the
July-vs-November gap, and a date/glue confound note."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from per_analysis import cohort as co  # noqa: E402


@pytest.fixture(scope="module")
def pra():
    spec = importlib.util.spec_from_file_location("per_rest_activity", ROOT / "scripts/analysis/per_rest_activity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_starved_labels_follow_cohort(pra):
    o = pra.starved_short(co.get_cohort("odor10sp"))
    assert o == {"IAA-Odor10sP-Training-24-1": "Odor10sP\nTrained", "IAA-Odor10sP-Control-24-1": "Odor10sP\nControl"}
    j = pra.starved_short(co.get_cohort("3oct-july"))
    assert j == {"3Oct-Training-24-0.1": "3Oct July\nTrained", "3Oct-Control-24-0.1": "3Oct July\nControl"}


def test_overlay_and_era_split_per_cohort(pra):
    assert pra.OVERLAYS["odor10sp"].name == "abdomen_odor10sp.yaml"
    assert pra.OVERLAYS["3oct-july"].name == "abdomen_3oct_july.yaml"
    assert pra.ERA_SPLITS["odor10sp"] == ("2026-12-01", "starved_nov", "starved_dec")
    assert "3oct-july" not in pra.ERA_SPLITS          # all July: nothing to split


def test_era_labels(pra):
    pf = pd.DataFrame({"starved": [True, True, False],
                       "date": pd.to_datetime(["2026-11-24", "2026-12-05", "2026-11-10"])})
    assert list(pra.era_labels(pf, ("2026-12-01", "starved_nov", "starved_dec"))) == \
        ["starved_nov", "starved_dec", "unstarved"]


def test_date_axis_contiguous_is_none(pra):
    d = pd.Series(pd.to_datetime(["2026-11-01", "2026-11-20", "2026-11-24", "2026-12-08"]))
    assert pra.date_axis(d) is None                    # Odor10sP: 4-day gap -> real dates, unchanged


def test_date_axis_gap_goes_categorical(pra):
    d = pd.Series(pd.to_datetime(["2026-07-20", "2026-07-30", "2026-07-20", "2026-11-01", "2026-11-20"]))
    x, ticks, labels, breaks = pra.date_axis(d)
    assert list(x) == [0, 1, 0, 2, 3]
    assert ticks == [0, 1, 2, 3] and labels == ["Jul 20", "Jul 30", "Nov 01", "Nov 20"]
    assert breaks == [1.5]                              # the July -> November jump


def test_confound_note(pra):
    july = pd.to_datetime(["2026-07-20", "2026-07-30"])
    nov = pd.to_datetime(["2026-11-01", "2026-11-20"])
    note = pra.confound_note(july, nov)
    assert "glue" in note and "Jul 20" in note and "Nov 20" in note
    assert pra.confound_note(pd.to_datetime(["2026-11-24", "2026-12-08"]), nov) == ""


def _pf(n_tr, n_ct, rig=3):
    rows = [dict(fly_id=f"T{i}", group=pra_TR, starved=True, rig=rig, x=float(i)) for i in range(n_tr)]
    rows += [dict(fly_id=f"C{i}", group=pra_CT, starved=True, rig=rig, x=float(i) + 0.5) for i in range(n_ct)]
    return pd.DataFrame(rows)


pra_TR, pra_CT = "Trained (24 h)", "Control (24 h)"


def test_trained_vs_control_by_rig(pra):
    assert (pra.TRAINED, pra.CONTROL) == (pra_TR, pra_CT)
    pf = pd.concat([_pf(9, 8, rig=3), _pf(1, 3, rig=1)], ignore_index=True)
    pf = pd.concat([pf, pd.DataFrame([dict(fly_id="U1", group="Unstarved", starved=False, rig=3, x=1.0)])])
    r = pra.trained_vs_control_by_rig(pf, ["x"], n_perm=50)
    assert list(r["rig"]) == [1, 3]
    assert r["comparison"].eq("trained_vs_control_within_rig").all()
    assert np.isnan(r.loc[r["rig"] == 1, "p_mw"]).all()        # < MIN_FLIES per arm: no test
    assert np.isfinite(r.loc[r["rig"] == 3, "p_mw"]).all()
    assert int(r.loc[r["rig"] == 3, "n_a"].iloc[0]) == 9      # unstarved fly never counted


def test_trained_models_formula_uses_arm_and_rig(pra):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(20):
        arm = pra_TR if k < 10 else pra_CT
        for j in range(4):
            rows.append(dict(fly_id=f"f{k}", group=arm, starved=True, rig=1 + k % 3, start_hour=12.0 + k % 4,
                             odor_set=True, first_trial=j == 0, m=rng.normal(5 + (arm == pra_TR), 1)))
    t = pd.DataFrame(rows)
    out = pra._models(t, ["m"], col="trained", formula="value ~ C(trained) + start_hour + C(rig)",
                      prep=pra._trained_frame)
    assert {"C(trained)[T.1]", "C(rig)[T.2]", "start_hour"} <= set(out["term"])
    assert set(out["view"]) == {"all", "first"}


# ------------------------------------------------------------------ pooled starved ----
def test_pooled_starved_labels_cover_every_pair(pra):
    s = pra.starved_short(co.get_cohort("starved-pooled"))
    assert s["3Oct-Odor30s10sP-Control-24-0.1"] == "3Oct Odor30s10sP\nControl"
    assert s["IAA-Odor10sP-Training-24-1"] == "Odor10sP\nTrained" and len(s) == 6


def test_compare_groups_stratified_permutation():
    from per_analysis import activity as act
    rng = np.random.default_rng(1)
    pf = pd.DataFrame(dict(fly_id=[f"f{i}" for i in range(40)], grp=["a", "b"] * 20,
                           pair=["P"] * 20 + ["Q"] * 20,
                           x=np.r_[rng.normal(0, 1, 20), rng.normal(5, 1, 20)]))
    plain = act.compare_groups(pf, "grp", "a", "b", ["x"], n_perm=300)
    strat = act.compare_groups(pf, "grp", "a", "b", ["x"], n_perm=300, strata="pair")
    assert plain["p_mw"].iloc[0] == strat["p_mw"].iloc[0]            # MW unchanged
    assert 0 < strat["p_perm"].iloc[0] <= 1
    # stratified test keeps each pair's a/b counts in every relabelling
    assert act.perm_test_strata([1.0, 2.0], [3.0, 4.0], ["P", "P"], ["P", "P"], n_perm=50) > 0


def test_pooled_overlay_has_the_same_curl_params(pra):
    from per_analysis import activity as act
    p = pra.OVERLAYS["starved-pooled"]
    assert act.load_curl_params(p) == act.load_curl_params(pra.OVERLAYS["odor10sp"]) == \
        act.load_curl_params(pra.OVERLAYS["3oct-july"])
