"""coupling_qc regression checks, QC counts/figure, and the per_coupling_data CLI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from per_analysis import coupling_qc as qc


def _j_rows(keys, **over):
    base = dict(dataset="D", batch="b1", fly_number="1", eye_px=40.0, odor_on_s=30.0, odor_off_s=60.0, fps=40.0)
    return pd.DataFrame([{**base, "trial_key": k, "distances_path": f"/raw/{k}.parquet", **over} for k in keys])


def test_j_identity_check_separates_stale_inputs_from_real_mismatches(tmp_path):
    keys = np.array(["a", "b", "c"])
    base = np.zeros((3, 1800), np.float32)
    base[:, :5] = np.nan
    np.savez(tmp_path / "j.npz", keys=keys, per=base, abdomen=base, abd_dist=base)
    mine = {"keys": keys, "per_eu": base.copy(), "abd_speed": base.copy(), "abd_dist": base.copy()}
    mine["per_eu"][1:, 100] = 0.5
    today = {"b": (mine["per_eu"][1], base[1], base[1])}            # b: today's J agrees with us; c does not
    kw = dict(ours=_j_rows(keys).assign(geometry_path=None), j_index=_j_rows(keys))
    r = qc.check_j_identity(mine, tmp_path / "j.npz", recompute=lambda row: today.get(row["trial_key"]), **kw)
    assert not r["passed"] and r["stale_keys"] == ["b"] and "c" in r["detail"]
    r = qc.check_j_identity({**mine, "per_eu": base}, tmp_path / "j.npz", recompute=lambda row: None, **kw)
    assert r["passed"] and r["observed"].startswith("3/3")
    r = qc.check_j_identity({k: v[:2] for k, v in mine.items()}, tmp_path / "j.npz", recompute=lambda row: None, **kw)
    assert not r["passed"] and "missing" in r["detail"]


def test_j_identity_check_fails_on_an_index_field_even_when_recompute_agrees(tmp_path):
    keys = np.array(["a"])
    base = np.zeros((1, 1800), np.float32)
    np.savez(tmp_path / "j.npz", keys=keys, per=base, abdomen=base, abd_dist=base)
    mine = {"keys": keys, "per_eu": base + 0.5, "abd_speed": base.copy(), "abd_dist": base.copy()}
    seen = []

    def recompute(row):                                              # a recompute on OUR row would agree with us
        seen.append(row["eye_px"])
        return mine["per_eu"][0], base[0], base[0]

    r = qc.check_j_identity(mine, tmp_path / "j.npz", ours=_j_rows(keys, eye_px=41.0).assign(geometry_path=None),
                            j_index=_j_rows(keys), recompute=recompute)
    assert not r["passed"] and r["stale_keys"] == [] and "eye_px" in r["detail"] and "a" in r["detail"]
    assert seen in ([], [40.0])                                      # never called with our row


def test_roster_check_compares_fly_sets_and_unusable_keys(tmp_path):
    roster = tmp_path / "roster.csv"
    pd.DataFrame({"dataset": ["3Oct-Control-24-0.1"] * 2 + ["3Oct-Training-24-0.1"],
                  "batch": ["july_26_batch_1", "july_26_batch_1", "july_30_batch_1_rig_3"],
                  "fly_number": [1, 2, 1]}).to_csv(roster, index=False)
    rows = pd.DataFrame({"dataset": ["3Oct-Control-24-0.1"] * 3 + ["3Oct-Training-24-0.1"],
                         "batch": ["july_26_batch_1"] * 3 + ["july_30_batch_1_rig_3"],
                         "fly_number": ["01", "1", "2", "1"]})            # trial rows, not flies; "01" is fly 1
    unusable = {("3Oct-Training-24-0.1", "july_30_batch_1_rig_3", "1"): "clipped"}
    got = {r["check"]: r for r in qc.check_roster(rows, roster, unusable=unusable)}
    assert set(got) == {"A6 3oct_july roster = roster.csv", "X2 ABDOMEN_UNUSABLE flies are in roster.csv"}
    assert all(r["passed"] and r["gating"] for r in got.values())
    short, longer = tmp_path / "short.csv", tmp_path / "longer.csv"
    pd.read_csv(roster).iloc[1:].to_csv(short, index=False)            # drops july_26_batch_1 fly 1
    pd.concat([pd.read_csv(roster), pd.DataFrame({"dataset": ["3Oct-Control-24-0.1"], "batch": ["july_27_batch_1"],
                                                  "fly_number": [5]})]).to_csv(longer, index=False)
    a6 = "A6 3oct_july roster = roster.csv"
    r = {x["check"]: x for x in qc.check_roster(rows, short, unusable=unusable)}[a6]
    assert not r["passed"] and "extra" in r["detail"] and "july_26_batch_1/fly1" in r["detail"]
    r = {x["check"]: x for x in qc.check_roster(rows, longer, unusable=unusable)}[a6]
    assert not r["passed"] and "missing" in r["detail"] and "july_27_batch_1/fly5" in r["detail"]
    typo = {**unusable, ("3Oct-Training-24-0.1", "july_99_batch_1", "4"): "typo"}
    got = {r["check"]: r for r in qc.check_roster(rows, roster, unusable=typo)}
    assert not got["X2 ABDOMEN_UNUSABLE flies are in roster.csv"]["passed"]
    assert not any(r["passed"] for r in qc.check_roster(rows, tmp_path / "absent.csv", unusable=unusable))


def test_bend_sign_check_fails_on_a_flipped_trial():
    tr = pd.DataFrame({"trial_key": ["k1", "k2", "k3", "k4"], "cohort": "odor10sp", "rig": [1, 2, 3, 3],
                       "date": "2026-12-04", "has_abdomen": [True, True, True, False],
                       "bend_sign": pd.array([1, 1, pd.NA, pd.NA], dtype="Int64")})
    r = qc.check_bend_sign(tr)
    assert r["passed"] and r["gating"] and r["observed"] == "2 +1, 0 -1, 1 undetermined of 3 trials with abdomen"
    r = qc.check_bend_sign(tr.assign(bend_sign=pd.array([1, -1, pd.NA, pd.NA], dtype="Int64")))
    assert not r["passed"] and "k2" in r["detail"] and "rig 2" in r["detail"]


def test_tip_frame_check_uses_finite_samples_only():
    ap_, dv, dist = np.array([[3.0, np.nan]]), np.array([[4.0, 1.0]]), np.array([[5.0, 2.0]])
    assert qc.check_tip_frame({"tip_ap": ap_, "tip_dv": dv, "abd_dist": dist})["passed"]
    assert not qc.check_tip_frame({"tip_ap": ap_, "tip_dv": dv, "abd_dist": dist + 0.01})["passed"]


def test_invariants_catch_flagged_light_pair_eye_and_duplicate_keys():
    good = pd.DataFrame({"trial_key": ["k1", "k2"], "dataset": ["IAA-Odor10sP-Control-24-1"] * 2, "batch": ["b"] * 2,
                         "fly_number": ["1", "2"], "trial_label": ["testing_1_hexanol-0.1"] * 2,
                         "eye_px": [40.0, 41.0]})
    assert all(r["passed"] for r in qc.check_invariants(good, flagged=set()))
    bad = pd.concat([good, good.assign(dataset="IAA-PairFirst-Control-1-1", trial_label="testing_17_lightonly",
                                       eye_px=0.0)])
    failed = {r["check"] for r in qc.check_invariants(bad, flagged={("IAA-Odor10sP-Control-24-1", "b", "1")})
              if not r["passed"]}
    assert failed == {"A3 no flagged fly", "A3 no light-only trial", "A3 no Pair dataset", "A3 eye_px > 0",
                      "A3 trial_key unique"}


def test_count_checks_compare_odor10sp_literals_and_the_j2_index():
    tr = pd.DataFrame({"trial_key": [f"k{i}" for i in range(6)], "cohort": ["odor10sp"] * 2 + ["sensitivity"] * 4,
                       "phase": "testing", "fly_id": ["a", "a", "s1", "s1", "s2", "s3"],
                       "has_abdomen": [True, False, True, True, True, False]})
    j2 = pd.DataFrame({"trial_key": ["k2", "k3", "k4"], "dataset": "IAA-Sensitivity-1-1", "fly_id": ["s1", "s1", "s2"]})
    rows = {r["check"]: r for r in qc.check_counts(tr, j2, odor10sp_expected=(2, 1))}
    assert all(r["passed"] for r in rows.values()) and len(rows) == 3
    rows = {r["check"]: r for r in qc.check_counts(tr, j2.iloc[:2], odor10sp_expected=(2, 1))}
    assert not rows["A2 Sensitivity trials with abdomen = J2"]["passed"]


def test_tuck_check_matches_onsets_trial_by_trial():
    clear = pd.DataFrame({"trial_key": ["k1", "k1", "k2"], "t_rel": [1.0, -20.0, 5.0], "tuck": [True] * 3})
    ev = pd.DataFrame({"trial_key": ["k1", "k1", "k2"], "kind": "tuck", "onset_s": [1.01, -20.0, 5.0]})
    summ = pd.DataFrame({"trial_key": ["k1", "k2", "k3"], "tucked_onset": [True, False, False]})
    tr = pd.DataFrame({"trial_key": ["k1", "k2", "k3"], "cohort": "odor10sp", "tuck_onset": [True, False, False]})
    assert all(r["passed"] for r in qc.check_tucks(tr, ev, clear, summ))
    assert not all(r["passed"] for r in qc.check_tucks(tr, ev.assign(onset_s=[1.2, -20.0, 5.0]), clear, summ))


def test_odor_duration_table_counts_paraffin_clicks_and_other_off_nominal_trials():
    tr = pd.DataFrame({"cohort": ["sensitivity"] * 4 + ["odor10sp"],
                       "odor": ["paraffinoil-100"] * 3 + ["isoamylacetate-1"] * 2,
                       "odor_dur_s": [0.025, 30.0, 30.4, 30.6, 10.0]})     # nominal 30 s and 10 s
    t = qc.odor_duration_table(tr).set_index(["cohort", "odor"])
    assert t.loc[("sensitivity", "paraffinoil-100"), ["n_trials", "n_off_nominal"]].tolist() == [3, 1]
    assert t.loc[("sensitivity", "isoamylacetate-1"), "n_off_nominal"] == 1
    assert t.loc[("odor10sp", "isoamylacetate-1"), "n_off_nominal"] == 0


def _qc_trials():
    rows = [dict(cohort="odor10sp", phase="testing", odor="isoamylacetate-1", odor_label="IAA", fly_id=f"f{i}",
                 has_abdomen=True, score=2) for i in range(10) for _ in range(2)]
    rows += [dict(cohort="odor10sp", phase="testing", odor="hexanol-0.1", odor_label="Hexanol", fly_id=f"f{i}",
                  has_abdomen=True, score=pd.NA) for i in range(5) for _ in range(5)]
    return pd.DataFrame(rows)


def test_qc_counts_flag_cells_below_the_floor():
    c = qc.qc_counts(_qc_trials()).set_index("odor")
    assert (c.loc["isoamylacetate-1", "n_trials_abdomen"], c.loc["isoamylacetate-1", "n_flies_abdomen"]) == (20, 10)
    assert not c.loc["isoamylacetate-1", "underpowered"] and c.loc["hexanol-0.1", "underpowered"]
    assert c.loc["hexanol-0.1", "n_scored"] == 0


def test_qc_title_states_how_many_cells_reach_the_floor():
    assert qc.qc_title(qc.qc_counts(_qc_trials())) == (
        "1 of 2 cohort × phase × odor cells reach 8 flies and 20 trials with abdomen tracking")


def test_set_counts_report_pre_post_and_pooled():
    tr = pd.DataFrame({"cohort": ["sensitivity"] * 5 + ["odor10sp"],
                       "phase": ["pretest", "pretest", "testing", "testing", "testing", "testing"],
                       "odor": ["hexanol-0.1", "isoamylacetate-1", "hexanol-0.1", "hexanol-0.1", "isoamylacetate-1",
                                "hexanol-0.1"],
                       "fly_id": ["s1", "s2", "s1", "s2", "s2", "o1"],
                       "has_abdomen": [True, True, True, False, True, True]})
    c = qc.set_counts(tr).set_index(["set", "odor"])
    assert list(dict.fromkeys(c.index.get_level_values("set"))) == ["pre", "post", "pooled"]
    cols = ["n_trials", "n_flies", "n_trials_abdomen", "n_flies_abdomen"]
    assert c.loc[("pre", "all odors"), cols].tolist() == [2, 2, 2, 2]
    assert c.loc[("post", "all odors"), cols].tolist() == [3, 2, 2, 2]
    assert c.loc[("post", "hexanol-0.1"), cols].tolist() == [2, 2, 1, 1]
    assert c.loc[("pooled", "all odors"), cols].tolist() == [5, 2, 4, 2] and c.loc[("pooled", "all odors"), "underpowered"]


def test_plot_qc_writes_a_200_dpi_png(tmp_path):
    out = qc.plot_qc(qc.qc_counts(_qc_trials()), tmp_path / "coupling_qc.png")
    assert out.exists() and round(Image.open(out).info["dpi"][0]) == 200


def test_cli_build_passes_cohorts_and_workers(monkeypatch):
    from scripts.analysis import per_coupling_data as cli
    seen = {}
    monkeypatch.setattr(cli.cd, "build",
                        lambda cohorts, *, workers, out_dir: seen.update(c=tuple(cohorts), w=workers) or {"cohorts": {}})
    cli.main(["build", "--cohorts", "odor10sp", "iaa_starve_series", "--workers", "1"])
    assert seen == {"c": ("odor10sp", "iaa_starve_series"), "w": 1}


def test_cli_check_exits_1_when_a_gating_check_fails(monkeypatch, tmp_path):
    from scripts.analysis import per_coupling_data as cli
    monkeypatch.setattr(cli.cd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_checks", lambda: [dict(check="A3 eye_px > 0", expected="all > 0", observed="1 not",
                                                         passed=False, gating=True, detail="")])
    with pytest.raises(SystemExit) as e:
        cli.main(["check"])
    assert e.value.code == 1 and (tmp_path / "coupling_checks.csv").exists()


def test_window_info_row_compares_window_objects_without_iterating_them():
    """The real-data run crashed on tuple(Window): a Window is a dataclass, not a pair."""
    from scripts.analysis import per_coupling_data as cli
    row = cli.window_info_row()
    assert row["check"] == "info J2 window" and row["gating"] is False and row["passed"] is True
    assert row["observed"] in ("True", "False") and "09:40" in row["detail"]
