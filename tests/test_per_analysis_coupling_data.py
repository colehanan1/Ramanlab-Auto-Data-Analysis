"""per_analysis.coupling_data: registry, helpers, index, build and loaders (spec §8)."""
from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
import pandas as pd
import pytest

import _coupling_fixtures as fx
from per_analysis import coupling_data as cd, tuck_data as td


def test_constants_match_spec():
    assert (cd.FPS, cd.PRE_S, cd.POST_S, cd.N_FRAMES, cd.ONSET_FRAME) == (40.0, 10.0, 35.0, 1800, 400)
    assert cd.T.shape == (1800,) and cd.T[0] == -10.0 and cd.T[400] == 0.0 and cd.T[-1] == pytest.approx(34.975)
    assert cd.DATA_DIR == td.RESULTS_ROOT / "_data"
    assert cd.SIGNALS == ("per_eu", "per_px", "per_speed", "abd_bend", "abd_bend_rel", "abd_speed", "abd_dist",
                          "tip_ap", "tip_dv", "abd_moving")
    assert cd.EVENT_COLUMNS == ("trial_key", "kind", "onset_s", "end_s", "peak_s", "amp", "direction", "window")
    assert cd.TRIAL_COLUMNS == (
        "trial_key", "cohort", "dataset", "batch", "fly_number", "fly_id", "rig", "date", "phase", "trial_num",
        "trial_pos", "odor", "odor_label", "odor_on_s", "odor_off_s", "odor_dur_s", "fps", "eye_px", "start_hour",
        "group", "starved", "glue", "exposed_odor", "score", "responded", "human_score", "rest_per_px",
        "rest_per_eu", "has_abdomen", "abd_frac_finite", "n_ext_pre", "n_tucks_pre", "tuck_onset", "tuck_odor",
        "first_tuck_s",                                                  # spec §8, in §8's order
        "starve_h", "in_window", "trial_label", "odor_raw", "distances_path", "geometry_path", "score_source",
        "abdomen_unusable", "ventral_side", "bend_sign")                 # additions


def test_cohort_registry_matches_spec():
    assert [f.name for f in dataclasses.fields(cd.Cohort)] == [
        "name", "datasets", "phases", "day_window", "starved", "glue", "odor_s", "include_frozen", "batch_regex", "label"]
    assert cd.Cohort.__dataclass_params__.frozen
    c = cd.COHORTS
    assert list(c) == ["odor10sp", "sensitivity", "3oct_july", "iaa_starve_series"]
    o = c["odor10sp"]
    assert (o.datasets, o.phases, o.day_window, o.starved, o.glue, o.odor_s, o.include_frozen, o.batch_regex, o.label) == (
        ("IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"), ("testing",), False, True, "new", 10.0, False,
        None, "Starved · Odor10sP")
    s = c["sensitivity"]
    assert (s.datasets, s.phases, s.day_window, s.starved, s.glue, s.odor_s, s.label) == (
        ("IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1", "3Oct-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"),
        ("pretest", "testing"), True, False, "new", 30.0, "Unstarved · Sensitivity")
    j = c["3oct_july"]
    assert (j.datasets, j.phases, j.day_window, j.starved, j.glue, j.odor_s, j.include_frozen, j.batch_regex, j.label) == (
        ("3Oct-Training-24-0.1", "3Oct-Control-24-0.1"), ("testing",), False, True, "old", 30.0, True, r"^july_",
        "Starved · 3Oct July (old glue)")
    r = c["iaa_starve_series"]
    assert r.datasets == tuple(f"IAA-Sensitivity-{h}-1" for h in (6, 12, 18, 24, 30))
    assert (r.phases, r.day_window, r.starved, r.glue, r.odor_s, r.batch_regex, r.label) == (
        ("pretest", "testing"), True, True, "new", 30.0, r"^october_(0[6-9]|[12]\d|3[01])_",
        "IAA-Sensitivity starvation series")
    assert cd.GEOMETRY_REQUIRED == frozenset({"iaa_starve_series"})
    assert cd.EXCLUDED_BATCHES == {"3oct_july": r"^july_21_"}
    assert cd.DEFAULT_COHORTS == ("odor10sp", "sensitivity")


# Whole words only: "3Oct" (3-octanol) is not a month, "Oct" or "(Oct)" is.
_MONTH_WORD = re.compile(r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
                         r"sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", re.IGNORECASE)


def test_cohort_labels_carry_no_month_tag():
    """Fix1212: a label never dates a cohort. "(Dec)" / "(Nov)" were false: Odor10sP ran 2026-11-24 to 12-08 and
    day-window Sensitivity 2026-10-09 to 11-12, so dates come from the data (``date_range_text``). The only month
    word left is the spec's cohort name "3Oct July" (§7), true by construction: its batch_regex keeps july_ batches."""
    for old in ("Starved · Odor10sP (Dec)", "Unstarved · Sensitivity (Nov)", "IAA-Sensitivity starvation series (Oct)",
                "Starved · 3Oct July (old glue)", "tested Sept 3", "December", "OCTOBER"):
        assert _MONTH_WORD.search(old), old                            # the check itself sees every form
    assert not _MONTH_WORD.search("3Oct-Sensitivity-1-0.1 · Odor10sP · Hex · mayfly · Decoding")
    for name, c in cd.COHORTS.items():
        text = c.label
        if name == "3oct_july":
            assert c.batch_regex == r"^july_" and "3Oct July" in text
            text = text.replace("3Oct July", "3Oct")
        assert not _MONTH_WORD.search(text), (name, c.label)


def test_test_date_range_and_its_text_come_from_the_given_trial_table():
    """Fix1212: first and last ISO test date of one cohort's rows, so no branch types a date in."""
    tr = pd.DataFrame({"cohort": ["odor10sp"] * 3 + ["sensitivity"] * 3,
                       "date": ["2026-12-08", "2026-11-24", "2026-12-01", "2026-11-12", "2026-10-09", "2026-10-20"]})
    before = tr.copy()
    assert cd.test_date_range(tr, "odor10sp") == ("2026-11-24", "2026-12-08")
    assert cd.test_date_range(tr, "sensitivity") == ("2026-10-09", "2026-11-12")
    assert cd.date_range_text(tr, "odor10sp") == "2026-11-24 to 2026-12-08"
    assert cd.date_range_text(tr, "sensitivity") == "2026-10-09 to 2026-11-12"
    pd.testing.assert_frame_equal(tr, before)                          # pure: the input is not touched
    assert cd.test_date_range(tr.iloc[[3]], "sensitivity") == ("2026-11-12", "2026-11-12")
    ts = tr.assign(date=pd.to_datetime(tr["date"]))                    # datetime64 dates give the same ISO text
    assert cd.date_range_text(ts, "odor10sp") == "2026-11-24 to 2026-12-08"
    assert all(isinstance(d, str) for d in cd.test_date_range(ts, "sensitivity"))
    with pytest.raises(ValueError, match="3oct_july"):                # a cohort with no rows has no range
        cd.test_date_range(tr, "3oct_july")
    with pytest.raises(ValueError, match="date"):                     # a missing date is never silently skipped
        cd.date_range_text(tr.assign(date=[None, *tr["date"][1:]]), "odor10sp")
    assert cd.test_date_range.__test__ is False                       # pytest never collects the helper itself


def test_window_of_boundaries():
    assert [cd.window_of(t, 10.0) for t in (-12.0, -0.01, 0.0, 2.999, 3.0, 9.99, 10.0, 34.0)] == [
        "before", "before", "onset_0_3", "onset_0_3", "during", "during", "after", "after"]
    assert cd.window_of(2.5, 2.0) == "after"
    with pytest.raises(ValueError):
        cd.window_of(float("nan"), 10.0)


def test_starve_h_parsed_from_dataset_name():
    names = ("IAA-Odor10sP-Training-24-1", "Hex-Sensitivity-1-0.1", "3Oct-Control-24-0.1", "IAA-Sensitivity-30-1")
    assert [cd.starve_h_of(d) for d in names] == [24.0, 1.0, 24.0, 30.0]


def test_canonical_odor_maps_variants_and_refuses_bare_names_without_a_remap(tmp_path, monkeypatch):
    fx.config_with_remap(tmp_path, monkeypatch, fx.REMAP_3OCT)
    assert cd.canonical_odor("isoamylacetate-1") == "isoamylacetate-1"
    assert cd.canonical_odor("3-octanol-0.1") == cd.canonical_odor("3octanol-0.1") == "3-octonol-0.1"
    assert cd.canonical_odor(" Hexanol-0.1 ", "IAA-Sensitivity-12-1") == "hexanol-0.1"
    for label, ds in (("hexanol", None), ("acv", None), ("hexanol", "IAA-Sensitivity-24-1"),
                      ("mystery-3", "3Oct-Training-24-0.1")):
        with pytest.raises(ValueError, match=label):                 # a bare name is never guessed
            cd.canonical_odor(label, ds)
    assert "acv" not in cd.ODOR_LABELS


def test_canonical_odor_maps_3oct_tokens_through_the_config_remap(tmp_path, monkeypatch):
    fx.config_with_remap(tmp_path, monkeypatch, fx.REMAP_3OCT)
    want = {"acv": "isoamylacetate-1", "3-octonol": "3-octonol-0.1", "hexanol": "hexanol-0.1",
            "benzaldehyde": "benzaldehyde-0.1", "citral": "citral-1", "linalool": "linalool-1",
            "ethylbutyrate": "ethylbutyrate-1"}
    for ds in ("3Oct-Training-24-0.1", "3Oct-Control-24-0.1"):
        assert {tok: cd.canonical_odor(tok, ds) for tok in want} == want
    assert cd.canonical_odor("acv", dataset="3OCT-Training-24-0.1") == "isoamylacetate-1"   # canonical name too
    assert cd.ODOR_LABELS[cd.canonical_odor("acv", "3Oct-Control-24-0.1")] == "IAA"
    assert cd.odor_remap_of("3Oct-Control-24-0.1") == fx.REMAP_3OCT and cd.odor_remap_of("IAA-Sensitivity-1-1") == {}


def test_canonical_odor_follows_a_changed_remap_never_the_bare_name_guess(tmp_path, monkeypatch):
    fx.config_with_remap(tmp_path, monkeypatch, {**fx.REMAP_3OCT, "Hexanol": "Hexanol (1%)", "Citral": "Linalool (1%)"})
    with pytest.raises(ValueError, match=r"Hexanol \(1%\)"):
        cd.canonical_odor("hexanol", "3Oct-Training-24-0.1")          # hexanol-1 is no ODORS key: never hexanol-0.1
    assert cd.canonical_odor("citral", "3Oct-Training-24-0.1") == "linalool-1"


def test_odor_display_name_matches_binarized_per_rasters(tmp_path, monkeypatch):
    from scripts.analysis import binarized_per_rasters as brp
    from scripts.analysis.envelope_visuals import set_dataset_odor_remap
    assert cd.ODOR_DISPLAY == brp.ODOR_PRETTY
    cfg = fx.config_with_remap(tmp_path, monkeypatch, fx.REMAP_3OCT)
    brp.load_config_remap(cfg)
    try:
        for ds in ("3Oct-Training-24-0.1", "IAA-Odor10sP-Control-24-1"):
            for tok in ("acv", "3-octonol", "hexanol", "isoamylacetate-1", "hexanol-0.1"):
                assert cd.odor_display_name(tok, ds) == brp.odor_display(tok, ds)
    finally:
        set_dataset_odor_remap({})                                   # brp keeps the remap in a module global


def test_odor_labels_equal_the_j_odor_list():
    from scripts.analysis.per_abdomen_odor import ODORS
    assert cd.ODOR_LABELS == dict(ODORS) and cd.ODOR_LABELS["isoamylacetate-1"] == "IAA"
    assert cd.DISPLAY_TOKEN == {"Isoamyl Acetate": "isoamylacetate", "Hexanol": "hexanol", "3-Octanol": "3-octonol",
                                "Benzaldehyde": "benzaldehyde", "Citral": "citral", "Ethyl Butyrate": "ethylbutyrate",
                                "Linalool": "linalool"}


def _phase_frame():
    return pd.DataFrame({"cohort": ["odor10sp", "3oct_july", "sensitivity", "sensitivity", "iaa_starve_series",
                                    "iaa_starve_series"],
                         "phase": ["testing", "testing", "testing", "pretest", "testing", "pretest"]}, index=list("abcdef"))


def test_starved_contrast_mask_keeps_starved_testing_and_sensitivity_testing_only():
    m = cd.starved_contrast_mask(_phase_frame())
    assert m.tolist() == [True, True, True, False, False, False] and list(m.index) == list("abcdef")


def test_sensitivity_sets_select_pre_post_and_pooled():
    from scripts.analysis import phase_terms
    tr = _phase_frame()
    assert cd.SENSITIVITY_SETS == {"pre": ("pretest",), "post": ("testing",), "pooled": ("pretest", "testing")}
    assert cd.SENSITIVITY_SET_LABELS == {
        "pre": f"Sensitivity, {phase_terms.PRE_EXPOSURE} (naive)", "post": f"Sensitivity, {phase_terms.POST_EXPOSURE}",
        "pooled": f"Sensitivity, {phase_terms.PRE_EXPOSURE} + {phase_terms.POST_EXPOSURE} pooled"}
    assert [cd.sensitivity_set_mask(tr, s).tolist() for s in cd.SENSITIVITY_SETS] == [
        [False, False, False, True, False, False], [False, False, True, False, False, False],
        [False, False, True, True, False, False]]
    both = ("sensitivity", "iaa_starve_series")
    assert cd.sensitivity_set_mask(tr, "pre", cohorts=both).tolist() == [False, False, False, True, False, True]
    with pytest.raises(ValueError, match="pre-test"):
        cd.sensitivity_set_mask(tr, "pre", cohorts=("odor10sp",))
    with pytest.raises(ValueError, match="unknown Sensitivity set"):
        cd.sensitivity_set_mask(tr, "naive")


def test_contrast_set_mask_pairs_every_set_with_the_starved_testing_rows():
    tr = _phase_frame()
    assert cd.contrast_set_mask(tr, "post").equals(cd.starved_contrast_mask(tr))
    assert cd.contrast_set_mask(tr, "pre").tolist() == [True, True, False, True, False, False]
    assert cd.contrast_set_mask(tr, "pooled").tolist() == [True, True, True, True, False, False]
    assert list(cd.contrast_set_mask(tr, "pre").index) == list("abcdef")


def test_operative_config_prefers_this_checkout_then_the_main_one(tmp_path, monkeypatch):
    here, main = tmp_path / "here.yaml", tmp_path / "main.yaml"
    main.write_text("x: 1\n")
    monkeypatch.setattr(cd.config, "CONFIG_YAML", here)
    monkeypatch.setattr(cd, "MAIN_CONFIG", main)
    assert cd.operative_config() == main
    here.write_text("x: 2\n")
    assert cd.operative_config() == here
    main.unlink()
    here.unlink()
    with pytest.raises(FileNotFoundError):
        cd.operative_config()


def test_abdomen_unusable_names_the_two_july_flies_with_reasons():
    assert cd.ABDOMEN_UNUSABLE == {
        ("3Oct-Training-24-0.1", "july_30_batch_1_rig_3", "1"): "abdomen clipped by the frame edge",
        ("3Oct-Training-24-0.1", "july_20_batch_1_rig_2", "3"): "abdomen tip missing in ~90 % of frames"}


WIN = ("09:40", "16:20")


def test_3oct_fixture_index_keeps_frozen_july_rows_and_drops_july_21(tmp_path, monkeypatch):   # acceptance 6
    rows = [dict(dataset="3Oct-Training-24-0.1", fly="july_24_batch_1", fly_number=1, frozen=True,
                 trial_label="testing_1_3-octonol"),
            dict(dataset="3Oct-Training-24-0.1", fly="july_24_batch_1", fly_number=1, frozen=True,
                 trial_label="testing_2_acv"),
            dict(dataset="3Oct-Control-24-0.1", fly="july_21_batch_1", fly_number=2, trial_label="testing_1_3-octonol"),
            dict(dataset="3Oct-Control-24-0.1", fly="august_04_batch_1", fly_number=1, trial_label="testing_1_3-octonol"),
            dict(dataset="3Oct-Control-24-0.1", fly="july_26_batch_2", fly_number=3, frozen=True,
                 trial_label="testing_9_lightonly", trial_light_on_s=30.0)]
    fx.patch_sources(monkeypatch, tmp_path, rows)
    idx, _ = cd.cohort_index(cd.COHORTS["3oct_july"], window=WIN)
    assert idx["trial_key"].tolist() == ["3Oct-Training-24-0.1/july_24_batch_1/fly1/testing_1",
                                         "3Oct-Training-24-0.1/july_24_batch_1/fly1/testing_2"]
    assert idx["odor"].tolist() == ["3-octonol-0.1", "isoamylacetate-1"]        # acv was isoamyl acetate 1 % (F1)
    assert idx["odor_raw"].tolist() == ["3-octonol", "acv"] and idx["odor_label"].tolist() == ["3-Octanol", "IAA"]
    assert idx["trial_pos"].tolist() == [7, 8]                                  # after the fly's 6 training trials
    assert idx["group"].eq("trained").all() and idx["glue"].eq("old").all() and idx["in_window"].all()
    assert idx["starve_h"].eq(24.0).all() and idx["exposed_odor"].isna().all()
    assert idx["date"].tolist() == ["2026-07-24", "2026-07-24"] and idx["odor_s"].eq(30.0).all()


def test_day_window_cohort_keeps_every_clock_time_and_marks_in_window(tmp_path, monkeypatch):
    rows = [dict(dataset="IAA-Sensitivity-1-1", fly=b, fly_number=1, trial_type=ph,
                 trial_label=f"{ph}_{n}_isoamylacetate-1")
            for b in ("october_12_batch_1", "october_12_batch_2") for ph in ("pretest", "testing") for n in (1, 2)]
    fx.patch_sources(monkeypatch, tmp_path, rows,
                     pretest_starts={"october_12_batch_1": "10:05", "october_12_batch_2": "17:30"})
    idx, report = cd.cohort_index(cd.COHORTS["sensitivity"], window=WIN)
    assert idx.groupby("batch")["in_window"].first().to_dict() == {"october_12_batch_1": True,
                                                                   "october_12_batch_2": False}
    b1 = idx[idx["batch"] == "october_12_batch_1"].sort_values(["phase", "trial_num"])
    assert b1["trial_pos"].tolist() == [1, 2, 9, 10]                        # pretest 1-2, training 1-6, testing 1-2
    assert idx["exposed_odor"].eq("isoamylacetate-1").all() and idx["group"].eq("unstarved").all()
    r = report.set_index("dataset").loc["IAA-Sensitivity-1-1"]
    assert (r["n_flies_all"], r["n_flies_in_window"], r["pct_removed"], r["over_30pct"]) == (2, 1, 50.0, True)


def test_series_keeps_october_6_onward_batches_with_geometry(tmp_path, monkeypatch):
    rows = [dict(dataset="IAA-Sensitivity-24-1", fly=b, fly_number=1, trial_type="pretest",
                 trial_label="pretest_1_isoamylacetate-1")
            for b in ("august_09_batch_1", "october_06_batch_2", "october_07_batch_2")]
    fx.patch_sources(monkeypatch, tmp_path, rows, geometry_batches={"october_06_batch_2", "august_09_batch_1"})
    idx, _ = cd.cohort_index(cd.COHORTS["iaa_starve_series"], window=WIN)
    assert idx["batch"].unique().tolist() == ["october_06_batch_2"] and idx["group"].eq("series").all()
    assert idx.attrs["dropped"]["no_geometry_flies"] == 1


def test_trial_pos_counts_frozen_training_and_refuses_a_fly_without_training(tmp_path, monkeypatch):
    rows = [dict(dataset="3Oct-Control-24-0.1", fly="july_26_batch_2", fly_number=1, frozen=True,
                 trial_label=f"testing_{n}_hexanol") for n in (1, 8)]
    fx.patch_sources(monkeypatch, tmp_path, rows)                    # its 6 training rows are frozen too
    idx, _ = cd.cohort_index(cd.COHORTS["3oct_july"], window=WIN)
    assert idx["trial_pos"].tolist() == [7, 14]
    none = tmp_path / "none"
    none.mkdir()
    fx.patch_sources(monkeypatch, none, rows, n_training=0)
    with pytest.raises(ValueError, match="july_26_batch_2/fly1"):
        cd.cohort_index(cd.COHORTS["3oct_july"], window=WIN)


def test_abdomen_unusable_reason_is_carried_to_the_index(tmp_path, monkeypatch):
    rows = [dict(dataset="3Oct-Training-24-0.1", fly="july_24_batch_1", fly_number=n, trial_label="testing_1_citral")
            for n in (1, 2)]
    fx.patch_sources(monkeypatch, tmp_path, rows)
    monkeypatch.setattr(cd, "ABDOMEN_UNUSABLE", {("3Oct-Training-24-0.1", "july_24_batch_1", "2"): "clipped"})
    idx, _ = cd.cohort_index(cd.COHORTS["3oct_july"], window=WIN)
    got = idx.set_index("fly_number")["abdomen_unusable"]
    assert got.isna().tolist() == [True, False] and got.loc["2"] == "clipped"


def test_unknown_odor_label_stops_the_index(tmp_path, monkeypatch):
    fx.patch_sources(monkeypatch, tmp_path, [dict(dataset="IAA-Odor10sP-Control-24-1", fly="december_04_batch_1",
                                                  fly_number=1, trial_label="testing_1_mystery-3")])
    with pytest.raises(ValueError, match="mystery-3"):
        cd.cohort_index(cd.COHORTS["odor10sp"], window=WIN)


def _scores_idx(cohort="odor10sp", dataset="D", labels=("testing_1_hexanol-0.1", "testing_2_citral-1")):
    return pd.DataFrame({"cohort": cohort, "dataset": dataset, "batch": "b1", "fly_number": "1", "phase": "testing",
                         "trial_num": [int(lab.split("_")[1]) for lab in labels], "trial_label": list(labels)})


def _pred(path, rows):                                               # rows: (dataset, trial_label, score)
    pd.DataFrame([{"dataset": d, "fly": "b1", "fly_number": 1, "trial_label": lab, "score": sc} for d, lab, sc in rows]
                 ).to_csv(path, index=False)
    return path


def _human(path):
    pd.DataFrame(columns=["dataset", "fly", "fly_number", "trial_type", "trial_label", "user_score"]).to_csv(path, index=False)
    return path


def test_scores_join_model_and_human_scores_without_duplicating_rows(tmp_path):
    pred = _pred(tmp_path / "p.csv", [("D", "testing_1_hexanol-0.1", 0), ("D", "testing_1_hexanol-0.1", 3),
                                      ("D", "testing_2_citral-1", 2)])
    hum = tmp_path / "h.csv"
    pd.DataFrame({"dataset": ["D"], "fly": ["b1"], "fly_number": [1], "trial_type": ["testing"],
                  "trial_label": ["anything_2"], "user_score": [4]}).to_csv(hum, index=False)
    idx = _scores_idx()
    idx.attrs["dropped"] = {"light_trials": 1}                       # cohort_index's drop counts
    out = cd.attach_scores(idx, predictions_csv=pred, july_predictions_csv=tmp_path / "absent.csv",
                           human_csv=hum, threshold=3)              # 3, not the live 2: no coincidence
    assert len(out) == 2 and out["score"].tolist() == [3, 2] and str(out["score"].dtype) == "Int64"
    assert out["responded"].tolist() == [True, False] and str(out["responded"].dtype) == "boolean"
    assert out["human_score"].isna().tolist() == [True, False] and out["human_score"].iloc[1] == 4
    assert out["score_source"].tolist() == ["production", "production"]   # no July rows: the July file is not read
    assert out.attrs["dropped"] == {"light_trials": 1}               # a pandas 3 merge drops attrs; they are copied back


def test_3oct_scores_come_from_production_then_the_july_rescore(tmp_path):
    idx = _scores_idx("3oct_july", "3Oct-Control-24-0.1", ("testing_1_3-octonol", "testing_2_acv"))
    pred = _pred(tmp_path / "p.csv", [("3Oct-Control-24-0.1", "testing_1_3-octonol", 2)])
    july = _pred(tmp_path / "j.csv", [("3Oct-Control-24-0.1", "testing_1_3-octonol", 2),
                                      ("3Oct-Control-24-0.1", "testing_2_acv", 1)])
    out = cd.attach_scores(idx, predictions_csv=pred, july_predictions_csv=july, human_csv=_human(tmp_path / "h.csv"),
                           threshold=2)
    assert out["score"].tolist() == [2, 1] and out["responded"].tolist() == [True, False]
    assert out["score_source"].tolist() == ["production", "3oct_july_rescore"]
    assert out.attrs["score_check"] == {"compared": 1, "agreed": 1}


def test_3oct_score_disagreement_stops_the_index(tmp_path):
    idx = _scores_idx("3oct_july", "3Oct-Control-24-0.1", ("testing_1_3-octonol", "testing_2_acv"))
    pred = _pred(tmp_path / "p.csv", [("3Oct-Control-24-0.1", "testing_1_3-octonol", 2)])
    july = _pred(tmp_path / "j.csv", [("3Oct-Control-24-0.1", "testing_1_3-octonol", 3),
                                      ("3Oct-Control-24-0.1", "testing_2_acv", 1)])
    with pytest.raises(ValueError, match="disagree.*testing_1_3-octonol"):
        cd.attach_scores(idx, predictions_csv=pred, july_predictions_csv=july, human_csv=_human(tmp_path / "h.csv"),
                         threshold=2)


def test_3oct_scores_need_the_july_file_and_must_cover_every_trial(tmp_path):
    idx = _scores_idx("3oct_july", "3Oct-Control-24-0.1", ("testing_1_3-octonol", "testing_2_acv"))
    kw = dict(predictions_csv=_pred(tmp_path / "p.csv", [("3Oct-Control-24-0.1", "testing_1_3-octonol", 2)]),
              human_csv=_human(tmp_path / "h.csv"), threshold=2)
    with pytest.raises(FileNotFoundError, match="absent.csv"):
        cd.attach_scores(idx, july_predictions_csv=tmp_path / "absent.csv", **kw)
    july = _pred(tmp_path / "j.csv", [("3Oct-Control-24-0.1", "testing_1_3-octonol", 2)])
    with pytest.raises(ValueError, match="testing_2_acv"):
        cd.attach_scores(idx, july_predictions_csv=july, **kw)


# --- Task 9: build and loaders -----------------------------------------------------------------------------
def test_build_writes_four_aligned_files_sorted_by_key(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 6, "sensitivity": 4})
    meta = cd.build(("odor10sp", "sensitivity"), workers=1, out_dir=out)
    tr = pd.read_parquet(out / "coupling_trials.parquet")
    z = np.load(out / "coupling_traces.npz")
    ev = pd.read_parquet(out / "coupling_events.parquet")
    assert tuple(tr.columns) == cd.TRIAL_COLUMNS and tr["trial_key"].is_monotonic_increasing and tr["trial_key"].is_unique
    assert z["keys"].tolist() == tr["trial_key"].tolist() and np.array_equal(z["t"], cd.T)
    assert all(z[s].shape == (10, 1800) and z[s].dtype == np.float32 for s in cd.SIGNALS)
    assert tuple(ev.columns) == cd.EVENT_COLUMNS and set(ev["trial_key"]) <= set(tr["trial_key"])
    assert meta["cohorts"]["odor10sp"]["n_trials"] == 6 and meta["binary_threshold"] == 3
    assert meta["day_window"] == ["10:00", "15:00"]                      # read from the operative config
    assert meta["scorer_model_path"] == "/x/model.json" and len(meta["git_commit"]) == 40
    assert meta["cohorts"]["odor10sp"]["scores"] == {"sources": {"production": 6}, "score_check": None}
    assert meta["abdomen_unusable"] == []
    assert json.loads((out / "coupling_build_meta.json").read_text())["build_id"] == str(z["build_id"])
    assert not (out / "coupling_cache").exists()


def test_build_resumes_from_chunk_cache_after_a_crash(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 250}, crash_on_key="odor10sp-D/b1/fly230/testing_1")
    with pytest.raises(RuntimeError, match="planted crash"):
        cd.build(("odor10sp",), workers=1, out_dir=out)
    assert len(list((out / "coupling_cache").rglob("chunk-*.npz"))) == 2          # rows 0-99 and 100-199
    fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 250})                   # same rows, no crash
    calls = fx.count_worker_calls(monkeypatch)
    cd.build(("odor10sp",), workers=1, out_dir=out)
    assert calls() == 50


def test_cache_invalidated_when_params_change(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 150}, crash_on_key="odor10sp-D/b1/fly120/testing_1")
    with pytest.raises(RuntimeError):
        cd.build(("odor10sp",), workers=1, out_dir=out)
    fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 150})
    monkeypatch.setitem(cd.PARAMS, "has_abdomen_min_frac", 0.6)
    calls = fx.count_worker_calls(monkeypatch)
    cd.build(("odor10sp",), workers=1, out_dir=out)
    assert calls() == 150


def test_rebuild_of_one_cohort_keeps_the_others(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 6, "sensitivity": 4, "3oct_july": 5})
    cd.build(("odor10sp", "sensitivity"), workers=1, out_dir=out)
    before = pd.read_parquet(out / "coupling_trials.parquet")
    per_before = np.load(out / "coupling_traces.npz")["per_eu"]
    meta = cd.build(("3oct_july",), workers=1, out_dir=out)
    after = pd.read_parquet(out / "coupling_trials.parquet")
    z = np.load(out / "coupling_traces.npz")
    keep = (after["cohort"] != "3oct_july").to_numpy()
    assert after["cohort"].value_counts().to_dict() == {"odor10sp": 6, "3oct_july": 5, "sensitivity": 4}
    pd.testing.assert_frame_equal(after[keep].reset_index(drop=True), before)
    assert np.array_equal(z["per_eu"][keep], per_before) and z["keys"].tolist() == after["trial_key"].tolist()
    assert set(meta["cohorts"]) == {"odor10sp", "sensitivity", "3oct_july"}


def test_build_refuses_a_cohort_without_any_geometry(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"3oct_july": 5}, geometry=False)
    with pytest.raises(RuntimeError, match="no geometry for 3oct_july"):
        cd.build(("3oct_july",), workers=1, out_dir=out)


def test_loaders_default_cohorts_window_and_errors(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 6, "sensitivity": 4, "iaa_starve_series": 4},
                            out_of_window={"sensitivity": 1, "iaa_starve_series": 2})
    cd.build(("odor10sp", "sensitivity", "iaa_starve_series"), workers=1, out_dir=out)
    monkeypatch.setattr(cd, "DATA_DIR", out)
    assert cd.load_trials()["cohort"].value_counts().to_dict() == {"odor10sp": 6, "sensitivity": 3}
    assert len(cd.load_trials(["iaa_starve_series"])) == 2
    assert len(cd.load_trials_all_hours(["iaa_starve_series"])) == 4
    with pytest.raises(ValueError, match="unknown cohort"):
        cd.load_trials(["nope"])
    with pytest.raises(ValueError, match="per_coupling_data.py build --cohorts 3oct_july"):
        cd.load_trials(["3oct_july"])
    keys = cd.load_trials()["trial_key"].tolist()[::-1]
    tc = cd.load_traces(keys, ["per_eu", "abd_dist"])
    assert tc["keys"].tolist() == keys and set(tc) == {"keys", "t", "per_eu", "abd_dist"}
    assert tc["per_eu"].shape == (9, 1800)
    assert cd.load_traces()["keys"].tolist() == cd.load_trials()["trial_key"].tolist()
    with pytest.raises(KeyError, match="no/such/key"):
        cd.load_traces(["no/such/key"])
    with pytest.raises(KeyError, match="bogus"):
        cd.load_traces(keys[:1], ["bogus"])
    assert set(cd.load_events(["tuck"])["kind"]) == {"tuck"} and len(cd.load_events()) == 2 * 14
    with pytest.raises(ValueError):
        cd.load_events(["nope"])
    monkeypatch.setattr(cd, "DATA_DIR", tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="per_coupling_data.py build"):
        cd.load_trials()


def test_loaders_refuse_files_from_different_builds(tmp_path, monkeypatch):
    out = fx.fake_build_env(monkeypatch, tmp_path, {"odor10sp": 4})
    cd.build(("odor10sp",), workers=1, out_dir=out)
    z = dict(np.load(out / "coupling_traces.npz"))
    z["build_id"] = np.array("other")
    np.savez_compressed(out / "coupling_traces.npz", **z)
    monkeypatch.setattr(cd, "DATA_DIR", out)
    with pytest.raises(RuntimeError, match="different builds"):
        cd.load_traces()


def test_build_with_a_process_pool_matches_in_process(tmp_path, monkeypatch):
    rows = [fx.make_trial(tmp_path / f"t{i}", trial_num=i + 1, per_bumps=[(31.0 + i, 1.0, 20.0)],
                          tip_moves=[(33.0, 35.0, 12.0)]) for i in range(3)]
    out = fx.real_worker_env(monkeypatch, tmp_path, rows)
    cd.build(("odor10sp",), workers=1, out_dir=out / "a")
    cd.build(("odor10sp",), workers=2, out_dir=out / "b")
    za, zb = np.load(out / "a" / "coupling_traces.npz"), np.load(out / "b" / "coupling_traces.npz")
    assert all(np.array_equal(za[s], zb[s], equal_nan=True) for s in cd.SIGNALS)


def test_light_only_trials_dropped_by_the_trial_index_are_counted_in_dropped(tmp_path, monkeypatch):   # Data r2
    rows = [dict(dataset="IAA-Odor10sP-Training-24-1", fly="november_24_batch_1", fly_number=1,
                 trial_label=lab, **kw)
            for lab, kw in (("testing_1_isoamylacetate-1", {}), ("testing_2_lightonly", {"trial_light_on_s": 30.0}),
                            ("testing_3_LightOnly", {"trial_light_on_s": 30.0}))]
    fx.patch_sources(monkeypatch, tmp_path, rows)
    idx, _ = cd.cohort_index(cd.COHORTS["odor10sp"], window=WIN)
    assert len(idx) == 1
    assert idx.attrs["dropped"]["light_only_trials"] == 2          # removed before the old counter could see them
    assert idx.attrs["dropped"]["light_trials"] == 0
