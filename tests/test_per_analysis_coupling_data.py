"""per_analysis.coupling_data: registry, helpers, index, build and loaders (spec §8)."""
from __future__ import annotations

import dataclasses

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
        None, "Starved · Odor10sP (Dec)")
    s = c["sensitivity"]
    assert (s.datasets, s.phases, s.day_window, s.starved, s.glue, s.odor_s, s.label) == (
        ("IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1", "3Oct-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"),
        ("pretest", "testing"), True, False, "new", 30.0, "Unstarved · Sensitivity (Nov)")
    j = c["3oct_july"]
    assert (j.datasets, j.phases, j.day_window, j.starved, j.glue, j.odor_s, j.include_frozen, j.batch_regex, j.label) == (
        ("3Oct-Training-24-0.1", "3Oct-Control-24-0.1"), ("testing",), False, True, "old", 30.0, True, r"^july_",
        "Starved · 3Oct July (old glue)")
    r = c["iaa_starve_series"]
    assert r.datasets == tuple(f"IAA-Sensitivity-{h}-1" for h in (6, 12, 18, 24, 30))
    assert (r.phases, r.day_window, r.starved, r.glue, r.odor_s, r.batch_regex, r.label) == (
        ("pretest", "testing"), True, True, "new", 30.0, r"^october_(0[6-9]|[12]\d|3[01])_",
        "IAA-Sensitivity starvation series (Oct)")
    assert cd.GEOMETRY_REQUIRED == frozenset({"iaa_starve_series"})
    assert cd.EXCLUDED_BATCHES == {"3oct_july": r"^july_21_"}
    assert cd.DEFAULT_COHORTS == ("odor10sp", "sensitivity")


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
