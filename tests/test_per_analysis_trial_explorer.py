import json
import numpy as np, pandas as pd, pytest
from per_analysis import coupling_data as cd, trial_explorer as te
from _explorer_fixtures import K0, K1, K2, K3, KS_PRE, fake_layer, mini_layer

@pytest.fixture
def data():
    return te.ExplorerData.from_frames(*fake_layer())

def test_from_frames_aligns_trace_rows_to_the_table(data):
    assert list(data.trials["trial_key"]) == sorted(data.trials["trial_key"])
    i = data.row(K3)
    assert data.traces["per_eu"][i, 0] == 3.0 and data.traces["abd_speed"][i, 0] == 6.0

def test_from_frames_rejects_missing_traces_or_columns():
    trials, traces, events = fake_layer()
    cut = {"keys": traces["keys"][1:], **{s: traces[s][1:] for s in te.SIGNAL_KEYS}}
    with pytest.raises(ValueError, match="without traces"):
        te.ExplorerData.from_frames(trials, cut, events)
    with pytest.raises(ValueError, match="missing columns"):
        te.ExplorerData.from_frames(trials.drop(columns="has_abdomen"), traces, events)

def test_tuck_class_precedence(data):
    f = te.facet_frame(data)
    assert [f.loc[data.row(k), "tuck"] for k in (K0, K1, K2, K3)] == [v for v, _ in te.TUCK_CLASSES]

def test_parse_filters_validates_field_names():
    got = te.parse_filters({"odor": ["a", "b"], "phase": ["testing"], "max_traces": ["5"]}, extra=("max_traces",))
    assert got == {"odor": {"a", "b"}, "phase": {"testing"}}
    assert te.parse_filters({"sens_set": ["pre", "post"]}) == {"sens_set": {"pre", "post"}}
    with pytest.raises(ValueError, match="unknown filter 'odour'"):
        te.parse_filters({"odour": ["a"]})

def test_filter_mask_ors_within_a_field_and_ands_across_fields(data):
    m = te.filter_mask(data, {"cohort": {"odor10sp"}, "group": {"trained"}})
    assert m.sum() == 15 and data.trials.loc[m, "fly_id"].nunique() == 5
    assert te.filter_mask(data, {"score": {"2", "3"}}).sum() == 12
    assert te.filter_mask(data, {"responded": {"unscored"}}).sum() == 6
    assert te.filter_mask(data, {"tuck": {"onset", "other"}}).sum() == 2
    assert te.filter_mask(data, {"flag": {"revisit"}}, notes={K1: {"flag": "revisit", "note": "", "updated": ""}}).sum() == 1
    assert te.filter_mask(data, {}).all()

def test_sensitivity_set_filter_uses_the_shared_selector(monkeypatch):           # user decision D1
    calls, real = [], cd.sensitivity_set_mask
    monkeypatch.setattr(cd, "sensitivity_set_mask", lambda tr, which, **kw: calls.append(which) or real(tr, which, **kw))
    d = te.ExplorerData.from_frames(*fake_layer())
    got = {w: te.filter_mask(d, {"sens_set": {w}}).tolist() for w in cd.SENSITIVITY_SETS}
    assert set(calls) >= set(cd.SENSITIVITY_SETS)               # the masks come from branch 0's selector
    for w in cd.SENSITIVITY_SETS:                                # every set keeps the Odor10sP testing trials
        assert got[w] == cd.contrast_set_mask(d.trials, w).tolist()
    assert te.filter_mask(d, {"sens_set": {"pre", "post"}}).all()
    assert [(f["value"], f["label"], f["n_trials"]) for f in te.facets(d)["sens_set"]] == [
        ("pre", cd.SENSITIVITY_SET_LABELS["pre"], 33), ("post", cd.SENSITIVITY_SET_LABELS["post"], 33),
        ("pooled", cd.SENSITIVITY_SET_LABELS["pooled"], 36)]
    with pytest.raises(ValueError, match="unknown Sensitivity set"):
        te.filter_mask(d, {"sens_set": {"naive"}})
    assert te.facets(te.ExplorerData.from_frames(*mini_layer({"A": [1.0]})))["sens_set"] == []   # no pre-test cohort
    assert te.CAVEAT_PRE_NAIVE == "starved, after training vs unstarved, naive"

def test_facets_list_values_labels_and_counts(data):
    f = te.facets(data)
    assert set(f) == set(te.FILTER_FIELDS)
    assert {x["value"]: x["n_trials"] for x in f["cohort"]} == {"odor10sp": 30, "sensitivity": 6}
    assert {x["value"]: x["label"] for x in f["cohort"]}["odor10sp"] == cd.COHORTS["odor10sp"].label
    assert {x["value"]: x["n_trials"] for x in f["responded"]} == {"yes": 12, "no": 18, "unscored": 6}

def test_list_payload_counts_trials_flies_cohorts_and_phases(data):
    p = te.list_payload(data, te.filter_mask(data, {"phase": {"testing"}}))
    assert (p["n_trials"], p["n_flies"]) == (33, 13)
    assert p["by_cohort"] == {"odor10sp": {"n_trials": 30, "n_flies": 10}, "sensitivity": {"n_trials": 3, "n_flies": 3}}
    assert p["by_phase"] == {"testing": {"n_trials": 33, "n_flies": 13}}
    assert p["sens_set"] == {"value": "post", "label": cd.SENSITIVITY_SET_LABELS["post"]}
    a = te.list_payload(data, np.ones(36, bool))                 # the pre / post split is always reported
    assert a["by_phase"] == {"pretest": {"n_trials": 3, "n_flies": 3}, "testing": {"n_trials": 33, "n_flies": 13}}
    assert a["sens_set"]["value"] == "pooled"
    assert te.list_payload(data, te.filter_mask(data, {"cohort": {"odor10sp"}}))["sens_set"] is None
    assert set(p["rows"][0]) == set(te.LIST_COLUMNS)

def test_trial_payload_shape_and_strict_json(data):
    p = te.json_safe(te.trial_payload(data, K0))
    json.dumps(p, allow_nan=False)
    assert p["time"] == {"t_start": -10.0, "dt": 0.025, "n": cd.N_FRAMES}
    assert set(p["signals"]) == set(te.SIGNAL_KEYS) and all(len(v) == cd.N_FRAMES for v in p["signals"].values())
    assert p["signals"]["per_eu"][0] == 0.0 and p["signals"]["per_eu"][500] is None
    assert [e["kind"] for e in p["events"]] == ["abd_move", "tuck"]
    assert p["odor"] == {"nominal_s": 10.0, "measured_s": 9.75}       # the band label's only use of odor_dur_s
    assert p["meta"]["tuck"] == "onset" and p["meta"]["abdomen_unusable"] is None
    assert p["motifs"] == [] and p["motif_lanes"] == []
    with pytest.raises(KeyError):
        te.trial_payload(data, "../../etc/passwd")

def test_trial_without_abdomen_sends_nulls(data):                              # Review Focus 3
    p = te.json_safe(te.trial_payload(data, KS_PRE))
    assert p["meta"]["has_abdomen"] is False and p["meta"]["abdomen_unusable"] == "abdomen clipped by the frame edge"
    assert all(v is None for k in ("abd_bend_rel", "abd_dist", "abd_speed") for v in p["signals"][k])
    json.dumps(p, allow_nan=False)

def test_group_payload_pools_trials_not_fly_means():
    d = te.ExplorerData.from_frames(*mini_layer({"A": [0.0], "B": [4.0, 4.0, 4.0]}))
    g = te.group_payload(d, np.ones(4, bool))
    per, abd = g["signals"]["per_eu"], g["signals"]["abd_speed"]
    assert per["stat"] == "mean" and per["summary"][0] == pytest.approx(3.0)       # mean of fly means would be 2.0
    assert abd["stat"] == "median" and abd["summary"][0] == pytest.approx(4.0)

def test_group_payload_bins_and_samples_traces_deterministically(data):
    m = te.filter_mask(data, {"cohort": {"odor10sp"}})
    g = te.group_payload(data, m, max_traces=5)
    assert len(g["t"]) == cd.N_FRAMES // te.GROUP_BIN and g["t"][0] == pytest.approx(-10 + 1.5 / cd.FPS)
    assert g["signals"]["per_eu"]["summary"][0] == pytest.approx(14.5)
    assert g["signals"]["abd_speed"]["summary"][0] == pytest.approx(29.0)
    assert len(g["keys_shown"]) == 5 and all(len(tr) == len(g["t"]) for tr in g["signals"]["per_eu"]["traces"])
    assert te.group_payload(data, m, max_traces=5)["keys_shown"] == g["keys_shown"]
    assert len(te.group_payload(data, m, max_traces=10_000)["keys_shown"]) == 30

def test_group_payload_counts_flies_per_signal_and_marks_underpowered(data):   # Review Focus 4
    g = te.group_payload(data, te.filter_mask(data, {"cohort": {"sensitivity"}}))
    assert (g["n_trials"], g["n_flies"], g["underpowered"]) == (6, 3, True)
    assert (g["signals"]["abd_speed"]["n_trials"], g["signals"]["abd_speed"]["n_flies"]) == (3, 3)
    assert g["signals"]["per_eu"]["underpowered"] is True

def test_group_payload_reports_mixed_cohorts_phases_and_nominal_durations(data):   # Review Focus 4
    g = te.group_payload(data, np.ones(36, bool))
    assert g["underpowered"] is False
    assert g["by_cohort"] == {"odor10sp": {"n_trials": 30, "n_flies": 10}, "sensitivity": {"n_trials": 6, "n_flies": 3}}
    assert g["by_phase"] == {"pretest": {"n_trials": 3, "n_flies": 3}, "testing": {"n_trials": 33, "n_flies": 13}}
    assert g["sens_set"] == {"value": "pooled", "label": cd.SENSITIVITY_SET_LABELS["pooled"]}
    # measured durations are 9.75 / 10.1 s and 29.4 / 30.2 s; grouping uses each cohort's nominal odor_s
    assert g["odor_durations"] == [{"s": 10.0, "n_trials": 30}, {"s": 30.0, "n_trials": 6}]
    mixed = te.CAVEAT_MIXED.format(labels=f"{cd.COHORTS['odor10sp'].label}, {cd.COHORTS['sensitivity'].label}")
    assert g["caveats"] == [mixed, te.CAVEAT_PRE_NAIVE]
    assert te.group_payload(data, te.filter_mask(data, {"phase": {"testing"}}))["caveats"] == [mixed]
    one = te.group_payload(data, te.filter_mask(data, {"cohort": {"odor10sp"}}))
    assert one["odor_durations"] == [{"s": 10.0, "n_trials": 30}] and one["caveats"] == [] and one["sens_set"] is None

def test_motif_overlay_is_optional_and_validated(tmp_path):
    p = tmp_path / "m.csv"
    pd.DataFrame(dict(trial_key=[K0, K0, K2], start_s=[1.0, 0.0, 0.0], end_s=[2.0, 0.5, 1.0],
                      motif=[1, 3, 10])).to_csv(p, index=False)
    d = te.ExplorerData.from_frames(*fake_layer(), motifs=te.load_motifs(p))
    assert te.trial_payload(d, K0)["motifs"] == [{"start_s": 0.0, "end_s": 0.5, "motif": "3", "name": "3"},
                                                {"start_s": 1.0, "end_s": 2.0, "motif": "1", "name": "1"}]
    assert te.trial_payload(d, K1)["motifs"] == []
    assert te.trial_payload(d, K1)["motif_lanes"] == [{"motif": m, "name": m} for m in ("1", "3", "10")]   # fixed lanes
    assert te.load_motifs(None) is None and te.load_motifs(tmp_path / "missing.csv") is None
    bad = tmp_path / "bad.csv"; pd.DataFrame(dict(trial_key=[K0], motif=[1])).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="start_s"):
        te.load_motifs(bad)

def test_json_safe_turns_nan_inf_na_and_numpy_into_json():
    obj = {"a": np.float32("nan"), "b": np.int64(3), "c": [np.inf, 1.5], "d": pd.NA, "e": np.bool_(True),
           "f": pd.Timestamp("2026-12-01"), "g": np.array([1.0, np.nan])}
    assert te.json_safe(obj) == {"a": None, "b": 3, "c": [None, 1.5], "d": None, "e": True,
                                 "f": "2026-12-01T00:00:00", "g": [1.0, None]}

def test_load_motifs_maps_p_runs_schema_with_names(tmp_path):       # coordinator ruling R1
    runs = pd.DataFrame(dict(trial_key=[K0, K0], cohort="odor10sp", motif=[3, 1], start=[0, 40], stop=[20, 80],
                             onset_s=[-10.0, 0.5], dur_s=[0.5, 1.0]))
    rp, npth = tmp_path / "P_runs.parquet", tmp_path / "P_motifs.csv"
    runs.to_parquet(rp)
    pd.DataFrame(dict(motif=[1, 3], name=["flat · still", "raised · fast"])).to_csv(npth, index=False)
    m = te.load_motifs(rp, names_path=npth)
    assert m[["trial_key", "start_s", "end_s", "motif", "name"]].to_dict("records") == [
        dict(trial_key=K0, start_s=-10.0, end_s=-9.5, motif="3", name="raised · fast"),
        dict(trial_key=K0, start_s=0.5, end_s=1.5, motif="1", name="flat · still")]
    d = te.ExplorerData.from_frames(*fake_layer(), motifs=m)
    assert te.trial_payload(d, K0)["motif_lanes"] == [{"motif": "1", "name": "flat · still"},
                                                     {"motif": "3", "name": "raised · fast"}]
    assert te.load_motifs(rp, names_path=tmp_path / "gone.csv")["name"].tolist() == ["3", "1"]   # names optional

