import json
import re
import urllib.parse
import numpy as np, pandas as pd, pytest
from per_analysis import coupling_data as cd, trial_explorer as te
from _explorer_fixtures import K0, K1, K2, K3, KS_PRE, fake_layer, fake_raw_tree, mini_layer, write_tiny_mp4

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

def test_labels_and_caveats_the_page_shows_carry_no_month_tag(data):       # Fix1212: "(Dec)" / "(Nov)" were false
    month = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b")   # batch folders are lowercase
    f = te.facets(data)
    assert {x["value"]: x["label"] for x in f["cohort"]} == {"odor10sp": "Starved · Odor10sP",
                                                             "sensitivity": "Unstarved · Sensitivity"}
    every = np.ones(len(data.trials), bool)
    shown = [x["label"] for items in f.values() for x in items]
    for p in (te.list_payload(data, every), te.group_payload(data, every)):
        shown += [p["sens_set"]["label"], *p.get("caveats", [])]
    assert len(shown) > 10 and not [s for s in shown if month.search(str(s))]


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



# --- Task 3: video lookup, sync, crop -----------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return write_tiny_mp4(tmp_path_factory.mktemp("v") / "tiny.mp4")

def test_video_info_reads_size_and_container_rate(tiny):
    assert te.video_info(tiny) == {"width": 64, "height": 48, "video_fps": pytest.approx(40.0), "n_frames": 40}

def test_video_info_is_none_for_unreadable_or_missing_files(tmp_path):
    bad = tmp_path / "bad.mp4"; bad.write_bytes(b"not a video")
    assert te.video_info(bad) is None and te.video_info(tmp_path / "none.mp4") is None

def test_find_video_matches_phase_and_number_exactly(tmp_path):
    d = tmp_path / "DS" / "b_rig_2"; d.mkdir(parents=True)
    names = ("output_b_testing_1_IsoamylAcetate-1_20261201_115222.mp4", "output_b_testing_10_LightOnly_20261201_123454.mp4",
             "output_b_pretest_1_Citral-1_20261008_130959.mp4")
    for n in names:
        (d / n).write_bytes(b"x")
    assert te.find_video("DS", "b_rig_2", "testing", 1, roots=(tmp_path,)) == (d / names[0], 1)
    assert te.find_video("DS", "b_rig_2", "testing", 10, roots=(tmp_path,))[0] == d / names[1]
    assert te.find_video("DS", "b_rig_2", "pretest", 1, roots=(tmp_path,))[0] == d / names[2]
    assert te.find_video("DS", "b_rig_2", "testing", 2, roots=(tmp_path,)) == (None, 0)
    assert te.find_video("DS", "b_rig_2", "testing", 1, roots=(tmp_path / "missing",)) == (None, 0)

def test_find_video_takes_the_first_sorted_hit_in_the_first_root(tmp_path):         # ruling R2
    a, b = tmp_path / "r1" / "DS" / "b", tmp_path / "r2" / "DS" / "b"
    a.mkdir(parents=True); b.mkdir(parents=True)
    (a / "output_b_testing_1_X-1_20261201_110000.mp4").write_bytes(b"x" * 100)
    (a / "output_b_testing_1_X-1_20261201_120000.mp4").write_bytes(b"x" * 5000)
    (b / "output_b_testing_1_X-1_20261201_090000.mp4").write_bytes(b"x" * 9000)
    path, n = te.find_video("DS", "b", "testing", 1, roots=(tmp_path / "r1", tmp_path / "r2"))
    assert path.name.endswith("110000.mp4") and n == 2          # sorted-first, not the largest; r2 never consulted

def test_find_video_equals_tuck_review_video_for(tmp_path, monkeypatch):            # ruling R2, behaviour not source
    from per_analysis import config, tuck_review
    d = tmp_path / "DS" / "b"; d.mkdir(parents=True)
    (d / "output_b_testing_1_X-1_20261201_100000.mp4").write_bytes(b"x" * 10)        # sorted first, smallest
    (d / "output_b_testing_1_X-1_20261201_150000.mp4").write_bytes(b"x" * 9000)      # largest
    monkeypatch.setattr(config, "RAW_ROOTS", (tmp_path,))
    monkeypatch.setattr(te, "RAW_ROOTS", (tmp_path,))
    te._listing.cache_clear()
    for roots in (None, (tmp_path,)):
        got, n = te.find_video("DS", "b", "testing", 1, roots=roots)
        assert got == tuck_review._video_for("DS", "b", "testing", 1) and got.name.endswith("100000.mp4") and n == 2
    assert te.find_video("DS", "b", "testing", 2) == (None, 0)

def test_sync_params_use_the_video_container_rate():                               # Review Focus 1
    s = te.sync_params(odor_on_s=29.425, fps=40.0, video_fps=39.052531)            # rig-3 container rate
    assert s["onset_frame"] == 1177 and s["approximate"] is False
    assert s["t0"] == pytest.approx(1177.5 / 39.052531) and s["rate"] == pytest.approx(40.0 / 39.052531)
    assert s["t0"] + 10 * s["rate"] == pytest.approx(1577.5 / 39.052531)           # plot +10 s = frame 1577
    assert te.sync_params(30.0, 40.0, None) == {"onset_frame": 1200, "t0": pytest.approx(1200.5 / 40.0),
                                                "rate": 1.0, "approximate": True}
    assert te.naive_drift_s(1177, 40.0, 39.052531) == pytest.approx(2577 * (1 / 39.052531 - 1 / 40.0))   # 1.56 s

def test_crop_box_frames_head_and_abdomen_with_padding():
    pts = [(760.4, 203.1), (761.0, 244.6), (531.6, 236.2), (469.0, 298.8)]      # eye, proboscis, abdomen, tip (real fly)
    assert te.crop_box(pts, 1080, 1080, pad=60, min_side=300) == {"x0": 409, "y0": 45, "side": 412}
    assert te.crop_box([(10.0, 10.0)], 1080, 1080) == {"x0": 0, "y0": 0, "side": 300}
    assert te.crop_box([(32.0, 24.0)], 64, 48) == {"x0": 8, "y0": 0, "side": 48}
    assert te.crop_box([(np.nan, np.nan)], 1080, 1080) is None

def test_fly_points_reads_production_eye_tip_and_matched_abdomen(tmp_path):
    raw, abd = tmp_path / "raw", tmp_path / "abd"
    fake_raw_tree(raw, abd, [K0])
    args = ("IAA-Odor10sP-Control-24-1", "december_02_batch_1", "testing", 1, "1")
    assert te.fly_points(*args, raw_roots=(raw,), abdomen_root=abd) == [(40.0, 20.0), (41.0, 30.0), (20.0, 22.0), (10.0, 30.0)]
    assert te.fly_points(*args, raw_roots=(raw,), abdomen_root=tmp_path / "none") == [(40.0, 20.0), (41.0, 30.0)]
    assert te.fly_points("X", "y", "testing", 1, "1", raw_roots=(raw,), abdomen_root=abd) == []

def test_video_block_reports_ready_missing_and_unreadable(tmp_path, tiny):        # Review Focus 1
    raw, abd = tmp_path / "raw", tmp_path / "abd"
    fake_raw_tree(raw, abd, [K0], video=tiny); fake_raw_tree(raw, abd, [K1], garbage=True)
    d = te.ExplorerData.from_frames(*fake_layer(), raw_roots=(raw,), abdomen_root=abd)
    ok = te.video_block(d, K0)
    assert ok["available"] is True and ok["url"] == "/video?key=" + urllib.parse.quote(K0, safe="")
    assert (ok["width"], ok["height"], ok["n_candidates"]) == (64, 48, 1) and ok["file"].endswith(".mp4")
    assert ok["sync"] == te.sync_params(29.425, 40.0, ok["video_fps"])
    c = ok["crop"]
    assert 0 <= c["x0"] and c["x0"] + c["side"] <= 64 and 0 <= c["y0"] and c["y0"] + c["side"] <= 48
    bad = te.video_block(d, K1)
    assert bad["available"] is False and "unreadable" in bad["reason"]
    none = te.video_block(d, K2)       # K3 is fly 2 of the same trial as K0, so it shares the video
    assert none["available"] is False and "no video" in none["reason"]
