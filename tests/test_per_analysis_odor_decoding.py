"""Q (odor decoding): trial sets, odor order, features, folds, models, nulls and the CLI on a synthetic layer."""
import json
import zlib

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import odor_decoding as od

PANEL = ["isoamylacetate-1", "hexanol-0.1", "3-octonol-0.1", "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1",
         "linalool-1", "paraffinoil-100"]
_W = np.random.default_rng(123).normal(size=(8, 7))          # planted odor -> signal response, fixed
_OTHERS7 = [o for o in PANEL if o != "paraffinoil-100"]
_SENS_DS = ["IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1", "3Oct-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"]
_JULY_ODORS = ["isoamylacetate-1", "hexanol-0.1", "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1", "linalool-1"]


def _cell_z(cell, n_sig=7, n_bins=20):
    return np.random.default_rng(zlib.crc32(cell.encode())).normal(size=(n_sig, n_bins))


def fake_layer(n_o10=12, n_sens=12, *, n_3oct=0, flies_per_batch=3, planted=0.0, planted_in="abdomen",
               habituation=0.0, drift=0.0, batch_signature=0.0, traces=True, seed=0):
    """Shaped like cd.load_trials() / cd.load_traces(); batch-mates share one odor order (Facts)."""
    rng = np.random.default_rng(seed)
    orders = {}

    def order(dataset, batch, phase, make):
        key = (dataset, batch, phase)
        if key not in orders:
            orders[key] = make()
        return orders[key]

    rows = []
    specs = [("odor10sp", n_o10, ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"], "december_{:02d}_batch_1", 1),
             ("sensitivity", n_sens, _SENS_DS, "november_{:02d}_batch_1", 10),
             ("3oct_july", n_3oct, ["3Oct-Training-24-0.1", "3Oct-Control-24-0.1"], "july_{:02d}_batch_1", 20)]
    for cohort, n, datasets, bfmt, b0 in specs:
        for i in range(n):
            dataset = datasets[i % len(datasets)]
            j = i // len(datasets)
            b, k = j // flies_per_batch, 1 + j % flies_per_batch
            batch = bfmt.format(b0 + b)
            fly_id = f"{dataset}/{batch}/fly{k}"
            if cohort == "odor10sp":
                phases = {"testing": order(dataset, batch, "testing", lambda: ["isoamylacetate-1"] + list(rng.permutation(
                    [o for o in PANEL if o != "isoamylacetate-1"])) + ["isoamylacetate-1"])}
                dur = 10
            elif cohort == "sensitivity":
                par = dataset != "IAA-Sensitivity-1-1"
                phases = {}
                for ph in ("pretest", "testing"):
                    o7 = order(dataset, batch, ph, lambda: list(rng.permutation(_OTHERS7)))
                    phases[ph] = (["paraffinoil-100"] + o7 if ph == "pretest" else o7 + ["paraffinoil-100"]) if par else o7
                dur = 30
            else:
                phases = {"testing": order(dataset, batch, "testing", lambda: ["3-octonol-0.1"] + list(
                    rng.permutation(_JULY_ODORS)) + ["3-octonol-0.1"])}
                dur = 30
            n_pre = len(phases.get("pretest", []))
            for ph, odors in phases.items():
                for tn, odor in enumerate(odors, 1):
                    pos = tn if ph == "pretest" else n_pre + 6 + tn
                    grp = ("trained" if "Training" in dataset else "control") if cohort != "sensitivity" else "unstarved"
                    rows.append(dict(trial_key=f"{fly_id}/{ph}_{tn}", cohort=cohort, dataset=dataset, batch=batch,
                                     fly_number=k, fly_id=fly_id, rig=1 + b % 3, phase=ph, trial_num=tn, trial_pos=pos,
                                     odor=odor, odor_label=cd.ODOR_LABELS[odor], rest_per_eu=1.5 + drift * pos,
                                     has_abdomen=True, abdomen_unusable=pd.NA, group=grp,
                                     starved=cohort != "sensitivity", glue="new", odor_dur_s=dur))
    trials = pd.DataFrame(rows).reset_index(drop=True)
    if not traces:
        return trials, {}
    n = len(trials)
    t = (np.arange(cd.N_FRAMES) - cd.ONSET_FRAME) / cd.FPS
    sigs = od.LOAD_SIGNALS
    tr = {"keys": trials["trial_key"].to_numpy(), "t": t}
    for s in sigs:
        tr[s] = rng.normal(size=(n, cd.N_FRAMES)).astype("float32")
    tr["abd_bend"] = (tr["abd_bend_rel"] + 20.0).astype("float32")
    pos = trials["trial_pos"].to_numpy(float)
    if drift:
        ramp = ((t + 10) / 45)[None, :]
        for s in sigs:
            tr[s] += (drift * pos[:, None] * ramp).astype("float32")
    win = (t >= 0.5) & (t < 3.0)
    if habituation:
        h = habituation * (1 - (pos - 1) / 15)
        for s in sigs:
            tr[s][:, win] += h[:, None].astype("float32")
    if planted:
        oi = np.array([PANEL.index(o) for o in trials["odor"]])
        fam = od.FAMILIES[planted_in]
        for si, s in enumerate(od.FAMILIES["both"]):
            if s in fam:
                tr[s][:, win] += (planted * _W[oi, si])[:, None].astype("float32")
    if batch_signature:
        cells = (trials["dataset"] + "|" + trials["batch"] + "|" + trials["phase"] + "|" + trials["trial_num"].astype(str))
        zc = {c: _cell_z(c) for c in cells.unique()}
        for si, s in enumerate(od.FAMILIES["both"]):
            add = np.stack([np.repeat(zc[c][si], 20) for c in cells]) * batch_signature     # (n, 400)
            tr[s][:, cd.ONSET_FRAME:cd.ONSET_FRAME + 400] += add.astype("float32")
    return trials, tr


def flies_xy(n_flies=60, n_classes=8, p=40, *, signal=0.0, cols=slice(None), iaa_twice=0, seed=0):
    rng = np.random.default_rng(seed)
    y, g = [], []
    for i in range(n_flies):
        ys = list(rng.permutation(n_classes))
        if i < iaa_twice:
            ys.append(0)
        y += ys
        g += [f"fly{i:03d}"] * len(ys)
    y = np.array(y)
    X = rng.normal(size=(len(y), p))
    if signal > 0:
        M = np.random.default_rng(99).normal(size=(n_classes, p))
        X[:, cols] += signal * M[y][:, cols]
    return X, y, np.array(g)


def test_select_keeps_both_iaa_trials_and_only_the_decoded_cohorts():
    trials, _ = fake_layer(n_o10=4, n_sens=4, n_3oct=3, traces=False)
    starve = trials.head(3).assign(cohort="iaa_starve_series", trial_key=lambda d: "s/" + d["trial_key"])
    trials = pd.concat([trials, starve], ignore_index=True)
    classes = od.class_order(trials.loc[trials["cohort"].isin(od.TRAIN_COHORTS), "odor"], PANEL)
    sel, drops = od.select_decoding_trials(trials, np.ones(len(trials), bool), classes)
    assert classes == PANEL and set(sel["cohort"]) == {"odor10sp", "sensitivity"}
    iaa = sel[sel["cohort"].eq("odor10sp") & sel["odor"].eq("isoamylacetate-1")]
    assert (iaa.groupby("fly_id").size() == 2).all()
    assert sel["y"].tolist() == [classes.index(o) for o in sel["odor"]]
    assert (trials.loc[sel["row"], "trial_key"].to_numpy() == sel["trial_key"].to_numpy()).all()
    d = drops.set_index(["cohort", "reason"])["n_trials"]
    assert d[("3oct_july", "cohort not decoded")] == 3 * 8 and d[("iaa_starve_series", "cohort not decoded")] == 3


def test_select_drops_trials_without_enough_tracking_and_counts_why():                 # Review Focus 4
    trials, _ = fake_layer(n_o10=3, n_sens=3, traces=False)
    ok = np.ones(len(trials), bool)
    ok[:3] = False
    gone = trials["fly_id"].eq(trials["fly_id"].iloc[-1]).to_numpy()   # a fly without usable abdomen (F4)
    trials.loc[gone, "abdomen_unusable"] = "abdomen clipped by the frame edge"
    ok[gone] = False
    sel, drops = od.select_decoding_trials(trials, ok, PANEL)
    assert len(sel) == len(trials) - 3 - gone.sum() and 0 not in set(sel["row"])
    d = drops.set_index(["cohort", "reason"])
    assert d.loc[("odor10sp", "tracking < 50 % finite"), "n_trials"] == 3
    assert d.loc[("odor10sp", "tracking < 50 % finite"), "n_flies"] == 1
    assert d.loc[("sensitivity", "abdomen unusable"), "n_flies"] == 1


def test_decodable_mask_needs_half_finite_in_both_windows_for_every_signal():
    _, tr = fake_layer(n_o10=1, n_sens=0)                    # 9 trials
    tr["per_eu"][0, 0:240] = np.nan                          # pre window 40 % finite -> out
    tr["tip_dv"][1, 400:700] = np.nan                        # evoked window 37.5 % finite -> out
    tr["abd_speed"][2, 0:150] = np.nan                       # pre window 62.5 % finite -> kept
    tr["abd_bend"][3, :] = np.nan                            # not a decoding signal -> kept
    assert od.decodable_mask(tr).tolist() == [False, False, True, True] + [True] * 5


def test_class_order_and_shared_classes():
    assert PANEL == list(cd.ODOR_LABELS)                     # the panel is branch 0's odor list
    assert od.class_order(["linalool-1", "mystery-1", "isoamylacetate-1", "mystery-1"], PANEL) == \
        ["isoamylacetate-1", "linalool-1", "mystery-1"]
    assert od.shared_classes(PANEL, ["3-octonol-0.1", "isoamylacetate-1", "mystery-1"], PANEL) == \
        ["isoamylacetate-1", "3-octonol-0.1"]


def test_fixed_positions_finds_the_protocol_order():
    trials, _ = fake_layer(n_o10=40, n_sens=40, n_3oct=16, traces=False)
    fx = od.fixed_positions(trials).set_index(["dataset", "phase", "odor"])["positions"]
    assert fx[("IAA-Odor10sP-Training-24-1", "testing", "isoamylacetate-1")] == "1,9"
    assert fx[("Paraffin-Sensitivity-1-100", "pretest", "paraffinoil-100")] == "1"
    assert fx[("Paraffin-Sensitivity-1-100", "testing", "paraffinoil-100")] == "8"
    assert fx[("3Oct-Training-24-0.1", "testing", "3-octonol-0.1")] == "1,8"
    assert ("IAA-Odor10sP-Training-24-1", "testing", "citral-1") not in fx.index


def test_odor_order_table_counts_trials_and_flies_per_position():
    trials, _ = fake_layer(n_o10=4, n_sens=0, traces=False)
    t = od.odor_order_table(trials)
    first = t[t["trial_num"].eq(1)]
    assert set(first["odor"]) == {"isoamylacetate-1"} and first["n_flies"].sum() == 4
    assert t["n_trials"].sum() == len(trials)


def test_meets_floor_needs_8_flies_and_20_trials():
    assert od.meets_floor(20, 8) and not od.meets_floor(19, 8) and not od.meets_floor(200, 7)


def test_fake_layer_gives_batch_mates_one_order_and_session_positions():              # Facts
    trials, _ = fake_layer(n_o10=12, n_sens=24, n_3oct=6, traces=False)
    assert trials.groupby(["dataset", "batch", "phase", "trial_num"])["odor"].nunique().max() == 1
    assert trials.groupby(["dataset", "batch"])["fly_id"].nunique().eq(3).all()
    o10 = trials[trials["cohort"].eq("odor10sp")]
    assert o10.groupby("fly_id")["trial_pos"].apply(list).map(lambda p: p == list(range(7, 16))).all()
    par = trials[trials["dataset"].eq("Paraffin-Sensitivity-1-100") & trials["phase"].eq("testing")]
    assert par["trial_pos"].min() == 8 + 6 + 1


def test_decoding_set_mask_is_the_shared_selector_without_3oct():                      # D1
    trials, _ = fake_layer(n_o10=2, n_sens=4, n_3oct=2, traces=False)
    for s in cd.SENSITIVITY_SETS:
        want = cd.contrast_set_mask(trials, s) & trials["cohort"].isin(od.TRAIN_COHORTS)
        assert od.decoding_set_mask(trials, s).tolist() == want.tolist()
    sens = trials["cohort"].eq("sensitivity").to_numpy()
    assert set(trials.loc[od.decoding_set_mask(trials, "pre") & sens, "phase"]) == {"pretest"}
    assert not od.decoding_set_mask(trials, "pooled")[trials["cohort"].eq("3oct_july").to_numpy()].any()


def test_select_restricted_to_a_set_counts_the_phase_drops():                          # D1
    trials, _ = fake_layer(n_o10=4, n_sens=8, traces=False)
    ok = np.ones(len(trials), bool)
    pooled, _ = od.select_decoding_trials(trials, ok, PANEL, in_set=od.decoding_set_mask(trials, "pooled"))
    post, drops = od.select_decoding_trials(trials, ok, PANEL, in_set=od.decoding_set_mask(trials, "post"))
    assert not (post["cohort"].eq("sensitivity") & post["phase"].eq("pretest")).any()
    o10 = lambda d: d.loc[d["cohort"].eq("odor10sp"), "trial_key"].tolist()
    assert o10(post) == o10(pooled) == o10(trials)          # the starved side is the same in every set
    n_pre = int((trials["cohort"].eq("sensitivity") & trials["phase"].eq("pretest")).sum())
    assert drops.set_index(["cohort", "reason"]).loc[("sensitivity", "phase not in set"), "n_trials"] == n_pre


# ---- Task 2: feature matrices -------------------------------------------------------------------------

def test_frames_maps_seconds_to_onset_aligned_frames():
    assert od.frames((-2.0, 10.0)) == slice(320, 800) and od.frames((-10.0, 0.0)) == slice(0, 400)


def test_binned_subtracts_the_trial_median_of_the_2s_before_onset_then_averages_half_seconds():
    A = np.full((2, 1800), 5.0); A[:, 400:] = 7.0; A[1, 400:420] = np.nan
    B = od.binned(A, od.EVOKED_WIN)
    assert B.shape == (2, 24) and B[0].tolist() == [0.0] * 4 + [2.0] * 20
    assert np.isnan(B[1, 4]) and B[1, 5] == 2.0
    assert od.binned(A, od.EVOKED_WIN, baseline=None)[0, 0] == 5.0


def test_feature_matrix_concatenates_signals_with_named_columns():
    _, tr = fake_layer(n_o10=1, n_sens=0)
    X, names = od.feature_matrix(tr, od.PER_SIGNALS)
    assert X.shape == (9, 48) and names[0] == "per_eu@-2.0s" and names[-1] == "per_speed@+9.5s"


def test_evoked_features_ignore_frames_outside_their_window():
    _, tr = fake_layer(n_o10=1, n_sens=0)
    X0, _ = od.feature_matrix(tr, od.FAMILIES["both"])
    for k in od.LOAD_SIGNALS:
        tr[k][:, :320] += 50.0; tr[k][:, 800:] -= 50.0
    np.testing.assert_array_equal(X0, od.feature_matrix(tr, od.FAMILIES["both"])[0])


def test_pre_odor_matrix_is_blind_to_everything_after_onset():
    trials, tr = fake_layer(n_o10=1, n_sens=0)
    tr["abd_bend"] = tr["abd_bend_rel"] + 12.5
    X0, names = od.pre_odor_matrix(tr, trials, od.FAMILIES["both"])
    for k in od.LOAD_SIGNALS:
        tr[k][:, 400:] = 99.0
    np.testing.assert_array_equal(X0, od.pre_odor_matrix(tr, trials, od.FAMILIES["both"])[0])
    assert X0.shape == (9, 7 * 20 + 2) and names[-2:] == ["rest_per_eu", "rest_bend_deg"]
    np.testing.assert_allclose(X0[:, -1], 12.5, atol=1e-4)
    np.testing.assert_allclose(X0[:, -2], trials["rest_per_eu"], atol=1e-6)
    assert od.pre_odor_matrix(tr, trials, od.PER_SIGNALS)[1][-1] == "rest_per_eu"


def test_summary_matrix_peak_latency_area_known_answer():
    _, tr = fake_layer(n_o10=1, n_sens=0)
    for k in od.LOAD_SIGNALS:
        tr[k][:] = 0.0
    tr["per_eu"][0, 420:460] = 2.0                           # +0.5..+1.5 s
    tr["per_eu"][0, 520:560] = -1.0                          # +3.0..+4.0 s
    X, names = od.summary_matrix(tr, ("per_eu",))
    v = dict(zip(names, X[0]))
    assert len(names) == 12 and v["per_eu|0-2s|peak_pos"] == 2.0 and v["per_eu|0-2s|peak_neg"] == 0.0
    assert v["per_eu|0-2s|latency_s"] == pytest.approx(0.55) and v["per_eu|0-2s|area"] == pytest.approx(2.0)
    assert v["per_eu|2-5s|peak_neg"] == -1.0 and v["per_eu|2-5s|area"] == pytest.approx(-1.0)
    assert v["per_eu|2-5s|latency_s"] == pytest.approx(3.05)


def test_summary_matrix_all_nan_window_is_nan():
    _, tr = fake_layer(n_o10=1, n_sens=0)
    tr["per_eu"][0, 400:] = np.nan
    X, names = od.summary_matrix(tr, ("per_eu",))
    assert np.isnan(X[0]).all() and np.isfinite(X[1]).all()


def test_position_values_and_onehot():
    trials, _ = fake_layer(n_o10=2, n_sens=0, traces=False)
    X, names = od.onehot_matrix(od.position_values(trials))
    assert X.shape == (18, 18) and set(X.sum(axis=1)) == {1.0}         # 2 datasets x 9 trial numbers
    assert "IAA-Odor10sP-Training-24-1|testing|1" in names
    assert od.onehot_matrix(od.position_values(trials, by="session"))[0].shape == (18, 9)   # positions 7-15
    bt = od.position_values(trials, by="batch_trial")
    assert bt[0] == "IAA-Odor10sP-Training-24-1|december_01_batch_1|testing|1" and len(set(bt)) == 18
    assert od.batch_values(trials)[0] == "IAA-Odor10sP-Training-24-1/december_01_batch_1"


def test_time_windows_and_column_selection():
    w = od.tr_windows()
    assert len(w) == 29 and w[0] == (-5.0, -4.0) and w[-1] == (9.0, 10.0)
    _, tr = fake_layer(n_o10=1, n_sens=0)
    X, names = od.feature_matrix(tr, od.FAMILIES["both"], od.TR_RANGE, baseline=None)
    assert X.shape == (9, 7 * 30)
    assert [names[i] for i in od.select_columns(names, ("per_eu",), (0.0, 1.0))] == ["per_eu@+0.0s", "per_eu@+0.5s"]


def test_balanced_accuracy_matches_sklearn_with_duplicates_and_a_missing_class():
    import warnings
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(3)
    y, pred = rng.integers(0, 7, 300), rng.integers(0, 8, 300)      # class 7 never true
    idx = rng.integers(0, 300, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = balanced_accuracy_score(y[idx], pred[idx])
    assert od.balanced_accuracy(y[idx], pred[idx], 8) == pytest.approx(want)


def test_recall_and_confusion():
    r = od.recall_per_class(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    assert r[0] == 0.5 and r[1] == 1.0 and np.isnan(r[2])
    assert od.confusion_counts(np.array([0, 0, 1]), np.array([1, 1, 1]), 2).tolist() == [[0, 2], [0, 1]]


def test_pairwise_auc_is_one_for_perfect_separation_and_half_for_ties():
    y = np.array([0, 0, 1, 1, 2]); P = np.full((5, 3), 1 / 3)
    assert np.allclose(od.pairwise_auc(y, P, 3)[np.triu_indices(3, 1)], 0.5)
    P[:2] = [0.8, 0.1, 0.1]; P[2:4] = [0.1, 0.8, 0.1]
    A = od.pairwise_auc(y, P, 3)
    assert A[0, 1] == A[1, 0] == 1.0 and np.isnan(A[0, 0])


def test_decoder_metrics_average_over_repeats_and_report_subsets():
    y = np.array([0, 1, 0, 1]); P = np.zeros((2, 4, 2))
    P[0, [0, 2], 0] = 1; P[0, [1, 3], 1] = 1                     # repeat 0: all correct
    P[1, :, 0] = 1                                               # repeat 1: always class 0
    m = od.decoder_metrics(y, P, 2, subsets={"first_two": np.array([1, 1, 0, 0], bool)})
    assert m["ba"] == pytest.approx(0.75) and m["ba_first_two"] == pytest.approx(0.75)
    assert m["confusion"].tolist() == [[4, 0], [2, 2]] and m["recall"].tolist() == [1.0, 0.5]


# ---- Task 4: folds, models, out-of-fold probabilities --------------------------------------------------
def test_make_folds_groups_flies_and_tests_every_trial_once_per_repeat():
    X, y, g = flies_xy(n_flies=40, iaa_twice=10)   # sklearn 1.4.2 repeats identically on perfectly balanced flies
    F = od.make_folds(y, g, n_repeats=3)
    assert F.shape == (3, len(y)) and F.min() == 0 and F.max() == 4
    od.assert_grouped(F, g)
    assert not np.array_equal(F[0], F[1])
    np.testing.assert_array_equal(F, od.make_folds(y, g, n_repeats=3))


def test_assert_grouped_rejects_a_fly_split_across_folds():
    X, y, g = flies_xy(n_flies=10)
    F = od.make_folds(y, g, n_repeats=1)
    F[0, 0] = (F[0, 0] + 1) % 5
    with pytest.raises(AssertionError, match="fly"):
        od.assert_grouped(F, g)


def test_folds_are_unchanged_by_a_within_fly_permutation():      # one fold set serves the null
    X, y, g = flies_xy(n_flies=40, iaa_twice=10)
    yp, rng = y.copy(), np.random.default_rng(1)
    for f in np.unique(g):
        yp[g == f] = rng.permutation(yp[g == f])
    np.testing.assert_array_equal(od.make_folds(y, g), od.make_folds(yp, g))


def test_folds_are_asserted_identical_across_feature_sets():    # spec 14 acceptance
    od.assert_same_folds({"per": "h1", "both": "h1"})
    with pytest.raises(AssertionError, match="abdomen"):
        od.assert_same_folds({"per": "h1", "abdomen": "h2"})


def test_array_hash_tells_arrays_apart():
    a = np.arange(6, dtype=np.int16)
    assert od.array_hash(a) == od.array_hash(a.copy())
    assert od.array_hash(a) != od.array_hash(a.astype(np.int32))
    assert od.array_hash(a) != od.array_hash(a.reshape(2, 3))
    assert od.array_hash(a) != od.array_hash(a[::-1].copy())


def test_batch_folds_hold_out_whole_batches():
    F = od.batch_folds(np.array(["b1", "b1", "b2", "b3", "b3", "b4"]), n_splits=2)
    assert F.shape == (1, 6) and len(set(F[0])) == 2 and F[0, 0] == F[0, 1] and F[0, 3] == F[0, 4]


def test_random_features_give_chance_balanced_accuracy():       # spec 14 acceptance
    X, y, g = flies_xy(n_flies=100, p=40, iaa_twice=30, seed=7)
    P = od.oof_proba(X, y, od.make_folds(y, g), "logistic", n_classes=8)
    assert P.shape == (10, len(y), 8)
    assert abs(od.decoder_metrics(y, P, 8)["ba"] - 1 / 8) <= 0.03


def test_planted_class_signal_is_recovered():                   # spec 14 acceptance
    X, y, g = flies_xy(n_flies=60, p=40, signal=1.0, cols=slice(20, 40), seed=2)
    F = od.make_folds(y, g)
    m = od.decoder_metrics(y, od.oof_proba(X, y, F, "logistic", n_classes=8), 8)
    assert m["ba"] >= 0.6 and np.nanmin(m["recall"]) > 0.3
    m0 = od.decoder_metrics(y, od.oof_proba(X[:, :20], y, F, "logistic", n_classes=8), 8)
    assert abs(m0["ba"] - 1 / 8) <= 0.05                        # the signal-free half


def test_xgboost_returns_normalised_probabilities():
    X, y, g = flies_xy(n_flies=30, p=10, signal=1.0)
    P = od.oof_proba(X, y, od.make_folds(y, g, n_repeats=1), "xgboost", n_classes=8)
    assert P.shape == (1, len(y), 8) and np.allclose(P.sum(axis=2), 1, atol=1e-5)


def test_oof_probabilities_stay_aligned_when_a_class_is_missing_from_a_training_fold():   # Review Focus 2
    X, y, g = flies_xy(n_flies=30, p=10, signal=1.0)
    y = y.copy()
    y[(g != g[0]) & (y == 7)] = 6                                # class 7 lives in one fly only
    F = od.make_folds(y, g, n_repeats=1)
    held = F[0] == F[0][g == g[0]][0]
    for model in ("logistic", "xgboost"):
        P = od.oof_proba(X, y, F, model, n_classes=8)
        assert np.allclose(P[0, held, 7], 0.0) and np.allclose(P[0].sum(axis=1), 1, atol=1e-5)


def test_oof_survives_a_feature_that_is_nan_in_every_training_trial():                   # Review Focus 2
    X, y, g = flies_xy(n_flies=30, p=10)
    X[:, 3] = np.nan
    for model in ("logistic", "xgboost"):
        assert np.isfinite(od.oof_proba(X, y, od.make_folds(y, g, n_repeats=1), model, n_classes=8)).all()


# ---- Task 5: fly-bootstrap intervals and paired differences ---------------------------------------------
def test_paired_diff_boot_is_zero_for_identical_decoders():
    X, y, g = flies_xy(n_flies=20)
    P = od.oof_proba(X, y, od.make_folds(y, g, n_repeats=2), "logistic", n_classes=8)
    d = od.paired_diff_boot(y, P, P, g, n_classes=8, n_boot=200)
    assert d.shape == (200,) and np.all(d == 0)


def test_paired_diff_boot_is_one_for_perfect_vs_always_wrong():
    _, y, g = flies_xy(n_flies=20)
    good, bad = np.eye(8)[y][None], np.eye(8)[(y + 1) % 8][None]
    assert np.allclose(od.paired_diff_boot(y, bad, good, g, n_classes=8, n_boot=200), 1.0)


def test_boot_metric_resamples_flies_not_trials():
    y = np.tile([0, 1], 200); g = np.repeat([f"f{i}" for i in range(10)], 40)
    right = np.isin(g, [f"f{i}" for i in range(5)])               # 5 flies always right, 5 always wrong
    b = od.boot_metric(y, np.eye(2)[np.where(right, y, 1 - y)][None], g, n_classes=2, n_boot=500)
    assert b.std() > 0.1                                          # a trial-level bootstrap gives ~0.02
    lo, hi = od.interval(b)
    assert lo < 0.5 < hi


def test_boot_metric_shapes_for_recall_and_pairwise_auc():
    X, y, g = flies_xy(n_flies=20)
    P = od.oof_proba(X, y, od.make_folds(y, g, n_repeats=1), "logistic", n_classes=8)
    assert od.boot_metric(y, P, g, what="recall", n_classes=8, n_boot=50).shape == (50, 8)
    assert od.boot_metric(y, P, g, what="pair_auc", n_classes=8, n_boot=50).shape == (50, 8, 8)


def test_excess_summary_beats_only_when_the_lower_bound_is_above_zero():
    s = od.excess_summary(0.05, np.linspace(0.01, 0.09, 101))
    assert s["beats"] and s["lo"] > 0 and s["p_boot"] == 0.0 and s["diff"] == 0.05
    assert not od.excess_summary(0.02, np.linspace(-0.01, 0.05, 101))["beats"]


def test_boot_metric_rejects_an_unknown_score():
    _, y, g = flies_xy(n_flies=5)
    with pytest.raises(ValueError, match="what"):
        od.boot_metric(y, np.eye(8)[y][None], g, what="nope", n_classes=8, n_boot=5)


# ---- Task 6: checkpointed permutation null -----------------------------------------------------------
def test_permute_within_keeps_each_blocks_labels_and_is_reproducible():
    _, y, g = flies_xy(n_flies=10, iaa_twice=5)
    yp = od.permute_within(y, g, np.random.default_rng(0))
    assert all(sorted(yp[g == f]) == sorted(y[g == f]) for f in np.unique(g)) and (yp != y).mean() > 0.5
    np.testing.assert_array_equal(yp, od.permute_within(y, g, np.random.default_rng(0)))


def test_permute_within_units_moves_whole_batches_and_refuses_a_mixed_batch():
    blocks = np.repeat(["c1", "c2"], 6)
    units = np.tile(np.repeat(["b1", "b2", "b3"], 2), 2)
    y = np.repeat([0, 1, 2, 3, 4, 5], 2)                          # batch-mates share each cell's label
    outs = {tuple(od.permute_within(y, blocks, np.random.default_rng(s), units=units)) for s in range(20)}
    for yp in map(np.array, outs):
        assert (yp[0::2] == yp[1::2]).all()                       # batch-mates keep one label
        assert sorted(yp[:6]) == sorted(y[:6]) and sorted(yp[6:]) == sorted(y[6:])
    assert len(outs) > 1
    bad = y.copy(); bad[1] = 1
    with pytest.raises(ValueError, match="b1"):
        od.permute_within(bad, blocks, np.random.default_rng(0), units=units)


def test_perm_p_counts_ties_and_adds_one():
    assert od.perm_p(0.5, np.array([0.4, 0.5, 0.6])) == pytest.approx(3 / 4)


def test_perm_p_is_nan_where_the_observed_value_is_nan():
    p = od.perm_p(np.array([0.5, np.nan]), np.array([[0.4, 0.1], [0.6, 0.2]]))
    assert p[0] == pytest.approx(2 / 3) and np.isnan(p[1])


def test_perm_null_resumes_from_a_checkpoint_to_the_same_result(tmp_path):
    X, y, g = flies_xy(n_flies=16, p=8); F = od.make_folds(y, g, n_repeats=1)
    kw = dict(blocks=g, n_classes=8, seed=5)
    full = od.perm_null(X, y, F, "logistic", n_perm=6, **kw)
    od.perm_null(X, y, F, "logistic", n_perm=3, checkpoint=tmp_path / "ck.npz", chunk=2, **kw)
    resumed = od.perm_null(X, y, F, "logistic", n_perm=6, checkpoint=tmp_path / "ck.npz", chunk=2, **kw)
    for k in ("ba", "recall", "pair_auc"):
        np.testing.assert_allclose(resumed[k], full[k])
    assert not list(tmp_path.glob("*.tmp.npz"))
    fewer = od.perm_null(X, y, F, "logistic", n_perm=2, checkpoint=tmp_path / "ck.npz", chunk=2, **kw)
    np.testing.assert_allclose(fewer["ba"], full["ba"][:2])


def test_perm_null_restarts_when_the_features_change(tmp_path, capsys):                    # Review Focus 3
    X, y, g = flies_xy(n_flies=16, p=8); F = od.make_folds(y, g, n_repeats=1)
    kw = dict(blocks=g, n_classes=8, n_perm=3)
    stale = od.perm_null(X, y, F, "logistic", checkpoint=tmp_path / "ck.npz", **kw)
    X2 = np.random.default_rng(9).normal(size=X.shape)
    got = od.perm_null(X2, y, F, "logistic", checkpoint=tmp_path / "ck.npz", label="t", **kw)
    np.testing.assert_allclose(got["ba"], od.perm_null(X2, y, F, "logistic", **kw)["ba"])
    assert not np.allclose(got["ba"], stale["ba"])
    assert "checkpoint stale, restarting" in capsys.readouterr().out


def test_perm_null_parallel_equals_serial():
    X, y, g = flies_xy(n_flies=16, p=8); F = od.make_folds(y, g, n_repeats=1)
    a = od.perm_null(X, y, F, "logistic", blocks=g, n_classes=8, n_perm=4)
    b = od.perm_null(X, y, F, "logistic", blocks=g, n_classes=8, n_perm=4, workers=2, chunk=2)
    np.testing.assert_allclose(a["ba"], b["ba"])


def test_random_features_null_is_centred_on_chance_and_reports_subsets():
    X, y, g = flies_xy(n_flies=40, p=10); F = od.make_folds(y, g, n_repeats=1)
    n = od.perm_null(X, y, F, "logistic", blocks=g, n_classes=8, n_perm=30,
                     subsets={"half": np.arange(len(y)) < len(y) // 2})
    assert abs(np.median(n["ba"]) - 1 / 8) <= 0.03 and n["ba_half"].shape == (30,)
    assert n["recall"].shape == (30, 8) and n["pair_auc"].shape == (30, 8, 8)


def _first_only(**kw):
    """40 Odor10sP-like flies (14 batches) without the trial-9 IAA: IAA is always trial 1."""
    trials, tr = fake_layer(n_o10=40, n_sens=0, **kw)
    keep = ~(trials["odor"].eq("isoamylacetate-1") & trials["trial_num"].eq(9)).to_numpy()
    tr = {k: (v if k == "t" else v[keep]) for k, v in tr.items()}
    trials = trials[keep].reset_index(drop=True)
    return trials, tr, trials["odor"].map(PANEL.index).to_numpy(), trials["fly_id"].to_numpy()

def _run(X, y, g, *, blocks=None, units=None, n_perm=40):
    F = od.make_folds(y, g, n_repeats=2)
    P = od.oof_proba(X, y, F, "logistic", n_classes=8)
    null = od.perm_null(X, y, F, "logistic", blocks=g if blocks is None else blocks, units=units, n_classes=8,
                        n_perm=n_perm)
    return od.decoder_metrics(y, P, 8), null, P

def test_position_only_decoder_finds_the_fixed_first_odor():
    trials, _, y, g = _first_only()
    obs, null, _ = _run(od.onehot_matrix(od.position_values(trials))[0], y, g)
    assert obs["recall"][0] >= 0.95 and od.perm_p(obs["ba"], null["ba"]) < 0.05

def test_batch_only_decoder_sits_at_its_null_when_every_batch_gets_every_odor():
    trials, _, y, g = _first_only()
    obs, null, _ = _run(od.onehot_matrix(od.batch_values(trials))[0], y, g)
    assert abs(obs["ba"] - np.median(null["ba"])) < 0.05

def test_pre_odor_decoder_explains_a_session_drift_leak():
    trials, tr, y, g = _first_only(drift=0.6)
    oe, ne, Pe = _run(od.feature_matrix(tr, od.FAMILIES["both"])[0], y, g)
    op, _, Pp = _run(od.pre_odor_matrix(tr, trials, od.FAMILIES["both"])[0], y, g)
    assert od.perm_p(oe["ba"], ne["ba"]) < 0.05                       # the leak "decodes" ...
    s = od.excess_summary(oe["ba"] - op["ba"], od.paired_diff_boot(y, Pp, Pe, g, n_classes=8, n_boot=300))
    assert not s["beats"]                                             # ... but not beyond the pre-odor state

def test_planted_odor_response_beats_the_pre_odor_decoder():
    trials, tr, y, g = _first_only(drift=0.6, planted=1.5)
    oe, _, Pe = _run(od.feature_matrix(tr, od.FAMILIES["both"])[0], y, g)
    op, _, Pp = _run(od.pre_odor_matrix(tr, trials, od.FAMILIES["both"])[0], y, g)
    s = od.excess_summary(oe["ba"] - op["ba"], od.paired_diff_boot(y, Pp, Pe, g, n_classes=8, n_boot=300))
    assert s["beats"]

def test_position_preserving_null_absorbs_a_habituation_leak():
    trials, tr, y, g = _first_only(habituation=4.0)                   # no odor-specific response
    X = od.feature_matrix(tr, od.FAMILIES["both"])[0]
    obs, null_fly, _ = _run(X, y, g)
    _, null_pos, _ = _run(X, y, g, blocks=od.position_values(trials), units=od.batch_values(trials))
    assert od.perm_p(obs["ba"], null_fly["ba"]) < 0.05                # looks decodable ...
    assert np.median(null_pos["ba"]) > np.percentile(null_fly["ba"], 97.5)
    assert abs(np.median(null_pos["ba"]) - obs["ba"]) < 0.04          # ... only through the order

def test_odor_specific_response_beats_the_position_preserving_null():
    trials, tr, y, g = _first_only(habituation=4.0, planted=1.5)
    X = od.feature_matrix(tr, od.FAMILIES["both"])[0]
    obs, _, _ = _run(X, y, g)
    _, null_pos, _ = _run(X, y, g, blocks=od.position_values(trials), units=od.batch_values(trials))
    assert od.perm_p(obs["ba"], null_pos["ba"]) < 0.05

def test_batch_trial_signature_leaks_through_fly_folds_but_not_whole_batch_folds():
    trials, tr, y, g = _first_only(batch_signature=1.0)               # a shared-trial artefact, no odor signal
    X = od.feature_matrix(tr, od.FAMILIES["both"])[0]
    obs, null, _ = _run(X, y, g)
    assert od.perm_p(obs["ba"], null["ba"]) < 0.05                    # batch-mates in the training folds leak it ...
    B = od.batch_folds(od.batch_values(trials))
    ob = od.decoder_metrics(y, od.oof_proba(X, y, B, "logistic", n_classes=8), 8)
    nb = od.perm_null(X, y, B, "logistic", blocks=g, n_classes=8, n_perm=40)
    assert abs(ob["ba"] - np.median(nb["ba"])) < 0.05                 # ... whole batches held out: at its null
    _, pos, _ = _run(X, y, g, blocks=od.position_values(trials), units=od.batch_values(trials))
    assert od.perm_p(obs["ba"], pos["ba"]) > 0.05                     # the batch-consistent null absorbs it too
    ceiling, _, _ = _run(od.onehot_matrix(od.position_values(trials, by="batch_trial"))[0], y, g, n_perm=1)
    assert ceiling["ba"] > 0.8                                        # the leak ceiling: which trial of which video

def test_assert_leakage_controls_requires_every_control_row_in_every_set():
    t = pd.DataFrame({"variant": list(od.REQUIRED_CONTROLS), "ba": 0.2})
    od.assert_leakage_controls(t)
    with pytest.raises(AssertionError, match="batch_logistic"):
        od.assert_leakage_controls(t[t["variant"] != "batch_logistic"])
    sets = pd.concat([t.assign(sensitivity_set=s) for s in ("pre", "post")], ignore_index=True)
    od.assert_leakage_controls(sets)
    gap = sets["sensitivity_set"].eq("post") & sets["variant"].eq("both_binned_logistic_batchcv")
    with pytest.raises(AssertionError, match="post.*both_binned_logistic_batchcv"):
        od.assert_leakage_controls(sets[~gap])
    t.loc[0, "ba"] = np.nan
    with pytest.raises(AssertionError):
        od.assert_leakage_controls(t)

def test_time_resolved_accuracy_rises_only_after_the_planted_onset(tmp_path):
    _, tr, y, g = _first_only(planted=1.5)                            # response 0.5-3.0 s after onset
    X, names = od.feature_matrix(tr, od.FAMILIES["both"], od.TR_RANGE, baseline=None)
    F = od.make_folds(y, g, n_repeats=2)
    out = od.time_resolved(X, names, y, g, F, n_classes=8, signals=od.FAMILIES["both"], n_boot=100)
    assert list(out.columns[:6]) == ["start_s", "end_s", "center_s", "ba", "ba_lo", "ba_hi"] and len(out) == 29
    assert out.loc[out["end_s"] <= 0, "ba"].max() < 0.25
    assert out.loc[out["center_s"].between(1.0, 2.5), "ba"].min() > 0.6
    nul = od.time_resolved(X, names, y, g, F, n_classes=8, signals=od.FAMILIES["both"], windows=od.tr_windows()[:2],
                           n_boot=50, n_perm=5, checkpoint_dir=tmp_path)
    assert {"null_median", "null_lo", "null_hi", "n_perm"} <= set(nul.columns)

def test_heldout_eval_transfers_a_shared_signal_on_the_seven_shared_odors():
    trials, tr = fake_layer(n_o10=20, n_sens=12, n_3oct=30, planted=1.5)
    X = od.feature_matrix(tr, od.FAMILIES["both"])[0]
    shared = od.shared_classes(od.class_order(trials.loc[trials["cohort"] != "3oct_july", "odor"], PANEL),
                               trials.loc[trials["cohort"] == "3oct_july", "odor"], PANEL)
    assert shared == PANEL[:7]                                        # every panel odor but paraffin; IAA shared (F1)
    ok = np.ones(len(trials), bool)
    a, _ = od.select_decoding_trials(trials, ok, shared)
    b, _ = od.select_decoding_trials(trials, ok, shared, cohorts=("3oct_july",))
    assert "isoamylacetate-1" in set(b["odor"]) and "paraffinoil-100" not in set(a["odor"])
    args = (a["y"].to_numpy(),)
    r = od.heldout_eval(X[a["row"]], *args, X[b["row"]], b["y"].to_numpy(), b["fly_id"].to_numpy(),
                        n_classes=7, n_perm=200, n_boot=200)
    assert r["ba"] > 0.5 and r["p"] < 0.05 and r["n_flies"] == 30 and r["confusion"].shape == (7, 7)
    Xn = np.random.default_rng(1).normal(size=(len(b), X.shape[1]))
    r0 = od.heldout_eval(X[a["row"]], *args, Xn, b["y"].to_numpy(), b["fly_id"].to_numpy(),
                         n_classes=7, n_perm=200, n_boot=200)
    assert abs(r0["ba"] - 1 / 7) < 0.08 and abs(r0["null_median"] - 1 / 7) < 0.05
