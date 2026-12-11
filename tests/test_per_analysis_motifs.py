"""Tests for per_analysis.motifs (P: unsupervised movement motifs)."""
import numpy as np
import pandas as pd
import pytest

from per_analysis import motifs


def test_robust_scale_fallbacks():
    assert motifs.robust_scale(np.array([0, 0, 0, 0, 10.0])) == (0.0, pytest.approx(4.0))
    assert motifs.robust_scale(np.full(50, 3.0)) == (3.0, 1.0)
    assert motifs.robust_scale(np.full(5, np.nan)) == (0.0, 1.0)
    c, s = motifs.robust_scale(np.random.default_rng(0).normal(5, 2, 100_000))
    assert abs(c - 5) < 0.05 and abs(s - 2) < 0.05


def test_fill_short_gaps_only_interior_and_short():
    x = np.arange(100.0); x[20:30] = np.nan; x[50:61] = np.nan; x[:3] = np.nan
    y = motifs.fill_short_gaps(x)
    assert np.allclose(y[20:30], np.arange(20, 30)) and np.isnan(y[50:61]).all() and np.isnan(y[:3]).all()


def test_morlet_unit_sine_gives_amplitude_one_at_its_frequency():
    t = np.arange(1800) / 40.0
    f = motifs.FREQS_HZ[4]
    a = motifs.morlet_amplitude(np.cos(2 * np.pi * f * t))
    mid = slice(400, 1400)
    assert np.allclose(a[mid, 4], 1.0, atol=0.05)
    assert a[mid, 0].max() < 0.2 and a[mid, 9].max() < 0.2
    assert np.isfinite(a).all()


def test_trial_features_shape_order_and_band():
    t = np.arange(1800) / 40.0
    sig = {s: np.zeros(1800) for s in motifs.INPUTS}
    sig["abd_bend_rel"] = 10 * np.sin(2 * np.pi * motifs.FREQS_HZ[4] * t)
    X, valid = motifs.trial_features(sig, {s: (0.0, 1.0) for s in motifs.INPUTS})
    names = motifs.feature_names()
    assert X.shape == (1800, 77) and X.dtype == np.float32 and valid.all()
    assert names[0] == "per_eu_amp_0.50Hz" and names[10] == "per_eu_smooth"
    j = names.index("abd_bend_rel_amp_0.50Hz")
    assert int(np.argmax(X[900, j:j + 10])) == 4
    assert np.nanmax(np.abs(X[:, names.index("abd_bend_rel_smooth")])) <= motifs.CLIP_Z


def test_validity_mask_marks_long_gaps_invalid():
    sig = {s: np.random.default_rng(1).normal(size=1800) for s in motifs.INPUTS}
    sig["abd_bend_rel"][500:600] = np.nan
    sig["per_eu"][900:905] = np.nan
    X, valid = motifs.trial_features(sig, {s: (0.0, 1.0) for s in motifs.INPUTS})
    assert not valid[500:600].any() and valid[900:905].all()
    assert np.isnan(X[~valid]).all() and np.isfinite(X[valid]).all()


def test_chunk_shuffle_moves_whole_chunks_jointly():
    a = np.tile(np.arange(1800.0), (3, 1))
    out = motifs.chunk_shuffle({"a": a, "b": a + 1000}, rng=np.random.default_rng(0))
    assert np.array_equal(out["b"] - out["a"], np.full_like(a, 1000))
    for row in out["a"]:
        assert sorted(row) == list(np.arange(1800.0))
        chunks = row.reshape(180, 10)
        assert (np.diff(chunks, axis=1) == 1).all()
        assert (chunks[:, 0] != np.arange(0, 1800, 10)).mean() > 0.9


def test_fit_norm_and_trailing_partial_chunk_stays():
    sig = {s: np.arange(1805.0)[None, :] for s in motifs.INPUTS}
    out = motifs.chunk_shuffle(sig, rng=np.random.default_rng(2))
    assert np.array_equal(out["per_eu"][0, 1800:], np.arange(1800.0, 1805.0))
    norm = motifs.fit_norm({"per_eu": np.array([0, 0, 0, 0, 10.0, np.nan])})
    assert norm["per_eu"] == (0.0, pytest.approx(4.0))


def _stub_fit(monkeypatch, labels_of):
    monkeypatch.setattr(motifs, "_embed", lambda X, seed: np.ascontiguousarray(X[:, :2]))
    monkeypatch.setattr(motifs, "_cluster", lambda emb, **kw: labels_of(emb))


def test_usable_mask_erodes_every_invalid_run_by_the_edge():              # Review Focus 1
    v = np.ones((2, 1800), bool); v[1, 500:600] = False                      # a 2.5 s tracking gap
    u = motifs.usable_mask(v)
    assert u[0, 90:1710].all() and u[0].sum() == 1620                        # trial ends count as invalid
    assert not u[1, 410:690].any() and u[1, 90:410].all() and u[1, 690:1710].all()
    assert u[1].sum() == 1620 - 280
    assert motifs.usable_mask(np.ones(1800, bool)).sum() == 1620


def test_fly_balanced_sample_gives_each_fly_an_equal_share():
    flies = np.array(["a"] * 10 + ["b"] * 2 + ["c"])
    idx = motifs.fly_balanced_sample(flies, np.ones((13, 1800), bool), 3000, rng=np.random.default_rng(0))
    assert pd.Series(flies[idx[:, 0]]).value_counts().to_dict() == {"a": 1000, "b": 1000, "c": 1000}
    key = idx[:, 0] * 1800 + idx[:, 1]
    assert (np.diff(key) > 0).all()                                    # unique and sorted, for streaming


def test_fly_balanced_sample_counts_bootstrap_draws_and_tops_up_small_flies():
    flies = np.array(["a", "b", "c"]); usable = np.ones((3, 1800), bool)
    usable[2] = False; usable[2, 100:110] = True                        # fly c: 10 usable frames
    idx = motifs.fly_balanced_sample(flies, usable, 900, rng=np.random.default_rng(0), draws={"a": 2, "c": 1})
    got = flies[idx[:, 0]]
    assert (got == "a").sum() == 600 and (got == "c").sum() == 300 and (got == "b").sum() == 0
    assert set(idx[got == "c", 1]) == set(range(100, 110))             # all 10 frames, then repeats
    assert usable[idx[:, 0], idx[:, 1]].all()


def test_fit_numbers_motifs_by_size_and_fits_the_relabeller(monkeypatch):
    raw = np.array([5] * 10 + [2] * 30 + [-1] * 5 + [7] * 20)
    X = np.random.default_rng(0).normal(size=(65, motifs.N_FEATURES)).astype(np.float32)
    X[raw == 2, 0] += 10; X[raw == 7, 1] += 10; X[raw == 5, 2] += 10
    _stub_fit(monkeypatch, lambda emb: raw)
    m = motifs.fit_motifs(X, seed=0, workers=1)
    assert m.n_motifs == 3 and not m.degenerate and m.noise_frac == pytest.approx(5 / 65)
    assert (m.cluster[raw == 2] == 0).all() and (m.cluster[raw == 7] == 1).all() and (m.cluster[raw == 5] == 2).all()
    assert (m.cluster[raw == -1] == -1).all() and m.embedding.shape == (65, 2)
    p = motifs.predict_proba(m, X[raw >= 0])
    assert p.shape == (60, 3) and (p.argmax(1) == m.cluster[raw >= 0]).mean() > 0.9


def test_fit_with_fewer_than_two_clusters_is_degenerate(monkeypatch):
    _stub_fit(monkeypatch, lambda emb: np.zeros(len(emb), int))
    X = np.random.default_rng(0).normal(size=(500, motifs.N_FEATURES)).astype(np.float32)
    m = motifs.fit_motifs(X, seed=0, workers=1)
    assert m.degenerate and m.rf is None and m.n_motifs == 1 and np.isnan(m.oob_acc)
    assert (motifs.label_trials(m, X.reshape(1, 500, -1), np.ones((1, 500), bool)) == -1).all()


def test_min_duration_merges_a_short_run_into_the_more_probable_neighbour():
    lab = np.array([0] * 20 + [1] * 3 + [2] * 20)
    p = np.tile(np.array([0.2, 0.3, 0.5], np.float32), (43, 1))
    assert motifs.min_duration(lab, p).tolist() == [0] * 20 + [2] * 23


def test_min_duration_isolated_short_run_becomes_unlabelled():
    lab = np.array([-1] * 10 + [3] * 5 + [-1] * 10)
    assert (motifs.min_duration(lab, np.full((25, 4), 0.25, np.float32)) == -1).all()


def test_min_duration_leaves_no_run_shorter_than_200ms():
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 5, 1800); lab[rng.random(1800) < 0.05] = -1
    out = motifs.min_duration(lab, rng.random((1800, 5)).astype(np.float32))
    r = motifs.run_table(out[None, :])
    assert len(r) and (r["stop"] - r["start"] >= motifs.MIN_RUN_FRAMES).all()
    assert (out[lab == -1] == -1).all()


def test_run_table_lists_maximal_runs_with_times_and_mean_probability():
    lab = np.full((1, 1800), -1, np.int16); lab[0, 400:420] = 2; lab[0, 420:440] = 0; lab[0, 500:510] = 2
    p = np.zeros((1, 1800, 3), np.float32); p[0, 400:420, 2] = 0.75
    r = motifs.run_table(lab, p, rows=np.array([7]))
    assert r[["trial_row", "motif", "start", "stop"]].values.tolist() == [[7, 2, 400, 420], [7, 0, 420, 440],
                                                                         [7, 2, 500, 510]]
    assert r["onset_s"].tolist() == [0.0, 0.5, 2.5] and r["dur_s"].tolist() == [0.5, 0.5, 0.25]
    assert r["mean_p"].tolist() == [0.75, 0.0, 0.0]


def test_assign_leaves_invalid_frames_unlabelled(monkeypatch):               # Review Focus 1
    _stub_fit(monkeypatch, lambda emb: (emb[:, 0] > np.median(emb[:, 0])).astype(int))
    sig, truth, flies = motifs.planted_traces(n_flies=4, n_trials=2, seed=0)
    sig["abd_bend_rel"][0, 600:700] = np.nan                                  # 2.5 s untracked
    feats, usable = motifs.stack_features(sig, motifs.fit_norm(sig))
    idx = motifs.fly_balanced_sample(flies, usable, 2000, rng=np.random.default_rng(0))
    m = motifs.fit_motifs(feats[idx[:, 0], idx[:, 1]], seed=0, workers=1)
    lab, raw = motifs.label_trials(m, feats, usable, return_raw=True)
    assert (lab[0, 600:700] == -1).all() and (raw[0, 600:700] == -1).all()
    assert (lab[0, 510:790] == -1).all()                                      # 90 frames either side of the gap
    assert (lab[:, :motifs.EDGE_FRAMES] == -1).all() and (lab[:, -motifs.EDGE_FRAMES:] == -1).all()
    assert (lab[~usable] == -1).all() and (lab[usable] >= 0).mean() > 0.95


def test_planted_traces_follow_their_recipe():
    sig, truth, flies = motifs.planted_traces(n_flies=3, n_trials=2, seed=0)
    assert set(sig) == set(motifs.INPUTS) and sig["per_eu"].shape == truth.shape == (6, 1800)
    assert flies.tolist() == ["fly0", "fly0", "fly1", "fly1", "fly2", "fly2"]
    assert set(np.unique(truth)) == {0, 1, 2, 3}
    assert abs(sig["per_eu"][truth == 1].mean() - 4) < 0.1 and abs(sig["tip_dv"][truth == 2].mean() - 3) < 0.1
    change = np.flatnonzero(np.diff(truth[0]) != 0)
    assert (np.diff(change) >= 60).all()                                     # whole segments last >= 1.5 s


@pytest.fixture(scope="module")
def planted():                                                               # shared with Task 5's shuffle test
    return motifs.planted_check()


def test_planted_motifs_are_recovered_with_ari_at_least_0_8(planted):       # spec §13 acceptance
    r = planted
    print(f"planted ARI = {r['ari']:.3f}; {r['n_motifs']} motifs; {r['n_frames_scored']} frames scored")
    assert r["n_planted"] == 4 and r["n_frames_scored"] > 25_000
    assert r["ari"] >= 0.8


def test_jaccard_matrix_counts_frame_overlap():
    ref = np.array([[0, 0, 1, 1, -1, 2]])
    oth = np.array([[1, 1, 1, 0, 0, -1]])
    assert np.allclose(motifs.jaccard_matrix(ref, oth, 3, 2), [[0, 2 / 3], [1 / 3, 1 / 4], [0, 0]])


def test_match_motifs_unequal_counts():                                       # Review Focus 4
    J = np.array([[0.9, 0.1], [0.8, 0.7], [0.0, 0.2]])                           # fewer refit motifs
    assert motifs.match_partners(J).tolist() == [0, 1, -1]
    assert motifs.match_motifs(J).tolist() == pytest.approx([0.9, 0.7, 0.0])
    J2 = np.array([[0.1, 0.9, 0.3], [0.3, 0.2, 0.2]])                            # more refit motifs
    assert motifs.match_motifs(J2).tolist() == pytest.approx([0.9, 0.3])


def test_degenerate_refit_scores_zero():                                      # Review Focus 4
    assert motifs.match_motifs(np.zeros((2, 0))).tolist() == [0.0, 0.0]
    st = motifs.stability_table(np.array([[0.8, 0.0], [0.9, 0.0], [0.7, 0.1]]))
    assert st["median_jaccard"].tolist() == pytest.approx([0.8, 0.0])
    assert st["stable"].tolist() == [True, False] and st["n_refits"].tolist() == [3, 3]
    assert st["frac_matched"].tolist() == pytest.approx([1.0, 1 / 3])


def test_eval_rows_takes_up_to_two_trials_per_fit_fly():
    flies = np.array(["a"] * 5 + ["b"] + ["c"] * 3)
    r = motifs.eval_rows(flies, np.arange(8), rng=np.random.default_rng(0))       # row 8 is outside the fit set
    assert (np.diff(r) > 0).all() and r.max() < 8
    assert pd.Series(flies[r]).value_counts().to_dict() == {"a": 2, "c": 2, "b": 1}


def _two_state_inputs(n_flies=6, n_trials=2, n_frames=200):
    rng = np.random.default_rng(0)
    feats = rng.normal(0, 0.1, (n_flies * n_trials, n_frames, motifs.N_FEATURES)).astype(np.float32)
    feats[:, : n_frames // 2, 0] += 5
    feats[:, n_frames // 2:, 0] -= 5
    flies = np.repeat([f"f{i}" for i in range(n_flies)], n_trials)
    rows = np.arange(len(flies) - n_trials)                                          # the last fly is not fitted
    return motifs.FitInputs(feats, np.ones(feats.shape[:2], bool), flies, rows,
                            motifs.eval_rows(flies, rows, rng=rng))


def test_bootstrap_refit_reproduces_a_clean_partition(monkeypatch):
    _stub_fit(monkeypatch, lambda emb: (emb[:, 0] > 0).astype(int))
    inp = _two_state_inputs()
    ref = motifs.fit_motifs(inp.feats[inp.rows].reshape(-1, motifs.N_FEATURES), seed=0, workers=1)
    ref_eval = motifs.label_trials(ref, inp.feats[inp.eval_trials], inp.usable[inp.eval_trials])
    r0 = motifs.bootstrap_refit(0, inp, ref_eval, ref.n_motifs, n_points=1000, seed=0, workers=1)
    assert r0["matched"].tolist() == pytest.approx([1.0, 1.0])
    assert r0["fly_draws"].sum() == 5 and set(r0["fly_ids"]) <= {"f0", "f1", "f2", "f3", "f4"}
    again = motifs.bootstrap_refit(0, inp, ref_eval, ref.n_motifs, n_points=1000, seed=0, workers=1)
    assert again["fly_ids"].tolist() == r0["fly_ids"].tolist()


def _fake_refit(calls):
    def refit(b):
        calls.append(b)
        return dict(matched=np.array([0.9, 0.5], np.float32), J=np.eye(2, dtype=np.float32),
                    labels=np.zeros((1, 10), np.int16), n_motifs=2, noise_frac=0.1, oob_acc=0.95,
                    fly_ids=np.array(["a", "b"]), fly_draws=np.array([1, 1]))
    return refit


def test_bootstrap_resumes_without_refitting(tmp_path):                       # Review Focus 4
    calls, params = [], dict(n_points=1000, seed=0, data_sha="x")
    motifs.run_bootstrap(tmp_path, params, _fake_refit(calls), n_boot=3)
    assert calls == [0, 1, 2]
    out = motifs.run_bootstrap(tmp_path, params, _fake_refit(calls), n_boot=5)
    assert calls == [0, 1, 2, 3, 4] and len(out) == 5
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"refit_{b:02d}.npz" for b in range(5)]
    assert out[1]["matched"].tolist() == pytest.approx([0.9, 0.5]) and out[1]["fly_ids"].tolist() == ["a", "b"]


def test_bootstrap_refuses_mismatched_checkpoint(tmp_path):                   # Review Focus 4
    motifs.run_bootstrap(tmp_path, dict(n_points=200_000, seed=0), _fake_refit([]), n_boot=2)
    with pytest.raises(motifs.CheckpointMismatch, match=r"n_points.*--fresh"):
        motifs.run_bootstrap(tmp_path, dict(n_points=100_000, seed=0), _fake_refit([]), n_boot=2)


# --- Task 5: held-out flies, chunk-shuffle control, parameter scan ------------------------------

def test_trial_usage_is_the_share_of_labelled_frames():
    lab = np.array([[0, 0, 1, -1, -1, -1], [-1] * 6])
    u = motifs.trial_usage(lab, 3)
    assert u[0].tolist() == pytest.approx([2 / 3, 1 / 3, 0]) and np.isnan(u[1]).all()
    assert np.isnan(motifs.trial_usage(lab, 3, min_labelled_frac=0.6)[0]).all()         # 3 of 6 frames labelled
    assert motifs.trial_usage(lab, 3, frames=slice(0, 3))[0].tolist() == pytest.approx([2 / 3, 1 / 3, 0])


def test_heldout_split_holds_out_whole_flies_per_cohort():
    flies = np.repeat([f"f{i}" for i in range(15)], 3)
    cohort = np.where(np.arange(45) < 30, "odor10sp", "sensitivity")                      # 10 flies and 5 flies
    tr, ho = motifs.heldout_split(flies, cohort, np.arange(45), rng=np.random.default_rng(0))
    assert set(flies[tr]).isdisjoint(flies[ho]) and sorted(np.r_[tr, ho]) == list(range(45))
    assert len(set(flies[ho][cohort[ho] == "odor10sp"])) == 2
    assert len(set(flies[ho][cohort[ho] == "sensitivity"])) == 1


def test_heldout_table_pairs_m80_motifs_with_the_reference():
    ref_ho = np.array([[0] * 10 + [1] * 10])
    m80_ho = np.array([[1] * 10 + [0] * 10])                                              # same split, other numbers
    m80_tr = np.array([[1] * 15 + [0] * 5] * 2)
    t = motifs.heldout_table(ref_ho, m80_ho, m80_tr, 2, 2, np.array(["h"]), np.array(["a", "b"]), n_boot=50)
    assert t["m80_partner"].tolist() == [1, 0] and t["jaccard_ref_vs_80"].tolist() == pytest.approx([1, 1])
    assert t["usage_ref_heldout"].tolist() == pytest.approx([0.5, 0.5])
    assert t["usage_80_heldout"].tolist() == pytest.approx([0.5, 0.5])
    assert t["usage_80_train"].tolist() == pytest.approx([0.75, 0.25])                    # partner of motif 0 is M80's 1
    assert t["tvd_ref_vs_80"].iloc[0] == pytest.approx(0.0)
    assert t["tvd_heldout_vs_train"].iloc[0] == pytest.approx(0.25)


def test_control_row_summarises_matched_jaccard():
    m = dict(n_motifs=3, noise_frac=0.1, oob_acc=0.9, median_run_s=1.2, persistence=0.98)
    r = motifs.control_row("real", m, np.array([[0.9, 0.2, 0.8], [0.7, 0.4, 0.8]]))
    assert r["variant"] == "real" and r["n_refits"] == 2 and r["n_stable"] == 2
    assert r["median_jaccard"] == pytest.approx(0.75) and r["persistence"] == 0.98
    assert np.isnan(motifs.control_row("chunk-shuffled", m, None)["median_jaccard"])


def test_param_scan_reports_each_grid_point(monkeypatch):
    calls = []
    def fake_cluster(emb, *, min_cluster_size, min_samples, workers):
        calls.append((min_cluster_size, min_samples))
        return (emb[:, 0] > 0).astype(int) if min_samples < 100 else np.zeros(len(emb), int)
    monkeypatch.setattr(motifs, "_cluster", fake_cluster)
    emb = np.random.default_rng(0).normal(size=(4000, 2)).astype(np.float32)
    s = motifs.param_scan(emb, (emb[:, 0] > 0).astype(np.int16), workers=1)
    assert len(s) == 9 and s["is_reference"].sum() == 1 and (20, 50) in calls
    assert s.loc[s.min_samples < 100, "ari_vs_reference"].tolist() == pytest.approx([1.0] * 6)
    assert (s.loc[s.min_samples == 100, "n_motifs"] == 1).all()


def test_chunk_shuffle_collapses_planted_run_structure(planted):             # spec §13 control
    shuf = motifs.planted_check(shuffle_chunks=motifs.CHUNK_FRAMES)
    print(f"median run: planted {planted['median_run_s']:.2f} s, chunk-shuffled {shuf['median_run_s']:.2f} s; "
          f"persistence {planted['persistence']:.3f} vs {shuf['persistence']:.3f}")
    assert planted["median_run_s"] >= 1.0 and shuf["median_run_s"] <= 0.5
    assert shuf["persistence"] < planted["persistence"]


def test_family_colors_are_the_shared_categorical_slots():
    # validate_palette.js, light mode (2026-12-11): adjacent pairs pass; --pairs all fails for the 8 slots
    #   (CVD #008a17<->#f47230 dE 3.6 protan, exit 1) and passes for CATEGORICAL[:3] (CVD 12.6, exit 0)
    #   -> P1 and P3 draw families in one ink, inside ALL_PAIRS_SLOTS (Global Constraints, Task 10)
    from per_analysis import fig_style
    assert [motifs.family_color(i) for i in range(8)] == [fig_style.categorical(i) for i in range(8)]
    assert tuple(motifs.family_color(i) for i in range(8)) == fig_style.CATEGORICAL
    with pytest.raises(IndexError):
        motifs.family_color(8)
    assert not hasattr(motifs, "MOTIF_COLORS")                                  # no palette of P's own


def test_motif_profiles_are_medians_over_each_motifs_labelled_frames():
    sig = {s: np.zeros((2, 1800), np.float32) for s in motifs.INPUTS}
    sig["per_eu"][:, 500:600] = 2.0
    lab = np.full((2, 1800), -1, np.int16)
    lab[:, 500:600] = 1
    lab[:, 600:700] = 0
    p = motifs.motif_profiles(sig, lab, 2, {s: (0.0, 0.5) for s in motifs.INPUTS})
    row = p[(p.motif == 1) & (p.signal == "per_eu")].iloc[0]
    assert row.median_z == pytest.approx(4.0) and row.median_raw == pytest.approx(2.0) and row.n_frames == 200
    assert row.unit == "eye widths" and len(p) == 2 * len(motifs.INPUTS)


def test_name_motifs_reads_the_profile_and_suffixes_duplicates():
    z = pd.DataFrame({"per_eu": [2.0, 0.1, 0.0, 0.2], "per_speed": [0.5, 0.0, 1.5, 0.1],
                      "abd_bend_rel": [0.0, 1.4, -0.2, 1.1], "abd_dist": [0.0, 1.2, 0.0, 1.0],
                      "tip_ap": 0.0, "tip_dv": 0.0, "abd_speed": [0.1, 2.0, 0.0, 0.3]})
    assert motifs.name_motifs(z) == {0: "PER out · abdomen still",
                                     1: "proboscis at rest · abdomen curled up (a)",
                                     2: "proboscis flicking · abdomen still",
                                     3: "proboscis at rest · abdomen curled up (b)"}


def test_motif_families_identity_up_to_8_then_merge_similar_profiles():
    centres = np.random.default_rng(0).normal(0, 5, (8, len(motifs.INPUTS)))
    z = pd.DataFrame(np.vstack([centres, centres[:4] + 0.01]), columns=list(motifs.INPUTS))
    fam = motifs.motif_families(z)
    assert [fam[i] for i in range(8)] == list(range(8)) and all(fam[8 + i] == fam[i] for i in range(4))
    assert motifs.motif_families(z.iloc[:5]) == {i: i for i in range(5)}


def test_exemplar_candidates_one_typical_confident_run_per_fly():
    runs = pd.DataFrame(dict(trial_row=[0, 0, 1, 2, 3, 3], motif=[1, 1, 1, 1, 1, 0],
                             start=[400, 600, 500, 95, 800, 900], stop=[440, 640, 700, 135, 840, 940],
                             mean_p=[0.9, 0.95, 0.99, 0.97, 0.8, 0.99]))
    runs["dur_s"] = (runs.stop - runs.start) / 40
    c = motifs.exemplar_candidates(runs, pd.DataFrame(dict(fly_id=["a", "a", "b", "c"])), 1)
    # trial 1's 5 s run is atypically long; trial 2's run sits within 1.5 s of the trace edge
    assert c["trial_row"].tolist() == [0, 3] and c["start"].tolist() == [600, 800]
    assert c["fly_id"].tolist() == ["a", "c"] and c["centre"].tolist() == [620, 820]
