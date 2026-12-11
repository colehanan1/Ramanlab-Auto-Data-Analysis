import numpy as np, pandas as pd, pytest
from per_analysis import coupling_data as cd
from per_analysis import state_predict as sp

T = cd.T

def _traces(n=1, **rows):                 # rows: "<signal>__<i>" -> fn(t) giving that trial's row
    tr = {"keys": np.array([f"k{i}" for i in range(n)]), "t": T.copy()}
    for s in sp.SIGNALS:
        tr[s] = np.zeros((n, cd.N_FRAMES), np.float32)
    for name, fn in rows.items():
        sig, i = name.rsplit("__", 1)
        tr[sig][int(i)] = fn(T)
    return tr

def _ev(*rows):
    return pd.DataFrame(list(rows), columns=["trial_key", "kind", "onset_s"])

def test_window_features_ignore_everything_at_or_after_onset():
    tr = _traces(2, abd_moving__0=lambda t: (t > -3).astype(float), per_eu__1=np.sin)
    ev = _ev(("k0", "abd_move", -2.0), ("k1", "extension", -4.0))
    a = sp.window_features(tr, ev, ["k0", "k1"])
    for s in sp.SIGNALS:
        tr[s][:, T >= 0] = 1e6
    ev2 = pd.concat([ev, _ev(("k0", "abd_move", 0.0), ("k1", "tuck", 3.0))])
    pd.testing.assert_frame_equal(a, sp.window_features(tr, ev2, ["k0", "k1"]))

def test_window_features_known_values():
    tr = _traces(1, abd_moving__0=lambda t: ((t >= -4) & (t < -2)).astype(float),
                 abd_speed__0=lambda t: np.full_like(t, 15.0),
                 abd_bend__0=lambda t: np.where(np.arange(t.size) % 2, 3.0, -3.0),
                 abd_dist__0=lambda t: np.full_like(t, 0.5),
                 per_speed__0=lambda t: np.full_like(t, 0.05),
                 per_eu__0=lambda t: np.where((t >= -6) & (t < -5.6), 0.8, 0.0))
    ev = _ev(("k0", "abd_move", -5.0), ("k0", "abd_move", -1.0), ("k0", "abd_move", -12.0),
             ("k0", "abd_move", 1.0), ("k0", "extension", -3.0), ("k0", "extension", -20.0),
             ("k0", "tuck", -0.5))
    f = sp.window_features(tr, ev, ["k0"]).iloc[0]
    assert f.abd_frac_moving == pytest.approx(0.2) and f.abd_since_move_s == pytest.approx(2.0)
    assert f.abd_speed_mean == pytest.approx(15.0) and f.abd_bend_sd == pytest.approx(3.0)
    assert (f.abd_dist_mean, f.abd_dist_sd) == pytest.approx((0.5, 0.0))
    assert (f.abd_move_count, f.per_ext_count, f.per_tuck_count) == (2, 1, 1)
    assert f.per_path == pytest.approx(0.05) and f.per_spont == 1.0

def test_per_spont_needs_a_sustained_half_eye_width():
    tr = _traces(2, per_eu__0=lambda t: np.where((t >= -6) & (t < -5.6), 0.4, 0.0),
                    per_eu__1=lambda t: np.where(np.isclose(t, -6.0), 5.0, 0.0))   # 1-frame glitch
    assert sp.window_features(tr, _ev(), ["k0", "k1"]).per_spont.tolist() == [0.0, 0.0]

def test_since_move_edges():
    tr = _traces(2, abd_moving__0=lambda t: (t >= -0.025).astype(float))
    assert sp.window_features(tr, _ev(), ["k0", "k1"]).abd_since_move_s.tolist() == pytest.approx([0.0, 10.0])
    g = sp.window_features(tr, _ev(), ["k1"], win=sp.GUARD_WIN, suffix="_g")
    assert g["abd_since_move_s_g"].iloc[0] == pytest.approx(9.5)

def test_sparse_abdomen_gives_nan_not_drop():
    tr = _traces(1, abd_bend__0=lambda t: np.where(t < -4, np.nan, 1.0),
                 per_speed__0=lambda t: np.full_like(t, 0.1))
    f = sp.window_features(tr, _ev(), ["k0"])
    assert len(f) == 1 and f.abd_pre_finite.iloc[0] == pytest.approx(0.4)
    assert f[[c for c in sp.ABD_FEATURES if c in f]].isna().all(axis=None)
    assert f.per_path.iloc[0] == pytest.approx(0.1)

def test_window_features_align_by_trace_keys():
    tr = _traces(2, abd_speed__1=lambda t: np.full_like(t, 7.0))
    rev = {k: (v if k == "t" else v[::-1]) for k, v in tr.items()}
    a = sp.window_features(tr, _ev(), ["k0", "k1"])
    pd.testing.assert_frame_equal(a, sp.window_features(rev, _ev(), ["k0", "k1"]))
    assert a.loc["k1", "abd_speed_mean"] == 7.0
    with pytest.raises(KeyError, match="k9"):
        sp.window_features(tr, _ev(), ["k9"])

def test_peak_first10_uses_only_0_to_10_s():
    tr = _traces(1, per_eu__0=lambda t: np.where((t >= 3) & (t < 3.5), 0.7, 0.0)
                 + np.where((t >= 12) & (t < 13), 2.0, 0.0) + np.where((t >= -3) & (t < -2), 3.0, 0.0))
    assert sp.peak_first10(tr, ["k0"]).iloc[0] == pytest.approx(0.7)

def test_rest_offset_relative_to_fly_median():
    tr = pd.DataFrame({"trial_key": list("abcd"), "fly_id": ["f1"] * 3 + ["f2"],
                       "rest_per_eu": [1.0, 1.2, 1.4, 2.0]})
    assert sp.rest_offset(tr).tolist() == pytest.approx([-0.2, 0.0, 0.2, 0.0])

def _trials(rows):
    base = dict(cohort="odor10sp", dataset="IAA-Odor10sP-Control-24-1", batch="december_04_batch_1",
                fly_id="F1", phase="testing", trial_pos=1, odor="hexanol-0.1", group="control",
                starved=True, exposed_odor=None, responded=0.0, tuck_onset=0.0, score=0.0,
                rest_per_eu=1.0, has_abdomen=True)
    return pd.DataFrame([{**base, "trial_key": f"k{i}", **r} for i, r in enumerate(rows)])

def test_exposed_post_only_sensitivity_post_test_on_its_sensitized_odor():
    tr = _trials([dict(cohort="sensitivity", phase=p, odor=o, exposed_odor="hexanol-0.1")
                  for p, o in [("testing", "hexanol-0.1"), ("pretest", "hexanol-0.1"), ("testing", "citral-1")]]
                 + [dict(odor="hexanol-0.1")])
    assert sp.exposed_post(tr).tolist() == [1.0, 0.0, 0.0, 0.0]

def _hist_frame(y):
    return pd.DataFrame(dict(fly_id="F1", phase=["pretest"] * 3 + ["testing"] * 2,
                             trial_pos=[1, 2, 3, 12, 13], y=y)).iloc[[3, 0, 4, 2, 1]]   # shuffled order

def test_add_history_prev_is_same_phase_and_first_is_missing():
    h = sp.add_history(_hist_frame([1.0, 0.0, 1.0, 0.0, 1.0]), "y").sort_values("trial_pos")
    assert h.hist_prev.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert h.hist_prev_missing.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert h.hist_loto.tolist() == pytest.approx([0.5, 0.75, 0.5, 0.75, 0.5])

def test_add_history_loto_never_uses_own_label():
    a = sp.add_history(_hist_frame([1.0, 0.0, 1.0, 0.0, 1.0]), "y").sort_values("trial_pos")
    b = sp.add_history(_hist_frame([0.0, 0.0, 1.0, 0.0, 1.0]), "y").sort_values("trial_pos")
    assert a.hist_loto.iloc[0] == b.hist_loto.iloc[0]          # own label flipped, own feature unchanged
    assert (a.hist_loto.iloc[1:] != b.hist_loto.iloc[1:]).all()

def test_add_history_single_trial_fly_is_nan():
    h = sp.add_history(pd.DataFrame(dict(fly_id=["A", "B", "B"], phase="testing",
                                         trial_pos=[1, 1, 2], y=[1.0, 0.0, 1.0])), "y")
    assert np.isnan(h.hist_loto.iloc[0]) and h.hist_loto.iloc[1:].tolist() == [1.0, 0.0]

def test_build_feature_table_keeps_rules_and_counts_drops():
    tr = _trials([{}, dict(trial_pos=2, responded=np.nan), dict(trial_pos=3, score=3.0, responded=0.0),
                  dict(has_abdomen=False), dict(cohort="iaa_starve_series"),
                  dict(cohort="sensitivity", group="unstarved", starved=False, fly_id="F2",
                       exposed_odor="hexanol-0.1")])
    ft = sp.build_feature_table(tr, _traces(6), _ev())
    assert ft.trial_key.tolist() == ["k0", "k1", "k2", "k5"]
    assert ft.attrs["dropped"] == {"no_abdomen": 1, "other_cohort": 1}
    assert np.isnan(ft.responded.iloc[1]) and ft.responded.iloc[2] == 0.0   # never re-thresholded
    assert ft.exposed_post.tolist() == [0.0, 0.0, 0.0, 1.0]
    assert ft.batch_key.iloc[0] == "IAA-Odor10sP-Control-24-1/december_04_batch_1"
    assert set(sp.STATE_FEATURES) | {c + "_g" for c in sp.STATE_FEATURES} <= set(ft.columns)
    assert "contrast" not in ft.columns          # sets come from branch 0's selector when used (D1)

def _set_frame():
    return pd.DataFrame(dict(
        cohort=["odor10sp", "odor10sp", "sensitivity", "sensitivity", "3oct_july", "sensitivity", "odor10sp"],
        group=["trained", "control", "unstarved", "unstarved", "trained", "unstarved", "trained"],
        phase=["testing", "testing", "pretest", "testing", "testing", "testing", "testing"],
        odor=["a", "a", "a", "a", "a", "z", "y"]))

def test_set_masks():
    ft = _set_frame()
    assert sp.SET_NAMES == ("both_pre", "both_post", "both_pooled", "starved", "starved_control",
                            "unstarved_pre", "unstarved_post", "unstarved_pooled", "heldout_3oct")
    assert sp.shared_odors(ft) == ["a"]                     # "y": Odor10sP only; "z": post-exposure only
    m = {n: sp.set_mask(ft, n).tolist() for n in sp.SET_NAMES}
    F, T_ = False, True
    assert m["both_pre"] == [T_, T_, T_, F, F, F, T_] and m["both_post"] == [T_, T_, F, T_, F, T_, T_]
    assert m["both_pooled"] == [T_, T_, T_, T_, F, T_, T_] and m["heldout_3oct"] == [F, F, F, F, T_, F, F]
    assert m["starved"] == [T_, T_, F, F, F, F, F] and m["starved_control"] == [F, T_, F, F, F, F, F]
    assert m["unstarved_pre"] == [F, F, T_, F, F, F, F] and m["unstarved_post"] == [F, F, F, T_, F, F, F]
    assert m["unstarved_pooled"] == [F, F, T_, T_, F, F, F]
    with pytest.raises(ValueError, match="both_naive"):
        sp.set_mask(ft, "both_naive")

def test_sets_come_from_the_shared_sensitivity_selector(monkeypatch):
    ft, seen = _set_frame(), []
    for name in ("contrast_set_mask", "sensitivity_set_mask"):
        def spy(*a, _real=getattr(cd, name), _name=name, **k):
            seen.append((_name, a[1] if len(a) > 1 else k["which"]))
            return _real(*a, **k)
        monkeypatch.setattr(cd, name, spy)
    masks = {n: sp.set_mask(ft, n) for n in sp.SET_NAMES}
    for name in ("contrast_set_mask", "sensitivity_set_mask"):     # every set went through the selector
        assert {w for n, w in seen if n == name} == set(cd.SENSITIVITY_SETS), name
    for w, phases in cd.SENSITIVITY_SETS.items():
        want = cd.contrast_set_mask(ft, w) & ft.cohort.isin(sp.TRAIN_COHORTS)
        assert masks[f"both_{w}"].tolist() == want.tolist()
        assert set(ft[masks[f"both_{w}"] & ft.cohort.eq("sensitivity")].phase) == set(phases)


# --- Task 3: model pipelines, fly-grouped folds, leakage guards ----------------------------------
def test_model_columns_are_nested():
    sets = [set(sum(sp.model_columns(m), [])) for m in ("B0", "B1", "B2", "full")]
    assert sets[0] < sets[1] < sets[2] < sets[3] and sets[3] - sets[2] == set(sp.STATE_FEATURES)
    assert all(c.endswith("_g") for c in set(sum(sp.model_columns("full", "guard"), [])) - sets[2])


def test_cv_splits_never_put_a_fly_in_train_and_test():
    y, g = (np.arange(240) % 4 == 0).astype(float), np.repeat(np.arange(40), 6)
    S = sp.cv_splits(y, g, n_repeats=3)
    assert len(S) == 3 and all(len(rep) == 5 for rep in S)
    for rep in S:
        assert sorted(np.concatenate([te for _, te in rep]).tolist()) == list(range(240))
        assert all(not set(g[tr]) & set(g[te]) for tr, te in rep)


def test_assert_grouped_raises_on_a_leaky_split():
    with pytest.raises(AssertionError, match="fly 0"):
        sp.assert_grouped([[(np.array([0, 2]), np.array([1, 3]))]], np.array([0, 0, 1, 1]))


def test_cv_splits_deterministic_repeats_differ_and_continuous_ok():
    y, g = (np.arange(240) % 4 == 0).astype(float), np.repeat(np.arange(40), 6)
    a, b = sp.cv_splits(y, g, n_repeats=2), sp.cv_splits(y, g, n_repeats=2)
    assert all(np.array_equal(x[1], z[1]) for ra, rb in zip(a, b) for x, z in zip(ra, rb))
    assert not np.array_equal(a[0][0][1], a[1][0][1])
    sp.cv_splits(np.random.default_rng(0).normal(size=240), g, n_repeats=1)   # quintile strata, no error


def test_lobo_splits_hold_out_whole_batches():
    g, b = np.repeat(np.arange(12), 5), np.repeat(np.arange(4), 15)
    S = sp.lobo_splits(b, g)
    assert len(S) == 1 and len(S[0]) == 4 and all(len(set(b[te])) == 1 for _, te in S[0])


@pytest.mark.parametrize("family", ["logistic", "xgboost", "ridge"])
def test_scaling_and_imputation_fit_inside_folds(family):
    y = "peak_per_10s" if family == "ridge" else "responded"
    df = sp.add_history(sp.simulate_trials(40, 8, beta_state=1.0, seed=0), y)
    cat, num = sp.model_columns("full")
    S = sp.cv_splits(df[y].to_numpy(), df.fly_id.to_numpy(), n_repeats=1)
    i, j = S[0][0][1][:2]                                    # two rows of one test fold
    a = sp.oof_predict(df, cat, num, y, S, family=family)
    df2 = df.copy()
    df2.loc[j, "abd_speed_mean"] += 1e3
    df2.loc[j, "per_path"] = np.nan
    assert a[0, i] == pytest.approx(sp.oof_predict(df2, cat, num, y, S, family=family)[0, i], abs=1e-12)


def test_make_model_handles_unseen_odor_level():
    df = sp.add_history(sp.simulate_trials(40, 8, seed=0), "responded")
    cat, num = sp.model_columns("full")
    m = sp.make_model("logistic", cat, num).fit(df[cat + num], df.responded.astype(int))
    p = m.predict_proba(df[cat + num].head(1).assign(odor="never-seen"))[0, 1]
    assert 0 < p < 1


def test_simulate_trials_has_feature_table_columns():
    df = sp.simulate_trials(16, 6, seed=0)
    assert len(df) == 96 and df.fly_id.nunique() == 16 and set(df.cohort) == set(sp.TRAIN_COHORTS)
    assert set(sp.STATE_FEATURES) | {c + "_g" for c in sp.STATE_FEATURES} | set(sp.TARGETS) <= set(df.columns)


# ---- Task 4: weighted metrics, bootstrap, floor ----
from sklearn.metrics import roc_auc_score, r2_score
from per_analysis import fly_stats


def _yp(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random(n) < 0.3).astype(float), np.round(rng.random(n), 1), rng   # rounded -> ties


def test_weighted_auc_matches_sklearn_with_ties():
    y, p, _ = _yp()
    assert sp.weighted_auc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)


def test_weighted_auc_integer_weights_equal_duplication_and_rows_match_loop():
    y, p, rng = _yp()
    w = rng.integers(0, 4, y.size)
    assert sp.weighted_auc(y, p, w) == pytest.approx(roc_auc_score(np.repeat(y, w), np.repeat(p, w)), abs=1e-12)
    W = rng.integers(0, 3, (5, y.size)).astype(float)
    assert np.allclose(sp.weighted_auc(y, p, W), [sp.weighted_auc(y, p, r) for r in W])


def test_weighted_r2_matches_sklearn():
    rng = np.random.default_rng(1)
    y, p, w = rng.normal(size=200), rng.normal(size=200), rng.integers(0, 4, 200)
    assert sp.weighted_r2(y, p) == pytest.approx(r2_score(y, p))
    assert sp.weighted_r2(y, p, w) == pytest.approx(r2_score(np.repeat(y, w), np.repeat(p, w)))


def test_boot_delta_draws_come_from_fly_stats_hier_counts(monkeypatch):
    y, p, _ = _yp(120)
    flies = np.repeat(np.arange(20), 6)
    calls, real = [], fly_stats.hier_counts
    monkeypatch.setattr(fly_stats, "hier_counts", lambda f, **k: calls.append(k) or real(f, **k))
    r = sp.boot_metric_delta(y, flies, np.vstack([p, p]), n_boot=300, seed=7)
    want = np.nanpercentile(sp.weighted_auc(y, p, real(flies, n_boot=300, seed=7).astype(float)), [2.5, 97.5])
    assert calls == [dict(n_boot=300, seed=7)] and (r["ci_lo"], r["ci_hi"]) == pytest.approx(tuple(want))


def test_boot_delta_skips_single_class_resamples():
    rng = np.random.default_rng(3)
    flies = np.repeat(np.arange(10), 6)
    y = np.where(flies < 2, rng.random(60) < 0.5, 0).astype(float)    # positives in 2 flies only
    r = sp.boot_metric_delta(y, flies, rng.random((2, 60)), rng.random((2, 60)), n_boot=500)
    assert 0 < r["n_boot_used"] < 500 and np.isfinite([r["ci_lo"], r["ci_hi"]]).all()


def test_boot_delta_identical_models_is_zero():
    y, p, _ = _yp(120)
    P = np.vstack([p, p])
    r = sp.boot_metric_delta(y, np.repeat(np.arange(20), 6), P, P, n_boot=200)
    assert r["estimate"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0


def test_cell_ok_floor():
    assert sp.cell_ok(8, 20, 20, 8) and sp.cell_ok(8, 20)
    assert not sp.cell_ok(7, 500, 100, 7) and not sp.cell_ok(8, 19)
    assert not sp.cell_ok(30, 400, 19, 12) and not sp.cell_ok(30, 400, 25, 7)


def test_cell_counts_minority_class_and_nan_rows():
    d = pd.DataFrame(dict(fly_id=np.repeat([f"f{i}" for i in range(10)], 4),
                          y=[1.0, 1.0, 1.0, np.nan] * 10))
    c = sp.cell_counts(d, "y")
    assert (c["n_trials"], c["n_flies"], c["n_events"], c["floor_ok"]) == (30, 10, 0, False)


def test_binary_metrics_and_r2_bootstrap_basics():
    y, p, _ = _yp(200)
    m = sp.binary_metrics(y, np.vstack([p, p]))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p)) and m["roc_auc_rep_sd"] == 0
    assert m["brier_ref"] == pytest.approx(y.mean() * (1 - y.mean()))
    r = sp.boot_metric_delta(y, np.repeat(np.arange(20), 10), np.vstack([p, p]), metric="r2", n_boot=100)
    assert np.isfinite(r["estimate"])


def _perm_args(seed=0, flip=False):
    df = sp.add_history(sp.simulate_trials(30, 8, beta_state=0.5, seed=seed), "responded")
    if flip:
        df["responded"] = 1.0 - df["responded"]
        df = sp.add_history(df, "responded")
    cat, num = sp.model_columns("full")
    split = sp.cv_splits(df.responded.to_numpy(), df.fly_id.to_numpy(), n_repeats=1)[0]
    bc, bn = sp.model_columns("B2")
    base = sp.weighted_auc(df.responded.to_numpy(), sp.oof_predict(df, bc, bn, "responded", [split])[0])
    return (df, cat, num, list(sp.STATE_FEATURES), "responded", split, base)


def test_permute_block_keeps_strata_and_other_columns():
    df = sp.simulate_trials(30, 8, seed=0)
    block = list(sp.STATE_FEATURES)
    out = sp.permute_block(df, block, ("cohort", "odor"), np.random.default_rng(0))
    other = [c for c in df.columns if c not in block]
    pd.testing.assert_frame_equal(out[other], df[other])
    for _, g in df.groupby(["cohort", "odor"]):
        key = lambda a: sorted(map(tuple, np.round(a, 12)))
        assert key(out.loc[g.index, block].to_numpy()) == key(g[block].to_numpy())
    assert not out[block].equals(df[block])


def test_perm_null_deterministic_across_workers():
    a = sp.perm_null(*_perm_args(), n_perm=8, workers=1)
    assert np.array_equal(a, sp.perm_null(*_perm_args(), n_perm=8, workers=2))


def test_perm_null_resumes_from_checkpoint(tmp_path):
    f = tmp_path / "row.npz"
    a = sp.perm_null(*_perm_args(), n_perm=10, checkpoint=f)
    z = dict(np.load(f))
    z["null"] = z["null"].copy()
    z["null"][0] = 99.0                                           # sentinel proves the file is reused
    np.savez(f, **z)
    b = sp.perm_null(*_perm_args(), n_perm=20, checkpoint=f)
    c = sp.perm_null(*_perm_args(), n_perm=20)
    assert b[0] == 99.0 and np.array_equal(b[1:10], a[1:10]) and np.array_equal(b[10:], c[10:])


def test_perm_null_discards_stale_checkpoint(tmp_path):
    f = tmp_path / "row.npz"
    sp.perm_null(*_perm_args(), n_perm=6, checkpoint=f)
    old = str(np.load(f)["input_hash"])
    got = sp.perm_null(*_perm_args(flip=True), n_perm=6, checkpoint=f)
    assert np.array_equal(got, sp.perm_null(*_perm_args(flip=True), n_perm=6))
    assert str(np.load(f)["input_hash"]) != old


def test_perm_p_counts_ties_and_adds_one():
    assert sp.perm_p(0.1, np.array([0.1, 0.05, 0.2])) == pytest.approx(0.75)


# --- Task 6: row runner, the D1 row table, acceptance tests -----------------------------------------
def _row(rid):
    return next(r for r in sp.ROWS if r.row_id == rid)

def test_rows_pinned_primary_first_and_every_kind_on_all_three_sets():
    assert [r.row_id for r in sp.ROWS[:3]] == [f"primary_{w}" for w in cd.SENSITIVITY_SETS]
    for w in cd.SENSITIVITY_SETS:
        p = _row(f"primary_{w}")
        assert (p.target, p.set_name, p.family, p.validation, p.model, p.base, p.window, p.n_perm,
                p.kind, p.sens_set) == ("responded", f"both_{w}", "logistic", "sgkf", "full", "B2", "pre",
                                        1000, "primary", w)
        assert [r.kind for r in sp.ROWS if r.sens_set == w] == list(sp.ROW_KINDS)
    assert [r.row_id for r in sp.ROWS[-3:]] == ["starved", "starved_control", "tuck_starved"]
    assert len({r.row_id for r in sp.ROWS}) == len(sp.ROWS) == 3 * len(sp.ROW_KINDS) + 3 == 39
    assert {r.set_name for r in sp.ROWS} <= set(sp.SET_NAMES) - {"heldout_3oct"}

def test_label_shuffled_auc_is_chance():                       # spec acceptance: AUC 0.50 +- 0.03
    df = sp.simulate_trials(80, 12, beta_state=1.0, beta_trait=1.0, seed=3)
    for m in ("B0", "B2", "full"):
        v = [sp.evaluate_row(df, sp.RowSpec(f"ls{m}{s}", "responded", "both_pooled", "logistic", "sgkf", m, None,
                                            "pre", 0, shuffle_labels=True), n_repeats=2, n_boot=50, seed=s)
             ["model_score"] for s in range(5)]
        assert abs(np.mean(v) - 0.50) <= 0.03 and all(abs(x - 0.50) <= 0.08 for x in v), (m, v)

def test_planted_trial_effect_is_recovered():                  # spec acceptance: planted effect recovered
    r = sp.evaluate_row(sp.simulate_trials(80, 12, beta_state=1.0, seed=1), _row("primary_pooled"),
                        n_repeats=2, n_boot=300, n_perm=99)
    assert r["status"] == "ok" and r["delta"] > 0.03 and r["delta_lo"] > 0 and r["p_perm"] <= 0.02

def test_no_planted_effect_gives_delta_near_zero():
    r = sp.evaluate_row(sp.simulate_trials(80, 12, seed=2), _row("primary_pooled"), n_repeats=2, n_boot=300,
                        n_perm=0)
    assert abs(r["delta"]) < 0.03 and r["delta_lo"] <= 0

def test_evaluate_row_underpowered_set_is_not_tested(monkeypatch):
    called = []
    monkeypatch.setattr(sp, "oof_predict", lambda *a, **k: called.append(1))
    r = sp.evaluate_row(sp.simulate_trials(12, 12, seed=0),
                        sp.RowSpec("s", "responded", "starved", "logistic", "sgkf", "full", "B2", "pre", 99))
    assert r["status"] == "underpowered" and r["n_flies"] == 6 and np.isnan(r["p_perm"]) and not called

def test_guard_window_row_fits_guard_columns(monkeypatch):
    seen = []
    real = sp.oof_predict
    monkeypatch.setattr(sp, "oof_predict", lambda d, c, n, *a, **k: seen.append(n) or real(d, c, n, *a, **k))
    sp.evaluate_row(sp.simulate_trials(40, 8, seed=0), _row("guard_window_pooled"), n_repeats=1, n_boot=20,
                    n_perm=0)
    assert set(seen[0]) - set(seen[1]) == {c + "_g" for c in sp.STATE_FEATURES}

def test_lobo_row_and_keep_oof():
    df = sp.simulate_trials(64, 8, beta_state=1.0, seed=4)
    r = sp.evaluate_row(df, _row("lobo_pooled"), n_boot=50, n_perm=0)
    assert r["status"] == "ok" and np.isfinite(r["delta"])
    k = sp.evaluate_row(df, _row("primary_pooled"), n_repeats=2, n_boot=50, n_perm=0, keep_oof=True)
    assert len(k["oof"]) == len(df) and {"p_model", "p_base", "y", "odor", "phase"} <= set(k["oof"].columns)
    assert k["P_model"].shape == k["P_base"].shape == (2, len(df))
    assert np.allclose(k["P_model"].mean(axis=0), k["oof"].p_model)
    assert k["coefs"].groupby(["repeat", "fold"]).ngroups == 10


# ---- Task 7: within/between-fly GEE, one feature per fit, synthetic checks ----
def test_fly_centre_splits_within_and_between():
    df = pd.DataFrame(dict(fly_id=np.repeat(["a", "b", "c"], 4), x=np.arange(12.0), k=1.0))
    out = sp.fly_centre(df, ["x", "k"])
    assert np.allclose(out.groupby("fly_id")["x__w"].sum(), 0)
    assert out.groupby("fly_id")["x__b"].nunique().eq(1).all()
    assert out["x__w"].std(ddof=0) == pytest.approx(1) and out.attrs["dropped"] == ["k"]


def test_design_formula_drops_single_level_terms():
    f = sp.design_formula(sp.simulate_trials(16, 8, seed=0).query("cohort == 'sensitivity'"), "responded")
    assert "C(group)" not in f and "C(phase)" in f and "C(odor)" in f and "starved" not in f


def test_design_formula_drops_phase_when_group_fixes_it():
    df = sp.simulate_trials(16, 8, seed=0)
    pre = sp.design_formula(df[sp.set_mask(df, "both_pre")], "responded")    # pretest exactly when unstarved
    assert "C(phase)" not in pre and "C(group)" in pre
    assert "C(phase)" in sp.design_formula(df[sp.set_mask(df, "both_pooled")], "responded")


def _wb(seed, **kw):
    g = sp.within_between_gee(sp.simulate_trials(120, 12, seed=seed, **kw), "responded")
    return {c: g[(g.feature == "abd_frac_moving") & (g.component == c)].iloc[0] for c in ("within", "between")}


def test_within_between_recovers_trial_level_effect():
    r = _wb(4, beta_state=1.0)
    assert r["within"].estimate > 0.5 and r["within"].p < 0.001


def test_within_between_recovers_fly_level_effect():
    r = _wb(5, beta_trait=1.0)
    assert r["between"].estimate > 0.4 and r["between"].p < 0.001 and abs(r["within"].estimate) < 0.2


def test_within_between_fits_one_feature_per_gee(monkeypatch):
    seen, real = [], sp.stats.fit_gee_logistic
    monkeypatch.setattr(sp.stats, "fit_gee_logistic", lambda d, f, *a, **k: seen.append(f) or real(d, f, *a, **k))
    g = sp.within_between_gee(sp.simulate_trials(120, 12, beta_state=1.0, seed=4), "responded")
    assert len(seen) == len(sp.STATE_FEATURES) and all(f.count("__w") == f.count("__b") == 1 for f in seen)
    assert (g.epv >= sp.EPV_MIN).all() and g.groupby("component").size().eq(len(sp.STATE_FEATURES)).all()
    assert "p_holm" not in g        # no per-set family: analyze runs Holm over the whole table (Task 9)


def test_within_between_epv_guard_skips_a_starved_sized_set(monkeypatch):
    d = sp.simulate_trials(46, 9, seed=0).assign(responded=0.0)
    d.loc[d.index[::9][:45], "responded"] = 1.0          # 45 responses in 45 of 46 flies, like the real starved set
    monkeypatch.setattr(sp.stats, "fit_gee_logistic", lambda *a, **k: pytest.fail("GEE fitted below EPV_MIN"))
    g = sp.within_between_gee(d, "responded")
    assert set(g.status) == {"underpowered (EPV)"} and g.p.isna().all()
    assert (g.n_events == 45).all() and np.allclose(g.epv, 45 / g.n_params) and (g.epv < sp.EPV_MIN).all()


def test_synthetic_checks_pass():
    s = sp.synthetic_checks(n_repeats=2, n_boot=200, n_perm=49)
    assert len(s) == 3 and s.passed.all(), s.to_string()


# --- Task 8: feature-missing, decile, calibration, per-level delta, 3Oct held-out -------------------
def test_feature_missing_lists_every_set_side_by_side_with_n():
    ft = sp.simulate_trials(16, 6, seed=0)                        # f0-f7 Odor10sP test, f8-f15 Sensitivity
    ft.loc[ft.index[:5], "abd_speed_mean"] = np.nan               # 5 of fly f0's 6 trials
    m = sp.feature_missing(ft)
    assert m.set.unique().tolist() == list(sp.SET_NAMES)          # every set; the three Sensitivity sets side by side
    assert m.groupby(["set", "cohort"]).size().eq(2 * len(sp.STATE_FEATURES)).all()   # features + "_g" copies
    r = m.set_index(["set", "cohort", "feature"])
    k = r.loc[("both_pooled", "odor10sp", "abd_speed_mean")]
    assert (k.n_trials, k.n_flies, k.n_nan) == (48, 8, 5) and k.nan_frac == pytest.approx(5 / 48)
    for w in cd.SENSITIVITY_SETS:                                 # each set carries its own n
        d = ft[sp.set_mask(ft, f"unstarved_{w}")]
        k = r.loc[(f"unstarved_{w}", "sensitivity", "abd_speed_mean")]
        assert (k.n_trials, k.n_flies, k.n_nan) == (len(d), d.fly_id.nunique(), 0)
    e = r.loc[("heldout_3oct", "all", "abd_speed_mean")]          # no 3Oct rows: listed, not dropped
    assert e.n_trials == 0 and np.isnan(e.nan_frac)


def test_decile_bins_merge_tied_edges():
    b = sp.decile_bins(np.r_[np.zeros(60), np.linspace(0.1, 1, 40), np.nan])
    assert b[-1] == -1 and set(b[:60]) == {0} and b[:-1].max() < 9


def test_decile_table_pools_trials_and_greys_small_bins():
    df = pd.DataFrame(dict(panel="A", x=0.0, y=[1.0] * 10 + [0.0] * 10,
                           fly_id=["f0"] * 10 + [f"f{i}" for i in range(1, 6) for _ in range(2)]))
    r = sp.decile_table(df, "x", "y", "panel", n_boot=200).iloc[0]
    assert r.rate == pytest.approx(0.5)                 # mean of fly means would be 1/6
    assert r.n_flies == 6 and not r.floor_ok and np.isnan(r.ci_lo)


def test_decile_table_ci_brackets_rate():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(panel="A", x=rng.random(400), y=(rng.random(400) < 0.3).astype(float),
                           fly_id=np.repeat(np.arange(40), 10)))
    t = sp.decile_table(df, "x", "y", "panel", n_boot=300)
    ok = t[t.floor_ok]
    assert len(ok) and ((ok.ci_lo <= ok.rate) & (ok.rate <= ok.ci_hi)).all()


def test_calibration_table_bins_by_predicted_quantile():
    rng = np.random.default_rng(1)
    p = rng.random(4000)
    t = sp.calibration_table((rng.random(4000) < p).astype(float), p, np.repeat(np.arange(400), 10), n_boot=200)
    assert len(t) == 10 and (abs(t.rate - t.p_mean) < 0.12).all()


def test_split_delta_lists_every_level_and_reproduces_the_row():
    df = sp.simulate_trials(80, 12, beta_state=1.0, seed=8)
    df.loc[df.index[:10], "odor"] = "rare"                               # one fly, 10 trials: under the floor
    r = sp.evaluate_row(df, _row("primary_pooled"), n_repeats=2, n_boot=200, n_perm=0, keep_oof=True)
    levels = sorted(df.odor.unique()) + ["never-run"]
    t = sp.split_delta(r["oof"], r["P_model"], r["P_base"], "odor", levels=levels, n_boot=200)
    by = t.set_index("level")
    assert t.level.tolist() == levels + ["all"] and set(t.status) == {"ok", "underpowered"}
    assert by.loc["rare", "status"] == "underpowered" and by.loc["rare", "n_trials"] == 10
    assert np.isnan(by.loc["rare", "delta"]) and by.loc["never-run", "n_trials"] == 0
    assert (by.loc["all", "delta"], by.loc["all", "delta_lo"], by.loc["all", "delta_hi"]) == \
           pytest.approx((r["delta"], r["delta_lo"], r["delta_hi"]))     # the row's own draws: no refit
    assert set(sp.split_delta(r["oof"], None, None, "odor").status) == {"underpowered"}


def test_heldout_eval_statuses():
    train = sp.simulate_trials(80, 12, beta_state=1.0, seed=6)
    assert sp.heldout_eval(train, "both_pooled")["status"] == "no_3oct_rows"
    oct_ = sp.simulate_trials(40, 12, beta_state=1.0, seed=7).assign(cohort="3oct_july", starved=1.0)
    oct_["fly_id"] = "3oct/" + oct_.fly_id
    oct_["group"] = np.where(oct_.trial_pos % 2, "trained", "control")
    oct_.loc[oct_.trial_pos == 1, "odor"] = "july-only-odor"
    assert sp.heldout_eval(pd.concat([train, oct_.assign(responded=np.nan)]), "both_pooled")["status"] == "unscored"
    few = oct_[oct_.fly_id.isin(oct_.fly_id.unique()[:5])]
    assert sp.heldout_eval(pd.concat([train, few]), "both_pooled")["status"] == "underpowered"
    for w in cd.SENSITIVITY_SETS:
        r = sp.heldout_eval(pd.concat([train, oct_]), f"both_{w}", n_boot=200)
        assert r["status"] == "ok" and r["train_set"] == f"both_{w}" and r["n_unseen_odor"] == 40
        assert r["model_score"] > r["base_score"] and 0 <= r["model_lo"] <= r["model_hi"] <= 1
        assert len(r["oof"]) == len(oct_)
