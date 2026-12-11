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
