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
