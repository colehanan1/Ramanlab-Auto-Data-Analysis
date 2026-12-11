"""Tests for per_analysis.motifs (P: unsupervised movement motifs)."""
import numpy as np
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
