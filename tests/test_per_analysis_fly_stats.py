"""per_analysis.fly_stats: fly-level resampling statistics (spec §8) with known-answer tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from per_analysis import fly_stats as fs, stats


def _nested(rng, n_flies=30, m=8, fly_sd=1.0, trial_sd=1.0, mu=0.0):
    flies = np.repeat(np.arange(n_flies), m).astype(str)
    y = mu + np.repeat(rng.normal(0, fly_sd, n_flies), m) + rng.normal(0, trial_sd, n_flies * m)
    return y, flies


def test_hier_bootstrap_shapes_and_draws_only_observed_values():
    b = fs.hier_bootstrap(np.array([[1.0, np.nan], [3.0, 4.0]]), np.array(["a", "b"]), n_boot=50, seed=0)
    assert b.shape == (50, 2)
    assert set(np.unique(b[:, 0])) <= {1.0, 2.0, 3.0}
    assert set(np.unique(b[np.isfinite(b[:, 1]), 1])) <= {4.0}
    assert fs.hier_bootstrap(np.arange(6.0), np.array(list("aabbcc")), n_boot=7, seed=1).shape == (7,)


def test_fast_path_equals_a_generic_stat_with_the_same_seed():
    y, f = _nested(np.random.default_rng(3), n_flies=6, m=4)
    a = fs.hier_bootstrap(y, f, n_boot=200, seed=5)
    assert np.array_equal(a, fs.hier_bootstrap(y, f, n_boot=200, seed=5))
    slow = fs.hier_bootstrap(y, f, stat=lambda x, axis=0: np.nanmean(x, axis=axis), n_boot=200, seed=5)
    assert np.allclose(a, slow)


def test_hier_counts_are_the_draws_behind_hier_bootstrap():
    y, f = _nested(np.random.default_rng(2), n_flies=5, m=3)
    c = fs.hier_counts(f, n_boot=50, seed=4)
    assert c.shape == (50, 15) and c.dtype == np.int64
    assert np.array_equal(c, fs.hier_counts(f, n_boot=50, seed=4))
    assert np.allclose(fs.hier_bootstrap(y, f, n_boot=50, seed=4), (c @ y) / c.sum(axis=1))
    per_fly = np.stack([c[:, f == k].sum(axis=1) for k in np.unique(f)], axis=1)
    assert (per_fly % 3 == 0).all() and (c.sum(axis=1) == 15).all()   # whole flies, each with its 3 draws


def test_generic_stat_may_return_any_shape():
    # Consumer request Q-13: the generic path stacks whatever the stat returns.
    y, f = _nested(np.random.default_rng(6), n_flies=4, m=3)
    mm = fs.hier_bootstrap(y, f, stat=lambda x, axis=0: np.array([np.min(x, axis=axis), np.max(x, axis=axis)]),
                           n_boot=30, seed=0)
    assert mm.shape == (30, 2) and (mm[:, 0] <= mm[:, 1]).all()
    xy = np.column_stack([y, -y])
    outer = fs.hier_bootstrap(xy, f, stat=lambda x, axis=0: np.outer(x.mean(axis=axis), x.mean(axis=axis)),
                              n_boot=7, seed=0)
    assert outer.shape == (7, 2, 2)


def test_hier_ci_covers_95_percent_and_a_trial_bootstrap_under_covers():
    # Known answer (acceptance 5): 400 data sets of 30 flies x 8 trials, fly SD 1, trial SD 1, true mean 0.
    rng = np.random.default_rng(0)
    hits_h = hits_t = 0
    for _ in range(400):
        y, f = _nested(rng)
        lo, hi = fs.hier_ci(y, f, n_boot=1000, seed=int(rng.integers(1 << 31)))
        hits_h += lo <= 0.0 <= hi
        tb = rng.choice(y, size=(1000, y.size)).mean(axis=1)       # trials as if independent: wrong unit
        tlo, thi = np.percentile(tb, [2.5, 97.5])
        hits_t += tlo <= 0.0 <= thi
    assert 0.92 <= hits_h / 400 <= 0.98
    assert hits_t / 400 < 0.85


def test_hier_ci_on_time_series_gives_one_interval_per_sample():
    y = np.tile(np.arange(5.0), (12, 1)) + np.repeat(np.arange(4.0), 3)[:, None]
    lo, hi = fs.hier_ci(y, np.repeat(list("abcd"), 3), n_boot=300, seed=0)
    assert lo.shape == hi.shape == (5,) and np.all(lo <= hi)


def test_matched_shuffle_partner_picks_another_fly_in_the_same_stratum():
    tr = pd.DataFrame({"fly_id": ["f1", "f1", "f2", "f2", "f3", "f3"], "cohort": "c", "phase": "testing",
                       "odor": ["o1", "o2"] * 3})
    p = fs.matched_shuffle_partner(tr, seed=0)
    assert p.dtype.kind == "i" and ((p >= 0) & (p < 6)).all()
    assert (tr["fly_id"].to_numpy()[p] != tr["fly_id"].to_numpy()).all()
    assert (tr["odor"].to_numpy()[p] == tr["odor"].to_numpy()).all()


def test_matched_shuffle_partner_marks_strata_without_another_fly():
    tr = pd.DataFrame({"fly_id": ["f1", "f1", "f2"], "cohort": "c", "phase": "testing", "odor": ["o1", "o9", "o1"]})
    assert fs.matched_shuffle_partner(tr, seed=0).tolist() == [2, -1, 0]
    with pytest.raises(KeyError, match="odor"):
        fs.matched_shuffle_partner(tr.drop(columns="odor"))


def test_matched_shuffle_partner_never_returns_the_same_fly_at_scale():
    rng = np.random.default_rng(1)
    tr = pd.DataFrame({"fly_id": rng.integers(0, 40, 2000).astype(str), "cohort": "c",
                       "phase": rng.choice(["pretest", "testing"], 2000), "odor": rng.choice(list("abcdefg"), 2000)})
    p = fs.matched_shuffle_partner(tr, seed=0)
    ok = p >= 0
    assert ok.mean() > 0.99 and (tr["fly_id"].to_numpy()[p[ok]] != tr["fly_id"].to_numpy()[ok]).all()


def test_holm_is_re_exported():
    assert fs.holm is stats.holm
