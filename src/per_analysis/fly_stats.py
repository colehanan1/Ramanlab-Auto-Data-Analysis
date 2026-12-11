"""Fly-level resampling statistics (spec section 8).

The fly is the unit of inference: trials of one fly are never treated as
independent.  Every function here resamples or permutes whole flies.

* ``hier_counts``  -- the draw matrix ``C`` (int64, ``(n_boot, n_trials)``) behind
  ``hier_bootstrap``.  One seed gives one ``C`` for every ``stat``.
* ``hier_bootstrap`` -- resample flies, then trials within each sampled fly.
* ``hier_ci``      -- percentile interval of ``hier_bootstrap``.
* ``matched_shuffle_partner`` -- for each trial, a partner trial from a
  *different* fly in the same stratum (``-1`` when the stratum has no other fly).
* ``holm``         -- re-export of ``per_analysis.stats.holm``.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from per_analysis.stats import holm

__all__ = ["hier_counts", "hier_bootstrap", "hier_ci", "matched_shuffle_partner", "holm"]


def hier_counts(flies, *, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap draw counts, int64 ``(n_boot, n_trials)``.

    Per bootstrap: draw ``n_flies`` flies with replacement, then for each drawn
    fly draw as many of its own trials, with replacement, as it has.  Entry
    ``[b, i]`` is how often trial ``i`` is drawn in bootstrap ``b``.  Trials keep
    the order of ``flies``.  Deterministic for a given ``seed``.
    """
    flies = np.asarray(flies)
    n = flies.shape[0]
    labels, inv = np.unique(flies.astype(str), return_inverse=True)
    n_flies = labels.size
    order = np.argsort(inv, kind="stable")              # trial positions grouped by fly
    size = np.bincount(inv, minlength=n_flies)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_flies, size=(n_boot, n_flies))        # (B, F) sampled flies
    m_max = int(size.max()) if n_flies else 0
    u = rng.random((n_boot, n_flies, m_max))
    m = size[drawn][..., None]                                       # trials of each sampled fly
    pos = np.minimum((u * m).astype(np.int64), m - 1)
    valid = np.arange(m_max)[None, None, :] < m                      # positions past the count are masked
    trial = order[start[drawn][..., None] + pos]
    flat = (np.arange(n_boot)[:, None, None] * n + trial)[valid]
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.int64)


def hier_bootstrap(values, flies, stat: Callable = np.nanmean, *, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Hierarchical (fly, then trial) bootstrap of ``stat``.

    ``values`` is ``(trials,)`` or ``(trials, time)``; ``flies`` holds one label per
    trial.  Returns ``(n_boot,)`` / ``(n_boot, time)`` for the default ``np.nanmean``
    (a matrix-product fast path); any other ``stat(x, axis=0)`` is applied to each
    resampled set and the results are stacked, so ``(n_boot, *stat_shape)``.
    Both paths use the same ``hier_counts`` draw for a given ``seed``.
    """
    x = np.asarray(values, dtype=float)
    if x.shape[0] != len(flies):
        raise ValueError("values and flies must have one row per trial")
    C = hier_counts(flies, n_boot=n_boot, seed=seed)
    if stat is np.nanmean:
        fin = np.isfinite(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (C @ np.where(fin, x, 0.0)) / (C @ fin.astype(float))
    n = x.shape[0]
    idx = np.arange(n)
    return np.stack([np.asarray(stat(x[np.repeat(idx, C[b])], axis=0)) for b in range(n_boot)])


def hier_ci(values, flies, *, level: float = 0.95, **kw):
    """Percentile interval ``(lo, hi)`` of ``hier_bootstrap``; arrays for 2-D ``values``.

    An all-NaN column gives NaN.  ``kw`` goes to ``hier_bootstrap``.
    """
    boot = hier_bootstrap(values, flies, **kw)
    a = 50.0 * (1.0 - level)
    fin = np.isfinite(boot).any(axis=0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(boot, [a, 100.0 - a], axis=0)
    lo, hi = np.where(fin, lo, np.nan), np.where(fin, hi, np.nan)
    if np.ndim(lo) == 0:
        return float(lo), float(hi)
    return lo, hi


def matched_shuffle_partner(trials: pd.DataFrame, by: Sequence[str] = ("cohort", "phase", "odor"),
                            *, seed: int = 0) -> np.ndarray:
    """For each trial (row), the position of a random trial of a *different fly* in its stratum.

    Strata are the groups of ``by`` (NaN forms its own group).  Returns int64
    positions into ``trials``; ``-1`` where the stratum holds no other fly.
    Needs a ``fly_id`` column and every ``by`` column (``KeyError`` names a missing one).
    """
    by = list(by)
    for c in ["fly_id", *by]:
        if c not in trials.columns:
            raise KeyError(c)
    n = len(trials)
    out = np.full(n, -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    fly = trials["fly_id"].astype(str).to_numpy()
    for _, pos in trials.groupby(by, dropna=False).indices.items():
        pos = np.asarray(pos)
        f = fly[pos]
        if np.unique(f).size < 2:
            continue
        for i, p in enumerate(pos):
            cand = pos[f != f[i]]
            out[p] = cand[rng.integers(cand.size)]
    return out
