"""Fly-level resampling statistics (spec section 8).

The fly is the unit of inference: trials of one fly are never treated as
independent.  Every function here resamples or permutes whole flies.

* ``hier_counts``  -- the draw matrix ``C`` (int64, ``(n_boot, n_trials)``) behind
  ``hier_bootstrap``.  One seed gives one ``C`` for every ``stat``.
* ``hier_bootstrap`` -- resample flies, then trials within each sampled fly.
* ``hier_ci``      -- percentile interval of ``hier_bootstrap``.
* ``matched_shuffle_partner`` -- for each trial, a partner trial from a
  *different* fly in the same stratum (``-1`` when the stratum has no other fly).
* ``fly_perm_test`` -- two-group fly-level label permutation (optionally within strata).
* ``fly_sign_flip`` -- fly-level sign flip of the pooled mean against 0.
* ``cluster_perm_test`` -- cluster-mass test over time (sign flip or label permutation of flies).
* ``holm``         -- re-export of ``per_analysis.stats.holm``.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from per_analysis.stats import holm

__all__ = ["hier_counts", "hier_bootstrap", "hier_ci", "matched_shuffle_partner", "fly_perm_test",
           "fly_sign_flip", "cluster_perm_test", "holm"]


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


_EPS = 1e-12


def _fly_index(flies):
    """(unique labels, per-trial index into them)."""
    return np.unique(np.asarray(flies).astype(str), return_inverse=True)


def _per_fly_constant(values, inv, n_flies, what):
    """One value per fly from a per-trial array; ValueError when it varies within a fly."""
    v = np.asarray(values).astype(str)
    first = np.empty(n_flies, dtype=v.dtype)
    first[inv[::-1]] = v[::-1]
    if not np.array_equal(first[inv], v):
        raise ValueError(f"{what} must be constant within a fly (found a fly with more than one value)")
    return first


def fly_perm_test(values, flies, labels, *, stat=None, n_perm: int = 5000, strata=None, seed: int = 0) -> float:
    """Two-sided fly-level permutation p for a two-group difference.

    ``labels`` (two distinct values, constant within a fly) are permuted among
    flies, within ``strata`` when given (also constant within a fly), so trials of
    one fly always travel together.  Default statistic: pooled mean of the second
    sorted label minus pooled mean of the first (NaN trials ignored).  ``stat(values,
    is_b) -> float`` replaces it; ``is_b`` is a per-trial boolean.
    p = (1 + #{|null| >= |obs|}) / (n_perm + 1).  NaN when the observed statistic is NaN.
    """
    x = np.asarray(values, dtype=float)
    uf, inv = _fly_index(flies)
    F = uf.size
    lab = _per_fly_constant(labels, inv, F, "labels")
    levels = np.unique(lab)
    if levels.size != 2:
        raise ValueError(f"labels must have exactly 2 distinct values, found {levels.size}")
    is_b = lab == levels[1]
    st = np.zeros(F, dtype=int) if strata is None else np.unique(
        _per_fly_constant(strata, inv, F, "strata"), return_inverse=True)[1]
    rng = np.random.default_rng(seed)
    keys = rng.random((n_perm, F))
    perm_b = np.empty((n_perm, F), dtype=bool)
    for g in np.unique(st):
        idx = np.flatnonzero(st == g)
        order = np.argsort(keys[:, idx], axis=1)
        perm_b[:, idx] = is_b[idx][order]
    if stat is None:
        fin = np.isfinite(x)
        S = np.bincount(inv, weights=np.where(fin, x, 0.0), minlength=F)
        N = np.bincount(inv, weights=fin.astype(float), minlength=F)

        def diff(B):
            B = B.astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                return (B @ S) / (B @ N) - ((1 - B) @ S) / ((1 - B) @ N)
        obs = float(diff(is_b[None, :])[0])
        null = diff(perm_b)
    else:
        obs = float(stat(x, is_b[inv]))
        null = np.array([stat(x, perm_b[k][inv]) for k in range(n_perm)], dtype=float)
    if not np.isfinite(obs):
        return float("nan")
    return float((1 + np.sum(np.abs(null) >= abs(obs) - _EPS)) / (n_perm + 1))


def fly_sign_flip(values, flies, *, n_perm: int = 5000, seed: int = 0) -> float:
    """Two-sided fly-level sign-flip p of the pooled mean against 0.

    All trials of a fly flip together.  With ``2**n_flies <= n_perm`` every sign
    pattern is enumerated (p = #{|stat| >= |obs|} / 2**n_flies); otherwise Monte
    Carlo with the add-one rule.  NaN trials are ignored.
    """
    x = np.asarray(values, dtype=float)
    uf, inv = _fly_index(flies)
    F = uf.size
    fin = np.isfinite(x)
    S = np.bincount(inv, weights=np.where(fin, x, 0.0), minlength=F)
    n = fin.sum()
    if n == 0:
        return float("nan")
    obs = abs(S.sum())
    if F < 63 and 2 ** F <= n_perm:
        bits = (np.arange(2 ** F)[:, None] >> np.arange(F)[None, :]) & 1
        null = np.abs((1 - 2 * bits) @ S)
        return float(np.sum(null >= obs - _EPS * max(1.0, n)) / 2 ** F)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, F))
    null = np.abs(signs @ S)
    return float((1 + np.sum(null >= obs - _EPS * max(1.0, n))) / (n_perm + 1))


def _run_masses(z, over):
    """Cluster mass at the last sample of each run of ``over`` (0 elsewhere); rows are independent."""
    c = np.cumsum(np.where(over, z, 0.0), axis=1)
    prev = np.pad(over, ((0, 0), (1, 0)))[:, :-1]
    start = over & ~prev
    end = over & ~np.pad(over, ((0, 0), (0, 1)))[:, 1:]
    before = c - np.where(over, z, 0.0)                     # cumulative sum just before sample t
    T = z.shape[1]
    idx = np.maximum.accumulate(np.where(start, np.arange(T)[None, :], 0), axis=1)
    base = np.take_along_axis(before, idx, axis=1)
    return np.where(end, c - base, 0.0)


def cluster_perm_test(a, flies_a, b=None, flies_b=None, *, n_perm: int = 2000, threshold=None, tail: int = 0,
                      seed: int = 0) -> list:
    """Cluster-mass permutation test over time with the fly as the unit.

    ``a`` is ``(trials, samples)`` and ``flies_a`` one label per trial.
    One-sample (``b is None``): fly-level sign flips of the pooled mean.  Paired (``b``
    given, no ``flies_b``): rows of ``b`` align with ``a``; test ``a - b``.  Two-sample
    (both given): fly labels permuted among flies, statistic = pooled mean(b) - mean(a);
    a fly in both groups raises ``ValueError``.

    Per sample the statistic is divided by its SD over all labellings (identity + ``n_perm``
    random) to give z; clusters are maximal runs of z above ``threshold`` (default 1.959964
    for ``tail`` 0, 1.644854 for ``tail`` +1/-1; tail 0 uses same-sign |z| runs, tail -1
    below -threshold).  A NaN statistic ends a run.  Cluster mass = sum of z over the run;
    p = (1 + #{null max mass >= mass}) / (n_perm + 1), where the null takes, per labelling,
    the largest mass (|mass| for tail 0, -mass for tail -1; 0 if no cluster).  This controls
    the family-wise error over the window.

    Returns a list of dicts ``start``, ``stop`` (sample indices, ``stop`` exclusive), ``mass``
    (signed) and ``p``, sorted by ``start``.  A cluster supports
    "differs somewhere in this window", not an onset or offset at its edges.
    """
    if tail not in (-1, 0, 1):
        raise ValueError("tail must be -1, 0 or +1")
    A = np.asarray(a, dtype=float)
    fa = np.asarray(flies_a).astype(str)
    two_sample = b is not None and flies_b is not None
    if b is not None and not two_sample:
        A = A - np.asarray(b, dtype=float)
    if two_sample:
        B = np.asarray(b, dtype=float)
        fb = np.asarray(flies_b).astype(str)
        if np.intersect1d(fa, fb).size:
            raise ValueError("a fly appears in both groups; use the paired form instead")
        X = np.vstack([A, B])
        fl = np.concatenate([fa, fb])
    else:
        X, fl = A, fa
    uf, inv = np.unique(fl, return_inverse=True)
    F = uf.size
    fin = np.isfinite(X)
    S = np.zeros((F, X.shape[1]))
    N = np.zeros((F, X.shape[1]))
    np.add.at(S, inv, np.where(fin, X, 0.0))
    np.add.at(N, inv, fin.astype(float))
    rng = np.random.default_rng(seed)
    K = n_perm + 1
    with np.errstate(invalid="ignore", divide="ignore"):
        if two_sample:
            is_b = np.isin(uf, np.unique(fb))
            G = np.empty((K, F))
            G[0] = is_b
            order = np.argsort(rng.random((n_perm, F)), axis=1)
            G[1:] = is_b[order]
            stat = (G @ S) / (G @ N) - ((1 - G) @ S) / ((1 - G) @ N)
        else:
            sg = np.empty((K, F))
            sg[0] = 1.0
            sg[1:] = rng.choice([-1.0, 1.0], size=(n_perm, F))
            stat = (sg @ S) / N.sum(axis=0)[None, :]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(stat, axis=0)
        z = np.where(sd > 0, stat / np.where(sd > 0, sd, 1.0), np.where(np.isnan(stat), np.nan, 0.0))
    thr = threshold if threshold is not None else (1.959964 if tail == 0 else 1.644854)
    zz = np.nan_to_num(z, nan=0.0)
    ok = np.isfinite(z)
    pos = (z > thr) & ok
    neg = (z < -thr) & ok
    if tail == 1:
        neg = np.zeros_like(neg)
    if tail == -1:
        pos = np.zeros_like(pos)
    mp = _run_masses(zz, pos) if tail != -1 else np.zeros_like(zz)
    mn = _run_masses(-zz, neg) if tail != 1 else np.zeros_like(zz)   # positive magnitudes
    null = np.maximum(mp.max(axis=1), mn.max(axis=1))[1:]
    out = []
    for sign, over, masses in ((1, pos[0], mp[0]), (-1, neg[0], mn[0])):
        t = 0
        T = over.size
        while t < T:
            if not over[t]:
                t += 1
                continue
            s = t
            while t < T and over[t]:
                t += 1
            mag = float(masses[t - 1])
            p = (1 + np.sum(null >= mag - _EPS)) / (n_perm + 1)
            out.append({"start": s, "stop": t, "mass": sign * mag, "p": float(p)})
    return sorted(out, key=lambda c: c["start"])
