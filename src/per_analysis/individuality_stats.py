"""Data-free statistics for branch O (fly individuality within a session).

Task 1: a fast nested REML (fly random intercept + optional batch variance
component) built on sufficient statistics, so one likelihood evaluation costs
k x (p+1) numbers instead of an n x n solve.  Checked against statsmodels
``MixedLM`` in the tests; statsmodels is never imported here.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import linalg, optimize

_RANK_TOL = 1e-10
_GAMMA_MAX = 1e4


def full_rank(X: np.ndarray) -> np.ndarray:
    """Keep the linearly independent columns of ``X`` in their original order."""
    X = np.asarray(X, dtype=float)
    if X.shape[1] == 0:
        return X
    _, R, piv = linalg.qr(X, pivoting=True, mode="economic")
    d = np.abs(np.diag(R))
    keep = np.sort(piv[d > _RANK_TOL * d[0]]) if d[0] > 0 else np.array([0])
    return X[:, keep]


def design_matrix(df: pd.DataFrame, fixed: Sequence[str]) -> np.ndarray:
    """Intercept first, then numeric columns as floats and other columns as
    drop-first dummies; constant columns are dropped, then the rank is trimmed."""
    cols = [np.ones(len(df))]
    for name in fixed:
        s = df[name]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.to_numpy(dtype=float)
            if np.ptp(v) > 0:
                cols.append(v)
        else:
            d = pd.get_dummies(s.astype(str), drop_first=True, dtype=float)
            for c in d.columns:
                v = d[c].to_numpy()
                if np.ptp(v) > 0:
                    cols.append(v)
    return full_rank(np.column_stack(cols))


def _nan_fit(has_batch: bool) -> dict:
    return dict(v_fly=np.nan, v_batch=np.nan if has_batch else 0.0, v_resid=np.nan,
                R=np.nan, gamma=(np.nan,) * (2 if has_batch else 1), nll=np.nan, converged=False)


def fit_reml(y, X, fly, batch=None, *, starts=None) -> dict:
    """Profiled REML for y = X b + u_fly [+ u_batch] + e.

    ``fly`` and ``batch`` are int codes from 0.  Returns the variance components,
    ``R = v_fly / (v_fly + v_batch + v_resid)``, the optimum ``gamma`` (variance
    components relative to the residual), the negative REML log-likelihood (up
    to a constant) and whether the optimiser converged.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    fly = np.asarray(fly, dtype=int)
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    has_batch = batch is not None
    n, p = X.shape
    k = int(fly.max()) + 1
    if has_batch:
        batch = np.asarray(batch, dtype=int)
        fb = np.full(k, -1)
        fb[fly] = batch
        if (fb[fly] != batch).any():
            raise ValueError("a fly appears in more than one batch")
        nb = int(batch.max()) + 1
    if np.ptp(y) == 0 or n - p <= 0:
        return _nan_fit(has_batch)

    M = np.column_stack([X, y])
    G0 = M.T @ M
    S = np.zeros((k, p + 1))
    np.add.at(S, fly, M)
    n_f = np.bincount(fly, minlength=k).astype(float)
    if has_batch:
        B = np.zeros((nb, k))
        B[fb[np.unique(fly)], np.unique(fly)] = 1.0

    def nll(g):
        gf = g[0]
        w = 1.0 / (1.0 + gf * n_f)
        G = G0 - S.T @ (S * (gf * w)[:, None])
        logdet = np.log1p(gf * n_f).sum()
        if has_batch:
            gb = g[1]
            U = B @ (S * w[:, None])
            s = B @ (n_f * w)
            G = G - U.T @ (U * (gb / (1.0 + gb * s))[:, None])
            logdet += np.log1p(gb * s).sum()
        A, c = G[:p, :p], G[:p, p]
        try:
            cf = linalg.cho_factor(A, lower=True)
            Ac = linalg.cho_solve(cf, c)
            logdetA = 2.0 * np.log(np.diag(cf[0])).sum()
        except linalg.LinAlgError:
            return np.inf
        q = G[p, p] - c @ Ac
        if not np.isfinite(q) or q <= 0:
            return np.inf
        return 0.5 * (logdet + logdetA + (n - p) * np.log(q))

    d = 2 if has_batch else 1
    if starts is None:
        starts = [(0.1,) * d, (1.0,) * d]
    best = None
    for s0 in starts:
        res = optimize.minimize(nll, np.asarray(s0, dtype=float), method="L-BFGS-B",
                                bounds=[(0.0, _GAMMA_MAX)] * d)
        if best is None or res.fun < best.fun:
            best = res
    if not np.isfinite(best.fun):
        return _nan_fit(has_batch)
    g = best.x
    # q at the optimum -> residual variance
    gf = g[0]
    w = 1.0 / (1.0 + gf * n_f)
    G = G0 - S.T @ (S * (gf * w)[:, None])
    if has_batch:
        U = B @ (S * w[:, None])
        s = B @ (n_f * w)
        G = G - U.T @ (U * (g[1] / (1.0 + g[1] * s))[:, None])
    A, c = G[:p, :p], G[:p, p]
    q = G[p, p] - c @ np.linalg.solve(A, c)
    sigma2 = q / (n - p)
    v_fly = float(g[0] * sigma2)
    v_batch = float(g[1] * sigma2) if has_batch else 0.0
    tot = v_fly + v_batch + sigma2
    return dict(v_fly=v_fly, v_batch=v_batch, v_resid=float(sigma2),
                R=float(v_fly / tot) if tot > 0 else np.nan,
                gamma=tuple(float(x) for x in g), nll=float(best.fun),
                converged=bool(best.success))
