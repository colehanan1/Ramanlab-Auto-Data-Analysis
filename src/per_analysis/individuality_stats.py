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


# --------------------------------------------------------------------------
# Task 2: resampling engine, simulator, known-R calibration
# --------------------------------------------------------------------------
DESIGN_COLUMNS = ("dataset", "batch_id", "fly_id", "phase", "trial_num", "trial_pos", "odor")


def design_codes(df: pd.DataFrame) -> dict:
    """Integer codes for the resampling engine.

    ``strata`` is one stimulus presentation (batch, phase, trial number): a
    batch's flies are filmed together, so they share odor and moment and fly
    labels may only be exchanged inside it.  ``boot`` is the dataset, inside
    which whole flies are redrawn.
    """
    strata = (df["batch_id"].astype(str) + "|" + df["phase"].astype(str) + "|"
              + df["trial_num"].astype(str))
    return dict(fly=pd.factorize(df["fly_id"])[0].astype(int),
                batch=pd.factorize(df["batch_id"])[0].astype(int),
                strata=pd.factorize(strata)[0].astype(int),
                boot=pd.factorize(df["dataset"])[0].astype(int))


def permuted_flies(fly: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle fly labels among the rows of each stratum (vectorised)."""
    fly = np.asarray(fly)
    strata = np.asarray(strata)
    base = np.argsort(strata, kind="stable")
    shuf = np.lexsort((rng.random(len(fly)), strata))
    out = np.empty_like(fly)
    out[base] = fly[shuf]
    return out


def boot_rows(fly, batch, stratum, rng):
    """Whole-fly bootstrap draw -> ``(rows, new_fly, new_batch)``.

    Within each stratum value (dataset) as many flies are drawn, with
    replacement, as the stratum holds.  A drawn fly keeps all its rows in their
    original order and gets a new consecutive fly code.  The first copy of a fly
    keeps its batch; every further copy goes to a fresh batch, so twins do not
    masquerade as batch variance.  Trials within a fly are never resampled.
    """
    fly = np.asarray(fly)
    stratum = np.asarray(stratum)
    has_batch = batch is not None
    if has_batch:
        batch = np.asarray(batch)
    flies = np.unique(fly)
    first_row = np.array([np.flatnonzero(fly == f)[0] for f in flies])
    fly_rows = {f: np.flatnonzero(fly == f) for f in flies}
    next_batch = int(batch.max()) + 1 if has_batch else 0
    rows_l, nf_l, nb_l = [], [], []
    seen: set = set()
    code = 0
    for s in np.unique(stratum):
        members = flies[stratum[first_row] == s]
        drawn = rng.choice(members, size=len(members), replace=True)
        for f in drawn:
            r = fly_rows[f]
            rows_l.append(r)
            nf_l.append(np.full(len(r), code))
            if has_batch:
                if f in seen:
                    nb_l.append(np.full(len(r), next_batch))
                    next_batch += 1
                else:
                    nb_l.append(batch[r])
            seen.add(f)
            code += 1
    rows = np.concatenate(rows_l)
    nf = np.concatenate(nf_l)
    nb = np.concatenate(nb_l) if has_batch else None
    return rows, nf, nb


def _nan_repeat(fit: dict) -> dict:
    out = {k: fit[k] for k in ("R", "v_fly", "v_batch", "v_resid", "gamma")}
    out.update(ci_lo=np.nan, ci_hi=np.nan, boot=[], null_median=np.nan, null_q95=np.nan,
               p_perm=np.nan, cat_lo=[], cat_hi=[], n_boot=0, n_perm=0)
    return out


def repeatability(y, X, fly, batch, *, strata, boot_stratum, n_boot=1000, n_perm=999, seed=0) -> dict:
    """Adjusted repeatability with a whole-fly bootstrap CI and a stratified
    fly-label permutation null.  Permuted fits are fitted exactly like the
    observed fit (same starts, no warm start), which keeps the test exact."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    fly = np.asarray(fly, dtype=int)
    batch = None if batch is None else np.asarray(batch, dtype=int)
    fit = fit_reml(y, X, fly, batch)
    if not np.isfinite(fit["R"]):
        return _nan_repeat(fit)
    out = {k: fit[k] for k in ("R", "v_fly", "v_batch", "v_resid", "gamma")}
    out.update(ci_lo=np.nan, ci_hi=np.nan, boot=[], null_median=np.nan, null_q95=np.nan,
               p_perm=np.nan, cat_lo=[], cat_hi=[], n_boot=int(n_boot), n_perm=int(n_perm))
    if n_boot > 0:
        rng = np.random.default_rng([seed, 0])
        boots = []
        for _ in range(int(n_boot)):
            rows, nf, nb = boot_rows(fly, batch, boot_stratum, rng)
            f = fit_reml(y[rows], full_rank(X[rows]), nf, nb, starts=[fit["gamma"]])
            boots.append(float(f["R"]))
        out["boot"] = boots
        if np.isfinite(boots).any():
            out["ci_lo"], out["ci_hi"] = (float(v) for v in np.nanpercentile(boots, [2.5, 97.5]))
    if n_perm > 0:
        rng = np.random.default_rng([seed, 1])
        k = int(fly.max()) + 1
        perm_R, perm_means = [], []
        for _ in range(int(n_perm)):
            pf = permuted_flies(fly, strata, rng)
            f = fit_reml(y, X, pf, batch)
            perm_R.append(float(f["R"]))
            m = np.bincount(pf, weights=y, minlength=k) / np.maximum(np.bincount(pf, minlength=k), 1)
            perm_means.append(np.sort(m[np.bincount(pf, minlength=k) > 0])[::-1])
        pr = np.asarray(perm_R)
        ok = np.isfinite(pr)
        out["p_perm"] = float((1 + np.sum(pr[ok] >= fit["R"] - 1e-12)) / (1 + ok.sum()))
        if ok.any():
            out["null_median"] = float(np.percentile(pr[ok], 50))
            out["null_q95"] = float(np.percentile(pr[ok], 95))
        pm = np.vstack(perm_means)
        out["cat_lo"] = [float(v) for v in np.percentile(pm, 2.5, axis=0)]
        out["cat_hi"] = [float(v) for v in np.percentile(pm, 97.5, axis=0)]
    return out


def icc1(values: np.ndarray, flies: np.ndarray) -> float:
    """ICC(1) of a 0/1 outcome: one-way ANOVA by fly on the observed scale,
    ``(MSB - MSW) / (MSB + (n0 - 1) MSW)`` with the unbalanced ``n0``.
    NaN when there are fewer than two flies or the denominator is 0 (a
    constant outcome is never 1.0)."""
    y = np.asarray(values, dtype=float)
    f = np.asarray(flies)
    codes = pd.factorize(f)[0]
    k = int(codes.max()) + 1 if len(codes) else 0
    N = len(y)
    if k < 2 or N <= k:
        return float("nan")
    n = np.bincount(codes, minlength=k).astype(float)
    m = np.bincount(codes, weights=y, minlength=k) / n
    grand = y.mean()
    msb = float(np.sum(n * (m - grand) ** 2) / (k - 1))
    msw = float(np.sum((y - m[codes]) ** 2) / (N - k))
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    if not np.isfinite(den) or abs(den) < 1e-12:
        return float("nan")
    return float((msb - msw) / den)


def dispersion_ratio(values: np.ndarray, flies: np.ndarray) -> float:
    """Kain-style overdispersion: variance of per-fly rates over the binomial
    expectation ``pbar (1 - pbar) mean(1/n_i)``.  NaN when ``pbar`` is 0 or 1
    or there are fewer than two flies."""
    y = np.asarray(values, dtype=float)
    codes = pd.factorize(np.asarray(flies))[0]
    k = int(codes.max()) + 1 if len(codes) else 0
    if k < 2:
        return float("nan")
    n = np.bincount(codes, minlength=k).astype(float)
    p = np.bincount(codes, weights=y, minlength=k) / n
    pbar = y.mean()
    if pbar <= 0 or pbar >= 1:
        return float("nan")
    return float(np.var(p, ddof=1) / (pbar * (1 - pbar) * np.mean(1.0 / n)))


def binary_repeatability(values, fly, *, strata, boot_stratum, n_boot=1000, n_perm=999, seed=0) -> dict:
    """ICC(1) with a whole-fly bootstrap CI, and the Kain-style overdispersion
    test against a within-stimulus fly-label permutation null (response rates
    differ by odor, so a common-p binomial null would be wrong)."""
    y = np.asarray(values, dtype=float)
    fly = np.asarray(fly, dtype=int)
    out = dict(ICC1=icc1(y, fly), ci_lo=np.nan, ci_hi=np.nan, boot=[], null_median=np.nan,
               null_q95=np.nan, disp_ratio=dispersion_ratio(y, fly), disp_null_median=np.nan,
               p_perm=np.nan, n_boot=int(n_boot), n_perm=int(n_perm))
    if not np.isfinite(out["ICC1"]):
        return out
    if n_boot > 0:
        rng = np.random.default_rng([seed, 0])
        boots = []
        for _ in range(int(n_boot)):
            rows, nf, _nb = boot_rows(fly, None, boot_stratum, rng)
            boots.append(icc1(y[rows], nf))
        out["boot"] = boots
        if np.isfinite(boots).any():
            out["ci_lo"], out["ci_hi"] = (float(v) for v in np.nanpercentile(boots, [2.5, 97.5]))
    if n_perm > 0:
        rng = np.random.default_rng([seed, 1])
        icc_null, d_null = [], []
        for _ in range(int(n_perm)):
            pf = permuted_flies(fly, strata, rng)
            icc_null.append(icc1(y, pf))
            d_null.append(dispersion_ratio(y, pf))
        icc_null, d_null = np.asarray(icc_null), np.asarray(d_null)
        ok = np.isfinite(d_null)
        if np.isfinite(out["disp_ratio"]) and ok.any():
            out["p_perm"] = float((1 + np.sum(d_null[ok] >= out["disp_ratio"] - 1e-12)) / (1 + ok.sum()))
            out["disp_null_median"] = float(np.median(d_null[ok]))
        oki = np.isfinite(icc_null)
        if oki.any():
            out["null_median"] = float(np.percentile(icc_null[oki], 50))
            out["null_q95"] = float(np.percentile(icc_null[oki], 95))
    return out


def make_design(n_batches: int, flies_per_batch: int, n_trials: int, *, n_odors: int = 8,
                n_datasets: int = 1, seed: int = 0) -> pd.DataFrame:
    """Synthetic session layout: batches round-robin over datasets, one odor order
    per batch shared by its flies."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_batches):
        ds = f"ds{i % n_datasets}"
        bid = f"{ds}/b{i:02d}"
        order = rng.permutation(n_odors)
        for f in range(flies_per_batch):
            for t in range(1, n_trials + 1):
                rows.append((ds, bid, f"{bid}/fly{f + 1}", "testing", t, t,
                             f"o{order[(t - 1) % n_odors]}"))
    return pd.DataFrame(rows, columns=list(DESIGN_COLUMNS))


def simulate_nested(design: pd.DataFrame, r: float, *, v_batch: float = 0.1, seed: int = 0,
                    value: str = "y") -> pd.DataFrame:
    """Copy of ``design`` with ``value`` = batch N(0, v_batch) + fly N(0, r) +
    row N(0, 1 - r - v_batch); the true adjusted repeatability is ``r``."""
    if r + v_batch >= 1:
        raise ValueError("r + v_batch must be < 1")
    rng = np.random.default_rng(seed)
    out = design.copy()
    b, bi = np.unique(out["batch_id"], return_inverse=True)
    f, fi = np.unique(out["fly_id"], return_inverse=True)
    ub = rng.normal(0, np.sqrt(v_batch), len(b))
    uf = rng.normal(0, np.sqrt(r), len(f))
    out[value] = ub[bi] + uf[fi] + rng.normal(0, np.sqrt(1 - r - v_batch), len(out))
    return out


def calibration_run(design, r, *, fixed, n_sims=100, n_boot_sims=50, n_boot=200, n_perm=19,
                    seed=0) -> dict:
    """Recovery of a known R: bias, bootstrap-CI coverage and permutation
    rejection rate (the false-positive rate at r = 0, power above)."""
    c = design_codes(design)
    X = design_matrix(design, list(fixed))
    est, cover, rej = [], [], []
    for s in range(int(n_sims)):
        y = simulate_nested(design, r, seed=seed + s)["y"].to_numpy()
        nb = int(n_boot) if s < n_boot_sims else 0
        res = repeatability(y, X, c["fly"], c["batch"], strata=c["strata"],
                            boot_stratum=c["boot"], n_boot=nb, n_perm=n_perm, seed=seed + s)
        est.append(res["R"])
        if nb > 0 and np.isfinite(res["ci_lo"]):
            cover.append(res["ci_lo"] <= r <= res["ci_hi"])
        if np.isfinite(res["p_perm"]):
            rej.append(res["p_perm"] <= 0.05)
    est = np.asarray(est, dtype=float)
    return dict(true_R=float(r), n_sims=int(n_sims), mean_R=float(np.nanmean(est)),
                sd_R=float(np.nanstd(est, ddof=1)) if len(est) > 1 else float("nan"),
                bias=float(np.nanmean(est) - r),
                coverage=float(np.mean(cover)) if cover else float("nan"),
                n_cov_sims=int(min(n_boot_sims, n_sims)),
                reject_rate=float(np.mean(rej)) if rej else float("nan"), n_perm=int(n_perm))


def spearman_brown(r: float) -> float:
    """Step a half-test correlation up to the full-length reliability: ``2r / (1 + r)``."""
    return 2.0 * r / (1.0 + r)
