"""R: abdomen-PER phase portraits (spec section 15), pure functions with no file I/O.

Axes and display rule
    A portrait draws one cohort's trajectory with x = abdomen tip distance (median across
    trials) and y = PER (mean across trials), both in eye widths. Cohort curves pool trials;
    a per-fly average is never averaged again.

Loop area and chord closure
    ``signed_area`` is the shoelace area of the trajectory over a window, with the chord from
    the last sample back to the first closing the loop. It is positive for a counter-clockwise
    loop (x leading y) and negative for a clockwise loop. A trajectory with any non-finite
    point has no area (NaN): points are never dropped, because dropping changes the polygon.

Deflection sign and the lead convention
    The drawn orientation of a loop flips when the PER dips instead of rising, although the
    timing relation is the same. The lead therefore multiplies the area by the sign of the
    PER's largest deflection from its pre-odor base: ``lead = excursion_sign(y) * area``.
    lead > 0 means the abdomen leads the PER; lead < 0 means the PER leads. Every figure names
    each cell's deflection, so the drawn orientation is never read alone.

Guarded senses
    Two readings are not a lead: "no consistent PER direction" (the PER has no deflection
    direction the bootstrap agrees on) and "abdomen median falls: no lead read" (the abdomen
    does not rise). A contrast with a guarded cell on either side is no lead difference.

Windows and lag sign
    The base is -2..0 s, the area window 0..10 s from odor onset. Lags are the abdomen's lag
    behind the PER: a positive lag means the abdomen is late (the PER leads).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs

AREA_WIN_S = (0.0, 10.0)
BASE_WIN_S = (-2.0, 0.0)
LEAD_WIN_S = (-2.0, 10.0)
WIN_CROSS_S = (-2.0, 10.0)
WIN_WITHIN_S = (-2.0, 12.0)
STORE_WIN_S = (-3.0, 13.0)

DOT_STEP_S = 0.25
LABEL_TIMES_S = (0.0, 1.0, 2.0, 5.0, 10.0)
ELLIPSE_TIMES_S = (0.5, 1.0, 2.0, 5.0)
ARROW_TIMES_S = (-1.0, 0.75, 1.5, 3.5, 7.5, 11.0)

XCORR_MAX_LAG_S = 3.0
N_SHUFFLE = 20
N_BOOT = 2000
N_PERM = 5000
MIN_FLIES = 8
MIN_TRIALS = 20
CHI2_95_2DOF = 5.991464547107979

PARAFFIN = "paraffinoil-100"
IAA = "isoamylacetate-1"

SENSES = ("abdomen leads", "PER leads", "no consistent lead (CI includes 0)",
          "no consistent PER direction", "abdomen median falls: no lead read")
_GUARDED = (SENSES[3], SENSES[4])


def window_frames(t: np.ndarray, win: tuple[float, float]) -> np.ndarray:
    """Integer indices of the samples with win[0] <= t <= win[1] (1e-9 s tolerance)."""
    t = np.asarray(t, float)
    return np.flatnonzero((t >= win[0] - 1e-9) & (t <= win[1] + 1e-9))


def _out(a: np.ndarray):
    return a.item() if a.ndim == 0 else a


def signed_area(x, y):
    """Shoelace area over the last axis, the chord closing the loop (CCW positive)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape[-1] < 3:
        return _out(np.full(x.shape[:-1], np.nan))
    a = 0.5 * np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1)
    bad = ~(np.isfinite(x).all(axis=-1) & np.isfinite(y).all(axis=-1))
    return _out(np.where(bad, np.nan, a))


def normalized_area(x, y):
    """signed_area / (ptp(x) * ptp(y)): dimensionless, separates phase from amplitude."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    a = np.asarray(signed_area(x, y), float)
    if x.shape[-1] < 3:
        return _out(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = np.ptp(x, axis=-1) * np.ptp(y, axis=-1)
        r = np.where(den > 0, a / np.where(den > 0, den, 1.0), np.nan)
    return _out(np.asarray(r, float))


def _deviation(curve, t):
    """curve - NaN-aware mean over BASE_WIN_S, restricted to AREA_WIN_S (last axis)."""
    c = np.asarray(curve, float)
    base_i = window_frames(t, BASE_WIN_S)
    area_i = window_frames(t, AREA_WIN_S)
    b = c[..., base_i]
    fin = np.isfinite(b)
    n = fin.sum(axis=-1)
    s = np.where(fin, b, 0.0).sum(axis=-1)
    base = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return c[..., area_i] - base[..., None]


def excursion_sign(curve, t):
    """Sign of the deviation from the base at its largest absolute value (first such sample)."""
    d = _deviation(curve, t)
    fin = np.isfinite(d)
    mag = np.where(fin, np.abs(d), -1.0)
    k = np.argmax(mag, axis=-1)
    top = np.take_along_axis(d, k[..., None], axis=-1)[..., 0]
    ok = fin.any(axis=-1) & (np.abs(np.where(np.isfinite(top), top, 0.0)) > 0)
    return _out(np.where(ok, np.sign(np.where(np.isfinite(top), top, 0.0)), np.nan))


def excursion_integral(curve, t):
    """NaN-aware sum of the deviation times the sample step, in eye widths * s."""
    t = np.asarray(t, float)
    d = _deviation(curve, t)
    fin = np.isfinite(d)
    r = np.where(fin, d, 0.0).sum(axis=-1) * (t[1] - t[0])
    return _out(np.where(fin.any(axis=-1), r, np.nan))


def lead(statistic: str, x, y, t):
    """excursion_sign(y) * area of (x, y) over the area window. lead > 0: the abdomen leads."""
    if statistic == "lead_area":
        geometry = signed_area
    elif statistic == "lead_narea":
        geometry = normalized_area
    else:
        raise ValueError(f"unknown lead statistic {statistic!r}")
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    aw = window_frames(t, AREA_WIN_S)
    return _out(np.asarray(excursion_sign(y, t) * geometry(x[..., aw], y[..., aw]), float))


def sense_label(lo: float, hi: float, *, per_dir_ok: bool = True, abd_rises: bool = True) -> str:
    """The reading of a lead CI [lo, hi]; the two guards come first."""
    if not per_dir_ok:
        return SENSES[3]
    if not abd_rises:
        return SENSES[4]
    if lo > 0:
        return SENSES[0]
    if hi < 0:
        return SENSES[1]
    return SENSES[2]


def no_lead_note(cells: Sequence[tuple[str, str]]) -> str:
    """'not a lead difference (label: sense)' for each guarded (label, sense) pair, joined by '; '."""
    return "; ".join(f"not a lead difference ({label}: {sense})" for label, sense in cells
                     if sense in _GUARDED)


def ellipse_95(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """95 % ellipse of (n, 2) bootstrap points: center, descending semi-axes, major-axis angle (deg)."""
    p = np.asarray(points, float).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 3:
        return np.full(2, np.nan), np.full(2, np.nan), float("nan")
    c = p.mean(axis=0)
    w, v = np.linalg.eigh(np.cov(p.T))
    order = np.argsort(w)[::-1]
    w, v = np.clip(w[order], 0.0, None), v[:, order]
    ang = float(np.degrees(np.arctan2(v[1, 0], v[0, 0])))
    return c, np.sqrt(CHI2_95_2DOF * w), ang


def floor_ok(n_trials: int, n_flies: int) -> bool:
    """A cell is analysed only with at least MIN_TRIALS trials from MIN_FLIES flies."""
    return n_trials >= MIN_TRIALS and n_flies >= MIN_FLIES


# ---------------------------------------------------------------------------
# Task 2: lag tools and the filter-only (pure-delay) control
# ---------------------------------------------------------------------------

def trial_xcorr(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial Pearson r of the pairs (a[t], b[t + k]) for k = -max_lag..max_lag.

    ``a`` and ``b`` are (n_trials, n_t). Row i equals ``abdomen_phase.lagged_corr(a[i], b[i], max_lag)[1]``
    (NaN with <= 10 finite pairs or a zero variance), but the loop runs over lags only, vectorized over trials.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 1:
        a, b = a[None], b[None]
    n = a.shape[1]
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.full((a.shape[0], len(lags)), np.nan)
    for i, k in enumerate(lags):
        x, y = (a[:, : n - k], b[:, k:]) if k >= 0 else (a[:, -k:], b[:, : n + k])
        if x.shape[1] == 0:
            continue
        ok = np.isfinite(x) & np.isfinite(y)
        cnt = ok.sum(axis=1)
        xz, yz = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = xz.sum(1) / cnt, yz.sum(1) / cnt
            dx, dy = np.where(ok, x - mx[:, None], 0.0), np.where(ok, y - my[:, None], 0.0)
            vx, vy = (dx ** 2).sum(1) / cnt, (dy ** 2).sum(1) / cnt
            cov = (dx * dy).sum(1) / cnt
            rr = cov / np.sqrt(vx * vy)
        good = (cnt > 10) & (vx > 0) & (vy > 0)
        r[good, i] = rr[good]
    return lags, r


def peak_lag(lags: np.ndarray, r_mean: np.ndarray, fps: float) -> tuple[float, float, bool]:
    """(lag_s, r_peak, at_edge) at nanargmax; at_edge is True on the first or last lag; all-NaN gives NaN."""
    r_mean = np.asarray(r_mean, float)
    if not np.isfinite(r_mean).any():
        return float("nan"), float("nan"), False
    i = int(np.nanargmax(r_mean))
    return float(np.asarray(lags)[i] / fps), float(r_mean[i]), bool(i == 0 or i == len(r_mean) - 1)


def delay_control(x_curve: np.ndarray, y_mean: np.ndarray, sel: np.ndarray,
                  lag_frames: int) -> tuple[np.ndarray, float, float]:
    """The loop a pure delay draws: x_ctrl = alpha + beta * y_mean[sel - lag_frames].

    alpha, beta come from a least-squares fit of x_curve[sel] on the shifted PER over finite pairs. Indices
    outside the array give NaN. A positive lag_frames means the abdomen follows the PER.
    """
    x_curve, y_mean = np.asarray(x_curve, float), np.asarray(y_mean, float)
    sel = np.asarray(sel)
    idx = sel - int(lag_frames)
    inside = (idx >= 0) & (idx < len(y_mean))
    ys = np.full(len(sel), np.nan)
    ys[inside] = y_mean[idx[inside]]
    xs = x_curve[sel]
    ok = np.isfinite(ys) & np.isfinite(xs)
    if ok.sum() < 2:
        return np.full(len(sel), np.nan), float("nan"), float("nan")
    A = np.column_stack([np.ones(ok.sum()), ys[ok]])
    (alpha, beta), *_ = np.linalg.lstsq(A, xs[ok], rcond=None)
    return float(alpha) + float(beta) * ys, float(alpha), float(beta)


# ---------------------------------------------------------------------------
# Task 3: fly-level inference for the lead
# ---------------------------------------------------------------------------

STATISTICS = ("lead_area", "lead_narea")
_PERM_CHUNK = 1000


def pooled_mean(a: np.ndarray) -> np.ndarray:
    """Sum / N over axis 0 of the finite values (all trials pooled); NaN where no value is finite."""
    a = np.asarray(a, float)
    fin = np.isfinite(a)
    n = fin.sum(axis=0)
    s = np.where(fin, a, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def pooled_median(a: np.ndarray) -> np.ndarray:
    """NaN-aware median over axis 0; NaN for all-NaN columns and for empty input, without a warning."""
    a = np.asarray(a, float)
    if a.shape[0] == 0:
        return np.full(a.shape[1:], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=0)


def ci_from_reps(reps, min_valid: float = 0.95) -> tuple[float, float, int]:
    """2.5 / 97.5 percentiles of the finite replicates and their count; NaN CI under min_valid finite."""
    r = np.asarray(reps, float).ravel()
    r = r[np.isfinite(r)]
    n = int(r.size)
    total = np.asarray(reps).size
    if total == 0 or n == 0 or n < min_valid * total:
        return float("nan"), float("nan"), n
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi), n


def _geometry(statistic: str):
    if statistic == "lead_area":
        return signed_area
    if statistic == "lead_narea":
        return normalized_area
    raise ValueError(f"unknown lead statistic {statistic!r}")


def cell_bootstrap(x, y, flies, *, t, n_boot: int = N_BOOT, seed: int = 0, ellipse_times=()) -> dict:
    """Shared-draw fly bootstrap of a cell: median-x and mean-y curves from one count matrix."""
    x, y, t = np.asarray(x, float), np.asarray(y, float), np.asarray(t, float)
    aw, lw = window_frames(t, AREA_WIN_S), window_frames(t, LEAD_WIN_S)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bx = fs.hier_bootstrap(x[:, aw], flies, stat=np.nanmedian, n_boot=n_boot, seed=seed)
        by = fs.hier_bootstrap(y[:, lw], flies, n_boot=n_boot, seed=seed)
    t_a, t_l = t[aw], t[lw]
    in_area = window_frames(t_l, AREA_WIN_S)
    by_area = by[:, in_area]
    pts = np.full((n_boot, len(ellipse_times), 2), np.nan)
    for k, et in enumerate(ellipse_times):
        pts[:, k, 0] = bx[:, int(np.argmin(np.abs(t_a - et)))]
        pts[:, k, 1] = by_area[:, int(np.argmin(np.abs(t_a - et)))]
    return {"area": np.asarray(signed_area(bx, by_area), float),
            "narea": np.asarray(normalized_area(bx, by_area), float),
            "per_exc": np.asarray(excursion_integral(by, t_l), float),
            "ellipse_pts": pts}


def _p_two_sided(d: float, dstar: np.ndarray) -> tuple[float, int]:
    fin = dstar[np.isfinite(dstar)]
    if not np.isfinite(d):
        return float("nan"), int(fin.size)
    return float((1 + np.sum(np.abs(fin) >= abs(d) - 1e-12)) / (1 + fin.size)), int(fin.size)


def _perm_engine(x, y, unit_idx, n_units, L_iter, statistic, t_l):
    """d* for each permuted A membership (rows of L over units); the PER mean runs on per-unit sums."""
    fin = np.isfinite(y)
    S = np.zeros((n_units, y.shape[1]))
    C = np.zeros((n_units, y.shape[1]))
    np.add.at(S, unit_idx, np.where(fin, y, 0.0))
    np.add.at(C, unit_idx, fin.astype(float))
    S_tot, C_tot = S.sum(0), C.sum(0)
    out = []
    for L in L_iter:
        Lf = L.astype(float)
        sa, ca = Lf @ S, Lf @ C
        with np.errstate(invalid="ignore", divide="ignore"):
            yA = np.where(ca > 0, sa / np.where(ca > 0, ca, 1), np.nan)
            cb = C_tot - ca
            yB = np.where(cb > 0, (S_tot - sa) / np.where(cb > 0, cb, 1), np.nan)
        mask = L[:, unit_idx]
        xA = np.stack([pooled_median(x[m]) for m in mask])
        xB = np.stack([pooled_median(x[~m]) for m in mask])
        out.append(np.asarray(lead(statistic, xA, yA, t_l), float) - np.asarray(lead(statistic, xB, yB, t_l), float))
    return np.concatenate(out) if out else np.empty(0)


def _label_check(labels, a, b):
    labels = np.asarray(labels).astype(str)
    if not np.isin(labels, [str(a), str(b)]).all():
        raise ValueError(f"labels must be {a!r} or {b!r}")
    return labels


def boot_p_two_sided(reps) -> tuple[float, int]:
    """Percentile-bootstrap p of "difference = 0": twice the smaller tail of the finite replicates (+1 smoothing).

    It reads the same replicates as ``ci_from_reps``, so p < 0.05 exactly when the 95 % interval excludes 0
    (up to the smoothing); the two can never disagree.
    """
    r = np.asarray(reps, float).ravel()
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan"), 0
    lo = (1 + np.sum(r <= 0)) / (1 + r.size)
    hi = (1 + np.sum(r >= 0)) / (1 + r.size)
    return float(min(1.0, 2.0 * min(lo, hi))), int(r.size)


def _group_lead_reps(x, y, units, t, statistic, n_boot, seed) -> np.ndarray:
    b = cell_bootstrap(x, y, units, t=t, n_boot=n_boot, seed=seed)
    s = excursion_sign(pooled_mean(y), t)
    return (s if np.isfinite(s) else 1.0) * b["area" if statistic == "lead_area" else "narea"]


def between_area_test(x, y, units, labels, *, t, a, b, n_perm: int = N_PERM, seed: int = 0,
                      statistic: str = "lead_area", reps_a=None, reps_b=None) -> dict:
    """Between-group difference lead(A) - lead(B) with an independent whole-unit bootstrap of each group.

    A label permutation of the unstudentized difference rejects too often when the groups differ in size
    and in spread (the smaller, wider group sets the variance but the permutation null pools them), so the
    inference is the independent fly (or batch) bootstrap of each group: ``d_reps = reps_a - reps_b``,
    percentile CI ``d_lo, d_hi`` and the matching bootstrap p.  ``n_perm`` is the number of bootstrap draws
    per group; ``reps_a`` / ``reps_b`` (sign-corrected lead replicates, e.g. a cell's own) replace them.
    """
    _geometry(statistic)
    x, y, t = np.asarray(x, float), np.asarray(y, float), np.asarray(t, float)
    labels = _label_check(labels, a, b)
    units = np.asarray(units).astype(str)
    is_a = labels == str(a)
    n_a_tr = np.bincount(np.unique(units, return_inverse=True)[1], weights=is_a.astype(float))
    n_tr = np.bincount(np.unique(units, return_inverse=True)[1])
    if ((n_a_tr > 0) & (n_a_tr < n_tr)).any():
        raise ValueError("a unit carries both labels")
    lw = window_frames(t, LEAD_WIN_S)
    t_l, xl, yl = t[lw], x[:, lw], y[:, lw]
    est_a = float(lead(statistic, pooled_median(xl[is_a]), pooled_mean(yl[is_a]), t_l))
    est_b = float(lead(statistic, pooled_median(xl[~is_a]), pooled_mean(yl[~is_a]), t_l))
    d = est_a - est_b
    if reps_a is None:
        reps_a = _group_lead_reps(x[is_a], y[is_a], units[is_a], t, statistic, n_perm, seed)
    if reps_b is None:
        reps_b = _group_lead_reps(x[~is_a], y[~is_a], units[~is_a], t, statistic, n_perm, seed + 7919)
    d_reps = np.asarray(reps_a, float) - np.asarray(reps_b, float)
    p, nv = boot_p_two_sided(d_reps)
    lo, hi, _ = ci_from_reps(d_reps)
    return {"est_a": est_a, "est_b": est_b, "d": float(d), "p": p, "n_valid": nv, "d_lo": lo, "d_hi": hi,
            "n_units_a": int(len(np.unique(units[is_a]))), "n_units_b": int(len(np.unique(units[~is_a])))}


def permute_within(strata, is_a, n_perm: int, seed: int) -> np.ndarray:
    """(n_perm, n_trials) bool: A labels shuffled among each stratum's own trials, counts preserved."""
    strata = np.asarray(strata).astype(str)
    is_a = np.asarray(is_a, bool)
    rng = np.random.default_rng(seed)
    out = np.zeros((n_perm, len(strata)), bool)
    for s in np.unique(strata):
        cols = np.flatnonzero(strata == s)
        k = int(is_a[cols].sum())
        if k == 0:
            continue
        if k == len(cols):
            out[:, cols] = True
            continue
        ranks = np.argsort(rng.random((n_perm, len(cols))), axis=1)[:, :k]
        sub = np.zeros((n_perm, len(cols)), bool)
        np.put_along_axis(sub, ranks, True, axis=1)
        out[:, cols] = sub
    return out


def within_area_test(x, y, strata, labels, *, t, a, b, n_perm: int = N_PERM, seed: int = 0,
                     statistic: str = "lead_narea") -> dict:
    """Permute labels within strata (fly x phase); statistic = lead(A) - lead(B)."""
    _geometry(statistic)
    x, y, t = np.asarray(x, float), np.asarray(y, float), np.asarray(t, float)
    labels = _label_check(labels, a, b)
    is_a = labels == str(a)
    strata = np.asarray(strata).astype(str)
    n_mixed = 0
    for s in np.unique(strata):
        m = is_a[strata == s]
        n_mixed += int(m.any() and not m.all())
    lw = window_frames(t, LEAD_WIN_S)
    t_l, xl, yl = t[lw], x[:, lw], y[:, lw]
    est_a = float(lead(statistic, pooled_median(xl[is_a]), pooled_mean(yl[is_a]), t_l))
    est_b = float(lead(statistic, pooled_median(xl[~is_a]), pooled_mean(yl[~is_a]), t_l))
    d = est_a - est_b
    P = permute_within(strata, is_a, n_perm, seed)
    n = len(is_a)
    chunks = (P[i:i + _PERM_CHUNK] for i in range(0, n_perm, _PERM_CHUNK))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dstar = _perm_engine(xl, yl, np.arange(n), n, chunks, statistic, t_l)
    p, nv = _p_two_sided(d, dstar)
    return {"est_a": est_a, "est_b": est_b, "d": float(d), "p": p, "n_valid": nv, "n_mixed_units": n_mixed}


def within_diff_bootstrap(x, y, flies, is_a, *, t, n_boot: int = N_BOOT, seed: int = 0,
                          statistic: str = "lead_narea") -> np.ndarray:
    """(n_boot,) replicates of d = lead(A) - lead(B) from one shared fly/trial resample; signs fixed from full data."""
    geom = _geometry(statistic)
    x, y, t = np.asarray(x, float), np.asarray(y, float), np.asarray(t, float)
    is_a = np.asarray(is_a, bool)
    aw, lw = window_frames(t, AREA_WIN_S), window_frames(t, LEAD_WIN_S)
    t_l = t[lw]
    in_area = window_frames(t_l, AREA_WIN_S)
    nA, nL = len(aw), len(lw)
    sA = float(excursion_sign(pooled_mean(y[is_a][:, lw]), t_l))
    sB = float(excursion_sign(pooled_mean(y[~is_a][:, lw]), t_l))
    nanc = np.nan
    xs = np.concatenate([np.where(is_a[:, None], x[:, aw], nanc), np.where(~is_a[:, None], x[:, aw], nanc)], axis=1)
    ys = np.concatenate([np.where(is_a[:, None], y[:, lw], nanc), np.where(~is_a[:, None], y[:, lw], nanc)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bx = fs.hier_bootstrap(xs, flies, stat=np.nanmedian, n_boot=n_boot, seed=seed)
        by = fs.hier_bootstrap(ys, flies, n_boot=n_boot, seed=seed)
        gA = np.asarray(geom(bx[:, :nA], by[:, :nL][:, in_area]), float)
        gB = np.asarray(geom(bx[:, nA:], by[:, nL:][:, in_area]), float)
    return sA * gA - sB * gB


# --- Task 4: trial pool, the D1 arms, odor notes, cells and contrasts -----------------------------------
R_COHORTS = ("odor10sp", "sensitivity", "3oct_july")
R_ARMS = ("odor10sp", *(f"sensitivity_{s}" for s in cd.SENSITIVITY_SETS), "3oct_july")
SET_WORDS = {s: cd.SENSITIVITY_SET_LABELS[s].split(", ", 1)[-1] for s in cd.SENSITIVITY_SETS}
LEVEL_WORDS = {"trained": "trained", "control": "control", "responder": "PER response",
               "non_responder": "no PER response", "onset_tuck": "onset tuck (0\u20133 s)",
               "no_onset_tuck": "no onset tuck"}
POOL_COLUMNS = ["arm", "cohort", "sset", "phases", "n_trials_loaded", "n_flies_loaded", "n_trials_no_abdomen",
                "n_trials_kept", "n_flies_kept", "n_flies_dropped", "flies_dropped"]


def arm_cohort(arm: str) -> str:
    return "sensitivity" if arm.startswith("sensitivity_") else arm


def arm_set(arm: str) -> str | None:
    return arm.split("_", 1)[1] if arm.startswith("sensitivity_") else None


def _has_abdomen(trials: pd.DataFrame) -> np.ndarray:
    """True only where has_abdomen is True; NA counts as False."""
    return trials["has_abdomen"].eq(True).fillna(False).to_numpy(dtype=bool).copy()


def _pool_mask(trials: pd.DataFrame) -> np.ndarray:
    return (cd.contrast_set_mask(trials, "pooled") & trials["cohort"].isin(R_COHORTS)).to_numpy(dtype=bool).copy()


def r_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """The R pool: rows with a usable abdomen in the D1 pool (starved testing rows + Sensitivity pre and post)."""
    r = trials[_has_abdomen(trials) & _pool_mask(trials)].sort_values("trial_key").reset_index(drop=True)
    bad = r.loc[~r["odor"].isin(list(cd.ODOR_LABELS)), ["odor", "cohort"]]
    if len(bad):
        names = "; ".join(f"{o!r} (cohorts: {', '.join(sorted(set(g['cohort'])))})"
                          for o, g in bad.groupby("odor", sort=True))
        raise ValueError(f"odor(s) not in coupling_data.ODOR_LABELS: {names}. The data layer is stale "
                         "(F1: a 3Oct 'acv' must be isoamylacetate-1); rebuild the data layer.")
    return r


def arm_mask(r: pd.DataFrame, arm: str) -> np.ndarray:
    s = arm_set(arm)
    if s is not None:
        return cd.sensitivity_set_mask(r, s).to_numpy(dtype=bool).copy()
    return (r["cohort"] == arm).to_numpy(dtype=bool).copy()


def pool_counts(trials: pd.DataFrame) -> pd.DataFrame:
    """What the pool rule loads and what has_abdomen removes, per arm that has loaded rows."""
    pool, abd, rows = _pool_mask(trials), _has_abdomen(trials), []
    for arm in R_ARMS:
        m = pool & arm_mask(trials, arm)
        if not m.any():
            continue
        d = trials[m]
        ok = abd[m]
        kept_flies = set(d.loc[ok, "fly_id"])
        dropped = sorted(set(d["fly_id"]) - kept_flies)
        s = arm_set(arm)
        phases = cd.SENSITIVITY_SETS[s] if s else cd.COHORTS[arm].phases
        rows.append(dict(arm=arm, cohort=arm_cohort(arm), sset=s or "", phases="+".join(phases),
                         n_trials_loaded=len(d), n_flies_loaded=d["fly_id"].nunique(),
                         n_trials_no_abdomen=int((~ok).sum()), n_trials_kept=int(ok.sum()),
                         n_flies_kept=len(kept_flies), n_flies_dropped=len(dropped),
                         flies_dropped="; ".join(dropped)))
    return pd.DataFrame(rows, columns=POOL_COLUMNS)


COHORT_FACT_COLUMNS = ["cohort", "date_first", "date_last", "first_trial_start_min", "first_trial_start_max",
                       "n_flies_in_window", "n_flies_all_hours", "n_trials_in_window", "n_trials_all_hours"]


def _hhmm(hours: float) -> str:
    m = int(round(float(hours) * 60))
    return f"{m // 60:02d}:{m % 60:02d}"


def cohort_facts(day: pd.DataFrame, all_hours: pd.DataFrame) -> pd.DataFrame:
    """Per cohort of the D1 pool, read from the trial tables (day-window rows and every-hour rows): recording
    dates and first-trial clock times of the in-window flies, and fly and trial counts both ways."""
    d, a = day[_pool_mask(day)], all_hours[_pool_mask(all_hours)]
    rows = []
    for cohort in R_COHORTS:
        g, ga = d[d["cohort"] == cohort], a[a["cohort"] == cohort]
        if not len(g):
            continue
        first = g.groupby("fly_id")["start_hour"].min()
        dates = g["date"].astype(str)
        rows.append(dict(cohort=cohort, date_first=dates.min(), date_last=dates.max(),
                         first_trial_start_min=_hhmm(first.min()), first_trial_start_max=_hhmm(first.max()),
                         n_flies_in_window=g["fly_id"].nunique(), n_flies_all_hours=ga["fly_id"].nunique(),
                         n_trials_in_window=len(g), n_trials_all_hours=len(ga)))
    return pd.DataFrame(rows, columns=COHORT_FACT_COLUMNS)


def shared_odors(r: pd.DataFrame) -> list[str]:
    """Non-paraffin odors common to the Odor10sP and Sensitivity rows (3Oct never changes the set)."""
    def odors(c):
        return set(r.loc[r["cohort"] == c, "odor"]) - {PARAFFIN}
    has = [c for c in ("odor10sp", "sensitivity") if (r["cohort"] == c).any()]
    if len(has) == 2:
        return sorted(odors("odor10sp") & odors("sensitivity"))
    if len(has) == 1:
        return sorted(odors(has[0]))
    return sorted(set(r["odor"]) - {PARAFFIN})


def odor_notes(r: pd.DataFrame) -> dict[str, str]:
    """Per cohort: missing paraffin and renamed channels, read from the trial rows."""
    out = {}
    for cohort in R_COHORTS:
        g = r[r["cohort"] == cohort]
        if not len(g):
            continue
        parts = []
        has_par = g["odor"].eq(PARAFFIN).groupby(g["dataset"]).any()
        if not has_par.any():
            parts.append("no paraffin trial")
        elif not has_par.all():
            parts.append(f"{', '.join(sorted(has_par.index[~has_par]))}: no paraffin trial")
        pairs = g[["odor_raw", "odor"]].dropna().drop_duplicates()
        renamed = {}
        for raw, odor in zip(pairs["odor_raw"], pairs["odor"]):
            norm = str(raw).strip().lower()
            plain = {odor, odor.rsplit("-", 1)[0], *(k for k, v in cd.ODOR_ALIASES.items() if v == odor)}
            if norm not in plain:
                renamed[norm] = f"{norm} channel = {cd.ODOR_LABELS[odor]} {odor.rsplit('-', 1)[-1]} %"
        parts += [renamed[k] for k in sorted(renamed)]
        if parts:
            out[cohort] = "; ".join(parts)
    return out


@dataclass(frozen=True)
class Cell:
    cell_id: str
    split: str
    arm: str
    level: str
    odors: str
    label: str


# Branch 0's cohort labels carry "(Dec)" / "(Nov)", which is false (Odor10sP: 2026-11-24 to 12-08; Sensitivity:
# 2026-10-09 to 11-12). R names its panels without a month; the recording dates are in the footer and summary.
def cohort_label(cohort: str) -> str:
    return cd.COHORTS[cohort].label.replace(" (Dec)", "").replace(" (Nov)", "")


def cell_label(arm: str, level: str, odors: str) -> str:
    parts = [cohort_label(arm_cohort(arm))]
    if arm_set(arm):
        parts.append(SET_WORDS[arm_set(arm)])
    if level != "all":
        parts.append(LEVEL_WORDS[level])
    parts.append("real odors pooled" if odors == "pooled" else
                 f"real odors, {cd.ODOR_LABELS[IAA]} excluded" if odors == "no_iaa" else cd.ODOR_LABELS[odors])
    return " \u00b7 ".join(parts)


def _cell(split: str, arm: str, level: str, odors: str) -> Cell:
    return Cell(f"{split}|{arm}|{level}|{odors}", split, arm, level, odors, cell_label(arm, level, odors))


def cell_mask(r: pd.DataFrame, cell: Cell, shared: Sequence[str]) -> np.ndarray:
    m = arm_mask(r, cell.arm)
    odor = r["odor"]
    if cell.odors == "pooled":
        m &= odor.isin(list(shared)).to_numpy()
    elif cell.odors == "no_iaa":
        m &= (odor.isin(list(shared)) & (odor != IAA)).to_numpy()
    else:
        m &= (odor == cell.odors).to_numpy()
    lv = cell.level
    if lv in ("trained", "control"):
        m &= (r["group"] == lv).to_numpy()
    elif lv in ("responder", "non_responder"):
        m &= r["responded"].eq(lv == "responder").fillna(False).to_numpy(dtype=bool)
    elif lv in ("onset_tuck", "no_onset_tuck"):
        m &= r["tuck_onset"].eq(lv == "onset_tuck").fillna(False).to_numpy(dtype=bool)
    return m


def plan_cells(r: pd.DataFrame) -> list[Cell]:
    shared = shared_odors(r)
    arms = [a for a in R_ARMS if arm_mask(r, a).any()]
    cells: list[Cell] = []
    for a in arms:
        cells.append(_cell("cohort", a, "all", "pooled"))
        if a in ("odor10sp", "3oct_july"):
            cells += [_cell("training", a, "trained", "pooled"), _cell("training", a, "control", "pooled")]
        cells += [_cell("responded", a, "responder", "pooled"), _cell("responded", a, "non_responder", "pooled"),
                  _cell("tuck", a, "onset_tuck", "pooled"), _cell("tuck", a, "no_onset_tuck", "pooled")]
    set_arms = [a for a in arms if arm_set(a)]
    if "odor10sp" in arms and set_arms and IAA in shared:
        cells += [_cell("check", a, "all", "no_iaa") for a in ("odor10sp", *set_arms)]
    for a in arms:
        for o in [*shared, PARAFFIN]:
            if (arm_mask(r, a) & (r["odor"] == o).to_numpy()).any():
                cells.append(_cell("odor", a, "all", o))
    return cells


FAMILY_3OCT = "3oct_exploratory"


@dataclass(frozen=True)
class Contrast:
    test_id: str
    table: str
    family: str
    kind: str
    unit: str
    statistic: str
    cell_a: str
    cell_b: str


def plan_contrasts(cells: list[Cell]) -> list[Contrast]:
    ids = {c.cell_id for c in cells}
    sets = list(cd.SENSITIVITY_SETS)
    out: list[Contrast] = []

    def add(test_id, table, family, kind, unit, stat, a, b):
        if a in ids and b in ids:
            if test_id.startswith("3oct_july"):                    # RULING R5: its own exploratory Holm family
                family = FAMILY_3OCT
            out.append(Contrast(test_id, table, family, kind, unit, stat, a, b))

    coh = lambda a: f"cohort|{a}|all|pooled"
    for s in sets:
        add(f"starved_vs_unstarved_{s}", "primary", "primary", "between", "fly", "lead_area",
            coh("odor10sp"), coh(f"sensitivity_{s}"))
    for s in sets:
        add(f"starved_vs_unstarved_shape_{s}", "tests", "primary_checks", "between", "fly", "lead_narea",
            coh("odor10sp"), coh(f"sensitivity_{s}"))
    for s in sets:
        add(f"starved_control_only_vs_unstarved_{s}", "tests", "primary_checks", "between", "fly", "lead_area",
            "training|odor10sp|control|pooled", coh(f"sensitivity_{s}"))
    for s in sets:
        add(f"starved_vs_unstarved_iaa_excluded_{s}", "tests", "primary_checks", "between", "fly", "lead_area",
            "check|odor10sp|all|no_iaa", f"check|sensitivity_{s}|all|no_iaa")
    add("3oct_july_vs_odor10sp", "tests", "cohorts", "between", "fly", "lead_area", coh("3oct_july"), coh("odor10sp"))
    for s in sets:
        add(f"3oct_july_vs_sensitivity_{s}", "tests", "cohorts", "between", "fly", "lead_area",
            coh("3oct_july"), coh(f"sensitivity_{s}"))
    add("odor10sp_trained_vs_control", "tests", "training", "between", "fly", "lead_area",
        "training|odor10sp|trained|pooled", "training|odor10sp|control|pooled")
    add("3oct_july_trained_vs_control", "tests", "training", "between", "batch", "lead_area",
        "training|3oct_july|trained|pooled", "training|3oct_july|control|pooled")
    for a in R_ARMS:
        add(f"{a}_responders_vs_non_responders", "tests", "responded", "within", "trial", "lead_narea",
            f"responded|{a}|responder|pooled", f"responded|{a}|non_responder|pooled")
    for a in R_ARMS:
        add(f"{a}_onset_tuck_vs_no_onset_tuck", "tests", "tuck", "within", "trial", "lead_narea",
            f"tuck|{a}|onset_tuck|pooled", f"tuck|{a}|no_onset_tuck|pooled")
    for o in sorted({c.odors for c in cells if c.split == "odor"}):
        for s in sets:
            add(f"{o}_starved_vs_unstarved_{s}", "by_odor", "odor", "between", "fly", "lead_area",
                f"odor|odor10sp|all|{o}", f"odor|sensitivity_{s}|all|{o}")
    return out


# ---------------------------------------------------------------------------
# Task 5: one cell's summary
# ---------------------------------------------------------------------------

CONTROL_NOTES = {"underpowered": "underpowered: no estimate",
                 "edge": "correlogram peak at the ±3 s edge: no delay estimate",
                 "no_peak": "no positive correlogram peak: no delay estimate"}
SCALAR_KEYS = ("n_trials", "n_flies", "powered", "per_dir", "per_exc", "per_exc_lo", "per_exc_hi", "per_range_eu",
               "abd_dir", "abd_range_eu", "area", "narea", "lead_area", "lead_area_lo", "lead_area_hi", "lead_narea",
               "lead_narea_lo", "lead_narea_hi", "n_boot_valid", "sense", "xc_lag_s", "xc_lag_lo_s", "xc_lag_hi_s",
               "xc_r", "xc_null_r", "xc_above_null", "xc_at_edge", "xc_raw_lag_s", "xc_raw_r", "area_delay",
               "lead_area_delay", "delay_alpha", "delay_beta", "t_peak_per_s", "t_peak_abd_s", "control_note", "note")
ARRAY_KEYS = ("x_median", "y_mean", "fly_ids", "fly_x", "fly_y", "lead_area_reps", "lead_narea_reps", "ell_center",
              "ell_axes", "ell_angle", "xc_mean", "xc_lo", "xc_hi", "xc_null_mean", "xc_null_lo", "xc_null_hi",
              "delay_x")
_NAN = float("nan")


def _ptp(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.max() - a.min()) if a.size else _NAN


def _t_peak(curve: np.ndarray, t: np.ndarray) -> float:
    """Time of the largest absolute deviation from the base level within AREA_WIN_S (the sample excursion_sign reads)."""
    d = _deviation(curve, t)
    fin = np.isfinite(d)
    if not fin.any():
        return _NAN
    return float(np.asarray(t, float)[window_frames(t, AREA_WIN_S)][int(np.argmax(np.where(fin, np.abs(d), -1.0)))])


def _col_percentiles(a: np.ndarray, q) -> np.ndarray:
    """Percentiles over axis 0 of the finite values; all-NaN columns give NaN, no warning."""
    a = np.asarray(a, float)
    if a.shape[0] == 0:
        return np.full((len(q), *a.shape[1:]), _NAN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(a, q, axis=0)


def _peak_lags_s(lags: np.ndarray, reps: np.ndarray, fps: float) -> np.ndarray:
    """Peak lag (s) of each replicate correlogram row; NaN for an all-NaN row."""
    reps = np.asarray(reps, float)
    fin = np.isfinite(reps)
    k = np.argmax(np.where(fin, reps, -np.inf), axis=1)
    return np.where(fin.any(axis=1), np.asarray(lags, float)[k] / fps, np.nan)


def summarize_cell(x, y, flies, t, xc_obs, xc_null, lags, *, fps: float = 40.0, n_boot: int = N_BOOT,
                   seed: int = 0) -> dict:
    """Everything one cell reports: display curves, loop, lead + CI, ellipses, correlogram, delay control."""
    x, y, t = np.asarray(x, float), np.asarray(y, float), np.asarray(t, float)
    flies = np.asarray(flies)
    xc_obs, xc_null, lags = np.asarray(xc_obs, float), np.asarray(xc_null, float), np.asarray(lags)
    n, fly_ids = int(len(x)), np.unique(flies)
    n_flies = int(len(fly_ids))
    aw = window_frames(t, AREA_WIN_S)
    out: dict = {k: _NAN for k in SCALAR_KEYS}
    out.update(n_trials=n, n_flies=n_flies, powered=False, n_boot_valid=0, sense="", xc_above_null=False,
               xc_at_edge=False, control_note="", note="")

    # 1. display curves (every cell)
    x_med, y_mean = pooled_median(x), pooled_mean(y)
    s = excursion_sign(y_mean, t)
    sc = s if np.isfinite(s) else 1.0
    fly_x = np.array([pooled_median(x[flies == f]) for f in fly_ids]).reshape(n_flies, x.shape[1])
    fly_y = np.array([pooled_mean(y[flies == f]) for f in fly_ids]).reshape(n_flies, y.shape[1])
    xc_mean = pooled_mean(sc * xc_obs)
    null_curves = np.array([pooled_mean(sc * xc_null[k]) for k in range(xc_null.shape[0])]).reshape(
        xc_null.shape[0], xc_obs.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        null_mean = np.nanmean(null_curves, axis=0) if len(null_curves) else np.full(xc_obs.shape[1], _NAN)
    null_lo, null_hi = _col_percentiles(null_curves, [2.5, 97.5])
    n_l = xc_obs.shape[1]
    out.update(x_median=x_med, y_mean=y_mean, fly_ids=fly_ids, fly_x=fly_x, fly_y=fly_y, xc_mean=xc_mean,
               xc_null_mean=null_mean, xc_null_lo=null_lo, xc_null_hi=null_hi,
               lead_area_reps=np.empty(0), lead_narea_reps=np.empty(0), ell_center=np.full((4, 2), _NAN),
               ell_axes=np.full((4, 2), _NAN), ell_angle=np.full(4, _NAN), xc_lo=np.full(n_l, _NAN),
               xc_hi=np.full(n_l, _NAN), delay_x=np.full(len(aw), _NAN))

    # 2. underpowered cells stop here
    if not floor_ok(n, n_flies):
        out.update(control_note=CONTROL_NOTES["underpowered"], note=f"underpowered (n = {n} trials, {n_flies} flies)")
        return out
    out["powered"] = True

    # 3. the loop and the lead
    abd_dir = excursion_sign(x_med, t)
    area = float(signed_area(x_med[aw], y_mean[aw]))
    narea = float(normalized_area(x_med[aw], y_mean[aw]))
    b = cell_bootstrap(x, y, flies, t=t, n_boot=n_boot, seed=seed, ellipse_times=ELLIPSE_TIMES_S)
    la_reps, ln_reps = s * b["area"], s * b["narea"]
    la_lo, la_hi, n_valid = ci_from_reps(la_reps)
    ln_lo, ln_hi, _ = ci_from_reps(ln_reps)
    pe_lo, pe_hi, _ = ci_from_reps(b["per_exc"])
    per_dir_ok = bool((s > 0 and pe_lo > 0) or (s < 0 and pe_hi < 0))
    ell = [ellipse_95(b["ellipse_pts"][:, k, :]) for k in range(len(ELLIPSE_TIMES_S))]
    out.update(per_dir=s, abd_dir=abd_dir, area=area, narea=narea, lead_area=s * area, lead_narea=s * narea,
               per_range_eu=_ptp(y_mean[aw]), abd_range_eu=_ptp(x_med[aw]), per_exc=float(excursion_integral(y_mean, t)),
               per_exc_lo=pe_lo, per_exc_hi=pe_hi, lead_area_reps=la_reps, lead_narea_reps=ln_reps,
               lead_area_lo=la_lo, lead_area_hi=la_hi, lead_narea_lo=ln_lo, lead_narea_hi=ln_hi,
               n_boot_valid=int(n_valid), t_peak_per_s=_t_peak(y_mean, t), t_peak_abd_s=_t_peak(x_med, t),
               sense=sense_label(la_lo, la_hi, per_dir_ok=per_dir_ok, abd_rises=not abd_dir < 0),
               ell_center=np.array([e[0] for e in ell]), ell_axes=np.array([e[1] for e in ell]),
               ell_angle=np.array([e[2] for e in ell]))

    # 4. the lag, on the sign-corrected correlograms
    lag_s, r, at_edge = peak_lag(lags, xc_mean, fps)
    reps = fs.hier_bootstrap(sc * xc_obs, flies, n_boot=n_boot, seed=seed + 1)
    lo_l, hi_l, _ = ci_from_reps(_peak_lags_s(lags, reps, fps))
    xc_lo, xc_hi = _col_percentiles(reps, [2.5, 97.5])
    pk = int(np.argmin(np.abs(np.asarray(lags, float) / fps - lag_s))) if np.isfinite(lag_s) else None
    null_r = float(null_mean[pk]) if pk is not None else _NAN
    above = bool(pk is not None and np.isfinite(r) and np.isfinite(null_hi[pk]) and r > null_hi[pk])
    raw_lag, raw_r, _ = peak_lag(lags, pooled_mean(xc_obs), fps)
    out.update(xc_lag_s=lag_s, xc_r=r, xc_at_edge=bool(at_edge), xc_lag_lo_s=lo_l, xc_lag_hi_s=hi_l, xc_lo=xc_lo,
               xc_hi=xc_hi, xc_null_r=null_r, xc_above_null=above, xc_raw_lag_s=raw_lag, xc_raw_r=raw_r)

    # 5. the filter-only control
    if not (np.isfinite(r) and r > 0):
        out["control_note"] = CONTROL_NOTES["no_peak"]
    elif at_edge:
        out["control_note"] = CONTROL_NOTES["edge"]
    else:
        dx, alpha, beta = delay_control(x_med, y_mean, aw, int(round(lag_s * fps)))
        ad = float(signed_area(dx, y_mean[aw]))
        out.update(delay_x=dx, area_delay=ad, lead_area_delay=s * ad, delay_alpha=alpha, delay_beta=beta)
    return out
