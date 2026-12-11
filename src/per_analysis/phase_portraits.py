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

from typing import Sequence

import numpy as np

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
