"""M: per-trial lead-lag between abdomen and proboscis (spec section 10).

Estimator A works per event: each detector onset is refined by a two-segment
change-point fit (``fit_onset``).  Estimator B works per trial (later tasks).

Sign convention everywhere: A: lag = abdomen onset - PER onset.
B: r(k) = corr(PER speed[t], abdomen speed[t + k]).  In both, negative means the
abdomen moves first and positive means it follows the proboscis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd

FPS = cd.FPS
T_FIRST_S = -cd.PRE_S
FIT_HALF_S = 0.5
FIT_STEP_FRAMES = 0.05
MIN_FINITE = 0.8
DBIC_MIN = 6.0


@dataclass(frozen=True)
class OnsetFit:
    onset_s: float
    dbic: float
    ok: bool
    reason: str
    level: float
    slope: float
    t_start: float
    t_end: float
    n: int


def _fail(reason: str, *, dbic: float = np.nan, n: int = 0) -> OnsetFit:
    nan = float("nan")
    return OnsetFit(nan, dbic, False, reason, nan, nan, nan, nan, int(n))


def fit_onset(y: np.ndarray, t0_s: float, *, fps: float = FPS, t_first_s: float = T_FIRST_S,
              half_s: float = FIT_HALF_S, step_frames: float = FIT_STEP_FRAMES,
              min_finite: float = MIN_FINITE, dbic_min: float = DBIC_MIN) -> OnsetFit:
    """Refine one detector onset with a flat-then-linear (hinge) fit.

    ``y`` is one trial's aligned trace (sample i at ``t_first_s + i / fps``) and
    ``t0_s`` the detector onset in seconds from odor onset.  The window is
    clipped to the trace, never wrapped; a detector onset outside the trace, a
    window with too few samples or too many NaNs gives ``insufficient_data``.
    """
    y = np.asarray(y, dtype=float)
    n_y = len(y)
    i0 = int(round((t0_s - t_first_s) * fps)) if np.isfinite(t0_s) else -1
    if i0 < 0 or i0 >= n_y:
        return _fail("insufficient_data")
    w = int(round(half_s * fps))
    start, stop = max(0, i0 - w), min(n_y - 1, i0 + w)
    need = min_finite * (2 * w + 1)
    seg = y[start:stop + 1]
    n_fin = int(np.isfinite(seg).sum())
    if len(seg) < need or n_fin < need:
        return _fail("insufficient_data", n=n_fin)
    if np.nanstd(seg) == 0:
        return _fail("flat", n=n_fin)
    sm = pd.Series(seg).rolling(3, center=True, min_periods=1).median().to_numpy()
    pre = np.nanmedian(sm[: w // 2 + 1])
    dev = np.nan_to_num(np.abs(sm - pre), nan=0.0)
    r0 = max(start, i0 - w // 2) - start
    region = dev[r0:]
    top = region.max()
    if not top > 0:
        return _fail("no_ramp", n=n_fin)
    i_end = start + r0 + int(np.argmax(region >= 0.9 * top))
    if i_end - start < 4:
        return _fail("no_ramp", n=n_fin)
    idx = np.arange(start, i_end + 1)
    tt = t_first_s + idx / fps
    yy = y[idx]
    fin = np.isfinite(yy)
    tt, yy = tt[fin], yy[fin]
    n = len(yy)
    ybar = yy.mean()
    rss0 = float(np.sum((yy - ybar) ** 2))
    t_lo, t_hi = t_first_s + start / fps, t_first_s + i_end / fps
    taus = np.arange(t_lo + 2 / fps, t_hi - 1 / fps + 1e-12, step_frames / fps)
    if len(taus) == 0 or rss0 == 0:
        return _fail("flat" if rss0 == 0 else "no_ramp", n=n)
    x = np.clip(tt[None, :] - taus[:, None], 0.0, None)
    xbar = x.mean(axis=1, keepdims=True)
    xc = x - xbar
    sxx = np.sum(xc ** 2, axis=1)
    sxy = xc @ (yy - ybar)
    with np.errstate(divide="ignore", invalid="ignore"):
        rss = np.where(sxx > 0, rss0 - sxy ** 2 / sxx, np.inf)
    j = int(np.argmin(rss))
    if not np.isfinite(rss[j]):
        return _fail("no_ramp", n=n)
    slope = sxy[j] / sxx[j]
    level = ybar - slope * xbar[j, 0]
    rss1 = max(float(rss[j]), 0.0)
    dbic = float("inf") if rss1 <= 0 else n * np.log(rss0 / rss1) - 2 * np.log(n)
    ok = bool(dbic >= dbic_min)
    return OnsetFit(float(taus[j]), float(dbic), ok, "" if ok else "dbic_below", float(level),
                    float(slope), float(t_lo), float(t_hi), int(n))
