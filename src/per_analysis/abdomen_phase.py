"""PER events vs the phase of an abdomen movement (user request 2026-12-09).

An abdomen movement (``abdomen_coupling.movement_spans``) is longer than a PER, so "at the same
time" is split into where in the movement the PER starts:

* ``starts together``            a movement starts within +-1 s of the PER onset
* ``abdomen returning to rest``  the PER starts in the movement's return phase (after its last
                                 near-peak sample) or within 1 s after the movement ends
* ``abdomen starts at PER end``  the movement starts later than 1 s after PER onset but no later
                                 than 1 s after the PER is back at rest
* ``inside: abdomen held``       the PER starts inside the movement, before the return, while the
                                 abdomen is still (curled and holding)
* ``inside: abdomen moving``     same, while the abdomen is moving
* ``no abdomen movement``        no movement overlaps [PER onset - 1 s, PER end + 1 s]
* ``other``                      anything else

PER events come from production tracking (main YOLO model); the abdomen model gives the abdomen.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from per_analysis import abdomen_coupling as ac
from per_analysis.tucks import _merged_runs

TOL_S = 1.0
RETURN_FRAC = 0.8          # return phase starts after the last sample at >= 80 % of the peak deviation
STILL_DEG_S = 20.0         # abdomen "still" = smoothed |d bend / dt| below 20 deg/s around the onset
CLASSES = ["starts together", "abdomen starts at PER end", "inside: abdomen held", "inside: abdomen moving",
           "abdomen returning to rest", "no abdomen movement", "other"]


def extension_spans(dist_px: np.ndarray, fps: float, rest: float, eye_px: float, *,
                    min_eu: float = ac.EXT_EU, min_s: float = ac.EXT_MIN_S, start_eu: float = ac.EXT_START_EU,
                    merge_s: float = ac.EXT_MERGE_S) -> pd.DataFrame:
    """Extensions as onset / peak / end (s) and peak height (eye widths above rest): the smoothed
    eye->tip distance >= rest + ``min_eu`` for >= ``min_s``; onset = where it left rest +
    ``start_eu``, end = where it is back below it (same thresholds as Part C)."""
    cols = ["onset_s", "peak_s", "end_s", "peak_eu"]
    if not (np.isfinite(rest) and np.isfinite(eye_px) and eye_px > 0):
        return pd.DataFrame(columns=cols)
    sm = ac._smooth(dist_px, fps)
    hi = np.where(np.isfinite(sm), sm >= rest + min_eu * eye_px, False)
    up = np.where(np.isfinite(sm), sm >= rest + start_eu * eye_px, False)
    need = max(1, int(round(min_s * fps)))
    rows = []
    for a, b in _merged_runs(hi, max(1, int(round(merge_s * fps)))):
        if b - a < need:
            continue
        while a > 0 and up[a - 1]:
            a -= 1
        while b < len(sm) and up[b]:
            b += 1
        k = a + int(np.nanargmax(sm[a:b]))
        rows.append([a / fps, k / fps, b / fps, (sm[k] - rest) / eye_px])
    out = pd.DataFrame(rows, columns=cols)
    # spans that grew into each other while walking out are one extension
    if len(out) > 1:
        keep = [out.iloc[0].to_dict()]
        for r in out.iloc[1:].to_dict("records"):
            if r["onset_s"] <= keep[-1]["end_s"]:
                if r["peak_eu"] > keep[-1]["peak_eu"]:
                    keep[-1].update(peak_s=r["peak_s"], peak_eu=r["peak_eu"])
                keep[-1]["end_s"] = max(keep[-1]["end_s"], r["end_s"])
            else:
                keep.append(r)
        out = pd.DataFrame(keep, columns=cols)
    return out


def movement_table(t: np.ndarray, bend: np.ndarray):
    """(movements, rest, speed): one row per abdomen movement with start/end, direction of its
    first big deviation (``up`` = curl, ``down``), largest deviation each way and where its return
    to rest begins; the per-sample local rest and abdomen speed (deg/s, smoothed 0.1 s)."""
    t, x = np.asarray(t, float), np.asarray(bend, float)
    cols = ["start_s", "end_s", "direction", "max_up", "max_down", "return_start_s"]
    spans, rest = ac.movement_spans(t, x, return_rest=True)
    if len(t) < 2:
        return pd.DataFrame(columns=cols), rest, np.full(len(t), np.nan)
    fps = 1.0 / float(np.nanmedian(np.diff(t)))
    xs = pd.Series(x).interpolate(limit=int(0.5 * fps), limit_area="inside")
    xs = xs.rolling(max(1, int(round(0.1 * fps))) | 1, center=True, min_periods=1).median().to_numpy()
    speed = np.abs(np.gradient(xs, t))
    speed = pd.Series(speed).rolling(max(1, int(round(0.1 * fps))) | 1, center=True, min_periods=1).mean().to_numpy()
    dev = xs - rest
    rows = []
    for s0, s1 in spans:
        a, b = int(np.searchsorted(t, s0)), int(np.searchsorted(t, s1, side="right"))
        d = dev[a:b]
        fin = np.isfinite(d)
        if not fin.any():
            continue
        big = np.flatnonzero(fin & (np.abs(d) >= ac.MOVE_TRIGGER_DEG))
        first = d[big[0]] if big.size else d[np.nanargmax(np.abs(d))]
        peak = np.nanmax(np.abs(d))
        near = np.flatnonzero(fin & (np.abs(d) >= RETURN_FRAC * peak))
        r = a + int(near[-1]) + 1 if near.size else a
        rows.append(dict(start_s=s0, end_s=s1, direction="up" if first > 0 else "down",
                         max_up=float(np.nanmax(d)), max_down=float(np.nanmin(d)),
                         return_start_s=float(t[min(r, len(t) - 1)])))
    return pd.DataFrame(rows, columns=cols), rest, speed


def classify_event(onset: float, end: float, moves: pd.DataFrame, *, still: Callable[[float], bool],
                   tol: float = TOL_S) -> str:
    """Where a PER (onset..end) falls relative to the abdomen movements (see module doc)."""
    if moves is None or not len(moves):
        return "no abdomen movement"
    st, en, rt = (moves[c].to_numpy(float) for c in ("start_s", "end_s", "return_start_s"))
    if np.any(np.abs(st - onset) <= tol):
        return "starts together"
    if np.any((rt <= onset) & (onset <= en + tol)):
        return "abdomen returning to rest"
    if np.any((st > onset + tol) & (st <= end + tol)):
        return "abdomen starts at PER end"
    if np.any((st < onset) & (onset < rt)):
        return "inside: abdomen held" if still(onset) else "inside: abdomen moving"
    if not np.any((st <= end + tol) & (en >= onset - tol)):
        return "no abdomen movement"
    return "other"


def shift_moves(moves: pd.DataFrame, shift_s: float, total_s: float) -> pd.DataFrame:
    """Movements moved later by ``shift_s`` around a trial of length ``total_s`` (circular);
    one that wraps past the end is split in two."""
    rows = []
    for m in moves.to_dict("records"):
        s = (m["start_s"] + shift_s) % total_s
        dur, rdur = m["end_s"] - m["start_s"], m["return_start_s"] - m["start_s"]
        e, r = s + dur, s + rdur
        if e <= total_s:
            rows.append({**m, "start_s": s, "end_s": e, "return_start_s": r})
        else:
            rows.append({**m, "start_s": s, "end_s": total_s, "return_start_s": min(r, total_s)})
            rows.append({**m, "start_s": 0.0, "end_s": e - total_s, "return_start_s": max(0.0, r - total_s)})
    return pd.DataFrame(rows, columns=moves.columns)


def lagged_corr(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r between a[t] and b[t + k] for k = -max_lag..max_lag (NaN-aware). Positive k with
    the peak = b follows a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.full(len(lags), np.nan)
    n = len(a)
    for i, k in enumerate(lags):
        x, y = (a[: n - k], b[k:]) if k >= 0 else (a[-k:], b[: n + k])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 10 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
            r[i] = float(np.corrcoef(x[ok], y[ok])[0, 1])
    return lags, r
