"""Tuck / extension detector on the production eye->proboscis-tip distance (px).

A *tuck* is the proboscis pulled in tighter than its resting position: a fast drop (the
sharp step of the user's example trace) that lands and stays below rest. It is not the
return phase at the end of a PER. Candidates are found on the raw trace (so a one-frame
glitch is seen, then rejected) and confirmed on a lightly median-smoothed trace.

Thresholds are in eye units (eu = px / the fly's eye size) so the three rigs' camera
scales do not change what counts as a tuck.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["kind", "onset_s", "duration_s", "depth_px", "depth_eu", "half_recovery_s", "at_rest_before",
           "after_extension", "reject_reason", "rest_px"]


@dataclass(frozen=True)
class TuckParams:
    smooth_frames: int = 3       # centred median filter
    drop_eu: float = 0.08        # fast drop: at least this much ...
    drop_frames: int = 4         # ... within this many frames
    depth_eu: float = 0.10       # lands at least this far below rest ...
    min_below_s: float = 0.2     # ... and stays there at least this long
    rest_tol_eu: float = 0.05    # "at rest" = within this of rest (or above it)
    rise_eu: float = 0.10        # extension: above rest by this much ...
    max_nan_frac: float = 0.20   # windows with more missing frames are "insufficient"
    slow_min_s: float = 1.0      # a below-rest run this long with no fast entry = slow drift
    max_descent_s: float = 0.5   # a fast drop must reach depth within this
    merge_gap_s: float = 0.5     # below-rest stretches closer than this are one tuck

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "TuckParams":
        return cls(**json.loads(Path(path).read_text()))


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    return pd.Series(x).rolling(k, center=True, min_periods=1).median().to_numpy()


def _idx(t: float, fps: float, n: int) -> int:
    return int(min(max(round(t * fps), 0), n))


def nan_fraction(dist_px: np.ndarray, fps: float, window: tuple[float, float]) -> float:
    a, b = _idx(window[0], fps, len(dist_px)), _idx(window[1], fps, len(dist_px))
    seg = np.asarray(dist_px[a:b], dtype=float)
    return float(np.isnan(seg).mean()) if seg.size else 1.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each True run."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _merged_runs(mask: np.ndarray, gap: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in _runs(mask):
        if out and a - out[-1][1] < gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _detect(raw: np.ndarray, sm: np.ndarray, fps: float, rest: float, p: TuckParams,
            eye_px: float, dist_sm: np.ndarray | None = None, dist_rest: float = np.nan) -> pd.DataFrame:
    """Tuck = a fast drop that lands in a sustained below-rest stretch (it lasts until the signal
    is back within ``rest_tol`` of rest; stretches closer than ``merge_gap_s`` are one tuck). A fast drop that
    does not land is a glitch / PER return; a below-rest stretch entered slowly is a slow drift."""
    n = len(raw)
    drop_px, depth_px, tol_px, rise_px = (p.drop_eu * eye_px, p.depth_eu * eye_px,
                                          p.rest_tol_eu * eye_px, p.rise_eu * eye_px)
    min_below = max(1, int(round(p.min_below_s * fps)))
    descent = int(round(p.max_descent_s * fps))
    ff = pd.Series(raw).ffill().bfill().to_numpy()
    pre_max = pd.Series(ff).shift(1).rolling(p.drop_frames, min_periods=1).max().to_numpy()
    cand = np.zeros(n, bool)
    cand[1:] = ff[1:] <= pre_max[1:] - drop_px
    runs = [r for r in _merged_runs(sm < rest - depth_px, int(round(p.merge_gap_s * fps)))]
    run_of = np.full(n, -1)
    for k, (a, b) in enumerate(runs):
        run_of[a:b] = k
    claimed: set[int] = set()
    rows = []

    for a, b in _runs(cand):
        lo = max(0, a - p.drop_frames)
        seg = ff[lo:a]
        j = lo + len(seg) - 1 - int(np.argmax(seg[::-1]))   # LAST frame at the pre-drop level
        onset, pre_level = j + 1, ff[j]
        hit = run_of[onset:min(n, onset + descent + 1)]
        k = int(hit[hit >= 0][0]) if (hit >= 0).any() else -1
        base = dict(onset_s=onset / fps, at_rest_before=bool(pre_level >= rest - tol_px), rest_px=float(rest),
                    after_extension=bool(np.any(sm[max(0, onset - int(2 * fps)):onset] > rest + rise_px)))
        if k >= 0 and k in claimed:
            continue                                         # part of a tuck already counted
        ra, rb = runs[k] if k >= 0 else (onset, onset)
        k_min = onset + int(np.nanargmin(sm[onset:max(rb, onset + 1)])) if k >= 0 else onset
        depth = float(rest - sm[k_min])
        base.update(depth_px=depth, depth_eu=depth / eye_px)
        if k < 0 or (rb - ra) < min_below:
            reason = "per_return" if pre_level >= rest + rise_px else "glitch"
            rows.append(dict(base, kind="rejected", reject_reason=reason, duration_s=np.nan, half_recovery_s=np.nan))
            continue
        claimed.add(k)
        if dist_sm is not None and np.nanmax(dist_sm[onset:k_min + 1]) >= dist_rest + rise_px:
            rows.append(dict(base, kind="rejected", reject_reason="toward_anchor_extension",
                             duration_s=np.nan, half_recovery_s=np.nan))
            continue
        half = np.flatnonzero(sm[k_min:] >= rest - depth / 2)
        # the tuck lasts until the fly is back at rest (within rest_tol), not merely above the
        # depth line; it never runs into the next below-rest stretch
        stop = runs[k + 1][0] if k + 1 < len(runs) else n
        back = np.flatnonzero(sm[rb:stop] >= rest - tol_px)
        end = rb + int(back[0]) if back.size else stop
        rows.append(dict(base, kind="tuck", reject_reason="", duration_s=(end - onset) / fps,
                         half_recovery_s=(half[0] / fps) if half.size else np.nan))

    for k, (a, b) in enumerate(runs):
        if k in claimed or a == 0 or (b - a) < int(p.slow_min_s * fps):
            continue
        dmin = float(rest - np.nanmin(sm[a:b]))
        rows.append(dict(kind="rejected", onset_s=a / fps, duration_s=(b - a) / fps, depth_px=dmin,
                         depth_eu=dmin / eye_px, half_recovery_s=np.nan, at_rest_before=True,
                         after_extension=False, reject_reason="slow_drift", rest_px=float(rest)))

    ext, ext_rest = (sm, rest) if dist_sm is None else (dist_sm, dist_rest)
    for a, b in _runs(ext > ext_rest + rise_px):
        if (b - a) >= min_below:
            h = float(np.nanmax(ext[a:b]) - ext_rest)
            rows.append(dict(kind="extension", onset_s=a / fps, duration_s=(b - a) / fps, depth_px=h,
                             depth_eu=h / eye_px, half_recovery_s=np.nan, reject_reason="", rest_px=float(rest),
                             after_extension=False, at_rest_before=bool(a == 0 or ext[a - 1] <= ext_rest + tol_px)))
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values("onset_s").reset_index(drop=True)


def trial_rest(dist_px: np.ndarray, fps: float, window: tuple[float, float], p: TuckParams,
               eye_px: float) -> float:
    """Median distance in ``window`` after masking detected tucks/extensions (one iteration)."""
    raw = np.asarray(dist_px, dtype=float)
    sm = _smooth(raw, p.smooth_frames)
    a, b = _idx(window[0], fps, len(raw)), _idx(window[1], fps, len(raw))
    rest0 = float(np.nanmedian(sm[a:b]))
    ev = _detect(raw, sm, fps, rest0, p, eye_px)
    keep = np.ones(len(raw), bool)
    tol = p.rest_tol_eu * eye_px
    for r in ev.itertuples():
        if r.kind == "rejected" and r.reject_reason != "slow_drift":
            continue
        i = int(round(r.onset_s * fps))
        if r.kind == "extension":
            back = np.flatnonzero(sm[i:] <= rest0 + tol)
        else:
            back = np.flatnonzero(sm[i:] >= rest0 - tol)
        keep[i: i + (int(back[0]) if back.size else len(raw))] = False
    seg = sm[a:b][keep[a:b]]
    return float(np.nanmedian(seg)) if np.isfinite(seg).sum() else rest0


def detect_events(signal_px: np.ndarray, fps: float, rest_window: tuple[float, float], p: TuckParams,
                  eye_px: float, dist_px: np.ndarray | None = None) -> pd.DataFrame:
    """Tucks, extensions and rejected tuck-like candidates of one trial (columns ``COLUMNS``).

    ``signal_px`` is the trace a tuck drops in: the tip's forward position (``tip_signals``),
    or the eye->tip distance when no forward axis is given. ``dist_px`` (eye->tip distance)
    defines extensions and vetoes a backward swing made while the proboscis extends
    (``toward_anchor_extension``)."""
    raw = np.asarray(signal_px, dtype=float)
    rest = trial_rest(raw, fps, rest_window, p, eye_px)
    dist_sm, dist_rest = None, np.nan
    if dist_px is not None:
        d = np.asarray(dist_px, dtype=float)
        dist_sm, dist_rest = _smooth(d, p.smooth_frames), trial_rest(d, fps, rest_window, p, eye_px)
    return _detect(raw, _smooth(raw, p.smooth_frames), fps, rest, p, eye_px, dist_sm, dist_rest)


# --- round 2: clear tucks -------------------------------------------------------------------
# Fitted to the user's 45 round-1 verdicts: their tucks are big or long drops of the PER value
# from a flat, PER-free baseline; dips inside PER activity, on wobbly traces, slow sags and
# small brief dips were "not a tuck".

@dataclass(frozen=True)
class ClearParams:
    smooth_s: float = 0.25        # centred median filter
    depth_eu: float = 0.12        # below rest by at least this (and depth_noise x the trial's noise)
    depth_noise: float = 5.0
    tol_eu: float = 0.05          # back "at rest" = within this of rest
    merge_s: float = 1.0          # below-rest stretches closer than this are one tuck
    pre_max_eu: float = 0.25      # no PER (value above rest by this) in the 3 s before
    pre_sd_eu: float = 0.08       # steady in the 2 s before ...
    pre5_range_eu: float = 0.15   # ... and flat over the 5 s before
    step_eu: float = 0.10         # a fast step: at least this deep within 1 s of onset
    min_dur_s: float = 0.75
    big_eu: float = 0.25          # big: this deep ...
    long_eu: float = 0.12         # ... or long: this deep for at least long_s
    long_s: float = 5.0
    dist_rise_eu: float = 0.10    # eye->tip distance rising this much = extension toward the tube
    recover_s: float = 1.0        # a fast recovery: rising back by recover_frac of the depth within this
    recover_frac: float = 0.6     # ... ends the tuck part (the user wants a tuck split into its clear parts)
    hold_s: float = 2.0           # ... if it then stays above half the depth this long (a bounce does not)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


CLEAR_COLUMNS = ["onset_s", "end_s", "duration_s", "depth_eu", "step_eu", "pre_max_eu", "pre_sd_eu",
                 "pre5_range_eu", "dist_rise_eu", "noise_eu", "tuck", "reject_reason"]


def _mode(x: np.ndarray, bin_px: float = 0.5) -> float:
    """Most common level (histogram peak, lightly smoothed): the resting position even when a
    PER fills part of the window."""
    x = x[np.isfinite(x)]
    if not x.size:
        return float("nan")
    edges = np.arange(x.min(), x.max() + 2 * bin_px, bin_px)
    h, e = np.histogram(x, bins=edges)
    h = np.convolve(h, np.ones(5) / 5, "same")
    return float(e[np.argmax(h)] + bin_px / 2)


def _last_at_level(sm: np.ndarray, a: int, j: int, tol: float) -> int:
    """Last frame in ``sm[a:j+1]`` still within ``tol`` of that window's high level: where a
    fast drop starts."""
    seg = sm[a:j + 1]
    return a + int(np.flatnonzero(seg >= np.nanmax(seg) - tol)[-1])


def detect_clear_tucks(per: np.ndarray, dist: np.ndarray, fps: float, odor_on_s: float, eye_px: float,
                       p: ClearParams = ClearParams()) -> pd.DataFrame:
    """Every below-rest stretch of the PER value with its features, ``tuck`` True for a clear
    tuck (else ``reject_reason`` lists why). Rest = the most common pre-odor level; ``attrs``
    carries ``rest`` and ``dist_rest``."""
    k = max(1, int(round(p.smooth_s * fps))) | 1
    sm = pd.Series(np.asarray(per, float)).rolling(k, center=True, min_periods=1).median().to_numpy()
    ds = pd.Series(np.asarray(dist, float)).rolling(k, center=True, min_periods=1).median().to_numpy()
    n, on = len(sm), int(round(odor_on_s * fps))
    pre = sm[:on]
    rest, drest = _mode(pre), _mode(ds[:on])
    near = pre[np.abs(pre - rest) < 0.1 * eye_px]
    noise = 1.4826 * float(np.nanmedian(np.abs(near - rest))) if near.size else 0.0
    thr = max(p.depth_eu * eye_px, p.depth_noise * noise)
    tol = max(p.tol_eu * eye_px, 2 * noise)
    # one excursion = one continuous stay below rest (past tol) that reaches the depth line;
    # inside it a fast recovery ends a part and a later fast drop starts the next part
    rise_w = max(1, int(round(p.recover_s * fps)))
    hold = max(1, int(round(p.hold_s * fps)))
    rmax = pd.Series(sm).rolling(rise_w + 1, min_periods=1).max().to_numpy()
    rmin = pd.Series(sm).rolling(rise_w + 1, min_periods=1).min().to_numpy()
    parts: list[tuple[int, int]] = []
    for xo, xe in _merged_runs(sm < rest - tol, int(round(p.merge_s * fps))):
        if not np.nanmin(sm[xo:xe]) < rest - thr:
            continue
        # the first part starts at the excursion's first fast drop (a shallow sag before it is
        # not the tuck); with no fast drop the whole excursion is one part (rejected as slow)
        fast = np.flatnonzero((sm[xo:xe] <= rmax[xo:xe] - p.step_eu * eye_px) & (sm[xo:xe] < rest - thr))
        s = xo
        if len(fast):
            j = xo + int(fast[0])
            s = _last_at_level(sm, max(0, j - rise_w), j, tol)
        while s is not None:
            e, lo = xe, np.inf
            for k in range(s, xe):
                lo = min(lo, sm[k]) if np.isfinite(sm[k]) else lo
                dk = rest - lo
                if (dk >= thr and k > s + 1 and sm[k] - rmin[k] >= p.recover_frac * dk
                        and np.nanmin(sm[k:k + hold]) >= rest - 0.5 * dk):
                    e = k
                    break
            parts.append((s, e))
            nxt = np.flatnonzero((sm[e:xe] <= rmax[e:xe] - thr) & (sm[e:xe] < rest - thr)) if e < xe else []
            if len(nxt):
                j = e + int(nxt[0])
                s = _last_at_level(sm, max(e, j - rise_w), j, tol)
            else:
                s = None
    rows = []
    for o, e in parts:
        a, b = o, max(o + 1, e)
        kmin = a + int(np.nanargmin(sm[a:b]))
        w1 = sm[o:min(n, o + int(fps))]
        w2, w3, w5 = (sm[max(0, o - int(s * fps)):o] for s in (2, 3, 5))
        f = dict(onset_s=o / fps, end_s=e / fps, duration_s=(e - o) / fps,
                 depth_eu=float(rest - np.nanmin(sm[a:b])) / eye_px,
                 step_eu=float(rest - np.nanmin(w1)) / eye_px if w1.size else 0.0,
                 pre_max_eu=float(np.nanmax(w3) - rest) / eye_px if w3.size else np.nan,
                 pre_sd_eu=float(np.nanstd(w2)) / eye_px if w2.size else np.nan,
                 pre5_range_eu=float(np.nanmax(w5) - np.nanmin(w5)) / eye_px if w5.size > fps else np.nan,
                 dist_rise_eu=float(np.nanmax(ds[o:kmin + 1]) - drest) / eye_px, noise_eu=noise / eye_px)
        why = []
        if o == 0:
            why.append("starts_at_0")
        if not f["pre_max_eu"] <= p.pre_max_eu:
            why.append("after_PER")
        if not f["pre_sd_eu"] <= p.pre_sd_eu:
            why.append("unstable_before")
        if not f["pre5_range_eu"] <= p.pre5_range_eu:
            why.append("not_flat_before")
        if f["step_eu"] < p.step_eu:
            why.append("slow")
        if f["duration_s"] < p.min_dur_s:
            why.append("short")
        if not (f["depth_eu"] >= p.big_eu or (f["depth_eu"] >= p.long_eu and f["duration_s"] >= p.long_s)):
            why.append("small")
        if f["dist_rise_eu"] >= p.dist_rise_eu:
            why.append("dist_rises")
        rows.append(dict(f, tuck=not why, reject_reason=",".join(why)))
    out = pd.DataFrame(rows, columns=CLEAR_COLUMNS)
    out.attrs.update(rest=rest, dist_rest=drest)
    return out
