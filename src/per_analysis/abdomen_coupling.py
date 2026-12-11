"""Part C: proboscis events (clear tucks, extensions) vs abdomen movement.

* The abdomen table of a production fly is found by eye position (:func:`match_geometry_fly`),
  never by slot number alone: the geometry run numbers its own slots.
* Event-triggered averages of an abdomen signal around each event onset
  (:func:`event_triggered`), against a null from circularly shifting each trial's signal
  (:func:`null_triggered`), which keeps the signal's own statistics and breaks only its timing
  relative to the events.
* Curl coincidence: does an abdomen curl start within ``tol_s`` of the event
  (:func:`curl_within`; lag = curl onset - event onset, negative = abdomen first)?

Proboscis events come from production fbpipe tracking only; the abdomen model gives the
abdomen. Frames where the pipeline marks the abdomen as a neighbour's are NaN.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from per_analysis.tucks import _merged_runs

SLOT_TOL_PX = 25.0
SMOOTH_S = 0.25
EXT_EU = 0.25           # extension: smoothed eye->tip distance >= rest + 0.25 eu ...
EXT_MIN_S = 0.3         # ... for >= 0.3 s; onset = where it first left rest + EXT_START_EU
EXT_START_EU = 0.10
EXT_MERGE_S = 0.25
CURL_RISE_DEG = 10.0
CURL_MIN_S = 0.3


def _median_xy(path: Path) -> tuple[float, float] | None:
    try:
        g = pd.read_parquet(path, columns=["eye_x", "eye_y"])
    except Exception:  # noqa: BLE001 - unreadable table = no match
        return None
    if not len(g):
        return None
    return float(np.nanmedian(g["eye_x"])), float(np.nanmedian(g["eye_y"]))


def match_geometry_fly(eye_xy: tuple[float, float], geometry_dir, fly_number, *,
                       tol_px: float = SLOT_TOL_PX) -> Path | None:
    """The ``<trial>_fly*_geometry.parquet`` in ``geometry_dir`` whose median eye lies nearest
    the production fly's ``eye_xy`` and within ``tol_px``; the fly's own slot number wins a tie.
    None when the folder is missing or no slot is that close."""
    d = Path(geometry_dir)
    if not d.is_dir() or not all(np.isfinite(eye_xy)):
        return None
    best, best_d = None, math.inf
    for f in sorted(d.glob("*_fly*_geometry.parquet")):
        xy = _median_xy(f)
        if xy is None:
            continue
        dist = math.hypot(xy[0] - eye_xy[0], xy[1] - eye_xy[1])
        own = f.name.endswith(f"_fly{fly_number}_geometry.parquet")
        if dist <= tol_px and (dist < best_d - 1e-9 or (abs(dist - best_d) <= 1e-9 and own)):
            best, best_d = f, dist
    return best


def load_abdomen(path, fps: float | None = None) -> dict | None:
    """``{t, bend, angle, tip_disp, tip_x, tip_y, abd_x, abd_y, eye_x, eye_y, pro_x, pro_y}``
    arrays from a geometry table, neighbour-abdomen frames NaN in bend, angle, tip_disp and the
    tip and abdomen points (the eye and proboscis points keep their values; ``pro_*`` is the
    abdomen model's proboscis, used only for the ventral side, never as PER); a missing column
    gives an all-NaN array. None when unreadable. With ``fps`` (the production trial's), ``t`` = ``frame / fps``: the same
    clock as production event onsets and ``odor_on_s`` (frame counts at the nominal rate). The
    table's ``timestamp`` is the camera's real clock, which on some rigs runs ~2 % slow and would
    drift ~1 s from the production times by mid-trial."""
    try:
        g = pd.read_parquet(path)
    except Exception:  # noqa: BLE001
        return None
    if not {"timestamp", "abdomen_bend_deg"} <= set(g.columns) or not len(g):
        return None
    bend = g["abdomen_bend_deg"].to_numpy(float).copy()
    ang = g["abdomen_angle_deg"].to_numpy(float).copy() if "abdomen_angle_deg" in g else np.full(len(g), np.nan)
    tip = g["abdomen_tip_disp_px"].to_numpy(float).copy() if "abdomen_tip_disp_px" in g else np.full(len(g), np.nan)
    if "abdomen_angle_pct" in g:
        foreign = np.isfinite(bend) & ~np.isfinite(g["abdomen_angle_pct"].to_numpy(float))
        bend[foreign], ang[foreign], tip[foreign] = np.nan, np.nan, np.nan
    else:
        foreign = np.zeros(len(g), bool)

    def col(name, mask=None):
        a = g[name].to_numpy(float).copy() if name in g else np.full(len(g), np.nan)
        if mask is not None:
            a[mask] = np.nan
        return a
    if fps and "frame" in g:
        t = g["frame"].to_numpy(float) / float(fps)
    else:
        t = g["timestamp"].to_numpy(float)
    return dict(t=t, bend=bend, angle=ang, tip_disp=tip,
                tip_x=col("tip_x", foreign), tip_y=col("tip_y", foreign),
                abd_x=col("abdomen_x", foreign), abd_y=col("abdomen_y", foreign),
                eye_x=col("eye_x"), eye_y=col("eye_y"),
                pro_x=col("proboscis_x"), pro_y=col("proboscis_y"))


def _smooth(x, fps, s=SMOOTH_S):
    k = max(1, int(round(s * fps))) | 1
    return pd.Series(np.asarray(x, float)).rolling(k, center=True, min_periods=1).median().to_numpy()


def extension_runs(dist_px: np.ndarray, fps: float, rest: float, eye_px: float, *,
                   ext_eu: float = EXT_EU, min_s: float = EXT_MIN_S, start_eu: float = EXT_START_EU,
                   merge_s: float = EXT_MERGE_S) -> np.ndarray:
    """Int ``(k, 2)`` ``[start, stop)`` frames of the accepted extensions (see
    ``extension_events``); ``(0, 2)`` when ``eye_px`` or ``rest`` is invalid."""
    if not (eye_px > 0) or not np.isfinite(rest):
        return np.empty((0, 2), int)
    sm = _smooth(dist_px, fps)
    above = np.where(np.isfinite(sm), sm > rest + start_eu * eye_px, False)
    high = np.where(np.isfinite(sm), sm >= rest + ext_eu * eye_px, False)
    need = max(1, int(round(min_s * fps)))
    runs = [(a, b) for a, b in _merged_runs(above, max(1, int(round(merge_s * fps))))
            if a > 0 and high[a:b].sum() >= need]
    return np.array(runs, int).reshape(-1, 2)


def extension_events(dist_px: np.ndarray, fps: float, rest: float, eye_px: float, *,
                     ext_eu: float = EXT_EU, min_s: float = EXT_MIN_S, start_eu: float = EXT_START_EU,
                     merge_s: float = EXT_MERGE_S) -> np.ndarray:
    """Onset times (s) of extensions: runs of the smoothed distance above rest + ``start_eu``
    (gaps < ``merge_s`` merged) holding >= ``min_s`` above rest + ``ext_eu``. A run already
    under way at frame 0 has no onset."""
    runs = extension_runs(dist_px, fps, rest, eye_px, ext_eu=ext_eu, min_s=min_s,
                          start_eu=start_eu, merge_s=merge_s)
    return runs[:, 0] / fps


def curl_onsets(t: np.ndarray, bend: np.ndarray, *, rise_deg: float = CURL_RISE_DEG,
                min_s: float = CURL_MIN_S) -> np.ndarray:
    """Onset times of abdomen curls: bend above the trial's median bend by >= ``rise_deg`` for
    >= ``min_s`` (the abdomen pipeline's curl)."""
    t, bend = np.asarray(t, float), np.asarray(bend, float)
    if len(t) < 2 or not np.isfinite(bend).any():
        return np.array([])
    fps = 1.0 / float(np.nanmedian(np.diff(t)))
    rest = float(np.nanmedian(bend))
    above = np.where(np.isfinite(bend), bend > rest + rise_deg, False)
    need = max(1, int(round(min_s * fps)))
    return np.array([t[a] for a, b in _merged_runs(above, 1) if a > 0 and (b - a) >= need])


MOVE_TRIGGER_DEG = 10.0   # a movement: bend >= 10 deg away from rest, up OR down, ...
MOVE_MIN_S = 0.3          # ... for >= 0.3 s; it spans from leaving rest until back at rest
MOVE_RETURN_DEG = 3.0     # "at rest" = within max(3 deg, 2.5 x rest noise) of the rest level
MOVE_MERGE_S = 0.25
MOVE_MAX_NAN_S = 0.5      # neighbour-abdomen gaps up to this long are bridged


def resting_bend(bend: np.ndarray) -> float:
    """The trial's resting bend: the most common level (1-deg histogram peak), refined to the
    median of the samples within 5 deg of it. Not the trial median, which a long movement drags."""
    from per_analysis.tucks import _mode
    x = np.asarray(bend, float)
    if not np.isfinite(x).any():
        return float("nan")
    r = _mode(x, bin_px=1.0)
    return float(np.nanmedian(x[np.abs(x - r) < 5.0]))


def movement_spans(t: np.ndarray, bend: np.ndarray, *, trigger_deg: float = MOVE_TRIGGER_DEG,
                   min_s: float = MOVE_MIN_S, return_deg: float = MOVE_RETURN_DEG,
                   merge_s: float = MOVE_MERGE_S, max_nan_s: float = MOVE_MAX_NAN_S, return_rest: bool = False):
    """Abdomen movements as (start, end) times: the bend leaves its resting level -- up (curl)
    or down -- by >= ``trigger_deg`` for >= ``min_s``, and the movement lasts from where it first
    left rest until it is back at rest (user rule 2026-12-09: "both up and down until return to
    baseline"). Rest is local (see below), so a posture shift across a move does not stretch it.
    Moves closer than ``merge_s`` are one movement. ``return_rest`` -> (spans, per-sample rest)."""
    t, x = np.asarray(t, float), np.asarray(bend, float)
    if len(t) < 2 or np.isfinite(x).sum() < 2:
        return ([], np.full(len(x), np.nan)) if return_rest else []
    fps = 1.0 / float(np.nanmedian(np.diff(t)))
    s = pd.Series(x).interpolate(limit=max(1, int(round(max_nan_s * fps))), limit_area="inside")
    x = s.rolling(max(1, int(round(0.1 * fps))) | 1, center=True, min_periods=1).median().to_numpy()
    need = max(1, int(round(min_s * fps)))
    # rest follows the local level: the trial's resting bend marks the big moves (>= trigger),
    # those +-1 s are masked, and rest = a 5 s rolling median of what is left, bridged linearly
    # across each move -- so a fly that settles at a new posture returns to "rest" at the new one
    dev0 = np.abs(x - resting_bend(x))
    big = [(a, b) for a, b in _merged_runs(np.isfinite(dev0) & (dev0 >= trigger_deg), 1) if b - a >= need]
    quiet = x.copy()
    pad = int(round(1.0 * fps))
    for a, b in big:
        quiet[max(0, a - pad):b + pad] = np.nan
    base = pd.Series(quiet).rolling(int(round(5.0 * fps)) | 1, center=True,
                                    min_periods=max(1, int(round(0.5 * fps)))).median()
    base = base.interpolate(limit_area="inside").ffill().bfill().to_numpy()
    if not np.isfinite(base).any():
        base = np.full(len(x), resting_bend(x))
    dev = np.abs(x - base)
    near = dev[np.isfinite(dev) & (dev < 5.0)]
    noise = 1.4826 * float(np.median(near)) if near.size else 0.0
    ret = max(return_deg, 2.5 * noise)
    fin = np.isfinite(dev)
    core = fin & (dev >= trigger_deg)
    away = fin & (dev > ret)
    spans = []
    for a, b in _merged_runs(core, 1):
        if b - a < need:
            continue
        while a > 0 and away[a - 1]:
            a -= 1
        while b < len(x) and away[b]:
            b += 1
        spans.append([a, b])
    gap = max(1, int(round(merge_s * fps)))
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    spans = [(float(t[a]), float(t[min(b, len(t) - 1)])) for a, b in out]
    return (spans, base) if return_rest else spans


def curl_within(events: pd.DataFrame, curls: Mapping[str, np.ndarray], *, tol_s: float = 1.0) -> pd.DataFrame:
    """Per event: ``curl`` (a curl onset within ``tol_s``) and ``lag_s`` (nearest curl onset -
    event onset; negative = abdomen first; NaN when none within ``tol_s``). Events whose trial
    has no abdomen data get ``curl`` NaN."""
    rows = []
    for k, on in zip(events["trial_key"], events["onset_s"]):
        c = curls.get(k)
        if c is None:
            rows.append(dict(curl=np.nan, lag_s=np.nan))
            continue
        lags = np.asarray(c, float) - float(on)
        near = lags[np.abs(lags) <= tol_s + 1e-9]
        lag = float(near[np.argmin(np.abs(near))]) if len(near) else np.nan
        rows.append(dict(curl=bool(len(near)), lag_s=lag))
    return pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _grid(half_window_s: float, dt: float) -> np.ndarray:
    n = int(round(half_window_s / dt))
    return np.arange(-n, n + 1) * dt


def _sample(t: np.ndarray, v: np.ndarray, times: np.ndarray) -> np.ndarray:
    fs = 1.0 / float(np.nanmedian(np.diff(t)))
    i = np.round((times - t[0]) * fs).astype(int)
    ok = (i >= 0) & (i < len(v))
    out = np.full(len(times), np.nan)
    out[ok] = v[i[ok]]
    return out


def event_triggered(events: pd.DataFrame, signals: Mapping[str, tuple[np.ndarray, np.ndarray]], *,
                    half_window_s: float = 5.0, dt: float = 0.05) -> pd.DataFrame:
    """Long table (``event_id``, ``t_rel``, ``value``): each event's trial signal (nearest
    sample) at onset + t_rel. Past the trial's edges, and in neighbour/untracked frames, NaN.
    ``event_id`` = the event's position in ``events``."""
    grid = _grid(half_window_s, dt)
    out = []
    for i, (k, on) in enumerate(zip(events["trial_key"], events["onset_s"])):
        s = signals.get(k)
        if s is None or len(s[0]) < 2:
            continue
        out.append(pd.DataFrame(dict(event_id=i, t_rel=grid, value=_sample(s[0], s[1], float(on) + grid))))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["event_id", "t_rel", "value"])


def null_triggered(events: pd.DataFrame, signals: Mapping[str, tuple[np.ndarray, np.ndarray]], *,
                   half_window_s: float = 5.0, dt: float = 0.05, n_shifts: int = 200,
                   seed: int = 0, baseline: tuple[float, float] | None = None) -> pd.DataFrame:
    """Null of the event-averaged trace: ``n_shifts`` times, every event's trial signal is
    circularly shifted by its own random offset (at least 2 x the half window), and the mean over
    events is taken. With ``baseline`` = (a, b), each shifted event has its own mean over
    ``a <= t_rel < b`` subtracted first, exactly as the observed traces are. Returns ``t_rel``,
    ``mean``, ``lo`` (2.5 %), ``hi`` (97.5 %)."""
    rng = np.random.default_rng(seed)
    grid = _grid(half_window_s, dt)
    trials = []
    for k, on in zip(events["trial_key"], events["onset_s"]):
        s = signals.get(k)
        if s is not None and len(s[0]) >= 2:
            trials.append((np.asarray(s[0], float), np.asarray(s[1], float), float(on)))
    if not trials:
        return pd.DataFrame(columns=["t_rel", "mean", "lo", "hi"])
    means = np.empty((n_shifts, len(grid)))
    for j in range(n_shifts):
        rows = []
        for t, v, on in trials:
            fs = 1.0 / float(np.nanmedian(np.diff(t)))
            lo = int(math.ceil(2 * half_window_s * fs))
            hi = len(v) - lo
            k = int(rng.integers(lo, hi)) if hi > lo else int(rng.integers(1, max(2, len(v))))
            r = _sample(t, np.roll(v, k), on + grid)
            if baseline is not None:
                with np.errstate(all="ignore"):
                    r = r - np.nanmean(r[(grid >= baseline[0]) & (grid < baseline[1])])
            rows.append(r)
        with np.errstate(all="ignore"):
            means[j] = np.nanmean(np.vstack(rows), axis=0)
    return pd.DataFrame(dict(t_rel=grid, mean=np.nanmean(means, axis=0),
                             lo=np.nanpercentile(means, 2.5, axis=0), hi=np.nanpercentile(means, 97.5, axis=0)))


def hit_rate(trial_keys: np.ndarray, onsets: np.ndarray, curls: Mapping[str, np.ndarray], *,
             tol_s: float = 1.0) -> float:
    """Share of events with a curl onset within ``tol_s`` (as :func:`curl_within`), vectorised for
    the shuffled-event null: every trial is laid on one long time axis 10^6 s apart."""
    keys = list(curls)
    off = {k: i * 1e6 for i, k in enumerate(keys)}
    allc = np.sort(np.concatenate([np.asarray(curls[k], float) + off[k] for k in keys])) if keys else np.array([])
    ok = np.array([k in off for k in trial_keys])
    if not ok.any() or not len(allc):
        return 0.0 if ok.any() else float("nan")
    x = np.asarray(onsets, float)[ok] + np.array([off[k] for k in np.asarray(trial_keys)[ok]])
    i = np.searchsorted(allc, x)
    lo = np.abs(x - allc[np.clip(i - 1, 0, len(allc) - 1)])
    hi = np.abs(allc[np.clip(i, 0, len(allc) - 1)] - x)
    return float(np.mean(np.minimum(lo, hi) <= tol_s + 1e-9))
