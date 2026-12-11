"""M: per-trial lead-lag between abdomen and proboscis (spec section 10).

Estimator A works per event: each detector onset is refined by a two-segment
change-point fit (``fit_onset``).  Estimator B works per trial (later tasks).

Sign convention everywhere: A: lag = abdomen onset - PER onset.
B: r(k) = corr(PER speed[t], abdomen speed[t + k]).  In both, negative means the
abdomen moves first and positive means it follows the proboscis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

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


# ---------------------------------------------------------------------------
# Estimator A: refine every event, pair PER events with abdomen onsets, count drops
# ---------------------------------------------------------------------------
PAIR_TOL_S = 1.0
PER_KINDS = ("extension", "tuck")
ABD_KIND = "abd_move"
PAIR_COLUMNS = ["per_event_id", "trial_key", "kind", "window", "per_onset_s", "per_onset_ref_s", "per_ok",
                "abd_event_id", "abd_onset_s", "abd_onset_ref_s", "abd_ok", "abd_direction", "det_lag_s",
                "lag_s", "kept", "status"]
STATUSES = ("kept", "no_abdomen_onset", "per_fit_failed", "abd_fit_failed", "both_fits_failed")
OUTSIDE_TRACE = "outside_trace"
COUNT_COLUMNS = ["cohort", "phase", "group", "kind", "status", "n_events", "n_flies"]
_FIT_COLUMNS = ["onset_ref_s", "dbic", "fit_ok", "fit_reason", "fit_level", "fit_slope", "fit_t_start", "fit_t_end"]


def refine_events(events: pd.DataFrame, traces: Mapping[str, np.ndarray], *, per_signal: str = "per_eu",
                  abd_signal: str = "abd_bend") -> pd.DataFrame:
    """Fit every event's onset on its own signal (PER kinds on ``per_signal``, ``abd_move`` on ``abd_signal``).

    A trial absent from ``traces["keys"]`` gets ``fit_ok=False, fit_reason="no_trace"``.
    """
    out = events.copy().reset_index(drop=True)
    if "event_id" not in out.columns:
        out["event_id"] = np.arange(len(out))
    row_of = {k: i for i, k in enumerate(np.asarray(traces["keys"]).astype(str))}
    cols = {c: [] for c in _FIT_COLUMNS}
    for key, kind, t0 in zip(out["trial_key"].astype(str), out["kind"], out["onset_s"]):
        sig = abd_signal if kind == ABD_KIND else per_signal
        i = row_of.get(key)
        if i is None or sig not in traces:
            f = None
        else:
            f = fit_onset(np.asarray(traces[sig])[i], float(t0))
        if f is None:
            vals = (np.nan, np.nan, False, "no_trace", np.nan, np.nan, np.nan, np.nan)
        else:
            vals = (f.onset_s, f.dbic, bool(f.ok), f.reason, f.level, f.slope, f.t_start, f.t_end)
        for c, v in zip(_FIT_COLUMNS, vals):
            cols[c].append(v)
    for c in _FIT_COLUMNS:
        out[c] = pd.Series(cols[c], index=out.index, dtype=bool if c == "fit_ok" else None)
    return out


def _status(per_ok: bool, abd_ok: bool) -> str:
    if per_ok and abd_ok:
        return "kept"
    if not per_ok and not abd_ok:
        return "both_fits_failed"
    return "abd_fit_failed" if per_ok else "per_fit_failed"


def pair_events(events: pd.DataFrame, *, tol_s: float = PAIR_TOL_S) -> pd.DataFrame:
    """One row per PER event, paired with the same trial's nearest (by detector onset) abdomen onset.

    ``lag_s = abd_onset_ref_s - per_onset_ref_s`` (negative: abdomen first), only when both fits are ok.
    The same abdomen movement may serve two PER events.
    """
    ev = events.reset_index(drop=True)
    if "event_id" not in ev.columns:
        ev = ev.assign(event_id=np.arange(len(ev)))
    abd_all = ev[ev["kind"] == ABD_KIND]
    abd_by_trial = {k: g.sort_values("onset_s", kind="stable") for k, g in abd_all.groupby("trial_key")}
    rows = []
    for r in ev[ev["kind"].isin(PER_KINDS)].itertuples(index=False):
        base = dict(per_event_id=r.event_id, trial_key=r.trial_key, kind=r.kind,
                    window=getattr(r, "window", None), per_onset_s=r.onset_s, per_onset_ref_s=r.onset_ref_s,
                    per_ok=bool(r.fit_ok))
        g = abd_by_trial.get(r.trial_key)
        pick = None
        if g is not None and len(g):
            d = np.abs(g["onset_s"].to_numpy(float) - r.onset_s)
            order = np.arange(len(g))             # g is sorted by onset: earlier wins ties
            score = d - 1e-12 * (len(g) - order)
            j = int(np.argmin(score))
            if d[j] <= tol_s + 1e-9:
                pick = g.iloc[j]
        if pick is None:
            rows.append({**base, "abd_event_id": np.nan, "abd_onset_s": np.nan, "abd_onset_ref_s": np.nan,
                         "abd_ok": False, "abd_direction": None, "det_lag_s": np.nan, "lag_s": np.nan,
                         "kept": False, "status": "no_abdomen_onset"})
            continue
        a_ok = bool(pick["fit_ok"])
        kept = base["per_ok"] and a_ok
        rows.append({**base, "abd_event_id": pick["event_id"], "abd_onset_s": pick["onset_s"],
                     "abd_onset_ref_s": pick["onset_ref_s"], "abd_ok": a_ok,
                     "abd_direction": pick.get("direction"),
                     "det_lag_s": pick["onset_s"] - r.onset_s,
                     "lag_s": pick["onset_ref_s"] - r.onset_ref_s if kept else np.nan,
                     "kept": kept, "status": _status(base["per_ok"], a_ok)})
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def event_counts(pairs: pd.DataFrame, refined: pd.DataFrame, trials: pd.DataFrame, *,
                 outside: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long-format drop accounting: PER events by pairing status, ``abd_move`` rows by fit outcome,
    and events outside the trace (``OUTSIDE_TRACE``)."""
    parts = []
    if len(pairs):
        parts.append(pairs[["trial_key", "kind", "status"]])
    abd = refined[refined["kind"] == ABD_KIND] if len(refined) else refined
    if len(abd):
        st = np.where(abd["fit_ok"].astype(bool), "fit_ok", abd["fit_reason"].astype(str))
        parts.append(pd.DataFrame(dict(trial_key=abd["trial_key"].to_numpy(), kind=ABD_KIND, status=st)))
    if outside is not None and len(outside):
        parts.append(pd.DataFrame(dict(trial_key=outside["trial_key"].to_numpy(),
                                       kind=outside["kind"].to_numpy(), status=OUTSIDE_TRACE)))
    if not parts:
        return pd.DataFrame(columns=COUNT_COLUMNS)
    allr = pd.concat(parts, ignore_index=True)
    meta = trials.drop_duplicates("trial_key")[["trial_key", "cohort", "phase", "group", "fly_id"]]
    allr = allr.merge(meta, on="trial_key", how="left")
    g = allr.groupby(["cohort", "phase", "group", "kind", "status"], dropna=False)
    out = g.agg(n_events=("trial_key", "size"), n_flies=("fly_id", "nunique")).reset_index()
    return out[COUNT_COLUMNS]
