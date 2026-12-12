"""M: per-trial lead-lag between abdomen and proboscis (spec section 10).

Estimator A works per event: each detector onset is refined by a two-segment
change-point fit (``fit_onset``).  Estimator B works per trial: prewhitened 40 fps
cross-correlation of PER speed and abdomen speed, both made by ``speed_from_position``.

Sign convention everywhere: A: lag = abdomen onset - PER onset.
B: r(k) = corr(PER speed[t], abdomen speed[t + k]).  In both, negative means the
abdomen moves first and positive means it follows the proboscis.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.linalg import solve_toeplitz
from scipy.stats import rankdata

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs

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


# --------------------------------------------------------------------------- summaries and tests
RESOLUTION_MS = 50.0
MIN_FLIES = 8
MIN_EVENTS = 20
N_BOOT = 2000
N_PERM = 5000
_FRACS = ("abd_first", "simultaneous", "per_first")
SUMMARY_KEYS = ["n", "n_flies", "underpowered", "median_ms", "ci_lo_ms", "ci_hi_ms"] + [
    f"frac_{k}{sfx}" for k in _FRACS for sfx in ("", "_lo", "_hi")] + [
    "frac_lag_neg", "ci_within_resolution", "verdict"]
GROUP_TEST_KEYS = ["label_a", "label_b", "n_a", "n_b", "n_flies_a", "n_flies_b", "raw_median_a_ms",
                   "raw_median_b_ms", "diff_basis", "diff_ms", "diff_lo_ms", "diff_hi_ms", "p_perm", "tested", "note"]
WINDOW_TEST_KEYS = ["n_flies", "n_before", "n_during", "median_before_ms", "median_during_ms", "diff_ms",
                    "diff_lo_ms", "diff_hi_ms", "p_signflip", "tested"]


def lag_verdict(median_ms: float, lo_ms: float, hi_ms: float, *, resolution_ms: float = RESOLUTION_MS) -> str:
    """Words for a lag (abdomen minus PER): negative = abdomen first."""
    if not np.isfinite(median_ms):
        return "not estimated"
    if abs(median_ms) < resolution_ms:
        return "simultaneous within resolution"
    if median_ms <= -resolution_ms and hi_ms < 0:
        return "abdomen first"
    if median_ms >= resolution_ms and lo_ms > 0:
        return "PER first"
    return "unresolved"


def _clean(values, flies):
    v = np.asarray(values, dtype=float).ravel()
    f = np.asarray(flies).astype(str).ravel()
    if v.size != f.size:
        raise ValueError("values and flies must have one entry per event")
    ok = np.isfinite(v)
    return v[ok], f[ok]


def _nanmedian(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def lag_summary(lags_s, flies, *, n_boot: int = N_BOOT, seed: int = 0, min_flies: int = MIN_FLIES,
                min_n: int = MIN_EVENTS, unit: str = "events", resolution_ms: float = RESOLUTION_MS) -> dict:
    """Pooled median lag, fly-level bootstrap CI and the three lead/simultaneous/lag fractions."""
    v, f = _clean(lags_s, flies)
    n, n_flies = int(v.size), int(np.unique(f).size)
    out = {k: np.nan for k in SUMMARY_KEYS}
    out.update(n=n, n_flies=n_flies, underpowered=False, ci_within_resolution=False)
    if n_flies < min_flies or n < min_n:
        out.update(underpowered=True, verdict=f"underpowered (n = {n} {unit}, {n_flies} flies)")
        return out
    ms = v * 1000.0
    out["median_ms"] = float(np.median(ms))
    out["ci_lo_ms"], out["ci_hi_ms"] = fs.hier_ci(ms, f, stat=np.nanmedian, n_boot=n_boot, seed=seed)
    r = resolution_ms / 1000.0
    ind = {"abd_first": v <= -r, "simultaneous": np.abs(v) < r, "per_first": v >= r}
    for k, x in ind.items():
        x = x.astype(float)
        out[f"frac_{k}"] = float(x.mean())
        out[f"frac_{k}_lo"], out[f"frac_{k}_hi"] = fs.hier_ci(x, f, stat=np.nanmean, n_boot=n_boot, seed=seed)
    out["frac_lag_neg"] = float(np.mean(v < 0))
    out["ci_within_resolution"] = bool(out["ci_lo_ms"] > -resolution_ms and out["ci_hi_ms"] < resolution_ms)
    out["verdict"] = lag_verdict(out["median_ms"], out["ci_lo_ms"], out["ci_hi_ms"], resolution_ms=resolution_ms)
    return out


def odor_adjusted(lags_s: np.ndarray, odor: np.ndarray) -> np.ndarray:
    """Each lag minus the pooled median of its odor (NaN-ignoring)."""
    x = np.asarray(lags_s, dtype=float)
    o = np.asarray(odor).astype(str)
    out = np.full(x.shape, np.nan)
    for u in np.unique(o):
        m = o == u
        med = _nanmedian(x[m])
        out[m] = x[m] - med
    return out


def median_diff_stat(lags_s, in_b) -> Callable:
    """Statistic over resampled event indices for ``fs.hier_bootstrap``: median(b) - median(not b)."""
    lags_s, in_b = np.asarray(lags_s, float), np.asarray(in_b, bool)

    def stat(idx, axis=None):
        idx = np.asarray(idx)
        if idx.ndim == 2:                        # tolerate a vectorised hier_bootstrap
            return np.array([stat(row) for row in idx])
        i = idx.astype(int)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmedian(lags_s[i][in_b[i]]) - np.nanmedian(lags_s[i][~in_b[i]]))
    return stat


def group_test(values_s, flies, labels, *, order, odor=None, n_boot: int = N_BOOT, n_perm: int = N_PERM,
               seed: int = 0, min_flies: int = MIN_FLIES, min_n: int = MIN_EVENTS, unit: str = "events") -> dict:
    """Fly-level two-group test of the lag: permutation p on ranks, bootstrap CI of the median difference."""
    la, lb = order
    v = np.asarray(values_s, dtype=float).ravel()
    fl = np.asarray(flies).astype(str).ravel()
    lab = np.asarray(labels).astype(str).ravel()
    od = None if odor is None else np.asarray(odor).astype(str).ravel()
    ok = np.isfinite(v) & np.isin(lab, [la, lb])
    v, fl, lab = v[ok], fl[ok], lab[ok]
    od = None if od is None else od[ok]
    a, b = lab == la, lab == lb
    out = {k: np.nan for k in GROUP_TEST_KEYS}
    out.update(label_a=la, label_b=lb, n_a=int(a.sum()), n_b=int(b.sum()),
               n_flies_a=int(np.unique(fl[a]).size), n_flies_b=int(np.unique(fl[b]).size),
               diff_basis="odor-adjusted" if od is not None else "raw", tested=False, note="")
    if min(out["n_flies_a"], out["n_flies_b"]) < min_flies or min(out["n_a"], out["n_b"]) < min_n:
        out["note"] = (f"underpowered: {la} n = {out['n_a']} {unit}, {out['n_flies_a']} flies; "
                       f"{lb} n = {out['n_b']} {unit}, {out['n_flies_b']} flies")
        return out
    out["raw_median_a_ms"] = float(np.median(v[a]) * 1000)
    out["raw_median_b_ms"] = float(np.median(v[b]) * 1000)
    x = odor_adjusted(v, od) if od is not None else v
    out["diff_ms"] = float((np.median(x[a]) - np.median(x[b])) * 1000)
    ba = fs.hier_bootstrap(x[a], fl[a], stat=np.nanmedian, n_boot=n_boot, seed=seed)
    bb = fs.hier_bootstrap(x[b], fl[b], stat=np.nanmedian, n_boot=n_boot, seed=seed + 1)
    out["diff_lo_ms"], out["diff_hi_ms"] = (float(q) * 1000 for q in np.nanpercentile(ba - bb, [2.5, 97.5]))
    out["p_perm"] = fs.fly_perm_test(rankdata(x), fl, lab, n_perm=n_perm, seed=seed)
    out["tested"] = True
    return out


def window_test(lags_s, flies, windows, *, before=("before",), during=("onset_0_3", "during"),
                n_boot: int = N_BOOT, n_perm: int = N_PERM, seed: int = 0, min_flies: int = MIN_FLIES,
                min_n: int = MIN_EVENTS) -> dict:
    """Within-fly during-minus-before lag: sign-flip p of per-fly median differences, bootstrap CI."""
    v = np.asarray(lags_s, dtype=float).ravel()
    fl = np.asarray(flies).astype(str).ravel()
    w = np.asarray(windows).astype(str).ravel()
    fin = np.isfinite(v)
    is_b, is_d = fin & np.isin(w, list(before)), fin & np.isin(w, list(during))
    both = np.intersect1d(np.unique(fl[is_b]), np.unique(fl[is_d]))
    keep = np.isin(fl, both) & (is_b | is_d)
    v, fl, is_d = v[keep], fl[keep], is_d[keep]
    out = {k: np.nan for k in WINDOW_TEST_KEYS}
    out.update(n_flies=int(both.size), n_before=int((~is_d).sum()), n_during=int(is_d.sum()), tested=False)
    if both.size < min_flies or min(out["n_before"], out["n_during"]) < min_n:
        return out
    out["median_before_ms"] = float(np.median(v[~is_d]) * 1000)
    out["median_during_ms"] = float(np.median(v[is_d]) * 1000)
    out["diff_ms"] = out["median_during_ms"] - out["median_before_ms"]
    d = np.array([np.median(v[(fl == u) & is_d]) - np.median(v[(fl == u) & ~is_d]) for u in both])
    boot = fs.hier_bootstrap(np.arange(v.size, dtype=float), fl, stat=median_diff_stat(v, is_d),
                             n_boot=n_boot, seed=seed)
    out["diff_lo_ms"], out["diff_hi_ms"] = (float(q) * 1000 for q in np.nanpercentile(boot, [2.5, 97.5]))
    out["p_signflip"] = fs.fly_sign_flip(d, both, n_perm=n_perm, seed=seed)
    out["tested"] = True
    return out


# --------------------------------------------------------------------------- interval-jitter null (A)
JITTER_BIN_S = 1.0
SYNC_S = 0.1
N_JITTER = 1000
JITTER_KEYS = ["n_events", "n_flies", "n_pairs", "n_pair_flies", "underpowered", "tested", "obs_sync",
               "null_sync_mean", "null_sync_lo", "null_sync_hi", "p_sync", "obs_median_ms", "null_median_lo_ms",
               "null_median_hi_ms"]


def jitter_onsets(onsets_s: np.ndarray, rng: np.random.Generator, *, bin_s: float = JITTER_BIN_S) -> np.ndarray:
    """Interval jitter: each onset moves uniformly within its own bin ``[floor(t/bin)*bin, +bin)``.
    Bins are aligned to odor onset (time 0), so locking to the odor survives at ``bin_s`` resolution."""
    t = np.asarray(onsets_s, float)
    return np.floor(t / bin_s) * bin_s + rng.uniform(0.0, bin_s, size=t.shape)


def _paired_lags(x_det, x_ref, trial_idx, abd_det, abd_ref, abd_ok, abd_trial, tol_s):
    """Pair-events rule on one long time axis (trial i laid at ``i * 1e6`` s): nearest abdomen detector
    onset within ``tol_s`` (tie -> earlier), kept only when that abdomen fit is ok.
    Returns ``lag = abd_ref - x_ref`` (NaN where not kept). ``abd_*`` are sorted by ``abd_trial, abd_det``."""
    lag = np.full(len(x_det), np.nan)
    if not len(abd_det):
        return lag
    off_x = x_det + trial_idx * 1e6
    off_a = abd_det + abd_trial * 1e6
    i = np.searchsorted(off_a, off_x)                    # first abdomen onset >= x
    lo = np.clip(i - 1, 0, len(off_a) - 1)
    hi = np.clip(i, 0, len(off_a) - 1)
    d_lo = np.abs(off_x - off_a[lo])
    d_hi = np.abs(off_a[hi] - off_x)
    pick = np.where(d_lo <= d_hi, lo, hi)                # tie -> earlier
    d = np.minimum(d_lo, d_hi)
    keep = (d <= tol_s + 1e-9) & (abd_trial[pick] == trial_idx) & abd_ok[pick]
    lag[keep] = abd_ref[pick][keep] - x_ref[keep]
    return lag


def jitter_null(per: pd.DataFrame, moves: pd.DataFrame, *, n_jitter: int = N_JITTER,
                bin_s: float = JITTER_BIN_S, tol_s: float = PAIR_TOL_S, sync_s: float = SYNC_S, seed: int = 0,
                min_flies: int = MIN_FLIES, min_n: int = MIN_EVENTS) -> dict:
    """Is fine (<= ``sync_s``) synchrony between PER and abdomen onsets above what shared coarse timing
    gives? Observed share vs. a null that jitters each PER onset within its ``bin_s`` bin.

    ``obs_sync`` is a share of every PER event in ``per``, paired or not (denominator ``n_events``): the
    events whose paired abdomen onset lies within ``sync_s``.  ``n_pairs`` / ``n_pair_flies`` count the
    observed pairs, the events behind ``obs_median_ms``.  The floor applies to each statistic's own n: a cell
    with too few PER events makes no draws and returns NaN everywhere (so ``fs.holm`` skips it); a tested
    cell with too few pairs keeps its share test but reports no median and no null range of the median."""
    n_events = int(len(per))
    n_flies = int(per["fly_id"].nunique()) if n_events else 0
    out = dict.fromkeys(JITTER_KEYS, np.nan)
    out.update(n_events=n_events, n_flies=n_flies, n_pairs=0, n_pair_flies=0)

    keys = pd.unique(pd.concat([per["trial_key"], moves["trial_key"]], ignore_index=True))
    code = {k: i for i, k in enumerate(keys)}
    p_trial = per["trial_key"].map(code).to_numpy(float)
    p_det = per["onset_s"].to_numpy(float)
    p_ref = per["onset_ref_s"].to_numpy(float)
    mv = moves.assign(_tr=moves["trial_key"].map(code)).sort_values(["_tr", "onset_s"], kind="stable")
    a_det = mv["onset_s"].to_numpy(float)
    a_ref = mv["onset_ref_s"].to_numpy(float)
    a_ok = mv["fit_ok"].to_numpy(bool)
    a_tr = mv["_tr"].to_numpy(float)
    obs_lag = _paired_lags(p_det, p_ref, p_trial, a_det, a_ref, a_ok, a_tr, tol_s)
    paired = np.isfinite(obs_lag)
    n_pairs = int(paired.sum())
    n_pair_flies = int(pd.unique(per["fly_id"].to_numpy()[paired]).size) if n_pairs else 0
    out.update(n_pairs=n_pairs, n_pair_flies=n_pair_flies)
    if n_flies < min_flies or n_events < min_n:
        out.update(underpowered=True, tested=False)
        return out
    out.update(underpowered=False, tested=True)

    def stats(lag):
        kept = np.isfinite(lag)
        sync = float(np.mean(kept & (np.abs(np.where(kept, lag, 0.0)) <= sync_s + 1e-9)))   # over every PER event
        med = float(np.median(lag[kept]) * 1000.0) if kept.any() else np.nan
        return sync, med

    obs_sync, obs_med = stats(obs_lag)
    rng = np.random.default_rng(seed)
    null_sync = np.empty(n_jitter)
    null_med = np.empty(n_jitter)
    for b in range(n_jitter):
        delta = jitter_onsets(p_det, rng, bin_s=bin_s) - p_det
        null_sync[b], null_med[b] = stats(
            _paired_lags(p_det + delta, p_ref + delta, p_trial, a_det, a_ref, a_ok, a_tr, tol_s))
    # lag = abd_ref - (per_ref + delta): p_ref + delta is passed as x_ref above
    sync_lo, sync_hi = np.percentile(null_sync, [2.5, 97.5])
    if np.isfinite(null_med).any():
        med_lo, med_hi = np.nanpercentile(null_med, [2.5, 97.5])
    else:
        med_lo = med_hi = np.nan
    if n_pairs < min_n or n_pair_flies < min_flies:      # the median's own floor (section 4.1): its n is the pairs
        obs_med = med_lo = med_hi = np.nan
    out.update(obs_sync=obs_sync, null_sync_mean=float(null_sync.mean()), null_sync_lo=float(sync_lo),
               null_sync_hi=float(sync_hi), p_sync=float((1 + np.sum(null_sync >= obs_sync)) / (1 + n_jitter)),
               obs_median_ms=obs_med, null_median_lo_ms=float(med_lo), null_median_hi_ms=float(med_hi))
    return out


# ------------------------------------------------------------------ estimator B
# Per-trial cross-correlation of PER speed and abdomen speed at 40 fps.
# r(k) = corr(PER speed[t], abdomen speed[t + k]); negative k = abdomen first.
XC_MAX_LAG = 40
AR_ORDER = 8
N_NULL = 20
SEGMENTS = {"span": (-10.0, 10.0), "before": (-10.0, 0.0), "odor10": (0.0, 10.0)}
SPEED_MEDIAN_FRAMES = 5          # 0.1 s at 40 fps: the data layer's per_speed filter (spec section 8)


def speed_from_position(x: np.ndarray, fps: float = FPS) -> np.ndarray:
    """``|d/dt|`` of a centred ``SPEED_MEDIAN_FRAMES``-sample rolling median (``min_periods=1``), last axis.

    This is the data layer's ``per_speed`` filter (spec section 8).  Estimator B makes both of
    its inputs with it, PER from ``per_eu`` (= ``per_speed``) and abdomen from ``abd_bend``:
    the methods grounding asks for identical filters on both signals so their group delay
    cancels.  The data layer's ``abd_speed`` (``abdomen_phase.movement_table``) adds a 0.1 s
    rolling mean after ``|d/dt|``; paired with ``per_speed`` it spread the pooled coupling peak
    over five lags and biased it by up to -0.4 frame in the simulation gate (Task 10 ruling).
    """
    x = np.asarray(x, dtype=float)
    flat = x.reshape(-1, x.shape[-1])
    med = pd.DataFrame(flat.T).rolling(SPEED_MEDIAN_FRAMES, center=True, min_periods=1).median()
    m = med.to_numpy().T.reshape(x.shape)
    return np.abs(np.gradient(m, 1.0 / fps, axis=-1))


def batch_lagged_corr(X: np.ndarray, Y: np.ndarray, max_lag: int = XC_MAX_LAG) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise ``ap.lagged_corr``: Pearson r of X[t] and Y[t + k] on pairwise-finite samples.

    Returns ``(lags, R)``, R of shape ``(N, 2 * max_lag + 1)``; a cell is NaN unless it
    has more than 10 pairs and both variances are positive.  Loops over lags only.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays of one shape")
    n = X.shape[1]
    lags = np.arange(-max_lag, max_lag + 1)
    R = np.full((X.shape[0], len(lags)), np.nan)
    for j, k in enumerate(lags):
        if abs(k) >= n:
            continue
        x, y = (X[:, : n - k], Y[:, k:]) if k >= 0 else (X[:, -k:], Y[:, : n + k])
        ok = np.isfinite(x) & np.isfinite(y)
        cnt = ok.sum(1)
        xm = np.where(ok, x, 0.0)
        ym = np.where(ok, y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx = xm.sum(1) / cnt
            my = ym.sum(1) / cnt
            dx = np.where(ok, x - mx[:, None], 0.0)
            dy = np.where(ok, y - my[:, None], 0.0)
            sxx = (dx * dx).sum(1)
            syy = (dy * dy).sum(1)
            sxy = (dx * dy).sum(1)
            r = sxy / np.sqrt(sxx * syy)
        good = (cnt > 10) & (sxx > 0) & (syy > 0)
        R[good, j] = np.clip(r[good], -1.0, 1.0)
    return lags, R


def _zscore_rows(A: np.ndarray) -> np.ndarray:
    fin = np.isfinite(A)
    cnt = fin.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(fin, A, 0.0).sum(1) / cnt
        d = np.where(fin, A - m[:, None], 0.0)
        sd = np.sqrt((d * d).sum(1) / cnt)
        z = (A - m[:, None]) / sd[:, None]
    z[~fin] = np.nan
    z[sd == 0] = np.nan
    return z


def _acf(z: np.ndarray, order: int) -> np.ndarray:
    """Autocorrelation at lags 0..order of one z-scored row, pairwise-finite."""
    out = np.full(order + 1, np.nan)
    n = len(z)
    for k in range(order + 1):
        a, b = z[: n - k], z[k:]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any():
            out[k] = float(np.mean(a[ok] * b[ok]))
    return out


def prewhiten_pair(X: np.ndarray, Y: np.ndarray, *, order: int = AR_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """Whiten each (X[i], Y[i]) pair with one shared AR(order) filter.

    Per row both signals are z-scored over their finite samples, the two
    autocorrelation sequences are averaged, Yule-Walker gives phi, and
    ``e[t] = z[t] - sum_k phi_k z[t - k]`` is applied to both.  The first ``order``
    samples are NaN and NaN propagates.  A row with fewer than ``4 * order`` finite
    samples in either signal, or a singular system, is all NaN.  The same filter on
    both signals preserves a shift between them.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays of one shape")
    zx, zy = _zscore_rows(X), _zscore_rows(Y)
    ex = np.full_like(zx, np.nan)
    ey = np.full_like(zy, np.nan)
    n = X.shape[1]
    for i in range(X.shape[0]):
        if np.isfinite(zx[i]).sum() < 4 * order or np.isfinite(zy[i]).sum() < 4 * order:
            continue
        r = 0.5 * (_acf(zx[i], order) + _acf(zy[i], order))
        if not np.isfinite(r).all() or r[0] <= 0:
            continue
        r = r / r[0]
        try:
            phi = solve_toeplitz(r[:order], r[1:order + 1])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(phi).all():
            continue
        for z, e in ((zx[i], ex[i]), (zy[i], ey[i])):
            acc = z[order:].copy()
            for k in range(1, order + 1):
                acc = acc - phi[k - 1] * z[order - k: n - k]
            e[order:] = acc
    return ex, ey


def parabolic_peak(R: np.ndarray, lags: np.ndarray) -> pd.DataFrame:
    """Sub-frame peak of each row of ``R``: columns ``peak_lag, peak_r, edge``.

    The integer peak is the row's ``nanargmax``; an interior peak with finite
    neighbours is refined by a parabola.  A peak at either end of the lag range has
    ``edge=True`` and no interpolation.  An all-NaN row gives NaN, NaN, False.
    """
    R = np.atleast_2d(np.asarray(R, dtype=float))
    lags = np.asarray(lags, dtype=float)
    out = np.full((R.shape[0], 2), np.nan)
    edge = np.zeros(R.shape[0], dtype=bool)
    for i, row in enumerate(R):
        if not np.isfinite(row).any():
            continue
        k = int(np.nanargmax(row))
        out[i] = (lags[k], row[k])
        if k == 0 or k == len(row) - 1:
            edge[i] = True
            continue
        rm, r0, rp = row[k - 1], row[k], row[k + 1]
        if np.isfinite(rm) and np.isfinite(rp):
            den = rm - 2 * r0 + rp
            if den < 0:
                out[i, 0] = lags[k] + 0.5 * (rm - rp) / den
    return pd.DataFrame({"peak_lag": out[:, 0], "peak_r": out[:, 1], "edge": edge})


def segment(A: np.ndarray, seg: tuple[float, float], *, t: np.ndarray = cd.T) -> np.ndarray:
    """The columns of ``A`` with ``seg[0] <= t < seg[1]``."""
    t = np.asarray(t)
    return np.asarray(A)[:, (t >= seg[0]) & (t < seg[1])]


def correlograms(per_speed, abd_speed, *, seg, partner=None, prewhiten: bool = True,
                 max_lag: int = XC_MAX_LAG, order: int = AR_ORDER, t: np.ndarray = cd.T) -> np.ndarray:
    """Per-trial correlograms of PER speed (row i) with abdomen speed of trial ``partner[i]``.

    ``partner=None`` pairs each trial with itself; ``partner[i] < 0`` gives a NaN row.
    ``seg=None`` uses the whole trace.  The segment is cut first, then prewhitened.
    """
    P = np.asarray(per_speed, dtype=float)
    A = np.asarray(abd_speed, dtype=float)
    n = P.shape[0]
    if partner is None:
        idx = np.arange(n)
    else:
        idx = np.asarray(partner, dtype=int)
        if idx.shape != (n,):
            raise ValueError("partner must hold one index per trial")
    valid = (idx >= 0) & (idx < A.shape[0])
    B = np.full((n, A.shape[1]), np.nan)
    B[valid] = A[idx[valid]]
    if seg is not None:
        P, B = segment(P, seg, t=t), segment(B, seg, t=t)
    if prewhiten:
        P, B = prewhiten_pair(P, B, order=order)
    return batch_lagged_corr(P, B, max_lag)[1]


def null_partners(trials: pd.DataFrame, *, n_null: int = N_NULL, by=("cohort", "phase", "odor"),
                  seed: int = 0) -> np.ndarray:
    """``(n_null, N)`` matched-shuffle partners: another fly, same stratum, or -1.

    A stratum holding one fly gets -1; so does any partner that is out of range or
    from the trial's own fly.
    """
    n = len(trials)
    fly = trials["fly_id"].astype(str).to_numpy()
    out = np.full((n_null, n), -1, dtype=np.int64)
    for d in range(n_null):
        p = np.asarray(fs.matched_shuffle_partner(trials, by=by, seed=seed + d), dtype=np.int64)
        bad = (p < 0) | (p >= n)
        p[bad] = -1
        ok = p >= 0
        same = np.zeros(n, dtype=bool)
        same[ok] = fly[p[ok]] == fly[ok]
        p[same] = -1
        out[d] = p
    return out


def pooled_curve(R: np.ndarray, flies: np.ndarray, *, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Trial-pooled mean curve with a hierarchical (fly, then trial) bootstrap band."""
    R = np.asarray(R, dtype=float)
    flies = np.asarray(flies)
    keep = np.isfinite(R).any(axis=1)
    R, flies = R[keep], flies[keep]
    if len(R) == 0:
        nan = np.full(R.shape[1], np.nan)
        return dict(mean=nan, boot=np.full((0, R.shape[1]), np.nan), lo=nan, hi=nan, n_trials=0, n_flies=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(R, axis=0)
        boot = fs.hier_bootstrap(R, flies, stat=np.nanmean, n_boot=n_boot, seed=seed)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return dict(mean=mean, boot=boot, lo=lo, hi=hi, n_trials=int(len(R)), n_flies=int(len(np.unique(flies))))


def curve_peak(mean: np.ndarray, boot: np.ndarray, lags: np.ndarray) -> dict:
    """Parabolic peak of the pooled curve (frames) with a CI from the bootstrap rows' peaks."""
    p = parabolic_peak(np.asarray(mean, dtype=float)[None], lags).iloc[0]
    bp = parabolic_peak(boot, lags)["peak_lag"].to_numpy() if len(boot) else np.array([np.nan])
    bp = bp[np.isfinite(bp)]
    lo, hi = (np.percentile(bp, [2.5, 97.5]) if len(bp) else (np.nan, np.nan))
    return dict(lag=float(p["peak_lag"]), lo=float(lo), hi=float(hi), peak_r=float(p["peak_r"]))
