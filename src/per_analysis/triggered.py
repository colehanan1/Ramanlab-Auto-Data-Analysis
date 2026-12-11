"""Branch L: event-triggered averages at 40 fps (spec §9, "idea 1").

What the abdomen does around proboscis extension / tuck onsets, and what the proboscis does around
abdomen-movement onsets. This module is pure computation (no file I/O): trial and event selection,
the light filter, 40 fps windows, re-baselining and gap filling. Nulls, bands and tests are added by
later tasks.

Rules implemented here
----------------------
* Trial set (§4.1, §3): the data layer already drops flagged flies, light trials and non-production PER.
  L keeps in-window rows of ``cd.contrast_set_mask(trials, "pooled")`` (starved testing rows plus every
  Sensitivity row) that have an abdomen, restricted to the odors that Odor10sP testing, the Sensitivity
  pre-test and the Sensitivity post-test all hold, so the three Sensitivity sets keep one odor set.
* The three Sensitivity sets (decision D1) come from branch 0's one shared selector,
  ``cd.sensitivity_set_mask``; L never re-derives them. They share flies and are never tested against
  each other. 3Oct July is its own group, never pooled with Odor10sP.
* Windows (§9): -2 s .. +3 s around each event at 40 fps (201 samples). An event at ``onset_s`` maps to
  trace index ``ONSET_FRAME + rint(onset_s * FPS)``; one frame of slip is 25 ms.
* Eligibility: onset inside ``EDGE_S`` (the traces span -10..+35 s) and outside the 10th..30th s of a
  30 s odor (first-10-s cross-cohort rule, §3). The rule reads the cohort's *nominal* ``odor_s``, never
  the measured ``odor_dur_s``.
* ``abd_bend_rel`` is re-baselined per event to the mean over -1.0 <= tau < -0.2 s. Every signal gets the
  same light filter: centred 3-frame (75 ms) running median, zero phase shift, NaN pattern unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs

FPS = cd.FPS
ONSET_FRAME = cd.ONSET_FRAME
N_FRAMES = cd.N_FRAMES

WIN_FRAMES = np.arange(-80, 121)
TAU = WIN_FRAMES / FPS
EDGE_S = (-8.0, 32.0)
FIRST_ODOR_S = 10.0
REBASE = {"abd_bend_rel": (-1.0, -0.2)}
MIN_BASE_FRAC = 0.5
LIGHT_FILTER_FRAMES = 3
MIN_FINITE_FRAC = 0.8

JITTER_HALF_S = 0.5
PARTNER_BY = ("cohort", "group", "phase", "odor")
MIN_EVENTS, MIN_FLIES = 20, 8
BOOT_CHUNK = 100
EFFECT_S = (0.0, 3.0)

SHARED_COHORTS = ("odor10sp", "sensitivity")
SENS_GROUPS = {f"sensitivity_{w}": w for w in cd.SENSITIVITY_SETS}
GROUP_ORDER = ("odor10sp", "3oct_july", *SENS_GROUPS)
WINDOWS = ("before", "onset_0_3", "during", "after")

TRIGGERS = {"extension": ("extension", None), "tuck": ("tuck", None),
            "abd_up": ("abd_move", "up"), "abd_down": ("abd_move", "down")}
_ABD_RESP = ("abd_bend_rel", "abd_dist", "abd_speed")
ABD_SIGNALS = _ABD_RESP
_PER_RESP = ("per_eu", "per_speed")
RESPONSES = {"extension": _ABD_RESP, "tuck": _ABD_RESP, "abd_up": _PER_RESP, "abd_down": _PER_RESP}
CONTEXT = {"extension": "per_eu", "tuck": "per_eu", "abd_up": "abd_bend_rel", "abd_down": "abd_bend_rel"}
MAIN = {"extension": "abd_bend_rel", "tuck": "abd_bend_rel", "abd_up": "per_eu", "abd_down": "per_eu"}


def shared_odors(trials: pd.DataFrame, cohorts: tuple[str, ...] = SHARED_COHORTS) -> list[str]:
    """Sorted odors present in every (cohort, phase) unit of ``cohorts`` that occurs in ``trials``.

    Odor10sP testing, Sensitivity pre-test and Sensitivity post-test must all hold an odor. One unit
    present gives its own odors; none gives every odor in ``trials``.
    """
    sub = trials[trials["cohort"].isin(cohorts)]
    units = [set(g["odor"]) for _, g in sub.groupby(["cohort", "phase"])]
    if not units:
        return sorted(set(trials["odor"]))
    return sorted(set.intersection(*units))


def analysis_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Rows of the pooled contrast set with an abdomen, on the shared odors; index reset.

    Row position in the result is the ``trial_row`` used everywhere below.
    """
    keep = cd.contrast_set_mask(trials, "pooled").to_numpy() & trials["has_abdomen"].fillna(False).to_numpy(bool)
    sub = trials[keep]
    return sub[sub["odor"].isin(shared_odors(sub))].reset_index(drop=True)


def split_groups(atr: pd.DataFrame, split: str) -> list[str]:
    """Groups of a split: ``groups`` (GROUP_ORDER members with rows) or ``trained_vs_control`` (Odor10sP)."""
    if split == "groups":
        return [g for g in GROUP_ORDER if group_mask(atr, "groups", g).any()]
    if split == "trained_vs_control":
        return ["trained", "control"]
    raise ValueError(f"unknown split {split!r}")


def group_mask(df: pd.DataFrame, split: str, group: str) -> np.ndarray:
    """Boolean mask of ``df`` rows (trials or selected events) in ``group`` of ``split``."""
    if split == "groups":
        if group in SENS_GROUPS:
            return cd.sensitivity_set_mask(df, SENS_GROUPS[group]).to_numpy(bool)
        if group in ("odor10sp", "3oct_july"):
            return (df["cohort"] == group).to_numpy(bool)
        raise ValueError(f"unknown group {group!r}")
    if split == "trained_vs_control":
        return ((df["cohort"] == "odor10sp") & (df["group"] == group)).to_numpy(bool)
    raise ValueError(f"unknown split {split!r}")


def select_events(events: pd.DataFrame, atr: pd.DataFrame, trigger: str) -> pd.DataFrame:
    """The trigger's events, one row each, with eligibility and the reason for any exclusion.

    Trial metadata comes from ``atr`` (never from the event table). ``reason``, first match wins:
    ``not_in_set``, ``outside_trace`` (onset outside ``EDGE_S``, half-open), ``odor_past_10s``
    (``FIRST_ODOR_S <= onset_s < nominal odor_s`` where that is above ``FIRST_ODOR_S``), else ``""``.
    """
    kind, direction = TRIGGERS[trigger]
    ev = events.copy()
    ev["event_id"] = np.arange(len(ev))
    ev = ev[ev["kind"] == kind]
    if direction is not None:
        ev = ev[ev["direction"] == direction]
    pos = pd.Series(np.arange(len(atr)), index=atr["trial_key"].to_numpy())
    pos = pos[~pos.index.duplicated()]
    out = pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "trial_key": ev["trial_key"].to_numpy()})
    out["trial_row"] = out["trial_key"].map(pos).fillna(-1).astype(int)
    out["onset_s"] = ev["onset_s"].to_numpy(float)
    out["window"] = ev["window"].to_numpy()
    row = out["trial_row"].to_numpy()
    for c in ("cohort", "group", "phase", "odor", "fly_id"):
        vals = atr[c].to_numpy(object)
        out[c] = np.where(row >= 0, vals[np.clip(row, 0, None)] if len(vals) else None, None)
    odor_s = out["cohort"].map(lambda c: cd.COHORTS[c].odor_s if c in cd.COHORTS else np.nan).to_numpy(float)
    on = out["onset_s"].to_numpy()
    outside = ~((on >= EDGE_S[0]) & (on < EDGE_S[1]))
    past = (on >= FIRST_ODOR_S) & (on < odor_s) & (odor_s > FIRST_ODOR_S)
    reason = np.where(row < 0, "not_in_set", np.where(outside, "outside_trace", np.where(past, "odor_past_10s", "")))
    out["reason"] = reason
    out["eligible"] = out["reason"] == ""
    return out.reset_index(drop=True)


def light_filter(x: np.ndarray, k: int = LIGHT_FILTER_FRAMES) -> np.ndarray:
    """Row-wise centred running median over finite samples; NaN restored where the input was NaN."""
    x = np.asarray(x, float)
    y = pd.DataFrame(x.T).rolling(k, center=True, min_periods=1).median().to_numpy().T
    return np.where(np.isnan(x), np.nan, y)


def event_windows(trace: np.ndarray, rows: np.ndarray, onsets_s: np.ndarray) -> np.ndarray:
    """(n, 201) windows: sample j of event i = trace[rows[i], ONSET_FRAME + rint(onset*FPS) + WIN_FRAMES[j]].

    NaN off the trace or where ``rows[i] < 0``.
    """
    rows = np.asarray(rows, int)
    centre = ONSET_FRAME + np.rint(np.asarray(onsets_s, float) * FPS).astype(int)
    idx = centre[:, None] + WIN_FRAMES[None, :]
    ok = (idx >= 0) & (idx < trace.shape[1]) & (rows[:, None] >= 0)
    out = np.full(idx.shape, np.nan)
    r = np.broadcast_to(np.clip(rows, 0, None)[:, None], idx.shape)
    out[ok] = trace[r[ok], idx[ok]]
    return out


def rebase(win: np.ndarray, signal: str) -> np.ndarray:
    """Subtract each row's nanmean over lo <= tau < hi for signals in ``REBASE``; others unchanged.

    A row with fewer than ``MIN_BASE_FRAC`` finite samples in the baseline becomes all-NaN.
    """
    if signal not in REBASE:
        return win
    lo, hi = REBASE[signal]
    m = (TAU >= lo) & (TAU < hi)
    base = win[:, m]
    n_ok = np.isfinite(base).sum(1)
    with np.errstate(all="ignore"):
        mu = np.where(n_ok > 0, np.nansum(base, 1) / np.maximum(n_ok, 1), np.nan)
    out = win - mu[:, None]
    out[n_ok < MIN_BASE_FRAC * m.sum()] = np.nan
    return out


def fill_gaps(win: np.ndarray, min_frac: float = MIN_FINITE_FRAC) -> tuple[np.ndarray, np.ndarray]:
    """``keep`` = rows with >= ``min_frac`` finite samples; kept rows get interior NaN interpolated and
    edge NaN set to the nearest finite value. Dropped rows are returned untouched."""
    win = np.asarray(win, float)
    fin = np.isfinite(win)
    keep = fin.mean(1) >= min_frac
    out = win.copy()
    x = np.arange(win.shape[1])
    for i in np.flatnonzero(keep & ~fin.all(1)):
        out[i] = np.interp(x, x[fin[i]], win[i, fin[i]])
    return out, keep


# ---------------------------------------------------------------- nulls, bands, tests (spec §9, §4.1)
def powered(n_events: int, n_flies: int) -> bool:
    """Sample-size floor: a cell is estimated and tested only with >= 20 events and >= 8 flies."""
    return n_events >= MIN_EVENTS and n_flies >= MIN_FLIES


def interval_jitter(onsets_s: np.ndarray, rng: np.random.Generator, half_s: float = JITTER_HALF_S) -> np.ndarray:
    """Interval jitter [R]: fixed intervals of width ``2 * half_s`` aligned to odor onset; each onset is
    redrawn uniformly inside its own interval, so every interval keeps its event count."""
    w = 2.0 * half_s
    on = np.asarray(onsets_s, float)
    return np.floor(on / w) * w + rng.random(on.shape) * w


def partner_matrix(atr: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """``(n, len(atr))`` partner rows from ``fs.matched_shuffle_partner``; draw s uses ``seed + s``.
    -1 = no partner (the stratum holds no other fly): never index a trace with it."""
    return np.stack([fs.matched_shuffle_partner(atr, by=PARTNER_BY, seed=seed + s) for s in range(n)]) \
        if n else np.empty((0, len(atr)), np.int64)


def _accumulate(win: np.ndarray, ssum: np.ndarray, scnt: np.ndarray) -> np.ndarray:
    """Add ``win`` into the per-event running sum / count; return this draw's pooled (nanmean over events)."""
    fin = np.isfinite(win)
    w0 = np.where(fin, win, 0.0)
    ssum += w0
    scnt += fin
    n = fin.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, w0.sum(0) / np.maximum(n, 1), np.nan)


def null_windows(trace: np.ndarray, rows: np.ndarray, onsets_s: np.ndarray, signal: str, *,
                 partners: np.ndarray, n_jitter: int, seed: int) -> dict:
    """Shuffle and interval-jitter nulls for a set of events (running sums: never draws x events x time).

    Shuffle: the same onset cut from partner trial ``partners[s, rows]`` (NaN where that is -1).
    Jitter: onsets redrawn by ``interval_jitter`` (``default_rng(seed + s)``), cut from the event's own trial.
    Every window is re-baselined like the observed ones.
    """
    rows = np.asarray(rows, int)
    onsets_s = np.asarray(onsets_s, float)
    n = len(rows)
    out = {}
    for name, n_draw in (("shuffle", len(partners)), ("jitter", n_jitter)):
        ssum = np.zeros((n, len(TAU)))
        scnt = np.zeros((n, len(TAU)))
        pooled = np.full((n_draw, len(TAU)), np.nan)
        for s in range(n_draw):
            if name == "shuffle":
                win = event_windows(trace, np.asarray(partners[s])[rows], onsets_s)
            else:
                win = event_windows(trace, rows, interval_jitter(onsets_s, np.random.default_rng(seed + s)))
            pooled[s] = _accumulate(rebase(win, signal), ssum, scnt)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{name}_event"] = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
        out[f"{name}_pooled"] = pooled
    return out


def band(values: np.ndarray, flies: np.ndarray, *, n_boot: int, seed: int):
    """Pooled mean over events (sum / N) and the 95 % hierarchical-bootstrap band (flies, then events),
    drawn in chunks of ``BOOT_CHUNK`` to bound memory."""
    import warnings
    values = np.asarray(values, float)
    mean = np.nanmean(values, 0)
    boots = [fs.hier_bootstrap(values, flies, n_boot=BOOT_CHUNK, seed=seed + i)
             for i in range(int(np.ceil(n_boot / BOOT_CHUNK)))]
    boot = np.concatenate(boots, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return mean, lo, hi


def _clusters(res: list) -> list:
    return [dict(start_s=float(TAU[c["start"]]), stop_s=float(TAU[c["stop"] - 1]), mass=c["mass"], p=c["p"])
            for c in res]


def _effect_per_event(d: np.ndarray) -> np.ndarray:
    m = (TAU >= EFFECT_S[0]) & (TAU < EFFECT_S[1])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(d[:, m], 1)


def vs_null(obs: np.ndarray, null_event: np.ndarray, flies: np.ndarray, trials: np.ndarray, *,
            n_perm: int, seed: int) -> dict:
    """Fly-level cluster-mass test of observed minus per-event null (one-sample = fly sign flip).

    ``p`` is the smallest cluster p (1.0 when no cluster forms). ``effect`` is the pooled mean of each
    event's mean difference over ``EFFECT_S`` with a hierarchical-bootstrap CI.
    """
    d, keep = fill_gaps(np.asarray(obs, float) - np.asarray(null_event, float))
    flies, trials = np.asarray(flies), np.asarray(trials)
    d, fk, tk = d[keep], flies[keep], trials[keep]
    res = fs.cluster_perm_test(d, fk, n_perm=n_perm, seed=seed) if len(d) else []
    eff = _effect_per_event(d) if len(d) else np.array([])
    if len(eff):
        lo, hi = fs.hier_ci(eff, fk, seed=seed)
        effect = float(np.nanmean(eff))
    else:
        lo = hi = effect = float("nan")
    return dict(p=float(min((c["p"] for c in res), default=1.0)), clusters=_clusters(res), effect=effect,
                effect_lo=lo, effect_hi=hi, n_events=int(len(d)), n_trials=int(len(np.unique(tk))),
                n_flies=int(len(np.unique(fk))))


def compare_groups(d_a, flies_a, trials_a, d_b, flies_b, trials_b, *, n_perm: int, seed: int) -> dict:
    """Two-sample fly-label permutation cluster test on null-corrected curves (raises on a shared fly).
    ``effect = effect_a - effect_b`` with a CI from the difference of independent bootstrap draws."""
    d_a, d_b = np.asarray(d_a, float), np.asarray(d_b, float)
    res = fs.cluster_perm_test(d_a, flies_a, d_b, flies_b, n_perm=n_perm, seed=seed)
    ea, eb = _effect_per_event(d_a), _effect_per_event(d_b)
    ba = fs.hier_bootstrap(ea, flies_a, n_boot=2000, seed=seed)
    bb = fs.hier_bootstrap(eb, flies_b, n_boot=2000, seed=seed + 1)
    lo, hi = np.nanpercentile(ba - bb, [2.5, 97.5])
    return dict(p=float(min((c["p"] for c in res), default=1.0)), clusters=_clusters(res),
                effect=float(np.nanmean(ea) - np.nanmean(eb)), effect_lo=float(lo), effect_hi=float(hi),
                n_events_a=int(len(d_a)), n_trials_a=int(len(np.unique(trials_a))),
                n_flies_a=int(len(np.unique(np.asarray(flies_a).astype(str)))),
                n_events_b=int(len(d_b)), n_trials_b=int(len(np.unique(trials_b))),
                n_flies_b=int(len(np.unique(np.asarray(flies_b).astype(str)))))


def _curve_ci(pooled: np.ndarray):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(pooled, [2.5, 97.5], axis=0)
        return np.nanmean(pooled, 0), lo, hi


def analyze_cell(trace: np.ndarray, atr: pd.DataFrame, ev: pd.DataFrame, signal: str, *,
                 partners, n_jitter: int, n_boot: int, n_perm: int, seed: int) -> dict:
    """Observed curve, nulls and tests for one analysis cell.

    ``trace`` is the light-filtered ``(len(atr), N_FRAMES)`` array of ``signal``; ``ev`` holds the cell's
    eligible events (``trial_row, onset_s, fly_id``). ``partners=None`` (context rows): no nulls, no tests.
    """
    rows = ev["trial_row"].to_numpy(int)
    onsets = ev["onset_s"].to_numpy(float)
    flies = ev["fly_id"].to_numpy(object)
    obs = rebase(event_windows(trace, rows, onsets), signal)
    keep = fill_gaps(obs)[1]
    null = None
    if partners is not None:
        null = null_windows(trace, rows, onsets, signal, partners=partners, n_jitter=n_jitter, seed=seed)
        keep &= fill_gaps(null["shuffle_event"])[1]
        d_all, k_d = fill_gaps(obs - null["shuffle_event"])
        keep &= k_d
    if null is not None and not keep.all():
        null = null_windows(trace, rows[keep], onsets[keep], signal, partners=partners, n_jitter=n_jitter,
                            seed=seed)
    obs, rows, flies = obs[keep], rows[keep], flies[keep]
    n_ev, n_fl = int(len(obs)), int(len(np.unique(flies.astype(str))))
    ok = powered(n_ev, n_fl)
    nan = np.full(len(TAU), np.nan)
    out = dict(n_events=n_ev, n_trials=int(len(np.unique(rows))), n_flies=n_fl, powered=ok,
               mean=np.nanmean(obs, 0) if n_ev else nan.copy(), lo=nan.copy(), hi=nan.copy())
    if ok:
        out["mean"], out["lo"], out["hi"] = band(obs, flies, n_boot=n_boot, seed=seed)
    if signal in ABD_SIGNALS:           # ruling R3: pooled median over events, display only (tests use the mean)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["median"] = np.nanmedian(obs, 0) if n_ev else nan.copy()
    if partners is None:
        return out
    for name in ("shuffle", "jitter"):
        pooled = null[f"{name}_pooled"]
        if len(pooled) and n_ev:
            m, lo, hi = _curve_ci(pooled)
        else:
            m = lo = hi = nan.copy()
        out[f"{name}_mean"], out[f"{name}_lo"], out[f"{name}_hi"] = m, lo, hi
    d = fill_gaps(obs - null["shuffle_event"])[0] if n_ev else np.empty((0, len(TAU)))
    out["d_shuffle"] = d.astype(np.float32)
    out["flies"] = flies
    out["trial_rows"] = rows
    out["vs_shuffle"] = out["vs_jitter"] = None
    if ok:
        out["vs_shuffle"] = vs_null(obs, null["shuffle_event"], flies, rows, n_perm=n_perm, seed=seed)
        out["vs_jitter"] = vs_null(obs, null["jitter_event"], flies, rows, n_perm=n_perm, seed=seed)
    return out


def peak(curve: np.ndarray, lo: float = 0.0, hi: float = 3.0) -> tuple[float, float]:
    """Time and signed value of the largest |curve| in ``lo <= TAU < hi``."""
    m = (TAU >= lo) & (TAU < hi)
    c = np.where(m, np.asarray(curve, float), np.nan)
    i = int(np.nanargmax(np.abs(c)))
    return float(TAU[i]), float(c[i])


def c1_style(win: np.ndarray, baseline: tuple[float, float] = (-2.0, -0.5)):
    """Part C1's method: each row minus its nanmean over the baseline, then event nanmean and event SEM."""
    import warnings
    win = np.asarray(win, float)
    m = (TAU >= baseline[0]) & (TAU < baseline[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x = win - np.nanmean(win[:, m], 1)[:, None]
        n = np.isfinite(x).sum(0)
        mean = np.nanmean(x, 0)
        sem = np.nanstd(x, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return mean, np.where(n > 1, sem, np.nan)
