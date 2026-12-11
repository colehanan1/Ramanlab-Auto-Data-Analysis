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

SHARED_COHORTS = ("odor10sp", "sensitivity")
SENS_GROUPS = {f"sensitivity_{w}": w for w in cd.SENSITIVITY_SETS}
GROUP_ORDER = ("odor10sp", "3oct_july", *SENS_GROUPS)
WINDOWS = ("before", "onset_0_3", "during", "after")

TRIGGERS = {"extension": ("extension", None), "tuck": ("tuck", None),
            "abd_up": ("abd_move", "up"), "abd_down": ("abd_move", "down")}
_ABD_RESP = ("abd_bend_rel", "abd_dist", "abd_speed")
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
