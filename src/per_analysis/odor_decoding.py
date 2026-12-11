"""Q: can the odor be told from the PER + abdomen traces, and does the abdomen add beyond the PER? (spec §14)

Decodes the 8 panel odors of the Odor10sP testing trials plus one Sensitivity set (D1: ``pre`` naive
pre-test, ``post`` post-exposure test, or ``pooled``) from the evoked window -2..+10 s around odor onset.
Fly is the unit: folds are grouped by fly, nulls permute within fly or among batches, intervals are fly
bootstraps. Leakage controls (trial position, batch, batch x trial, pre-odor state, whole-batch folds) are
reported beside every decoder, because the odor order is fixed and batch-mates share it.

This module holds pure functions; the hand-run CLI is ``scripts/analysis/per_odor_decoding.py``.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd

FPS = cd.FPS
ONSET = cd.ONSET_FRAME
BIN_S = 0.5
EVOKED_WIN = (-2.0, 10.0)
BASELINE_WIN = (-2.0, 0.0)
PRE_WIN = (-10.0, 0.0)
SUMMARY_WINS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
SUMMARY_BIN_S = 0.1
TR_RANGE = (-5.0, 10.0)
TR_WIN_S = 1.0
TR_STEP_S = 0.5
PER_SIGNALS = ("per_eu", "per_speed")
ABD_SIGNALS = ("abd_bend_rel", "abd_dist", "tip_ap", "tip_dv", "abd_speed")
FAMILIES = {"per": PER_SIGNALS, "abdomen": ABD_SIGNALS, "both": PER_SIGNALS + ABD_SIGNALS}
LOAD_SIGNALS = FAMILIES["both"] + ("abd_bend",)
TRAIN_COHORTS = ("odor10sp", "sensitivity")
HELDOUT_COHORT = "3oct_july"
MIN_FINITE = 0.5
MIN_FLIES = 8
MIN_TRIALS = 20
C_PRIMARY = 1.0
C_GRID = (0.01, 0.1, 1.0)
N_SPLITS = 5
N_REPEATS = 10


def frames(win: tuple[float, float]) -> slice:
    """Frame slice of a (start_s, end_s) window relative to odor onset."""
    return slice(ONSET + int(round(win[0] * FPS)), ONSET + int(round(win[1] * FPS)))


def class_order(odors: Iterable[str], panel: Sequence[str]) -> list[str]:
    """Distinct odors: panel order first, any others alphabetical."""
    present = set(odors)
    return [o for o in panel if o in present] + sorted(present - set(panel))


def shared_classes(train_odors: Iterable[str], heldout_odors: Iterable[str], panel: Sequence[str]) -> list[str]:
    return class_order(set(train_odors) & set(heldout_odors), panel)


def decodable_mask(traces: Mapping[str, np.ndarray], *, signals: Sequence[str] = FAMILIES["both"],
                   min_finite: float = MIN_FINITE) -> np.ndarray:
    """True where every signal has >= min_finite finite frames in both the pre and the evoked window."""
    ok = None
    for s in signals:
        a = np.asarray(traces[s])
        for win in (PRE_WIN, EVOKED_WIN):
            f = np.isfinite(a[:, frames(win)]).mean(axis=1) >= min_finite
            ok = f if ok is None else ok & f
    return ok


def decoding_set_mask(trials: pd.DataFrame, which: str) -> np.ndarray:
    """The shared D1 selector, restricted to the decoded cohorts (3Oct July is never trained on)."""
    return (cd.contrast_set_mask(trials, which) & trials["cohort"].isin(TRAIN_COHORTS)).to_numpy()


def select_decoding_trials(trials: pd.DataFrame, ok: np.ndarray, classes: Sequence[str], *,
                           cohorts: Sequence[str] = TRAIN_COHORTS,
                           in_set: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kept rows (+ ``row`` position in ``trials``, ``y`` class index) and a table of drops with reasons."""
    n = len(trials)
    ok = np.asarray(ok, bool)
    in_set = np.ones(n, bool) if in_set is None else np.asarray(in_set, bool)
    is_cohort = trials["cohort"].isin(cohorts).to_numpy()
    in_class = trials["odor"].isin(classes).to_numpy()
    unusable = (trials["abdomen_unusable"].notna().to_numpy() if "abdomen_unusable" in trials.columns
                else np.zeros(n, bool))
    reason = np.full(n, "", dtype=object)
    alive = np.ones(n, bool)
    for name, bad in (("cohort not decoded", ~is_cohort), ("phase not in set", ~in_set),
                      ("odor not in classes", ~in_class), ("abdomen unusable", unusable),
                      ("tracking < 50 % finite", ~ok)):
        hit = alive & bad
        reason[hit] = name
        alive &= ~hit
    cols = ["cohort", "reason", "n_trials", "n_flies"]
    dropped = trials.loc[~alive, ["cohort", "fly_id"]].assign(reason=reason[~alive])
    if len(dropped):
        drops = (dropped.groupby(["cohort", "reason"]).agg(n_trials=("fly_id", "size"), n_flies=("fly_id", "nunique"))
                 .reset_index()[cols])
    else:
        drops = pd.DataFrame(columns=cols)
    pos = np.flatnonzero(alive)
    sel = trials.iloc[pos].copy()
    sel["row"] = pos
    sel["y"] = [list(classes).index(o) for o in sel["odor"]]
    return sel, drops


def odor_order_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Which odor sat at each trial number of each dataset x phase, with trial and fly counts."""
    return (trials.groupby(["cohort", "dataset", "phase", "trial_num", "odor"])
            .agg(n_trials=("fly_id", "size"), n_flies=("fly_id", "nunique")).reset_index())


def fixed_positions(trials: pd.DataFrame, *, max_positions: int = 2, min_share: float = 0.95,
                    min_flies: int = MIN_FLIES) -> pd.DataFrame:
    """Odors that sit at <= max_positions trial numbers in >= min_share of their trials (a fixed protocol slot)."""
    cols = ["cohort", "dataset", "phase", "odor", "positions", "share", "n_trials", "n_flies"]
    rows = []
    for (cohort, dataset, phase), g in trials.groupby(["cohort", "dataset", "phase"]):
        if g["fly_id"].nunique() < min_flies:
            continue
        for odor, go in g.groupby("odor"):
            counts = go["trial_num"].value_counts()
            for k in range(1, max_positions + 1):
                top = counts.iloc[:k]
                share = top.sum() / len(go)
                if share >= min_share:
                    rows.append(dict(cohort=cohort, dataset=dataset, phase=phase, odor=odor,
                                     positions=",".join(str(int(p)) for p in sorted(top.index)), share=float(share),
                                     n_trials=len(go), n_flies=go["fly_id"].nunique()))
                    break
    return pd.DataFrame(rows, columns=cols)


def meets_floor(n_trials: int, n_flies: int) -> bool:
    """Sample-size floor: estimate and test a cell only with >= 8 flies and >= 20 trials."""
    return n_flies >= MIN_FLIES and n_trials >= MIN_TRIALS


# ---- feature matrices ---------------------------------------------------------------------------------

def _nanmedian_rows(A: np.ndarray) -> np.ndarray:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(A, axis=1)


def binned(A: np.ndarray, win: tuple[float, float], *, bin_s: float = BIN_S,
           baseline: tuple[float, float] | None = BASELINE_WIN) -> np.ndarray:
    """(n, n_bins) NaN-means of ``bin_s`` bins over ``win``; each row first has its own NaN-median over
    ``baseline`` subtracted (none when ``baseline`` is None)."""
    from per_analysis import abdomen_odor
    A = np.asarray(A, float)
    if baseline is not None:
        A = A - _nanmedian_rows(A[:, frames(baseline)])[:, None]
    return abdomen_odor.bin_rows(A[:, frames(win)], int(round(bin_s * FPS)), "mean")


def _bin_names(sig: str, win: tuple[float, float], bin_s: float, n: int) -> list[str]:
    return [f"{sig}@{win[0] + i * bin_s:+.1f}s" for i in range(n)]


def feature_matrix(traces: Mapping[str, np.ndarray], signals: Sequence[str],
                   win: tuple[float, float] = EVOKED_WIN, *,
                   baseline: tuple[float, float] | None = BASELINE_WIN,
                   bin_s: float = BIN_S) -> tuple[np.ndarray, list[str]]:
    """Binned evoked features, signals side by side: float32 matrix and column names."""
    blocks, names = [], []
    for sig in signals:
        B = binned(traces[sig], win, bin_s=bin_s, baseline=baseline)
        blocks.append(B)
        names += _bin_names(sig, win, bin_s, B.shape[1])
    return np.hstack(blocks).astype(np.float32), names


def summary_matrix(traces: Mapping[str, np.ndarray], signals: Sequence[str], *,
                   windows: Sequence[tuple[float, float]] = SUMMARY_WINS,
                   baseline: tuple[float, float] | None = BASELINE_WIN) -> tuple[np.ndarray, list[str]]:
    """Per signal and window: peak_pos, peak_neg, latency_s, area, on 0.1 s bins (baseline-subtracted)."""
    import warnings
    cols, names = [], []
    for sig in signals:
        for a, b in windows:
            B = binned(traces[sig], (a, b), bin_s=SUMMARY_BIN_S, baseline=baseline)
            finite = np.isfinite(B)
            any_ok = finite.any(axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pos = np.nanmax(B, axis=1)
                neg = np.nanmin(B, axis=1)
                area = np.nanmean(B, axis=1) * (b - a)
            idx = np.argmax(np.where(finite, np.abs(B), -1.0), axis=1)
            lat = np.where(any_ok, a + (idx + 0.5) * SUMMARY_BIN_S, np.nan)
            for stat, v in (("peak_pos", pos), ("peak_neg", neg), ("latency_s", lat), ("area", area)):
                cols.append(np.where(any_ok, v, np.nan))
                names.append(f"{sig}|{a:g}-{b:g}s|{stat}")
    return np.column_stack(cols).astype(np.float32), names


def pre_odor_matrix(traces: Mapping[str, np.ndarray], trials: pd.DataFrame,
                    signals: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Leakage control: -10..0 s bins (no baseline subtraction) plus resting levels. Nothing at or after onset."""
    X, names = feature_matrix(traces, signals, PRE_WIN, baseline=None)
    blocks, extra = [X], list(names)
    if any(s in PER_SIGNALS for s in signals):
        blocks.append(trials["rest_per_eu"].to_numpy(float)[:, None].astype(np.float32))
        extra.append("rest_per_eu")
    if "abd_bend_rel" in signals:
        d = np.asarray(traces["abd_bend"], float)[:, :ONSET] - np.asarray(traces["abd_bend_rel"], float)[:, :ONSET]
        blocks.append(_nanmedian_rows(d)[:, None].astype(np.float32))
        extra.append("rest_bend_deg")
    return np.hstack(blocks), extra


def position_values(trials: pd.DataFrame, *, by: str = "protocol") -> np.ndarray:
    """Position labels per trial: protocol (dataset|phase|trial_num), session (trial_pos) or batch_trial."""
    if by == "protocol":
        v = trials["dataset"].astype(str) + "|" + trials["phase"].astype(str) + "|" + trials["trial_num"].astype(str)
    elif by == "session":
        v = trials["trial_pos"].astype(str)
    elif by == "batch_trial":
        v = (trials["dataset"].astype(str) + "|" + trials["batch"].astype(str) + "|"
             + trials["phase"].astype(str) + "|" + trials["trial_num"].astype(str))
    else:
        raise ValueError(f"unknown position kind {by!r}")
    return v.to_numpy(dtype=object)


def batch_values(trials: pd.DataFrame) -> np.ndarray:
    """``dataset/batch`` per trial."""
    return (trials["dataset"].astype(str) + "/" + trials["batch"].astype(str)).to_numpy(dtype=object)


def onehot_matrix(values) -> tuple[np.ndarray, list[str]]:
    """One-hot columns in sorted order of the distinct values."""
    values = np.asarray(values, dtype=object)
    names = sorted(set(values.tolist()))
    pos = {n: i for i, n in enumerate(names)}
    X = np.zeros((len(values), len(names)), np.float32)
    X[np.arange(len(values)), [pos[v] for v in values]] = 1.0
    return X, names


def tr_windows(range_s: tuple[float, float] = TR_RANGE, win_s: float = TR_WIN_S,
               step_s: float = TR_STEP_S) -> list[tuple[float, float]]:
    """Sliding windows (start, end) in s from onset, each fully inside ``range_s``."""
    out, a = [], range_s[0]
    while a + win_s <= range_s[1] + 1e-9:
        out.append((round(a, 6), round(a + win_s, 6)))
        a += step_s
    return out


def select_columns(names: Sequence[str], signals: Sequence[str], win: tuple[float, float]) -> np.ndarray:
    """Indices of ``signals``' binned columns whose bin start lies in [win[0], win[1])."""
    out = []
    for i, n in enumerate(names):
        sig, _, start = n.partition("@")
        if sig in signals and start.endswith("s") and win[0] - 1e-9 <= float(start[:-1]) < win[1] - 1e-9:
            out.append(i)
    return np.asarray(out, dtype=int)
