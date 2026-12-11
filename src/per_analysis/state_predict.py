"""N: does the pre-odor state of the proboscis and abdomen predict the response?

Task 1: pre-odor window features and the first-10-s peak target. Every window is
half-open [a, b) in seconds from odor onset; no frame outside it is ever read.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PRE_WIN = (-10.0, 0.0)
GUARD_WIN = (-10.0, -0.5)
PEAK_WIN = (0.0, 10.0)
SPONT_EU = 0.5          # twice the extension detector's height (abdomen_coupling.EXT_EU = 0.25)
SMOOTH_FRAMES = 11      # abdomen_coupling._smooth's 0.25 s kernel at 40 fps
ABD_MIN_FINITE = 0.5
GUARD_SUFFIX = "_g"
_FRAME_S = 1.0 / 40.0

SIGNALS = ("per_eu", "per_speed", "abd_bend", "abd_speed", "abd_dist", "abd_moving")
EVENT_KINDS = ("extension", "tuck", "abd_move")
ABD_FEATURES = ("abd_frac_moving", "abd_speed_mean", "abd_move_count", "abd_bend_sd",
                "abd_dist_mean", "abd_dist_sd", "abd_since_move_s")
PER_FEATURES = ("per_rest_offset", "per_path", "per_ext_count", "per_spont", "per_tuck_count")
STATE_FEATURES = ABD_FEATURES + PER_FEATURES


def _rows(traces, keys) -> np.ndarray:
    pos = {k: i for i, k in enumerate(traces["keys"])}
    out = []
    for k in keys:
        if k not in pos:
            raise KeyError(k)
        out.append(pos[k])
    return np.asarray(out, dtype=int)


def _slice(traces, sig, rows, win) -> np.ndarray:
    t = np.asarray(traces["t"])
    m = (t >= win[0]) & (t < win[1])
    return np.asarray(traces[sig], dtype=float)[rows][:, m]


def _nan_stat(fn, x) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(x, axis=1)


def _rolling_median(x: np.ndarray) -> np.ndarray:
    """Centred SMOOTH_FRAMES rolling median (min_periods 1) along axis 1, on the slice only."""
    return pd.DataFrame(x.T).rolling(SMOOTH_FRAMES, center=True, min_periods=1).median().to_numpy().T


def _event_counts(events, keys, kind, win) -> np.ndarray:
    if events is None or len(events) == 0:
        return np.zeros(len(keys))
    e = events[(events["kind"] == kind) & (events["onset_s"] >= win[0]) & (events["onset_s"] < win[1])]
    c = e.groupby("trial_key").size()
    return np.array([float(c.get(k, 0)) for k in keys])


def window_features(traces, events, keys, *, win=PRE_WIN, suffix="") -> pd.DataFrame:
    keys = list(keys)
    rows = _rows(traces, keys)
    t = np.asarray(traces["t"])
    tw = t[(t >= win[0]) & (t < win[1])]
    bend = _slice(traces, "abd_bend", rows, win)
    abd_fin = np.isfinite(bend).mean(axis=1)
    abd_ok = abd_fin >= ABD_MIN_FINITE
    eu = _slice(traces, "per_eu", rows, win)
    per_fin = np.isfinite(eu).mean(axis=1)
    per_ok = per_fin >= ABD_MIN_FINITE

    moving = _slice(traces, "abd_moving", rows, win)
    is_mov = np.nan_to_num(moving, nan=0.0) > 0.5
    last = np.where(is_mov.any(axis=1), tw[np.maximum(is_mov.shape[1] - 1 - np.argmax(is_mov[:, ::-1], axis=1), 0)], np.nan)
    since = np.where(np.isnan(last), win[1] - win[0], np.maximum(win[1] - last - _FRAME_S, 0.0))

    spont = (np.nanmax(_rolling_median(eu), axis=1) >= SPONT_EU).astype(float) if eu.shape[1] else np.full(len(keys), np.nan)
    f = {
        "abd_frac_moving": _nan_stat(np.nanmean, moving),
        "abd_speed_mean": _nan_stat(np.nanmean, _slice(traces, "abd_speed", rows, win)),
        "abd_move_count": _event_counts(events, keys, "abd_move", win),
        "abd_bend_sd": _nan_stat(np.nanstd, bend),
        "abd_dist_mean": _nan_stat(np.nanmean, _slice(traces, "abd_dist", rows, win)),
        "abd_dist_sd": _nan_stat(np.nanstd, _slice(traces, "abd_dist", rows, win)),
        "abd_since_move_s": since,
    }
    out = {k: np.where(abd_ok, v, np.nan) for k, v in f.items()}
    out["per_path"] = np.where(per_ok, _nan_stat(np.nanmean, _slice(traces, "per_speed", rows, win)), np.nan)
    out["per_ext_count"] = _event_counts(events, keys, "extension", win)
    out["per_spont"] = np.where(per_ok, spont, np.nan)
    out["per_tuck_count"] = _event_counts(events, keys, "tuck", win)
    out["abd_pre_finite"] = abd_fin
    out["per_pre_finite"] = per_fin
    df = pd.DataFrame(out, index=pd.Index(keys, name=None))
    df = df[[c for c in STATE_FEATURES if c != "per_rest_offset"] + ["abd_pre_finite", "per_pre_finite"]]
    return df.add_suffix(suffix) if suffix else df


def peak_first10(traces, keys, *, win=PEAK_WIN) -> pd.Series:
    keys = list(keys)
    rows = _rows(traces, keys)
    eu = _slice(traces, "per_eu", rows, win)
    ok = np.isfinite(eu).mean(axis=1) >= 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pk = np.nanmax(_rolling_median(eu), axis=1)
    return pd.Series(np.where(ok, pk, np.nan), index=keys, name="peak_per_10s")


def rest_offset(trials: pd.DataFrame) -> pd.Series:
    med = trials.groupby("fly_id")["rest_per_eu"].transform("median")
    return (trials["rest_per_eu"] - med).rename("per_rest_offset")


# --- Task 2: design columns, history baselines, feature table, D1 analysis sets ---------------------
TRAIN_COHORTS = ("odor10sp", "sensitivity")
HELDOUT_COHORT = "3oct_july"
TARGETS = ("responded", "tuck_onset", "peak_per_10s")
HIST_COLS = ("hist_prev", "hist_prev_missing", "hist_loto")


def _cd():
    from per_analysis import coupling_data as cd      # at call time, so tests can patch the selector
    return cd


def _set_names() -> tuple:
    w = tuple(_cd().SENSITIVITY_SETS)
    return (tuple(f"both_{x}" for x in w) + ("starved", "starved_control")
            + tuple(f"unstarved_{x}" for x in w) + ("heldout_3oct",))


SET_NAMES = _set_names()


def exposed_post(trials: pd.DataFrame) -> pd.Series:
    """1.0 on a Sensitivity post-exposure test of the sensitized odor, else 0.0 (known before the trial)."""
    m = (trials["cohort"].eq("sensitivity") & trials["phase"].eq("testing")
         & trials["odor"].eq(trials["exposed_odor"]))
    return m.astype(float).rename("exposed_post")


def _float(s: pd.Series) -> pd.Series:
    return pd.Series(pd.to_numeric(s, errors="coerce").astype("Float64").to_numpy(dtype=float, na_value=np.nan),
                     index=s.index)


def add_history(df: pd.DataFrame, y_col: str) -> pd.DataFrame:
    """Copy of ``df`` with HIST_COLS from this fly's other rows; row order kept, own label never used."""
    out = df.copy()
    y = _float(out[y_col])
    order = pd.DataFrame({"fly_id": out["fly_id"].to_numpy(), "phase": out["phase"].to_numpy(),
                          "pos": out["trial_pos"].to_numpy(), "i": np.arange(len(out))}
                         ).sort_values(["fly_id", "phase", "pos", "i"], kind="stable")
    ys = pd.Series(y.to_numpy()[order["i"].to_numpy()], index=order["i"].to_numpy())
    prev = ys.groupby([order["fly_id"].to_numpy(), order["phase"].to_numpy()]).shift(1)
    prev = prev.reindex(np.arange(len(out)))
    miss = prev.isna()
    fin = y.notna().astype(float)
    tot = y.fillna(0.0).groupby(out["fly_id"]).transform("sum")
    cnt = fin.groupby(out["fly_id"]).transform("sum")
    num, den = tot - y.fillna(0.0), cnt - fin
    with np.errstate(invalid="ignore", divide="ignore"):
        loto = np.where(den > 0, num / den.where(den > 0), np.nan)
    out["hist_prev"] = np.where(miss, 0.0, prev.fillna(0.0).to_numpy())
    out["hist_prev_missing"] = miss.astype(float).to_numpy()
    out["hist_loto"] = loto
    return out


def build_feature_table(trials: pd.DataFrame, traces, events) -> pd.DataFrame:
    keep_c = trials["cohort"].isin(TRAIN_COHORTS + (HELDOUT_COHORT,))
    n_other = int((~keep_c).sum())
    t = trials[keep_c]
    abd = t["has_abdomen"].fillna(False).astype(bool)
    n_noabd = int((~abd).sum())
    t = t[abd].copy()
    keys = t["trial_key"].tolist()
    main = window_features(traces, events, keys)
    guard = window_features(traces, events, keys, win=GUARD_WIN, suffix=GUARD_SUFFIX)
    rest = rest_offset(t).to_numpy()
    peak = peak_first10(traces, keys)
    f = pd.DataFrame(index=range(len(t)))
    for c in ("trial_key", "fly_id", "cohort", "dataset", "phase", "odor", "trial_pos", "group"):
        f[c] = t[c].to_numpy()
    f.insert(2, "batch_key", (t["dataset"].astype(str) + "/" + t["batch"].astype(str)).to_numpy())
    f["starved"] = _float(t["starved"].astype(float)).to_numpy()
    f["exposed_post"] = exposed_post(t).to_numpy()
    f["responded"] = _float(t["responded"]).to_numpy()
    f["tuck_onset"] = _float(t["tuck_onset"]).to_numpy()
    f["peak_per_10s"] = peak.to_numpy()
    f["per_rest_offset"] = rest
    for c in STATE_FEATURES:
        if c != "per_rest_offset":
            f[c] = main[c].to_numpy()
    for c in STATE_FEATURES:
        f[c + GUARD_SUFFIX] = rest if c == "per_rest_offset" else guard[c + GUARD_SUFFIX].to_numpy()
    f["abd_pre_finite"] = main["abd_pre_finite"].to_numpy()
    f["per_pre_finite"] = main["per_pre_finite"].to_numpy()
    f = f[["trial_key", "fly_id", "batch_key", "cohort", "dataset", "phase", "odor", "trial_pos", "group",
           "starved", "exposed_post", *TARGETS, *STATE_FEATURES, *[c + GUARD_SUFFIX for c in STATE_FEATURES],
           "abd_pre_finite", "per_pre_finite"]]
    f.attrs["dropped"] = {"no_abdomen": n_noabd, "other_cohort": n_other}
    return f


def shared_odors(df: pd.DataFrame) -> list:
    cd = _cd()
    sets = [set(df.loc[cd.starved_contrast_mask(df) & df["cohort"].eq("odor10sp"), "odor"])]
    sets += [set(df.loc[cd.sensitivity_set_mask(df, w), "odor"]) for w in cd.SENSITIVITY_SETS]
    return sorted(set.intersection(*sets))


def set_mask(df: pd.DataFrame, name: str) -> pd.Series:
    cd = _cd()
    if name not in SET_NAMES:
        raise ValueError(f"unknown analysis set {name!r}; expected one of {SET_NAMES}")
    if name == "heldout_3oct":
        return df["cohort"].eq(HELDOUT_COHORT)
    if name.startswith("both_"):
        return cd.contrast_set_mask(df, name[5:]) & df["cohort"].isin(TRAIN_COHORTS)
    shared = df["odor"].isin(shared_odors(df))
    if name.startswith("unstarved_"):
        return cd.sensitivity_set_mask(df, name[10:]) & shared
    starved = cd.starved_contrast_mask(df) & df["cohort"].eq("odor10sp") & shared
    return starved & df["group"].eq("control") if name == "starved_control" else starved
