"""O (fly individuality within a session): per-trial measures and analysis sets.

Within-session consistency, not lifetime personality. Reads only the branch-0 data layer
(``coupling_data``); the Sensitivity sets always come from its D1 selector.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import coupling_data as cd

WINDOW_S = 10.0
MIN_FINITE = 0.5
TRACE_SIGNALS = ("abd_moving", "abd_speed", "abd_dist")
WINDOW_MEASURES = ("pre_frac_moving", "pre_abd_speed", "pre_tip_sd", "evoked_abd_change")
CONTINUOUS = ("pre_frac_moving", "pre_abd_speed", "pre_tip_sd", "rest_per_eu", "evoked_abd_change")
BINARY = ("responded", "tuck_onset")
PRIMARY = "pre_frac_moving"
ADJUST = ("trial_pos", "odor", "phase", "dataset")
MIN_TRIALS_PER_FLY = 4
MIN_FLIES, MIN_TRIALS, MIN_EVENTS = 8, 20, 20
CROSS_PAIRS = (("pre_frac_moving", "responded"), ("pre_frac_moving", "tuck_onset"),
               ("pre_frac_moving", "rest_per_eu"))
EXCLUDED_COHORTS = ("iaa_starve_series",)
REQUIRED_COLUMNS = ("trial_key", "cohort", "dataset", "batch", "fly_id", "group", "starved", "glue", "phase",
                    "trial_num", "trial_pos", "odor", "has_abdomen", "rest_per_eu", "responded", "tuck_onset")
MEASURE_LABELS = {
    "pre_frac_moving": "Abdomen moving before the odor (fraction of the 10 s window)",
    "pre_abd_speed": "Abdomen speed before the odor (mean, px/s)",
    "pre_tip_sd": "Abdomen tip distance variability before the odor (SD)",
    "rest_per_eu": "Resting proboscis extension before the odor (eye units)",
    "evoked_abd_change": "Abdomen speed change in the first 10 s of odor (px/s)",
    "responded": "Responded to the odor (yes/no)",
    "tuck_onset": "Abdomen tuck at odor onset (yes/no)",
}


def _frac_finite(x: np.ndarray) -> np.ndarray:
    return np.isfinite(x).mean(axis=1)


def _masked_mean(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Mean over the frames in ``ok`` (and finite); NaN where there are none."""
    ok = ok & np.isfinite(x)
    n = ok.sum(axis=1)
    return np.where(n > 0, np.where(ok, x, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)


def window_measures(traces: Mapping[str, np.ndarray], *, onset_frame: int = cd.ONSET_FRAME,
                    fps: float = cd.FPS) -> pd.DataFrame:
    """Per-trial window measures: 10 s before the odor, and the first 10 s of it."""
    n = int(round(WINDOW_S * fps))
    pre, odor = slice(onset_frame - n, onset_frame), slice(onset_frame, onset_frame + n)
    mv = np.asarray(traces["abd_moving"], float)
    sp = np.asarray(traces["abd_speed"], float)
    dist = np.asarray(traces["abd_dist"], float)
    ok_pre, ok_odor = np.isfinite(sp[:, pre]), np.isfinite(sp[:, odor])
    pre_finite = ok_pre.mean(axis=1)
    odor_finite = ok_odor.mean(axis=1)
    good_pre, good_odor = pre_finite >= MIN_FINITE, odor_finite >= MIN_FINITE
    with np.errstate(all="ignore"):
        frac = _masked_mean(mv[:, pre], ok_pre)
        pre_sp = _masked_mean(sp[:, pre], ok_pre)
        odor_sp = _masked_mean(sp[:, odor], ok_odor)
        d = dist[:, pre]
        fin = np.isfinite(d)
        cnt = fin.sum(axis=1)
        mean_d = np.where(cnt > 0, np.where(fin, d, 0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
        ss = np.where(fin, (d - mean_d[:, None]) ** 2, 0).sum(axis=1)
        tip_sd = np.sqrt(ss / (cnt - 1))
    tip_sd = np.where((cnt >= MIN_FINITE * n) & (cnt > 1), tip_sd, np.nan)
    return pd.DataFrame({
        "trial_key": np.asarray(traces["keys"]).astype(str),
        "pre_frac_moving": np.where(good_pre, frac, np.nan),
        "pre_abd_speed": np.where(good_pre, pre_sp, np.nan),
        "pre_tip_sd": tip_sd,
        "evoked_abd_change": np.where(good_pre & good_odor, odor_sp - pre_sp, np.nan),
        "pre_finite": pre_finite})


def _as_float(s: pd.Series) -> pd.Series:
    return pd.Series(s.astype("Float64").to_numpy(dtype=float, na_value=np.nan), index=s.index)


def build_measures(trials: pd.DataFrame, traces: Mapping[str, np.ndarray]) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in trials.columns]
    if missing:
        raise KeyError(f"trial table lacks columns O reads: {missing}")
    wm = window_measures(traces)
    out = trials.merge(wm, on="trial_key", how="left", validate="one_to_one")
    blank = ~out["has_abdomen"].fillna(False).astype(bool)
    out.loc[blank, list(WINDOW_MEASURES) + ["pre_finite"]] = np.nan
    out["batch_id"] = out["dataset"].astype(str) + "/" + out["batch"].astype(str)
    for c in BINARY:
        out[c] = _as_float(out[c])
    return out


def eligible(df: pd.DataFrame, value: str) -> pd.DataFrame:
    d = df[np.isfinite(df[value].astype(float))]
    n = d.groupby("fly_id")[value].transform("size")
    return d[n >= MIN_TRIALS_PER_FLY]


def is_powered(df: pd.DataFrame, value: str) -> bool:
    d = eligible(df, value)
    if d["fly_id"].nunique() < MIN_FLIES or len(d) < MIN_TRIALS:
        return False
    return not (value in BINARY and float(d[value].sum()) < MIN_EVENTS)


def mean_powered(df: pd.DataFrame, value: str) -> bool:
    d = df[np.isfinite(df[value].astype(float))]
    return d["fly_id"].nunique() >= MIN_FLIES and len(d) >= MIN_TRIALS


def cohort_label(cohort: str) -> str:
    c = cd.COHORTS[cohort]
    return c.label if "glue" in c.label else f"{c.label} · {c.glue} glue"


def is_contrast(set_name: str) -> bool:
    return set_name.startswith("contrast:")


def set_label(set_name: str) -> str:
    if is_contrast(set_name):
        _, s, which, side = set_name.split(":")
        if side == "starved":
            return f"{cohort_label(s)} — trained + control, shared odors"
        if side == "control":
            return f"{cohort_label(s)} — control only, shared odors"
        return f"{set_label('sensitivity:' + which)}, shared odors"
    if set_name.startswith("sensitivity:"):
        which = set_name.split(":", 1)[1]
        return f"{cd.SENSITIVITY_SET_LABELS[which]} — {cohort_label('sensitivity')}"
    return cohort_label(set_name)


def analysis_sets(measures: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    present = [c for c in cd.COHORTS if c in set(measures["cohort"]) and c not in EXCLUDED_COHORTS]
    sets: dict[str, pd.DataFrame] = {}
    for c in present:
        if c == "sensitivity":
            for which in cd.SENSITIVITY_SETS:
                sets[f"sensitivity:{which}"] = measures[cd.sensitivity_set_mask(measures, which)]
        else:
            sets[c] = measures[measures["cohort"] == c]
    pairs: list[dict] = []
    if "sensitivity" in present:
        for which in cd.SENSITIVITY_SETS:
            mask = cd.contrast_set_mask(measures, which)
            unst = measures[mask & (measures["cohort"] == "sensitivity")]
            for s in present:
                if not cd.COHORTS[s].starved:
                    continue
                st = measures[mask & (measures["cohort"] == s)]
                shared = sorted(set(st["odor"]) & set(unst["odor"]))
                if st.empty or not shared:
                    continue
                st = st[st["odor"].isin(shared)]
                names = {"starved": f"contrast:{s}:{which}:starved", "unstarved": f"contrast:{s}:{which}:unstarved"}
                sets[names["starved"]] = st
                sets[names["unstarved"]] = unst[unst["odor"].isin(shared)]
                ctl = st[st["group"] == "control"]
                labels = [("starved", "trained + control")]
                if not ctl.empty:
                    sets[f"contrast:{s}:{which}:control"] = ctl
                    labels.append(("control", "control only"))
                for side, lab in labels:
                    pairs.append({"starved": f"contrast:{s}:{which}:{side}", "unstarved": names["unstarved"],
                                  "starved_label": lab, "cohort": s, "which": which, "shared_odors": shared})
    return sets, pairs


def fly_means(df: pd.DataFrame, value: str) -> pd.DataFrame:
    d = eligible(df, value)
    rows = []
    for fly, g in d.groupby("fly_id", sort=True):
        v = g[value].astype(float).to_numpy()
        n = len(v)
        m = float(v.mean())
        half = float(sps.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
        rows.append({"fly_id": fly, "batch_id": g["batch_id"].iloc[0], "dataset": g["dataset"].iloc[0],
                     "n_trials": n, "mean": m, "ci_lo": m - half, "ci_hi": m + half})
    out = pd.DataFrame(rows, columns=["fly_id", "batch_id", "dataset", "n_trials", "mean", "ci_lo", "ci_hi"])
    out["rank"] = out["mean"].rank(ascending=False, method="min").astype(int) if len(out) else pd.Series(dtype=int)
    return out
