"""T — starvation: the October IAA-Sensitivity series, 3Oct July trained vs control, Odor10sP / 3Oct on the scale.

Spec §17 (T1 series, T2 3Oct July contrasts, T3 placement); the data rules of §4.1 are applied by the data layer
(``coupling_data``) and never undone here. This module does no file I/O: it works on frames the data layer and
``tuck_data.load_roster`` return, and reads nothing but ``config.load_windows(cd.operative_config())`` (the day
window) and the trial columns.

T1 has no confirmatory test (user decision D2): the series is shown in two clock-time views, ``day_window`` and
``all_hours`` (both descriptive), and for the three unstarved-Sensitivity-compatible sets ``pre``, ``post`` and
``pooled`` (D1), selected only through ``cd.sensitivity_set_mask`` (one shared selector).
"""
from __future__ import annotations

import re
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd

from per_analysis import config, coupling_data as cd, fly_stats as fs, tuck_data as td  # noqa: F401

LEVELS = (1, 6, 12, 18, 24, 30)
SERIES_COHORT = "iaa_starve_series"
SERIES_1H_DATASET = "IAA-Sensitivity-1-1"
SERIES_DATASETS = ("IAA-Sensitivity-1-1", "IAA-Sensitivity-6-1", "IAA-Sensitivity-12-1", "IAA-Sensitivity-18-1",
                   "IAA-Sensitivity-24-1", "IAA-Sensitivity-30-1")
SERIES_FIRST_DATE = pd.Timestamp("2026-10-06")
MIN_FLIES, MIN_TRIALS = 8, 20
VIEWS = ("day_window", "all_hours")
SETS = tuple(cd.SENSITIVITY_SETS)
SET_COHORTS = ("sensitivity", SERIES_COHORT)
ALL_HOURS_CHECK_PCT = 30.0
# Ruling R4: T has no primary view (D2). This only orders rows and panels; it is the window every other branch uses.
PRIMARY_VIEW = "day_window"

PRE_S = (-10.0, 0.0)
ODOR10_S = (0.0, 10.0)
MIN_FINITE = 0.5
TRACE_SIGNALS = ("abd_moving", "abd_speed", "abd_bend", "per_eu", "per_speed")


class MeasureInfo(NamedTuple):
    label: str
    unit: str
    end_s: float
    noun: str
    part: str


MEASURE_INFO: dict[str, MeasureInfo] = {
    "pre_frac_moving": MeasureInfo("abdomen moving, share of the 10 s before odor", "fraction", 0.0,
                                   "the time the abdomen moves before odor", "abdomen"),
    "pre_abd_speed": MeasureInfo("abdomen speed before odor", "deg/s", 0.0, "pre-odor abdomen speed", "abdomen"),
    "pre_moves_per_min": MeasureInfo("abdomen movements before odor", "per min", 0.0,
                                     "the rate of pre-odor abdomen movements", "abdomen"),
    "pre_bend_range": MeasureInfo("abdomen bend range (5\u201395 %) before odor", "deg", 0.0,
                                  "the pre-odor abdomen bend range", "abdomen"),
    "rest_per_eu": MeasureInfo("resting proboscis position", "eye widths", 0.0,
                               "the resting proboscis position", "per"),
    "pre_per_path": MeasureInfo("proboscis path before odor", "eye widths/s", 0.0,
                                "pre-odor proboscis movement", "per"),
    "pre_ext_per_min": MeasureInfo("proboscis extensions before odor", "per min", 0.0,
                                   "the rate of pre-odor proboscis extensions", "per"),
    "evoked_abd_change": MeasureInfo("abdomen speed change, first 10 s of odor minus the 10 s before", "deg/s", 10.0,
                                     "the odor-evoked abdomen speed change", "abdomen"),
    "responded": MeasureInfo("PER response (production score \u2265 threshold)", "fraction of trials", float("inf"),
                             "the PER response rate", "per"),
    "tuck_onset": MeasureInfo("tuck starting 0\u20133 s after odor onset", "fraction of trials", 3.0,
                              "the rate of onset tucks", "per"),
    "ext_10s": MeasureInfo("extension starting in the first 10 s of odor", "fraction of trials", 10.0,
                           "the rate of extensions in the first 10 s of odor", "per"),
}
MEASURES = tuple(MEASURE_INFO)
T3_MEASURES = tuple(m for m in MEASURES if MEASURE_INFO[m].end_s <= 10.0)
PRIMARY_MEASURE = "pre_frac_moving"
PRIMARY_SETS = SETS


def set_rows(series: pd.DataFrame, which: str) -> pd.DataFrame:
    """Rows of Sensitivity set ``which`` (pre, post, pooled): the one shared selector (D1)."""
    return series[cd.sensitivity_set_mask(series, which, cohorts=SET_COHORTS)]


def day_window() -> tuple[str, str]:
    """The operative config's first window as ``("HH:MM", "HH:MM")`` (as ``per_abdomen_phase.build_index``)."""
    w = config.load_windows(cd.operative_config())[0]
    return (w.start.strftime("%H:%M"), w.end.strftime("%H:%M"))


def hours_of(dataset: str) -> int:
    """The ``<hours>`` field of ``<odor>-<protocol>-<hours>-<conc>``."""
    return int(str(dataset).split("-")[2])


def session_of(batch: str) -> str:
    """The batch folder without one trailing ``_rig_<n>``."""
    return re.sub(r"_rig_\d+$", "", str(batch))


def series_set(trials: pd.DataFrame) -> pd.DataFrame:
    """The October series: the series cohort plus the 1 h level (``IAA-Sensitivity-1-1``) of ``sensitivity``."""
    is_series = trials["cohort"] == SERIES_COHORT
    one_h = (trials["cohort"] == "sensitivity") & (trials["dataset"] == SERIES_1H_DATASET)
    if (is_series & (trials["dataset"] == SERIES_1H_DATASET)).any():
        raise ValueError(f"{SERIES_1H_DATASET} must come from the sensitivity cohort only")
    out = trials[is_series | one_h]
    dup = out["trial_key"][out["trial_key"].duplicated()]
    if len(dup):
        raise ValueError(f"duplicate trial_key {dup.iloc[0]!r} (+{len(dup) - 1} more)")
    early = pd.to_datetime(out["date"]) < SERIES_FIRST_DATE
    out = out[~early].copy()
    bad = out.loc[~out["starve_h"].astype(float).isin([float(v) for v in LEVELS]), "starve_h"]
    if len(bad):
        raise ValueError(f"level {bad.iloc[0]} not in LEVELS {LEVELS}")
    out["level"] = out["starve_h"].astype(float).astype(int)
    out["session"] = out["batch"].map(session_of)
    out["unit"] = out["dataset"].astype(str) + "|" + out["session"]
    out = out.reset_index(drop=True)
    out.attrs["dropped_before_first_date"] = int(early.sum())
    return out


def attach_window(series: pd.DataFrame, roster: pd.DataFrame, window: tuple[str, str] | None = None
                  ) -> pd.DataFrame:
    """Add ``first_pretest`` and ``in_window`` (recomputed from the roster, the J2 rule)."""
    r = roster[["fly_id", "first_pretest"]].drop_duplicates("fly_id")
    missing = sorted(set(series["fly_id"]) - set(r["fly_id"]))
    if missing:
        raise ValueError(f"{len(missing)} series flies not in the roster: {missing[:5]}")
    base = series.drop(columns=["first_pretest"], errors="ignore")
    out = base.merge(r, on="fly_id", how="left")
    out.index = base.index
    out["in_window"] = td.in_window(out["first_pretest"], window or day_window())
    if "in_window" in series.columns:
        bad = series["in_window"].astype(bool) != out["in_window"]
        if bad.any():
            keys = series.loc[bad, "trial_key"].tolist()
            raise ValueError(f"in_window disagrees with the roster for {len(keys)} trials, e.g. {keys[:5]}")
    out.attrs.update(series.attrs)
    return out


def views_available(series: pd.DataFrame) -> dict[str, bool]:
    inw = series["in_window"].astype(bool)
    return {"day_window": bool(inw.any()), "all_hours": bool((~inw).any())}


def view_rows(series: pd.DataFrame, view: str) -> pd.DataFrame:
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; expected one of {VIEWS}")
    if view == "day_window":
        return series[series["in_window"].astype(bool)]
    if not views_available(series)["all_hours"]:
        raise ValueError("all-hours rows are not in the data layer (built with the day window only)")
    return series


def day_window_removal(roster: pd.DataFrame, window: tuple[str, str] | None = None) -> pd.DataFrame:
    """Per level: how many series flies the day window removes, and the sessions behind it."""
    r = roster[roster["dataset"].isin(SERIES_DATASETS)
               & (pd.to_datetime(roster["first_pretest"]) >= SERIES_FIRST_DATE)].copy()
    r["level"] = r["dataset"].map(hours_of)
    r["day"] = td.in_window(r["first_pretest"], window or day_window())
    rows = []
    for level, g in r.groupby("level"):
        n_all, n_day = len(g), int(g["day"].sum())
        folders = g.groupby("batch")["first_pretest"].min().sort_values()
        rows.append(dict(
            level=int(level), dataset=g["dataset"].iloc[0], n_flies_all=n_all, n_flies_day=n_day,
            n_removed=n_all - n_day, pct_removed=100.0 * (n_all - n_day) / n_all,
            check_all_hours=100.0 * (n_all - n_day) / n_all > ALL_HOURS_CHECK_PCT,
            sessions="; ".join(f"{b} {pd.Timestamp(t).strftime('%H:%M')}" for b, t in folders.items())))
    return pd.DataFrame(rows, columns=["level", "dataset", "n_flies_all", "n_flies_day", "n_removed",
                                       "pct_removed", "check_all_hours", "sessions"])


def level_counts(series: pd.DataFrame) -> pd.DataFrame:
    """Per available view x set x level present: flies, trials, folders, sessions, dates, powered."""
    avail = views_available(series)
    rows = []
    for view in VIEWS:
        if not avail[view]:
            continue
        vr = view_rows(series, view)
        for which in SETS:
            sr = set_rows(vr, which)
            for level, g in sr.groupby("level"):
                dates = sorted(pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d").unique())
                nf, nt = int(g["fly_id"].nunique()), len(g)
                rows.append(dict(
                    view=view, set=which, level=int(level), n_flies=nf, n_trials=nt,
                    n_trials_abdomen=int(g["has_abdomen"].astype(bool).sum()),
                    n_rig_folders=int(g["batch"].nunique()), n_sessions=int(g["unit"].nunique()),
                    n_dates=len(dates), dates=";".join(dates), powered=bool(nf >= MIN_FLIES and nt >= MIN_TRIALS)))
    return pd.DataFrame(rows, columns=["view", "set", "level", "n_flies", "n_trials", "n_trials_abdomen",
                                       "n_rig_folders", "n_sessions", "n_dates", "dates", "powered"])


def unit_table(series: pd.DataFrame) -> pd.DataFrame:
    """One row per unit (dataset x session): level, date, earliest first pre-test, window flag, flies."""
    rows = []
    for unit, g in series.groupby("unit", sort=True):
        first = pd.Timestamp(g["first_pretest"].min())
        rows.append(dict(
            unit=unit, dataset=g["dataset"].iloc[0], session=g["session"].iloc[0],
            rig_folders=";".join(sorted(g["batch"].unique())), level=int(g["level"].iloc[0]),
            date=pd.to_datetime(g["date"]).iloc[0].strftime("%Y-%m-%d"), first_pretest=first.strftime("%H:%M"),
            in_window=bool(g["in_window"].astype(bool).all()), n_flies=int(g["fly_id"].nunique())))
    return pd.DataFrame(rows, columns=["unit", "dataset", "session", "rig_folders", "level", "date",
                                       "first_pretest", "in_window", "n_flies"])


def _count(events: pd.DataFrame, kind: str, lo: float, hi: float, keys: pd.Series) -> np.ndarray:
    ev = events[(events["kind"] == kind) & (events["onset_s"] >= lo) & (events["onset_s"] < hi)]
    return ev.groupby("trial_key").size().reindex(keys, fill_value=0).to_numpy(float)


def trial_measures(trials: pd.DataFrame, traces: dict[str, np.ndarray], events: pd.DataFrame) -> pd.DataFrame:
    """One row per trial (same order): ``trial_key``, the 11 ``MEASURES`` and the four window coverages.

    Windows are half-open on ``cd.T``. An abdomen measure is NaN when its signal is finite on < ``MIN_FINITE`` of the
    window's frames (Part O's rule); T3's measures read nothing after 10 s of odor.
    """
    missing = [s for s in TRACE_SIGNALS if s not in traces]
    if missing:
        raise KeyError(f"missing trace signal(s): {missing}")
    pre = (cd.T >= PRE_S[0]) & (cd.T < PRE_S[1])
    od = (cd.T >= ODOR10_S[0]) & (cd.T < ODOR10_S[1])
    keys = trials["trial_key"]
    n = len(trials)

    def cov(sig: str, m: np.ndarray) -> np.ndarray:
        return np.isfinite(traces[sig][:, m]).mean(axis=1)

    def nanstat(fn, a: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(a, axis=1)

    abd_cov_pre, abd_cov_od = cov("abd_speed", pre), cov("abd_speed", od)
    bend_cov_pre = cov("abd_bend", pre)
    per_cov_pre, per_cov_od = cov("per_eu", pre), cov("per_eu", od)
    ok_abd_pre = abd_cov_pre >= MIN_FINITE
    ok_per_pre = per_cov_pre >= MIN_FINITE

    speed_pre = nanstat(np.nanmean, traces["abd_speed"][:, pre])
    speed_od = nanstat(np.nanmean, traces["abd_speed"][:, od])
    moving = np.where(np.isfinite(traces["abd_speed"][:, pre]), traces["abd_moving"][:, pre].astype(float), np.nan)
    bend = traces["abd_bend"][:, pre].astype(float)
    bend_rng = (nanstat(lambda a, axis: np.nanpercentile(a, 95, axis=axis), bend)
                - nanstat(lambda a, axis: np.nanpercentile(a, 5, axis=axis), bend))

    out = pd.DataFrame({"trial_key": keys.to_numpy()})
    nan = np.full(n, np.nan)
    out["pre_frac_moving"] = np.where(ok_abd_pre, nanstat(np.nanmean, moving), nan)
    out["pre_abd_speed"] = np.where(ok_abd_pre, speed_pre, nan)
    out["pre_moves_per_min"] = np.where(ok_abd_pre, _count(events, "abd_move", *PRE_S, keys) * 6.0, nan)
    out["pre_bend_range"] = np.where(bend_cov_pre >= MIN_FINITE, bend_rng, nan)
    out["rest_per_eu"] = trials["rest_per_eu"].astype(float).to_numpy()
    out["pre_per_path"] = np.where(ok_per_pre, nanstat(np.nanmean, traces["per_speed"][:, pre]), nan)
    out["pre_ext_per_min"] = np.where(ok_per_pre, _count(events, "extension", *PRE_S, keys) * 6.0, nan)
    out["evoked_abd_change"] = np.where(ok_abd_pre & (abd_cov_od >= MIN_FINITE), speed_od - speed_pre, nan)
    out["responded"] = trials["responded"].astype(float).to_numpy()
    out["tuck_onset"] = trials["tuck_onset"].astype(float).to_numpy()
    out["ext_10s"] = np.where(per_cov_od >= MIN_FINITE,
                              (_count(events, "extension", *ODOR10_S, keys) > 0).astype(float), nan)
    out["abd_cov_pre"], out["abd_cov_odor10"] = abd_cov_pre, abd_cov_od
    out["per_cov_pre"], out["per_cov_odor10"] = per_cov_pre, per_cov_od
    return out
