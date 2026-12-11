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

import itertools
import math
import re
import warnings
from collections import Counter
from typing import Iterator, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as _st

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


# --------------------------------------------------------------------------------------------------- level tables


def level_table(df: pd.DataFrame, measure: str, *, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per level: pooled trial mean (sum over trials / n trials, never a mean of fly means), its fly-bootstrap
    CI (only when the level is powered: >= ``MIN_FLIES`` flies and >= ``MIN_TRIALS`` trials), and the counts."""
    d = df[np.isfinite(pd.to_numeric(df[measure], errors="coerce"))]
    rows = []
    for level, g in d.groupby("level", sort=True):
        x = g[measure].to_numpy(float)
        nf, nt = int(g["fly_id"].nunique()), len(g)
        powered = bool(nf >= MIN_FLIES and nt >= MIN_TRIALS)
        lo, hi = fs.hier_ci(x, g["fly_id"].to_numpy(), n_boot=n_boot, seed=seed) if powered else (np.nan, np.nan)
        rows.append(dict(level=int(level), n_trials=nt, n_flies=nf, n_sessions=int(g["unit"].nunique()),
                         mean=float(x.sum() / nt), lo=lo, hi=hi, powered=powered))
    return pd.DataFrame(rows, columns=["level", "n_trials", "n_flies", "n_sessions", "mean", "lo", "hi", "powered"])


def session_table(df: pd.DataFrame, measure: str) -> pd.DataFrame:
    """One display row per unit (thin ticks on the figures; never an input to a mean or a test)."""
    d = df[np.isfinite(pd.to_numeric(df[measure], errors="coerce"))]
    rows = []
    for unit, g in d.groupby("unit", sort=True):
        rows.append(dict(unit=unit, dataset=g["dataset"].iloc[0], session=g["session"].iloc[0],
                         level=int(g["level"].iloc[0]), date=g["date"].iloc[0],
                         in_window=bool(g["in_window"].astype(bool).all()), n_trials=len(g),
                         n_flies=int(g["fly_id"].nunique()), mean=float(g[measure].mean())))
    return pd.DataFrame(rows, columns=["unit", "dataset", "session", "level", "date", "in_window", "n_trials",
                                       "n_flies", "mean"])


# ------------------------------------------------------------------------------- the date-stratified trend test


def _multiset_perms(items: tuple) -> Iterator[tuple]:
    """Each distinct ordering of a multiset once; never set(itertools.permutations(...)) (factorial blow-up)."""
    counts, n = Counter(items), len(items)

    def rec(prefix):
        if len(prefix) == n:
            yield tuple(prefix)
            return
        for v in sorted(counts):
            if counts[v]:
                counts[v] -= 1
                prefix.append(v)
                yield from rec(prefix)
                prefix.pop()
                counts[v] += 1
    yield from rec([])


def _rhos(rv: np.ndarray, unit_idx: np.ndarray, sizes: np.ndarray, assign: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Spearman rho for P assignments at once (chunk P <= 1000).
    rv: centred average ranks of the finite values (n,); unit_idx: unit of each trial (n,); sizes: trials per unit (U,);
    assign: (P, U) index into `hours` (sorted unique levels); ties in hours get average ranks, as in scipy."""
    counts = np.stack([(assign == l) @ sizes for l in range(hours.size)], axis=1)       # (P, L) trials per level
    avg_rank = np.cumsum(counts, axis=1) - counts + (counts + 1) / 2.0                  # tied rank of each level
    rh = np.take_along_axis(avg_rank, assign[:, unit_idx], axis=1)                      # (P, n)
    rh -= rh.mean(axis=1, keepdims=True)
    return (rh @ rv) / np.sqrt((rh ** 2).sum(axis=1) * (rv ** 2).sum())


def distinct_assignments(unit_levels: pd.Series, unit_strata: pd.Series) -> int:
    """Number of distinct ways to permute the unit level labels within strata: the product over strata of
    ``n! / prod(c_l!)``. Both Series are indexed by unit."""
    total = 1
    for _, lv in unit_levels.groupby(unit_strata.reindex(unit_levels.index)):
        k = math.factorial(len(lv))
        for c in lv.value_counts():
            k //= math.factorial(int(c))
        total *= k
    return int(total)


_CHUNK = 1000


def stratified_trend_test(values, hours, units, strata=None, *, n_perm: int = 10000, seed: int = 0,
                          exact_limit: int = 20000) -> dict:
    """Spearman trend of trial values with hours starved, tested by permuting level labels among units.

    The unit is the session split by level (``unit``): trials of one session and level share a starvation vial and a
    clock time, so they are not independent and are never shuffled apart. The unit -> level labels are permuted
    *within each stratum* (the date), so a date effect shared by the sessions of one date cannot produce a trend;
    ``strata=None`` is the unstratified session permutation. Two-sided: ``|rho_perm| >= |rho_obs| - 1e-12``.
    When every distinct assignment can be enumerated (``<= exact_limit``) ``p`` is the exact share of them and
    ``p_min = 1 / n_distinct``; otherwise it is Monte Carlo, ``p = (1 + k) / (1 + n_perm)``. ``p`` can never be
    below ``p_min``. In T1 this p is exploratory (user decision D2): the series has no confirmatory test.
    """
    x = np.asarray(values, dtype=float)
    h = np.asarray(hours)
    u = np.asarray(units).astype(str)
    st = np.full(x.shape, "all", dtype=object) if strata is None else np.asarray(strata).astype(str)
    if not (x.shape == h.shape == u.shape == st.shape):
        raise ValueError("values, hours, units and strata must have one entry per trial")
    keep = np.isfinite(x)
    x, h, u, st = x[keep], h[keep], u[keep], st[keep]
    frame = pd.DataFrame(dict(h=h, u=u, s=st))
    nl = frame.groupby("u")["h"].nunique()
    if (nl > 1).any():
        raise ValueError(f"unit {nl[nl > 1].index[0]!r} has two levels")
    ns = frame.groupby("u")["s"].nunique()
    if (ns > 1).any():
        raise ValueError(f"unit {ns[ns > 1].index[0]!r} spans two strata")
    levels = np.unique(h)
    out = dict(rho=np.nan, p=np.nan, exact=False, n_distinct=0, p_min=np.nan, n_trials=int(x.size),
               n_units=int(nl.size), n_strata_mixed=0, levels=tuple(levels.tolist()))
    if levels.size < 2:
        return out
    unit_ids, unit_idx = np.unique(u, return_inverse=True)
    sizes = np.bincount(unit_idx).astype(float)
    first = pd.Series(np.arange(x.size)).groupby(unit_idx).first().to_numpy()
    unit_level = np.searchsorted(levels, h[first])                                  # (U,) index into levels
    unit_stratum = st[first]
    strata_names = sorted(set(unit_stratum.tolist()))
    members = [np.flatnonzero(unit_stratum == s) for s in strata_names]
    out["n_strata_mixed"] = int(sum(len(set(unit_level[m].tolist())) >= 2 for m in members))
    rv = _st.rankdata(x)
    rv = rv - rv.mean()
    obs = float(_rhos(rv, unit_idx, sizes, unit_level[None, :], levels)[0])
    out["rho"] = float(_st.spearmanr(x, h)[0])
    n_distinct = distinct_assignments(pd.Series(unit_level, index=unit_ids),
                                      pd.Series(unit_stratum, index=unit_ids))
    out["n_distinct"] = n_distinct
    thr = abs(obs) - 1e-12
    if n_distinct <= exact_limit:
        per = [np.array(list(_multiset_perms(tuple(unit_level[m].tolist()))), dtype=np.int64).reshape(-1, len(m))
               for m in members]
        shape = tuple(len(p) for p in per)
        hit = 0
        for a in range(0, n_distinct, _CHUNK):
            flat = np.arange(a, min(a + _CHUNK, n_distinct))
            sub = np.unravel_index(flat, shape)
            assign = np.empty((flat.size, unit_level.size), dtype=np.int64)
            for m, p, ix in zip(members, per, sub):
                assign[:, m] = p[ix]
            hit += int((np.abs(_rhos(rv, unit_idx, sizes, assign, levels)) >= thr).sum())
        out.update(exact=True, p=hit / n_distinct, p_min=1.0 / n_distinct)
    else:
        rng = np.random.default_rng(seed)
        assign = np.empty((n_perm, unit_level.size), dtype=np.int64)
        for m in members:
            assign[:, m] = rng.permuted(np.tile(unit_level[m], (n_perm, 1)), axis=1)
        hit = 0
        for a in range(0, n_perm, _CHUNK):
            hit += int((np.abs(_rhos(rv, unit_idx, sizes, assign[a:a + _CHUNK], levels)) >= thr).sum())
        out.update(exact=False, p=(1 + hit) / (1 + n_perm), p_min=1.0 / (1 + n_perm))
    return out


def trend_ci(values, hours, flies, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Descriptive interval of the Spearman trend (D2): flies are resampled within their level (``fs.hier_counts``),
    so every replicate keeps every level. Replicate rho is the Spearman rho of the values and hours repeated
    ``C[b]`` times (weighted average ranks, vectorised). It ignores session and date clustering: it is a description
    of the spread over flies, not a test."""
    x = np.asarray(values, dtype=float)
    h = np.asarray(hours)
    fl = np.asarray(flies)
    keep = np.isfinite(x)
    x, h, fl = x[keep], h[keep], fl[keep]
    levels = np.unique(h)
    if levels.size < 2:
        return (np.nan, np.nan)
    C = np.zeros((n_boot, x.size), dtype=np.int64)
    for k, lv in enumerate(levels):
        idx = np.flatnonzero(h == lv)
        C[:, idx] = fs.hier_counts(fl[idx], n_boot=n_boot, seed=seed + k)

    def wranks(codes: np.ndarray) -> np.ndarray:
        """Weighted average rank of each trial under the weights C[b]; ties (equal codes) share their rank."""
        order = np.argsort(codes, kind="stable")
        sc = codes[order]
        starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        gid = np.empty(x.size, dtype=np.int64)
        gid[order] = np.repeat(np.arange(starts.size), np.diff(np.r_[starts, x.size]))
        W = np.add.reduceat(C[:, order], starts, axis=1).astype(float)           # (B, G) weight of each tie group
        rank_g = np.cumsum(W, axis=1) - W + (W + 1.0) / 2.0
        return rank_g[:, gid]

    rv, rh = wranks(x), wranks(np.searchsorted(levels, h))
    w = C.astype(float)
    sw = w.sum(axis=1, keepdims=True)
    rv = rv - (w * rv).sum(axis=1, keepdims=True) / sw
    rh = rh - (w * rh).sum(axis=1, keepdims=True) / sw
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (w * rv * rh).sum(axis=1) / np.sqrt((w * rv ** 2).sum(axis=1) * (w * rh ** 2).sum(axis=1))
    if not np.isfinite(rho).any():
        return (np.nan, np.nan)
    a = 50.0 * (1.0 - level)
    lo, hi = np.nanpercentile(rho, [a, 100.0 - a])
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------- simulation / calibration


def simulate_series(*, beta=0.0, date_sd=1.0, confound=0.0, fly_sd=0.5, n_flies=8, n_trials=7, seed=0) -> pd.DataFrame:
    """The October layout in miniature: dates d1..d6, 3 sessions each, one per level (d1-d3: 1, 6, 12 h; d4-d6:
    18, 24, 30 h). ``value = beta * hours / 30 + date effect + fly effect + N(0, 1)``; date effect
    ``N(0, date_sd) + confound * (date in d4-d6)``; fly effect ``N(0, fly_sd)``."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(1, 7):
        date = f"d{k}"
        dfx = rng.normal(0, date_sd) + (confound if k >= 4 else 0.0)
        for j in range(1, 4):
            hrs = (1, 6, 12, 18, 24, 30)[(3 if k >= 4 else 0) + j - 1]
            unit = f"{date}|s{j}"
            fe = rng.normal(0, fly_sd, n_flies)
            for f in range(n_flies):
                vals = beta * hrs / 30 + dfx + fe[f] + rng.normal(0, 1, n_trials)
                rows.extend((v, hrs, unit, date, f"{unit}|f{f}") for v in vals)
    return pd.DataFrame(rows, columns=["value", "hours", "unit", "date", "fly_id"])


def calibrate(*, n_sims: int, beta=0.0, confound=0.0, date_sd=1.0, n_perm=199, seed=0) -> dict:
    """Rejection rates (p < 0.05) of the date-stratified and the unstratified permutation over simulated series."""
    rej = {"strat": 0, "unstrat": 0}
    for s in range(n_sims):
        d = simulate_series(beta=beta, date_sd=date_sd, confound=confound, seed=seed + s)
        a = stratified_trend_test(d["value"], d["hours"], d["unit"], d["date"], n_perm=n_perm, seed=seed + s)
        b = stratified_trend_test(d["value"], d["hours"], d["unit"], None, n_perm=n_perm, seed=seed + s)
        rej["strat"] += a["p"] < 0.05
        rej["unstrat"] += b["p"] < 0.05
    return dict(beta=beta, confound=confound, date_sd=date_sd, n_sims=n_sims, n_perm=n_perm,
                reject_stratified=rej["strat"] / n_sims, reject_unstratified=rej["unstrat"] / n_sims)
