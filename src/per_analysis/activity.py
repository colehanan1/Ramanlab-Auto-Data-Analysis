"""Parts D and E: resting proboscis position and pre-odor activity.

Per trial, in the pre-odor window ``[0, odor_on)`` minus any light period inside it:

* **rest** = the most common level (``tucks._mode``) of the 0.25 s median-smoothed eye->tip
  distance (px, and eye units = px / the fly's eye size), and the same for the production PER
  value (``tuck_data.per_signal``). The mode, not the mean, so a PER filling part of the window
  does not move it.
* **activity** = path length per second of the smoothed distance (px/s, eu/s); extensions per
  minute (above rest by >= ``ext_eu`` for >= ``ext_min_s``, starting inside the window); clear
  tucks per minute (``detect_clear_tucks`` events with ``tuck`` True starting inside the window).
* **abdomen** (where a geometry table exists): curls per minute (bend above the window's
  median bend by >= ``curl_rise_deg`` for >= ``curl_min_s``, the abdomen pipeline's curl) and the
  5-95 % range of the abdomen angle. NaN when there is no table; never raises.

Proboscis data = production fbpipe tracking only; the abdomen model is used for the abdomen
(and, in ``tuck_data.eye_scale``, as an eye-size ruler) only.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from per_analysis.tucks import ClearParams, _merged_runs, _mode, detect_clear_tucks

SMOOTH_S = 0.25
EXT_EU = 0.10
EXT_MIN_S = 0.2
EXT_MERGE_S = 0.25
MAX_NAN_FRAC = 0.20
CURL_RISE_DEG = 10.0       # mounting.curl_rise_deg (abdomen overlay); load_curl_params reads it
CURL_MIN_S = 0.3           # mounting.curl_min_s
ABD_MIN_TRACKED = 0.5      # abdomen: at least this share of window frames tracked
SLOT_TOL_PX = 25.0         # geometry fly N <-> fbpipe fly N: median eye positions within this
PHASE_ORDER = {"pretest": 0, "training": 1, "testing": 2}

PROBOSCIS_MEASURES = ["rest_px", "rest_eu", "rest_per_px", "rest_per_eu",
                      "path_px_per_s", "path_eu_per_s", "ext_per_min", "tuck_per_min"]
ABDOMEN_MEASURES = ["curls_per_min", "angle_range_5_95"]


# ---------------------------------------------------------------- windows ----
def _fin(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def pre_intervals(odor_on_s: float, light_on_s: float = np.nan, light_off_s: float = np.nan,
                  start_s: float = 0.0) -> list[tuple[float, float]]:
    """``[start, odor_on)`` minus ``[light_on, light_off)`` where the light falls inside it.
    An unknown light end cuts the window at light on (nothing lit is ever kept)."""
    on = float(odor_on_s)
    if not _fin(light_on_s) or float(light_on_s) >= on:
        return [(start_s, on)]
    lo = max(start_s, float(light_on_s))
    hi = min(on, float(light_off_s)) if _fin(light_off_s) else on
    out = [(start_s, lo)] if lo > start_s else []
    if hi < on:
        out.append((hi, on))
    return out


def _window_mask(n: int, fps: float, intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in intervals:
        i, j = int(min(max(round(a * fps), 0), n)), int(min(max(round(b * fps), 0), n))
        m[i:j] = True
    return m


def _time_mask(t: np.ndarray, intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for a, b in intervals:
        m |= (t >= a) & (t < b)
    return m


def _smooth(x: np.ndarray, fps: float, s: float = SMOOTH_S) -> np.ndarray:
    k = max(1, int(round(s * fps))) | 1
    return pd.Series(np.asarray(x, float)).rolling(k, center=True, min_periods=1).median().to_numpy()


def _path_rate(sm: np.ndarray, mask: np.ndarray, fps: float) -> float:
    """Sum of |frame-to-frame change| over consecutive window frames, per second of window."""
    both = mask[1:] & mask[:-1]
    d = np.abs(np.diff(sm))[both]
    dur = mask.sum() / fps
    return float(np.nansum(d) / dur) if dur > 0 else float("nan")


def _onsets_in(cond: np.ndarray, mask: np.ndarray, min_frames: int, merge_frames: int) -> int:
    """Runs of ``cond`` (gaps < ``merge_frames`` merged) lasting >= ``min_frames`` whose first
    frame lies in ``mask`` (a run already under way at frame 0 has no onset)."""
    return sum(1 for a, b in _merged_runs(cond, merge_frames)
               if (b - a) >= min_frames and a > 0 and mask[a])


# ------------------------------------------------------------ per trial ----
def trial_activity(dist_px: np.ndarray, per: np.ndarray, fps: float, intervals: Sequence[tuple[float, float]],
                   eye_px: float, *, odor_on_s: float, params: ClearParams | None = None,
                   ext_eu: float = EXT_EU, ext_min_s: float = EXT_MIN_S,
                   max_nan_frac: float = MAX_NAN_FRAC) -> dict:
    """Rest and activity of one trial's pre-odor window (see the module docstring)."""
    dist = np.asarray(dist_px, float)
    n = len(dist)
    mask = _window_mask(n, fps, intervals)
    nwin = int(mask.sum())
    out = dict(window_s=nwin / fps, nan_frac=float(np.isnan(dist[mask]).mean()) if nwin else 1.0,
               insufficient=True, **{m: np.nan for m in PROBOSCIS_MEASURES}, n_tucks_pre=np.nan, n_ext_pre=np.nan)
    if nwin == 0 or out["nan_frac"] > max_nan_frac or not (eye_px > 0):
        return out
    sm, sp = _smooth(dist, fps), _smooth(per, fps)
    rest, rest_per = _mode(sm[mask]), _mode(sp[mask])
    ext = _onsets_in(sm > rest + ext_eu * eye_px, mask, max(1, int(round(ext_min_s * fps))),
                     max(1, int(round(EXT_MERGE_S * fps))))
    ev = detect_clear_tucks(np.asarray(per, float), dist, fps, odor_on_s, eye_px, params or ClearParams())
    tk = 0
    if len(ev):
        on = (ev.loc[ev["tuck"], "onset_s"].to_numpy(float) * fps).round().astype(int)
        tk = int(sum(mask[i] for i in on if 0 <= i < n))
    minutes = nwin / fps / 60.0
    path = _path_rate(sm, mask, fps)
    out.update(insufficient=False, rest_px=rest, rest_eu=rest / eye_px, rest_per_px=rest_per,
               rest_per_eu=rest_per / eye_px, path_px_per_s=path, path_eu_per_s=path / eye_px,
               ext_per_min=ext / minutes, tuck_per_min=tk / minutes, n_tucks_pre=tk, n_ext_pre=ext)
    return out


# -------------------------------------------------------------- abdomen ----
def load_curl_params(path: Path | None = None) -> tuple[float, float]:
    """``mounting.curl_rise_deg`` / ``curl_min_s`` from an abdomen overlay YAML; defaults otherwise."""
    if path is None or not Path(path).exists():
        return CURL_RISE_DEG, CURL_MIN_S
    import yaml
    m = (yaml.safe_load(Path(path).read_text()) or {}).get("mounting") or {}
    return float(m.get("curl_rise_deg", CURL_RISE_DEG)), float(m.get("curl_min_s", CURL_MIN_S))


def geometry_path(distances_path, dataset: str, batch: str, fly_number, root: Path) -> Path | None:
    """``<root>/<dataset>/<batch>/geometry/<trial>/<trial>_fly{N}_geometry.parquet`` (the trial
    folder is the production one's name), or None when it does not exist."""
    if distances_path is None or (isinstance(distances_path, float) and np.isnan(distances_path)):
        return None
    trial = Path(distances_path).parent.name
    p = Path(root) / dataset / batch / "geometry" / trial / f"{trial}_fly{fly_number}_geometry.parquet"
    return p if p.exists() else None


ABD_NAN = dict(curls_per_min=np.nan, angle_range_5_95=np.nan, abd_tracked_frac=np.nan,
               abd_rest_bend_deg=np.nan, abd_slot_ok=None, has_geometry=False)


def abdomen_activity(geometry_path, intervals: Sequence[tuple[float, float]], *, eye_xy=None,
                     rise_deg: float = CURL_RISE_DEG, min_s: float = CURL_MIN_S,
                     min_tracked: float = ABD_MIN_TRACKED, slot_tol_px: float = SLOT_TOL_PX) -> dict:
    """Curls per minute and the 5-95 % abdomen-angle range in the window; NaN (never an error)
    when the table is missing or unreadable, when too few frames are tracked, or when the
    geometry slot's eye is not the production fly's (> ``slot_tol_px``). Frames whose abdomen
    is a neighbour's (the pipeline blanks ``abdomen_angle_pct`` there) are dropped."""
    out = dict(ABD_NAN)
    if geometry_path is None or not Path(geometry_path).exists():
        return out
    try:
        import pyarrow.parquet as pq
        have = set(pq.read_schema(geometry_path).names)
        cols = [c for c in ("timestamp", "abdomen_bend_deg", "abdomen_angle_deg", "abdomen_angle_pct",
                            "eye_x", "eye_y") if c in have]
        g = pd.read_parquet(geometry_path, columns=cols)
    except Exception:  # noqa: BLE001 - a broken table is "no abdomen data", not a crash
        return out
    if not {"timestamp", "abdomen_bend_deg", "abdomen_angle_deg"} <= set(g.columns) or not len(g):
        return out
    out["has_geometry"] = True
    if eye_xy is not None and {"eye_x", "eye_y"} <= set(g.columns) and all(_fin(v) for v in eye_xy):
        gx, gy = float(np.nanmedian(g["eye_x"])), float(np.nanmedian(g["eye_y"]))
        out["abd_slot_ok"] = bool(math.hypot(gx - eye_xy[0], gy - eye_xy[1]) <= slot_tol_px)
        if not out["abd_slot_ok"]:
            return out
    t = g["timestamp"].to_numpy(float)
    bend = g["abdomen_bend_deg"].to_numpy(float).copy()
    ang = g["abdomen_angle_deg"].to_numpy(float).copy()
    if "abdomen_angle_pct" in g:
        foreign = np.isfinite(ang) & ~np.isfinite(g["abdomen_angle_pct"].to_numpy(float))
        bend[foreign], ang[foreign] = np.nan, np.nan
    mask = _time_mask(t, intervals)
    if not mask.any():
        return out
    fps = 1.0 / float(np.nanmedian(np.diff(t))) if len(t) > 1 else np.nan
    tracked = float(np.isfinite(bend[mask]).mean())
    out["abd_tracked_frac"] = tracked
    if tracked < min_tracked or not np.isfinite(fps):
        return out
    rest = float(np.nanmedian(bend[mask]))
    above = np.where(np.isfinite(bend), bend > rest + rise_deg, False)
    curls = _onsets_in(above, mask, max(1, int(round(min_s * fps))), 1)
    a = ang[mask][np.isfinite(ang[mask])]
    minutes = mask.sum() / fps / 60.0
    out.update(curls_per_min=curls / minutes, angle_range_5_95=float(np.percentile(a, 95) - np.percentile(a, 5)),
               abd_rest_bend_deg=rest)
    return out


# ------------------------------------------------------------- the table ----
def first_trial_flags(idx: pd.DataFrame) -> pd.Series:
    """True on each fly's earliest trial of the session: pretest < training < testing, then
    trial number."""
    rank = idx["phase"].map(PHASE_ORDER).fillna(9).astype(float) * 1e4 + idx["trial_num"].astype(float)
    first = rank.groupby(idx["fly_id"]).transform("min")
    return (rank == first).astype(bool)


def _one_trial(row: dict, params: ClearParams, abd_root: Path | None, curl: tuple[float, float]) -> dict:
    from per_analysis import tuck_data as td
    base = dict(nan_frac=np.nan, window_s=np.nan, insufficient=True, **{m: np.nan for m in PROBOSCIS_MEASURES},
                **ABD_NAN, no_data=True)
    path = row.get("distances_path")
    if path is None or (isinstance(path, float) and np.isnan(path)) or not _fin(row.get("odor_on_s")):
        return base
    d = td.read_signals(path)
    intervals = pre_intervals(row["odor_on_s"], row.get("light_on_s", np.nan), row.get("light_off_s", np.nan))
    out = dict(base, no_data=False)
    out.update(trial_activity(d["distance_0_1"].to_numpy(float), td.per_signal(d), float(row["fps"]), intervals,
                              float(row["eye_px"]), odor_on_s=float(row["odor_on_s"]), params=params))
    if abd_root is not None:
        eye_xy = (float(np.nanmedian(d["x_class0"])), float(np.nanmedian(d["y_class0"])))
        gp = geometry_path(path, row["dataset"], row["batch"], row["fly_number"], abd_root)
        out.update(abdomen_activity(gp, intervals, eye_xy=eye_xy, rise_deg=curl[0], min_s=curl[1]))
    return out


def activity_table(index: pd.DataFrame, eye_table: pd.DataFrame, params: ClearParams | None = None, *,
                   abd_root: Path | None = None, curl: tuple[float, float] = (CURL_RISE_DEG, CURL_MIN_S),
                   workers: int = 8) -> pd.DataFrame:
    """One row per trial of ``index`` (``tuck_data.trial_index`` columns) with the rest, activity
    and abdomen measures, ``eye_px`` and the ``first_trial`` flag."""
    from per_analysis import tuck_data as td
    params = params or ClearParams()
    idx = index.copy()
    idx["eye_px"] = [td.eye_scale(eye_table, d, b, f) for d, b, f in zip(idx["dataset"], idx["batch"], idx["fly_number"])]
    idx["first_trial"] = first_trial_flags(idx)
    rows = idx.to_dict("records")
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_one_trial, rows, [params] * len(rows), [abd_root] * len(rows),
                              [curl] * len(rows), chunksize=16))
    else:
        res = [_one_trial(r, params, abd_root, curl) for r in rows]
    return pd.concat([idx.reset_index(drop=True), pd.DataFrame(res)], axis=1)


# ---------------------------------------------------------------- stats ----
def per_fly_values(trials: pd.DataFrame, measures: Sequence[str], *, view: str = "all",
                   fly_col: str = "fly_id", carry: Sequence[str] = ()) -> pd.DataFrame:
    """One row per fly: the MEDIAN over its trials of each measure (``view="all"``: the
    ``odor_set`` trials; ``"first"``: its first trial only), ``n_trials`` (trials with a value
    of the first measure) and the fly-level ``carry`` columns (``group`` etc. when present)."""
    if view == "first":
        t = trials[trials["first_trial"].astype(bool)]
    elif view == "all":
        t = trials[trials["odor_set"].astype(bool)] if "odor_set" in trials else trials
    else:
        raise ValueError(view)
    carry = [c for c in dict.fromkeys([*carry, "group", "starved", "arm", "dataset", "batch", "rig",
                                       "start_hour", "tod_bin"]) if c in t.columns and c != fly_col]
    g = t.groupby(fly_col, sort=True)
    out = g[list(measures)].median()
    out["n_trials"] = g[measures[0]].count()
    if carry:
        out = out.join(g[carry].first())
    return out.reset_index()


def perm_test(a: Sequence[float], b: Sequence[float], *, n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided permutation p for the difference in medians (labels shuffled across flies)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    obs = abs(np.median(a) - np.median(b))
    pool = np.r_[a, b]
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        hits += abs(np.median(pool[:len(a)]) - np.median(pool[len(a):])) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def perm_test_strata(a: Sequence[float], b: Sequence[float], sa: Sequence, sb: Sequence, *,
                     n_perm: int = 10000, seed: int = 0) -> float:
    """``perm_test`` with labels shuffled only within each stratum (``sa`` / ``sb`` = the stratum
    of each value of ``a`` / ``b``, e.g. the source pair of a pooled cohort)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    sa, sb = np.asarray(sa, object), np.asarray(sb, object)
    ka, kb = np.isfinite(a), np.isfinite(b)
    a, b, sa, sb = a[ka], b[kb], sa[ka], sb[kb]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    vals, strata, isa = np.r_[a, b], np.r_[sa, sb], np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
    blocks = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    obs = abs(np.median(a) - np.median(b))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        m = isa.copy()
        for bl in blocks:
            m[bl] = rng.permutation(isa[bl])
        hits += abs(np.median(vals[m]) - np.median(vals[~m])) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def compare_groups(per_fly: pd.DataFrame, col: str, a, b, measures: Sequence[str], *,
                   n_perm: int = 10000, seed: int = 0, min_n: int = 2, strata: str | None = None) -> pd.DataFrame:
    """Per-fly values of group ``a`` vs ``b``: n, medians, IQRs, Mann-Whitney and permutation
    (median difference) p, both Holm-adjusted across ``measures``. No test (NaN p) when either
    group has fewer than ``min_n`` flies with a value. ``strata`` (a column): permute labels only
    within each stratum (pooled cohorts: the source pair)."""
    from scipy.stats import mannwhitneyu
    from per_analysis.stats import holm
    rows = []
    for m in measures:
        xa, yb = per_fly.loc[per_fly[col] == a, [m] + ([strata] if strata else [])].dropna(subset=[m]), \
            per_fly.loc[per_fly[col] == b, [m] + ([strata] if strata else [])].dropna(subset=[m])
        x, y = xa[m].to_numpy(float), yb[m].to_numpy(float)
        ok = len(x) >= max(2, min_n) and len(y) >= max(2, min_n)
        p_mw = float(mannwhitneyu(x, y, alternative="two-sided").pvalue) if ok else np.nan
        q = lambda v, k: float(np.percentile(v, k)) if len(v) else np.nan  # noqa: E731
        rows.append(dict(measure=m, group_a=a, group_b=b, n_a=len(x), n_b=len(y),
                         median_a=q(x, 50), q25_a=q(x, 25), q75_a=q(x, 75),
                         median_b=q(y, 50), q25_b=q(y, 25), q75_b=q(y, 75),
                         diff_median=q(x, 50) - q(y, 50), p_mw=p_mw,
                         p_perm=(np.nan if not ok else
                                 perm_test_strata(x, y, xa[strata], yb[strata], n_perm=n_perm, seed=seed) if strata
                                 else perm_test(x, y, n_perm=n_perm, seed=seed))))
    out = pd.DataFrame(rows)
    out["p_mw_holm"] = holm(out["p_mw"].to_numpy(float))
    out["p_perm_holm"] = holm(out["p_perm"].to_numpy(float))
    return out


def hour_bin(h: float, width: int = 2) -> str:
    """2 h start-hour bin label ('10-12'); '' for a missing hour."""
    if not _fin(h):
        return ""
    lo = int(float(h) // width * width)
    return f"{lo}-{lo + width}"


def pre_post_diffs(trials: pd.DataFrame, measure: str, *, block_col: str = "block",
                   a: str = "pre", b: str = "post", fly_col: str = "fly_id") -> pd.DataFrame:
    """One row per fly with a finite ``measure`` in both blocks: the fly's mean over its ``a``
    trials (``pre``), over its ``b`` trials (``post``), ``diff`` = post - pre, and the trial
    counts. The per-fly difference is the unit of the paired sign-flip test."""
    t = trials[[fly_col, block_col, measure]].dropna(subset=[measure])
    g = t[t[block_col].isin([a, b])].groupby([fly_col, block_col])[measure].agg(["mean", "count"]).unstack(block_col)
    if g.empty or a not in g["mean"] or b not in g["mean"]:
        return pd.DataFrame(columns=[fly_col, "pre", "post", "diff", "n_pre", "n_post"])
    out = pd.DataFrame({"pre": g["mean"][a], "post": g["mean"][b],
                        "n_pre": g["count"][a], "n_post": g["count"][b]}).dropna(subset=["pre", "post"])
    out["diff"] = out["post"] - out["pre"]
    out[["n_pre", "n_post"]] = out[["n_pre", "n_post"]].astype(int)
    return out.reset_index()[[fly_col, "pre", "post", "diff", "n_pre", "n_post"]]
