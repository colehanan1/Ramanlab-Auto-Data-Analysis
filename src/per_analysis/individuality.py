"""O (fly individuality within a session): per-trial measures and analysis sets.

Within-session consistency, not lifetime personality. Reads only the branch-0 data layer
(``coupling_data``); the Sensitivity sets always come from its D1 selector.
"""
from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import coupling_data as cd
from . import fly_stats
from . import individuality_stats as st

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
    "pre_abd_speed": "Abdomen speed before the odor (mean, deg/s)",
    "pre_tip_sd": "Abdomen tip distance variability before the odor (SD, eye widths)",
    "rest_per_eu": "Resting proboscis extension before the odor (eye units)",
    "evoked_abd_change": "Abdomen speed change in the first 10 s of odor (deg/s)",
    "responded": "Responded to the odor (yes/no)",
    "tuck_onset": "Proboscis tuck at odor onset (yes/no)",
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


def cohort_label(cohort: str, trials: pd.DataFrame | None = None) -> str:
    """Branch 0's month-free label; with ``trials`` (the table shown) the test dates come from the data
    via ``cd.date_range_text``, never from typed text.  A cohort absent from ``trials`` gets no dates."""
    c = cd.COHORTS[cohort]
    lab = c.label
    if trials is not None and (trials["cohort"] == cohort).any():
        lab += f" ({cd.date_range_text(trials, cohort)})"
    return lab if "glue" in lab else f"{lab} · {c.glue} glue"


def is_contrast(set_name: str) -> bool:
    return set_name.startswith("contrast:")


def set_label(set_name: str, trials: pd.DataFrame | None = None) -> str:
    if is_contrast(set_name):
        _, s, which, side = set_name.split(":")
        if side == "starved":
            return f"{cohort_label(s, trials)} — trained + control, shared odors"
        if side == "control":
            return f"{cohort_label(s, trials)} — control only, shared odors"
        return f"{set_label('sensitivity:' + which, trials)}, shared odors"
    if set_name.startswith("sensitivity:"):
        which = set_name.split(":", 1)[1]
        return f"{cd.SENSITIVITY_SET_LABELS[which]} — {cohort_label('sensitivity', trials)}"
    return cohort_label(set_name, trials)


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


# --------------------------------------------------------------------------- Task 5: cells and tables
REPEATABILITY_COLUMNS = (
    "set", "set_label", "cohort", "measure", "kind", "stat", "estimate", "ci_lo", "ci_hi", "unadj", "unadj_lo",
    "unadj_hi", "v_fly", "v_batch", "v_resid", "disp_ratio", "disp_null_median", "null_median", "null_q95",
    "p_perm", "family", "p_holm", "n_trials", "n_flies", "n_batches", "n_events", "powered", "n_boot", "n_perm",
    "note")
_NUMERIC_CELL_KEYS = ("estimate", "ci_lo", "ci_hi", "boot", "unadj", "unadj_lo", "unadj_hi", "v_fly", "v_batch",
                      "v_resid", "disp_ratio", "disp_null_median", "null_median", "null_q95", "p_perm", "cat_lo",
                      "cat_hi")
FAMILY_3OCT = "3oct_exploratory"


def _blank_cell(measure: str, e: pd.DataFrame, *, powered: bool, note: str, n_boot: int, n_perm: int) -> dict:
    binary = measure in BINARY
    cell = {k: np.nan for k in _NUMERIC_CELL_KEYS}
    cell.update(boot=[], cat_lo=[], cat_hi=[], measure=measure, kind="binary" if binary else "continuous",
                stat="ICC1" if binary else "R_adj", n_trials=int(len(e)), n_flies=int(e["fly_id"].nunique()),
                n_batches=int(e["batch_id"].nunique()),
                n_events=int(e[measure].astype(float).sum()) if binary else np.nan,
                powered=bool(powered), n_boot=int(n_boot), n_perm=int(n_perm), note=note)
    return cell


def repeatability_cell(df: pd.DataFrame, measure: str, *, n_boot: int = 1000, n_perm: int = 999,
                       seed: int = 0) -> dict:
    """One (set, measure) cell: estimate, whole-fly bootstrap CI, permutation null.  Never raises on a
    degenerate cell: too small gives ``powered=False``; constant values give a NaN row."""
    e = eligible(df, measure).reset_index(drop=True)
    if not is_powered(df, measure):
        return _blank_cell(measure, e, powered=False, note="underpowered", n_boot=0, n_perm=0)
    y = e[measure].astype(float).to_numpy()
    cell = _blank_cell(measure, e, powered=True, note="", n_boot=n_boot, n_perm=n_perm)
    if np.ptp(y) == 0:
        cell.update(note="no variance", n_boot=0, n_perm=0)
        return cell
    codes = st.design_codes(e)
    if measure in BINARY:
        r = st.binary_repeatability(y, codes["fly"], strata=codes["strata"], boot_stratum=codes["boot"],
                                    n_boot=n_boot, n_perm=n_perm, seed=seed)
        cell.update(estimate=r["ICC1"], disp_ratio=r["disp_ratio"], disp_null_median=r["disp_null_median"])
    else:
        r = st.repeatability(y, st.design_matrix(e, ADJUST), codes["fly"], codes["batch"], strata=codes["strata"],
                             boot_stratum=codes["boot"], n_boot=n_boot, n_perm=n_perm, seed=seed)
        un = st.repeatability(y, np.ones((len(y), 1)), codes["fly"], None, strata=codes["strata"],
                              boot_stratum=codes["boot"], n_boot=n_boot, n_perm=0, seed=seed + 1)
        cell.update(estimate=r["R"], v_fly=r["v_fly"], v_batch=r["v_batch"], v_resid=r["v_resid"],
                    unadj=un["R"], unadj_lo=un["ci_lo"], unadj_hi=un["ci_hi"],
                    cat_lo=list(r["cat_lo"]), cat_hi=list(r["cat_hi"]))
    cell.update(ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], boot=list(r["boot"]), null_median=r["null_median"],
                null_q95=r["null_q95"], p_perm=r["p_perm"])
    if not np.isfinite(cell["estimate"]):
        cell["note"] = "no estimate"
    return cell


def _cohort_of(set_name: str) -> str:
    return "sensitivity" if set_name.startswith("sensitivity:") else set_name


def assemble_repeatability(cells: Sequence[dict], per_cohort_sets: Sequence[str]) -> pd.DataFrame:
    """One table of the own-set cells with Holm-adjusted p within each family.

    Families: ``primary`` (PRIMARY measure over every own set except 3Oct July; the three Sensitivity sets
    are one family, D1), ``exploratory`` (every other cell outside 3Oct July) and ``3oct_exploratory`` (all of
    3Oct July: its real data arrive later and its batches are nested in group, so it never joins a primary
    family; launch ruling R5).  Each family has its own Holm."""
    by_key = {(c["set"], c["measure"]): c for c in cells if c["set"] in set(per_cohort_sets)}
    rows = []
    for s in per_cohort_sets:
        for m in CONTINUOUS + BINARY:
            c = by_key.get((s, m))
            if c is None:
                continue
            row = {k: c.get(k, np.nan) for k in REPEATABILITY_COLUMNS}
            fam = FAMILY_3OCT if s == "3oct_july" else ("primary" if m == PRIMARY else "exploratory")
            row.update(set=s, set_label=set_label(s), cohort=_cohort_of(s), measure=m, family=fam)
            rows.append(row)
    out = pd.DataFrame(rows, columns=list(REPEATABILITY_COLUMNS))
    out["p_holm"] = np.nan
    for fam, idx in out.groupby("family").groups.items():
        out.loc[idx, "p_holm"] = fly_stats.holm(out.loc[idx, "p_perm"].astype(float).to_numpy())
    return out


def starved_vs_unstarved(cells: Mapping[tuple, dict], pairs: Sequence[dict],
                         measures: Sequence[str] = CONTINUOUS + BINARY) -> pd.DataFrame:
    """Delta R (or delta ICC1) = starved - unstarved, per measure and pair.  The two sides are fitted and
    bootstrapped independently, so the delta CI pairs the replicates by index.  Each side carries all three
    REML variance components (fly, batch, within-fly residual; R_adj = v_fly / (v_fly + v_batch + v_resid)),
    so a reader can name the component that drives delta R; ICC1 rows leave them blank."""
    cohort_rank = {c: i for i, c in enumerate(cd.COHORTS)}
    which_rank = {w: i for i, w in enumerate(cd.SENSITIVITY_SETS)}
    label_rank = {"trained + control": 0, "control only": 1}
    cols = ["measure", "stat", "cohort", "sens_set", "sens_set_label", "starved_set", "starved_label",
            "unstarved_set", "estimate_starved", "estimate_unstarved", "delta", "ci_lo", "ci_hi",
            "v_fly_starved", "v_fly_unstarved", "v_batch_starved", "v_batch_unstarved", "v_resid_starved",
            "v_resid_unstarved", "n_trials_starved", "n_flies_starved", "n_trials_unstarved", "n_flies_unstarved",
            "n_events_starved", "n_events_unstarved", "shared_odors", "note"]
    ordered = sorted(pairs, key=lambda p: (cohort_rank.get(p["cohort"], 99), which_rank.get(p["which"], 99),
                                           label_rank.get(p["starved_label"], 99)))
    rows = []
    for m in measures:
        for p in ordered:
            a, b = cells.get((p["starved"], m)), cells.get((p["unstarved"], m))
            g = lambda c, k: np.nan if c is None else c.get(k, np.nan)      # noqa: E731
            row = dict(measure=m, stat=(a or b or {}).get("stat", np.nan), cohort=p["cohort"], sens_set=p["which"],
                       sens_set_label=cd.SENSITIVITY_SET_LABELS[p["which"]], starved_set=p["starved"],
                       starved_label=p["starved_label"], unstarved_set=p["unstarved"],
                       estimate_starved=g(a, "estimate"), estimate_unstarved=g(b, "estimate"), delta=np.nan,
                       ci_lo=np.nan, ci_hi=np.nan, v_fly_starved=g(a, "v_fly"), v_fly_unstarved=g(b, "v_fly"),
                       v_batch_starved=g(a, "v_batch"), v_batch_unstarved=g(b, "v_batch"),
                       v_resid_starved=g(a, "v_resid"), v_resid_unstarved=g(b, "v_resid"),
                       n_trials_starved=g(a, "n_trials"), n_flies_starved=g(a, "n_flies"),
                       n_trials_unstarved=g(b, "n_trials"), n_flies_unstarved=g(b, "n_flies"),
                       n_events_starved=g(a, "n_events"), n_events_unstarved=g(b, "n_events"),
                       shared_odors=";".join(p["shared_odors"]), note="")
            if not (a and b and a.get("powered") and b.get("powered")):
                row.update(note="underpowered", estimate_starved=np.nan, estimate_unstarved=np.nan)
            elif np.isfinite(row["estimate_starved"]) and np.isfinite(row["estimate_unstarved"]):
                row["delta"] = float(row["estimate_starved"] - row["estimate_unstarved"])
                k = min(len(a["boot"]), len(b["boot"]))
                if k:
                    d = np.asarray(a["boot"][:k], float) - np.asarray(b["boot"][:k], float)
                    if np.isfinite(d).any():
                        row["ci_lo"], row["ci_hi"] = (float(v) for v in np.nanpercentile(d, [2.5, 97.5]))
            else:
                row["note"] = "no estimate"
            rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def cohort_means(sets: Mapping[str, pd.DataFrame], measures: Sequence[str] = CONTINUOUS + BINARY) -> pd.DataFrame:
    """Trial means (sum over all trials / N, never a mean of fly means).  Contrast sets get one row per shared
    odor then ``pooled``; own sets only ``pooled``."""
    cols = ["set", "set_label", "measure", "odor", "n_trials", "n_flies", "mean", "ci_lo", "ci_hi", "powered", "note"]
    rows = []
    for name, df in sets.items():
        for m in measures:
            d = df[np.isfinite(df[m].astype(float))]
            groups = [(o, g) for o, g in d.groupby("odor", sort=True)] if is_contrast(name) else []
            for odor, g in groups + [("pooled", d)]:
                ok = mean_powered(g, m)
                row = dict(set=name, set_label=set_label(name), measure=m, odor=odor, n_trials=int(len(g)),
                           n_flies=int(g["fly_id"].nunique()), mean=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                           powered=bool(ok), note="underpowered")
                if ok:
                    v = g[m].astype(float).to_numpy()
                    lo, hi = fly_stats.hier_ci(v, g["fly_id"].to_numpy())
                    row.update(mean=float(v.sum() / len(v)), ci_lo=float(lo), ci_hi=float(hi), note="")
                rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def counts_table(sets: Mapping[str, pd.DataFrame], measures: Sequence[str] = CONTINUOUS + BINARY) -> pd.DataFrame:
    cols = ["set", "set_label", "measure", "n_trials_all", "n_flies_all", "n_trials_used", "n_flies_used",
            "n_flies_dropped", "n_batches", "n_events", "powered"]
    rows = []
    for name, df in sets.items():
        for m in measures:
            d = df[np.isfinite(df[m].astype(float))]
            e = eligible(df, m)
            rows.append(dict(set=name, set_label=set_label(name), measure=m, n_trials_all=int(len(d)),
                             n_flies_all=int(d["fly_id"].nunique()), n_trials_used=int(len(e)),
                             n_flies_used=int(e["fly_id"].nunique()),
                             n_flies_dropped=int(d["fly_id"].nunique() - e["fly_id"].nunique()),
                             n_batches=int(e["batch_id"].nunique()),
                             n_events=int(e[m].astype(float).sum()) if m in BINARY else np.nan,
                             powered=bool(is_powered(df, m))))
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- Task 6: split-half and cross-trait
SPLIT_HALF_COLUMNS = ("set", "set_label", "measure", "n_flies", "n_trials", "rho", "rho_sb", "ci_lo", "ci_hi",
                      "powered")
CROSS_TRAIT_COLUMNS = ("set", "set_label", "trait_a", "trait_b", "n_flies", "n_trials", "rho_ab", "rho_ba", "rho",
                       "ci_lo", "ci_hi", "p_perm", "p_holm", "powered")


def half_means(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Per fly mean of ``value`` on odd and on even ``trial_pos``; flies with < 2 finite values in a half drop."""
    d = df[np.isfinite(df[value].astype(float))]
    odd = (d["trial_pos"].astype(int) % 2 == 1)
    cols = ["batch_id", "dataset", "odd", "even", "n_odd", "n_even"]
    rows = {}
    for fly, g in d.groupby("fly_id", sort=True):
        o = g[value].astype(float)[odd.loc[g.index]]
        e = g[value].astype(float)[~odd.loc[g.index]]
        if len(o) >= 2 and len(e) >= 2:
            rows[fly] = (g["batch_id"].iloc[0], g["dataset"].iloc[0], float(o.mean()), float(e.mean()), len(o), len(e))
    out = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    out.index.name = "fly_id"
    return out.astype({"n_odd": int, "n_even": int}) if len(out) else out


def _centre(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    n = np.bincount(g)
    return x - (np.bincount(g, weights=x) / n)[g]


def _rank(x: np.ndarray) -> np.ndarray:
    return sps.rankdata(x)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two already-ranked vectors (= Spearman rho); NaN when either is constant."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _corr(_rank(a), _rank(b))


def _batch_pairs(h: pd.DataFrame) -> pd.DataFrame:
    """Keep batches with >= 2 flies and add integer ``bcode``."""
    n = h.groupby("batch_id")["odd"].transform("size")
    h = h[n >= 2].copy()
    h["bcode"] = pd.factorize(h["batch_id"])[0]
    return h


def _boot_cis(cols: list[np.ndarray], bcode: np.ndarray, stat, n_boot: int, seed: int):
    """Whole-batch bootstrap of a batch-centred statistic.  Each drawn batch brings all its flies and every drawn
    copy is its own centring group.  Returns ``(lo, hi, boot_pairs)``."""
    if n_boot <= 0:
        return float("nan"), float("nan"), []
    rng = np.random.default_rng([seed, 0])
    vals, pairs = [], []
    zeros = np.zeros(len(bcode), int)
    for _ in range(n_boot):
        rows, group, _ = st.boot_rows(bcode, None, zeros, rng)
        vals.append(stat([_centre(c[rows], group) for c in cols]))
        pairs.append(int(len(rows)))
    v = np.asarray(vals, float)
    if not np.isfinite(v).any():
        return float("nan"), float("nan"), pairs
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)), pairs


def split_half(df: pd.DataFrame, value: str, *, n_boot: int = 1000, seed: int = 0) -> dict:
    """Batch-centred odd/even split-half reliability of a per-fly mean (Spearman, then Spearman-Brown)."""
    h = half_means(df, value)
    if len(h):
        h = _batch_pairs(h)
    n_flies = int(len(h))
    n_trials = int((h["n_odd"] + h["n_even"]).sum()) if n_flies else 0
    out = dict(n_flies=n_flies, n_trials=n_trials, rho=np.nan, rho_sb=np.nan, ci_lo=np.nan, ci_hi=np.nan,
               powered=bool(n_flies >= MIN_FLIES and n_trials >= MIN_TRIALS), boot_pairs=[])
    if not out["powered"]:
        return out
    b = h["bcode"].to_numpy()
    odd, even = _centre(h["odd"].to_numpy(float), b), _centre(h["even"].to_numpy(float), b)
    rho = _spearman(odd, even)
    out["rho"] = rho
    out["rho_sb"] = st.spearman_brown(rho) if np.isfinite(rho) else float("nan")
    stat = lambda c: st.spearman_brown(_spearman(c[0], c[1]))      # noqa: E731
    out["ci_lo"], out["ci_hi"], out["boot_pairs"] = _boot_cis([h["odd"].to_numpy(float), h["even"].to_numpy(float)],
                                                              b, stat, n_boot, seed)
    return out


def cross_trait(df: pd.DataFrame, a: str, b: str, *, n_boot: int = 1000, n_perm: int = 999, seed: int = 0) -> dict:
    """Does a fly's trait ``a`` (one half of its trials) predict its trait ``b`` on the other half?  Batch-centred;
    a and b always come from different trials, so same-trial coupling cannot enter."""
    ha, hb = half_means(df, a), half_means(df, b)
    j = ha[["batch_id", "odd", "even", "n_odd", "n_even"]].join(
        hb[["odd", "even"]].rename(columns={"odd": "b_odd", "even": "b_even"}), how="inner")
    j = j.rename(columns={"odd": "a_odd", "even": "a_even"})
    j = _batch_pairs(j.assign(odd=j["a_odd"])) if len(j) else j.assign(odd=j["a_odd"], bcode=0)
    kept = set(j.index)
    d = df[df["fly_id"].isin(kept)]
    fin = np.isfinite(d[a].astype(float)) | np.isfinite(d[b].astype(float))
    n_flies, n_trials = int(len(j)), int(fin.sum())
    out = dict(n_flies=n_flies, n_trials=n_trials, rho_ab=np.nan, rho_ba=np.nan, rho=np.nan, ci_lo=np.nan,
               ci_hi=np.nan, p_perm=np.nan, powered=bool(n_flies >= MIN_FLIES and n_trials >= MIN_TRIALS),
               boot_pairs=[])
    if not out["powered"]:
        return out
    bc = j["bcode"].to_numpy()
    cols = [j[c].to_numpy(float) for c in ("a_odd", "a_even", "b_odd", "b_even")]
    ctr = [_centre(c, bc) for c in cols]

    def stat(c):
        return 0.5 * (_spearman(c[0], c[3]) + _spearman(c[1], c[2]))

    r_ab, r_ba = _spearman(ctr[0], ctr[3]), _spearman(ctr[1], ctr[2])
    rho = 0.5 * (r_ab + r_ba)
    out.update(rho_ab=r_ab, rho_ba=r_ba, rho=rho)
    out["ci_lo"], out["ci_hi"], out["boot_pairs"] = _boot_cis(cols, bc, stat, n_boot, seed)
    if n_perm > 0 and np.isfinite(rho):
        rng = np.random.default_rng([seed, 1])
        ra0, ra1, rb0, rb1 = (_rank(c) for c in ctr)
        idx = np.arange(len(bc))
        hits = 0
        for _ in range(n_perm):
            p = st.permuted_flies(idx, bc, rng)
            rp = 0.5 * (_corr(ra0, rb1[p]) + _corr(ra1, rb0[p]))
            hits += abs(rp) >= abs(rho) - 1e-12
        out["p_perm"] = (1 + hits) / (1 + n_perm)
    return out


def split_half_table(sets: Mapping[str, pd.DataFrame], measures: Sequence[str] = CONTINUOUS + BINARY, *,
                     n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for s, df in sets.items():
        for m in measures:
            r = split_half(df, m, n_boot=n_boot, seed=seed)
            rows.append({"set": s, "set_label": set_label(s), "measure": m,
                         **{k: r[k] for k in SPLIT_HALF_COLUMNS[3:]}})
    return pd.DataFrame(rows, columns=list(SPLIT_HALF_COLUMNS))


def cross_trait_table(sets: Mapping[str, pd.DataFrame], pairs: Sequence[tuple] = CROSS_PAIRS, *, n_boot: int = 1000,
                      n_perm: int = 999, seed: int = 0) -> pd.DataFrame:
    rows = []
    for s, df in sets.items():
        for a, b in pairs:
            r = cross_trait(df, a, b, n_boot=n_boot, n_perm=n_perm, seed=seed)
            rows.append({"set": s, "set_label": set_label(s), "trait_a": a, "trait_b": b,
                         **{k: r[k] for k in CROSS_TRAIT_COLUMNS if k in r}})
    out = pd.DataFrame(rows, columns=list(CROSS_TRAIT_COLUMNS))
    out["p_holm"] = fly_stats.holm(out["p_perm"].astype(float).to_numpy()) if len(out) else np.nan
    return out
