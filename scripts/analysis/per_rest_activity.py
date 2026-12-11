#!/usr/bin/env python3
"""Parts D (resting proboscis position) and E (pre-odor activity) — hand-run.

Spec: docs/superpowers/specs/2026-12-08-per-retraction-analysis-design.md §5.6-5.7.

    PYTHONPATH=src python3 scripts/analysis/per_rest_activity.py build     # per-trial table -> _data/activity_table.csv
    PYTHONPATH=src python3 scripts/analysis/per_rest_activity.py analyze   # tables + figures -> D_resting_position/, E_preodor_activity/

Starved (24 h) = IAA-Odor10sP-Training/Control-24-1 (testing trials). Unstarved = the two
IAA-Pair*-Control-1-1 (testing) and Paraffin-/Hex-Sensitivity (pretest + testing), unflagged and
in the day window (first pre-test start in config_new ``analysis.b2b_pair_figures.windows[0]``).
Light-only trials are never used. Per-fly value = median over the fly's trials (and, separately,
its first trial of the session); flies are the unit of every between-group test.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import activity as act  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from per_analysis.tucks import ClearParams  # noqa: E402

STARVED = ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"]
PAIR = ["IAA-PairFirst-Control-1-1", "IAA-PairSecond-Control-1-1"]
SENS = ["Hex-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"]
SHORT = {"IAA-Odor10sP-Training-24-1": "Odor10sP\nTrained", "IAA-Odor10sP-Control-24-1": "Odor10sP\nControl",
         "IAA-PairFirst-Control-1-1": "PairFirst\nControl", "IAA-PairSecond-Control-1-1": "PairSecond\nControl",
         "Hex-Sensitivity-1-0.1": "Hex\nSensitivity", "Paraffin-Sensitivity-1-100": "Paraffin\nSensitivity"}
COHORT_ORDER = STARVED + PAIR + SENS
PARAMS_JSON = td.RESULTS_ROOT / "_validation" / "detector_params.json"
OVERLAY = Path("/home/ramanlab/Documents/cole/VSCode/Ramanlab-Auto-Data-Analysis/logs/abdomen_odor10sp_2026-12-09/abdomen_odor10sp.yaml")
MIN_FLIES = 8                                    # no between-group test with fewer flies per group
TABLE = td.RESULTS_ROOT / "_data" / "activity_table.csv"
D_DIR = td.RESULTS_ROOT / "D_resting_position"
E_DIR = td.RESULTS_ROOT / "E_preodor_activity"

D_MEASURES = ["rest_px", "rest_eu", "rest_per_px", "rest_per_eu"]
E_MEASURES = ["path_eu_per_s", "path_px_per_s", "ext_per_min", "tuck_per_min", "curls_per_min", "angle_range_5_95"]
LABEL = {"rest_px": "rest, eye→tip (px)", "rest_eu": "rest, eye→tip (eye units)",
         "rest_per_px": "rest, PER value (px)", "rest_per_eu": "rest, PER value (eye units)",
         "path_eu_per_s": "proboscis path (eu/s)", "path_px_per_s": "proboscis path (px/s)",
         "ext_per_min": "extensions / min", "tuck_per_min": "clear tucks / min",
         "curls_per_min": "abdomen curls / min", "angle_range_5_95": "abdomen angle 5–95 % range (°)"}


def day_window() -> tuple[str, str]:
    from per_analysis.config import load_windows
    w = load_windows()[0]
    return w.start.strftime("%H:%M"), w.end.strftime("%H:%M")


# --------------------------------------------------------------------- build ----
def build_index() -> pd.DataFrame:
    win = day_window()
    print(f"[build] unstarved day window {win[0]}-{win[1]} (config_new b2b_pair_figures.windows[0])")
    parts = []
    r = td.load_roster(STARVED)                      # Odor10sP: sessions 11:54-15:36, all in the window
    i = td.trial_index(r, phases=("training", "testing"))
    i["odor_set"] = i["phase"].eq("testing")
    parts.append(i)
    for ds, odor_phases in ((PAIR, ("testing",)), (SENS, ("pretest", "testing"))):
        r = td.load_roster(ds, window=win, phases=("pretest", "testing"))
        i = td.trial_index(r, phases=("pretest", "testing"))
        i["odor_set"] = i["phase"].isin(odor_phases)
        parts.append(i)
    idx = pd.concat(parts, ignore_index=True)
    idx["first_trial"] = act.first_trial_flags(idx)
    idx = idx[idx["odor_set"] | idx["first_trial"]].reset_index(drop=True)
    idx["light_off_s"] = np.nan                     # no light-off column in the wide tables: a light
    lit = idx["light_on_s"] < idx["odor_on_s"]      # inside the pre window cuts it at light on
    print(f"[build] {len(idx)} trials, {idx['fly_id'].nunique()} flies; light inside the pre window: {int(lit.sum())} trials")
    return idx


def cmd_build(a) -> None:
    p = ClearParams(**json.loads(PARAMS_JSON.read_text()))
    curl = act.load_curl_params(OVERLAY)
    print(f"[build] tuck params {PARAMS_JSON}; curl rise {curl[0]} deg, min {curl[1]} s")
    idx = build_index()
    t = act.activity_table(idx, td.eye_scale_table(), p, abd_root=td.ABDOMEN_ROOT, curl=curl, workers=a.workers)
    t["starved"] = t["dataset"].isin(STARVED)
    t["group"] = np.where(t["dataset"].eq(STARVED[0]), "Trained (24 h)",
                          np.where(t["dataset"].eq(STARVED[1]), "Control (24 h)", "Unstarved"))
    t["tod_bin"] = t["start_hour"].map(act.hour_bin)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.drop(columns=[c for c in ("in_window",) if c in t]).to_csv(TABLE, index=False)
    print(f"[build] wrote {TABLE} ({len(t)} rows); no data {int(t['no_data'].sum())}, "
          f"insufficient {int(t['insufficient'].sum())}, with geometry {int(t['has_geometry'].sum())}, "
          f"slot mismatches {int((t['abd_slot_ok'] == False).sum())}")  # noqa: E712


# ------------------------------------------------------------------- analyze ----
def load_table() -> pd.DataFrame:
    t = pd.read_csv(TABLE)
    for c in ("odor_set", "first_trial", "starved", "insufficient", "no_data", "has_geometry"):
        t[c] = t[c].astype(str).str.lower().eq("true")
    t["tod_bin"] = t["tod_bin"].fillna("")
    return t


def n_text(t: pd.DataFrame, pf: pd.DataFrame, m: str) -> str:
    return f"n = {int(pf[m].notna().sum())} flies / {int(t[m].notna().sum())} trials"


def comparisons(t: pd.DataFrame, measures: list[str], out: Path, n_perm: int) -> dict:
    """Every test table of one part (D or E), both views. Returns the per-fly tables."""
    from scipy.stats import kruskal, spearmanr
    pfs, tests, rig_rows, tod_rows, tod_tests, cover = {}, [], [], [], [], []
    for view in ("all", "first"):
        tv = t[t["first_trial"]] if view == "first" else t[t["odor_set"]]
        pf = act.per_fly_values(t, measures, view=view)
        pfs[view] = pf
        pf.to_csv(out / f"per_fly_{view}.csv", index=False)
        for fam, sub, col, a, b in (("starved_vs_unstarved", pf, "starved", True, False),
                                    ("trained_vs_control", pf[pf["starved"]], "group", "Trained (24 h)", "Control (24 h)")):
            r = act.compare_groups(sub, col, a, b, measures, n_perm=n_perm, min_n=MIN_FLIES)
            ta = tv[tv["fly_id"].isin(sub.loc[sub[col] == a, "fly_id"])]
            tb = tv[tv["fly_id"].isin(sub.loc[sub[col] == b, "fly_id"])]
            r["n_trials_a"] = [int(ta[m].notna().sum()) for m in measures]
            r["n_trials_b"] = [int(tb[m].notna().sum()) for m in measures]
            tests.append(r.assign(view=view, comparison=fam))
        for rig in sorted(pf["rig"].dropna().unique()):
            sub = pf[pf["rig"] == rig]
            if sub["starved"].nunique() == 2:
                r = act.compare_groups(sub, "starved", True, False, measures, n_perm=n_perm, min_n=MIN_FLIES)
                rig_rows.append(r.assign(view=view, rig=int(rig), comparison="starved_vs_unstarved_within_rig"))
            for grp, g in sub.groupby("starved"):
                for m in measures:
                    v = g[m].dropna()
                    cover.append(dict(view=view, rig=int(rig), starved=grp, measure=m, n_flies=len(v),
                                      median=v.median() if len(v) else np.nan))
        for st, g in pf.groupby("starved"):
            for m in measures:
                ok = g[[m, "start_hour"]].dropna()
                bins = {k: v[m].to_numpy() for k, v in g[g["tod_bin"].ne("")].groupby("tod_bin") if v[m].notna().any()}
                for k, v in bins.items():
                    v = v[np.isfinite(v)]
                    tod_rows.append(dict(view=view, starved=st, measure=m, tod_bin=k, n_flies=len(v),
                                         median=np.median(v) if len(v) else np.nan,
                                         q25=np.percentile(v, 25) if len(v) else np.nan,
                                         q75=np.percentile(v, 75) if len(v) else np.nan))
                ok_bins = [v[np.isfinite(v)] for v in bins.values() if np.isfinite(v).sum() >= 2]
                try:
                    kw = kruskal(*ok_bins).pvalue if len(ok_bins) >= 2 else np.nan
                except ValueError:                   # every value identical (e.g. no tucks at all)
                    kw = np.nan
                rho, p_rho = spearmanr(ok["start_hour"], ok[m]) if len(ok) >= 4 else (np.nan, np.nan)
                tod_tests.append(dict(view=view, starved=st, measure=m, n_flies=len(ok), n_bins=len(ok_bins),
                                      p_kruskal=kw, spearman_rho=rho, p_spearman=p_rho))
    from per_analysis.stats import add_corrections
    res = pd.concat(tests, ignore_index=True)
    res.to_csv(out / "tests_groups.csv", index=False)
    if rig_rows:
        pd.concat(rig_rows, ignore_index=True).to_csv(out / "tests_by_rig.csv", index=False)
    pd.DataFrame(cover).to_csv(out / "n_by_rig.csv", index=False)
    pd.DataFrame(tod_rows).to_csv(out / "time_of_day_bins.csv", index=False)
    tt = add_corrections(pd.DataFrame(tod_tests), "p_spearman", ["view", "starved"])
    tt.to_csv(out / "time_of_day_tests.csv", index=False)
    return dict(pf=pfs, tests=res, tod=tt)


def mixed_models(t: pd.DataFrame, measures: list[str], out: Path) -> pd.DataFrame:
    """``value ~ C(starved) + start_hour + C(rig)``: random intercept per fly on the odor-set
    trials; OLS on first trials (one row per fly)."""
    import statsmodels.formula.api as smf
    from per_analysis.stats import fit_mixedlm, holm
    rows, text = [], []
    for view in ("all", "first"):
        d = (t[t["odor_set"]] if view == "all" else t[t["first_trial"]]).copy()
        d["starved"] = d["starved"].astype(int)
        for m in measures:
            dm = d[["fly_id", "starved", "start_hour", "rig", m]].dropna().rename(columns={m: "value"})
            if dm["starved"].nunique() < 2 or dm.groupby("starved")["fly_id"].nunique().min() < MIN_FLIES:
                continue
            f = "value ~ C(starved) + start_hour + C(rig)"
            if view == "all":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res, coefs, txt = fit_mixedlm(dm, f, group="fly_id")
                text.append(f"=== {view} / {m}\n{txt}")
                c = coefs.set_index("term").rename(columns={"ci_lo": "ci_low", "ci_hi": "ci_high"})
            else:
                fit = smf.ols(f, dm).fit(cov_type="HC3")
                text.append(f"=== {view} / {m}\n{fit.summary()}")
                ci = fit.conf_int()
                c = pd.DataFrame({"estimate": fit.params, "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues})
            for term in [x for x in c.index if x != "Group Var"]:
                r = c.loc[term]
                rows.append(dict(view=view, measure=m, term=term, estimate=r.get("estimate", np.nan),
                                 status=r.get("status", "ok"),
                                 ci_low=r.get("ci_low", np.nan), ci_high=r.get("ci_high", np.nan), p=r.get("p", np.nan),
                                 n_trials=len(dm), n_flies=dm["fly_id"].nunique(),
                                 model="MixedLM (fly)" if view == "all" else "OLS HC3 (1 row/fly)"))
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm_measures"] = np.nan
        for (v, term), g in res.groupby(["view", "term"]):
            res.loc[g.index, "p_holm_measures"] = holm(g["p"].to_numpy(float))
    res.to_csv(out / "models_starved_hour_rig.csv", index=False)
    (out / "models_starved_hour_rig.txt").write_text("\n\n".join(text))
    return res


def session_drift(t: pd.DataFrame, measures: list[str], out: Path, n_perm: int) -> None:
    """Per fly: median over its odor-set trials minus its first-trial value (does the measure
    move over the session?), by cohort, and starved vs unstarved on that change."""
    first = t[t["first_trial"]].set_index("fly_id")[measures]
    allv = t[t["odor_set"]].groupby("fly_id")[measures].median()
    meta = t.groupby("fly_id")[["dataset", "starved", "rig", "group"]].first()
    delta = (allv - first.reindex(allv.index)).join(meta)
    delta.reset_index().to_csv(out / "session_drift_per_fly.csv", index=False)
    rows = []
    for ds, g in delta.groupby("dataset"):
        for m in measures:
            v = g[m].dropna()
            rows.append(dict(dataset=ds, measure=m, n_flies=len(v), median_change=v.median() if len(v) else np.nan,
                             first_median=first.reindex(g.index)[m].median(), odor_set_median=allv.reindex(g.index)[m].median()))
    pd.DataFrame(rows).to_csv(out / "session_drift_by_cohort.csv", index=False)
    act.compare_groups(delta.reset_index(), "starved", True, False, measures, n_perm=n_perm,
                       min_n=MIN_FLIES).to_csv(out / "session_drift_tests.csv", index=False)


def _date(t: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(t["session_start"], errors="coerce").dt.normalize()


def date_check(t: pd.DataFrame, measures: list[str], out: Path, n_perm: int) -> None:
    """Session-date check: per-batch medians, and starved vs unstarved with the starved flies
    split by recording date (before / from December), because the starved cohort spans a shift
    in resting position between the Nov 24 and the Dec 4-8 sessions."""
    import matplotlib.pyplot as plt
    t = t.assign(date=_date(t))
    rows = []
    for (ds, b), g in t.groupby(["dataset", "batch"]):
        o = g[g["odor_set"]]
        rows.append(dict(dataset=ds, batch=b, date=g["date"].iloc[0], rig=g["rig"].iloc[0], starved=g["starved"].iloc[0],
                         n_flies=g["fly_id"].nunique(), n_trials=len(o), start_hour=g["start_hour"].iloc[0],
                         **{f"{m}_first": g.loc[g["first_trial"], m].median() for m in measures},
                         **{f"{m}_odor_trials": o[m].median() for m in measures}))
    pd.DataFrame(rows).sort_values(["date", "dataset", "batch"]).to_csv(out / "by_batch.csv", index=False)
    res = []
    for view in ("all", "first"):
        pf = act.per_fly_values(t.assign(date=t["date"]), measures, view=view, carry=["date"])
        pf["era"] = np.where(~pf["starved"], "unstarved",
                             np.where(pf["date"] < pd.Timestamp("2026-12-01"), "starved_nov", "starved_dec"))
        for era in ("starved_nov", "starved_dec"):
            r = act.compare_groups(pf[pf["era"].isin([era, "unstarved"])], "era", era, "unstarved", measures,
                                   n_perm=n_perm, min_n=MIN_FLIES)
            res.append(r.assign(view=view))
        if view == "all":
            fig, axes = _grid(len(measures))
            for ax, m in zip(axes, measures):
                _style(ax)
                for st, c in ((False, UNSTARVED_C), (True, STARVED_C)):
                    g = pf[pf["starved"] == st]
                    ax.scatter(g["date"], g[m], s=14, color=c, alpha=0.65, lw=0,
                               label=f"{'starved' if st else 'unstarved'} ({int(g[m].notna().sum())} flies)")
                ax.set_ylabel(LABEL[m], fontsize=9, color=INK)
                ax.tick_params(axis="x", rotation=45)
                ax.legend(fontsize=7, frameon=False)
            fig.suptitle("Per-fly value (median over odor trials) by session date: the starved cohort spans Nov 24 and Dec 4-8",
                         fontsize=10, color=INK, x=0.01, ha="left")
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fig.savefig(out / "fig_by_date_all.png", dpi=150)
            plt.close(fig)
    pd.concat(res, ignore_index=True).to_csv(out / "tests_starved_by_era.csv", index=False)


def pooled_event_rates(t: pd.DataFrame, out: Path, n_perm: int) -> None:
    """Extensions and clear tucks as pooled rates: per fly Σevents ÷ Σwindow minutes over its
    odor trials (the per-trial rate of one 30 s window is coarse: 0, 2, 4 /min); per cohort
    Σevents ÷ Σminutes over all its trials. Tests on the per-fly pooled rates."""
    o = t[t["odor_set"] & ~t["insufficient"]].assign(minutes=lambda d: d["window_s"] / 60.0)
    g = o.groupby("fly_id")
    pf = pd.DataFrame({"ext_rate_pooled": g["n_ext_pre"].sum() / g["minutes"].sum(),
                       "tuck_rate_pooled": g["n_tucks_pre"].sum() / g["minutes"].sum(),
                       "n_trials": g.size(), "minutes": g["minutes"].sum()}).join(
        g[["dataset", "starved", "group", "rig"]].first()).reset_index()
    pf.to_csv(out / "event_rates_pooled_per_fly.csv", index=False)
    meas = ["ext_rate_pooled", "tuck_rate_pooled"]
    res = [act.compare_groups(pf, "starved", True, False, meas, n_perm=n_perm, min_n=MIN_FLIES).assign(comparison="starved_vs_unstarved"),
           act.compare_groups(pf[pf["starved"]], "group", "Trained (24 h)", "Control (24 h)", meas, n_perm=n_perm,
                              min_n=MIN_FLIES).assign(comparison="trained_vs_control")]
    pd.concat(res, ignore_index=True).to_csv(out / "event_rates_pooled_tests.csv", index=False)
    coh = o.groupby(["dataset", "starved"]).agg(n_flies=("fly_id", "nunique"), n_trials=("fly_id", "size"),
                                                minutes=("minutes", "sum"), extensions=("n_ext_pre", "sum"),
                                                tucks=("n_tucks_pre", "sum")).reset_index()
    coh["ext_per_min"] = coh["extensions"] / coh["minutes"]
    coh["tuck_per_min"] = coh["tucks"] / coh["minutes"]
    coh["trials_with_tuck_pct"] = [100 * (o.loc[o["dataset"] == d, "n_tucks_pre"] > 0).mean() for d in coh["dataset"]]
    coh.to_csv(out / "event_rates_pooled_by_cohort.csv", index=False)


def by_phase(t: pd.DataFrame, measures: list[str], out: Path) -> None:
    """Sensitivity flies: per-fly medians in pretest vs testing (paired Wilcoxon)."""
    from scipy.stats import wilcoxon
    s = t[t["dataset"].isin(SENS) & t["odor_set"]]
    rows = []
    for ds, g in list(s.groupby("dataset")) + [("both Sensitivity", s)]:
        med = g.groupby(["fly_id", "phase"])[measures].median().unstack("phase")
        for m in measures:
            if ("pretest" not in med[m]) or ("testing" not in med[m]):
                continue
            pair = med[m][["pretest", "testing"]].dropna()
            p = wilcoxon(pair["pretest"], pair["testing"]).pvalue if len(pair) >= 5 and (pair["pretest"] != pair["testing"]).any() else np.nan
            rows.append(dict(dataset=ds, measure=m, n_flies=len(pair),
                             n_trials_pretest=int(g.loc[g["phase"].eq("pretest"), m].notna().sum()),
                             n_trials_testing=int(g.loc[g["phase"].eq("testing"), m].notna().sum()),
                             median_pretest=pair["pretest"].median(), median_testing=pair["testing"].median(),
                             p_wilcoxon=p))
    pd.DataFrame(rows).to_csv(out / "sensitivity_pretest_vs_testing.csv", index=False)


# ------------------------------------------------------------------- figures ----
STARVED_C, UNSTARVED_C = "#f47230", "#257de0"     # dataviz reference palette slots 2 / 1
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _p(v) -> str:
    return "n/a" if not np.isfinite(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def _dots(ax, x, v, color, rng, hollow=False) -> None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return
    xs = x + rng.uniform(-0.16, 0.16, len(v))
    ax.scatter(xs, v, s=16, facecolor="none" if hollow else color, edgecolor=color, lw=1.0, alpha=0.75, zorder=3)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([x, x], [q1, q3], color=INK, lw=2, zorder=4, solid_capstyle="round")
    ax.plot([x - 0.26, x + 0.26], [med, med], color=INK, lw=2.4, zorder=4, solid_capstyle="round")


def _grid(n: int):
    import matplotlib.pyplot as plt
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.3 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _caption(view: str) -> str:
    return ("per-fly value = median over the fly's odor trials (testing; Sensitivity: pretest + testing)"
            if view == "all" else "per-fly value = the fly's first trial of the session only")


def fig_groups(t, r, measures, out, part, view) -> None:
    import matplotlib.pyplot as plt
    pf = r["pf"][view]
    tv = t[t["first_trial"]] if view == "first" else t[t["odor_set"]]
    tests = r["tests"][r["tests"]["view"] == view].set_index(["comparison", "measure"])
    fig, axes = _grid(len(measures))
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, measures):
        _style(ax)
        labels = []
        for x, ds in enumerate(COHORT_ORDER):
            v = pf.loc[pf["dataset"] == ds, m]
            _dots(ax, x, v, STARVED_C if ds in STARVED else UNSTARVED_C, rng, hollow=ds == STARVED[1])
            nt = int(tv.loc[tv["dataset"] == ds, m].notna().sum())
            labels.append(f"{SHORT[ds]}\n{int(v.notna().sum())} flies\n{nt} trials")
        ax.axvline(1.5, color=GRID, lw=1.2)
        ax.set_xticks(range(len(COHORT_ORDER)), labels, fontsize=7, color=INK2)
        ax.set_ylabel(LABEL[m], fontsize=9, color=INK)
        su, tc = tests.loc[("starved_vs_unstarved", m)], tests.loc[("trained_vs_control", m)]
        ax.set_title(f"starved vs unstarved: MW p(Holm) {_p(su['p_mw_holm'])}, perm {_p(su['p_perm_holm'])}\n"
                     f"trained vs control: MW p(Holm) {_p(tc['p_mw_holm'])}, perm {_p(tc['p_perm_holm'])}",
                     fontsize=8, color=INK, loc="left")
    title = {"D": "Resting proboscis position before odor", "E": "Pre-odor activity"}[part]
    fig.suptitle(f"{title}: 24 h starved (orange; hollow = control arm) vs unstarved day-window flies (blue)\n"
                 f"{_caption(view)}; bars = per-fly median and IQR; tests on per-fly values, Holm across measures",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"fig_groups_{view}.png", dpi=150)
    plt.close(fig)


def fig_by_rig(t, r, measures, out, part, view) -> None:
    import matplotlib.pyplot as plt
    pf = r["pf"][view]
    tv = t[t["first_trial"]] if view == "first" else t[t["odor_set"]]
    fig, axes = _grid(len(measures))
    rng = np.random.default_rng(1)
    for ax, m in zip(axes, measures):
        _style(ax)
        ticks, labels = [], []
        for k, rig in enumerate((1, 2, 3)):
            for dx, st in ((-0.22, True), (0.22, False)):
                sel = (pf["rig"] == rig) & (pf["starved"] == st)
                v = pf.loc[sel, m]
                x = k + dx
                _dots(ax, x, v, STARVED_C if st else UNSTARVED_C, rng)
                nt = int(tv.loc[(tv["rig"] == rig) & (tv["starved"] == st), m].notna().sum())
                ticks.append(x)
                labels.append(f"{'S' if st else 'U'}\n{int(v.notna().sum())}f\n{nt}t")
        ax.set_xticks(ticks, labels, fontsize=7, color=INK2)
        for k in range(3):
            ax.text(k, 1.01, f"rig {k + 1}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=INK)
        ax.set_ylabel(LABEL[m], fontsize=9, color=INK)
    fig.suptitle(f"By rig: S = 24 h starved (orange), U = unstarved (blue); f = flies, t = trials\n{_caption(view)}",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"fig_by_rig_{view}.png", dpi=150)
    plt.close(fig)


def fig_time_of_day(t, r, measures, out, part, view) -> None:
    import matplotlib.pyplot as plt
    pf = r["pf"][view]
    tod = r["tod"].set_index(["view", "starved", "measure"])
    fig, axes = _grid(len(measures))
    for ax, m in zip(axes, measures):
        _style(ax)
        notes = []
        for st, c in ((True, STARVED_C), (False, UNSTARVED_C)):
            g = pf[(pf["starved"] == st)][["start_hour", m]].dropna()
            ax.scatter(g["start_hour"], g[m], s=16, color=c, alpha=0.6, lw=0, zorder=3,
                       label=f"{'starved' if st else 'unstarved'} ({len(g)} flies)")
            lo = (g["start_hour"] // 2 * 2)
            for b, v in g.groupby(lo)[m]:
                if len(v) >= 3:
                    ax.plot([b + 0.15, b + 1.85], [v.median()] * 2, color=c, lw=2.4, zorder=4, solid_capstyle="round")
            if (view, st, m) in tod.index:
                q = tod.loc[(view, st, m)]
                notes.append(f"{'starved' if st else 'unstarved'}: ρ {q['spearman_rho']:.2f}, p {_p(q['p_spearman'])}"
                             f" (Holm {_p(q['p_holm'])}), KW bins p {_p(q['p_kruskal'])}")
        ax.set_xlabel("session start (h, Pi clock)", fontsize=9, color=INK)
        ax.set_ylabel(LABEL[m], fontsize=9, color=INK)
        ax.set_title("\n".join(notes), fontsize=7.5, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"Time of day: per-fly values vs session start; bars = median per 2 h bin (bins with ≥ 3 flies)\n{_caption(view)}",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"fig_time_of_day_{view}.png", dpi=150)
    plt.close(fig)


def figures(t, r, mm, measures, out, part) -> None:
    import matplotlib
    matplotlib.use("Agg")
    for view in ("all", "first"):
        fig_groups(t, r, measures, out, part, view)
        fig_by_rig(t, r, measures, out, part, view)
        fig_time_of_day(t, r, measures, out, part, view)


def cmd_analyze(a) -> None:
    t = load_table()
    t = t[~t["no_data"]]
    for part, measures, out in (("D", D_MEASURES, D_DIR), ("E", E_MEASURES, E_DIR)):
        out.mkdir(parents=True, exist_ok=True)
        r = comparisons(t, measures, out, a.n_perm)
        mm = mixed_models(t, measures, out)
        by_phase(t, measures, out)
        session_drift(t, measures, out, a.n_perm)
        date_check(t, measures, out, a.n_perm)
        figures(t, r, mm, measures, out, part)
        print(f"[analyze] {part}: wrote {out}")
    pooled_event_rates(t, E_DIR, a.n_perm)
    abd = (t[t["odor_set"]].groupby(["dataset", "starved"])
           .agg(n_flies=("fly_id", "nunique"), n_trials=("fly_id", "size"),
                trials_with_geometry=("has_geometry", "sum"),
                trials_with_curls=("curls_per_min", lambda v: int(v.notna().sum())),
                flies_with_curls=("curls_per_min", lambda v: int(t.loc[v[v.notna()].index, "fly_id"].nunique())),
                slot_mismatch=("abd_slot_ok", lambda v: int((v.astype(str) == "False").sum())))
           .reset_index())
    abd.to_csv(E_DIR / "abdomen_coverage.csv", index=False)
    print(abd.to_string(index=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=8)
    b.set_defaults(fn=cmd_build)
    z = sub.add_parser("analyze")
    z.add_argument("--n-perm", type=int, default=10000)
    z.set_defaults(fn=cmd_analyze)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
