#!/usr/bin/env python3
"""Abdomen movement during each odor (J) and PER size / timing vs the abdomen (K). Hand-run; reads
what ``per_abdomen_phase.py build`` wrote (user request 2026-12-10).

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_odor.py odor   # -> J_abdomen_during_odor/
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_odor.py size   # -> K_PER_size_and_timing/

Datasets: the ``PER_COHORT`` starved Training + Control pair (default IAA-Odor10sP, 10 s odor;
``3oct-july``: 3Oct-24-0.1, 30 s odor; testing trials) and the four Sensitivity cohorts (pre-test +
testing, unstarved, day-window flies). The Pair (back-to-back) sets are left out.
Abdomen "moving" = abdomen speed >= 20 deg/s; before = 10 s before odor onset; during = the first
10 s of odor (plus 1/2/5 s, 5-10 s and whole-odor windows). PER = main YOLO model tracking. Tucks are
called PER retractions here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import abdomen_odor as ao  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from per_analysis.cohort import COHORT  # noqa: E402
from per_analysis.stats import holm, pooled_rate_ci, sign_flip_test  # noqa: E402

DATA = td.RESULTS_ROOT / "_data"
OUT_J = td.RESULTS_ROOT / "J_abdomen_during_odor"
OUT_K = td.RESULTS_ROOT / "K_PER_size_and_timing"
HZ = 10.0
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, INDIV = "#257de0", "#f47230", "#8a8a8a"
LBL = COHORT.label                       # "Odor10sP" / "3Oct July"
STARVED_S = COHORT.odor_s                # the starved cohort's odor length (s)
_STARVED_ROWS = [(d, f"{pr.label} {k}") for pr in COHORT.pairs
                 for d, k in ((pr.training, "trained"), (pr.control, "control"))]
DATASETS = _STARVED_ROWS + [
            ("IAA-Sensitivity-1-1", "IAA Sensitivity"), ("Hex-Sensitivity-1-0.1", "Hex Sensitivity"),
            ("3Oct-Sensitivity-1-0.1", "3-Oct Sensitivity"), ("Paraffin-Sensitivity-1-100", "Paraffin Sensitivity")]
DS_LABEL = dict(DATASETS)
ODOR10SP = tuple(COHORT.datasets)      # every starved dataset (all pairs when pooled)
SENS = [d for d, _ in DATASETS[len(_STARVED_ROWS):]]
PAIR_COV = " + C(pair)" if COHORT.is_pooled else ""
ODORS = [("isoamylacetate-1", "IAA"), ("hexanol-0.1", "Hexanol"), ("3-octonol-0.1", "3-Octanol"),
         ("benzaldehyde-0.1", "Benzaldehyde"), ("citral-1", "Citral"), ("ethylbutyrate-1", "Ethyl butyrate"),
         ("linalool-1", "Linalool"), ("paraffinoil-100", "Paraffin oil (solvent)")]
ODOR_LABEL = dict(ODORS)
SMOOTH = 5                       # 0.5 s running mean for display traces


def starved_covers(t_end_s: float, odor_s: float = STARVED_S) -> bool:
    """Is a window ending ``t_end_s`` after onset inside the starved cohort's odor? (10 s Odor10sP
    puffs cover only the 10 s windows; 30 s 3Oct odors cover the whole-odor and 10-30 s ones too.)"""
    return t_end_s <= odor_s + 0.5


def odor_len_note(odor_s: float = STARVED_S) -> str:
    return (f"{odor_s:g} s for starved {LBL} flies, 30 s for the Sensitivity flies" if abs(odor_s - 30) > 0.5
            else f"30 s for every group: {LBL} and Sensitivity")


def _style(ax, grid_axis="y"):
    ax.spines[["top"]].set_visible(False)
    for s in ("left", "bottom", "right"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.grid(axis=grid_axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def _title(fig, head, sub, y=0.985):
    fig.suptitle(head, fontsize=15, color=TEXT, fontweight="bold", x=0.01, ha="left", y=y)
    gap = max(0.03, 0.3 / fig.get_figheight())        # >= 0.3 in under the title, so short figures don't overlap
    fig.text(0.01, y - gap, sub, fontsize=10, color=TEXT2, ha="left", va="top")


def _p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def _series(name: str) -> dict:
    # object arrays need allow_pickle; the file is written by our own per_abdomen_phase.py build
    s = np.load(DATA / "abdomen_phase_series.npz", allow_pickle=True)
    return {k: np.asarray(v, float) for k, v in zip(s["keys"], s[name])}


def _trials() -> pd.DataFrame:
    tr = pd.read_csv(DATA / "abdomen_phase_trials.csv")
    tr = tr[tr["dataset"].isin(DS_LABEL)].copy()
    # unstarved = naive trials only (the Sensitivity pre-test; user 2026-12-10)
    tr = tr[tr["dataset"].isin(ODOR10SP) | tr["phase"].eq("pretest")]
    tr["odor_dur_s"] = tr["odor_off_s"] - tr["odor_on_s"]
    tr["column"] = tr["dataset"].map(DS_LABEL) + np.where(tr["dataset"].isin(SENS), " · naive", "")
    tr["starved"] = tr["dataset"].isin(ODOR10SP)
    return tr.reset_index(drop=True)


def _fly_boot_ci(v: np.ndarray, flies: np.ndarray, n=2000, seed=0):
    """95 % CI of the pooled (trial) mean, resampling flies."""
    ok = np.isfinite(v)
    v, flies = v[ok], flies[ok]
    if not len(v):
        return np.nan, np.nan
    uf, inv = np.unique(flies, return_inverse=True)
    s, c = np.bincount(inv, v), np.bincount(inv)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(uf), (n, len(uf)))
    b = s[ix].sum(1) / c[ix].sum(1)
    return tuple(np.nanpercentile(b, [2.5, 97.5]))


def _gee(df, y, x, ref, covars=""):
    """Gaussian GEE ``y ~ C(x)`` clustered by fly: (coef of the non-ref level, p) for 2 levels, or the
    omnibus Wald p for more."""
    import warnings
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df[[y, x, "fly_id"] + (["pair"] if "pair" in covars else [])].dropna()
    if d[x].nunique() < 2 or len(d) < 10:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.gee(f"{y} ~ C({x}, Treatment('{ref}')){covars}", "fly_id", d, family=sm.families.Gaussian(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        if d[x].nunique() == 2:
            return float(r.params.iloc[1]), float(r.pvalues.iloc[1])
        w = r.wald_test_terms(skip_single=False, scalar=True)
        return np.nan, float(w.table["pvalue"].iloc[-1])


# =================================================================== J: abdomen during odor ====
def j_measures(tr: pd.DataFrame, speed: dict) -> pd.DataFrame:
    rows = [dict(trial_key=k, **ao.trial_windows(speed[k], on, HZ, odor_dur_s=dur))
            for k, on, dur in zip(tr["trial_key"], tr["odor_on_s"], tr["odor_dur_s"]) if k in speed]
    return tr.merge(pd.DataFrame(rows), on="trial_key", how="inner")


def j_before_vs_during(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = list(dict.fromkeys(m["column"]))
    for col in cols:
        g0 = m[m["column"].eq(col)]
        for odor in [o for o, _ in ODORS if o in set(g0["odor"])] + ["all odors"]:
            g = g0 if odor == "all odors" else g0[g0["odor"].eq(odor)]
            r = dict(column=col, odor=odor, n_trials=len(g), n_flies=g["fly_id"].nunique())
            for meas, unit in (("frac", 100.0), ("speed", 1.0)):
                b, d = g[f"{meas}_before"].to_numpy(float), g[f"{meas}_during"].to_numpy(float)
                diff = d - b
                ok = np.isfinite(diff)
                per_fly = pd.Series(diff[ok]).groupby(g["fly_id"].to_numpy()[ok]).mean()
                lo, hi = _fly_boot_ci(diff * unit, g["fly_id"].to_numpy())
                r.update({f"{meas}_before": np.nanmean(b[ok]) * unit, f"{meas}_during": np.nanmean(d[ok]) * unit,
                          f"{meas}_change": np.nanmean(diff[ok]) * unit, f"{meas}_ci_lo": lo, f"{meas}_ci_hi": hi,
                          f"{meas}_p": sign_flip_test(per_fly.to_numpy(), seed=0)["p"]})
            rows.append(r)
    t = pd.DataFrame(rows)
    for meas in ("frac", "speed"):
        t[f"{meas}_p_holm"] = holm(t[f"{meas}_p"].to_numpy())
    return t


def j_odor_differences(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in dict.fromkeys(m["column"]):
        g = m[m["column"].eq(col)]
        ref = "paraffinoil-100" if "paraffinoil-100" in set(g["odor"]) else sorted(g["odor"].unique())[0]
        r = dict(column=col, n_odors=g["odor"].nunique(), n_trials=len(g), n_flies=g["fly_id"].nunique())
        for y in ("d_frac", "frac_during", "frac_onset2"):
            r[f"{y}_p_omnibus"] = _gee(g.assign(**{y: g[y] * 100}), y, "odor", ref)[1]
        by = g.groupby("odor")["d_frac"].mean().mul(100)
        r["most_movement_odor"] = ODOR_LABEL.get(by.idxmax(), by.idxmax())
        r["least_movement_odor"] = ODOR_LABEL.get(by.idxmin(), by.idxmin())
        rows.append(r)
    t = pd.DataFrame(rows)
    for y in ("d_frac", "frac_during", "frac_onset2"):
        t[f"{y}_p_holm"] = holm(t[f"{y}_p_omnibus"].to_numpy())
    return t


def j_conditions(m: pd.DataFrame) -> pd.DataFrame:
    fams = [("starved vs unstarved", m[m["starved"] | m["phase"].eq("pretest")].assign(
                grp=lambda d: np.where(d["starved"], f"starved ({LBL})", "unstarved (Sensitivity pre-test)")),
             "unstarved (Sensitivity pre-test)"),
            ("trained vs control", m[m["starved"]].assign(
                grp=lambda d: np.where(d["dataset"].isin(COHORT.trainings), f"{LBL} trained", f"{LBL} control"),
                pair=lambda d: d["dataset"].map(COHORT.pair_of)),
             f"{LBL} control")]
    rows = []
    for fam, d0, ref in fams:
        for odor in [o for o, _ in ODORS if o in set(d0["odor"])] + ["all odors"]:
            d = d0 if odor == "all odors" else d0[d0["odor"].eq(odor)]
            if d["grp"].nunique() < 2:
                continue
            other = [g for g in d["grp"].unique() if g != ref][0]
            r = dict(comparison=fam, odor=odor, group=other, reference=ref,
                     n_trials=len(d), n_flies=d["fly_id"].nunique())
            for y in ("d_frac", "frac_during", "frac_before"):
                dd = d.assign(**{y: d[y] * 100})
                r[f"{y}_{'grp'}"] = dd.loc[dd["grp"].eq(other), y].mean()
                r[f"{y}_{'ref'}"] = dd.loc[dd["grp"].eq(ref), y].mean()
                r[f"{y}_diff"], r[f"{y}_p"] = _gee(dd, y, "grp", ref,
                                                   PAIR_COV if fam == "trained vs control" else "")
            rows.append(r)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    for y in ("d_frac", "frac_during", "frac_before"):
        t[f"{y}_p_holm"] = np.nan
        for fam, idx in t.groupby("comparison").groups.items():
            t.loc[idx, f"{y}_p_holm"] = holm(t.loc[idx, f"{y}_p"].to_numpy())
    return t


def _stack(keys, speed, ons, pre, post):
    a = np.array([ao.align_to_onset(speed[k], on, pre, post, HZ) for k, on in zip(keys, ons)])
    if not len(a):
        return a
    return pd.DataFrame(a.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T


def _trace_panel(ax, A, x, odor_dur, ylim_l, ylim_r, title, note, show_left, show_right):
    import warnings
    ax.axvspan(0, odor_dur, color="#f6e7c8", lw=0, zorder=0)
    for row in A:
        ax.plot(x, row, color=INDIV, lw=0.35, alpha=0.22, zorder=1)
    ax.set_ylim(*ylim_l)
    ax.set_xlim(x[0], x[-1])
    _style(ax, "x")
    ax2 = ax.twinx()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu, md = np.nanmean(A, 0), np.nanmedian(A, 0)
    ax2.plot(x, mu, color=BLUE, lw=2.0, zorder=3)
    ax2.plot(x, md, color=ORANGE, lw=2.0, zorder=3)
    ax2.set_ylim(*ylim_r)
    ax2.spines[["top"]].set_visible(False)
    ax2.spines["right"].set_color(BLUE)
    ax2.tick_params(axis="y", colors=BLUE, labelsize=8.5)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.text(0.02, 0.97, note, transform=ax.transAxes, fontsize=8, color=TEXT, va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5), zorder=5)
    if not show_left:
        ax.set_yticklabels([])
    if not show_right:
        ax2.set_yticklabels([])
    return ax2


def _legend(fig, y):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=INDIV, lw=1, alpha=0.6), Line2D([], [], color=BLUE, lw=2.4),
         Line2D([], [], color=ORANGE, lw=2.4), Patch(color="#f6e7c8")]
    fig.legend(h, ["each trial (LEFT axis, grey)", "mean of all trials (RIGHT axis, blue)",
                   "median of all trials (RIGHT axis, orange)", "odor on"],
               loc="upper left", bbox_to_anchor=(0.01, y), ncol=4, frameon=False, fontsize=10)


def j_fig_dataset(m, speed, bvd, ds, plt):
    g = m[m["dataset"].eq(ds)]
    dur = float(np.median(g["odor_dur_s"]))
    pre, post = 10.0, dur + 10.0
    x = (np.arange(int(round((pre + post) * HZ))) - pre * HZ) / HZ
    odors = [(o, lab) for o, lab in ODORS if o in set(g["odor"])]
    stacks = {o: _stack(g.loc[g["odor"].eq(o), "trial_key"], speed, g.loc[g["odor"].eq(o), "odor_on_s"], pre, post)
              for o, _ in odors}
    allv = np.concatenate([s.ravel() for s in stacks.values()])
    ylim_l = (0, float(np.nanpercentile(allv, 99.5)))
    mx = max(float(np.nanmax(np.nanmean(s, 0))) for s in stacks.values())
    ylim_r = (0, mx * 1.15)
    fig, axes = plt.subplots(2, 4, figsize=(22, 9.5), sharex=True)
    fig.subplots_adjust(top=0.83, bottom=0.08, left=0.05, right=0.95, hspace=0.32, wspace=0.12)
    for i, ax in enumerate(axes.flat):
        if i >= len(odors):
            ax.axis("off")
            continue
        o, lab = odors[i]
        gg = g[g["odor"].eq(o)]
        cols = list(dict.fromkeys(gg["column"]))
        lines = []
        for c in cols:
            r = bvd[(bvd["column"].eq(c)) & bvd["odor"].eq(o)].iloc[0]
            tag = c.split(" · ")[-1] + ": " if len(cols) > 1 else ""
            lines.append(f"{tag}moving {r.frac_before:.0f} % → {r.frac_during:.0f} % of the time "
                         f"(Holm p {_p(r.frac_p_holm)})")
        _trace_panel(ax, stacks[o], x, dur, ylim_l, ylim_r,
                     f"{lab}  ·  {len(gg)} trials, {gg['fly_id'].nunique()} flies", "\n".join(lines),
                     i % 4 == 0, i % 4 == 3)
        if i >= 4:
            ax.set_xlabel("time from odor onset (s)", color=TEXT2)
    fig.text(0.012, 0.45, "abdomen speed, each trial (deg/s)", rotation=90, color=TEXT2, fontsize=10, va="center")
    fig.text(0.985, 0.45, "abdomen speed, mean / median of all trials (deg/s)", rotation=90, color=BLUE,
             fontsize=10, va="center")
    phases = " (naive pre-test trials only)" if ds in SENS else " (testing trials)"
    _title(fig, f"{DS_LABEL[ds]}: abdomen movement around each odor{phases}",
           "Abdomen speed = how fast the abdomen bends (deg/s, 0.5 s smoothed). The mean and median use their own "
           "(right) axis so the trend shows over the individual trials.\nBox: % of the time the abdomen is moving "
           "(speed ≥ 20 deg/s) in the 10 s before vs the first 10 s of odor; Holm p from a sign-flip test across "
           "flies.")
    _legend(fig, 0.905)
    return fig


def j_fig_condition(m, speed, cond, plt):
    pre, post = 10.0, 35.0
    x = (np.arange(int(round((pre + post) * HZ))) - pre * HZ) / HZ
    sets = [(f"starved ({LBL} trained + control, testing)", m["starved"]),
            ("unstarved (4 Sensitivity cohorts, pre-test)", m["phase"].eq("pretest"))]
    stacks = {}
    for (lab, sel) in sets:
        for o, _ in ODORS:
            g = m[sel & m["odor"].eq(o)]
            stacks[(lab, o)] = _stack(g["trial_key"], speed, g["odor_on_s"], pre, post) if len(g) else None
    ok = [s for s in stacks.values() if s is not None and len(s)]
    ylim_l = (0, float(np.nanpercentile(np.concatenate([s.ravel() for s in ok]), 99.5)))
    ylim_r = (0, 1.15 * max(float(np.nanmax(np.nanmean(s, 0))) for s in ok))
    fig, axes = plt.subplots(2, len(ODORS), figsize=(34, 11), sharex=True)
    fig.subplots_adjust(top=0.76, bottom=0.07, left=0.04, right=0.965, hspace=0.3, wspace=0.1)
    for r_, (lab, sel) in enumerate(sets):
        for c_, (o, olab) in enumerate(ODORS):
            ax = axes[r_, c_]
            A = stacks[(lab, o)]
            if A is None or not len(A):
                ax.axis("off")
                ax.text(0.5, 0.5, f"{olab}\nno trials", ha="center", va="center", color=TEXT2, transform=ax.transAxes)
                continue
            g = m[sel & m["odor"].eq(o)]
            note = (f"moving {100 * g.frac_before.mean():.0f} % → {100 * g.frac_during.mean():.0f} % of the time")
            if r_ == 1:
                cr = cond[cond["comparison"].eq("starved vs unstarved") & cond["odor"].eq(o)]
                if len(cr):
                    cr = cr.iloc[0]
                    note += (f"\nodor change, starved − unstarved: {cr.d_frac_diff:+.0f} pts (Holm p "
                             f"{_p(cr.d_frac_p_holm)})")
            dur = float(np.round(np.nanmedian(g["odor_dur_s"])))
            if dur > 10.5:
                note += (f"\nwhole {dur:.0f} s odor: {100 * g.frac_before.mean():.0f} % → "
                         f"{100 * g.frac_during_full.mean():.0f} %")
            _trace_panel(ax, A, x, dur, ylim_l, ylim_r, f"{olab}  ·  {len(g)} trials, {g['fly_id'].nunique()} flies",
                         note, c_ == 0, c_ == len(ODORS) - 1)
            if r_ == 1:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        axes[r_, 0].annotate(lab, xy=(0, 1.2), xycoords="axes fraction", fontsize=12, fontweight="bold",
                             color=TEXT, ha="left")
    fig.text(0.008, 0.45, "abdomen speed, each trial (deg/s)", rotation=90, color=TEXT2, fontsize=10, va="center")
    fig.text(0.99, 0.45, "mean / median (deg/s)", rotation=90, color=BLUE, fontsize=10, va="center")
    _title(fig, "Abdomen movement around each odor: starved vs unstarved flies",
           f"Shaded: the odor ({odor_len_note()}). Unstarved = the naive "
           "pre-test of the 4 Sensitivity cohorts.\nmoving = % of the time abdomen speed ≥ 20 deg/s, 10 s before vs first 10 s "
           "of odor. Starved vs unstarved test: GEE clustered by fly on each trial's change, Holm across odors.")
    _legend(fig, 0.905)
    return fig


def j_fig_heatmap(bvd, plt, wl="first 10 s"):
    from matplotlib.colors import TwoSlopeNorm
    cols = list(dict.fromkeys(bvd["column"]))
    rows = [o for o, _ in ODORS] + ["all odors"]
    M = np.full((len(rows), len(cols)), np.nan)
    P = np.full_like(M, np.nan)
    for i, o in enumerate(rows):
        for j, c in enumerate(cols):
            r = bvd[bvd["column"].eq(c) & bvd["odor"].eq(o)]
            if len(r):
                M[i, j], P[i, j] = r.iloc[0]["frac_change"], r.iloc[0]["frac_p_holm"]
    lim = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(15, 7.5))
    fig.subplots_adjust(top=0.8, bottom=0.2, left=0.17, right=0.9)
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(M[i, j]):
                star = "***" if P[i, j] < 0.001 else "**" if P[i, j] < 0.01 else "*" if P[i, j] < 0.05 else ""
                ax.text(j, i, f"{M[i, j]:+.0f}{star}", ha="center", va="center", fontsize=9.5,
                        color="white" if abs(M[i, j]) > 0.6 * lim else TEXT)
            else:
                ax.text(j, i, "—", ha="center", va="center", color="#bbbbbb")
    ax.set_xticks(range(len(cols)), [c.replace(" Sensitivity", "\nSensitivity").replace(f"{LBL} ", f"{LBL}\n")
                                     .replace(" · ", "\n") for c in cols], fontsize=9, rotation=0)
    ax.set_yticks(range(len(rows)), [ODOR_LABEL.get(o, o) for o in rows], fontsize=10)
    ax.axhline(len(rows) - 1.5, color="white", lw=3)
    cax = fig.add_axes([0.92, 0.2, 0.015, 0.6])
    fig.colorbar(im, cax=cax).set_label(f"change in % of time the abdomen moves\n({wl} of odor − 10 s before)",
                                       color=TEXT2)
    _title(fig, "Does the odor change how much the abdomen moves?",
           f"Each cell: pooled over trials, (% of time moving in the {wl} of odor) − (% in the 10 s before). Red = "
           "moves more during odor, blue = less.\nStars: sign-flip test across flies, Holm across every cell: * < 0.05, "
           "** < 0.01, *** < 0.001.", y=0.97)
    return fig


def j_fig_conditions(cond, plt, wl="first 10 s"):
    comps = list(dict.fromkeys(cond["comparison"]))
    rows = [o for o, _ in ODORS] + ["all odors"]
    fig, axes = plt.subplots(1, len(comps), figsize=(4.0 * len(comps), 7.5), sharey=True)
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.09, right=0.99, wspace=0.08)
    for ax, comp in zip(axes, comps):
        c = cond[cond["comparison"].eq(comp)].set_index("odor")
        for i, o in enumerate(rows):
            if o not in c.index:
                continue
            r = c.loc[o]
            col = "#c0392b" if r.d_frac_p_holm < 0.05 else TEXT2
            ax.plot(r.d_frac_diff, i, "o", ms=8, color=col, mec="white", zorder=3)
            ax.text(r.d_frac_diff, i - 0.32, f"{r.d_frac_diff:+.0f} (p {_p(r.d_frac_p_holm)})", ha="center",
                    fontsize=7.5, color=col)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_title(f"{comp}\n({c['group'].iloc[0]} − {c['reference'].iloc[0]})", fontsize=9.5, color=TEXT,
                     loc="left")
        ax.set_yticks(range(len(rows)), [ODOR_LABEL.get(o, o) for o in rows])
        ax.invert_yaxis()
        _style(ax, "x")
        ax.set_xlabel("difference in odor-driven change\n(% points of time moving)", color=TEXT2, fontsize=9)
    _title(fig, "Is the odor-driven abdomen change different between conditions?",
           f"Each dot: difference between the two groups in (% of time moving during the {wl} of odor − 10 s "
           "before). GEE clustered by fly, Holm across odors within each panel.\nRed = Holm p < 0.05. "
           "Unstarved = naive Sensitivity pre-test trials.", y=0.97)
    return fig


ODOR_COL = {"isoamylacetate-1": "#0072B2", "hexanol-0.1": "#E69F00", "3-octonol-0.1": "#009E73",
            "benzaldehyde-0.1": "#CC79A7", "citral-1": "#D55E00", "ethylbutyrate-1": "#56B4E9",
            "linalool-1": "#7a5c00", "paraffinoil-100": "#000000"}   # validated (dataviz), paraffin = reference


def j_fig_overlay(m, speed, plt):
    """Per dataset: every odor's mean and median abdomen-speed trace on one axis, plus the change in
    % of time moving per odor (pooled over trials, fly-bootstrap 95 % CI)."""
    import warnings
    pre, post, sm = 10.0, 35.0, 10                     # 1 s smoothing for the overlays
    x = (np.arange(int(round((pre + post) * HZ))) - pre * HZ) / HZ
    fig, axes = plt.subplots(len(DATASETS), 3, figsize=(24, 4.1 * len(DATASETS)),
                             gridspec_kw=dict(width_ratios=[2.2, 2.2, 1.3]))
    fig.subplots_adjust(top=0.925, bottom=0.04, left=0.05, right=0.985, hspace=0.42, wspace=0.18)
    for r_, (ds, lab) in enumerate(DATASETS):
        g = m[m["dataset"].eq(ds)]
        dur = float(np.median(g["odor_dur_s"]))
        bars = []
        for o, olab in ODORS:
            gg = g[g["odor"].eq(o)]
            if not len(gg):
                continue
            A = np.array([ao.align_to_onset(speed[k], on, pre, post, HZ) for k, on in zip(gg["trial_key"],
                                                                                          gg["odor_on_s"])])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mu = pd.Series(np.nanmean(A, 0)).rolling(sm, center=True, min_periods=1).mean()
                md = pd.Series(np.nanmedian(A, 0)).rolling(sm, center=True, min_periods=1).mean()
            ls = "--" if o == "paraffinoil-100" else "-"
            lw = 1.6 if o == "paraffinoil-100" else 2.0
            axes[r_, 0].plot(x, mu, color=ODOR_COL[o], lw=lw, ls=ls, label=olab)
            axes[r_, 1].plot(x, md, color=ODOR_COL[o], lw=lw, ls=ls, label=olab)
            d = (gg["frac_during"] - gg["frac_before"]).to_numpy(float) * 100
            lo, hi = _fly_boot_ci(d, gg["fly_id"].to_numpy())
            bars.append((olab, o, np.nanmean(d), lo, hi, len(gg), gg["fly_id"].nunique()))
        for c_, what in ((0, "mean"), (1, "median")):
            ax = axes[r_, c_]
            ax.axvspan(0, dur, color="#f6e7c8", lw=0, zorder=0)
            ax.set_xlim(x[0], x[-1])
            _style(ax, "y")
            ax.spines["right"].set_visible(False)
            ax.set_title(f"{lab} · {what} abdomen speed per odor", loc="left", fontsize=11, fontweight="bold",
                         color=TEXT)
            ax.set_ylabel("deg/s", color=TEXT2)
            if r_ == len(DATASETS) - 1:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        ax = axes[r_, 2]
        for i, (olab, o, v, lo, hi, n, nf) in enumerate(bars):
            ax.barh(i, v, color=ODOR_COL[o], height=0.65, hatch="//" if o == "paraffinoil-100" else None,
                    edgecolor="white" if o != "paraffinoil-100" else "#888888")
            ax.plot([lo, hi], [i, i], color=TEXT, lw=1.2)
            ax.text(max(hi, 0) + 0.6, i, f"{v:+.0f}", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="#777777", lw=1)
        _style(ax, "x")
        ax.spines["right"].set_visible(False)
        ax.set_title("change in % of time moving\n(first 10 s of odor − 10 s before)", loc="left", fontsize=10,
                     color=TEXT)
    lim = max(abs(a) for ax in axes[:, 2] for a in ax.get_xlim())
    for ax in axes[:, 2]:
        ax.set_xlim(-lim, lim)
    for c_ in (0, 1):
        top = max(ax.get_ylim()[1] for ax in axes[:, c_])
        for ax in axes[:, c_]:
            ax.set_ylim(0, top)
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, ncol=8, frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.01, 0.958))
    _title(fig, "Which odors move the abdomen? Every odor's trace overlaid, per dataset",
           "Lines: abdomen speed averaged over all trials of that odor (left: mean, middle: median; 1 s smoothed). "
           f"Shaded: odor on ({odor_len_note()}). Sensitivity: naive pre-test trials only.\n"
           "Bars: pooled change in % of time moving (speed ≥ 20 deg/s), fly-bootstrap 95 % CI. Paraffin oil "
           "(solvent) = black dashed / hatched. Tests per odor: J3 and J_odor_differences.csv.", y=0.997)
    return fig


WINDOWS = [("1s", "first 1 s"), ("2s", "first 2 s"), ("5s", "first 5 s"), ("5to10s", "5–10 s"),
           ("10s", "first 10 s"), ("full", "whole odor")]
# the whole-odor window only for the Sensitivity flies: starved flies get a 10 s puff, so their "whole
# odor" is the 10 s window and a starved vs unstarved whole-odor test would compare 10 s with 30 s
# (user 2026-12-10)


def _at_window(m: pd.DataFrame, w: str) -> pd.DataFrame:
    """``m`` with the during / change columns taken from window ``w`` (all vs the same 10 s before)."""
    return m.assign(frac_during=m[f"frac_during_{w}"], speed_during=m[f"speed_during_{w}"],
                    d_frac=m[f"d_frac_{w}"], d_speed=m[f"d_speed_{w}"])


def j_fig_windows(bvw, cvw, plt):
    """How the odor-driven change depends on how much of the odor is counted (1, 2, 5, 10 s, whole)."""
    cols = list(dict.fromkeys(bvw["column"]))
    fig, axes = plt.subplots(2, 4, figsize=(24, 11), sharey=False)
    fig.subplots_adjust(top=0.82, bottom=0.08, left=0.05, right=0.985, hspace=0.42, wspace=0.2)
    xs = np.arange(len(WINDOWS))
    xl = [w[1].replace("first ", "first\n").replace("whole ", "whole\n").replace("5–10 s", "5–10 s\nafter onset")
          for w in WINDOWS]
    panels = [(c, bvw[bvw["column"].eq(c)], "frac_change", "frac_p_holm") for c in cols]
    sv = cvw[cvw["comparison"].eq("starved vs unstarved")]
    panels.append(("starved − unstarved (naive)\ndifference in the change", sv.assign(column="x"),
                   "d_frac_diff", "d_frac_p_holm"))
    lim = max(np.nanmax(np.abs(t[y])) for _, t, y, _ in panels) * 1.1
    for ax, (title, t, y, pcol) in zip(axes.flat, panels):
        for o, olab in ODORS + [("all odors", "all odors")]:
            r = t[t["odor"].eq(o)].set_index("window").reindex([w for w, _ in WINDOWS])
            if r[y].notna().sum() == 0:
                continue
            col = ODOR_COL.get(o, TEXT)
            ls = "--" if o == "paraffinoil-100" else ":" if o == "all odors" else "-"
            ax.plot(xs, r[y], color=col, ls=ls, lw=2.6 if o == "all odors" else 1.6, label=olab, zorder=2)
            sig = (r[pcol] < 0.05).to_numpy()
            ax.scatter(xs[sig], r[y].to_numpy()[sig], s=55, color=col, edgecolor="white", zorder=3)
            ax.scatter(xs[~sig], r[y].to_numpy()[~sig], s=30, facecolor="white", edgecolor=col, lw=1.3, zorder=3)
        ax.axhline(0, color="#777777", lw=1)
        ax.set_xticks(xs, xl, fontsize=8.5)
        ax.set_ylim(-lim, lim)
        _style(ax)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
        ax.set_ylabel("% points of time moving", color=TEXT2, fontsize=9)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    h, lb = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lb, ncol=9, frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.01, 0.905))
    _title(fig, "Does the answer depend on how much of the odor we count?",
           "Each line: one odor's pooled change in % of time the abdomen moves, (first 1 / 2 / 5 / 10 s of odor, or the "
           "whole odor) − (the same 10 s before onset); 5–10 s = the second half of a 10 s puff. "
           + ("Whole odor = the 30 s Sensitivity odor only (starved flies get 10 s puffs)."
              if not starved_covers(30.0) else f"Whole odor = 30 s for every group.") + "\nFilled dot = Holm "
           "p < 0.05 (sign-flip across flies, Holm across odors × groups within each window; last panel: GEE "
           "clustered by fly, Holm across odors). Unstarved = naive pre-test trials only.", y=0.985)
    return fig


GRP_COL = {"starved": "#1f6fb2", "unstarved": "#c4541a"}          # validated (dataviz)
WIN8 = [("10 s\nbefore", -10, 0), ("0–2 s", 0, 2), ("2–5 s", 2, 5), ("5–10 s", 5, 10),
        ("10–30 s" if starved_covers(30.0) else "10–30 s\n(unstarved only)", 10, 30)]


def _gee_fit(d, formula):
    import warnings
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.gee(formula, "fly_id", d, family=sm.families.Gaussian(),
                       cov_struct=sm.cov_struct.Exchangeable()).fit()


def j_pooled_table(m, speed):
    """Per trial, % of time moving in each J8 window; starved vs unstarved (naive), real odors vs paraffin."""
    d = m[m["trial_key"].isin(speed)].copy()
    d["grp"] = np.where(d["starved"], "starved", "unstarved")
    d["kind"] = np.where(d["odor"].eq("paraffinoil-100"), "paraffin", "odor")
    for lab, a, b in WIN8:
        d[lab] = [100 * ao.frac_above(speed[k], on + a, on + b, thr=ao.MOVING_DEG_S, hz=HZ)
                  for k, on in zip(d["trial_key"], d["odor_on_s"])]
        if not starved_covers(b):
            d.loc[d["starved"], lab] = np.nan                 # past the end of the starved flies' odor
    rows = []
    base = WIN8[0][0]
    for g in ("starved", "unstarved"):
        for lab, a, b in WIN8:
            dd = d[d["grp"].eq(g)].dropna(subset=[lab])
            if not len(dd):
                continue
            r = dict(group=g, window=lab.replace("\n", " "))
            for k in ("odor", "paraffin"):
                x = dd[dd["kind"].eq(k)]
                r[f"{k}_pct"] = x[lab].mean()
                r[f"{k}_lo"], r[f"{k}_hi"] = _fly_boot_ci(x[lab].to_numpy(float), x["fly_id"].to_numpy())
                r[f"{k}_trials"], r[f"{k}_flies"] = len(x), x["fly_id"].nunique()
            if a >= 0 and dd["kind"].nunique() == 2:   # needs paraffin trials (none in 3Oct July)
                f = _gee_fit(dd.assign(ch=dd[lab] - dd[base], par=dd["kind"].eq("paraffin").astype(int)),
                             "ch ~ par")
                r["odor_minus_paraffin_change"] = -float(f.params["par"])
                ci = f.conf_int().loc["par"]
                r["omp_lo"], r["omp_hi"] = -float(ci[1]), -float(ci[0])
                r["omp_p"] = float(f.pvalues["par"])
            rows.append(r)
    t = pd.DataFrame(rows)
    for c in ("odor_minus_paraffin_change", "omp_lo", "omp_hi", "omp_p"):
        if c not in t:
            t[c] = np.nan
    t["omp_p_holm"] = np.nan
    ok = t["omp_p"].notna()
    t.loc[ok, "omp_p_holm"] = holm(t.loc[ok, "omp_p"].to_numpy())
    odor = d[d["kind"].eq("odor")]
    f = _gee_fit(odor.assign(bb=odor[base]), "bb ~ C(grp)")
    stats = dict(before_diff=float(f.params.iloc[1]), before_p=float(f.pvalues.iloc[1]))
    return d, t, stats


def _end_labels(ax, ends, x, min_gap_frac=0.13):
    """Right-edge group labels at each trace's end level, pushed apart when they would overlap."""
    ends = sorted(ends)
    if len(ends) == 2:
        lo, hi = ax.get_ylim()
        gap = min_gap_frac * (hi - lo) * 1.6
        (y0, g0, t0), (y1, g1, t1) = ends
        if y1 - y0 < gap:
            mid = (y0 + y1) / 2
            ends = [(mid - gap / 2, g0, t0), (mid + gap / 2, g1, t1)]
    for y, g, txt in ends:
        ax.text(x + 0.4, y, txt, color=GRP_COL[g], fontsize=9.5, va="center", fontweight="bold")


def j_fig_pooled(m, speed, plt):
    """All trials pooled per group: is the unstarved 'decrease' an odor effect or a high baseline?"""
    import warnings
    d, t, st = j_pooled_table(m, speed)
    pre, post = 10.0, 35.0
    x = (np.arange(int(round((pre + post) * HZ))) - pre * HZ) / HZ
    fig = plt.figure(figsize=(22, 14))
    gs = fig.add_gridspec(2, 2, top=0.8, bottom=0.07, left=0.05, right=0.93, hspace=0.38, wspace=0.24)
    top = 0
    axs = []
    for c_, (kind, ttl) in enumerate((("odor", "All real odors pooled (7 odors)"),
                                      ("paraffin", "Paraffin oil only (solvent, no odor)"))):
        ax = fig.add_subplot(gs[0, c_])
        axs.append(ax)
        both = min(30.0, STARVED_S)                    # odor on for both groups up to here
        ax.axvspan(0, both, color="#f6e7c8", lw=0, zorder=0)
        if both < 30:
            ax.axvspan(both, 30, color="#fbf3e3", lw=0, zorder=0)
        ends = []
        for g in ("starved", "unstarved"):
            gg = d[d["grp"].eq(g) & d["kind"].eq(kind)]
            if not len(gg):                            # 3Oct July: no paraffin trials in the starved flies
                ax.text(0.02, 0.05, f"{g} flies: no {kind} trials", transform=ax.transAxes,
                        ha="left", va="bottom", color=GRP_COL[g], fontsize=10, fontweight="bold")
                continue
            A = _stack(gg["trial_key"], speed, gg["odor_on_s"], pre, post)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                md = np.nanmedian(A, 0)
            b0 = float(np.nanmedian(md[: int(pre * HZ)]))
            ax.plot(x, md, color=GRP_COL[g], lw=2.2, zorder=3)
            ax.hlines(b0, -pre, post, color=GRP_COL[g], lw=1, ls=":", zorder=2)
            ends.append((float(np.nanmean(md[-30:])), g, f"{g}\n{len(gg)} trials,\n{gg['fly_id'].nunique()} flies"))
            top = max(top, float(np.nanmax(md)))
        _end_labels(ax, ends, post)
        ax.set_xlim(-pre, post)
        _style(ax)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"{ttl}: median across all trials", loc="left", fontsize=12, fontweight="bold", color=TEXT,
                     pad=10)
        ax.set_ylabel("abdomen speed (deg/s), median trial", color=TEXT2)
        ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        ax.text(both / 2, 0.98, "odor,\nboth groups", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8.5, color=TEXT2)
        if both < 30:
            ax.text(20, 0.98, "odor continues,\nunstarved only", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, color=TEXT2)
    for ax in axs:
        ax.set_ylim(0, top * 1.2)
    # C: % of time moving per window
    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(WIN8))
    for g, off in (("starved", -0.09), ("unstarved", 0.09)):
        tt = t[t["group"].eq(g)].set_index("window").reindex([w.replace("\n", " ") for w, _, _ in WIN8])
        for k, ls, fc in (("odor", "-", GRP_COL[g]), ("paraffin", "--", "white")):
            y = tt[f"{k}_pct"].to_numpy(float)
            ax.plot(xs + off, y, color=GRP_COL[g], ls=ls, lw=1.8, zorder=2)
            ax.vlines(xs + off, tt[f"{k}_lo"], tt[f"{k}_hi"], color=GRP_COL[g], lw=1.2, zorder=2)
            ax.scatter(xs + off, y, s=60, facecolor=fc, edgecolor=GRP_COL[g], lw=1.6, zorder=3)
        last = np.flatnonzero(np.isfinite(tt["odor_pct"].to_numpy(float)))[-1]
        ax.text(xs[last] + 0.16, tt["odor_pct"].iloc[last], f"{g}, odors", color=GRP_COL[g], fontsize=9.5,
                va="center", fontweight="bold")
        if np.isfinite(tt["paraffin_pct"].iloc[last]):
            ax.text(xs[last] + 0.16, tt["paraffin_pct"].iloc[last], f"{g}, paraffin", color=GRP_COL[g],
                    fontsize=9.5, va="center")
    ax.set_xticks(xs, [w for w, _, _ in WIN8])
    ax.set_xlim(-0.4, len(WIN8) - 0.1)
    ax.set_ylim(0, None)
    _style(ax)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("% of time the abdomen moves (≥ 20 deg/s)", color=TEXT2)
    ax.set_title("How much of the time the abdomen moves, per window\n(solid = real odors, dashed/hollow = "
                 "paraffin; bars = fly-bootstrap 95 % CI)", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    # D: odor-specific effect = change with odor − change with paraffin
    ax = fig.add_subplot(gs[1, 1])
    for g, off in (("starved", -0.09), ("unstarved", 0.09)):
        tt = t[t["group"].eq(g)].set_index("window").reindex([w.replace("\n", " ") for w, _, _ in WIN8[1:]])
        y = tt["odor_minus_paraffin_change"].to_numpy(float)
        xx = np.arange(len(y)) + off
        ax.vlines(xx, tt["omp_lo"], tt["omp_hi"], color=GRP_COL[g], lw=1.4)
        sig = (tt["omp_p_holm"] < 0.05).to_numpy()
        ax.scatter(xx[sig], y[sig], s=75, color=GRP_COL[g], edgecolor="white", zorder=3)
        ax.scatter(xx[~sig], y[~sig], s=60, facecolor="white", edgecolor=GRP_COL[g], lw=1.6, zorder=3)
        for xi, yi, pv in zip(xx, y, tt["omp_p_holm"]):
            if np.isfinite(yi):
                ax.text(xi + (0.06 if g == "unstarved" else -0.06), yi, f"{yi:+.1f}\np {_p(pv)}",
                        ha="left" if g == "unstarved" else "right", va="center", fontsize=8.5, color=GRP_COL[g])
    ax.axhline(0, color="#777777", lw=1)
    ax.set_xticks(range(len(WIN8) - 1), [w for w, _, _ in WIN8[1:]])
    ax.set_xlim(-0.6, len(WIN8) - 1.4)
    _style(ax)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("odor effect beyond paraffin (% points)", color=TEXT2)
    ax.set_title("What the odor itself does: (change from before with real odors) − (change with paraffin)\n"
                 "filled = Holm p < 0.05 (GEE clustered by fly); 0 = no different from solvent",
                 loc="left", fontsize=12, fontweight="bold", color=TEXT)
    u = t[t["group"].eq("unstarved")].set_index("window")
    s_ = t[t["group"].eq("starved")].set_index("window")
    if COHORT.key != "odor10sp":                   # the Odor10sP findings text does not carry over
        _title(fig, f"Starved ({LBL}) vs unstarved (naive) flies, all trials pooled",
               f"Before the odor: unstarved {u.loc['10 s before', 'odor_pct']:.0f} % vs starved "
               f"{s_.loc['10 s before', 'odor_pct']:.0f} % of the time moving (unstarved − starved "
               f"{st['before_diff']:+.0f} points, GEE p {_p(st['before_p'])}); dotted lines = each group's pre-odor "
               f"level.\nThe starved {LBL} flies had no paraffin trials, so the odor-vs-paraffin test (bottom right) "
               "exists for the unstarved flies only. Both groups had 30 s odors here.\n"
               "Traces: 0.1 s bins, 0.5 s running mean per trial, median across trials. Starved = "
               f"{LBL} trained + control testing; unstarved = the 4 Sensitivity cohorts' naive pre-test.", y=0.985)
        return fig, t
    _title(fig, "Starved vs unstarved (naive) flies, all trials pooled: is the unstarved 'decrease' an odor effect?",
           f"Unstarved flies move about twice as much before any odor: {u.loc['10 s before', 'odor_pct']:.0f} % vs "
           f"{s_.loc['10 s before', 'odor_pct']:.0f} % of the time (+{st['before_diff']:.0f} points, GEE p "
           f"{_p(st['before_p'])}); the dotted lines mark each group's pre-odor level.\n"
           "Unstarved: with real odors they drift down to about 15 %, and with paraffin they hold or sag a little, "
           "but the odor-vs-paraffin difference is not significant in any window. Their 'decrease' is a high "
           "baseline settling, not a clear odor effect.\n"
           "Starved: low baseline, then a burst in the first 0–5 s that paraffin does not give (paraffin makes "
           "them go still). That is the real odor effect. Traces: 0.1 s bins, 0.5 s running mean per trial, "
           "median across trials.", y=0.985)
    return fig, t


def cmd_odor(_a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT_J.mkdir(parents=True, exist_ok=True)
    tr = _trials()
    speed = _series("abd_speed")
    m = j_measures(tr, speed)
    m.to_csv(DATA / "abdomen_odor_trial_measures.csv", index=False)
    bvd = j_before_vs_during(m)
    od = j_odor_differences(m)
    cond = j_conditions(m)
    bvd.to_csv(OUT_J / "J_before_vs_during_by_odor.csv", index=False)
    od.to_csv(OUT_J / "J_odor_differences.csv", index=False)
    cond.to_csv(OUT_J / "J_condition_comparisons.csv", index=False)
    for i, (ds, lab) in enumerate(DATASETS, 1):
        f = j_fig_dataset(m, speed, bvd, ds, plt)
        f.savefig(OUT_J / f"J1_{i}_{lab.replace(' ', '_').replace('-', '')}_traces_by_odor.png", dpi=130)
        plt.close(f)
    for name, fn in (("J2_starved_vs_unstarved_traces_by_odor.png", lambda: j_fig_condition(m, speed, cond, plt)),
                     ("J3_odor_change_heatmap.png", lambda: j_fig_heatmap(bvd, plt)),
                     ("J4_condition_comparisons.png", lambda: j_fig_conditions(cond, plt)),
                     ("J5_odors_overlaid_per_dataset.png", lambda: j_fig_overlay(m, speed, plt))):
        f = fn()
        f.savefig(OUT_J / name, dpi=130)
        plt.close(f)
    wdir = OUT_J / "J3_J4_by_window"
    wdir.mkdir(exist_ok=True)
    bvw, cvw = [], []
    for w, wl in WINDOWS:
        mw = _at_window(m, w)
        if w == "full" and not starved_covers(30.0):   # 10 s puffs: no starved whole-odor window
            mw = mw[~mw["starved"]]
        b_ = j_before_vs_during(mw).assign(window=w)
        c_ = j_conditions(mw).assign(window=w)
        bvw.append(b_)
        cvw.append(c_)
        figs = [(f"J3_odor_change_heatmap_{w}.png", lambda: j_fig_heatmap(b_, plt, wl))]
        if len(c_):
            figs.append((f"J4_condition_comparisons_{w}.png", lambda: j_fig_conditions(c_, plt, wl)))
        for name, fn in figs:
            f = fn()
            f.savefig(wdir / name, dpi=130)
            plt.close(f)
    bvw, cvw = pd.concat(bvw, ignore_index=True), pd.concat(cvw, ignore_index=True)
    bvw.to_csv(OUT_J / "J7_before_vs_during_by_window.csv", index=False)
    cvw.to_csv(OUT_J / "J7_condition_comparisons_by_window.csv", index=False)
    f = j_fig_windows(bvw, cvw, plt)
    f.savefig(OUT_J / "J7_change_by_odor_window.png", dpi=130)
    plt.close(f)
    _pooled(m, speed, plt)
    print(f"[odor] {len(m)} trials, {m['fly_id'].nunique()} flies -> {OUT_J}")


def _pooled(m, speed, plt):
    f, t = j_fig_pooled(m, speed, plt)
    f.savefig(OUT_J / "J8_starved_vs_unstarved_pooled.png", dpi=120)
    plt.close(f)
    t.to_csv(OUT_J / "J8_starved_vs_unstarved_pooled.csv", index=False)


def cmd_pooled(_a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _pooled(pd.read_csv(DATA / "abdomen_odor_trial_measures.csv"), _series("abd_speed"), plt)
    print(f"[pooled] -> {OUT_J / 'J8_starved_vs_unstarved_pooled.png'}")


# ============================================================= K: PER size & timing vs abdomen ====
CAT_COL = {ao.WITH: "#257de0", ao.HELD: "#f47230", ao.PER_FIRST: "#00b894", ao.ABD_FIRST: "#9fe3d1",
           ao.ALONE: "#f2a600", ao.OTHER: "#bbbbbb"}
CATS = [ao.WITH, ao.HELD, ao.PER_FIRST, ao.ABD_FIRST, ao.ALONE]
# stacked bars (user 2026-12-10): the two "just before / after" parts are at chance (K2), so they count as
# not tied to the abdomen and are drawn yellow with "alone"
NOT_TIED = "Not tied to the abdomen (alone, or abdomen only before / after)"
MERGE = {ao.PER_FIRST: NOT_TIED, ao.ABD_FIRST: NOT_TIED, ao.ALONE: NOT_TIED}
PLOT_CATS = [ao.WITH, ao.HELD, NOT_TIED]
CAT_COL[NOT_TIED] = "#f2a600"


def _is(g, c):
    return g["cat"].replace(MERGE).eq(c) if c == NOT_TIED else g["cat"].eq(c)


def _chance(g, c):
    return sum(ao.chance_of(g, k) for k in MERGE) if c == NOT_TIED else ao.chance_of(g, c)
KIND_LAB = {"extension": "extensions (PER)", "tuck": "PER retractions"}
def k_sets(cohort=COHORT) -> list:
    """Event sets for K. Odor10sP keeps its two sets; another cohort also gets trained and control
    on their own rows (trained vs control is its main question)."""
    sets = [("Sensitivity (4 cohorts)", lambda e: e["dataset"].isin(SENS)),
            (f"{cohort.label} (trained + control)", lambda e, ds=tuple(cohort.datasets): e["dataset"].isin(ds))]
    if cohort.key != "odor10sp":
        sets += [(f"{cohort.label} trained", lambda e, d=tuple(cohort.trainings): e["dataset"].isin(d)),
                 (f"{cohort.label} control", lambda e, d=tuple(cohort.controls): e["dataset"].isin(d))]
    return sets


SETS = k_sets()


def k_events() -> tuple[pd.DataFrame, dict]:
    ev = pd.read_csv(DATA / "abdomen_phase_events.csv")
    z = np.load(DATA / "abdomen_phase_event_speeds.npz")
    z = {k: z[k] for k in z.files}
    ev["row"] = np.arange(len(ev))                   # index into the triggered-speed arrays
    ev = ev[ev["dataset"].isin(DS_LABEL)].copy()
    ev["cat"] = ev["cls"].map(ao.split_category)
    tr = pd.read_csv(DATA / "abdomen_phase_trials.csv", usecols=["trial_key", "odor_on_s"])
    ev = ev.merge(tr, on="trial_key", how="left")
    disp = _series("disp")
    base = {k: ao.pre_odor_mean(disp[k], on, HZ) for k, on in zip(tr["trial_key"], tr["odor_on_s"]) if k in disp}
    ext = ev["kind"].eq("extension")
    ev["auc"] = np.nan
    ev["auc_above_rest"] = np.nan
    ev.loc[ext, "auc"] = [ao.extension_auc(disp[k], o, e, baseline=base[k], hz=HZ) if k in disp else np.nan
                          for k, o, e in ev.loc[ext, ["trial_key", "onset_s", "end_s"]].itertuples(index=False)]
    ev.loc[ext, "auc_above_rest"] = [ao.extension_auc(disp[k], o, e, baseline=0.0, hz=HZ) if k in disp else np.nan
                                     for k, o, e in ev.loc[ext, ["trial_key", "onset_s", "end_s"]]
                                     .itertuples(index=False)]
    return ev.reset_index(drop=True), z


def _cat_pcts(g):
    n = len(g)
    return {c: (100.0 * _is(g, c).sum() / n if n else np.nan, int(_is(g, c).sum())) for c in PLOT_CATS}


def _stacked_rows(ax, groups, labels, chance=None, show_n=True):
    for i, g in enumerate(groups):
        left = 0.0
        pc = _cat_pcts(g)
        for c in PLOT_CATS:
            w, k = pc[c]
            if not np.isfinite(w) or w <= 0:
                continue
            ax.barh(i, w, left=left, height=0.62, color=CAT_COL[c], edgecolor="white", linewidth=1.5)
            if w >= 6:
                ax.text(left + w / 2, i, f"{w:.0f}%\n(n={k})" if show_n else f"{w:.0f}%", ha="center",
                        va="center", fontsize=8, color=TEXT, fontweight="bold")
            left += w
        ax.text(101.5, i, f"n = {len(g)}\n{g['fly_id'].nunique()} flies", va="center", fontsize=8.5, color=TEXT2)
        if chance is not None and len(g):
            ax.plot(100 * chance(g).mean(), i - 0.42, "v", ms=8, color=TEXT, clip_on=False)
    ax.set_yticks(range(len(groups)), labels)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    _style(ax, "x")
    ax.spines["right"].set_visible(False)


def _cat_legend(fig, y, extra=True):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color=CAT_COL[c]) for c in PLOT_CATS]
    lab = list(PLOT_CATS)
    if extra:
        h.append(Line2D([], [], marker="v", ls="", color=TEXT, ms=8))
        lab.append("chance for blue (abdomen trace shifted in time)")
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.01, y), ncol=3, frameon=False, fontsize=9.5)


CAT_DEF = ("Blue: an abdomen movement starts within 1 s of the PER onset, or the abdomen is moving when the PER starts. "
           "Orange: the PER starts while the abdomen is curled and still.\nYellow: not tied to the abdomen -- no "
           "abdomen movement from 1 s before to 1 s after the PER, or the abdomen moves only just before / just after "
           "it\n(those two timings are no more common than chance, K2).")


def k1(ev, plt):
    fig, axes = plt.subplots(1, 2, figsize=(20, 6.5))
    fig.subplots_adjust(top=0.7, bottom=0.1, left=0.1, right=0.95, wspace=0.18)
    for ax, kind in zip(axes, ("extension", "tuck")):
        groups = [ev[ev["kind"].eq(kind) & ev["dataset"].eq(d)] for d, _ in DATASETS]
        _stacked_rows(ax, groups, [lab for _, lab in DATASETS], chance=lambda g: ao.chance_of(g, ao.WITH))
        ax.set_title(KIND_LAB[kind], loc="left", fontsize=12, fontweight="bold", color=TEXT)
        ax.set_xlabel(f"% of {KIND_LAB[kind]}", color=TEXT2)
    axes[1].set_yticklabels([])
    _title(fig, "When the proboscis moves, is the abdomen moving with it?", CAT_DEF, y=0.99)
    _cat_legend(fig, 0.83)
    return fig


def k_vs_chance(ev) -> pd.DataFrame:
    rows = []
    for name, sel in SETS:
        for kind in ("extension", "tuck"):
            g = ev[sel(ev) & ev["kind"].eq(kind)]
            for c in PLOT_CATS:
                obs = _is(g, c).astype(float)
                ch = _chance(g, c)
                d = (obs - ch).groupby(g["fly_id"]).mean()
                rr = pooled_rate_ci(g.assign(_y=obs), value="_y")
                rows.append(dict(set=name, kind=kind, category=c, n_events=len(g), n_flies=g["fly_id"].nunique(),
                                 observed_pct=rr["rate"], ci_lo=rr["ci_lo"], ci_hi=rr["ci_hi"],
                                 chance_pct=100 * ch.mean(), ratio=rr["rate"] / (100 * ch.mean()) if ch.mean() else
                                 np.nan, p_signflip=sign_flip_test(d.to_numpy(), seed=0)["p"]))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p_signflip"].to_numpy())
    return t


def k2(t, plt):
    fig, axes = plt.subplots(len(SETS), 2, figsize=(18, 4.75 * len(SETS)), sharex=True, squeeze=False)
    fig.subplots_adjust(top=1 - 0.2 * 2 / len(SETS), bottom=0.08 * 2 / len(SETS), left=0.17, right=0.92,
                        hspace=0.3, wspace=0.16)
    for r_, (name, _) in enumerate(SETS):
        for c_, kind in enumerate(("extension", "tuck")):
            ax = axes[r_, c_]
            g = t[t["set"].eq(name) & t["kind"].eq(kind)].set_index("category")
            for i, c in enumerate(PLOT_CATS):
                r = g.loc[c]
                ax.plot([r.ci_lo, r.ci_hi], [i, i], color=CAT_COL[c], lw=3, solid_capstyle="round")
                ax.plot(r.observed_pct, i, "o", ms=10, color=CAT_COL[c], mec="white")
                ax.plot(r.chance_pct, i, "|", ms=18, mew=2.5, color=TEXT)
                verdict = ("MORE than chance" if r.observed_pct > r.chance_pct else "LESS than chance") \
                    if r.p_holm < 0.05 else "n.s. vs chance"
                ax.text(max(r.ci_hi, r.chance_pct) + 1.5, i, f"{r.observed_pct:.0f}% vs {r.chance_pct:.0f}%: "
                        f"{verdict}\n(Holm p {_p(r.p_holm)})", va="center", fontsize=8.5, color=TEXT)
            ax.set_yticks(range(len(PLOT_CATS)), [c.replace(" (", "\n(") for c in PLOT_CATS] if c_ == 0 else [])
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            _style(ax, "x")
            ax.spines["right"].set_visible(False)
            ax.set_title(f"{name} · {KIND_LAB[kind]} (n = {int(g['n_events'].iloc[0])})", loc="left",
                         fontsize=11, fontweight="bold", color=TEXT)
            if r_ == len(SETS) - 1:
                ax.set_xlabel("% of events", color=TEXT2)
    _title(fig, "Is each kind of PER–abdomen timing real, or what you'd get by chance?",
           "Dot + bar: observed % (pooled, fly-clustered 95 % CI). Black tick: chance = the same PERs against that "
           "trial's abdomen movements shifted to random times (100 shifts).\nTest: per fly, observed − chance, "
           f"sign-flip across flies, Holm across all {len(t)} rows.\nYellow merges PER alone with the two 'abdomen only "
           "just before / after' timings.", y=1 - 0.03 * 2 / len(SETS))
    return fig


def _gee_bin(df, y, x):
    import warnings
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df[[y, x, "fly_id"]].dropna()
    lv = d.groupby(x)[y].mean() if d[x].nunique() <= 2 else d[y].agg(["mean"])
    if d[x].nunique() < 2 or ((lv == 0) | (lv == 1)).any():
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.gee(f"{y} ~ {x}", "fly_id", d.astype({y: float, x: float}), family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
    return float(r.params.iloc[1]), float(r.pvalues.iloc[1])


def k_size_tests(ev) -> pd.DataFrame:
    rows = []
    e0 = ev[ev["kind"].eq("extension") & np.isfinite(ev["auc"]) & (ev["auc"] > 0)]
    for name, sel in SETS:
        for subset in ("all extensions", "top 70 % by AUC"):
            g = e0[sel(e0)]
            if subset != "all extensions":
                g = g[ao.top_fraction(g["auc"].to_numpy(), 0.7)]
            g = g.assign(big=ao.above_mean(g["auc"].to_numpy()).astype(float),
                         log_auc=np.log10(g["auc"].to_numpy()))
            for c in CATS + [NOT_TIED]:
                y = _is(g, c).astype(float)
                gg = g.assign(_y=y)
                small, big = gg[gg["big"].eq(0)], gg[gg["big"].eq(1)]
                coef, p = _gee_bin(gg, "_y", "big")
                coef_l, p_l = _gee_bin(gg, "_y", "log_auc")
                # chance-corrected: does (observed - chance) per PER differ between big and small?
                ex, p_ex = _gee(gg.assign(_ex=100 * (y - _chance(gg, c)), _b=gg["big"].map({0.0: "small",
                                                                                                1.0: "big"})),
                                "_ex", "_b", "small")
                rows.append(dict(set=name, subset=subset, category=c, mean_auc=g["auc"].mean(),
                                 n_small=len(small), n_big=len(big), pct_small=100 * small["_y"].mean(),
                                 pct_big=100 * big["_y"].mean(),
                                 chance_small=100 * _chance(small, c).mean(),
                                 chance_big=100 * _chance(big, c).mean(),
                                 dur_small_s=(small["end_s"] - small["onset_s"]).median(),
                                 dur_big_s=(big["end_s"] - big["onset_s"]).median(), log_odds_big_vs_small=coef, p_big_vs_small=p,
                                 log_odds_per_10x_auc=coef_l, p_log_auc=p_l,
                                 excess_small=100 * (small["_y"] - _chance(small, c)).mean(),
                                 excess_big=100 * (big["_y"] - _chance(big, c)).mean(),
                                 excess_big_minus_small=ex, p_excess=p_ex))
    t = pd.DataFrame(rows)
    t["p_big_vs_small_holm"] = holm(t["p_big_vs_small"].to_numpy())
    t["p_log_auc_holm"] = holm(t["p_log_auc"].to_numpy())
    t["p_excess_holm"] = holm(t["p_excess"].to_numpy())
    return t


def k_auc_fig(ev, tests, subset, plt):
    e0 = ev[ev["kind"].eq("extension") & np.isfinite(ev["auc"]) & (ev["auc"] > 0)]
    nr = (len(SETS) + 1) // 2                          # two panels per row
    fig, axes = plt.subplots(nr, 2, figsize=(23, 8.6 if nr == 1 else 6.4 * nr + 3.2), sharey=False, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(SETS):]:
        ax.axis("off")
    fig.subplots_adjust(top=0.6 if nr == 1 else 0.82, bottom=0.08 if nr == 1 else 0.04, left=0.08, right=0.94,
                        wspace=0.42, hspace=0.35)
    for ax, (name, sel) in zip(axes, SETS):
        g = e0[sel(e0)]
        if subset != "all extensions":
            g = g[ao.top_fraction(g["auc"].to_numpy(), 0.7)]
        b = ao.mean_relative_bins(g["auc"].to_numpy())
        groups = [g[b == lab] for lab in ao.BIN_LABELS] + [g[~ao.above_mean(g["auc"].to_numpy())],
                                                           g[ao.above_mean(g["auc"].to_numpy())]]
        mean = g["auc"].mean()
        labs = [f"{lab}" for lab in ao.BIN_LABELS] + [f"all below the mean", f"all at / above the mean"]
        _stacked_rows(ax, groups, labs, chance=lambda gg: ao.chance_of(gg, ao.WITH))
        ax.axhline(3.5, color="#555555", lw=1)
        t = tests[tests["set"].eq(name) & tests["subset"].eq(subset)].set_index("category")
        ax.set_title(f"{name} · mean AUC = {mean:.2f} eye-width·s\nbig vs small: with abdomen "
                     f"{t.loc[ao.WITH, 'pct_small']:.0f} → {t.loc[ao.WITH, 'pct_big']:.0f} % (Holm p "
                     f"{_p(t.loc[ao.WITH, 'p_big_vs_small_holm'])}); not tied {t.loc[NOT_TIED, 'pct_small']:.0f} → "
                     f"{t.loc[NOT_TIED, 'pct_big']:.0f} % (Holm p {_p(t.loc[NOT_TIED, 'p_big_vs_small_holm'])})",
                     loc="left", fontsize=10.5, fontweight="bold", color=TEXT)
        ax.set_xlabel("% of extensions in the bin", color=TEXT2)
    what = ("every extension (before, during and after the odor)" if subset == "all extensions"
            else "the largest 70 % of extensions by AUC (smallest 30 % dropped, mean recomputed)")
    _title(fig, f"Are bigger PERs less tied to the abdomen? — {what}",
           "AUC = area of the proboscis distance above the trial's pre-odor MEAN, from extension onset to end "
           "(eye widths × s). Bins are multiples of the mean AUC in each panel.\nBottom two rows: every extension "
           "below vs at/above the mean; test: GEE clustered by fly, Holm across the size table. Segments: % (count).\n"
           + CAT_DEF, y=0.995)
    _cat_legend(fig, 0.735 if nr == 1 else 0.885)
    return fig


def k5(tests, plt):
    cats = (ao.WITH, ao.HELD, NOT_TIED)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.6), sharey=True)
    fig.subplots_adjust(top=0.74, bottom=0.12, left=0.15, right=0.95, wspace=0.22)
    combos = [(s, sub) for s, _ in SETS for sub in ("all extensions", "top 70 % by AUC")]
    for ax, cat in zip(axes, cats):
        for i, (s, sub) in enumerate(combos):
            r = tests[tests["set"].eq(s) & tests["subset"].eq(sub) & tests["category"].eq(cat)].iloc[0]
            ax.plot([r.pct_small, r.pct_big], [i, i], color="#cccccc", lw=2, zorder=1)
            ax.plot(r.pct_small, i - 0.12, "o", ms=10, color="#bdbdbd", mec="white", zorder=2,
                    label="below the mean AUC (small)" if i == 0 else None)
            ax.plot(r.pct_big, i + 0.12, "o", ms=10, color=CAT_COL[cat], mec=TEXT, zorder=3,
                    label="at / above the mean AUC (big)" if i == 0 else None)
            ax.plot(r.chance_small, i - 0.12, "|", ms=14, mew=2, color="#9a9a9a", zorder=2,
                    label="chance, small" if i == 0 else None)
            ax.plot(r.chance_big, i + 0.12, "|", ms=14, mew=2.4, color=TEXT, zorder=2,
                    label="chance, big" if i == 0 else None)
            hi_row = min(r.pct_small, r.pct_big, r.chance_small, r.chance_big) > 40   # dots on the right: label left
            ax.text(1 if hi_row else 99, i, f"raw: Holm p {_p(r.p_big_vs_small_holm)}\nvs chance: Holm p "
                    f"{_p(r.p_excess_holm)}\nn {r.n_small} / {r.n_big}", va="center", ha="left" if hi_row else "right",
                    fontsize=8, color=TEXT, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
        ax.set_yticks(range(len(combos)), [f"{s}\n{sub}" for s, sub in combos], fontsize=9)
        ax.set_ylim(len(combos) - 0.5, -0.5)
        ax.set_xlim(0, 100)
        ax.set_title(cat, loc="left", fontsize=11, fontweight="bold", color=TEXT)
        ax.set_xlabel("% of extensions", color=TEXT2)
        _style(ax, "x")
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=4)
    _title(fig, "Small vs big PERs (split at the mean AUC): how often the abdomen is involved, and what chance predicts",
           "Dots: observed %; ticks: chance (abdomen movements shifted to random times) for the same PERs. Big PERs "
           "last longer, so by chance alone they overlap more abdomen movements.\nTest: GEE clustered by fly, big vs "
           "small on the raw % and on (observed − chance) per PER, Holm across the whole size table (K_size_tests.csv also has AUC as a continuous predictor and "
           "median durations).", y=0.97)
    return fig


def k6(ev, plt):
    from per_abdomen_phase import STARVED_SET, _score_bin  # noqa: F401  (same bins as F8)
    st = pd.read_csv(DATA / "abdomen_phase_scored_trials.csv", usecols=["trial_key", "model_bin", "human_bin", "set"])
    e = ev[ev["window"].eq("during odor") & ev["kind"].eq("extension")].merge(st, on="trial_key")
    panels = [("model_bin", "Sensitivity (pre-test + testing)", "Sensitivity · model scores (every trial)"),
              ("model_bin", STARVED_SET, f"{LBL} · model scores"),
              ("human_bin", "Sensitivity (pre-test + testing)", "Sensitivity · your blinded scores (subset)")]
    bins = [("-1/0/1", "score −1 / 0 / 1"), ("2", "score 2"), (">=3", "score ≥ 3")]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10.5))
    fig.subplots_adjust(top=0.73, bottom=0.07, left=0.13, right=0.88, hspace=0.45)
    for ax, (src, s, title) in zip(axes, panels):
        g0 = e[e["set"].eq(s)].dropna(subset=[src])
        _stacked_rows(ax, [g0[g0[src].eq(b)] for b, _ in bins], [lab for _, lab in bins],
                      chance=lambda gg: ao.chance_of(gg, ao.WITH))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
    axes[-1].set_xlabel("% of extensions during the odor", color=TEXT2)
    _title(fig, "F8 split into the timing categories: extensions during the odor, by the trial's score",
           CAT_DEF, y=0.99)
    _cat_legend(fig, 0.81)
    return fig


def _swap_null(P, A, flies, norm, rise, rng, n_perm=5000):
    """Lead (s) when each fly's abdomen and proboscis curves are swapped at random: the no-lead null.
    Returns (null leads, two-sided p = share with |lead| >= |observed|)."""
    uf, inv = np.unique(flies, return_inverse=True)
    F, T = len(uf), P.shape[1]
    SP, SA, CP, CA = (np.zeros((F, T)) for _ in range(4))
    np.add.at(SP, inv, np.nan_to_num(P))
    np.add.at(SA, inv, np.nan_to_num(A))
    np.add.at(CP, inv, np.isfinite(P))
    np.add.at(CA, inv, np.isfinite(A))
    obs = rise(norm(SP.sum(0) / CP.sum(0))) - rise(norm(SA.sum(0) / CA.sum(0)))
    null = np.empty(n_perm)
    for i in range(n_perm):
        sw = rng.random(F) < 0.5
        sp = np.where(sw[:, None], SA, SP).sum(0) / np.where(sw[:, None], CA, CP).sum(0)
        sa = np.where(sw[:, None], SP, SA).sum(0) / np.where(sw[:, None], CP, CA).sum(0)
        null[i] = rise(norm(sp)) - rise(norm(sa))
    ok = np.isfinite(null)
    p = (np.sum(np.abs(null[ok]) >= abs(obs) - 1e-12) + 1) / (ok.sum() + 1)
    return null[ok], float(p)


def k7(ev, z, plt):
    from per_abdomen_findings_figs import X, _norm, _rise
    fig, axes = plt.subplots(1, len(SETS), figsize=(7 * len(SETS), 5.8), sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(top=0.73, left=0.07 * 2 / len(SETS), right=0.98, bottom=0.13, wspace=0.08)
    win = (X >= -2.5) & (X <= 2.5)
    rng = np.random.default_rng(0)
    rows = []
    for ax, (name, sel) in zip(axes, SETS):
        g = ev[sel(ev) & ev["kind"].eq("tuck") & ev["cat"].eq(ao.WITH)]
        idx, flies = g["row"].to_numpy(), g["fly_id"].to_numpy()
        P, A = z["per"][idx], z["abd"][idx]
        nP, nA = _norm(np.nanmean(P, 0)), _norm(np.nanmean(A, 0))
        lead = _rise(nP) - _rise(nA)
        uf = np.unique(flies)
        pos = {f: np.where(flies == f)[0] for f in uf}
        boots = []
        for _ in range(1000):
            ix = np.concatenate([pos[f] for f in rng.choice(uf, len(uf))])
            boots.append(_rise(_norm(np.nanmean(P[ix], 0))) - _rise(_norm(np.nanmean(A[ix], 0))))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        null, p_swap = _swap_null(P, A, flies, _norm, _rise, rng)
        n_lo, n_hi = np.nanpercentile(null, [2.5, 97.5])
        rows.append(dict(set=name, n_retractions=len(g), n_flies=len(uf), abdomen_lead_s=lead, ci_lo=lo, ci_hi=hi,
                         chance_lo=n_lo, chance_hi=n_hi, p_swap=p_swap, n_perm=len(null)))
        ax.plot(X[win], nA[win], color=BLUE, lw=2.6, label="abdomen speed")
        ax.plot(X[win], nP[win], color=ORANGE, lw=2.6, label="proboscis speed (PER retraction)")
        ax.axhline(20, color="#bbbbbb", lw=0.8, ls=":")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axvline(0, color="#999999", lw=1, ls="--")
        ta, tp = _rise(nA), _rise(nP)
        for tt, col in ((ta, BLUE), (tp, ORANGE)):
            ax.plot(tt, 20, "o", ms=9, color=col, mec="white", mew=1.5, zorder=4)
        ax.annotate("", xy=(tp, 12), xytext=(ta, 12), arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.3))
        word = "earlier" if lead >= 0 else "later"
        ax.text(-2.45, 50, f"abdomen starts {abs(lead):.2f} s {word}\n(95 % CI {lo:.2f} to {hi:.2f} s)\n"
                f"chance: {n_lo:+.2f} to {n_hi:+.2f} s\npermutation p {'< ' + format(1 / (len(null) + 1), '.4f') if p_swap <= 1 / (len(null) + 1) else '= ' + format(p_swap, '.4f')}",
                ha="left", va="bottom", fontsize=10.5, color=TEXT, fontweight="bold")
        ax.set_title(f"{name}  ·  n = {len(g)} coupled PER retractions, {len(uf)} flies", loc="left", fontsize=11,
                     color=TEXT, fontweight="bold")
        ax.set_xlabel("time from PER retraction onset (s)", color=TEXT2)
        _style(ax, "y")
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("speed, % of its own peak\n(0 = baseline 2–3 s before)", color=TEXT2, fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=10, loc="upper right")
    _title(fig, "PER retractions: which moves first, the abdomen or the proboscis?",
           "Coupled PER retractions only (abdomen moving with the retraction — the blue category). Each speed is scaled "
           "to its own peak so the two share one axis.\nDots: where each curve passes 20 % of its peak; CI from "
           "resampling flies. Same method as F5 for extensions.\nChance: if neither led, the two curves would be "
           "interchangeable -- the abdomen and proboscis curves are swapped at random, fly by fly (5000 times);\n"
           "p = share of swaps with a lead at least as large either way.", y=0.97)
    return fig, pd.DataFrame(rows)


def cmd_size(_a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT_K.mkdir(parents=True, exist_ok=True)
    ev, z = k_events()
    ev.drop(columns=[c for c in ev.columns if c.startswith("null_")]).to_csv(DATA / "abdomen_phase_events_auc.csv",
                                                                             index=False)
    t2 = k_vs_chance(ev)
    t2.to_csv(OUT_K / "K2_timing_categories_vs_chance.csv", index=False)
    ts = k_size_tests(ev)
    ts.to_csv(OUT_K / "K_size_tests.csv", index=False)
    counts = []
    for name, sel in SETS:
        e0 = ev[sel(ev) & ev["kind"].eq("extension") & (ev["auc"] > 0)]
        for subset in ("all extensions", "top 70 % by AUC"):
            g = e0 if subset == "all extensions" else e0[ao.top_fraction(e0["auc"].to_numpy(), 0.7)]
            g = g.assign(auc_bin=ao.mean_relative_bins(g["auc"].to_numpy()))
            c = g.groupby(["auc_bin", "cat"]).size().unstack(fill_value=0)
            c.insert(0, "n", c.sum(1))
            counts.append(c.reset_index().assign(set=name, subset=subset, mean_auc=g["auc"].mean()))
    pd.concat(counts).to_csv(OUT_K / "K3_K4_counts_per_auc_bin.csv", index=False)
    figs = [("K1_timing_categories_split.png", lambda: k1(ev, plt)),
            ("K2_timing_categories_vs_chance.png", lambda: k2(t2, plt)),
            ("K3_auc_bins_all_extensions.png", lambda: k_auc_fig(ev, ts, "all extensions", plt)),
            ("K4_auc_bins_top70pct.png", lambda: k_auc_fig(ev, ts, "top 70 % by AUC", plt)),
            ("K5_small_vs_big_PER.png", lambda: k5(ts, plt)),
            ("K6_F8_by_timing_category.png", lambda: k6(ev, plt))]
    for name, fn in figs:
        f = fn()
        f.savefig(OUT_K / name, dpi=130)
        plt.close(f)
    f, t7 = k7(ev, z, plt)
    f.savefig(OUT_K / "K7_abdomen_vs_PER_retraction_lead.png", dpi=130)
    plt.close(f)
    t7.to_csv(OUT_K / "K7_abdomen_vs_PER_retraction_lead.csv", index=False)
    print(f"[size] {len(ev)} events -> {OUT_K}")


def main(argv=None) -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest="cmd", required=True)
    sub.add_parser("odor").set_defaults(fn=cmd_odor)
    sub.add_parser("pooled").set_defaults(fn=cmd_pooled)
    sub.add_parser("size").set_defaults(fn=cmd_size)
    a = ap_.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
