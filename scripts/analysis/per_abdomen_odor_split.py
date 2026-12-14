#!/usr/bin/env python3
"""J2 (starved vs unstarved, per odor) redrawn as separate mean / median figures, with and without
every trial, for the abdomen and for the PER, in 0.1 s bins, smoothed and unsmoothed (user 2026-12-10).
Hand-run.

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_odor_split.py build [--workers 8]
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_odor_split.py plot

Trials: starved = IAA-Odor10sP Training + Control testing; unstarved = the four Sensitivity cohorts'
pre-test (day-window flies) -- the J2 set (trials with abdomen tracking).

Signals, per 40 fps frame, then averaged into 0.1 s bins (4 frames) per trial:
* PER = the production PER value (eye->tip distance x angle multiplier, main YOLO model) minus the
  fly's pre-odor rest, in eye widths (negative = pulled in past rest);
* abdomen speed = the same speed J2 uses (abdomen_phase.movement_table: bend median-filtered over
  0.1 s, |d bend / dt|, 0.1 s mean), deg/s.
"smoothed" = each trial's 0.1 s series then gets a 0.5 s centred running mean (as in J2);
"unsmoothed" = the 0.1 s bins as they are.

Mean = mean over all trials (pooled). Median = median over all trials in each 0.1 s bin (as J2). The
per-fly median-then-mean was tried and dropped (user 2026-12-10): each fly has one trial per odor (two
for starved IAA), so it equals the mean exactly. Shading = the real odor: 10 s for the starved
Odor10sP flies, 30 s for the unstarved Sensitivity pre-test.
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

from per_analysis import abdomen_coupling as ac  # noqa: E402
from per_analysis import abdomen_odor as ao  # noqa: E402
from per_analysis import abdomen_phase as ap  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from per_analysis.cohort import COHORT  # noqa: E402
from per_abdomen_odor import LBL, ODOR10SP, STARVED_S  # noqa: E402

STARVED = ODOR10SP          # the PER_COHORT starved Training + Control pair (IAA-Odor10sP by default)
IS_O10 = COHORT.key == "odor10sp"

DATA = td.RESULTS_ROOT / "_data"
OUT = td.RESULTS_ROOT / "J_abdomen_during_odor" / "J6_J2_split_mean_median"
RAW = DATA / "abdomen_odor_raw_windows.npz"
PRE, POST, FPS, BIN, SMOOTH = 10.0, 35.0, 40.0, 4, 5   # window (s), fps, frames per 0.1 s bin, bins per 0.5 s
TEXT, TEXT2, INDIV = "#191919", "#666666", "#8a8a8a"
STAT_COL = {"mean": "#257de0", "median": "#f47230"}
SIG = {"abdomen": ("abdomen speed (deg/s)", "Abdomen speed"),
       "per": ("PER: proboscis above rest (eye widths)", "PER (proboscis above rest)")}


def _j2_index() -> pd.DataFrame:
    from per_abdomen_odor import ODOR10SP, SENS
    from per_abdomen_phase import build_index
    keep = pd.read_csv(DATA / "abdomen_phase_trials.csv", usecols=["trial_key"])["trial_key"]
    idx = build_index()
    # Sensitivity: naive pre-test (J2/J6) and the post-exposure test (J9 dataset view; user 2026-12-10)
    j2 = idx["dataset"].isin(ODOR10SP) | (idx["dataset"].isin(SENS) & idx["phase"].isin(["pretest", "testing"]))
    if not IS_O10:          # other cohorts: only their own Training + Control pair (the trained-vs-control set)
        j2 = idx["dataset"].isin(ODOR10SP)
    return idx[j2 & idx["trial_key"].isin(set(keep))].reset_index(drop=True)


def one_trial(row: dict):
    from per_analysis.tucks import _mode
    try:
        d = td.read_signals(row["distances_path"])
    except Exception:  # noqa: BLE001
        return None
    fps, on, eye = float(row["fps"]), float(row["odor_on_s"]), float(row["eye_px"])
    if abs(fps - FPS) > 0.5 or not (eye > 0):
        return None
    per = td.per_signal(d)
    sm = ac._smooth(per, fps)
    pre = sm[: int(on * fps)]
    rest = _mode(pre[np.isfinite(pre)]) if np.isfinite(pre).sum() > fps else np.nan
    per_eu = (per - rest) / eye
    gdir = td.ABDOMEN_ROOT / row["dataset"] / row["batch"] / "geometry" / Path(row["distances_path"]).parent.name
    g = ac.match_geometry_fly((float(np.nanmedian(d["x_class0"])), float(np.nanmedian(d["y_class0"]))),
                              gdir, row["fly_number"])
    ab = ac.load_abdomen(g, fps=fps) if g is not None else None
    speed = np.full(len(per), np.nan)
    dist = np.full(len(per), np.nan)
    if ab is not None and np.isfinite(ab["bend"]).mean() >= 0.5:
        _moves, _rest, sp = ap.movement_table(ab["t"], ab["bend"])
        speed = np.interp(np.arange(len(per)) / fps, ab["t"], sp, left=np.nan, right=np.nan)
        # tip distance from the fly's resting tip (geometry table), in eye widths like PER; frames
        # without a tip stay NaN (np.interp would bridge them, so map by frame instead)
        tf = np.rint(ab["t"] * fps).astype(int)
        ok = (tf >= 0) & (tf < len(per))
        dist[tf[ok]] = ab["tip_disp"][ok] / eye
    w = lambda x: ao.align_to_onset(x, on, PRE, POST, fps).astype(np.float32)  # noqa: E731
    return row["trial_key"], w(per_eu), w(speed), w(dist)


def cmd_build(a) -> None:
    from concurrent.futures import ProcessPoolExecutor
    idx = _j2_index()
    print(f"[build] {len(idx)} J2 trials")
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(one_trial, idx.to_dict("records"), chunksize=8) if r is not None]
    np.savez_compressed(RAW, keys=np.array([r[0] for r in res]), per=np.array([r[1] for r in res]),
                        abdomen=np.array([r[2] for r in res]), abd_dist=np.array([r[3] for r in res]))
    print(f"[build] {len(res)} trials -> {RAW}")


# ------------------------------------------------------------------------------------- plots ----
def _style(ax):
    ax.spines[["top"]].set_visible(False)
    for s in ("left", "bottom", "right"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.grid(axis="y", color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)


def _panels(m, raw, sig, smooth):
    from per_abdomen_odor import ODORS
    sets = [("starved (Odor10sP trained + control, testing)", m["dataset"].str.startswith("IAA-Odor10sP")),
            ("unstarved (4 Sensitivity cohorts, pre-test)", m["phase"].eq("pretest"))]
    pos = {k: i for i, k in enumerate(raw["keys"])}
    out, durs = {}, {}
    for lab, sel in sets:
        durs[lab] = float(np.round(np.nanmedian(m.loc[sel, "odor_dur_s"])))
        for o, olab in ODORS:
            g = m[sel & m["odor"].eq(o) & m["trial_key"].isin(pos)]
            A = ao.bin_rows(raw[sig][[pos[k] for k in g["trial_key"]]].astype(float), BIN, "mean") if len(g) \
                else np.empty((0, 0))
            if smooth and len(g):
                A = pd.DataFrame(A.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T
            out[(lab, o)] = (olab, A, g["fly_id"].to_numpy(), len(g), g["fly_id"].nunique())
    return [s[0] for s in sets], [o for o, _ in ODORS], out, durs


def _agg(A, flies, stat):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(A, 0) if stat == "mean" else np.nanmedian(A, 0)


def fig_split(m, raw, sig, stat, smooth, with_trials, plt):
    rows, odors, P, durs = _panels(m, raw, sig, smooth)
    T = int(round((PRE + POST) * FPS)) // BIN
    x = (np.arange(T) * BIN + (BIN - 1) / 2) / FPS - PRE
    aggs = {key: _agg(A, f, stat) if n else None for key, (_, A, f, n, _nf) in P.items()}
    fin = np.concatenate([v[np.isfinite(v)] for v in aggs.values() if v is not None])
    lo_r, hi_r = (min(0.0, fin.min()), fin.max())
    pad = 0.08 * (hi_r - lo_r)
    ylim_r = (lo_r - (pad if lo_r < 0 else 0), hi_r + pad)
    if with_trials:
        allv = np.concatenate([A.ravel() for (_, A, _, n, _) in P.values() if n])
        allv = allv[np.isfinite(allv)]
        ylim_l = (min(0.0, np.percentile(allv, 0.5)), np.percentile(allv, 99.5))
    fig, axes = plt.subplots(2, len(odors), figsize=(34, 11), sharex=True)
    fig.subplots_adjust(top=0.76, bottom=0.07, left=0.04, right=0.965, hspace=0.3, wspace=0.12)
    for r_, lab in enumerate(rows):
        for c_, o in enumerate(odors):
            ax = axes[r_, c_]
            olab, A, flies, n, nf = P[(lab, o)]
            if not n:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{olab}\nno trials", ha="center", va="center", color=TEXT2, transform=ax.transAxes)
                continue
            ax.axvspan(0, durs[lab], color="#f6e7c8", lw=0, zorder=0)
            if sig == "per":
                ax.axhline(0, color="#999999", lw=0.8, zorder=1)
            tgt = ax
            if with_trials:
                for row in A:
                    ax.plot(x, row, color=INDIV, lw=0.45 if smooth else 0.35, alpha=0.18, zorder=1)
                ax.set_ylim(*ylim_l)
                tgt = ax.twinx()
                tgt.spines[["top"]].set_visible(False)
                tgt.spines["right"].set_color(STAT_COL[stat])
                tgt.tick_params(axis="y", colors=STAT_COL[stat], labelsize=8.5)
                if c_ != len(odors) - 1:
                    tgt.set_yticklabels([])
            tgt.plot(x, aggs[(lab, o)], color=STAT_COL[stat], lw=2.0 if smooth else 1.3, zorder=3)
            tgt.set_ylim(*ylim_r)
            ax.set_xlim(-PRE, POST)
            _style(ax)
            if c_:
                ax.set_yticklabels([])
            ax.set_title(f"{olab}  ·  {n} trials, {nf} flies", loc="left", fontsize=10, color=TEXT, fontweight="bold")
            if r_ == 1:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        axes[r_, 0].annotate(f"{lab}  —  odor {durs[lab]:.0f} s (shaded)", xy=(0, 1.2), xycoords="axes fraction",
                             fontsize=12, fontweight="bold", color=TEXT)
    ylab, name = SIG[sig]
    how = ("mean over all trials" if stat == "mean" else
           "median over all trials in each 0.1 s bin (the typical trial)")
    tb = "0.1 s bins, smoothed (0.5 s running mean)" if smooth else "0.1 s bins, unsmoothed"
    if with_trials:
        fig.text(0.008, 0.42, f"{ylab}, each trial (grey, LEFT axis)", rotation=90, color=TEXT2, fontsize=10,
                 va="center")
        fig.text(0.99, 0.42, f"{stat} (RIGHT axis)", rotation=90, color=STAT_COL[stat], fontsize=10, va="center")
        trials_txt = f"Grey: each trial, on the left axis; {stat} on its own right axis."
    else:
        fig.text(0.008, 0.42, ylab, rotation=90, color=TEXT2, fontsize=10, va="center")
        trials_txt = "No individual trials."
    fig.suptitle(f"{name}, starved vs unstarved, per odor — {stat.upper()} · {tb}", fontsize=15, color=TEXT,
                 fontweight="bold", x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.95, f"{stat.capitalize()} = {how}. {trials_txt}\nEach trial is averaged into 0.1 s bins "
             "(4 video frames)" + (", then smoothed with a 0.5 s running mean" if smooth else ", no smoothing")
             + ". Shaded: the odor (10 s starved, 30 s Sensitivity). "
             + ("Abdomen speed = the J2 speed (deg/s)." if sig == "abdomen" else
                "PER = production PER value (main YOLO model) minus the fly's pre-odor rest, in eye widths."),
             fontsize=10, color=TEXT2, ha="left", va="top")
    return fig

def fig_explain(m, raw, plt, sig="abdomen"):
    """Why the median is the median across trials, not per fly then mean (user 2026-12-10): the
    three statistics on real data, plus every trial's value at one moment."""
    import warnings
    _rows, _odors, P, _d = _panels(m, raw, sig, True)
    per = sig == "per"
    unit = "eye widths" if per else "deg/s"
    ylab = SIG[sig][0]
    lab_s = "starved (Odor10sP trained + control, testing)"
    lab_u = "unstarved (4 Sensitivity cohorts, pre-test)"
    T = int(round((PRE + POST) * FPS)) // BIN
    x = (np.arange(T) * BIN + (BIN - 1) / 2) / FPS - PRE
    PURPLE = "#7b3fa0"
    fig = plt.figure(figsize=(22, 13.5))
    gs = fig.add_gridspec(2, 3, top=0.77, bottom=0.07, left=0.05, right=0.985, hspace=0.42, wspace=0.2,
                          width_ratios=[1.15, 1.15, 1])
    cases = [(lab_s, "citral-1", "Citral, starved flies", gs[0, 0]),
             (lab_s, "isoamylacetate-1", "IAA, starved flies (the only odor with 2 trials per fly)", gs[0, 1]),
             (lab_u, "citral-1", "Citral, unstarved naive flies (30 s odor)", gs[1, 0]),
             (lab_u, "ethylbutyrate-1", "Ethyl butyrate, unstarved naive flies (30 s odor)", gs[1, 1])]
    for lab, o, title, g in cases:
        olab, A, flies, n, nf = P[(lab, o)]
        ax = fig.add_subplot(g)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, md = np.nanmean(A, 0), np.nanmedian(A, 0)
            fm = ao.fly_median_then_mean(A, flies, bin_k=1)
        dur = 10.0 if lab == lab_s else 30.0
        ax.axvspan(0, dur, color="#f6e7c8", lw=0, zorder=0)
        ax.plot(x, mu, color=STAT_COL["mean"], lw=4.5, zorder=2)
        ax.plot(x, fm, color=PURPLE, lw=1.6, ls=(0, (4, 2.5)), zorder=3)
        ax.plot(x, md, color=STAT_COL["median"], lw=2.2, zorder=4)
        ax.set_xlim(-PRE, POST)
        if per:
            ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        else:
            ax.set_ylim(0, None)
        _style(ax)
        ax.set_title(f"{title}\n{n} trials from {nf} flies = {n / nf:.0f} trial(s) per fly", loc="left",
                     fontsize=11, fontweight="bold", color=TEXT)
        ax.set_ylabel(ylab, color=TEXT2)
        ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        gap = float(np.nanmax(np.abs(fm - mu)))
        ax.text(0.99, 0.97, f"biggest gap, per-fly median vs mean: {gap:.3g} {unit}"
                + ("  (identical)" if gap < 1e-9 else ""), transform=ax.transAxes, ha="right", va="top",
                fontsize=9.5, color=PURPLE)
    # right column: every trial's value at one quiet moment
    moments = (((lab_s, "isoamylacetate-1", 9.0, "starved, IAA: 9 s after onset (mean PER peak)"),
                (lab_u, "isoamylacetate-1", 2.0, "unstarved, IAA: 2 s after onset (mean PER dip)")) if per else
               ((lab_s, "citral-1", -5.0, "starved, citral: 5 s before odor"),
                (lab_u, "ethylbutyrate-1", 15.0, "unstarved, ethyl butyrate: 15 s into the odor")))
    for r_, (lab, o, t0, ttl) in enumerate(moments):
        olab, A, flies, n, nf = P[(lab, o)]
        ax = fig.add_subplot(gs[r_, 2])
        j = int(np.argmin(np.abs(x - t0)))
        v = A[:, j]
        v = v[np.isfinite(v)]
        rng = np.random.default_rng(0)
        ax.scatter(rng.uniform(-0.28, 0.28, len(v)), v, s=34, color=INDIV, edgecolor="white", lw=0.6, zorder=2)
        mu_, md_ = float(np.mean(v)), float(np.median(v))
        ax.hlines(mu_, -0.45, 0.45, color=STAT_COL["mean"], lw=3, zorder=3)
        ax.hlines(md_, -0.45, 0.45, color=STAT_COL["median"], lw=3, zorder=3)
        fmt = "{:+.3f}" if per else "{:.1f}"
        up = mu_ >= md_
        ax.text(0.5, mu_, " mean " + fmt.format(mu_), color=STAT_COL["mean"], va="bottom" if up else "top",
                fontsize=10.5, fontweight="bold")
        ax.text(0.5, md_, " median " + fmt.format(md_), color="#c4541a", va="top" if up else "bottom",
                fontsize=10.5, fontweight="bold")
        big = int((v > mu_).sum())
        ax.set_xlim(-0.6, 1.5)
        ax.set_xticks([])
        _style(ax)
        ax.set_ylabel(ylab, color=TEXT2)
        if per:
            ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        ax.set_title(f"Each dot = one trial, at one moment\n{ttl}", loc="left", fontsize=11,
                     fontweight="bold", color=TEXT)
        if per:
            near = int((np.abs(v) < 0.05).sum())
            note = (f"{near} of {len(v)} trials sit within ±0.05 eye widths of rest (no PER).\n"
                    f"A few large extensions (up to {v.max():+.2f}) or pull-ins (down to {v.min():+.2f})\n"
                    "move the mean; the median stays with the typical trial.")
        else:
            note = (f"Only {big} of {len(v)} trials sit above the mean: a few big bursts pull it up.\n"
                    "The median stays with the typical trial.")
        ax.text(0.02, -0.06, note, transform=ax.transAxes, fontsize=9.5, color=TEXT2, va="top")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=STAT_COL["mean"], lw=4.5),
                Line2D([], [], color=STAT_COL["median"], lw=2.2),
                Line2D([], [], color=PURPLE, lw=1.6, ls=(0, (4, 2.5)))],
               ["mean of all trials", "median across trials (used)",
                "per-fly median, then mean over flies (lies on the blue line; not used)"],
               ncol=3, frameon=False, fontsize=11, loc="upper left", bbox_to_anchor=(0.01, 0.835))
    fig.suptitle(("PER: " if per else "Abdomen: ") + "how the mean and median lines in J2 / J6 are made, and why "
                 "the median is taken across trials",
                 fontsize=16, color=TEXT, fontweight="bold", x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.945,
             "Every trial: " + ("PER (production PER value minus the fly's pre-odor rest, eye widths; below 0 = "
                                "pulled in)" if per else "abdomen speed") +
             " averaged into 0.1 s bins (4 video frames), smoothed with a 0.5 s running mean. "
             "Then, in each 0.1 s bin:\n"
             "  \u2022 BLUE, mean = average of all trials.\n"
             "  \u2022 ORANGE, median across trials = the middle trial (half the trials above, half below), "
             "so a few big bursts cannot pull it up. Used in J2 and J6.\n"
             "  \u2022 PURPLE dashed, per-fly median then mean = take each fly's median over its own trials, then "
             "average the flies. A fly has 1 trial per odor (2 for starved IAA), and the median of one\n"
             "    number is that number (of two numbers, their average). So this line is the mean again: it lies on "
             "the blue line (exactly in the 1-trial panels; close for IAA). Not used.",
             fontsize=10.5, color=TEXT2, ha="left", va="top", linespacing=1.5)
    return fig


def fig_j2_both(m, raw, sig, plt):
    """J2 layout for any signal: every trial (grey, left axis) with the mean and the median across trials
    together on their own right axis; 0.1 s bins, 0.5 s running mean per trial."""
    import warnings
    rows, odors, P, durs = _panels(m, raw, sig, True)
    T = int(round((PRE + POST) * FPS)) // BIN
    x = (np.arange(T) * BIN + (BIN - 1) / 2) / FPS - PRE
    allv = np.concatenate([A.ravel() for (_, A, _, n, _) in P.values() if n])
    allv = allv[np.isfinite(allv)]
    ylim_l = (min(0.0, np.percentile(allv, 0.5)), np.percentile(allv, 99.5))
    lines = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for key, (_, A, _f, n, _nf) in P.items():
            if n:
                lines[key] = (np.nanmean(A, 0), np.nanmedian(A, 0))
    fin = np.concatenate([np.r_[a, b] for a, b in lines.values()])
    fin = fin[np.isfinite(fin)]
    pad = 0.08 * (fin.max() - min(0.0, fin.min()))
    ylim_r = (min(0.0, fin.min()) - (pad if fin.min() < 0 else 0), fin.max() + pad)
    fig, axes = plt.subplots(2, len(odors), figsize=(34, 11), sharex=True)
    fig.subplots_adjust(top=0.76, bottom=0.07, left=0.04, right=0.965, hspace=0.3, wspace=0.12)
    for r_, lab in enumerate(rows):
        for c_, o in enumerate(odors):
            ax = axes[r_, c_]
            olab, A, flies, n, nf = P[(lab, o)]
            if not n:
                ax.axis("off")
                continue
            ax.axvspan(0, durs[lab], color="#f6e7c8", lw=0, zorder=0)
            for row in A:
                ax.plot(x, row, color=INDIV, lw=0.4, alpha=0.18, zorder=1)
            ax.set_ylim(*ylim_l)
            tw = ax.twinx()
            tw.spines[["top"]].set_visible(False)
            tw.spines["right"].set_color(STAT_COL["mean"])
            tw.tick_params(axis="y", colors=STAT_COL["mean"], labelsize=8.5)
            if c_ != len(odors) - 1:
                tw.set_yticklabels([])
            if sig == "per":
                tw.axhline(0, color="#999999", lw=0.8, zorder=1)
            mu, md = lines[(lab, o)]
            tw.plot(x, mu, color=STAT_COL["mean"], lw=2.0, zorder=3)
            tw.plot(x, md, color=STAT_COL["median"], lw=2.0, zorder=4)
            tw.set_ylim(*ylim_r)
            ax.set_xlim(-PRE, POST)
            _style(ax)
            if c_:
                ax.set_yticklabels([])
            ax.set_title(f"{olab}  ·  {n} trials, {nf} flies", loc="left", fontsize=10, color=TEXT, fontweight="bold")
            if r_ == 1:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        axes[r_, 0].annotate(f"{lab}  —  odor {durs[lab]:.0f} s (shaded)", xy=(0, 1.2), xycoords="axes fraction",
                             fontsize=12, fontweight="bold", color=TEXT)
    ylab, name = SIG[sig]
    fig.text(0.008, 0.42, f"{ylab}, each trial (grey, LEFT axis)", rotation=90, color=TEXT2, fontsize=10,
             va="center")
    fig.text(0.99, 0.42, "mean / median (RIGHT axis)", rotation=90, color=STAT_COL["mean"], fontsize=10,
             va="center")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=INDIV, lw=1), Line2D([], [], color=STAT_COL["mean"], lw=2),
                Line2D([], [], color=STAT_COL["median"], lw=2)],
               ["each trial (left axis)", "mean of all trials (right axis)", "median across trials (right axis)"],
               ncol=3, frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.01, 0.905))
    fig.suptitle(f"{name} around each odor: starved vs unstarved (naive) flies — mean and median together",
                 fontsize=15, color=TEXT, fontweight="bold", x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.95, "Same layout as J2 (abdomen). Each trial averaged into 0.1 s bins (4 frames), then a 0.5 s "
             "running mean; mean = average of all trials, median = middle trial in each bin.\n"
             + ("PER = production PER value (main YOLO model) minus the fly's pre-odor rest, in eye widths; below 0 "
                "= pulled in past rest (retraction)." if sig == "per" else "Abdomen speed = the J2 speed (deg/s).")
             + " Unstarved = naive Sensitivity pre-test only.", fontsize=10, color=TEXT2, ha="left", va="top")
    return fig


WIN_P = [("10 s\nbefore", -10, 0), ("0–2 s", 0, 2), ("2–5 s", 2, 5), ("5–10 s", 5, 10),
         ("10–30 s\n(unstarved only)", 10, 30)]
GRP_COL = {"starved": "#1f6fb2", "unstarved": "#c4541a"}          # validated (dataviz), as J8


def fig_pooled_per(m, raw, plt):
    """J8 for the PER: all trials pooled per group, real odors vs paraffin."""
    import warnings
    from per_abdomen_odor import _fly_boot_ci, _gee_fit, _p
    from per_analysis.stats import holm
    pos = {k: i for i, k in enumerate(raw["keys"])}
    d = m[m["trial_key"].isin(pos)].copy()
    d["grp"] = np.where(d["dataset"].str.startswith("IAA-Odor10sP"), "starved", "unstarved")
    d["kind"] = np.where(d["odor"].eq("paraffinoil-100"), "paraffin", "odor")
    A_all = ao.bin_rows(raw["per"][[pos[k] for k in d["trial_key"]]].astype(float), BIN, "mean")
    A_all = pd.DataFrame(A_all.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T
    T = A_all.shape[1]
    x = (np.arange(T) * BIN + (BIN - 1) / 2) / FPS - PRE
    for lab, a, b in WIN_P:
        sel = (x >= a) & (x < b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d[lab] = np.nanmean(A_all[:, sel], 1)
        if a >= 10:
            d.loc[d["grp"].eq("starved"), lab] = np.nan
    base = WIN_P[0][0]
    rows = []
    for g in ("starved", "unstarved"):
        for lab, a, b in WIN_P:
            dd = d[d["grp"].eq(g)].dropna(subset=[lab, base])
            if not len(dd):
                continue
            r = dict(group=g, window=lab.replace("\n", " "))
            for k in ("odor", "paraffin"):
                xx = dd[dd["kind"].eq(k)]
                r[f"{k}_eu"] = xx[lab].mean()
                r[f"{k}_lo"], r[f"{k}_hi"] = _fly_boot_ci(xx[lab].to_numpy(float), xx["fly_id"].to_numpy())
                r[f"{k}_trials"], r[f"{k}_flies"] = len(xx), xx["fly_id"].nunique()
            if a >= 0:
                f = _gee_fit(dd.assign(ch=dd[lab] - dd[base], par=dd["kind"].eq("paraffin").astype(int)), "ch ~ par")
                ci = f.conf_int().loc["par"]
                r.update(odor_minus_paraffin_change=-float(f.params["par"]), omp_lo=-float(ci[1]),
                         omp_hi=-float(ci[0]), omp_p=float(f.pvalues["par"]))
            rows.append(r)
    t = pd.DataFrame(rows)
    ok = t["omp_p"].notna()
    t["omp_p_holm"] = np.nan
    t.loc[ok, "omp_p_holm"] = holm(t.loc[ok, "omp_p"].to_numpy())
    od = d[d["kind"].eq("odor")]
    fb = _gee_fit(od.assign(bb=od[base]), "bb ~ C(grp)")
    fig = plt.figure(figsize=(22, 20))
    gs = fig.add_gridspec(3, 2, top=0.86, bottom=0.05, left=0.05, right=0.93, hspace=0.42, wspace=0.24)
    for r_, stat in enumerate(("mean", "median")):
        axs, lo, hi, labs_by_ax = [], 0, 0, []
        for c_, (kind, ttl) in enumerate((("odor", "All real odors pooled (7 odors)"),
                                          ("paraffin", "Paraffin oil only (solvent, no odor)"))):
            ax = fig.add_subplot(gs[r_, c_])
            axs.append(ax)
            ax.axvspan(0, 10, color="#f6e7c8", lw=0, zorder=0)
            ax.axvspan(10, 30, color="#fbf3e3", lw=0, zorder=0)
            ax.axhline(0, color="#999999", lw=0.8)
            labs = []
            for g in ("starved", "unstarved"):
                sel = (d["grp"].eq(g) & d["kind"].eq(kind)).to_numpy()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    y = np.nanmean(A_all[sel], 0) if stat == "mean" else np.nanmedian(A_all[sel], 0)
                ax.plot(x, y, color=GRP_COL[g], lw=2.2, zorder=3)
                labs.append((float(np.nanmean(y[-30:])), g, f"{g}\n{sel.sum()} trials,\n"
                             f"{d.loc[sel, 'fly_id'].nunique()} flies"))
                lo, hi = min(lo, float(np.nanmin(y))), max(hi, float(np.nanmax(y)))
            labs_by_ax.append((ax, labs))
            ax.set_xlim(-PRE, POST)
            _style(ax)
            ax.spines["right"].set_visible(False)
            ax.set_title(f"{ttl}: {stat} {'of all trials' if stat == 'mean' else 'across all trials'}", loc="left",
                         fontsize=12, fontweight="bold", color=TEXT, pad=10)
            ax.set_ylabel("PER: proboscis above rest (eye widths)", color=TEXT2)
            ax.set_xlabel("time from odor onset (s)", color=TEXT2)
            ax.text(5, 0.98, "odor,\nboth groups", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8.5, color=TEXT2)
            ax.text(20, 0.98, "odor continues,\nunstarved only", transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=8.5, color=TEXT2)
        span = hi - lo
        for ax in axs:
            ax.set_ylim(lo - 0.08 * span, hi + 0.3 * span)
        for ax, labs in labs_by_ax:                       # keep the two end labels apart
            (y1, g1, t1), (y2, g2, t2) = sorted(labs)
            gap = 0.22 * span
            if y2 - y1 < gap:
                mid = (y1 + y2) / 2
                y1, y2 = mid - gap / 2, mid + gap / 2
            for yy, g, tx in ((y1, g1, t1), (y2, g2, t2)):
                ax.text(POST + 0.4, yy, tx, color=GRP_COL[g], fontsize=9.5, va="center", fontweight="bold")
    ax = fig.add_subplot(gs[2, 0])
    xs = np.arange(len(WIN_P))
    wl = [w.replace("\n", " ") for w, _, _ in WIN_P]
    for g, off in (("starved", -0.09), ("unstarved", 0.09)):
        tt = t[t["group"].eq(g)].set_index("window").reindex(wl)
        for k, ls, fc in (("odor", "-", GRP_COL[g]), ("paraffin", "--", "white")):
            y = tt[f"{k}_eu"].to_numpy(float)
            ax.plot(xs + off, y, color=GRP_COL[g], ls=ls, lw=1.8, zorder=2)
            ax.vlines(xs + off, tt[f"{k}_lo"], tt[f"{k}_hi"], color=GRP_COL[g], lw=1.2, zorder=2)
            ax.scatter(xs + off, y, s=60, facecolor=fc, edgecolor=GRP_COL[g], lw=1.6, zorder=3)
        last = np.flatnonzero(np.isfinite(tt["odor_eu"].to_numpy(float)))[-1]
        for k, wgt in (("odor", "bold"), ("paraffin", "normal")):
            ax.text(xs[last] + 0.16, tt[f"{k}_eu"].iloc[last], f"{g}, {'odors' if k == 'odor' else k}",
                    color=GRP_COL[g], fontsize=9.5, va="center", fontweight=wgt)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(xs, [w for w, _, _ in WIN_P])
    ax.set_xlim(-0.4, len(WIN_P) - 0.1)
    _style(ax)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("mean PER in the window (eye widths above rest)", color=TEXT2)
    ax.set_title("Mean PER per window\n(solid = real odors, dashed/hollow = paraffin; bars = fly-bootstrap 95 % CI)",
                 loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax = fig.add_subplot(gs[2, 1])
    for g, off in (("starved", -0.09), ("unstarved", 0.09)):
        tt = t[t["group"].eq(g)].set_index("window").reindex(wl[1:])
        y = tt["odor_minus_paraffin_change"].to_numpy(float)
        xx = np.arange(len(y)) + off
        ax.vlines(xx, tt["omp_lo"], tt["omp_hi"], color=GRP_COL[g], lw=1.4)
        sig = (tt["omp_p_holm"] < 0.05).to_numpy()
        ax.scatter(xx[sig], y[sig], s=75, color=GRP_COL[g], edgecolor="white", zorder=3)
        ax.scatter(xx[~sig], y[~sig], s=60, facecolor="white", edgecolor=GRP_COL[g], lw=1.6, zorder=3)
        for xi, yi, pv in zip(xx, y, tt["omp_p_holm"]):
            if np.isfinite(yi):
                ax.text(xi + (0.06 if g == "unstarved" else -0.06), yi, f"{yi:+.2f}\np {_p(pv)}",
                        ha="left" if g == "unstarved" else "right", va="center", fontsize=8.5, color=GRP_COL[g])
    ax.axhline(0, color="#777777", lw=1)
    ax.set_xticks(range(len(WIN_P) - 1), [w for w, _, _ in WIN_P[1:]])
    ax.set_xlim(-0.6, len(WIN_P) - 1.4)
    _style(ax)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("odor effect beyond paraffin (eye widths)", color=TEXT2)
    ax.set_title("What the odor itself does to the PER: (change from before with real odors) − (change with "
                 "paraffin)\nfilled = Holm p < 0.05 (GEE clustered by fly); 0 = no different from solvent",
                 loc="left", fontsize=12, fontweight="bold", color=TEXT)
    u = t[t["group"].eq("unstarved")].set_index("window")
    s_ = t[t["group"].eq("starved")].set_index("window")
    fig.suptitle("PER, starved vs unstarved (naive) flies, all trials pooled", fontsize=16, color=TEXT,
                 fontweight="bold", x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.965, "Same layout as J8 (abdomen). PER = production PER value (main YOLO model) minus the fly's "
             "pre-odor rest, in eye widths (below 0 = pulled in past rest). Each trial in 0.1 s bins with a 0.5 s "
             "running mean.\nMean = average of all trials (extensions and retractions both count); median = "
             "middle trial. Before odor, mean PER: unstarved "
             f"{u.loc['10 s before', 'odor_eu']:+.2f}, starved {s_.loc['10 s before', 'odor_eu']:+.2f} eye widths "
             f"(GEE p {_p(float(fb.pvalues.iloc[1]))}). Unstarved = naive Sensitivity pre-test only.",
             fontsize=10.5, color=TEXT2, ha="left", va="top")
    return fig, t


SIG_COL = {"abdomen": "#7b3fa0", "per": "#0f8a6c"}               # validated (dataviz)


def _dual_trials(sens_phase: str) -> pd.DataFrame:
    """Odor10sP testing trials plus the Sensitivity trials of ``sens_phase`` (pretest = naive, testing =
    after the exposures), from the abdomen-phase trial table."""
    t = pd.read_csv(DATA / "abdomen_phase_trials.csv", usecols=["trial_key", "dataset", "phase", "odor", "fly_id",
                                                                 "odor_on_s", "odor_off_s"])
    o10 = t["dataset"].isin(STARVED) & t["phase"].eq("testing")
    sens = t["dataset"].str.contains("Sensitivity") & t["phase"].eq(sens_phase)
    t = t[o10 | sens].copy()
    t["odor_dur_s"] = t["odor_off_s"] - t["odor_on_s"]
    return t.reset_index(drop=True)


def fig_dual(m, raw, plt, by="group", sens_phase="testing"):
    """Abdomen median speed (left axis) and PER mean (right axis) on the same panels; first column = all
    real odors pooled, then each odor. Rows = starved / unstarved (by="group") or each dataset."""
    import warnings
    from per_abdomen_odor import DATASETS, ODORS
    pos = {k: i for i, k in enumerate(raw["keys"])}
    d = m[m["trial_key"].isin(pos)].reset_index(drop=True)
    idx = np.array([pos[k] for k in d["trial_key"]])
    sig = {}
    for k in ("abdomen", "per"):
        A = ao.bin_rows(raw[k][idx].astype(float), BIN, "mean")
        sig[k] = pd.DataFrame(A.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T
    T = sig["abdomen"].shape[1]
    x = (np.arange(T) * BIN + (BIN - 1) / 2) / FPS - PRE
    starved = d["dataset"].str.startswith("IAA-Odor10sP").to_numpy()
    sph = "naive pre-test" if sens_phase == "pretest" else "post-exposure test"
    if by == "group":
        rows = [("starved (Odor10sP trained + control, testing)", starved),
                (f"unstarved (4 Sensitivity cohorts, {sph})", ~starved)]
    else:
        rows = [(lab + (", testing" if ds.startswith("IAA-Odor10sP") else f" ({sph})"),
                 d["dataset"].eq(ds).to_numpy()) for ds, lab in DATASETS]
    rows = [(lab, rs, float(np.round(np.nanmedian(d.loc[rs, "odor_dur_s"])))) for lab, rs in rows]
    cols = [("All real odors pooled", ~d["odor"].eq("paraffinoil-100").to_numpy())] + \
           [(olab, d["odor"].eq(o).to_numpy()) for o, olab in ODORS]
    cells = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r_, (_, rs, _) in enumerate(rows):
            for c_, (_, cs) in enumerate(cols):
                sel = rs & cs
                if sel.sum():
                    cells[(r_, c_)] = (np.nanmedian(sig["abdomen"][sel], 0), np.nanmean(sig["per"][sel], 0),
                                       int(sel.sum()), d.loc[sel, "fly_id"].nunique())
    ab = np.concatenate([v[0] for v in cells.values()])
    pe = np.concatenate([v[1] for v in cells.values()])
    ylim_a = (0, 1.08 * np.nanmax(ab))
    pl = max(abs(np.nanmin(pe)), abs(np.nanmax(pe))) * 1.08
    ylim_p = (-pl, pl)
    nr, nc = len(rows), len(cols)
    H = 3.6 * nr + 3.0
    fig, axes = plt.subplots(nr, nc, figsize=(4.1 * nc, H), sharex=True, squeeze=False)
    top = 1 - 2.9 / H
    fig.subplots_adjust(top=top, bottom=0.6 / H, left=0.04, right=0.965, hspace=0.45, wspace=0.14)
    for r_, (rlab, _, dur) in enumerate(rows):
        for c_, (clab, _) in enumerate(cols):
            ax = axes[r_, c_]
            if (r_, c_) not in cells:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{clab}\nno trials", ha="center", va="center", color=TEXT2, transform=ax.transAxes)
                continue
            a_md, p_mu, n, nf = cells[(r_, c_)]
            ax.axvspan(0, dur, color="#f6e7c8", lw=0, zorder=0)
            ax.plot(x, a_md, color=SIG_COL["abdomen"], lw=1.8, zorder=3)
            ax.set_ylim(*ylim_a)
            ax.tick_params(axis="y", colors=SIG_COL["abdomen"], labelsize=8)
            tw = ax.twinx()
            tw.axhline(0, color=SIG_COL["per"], lw=0.7, ls=":", zorder=1)
            tw.plot(x, p_mu, color=SIG_COL["per"], lw=1.8, zorder=3)
            tw.set_ylim(*ylim_p)
            tw.tick_params(axis="y", colors=SIG_COL["per"], labelsize=8)
            tw.spines[["top"]].set_visible(False)
            if c_ != nc - 1:
                tw.set_yticklabels([])
            if c_:
                ax.set_yticklabels([])
            ax.set_xlim(-PRE, POST)
            _style(ax)
            ax.tick_params(axis="y", colors=SIG_COL["abdomen"])
            ax.set_title(f"{clab}\n{n} trials, {nf} flies", loc="left", fontsize=9.5, color=TEXT,
                         fontweight="bold" if c_ == 0 else "normal")
            if r_ == nr - 1:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2, fontsize=9)
        axes[r_, 0].annotate(f"{rlab}  —  odor {dur:.0f} s (shaded)", xy=(0, 1.32), xycoords="axes fraction",
                             fontsize=12, fontweight="bold", color=TEXT)
    from matplotlib.lines import Line2D
    fig.text(0.006, 0.5 * top, "abdomen speed, median trial (deg/s)  —  LEFT axis", rotation=90,
             color=SIG_COL["abdomen"], fontsize=11, va="center", fontweight="bold")
    fig.text(0.992, 0.5 * top, "PER, mean of all trials (eye widths above rest)  —  RIGHT axis", rotation=90,
             color=SIG_COL["per"], fontsize=11, va="center", fontweight="bold")
    fig.legend([Line2D([], [], color=SIG_COL["abdomen"], lw=2), Line2D([], [], color=SIG_COL["per"], lw=2)],
               ["abdomen speed: median across trials (left axis)",
                "PER: mean of all trials (right axis; dotted = rest, below = pulled in)"],
               ncol=2, frameon=False, fontsize=11, loc="upper left",
               bbox_to_anchor=(0.01, 1 - 1.05 / H))
    what = "starved vs unstarved" if by == "group" else "per dataset"
    fig.suptitle(f"Abdomen (median speed) and PER (mean) on the same axes, {what}", fontsize=16, color=TEXT,
                 fontweight="bold", x=0.01, ha="left", y=1 - 0.2 / H)
    fig.text(0.01, 1 - 0.65 / H,
             "Each trial in 0.1 s bins (4 frames) with a 0.5 s running mean. Same y-scales in every panel. First "
             f"column pools the 7 real odors (paraffin excluded). Sensitivity cohorts: {sph} trials only.",
             fontsize=10.5, color=TEXT2, ha="left", va="top")
    return fig


EXPOSED = {"IAA-Sensitivity-1-1": "isoamylacetate-1", "Hex-Sensitivity-1-0.1": "hexanol-0.1",
           "3Oct-Sensitivity-1-0.1": "3-octonol-0.1", "Paraffin-Sensitivity-1-100": "paraffinoil-100"}
WIN_D = [("0–2 s", 0, 2), ("2–5 s", 2, 5), ("5–10 s", 5, 10), ("10–30 s", 10, 30)]


def _sens_pairs(raw):
    """Sensitivity trials of both phases with their 0.1 s (0.5 s smoothed) abdomen and PER rows."""
    from per_abdomen_odor import SENS
    pos = {k: i for i, k in enumerate(raw["keys"])}
    t = pd.concat([_dual_trials("pretest"), _dual_trials("testing")], ignore_index=True)
    t = t[t["dataset"].isin(SENS) & t["trial_key"].isin(pos)].reset_index(drop=True)
    idx = np.array([pos[k] for k in t["trial_key"]])
    sig = {}
    for k in ("abdomen", "per"):
        A = ao.bin_rows(raw[k][idx].astype(float), BIN, "mean")
        sig[k] = pd.DataFrame(A.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T
    x = (np.arange(sig["abdomen"].shape[1]) * BIN + (BIN - 1) / 2) / FPS - PRE
    return t, sig, x


def fig_post_minus_pre(raw, plt, n_boot=300):
    """Per Sensitivity cohort and odor: (post-exposure test) − (naive pre-test), abdomen median speed and
    PER mean, with fly-bootstrap 95 % bands (same flies in both phases, resampled together)."""
    import warnings
    from per_abdomen_odor import DATASETS, ODORS, SENS
    t, sig, x = _sens_pairs(raw)
    lab = dict(DATASETS)
    cols = [("All real odors pooled", None)] + [(olab, o) for o, olab in ODORS]
    rng = np.random.default_rng(0)
    cells = {}

    def stat(sel_post, sel_pre):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return (np.nanmedian(sig["abdomen"][sel_post], 0) - np.nanmedian(sig["abdomen"][sel_pre], 0),
                    np.nanmean(sig["per"][sel_post], 0) - np.nanmean(sig["per"][sel_pre], 0))

    for r_, ds in enumerate(SENS):
        for c_, (clab, o) in enumerate(cols):
            g = t[t["dataset"].eq(ds) & (~t["odor"].eq("paraffinoil-100") if o is None else t["odor"].eq(o))]
            post, pre = g.index[g["phase"].eq("testing")].to_numpy(), g.index[g["phase"].eq("pretest")].to_numpy()
            if not len(post) or not len(pre):
                continue
            da, dp = stat(post, pre)
            flies = g["fly_id"].unique()
            byf = {f: (post[g.loc[post, "fly_id"].to_numpy() == f], pre[g.loc[pre, "fly_id"].to_numpy() == f])
                   for f in flies}
            ba, bp = [], []
            for _ in range(n_boot):
                pick = rng.choice(flies, len(flies))
                bpo = np.concatenate([byf[f][0] for f in pick])
                bpr = np.concatenate([byf[f][1] for f in pick])
                a_, p_ = stat(bpo, bpr)
                ba.append(a_)
                bp.append(p_)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cells[(r_, c_)] = (da, dp, np.nanpercentile(ba, [2.5, 97.5], 0), np.nanpercentile(bp, [2.5, 97.5], 0),
                                   len(flies), o == EXPOSED[ds])
    la = max(np.nanmax(np.abs(v[2])) for v in cells.values()) * 1.05
    lp = max(np.nanmax(np.abs(v[3])) for v in cells.values()) * 1.05
    nr, nc = len(SENS), len(cols)
    H = 3.6 * nr + 3.0
    fig, axes = plt.subplots(nr, nc, figsize=(4.1 * nc, H), sharex=True, squeeze=False)
    top = 1 - 2.9 / H
    fig.subplots_adjust(top=top, bottom=0.6 / H, left=0.04, right=0.965, hspace=0.45, wspace=0.14)
    for r_, ds in enumerate(SENS):
        for c_, (clab, o) in enumerate(cols):
            ax = axes[r_, c_]
            if (r_, c_) not in cells:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{clab}\nno trials", ha="center", va="center", color=TEXT2, transform=ax.transAxes)
                continue
            da, dp, ca, cp, nf, exp = cells[(r_, c_)]
            ax.axvspan(0, 30, color="#f6e7c8", lw=0, zorder=0)
            ax.axhline(0, color="#777777", lw=0.9, zorder=1)
            ax.fill_between(x, ca[0], ca[1], color=SIG_COL["abdomen"], alpha=0.18, lw=0, zorder=2)
            ax.plot(x, da, color=SIG_COL["abdomen"], lw=1.6, zorder=3)
            ax.set_ylim(-la, la)
            tw = ax.twinx()
            tw.fill_between(x, cp[0], cp[1], color=SIG_COL["per"], alpha=0.18, lw=0, zorder=2)
            tw.plot(x, dp, color=SIG_COL["per"], lw=1.6, zorder=3)
            tw.set_ylim(-lp, lp)
            tw.tick_params(axis="y", colors=SIG_COL["per"], labelsize=8)
            tw.spines[["top"]].set_visible(False)
            if c_ != nc - 1:
                tw.set_yticklabels([])
            ax.set_xlim(-PRE, POST)
            _style(ax)
            ax.tick_params(axis="y", colors=SIG_COL["abdomen"])
            if c_:
                ax.set_yticklabels([])
            if exp:
                for sp in ax.spines.values():
                    sp.set_color("#111111")
                    sp.set_linewidth(2.2)
            ax.set_title(("★ exposed odor: " if exp else "") + f"{clab}\n{nf} flies (pre + post)", loc="left",
                         fontsize=9.5, color=TEXT, fontweight="bold" if (exp or c_ == 0) else "normal")
            if r_ == nr - 1:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2, fontsize=9)
        axes[r_, 0].annotate(f"{lab[ds]}: post-exposure test − naive pre-test", xy=(0, 1.32),
                             xycoords="axes fraction", fontsize=12, fontweight="bold", color=TEXT)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.text(0.006, 0.5 * top, "abdomen speed, median trial: post − pre (deg/s)  —  LEFT axis", rotation=90,
             color=SIG_COL["abdomen"], fontsize=11, va="center", fontweight="bold")
    fig.text(0.992, 0.5 * top, "PER, mean of all trials: post − pre (eye widths)  —  RIGHT axis", rotation=90,
             color=SIG_COL["per"], fontsize=11, va="center", fontweight="bold")
    fig.legend([Line2D([], [], color=SIG_COL["abdomen"], lw=2), Line2D([], [], color=SIG_COL["per"], lw=2),
                Patch(color="#999999", alpha=0.35)],
               ["abdomen: median speed after − before the exposures (left axis)",
                "PER: mean after − before (right axis)", "fly-bootstrap 95 % band (0 inside = no clear change)"],
               ncol=3, frameon=False, fontsize=11, loc="upper left", bbox_to_anchor=(0.01, 1 - 1.05 / H))
    fig.suptitle("Did the Sensitivity exposures change the abdomen or PER response? Post-exposure test minus naive "
                 "pre-test, same flies", fontsize=16, color=TEXT, fontweight="bold", x=0.01, ha="left", y=1 - 0.2 / H)
    fig.text(0.01, 1 - 0.65 / H,
             "Each trial in 0.1 s bins with a 0.5 s running mean; above 0 = more after the exposures. Same y-scales "
             "everywhere. ★ / bold frame = the odor that cohort was exposed to. Odor 30 s (shaded). "
             "Bands: 300 resamples of flies, each fly's pre and post trials kept together.",
             fontsize=10.5, color=TEXT2, ha="left", va="top")
    return fig


def post_minus_pre_stats(raw):
    """Per cohort x odor (and pooled) x window: paired per-fly difference (post − pre) in the odor-evoked
    change (window − the 10 s before), for abdomen % of time moving and mean PER. Sign-flip test across
    flies; Holm within each cohort and signal."""
    from per_abdomen_odor import SENS, ODORS
    from per_analysis.stats import holm, sign_flip_test
    t, sig, x = _sens_pairs(raw)
    b = (x >= -10) & (x < 0)
    meas = {}
    for lab, a, e in WIN_D:
        w = (x >= a) & (x < e)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mv = sig["abdomen"] >= ao.MOVING_DEG_S
            fin = np.isfinite(sig["abdomen"])
            fa = lambda m_: 100 * (mv & m_).sum(1) / np.maximum((fin & m_).sum(1), 1)  # noqa: E731
            meas[("abdomen", lab)] = fa(w) - fa(b)
            meas[("per", lab)] = np.nanmean(sig["per"][:, w], 1) - np.nanmean(sig["per"][:, b], 1)
    rows = []
    for ds in SENS:
        for o, olab in [(None, "all real odors")] + list(ODORS):
            g = t[t["dataset"].eq(ds) & (~t["odor"].eq("paraffinoil-100") if o is None else t["odor"].eq(o))]
            if g["phase"].nunique() < 2:
                continue
            for (sg, wl), v in meas.items():
                vv = pd.Series(v[g.index], index=g.index)
                pf = vv.groupby([g["fly_id"], g["phase"]]).mean().unstack()
                pf = pf.dropna()
                dlt = (pf["testing"] - pf["pretest"]).to_numpy()
                rows.append(dict(dataset=ds, odor=olab, exposed=(o == EXPOSED[ds]), signal=sg, window=wl,
                                 n_flies=len(dlt), pre=float(pf["pretest"].mean()), post=float(pf["testing"].mean()),
                                 post_minus_pre=float(dlt.mean()), p=sign_flip_test(dlt, seed=0)["p"]))
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for _, idx in r.groupby(["dataset", "signal"]).groups.items():
        r.loc[idx, "p_holm"] = holm(r.loc[idx, "p"].to_numpy())
    return r


def fig_post_minus_pre_stats(r, plt):
    from matplotlib.colors import TwoSlopeNorm
    from per_abdomen_odor import DATASETS, SENS, ODORS
    lab = dict(DATASETS)
    odl = ["all real odors"] + [ol for _, ol in ODORS]
    wins = [w for w, _, _ in WIN_D]
    fig, axes = plt.subplots(2, len(SENS), figsize=(26, 14))
    fig.subplots_adjust(top=0.86, bottom=0.06, left=0.09, right=0.95, hspace=0.32, wspace=0.42)
    for r_, (sg, unit, fmt) in enumerate((("abdomen", "% points of time moving", "{:+.0f}"),
                                         ("per", "eye widths", "{:+.3f}"))):
        rr = r[r["signal"].eq(sg)]
        lim = np.nanmax(np.abs(rr["post_minus_pre"]))
        for c_, ds in enumerate(SENS):
            ax = axes[r_, c_]
            M = np.full((len(odl), len(wins)), np.nan)
            P = np.full_like(M, np.nan)
            ex = None
            for i, ol in enumerate(odl):
                for j, w in enumerate(wins):
                    q = rr[rr["dataset"].eq(ds) & rr["odor"].eq(ol) & rr["window"].eq(w)]
                    if len(q):
                        M[i, j], P[i, j] = q.iloc[0]["post_minus_pre"], q.iloc[0]["p_holm"]
                        if q.iloc[0]["exposed"]:
                            ex = i
            im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
            for i in range(len(odl)):
                for j in range(len(wins)):
                    if np.isfinite(M[i, j]):
                        st = "***" if P[i, j] < 0.001 else "**" if P[i, j] < 0.01 else "*" if P[i, j] < 0.05 else ""
                        ax.text(j, i, fmt.format(M[i, j]) + st, ha="center", va="center", fontsize=8.5,
                                color="white" if abs(M[i, j]) > 0.6 * lim else TEXT)
                    else:
                        ax.text(j, i, "—", ha="center", va="center", color="#bbbbbb")
            if ex is not None:
                ax.add_patch(plt.Rectangle((-0.5, ex - 0.5), len(wins), 1, fill=False, ec="#111111", lw=2.4))
            ax.set_xticks(range(len(wins)), wins, fontsize=9)
            ax.set_yticks(range(len(odl)), [("★ " if i == ex else "") + o for i, o in enumerate(odl)], fontsize=9.5)
            ax.axhline(0.5, color="white", lw=3)
            ax.set_title(f"{lab[ds]}\n{'abdomen' if sg == 'abdomen' else 'PER'}: post − pre ({unit})", loc="left",
                         fontsize=11, fontweight="bold", color=TEXT)
        cax = fig.add_axes([0.96, 0.53 - 0.47 * r_ + 0.02, 0.01, 0.3])
        fig.colorbar(im, cax=cax).set_label(f"post − pre, {unit}", color=TEXT2)
    fig.suptitle("Post-exposure test minus naive pre-test, per Sensitivity cohort: the odor-evoked change "
                 "(window − 10 s before), same flies", fontsize=16, color=TEXT, fontweight="bold", x=0.01, ha="left",
                 y=0.985)
    fig.text(0.01, 0.945, "Abdomen: change in % of time moving (speed ≥ 20 deg/s). PER: change in mean PER (eye widths "
             "above rest). Each cell = mean over flies of (post − pre); red = bigger after the exposures.\n"
             "Stars: paired sign-flip test across flies, Holm within each cohort and signal (36 cells): * < 0.05, ** < "
             "0.01, *** < 0.001. ★ / framed row = the odor that cohort was exposed to.", fontsize=10.5, color=TEXT2,
             ha="left", va="top")
    return fig


def _post_minus_pre(raw, plt):
    r = post_minus_pre_stats(raw)
    r.to_csv(OUT.parent / "J10_sensitivity_post_minus_pre_stats.csv", index=False)
    f = fig_post_minus_pre_stats(r, plt)
    f.savefig(OUT.parent / "J10_sensitivity_post_minus_pre_stats.png", dpi=120)
    plt.close(f)


def cmd_plot(_a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(DATA / "abdomen_odor_trial_measures.csv", usecols=["trial_key", "dataset", "phase", "odor",
                                                                       "fly_id", "odor_dur_s"])
    z = np.load(RAW)
    raw = {k: z[k] for k in z.files}
    n = 0
    for sig in ("abdomen", "per"):
        for smooth in (True, False):
            for stat in ("mean", "median"):
                for wt in (False, True):
                    f = fig_split(m, raw, sig, stat, smooth, wt, plt)
                    name = (f"{sig}_0.1s_{'smoothed0.5s' if smooth else 'unsmoothed'}_{stat}_"
                            f"{'with_trials' if wt else 'alone'}.png")
                    f.savefig(OUT / name, dpi=110)
                    plt.close(f)
                    n += 1
    for sig in ("abdomen", "per"):
        f = fig_j2_both(m, raw, sig, plt)
        f.savefig(OUT / f"{sig}_J2_layout_mean_and_median_with_trials.png", dpi=110)
        plt.close(f)
    f, t = fig_pooled_per(m, raw, plt)
    f.savefig(OUT.parent / "J8_PER_starved_vs_unstarved_pooled.png", dpi=120)
    plt.close(f)
    t.to_csv(OUT.parent / "J8_PER_starved_vs_unstarved_pooled.csv", index=False)
    n += 3
    _post_minus_pre(raw, plt)            # J10 stats only; the J9 / J10 trace grids were replaced by J11 (`simple`)
    for sig, name in (("abdomen", "00_how_mean_and_median_differ.png"),
                      ("per", "00_how_mean_and_median_differ_PER.png")):
        f = fig_explain(m, raw, plt, sig)
        f.savefig(OUT / name, dpi=110)
        plt.close(f)
    print(f"[plot] {n + 1} figures -> {OUT}")




# abdomen measure for the J11-style figures: speed (J11) or tip distance from the resting tip (J12)
ABD_MODES = {
    "speed": dict(key="abdomen", name="abdomen speed", unit="deg/s",
                  out=OUT.parent / "J11_abdomen_and_PER_simple"),
    "dist": dict(key="abd_dist", name="abdomen tip distance", unit="eye widths from its resting tip",
                 out=OUT.parent / "J12_abdomen_distance_and_PER_simple"),
}
ABD = ABD_MODES["speed"]
OUT11 = ABD["out"]


def _all_rows(raw):
    """Odor10sP testing + Sensitivity pre-test and test trials, with 0.1 s (0.5 s smoothed) signals."""
    pos = {k: i for i, k in enumerate(raw["keys"])}
    t = pd.concat([_dual_trials("pretest"), _dual_trials("testing")]).drop_duplicates("trial_key")
    t = t[t["trial_key"].isin(pos)].reset_index(drop=True)
    idx = np.array([pos[k] for k in t["trial_key"]])
    sig = {}
    for k, src in (("abdomen", ABD["key"]), ("per", "per")):
        A = ao.bin_rows(raw[src][idx].astype(float), BIN, "mean")
        sig[k] = pd.DataFrame(A.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T
    x = (np.arange(sig["abdomen"].shape[1]) * BIN + (BIN - 1) / 2) / FPS - PRE
    t["starved"] = t["dataset"].isin(STARVED)
    return t, sig, x


def _simple_fig(plt, n, title, sub):
    """1 x 2 for two panels, 2 x 2 for four. Returns fig, flat axes, Line2D, legend y (figure fraction)."""
    import textwrap
    from matplotlib.lines import Line2D
    nr, nc = (1, n) if n < 3 else (2, 2)
    W, head = 7.2 * nc + 1.5, 2.45                      # inches of header above the panels
    H = 4.6 * nr + head + 0.6
    fig, axes = plt.subplots(nr, nc, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(top=1 - head / H, bottom=0.6 / H + 0.04, left=0.07, right=0.92, wspace=0.25,
                        hspace=0.42)
    fig.suptitle(title, fontsize=15, color=TEXT, fontweight="bold", x=0.01, ha="left", y=1 - 0.2 / H, va="top")
    fig.text(0.01, 1 - 0.65 / H, textwrap.fill(sub, int(W * 13.5)), fontsize=10, color=TEXT2, ha="left", va="top")
    return fig, axes.ravel(), Line2D, 1 - 1.3 / H


def _dual_panel(ax, x, a, p, ylim_a, ylim_p, dur, title, band_a=None, band_p=None, diff=False, first=True,
                last=True):
    ax.axvspan(0, dur, color="#f6e7c8", lw=0, zorder=0)
    if diff:
        ax.axhline(0, color="#777777", lw=0.9, zorder=1)
    if band_a is not None:
        ax.fill_between(x, band_a[0], band_a[1], color=SIG_COL["abdomen"], alpha=0.18, lw=0, zorder=2)
    ax.plot(x, a, color=SIG_COL["abdomen"], lw=1.9, zorder=3)
    ax.set_ylim(*ylim_a)
    ax.set_xlim(-PRE, POST)
    _style(ax)
    ax.tick_params(axis="y", colors=SIG_COL["abdomen"])
    tw = ax.twinx()
    if not diff:
        tw.axhline(0, color=SIG_COL["per"], lw=0.8, ls=":", zorder=1)
    if band_p is not None:
        tw.fill_between(x, band_p[0], band_p[1], color=SIG_COL["per"], alpha=0.18, lw=0, zorder=2)
    tw.plot(x, p, color=SIG_COL["per"], lw=1.9, zorder=3)
    tw.set_ylim(*ylim_p)
    tw.spines[["top"]].set_visible(False)
    tw.tick_params(axis="y", colors=SIG_COL["per"], labelsize=9)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=TEXT)
    ax.set_xlabel("time from odor onset (s)", color=TEXT2)
    if first:
        ax.set_ylabel((f"{ABD['name']}, median trial: post − pre\n({ABD['unit']})" if diff else
                       f"{ABD['name']}, median trial\n({ABD['unit']})"), color=SIG_COL["abdomen"])
    if last:
        tw.set_ylabel(("PER, mean: post − pre (eye widths)" if diff else
                       "PER, mean of all trials (eye widths above rest)"), color=SIG_COL["per"])
    return tw


def _groups_fig(t, sig, x, groups, plt, title, sub, star=()):
    """1 x 2 (or 2 x 2 for four) panels; each group = (label, mask). Same scales across the panels.
    A group with no trials gets an empty panel; labels in ``star`` get ★ and a bold frame."""
    import warnings
    cells = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for lab, mk in groups:
            mk = np.asarray(mk)
            if not mk.any():
                cells.append((lab, None, None, None))
                continue
            dur = float(np.round(np.nanmedian(t.loc[mk, "odor_dur_s"])))
            cells.append((("★ " if lab in star else "") + f"{lab}\n{int(mk.sum())} trials, "
                          f"{t.loc[mk, 'fly_id'].nunique()} flies · odor {dur:.0f} s",
                          np.nanmedian(sig["abdomen"][mk], 0), np.nanmean(sig["per"][mk], 0), dur))
    ok = [c for c in cells if c[1] is not None]
    ya = (0, 1.1 * max(np.nanmax(c[1]) for c in ok))
    pl = 1.1 * max(np.nanmax(np.abs(c[2])) for c in ok)
    fig, axes, Line2D, ly = _simple_fig(plt, len(groups), title, sub)
    nc = 2 if len(cells) > 2 else len(cells)
    for i, (ax, (ttl, a, p, dur)) in enumerate(zip(axes, cells)):
        if a is None:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{ttl}\nno trials of this odor", ha="center", va="center", color=TEXT2,
                    transform=ax.transAxes)
            continue
        _dual_panel(ax, x, a, p, ya, (-pl, pl), dur, ttl, first=i % nc == 0 or cells[i - 1][1] is None,
                    last=i % nc == nc - 1)
        if ttl.startswith("★"):
            for sp in ax.spines.values():
                sp.set_color("#111111")
                sp.set_linewidth(2.2)
    fig.legend([Line2D([], [], color=SIG_COL["abdomen"], lw=2), Line2D([], [], color=SIG_COL["per"], lw=2)],
               [f"{ABD['name']}: median across trials (left axis)",
                "PER: mean of all trials (right axis; dotted = rest, below = pulled in)"],
               ncol=2, frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.01, ly))
    return fig


def _grid_fig(t, sig, x, rows, cols, plt, title, sub):
    """One figure, one row per odor (label, mask), one column per group (label, mask). The two panels of
    a row share their scales (so Training and Control compare directly); rows are scaled separately."""
    import textwrap
    import warnings
    from matplotlib.lines import Line2D
    W, head, rh = 17.0, 2.3, 3.0
    H = head + rh * len(rows) + 0.5
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(W, H), squeeze=False)
    fig.subplots_adjust(top=1 - head / H, bottom=0.5 / H, left=0.07, right=0.92, wspace=0.22,
                        hspace=0.75)
    fig.suptitle(title, fontsize=16, color=TEXT, fontweight="bold", x=0.01, ha="left", y=1 - 0.2 / H, va="top")
    fig.text(0.01, 1 - 0.62 / H, textwrap.fill(sub, int(W * 13.5)), fontsize=10.5, color=TEXT2, ha="left",
             va="top")
    for r, (rlab, rm) in enumerate(rows):
        cells = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for clab, cm in cols:
                mk = np.asarray(rm & cm)
                if not mk.any():
                    cells.append(None)
                    continue
                dur = float(np.round(np.nanmedian(t.loc[mk, "odor_dur_s"])))
                cells.append((f"{rlab}: {clab}\n{int(mk.sum())} trials, {t.loc[mk, 'fly_id'].nunique()} flies",
                              np.nanmedian(sig["abdomen"][mk], 0), np.nanmean(sig["per"][mk], 0), dur))
        ok = [c for c in cells if c is not None]
        ya = (0, 1.1 * max(np.nanmax(c[1]) for c in ok))
        pl = 1.1 * max(np.nanmax(np.abs(c[2])) for c in ok)
        for j, (ax, c) in enumerate(zip(axes[r], cells)):
            if c is None:
                ax.axis("off")
                continue
            ttl, a, pp, dur = c
            tw = _dual_panel(ax, x, a, pp, ya, (-pl, pl), dur, ttl, first=j == 0, last=j == len(cols) - 1)
            if j == 0:
                ax.set_ylabel(f"{ABD['name']}\n(median)", color=SIG_COL["abdomen"], fontsize=9.5)
            if j == len(cols) - 1:
                tw.set_ylabel("PER (mean,\neye widths)", color=SIG_COL["per"], fontsize=9.5)
            if r < len(rows) - 1:
                ax.set_xlabel("")
    fig.legend([Line2D([], [], color=SIG_COL["abdomen"], lw=2), Line2D([], [], color=SIG_COL["per"], lw=2)],
               [f"{ABD['name']}: median across trials (left axis)",
                "PER: mean of all trials (right axis; dotted = rest, below = pulled in)"],
               ncol=2, frameon=False, fontsize=11, loc="upper left", bbox_to_anchor=(0.01, 1 - 1.45 / H))
    return fig


def _diff_fig(t, sig, x, odor, plt, title, sub, n_boot=300):
    """Per Sensitivity cohort: post-exposure test − naive pre-test, fly-bootstrap bands."""
    import warnings
    from per_abdomen_odor import DATASETS, SENS
    lab = dict(DATASETS)
    rng = np.random.default_rng(0)

    def stat(po, pr):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return (np.nanmedian(sig["abdomen"][po], 0) - np.nanmedian(sig["abdomen"][pr], 0),
                    np.nanmean(sig["per"][po], 0) - np.nanmean(sig["per"][pr], 0))
    cells = []
    for ds in SENS:
        g = t[t["dataset"].eq(ds) & (~t["odor"].eq("paraffinoil-100") if odor is None else t["odor"].eq(odor))]
        po, pr = g.index[g["phase"].eq("testing")].to_numpy(), g.index[g["phase"].eq("pretest")].to_numpy()
        if not len(po) or not len(pr):
            cells.append((ds, None))
            continue
        da, dp = stat(po, pr)
        fl = g["fly_id"].unique()
        byf = {f: (po[g.loc[po, "fly_id"].to_numpy() == f], pr[g.loc[pr, "fly_id"].to_numpy() == f]) for f in fl}
        ba, bp = [], []
        for _ in range(n_boot):
            pk = rng.choice(fl, len(fl))
            a_, p_ = stat(np.concatenate([byf[f][0] for f in pk]), np.concatenate([byf[f][1] for f in pk]))
            ba.append(a_)
            bp.append(p_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cells.append((ds, (da, dp, np.nanpercentile(ba, [2.5, 97.5], 0), np.nanpercentile(bp, [2.5, 97.5], 0),
                               len(fl), odor == EXPOSED[ds])))
    ok = [c for _, c in cells if c is not None]
    la = 1.05 * max(np.nanmax(np.abs(c[2])) for c in ok)
    lp = 1.05 * max(np.nanmax(np.abs(c[3])) for c in ok)
    fig, axes, Line2D, ly = _simple_fig(plt, len(SENS), title, sub)
    from matplotlib.patches import Patch
    for i, (ax, (ds, c)) in enumerate(zip(axes, cells)):
        if c is None:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{lab[ds]}\nno trials of this odor", ha="center", va="center", color=TEXT2,
                    transform=ax.transAxes)
            continue
        da, dp, ca, cp, nf, exp = c
        _dual_panel(ax, x, da, dp, (-la, la), (-lp, lp), 30.0,
                    ("★ " if exp else "") + f"{lab[ds]}" + (" (its exposure odor)" if exp else "") +
                    f"\n{nf} flies, post − pre", band_a=ca, band_p=cp, diff=True, first=i % 2 == 0,
                    last=i % 2 == 1)
        if exp:
            for sp in ax.spines.values():
                sp.set_color("#111111")
                sp.set_linewidth(2.2)
    fig.legend([Line2D([], [], color=SIG_COL["abdomen"], lw=2), Line2D([], [], color=SIG_COL["per"], lw=2),
                Patch(color="#999999", alpha=0.35)],
               [f"{ABD['name']}, median: post − pre (left axis)", "PER mean: post − pre (right axis)",
                "fly-bootstrap 95 % band (0 inside = no clear change)"],
               ncol=3, frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.01, ly))
    return fig


def cmd_simple(a) -> None:
    global ABD, OUT11
    ABD = ABD_MODES[a.abdomen]
    OUT11 = ABD["out"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_abdomen_odor import ODORS
    z = np.load(RAW)
    raw = {k: z[k] for k in z.files}
    t, sig, x = _all_rows(raw)
    real = ~t["odor"].eq("paraffinoil-100")
    starved = t["starved"]
    unst = ~starved & t["phase"].eq("testing")            # Sensitivity post-exposure test (user 2026-12-10)
    base = (f"Each trial in 0.1 s bins with a 0.5 s running mean. Purple = {ABD['name']} ({ABD['unit']}), "
            "median across trials (left axis); green = PER, mean of all trials (right axis).")
    odors = [(None, "all real odors pooled", "0_all_odors")] + \
             [(o, ol, f"{i}_" + ol.replace(" (solvent)", "").replace(" ", "_").replace("-", ""))
              for i, (o, ol) in enumerate(ODORS, 1)]
    from per_abdomen_odor import DATASETS, SENS
    lab = dict(DATASETS)
    dirs = {k: OUT11 / k for k in ("2_by_odor_starved_vs_unstarved", "3_starved_trained_vs_control",
                                   "4_sensitivity_post_minus_pre", "5_sensitivity_naive_pretest")}
    if not IS_O10:
        dirs = {"3_starved_trained_vs_control": OUT11 / "3_trained_vs_control"}
    for dd in dirs.values():
        dd.mkdir(parents=True, exist_ok=True)
    n = 0
    if not IS_O10 or a.grid:    # one figure, every odor (user 2026-12-11)
        trs = tuple(pr.trained_odor for pr in COHORT.pairs)      # one per pair when pooled
        rows = [("All real odors pooled" if (~real & starved).any() else "All odors pooled", real)]
        for o, ol in ODORS:
            om = t["odor"].eq(o)
            if (om & starved).any():
                rows.append((ol + (" ★ trained odor" + (f" ({', '.join(pr.label for pr in COHORT.pairs if o.startswith(pr.trained_odor))})"
                                              if COHORT.is_pooled else "") if o.startswith(trs) else ""), om))
        cols = [(f"{LBL} Training", t["dataset"].isin(COHORT.trainings)),
                (f"{LBL} Control", t["dataset"].isin(COHORT.controls))]
        nrep = int(t[starved & t["odor"].str.startswith(trs)].groupby("fly_id").size().max())
        f = _grid_fig(t, sig, x, rows, cols, plt, f"{LBL}: {ABD['name']} and PER around each odor, "
                      "Training vs Control",
                      base + f" Shaded = {STARVED_S:.0f} s odor. Each row has its own scales, shared by its two "
                      f"panels. " + ("Pairs pooled: " + ", ".join(f"{pr.label} ({pr.odor_s:g} s odor)"
                                                                    for pr in COHORT.pairs) + "."
                                     if COHORT.is_pooled else
                      f"Each fly has 1 trial per odor ({nrep} for the trained odor, " +
                      (f"trials {COHORT.repeat_trials[0]} and {COHORT.repeat_trials[1]})." if COHORT.repeat_trials[0]
                       else f"one shuffled into trials 1–8 and trial {COHORT.repeat_trials[1]}).")))
        out = OUT11 / ("trained_vs_control_all_odors.png" if not IS_O10 else
                       "3_starved_trained_vs_control_all_odors.png")
        f.savefig(out, dpi=110)
        plt.close(f)
        print(f"[simple] -> {out}")
        return
    for o, ol, fn in odors:
        om = real if o is None else t["odor"].eq(o)
        if not IS_O10:
            f = _groups_fig(t, sig, x, [(f"{LBL} trained (testing)", t["dataset"].isin(COHORT.trainings) & om),
                                        (f"{LBL} control (testing)", t["dataset"].isin(COHORT.controls) & om)],
                            plt, f"{ol[0].upper() + ol[1:]}: {LBL}, trained vs control",
                            base + f" Same scales in both panels. Shaded = {STARVED_S:.0f} s odor.")
            f.savefig(dirs["3_starved_trained_vs_control"] / f"{fn}.png", dpi=120)
            plt.close(f)
            n += 1
            continue
        f = _groups_fig(t, sig, x, [("starved: Odor10sP trained + control, testing", starved & om),
                                    ("unstarved: 4 Sensitivity cohorts, post-exposure test", unst & om)], plt,
                        f"{ol[0].upper() + ol[1:]}: starved vs unstarved",
                        base + " Same scales in both panels. Shaded = odor on (10 s starved, 30 s unstarved).")
        f.savefig((OUT11 / "1_all_odors_starved_vs_unstarved.png") if o is None
                  else dirs["2_by_odor_starved_vs_unstarved"] / f"{fn}.png", dpi=120)
        plt.close(f)
        f = _groups_fig(t, sig, x, [("Odor10sP trained (testing)", t["dataset"].eq("IAA-Odor10sP-Training-24-1") & om),
                                    ("Odor10sP control (testing)", t["dataset"].eq("IAA-Odor10sP-Control-24-1") & om)],
                        plt, f"{ol[0].upper() + ol[1:]}: starved flies, trained vs control",
                        base + " Same scales in both panels. Shaded = 10 s odor.")
        f.savefig(dirs["3_starved_trained_vs_control"] / f"{fn}.png", dpi=120)
        plt.close(f)
        f = _diff_fig(t, sig, x, o, plt, f"{ol[0].upper() + ol[1:]}: Sensitivity cohorts, post-exposure test − naive "
                      "pre-test (same flies)",
                      "Each trial in 0.1 s bins with a 0.5 s running mean. Above 0 = more after the exposures. Bands = "
                      "300 resamples of flies (each fly's pre and post trials kept together). Same scales in all four "
                      "panels; ★ / bold frame = the cohort's own exposure odor. Shaded = 30 s odor.")
        f.savefig(dirs["4_sensitivity_post_minus_pre"] / f"{fn}.png", dpi=120)
        plt.close(f)
        f = _groups_fig(t, sig, x, [(f"{lab[ds]} (naive pre-test)",
                                     t["dataset"].eq(ds) & t["phase"].eq("pretest") & om) for ds in SENS],
                        plt, f"{ol[0].upper() + ol[1:]}: Sensitivity cohorts, naive pre-test only",
                        base + " The same flies' trials before any exposure (the 'pre' that set 4 subtracts). "
                        "Same scales in all four panels; ★ / bold frame = the odor this cohort is exposed to "
                        "afterwards. Shaded = 30 s odor.",
                        star={f"{lab[ds]} (naive pre-test)" for ds in SENS if o is not None and EXPOSED[ds] == o})
        f.savefig(dirs["5_sensitivity_naive_pretest"] / f"{fn}.png", dpi=120)
        plt.close(f)
        n += 4
    print(f"[simple] {n} figures -> {OUT11}")


def cmd_dist_traces(_a) -> None:
    """J1-style figure per starved dataset (each trial grey, mean + median on the right axis), for the
    abdomen tip distance from its resting tip instead of abdomen speed (user 2026-12-14)."""
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_abdomen_odor import BLUE, DS_LABEL, ODORS, ORANGE, _legend, _title, _trace_panel
    from per_analysis.stats import holm, sign_flip_test
    global ABD
    ABD = ABD_MODES["dist"]
    z = np.load(RAW)
    raw = {k: z[k] for k in z.files}
    t, sig, x = _all_rows(raw)
    A = sig["abdomen"]
    keep = (x >= -10) & (x <= 20)
    before, during = (x >= -10) & (x < 0), (x >= 0) & (x < 10)
    out = ABD["out"]
    out.mkdir(parents=True, exist_ok=True)
    for i, ds in enumerate(STARVED, 1):
        g = t[t["dataset"].eq(ds) & t["phase"].eq("testing")]
        odors = [(o, lab) for o, lab in ODORS if (g["odor"] == o).any()]
        rows = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for o, _ in odors:
                gg = g[g["odor"].eq(o)]
                b, d = np.nanmean(A[gg.index][:, before], 1), np.nanmean(A[gg.index][:, during], 1)
                ok = np.isfinite(b) & np.isfinite(d)
                pf = pd.Series((d - b)[ok]).groupby(gg["fly_id"].to_numpy()[ok]).mean()
                rows.append(dict(odor=o, before=np.nanmean(b[ok]), during=np.nanmean(d[ok]),
                                 p=sign_flip_test(pf.to_numpy(), seed=0)["p"]))
        st = pd.DataFrame(rows)
        st["p_holm"] = holm(st["p"].to_numpy(float))
        st.to_csv(out / f"J1_{i}_{DS_LABEL[ds].replace(' ', '_')}_distance_before_vs_during.csv", index=False)
        stacks = {o: A[g.index[g["odor"].eq(o)]][:, keep] for o, _ in odors}
        allv = np.concatenate([v.ravel() for v in stacks.values()])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mx = max(float(np.nanmax(np.nanmean(v, 0))) for v in stacks.values())
        dur = float(np.round(np.nanmedian(g["odor_dur_s"])))
        fig, axes = plt.subplots(2, 4, figsize=(22, 9.5), sharex=True)
        fig.subplots_adjust(top=0.83, bottom=0.08, left=0.05, right=0.95, hspace=0.32, wspace=0.12)
        for j, ax in enumerate(axes.flat):
            if j >= len(odors):
                ax.axis("off")
                continue
            o, lab = odors[j]
            gg, r = g[g["odor"].eq(o)], st[st["odor"].eq(o)].iloc[0]
            note = (f"tip distance {r.before:.2f} → {r.during:.2f} eye widths (Holm p "
                    f"{'< 0.001' if r.p_holm < 0.001 else f'{r.p_holm:.3f}' if r.p_holm < 0.1 else f'{r.p_holm:.2f}'})")
            _trace_panel(ax, stacks[o], x[keep], dur, (0, float(np.nanpercentile(allv, 99.5))), (0, mx * 1.15),
                         f"{lab}  ·  {len(gg)} trials, {gg['fly_id'].nunique()} flies", note, j % 4 == 0, j % 4 == 3)
            if j >= 4:
                ax.set_xlabel("time from odor onset (s)", color=TEXT2)
        fig.text(0.012, 0.45, "abdomen tip distance, each trial (eye widths from its resting tip)", rotation=90,
                 color=TEXT2, fontsize=10, va="center")
        fig.text(0.985, 0.45, "abdomen tip distance, mean / median of all trials (eye widths)", rotation=90,
                 color=BLUE, fontsize=10, va="center")
        _title(fig, f"{DS_LABEL[ds]}: abdomen tip distance around each odor (testing trials)",
               "Abdomen tip distance = how far the abdomen tip is from its resting position (eye widths; 0.1 s bins, "
               "0.5 s running mean). The mean and median use their own (right) axis.\nBox: mean distance in the 10 s "
               "before vs the first 10 s of odor (pooled trials); Holm p from a sign-flip test across flies.")
        _legend(fig, 0.905)
        f = out / f"J1_{i}_{DS_LABEL[ds].replace(' ', '_').replace('-', '')}_distance_traces_by_odor.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        print("wrote", f)


def main(argv=None) -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=8)
    b.set_defaults(fn=cmd_build)
    sub.add_parser("plot").set_defaults(fn=cmd_plot)
    sm = sub.add_parser("simple")
    sm.add_argument("--abdomen", choices=sorted(ABD_MODES), default="speed",
                    help="abdomen measure: speed (J11) or tip distance from the resting tip (J12)")
    sm.add_argument("--grid", action="store_true",
                    help="only the one-figure trained-vs-control grid, every odor (always on for non-default cohorts)")
    sm.set_defaults(fn=cmd_simple)
    sub.add_parser("dist-traces").set_defaults(fn=cmd_dist_traces)
    a = ap_.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
