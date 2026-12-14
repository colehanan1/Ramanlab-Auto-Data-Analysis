#!/usr/bin/env python3
"""One clear figure per PER–abdomen finding (hand-run; reads what per_abdomen_phase.py built).

    PYTHONPATH=src python scripts/analysis/per_abdomen_findings_figs.py

Writes Results/PER-Retractions/I_findings/F1..F9_*.png. Needs `per_abdomen_phase.py build` and
`analyze` to have run (events, triggered speeds/bend/distance, series, r, scored trials, G3-G5 tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_abdomen_phase_figs import CAT, CLS2CAT, ROWS, _fly_boot, _style  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from per_analysis.stats import phase_swap_test, pooled_rate_ci  # noqa: E402

DATA = td.RESULTS_ROOT / "_data"
G = td.RESULTS_ROOT / "G_abdomen_phase"
OUT = td.RESULTS_ROOT / "I_findings"
TEXT, TEXT2 = "#191919", "#666666"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c"
HZ, PRE = 10.0, 30                       # triggered windows: 10 Hz, onset at sample 30 (-3 .. +5 s)
X = (np.arange(81) - PRE) / HZ
SCORE_BIN_COL = {"-1/0/1": "#762a83", "2": "#a6dba0", ">=3": "#1b7837"}   # SCORE_COLORS steps
SCORE_BIN_LAB = {"-1/0/1": "−1 / 0 / 1", "2": "2", ">=3": "≥ 3"}
WITH, ALONE = "Abdomen moves with the PER", "PER alone (abdomen at rest)"


IS_3OCT = td.COHORT.key != "odor10sp"   # every Training-vs-Control cohort (3Oct July, Odor30s10sP, pooled)
TRAINED_GRP, CONTROL_GRP = f"{td.COHORT.label} Trained", f"{td.COHORT.label} Control"


def _sets(df):
    if IS_3OCT:
        return [(f"{td.COHORT.label}: Training", df["group"].eq(TRAINED_GRP).to_numpy()),
                (f"{td.COHORT.label}: Control", df["group"].eq(CONTROL_GRP).to_numpy())]
    return [("Sensitivity (4 cohorts)", df["group"].eq("Sensitivity").to_numpy()),
            ("Odor10sP (trained + control)", df["dataset"].str.startswith("IAA-Odor10sP").to_numpy())]


def _t_vs_c(ev, y):
    """Training vs Control on one per-event measure: GEE (Gaussian) clustered by fly."""
    from per_abdomen_phase import PAIR_TERM, _gee, _with_pair
    d = _with_pair(ev[ev["group"].isin([TRAINED_GRP, CONTROL_GRP])])
    r = _gee(d, y, "group", CONTROL_GRP, family="gaussian", covars=PAIR_TERM)
    return (np.nan, np.nan) if r.empty or "p" not in r else (float(r["coef"].iloc[0]), float(r["p"].iloc[0]))


def _band(ax, x, m, color, label, lw=2.2):
    mu = np.nanmean(m, 0)
    se = np.nanstd(m, 0) / np.sqrt(np.maximum(1, np.isfinite(m).sum(0)))
    ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.18, lw=0)
    ax.plot(x, mu, color=color, lw=lw, label=label)
    return mu


def _dot(ax, y, m, lo, hi, color, label=None, size=9):
    ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round", zorder=2)
    ax.plot(m, y, "o", ms=size, color=color, mec="white", mew=1.5, zorder=3, label=label)


def _p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def _title(fig, head, sub):
    fig.suptitle(head, fontsize=14, color=TEXT, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.935, sub, fontsize=10, color=TEXT2, ha="left", va="top")


def load():
    ev = pd.read_csv(DATA / "abdomen_phase_events.csv")
    z = np.load(DATA / "abdomen_phase_event_speeds.npz")
    ev["cat"] = ev["cls"].map(CLS2CAT)
    ev["chance_with"] = ev["null_starts together"] + ev["null_inside: abdomen moving"]
    return ev, {k: z[k] for k in z.files}


# ------------------------------------------------------------------ F1 direction ----
def f1(ev, z, plt):
    t3 = pd.read_csv(G / "G3_direction_tests.csv")
    t3 = t3[t3["test"].str.startswith("bend change")].set_index("group")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), gridspec_kw=dict(width_ratios=[2.2, 1]))
    fig.subplots_adjust(top=0.84, hspace=0.45, wspace=0.25, left=0.07, right=0.97, bottom=0.08)
    rel = z["bend"] - np.nanmean(z["bend"][:, PRE - 10:PRE], 1, keepdims=True)
    win = (X >= -2) & (X <= 3)
    for r, (name, m) in enumerate(_sets(ev)):
        ax = axes[r, 0]
        for kind, col, lab in (("extension", BLUE, "extensions"), ("tuck", ORANGE, "tucks")):
            sel = m & ev["kind"].eq(kind).to_numpy()
            _band(ax, X[win], rel[sel][:, win], col, f"{lab} (n={sel.sum()})")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axvline(0, color="#999999", lw=1, ls="--")
        ax.axvspan(0, 1, color="#f2f2f2", zorder=0)
        ax.text(0.5, 0.97, "measured\nwindow", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, color=TEXT2)
        ax.set_ylabel("abdomen bend change (°)\n+ = up,  − = down", color=TEXT2, fontsize=9.5)
        ax.set_xlabel("time from PER onset (s)", color=TEXT2)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        ax.set_title(name, loc="left", fontsize=12, color=TEXT, fontweight="bold")
        _style(ax, "y")
        ax = axes[r, 1]
        g = ev[m]
        for j, (kind, col) in enumerate((("extension", BLUE), ("tuck", ORANGE))):
            gk = g[g["kind"].eq(kind)]
            mu, lo, hi = _fly_boot(gk["dbend_1s"], gk["fly_id"])
            _dot(ax, j, mu, lo, hi, col)
            ax.text(hi + 0.6, j, f"{mu:+.1f}°", va="center", fontsize=10, color=TEXT, fontweight="bold")
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks([0, 1], ["extensions", "tucks"])
        ax.set_ylim(-0.6, 1.8)
        ax.set_xlabel("bend change, 1 s after vs 1 s before onset (°)", color=TEXT2, fontsize=9)
        if IS_3OCT:
            grp = (TRAINED_GRP, CONTROL_GRP)[r]
            p = t3.loc[grp, "p_holm"]
            txt = f"tuck vs extension: Holm {_p(p).replace('p ', '')}"
        elif r == 0:
            p = t3.loc["Sensitivity", "p_holm"]
            txt = f"tuck vs extension: Holm {_p(p).replace('p ', '')}"
        else:
            txt = "trained, control each n.s. (Holm 1.0)"
        ax.text(0.0, 1.02, txt, transform=ax.transAxes, fontsize=9, color=TEXT2)
        _style(ax, "x")
    if IS_3OCT:
        pe = [_t_vs_c(ev[ev["kind"].eq(k)], "dbend_1s")[1] for k in ("extension", "tuck")]
        _title(fig, f"{td.COHORT.label}: abdomen bend around a PER, Training vs Control",
               "Mean abdomen bend relative to the second before PER onset (± 95 % CI over events). Right: mean change "
               "in the grey window,\nfly-clustered 95 % CI; test = GEE clustered by fly. Training vs Control (GEE): "
               f"extensions {_p(pe[0])}, tucks {_p(pe[1])}."
               + ("\nUnlike Sensitivity (tucks −3.8°, extensions +8.6°), July extensions barely bend and tucks "
                  "bend up." if td.COHORT.key == "3oct-july" else
                  (" GEE adds the source pair as a covariate." if td.COHORT.is_pooled else ""))
               + " The sign is set from the proboscis side, so a mirrored rig cannot flip it.")
        return fig
    _title(fig, "After a tuck the abdomen bends down; after an extension it bends up",
           "Mean abdomen bend relative to the second before PER onset (± 95 % CI over events). Right: mean change in "
           "the grey window,\nfly-clustered 95 % CI; test = GEE clustered by fly. Clear only in the Sensitivity flies "
           "(n ≈ 3,600 PERs); Odor10sP has too few.")
    return fig


# ------------------------------------------------------------- F2 sharper alone ----
def f2(ev, z, plt):
    d = ev["kind"].eq("extension").to_numpy()
    pk = np.nanmax(z["per"][:, PRE:PRE + 11], 1)
    dur = (ev["end_s"] - ev["onset_s"]).to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), gridspec_kw=dict(width_ratios=[2, 1, 1]))
    fig.subplots_adjust(top=0.84, hspace=0.5, wspace=0.3, left=0.06, right=0.97, bottom=0.08)
    win = (X >= -1) & (X <= 4)
    ev = ev.assign(_pk=pk, _dur=dur)
    for r, (name, m) in enumerate(_sets(ev)):
        ax = axes[r, 0]
        for cat, col, lab in ((WITH, BLUE, "abdomen moves with the PER"), (ALONE, YELLOW, "PER alone, abdomen at rest")):
            sel = d & m & ev["cat"].eq(cat).to_numpy()
            _band(ax, X[win], z["disp"][sel][:, win], col, f"{lab} (n={sel.sum()})")
        ax.axvline(0, color="#999999", lw=1, ls="--")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_ylabel("proboscis extension\n(eye widths from rest)", color=TEXT2, fontsize=9.5)
        ax.set_xlabel("time from PER onset (s)", color=TEXT2)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        ax.set_title(name, loc="left", fontsize=12, color=TEXT, fontweight="bold")
        _style(ax, "y")
        for c, (vals, xl, fmt) in enumerate(((pk, "peak proboscis speed\nin the first second (eye widths / s)",
                                              "{:.2f}"),
                                             (dur, "extension duration (s)", "{:.1f} s")), start=1):
            ax = axes[r, c]
            sub = ev[d & m].assign(v=vals[d & m])
            sub = sub[sub["cat"].isin([WITH, ALONE])]
            for j, (cat, col) in enumerate(((WITH, BLUE), (ALONE, YELLOW))):
                g = sub[sub["cat"].eq(cat)]
                mu, lo, hi = _fly_boot(g["v"], g["fly_id"])
                _dot(ax, j, mu, lo, hi, col)
                ax.text(hi, j + 0.28, fmt.format(mu), ha="center", fontsize=9.5, color=TEXT, fontweight="bold")
            t = phase_swap_test(sub["v"], sub["cat"], sub["fly_id"], a=WITH, b=ALONE, n_perm=10000)
            ax.text(0.0, 1.02, _p(t["p"]) + " (fly label-swap)", transform=ax.transAxes, fontsize=9, color=TEXT2)
            ax.set_yticks([0, 1], ["with\nabdomen", "alone"])
            ax.set_ylim(-0.6, 1.7)
            ax.set_xlabel(xl, color=TEXT2, fontsize=9)
            _style(ax, "x")
    if IS_3OCT:
        e = ev[d & ev["cat"].isin([WITH, ALONE]).to_numpy()]
        pp, pd_ = _t_vs_c(e, "_pk")[1], _t_vs_c(e, "_dur")[1]
        _title(fig, f"{td.COHORT.label}: PERs with vs without abdomen movement, Training vs Control",
               "Extensions only. Left: mean proboscis extension around onset (± 95 % CI over events). Middle / right: "
               "pooled mean per extension,\nfly-clustered 95 % CI; p = permutation test swapping the labels within "
               f"each fly. Training vs Control (GEE, with + alone pooled): peak speed {_p(pp)}, duration {_p(pd_)}.")
        return fig
    _title(fig, "PERs without abdomen movement are sharper: faster out, faster back",
           "Extensions only. Left: mean proboscis extension around onset (± 95 % CI over events). Middle / right: "
           "pooled mean per extension,\nfly-clustered 95 % CI; p = permutation test swapping the labels within each fly.")
    return fig


# ------------------------------------------------------------- F3 tucks at rest ----
def f3(ev, plt):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(top=0.8, left=0.17, right=0.62, bottom=0.12)
    for i, (ds, name) in enumerate(ROWS[::-1]):
        g = ev[ev["dataset"].eq(ds) & ev["kind"].eq("tuck")].assign(
            y=lambda x: x["cls"].eq("no abdomen movement").astype(float))
        rr = pooled_rate_ci(g, value="y")
        ch = 100 * g["null_no abdomen movement"].mean()
        ax.plot([rr["rate"], ch], [i, i], color="#d9d9d9", lw=3, zorder=1)
        ax.plot(ch, i, "o", ms=11, mfc="white", mec=GREY, mew=2, zorder=2,
                label="expected by chance" if i == 0 else None)
        ax.plot(rr["rate"], i, "o", ms=11, color=ORANGE, mec="white", mew=1.5, zorder=3,
                label="observed" if i == 0 else None)
        ax.text(52, i, f"{int(g['y'].sum())} of {len(g):,} tucks  ({rr['rate']:.1f} %)   vs  {ch:.0f} % by chance",
                va="center", fontsize=9.5, color=TEXT, transform=ax.transData, clip_on=False)
    ax.set_yticks(range(len(ROWS)), [n for _, n in ROWS[::-1]], fontsize=10)
    ax.set_xlim(-1, 50)
    ax.set_xlabel("% of tucks with the abdomen completely at rest", color=TEXT2)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2)
    _style(ax, "x")
    fig.subplots_adjust(bottom=0.2)
    _title(fig, "Tucks almost never happen with the abdomen at rest",
           "Orange: observed % of tucks with no abdomen movement within 1 s. Open circle: the same with each trial's "
           "abdomen movements\nshifted to random times (100 shifts per trial).")
    return fig


# ----------------------------------------------------------- F4 with vs chance ----
def f4(ev, plt):
    d = ev[ev["kind"].eq("extension")]
    specs = [("cat", WITH, "chance_with", "% of extensions with the abdomen moving with them\n"
                                          "(starting together, or inside a moving abdomen)"),
             ("cls", "starts together", "null_starts together", "% of extensions that start at the same moment\n"
                                                                 "as an abdomen movement (within 1 s)")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.subplots_adjust(top=0.8, left=0.14, right=0.97, bottom=0.17, wspace=0.12)
    for ax, (col, val, ncol, xl) in zip(axes, specs):
        for i, (ds, name) in enumerate(ROWS[::-1]):
            g = d[d["dataset"].eq(ds)].assign(y=lambda x: x[col].eq(val).astype(float))
            rr = pooled_rate_ci(g, value="y")
            ch = 100 * g[ncol].mean()
            ax.barh(i + 0.19, rr["rate"], 0.36, color=BLUE, label="observed" if i == 0 else None)
            ax.errorbar(rr["rate"], i + 0.19, xerr=[[rr["rate"] - rr["ci_lo"]], [rr["ci_hi"] - rr["rate"]]],
                        fmt="none", ecolor=TEXT, lw=1.1)
            ax.barh(i - 0.19, ch, 0.36, color="#c8c8c8", label="expected by chance" if i == 0 else None)
            ax.text(rr["ci_hi"] + 1.5, i + 0.19, f"{rr['rate']:.0f} %", va="center", fontsize=9.5, color=TEXT,
                    fontweight="bold")
            ax.text(ch + 1.5, i - 0.19, f"{ch:.0f} %", va="center", fontsize=9, color=TEXT2)
            ax.text(98, i, f"{rr['rate'] / ch:.1f}×", va="center", ha="right", fontsize=13, color=BLUE,
                    fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_xlabel(xl, color=TEXT2, fontsize=9.5)
        _style(ax, "x")
    axes[0].set_yticks(range(len(ROWS)), [n for _, n in ROWS[::-1]], fontsize=10)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(1.05, -0.13), ncol=2)
    _title(fig, "About half of extensions move together with the abdomen: 2–3× more than chance",
           "Blue: observed, pooled over extensions with fly-clustered 95 % CI. Grey: abdomen movements shifted to "
           "random times. Big number = observed ÷ chance.")
    return fig


# --------------------------------------------------------------- F5 abdomen leads ----
def _norm(mu):
    base = np.nanmean(mu[(X >= -3) & (X <= -2)])
    peak = np.nanmax(mu[(X >= -1) & (X <= 1)])
    return 100 * (mu - base) / (peak - base)


def _rise(n, thr=20.0):
    """Time the curve last crosses `thr` % on its way up to the peak."""
    ip = int(np.nanargmax(np.where((X >= -1) & (X <= 1), n, -np.inf)))
    below = np.where(n[:ip] < thr)[0]
    if not len(below):
        return np.nan
    i = below[-1]
    return float(X[i] + (thr - n[i]) / (n[i + 1] - n[i]) / HZ)


def f5(ev, z, plt):
    d = ev["kind"].eq("extension").to_numpy() & ev["cat"].eq(WITH).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    fig.subplots_adjust(top=0.78, left=0.07, right=0.98, bottom=0.13, wspace=0.08)
    win = (X >= -2.5) & (X <= 2.5)
    rng = np.random.default_rng(0)
    for ax, (name, m) in zip(axes, _sets(ev)):
        sel = d & m
        flies = ev.loc[sel, "fly_id"].to_numpy()
        P, A = z["per"][sel], z["abd"][sel]
        nP, nA = _norm(np.nanmean(P, 0)), _norm(np.nanmean(A, 0))
        lead = _rise(nP) - _rise(nA)
        uf = np.unique(flies)
        pos = {f: np.where(flies == f)[0] for f in uf}
        boots = []
        for _ in range(1000):
            ix = np.concatenate([pos[f] for f in rng.choice(uf, len(uf))])
            boots.append(_rise(_norm(np.nanmean(P[ix], 0))) - _rise(_norm(np.nanmean(A[ix], 0))))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        ax.plot(X[win], nA[win], color=BLUE, lw=2.6, label="abdomen speed")
        ax.plot(X[win], nP[win], color=ORANGE, lw=2.6, label="proboscis (PER) speed")
        ax.axhline(20, color="#bbbbbb", lw=0.8, ls=":")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axvline(0, color="#999999", lw=1, ls="--")
        ta, tp = _rise(nA), _rise(nP)
        for tt, col in ((ta, BLUE), (tp, ORANGE)):
            ax.plot(tt, 20, "o", ms=9, color=col, mec="white", mew=1.5, zorder=4)
        ax.annotate("", xy=(tp, 12), xytext=(ta, 12), arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.3))
        ax.text(-2.45, 55, f"abdomen starts {lead:.1f} s earlier\n(95 % CI {lo:.1f} to {hi:.1f} s)",
                ha="left", va="bottom", fontsize=10.5, color=TEXT, fontweight="bold")
        ax.set_title(f"{name}  ·  n = {sel.sum()} coupled extensions", loc="left", fontsize=11.5, color=TEXT,
                     fontweight="bold")
        ax.set_xlabel("time from PER onset (s)", color=TEXT2)
        _style(ax, "y")
    axes[0].set_ylabel("speed, % of its own peak\n(0 = baseline 2–3 s before)", color=TEXT2, fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    _title(fig, "When they move together, the abdomen starts first and the proboscis follows",
           "Coupled extensions only (abdomen moving with the PER). Each speed is scaled to its own peak so the two "
           "share one axis.\nDots: where each curve passes 20 % of its peak; CI from resampling flies.")
    return fig


# ------------------------------------------------------------------- F6 what r is ----
def f6(ev, plt):
    tr = pd.read_csv(DATA / "abdomen_phase_trials.csv")
    r0 = pd.read_csv(DATA / "abdomen_phase_r0.csv").drop(columns="odor", errors="ignore").merge(
        tr[["trial_key", "fly_id", "dataset", "group", "odor_on_s", "odor_off_s"]], on="trial_key")
    xz = np.load(DATA / "abdomen_phase_xcorr.npz")
    xk = pd.Series(xz["keys"]).map(r0.set_index("trial_key")["group"])
    # allow_pickle: ragged per-trial arrays this project's own build step wrote, not outside data
    sz = np.load(DATA / "abdomen_phase_series.npz", allow_pickle=True)
    skeys = list(sz["keys"])
    # example: a Sensitivity trial near the typical r with a coupled and a lone extension
    e = ev[ev["group"].eq("Sensitivity") & ev["kind"].eq("extension")]
    cand = r0[r0["group"].eq("Sensitivity") & r0["all"].between(0.2, 0.3)]
    good = [k for k in cand["trial_key"] if {WITH} <= set(e.loc[e["trial_key"].eq(k), "cat"])
            and (e["trial_key"].eq(k)).sum() >= 2]
    key = good[0]
    i = skeys.index(key)
    a, b = sz["per_speed"][i].astype(float), sz["abd_speed"][i].astype(float)
    t = np.arange(len(a)) / HZ
    row = r0.set_index("trial_key").loc[key]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 2.1], hspace=0.55, wspace=0.22, top=0.86, bottom=0.07,
                          left=0.07, right=0.98)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    for ax, y, col, lab in ((ax1, a, ORANGE, "proboscis speed\n(eye widths / s)"),
                            (ax2, b, BLUE, "abdomen speed\n(° / s)")):
        ax.plot(t, y, color=col, lw=1.3)
        ax.axvspan(row["odor_on_s"], row["odor_off_s"], color="#fff1cc", zorder=0)
        for ee in ev[ev["trial_key"].eq(key)].itertuples():
            ax.axvspan(ee.onset_s - 1, ee.end_s + 1, color="#e6e6e6", zorder=0)
        ax.set_ylabel(lab, color=TEXT2, fontsize=9)
        _style(ax, "y")
    ax1.text(0, 1.06, f"A  One trial: r = {row['all']:.2f} between these two speed traces, moment by moment "
                      "(yellow = odor, grey = PERs ± 1 s, the parts cut out in C)",
             transform=ax1.transAxes, fontsize=11, color=TEXT, fontweight="bold")
    ax2.set_xlabel("time in trial (s)", color=TEXT2)
    # B: r vs lag
    ax = fig.add_subplot(gs[2, 0])
    lags = (np.arange(xz["xc"].shape[1]) - xz["xc"].shape[1] // 2) / HZ
    for (name, grp), col in ((("Sensitivity", "Sensitivity"), BLUE), (("Odor10sP", "Odor10sP"), ORANGE)):
        m = xk.str.startswith(grp).to_numpy()
        ax.plot(lags, np.nanmean(xz["xc"][m], 0), color=col, lw=2.4, label=name)
        ax.plot(lags, np.nanmean(xz["xn"][m], 0), color=col, lw=1.4, ls="--", alpha=0.8,
                label=f"{name}, chance")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(0, color="#999999", lw=1, ls=":")
    ax.set_xlabel("lag (s)   (+ = abdomen later than proboscis)", color=TEXT2)
    ax.set_ylabel("r, mean over trials", color=TEXT2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.text(0, 1.04, "B  r peaks at lag 0 (≈ 0.2); chance is ≈ 0", transform=ax.transAxes, fontsize=11,
            color=TEXT, fontweight="bold")
    _style(ax, "y")
    # C: r with PERs cut out
    ax = fig.add_subplot(gs[2, 1])
    L = xz["xn"].shape[1] // 2
    ch = pd.Series(xz["xn"][:, L], index=xz["keys"])
    r0["chance"] = r0["trial_key"].map(ch)
    conds = [("all", "whole trial", BLUE), ("no_coupled", "coupled PERs cut out", BLUE),
             ("no_per", "every PER cut out", BLUE), ("chance", "chance", GREY)]
    for k, (name, grp) in enumerate((("Sensitivity", "Sensitivity"), ("Odor10sP", "Odor10sP"))):
        g = r0[r0["group"].str.startswith(grp)]
        for j, (c, lab, col) in enumerate(conds):
            y = k * 5 + j
            mu, lo, hi = _fly_boot(g[c], g["fly_id"])
            _dot(ax, y, mu, lo, hi, col if c != "chance" else GREY, size=8)
            ax.text(hi + 0.01, y, f"{mu:.2f}", va="center", fontsize=9, color=TEXT)
        ax.text(-0.005, k * 5 - 0.9, name, fontsize=10.5, color=TEXT, fontweight="bold")
    ax.set_yticks([k * 5 + j for k in range(2) for j in range(4)], [lab for _ in range(2) for _, lab, _ in conds],
                  fontsize=9)
    ax.set_ylim(9, -1.6)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("r at lag 0 (mean over trials, fly-clustered 95 % CI)", color=TEXT2)
    ax.text(0, 1.04, "C  Cutting the PERs out leaves r unchanged", transform=ax.transAxes, fontsize=11,
            color=TEXT, fontweight="bold")
    _style(ax, "x")
    _title(fig, "r = do the proboscis and the abdomen speed up and slow down at the same moments?",
           "It is weak but real (≈ 0.2, chance ≈ 0), and it is not made by the PERs: cut them out and r stays. "
           "The shared signal is the fly's small whole-body\nmovements, which nudge both the proboscis and the "
           "abdomen at once.")
    return fig


# ------------------------------------------------------------- F7 alone by window ----
def f7(ev, plt):
    t4 = pd.read_csv(G / "G4_window_tests.csv")
    t4 = t4[t4["group"].eq("Sensitivity") & t4["kind"].eq("extension")].set_index("term")["p_holm"]
    wins = ["before odor", "during odor", "after odor"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True, gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.subplots_adjust(top=0.8, left=0.08, right=0.98, bottom=0.12, wspace=0.12)
    for ax, (name, m) in zip(axes, _sets(ev)):
        g0 = ev[m & ev["kind"].eq("extension").to_numpy()].assign(
            y=lambda x: x["cls"].eq("no abdomen movement").astype(float))
        for j, w in enumerate(wins):
            g = g0[g0["window"].eq(w)]
            rr = pooled_rate_ci(g, value="y")
            ch = 100 * g["null_no abdomen movement"].mean()
            ax.bar(j, rr["rate"], 0.6, color=YELLOW)
            ax.errorbar(j, rr["rate"], yerr=[[rr["rate"] - rr["ci_lo"]], [rr["ci_hi"] - rr["rate"]]], fmt="none",
                        ecolor=TEXT, lw=1.1)
            ax.plot([j - 0.3, j + 0.3], [ch, ch], color=TEXT2, lw=2, ls=(0, (2, 1.5)),
                    label="expected by chance" if j == 0 else None)
            ax.text(j, rr["ci_hi"] + 1.2, f"{rr['rate']:.0f} %", ha="center", fontsize=11, color=TEXT,
                    fontweight="bold")
            ax.text(j, -3.2, f"n = {len(g)}", ha="center", fontsize=8.5, color=TEXT2)
        ax.set_xticks(range(3), wins, fontsize=10)
        ax.set_ylim(-5, 45)
        ax.set_title(name, loc="left", fontsize=12, color=TEXT, fontweight="bold")
        _style(ax, "y")
        if name.startswith("Sensitivity"):
            for j, term in ((1, "during odor vs before odor"), (2, "after odor vs before odor")):
                y = 30 + 5 * (j - 1)
                ax.plot([0, 0, j, j], [y - 1, y, y, y - 1], color=TEXT2, lw=1)
                ax.text(j / 2, y + 0.5, f"Holm {_p(t4[term]).replace('p ', '')}", ha="center", fontsize=9,
                        color=TEXT)
        else:
            ax.text(0.5, 0.92, "too few extensions without abdomen\nmovement to test", transform=ax.transAxes,
                    ha="center", fontsize=9, color=TEXT2)
    axes[0].set_ylabel("% of extensions with the abdomen at rest", color=TEXT2)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    _title(fig, "The odor brings on PERs without the abdomen: lone extensions double during and after the odor",
           "Yellow: % of extensions with no abdomen movement within 1 s (pooled, fly-clustered 95 % CI). Dashed: "
           "chance. Test: GEE clustered by fly, vs before odor.")
    return fig


# -------------------------------------------------------------- F8 / F9 by score ----
def _scored():
    st = pd.read_csv(DATA / "abdomen_phase_scored_trials.csv")
    return st


def f8(ev, plt):
    st = _scored()
    tt = pd.read_csv(G / "G5_odor_extensions_score_tests.csv")
    e = ev[ev["window"].eq("during odor") & ev["kind"].eq("extension")].merge(
        st[["trial_key", "model_bin", "human_bin", "set"]], on="trial_key")
    e["y"] = e["cls"].ne("no abdomen movement").astype(float)
    panels = [("model_bin", "Sensitivity (pre-test + testing)", "Sensitivity · model scores (every trial)"),
              ("model_bin", "Odor10sP (trained + control)", "Odor10sP · model scores"),
              ("human_bin", "Sensitivity (pre-test + testing)", "Sensitivity · your blinded scores (subset)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    fig.subplots_adjust(top=0.79, left=0.07, right=0.98, bottom=0.13, wspace=0.1)
    bins = ["-1/0/1", "2", ">=3"]
    for ax, (src, s, title) in zip(axes, panels):
        g0 = e[e["set"].eq(s)].dropna(subset=[src])
        for j, b in enumerate(bins):
            g = g0[g0[src].eq(b)]
            if not len(g):
                continue
            rr = pooled_rate_ci(g, value="y")
            ax.bar(j, rr["rate"], 0.62, color=SCORE_BIN_COL[b], edgecolor="#555555" if b == "2" else "none")
            ax.errorbar(j, rr["rate"], yerr=[[rr["rate"] - rr["ci_lo"]], [rr["ci_hi"] - rr["rate"]]], fmt="none",
                        ecolor=TEXT, lw=1.1)
            ax.text(j, 4, f"{rr['rate']:.0f} %\nn = {len(g)}", ha="center", fontsize=9.5,
                    color="white" if b != "2" else TEXT, fontweight="bold")
        tsub = tt[tt["scores"].eq(src.replace("_bin", "")) & tt["set"].eq(s)].set_index("term")
        for k, (term, x0, x1) in enumerate(((">=3 vs -1/0/1", 0, 2), (">=3 vs 2", 1, 2))):
            if term not in tsub.index:
                continue
            ph = tsub.loc[term, "p_holm"]
            txt = "not estimable (a bin is 100 %)" if pd.isna(ph) else f"Holm {_p(ph).replace('p ', '')}"
            y = 104 + 7 * (1 - k)
            ax.plot([x0, x0, x1, x1], [y - 1.5, y, y, y - 1.5], color=TEXT2, lw=1)
            ax.text((x0 + x1) / 2, y + 0.8, txt, ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(range(3), [f"score {SCORE_BIN_LAB[b]}" for b in bins], fontsize=10)
        ax.set_ylim(0, 120)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
        _style(ax, "y")
    axes[0].set_ylabel("% of extensions during the odor\nwith the abdomen moving", color=TEXT2)
    _title(fig, "Clear PERs (score ≥ 3) are less tied to the abdomen than weak ones, by the model's scores",
           "Bars: pooled % with fly-clustered 95 % CI; test: GEE clustered by fly. Your blinded scores (right, far "
           "fewer trials) do not show it.")
    return fig


def f9(plt):
    st = _scored()
    tt = pd.read_csv(G / "G5_score_tests.csv")
    tt = tt[tt["measure"].eq("frac_moving_change")]
    panels = [("model_bin", "Sensitivity (pre-test + testing)", "Sensitivity · model scores"),
              ("model_bin", "Odor10sP (trained + control)", "Odor10sP · model scores"),
              ("human_bin", "Sensitivity (pre-test + testing)", "Sensitivity · your blinded scores (subset)")]
    bins = ["-1/0/1", "2", ">=3"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    fig.subplots_adjust(top=0.79, left=0.07, right=0.98, bottom=0.17, wspace=0.1)
    for ax, (src, s, title) in zip(axes, panels):
        g0 = st[st["set"].eq(s)].dropna(subset=[src])
        for j, b in enumerate(bins):
            g = g0[g0[src].eq(b)]
            if not len(g):
                continue
            for k, (c, col) in enumerate((("frac_moving_pre", "#d0d0d0"), ("frac_moving_odor", SCORE_BIN_COL[b]))):
                mu, lo, hi = _fly_boot(100 * g[c], g["fly_id"])
                x = j + (k - 0.5) * 0.36
                ax.bar(x, mu, 0.34, color=col, edgecolor="#555555" if (b == "2" and k) else "none")
                ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], fmt="none", ecolor=TEXT, lw=1)
                ax.text(x, hi + 1, f"{mu:.0f}", ha="center", fontsize=9, color=TEXT)
            ax.text(j, -7, f"n = {len(g)} trials", ha="center", fontsize=8.5, color=TEXT2)
        tsub = tt[tt["scores"].eq(src.replace("_bin", "")) & tt["set"].eq(s)].set_index("term")
        for k, (term, x0, x1) in enumerate((("2 vs -1/0/1", 0, 1), (">=3 vs -1/0/1", 0, 2))):
            if term not in tsub.index or pd.isna(tsub.loc[term, "p_holm"]):
                continue
            y = 82 + 7 * k
            ax.plot([x0, x0, x1, x1], [y - 1.5, y, y, y - 1.5], color=TEXT2, lw=1)
            ax.text((x0 + x1) / 2, y + 0.8, f"Holm {_p(tsub.loc[term, 'p_holm']).replace('p ', '')}", ha="center",
                    fontsize=8.5, color=TEXT)
        ax.set_xticks(range(3), [f"score {SCORE_BIN_LAB[b]}" for b in bins], fontsize=10)
        ax.set_ylim(0, 94)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
        _style(ax, "y")
    axes[0].set_ylabel("% of time the abdomen is moving", color=TEXT2)
    from matplotlib.patches import Patch
    fig.legend([Patch(color="#d0d0d0"), Patch(color=SCORE_BIN_COL[">=3"])], ["before the odor (same trials)", "during the odor (bar colour = score)"],
               loc="lower center", ncol=2, frameon=False, fontsize=10)
    _title(fig, "In non-responding trials the abdomen goes quieter during the odor; in responding trials it does not",
           "Sensitivity, model scores: −1/0/1 trials drop from 46 to 40 % moving; score 2 rises 41 → 47 %; ≥ 3 stays at "
           "44 %. Test: change from before to\nduring, GEE clustered by fly, vs −1/0/1. Your blinded scores agree for "
           "score 2 (Holm 0.03), not for ≥ 3. Bars pooled over trials, fly-clustered 95 % CI.")
    return fig


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    OUT.mkdir(parents=True, exist_ok=True)
    ev, z = load()
    only = [a for a in sys.argv[1:] if a.startswith("F")]
    figs = {"F1_abdomen_direction_tuck_vs_extension": f1(ev, z, plt),
            "F2_lone_PERs_are_sharper": f2(ev, z, plt),
            "F3_tucks_need_the_abdomen": f3(ev, plt),
            "F4_extensions_with_abdomen_vs_chance": f4(ev, plt),
            "F5_abdomen_leads_the_PER": f5(ev, z, plt),
            "F6_what_r_means": f6(ev, plt),
            "F7_lone_extensions_by_window": f7(ev, plt),
            "F8_coupling_by_score": f8(ev, plt),
            "F9_abdomen_activity_by_score": f9(plt)} if not only else {
        n: f for n, f in (("F1_abdomen_direction_tuck_vs_extension", lambda: f1(ev, z, plt)),
                          ("F2_lone_PERs_are_sharper", lambda: f2(ev, z, plt))) if n.split("_")[0] in only}
    for name, fig in figs.items():
        fig = fig() if callable(fig) else fig
        fig.savefig(OUT / f"{name}.png", dpi=160)
        plt.close(fig)
        print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
