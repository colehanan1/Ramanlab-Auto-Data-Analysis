#!/usr/bin/env python3
"""Clear figures for PER vs abdomen movement (reads the tables `per_abdomen_phase.py build` writes).

  H1  How many PERs move with the abdomen, per cohort (extensions; tucks)
  H2  What a coupled vs a lone PER looks like: PER speed and abdomen speed around PER onset
  H3  Speed correlation (r at lag 0) with all data, coupled PERs cut out, every PER cut out
  H4  Sensitivity cohorts: pre-test vs post-training test, per dataset

Palette: dataviz reference categorical slots 1-4 (validated light: adjacent CVD dE 11.8, normal 23.8;
contrast WARN -> every segment carries a direct % label).
Hand-run:  PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_phase_figs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import tuck_data as td  # noqa: E402
from per_analysis.cohort import COHORT  # noqa: E402
from per_analysis.stats import holm, phase_swap_test, pooled_rate_ci, sign_flip_test  # noqa: E402

DATA = td.RESULTS_ROOT / "_data"
OUT = td.RESULTS_ROOT / "G_abdomen_phase"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CAT = {  # coupling category -> (phase classes, colour)
    "Abdomen moves with the PER": (("starts together", "inside: abdomen moving"), "#257de0"),
    "PER while abdomen is held curled": (("inside: abdomen held",), "#f47230"),
    "Abdomen moves just before / after": (("abdomen starts at PER end", "abdomen returning to rest", "other"),
                                          "#00b894"),
    "PER alone (abdomen at rest)": (("no abdomen movement",), "#f2a600"),
}
CLS2CAT = {c: k for k, (cs, _) in CAT.items() for c in cs}
ROWS = [(d, f"{pr.label} {k}") for pr in COHORT.pairs
        for d, k in ((pr.training, "trained"), (pr.control, "control"))] + [
        ("IAA-Sensitivity-1-1", "IAA Sensitivity"), ("Hex-Sensitivity-1-0.1", "Hex Sensitivity"),
        ("3Oct-Sensitivity-1-0.1", "3-Oct Sensitivity"), ("Paraffin-Sensitivity-1-100", "Paraffin Sensitivity")]
SENS = [r for r in ROWS if "Sensitivity" in r[0]]
TRIG_HZ, TRIG_PRE = 10.0, 30
ALONE_COL = "#00b894"
ODOR_SHORT = {"3-octonol-0.1": "3-Oct", "benzaldehyde-0.1": "Benz", "citral-1": "Citral",
              "ethylbutyrate-1": "EB", "hexanol-0.1": "Hex", "isoamylacetate-1": "IAA", "linalool-1": "Lin",
              "paraffinoil-100": "Paraffin"}
SENSITIZED = {"IAA-Sensitivity-1-1": "isoamylacetate-1", "Hex-Sensitivity-1-0.1": "hexanol-0.1",
              "3Oct-Sensitivity-1-0.1": "3-octonol-0.1", "Paraffin-Sensitivity-1-100": "paraffinoil-100"}
PHASES = [("pretest", "pre-test", "#7a7a7a"), ("testing", "post-training test", "#257de0")]


def _style(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load():
    ev = pd.read_csv(DATA / "abdomen_phase_events.csv")
    z = np.load(DATA / "abdomen_phase_event_speeds.npz")
    ev["cat"] = ev["cls"].map(CLS2CAT)
    ev["chance_with"] = ev["null_starts together"] + ev["null_inside: abdomen moving"]
    tr = pd.read_csv(DATA / "abdomen_phase_trials.csv")
    r0 = pd.read_csv(DATA / "abdomen_phase_r0.csv").rename(columns={"odor": "odor_r"}).merge(
        tr[["trial_key", "fly_id", "dataset", "phase", "odor"]], on="trial_key")
    return ev, z["per"], z["abd"], r0


def h1(ev, kind, path, plt):
    d = ev[ev["kind"] == kind]
    cats = list(CAT)
    fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    rows = [r for r in ROWS if (d["dataset"] == r[0]).any()]
    for i, (ds, name) in enumerate(rows):
        g = d[d["dataset"] == ds]
        pct = g["cat"].value_counts(normalize=True).reindex(cats).fillna(0) * 100
        left = 0.0
        for c in cats:
            w = pct[c]
            ax.barh(i, w, left=left, height=0.62, color=CAT[c][1], edgecolor="white", linewidth=2)
            if w >= 6:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=9, color=TEXT,
                        fontweight="bold")
            left += w
        ch = 100 * g["chance_with"].mean()
        ax.plot(ch, i - 0.43, marker="v", ms=9, color=TEXT, mec="white", mew=1, clip_on=False, zorder=5)
        ax.text(101, i, f"n = {len(g)} {kind}s, {g['fly_id'].nunique()} flies", va="center", fontsize=8.5,
                color=TEXT2)
    ax.set_yticks(range(len(rows)), [n for _, n in rows], fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {kind}s", color=TEXT2)
    _style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT[c][1]) for c in cats]
    handles.append(plt.Line2D([], [], color=TEXT, marker="v", ls="", ms=9))
    ax.legend(handles, cats + ["chance for 'moves with the PER' (abdomen trace shifted in time)"],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=9)
    word = "extensions (PER)" if kind == "extension" else "tucks (retractions)"
    fig.suptitle(f"When the proboscis moves, is the abdomen moving?  —  {word}", fontsize=13, color=TEXT,
                 x=0.01, ha="left")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _ci_band(ax, x, m, color, label):
    mu = np.nanmean(m, 0)
    se = np.nanstd(m, 0) / np.sqrt(np.maximum(1, np.isfinite(m).sum(0)))
    ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.18, lw=0)
    ax.plot(x, mu, color=color, lw=2, label=label)


def h2(ev, per, abd, alone, path, plt):
    d = ev[ev["kind"] == "extension"]
    al_ds = pd.Series(alone["dataset"])
    al_sets = [al_ds.isin(COHORT.datasets).to_numpy(), al_ds.str.contains("Sensitivity").to_numpy()]
    x = (np.arange(per.shape[1]) - TRIG_PRE) / TRIG_HZ
    sets = [(f"{COHORT.label} (trained + control)", d["dataset"].isin(COHORT.datasets)),
            ("Sensitivity (4 cohorts)", d["group"].eq("Sensitivity"))]
    show = ["Abdomen moves with the PER", "PER alone (abdomen at rest)"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, constrained_layout=True)
    for r, (name, m) in enumerate(sets):
        for c, (arr, ylab) in enumerate(((per, "PER speed (eye widths / s)"), (abd, "abdomen speed (° / s)"))):
            ax = axes[r, c]
            for cat in show:
                sel = (m & d["cat"].eq(cat)).to_numpy()
                idx = d.index[sel]
                if len(idx):
                    _ci_band(ax, x, arr[idx], CAT[cat][1], f"{cat} (n={len(idx)})")
            am = al_sets[r]
            _ci_band(ax, x, alone["per" if c == 0 else "abd"][am], ALONE_COL,
                     f"Abdomen moves alone, no PER within 1 s (n={am.sum()})\n   (aligned to abdomen-movement start)")
            ax.axvline(0, color="#999999", lw=1, ls="--")
            ax.set_ylabel(ylab, color=TEXT2, fontsize=9)
            _style(ax, "y")
            if c == 0:
                ax.text(0.0, 1.03, name, transform=ax.transAxes, fontsize=11, color=TEXT, fontweight="bold")
            if r == 1:
                ax.set_xlabel("time from PER onset (s)   ·   aqua: time from abdomen-movement start", color=TEXT2)
    hs, ls = axes[1, 1].get_legend_handles_labels()
    ls = [l.split(" (n=")[0].replace("\n   ", " ") for l in ls]
    fig.legend(hs, ls, loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    for r in range(2):  # n per row, top-left of each abdomen panel
        _, lr = axes[r, 1].get_legend_handles_labels()
        axes[r, 1].text(0.99, 0.97, "n = " + " · ".join(l.split("(n=")[1].split(")")[0] for l in lr),
                        transform=axes[r, 1].transAxes, ha="right", va="top", fontsize=8.5, color=TEXT2)
    head = ("Coupled PERs: abdomen speed climbs from ~0.6 s before the PER and peaks at PER onset.\n"
            "Lone PERs are sharper: a bigger out-and-back proboscis speed.  Abdomen moving alone: the "
            "proboscis stays still.\n" if COHORT.key == "odor10sp" else       # Odor10sP-run findings
            "Extensions that move with the abdomen vs lone extensions, and abdomen movements with no PER:\n"
            "PER speed (left) and abdomen speed (right) around the event.\n")
    fig.suptitle(head + "(mean ± 95 % CI over events)", fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _fly_boot(v: pd.Series, flies: pd.Series, n=2000, seed=0):
    df = pd.DataFrame(dict(v=v.to_numpy(float), f=flies.to_numpy())).dropna()
    per = df.groupby("f")["v"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    ks = rng.integers(0, len(per), (n, len(per)))
    b = per["sum"].to_numpy()[ks].sum(1) / per["count"].to_numpy()[ks].sum(1)
    return df["v"].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def h3(r0, path, plt):
    conds = [("all", "all data", "#0f4a96"), ("no_coupled", "coupled PERs cut out", "#338ced"),
             ("no_per", "every PER cut out", "#84b9f3")]
    rows = [r for r in ROWS if (r0["dataset"] == r[0]).any()]
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    out = []
    for i, (ds, name) in enumerate(rows):
        g = r0[r0["dataset"] == ds]
        for j, (col, lab, colr) in enumerate(conds):
            m, lo, hi = _fly_boot(g[col], g["fly_id"])
            y = i + (j - 1) * 0.22
            ax.plot([lo, hi], [y, y], color=colr, lw=2)
            ax.plot(m, y, "o", ms=8, color=colr, mec="white", mew=1.5, label=lab if i == 0 else None)
            if j == 0:
                ax.text(m, y - 0.13, f"{m:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
            out.append(dict(dataset=ds, condition=col, mean_r=m, ci_lo=lo, ci_hi=hi, n_trials=g[col].notna().sum(),
                            n_flies=g["fly_id"].nunique()))
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(rows)), [n for _, n in rows], fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("r between PER speed and abdomen speed at the same moment (0 = unrelated, 1 = identical)",
                  color=TEXT2)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="center left")
    if COHORT.key == "odor10sp":                        # the Odor10sP-run finding
        head = ("Do the proboscis and the abdomen speed up at the same moments?  Yes, weakly (r ≈ 0.2) —\n"
                "and cutting the PERs out does not lower it: the shared motion is mostly small, not PERs.\n")
    else:
        o = pd.DataFrame(out)
        mine = o[o["dataset"].isin(COHORT.datasets) & o["condition"].eq("all")]["mean_r"]
        sens = o[o["dataset"].str.contains("Sensitivity") & o["condition"].eq("all")]["mean_r"]
        head = ("Do the proboscis and the abdomen speed up at the same moments?  "
                f"r = {mine.min():.2f}–{mine.max():.2f} in {COHORT.label}, {sens.min():.2f}–{sens.max():.2f} in "
                "Sensitivity.\nLighter dots: the same r with the coupled PERs, or every PER, cut out (±1 s).\n")
    fig.suptitle(head + "(mean over trials, 95 % CI by resampling flies)", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return pd.DataFrame(out)


def h4(ev, r0, path, plt):
    phases = [("pretest", "pre-test", "#7a7a7a"), ("testing", "post-training test", "#257de0")]
    fig, axes = plt.subplots(3, len(SENS), figsize=(13, 9), constrained_layout=True, sharey="row")
    rows_out = []
    specs = [("extension", "% of extensions with the abdomen moving"), ("tuck", "% of tucks with the abdomen moving")]
    for c, (ds, name) in enumerate(SENS):
        for r, (kind, ylab) in enumerate(specs):
            ax = axes[r, c]
            g = ev[(ev["dataset"] == ds) & (ev["kind"] == kind)].assign(
                y=lambda x: x["cat"].eq("Abdomen moves with the PER").astype(float))
            for j, (ph, lab, colr) in enumerate(phases):
                gp = g[g["phase"] == ph]
                if not len(gp):
                    continue
                rr = pooled_rate_ci(gp, value="y")
                ax.bar(j, rr["rate"], 0.6, color=colr)
                ax.errorbar(j, rr["rate"], yerr=[[rr["rate"] - rr["ci_lo"]], [rr["ci_hi"] - rr["rate"]]],
                            fmt="none", ecolor=TEXT, lw=1.2, capsize=0)
                ax.text(j, 3, f"{rr['rate']:.0f}%\nn={len(gp)}", ha="center", va="bottom", fontsize=8.5,
                        color="white", fontweight="bold")
            pf = g.groupby(["fly_id", "phase"])["y"].mean().unstack()
            pf = pf.dropna() if {"pretest", "testing"} <= set(pf.columns) else pf.iloc[:0]
            p = sign_flip_test((pf["testing"] - pf["pretest"]).to_numpy(float), n_perm=10000)["p"] \
                if len(pf) >= 5 else np.nan
            rows_out.append(dict(dataset=ds, measure=f"{kind}s moving with abdomen (%)", n_flies_paired=len(pf),
                                 pre=100 * g[g.phase.eq("pretest")]["y"].mean(),
                                 post=100 * g[g.phase.eq("testing")]["y"].mean(), p_signflip=p, ax=(r, c)))
            ax.set_xticks([0, 1], [p_[1] for p_ in phases], fontsize=8.5)
            ax.set_ylim(0, 100)
            _style(ax, "y")
            if c == 0:
                ax.set_ylabel(ylab, color=TEXT2, fontsize=9)
            if r == 0:
                ax.set_title(name, fontsize=11, color=TEXT, fontweight="bold")
        # speed correlation, per fly, pre vs post
        ax = axes[2, c]
        g = r0[r0["dataset"] == ds]
        pf = g.groupby(["fly_id", "phase"])["all"].mean().unstack()
        pf = pf.dropna() if {"pretest", "testing"} <= set(pf.columns) else pf.iloc[:0]
        for _, v in pf.iterrows():
            ax.plot([0, 1], [v["pretest"], v["testing"]], color="#cfcfcf", lw=0.8, zorder=1)
        for j, (ph, lab, colr) in enumerate(phases):
            m, lo, hi = _fly_boot(g[g.phase.eq(ph)]["all"], g[g.phase.eq(ph)]["fly_id"])
            ax.plot([j, j], [lo, hi], color=colr, lw=3, zorder=3)
            ax.plot(j, m, "o", ms=9, color=colr, mec="white", mew=1.5, zorder=4)
            ax.text(j + 0.08, m, f"{m:.2f}", va="center", fontsize=8.5, color=TEXT)
        p = sign_flip_test((pf["testing"] - pf["pretest"]).to_numpy(float), n_perm=10000)["p"] if len(pf) >= 5 else np.nan
        rows_out.append(dict(dataset=ds, measure="speed r at lag 0", n_flies_paired=len(pf), pre=pf["pretest"].mean(),
                             post=pf["testing"].mean(), p_signflip=p, ax=(2, c)))
        ax.set_xticks([0, 1], [p_[1] for p_ in phases], fontsize=8.5)
        ax.set_xlim(-0.4, 1.5)
        ax.axhline(0, color="#999999", lw=0.8)
        _style(ax, "y")
        if c == 0:
            ax.set_ylabel("PER–abdomen speed r (lag 0)\ngrey = one fly", color=TEXT2, fontsize=9)
    t = pd.DataFrame(rows_out)
    t["p_holm"] = holm(t["p_signflip"].to_numpy(float))
    for rr in t.itertuples():
        ax = axes[rr.ax]
        txt = "too few paired flies" if np.isnan(rr.p_signflip) else f"p = {rr.p_signflip:.3f}, Holm {rr.p_holm:.2f}"
        ax.text(0.5, 0.97, f"{txt}  ({rr.n_flies_paired} paired flies)", transform=ax.transAxes, ha="center",
                va="top", fontsize=8, color=TEXT2)
    fig.suptitle("Sensitivity flies: does PER–abdomen coupling change from the pre-test to the post-training "
                 "test?\nbars: pooled % with fly-clustered 95 % CI; p: per-fly paired sign-flip test",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return t.drop(columns="ax")


def h5(ev, r0, path, plt):
    """Pre-test vs post-training test, per odor, PERs starting during the odor only."""
    d = ev[ev["window"].eq("during odor")].assign(y=lambda x: x["cat"].eq("Abdomen moves with the PER").astype(float))
    specs = [("extension", "% of extensions (during odor)\nwith the abdomen moving"),
             ("tuck", "% of tucks (during odor)\nwith the abdomen moving"),
             ("r", "PER–abdomen speed r\nduring the odor (trial mean)")]
    fig, axes = plt.subplots(3, len(SENS), figsize=(17, 10.5), constrained_layout=True, sharey="row")
    rows = []
    for c, (ds, name) in enumerate(SENS):
        odors = [o for o in ODOR_SHORT if o in set(ev.loc[ev["dataset"].eq(ds), "odor"])]
        for r, (kind, ylab) in enumerate(specs):
            ax = axes[r, c]
            for i, od in enumerate(odors):
                if od == SENSITIZED[ds]:
                    ax.axvspan(i - 0.45, i + 0.45, color="#fff1cc", zorder=0)
                if kind == "r":
                    g = r0[r0["dataset"].eq(ds) & r0["odor"].eq(od)].rename(columns={"odor_r": "v"})
                else:
                    g = d[d["dataset"].eq(ds) & d["odor"].eq(od) & d["kind"].eq(kind)].rename(columns={"y": "v"})
                ns, vals = [], []
                for j, (ph, lab, colr) in enumerate(PHASES):
                    gp = g[g["phase"].eq(ph)]
                    ns.append(len(gp))
                    if len(gp) < 3:
                        vals.append(np.nan)
                        continue
                    if kind == "r":
                        m, lo, hi = _fly_boot(gp["v"], gp["fly_id"])
                    else:
                        rr = pooled_rate_ci(gp, value="v")
                        m, lo, hi = rr["rate"], rr["ci_lo"], rr["ci_hi"]
                    xx = i + (j - 0.5) * 0.34
                    ax.plot([xx, xx], [lo, hi], color=colr, lw=2.2, zorder=2, solid_capstyle="round")
                    ax.plot(xx, m, "o", ms=8, color=colr, mec="white", mew=1.5, zorder=3,
                            label=lab if (i == 0 and r == 0 and c == 0) else None)
                    vals.append(m)
                if np.isfinite(vals).all():
                    ax.plot([i - 0.17, i + 0.17], vals, color="#b5b5b5", lw=1, zorder=1)
                t = phase_swap_test(g["v"], g["phase"], g["fly_id"], a="pretest", b="testing", n_perm=10000, seed=i) \
                    if min(ns) >= 3 else {"diff": np.nan, "p": np.nan}
                rows.append(dict(dataset=ds, odor=od, measure=kind, n_pre=ns[0], n_post=ns[1],
                                 pre=vals[0], post=vals[1], diff=t["diff"], p=t["p"], ax=(r, c), x=i))
            ax.set_xticks(range(len(odors)), [ODOR_SHORT[o] for o in odors], fontsize=9)
            for lab_, od in zip(ax.get_xticklabels(), odors):
                if od == SENSITIZED[ds]:
                    lab_.set_fontweight("bold")
            ax.set_xlim(-0.6, len(odors) - 0.4)
            if kind == "r":
                ax.axhline(0, color="#999999", lw=0.8)
            else:
                ax.set_ylim(-2, 118)
                ax.set_yticks([0, 25, 50, 75, 100])
            _style(ax, "y")
            if c == 0:
                ax.set_ylabel(ylab, color=TEXT2, fontsize=9.5)
            if r == 0:
                ax.set_title(name, fontsize=12, color=TEXT, fontweight="bold", loc="left")
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for kind in ("extension", "tuck", "r"):
        m = t["measure"].eq(kind) & t["p"].notna()
        t.loc[m, "p_holm"] = holm(t.loc[m, "p"].to_numpy(float))
    ymax = {0: 112, 1: 112}
    for rr in t.itertuples():
        ax = axes[rr.ax]
        y = ymax.get(rr.ax[0], ax.get_ylim()[1])
        if rr.ax[0] == 2:
            lo_, hi_ = axes[2, 0].get_ylim()
            y = hi_ - 0.04 * (hi_ - lo_)
        txt = "n<3" if np.isnan(rr.p) else (f"p {rr.p:.3f}" if rr.p >= 0.001 else "p<0.001")
        bold = np.isfinite(rr.p_holm) and rr.p_holm < 0.05
        ax.text(rr.x, y, txt + (" *" if bold else ""), ha="center", va="top", fontsize=7.5,
                color=TEXT if bold else TEXT2, fontweight="bold" if bold else "normal")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left", ncol=2)
    fig.suptitle("Sensitivity flies, per odor, PERs during the odor only: does PER–abdomen coupling change "
                 "from the pre-test to the post-training test?\n"
                 "dot = pooled % (or trial-mean r) with fly-clustered 95 % CI; shaded = the cohort's sensitized odor; "
                 "p = within-fly label-swap permutation test (* = Holm < 0.05 within the row); n per dot in the CSV",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return t.drop(columns=["ax", "x"])


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    ev, per, abd, r0 = load()
    alone = np.load(DATA / "abdomen_alone_speeds.npz")
    h1(ev, "extension", OUT / "H1_extensions_with_abdomen.png", plt)
    h1(ev, "tuck", OUT / "H1b_tucks_with_abdomen.png", plt)
    h2(ev, per, abd, alone, OUT / "H2_coupled_vs_lone_PER_speeds.png", plt)
    t5 = h5(ev, r0, OUT / "H5_sensitivity_pre_vs_post_per_odor_during_odor.png", plt)
    t5.to_csv(OUT / "H5_sensitivity_pre_vs_post_per_odor_during_odor.csv", index=False)
    t3 = h3(r0, OUT / "H3_speed_correlation_removed.png", plt)
    t4 = h4(ev, r0, OUT / "H4_sensitivity_pre_vs_post.png", plt)
    t3.to_csv(OUT / "H3_speed_correlation_removed.csv", index=False)
    t4.to_csv(OUT / "H4_sensitivity_pre_vs_post.csv", index=False)
    pct = ev.groupby(["dataset", "kind"])["cat"].value_counts(normalize=True).mul(100).round(1)
    pct.rename("pct").reset_index().to_csv(OUT / "H1_categories.csv", index=False)
    print(t3.round(3).to_string())
    print(t4.round(4).to_string())
    print(t5.round(3).to_string())
    print(pct.unstack().round(1).to_string())


if __name__ == "__main__":
    main()
