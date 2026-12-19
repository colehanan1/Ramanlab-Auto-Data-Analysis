#!/usr/bin/env python3
"""Publication figure: raw-trace AUC during / before, Training vs Control, per
odor, for the IAA-Odor10sP cohort.

Hand-run (2026-12-07). Reads the ``per_trial.csv`` written by
``odor10sp_training_report.py`` (one test trial per fly per odor, flagged flies
and the light-only probe already dropped), so its numbers and the
``01_metrics_by_odor_stats.csv`` Mann-Whitney p-values are the same data.

One dot per fly; the bar is the median and the whisker the interquartile range.
Flies are the unit of the per-odor two-sided Mann-Whitney U test. The y-axis is
log-scaled (the ratio is skewed); the dashed line at 1 means equal area before
and during the odor.

Colors: categorical slots 1-2 of the dataviz reference palette (blue / orange),
validated light mode (CVD dE 26.6, normal-vision dE 35.2). Orange is below 3:1
on white, so identity is also carried by the legend, the x positions and the
labelled n.

    python3 scripts/analysis/pubfig_auc_ratio_odor10sp.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

OUT = Path("/home/ramanlab/Documents/cole/Results/Training/IAA-Odor10sP")
ARMS = ("Training", "Control")
COLOR = {"Training": "#257de0", "Control": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
POOLED = "IAA (1st + 2nd)"
TRAINED = {"IAA (1st)", "IAA (2nd)", POOLED}
ORDER = [POOLED, "IAA (1st)", "IAA (2nd)", "3-Octanol 0.1", "Benzaldehyde 0.1", "Citral 1",
         "Ethyl butyrate 1", "Hexanol 0.1", "Linalool 1", "Paraffin oil 100"]
LABEL = {
    POOLED: "IAA 1%\nboth tests", "IAA (1st)": "IAA 1%\n1st test", "IAA (2nd)": "IAA 1%\n2nd test",
    "3-Octanol 0.1": "3-Octanol\n0.1%", "Benzaldehyde 0.1": "Benzaldehyde\n0.1%",
    "Citral 1": "Citral\n1%", "Ethyl butyrate 1": "Ethyl butyrate\n1%",
    "Hexanol 0.1": "Hexanol\n0.1%", "Linalool 1": "Linalool\n1%",
    "Paraffin oil 100": "Paraffin oil\n(solvent)",
}


def _p_text(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def pool_iaa(t: pd.DataFrame) -> pd.DataFrame:
    """Merge each fly's two IAA tests into one value: summed AUC during over
    summed AUC before, so the fly stays the unit and no ratio is averaged."""
    iaa = t[t.odor.isin(["IAA (1st)", "IAA (2nd)"])]
    pooled = (iaa.groupby(["arm", "fly_id"], as_index=False)[["auc_before_raw", "auc_during_raw"]].sum())
    pooled["auc_ratio_raw"] = pooled.auc_during_raw / pooled.auc_before_raw
    pooled["odor"] = POOLED
    return pd.concat([pooled, t[~t.index.isin(iaa.index)]], ignore_index=True)


def stats(t: pd.DataFrame, odors: list[str]) -> pd.DataFrame:
    rows = []
    for odor in odors:
        s = t[t.odor == odor]
        a = s.loc[s.arm == "Training", "auc_ratio_raw"].dropna()
        b = s.loc[s.arm == "Control", "auc_ratio_raw"].dropna()
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append({
            "odor": odor, "n_train_flies": len(a), "n_ctrl_flies": len(b),
            "median_train": a.median(), "q1_train": a.quantile(.25), "q3_train": a.quantile(.75),
            "median_ctrl": b.median(), "q1_ctrl": b.quantile(.25), "q3_ctrl": b.quantile(.75),
            "p_mannwhitney": p,
        })
    return pd.DataFrame(rows)


def draw(t: pd.DataFrame, st: pd.DataFrame, odors: list[str], out_stem: Path,
         note: str = "") -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=300)
    rng = np.random.default_rng(7)
    offset, half = 0.19, 0.11
    for i, odor in enumerate(odors):
        if odor in TRAINED:
            ax.axvspan(i - 0.48, i + 0.48, color="#f4f4f4", zorder=0, lw=0)
        for arm, dx in zip(ARMS, (-offset, offset)):
            v = t.loc[(t.odor == odor) & (t.arm == arm), "auc_ratio_raw"].dropna().to_numpy()
            x = i + dx + rng.uniform(-0.065, 0.065, len(v))
            ax.scatter(x, v, s=13, color=COLOR[arm], alpha=0.75, edgecolors="white",
                       linewidths=0.5, zorder=3)
            q1, med, q3 = np.quantile(v, [.25, .5, .75])
            ax.plot([i + dx, i + dx], [q1, q3], color=TEXT, lw=1.0, zorder=4, solid_capstyle="round")
            ax.plot([i + dx - half, i + dx + half], [med, med], color=TEXT, lw=2.0, zorder=4,
                    solid_capstyle="round")
    ax.set_yscale("log")
    ymin, ymax = 0.1, 2.0
    ax.set_ylim(ymin, ymax)
    ticks = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.axhline(1.0, color=TEXT_2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(len(odors) - 0.5, 1.0, "  equal area", va="center", ha="left", fontsize=7.5,
            color=TEXT_2, clip_on=False)

    for i, row in st.iterrows():
        p = row.p_mannwhitney
        sig = p < 0.05
        ax.text(i, ymax * 0.93, _p_text(p) + (" *" if sig else ""), ha="center", va="top",
                fontsize=7.5, color=TEXT if sig else TEXT_2, fontweight="bold" if sig else "normal")

    ax.set_xticks(range(len(odors)))
    ax.set_xticklabels([LABEL.get(o, o) for o in odors], fontsize=8, color=TEXT)
    for lab, odor in zip(ax.get_xticklabels(), odors):
        if odor in TRAINED:
            lab.set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=3, width=0.6)
    ax.set_xlim(-0.55, len(odors) - 0.45)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.set_ylabel("Proboscis response\nAUC during odor / AUC before (log scale)", fontsize=8.5)

    n_tr = int(st.n_train_flies.max())
    n_ct = int(st.n_ctrl_flies.max())
    handles = [plt.Line2D([], [], ls="", marker="o", ms=5, mfc=COLOR[a], mec="white", mew=0.5)
               for a in ARMS]
    ax.legend(handles, [f"Training (n = {n_tr} flies)", f"Control (n = {n_ct} flies)"],
              loc="upper left", bbox_to_anchor=(-0.01, 1.13), ncol=2, frameon=False,
              fontsize=8.5, handletextpad=0.3, columnspacing=1.6)
    fig.text(0.01, 0.985, "IAA-Odor10sP: training vs control, response area by odor",
             fontsize=10.5, fontweight="bold", color=TEXT, va="top")
    fig.text(0.99, 0.012,
             "Dots = flies; bar = median, line = IQR. Two-sided Mann-Whitney U per odor, "
             "flies as the unit. Shaded = trained odor (IAA, isoamyl acetate)." + note,
             fontsize=6.5, color=TEXT_2, ha="right", va="bottom")
    fig.subplots_adjust(left=0.1, right=0.92, top=0.84, bottom=0.19)
    for ext in ("png", "svg"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"saved {out_stem}.png/.svg")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-trial", type=Path, default=OUT / "per_trial.csv")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--pool-iaa", action="store_true",
                    help="one IAA column: each fly's two IAA tests pooled (summed areas)")
    a = ap.parse_args(argv)
    t = pd.read_csv(a.per_trial)
    if a.pool_iaa:
        t = pool_iaa(t)
    odors = [o for o in ORDER if o in set(t.odor)] + sorted(set(t.odor) - set(ORDER))
    st = stats(t, odors)
    stem = a.out_dir / ("pubfig_auc_ratio_raw_train_vs_ctrl_IAA-Odor10sP"
                        + ("_iaa_pooled" if a.pool_iaa else ""))
    st.to_csv(stem.with_suffix(".csv"), index=False)
    note = ("\nIAA both tests = per fly, AUC summed over the 1st and 2nd test (during / before)."
            if a.pool_iaa else "")
    draw(t, st, odors, stem, note)


if __name__ == "__main__":
    main()
