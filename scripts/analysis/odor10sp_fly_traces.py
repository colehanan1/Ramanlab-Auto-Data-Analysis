#!/usr/bin/env python3
"""Per-odor test traces for the 10 s IAA cohort: every fly + the mean (or median).

Hand-run (2026-11-30). One figure per dataset (training arm, control arm). One
panel per presented odor, IAA's two exposures (testing_1 and the last odor
trial) kept as separate panels. Each panel draws every fly's full trial as a
thin line, aligned on that trial's odor onset, and the mean as a bold line.

Each fly contributes one trial per panel, so the mean is the plain mean over
trials (never a mean of per-fly means); --stat median draws the median instead. Flagged flies (flagged-flys-truth.csv,
state != 1) and frozen rows are left out; light-only probes are not drawn.

    python3 scripts/analysis/odor10sp_fly_traces.py [--stat median]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from fbpipe.config import canon_fly_number, load_flagged_fly_exclusions  # noqa: E402

DATA = Path("/home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys")
DATASETS = ("IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1")
TRAINED_KEY = "isoamylacetate"
# Trained odor's rig label by dataset prefix; main() sets TRAINED_KEY per dataset
# (first panels + bold title). 3-Oct is spelled "3-octonol" on the rigs.
TRAINED_KEYS = {"IAA": "isoamylacetate", "3Oct": "3-octonol"}


def trained_key(dataset: str) -> str:
    return TRAINED_KEYS.get(str(dataset).split("-", 1)[0], "isoamylacetate")
# Centre line: "mean" or "median" over the panel's trials (set by --stat).
STAT = "mean"


def center(grid: np.ndarray) -> np.ndarray:
    return np.nanmedian(grid, axis=0) if STAT == "median" else np.nanmean(grid, axis=0)


PRETTY = {
    "isoamylacetate": "Isoamyl acetate", "3-octonol": "3-Octanol",
    "3-octanol": "3-Octanol", "benzaldehyde": "Benzaldehyde", "citral": "Citral",
    "ethylbutyrate": "Ethyl butyrate", "hexanol": "Hexanol", "linalool": "Linalool",
    "paraffinoil": "Paraffin oil",
}


def odor_of(label: str) -> str:
    return re.sub(r"^testing_\d+_", "", str(label)).strip().lower()


def trial_num(label: str) -> int:
    m = re.match(r"^testing_(\d+)", str(label))
    return int(m.group(1)) if m else -1


def panel_title(odor: str) -> str:
    m = re.match(r"^(.*?)-(\d+(?:\.\d+)?)(?: (\d+))?$", odor)
    if not m:
        return odor
    name, conc, n = m.groups()
    title = f"{PRETTY.get(name, name)} {conc}"
    if n:
        title += " (1st)" if n == "1" else " (2nd)" if n == "2" else f" ({n}th)"
    return title


def load(dataset: str, wide: Path, flagged_csv: Path) -> pd.DataFrame:
    df = pd.read_parquet(wide, filters=[("dataset", "==", dataset)])
    df = df[df["trial_type"].astype(str).str.lower().eq("testing")]
    df = df[~df["frozen"].fillna(False).astype(bool)]
    ex = load_flagged_fly_exclusions(flagged_csv)
    keep = [
        (dataset, str(f).strip(), canon_fly_number(n)) not in ex
        for f, n in zip(df["fly"], df["fly_number"])
    ]
    df = df[keep].copy()
    df["odor"] = df["trial_label"].map(odor_of)
    df = df[~df["odor"].str.contains("lightonly")]
    df["tnum"] = df["trial_label"].map(trial_num)
    df["fly_id"] = df["fly"].astype(str) + " f" + df["fly_number"].map(canon_fly_number)
    # Number repeated presentations of one odor within a fly (IAA 1st / 2nd).
    df = df.sort_values(["fly_id", "tnum"])
    rep = df.groupby(["fly_id", "odor"]).cumcount() + 1
    n_per = df.groupby(["fly_id", "odor"])["odor"].transform("size")
    df["panel"] = np.where(n_per > 1, df["odor"] + " " + rep.astype(str), df["odor"])
    return df


def on_grid(row: pd.Series, dv: list[str], t: np.ndarray) -> np.ndarray:
    series = row[dv].to_numpy(dtype=float)
    idx = np.round((float(row["trial_odor_on_s"]) + t) * float(row["fps"])).astype(int)
    out = np.full(t.size, np.nan)
    ok = (idx >= 0) & (idx < series.size)
    out[ok] = series[idx[ok]]
    return out


def panel_order(panels: list[str]) -> list[str]:
    trained = sorted(p for p in panels if p.startswith(TRAINED_KEY))
    paraffin = [p for p in panels if p.startswith("paraffin")]
    rest = sorted(p for p in panels if p not in trained and p not in paraffin)
    return trained + rest + paraffin


def draw_panel(ax, sub: pd.DataFrame, panel: str, dv: list[str], t: np.ndarray,
               fly_color: dict, odor_span: float) -> None:
    grid = np.vstack([on_grid(r, dv, t) for _, r in sub.iterrows()])
    ax.axvspan(0, odor_span, color="#2a78d6", alpha=0.12, lw=0, zorder=0)
    for (_, r), y in zip(sub.iterrows(), grid):
        ax.plot(t, y, color=fly_color[r["fly_id"]], lw=0.8, alpha=0.6, zorder=2)
    ax.plot(t, center(grid), color="black", lw=2.6, zorder=3)
    bold = panel.startswith(TRAINED_KEY)
    ax.set_title(f"{panel_title(panel)}   (n={len(sub)} trials)",
                 fontsize=12, fontweight="bold" if bold else "normal",
                 color="#1f3a68" if bold else "black")
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def legend_handles(flies: list[str], fly_color: dict) -> list:
    h = [plt.Line2D([], [], color="black", lw=2.6, label=STAT.capitalize())]
    h += [plt.Line2D([], [], color=fly_color[f], lw=1.2, label=f) for f in flies]
    h += [plt.Rectangle((0, 0), 1, 1, color="#2a78d6", alpha=0.12, label="Odor on")]
    return h


def plot_per_odor(dataset: str, df: pd.DataFrame, out_dir: Path, pre_s: float,
                  post_s: float, bin_s: float) -> list[Path]:
    """One figure per odor panel (trained odor 1st / 2nd separate)."""
    dv = [c for c in df.columns if c.startswith("dir_val_")]
    t = np.arange(-pre_s, post_s, bin_s) + bin_s / 2
    flies = sorted(df["fly_id"].unique())
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(flies), 2)))
    fly_color = dict(zip(flies, colors))
    odor_span = float((df["trial_odor_off_s"] - df["trial_odor_on_s"]).median())
    arm = "Training" if "-Training-" in dataset else "Control"
    ds_dir = out_dir / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, panel in enumerate(panel_order(list(df["panel"].unique())), start=1):
        sub = df[df["panel"] == panel]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        draw_panel(ax, sub, panel, dv, t, fly_color, odor_span)
        ax.set_xlim(-pre_s, post_s)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Time from odor onset (s)")
        ax.set_ylabel("Extension (% of fly's range)")
        fig.suptitle(f"{dataset} ({arm})", fontsize=12, fontweight="bold")
        fig.legend(handles=legend_handles(flies, fly_color), loc="center left",
                   bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False,
                   title=f"{len(flies)} flies")
        fig.tight_layout()
        slug = re.sub(r"[^A-Za-z0-9.-]+", "_", panel).strip("_")
        out = ds_dir / f"{i:02d}_{slug}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)
        saved.append(out)
    return saved


def plot(dataset: str, df: pd.DataFrame, out_dir: Path, pre_s: float, post_s: float,
         bin_s: float) -> Path:
    dv = [c for c in df.columns if c.startswith("dir_val_")]
    t = np.arange(-pre_s, post_s, bin_s) + bin_s / 2
    flies = sorted(df["fly_id"].unique())
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(flies), 2)))
    fly_color = dict(zip(flies, colors))
    panels = panel_order(list(df["panel"].unique()))
    odor_span = float((df["trial_odor_off_s"] - df["trial_odor_on_s"]).median())

    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 3.6 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, panel in zip(axes.flat, panels):
        sub = df[df["panel"] == panel]
        grid = np.vstack([on_grid(r, dv, t) for _, r in sub.iterrows()])
        ax.axvspan(0, odor_span, color="#2a78d6", alpha=0.12, lw=0, zorder=0)
        for (_, r), y in zip(sub.iterrows(), grid):
            ax.plot(t, y, color=fly_color[r["fly_id"]], lw=0.7, alpha=0.55, zorder=2)
        ax.plot(t, center(grid), color="black", lw=2.4, zorder=3)
        bold = panel.startswith(TRAINED_KEY)
        ax.set_title(f"{panel_title(panel)}   (n={len(sub)} trials)",
                     fontsize=11, fontweight="bold" if bold else "normal",
                     color="#1f3a68" if bold else "black")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Time from odor onset (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Extension (% of fly's range)")
    axes[0, 0].set_xlim(-pre_s, post_s)

    handles = [plt.Line2D([], [], color="black", lw=2.4, label=STAT.capitalize())]
    handles += [plt.Line2D([], [], color=fly_color[f], lw=1.2, label=f) for f in flies]
    handles += [plt.Rectangle((0, 0), 1, 1, color="#2a78d6", alpha=0.12, label="Odor on")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
               fontsize=8, frameon=False, title=f"{len(flies)} flies")
    arm = "Training" if "-Training-" in dataset else "Control"
    fig.suptitle(f"{dataset} — test traces per odor, every fly + {STAT} ({arm})",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{dataset}_test_traces_every_fly_and_{STAT}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wide", type=Path, default=DATA / "all_envelope_rows_wide_combined_base.parquet")
    ap.add_argument("--flagged-csv", type=Path, default=DATA / "flagged-flys-truth.csv")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("/home/ramanlab/Documents/cole/Results/Figures/Odor10sP-Fly-Traces"))
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--pre-s", type=float, default=30.0)
    ap.add_argument("--post-s", type=float, default=40.0)
    ap.add_argument("--bin-s", type=float, default=0.1)
    ap.add_argument("--stat", choices=("mean", "median"), default="mean",
                    help="Bold centre line; median writes into <out-dir>/Median/.")
    a = ap.parse_args(argv)
    global STAT, TRAINED_KEY
    STAT = a.stat
    if STAT == "median":
        a.out_dir = a.out_dir / "Median"
    for ds in a.dataset or DATASETS:
        TRAINED_KEY = trained_key(ds)
        df = load(ds, a.wide, a.flagged_csv)
        print(f"[{ds}] {df['fly_id'].nunique()} flies, {len(df)} test trials")
        print("  saved", plot(ds, df, a.out_dir, a.pre_s, a.post_s, a.bin_s))
        for out in plot_per_odor(ds, df, a.out_dir, a.pre_s, a.post_s, a.bin_s):
            print("  saved", out)


if __name__ == "__main__":
    main()
