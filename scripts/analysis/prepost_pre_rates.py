"""Pre-test response per odor, pre 1 and pre 2, every cohort pooled.

User 2026-12-18: "I just want the pres for all datasets combined, 2 bars,
pre 1 and 2, for each odor", once on the normal odor window and once on the
custom (Combined) window, to see which odor has the highest pre %.

    panels   Normal   production scores, scored [on + 1, off + 1), baseline [0, on)
             Combined ``prepost_window_variants`` Combined scores,
                      scored [on + 0.5, off + 0.5 + 2), baseline [on - 10, on)
    bars     per odor: 1st and 2nd pre-test presentation, cohorts pooled
             (responses / trials, one trial per fly per bar), odors ordered by
             both presentations pooled, highest first

Trials and flies are the pre/post bar figures': flagged flies out, light-only
out, only fly-odor pairs with 2 pre + 2 post trials. Whiskers are the
fly-clustered 95 % CI those figures use.

The Combined scores are read from what ``prepost_window_variants.py --variants
Combined`` wrote; run that first for any dataset missing there.

Writes ``Pre-vs-Post-Repeats-Pre-Rates/`` (PNG, PDF, CSV). Hand-run; not wired
into the pipeline.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fbpipe.analysis import fly_stats as fs  # noqa: E402
from scripts.analysis import prepost_repeats_comparison as prc  # noqa: E402
from scripts.analysis import prepost_window_variants as pwv  # noqa: E402

DEFAULT_DATASETS = (
    "Hex-PrePost10sTrain10sP-Training-24-0.1",
    "IAA-PrePost10sTrain30sP-Training-24-1",
    "IAA-PrePost10sP-Training-24-1",
    "Benz-Pre1Post2Train10sP-Training-24-0.1",   # user 2026-12-21
)

# Pre/post repetitions per cohort; anything unlisted runs the symmetric 2+2
# panels. Benz-Pre1Post2 shows each odor ONCE before training and twice after,
# so under the 2+2 default complete_flies() drops all 13 of its flies and the
# cohort silently contributes nothing.
REPS = {"Benz-Pre1Post2Train10sP-Training-24-0.1": (1, 2)}

OUT_FOLDER = "Pre-vs-Post-Repeats-Pre-Rates"
STEM = "pre_by_presentation_all_cohorts"


def reps_for(dataset: str) -> tuple[int, int]:
    """This cohort's (n_pre, n_post); the symmetric panels need no entry."""
    return REPS.get(dataset, (2, 2))


@dataclass(frozen=True)
class Window:
    label: str
    variant: pwv.Variant


WINDOWS = (Window("Normal", pwv.PRODUCTION), Window("Combined", pwv.VARIANTS["Combined"]))


def pre_by_presentation(trials: pd.DataFrame) -> pd.DataFrame:
    """Per odor x pre-test presentation (1, 2): pooled % responding with its CI.

    Every dataset in ``trials`` is pooled; a fly is (dataset, fly, fly_number), so
    flies of different datasets never merge. Rows come odor by odor, the odor with
    the highest pre-test % (both presentations pooled) first.
    """
    pre = trials[trials["phase"] == "pre"]
    rows = []
    for (odor, pres), g in pre.groupby(["odor", "presentation"]):
        ids = g[prc.KEY].astype(str).agg("|".join, axis=1)
        pct, lo, hi = fs.fly_cluster_rate_ci(g["responded"].to_numpy(), ids.to_numpy())
        rows.append(dict(odor=odor, presentation=int(pres), k=int(g["responded"].sum()),
                         n=len(g), n_flies=int(ids.nunique()), pct=pct, ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    pooled = pre.groupby("odor")["responded"].mean().mul(100).rename("odor_pct")
    out = out.merge(pooled, left_on="odor", right_index=True)
    out = out.sort_values(["odor_pct", "odor", "presentation"], ascending=[False, True, True],
                          kind="mergesort")
    return out.reset_index(drop=True)


def _predictions(window: Window, dataset: str, paths: dict, root: Path) -> Path:
    if window.variant is pwv.PRODUCTION:
        return paths["predictions_csv"]
    bars, _ = pwv.variant_folders(root, window.variant)
    stem = prc._safe_dirname(dataset)
    p = bars / stem / f"{stem}_model_predictions_{window.variant.name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run prepost_window_variants.py "
                                f"--variants {window.variant.name} --datasets {dataset}")
    return p


def _timing(dataset: str, paths: dict) -> tuple[float, float]:
    template = pwv.load_template(paths["predictions_csv"], [dataset])
    return pwv.cohort_timing(pwv.load_wide(paths["wide"], template))


def build_table(datasets: Sequence[str], paths: dict, root: Path) -> pd.DataFrame:
    """Both windows' pooled pre 1 / pre 2 rows, every dataset together."""
    frames = []
    for w in WINDOWS:
        parts = []
        for ds in datasets:
            trials = prc.load_trials(_predictions(w, ds, paths, root), datasets=[ds],
                                     flagged_flies_csv=paths["flagged_flies_csv"],
                                     binary_threshold=paths["binary_threshold"])
            n_pre, n_post = reps_for(ds)
            sub, _ = prc.complete_flies(trials[trials["dataset_canon"] == ds],
                                        n_pre=n_pre, n_post=n_post)
            parts.append(sub)
        r = pre_by_presentation(pd.concat(parts, ignore_index=True))
        r.insert(0, "window", w.label)
        frames.append(r)
    return pd.concat(frames, ignore_index=True)


def plot(table: pd.DataFrame, datasets: Sequence[str], on: float, off: float, model_delay_s,
         path: Path) -> None:
    plt.rcParams.update(prc._RC)
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(13, 4.6), sharey=True, squeeze=False)
    width = 0.38
    for ax, w in zip(axes[0], WINDOWS):
        r = table[table["window"] == w.label]
        odors = list(dict.fromkeys(r["odor"]))
        for pres, color, hatch, dx in ((1, prc.PRE_1, None, -width / 2),
                                       (2, prc.PRE_2, prc.SECOND_HATCH, width / 2)):
            rp = r[r["presentation"] == pres].set_index("odor").reindex(odors)
            x = np.arange(len(odors)) + dx
            pct, lo, hi = (rp[c].to_numpy(float) for c in ("pct", "ci_lo", "ci_hi"))
            ax.bar(x, pct, width, color=color, alpha=0.55, edgecolor=color, linewidth=1.0,
                   hatch=hatch, label=f"Pre-test, {'1st' if pres == 1 else '2nd'}")
            ax.errorbar(x, pct, yerr=[pct - lo, hi - pct], fmt="none", ecolor=prc.INK,
                        elinewidth=0.7, capsize=2)
            for xx, h, k, n in zip(x, hi, rp["k"], rp["n"]):
                ax.text(xx, h + 1.5, f"{int(k)}/{int(n)}", ha="center", va="bottom",
                        fontsize=6.5, color=prc.INK)
        ax.set_xticks(range(len(odors)))
        ax.set_xticklabels(odors, rotation=30, ha="right")
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color=prc.GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        # The 1st- and 2nd-presentation bars can rest on different flies: a
        # cohort with one pre-test repetition (Benz-Pre1Post2) only has a 1st.
        n1 = int(r.loc[r["presentation"] == 1, "n_flies"].max())
        n2 = int(r.loc[r["presentation"] == 2, "n_flies"].max())
        n_txt = f"n={n1} flies" if n1 == n2 else f"n={n1} flies (1st) / {n2} (2nd)"
        desc = pwv.describe(w.variant, on=on, off=off, model_delay_s=model_delay_s)
        ax.set_title(f"{w.label} window: {desc}  ·  {n_txt}", loc="left", fontsize=9)
    axes[0, 0].set_ylabel("% of pre-test trials responding\n(score ≥ 2; 1 trial per fly per bar)")
    axes[0, 0].legend(loc="upper right")
    asym = [d for d in datasets if reps_for(d)[0] == 1]
    note = ("" if not asym else
            " " + ", ".join(asym) + " shows each odor ONCE before training, so it enters the "
            "1st-presentation bars only: the 1st vs 2nd gap is partly a difference of flies, "
            "not of repeat exposure.")
    fig.suptitle(f"Pre-test response per odor, all {len(datasets)} pre/post cohorts pooled — "
                 "highest first", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.02, "Cohorts: " + ", ".join(datasets) + "." + note + " Odor order: both "
             "pre-test presentations pooled. Whiskers: fly-clustered 95 % CI. Flagged flies "
             "excluded. Combined = the existing model on a window it was not trained on.",
             fontsize=7, style="italic", color=prc.INK_MUTED, ha="left", va="top", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run(config_path: Path, datasets: Sequence[str], results_root: Path | None = None) -> Path:
    paths = pwv.paths_from_config(config_path)
    root = Path(results_root) if results_root is not None else paths["results_root"]
    out_dir = root / OUT_FOLDER
    pwv.assert_not_production(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = build_table(datasets, paths, root)
    table.to_csv(out_dir / f"{STEM}.csv", index=False)
    _, cfg = pwv.load_model(paths["model_path"])
    timings = [_timing(ds, paths) for ds in datasets]
    on, off = timings[0]
    if any(abs(a - on) > 0.05 or abs(b - off) > 0.05 for a, b in timings):
        raise ValueError(f"cohorts' odor timing differs, one window label cannot fit: {timings}")
    png = out_dir / f"{STEM}.png"
    plot(table, datasets, on, off, cfg.odor_delay_s, png)
    return png


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config_new.yaml")
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--results-root", type=Path, default=None)
    args = ap.parse_args(argv)
    print(f"[pre-rates] {run(args.config, args.datasets, args.results_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
