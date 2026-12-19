#!/usr/bin/env python3
"""Cumulative % of flies responding to each odor, Training vs Control (hand-run).

The Training-vs-Control counterpart of ``cumulative_responders.py`` (which draws pre-
vs post-exposure of one cohort). Same curve: of the flies of a group tested on the
odor, the % the model scores as responding (score >= ``--binary-threshold``), each
counted from its first ``--min-run-s`` seconds above its own red line after odor
onset; responders with no such moment are added after odor off, in a shaded zone.

The two groups are different flies, so the test per odor is a two-sided Fisher's
exact test on responders / non-responders (the pubfig's own test), not McNemar.
An odor presented twice (the trained odor) is drawn once per presentation.

Not wired into the pipeline. Usage, for the standard 3Oct July set (23 T / 20 C)::

    python3 scripts/analysis/cumulative_responders_train_vs_control.py \\
        --train-dataset 3Oct-Training-24-0.1 --control-dataset 3Oct-Control-24-0.1 \\
        --predictions-csv ../../Results/PER-Retractions/3Oct-July/_data/model_predictions_3oct_july.csv \\
        --roster ../../Results/PER-Retractions/3Oct-July/_data/roster.csv \\
        --wide ../../Data/CSVs-New-Opto-Flys/all_envelope_rows_wide_combined_base.parquet \\
        --config config/config_new.yaml --label "July cohort" \\
        --out-dir ../../Results/Figures/3Oct-24-0.1_July-rig3-compare/Cumulative-Responders_Training_vs_Control
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scripts.analysis.cumulative_responders as cr  # noqa: E402
from scripts.analysis import odor_bar_palette as pal  # noqa: E402
from scripts.analysis.binarized_per_rasters import (  # noqa: E402
    build_trials,
    resolve_threshold_rule,
)
from scripts.analysis.envelope_visuals import _trained_label  # noqa: E402
from scripts.analysis.score_summary import _load_scores  # noqa: E402

TAG = "cumulative_responders_tvc"
#: (key, legend label), Training first.
GROUPS = (("train", "Training"), ("ctrl", "Control"))
#: The train-vs-control pubfig's dark blue; control a darker step of its gray so a
#: 2 px line still reads on white.
COLORS = {"train": pal.TRAIN_COLOR, "ctrl": "#8a8a8a"}
INK, INK_2 = cr.INK, cr.INK_2


# ---------------------------------------------------------------------------
# Scores: which flies, which odor
# ---------------------------------------------------------------------------


def config_remaps(config: Path | str, datasets: Sequence[str]) -> dict[str, dict[str, str]]:
    """``dataset_overrides.<dataset>.odor_remap`` of the config, per dataset."""
    cfg = yaml.safe_load(Path(config).read_text()) or {}
    overrides = cfg.get("dataset_overrides") or {}
    return {ds: dict((overrides.get(ds) or {}).get("odor_remap") or {}) for ds in datasets}


def read_roster(path: Path | str) -> set[tuple[str, int]]:
    r = pd.read_csv(path)
    fly_col = "fly" if "fly" in r.columns else "batch"
    return {(str(f).strip(), int(n)) for f, n in zip(r[fly_col], r["fly_number"])}


def load_group_scores(predictions_csv: Path | str, *, groups: Mapping[str, str],
                      remap: Mapping[str, Mapping[str, str]],
                      roster: set[tuple[str, int]] | None = None) -> pd.DataFrame:
    """One row per fly x testing trial: group, fly, fly_number, trial, odor, score.

    Odor names are ``_load_scores``'s (light-only trials dropped) put through the
    dataset's ``odor_remap``. An odor a fly met more than once gets ``, exposure k``
    in order of presentation.
    """
    scores = _load_scores(predictions_csv, trial_types=("testing",))
    out = []
    for key, dataset in groups.items():
        g = scores[scores["dataset"].astype(str).str.strip() == dataset].copy()
        if roster is not None:
            keep = [(f, int(n)) in roster for f, n in zip(g["fly"], g["fly_number"])]
            g = g[np.asarray(keep, dtype=bool)]
        mapping = remap.get(dataset, {})
        g["odor"] = g["odor_display"].map(lambda o: mapping.get(o, o))
        g = g.sort_values(["fly", "fly_number", "trial_num"])
        g["k"] = g.groupby(["fly", "fly_number", "odor"]).cumcount() + 1
        repeated = set(g.loc[g["k"] > 1, "odor"])
        g["odor"] = [f"{o}, exposure {k}" if o in repeated else o for o, k in zip(g["odor"], g["k"])]
        g["group"] = key
        g["trial"] = g["trial_num"].astype(int)
        g["fly_number"] = g["fly_number"].astype(int)
        out.append(g[["group", "fly", "fly_number", "trial", "odor", "score"]])
    return pd.concat(out, ignore_index=True)


def fly_table(scores: pd.DataFrame, trials: Mapping[str, pd.DataFrame], *,
              binary_threshold: float, min_run_s: float) -> pd.DataFrame:
    """Add responding and onset (``build_trials`` per group) to each scored trial."""
    rows = []
    for s in scores.itertuples(index=False):
        t = trials.get(s.group)
        r = None
        if t is not None and not t.empty:
            hit = t[(t["fly"].astype(str).str.strip() == s.fly)
                    & (t["fly_number"] == s.fly_number) & (t["trial_index"] == s.trial)]
            r = hit.iloc[0] if len(hit) else None
        onset = (cr.first_run_s(r["binary"], fps=float(r["fps"]), start_s=float(r["odor_on_s"]),
                                end_s=float(r["odor_off_s"]), min_run_s=min_run_s)
                 if r is not None else float("nan"))
        rows.append({
            "group": s.group, "fly": s.fly, "fly_number": s.fly_number, "trial": s.trial,
            "odor": s.odor, "score": float(s.score),
            "responding": bool(float(s.score) >= binary_threshold), "onset_s": onset,
            "odor_on_s": float(r["odor_on_s"]) if r is not None else float("nan"),
            "odor_off_s": float(r["odor_off_s"]) if r is not None else float("nan"),
            "theta": float(r["theta"]) if r is not None else float("nan"),
            "traced": r is not None,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per-odor numbers
# ---------------------------------------------------------------------------


def is_trained(odor: str, trained_label: str | None) -> bool:
    return bool(trained_label) and cr._norm(odor).startswith(cr._norm(trained_label))


def odor_order(odors: Sequence[str], trained_label: str | None) -> list[str]:
    first = sorted(o for o in odors if is_trained(o, trained_label))
    return first + sorted(o for o in odors if o not in first)


def odor_summary(flies: pd.DataFrame, order: Sequence[str], *,
                 trained: Sequence[str] = ()) -> pd.DataFrame:
    rows = []
    for odor in order:
        row = {"odor": odor, "trained": odor in set(trained)}
        counts = {}
        for key, _ in GROUPS:
            g = flies[(flies["odor"] == odor) & (flies["group"] == key)]
            resp = g["responding"].to_numpy(bool)
            onset = g["onset_s"].to_numpy(float)
            timed = resp & np.isfinite(onset)
            counts[key] = (int(resp.sum()), int(resp.size))
            row[f"n_{key}"] = int(resp.size)
            row[f"responding_{key}"] = int(resp.sum())
            row[f"pct_{key}"] = 100.0 * float(resp.mean()) if resp.size else float("nan")
            row[f"no_onset_{key}"] = int((resp & ~np.isfinite(onset)).sum())
            row[f"median_onset_{key}_s"] = (float(np.median(onset[timed])) if timed.any()
                                            else float("nan"))
        (a, n_a), (b, n_b) = counts["train"], counts["ctrl"]
        row["p_fisher"] = (float(fisher_exact([[a, n_a - a], [b, n_b - b]])[1])
                           if n_a and n_b else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def y_top(summary: pd.DataFrame) -> float:
    renamed = summary.rename(columns={"pct_train": "pct_pre", "pct_ctrl": "pct_post"})
    return cr.y_top(renamed)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def draw_panel(ax, flies_odor: pd.DataFrame, *, span: float, odor_off: float, ymax: float,
               end_size: float = 10.0, zone_label: bool = True) -> None:
    """Both groups of one odor: timed curve to the end of the odor, then the zone
    (``cumulative_responders.draw_panel`` with groups for phases)."""
    times = np.arange(0.0, span + cr.CURVE_STEP_S / 2, cr.CURVE_STEP_S)
    end = span + cr.NO_ONSET_S
    ax.axvspan(span, end, color=cr.ZONE, lw=0, zorder=0)
    ax.axvline(odor_off, color=INK_2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    if zone_label:
        ax.text(span + cr.NO_ONSET_S / 2, 0.985, "no clear\nonset",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5,
                color=INK_2, linespacing=1.0)
    line = dict(lw=2.0, zorder=3, solid_capstyle="butt", solid_joinstyle="miter")
    totals = []
    for i, (key, name) in enumerate(GROUPS):
        g = flies_odor[flies_odor["group"] == key]
        n = len(g)
        resp = g["responding"].to_numpy(bool)
        timed = cr.cumulative_percent(g["onset_s"].to_numpy(float), resp, times)
        total = 100.0 * float(resp.sum()) / n if n else 0.0
        color = COLORS[key]
        label = f"{name}: {int(resp.sum())} of {n} flies"
        if total <= timed[-1] + 1e-9:
            ax.step(np.append(times, end), np.append(timed, timed[-1]), where="post",
                    color=color, label=label, **line)
        else:
            x_rise = span + cr.NO_ONSET_S * (i + 1) / 3
            ax.step(np.append(times, x_rise), np.append(timed, timed[-1]), where="post",
                    color=color, label=label, **line)
            ax.plot([x_rise, x_rise], [timed[-1], total], color=color, lw=2.0,
                    ls=(0, (1.2, 1.2)), zorder=3)
            ax.plot([x_rise, end], [total] * 2, color=color, **line)
        totals.append(total)
    for total, y in zip(totals, cr._spread(totals, 0.07 * ymax)):
        ax.text(end + 0.35, y, f"{total:.0f}%", va="center", ha="left", color=INK,
                fontsize=end_size, fontweight="bold", clip_on=False)
    ax.set_xlim(0, end)
    ax.set_ylim(0, ymax)
    ax.set_xticks(list(range(0, int(span) + 1, 5)))
    ax.yaxis.grid(True, color=cr.GRID, lw=0.8)
    ax.set_axisbelow(True)


def _definition(threshold: int, min_run_s: float) -> str:
    return (f"Flies the model scores {threshold} or more (as on the score bars), each counted "
            f"from its first {min_run_s:g} s above its own red line.\nShaded: responders "
            f"never {min_run_s:g} s above it during the odor. Two-sided Fisher's exact p "
            "per odor (Training vs Control), uncorrected.")


def _note(row: pd.Series) -> str:
    note = (f"n = {int(row['n_train'])} vs {int(row['n_ctrl'])} flies, "
            f"{cr.p_text(row['p_fisher'])}")
    return f"trained odor (CS+); {note}" if bool(row["trained"]) else note


def plot_odor(path: Path, flies_odor: pd.DataFrame, row: pd.Series, *, title: str,
              span: float, odor_off: float, ymax: float, threshold: int,
              min_run_s: float) -> None:
    with plt.rc_context(cr._RC):
        fig, ax = plt.subplots(figsize=(8.6, 4.9))
        draw_panel(ax, flies_odor, span=span, odor_off=odor_off, ymax=ymax)
        ax.set_xlabel(cr.X_LABEL)
        ax.set_ylabel(cr.Y_LABEL)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"{row['odor']}: flies responding since odor onset", loc="left",
                     fontweight="bold", color=INK, fontsize=12, pad=58)
        ax.text(0, 1.03, f"{title}. {_note(row)}.\n" + _definition(threshold, min_run_s),
                transform=ax.transAxes, fontsize=8.6, color=INK_2, va="bottom")
        fig.savefig(path, dpi=cr.DPI, bbox_inches="tight")
        plt.close(fig)


def plot_all(path: Path, flies: pd.DataFrame, summary: pd.DataFrame, *, title: str,
             span: float, odor_off: float, ymax: float, threshold: int,
             min_run_s: float) -> None:
    """Every odor on one page, laid out as ``cumulative_responders.plot_all``."""
    n = len(summary)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    pw, ph = 3.3, 2.4
    left, right, wgap = 0.75, 0.55, 1.05
    head, ttl, hgap, bottom = 1.0, 0.5, 0.65, 0.6
    fw = left + ncols * pw + (ncols - 1) * wgap + right
    fh = head + nrows * (ttl + ph) + (nrows - 1) * hgap + bottom
    with plt.rc_context(cr._RC):
        fig = plt.figure(figsize=(fw, fh))
        handles = []
        for i, (_, row) in enumerate(summary.iterrows()):
            r, c = divmod(i, ncols)
            top = fh - head - r * (ttl + ph + hgap) - ttl
            ax = fig.add_axes(((left + c * (pw + wgap)) / fw, (top - ph) / fh, pw / fw, ph / fh))
            draw_panel(ax, flies[flies["odor"] == row["odor"]], span=span, odor_off=odor_off,
                       ymax=ymax, end_size=9.0, zone_label=False)
            ax.set_title(row["odor"], loc="left", fontweight="bold", color=INK, fontsize=10.5,
                         pad=15)
            ax.text(0, 1.02, _note(row), transform=ax.transAxes, fontsize=8, color=INK_2,
                    va="bottom")
            if c == 0:
                ax.set_ylabel(cr.Y_LABEL, fontsize=9)
            if i + ncols >= n:
                ax.set_xlabel(cr.X_LABEL, fontsize=9)
            if i == 0:
                handles, _ = ax.get_legend_handles_labels()
        fig.text(left / fw, 1 - 0.18 / fh, f"{title}: flies responding since odor onset, "
                 "every odor", fontweight="bold", fontsize=12.5, color=INK, va="top")
        fig.text(left / fw, 1 - 0.48 / fh, _definition(threshold, min_run_s), fontsize=8.6,
                 color=INK_2, va="top")
        n_t = int(summary["n_train"].max())
        n_c = int(summary["n_ctrl"].max())
        fig.legend(handles, [f"Training (n={n_t})", f"Control (n={n_c})"], loc="upper right",
                   ncol=2, fontsize=9.5, bbox_to_anchor=(1 - right / fw, 1 - 0.1 / fh))
        fig.savefig(path, dpi=cr.DPI, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def odor_file(odor: str) -> str:
    safe = str(odor).replace("/", "-").replace(",", "").replace(" ", "_")
    return f"{safe}_{TAG}.png"


def _clear(out: Path) -> None:
    for old in [*out.glob(f"*_{TAG}.png"), out / f"{TAG}_summary.csv", out / f"{TAG}_flies.csv"]:
        old.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train-dataset", required=True)
    p.add_argument("--control-dataset", required=True)
    p.add_argument("--predictions-csv", required=True, type=Path)
    p.add_argument("--wide", required=True, type=Path,
                   help="wide envelope table (.parquet or .csv) holding the testing traces")
    p.add_argument("--config", required=True, type=Path,
                   help="red line (analysis.combined.combined_base.wide) and odor_remap")
    p.add_argument("--roster", type=Path, default=None,
                   help="CSV of dataset, batch (or fly), fly_number: only these flies")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--binary-threshold", type=int, default=cr.pvt.BINARY_THRESHOLD)
    p.add_argument("--min-run-s", type=float, default=cr.MIN_RUN_S)
    p.add_argument("--label", default="", help="which flies, for the titles")
    return p


def _read_wide(path: Path, datasets: Sequence[str]) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, filters=[("dataset", "in", list(datasets))])
    df = pd.read_csv(path)
    return df[df["dataset"].astype(str).str.strip().isin(datasets)]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    groups = {"train": args.train_dataset, "ctrl": args.control_dataset}
    remap = config_remaps(args.config, list(groups.values()))
    roster = read_roster(args.roster) if args.roster else None
    scores = load_group_scores(args.predictions_csv, groups=groups, remap=remap, roster=roster)
    for key, ds in groups.items():
        n = scores.loc[scores["group"] == key, ["fly", "fly_number"]].drop_duplicates().shape[0]
        print(f"[cumulative-tvc] {ds}: {n} flies")
        if n == 0:
            raise SystemExit(f"{ds}: no scored testing trials")

    rule = resolve_threshold_rule(args.config)
    wide = _read_wide(args.wide, list(groups.values()))
    trials = {key: build_trials(wide, dataset=ds, trial_type="testing", rule=rule)
              for key, ds in groups.items()}
    flies = fly_table(scores, trials, binary_threshold=args.binary_threshold,
                      min_run_s=args.min_run_s)
    untraced = int((~flies["traced"]).sum())
    if untraced:
        print(f"[cumulative-tvc] {untraced} scored trials have no trace; "
              "a responder among them counts with no onset")

    trained_label = _trained_label(args.train_dataset)
    trained_label = remap.get(args.train_dataset, {}).get(trained_label, trained_label)
    order = odor_order(sorted(flies["odor"].unique()), trained_label)
    trained = [o for o in order if is_trained(o, trained_label)]
    summary = odor_summary(flies, order, trained=trained)

    durations = (flies["odor_off_s"] - flies["odor_on_s"]).to_numpy(float)
    durations = durations[np.isfinite(durations)]
    span = math.ceil(float(durations.max()) * 10) / 10 if durations.size else 30.0
    odor_off = float(np.median(durations)) if durations.size else 30.0
    stem = args.train_dataset.replace("-Training", "")
    title = f"{stem} Training vs Control" + (f", {args.label}" if args.label else "")
    common = dict(title=title, span=span, odor_off=odor_off, ymax=y_top(summary),
                  threshold=args.binary_threshold, min_run_s=args.min_run_s)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _clear(out)
    summary.to_csv(out / f"{TAG}_summary.csv", index=False)
    flies.drop(columns="traced").to_csv(out / f"{TAG}_flies.csv", index=False)
    for _, row in summary.iterrows():
        plot_odor(out / odor_file(row["odor"]), flies[flies["odor"] == row["odor"]], row,
                  **common)
    plot_all(out / f"All_odors_{TAG}.png", flies, summary, **common)
    print(f"[cumulative-tvc] {len(summary)} odors -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
