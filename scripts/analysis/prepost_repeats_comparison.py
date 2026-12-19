"""Pre-test vs post-test PER when every odor is presented TWICE in each panel.

Protocol (PiCode config_v2_A_prepost10s.yaml, IAA-PrePost10sP-Training-*):

    pretest_1..16  ->  30 min  ->  training_1..6  ->  30 min  ->  testing_1..16

The 7 vials + the paraffin click each run twice per panel (two shuffled rounds),
and the post-test repeats the pre-test's order. Every fly is its own baseline.

Two figures per dataset:

``*_by_presentation``  descriptive. Per odor, four bars: % of flies responding
    on the 1st and 2nd pre-test presentation and the 1st and 2nd post-test
    presentation. One trial per fly per bar, so each bar is k/n flies with a
    Wilson 95 % interval. No test is drawn here; the comparison is the next
    figure.

``*_paired``  the comparison. Per odor, pre vs post with each fly's two
    presentations of that odor combined: a fly scores 0, 50 or 100 % per phase.
    Bars pool trials (responses / 2n trials, never a mean of per-fly means;
    with two trials per fly the two coincide) with a fly-clustered 95 %
    interval. One line per fly joins its pre and post value. Test: exact
    two-sided Wilcoxon signed-rank on the per-fly post - pre differences (ties
    handled exactly; flies with no change carry no information). n counts
    FLIES, the paired unit. Every odor shows its raw p; the Holm-adjusted p
    across the odors is printed beside it and written to the CSV.

What the design cannot say: there is no untrained control arm, so a pre -> post
change mixes training with ~1 h more time in the rig (habituation, satiety,
fatigue). The paraffin click is the within-session check for an unspecific
shift; a change seen on every odor, paraffin included, is not odor-specific.
The figure captions say so.

A response is a model score >= ``binary_threshold`` (2, as everywhere in the
pipeline). Light-only trials are dropped. Flies whose FLY-State in the flagged
truth table is not 1 are excluded, as in every other figure step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fbpipe.analysis import fly_stats as fs  # noqa: E402
from scripts.analysis.envelope_visuals import (  # noqa: E402
    NON_REACTIVE_SPAN_PX,
    _safe_dirname,
    _trained_label,
    is_trained_odor,
)
from scripts.analysis.score_summary import _load_scores  # noqa: E402

BINARY_THRESHOLD = 2
KEY = ["dataset_canon", "fly", "fly_number"]

# User's pick (2026-12-14): pre-test red / orange, post-test blue / green
# (1st / 2nd presentation). 2nd-presentation bars are also hatched, so the
# pairs stay apart in greyscale and for colour-blind readers.
PRE_1 = "#c62828"        # red
PRE_2 = "#f28c28"        # orange
POST_1 = "#1f5fbf"       # blue
POST_2 = "#2e9d4f"       # green
PRE_COLOR = PRE_1        # pooled pre-test (paired figure)
POST_COLOR = POST_1      # pooled post-test (paired figure)
SECOND_HATCH = "////"
INK = "#1a1a19"
INK_MUTED = "#6b6b66"
GRID = "#e4e4e0"

_RC = {
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9,
    "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 8.5,
    "ytick.labelsize": 9, "legend.fontsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED, "legend.frameon": False,
}

CAVEAT = ("No untrained control: a pre→post change also includes ~1 h more in the rig. "
          "Paraffin is the within-session check for an unspecific shift.")


# ── data ────────────────────────────────────────────────────────────────────
def load_trials(predictions_csv, *, datasets: Sequence[str] | None = None,
                flagged_flies_csv: str = "",
                binary_threshold: int = BINARY_THRESHOLD) -> pd.DataFrame:
    """One row per scored pre/post trial: KEY, phase, odor, presentation, responded."""
    raw = (pd.read_csv(predictions_csv) if not isinstance(predictions_csv, pd.DataFrame)
           else predictions_csv)
    if datasets:
        raw = raw[raw["dataset"].astype(str).str.strip().isin(set(datasets))]
    threshold = (NON_REACTIVE_SPAN_PX if flagged_flies_csv and Path(flagged_flies_csv).exists()
                 else None)
    frames = []
    for phase, trial_type in (("pre", "pretest"), ("post", "testing")):
        try:
            df = _load_scores(raw, threshold=threshold, flagged_flies_csv=flagged_flies_csv,
                              trial_types=(trial_type,))
        except RuntimeError:
            continue
        df = df[KEY + ["trial_num", "odor_display", "score"]].dropna(subset=["score"])
        df = df.sort_values(KEY + ["trial_num"])
        df["presentation"] = df.groupby(KEY + ["odor_display"]).cumcount() + 1
        df["phase"] = phase
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=KEY + ["phase", "odor", "presentation", "score", "responded"])
    out = pd.concat(frames, ignore_index=True).rename(columns={"odor_display": "odor"})
    out["responded"] = out["score"] >= binary_threshold
    return out


def complete_flies(trials: pd.DataFrame, n_presentations: int = 2, *,
                   n_pre: int | None = None,
                   n_post: int | None = None) -> tuple[pd.DataFrame, int]:
    """Keep (fly, odor) with exactly ``n_pre`` pre and ``n_post`` post trials.

    A fly-odor missing a trial (or with an extra one, e.g. an aborted-session
    orphan) has no clean within-fly comparison; it is dropped and counted.

    The two counts default to ``n_presentations`` (2), the IAA/hexanol panels.
    Benz-Pre1Post2* shows each odor once in the pre-test and twice in the
    post-test, so it passes ``n_pre=1, n_post=2``; under the symmetric default
    every one of its pairs would be dropped and the figure would render at n=0.
    """
    n_pre = n_presentations if n_pre is None else n_pre
    n_post = n_presentations if n_post is None else n_post
    counts = trials.groupby(KEY + ["odor", "phase"]).size().unstack("phase")
    ok = counts.index[(counts.get("pre") == n_pre) & (counts.get("post") == n_post)]
    keep = trials.set_index(KEY + ["odor"]).index.isin(ok)
    n_dropped = int(len(counts) - len(ok))
    return trials[keep].copy(), n_dropped


def parse_presentations(values: Sequence[str]) -> dict[str, tuple[int, int]]:
    """``["Cohort=1,2", ...]`` -> ``{"Cohort": (n_pre, n_post)}``.

    Refused rather than defaulted on anything malformed: a silent fall back to
    2+2 on a 1+2 cohort renders an empty figure set, which looks like "no data
    yet" instead of a configuration mistake.
    """
    out: dict[str, tuple[int, int]] = {}
    for item in values or ():
        name, sep, spec = str(item).partition("=")
        parts = [p.strip() for p in spec.split(",")]
        if not sep or not name.strip() or len(parts) != 2:
            raise ValueError(f"--presentations wants DATASET=PRE,POST; got {item!r}")
        try:
            pre, post = (int(p) for p in parts)
        except ValueError:
            raise ValueError(f"--presentations counts must be integers; got {item!r}") from None
        if pre < 1 or post < 1:
            raise ValueError(f"--presentations counts must be >= 1; got {item!r}")
        out[name.strip()] = (pre, post)
    return out


def reps_for(dataset: str, presentations: Mapping[str, tuple[int, int]] | None) -> tuple[int, int]:
    """This dataset's (pre, post) repetitions; the 2+2 panels need no entry."""
    return (presentations or {}).get(dataset, (2, 2))


def odor_order(odors: Sequence[str], trained: str) -> list[str]:
    """Trained odor first, paraffin last, the rest alphabetical."""
    odors = list(dict.fromkeys(odors))
    tr = [o for o in odors if is_trained_odor(o, trained)]
    par = [o for o in odors if "paraffin" in o.casefold() and o not in tr]
    rest = sorted((o for o in odors if o not in tr and o not in par), key=str.casefold)
    return tr + rest + par


def presentation_summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (odor, phase, pres), g in trials.groupby(["odor", "phase", "presentation"]):
        ids = g[KEY].astype(str).agg("|".join, axis=1)
        pct, lo, hi = fs.fly_cluster_rate_ci(g["responded"].to_numpy(), ids.to_numpy())
        rows.append(dict(odor=odor, phase=phase, presentation=int(pres),
                         k=int(g["responded"].sum()), n_flies=int(ids.nunique()),
                         pct=pct, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def per_fly_rates(trials: pd.DataFrame) -> pd.DataFrame:
    """Per (fly, odor): pre and post % responding over that fly's two presentations."""
    r = (trials.groupby(KEY + ["odor", "phase"])["responded"].mean().mul(100)
         .unstack("phase").reset_index())
    r["diff"] = r["post"] - r["pre"]
    return r


def paired_summary(trials: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for odor, g in trials.groupby("odor"):
        rec = dict(odor=odor)
        for phase in ("pre", "post"):
            gp = g[g["phase"] == phase]
            ids = gp[KEY].astype(str).agg("|".join, axis=1)
            pct, lo, hi = fs.fly_cluster_rate_ci(gp["responded"].to_numpy(), ids.to_numpy())
            rec.update({f"{phase}_pct": pct, f"{phase}_lo": lo, f"{phase}_hi": hi,
                        f"{phase}_k": int(gp["responded"].sum()), f"{phase}_trials": len(gp)})
        d = rates.loc[rates["odor"] == odor, "diff"].to_numpy()
        rec["n_flies"] = int(d.size)
        rec["n_changed"] = int(np.sum(d != 0))
        rec["n_up"], rec["n_down"] = int(np.sum(d > 0)), int(np.sum(d < 0))
        rec["p_wilcoxon"] = fs.wilcoxon_signed_rank_p(d)
        rows.append(rec)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = fs.holm_adjust(out["p_wilcoxon"].tolist())
    return out


# ── figures ─────────────────────────────────────────────────────────────────
def _fmt_p(p) -> str:
    if p is None or not np.isfinite(float(p)):
        return "no change"
    p = float(p)
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.1 else f"p={p:.2f}"


def _rate_axis(ax, n_flies: int) -> None:
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel(f"% responding (n={n_flies} flies)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _xlabels(ax, odors, trained):
    ax.set_xticks(range(len(odors)))
    ax.set_xticklabels(odors, rotation=30, ha="right")
    for lab, od in zip(ax.get_xticklabels(), odors):
        if is_trained_odor(od, trained):
            lab.set_fontweight("bold")


def presentation_bars(summary: pd.DataFrame) -> list[tuple[str, int, str, str]]:
    """``(phase, presentation, colour, legend label)`` for every bar there is data for.

    Derived from the summary rather than hardcoded at four: a cohort with one
    pre-test and two post-test repetitions (Benz-Pre1Post2*) draws three bars,
    and the 2+2 panels still draw their four in the old order and colours.
    """
    palette = {"pre": (PRE_1, PRE_2), "post": (POST_1, POST_2)}
    names = {"pre": "Pre-test", "post": "Post-test"}
    bars: list[tuple[str, int, str, str]] = []
    for phase in ("pre", "post"):
        colours = palette[phase]
        for pres in sorted(summary.loc[summary.phase == phase, "presentation"].unique()):
            pres = int(pres)
            bars.append((phase, pres, colours[min(pres - 1, len(colours) - 1)],
                         f"{names[phase]}, trial {pres}"))
    return bars


def plot_by_presentation(summary: pd.DataFrame, odors, *, dataset, trained, n_flies, path) -> None:
    bars = presentation_bars(summary)
    w = 0.8 / max(len(bars), 1)
    centre = (len(bars) - 1) / 2
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(max(7.0, 1.05 * len(odors) + 1.5), 4.2))
        for j, (phase, pres, color, label) in enumerate(bars):
            xs, ys, err, txt = [], [], [[], []], []
            for i, od in enumerate(odors):
                row = summary[(summary.odor == od) & (summary.phase == phase)
                              & (summary.presentation == pres)]
                if row.empty:
                    continue
                r = row.iloc[0]
                xs.append(i + (j - centre) * w)
                ys.append(r.pct)
                err[0].append(r.pct - r.ci_lo)
                err[1].append(r.ci_hi - r.pct)
                txt.append(f"{r.k}/{r.n_flies}")
            ax.bar(xs, ys, w, color=color, edgecolor="white", linewidth=0.5, label=label,
                   hatch=SECOND_HATCH if pres == 2 else None)
            ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
            for x, t, top in zip(xs, txt, np.array(ys) + np.array(err[1])):
                ax.text(x, top + 1.5, t, ha="center", va="bottom", fontsize=5,
                        color=INK)
        _rate_axis(ax, n_flies)
        _xlabels(ax, odors, trained)
        ax.legend(ncol=max(len(bars), 1), loc="lower left", bbox_to_anchor=(0, 1.0))
        ax.set_title(f"{dataset}: each presentation separately", loc="left", pad=24)
        fig.text(0.01, -0.06,
                 "Bars: % of flies responding (score ≥ 2) on that presentation; error bars: "
                 "Wilson 95 % CI; labels k/n flies. Descriptive only, no test.\n" + CAVEAT,
                 fontsize=7, color=INK_MUTED, ha="left", va="top")
        fig.savefig(path)
        fig.savefig(Path(path).with_suffix(".pdf"))
        plt.close(fig)


def plot_paired(summary: pd.DataFrame, rates: pd.DataFrame, odors, *, dataset, trained,
                n_flies, path, reps: tuple[int, int] = (2, 2)) -> None:
    """Top: pooled pre vs post rate per odor. Bottom: each fly's post − pre change.

    With two presentations a fly's rate per phase is 0, 50 or 100 %, so its
    change is one of −100/−50/0/+50/+100 pp. With one pre-test presentation
    (Benz-Pre1Post2*) the pre rate is 0 or 100 and the step is still 50.
    The bottom panel stacks one dot per fly at that value: it is the exact data
    the Wilcoxon test ranks.
    """
    n_pre, n_post = reps
    step = 100 / max(n_pre, n_post)
    per_phase = (f"{n_pre} per fly per phase" if n_pre == n_post
                 else f"{n_pre} pre / {n_post} post per fly")
    w = 0.34
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(max(7.0, 1.0 * len(odors) + 1.5), 6.0))
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        axd = fig.add_subplot(gs[1], sharex=ax)
        for i, od in enumerate(odors):
            s = summary[summary.odor == od]
            if s.empty:
                continue
            s = s.iloc[0]
            for x, phase, color in ((i - w / 2, "pre", PRE_COLOR), (i + w / 2, "post", POST_COLOR)):
                pct, lo, hi = s[f"{phase}_pct"], s[f"{phase}_lo"], s[f"{phase}_hi"]
                ax.bar(x, pct, w, color=color, alpha=0.45, edgecolor=color, linewidth=1.0)
                ax.errorbar(x, pct, yerr=[[pct - lo], [hi - pct]], fmt="none", ecolor=INK,
                            elinewidth=0.8, capsize=2)
                ax.text(x, hi + 1.5, f"{s[f'{phase}_k']}/{s[f'{phase}_trials']}",
                        ha="center", va="bottom", fontsize=5, color=INK)
            changed = np.isfinite(float(s.p_wilcoxon)) if s.p_wilcoxon is not None else False
            ax.text(i, 104, f"{_fmt_p(s.p_wilcoxon)}\nHolm {_fmt_p(s.p_holm)}"
                    if changed else "no fly changed", ha="center", va="bottom", fontsize=6,
                    color=INK)
            # per-fly change, one dot per fly
            d = rates.loc[rates.odor == od, "diff"].round().astype(int)
            for v, n in d.value_counts().sort_index().items():
                dx = min(0.07, 0.8 / max(n, 1))
                xs = i + (np.arange(n) - (n - 1) / 2) * dx
                c = POST_COLOR if v > 0 else PRE_COLOR if v < 0 else INK_MUTED
                axd.scatter(xs, np.full(n, v), s=16, color=c, edgecolors="white",
                            linewidths=0.4, zorder=3)
        _rate_axis(ax, n_flies)
        ax.set_ylim(0, 120)
        ax.set_ylabel(f"% of trials responding\n(n={n_flies} flies × {n_pre})"
                      if n_pre == n_post else
                      f"% of trials responding\n(n={n_flies} flies, {n_pre} pre / {n_post} post)")
        ax.tick_params(axis="x", labelbottom=False)
        from matplotlib.patches import Patch
        _all = {1: "the single presentation", 2: "both presentations"}
        ax.legend(handles=[Patch(color=PRE_COLOR, alpha=0.55,
                                 label=f"Pre-test ({_all.get(n_pre, f'all {n_pre} presentations')})"),
                           Patch(color=POST_COLOR, alpha=0.55,
                                 label=f"Post-test ({_all.get(n_post, f'all {n_post} presentations')})")],
                  loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
        ax.set_title(f"{dataset}: within-fly pre vs post", loc="left", pad=24)

        axd.axhline(0, color=INK_MUTED, linewidth=0.8, zorder=1)
        axd.set_ylim(-115, 115)
        axd.set_yticks([-100, -50, 0, 50, 100])
        axd.set_yticklabels(["−100", "−50", "0", "+50", "+100"])
        axd.set_ylabel("Per-fly change,\npost − pre (pp)")
        axd.yaxis.grid(True, color=GRID, linewidth=0.6)
        axd.set_axisbelow(True)
        axd.set_xlim(-0.6, len(odors) - 0.4)
        _xlabels(axd, odors, trained)

        fig.text(0.01, -0.03,
                 f"Top: % of trials responding (score ≥ 2), {per_phase}, pooled "
                 "(not a mean of means); labels k/trials; error bars: fly-clustered 95 % CI.\n"
                 "Bottom: one dot per fly; a fly's rate per phase is a multiple of "
                 f"{step:g} %, so its change is −100…+100 in steps of {step:g}. "
                 "Blue = up, red = down, grey = same.\n"
                 "p: exact two-sided Wilcoxon signed-rank on the per-fly changes (n = flies); "
                 f"Holm across {len(odors)} odors.\n" + CAVEAT,
                 fontsize=7, color=INK_MUTED, ha="left", va="top")
        fig.savefig(path)
        fig.savefig(Path(path).with_suffix(".pdf"))
        plt.close(fig)


def render_dataset(trials: pd.DataFrame, *, dataset: str, out_dir: Path,
                   reps: tuple[int, int] = (2, 2)) -> list[Path]:
    n_pre, n_post = reps
    sub, n_dropped = complete_flies(trials[trials["dataset_canon"] == dataset],
                                    n_pre=n_pre, n_post=n_post)
    if sub.empty:
        print(f"[prepost-repeats] {dataset}: no fly with {n_pre} pre + {n_post} post "
              "per odor — skipped.")
        return []
    trained = _trained_label(dataset)
    odors = odor_order(sub["odor"].unique(), trained)
    n_flies = int(sub[KEY].drop_duplicates().shape[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_dirname(dataset)
    pres = presentation_summary(sub)
    rates = per_fly_rates(sub)
    paired = paired_summary(sub, rates)
    pres.to_csv(out_dir / f"{stem}_by_presentation.csv", index=False)
    paired.to_csv(out_dir / f"{stem}_paired_summary.csv", index=False)
    rates.to_csv(out_dir / f"{stem}_per_fly_rates.csv", index=False)
    p1 = out_dir / f"{stem}_by_presentation.png"
    p2 = out_dir / f"{stem}_paired.png"
    plot_by_presentation(pres, odors, dataset=dataset, trained=trained, n_flies=n_flies, path=p1)
    plot_paired(paired, rates, odors, dataset=dataset, trained=trained, n_flies=n_flies,
                path=p2, reps=reps)
    if n_dropped:
        print(f"[prepost-repeats] {dataset}: {n_dropped} fly-odor pair(s) without "
              f"{n_pre}+{n_post} presentations dropped.")
    print(f"[prepost-repeats] {dataset}: n={n_flies} flies, wrote {p1.name}, {p2.name}")
    return [p1, p2]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions-csv", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--flagged-flies-csv", default="")
    ap.add_argument("--binary-threshold", type=int, default=BINARY_THRESHOLD)
    ap.add_argument("--presentations", nargs="*", default=(), metavar="DATASET=PRE,POST",
                    help="Repetitions per phase for a cohort whose panels are not 2+2, "
                         "e.g. Benz-Pre1Post2Train10sP-Training-24-0.1=1,2. "
                         "Any dataset not named here keeps 2 pre + 2 post.")
    args = ap.parse_args(argv)
    presentations = parse_presentations(args.presentations)
    trials = load_trials(args.predictions_csv, datasets=args.datasets,
                         flagged_flies_csv=args.flagged_flies_csv,
                         binary_threshold=args.binary_threshold)
    if trials.empty:
        print("[prepost-repeats] no scored pre/post trials for "
              f"{', '.join(args.datasets)} yet (needs a full pipeline run).")
        return
    for ds in args.datasets:
        render_dataset(trials, dataset=ds, out_dir=args.out_root / _safe_dirname(ds),
                       reps=reps_for(ds, presentations))


if __name__ == "__main__":
    main()
