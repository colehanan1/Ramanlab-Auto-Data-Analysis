"""Pre-test vs post-test PER for the ``*-Sensitivity-*`` cohorts.

The sensitivity protocol runs a naive 7-odor panel, then training, then the same
7 odors again on the same fly:

    pretest_1..7  ->  30 min rest  ->  training_1..6  ->  testing_1..7

so the pre-test IS the control, measured inside each fly. That is a stronger
design than a separate control cohort, and it demands paired statistics:

  * response rate (responded / did not) -> **McNemar's exact test**;
  * ordinal PER score                   -> **Wilcoxon signed-rank**.

Fisher's exact test is deliberately not offered: pre and post are the same
flies, so a 2x2 phase x responded table treats paired data as independent.
``--rate-test fisher`` / ``rate_test="fisher"`` raises an error naming the paired
McNemar as the required test.

Both are paired per (fly, odor), so **n counts flies** — the fly is the unit
that is paired. This is not the "never average an average" trial-pooling case
used for unpaired cohort means: each fly contributes one pre value and one post
value per odor, and every fly is weighted once. Axis labels say ``n=N flies`` so
the difference is visible on the figure.

Odor order is randomised between the two panels, so pairing is on the ODOR, not
the trial index — ``pretest_1`` is very often a different odor than
``testing_1``.

The summary CSV always carries the raw ``p_score`` / ``p_rate`` and their
Holm-adjusted ``p_score_holm`` / ``p_rate_holm`` (across the odors of one summary
that have a p-value, each test separately). The figures' stars use the raw p by
default; ``--p-adjust holm`` (exploratory use) draws them from the Holm columns
and each caption names its family ("Holm-adjusted across N odors").

Usage
-----
    python3 scripts/analysis/pretest_vs_test_comparison.py \
        --predictions-csv .../model_predictions.csv \
        --out-root .../Results/New-Opto-Fly-Figures/Pre-vs-Post-Sensitivity
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fbpipe.analysis import fly_stats as fs  # noqa: E402
from scripts.analysis import odor_bar_palette, phase_terms, significance_brackets  # noqa: E402
from scripts.analysis.envelope_visuals import (  # noqa: E402
    NON_REACTIVE_SPAN_PX,
    _safe_dirname,
    _trained_label,
)
from scripts.analysis.odor_conc_labels import VV, odor_conc_label  # noqa: E402
from scripts.analysis.per_axis_labels import PERCENT_Y_LABEL, SCORE_Y_LABEL  # noqa: E402
from scripts.analysis.score_summary import _load_scores, _score_cmap  # noqa: E402

#: Ordinal score at or above which a trial counts as a response. Matches
#: ``reaction_prediction.binary_threshold`` in config_new.yaml.
BINARY_THRESHOLD = 2

#: Wilcoxon cannot reach p < 0.05 below this many non-zero pairs, so reporting a
#: number there would only mislead.
MIN_WILCOXON_PAIRS = 6

# ── Palette ────────────────────────────────────────────────────────────────
# Validated with the dataviz skill's scripts/validate_palette.js (light mode):
# ALL CHECKS PASS — lightness band, chroma floor, CVD separation (ΔE 24.7
# protan / 32.7 tritan), normal-vision floor (33.6) and 3:1 contrast.
# The obvious alternative, gray #b0b0b0 + navy #1a3a6b (the train-vs-control
# convention), FAILS three of those: navy sits outside the lightness band, gray
# has zero chroma so it reads as "no series", and gray is only 2.11:1 on white.
PRE_COLOR = "#2a78d6"   # blue  — the naive panel, before training
POST_COLOR = "#eb6834"  # orange — after training; the warmer hue carries the result
# Conditioning wording, kept for Hex-HexTest-Training-*; a *-Sensitivity-* figure
# names its panels through phase_terms instead (nothing is paired there).
PRE_LABEL = "Pre-test (naive)"
POST_LABEL = "Post-training"

# Ink, never a series colour: values and labels wear text tokens so identity is
# carried by the mark beside them, not by coloured type.
INK = "#1a1a19"
INK_MUTED = "#6b6b66"
GRID = "#e4e4e0"

# ── Fixed axes ─────────────────────────────────────────────────────────────
# Every panel, every cohort, always. Auto-scaled axes make two cohorts printed
# side by side look like different effect sizes when they are not, and a bar's
# height stops being comparable between panels. The score range is the model's
# full ordinal scale (-1 is a real output, seen in 3Oct-Sensitivity).
SCORE_YLIM = (-1, 5)
SCORE_YTICKS = (-1, 0, 1, 2, 3, 4, 5)
RATE_YLIM = (0, 100)
RATE_YTICKS = (0, 20, 40, 60, 80, 100)

_RC_CONTEXT = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    # Journals reject Type-3 fonts; 42 keeps text as editable TrueType.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK_MUTED,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
}


def _apply_score_axis(ax) -> None:
    """Pin the PER-score axis to the model's full ordinal range."""
    ax.set_ylim(*SCORE_YLIM)
    ax.set_yticks(list(SCORE_YTICKS))
    ax.set_ylabel(SCORE_Y_LABEL)
    _recessive_grid(ax)
    # The axis floor is -1 but bars are anchored at 0, so without an explicit
    # rule at zero the bars read as floating above the bottom of the plot.
    # (The rate axis needs none — its floor IS zero, where the spine already is.)
    ax.axhline(0.0, color=INK_MUTED, linewidth=0.8, zorder=0.5)


def _apply_rate_axis(ax) -> None:
    """Pin the response-rate axis to the full percentage range."""
    ax.set_ylim(*RATE_YLIM)
    ax.set_yticks(list(RATE_YTICKS))
    ax.set_ylabel(PERCENT_Y_LABEL)
    _recessive_grid(ax)


def _zero_label_offset(kind: str) -> float:
    """Where a "0" label sits: just clear of the baseline, in axis units."""
    lo, hi = SCORE_YLIM if kind == "score" else RATE_YLIM
    return 0.012 * (hi - lo)


def _recessive_grid(ax) -> None:
    """Horizontal rules only, behind the data, barely there."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.xaxis.grid(False)


# ---------------------------------------------------------------------------
# Loading and pairing
# ---------------------------------------------------------------------------


def load_paired_scores(
    predictions_csv: Path | str,
    *,
    threshold: float | None = None,
    flagged_flies_csv: str = "",
) -> pd.DataFrame:
    """One row per (fly, odor) carrying both the naive and the post score.

    The two phases are loaded separately — see ``_load_scores`` — then joined on
    the odor. A (fly, odor) with only one of the two halves has no within-subject
    comparison and is dropped; the count lands in ``df.attrs["n_unpaired"]`` so
    the caller can report it rather than absorb it silently.
    """

    # _load_scores gates the flagged-flies table behind `threshold is not
    # None`, so passing the CSV alone silently drops nobody. When a truth table
    # is actually present, open that gate: compute_non_reactive_flags then
    # excludes on FLY-State != 1 and ignores the threshold entirely.
    if (
        threshold is None
        and flagged_flies_csv
        and Path(flagged_flies_csv).exists()
    ):
        threshold = NON_REACTIVE_SPAN_PX

    kwargs = dict(threshold=threshold, flagged_flies_csv=flagged_flies_csv)
    key = ["dataset_canon", "fly", "fly_number", "odor_display"]

    def _phase(name: str) -> pd.DataFrame:
        # Absent phase is normal, not an error: only the *-Sensitivity-*
        # cohorts run a naive panel, and model_predictions.csv carries no
        # pretest rows at all until a full run produces them.
        try:
            return _load_scores(Path(predictions_csv), trial_types=(name,), **kwargs)
        except RuntimeError as exc:
            print(f"[pre-vs-post] {exc}")
            return pd.DataFrame(columns=key + ["score"])

    pre = _phase("pretest")
    post = _phase("testing")

    pre_slim = pre[key + ["score"]].rename(columns={"score": "score_pre"})
    post_slim = post[key + ["score"]].rename(columns={"score": "score_post"})

    # One presentation per odor per phase in this protocol; guard anyway so a
    # protocol change shows up as dropped duplicates rather than a row explosion.
    pre_slim = pre_slim.drop_duplicates(subset=key, keep="first")
    post_slim = post_slim.drop_duplicates(subset=key, keep="first")

    merged = pre_slim.merge(post_slim, on=key, how="inner")
    n_unpaired = (len(pre_slim) + len(post_slim)) - 2 * len(merged)

    merged = merged.rename(columns={"odor_display": "odor"})
    merged = merged.sort_values(["dataset_canon", "fly", "fly_number", "odor"])
    merged = merged.reset_index(drop=True)
    merged.attrs["n_unpaired"] = int(n_unpaired)
    return merged


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------


def mcnemar_p(pre: Sequence[bool], post: Sequence[bool]) -> float | None:
    """Two-sided exact McNemar p for paired binary outcomes.

    Only discordant pairs carry information: ``b`` flies that gained a response
    and ``c`` that lost one. With no discordant pairs the test is undefined —
    None, not 1.0, so the figure draws no bracket rather than a misleading one.
    """

    pre_arr = np.asarray(pre, dtype=bool)
    post_arr = np.asarray(post, dtype=bool)
    if pre_arr.size == 0 or pre_arr.size != post_arr.size:
        return None
    return fs.mcnemar_exact_p(pre_arr, post_arr)


#: ``--rate-test`` choices -> (p-value function, name shown on the figure).
RATE_TESTS = {
    "mcnemar": (mcnemar_p, "exact McNemar"),
}

P_ADJUSTS = ("none", "holm")

_FISHER_REFUSAL = (
    "Fisher's exact is not available for pre vs post: pre and post are the same "
    "flies, so the paired exact McNemar test is required."
)


def _check_rate_test(rate_test: str) -> None:
    if rate_test == "fisher":
        raise ValueError(_FISHER_REFUSAL)
    if rate_test not in RATE_TESTS:
        raise ValueError(f"rate_test must be one of {sorted(RATE_TESTS)}: {rate_test!r}")


def _check_p_adjust(p_adjust: str) -> None:
    if p_adjust not in P_ADJUSTS:
        raise ValueError(f"p_adjust must be one of {list(P_ADJUSTS)}: {p_adjust!r}")


def _odors(n: int) -> str:
    n = int(n)
    return f"{n} odor{'' if n == 1 else 's'}"


def holm_note(n_odors: int, n_rate: int | None = None) -> str:
    """Caption fragment for figures whose stars use the Holm-adjusted p.

    ``n_odors`` is the size of the Holm family: the odors that HAVE a p-value
    (an odor whose test cannot run adds no hypothesis; :func:`n_tested`). A
    figure showing both tests passes the rate family as ``n_rate`` when the two
    differ.
    """

    if n_rate is None or int(n_rate) == int(n_odors):
        return f"Holm-adjusted across {_odors(n_odors)} (exploratory)"
    return (f"Holm-adjusted across {_odors(n_odors)} (score) / "
            f"{_odors(n_rate)} (rate) (exploratory)")


def n_tested(summary: pd.DataFrame, column: str) -> int:
    """How many odors carry a p-value in ``column``: the Holm family size."""

    return int(pd.to_numeric(summary[column], errors="coerce").notna().sum())


def wilcoxon_p(pre: Sequence[float], post: Sequence[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank p, or None when the test cannot run."""

    pre_arr = np.asarray(pre, dtype=float)
    post_arr = np.asarray(post, dtype=float)
    if pre_arr.size == 0 or pre_arr.size != post_arr.size:
        return None
    # Tie-aware exact signed-rank (midranks); zeros and NaN pairs are dropped.
    return fs.wilcoxon_signed_rank_p(post_arr - pre_arr, min_pairs=MIN_WILCOXON_PAIRS)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def per_odor_summary(
    paired: pd.DataFrame,
    *,
    binary_threshold: int = BINARY_THRESHOLD,
    rate_test: str = "mcnemar",
) -> pd.DataFrame:
    """Per-odor pre/post means, response percentages and p-values.

    ``rate_test`` picks the response-rate test from :data:`RATE_TESTS`.
    """
    _check_rate_test(rate_test)
    rate_p = RATE_TESTS[rate_test][0]

    if paired.empty:
        return pd.DataFrame(columns=[
            "odor", "n_flies", "mean_pre", "sem_pre", "mean_post", "sem_post",
            "pct_pre", "pct_post", "p_score", "p_rate",
            "p_score_holm", "p_rate_holm",
        ])

    rows = []
    for odor, grp in paired.groupby("odor", sort=True):
        pre = grp["score_pre"].to_numpy(dtype=float)
        post = grp["score_post"].to_numpy(dtype=float)
        resp_pre = pre >= binary_threshold
        resp_post = post >= binary_threshold
        rows.append({
            "odor": odor,
            "n_flies": len(grp),
            "mean_pre": float(np.mean(pre)),
            "sem_pre": float(_sem(pre)),
            "mean_post": float(np.mean(post)),
            "sem_post": float(_sem(post)),
            "pct_pre": 100.0 * float(np.mean(resp_pre)),
            "pct_post": 100.0 * float(np.mean(resp_post)),
            "p_score": wilcoxon_p(pre, post),
            "p_rate": rate_p(resp_pre, resp_post),
        })
    out = pd.DataFrame(rows)
    # Exploratory family = the odors of this summary, each test on its own.
    out["p_score_holm"] = fs.holm_adjust(list(out["p_score"]))
    out["p_rate_holm"] = fs.holm_adjust(list(out["p_rate"]))
    return out


def _sem(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1) / np.sqrt(values.size))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _n_label(summary: pd.DataFrame) -> str:
    counts = sorted(set(int(v) for v in summary["n_flies"]))
    if len(counts) == 1:
        return f"n={counts[0]} flies"
    return f"n={min(counts)}–{max(counts)} flies"


def _odor_text(odor, cohort) -> str:
    """An odor label as drawn: "Isoamyl Acetate 1% (v/v)" on a *-Sensitivity-* figure.

    Display only: the loaded label stays the grouping key and the CSV value,
    and every other cohort draws it exactly as loaded.
    """
    return odor_conc_label(odor) if phase_terms.is_sensitivity(cohort) else str(odor)


def build_grouped_bars(summary, *, cohort, kind, p_key, test_note=""):
    """Pre vs post bars, one group per odor. Returns ``(fig, ax)`` unsaved.

    ``kind`` is "score" or "rate"; it selects the value columns AND the fixed
    axis, so the two can never disagree.
    """

    is_score = kind == "score"
    pre_key, post_key = ("mean_pre", "mean_post") if is_score else ("pct_pre", "pct_post")
    err_keys = ("sem_pre", "sem_post") if is_score else None

    x = np.arange(len(summary))
    bar_w = 0.38
    # 2 px of surface between the paired bars, per the mark spec: the gap does
    # the separating, so the fills need no heavy stroke.
    gap = 0.012

    pre_label = phase_terms.pre_label(cohort, PRE_LABEL)
    post_label = phase_terms.post_label(cohort, POST_LABEL)
    fig, ax = plt.subplots(figsize=(1.35 * max(len(summary), 1) + 2.4, 4.2))
    for key, err_key, offset, color, label in (
        (pre_key, err_keys[0] if err_keys else None, -(bar_w / 2 + gap), PRE_COLOR, pre_label),
        (post_key, err_keys[1] if err_keys else None, +(bar_w / 2 + gap), POST_COLOR, post_label),
    ):
        values = summary[key].to_numpy(dtype=float)
        ax.bar(
            x + offset, values, bar_w,
            yerr=(summary[err_key] if err_key else None),
            color=color, linewidth=0, label=label,
            error_kw=dict(ecolor=INK_MUTED, elinewidth=0.9, capsize=2.5, capthick=0.9),
        )
        # Selective direct labels: ONLY the zero bars. A zero-height bar is
        # otherwise indistinguishable from "no data for this odor", which is a
        # different claim. Every other bar is read off the axis.
        for xi, value in zip(x + offset, values):
            if value == 0:
                ax.text(
                    xi, _zero_label_offset(kind), "0", ha="center", va="bottom",
                    fontsize=7.5, color=INK_MUTED,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([_odor_text(odor, cohort) for odor in summary["odor"]],
                       rotation=28, ha="right")
    ax.set_xlim(-0.6, len(summary) - 0.4)
    ax.set_xlabel("")
    _color_trained_tick(ax, cohort, summary["odor"])
    (_apply_score_axis if is_score else _apply_rate_axis)(ax)

    metric = "Mean PER score" if is_score else "PER response rate"
    phases = (f"{phase_terms.pre_label(cohort, 'pre-test', case='lower')} vs "
              f"{phase_terms.post_label(cohort, 'post-training', case='lower')}")
    ax.set_title(
        f"{cohort} — {metric}, {phases}\n"
        f"{_n_label(summary)}, paired within fly{test_note}",
        loc="left", color=INK, pad=8,
    )
    ax.legend(loc="upper right", ncol=2, handlelength=1.1, handleheight=0.9,
              borderpad=0.2, columnspacing=1.0)

    # expand=False: the fixed axis is the point — a significant result must not
    # silently rescale the panel and break comparability with its neighbours.
    significance_brackets.draw(
        ax, x, 2 * bar_w, list(summary[p_key]), expand=False
    )
    return fig, ax


def _grouped_bars(summary, *, cohort, kind, p_key, path, test_note=""):
    with plt.rc_context(_RC_CONTEXT):
        fig, _ax = build_grouped_bars(
            summary, cohort=cohort, kind=kind, p_key=p_key, test_note=test_note
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


#: The " <c>% (v/v)" odor_conc_label appends, so a label's bare name can be read back.
_CONC_TAIL_RE = re.compile(r"\s+\S+" + re.escape(VV) + r"$")


def _odor_name(odor) -> str:
    """Display name without the concentration: "isoamylacetate-1" -> "Isoamyl Acetate"."""
    return _CONC_TAIL_RE.sub("", odor_conc_label(odor))


def _trained_matchers(trained: str):
    """Tests for "this odor label is the cohort's odor", the original one first.

    The prefix test on the label as loaded never matches a pins label
    ("isoamylacetate-1" vs "Isoamyl Acetate"), so the second compares display
    names with the concentration dropped. Tried in this order, a cohort the
    first already matched (IAA-Sensitivity-24-1's old-label "Isoamyl Acetate")
    keeps the row it always had.
    """
    key = str(trained).casefold()
    return (
        lambda odor: str(odor).casefold().startswith(key),
        lambda odor: _odor_name(odor).casefold() == key,
    )


def _color_trained_tick(ax, cohort: str, odors: Sequence[str]) -> None:
    """Tint the CS+ odor's tick so the odor that should have changed stands out."""
    try:
        trained = _trained_label(cohort)
    except Exception:
        return
    if not trained:
        return
    matchers = _trained_matchers(trained)
    for label, odor in zip(ax.get_xticklabels(), odors):
        if any(matches(odor) for matches in matchers):
            label.set_color(odor_bar_palette.trained_tick_color(trained))
            label.set_fontweight("bold")


def _trained_odor_row(summary: pd.DataFrame, cohort: str) -> pd.Series | None:
    try:
        trained = _trained_label(cohort)
    except Exception:
        return None
    if not trained:
        return None
    for matches in _trained_matchers(trained):
        for _, row in summary.iterrows():
            if matches(row["odor"]):
                return row
    return None


def _spotlight(summary, *, cohort, path, test_note="", p_suffix=""):
    """The CS+ odor alone: score and response rate, side by side."""
    row = _trained_odor_row(summary, cohort)
    if row is None:
        return None

    with plt.rc_context(_RC_CONTEXT):
        fig, axes = plt.subplots(1, 2, figsize=(5.6, 4.0))
        ticks = [phase_terms.pre_label(cohort, PRE_LABEL.replace(" (naive)", "")),
                 phase_terms.post_label(cohort, "Post-training")]
        if phase_terms.is_sensitivity(cohort):
            # The bars sit ~1 in apart and the two sensitization names run
            # together on one line, so each breaks after its hyphen.
            ticks = [t.replace("-", "-\n", 1) for t in ticks]
        panels = (
            (axes[0], ("mean_pre", "mean_post"), ("sem_pre", "sem_post"),
             row["p_score" + p_suffix], _apply_score_axis),
            (axes[1], ("pct_pre", "pct_post"), None, row["p_rate" + p_suffix], _apply_rate_axis),
        )
        for ax, (pre_k, post_k), err_k, p, apply_axis in panels:
            errs = [row[err_k[0]], row[err_k[1]]] if err_k else None
            ax.bar(
                [0, 1], [row[pre_k], row[post_k]], 0.55,
                yerr=errs, color=[PRE_COLOR, POST_COLOR], linewidth=0,
                error_kw=dict(ecolor=INK_MUTED, elinewidth=0.9, capsize=2.5,
                              capthick=0.9),
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(ticks)
            ax.set_xlim(-0.6, 1.6)
            apply_axis(ax)
            significance_brackets.draw(ax, [0.5], 1.0, [p], expand=False)

        fig.suptitle(
            f"{cohort} — {_odor_text(row['odor'], cohort)} ({phase_terms.odor_tag(cohort)})\n"
            f"n={int(row['n_flies'])} flies, paired within fly{test_note}",
            x=0.01, ha="left", color=INK,
        )
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


#: Half-width of the slope-plot jitter, in x units (the categorical axis).
#: Jitter goes on X, never on the score axis: nudging a score of 0 down to -0.16
#: would draw it as negative, and -1 is a REAL value on this scale.
SLOPE_JITTER = 0.055


def slope_jitter(n: int) -> np.ndarray:
    """Per-fly x offsets that separate flies sharing an identical trajectory.

    PER scores are integers, so several flies routinely land on exactly the same
    (pre, post) pair and collapse into one visible line — contradicting the
    figure's "one line per fly" caption. Offsets are evenly spaced and assigned
    by position, so they are deterministic: re-running the pipeline reproduces
    the same figure. Every fly's plotted score stays exactly its measured score.
    """

    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=float)
    if n == 1:
        return np.zeros(1, dtype=float)
    return np.linspace(-SLOPE_JITTER, SLOPE_JITTER, n)


def _slopes(paired, summary, *, cohort, path, note=""):
    """One line per fly, pre -> post on the CS+ odor.

    A mean hides which flies actually learned; at these n that is the whole
    story. Direction is named in the legend, so it is never colour-alone.
    """
    row = _trained_odor_row(summary, cohort)
    if row is None:
        return None
    sub = paired[paired["odor"] == row["odor"]]
    if sub.empty:
        return None

    with plt.rc_context(_RC_CONTEXT):
        fig, ax = plt.subplots(figsize=(3.4, 4.2))
        raw_pre = sub["score_pre"].to_numpy(dtype=float)
        raw_post = sub["score_post"].to_numpy(dtype=float)
        dx = slope_jitter(len(sub))

        seen_up = seen_flat = False
        for offset, y0, y1, r0, r1 in zip(dx, raw_pre, raw_post, raw_pre, raw_post):
            rose = r1 > r0
            label = None
            if rose and not seen_up:
                label, seen_up = "increased", True
            elif not rose and not seen_flat:
                label, seen_flat = "unchanged / decreased", True
            ax.plot(
                [0 + offset, 1 + offset], [y0, y1],
                marker="o", markersize=4.5, linewidth=1.2,
                color=POST_COLOR if rose else INK_MUTED, alpha=0.9, zorder=2,
                markeredgecolor="white", markeredgewidth=0.6, label=label,
                # A score of 5 or -1 sits exactly on the axis limit; without
                # this its marker is sliced in half. The limit stays hard —
                # only the mark overhangs.
                clip_on=False,
            )
        ax.plot([0, 1], [raw_pre.mean(), raw_post.mean()], marker="s",
                markersize=7, linewidth=2.4, color=INK, zorder=3,
                markeredgecolor="white", markeredgewidth=0.8, label="mean",
                clip_on=False)

        ax.set_xticks([0, 1])
        ax.set_xticklabels([phase_terms.pre_label(cohort, "Pre-test"),
                            phase_terms.post_label(cohort, "Post-training")])
        ax.set_xlim(-0.3, 1.3)
        _apply_score_axis(ax)
        odor = f"{_odor_text(row['odor'], cohort)} ({phase_terms.odor_tag(cohort)})"
        # "<Odor> <c>% (v/v) (sensitized odor)" is about as wide as this narrow
        # panel on its own, so a sensitivity title gives it a line of its own.
        head = (f"{cohort}\n{odor}" if phase_terms.is_sensitivity(cohort)
                else f"{cohort} — {odor}")
        ax.set_title(
            f"{head}\n"
            f"n={len(sub)} flies, one line per fly"
            + (f" · {note}" if note else ""),
            loc="left", color=INK, pad=8,
        )
        ax.legend(loc="upper left", handlelength=1.4, borderpad=0.2)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def _with_fly_id(paired: pd.DataFrame) -> pd.DataFrame:
    out = paired.copy()
    out["fly_id"] = out["fly"].astype(str) + " #" + out["fly_number"].astype(str)
    return out


def heatmap_fly_order(paired: pd.DataFrame) -> list[str]:
    """Fly rows ordered by fly NUMBER, not by the string form of it.

    Plain lexical sorting puts ``#10`` between ``#1`` and ``#2``, which on a
    per-fly matrix reads as a data error. ``fly_number`` is UNKNOWN for
    sidecar-less batches, so non-numeric values sort last rather than raising.
    """

    def sort_key(fly_id: str) -> tuple[int, float, str]:
        tail = str(fly_id).rsplit("#", 1)[-1].strip()
        try:
            return (0, float(tail), str(fly_id))
        except ValueError:
            return (1, 0.0, str(fly_id))

    return sorted(_with_fly_id(paired)["fly_id"].unique(), key=sort_key)


def _heatmap(paired, *, cohort, path, note=""):
    """Fly x odor scores, pre and post, on the pinned CVD-validated PRGn ramp.

    The ramp is repo-fixed (score_summary.SCORE_COLORS) and diverges at 1.5,
    the response boundary — so purple reads "no response" and green "responded"
    without the viewer consulting the colourbar.
    """
    cmap, norm = _score_cmap()
    order = heatmap_fly_order(paired)
    paired = _with_fly_id(paired)
    pre = paired.pivot_table(index="fly_id", columns="odor", values="score_pre")
    pre = pre.reindex(index=order)
    post = paired.pivot_table(index="fly_id", columns="odor", values="score_post")
    post = post.reindex(index=pre.index, columns=pre.columns)

    n_rows, n_cols = len(pre.index), len(pre.columns)
    # At 28° the long "<Odor> <c>% (v/v)" ticks of adjacent half-inch cells
    # nearly touch; 45° puts clear space between them.
    tick_rotation = 45 if phase_terms.is_sensitivity(cohort) else 28
    with plt.rc_context(_RC_CONTEXT):
        fig = plt.figure(figsize=(1.9 + 0.62 * n_cols * 2, 1.9 + 0.34 * n_rows))
        # A dedicated colourbar column, NOT fig.colorbar(ax=...): passing ax=
        # steals width from that one axes and breaks the two panels' alignment.
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.055], wspace=0.12)
        ax_pre, ax_post, cax = (fig.add_subplot(gs[0, i]) for i in range(3))

        for ax, frame, title in (
            (ax_pre, pre, phase_terms.pre_label(cohort, PRE_LABEL)),
            (ax_post, post, phase_terms.post_label(cohort, POST_LABEL)),
        ):
            mesh = ax.imshow(frame.to_numpy(dtype=float), aspect="auto",
                             cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_xticks(np.arange(n_cols))
            ax.set_xticklabels([_odor_text(odor, cohort) for odor in frame.columns],
                               rotation=tick_rotation, ha="right")
            ax.set_title(title, loc="left", color=INK, pad=6)
            # 2 px surface gap between cells, per the mark spec.
            ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.4)
            ax.tick_params(which="minor", length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
        ax_pre.set_yticks(np.arange(n_rows))
        ax_pre.set_yticklabels(pre.index, fontsize=7.5)
        ax_post.set_yticks([])

        cb = fig.colorbar(mesh, cax=cax, label="PER score")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0)
        fig.suptitle(f"{cohort} — per-fly PER score, {n_rows} flies"
                     + (f" · {note}" if note else ""),
                     x=0.01, ha="left", color=INK)
        fig.subplots_adjust(left=0.24, right=0.93, top=0.84, bottom=0.26)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def render_cohort(
    paired: pd.DataFrame,
    *,
    cohort: str,
    out_dir: Path,
    binary_threshold: int = BINARY_THRESHOLD,
    rate_test: str = "mcnemar",
    window_note: str = "",
    p_adjust: str = "none",
) -> list[Path]:
    """Write the whole pre-vs-post figure set for one cohort.

    ``window_note`` (e.g. "scored on odor + 5 s after") is added to every title,
    for sets rendered from a window-rescored predictions CSV.
    """

    _check_rate_test(rate_test)
    _check_p_adjust(p_adjust)
    if paired.empty:
        print(f"[pre-vs-post] {cohort}: no paired trials — nothing to draw.")
        return []

    summary = per_odor_summary(
        paired, binary_threshold=binary_threshold, rate_test=rate_test
    )
    out_dir = Path(out_dir)
    stem = _safe_dirname(cohort)
    # Named only when it is not the default, so pipeline titles are unchanged.
    rate_note = (
        "" if rate_test == "mcnemar"
        else f" · response rate: {RATE_TESTS[rate_test][1]} (unpaired)"
    )

    window = f" · {window_note}" if window_note else ""
    holm = p_adjust == "holm"
    suffix = "_holm" if holm else ""
    # Each caption names its own Holm family: the odors whose test ran, which
    # can differ between the score and the rate test (and from len(summary)).
    n_score, n_rate = n_tested(summary, "p_score"), n_tested(summary, "p_rate")
    score_note = window + (f" · {holm_note(n_score)}" if holm else "")
    rate_window = window + (f" · {holm_note(n_rate)}" if holm else "")
    both_note = window + (f" · {holm_note(n_score, n_rate)}" if holm else "")
    written: list[Path] = []
    written.append(_grouped_bars(
        summary, cohort=cohort, kind="score", p_key="p_score" + suffix,
        path=out_dir / f"{stem}_score_bars.png", test_note=score_note,
    ))
    written.append(_grouped_bars(
        summary, cohort=cohort, kind="rate", p_key="p_rate" + suffix,
        path=out_dir / f"{stem}_rate_bars.png", test_note=rate_note + rate_window,
    ))
    for maybe in (
        _spotlight(summary, cohort=cohort, path=out_dir / f"{stem}_trained_odor.png",
                   p_suffix=suffix,
                   test_note=rate_note + both_note),
        _slopes(paired, summary, cohort=cohort, path=out_dir / f"{stem}_slopes.png",
                note=window_note),
        _heatmap(paired, cohort=cohort, path=out_dir / f"{stem}_heatmap.png",
                 note=window_note),
    ):
        if maybe is not None:
            written.append(maybe)

    summary.to_csv(out_dir / f"{stem}_summary.csv", index=False)
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _rate_test_arg(value: str) -> str:
    try:
        _check_rate_test(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument(
        "--cohorts", nargs="*", default=None,
        help="Cohorts to render. Default: every cohort with paired pre/post trials.",
    )
    parser.add_argument(
        "--exclude-cohorts", nargs="*", default=[],
        help="Cohorts never to render here. For protocols that show each odor more "
             "than once per phase: this script keeps only the first presentation.",
    )
    parser.add_argument("--binary-threshold", type=int, default=BINARY_THRESHOLD)
    parser.add_argument("--flagged-flies-csv", default="")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--rate-test", type=_rate_test_arg, default="mcnemar",
        help="Response-rate test: paired exact McNemar (the only one; Fisher's "
             "exact is refused because pre and post are the same flies).",
    )
    parser.add_argument(
        "--p-adjust", choices=P_ADJUSTS, default="none",
        help="holm: stars/brackets use Holm-adjusted p across the odors that "
             "have a test, each test separately (exploratory). none: raw p (default).",
    )
    parser.add_argument(
        "--window-note", default="",
        help="Added to every title, e.g. 'scored on odor + 5 s after'.",
    )
    return parser.parse_args(argv)


def _select_cohorts(available: Sequence[str], args: argparse.Namespace) -> list[str]:
    """--cohorts (or every available cohort), minus --exclude-cohorts."""
    excluded = set(args.exclude_cohorts or [])
    for name in sorted(excluded & set(available)):
        print(f"[pre-vs-post] {name}: excluded (repeated presentations; see prepost_repeats).")
    return [c for c in (args.cohorts or sorted(available)) if c not in excluded]


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    paired = load_paired_scores(
        args.predictions_csv,
        threshold=args.threshold,
        flagged_flies_csv=args.flagged_flies_csv,
    )
    unpaired = paired.attrs.get("n_unpaired", 0)
    if unpaired:
        print(f"[pre-vs-post] {unpaired} trial(s) had no counterpart and were dropped.")

    if paired.empty:
        print(
            "[pre-vs-post] no paired pre/post trials in the predictions CSV — "
            "nothing to draw. (Pre-test rows only appear after a full pipeline "
            "run; --figures-only cannot produce them.)"
        )
        return

    cohorts = _select_cohorts(sorted(paired["dataset_canon"].unique()), args)
    total = 0
    for cohort in cohorts:
        sub = paired[paired["dataset_canon"] == cohort]
        if sub.empty:
            print(f"[pre-vs-post] {cohort}: no paired trials — skipped.")
            continue
        written = render_cohort(
            sub, cohort=cohort,
            out_dir=args.out_root / _safe_dirname(cohort),
            binary_threshold=args.binary_threshold,
            rate_test=args.rate_test,
            window_note=args.window_note,
            p_adjust=args.p_adjust,
        )
        total += len(written)
        print(f"[pre-vs-post] {cohort}: wrote {len(written)} figure(s).")
    print(f"[pre-vs-post] {total} figure(s) written under {args.out_root}")


if __name__ == "__main__":
    main()
