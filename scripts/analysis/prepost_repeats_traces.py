"""Per-fly PER traces when every odor is presented TWICE in each panel.

Protocol (PiCode ``config_v2_A_prepost10s.yaml``, ``IAA-PrePost10sP-Training-*``):

    pretest_1..16  ->  30 min  ->  training_1..6  ->  30 min  ->  testing_1..16

Each of the 7 vials and the paraffin click runs twice per panel, so one fly has
FOUR traces per odor. They are drawn individually — never averaged — on one
axes per odor, in the colours the by-presentation bars use
(:mod:`scripts.analysis.prepost_repeats_comparison`):

    pre-test   1st presentation -> red       2nd -> orange
    post-test  1st presentation -> blue      2nd -> green

This is the trace-level companion to ``Pre-vs-Post-Repeats``. The one-trace-per
-phase figure (``pretest_vs_test_traces.py``, ``Pre-vs-Post-PER-Traces``) keeps
only the FIRST presentation of each odor, so it silently halves this cohort;
that cohort belongs here instead, and the config excludes it there.

One figure per fly, one row per odor. Rows run in alphanumeric (natural) order
and are the cohort's odor UNION, so row k is the same odor on every fly of the
cohort. A row the fly never saw is left empty and says so. The look — fonts,
scales, odor shading, the full-recording x-axis — is the one the per-fly raw
trace figures use, through :mod:`scripts.analysis.pretest_vs_test_traces`.

Pairing is on the ODOR parsed from the trial label, never the trial index: the
rig shuffles the order and the post-test repeats the pre-test's order, not the
label numbers. Presentation 1/2 is the order of the trial NUMBER within the
phase, matching ``prepost_repeats_comparison``'s ``presentation`` column.

Frozen folders are excluded, and the light-only control trial gets no row.

Usage
-----
    python3 scripts/analysis/prepost_repeats_traces.py \
        --pretest-wide-csv .../all_envelope_rows_wide_combined_base_pretest.parquet \
        --testing-wide-csv .../all_envelope_rows_wide_combined_base.parquet \
        --cohorts IAA-PrePost10sP-Training-24-1 \
        --out-dir .../Results/New-Opto-Fly-Figures/Pre-vs-Post-Repeats-Traces
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fbpipe.utils.figure_cache import FigureCache, code_digest  # noqa: E402
from fbpipe.utils.tables import read_table  # noqa: E402
from scripts.analysis import envelope_visuals as ev  # noqa: E402
from scripts.analysis import phase_terms  # noqa: E402
from scripts.analysis import prepost_repeats_comparison as ppr  # noqa: E402
from scripts.analysis import pretest_vs_test_traces as pvt  # noqa: E402

# One source of truth with the by-presentation bars, pinned by a test.
PRE_COLORS = (ppr.PRE_1, ppr.PRE_2)
POST_COLORS = (ppr.POST_1, ppr.POST_2)
N_PRESENTATIONS = 2

Trace = pvt.Trace
TraceStyle = pvt.TraceStyle
Y_LABEL = pvt.Y_LABEL
INK_MUTED = pvt.INK_MUTED
CACHE_FILE = "_figure_cache.json"

_ORDINALS = ("1st", "2nd", "3rd")


def _ordinal(i: int) -> str:
    return _ORDINALS[i] if i < len(_ORDINALS) else f"{i + 1}th"


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------


@dataclass
class FlyRepeats:
    """One fly's traces, every presentation kept, in presentation order."""

    dataset: str
    fly: str
    fly_number: str
    odors: list[str]
    pre: dict[str, list[Trace]] = field(default_factory=dict)
    post: dict[str, list[Trace]] = field(default_factory=dict)
    trained_odor: str = ""
    concentrations: dict[str, str] = field(default_factory=dict)

    def as_pair(self) -> pvt.FlyPair:
        """First presentation of each odor, for the shared row-label helpers."""
        return pvt.FlyPair(
            dataset=self.dataset, fly=self.fly, fly_number=self.fly_number,
            odors=list(self.odors), trained_odor=self.trained_odor,
            concentrations=dict(self.concentrations),
            pre={odor: traces[0] for odor, traces in self.pre.items() if traces},
            post={odor: traces[0] for odor, traces in self.post.items() if traces},
        )

    def traces(self) -> list[Trace]:
        return [t for side in (self.pre, self.post) for ts in side.values() for t in ts]


def _order_presentations(df: pd.DataFrame, phase: str, n_presentations: int,
                         caps: Mapping[str, int] | None = None) -> pd.DataFrame:
    """Sort by trial number and keep the first N presentations per (fly, odor).

    N is ``n_presentations`` unless ``caps`` gives this dataset its own: the
    cap is per dataset so a 1-pre/2-post cohort (Benz-Pre1Post2*) and the 2+2
    cohorts can be drawn in one invocation.

    An aborted-and-restarted session leaves extra rows for the same odor
    (``aborted_session_orphan_trials``); they sort last and are dropped, with a
    count printed, rather than drawn as a phantom third presentation.
    """
    df = df.assign(_trial_num=df["trial_label"].map(ev._trial_num))
    df = df.sort_values("_trial_num", kind="stable")
    key = ["dataset_canon", "fly", "fly_number", "odor"]
    df["presentation"] = df.groupby(key, sort=False).cumcount() + 1
    cap = (df["dataset_canon"].map(lambda d: (caps or {}).get(d, n_presentations))
           if caps else n_presentations)
    extra = int((df["presentation"] > cap).sum())
    if extra:
        print(f"[prepost-repeats-traces] {phase}: {extra} presentation(s) past the "
              "per-cohort cap dropped (aborted-restart duplicates)")
    return df.loc[df["presentation"] <= cap]


def pair_flies(
    pretest: pd.DataFrame,
    testing: pd.DataFrame,
    *,
    cohorts: Sequence[str] | None = None,
    scores: dict[pvt.ScoreKey, int] | None = None,
    n_presentations: int = N_PRESENTATIONS,
    presentations: Mapping[str, tuple[int, int]] | None = None,
) -> list[FlyRepeats]:
    """Every fly with BOTH panels, each odor carrying all its presentations.

    ``presentations`` maps a dataset to its own ``(n_pre, n_post)``; anything
    not named keeps ``n_presentations`` in both phases.
    """
    scores = scores or {}
    pre, pre_cols = pvt._prepare(pretest, "pretest")
    post, post_cols = pvt._prepare(testing, "testing")
    if cohorts:
        wanted = {ev._canon_dataset(c) for c in cohorts}
        pre = pre.loc[pre["dataset_canon"].isin(wanted)]
        post = post.loc[post["dataset_canon"].isin(wanted)]

    pre, post = pre.copy(), post.copy()
    pvt._fold_bare_concentrations(pre, post)

    fly_key = ["dataset_canon", "fly", "fly_number"]
    both = pre[fly_key].drop_duplicates().merge(post[fly_key].drop_duplicates())
    if both.empty:
        return []
    pre_caps = {ev._canon_dataset(d): r[0] for d, r in (presentations or {}).items()}
    post_caps = {ev._canon_dataset(d): r[1] for d, r in (presentations or {}).items()}
    pre = _order_presentations(pre.merge(both, on=fly_key), "pretest", n_presentations,
                               pre_caps)
    post = _order_presentations(post.merge(both, on=fly_key), "testing", n_presentations,
                                post_caps)

    cohort_odors = {
        ds: pvt.order_odors(pd.concat([pre.loc[pre["dataset_canon"] == ds, "odor"],
                                       post.loc[post["dataset_canon"] == ds, "odor"]]))
        for ds in both["dataset_canon"].unique()
    }
    concentrations = {
        odor: odor[len(base):].strip()
        for frame in (pre, post)
        for base, odor in zip(frame["odor_base"], frame["odor"])
    }

    pre_groups = dict(tuple(pre.groupby(fly_key, sort=False)))
    post_groups = dict(tuple(post.groupby(fly_key, sort=False)))
    flies: list[FlyRepeats] = []
    for ds, fly, num in sorted(
        both.itertuples(index=False, name=None),
        key=lambda k: (k[0], *ev._fly_sort_key(k[1], k[2])),
    ):
        entry = FlyRepeats(
            dataset=ds, fly=fly, fly_number=num, odors=cohort_odors[ds],
            trained_odor=str(ev._trained_label(ds)),
            concentrations={odor: concentrations[odor] for odor in cohort_odors[ds]},
        )
        for target, groups, cols in ((entry.pre, pre_groups, pre_cols),
                                     (entry.post, post_groups, post_cols)):
            for _, row in groups[(ds, fly, num)].iterrows():
                trace = pvt._to_trace(row, cols, scores)
                if trace is not None:
                    target.setdefault(row["odor"], []).append(trace)
        flies.append(entry)
    return flies


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _row_traces(entry: FlyRepeats, odor: str) -> list[tuple[Trace, str, str, str]]:
    """``(trace, colour, legend label, score prefix)`` for one row, in draw order."""
    out = []
    pre_legend = phase_terms.pre_label(entry.dataset, "Pre-test")
    post_legend = phase_terms.post_label(entry.dataset, "Post-test")
    for side, colours, legend, short in (
        (entry.pre, PRE_COLORS, pre_legend, "Pre"),
        (entry.post, POST_COLORS, post_legend, "Post"),
    ):
        for i, trace in enumerate(side.get(odor, [])):
            colour = colours[i] if i < len(colours) else colours[-1]
            out.append((trace, colour, f"{legend}, {_ordinal(i)}", f"{short} {i + 1}"))
    return out


def _n_presentations(side: Mapping[str, Sequence]) -> int:
    """How many presentations of an odor this fly actually carries in one phase."""
    return max((len(traces) for traces in side.values()), default=0)


def legend_handles(entry: FlyRepeats, linewidth: float) -> list:
    """One line per presentation DRAWN, plus the odor-window patch, in draw order.

    Counted off the fly rather than off the colour tuples: a cohort with one
    pre-test presentation (Benz-Pre1Post2*) must not advertise a "Pre-test, 2nd"
    line that no axes draws.
    """
    pre_legend = phase_terms.pre_label(entry.dataset, "Pre-test")
    post_legend = phase_terms.post_label(entry.dataset, "Post-test")
    handles = [
        Line2D([0], [0], color=colours[min(i, len(colours) - 1)], linewidth=linewidth,
               label=f"{legend}, {_ordinal(i)}")
        for legend, colours, n in ((pre_legend, PRE_COLORS, _n_presentations(entry.pre)),
                                   (post_legend, POST_COLORS, _n_presentations(entry.post)))
        for i in range(n)
    ]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=ev.ODOR_PLUS_LIGHT_COLOR,
                                 alpha=ev.ODOR_PLUS_LIGHT_ALPHA, label="Odor"))
    return handles


def build_figure(entry: FlyRepeats, style: TraceStyle):
    """One row per cohort odor, all four presentations overlaid. Unsaved.

    Same look as ``pretest_vs_test_traces.build_figure`` (``_RAW_STYLE`` scales,
    shared time axis running to the fly's longest recording), with four traces
    per row instead of two and a 1st/2nd score slot for each phase.
    """
    raw = pvt._RAW_STYLE
    ui = ev._bounded_scale(raw.style_scale)
    tick_width = 0.8 * ui
    tick_length = 3.5 * ui
    base_font = 10 * ui
    xlabel_font = 11 * ui
    panel_title_font = 11 * ui * ev._bounded_scale(raw.panel_title_scale)
    legend_font = 9 * ui * ev._bounded_scale(raw.legend_scale)
    figure_title_font = 14 * ui * ev._bounded_scale(raw.figure_title_scale)
    figure_subtitle_font = 12 * ui * ev._bounded_scale(raw.figure_subtitle_scale)
    trace_lw = 1.2 * ev._bounded_scale(raw.trace_linewidth_scale)
    plot_size_scale = ev._bounded_scale(raw.plot_size_scale)
    # Four score slots per row, not two: they are set smaller than the odor label.
    score_font = 0.72 * panel_title_font
    rc = {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8 * ui,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "font.size": base_font,
        "xtick.major.width": tick_width,
        "ytick.major.width": tick_width,
        "xtick.minor.width": tick_width,
        "ytick.minor.width": tick_width,
        "xtick.major.size": tick_length,
        "ytick.major.size": tick_length,
        "xtick.minor.size": tick_length * 0.7,
        "ytick.minor.size": tick_length * 0.7,
    }

    all_traces = entry.traces()
    show_scores = any(t.score is not None for t in all_traces)
    fly_end = max((pvt._duration_s(t, style) for t in all_traces),
                  default=style.odor_off_s)
    n_rows = max(len(entry.odors), 1)
    pre_name = phase_terms.pre_label(entry.dataset, "pre-test", case="lower")
    post_name = phase_terms.post_label(entry.dataset, "post-test", case="lower")
    pre_title = phase_terms.pre_label(entry.dataset, "Pre-Test", case="title")
    post_title = phase_terms.post_label(entry.dataset, "Post-Test", case="title")
    note_kw = {"fontsize": 0.85 * base_font, "style": "italic", "color": INK_MUTED,
               "gid": "note"}
    pair = entry.as_pair()
    gap_pt = score_font

    with plt.rc_context(rc):
        fig_h = max(3.0, n_rows * 1.6 * plot_size_scale + 1.5)
        fig, axes = plt.subplots(
            n_rows, 1, figsize=(10 * plot_size_scale, fig_h), sharex=True
        )
        axes = np.atleast_1d(axes)

        fits = []
        for ax, odor in zip(axes, entry.odors):
            drawn = _row_traces(entry, odor)
            row_end = max((pvt._duration_s(t, style) for t, *_ in drawn), default=fly_end)
            windows = []
            for i, (trace, colour, label, _prefix) in enumerate(drawn):
                fps = trace.fps if math.isfinite(trace.fps) else style.fps_default
                t = np.arange(trace.env.size, dtype=float) / max(fps, 1e-9)
                ax.plot(t, trace.env, color=colour, linewidth=trace_lw, label=label,
                        zorder=2 + i)
                if trace.odor_on_s is not None:
                    windows.append((trace.odor_on_s, trace.odor_off_s))
            if not windows and drawn:
                windows.append((style.odor_on_s, style.odor_off_s))
            # One band per DISTINCT window. Four presentations normally share
            # one (the rig writes the same timing), and merging them to
            # min(on)..max(off) would be right; a row that mixes windows would
            # shade the gap between them as odor, which is simply false.
            for on, off in sorted({(round(on, 1), round(off, 1))
                                   for on, off in windows}):
                ax.axvspan(on, min(off, row_end),
                           alpha=ev.ODOR_PLUS_LIGHT_ALPHA,
                           color=ev.ODOR_PLUS_LIGHT_COLOR)
            ax.set_ylim(0, style.y_max)
            ax.tick_params(axis="both", which="both", labelsize=base_font,
                           width=tick_width, length=tick_length)

            text, wrapped = pvt._row_label(pair, odor)
            label_artist = ax.text(
                raw.panel_title_x, style.y_max, text,
                transform=ax.get_yaxis_transform(), ha="left", va="top",
                fontsize=panel_title_font, weight="bold", color="black",
                clip_on=False, gid="odor-label",
            )
            # Right to left, so the slots read Pre 1, Pre 2, Post 1, Post 2
            # left to right — the legend's order. An absent phase says so.
            missing = [name for name, side in ((pre_name, entry.pre),
                                               (post_name, entry.post))
                       if not side.get(odor)]
            note = None
            if missing:
                note = ("not presented" if len(missing) == 2
                        else f"no {missing[0]} trial")
            items = []
            for trace, colour, _label, prefix in reversed(drawn):
                if show_scores:
                    value = "n/a" if trace.score is None else str(trace.score)
                    items.append((f"{prefix}: {value}",
                                  {"fontsize": score_font, "weight": "bold",
                                   "color": colour}))
            if note:
                items.append((note, note_kw))
            right = pvt._right_aligned_run(ax, items, x=1.0 - raw.panel_title_x,
                                           y=style.y_max, gap_pt=gap_pt)
            fits.append((label_artist, wrapped, right))

        axes[0].set_xlim(0, fly_end)
        axes[0].xaxis.set_major_locator(MultipleLocator(ev.PER_TIME_TICK_STEP_S))
        axes[-1].set_xlabel("Time (s)", fontsize=xlabel_font)
        ylabel = fig.text(0.02, 0.5, Y_LABEL, va="center", rotation="vertical",
                          fontsize=base_font)
        title = fig.suptitle(
            f"Proboscis Distance, {pre_title} vs {post_title} — Every Presentation",
            x=raw.figure_title_x, y=raw.figure_title_y, ha=raw.figure_title_ha,
            va="center", fontsize=figure_title_font, fontweight="bold",
        )
        number = ("" if entry.fly_number.upper() == "UNKNOWN"
                  else f" - Fly {entry.fly_number}")
        subtitle = fig.text(
            raw.figure_subtitle_x, raw.figure_subtitle_y,
            f"{entry.dataset} · {entry.fly}{number}", ha=raw.figure_subtitle_ha,
            va="center", fontsize=figure_subtitle_font, weight="bold",
            gid="subtitle",
        )
        legend = fig.legend(handles=legend_handles(entry, trace_lw), ncol=2,
                            loc="upper right",
                            bbox_to_anchor=(raw.legend_anchor_x, raw.legend_anchor_y),
                            frameon=True, fontsize=legend_font)

        renderer = fig.canvas.get_renderer()
        to_fig = fig.transFigure.inverted()
        pad = 0.5 * legend_font / 72 / fig_h
        # Two columns of handles are wide enough to reach the subtitle, so this
        # legend hangs under the SUBTITLE, not under the title as the one-trace
        # -per-phase figure's does; the rows then start below it.
        heads = [to_fig.transform_bbox(t.get_window_extent(renderer))
                 for t in (title, subtitle)]
        legend.set_bbox_to_anchor((raw.legend_anchor_x, min(b.y0 for b in heads) - pad),
                                  transform=fig.transFigure)
        legend_box = to_fig.transform_bbox(legend.get_window_extent(renderer))
        layout_top = max(0.84, 0.93 - 0.03 * max(ui - 1.0, 0.0))
        fig.tight_layout(rect=[0.04, 0, 1, min(layout_top, legend_box.y0 - pad)],
                         h_pad=raw.tight_h_pad)
        ylabel.set_y((axes[0].get_position().y1 + axes[-1].get_position().y0) / 2)

        gap_px = gap_pt * fig.dpi / 72
        for label_artist, wrapped, right in fits:
            if wrapped and not pvt._clear_of(label_artist, right, renderer, gap_px):
                label_artist.set_text(wrapped)
            while (not pvt._clear_of(label_artist, right, renderer, gap_px)
                   and label_artist.get_fontsize() > 0.5 * panel_title_font):
                label_artist.set_fontsize(label_artist.get_fontsize() * 0.9)
    return fig


# ---------------------------------------------------------------------------
# Output and cache
# ---------------------------------------------------------------------------


def output_path(out_dir: Path, entry: FlyRepeats) -> Path:
    folder = ev.resolve_dataset_output_dir(Path(out_dir), [entry.dataset])
    suffix = ("" if entry.fly_number.upper() == "UNKNOWN"
              else f"_fly{entry.fly_number}")
    return folder / f"{entry.fly}{suffix}_pre_vs_post_repeat_traces.png"


def fly_fingerprint(entry: FlyRepeats, style: TraceStyle, code: str) -> str:
    """Digest of everything one fly's figure is drawn from, EVERY presentation."""
    h = hashlib.sha256(repr((
        code, style, entry.dataset, entry.fly, entry.fly_number, entry.odors,
        entry.trained_odor, sorted(entry.concentrations.items()),
    )).encode())
    for name, side in (("pre", entry.pre), ("post", entry.post)):
        for odor in sorted(side):
            for i, t in enumerate(side[odor]):
                # The presentation index is part of the key: swapping two
                # presentations swaps their colours.
                h.update(repr((name, odor, i, t.fps, t.odor_on_s, t.odor_off_s,
                               t.trial_label, t.score)).encode())
                h.update(np.asarray(t.env, dtype=float).tobytes())
    return h.hexdigest()


def render_changed(flies: Sequence[FlyRepeats], out_dir: Path, style: TraceStyle,
                   code: str) -> tuple[int, int]:
    """Draw only the flies that are new or changed. Returns ``(drawn, kept)``."""
    cache = FigureCache(Path(out_dir) / CACHE_FILE)
    drawn = 0
    try:
        for entry in flies:
            path = output_path(out_dir, entry)
            key = str(path.relative_to(out_dir))
            fingerprint = fly_fingerprint(entry, style, code)
            if path.exists() and cache.is_current(key, fingerprint):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            fig = build_figure(entry, style)
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            cache.record(key, fingerprint)
            drawn += 1
    finally:
        cache.save()
    return drawn, len(flies) - drawn


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pretest-wide-csv", required=True, type=Path)
    p.add_argument("--testing-wide-csv", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--predictions-csv", type=Path, default=None,
                   help="model_predictions.csv; draws each presentation's score.")
    p.add_argument("--config", type=Path, default=None,
                   help="Pipeline config, for per-dataset odor_remap display names.")
    p.add_argument("--cohorts", nargs="*", default=None,
                   help="Only these datasets. Give the repeated-presentation "
                        "cohorts; any other draws one trace per colour.")
    p.add_argument("--n-presentations", type=int, default=N_PRESENTATIONS,
                   help="Presentations per odor per phase to keep (default 2).")
    p.add_argument("--presentations", nargs="*", default=(), metavar="DATASET=PRE,POST",
                   help="Per-phase repetitions for a cohort whose panels are not "
                        "symmetric, e.g. Benz-Pre1Post2Train10sP-Training-24-0.1=1,2. "
                        "Any cohort not named here uses --n-presentations in both phases.")
    p.add_argument("--fps-default", type=float, default=TraceStyle.fps_default)
    p.add_argument("--odor-on-s", type=float, default=TraceStyle.odor_on_s)
    p.add_argument("--odor-off-s", type=float, default=TraceStyle.odor_off_s)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    style = TraceStyle(fps_default=args.fps_default, odor_on_s=args.odor_on_s,
                       odor_off_s=args.odor_off_s)
    if args.config is not None:
        pvt._register_odor_remaps(args.config)
    scores: dict[pvt.ScoreKey, int] = {}
    if args.predictions_csv is not None:
        if Path(args.predictions_csv).exists():
            scores = pvt.load_scores(args.predictions_csv)
        else:
            print(f"[prepost-repeats-traces] no predictions CSV at "
                  f"{args.predictions_csv}; scores omitted")
    pretest = read_table(args.pretest_wide_csv)
    testing = read_table(args.testing_wide_csv)
    flies = pair_flies(pretest, testing, cohorts=args.cohorts, scores=scores,
                       n_presentations=args.n_presentations,
                       presentations=ppr.parse_presentations(args.presentations))
    print(f"[prepost-repeats-traces] {len(flies)} fly(ies) with both panels")
    drawn, kept = render_changed(flies, args.out_dir, style,
                                 code_digest([Path(__file__), Path(pvt.__file__)]))
    print(f"[prepost-repeats-traces] drew {drawn} new or changed figure(s), kept "
          f"{kept} unchanged, under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
