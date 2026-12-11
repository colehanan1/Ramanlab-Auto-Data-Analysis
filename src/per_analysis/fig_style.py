"""Shared colours and figure helpers for the abdomen/PER analyses (spec §8, §18).

Colour rules (each pair below was run through the dataviz ``validate_palette.js``):

* ``GROUP`` colours belong to cohorts and groups; ``CATEGORICAL`` is for other
  categories (motifs, filters) and never shares a panel with ``GROUP`` colours.
* Never put ``ABD`` and ``GROUP["odor10sp"]`` in one panel (``FORBIDDEN_PAIRS``,
  enforced by :func:`save`).
* All-pairs figures (matrix, scatter, legend-only key) use
  ``CATEGORICAL[:ALL_PAIRS_SLOTS]`` only.
* The WARN colours (below 3:1 on white: ``#d4a600``, ``#e87ba4``, ``#4f9fe0`` and
  ``CATEGORICAL`` slots 1, 2, 3, 4) need direct labels or outlines.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

ABD = "#7b3fa0"
PER = "#0f8a6c"
TEXT = "#191919"
TEXT2 = "#666666"
NULL = "#9a9a9a"
BOTH = "#b8860b"

GROUP = {
    "odor10sp": "#1f6fb2",
    "sensitivity": "#c4541a",
    "3oct_july": "#9f003e",
    "iaa_starve_series": "#d4a600",
    "trained": "#e87ba4",
    "control": "#4f9fe0",
    "unstarved": "#c4541a",
    "series": "#d4a600",
}

CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
ALL_PAIRS_SLOTS = 3

FORBIDDEN_PAIRS = {frozenset({ABD, GROUP["odor10sp"]}): "CVD ΔE 3.9 (deutan)"}

ODOR_SHADE = "#f6e7c8"
GRID = "#e6e6e6"
SPINE = "#999999"
FONT_MIN = 9


def categorical(i: int) -> str:
    if i < 0 or i >= len(CATEGORICAL):
        raise IndexError(
            f"categorical slot {i} outside the 8-slot palette; all-pairs figures may use only "
            f"the first {ALL_PAIRS_SLOTS} (ALL_PAIRS_SLOTS)"
        )
    return CATEGORICAL[i]


def n_text(n_trials: int, n_flies: int) -> str:
    return f"n = {n_trials} trials, {n_flies} flies"


def figure_header(fig, title: str, subtitle: str, *, width: int = 150) -> None:
    lines = textwrap.wrap(subtitle, width)
    if len(lines) > 3:
        raise ValueError("subtitle wraps to more than 3 lines")
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold", color=TEXT)
    if lines:
        fig.text(0.01, 0.945, "\n".join(lines), ha="left", va="top", fontsize=10, color=TEXT2)


def shade_odor(ax, odor_s: float, label: bool = True):
    patch = ax.axvspan(0, odor_s, color=ODOR_SHADE, lw=0, zorder=0)
    if label:
        ax.text(0.0, 0.98, "odor", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=FONT_MIN, color=TEXT2)
    return patch


def twin_per_abdomen(ax, t, abd, per, *, abd_label, per_label, abd_band=None, per_band=None,
                     abd_name="abdomen", per_name="PER"):
    la, = ax.plot(t, abd, color=ABD, lw=1.6, label=f"{abd_name}, left axis")
    ax.set_ylabel(abd_label, color=ABD)
    tw = ax.twinx()
    lp, = tw.plot(t, per, color=PER, lw=1.6, label=f"{per_name}, right axis")
    tw.set_ylabel(per_label, color=PER)
    tw.axhline(0, color=PER, lw=0.8, ls=":")
    if abd_band is not None:
        ax.fill_between(t, abd_band[0], abd_band[1], color=ABD, alpha=0.18, lw=0)
    if per_band is not None:
        tw.fill_between(t, per_band[0], per_band[1], color=PER, alpha=0.18, lw=0)
    ax.legend([la, lp], [la.get_label(), lp.get_label()], frameon=False, fontsize=FONT_MIN, loc="upper right")
    style_axes(ax)
    tw.spines["top"].set_visible(False)
    tw.spines["right"].set_color(SPINE)
    tw.tick_params(labelsize=FONT_MIN)
    return tw


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    for side in ("left", "right", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FONT_MIN)


def _hex(c):
    try:
        rgba = mcolors.to_rgba(c)
    except (ValueError, TypeError):
        return None
    if rgba[3] == 0:
        return None
    return mcolors.to_hex(rgba[:3]).lower()


def check_panel(colors) -> None:
    present = {h for h in (_hex(c) for c in colors) if h is not None}
    for pair, reason in FORBIDDEN_PAIRS.items():
        if pair <= present:
            a, b = sorted(pair)
            raise ValueError(f"colours {a} and {b} must not share a panel: {reason}")


def _artist_colors(ax):
    cols = []
    for ln in ax.lines:
        cols.append(ln.get_color())
    for coll in ax.collections:
        for getter in (coll.get_facecolor, coll.get_edgecolor):
            try:
                arr = getter()
            except Exception:
                continue
            cols.extend(list(arr))
    for p in ax.patches:
        cols.append(p.get_facecolor())
        cols.append(p.get_edgecolor())
    return cols


def save(fig, path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".png":
        plt.close(fig)
        raise ValueError(f"figures are saved as .png only, got {path.suffix!r}")
    panels: dict[tuple, list] = {}
    for ax in fig.axes:
        key = tuple(round(v, 4) for v in ax.get_position().bounds)
        panels.setdefault(key, []).extend(_artist_colors(ax))
    try:
        for cols in panels.values():
            check_panel(cols)
    except ValueError:
        plt.close(fig)
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
