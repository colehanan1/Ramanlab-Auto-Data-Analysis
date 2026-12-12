#!/usr/bin/env python3
"""R: figures R1-R6 and R3b of the abdomen-PER phase portraits (spec section 15, 18). Hand-run via ``plot``.

Reads the tables ``per_phase_portraits.py analyze`` writes (``R_cells.csv``, ``R_primary.csv``,
``R_area_tests.csv``, ``R_area_by_odor.csv``) and ``_data/R_cells.npz`` / ``R_trials.parquet``; writes only the
PNGs in ``<root>/R_phase_portraits/``. Colours come from ``per_analysis.fig_style``; no colour literal lives here.
"""
from __future__ import annotations

import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, Patch  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
import matplotlib.transforms  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style as st  # noqa: E402
from per_analysis import phase_portraits as pp  # noqa: E402

FIGURES = {"R1": "R1_starved_vs_unstarved.png", "R2": "R2_area_summary.png",
           "R3": "R3_odor10sp_trained_vs_control.png", "R3b": "R3b_3oct_trained_vs_control.png",
           "R4": "R4_responders_vs_nonresponders.png", "R5": "R5_onset_tuck_vs_no_tuck.png",
           "R6": "R6_by_odor_small_multiples.png"}
PORTRAIT_X = "abdomen tip distance (eye widths)"
PORTRAIT_Y = "PER (eye widths)"
R_GIDS = ("mean", "fly", "dots", "tmark", "delay", "signal", "xcorr", "null")   # gids of every Line2D R draws

TEXT_COLS = ("cell_id", "split", "arm", "cohort", "sset", "level", "odors", "label", "sense", "control_note", "note")
_GUARDED = (pp.SENSES[3], pp.SENSES[4])
_STYLE = {"solid": "-", "dashed": "--"}
_MINUS = "−"
LEVEL_TAG = {"trained": "trained", "control": "control", "responder": "resp.", "non_responder": "no resp.",
             "onset_tuck": "tuck", "no_onset_tuck": "no tuck"}     # prefix of an overlay's time labels

# split -> (R2 group header, group order)
ZOOM_SPLITS = ("cohort", "check")          # R2: the primary question's rows get their own x-scale
R2_DELAY_DROP_PT = 7.5                     # R2: pure-delay diamond sits this far below its row (clears the circle)
R2_KEY_IN = 0.55                           # R2: height kept free for the two-row marker key (inches)
R2_GROUPS = {"cohort": "cohort", "check": "checks", "training": "training", "responded": "PER response",
             "tuck": "onset tuck", "odor": "by odor"}
R_TEST_ID = {"R3": "odor10sp_trained_vs_control", "R3b": "3oct_july_trained_vs_control"}
OVERLAY = {  # fig id -> (split, level 1, level 2)
    "R3": ("training", "trained", "control"), "R3b": ("training", "trained", "control"),
    "R4": ("responded", "responder", "non_responder"), "R5": ("tuck", "onset_tuck", "no_onset_tuck")}


# --- small label helpers --------------------------------------------------------------------------------

def _num(v: float, spec: str = "+.3g") -> str:
    return format(float(v), spec).replace("-", _MINUS)


def color_of(cell: pd.Series) -> str:
    if not bool(cell["powered"]):
        return st.NULL
    return st.GROUP[cell["level"]] if cell["level"] in ("trained", "control") else st.GROUP[cell["cohort"]]


def deflection_word(per_dir: float) -> str:
    if not np.isfinite(per_dir):
        return "no PER deflection"
    return "PER extension" if per_dir > 0 else "PER dip"


def level_entry(cell: pd.Series, style: str) -> str:
    what = deflection_word(cell["per_dir"]) if bool(cell["powered"]) else "underpowered"
    return (f"{pp.LEVEL_WORDS[cell['level']]} ({style}): {what}, "
            f"{st.n_text(int(cell['n_trials']), int(cell['n_flies']))}")


def row_label(cell: pd.Series) -> str:
    if not bool(cell["powered"]):
        return f"{cell['label']} · {cell['note']}"
    return (f"{cell['label']} · {deflection_word(cell['per_dir'])} · "
            f"{st.n_text(int(cell['n_trials']), int(cell['n_flies']))}")


def _deflection_short(per_dir: float) -> str:
    if not np.isfinite(per_dir):
        return "none"
    return "extension" if per_dir > 0 else "dip"


def _lag_line(c: pd.Series, *, compact: bool = False) -> str:
    if c["sense"] in _GUARDED:
        return f"lag not read ({c['sense']})"
    if not (np.isfinite(c["xc_lag_s"]) and np.isfinite(c["xc_r"]) and c["xc_r"] > 0):
        return "no positive correlogram peak"
    if bool(c["xc_at_edge"]):
        return "peak at the ±3 s edge"
    lag, r = float(c["xc_lag_s"]), float(c["xc_r"])
    ci = ""
    if np.isfinite(c["xc_lag_lo_s"]) and np.isfinite(c["xc_lag_hi_s"]) and not compact:
        lo, hi = sorted((abs(c["xc_lag_lo_s"]), abs(c["xc_lag_hi_s"]))) if lag < 0 else (c["xc_lag_lo_s"],
                                                                                          c["xc_lag_hi_s"])
        ci = f"; 95 % CI {lo:.2f}–{hi:.2f} s"
    if abs(lag) < 1e-9:
        return f"abdomen and PER coincide (lag 0.00 s; r = {r:.2f}{ci})"
    who = "follows" if lag > 0 else "leads"
    return f"abdomen {who} PER by {abs(lag):.2f} s (r = {r:.2f}{ci})"


def box_lines(c: pd.Series, *, compact: bool = False) -> list[str]:
    """The text box of one powered portrait; compact keeps lines 2, 3 and 6 (R6)."""
    defl = f"PER deflection: {_deflection_short(c['per_dir'])}"
    guarded = c["sense"] in _GUARDED
    if guarded:
        lead = f"lead: no lead read ({c['sense']})"
    else:
        lead = (f"lead area {_num(c['lead_area'], '+.3g')} eye widths² (95 % CI {_num(c['lead_area_lo'], '+.3g')} "
                f"to {_num(c['lead_area_hi'], '+.3g')}): {c['sense']}")
    if compact:
        if not guarded:
            lead = f"lead {_num(c['lead_area'], '+.3g')} ({_num(c['lead_area_lo'], '+.2g')} to " \
                   f"{_num(c['lead_area_hi'], '+.2g')}): {c['sense']}"
        return [defl, lead, _lag_line(c, compact=True)]
    shape = ("lead shape: not read" if guarded else
             f"lead shape (normalized) {_num(c['lead_narea'], '+.2f')} (95 % CI {_num(c['lead_narea_lo'], '+.2f')} "
             f"to {_num(c['lead_narea_hi'], '+.2f')})")
    geo = f"drawn loop: {'counter-clockwise' if c['area'] > 0 else 'clockwise'} (raw area {_num(c['area'], '+.3g')})"
    return [st.n_text(int(c["n_trials"]), int(c["n_flies"])), defl, lead, shape, geo, _lag_line(c)]


# --- inputs ----------------------------------------------------------------------------------------------

def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in TEXT_COLS:
        if c in df:
            df[c] = pd.Series([("" if (isinstance(v, float) and np.isnan(v)) else str(v)) for v in df[c]],
                              index=df.index, dtype=object)
    for c in ("label_a", "label_b", "unit", "kind", "statistic"):
        if c in df:
            df[c] = pd.Series([("" if (isinstance(v, float) and np.isnan(v)) else str(v)) for v in df[c]],
                              index=df.index, dtype=object)
    return df


def plot_inputs(root: Path) -> dict:
    root = Path(root)
    out, data = root / "R_phase_portraits", root / "_data"
    cells = _read(out / "R_cells.csv")
    cells = cells.set_index("cell_id", drop=False)
    with np.load(data / "R_cells.npz", allow_pickle=False) as zf:
        z = {k: zf[k] for k in zf.files}
    z["row"] = {str(cid): i for i, cid in enumerate(z["cell_ids"])}
    r = pd.read_parquet(data / "R_trials.parquet", columns=None)
    labels = r.drop_duplicates("odor").set_index("odor")["odor_label"].to_dict()
    order = [o for o in cd.ODOR_LABELS if o in labels] + sorted(o for o in labels if o not in cd.ODOR_LABELS)
    return dict(cells=cells, primary=_read(out / "R_primary.csv"), tests=_read(out / "R_area_tests.csv"),
                by_odor=_read(out / "R_area_by_odor.csv"), facts=_read(out / "R_cohort_facts.csv"), z=z, odor_label=labels, odor_order=order,
                odor_notes=pp.odor_notes(r), out=out)


def figure_ids(cells: pd.DataFrame) -> list[str]:
    ids = set(cells.index)
    want = {"R1", "R2", "R4", "R5", "R6"}
    if "training|odor10sp|trained|pooled" in ids:
        want.add("R3")
    if "training|3oct_july|trained|pooled" in ids:
        want.add("R3b")
    return [k for k in FIGURES if k in want]


def _arms(inputs: dict, split: str = "cohort", level: str = "all") -> list[str]:
    return [a for a in pp.R_ARMS if f"{split}|{a}|{level}|pooled" in inputs["cells"].index]


# --- curves and limits -----------------------------------------------------------------------------------

def _window(inputs: dict, win: tuple[float, float]) -> np.ndarray:
    return pp.window_frames(inputs["z"]["t"], win)


def _ellipse_pts(c, ax_, ang, n: int = 90) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n)
    a = np.radians(ang)
    ex, ey = ax_[0] * np.cos(th), ax_[1] * np.sin(th)
    return np.column_stack([c[0] + ex * np.cos(a) - ey * np.sin(a), c[1] + ex * np.sin(a) + ey * np.cos(a)])


def _has_delay(cell: pd.Series, z: dict, row: int) -> bool:
    return bool(cell["powered"]) and cell["control_note"] == "" and np.isfinite(z["delay_x"][row]).any()


def _extent(inputs: dict, cids: list[str], win) -> tuple[tuple[float, float], tuple[float, float]]:
    z, cells, w = inputs["z"], inputs["cells"], _window(inputs, win)
    xs, ys = [], []
    for cid in cids:
        i = z["row"][cid]
        xs.append(z["x_median"][i][w])
        ys.append(z["y_mean"][i][w])
        c = cells.loc[cid]
        if bool(c["powered"]):
            for k in range(z["ell_center"].shape[1]):
                if np.isfinite(z["ell_center"][i, k]).all() and np.isfinite(z["ell_axes"][i, k]).all():
                    p = _ellipse_pts(z["ell_center"][i, k], z["ell_axes"][i, k], z["ell_angle"][i, k])
                    xs.append(p[:, 0])
                    ys.append(p[:, 1])
            if _has_delay(c, z, i):
                xs.append(z["delay_x"][i])
                ys.append(z["y_mean"][i][_window(inputs, pp.AREA_WIN_S)])
    x, y = np.concatenate(xs), np.concatenate(ys)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    out = []
    for v in (x, y):
        lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        out.append((lo - pad, hi + pad))
    return out[0], out[1]


# --- portrait, companion and correlogram ----------------------------------------------------------------

LABEL_GIDS = ("time_label", "direct_label", "delay_label")   # placement order: time labels first
_LABEL_BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88)


def _path_label(ax, text: str, xy, path_line, *, text_color: str, line_color: str, gid: str):
    """A label naming a whole path (a direct label or a pure-delay label): text ink on a white box, joined by a thin
    leader in the path's colour to a point of ``path_line``; ``place_labels`` picks that point and the offset."""
    a = ax.annotate(text, xy, xytext=(0, 0), textcoords="offset points", fontsize=st.FONT_MIN, color=text_color,
                    ha="center", va="center", zorder=7, bbox=dict(_LABEL_BOX),
                    arrowprops=dict(arrowstyle="-", color=line_color, lw=0.8, shrinkA=0, shrinkB=2))
    a.set_gid(gid)
    a.r_path = path_line                                   # read by place_labels: the anchor may sit anywhere on it
    return a


def draw_portrait(ax, inputs: dict, cid: str, win, *, ls: str = "-", direct_label: str | None = None,
                  delay_label: str | None = None, tag: str = "") -> None:
    z, cell = inputs["z"], inputs["cells"].loc[cid]
    i, w = z["row"][cid], _window(inputs, win)
    t, x, y = z["t"][w], z["x_median"][i][w], z["y_mean"][i][w]
    color, powered = color_of(cell), bool(cell["powered"])
    fl = z["fly_cell"] == i
    n_fl = max(int(fl.sum()), 1)
    alpha = float(np.clip(3 / n_fl, 0.025, 0.1))                      # the single flies are context, not the story
    for fx, fy in zip(z["fly_x"][fl], z["fly_y"][fl]):
        ax.plot(fx[w], fy[w], color=color, lw=0.5, alpha=alpha, ls=ls, gid="fly", zorder=1)
    mean_line, = ax.plot(x, y, color=color, lw=2, ls=ls, gid="mean", zorder=3)
    k = np.abs((t - win[0]) / pp.DOT_STEP_S - np.round((t - win[0]) / pp.DOT_STEP_S)) < 1e-6
    ax.plot(x[k], y[k], color=color, ls="none", marker="o", ms=4.2, mfc="white", mec=color, mew=1.0, gid="dots",
            zorder=4)                                                 # white dots with a path-coloured rim: visible on the path
    if direct_label is not None:
        fin = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        if fin.size:
            kx = fin[np.argmax(np.abs(y[fin] - y[fin[0]]))]
            _path_label(ax, direct_label, (x[kx], y[kx]), mean_line, text_color=st.TEXT, line_color=color,
                        gid="direct_label")
    if not powered:
        ax.text(0.03, 0.97, f"{pp.LEVEL_WORDS.get(cell['level'], cell['level'])}: {cell['note']}"
                if cell["level"] != "all" else cell["note"], transform=ax.transAxes, ha="left", va="top",
                fontsize=st.FONT_MIN, color=st.TEXT2)
        return
    pre = f"{tag} " if tag else ""
    for tl in pp.LABEL_TIMES_S:            # time labels: marker + text + leader; the colour sits on the rim and leader,
        j = np.flatnonzero(np.abs(t - tl) < 1e-6)                      # the text stays in a text ink (§18)
        if j.size and np.isfinite(x[j[0]]) and np.isfinite(y[j[0]]):
            ax.plot([x[j[0]]], [y[j[0]]], color=color, ls="none", marker="o", ms=8, mfc="white", mec=color, mew=1.8, gid="tmark",
                    zorder=5)
            lab = ax.annotate(f"{pre}{tl:g} s", (x[j[0]], y[j[0]]), xytext=(6, 6), textcoords="offset points",
                              fontsize=st.FONT_MIN, color=st.TEXT, zorder=7,
                              fontstyle="italic" if ls != "-" else "normal", ha="center", va="center",
                              bbox=dict(_LABEL_BOX),
                              arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=4))
            lab.set_gid("time_label")
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.025
    half = max(1, int(round(0.125 / dt)))                             # a visible stretch of the path: ±0.125 s
    for ta in pp.ARROW_TIMES_S:                                       # arrowheads on the direction of travel
        j = np.flatnonzero(np.abs(t - ta) < 1e-6)
        if j.size and j[0] - half >= 0 and j[0] + half < len(t) and np.isfinite(
                [x[j[0] - half], y[j[0] - half], x[j[0] + half], y[j[0] + half]]).all():
            a = ax.annotate("", xy=(x[j[0] + half], y[j[0] + half]), xytext=(x[j[0] - half], y[j[0] - half]),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=24, shrinkA=0,
                                            shrinkB=0), zorder=6)
            a.arrow_patch.set_path_effects([pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()])
            a.set_gid("arrow")
    for kk in range(z["ell_center"].shape[1]):                         # 95 % fly-bootstrap ellipses
        c0, a0 = z["ell_center"][i, kk], z["ell_axes"][i, kk]
        if np.isfinite(c0).all() and np.isfinite(a0).all():
            ax.add_patch(Ellipse(c0, 2 * a0[0], 2 * a0[1], angle=float(z["ell_angle"][i, kk]), fill=False,
                                 ec=color, lw=0.9, ls=ls, gid="ellipse", zorder=2))
    if _has_delay(cell, z, i):                                         # filter-only control
        dx, dy = z["delay_x"][i], z["y_mean"][i][_window(inputs, pp.AREA_WIN_S)]
        delay_line, = ax.plot(dx, dy, color=st.TEXT2, ls=":", lw=1.2, gid="delay", zorder=2)
        if delay_label is not None:
            fin = np.flatnonzero(np.isfinite(dx) & np.isfinite(dy))
            if fin.size:
                kd = fin[np.argmax(np.abs(dy[fin] - dy[fin[0]]))]
                _path_label(ax, delay_label, (dx[kd], dy[kd]), delay_line, text_color=st.TEXT2, line_color=st.TEXT2,
                            gid="delay_label")


_PATH_GIDS = ("mean", "delay")                       # the drawn paths no label may cover
_R_TIME_PT = (13, 22, 33, 46, 62, 82)                 # time label: distances (pt) from its marker
_R_PATH_PT = (10, 18, 28, 40, 55, 75, 100, 130)       # direct / pure-delay label: distances from its path point
_ANGLES = np.radians(np.arange(0, 360, 15))
_N_ANCHORS = 40                                       # candidate points along a direct or pure-delay label's path


def _drawn_points(xy: np.ndarray, step: float) -> np.ndarray:
    """Display points every ``step`` px along each drawn segment of a polyline, plus its samples. A segment that
    touches a NaN sample is not drawn, so no point is made across a gap."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    ok = np.isfinite(xy).all(axis=1)
    seg = ok[:-1] & ok[1:]
    a, b = xy[:-1][seg], xy[1:][seg]
    if not len(a):
        return xy[ok]
    n = np.maximum(1, np.ceil(np.hypot(*(b - a).T) / step)).astype(int)
    idx = np.repeat(np.arange(len(a)), n)
    frac = (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    return np.vstack([a[idx] + frac[:, None] * (b - a)[idx], xy[ok]])


class _Counts:
    """How many display points fall in a box, for many boxes at once: an integral image of 1-px cells over the axes
    and a margin (a cell partly inside the box counts, so the count errs towards "covered")."""

    def __init__(self, axb, pts, margin: int = 80):
        self.ox, self.oy = float(np.floor(axb.x0)) - margin, float(np.floor(axb.y0)) - margin
        self.nx, self.ny = int(np.ceil(axb.width)) + 2 * margin + 1, int(np.ceil(axb.height)) + 2 * margin + 1
        pts = np.asarray(pts, float).reshape(-1, 2)
        pts = pts[np.isfinite(pts).all(axis=1)]
        ix, iy = np.floor(pts[:, 0] - self.ox).astype(int), np.floor(pts[:, 1] - self.oy).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        h = np.zeros((self.ny, self.nx))
        np.add.at(h, (iy[ok], ix[ok]), 1.0)
        self.s = np.zeros((self.ny + 1, self.nx + 1))
        self.s[1:, 1:] = h.cumsum(0).cumsum(1)

    def __call__(self, x0, y0, x1, y1) -> np.ndarray:
        c0 = np.clip(np.floor(np.asarray(x0, float) - self.ox).astype(int), 0, self.nx)
        c1 = np.clip(np.ceil(np.asarray(x1, float) - self.ox).astype(int), 0, self.nx)
        r0 = np.clip(np.floor(np.asarray(y0, float) - self.oy).astype(int), 0, self.ny)
        r1 = np.clip(np.ceil(np.asarray(y1, float) - self.oy).astype(int), 0, self.ny)
        s = self.s
        return s[r1, c1] - s[r0, c1] - s[r1, c0] + s[r0, c0]


def _n_crossings(p: np.ndarray, q: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """For each segment p[i]-q[i], how many of ``segs`` (rows x0, y0, x1, y1) it properly crosses."""
    if not len(segs):
        return np.zeros(len(p))
    a, b, c, d = p[:, None, :], q[:, None, :], segs[None, :, :2], segs[None, :, 2:]

    def side(u, v, w):
        return np.sign((v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0]))

    return ((side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)).sum(axis=1)


def _line_px(ax, line) -> np.ndarray:
    return ax.transData.transform(np.column_stack([line.get_xdata(), line.get_ydata()]).astype(float))


def _label_order(t) -> tuple:
    try:
        when = float(t.get_text().rsplit(" ", 2)[-2]) if t.get_gid() == "time_label" else 0.0
    except (IndexError, ValueError):
        when = 0.0
    return LABEL_GIDS.index(t.get_gid()), when


def place_labels(fig) -> None:
    """Place every portrait's labels clear of the paths, the markers, the arrowheads, the leader lines and each
    other, inside the axes; each keeps a leader line to its anchor.

    Order: the time labels in time order, then the direct labels ("trained"), then the pure-delay labels. A time
    label is anchored at its marker; a direct or pure-delay label may be anchored at any of ``_N_ANCHORS`` points of
    its own path. Greedy: among anchors, distances and directions, each label takes the box that covers the fewest
    path points, markers, arrowheads and placed leaders, overlaps no placed label or other text, stays inside the
    axes and keeps its own leader out of placed labels; ties go to the shortest leader, and for a path label to the
    stretch of its path farthest from the other paths (so the leader cannot point at two lines).
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ppp = fig.dpi / 72.0
    m_path, m_mark, m_lead, gap = 2.6 * ppp, 5.0 * ppp, 1.0 * ppp, 1.0 * ppp
    f_lead = np.linspace(0.1, 0.9, 9)
    for ax in (a for a in fig.axes if a.get_gid() == "portrait" and a.get_visible()):
        labels = [t for t in ax.texts if t.get_gid() in LABEL_GIDS]
        if not labels:
            continue
        axb = ax.get_window_extent(rend)
        paths = [ln for ln in ax.get_lines() if ln.get_gid() in _PATH_GIDS]
        dense = {id(ln): _drawn_points(_line_px(ax, ln), 1.0) for ln in paths}
        on_path = _Counts(axb, np.vstack([np.empty((0, 2)), *dense.values()]))
        per_path = {k: _Counts(axb, v) for k, v in dense.items()}
        marks = [_line_px(ax, ln) for ln in ax.get_lines() if ln.get_gid() == "tmark"]
        for a in (t for t in ax.texts if t.get_gid() == "arrow"):       # an arrowhead: points along its axis
            tip, tail = ax.transData.transform(np.array([a.xy, a.xyann], float))
            u = (tip - tail) / max(float(np.hypot(*(tip - tail))), 1e-9)
            marks.append(tip - np.outer(np.array([0.0, 4.8, 9.6]) * ppp, u))
        on_mark = _Counts(axb, np.vstack([np.empty((0, 2)), *marks]))
        placed = [tuple(Text.get_window_extent(t, rend).extents) for t in ax.texts      # other text: fixed
                  if t.get_gid() not in (*LABEL_GIDS, "arrow") and t.get_visible() and t.get_text().strip()]
        leads = np.empty((0, 2))
        on_lead = _Counts(axb, leads)
        lead_segs: list = []
        pad = (1.35 + 1.0) * ppp                         # the white box (pad 0.15 x 9 pt) and a 1 pt gap
        for lab in sorted(labels, key=_label_order):
            ext = Text.get_window_extent(lab, rend)      # the text alone, not its leader line
            w, h = ext.width + 2 * pad, ext.height + 2 * pad
            path = getattr(lab, "r_path", None)
            if lab.get_gid() == "time_label" or path is None:
                anc_px = ax.transData.transform(np.array([lab.xy], float))
                anc_xy, radii = np.array([lab.xy], float), _R_TIME_PT
                amb = np.zeros(1)
            else:
                xy = np.column_stack([path.get_xdata(), path.get_ydata()]).astype(float)
                fin = np.flatnonzero(np.isfinite(xy).all(axis=1))
                fin = fin[np.unique(np.linspace(0, len(fin) - 1, min(_N_ANCHORS, len(fin))).round().astype(int))]
                anc_xy = np.vstack([np.asarray(lab.xy, float)[None, :], xy[fin]])
                anc_px = ax.transData.transform(anc_xy)
                inside = ((anc_px[:, 0] >= axb.x0) & (anc_px[:, 0] <= axb.x1) & (anc_px[:, 1] >= axb.y0)
                          & (anc_px[:, 1] <= axb.y1))
                anc_xy, anc_px, radii = anc_xy[inside], anc_px[inside], _R_PATH_PT
                e = 6.0 * ppp                            # other paths within 6 pt of the anchor make the leader ambiguous
                amb = sum((c(anc_px[:, 0] - e, anc_px[:, 1] - e, anc_px[:, 0] + e, anc_px[:, 1] + e)
                           for k, c in per_path.items() if k != id(path)), np.zeros(len(anc_px)))
                if not len(anc_px):
                    continue
            A = np.repeat(np.arange(len(anc_px)), len(radii) * len(_ANGLES))
            R = np.tile(np.repeat(np.asarray(radii, float), len(_ANGLES)), len(anc_px))
            ux = np.tile(np.cos(_ANGLES), len(anc_px) * len(radii))
            uy = np.tile(np.sin(_ANGLES), len(anc_px) * len(radii))
            cx = anc_px[A, 0] + ux * R * ppp + ux * w / 2
            cy = anc_px[A, 1] + uy * R * ppp + uy * h / 2
            x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
            hit = (on_path(x0 - m_path, y0 - m_path, x1 + m_path, y1 + m_path)
                   + 30.0 * on_mark(x0 - m_mark, y0 - m_mark, x1 + m_mark, y1 + m_mark)
                   + on_lead(x0 - m_lead, y0 - m_lead, x1 + m_lead, y1 + m_lead))
            out = (np.clip(axb.x0 + 2 - x0, 0, None) + np.clip(x1 - axb.x1 + 2, 0, None)
                   + np.clip(axb.y0 + 2 - y0, 0, None) + np.clip(y1 - axb.y1 + 2, 0, None))
            ov = np.zeros(len(cx))
            cross = np.zeros(len(cx))
            if placed:
                B = np.array(placed, float)
                ox = np.clip(np.minimum(x1[:, None], B[None, :, 2] + gap) - np.maximum(x0[:, None], B[None, :, 0] - gap),
                             0, None)
                oy = np.clip(np.minimum(y1[:, None], B[None, :, 3] + gap) - np.maximum(y0[:, None], B[None, :, 1] - gap),
                             0, None)
                ov = (ox * oy).sum(axis=1)
                sx = anc_px[A, 0][:, None] + f_lead[None, :] * (cx - anc_px[A, 0])[:, None]       # the leader
                sy = anc_px[A, 1][:, None] + f_lead[None, :] * (cy - anc_px[A, 1])[:, None]
                cross = ((sx[..., None] > B[:, 0]) & (sx[..., None] < B[:, 2]) & (sy[..., None] > B[:, 1])
                         & (sy[..., None] < B[:, 3])).any(axis=2).sum(axis=1)
            tangle = _n_crossings(anc_px[A], np.column_stack([cx, cy]), np.array(lead_segs, float).reshape(-1, 4))
            # priorities: inside the axes, then off the placed labels, then off the data, then a short leader that
            # crosses no placed label and, unless that costs > 60 pt of leader, no other leader
            score = 1e6 * out + 1e4 * ov / 25.0 + 1e3 * hit + 5e3 * cross + 60.0 * tangle + R + 2.0 * amb[A]
            k = int(np.argmin(score))
            a_px = anc_px[A[k]]
            lab.xy = (float(anc_xy[A[k], 0]), float(anc_xy[A[k], 1]))
            lab.xyann = ((cx[k] - a_px[0]) / ppp, (cy[k] - a_px[1]) / ppp)
            lab.update_positions(rend)                   # its text transform is relative to xy: refresh it now
            box = (x0[k], y0[k], x1[k], y1[k])
            placed.append(box)
            lead_segs.append((a_px[0], a_px[1], cx[k], cy[k]))
            seg = _drawn_points(np.array([a_px, [cx[k], cy[k]]]), 2.0)                 # its leader, outside its box
            seg = seg[~((seg[:, 0] >= box[0]) & (seg[:, 0] <= box[2]) & (seg[:, 1] >= box[1]) & (seg[:, 1] <= box[3]))]
            leads = np.vstack([leads, seg])
            on_lead = _Counts(axb, leads)


def _portrait_axes(ax, cid: str, xl, yl, *, first_col: bool = True) -> None:
    st.style_axes(ax)
    ax.set_gid("portrait")
    ax.set_label(cid)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel(PORTRAIT_X, fontsize=st.FONT_MIN)
    if first_col:
        ax.set_ylabel(PORTRAIT_Y, fontsize=st.FONT_MIN)
    ax.xaxis.grid(True, color=st.GRID, lw=0.6)


def _span(arrays: list, *, include_zero: bool = False) -> tuple[float, float]:
    v = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays] + ([np.zeros(1)] if include_zero else []))
    v = v[np.isfinite(v)]
    if not v.size:
        return (-1.0, 1.0)
    lo, hi = float(v.min()), float(v.max())
    pad = (hi - lo) * 0.05 or 0.5
    return lo - pad, hi + pad


def shared_limits(inputs: dict, cids: list[str], win) -> dict:
    """y-limits shared by every companion (abdomen, PER) and correlogram panel of one figure: compared panels
    are drawn on the same scale (spec 18.5)."""
    z = inputs["z"]
    w = _window(inputs, win)
    rows = [z["row"][c] for c in cids]
    xc = []
    for c, i in zip(cids, rows):
        xc.append(z["xc_mean"][i])
        if bool(inputs["cells"].loc[c, "powered"]):
            xc += [z["xc_lo"][i], z["xc_hi"][i], z["xc_null_lo"][i], z["xc_null_hi"][i]]
    return {"abd": _span([z["x_median"][i][w] for i in rows]),
            "per": _span([z["y_mean"][i][w] for i in rows], include_zero=True),
            "xc": _span(xc, include_zero=True)}


def draw_companion(ax, inputs: dict, cid: str, win, *, title: str | None = None, compact: bool = False,
                   lims: dict | None = None):
    z, cell = inputs["z"], inputs["cells"].loc[cid]
    i, w = z["row"][cid], _window(inputs, win)
    tw = st.twin_per_abdomen(ax, z["t"][w], z["x_median"][i][w], z["y_mean"][i][w],
                             abd_label="abdomen tip distance (eye widths)", per_label="PER (eye widths)",
                             abd_name="abdomen median", per_name="PER mean")
    ax.lines[0].set_gid("signal")
    tw.lines[0].set_gid("signal")
    st.shade_odor(ax, float(cell["odor_s"]))
    ax.set_xlim(*win)
    for a, key in ((ax, "abd"), (tw, "per")):            # headroom: the legend sits above both curves, never on them
        lo, hi = lims[key] if lims else a.get_ylim()
        a.set_ylim(lo, hi + 0.34 * (hi - lo))
    ax.set_xlabel("time from odor onset (s)", fontsize=st.FONT_MIN)
    ax.set_gid("companion")
    tw.set_gid("companion")
    if title:
        ax.set_title(title, fontsize=st.FONT_MIN, loc="left", color=st.TEXT)
    return tw


def draw_correlogram(ax, inputs: dict, cids: list[str], *, styles: list[str], overlay: bool,
                     label: str, lims: dict | None = None) -> None:
    z, cells = inputs["z"], inputs["cells"]
    lags = z["xc_lags_s"]
    entries, handles = [], []
    ax.axhline(0, color=st.TEXT2, lw=0.6)
    ax.axvline(0, color=st.TEXT2, lw=0.6)
    for cid, style in zip(cids, styles):
        i, c = z["row"][cid], cells.loc[cid]
        color, ls, powered = color_of(c), _STYLE[style], bool(c["powered"])
        ln, = ax.plot(lags, z["xc_mean"][i], color=color, lw=1.6, ls=ls, gid="xcorr", zorder=3)
        if powered:
            ax.fill_between(lags, z["xc_lo"][i], z["xc_hi"][i], color=color, alpha=0.18, lw=0, zorder=2)
            nl, = ax.plot(lags, z["xc_null_mean"][i], color=st.NULL, lw=1.2, ls=ls, gid="null", zorder=2)
            ax.fill_between(lags, z["xc_null_lo"][i], z["xc_null_hi"][i], color=st.NULL, alpha=0.25, lw=0, zorder=1)
            if np.isfinite(c["xc_lag_s"]):
                ax.axvline(c["xc_lag_s"], color=color, lw=0.8, ls=ls, zorder=2)
            nlabel = (f"matched-shuffle null, {pp.LEVEL_WORDS[c['level']]} ({style})" if overlay else
                      "matched-shuffle null (other flies, same odor)")
            entries.append((nl, nlabel))
        handles.append((ln, level_entry(c, style) if overlay else "correlogram (95 % fly-bootstrap band)"))
    items = handles + [e for e in entries]
    trans = ax.transAxes + ScaledTranslation(0, -44 / 72, ax.figure.dpi_scale_trans)
    ax.legend([h for h, _ in items], [s for _, s in items], loc="upper left", bbox_to_anchor=(0, 0),
              bbox_transform=trans, frameon=False, fontsize=st.FONT_MIN)
    ax.set_gid("correlogram")
    ax.set_label(label)
    st.style_axes(ax)
    ax.set_xlim(lags.min(), lags.max())
    if lims:
        ax.set_ylim(*lims["xc"])
    ax.set_xlabel("lag (s); + = abdomen follows PER", fontsize=st.FONT_MIN)
    ax.set_ylabel("correlation r (trial-averaged;\nPER × deflection sign)", fontsize=st.FONT_MIN)


# --- layout, headers, keys ------------------------------------------------------------------------------

def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width))


def _make_figure(fig_w: float, rows: list[float], *, ncols: int, col_w: float, gap: float, left: float,
                 footer: str, with_key: bool, title: str, subtitle: str):
    """A figure with a gridspec of the given row heights (inches); header, key and footer are placed in the margins."""
    fig_w = max(fig_w, 11.5)
    foot = _wrap(footer, int(fig_w * 11))
    n_foot = foot.count("\n") + 1
    bottom_in = 0.25 + 0.17 * n_foot + (0.8 if with_key else 0.0) + 0.15
    body = sum(rows)
    n_sub = len(textwrap.wrap(subtitle, int(fig_w * 11)))
    c = 0.3 + 0.17 * n_sub + 0.75                      # subtitle sits at 0.945 of the height; titles need 0.75 in
    fig_h = (c + body + bottom_in) / 0.945
    top_in = 0.055 * fig_h + c
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs = fig.add_gridspec(len(rows), ncols, height_ratios=rows, hspace=0.0, wspace=gap / col_w,
                          left=left / fig_w, right=(left + ncols * col_w + (ncols - 1) * gap) / fig_w,
                          top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    st.figure_header(fig, title, subtitle, width=int(fig_w * 11))
    fig.text(0.01, 0.004, foot, ha="left", va="bottom", fontsize=st.FONT_MIN, color=st.TEXT2)
    return fig, gs, (0.12 + 0.17 * n_foot) / fig_h, fig_h


def _key(fig, y_frac: float, fig_w: float) -> None:
    handles = [Line2D([0], [0], color=st.TEXT, lw=2),
               Line2D([0], [0], color=st.TEXT, lw=0.8, alpha=0.4),
               Line2D([0], [0], color=st.TEXT2, lw=1.2, ls=":"),
               Patch(fill=False, ec=st.TEXT, lw=0.9),
               Line2D([0], [0], color=st.TEXT, lw=1.2, marker="o", ms=4.2, mfc="white", mec=st.TEXT, mew=1.0),
               Line2D([0], [0], color=st.TEXT, lw=0, marker="o", ms=8, mfc="white", mec=st.TEXT, mew=1.8)]
    labels = ["cell trajectory: abdomen median vs PER mean; arrowheads show the direction of travel",
              "thin lines: single flies (display only)",
              "dotted grey: pure-delay loop (filter-only control)",
              "ellipses: 95 % fly-bootstrap regions at 0.5, 1, 2, 5 s",
              "small white dots on the path: every 0.25 s",
              "large white dots with a label: 0, 1, 2, 5, 10 s after odor onset"]
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, y_frac), ncol=3 if fig_w > 18 else 2,
               frameon=False, fontsize=st.FONT_MIN)


SUB_PATH = ("abdomen: median across trials; PER: mean across trials; no smoothing. Paths run from −2 s, white dots every "
            "0.25 s, larger labelled dots at 0, 1, 2, 5, 10 s, arrowheads for the direction; ellipses are 95 % fly-bootstrap regions. Lead = loop area over 0–10 s × PER deflection "
            "sign: > 0 abdomen leads, < 0 PER leads. n is given per panel.")
SUB_FOREST = ("abdomen: median across trials; PER: mean across trials; no smoothing. Lead = loop area over 0–10 s "
              "× PER deflection sign: > 0 abdomen leads, < 0 PER leads. Bars are 95 % fly-bootstrap CIs, open "
              "diamonds (just below a bar) the pure-delay loop; n is in each row label.")
CORR_NOTE = ("correlogram: PER × deflection sign vs abdomen; a trough means the raw signals move in the same "
             "direction.")


def _cohorts_shown(inputs: dict) -> list[str]:
    return [c for c in pp.R_COHORTS if inputs["cells"]["cohort"].eq(c).any()]


WITHIN_NOTE = ("Within-fly contrasts (responders vs non-responders, onset tuck vs none): the CI is a fly bootstrap "
               "with each level's PER sign fixed from the full data; the p is a within-fly permutation that recomputes "
               "the deflection sign of every permuted group. The two can disagree (a CI that excludes 0 beside a "
               "large p); the Holm p is the test, the CI describes the size.")


def _provenance(inputs: dict) -> str:
    """Recording dates, day-window counts and first-trial clock times, read from R_cohort_facts.csv."""
    facts = inputs["facts"].set_index("cohort") if len(inputs["facts"]) else None
    if facts is None:
        return ""
    shown = [c for c in _cohorts_shown(inputs) if c in facts.index]
    dates = "; ".join(f"{pp.cohort_label(c)} {facts.loc[c, 'date_first']} to {facts.loc[c, 'date_last']}" for c in shown)
    window = "; ".join(f"{pp.cohort_label(c)}: {int(facts.loc[c, 'n_flies_in_window'])} of "
                       f"{int(facts.loc[c, 'n_flies_all_hours'])} flies, first trials start "
                       f"{facts.loc[c, 'first_trial_start_min']}-{facts.loc[c, 'first_trial_start_max']}" for c in shown)
    return (f"Recorded (day-window rows): {dates}, so date, starvation and rig are confounded. Day-window only "
            f"(flies in the window of all flies recorded): {window}.")


def footer_text(fig_id: str, inputs: dict, *, correlogram: bool = True) -> str:
    parts = ["Starved = IAA-Odor10sP trained + control, testing (no pre-test, so the pre-odor state is post-training); "
             "unstarved = Sensitivity three ways (pre-test, post-exposure test, both pooled). Pre-exposure (naive) "
             "panels compare starved, after training vs unstarved, naive."]
    notes = [f"{pp.cohort_label(c)}: {n}" for c, n in inputs["odor_notes"].items() if c in _cohorts_shown(inputs)]
    odor = ("Real odors both share, paraffin excluded (paraffin only in R6)" if fig_id != "R6"
            else "R6: one column per odor, in the fixed odor order, paraffin included")
    parts.append(f"{odor}{'; ' + '; '.join(notes) if notes else ''}. {_provenance(inputs)} Odor order is fixed "
                 "(IAA is Odor10sP trials 1 and 9; paraffin is the first Sensitivity pre-test and the last post-test).")
    if fig_id in ("R4", "R5"):
        parts.append("PER response and onset tuck are defined from the PER itself; the test uses the lead shape "
                     "(normalized lead area), and raw areas are descriptive only.")
    if fig_id in ("R2", "R4", "R5"):
        parts.append(WITHIN_NOTE)
    if fig_id == "R5":
        parts.append("The tuck detector is unvalidated on Sensitivity videos.")
    if inputs["cells"]["cohort"].eq("3oct_july").any() and fig_id in ("R1", "R2", "R4", "R5", "R6", "R3b"):
        parts.append("3Oct July: glue: July, old glue vs Nov–Dec, new glue" +
                     ("; trained vs control is batch-confounded." if fig_id == "R3b" else "."))
    if fig_id == "R3b":
        parts.append("batch-confounded: every July batch is all-trained or all-control, so the test bootstraps whole batches.")
    if fig_id == "R3":
        parts.append("Odor10sP trained vs control: independent fly bootstrap of each arm; both arms are post-training testing rows.")
    if correlogram:
        parts.append(CORR_NOTE)
    return " ".join(parts)


def _test_text(inputs: dict, test_id: str) -> str:
    for df in (inputs["tests"], inputs["primary"]):
        key = "test_id" if "test_id" in df else "id"
        hit = df[df[key] == test_id]
        if len(hit):
            row = hit.iloc[0]
            break
    else:
        return ""
    stat = {"lead_narea": "lead shape (normalized)", "lead_area": "lead area"}.get(row.get("statistic", "lead_area"),
                                                                                 "lead area")
    if not np.isfinite(row["p"]):
        return f"{stat}: not tested ({row['note'] or 'no estimate'})"
    d_lo = row["d_lo"] if "d_lo" in row else row["lo"]
    d_hi = row["d_hi"] if "d_hi" in row else row["hi"]
    d = row["d"] if "d" in row else row["estimate"]
    s = (f"{stat}: d = {_num(d)} (95 % CI {_num(d_lo)} to {_num(d_hi)}), p = {row['p']:.3g}, "
         f"Holm p = {row['p_holm']:.3g}")
    if row["note"]:
        s += " · not a lead difference"
    return s


def _overlay_pair(fig_id: str, arm: str) -> tuple[str, str]:
    split, a, b = OVERLAY[fig_id]
    return f"{split}|{arm}|{a}|pooled", f"{split}|{arm}|{b}|pooled"


def _overlay_test_id(fig_id: str, arm: str) -> str:
    if fig_id in R_TEST_ID:
        return R_TEST_ID[fig_id]
    return f"{arm}_responders_vs_non_responders" if fig_id == "R4" else f"{arm}_onset_tuck_vs_no_onset_tuck"


def _arm_title(arm: str) -> str:
    return pp.cell_label(arm, "all", "pooled")


def _box(c, width: int, *, compact: bool = False) -> str:
    return "\n".join(_wrap(line, width) for line in box_lines(c, compact=compact))


# --- R1 --------------------------------------------------------------------------------------------------

def _draw_r1(inputs: dict):
    arms = _arms(inputs)
    cids = [f"cohort|{a}|all|pooled" for a in arms]
    win = pp.WIN_CROSS_S
    col_w, gap, left = 4.4, 1.7, 1.1
    fig_w = left + len(arms) * col_w + (len(arms) - 1) * gap + 1.2
    rows = [4.2, 1.95, 2.0, 1.45, 2.7, 1.0]
    fig, gs, bot, fig_h = _make_figure(
        fig_w, rows, ncols=len(arms), col_w=col_w, gap=gap, left=left, footer=footer_text("R1", inputs),
        with_key=True, title="Do starved and unstarved flies trace different abdomen–PER paths in the first 10 s "
                             "of odor?", subtitle=SUB_PATH)
    xl, yl = _extent(inputs, cids, win)
    lims = shared_limits(inputs, cids, win)
    for k, cid in enumerate(cids):
        c = inputs["cells"].loc[cid]
        ax = fig.add_subplot(gs[0, k])
        draw_portrait(ax, inputs, cid, win)
        _portrait_axes(ax, cid, xl, yl, first_col=k == 0)
        ax.set_title(_wrap(c["label"], 48) + "\n" + st.n_text(int(c["n_trials"]), int(c["n_flies"])),
                     fontsize=10, color=st.TEXT)
        if bool(c["powered"]):
            ax.annotate(_box(c, 64), xy=(0, 0), xycoords="axes fraction", xytext=(0, -46),
                        textcoords="offset points", ha="left", va="top", fontsize=st.FONT_MIN, color=st.TEXT)
        draw_companion(fig.add_subplot(gs[2, k]), inputs, cid, win, lims=lims)
        cax = fig.add_subplot(gs[4, k])
        draw_correlogram(cax, inputs, [cid], styles=["solid"], overlay=False, label=cid, lims=lims)
    _key(fig, bot, fig_w)
    return fig


# --- overlays R3, R3b, R4, R5 ------------------------------------------------------------------------------

def _draw_overlay(fig_id: str, inputs: dict, title: str):
    split, l1, l2 = OVERLAY[fig_id]
    arms = ([a for a in _arms(inputs) if a in (("odor10sp",) if fig_id == "R3" else ("3oct_july",))]
            if fig_id in ("R3", "R3b") else
            [a for a in pp.R_ARMS if f"{split}|{a}|{l1}|pooled" in inputs["cells"].index])
    win = pp.WIN_WITHIN_S if fig_id in ("R3", "R3b") else pp.WIN_CROSS_S
    cids = [c for a in arms for c in _overlay_pair(fig_id, a)]
    col_w, gap, left = 4.6, 1.7, 1.1
    fig_w = left + len(arms) * col_w + (len(arms) - 1) * gap + 1.2
    rows = [4.2, 2.35, 1.95, 0.8, 1.95, 0.85, 2.7, 1.9]
    fig, gs, bot, fig_h = _make_figure(
        fig_w, rows, ncols=len(arms), col_w=col_w, gap=gap, left=left, footer=footer_text(fig_id, inputs),
        with_key=True, title=title, subtitle=SUB_PATH)
    xl, yl = _extent(inputs, cids, win)
    lims = shared_limits(inputs, cids, win)
    colors_note = fig_id in ("R3", "R3b")
    for k, arm in enumerate(arms):
        pair = _overlay_pair(fig_id, arm)
        cells = [inputs["cells"].loc[c] for c in pair]
        ax = fig.add_subplot(gs[0, k])
        for cid, style, c in zip(pair, ("solid", "dashed"), cells):
            word = pp.LEVEL_WORDS[c["level"]]
            draw_portrait(ax, inputs, cid, win, ls=_STYLE[style],
                          direct_label=c["level"] if colors_note and c["level"] in ("trained", "control") else None,
                          delay_label=f"pure delay, {word}", tag=LEVEL_TAG[c["level"]])
        _portrait_axes(ax, arm, xl, yl, first_col=k == 0)
        ax.set_title(_wrap(_arm_title(arm), 48), fontsize=10, color=st.TEXT)
        trans = ax.transAxes + ScaledTranslation(0, -44 / 72, fig.dpi_scale_trans)
        hs = [Line2D([0], [0], color=color_of(c), lw=2, ls=_STYLE[s]) for c, s in zip(cells, ("solid", "dashed"))]
        ax.legend(hs, [level_entry(c, s) for c, s in zip(cells, ("solid", "dashed"))], loc="upper left",
                  bbox_to_anchor=(0, 0), bbox_transform=trans, frameon=False, fontsize=st.FONT_MIN)
        tt = _test_text(inputs, _overlay_test_id(fig_id, arm))
        if tt:
            ax.annotate(_wrap(tt, 62), xy=(0, 0), xycoords="axes fraction", xytext=(0, -92),
                        textcoords="offset points", ha="left", va="top", fontsize=st.FONT_MIN, color=st.TEXT)
        for r_, (cid, c) in zip((2, 4), zip(pair, cells)):
            draw_companion(fig.add_subplot(gs[r_, k]), inputs, cid, win, lims=lims,
                           title=f"{pp.LEVEL_WORDS[c['level']]}: abdomen median and PER mean" +
                                 ("" if bool(c["powered"]) else " (underpowered)"))
        cax = fig.add_subplot(gs[6, k])
        draw_correlogram(cax, inputs, list(pair), styles=["solid", "dashed"], overlay=True, label=arm, lims=lims)
    _key(fig, bot, fig_w)
    return fig


# --- R2 --------------------------------------------------------------------------------------------------

def _pair_texts(inputs: dict) -> dict[str, list[str]]:
    """cell_b id -> the contrast lines printed beside its row."""
    out: dict[str, list[str]] = {}
    cells = inputs["cells"]

    def short(cid):
        return cells.loc[cid, "label"].replace(" · real odors pooled", "")

    prim = inputs["primary"]
    con = prim[prim["kind"] == "contrast"]
    for _, r in con.iterrows():
        s = r["sset"]
        a, b = "cohort|odor10sp|all|pooled", f"cohort|sensitivity_{s}|all|pooled"
        if a not in cells.index or b not in cells.index:
            continue
        line = (f"vs {short(a)}: lead area d = {_num(r['estimate'])}, p = {r['p']:.3g}, Holm p = {r['p_holm']:.3g} "
                f"(Holm across the {len(con)} Sensitivity sets)") if np.isfinite(r["p"]) else \
            f"vs {short(a)}: not tested ({r['note']})"
        if np.isfinite(r["p"]) and r["note"]:
            line += " · not a lead difference"
        out.setdefault(b, []).append(line)
    for name, df in (("tests", inputs["tests"]), ("by-odor", inputs["by_odor"])):
        for _, r in df.iterrows():
            a, b = r["cell_a"], r["cell_b"]
            if a not in cells.index or b not in cells.index:
                continue
            stat = "lead shape" if r["statistic"] == "lead_narea" else "lead area"
            if not np.isfinite(r["p"]):
                line = f"vs {short(a)}: not tested ({r['note']})"
            else:
                oct_ = r.get("family", "") == pp.FAMILY_3OCT
                fam = (f"exploratory 3Oct July family, {int((df['family'] == pp.FAMILY_3OCT).sum())} tests" if oct_ else
                       f"{name} table, {len(df) - int((df['family'] == pp.FAMILY_3OCT).sum()) if 'family' in df else len(df)} tests")
                line = (f"vs {short(a)}: {stat} d = {_num(r['d'])}, p = {r['p']:.3g}, Holm p = {r['p_holm']:.3g} "
                        f"(Holm within the {fam})")
                if r["note"]:
                    line += " · not a lead difference"
            out.setdefault(b, []).append(line)
    return out


def _r2_key(fig, y_frac: float) -> None:
    """What the markers of the forest panels mean (Critic review round 2, item 2)."""
    k = st.TEXT
    handles = [Line2D([0], [0], color=k, lw=1.8, marker="o", ms=6, mfc=k, mec=k),
               Line2D([0], [0], color=k, lw=1.8, marker="o", ms=6, mfc="white", mec=k),
               Line2D([0], [0], color=st.TEXT2, lw=0, marker="D", ms=4, mfc="white", mec=st.TEXT2),
               Patch(fc=st.GRID, ec="none")]
    labels = ["filled circle: lead rule applies; read the CI (bar = 95 % fly-bootstrap CI): "
              "through 0 = no consistent lead, left of 0 = PER leads, right of 0 = abdomen leads",
              "open circle: guarded, no lead is read (the sense is written beside it)",
              "open diamond, just below its row's bar: the pure-delay loop (filter-only control)",
              "grey band: underpowered, not estimated"]
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, y_frac), ncol=2, frameon=False,
               fontsize=st.FONT_MIN)


def _draw_r2(inputs: dict):
    cells = inputs["cells"]
    order = list(R2_GROUPS)
    cells = cells.assign(_g=cells["split"].map({k: i for i, k in enumerate(order)})).sort_values(
        "_g", kind="stable")
    pair_lines = _pair_texts(inputs)
    ys, labels, heads, y = {}, {}, [], 0.0
    cur = None
    for cid, c in cells.iterrows():
        if c["split"] != cur:
            cur = c["split"]
            y += 1.0
            heads.append((y, R2_GROUPS[cur]))
            y += 0.9
        n_lines = len(pair_lines.get(cid, []))
        h = max(1.0, 0.82 * n_lines + 0.2)
        ys[cid] = y
        y += h
        labels[cid] = row_label(c)
    total = y + 1.5
    row_in = 0.27
    fig_w, fig_h = 34.0, total * row_in + 3.6 + R2_KEY_IN
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    foot = _wrap(footer_text("R2", inputs, correlogram=False), int(fig_w * 11))
    foot_in = 0.2 * (foot.count("\n") + 1) + 0.2
    top_in, bot_in = 0.055 * fig_h + 1.5, foot_in + R2_KEY_IN + 0.75     # key sits under the x labels
    gs = fig.add_gridspec(1, 4, width_ratios=[3.2, 3.4, 3.4, 8.2], wspace=0.05, left=9.2 / fig_w, right=0.995,
                          top=1 - top_in / fig_h, bottom=bot_in / fig_h)
    st.figure_header(fig, "Which moves first, the abdomen or the PER, in each cohort and split?", SUB_FOREST,
                     width=int(fig_w * 11))
    fig.text(0.01, 0.004, foot, ha="left", va="bottom", fontsize=st.FONT_MIN, color=st.TEXT2)
    _r2_key(fig, foot_in / fig_h)
    axz = fig.add_subplot(gs[0, 0])
    axl = fig.add_subplot(gs[0, 1], sharey=axz)
    axr = fig.add_subplot(gs[0, 2], sharey=axz)
    axt = fig.add_subplot(gs[0, 3], sharey=axz)
    cids = list(ys)
    primary_rows = [cid for cid in cids if cells.loc[cid, "split"] in ZOOM_SPLITS]
    for ax, (est, lo, hi, dl, ttl) in zip((axz, axl, axr), (
            ("lead_area", "lead_area_lo", "lead_area_hi", "lead_area_delay",
             "lead area (eye widths²), own zoomed scale:\ncohort and checks rows only"),
            ("lead_area", "lead_area_lo", "lead_area_hi", "lead_area_delay",
             "lead area (eye widths²), scale shared by every row"),
            ("lead_narea", "lead_narea_lo", "lead_narea_hi", None, "lead shape (normalized lead area)"))):
        vals = []
        below = matplotlib.transforms.offset_copy(ax.transData, fig=fig, y=-R2_DELAY_DROP_PT, units="points")
        for cid in (primary_rows if ax is axz else cids):
            c = cells.loc[cid]
            yy = ys[cid]
            if not bool(c["powered"]):
                ax.axhspan(yy - 0.45, yy + 0.45, color=st.GRID, lw=0, zorder=0)
                continue
            guarded = c["sense"] in _GUARDED
            col = color_of(c)
            ax.plot([c[lo], c[hi]], [yy, yy], color=col, lw=1.8, gid="forest", zorder=3)
            ax.plot([c[est]], [yy], marker="o", ms=6, mfc="white" if guarded else col, mec=col, ls="none",
                    gid="forest", zorder=5)                        # the estimate is never under the delay mark
            vals += [c[lo], c[hi], c[est]]
            if dl and np.isfinite(c[dl]):
                ax.plot([c[dl]], [yy], marker="D", ms=4, mfc="white", mec=st.TEXT2, ls="none", gid="forest",
                        zorder=4, transform=below)                 # just below the row's bar, clear of its circle
                vals.append(c[dl])
            if guarded and ax in (axz, axl):
                ax.annotate(c["sense"], (c[hi], yy), xytext=(8, 0), textcoords="offset points", va="center",
                            fontsize=st.FONT_MIN, color=st.TEXT2)
        v = np.array([x for x in vals if np.isfinite(x)] + [0.0])
        span = float(v.max() - v.min()) or 1.0
        pad = span * {axz: 1.1, axl: 0.45}.get(ax, 0.1)
        ax.set_xlim(float(v.min()) - span * 0.1, float(v.max()) + pad)
        ax.axvline(0, color=st.TEXT, lw=0.9, zorder=2)
        tr = ax.get_xaxis_transform()
        ax.annotate("0 = no net lead", (0, 1.0), xycoords=tr, xytext=(0, 15), textcoords="offset points",
                    ha="center", va="bottom", fontsize=st.FONT_MIN, color=st.TEXT, fontweight="bold")
        ax.annotate("abdomen leads →", (0, 1.0), xycoords=tr, xytext=(4, 2), textcoords="offset points",
                    ha="left", va="bottom", fontsize=st.FONT_MIN, color=st.TEXT2)
        ax.annotate("← PER leads", (0, 1.0), xycoords=tr, xytext=(-4, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=st.FONT_MIN, color=st.TEXT2)
        ax.set_xlabel(ttl, fontsize=st.FONT_MIN)
        st.style_axes(ax)
        ax.xaxis.grid(True, color=st.GRID, lw=0.6)
    axz.set_yticks([ys[c] for c in cids])
    axz.set_yticklabels([labels[c] for c in cids], fontsize=st.FONT_MIN)
    for a_ in (axl, axr):
        a_.tick_params(labelleft=False)
    axz.set_ylim(total, 0)
    axz.set_gid("zoom")
    blend = matplotlib.transforms.blended_transform_factory(fig.transFigure, axz.transData)
    for yy, name in heads:
        fig.text(0.004, yy, name, transform=blend, ha="left", va="center", fontsize=st.FONT_MIN + 1,
                 fontweight="bold", color=st.TEXT)
    axt.set_xlim(0, 1)
    axt.axis("off")
    for cid, lines in pair_lines.items():
        if cid not in ys:
            continue
        axt.text(0.01, ys[cid] - 0.4, "\n".join(lines), ha="left", va="top", fontsize=st.FONT_MIN, color=st.TEXT)
    return fig


# --- R6 --------------------------------------------------------------------------------------------------

def _draw_r6(inputs: dict):
    cells = inputs["cells"]
    odors = [o for o in inputs["odor_order"] if any(f"odor|{a}|all|{o}" in cells.index for a in pp.R_ARMS)]
    arms = [a for a in pp.R_ARMS if any(f"odor|{a}|all|{o}" in cells.index for o in odors)]
    win = pp.WIN_CROSS_S
    col_w, gap, left = 3.4, 1.6, 0.95
    fig_w = left + len(odors) * col_w + (len(odors) - 1) * gap + 1.1
    rows = []
    for _ in arms:
        rows += [3.0, 1.3, 1.6, 1.5]
    fig, gs, bot, fig_h = _make_figure(
        fig_w, rows, ncols=len(odors), col_w=col_w, gap=gap, left=left,
        footer=footer_text("R6", inputs, correlogram=False), with_key=True,
        title="Does the abdomen–PER path depend on the odor?", subtitle=SUB_PATH)
    shown = [f"odor|{a}|all|{o}" for a in arms for o in odors if f"odor|{a}|all|{o}" in cells.index]
    xl, yl = _extent(inputs, shown, win)
    lims = shared_limits(inputs, shown, win)
    for ri, arm in enumerate(arms):
        for ci, o in enumerate(odors):
            cid = f"odor|{arm}|all|{o}"
            olabel = inputs["odor_label"].get(o, cd.ODOR_LABELS.get(o, o))
            arm_word = pp.cell_label(arm, "all", "pooled").rsplit(" · ", 1)[0]
            if cid not in cells.index:
                note = inputs["odor_notes"].get(pp.arm_cohort(arm), "")
                if note:
                    ax = fig.add_subplot(gs[4 * ri, ci])
                    ax.axis("off")
                    ax.set_gid("note")
                    ax.text(0.5, 0.5, note, ha="center", va="center", fontsize=st.FONT_MIN, color=st.TEXT2,
                            wrap=True, transform=ax.transAxes)
                    ax.set_title(f"{olabel} · {_wrap(arm_word, 34)}", fontsize=10, color=st.TEXT)
                continue
            c = cells.loc[cid]
            ax = fig.add_subplot(gs[4 * ri, ci])
            draw_portrait(ax, inputs, cid, win)
            _portrait_axes(ax, cid, xl, yl, first_col=ci == 0)
            ax.set_title(f"{olabel} · {_wrap(arm_word, 34)}\n" + st.n_text(int(c["n_trials"]), int(c["n_flies"])),
                         fontsize=10, color=st.TEXT)
            if bool(c["powered"]):
                ax.annotate(_box(c, 46, compact=True), xy=(0, 0), xycoords="axes fraction",
                            xytext=(0, -46), textcoords="offset points", ha="left", va="top",
                            fontsize=st.FONT_MIN, color=st.TEXT)
            draw_companion(fig.add_subplot(gs[4 * ri + 2, ci]), inputs, cid, win, lims=lims)
    _key(fig, bot, fig_w)
    return fig


# --- public ----------------------------------------------------------------------------------------------

def draw(fig_id: str, inputs: dict):
    fig = _draw(fig_id, inputs)
    place_labels(fig)
    return fig


def _draw(fig_id: str, inputs: dict):
    if fig_id == "R1":
        return _draw_r1(inputs)
    if fig_id == "R2":
        return _draw_r2(inputs)
    if fig_id == "R3":
        return _draw_overlay("R3", inputs, "Odor10sP: do trained and control flies trace different abdomen–PER "
                                           "paths?")
    if fig_id == "R3b":
        return _draw_overlay("R3b", inputs, "3Oct July (batch-confounded): do trained and control flies trace "
                                            "different abdomen–PER paths?")
    if fig_id == "R4":
        return _draw_overlay("R4", inputs, "Do trials with a PER response trace a different abdomen–PER path?")
    if fig_id == "R5":
        return _draw_overlay("R5", inputs, "Do trials with an onset tuck trace a different abdomen–PER path?")
    if fig_id == "R6":
        return _draw_r6(inputs)
    raise KeyError(fig_id)


def make(fig_id: str, inputs: dict, out_dir: Path) -> Path:
    fig = draw(fig_id, inputs)
    return st.save(fig, Path(out_dir) / FIGURES[fig_id])


# --- R7: trajectory animation (optional) -------------------------------------------------------------------

def _ffmpeg_path() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    beside = Path(sys.executable).parent / "ffmpeg"
    return str(beside) if beside.exists() else None


def render_animation(inputs: dict, cell_ids: list[str], out_path, *, window=pp.WIN_CROSS_S, video_fps: int = 20,
                     step: int = 2, dpi: int = 100) -> int:
    """One portrait column per cell, each path drawing itself up to the current time, with a time cursor on the
    companion panel below; one video frame per ``step`` samples. Returns the number of frames written."""
    from matplotlib.animation import FFMpegWriter

    ffmpeg = _ffmpeg_path()
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg not found")
    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    z, cells = inputs["z"], inputs["cells"]
    win = (float(window[0]), float(window[1]))
    w = _window(inputs, win)
    t = z["t"][w]
    n = len(cell_ids)
    col_w, gap, left = 4.4, 1.7, 1.1
    fig_w = left + n * col_w + (n - 1) * gap + 1.2
    fig, gs, _, _ = _make_figure(
        fig_w, [4.2, 1.1, 2.3], ncols=n, col_w=col_w, gap=gap, left=left,
        footer="abdomen: median across trials; PER: mean across trials; no smoothing. Each path draws itself from "
               "the start of the window; the dot marks the current time.",
        with_key=True, title="Abdomen–PER trajectories over time",   # key margin: room under the companion's label
        subtitle="Each column is one cohort cell; its title gives the PER deflection and n. Same axes in every "
                 "column.")
    xl, yl = _extent(inputs, cell_ids, win)
    lims = shared_limits(inputs, cell_ids, win)
    clock = fig.text(0.99, 0.985, "", ha="right", va="top", fontsize=14, color=st.TEXT)
    paths_, dots, cursors = [], [], []
    for k, cid in enumerate(cell_ids):
        c = cells.loc[cid]
        i = z["row"][cid]
        color = color_of(c)
        ax = fig.add_subplot(gs[0, k])
        st.style_axes(ax)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel(PORTRAIT_X, fontsize=st.FONT_MIN)
        if k == 0:
            ax.set_ylabel(PORTRAIT_Y, fontsize=st.FONT_MIN)
        ax.set_title(_wrap(row_label(c), 44), fontsize=10, color=st.TEXT)
        ln, = ax.plot([], [], color=color, lw=2, zorder=3)
        dt_, = ax.plot([], [], color=color, ls="none", marker="o", ms=7, zorder=4)
        paths_.append((ln, z["x_median"][i][w], z["y_mean"][i][w]))
        dots.append(dt_)
        cx = fig.add_subplot(gs[2, k])
        draw_companion(cx, inputs, cid, win, lims=lims)
        cursors.append(cx.axvline(win[0], color=st.TEXT, lw=1.2, zorder=6))
    frames = list(range(0, len(t), max(int(step), 1)))
    writer = FFMpegWriter(fps=video_fps, codec="libx264", extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(out_path), dpi):
        for f in frames:
            clock.set_text(f"t = {t[f]:+.2f} s from odor onset")
            for (ln, x, y), dt_, cur in zip(paths_, dots, cursors):
                ln.set_data(x[:f + 1], y[:f + 1])
                ok = np.isfinite(x[:f + 1]) & np.isfinite(y[:f + 1])
                j = np.flatnonzero(ok)
                dt_.set_data([x[j[-1]]], [y[j[-1]]]) if j.size else dt_.set_data([], [])
                cur.set_xdata([t[f], t[f]])
            writer.grab_frame()
    plt.close(fig)
    return len(frames)
