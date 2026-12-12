"""M: figures M0-M6 (spec section 10, rules of section 18). Pure drawing: ``make(fig_id, inputs)``.

Inputs come from ``per_leadlag.plot_inputs``.  Every set name shown is the ``label`` column of the
tables (``per_leadlag.set_label``), so the three Sensitivity sets carry ``cd.SENSITIVITY_SET_LABELS``
(D1).  No twin axes: M0 stacks PER above abdomen.  ``fst.save`` (called by the CLI) refuses the
``ABD`` + ``GROUP["odor10sp"]`` pair in one panel.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style as fst  # noqa: E402
from per_analysis import leadlag_sim as sim  # noqa: E402

FIGURES = {"M0": "M0_changepoint_examples.png", "M1": "M1_simulation_recovery.png",
           "M2": "M2_primary_lags.png", "M3": "M3_lags_by_condition.png", "M4": "M4_xcorr_coupling.png",
           "M5": "M5_trial_peak_lags.png", "M6": "M6_vs_C3_G2.png"}
GROUP_KEY = {"starved": "odor10sp", "unstarved": "sensitivity", "3oct": "3oct_july",
             "trained": "trained", "control": "control"}
SENS_SETS = tuple(f"sensitivity_{w}" for w in cd.SENSITIVITY_SETS)
PRIMARY_SETS = ("odor10sp", "odor10sp_control", *SENS_SETS, "3oct_july")
POOLED_SETS = ("odor10sp", *SENS_SETS, "3oct_july")          # M4: control-only omitted
KINDS = ("tuck", "extension")
RES_MS = 50.0
FS = 9
PRE_NAIVE = "starved, after training vs unstarved, naive"
CONTROL_NOTE = "control only"
BAND_LABEL = "simultaneous within resolution (±50 ms)"
LAG_LABEL = "lag = abdomen onset − PER onset (ms); negative = abdomen first"
CORR_LABEL = "lag (ms); positive = abdomen follows the PER"
def caveats(dates: dict) -> str:
    """The footer's confounds; ``dates`` is ``per_leadlag.cohort_test_dates`` of M's trial table (Fix1212: the test
    dates and their shared days come from the data, never typed in)."""
    n = int(dates["n_shared_days"])
    shared = "no shared test day" if n == 0 else f"{n} shared test day{'s' if n > 1 else ''}"
    return ("Odor10sP has no pre-test (its pre-odor state is post-training). Confounds: fixed odor order, date "
            f"(Odor10sP tested {dates['odor10sp']}, Sensitivity {dates['sensitivity']}: {shared}), rig, "
            "glue (3Oct July = old glue), tuck detector validated on Odor10sP only. Unstarved Sensitivity = "
            "day-window flies only (09:40-16:20); Odor10sP sessions also start 11:53-16:08, so time of day is not "
            "mixed in.")


def set_color(set_id: str) -> str:
    if set_id in ("odor10sp", "odor10sp_control"):
        return fst.GROUP[GROUP_KEY["starved"]]
    if set_id in SENS_SETS:
        return fst.GROUP[GROUP_KEY["unstarved"]]
    if set_id == "3oct_july":
        return fst.GROUP[GROUP_KEY["3oct"]]
    raise KeyError(set_id)


def _wrap(s: str, w: int = 34) -> str:
    return "\n".join(textwrap.wrap(str(s), w, break_long_words=False, break_on_hyphens=False)) or str(s)


def _style(ax) -> None:
    fst.style_axes(ax)
    ax.tick_params(labelsize=FS)


def _label_of(df: pd.DataFrame, set_id: str) -> str:
    return str(df.loc[df["set"] == set_id, "label"].iloc[0])


def _ci_text(med, lo, hi, unit="ms") -> str:
    return f"{med:+.0f} {unit} [{lo:+.0f}, {hi:+.0f}]"


def _header(fig, title: str, subtitle: str, height: float) -> float:
    fst.figure_header(fig, title, subtitle)
    # figure_header places the subtitle at a fixed 94.5 % of the height, which on a tall figure sits inside the axes
    # area; pin it 0.45 in below the top edge instead (the title keeps matplotlib's 2 % margin, 0.45 in at most).
    fig.texts[-1].set_y(1.0 - 0.45 / height)
    if fig._suptitle is not None:
        fig._suptitle.set_y(1.0 - 0.1 / height)
        fig._suptitle.set_va("top")
    return 1.0 - 1.45 / height                               # top of the axes area (fraction)


def _footer(fig, h: float, y_in: float, inputs: dict) -> None:
    text = caveats(inputs["test_dates"])                                # dates never split at their hyphens
    fig.text(0.01, y_in / h, "\n".join(textwrap.wrap(text, 200, break_on_hyphens=False)), ha="left",
             va="bottom", fontsize=FS, color=fst.TEXT2)


def _legend(fig, handles, ncol=3, y=0.0):
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, fontsize=FS,
               bbox_to_anchor=(0.5, y))


def _grey_row(ax, y, half=0.5):
    ax.axhspan(y - half, y + half, color=fst.NULL, alpha=0.18, lw=0, zorder=0)


UNDER_GID = "label_on_reference"                       # a label that may sit on a reference line (it has a white box)


def _under_text(ax, x, y, text, **kw):
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, color=fst.TEXT2, zorder=5, gid=UNDER_GID,
            bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.5), **kw)


# --------------------------------------------------------------------------------------------- M0
def fig_examples(inputs: dict) -> plt.Figure:
    ex, ref, tr = inputs["examples"], inputs["refined"], inputs["traces"]
    pos = {k: i for i, k in enumerate(np.asarray(tr["keys"]).astype(str))}
    t_all = np.asarray(cd.T, dtype=float)
    fig = plt.figure(figsize=(17, 11.5))
    top = _header(fig, "Does the change-point fit put the onsets where the traces start to move?",
                  f"{len(ex)} examples drawn at random among kept pairs (one per fly). Top: PER distance (eye widths); "
                  f"bottom: abdomen bend (deg). Dashed = fitted flat-then-linear hinge; coloured vertical line = refined "
                  f"onset; dotted grey = PER detector onset (t = 0). ΔBIC = hinge vs flat-line fit; kept when ≥ 6. n = {len(ex)} events, {ex['trial_key'].nunique()} "
                  f"flies; lag = abdomen − PER, negative = abdomen first.", 11.5)
    gs = GridSpec(4, 3, figure=fig, top=top - 0.02, bottom=0.07, left=0.07, right=0.985, hspace=0.35, wspace=0.22,
                  height_ratios=[1, 1, 1, 1])
    for kind_i, kind in enumerate(KINDS):
        sub = ex[ex["kind"] == kind].head(3)
        for j, r in enumerate(sub.itertuples(index=False)):
            a_per = fig.add_subplot(gs[2 * kind_i, j])
            a_abd = fig.add_subplot(gs[2 * kind_i + 1, j], sharex=a_per)
            i = pos[str(r.trial_key)]
            for ax, sig, col, onset, ev_kind, key in (
                    (a_per, "per_eu", fst.PER, r.per_onset_ref_s, kind, "onset_s"),
                    (a_abd, "abd_bend", fst.ABD, r.abd_onset_ref_s, "abd_move", "onset_ref_s")):
                y = np.asarray(tr[sig][i], dtype=float)
                x = t_all - r.per_onset_s
                m = np.abs(x) <= 1.0
                ax.plot(x[m], y[m], color=col, lw=1.4)
                ev = ref[(ref["trial_key"] == r.trial_key) & (ref["kind"] == ev_kind) & ref["fit_ok"].astype(bool)]
                ev = ev[np.isclose(ev[key].astype(float), float(onset if key == "onset_ref_s" else r.per_onset_s),
                                   atol=1e-6)]
                if len(ev):
                    e = ev.iloc[0]
                    th = np.linspace(e["fit_t_start"], e["fit_t_end"], 60)
                    ax.plot(th - r.per_onset_s, e["fit_level"] + e["fit_slope"] * np.clip(th - e["onset_ref_s"], 0, None),
                            color=col, lw=1.6, ls="--")
                ax.axvline(onset - r.per_onset_s, color=col, lw=1.2)
                ax.axvline(0.0, color=fst.TEXT2, lw=0.9, ls=":")
                ax.set_xlim(-1, 1)
                _style(ax)
            a_per.set_title(f"{kind} · lag {r.lag_ms:+.0f} ms · ΔBIC PER {r.dbic_per:.0f} / abdomen {r.dbic_abd:.0f}", fontsize=10)
            plt.setp(a_per.get_xticklabels(), visible=False)
            a_per.set_ylabel("PER distance (eye widths)", fontsize=10)
            a_abd.set_ylabel("abdomen bend (deg)", fontsize=10)
            a_abd.set_xlabel("time from PER detector onset (s)", fontsize=10)
    return fig


# --------------------------------------------------------------------------------------------- M1
STAT_TITLE = {"A_median": "A: median per-event lag", "B_trial_median": "B: median of per-trial peaks",
              "B_coupling_peak": "B: pooled coupling peak"}
POOL_LABEL = {"odor10sp": "Odor10sP T + C testing", "sensitivity": "Sensitivity pre- and post-exposure"}


def _minus(s: str) -> str:
    return s.replace("-", "−")                           # typographic minus, as on the axes


def fig_sim_recovery(inputs: dict) -> plt.Figure:
    rec, gate = inputs["recovery"], inputs["gate"]
    passed = bool(gate.get("pass"))
    fig = plt.figure(figsize=(18, 6.6))
    noise = gate.get("noise", {})
    pool = " and ".join(POOL_LABEL.get(c, c) for c in gate.get("pool_cohorts", [])) or "?"
    seg = gate.get("b_segment_s")
    seg = _minus(f"{seg[0]:+.0f}..{seg[1]:+.0f} s") if seg else "?"
    top = _header(fig, f"Simulation gate {'PASSED' if passed else 'FAILED'}: does the analysis recover a known shift?",
                  f"Synthetic PER = real abdomen bend shifted by a known lag, × {gate.get('scale_eu_per_deg', float('nan')):.3g} "
                  f"eye widths/deg, plus AR(1) noise (φ {noise.get('phi', float('nan')):.2f}, σ "
                  f"{noise.get('sigma', float('nan')):.3f}). Pool: {pool} trials with a fitted abdomen move "
                  f"({gate.get('n_pool_flies', '?')} flies, {gate.get('n_pool_trials', '?')} trials); "
                  f"{gate.get('n_reps', '?')} replicates per shift of {gate.get('n_flies_rep', '?')} flies "
                  f"(≤ {gate.get('max_trials_per_fly', '?')} trials each). B:\u00a0{seg}, both speeds |d/dt| of a 0.1 s median. "
                  f"Gate: |bias| ≤ {gate.get('max_bias_frames', sim.MAX_BIAS_FRAMES)} frame at every shift, pooled "
                  f"coverage ≥ {gate.get('min_coverage', sim.MIN_COVERAGE):.0%}.", 6.6)
    gs = GridSpec(1, 4, figure=fig, top=top - 0.02, bottom=0.2, left=0.05, right=0.99, wspace=0.28)
    shifts = np.array(sim.SHIFTS)
    lim = max(abs(shifts)) + 0.8
    markers = ("o", "s", "^")
    mb = gate.get("max_bias_frames", sim.MAX_BIAS_FRAMES)
    cov_ax = fig.add_subplot(gs[0, 3])
    rec_axes = []
    for k, stat in enumerate(sim.GATED):
        col = fst.CATEGORICAL[:fst.ALL_PAIRS_SLOTS][k]
        g = rec[(rec["statistic"] == stat) & (rec["scope"] == "shift")].sort_values("true_lag_frames")
        ax = fig.add_subplot(gs[0, k])
        rec_axes.append(ax)
        ax.axhline(0, color=fst.TEXT2, lw=0.8)
        ax.axvline(0, color=fst.TEXT2, lw=0.8)
        ax.fill_between([-lim, lim], [-lim - mb, lim - mb], [-lim + mb, lim + mb], color=fst.NULL, alpha=0.3, lw=0)
        ax.plot([-lim, lim], [-lim, lim], color=fst.TEXT2, lw=1.0, ls="--")
        ax.errorbar(g["true_lag_frames"], g["mean_estimate_frames"], yerr=g["sd_frames"], fmt=markers[k], color=col,
                    mec=fst.TEXT, ms=6, capsize=3, lw=1.2)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(STAT_TITLE[stat], fontsize=10)
        ax.set_xlabel("true shift (frames, abdomen − PER)", fontsize=10)
        ax.set_ylabel("recovered lag (frames)", fontsize=10)
        _style(ax)
        cov_ax.plot(g["true_lag_frames"], g["coverage"], marker=markers[k], color=col, mec=fst.TEXT, ms=6, lw=1.2)
    cov_ax.axhline(sim.MIN_COVERAGE, color=fst.TEXT, lw=1.0, ls="--")
    cov_ax.axhline(0.95, color=fst.TEXT2, lw=1.0, ls=":")
    cov_ax.set_xlim(-lim, lim)
    cov_ax.set_ylim(0.0, 1.05)
    refs = [Line2D([], [], color=fst.TEXT, lw=1.0, ls="--", label=f"gate {sim.MIN_COVERAGE:.2f} (dashed)"),
            Line2D([], [], color=fst.TEXT2, lw=1.0, ls=":", label="nominal 0.95 (dotted)")]
    cov_ax.legend(handles=[Line2D([], [], marker=markers[k], color=fst.CATEGORICAL[:fst.ALL_PAIRS_SLOTS][k], mec=fst.TEXT,
                                  label=STAT_TITLE[st]) for k, st in enumerate(sim.GATED)] + refs,
                  loc="lower left", frameon=False, fontsize=FS)
    cov_ax.set_title("95 % CI coverage of the true shift", fontsize=10)
    cov_ax.set_xlabel("true shift (frames, abdomen − PER)", fontsize=10)
    cov_ax.set_ylabel("share of replicates covering the truth", fontsize=10)
    _style(cov_ax)
    key = [Line2D([], [], color=fst.TEXT2, lw=1.0, ls="--", label="identity (recovered = true)"),
           Patch(color=fst.NULL, alpha=0.3, label=f"grey band: ±{mb} frame around identity (gate on the bias)"),
           Line2D([], [], color=fst.TEXT2, marker="o", mec=fst.TEXT, ls="-", lw=1.2,
                  label="marker = mean, bar = SD over replicates")]
    left, right = rec_axes[0].get_position().x0, rec_axes[-1].get_position().x1
    fig.legend(handles=key, loc="lower center", ncol=3, frameon=False, fontsize=FS,
               bbox_to_anchor=((left + right) / 2, 0.075))
    sens = gate.get("sensitivity_stored_abd_speed")
    if sens:
        fig.text(0.05, 0.02, "\n".join(textwrap.wrap(_sensitivity_note(sens), 200)), ha="left", va="bottom",
                 fontsize=FS, color=fst.TEXT2)
    return fig


def _sensitivity_note(sens: dict) -> str:
    """One sentence for M1: the same gate with the spec's abd_speed (a sensitivity row, Task 10 ruling)."""
    num = lambda x: _minus(f"{x:.2f}")                   # noqa: E731
    parts = []
    for st in ("B_trial_median", "B_coupling_peak"):      # estimator A never sees a speed
        v = sens["statistics"][st]
        lo, hi = v["bias_range"]
        parts.append(f"{STAT_TITLE[st]} bias {num(lo)} to {num(hi)} frame, coverage {v['pooled_coverage']:.2f}")
    return (f"Sensitivity, not gated: the same gate with the data layer's abd_speed, the column spec section 10 names "
            f"(it adds a 0.1 s mean after |d/dt| that PER speed lacks), gives {'; '.join(parts)}; that gate would "
            f"{'pass' if sens['pass'] else 'fail'} ({sens['recovery_csv']}).")


# --------------------------------------------------------------------------------------------- M2
SHARE_LABEL = "share of PER events with an abdomen onset within 100 ms"


def _median_null_text(jrow) -> list[str]:
    """The observed median beside the interval-jitter null's 95 % range of the median."""
    if jrow is None or not bool(jrow["tested"]):
        return ["interval-jitter null: not tested"]
    med, lo, hi = jrow["obs_median_ms"], jrow["null_median_lo_ms"], jrow["null_median_hi_ms"]
    if not np.isfinite([med, lo, hi]).all():                     # pairs below the floor: the table has no median
        return [_wrap(f"jitter null: no median ({int(jrow['n_pairs'])} paired events, {int(jrow['n_pair_flies'])} "
                      f"flies)", 44)]
    where = ("inside" if lo <= med <= hi else
             f"outside by {min(abs(med - lo), abs(med - hi)):.1f} ms")
    return [_wrap(f"jitter null: 95 % range of the median [{lo:+.0f}, {hi:+.0f}] ms; the median is {where}", 44)]


def _share_text(jrow) -> list[str]:
    """The share test with its own n: every fit-ok PER event of the cell, paired or not, is the denominator."""
    if jrow is None or not bool(jrow["tested"]):
        return []
    return [_wrap(f"{SHARE_LABEL}: {100 * jrow['obs_sync']:.0f} % of {int(jrow['n_events'])} PER events "
                  f"({int(jrow['n_flies'])} flies) vs null {100 * jrow['null_sync_mean']:.0f} %, "
                  f"p (Holm) {jrow['p_holm']:.2g}", 44)]


def _m2_text(row, kind, sens_set, gt, jrow=None) -> str:
    if bool(row["underpowered"]):                                # no median, but the share test has its own n
        return "\n".join([str(row["verdict"]), *_share_text(jrow)])
    lines = [_ci_text(row["median_ms"], row["ci_lo_ms"], row["ci_hi_ms"]), str(row["verdict"]),
             f"{int(row['n'])} paired events, {int(row['n_flies'])} flies", *_median_null_text(jrow),
             *_share_text(jrow)]
    if sens_set is not None:
        g = gt[(gt["contrast"] == "starvation") & (gt["sensitivity_set"] == sens_set) & (gt["estimator"] == "A")
               & (gt["kind"] == kind)]
        if len(g) and bool(g.iloc[0]["tested"]):
            r = g.iloc[0]
            lines.append(_wrap(f"Odor10sP − this set: Δ {r['diff_ms']:+.1f} ms [{r['diff_lo_ms']:+.1f}, "
                               f"{r['diff_hi_ms']:+.1f}], {r['diff_basis']}, p (Holm) {r['p_holm']:.2g}", 44))
        else:
            lines.append("Odor10sP − this set: not tested")
    return "\n".join(lines)


M2_WIDTH_IN = 19.0
TEXT_PAD_IN = 0.15        # M2 right-hand text starts this far right of its panel's spine
TEXT_CLEAR_IN = 0.3       # and ends at least this far left of the next panel's spine or the figure's edge
ROW_MIN_IN = 1.8          # M2 row pitch: at least this, and the tallest right-hand text block + 0.3 in


def _text_extent_in(fig, texts) -> tuple[float, float]:
    """Width of the widest and height of the tallest of ``texts`` (FS), in inches, in the font this figure draws."""
    rend = fig.canvas.get_renderer()
    w = h = 0.0
    for s in texts:
        t = fig.text(0, 0, s, fontsize=FS)
        bb = t.get_window_extent(rend)
        t.remove()
        w, h = max(w, bb.width / fig.dpi), max(h, bb.height / fig.dpi)
    return w, h


def fig_primary(inputs: dict) -> plt.Figure:
    prim, dots, jit, gt = inputs["primary"], inputs["pairs"], inputs["jitter"], inputs["group_tests"]
    sets = [s for s in PRIMARY_SETS if (prim["set"] == s).any()]
    n = len(sets)
    notes = {}
    for kind in KINDS:
        for s in sets:
            row = prim[(prim["set"] == s) & (prim["kind"] == kind)].iloc[0]
            j = jit[(jit["set"] == s) & (jit["kind"] == kind)]
            notes[s, kind] = _m2_text(row, kind, s.split("_", 1)[1] if s in SENS_SETS else None, gt,
                                      j.iloc[0] if len(j) else None)
    width = M2_WIDTH_IN
    fig = plt.figure(figsize=(width, 10.0))
    # The right-hand text's length follows the data (3-digit counts) and the font: size the gap after each panel and
    # the row pitch from the text as this figure draws it, so it never runs into the next panel or the next row.
    extent = {k: _text_extent_in(fig, [notes[s, k] for s in sets]) for k in KINDS}
    h = max(ROW_MIN_IN, max(e[1] for e in extent.values()) + 0.3) * n + 4.4
    fig.set_size_inches(width, h)
    top = _header(fig, "Onset lag per set, each median beside what unrelated movements give (interval-jitter null)",
                  "Estimator A: per-event lag (abdomen onset − PER onset), change-point refined; PER events −10..+10 s around "
                  "odor onset, odors shared by all sets. Diamond = median, 95 % CI (flies resampled, then events); dots = "
                  "paired events (axis clipped at ±1000 ms). Grey box = 95 % range of the median under the interval-jitter "
                  "null (PER onsets jittered within 1 s bins): a median inside it is what coarse timing alone gives.", h)
    left_in = 0.17 * width
    gap_in, right_in = (TEXT_PAD_IN + extent[k][0] + TEXT_CLEAR_IN for k in KINDS)
    ax_w = (width - left_in - gap_in - right_in) / 2
    gs = GridSpec(1, 2, figure=fig, top=top - 0.02, bottom=2.6 / h, left=left_in / width, right=1 - right_in / width,
                  wspace=gap_in / ax_w)
    rng = np.random.default_rng(0)
    axes = []
    for c, kind in enumerate(KINDS):
        ax = fig.add_subplot(gs[0, c], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.axvspan(-RES_MS, RES_MS, color=fst.NULL, alpha=0.18, lw=0, zorder=0)
        ax.axvline(0, color=fst.TEXT2, lw=0.9)
        for i, s in enumerate(sets):
            row = prim[(prim["set"] == s) & (prim["kind"] == kind)].iloc[0]
            under = bool(row["underpowered"])
            col = fst.NULL if under else set_color(s)
            hollow = s == "odor10sp_control"
            d = dots[(dots["set"] == s) & (dots["kind"] == kind)]
            x = d["lag_ms"].to_numpy(float)
            x = x[np.abs(x) <= 1000]
            if under:
                _grey_row(ax, i)
            if len(x):
                ax.scatter(x, i + rng.uniform(-0.3, 0.3, len(x)), s=9, color=col, alpha=0.3, lw=0, zorder=2)
            if under:
                _under_text(ax, 0.0, i, str(row["verdict"]))
            else:
                j = jit[(jit["set"] == s) & (jit["kind"] == kind)]
                if len(j) and bool(j.iloc[0]["tested"]):
                    lo, hi = j.iloc[0]["null_median_lo_ms"], j.iloc[0]["null_median_hi_ms"]
                    ax.barh(i, hi - lo, left=lo, height=0.5, color=fst.NULL, alpha=0.45, lw=0, zorder=1)
                ax.plot([row["ci_lo_ms"], row["ci_hi_ms"]], [i, i], color=col, lw=2.6, zorder=4)
                ax.plot(row["median_ms"], i, marker="D", ms=9, color=col, mfc="white" if hollow else col, mew=1.8,
                        zorder=5)
            ax.text(1 + TEXT_PAD_IN / ax_w, i, notes[s, kind], transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=FS, color=fst.TEXT)
        ax.set_xlim(-1000, 1000)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_title(f"{kind} onsets", fontsize=11, pad=8)
        ax.set_xlabel(LAG_LABEL, fontsize=10)
        _style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=fst.GRID, lw=0.6)
    ticks = []
    for s in sets:
        lab = _wrap(_label_of(prim, s), 36)
        if s == "sensitivity_pre":
            lab += f"\n({PRE_NAIVE})"
        ticks.append(lab)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(ticks, fontsize=FS)
    axes[0].set_ylabel("analysis set", fontsize=10)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    fig.text(0.01, 1.15 / h, "\n".join(textwrap.wrap(
        f"Right-hand text. Paired events: PER events with an abdomen onset within ±1 s; they carry the dots, the median "
        f"and its jitter-null range. Share test: of every fit-ok PER event −10..+10 s, paired or not (its own n, so it "
        f"runs even where the pairs are too few for a median), the share whose paired abdomen onset lies within 100 ms, "
        f"against the same jitter null; p (Holm) across the {len(jit)} rows of M_jitter_null.csv. Odor10sP − this set: "
        f"odor-adjusted median difference [95 % CI], fly-level label permutation on ranks, p (Holm) across the "
        f"{len(gt)} rows of M_group_tests.csv.", 200)),
        ha="left", va="bottom", fontsize=FS, color=fst.TEXT)
    _footer(fig, h, 0.65, inputs)
    _legend(fig, [Line2D([], [], marker="o", ls="", color=fst.TEXT2, alpha=0.5, ms=5, label="single paired events"),
                  Line2D([], [], marker="D", ls="-", color=fst.TEXT2, ms=8, lw=2.6,
                         label="median (diamond) and 95 % CI (control-only row: hollow)"),
                  Patch(color=fst.NULL, alpha=0.45, label="interval-jitter null: 95 % range of the median (grey box)"),
                  Patch(color=fst.NULL, alpha=0.18, label=BAND_LABEL),
                  Patch(color=fst.NULL, alpha=0.18, label="grey row = underpowered (< 8 flies or < 20 events)")],
            ncol=3, y=0.005)
    return fig


# --------------------------------------------------------------------------------------------- M3
SPLIT_TITLE = {"cohort_phase": "Cohort and phase", "training": "Odor10sP: trained vs control",
               "window": "Window around odor onset", "odor": "Odor (shared by all sets)"}
# the data layer's window codes (cd.window_of) in words; their times come from the table's per_onset_* columns
WINDOW_WORDS = {"before": "before odor", "onset_0_3": "start of odor", "during": "rest of odor", "after": "after odor"}
WHOLE_TRACE = (-cd.PRE_S, cd.POST_S)


def _span_text(a: float, b: float) -> str:
    return _minus(f"{float(a):g} to {float(b):g} s")


def _row_span(rows: pd.DataFrame) -> tuple[float, float, int]:
    """The PER-onset span a block of M3 rows counts: (from, to, number of distinct spans)."""
    a = rows["per_onset_from_s"].to_numpy(float)
    b = rows["per_onset_to_s"].to_numpy(float)
    return float(np.nanmin(a)), float(np.nanmax(b)), len(set(zip(a, b)))


def _block_header(split: str, rows: pd.DataFrame) -> str:
    lo, hi, n_spans = _row_span(rows)
    span = f"PER onsets {_span_text(lo, hi)}"
    if n_spans > 1:
        span += ", by window"
    elif (lo, hi) == WHOLE_TRACE:
        span += " (whole trace)"
    return f"{SPLIT_TITLE[split]}\n{span}"


def _level_text(split: str, r) -> str:
    if split != "window":
        return str(r.level)
    word = WINDOW_WORDS.get(r.level, str(r.level))
    ok = np.isfinite([r.per_onset_from_s, r.per_onset_to_s]).all()
    return f"{word} ({_span_text(r.per_onset_from_s, r.per_onset_to_s)})" if ok else word


def _m3_subtitle(cond: pd.DataFrame) -> str:
    whole = f"the whole trace ({_span_text(*WHOLE_TRACE)})"
    odor = cond[cond["split"] == "odor"]
    if len(odor):
        lo, hi, _ = _row_span(odor)
        spans = (f"Spans differ by block: the odor rows count PER onsets {_span_text(lo, hi)} from odor onset (as M2), "
                 f"every other row {whole}, so the odor rows do not add up to the cohort rows.")
    else:
        spans = f"Every row counts PER onsets in {whole}."
    return ("Exploratory splits of estimator A (abdomen − PER onset lag, change-point refined): point = median, bar = "
            "95 % CI (flies resampled, then events), n paired events and flies beside each row. " + spans +
            " Unstarved Sensitivity shown as pre, post and pooled (D1).")


def fig_by_condition(inputs: dict) -> plt.Figure:
    cond = inputs["conditions"]
    splits = [s for s in SPLIT_TITLE if (cond["split"] == s).any()]
    base = cond[cond["kind"] == KINDS[0]]
    rows = []
    for sp in splits:
        rows.append(("header", sp, None))
        for r in base[base["split"] == sp].itertuples(index=False):
            rows.append(("row", sp, (r.set, r.level)))
    n = len(rows)
    h = 0.42 * n + 3.2
    fig = plt.figure(figsize=(17, h))
    ok = cond[~cond["underpowered"].astype(bool)]
    lo = float(ok["ci_lo_ms"].min()) if len(ok) else -150.0
    hi = float(ok["ci_hi_ms"].max()) if len(ok) else 150.0
    pad = 0.08 * max(hi - lo, 100.0)
    xlim = (min(lo - pad, -100.0), max(hi + pad, 100.0))
    top = _header(fig, "Is the lag the same across cohort, phase, training, window and odor?", _m3_subtitle(cond), h)
    gs = GridSpec(1, 2, figure=fig, top=top - 0.02, bottom=1.7 / h, left=0.25, right=0.84, wspace=0.55)
    axes = []
    for c, kind in enumerate(KINDS):
        ax = fig.add_subplot(gs[0, c], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.axvspan(-RES_MS, RES_MS, color=fst.NULL, alpha=0.18, lw=0, zorder=0)
        ax.axvline(0, color=fst.TEXT2, lw=0.9)
        sub = cond[cond["kind"] == kind]
        for y, (typ, sp, key) in enumerate(rows):
            if typ == "header":
                continue
            r = sub[(sub["split"] == sp) & (sub["set"] == key[0]) & (sub["level"] == key[1])].iloc[0]
            if bool(r["underpowered"]):
                _grey_row(ax, y, 0.45)
                _under_text(ax, 0.5 * (xlim[0] + xlim[1]), y, str(r["verdict"]))
                continue
            col = set_color(key[0])
            ax.plot([r["ci_lo_ms"], r["ci_hi_ms"]], [y, y], color=col, lw=2.4, zorder=3)
            ax.plot(r["median_ms"], y, marker="o", ms=7, color=col, mfc="white" if key[1] == "control" else col, mew=1.6,
                    zorder=4)
            ax.text(1.02, y, f"{int(r['n'])} events, {int(r['n_flies'])} flies", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=FS, color=fst.TEXT)
        ax.set_xlim(*xlim)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_title(f"{kind} onsets", fontsize=11, pad=8)
        ax.set_xlabel("median lag, abdomen onset − PER onset (ms)", fontsize=10)
        _style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=fst.GRID, lw=0.6)
    labels = []
    for typ, sp, key in rows:
        if typ == "header":
            labels.append(_block_header(sp, cond[cond["split"] == sp]))
        else:
            r = base[(base["split"] == sp) & (base["set"] == key[0]) & (base["level"] == key[1])].iloc[0]
            labels.append(f"{r.label}\n{_level_text(sp, r)}")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(labels, fontsize=FS)
    for t, (typ, _, _) in zip(axes[0].get_yticklabels(), rows):
        if typ == "header":
            t.set_fontweight("bold")
    axes[0].set_ylabel("condition (cohort · level)", fontsize=10)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    _footer(fig, h, 0.65, inputs)
    _legend(fig, [Patch(color=fst.NULL, alpha=0.18, label=BAND_LABEL),
                  Line2D([], [], marker="o", ls="-", mfc="white", color=fst.TEXT2, label="hollow = control flies"),
                  Patch(color=fst.NULL, alpha=0.18,
                        label="grey row = underpowered (< 8 flies or < 20 events; no estimate)")], ncol=3, y=0.005)
    return fig


# --------------------------------------------------------------------------------------------- M4
def _curve(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(float)


def fig_xcorr(inputs: dict) -> plt.Figure:
    pooled, peaks, clusters = inputs["pooled"], inputs["peaks"], inputs["clusters"]
    sets = [s for s in POOLED_SETS if (pooled["set"] == s).any()]
    k = len(sets)
    h = 12.5
    fig = plt.figure(figsize=(4.2 * k + 1.6, h))
    top = _header(fig, "Do abdomen and PER speed move together, and at what lag?",
                  "Estimator B: prewhitened 40 fps speed cross-correlation, r(k) = corr(PER speed[t], abdomen speed[t + k]), "
                  "−10..+10 s around odor onset, pooled over trials (band = 95 % CI, flies resampled). Coupling = observed − "
                  "matched-shuffle null (other fly, same odor and phase; 20 partners). Bars = clusters with p (Holm) < 0.05 "
                  "(cluster permutation; \"differs somewhere\", not an onset). Unstarved Sensitivity: pre, post, pooled (D1).", h)
    axes = fig.subplots(3, k, sharex=True, sharey="row", squeeze=False,
                        gridspec_kw=dict(top=top - 0.05, bottom=0.16, left=0.07, right=0.99, hspace=0.18, wspace=0.12))
    for c, s in enumerate(sets):
        span = pooled[(pooled["segment"] == "span") & (pooled["set"] == s)]
        lab = _label_of(span, s)
        a0, a1, a2 = axes[0, c], axes[1, c], axes[2, c]
        a0.set_title(_wrap(lab, 30), fontsize=10)
        lag = _curve(span, "lag_ms")
        under = bool(span["underpowered"].iloc[0])
        for ax in (a0, a1, a2):
            ax.axvspan(-RES_MS, RES_MS, color=fst.NULL, alpha=0.15, lw=0, zorder=0)
            ax.axvline(0, color=fst.TEXT2, lw=0.8)
            ax.axhline(0, color=fst.TEXT2, lw=0.8)
        if under:
            n_t, n_f = int(span["n_trials"].iloc[0]), int(span["n_flies"].iloc[0])
            _under_text(a0, 0.5, 0.5, f"underpowered (n = {n_t} trials, {n_f} flies)", transform=a0.transAxes)
            for ax in (a1, a2):
                _under_text(ax, 0.5, 0.5, "no estimate (underpowered)", transform=ax.transAxes)
            for ax in (a0, a1, a2):
                ax.set_facecolor((0.6, 0.6, 0.6, 0.18))
        else:
            col = set_color(s)
            a0.fill_between(lag, _curve(span, "null_lo"), _curve(span, "null_hi"), color=fst.NULL, alpha=0.35, lw=0)
            a0.plot(lag, _curve(span, "null"), color=fst.NULL, lw=1.6)
            a0.fill_between(lag, _curve(span, "obs_lo"), _curve(span, "obs_hi"), color=col, alpha=0.22, lw=0)
            a0.plot(lag, _curve(span, "obs"), color=col, lw=1.8)
            a1.fill_between(lag, _curve(span, "coupling_lo"), _curve(span, "coupling_hi"), color=col, alpha=0.22, lw=0)
            a1.plot(lag, _curve(span, "coupling"), color=col, lw=1.8)
            pk = peaks[(peaks["segment"] == "span") & (peaks["set"] == s) & (peaks["statistic"] == "coupling_peak")]
            if len(pk) and np.isfinite(pk.iloc[0]["lag_ms"]):
                p = pk.iloc[0]
                a1.plot([p["ci_lo_ms"], p["ci_hi_ms"]], [0.04, 0.04], transform=a1.get_xaxis_transform(), color=col, lw=2.4)
                a1.plot(p["lag_ms"], 0.04, marker="^", ms=8, color=col, transform=a1.get_xaxis_transform())
                a1.text(0.02, 0.97, f"peak {p['lag_ms']:+.0f} ms\n[{p['ci_lo_ms']:+.0f}, {p['ci_hi_ms']:+.0f}]\n"
                                    f"{_wrap(p['verdict'], 16)}",
                        transform=a1.transAxes, ha="left", va="top", fontsize=FS, color=fst.TEXT,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))      # left of x = 0, clear of the peak
            cl = clusters[(clusters["segment"] == "span") & (clusters["set"] == s) & (clusters["p_holm"] < 0.05)]
            for r in cl.itertuples(index=False):
                a1.plot([r.start_ms - 12.5, r.stop_ms + 12.5], [0.11, 0.11], transform=a1.get_xaxis_transform(), color=col,
                        lw=5, solid_capstyle="butt")
                a1.text(0.5 * (r.start_ms + r.stop_ms), 0.14, f"p (Holm) {r.p_holm:.2g}", transform=a1.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=FS, color=fst.TEXT,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
            if not len(cl):
                a1.text(0.97, 0.03, "no cluster p (Holm) < 0.05", transform=a1.transAxes, ha="right", va="bottom",
                        fontsize=FS, color=fst.TEXT2)
            for seg, ls in (("before", "--"), ("odor10", "-")):
                sg = pooled[(pooled["segment"] == seg) & (pooled["set"] == s)]
                if len(sg) and not bool(sg["underpowered"].iloc[0]):
                    a2.fill_between(lag, _curve(sg, "coupling_lo"), _curve(sg, "coupling_hi"), color=col, alpha=0.1, lw=0)
                    a2.plot(lag, _curve(sg, "coupling"), color=col, lw=1.8, ls=ls)
            a0.text(0.03, 0.03, f"{int(span['n_trials'].iloc[0])} trials, {int(span['n_flies'].iloc[0])} flies",
                    transform=a0.transAxes, fontsize=FS, color=fst.TEXT, va="bottom")
        for r_i, ax in enumerate((a0, a1, a2)):
            _style(ax)
            ax.set_xlim(-1000, 1000)
            ax.set_xlabel(CORR_LABEL, fontsize=10)
            if r_i < 2:
                plt.setp(ax.get_xticklabels(), visible=False)
                ax.set_xlabel("")
    axes[2, 0].set_xlabel(CORR_LABEL, fontsize=10)
    for c in range(k):
        axes[2, c].set_xlabel(CORR_LABEL, fontsize=10)
    axes[0, 0].set_ylabel("correlation r, whole span", fontsize=10)
    axes[1, 0].set_ylabel("coupling r (obs. − null), whole span", fontsize=10)
    axes[2, 0].set_ylabel("coupling r: before vs odor", fontsize=10)
    _legend(fig, [Line2D([], [], color=fst.TEXT, lw=1.8, label="observed / coupling (set colour, band = 95 % CI)"),
                  Line2D([], [], color=fst.NULL, lw=1.8, label="matched-shuffle null (grey, band = 95 % of draws)"),
                  Line2D([], [], color=fst.TEXT, lw=1.8, ls="--", label="before odor"),
                  Line2D([], [], color=fst.TEXT, lw=1.8, label="first 10 s of odor"),
                  Line2D([], [], marker="^", ls="-", color=fst.TEXT, lw=2.4, ms=8,
                         label="coupling-peak lag (triangle) with 95 % CI (bar), row 2"),
                  Line2D([], [], color=fst.TEXT, lw=5, solid_capstyle="butt",
                         label="cluster with p (Holm) < 0.05 (thick bar), row 2"),
                  Patch(color=fst.NULL, alpha=0.15, label=BAND_LABEL)], ncol=3, y=0.0)
    _footer(fig, h, 0.75, inputs)
    return fig


# --------------------------------------------------------------------------------------------- M5
def fig_trial_peaks(inputs: dict) -> plt.Figure:
    tp, pk = inputs["trial_peaks"], inputs["peaks"]
    sets = [s for s in PRIMARY_SETS if (pk["set"] == s).any()]
    cols = 3
    nr = int(np.ceil(len(sets) / cols))
    h = 4.6 * nr + 2.85                     # 0.25 in more at the bottom: the footer's dates are read off the data
    fig = plt.figure(figsize=(17, h))
    top = _header(fig, "At what lag does each trial's speed correlation peak?",
                  "Estimator B per trial: lag of the maximum of the prewhitened PER-vs-abdomen speed correlogram (−10..+10 s "
                  "around odor onset; sub-frame parabolic peak). Line = median over trials with 95 % CI (flies resampled); "
                  "grey band = ±50 ms; dashed = uniform reference (no preferred lag). Share of peaks at the ±1 s window "
                  "edge is written in each panel. Unstarved Sensitivity: pre, post, pooled (D1).", h)
    gs = GridSpec(nr, cols, figure=fig, top=top - 0.04, bottom=1.75 / h, left=0.06, right=0.99, hspace=0.5, wspace=0.18)
    bins = np.arange(-1000, 1001, 50)
    axes = []
    for i, s in enumerate(sets):
        ax = fig.add_subplot(gs[i // cols, i % cols], sharey=axes[0] if axes else None)
        axes.append(ax)
        med = pk[(pk["segment"] == "span") & (pk["set"] == s) & (pk["statistic"] == "trial_peak_median")].iloc[0]
        lab = str(med["label"])
        ax.set_title(_wrap(lab, 38), fontsize=10)
        ax.axvspan(-RES_MS, RES_MS, color=fst.NULL, alpha=0.18, lw=0, zorder=0)
        ax.axvline(0, color=fst.TEXT2, lw=0.8)
        if bool(med["underpowered"]):
            ax.set_facecolor((0.6, 0.6, 0.6, 0.18))
            _under_text(ax, 0.5, 0.5, str(med["verdict"]), transform=ax.transAxes)
        else:
            col = set_color(s)
            v = tp[tp["set"] == s]["peak_lag_ms"].to_numpy(float)
            v = v[np.isfinite(v)]
            ax.hist(v, bins=bins, color=col, alpha=0.8, edgecolor="white", lw=0.6)
            ax.axhline(len(v) / (len(bins) - 1), color=fst.NULL, lw=1.4, ls="--")
            ax.text(0.98, 0.97, "uniform reference (dashed)", transform=ax.transAxes, ha="right", va="top", fontsize=FS,
                    color=fst.TEXT2)
            ax.plot([med["ci_lo_ms"], med["ci_hi_ms"]], [0.03, 0.03], transform=ax.get_xaxis_transform(), color=fst.TEXT,
                    lw=3)
            ax.plot(med["lag_ms"], 0.03, marker="D", ms=8, color=fst.TEXT, transform=ax.get_xaxis_transform())
            ax.text(0.02, 0.97, f"median {_ci_text(med['lag_ms'], med['ci_lo_ms'], med['ci_hi_ms'])}\n"
                                f"{int(med['n_trials'])} trials, {int(med['n_flies'])} flies\n"
                                f"{100 * float(med['frac_edge']):.0f} % of peaks at the window edge",
                    transform=ax.transAxes, ha="left", va="top", fontsize=FS, color=fst.TEXT)
        ax.set_xlim(-1000, 1000)
        ax.set_xlabel(CORR_LABEL, fontsize=10)
        ax.set_ylabel("number of trials", fontsize=10)
        _style(ax)
    _footer(fig, h, 0.65, inputs)
    _legend(fig, [Patch(color=fst.NULL, alpha=0.18, label=BAND_LABEL),
                  Line2D([], [], color=fst.NULL, ls="--", lw=1.4, label="uniform reference (no preferred lag)"),
                  Line2D([], [], marker="D", ls="-", color=fst.TEXT, lw=3, label="median (diamond) and 95 % CI")], ncol=3, y=0.005)
    return fig


# --------------------------------------------------------------------------------------------- M6
def _panel_groups(vs: pd.DataFrame) -> list[str]:
    sens = [cd.SENSITIVITY_SET_LABELS[w] for w in cd.SENSITIVITY_SETS]
    return [g for g in ("Odor10sP Trained", "Odor10sP Control", *sens) if (vs["group"] == g).any()]


def _group_color(g: str) -> str:
    return set_color("odor10sp") if g.startswith("Odor10sP") else set_color("sensitivity_pre")


def _n_line(vs: pd.DataFrame, g: str, ref_g: str, *, with_g2: bool) -> str:
    """n trials and flies of M's (b)/(c) curve (and G2's trials) for one group, from M_vs_C3_G2.csv."""
    m = vs[(vs["group"] == g) & vs["source"].str.startswith("M (40 Hz")]
    out = ["M: n/a"]
    if len(m):
        out = [f"M: {int(m.iloc[0]['n'])} trials, {int(m.iloc[0]['n_flies'])} flies"]
    if with_g2:
        g2 = vs[(vs["group"] == ref_g) & vs["source"].str.startswith("G2")]
        out.append(f"G2: {int(g2.iloc[0]['n'])} trials, flies not in its csv" if len(g2) else "G2: n/a")
    return "\n".join(out)


def fig_vs_c3_g2(inputs: dict) -> plt.Figure:
    vs, curves = inputs["vs"], inputs["curves"]
    groups = _panel_groups(vs)
    rows_a = ["Odor10sP Trained", "Odor10sP Control", "Unstarved (reference)", *groups[2:]]
    ng = len(groups)
    h = 21.0
    fig = plt.figure(figsize=(4.4 * max(ng, 5) + 1.2, h))
    top = _header(fig, "Does the 40 fps lead-lag analysis agree with the earlier C3 and G2 results?",
                  "(a) Median onset lag: C3 (curl onsets) vs M detector (M det) vs M refined (M ref) onsets (95 % CI, flies resampled); C's "
                  "unstarved group includes Pair, so the sets differ; M shows the three Sensitivity sets (D1). (b) G2 10 Hz "
                  "raw (dashed) vs M 40 Hz raw (solid). (c) M prewhitened coupling. n: events and flies of M and C3 beside "
                  "each row in (a); trials and flies of M, and G2 trials, under each panel in (b), (c).", h)
    gs = GridSpec(3, max(ng, 5), figure=fig, top=top - 0.05, bottom=0.1, left=0.2, right=0.99, hspace=0.62, wspace=0.12,
                  height_ratios=[1.9, 1, 1])
    n_col = max(ng, 5)
    half = max(n_col // 2, 1)
    axa = []
    for c, kind in enumerate(KINDS):
        ax = fig.add_subplot(gs[0, c * half:(c + 1) * half if c == 0 else n_col - 1],
                             sharey=axa[0] if axa else None)
        axa.append(ax)
        sub = vs[vs["kind"] == kind]
        for i, g in enumerate(rows_a):
            ax.axhline(i, color=fst.GRID, lw=0.6, zorder=0)
            for off, source_key, marker, filled in ((-0.25, "C3", "o", False), (0.0, "M detector", "s", False),
                                                    (0.25, "M refined", "o", True)):
                r = sub[sub["source"].str.startswith(source_key) & (sub["comparison"] == g)]
                if not len(r) or not np.isfinite(r.iloc[0]["median_ms"]):
                    continue
                r = r.iloc[0]
                col = fst.TEXT2 if source_key == "C3" else _group_color(g)
                ax.plot(r["median_ms"], i + off, marker=marker, ms=8, color=col, mfc="white" if not filled else col, mew=1.6,
                        ls="")
                if np.isfinite(r.get("ci_lo_ms", np.nan)):
                    ax.plot([r["ci_lo_ms"], r["ci_hi_ms"]], [i + off] * 2, color=col, lw=2)
        ax.axvline(0, color=fst.TEXT2, lw=0.9)
        ax.axvspan(-RES_MS, RES_MS, color=fst.NULL, alpha=0.18, lw=0, zorder=0)
        ax.set_ylim(len(rows_a) - 0.5, -0.5)
        ax.set_yticks(range(len(rows_a)))
        n_txt = []
        for g in rows_a:
            parts = []
            for kk in KINDS:
                bits = []
                for tag, src, key in (("M det", "M detector", "comparison"), ("M ref", "M refined", "comparison"),
                                       ("C3", "C3", "comparison")):
                    r = vs[(vs["kind"] == kk) & vs["source"].str.startswith(src) & (vs[key] == g)]
                    if len(r):
                        bits.append(f"{tag} {int(r.iloc[0]['n'])} events / {int(r.iloc[0]['n_flies'])} flies")
                if bits:
                    parts.append(f"{kk}: " + "; ".join(bits[:2]) + ("\n    " + "; ".join(bits[2:]) if bits[2:] else ""))
            n_txt.append(_wrap(g, 30) + ("\n" + "\n".join(parts) if parts else ""))
        ax.set_yticklabels(n_txt, fontsize=FS)
        if c:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(f"(a) {kind} onsets", fontsize=10)
        ax.set_xlabel("median lag, abdomen − PER (ms); negative = abdomen first", fontsize=10)
        ax.set_ylabel("comparison group", fontsize=10)
        _style(ax)
        ax.yaxis.grid(False)
    key = fig.add_subplot(gs[0, n_col - 1])
    key.axis("off")
    key.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", color=fst.TEXT2, label="C3 (curl onsets)"),
                        Line2D([], [], marker="s", ls="", mfc="white", color=fst.TEXT, label="M detector onsets"),
                        Line2D([], [], marker="o", ls="", color=fst.TEXT, label="M refined onsets (+ 95 % CI)"),
                        Patch(color=fst.NULL, alpha=0.18, label=BAND_LABEL),
                        Line2D([], [], ls="", label="no marker = underpowered or\nnot estimable (< 8 flies, < 20 events)")],
               loc="center", frameon=False, fontsize=FS)
    ax_r = {}
    for row, (title, ylab) in enumerate((("(b) raw correlogram", "correlation r (raw speeds)"),
                                         ("(c) prewhitened coupling", "coupling r (observed − null)")), start=1):
        for i, g in enumerate(groups):
            ax = fig.add_subplot(gs[row, i], sharey=ax_r.get(row))
            ax_r.setdefault(row, ax)
            col = _group_color(g)
            cur = curves[curves["group"] == g]
            ref_g = "Sensitivity" if g.startswith("Sensitivity") else g
            if row == 1:
                m = cur[cur["source"].str.startswith("M (40 Hz, raw")]
                g2 = curves[(curves["group"] == ref_g) & curves["source"].str.startswith("G2")]
                if len(g2):
                    ax.plot(g2["lag_ms"], g2["r"], color=col, lw=1.8, ls="--")
                ax.plot(m["lag_ms"], m["r"], color=col, lw=1.8)
            else:
                m = cur[cur["source"].str.startswith("M (40 Hz, prewhitened")]
                ax.plot(m["lag_ms"], m["r"], color=col, lw=1.8)
            ax.axvline(0, color=fst.TEXT2, lw=0.8)
            ax.axhline(0, color=fst.TEXT2, lw=0.8)
            ax.axvspan(-RES_MS, RES_MS, color=fst.NULL, alpha=0.15, lw=0, zorder=0)
            ax.set_xlim(-1000, 1000)
            ax.set_title(_wrap(g, 30), fontsize=10)
            ax.set_xlabel(CORR_LABEL + "\n" + _n_line(vs, g, ref_g, with_g2=row == 1), fontsize=10)
            ax.set_ylabel(ylab, fontsize=10)
            _style(ax)
            if i:
                plt.setp(ax.get_yticklabels(), visible=False)
            if i == 0:
                ax.text(0.03, 1.12, title, transform=ax.transAxes, fontsize=FS + 1, fontweight="bold", color=fst.TEXT)
    _legend(fig, [Line2D([], [], color=fst.TEXT, lw=1.8, ls="--", label="G2 (10 Hz, raw, whole trial; Sensitivity: one curve)"),
                  Line2D([], [], color=fst.TEXT, lw=1.8, label="M (40 Hz)")], ncol=2, y=0.0)
    _footer(fig, h, 0.6, inputs)
    return fig


_DRAW = {"M0": fig_examples, "M1": fig_sim_recovery, "M2": fig_primary, "M3": fig_by_condition, "M4": fig_xcorr,
         "M5": fig_trial_peaks, "M6": fig_vs_c3_g2}


def make(fig_id: str, inputs: dict) -> plt.Figure:
    if fig_id not in _DRAW:
        raise KeyError(f"unknown figure {fig_id!r}; choose from {', '.join(FIGURES)}")
    return _DRAW[fig_id](inputs)
