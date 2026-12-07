"""Trained-vs-control mean traces, one figure per odor *presentation*.

Same figure as ``Matrix-PER-Reactions-Model/Training_vs_Control/`` — trained
and control cohort means with SEM bands, baseline-subtracted, odor window
shaded — but the two presentations of a repeated odor get their own figures
instead of being collapsed to the first.

That matters for the v2 testing schedule, where the trained odor is presented
twice (``testing_1`` and ``testing_8``) with every other odor in between: the
second presentation is the one that shows whether the response survived the
rest of the panel. ``dataset_means_specific_flies`` keeps only the first, so
it cannot draw it.

Odor names come from the same pipeline the reaction matrices use — per-dataset
``odor_remap`` from the config, so ACV reads "Isoamyl Acetate (1%)" — and a
repeated odor is suffixed " 1" / " 2" in presentation order, matching the
reaction-matrix column labels exactly.

Usage::

    python scripts/analysis/dataset_mean_traces_tvc.py \
        --wide-csv /home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys/all_envelope_rows_wide_combined_base.parquet \
        --train-dataset 3Oct-Training-24-0.1 \
        --control-dataset 3Oct-Control-24-0.1 \
        --config config/config_new.yaml \
        --flagged-flies-csv /home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys/flagged-flys-truth.csv \
        --out-dir /home/ramanlab/Documents/cole/Results/Figures/3Oct-24-0.1_mean_traces/Training_vs_Control
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fbpipe.analysis.traces import baseline_correct, read_wide_table  # noqa: E402
from fbpipe.utils.nanstats import nan_pad_stack  # noqa: E402
from scripts.analysis.dataset_means_specific_flies import (  # noqa: E402
    CTRL_BAND_COLOR,
    CTRL_LINE_COLOR,
    DPI,
    MAX_TIME_S,
    Y_LABEL,
    _mean_sem_trace,
    _mean_trace,
    _plot_training_vs_control_for_odor,
    _safe_odor_filename,
    _shared_ylim_from_means,
    _trace_odor_color,
    default_arm_title,
)
from scripts.analysis.rig_batch_breakdowns import batch_of, rig_of  # noqa: E402
from scripts.analysis.mean_trace_score import (  # noqa: E402
    annotate_mean_scores,
    model_settings_from_config,
    score_group_means,
)
from scripts.analysis.envelope_visuals import (  # noqa: E402
    _canon_dataset,
    _display_label_ci,
    _extract_odor_from_label,
    _is_light_only_label,
    _normalise_fly_columns,
    _trial_num,
    apply_dataset_odor_remap,
    compute_non_reactive_flags,
    set_protocol,
)
from scripts.analysis import phase_terms  # noqa: E402
from scripts.analysis.odor_conc_labels import odor_conc_label  # noqa: E402

LOGGER = logging.getLogger("dataset_mean_traces_tvc")

# "3-Octanol (0.1%) 2" -> drop " 2", then drop " (0.1%)".
_PRESENTATION_SUFFIX = re.compile(r"\s+\d+$")
_CONCENTRATION_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")


#: Subfolder the three-arm figures land in, so the existing two-arm files keep
#: their names and anything globbing them keeps meaning what it meant.
NAIVE_SUBDIR = "Trained_vs_Control_vs_Naive"

#: Arm labels for the usual trained-vs-control figure.
DEFAULT_ARM_LABELS = ("Trained", "Control")
#: Filename tag for the phase comparison, distinct from "training_vs_control"
#: so the two never overwrite each other in the same cohort folder.
PHASE_TAG = "post_vs_pretest"


def phase_arm_labels(cohort: Optional[str] = None) -> tuple[str, str]:
    """Arm labels for the pre-test comparison.

    Not "Trained"/"Control": both arms are the SAME flies, and neither is a
    control cohort — the earlier phase is the control. A ``*-Sensitivity-*``
    ``cohort`` gets "Post-exposure"/"Pre-exposure": nothing is paired
    with its odor, so there is no training for the arms to be named after.
    """
    return (
        phase_terms.post_label(cohort, "Post-training"),
        phase_terms.pre_label(cohort, "Pre-test"),
    )


def naive_dataset_for_odor(label: object) -> Optional[str]:
    """The random panel run at this odor's concentration, or None.

    Matching is per ODOR, not per cohort: one cohort's panel spans several doses
    (Hexanol 0.1%, Citral 1%) and each dose has its own naive panel. The dose is
    read off the display label, which is where ``odor_remap`` puts it -- so an
    odor whose label carries no concentration has no naive baseline and simply
    keeps its two-arm figure, rather than being matched to a neighbouring dose.
    """
    from scripts.analysis.pubfig_naive_vs_trained import (
        naive_dataset_for,
        parse_concentration,
    )

    return naive_dataset_for(parse_concentration(str(label)))


def naive_mean_sem(trials: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """``(mean, sem, n_trials)`` pooled over TRIALS, not over fly means.

    A naive fly meets each odor twice while the trained/control arms are split
    by presentation, so there is no presentation to align a per-fly mean on.
    Pooling trials also avoids the mean-of-means reweighting an unbalanced fly
    contributes -- a fly with one usable trial would otherwise carry the same
    weight as one with four.
    """
    arr = np.asarray(trials, dtype=float)
    if arr.size == 0 or arr.ndim != 2 or arr.shape[0] == 0:
        return np.empty(0), np.empty(0), 0
    n = int(arr.shape[0])
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("ignore", RuntimeWarning)  # columns that are all-NaN
        mean = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1) if n > 1 else np.zeros(arr.shape[1])
    sem = sd / np.sqrt(n)
    return mean, sem, n


def base_odor_key(label: str) -> str:
    """Bare odor name behind a display label, for colour lookup.

    ``ODOR_COLOURS`` is keyed on plain names ("Hexanol"), so a remapped,
    concentration-tagged, presentation-numbered label would miss it and fall
    through to the grey default — and the two 3-octanol figures would not even
    match each other.
    """
    stripped = _PRESENTATION_SUFFIX.sub("", str(label).strip())
    return _CONCENTRATION_SUFFIX.sub("", stripped).strip()


def odor_display_label(label: object, cohorts: Sequence[str] = ()) -> str:
    """An odor key as drawn: "Isoamyl Acetate 1% (v/v)" on a *-Sensitivity-* figure.

    Display only: the key still names the file and the sidecar entry and finds
    the naive panel, and a figure showing any other cohort draws it unchanged.
    A presentation suffix (" 2") is split off and put back, because with it a
    raw pins token would not parse at all.
    """
    text = str(label)
    if not phase_terms.all_sensitivity(cohorts):
        return text
    m = _PRESENTATION_SUFFIX.search(text)
    if m is None:
        return odor_conc_label(text)
    return odor_conc_label(text[: m.start()]) + m.group()


def collect_per_presentation_traces(
    ds_df: pd.DataFrame,
    dataset_canon: str,
    *,
    baseline_frames: int,
    dir_cols: Sequence[str],
) -> dict[str, dict[str, np.ndarray]]:
    """Per-fly baseline-corrected traces keyed by odor **and presentation**.

    Presentation order is resolved per fly from the trial number, so a shuffled
    input frame still calls ``testing_1`` presentation 1. Only odors that
    actually repeat get a numeric suffix; a once-presented odor keeps its plain
    display name, as in the published figures.
    """
    return collect_presentations(
        ds_df, dataset_canon, baseline_frames=baseline_frames, dir_cols=dir_cols
    )[0]


def collect_presentations(
    ds_df: pd.DataFrame,
    dataset_canon: str,
    *,
    baseline_frames: int,
    dir_cols: Sequence[str],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list]]:
    """``(traces, source_row_index)`` keyed by odor-and-presentation.

    The second mapping gives the wide-table rows behind each group's mean, so
    the same rows can be averaged into a synthetic row and scored by the model.
    """
    # (fly, fly_number) -> odor -> {occurrence: (trace, row_index)}
    per_fly_odor: dict[tuple[str, int], dict[str, dict[int, tuple]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    if ds_df.empty:
        return {}, {}

    dir_cols = list(dir_cols)
    frame = ds_df.copy()
    frame["_trial_num"] = frame["trial_label"].astype(str).map(_trial_num)

    for fly_key, fly_rows in frame.groupby(["fly", "fly_number"], sort=False):
        seen: dict[str, int] = {}
        for idx, row in fly_rows.sort_values("_trial_num").iterrows():
            trial_label = str(row["trial_label"])
            if _is_light_only_label(trial_label):
                continue
            raw_odor = _extract_odor_from_label(trial_label)
            if raw_odor == trial_label:      # no parseable odor token
                continue
            if int(row["_trial_num"]) < 0:
                continue
            odor = apply_dataset_odor_remap(
                dataset_canon, _display_label_ci(raw_odor)
            )
            trace = row[dir_cols].to_numpy(dtype=np.float64)
            finite = np.isfinite(trace)
            if not finite.any():
                continue
            trace = baseline_correct(
                trace[: np.where(finite)[0][-1] + 1], baseline_frames
            )
            occurrence = seen.get(odor, 0) + 1
            seen[odor] = occurrence
            per_fly_odor[(str(fly_key[0]), fly_key[1])][odor].setdefault(
                occurrence, (trace, idx)
            )

    max_occurrence: dict[str, int] = defaultdict(int)
    for odor_map in per_fly_odor.values():
        for odor, occ_map in odor_map.items():
            max_occurrence[odor] = max(max_occurrence[odor], max(occ_map))

    per_key: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    rows_by_key: dict[str, list] = defaultdict(list)
    for (fly, fly_number), odor_map in per_fly_odor.items():
        fly_id = f"{fly}_fly{fly_number}"
        for odor, occ_map in odor_map.items():
            numbered = max_occurrence[odor] > 1
            for occurrence, (trace, idx) in occ_map.items():
                key = f"{odor} {occurrence}" if numbered else odor
                per_key[key][fly_id] = trace
                rows_by_key[key].append(idx)
    return dict(per_key), dict(rows_by_key)


def _sort_key(label: str) -> tuple[str, int]:
    m = _PRESENTATION_SUFFIX.search(label)
    return (base_odor_key(label).casefold(), int(m.group().strip()) if m else 0)


def collect_naive_trials(
    wide_df: pd.DataFrame,
    dataset: str,
    odor_label: str,
    *,
    fps: float,
    odor_on_s: float,
    genotypes: Sequence[str] = (),
) -> np.ndarray:
    """Every naive trial of ``odor_label``, baseline-corrected, as (n_trials, T).

    Both presentations pooled: the naive panel shows each odor twice and the
    trained/control arms are split by presentation, so there is nothing to align
    on. Returns an empty array when the panel has no rows for this odor, which
    the caller treats as "no naive arm for this odor".
    """
    ds_df = wide_df[wide_df["dataset"].astype(str).str.strip() == dataset]
    if "trial_type" in ds_df.columns:
        ds_df = ds_df[ds_df["trial_type"].astype(str).str.strip() == "testing"]
    if genotypes:
        ds_df = filter_by_genotype(ds_df, genotypes)
    if ds_df.empty:
        return np.empty((0, 0))

    dir_cols = sorted(
        [c for c in ds_df.columns if c.startswith("dir_val_")],
        key=lambda c: int(c.split("_")[-1]),
    )
    per_odor, _ = collect_presentations(
        ds_df,
        _canon_dataset(dataset),
        baseline_frames=max(1, int(round(odor_on_s * fps))),
        dir_cols=dir_cols,
    )
    # collect_presentations keys on the display label WITH its presentation
    # suffix; the naive arm wants every presentation of this base odor.
    want = base_odor_key(odor_label).casefold()
    traces: list[np.ndarray] = []
    for label, per_fly in per_odor.items():
        if base_odor_key(label).casefold() != want:
            continue
        for arr in per_fly.values():
            a = np.asarray(arr, dtype=float)
            if a.ndim == 1 and a.size:
                traces.append(a)
    if not traces:
        return np.empty((0, 0))
    width = max(t.size for t in traces)
    out = np.full((len(traces), width), np.nan)
    for i, t in enumerate(traces):
        out[i, : t.size] = t
    return out


def _prepare(
    wide_df: pd.DataFrame,
    dataset: str,
    *,
    fps: float,
    odor_on_s: float,
    trial_type: str = "testing",
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list], pd.DataFrame]:
    ds_df = wide_df[wide_df["dataset"].astype(str).str.strip() == dataset]
    if "trial_type" in ds_df.columns:
        # Parameterised, not hardcoded: the pre-test arm passes "pretest".
        # "pretest" is not a substring of "testing", so an unconditional
        # testing filter silently emptied that arm.
        ds_df = ds_df[
            ds_df["trial_type"].astype(str).str.strip() == str(trial_type)
        ]
    if ds_df.empty:
        LOGGER.warning("No %s rows for %s", trial_type, dataset)
        return {}, {}, ds_df
    dir_cols = sorted(
        [c for c in ds_df.columns if c.startswith("dir_val_")],
        key=lambda c: int(c.split("_")[-1]),
    )
    per_odor, rows_by_key = collect_presentations(
        ds_df,
        _canon_dataset(dataset),
        baseline_frames=max(1, int(round(odor_on_s * fps))),
        dir_cols=dir_cols,
    )
    for odor in sorted(per_odor, key=_sort_key):
        LOGGER.info("  %-28s n=%d", odor, len(per_odor[odor]))
    return per_odor, rows_by_key, ds_df


def _parse_rig_split(spec: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Parse ``RIGS:RIGS`` (e.g. ``1,2:3``) into two pooled rig tuples."""
    parts = str(spec).split(":")
    if len(parts) != 2:
        raise ValueError(f"--rig-split expects RIGS:RIGS, got {spec!r}")
    try:
        rigs_a = tuple(int(v) for v in parts[0].split(",") if v != "")
        rigs_b = tuple(int(v) for v in parts[1].split(",") if v != "")
    except ValueError:
        raise ValueError(f"--rig-split rigs must be integers, got {spec!r}") from None
    if not rigs_a or not rigs_b:
        raise ValueError(f"--rig-split expects rigs on both sides, got {spec!r}")
    return rigs_a, rigs_b


def _rig_label(rigs: tuple[int, ...]) -> str:
    return "Rig " + "+".join(str(r) for r in rigs)


def _apply_config_remap(config_path: str) -> None:
    from fbpipe.config import load_settings

    from scripts.analysis.envelope_visuals import set_dataset_odor_remap

    settings = load_settings(config_path)
    remap = {
        str(ds): dict(ov.odor_remap)
        for ds, ov in settings.dataset_overrides.items()
        if getattr(ov, "odor_remap", None)
    }
    if remap:
        set_dataset_odor_remap(remap)
        LOGGER.info("Loaded odor_remap for %d datasets from %s", len(remap), config_path)


def filter_by_genotype(
    wide_df: pd.DataFrame, genotypes: Sequence[str]
) -> pd.DataFrame:
    """Keep only flies of the named genotypes (``fly_type``, case-insensitive).

    ``fbpipe.utils.fly_type`` canonicalises the rig's free-text "Fly Type:" so
    that different genotypes are never plotted together, but the wide table
    pools them: ``RandomPanel-Training-24-10`` holds GR5a-GCaMP8 flies as well
    as GR5a-Old ones. An empty selection is a no-op.

    Both failure modes exit rather than return an empty/unfiltered frame: a
    figure that silently pooled genotypes, or silently dropped every fly, is
    worse than no figure.
    """
    wanted = [str(g).strip() for g in genotypes if str(g).strip()]
    if not wanted:
        return wide_df
    if "fly_type" not in wide_df.columns:
        raise SystemExit(
            "--genotype needs a `fly_type` column; this wide table has none "
            "(rebuild it, or drop the filter)."
        )
    folded = {g.casefold() for g in wanted}
    keep = wide_df["fly_type"].astype(str).str.strip().str.casefold().isin(folded)
    if not keep.any():
        available = sorted(set(wide_df["fly_type"].astype(str).str.strip()))
        raise SystemExit(
            f"No rows for genotype(s) {wanted}; available: {available}"
        )
    LOGGER.info(
        "Genotype filter %s: keeping %d of %d rows",
        wanted, int(keep.sum()), len(wide_df),
    )
    return wide_df.loc[keep].copy()


# ---------------------------------------------------------------------------
# --with-median: a median twin and a mean-vs-median figure per two-arm figure
# ---------------------------------------------------------------------------

#: Filename tails of the two ``--with-median`` siblings of ``<odor>_<tag>.png``.
MEDIAN_SUFFIX = "_median"
MEAN_VS_MEDIAN_SUFFIX = "_mean_vs_median"

#: "Mean PER response %" -> "Median PER response %" / "Mean / median PER ...".
MEDIAN_Y_LABEL = (
    re.sub(r"\bMean\b", "Median", Y_LABEL) if re.search(r"\bMean\b", Y_LABEL)
    else f"Median {Y_LABEL}"
)
MEAN_VS_MEDIAN_Y_LABEL = (
    re.sub(r"\bMean\b", "Mean / median", Y_LABEL) if re.search(r"\bMean\b", Y_LABEL)
    else f"Mean / median {Y_LABEL}"
)


def median_iqr_trace(
    per_fly: dict[str, np.ndarray], max_frames: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(median, q25, q75)`` per frame over the same traces ``_mean_sem_trace`` uses.

    One trace per fly (per presentation), NaN-padded to the longest and clipped
    to ``max_frames`` exactly as the mean is, so the two statistics describe the
    same units frame for frame.
    """
    if not per_fly:
        empty = np.full(max_frames, np.nan)
        return empty, empty.copy(), empty.copy()
    stacked = nan_pad_stack(list(per_fly.values()))[:, :max_frames]
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("ignore", RuntimeWarning)  # columns that are all-NaN
        median = np.nanmedian(stacked, axis=0)
        q25, q75 = np.nanpercentile(stacked, [25, 75], axis=0)
    return median, q25, q75


def median_ylim(
    per_fly_groups: Sequence[dict[str, np.ndarray]], *, fps: float
) -> tuple[float, float]:
    """The mean figures' shared-ylim rule applied to median AND IQR edges."""
    max_frames = int(MAX_TIME_S * fps)
    traces: list[np.ndarray] = []
    for per_fly in per_fly_groups:
        traces.extend(median_iqr_trace(per_fly, max_frames))
    return _shared_ylim_from_means(traces, fps=fps)


def mean_vs_median_ylim(
    per_fly_groups: Sequence[dict[str, np.ndarray]], *, fps: float
) -> tuple[float, float]:
    """The shared-ylim rule over both the mean and the median lines."""
    max_frames = int(MAX_TIME_S * fps)
    traces: list[np.ndarray] = []
    for per_fly in per_fly_groups:
        traces.append(_mean_trace(per_fly, max_frames))
        traces.append(median_iqr_trace(per_fly, max_frames)[0])
    return _shared_ylim_from_means(traces, fps=fps)


def resolve_odor_window(
    df: pd.DataFrame,
    datasets: Sequence[Optional[str]],
    odor_on_s: float,
    odor_off_s: float,
    *,
    tol_s: float = 1.0,
) -> tuple[float, float]:
    """The odor window to draw for this pair: its own trials' median, rounded to
    0.1 s, when that disagrees with the passed window by more than ``tol_s``.

    The pipeline passes one window (30-60 s) to every pair, but the 10 s
    protocols present odor at ~30-40 s and RandomPanel-Training at ~15-25 s.
    Within ``tol_s`` the passed values are returned untouched, so a 30 s
    cohort's figure is byte-identical to before. Light-only trials carry their
    own (light) window and are left out.
    """
    cols = ("trial_odor_on_s", "trial_odor_off_s")
    if not all(c in df.columns for c in cols) or "dataset" not in df.columns:
        return odor_on_s, odor_off_s
    rows = df[df["dataset"].isin([d for d in datasets if d])]
    if "trial_label" in rows.columns:
        rows = rows[~rows["trial_label"].astype(str).str.contains("light", case=False)]
    on = pd.to_numeric(rows["trial_odor_on_s"], errors="coerce").median()
    off = pd.to_numeric(rows["trial_odor_off_s"], errors="coerce").median()
    if not (np.isfinite(on) and np.isfinite(off)) or off <= on:
        return odor_on_s, odor_off_s
    if abs(on - odor_on_s) <= tol_s and abs(off - odor_off_s) <= tol_s:
        return odor_on_s, odor_off_s
    return round(float(on), 1), round(float(off), 1)


def _finish_two_arm_axes(
    fig, ax, *, odor_on_s: float, odor_off_s: float,
    ylim: tuple[float, float] | None, ylabel: str, title: str,
    legend_kw: Optional[dict] = None,
) -> None:
    """The decorations ``_plot_training_vs_control_for_odor`` gives its axes."""
    ax.axvline(odor_on_s, color="black", linestyle="--", linewidth=0.8)
    ax.axvline(odor_off_s, color="black", linestyle="--", linewidth=0.8)
    ax.axvspan(odor_on_s, odor_off_s, alpha=0.10, color="grey")
    ax.axhline(0.0, color="0.35", linestyle=":", linewidth=0.8)
    ax.set_xlim(0, MAX_TIME_S)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    ax.legend(**{"loc": "upper right", "fontsize": 10, "framealpha": 0.9,
                 **(legend_kw or {})})
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    fig.tight_layout()


def _plot_tvc_median_for_odor(
    *,
    odor: str,
    train_per_fly: dict[str, np.ndarray],
    ctrl_per_fly: dict[str, np.ndarray],
    fps: float,
    odor_on_s: float,
    odor_off_s: float,
    ylim: tuple[float, float] | None,
    color_key: str | None = None,
    train_label: str = "Trained",
    ctrl_label: str = "Control",
    title: str | None = None,
) -> plt.Figure:
    """``_plot_training_vs_control_for_odor`` with median lines and IQR bands."""
    from matplotlib.patches import Patch

    dark = _trace_odor_color(color_key or odor)
    fig, ax = plt.subplots(figsize=(8, 5))
    max_frames = int(MAX_TIME_S * fps)
    for per_fly, line_color, band_color, label in (
        (ctrl_per_fly, CTRL_LINE_COLOR, CTRL_BAND_COLOR, ctrl_label),
        (train_per_fly, dark, dark, train_label),
    ):
        med, q25, q75 = median_iqr_trace(per_fly, max_frames)
        time = np.arange(len(med)) / fps
        ax.fill_between(time, q25, q75, color=band_color, alpha=0.22, linewidth=0)
        ax.plot(time, med, color=line_color, linewidth=2.2,
                label=f"{label} median (n={len(per_fly)})")
    base = title if title is not None else default_arm_title(
        odor, train_label, ctrl_label
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="0.6", alpha=0.35, linewidth=0))
    labels.append("Band: IQR (25th–75th pct)")
    _finish_two_arm_axes(
        fig, ax, odor_on_s=odor_on_s, odor_off_s=odor_off_s, ylim=ylim,
        ylabel=MEDIAN_Y_LABEL, title=f"{base}\nMedian across flies, IQR band",
        legend_kw={"handles": handles, "labels": labels},
    )
    return fig


def _plot_tvc_mean_vs_median_for_odor(
    *,
    odor: str,
    train_per_fly: dict[str, np.ndarray],
    ctrl_per_fly: dict[str, np.ndarray],
    fps: float,
    odor_on_s: float,
    odor_off_s: float,
    ylim: tuple[float, float] | None,
    color_key: str | None = None,
    train_label: str = "Trained",
    ctrl_label: str = "Control",
    title: str | None = None,
) -> plt.Figure:
    """A panel per arm (control left, trained right, shared y): the arm's mean (solid,
    its colour) and median (dashed, black) over the same flies, no bands. Two arms on
    one axis hid the dashed lines under the other arm's (user 2026-11-13)."""
    dark = _trace_odor_color(color_key or odor)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    max_frames = int(MAX_TIME_S * fps)
    base = title if title is not None else default_arm_title(
        odor, train_label, ctrl_label
    )
    for ax, (per_fly, color, label) in zip(axes, (
        (ctrl_per_fly, CTRL_LINE_COLOR, ctrl_label),
        (train_per_fly, dark, train_label),
    )):
        mean, _ = _mean_sem_trace(per_fly, max_frames)
        med = median_iqr_trace(per_fly, max_frames)[0]
        ax.plot(np.arange(len(mean)) / fps, mean, color=color, linewidth=2.0,
                linestyle="-", label=f"{label} mean (n={len(per_fly)})")
        ax.plot(np.arange(len(med)) / fps, med, color="black", linewidth=1.4,
                linestyle="--", label=f"{label} median")
        _finish_two_arm_axes(
            fig, ax, odor_on_s=odor_on_s, odor_off_s=odor_off_s, ylim=ylim,
            ylabel=MEAN_VS_MEDIAN_Y_LABEL if ax is axes[0] else "",
            title=label,
        )
    fig.suptitle(f"{base}\nMean (solid) vs median (dashed), same flies", fontsize=12)
    fig.tight_layout()
    return fig


def prune_stale_figures(
    out_dir: Path, written: Sequence[Path], *, pattern: str
) -> list[Path]:
    """Delete this driver's earlier figures that the current run did not write.

    A re-label or a withdrawn cohort renames or removes figures; leaving the
    old files beside the new ones publishes a folder where half the panel
    describes a configuration the dataset no longer claims. Only files matching
    this driver's own ``pattern`` are considered.
    """
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    keep = {Path(p).name for p in written}
    removed = [
        path for path in sorted(out_dir.glob(pattern))
        if path.is_file() and path.name not in keep
    ]
    for path in removed:
        path.unlink()
        LOGGER.info("Pruned stale %s", path)
    return removed


def build_parser(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--wide-csv", type=Path, required=True,
                   help="all_envelope_rows_wide_combined_base CSV or Parquet.")
    p.add_argument("--train-dataset", required=True)
    p.add_argument("--control-dataset", default=None,
                   help="The control cohort. Not required with "
                        "--pretest-wide-csv, where the fly's own pre-test panel "
                        "is the control and there is no second cohort.")
    p.add_argument("--pretest-wide-csv", type=Path, default=None,
                   help="Wide table of the naive pre-training panel. Switches "
                        "the second arm from a control DATASET to the pre-test "
                        "PHASE of --train-dataset (the *-Sensitivity-* "
                        "cohorts): same flies, before vs after.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--config", type=str, default="",
                   help="Pipeline config YAML; loads dataset_overrides.odor_remap.")
    p.add_argument("--flagged-flies-csv", type=str, default="",
                   help="flagged-flys-truth CSV (FLY-State != 1 excluded).")
    p.add_argument("--fps", type=float, default=40.0)
    p.add_argument("--odor-on-s", type=float, default=30.0)
    p.add_argument("--odor-off-s", type=float, default=60.0)
    p.add_argument("--batch", type=int, default=None,
                   help="Restrict both arms to one starvation batch "
                        "(the batch_N token in the fly folder name).")
    p.add_argument("--rig-split", type=str, default="", metavar="RIGS:RIGS",
                   help="Compare two pooled rig groups within ONE arm instead "
                        "of training vs control, e.g. 1,2:3 for rigs 1+2 "
                        "combined vs rig 3. Pick the arm with --split-arm.")
    p.add_argument("--split-arm", default="train", choices=["train", "ctrl"],
                   help="Which arm --rig-split divides (default: train).")
    p.add_argument("--odor", action="append", default=[], metavar="LABEL",
                   help="Only draw these odor-presentation labels (repeatable, "
                        'case-insensitive), e.g. "3-Octanol (0.1%%) 1".')
    p.add_argument("--genotype", action="append", default=[], metavar="FLY_TYPE",
                   help="Keep only flies of this canonical fly_type "
                        "(repeatable), e.g. GR5a-Old. Genotypes are never "
                        "pooled into one mean unless you ask for several.")
    p.add_argument("--with-naive", action="store_true", default=False,
                   help="Also draw the naive arm (black): flies from the random "
                        "panel run at this odor's concentration, which met the "
                        f"odorant without ever being conditioned to it. Writes a "
                        f"second copy of each figure under {NAIVE_SUBDIR}/. An "
                        "odor whose label carries no concentration has no naive "
                        "panel and is skipped rather than matched to another dose.")
    p.add_argument("--with-median", action="store_true", default=False,
                   help="Beside every two-arm <odor>_<tag>.png also write "
                        f"<odor>_<tag>{MEDIAN_SUFFIX}.png (per-frame median over "
                        "the same per-fly traces, IQR band) and "
                        f"<odor>_<tag>{MEAN_VS_MEDIAN_SUFFIX}.png (mean solid, "
                        "median dashed, no bands). Not drawn for the naive "
                        "three-arm figure or the model-score annotation.")
    p.add_argument("--protocol", default="v2", choices=["v2", "legacy"])
    p.add_argument("--overwrite", action="store_true", default=True)
    p.add_argument("--score-mean-trace", action="store_true", default=False,
                   help="Score each cohort's mean trace with the ordinal PER "
                        "model and print it on the figure. Needs --model-path "
                        "or a --config that sets reaction_prediction.model_path.")
    p.add_argument("--model-path", type=str, default="",
                   help="Ordinal model JSON; overrides the config's model_path.")
    p.add_argument("--binary-threshold", type=int, default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.pretest_wide_csv is None and not args.control_dataset:
        p.error("--control-dataset is required without --pretest-wide-csv")
    if args.pretest_wide_csv is not None and not args.control_dataset:
        # Both arms are the same cohort; keeps downstream code that reads
        # control_dataset working without special-casing None.
        args.control_dataset = args.train_dataset
    return args


def _resolve_model(args) -> tuple[Path, int] | None:
    """``(model_path, binary_threshold)`` for mean-trace scoring, or None."""
    if not args.score_mean_trace:
        return None
    model_path, threshold = None, args.binary_threshold
    if args.model_path:
        model_path = Path(args.model_path)
    elif args.config:
        model_path, cfg_threshold = model_settings_from_config(args.config)
        if threshold is None:
            threshold = cfg_threshold
    if model_path is None:
        raise SystemExit(
            "--score-mean-trace needs --model-path or a --config carrying "
            "reaction_prediction.model_path"
        )
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")
    return model_path, int(threshold if threshold is not None else 2)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    set_protocol(args.protocol)
    if args.config:
        _apply_config_remap(args.config)

    wide_df = read_wide_table(args.wide_csv)
    LOGGER.info("Loaded %d rows from %s", len(wide_df), args.wide_csv)
    wide_df = _normalise_fly_columns(wide_df)
    wide_df = filter_by_genotype(wide_df, args.genotype)

    if args.flagged_flies_csv:
        flagged = compute_non_reactive_flags(
            wide_df, flagged_flies_csv=args.flagged_flies_csv
        )
        if flagged.any():
            dropped = wide_df.loc[flagged, ["dataset", "fly", "fly_number"]].drop_duplicates()
            in_scope = dropped[dropped["dataset"].isin(
                [args.train_dataset, args.control_dataset]
            )]
            LOGGER.info(
                "Excluding %d flagged flies (%d in this pair)", len(dropped), len(in_scope)
            )
            wide_df = wide_df.loc[~flagged].copy()

    # Draw (and baseline against) the pair's own recorded odor window when it is
    # not the passed one -- the 10 s protocols, RandomPanel-Training.
    on_s, off_s = resolve_odor_window(
        wide_df, [args.train_dataset, args.control_dataset],
        args.odor_on_s, args.odor_off_s,
    )
    if (on_s, off_s) != (args.odor_on_s, args.odor_off_s):
        LOGGER.info(
            "Odor window %.1f-%.1f s from the recorded trials (passed %.1f-%.1f s)",
            on_s, off_s, args.odor_on_s, args.odor_off_s,
        )
        args.odor_on_s, args.odor_off_s = on_s, off_s

    # Snapshot before the batch filter: --batch selects a STARVATION batch of
    # the cohort under test, and the naive panels have their own unrelated batch
    # numbering. Filtering naive rows by it would silently drop most of the
    # panel and quietly change what the black line means.
    wide_all = wide_df.copy()

    if args.batch is not None:
        keep = wide_df["fly"].map(batch_of) == args.batch
        LOGGER.info(
            "Batch %d: keeping %d of %d rows", args.batch, int(keep.sum()), len(wide_df)
        )
        wide_df = wide_df.loc[keep].copy()
        if wide_df.empty:
            raise RuntimeError(f"No flies in batch {args.batch}")

    if args.rig_split:
        rigs_a, rigs_b = _parse_rig_split(args.rig_split)
        arm_ds = (
            args.train_dataset if args.split_arm == "train" else args.control_dataset
        )
        label_a, label_b = _rig_label(rigs_a), _rig_label(rigs_b)
        tag = (
            f"{args.split_arm}_rig_{'_'.join(map(str, rigs_a))}"
            f"_vs_rig_{'_'.join(map(str, rigs_b))}"
        )
        rig_series = wide_df["fly"].map(rig_of)
        LOGGER.info("=== %s [%s]", arm_ds, label_a)
        train, train_rows, train_df = _prepare(
            wide_df.loc[rig_series.isin(rigs_a)], arm_ds,
            fps=args.fps, odor_on_s=args.odor_on_s,
        )
        LOGGER.info("=== %s [%s]", arm_ds, label_b)
        control, ctrl_rows, ctrl_df = _prepare(
            wide_df.loc[rig_series.isin(rigs_b)], arm_ds,
            fps=args.fps, odor_on_s=args.odor_on_s,
        )
        if not train or not control:
            raise RuntimeError(
                f"No usable traces for {arm_ds} "
                f"{label_a if not train else label_b}"
            )
    elif args.pretest_wide_csv is not None:
        # Phase comparison: the two arms are the SAME flies, before and after
        # training, so the second arm comes from the pre-test table rather than
        # a second dataset. _prepare already takes the frame as an argument,
        # which is the only reason this needs no other change.
        label_a, label_b = phase_arm_labels(args.train_dataset)
        tag = PHASE_TAG
        pretest_df = read_wide_table(args.pretest_wide_csv)
        LOGGER.info("Loaded %d pre-test rows from %s",
                    len(pretest_df), args.pretest_wide_csv)
        # The SAME filters the post-training arm got, or the two arms would be
        # drawn from different fly sets and the pairing would be a fiction.
        pretest_df = _normalise_fly_columns(pretest_df)
        pretest_df = filter_by_genotype(pretest_df, args.genotype)
        if args.flagged_flies_csv:
            pre_flagged = compute_non_reactive_flags(
                pretest_df, flagged_flies_csv=args.flagged_flies_csv
            )
            if pre_flagged.any():
                pretest_df = pretest_df.loc[~pre_flagged].copy()
        if args.batch is not None:
            pretest_df = pretest_df.loc[
                pretest_df["fly"].map(batch_of) == args.batch
            ].copy()
        LOGGER.info("=== %s post-training", args.train_dataset)
        train, train_rows, train_df = _prepare(
            wide_df, args.train_dataset, fps=args.fps, odor_on_s=args.odor_on_s
        )
        LOGGER.info("=== %s pre-test", args.train_dataset)
        control, ctrl_rows, ctrl_df = _prepare(
            pretest_df, args.train_dataset, fps=args.fps, odor_on_s=args.odor_on_s,
            trial_type="pretest",
        )
        if not train or not control:
            raise RuntimeError(
                f"No usable {'post-training' if not train else 'pre-test'} "
                f"traces for {args.train_dataset}"
            )
    else:
        label_a, label_b = DEFAULT_ARM_LABELS
        tag = "training_vs_control"
        LOGGER.info("=== %s", args.train_dataset)
        train, train_rows, train_df = _prepare(
            wide_df, args.train_dataset, fps=args.fps, odor_on_s=args.odor_on_s
        )
        LOGGER.info("=== %s", args.control_dataset)
        control, ctrl_rows, ctrl_df = _prepare(
            wide_df, args.control_dataset, fps=args.fps, odor_on_s=args.odor_on_s
        )
        if not train or not control:
            raise RuntimeError(
                "No usable traces for "
                f"{args.train_dataset if not train else args.control_dataset}"
            )

    # --- optional: score each cohort mean trace with the ordinal model -------
    mean_scores: dict[str, dict[str, float]] = {}
    model = _resolve_model(args)
    if model is not None:
        model_path, binary_threshold = model
        groups: dict[str, pd.DataFrame] = {}
        for arm, rows_by_key, source in (
            (label_a, train_rows, train_df), (label_b, ctrl_rows, ctrl_df)
        ):
            for odor, idx in rows_by_key.items():
                groups[f"{arm}|{odor}"] = source.loc[idx]
        LOGGER.info("Scoring %d cohort-mean traces with %s", len(groups), model_path)
        mean_scores = score_group_means(
            groups, model_path=model_path, binary_threshold=binary_threshold
        )

    max_frames = int(MAX_TIME_S * args.fps)
    shared_ylim = _shared_ylim_from_means(
        [_mean_trace(pf, max_frames) for pf in (*train.values(), *control.values())],
        fps=args.fps,
    )
    LOGGER.info("Shared mean ylim: %s", shared_ylim)
    with_median = bool(getattr(args, "with_median", False))
    if with_median:
        # Same shared-across-odors rule as the mean figures, recomputed from
        # what each figure draws so neither the IQR nor either line clips.
        all_groups = [*train.values(), *control.values()]
        shared_median_ylim = median_ylim(all_groups, fps=args.fps)
        shared_mvm_ylim = mean_vs_median_ylim(all_groups, fps=args.fps)
        LOGGER.info("Shared median ylim: %s; mean-vs-median ylim: %s",
                    shared_median_ylim, shared_mvm_ylim)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_odor_meta: dict[str, dict[str, int]] = {}
    skipped: list[str] = []
    written: list[Path] = []
    median_written: list[Path] = []
    naive_written: list[Path] = []
    wanted_odors = {str(o).casefold() for o in args.odor}
    matched_odors: set[str] = set()
    # Odor text follows the cohorts the figure shows: one arm in a rig split,
    # otherwise both (the same cohort twice in phase mode).
    drawn_cohorts = (
        [arm_ds] if args.rig_split else [args.train_dataset, args.control_dataset]
    )

    for odor in sorted(set(train) | set(control), key=_sort_key):
        if wanted_odors:
            if odor.casefold() not in wanted_odors:
                continue
            matched_odors.add(odor.casefold())
        odor_text = odor_display_label(odor, drawn_cohorts)
        train_per_fly = train.get(odor, {})
        ctrl_per_fly = control.get(odor, {})
        if not train_per_fly or not ctrl_per_fly:
            LOGGER.warning(
                "Skipping %s — %s n=%d, %s n=%d",
                odor, label_a, len(train_per_fly), label_b, len(ctrl_per_fly),
            )
            skipped.append(odor)
            continue
        title_override = (
            f"{odor_text} - "
            f"{'Training' if args.split_arm == 'train' else 'Control'}: "
            f"{label_a} vs {label_b}"
        ) if args.rig_split else None
        fig = _plot_training_vs_control_for_odor(
            odor=odor_text,
            train_per_fly=train_per_fly,
            ctrl_per_fly=ctrl_per_fly,
            fps=args.fps,
            odor_on_s=args.odor_on_s,
            odor_off_s=args.odor_off_s,
            ylim=shared_ylim,
            color_key=base_odor_key(odor),
            train_label=label_a,
            ctrl_label=label_b,
            title=title_override,
        )
        if args.rig_split:
            entry = {
                "n_group_a": len(train_per_fly),
                "n_group_b": len(ctrl_per_fly),
            }
        else:
            entry = {
                "n_training_flies": len(train_per_fly),
                "n_control_flies": len(ctrl_per_fly),
            }
        train_score = mean_scores.get(f"{label_a}|{odor}")
        ctrl_score = mean_scores.get(f"{label_b}|{odor}")
        if train_score is not None and ctrl_score is not None:
            annotate_mean_scores(fig.axes[0], train_score, ctrl_score)
            entry["mean_trace_score_training"] = train_score["score"]
            entry["mean_trace_score_control"] = ctrl_score["score"]
            entry["mean_trace_reacted_training"] = train_score["prediction"]
            entry["mean_trace_reacted_control"] = ctrl_score["prediction"]

        out_png = args.out_dir / f"{_safe_odor_filename(odor)}_{tag}.png"
        written.append(out_png)
        if args.overwrite or not out_png.exists():
            fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
            LOGGER.info("Saved %s", out_png)
        plt.close(fig)

        # --with-median: the same two arms, the same per-fly traces, drawn as a
        # median/IQR twin and as a mean-vs-median overlay. No score annotation:
        # the model scored the mean trace, not the median.
        if with_median:
            for suffix, plot_fn, ylim in (
                (MEDIAN_SUFFIX, _plot_tvc_median_for_odor, shared_median_ylim),
                (MEAN_VS_MEDIAN_SUFFIX, _plot_tvc_mean_vs_median_for_odor,
                 shared_mvm_ylim),
            ):
                twin = plot_fn(
                    odor=odor_text,
                    train_per_fly=train_per_fly,
                    ctrl_per_fly=ctrl_per_fly,
                    fps=args.fps,
                    odor_on_s=args.odor_on_s,
                    odor_off_s=args.odor_off_s,
                    ylim=ylim,
                    color_key=base_odor_key(odor),
                    train_label=label_a,
                    ctrl_label=label_b,
                    title=title_override,
                )
                twin_png = out_png.with_name(f"{out_png.stem}{suffix}.png")
                median_written.append(twin_png)
                if args.overwrite or not twin_png.exists():
                    twin.savefig(twin_png, dpi=DPI, bbox_inches="tight")
                    LOGGER.info("Saved %s", twin_png)
                plt.close(twin)

        # A SECOND figure with the naive arm, in its own subfolder. Written
        # separately rather than replacing the two-arm figure so the existing
        # filenames keep meaning what they meant, and so an odor with no naive
        # panel simply has no three-arm file instead of a silently two-arm one
        # sitting among three-arm siblings.
        if getattr(args, "with_naive", False) and not args.rig_split:
            naive_ds = naive_dataset_for_odor(odor)
            if naive_ds is None:
                LOGGER.info(
                    "  %-28s no naive panel (label carries no concentration)", odor
                )
            else:
                naive_trials = collect_naive_trials(
                    wide_all, naive_ds, odor,
                    fps=args.fps, odor_on_s=args.odor_on_s,
                    genotypes=args.genotype,
                )
                if naive_trials.size == 0:
                    LOGGER.warning(
                        "  %-28s naive panel %s has no rows for it", odor, naive_ds
                    )
                else:
                    fig3 = _plot_training_vs_control_for_odor(
                        odor=odor_text,
                        train_per_fly=train_per_fly,
                        ctrl_per_fly=ctrl_per_fly,
                        fps=args.fps,
                        odor_on_s=args.odor_on_s,
                        odor_off_s=args.odor_off_s,
                        ylim=None,   # the naive arm can sit outside the 2-arm range
                        color_key=base_odor_key(odor),
                        train_label=label_a,
                        ctrl_label=label_b,
                        naive_trials=naive_trials,
                        naive_label=f"Naive ({naive_ds})",
                    )
                    naive_dir = args.out_dir / NAIVE_SUBDIR
                    naive_dir.mkdir(parents=True, exist_ok=True)
                    out3 = (
                        naive_dir
                        / f"{_safe_odor_filename(odor)}_trained_vs_control_vs_naive.png"
                    )
                    naive_written.append(out3)
                    if args.overwrite or not out3.exists():
                        fig3.savefig(out3, dpi=DPI, bbox_inches="tight")
                        LOGGER.info("Saved %s", out3)
                    plt.close(fig3)
                    entry["naive_dataset"] = naive_ds
                    entry["n_naive_trials"] = int(naive_trials.shape[0])

        per_odor_meta[odor] = entry

    if wanted_odors and (missing := wanted_odors - matched_odors):
        raise RuntimeError(
            f"--odor labels matched nothing: {sorted(missing)}; available: "
            f"{sorted(set(train) | set(control), key=_sort_key)}"
        )

    prune_stale_figures(args.out_dir, written, pattern=f"*_{tag}.png")
    # The twins' tails ("..._<tag>_median.png") never match "*_<tag>.png", so
    # they get their own prune. Run with or without the flag: without it the
    # keep-list is empty and an earlier run's twins go, as any figure this run
    # did not draw would.
    for suffix in (MEDIAN_SUFFIX, MEAN_VS_MEDIAN_SUFFIX):
        prune_stale_figures(
            args.out_dir, median_written, pattern=f"*_{tag}{suffix}.png"
        )
    if getattr(args, "with_naive", False) and not args.rig_split:
        prune_stale_figures(
            args.out_dir / NAIVE_SUBDIR, naive_written,
            pattern="*_trained_vs_control_vs_naive.png",
        )

    sidecar = {
        "fps": args.fps,
        "odor_on_s": args.odor_on_s,
        "odor_off_s": args.odor_off_s,
        "shared_mean_ylim": list(shared_ylim),
        "batch": args.batch,
        "flagged_flies_csv": args.flagged_flies_csv,
        "genotypes": list(args.genotype),
        "per_odor": per_odor_meta,
        "skipped_odors": skipped,
    }
    if with_median:
        sidecar["shared_median_ylim"] = list(shared_median_ylim)
        sidecar["shared_mean_vs_median_ylim"] = list(shared_mvm_ylim)
    if args.rig_split:
        rigs_a, rigs_b = _parse_rig_split(args.rig_split)
        sidecar.update({
            "dataset": (
                args.train_dataset if args.split_arm == "train"
                else args.control_dataset
            ),
            "split_arm": args.split_arm,
            "group_a": {"label": label_a, "rigs": list(rigs_a)},
            "group_b": {"label": label_b, "rigs": list(rigs_b)},
        })
    else:
        sidecar.update({
            "training_dataset": args.train_dataset,
            "control_dataset": args.control_dataset,
        })
    sidecar_path = args.out_dir / f"{tag}.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    LOGGER.info("Saved %s", sidecar_path)


if __name__ == "__main__":
    main()
