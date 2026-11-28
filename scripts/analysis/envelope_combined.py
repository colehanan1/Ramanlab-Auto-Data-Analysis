#!/usr/bin/env python3
"""Combined distance/angle analytics derived from lab notebooks.

This CLI exposes the distance-percentage × angle workflow that previously
lived in ad-hoc notebooks.  It can

* merge raw testing trials into combined RMS + Hilbert envelope CSVs (optional PNGs),
* copy datasets into secured storage and prune the originals,
* aggregate the direction-value envelopes into a float16 matrix, and
* feed that matrix into the existing reaction-matrix / envelope exporters or
  an overlay plot comparing distance-only versus combined signals.

All commands emphasise single-pass scans and streaming writes so large folders
run efficiently.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from itertools import groupby
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, MutableMapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.signal import hilbert

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(REPO_ROOT), str(SRC_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from fbpipe.config import (
    DatasetOverride,
    Settings,
    get_dataset_override,
    load_raw_config,
    load_settings,
    resolve_config_path,
)
from fbpipe.utils.trial_metadata import (
    TrialMetadata,
    find_sidecar_by_label,
    load_trial_metadata,
)
from fbpipe.utils.fly_type import UNKNOWN_FLY_TYPE, fly_type_for_dir
from fbpipe.odor_constants import canon_rig_odor_token
from fbpipe.utils.rig_anchor import resolve_anchor
from fbpipe.utils.tables import (
    read_table,
    write_table,
    resolve_existing,
    read_schema_columns,
)
from fbpipe.odor_constants import (
    ODOR_CANON,
    DISPLAY_LABEL,
    TESTING_DATASET_ALIAS,
    canon_dataset as _canon_dataset,
    odor_dataset_key as _odor_dataset_key,
    resolve_testing_alias,
)
from fbpipe.plot_style import apply_lab_style

apply_lab_style()
from fbpipe.utils.columns import (
    EYE_CLASS,
    PROBOSCIS_CLASS,
    PROBOSCIS_DISTANCE_COL,
    PROBOSCIS_DISTANCE_PCT_COL,
    find_proboscis_distance_column,
)


AUC_COLUMNS = (
    "AUC-Before",
    "AUC-During",
    "AUC-After",
    "AUC-During-Before-Ratio",
    "AUC-After-Before-Ratio",
    "TimeToPeak-During",
    "Peak-Value",
)

# Pipeline-wide fallback windows (used only when a trial has no sidecar /
# ActiveOFM data). Per-trial values come from ``TrialMetadata`` via
# ``_resolve_trial_meta_for_csv`` below.
BEFORE_FRAMES = 1260
DURING_FRAMES = 1200
AFTER_FRAMES = 1200
DURING_START_FRAME = BEFORE_FRAMES


# Module-level Settings holder. ``run_workflows`` calls ``set_runtime_settings``
# once after loading the config so per-dataset overrides are visible without
# having to thread cfg through every helper signature.
_RUNTIME_SETTINGS: Settings | None = None


def set_runtime_settings(cfg: Settings | None) -> None:
    """Stash a loaded ``Settings`` for downstream metadata lookups.

    Called once by the pipeline entry point so that per-dataset overrides
    (``trial_type_override``, ``figure_output_subdir``) and ``odor_on_s`` /
    ``odor_off_s`` / ``fps_default`` defaults are honoured everywhere.
    """

    global _RUNTIME_SETTINGS
    _RUNTIME_SETTINGS = cfg


def _light_bound_mask(dist_df, dist_path, fly_dir):
    """Frames to leave out of the fly's weighted min/max (stimulus light on),
    or None when ``distance_limits.exclude_light_frames_from_minmax`` is off.

    Under the light YOLO misplaces the eye and the light-evoked PER is usually
    the biggest extension a fly makes, so with the option on the light-only
    trial no longer sets the 0-100 % scale of every odor trace.
    """
    cfg = _RUNTIME_SETTINGS
    from fbpipe.utils.light_frames import light_exclusion_applies, light_frame_mask, trial_meta_for_table

    if cfg is None or not light_exclusion_applies(cfg, fly_dir):
        return None

    meta = trial_meta_for_table(Path(dist_path), Path(fly_dir))
    frames = dist_df["frame"].to_numpy() if "frame" in dist_df.columns else np.arange(len(dist_df))
    lit = light_frame_mask(frames, meta, cfg.minmax_light_before_s, cfg.minmax_light_after_s)
    return lit if lit.any() else None


def _bounds_outside_light(values, lit, scope: str = "min_and_max"):
    """(min, max) of the finite ``values``, light frames (``lit``) left out --
    of the min only when ``scope == "min"`` (the light PER still sets 100 %)."""
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    keep = finite if lit is None else (finite & ~np.asarray(lit, dtype=bool))
    if not keep.any():
        return None
    hi = float(v[finite].max()) if scope == "min" else float(v[keep].max())
    return float(v[keep].min()), hi


# Parses ``<trial_type>_<N>...`` (and optional ``_<odor>``) from a filename so
# we can locate the sidecar pair for callers that hold an *envelope* CSV path
# (e.g. ``<batch>/angle_distance_rms_envelope/training_10_citral_fly1_…csv``)
# instead of the per-trial folder.
_TRIAL_LABEL_FROM_NAME = re.compile(
    r"(?P<type>pretest|training|testing)_(?P<index>\d+)", re.IGNORECASE
)


def _trial_dir_for_label(batch_dir: Path, trial_type: str, trial_index: int) -> Path | None:
    """The per-trial folder of ``(trial_type, trial_index)`` in ``batch_dir``.

    ``<batch>_<type>_<N>`` for a plain batch. A rig batch
    (``august_28_batch_1_rig_3``) names its trial folders WITHOUT the rig
    suffix (``august_28_batch_1_testing_1``), so fall back to the one folder
    ending in ``_<type>_<N>``. ``None`` when there is none, or more than one.
    """

    inferred_dir = batch_dir / f"{batch_dir.name}_{trial_type}_{trial_index}"
    if inferred_dir.is_dir():
        return inferred_dir
    matches = [p for p in batch_dir.glob(f"*_{trial_type}_{trial_index}") if p.is_dir()]
    return matches[0] if len(matches) == 1 else None


def _trial_window_seconds(meta, fps: float) -> tuple[float, float, float]:
    """``(odor_on_s, odor_off_s, duration_s)`` of a trial, on the trace's time base.

    Frames are divided by ``fps``, the rate the trace columns are indexed at,
    never by the sidecar's "achieved" rate: that is frames / wall-clock and so
    drops after a camera stall (36.27 fps for an 8.4 s stall), which pushed a
    window opening on frame 1196 to 33 s. Consumers turn these seconds back
    into frames with the row's fps, so the valve's own frame must round-trip.
    """
    rate = max(float(fps), 1e-6)
    on_s = meta.odor_on_frame / rate if meta.odor_on_frame is not None else float("nan")
    off_s = meta.odor_off_frame / rate if meta.odor_off_frame is not None else float("nan")
    return on_s, off_s, float(meta.n_frames) / rate


def _resolve_trial_meta_for_csv(
    csv_path: Path | str,
    n_frames_hint: int | None = None,
    *,
    memo: MutableMapping[tuple, object] | None = None,
) -> TrialMetadata:
    """Return ``TrialMetadata`` for the trial that owns ``csv_path``.

    Handles two CSV layouts seen in the pipeline:

    1. Per-trial distance CSV — ``<batch>/<trial_dir>/<trial>_fly<N>_distances.csv``.
       Sidecar sits one level up in the batch folder.
    2. Per-fly envelope CSV — ``<batch>/angle_distance_rms_envelope/<label>_fly<N>_…envelope.csv``.
       Sidecar sits in the batch folder (two levels up). The trial folder
       is resolved from the label parsed out of the CSV name.

    Falls back to config defaults when no sidecar / ActiveOFM data can be
    found, so legacy datasets without sidecars continue to work.

    ``memo`` (one dict per ``build_wide_csv`` call) skips the repeat lookups
    for a trial resolved to its own folder: every fly slot of a trial resolves
    to the same trial, and testing trials are resolved twice (baseline pass +
    main loop). The key carries ``n_frames_hint``, so a hit returns exactly
    what the call would have.
    """

    path = Path(csv_path).resolve()
    cfg = _RUNTIME_SETTINGS
    parent = path.parent
    meta_key: tuple | None = None
    # Decide which directory is the batch folder vs the trial folder.
    if parent.name.lower() == "angle_distance_rms_envelope":
        batch_dir = parent.parent
        m = _TRIAL_LABEL_FROM_NAME.search(path.name)
        if m:
            trial_type = m.group("type").lower()
            trial_index = int(m.group("index"))
            trial_key = (str(batch_dir), trial_type, trial_index)
            located = memo.get(("trial", *trial_key)) if memo is not None else None
            if located is None:
                located = (
                    find_sidecar_by_label(batch_dir, trial_type, trial_index),
                    _trial_dir_for_label(batch_dir, trial_type, trial_index),
                )
                if memo is not None:
                    memo[("trial", *trial_key)] = located
            sidecar_pair, trial_folder = located
            if trial_folder is not None:
                # Its own folder keys the cache on this one trial.
                trial_dir = trial_folder
                meta_key = ("meta", *trial_key, n_frames_hint)
            else:
                # No folder of its own (synthetic layouts; one frozen batch):
                # a synthetic path under the batch, as before. That cache file
                # is shared by every trial of the batch and keyed only on the
                # sidecar mtime, so a sidecar-less trial there still reads
                # back whichever trial was cached last. Sidecar-less fixtures
                # (tests/golden/v2, test_multi_fly_pipeline) pin those rows,
                # so this path is left unchanged and unmemoised.
                trial_dir = parent
        else:
            sidecar_pair = (None, None)
            trial_dir = parent
    else:
        trial_dir = parent
        sidecar_pair = None  # let load_trial_metadata discover via find_sidecar

    if meta_key is not None and memo is not None and meta_key in memo:
        return memo[meta_key]  # type: ignore[return-value]
    override: DatasetOverride | None = (
        get_dataset_override(cfg, trial_dir) if cfg is not None else None
    )
    meta = load_trial_metadata(
        trial_dir,
        fps_default=float(cfg.fps_default) if cfg is not None else 40.0,
        odor_on_s_default=float(cfg.odor_on_s) if cfg is not None else 30.0,
        odor_off_s_default=float(cfg.odor_off_s) if cfg is not None else 60.0,
        n_frames_fallback=n_frames_hint,
        dataset_override=override,
        known_datasets=tuple(cfg.datasets) if cfg is not None else (),
        use_cache=True,
        sidecar_pair=sidecar_pair,
    )
    if meta_key is not None and memo is not None:
        memo[meta_key] = meta
    return meta
DURING_END_FRAME = BEFORE_FRAMES + DURING_FRAMES

from fbpipe.analysis.threshold import (
    ThresholdRule,
    symmetric_sigma as _symmetric_sigma,
    upper_sigma as _upper_sigma,
)
from scripts.analysis import envelope_visuals
from scripts.analysis.envelope_visuals import (
    EnvelopePlotConfig,
    MatrixPlotConfig,
    NON_REACTIVE_SPAN_PX,
    compute_non_reactive_flags,
    generate_envelope_plots,
    generate_reaction_matrices,
    get_protocol,
    is_non_reactive_span,
    resolve_dataset_output_dir,
    should_write,
)


def _protocol_for_path(path: Path | str | None = None) -> str:
    """Return the active experiment protocol ('legacy' | 'v2').

    The global protocol (set from ``Settings.protocol`` via ``set_protocol`` at
    pipeline start — the single source of truth shared with ``envelope_visuals``)
    is primary. When ``path`` is supplied and its dataset declares a
    ``DatasetOverride.protocol``, that wins — a clean per-dataset extension point
    (no override currently sets it, so this reduces to the global protocol).
    """

    if path is not None and _RUNTIME_SETTINGS is not None:
        try:
            override = get_dataset_override(_RUNTIME_SETTINGS, path)
        except Exception:
            override = None
        if override is not None and getattr(override, "protocol", None) in ("legacy", "v2"):
            return override.protocol
    return get_protocol()


def _is_legacy(path: Path | str | None = None) -> bool:
    """True when the v1 ("legacy") figure rules should be reproduced."""

    return _protocol_for_path(path) == "legacy"


MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

DISCOVERY_SKIP_PARTS = {
    # Derived analysis products we never want to treat as raw trial input.
    "angle_distance_rms_envelope",
}

# Heuristic tokens used to infer whether a trial belongs to the training or testing phase.
TRAINING_HINT_PREFIXES = (
    "training",
    "train",
    "condition",
    "conditioning",
    "paired",
    "pretrain",
)
TESTING_HINT_PREFIXES = (
    "testing",
    "test",
    "probe",
    "posttest",
    "extinction",
)
# The naive panel the *-Sensitivity-* cohorts run BEFORE training. It used to
# live in TESTING_HINT_PREFIXES, which silently pooled naive trials with
# post-training ones in every figure. It is its own phase — see
# tests/test_pretest_trial_type.py.
PRETEST_HINT_PREFIXES = (
    "pretest",
    "pretesting",
)

ANGLE_COLS = ["angle_centered_pct", "angle_centered_percentage", "angle_pct"]
DIST_COLS = [
    PROBOSCIS_DISTANCE_PCT_COL,
    "distance_percentage_2_8",
    "distance_percentage",
    "distance_percent",
    "distance_pct",
    "distance_percentage_2_6",
    "measure",
    "value",
]
# Per-fly normalization: combined metric is d_px * angle_multiplier, then
# normalized to [0, 100] using per-fly_number weighted gmin/gmax.
WEIGHTED_EFFECTIVE_MAX_FLOOR = 150.0  # px floor for d_px_weighted normalization
LOW_MAX_FLAG_THRESHOLD_PX = 50.0
TIME_COLS = ["time_s", "time_seconds", "t_s", "time"]
TIMESTAMP_COLS = ["UTC_ISO", "Timestamp", "Number", "MonoNs"]
FRAME_COLS = ["Frame", "FrameNumber", "Frame Number"]
# Group 3 captures the odor suffix but stops before _fly or _distances
# e.g. "testing_3_Benzaldehyde_fly1_distances..." → ("testing", "3", "Benzaldehyde")
# e.g. "testing_3_fly1_distances..." → ("testing", "3", None)
TRIAL_REGEX = re.compile(
    r"(pretest|testing|training)_(\d+)(?:_((?!fly\d|distances)[A-Za-z0-9._-]+?))?(?:_fly\d|_distances|$)",
    re.IGNORECASE,
)
# v1 ("legacy") regex: group 3 greedily captures the entire suffix after the
# trial index, so a stem like ``testing_3_Benzaldehyde_fly1_distances_...`` keeps
# the full ``Benzaldehyde_fly1_distances_...`` as the trial label — matching v1's
# label strings (and therefore its code_maps / matrix metadata) exactly.
TRIAL_REGEX_LEGACY = re.compile(r"(pretest|testing|training)_(\d+)(?:_(.+))?", re.IGNORECASE)


def _trial_regex(path: Path | str | None = None) -> "re.Pattern[str]":
    """Trial-name regex for the active protocol (legacy = greedy v1 suffix)."""

    return TRIAL_REGEX_LEGACY if _is_legacy(path) else TRIAL_REGEX


TESTING_REGEX = re.compile(r"testing_(\d+)(?:_(.+))?", re.IGNORECASE)
TRAINING_REGEX = re.compile(r"training_(\d+)(?:_(.+))?", re.IGNORECASE)
PRETEST_REGEX = re.compile(r"pretest_(\d+)(?:_(.+))?", re.IGNORECASE)
# Phase -> the regex that keys its trials. Order matters: "testing" first keeps
# the arm ordering the pre-pretest pipeline produced.
TRIAL_TYPE_REGEXES: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("testing", TESTING_REGEX),
    ("training", TRAINING_REGEX),
    ("pretest", PRETEST_REGEX),
)
FLY_SLOT_REGEX = re.compile(r"(fly\d+)_distances", re.IGNORECASE)
FLY_NUMBER_REGEX = re.compile(r"fly\s*[_-]?\s*(\d+)", re.IGNORECASE)

ANCHOR_X = 1080.0
ANCHOR_Y = 540.0

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DISTANCE_LIMITS = (70.0, 250.0)


def compute_tracking_quality_per_trial(
    trial_csv: Path,
    max_missing_frames: int = 5000,
    max_missing_pct: float = 50.0,
) -> dict[str, object]:
    """
    Assess proboscis detection quality for a single trial.

    This function loads the per-frame distance CSV and counts how many frames
    have missing proboscis coordinates (NaN or invalid values). If the count
    exceeds the threshold, the trial is flagged as having poor tracking quality.

    Args:
        trial_csv: Path to the trial distance CSV file
        max_missing_frames: Absolute threshold for missing frames
        max_missing_pct: Percentage threshold for missing frames (0-100)

    Returns:
        Dictionary with keys:
        - total_frames: Total number of frames in trial
        - missing_frames: Count of frames with missing proboscis detection
        - pct_missing: Percentage of frames missing (0-100)
        - flagged: Boolean, True if exceeds either threshold
        - reason: String describing why flagged (if applicable)
    """
    try:
        df = pd.read_csv(trial_csv)
    except Exception as exc:
        print(f"[WARN] compute_tracking_quality: Could not read {trial_csv}: {exc}")
        return {
            "total_frames": 0,
            "missing_frames": 0,
            "pct_missing": 0.0,
            "flagged": False,
            "reason": f"read_error: {exc}",
        }

    # Identify proboscis columns (class_8 or prob)
    prob_cols = [
        col for col in df.columns
        if 'prob' in col.lower() or 'class_8' in col.lower() or 'class8' in col.lower()
    ]

    # Specifically look for coordinate columns
    prob_coord_cols = [
        col for col in prob_cols
        if any(x in col.lower() for x in ['_x', '_y', 'x_', 'y_'])
    ]

    if not prob_coord_cols:
        # No proboscis columns found; assume fully tracked
        return {
            "total_frames": len(df),
            "missing_frames": 0,
            "pct_missing": 0.0,
            "flagged": False,
            "reason": "no_prob_columns",
        }

    # Count frames where ANY proboscis coordinate is missing
    is_missing = df[prob_coord_cols].isna().any(axis=1)
    num_missing = int(is_missing.sum())
    total = len(df)
    pct_missing = 100.0 * num_missing / total if total > 0 else 0.0

    # Apply thresholds
    flagged_abs = num_missing > max_missing_frames
    flagged_pct = pct_missing > max_missing_pct
    flagged = flagged_abs or flagged_pct

    reason = None
    if flagged:
        if flagged_abs:
            reason = f"absolute_{num_missing}_frames"
        elif flagged_pct:
            reason = f"percentage_{pct_missing:.1f}%"

    return {
        "total_frames": total,
        "missing_frames": num_missing,
        "pct_missing": pct_missing,
        "flagged": flagged,
        "reason": reason,
    }


def _load_distance_stats(fly_dir: Path, slot_label: str | None) -> tuple[float, float] | None:
    """Return pixel min/max from the cached eye stats JSON for the slot."""

    candidates: list[Path] = []
    slot_token = (slot_label or "").strip().lower()
    if slot_token:
        candidates.append(fly_dir / f"{slot_token}_global_distance_stats_class_{EYE_CLASS}.json")
        candidates.append(fly_dir / f"{slot_token}_global_distance_stats_class_2.json")
    candidates.append(fly_dir / f"global_distance_stats_class_{EYE_CLASS}.json")
    candidates.append(fly_dir / "global_distance_stats_class_2.json")

    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Failed to read distance stats {path}: {exc}")
            continue
        try:
            gmin = float(data["global_min"])
            gmax = float(data["global_max"])
        except (KeyError, TypeError, ValueError):
            print(f"[WARN] Malformed distance stats {path}: {data}")
            continue
        if not (math.isfinite(gmin) and math.isfinite(gmax)):
            continue
        return gmin, gmax
    return None


def _iter_table_files(directory: Path, stem_glob: str) -> Iterator[Path]:
    """Yield one file per logical stem under ``directory`` matching ``stem_glob``.

    Both ``.parquet`` and ``.csv`` are considered; when a stem exists in both
    formats the ``.parquet`` is yielded and the ``.csv`` is skipped (parquet is
    the canonical pipeline output). ``stem_glob`` must NOT include an extension.
    """
    seen: set[str] = set()
    for suffix in (".parquet", ".csv"):
        for path in sorted(directory.glob(stem_glob + suffix)):
            if not path.is_file():
                continue
            if path.stem in seen:
                continue
            seen.add(path.stem)
            yield path


def _read_trial_table(
    path: Path,
    *,
    columns: Sequence[str] | None = None,
    nrows: int | None = None,
    dtype: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Read a per-trial table (parquet or csv) with optional column/row limits.

    Translates the column-subset (``usecols`` vs ``columns``), row-limit and
    ``dtype`` arguments across the two backends so call sites stay format-blind.
    """
    p = resolve_existing(path) or Path(path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(
            p, engine="pyarrow", columns=list(columns) if columns is not None else None
        )
        if nrows is not None:
            df = df.iloc[: max(0, int(nrows))]
        if dtype:
            df = df.astype({k: v for k, v in dtype.items() if k in df.columns})
        return df
    read_kwargs: dict[str, object] = {}
    if columns is not None:
        read_kwargs["usecols"] = list(columns)
    if nrows is not None:
        read_kwargs["nrows"] = int(nrows)
    if dtype:
        read_kwargs["dtype"] = dict(dtype)
    return pd.read_csv(p, **read_kwargs)


def _table_num_rows(path: Path) -> int:
    """Row count for a parquet (footer) or csv (line count) table; 0 on error."""
    p = resolve_existing(path) or Path(path)
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as _pq

        return int(_pq.read_metadata(p).num_rows)
    with open(p, "rb") as fh:
        return max(0, sum(1 for _ in fh) - 1)  # subtract header


def _iter_slot_distance_csvs(fly_dir: Path, slot_label: str | None) -> Iterator[Path]:
    """Yield testing/training eye-proboscis distance tables (parquet or csv)."""

    rms_dir = fly_dir / "RMS_calculations"
    if not rms_dir.is_dir():
        return
    slot_token = (slot_label or "").strip().lower()
    stem_glob = f"*{slot_token}_distances" if slot_token else "*_distances"
    for path in _iter_table_files(rms_dir, stem_glob):
        if TRIAL_REGEX.search(path.stem.lower()) is None:
            continue
        yield path


def _d_px_from_coords(df: pd.DataFrame) -> np.ndarray | None:
    """Compute pixel distances from eye/proboscis coordinate columns in a DataFrame.

    Returns None if the required coordinate columns are not found.
    """

    x2_col = _resolve_column_alias(
        df,
        f"x_class{EYE_CLASS}",
        f"x_class_{EYE_CLASS}",
        f"class{EYE_CLASS}_x",
        "x_class2",
        "x_class_2",
        "class2_x",
    )
    y2_col = _resolve_column_alias(
        df,
        f"y_class{EYE_CLASS}",
        f"y_class_{EYE_CLASS}",
        f"class{EYE_CLASS}_y",
        "y_class2",
        "y_class_2",
        "class2_y",
    )
    x8_col = _resolve_column_alias(
        df,
        f"x_class{PROBOSCIS_CLASS}",
        f"x_class_{PROBOSCIS_CLASS}",
        f"class{PROBOSCIS_CLASS}_x",
        "x_class8",
        "x_class_8",
        "class8_x",
        "x_proboscis",
        "x_class6",
        "x_class_6",
        "class6_x",
    )
    y8_col = _resolve_column_alias(
        df,
        f"y_class{PROBOSCIS_CLASS}",
        f"y_class_{PROBOSCIS_CLASS}",
        f"class{PROBOSCIS_CLASS}_y",
        "y_class8",
        "y_class_8",
        "class8_y",
        "y_proboscis",
        "y_class6",
        "y_class_6",
        "class6_y",
    )

    if not all((x2_col, y2_col, x8_col, y8_col)):
        return None

    x2 = pd.to_numeric(df[x2_col], errors="coerce").to_numpy(dtype=float, copy=False)
    y2 = pd.to_numeric(df[y2_col], errors="coerce").to_numpy(dtype=float, copy=False)
    x8 = pd.to_numeric(df[x8_col], errors="coerce").to_numpy(dtype=float, copy=False)
    y8 = pd.to_numeric(df[y8_col], errors="coerce").to_numpy(dtype=float, copy=False)
    distances = np.sqrt((x2 - x8) ** 2 + (y2 - y8) ** 2)
    return distances.astype(float, copy=False)


def _class2_distances(csv_path: Path) -> np.ndarray:
    """Compute pixel distances between eye and proboscis detections."""

    try:
        df = read_table(csv_path)
    except Exception as exc:
        print(f"[WARN] Could not read raw distance columns from {csv_path.name}: {exc}")
        return np.empty(0, dtype=float)

    result = _d_px_from_coords(df)
    if result is None:
        print(f"[WARN] {csv_path.name} missing eye/proboscis columns")
        return np.empty(0, dtype=float)
    return result


def _compute_distance_trimmed_span(
    fly_dir: Path,
    slot_label: str | None,
    *,
    class2_min: float,
    class2_max: float,
) -> tuple[float, float, int] | None:
    """Return (trimmed_min, trimmed_max, sample_count) from raw class-2 traces."""

    samples: list[np.ndarray] = []
    for csv_path in _iter_slot_distance_csvs(fly_dir, slot_label):
        distances = _class2_distances(csv_path)
        if distances.size == 0:
            continue
        mask = np.isfinite(distances) & (distances >= class2_min) & (distances <= class2_max)
        if not np.any(mask):
            continue
        samples.append(distances[mask])

    if not samples:
        return None

    combined = np.concatenate(samples)
    if combined.size == 0:
        return None

    trimmed_min = float(np.nanpercentile(combined, 0.01))
    trimmed_max = float(np.nanpercentile(combined, 99.99))
    return trimmed_min, trimmed_max, combined.size


def _resolve_distance_limits(
    distance_limits: tuple[float, float] | None,
    config_path: str | Path | None,
) -> tuple[float, float]:
    if distance_limits is not None:
        lower, upper = distance_limits
        return float(lower), float(upper)

    cfg_path = resolve_config_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    try:
        settings = load_settings(cfg_path)
        return float(settings.class2_min), float(settings.class2_max)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(
            "[WARN] build_wide_csv: failed to load distance limits from "
            f"{cfg_path} ({exc}); falling back to defaults"
        )
        return float(DEFAULT_DISTANCE_LIMITS[0]), float(DEFAULT_DISTANCE_LIMITS[1])

MANDATORY_WIDE_EXCLUDES: set[Path] = set()

HEXANOL = "Hexanol"

PRIMARY_ODOR_LABEL = {
    "EB-Control": "Ethyl Butyrate",
    "Hex-Control": HEXANOL,
    "Hex-Control-24": HEXANOL,
    "Hex-Control-24-2": HEXANOL,
    "Hex-Control-36": HEXANOL,
    "Hex-Control-24-02": HEXANOL,
    "Hex-Control-24-002": HEXANOL,
    "Hex-Control-24-0002": HEXANOL,
    "Benz-Control": "Benzaldehyde",
    "Benz-Control-24-2": "Benzaldehyde",
    "Benz-Control-24-02": "Benzaldehyde",
    "3OCT-Control-24-2": "3-Octanol",
}

TRAINING_ODOR_SCHEDULE_DEFAULT = {
    1: "Benzaldehyde",
    2: "Benzaldehyde",
    3: "Benzaldehyde",
    4: "Benzaldehyde",
    5: HEXANOL,
    6: "Benzaldehyde",
    7: HEXANOL,
    8: "Benzaldehyde",
}

TRAINING_ODOR_SCHEDULE_OVERRIDES = {
    "Hex-Control": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Control-24": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Control-24-2": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Control-36": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Control-24-02": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Control-24-002": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Control-24-0002": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Training": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Training-24": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Training-24-2": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Training-36": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Training-24-002": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "Hex-Training-24-0002": {
        1: HEXANOL,
        2: HEXANOL,
        3: HEXANOL,
        4: HEXANOL,
        5: "Apple Cider Vinegar",
        6: HEXANOL,
        7: "Apple Cider Vinegar",
        8: HEXANOL,
    },
    "EB-Control": {
        1: "Ethyl Butyrate",
        2: "Ethyl Butyrate",
        3: "Ethyl Butyrate",
        4: "Ethyl Butyrate",
        5: HEXANOL,
        6: "Ethyl Butyrate",
        7: HEXANOL,
        8: "Ethyl Butyrate",
    },
    "EB-Training": {
        1: "Ethyl Butyrate",
        2: "Ethyl Butyrate",
        3: "Ethyl Butyrate",
        4: "Ethyl Butyrate",
        5: HEXANOL,
        6: "Ethyl Butyrate",
        7: HEXANOL,
        8: "Ethyl Butyrate",
    },
    "EB-Training(No-Operant)": {
        1: "Ethyl Butyrate",
        2: "Ethyl Butyrate",
        3: "Ethyl Butyrate",
        4: "Ethyl Butyrate",
        5: HEXANOL,
        6: "Ethyl Butyrate",
        7: HEXANOL,
        8: "Ethyl Butyrate",
    },
    "AIR-Training": {
        1: "AIR",
        2: "AIR",
        3: "AIR",
        4: "AIR",
        5: HEXANOL,
        6: "AIR",
        7: HEXANOL,
        8: "AIR",
    },
    "3OCT-Training": {
        1: "3-Octanol",
        2: "3-Octanol",
        3: "3-Octanol",
        4: "3-Octanol",
        5: HEXANOL,
        6: "3-Octanol",
        7: HEXANOL,
        8: "3-Octanol",
    },
    "3OCT-Training-24-2": {
        1: "3-Octanol",
        2: "3-Octanol",
        3: "3-Octanol",
        4: "3-Octanol",
        5: HEXANOL,
        6: "3-Octanol",
        7: HEXANOL,
        8: "3-Octanol",
    },
    "3OCT-Control-24-2": {
        1: "3-Octanol",
        2: "3-Octanol",
        3: "3-Octanol",
        4: "3-Octanol",
        5: HEXANOL,
        6: "3-Octanol",
        7: HEXANOL,
        8: "3-Octanol",
    },
    "ACV": {
        1: "Apple Cider Vinegar",
        2: "Apple Cider Vinegar",
        3: "Apple Cider Vinegar",
        4: "Apple Cider Vinegar",
        5: HEXANOL,
        6: "Apple Cider Vinegar",
        7: HEXANOL,
        8: "Apple Cider Vinegar",
    },
    "ACV-Training": {
        1: "Apple Cider Vinegar",
        2: "Apple Cider Vinegar",
        3: "Apple Cider Vinegar",
        4: "Apple Cider Vinegar",
        5: HEXANOL,
        6: "Apple Cider Vinegar",
        7: HEXANOL,
        8: "Apple Cider Vinegar",
    },
    # ── Manual / sucrose-trained fly datasets ──
    "manual_3-octonol": {
        1: "3-Octanol", 2: "3-Octanol", 3: "3-Octanol",
        4: "3-Octanol", 5: "3-Octanol", 6: "3-Octanol",
    },
    "manual_10s_Odor_Benz": {
        1: "Benzaldehyde", 2: "Benzaldehyde", 3: "Benzaldehyde",
        4: "Benzaldehyde", 5: "Benzaldehyde", 6: "Benzaldehyde",
        7: "Benzaldehyde", 8: "Benzaldehyde",
    },
    "manual_ACV": {
        1: "Apple Cider Vinegar", 2: "Apple Cider Vinegar",
        3: "Apple Cider Vinegar", 4: "Apple Cider Vinegar",
        5: "Apple Cider Vinegar", 6: "Apple Cider Vinegar",
    },
    "manual_Benz": {
        1: "Benzaldehyde", 2: "Benzaldehyde", 3: "Benzaldehyde",
        4: "Benzaldehyde", 5: "Benzaldehyde", 6: "Benzaldehyde",
    },
    "manual_EB": {
        1: "Ethyl Butyrate", 2: "Ethyl Butyrate", 3: "Ethyl Butyrate",
        4: "Ethyl Butyrate", 5: "Ethyl Butyrate", 6: "Ethyl Butyrate",
    },
    "manual_ret_EB": {
        1: "Ethyl Butyrate", 2: "Ethyl Butyrate", 3: "Ethyl Butyrate",
        4: "Ethyl Butyrate", 5: HEXANOL, 6: "Ethyl Butyrate",
        7: HEXANOL, 8: "Ethyl Butyrate",
    },
}



# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _normalise_roots(roots: Sequence[str | os.PathLike[str]]) -> list[Path]:
    resolved: list[Path] = []
    for root in roots:
        path = Path(root).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Not a directory: {path}")
        resolved.append(path)
    return resolved


def _safe_dirname(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "export"


def _trial_num(label: str) -> int:
    match = re.search(r"(\d+)", str(label))
    return int(match.group(1)) if match else -1


def _trained_label(dataset_canon: str) -> str:
    dataset_key = _odor_dataset_key(dataset_canon)
    return PRIMARY_ODOR_LABEL.get(
        dataset_key, DISPLAY_LABEL.get(dataset_key, dataset_key)
    )


def _training_odor(dataset_canon: str, number: int) -> str | None:
    schedule = TRAINING_ODOR_SCHEDULE_OVERRIDES.get(dataset_canon)
    if schedule and number in schedule:
        return schedule[number]
    return TRAINING_ODOR_SCHEDULE_DEFAULT.get(number)


def _display_odor(dataset_canon: str, trial_label: str) -> str:
    dataset_key = _odor_dataset_key(dataset_canon)
    number = _trial_num(trial_label)
    label_lower = str(trial_label).lower()

    if "training" in label_lower:
        odor_name = _training_odor(dataset_key, number)
        if odor_name:
            return odor_name
        return DISPLAY_LABEL.get(dataset_key, dataset_key)

    dataset_for_testing = resolve_testing_alias(dataset_key)

    if dataset_for_testing == "Hex-Control":
        if number in (1, 3):
            return "Apple Cider Vinegar"
        if number in (2, 4):
            return HEXANOL
    else:
        if number in (1, 3):
            return HEXANOL
    if number in (2, 4, 5):
        return DISPLAY_LABEL.get(
            dataset_for_testing, DISPLAY_LABEL.get(dataset_key, dataset_key)
        )

    mapping = {
        "ACV": {
            6: "3-Octanol",
            7: "Ethyl Butyrate",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "3-octonol": {6: "Benzaldehyde", 7: "Citral", 8: "Linalool"},
        "Benz": {6: "Citral", 7: "Linalool"},
        "Benz-Control": {6: "Apple Cider Vinegar", 7: "3-Octanol", 8: "Ethyl Butyrate", 9: "Citral", 10: "Linalool"},
        "EB": {6: "Apple Cider Vinegar", 7: "3-Octanol", 8: "Benzaldehyde", 9: "Citral", 10: "Linalool"},
        "EB-Control": {
            6: "Apple Cider Vinegar",
            7: "3-Octanol",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "Hex-Control": {6: "Benzaldehyde", 7: "3-Octanol", 8: "Ethyl Butyrate", 9: "Citral", 10: "Linalool"},
        "10s_Odor_Benz": {6: "Benzaldehyde", 7: "Benzaldehyde"},
        "AIR-Training": {
            1: "Hexanol",
            2: "AIR",
            3: "Hexanol",
            4: "AIR",
            5: "AIR",
            6: "Apple Cider Vinegar",
            7: "Ethyl Butyrate",
            8: "Benzaldehyde",
            9: "Citral",
            10: "3-Octanol",
        },
        "ACV-Training": {
            6: "3-Octanol",
            7: "Ethyl Butyrate",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "3OCT-Training": {
            6: "Apple Cider Vinegar",
            7: "Ethyl Butyrate",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "3OCT-Control-24-2": {
            6: "Apple Cider Vinegar",
            7: "Ethyl Butyrate",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        # ── Manual / sucrose-trained fly datasets ──
        "manual_3-octonol": {
            1: "Hexanol", 2: "3-Octanol", 3: "Hexanol", 4: "3-Octanol",
            5: "3-Octanol", 6: "Benzaldehyde", 7: "Citral", 8: "Linalool",
        },
        "manual_10s_Odor_Benz": {
            1: "Hexanol", 2: "Benzaldehyde", 3: "Hexanol", 4: "Benzaldehyde",
            5: "Benzaldehyde", 6: "Benzaldehyde", 7: "Benzaldehyde",
        },
        "manual_ACV": {
            1: "Hexanol", 2: "Apple Cider Vinegar", 3: "Hexanol",
            4: "Apple Cider Vinegar", 5: "Apple Cider Vinegar",
            6: "3-Octanol", 7: "Ethyl Butyrate", 8: "Benzaldehyde", 9: "Citral",
        },
        "manual_Benz": {
            1: "Hexanol", 2: "Benzaldehyde", 3: "Hexanol",
            4: "Benzaldehyde", 5: "Benzaldehyde",
        },
        "manual_EB": {
            1: "Hexanol", 2: "Ethyl Butyrate", 3: "Hexanol",
            4: "Ethyl Butyrate", 5: "Ethyl Butyrate",
            6: "Apple Cider Vinegar", 7: "3-Octanol", 8: "Benzaldehyde",
            9: "Citral", 10: "Linalool",
        },
        "manual_ret_EB": {
            1: "Hexanol", 2: "Ethyl Butyrate", 3: "Hexanol",
            4: "Ethyl Butyrate", 5: "Ethyl Butyrate",
            6: "Apple Cider Vinegar", 7: "3-Octanol", 8: "Benzaldehyde",
            9: "Citral", 10: "Linalool",
        },
    }

    if dataset_for_testing in mapping:
        return mapping[dataset_for_testing].get(number, trial_label)
    return mapping.get(dataset_key, {}).get(number, trial_label)


def _is_trained(dataset_canon: str, odor_name: str) -> bool:
    trained = _trained_label(dataset_canon)
    return odor_name.strip().lower() == trained.strip().lower()


_COLUMN_LOOKUP_ALIASES: dict[str, tuple[str, ...]] = {
    "combined_base": ("combined_pct",),
    "combined_pct": ("combined_base",),
}


def _pick_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for column in candidates:
        if column in df.columns:
            return column
        for alias in _COLUMN_LOOKUP_ALIASES.get(column, ()):
            if alias in df.columns:
                return alias
    return None


def _time_axis(df: pd.DataFrame, fps_default: float) -> np.ndarray:
    col = _pick_column(df, TIME_COLS)
    if col:
        return pd.to_numeric(df[col], errors="coerce").to_numpy()
    if "frame" in df.columns:
        frames = pd.to_numeric(df["frame"], errors="coerce").to_numpy()
        return frames / max(fps_default, 1e-9)
    return np.arange(len(df), dtype=float) / max(fps_default, 1e-9)


def _rolling_rms(values: np.ndarray, window: int) -> np.ndarray:
    series = pd.Series(pd.to_numeric(values, errors="coerce"), copy=False).fillna(0.0)
    return (
        series.pow(2)
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .pow(0.5)
        .to_numpy()
    )


def _hilbert_envelope(values: np.ndarray, window: int) -> np.ndarray:
    env = np.abs(hilbert(np.nan_to_num(values, nan=0.0)))
    return (
        pd.Series(env)
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


def _angle_multiplier(angle_pct: np.ndarray) -> np.ndarray:
    """
    Convert angle percentage (-100 to +100) to continuous multiplier (1.0 to 2.0).

    - Negative/zero angles (-100 to 0): multiplier = 1.0 (no penalty)
    - Positive angles (0 to +100): logarithmic scale from 1.0 to 2.0

    Uses ln(1 + x*(e-1)) so that:
    -  ≤0% → 1.0×  (flat, no penalty)
    - +50% ≈ 1.62×  (most of the gain happens early)
    - +100% → 2.0×
    """
    pct = np.asarray(angle_pct, dtype=float)
    pct = np.clip(pct, -100.0, 100.0)

    # Logarithmic: 1.0 + ln(1 + (pct/100)*(e-1))
    # At 0%: 1+ln(1)=1.0, at 100%: 1+ln(e)=2.0
    multiplier = np.where(
        pct <= 0.0,
        1.0,
        1.0 + np.log1p((pct / 100.0) * (np.e - 1.0)),
    )

    return multiplier


def _extract_fly_number(*candidates: Optional[str]) -> Optional[int]:
    for candidate in candidates:
        if not candidate:
            continue
        match = FLY_NUMBER_REGEX.search(candidate)
        if not match:
            continue
        try:
            return int(match.group(1))
        except ValueError:
            print(f"[WARN] fly number token in '{candidate}' was not a valid integer.")
    return None


def _path_tokens(path: Path) -> set[str]:
    """Break a path into normalised tokens used for heuristic matching."""

    tokens: set[str] = set()
    for part in path.parts:
        lower = part.lower()
        tokens.add(lower)
        for token in re.split(r"[^a-z0-9]+", lower):
            if token:
                tokens.add(token)
    return tokens


def _hint_prefixes(base: Sequence[str], overrides: str | None) -> tuple[str, ...]:
    """Merge default hint prefixes with optional overrides from the environment."""

    dedup: dict[str, None] = {hint: None for hint in base}
    if overrides:
        for raw in re.split(r"[,\s;:|]+", overrides):
            token = raw.strip().lower()
            if token:
                dedup.setdefault(token, None)
    return tuple(dedup.keys())


def _training_hints() -> tuple[str, ...]:
    return _hint_prefixes(TRAINING_HINT_PREFIXES, os.environ.get("FBPIPE_TRAINING_HINTS"))


def _testing_hints() -> tuple[str, ...]:
    return _hint_prefixes(TESTING_HINT_PREFIXES, os.environ.get("FBPIPE_TESTING_HINTS"))


def _pretest_hints() -> tuple[str, ...]:
    return _hint_prefixes(PRETEST_HINT_PREFIXES, os.environ.get("FBPIPE_PRETEST_HINTS"))


def _match_hint(tokens: Iterable[str], hints: Sequence[str]) -> tuple[int, str] | None:
    """Return the longest hint prefix that matches any token."""

    best: tuple[int, str] | None = None
    for hint in hints:
        for token in tokens:
            if token == hint or token.startswith(hint):
                candidate = (len(hint), hint)
                if best is None or candidate[0] > best[0]:
                    best = candidate
    return best


def _skip_discovery_reason(path: Path, root: Path) -> str | None:
    """Return a short reason for skipping this path, or None when it should be inspected."""

    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        return "external"

    lower_parts = [part.lower() for part in rel_parts]
    if any(part.startswith(".") for part in lower_parts):
        return "hidden"
    if any(part in DISCOVERY_SKIP_PARTS for part in lower_parts):
        return "derived"
    return None


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_month_folder(path: Path) -> bool:
    return path.is_dir() and path.name.lower().startswith(MONTHS)


def _infer_category(path: Path) -> str:
    # Per-dataset override (e.g. RandomPanel: every trial folder is named
    # ``..._training_N`` even though the trials are actually testing) wins
    # over folder/cycle heuristics. This is a v2 mechanism; the legacy protocol
    # reproduces v1, which used filename/path heuristics only.
    if not _is_legacy(path):
        cfg = _RUNTIME_SETTINGS
        if cfg is not None:
            try:
                override = get_dataset_override(cfg, path)
            except Exception:
                override = None
            if override is not None and override.trial_type_override in ("training", "testing"):
                return override.trial_type_override

    # Prioritize filename over parent folder names to handle cases like
    # "opto_EB(6-training)/.../_testing_1_..." where parent has "training"
    # but filename has "testing"

    # First check just the filename
    filename_tokens = set()
    lower = path.stem.lower()
    filename_tokens.add(lower)
    for token in re.split(r"[^a-z0-9]+", lower):
        if token:
            filename_tokens.add(token)

    # If filename clearly indicates one type, use that
    resolved = _resolve_category(filename_tokens)
    if resolved is not None:
        return resolved

    # If ambiguous or not found in filename, check full path
    resolved = _resolve_category(_path_tokens(path))
    if resolved is not None:
        return resolved
    return "testing"


# Tie-break when two phases match hints of the same length. Training winning
# over testing is v1 behaviour and is preserved; pretest sits between them so a
# path carrying both "pretest" and "testing" resolves to the more specific one.
_CATEGORY_TIE_ORDER = {"training": 2, "pretest": 1, "testing": 0}


def _resolve_category(tokens: Iterable[str]) -> str | None:
    """Pick the phase whose longest hint matches ``tokens``, or None if unclear.

    A single unambiguous match wins outright. When several phases match, the
    longest hint wins ("pretest" beats "test"), with ``_CATEGORY_TIE_ORDER``
    breaking exact ties.
    """

    tokens = list(tokens)
    hits = [
        (match[0], _CATEGORY_TIE_ORDER[name], name)
        for name, match in (
            ("training", _match_hint(tokens, _training_hints())),
            ("pretest", _match_hint(tokens, _pretest_hints())),
            ("testing", _match_hint(tokens, _testing_hints())),
        )
        if match
    ]
    if not hits:
        return None
    return max(hits)[2]


def _build_odor_map(fly_dir: Path) -> dict[str, str]:
    """Scan original recording CSVs in a fly directory to map trial labels to odor names.

    Looks for files like: output_..._testing_3_Benzaldehyde_20260410_....csv
    Searches both the given directory and alternate base paths (flys_New ↔ Data-secured-New).
    Returns: {"testing_3": "Benzaldehyde", "training_1": "Hexanol", ...}
    """
    odor_map: dict[str, str] = {}
    # The odor token may be an odor PAIR, "<odor1>_then_<odor2>" (IAA odor-pair
    # protocol, 2026-11-13); without the optional group a pair trial got no odor.
    pat = re.compile(
        r"(pretest|testing|training)_(\d+)_"
        r"([A-Za-z0-9][A-Za-z0-9 .()-]+?(?:_then_[A-Za-z0-9][A-Za-z0-9 .()-]+?)?)_\d{8}_",
        re.IGNORECASE,
    )

    # Try the given directory and alternate base paths where recording CSVs may live
    search_dirs = [fly_dir]
    fly_rel = fly_dir.name  # e.g., "april_10_batch_3"
    dataset_name = fly_dir.parent.name  # e.g., "Hex-Control-24-0.005"
    alt_bases = [
        Path("/home/ramanlab/Documents/cole/Data/flys_New"),
        Path("/securedstorage/DATAsec/cole/Data-secured-New"),
    ]
    for base in alt_bases:
        alt = base / dataset_name / fly_rel
        if alt != fly_dir and alt.is_dir():
            search_dirs.append(alt)

    for search_dir in search_dirs:
        for csv_path in search_dir.glob("output_*.csv"):
            if csv_path.name.startswith("sensors_"):
                continue
            m = pat.search(csv_path.stem)
            if m:
                key = f"{m.group(1).lower()}_{m.group(2)}"
                if key not in odor_map:
                    odor_map[key] = canon_rig_odor_token(m.group(3))
        if odor_map:
            break  # found in this directory, no need to check others
    return odor_map


# Module-level cache so we don't rescan for every trial in the same fly
_odor_map_cache: dict[str, dict[str, str]] = {}


def _get_odor_map(fly_dir: Path) -> dict[str, str]:
    """Cached odor map for a fly directory."""
    key = str(fly_dir)
    if key not in _odor_map_cache:
        _odor_map_cache[key] = _build_odor_map(fly_dir)
    return _odor_map_cache[key]


def _trial_label(path: Path, odor_map: dict[str, str] | None = None) -> str:
    regex = _trial_regex(path)
    match = regex.search(path.stem)
    if not match:
        chain = f"{path.stem}/" + "/".join(parent.name for parent in path.parents)
        match = regex.search(chain)
    if match:
        label = f"{match.group(1).lower()}_{match.group(2)}"
        if match.group(3):
            label += f"_{match.group(3)}"
        elif odor_map and not _is_legacy(path):
            # No odor suffix in filename — look up from recording CSV names.
            # v1 ("legacy") has no odor-map concept, so this is v2-only.
            odor = odor_map.get(label)
            if odor:
                label += f"_{odor}"
        return label
    trailing = re.search(r"(\d+)(?:_[a-z]+)?$", path.stem, re.IGNORECASE)
    if trailing:
        return f"{_infer_category(path)}_{trailing.group(1)}"
    return path.stem


def _locate_trials(
    fly_dir: Path,
    suffix_globs: Iterable[str] | str,
    required_cols: Sequence[str],
) -> list[tuple[str, Path, str]]:
    patterns = [suffix_globs] if isinstance(suffix_globs, str) else list(suffix_globs)
    root_resolved = fly_dir.resolve()
    month_dirs = sorted(
        {p.resolve() for p in fly_dir.rglob("*") if _is_month_folder(p)},
        key=str,
    )
    if month_dirs:
        print(
            f"[DEBUG] {fly_dir.name}: discovered {len(month_dirs)} month directory(ies) for legacy layouts."
        )
    else:
        print(f"[DEBUG] {fly_dir.name}: no month-named directories detected; using full recursive scan.")

    candidates: dict[Path, tuple[str, Path]] = {}
    seen_stems: set[str] = set()
    skip_counts: Counter[str] = Counter()
    total_matches = 0

    for pattern in patterns:
        matches = list(fly_dir.rglob(pattern))
        print(
            f"[DEBUG] {fly_dir.name}: pattern '{pattern}' yielded {len(matches)} match(es) before filtering."
        )
        for path in matches:
            total_matches += 1
            if not path.is_file():
                skip_counts["non-file"] += 1
                continue

            real = path.resolve()
            reason = _skip_discovery_reason(real, root_resolved)
            if reason:
                skip_counts[reason] += 1
                continue

            # Same logical trial in both formats: parquet patterns run first, so
            # a csv whose stem was already taken by a parquet is skipped.
            if real not in candidates and real.stem in seen_stems:
                skip_counts["dup-format"] += 1
                continue

            origin = "month" if any(_within(real, month_dir) for month_dir in month_dirs) else "recursive"
            seen_stems.add(real.stem)
            existing = candidates.get(real)
            if existing:
                prev_origin, _ = existing
                if prev_origin == "month":
                    continue
                if origin == "month":
                    candidates[real] = (origin, path)
                continue
            candidates[real] = (origin, path)

    if skip_counts:
        skipped_total = sum(skip_counts.values())
        details = ", ".join(f"{key}={value}" for key, value in skip_counts.items())
        print(
            f"[DEBUG] {fly_dir.name}: skipped {skipped_total} candidate(s) during discovery ({details})."
        )
    print(
        f"[DEBUG] {fly_dir.name}: considered {total_matches} raw match(es); {len(candidates)} unique candidate(s) remain after filtering."
    )

    if not candidates:
        print(f"[WARN] {fly_dir.name}: no trial CSVs matched patterns {patterns}")
        return []

    # Build odor map from original recording CSVs in this fly directory (v2
    # only). Legacy reproduces v1, which has no odor-map concept, so skip the
    # scan entirely (also avoids the flys_New / secured alt-path filesystem walk).
    odor_map = {} if _is_legacy(fly_dir) else _get_odor_map(fly_dir)
    if odor_map:
        print(f"[DEBUG] {fly_dir.name}: odor map from recordings: {odor_map}")

    results: list[tuple[str, Path, str]] = []
    for real_path, (origin, csv_path) in sorted(candidates.items(), key=lambda item: str(item[0])):
        label = _trial_label(csv_path, odor_map=odor_map)
        category_guess = _infer_category(csv_path)
        print(
            f"[DEBUG] {fly_dir.name}: evaluating {csv_path} (origin={origin}, label={label}, category~{category_guess})"
        )
        try:
            header = _read_trial_table(csv_path, nrows=5)
        except Exception as exc:
            print(f"[WARN] {fly_dir.name}: failed to read header from {csv_path} → {exc}")
            continue

        column = _pick_column(header, required_cols)
        if not column:
            print(
                f"[SKIP] {csv_path.name}: required columns {required_cols} missing. Available={list(header.columns)}"
            )
            continue

        category = _infer_category(csv_path)
        results.append((label, csv_path, category))
        print(
            f"[DEBUG] {fly_dir.name}: accepted {csv_path.name} → label={label}, category={category}, origin={origin}, column={column}"
        )

    if results:
        by_category = Counter(cat for _, _, cat in results)
        summary = ", ".join(f"{cat}={count}" for cat, count in by_category.items())
        print(
            f"[DEBUG] {fly_dir.name}: located {len(results)} valid trial CSV(s) ({summary})."
        )
    else:
        print(
            f"[WARN] {fly_dir.name}: no usable CSVs after validating required columns {required_cols}."
        )
    return results


def _normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _resolve_column_alias(df: pd.DataFrame, *aliases: str) -> str | None:
    lookup = {_normalise_key(col): col for col in df.columns}
    for alias in aliases:
        column = lookup.get(_normalise_key(alias))
        if column:
            return column
    return None


def _compute_angle_deg(
    df: pd.DataFrame, anchor: tuple[float, float] | None = None
) -> pd.Series:
    x2_col = _resolve_column_alias(
        df,
        f"x_class{EYE_CLASS}",
        f"x_class_{EYE_CLASS}",
        f"class{EYE_CLASS}_x",
        "x_class2",
        "x_class_2",
        "class2_x",
    )
    y2_col = _resolve_column_alias(
        df,
        f"y_class{EYE_CLASS}",
        f"y_class_{EYE_CLASS}",
        f"class{EYE_CLASS}_y",
        "y_class2",
        "y_class_2",
        "class2_y",
    )
    x_prob_col = _resolve_column_alias(
        df,
        f"x_class{PROBOSCIS_CLASS}",
        f"x_class_{PROBOSCIS_CLASS}",
        f"class{PROBOSCIS_CLASS}_x",
        "x_class8",
        "x_class_8",
        "class8_x",
        "x_proboscis",
        "x_class6",
        "x_class_6",
        "class6_x",
    )
    y_prob_col = _resolve_column_alias(
        df,
        f"y_class{PROBOSCIS_CLASS}",
        f"y_class_{PROBOSCIS_CLASS}",
        f"class{PROBOSCIS_CLASS}_y",
        "y_class8",
        "y_class_8",
        "class8_y",
        "y_proboscis",
        "y_class6",
        "y_class_6",
        "class6_y",
    )
    if not all((x2_col, y2_col, x_prob_col, y_prob_col)):
        raise ValueError("Missing eye/proboscis coordinate columns for angle computation.")

    p2x = pd.to_numeric(df[x2_col], errors="coerce").astype(float)
    p2y = pd.to_numeric(df[y2_col], errors="coerce").astype(float)
    p3x = pd.to_numeric(df[x_prob_col], errors="coerce").astype(float)
    p3y = pd.to_numeric(df[y_prob_col], errors="coerce").astype(float)

    ax, ay = (ANCHOR_X, ANCHOR_Y) if anchor is None else anchor
    ux = ax - p2x
    uy = ay - p2y
    vx = p3x - p2x
    vy = p3y - p2y

    dot = ux * vx + uy * vy
    cross = ux * vy - uy * vx
    n1 = np.hypot(ux, uy)
    n2 = np.hypot(vx, vy)
    valid = (n1 > 0) & (n2 > 0) & np.isfinite(dot) & np.isfinite(cross)

    angles = np.full(len(df), np.nan, dtype=float)
    if valid.any():
        with np.errstate(invalid="ignore"):
            ang = np.arctan2(np.abs(cross[valid]), dot[valid])
        angles[valid.to_numpy()] = np.degrees(ang)

    return pd.Series(angles, index=df.index, name="angle_ARB_deg")


def _trial_csv_candidates(fly_dir: Path, suffix_globs: Iterable[str] | str) -> list[Path]:
    patterns = [suffix_globs] if isinstance(suffix_globs, str) else list(suffix_globs)
    candidates: list[Path] = []
    seen: set[Path] = set()
    seen_stems: set[str] = set()
    for pattern in patterns:
        for path in fly_dir.rglob(pattern):
            if not path.is_file():
                continue
            # Phase tokens, derived from TRIAL_TYPE_REGEXES so this allowlist
            # cannot drift from the arms combine actually processes. "pretest"
            # is NOT a substring of "testing", so a hardcoded training|testing
            # check dropped every pretest file here — before
            # _ensure_angle_percentages could write angle_centered_pct, which
            # left the pretest arm with distance files and no angle partner.
            if not any(f"_{name}_" in path.name.lower() for name, _ in TRIAL_TYPE_REGEXES):
                continue
            real = path.resolve()
            if real in seen:
                continue
            if real.stem in seen_stems:
                continue  # same logical trial already taken (parquet wins)
            seen.add(real)
            seen_stems.add(real.stem)
            candidates.append(path)
    return sorted(candidates)


def _find_reference_angle(
    csv_paths: Sequence[Path], anchor: tuple[float, float] | None = None
) -> float:
    best: tuple[int, float, float] | None = None
    for path in csv_paths:
        try:
            df = read_table(path)
            angles = _compute_angle_deg(df, anchor).to_numpy(dtype=float)
        except Exception:
            continue

        dist_col = _pick_column(df, DIST_COLS)
        if not dist_col:
            continue
        dist = pd.to_numeric(df[dist_col], errors="coerce").to_numpy(dtype=float)
        if dist.size == 0:
            continue

        exact = np.flatnonzero(np.isfinite(dist) & (dist == 0))
        candidate: tuple[int, float, float] | None = None
        if exact.size > 0:
            idx = int(exact[0])
            angle_val = angles[idx] if np.isfinite(angles[idx]) else np.nan
            if np.isfinite(angle_val):
                candidate = (0, 0.0, float(angle_val))
        else:
            with np.errstate(invalid="ignore"):
                absdist = np.abs(dist)
            if not np.isfinite(absdist).any():
                continue
            idx = int(np.nanargmin(absdist))
            angle_val = angles[idx] if np.isfinite(angles[idx]) else np.nan
            if np.isfinite(angle_val):
                candidate = (1, float(absdist[idx]), float(angle_val))

        if candidate is None:
            continue
        if best is None or candidate < best:
            best = candidate

    return float("nan") if best is None else best[2]


def _fly_max_centered(
    csv_paths: Sequence[Path],
    reference_angle: float,
    anchor: tuple[float, float] | None = None,
) -> float:
    if not np.isfinite(reference_angle):
        return float("nan")

    max_abs = 0.0
    for path in csv_paths:
        try:
            df = read_table(path)
            angles = _compute_angle_deg(df, anchor).to_numpy(dtype=float)
        except Exception:
            continue

        centered = angles - reference_angle
        if centered.size == 0:
            continue

        with np.errstate(invalid="ignore"):
            abs_centered = np.abs(centered)

        if not np.isfinite(abs_centered).any():
            continue

        with np.errstate(invalid="ignore"):
            local = np.nanmax(abs_centered)

        if np.isfinite(local):
            max_abs = max(max_abs, float(local))

    return float("nan") if max_abs <= 0 else max_abs


def _series_matches(existing: pd.Series | None, values: np.ndarray) -> bool:
    if existing is None:
        return False
    arr_existing = pd.to_numeric(existing, errors="coerce").to_numpy(dtype=float)
    arr_values = np.asarray(values, dtype=float)
    if arr_existing.shape != arr_values.shape:
        return False
    return np.allclose(arr_existing, arr_values, equal_nan=True)


def _ensure_angle_percentages(fly_dir: Path, suffix_globs: Iterable[str] | str) -> None:
    csv_paths = _trial_csv_candidates(fly_dir, suffix_globs)
    if not csv_paths:
        return

    anchor = resolve_anchor(fly_dir)
    reference = _find_reference_angle(csv_paths, anchor)
    fly_max = _fly_max_centered(csv_paths, reference, anchor)

    if not np.isfinite(reference):
        reference = 0.0
    valid_scale = np.isfinite(fly_max) and fly_max > 0
    if not valid_scale:
        print(
            f"[WARN] {fly_dir.name}: unable to derive centered angle scale; "
            "percentages will default to 0."
        )

    updates = 0
    for path in csv_paths:
        try:
            df = read_table(path)
            angles = _compute_angle_deg(df, anchor)
        except Exception:
            continue

        angle_vals = angles.to_numpy(dtype=float)
        centered_deg = angle_vals - reference
        existing_pct_series = df.get("angle_centered_pct")
        if not valid_scale:
            centered_pct = (
                pd.to_numeric(existing_pct_series, errors="coerce").to_numpy(dtype=float)
                if existing_pct_series is not None
                else np.zeros_like(centered_deg)
            )
            if not np.isfinite(centered_pct).any():
                centered_pct = np.zeros_like(centered_deg)
        else:
            with np.errstate(invalid="ignore"):
                centered_pct = (centered_deg / fly_max) * 100.0

        centered_deg = np.nan_to_num(centered_deg, nan=0.0)
        centered_pct = np.nan_to_num(centered_pct, nan=0.0)

        needs_write = False
        if not _series_matches(df.get("angle_ARB_deg"), angle_vals):
            df["angle_ARB_deg"] = angle_vals
            needs_write = True
        if not _series_matches(df.get("angle_centered_deg"), centered_deg):
            df["angle_centered_deg"] = centered_deg
            needs_write = True
        if not _series_matches(df.get("angle_centered_pct"), centered_pct):
            df["angle_centered_pct"] = centered_pct
            needs_write = True

        if needs_write:
            try:
                # Persist back in the SAME format as the source (parquet stays
                # parquet, legacy csv stays csv) to avoid surprising other readers.
                if path.suffix.lower() == ".parquet":
                    write_table(df, path, replace_legacy_csv=False)
                else:
                    df.to_csv(path, index=False)
                updates += 1
                print(f"[angle] {fly_dir.name}: augmented {path.name} with centered angle columns.")
            except Exception as exc:
                print(f"[WARN] Failed to persist centered angle columns for {path}: {exc}")

    if updates:
        print(f"[{fly_dir.name}] centered angle normalisation applied to {updates} file(s).")


def _index_trials(
    entries: Sequence[tuple[str, Path, str]],
    regex: re.Pattern[str],
    trial_type: str,
) -> tuple[dict[str, Path], dict[str, Path]]:
    indexed: dict[str, Path] = {}
    fallback: dict[str, Path] = {}
    target = trial_type.lower()
    for label, path, category in entries:
        if category.lower() != target:
            continue
        match = regex.search(label)
        slot_match = FLY_SLOT_REGEX.search(path.stem)
        slot_label = slot_match.group(1).lower() if slot_match else None
        if match:
            base_key = match.group(0).lower()
            if slot_label:
                indexed[f"{base_key}_{slot_label}"] = path
            indexed.setdefault(base_key, path)
        else:
            base_key = label.lower()
            if slot_label:
                indexed[f"{base_key}_{slot_label}"] = path
            fallback.setdefault(base_key, path)
            if slot_label:
                fallback.setdefault(f"{base_key}_{slot_label}", path)
        fallback.setdefault(path.stem.lower(), path)
    return indexed, fallback


def _collect_distance_entries(
    entries: Sequence[tuple[str, Path, str]],
    regex: re.Pattern[str],
    trial_type: str,
) -> dict[str, tuple[Path, str, Optional[str]]]:
    dist_idx: dict[str, tuple[Path, str, Optional[str]]] = {}
    target = trial_type.lower()
    for label, path, category in entries:
        if category.lower() != target:
            continue
        match = regex.search(label)
        base_key = match.group(0).lower() if match else label.lower()
        slot_match = FLY_SLOT_REGEX.search(path.stem)
        slot_label = slot_match.group(1).lower() if slot_match else None
        key = f"{base_key}_{slot_label}" if slot_label else base_key
        prefer_new = path.name.lower().startswith("updated_")
        existing = dist_idx.get(key)
        if existing is None or (prefer_new and not existing[0].name.lower().startswith("updated_")):
            dist_idx[key] = (path, base_key, slot_label)
    return dist_idx


def _has_training_trials(*trial_groups: Sequence[tuple[str, Path, str]]) -> bool:
    return _has_trials_of_type("training", *trial_groups)


def _has_trials_of_type(
    trial_type: str, *trial_groups: Sequence[tuple[str, Path, str]]
) -> bool:
    target = trial_type.strip().lower()
    for group in trial_groups:
        for _, _, category in group:
            if str(category).strip().lower() == target:
                return True
    return False


def _build_trial_configs(
    *trial_groups: Sequence[tuple[str, Path, str]],
) -> list[tuple[str, "re.Pattern[str]"]]:
    """The (phase, regex) arms to process for one fly.

    ``testing`` is always present — a fly with no testing trials is already
    skipped upstream for want of distance entries. ``training`` and ``pretest``
    are added only when that fly actually recorded them, so cohorts that never
    ran a naive panel are untouched by the pretest arm.
    """

    configs: list[tuple[str, re.Pattern[str]]] = []
    for name, regex in TRIAL_TYPE_REGEXES:
        if name == "testing" or _has_trials_of_type(name, *trial_groups):
            configs.append((name, regex))
    return configs


def _trial_csv_alias_key(csv_path: Path, fly_dir: Path) -> tuple[str, str]:
    """Group duplicate short/long envelope aliases for the same trial and fly."""

    stem = csv_path.stem.lower()
    match = TRIAL_REGEX.search(stem)
    if match:
        trial_key = f"{match.group(1).lower()}_{match.group(2)}"
    else:
        trial_key = _trial_label(csv_path).strip().lower()

    slot_match = FLY_SLOT_REGEX.search(stem)
    slot_label = slot_match.group(1).strip().lower() if slot_match else None
    fly_number = _extract_fly_number(slot_label, stem, fly_dir.name)
    fly_key = str(fly_number) if fly_number is not None else ""
    return (trial_key, fly_key)


def _prefers_distance_labelled_trial_csv(csv_path: Path) -> bool:
    stem = csv_path.stem.lower()
    return "_distances_" in stem or "distances_fly" in stem


def _trial_csv_rank(csv_path: Path) -> tuple[int, int, str]:
    """Prefer canonical distance-labelled aliases when duplicate trial CSVs exist."""

    return (
        1 if _prefers_distance_labelled_trial_csv(csv_path) else 0,
        -len(csv_path.stem),
        csv_path.name.lower(),
    )


def _find_trial_csvs(fly_dir: Path) -> Iterator[Path]:
    base = fly_dir / "angle_distance_rms_envelope"
    if not base.is_dir():
        return

    seen: set[Path] = set()
    seen_stems: set[str] = set()
    all_paths: list[Path] = []
    # Prefer parquet over csv so a trial present in both formats is read once —
    # so ALL parquet patterns must run before ANY csv pattern, which is why the
    # two comprehensions are separate rather than one loop over phases.
    # Derived from TRIAL_TYPE_REGEXES: this was hardcoded to testing/training
    # and matched no "pretest_*" envelope, so build_wide_csv put zero pretest
    # rows in the wide table even once combine had written the envelopes.
    _phases = tuple(name for name, _ in TRIAL_TYPE_REGEXES)
    for pattern in (
        *(f"**/*{phase}*.parquet" for phase in _phases),
        *(f"**/*{phase}*.csv" for phase in _phases),
    ):
        for csv in base.glob(pattern):
            if not csv.is_file():
                continue
            real = csv.resolve()
            if real in seen:
                continue
            if real.stem in seen_stems:
                continue  # same logical trial already taken (parquet wins)
            seen.add(real)
            seen_stems.add(real.stem)
            all_paths.append(real)

    groups: dict[tuple[str, str], list[Path]] = {}
    for csv_path in all_paths:
        groups.setdefault(_trial_csv_alias_key(csv_path, fly_dir), []).append(csv_path)

    skipped: set[Path] = set()
    for alias_key, paths in groups.items():
        if len(paths) < 2:
            continue
        if not any(_prefers_distance_labelled_trial_csv(path) for path in paths):
            continue
        if not any(not _prefers_distance_labelled_trial_csv(path) for path in paths):
            continue

        chosen = max(paths, key=_trial_csv_rank)
        trial_key, fly_key = alias_key
        fly_desc = f" fly_number={fly_key}" if fly_key else ""
        for path in paths:
            if path == chosen:
                continue
            skipped.add(path)
            print(
                "[DEBUG] _find_trial_csvs: skipping duplicate alias "
                f"{path.name} in favor of {chosen.name} "
                f"for trial={trial_key}{fly_desc}"
            )

    for csv_path in all_paths:
        if csv_path in skipped:
            continue
        yield csv_path


def _pick_timestamp(df: pd.DataFrame) -> str | None:
    return _pick_column(df, TIMESTAMP_COLS)


def _pick_frame(df: pd.DataFrame) -> str | None:
    return _pick_column(df, FRAME_COLS)


def _seconds_from_timestamp(df: pd.DataFrame, column: str) -> pd.Series:
    series = df[column]
    if column in ("UTC_ISO", "Timestamp"):
        dt = pd.to_datetime(series, errors="coerce", utc=(column == "UTC_ISO"))
        # Resolution-independent: pandas>=2 may parse sub-second timestamps as
        # datetime64[us]/[ms], so dt.astype("int64")/1e9 (which assumes ns)
        # undershoots elapsed seconds by 1000x. total_seconds() is exact.
        secs = (dt - dt.min()).dt.total_seconds()
    elif column == "Number":
        secs = pd.to_numeric(series, errors="coerce").astype(float)
    elif column == "MonoNs":
        secs = pd.to_numeric(series, errors="coerce").astype(float) / 1e9
    else:
        raise ValueError(f"Unsupported timestamp column: {column}")
    origin = np.nanmin(secs.values)
    return (secs - origin).astype(float)


def _estimate_fps(seconds: pd.Series) -> float | None:
    mask = seconds.notna()
    if mask.sum() < 2:
        return None
    duration = seconds[mask].iloc[-1] - seconds[mask].iloc[0]
    if duration <= 0:
        return None
    return mask.sum() / duration


def _resolve_trace_len(trace_len: object, max_len: int) -> int | None:
    try:
        value = float(trace_len)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return max(0, min(int(round(value)), max_len))


def _extract_env(row: pd.Series, env_cols: Sequence[str]) -> np.ndarray:
    env = row[list(env_cols)].to_numpy(dtype=float)
    resolved_len = _resolve_trace_len(row.get("trace_len"), env.size)
    if resolved_len is not None:
        env = env[:resolved_len]
    elif np.isnan(env).any():
        finite_idx = np.flatnonzero(np.isfinite(env))
        if finite_idx.size == 0:
            return np.empty(0, dtype=float)
        env = env[: finite_idx[-1] + 1]
    if env.size == 0 or not np.isfinite(env).any():
        return np.empty(0, dtype=float)
    return env


def _effective_fps(value: float, *, fallback: float, default: float) -> float:
    for candidate in (value, fallback, default):
        if np.isfinite(candidate) and candidate > 0:
            return float(candidate)
    return 0.0


def _segment_bounds(
    total_len: int,
    *,
    odor_on_frame: int | None = None,
    odor_off_frame: int | None = None,
) -> tuple[int, int, int, int]:
    """Return ``(before_end, during_start, during_end, after_end)`` clipped to ``total_len``.

    When ``odor_on_frame`` / ``odor_off_frame`` are provided (typically from
    ``TrialMetadata`` for the trial), those are used as the segment boundaries.
    Otherwise the legacy pipeline-wide ``BEFORE_FRAMES`` / ``DURING_FRAMES``
    defaults are used so existing datasets without sidecars behave identically.
    """

    before_default = BEFORE_FRAMES
    during_default = BEFORE_FRAMES + DURING_FRAMES
    before_end = max(0, min(int(odor_on_frame if odor_on_frame is not None else before_default), total_len))
    during_start = before_end
    during_end_in = int(odor_off_frame) if odor_off_frame is not None else during_default
    during_end = max(during_start, min(during_end_in, total_len))
    after_end = max(during_end, min(during_end + AFTER_FRAMES, total_len))
    return before_end, during_start, during_end, after_end


def _segment_auc(values: np.ndarray, threshold: float, dt: float) -> float:
    if values.size == 0 or dt <= 0:
        return 0.0
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    diff = finite - threshold
    positive = diff[diff > 0]
    if positive.size == 0:
        return 0.0
    return float(np.sum(positive) * dt)


def _mad_sigma(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    median = float(np.nanmedian(values))
    if not np.isfinite(median):
        return 0.0
    mad = float(np.nanmedian(np.abs(values - median)))
    if not np.isfinite(mad):
        return 0.0
    return 1.4826 * mad


def _compute_trial_metrics(
    values: np.ndarray,
    fps: float,
    *,
    fallback_fps: float,
    default_fps: float,
    fly_before_median: float,
    use_per_trial_baseline: bool = False,
    odor_on_frame: int | None = None,
    odor_off_frame: int | None = None,
    threshold_rule: ThresholdRule | None = None,
) -> dict[str, float]:
    env = np.asarray(values, dtype=float)
    total_len = env.size
    before_end, during_start, during_end, after_end = _segment_bounds(
        total_len,
        odor_on_frame=odor_on_frame,
        odor_off_frame=odor_off_frame,
    )

    before = env[:before_end]
    during = env[during_start:during_end]
    after = env[during_end:after_end]

    before_median = float(np.nanmedian(before)) if before.size else math.nan

    # The AUC threshold is the SAME rule the trace figures draw and the rasters
    # binarise against (fbpipe.analysis.threshold). It previously was not: this
    # function used a *symmetric* MAD with k hardcoded to 3.0, while the figures
    # used a one-sided MAD at the config's k (2.0). A caption's red line and the
    # AUC printed beside it therefore came from different thresholds.
    # No rule supplied means no config asked for one, which is the case for the
    # v1 regression fixtures. Falling back to ThresholdRule.v1() keeps
    # ``protocol: legacy`` byte-for-byte reproducible; any config that carries
    # threshold_* keys overrides it.
    rule = threshold_rule if threshold_rule is not None else ThresholdRule.v1()

    fps_eff = _effective_fps(fps, fallback=fallback_fps, default=default_fps)

    if rule.anchor_s is not None:
        # Anchored on the last seconds before odor onset, so it is per-trial by
        # construction and the fly-level median plays no part.
        threshold = rule.theta_from_baseline(before, fps=fps_eff)
        if not np.isfinite(threshold):
            threshold = 0.0
    else:
        before_sigma = (
            (_symmetric_sigma(before) if rule.symmetric else _upper_sigma(before))
            if before.size else 0.0
        )

        # Select baseline mode
        if use_per_trial_baseline:
            # Use only this trial's before period
            baseline = before_median
        else:
            # Use the fly-level median (current behavior)
            baseline = fly_before_median
            if not np.isfinite(baseline):
                baseline = before_median

        if not np.isfinite(baseline):
            baseline = 0.0
        if not np.isfinite(before_sigma):
            before_sigma = 0.0

        threshold = baseline + max(rule.std_mult * before_sigma, rule.min_delta)

    dt = 1.0 / fps_eff if fps_eff > 0 else 0.0

    auc_before = _segment_auc(before, threshold, dt)
    auc_during = _segment_auc(during, threshold, dt)
    auc_after = _segment_auc(after, threshold, dt)

    during_ratio = float(auc_during / auc_before) if auc_before > 0 else float("nan")
    after_ratio = float(auc_after / auc_before) if auc_before > 0 else float("nan")

    peak_value = float("nan")
    time_to_peak = float("nan")
    if during.size:
        finite_during = during[np.isfinite(during)]
        if finite_during.size:
            peak_value = float(np.max(finite_during))

    if total_len and fps_eff > 0:
        try:
            global_peak_idx = int(np.nanargmax(env))
        except ValueError:
            global_peak_idx = -1
        if during_start <= global_peak_idx < during_end:
            time_to_peak = (global_peak_idx - during_start) / fps_eff

    return {
        "AUC-Before": float(auc_before),
        "AUC-During": float(auc_during),
        "AUC-After": float(auc_after),
        "AUC-During-Before-Ratio": during_ratio,
        "AUC-After-Before-Ratio": after_ratio,
        "TimeToPeak-During": time_to_peak,
        "Peak-Value": peak_value,
    }


# ---------------------------------------------------------------------------
# Combined distance × angle processing
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CombineConfig:
    root: Path
    # Experiment folder names to leave alone (frozen). Their existing
    # angle_distance_rms_envelope/ output stays exactly as last derived, which
    # is what keeps their rows stable in the wide CSV. Resolved by the caller
    # via fbpipe.utils.frozen_folders.
    skip_folders: frozenset[str] = frozenset()
    fps_default: float = 40.0
    window_sec: float = 0.25
    odor_on_s: float = 30.0
    odor_off_s: float = 60.0
    odor_latency_s: float = 0.0
    save_trial_plots: bool = False
    # Parquet patterns first so a trial present in both formats prefers parquet
    # during stem-level de-duplication downstream.
    angle_suffixes: tuple[str, ...] = (
        "*fly*_distances.parquet",
        "*merged.parquet",
        "*class_2_8.parquet",
        "*class_2_6.parquet",
        "*fly*_distances.csv",
        "*merged.csv",
        "*class_2_8.csv",
        "*class_2_6.csv",
    )
    distance_suffixes: tuple[str, ...] = (
        "*fly*_distances.parquet",
        "*merged.parquet",
        "*class_2_8.parquet",
        "*class_2_6.parquet",
        "*fly*_distances.csv",
        "*merged.csv",
        "*class_2_8.csv",
        "*class_2_6.csv",
    )

    @property
    def window_frames(self) -> int:
        return max(int(round(self.window_sec * self.fps_default)), 1)


def combine_distance_angle(cfg: CombineConfig) -> None:
    print(
        "[DEBUG] combine_distance_angle → root=%s, fps_default=%.3f, window_frames=%d, save_trial_plots=%s"
        % (cfg.root, cfg.fps_default, cfg.window_frames, cfg.save_trial_plots)
    )
    odor_latency = max(cfg.odor_latency_s, 0.0)
    odor_on_cmd = cfg.odor_on_s
    odor_off_cmd = cfg.odor_off_s
    # PER-trace visualization uses commanded odor window (30-60 s). Latency
    # offset is applied only to the model's reaction detection window. v1
    # ("legacy") drew the trial-plot odor markers at the latency-shifted time,
    # so reproduce that under the legacy protocol (figure markers only).
    if _is_legacy(cfg.root):
        odor_on_effective = odor_on_cmd + odor_latency
        odor_off_effective = odor_off_cmd + odor_latency
    else:
        odor_on_effective = odor_on_cmd
        odor_off_effective = odor_off_cmd
    dataset_canon = _canon_dataset(cfg.root.name)

    skip_folders = frozenset(str(n) for n in (cfg.skip_folders or ()))
    for fly_dir in sorted(p for p in cfg.root.iterdir() if p.is_dir()):
        fly_name = fly_dir.name
        if fly_name in skip_folders:
            # Frozen: leave the existing derived CSVs exactly as they are.
            print(f"[FROZEN] combine → skipping recompute for {fly_name}")
            continue
        print(f"\n[DEBUG] Processing fly: {fly_name} ({fly_dir})")
        _ensure_angle_percentages(fly_dir, cfg.angle_suffixes)
        angle_entries = _locate_trials(fly_dir, cfg.angle_suffixes, ANGLE_COLS)
        distance_entries = _locate_trials(fly_dir, cfg.distance_suffixes, DIST_COLS)

        include_training = _has_training_trials(angle_entries, distance_entries)

        if not distance_entries:
            print(f"[{fly_name}] No distance trials found — skipping.")
            continue

        trial_configs = _build_trial_configs(angle_entries, distance_entries)

        angle_idx_map: dict[str, dict[str, Path]] = {}
        angle_fallback_map: dict[str, dict[str, Path]] = {}
        for trial_type, regex in TRIAL_TYPE_REGEXES:
            idx, fallback = _index_trials(angle_entries, regex, trial_type)
            angle_idx_map[trial_type] = idx
            angle_fallback_map[trial_type] = fallback

        out_csv_dir = fly_dir / "angle_distance_rms_envelope"
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        out_fig_dir: Optional[Path] = None
        if cfg.save_trial_plots:
            out_fig_dir = out_csv_dir / "plots"
            out_fig_dir.mkdir(parents=True, exist_ok=True)

        # ── PASS 1: compute d_px_weighted for all trials, find per-fly-number weighted bounds ──
        fly_weighted_min_by_number: dict[str, float] = {}
        fly_weighted_max_by_number: dict[str, float] = {}
        trial_data_cache: list[dict] = []
        pass1_skipped = 0

        for trial_type, regex in trial_configs:
            dist_idx = _collect_distance_entries(distance_entries, regex, trial_type)
            if not dist_idx:
                if trial_type == "training" and include_training:
                    print(f"[{fly_name}] No {trial_type} distance trials found.")
                continue

            for key, (dist_path, base_key, slot_label) in sorted(dist_idx.items()):
                lookup_keys = [key, base_key]
                angle_path: Optional[Path] = None
                for candidate in lookup_keys:
                    angle_path = angle_idx_map[trial_type].get(candidate)
                    if angle_path:
                        break
                if angle_path is None:
                    angle_path = angle_fallback_map[trial_type].get(dist_path.stem.lower())
                if angle_path is None:
                    print(
                        f"[WARN] {fly_name} {trial_type} {key}: no matching angle file — skipped."
                    )
                    pass1_skipped += 1
                    continue

                fly_number = _extract_fly_number(slot_label, dist_path.stem, fly_dir.name)
                fly_number_label = str(fly_number) if fly_number is not None else "UNKNOWN"
                if fly_number is None:
                    print(
                        f"[WARN] {fly_name} {dist_path.name}: unable to infer fly number token; defaulting to 'UNKNOWN'"
                    )
                else:
                    print(
                        f"[DEBUG] {fly_name}: parsed fly number {fly_number_label} from slot={slot_label} stem={dist_path.stem}"
                    )

                print(
                    f"[DEBUG] {fly_name} {trial_type}: pairing distance={dist_path.name} with angle={angle_path.name}; slot_label={slot_label}"
                )

                try:
                    dist_df = read_table(dist_path)

                    # Read raw pixel distance for combining
                    raw_dist_col = find_proboscis_distance_column(dist_df)
                    if raw_dist_col:
                        d_px = pd.to_numeric(
                            dist_df[raw_dist_col], errors="coerce"
                        ).to_numpy(dtype=float)
                    else:
                        # Fallback: compute from eye/proboscis coordinate columns
                        d_px = _d_px_from_coords(dist_df)
                        if d_px is None:
                            raise ValueError(
                                f"missing raw distance column ({PROBOSCIS_DISTANCE_COL} or alias) "
                                "and no coordinate columns found to compute it"
                            )
                        raw_dist_col = "(computed from coords)"

                    # Also read distance_pct for standalone output (NaN-based, no clipping)
                    pct_col = _pick_column(dist_df, DIST_COLS)
                    dist_pct = (
                        pd.to_numeric(dist_df[pct_col], errors="coerce").to_numpy(dtype=float)
                        if pct_col
                        else np.full_like(d_px, np.nan)
                    )

                    # Invalid = NaN raw distance
                    invalid_frames = ~np.isfinite(d_px)

                    print(
                        f"[DEBUG] {fly_name}: distance columns={list(dist_df.columns)} "
                        f"raw={raw_dist_col} pct={pct_col}"
                    )

                    time_dist = _time_axis(dist_df, cfg.fps_default)

                    angle_df = read_table(angle_path)
                    angle_col = _pick_column(angle_df, ANGLE_COLS)
                    if not angle_col:
                        raise ValueError("missing angle column")
                    print(
                        f"[DEBUG] {fly_name}: angle columns={list(angle_df.columns)} selected={angle_col}"
                    )
                    time_ang = _time_axis(angle_df, cfg.fps_default)
                    angle_vals = pd.to_numeric(angle_df[angle_col], errors="coerce").to_numpy(dtype=float)

                    order = np.argsort(time_ang)
                    time_ang = time_ang[order]
                    angle_vals = angle_vals[order]
                    mask = np.isfinite(time_ang) & np.isfinite(angle_vals)
                    if not np.any(mask):
                        raise ValueError("angle series has no finite values")
                    time_ang = time_ang[mask]
                    angle_vals = angle_vals[mask]

                    interp_angle = np.interp(
                        time_dist, time_ang, angle_vals, left=angle_vals[0], right=angle_vals[-1]
                    )
                    angle_clipped = np.clip(interp_angle, -100.0, 100.0)
                    clip_mask = (
                        np.isfinite(interp_angle)
                        & np.isfinite(angle_clipped)
                        & ~np.isclose(angle_clipped, interp_angle)
                    )
                    if np.any(clip_mask):
                        clipped_count = int(np.sum(clip_mask))
                        print(
                            f"[WARN] {fly_name} {base_key}: clipped {clipped_count} angle_pct samples to [-100, 100]"
                        )
                    multiplier = _angle_multiplier(angle_clipped)

                    # Apply multiplier in pixel domain (NaN propagates naturally)
                    d_px_weighted = d_px * multiplier

                    # Track per-fly-number weighted min and max (light frames
                    # left out when distance_limits.exclude_light_frames_from_minmax)
                    light_frames = _light_bound_mask(dist_df, dist_path, fly_dir)
                    bounds = _bounds_outside_light(
                        d_px_weighted, light_frames,
                        scope=getattr(_RUNTIME_SETTINGS, "minmax_light_scope", "min_and_max"),
                    )
                    if bounds is not None:
                        local_min, local_max = bounds
                        current_min = fly_weighted_min_by_number.get(
                            fly_number_label, np.inf
                        )
                        if local_min < current_min:
                            fly_weighted_min_by_number[fly_number_label] = local_min
                        current_max = fly_weighted_max_by_number.get(
                            fly_number_label, -np.inf
                        )
                        if local_max > current_max:
                            fly_weighted_max_by_number[fly_number_label] = local_max

                    # Generate long-form filename: testing_8_fly1_distances_fly1_angle_distance_rms_envelope.csv
                    # base_key from regex may be "testing_8" or "testing_8_fly1_distances"
                    slot_suffix = ""
                    bk = base_key.lower()
                    if slot_label:
                        if f"_{slot_label}_distances" in bk:
                            slot_suffix = f"_{slot_label}"
                        else:
                            slot_suffix = f"_{slot_label}_distances_{slot_label}"
                    elif fly_number is not None and "distances" not in bk:
                        slot_suffix = f"_fly{fly_number}_distances_fly{fly_number}"
                    elif fly_number is not None and bk.endswith("_distances"):
                        slot_suffix = f"_fly{fly_number}"

                    trial_id = f"{base_key}{slot_suffix}".replace("__", "_")

                    trial_data_cache.append({
                        "trial_type": trial_type,
                        "trial_id": trial_id,
                        "base_key": base_key,
                        "time_dist": time_dist,
                        "d_px": d_px,
                        "dist_pct": dist_pct,
                        "angle_clipped": angle_clipped,
                        "multiplier": multiplier,
                        "d_px_weighted": d_px_weighted,
                        "invalid_frames": invalid_frames,
                        "fly_number_label": fly_number_label,
                        "light_frames": light_frames,
                    })
                except Exception as exc:
                    print(f"[WARN] {fly_name} {trial_type} {base_key} → {exc}")
                    pass1_skipped += 1

        if not fly_weighted_max_by_number:
            print(f"[WARN] {fly_name}: no per-fly weighted stats found; cannot normalize — skipping.")
            continue

        # Compute effective max per fly number
        fly_effective_max_by_number: dict[str, float] = {}
        for fn_label in fly_weighted_max_by_number:
            wgmax = fly_weighted_max_by_number[fn_label]
            fly_effective_max_by_number[fn_label] = max(wgmax, WEIGHTED_EFFECTIVE_MAX_FLOOR)

        bounds_summary = ", ".join(
            f"{k}: min={fly_weighted_min_by_number.get(k, 'N/A'):.4f} "
            f"max={fly_weighted_max_by_number.get(k, 'N/A'):.4f} "
            f"eff_max={fly_effective_max_by_number.get(k, 'N/A'):.4f}"
            for k in sorted(fly_weighted_max_by_number)
        )
        print(f"[DEBUG] {fly_name}: weighted bounds {{ {bounds_summary} }}")

        # Write per-fly normalization metadata sidecar
        norm_meta = {
            "fly_name": fly_name,
            "fly_weighted_min_by_number": fly_weighted_min_by_number,
            "fly_weighted_max_by_number": fly_weighted_max_by_number,
            "fly_effective_max_by_number": fly_effective_max_by_number,
            "weighted_effective_max_floor": WEIGHTED_EFFECTIVE_MAX_FLOOR,
        }
        norm_meta_path = out_csv_dir / "fly_norm_metadata.json"
        with norm_meta_path.open("w") as _f:
            json.dump(norm_meta, _f, indent=2)

        # ── PASS 2: normalize by per-fly weighted bounds, compute RMS/envelope, write outputs ──
        totals: dict[str, tuple[int, int]] = {}
        for data in trial_data_cache:
            trial_type = data["trial_type"]
            trial_id = data["trial_id"]

            # Normalize using per-fly-number weighted gmin/gmax
            fly_number_label = str(data.get("fly_number_label", "UNKNOWN"))
            weighted_gmin = fly_weighted_min_by_number.get(fly_number_label, np.nan)
            weighted_gmax = fly_weighted_max_by_number.get(fly_number_label, np.nan)

            if not (np.isfinite(weighted_gmin) and np.isfinite(weighted_gmax)):
                print(
                    f"[WARN] {fly_name} {trial_id}: non-finite per-fly weighted bounds for "
                    f"fly_number={fly_number_label}; skipping normalization."
                )
                continue

            effective_max_weighted = fly_effective_max_by_number.get(
                fly_number_label, max(weighted_gmax, WEIGHTED_EFFECTIVE_MAX_FLOOR)
            )
            d_px_weighted = data["d_px_weighted"]

            if effective_max_weighted != weighted_gmin:
                combined_pct = 100.0 * (d_px_weighted - weighted_gmin) / (
                    effective_max_weighted - weighted_gmin
                )
            else:
                combined_pct = np.where(np.isfinite(d_px_weighted), 0.0, np.nan)

            light_frames = data.get("light_frames")
            if light_frames is not None and len(light_frames) == len(combined_pct):
                # left out of the bounds, so they can run past them: cap, don't blank
                combined_pct = np.where(light_frames & np.isfinite(combined_pct),
                                        np.clip(combined_pct, 0.0, 100.0), combined_pct)
            combined_rms = _rolling_rms(combined_pct, cfg.window_frames)
            envelope = _hilbert_envelope(combined_rms, cfg.window_frames)

            out_df = pd.DataFrame(
                {
                    "time_s": data["time_dist"],
                    "angle_centered_pct_interp": data["angle_clipped"],
                    "distance_percentage": data["dist_pct"],
                    "d_px": data["d_px"],
                    "multiplier": data["multiplier"],
                    "d_px_weighted": data["d_px_weighted"],
                    "weighted_gmin": weighted_gmin,
                    "weighted_gmax": weighted_gmax,
                    "effective_max_weighted": effective_max_weighted,
                    "combined_pct": combined_pct,
                    "rolling_rms": combined_rms,
                    "envelope_of_rms": envelope,
                    "invalid_distance_flag": data["invalid_frames"],
                    "fly_number": data["fly_number_label"],
                }
            )
            out_csv = out_csv_dir / f"{trial_id}_angle_distance_rms_envelope.csv"
            out_df.to_csv(out_csv, index=False)
            print(
                f"[DEBUG] {fly_name}: wrote {out_csv.name} rows={len(out_df)} fly_number={data['fly_number_label']}"
            )

            out_png: Optional[Path] = None
            if cfg.save_trial_plots and out_fig_dir is not None:
                plt.figure(figsize=(12, 4))
                plt.plot(data["time_dist"], envelope, linewidth=1.5)
                plt.axvline(odor_on_effective, color="black", linewidth=1.2, linestyle="--")
                plt.axvline(odor_off_effective, color="black", linewidth=1.2, linestyle="--")
                plt.title(
                    f"{fly_name} — {trial_id}: Envelope(RMS(distance × angle-mult))"
                )
                plt.xlabel("Time (s)")
                plt.ylabel("Combined Metric (%)")
                plt.margins(x=0)
                plt.grid(True, alpha=0.3)
                out_png = out_fig_dir / f"{fly_name}_{trial_id}_env_rms_angle_distance.png"
                plt.savefig(out_png, dpi=300, bbox_inches="tight")
                plt.close()

            if out_png is not None:
                print(
                    f"[OK] {fly_name} {trial_id} → CSV: {out_csv.name} | FIG: {out_png.name}"
                )
            else:
                print(f"[OK] {fly_name} {trial_id} → CSV: {out_csv.name}")
            done, missed = totals.get(trial_type, (0, 0))
            totals[trial_type] = (done + 1, missed)

        # Account for skipped trials
        for trial_type, _ in trial_configs:
            if trial_type not in totals:
                totals[trial_type] = (0, 0)

        if include_training and totals:
            for trial_type, (completed, skipped) in totals.items():
                print(f"[{fly_name}] {trial_type} completed: {completed}, skipped: {skipped}")
            total_completed = sum(done for done, _ in totals.values())
            total_skipped = pass1_skipped
            print(f"[{fly_name}] combined completed: {total_completed}, skipped: {total_skipped}")
        else:
            completed, skipped = totals.get("testing", (0, 0))
            print(f"[{fly_name}] completed: {completed}, skipped: {skipped + pass1_skipped}")


# ---------------------------------------------------------------------------
# Secure copy + cleanup
# ---------------------------------------------------------------------------


# Local video formats pruned during cleanup once their secured copy is confirmed
# AND YOLO has fully processed their trial (_video_yolo_done).
PRUNABLE_VIDEO_SUFFIXES = (".mp4", ".h264")


def _video_yolo_done(item: Path, fly_folder: Path) -> tuple[bool, str]:
    """Whether YOLO fully processed the trial a local video belongs to.

    A raw video (or its ``.h264`` capture) sits directly in the batch folder and
    belongs to the trial folder yolo_infer names after it; a derived video (the
    annotated mp4) sits inside its trial folder. Either way the trial counts as
    processed only once that folder holds the complete tables
    (``fbpipe.utils.yolo_discovery.trial_tables_complete``). Deleting a video
    YOLO never saw loses the trial for good: the cleanup runs after the YOLO
    step, and nothing re-infers from the secured mirror.

    A trial recorded more than once (a restarted session) names one trial
    folder from every attempt, and a complete folder does not say which attempt
    YOLO saw -- EB-Control-24-1 july_17_batch_1_rig_3 training_1 holds its
    aborted 09:39 attempt while the real 11:51 session was never tracked -- so
    every session's raw video is kept. Returns ``(done, why)``; *why* is the
    reason a video is kept.
    """
    from fbpipe.utils.yolo_discovery import trial_folder_name, trial_sessions, trial_tables_complete

    if item.parent == fly_folder:
        name = trial_folder_name(item)
        sessions = trial_sessions(fly_folder).get(name, ())
        if len(sessions) > 1:
            return False, (
                f"trial {name} recorded more than once ({len(sessions)} sessions); its folder "
                f"may hold an aborted one, so every session's video stays"
            )
        trial = fly_folder / name
    else:
        trial = item.parent
        while trial.parent != fly_folder and trial.parent != trial:
            trial = trial.parent
        name = trial.name
    done, why = trial_tables_complete(trial, name)
    return done, (why if done else f"YOLO has not processed it: {why}")


def secure_copy_and_cleanup(
    sources: Sequence[str], destination: str, perform_cleanup: bool = False
) -> None:
    source_list = list(sources)
    print(
        f"[DEBUG] secure_copy_and_cleanup → sources={source_list}, dest={destination}, perform_cleanup={perform_cleanup}"
    )
    dest_root = Path(destination).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[Path, OSError]] = []
    for source in _normalise_roots(source_list):
        dest_path = dest_root / source.name
        print(f"\nCopying from {source} → {dest_path}")
        dest_path.mkdir(parents=True, exist_ok=True)
        already = 0
        for item in source.rglob("*"):
            relative = item.relative_to(source)
            target = dest_path / relative
            if item.is_dir():
                try:
                    target.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    failures.append((item, exc))
                    print(f"[WARN] Could not create {target}: {exc}")
                continue
            if target.exists():
                already += 1
                continue
            # Copy under a temporary name, then rename: a run killed mid-copy must not
            # leave a short file under the real name, which every later run would skip
            # and the file-server and Box syncs would pass on (2026-11-09).
            partial = target.with_name(f".{target.name}.partial")
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                # A killed earlier run may have left one; never build on it.
                partial.unlink(missing_ok=True)
                before = item.stat()
                shutil.copy2(item, partial)
                after = item.stat()
                # A file still being written would land complete-looking and, never
                # being copied again, stay short: leave it for the next run.
                if ((after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns)
                        or partial.stat().st_size != after.st_size):
                    raise OSError("source changed while it was copied; the next run retries it")
                os.replace(partial, target)
            except OSError as exc:
                # e.g. EIO reading a bad source file: skip it, keep copying the rest.
                # The cleanup stays safe -- it deletes a video only when an equal-size
                # copy exists under its real name, which this file will not have.
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    pass
                failures.append((item, exc))
                print(f"[WARN] Copy failed: {item}: {exc}")
                continue
            print(f"Copied: {target}")
        print(f"{already} file(s) already in secured storage under {dest_path}")

    if failures:
        print(f"\n[WARN] Copy phase finished with {len(failures)} failed file(s):")
        for path, exc in failures:
            print(f"  {path}: {exc}")
        from fbpipe.utils.notify import ntfy_notify

        # ntfy shows at most 4,096 bytes as text: names only, the full list is in the log.
        lines: list[str] = []
        for path, exc in failures[:20]:
            line = f"{path.name}: {exc.strerror or exc}"
            if sum(len(x.encode()) + 1 for x in lines) + len(line.encode()) > 3500:
                break
            lines.append(line)
        more = len(failures) - len(lines)
        ntfy_notify(
            f"Secured copy: {len(failures)} file(s) failed",
            "Could not copy to secured storage:\n" + "\n".join(lines)
            + (f"\n... and {more} more (full list in the run log)" if more else ""),
            priority="high",
            tags="warning",
        )
    else:
        print("\nCopy phase completed successfully.")

    # Flush the new copies to disk before any local video is deleted on their strength.
    os.sync()

    if not perform_cleanup:
        print("[INFO] Cleanup disabled; source directories left untouched.")
        return

    for source in _normalise_roots(source_list):
        dest_mirror = dest_root / source.name
        print(f"\nCleaning up {source} (secured mirror: {dest_mirror})...")
        for fly_folder in source.iterdir():
            if not fly_folder.is_dir():
                continue
            lower = fly_folder.name.lower()
            if not any(lower.startswith(month) for month in MONTHS):
                print(f"Preserving non-month folder: {fly_folder}")
                continue
            # Only prune video files (.mp4 / .h264) whose copy already exists in
            # secured storage with the same size AND whose trial YOLO has fully
            # processed. .h264 raw captures follow their trial's .mp4: a lone
            # .h264 still awaits its remux and inference. Unprocessed videos are
            # kept in retired folders too -- a folder can be un-retired later.
            deleted_count = 0
            kept_unprocessed = 0
            for item in fly_folder.rglob("*"):
                if not item.is_file():
                    continue
                if item.suffix.lower() not in PRUNABLE_VIDEO_SUFFIXES:
                    continue
                relative = item.relative_to(source)
                secured_copy = dest_mirror / relative
                if not secured_copy.is_file():
                    print(f"Keeping video (no secured copy): {item}")
                    continue
                # The copy phase never overwrites a target, so a secured copy
                # cut short stays short: never delete the only intact copy.
                secured_size, local_size = secured_copy.stat().st_size, item.stat().st_size
                if secured_size != local_size:
                    kept_unprocessed += 1
                    print(
                        f"Keeping video (its secured copy is {secured_size} bytes, the local "
                        f"file {local_size}): {item}"
                    )
                    continue
                done, why = _video_yolo_done(item, fly_folder)
                if not done:
                    kept_unprocessed += 1
                    print(f"Keeping video ({why}): {item}")
                    continue
                item.unlink()
                deleted_count += 1
                print(f"Deleted video (secured copy exists): {item}")
            if deleted_count:
                print(f"  Pruned {deleted_count} video(s) from {fly_folder.name}")
            if kept_unprocessed:
                print(
                    f"  Kept {kept_unprocessed} video(s) in {fly_folder.name} that YOLO has not "
                    f"fully processed, whose trial was recorded more than once, or whose secured "
                    f"copy differs in size (secured copies exist)"
                )

    print("\nCleanup completed successfully.")


def mirror_directory(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> tuple[int, int]:
    """Mirror *source* into *destination*, copying new or changed files.

    Returns a tuple of (files_copied, bytes_copied).
    """

    src = Path(source).expanduser().resolve()
    dest = Path(destination).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Mirror source is not a directory: {src}")
    dest.mkdir(parents=True, exist_ok=True)

    files_copied = 0
    bytes_copied = 0
    for path in src.rglob("*"):
        relative = path.relative_to(src)
        target = dest / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            needs_copy = True
            if target.exists():
                src_stat = path.stat()
                dest_stat = target.stat()
                needs_copy = not (
                    dest_stat.st_size == src_stat.st_size
                    and int(dest_stat.st_mtime) >= int(src_stat.st_mtime)
                )
            if not needs_copy:
                continue
            shutil.copy2(path, target)
            files_copied += 1
            bytes_copied += path.stat().st_size
        except Exception as exc:  # pragma: no cover - best effort sync
            print(f"[WARN] Failed to mirror {path} → {target}: {exc}")

    return files_copied, bytes_copied


# ---------------------------------------------------------------------------
# Wide CSV + float16 matrix
# ---------------------------------------------------------------------------


def _wide_row_line(
    meta_cells: Sequence[object],
    values: object,
    max_len: int,
    columns: Sequence[str],
) -> str:
    """One wide-CSV line, byte-identical to the 1-row DataFrame writer.

    That writer -- ``pd.DataFrame([row], columns=columns).to_csv(index=False,
    header=False)`` with ``row`` = ``meta_cells`` + ``values`` NaN-padded or
    truncated to ``max_len`` -- infers a dtype for each of ~12k columns of a
    1-row object array, ~65 ms a row. Inference is per column, so the metadata
    cells still go through that exact pandas call; a float64 ``values`` is
    formatted the way pandas formats any float64 column for CSV
    (``ndarray.astype(str)``, NaN -> ``na_rep=""``), and NaN padding is bare
    commas. Any other ``values`` (an int trace prints ``5``, not ``5.0``) takes
    the old path.
    """

    n_meta = len(meta_cells)
    if not (
        isinstance(values, np.ndarray)
        and values.dtype == np.float64
        and values.ndim == 1
        and n_meta >= 2  # csv writes a lone empty field as '""'
        and n_meta + max_len == len(columns)  # else raise or write as it did
    ):
        row = [*meta_cells, *list(values)]
        if len(values) < max_len:
            row.extend([np.nan] * (max_len - len(values)))
        elif len(values) > max_len:
            # The old writer kept len(metadata) + len(AUC_COLUMNS) + max_len
            # cells: the header width, not len(meta_cells) + max_len.
            row = row[: len(columns)]
        return pd.DataFrame([row], columns=list(columns)).to_csv(index=False, header=False)

    eol = os.linesep  # to_csv's default lineterminator
    meta_txt = pd.DataFrame([list(meta_cells)], columns=list(columns[:n_meta])).to_csv(
        index=False, header=False
    )
    if not max_len:
        return meta_txt
    head = values[:max_len]
    if not head.size:
        return meta_txt[: -len(eol)] + "," * max_len + eol
    cells = head.astype(str)
    cells[np.isnan(head)] = ""
    return (
        meta_txt[: -len(eol)] + "," + ",".join(cells.tolist()) + "," * (max_len - head.size) + eol
    )


def _write_wide_frame(fh, frame: pd.DataFrame, n_meta: int, *, chunk_rows: int = 256) -> None:
    """Write ``frame.to_csv(index=False, header=False)`` to ``fh``, faster.

    Used to splice cached frozen rows. The first ``n_meta`` columns go through
    pandas unchanged. When every ``dir_val_*`` column after them is float64,
    those are formatted the way pandas formats float64 for CSV (see
    ``_wide_row_line``), up to each row's last non-NaN cell; the trailing NaN
    padding (most of a row at the 12,204-frame global width) is bare commas.
    Falls back to pandas for any other dtype, or when the metadata text does
    not split into one line per row (a quoted embedded newline).
    """

    values = frame.iloc[:, n_meta:]
    if n_meta < 2 or not all(dtype == np.float64 for dtype in values.dtypes):
        fh.write(frame.to_csv(index=False, header=False))
        return
    eol = os.linesep
    meta_lines = frame.iloc[:, :n_meta].to_csv(index=False, header=False).split(eol)
    if meta_lines and meta_lines[-1] == "":
        meta_lines.pop()
    if len(meta_lines) != len(frame):
        fh.write(frame.to_csv(index=False, header=False))
        return
    n_vals = values.shape[1]
    if not n_vals:
        fh.write("".join(line + eol for line in meta_lines))
        return
    for start in range(0, len(frame), chunk_rows):
        block = values.iloc[start : start + chunk_rows].to_numpy(dtype=np.float64)
        present = ~np.isnan(block)
        # cells up to and including each row's last non-NaN; the rest is padding
        kept = np.where(present.any(axis=1), n_vals - np.argmax(present[:, ::-1], axis=1), 0)
        parts = []
        for i, k in enumerate(kept.tolist()):
            meta = meta_lines[start + i]
            if not k:
                parts.append(meta + "," * n_vals + eol)
                continue
            cells = block[i, :k].astype(str)
            cells[~present[i, :k]] = ""
            parts.append(meta + "," + ",".join(cells.tolist()) + "," * (n_vals - k) + eol)
        fh.write("".join(parts))


class _PandasAppend:
    """Append handle for an output path pandas compresses (``.gz``, ``.bz2``,
    ``.zip``, ...). ``to_csv(path, mode="a")`` wrote each row as its own
    compressed member; a plain text handle would splice raw text into the
    file. Each ``write`` goes through pandas' own handle in append mode
    instead, so the file decompresses to exactly the plain-text output.
    """

    def __init__(self, target: Path) -> None:
        self.target = str(target)

    def write(self, text: str) -> None:
        from pandas.io.common import get_handle

        with get_handle(
            self.target, "a", encoding="utf-8", errors="strict", compression="infer"
        ) as handles:
            handles.handle.write(text)

    def close(self) -> None:
        pass


def _trial_read_columns(item: Mapping[str, object]) -> tuple[list[str], str | None, str | None]:
    """``(read_cols, frame_col, ts_col)`` for one build_wide_csv trial item.

    The measure plus any frame/timestamp column its cached header has, so the
    table is read once for the trace and the FPS estimate together.
    """

    measure = str(item["measure_col"])
    cached_cols = item.get("_header_cols") or []
    _hdr = pd.DataFrame(columns=cached_cols)
    frame_col = _pick_frame(_hdr) if cached_cols else None
    ts_col = _pick_timestamp(_hdr) if cached_cols else None
    read_cols = [measure]
    if frame_col and frame_col not in read_cols:
        read_cols.append(frame_col)
    if ts_col and ts_col not in read_cols:
        read_cols.append(ts_col)
    return read_cols, frame_col, ts_col


def _baseline_rows(full: pd.DataFrame, measure: str, nrows: int) -> pd.DataFrame | None:
    """The first ``nrows`` rows of a whole-table read, standing in for an
    ``nrows``-limited read of the same table -- or ``None`` if they might not.

    They match when ``measure`` came back numeric: the parser converts each
    token on its own, so the first ``nrows`` values are the ones a shorter read
    gets (an int-only window that read infers int64 casts to the same floats).
    An object column (a stray token anywhere) may parse differently once the
    window is read alone, so it takes the ``nrows``-limited read, as before.
    """

    if measure not in full.columns or full[measure].dtype.kind not in "iuf":
        return None
    return full.iloc[: max(0, int(nrows))]


def _flagged_from_rows(rows: pd.DataFrame, flagged_summary: dict) -> None:
    """Add a spliced slice's non-reactive flies to *flagged_summary*.

    Keyed exactly as the walk keys them -- ``(dataset, fly, fly_number label)``
    -- with the row's ``trimmed_global_min``/``max``: the walk writes its
    effective trimmed span into those cells, the same values it prints in the
    flagged-fly list. Every row of one fly carries the same values.
    """
    cols = ["dataset", "fly", "fly_number", "trimmed_global_min", "trimmed_global_max"]
    if rows is None or rows.empty or not set(cols + ["non_reactive_flag"]) <= set(rows.columns):
        return
    flagged = pd.to_numeric(rows["non_reactive_flag"], errors="coerce") == 1
    for dataset, fly, fly_number, gmin, gmax in rows.loc[flagged, cols].itertuples(index=False, name=None):
        if isinstance(fly_number, (float, np.floating)) and math.isfinite(fly_number) and float(fly_number).is_integer():
            fly_number = int(fly_number)  # an int column read back as float64
        flagged_summary.setdefault((str(dataset), str(fly), str(fly_number)), (float(gmin), float(gmax)))


def build_wide_csv(
    roots: Sequence[str],
    output_csv: str,
    *,
    measure_cols: Sequence[str],
    fps_fallback: float = 40.0,
    exclude_roots: Sequence[str] | None = None,
    distance_limits: tuple[float, float] | None = None,
    config_path: str | Path | None = None,
    trial_type_filter: str | Sequence[str] | None = None,
    extra_trial_exports: Mapping[str, str] | None = None,
    non_reactive_threshold: float | None = None,
    low_max_threshold_px: float = LOW_MAX_FLAG_THRESHOLD_PX,
    use_per_trial_baseline: bool = False,
    threshold_rule: ThresholdRule | None = None,
    frozen_slices: Mapping[str, tuple[pd.DataFrame, int]] | None = None,
    frozen_folders: Mapping[str, Iterable[str]] | None = None,
) -> None:
    print(
        f"[DEBUG] build_wide_csv → roots={list(roots)} output={output_csv} measure_cols={list(measure_cols)}"
    )
    out_path = Path(output_csv).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Frozen datasets: rows come from the freeze cache, their roots are NEVER
    # walked. Keyed by the `dataset` column value == root basename (:2668).
    # Values are (rows, own_max_len). This function stays config-free -- the
    # caller decides what is frozen and loads the slices.
    # Folder-level freeze: {dataset: {batch folder name, ...}}. Resolved by the
    # caller (fbpipe.utils.frozen_folders) so this function stays free of config
    # policy, exactly like frozen_slices. Frozen folders are still WALKED and
    # still emit rows -- the `frozen` column is what keeps them out of figures.
    frozen_dirs: dict[str, set[str]] = {
        str(k): {str(n) for n in (v or ())}
        for k, v in (frozen_folders or {}).items()
    }
    if frozen_dirs:
        _n = sum(len(v) for v in frozen_dirs.values())
        print(
            f"[FROZEN] {_n} experiment folder(s) marked frozen (rows kept, figures skip them): "
            + "; ".join(
                f"{ds}={len(names)}" for ds, names in sorted(frozen_dirs.items()) if names
            )
        )

    frozen: dict[str, tuple[pd.DataFrame, int]] = {
        str(k): v for k, v in (frozen_slices or {}).items()
    }
    if frozen:
        print(f"[FROZEN] Splicing cached rows for: {', '.join(sorted(frozen))}")

    # Load tracking config for proboscis detection quality checks
    settings = load_settings(config_path or DEFAULT_CONFIG_PATH)
    tracking_cfg = settings.tracking

    class2_min, class2_max = _resolve_distance_limits(distance_limits, config_path)
    print(
        f"[DEBUG] build_wide_csv: applying distance limits [{class2_min:.3f}, {class2_max:.3f}] for local extrema"
    )
    trimmed_threshold = (
        float(non_reactive_threshold)
        if non_reactive_threshold is not None
        else float(NON_REACTIVE_SPAN_PX)
    )

    items: list[dict[str, object]] = []
    flagged_summary: dict[tuple[str, str, str], tuple[float, float]] = {}
    max_len = 0
    config_excludes: list[str] = []
    if config_path:
        raw_cfg = load_raw_config(config_path)
        wide_cfg = raw_cfg.get("analysis", {}).get("combined", {}).get("wide", {})
        if isinstance(wide_cfg, dict):
            config_excludes = list(wide_cfg.get("exclude_roots", []) or [])

    exclude_items = list(exclude_roots or ())
    exclude_items.extend(config_excludes)
    exclude = {Path(root).expanduser().resolve() for root in exclude_items}
    exclude |= MANDATORY_WIDE_EXCLUDES

    if trial_type_filter is None:
        trial_type_allow: set[str] | None = None
    else:
        if isinstance(trial_type_filter, (str, bytes)):
            trial_type_allow = {str(trial_type_filter).strip().lower()}
        else:
            trial_type_allow = {
                str(value).strip().lower()
                for value in trial_type_filter
                if str(value).strip()
            }
        if not trial_type_allow:
            trial_type_allow = None

    for root in _normalise_roots(roots):
        if root in exclude:
            print(f"[SKIP] Excluding dataset root: {root}")
            continue
        dataset = root.name
        if dataset in frozen:
            # freeze.data is a promise, not a check: never stat/iterdir/hash a
            # frozen root. This skip IS the performance win.
            print(f"[FROZEN] Not walking root (cached rows will be spliced): {root}")
            continue
        for fly_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            fly = fly_dir.name
            # Resolve canonical genotype from the batch's session_metadata.txt and
            # ntfy-alert (once) on any uncatalogued "Fly Type:" so it can be added.
            # v1 ("legacy") has no genotype concept and no session_metadata.txt, so
            # skip the lookup there (fly_type is not written into the wide CSV).
            if _is_legacy(fly_dir):
                # Legacy (v1) has no genotype concept and no session_metadata.txt;
                # keep a neutral placeholder so the per-trial items dict stays
                # uniform. The fly_type column itself is dropped from the legacy
                # schema below (see meta_prefix), preserving v1 byte-for-byte.
                fly_type = UNKNOWN_FLY_TYPE
                print(f"[DEBUG] build_wide_csv: scanning fly_dir={fly_dir}")
            else:
                fly_type = fly_type_for_dir(fly_dir, alert_new=True, context=f"{dataset}/{fly}")
                print(f"[DEBUG] build_wide_csv: scanning fly_dir={fly_dir} fly_type={fly_type}")
            for csv_path in _find_trial_csvs(fly_dir):
                trial_type = _infer_category(csv_path).lower()
                if trial_type_allow is not None and trial_type not in trial_type_allow:
                    continue
                try:
                    header = pd.DataFrame(columns=read_schema_columns(csv_path))
                except Exception as exc:
                    print(f"[WARN] Skip {csv_path.name}: header read error: {exc}")
                    continue
                print(
                    f"[DEBUG] build_wide_csv: candidate={csv_path.name} columns={list(header.columns)}"
                )
                measure = _pick_column(header, measure_cols)
                if measure is None:
                    print(f"[SKIP] {csv_path.name}: none of {measure_cols} present.")
                    continue
                slot_label = None
                slot_match = FLY_SLOT_REGEX.search(csv_path.stem)
                if slot_match:
                    slot_label = slot_match.group(1).strip().lower()
                fly_number = _extract_fly_number(slot_label, csv_path.stem, fly_dir.name)
                fly_number_label = str(fly_number) if fly_number is not None else "UNKNOWN"
                if fly_number is not None and not slot_label:
                    slot_label = f"fly{fly_number}".strip().lower()
                if fly_number is None:
                    print(
                        f"[WARN] build_wide_csv: {csv_path.name} lacks fly number token; using 'UNKNOWN'"
                    )
                else:
                    print(
                        f"[DEBUG] build_wide_csv: {csv_path.name} fly_number={fly_number_label}"
                    )
                items.append(
                    {
                        "dataset": dataset,
                        "fly": fly,
                        "fly_key": f"{dataset}::{fly}",
                        "fly_number": fly_number_label,
                        "fly_type": fly_type,
                        "fly_dir": str(fly_dir),
                        "csv_path": csv_path,
                        "measure_col": measure,
                        "trial_type": trial_type,
                        "slot_label": slot_label,
                        "_header_cols": list(header.columns),
                    }
                )

    if not items and not frozen:
        raise RuntimeError("No eligible pretest/testing/training CSVs found in provided roots.")

    # Compute max_len via a cheap row count (parquet footer or csv line count;
    # avoids a full read per file).
    for item in items:
        try:
            n_rows = _table_num_rows(Path(item["csv_path"]))
        except Exception:
            n_rows = 0
        max_len = max(max_len, n_rows)

    # Fold each frozen dataset's OWN max trace length into the global max.
    # Without this, a frozen dataset whose traces are longer than any live
    # dataset's has its cached rows silently CHOPPED by the truncation branch
    # below (:3283-3284) -- data loss with no error.
    for _frozen_rows, _own in frozen.values():
        max_len = max(max_len, int(_own))

    # Trial metadata resolved once per (trial, n_frames hint) for THIS build
    # only -- a sidecar edited between runs must reach the next build.
    trial_meta_memo: dict[tuple, object] = {}
    # Whole-table reads made by the baseline pass, handed to the main loop
    # (which pops each one) instead of reading those tables a second time.
    prefetched: dict[str, pd.DataFrame] = {}
    fly_before_samples: dict[str, list[np.ndarray]] = {}
    baseline_types = trial_type_allow or {"testing"}
    for item in items:
        csv_path = Path(item["csv_path"])
        measure = str(item["measure_col"])
        if item.get("trial_type") not in baseline_types:
            continue
        # Read up to the per-trial odor-on frame so the baseline sample for
        # RandomPanel-style short trials does not bleed into the stim window.
        # Legacy protocol always uses the hardcoded 1260-frame before window.
        if _is_legacy(csv_path):
            _before_nrows = BEFORE_FRAMES
        else:
            try:
                _meta_pre = _resolve_trial_meta_for_csv(csv_path, memo=trial_meta_memo)
                _before_nrows = (
                    int(_meta_pre.odor_on_frame)
                    if _meta_pre.odor_on_frame is not None
                    else BEFORE_FRAMES
                )
            except Exception:
                _before_nrows = BEFORE_FRAMES
        # The main loop's own read of this table, sampled here when its first
        # rows are exactly what the nrows-limited read returns (_baseline_rows).
        df_before = None
        try:
            _full = _read_trial_table(csv_path, columns=_trial_read_columns(item)[0])
            df_before = _baseline_rows(_full, measure, max(1, _before_nrows))
            if df_before is not None:
                prefetched[str(csv_path)] = _full
        except Exception:
            df_before = None
        if df_before is None:
            try:
                df_before = _read_trial_table(
                    csv_path, columns=[measure], nrows=max(1, _before_nrows)
                )
            except Exception as exc:
                print(f"[WARN] build_wide_csv: failed to read before segment from {csv_path.name}: {exc}")
                continue
        series = pd.to_numeric(df_before[measure], errors="coerce").astype(float).to_numpy()
        if series.size == 0:
            continue
        finite_mask = np.isfinite(series)
        if not np.any(finite_mask):
            continue
        finite_values = series[finite_mask]
        if finite_values.size:
            fly_before_samples.setdefault(item["fly_key"], []).append(finite_values)

    fly_before_medians: dict[str, float] = {}
    for key, chunks in fly_before_samples.items():
        if not chunks:
            fly_before_medians[key] = float("nan")
            continue
        merged = np.concatenate(chunks)
        if merged.size == 0:
            fly_before_medians[key] = float("nan")
        else:
            fly_before_medians[key] = float(np.nanmedian(merged))

    meta_prefix = ["dataset", "fly", "fly_number"]
    # v2 records a per-batch genotype ("fly_type") so result figures can be
    # split by genotype. Placed right after fly_number to keep the positional
    # code_maps contract (column_order[2] == "fly_number"). Legacy omits it to
    # reproduce the v1 wide schema byte-for-byte.
    if not _is_legacy():
        meta_prefix = meta_prefix + ["fly_type"]
    stat_columns = [
        "global_min",
        "global_max",
        "trimmed_global_min",
        "trimmed_global_max",
        "local_min",
        "local_max",
        "local_min_before",
        "local_max_before",
        "before_std_from_median",
        "local_min_during",
        "local_max_during",
        "local_max_over_global_min",
        "local_max_during_over_global_min",
        "non_reactive_flag",
        "low_max_flag",
        "tracking_missing_frames",
        "tracking_pct_missing",
        "tracking_flagged",
        "trace_len",
    ]
    # Per-trial window seconds, sourced from the Pi rig sidecar + ActiveOFM
    # column (v2 only). Consumed by envelope figure scripts so each trial's
    # x-axis and odor-shading reflect actual rig timing. The legacy protocol
    # reproduces v1's wide schema, which has no per-trial seconds columns, so
    # they are omitted there (schema is uniform per file -> global protocol).
    if not _is_legacy():
        stat_columns += [
            "trial_odor_on_s",
            "trial_odor_off_s",
            "trial_duration_s",
            # First optogenetic light-on time (s from recording start), parsed
            # from the rig sensors_output_*.csv; draws the green light line.
            "trial_light_on_s",
        ]
    meta_suffix = ["trial_type", "trial_label", "fps"]
    # Folder-level freeze marker. Appended LAST in the metadata block rather
    # than beside `fly` (where it reads more naturally) so it cannot shift the
    # position of any existing column -- meta_prefix carries the positional
    # code_maps contract (column_order[2] == "fly_number"). Legacy omits it to
    # reproduce the v1 wide schema byte-for-byte.
    if not _is_legacy():
        meta_suffix = meta_suffix + ["frozen"]
    metadata = meta_prefix + stat_columns + meta_suffix
    value_cols = [f"dir_val_{idx}" for idx in range(max_len)]
    header_df = pd.DataFrame(columns=metadata + list(AUC_COLUMNS) + value_cols)
    header_df.to_csv(out_path, index=False)

    extra_paths: dict[str, Path] = {}
    if extra_trial_exports:
        for key, export_path in extra_trial_exports.items():
            trial_key = str(key).strip().lower()
            if not trial_key:
                continue
            target = Path(export_path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            header_df.to_csv(target, index=False)
            extra_paths[trial_key] = target

    row_cols = metadata + list(AUC_COLUMNS) + value_cols
    n_meta = len(metadata) + len(AUC_COLUMNS)
    # One append handle per output for the whole build; rows used to reopen
    # the file per row via to_csv(mode="a"). utf-8 + newline="" is how pandas
    # opens a path for to_csv. Line-buffered, so every finished row is on disk
    # as soon as it is written -- as it was with the per-row open/close --
    # even if the build raises before the close below, which runs before the
    # frozen-row sort reads the files back. A path pandas would compress
    # (.csv.gz, ...) appends through pandas instead (_PandasAppend).
    out_handles: dict[str, object] = {}

    def _out(target: Path):
        fh = out_handles.get(str(target))
        if fh is None:
            from pandas.io.common import infer_compression

            if infer_compression(str(target), "infer") is not None:
                fh = _PandasAppend(target)
            else:
                fh = open(target, "a", encoding="utf-8", newline="", buffering=1)
            out_handles[str(target)] = fh
        return fh

    slot_stats_cache: dict[tuple[str, str], tuple[float, float] | None] = {}
    distance_trim_cache: dict[tuple[str, str], tuple[float, float, int] | None] = {}

    items_sorted = sorted(
        items,
        key=lambda entry: (
            entry["dataset"],
            entry["fly"],
            entry["fly_number"],
            str(entry["csv_path"]),
        ),
    )

    main_trial_allow = {"testing"}
    main_rows_written = 0

    for (dataset, fly, fly_number_label), grouped in groupby(
        items_sorted,
        key=lambda entry: (
            entry["dataset"],
            entry["fly"],
            entry["fly_number"],
        ),
    ):
        group_items = list(grouped)
        # All trials in a (dataset, fly) group share one batch dir => one
        # genotype, so read it off the first item. UNKNOWN for legacy / sidecar-
        # less batches; only emitted to the row when not _is_legacy() (below).
        fly_type = str(group_items[0].get("fly_type", UNKNOWN_FLY_TYPE))
        fly_dir_path = Path(group_items[0]["fly_dir"]).expanduser().resolve()
        slot_choices = sorted(
            {
                str(item.get("slot_label")).strip().lower()
                for item in group_items
                if item.get("slot_label")
            }
        )
        slot_label = slot_choices[0] if slot_choices else None
        if len(slot_choices) > 1:
            print(
                "[WARN] build_wide_csv: "
                f"dataset={dataset} fly={fly} fly_number={fly_number_label} "
                f"had multiple slot labels {slot_choices}; using {slot_label}."
            )
        if not slot_label and str(fly_number_label).isdigit():
            slot_label = f"fly{fly_number_label}".strip().lower()
        slot_token = (slot_label or "").strip().lower()
        slot_cache_key = (str(fly_dir_path), slot_token)
        if slot_cache_key not in slot_stats_cache:
            slot_stats_cache[slot_cache_key] = _load_distance_stats(fly_dir_path, slot_token or None)
        slot_stats = slot_stats_cache[slot_cache_key]
        if slot_cache_key not in distance_trim_cache:
            distance_trim_cache[slot_cache_key] = _compute_distance_trimmed_span(
                fly_dir_path,
                slot_token or None,
                class2_min=class2_min,
                class2_max=class2_max,
            )
        raw_trimmed = distance_trim_cache[slot_cache_key]
        fly_span_min = math.inf
        fly_span_max = -math.inf
        in_range_samples = 0
        trial_results: list[dict[str, object]] = []
        # Collect samples from BOTH testing and training trials for non-reactive detection
        all_trial_samples: list[np.ndarray] = []

        for item in group_items:
            csv_path = Path(item["csv_path"])
            measure = str(item["measure_col"])

            # Single read: fetch measure + frame + timestamp columns together
            # (already done by the baseline pass for most testing tables).
            read_cols, frame_col, ts_col = _trial_read_columns(item)
            chunk = prefetched.pop(str(csv_path), None)
            if chunk is None:
                try:
                    chunk = _read_trial_table(csv_path, columns=read_cols)
                except Exception as exc:
                    print(f"[WARN] Read failed {csv_path}: {exc}")
                    continue

            values = pd.to_numeric(chunk[measure], errors="coerce").astype(float).to_numpy()

            fps = math.nan
            if frame_col and ts_col and frame_col in chunk.columns and ts_col in chunk.columns:
                try:
                    seconds = _seconds_from_timestamp(chunk, ts_col)
                    fps_est = _estimate_fps(seconds)
                    if fps_est and np.isfinite(fps_est) and fps_est > 0:
                        fps = float(fps_est)
                except Exception as exc:
                    print(f"[WARN] FPS inference failed for {csv_path.name}: {exc}")
            if not np.isfinite(fps):
                fps = float(fps_fallback)

            trial_type = _infer_category(csv_path)
            label = _trial_label(csv_path)
            print(
                f"[DEBUG] build_wide_csv: writing dataset={dataset} fly={fly} "
                f"fly_number={fly_number_label} fps={fps:.3f} frames={len(values)}"
            )

            # Pull per-trial windows from the Pi rig sidecar / ActiveOFM CSV
            # so trials with non-standard lengths or odor timing are scored
            # correctly. Falls back to legacy 1260/2460 defaults when sidecars
            # are missing. Under the legacy protocol we skip sidecar metadata
            # entirely (meta=None) so every odor window uses the hardcoded
            # 1260/2460 constants — byte-for-byte v1 behavior.
            if _is_legacy(csv_path):
                meta = None
            else:
                try:
                    meta = _resolve_trial_meta_for_csv(
                        csv_path, n_frames_hint=int(len(values)), memo=trial_meta_memo
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    print(f"[WARN] trial-meta load failed for {csv_path.name}: {exc}")
                    meta = None
            odor_on_in = meta.odor_on_frame if meta is not None else None
            odor_off_in = meta.odor_off_frame if meta is not None else None
            metrics = _compute_trial_metrics(
                values,
                fps,
                fallback_fps=fps_fallback,
                default_fps=fps_fallback,
                fly_before_median=fly_before_medians.get(item["fly_key"], float("nan")),
                use_per_trial_baseline=use_per_trial_baseline,
                odor_on_frame=odor_on_in,
                odor_off_frame=odor_off_in,
                threshold_rule=threshold_rule,
            )

            finite_mask = np.isfinite(values)
            finite_values = values[finite_mask]
            if finite_values.size:
                local_min = float(np.min(finite_values))
                local_max = float(np.max(finite_values))
                fly_span_min = min(fly_span_min, local_min)
                fly_span_max = max(fly_span_max, local_max)
                in_range_samples += int(finite_values.size)
            else:
                local_min = float("nan")
                local_max = float("nan")
                print(
                    "[WARN] build_wide_csv: no finite values found for "
                    f"dataset={dataset} fly={fly} fly_number={fly_number_label}; local extrema set to NaN."
                )

            # Use per-trial windows from the sidecar; fall back to the legacy
            # pipeline-wide constants when no sidecar is available.
            _during_start = int(meta.odor_on_frame) if meta is not None and meta.odor_on_frame is not None else DURING_START_FRAME
            _during_end = int(meta.odor_off_frame) if meta is not None and meta.odor_off_frame is not None else DURING_END_FRAME
            during_slice = values[_during_start:_during_end]
            if during_slice.size:
                during_mask = np.isfinite(during_slice)
                during_in_range_values = during_slice[during_mask]
            else:
                during_in_range_values = np.empty(0, dtype=float)

            if during_in_range_values.size:
                local_min_during = float(np.min(during_in_range_values))
                local_max_during = float(np.max(during_in_range_values))
            else:
                local_min_during = float("nan")
                local_max_during = float("nan")

            _before_end = int(meta.odor_on_frame) if meta is not None and meta.odor_on_frame is not None else BEFORE_FRAMES
            before_slice = values[:_before_end]
            if before_slice.size:
                before_mask = np.isfinite(before_slice)
                if before_mask.any():
                    before_vals = before_slice[before_mask]
                    local_min_before = float(np.min(before_vals))
                    local_max_before = float(np.max(before_vals))
                    before_median = float(np.nanmedian(before_vals))
                    if np.isfinite(before_median):
                        before_std_from_median = float(
                            np.sqrt(np.nanmean((before_vals - before_median) ** 2))
                        )
                    else:
                        before_std_from_median = float("nan")
                else:
                    local_min_before = float("nan")
                    local_max_before = float("nan")
                    before_std_from_median = float("nan")
            else:
                local_min_before = float("nan")
                local_max_before = float("nan")
                before_std_from_median = float("nan")

            # Compute tracking quality from raw distance CSV (if available)
            tracking_quality = {"missing_frames": 0, "pct_missing": 0.0, "flagged": False}
            if tracking_cfg.apply_missing_frame_check:
                # Try to find corresponding raw distance CSV in RMS_calculations directory
                rms_dir = fly_dir_path / "RMS_calculations"
                if rms_dir.is_dir():
                    # Build pattern to match trial type and number from label
                    trial_pattern = f"*{trial_type.lower()}*{label}*distances*.csv"
                    distance_csvs = list(rms_dir.glob(trial_pattern))
                    if not distance_csvs:
                        # Try a broader search
                        trial_num_str = str(label).replace(trial_type, "").replace("_", "").strip()
                        trial_pattern = f"*{trial_type.lower()}*{trial_num_str}*distances*.csv"
                        distance_csvs = list(rms_dir.glob(trial_pattern))

                    if distance_csvs:
                        raw_csv = distance_csvs[0]  # Take first match
                        tracking_quality = compute_tracking_quality_per_trial(
                            raw_csv,
                            max_missing_frames=tracking_cfg.max_missing_frames_per_trial,
                            max_missing_pct=tracking_cfg.max_missing_frames_pct_per_trial,
                        )

            # Per-trial window seconds from the rig sidecar so downstream
            # figures can shade odor-on/off and set the x-axis per trial.
            _fps_for_seconds = float(fps) if math.isfinite(float(fps)) and float(fps) > 0 else float(fps_fallback)
            if meta is not None:
                _trial_odor_on_s, _trial_odor_off_s, _trial_duration_s = (
                    _trial_window_seconds(meta, _fps_for_seconds)
                )
                _trial_light_on_s = (
                    float(meta.light_on_s)
                    if meta.light_on_s is not None and math.isfinite(float(meta.light_on_s))
                    else float("nan")
                )
            else:
                _trial_odor_on_s = float("nan")
                _trial_odor_off_s = float("nan")
                _trial_duration_s = float(len(values)) / max(_fps_for_seconds, 1e-6)
                _trial_light_on_s = float("nan")

            trial_results.append(
                {
                    "trial_type": trial_type,
                    "label": label,
                    "fps": float(fps),
                    "metrics": metrics,
                    "values": values,
                    "local_min": local_min,
                    "local_max": local_max,
                    "local_min_before": local_min_before,
                    "local_max_before": local_max_before,
                    "before_std_from_median": before_std_from_median,
                    "local_min_during": local_min_during,
                    "local_max_during": local_max_during,
                    "tracking_missing_frames": tracking_quality.get("missing_frames", 0),
                    "tracking_pct_missing": tracking_quality.get("pct_missing", 0.0),
                    "tracking_flagged": tracking_quality.get("flagged", False),
                    "trace_len": int(len(values)),
                    "trial_odor_on_s": float(_trial_odor_on_s),
                    "trial_odor_off_s": float(_trial_odor_off_s),
                    "trial_duration_s": float(_trial_duration_s),
                    "trial_light_on_s": float(_trial_light_on_s),
                }
            )
            # Collect samples from BOTH testing and training trials
            trial_type_lower = trial_type.strip().lower()
            if trial_type_lower in ("testing", "training"):
                finite_vals = values[np.isfinite(values)]
                if finite_vals.size:
                    all_trial_samples.append(finite_vals.astype(float, copy=False))

        if in_range_samples:
            gmin = float(fly_span_min)
            gmax = float(fly_span_max)
        else:
            gmin = float("nan")
            gmax = float("nan")
            print(
                "[WARN] build_wide_csv: "
                f"no in-range samples found for dataset={dataset} fly={fly} "
                f"fly_number={fly_number_label}; global extrema set to NaN."
            )

        if slot_stats is not None:
            gmin, gmax = slot_stats

        raw_sample_count = 0
        if raw_trimmed is not None:
            trimmed_min, trimmed_max, raw_sample_count = raw_trimmed
        elif all_trial_samples:
            # Combine measure values as a fallback when raw traces are unavailable.
            combined_samples = np.concatenate(all_trial_samples)
            if combined_samples.size:
                trimmed_min = float(np.nanpercentile(combined_samples, 1))
                trimmed_max = float(np.nanpercentile(combined_samples, 99))
                raw_sample_count = combined_samples.size
            else:
                trimmed_min = float("nan")
                trimmed_max = float("nan")
        else:
            trimmed_min = float("nan")
            trimmed_max = float("nan")

        trimmed_min_effective = trimmed_min if math.isfinite(trimmed_min) else gmin
        trimmed_max_effective = trimmed_max if math.isfinite(trimmed_max) else gmax

        # Calculate span for debugging
        span = trimmed_max_effective - trimmed_min_effective if (
            math.isfinite(trimmed_min_effective) and math.isfinite(trimmed_max_effective)
        ) else float("nan")

        if math.isfinite(trimmed_min_effective) and math.isfinite(trimmed_max_effective):
            non_reactive = 1.0 if is_non_reactive_span(trimmed_min_effective, trimmed_max_effective, threshold=trimmed_threshold) else 0.0
        else:
            non_reactive = 0.0
        if math.isfinite(trimmed_max_effective):
            low_max_flag = 1.0 if trimmed_max_effective < float(low_max_threshold_px) else 0.0
        else:
            low_max_flag = 0.0

        # Enhanced logging for non-reactive flag debugging
        if non_reactive:
            flagged_summary[(dataset, fly, fly_number_label)] = (trimmed_min_effective, trimmed_max_effective)
            print(
                f"[NON-REACTIVE] dataset={dataset} fly={fly} fly_number={fly_number_label} "
                f"span={span:.2f}px (threshold={trimmed_threshold:.2f}px) "
                f"range=[{trimmed_min_effective:.2f}, {trimmed_max_effective:.2f}] "
                f"samples={raw_sample_count} "
                f"(testing+training)"
            )
        elif math.isfinite(span):
            # Log reactive flies with their spans for comparison
            print(
                f"[REACTIVE] dataset={dataset} fly={fly} fly_number={fly_number_label} "
                f"span={span:.2f}px (threshold={trimmed_threshold:.2f}px)"
            )
        if low_max_flag:
            print(
                f"[LOW-MAX] dataset={dataset} fly={fly} fly_number={fly_number_label} "
                f"max={trimmed_max_effective:.2f}px (< {float(low_max_threshold_px):.2f}px)"
            )

        trial_results.sort(
            key=lambda result: (
                str(result["trial_type"]).strip().lower(),
                _trial_num(result["label"]),
                result["label"],
            )
        )
        baseline_min = trimmed_min_effective if math.isfinite(trimmed_min_effective) else gmin
        for result in trial_results:
            values = result["values"]
            local_max_over_global_min = float("nan")
            local_max_val = result["local_max"]
            if (
                isinstance(local_max_val, (float, int))
                and math.isfinite(local_max_val)
                and math.isfinite(baseline_min)
                and baseline_min != 0.0
            ):
                local_max_over_global_min = float(local_max_val) / float(baseline_min)

            local_max_during_over_global_min = float("nan")
            local_max_during_val = result["local_max_during"]
            if (
                isinstance(local_max_during_val, (float, int))
                and math.isfinite(local_max_during_val)
                and math.isfinite(baseline_min)
                and baseline_min != 0.0
            ):
                local_max_during_over_global_min = float(local_max_during_val) / float(baseline_min)

            # v2 emits four per-trial seconds cells; legacy omits them so the
            # row width matches the legacy stat_columns schema above.
            _trial_seconds_cells = (
                []
                if _is_legacy()
                else [
                    result.get("trial_odor_on_s", float("nan")),
                    result.get("trial_odor_off_s", float("nan")),
                    result.get("trial_duration_s", float("nan")),
                    result.get("trial_light_on_s", float("nan")),
                ]
            )
            # v2 emits the genotype cell right after fly_number; legacy omits it
            # so the row width matches the legacy meta_prefix schema above.
            _fly_type_cells = [] if _is_legacy() else [fly_type]
            # v2 emits the folder-freeze marker as the last metadata cell;
            # legacy omits it so the row width matches the legacy schema above.
            _frozen_cells = (
                []
                if _is_legacy()
                else [fly in frozen_dirs.get(dataset, ())]
            )
            meta_cells = [
                dataset,
                fly,
                fly_number_label,
                *_fly_type_cells,
                gmin,
                gmax,
                trimmed_min_effective,
                trimmed_max_effective,
                result["local_min"],
                result["local_max"],
                result["local_min_before"],
                result["local_max_before"],
                result["before_std_from_median"],
                result["local_min_during"],
                result["local_max_during"],
                local_max_over_global_min,
                local_max_during_over_global_min,
                non_reactive,
                low_max_flag,
                result.get("tracking_missing_frames", 0),
                result.get("tracking_pct_missing", 0.0),
                result.get("tracking_flagged", False),
                result.get("trace_len", len(values)),
                *_trial_seconds_cells,
                result["trial_type"],
                result["label"],
                float(result["fps"]),
                *_frozen_cells,
                result["metrics"]["AUC-Before"],
                result["metrics"]["AUC-During"],
                result["metrics"]["AUC-After"],
                result["metrics"]["AUC-During-Before-Ratio"],
                result["metrics"]["AUC-After-Before-Ratio"],
                result["metrics"]["TimeToPeak-During"],
                result["metrics"]["Peak-Value"],
            ]

            trial_key = str(result["trial_type"]).strip().lower()
            extra_target = extra_paths.get(trial_key)
            if trial_key not in main_trial_allow and extra_target is None:
                continue
            # values NaN-padded / truncated to max_len (the dir_val_* columns).
            line = _wide_row_line(meta_cells, values, max_len, row_cols)
            if trial_key in main_trial_allow:
                _out(out_path).write(line)
                main_rows_written += 1
            if extra_target is not None:
                _out(extra_target).write(line)

    # Splice frozen rows. reindex(columns=...) IS pad-and-truncate: it inserts
    # NaN for dir_val_* columns the cache lacks and drops any beyond max_len --
    # exactly the live semantics at :3281-3284, in one call.
    target_cols = metadata + list(AUC_COLUMNS) + value_cols
    for _ds in sorted(frozen):
        _rows, _ = frozen[_ds]
        # The walk lists its non-reactive flies as it goes; a spliced dataset
        # is not walked, so its entries come back from the cached rows, which
        # carry the very values the walk printed (trimmed_global_* hold the
        # effective trimmed span). Without this the list would drop every
        # spliced dataset -- under auto-freeze, nearly all of them most nights.
        _flagged_from_rows(_rows, flagged_summary)
        aligned = _rows.reindex(columns=target_cols)
        # A slice cached before the `frozen` column existed reindexes to NaN.
        # NaN is not False, so without this every data-frozen dataset would read
        # as ambiguous the first time this ships. Such a slice predates folder
        # freeze, so none of its folders was retired when it was cached: False
        # is not a guess -- it is the only correct value.
        if "frozen" in aligned.columns:
            aligned["frozen"] = aligned["frozen"].fillna(False).astype(bool)
        trial_keys = aligned["trial_type"].astype(str).str.strip().str.lower()
        if trial_type_allow is not None:
            # Mirror the live-path gate at :2703-2704: a filtered-out trial
            # type must never reach main_trial_allow / extra_paths routing,
            # regardless of what the frozen cache contains.
            _keep = trial_keys.isin(trial_type_allow)
            aligned = aligned[_keep]
            trial_keys = trial_keys[_keep]
        for trial_key, group in aligned.groupby(trial_keys):
            if trial_key in main_trial_allow:
                _write_wide_frame(_out(out_path), group, n_meta)
                main_rows_written += len(group)
            extra_target = extra_paths.get(trial_key)
            if extra_target is not None:
                _write_wide_frame(_out(extra_target), group, n_meta)

    for _fh in out_handles.values():
        _fh.close()

    if frozen:
        # Live rows were written in items_sorted order, i.e. sorted by
        # (dataset, fly, fly_number, csv_path) -- see items_sorted at
        # :2880-2888 -- so each dataset's rows are already contiguous and
        # internally ordered. Frozen rows are appended AFTER the entire live
        # write loop, so a frozen dataset that sorts before a live one (e.g.
        # "FROZEN" < "LIVE") lands in the wrong place unless we restore
        # global order here. A dataset is never both live and frozen (frozen
        # roots are skipped, never walked), so blocks never interleave: a
        # STABLE sort keyed on `dataset` alone reproduces the exact ordering
        # `items_sorted` would have produced.
        #
        # Sorted at the LINE level (not via pandas) so this can never alter
        # float formatting or NaN rendering -- re-serializing through
        # pd.read_csv/to_csv would itself break byte-identity with the
        # unfrozen baseline. Applied to out_path AND every extra_paths target
        # so the Parquet siblings below (read back via pd.read_csv) inherit
        # the corrected order too.
        for _sort_target in [out_path, *extra_paths.values()]:
            _sort_target = Path(_sort_target)
            _raw = _sort_target.read_bytes()
            if not _raw:
                continue
            _lines = _raw.split(b"\n")
            _header, _data = _lines[0], _lines[1:]
            _trailing_newline = bool(_data) and _data[-1] == b""
            if _trailing_newline:
                _data = _data[:-1]
            _data.sort(key=lambda _line: _line.split(b",", 1)[0])
            if _trailing_newline:
                _data.append(b"")
            _sort_target.write_bytes(b"\n".join([_header, *_data]))

    flagged_path = out_path.with_name(out_path.stem + "_flagged_flies.txt")
    with flagged_path.open("w", encoding="utf-8") as fh:
        fh.write(
            f"# Flies flagged as non-reactive after 1st–99th percentile pixel trimming (span ≤ {trimmed_threshold:g} px)\n"
        )
        fh.write("# dataset,fly,fly_number,trimmed_global_min,trimmed_global_max\n")
        if flagged_summary:
            for key in sorted(flagged_summary):
                dataset, fly, fly_number = key
                gmin, gmax = flagged_summary[key]
                gmin_txt = f"{gmin:.3f}" if math.isfinite(gmin) else "nan"
                gmax_txt = f"{gmax:.3f}" if math.isfinite(gmax) else "nan"
                fh.write(f"{dataset},{fly},{fly_number},{gmin_txt},{gmax_txt}\n")
        else:
            fh.write("# None detected\n")
    print(f"[OK] Wrote flagged fly summary: {flagged_path}")
    if main_rows_written:
        print(f"[OK] Wrote combined direction-value table: {out_path}")
    else:
        print(
            "[WARN] build_wide_csv: no testing rows were written to the primary output; "
            "check source data."
        )
    for trial_key, target in extra_paths.items():
        print(f"[OK] Wrote {trial_key} subset: {target}")

    # Emit Parquet siblings so analysis consumers (fbpipe.analysis.read_wide_table)
    # load these large wide tables columnar (~3-4x faster + selective columns).
    # Read with default dtypes so the Parquet is byte-faithful to pd.read_csv (no
    # dtype drift); the CSV is kept for any literal-".csv" reader.
    try:
        from fbpipe.utils.tables import write_table

        for _tgt in [out_path, *extra_paths.values()]:
            _tgt = Path(_tgt)
            if _tgt.exists():
                write_table(pd.read_csv(_tgt), _tgt, replace_legacy_csv=False)
                print(f"[OK] Wrote Parquet sibling: {_tgt.with_suffix('.parquet').name}")
    except Exception as exc:  # never fail the build over the optional sidecar
        print(f"[WARN] build_wide_csv: Parquet sibling(s) skipped: {exc}")


def wide_to_matrix(input_csv: str, output_dir: str) -> None:
    csv_path = Path(input_csv).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Accept either the .csv or a .parquet sibling (parquet preferred).
    df = read_table(csv_path)
    if "fly_number" in df.columns:
        df["fly_number"] = df["fly_number"].astype(str)
    meta_preference = [
        "dataset",
        "fly",
        "fly_number",
        # v2-only genotype column; absent from legacy wide CSVs (filtered out
        # by the `if column in df.columns` guard below) so legacy code_maps are
        # unchanged. Kept after fly_number to preserve column_order positions.
        "fly_type",
        "trial_type",
        "trial_label",
        "fps",
    ]
    meta_cols = [column for column in meta_preference if column in df.columns]
    if not meta_cols:
        raise RuntimeError(
            "No metadata columns found. Expected at least dataset/fly/trial_type/trial_label."
        )

    metric_cols = [col for col in AUC_COLUMNS if col in df.columns]
    extra_metrics = [
        col
        for col in (
            "global_min",
            "global_max",
            "trimmed_global_min",
            "trimmed_global_max",
            "local_min",
            "local_max",
            "local_min_before",
            "local_max_before",
            "local_min_during",
            "local_max_during",
            "before_std_from_median",
            "local_max_over_global_min",
            "local_max_during_over_global_min",
            "non_reactive_flag",
            "low_max_flag",
            "tracking_missing_frames",
            "tracking_pct_missing",
            "tracking_flagged",
            "trace_len",
            "trial_odor_on_s",
            "trial_odor_off_s",
            "trial_duration_s",
            "trial_light_on_s",
        )
        if col in df.columns
    ]
    metric_cols.extend(extra_metrics)
    env_cols = [
        column
        for column in df.columns
        if column not in meta_cols and column not in metric_cols
    ]
    prefixed_env_cols = [column for column in env_cols if column.startswith("dir_val_")]
    if prefixed_env_cols:
        env_cols = prefixed_env_cols
    if not env_cols:
        raise RuntimeError("No envelope columns found.")

    code_maps: dict[str, dict[str, int]] = {}
    df_num = df.copy()
    for column in meta_cols:
        uniques = pd.Series(df[column].astype(str).fillna("UNKNOWN")).unique().tolist()
        mapping = {"UNKNOWN": 0}
        code = 1
        for value in uniques:
            if value not in mapping:
                mapping[value] = code
                code += 1
        code_maps[column] = mapping
        df_num[column] = df_num[column].astype(str).map(mapping).fillna(0).astype(np.int32)

    if metric_cols:
        metric_numeric = (
            df_num[metric_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .astype(np.float32, copy=False)
        )
        df_num[metric_cols] = metric_numeric
    if env_cols:
        env_numeric = (
            df_num[env_cols]
            .apply(pd.to_numeric, errors="coerce")
            .astype(np.float32, copy=False)
        )
        df_num[env_cols] = env_numeric

    ordered_cols = meta_cols + metric_cols + env_cols
    matrix_float32 = df_num[ordered_cols].to_numpy(dtype=np.float32, copy=False)
    finite_info = np.finfo(np.float16)
    np.clip(matrix_float32, finite_info.min, finite_info.max, out=matrix_float32)
    matrix = matrix_float32.astype(np.float16)

    matrix_path = out_dir / "envelope_matrix_float16.npy"
    codes_path = out_dir / "code_maps.json"
    key_path = out_dir / "code_key.txt"

    np.save(matrix_path, matrix)
    with open(codes_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "column_order": ordered_cols,
                "code_maps": code_maps,
                "metric_columns": metric_cols,
                "env_columns": env_cols,
            },
            fh,
            indent=2,
        )

    with open(key_path, "w", encoding="utf-8") as fh:
        fh.write("# Envelope matrix schema (float16), row-wise\n")
        fh.write("# Columns (in order):\n")
        for idx, column in enumerate(ordered_cols):
            fh.write(f"{idx:>5}: {column}\n")
        fh.write("\n# Metadata code maps (string → integer code)\n")
        for column in meta_cols:
            fh.write(f"\n[{column}]\n")
            inverse = sorted(
                ((code, value) for value, code in code_maps[column].items()),
                key=lambda pair: pair[0],
            )
            for code, value in inverse:
                fh.write(f"{code:>5} : {value}\n")
        fh.write("\nNotes:\n")
        fh.write("- Matrix dtype is float16 (16-bit). Metadata codes are stored as float16 numbers in the matrix.\n")
        fh.write("- Envelope NaNs are preserved in the matrix to keep visible gaps in plots.\n")
        fh.write("- Code '0' means UNKNOWN for the metadata fields.\n")

    print(f"[OK] Saved 16-bit matrix: {matrix_path} (shape={matrix.shape}, dtype={matrix.dtype})")
    print(f"[OK] Saved key: {key_path}")
    print(f"[OK] Saved JSON maps: {codes_path}")


# ---------------------------------------------------------------------------
# Overlay plots (combined vs distance-only)
# ---------------------------------------------------------------------------


def overlay_sources(
    sources: Mapping[str, Mapping[str, str]],
    *,
    latency_sec: float,
    after_show_sec: float,
    output_dir: str,
    threshold_mult: float = 3.0,
    odor_on_s: float = 30.0,
    odor_off_s: float = 60.0,
    odor_latency_s: float = 0.0,
    overwrite: bool = False,
    non_reactive_threshold: float | None = None,
) -> None:
    frames = []
    env_cols_by_source: dict[str, list[str]] = {}
    for tag, paths in sources.items():
        df, env_cols = envelope_visuals._load_matrix(
            Path(paths["MATRIX_NPY"]).expanduser().resolve(),
            Path(paths["CODES_JSON"]).expanduser().resolve(),
        )
        df["_source"] = tag
        df["dataset_canon"] = df["dataset"].apply(_canon_dataset)
        df = df[df["trial_type"].str.lower() == "testing"].copy()
        df["fps"] = df["fps"].replace([np.inf, -np.inf], np.nan).fillna(40.0)
        frames.append(df)
        env_cols_by_source[tag] = env_cols

    if not frames:
        raise RuntimeError("No sources available for overlay plotting.")

    combined = pd.concat(frames, ignore_index=True)
    trimmed_threshold = (
        float(non_reactive_threshold)
        if non_reactive_threshold is not None
        else float(NON_REACTIVE_SPAN_PX)
    )
    if {"trimmed_global_min", "trimmed_global_max"}.issubset(combined.columns):
        temp = combined.copy()
        mask = np.isfinite(temp["trimmed_global_min"]) & np.isfinite(temp["trimmed_global_max"])
        if mask.any():
            temp.loc[mask, "global_min"] = temp.loc[mask, "trimmed_global_min"]
            temp.loc[mask, "global_max"] = temp.loc[mask, "trimmed_global_max"]
        combined["_non_reactive"] = compute_non_reactive_flags(temp, threshold=trimmed_threshold)
    else:
        combined["_non_reactive"] = compute_non_reactive_flags(combined, threshold=trimmed_threshold)
    out_dir = Path(output_dir).expanduser().resolve()

    odor_latency = max(odor_latency_s, 0.0)
    odor_on_cmd = odor_on_s
    odor_off_cmd = odor_off_s
    # PER-trace visualization uses commanded odor window (30-60 s). Latency
    # offset is reflected only in the linger tail + after-show range. v1
    # ("legacy") shifted the overlay odor markers by the latency, so reproduce
    # that under the legacy protocol (figure markers only, no CSV impact).
    if _is_legacy():
        odor_on_effective = odor_on_cmd + odor_latency
        odor_off_effective = odor_off_cmd + odor_latency
    else:
        odor_on_effective = odor_on_cmd
        odor_off_effective = odor_off_cmd
    linger = max(latency_sec, 0.0)
    x_max = odor_off_effective + linger + after_show_sec

    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 10,
        }
    )

    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    style_map = {
        tag: dict(color=palette[idx % len(palette)], label=tag)
        for idx, tag in enumerate(sources.keys())
    }

    for fly, df_fly in combined.groupby("fly"):
        mu_per_source: MutableMapping[str, list[float]] = {}
        for _, row in df_fly.iterrows():
            env = _extract_env(row, env_cols_by_source[row["_source"]])
            fps = float(row.get("fps", 40.0))
            baseline_end = min(int(round(odor_on_cmd * fps)), env.size)
            if baseline_end:
                baseline = env[:baseline_end]
                baseline = baseline[np.isfinite(baseline)]
                if baseline.size:
                    mu_per_source.setdefault(row["_source"], []).extend(baseline)

        mu_lookup = {
            source: float(np.nanmedian(values)) if values else math.nan
            for source, values in mu_per_source.items()
        }

        trials: dict[str, list[tuple[str, np.ndarray, np.ndarray, float, str, bool]]] = {}
        y_max = 0.0
        for _, row in df_fly.iterrows():
            env = _extract_env(row, env_cols_by_source[row["_source"]])
            if env.size == 0:
                continue
            fps = float(row.get("fps", 40.0))
            t_full = np.arange(env.size, dtype=float) / max(fps, 1e-9)
            mask = t_full <= x_max + 1e-9
            t = t_full[mask]
            env_visible = env[mask]
            if t.size == 0:
                continue

            baseline_end = min(int(round(odor_on_cmd * fps)), env.size)
            baseline = env[:baseline_end]
            baseline = baseline[np.isfinite(baseline)]
            sigma = _mad_sigma(baseline)
            mu = mu_lookup.get(row["_source"], math.nan)
            if not math.isfinite(mu) and baseline.size:
                mu = float(np.nanmedian(baseline))
            theta = mu + threshold_mult * sigma if math.isfinite(mu) and math.isfinite(sigma) else math.nan

            dataset_canon = row["dataset_canon"]
            odor_name = _display_odor(dataset_canon, row["trial_label"])
            is_trained = _is_trained(dataset_canon, odor_name)
            trials.setdefault(row["trial_label"], []).append(
                (row["_source"], t, env_visible, theta, odor_name, is_trained)
            )

            local_max = np.nanmax(env_visible) if np.isfinite(env_visible).any() else 0.0
            if np.isfinite(theta):
                local_max = max(local_max, theta)
            y_max = max(y_max, float(local_max))

        if not trials:
            continue

        datasets_present = df_fly["dataset_canon"].dropna().unique().tolist()
        target_dir = resolve_dataset_output_dir(out_dir, datasets_present or ("UNKNOWN",))
        out_png = target_dir / f"{fly}_overlay_envelope_by_trial_{int(after_show_sec)}s_shifted.png"
        if out_png.exists() and not overwrite:
            continue

        trial_labels = sorted(trials.keys(), key=_trial_num)
        fig, axes = plt.subplots(
            len(trial_labels),
            1,
            figsize=(10, max(3.0, len(trial_labels) * 1.6 + 1.5)),
            sharex=True,
        )
        if len(trial_labels) == 1:
            axes = [axes]

        for ax, trial_label in zip(axes, trial_labels):
            entries = trials[trial_label]
            odor_name = entries[0][4]
            is_trained = entries[0][5]
            ax.axvline(odor_on_effective, linestyle="--", linewidth=1.0, color="black")
            ax.axvline(odor_off_effective, linestyle="--", linewidth=1.0, color="black")

            transit_on_end = min(odor_on_effective, x_max)
            steady_off_end = min(odor_off_effective, x_max)
            linger_off_end = min(odor_off_effective + linger, x_max)
            if steady_off_end > transit_on_end:
                ax.axvspan(transit_on_end, steady_off_end, alpha=0.15, color="gray")
            if linger > 0 and linger_off_end > steady_off_end:
                ax.axvspan(steady_off_end, linger_off_end, alpha=0.1, color="gray")

            for source, t, env_visible, theta, *_ in entries:
                style = style_map[source]
                line = ax.plot(t, env_visible, linewidth=1.3, color=style["color"], label=style["label"])
                style["label"] = None  # only show once in legend
                if np.isfinite(theta):
                    ax.axhline(theta, linestyle=":", linewidth=1.0, color=line[0].get_color(), alpha=0.9)

            ax.set_ylim(0, y_max * 1.02 if y_max > 0 else 1.0)
            ax.set_xlim(0, x_max)
            ax.margins(x=0, y=0.02)
            ax.set_ylabel("Max RMS of Distance x Angle", fontsize=10)
            title = f"{odor_name} — {trial_label}"
            if is_trained:
                ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=2, color="tab:blue")
            else:
                ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=2)

        axes[-1].set_xlabel("Time (s)", fontsize=11)

        legend_handles = [
            plt.Line2D([0], [0], linestyle="--", linewidth=1.0, color="black", label="Odor at fly"),
            plt.Rectangle((0, 0), 1, 1, alpha=0.15, color="gray", label="Odor present"),
            plt.Line2D(
                [0],
                [0],
                linestyle=":",
                linewidth=1.0,
                color="black",
                label=r"$\theta=\mathrm{median}_{global}+k\cdot\mathrm{MAD}_{trial}$",
            ),
        ]
        for tag, style in style_map.items():
            legend_handles.insert(0, plt.Line2D([0], [0], linewidth=1.3, color=style["color"], label=tag))

        fig = plt.gcf()
        fig.legend(
            handles=legend_handles,
            loc="upper right",
            bbox_to_anchor=(0.98, 0.97),
            frameon=True,
            fontsize=9,
            title=f"Threshold: k = {threshold_mult}",
            title_fontsize=9,
        )
        fly_flagged = bool(df_fly.get("_non_reactive", pd.Series(False)).any())
        fig.suptitle(
            f"{fly} — Envelope overlay by testing trial (global median per source, MAD per trial)",
            y=0.995,
            fontsize=14,
            weight="bold",
            color="tab:red" if fly_flagged else "black",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        if should_write(out_png, overwrite):
            fig.savefig(out_png, dpi=300, bbox_inches="tight")

        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    combine_parser = subparsers.add_parser("combine", help="Merge distance/angle testing trials.")
    combine_parser.add_argument("--root", type=Path, required=True, help="Fly dataset root directory.")
    combine_parser.add_argument("--fps-default", type=float, default=40.0)
    combine_parser.add_argument("--window-sec", type=float, default=0.25)
    combine_parser.add_argument("--odor-on", type=float, default=30.0)
    combine_parser.add_argument("--odor-off", type=float, default=60.0)
    combine_parser.add_argument(
        "--odor-latency",
        type=float,
        default=0.0,
        help="Transit delay between valve command and odor at the fly (seconds).",
    )
    combine_parser.add_argument(
        "--save-trial-plots",
        action="store_true",
        help="Write per-trial PNG plots under each fly folder.",
    )

    copy_parser = subparsers.add_parser("secure-sync", help="Copy datasets then clean source directories.")
    copy_parser.add_argument("--source", action="append", required=True, help="Source directory (repeatable).")
    copy_parser.add_argument("--dest", required=True, help="Destination root directory.")
    copy_parser.add_argument(
        "--perform-cleanup",
        action="store_true",
        help="After copying, delete non-essential files from the source directories.",
    )

    wide_parser = subparsers.add_parser("wide", help="Build wide CSV of direction values.")
    wide_parser.add_argument("--root", action="append", required=True, help="Root directory (repeatable).")
    wide_parser.add_argument("--output-csv", required=True, help="Destination CSV path.")
    wide_parser.add_argument(
        "--measure-col",
        dest="measure_cols",
        action="append",
        default=None,
        help="Measurement column to extract (repeatable).",
    )
    wide_parser.add_argument(
        "--fps-fallback",
        type=float,
        default=40.0,
        help="Fallback FPS when timestamps/frames cannot infer it.",
    )
    wide_parser.add_argument(
        "--exclude-root",
        action="append",
        default=None,
        help="Root directory to exclude from aggregation (repeatable).",
    )
    wide_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Path to pipeline configuration YAML supplying distance_limits. "
            "Defaults to config/config.yaml."
        ),
    )
    wide_parser.add_argument(
        "--non-reactive-threshold",
        type=float,
        default=None,
        help="Override non-reactive span threshold (pixels) for trimmed span flagging.",
    )
    wide_parser.add_argument(
        "--use-per-trial-baseline",
        action="store_true",
        help="Use each trial's own before-period for baseline instead of fly-level mean.",
    )
    wide_parser.add_argument(
        "--threshold-std-mult", type=float, default=2.0,
        help="k in theta = location + max(k*sigma_upper, min_delta).",
    )
    wide_parser.add_argument(
        "--threshold-min-delta", type=float, default=0.0,
        help="Floor on theta's excursion above the baseline, in units of that "
             "fly's own full extension range. Calibrated optimum 5. 0 disables.",
    )
    wide_parser.add_argument(
        "--threshold-anchor-s", type=float, default=None,
        help="Anchor theta on the median of the last N seconds before odor onset "
             "instead of the whole baseline. Omit for the legacy estimator.",
    )

    matrix_parser = subparsers.add_parser("matrix", help="Convert wide CSV → float16 matrix + metadata.")
    matrix_parser.add_argument("--input-csv", required=True)
    matrix_parser.add_argument("--output-dir", required=True)

    matrices_parser = subparsers.add_parser("matrices", help="Generate reaction matrices for combined data.")
    envelope_visuals._parse_matrices_args(matrices_parser)  # reuse existing options

    envelopes_parser = subparsers.add_parser("envelopes", help="Generate per-fly envelopes for combined data.")
    envelope_visuals._parse_envelopes_args(envelopes_parser)

    overlay_parser = subparsers.add_parser("overlay", help="Overlay combined matrix vs distance-only matrix.")
    overlay_parser.add_argument(
        "--combined-matrix",
        required=True,
        help="Path to combined matrix float16 .npy file.",
    )
    overlay_parser.add_argument(
        "--combined-codes",
        required=True,
        help="Path to combined matrix code_maps.json.",
    )
    overlay_parser.add_argument(
        "--distance-matrix",
        required=True,
        help="Path to distance-only matrix float16 .npy file.",
    )
    overlay_parser.add_argument(
        "--distance-codes",
        required=True,
        help="Path to distance-only matrix code_maps.json.",
    )
    overlay_parser.add_argument("--out-dir", required=True, help="Output directory for overlay figures.")
    overlay_parser.add_argument("--latency-sec", type=float, default=0.0)
    overlay_parser.add_argument("--after-show-sec", type=float, default=30.0)
    overlay_parser.add_argument("--threshold-std-mult", type=float, default=3.0)
    overlay_parser.add_argument("--odor-on-s", type=float, default=30.0)
    overlay_parser.add_argument("--odor-off-s", type=float, default=60.0)
    overlay_parser.add_argument(
        "--odor-latency-s",
        type=float,
        default=0.0,
        help="Transit delay between valve command and odor at the fly (seconds).",
    )
    overlay_parser.add_argument("--overwrite", action="store_true", help="Rebuild plots even if the target files exist.")
    overlay_parser.add_argument(
        "--non-reactive-threshold",
        type=float,
        default=None,
        help="Override non-reactive span threshold (pixels) for overlay flagging.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "combine":
        cfg = CombineConfig(
            root=args.root.expanduser().resolve(),
            fps_default=args.fps_default,
            window_sec=args.window_sec,
            odor_on_s=args.odor_on,
            odor_off_s=args.odor_off,
            odor_latency_s=args.odor_latency,
            save_trial_plots=args.save_trial_plots,
        )
        combine_distance_angle(cfg)
        return

    if args.command == "secure-sync":
        secure_copy_and_cleanup(args.source, args.dest, perform_cleanup=args.perform_cleanup)
        return

    if args.command == "wide":
        measure_cols = args.measure_cols or ["envelope_of_rms"]
        build_wide_csv(
            args.root,
            args.output_csv,
            measure_cols=measure_cols,
            fps_fallback=args.fps_fallback,
            exclude_roots=args.exclude_root,
            config_path=args.config,
            non_reactive_threshold=args.non_reactive_threshold,
            use_per_trial_baseline=args.use_per_trial_baseline,
            threshold_rule=ThresholdRule(
                std_mult=args.threshold_std_mult,
                min_delta=args.threshold_min_delta,
                anchor_s=args.threshold_anchor_s,
            ),
        )
        return

    if args.command == "matrix":
        wide_to_matrix(args.input_csv, args.output_dir)
        return

    if args.command == "matrices":
        trial_order = args.trial_order or ("observed", "trained-first")
        cfg = MatrixPlotConfig(
            matrix_npy=args.matrix_npy,
            codes_json=args.codes_json,
            out_dir=args.out_dir,
            latency_sec=args.latency_sec,
            fps_default=args.fps_default,
            before_sec=args.before_sec,
            during_sec=args.during_sec,
            after_window_sec=args.after_window_sec,
            threshold_std_mult=args.threshold_std_mult,
            min_samples_over=args.min_samples_over,
            row_gap=args.row_gap,
            height_per_gap_in=args.height_per_gap_in,
            bottom_shift_in=args.bottom_shift_in,
            trial_orders=trial_order,
            include_hexanol=not args.exclude_hexanol,
            overwrite=args.overwrite,
        )
        generate_reaction_matrices(cfg)
        return

    if args.command == "envelopes":
        cfg = EnvelopePlotConfig(
            matrix_npy=args.matrix_npy,
            codes_json=args.codes_json,
            out_dir=args.out_dir,
            latency_sec=args.latency_sec,
            fps_default=args.fps_default,
            odor_on_s=args.odor_on_s,
            odor_off_s=args.odor_off_s,
            odor_latency_s=args.odor_latency_s,
            after_show_sec=args.after_show_sec,
            threshold_std_mult=args.threshold_std_mult,
            trial_type=args.trial_type,
            overwrite=args.overwrite,
        )
        generate_envelope_plots(cfg)
        return

    if args.command == "overlay":
        overlay_sources(
            {
                "RMS × Angle": {
                    "MATRIX_NPY": args.combined_matrix,
                    "CODES_JSON": args.combined_codes,
                },
                "RMS": {
                    "MATRIX_NPY": args.distance_matrix,
                    "CODES_JSON": args.distance_codes,
                },
            },
            latency_sec=args.latency_sec,
            after_show_sec=args.after_show_sec,
            output_dir=args.out_dir,
            threshold_mult=args.threshold_std_mult,
            odor_on_s=args.odor_on_s,
            odor_off_s=args.odor_off_s,
            odor_latency_s=args.odor_latency_s,
            overwrite=args.overwrite,
            non_reactive_threshold=args.non_reactive_threshold,
        )
        return

    parser.error(f"Unknown command: {args.command!r}")


if __name__ == "__main__":  # pragma: no cover
    main()
