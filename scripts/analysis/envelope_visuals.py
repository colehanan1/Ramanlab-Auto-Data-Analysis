"""Visualisation utilities for Hilbert envelope outputs.

This script extends the notebook-style plotting snippets shared by the lab
into efficient, configurable CLI commands.  It can generate reaction matrix
figures (with optional alternate trial ordering) and produce per-fly envelope
plots using the float16 matrix emitted by :mod:`scripts.analysis.envelope_exports`.

Usage examples::

    # Build both matrix variants (testing order + trained-first)
    python scripts/analysis/envelope_visuals.py matrices \
        --matrix-npy /path/to/envelope_matrix_float16.npy \
        --codes-json /path/to/code_maps.json \
        --latency-sec 2.75

    # Produce envelope traces for every fly, grouped by odor
    python scripts/analysis/envelope_visuals.py envelopes \
        --matrix-npy /path/to/envelope_matrix_float16.npy \
        --codes-json /path/to/code_maps.json \
        --latency-sec 2.75

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec, transforms
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MultipleLocator

# Time-axis tick spacing (seconds) for all PER-over-time trace panels.
PER_TIME_TICK_STEP_S = 15.0

from fbpipe.odor_constants import (
    ODOR_CANON,
    DATASET_ALIAS,
    DISPLAY_LABEL,
    ODOR_ORDER,
    TESTING_DATASET_ALIAS,
    auto_display_label as _auto_display_label,
    canon_dataset as _canon_dataset,
    odor_dataset_key as _odor_dataset_key,
    resolve_dataset_label,
    resolve_testing_alias,
)
from fbpipe.plot_style import apply_lab_style
from fbpipe.utils.tables import read_table
from scripts.analysis import odor_bar_palette
from scripts.analysis import phase_terms
from scripts.analysis.per_axis_labels import PERCENT_Y_LABEL

apply_lab_style()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protocol selector – set once at pipeline start via set_protocol()
# ---------------------------------------------------------------------------
_ACTIVE_PROTOCOL: str = "legacy"


def set_protocol(protocol: str) -> None:
    """Set the active experiment protocol ('legacy' or 'v2')."""
    global _ACTIVE_PROTOCOL
    _ACTIVE_PROTOCOL = protocol


def get_protocol() -> str:
    """Return the active experiment protocol."""
    return _ACTIVE_PROTOCOL


# ---------------------------------------------------------------------------
# Per-dataset light-only annotation overrides
# ---------------------------------------------------------------------------
# Pipeline driver populates this at startup from DatasetOverride.light_only
# blocks. Values are (light_start_s, light_end_s) windows. When a trial's
# dataset_canon matches a key here, the per-trial plotting code suppresses the
# odor span and dashed odor-on/off markers and draws a single light-on span
# instead.
_DATASET_LIGHT_WINDOWS: dict[str, tuple[float, float]] = {}


def set_dataset_light_windows(windows: dict[str, tuple[float, float]]) -> None:
    """Register light-only datasets and their (start_s, end_s) windows."""
    _DATASET_LIGHT_WINDOWS.clear()
    _DATASET_LIGHT_WINDOWS.update(windows)


def _dataset_light_window(dataset_canon: str) -> tuple[float, float] | None:
    return _DATASET_LIGHT_WINDOWS.get(dataset_canon)


# ---------------------------------------------------------------------------
# Per-trial model-score annotations
# ---------------------------------------------------------------------------
# Pipeline driver populates this from reaction_prediction.output_csv after
# the model has run. Keys are (dataset, fly, fly_number_str, trial_label).
# Values are the ordinal score (e.g. -1..5). Per-axis plotting code draws the
# score in the upper-right corner of each trial subplot when present.
_MODEL_SCORES: dict[tuple[str, str, str, str], int] = {}


def set_model_scores(scores: dict[tuple[str, str, str, str], int]) -> None:
    """Register per-trial model scores keyed by (dataset, fly, fly_number, trial_label).

    The predictions CSV carries dataset FOLDER names but the trace plots look
    scores up by canonical name, and the two differ for some cohorts
    ("3Oct-Training-24-0.1" -> "3OCT-Training-24-0.1"). Register the canonical
    spelling alongside the one supplied so either resolves; an explicitly
    supplied key always wins over an alias.
    """
    _MODEL_SCORES.clear()
    _MODEL_SCORES.update(scores)
    for (dataset, fly, fly_number, trial_label), score in scores.items():
        canon_key = (_canon_dataset(str(dataset)), str(fly), str(fly_number), str(trial_label))
        if canon_key not in scores:
            _MODEL_SCORES.setdefault(canon_key, score)


#: Where odor-pair trials' rig per-frame logs live (odor 2's valve window).
_PAIR_DATA_ROOTS = (
    Path("/home/ramanlab/Documents/cole/Data/flys_New"),
    Path("/securedstorage/DATAsec/cole/Data-secured-New"),
)
_ODOR2_WINDOW_CACHE: dict = {}


def _odor2_window(dataset_canon: str, fly: str, trial_label: str, fps: float):
    """Odor 2's valve window (s, same clock as the trace) of an IAA odor-pair
    trial (``..._<odor1>_then_<odor2>``), read from its rig per-frame log; None
    for any other trial or when the log is not found."""
    if "_then_" not in str(trial_label).lower():
        return None
    key = (str(dataset_canon), str(fly), str(trial_label))
    if key not in _ODOR2_WINDOW_CACHE:
        from fbpipe.utils import odor_pairs
        row = pd.Series({"dataset": str(dataset_canon), "fly": str(fly), "trial_label": str(trial_label)})
        path = odor_pairs.find_frames_csv(row, [r / str(dataset_canon) for r in _PAIR_DATA_ROOTS])
        _ODOR2_WINDOW_CACHE[key] = (None if path is None
                                    else odor_pairs.second_odor_window_s(path, float(fps)))
    return _ODOR2_WINDOW_CACHE[key]


def _score_text(
    dataset_canon: str, fly: str, fly_number_label: str, trial_label: str
) -> str | None:
    """Score annotation for one panel. An IAA odor-pair trial
    (``..._<odor1>_then_<odor2>``) is scored per odor by predict_reactions: the
    label carries odor 1's score, ``<label>__odor2`` odor 2's (fbpipe.utils.odor_pairs)."""
    s1 = _lookup_model_score(dataset_canon, fly, fly_number_label, trial_label)
    if "_then_" in str(trial_label).lower():
        s2 = _lookup_model_score(dataset_canon, fly, fly_number_label, f"{trial_label}__odor2")
        if s1 is None and s2 is None:
            return None
        show = lambda v: "–" if v is None else v  # noqa: E731
        return f"Odor 1: {show(s1)}   Odor 2: {show(s2)}"
    return None if s1 is None else f"Score: {s1}"


def _lookup_model_score(
    dataset_canon: str, fly: str, fly_number_label: str, trial_label: str
) -> int | None:
    """Return the registered score for a trial, or None if missing."""
    key = (str(dataset_canon), str(fly), str(fly_number_label), str(trial_label))
    return _MODEL_SCORES.get(key)


# ---------------------------------------------------------------------------
# Per-trial light-stimulus check annotations
# ---------------------------------------------------------------------------
# Pipeline driver populates this from the ``check_light_stimulus`` QC CSV
# (``logs/light_stimulus_flags.csv``). Keys are (dataset, batch_dir_name,
# phase, trial_number) — the batch dir name equals the wide table's ``fly``
# column, and phase/number come from the rig-side trial dir name, which is
# also the leading token of every ``trial_label`` (so RandomPanel's
# ``trial_type`` override doesn't break the join). Values are
# ``fraction_on_in_window``: the fraction of the sensor-commanded light window
# during which the LED was physically detected on. A key exists only for
# trials where light was commanded, so presence alone means "light was sent".
_LIGHT_CHECKS: dict[tuple[str, str, str, int], float] = {}

# Display rule requested for the trace figures: >= 95% of the commanded window
# counts as the light having worked in full; anything lower shows the measured
# percentage. (The QC step's own pass/fail threshold is independent.)
LIGHT_CHECK_FULL_FRACTION = 0.95
# Icon + label + number carry the meaning; color is redundant reinforcement,
# picked dark enough to read on the white figure surface.
LIGHT_CHECK_PASS_COLOR = "#006300"
LIGHT_CHECK_WARN_COLOR = "#d03b3b"

_LIGHT_TRIAL_LABEL_RE = re.compile(r"^(pretest|training|testing)_(\d+)", re.IGNORECASE)


def set_light_check_fractions(
    fractions: dict[tuple[str, str, str, int], float]
) -> None:
    """Register light-check fractions keyed by (dataset, fly, phase, trial_num).

    Like ``set_model_scores``, the QC CSV carries dataset FOLDER names while
    the trace plots look up by canonical name ("3Oct-…" -> "3OCT-…"), so the
    canonical spelling is registered as an alias; an explicit key always wins.
    """
    _LIGHT_CHECKS.clear()
    _LIGHT_CHECKS.update(fractions)
    for (dataset, fly, phase, trial_num), fraction in fractions.items():
        canon_key = (_canon_dataset(str(dataset)), str(fly), str(phase), int(trial_num))
        if canon_key not in fractions:
            _LIGHT_CHECKS.setdefault(canon_key, fraction)


def load_light_check_fractions(
    csv_path: Path | str,
) -> dict[tuple[str, str, str, int], float]:
    """Read the ``check_light_stimulus`` QC CSV into an annotation mapping.

    Only ``status == "checked"`` rows with a finite ``fraction_on_in_window``
    are kept (``no_video``/``unreadable_video`` rows carry no verdict). The
    ``batch`` column holds the batch directory PATH; its basename is what the
    wide table stores in ``fly``.
    """
    path = Path(csv_path).expanduser()
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(
            path,
            usecols=[
                "dataset",
                "batch",
                "trial_type",
                "trial_index",
                "status",
                "fraction_on_in_window",
            ],
        )
    except Exception as exc:  # noqa: BLE001 — defensive load, annotation is optional
        logger.warning("Failed to read light-check CSV %s: %s", path, exc)
        return {}

    fractions: dict[tuple[str, str, str, int], float] = {}
    for row in df.itertuples(index=False):
        if str(row.status).strip().lower() != "checked":
            continue
        try:
            fraction = float(row.fraction_on_in_window)
            trial_num = int(row.trial_index)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fraction):
            continue
        key = (
            str(row.dataset),
            Path(str(row.batch)).name,
            str(row.trial_type).strip().lower(),
            trial_num,
        )
        fractions[key] = fraction
    return fractions


def _lookup_light_check(
    dataset_canon: str, fly: str, trial_label: str
) -> float | None:
    """Return the light-check fraction for a trial subplot, or None if unchecked."""
    match = _LIGHT_TRIAL_LABEL_RE.match(str(trial_label).strip())
    if match is None:
        return None
    key = (str(dataset_canon), str(fly), match.group(1).lower(), int(match.group(2)))
    return _LIGHT_CHECKS.get(key)


def _light_check_annotation(fraction: float) -> tuple[str, str]:
    """Map a light-check fraction to its (text, color) panel annotation.

    The percentage is floored so a fraction just under the threshold can never
    display as "95%" next to the warn color.
    """
    if fraction >= LIGHT_CHECK_FULL_FRACTION:
        return r"$\checkmark$ Light: full", LIGHT_CHECK_PASS_COLOR
    pct = math.floor(max(float(fraction), 0.0) * 100.0)
    return f"! Light: {pct:d}%", LIGHT_CHECK_WARN_COLOR


# ---------------------------------------------------------------------------
# Per-dataset odor-label remap
# ---------------------------------------------------------------------------
# Pipeline driver populates this from DatasetOverride.odor_remap. Keys are
# canonical dataset names; values map a display odor name (e.g. "Citral")
# to a substitute label (e.g. "Sour Dough Yeast (25%)"). Used when the rig
# configuration delivered a different liquid than the trial-label suffix
# claims. ``apply_dataset_odor_remap`` is called at the end of every
# display-odor resolution path so figures, reaction matrices, and score
# summaries show the substitute label for that dataset only.
_DATASET_ODOR_REMAP: dict[str, dict[str, str]] = {}


def set_dataset_odor_remap(remap: dict[str, dict[str, str]]) -> None:
    """Register per-dataset odor display-label substitutions.

    Config keys are dataset *folder* names, but every call site looks the remap
    up by canonical name, and the two differ for some datasets (config
    "3Oct-Training-24-0.1" -> canon "3OCT-Training-24-0.1"). Register both
    spellings so the lookup hits either way; an explicit key always wins over
    an alias so two folders canonicalising alike cannot clobber each other.
    """
    _DATASET_ODOR_REMAP.clear()
    _DATASET_ODOR_REMAP.update(
        {str(ds): dict(mapping) for ds, mapping in remap.items() if mapping}
    )
    for ds, mapping in remap.items():
        if not mapping:
            continue
        canon = _canon_dataset(str(ds))
        _DATASET_ODOR_REMAP.setdefault(canon, dict(mapping))


def apply_dataset_odor_remap(dataset_canon: object, odor_name: object) -> str:
    """Return ``odor_name`` mapped through the per-dataset remap, if any."""
    name = "" if odor_name is None else str(odor_name)
    mapping = _DATASET_ODOR_REMAP.get(str(dataset_canon))
    if not mapping:
        return name
    return mapping.get(name, name)


# ODOR_CANON, DISPLAY_LABEL, ODOR_ORDER, TESTING_DATASET_ALIAS, DATASET_ALIAS,
# _canon_dataset, _odor_dataset_key, resolve_dataset_label are imported from
# fbpipe.odor_constants (single source of truth).

REACTION_RATE_ODOR_ORDER = [
    "3-Octanol",
    "Apple Cider Vinegar",
    "Benzaldehyde",
    "Citral",
    "Ethyl Butyrate",
    "Hexanol",
    "Linalool",
]
REACTION_RATE_ODOR_INDEX = {
    label.casefold(): idx for idx, label in enumerate(REACTION_RATE_ODOR_ORDER)
}

TRAINED_FIRST_ORDER = (2, 4, 5, 1, 3, 6, 7, 8, 9)
HEXANOL_LABEL = "Hexanol"

PRIMARY_ODOR_LABEL = {
    "EB-Control": "Ethyl Butyrate",
    "Hex-Control": HEXANOL_LABEL,
    "Hex-Control-24": HEXANOL_LABEL,
    "Hex-Control-24-2": HEXANOL_LABEL,
    "Hex-Control-24-02": HEXANOL_LABEL,
    "Hex-Control-24-002": HEXANOL_LABEL,
    "Hex-Control-24-0002": HEXANOL_LABEL,
    "Hex-Control-24-0.005": HEXANOL_LABEL,
    "Hex-Control-24-0.01": HEXANOL_LABEL,
    "Hex-Control-24-0.1": HEXANOL_LABEL,
    "Hex-Control-36": HEXANOL_LABEL,
    "Benz-Control": "Benzaldehyde",
    "Benz-Control-24-2": "Benzaldehyde",
    "Benz-Control-24-02": "Benzaldehyde",
    # v2 datasets
    "Cit-Control": "Citral",
    "Lin-Control": "Linalool",
    "ACV-Control": "Apple Cider Vinegar",
    "3OCT-Control": "3-Octanol",
    "3OCT-Control-24-2": "3-Octanol",
}

TRAINING_ODOR_SCHEDULE_ACV = {
    1: "Apple Cider Vinegar",
    2: "Apple Cider Vinegar",
    3: "Apple Cider Vinegar",
    4: "Apple Cider Vinegar",
    5: HEXANOL_LABEL,
    6: "Apple Cider Vinegar",
    7: HEXANOL_LABEL,
    8: "Apple Cider Vinegar",
}

TRAINING_ODOR_SCHEDULE = {
    1: "Benzaldehyde",
    2: "Benzaldehyde",
    3: "Benzaldehyde",
    4: "Benzaldehyde",
    5: HEXANOL_LABEL,
    6: "Benzaldehyde",
    7: HEXANOL_LABEL,
    8: "Benzaldehyde",
}

TRAINING_ODOR_SCHEDULE_AIR = {
    1: "AIR",
    2: "AIR",
    3: "AIR",
    4: "AIR",
    5: HEXANOL_LABEL,
    6: "AIR",
    7: HEXANOL_LABEL,
    8: "AIR",
}

TRAINING_ODOR_SCHEDULE_EB = {
    1: "Ethyl Butyrate",
    2: "Ethyl Butyrate",
    3: "Ethyl Butyrate",
    4: "Ethyl Butyrate",
    5: HEXANOL_LABEL,
    6: "Ethyl Butyrate",
    7: HEXANOL_LABEL,
    8: "Ethyl Butyrate",
}

TRAINING_ODOR_SCHEDULE_EB_6TRAINING = {
    1: "Ethyl Butyrate",
    2: "Ethyl Butyrate",
    3: "Ethyl Butyrate",
    4: "Ethyl Butyrate",
    5: "Ethyl Butyrate",
    6: "Ethyl Butyrate",
}

TRAINING_ODOR_SCHEDULE_HEX = {
    1: HEXANOL_LABEL,
    2: HEXANOL_LABEL,
    3: HEXANOL_LABEL,
    4: HEXANOL_LABEL,
    5: "Apple Cider Vinegar",
    6: HEXANOL_LABEL,
    7: "Apple Cider Vinegar",
    8: HEXANOL_LABEL,
}

TRAINING_ODOR_SCHEDULE_3OCT = {
    1: "3-Octanol",
    2: "3-Octanol",
    3: "3-Octanol",
    4: "3-Octanol",
    5: HEXANOL_LABEL,
    6: "3-Octanol",
    7: HEXANOL_LABEL,
    8: "3-Octanol",
}

NON_REACTIVE_SPAN_PX = 7.5
TRAINING_EXTENDED_ODOR_TRIALS = frozenset({4, 6, 8})
TRAINING_EXTENDED_ODOR_OFF_S = 65.0
TRAINING_DISCRIMINATE_ODOR_TRIALS = frozenset({5, 7})
LIGHT_START_EARLY_TRIALS = frozenset({1, 2, 3})
LIGHT_START_LATE_TRIALS = frozenset({4, 6, 8})
LIGHT_START_EARLY_S = 35.0
LIGHT_START_LATE_S = 40.0
ODOR_PLUS_LIGHT_COLOR = "#9e9e9e"
ODOR_PLUS_LIGHT_ALPHA = 0.20
ODOR_PLUS_LIGHT_LINGER_ALPHA = 0.12
DISCRIMINATE_ODOR_COLOR = "#4d4d4d"
DISCRIMINATE_ODOR_ALPHA = 0.28
DISCRIMINATE_ODOR_LINGER_ALPHA = 0.18
DISCRIMINATE_ODOR_LABEL = "Discriminate odor"
ODOR_PLUS_LIGHT_LABEL = "Odor"


# ---------------------------------------------------------------------------
# Utility helpers


canonical_dataset = _canon_dataset


def _safe_dirname(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "export"


def resolve_dataset_output_dir(base: Path, values: Sequence[str] | str) -> Path:
    """
    Return the output directory for the provided dataset identifiers.

    Creates separate folders for each unique dataset to avoid mixing results:
    - Hex-Training → "Hex-Training" folder
    - Hex-Control → "Hex-Control" folder
    - EB-Training → "EB-Training" folder
    - EB-Control → "EB-Control" folder
    - etc.
    """
    if isinstance(values, str):
        candidates = {_canon_dataset(values)} if values else set()
    else:
        candidates = {_canon_dataset(val) for val in values if isinstance(val, str) and val}

    candidates = {val for val in candidates if val}
    if not candidates:
        return base / "UNKNOWN"

    if len(candidates) == 1:
        # Single dataset: use the canonical name directly (preserves Hex-Training, Hex-Control, etc.)
        dataset_name = next(iter(candidates))
        return base / _safe_dirname(dataset_name)

    # Multiple datasets: create combined folder name
    sorted_names = sorted(candidates)
    combined_name = "_".join(sorted_names)
    return base / _safe_dirname(combined_name)


def should_write(path: Path, overwrite: bool) -> bool:
    """Return ``True`` if *path* should be written, honouring overwrite policy."""

    lower_path = str(path).lower()
    reaction_artifact = "reaction_matrix" in lower_path or "reaction_prediction" in lower_path

    if path.exists():
        if reaction_artifact:
            return True
        if not overwrite:
            return False
    elif path.parent is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        return True

    path.parent.mkdir(parents=True, exist_ok=True)
    return True


def should_skip_frozen_figure(
    cfg: Any,
    datasets: Iterable[str],
    *,
    thawed: Iterable[str] = (),
    thaw_all: bool = False,
) -> bool:
    """True when EVERY dataset contributing to a figure is frozen for figures.

    Deliberately NOT "any contributor is frozen". A figure drawn from a frozen
    Control and a live Training must still redraw, or adding flies to Training
    would silently fail to appear in it.

    An empty or unknown contributor set counts as LIVE. Note all([]) is True, so
    an empty set would otherwise skip every such figure -- an empty set means
    "we do not know", not "all frozen".
    """
    from fbpipe.freeze import freeze_flags

    names = [str(d) for d in (datasets or []) if str(d).strip()]
    if not names:
        return False
    for name in names:
        _, freeze_figures = freeze_flags(cfg, name, thawed=thawed, thaw_all=thaw_all)
        if not freeze_figures:
            return False
    return True


def _trial_num(label: str) -> int:
    match = re.search(r"(\d+)", str(label))
    return int(match.group(1)) if match else -1


def _trial_odor_window_seconds(
    *,
    trial_label: str,
    trial_type: str,
    odor_on_s: float,
    odor_off_s: float,
    odor_latency_s: float,
) -> tuple[float, float]:
    """Return commanded odor on/off times (seconds) for one trial.

    Latency is NOT applied to visualization markers — per-fly PER traces
    show the commanded window (30–60 s by default). The model's reaction
    detection still applies latency to the end of the window separately.
    """

    on_cmd = float(odor_on_s)
    off_cmd = float(odor_off_s)
    # v2 protocol: all trials use standard 30s odor, no extended trials
    if _ACTIVE_PROTOCOL == "legacy":
        if trial_type == "training" and _trial_num(trial_label) in TRAINING_EXTENDED_ODOR_TRIALS:
            off_cmd = TRAINING_EXTENDED_ODOR_OFF_S

    off_cmd = max(off_cmd, on_cmd)
    return on_cmd, off_cmd


def _trial_light_start_seconds(*, trial_label: str, trial_type: str) -> float | None:
    """Return light pulsing start time (seconds) for training trials."""

    if trial_type != "training":
        return None
    # v2 protocol: no variable light start times (light schedule is in config)
    if _ACTIVE_PROTOCOL == "v2":
        return None
    trial_num = _trial_num(trial_label)
    if trial_num in LIGHT_START_EARLY_TRIALS:
        return LIGHT_START_EARLY_S
    if trial_num in LIGHT_START_LATE_TRIALS:
        return LIGHT_START_LATE_S
    return None


def _is_discriminate_odor_trial(*, trial_label: str, trial_type: str) -> bool:
    """Return True for training trials using the discriminate-only odor condition."""

    # v2 protocol: no discriminate odor trials (all 6 training trials are same odor)
    if _ACTIVE_PROTOCOL == "v2":
        return False
    if trial_type != "training":
        return False
    return _trial_num(trial_label) in TRAINING_DISCRIMINATE_ODOR_TRIALS


def _odor_key(name: object) -> str:
    """Case-, space- and punctuation-free odor key: ``"Isoamyl Acetate"`` and
    the pins-file label ``"isoamylacetate-1"`` both start with ``isoamylacetate``.

    The rigs spell 3-Octanol ``"3-octonol"``; folded to ``octanol`` here, or a
    3Oct cohort's trained odor (``"3-Octanol"``) never matches its own trials
    and its two post-test exposures pool into one bar/column."""
    return re.sub(r"[^a-z0-9]", "", str(name).casefold()).replace("octonol", "octanol")


def is_trained_odor(odor: object, trained: str) -> bool:
    """Is ``odor`` (a display name, a pins-file label, or either plus a trailing
    presentation number) the trained odor ``trained`` (``_trained_label``)?

    startswith, not == : a per-dataset odor_remap may append text to the trained
    odor's display name ("Ethyl Butyrate" -> "Ethyl Butyrate (1%)"), and a
    pins-file label drops the space and adds the concentration ("Isoamyl
    Acetate" -> "isoamylacetate-1"). Exact equality then silently fails, the
    odor is never numbered, and its presentations merge into one bar/column.
    """
    key = _odor_key(trained)
    return bool(key) and _odor_key(odor).startswith(key)


_ORDINALS = {1: "1st", 2: "2nd", 3: "3rd"}


def presentation_tick_label(odor: object, is_trained: bool) -> str:
    """``"<odor> 2"`` (the trained odor's 2nd presentation) -> ``"<odor> (2nd)"``."""
    m = re.match(r"^(.*\S)\s+(\d+)$", str(odor))
    if not (is_trained and m):
        return str(odor)
    n = int(m.group(2))
    return f"{m.group(1)} ({_ORDINALS.get(n, f'{n}th')})"


def number_repeated_trained_panels(names: Sequence[str], trained: Sequence[bool]) -> list[str]:
    """Per-fly panel titles, in trial order: a trained odor presented more than
    once reads ``"<odor> (1st)"``, ``"<odor> (2nd)"``... so the exposures can be
    told apart (3Oct Odor30s10sP: the 1st is shuffled in, the 2nd is last).
    Everything else keeps its name."""
    names = [str(n) for n in names]
    totals: dict[str, int] = {}
    for n, t in zip(names, trained):
        if t:
            totals[n] = totals.get(n, 0) + 1
    seen: dict[str, int] = {}
    out = []
    for n, t in zip(names, trained):
        if t and totals.get(n, 0) > 1:
            seen[n] = seen.get(n, 0) + 1
            out.append(presentation_tick_label(f"{n} {seen[n]}", True))
        else:
            out.append(n)
    return out


def _trained_label(dataset_canon: str) -> str:
    dataset_key = _odor_dataset_key(dataset_canon)
    result = PRIMARY_ODOR_LABEL.get(dataset_key)
    if result:
        return result
    # Auto-derive: "EB-Control-24-0.1" → base odor "EB" → display "Ethyl Butyrate"
    # "Sensitivity" is the pre-test protocol's arm name. Without it every
    # *-Sensitivity-* cohort fell through to the dataset NAME, so no CS+ odor
    # could be identified: no tick was bolded and the trained-odor figures
    # silently did not render.
    # The optional middle token is the rig's ``experiment.cohort`` infix
    # ("IAA-Odor10s-Training-24-1", "Hex-HexTest-Training-32-1"); without it
    # those cohorts fell through to the dataset name the same way.
    # "CalebManual" is the arm token of Caleb's manual-odor cohorts
    # ("3Oct-CalebManual"); without it the 3-Oct cohort's two post-tests pooled.
    m = re.match(
        r"^([A-Za-z0-9]+)[-_](?:[A-Za-z0-9]+[-_])?(?:Training|Control|Sensitivity|CalebManual)",
        dataset_canon,
        re.IGNORECASE,
    )
    if m:
        base = m.group(1)
        label = _display_label_ci(base)
        if label != base:
            return label
        # _display_label_ci carries the rig spellings, not the short dataset
        # prefixes: "Hex" and "3Oct" are not in it, so they used to fall
        # through. _BASE_ODORS does know them — reached here via a synthetic
        # "-Control" name so the shared _DATASET_FOLDER_RE (training|control
        # only, and also driving train<->control pairing) stays untouched.
        alias = _auto_display_label(f"{base}-Control")
        if alias:
            return alias
    # Same auto-derive against odor_constants._BASE_ODORS, which knows base
    # tokens _DISPLAY_LABEL_LOWER does not ("3oct" — that table only carries the
    # rig spelling "3-octonol"). Without this, "3OCT-Training-24-0.1" fell
    # through to the dataset NAME, so nothing matched the trained odor: its two
    # presentations pooled into one reaction-rate bar and no odor was bolded.
    auto = _auto_display_label(dataset_key)
    if auto:
        return auto
    return DISPLAY_LABEL.get(dataset_key, dataset_key)


# Case-insensitive display label lookup — includes bare odor names from recording filenames
_DISPLAY_LABEL_LOWER = {k.lower(): v for k, v in DISPLAY_LABEL.items()}
# Add bare odor names used in Pi recording filenames (from expand_config._PIN_DISPLAY)
_DISPLAY_LABEL_LOWER.update({
    "hexanol": "Hexanol",
    "benzaldehyde": "Benzaldehyde",
    "ethylbutyrate": "Ethyl Butyrate",
    "acv": "Apple Cider Vinegar",
    "3-octonol": "3-Octanol",
    "citral": "Citral",
    "linalool": "Linalool",
    "lightonly": "Optogenetic Light Control",
    # P = paraffin oil, the master valve alone (2026-11-04): the rig label
    # "ParaffinOil" and the dataset prefix "Paraffin-Sensitivity-*" must name the
    # same odor, or that cohort's sensitized odor never matches its trials.
    "paraffinoil": "Paraffin Oil",
    "paraffin": "Paraffin Oil",
})


def _display_label_ci(key: str) -> str:
    """Case-insensitive DISPLAY_LABEL lookup."""
    lower = key.lower()
    label = _DISPLAY_LABEL_LOWER.get(lower)
    if label is not None:
        return label
    # Fall back through ODOR_CANON, which knows rig spellings the display table
    # is not keyed by ("isoamylacetate" -> "IAA" -> "Isoamyl Acetate"). Reached
    # only when the token had no label at all, so no existing label can move.
    # Without it the IAA odor rendered as the raw token and therefore never
    # matched _trained_label("IAA-Sensitivity-24-1"), so that cohort's CS+
    # figures silently did not render.
    canon = ODOR_CANON.get(lower)
    if canon is not None:
        resolved = DISPLAY_LABEL.get(canon)
        if resolved:
            return resolved
    return key


def _display_odor_v2(dataset_canon: str, trial_label: str) -> str:
    """V2 protocol: extract odor name from trial label suffix or fall back to dataset label."""
    label_str = str(trial_label)
    # Try to extract odor suffix from label like "testing_2_Hexanol" or "training_1_ACV"
    match = re.match(r"(?:pretest|testing|training)_\d+_(.+)", label_str, re.IGNORECASE)
    if match:
        odor_suffix = match.group(1)
        if odor_suffix.lower() == "lightonly":
            return "Optogenetic Light Control"
        # Map through DISPLAY_LABEL (case-insensitive) for consistency
        return _display_label_ci(odor_suffix)

    # No suffix: for training trials, return the trained odor
    dataset_key = _odor_dataset_key(dataset_canon)
    label_lower = label_str.lower()
    if "training" in label_lower:
        return DISPLAY_LABEL.get(dataset_key, dataset_key)

    # testing_9 without suffix → Optogenetic Light Control
    number = _trial_num(label_str)
    if number == 9 and "testing" in label_lower:
        return "Optogenetic Light Control"

    return DISPLAY_LABEL.get(dataset_key, dataset_key)


def _display_odor(dataset_canon: str, trial_label: str) -> str:
    if _ACTIVE_PROTOCOL == "v2":
        return apply_dataset_odor_remap(
            dataset_canon, _display_odor_v2(dataset_canon, trial_label)
        )
    dataset_key = _odor_dataset_key(dataset_canon)
    number = _trial_num(trial_label)
    label_lower = str(trial_label).lower()

    if "training" in label_lower:
        # Select the appropriate training schedule based on dataset
        if dataset_key == "AIR-Training":
            odor_name = TRAINING_ODOR_SCHEDULE_AIR.get(number)
            if odor_name:
                return odor_name
        elif dataset_key in ("3OCT-Training", "3OCT-Training-24-2", "3OCT-Control-24-2"):
            odor_name = TRAINING_ODOR_SCHEDULE_3OCT.get(number)
            if odor_name:
                return odor_name
        elif dataset_key in ("EB-Training", "EB-Control"):
            odor_name = TRAINING_ODOR_SCHEDULE_EB.get(number)
            if odor_name:
                return odor_name
        elif dataset_key == "EB-Training(No-Operant)":
            odor_name = TRAINING_ODOR_SCHEDULE_EB_6TRAINING.get(number)
            if odor_name:
                return odor_name
        elif dataset_key in (
            "Hex-Training",
            "Hex-Training-24",
            "Hex-Training-24-2",
            "Hex-Training-24-02",
            "Hex-Training-36",
            "Hex-Control",
            "Hex-Control-24",
            "Hex-Control-24-2",
            "Hex-Control-24-02",
            "Hex-Control-24-002",
            "Hex-Control-24-0002",
            "Hex-Control-24-0.005",
            "Hex-Control-24-0.01",
            "Hex-Control-24-0.1",
            "Hex-Control-36",
            "Hex-Training-24-002",
            "Hex-Training-24-0002",
            "Hex-Training-24-0.005",
            "Hex-Training-24-0.01",
            "Hex-Training-24-0.1",
        ):
            odor_name = TRAINING_ODOR_SCHEDULE_HEX.get(number)
            if odor_name:
                return odor_name
        elif dataset_key in ("ACV-Training", "ACV"):
            odor_name = TRAINING_ODOR_SCHEDULE_ACV.get(number)
            if odor_name:
                return odor_name
        else:
            odor_name = TRAINING_ODOR_SCHEDULE.get(number)
            if odor_name:
                return odor_name
        return DISPLAY_LABEL.get(dataset_key, dataset_key)

    # Handle AIR-Training testing trials
    if dataset_key == "AIR-Training":
        if number in (1, 3):
            return HEXANOL_LABEL
        if number in (2, 4, 5):
            return "AIR"
        if number == 6:
            return "Apple Cider Vinegar"
        if number == 7:
            return "Ethyl Butyrate"
        if number == 8:
            return "Benzaldehyde"
        if number == 9:
            return "Citral"
        if number == 10:
            return "3-Octanol"

    # Handle 3OCT-Training testing trials
    if dataset_key in ("3OCT-Training", "3OCT-Training-24-2", "3OCT-Control-24-2"):
        if number in (1, 3):
            return HEXANOL_LABEL
        if number in (2, 4, 5):
            return "3-Octanol"
        if number == 6:
            return "Apple Cider Vinegar"
        if number == 7:
            return "Ethyl Butyrate"
        if number == 8:
            return "Benzaldehyde"
        if number == 9:
            return "Citral"
        if number == 10:
            return "Linalool"

    dataset_for_testing = resolve_testing_alias(dataset_key)

    if dataset_for_testing == "Hex-Control":
        if number in (1, 3):
            return "Apple Cider Vinegar"
        if number in (2, 4, 5):
            return HEXANOL_LABEL
    else:
        if number in (1, 3):
            return HEXANOL_LABEL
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
        "Benz-Control": {
            6: "Apple Cider Vinegar",
            7: "3-Octanol",
            8: "Ethyl Butyrate",
            9: "Citral",
            10: "Linalool",
        },
        "EB": {
            6: "Apple Cider Vinegar",
            7: "3-Octanol",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "EB-Control": {
            6: "Apple Cider Vinegar",
            7: "3-Octanol",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "EB-Training(No-Operant)": {
            # Testing trials (6-10): same as EB-Training
            6: "Apple Cider Vinegar",
            7: "3-Octanol",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "Hex-Control": {
            6: "Benzaldehyde",
            7: "3-Octanol",
            8: "Ethyl Butyrate",
            9: "Citral",
            10: "Linalool",
        },
        "ACV-Training": {
            6: "3-Octanol",
            7: "Ethyl Butyrate",
            8: "Benzaldehyde",
            9: "Citral",
            10: "Linalool",
        },
        "10s_Odor_Benz": {6: "Benzaldehyde", 7: "Benzaldehyde"},
    }

    if dataset_for_testing in mapping:
        return mapping[dataset_for_testing].get(number, trial_label)
    return mapping.get(dataset_key, {}).get(number, trial_label)


def _normalise_fly_label(value: object) -> str:
    text = "UNKNOWN" if value is None else str(value).strip()
    return text or "UNKNOWN"


def _normalise_fly_number(value: object) -> str:
    if value is None:
        return "UNKNOWN"
    text = str(value).strip()
    if not text:
        return "UNKNOWN"
    lowered = text.lower()
    if lowered in {"nan", "none", "unknown"}:
        return "UNKNOWN"
    return text


def _normalise_fly_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "fly" not in df.columns:
        df["fly"] = "UNKNOWN"
    else:
        df["fly"] = df["fly"].apply(_normalise_fly_label)

    if "fly_number" not in df.columns:
        df["fly_number"] = "UNKNOWN"
    df["fly_number"] = df["fly_number"].apply(_normalise_fly_number)
    return df


def _fly_sort_key(fly: str, fly_number: str) -> Tuple[str, int, object]:
    fly_norm = _normalise_fly_label(fly)
    number_norm = _normalise_fly_number(fly_number)
    try:
        number_val = int(float(number_norm))
        return (fly_norm.lower(), 0, number_val)
    except ValueError:
        return (fly_norm.lower(), 1, number_norm.lower())


def _fly_row_label(fly: str, fly_number: str) -> str:
    fly_norm = _normalise_fly_label(fly)
    number_norm = _normalise_fly_number(fly_number)
    if number_norm == "UNKNOWN":
        return fly_norm
    return f"{fly_norm} — Fly {number_norm}"


def _is_trained_odor(dataset_canon: str, odor_name: str) -> bool:
    trained = _trained_label(dataset_canon)
    return str(odor_name).strip().lower() == str(trained).strip().lower()


def _resolve_trace_len(trace_len: object, max_len: int) -> int | None:
    try:
        value = float(trace_len)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return max(0, min(int(round(value)), max_len))


def _extract_env_row(env_row: np.ndarray, trace_len: object = None) -> np.ndarray:
    env = env_row.astype(float, copy=False)
    resolved_len = _resolve_trace_len(trace_len, env.size)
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


def is_non_reactive_span(global_min: object, global_max: object, *, threshold: float = NON_REACTIVE_SPAN_PX) -> bool:
    """Return ``True`` when the provided span suggests no training reaction."""

    try:
        gmin = float(global_min)
    except (TypeError, ValueError):
        return False
    try:
        gmax = float(global_max)
    except (TypeError, ValueError):
        return False

    if not (math.isfinite(gmin) and math.isfinite(gmax)):
        return False
    return abs(gmax - gmin) <= float(threshold)


def _span_columns(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return span-defining columns, preferring trimmed values when available."""

    if {"trimmed_global_min", "trimmed_global_max"}.issubset(df.columns):
        trimmed_min = pd.to_numeric(df["trimmed_global_min"], errors="coerce")
        trimmed_max = pd.to_numeric(df["trimmed_global_max"], errors="coerce")
        base_min = pd.to_numeric(df.get("global_min"), errors="coerce")
        base_max = pd.to_numeric(df.get("global_max"), errors="coerce")
        gmin = trimmed_min.where(trimmed_min.notna(), base_min)
        gmax = trimmed_max.where(trimmed_max.notna(), base_max)
    else:
        gmin = pd.to_numeric(df.get("global_min"), errors="coerce")
        gmax = pd.to_numeric(df.get("global_max"), errors="coerce")
    if gmin is None:
        gmin = pd.Series(np.nan, index=df.index, dtype=float)
    if gmax is None:
        gmax = pd.Series(np.nan, index=df.index, dtype=float)
    if not isinstance(gmin, pd.Series):
        gmin = pd.Series(gmin, index=df.index)
    if not isinstance(gmax, pd.Series):
        gmax = pd.Series(gmax, index=df.index)
    return gmin, gmax


def compute_non_reactive_flags(
    df: pd.DataFrame,
    *,
    threshold: float = NON_REACTIVE_SPAN_PX,
    include_tracking: bool = True,
    flagged_flies_csv: str = "",
) -> pd.Series:
    """
    Return a boolean mask flagging flies as non-reactive.

    When *flagged_flies_csv* is provided and the file exists, flies are flagged
    based on the CSV truth table: flies with ``FLY-State != 1`` are excluded.
    Otherwise falls back to the original span-threshold + tracking criteria.

    Args:
        df: DataFrame with fly data
        threshold: Motion span threshold (pixels) – used only as fallback
        include_tracking: If True, also flag flies with poor tracking quality (fallback only)
        flagged_flies_csv: Path to the flagged-flies truth CSV

    Returns:
        Boolean Series where True = non-reactive / excluded fly
    """
    # --- CSV-based flagging (preferred when available) ---
    if flagged_flies_csv:
        try:
            _src = str(Path(__file__).resolve().parents[2] / "src")
            if _src not in sys.path:
                sys.path.insert(0, _src)
            from fbpipe.config import canon_fly_number, load_flagged_fly_exclusions
            exclusions = load_flagged_fly_exclusions(flagged_flies_csv)
            if exclusions:
                ds = df["dataset"].astype(str).str.strip() if "dataset" in df.columns else pd.Series("", index=df.index)
                fl = df["fly"].astype(str).str.strip() if "fly" in df.columns else pd.Series("", index=df.index)
                # canon_fly_number both sides: the truth CSV and the predictions
                # data disagree on "1" vs "1.0" depending on how each was parsed.
                fn = df["fly_number"].map(canon_fly_number) if "fly_number" in df.columns else pd.Series("", index=df.index)
                keys = list(zip(ds, fl, fn))
                mask = pd.Series([k in exclusions for k in keys], index=df.index)
                n_flagged = mask.sum()
                if n_flagged > 0:
                    logger.info(f"Flagged {n_flagged} rows via CSV truth table ({len(exclusions)} excluded flies)")
                return mask
            return pd.Series(False, index=df.index, dtype=bool)
        except Exception as exc:
            logger.warning(f"Failed to load flagged flies CSV, falling back to threshold: {exc}")

    # --- Fallback: span-threshold + tracking criteria ---
    gmin, gmax = _span_columns(df)
    span = pd.Series(np.nan, index=df.index, dtype=float)
    if isinstance(gmax, pd.Series) and isinstance(gmin, pd.Series):
        span = (gmax - gmin).abs()
    non_reactive_motion = gmin.notna() & gmax.notna() & span.le(float(threshold))
    non_reactive_motion = non_reactive_motion.fillna(False)

    non_reactive_tracking = pd.Series(False, index=df.index)
    if include_tracking and "tracking_flagged" in df.columns:
        non_reactive_tracking = df["tracking_flagged"].fillna(False).astype(bool)

    combined = non_reactive_motion | non_reactive_tracking

    n_motion_only = (non_reactive_motion & ~non_reactive_tracking).sum()
    n_tracking_only = (~non_reactive_motion & non_reactive_tracking).sum()
    n_both = (non_reactive_motion & non_reactive_tracking).sum()
    n_total = combined.sum()

    if n_total > 0:
        logger.info(
            f"Flagged {n_total} flies as non-reactive: "
            f"{n_motion_only} low motion only, "
            f"{n_tracking_only} poor tracking only, "
            f"{n_both} both criteria"
        )

    return combined


def non_reactive_mask(df: pd.DataFrame) -> pd.Series:
    """Return a boolean Series for the ``_non_reactive`` column, if present."""

    series = df.get("_non_reactive")
    if series is None:
        return pd.Series(False, index=df.index, dtype=bool)

    if not isinstance(series, pd.Series):
        series = pd.Series(series, index=df.index)

    mask = series.astype(bool)
    if not mask.index.equals(df.index):
        mask = mask.reindex(df.index, fill_value=False)
    return mask.fillna(False)


# --------------------------------------------------------------------------- #
# Response threshold. The implementation lives in fbpipe.analysis.threshold so
# that the trace figures, the AUC columns in envelope_combined and the scoring
# filters cannot drift apart again -- they used to, with symmetric vs one-sided
# MAD and k=3 vs k=2. These names are kept as thin aliases because callers and
# tests across scripts/ already import them.
# --------------------------------------------------------------------------- #

from fbpipe.analysis.threshold import (  # noqa: E402
    ThresholdRule,
    baseline_theta as _baseline_theta,
    compute_theta as _compute_theta,
    rolling_baseline as _rolling_baseline,
    upper_sigma as _upper_sigma,
)


def filter_and_validate_trial_type(
    df: pd.DataFrame,
    target_type: str = "testing",
    fallback_to_all: bool = False
) -> tuple[pd.DataFrame, bool, str]:
    """
    Robustly filter dataframe to specified trial type with diagnostics.

    This function handles missing or malformed trial_type columns gracefully,
    normalizes whitespace and casing, and provides clear diagnostic messages.

    Args:
        df: Input dataframe with potential trial_type column
        target_type: Target trial type to filter for (e.g., "testing", "training")
        fallback_to_all: If True, return all rows when target type not found

    Returns:
        Tuple of (filtered_df, success, reason):
        - filtered_df: DataFrame filtered to target type (or empty if failed)
        - success: Boolean indicating if filtering succeeded
        - reason: String describing the result (for logging/debugging)
    """
    if "trial_type" not in df.columns:
        logger.warning(
            "Column 'trial_type' not found in matrix; "
            "proceeding with all available rows"
        )
        return df, True, "no_trial_type_column"

    # Normalize: strip whitespace, lowercase
    df = df.copy()
    df["trial_type_clean"] = (
        df["trial_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Count available trial types
    available_types = df["trial_type_clean"].unique()
    available_counts = df["trial_type_clean"].value_counts().to_dict()
    logger.info(
        f"Available trial types: {available_counts}"
    )

    # Filter to target type
    mask = df["trial_type_clean"] == target_type.lower()
    filtered = df.loc[mask].copy()

    if not filtered.empty:
        logger.info(
            f"Filtered to '{target_type}' trials: "
            f"{len(filtered)} rows remain (from {len(df)} total)"
        )
        return filtered, True, f"filtered_to_{target_type}"

    # Target type not found
    logger.warning(
        f"No '{target_type}' trials found in matrix. "
        f"Available types: {list(available_types)}"
    )

    if fallback_to_all:
        logger.warning(
            f"Falling back to ALL trials ({len(df)} rows) "
            f"for visualization"
        )
        return df, True, "fallback_to_all"
    else:
        logger.error(
            f"Cannot proceed without '{target_type}' trials"
        )
        return pd.DataFrame(), False, "no_target_trials"


def _load_matrix(matrix_path: Path, codes_json: Path) -> tuple[pd.DataFrame, list[str]]:
    matrix = np.load(matrix_path, allow_pickle=False)
    with codes_json.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    ordered_cols: list[str] = list(meta["column_order"])
    code_maps: Mapping[str, Mapping[str, int]] = meta["code_maps"]
    metric_cols_meta = set(meta.get("metric_columns", []) or [])
    env_cols_meta = list(meta.get("env_columns", []) or [])
    df = pd.DataFrame(matrix, columns=ordered_cols)

    decode_candidates = ["dataset", "fly", "fly_number", "fly_type", "trial_type", "trial_label"]
    rev_maps = {
        col: {int(code): label for label, code in mapping.items()}
        for col, mapping in code_maps.items()
        if col in decode_candidates or col == "fps"
    }

    for col in decode_candidates:
        if col not in df.columns:
            continue
        values = np.rint(df[col].to_numpy(np.float32, copy=False)).astype(np.int32, copy=False)
        mapped = pd.Series(values).map(rev_maps.get(col, {})).fillna("UNKNOWN")
        df[col] = mapped

    if "fps" in df.columns:
        fps_codes = np.rint(df["fps"].to_numpy(np.float32, copy=False)).astype(np.int32, copy=False)
        if "fps" in rev_maps:
            fps_strings = pd.Series(fps_codes).map(rev_maps["fps"]).astype(str)
            df["fps"] = pd.to_numeric(fps_strings, errors="coerce")
        else:
            df["fps"] = pd.to_numeric(df["fps"], errors="coerce")
    else:
        df["fps"] = np.nan

    if env_cols_meta:
        env_cols = [col for col in env_cols_meta if col in df.columns]
    else:
        env_cols = [
            col
            for col in ordered_cols
            if col
            not in {
                "fps",
                "dataset",
                "fly",
                "fly_number",
                "fly_type",
                "trial_type",
                "trial_label",
            }
            and col not in metric_cols_meta
        ]
    prefixed = [col for col in env_cols if col.startswith("dir_val_")]
    if prefixed:
        env_cols = prefixed
    return df, env_cols


def _load_wide_table(wide_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load a wide envelope table (Parquet/CSV) into the same ``(df, env_cols)``
    shape :func:`_load_matrix` returns.

    Lets :func:`generate_envelope_plots` read the wide ``combined_base`` table
    directly (``all_envelope_rows_wide_combined_base.parquet``) instead of the
    float16 ``.npy`` matrix. The wide table already carries native string id
    columns and numeric ``fps`` (no code-map decode needed) and the raw
    ``dir_val_*`` values (no float16 clip), so the figures are identical to — and
    marginally more precise than — the matrix-backed render. ``read_table``
    prefers a ``.parquet`` sibling and falls back to ``.csv``.
    """
    df = read_table(Path(wide_path))
    # Frozen experiment folders stay in the wide table but never reach a figure.
    from fbpipe.utils.frozen_folders import drop_frozen

    before = len(df)
    df = drop_frozen(df)
    if len(df) != before:
        print(f"[FROZEN] {before - len(df)} row(s) from frozen folders excluded from figures")
    env_cols = sorted(
        (str(col) for col in df.columns if str(col).startswith("dir_val_")),
        key=lambda col: int(col.split("_")[-1]),
    )
    if "fps" in df.columns:
        df["fps"] = pd.to_numeric(df["fps"], errors="coerce")
    else:
        df["fps"] = np.nan
    return df, env_cols


# ---------------------------------------------------------------------------
# Reaction matrix generation


@dataclass
class MatrixPlotConfig:
    matrix_npy: Path
    codes_json: Path
    out_dir: Path
    latency_sec: float
    fps_default: float = 40.0
    before_sec: float = 30.0
    during_sec: float = 30.0
    after_window_sec: float = 30.0
    threshold_std_mult: float = 3.0
    #: See ``ThresholdCfg.threshold_min_delta`` / ``threshold_anchor_s``.
    threshold_min_delta: float = 0.0
    threshold_anchor_s: float | None = None
    min_samples_over: int = 20
    row_gap: float = 0.6
    height_per_gap_in: float = 3.0
    bottom_shift_in: float = 0.5
    trial_orders: Sequence[str] = field(default_factory=lambda: ("observed", "trained-first"))
    include_hexanol: bool = True
    overwrite: bool = True
    # Dataset-freeze plumbing (Task 6). Optional and unused by any caller that
    # does not set them, so the default (no dataset frozen) reproduces today's
    # behaviour byte-for-byte. ``dataset_overrides`` is read defensively by
    # ``fbpipe.freeze.freeze_flags`` via getattr -- this dataclass is passed
    # directly as the ``cfg`` argument to ``should_skip_frozen_figure``.
    dataset_overrides: Mapping[str, Any] | None = None
    thawed: Sequence[str] = ()
    thaw_all: bool = False


def _score_trial(env: np.ndarray, fps: float, cfg: MatrixPlotConfig) -> tuple[int, int]:
    if env.size == 0:
        return (0, 0)

    fps = fps if math.isfinite(fps) and fps > 0 else cfg.fps_default
    before_end = int(round(cfg.before_sec * fps))
    shift = int(round(cfg.latency_sec * fps))
    # Reaction window: start at odor-on command (30s), end at odor-off + latency
    # (e.g. 62.15s). Baseline stays 0–30s; window is slightly longer than
    # during_sec because we extend the end to catch delayed responses.
    during_start = before_end
    during_end = before_end + int(round(cfg.during_sec * fps)) + shift
    after_end = during_end + int(round(cfg.after_window_sec * fps))

    total = env.size
    before_end = max(0, min(before_end, total))
    during_start = max(before_end, min(during_start, total))
    during_end = max(during_start, min(during_end, total))
    after_end = max(during_end, min(after_end, total))

    before = env[:before_end]
    during = env[during_start:during_end]
    after = env[during_end:after_end]

    if before.size == 0:
        return (0, 0)

    theta = (
        _baseline_theta(before, cfg.threshold_std_mult, cfg.threshold_min_delta)
        if cfg.threshold_anchor_s is None
        else _compute_theta(
            env,
            fps,
            before.size / max(fps, 1e-9),
            cfg.threshold_std_mult,
            min_delta=cfg.threshold_min_delta,
            anchor_s=cfg.threshold_anchor_s,
        )
    )
    during_hit = int(np.sum(during > theta) >= cfg.min_samples_over) if during.size else 0
    after_hit = int(np.sum(after > theta) >= cfg.min_samples_over) if after.size else 0
    return during_hit, after_hit


def _normalise_odor_label(value: object) -> str:
    text = "UNKNOWN" if value is None else str(value).strip()
    return text or "UNKNOWN"


def reaction_rate_stats_from_rows(
    df: pd.DataFrame,
    dataset_canon: str,
    *,
    include_hexanol: bool,
    context: str,
    trial_col: str = "trial",
    reaction_col: str = "during_hit",
    separate_presentations: bool = False,
) -> pd.DataFrame:
    """Aggregate per-odor reaction rates from row-wise trial data."""

    if df.empty:
        raise ValueError("No rows available to compute reaction-rate statistics.")

    missing = [col for col in (trial_col, reaction_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for reaction stats: {', '.join(missing)}")

    working = df[[trial_col, reaction_col]].copy()
    working["trial_num"] = working[trial_col].map(_trial_num)
    working["odor"] = working[trial_col].map(lambda trial: _display_odor(dataset_canon, trial))

    if not include_hexanol:
        mask = working["odor"].astype(str).str.strip().str.casefold() != HEXANOL_LABEL.casefold()
        working = working.loc[mask].copy()
        if working.empty:
            raise RuntimeError("All odors were removed after excluding Hexanol.")

    working["reaction_flag"] = pd.to_numeric(working[reaction_col], errors="coerce").fillna(0).astype(int)

    if _ACTIVE_PROTOCOL == "v2" and separate_presentations:
        # V2: group by odor name, label duplicate presentations as "Name 1" / "Name 2"
        # Assign odor_col: for each fly, number appearances of the same odor in trial order
        rows_out = []
        for (fly_val, fn_val), fly_sub in working.groupby(
            [df["fly"].values, df["fly_number"].values]
        ):
            seen: dict[str, int] = {}
            for _, row in fly_sub.sort_values("trial_num").iterrows():
                odor_name = row["odor"]
                seen[odor_name] = seen.get(odor_name, 0) + 1
                rows_out.append({
                    "odor": odor_name,
                    "occurrence": seen[odor_name],
                    "reaction_flag": row["reaction_flag"],
                })
        if not rows_out:
            raise RuntimeError("No rows available after v2 odor grouping.")
        w2 = pd.DataFrame(rows_out)
        # Determine which odors are duplicated within any fly: an odor with a
        # max per-fly occurrence > 1 was presented more than once per fly.
        # For panel datasets (more than one duplicated odor — e.g.
        # RandomPanel), number ALL repeated odors so every presentation shows
        # as its own bar (e.g. "Benzaldehyde 1", "Benzaldehyde 2"). For
        # single-trained-odor datasets (e.g. Hex-Training, where only Hexanol
        # is duplicated), preserve the existing behaviour and only number the
        # trained odor.
        max_occ_by_odor = w2.groupby("odor")["occurrence"].max()
        duplicated_odors = {o for o, v in max_occ_by_odor.items() if v > 1}
        if len(duplicated_odors) > 1:
            number_set = duplicated_odors
        else:
            trained = _trained_label(dataset_canon)
            number_set = {trained} if trained in duplicated_odors else duplicated_odors
        w2["odor_label"] = w2.apply(
            lambda r: f"{r['odor']} {r['occurrence']}" if r["odor"] in number_set else r["odor"],
            axis=1,
        )
        stats_df = (
            w2.groupby("odor_label", dropna=False)["reaction_flag"]
            .agg(num_reactions="sum", num_trials="size")
            .reset_index()
            .rename(columns={"odor_label": "odor"})
        )
        stats_df["rate"] = np.where(
            stats_df["num_trials"] > 0,
            stats_df["num_reactions"] / stats_df["num_trials"],
            0.0,
        )
        # Sort alphabetically
        stats_df = stats_df.sort_values("odor", key=lambda s: s.str.casefold()).reset_index(drop=True)
    else:
        group_cols = ["trial_num", "odor"] if separate_presentations else ["odor"]
        stats_df = (
            working.groupby(group_cols, dropna=False)["reaction_flag"]
            .agg(num_reactions="sum", num_trials="size")
            .reset_index()
        )
        stats_df["rate"] = np.where(
            stats_df["num_trials"] > 0,
            stats_df["num_reactions"] / stats_df["num_trials"],
            0.0,
        )

        if separate_presentations:
            stats_df = stats_df.assign(
                _order_trial=pd.to_numeric(stats_df["trial_num"], errors="coerce").fillna(10**9).astype(int),
                _order_label=stats_df["odor"].astype(str).str.casefold(),
            )
            stats_df = stats_df.sort_values(
                ["_order_trial", "_order_label"], ascending=[True, True], kind="mergesort"
            ).drop(columns=["_order_trial", "_order_label"])
        else:
            stats_df = stats_df.assign(
                _order_key=stats_df["odor"].map(
                    lambda value: REACTION_RATE_ODOR_INDEX.get(str(value).casefold(), len(REACTION_RATE_ODOR_INDEX))
                ),
                _order_label=stats_df["odor"].astype(str).str.casefold(),
            )
            stats_df = stats_df.sort_values(
                ["_order_key", "_order_label"], ascending=[True, True], kind="mergesort"
            ).drop(columns=["_order_key", "_order_label"])
        stats_df = stats_df.reset_index(drop=True)

    zero_trial_mask = stats_df["num_trials"] == 0
    if zero_trial_mask.any():
        missing_odors = stats_df.loc[zero_trial_mask, "odor"].tolist()
        logger.warning("Odors with zero trials encountered in %s: %s", context, missing_odors)

    # Use PRIMARY_ODOR_LABEL for control datasets to get the correct trained odor
    highlight_label = _trained_label(dataset_canon)
    stats_df["is_trained"] = stats_df["odor"].astype(str).str.casefold().str.startswith(highlight_label.casefold())

    logger.debug(
        "Per-odor reaction stats for %s:\n%s",
        context,
        stats_df.to_string(index=False),
    )
    logger.info(
        "Reaction-rate bar order for %s: %s",
        context,
        stats_df["odor"].astype(str).tolist(),
    )
    return stats_df


def plot_reaction_rate_bars(
    ax: plt.Axes,
    stats_df: pd.DataFrame,
    *,
    title: str,
    ylabel: str = PERCENT_Y_LABEL,
    xlabel: str | None = "Presented Odor",
) -> None:
    """Plot a reaction-rate bar chart into the provided axis.

    Styled like ``pubfig_score_train_vs_control``: each bar wears its odor's
    palette colour, and the trained odor is marked by a bold tick rather than
    by shouting its name in blue capitals.
    """

    if stats_df.empty:
        ax.set_visible(False)
        return

    if "trial_num" in stats_df.columns:
        stats_df = stats_df.sort_values(["trial_num", "odor"], kind="mergesort").reset_index(drop=True)

    x = np.arange(len(stats_df))
    colors = odor_bar_palette.training_bar_colors(
        stats_df["odor"], stats_df["is_trained"]
    )

    bars = ax.bar(
        x,
        stats_df["rate"].to_numpy(float) * 100.0,
        color=colors,
        edgecolor="black",
        linewidth=0.75,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [str(odor) for odor in stats_df["odor"]], rotation=35, ha="right"
    )

    for tick, odor, is_trained in zip(
        ax.get_xticklabels(), stats_df["odor"], stats_df["is_trained"]
    ):
        if bool(is_trained):
            tick.set_color(odor_bar_palette.trained_tick_color(odor))
            tick.set_weight("bold")
    ax.set_ylim(0.0, 110.0)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.margins(x=0.02)

    for bar, (_, row) in zip(bars, stats_df.iterrows()):
        rate = float(row["rate"])
        text_y = min(rate * 100.0 + 5.0, 102.0)
        annotation = f"{rate:.0%}"  # the n is in the legend
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            text_y,
            annotation,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # The pubfig's swatch-row key. One cohort, so there is no control entry.
    odor_bar_palette.add_training_legend(
        ax, colors, train_label=_cohort_legend_label(stats_df), loc="upper right"
    )


def _cohort_legend_label(stats_df: pd.DataFrame, name: str = "Training") -> str:
    """``"Training (n=13)"`` when every odor shares one trial count."""
    counts = {int(n) for n in pd.Series(stats_df["num_trials"]).dropna()}
    return f"{name} (n={counts.pop()})" if len(counts) == 1 else name


def _style_trained_xticks(ax, labels: Sequence[str], trained_display: str, fontsize: int) -> None:
    """Mark the trained odor's tick, the way the bar panel below it does.

    These ticks head the matrix heatmap, and the bar panel in the same figure
    marks its trained odor with a bold tick in the odor's own tick colour. This
    used to upper-case the label and paint it ``tab:blue``, so the two halves of
    one figure disagreed about how to say "trained" — and the blue collided with
    3-Octanol once the palette gave it a blue of its own.
    """
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(
        list(labels), rotation=35, ha="right", va="top", fontsize=fontsize
    )
    for tick, label in zip(ax.get_xticklabels(), labels):
        if str(label).strip().lower() == trained_display.lower():
            tick.set_color(odor_bar_palette.trained_tick_color(label))
            tick.set_weight("bold")
    ax.tick_params(axis="x", pad=2)


def _extract_odor_from_label(trial_label: str) -> str:
    """Extract the odor suffix from a trial label like 'testing_3_Benzaldehyde' → 'Benzaldehyde'."""
    m = re.match(r"(?:pretest|testing|training)_\d+_(.+)", str(trial_label), re.IGNORECASE)
    if m:
        return m.group(1)
    return str(trial_label)


def _trial_order_for(dataset_trials: Sequence[str], order: str) -> list[str]:
    if _ACTIVE_PROTOCOL == "v2":
        return _trial_order_v2(dataset_trials)
    if order == "observed":
        return sorted(dataset_trials, key=_trial_num)
    if order == "trained-first":
        mapping = {trial: _trial_num(trial) for trial in dataset_trials}
        ordered: list[str] = []
        for number in TRAINED_FIRST_ORDER:
            for trial, tnum in mapping.items():
                if tnum == number and trial not in ordered:
                    ordered.append(trial)
        extras = [trial for trial in dataset_trials if trial not in ordered]
        ordered.extend(sorted(extras, key=_trial_num))
        return ordered
    raise ValueError(f"Unsupported trial order: {order}")


def _trial_order_v2(dataset_trials: Sequence[str]) -> list[str]:
    """V2 protocol: order trials by odor name alphabetically.

    The trained odor appears twice (testing 1 and 8); all others once.
    Light-only trials are excluded (handled by _drop_testing_11).
    Returns trials sorted by odor name, with duplicates kept in trial-number order.
    """
    # Group trials by their odor name
    odor_trials: dict[str, list[str]] = {}
    for trial in dataset_trials:
        odor = _extract_odor_from_label(trial)
        odor_trials.setdefault(odor, []).append(trial)

    # Sort odor names alphabetically
    sorted_odors = sorted(odor_trials.keys(), key=str.lower)

    ordered: list[str] = []
    for odor in sorted_odors:
        trials = sorted(odor_trials[odor], key=_trial_num)
        ordered.extend(trials)
    return ordered


def _is_testing_11_label(label: object) -> bool:
    """Return True when the label looks like testing trial 11."""
    return "testing" in str(label).lower() and _trial_num(label) == 11


def _is_testing_9_label(label: object) -> bool:
    """Return True when the label looks like testing trial 9 (v2 light-only)."""
    return "testing" in str(label).lower() and _trial_num(label) == 9


# A pins-file odor label: ``<odor>-<concentration>`` (``isoamylacetate-1``,
# ``3-octonol-0.1``, ``paraffinoil-100``) -- written by ~/odor_pins.txt since
# 2026-10-06. Only real odor deliveries carry one; every v2 light-only probe is
# labelled ``lightonly`` (or bare ``testing_9`` before that).
_ODOR_CONC_SUFFIX = re.compile(r"^testing_\d+_[a-z0-9-]*[a-z][a-z0-9]*-\d+(?:\.\d+)?$")
LIGHT_ONLY_BY_LABEL_ENV = "FBPIPE_LIGHT_ONLY_BY_LABEL"


def light_only_by_label() -> bool:
    """True when run_workflows saw ``light_only_by_label: true`` in the config
    (exported as an env var so the figure subprocesses inherit it)."""
    return os.environ.get(LIGHT_ONLY_BY_LABEL_ENV) == "1"


def _is_light_only_label(label: object) -> bool:
    """Return True for light-only trials: testing_11 (legacy) or testing_9 (v2).

    The label decides first: an odor-pair trial (``..._then_...``) is never the
    light trial, and a ``lightonly`` label always is -- the odor-pair protocol
    runs 16 pair trials (pair 9 is an odor trial) and ends with
    ``testing_17_lightonly`` (2026-11-17). Other labels keep the trial-number rule.
    """
    text = str(label).lower()
    if "_then_" in text:
        return False
    if "lightonly" in text:
        return True
    # An odor-concentration label is an odor trial whatever its number: the
    # IAA-Odor10sP protocol (2026-11-24) delivers IAA again as testing_9 and
    # runs its probe as testing_10_lightonly.
    if _ODOR_CONC_SUFFIX.match(text.strip()):
        return False
    # Config key light_only_by_label (config_caleb): only a "lightonly" label
    # is the probe. Caleb's manual rig labels odors without a concentration and
    # gives his 2nd trained-odor test as testing_9 ("testing_9_3-Octonol").
    if light_only_by_label():
        return False
    if _ACTIVE_PROTOCOL == "v2":
        return _is_testing_9_label(label)
    return _is_testing_11_label(label)


def _drop_testing_11(trials: Sequence[str]) -> list[str]:
    """Remove testing trial 11 (legacy) or testing trial 9 (v2) from reaction prediction plots."""
    cleaned = [trial for trial in trials if not _is_light_only_label(trial)]
    return cleaned


def _order_suffix(order: str) -> str:
    return "unordered" if order == "trained-first" else order.replace("_", "-")


def _matrix_title(dataset_canon: str) -> str:
    """Return plot title text based on dataset origin (Training vs Control)."""

    dataset_key = _odor_dataset_key(dataset_canon)
    base = DISPLAY_LABEL.get(dataset_key, dataset_key)
    # RandomPanel datasets aren't a Training/Control pairing, so the qualifier
    # is misleading; label them with a plain "Results" suffix.
    if "randompanel" in dataset_key.lower():
        return f"{base} Results"
    is_conditioning = "Training" in dataset_key or dataset_key in TESTING_DATASET_ALIAS
    suffix = "Conditioning Results" if is_conditioning else "Control Results"
    return f"{base} {suffix}"


def generate_reaction_matrices(cfg: MatrixPlotConfig) -> None:
    df, env_cols = _load_matrix(cfg.matrix_npy, cfg.codes_json)

    # Robust trial type filtering with diagnostics
    df_filtered, success, reason = filter_and_validate_trial_type(
        df,
        target_type="testing",
        fallback_to_all=False  # Strict: don't mix testing and training
    )

    if not success or df_filtered.empty:
        available_types = df.get("trial_type", pd.Series()).unique() if "trial_type" in df.columns else "unknown"
        logger.error(
            f"Cannot build reaction matrices: {reason}. "
            f"Ensure matrix contains testing trials. "
            f"Available trial types: {available_types}"
        )
        raise RuntimeError(
            f"No testing trials found in matrix; cannot build reaction matrices. "
            f"Reason: {reason}. "
            f"If this is a training-only dataset, "
            f"use generate_envelope_plots() instead."
        )

    df = df_filtered

    df["fps"] = df["fps"].replace([np.inf, -np.inf], np.nan).fillna(cfg.fps_default)
    df["dataset_canon"] = df["dataset"].map(_canon_dataset)
    df = _normalise_fly_columns(df)
    df["_non_reactive"] = compute_non_reactive_flags(df)

    flagged_mask = df["_non_reactive"].astype(bool)
    if flagged_mask.any():
        flagged = df.loc[flagged_mask, ["dataset_canon", "fly", "fly_number"]].drop_duplicates()
        summaries = ", ".join(
            f"{row.dataset_canon}::{row.fly}::{row.fly_number}"
            for row in flagged.itertuples(index=False)
        )
        print(f"[analysis] reaction_matrices: excluding non-reactive flies: {summaries}")
        df = df.loc[~flagged_mask].copy()
        if df.empty:
            raise RuntimeError("All flies were flagged non-reactive; nothing to plot.")

    env_data = df[env_cols].to_numpy(np.float32, copy=False)
    dataset_vals = df["dataset_canon"].to_numpy(str)
    fly_vals = df["fly"].to_numpy(str)
    fly_number_vals = df["fly_number"].to_numpy(str)
    trial_vals = df["trial_label"].to_numpy(str)
    fps_vals = df["fps"].to_numpy(float)
    non_reactive_vals = df["_non_reactive"].to_numpy(bool)
    if "trace_len" in df.columns:
        trace_len_vals = pd.to_numeric(df["trace_len"], errors="coerce").to_numpy(float)
    else:
        trace_len_vals = np.full(len(df), np.nan, dtype=float)

    scores = []
    for (
        env_row,
        dataset_val,
        fly_val,
        fly_number_val,
        trial_val,
        fps_val,
        non_reactive_val,
        trace_len_val,
    ) in zip(
        env_data,
        dataset_vals,
        fly_vals,
        fly_number_vals,
        trial_vals,
        fps_vals,
        non_reactive_vals,
        trace_len_vals,
        strict=False,
    ):
        env = _extract_env_row(env_row, trace_len=trace_len_val)
        during_hit, after_hit = _score_trial(env, float(fps_val), cfg)
        scores.append(
            {
                "dataset": dataset_val,
                "fly": fly_val,
                "fly_number": fly_number_val,
                "trial": trial_val,
                "trial_num": _trial_num(trial_val),
                "during_hit": during_hit,
                "after_hit": after_hit,
                "_non_reactive": bool(non_reactive_val),
            }
        )

    scores_df = pd.DataFrame(scores)
    if scores_df.empty:
        raise RuntimeError("Scoring yielded no results; verify the matrix inputs.")

    cmap = ListedColormap(["0.7", "1.0", "0.0"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

    present = scores_df["dataset"].unique().tolist()
    ordered_present = [odor for odor in ODOR_ORDER if odor in present]
    extras = sorted(odor for odor in present if odor not in ODOR_ORDER)

    # Collect reaction rate statistics for CSV export
    all_rate_stats = []

    for order in cfg.trial_orders:
        order_suffix = _order_suffix(order)
        for odor in ordered_present + extras:
            subset = scores_df[scores_df["dataset"] == odor]
            if subset.empty:
                continue

            # Each reaction-matrix figure belongs to exactly one dataset (the
            # loop variable, confusingly named "odor" for historical reasons,
            # IS the canonical dataset). Skipping here also skips the
            # plot_reaction_rate_bars() call further down for this dataset --
            # it draws into this figure's axis and has no independent output.
            if should_skip_frozen_figure(cfg, [odor], thawed=cfg.thawed, thaw_all=cfg.thaw_all):
                print(
                    f"[FROZEN] Skipping figure (all contributors frozen): "
                    f"dataset={odor} order={order_suffix}"
                )
                continue

            subset = subset.copy()
            subset = _normalise_fly_columns(subset)
            drop_mask = subset["trial"].apply(_is_testing_11_label)
            if drop_mask.any():
                subset = subset.loc[~drop_mask].copy()
                if subset.empty:
                    print(
                        "[INFO] reaction_matrices: skipping",
                        odor,
                        "because only testing_11 trials remained after filtering.",
                    )
                    continue
            flagged_mask = non_reactive_mask(subset)
            flagged_pairs = {
                (row.fly, row.fly_number)
                for row in subset[flagged_mask][["fly", "fly_number"]]
                .drop_duplicates()
                .itertuples(index=False)
            }
            if flagged_pairs:
                fly_pair_series = subset[["fly", "fly_number"]].apply(tuple, axis=1)
                keep_mask = ~fly_pair_series.isin(flagged_pairs)
                subset = subset.loc[keep_mask]
                if subset.empty:
                    print(
                        "[INFO] reaction_matrices: skipping", odor, "because all flies were non-reactive."
                    )
                    continue
            fly_pairs = [
                (row.fly, row.fly_number)
                for row in subset[["fly", "fly_number"]].drop_duplicates().itertuples(index=False)
            ]
            fly_pairs.sort(key=lambda pair: _fly_sort_key(*pair))

            # Drop light-only trials
            drop_mask = subset["trial"].apply(_is_light_only_label)
            if drop_mask.any():
                subset = subset.loc[~drop_mask].copy()

            if _ACTIVE_PROTOCOL == "v2":
                # V2: build matrix by ODOR NAME (consistent across flies with randomized trial order)
                subset = subset.copy()
                subset["_odor"] = subset["trial"].apply(_extract_odor_from_label)
                # Per-dataset odor remap (e.g. Hex-Control-24-0.1 swaps
                # Citral -> "Sour Dough Yeast (25%)").
                subset["_odor_display"] = subset["_odor"].apply(
                    lambda o: (
                        None
                        if o.lower() == "lightonly"
                        else apply_dataset_odor_remap(odor, _display_label_ci(o))
                    )
                )
                subset = subset[subset["_odor_display"].notna()]

                # Build ordered odor columns: alphabetical, trained odor appears twice as "Name 1" / "Name 2"
                trained_display = DISPLAY_LABEL.get(odor, odor)
                odor_counts: dict[str, int] = {}
                odor_columns: list[str] = []
                for _, row in subset.sort_values("trial", key=lambda s: s.map(_trial_num)).iterrows():
                    disp = row["_odor_display"]
                    odor_counts[disp] = odor_counts.get(disp, 0) + 1

                # Unique odor names, sorted alphabetically
                unique_odors = sorted(set(subset["_odor_display"]), key=str.lower)
                # Only the trained odor gets "1"/"2" numbering
                trained_label = _trained_label(odor)
                trained_set = {trained_label}

                # Build column list: alphabetical, trained odor gets " 1" and " 2"
                odor_columns = []
                for o in unique_odors:
                    if o in trained_set:
                        odor_columns.append(f"{o} 1")
                        odor_columns.append(f"{o} 2")
                    else:
                        odor_columns.append(o)

                during_matrix = np.full((len(fly_pairs), len(odor_columns)), -1, dtype=int)
                fly_map = {pair: idx for idx, pair in enumerate(fly_pairs)}
                col_map = {col: idx for idx, col in enumerate(odor_columns)}

                # For each fly, assign during_hit to the correct odor column
                for (fly_val, fn_val), fly_subset in subset.groupby(["fly", "fly_number"]):
                    i = fly_map.get((fly_val, fn_val))
                    if i is None:
                        continue
                    seen_odors: dict[str, int] = {}
                    for _, row in fly_subset.sort_values("trial", key=lambda s: s.map(_trial_num)).iterrows():
                        disp = row["_odor_display"]
                        seen_odors[disp] = seen_odors.get(disp, 0) + 1
                        if disp in trained_set:
                            col_label = f"{disp} {seen_odors[disp]}"
                        else:
                            col_label = disp
                        j = col_map.get(col_label)
                        if j is not None:
                            during_matrix[i, j] = int(row["during_hit"])

                pretty_labels = list(odor_columns)
                trial_list = odor_columns  # for downstream code
            else:
                # Legacy: order by trial number
                trial_list = _trial_order_for(list(subset["trial"].unique()), order)
                trial_list = _drop_testing_11(trial_list)
                trial_set = set(trial_list)
                subset = subset[subset["trial"].isin(trial_set)]
                pretty_labels = [_display_odor(odor, trial) for trial in trial_list]

                during_matrix = np.full((len(fly_pairs), len(trial_list)), -1, dtype=int)
                fly_map = {pair: idx for idx, pair in enumerate(fly_pairs)}
                trial_map = {trial: idx for idx, trial in enumerate(trial_list)}
                for _, row in subset.iterrows():
                    key = (row["fly"], row["fly_number"])
                    i = fly_map[key]
                    j = trial_map[row["trial"]]
                    during_matrix[i, j] = int(row["during_hit"])

            odor_label = DISPLAY_LABEL.get(odor, odor)
            trained_display = DISPLAY_LABEL.get(odor, odor)
            n_flies = len(fly_pairs)
            n_trials = len(trial_list)

            base_w = max(10.0, 0.70 * n_trials + 6.0)
            base_h = max(5.0, n_flies * 0.26 + 3.8)
            fig_w = base_w
            gap_scale = 0.6
            fig_h = base_h + cfg.row_gap * cfg.height_per_gap_in * gap_scale + cfg.bottom_shift_in

            xtick_fs = 9 if n_trials <= 10 else (8 if n_trials <= 16 else 7)

            plt.rcParams.update(
                {
                    "figure.dpi": 300,
                    "savefig.dpi": 300,
                    "axes.spines.top": False,
                    "axes.spines.right": False,
                    "font.family": "Arial",
                    "font.sans-serif": ["Arial"],
                }
            )
            fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=False)
            gs = gridspec.GridSpec(
                2,
                1,
                height_ratios=[3.0, 1.25],
                hspace=cfg.row_gap * gap_scale,
            )

            ax_during = fig.add_subplot(gs[0, 0])
            ax_dc = fig.add_subplot(gs[1, 0])

            ax_during.imshow(during_matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
            ax_during.set_title(
                f"{_matrix_title(odor)}\n(DURING shifted by +{cfg.latency_sec:.2f} s)",
                fontsize=14,
                weight="bold",
                linespacing=1.1,
            )
            _style_trained_xticks(ax_during, pretty_labels, trained_display, xtick_fs)
            ax_during.set_yticks([])
            ax_during.set_ylabel(f"{n_flies} Flies", fontsize=11)
            for idx, pair in enumerate(fly_pairs):
                if pair in flagged_pairs:
                    ax_during.text(
                        -0.35,
                        idx,
                        "*",
                        ha="right",
                        va="center",
                        color="red",
                        fontsize=12,
                        fontweight="bold",
                        clip_on=False,
                    )

            rate_context = f"{odor_label} ({order_suffix})"
            try:
                rate_stats = reaction_rate_stats_from_rows(
                    subset,
                    odor,
                    include_hexanol=cfg.include_hexanol,
                    context=rate_context,
                    trial_col="trial",
                    reaction_col="during_hit",
                    separate_presentations=True,
                )
            except RuntimeError:
                ax_dc.text(
                    0.5,
                    0.5,
                    "No odors available for rate summary",
                    ha="center",
                    va="center",
                    fontsize=11,
                    transform=ax_dc.transAxes,
                )
                ax_dc.set_axis_off()
            else:
                plot_reaction_rate_bars(
                    ax_dc,
                    rate_stats,
                    title="Reaction Rates by Odor",
                )
                # Collect rate stats for CSV export
                for _, row in rate_stats.iterrows():
                    all_rate_stats.append({
                        "dataset": odor,
                        "trial_order": order,
                        "trial_num": int(row["trial_num"]) if "trial_num" in row else np.nan,
                        "odor_sent": str(row["odor"]),
                        "reaction_rate": float(row["rate"]),
                        "num_reactions": int(row["num_reactions"]),
                        "num_trials": int(row["num_trials"]),
                    })

            shift_frac = cfg.bottom_shift_in / fig_h if fig_h else 0.0
            for axis in (ax_dc,):
                pos = axis.get_position()
                new_y0 = max(0.05, pos.y0 - shift_frac)
                axis.set_position([pos.x0, new_y0, pos.width, pos.height])

            odor_dir = resolve_dataset_output_dir(cfg.out_dir, odor)

            png_name = (
                f"reaction_matrix_{odor.replace(' ', '_')}_{int(cfg.after_window_sec)}"
                f"_latency_{cfg.latency_sec:.3f}s"
            )
            if order_suffix != "observed":
                png_name += f"_{order_suffix}"
            png_path = odor_dir / f"{png_name}.png"
            if should_write(png_path, cfg.overwrite):
                fig.savefig(png_path, dpi=300, bbox_inches="tight")

            row_key_name = f"row_key_{odor.replace(' ', '_')}_{int(cfg.after_window_sec)}"
            if order_suffix != "observed":
                row_key_name += f"_{order_suffix}"
            row_key_path = odor_dir / f"{row_key_name}.txt"
            if should_write(row_key_path, cfg.overwrite):
                with row_key_path.open("w", encoding="utf-8") as fh:
                    for idx, (fly, fly_number) in enumerate(fly_pairs):
                        label = _fly_row_label(fly, fly_number)
                        if (fly, fly_number) in flagged_pairs:
                            label = f"* {label}"
                        fh.write(f"Row {idx}: {label}\n")

            if order == "trained-first":
                export = subset.copy()
                export["odor_sent"] = export["trial"].apply(lambda t: _display_odor(odor, t))
                order_map = {trial: idx for idx, trial in enumerate(trial_list)}
                export["trial_ord"] = export["trial"].map(order_map).fillna(10**9).astype(int)
                export = export.sort_values([
                    "fly",
                    "fly_number",
                    "trial_ord",
                    "trial_num",
                    "trial",
                ])
                export_cols = [
                    "dataset",
                    "fly",
                    "fly_number",
                    "trial_num",
                    "odor_sent",
                    "during_hit",
                    "after_hit",
                ]
                export_path = odor_dir / f"binary_reactions_{odor.replace(' ', '_')}_{order_suffix}.csv"
                if should_write(export_path, cfg.overwrite):
                    export.to_csv(export_path, columns=export_cols, index=False)

            plt.close(fig)

    # Export aggregated reaction rate statistics to CSV
    if all_rate_stats:
        stats_df = pd.DataFrame(all_rate_stats)

        # For each trial order, create a separate summary CSV
        for order in cfg.trial_orders:
            order_stats = stats_df[stats_df["trial_order"] == order].copy()
            if order_stats.empty:
                continue

            if "trial_num" in order_stats.columns:
                order_stats["presentation"] = order_stats.apply(
                    lambda row: (
                        f"T{int(row['trial_num'])}_{row['odor_sent']}"
                        if pd.notna(row["trial_num"])
                        else str(row["odor_sent"])
                    ),
                    axis=1,
                )
                presentation_order = (
                    order_stats[["presentation", "trial_num", "odor_sent"]]
                    .drop_duplicates()
                    .sort_values(["trial_num", "odor_sent"], kind="mergesort")["presentation"]
                    .tolist()
                )
                pivot_columns = "presentation"
            else:
                presentation_order = (
                    order_stats["odor_sent"].drop_duplicates().astype(str).tolist()
                )
                pivot_columns = "odor_sent"

            # Create pivot table: rows = datasets, columns = presentation, values = reaction_rate
            pivot = order_stats.pivot_table(
                index="dataset",
                columns=pivot_columns,
                values="reaction_rate",
                aggfunc="first"  # Should only be one value per dataset-odor pair
            )
            if presentation_order:
                pivot = pivot.reindex(columns=presentation_order)

            # Sort datasets by ODOR_ORDER
            ordered_datasets = [d for d in ODOR_ORDER if d in pivot.index]
            extra_datasets = sorted(d for d in pivot.index if d not in ODOR_ORDER)
            all_datasets = ordered_datasets + extra_datasets
            pivot = pivot.loc[all_datasets]

            # Reset index to make dataset a column
            pivot = pivot.reset_index()

            # Save to CSV
            order_suffix = _order_suffix(order)
            csv_filename = f"reaction_rates_summary_{order_suffix}.csv"
            csv_path = cfg.out_dir / csv_filename

            if should_write(csv_path, cfg.overwrite):
                pivot.to_csv(csv_path, index=False, float_format="%.4f")
                logger.info("Exported reaction rate summary to %s", csv_path)


# ---------------------------------------------------------------------------
# Envelope traces per fly


@dataclass
class EnvelopePlotConfig:
    matrix_npy: Path
    codes_json: Path
    out_dir: Path
    latency_sec: float
    # When set, the per-fly traces are read from this wide table
    # (``all_envelope_rows_wide_combined_base.parquet``) instead of the float16
    # ``.npy`` matrix. ``matrix_npy`` is then used only as a label hint
    # (y-axis / shared-ylabel heuristics), never opened.
    wide_input: Path | str | None = None
    fps_default: float = 40.0
    odor_on_s: float = 30.0
    odor_off_s: float = 60.0
    odor_latency_s: float = 0.0
    after_show_sec: float = 30.0
    threshold_std_mult: float = 3.0
    #: Absolute floor, in envelope units (0-100 % extension), on how far above the
    #: baseline theta may sit. Guards the flat-baseline case where sigma collapses
    #: and a few units of drift read as a full response. 0.0 disables.
    threshold_min_delta: float = 0.0
    #: When set, theta is anchored on the median of the last N seconds before odor
    #: onset rather than the whole baseline, with the noise scale taken as a low
    #: percentile of rolling sigma. Guards bursts and steps inside the baseline.
    #: None reproduces the shipped whole-window estimate.
    threshold_anchor_s: float | None = None
    trial_type: str = "testing"
    light_annotation_mode: str = "none"
    max_flies: int | None = None
    overwrite: bool = False
    fly_filter: str | None = None
    fly_number_filter: str | None = None
    # Display-odor names whose panels are dropped from the per-fly
    # trials-by-odor figure (e.g. ("Benzaldehyde",)). Matching is on the
    # resolved panel label, case- and whitespace-insensitive. Empty default
    # keeps every existing caller's figures byte-for-byte identical.
    exclude_odors: Sequence[str] = ()
    style_scale: float = 1.0
    trace_linewidth_scale: float = 1.0
    panel_title_scale: float = 1.0
    figure_title_scale: float = 1.0
    figure_subtitle_scale: float = 1.0
    legend_scale: float = 1.0
    plot_size_scale: float = 1.0
    single_ylabel_trial_num: int | None = None
    fixed_y_max: float = 100.0
    y_label_override: str | None = None
    show_legend: bool = True
    show_figure_title: bool = True
    show_figure_subtitle: bool = True
    legend_anchor_x: float = 0.98
    legend_anchor_y: float = 0.97
    figure_title_x: float = 0.5
    figure_title_y: float = 0.995
    figure_title_ha: str = "center"
    figure_subtitle_x: float = 0.5
    figure_subtitle_y: float | None = None
    figure_subtitle_ha: str = "center"
    panel_title_x: float = 0.0
    panel_title_y: float = 1.02
    panel_title_va: str = "bottom"
    panel_title_use_data_y: bool = False
    odor_on_label_trial_num: int | None = None
    odor_on_label_text: str | None = None
    odor_on_label_scale: float = 1.0
    odor_on_label_y: float | None = None
    tight_h_pad: float | None = None
    # Dataset-freeze plumbing (Task 6). Optional and unused by any caller that
    # does not set them, so the default (no dataset frozen) reproduces today's
    # behaviour byte-for-byte. ``dataset_overrides`` is read defensively by
    # ``fbpipe.freeze.freeze_flags`` via getattr -- this dataclass is passed
    # directly as the ``cfg`` argument to ``should_skip_frozen_figure``.
    dataset_overrides: Mapping[str, Any] | None = None
    thawed: Sequence[str] = ()
    thaw_all: bool = False


def _envelope_ylabel(cfg: EnvelopePlotConfig) -> str:
    if cfg.y_label_override:
        return str(cfg.y_label_override)
    matrix_label = str(cfg.matrix_npy).lower()
    if "combined_base" in matrix_label or "angle_distance" in matrix_label:
        return "Max Distance x Angle %"
    return "RMS (a.u.)"


def _bounded_scale(value: float | int | None, *, default: float = 1.0) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(scale) or scale <= 0.0:
        return default
    return scale


def _should_show_light_legend(
    light_annotation_mode: str,
    light_start_values: Iterable[float | None],
    x_max_limit: float,
) -> bool:
    """Whether the green "Light pulsing starts" legend entry should appear.

    The green line is sourced from each trial's sensors log (the measured
    first light-on time). It is only drawn in ``"line"`` mode and only for
    trials whose light-on time is finite and within the visible x-axis. Control
    datasets have no optogenetic light, so every ``light_start_s`` is ``None``
    and no line is drawn — in that case the legend must not advertise it.
    """

    if str(light_annotation_mode).strip().lower() != "line":
        return False
    return any(
        ls is not None and math.isfinite(float(ls)) and float(ls) <= x_max_limit
        for ls in light_start_values
    )


def _is_control_dataset(dataset_canon: str) -> bool:
    """True for control datasets, which carry no optogenetic light.

    The light-on annotation is decided per *dataset* (by name), not per trial:
    a control dataset never shows a "Light pulsing starts" line even if an
    individual trial's sensors log happens to contain a stray light event.
    """

    return "control" in str(dataset_canon).strip().casefold()


def _should_show_discriminate_legend(
    trial_type: str, is_discriminate_flags: Iterable[object]
) -> bool:
    """Whether the "Discriminate odor" legend entry should appear.

    Only training figures can carry a discriminate-odor trial, and only when at
    least one trial actually uses the discriminate condition. v2-protocol Hex
    datasets use the same odor for all six training trials, so none are
    discriminate and the entry must be suppressed.
    """

    if str(trial_type).strip().lower() != "training":
        return False
    return any(bool(flag) for flag in is_discriminate_flags)


def _trial_selection_rank(trial_label: str) -> tuple[int, int]:
    """Prefer canonical distance-labelled trial rows when duplicate aliases exist."""

    label = str(trial_label).strip().lower()
    prefers_distances = 1 if "_distances_" in label else 0
    # Shorter labels are typically the canonical export when preference ties.
    return (prefers_distances, -len(label))


def _select_trial_rows(fly_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate raw aliases so each fly renders one subplot per trial number."""

    chosen: dict[int, tuple[tuple[int, int], int]] = {}
    passthrough: list[int] = []

    for idx, row in fly_df.iterrows():
        trial_label = str(row.get("trial_label", ""))
        trial_num = _trial_num(trial_label)
        if trial_num < 0:
            passthrough.append(idx)
            continue
        rank = _trial_selection_rank(trial_label)
        current = chosen.get(trial_num)
        if current is None or rank > current[0]:
            chosen[trial_num] = (rank, idx)

    selected = [idx for _, idx in sorted(chosen.values(), key=lambda item: _trial_num(str(fly_df.loc[item[1], "trial_label"])))]
    selected.extend(passthrough)
    return fly_df.loc[selected].copy()


class NoTargetTrialsError(RuntimeError):
    """Raised when the matrix contains no trials of the requested ``trial_type``.

    Subclasses ``RuntimeError`` for backward compatibility with existing
    ``except RuntimeError`` handlers. The pipeline catches this specifically to
    skip training-targeted envelope blocks for testing-only datasets (e.g.
    RandomPanel, where every trial is overridden to ``testing``) instead of
    aborting the whole run.
    """


# Phases a trace figure can be rendered for. ``pretest`` is the naive panel the
# *-Sensitivity-* cohorts run before training (Raw-Pre-Testing-PER-Traces).
SUPPORTED_TRIAL_TYPES = frozenset({"testing", "training", "pretest"})

# Human-readable phase names for the figure title. Without a pretest entry the
# naive panel was titled "...Across Testing Trials", identical to the
# post-training panel sitting in the sibling folder.
_PHASE_LABELS = {"training": "Training", "testing": "Testing", "pretest": "Pre-Test"}


def _phase_label(trial_type: str, cohort: str | None = None) -> str:
    """Title-case phase name for the figure heading.

    For a ``*-Sensitivity-*`` ``cohort`` the two panels are Pre-Exposure
    and Post-Exposure: nothing is paired with its odor.
    """
    phase = str(trial_type).strip().lower()
    label = _PHASE_LABELS.get(phase, "Testing")
    if phase == "pretest":
        return phase_terms.pre_label(cohort, label, case="title")
    if phase == "testing":
        return phase_terms.post_label(cohort, label, case="title")
    return label


def _panel_odor_label(dataset_canon: str, odor_name: str, *, trained: bool = False) -> str:
    """Drawn odor name for one trace panel; ``odor_name`` stays the matching key.

    A ``*-Sensitivity-*`` cohort's odor reads ``"Linalool 1% (v/v)"``, not the
    raw pins token (``"linalool-1"``). Every other cohort's label is drawn as
    resolved. ``trained`` upper-cases the name, but not its unit.
    """
    text = str(odor_name)
    if phase_terms.is_sensitivity(dataset_canon):
        # Imported here: odor_conc_labels imports this module.
        from scripts.analysis.odor_conc_labels import odor_conc_label

        text = odor_conc_label(text)
    if trained:
        text = text.upper().replace("% (V/V)", "% (v/v)")
    return text


def generate_envelope_plots(cfg: EnvelopePlotConfig) -> None:
    if cfg.wide_input:
        df, env_cols = _load_wide_table(cfg.wide_input)
    else:
        df, env_cols = _load_matrix(cfg.matrix_npy, cfg.codes_json)
    trial_type = cfg.trial_type.strip().lower()
    if trial_type not in SUPPORTED_TRIAL_TYPES:
        raise ValueError(f"Unsupported trial type: {cfg.trial_type!r}")
    light_annotation_mode = str(cfg.light_annotation_mode).strip().lower()
    if light_annotation_mode not in {"none", "line", "paired-span"}:
        raise ValueError(
            f"Unsupported light_annotation_mode: {cfg.light_annotation_mode!r}; "
            "expected one of {'none', 'line', 'paired-span'}."
        )
    max_flies = cfg.max_flies if cfg.max_flies is None else max(int(cfg.max_flies), 1)

    # Robust trial type filtering with diagnostics
    df_filtered, success, reason = filter_and_validate_trial_type(
        df,
        target_type=trial_type,
        fallback_to_all=False
    )

    if not success or df_filtered.empty:
        available_types = df.get("trial_type", pd.Series()).unique() if "trial_type" in df.columns else "unknown"
        logger.error(
            f"Cannot build {trial_type} envelope plots: {reason}. "
            f"Available trial types: {available_types}"
        )
        raise NoTargetTrialsError(
            f"No {trial_type} trials found in matrix; cannot build envelope plots. "
            f"Reason: {reason}. "
            f"Available trial types: {available_types}"
        )

    df = df_filtered

    df = _normalise_fly_columns(df)

    df["fps"] = df["fps"].replace([np.inf, -np.inf], np.nan).fillna(cfg.fps_default)
    df["dataset_canon"] = df["dataset"].map(_canon_dataset)
    df["_non_reactive"] = compute_non_reactive_flags(df)

    fly_filter = _normalise_fly_label(cfg.fly_filter) if cfg.fly_filter else None
    fly_number_filter = _normalise_fly_number(cfg.fly_number_filter) if cfg.fly_number_filter else None
    if fly_filter is not None:
        df = df.loc[df["fly"] == fly_filter].copy()
    if fly_number_filter is not None:
        df = df.loc[df["fly_number"] == fly_number_filter].copy()
    if df.empty:
        raise RuntimeError(
            "No envelope rows matched the requested fly filters. "
            f"fly={cfg.fly_filter!r}, fly_number={cfg.fly_number_filter!r}"
        )

    ui_scale = _bounded_scale(cfg.style_scale)
    trace_scale = _bounded_scale(cfg.trace_linewidth_scale)
    line_scale = max(ui_scale, trace_scale)
    axes_linewidth = 0.8 * ui_scale
    tick_width = 0.8 * ui_scale
    tick_length = 3.5 * ui_scale
    base_font = 10 * ui_scale
    ylabel_font = 10 * ui_scale
    xlabel_font = 11 * ui_scale
    panel_title_font = 11 * ui_scale * _bounded_scale(cfg.panel_title_scale)
    legend_font = 9 * ui_scale * _bounded_scale(cfg.legend_scale)
    figure_title_font = 14 * ui_scale * _bounded_scale(cfg.figure_title_scale)
    figure_subtitle_font = 12 * ui_scale * _bounded_scale(cfg.figure_subtitle_scale)
    shared_ylabel_font = 10 * ui_scale
    odor_on_label_font = 12 * ui_scale * _bounded_scale(cfg.odor_on_label_scale)
    trace_lw = 1.2 * trace_scale
    odor_marker_lw = 1.0 * line_scale
    light_marker_lw = 1.3 * line_scale
    threshold_lw = 1.0 * line_scale
    plot_size_scale = _bounded_scale(cfg.plot_size_scale)
    single_ylabel_trial_num = (
        int(cfg.single_ylabel_trial_num)
        if cfg.single_ylabel_trial_num is not None
        else None
    )
    fixed_y_max = max(float(cfg.fixed_y_max), 1.0)

    env_data = df[env_cols].to_numpy(np.float32, copy=False)
    fps_values = df["fps"].to_numpy(float)
    dataset_values = df["dataset_canon"].to_numpy(str)
    trial_values = df["trial_label"].to_numpy(str)

    env_lookup = {idx: env_row for idx, env_row in zip(df.index, env_data, strict=False)}
    fps_lookup = {idx: fps for idx, fps in zip(df.index, fps_values, strict=False)}
    dataset_lookup = {idx: ds for idx, ds in zip(df.index, dataset_values, strict=False)}
    trial_lookup = {idx: tr for idx, tr in zip(df.index, trial_values, strict=False)}

    # Per-trial window seconds from the Pi rig sidecar (populated by
    # build_wide_csv / wide_to_matrix). When present, each trial's x-axis and
    # odor-shading are computed from these instead of the pipeline-wide
    # config defaults — so RandomPanel (40 s trials) and the legacy 90 s
    # trials both render with the correct extent.
    def _per_trial_seconds_lookup(column: str) -> dict:
        if column in df.columns:
            arr = pd.to_numeric(df[column], errors="coerce").to_numpy(float)
            return {idx: val for idx, val in zip(df.index, arr, strict=False)}
        return {}

    trial_odor_on_lookup = _per_trial_seconds_lookup("trial_odor_on_s")
    trial_odor_off_lookup = _per_trial_seconds_lookup("trial_odor_off_s")
    trial_duration_lookup = _per_trial_seconds_lookup("trial_duration_s")
    # First optogenetic light-on time (s from recording start) parsed from the
    # rig sensors_output_*.csv. When present, this is the authoritative position
    # for the green "Light pulsing starts" line (replacing the hardcoded
    # per-trial schedule, which returns None entirely under the v2 protocol).
    trial_light_on_lookup = _per_trial_seconds_lookup("trial_light_on_s")

    if "trace_len" in df.columns:
        trace_len_values = pd.to_numeric(df["trace_len"], errors="coerce").to_numpy(float)
        trace_len_lookup = {
            idx: trace_len
            for idx, trace_len in zip(df.index, trace_len_values, strict=False)
        }
    else:
        trace_len_lookup = {}

    odor_latency = max(cfg.odor_latency_s, 0.0)
    odor_on_cmd = cfg.odor_on_s
    odor_off_cmd = cfg.odor_off_s
    odor_off_effective = odor_off_cmd + odor_latency
    linger = max(cfg.latency_sec, 0.0)
    x_max_limit = odor_off_effective + linger + cfg.after_show_sec
    y_label = _envelope_ylabel(cfg)
    matrix_label = str(cfg.matrix_npy).lower()
    share_ylabel = "combined_base" in matrix_label or "angle_distance" in matrix_label

    # Per-dataset genotype split: when a dataset holds more than one genotype
    # (fly_type), route each fly's figure into a per-genotype subfolder so the
    # different genotypes are never pooled in one folder. Single-genotype
    # datasets — and legacy matrices, which carry no fly_type column — keep the
    # flat <dataset>/ layout unchanged.
    genotypes_per_dataset: dict[str, set[str]] = {}
    if "fly_type" in df.columns:
        for _ds, _ft in zip(
            df["dataset_canon"].to_numpy(str), df["fly_type"].to_numpy(str)
        ):
            if _ft:
                genotypes_per_dataset.setdefault(_ds, set()).add(_ft)

    excluded_odors = {
        str(name).strip().casefold()
        for name in (cfg.exclude_odors or ())
        if str(name).strip()
    }

    flies_rendered = 0
    for (fly, fly_number), fly_df in df.groupby(["fly", "fly_number"], sort=False):
        if max_flies is not None and flies_rendered >= max_flies:
            break
        fly_df = _select_trial_rows(fly_df)
        fly_df = fly_df.sort_values("trial_label", key=lambda s: s.map(_trial_num))
        indices = fly_df.index.to_numpy()
        trial_curves: list[
            tuple[str, np.ndarray, np.ndarray, float, bool, float, float, float | None, bool, int]
        ] = []
        y_max = 0.0

        dataset_candidates = [dataset_lookup[idx] for idx in indices if dataset_lookup[idx]]
        folder_dir = resolve_dataset_output_dir(cfg.out_dir, dataset_candidates or ("UNKNOWN",))
        # Drop this fly's figure into a per-genotype subfolder iff its dataset
        # mixes more than one genotype (one batch => one genotype, so iloc[0]).
        if "fly_type" in fly_df.columns and dataset_candidates:
            fly_genotype = str(fly_df["fly_type"].iloc[0]).strip()
            ds_canon = dataset_candidates[0]
            if fly_genotype and len(genotypes_per_dataset.get(ds_canon, ())) > 1:
                folder_dir = folder_dir / _safe_dirname(fly_genotype)
        fly_number_label = str(fly_number)
        suffix = "" if fly_number_label.upper() == "UNKNOWN" else f"_fly{fly_number_label}"
        out_path = folder_dir / (
            f"{fly}{suffix}_{trial_type}_envelope_trials_by_odor_"
            f"{int(cfg.after_show_sec)}_shifted.png"
        )
        print(
            "[DEBUG] envelope_plots: generating",
            f"fly={fly}",
            f"fly_number={fly_number_label}",
            f"trials={len(indices)}",
            f"output={out_path}",
        )
        if should_skip_frozen_figure(cfg, dataset_candidates, thawed=cfg.thawed, thaw_all=cfg.thaw_all):
            print(f"[FROZEN] Skipping figure (all contributors frozen): {out_path}")
            continue
        if out_path.exists() and not cfg.overwrite:
            continue

        for idx in indices:
            env = _extract_env_row(
                env_lookup[idx],
                trace_len=trace_len_lookup.get(idx),
            )
            if env.size == 0:
                continue

            fps = float(fps_lookup[idx]) if math.isfinite(fps_lookup[idx]) else cfg.fps_default
            t_full = np.arange(env.size, dtype=float) / max(fps, 1e-9)
            mask = t_full <= x_max_limit + 1e-9
            env = env[mask]
            t_full = t_full[mask]
            if env.size == 0:
                continue

            theta = _compute_theta(
                env,
                fps,
                odor_on_cmd,
                cfg.threshold_std_mult,
                min_delta=cfg.threshold_min_delta,
                anchor_s=cfg.threshold_anchor_s,
            )
            dataset_canon = dataset_lookup[idx]
            trial_label = trial_lookup[idx]
            odor_name = _display_odor(dataset_canon, trial_label)
            ds_is_light_only = _dataset_light_window(dataset_canon) is not None

            # Drop non-odor trials (e.g. light-only stim in RandomPanel where
            # the rig recording name has underscores in the cycle token that
            # the odor-map regex doesn't capture, so _display_odor falls back
            # to the dataset's DISPLAY_LABEL). Skip this filter for datasets
            # registered as light-only — for those every trial is a valid
            # light-stim trial and ``odor_name`` legitimately collapses to the
            # dataset name.
            _odor_norm = re.sub(r"[^a-z0-9]+", "", str(odor_name).lower())
            _dataset_norm = re.sub(r"[^a-z0-9]+", "", str(dataset_canon).lower())
            _label_norm = str(trial_label).lower()
            if not ds_is_light_only and (
                (
                    _odor_norm
                    and _dataset_norm
                    and _odor_norm == _dataset_norm
                ) or ("light" in _label_norm and not any(
                    tok in _label_norm
                    for tok in ("hexanol", "citral", "linalool", "benzaldehyde",
                                "ethylbutyrate", "ethyl_butyrate", "acv",
                                "applecidervinegar", "apple_cider_vinegar",
                                "3-octonol", "3octonol", "octonol")
                ))
            ):
                continue
            if ds_is_light_only:
                # Show the rig-side trial label (e.g. "training_17") instead of
                # the dataset name so panels remain distinguishable.
                odor_name = str(trial_label)

            if excluded_odors and str(odor_name).strip().casefold() in excluded_odors:
                continue

            is_trained = _is_trained_odor(dataset_canon, odor_name)
            # Prefer per-trial values from the rig sidecar (carried through as
            # trial_odor_on_s / trial_odor_off_s columns); fall back to the
            # config-driven window when missing or non-finite.
            #
            # NOTE: ``odor_latency`` is intentionally NOT added here. The
            # sidecar's ActiveOFM transitions are wall-clock observations of
            # when the odor actually reaches the fly, so the legacy
            # "commanded onset + transit latency" offset would double-count.
            _per_on = float(trial_odor_on_lookup.get(idx, float("nan")))
            _per_off = float(trial_odor_off_lookup.get(idx, float("nan")))
            if math.isfinite(_per_on) and math.isfinite(_per_off) and _per_off > _per_on > 0:
                trial_on_effective = _per_on
                trial_off_effective = _per_off
            else:
                trial_on_effective, trial_off_effective = _trial_odor_window_seconds(
                    trial_label=trial_label,
                    trial_type=trial_type,
                    odor_on_s=odor_on_cmd,
                    odor_off_s=odor_off_cmd,
                    odor_latency_s=odor_latency,
                )
            light_start_s = _trial_light_start_seconds(trial_label=trial_label, trial_type=trial_type)
            ds_light_window = _dataset_light_window(dataset_canon)
            if ds_light_window is not None:
                # Light-only dataset: force light_start_s to the registered
                # start so legend/annotation helpers downstream pick it up.
                light_start_s = float(ds_light_window[0])
            # Measured first-light-on from the rig sensors log wins when present
            # (also covers the v2 protocol, where the hardcoded schedule above
            # returns None and no line would otherwise be drawn).
            _per_light = float(trial_light_on_lookup.get(idx, float("nan")))
            if math.isfinite(_per_light) and _per_light > 0:
                light_start_s = _per_light
            # Control datasets have no optogenetic light: suppress the light-on
            # line/legend by dataset name, regardless of any per-trial value.
            if _is_control_dataset(dataset_canon):
                light_start_s = None
            is_discriminate_odor = _is_discriminate_odor_trial(
                trial_label=trial_label,
                trial_type=trial_type,
            )

            max_local = float(np.nanmax(env)) if np.isfinite(env).any() else 0.0
            if math.isfinite(theta):
                max_local = max(max_local, theta)
            y_max = max(y_max, max_local)

            # Per-trial x-axis upper bound: prefer the actual recording
            # duration from the sidecar when available, then clamp to the
            # global x_max_limit so rendering never overshoots the figure
            # legend / decoration band.
            _per_dur = float(trial_duration_lookup.get(idx, float("nan")))
            if math.isfinite(_per_dur) and _per_dur > 0:
                per_trial_x_max = min(_per_dur, x_max_limit)
            else:
                per_trial_x_max = x_max_limit

            trial_curves.append(
                (
                    odor_name,
                    t_full,
                    env,
                    theta,
                    is_trained,
                    trial_on_effective,
                    trial_off_effective,
                    light_start_s,
                    is_discriminate_odor,
                    _trial_num(trial_label),
                    per_trial_x_max,
                    ds_light_window,
                    trial_label,
                    dataset_canon,
                )
            )

        if not trial_curves:
            continue
        # A trained odor given twice (3Oct Odor30s10sP: one shuffled in, one
        # last) gets "(1st)" / "(2nd)" panel titles instead of two identical ones.
        panel_titles = number_repeated_trained_panels(
            [c[0] for c in trial_curves],
            [is_trained_odor(c[0], _trained_label(c[13])) for c in trial_curves],
        )

        plt.rcParams.update(
            {
                "figure.dpi": 300,
                "savefig.dpi": 300,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": axes_linewidth,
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
        )

        n_rows = len(trial_curves)
        fig_h = max(3.0, n_rows * 1.6 * plot_size_scale + 1.5)
        fig_w = 10 * plot_size_scale
        fig, axes = plt.subplots(n_rows, 1, figsize=(fig_w, fig_h), sharex=True)
        if n_rows == 1:
            axes = [axes]
        if share_ylabel:
            fig.text(
                0.02,
                0.5,
                y_label,
                va="center",
                rotation="vertical",
                fontsize=shared_ylabel_font,
            )

        for ax, (
            odor_name,
            t,
            env,
            theta,
            is_trained,
            trial_on_effective,
            trial_off_effective,
            light_start_s,
            is_discriminate_odor,
            trial_num,
            per_trial_x_max,
            ds_light_window,
            trial_label,
            dataset_canon,
        ), panel_title in zip(axes, trial_curves, panel_titles):
            ax.plot(t, env, linewidth=trace_lw, color="black")
            if ds_light_window is not None:
                # Light-only dataset: suppress odor annotations and draw a
                # single light-on span clipped to the per-trial x-axis bound.
                light_start_eff = max(0.0, min(float(ds_light_window[0]), per_trial_x_max))
                light_end_eff = max(light_start_eff, min(float(ds_light_window[1]), per_trial_x_max))
                if light_end_eff > light_start_eff:
                    ax.axvspan(
                        light_start_eff,
                        light_end_eff,
                        alpha=0.25,
                        color="tab:green",
                    )
                    ax.axvline(light_start_eff, linestyle="--", linewidth=odor_marker_lw, color="tab:green")
                    ax.axvline(light_end_eff, linestyle="--", linewidth=odor_marker_lw, color="tab:green")
            else:
                # The black dashed "odor at fly" on/off markers were removed at
                # the user's request; the gray "Odor + light" span below carries
                # the odor window and ends at the true odor-off time.
                transit_on_end = min(trial_on_effective, per_trial_x_max)
                steady_off_end = min(trial_off_effective, per_trial_x_max)
                odor_bar_color = DISCRIMINATE_ODOR_COLOR if is_discriminate_odor else ODOR_PLUS_LIGHT_COLOR
                odor_bar_alpha = DISCRIMINATE_ODOR_ALPHA if is_discriminate_odor else ODOR_PLUS_LIGHT_ALPHA

                if light_annotation_mode == "paired-span" and light_start_s is not None:
                    light_start_eff = min(max(light_start_s, transit_on_end), steady_off_end)
                    if light_start_eff > transit_on_end:
                        ax.axvspan(
                            transit_on_end,
                            light_start_eff,
                            alpha=odor_bar_alpha,
                            color=odor_bar_color,
                        )
                    if steady_off_end > light_start_eff:
                        ax.axvspan(
                            light_start_eff,
                            steady_off_end,
                            alpha=0.22,
                            color="#f4a261",
                        )
                elif steady_off_end > transit_on_end:
                    ax.axvspan(
                        transit_on_end,
                        steady_off_end,
                        alpha=odor_bar_alpha,
                        color=odor_bar_color,
                    )

                # IAA odor-pair trial: shade odor 2 too (1 s after odor 1).
                _w2 = _odor2_window(dataset_canon, fly, trial_label, cfg.fps_default)
                if _w2 is not None and min(_w2[1], per_trial_x_max) > _w2[0]:
                    ax.axvspan(
                        _w2[0],
                        min(_w2[1], per_trial_x_max),
                        alpha=odor_bar_alpha,
                        color=odor_bar_color,
                    )

                if light_annotation_mode == "line" and light_start_s is not None and light_start_s <= x_max_limit:
                    ax.axvline(
                        light_start_s,
                        linestyle="-.",
                        linewidth=light_marker_lw,
                        color="tab:green",
                    )

            if math.isfinite(theta):
                ax.axhline(theta, linestyle="-", linewidth=threshold_lw, color="tab:red", alpha=0.9)

            ax.set_ylim(0, fixed_y_max)
            ax.set_xlim(0, per_trial_x_max)
            ax.xaxis.set_major_locator(MultipleLocator(PER_TIME_TICK_STEP_S))
            ax.margins(x=0, y=0.02)
            ax.tick_params(axis="both", which="both", labelsize=base_font, width=tick_width, length=tick_length)
            show_ylabel = (
                not share_ylabel
                and (
                    single_ylabel_trial_num is None
                    or trial_num == single_ylabel_trial_num
                )
            )
            if show_ylabel:
                ax.set_ylabel(y_label, fontsize=ylabel_font)
            elif not share_ylabel:
                ax.set_ylabel("")

            panel_title_transform = (
                transforms.blended_transform_factory(ax.transAxes, ax.transData)
                if cfg.panel_title_use_data_y
                else ax.transAxes
            )
            panel_title_y = float(cfg.panel_title_y)
            panel_title_va = str(cfg.panel_title_va)
            panel_odor = _panel_odor_label(dataset_canon, panel_title, trained=is_trained)

            if is_trained:
                ax.text(
                    float(cfg.panel_title_x),
                    panel_title_y,
                    panel_odor,
                    transform=panel_title_transform,
                    ha="left",
                    va=panel_title_va,
                    fontsize=panel_title_font,
                    weight="bold",
                    color="tab:blue",
                    clip_on=False,
                )
            else:
                ax.text(
                    float(cfg.panel_title_x),
                    panel_title_y,
                    panel_odor,
                    transform=panel_title_transform,
                    ha="left",
                    va=panel_title_va,
                    fontsize=panel_title_font,
                    weight="bold",
                    color="black",
                    clip_on=False,
                )

            # Per-trial model score (upper-right corner). Mirrors panel_title_x
            # so it sits at the same vertical band as the odor label.
            score_text = _score_text(
                str(dataset_canon),
                str(fly),
                fly_number_label,
                str(trial_label),
            )
            if score_text is not None:
                ax.text(
                    1.0 - float(cfg.panel_title_x),
                    panel_title_y,
                    score_text,
                    transform=panel_title_transform,
                    ha="right",
                    va=panel_title_va,
                    fontsize=panel_title_font,
                    weight="bold",
                    color="black",
                    clip_on=False,
                )

            # Light-stimulus check (title-band center): confirms the LED was
            # physically on for the sensor-commanded window on trials where
            # light was sent. Control datasets follow the light-line policy
            # above and never show it (light-only datasets are not controls).
            light_fraction = None
            if ds_light_window is not None or not _is_control_dataset(dataset_canon):
                light_fraction = _lookup_light_check(
                    str(dataset_canon), str(fly), str(trial_label)
                )
            if light_fraction is not None:
                light_text, light_color = _light_check_annotation(light_fraction)
                ax.text(
                    0.5,
                    panel_title_y,
                    light_text,
                    transform=panel_title_transform,
                    ha="center",
                    va=panel_title_va,
                    fontsize=panel_title_font,
                    weight="bold",
                    color=light_color,
                    clip_on=False,
                )

            odor_on_label_trial_num = (
                int(cfg.odor_on_label_trial_num)
                if cfg.odor_on_label_trial_num is not None
                else None
            )
            if (
                cfg.odor_on_label_text
                and odor_on_label_trial_num is not None
                and trial_num == odor_on_label_trial_num
                and trial_on_effective < trial_off_effective
            ):
                odor_on_label_y = (
                    float(cfg.odor_on_label_y)
                    if cfg.odor_on_label_y is not None
                    else fixed_y_max * 0.82
                )
                ax.text(
                    (trial_on_effective + trial_off_effective) / 2.0,
                    odor_on_label_y,
                    str(cfg.odor_on_label_text),
                    ha="center",
                    va="center",
                    fontsize=odor_on_label_font,
                    weight="bold",
                    color="black",
                )

        axes[-1].set_xlabel("Time (s)", fontsize=xlabel_font)

        # The black dashed "Odor at fly" markers were removed from the plots, so
        # the legend no longer carries that entry.
        legend_handles = [
            plt.Rectangle(
                (0, 0),
                1,
                1,
                alpha=ODOR_PLUS_LIGHT_ALPHA,
                color=ODOR_PLUS_LIGHT_COLOR,
                label=ODOR_PLUS_LIGHT_LABEL,
            ),
        ]
        # Only show the discriminate-odor entry when a trial actually uses the
        # discriminate condition (v2 Hex datasets have none).
        if _should_show_discriminate_legend(
            trial_type, [curve[8] for curve in trial_curves]
        ):
            legend_handles.append(
                plt.Rectangle(
                    (0, 0),
                    1,
                    1,
                    alpha=DISCRIMINATE_ODOR_ALPHA,
                    color=DISCRIMINATE_ODOR_COLOR,
                    label=DISCRIMINATE_ODOR_LABEL,
                )
            )
        # Only advertise the green light marker when a line was actually drawn
        # for at least one trial. Control datasets have no optogenetic light, so
        # every trial's light_start_s is None and no line appears — suppressing
        # the legend entry keeps it honest.
        show_light_legend = _should_show_light_legend(
            light_annotation_mode,
            [curve[7] for curve in trial_curves],
            x_max_limit,
        )
        if show_light_legend:
            legend_handles.append(
                plt.Line2D(
                    [0],
                    [0],
                    linestyle="-.",
                    linewidth=light_marker_lw,
                    color="tab:green",
                    label="Light pulsing starts",
                )
            )
        elif light_annotation_mode == "paired-span":
            legend_handles.append(
                plt.Rectangle(
                    (0, 0),
                    1,
                    1,
                    alpha=0.22,
                    color="#f4a261",
                    label="Light + Odor Paired",
                )
            )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                linestyle="-",
                linewidth=threshold_lw,
                color="tab:red",
                label=r"$\theta = \mathrm{median}_{before} + k\cdot\mathrm{MAD}_{before}$",
            )
        )
        if cfg.show_legend:
            fig.legend(
                handles=legend_handles,
                loc="upper right",
                bbox_to_anchor=(float(cfg.legend_anchor_x), float(cfg.legend_anchor_y)),
                frameon=True,
                fontsize=legend_font,
                title=f"Threshold: k = {cfg.threshold_std_mult:g}",
                title_fontsize=legend_font,
            )

        fly_caption = fly
        if fly_number_label.upper() != "UNKNOWN":
            fly_caption = f"{fly} - Fly {fly_number_label}"
        fly_flagged = bool(non_reactive_mask(fly_df).any())
        title_y = float(cfg.figure_title_y)
        subtitle_y = (
            float(cfg.figure_subtitle_y)
            if cfg.figure_subtitle_y is not None
            else title_y - 0.035
        )
        # Named by the fly's cohort; rows spanning datasets keep the old
        # wording unless every one is a sensitivity cohort.
        phase_label = _phase_label(
            trial_type,
            cohort=(
                dataset_candidates[0]
                if phase_terms.all_sensitivity(dataset_candidates)
                else None
            ),
        )
        if cfg.show_figure_title:
            fig.text(
                float(cfg.figure_title_x),
                title_y,
                f"Proboscis Distance Across {phase_label} Trials",
                ha=str(cfg.figure_title_ha),
                va="center",
                fontsize=figure_title_font,
                weight="bold",
                color="black",
            )
        if cfg.show_figure_subtitle:
            fig.text(
                float(cfg.figure_subtitle_x),
                subtitle_y,
                fly_caption,
                ha=str(cfg.figure_subtitle_ha),
                va="center",
                fontsize=figure_subtitle_font,
                weight="bold",
                color="tab:red" if fly_flagged else "black",
            )
        left_pad = 0.04 if share_ylabel else 0.0
        has_top_decoration = cfg.show_legend or cfg.show_figure_title or cfg.show_figure_subtitle
        layout_top = (
            max(0.84, 0.93 - 0.03 * max(ui_scale - 1.0, 0.0))
            if has_top_decoration
            else 0.985
        )
        tight_layout_kwargs = {"rect": [left_pad, 0, 1, layout_top]}
        if cfg.tight_h_pad is not None:
            tight_layout_kwargs["h_pad"] = float(cfg.tight_h_pad)
        fig.tight_layout(**tight_layout_kwargs)

        if should_write(out_path, cfg.overwrite):
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
            flies_rendered += 1

        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI plumbing


def _parse_matrices_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--matrix-npy", type=Path, required=True, help="Float16 matrix produced by the convert step.")
    subparser.add_argument("--codes-json", type=Path, required=True, help="JSON metadata file from the convert step.")
    subparser.add_argument("--out-dir", type=Path, required=True, help="Directory for exported figures.")
    subparser.add_argument("--latency-sec", type=float, default=0.0, help="Mean odor transit latency in seconds.")
    subparser.add_argument("--fps-default", type=float, default=40.0, help="Fallback FPS when decoding rows.")
    subparser.add_argument("--before-sec", type=float, default=30.0, help="Duration of the baseline window (seconds).")
    subparser.add_argument("--during-sec", type=float, default=30.0, help="Duration of the DURING window (seconds).")
    subparser.add_argument("--after-window-sec", type=float, default=30.0, help="Duration of the AFTER window (seconds).")
    subparser.add_argument(
        "--threshold-std-mult",
        type=float,
        default=3.0,
        help="Threshold multiplier applied to baseline MAD (scaled to sigma).",
    )
    subparser.add_argument(
        "--threshold-min-delta",
        type=float,
        default=0.0,
        help=(
            "Absolute floor (0-100 %% extension units) on how far above the baseline "
            "theta may sit, in units of that fly's own full extension range. Guards "
            "the flat-baseline case where the MAD collapses and a few units of drift "
            "score as a full response. Calibrated optimum 5 (95 %% CI [4, 9]) against "
            "blinded_video_scores.csv. 0 disables."
        ),
    )
    subparser.add_argument(
        "--threshold-anchor-s",
        type=float,
        default=None,
        help=(
            "Anchor theta on the median of the last N seconds before odor onset "
            "instead of the whole baseline, with the noise scale taken as a low "
            "percentile of rolling sigma. Guards bursts and held steps inside the "
            "baseline. Omit for the shipped whole-window estimate."
        ),
    )
    subparser.add_argument("--min-samples-over", type=int, default=20, help="Minimum samples over threshold to count a hit.")
    subparser.add_argument("--row-gap", type=float, default=0.6, help="Vertical gap between matrix and bar charts.")
    subparser.add_argument("--height-per-gap-in", type=float, default=3.0, help="Figure height added per 1.0 of row gap (inches).")
    subparser.add_argument("--bottom-shift-in", type=float, default=0.5, help="Downward shift applied to bar charts (inches).")
    subparser.add_argument(
        "--trial-order",
        action="append",
        choices=("observed", "trained-first"),
        help="Trial ordering strategy. Repeat to request multiple variants.",
    )
    subparser.add_argument(
        "--exclude-hexanol",
        action="store_true",
        help="Exclude Hexanol from 'other' reaction counts.",
    )
    subparser.add_argument("--overwrite", action="store_true", help="Rebuild plots even if the target files exist.")


def _parse_envelopes_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--matrix-npy", type=Path, required=True, help="Float16 matrix produced by the convert step.")
    subparser.add_argument("--codes-json", type=Path, required=True, help="JSON metadata file from the convert step.")
    subparser.add_argument("--out-dir", type=Path, required=True, help="Directory for per-fly envelope plots.")
    subparser.add_argument("--latency-sec", type=float, default=0.0, help="Mean odor transit latency in seconds.")
    subparser.add_argument("--fps-default", type=float, default=40.0, help="Fallback FPS when decoding rows.")
    subparser.add_argument("--odor-on-s", type=float, default=30.0, help="Commanded odor ON timestamp (seconds).")
    subparser.add_argument("--odor-off-s", type=float, default=60.0, help="Commanded odor OFF timestamp (seconds).")
    subparser.add_argument(
        "--odor-latency-s",
        type=float,
        default=0.0,
        help="Transit delay between valve command and odor at the fly (seconds).",
    )
    subparser.add_argument("--after-show-sec", type=float, default=30.0, help="Duration to display after odor off (seconds).")
    subparser.add_argument(
        "--threshold-std-mult",
        type=float,
        default=3.0,
        help="Threshold multiplier applied to baseline MAD (scaled to sigma).",
    )
    subparser.add_argument(
        "--threshold-min-delta",
        type=float,
        default=0.0,
        help=(
            "Absolute floor (0-100 %% extension units) on how far above the baseline "
            "theta may sit, in units of that fly's own full extension range. Guards "
            "the flat-baseline case where the MAD collapses and a few units of drift "
            "score as a full response. Calibrated optimum 5 (95 %% CI [4, 9]) against "
            "blinded_video_scores.csv. 0 disables."
        ),
    )
    subparser.add_argument(
        "--threshold-anchor-s",
        type=float,
        default=None,
        help=(
            "Anchor theta on the median of the last N seconds before odor onset "
            "instead of the whole baseline, with the noise scale taken as a low "
            "percentile of rolling sigma. Guards bursts and held steps inside the "
            "baseline. Omit for the shipped whole-window estimate."
        ),
    )
    subparser.add_argument(
        "--trial-type",
        choices=("testing", "training"),
        default="testing",
        help="Trial type to visualise.",
    )
    subparser.add_argument(
        "--light-annotation-mode",
        choices=("none", "line", "paired-span"),
        default="none",
        help=(
            "Training-only light annotation style: none, a vertical line at light onset, "
            "or a paired-color span from light onset to odor OFF."
        ),
    )
    subparser.add_argument(
        "--max-flies",
        type=int,
        default=None,
        help="Optional cap for number of fly figures to render (useful for quick samples).",
    )
    subparser.add_argument("--fly", type=str, default=None, help="Optional exact fly label to render.")
    subparser.add_argument("--fly-number", type=str, default=None, help="Optional exact fly number to render.")
    subparser.add_argument(
        "--style-scale",
        type=float,
        default=1.0,
        help="Multiplier for fonts, ticks, and axis line widths.",
    )
    subparser.add_argument(
        "--trace-linewidth-scale",
        type=float,
        default=1.0,
        help="Multiplier for envelope and annotation line widths.",
    )
    subparser.add_argument(
        "--panel-title-scale",
        type=float,
        default=1.0,
        help="Multiplier for per-trial odor label font size.",
    )
    subparser.add_argument(
        "--figure-title-scale",
        type=float,
        default=1.0,
        help="Multiplier for the main figure title font size.",
    )
    subparser.add_argument(
        "--figure-subtitle-scale",
        type=float,
        default=1.0,
        help="Multiplier for the fly subtitle font size.",
    )
    subparser.add_argument(
        "--legend-scale",
        type=float,
        default=1.0,
        help="Multiplier for legend font sizes.",
    )
    subparser.add_argument(
        "--plot-size-scale",
        type=float,
        default=1.0,
        help="Multiplier for the rendered figure width and per-row height.",
    )
    subparser.add_argument(
        "--single-ylabel-trial-num",
        type=int,
        default=None,
        help="If set, only show the y-axis label on the subplot for this trial number.",
    )
    subparser.add_argument(
        "--fixed-y-max",
        type=float,
        default=100.0,
        help="Upper y-axis limit shared across all subplots.",
    )
    subparser.add_argument(
        "--y-label-override",
        type=str,
        default=None,
        help="Optional replacement text for the y-axis label.",
    )
    subparser.add_argument(
        "--legend-anchor-x",
        type=float,
        default=0.98,
        help="Legend bbox anchor x position in figure coordinates.",
    )
    subparser.add_argument(
        "--legend-anchor-y",
        type=float,
        default=0.97,
        help="Legend bbox anchor y position in figure coordinates.",
    )
    subparser.add_argument(
        "--figure-title-x",
        type=float,
        default=0.5,
        help="Main title x position in figure coordinates.",
    )
    subparser.add_argument(
        "--figure-title-y",
        type=float,
        default=0.995,
        help="Main title y position in figure coordinates.",
    )
    subparser.add_argument(
        "--figure-title-ha",
        choices=("left", "center", "right"),
        default="center",
        help="Horizontal alignment for the main title.",
    )
    subparser.add_argument(
        "--figure-subtitle-x",
        type=float,
        default=0.5,
        help="Subtitle x position in figure coordinates.",
    )
    subparser.add_argument(
        "--figure-subtitle-y",
        type=float,
        default=None,
        help="Optional subtitle y position in figure coordinates.",
    )
    subparser.add_argument(
        "--figure-subtitle-ha",
        choices=("left", "center", "right"),
        default="center",
        help="Horizontal alignment for the subtitle.",
    )
    subparser.add_argument(
        "--panel-title-x",
        type=float,
        default=0.0,
        help="Per-panel odor label x position in axes coordinates.",
    )
    subparser.add_argument(
        "--panel-title-y",
        type=float,
        default=1.02,
        help="Per-panel odor label y position in axes coordinates unless --panel-title-use-data-y is set.",
    )
    subparser.add_argument(
        "--panel-title-va",
        choices=("top", "center", "bottom", "baseline", "center_baseline"),
        default="bottom",
        help="Vertical alignment for the per-panel odor label.",
    )
    subparser.add_argument(
        "--panel-title-use-data-y",
        action="store_true",
        help="Interpret --panel-title-y in data coordinates while keeping x in axes coordinates.",
    )
    subparser.add_argument(
        "--tight-h-pad",
        type=float,
        default=None,
        help="Optional vertical padding passed to tight_layout between stacked subplots.",
    )
    subparser.add_argument("--overwrite", action="store_true", help="Rebuild plots even if the target files exist.")
    subparser.add_argument(
        "--light-check-csv",
        default=None,
        help=(
            "Light-stimulus QC CSV from the check_light_stimulus step "
            "(default: logs/light_stimulus_flags.csv in the repo). Each trial "
            "with a checked light window gets a per-panel confirmation note "
            "(>= 95%% of the commanded window on == 'full'). Pass an empty "
            "string to disable."
        ),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    matrices_parser = subparsers.add_parser("matrices", help="Generate reaction matrix figures.")
    _parse_matrices_args(matrices_parser)

    envelopes_parser = subparsers.add_parser("envelopes", help="Generate per-fly envelope plots.")
    _parse_envelopes_args(envelopes_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "matrices":
        trial_orders: Sequence[str] = args.trial_order or ("observed", "trained-first")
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
            threshold_min_delta=args.threshold_min_delta,
            threshold_anchor_s=args.threshold_anchor_s,
            min_samples_over=args.min_samples_over,
            row_gap=args.row_gap,
            height_per_gap_in=args.height_per_gap_in,
            bottom_shift_in=args.bottom_shift_in,
            trial_orders=trial_orders,
            include_hexanol=not args.exclude_hexanol,
            overwrite=args.overwrite,
        )
        generate_reaction_matrices(cfg)
        return

    if args.command == "envelopes":
        light_check_csv = args.light_check_csv
        if light_check_csv is None:
            light_check_csv = str(
                Path(__file__).resolve().parents[2] / "logs" / "light_stimulus_flags.csv"
            )
        if str(light_check_csv).strip():
            set_light_check_fractions(load_light_check_fractions(light_check_csv))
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
            threshold_min_delta=args.threshold_min_delta,
            threshold_anchor_s=args.threshold_anchor_s,
            trial_type=args.trial_type,
            light_annotation_mode=args.light_annotation_mode,
            max_flies=args.max_flies,
            overwrite=args.overwrite,
            fly_filter=args.fly,
            fly_number_filter=args.fly_number,
            style_scale=args.style_scale,
            trace_linewidth_scale=args.trace_linewidth_scale,
            panel_title_scale=args.panel_title_scale,
            figure_title_scale=args.figure_title_scale,
            figure_subtitle_scale=args.figure_subtitle_scale,
            legend_scale=args.legend_scale,
            plot_size_scale=args.plot_size_scale,
            single_ylabel_trial_num=args.single_ylabel_trial_num,
            fixed_y_max=args.fixed_y_max,
            y_label_override=args.y_label_override,
            legend_anchor_x=args.legend_anchor_x,
            legend_anchor_y=args.legend_anchor_y,
            figure_title_x=args.figure_title_x,
            figure_title_y=args.figure_title_y,
            figure_title_ha=args.figure_title_ha,
            figure_subtitle_x=args.figure_subtitle_x,
            figure_subtitle_y=args.figure_subtitle_y,
            figure_subtitle_ha=args.figure_subtitle_ha,
            panel_title_x=args.panel_title_x,
            panel_title_y=args.panel_title_y,
            panel_title_va=args.panel_title_va,
            panel_title_use_data_y=args.panel_title_use_data_y,
            tight_h_pad=args.tight_h_pad,
        )
        generate_envelope_plots(cfg)
        return

    parser.error(f"Unknown command: {args.command!r}")


if __name__ == "__main__":  # pragma: no cover
    main()
