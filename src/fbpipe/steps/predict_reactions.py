"""Invoke the flybehavior-response CLI to score reactions."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence, Set, Tuple

import pandas as pd

from ..config import Settings, get_main_directories, load_flagged_fly_exclusions
from ..utils import odor_pairs
from ..utils.smb_copy import copy_to_smb
# data_csv input may be Parquet or CSV; a current .parquet sibling of a CSV is
# read instead (same frame, a fraction of the parse time).
from ..utils.tables import read_csv_prefer_fresh_parquet as read_table

logger = logging.getLogger(__name__)


NON_REACTIVE_SPAN_PX = 5.0


def _stringify(value: object, fallback: str = "UNKNOWN") -> str:
    """Return a normalised string representation for fly identifiers."""

    if isinstance(value, str):
        text = value.strip()
        return text or fallback
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except TypeError:
        pass
    text = str(value).strip()
    return text or fallback


def _string_series(df: pd.DataFrame, column: str, *, fallback: str = "UNKNOWN") -> pd.Series:
    if column not in df.columns:
        return pd.Series([fallback] * len(df), index=df.index, dtype=object)
    series = df[column]
    return series.apply(lambda value: _stringify(value, fallback))


def _non_reactive_mask(
    df: pd.DataFrame, *, threshold: float = NON_REACTIVE_SPAN_PX
) -> pd.Series:
    if {"trimmed_global_min", "trimmed_global_max"}.issubset(df.columns):
        gmin = pd.to_numeric(df["trimmed_global_min"], errors="coerce")
        gmax = pd.to_numeric(df["trimmed_global_max"], errors="coerce")
        base_min = pd.to_numeric(df.get("global_min"), errors="coerce")
        base_max = pd.to_numeric(df.get("global_max"), errors="coerce")
        gmin = gmin.where(gmin.notna(), base_min)
        gmax = gmax.where(gmax.notna(), base_max)
    else:
        gmin = pd.to_numeric(df.get("global_min"), errors="coerce")
        gmax = pd.to_numeric(df.get("global_max"), errors="coerce")
    if gmin is None or gmax is None:
        return pd.Series(False, index=df.index, dtype=bool)
    span = (gmax - gmin).abs()
    mask = gmin.notna() & gmax.notna() & span.le(float(threshold))
    return mask.fillna(False)


def _fly_keys(df: pd.DataFrame) -> pd.Series:
    dataset = _string_series(df, "dataset")
    fly = _string_series(df, "fly")
    fly_number = _string_series(df, "fly_number")
    return pd.Series(list(zip(dataset, fly, fly_number)), index=df.index, dtype=object)


def _drop_frozen_rows(
    df: pd.DataFrame, *, include_frozen: bool = False
) -> tuple[pd.DataFrame, int]:
    """Drop rows from frozen experiment folders; return ``(kept, n_dropped)``.

    ``model_predictions.csv`` is the hub for the score, matrix and publication
    figures, so cutting the retired flies HERE is what keeps all of them clean
    without touching each script. The wide CSV upstream still holds every row —
    this artifact is regenerable, and ``include_frozen`` rebuilds it complete.
    """
    from ..utils.frozen_folders import drop_frozen

    kept = drop_frozen(df, include_frozen=include_frozen)
    n_dropped = len(df) - len(kept)
    if n_dropped:
        print(
            f"[FROZEN] Excluding {n_dropped} row(s) from frozen experiment folders "
            f"before scoring; they stay in the wide CSV."
        )
    return kept, n_dropped


def _drop_flagged_flies(
    df: pd.DataFrame,
    *,
    threshold: float = NON_REACTIVE_SPAN_PX,
    flagged_flies_csv: str = "",
) -> tuple[pd.DataFrame, Set[Tuple[str, str, str]]]:
    if flagged_flies_csv:
        exclusions = load_flagged_fly_exclusions(flagged_flies_csv)
        if exclusions:
            keys = _fly_keys(df)
            flagged_pairs = {k for k in set(keys) if k in exclusions}
            if not flagged_pairs:
                return df.copy(), set()
            keep_mask = ~keys.isin(flagged_pairs)
            filtered = df.loc[keep_mask].copy()
            return filtered, flagged_pairs
        return df.copy(), set()

    # Fallback: original span-threshold approach
    mask = _non_reactive_mask(df, threshold=threshold)
    keys = _fly_keys(df)
    flagged_pairs = set(keys[mask])
    if not flagged_pairs:
        return df.copy(), set()

    keep_mask = ~keys.isin(flagged_pairs)
    filtered = df.loc[keep_mask].copy()
    return filtered, flagged_pairs


def _filter_trial_types(
    df: pd.DataFrame, allowed: Iterable[str] = ("testing",)
) -> pd.DataFrame:
    """Return only the rows whose ``trial_type`` matches ``allowed``."""

    if "trial_type" not in df.columns:
        return df.copy()

    allowed_normalised = {str(value).strip().lower() for value in allowed}
    if not allowed_normalised:
        return df.copy()

    mask = (
        df["trial_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(allowed_normalised)
    )
    return df.loc[mask].copy()


def _read_input_tables(
    data_csv: Path, extra_csvs: Iterable[Path | str]
) -> pd.DataFrame:
    """Read the main wide table plus any extra ones, concatenated.

    ``combine`` writes a separate table per trial type (the main one is
    testing-only), so the naive pretest panel arrives as its own file. Extra
    tables are optional: a cohort that never ran a pre-test simply has none, and
    the file does not exist until a run produces it, so a missing extra is a
    skip with a note rather than a failure. The main table is still required.
    """

    if not data_csv.exists():
        raise FileNotFoundError(f"Data CSV not found: {data_csv}")

    frames = [read_table(data_csv)]
    for raw in extra_csvs:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            print(f"[REACTION] Extra data table not found, skipping: {path}")
            continue
        extra = read_table(path)
        if extra.empty:
            print(f"[REACTION] Extra data table is empty, skipping: {path}")
            continue
        print(f"[REACTION] Scoring {len(extra)} extra row(s) from {path.name}")
        frames.append(extra)

    if len(frames) == 1:
        return frames[0]
    return pd.concat(frames, ignore_index=True, sort=False)


def _write_empty_predictions(output_csv: Path, columns: Sequence[str]) -> None:
    cols = list(columns)
    if "prediction" not in cols:
        cols.append("prediction")
    # model_predictions.csv is an EXTERNAL/human-facing output consumed by literal
    # `.csv` readers (run_workflows reaction-prediction gate + SMB sync, the
    # reaction_matrix analysis, backup scripts) and written by the external
    # flybehavior-response CLI. It must stay CSV.
    pd.DataFrame(columns=cols).to_csv(output_csv, index=False)


def _augment_prediction_csv(
    output_csv: Path,
    source_df: pd.DataFrame,
    *,
    threshold: float,
    flagged_flies_csv: str = "",
) -> None:
    """Append span metadata + flags so downstream plots can drop non-reactive flies."""

    if not output_csv.exists() or source_df.empty:
        return

    try:
        pred_df = pd.read_csv(output_csv)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"[REACTION] Failed to read prediction CSV for augmentation: {exc}")
        return

    if pred_df.empty:
        return

    key_cols = ["dataset", "fly", "fly_number", "trial_label"]

    def _normalise_keys(df: pd.DataFrame) -> pd.DataFrame:
        for column in key_cols:
            if column not in df.columns:
                df[column] = ""
            df[column] = df[column].astype(str).str.strip()
        return df

    pred_df = _normalise_keys(pred_df)
    source_norm = _normalise_keys(source_df.copy())

    info_cols = [
        column
        for column in (
            "trial_type",
            # Canonical genotype (v2 only) so reaction-matrix plots can split by
            # fly type. Absent under legacy, where the guard below drops it.
            "fly_type",
            "global_min",
            "global_max",
            "trimmed_global_min",
            "trimmed_global_max",
        )
        if column in source_norm.columns
    ]
    if info_cols:
        source_info = (
            source_norm[key_cols + [col for col in info_cols if col not in key_cols]]
            .drop_duplicates(subset=key_cols)
            .reset_index(drop=True)
        )
    else:
        source_info = source_norm[key_cols].drop_duplicates(subset=key_cols).reset_index(drop=True)

    merged = pred_df.merge(source_info, on=key_cols, how="left", suffixes=("", "_src"))
    if "trial_type" not in merged.columns:
        merged["trial_type"] = "testing"

    if flagged_flies_csv:
        exclusions = load_flagged_fly_exclusions(flagged_flies_csv)
        keys = _fly_keys(merged)
        csv_mask = pd.Series([k in exclusions for k in keys], index=merged.index)
    else:
        csv_mask = _non_reactive_mask(merged, threshold=threshold)

    merged["_non_reactive"] = csv_mask
    merged["non_reactive_flag"] = csv_mask.astype(float)

    merged.to_csv(output_csv, index=False)  # external CSV output (see _write_empty_predictions)
    print(f"[REACTION] Annotated predictions with span metadata ({len(merged)} rows)")



def _pair_roots(cfg: Settings) -> list[Path]:
    """Dataset roots to look up odor-pair trials' rig per-frame logs in."""
    return list(get_main_directories(cfg))


def _split_odor_pairs(df: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Each odor-pair trial → one row per odor (``fbpipe.utils.odor_pairs``)."""
    if "trial_label" not in df.columns or not df["trial_label"].map(odor_pairs.is_pair_label).any():
        return df
    roots = _pair_roots(cfg)

    def window(row):
        path = odor_pairs.find_frames_csv(row, roots)
        return None if path is None else odor_pairs.second_odor_window_s(path, float(row.get("fps") or 40.0))

    out, report = odor_pairs.split_pair_rows(df, window)
    print(f"[REACTION] Odor-pair trials: {report['split']} of {report['pairs']} scored per odor "
          f"(odor 1 = label, odor 2 = label{odor_pairs.ODOR2_SUFFIX})")
    for key in report["no_second_odor"]:
        print(f"[REACTION][WARN] odor-pair trial with no second odor found, odor 1 only: {key}")
    return out


def _write_scorer_input(df: pd.DataFrame) -> Path:
    """The filtered table for flybehavior-response, as a temp Parquet file.

    flybehavior-response reads a ``.parquet`` --data-csv as Parquet. Writing the
    same ~1 GB frame as CSV took ~6 minutes a run (and ~25 s to re-parse); a
    frame Parquet cannot hold (a mixed-type object column) falls back to CSV.
    """
    fd, name = tempfile.mkstemp(suffix="_non_reactive_filtered.parquet")
    os.close(fd)
    path = Path(name)
    try:
        df.to_parquet(path, index=False, engine="pyarrow")
        return path
    except Exception as exc:
        path.unlink(missing_ok=True)
        print(f"[REACTION] Parquet hand-off failed ({exc}); writing CSV instead.")
    fd, name = tempfile.mkstemp(suffix="_non_reactive_filtered.csv")
    os.close(fd)
    df.to_csv(name, index=False)
    return Path(name)


def main(cfg: Settings) -> None:
    settings = cfg.reaction_prediction
    if not settings.data_csv:
        raise SystemExit("reaction_prediction.data_csv is not configured")
    if not settings.model_path:
        raise SystemExit("reaction_prediction.model_path is not configured")
    if not settings.output_csv:
        raise SystemExit("reaction_prediction.output_csv is not configured")

    data_csv = Path(settings.data_csv).expanduser().resolve()
    model_path = Path(settings.model_path).expanduser().resolve()
    output_csv = Path(settings.output_csv).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    df = _read_input_tables(data_csv, settings.extra_data_csvs)
    # --figures-only reuses whatever wide table is on disk; one built before
    # folder freeze existed marks nothing and silently under-filters.
    from ..utils.frozen_folders import warn_if_unmarked

    warn_if_unmarked(df, cfg, source=str(data_csv))
    df, _n_frozen = _drop_frozen_rows(
        df, include_frozen=bool(getattr(cfg, "include_frozen", False))
    )
    allowed_types = tuple(settings.trial_types) or ("testing",)
    df = _filter_trial_types(df, allowed=allowed_types)
    if df.empty:
        print(
            f"[REACTION] No {'/'.join(allowed_types)} trials found in data_csv; "
            "writing empty predictions spreadsheet."
        )
        _write_empty_predictions(output_csv, [])
        return

    span_threshold = float(getattr(cfg, "non_reactive_span_px", NON_REACTIVE_SPAN_PX))
    flagged_csv = str(getattr(cfg, "flagged_flies_csv", "") or "")
    filtered_df, flagged_pairs = _drop_flagged_flies(
        df, threshold=span_threshold, flagged_flies_csv=flagged_csv
    )
    if filtered_df.empty:
        print(
            "[REACTION] All candidate flies were flagged non-reactive; "
            "skipping prediction model and writing empty spreadsheet."
        )
        _write_empty_predictions(output_csv, df.columns)
        return
    dropped_flies = len(filtered_df) != len(df)
    n_before_split = len(filtered_df)
    filtered_df = _split_odor_pairs(filtered_df, cfg)
    pairs_split = len(filtered_df) != n_before_split
    model_input_df = filtered_df.copy()

    data_csv_for_cli = data_csv
    temp_path: Path | None = None

    if dropped_flies or pairs_split:
        if dropped_flies:
            flagged_labels = ", ".join(
                f"{dataset}::{fly}::{fly_number}" for dataset, fly, fly_number in sorted(flagged_pairs)
            )
            print(
                f"[REACTION] Skipping non-reactive flies before prediction: {flagged_labels}"
            )
        temp_path = _write_scorer_input(filtered_df)
        data_csv_for_cli = temp_path

    if settings.model_type == "ordinal":
        cmd = [
            "flybehavior-response",
            "predict-ordinal",
            "--data-csv",
            str(data_csv_for_cli),
            "--model-path",
            str(model_path),
            "--output-csv",
            str(output_csv),
            "--binary-threshold",
            str(settings.binary_threshold),
        ]
    else:
        cmd = [
            "flybehavior-response",
            "predict",
            "--data-csv",
            str(data_csv_for_cli),
            "--model-path",
            str(model_path),
            "--output-csv",
            str(output_csv),
        ]
        if settings.threshold is not None:
            cmd.extend(["--threshold", str(settings.threshold)])

    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    extra_paths = [str(repo_root)]
    if pythonpath:
        extra_paths.append(pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)

    try:
        print("[REACTION] Running flybehavior-response →", " ".join(cmd))
        subprocess.run(cmd, check=True, env=env)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass

    _augment_prediction_csv(
        output_csv, model_input_df, threshold=span_threshold, flagged_flies_csv=flagged_csv
    )
    print(f"[REACTION] Wrote predictions to {output_csv}")
