"""Fly roster and per-trial index for the PER-retraction (tuck) analysis.

Proboscis data are the production fbpipe tracking only (``*_fly{N}_distances.parquet``,
column ``distance_0_1``). Flies flagged in ``flagged-flys-truth.csv`` (FLY-State 0 / -1)
and frozen rows are dropped. Unstarved comparison flies are further limited to the day
window (first pre-test start in [lo, hi), Pi clock).
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from fbpipe.config import canon_fly_number, load_flagged_fly_exclusions
from per_analysis.cohort import COHORT, Cohort
from per_analysis.config import RAW_ROOTS

DATA_DIR = Path("/home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys")
FLAGGED_CSV = DATA_DIR / "flagged-flys-truth.csv"
RESULTS_ROOT = COHORT.results_root
WIDE = {"testing": DATA_DIR / "all_envelope_rows_wide_combined_base.parquet",
        "pretest": DATA_DIR / "all_envelope_rows_wide_combined_base_pretest.parquet",
        "training": DATA_DIR / "all_envelope_rows_wide_combined_base_training.parquet"}
META_COLS = ["dataset", "fly", "fly_number", "trial_type", "trial_label", "trial_odor_on_s",
             "trial_odor_off_s", "trial_light_on_s", "fps", "frozen", "trace_len"]

_LABEL = re.compile(r"^(?P<phase>[a-z]+)_(?P<num>\d+)(?:_(?P<odor>.+))?$")
_VIDEO_TS = re.compile(r"^output_.*_(\d{8}_\d{6})\.csv$")
_PRETEST_TS = re.compile(r"^output_.*_pretest_\d+_.*_(\d{8}_\d{6})\.csv$")


def rig_of(batch: str) -> int:
    m = re.search(r"_rig_(\d+)$", str(batch))
    return int(m.group(1)) if m else 1


def _drop_flagged(df: pd.DataFrame, flagged_csv: Path | None) -> pd.DataFrame:
    excl = load_flagged_fly_exclusions(flagged_csv or FLAGGED_CSV)
    keys = [(str(d).strip(), str(f).strip(), canon_fly_number(n))
            for d, f, n in zip(df["dataset"], df["fly"], df["fly_number"])]
    return df[[k not in excl for k in keys]]


def _roster_keys(cohort: Cohort) -> set[tuple[str, str, str]] | None:
    """Roster fly keys of every pair that has a roster CSV (None when no pair has one)."""
    csvs = [p.roster_csv for p in cohort.pairs if p.roster_csv is not None]
    if not csvs:
        return None
    r = pd.concat([pd.read_csv(c, dtype=str) for c in csvs])
    return {(d, b, canon_fly_number(n)) for d, b, n in zip(r["dataset"], r["batch"], r["fly_number"])}


def _roster_datasets(cohort: Cohort) -> list[str]:
    return [d for p in cohort.pairs if p.roster_csv is not None for d in (p.training, p.control)]


def index_from_wide(wide: pd.DataFrame, *, flagged_csv: Path | None = None,
                    cohort: Cohort = COHORT) -> pd.DataFrame:
    """One row per unflagged, unfrozen fly-trial. Orphan duplicates (same fly + phase +
    trial number, from aborted sessions) keep the longest trace.

    A cohort with a roster CSV replaces both filters for its own two datasets: exactly the
    roster flies are kept, frozen or not (the roster already encodes the flag decisions)."""
    keys = _roster_keys(cohort)
    if keys is None:
        df = wide[~wide["frozen"].fillna(False).astype(bool)].copy()
        df = _drop_flagged(df, flagged_csv)
    else:
        mine = wide["dataset"].isin(_roster_datasets(cohort))
        rest = wide[~mine & ~wide["frozen"].fillna(False).astype(bool)]
        rest = _drop_flagged(rest, flagged_csv)
        own = wide[mine]
        own = own[[(str(d), str(f), canon_fly_number(n)) in keys
                   for d, f, n in zip(own["dataset"], own["fly"], own["fly_number"])]]
        df = pd.concat([own, rest]).copy()
    parts = df["trial_label"].astype(str).str.extract(_LABEL)
    df["phase"] = parts["phase"]
    df["trial_num"] = pd.to_numeric(parts["num"], errors="coerce").astype("Int64")
    df["odor"] = parts["odor"].fillna("")
    df["batch"] = df["fly"].astype(str)
    df["fly_number"] = df["fly_number"].map(canon_fly_number)
    df["rig"] = df["batch"].map(rig_of)
    df["fly_id"] = df["dataset"] + "/" + df["batch"] + "/fly" + df["fly_number"]
    df = (df.sort_values("trace_len", ascending=False)
            .drop_duplicates(["fly_id", "phase", "trial_num"])
            .sort_values(["fly_id", "phase", "trial_num"]).reset_index(drop=True))
    return df


def roster_from_wide(wide: pd.DataFrame, *, flagged_csv: Path | None = None) -> pd.DataFrame:
    idx = index_from_wide(wide, flagged_csv=flagged_csv)
    return (idx[["dataset", "batch", "fly_number", "fly_id", "rig"]]
            .drop_duplicates("fly_id").reset_index(drop=True))


def in_window(starts: pd.Series, window: tuple[str, str]) -> pd.Series:
    lo, hi = (dt.datetime.strptime(w, "%H:%M").time() for w in window)
    return pd.Series([t is not None and not pd.isna(t) and lo <= pd.Timestamp(t).time() < hi
                      for t in starts], index=starts.index, dtype=bool)


def _batch_dir(dataset: str, batch: str, roots=RAW_ROOTS) -> list[Path]:
    return [Path(r) / dataset / batch for r in roots if (Path(r) / dataset / batch).is_dir()]


def _first_ts(dataset: str, batch: str, pattern: re.Pattern, roots=RAW_ROOTS) -> dt.datetime | None:
    for d in _batch_dir(dataset, batch, roots):
        ts = [dt.datetime.strptime(m[1], "%Y%m%d_%H%M%S") for f in d.iterdir()
              if (m := pattern.match(f.name))]
        if ts:
            return min(ts)
    return None


def load_wide(phases: Sequence[str], datasets: Sequence[str]) -> pd.DataFrame:
    frames = []
    for ph in phases:
        w = pd.read_parquet(WIDE[ph], columns=META_COLS)
        frames.append(w[w["dataset"].isin(list(datasets))])
    return pd.concat(frames, ignore_index=True)


def load_roster(datasets: Sequence[str], *, flagged_csv: Path | None = None,
                window: tuple[str, str] | None = None, phases: Sequence[str] = ("testing",)) -> pd.DataFrame:
    """Unflagged flies with session start, first pre-test start, start hour and window flag;
    restricted to in-window flies when ``window`` is given."""
    roster = roster_from_wide(load_wide(phases, datasets), flagged_csv=flagged_csv)
    starts = {}
    for d, b in roster[["dataset", "batch"]].drop_duplicates().itertuples(index=False):
        starts[(d, b)] = (_first_ts(d, b, _VIDEO_TS), _first_ts(d, b, _PRETEST_TS))
    roster["session_start"] = [starts[(d, b)][0] for d, b in zip(roster["dataset"], roster["batch"])]
    roster["first_pretest"] = [starts[(d, b)][1] for d, b in zip(roster["dataset"], roster["batch"])]
    roster["start_hour"] = [np.nan if t is None else t.hour + t.minute / 60 for t in roster["session_start"]]
    ref = roster["first_pretest"].where(roster["first_pretest"].notna(), None)
    roster["in_window"] = in_window(ref, window) if window else False
    if window:
        roster = roster[roster["in_window"]].reset_index(drop=True)
    return roster


def distances_path(dataset: str, batch: str, phase: str, trial_num: int, fly_number: str,
                   roots=RAW_ROOTS) -> Path | None:
    for d in _batch_dir(dataset, batch, roots):
        hits = sorted(d.glob(f"*_{phase}_{trial_num}/*_{phase}_{trial_num}_fly{fly_number}_distances.parquet"))
        if hits:
            return hits[0]
    return None


def drop_light_only(idx: pd.DataFrame) -> pd.DataFrame:
    """Light-only probe trials out: the user does not use them for anything (2026-12-08)."""
    return idx[~idx["trial_label"].astype(str).str.contains("lightonly", case=False)]


def trial_index(roster: pd.DataFrame, phases: Sequence[str] = ("testing",)) -> pd.DataFrame:
    """Roster flies x their trials (from the wide parquets) with the distances parquet path."""
    idx = index_from_wide(load_wide(phases, roster["dataset"].unique()))
    idx = drop_light_only(idx[idx["fly_id"].isin(roster["fly_id"])])
    extra = [c for c in ("session_start", "first_pretest", "start_hour", "in_window") if c in roster]
    idx = idx.merge(roster[["fly_id", *extra]], on="fly_id", how="left")
    idx["distances_path"] = [distances_path(d, b, ph, int(n), f) for d, b, ph, n, f in
                             zip(idx["dataset"], idx["batch"], idx["phase"], idx["trial_num"], idx["fly_number"])]
    idx = idx.rename(columns={"trial_odor_on_s": "odor_on_s", "trial_odor_off_s": "odor_off_s",
                              "trial_light_on_s": "light_on_s"})
    idx["trial_pos"] = idx["trial_num"]
    return idx.reset_index(drop=True)


ABDOMEN_ROOT = Path("/home/ramanlab/Documents/cole/Data/flys_Abdomen")


def _scales_in(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "eye_scale_px" and isinstance(v, (int, float)) and v > 0:
                yield float(v)
            else:
                yield from _scales_in(v)


def eye_scale_table(root: Path = ABDOMEN_ROOT) -> pd.DataFrame:
    """Per-fly eye size (px) from the abdomen geometry stats JSONs: the abdomen model is
    used only as a ruler here (eye box size), never for proboscis tracking."""
    import json
    rows = []
    for f in Path(root).glob("*/*/geometry/fly*_geometry_stats.json"):
        vals = list(_scales_in(json.loads(f.read_text())))
        if vals:
            rows.append(dict(dataset=f.parts[-4], batch=f.parts[-3], rig=rig_of(f.parts[-3]),
                             fly_number=f.name[3:].split("_")[0], eye_px=float(np.median(vals))))
    return pd.DataFrame(rows, columns=["dataset", "batch", "rig", "fly_number", "eye_px"])


def eye_scale(table: pd.DataFrame, dataset: str, batch: str, fly_number: str) -> float:
    """The fly's own eye size; else its rig's median over every tracked fly; else NaN."""
    own = table[(table["dataset"] == dataset) & (table["batch"] == batch) & (table["fly_number"] == str(fly_number))]
    if len(own):
        return float(own["eye_px"].iloc[0])
    rig = table[table["rig"] == rig_of(batch)]["eye_px"]
    return float(rig.median()) if len(rig) else float("nan")


def tip_signals(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(forward_px, distance_px) per frame from a production ``*_distances.parquet`` frame.

    forward = tip x minus live eye x, signed so that away from the odor-tube anchor is +
    (the anchor is always on the pin side, so a mirrored rig reads the same). A tuck swings
    the tip back toward the anchor: forward drops by several px while distance drops ~2 px."""
    eye_x = d["eye_live_x"].fillna(d["x_class0"]).to_numpy(float)
    sign = np.sign(np.nanmedian(eye_x) - np.nanmedian(d["x_anchor"].to_numpy(float))) or 1.0
    fwd = sign * (d["x_class1"].to_numpy(float) - eye_x)
    return fwd, d["distance_0_1"].to_numpy(float)


SIGNAL_COLS = ["x_class1", "y_class1", "x_class0", "y_class0", "eye_live_x", "eye_live_y",
               "x_anchor", "distance_0_1", "angle_centered_pct"]


def per_signal(d: pd.DataFrame) -> np.ndarray:
    """The production PER value per frame, before its per-fly 0-100 % normalisation (and so
    never floored): eye->tip distance x the production angle multiplier. A tuck pulls it below
    the fly's rest whether the proboscis shortens (big pull-in) or swings back (rotation)."""
    import sys
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.analysis.envelope_combined import _angle_multiplier
    return d["distance_0_1"].to_numpy(float) * _angle_multiplier(d["angle_centered_pct"].to_numpy(float))


def read_signals(path) -> pd.DataFrame:
    """The tracking columns ``tip_signals`` needs; columns an older file lacks come back NaN."""
    import pyarrow.parquet as pq
    have = set(pq.read_schema(path).names)
    d = pd.read_parquet(path, columns=[c for c in SIGNAL_COLS if c in have])
    for c in SIGNAL_COLS:
        if c not in d:
            d[c] = np.nan
    return d
