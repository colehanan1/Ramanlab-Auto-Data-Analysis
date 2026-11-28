"""Per-trial metadata loader for fly-behaviour pipeline.

Resolves the authoritative per-trial values written by the Pi recording rig
(sidecar ``.txt`` + sibling ``.csv`` with an ``ActiveOFM`` column) and exposes
them through a single ``TrialMetadata`` object. Replaces the pipeline-wide
``3600 / 1260 / 2460 / 40 fps`` literals so that future datasets with different
trial lengths or randomised odor schedules need no code changes.

The Pi rig writes three siblings per trial in the *batch folder* (one level
above each per-trial folder):

    output_<batch>_<cycle>_<Odor>_<timestamp>.txt   <- sidecar
    output_<batch>_<cycle>_<Odor>_<timestamp>.csv   <- per-frame log w/ ActiveOFM
    output_<batch>_<cycle>_<Odor>_<timestamp>.mp4

The sidecar carries ``Cycle Name``, ``Total Frames Captured`` and
``Achieved Frame Rate``. The CSV carries one row per video frame with an
``ActiveOFM`` column that flips from ``off`` to ``OFM_<channel>`` on the exact
odor-on frame and back to ``off`` on the odor-off frame.

Loader falls back gracefully when sidecars are missing (older datasets,
synthetic fixtures, etc.) using configured global defaults.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from fbpipe.odor_constants import canon_rig_odor_token

LOGGER = logging.getLogger(__name__)

# Cycle-name format: "<trial_type>_<index>[_<Odor>]"  e.g. "testing_3_Hexanol"
_CYCLE_RE = re.compile(
    r"^(?P<type>pretest|training|testing)_(?P<index>\d+)(?:_(?P<odor>[A-Za-z0-9._\-]+))?$",
    re.IGNORECASE,
)

# Sidecar filename: "output_<batch>_<cycle>_<Odor>_<timestamp>.txt"
_SIDECAR_RE = re.compile(r"^output_.+_(pretest|training|testing)_\d+_.+_\d{8}_\d{6}\.txt$", re.IGNORECASE)

CACHE_FILENAME = "_trial_meta.json"

# Bump whenever a field is added to TrialMetadata so caches written by an
# older version are treated as stale and re-derived (rather than silently
# filling the new field with a default/None forever). 3: paraffin odor windows
# bridge the master-valve clicks (v2 cached them as 2 frames long). 4:
# ``light_last_s`` (end of a whole pulse train), and a sensors log without a
# RECORDING_START row is timed from the frame log's first frame (v3 put those
# light windows ~30 s early). 5: a paraffin trial whose frame log caught only
# one of the two 50 ms master-valve clicks takes its odor window from the
# sensors log's OFM_P_ON / OFM_P_OFF (v4 cached a one-frame window). 6: a
# light-only probe (``testing_17_LightOnly``) takes its window from the
# sensors log's light events (v5 cached the clamped 30-60 s default: the last
# frame, 0.025 s).
_CACHE_SCHEMA_VERSION = 6

# Trial labels of the light-only opto probe (no odor; the light is the stimulus).
_LIGHT_ONLY_RE = re.compile(r"light[\s_\-]*only", re.IGNORECASE)


@dataclass(frozen=True)
class TrialMetadata:
    """Authoritative per-trial metadata.

    Every consumer in the pipeline should read window / fps / length values
    from this object instead of from hardcoded literals.
    """

    dataset: str
    batch: Path
    trial_dir: Path
    cycle_name: str
    trial_index: int
    odor: Optional[str]
    trial_type: str            # final, after dataset_overrides applied
    raw_trial_type: str        # parsed from sidecar/folder before override
    n_frames: int
    fps: float
    odor_on_frame: Optional[int]
    odor_off_frame: Optional[int]
    sidecar_txt: Optional[Path]
    sidecar_csv: Optional[Path]
    source: str                # "sidecar" | "fallback" | "cache"
    # Optogenetic-LED times (seconds from recording start, i.e. video time),
    # read from the sibling ``sensors_output_*.csv`` ``OFM_Event`` column:
    # the first light-on, the first light-off after it (the end of the FIRST
    # pulse of a pulse train), and ``light_last_s``, the end of the whole light
    # span (the last light event after the first on; == ``light_off_s`` for a
    # single on/off). ``None`` when no sensors log / no such event exists.
    light_on_s: Optional[float] = None
    light_off_s: Optional[float] = None
    light_last_s: Optional[float] = None

    @property
    def odor_on_s(self) -> Optional[float]:
        if self.odor_on_frame is None:
            return None
        return self.odor_on_frame / max(self.fps, 1e-6)

    @property
    def odor_off_s(self) -> Optional[float]:
        if self.odor_off_frame is None:
            return None
        return self.odor_off_frame / max(self.fps, 1e-6)

    @property
    def duration_s(self) -> float:
        return self.n_frames / max(self.fps, 1e-6)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("batch", "trial_dir", "sidecar_txt", "sidecar_csv"):
            v = d.get(k)
            d[k] = None if v is None else str(v)
        return d


# ---------------------------------------------------------------------------
# Sidecar / CSV parsing
# ---------------------------------------------------------------------------

def parse_sidecar(txt_path: Path) -> dict:
    """Parse the Pi rig sidecar ``.txt`` into a plain dict.

    Keys are normalised to lowercase snake_case for the fields we care about::

        cycle_name, total_frames_captured, achieved_frame_rate,
        duration_seconds, frame_resolution, video_file, frames_csv_file,
        sensors_csv_file
    """
    result: dict = {}
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, _, value = raw_line.partition(":")
        key = key.strip()
        value = value.strip()
        if not key or not value:
            continue
        norm = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
        if norm not in result:
            result[norm] = value
    return result


def _coerce_int(value: object) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(str(value).strip().split()[0])
    except (ValueError, IndexError):
        return None


def _coerce_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(str(value).strip().split()[0])
    except (ValueError, IndexError):
        return None


# Off-runs this short inside an odor window are valve clicks, not odor-off
# (0.25 s at 40 fps; the paraffin clicks are 50 ms apart).
_CLICK_GAP_FRAMES = 10


# A paraffin window shorter than this (frames at 40 fps; 1 s) is a missed click.
_MIN_PARAFFIN_WINDOW_S = 1.0
# The sensors log stamps OFM_P_ON / OFM_P_OFF at the END of the 50 ms click.
_PARAFFIN_CLICK_S = 0.05


def parse_paraffin_window_from_sensors(
    csv_path: Path, sensors_csv: Optional[Path] = None
) -> Optional[tuple[float, Optional[float]]]:
    """Paraffin window ``(on_s, off_s)`` from the sensors log, in frame-log time.

    ``on_s = OFM_P_ON - 0.05 s`` (the event is logged at the end of the 50 ms
    click), ``off_s = OFM_P_OFF`` (last one). Seconds are measured from the
    frame log's first valid ``SensorNs`` -- the same clock ``MonoNs`` is on;
    the sensors log's ``RECORDING_START`` row sits 0.02-0.2 s EARLIER than the
    first frame, and the frame log's own OFM_P frames agree with the
    first-frame base. ``off_s`` is None when no OFM_P_OFF follows the ON.
    None when there is no sensors log, no frame ``SensorNs``, or no ON event.
    """
    csv_path = Path(csv_path)
    if sensors_csv is None:
        sensors_csv = csv_path.with_name(f"sensors_{csv_path.name}")
    try:
        se = pd.read_csv(sensors_csv, usecols=lambda c: c.strip().lower() in {"monons", "ofm_event"})
        fr = pd.read_csv(csv_path, usecols=lambda c: c.strip().lower() == "sensorns")
    except (ValueError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    mono_col = next((c for c in se.columns if c.strip().lower() == "monons"), None)
    ev_col = next((c for c in se.columns if c.strip().lower() == "ofm_event"), None)
    if mono_col is None or ev_col is None or fr.shape[1] != 1:
        return None
    ns = pd.to_numeric(fr.iloc[:, 0], errors="coerce")
    ns = ns[ns > 0]
    if ns.empty:
        return None
    t0 = float(ns.iloc[0])
    mono = pd.to_numeric(se[mono_col], errors="coerce")
    ev = se[ev_col].astype(str).str.strip().str.upper()
    on = mono[(ev == "OFM_P_ON") & mono.notna()]
    if on.empty:
        return None
    on_ns = float(on.iloc[0])
    off = mono[(ev == "OFM_P_OFF") & mono.notna() & (mono > on_ns)]
    on_s = (on_ns - t0) / 1e9 - _PARAFFIN_CLICK_S
    off_s = (float(off.iloc[-1]) - t0) / 1e9 if not off.empty else None
    return on_s, off_s


def parse_active_ofm(
    csv_path: Path, sensors_csv: Optional[Path] = None
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """Read ``FrameNumber`` + ``ActiveOFM`` and return ``(on_frame, off_frame, channel)``.

    Robust to capitalisation and to trials where the odor never turns on.
    ``sensors_csv`` (default: the frame log's ``sensors_`` namesake) is read
    only for a paraffin window the frame log cut short; see below.
    """
    try:
        df = pd.read_csv(csv_path, usecols=lambda c: c.lower() in {"framenumber", "activeofm", "sensorns"})
    except (ValueError, FileNotFoundError, pd.errors.EmptyDataError) as exc:
        LOGGER.debug("ActiveOFM read failed for %s: %s", csv_path, exc)
        return None, None, None

    frame_col = next((c for c in df.columns if c.lower() == "framenumber"), None)
    ofm_col = next((c for c in df.columns if c.lower() == "activeofm"), None)
    if frame_col is None or ofm_col is None:
        return None, None, None

    states = df[ofm_col].astype(str).str.strip()
    is_on = (states.str.lower() != "off") & (states != "") & (states.str.lower() != "nan")
    if not is_on.any():
        return None, None, None

    on_idx = int(is_on.idxmax())  # first True
    on_frame = int(df[frame_col].iloc[on_idx])
    channel = states.iloc[on_idx] or None

    # Paraffin (OFM_P) is the master valve alone, and master OFF IS the paraffin
    # line, so its log only shows the valve clicks that bracket the window:
    # since 2026-11-10 one 50 ms click at onset and one 30 s later at offset
    # (two ~2-frame blips); before that ON/OFF/ON ... OFF/ON/OFF with the master
    # held ON in between. Either way the window is first click -> end of the
    # last click (the same span trial_timing_qc reads as the valve window).
    if str(channel).upper() == "OFM_P":
        last_p = int((states.str.upper() == "OFM_P").to_numpy().nonzero()[0][-1])
        off_idx = last_p + 1
        # The rig labels a frame from one GPIO read, so a 50 ms click can fall
        # between two reads and leave a window of one frame (2026-11-13
        # rig_3 pretest_1: only the offset click seen, 40.075-40.100 s). A
        # window under 1 s is a missed click; the sensors log has both events.
        if (last_p + 1 - on_idx) < _MIN_PARAFFIN_WINDOW_S * 40.0:
            fixed = _paraffin_window_frames(df, frame_col, csv_path, sensors_csv)
            if fixed is not None:
                return fixed[0], fixed[1], channel
        if off_idx >= len(df):
            return on_frame, None, channel
        return on_frame, int(df[frame_col].iloc[off_idx]), channel

    # First off after on_frame that lasts longer than a valve click.
    flags = is_on.to_numpy()
    off_frame: Optional[int] = None
    i = on_idx + 1
    while i < len(flags):
        if flags[i]:
            i += 1
            continue
        j = i
        while j < len(flags) and not flags[j]:
            j += 1
        if j == len(flags) or j - i > _CLICK_GAP_FRAMES:
            off_frame = int(df[frame_col].iloc[i])
            break
        i = j
    return on_frame, off_frame, channel


def _paraffin_window_frames(
    df: "pd.DataFrame", frame_col: str, csv_path: Path, sensors_csv: Optional[Path]
) -> Optional[tuple[int, Optional[int]]]:
    """Sensors-log paraffin window as ``(on_frame, off_frame)`` FrameNumbers, or None.

    on = first frame at/after ``OFM_P_ON - 0.05 s``; off = first frame at/after
    ``OFM_P_OFF`` (None if that is past the last frame), matching how
    :func:`parse_active_ofm` reads a window the frame log saw whole. Needs the
    frame log's ``SensorNs`` for the clock; refuses a window that is not
    longer than 1 s.
    """
    sns = next((c for c in df.columns if c.lower() == "sensorns"), None)
    if sns is None:
        return None
    win = parse_paraffin_window_from_sensors(csv_path, sensors_csv)
    if win is None or win[1] is None or win[1] - win[0] < _MIN_PARAFFIN_WINDOW_S:
        return None
    ns = pd.to_numeric(df[sns], errors="coerce")
    valid = ns > 0
    if not valid.any():
        return None
    t = (ns - float(ns[valid].iloc[0])) / 1e9
    on_hit = np.flatnonzero(((t >= win[0]) & valid).to_numpy())
    if on_hit.size == 0:
        return None
    off_hit = np.flatnonzero(((t >= win[1]) & valid).to_numpy())
    off_frame = int(df[frame_col].iloc[off_hit[0]]) if off_hit.size else None
    return int(df[frame_col].iloc[on_hit[0]]), off_frame


# Optogenetic-LED "on"/"off" markers in the sensors-log ``OFM_Event`` column.
# The rig emits ``LIGHT_SOLID_ON`` / ``LIGHT_PULSE_ON`` (which toggles many
# thousands of times during a pulse train) plus manual / network triggers as
# "on"; ``LIGHT_OFF`` / ``LIGHT_PULSE_OFF`` mark the light going off.
_LIGHT_ON_RE = re.compile(r"^LIGHT_.*(?:_ON|_START|_TRIGGER)$", re.IGNORECASE)
_LIGHT_OFF_RE = re.compile(r"^LIGHT_(?:PULSE_)?OFF$", re.IGNORECASE)


# How far the sensors log's first row may sit outside the frames its frame log
# stamps before that frame log is taken to be on another clock (or cut short).
_FRAME_LOG_SLACK_NS = 2e9


def _frame_log_start_ns(sensors_csv: Path, first_event_ns: float) -> Optional[float]:
    """First valid ``SensorNs`` of the trial's frame log -- the video's t = 0 -- or None.

    The frame log is the sensors log's namesake in the same folder
    (``sensors_output_X.csv`` -> ``output_X.csv``); ``SensorNs`` stamps every
    video frame on the same monotonic clock as ``MonoNs``. It is trusted only
    when the sensors log's first row (``first_event_ns``) falls inside the
    frames it stamps, give or take 2 s. None for a missing, empty or unreadable
    frame log, one without a valid ``SensorNs``, or one that does not cover
    the sensors log.
    """
    name = sensors_csv.name
    if not name.lower().startswith("sensors_"):
        return None
    frame_log = sensors_csv.with_name(name[len("sensors_"):])
    try:
        df = pd.read_csv(frame_log, usecols=lambda c: c.strip().lower() == "sensorns")
    except (ValueError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        LOGGER.debug("Frame-log read failed for %s: %s", frame_log, exc)
        return None
    if df.shape[1] != 1:
        return None
    ns = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    ns = ns[ns > 0]
    if ns.empty:
        return None
    start_ns = float(ns.iloc[0])
    if not (start_ns - _FRAME_LOG_SLACK_NS <= first_event_ns <= float(ns.max()) + _FRAME_LOG_SLACK_NS):
        LOGGER.debug("Frame log %s does not cover sensors log %s; not timing by it", frame_log, sensors_csv)
        return None
    return start_ns


def _read_sensors_events(sensors_csv: Path) -> Optional[tuple["pd.Series", "pd.Series", float]]:
    """Return ``(mono_ns, events, start_ns)`` from a sensors CSV, or None.

    ``start_ns`` is the recording start: the ``RECORDING_START`` row when the
    log has one. Older rig code wrote no such row and started the log at its
    first event -- the odor or the light, 5-30 s into the video -- so there the
    trial's frame log gives the start (its first frame,
    :func:`_frame_log_start_ns`), and only without a usable frame log is it
    the earliest valid ``MonoNs`` in the file.
    """
    try:
        df = pd.read_csv(
            sensors_csv,
            usecols=lambda c: c.strip().lower() in {"monons", "ofm_event"},
        )
    except (ValueError, FileNotFoundError, OSError, pd.errors.EmptyDataError) as exc:
        LOGGER.debug("Sensors-log read failed for %s: %s", sensors_csv, exc)
        return None

    mono_col = next((c for c in df.columns if c.strip().lower() == "monons"), None)
    event_col = next((c for c in df.columns if c.strip().lower() == "ofm_event"), None)
    if mono_col is None or event_col is None or df.empty:
        return None

    mono = pd.to_numeric(df[mono_col], errors="coerce")
    events = df[event_col].astype(str).str.strip()

    start_mask = events.str.upper() == "RECORDING_START"
    start_vals = mono[start_mask & mono.notna()]
    if not start_vals.empty:
        start_ns = float(start_vals.iloc[0])
    else:
        valid = mono[mono.notna()]
        if valid.empty:
            return None
        earliest_ns = float(valid.min())
        frame_start_ns = _frame_log_start_ns(Path(sensors_csv), earliest_ns)
        start_ns = earliest_ns if frame_start_ns is None else frame_start_ns
    return mono, events, start_ns


def parse_light_on_seconds(sensors_csv: Path) -> Optional[float]:
    """First light-on time (seconds from recording start) from a sensors CSV.

    The Pi rig logs LED transitions in the ``OFM_Event`` column of
    ``sensors_output_*.csv`` with nanosecond ``MonoNs`` timestamps. The light
    pulses on/off many times within a trial, so we return the time of the
    *first* on-event (``LIGHT_SOLID_ON`` / ``LIGHT_PULSE_ON`` /
    ``LIGHT_PULSE_MANUAL_START`` / ``LIGHT_PULSE_NET_TRIGGER``) relative to the
    first ``RECORDING_START`` row (or, if that marker is absent, the frame
    log's first frame, else the earliest row; see :func:`_read_sensors_events`).
    Returns ``None`` when the file, columns, or any on-event is missing.
    """
    parsed = _read_sensors_events(sensors_csv)
    if parsed is None:
        return None
    mono, events, start_ns = parsed

    on_mask = events.str.match(_LIGHT_ON_RE) & mono.notna()
    on_vals = mono[on_mask]
    if on_vals.empty:
        return None

    return (float(on_vals.iloc[0]) - start_ns) / 1e9


def parse_light_window_seconds(sensors_csv: Path) -> tuple[Optional[float], Optional[float]]:
    """Return ``(light_on_s, light_off_s)`` from a sensors CSV.

    ``light_off_s`` is the first ``LIGHT_OFF``/``LIGHT_PULSE_OFF`` event that
    follows the first on-event -- for a pulse train, the end of its FIRST
    pulse (:func:`parse_light_span_seconds` gives the end of the whole train);
    ``None`` if no such event is logged (e.g. the trial was cut short before
    the rig logged the off transition).
    """
    parsed = _read_sensors_events(sensors_csv)
    if parsed is None:
        return None, None
    mono, events, start_ns = parsed

    on_mask = events.str.match(_LIGHT_ON_RE) & mono.notna()
    on_vals = mono[on_mask]
    if on_vals.empty:
        return None, None
    on_ns = float(on_vals.iloc[0])
    on_s = (on_ns - start_ns) / 1e9

    off_mask = events.str.match(_LIGHT_OFF_RE) & mono.notna() & (mono > on_ns)
    off_vals = mono[off_mask]
    off_s = (float(off_vals.iloc[0]) - start_ns) / 1e9 if not off_vals.empty else None
    return on_s, off_s


def parse_light_span_seconds(sensors_csv: Path) -> tuple[Optional[float], Optional[float]]:
    """Return ``(first_light_on_s, last_light_event_s)`` from a sensors CSV.

    Unlike :func:`parse_light_window_seconds` (first on -> first off), this
    spans a whole pulse train, which toggles ``LIGHT_PULSE_ON``/``_OFF`` many
    times: the light is *allowed* from the first on-event to the last light
    event of any kind. ``(None, None)`` when no light event is logged;
    ``(on, None)`` when the light was switched on but never logged off. The
    second value is cached as ``TrialMetadata.light_last_s``.
    """
    parsed = _read_sensors_events(sensors_csv)
    if parsed is None:
        return None, None
    mono, events, start_ns = parsed

    valid = mono.notna()
    on_vals = mono[events.str.match(_LIGHT_ON_RE) & valid]
    if on_vals.empty:
        return None, None
    on_ns = float(on_vals.iloc[0])
    off_vals = mono[events.str.match(_LIGHT_OFF_RE) & valid & (mono > on_ns)]
    if off_vals.empty:
        return (on_ns - start_ns) / 1e9, None
    last_ns = max(float(off_vals.max()), float(on_vals.max()))
    return (on_ns - start_ns) / 1e9, (last_ns - start_ns) / 1e9


def find_sensors_csv(
    *,
    sidecar_csv: Optional[Path] = None,
    batch_dir: Optional[Path] = None,
    trial_type: Optional[str] = None,
    trial_index: Optional[int] = None,
) -> Optional[Path]:
    """Locate the ``sensors_output_*.csv`` sibling for a trial.

    The sensors log is named ``sensors_`` + the frame-sidecar CSV name, so when
    the frame sidecar is known we derive it directly. Otherwise we glob the
    batch folder by ``(trial_type, trial_index)``.
    """
    if sidecar_csv is not None:
        candidate = sidecar_csv.with_name(f"sensors_{sidecar_csv.name}")
        if candidate.exists():
            return candidate
    if batch_dir is not None and batch_dir.is_dir() and trial_type and trial_index is not None:
        pattern = f"sensors_output_*_{trial_type.lower()}_{int(trial_index)}_*.csv"
        candidates = list(batch_dir.glob(pattern))
        if candidates:
            return max(candidates, key=lambda p: p.stat().st_mtime)
    return None


# ---------------------------------------------------------------------------
# Sidecar discovery
# ---------------------------------------------------------------------------

def _trial_stem(trial_dir: Path) -> str:
    """Return the cycle-stem used by the sidecar (``<batch>_<type>_<N>``).

    Example: trial folder ``may_15_batch_2_training_5`` → returns
    ``may_15_batch_2_training_5``. This is the substring that appears inside
    the sidecar filename right after ``output_``.
    """
    return trial_dir.name


def find_sidecar(trial_dir: Path) -> tuple[Optional[Path], Optional[Path]]:
    """Locate the sidecar ``.txt`` and its sibling ``.csv`` for ``trial_dir``.

    Searches the trial folder's parent (the batch folder) for files matching
    ``output_<trial_stem>_*.txt``. Returns ``(txt, csv)`` paths, either of
    which may be ``None`` if the rig did not produce it.
    """
    batch = trial_dir.parent
    stem = _trial_stem(trial_dir)
    pattern = f"output_{stem}_*"
    txts: list[Path] = []
    csvs: list[Path] = []
    for path in batch.glob(pattern):
        if not _SIDECAR_RE.match(path.name) and path.suffix.lower() != ".csv":
            continue
        if path.suffix.lower() == ".txt":
            txts.append(path)
        elif path.suffix.lower() == ".csv":
            csvs.append(path)
    # Prefer the most recently modified if duplicates exist.
    txt = max(txts, key=lambda p: p.stat().st_mtime) if txts else None
    csv = max(csvs, key=lambda p: p.stat().st_mtime) if csvs else None
    return txt, csv


def find_sidecar_by_label(
    batch_dir: Path,
    trial_type: str,
    trial_index: int,
) -> tuple[Optional[Path], Optional[Path]]:
    """Locate the sidecar pair when only ``(trial_type, trial_index)`` is known.

    Used by callers that hold an envelope-CSV path (e.g.
    ``<batch>/angle_distance_rms_envelope/training_10_citral_fly1_…csv``)
    instead of the per-trial folder. Globs the batch directory for files
    matching ``output_<…>_<trial_type>_<N>_*.{txt,csv}`` and returns the
    most-recent pair found.
    """
    if not batch_dir.is_dir() or not trial_type or trial_index is None:
        return None, None
    pattern = f"output_*_{trial_type.lower()}_{int(trial_index)}_*"
    txts: list[Path] = []
    csvs: list[Path] = []
    for path in batch_dir.glob(pattern):
        if path.name.startswith("sensors_"):
            continue
        if path.suffix.lower() == ".txt":
            txts.append(path)
        elif path.suffix.lower() == ".csv":
            csvs.append(path)
    txt = max(txts, key=lambda p: p.stat().st_mtime) if txts else None
    csv = max(csvs, key=lambda p: p.stat().st_mtime) if csvs else None
    return txt, csv


# ---------------------------------------------------------------------------
# Dataset / cycle inference
# ---------------------------------------------------------------------------

def infer_dataset_name(trial_dir: Path, known_datasets: Sequence[str]) -> str:
    """Return the dataset name from ``trial_dir`` by matching path components."""
    parts = set(trial_dir.parts)
    # exact match wins
    for ds in known_datasets:
        if ds in parts:
            return ds
    # case-insensitive fallback
    lower = {p.lower(): p for p in parts}
    for ds in known_datasets:
        if ds.lower() in lower:
            return ds
    # last resort: name of the directory just below the dataset roots
    # convention: <data_base>/<dataset>/<batch>/<trial>
    return trial_dir.parts[-3] if len(trial_dir.parts) >= 3 else ""


def _parse_cycle_name(cycle: str) -> tuple[Optional[str], Optional[int], Optional[str]]:
    if not cycle:
        return None, None, None
    m = _CYCLE_RE.match(cycle.strip())
    if not m:
        return None, None, None
    odor = m.group("odor")
    return m.group("type").lower(), int(m.group("index")), (canon_rig_odor_token(odor) if odor else odor)


def _odor_from_filename(path: Path) -> Optional[str]:
    """Pull the odor token out of ``output_<batch>_<type>_<N>_<Odor>_<ts>.<ext>``."""
    m = re.match(
        r"^output_.+?_(?:pretest|training|testing)_\d+_(?P<odor>[A-Za-z0-9._\-]+?)_\d{8}_\d{6}\.[a-z0-9]+$",
        path.name,
        re.IGNORECASE,
    )
    return canon_rig_odor_token(m.group("odor")) if m else None


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _cache_path(trial_dir: Path) -> Path:
    return trial_dir / CACHE_FILENAME


def _load_cache(trial_dir: Path, sidecar_mtime: Optional[float]) -> Optional[dict]:
    path = _cache_path(trial_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    cached_mtime = data.get("_sidecar_mtime")
    if sidecar_mtime is not None and cached_mtime != sidecar_mtime:
        return None
    if data.get("_schema_version") != _CACHE_SCHEMA_VERSION:
        return None
    return data


def _save_cache(trial_dir: Path, meta: TrialMetadata, sidecar_mtime: Optional[float]) -> None:
    payload = meta.to_dict()
    payload["_sidecar_mtime"] = sidecar_mtime
    payload["_schema_version"] = _CACHE_SCHEMA_VERSION
    try:
        _cache_path(trial_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        LOGGER.debug("Failed to write trial-meta cache for %s: %s", trial_dir, exc)


def _meta_from_cache(data: dict) -> TrialMetadata:
    return TrialMetadata(
        dataset=data["dataset"],
        batch=Path(data["batch"]),
        trial_dir=Path(data["trial_dir"]),
        cycle_name=data["cycle_name"],
        trial_index=int(data["trial_index"]),
        odor=data.get("odor"),
        trial_type=data["trial_type"],
        raw_trial_type=data.get("raw_trial_type", data["trial_type"]),
        n_frames=int(data["n_frames"]),
        fps=float(data["fps"]),
        odor_on_frame=(int(data["odor_on_frame"]) if data.get("odor_on_frame") is not None else None),
        odor_off_frame=(int(data["odor_off_frame"]) if data.get("odor_off_frame") is not None else None),
        sidecar_txt=(Path(data["sidecar_txt"]) if data.get("sidecar_txt") else None),
        sidecar_csv=(Path(data["sidecar_csv"]) if data.get("sidecar_csv") else None),
        source="cache",
        light_on_s=(float(data["light_on_s"]) if data.get("light_on_s") is not None else None),
        light_off_s=(float(data["light_off_s"]) if data.get("light_off_s") is not None else None),
        light_last_s=(float(data["light_last_s"]) if data.get("light_last_s") is not None else None),
    )


# ---------------------------------------------------------------------------
# Override resolution
# ---------------------------------------------------------------------------

def _apply_trial_type_override(raw: Optional[str], override: object) -> str:
    """Resolve final trial_type from raw label + dataset override.

    ``override`` may be a string ("testing"/"training") or any object whose
    ``trial_type_override`` attribute / key is set. Anything else means "keep
    the raw label". Raw label is folder-based when no sidecar exists.
    """
    if override is None:
        return (raw or "").lower()
    # Plain string
    if isinstance(override, str):
        if override.strip().lower() in ("training", "testing"):
            return override.strip().lower()
        return (raw or "").lower()
    # Dataclass / dict-like
    forced: Optional[str] = None
    if hasattr(override, "trial_type_override"):
        forced = getattr(override, "trial_type_override")
    elif isinstance(override, dict):
        forced = override.get("trial_type_override")
    if isinstance(forced, str) and forced.strip().lower() in ("training", "testing"):
        return forced.strip().lower()
    return (raw or "").lower()


def _override_odor_window(override: object) -> tuple[Optional[float], Optional[float]]:
    if override is None:
        return None, None
    if hasattr(override, "odor_on_s"):
        return getattr(override, "odor_on_s", None), getattr(override, "odor_off_s", None)
    if isinstance(override, dict):
        return override.get("odor_on_s"), override.get("odor_off_s")
    return None, None


def _fallback_trial_type_from_folder(trial_dir: Path) -> Optional[str]:
    m = re.search(r"(pretest|training|testing)", trial_dir.name, re.IGNORECASE)
    return m.group(1).lower() if m else None


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

def load_trial_metadata(
    trial_dir: Path,
    *,
    fps_default: float = 40.0,
    odor_on_s_default: float = 30.0,
    odor_off_s_default: float = 60.0,
    n_frames_fallback: Optional[int] = None,
    dataset_override: object = None,
    known_datasets: Sequence[str] = (),
    use_cache: bool = True,
    sidecar_pair: Optional[tuple[Optional[Path], Optional[Path]]] = None,
) -> TrialMetadata:
    """Return per-trial metadata, preferring sidecar over fallbacks.

    Parameters
    ----------
    trial_dir
        Path to the *per-trial* folder (e.g. ``.../may_15_batch_2_training_5``).
    fps_default, odor_on_s_default, odor_off_s_default
        Used only when no sidecar / no ActiveOFM data is available.
    n_frames_fallback
        Used when the sidecar is missing and the caller already knows the trial
        length (typically ``len(distances_csv)``).
    dataset_override
        A ``DatasetOverride`` dataclass / dict / plain string holding
        ``trial_type_override`` and optional ``odor_on_s`` / ``odor_off_s``.
    known_datasets
        Dataset names from ``cfg.datasets``; used to infer the dataset for
        ``trial_dir``.
    use_cache
        If True, read/write ``_trial_meta.json`` inside the trial folder so
        re-runs skip the sidecar parse.
    """
    trial_dir = Path(trial_dir).resolve()
    if not trial_dir.is_dir():
        raise FileNotFoundError(f"trial_dir does not exist: {trial_dir}")

    if sidecar_pair is not None:
        sidecar_txt, sidecar_csv = sidecar_pair
    else:
        sidecar_txt, sidecar_csv = find_sidecar(trial_dir)
    sidecar_mtime = sidecar_txt.stat().st_mtime if sidecar_txt else None

    if use_cache:
        cached = _load_cache(trial_dir, sidecar_mtime)
        if cached:
            try:
                return _meta_from_cache(cached)
            except (KeyError, TypeError) as exc:
                LOGGER.debug("Stale trial-meta cache at %s: %s", trial_dir, exc)

    dataset = infer_dataset_name(trial_dir, known_datasets)
    batch = trial_dir.parent

    # Default values
    cycle_name = ""
    trial_index: Optional[int] = None
    cycle_odor: Optional[str] = None
    raw_trial_type: Optional[str] = None
    n_frames: Optional[int] = None
    fps: Optional[float] = None
    odor_on_frame: Optional[int] = None
    odor_off_frame: Optional[int] = None
    source = "fallback"

    # --- Sidecar txt ---
    if sidecar_txt is not None:
        try:
            fields = parse_sidecar(sidecar_txt)
        except OSError as exc:
            LOGGER.warning("Cannot read sidecar %s: %s", sidecar_txt, exc)
            fields = {}
        cycle_name = fields.get("cycle_name", "")
        raw_trial_type, trial_index, cycle_odor = _parse_cycle_name(cycle_name)
        n_frames = _coerce_int(fields.get("total_frames_captured"))
        fps = _coerce_float(fields.get("achieved_frame_rate"))
        source = "sidecar"

    # --- Sidecar csv (ActiveOFM) ---
    if sidecar_csv is not None:
        on_f, off_f, _ = parse_active_ofm(sidecar_csv)
        odor_on_frame = on_f
        odor_off_frame = off_f

    # --- Filename fallback for odor ---
    if not cycle_odor and sidecar_txt is not None:
        cycle_odor = _odor_from_filename(sidecar_txt)
    if not cycle_odor and sidecar_csv is not None:
        cycle_odor = _odor_from_filename(sidecar_csv)

    # --- Folder fallback for trial type ---
    if not raw_trial_type:
        raw_trial_type = _fallback_trial_type_from_folder(trial_dir)
    if trial_index is None:
        m = re.search(r"(?:pretest|training|testing)_(\d+)", trial_dir.name, re.IGNORECASE)
        if m:
            trial_index = int(m.group(1))

    # --- Fallbacks for length / fps ---
    if fps is None or fps <= 0:
        fps = float(fps_default)
    if n_frames is None or n_frames <= 0:
        if n_frames_fallback is not None and n_frames_fallback > 0:
            n_frames = int(n_frames_fallback)
        else:
            # Assume the historical 90 s trial when the rig produced no sidecar
            # and the caller did not pass an actual frame count.
            n_frames = int(round((odor_off_s_default + odor_on_s_default) * fps))

    # --- Optogenetic light times from the sensors log ---
    # Uses the *raw* (filename) trial type, since the sensors filename mirrors
    # the rig cycle name, not any dataset trial_type override.
    sensors_csv = find_sensors_csv(
        sidecar_csv=sidecar_csv,
        batch_dir=batch,
        trial_type=raw_trial_type,
        trial_index=trial_index,
    )
    light_on_s = light_off_s = light_last_s = None
    if sensors_csv is not None:
        light_on_s, light_off_s = parse_light_window_seconds(sensors_csv)
        light_last_s = parse_light_span_seconds(sensors_csv)[1]

    # --- Odor window fallbacks: dataset override -> light-only probe -> config defaults ---
    if odor_on_frame is None or odor_off_frame is None:
        override_on_s, override_off_s = _override_odor_window(dataset_override)
        on_s = override_on_s if override_on_s is not None else odor_on_s_default
        off_s = override_off_s if override_off_s is not None else odor_off_s_default
        # A light-only probe delivers no odor, so the frame log has no window;
        # its stimulus is the light (only in the sensors log). Matched by label
        # only: an odor trial whose frame log lacks the valve keeps the default.
        if (odor_on_frame is None and override_on_s is None and override_off_s is None
                and light_on_s is not None and cycle_odor
                and _LIGHT_ONLY_RE.fullmatch(str(cycle_odor).strip())):
            on_s = light_on_s
            light_end = light_last_s if light_last_s is not None else light_off_s
            off_s = light_end if light_end is not None else n_frames / fps
        if odor_on_frame is None:
            odor_on_frame = int(round(on_s * fps))
        if odor_off_frame is None:
            odor_off_frame = int(round(off_s * fps))

    # Clamp to trial length to avoid nonsensical windows
    odor_on_frame = max(0, min(int(odor_on_frame), n_frames - 1))
    odor_off_frame = max(odor_on_frame + 1, min(int(odor_off_frame), n_frames))

    trial_type = _apply_trial_type_override(raw_trial_type, dataset_override)
    if not trial_type:
        trial_type = "testing"  # safest default; matches historical pipeline behaviour

    meta = TrialMetadata(
        dataset=dataset,
        batch=batch,
        trial_dir=trial_dir,
        cycle_name=cycle_name or (f"{raw_trial_type}_{trial_index}" if raw_trial_type and trial_index else trial_dir.name),
        trial_index=int(trial_index) if trial_index is not None else 0,
        odor=cycle_odor,
        trial_type=trial_type,
        raw_trial_type=(raw_trial_type or "").lower(),
        n_frames=int(n_frames),
        fps=float(fps),
        odor_on_frame=int(odor_on_frame),
        odor_off_frame=int(odor_off_frame),
        sidecar_txt=sidecar_txt,
        sidecar_csv=sidecar_csv,
        source=source,
        light_on_s=light_on_s,
        light_off_s=light_off_s,
        light_last_s=light_last_s,
    )

    if use_cache:
        _save_cache(trial_dir, meta, sidecar_mtime)

    return meta
