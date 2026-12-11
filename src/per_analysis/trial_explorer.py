"""S: the explorer's data adapter (plan S Task 2).

Turns branch 0's ``coupling_data`` tables into JSON payloads: filters and facets, the list, one trial, and
a group of trials pooled. It runs no tests and makes no inferences. The Sensitivity pre / post / pooled
sets (user decision D1) come from ``coupling_data.sensitivity_set_mask``, read at call time.
"""
from __future__ import annotations

import errno
import fnmatch
import functools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
from datetime import datetime
from fractions import Fraction
from urllib.parse import quote
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import coupling_data as cd
from . import fig_style
from . import tuck_data
from .local_http import GuardedHandler, GuardedServer, HTTPError
from .abdomen_odor import bin_rows
from .config import RAW_ROOTS

DEFAULT_PORT = 8790
OUT_DIR = tuck_data.RESULTS_ROOT / "S_trial_explorer"
NOTES_CSV = OUT_DIR / "explorer_notes.csv"


class Signal(NamedTuple):
    key: str
    label: str
    unit: str
    entity: str
    stat: str


SIGNALS = (
    Signal("per_eu", "PER: proboscis above rest", "eye widths", "per", "mean"),
    Signal("abd_bend_rel", "abdomen bend from pre-odor rest", "deg", "abd", "median"),
    Signal("abd_dist", "abdomen tip distance from resting tip", "eye widths", "abd", "median"),
    Signal("abd_speed", "abdomen speed", "deg/s", "abd", "median"),
)
SIGNAL_KEYS = tuple(s.key for s in SIGNALS)
_SIGNAL = {s.key: s for s in SIGNALS}

FILTER_FIELDS = ("cohort", "group", "dataset", "odor", "phase", "sens_set", "fly", "score", "responded",
                 "tuck", "flag")
TUCK_CLASSES = (("onset", "tuck at odor onset (0–3 s)"), ("odor", "tuck later in the odor"),
                ("other", "tuck outside the odor"), ("none", "no tuck"))
LIST_COLUMNS = ("trial_key", "cohort", "group", "dataset", "fly_id", "phase", "trial_num", "trial_pos", "odor",
                "odor_label", "score", "responded", "human_score", "tuck", "has_abdomen", "flag")
REQUIRED_COLUMNS = ("trial_key", "cohort", "dataset", "batch", "fly_number", "fly_id", "phase", "trial_num",
                    "trial_pos", "odor", "odor_label", "odor_on_s", "odor_dur_s", "fps", "group", "score",
                    "responded", "human_score", "has_abdomen", "abdomen_unusable", "tuck_onset", "tuck_odor")

MIN_FLIES = 8
MIN_TRIALS = 20
GROUP_BIN = 4
MAX_TRACES_DEFAULT = 40
MAX_TRACES_CAP = 200

CAVEAT_MIXED = "mixes cohorts: {labels}: descriptive only"
CAVEAT_PRE_NAIVE = "starved, after training vs unstarved, naive"

_PHASE_ORDER = ("pretest", "testing")


# --- JSON helpers -----------------------------------------------------------------------------------
def json_safe(obj):
    """NaN, ±inf, NA and None -> None; numpy scalars and arrays -> Python; Timestamps -> ISO strings."""
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def trace_list(a: np.ndarray, ndigits: int = 4) -> list:
    """A 1-D array as a list rounded to ``ndigits``, NaN and ±inf as None."""
    a = np.asarray(a, float)
    out = np.round(a, ndigits).tolist()
    bad = ~np.isfinite(a)
    if bad.any():
        for i in np.flatnonzero(bad):
            out[i] = None
    return out


# --- tuck class -------------------------------------------------------------------------------------
def tuck_class(trials: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """``onset`` > ``odor`` > ``other`` (any tuck event) > ``none``, per trial."""
    has_tuck = set(events.loc[events["kind"] == "tuck", "trial_key"]) if len(events) else set()
    on = trials["tuck_onset"].fillna(False).astype(bool).to_numpy()
    od = trials["tuck_odor"].fillna(False).astype(bool).to_numpy()
    other = trials["trial_key"].isin(has_tuck).to_numpy()
    out = np.where(on, "onset", np.where(od, "odor", np.where(other, "other", "none")))
    return pd.Series(out, index=trials.index, dtype=object)


# --- motifs -----------------------------------------------------------------------------------------
def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def load_motifs(path: Path | None, names_path: Path | None = None) -> pd.DataFrame | None:
    """Motif segments ``trial_key, start_s, end_s, motif, name`` or ``None`` when the file is absent.

    Reads the explorer's own schema (``start_s``, ``end_s``) or P's ``P_runs.parquet`` (ruling R1:
    ``start_s = onset_s``, ``end_s = onset_s + dur_s``). Names come from the table's ``name`` column, else
    from ``names_path`` (``P_motifs.csv``: ``motif, name``) joined by motif id, else the id itself.
    """
    if path is None or not Path(path).exists():
        return None
    df = _read_table(Path(path))
    if "start_s" not in df.columns and {"onset_s", "dur_s"} <= set(df.columns):
        df = df.assign(start_s=df["onset_s"].astype(float),
                       end_s=df["onset_s"].astype(float) + df["dur_s"].astype(float))
    for col in ("trial_key", "start_s", "end_s", "motif"):
        if col not in df.columns:
            raise ValueError(f"motif table {path} is missing column '{col}'")
    out = pd.DataFrame({"trial_key": df["trial_key"].astype(str), "start_s": df["start_s"].astype(float),
                        "end_s": df["end_s"].astype(float), "motif": df["motif"].astype(str)})
    if "name" in df.columns:
        out["name"] = df["name"].astype(str)
    else:
        names = {}
        if names_path is not None and Path(names_path).exists():
            nt = _read_table(Path(names_path))
            if {"motif", "name"} <= set(nt.columns):
                names = dict(zip(nt["motif"].astype(str), nt["name"].astype(str)))
        out["name"] = out["motif"].map(lambda m: names.get(m, m))
    return out.reset_index(drop=True)


MOTIFS_PATH = tuck_data.RESULTS_ROOT / "_data" / "P_runs.parquet"            # P's own outputs, read-only (ruling R1)
MOTIF_NAMES_PATH = tuck_data.RESULTS_ROOT / "P_motifs" / "P_motifs.csv"


def motif_status(motifs: pd.DataFrame | None, path: Path | None, names_path: Path | None = None) -> str:
    """One line saying whether the motif overlay is on, for ``/api/config``, the trial view and the serve banner."""
    if motifs is None:
        return f"motif overlay off: P's files not found ({path})" if path is not None else \
            "motif overlay off: no motif file given"
    n = len(motifs)
    msg = f"motif overlay on: {n} segment{'s' if n != 1 else ''}" + (f" from {path}" if path is not None else "")
    if names_path is not None and not Path(names_path).exists() and (motifs["name"] == motifs["motif"]).all():
        msg += f" (names file not found, motif ids shown: {names_path})"
    return msg


def _motif_sort_key(m: str):
    return (0, int(m), "") if m.lstrip("-").isdigit() else (1, 0, m)


# --- the data ---------------------------------------------------------------------------------------
@dataclass
class ExplorerData:
    trials: pd.DataFrame
    traces: dict
    events: pd.DataFrame
    motifs: pd.DataFrame | None = None
    raw_roots: tuple | None = None
    abdomen_root: Path | None = None
    motif_status: str = ""
    _static: pd.DataFrame = field(default=None, init=False, repr=False)
    _video_cache: dict = field(default_factory=dict, init=False, repr=False)
    _video_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _pos: dict = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_frames(cls, trials, traces: Mapping, events, *, motifs=None, raw_roots=None, abdomen_root=None,
                    motif_status_text: str | None = None):
        missing = [c for c in REQUIRED_COLUMNS if c not in trials.columns]
        if missing:
            raise ValueError(f"trial table is missing columns {missing}")
        t = trials.sort_values("trial_key").reset_index(drop=True)
        pos = {str(k): i for i, k in enumerate(traces["keys"])}
        absent = [k for k in t["trial_key"] if k not in pos]
        if absent:
            raise ValueError(f"{len(absent)} trial keys without traces, e.g. {absent[0]}")
        sel = np.array([pos[k] for k in t["trial_key"]], dtype=int)
        tr = {"keys": np.array(t["trial_key"].tolist(), dtype=str),
              "t": np.asarray(traces["t"]) if "t" in traces else cd.T.copy()}
        for s in SIGNAL_KEYS:
            if s not in traces:
                raise ValueError(f"traces are missing signal {s!r}")
            tr[s] = np.asarray(traces[s])[sel]
        ev = events[events["trial_key"].isin(set(t["trial_key"]))].reset_index(drop=True)
        self = cls(t, tr, ev, motifs, tuple(raw_roots) if raw_roots is not None else None, abdomen_root,
                   motif_status_text if motif_status_text is not None else motif_status(motifs, None))
        self._pos = {k: i for i, k in enumerate(t["trial_key"])}
        self._static = _static_facets(t, ev)
        return self

    @classmethod
    def load(cls, cohorts: Sequence[str] | None = None, *, motifs_path: Path | None = None,
             motif_names_path: Path | None = None):
        d = Path(cd.DATA_DIR)
        if not all((d / f).exists() for f in ("coupling_trials.parquet", "coupling_traces.npz",
                                              "coupling_events.parquet")):
            raise SystemExit(f"coupling data not built in {d}: run scripts/analysis/per_coupling_data.py build")
        trials = cd.load_trials(cohorts)
        traces = cd.load_traces(keys=trials["trial_key"].tolist(), signals=list(SIGNAL_KEYS))
        events = cd.load_events()
        events = events[events["trial_key"].isin(set(trials["trial_key"]))]
        motifs = load_motifs(motifs_path, motif_names_path)
        return cls.from_frames(trials, traces, events, motifs=motifs,
                               motif_status_text=motif_status(motifs, motifs_path, motif_names_path))

    def row(self, key: str) -> int:
        try:
            return self._pos[key]
        except KeyError:
            raise KeyError(key) from None


def _score_text(s) -> str:
    return "unscored" if pd.isna(s) else str(int(s))


def _static_facets(trials: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=trials.index)
    for c in ("cohort", "group", "dataset", "odor", "phase"):
        f[c] = trials[c].astype(str)
    f["fly"] = trials["fly_id"].astype(str)
    f["score"] = [_score_text(s) for s in trials["score"]]
    f["responded"] = ["unscored" if pd.isna(r) else ("yes" if bool(r) else "no") for r in trials["responded"]]
    f["tuck"] = tuck_class(trials, events)
    return f


def facet_frame(data: ExplorerData, notes: Mapping[str, dict] | None = None) -> pd.DataFrame:
    f = data._static.copy()
    notes = notes or {}
    f["flag"] = [(notes.get(k) or {}).get("flag") or "none" for k in data.trials["trial_key"]]
    return f


# --- Sensitivity sets (D1) --------------------------------------------------------------------------
def _pretest_cohorts(trials: pd.DataFrame) -> list:
    return [c for c in trials["cohort"].unique() if c in cd.COHORTS and "pretest" in cd.COHORTS[c].phases]


def sens_set_mask(trials: pd.DataFrame, which: str) -> np.ndarray:
    """Rows of cohorts without a pre-test (all their testing trials) OR the shared selector's rows."""
    if which not in cd.SENSITIVITY_SETS:
        raise ValueError(f"unknown Sensitivity set {which!r}; expected one of {tuple(cd.SENSITIVITY_SETS)}")
    pre = _pretest_cohorts(trials)
    if not pre:
        return np.ones(len(trials), bool)
    no_pre = ~trials["cohort"].isin(pre).to_numpy()
    sel = np.asarray(cd.sensitivity_set_mask(trials, which, cohorts=tuple(pre)), bool)
    return no_pre | sel


# --- filters ----------------------------------------------------------------------------------------
def parse_filters(query: Mapping[str, list], extra: Collection[str] = ()) -> dict:
    out = {}
    for name, vals in query.items():
        if name in extra:
            continue
        if name not in FILTER_FIELDS:
            raise ValueError(f"unknown filter '{name}'")
        out[name] = set(vals)
    return out


def filter_mask(data: ExplorerData, filters: Mapping[str, set], notes=None) -> np.ndarray:
    mask = np.ones(len(data.trials), bool)
    if not filters:
        return mask
    f = facet_frame(data, notes) if any(k != "sens_set" for k in filters) else None
    for name, vals in filters.items():
        if name == "sens_set":
            m = np.zeros(len(mask), bool)
            for w in vals:
                m |= sens_set_mask(data.trials, w)
            mask &= m
        else:
            mask &= f[name].isin(vals).to_numpy()
    return mask


def facets(data: ExplorerData, notes=None) -> dict:
    f = facet_frame(data, notes)
    out = {}
    for name in FILTER_FIELDS:
        if name == "sens_set":
            if not _pretest_cohorts(data.trials):
                out[name] = []
                continue
            out[name] = [{"value": w, "label": cd.SENSITIVITY_SET_LABELS[w],
                          "n_trials": int(sens_set_mask(data.trials, w).sum())} for w in cd.SENSITIVITY_SETS]
            continue
        counts = f[name].value_counts()
        labels = {}
        if name == "cohort":
            labels = {c: cd.COHORTS[c].label for c in counts.index if c in cd.COHORTS}
        elif name == "odor":
            labels = dict(zip(data.trials["odor"].astype(str), data.trials["odor_label"].astype(str)))
        elif name == "tuck":
            labels = dict(TUCK_CLASSES)
        out[name] = [{"value": v, "label": labels.get(v, v), "n_trials": int(counts[v])}
                     for v in sorted(counts.index)]
    return out


# --- payloads ---------------------------------------------------------------------------------------
def _counts(tr: pd.DataFrame) -> dict:
    return {"n_trials": int(len(tr)), "n_flies": int(tr["fly_id"].nunique())}


def composition(trials: pd.DataFrame) -> dict:
    by_cohort = {}
    names = [c for c in cd.COHORTS if c in set(trials["cohort"])]
    names += sorted(set(trials["cohort"]) - set(names))
    for c in names:
        by_cohort[c] = _counts(trials[trials["cohort"] == c])
    present = set(trials["phase"])
    phases = [p for p in _PHASE_ORDER if p in present] + sorted(present - set(_PHASE_ORDER))
    by_phase = {p: _counts(trials[trials["phase"] == p]) for p in phases}
    pre_c = [c for c in names if c in cd.COHORTS and "pretest" in cd.COHORTS[c].phases]
    sel = trials[trials["cohort"].isin(pre_c)]["phase"]
    has_pre, has_post = bool((sel == "pretest").any()), bool((sel == "testing").any())
    which = "pooled" if has_pre and has_post else "pre" if has_pre else "post" if has_post else None
    sens = None if which is None else {"value": which, "label": cd.SENSITIVITY_SET_LABELS[which]}
    return {**_counts(trials), "by_cohort": by_cohort, "by_phase": by_phase, "sens_set": sens}


def list_payload(data: ExplorerData, mask, notes=None) -> dict:
    mask = np.asarray(mask, bool)
    sel = data.trials[mask]
    f = facet_frame(data, notes)[mask]
    rows = []
    for (_, r), (_, fr) in zip(sel.iterrows(), f.iterrows()):
        d = {c: r[c] for c in LIST_COLUMNS if c in sel.columns}
        d["tuck"], d["flag"] = fr["tuck"], fr["flag"]
        rows.append(d)
    return json_safe({**composition(sel), "rows": rows})


def _events_of(data: ExplorerData, key: str) -> list:
    ev = data.events[data.events["trial_key"] == key].sort_values("onset_s", kind="stable")
    return [{c: r[c] for c in ev.columns if c != "trial_key"} for _, r in ev.iterrows()]


def _motif_lanes(data: ExplorerData) -> list:
    if data.motifs is None or not len(data.motifs):
        return []
    first = data.motifs.drop_duplicates("motif").set_index("motif")["name"].to_dict()
    return [{"motif": m, "name": first[m]} for m in sorted(first, key=_motif_sort_key)]


def trial_payload(data: ExplorerData, key: str) -> dict:
    i = data.row(key)
    r = data.trials.iloc[i]
    meta = {c: r[c] for c in data.trials.columns}
    meta["tuck"] = data._static["tuck"].iloc[i]
    motifs = []
    if data.motifs is not None:
        m = data.motifs[data.motifs["trial_key"] == key].sort_values(["start_s", "end_s"])
        motifs = [{"start_s": x.start_s, "end_s": x.end_s, "motif": x.motif, "name": x.name}
                  for x in m.itertuples()]
    return json_safe({
        "key": key, "meta": meta,
        "time": {"t_start": float(cd.T[0]), "dt": 1.0 / cd.FPS, "n": cd.N_FRAMES},
        "odor": {"nominal_s": cd.COHORTS[r["cohort"]].odor_s, "measured_s": r["odor_dur_s"]},
        "signals": {s: trace_list(data.traces[s][i]) for s in SIGNAL_KEYS},
        "events": _events_of(data, key), "motifs": motifs, "motif_lanes": _motif_lanes(data)})


def _pooled(B: np.ndarray, stat: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if B.shape[0] == 0:
            return np.full(B.shape[1], np.nan)
        return np.nanmedian(B, axis=0) if stat == "median" else np.nanmean(B, axis=0)


def group_payload(data: ExplorerData, mask, *, max_traces: int = MAX_TRACES_DEFAULT, seed: int = 0) -> dict:
    mask = np.asarray(mask, bool)
    idx = np.flatnonzero(mask)
    sel = data.trials.iloc[idx]
    comp = composition(sel)
    nb = cd.N_FRAMES // GROUP_BIN
    t = cd.T[: nb * GROUP_BIN].reshape(nb, GROUP_BIN).mean(1)

    durs = sel["cohort"].map(lambda c: cd.COHORTS[c].odor_s).value_counts().sort_index()
    odor_durations = [{"s": float(s), "n_trials": int(n)} for s, n in durs.items()]

    caveats = []
    cohorts = [c for c in cd.COHORTS if c in comp["by_cohort"]]
    if len(comp["by_cohort"]) > 1:
        caveats.append(CAVEAT_MIXED.format(labels=", ".join(cd.COHORTS[c].label for c in cohorts)))
    no_pre = sel["cohort"].map(lambda c: c in cd.COHORTS and "pretest" not in cd.COHORTS[c].phases)
    unstarved = sel["cohort"].map(lambda c: c in cd.COHORTS and not cd.COHORTS[c].starved)
    if ((no_pre & (sel["phase"] == "testing")).any() and (unstarved & (sel["phase"] == "pretest")).any()):
        caveats.append(CAVEAT_PRE_NAIVE)

    k = min(int(max_traces), MAX_TRACES_CAP, len(idx))
    shown = np.sort(np.random.default_rng(seed).choice(len(idx), size=k, replace=False)) if k > 0 else \
        np.array([], dtype=int)
    signals = {}
    flies = sel["fly_id"].to_numpy()
    for s in SIGNALS:
        B = bin_rows(data.traces[s.key][idx], GROUP_BIN, "mean") if len(idx) else np.empty((0, nb))
        ok = np.isfinite(B).any(axis=1) if len(idx) else np.array([], bool)
        n_tr, n_fl = int(ok.sum()), int(len(set(flies[ok])))
        signals[s.key] = {"stat": s.stat, "summary": trace_list(_pooled(B, s.stat)),
                          "traces": [trace_list(B[j]) for j in shown], "n_trials": n_tr, "n_flies": n_fl,
                          "underpowered": n_fl < MIN_FLIES or n_tr < MIN_TRIALS}
    return json_safe({**comp, "t": trace_list(t, 5), "odor_durations": odor_durations, "caveats": caveats,
                      "underpowered": comp["n_flies"] < MIN_FLIES or comp["n_trials"] < MIN_TRIALS,
                      "keys_shown": [sel["trial_key"].iloc[j] for j in shown], "signals": signals})


# --- video: lookup, container-rate sync, crop box (plan S Task 3) -----------------------------------------
VIDEO_GLOB = "output_*_{phase}_{num}_*.mp4"       # the same glob as tuck_review._video_for (ruling R2)
FFPROBE_TIMEOUT_S = 20


@functools.lru_cache(maxsize=512)
def _listing(directory: str) -> tuple:
    try:
        return tuple(sorted(os.listdir(directory)))
    except OSError:
        return ()


def find_video(dataset: str, batch: str, phase: str, trial_num: int, roots: Sequence[Path] | None = None):
    """``(path, n_candidates)``: the FIRST SORTED matching mp4 in the first root that has any, else ``(None, 0)``.

    Ruling R2: the same rule as ``tuck_review._video_for``, which is called read-only for the default roots;
    explicit roots (tests, ``ExplorerData.raw_roots``) apply the identical rule. ``n_candidates`` counts the
    matches in the chosen root.
    """
    pattern = VIDEO_GLOB.format(phase=phase, num=int(trial_num))
    use_roots = tuple(RAW_ROOTS) if roots is None else tuple(roots)
    for root in use_roots:
        d = Path(root) / dataset / batch
        hits = [d / n for n in _listing(str(d)) if fnmatch.fnmatchcase(n, pattern)]
        if hits:
            if roots is None:
                from . import tuck_review
                return tuck_review._video_for(dataset, batch, phase, int(trial_num)), len(hits)
            return hits[0], len(hits)
    return None, 0


def _ffprobe() -> str:
    return shutil.which("ffprobe") or str(Path(sys.executable).with_name("ffprobe"))


def video_info(path: Path) -> dict | None:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return _video_info_cached(str(path), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=1024)
def _video_info_cached(path: str, _size: int, _mtime_ns: int) -> dict | None:
    try:
        out = subprocess.run(
            [_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames", "-of", "json", path],
            capture_output=True, text=True, timeout=FFPROBE_TIMEOUT_S, check=True)
        st = json.loads(out.stdout)["streams"][0]
        rate = st.get("avg_frame_rate") or "0/0"
        if Fraction(rate) == 0:
            rate = st.get("r_frame_rate") or "0/0"
        fps = float(Fraction(rate))
        if not fps > 0:
            return None
        nb = st.get("nb_frames")
        return {"width": int(st["width"]), "height": int(st["height"]), "video_fps": fps,
                "n_frames": int(nb) if nb not in (None, "N/A", "") else None}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, ZeroDivisionError):
        return None


def sync_params(odor_on_s: float, fps: float, video_fps: float | None) -> dict:
    """Plot time t -> video time ``t0 + t * rate`` (frame k of production is frame k of the video)."""
    onset_frame = int(round(odor_on_s * fps))
    vf = fps if video_fps is None else video_fps
    return {"onset_frame": onset_frame, "t0": (onset_frame + 0.5) / vf, "rate": fps / vf,
            "approximate": video_fps is None}


def naive_drift_s(onset_frame: int, fps: float, video_fps: float, t_end_s: float = cd.POST_S) -> float:
    return (onset_frame + t_end_s * fps) * (1 / video_fps - 1 / fps)


def crop_box(points: Sequence[tuple[float, float]], frame_w: int, frame_h: int, *, pad: float = 60.0,
             min_side: float = 300.0) -> dict | None:
    pts = [(float(x), float(y)) for x, y in points if math.isfinite(x) and math.isfinite(y)]
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    side = math.ceil(max(max(xs) - min(xs) + 2 * pad, max(ys) - min(ys) + 2 * pad, min_side))
    side = int(min(side, frame_w, frame_h))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    x0 = int(min(max(round(cx - side / 2), 0), frame_w - side))
    y0 = int(min(max(round(cy - side / 2), 0), frame_h - side))
    return {"x0": x0, "y0": y0, "side": side}


def _med(a) -> float:
    a = np.asarray(a, float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else math.nan


def fly_points(dataset, batch, phase, trial_num, fly_number, *, raw_roots, abdomen_root) -> list:
    """Eye, proboscis tip, then (when a geometry table matches the eye) abdomen centre and tip: medians."""
    from .abdomen_coupling import match_geometry_fly
    dp = tuck_data.distances_path(dataset, batch, phase, int(trial_num), str(fly_number), roots=raw_roots)
    if dp is None:
        return []
    d = tuck_data.read_signals(dp)
    eye = (_med(d["eye_live_x"].fillna(d["x_class0"])), _med(d["eye_live_y"].fillna(d["y_class0"])))
    pts = [eye, (_med(d["x_class1"]), _med(d["y_class1"]))]
    gdir = Path(abdomen_root) / dataset / batch / "geometry" / Path(dp).parent.name
    g = match_geometry_fly(eye, gdir, fly_number)
    if g is not None:
        try:
            gt = pd.read_parquet(g, columns=["abdomen_x", "abdomen_y", "tip_x", "tip_y"])
            pts += [(_med(gt["abdomen_x"]), _med(gt["abdomen_y"])), (_med(gt["tip_x"]), _med(gt["tip_y"]))]
        except Exception:  # noqa: BLE001 - an unreadable geometry table just drops those points
            pass
    return [p for p in pts if math.isfinite(p[0]) and math.isfinite(p[1])]


def video_block(data: ExplorerData, key: str) -> dict:
    with data._video_lock:
        hit = data._video_cache.get(key)
    if hit is not None:
        return hit
    r = data.trials.iloc[data.row(key)]
    roots = tuple(RAW_ROOTS if data.raw_roots is None else data.raw_roots)
    path, n = find_video(r["dataset"], r["batch"], r["phase"], int(r["trial_num"]), roots)
    if path is None:
        out = {"available": False, "reason": "no video for this trial in " + ", ".join(str(x) for x in roots)}
    else:
        info = video_info(path)
        if info is None:
            out = {"available": False, "reason": f"video file unreadable (ffprobe failed): {path.name}"}
        else:
            abd = data.abdomen_root if data.abdomen_root is not None else tuck_data.ABDOMEN_ROOT
            pts = fly_points(r["dataset"], r["batch"], r["phase"], int(r["trial_num"]), r["fly_number"],
                             raw_roots=roots, abdomen_root=abd)
            out = {"available": True, "url": "/video?key=" + quote(key, safe=""), "file": path.name,
                   "n_candidates": n, "width": info["width"], "height": info["height"],
                   "video_fps": info["video_fps"], "n_frames": info["n_frames"],
                   "sync": sync_params(float(r["odor_on_s"]), float(r["fps"]), info["video_fps"]),
                   "crop": crop_box(pts, info["width"], info["height"])}
    with data._video_lock:
        data._video_cache[key] = out
    return out


# --- notes, config and the server (plan S Task 4) ---------------------------------------------------------
FLAGS = ("", "interesting", "tracking issue", "video issue", "revisit")
MAX_NOTE_CHARS = 2000
NOTES_COLUMNS = ("trial_key", "flag", "note", "updated")

TRIAL_TITLE = "One trial: proboscis (PER) and abdomen around odor onset, with the video"
GROUP_TITLE = "Selected trials pooled: mean PER and median abdomen around odor onset"
DATA_RULES = "unflagged flies; no light trials; Sensitivity flies in the day window only"

_HERE = Path(__file__).parent
_NO_NOTE = {"flag": "", "note": "", "updated": ""}


class NotesStore:
    """Per-trial notes in one CSV. The file is the only state: every save re-reads it, changes one row and
    writes every other row back unchanged (it is shared with other sessions, rebuilds and Phase C)."""

    def __init__(self, path: Path, valid_keys: Collection[str]):
        self.path = Path(path)
        self.valid_keys = frozenset(valid_keys)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write(pd.DataFrame(columns=list(NOTES_COLUMNS)))

    def _read(self) -> pd.DataFrame:
        df = pd.read_csv(self.path, dtype=str, keep_default_na=False)
        for c in NOTES_COLUMNS:
            if c not in df.columns:
                df[c] = ""
        return df[list(NOTES_COLUMNS)]

    def _write(self, df: pd.DataFrame) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
                df.to_csv(fh, index=False)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def all(self) -> dict:
        df = self._read()
        return {r.trial_key: {"flag": r.flag, "note": r.note, "updated": r.updated}
                for r in df.itertuples(index=False)}

    def get(self, key: str) -> dict:
        return dict(self.all().get(key, _NO_NOTE))

    def save(self, key: str, flag: str, note: str) -> dict:
        if not isinstance(key, str) or not isinstance(flag, str) or not isinstance(note, str):
            raise TypeError("key, flag and note must be strings")
        if key not in self.valid_keys:
            raise ValueError(f"unknown trial key {key!r}")
        if flag not in FLAGS:
            raise ValueError(f"unknown flag {flag!r}; expected one of {FLAGS}")
        if len(note) > MAX_NOTE_CHARS:
            raise ValueError(f"note longer than {MAX_NOTE_CHARS} characters")
        with self._lock:
            df = self._read()
            df = df[df["trial_key"] != key]
            row = {"flag": flag, "note": note, "updated": datetime.now().isoformat(timespec="seconds")}
            if flag or note:
                df = pd.concat([df, pd.DataFrame([{"trial_key": key, **row}])], ignore_index=True)
            else:
                row = dict(_NO_NOTE)
            self._write(df)
        return row


def config_payload() -> dict:
    colors = {"per": fig_style.PER, "abd": fig_style.ABD, "text": fig_style.TEXT, "text2": fig_style.TEXT2,
              "null": fig_style.NULL, "odor": fig_style.ODOR_SHADE}
    return {"colors": colors,
            "titles": {"trial": TRIAL_TITLE, "group": GROUP_TITLE, "data_rules": DATA_RULES},
            "signals": [s._asdict() for s in SIGNALS],
            "window": [float(cd.T[0]), float(cd.POST_S)], "fps": cd.FPS, "flags": list(FLAGS),
            "floor": {"min_flies": MIN_FLIES, "min_trials": MIN_TRIALS},
            "filters": list(FILTER_FIELDS), "tuck_classes": [{"value": v, "label": l} for v, l in TUCK_CLASSES]}


def video_file(data: ExplorerData, key: str):
    """``(path, reason)``: the file the ``/video`` route serves, or ``(None, why not)``."""
    blk = video_block(data, key)
    if not blk["available"]:
        return None, blk["reason"]
    r = data.trials.iloc[data.row(key)]
    roots = RAW_ROOTS if data.raw_roots is None else data.raw_roots
    path, _ = find_video(r["dataset"], r["batch"], r["phase"], int(r["trial_num"]), roots)
    return (path, "") if path is not None else (None, "video file vanished")


def _one(query: Mapping, name: str) -> str | None:
    v = query.get(name)
    return v[0] if v else None


class ExplorerHandler(GuardedHandler):
    def _send(self, obj, status: int = 200) -> None:
        self.send_json(status, json_safe(obj))

    def route_get(self, path: str, query: dict) -> None:
        srv = self.server
        data, notes = srv.explorer, srv.notes
        if path == "/":
            self.send_html((_HERE / "explorer.html").read_bytes())
        elif path == "/static/explorer_core.js":
            self.send_file(_HERE / "explorer_core.js", "application/javascript; charset=utf-8")
        elif path == "/api/config":
            self._send({**config_payload(), "motif_status": data.motif_status})
        elif path == "/api/facets":
            self._send(facets(data, notes.all()))
        elif path == "/api/trials":
            note_rows = notes.all()
            try:
                mask = filter_mask(data, parse_filters(query), note_rows)
            except ValueError as e:
                raise HTTPError(400, str(e)) from None
            self._send(list_payload(data, mask, note_rows))
        elif path == "/api/trial":
            key = _one(query, "key")
            if not key:
                raise HTTPError(400, "missing key")
            try:
                body = trial_payload(data, key)
            except KeyError:
                raise HTTPError(404, "unknown trial") from None
            body["video"] = video_block(data, key)
            body["note"] = notes.get(key)
            self._send(body)
        elif path == "/api/group":
            raw_n = _one(query, "max_traces")
            n = MAX_TRACES_DEFAULT
            if raw_n is not None:
                try:
                    n = int(raw_n)
                except ValueError:
                    raise HTTPError(400, "max_traces must be an integer") from None
                if n < 1:
                    raise HTTPError(400, "max_traces must be at least 1")
            try:
                mask = filter_mask(data, parse_filters(query, extra=("max_traces",)), notes.all())
            except ValueError as e:
                raise HTTPError(400, str(e)) from None
            self._send(group_payload(data, mask, max_traces=min(n, MAX_TRACES_CAP)))
        elif path == "/api/notes":
            self._send(notes.all())
        elif path == "/video":
            key = _one(query, "key")
            try:
                vpath, reason = video_file(data, key or "")
            except KeyError:
                vpath, reason = None, "unknown trial"
            if vpath is None:
                raise HTTPError(404, f"no video for this trial: {reason}")
            self.send_file(vpath, "video/mp4")
        else:
            raise HTTPError(404, "not found")

    def route_post(self, path: str, body: dict) -> None:
        if path != "/api/note":
            raise HTTPError(404, "not found")
        try:
            row = self.server.notes.save(body["key"], body["flag"], body["note"])
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPError(400, f"bad note: {e}") from None
        self._send(row)


def make_explorer_server(data: ExplorerData, *, port: int = DEFAULT_PORT, host: str = "127.0.0.1",
                         notes_path: Path = NOTES_CSV) -> GuardedServer:
    try:
        srv = GuardedServer((host, port), ExplorerHandler)
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            raise SystemExit(f"port {port} is in use: pass --port (8777 is the tuck-review GUI)") from None
        raise
    srv.explorer = data
    srv.notes = NotesStore(notes_path, set(data.trials["trial_key"]))
    return srv


# --- coverage and the checks CSV (the `check` subcommand and Task 8) ------------------------------
CHECKS_CSV = OUT_DIR / "explorer_checks.csv"
CHECK_COLUMNS = ("check", "expected", "observed", "passed")
COVERAGE_COLUMNS = ("cohort", "phase", "n_trials", "n_flies", "n_with_abdomen", "n_with_video",
                    "n_video_unreadable", "n_no_video", "pct_video")
RATE_COLUMNS = ("dataset", "batch", "rig", "n_videos", "video_fps_min", "video_fps_max", "max_naive_drift_s")


def coverage_tables(trials: pd.DataFrame, *, raw_roots: Sequence[Path] | None = None,
                    workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (cohort, phase) video coverage and per batch container frame rates (I/O bound, so threaded)."""
    from concurrent.futures import ThreadPoolExecutor
    t = trials.reset_index(drop=True)

    def probe(i):
        r = t.iloc[i]
        path, _ = find_video(r["dataset"], r["batch"], r["phase"], int(r["trial_num"]), raw_roots)
        if path is None:
            return "none", None
        info = video_info(path)
        return ("ok", info) if info else ("bad", None)

    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        res = list(ex.map(probe, range(len(t))))
    t["_state"] = [r[0] for r in res]
    t["_vfps"] = [r[1]["video_fps"] if r[1] else np.nan for r in res]
    fps = float(cd.FPS)
    t["_drift"] = [naive_drift_s(sync_params(o, fps, v)["onset_frame"], fps, v) if v == v else np.nan
                   for o, v in zip(t["odor_on_s"], t["_vfps"])]
    has_abd = t["has_abdomen"].astype(bool) if "has_abdomen" in t.columns else pd.Series(False, index=t.index)
    cov_rows = []
    for (cohort, phase), g in t.groupby(["cohort", "phase"], sort=True):
        n = len(g)
        n_ok = int((g["_state"] == "ok").sum())
        cov_rows.append(dict(cohort=cohort, phase=phase, n_trials=n, n_flies=int(g["fly_id"].nunique()),
                             n_with_abdomen=int(has_abd.loc[g.index].sum()), n_with_video=n_ok,
                             n_video_unreadable=int((g["_state"] == "bad").sum()),
                             n_no_video=int((g["_state"] == "none").sum()),
                             pct_video=round(100 * n_ok / n, 1)))
    cov = pd.DataFrame(cov_rows, columns=list(COVERAGE_COLUMNS))
    ok = t[t["_state"] == "ok"]
    rate_rows = []
    rig_col = "rig" if "rig" in ok.columns else None
    for (ds, batch), g in ok.groupby(["dataset", "batch"], sort=True):
        rate_rows.append(dict(dataset=ds, batch=batch, rig=g[rig_col].iloc[0] if rig_col else "",
                              n_videos=len(g), video_fps_min=float(g["_vfps"].min()),
                              video_fps_max=float(g["_vfps"].max()),
                              max_naive_drift_s=float(g["_drift"].max())))
    return cov, pd.DataFrame(rate_rows, columns=list(RATE_COLUMNS))


def record_checks(path: Path, rows: Sequence[Mapping]) -> pd.DataFrame:
    """Replace the rows named in ``rows`` in the checks CSV (atomically) and return the whole table."""
    path = Path(path)
    for r in rows:
        if set(r) != set(CHECK_COLUMNS):
            raise ValueError(f"check row must have exactly {list(CHECK_COLUMNS)}, got {sorted(r)}")
        if not isinstance(r["passed"], (bool, np.bool_)):
            raise ValueError(f"column 'passed' must be a bool, got {r['passed']!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    old = (pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists()
           else pd.DataFrame(columns=list(CHECK_COLUMNS)))
    names = {str(r["check"]) for r in rows}
    new = pd.DataFrame([{c: (bool(r[c]) if c == "passed" else str(r[c])) for c in CHECK_COLUMNS} for r in rows],
                       columns=list(CHECK_COLUMNS))
    out = pd.concat([old[~old["check"].isin(names)].astype({"passed": object}), new], ignore_index=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            out.to_csv(f, index=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return out
