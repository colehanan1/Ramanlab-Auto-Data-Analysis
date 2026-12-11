"""Shared coupling data layer (spec §8): constants, cohort registry, odor mapping, Sensitivity sets.

Index, scores, the per-trial worker, ``build`` and the loaders are added by later tasks.
Module globals (``MAIN_CONFIG``, ``operative_config``) are looked up at call time so tests can patch them.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from per_analysis import config, tuck_data as td

FPS = 40.0
PRE_S = 10.0
POST_S = 35.0
N_FRAMES = 1800
ONSET_FRAME = 400
T = (np.arange(N_FRAMES) - ONSET_FRAME) / FPS
DATA_DIR = td.RESULTS_ROOT / "_data"

MAIN_CONFIG = Path("/home/ramanlab/Documents/cole/VSCode/Ramanlab-Auto-Data-Analysis/config/config_new.yaml")

SIGNALS = ("per_eu", "per_px", "per_speed", "abd_bend", "abd_bend_rel", "abd_speed", "abd_dist",
           "tip_ap", "tip_dv", "abd_moving")
EVENT_COLUMNS = ("trial_key", "kind", "onset_s", "end_s", "peak_s", "amp", "direction", "window")
EVENT_KINDS = ("extension", "tuck", "abd_move")
TRIAL_COLUMNS = (
    "trial_key", "cohort", "dataset", "batch", "fly_number", "fly_id", "rig", "date", "phase", "trial_num",
    "trial_pos", "odor", "odor_label", "odor_on_s", "odor_off_s", "odor_dur_s", "fps", "eye_px", "start_hour",
    "group", "starved", "glue", "exposed_odor", "score", "responded", "human_score", "rest_per_px",
    "rest_per_eu", "has_abdomen", "abd_frac_finite", "n_ext_pre", "n_tucks_pre", "tuck_onset", "tuck_odor",
    "first_tuck_s",                                                  # spec §8, in §8's order
    "starve_h", "in_window", "trial_label", "odor_raw", "distances_path", "geometry_path", "score_source",
    "abdomen_unusable", "ventral_side", "bend_sign")                 # additions


def operative_config() -> Path:
    """The operative config: this checkout's, else the main checkout's. Read-only."""
    if Path(config.CONFIG_YAML).exists():
        return Path(config.CONFIG_YAML)
    if Path(MAIN_CONFIG).exists():
        return Path(MAIN_CONFIG)
    raise FileNotFoundError(f"no operative config: tried {config.CONFIG_YAML} and {MAIN_CONFIG}")


@dataclass(frozen=True)
class Cohort:
    name: str
    datasets: tuple
    phases: tuple
    day_window: bool
    starved: bool
    glue: str
    odor_s: float
    include_frozen: bool
    batch_regex: str | None
    label: str


COHORTS = {
    "odor10sp": Cohort("odor10sp", ("IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"), ("testing",),
                       False, True, "new", 10.0, False, None, "Starved · Odor10sP (Dec)"),
    "sensitivity": Cohort("sensitivity", ("IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1",
                                          "3Oct-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"),
                          ("pretest", "testing"), True, False, "new", 30.0, False, None,
                          "Unstarved · Sensitivity (Nov)"),
    "3oct_july": Cohort("3oct_july", ("3Oct-Training-24-0.1", "3Oct-Control-24-0.1"), ("testing",),
                        False, True, "old", 30.0, True, r"^july_", "Starved · 3Oct July (old glue)"),
    # batches dated >= Oct 6 (spec §8); the 1 h level is IAA-Sensitivity-1-1 in "sensitivity", never duplicated.
    "iaa_starve_series": Cohort("iaa_starve_series", tuple(f"IAA-Sensitivity-{h}-1" for h in (6, 12, 18, 24, 30)),
                                ("pretest", "testing"), True, True, "new", 30.0, False,
                                r"^october_(0[6-9]|[12]\d|3[01])_", "IAA-Sensitivity starvation series (Oct)"),
}
DEFAULT_COHORTS = ("odor10sp", "sensitivity")
GEOMETRY_REQUIRED = frozenset({"iaa_starve_series"})
# §4.1: "July 21 flagged flies stay excluded". Two july_21_* Control flies are not in the flags CSV,
# so without this the 3Oct July roster would be 23 T / 22 C instead of the standard 23 T / 20 C.
EXCLUDED_BATCHES = {"3oct_july": r"^july_21_"}

# A listed fly stays in the layer with its PER and its scores; its abdomen signals are NaN (Task 8).
# Listing a fly that is in the J npz would break acceptance 1 by design, so a new entry needs a coordinator
# ruling. Control july_26_batch_1 fly 1 (0 geometry frames) is not listed: it needs a geometry re-run.
ABDOMEN_UNUSABLE = {
    ("3Oct-Training-24-0.1", "july_30_batch_1_rig_3", "1"): "abdomen clipped by the frame edge",
    ("3Oct-Training-24-0.1", "july_20_batch_1_rig_2", "3"): "abdomen tip missing in ~90 % of frames",
}


def starve_h_of(dataset: str) -> float:
    """Starvation hours from ``<odor>-<protocol>-<hours>-<conc>``."""
    try:
        return float(str(dataset).split("-")[-2])
    except (ValueError, IndexError):
        raise ValueError(f"cannot parse starvation hours from dataset name {dataset!r}") from None


def window_of(t_s: float, odor_s: float) -> str:
    """Odor-relative window of a time: before / onset_0_3 / during / after."""
    if t_s != t_s:
        raise ValueError("window_of: t_s is NaN")
    if t_s < 0:
        return "before"
    edge = min(3.0, float(odor_s))
    if t_s < edge:
        return "onset_0_3"
    if t_s < odor_s:
        return "during"
    return "after"


# --- Sensitivity sets (user decision D1) ------------------------------------------------------------
SENSITIVITY_SETS = {"pre": ("pretest",), "post": ("testing",), "pooled": ("pretest", "testing")}
# Written out from phase_terms ("Pre-exposure", "Post-exposure"); src must not import scripts.
SENSITIVITY_SET_LABELS = {
    "pre": "Sensitivity, Pre-exposure (naive)",
    "post": "Sensitivity, Post-exposure",
    "pooled": "Sensitivity, Pre-exposure + Post-exposure pooled"}
_STARVED_TESTING = ("odor10sp", "3oct_july")


def sensitivity_set_mask(trials: pd.DataFrame, which: str, *, cohorts=("sensitivity",)) -> pd.Series:
    """Rows of the unstarved Sensitivity flies in set ``which`` (pre, post or pooled); index kept.

    No set is privileged: callers show all three side by side and Holm runs across the three rows of one
    table (§4.1). T passes ``cohorts=("sensitivity", "iaa_starve_series")``.
    """
    if which not in SENSITIVITY_SETS:
        raise ValueError(f"unknown Sensitivity set {which!r}; expected one of {tuple(SENSITIVITY_SETS)}")
    for c in cohorts:
        if c in ("odor10sp", "3oct_july"):
            raise ValueError(f"cohort {c!r} has no pre-test, so it has no Sensitivity set")
    return trials["cohort"].isin(cohorts) & trials["phase"].isin(SENSITIVITY_SETS[which])


def contrast_set_mask(trials: pd.DataFrame, which: str) -> pd.Series:
    """Starved cohorts' testing rows OR the Sensitivity set ``which``; index kept.

    The starved side is the same in all three sets. This only selects rows: Odor10sP and 3Oct July stay
    separate groups (spec §7, never pooled), so callers group by ``cohort``, never by ``starved``.
    Odor10sP has no pre-test, so its pre-odor state is always post-training: a ``pre`` caption says
    "starved, after training vs unstarved, naive".
    """
    starved = trials["cohort"].isin(_STARVED_TESTING) & (trials["phase"] == "testing")
    return starved | sensitivity_set_mask(trials, which)


def starved_contrast_mask(trials: pd.DataFrame) -> pd.Series:
    """Starved cohorts' testing rows vs Sensitivity testing: the ``post`` set of D1.

    Every starved-vs-unstarved comparison also runs ``pre`` and ``pooled`` through ``contrast_set_mask``.
    The series is never included. Restricting to shared odors and stratifying by odor is the caller's job.
    """
    return contrast_set_mask(trials, "post")


# --- Odors (F1) ------------------------------------------------------------------------------------
# Literal copy of per_abdomen_odor.ODORS (pinned equal by a test). No "acv": acv was isoamyl acetate 1 %.
ODOR_LABELS = {"isoamylacetate-1": "IAA", "hexanol-0.1": "Hexanol", "3-octonol-0.1": "3-Octanol",
               "benzaldehyde-0.1": "Benzaldehyde", "citral-1": "Citral", "ethylbutyrate-1": "Ethyl butyrate",
               "linalool-1": "Linalool", "paraffinoil-100": "Paraffin oil (solvent)"}
ODOR_ALIASES = {"3-octanol-0.1": "3-octonol-0.1", "3octanol-0.1": "3-octonol-0.1"}
# Literal copy of binarized_per_rasters.ODOR_PRETTY (pinned equal by a test).
ODOR_DISPLAY = {
    "hexanol": "Hexanol",
    "3-octonol": "3-Octanol",
    "3-octanol": "3-Octanol",
    "ethylbutyrate": "Ethyl Butyrate",
    "citral": "Citral",
    "linalool": "Linalool",
    "acv": "Apple Cider Vinegar",
    "apple cider vinegar": "Apple Cider Vinegar",
    "benzaldehyde": "Benzaldehyde",
    "isoamylacetate": "Isoamyl Acetate",
    "lightonly": "Light only",
}
DISPLAY_TOKEN = {ODOR_DISPLAY[tok]: tok for tok in (k.rsplit("-", 1)[0] for k in ODOR_LABELS) if tok in ODOR_DISPLAY}
_REMAPPED = re.compile(r"^(?P<name>.+?) \((?P<conc>\d+(?:\.\d+)?)%\)$")


@functools.lru_cache(maxsize=8)
def _remaps_cached(path: str, mtime_ns: int, size: int) -> dict:
    from fbpipe.config import load_settings
    from fbpipe.odor_constants import canon_dataset

    out: dict = {}
    overrides = load_settings(path).dataset_overrides
    for ds, ov in overrides.items():
        m = dict(getattr(ov, "odor_remap", None) or {})
        if m:
            out[str(ds)] = m
    for ds, m in list(out.items()):
        out.setdefault(canon_dataset(ds), dict(m))       # explicit key wins over an alias
    return out


def _remaps() -> dict:
    p = Path(operative_config())
    st = p.stat()
    return _remaps_cached(str(p), st.st_mtime_ns, st.st_size)


def _dataset_keys(dataset):
    from fbpipe.odor_constants import canon_dataset

    return (str(dataset), canon_dataset(str(dataset)))


def odor_remap_of(dataset: str) -> dict:
    """The dataset's ``odor_remap`` from the operative config (``{}`` when it has none)."""
    maps = _remaps()
    for key in _dataset_keys(dataset):
        if maps.get(key):
            return dict(maps[key])
    return {}


def odor_display_name(label: str, dataset: str | None = None) -> str:
    """What ``binarized_per_rasters.odor_display`` shows, without its module global."""
    key = str(label).strip().lower()
    plain = ODOR_DISPLAY.get(key, key.replace("_", " ").title())
    if dataset is not None:
        maps = _remaps()
        for k in _dataset_keys(dataset):
            mapped = maps.get(k, {}).get(plain, plain)
            if mapped != plain:
                return mapped
    return plain


def canonical_odor(label: str, dataset: str | None = None) -> str:
    """Canonical ``ODOR_LABELS`` key for a trial's odor label; a bare name is never guessed."""
    key = str(label).strip().lower()
    if dataset is not None:
        plain = ODOR_DISPLAY.get(key, key.replace("_", " ").title())
        shown = odor_display_name(key, dataset)
        if shown != plain:
            m = _REMAPPED.match(shown)
            canon = f"{DISPLAY_TOKEN[m['name']]}-{m['conc']}" if m and m["name"] in DISPLAY_TOKEN else None
            if canon in ODOR_LABELS:
                return canon
            raise ValueError(f"odor label {label!r} of dataset {dataset!r} is remapped to {shown!r}, "
                             f"which has no ODOR_LABELS key")
    if key in ODOR_LABELS:
        return key
    if key in ODOR_ALIASES:
        return ODOR_ALIASES[key]
    raise ValueError(f"unknown odor label {label!r} (dataset {dataset!r}); a bare name is never guessed, "
                     f"it needs an odor_remap entry in the operative config")
