"""Shared coupling data layer (spec §8): constants, cohort registry, odor mapping, Sensitivity sets,
the cohort trial index and the score join.

The per-trial worker, ``build`` and the loaders are added by later tasks.
Module globals (``MAIN_CONFIG``, ``operative_config``) are looked up at call time so tests can patch them.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fbpipe.config import canon_fly_number
from per_analysis import abdomen_coupling as ac, abdomen_odor as ao, abdomen_phase as ap, config, tuck_data as td
from per_analysis.tucks import ClearParams, _mode, detect_clear_tucks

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

# Build parameters: ``trial_record`` reads them at call time and ``build`` fingerprints them (Task 9).
PARAMS = {
    "fps": FPS, "pre_s": PRE_S, "post_s": POST_S, "per_speed_smooth_s": 0.1, "has_abdomen_min_frac": 0.5,
    "onset_window_s": 3.0, "chunk_size": 100,
    "extension": {"ext_eu": ac.EXT_EU, "min_s": ac.EXT_MIN_S, "start_eu": ac.EXT_START_EU,
                  "merge_s": ac.EXT_MERGE_S, "smooth_s": ac.SMOOTH_S},
    "movement": {"trigger_deg": ac.MOVE_TRIGGER_DEG, "min_s": ac.MOVE_MIN_S, "return_deg": ac.MOVE_RETURN_DEG,
                 "merge_s": ac.MOVE_MERGE_S, "max_nan_s": ac.MOVE_MAX_NAN_S},
}
DETECTOR_PARAMS = td.RESULTS_ROOT / "_validation" / "detector_params.json"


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
PREDICTIONS = td.DATA_DIR / "model_predictions.csv"
HUMAN = td.DATA_DIR / "blinded_video_scores.csv"
# Read-only inputs of another session (branch analysis/per-retractions-3oct-july); never written here.
JULY_PREDICTIONS = td.RESULTS_ROOT / "3Oct-July" / "_data" / "model_predictions_3oct_july.csv"
ROSTER_3OCT = td.RESULTS_ROOT / "3Oct-July" / "_data" / "roster.csv"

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


# --- Cohort index (spec §8) --------------------------------------------------------------------------
_EXPOSED = {"IAA": "isoamylacetate-1", "Hex": "hexanol-0.1", "3Oct": "3-octonol-0.1", "Paraffin": "paraffinoil-100"}
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_BATCH_DATE = re.compile(r"^([a-z]+)_(\d{1,2})_")


def _group_of(cohort: Cohort, dataset: str) -> str:
    if cohort.name == "sensitivity":
        return "unstarved"
    if cohort.name == "iaa_starve_series":
        return "series"
    if "-Training-" in dataset:
        return "trained"
    if "-Control-" in dataset:
        return "control"
    raise ValueError(f"cannot tell trained from control for dataset {dataset!r}")


def _iso_date(batch: str, session_start) -> str:
    m = _BATCH_DATE.match(str(batch))
    if not m or m[1] not in _MONTHS:
        raise ValueError(f"cannot read a date from batch name {batch!r}")
    year = 2026 if session_start is None or pd.isna(session_start) else pd.Timestamp(session_start).year
    return f"{year:04d}-{_MONTHS.index(m[1]) + 1:02d}-{int(m[2]):02d}"


def _session_counts(cohort: Cohort, flies: set) -> pd.DataFrame:
    """Highest pretest and training ``trial_num`` per fly from the whole wide tables (frozen, flagged and
    light-only rows included: a fly's position counts every trial it ran)."""
    w = td.load_wide(("pretest", "training"), cohort.datasets)
    parts = w["trial_label"].astype(str).str.extract(td._LABEL)
    w = w.assign(phase=parts["phase"], trial_num=pd.to_numeric(parts["num"], errors="coerce"),
                 fly_id=w["dataset"].astype(str) + "/" + w["fly"].astype(str) + "/fly" + w["fly_number"].map(canon_fly_number).astype(str))
    w = w[w["fly_id"].isin(flies)]
    top = w.groupby(["fly_id", "phase"])["trial_num"].max().unstack("phase")
    for ph in ("pretest", "training"):
        if ph not in top:
            top[ph] = np.nan
    return top.rename(columns={"pretest": "n_pre", "training": "n_train"})[["n_pre", "n_train"]]


def cohort_index(cohort: Cohort, *, window: tuple, flagged_csv: Path | None = None,
                 eye_table: pd.DataFrame | None = None) -> tuple:
    """One row per usable trial of the cohort, over all clock hours (``in_window`` marks the day window).

    Returns ``(index, report)``. The report has one row per dataset with the flies the day window keeps;
    ``index.attrs["dropped"]`` counts what each filter removed.
    """
    dropped = dict(batch_regex_flies=0, excluded_batch_flies=0, no_geometry_flies=0, light_trials=0,
                   no_distances_trials=0, no_odor_onset_trials=0)
    roster = td.load_roster(cohort.datasets, flagged_csv=flagged_csv, phases=cohort.phases,
                            include_frozen=cohort.include_frozen)
    if cohort.batch_regex:
        keep = roster["batch"].map(lambda b: re.match(cohort.batch_regex, b) is not None)
        dropped["batch_regex_flies"] = int((~keep).sum())
        roster = roster[keep]
    excl = EXCLUDED_BATCHES.get(cohort.name)
    if excl:
        gone = roster["batch"].map(lambda b: re.match(excl, b) is not None)
        dropped["excluded_batch_flies"] = int(gone.sum())
        roster = roster[~gone]
    if cohort.name in GEOMETRY_REQUIRED:
        has = [(Path(td.ABDOMEN_ROOT) / d / b / "geometry").is_dir() for d, b in zip(roster["dataset"], roster["batch"])]
        dropped["no_geometry_flies"] = int(len(roster) - sum(has))
        roster = roster[has]
    roster = roster.reset_index(drop=True)
    if roster.empty:
        raise ValueError(f"cohort {cohort.name!r}: no flies left after the roster filters ({dropped})")
    if cohort.day_window:
        ref = roster["first_pretest"].where(roster["first_pretest"].notna(), None)
        roster["in_window"] = td.in_window(ref, window)
    else:
        roster["in_window"] = True
    g = roster.groupby("dataset", sort=False)["in_window"]
    report = pd.DataFrame({"cohort": cohort.name, "n_flies_all": g.size(), "n_flies_in_window": g.sum().astype(int)})
    report["n_removed"] = report["n_flies_all"] - report["n_flies_in_window"]
    report["pct_removed"] = 100.0 * report["n_removed"] / report["n_flies_all"]
    report["over_30pct"] = report["pct_removed"] > 30.0
    report = report.reset_index()[["cohort", "dataset", "n_flies_all", "n_flies_in_window", "n_removed",
                                   "pct_removed", "over_30pct"]]

    idx = td.trial_index(roster, phases=cohort.phases, include_frozen=cohort.include_frozen)
    lit = idx["light_on_s"].notna()
    dropped["light_trials"] = int(lit.sum())
    idx = idx[~lit]
    nod = idx["distances_path"].isna()
    dropped["no_distances_trials"] = int(nod.sum())
    idx = idx[~nod]
    noo = ~np.isfinite(idx["odor_on_s"].astype(float))
    dropped["no_odor_onset_trials"] = int(noo.sum())
    idx = idx[~noo].reset_index(drop=True)

    counts = _session_counts(cohort, set(idx["fly_id"]))
    pos = idx[["fly_id"]].join(counts, on="fly_id")
    testing = idx["phase"] == "testing"
    missing = pos.loc[testing & pos["n_train"].isna(), "fly_id"].unique()
    if len(missing):
        raise ValueError(f"{missing[0]}: testing trials but no training rows; trial_pos needs the training count")
    base = pos["n_pre"].fillna(0) + pos["n_train"].fillna(0)
    trial_pos = idx["trial_num"].astype("float64").where(~testing, base + idx["trial_num"].astype("float64"))

    pairs = {(o, d): canonical_odor(o, d) for o, d in idx[["odor", "dataset"]].drop_duplicates().itertuples(index=False)}
    odor = pd.Series([pairs[(o, d)] for o, d in zip(idx["odor"], idx["dataset"])], index=idx.index, dtype="str")
    eyes = td.eye_scale_table() if eye_table is None else eye_table
    eye = {k: td.eye_scale(eyes, *k) for k in idx[["dataset", "batch", "fly_number"]].drop_duplicates()
           .itertuples(index=False, name=None)}
    if cohort.name in ("sensitivity", "iaa_starve_series"):
        try:
            exposed = idx["dataset"].map(lambda d: _EXPOSED[d.split("-")[0]])
        except KeyError as e:
            raise ValueError(f"no exposed odor known for the dataset prefix {e}") from None
    else:
        exposed = pd.Series(pd.NA, index=idx.index, dtype="str")
    unusable = [ABDOMEN_UNUSABLE.get((d, b, f)) for d, b, f in zip(idx["dataset"], idx["batch"], idx["fly_number"])]
    out = idx.assign(
        trial_key=idx["fly_id"] + "/" + idx["phase"] + "_" + idx["trial_num"].astype(str),
        cohort=cohort.name,
        date=[_iso_date(b, s) for b, s in zip(idx["batch"], idx["session_start"])],
        group=[_group_of(cohort, d) for d in idx["dataset"]],
        starved=cohort.starved, glue=cohort.glue,
        starve_h=[starve_h_of(d) for d in idx["dataset"]],
        exposed_odor=exposed, odor_raw=idx["odor"], odor=odor,
        odor_label=odor.map(ODOR_LABELS),
        odor_dur_s=idx["odor_off_s"].astype(float) - idx["odor_on_s"].astype(float),
        odor_s=float(cohort.odor_s),
        trial_pos=trial_pos.astype("Int64"),
        eye_px=[eye[k] for k in zip(idx["dataset"], idx["batch"], idx["fly_number"])],
        distances_path=idx["distances_path"].astype(str),
        geometry_dir=[str(Path(td.ABDOMEN_ROOT) / d / b / "geometry" / Path(p).parent.name)
                      for d, b, p in zip(idx["dataset"], idx["batch"], idx["distances_path"])],
        abdomen_unusable=pd.Series(unusable, index=idx.index, dtype="str"))
    out.attrs["dropped"] = dropped
    return out, report


# --- Scores (F3) ---------------------------------------------------------------------------------------
_SCORE_KEY = ["dataset", "batch", "fly_number", "trial_label"]


def _read_scores(path) -> pd.DataFrame:
    s = pd.read_csv(path, usecols=["dataset", "fly", "fly_number", "trial_label", "score"])
    s["fly_number"] = s["fly_number"].map(canon_fly_number)
    s["score"] = pd.to_numeric(s["score"]).astype("Int64")
    return s.rename(columns={"fly": "batch"}).drop_duplicates(_SCORE_KEY, keep="last")


def attach_scores(idx: pd.DataFrame, *, predictions_csv=PREDICTIONS, july_predictions_csv=JULY_PREDICTIONS,
                  human_csv=HUMAN, threshold: int) -> pd.DataFrame:
    """Add ``score``, ``responded``, ``human_score`` and ``score_source`` to the index; row count unchanged.

    Production scores come first. For ``3oct_july`` rows the production model's scores of the frozen July
    trials, which ``model_predictions.csv`` lacks, come from ``july_predictions_csv`` (same ``model_path``;
    read, never written). Both files must agree on every trial they share, and no July row may stay unscored.
    ``responded`` is ``score >= threshold`` (NA where unscored).
    """
    base = idx.drop(columns=[c for c in ("score", "responded", "human_score", "score_source") if c in idx])
    key = base[["dataset", "batch", "fly_number"]].assign(trial_label=base["trial_label"])
    prod = _read_scores(predictions_csv)
    score = key.merge(prod, on=_SCORE_KEY, how="left")["score"].astype("Int64")
    score.index = base.index
    source = pd.Series(pd.NA, index=base.index, dtype="string")
    source[score.notna()] = "production"
    check = None
    july_rows = (base["cohort"] == "3oct_july").to_numpy()
    if july_rows.any():
        jp = Path(july_predictions_csv)
        if not jp.exists():
            raise FileNotFoundError(f"3Oct July scores file is required for 3oct_july rows: {jp}")
        july = _read_scores(jp)
        both = prod.merge(july, on=_SCORE_KEY, suffixes=("_prod", "_july"))
        bad = both[both["score_prod"] != both["score_july"]]
        if len(bad):
            names = [f"{d}/{b}/fly{n}/{lab}" for d, b, n, lab in bad[_SCORE_KEY].head(5).itertuples(index=False)]
            raise ValueError(f"production and July scores disagree on {len(bad)} of {len(both)} trials, "
                             f"first: {names}")
        check = {"compared": int(len(both)), "agreed": int(len(both) - len(bad))}
        jscore = key.merge(july, on=_SCORE_KEY, how="left")["score"].astype("Int64")
        jscore.index = base.index
        fill = july_rows & score.isna().to_numpy() & jscore.notna().to_numpy()
        score[fill] = jscore[fill]
        source[fill] = "3oct_july_rescore"
        still = base.loc[july_rows & score.isna().to_numpy(), "trial_label"]
        if len(still):
            raise ValueError(f"{len(still)} 3Oct July trials have no score in either file, first: {still.iloc[0]}")
    h = pd.read_csv(human_csv, usecols=["dataset", "fly", "fly_number", "trial_type", "trial_label", "user_score"])
    h["fly_number"] = h["fly_number"].map(canon_fly_number)
    h["trial_label"] = h["trial_type"].astype(str) + "_" + h["trial_label"].astype(str).str.extract(r"_(\d+)(?:_|$)")[0]
    h["human_score"] = pd.to_numeric(h["user_score"]).astype("Int64")
    h = h.rename(columns={"fly": "batch"}).drop_duplicates(_SCORE_KEY, keep="last")
    hkey = key.assign(trial_label=base["phase"].astype(str) + "_" + base["trial_num"].astype(str))
    human = hkey.merge(h[[*_SCORE_KEY, "human_score"]], on=_SCORE_KEY, how="left")["human_score"].astype("Int64")
    human.index = base.index
    out = base.assign(score=score, responded=(score >= threshold).astype("boolean"),
                      human_score=human, score_source=source)
    if len(out) != len(idx):
        raise AssertionError("attach_scores changed the row count")
    out.attrs = {**idx.attrs}
    if check is not None:
        out.attrs["score_check"] = check
    return out


# --- Per-trial worker -----------------------------------------------------------------------------------
def load_detector_params(path=None) -> ClearParams:
    """The frozen clear-tuck detector parameters (``per_retractions.py`` reads the same file)."""
    return ClearParams(**json.loads(Path(DETECTOR_PARAMS if path is None else path).read_text()))


def _put_frames(x, tf, ok, n):
    out = np.full(n, np.nan)
    out[tf[ok]] = np.asarray(x, float)[ok]
    return out


def _sign(x: float) -> int:
    return int(np.sign(x)) if np.isfinite(x) else 0


def _body_frame_tip(ab: dict, g: Path, row: dict, on: float, eye: float) -> tuple:
    """(tip_ap, tip_dv, ventral_side, bend_sign) on geometry frames: the tip's displacement from the resting
    tip along the body axis (eye -> abdomen) and across it, signed so + = the side the bend grows toward."""
    n = len(ab["t"])
    nan = np.full(n, np.nan)
    fin = np.isfinite
    cross = (ab["abd_x"] - ab["eye_x"]) * (ab["tip_y"] - ab["abd_y"]) - (ab["abd_y"] - ab["eye_y"]) * (ab["tip_x"] - ab["abd_x"])
    sb = fin(ab["bend"]) & fin(cross)
    side = _sign(np.sum(np.sign(ab["bend"][sb]) * np.sign(cross[sb]))) if sb.sum() > FPS else 0
    pc = (ab["abd_x"] - ab["eye_x"]) * (ab["pro_y"] - ab["eye_y"]) - (ab["abd_y"] - ab["eye_y"]) * (ab["pro_x"] - ab["eye_x"])
    pv = fin(pc)
    ventral = _sign(np.median(pc[pv])) if pv.sum() > FPS else 0
    ventral_side = ventral or None
    bend_sign = (side * ventral) or None
    m = re.search(r"_fly(\d+)_geometry\.parquet$", g.name)
    try:
        st = json.loads((Path(row["geometry_dir"]).parent / f"fly{int(m[1])}_geometry_stats.json").read_text())
        rx = float(st["abdomen_tip_movement"]["rest_x_px"])
        ry = float(st["abdomen_tip_movement"]["rest_y_px"])
    except Exception:  # noqa: BLE001 - no stats JSON -> no resting tip
        return nan, nan, ventral_side, bend_sign
    use = fin(ab["tip_disp"]) & fin(ab["tip_x"]) & fin(ab["tip_y"]) & fin(ab["abd_x"]) & fin(ab["abd_y"]) \
        & fin(ab["eye_x"]) & fin(ab["eye_y"])
    pre = use & (ab["t"] < on)
    sel = pre if pre.sum() > FPS else use
    if not sel.any():
        return nan, nan, ventral_side, bend_sign
    a = np.array([np.median(ab["abd_x"][sel]) - np.median(ab["eye_x"][sel]),
                  np.median(ab["abd_y"][sel]) - np.median(ab["eye_y"][sel])])
    norm = float(np.hypot(*a))
    if not norm > 0:
        return nan, nan, ventral_side, bend_sign
    a = a / norm
    nrm = np.array([-a[1], a[0]])
    dx, dy = ab["tip_x"] - rx, ab["tip_y"] - ry
    ap_ = np.where(use, (dx * a[0] + dy * a[1]) / eye, np.nan)
    dv = np.where(use, side * (dx * nrm[0] + dy * nrm[1]) / eye, np.nan) if side else nan
    return ap_, dv, ventral_side, bend_sign


def _event(key, kind, onset, end, peak, amp, direction, odor_s):
    return dict(trial_key=key, kind=kind, onset_s=float(onset), end_s=float(end), peak_s=float(peak),
                amp=float(amp), direction=direction, window=window_of(float(onset), odor_s))


def trial_record(row: dict, params: ClearParams) -> dict:
    """One trial: ten aligned float32 traces (``SIGNALS``), its events (``EVENT_COLUMNS``) and its
    per-trial columns. PER, abdomen speed and tip distance are J's ``one_trial``, step for step."""
    key = row["trial_key"]
    try:
        d = td.read_signals(row["distances_path"])
    except Exception:  # noqa: BLE001
        return dict(key=key, drop="unreadable", traces=None, events=[], cols={})
    fps, on, eye = float(row["fps"]), float(row["odor_on_s"]), float(row["eye_px"])
    odor_s = float(row["odor_s"])
    if abs(fps - PARAMS["fps"]) > 0.5:
        return dict(key=key, drop="fps", traces=None, events=[], cols={})
    if not (eye > 0):
        return dict(key=key, drop="eye", traces=None, events=[], cols={})
    per = td.per_signal(d)
    dist = d["distance_0_1"].to_numpy(float)
    n = len(per)
    sm = ac._smooth(per, fps)
    pre = sm[: int(on * fps)]
    rest = _mode(pre[np.isfinite(pre)]) if np.isfinite(pre).sum() > fps else np.nan
    per_eu = (per - rest) / eye
    g = ac.match_geometry_fly((float(np.nanmedian(d["x_class0"])), float(np.nanmedian(d["y_class0"]))),
                              Path(row["geometry_dir"]), row["fly_number"])
    ab = ac.load_abdomen(g, fps=fps) if g is not None else None
    frac = float(np.isfinite(ab["bend"]).mean()) if ab is not None else np.nan
    ua = row.get("abdomen_unusable")
    listed = isinstance(ua, str) and bool(ua)
    has_abd = bool(frac >= PARAMS["has_abdomen_min_frac"]) and not listed

    def w(x):
        return ao.align_to_onset(x, on, PRE_S, POST_S, fps).astype(np.float32)

    nan_w = np.full(N_FRAMES, np.nan, np.float32)
    tr = {s: nan_w.copy() for s in SIGNALS}
    tr["per_px"], tr["per_eu"] = w(per), w(per_eu)
    tr["per_speed"] = np.abs(np.gradient(ac._smooth(tr["per_eu"].astype(float), FPS, PARAMS["per_speed_smooth_s"]),
                                         1 / FPS)).astype(np.float32)
    moves = pd.DataFrame()
    brest = None
    ventral_side = bend_sign = None
    if has_abd:
        moves, brest, sp = ap.movement_table(ab["t"], ab["bend"])
        tf = np.rint(ab["t"] * fps).astype(int)
        ok = (tf >= 0) & (tf < n)
        speed = np.interp(np.arange(n) / fps, ab["t"], sp, left=np.nan, right=np.nan)
        tr["abd_speed"] = w(speed)
        tr["abd_bend"] = w(_put_frames(ab["bend"], tf, ok, n))
        tr["abd_dist"] = w(_put_frames(ab["tip_disp"] / eye, tf, ok, n))
        rel = tr["abd_bend"][:ONSET_FRAME].astype(float)
        if np.isfinite(rel).sum() > FPS:
            tr["abd_bend_rel"] = (tr["abd_bend"] - np.float32(ac.resting_bend(rel))).astype(np.float32)
        moving = np.zeros(len(ab["t"]))
        for s0, e0 in zip(moves["start_s"], moves["end_s"]):
            moving[(ab["t"] >= s0) & (ab["t"] <= e0)] = 1.0
        tr["abd_moving"] = w(_put_frames(moving, tf, ok, n))
        tr["abd_moving"][np.isnan(tr["abd_speed"])] = np.nan
        tip_ap, tip_dv, ventral_side, bend_sign = _body_frame_tip(ab, g, row, on, eye)
        tr["tip_ap"], tr["tip_dv"] = w(_put_frames(tip_ap, tf, ok, n)), w(_put_frames(tip_dv, tf, ok, n))

    events = []
    e = PARAMS["extension"]
    sm_d = ac._smooth(dist, fps)
    pre_d = sm_d[: int(on * fps)]
    if np.isfinite(pre_d).sum() > fps:
        rest_e = _mode(pre_d[np.isfinite(pre_d)])
        for a, b in ac.extension_runs(dist, fps, rest_e, eye, ext_eu=e["ext_eu"], min_s=e["min_s"],
                                      start_eu=e["start_eu"], merge_s=e["merge_s"]):
            k = a + int(np.nanargmax(sm_d[a:b]))
            events.append(_event(key, "extension", a / fps - on, b / fps - on, k / fps - on,
                                 (sm_d[k] - rest_e) / eye, None, odor_s))
    kk = max(1, int(round(params.smooth_s * fps))) | 1
    sm_p = pd.Series(per).rolling(kk, center=True, min_periods=1).median().to_numpy()
    ct = detect_clear_tucks(per, dist, fps, on, eye, params)
    tucks = ct[ct["tuck"].to_numpy(bool)]
    for r in tucks.itertuples():
        o, en = int(round(r.onset_s * fps)), int(round(r.end_s * fps))
        seg = sm_p[o:max(en, o + 1)]
        pk = o + int(np.nanargmin(seg)) if np.isfinite(seg).any() else o
        events.append(_event(key, "tuck", r.onset_s - on, r.end_s - on, pk / fps - on, r.depth_eu, None, odor_s))
    if has_abd:
        for m in moves.itertuples():
            a, b = int(np.searchsorted(ab["t"], m.start_s)), int(np.searchsorted(ab["t"], m.end_s, side="right"))
            dev = (ab["bend"] - brest)[a:b]
            if not np.isfinite(dev).any():
                continue
            j = a + int(np.nanargmax(dev) if m.direction == "up" else np.nanargmin(dev))
            events.append(_event(key, "abd_move", m.start_s - on, m.end_s - on, ab["t"][j] - on,
                                 m.max_up if m.direction == "up" else m.max_down, m.direction, odor_s))
    events.sort(key=lambda ev: (ev["onset_s"], ev["kind"]))

    t_on = tucks["onset_s"].to_numpy(float) - on
    ext_on = np.array([ev["onset_s"] for ev in events if ev["kind"] == "extension"], float)
    w3 = PARAMS["onset_window_s"]
    after = t_on[t_on >= 0]
    cols = dict(rest_per_px=float(rest), rest_per_eu=float(rest / eye), has_abdomen=has_abd,
                abd_frac_finite=frac,
                n_ext_pre=int(((ext_on >= -PRE_S) & (ext_on < 0)).sum()),
                n_tucks_pre=int(((t_on >= -PRE_S) & (t_on < 0)).sum()),
                tuck_onset=bool(((t_on >= 0) & (t_on < w3)).any()),
                tuck_odor=bool(((t_on >= 0) & (t_on < odor_s)).any()),
                first_tuck_s=float(after.min()) if after.size else float("nan"),
                geometry_path=str(g) if g is not None else None,
                ventral_side=ventral_side if has_abd else None, bend_sign=bend_sign if has_abd else None)
    return dict(key=key, drop=None, traces=tr, events=events, cols=cols)
