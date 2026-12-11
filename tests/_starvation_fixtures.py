"""Synthetic fixtures for the per_analysis starvation (T) tests.

The layout copies the real October IAA-Sensitivity series (plan Facts): the same date/level mixing, so the
distinct within-date assignments are 144 (all hours) and 2 (day window), Oct 10 batch_2 runs two levels, the
30 h level has 7 flies and 1 h loses a third of its flies to the day window.
"""
from __future__ import annotations

import functools
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import tuck_data as td

SERIES_ODORS = ("isoamylacetate-1", "3-octonol-0.1", "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1",
                "hexanol-0.1", "linalool-1")
ODOR10SP_ODORS = ("isoamylacetate-1",) + SERIES_ODORS[1:] + ("paraffinoil-100", "isoamylacetate-1")  # IAA at 1 and 9
DESIGN = [  # (dataset, batch folder, date, first pre-test HH:MM, n flies); pre-test + post-test, 7 trials each
    ("IAA-Sensitivity-12-1", "october_06_batch_1",       "2026-10-06", "09:47", 8),
    ("IAA-Sensitivity-24-1", "october_06_batch_2",       "2026-10-06", "17:41", 8),
    ("IAA-Sensitivity-18-1", "october_07_batch_1_rig_3", "2026-10-07", "10:05", 1),
    ("IAA-Sensitivity-24-1", "october_07_batch_2",       "2026-10-07", "18:46", 8),
    ("IAA-Sensitivity-18-1", "october_08_batch_1",       "2026-10-08", "10:20", 8),
    ("IAA-Sensitivity-30-1", "october_08_batch_3",       "2026-10-08", "18:04", 7),
    ("IAA-Sensitivity-12-1", "october_09_batch_1",       "2026-10-09", "11:05", 8),
    ("IAA-Sensitivity-1-1",  "october_09_batch_2",       "2026-10-09", "14:10", 8),
    ("IAA-Sensitivity-6-1",  "october_09_batch_3",       "2026-10-09", "17:52", 8),
    ("IAA-Sensitivity-18-1", "october_10_batch_1",       "2026-10-10", "09:50", 8),
    ("IAA-Sensitivity-6-1",  "october_10_batch_2_rig_3", "2026-10-10", "18:35", 4),
    ("IAA-Sensitivity-18-1", "october_10_batch_2_rig_2", "2026-10-10", "17:50", 4),
    ("IAA-Sensitivity-1-1",  "october_12_batch_1",       "2026-10-12", "11:26", 8),
    ("IAA-Sensitivity-1-1",  "october_12_batch_2",       "2026-10-12", "17:26", 8),
    ("IAA-Sensitivity-1-1",  "september_20_batch_1",     "2026-09-20", "11:00", 3),   # before Oct 6: not series
]
OTHER = [  # (dataset, cohort, group, batch, date, HH:MM, n flies, phases, odors, odor_dur_s, starve_h)
    ("Hex-Sensitivity-1-0.1", "sensitivity", "unstarved", "november_12_batch_1", "2026-11-12", "11:00", 8,
     ("pretest", "testing"), SERIES_ODORS, 30.0, 1),
    ("IAA-Odor10sP-Training-24-1", "odor10sp", "trained", "december_05_batch_1", "2026-12-05", "10:30", 8,
     ("testing",), ODOR10SP_ODORS, 10.0, 24),
    ("IAA-Odor10sP-Control-24-1", "odor10sp", "control", "december_05_batch_1_rig_2", "2026-12-05", "10:30", 8,
     ("testing",), ODOR10SP_ODORS, 10.0, 24),
]
OCT3_BATCHES = {  # the real standard set: roster.csv's fly numbers per folder -> 23 / 20 flies, 11 / 10 folders
    "trained": (("july_20_batch_1_rig_2", (1, 2, 3)), ("july_20_batch_2", (1,)), ("july_20_batch_2_rig_3", (1,)),
                ("july_24_batch_2_rig_3", (1, 2, 3)), ("july_26_batch_1_rig_3", (2, 3)),
                ("july_27_batch_2_rig_3", (1, 2, 3)), ("july_29_batch_1_rig_3", (2, 3)),
                ("july_29_batch_2_rig_2", (2, 3)), ("july_29_batch_2_rig_3", (3,)),
                ("july_30_batch_1_rig_2", (1, 2, 3)), ("july_30_batch_1_rig_3", (1, 2))),
    "control": (("july_20_batch_1", (1, 2)), ("july_20_batch_1_rig_3", (1, 2, 3)), ("july_20_batch_2_rig_2", (1,)),
                ("july_24_batch_1_rig_3", (1, 2, 3)), ("july_24_batch_2_rig_2", (1, 2, 3)),
                ("july_25_batch_1_rig_3", (1,)), ("july_26_batch_1", (1,)), ("july_26_batch_1_rig_2", (2, 3)),
                ("july_27_batch_1_rig_3", (1, 2)), ("july_27_batch_2_rig_2", (1, 2))),
}
OCT3_ODORS = ("3-octonol-0.1", "isoamylacetate-1", "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1",
              "hexanol-0.1", "linalool-1", "3-octonol-0.1")    # testing trials 1..8, canonical as the layer has them (F1)
OCT3_TOKENS = ("3-octonol", "acv", "benzaldehyde", "citral", "ethylbutyrate", "hexanol", "linalool", "3-octonol")
OCT3_PER_ONLY = (("3Oct-Control-24-0.1", "july_26_batch_1", "1"),           # 0 geometry frames
                 ("3Oct-Training-24-0.1", "july_20_batch_1_rig_2", "3"),    # cd.ABDOMEN_UNUSABLE
                 ("3Oct-Training-24-0.1", "july_30_batch_1_rig_3", "1"))    # cd.ABDOMEN_UNUSABLE

_WIN = (9 * 60 + 40, 16 * 60 + 20)                       # the day window, minutes since midnight
_SIGNAL_INDEX = {"abd_moving": 0, "abd_speed": 1, "abd_bend": 2, "abd_dist": 3, "per_eu": 4, "per_speed": 5}
_ABD_SIGNALS = ("abd_moving", "abd_speed", "abd_bend", "abd_dist")
_SCORES = np.array([-1, 0, 2, 3, 4, 5])
_MONTHS = {m: i for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"), 1)}


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _in_day(hhmm: str) -> bool:
    return _WIN[0] <= _minutes(hhmm) < _WIN[1]


def _batch_date(batch: str) -> str:
    mon, day = str(batch).split("_")[:2]
    return f"2026-{_MONTHS[mon]:02d}-{int(day):02d}"


def _hours_of(dataset: str) -> float:
    return float(dataset.split("-")[2])


def _fly_rows(rng, *, dataset, cohort, group, starved, glue, batch, date, hhmm, n_flies, fly_numbers, phases,
              odors, tokens, odor_dur_s, starve_h, per_only, windowed, frozen_rescore):
    rows = []
    inw = _in_day(hhmm) if windowed else True
    for n in fly_numbers:
        fly_id = f"{dataset}/{batch}/fly{n}"
        fly_per_only = (dataset, batch, str(n)) in per_only
        for ph in phases:
            for k, odor in enumerate(odors, 1):
                key = f"{fly_id}/{ph}_{k}"
                score = int(rng.choice(_SCORES))
                tok = tokens[k - 1] if tokens else odor
                rows.append(dict(
                    trial_key=key, cohort=cohort, dataset=dataset, batch=batch, fly_number=str(n), fly_id=fly_id,
                    rig=td.rig_of(batch), date=date, phase=ph, trial_num=k, trial_pos=k, odor=odor,
                    odor_label=cd.ODOR_LABELS[odor], odor_on_s=30.0, odor_off_s=30.0 + odor_dur_s,
                    odor_dur_s=odor_dur_s, fps=40.0, start_hour=_minutes(hhmm) / 60.0, group=group,
                    starved=starved, glue=glue, score=score, responded=score >= 2,
                    rest_per_eu=float(rng.normal(1.5, 0.3)), has_abdomen=not fly_per_only,
                    abdomen_unusable=(cd.ABDOMEN_UNUSABLE.get((dataset, batch, str(n)), pd.NA)
                                      if fly_per_only else pd.NA),
                    tuck_onset=bool(rng.random() < 0.1), starve_h=float(starve_h), in_window=inw,
                    trial_label=f"{ph}_{k}_{tok}", odor_raw=tok,
                    score_source=("3oct_july_rescore" if frozen_rescore else "production"),
                    first_pretest_hhmm=hhmm))
    return rows


@functools.lru_cache(maxsize=None)
def _make_layer(with_out_of_window, with_3oct, oct3_per_only, trend, seed):
    rng = np.random.default_rng(seed)
    per_only = set(OCT3_PER_ONLY) if oct3_per_only else set()
    rows = []
    for ds, batch, date, hhmm, n in DESIGN:
        one_h = ds == "IAA-Sensitivity-1-1"
        rows += _fly_rows(
            rng, dataset=ds, cohort="sensitivity" if one_h else "iaa_starve_series",
            group="unstarved" if one_h else "series", starved=not one_h, glue="new", batch=batch, date=date,
            hhmm=hhmm, n_flies=n, fly_numbers=range(1, n + 1), phases=("pretest", "testing"),
            odors=SERIES_ODORS, tokens=None, odor_dur_s=30.0, starve_h=_hours_of(ds), per_only=per_only,
            windowed=True, frozen_rescore=False)
    for ds, cohort, group, batch, date, hhmm, n, phases, odors, dur, sh in OTHER:
        rows += _fly_rows(
            rng, dataset=ds, cohort=cohort, group=group, starved=cohort == "odor10sp", glue="new", batch=batch,
            date=date, hhmm=hhmm, n_flies=n, fly_numbers=range(1, n + 1), phases=phases, odors=odors,
            tokens=None, odor_dur_s=dur, starve_h=sh, per_only=per_only, windowed=cohort == "sensitivity",
            frozen_rescore=False)
    if with_3oct:
        for group, ds in (("trained", "3Oct-Training-24-0.1"), ("control", "3Oct-Control-24-0.1")):
            for batch, nums in OCT3_BATCHES[group]:
                rows += _fly_rows(
                    rng, dataset=ds, cohort="3oct_july", group=group, starved=True, glue="old", batch=batch,
                    date=_batch_date(batch), hhmm="10:00", n_flies=len(nums), fly_numbers=nums,
                    phases=("testing",), odors=OCT3_ODORS, tokens=OCT3_TOKENS, odor_dur_s=30.0, starve_h=24,
                    per_only=per_only, windowed=False, frozen_rescore=batch.endswith("_rig_3"))
    trials = pd.DataFrame(rows)
    if not with_out_of_window:
        series_like = trials["cohort"].isin(["sensitivity", "iaa_starve_series"])
        out = series_like & ~trials["first_pretest_hhmm"].map(_in_day)
        trials = trials[~out]
    trials = trials.drop(columns="first_pretest_hhmm").reset_index(drop=True)
    trials["score"] = trials["score"].astype("Int64")
    trials["responded"] = trials["responded"].astype("boolean")
    ev_rng = np.random.default_rng([seed, 1])
    ev = []
    for key, tuck, abd in zip(trials["trial_key"], trials["tuck_onset"], trials["has_abdomen"]):
        on = float(ev_rng.uniform(-10, 35))
        ev.append(dict(trial_key=key, kind="extension", onset_s=on, end_s=on + 0.5, peak_s=on + 0.25,
                       amp=float(ev_rng.uniform(0.5, 2)), direction="", window="odor"))
        if abd:
            on = float(ev_rng.uniform(-10, 35))
            ev.append(dict(trial_key=key, kind="abd_move", onset_s=on, end_s=on + 0.5, peak_s=on + 0.25,
                           amp=float(ev_rng.uniform(0.5, 2)), direction=str(ev_rng.choice(["up", "down"])),
                           window="odor"))
        if tuck:
            on = float(ev_rng.uniform(0, 3))
            ev.append(dict(trial_key=key, kind="tuck", onset_s=on, end_s=on + 0.5, peak_s=on + 0.25,
                           amp=float(ev_rng.uniform(0.5, 2)), direction="", window="odor"))
    events = pd.DataFrame(ev, columns=list(cd.EVENT_COLUMNS))
    info = trials.set_index("trial_key")[["starve_h", "has_abdomen"]].to_dict("index")
    return trials, events, info


def make_layer(*, with_out_of_window=True, with_3oct=False, oct3_per_only=False, trend=0.0, seed=0) -> dict:
    """``{"trials", "events", "traces"}``: a synthetic data layer shaped like ``cd.load_trials_all_hours``."""
    if oct3_per_only and not with_3oct:
        raise ValueError("oct3_per_only needs with_3oct")
    trials, events, info = _make_layer(bool(with_out_of_window), bool(with_3oct), bool(oct3_per_only),
                                       float(trend), int(seed))

    def traces(keys, signals):
        keys = [str(k) for k in keys]
        for s in signals:
            if s not in _SIGNAL_INDEX:
                raise KeyError(f"unknown signal {s!r}")
        for k in keys:
            if k not in info:
                raise KeyError(f"trial key not in the layer: {k}")
        out = {"keys": np.array(keys, dtype=str), "t": cd.T.copy()}
        n = cd.N_FRAMES
        for s in signals:
            arr = np.full((len(keys), n), np.nan, dtype=np.float32)
            for i, k in enumerate(keys):
                if s in _ABD_SIGNALS and not info[k]["has_abdomen"]:
                    continue
                r = np.random.default_rng([seed, zlib.crc32(k.encode()), _SIGNAL_INDEX[s]])
                if s == "abd_moving":
                    p = float(np.clip(0.45 - trend * info[k]["starve_h"] / 30, 0.02, 0.98))
                    v = (r.random(n) < p).astype(float)
                elif s == "abd_speed":
                    v = np.abs(r.normal(0, 10, n))
                elif s == "abd_bend":
                    v = 30 + r.normal(0, 5, n)
                elif s == "abd_dist":
                    v = np.abs(r.normal(0, 0.2, n))
                elif s == "per_eu":
                    v = np.abs(r.normal(0, 0.1, n))
                else:
                    v = np.abs(r.normal(0, 0.05, n))
                arr[i] = v
            out[s] = arr
        return out

    return {"trials": trials.copy(), "events": events.copy(), "traces": traces}


def make_roster() -> pd.DataFrame:
    """One row per ``DESIGN`` fly, shaped like ``td.load_roster`` without a window (``in_window`` False)."""
    rows = []
    for ds, batch, date, hhmm, n in DESIGN:
        first = pd.Timestamp(f"{date} {hhmm}")
        start = first - pd.Timedelta(minutes=2)
        for k in range(1, n + 1):
            rows.append(dict(dataset=ds, batch=batch, fly_number=str(k), fly_id=f"{ds}/{batch}/fly{k}",
                             rig=td.rig_of(batch), session_start=start, first_pretest=first,
                             start_hour=start.hour + start.minute / 60, in_window=False))
    return pd.DataFrame(rows)


def write_roster(trials: pd.DataFrame, path) -> Path:
    """The distinct (dataset, batch, fly_number) of the ``3oct_july`` rows as a ``roster.csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    j = trials[trials["cohort"] == "3oct_july"]
    d = j[["dataset", "batch", "fly_number"]].drop_duplicates()
    d.to_csv(path, index=False)
    return path


def july_scores_for(trials: pd.DataFrame) -> pd.DataFrame:
    """T's rescoring as ``score-july`` writes it, for the ``3oct_july`` rows (agrees with the layer)."""
    j = trials[trials["cohort"] == "3oct_july"]
    score = j["score"].astype(float)
    return pd.DataFrame({
        "dataset": j["dataset"].to_numpy(), "fly": j["batch"].to_numpy(),
        "fly_number": j["fly_number"].to_numpy(), "trial_label": j["trial_label"].to_numpy(),
        "frozen": (j["score_source"] == "3oct_july_rescore").to_numpy(), "score": score.to_numpy(),
        "prediction": (score >= 2).astype(int).to_numpy(), "responded": (score >= 2).to_numpy()})


def empty_flags(tmp_path) -> Path:
    """A flagged-flies CSV with only the header."""
    p = Path(tmp_path) / "flags" / "flagged-flys-truth.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("dataset,fly,fly_number,FLY-State(1, 0, -1),comment\n")
    return p
