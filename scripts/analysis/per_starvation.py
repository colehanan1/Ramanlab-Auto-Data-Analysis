#!/usr/bin/env python3
"""T — starvation: the October IAA-Sensitivity series, 3Oct July trained vs control, Odor10sP / 3Oct on the scale.
Hand-run.

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_starvation.py {score-july,build,analyze,plot,all} \
        [--workers 4] [--allow-day-window-only]

(``analyze``, ``plot`` and ``all`` are added by later tasks; this file has ``score-july`` and ``build``.)

Inputs (read only): the data layer ``_data/coupling_*`` (``coupling_data``), the wide parquets, the live
``model_predictions.csv``, ``flagged-flys-truth.csv``, ``3Oct-July/_data/{roster,model_predictions_3oct_july}.csv``
and the raw folders (through ``tuck_data.load_roster``).

* ``score-july``: T's independent rescoring of the 3Oct July testing trials with the production scorer
  (cross-check only, F3). Writes ``_data/T_3oct_july_scores.csv`` and ``T_starvation_3Oct/T2_{scoring,pubfig,
  cross}check.csv``. It stops before scoring when the fly set differs from ``roster.csv``.
* ``build``: per-trial measures for the series, the contrast rows and the 3Oct July trials ->
  ``_data/T_trial_measures.parquet``; ``T1_day_window_removal.csv``, ``T1_level_counts.csv``, ``T1_units.csv``,
  ``T2_roster.csv`` and ``_data/T_july_crosscheck.csv``.

Exit codes: 0 ok; 2 no ``iaa_starve_series`` in the data layer; 3 the layer holds only day-window series rows
(rerun with ``--allow-day-window-only`` to continue without the all-hours view); 4 scoring checks failed; 5 the
3Oct July part was dropped (roster / score cross-check / missing scores).

Writes only ``Results/PER-Retractions/T_starvation_3Oct/`` and ``Results/PER-Retractions/_data/T_*``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import july_scores as js  # noqa: E402
from per_analysis import starvation as sv  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from scripts.analysis import mean_trace_score as mts  # noqa: E402

OUT = td.RESULTS_ROOT / "T_starvation_3Oct"
DATA = cd.DATA_DIR
MEASURES_PQ = "T_trial_measures.parquet"
JULY_SCORES = "T_3oct_july_scores.csv"
CELLS = "T_cells"
LIVE_PREDICTIONS = td.DATA_DIR / "model_predictions.csv"
CROSSCHECK_CSV = cd.JULY_PREDICTIONS            # the other session's independent rescoring; read only
JULY_CROSSCHECK = "T_july_crosscheck.csv"
LAYER_COHORTS = ("odor10sp", "sensitivity", "iaa_starve_series")
EXIT_NO_SERIES, EXIT_DAY_ONLY, EXIT_SCORING, EXIT_3OCT = 2, 3, 4, 5

_NOT_BUILT = "not built"
_META_COLS = ("trial_key", "cohort", "dataset", "batch", "fly_id", "fly_number", "group", "phase", "trial_num",
              "odor", "odor_raw", "odor_dur_s", "date", "starve_h", "glue", "has_abdomen", "score", "score_source")


def _print(msg: str) -> None:
    print(msg, flush=True)


# --- score-july --------------------------------------------------------------------------------------------
def score_july_cmd(*, wide_path=td.WIDE["testing"], live_csv=LIVE_PREDICTIONS,
                   pubfig_csvs=(js.PUBFIG_SCORE_CSV, js.PUBFIG_PCT_CSV), out_dir=None, data_dir=None,
                   settings: tuple[Path, int] | None = None, runner=None, cli: Path | None = None,
                   flagged_csv: Path | None = None, crosscheck_csv: Path | None = CROSSCHECK_CSV,
                   roster_csv: Path | None = None) -> int:
    out_dir = Path(OUT if out_dir is None else out_dir)
    data_dir = Path(DATA if data_dir is None else data_dir)
    wide = pd.read_parquet(wide_path, filters=[("dataset", "in", list(js.JULY_DATASETS))])
    rows = js.july_rows(wide, flagged_csv=flagged_csv)
    for r in js.roster_counts(rows).itertuples(index=False):
        _print(f"[score-july] {r.dataset}: {r.n_flies} flies / {r.n_batches} batch folders / "
               f"{r.n_trials} trials ({r.n_frozen} frozen)")
    roster_csv = Path(roster_csv) if roster_csv is not None else js.ROSTER_CSV
    diff = js.roster_diff(js.fly_set(rows, batch_col="fly"), roster_csv)
    if diff:
        for line in diff:
            _print(f"[score-july] {line}")
        return EXIT_SCORING
    _print(f"[score-july] roster: {len(js.fly_set(rows, batch_col='fly'))} flies equal {roster_csv.name}")

    model_path, threshold = settings or mts.model_settings_from_config(cd.operative_config())
    scores = js.score_july(rows, model_path=model_path, threshold=threshold, runner=runner, cli=cli)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(data_dir / JULY_SCORES, index=False)
    status = 0

    live = pd.read_csv(live_csv)
    chk = js.reproduction_check(scores, live)
    chk.to_csv(out_dir / "T2_scoring_check.csv", index=False)
    bad = int((~chk["match"]).sum())
    _print(f"[score-july] reproduction: {len(chk)} rows overlap {Path(live_csv).name}, {bad} mismatches")
    if chk.empty or bad:
        status = EXIT_SCORING

    pub = js.pubfig_check(scores, Path(pubfig_csvs[0]), Path(pubfig_csvs[1]), threshold=threshold)
    pub.to_csv(out_dir / "T2_pubfig_check.csv", index=False)
    _print(f"[score-july] pubfig: {int(pub['match'].sum())} of {len(pub)} values match")
    if not pub["match"].all():
        status = EXIT_SCORING

    xpath = out_dir / "T2_crosscheck.csv"
    if crosscheck_csv is not None and Path(crosscheck_csv).exists():
        x = js.reproduction_check(scores, pd.read_csv(crosscheck_csv))
        x.to_csv(xpath, index=False)
        xbad = int((~x["match"]).sum())
        _print(f"[score-july] cross-check: {len(x)} of {len(scores)} rows found in {Path(crosscheck_csv).name}, "
               f"{xbad} mismatches")
        if len(x) != len(scores) or xbad:
            status = EXIT_SCORING
    else:
        _print(f"[score-july] cross-check skipped: {crosscheck_csv}")
        if xpath.exists():
            xpath.unlink()                      # a stale file from this branch's own earlier run
    return status


# --- build -------------------------------------------------------------------------------------------------
def build(trials: pd.DataFrame, events: pd.DataFrame, roster: pd.DataFrame, traces, *, out_dir: Path,
          data_dir: Path, july_scores: pd.DataFrame | None = None, allow_day_window_only: bool = False,
          flagged_csv: Path | None = None, roster_csv: Path | None = None) -> dict:
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    status = 0

    series = sv.attach_window(sv.series_set(trials), roster)
    removal = sv.day_window_removal(roster)
    lay = series.groupby("level")["fly_id"].nunique().rename("n_flies_layer_all")
    lay_d = series[series["in_window"].astype(bool)].groupby("level")["fly_id"].nunique().rename("n_flies_layer_day")
    removal = removal.merge(lay, left_on="level", right_index=True, how="left") \
                     .merge(lay_d, left_on="level", right_index=True, how="left")
    removal[["n_flies_layer_all", "n_flies_layer_day"]] = removal[["n_flies_layer_all", "n_flies_layer_day"]] \
        .fillna(0).astype(int)
    removal.to_csv(out_dir / "T1_day_window_removal.csv", index=False)
    views = sv.views_available(series)
    _print("[build] day-window removal per level:\n" + removal.drop(columns="sessions").to_string(index=False))
    _print(f"[build] views: {views}")

    if removal["check_all_hours"].any() and not views["all_hours"]:
        _print("[build] the data layer holds only day-window series rows: rebuild it with every clock time, "
               "or rerun with --allow-day-window-only")
        if not allow_day_window_only:
            return {"status": EXIT_DAY_ONLY, "views": views, "measures": None, "removal": removal}

    sv.level_counts(series).to_csv(out_dir / "T1_level_counts.csv", index=False)
    sv.unit_table(series).to_csv(out_dir / "T1_units.csv", index=False)

    oct3 = trials[trials["cohort"] == "3oct_july"]
    drop_3oct = False
    if len(oct3):
        try:
            sv_roster = js.check_roster(oct3, roster_csv=roster_csv, flagged_csv=flagged_csv)
            sv_roster.to_csv(out_dir / "T2_roster.csv", index=False)
            if july_scores is None:
                raise ValueError("no T_3oct_july_scores.csv: run score-july first")
            js.crosscheck_scores(oct3, july_scores).to_csv(data_dir / JULY_CROSSCHECK, index=False)
        except (js.RosterError, FileNotFoundError, ValueError) as e:
            if isinstance(e, js.CrosscheckError):
                e.table.to_csv(data_dir / JULY_CROSSCHECK, index=False)
            _print(f"[build] 3Oct July part dropped: {e}")
            drop_3oct, status = True, EXIT_3OCT
    trials = trials[trials["cohort"] != "3oct_july"] if drop_3oct else trials

    in_series_keys = set(series["trial_key"])
    contrast = (cd.contrast_set_mask(trials, "pooled") & trials["cohort"].isin(["odor10sp", "sensitivity"])
                & trials["in_window"].astype(bool))
    is_oct3 = (trials["cohort"] == "3oct_july") & (trials["phase"] == "testing")
    in_series = trials["trial_key"].isin(in_series_keys)
    sel = in_series | contrast | is_oct3
    rows = trials[sel].copy()
    rows["in_contrast"] = contrast[sel].to_numpy()
    rows["in_series"] = in_series[sel].to_numpy()
    rows = rows.drop_duplicates("trial_key").reset_index(drop=True)
    sc = series.set_index("trial_key")
    for col in ("level", "session", "unit", "first_pretest"):
        rows[col] = rows["trial_key"].map(sc[col]) if col in sc else np.nan
    rows["level"] = rows["level"].astype("Int64")
    rows["in_window"] = np.where(rows["in_series"], rows["trial_key"].map(sc["in_window"]),
                                 rows["in_window"]).astype(bool)

    keys = rows["trial_key"].tolist()
    tr = traces(keys, list(sv.TRACE_SIGNALS))
    if [str(k) for k in tr["keys"]] != keys:
        raise ValueError("traces came back in another order than requested")
    meas = sv.trial_measures(rows, tr, events)
    meta = rows[list(_META_COLS) + ["in_contrast", "in_series", "level", "session", "unit", "in_window",
                                    "first_pretest"]]
    measures = meta.merge(meas, on="trial_key", how="left", validate="one_to_one")
    measures.to_parquet(data_dir / MEASURES_PQ, index=False)
    counts = measures.groupby("cohort")["trial_key"].count().to_dict()
    _print(f"[build] {len(measures)} trials measured: {counts}")
    return {"status": status, "views": views, "measures": measures, "removal": removal}


# --- commands ----------------------------------------------------------------------------------------------
def cmd_score_july(a) -> int:
    return score_july_cmd()


def _is_not_built(e: ValueError) -> bool:
    return _NOT_BUILT in str(e)


def cmd_build(a) -> int:
    msg = ("iaa_starve_series is not in the data layer: ask the coordinator to build it "
           "(per_coupling_data.py build --cohorts … iaa_starve_series)")
    try:
        trials = cd.load_trials_all_hours(cohorts=LAYER_COHORTS)
    except ValueError as e:
        if not _is_not_built(e):
            raise
        _print(msg)
        return EXIT_NO_SERIES
    if not (trials["cohort"] == sv.SERIES_COHORT).any():
        _print(msg)
        return EXIT_NO_SERIES
    try:
        trials = pd.concat([trials, cd.load_trials_all_hours(cohorts=("3oct_july",))], ignore_index=True)
    except ValueError as e:
        if not _is_not_built(e):
            raise
        _print("[build] 3oct_july is not in the data layer: the 3Oct July part is skipped")
    events = cd.load_events(kinds=["extension", "abd_move"])
    roster = td.load_roster(sv.SERIES_DATASETS, phases=("pretest", "testing"))
    sp = Path(DATA) / JULY_SCORES
    scores = pd.read_csv(sp, dtype={"fly_number": str}) if sp.exists() else None
    r = build(trials, events, roster, lambda k, s: cd.load_traces(k, s), out_dir=Path(OUT), data_dir=Path(DATA),
              july_scores=scores, allow_day_window_only=getattr(a, "allow_day_window_only", False))
    return int(r["status"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score-july", help="rescore the 3Oct July trials and run the reproduction checks")
    b = sub.add_parser("build", help="per-trial measures, level counts, units and the 3Oct checks")
    b.add_argument("--allow-day-window-only", action="store_true",
                   help="continue when the data layer holds only day-window series rows (no all-hours view)")
    a = ap.parse_args(argv)
    return {"score-july": cmd_score_july, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
