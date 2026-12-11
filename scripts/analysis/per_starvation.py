#!/usr/bin/env python3
"""T — starvation: the October IAA-Sensitivity series, 3Oct July trained vs control, Odor10sP / 3Oct on the scale.
Hand-run.

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_starvation.py {score-july,build,analyze,plot,all} \
        [--workers 4] [--allow-day-window-only]

(``plot`` is added by a later task; this file has ``score-july``, ``build``, ``analyze`` and ``all``.)

Inputs (read only): the data layer ``_data/coupling_*`` (``coupling_data``), the wide parquets, the live
``model_predictions.csv``, ``flagged-flys-truth.csv``, ``3Oct-July/_data/{roster,model_predictions_3oct_july}.csv``
and the raw folders (through ``tuck_data.load_roster``).

* ``score-july``: T's independent rescoring of the 3Oct July testing trials with the production scorer
  (cross-check only, F3). Writes ``_data/T_3oct_july_scores.csv`` and ``T_starvation_3Oct/T2_{scoring,pubfig,
  cross}check.csv``. It stops before scoring when the fly set differs from ``roster.csv``.
* ``build``: per-trial measures for the series, the contrast rows and the 3Oct July trials ->
  ``_data/T_trial_measures.parquet``; ``T1_day_window_removal.csv``, ``T1_level_counts.csv``, ``T1_units.csv``,
  ``T2_roster.csv`` and ``_data/T_july_crosscheck.csv``.

* ``analyze``: checkpointed cells under ``_data/T_cells/`` (a re-run continues) -> ``T1_{levels,sessions,trend_tests,
  primary,calibration}.csv``, ``T3_{odor_set,placement}.csv``, with 3Oct rows ``T2_{tests,curves}.csv``, and
  ``T_run_meta.json``. T1 has no confirmatory test (D2): every p is exploratory, Holm within its family.
* ``all``: ``build`` then ``analyze``.

Exit codes: 0 ok; 2 no ``iaa_starve_series`` in the data layer; 3 the layer holds only day-window series rows
(rerun with ``--allow-day-window-only`` to continue without the all-hours view); 4 scoring checks failed; 5 the
3Oct July part was dropped (roster / score cross-check / missing scores).

Writes only ``Results/PER-Retractions/T_starvation_3Oct/`` and ``Results/PER-Retractions/_data/T_*``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fly_stats as fs  # noqa: E402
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


# --- analyze -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    n_boot: int = 2000
    n_perm: int = 10000
    n_perm_mdd: int = 2000
    n_sims: int = 400
    n_perm_sim: int = 199
    seed: int = 0
    data_meta: str = ""            # sha1 of T_trial_measures.parquet on real runs: a rebuilt layer resets the cache


SCENARIOS = {"null": dict(beta=0.0, confound=0.0, date_sd=1.0),
             "null_date_confound": dict(beta=0.0, confound=2.0, date_sd=0.3),
             "planted_trend": dict(beta=3.0, confound=0.0, date_sd=1.0)}
_STRATA = ("date", "none")
_STATE: dict = {}                  # filled by analyze() before the pool forks


def _is_abdomen(measure: str) -> bool:
    return sv.MEASURE_INFO[measure].part == "abdomen"


def primary_view(views: dict[str, bool]) -> str:
    """``sv.PRIMARY_VIEW`` (read at call time) when available, else the one available view (R4: ordering only)."""
    if views.get(sv.PRIMARY_VIEW):
        return sv.PRIMARY_VIEW
    avail = [v for v in sv.VIEWS if views.get(v)]
    return avail[0] if avail else sv.PRIMARY_VIEW


def primary_ids(views: dict[str, bool]) -> set[str]:
    return {f"trend|{primary_view(views)}|{s}|{sv.PRIMARY_MEASURE}|date" for s in sv.PRIMARY_SETS}


def plan_cells(meas: pd.DataFrame, views: dict[str, bool]) -> list[dict]:
    """Every cell of the analysis, in run order. Cells carry no family and no primary flag, so flipping
    ``sv.PRIMARY_VIEW`` never invalidates a cached cell."""
    cells: list[dict] = []
    for view in sv.VIEWS:
        if not views.get(view):
            continue
        for s in sv.SETS:
            for m in sv.MEASURES:
                base = dict(view=view, set=s, measure=m)
                cells.append(dict(cell_id=f"levels|{view}|{s}|{m}", kind="levels", **base))
                for st in _STRATA:
                    cells.append(dict(cell_id=f"trend|{view}|{s}|{m}|{st}", kind="trend", strata=st, **base))
                cells.append(dict(cell_id=f"trend_ci|{view}|{s}|{m}", kind="trend_ci", **base))
    for sc in SCENARIOS:
        cells.append(dict(cell_id=f"calibration|{sc}", kind="calibration", scenario=sc))
    for m in sv.T3_MEASURES:
        cells.append(dict(cell_id=f"placement|{m}", kind="placement", measure=m))
    if (meas["cohort"] == "3oct_july").any():
        for m in sv.MEASURES:
            cells.append(dict(cell_id=f"t2|measure|{m}", kind="t2_measure", measure=m))
        for sig in sv.T2_SIGNALS:
            for ts in sv.T2_TEST_SETS:
                for w in sv.T2_WINDOWS:
                    cells.append(dict(cell_id=f"t2|window|{sig}|{ts}|{w[0]}", kind="t2_window", signal=sig,
                                      test_set=ts, window=w[0]))
    return cells


def assign_families(tests: pd.DataFrame, views: dict[str, bool]) -> pd.DataFrame:
    """T1 trend rows: ``primary`` (the three primary ids), ``family`` (``primary`` or ``T1|<date|none>|view|set``)
    and ``exploratory = True`` on every row (D2)."""
    t = tests.copy()
    prim = primary_ids(views)
    t["primary"] = t["test_id"].isin(prim)
    strat = t["stratified"].astype(bool).map({True: "date", False: "none"})
    t["family"] = np.where(t["primary"], "primary", "T1|" + strat + "|" + t["view"] + "|" + t["set"])
    t["exploratory"] = True
    return t


def add_holm(tests: pd.DataFrame) -> pd.DataFrame:
    """``p_holm`` within each non-empty ``family``; NaN p are left out (their p_holm stays NaN)."""
    t = tests.copy()
    t["p_holm"] = np.nan
    for fam, idx in t.groupby("family", sort=False).groups.items():
        if not isinstance(fam, str) or not fam:
            continue
        p = t.loc[idx, "p"].astype(float)
        ok = p.notna()
        if ok.any():
            t.loc[p.index[ok], "p_holm"] = np.asarray(fs.holm(p[ok].to_numpy()), dtype=float)
    return t


def ensure_cache(cache_dir: Path, params: Params) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pf = cache_dir / "_params.json"
    cur = asdict(params)
    old = json.loads(pf.read_text()) if pf.exists() else None
    if old != cur:
        for f in cache_dir.glob("*.json"):
            if f.name != "_params.json":
                f.unlink()
        pf.write_text(json.dumps(cur, sort_keys=True))


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _cell_seed(cell_id: str, params: Params) -> int:
    return params.seed + zlib.crc32(cell_id.encode()) % 10 ** 6


def _frame(view: str, which: str, measure: str) -> pd.DataFrame:
    d = _STATE["sets"][(view, which)]
    return d[d["has_abdomen"].astype(bool)] if _is_abdomen(measure) else d


def _recs(df: pd.DataFrame, **extra) -> list[dict]:
    out = df.to_dict("records")
    return [{**extra, **r} for r in out]


def _t2_frame(measure_or_signal_part: str):
    o = _STATE["oct3"]
    return o[o["has_abdomen"].astype(bool)] if measure_or_signal_part == "abdomen" else o


def _contrast(vals, d: pd.DataFrame, params: Params, seed: int) -> dict:
    return sv.batch_contrast(vals, d["fly_id"].to_numpy(), (d["dataset"] + "/" + d["batch"]).to_numpy(),
                             d["group"].to_numpy(), n_perm=params.n_perm, n_boot=params.n_boot,
                             n_perm_mdd=params.n_perm_mdd, seed=seed)


def _compute(spec: dict, params: Params, seed: int) -> dict:
    kind = spec["kind"]
    if kind == "levels":
        d = _frame(spec["view"], spec["set"], spec["measure"])
        key = dict(view=spec["view"], set=spec["set"], measure=spec["measure"])
        return {"levels": _recs(sv.level_table(d, spec["measure"], n_boot=params.n_boot, seed=seed), **key),
                "sessions": _recs(sv.session_table(d, spec["measure"]), **key)}
    if kind in ("trend", "trend_ci"):
        d = _frame(spec["view"], spec["set"], spec["measure"])
        x = pd.to_numeric(d[spec["measure"]], errors="coerce").to_numpy(float)
        key = dict(view=spec["view"], set=spec["set"], measure=spec["measure"])
        if kind == "trend_ci":
            lo, hi = sv.trend_ci(x, d["level"].to_numpy(), d["fly_id"].to_numpy(), n_boot=params.n_boot, seed=seed)
            return {"trend_ci": [dict(**key, rho_lo=lo, rho_hi=hi)]}
        date = spec["strata"] == "date"
        r = sv.stratified_trend_test(x, d["level"].to_numpy(), d["unit"].to_numpy(),
                                     d["date"].astype(str).to_numpy() if date else None,
                                     n_perm=params.n_perm, seed=seed)
        r = dict(r)
        r["levels"] = ";".join(str(v) for v in r["levels"])
        n_flies = int(d.loc[np.isfinite(x), "fly_id"].nunique())
        return {"trend": [dict(test_id=spec["cell_id"], **key, stratified=date, n_flies=n_flies, **r)]}
    if kind == "calibration":
        r = sv.calibrate(n_sims=params.n_sims, n_perm=params.n_perm_sim, seed=seed, **SCENARIOS[spec["scenario"]])
        return {"calibration": [dict(scenario=spec["scenario"], **r)]}
    if kind == "placement":
        st = _STATE
        if not st["placed"] or not len(st["ref"]):
            return {"placement": []}
        t = sv.placement_table(st["ref"], st["placed"], odors=st["odors"], measures=(spec["measure"],),
                               n_boot=params.n_boot, seed=seed)
        return {"placement": _recs(t, view=st["ref_view"])}
    if kind == "t2_measure":
        m = spec["measure"]
        part = sv.MEASURE_INFO[m].part
        d = _t2_frame(part)
        x = pd.to_numeric(d[m], errors="coerce").to_numpy(float)
        r = _contrast(x, d, params, seed)
        return {"t2": [dict(test_id=spec["cell_id"], family="T2_measures", kind="measure", part=part, measure=m,
                            signal="", test_set="all", window="", **r)]}
    if kind == "t2_window":
        sig, ts, w = spec["signal"], spec["test_set"], spec["window"]
        part = sv.T2_SIGNAL_PART[sig]
        o = _STATE["oct3"]
        j = [x[0] for x in sv.T2_WINDOWS].index(w)
        sel = _STATE["t2_masks"][ts].copy()
        if part == "abdomen":
            sel &= o["has_abdomen"].astype(bool).to_numpy()
        d = o[sel]
        x = _STATE["t2_windows"][sig][sel, j]
        r = _contrast(x, d, params, seed)
        return {"t2": [dict(test_id=spec["cell_id"], family=f"T2_windows|{sig}|{ts}", kind="window", part=part,
                            measure="", signal=sig, test_set=ts, window=w, **r)]}
    raise ValueError(f"unknown cell kind {kind!r}")


def run_cell(spec: dict, *, cache_dir: Path, params: Params) -> dict:
    """The cell's records: from ``cache_dir/<sha1(cell_id)[:16]>.json`` when present, else computed and saved
    atomically. Always returned as read back from the file, so a fresh and a cached cell are identical."""
    path = Path(cache_dir) / f"{hashlib.sha1(spec['cell_id'].encode()).hexdigest()[:16]}.json"
    if not path.exists():
        res = _compute(spec, params, _cell_seed(spec["cell_id"], params))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=_jsonable))
        os.replace(tmp, path)
    return json.loads(path.read_text())


def _git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unavailable"


def _frames(results: list[dict]) -> dict[str, pd.DataFrame]:
    out: dict[str, list] = {}
    for r in results:
        for k, v in r.items():
            out.setdefault(k, []).extend(v)
    return {k: pd.DataFrame(v) for k, v in out.items()}


TREND_COLS = ["test_id", "family", "primary", "exploratory", "view", "set", "measure", "stratified", "rho",
              "rho_lo", "rho_hi", "p", "p_holm", "exact", "n_distinct", "p_min", "n_trials", "n_flies", "n_units",
              "n_strata_mixed", "levels"]
T2_FIELDS = ["test_id", "family", "kind", "part", "measure", "signal", "test_set", "window"]


def _primary_table(t: pd.DataFrame, views: dict[str, bool]) -> pd.DataFrame:
    view = primary_view(views)
    rows = []

    def pick(role, v, s):
        base = f"trend|{v}|{s}|{sv.PRIMARY_MEASURE}"
        a = t[t["test_id"] == base + "|date"].iloc[0]
        un = t[t["test_id"] == base + "|none"].iloc[0]
        rows.append(dict(role=role, set=s, set_label=cd.SENSITIVITY_SET_LABELS[s], view=v,
                         measure=sv.PRIMARY_MEASURE, rho=a["rho"], rho_lo=a["rho_lo"], rho_hi=a["rho_hi"],
                         p=a["p"], p_holm=a["p_holm"], exploratory=bool(a["exploratory"]), exact=a["exact"],
                         n_distinct=a["n_distinct"], p_min=a["p_min"], p_unstratified=un["p"],
                         n_trials=a["n_trials"], n_flies=a["n_flies"], n_units=a["n_units"], levels=a["levels"]))
    for s in sv.PRIMARY_SETS:
        pick("primary", view, s)
    other = [v for v in sv.VIEWS if v != view and views.get(v)]
    if other:
        for s in sv.PRIMARY_SETS:
            pick("other_view_check", other[0], s)
    return pd.DataFrame(rows)


def analyze(meas: pd.DataFrame, traces, *, out_dir: Path, cache_dir: Path, params: Params, workers: int
            ) -> dict[str, pd.DataFrame]:
    start = _dt.datetime.now().isoformat(timespec="seconds")
    out_dir, cache_dir = Path(out_dir), Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_cache(cache_dir, params)
    meas = meas.reset_index(drop=True)
    series = meas[meas["in_series"].astype(bool)]
    views = sv.views_available(series)
    sets = {(v, s): sv.set_rows(sv.view_rows(series, v), s) for v in sv.VIEWS if views[v] for s in sv.SETS}

    # T3: the series' post-test at every clock time (the day window when all hours is unavailable) against the
    # placed groups; a placed group is a group of rows, each odor cell its own sample.
    ref_view = "all_hours" if views["all_hours"] else "day_window"
    ref = sv.set_rows(sv.view_rows(series, ref_view), "post")
    con = meas[meas["in_contrast"].astype(bool)]
    placed = {}
    o10 = con[con["cohort"] == "odor10sp"]
    placed["odor10sp"] = o10
    placed["odor10sp_control"] = o10[o10["group"] == "control"]
    sens = con[con["cohort"] == "sensitivity"]
    for s in sv.SETS:
        placed[f"sensitivity_{s}"] = sens[cd.sensitivity_set_mask(sens, s)]
    oct3 = meas[meas["cohort"] == "3oct_july"].reset_index(drop=True)
    if len(oct3):
        placed["3oct_july"] = oct3
    placed = {n: d for n, d in placed.items() if len(d)}
    odor_tab = sv.t3_odor_table(ref, placed)
    odors = odor_tab.loc[odor_tab["used"], "odor"].tolist()

    state = dict(sets=sets, ref=ref, placed=placed, odors=odors, ref_view=ref_view, oct3=oct3)
    if len(oct3):
        keys = oct3["trial_key"].tolist()
        tr = traces(keys, list(sv.T2_SIGNALS))
        if [str(k) for k in tr["keys"]] != keys:
            raise ValueError("traces came back in another order than requested")
        state["traces"] = {s: np.asarray(tr[s], dtype=float) for s in sv.T2_SIGNALS}
        state["t2_windows"] = {s: sv.window_means(state["traces"][s]) for s in sv.T2_SIGNALS}
        state["t2_masks"] = sv.t2_test_masks(oct3)
    _STATE.clear()
    _STATE.update(state)

    cells = plan_cells(meas, views)
    total = len(cells)
    run = functools.partial(run_cell, cache_dir=cache_dir, params=params)
    results = []
    if workers <= 1:
        it = map(run, cells)
        pool = None
    else:
        pool = mp.get_context("fork").Pool(workers)
        it = pool.imap(run, cells, chunksize=1)
    try:
        for i, r in enumerate(it, 1):
            results.append(r)
            if i % 20 == 0 or i == total:
                _print(f"[analyze] {i}/{total} cells")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    fr = _frames(results)
    res: dict[str, pd.DataFrame] = {}

    res["T1_levels"] = fr.get("levels", pd.DataFrame())
    res["T1_sessions"] = fr.get("sessions", pd.DataFrame())
    tests = fr["trend"].merge(fr["trend_ci"], on=["view", "set", "measure"], how="left", validate="many_to_one")
    tests = add_holm(assign_families(tests, views))
    res["T1_trend_tests"] = tests[TREND_COLS].reset_index(drop=True)
    res["T1_primary"] = _primary_table(res["T1_trend_tests"], views)
    res["T1_calibration"] = fr["calibration"]
    res["T3_odor_set"] = odor_tab
    res["T3_placement"] = fr.get("placement", pd.DataFrame())

    if len(oct3):
        t2 = fr["t2"]
        t2 = t2[T2_FIELDS + [c for c in t2.columns if c not in T2_FIELDS]]
        res["T2_tests"] = add_holm(t2)
        res["T2_curves"] = _t2_curves(oct3, state["traces"])
    else:
        for stale in ("T2_tests.csv", "T2_curves.csv"):
            if (out_dir / stale).exists():
                (out_dir / stale).unlink()     # this branch's own earlier output, now out of date

    for name, df in res.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    try:
        model, thr = mts.model_settings_from_config(cd.operative_config())
        scorer = {"model_path": str(model), "binary_threshold": thr}
    except Exception:
        scorer = "unavailable"
    meta = dict(git_commit=_git_head(), params=asdict(params), views=views,
                primary={"measure": sv.PRIMARY_MEASURE, "sets": list(sv.PRIMARY_SETS), "view": primary_view(views),
                         "requested_view": sv.PRIMARY_VIEW, "confirmatory": False},
                config=str(cd.operative_config()), scorer=scorer,
                inputs={"T_trial_measures.parquet": params.data_meta or "unavailable"},
                n_cells=total, started=start, ended=_dt.datetime.now().isoformat(timespec="seconds"))
    (out_dir / "T_run_meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable))
    return res


def _t2_curves(oct3: pd.DataFrame, traces: dict[str, np.ndarray]) -> pd.DataFrame:
    """Cohort curves per signal x presentation set x group, the counts over the trials each curve used."""
    sets = sv.presentation_sets(oct3)
    batch = (oct3["dataset"] + "/" + oct3["batch"]).to_numpy()
    fly = oct3["fly_id"].to_numpy()
    grp = oct3["group"].astype(str).to_numpy()
    ab = oct3["has_abdomen"].astype(bool).to_numpy()
    rows = []
    for sig in sv.T2_SIGNALS:
        stat = sv.T2_STAT[sig]
        for name, mask in sets.items():
            for g in ("trained", "control"):
                sel = mask & (grp == g)
                if sv.T2_SIGNAL_PART[sig] == "abdomen":
                    sel &= ab
                if not sel.any():
                    continue
                t, v = sv.trace_curve(traces[sig][sel], stat)
                rows.append(pd.DataFrame(dict(signal=sig, odor_set=name, group=g, t_s=t, value=v, stat=stat,
                                              n_trials=int(sel.sum()), n_flies=len(set(fly[sel])),
                                              n_batches=len(set(batch[sel])))))
    return pd.concat(rows, ignore_index=True)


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


def cmd_analyze(a) -> int:
    path = Path(DATA) / MEASURES_PQ
    if not path.exists():
        _print(f"{path} is missing: run build first")
        return 2
    meas = pd.read_parquet(path)
    params = Params(n_boot=a.n_boot, n_perm=a.n_perm, seed=a.seed, data_meta=hashlib.sha1(path.read_bytes()).hexdigest())
    analyze(meas, lambda k, s: cd.load_traces(k, s), out_dir=Path(OUT), cache_dir=Path(DATA) / CELLS, params=params,
            workers=a.workers)
    return 0


def cmd_all(a) -> int:
    status = cmd_build(a)
    if status in (EXIT_NO_SERIES, EXIT_DAY_ONLY):
        return status
    rc = cmd_analyze(a)
    return rc if rc else status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score-july", help="rescore the 3Oct July trials and run the reproduction checks")
    b = sub.add_parser("build", help="per-trial measures, level counts, units and the 3Oct checks")
    b.add_argument("--allow-day-window-only", action="store_true",
                   help="continue when the data layer holds only day-window series rows (no all-hours view)")
    for name, hlp in (("analyze", "checkpointed cells -> T1/T2/T3 tables"), ("all", "build, then analyze")):
        q = sub.add_parser(name, help=hlp)
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--n-boot", type=int, default=2000)
        q.add_argument("--n-perm", type=int, default=10000)
        q.add_argument("--seed", type=int, default=0)
        if name == "all":
            q.add_argument("--allow-day-window-only", action="store_true")
    a = ap.parse_args(argv)
    return {"score-july": cmd_score_july, "build": cmd_build, "analyze": cmd_analyze, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
