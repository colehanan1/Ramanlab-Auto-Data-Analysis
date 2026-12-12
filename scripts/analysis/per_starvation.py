#!/usr/bin/env python3
"""T — starvation: the October IAA-Sensitivity series, 3Oct July trained vs control, Odor10sP / 3Oct on the scale.
Hand-run.

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_starvation.py {score-july,build,analyze,plot,all} \
        [--workers 4] [--allow-day-window-only]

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
* ``plot``: the figures (24 without 3Oct, 30 with) from the analyze CSVs; every header is a question with its n.
* ``all``: ``build``, ``analyze``, then ``plot``.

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
import re
import subprocess
import sys
import textwrap
import zlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style as st  # noqa: E402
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


def three_set_ids(views: dict[str, bool]) -> set[str]:
    """The date-stratified headline-measure rows of every available view (both views are descriptive, R4/D2)."""
    return {f"trend|{v}|{s}|{sv.PRIMARY_MEASURE}|date" for v in sv.VIEWS if views.get(v) for s in sv.PRIMARY_SETS}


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
    """T1 trend rows: ``three_set`` (the headline measure's three Sensitivity sets, date-stratified, in each
    available view), ``family`` (``T1|date|<view>|<measure>`` for those, Holm across the three sets (D1), else
    ``T1|<date|none>|view|set``) and ``exploratory = True`` on every row (D2). No view is primary (R4)."""
    t = tests.copy()
    ids = three_set_ids(views)
    t["three_set"] = t["test_id"].isin(ids)
    strat = t["stratified"].astype(bool).map({True: "date", False: "none"})
    t["family"] = np.where(t["three_set"], "T1|date|" + t["view"] + "|" + t["measure"],
                           "T1|" + strat + "|" + t["view"] + "|" + t["set"])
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


# When a kind's records change shape or meaning, bump its version: its cached cells are recomputed on the next
# analyze and the other kinds' are reused. The seed comes from the cell id alone, so unchanged numbers come back
# unchanged. levels 2 (Analyses r3): session rows carry window_state and n_flies_day, not a 2-state in_window.
CELL_VERSION: dict[str, int] = {"levels": 2}


def _cell_path(cache_dir: Path, spec: dict) -> Path:
    v = CELL_VERSION.get(spec["kind"], 1)
    key = spec["cell_id"] if v == 1 else f"{spec['cell_id']}|v{v}"
    return Path(cache_dir) / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"


def run_cell(spec: dict, *, cache_dir: Path, params: Params) -> dict:
    """The cell's records: from ``_cell_path(cache_dir, spec)`` when present, else computed and saved atomically.
    Always returned as read back from the file, so a fresh and a cached cell are identical."""
    path = _cell_path(cache_dir, spec)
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


TREND_COLS = ["test_id", "family", "three_set", "exploratory", "view", "set", "measure", "stratified", "rho",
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
        pick("descriptive", view, s)
    other = [v for v in sv.VIEWS if v != view and views.get(v)]
    if other:
        for s in sv.PRIMARY_SETS:
            pick("descriptive", other[0], s)
    return pd.DataFrame(rows)


def _relabel_placed(pl: pd.DataFrame, placed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Placed groups' ``label`` from the current data (cached cells may hold an older label text; no refit)."""
    if not len(pl):
        return pl
    pl = pl.copy()
    for n, d in placed.items():
        pl.loc[(pl["kind"] == "placed") & (pl["name"] == n), "label"] = sv.placed_label(n, d)
    return pl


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
    res["T3_placement"] = _relabel_placed(fr.get("placement", pd.DataFrame()), placed)

    if len(oct3):
        t2 = fr["t2"]
        t2 = t2[T2_FIELDS + [c for c in t2.columns if c not in T2_FIELDS]]
        t2 = add_holm(t2)
        t2["exploratory"] = True      # R5: 3Oct July is its own exploratory family (batches nested in group)
        res["T2_tests"] = t2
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
                descriptive={"measure": sv.PRIMARY_MEASURE, "sets": list(sv.PRIMARY_SETS),
                             "first_view": primary_view(views), "requested_first_view": sv.PRIMARY_VIEW,
                             "confirmatory": False},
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


# --- figures (plot) ----------------------------------------------------------------------------------------
SET_MARKER = {"pre": "^", "post": "s", "pooled": "D"}
SET_TITLE = {s: cd.SENSITIVITY_SET_LABELS[s].removeprefix("Sensitivity, ") for s in sv.SETS}
PLACED_MARKER = {"odor10sp": "o", "odor10sp_control": "o", "3oct_july": "P"} | {
    f"sensitivity_{s}": SET_MARKER[s] for s in sv.SETS}
CELL_SHORT = ({f"{h} h": f"{h} h" for h in sv.LEVELS}
              | {"odor10sp": "Odor10sP", "odor10sp_control": "Odor10sP control", "3oct_july": "3Oct July"}
              | {f"sensitivity_{s}": f"Sensitivity {s}" for s in sv.SETS})
# Sideways shifts (hours) so markers placed at the same hour do not sit on top of each other.
DODGE = {"odor10sp": -1.2, "odor10sp_control": 1.2, "sensitivity_pre": -1.5, "sensitivity_post": 1.5,
         "sensitivity_pooled": 3.0, "3oct_july": 0.0}
SIGNAL_LABEL = {"abd_speed": "abdomen speed (deg/s)", "abd_dist": "abdomen tip distance (eye widths)",
                "per_eu": "proboscis distance (eye widths)"}
FONT = st.FONT_MIN
_N_FORMAT = "n = {t} trials, {f} flies"
# How much of a session lies inside the day window (sv.window_state): all, part (its rig folders started on both
# sides of a window edge) or none of its flies. One style per state on T1_design and on the T1 session ticks.
DESIGN_MARK = {"all": dict(mfc=st.TEXT), "part": dict(mfc=st.TEXT, mfcalt="white", fillstyle="left"),
               "none": dict(mfc="white")}
DESIGN_LABEL = {"all": "session inside the day window", "part": "session partly inside (label: flies in window)",
                "none": "session outside the day window"}
TICK_LS = {"all": "-", "part": "--", "none": ":"}
TICK_LABEL = {"all": "session mean, its flies all inside the day window",
              "part": "session mean, its flies partly inside the day window",
              "none": "session mean, its flies all outside the day window"}


def group_color(name: str) -> str:
    if name in ("odor10sp", "odor10sp_control"):
        return st.GROUP["odor10sp"]
    if name == "sensitivity" or name.startswith("sensitivity_"):
        return st.GROUP["sensitivity"]
    if name in ("3oct_july", "trained", "control"):
        return st.GROUP[name]
    raise KeyError(name)


def _join_and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def time_of_day_note(removal: pd.DataFrame) -> str:
    """The levels that only ran outside the day window and when, from the data (D2); '' when there are none."""
    ev = removal[(removal["n_flies_day"] == 0) & (removal["n_flies_all"] > 0)].sort_values("level")
    if ev.empty:
        return ""
    times = sorted(t for s in ev["sessions"].astype(str) for t in re.findall(r"\b\d{2}:\d{2}\b", s))
    levels = _join_and([str(int(v)) for v in ev["level"]])
    if not times:
        return f"{levels} h ran only outside the day window"
    return f"{levels} h ran only {times[0]}–{times[-1]}"


def _header(fig, title: str, subtitle: str) -> None:
    if not title.endswith("?"):
        raise ValueError("title must be a question (end with '?'): " + title)
    if "n = " not in subtitle:
        raise ValueError("subtitle must give n = <trials>, <flies>: " + subtitle)
    st.figure_header(fig, title, subtitle)
    fig.t_header = (title, subtitle)


def cell_n_text(rows: pd.DataFrame, *, width: int = 44) -> str:
    """The n block of one T3 panel: series levels by hours, then the placed groups, ``name trials/flies``."""
    sl = rows[rows["kind"] == "series_level"].sort_values("x_hours")
    order = {n: i for i, n in enumerate(sv.PLACED)}
    pl = rows[rows["kind"] == "placed"]
    pl = pl.iloc[np.argsort([order[n] for n in pl["name"]], kind="stable")] if len(pl) else pl
    entries = [f"{CELL_SHORT[r.name]} {int(r.n_trials)}/{int(r.n_flies)}"
               for r in pd.concat([sl, pl]).itertuples(index=False)]
    if not entries:
        return "n (trials/flies): none"
    lines, cur = [], "n (trials/flies): " + entries[0]
    for e in entries[1:]:
        cand = f"{cur} · {e}"
        if len(cand) <= width:
            cur = cand
        else:
            lines.append(cur + " ·")
            cur = e
    lines.append(cur)
    return "\n".join(lines)


def t2_n_text(curves: pd.DataFrame) -> str:
    c = curves[curves["odor_set"] == "all"]
    parts = []
    for part, sig in (("abdomen", "abd_speed"), ("PER", "per_eu")):
        r = {g: c[(c["signal"] == sig) & (c["group"] == g)].iloc[0] for g in ("trained", "control")}
        t, k = r["trained"], r["control"]
        parts.append(f"{part} n = {int(t.n_trials)} / {int(k.n_trials)} trials, {int(t.n_flies)} / {int(k.n_flies)} "
                     f"flies, {int(t.n_batches)} / {int(k.n_batches)} batches")
    return "; ".join(parts) + " (trained / control)"


# -- drawing helpers
def _point(ax, x, mean, lo, hi, *, color, marker="o", hollow=False, ms=7, powered=True, zorder=3, edge=None):
    c = color if powered else st.TEXT2
    kw = dict(marker=marker, ms=ms, color=c, mec=(edge if edge and powered else c), mfc="white" if hollow else c, ls="none", lw=1.2, zorder=zorder)
    if powered and np.isfinite(lo) and np.isfinite(hi):
        ax.errorbar([x], [mean], yerr=[[max(mean - lo, 0.0)], [max(hi - mean, 0.0)]], capsize=2.5, **kw)
    else:
        ax.plot([x], [mean], **kw)


def _ylim(vals, k: int = 0) -> tuple[float, float]:
    """Shared y-limits with headroom; the lower ``k`` label rows of underpowered notes sit under the data."""
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if not len(v):
        return 0.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or max(abs(hi), 1.0) * 0.1
    f = 0.08 if k == 0 else 0.06 * k + 0.08
    total = span / (1.0 - f - 0.08)
    return lo - f * total, hi + 0.08 * total


def _underpowered_notes(ax, cells) -> None:
    """One ``<cell>: underpowered (n = f flies, t trials)`` line per cell, stacked along the bottom of the axes."""
    for i, (_x, name, nf, nt) in enumerate(sorted(cells, key=lambda c: c[0])):
        ax.text(0.99, 0.02 + 0.055 * i, f"{name}: underpowered (n = {int(nf)} flies, {int(nt)} trials)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT, color=st.TEXT2)


def fmt_p(p: float, *, p_min: float) -> str:
    """A p value with its floor: never ``0.00``; a p at the smallest value the test can give prints as ``\u2264 p_min``."""
    if not np.isfinite(p):
        return "n/a"
    if np.isfinite(p_min) and p <= p_min * (1 + 1e-9):
        return f"\u2264 {p_min:.3g}"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.2g}"


NULL_MEASURES = ("evoked_abd_change",)       # the signed differences: their reading is above vs below 0


def _null_label(measure: str) -> str:
    return f"no change (0 {sv.MEASURE_INFO[measure].unit})"


def _null_handle() -> Line2D:
    return Line2D([], [], color=st.NULL, lw=1.0)


def _null_line(ax, measure: str) -> None:
    """The zero line of a signed-difference measure. Its name is a figure-legend entry (``_null_handle`` +
    ``_null_label``), never text inside the axes: there it sat on the markers and error bars near 0 (Analyses r3)."""
    if measure in NULL_MEASURES:
        ax.axhline(0, color=st.NULL, lw=1.0, zorder=1)


def _label_hours(ax, bottom: bool) -> None:
    ax.set_xlim(-3, 33)
    ax.set_xticks(list(sv.LEVELS))
    if bottom:
        ax.set_xlabel("hours starved (h)", fontsize=FONT)


def _wrap(s: str, width: int) -> str:
    return textwrap.fill(s, width)


def _tests_row(tests: pd.DataFrame, view: str, s: str, measure: str, stratified: bool):
    m = ((tests["view"] == view) & (tests["set"] == s) & (tests["measure"] == measure)
         & (tests["stratified"].astype(bool) == stratified))
    return tests[m].iloc[0] if m.any() else None


def _view_n(counts: pd.DataFrame) -> pd.DataFrame:
    """Trials and flies per (view, set) summed over the levels: a fly belongs to one level (D1)."""
    return counts.groupby(["view", "set"])[["n_trials", "n_flies"]].sum()


def _pooled_n(levels: pd.DataFrame, measure: str, views: dict[str, bool]) -> tuple[str, str]:
    view = "all_hours" if views.get("all_hours") else "day_window"
    d = levels[(levels["view"] == view) & (levels["set"] == "pooled") & (levels["measure"] == measure)]
    return view, _N_FORMAT.format(t=int(d["n_trials"].sum()), f=int(d["n_flies"].sum()))


# -- T1
def fig_design(units: pd.DataFrame, removal: pd.DataFrame):
    note = time_of_day_note(removal)
    u = units.copy()
    u["d"] = pd.to_datetime(u["date"])
    u["h"] = [int(a) + int(b) / 60 for a, b in (s.split(":") for s in u["first_pretest"].astype(str))]
    u = u.sort_values(["d", "h"]).reset_index(drop=True)          # one slot per session, in recording order
    start, end = sv.day_window()
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.3], left=0.06, right=0.99, top=0.82, bottom=0.12, wspace=0.06)
    ax = fig.add_subplot(gs[0])
    hh = lambda s: int(s[:2]) + int(s[3:]) / 60  # noqa: E731
    ax.axhspan(hh(start), hh(end), color=st.ODOR_SHADE, lw=0, zorder=0)
    for i, r in enumerate(u.itertuples(index=False)):
        ax.plot([i], [r.h], marker="o", ms=8, color=st.TEXT, ls="none", zorder=3, **DESIGN_MARK[r.window_state])
        label = f"{int(r.level)} h \u00b7 {int(r.n_flies)} flies"
        if r.window_state == "part":                       # rig folders on both sides of a window edge
            label += f"\n({int(r.n_flies_day)} in window)"
        ax.annotate(label, (i, r.h), xytext=(0, 8), textcoords="offset points", rotation=90, ha="center",
                    va="bottom", fontsize=FONT, color=st.TEXT)
    ax.set_xlim(-0.7, len(u) - 0.3)
    ax.set_ylim(21.5, 5.5)
    ax.set_xticks(range(len(u)))
    ax.set_xticklabels([f"{d.strftime('%b')} {d.day}" for d in u["d"]], rotation=90, fontsize=FONT)
    ax.set_ylabel("first pre-test start, earliest rig folder (clock time, h)", fontsize=FONT)
    ax.set_xlabel("recording date (one slot per session, in recording order)", fontsize=FONT)
    st.style_axes(ax)
    states = [k for k in sv.WINDOW_STATES if (u["window_state"] == k).any()]
    ax.legend([Line2D([], [], marker="o", color=st.TEXT, ls="none", **DESIGN_MARK[k]) for k in states]
              + [matplotlib.patches.Patch(color=st.ODOR_SHADE)],
              [DESIGN_LABEL[k] for k in states] + [f"day window {start}\u2013{end}"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=FONT)
    tab = fig.add_subplot(gs[1])
    tab.axis("off")
    rm = removal.sort_values("level")
    cells = [[f"{int(r.level)} h", str(int(r.n_flies_all)), str(int(r.n_flies_day)), f"{r.pct_removed:.0f} %"]
             for r in rm.itertuples(index=False)]
    t = tab.table(cellText=cells, colLabels=["level", "flies, all", "flies, day", "removed"], loc="upper center",
                  cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(FONT)
    t.scale(1.0, 1.9)
    tab.set_title("flies per level: all hours vs the day window", loc="left", fontsize=FONT)
    dwin = u[u["window_state"] != "none"].groupby("date")["level"].nunique()    # sessions with flies inside
    mixed = [pd.Timestamp(d).strftime("%b ") + str(pd.Timestamp(d).day) for d in dwin[dwin > 1].index]
    mix = (f"only {_join_and(mixed)} mix{'es' if len(mixed) == 1 else ''} levels inside the day window"
           if mixed else "no date mixes levels inside the day window")
    sub = (f"each marker is one session, at its earliest first pre-test; filled = all its flies inside the day "
           f"window ({start}\u2013{end}), half-filled = some (count in brackets), hollow = none; "
           f"{note + '; ' if note else ''}{mix}; n = {int(u['n_flies'].sum())} flies "
           f"({int(u['n_flies_day'].sum())} inside the day window), {len(u)} sessions")
    _header(fig, "When was each starvation level recorded?", sub)
    return fig


def _calibration_text(calibration) -> str:
    """Why the sessions-pooled p is not to be trusted: its false-positive rate in the simulated null (T1_calibration.csv)."""
    base = "sessions-pooled p ignores date, anti-conservative"
    if calibration is None or not len(calibration):
        return base + "; "
    c = calibration.set_index("scenario")
    if "null" not in c.index:
        return base + "; "
    return (f"{base} (false positives {100 * float(c.loc['null', 'reject_unstratified']):.1f} % under the null); ")


def fig_measure(levels, sessions, tests, measure, views, *, note, calibration=None):
    info = sv.MEASURE_INFO[measure]
    lv = levels[levels["measure"] == measure]
    ss = sessions[sessions["measure"] == measure]
    fig, axes = plt.subplots(3, 2, figsize=(16, 13.5), sharex=True, sharey=True)
    weak = lv[~lv["powered"].astype(bool)]
    k = int(weak.groupby(["view", "set"]).size().max()) if len(weak) else 0
    ylo, yhi = _ylim(list(lv[["mean", "lo", "hi"]].to_numpy().ravel()) + list(ss["mean"]), k)
    for i, s in enumerate(sv.SETS):
        for j, v in enumerate(sv.VIEWS):
            ax = axes[i, j]
            st.style_axes(ax)
            ax.set_ylim(ylo, yhi)
            _null_line(ax, measure)
            _label_hours(ax, bottom=i == 2)
            head = f"{SET_TITLE[s]} · {v.replace('_', ' ')}"
            if not views.get(v):
                ax.set_title(head, loc="left", fontsize=FONT)
                ax.text(0.5, 0.5, "all-hours rows not in the data layer", transform=ax.transAxes, ha="center",
                        va="center", fontsize=FONT, color=st.TEXT2)
                continue
            for r in ss[(ss["view"] == v) & (ss["set"] == s)].itertuples(index=False):
                ax.hlines(r.mean, r.level - 0.8, r.level + 0.8, color=st.TEXT2, lw=1.0, ls=TICK_LS[r.window_state],
                          zorder=2)
            d = lv[(lv["view"] == v) & (lv["set"] == s)].sort_values("level")
            weak = []
            for r in d.itertuples(index=False):
                _point(ax, r.level, r.mean, r.lo, r.hi, color=st.TEXT, powered=bool(r.powered))
                if not r.powered:
                    weak.append((r.level, f"{int(r.level)} h", r.n_flies, r.n_trials))
            _underpowered_notes(ax, weak)
            a = _tests_row(tests, v, s, measure, True)
            b = _tests_row(tests, v, s, measure, False)
            lines = [head]
            if a is not None:
                how = "exact" if bool(a["exact"]) else "Monte Carlo"
                lines.append(f"ρ = {a['rho']:.2f} (95 % CI {a['rho_lo']:.2f} to {a['rho_hi']:.2f}); "
                             + st.n_text(int(a["n_trials"]), int(a["n_flies"])))
                lines.append(f"exploratory p: within date {fmt_p(a['p'], p_min=a['p_min'])} ({how} over "
                             f"{int(a['n_distinct'])} assignments, smallest possible {a['p_min']:.3g})")
                if b is not None:
                    lines.append(f"exploratory p, sessions pooled {fmt_p(b['p'], p_min=b['p_min'])} "
                                 "(ignores date, anti-conservative)")
            ax.set_title("\n".join(lines), loc="left", fontsize=FONT)
    for ax in axes[:, 0]:
        ax.set_ylabel(_wrap(f"{info.label} ({info.unit})", 34), fontsize=FONT)
    fig.subplots_adjust(top=0.855, bottom=0.09, left=0.08, right=0.99, hspace=0.7, wspace=0.06)
    states = [k for k in sv.WINDOW_STATES if (ss["window_state"] == k).any()]
    handles = ([Line2D([], [], marker="o", color=st.TEXT)]
               + [Line2D([], [], color=st.TEXT2, lw=1.0, ls=TICK_LS[k]) for k in states]
               + [Line2D([], [], marker="o", color=st.TEXT2, ls="none")])
    labels = (["pooled level mean, 95 % CI (flies resampled)"] + [TICK_LABEL[k] for k in states]
              + ["underpowered level (no CI)"])
    if measure in NULL_MEASURES:
        handles.append(_null_handle())
        labels.append(_null_label(measure))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=FONT, bbox_to_anchor=(0.5, 0.0))
    view, pooled = _pooled_n(levels, measure, views)
    sub = ("points = pooled trial means, fly-bootstrap 95 % CI; ticks = session means, styled by how many of the "
           "session's flies are inside the day window; greyed = underpowered; descriptive, no confirmatory test "
           "(every p exploratory); Pre-/Post-exposure = before/after 6 IAA exposures; "
           + _calibration_text(calibration)
           + (f"{note}; " if note else "")
           + f"{view.replace('_', ' ')} pooled {pooled}")
    _header(fig, f"Does {info.noun} change with hours starved?", sub)
    return fig


def fig_summary(tests, counts, views, *, note):
    n = _view_n(counts)
    rows = {(v, s, m): _tests_row(tests, v, s, m, True) for v in sv.VIEWS if views.get(v) for s in sv.SETS
            for m in sv.MEASURES}
    fig, axes = plt.subplots(1, 2, figsize=(16, 10.5))
    off = dict(zip(sv.SETS, (-0.25, 0.0, 0.25)))
    labels = [_wrap(sv.MEASURE_INFO[m].label, 36) for m in sv.MEASURES]
    for ax, v in zip(axes, sv.VIEWS):
        st.style_axes(ax)
        ax.set_xlim(-1, 1)
        ax.set_ylim(len(sv.MEASURES) - 0.4, -0.6)
        ax.set_yticks(range(len(sv.MEASURES)))
        ax.set_yticklabels(labels if v == sv.VIEWS[0] else [], fontsize=FONT)
        lines = [v.replace("_", " ")]
        lines += [f"{SET_TITLE[s]}: " + (st.n_text(int(n.loc[(v, s), "n_trials"]), int(n.loc[(v, s), "n_flies"]))
                                         if (v, s) in n.index else "n = 0 trials, 0 flies") for s in sv.SETS]
        ax.set_title("\n".join(lines), loc="left", fontsize=FONT)
        if not views.get(v):
            ax.text(0.5, 0.5, "all-hours rows not in the data layer", transform=ax.transAxes, ha="center",
                    va="center", fontsize=FONT, color=st.TEXT2)
            continue
        ax.axvline(0, color=st.NULL, lw=1.0, zorder=1)
        ax.annotate("no trend", xy=(0, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", ha="left", va="top", fontsize=FONT, color=st.TEXT2)
        for i, m in enumerate(sv.MEASURES):
            for s in sv.SETS:
                r = rows[(v, s, m)]
                if r is None or not np.isfinite(r["rho"]):
                    continue
                y = i + off[s]
                ax.plot([r["rho_lo"], r["rho_hi"]], [y, y], color=st.TEXT, lw=1.2, zorder=2)
                ax.plot([r["rho"]], [y], marker=SET_MARKER[s], ms=6.5, color=st.TEXT, ls="none", zorder=3)
        ax.set_xlabel("Spearman ρ of trial values with hours starved", fontsize=FONT)
    fig.subplots_adjust(top=0.80, bottom=0.09, left=0.19, right=0.99, wspace=0.07)
    fig.legend([Line2D([], [], marker=SET_MARKER[s], color=st.TEXT, ms=6.5, lw=1.2) for s in sv.SETS],
               [SET_TITLE[s] for s in sv.SETS], loc="lower center", ncol=3, frameon=False, fontsize=FONT,
               bbox_to_anchor=(0.5, 0.0))
    v = "all_hours" if views.get("all_hours") else "day_window"
    tot = n.loc[(v, "pooled")]
    sub = ("Spearman ρ of trial values with hours starved; CI from flies resampled within each level, ignoring "
           "session and date clustering; descriptive, no confirmatory test; "
           + (f"{note}; " if note else "")
           + "each set's n per view is in the panel titles, each ρ uses the trials where its measure is defined; "
           + f"{v.replace('_', ' ')} pooled total {st.n_text(int(tot['n_trials']), int(tot['n_flies']))}")
    _header(fig, "Which behaviours change with hours starved in the October series?", sub)
    return fig


# -- T3
def _series_n(pl: pd.DataFrame) -> str:
    s = pl[(pl["kind"] == "series_level") & (pl["odor"] == "all") & (pl["measure"] == sv.PRIMARY_MEASURE)]
    return st.n_text(int(s["n_trials"].sum()), int(s["n_flies"].sum()))


def _draw_placement(ax, rows: pd.DataFrame, *, label_weak: bool, measure: str = "") -> list:
    """The series levels and the placed groups of one panel; returns the underpowered cells."""
    weak = []
    _null_line(ax, measure)
    sl = rows[rows["kind"] == "series_level"].sort_values("x_hours")
    ax.plot(sl["x_hours"], sl["mean"], color=st.TEXT2, lw=0.8, zorder=1)
    for r in sl.itertuples(index=False):
        _point(ax, r.x_hours, r.mean, r.lo, r.hi, color=st.TEXT, powered=bool(r.powered), ms=6)
        if not r.powered:
            weak.append((r.x_hours, CELL_SHORT[r.name], r.n_flies, r.n_trials))
    for r in rows[rows["kind"] == "placed"].itertuples(index=False):
        x = r.x_hours + DODGE.get(r.name, 0.0)
        _point(ax, x, r.mean, r.lo, r.hi, color=group_color(r.name), marker=PLACED_MARKER[r.name],
               hollow=r.name == "odor10sp_control", powered=bool(r.powered), ms=7, zorder=4)
        if not r.powered:
            weak.append((x, CELL_SHORT[r.name], r.n_flies, r.n_trials))
    if label_weak:
        _underpowered_notes(ax, weak)
    return weak


def _legend_top(fig) -> float:
    """Top of the legend: under the 3-line subtitle (in inches, so it holds for any figure height)."""
    return 0.945 - 0.6 / fig.get_figheight()


def _placement_legend(fig, pl: pd.DataFrame, *, with_n: bool, top: float, null: str = "") -> int:
    """The groups, and ``null`` (the zero line's name) when given; returns the number of entries."""
    a = pl[(pl["odor"] == "all") & (pl["measure"] == sv.PRIMARY_MEASURE)]
    handles = [Line2D([], [], marker="o", color=st.TEXT, ms=6, lw=0.8)]
    labels = ["October series, 1–30 h (post-test, shared odors)"]
    for name in sv.PLACED:
        r = a[(a["kind"] == "placed") & (a["name"] == name)]
        if r.empty:
            continue
        r = r.iloc[0]
        c = group_color(name)
        handles.append(Line2D([], [], marker=PLACED_MARKER[name], color=c, mfc="white" if name == "odor10sp_control"
                              else c, ms=7, ls="none"))
        labels.append(f"{r['label']} · {r['composition']}"
                      + (f" · {st.n_text(int(r['n_trials']), int(r['n_flies']))}" if with_n else ""))
    if null:
        handles.append(_null_handle())
        labels.append(null)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, top), ncol=1, frameon=False, fontsize=FONT)
    return len(labels)


def _t3_sub(pl: pd.DataFrame, note: str, *, by_odor: bool) -> str:
    view = str(pl["view"].iloc[0]).replace("_", " ") if "view" in pl else "all hours"
    ser = _series_n(pl)
    has3 = bool((pl["name"] == "3oct_july").any())
    tested = "Odor10sP and 3Oct July were" if has3 else "Odor10sP was"
    base = ("pooled means, fly-bootstrap 95 % CI, first 10 s of odor; "
            + ("each odor a stratum; panels list n (trials/flies)" if by_odor else
               "shared odors pooled (per odor: T3_by_odor_*); markers nudged sideways")
            + f"; vs series post-test, {view}"
            + (f", {note}" if note else "")
            + "; descriptive; series 1 h level also inside the Sensitivity markers (same flies, so 1 h agreement "
            + "is partly one set); "
            + f"{tested} tested after training (Pre-exposure: starved vs unstarved); series "
            + (f"{ser}, all shared odors" if by_odor else ser))
    return base


def _t3_title(pl: pd.DataFrame, by_odor: bool, measure: str | None = None) -> str:
    who = "Odor10sP" + (" and 3Oct July" if (pl["name"] == "3oct_july").any() else "")
    if by_odor:
        return f"Odor by odor, where do the starved cohorts sit on the October scale for {sv.MEASURE_INFO[measure].noun}?"
    return f"Where do {who} flies sit on the October starvation scale?"


def fig_placement(placement, odor_table, *, note):
    a = placement[placement["odor"] == "all"]
    ms = [m for m in sv.T3_MEASURES if (a["measure"] == m).any()]
    ncol = 2
    nrow = -(-len(ms) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(17, 3.6 * nrow + 4.0), squeeze=False)
    for ax, m in zip(axes.ravel(), ms):
        st.style_axes(ax)
        rows = a[a["measure"] == m]
        _draw_placement(ax, rows, label_weak=True, measure=m)
        ax.set_title(sv.MEASURE_INFO[m].label, loc="left", fontsize=FONT)
        ax.set_ylabel(sv.MEASURE_INFO[m].unit, fontsize=FONT)
        _label_hours(ax, bottom=True)
        lo, hi = _ylim(list(rows[["mean", "lo", "hi"]].to_numpy().ravel()), int((~rows["powered"].astype(bool)).sum()))
        ax.set_ylim(lo, hi)
    for ax in axes.ravel()[len(ms):]:
        ax.set_visible(False)
    top = _legend_top(fig)
    nulls = [m for m in ms if m in NULL_MEASURES]
    null = "; ".join(f"{_null_label(m)}, {sv.MEASURE_INFO[m].label.split(',')[0]} panel" for m in nulls)
    n_leg = _placement_legend(fig, placement, with_n=True, top=top, null=null)
    fig.subplots_adjust(top=top - (0.19 * n_leg + 0.25) / fig.get_figheight(), bottom=0.07, left=0.06, right=0.99,
                        hspace=0.5, wspace=0.12)
    _header(fig, _t3_title(placement, False), _t3_sub(placement, note, by_odor=False))
    return fig


def fig_placement_by_odor(placement, measure, *, note):
    pl = placement[placement["measure"] == measure]
    odors = [o for o in cd.ODOR_LABELS if (pl["odor"] == o).any()]
    panels = odors + ["all"]
    ncol = 4
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(18, 4.9 * nrow + 4.0), sharey=True, squeeze=False)
    weak = {o: pl[(pl["odor"] == o) & ~pl["powered"].astype(bool)].shape[0] for o in panels}
    ylo, yhi = _ylim(list(pl[["mean", "lo", "hi"]].to_numpy().ravel()), max(weak.values()))
    for ax, o in zip(axes.ravel(), panels):
        st.style_axes(ax)
        rows = pl[pl["odor"] == o]
        _draw_placement(ax, rows, label_weak=True, measure=measure)
        ax.set_title("all odors" if o == "all" else cd.ODOR_LABELS[o], loc="left", fontsize=FONT)
        ax.set_ylim(ylo, yhi)
        _label_hours(ax, bottom=True)
        ax.text(0.0, -0.2, cell_n_text(rows), transform=ax.transAxes, ha="left", va="top", fontsize=FONT,
                color=st.TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel(sv.MEASURE_INFO[measure].unit, fontsize=FONT)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    top = _legend_top(fig)
    n_leg = _placement_legend(fig, placement[placement["measure"] == sv.PRIMARY_MEASURE], with_n=False, top=top,
                              null=_null_label(measure) if measure in NULL_MEASURES else "")
    fig.subplots_adjust(top=top - (0.19 * n_leg + 0.25) / fig.get_figheight(), bottom=0.05, left=0.05, right=0.99,
                        hspace=0.75, wspace=0.08)
    _header(fig, _t3_title(placement, True, measure), _t3_sub(placement, note, by_odor=True))
    return fig


# -- T2
def _t2_part_n(curves: pd.DataFrame, signal: str, odor_set: str, group: str) -> str:
    r = curves[(curves["signal"] == signal) & (curves["odor_set"] == odor_set) & (curves["group"] == group)]
    if r.empty:
        return "n = 0"
    r = r.iloc[0]
    return f"n = {int(r.n_trials)} trials, {int(r.n_flies)} flies, {int(r.n_batches)} batches"


def fig_t2_traces(curves, signal, by_odor):
    sets = (["all"] if not by_odor else [s for s in dict.fromkeys(curves["odor_set"]) if s != "all"])
    groups = ("trained", "control")
    sig_lab = SIGNAL_LABEL[signal]
    fig, axes = plt.subplots(len(sets), 2, figsize=(14, 8.0 if not by_odor else 3.3 * len(sets) + 2.5),
                             squeeze=False)
    a_all = curves[curves["signal"] == signal]
    p_all = curves[curves["signal"] == "per_eu"]
    if not by_odor:
        a_all, p_all = a_all[a_all["odor_set"] == "all"], p_all[p_all["odor_set"] == "all"]
    else:
        a_all, p_all = a_all[a_all["odor_set"] != "all"], p_all[p_all["odor_set"] != "all"]
    alo, ahi = _ylim(list(a_all["value"]))
    plo, phi = _ylim(list(p_all["value"]))
    for i, s in enumerate(sets):
        for j, g in enumerate(groups):
            ax = axes[i, j]
            a = curves[(curves["signal"] == signal) & (curves["odor_set"] == s) & (curves["group"] == g)]
            p = curves[(curves["signal"] == "per_eu") & (curves["odor_set"] == s) & (curves["group"] == g)]
            if a.empty or p.empty:
                ax.set_visible(False)
                continue
            tw = st.twin_per_abdomen(ax, a["t_s"].to_numpy(), a["value"].to_numpy(),
                                     np.interp(a["t_s"], p["t_s"], p["value"]),
                                     abd_label=f"{sig_lab.replace('abdomen ', '')}, median" if by_odor
                                     else f"{sig_lab}, median across trials",
                                     per_label="PER (eye widths), mean" if by_odor
                                     else f"PER, {SIGNAL_LABEL['per_eu']}, mean across trials")
            st.shade_odor(ax, 30)
            ax.set_ylim(alo, ahi)
            tw.set_ylim(plo, phi)
            ax.set_xlabel("time from odor onset (s)", fontsize=FONT)
            ax.yaxis.label.set_size(FONT)
            tw.yaxis.label.set_size(FONT)
            head = g if not by_odor else f"{_odor_label(s)}: {g}"
            ax.set_title(f"{head}\nabdomen {_t2_part_n(curves, signal, s, g)}\nPER {_t2_part_n(curves, 'per_eu', s, g)}",
                         loc="left", fontsize=FONT)
    leg = next((a.get_legend() for a in axes.ravel() if a.get_visible() and a.get_legend() is not None), None)
    if leg is not None:                                  # one legend outside every axes (spec 18.3)
        handles, labels = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
        for a in axes.ravel():
            if a.get_legend() is not None:
                a.get_legend().remove()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=FONT,
                   bbox_to_anchor=(0.5, 0.0))
    H = fig.get_figheight()
    fig.subplots_adjust(top=0.945 - (1.55 if not by_odor else 1.1) / H, bottom=0.14 if not by_odor else 0.5 / H + 0.03,
                        left=0.07,
                        right=0.93, wspace=0.42, hspace=0.85)
    sub = ("abdomen: median across trials; PER: mean across trials; 0.1 s bins, 0.5 s running mean; no band; tested "
           f"after training; {t2_n_text(curves)}; tests are in T2_windows.png (batch permutation, Holm, MDD); "
           f"{T2_EXPL}")
    _header(fig, "Do 3Oct July flies move the abdomen and proboscis differently, trained vs control "
                 "(batch-confounded)?", sub)
    return fig


def _odor_label(s: str) -> str:
    odor, _, k = s.partition(" #")
    return f"{cd.ODOR_LABELS.get(odor, odor)} #{k}" if k else cd.ODOR_LABELS.get(odor, odor)


def _weak_note(r) -> str:
    bad = [f"{g} n = {int(r[f'n_trials_{g}'])} trials, {int(r[f'n_flies_{g}'])} flies" for g in ("trained", "control")
           if r[f"n_trials_{g}"] < sv.MIN_TRIALS or r[f"n_flies_{g}"] < sv.MIN_FLIES]
    return f"underpowered ({', '.join(bad)})" if bad else "underpowered"


T2_MARKER = {"trained": "o", "control": "s"}      # shape as well as colour, so greyed cells stay readable


def _t2_legend(fig) -> None:
    fig.legend([Line2D([], [], marker=T2_MARKER[g], color=group_color(g), mec=st.TEXT, ms=7, ls="none")
                for g in ("trained", "control")], ["trained", "control"], loc="lower center", ncol=2, frameon=False,
               fontsize=FONT, bbox_to_anchor=(0.5, 0.0))


def _test_set_label(s: str) -> str:
    if s == "all":
        return "all odors"
    odor, _, k = s.partition(" #")
    return f"{cd.ODOR_LABELS.get(odor, odor)}, presentation {k} (first test after training)"


T2_SUB = "tested after training; "
T2_EXPL = "exploratory (3Oct July is its own family, R5)"
T2_TAIL = " (batch label permutation, batches nested in group, Holm, MDD)"


def fig_t2_windows(tests, curves):
    w = tests[tests["kind"] == "window"]
    names = [x[0] for x in sv.T2_WINDOWS]
    fig, axes = plt.subplots(len(sv.T2_SIGNALS), len(sv.T2_TEST_SETS), figsize=(15, 11), sharey="row", squeeze=False)
    for i, sig in enumerate(sv.T2_SIGNALS):
        rows = w[w["signal"] == sig]
        lo, hi = _ylim(list(rows[["mean_t", "lo_t", "hi_t", "mean_c", "lo_c", "hi_c"]].to_numpy().ravel()))
        hi = hi + 0.25 * (hi - lo)
        for j, ts in enumerate(sv.T2_TEST_SETS):
            ax = axes[i, j]
            st.style_axes(ax)
            ax.set_ylim(lo, hi)
            d = rows[rows["test_set"] == ts].set_index("window").reindex(names)
            for g, key, dx in (("trained", "t", -0.13), ("control", "c", 0.13)):
                for x, (nm, r) in enumerate(d.iterrows()):
                    _point(ax, x + dx, r[f"mean_{key}"], r[f"lo_{key}"], r[f"hi_{key}"], color=group_color(g),
                           marker=T2_MARKER[g], edge=st.TEXT, powered=bool(r["powered"]), ms=7)
            for x, (nm, r) in enumerate(d.iterrows()):
                if bool(r["powered"]):
                    ax.text(x, 0.985, f"Holm p {r['p_holm']:.2f}\nMDD {r['mdd']:.3g}", transform=ax.get_xaxis_transform(),
                            ha="center", va="top", fontsize=FONT, color=st.TEXT)
            if not d.empty and not bool(d["powered"].all()):
                ax.text(0.5, 0.97, _weak_note(d.iloc[0]), transform=ax.transAxes, ha="center", va="top",
                        fontsize=FONT, color=st.TEXT2)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, fontsize=FONT)
            ax.set_xlim(-0.6, len(names) - 0.4)
            ax.set_title(f"{SIGNAL_LABEL[sig]} · {_test_set_label(ts)}", loc="left", fontsize=FONT)
            if j == 0:
                ax.set_ylabel(SIGNAL_LABEL[sig], fontsize=FONT)
            if i == len(sv.T2_SIGNALS) - 1:
                ax.set_xlabel("window (s from odor onset)", fontsize=FONT)
    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.07, right=0.99, hspace=0.42, wspace=0.06)
    _t2_legend(fig)
    sub = (f"pooled trial means with fly-bootstrap 95 % CI; {T2_SUB}{t2_n_text(curves)}; p from a batch-label "
           "permutation (batches nested in group, n_distinct assignments); Holm within each signal x odor set; "
           f"MDD = minimum detectable difference; {T2_EXPL}")
    _header(fig, "Do 3Oct July flies differ in each odor window, trained vs control (batch-confounded)?", sub)
    return fig


def fig_t2_measures(tests, curves):
    m = tests[tests["kind"] == "measure"].set_index("measure")
    ms = [x for x in sv.MEASURES if x in m.index]
    ncol = 4
    nrow = -(-len(ms) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(17, 4.2 * nrow + 2.0), squeeze=False)
    for ax, name in zip(axes.ravel(), ms):
        r = m.loc[name]
        st.style_axes(ax)
        for x, (g, key) in enumerate((("trained", "t"), ("control", "c"))):
            _point(ax, x, r[f"mean_{key}"], r[f"lo_{key}"], r[f"hi_{key}"], color=group_color(g),
                   marker=T2_MARKER[g], edge=st.TEXT, powered=bool(r["powered"]), ms=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["trained", "control"], fontsize=FONT)
        ax.set_xlim(-0.6, 1.6)
        lo, hi = _ylim([r["mean_t"], r["lo_t"], r["hi_t"], r["mean_c"], r["lo_c"], r["hi_c"]])
        ax.set_ylim(lo, hi)
        ax.set_ylabel(sv.MEASURE_INFO[name].unit, fontsize=FONT)
        res = (f"p = {r['p']:.2f}, Holm {r['p_holm']:.2f}, MDD {r['mdd']:.3g}" if bool(r["powered"])
               else _weak_note(r))
        ax.set_title(_wrap(sv.MEASURE_INFO[name].label, 42) + "\n" + res, loc="left", fontsize=FONT)
    for ax in axes.ravel()[len(ms):]:
        ax.set_visible(False)
    H = fig.get_figheight()
    fig.subplots_adjust(top=0.90 - 0.8 / H, bottom=0.08, left=0.05, right=0.99, hspace=0.62, wspace=0.28)
    _t2_legend(fig)
    sub = ("pooled trial means with fly-bootstrap 95 % CI; all odors; tested after training; "
           f"{t2_n_text(curves)}; p from a batch-label permutation, Holm across the 11 measures, MDD; "
           f"{T2_EXPL}")
    _header(fig, "Do 3Oct July flies differ in rest, pre-odor activity and odor responses, trained vs control "
                 "(batch-confounded)?", sub)
    return fig


def figures(out_dir: Path) -> Iterator[tuple[str, "matplotlib.figure.Figure"]]:
    """Every figure whose input CSVs exist in ``out_dir`` (24 without 3Oct, 30 with)."""
    matplotlib.use("Agg")
    out_dir = Path(out_dir)

    def rd(name: str) -> pd.DataFrame:
        return pd.read_csv(out_dir / name)

    levels, sessions, tests = rd("T1_levels.csv"), rd("T1_sessions.csv"), rd("T1_trend_tests.csv")
    counts, units, removal = rd("T1_level_counts.csv"), rd("T1_units.csv"), rd("T1_day_window_removal.csv")
    meta = json.loads((out_dir / "T_run_meta.json").read_text())
    views = {v: bool(meta["views"].get(v)) for v in sv.VIEWS}
    note = time_of_day_note(removal)
    calib = (pd.read_csv(out_dir / "T1_calibration.csv", keep_default_na=False)   # the scenario "null" is not NaN
             if (out_dir / "T1_calibration.csv").exists() else None)
    yield "T1_design.png", fig_design(units, removal)
    for m in sv.MEASURES:
        yield f"T1_{m}.png", fig_measure(levels, sessions, tests, m, views, note=note, calibration=calib)
    yield "T1_summary.png", fig_summary(tests, counts, views, note=note)
    placement, odor_set = rd("T3_placement.csv"), rd("T3_odor_set.csv")
    yield "T3_placement.png", fig_placement(placement, odor_set, note=note)
    for m in sv.T3_MEASURES:
        yield f"T3_by_odor_{m}.png", fig_placement_by_odor(placement, m, note=note)
    if (out_dir / "T2_curves.csv").exists() and (out_dir / "T2_tests.csv").exists():
        curves, t2 = rd("T2_curves.csv"), rd("T2_tests.csv")
        for sig, tag in (("abd_speed", "speed"), ("abd_dist", "distance")):
            yield f"T2_traces_{tag}.png", fig_t2_traces(curves, sig, by_odor=False)
            yield f"T2_traces_by_odor_{tag}.png", fig_t2_traces(curves, sig, by_odor=True)
        yield "T2_windows.png", fig_t2_windows(t2, curves)
        yield "T2_measures.png", fig_t2_measures(t2, curves)


def plot(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    paths = [st.save(fig, out_dir / name) for name, fig in figures(out_dir)]
    _print(f"[plot] {len(paths)} figures -> {out_dir}")
    return paths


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


def cmd_plot(a) -> int:
    out = Path(OUT)
    if not (out / "T1_levels.csv").exists():
        _print(f"{out / 'T1_levels.csv'} is missing: run analyze first")
        return 2
    plot(out)
    return 0


def cmd_all(a) -> int:
    status = cmd_build(a)
    if status in (EXIT_NO_SERIES, EXIT_DAY_ONLY):
        return status
    rc = cmd_analyze(a)
    if rc:
        return rc
    rc = cmd_plot(a)
    return rc if rc else status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score-july", help="rescore the 3Oct July trials and run the reproduction checks")
    b = sub.add_parser("build", help="per-trial measures, level counts, units and the 3Oct checks")
    b.add_argument("--allow-day-window-only", action="store_true",
                   help="continue when the data layer holds only day-window series rows (no all-hours view)")
    sub.add_parser("plot", help="figures from the analyze CSVs")
    for name, hlp in (("analyze", "checkpointed cells -> T1/T2/T3 tables"), ("all", "build, analyze, then plot")):
        q = sub.add_parser(name, help=hlp)
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--n-boot", type=int, default=2000)
        q.add_argument("--n-perm", type=int, default=10000)
        q.add_argument("--seed", type=int, default=0)
        if name == "all":
            q.add_argument("--allow-day-window-only", action="store_true")
    a = ap.parse_args(argv)
    return {"score-july": cmd_score_july, "build": cmd_build, "analyze": cmd_analyze, "plot": cmd_plot, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
