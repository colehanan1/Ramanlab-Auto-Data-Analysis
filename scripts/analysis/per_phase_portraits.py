#!/usr/bin/env python3
"""R: abdomen-PER phase portraits (spec section 15). Hand-run.

Usage (real-data runs go through the slot and memory wrapper):

    PY="env PYTHONPATH=src /home/ramanlab/anaconda3/envs/yolo-env/bin/python3"
    scripts/analysis/run_heavy.sh --detach --name R-build   $PY scripts/analysis/per_phase_portraits.py build
    scripts/analysis/run_heavy.sh --detach --name R-analyze $PY scripts/analysis/per_phase_portraits.py analyze

``build`` selects R's trial pool from branch 0's data layer (``coupling_data``), stores the traces over the
store window, the matched-shuffle partners and the per-trial correlograms in ``_data/R_*``. ``analyze`` summarizes
every cell and runs every test, checkpointing each unit in ``_data/R_cache/``, and writes the CSVs.

Inputs : the coupling data layer (read-only), ``G_abdomen_phase/G2_speed_xcorr.csv`` and
         ``C_abdomen_coupling/C2_curl_within_1s.csv`` (read-only, quoted in ``R_comparison.csv``).
Outputs: ``<root>/_data/R_*`` and ``<root>/R_phase_portraits/``; nothing else is written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fly_stats as fs  # noqa: E402
from per_analysis import phase_portraits as pp  # noqa: E402
from per_analysis.tuck_data import RESULTS_ROOT  # noqa: E402

SIGNALS = ("abd_dist", "per_eu")
SHUFFLE_BY = ("cohort", "group", "phase", "odor")
BUILD_FILES = ("R_trials.parquet", "R_traces.npz", "R_xcorr.npz", "R_build_meta.json")

CELL_COLUMNS = ["cell_id", "split", "arm", "cohort", "sset", "level", "odors", "label", "n_trials", "n_flies",
                "n_batches", "powered", "odor_s", "per_dir", "per_exc", "per_exc_lo", "per_exc_hi", "per_range_eu",
                "abd_dir", "abd_range_eu", "area", "narea", "lead_area", "lead_area_lo", "lead_area_hi", "lead_narea",
                "lead_narea_lo", "lead_narea_hi", "n_boot_valid", "sense", "xc_lag_s", "xc_lag_lo_s", "xc_lag_hi_s",
                "xc_r", "xc_null_r", "xc_above_null", "xc_at_edge", "xc_raw_lag_s", "xc_raw_r", "area_delay",
                "lead_area_delay", "delay_alpha", "delay_beta", "t_peak_per_s", "t_peak_abd_s", "control_note", "note"]
COMPARISON_COLUMNS = ["source", "file", "kind", "group", "quantity", "value"]
TEST_COLUMNS = ["test_id", "family", "kind", "unit", "statistic", "cell_a", "cell_b", "label_a", "label_b",
                "n_trials_a", "n_flies_a", "n_trials_b", "n_flies_b", "n_units_a", "n_units_b", "n_mixed_units",
                "per_dir_a", "per_dir_b", "est_a", "est_b", "d", "d_lo", "d_hi", "p", "n_perm_valid", "p_holm", "note"]
ODOR_COLUMNS = ["odor", "odor_label", "sset", *TEST_COLUMNS]
PRIMARY_COLUMNS = ["kind", "id", "sset", "label", "n_trials", "n_flies", "per_dir", "estimate", "lo", "hi", "sense",
                   "lead_narea", "lead_narea_lo", "lead_narea_hi", "p", "p_holm", "n_valid", "note"]

_NAN = float("nan")
_STATE: dict = {}


def paths(root: Path) -> dict:
    root = Path(root)
    return {"out": root / "R_phase_portraits", "data": root / "_data", "cache": root / "_data" / "R_cache"}


def seed_of(s: str) -> int:
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


@dataclass(frozen=True)
class Params:
    n_boot: int
    n_perm: int
    data_sig: str
    constants: str


def _constants() -> str:
    return json.dumps({"area_win": pp.AREA_WIN_S, "base_win": pp.BASE_WIN_S, "lead_win": pp.LEAD_WIN_S,
                       "store_win": pp.STORE_WIN_S, "xcorr_max_lag_s": pp.XCORR_MAX_LAG_S,
                       "min_flies": pp.MIN_FLIES, "min_trials": pp.MIN_TRIALS, "chi2_95_2dof": pp.CHI2_95_2DOF},
                      sort_keys=True)


def ensure_cache(cache: Path, params: Params) -> None:
    """Reset R's own cell_*.npz / test_*.json when the parameters or the input build differ."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    pf = cache / "_params.json"
    try:
        same = json.loads(pf.read_text()) == asdict(params)
    except (OSError, ValueError):
        same = False
    if same:
        return
    for f in [*cache.glob("cell_*.npz"), *cache.glob("test_*.json")]:
        f.unlink()
    _atomic_text(pf, json.dumps(asdict(params)))


# --- atomic writers --------------------------------------------------------------------------------------

def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _atomic_text(path: Path, text: str) -> None:
    tmp = _tmp(path)
    tmp.write_text(text)
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays) -> None:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _g6(v: float) -> str:
    """6 significant digits; whole numbers keep a '.0' so a float column reads back as float whatever its values."""
    if not np.isfinite(v):
        return "" if np.isnan(v) else str(v)
    s = f"{v:.6g}"
    return s if any(c in s for c in ".en") else s + ".0"


def _atomic_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = _tmp(path)
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(_g6)
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.generic,)):
        return o.item()
    raise TypeError(f"not serializable: {type(o)}")


def _git_commit() -> str:
    """HEAD, with "-dirty" appended when the working tree has uncommitted changes (the run is then not
    reproducible from the commit alone)."""
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""
    return f"{head}-dirty" if head and dirty else head


# --- build -------------------------------------------------------------------------------------------------

def cmd_build(a) -> int:
    P = paths(a.root)
    data = P["data"]
    if not a.force and all((data / f).exists() for f in BUILD_FILES):
        print("[build] outputs exist; use --force to rebuild")
        return 0
    try:
        trials = cd.load_trials()
    except FileNotFoundError:
        print("[build] data layer missing: run per_coupling_data.py build first")
        return 1
    r = pp.r_trials(trials)                                          # a stale odor raises here, before any write
    keys = list(r["trial_key"])
    tr = cd.load_traces(keys=keys, signals=list(SIGNALS))
    pos = {k: i for i, k in enumerate(np.asarray(tr["keys"]).astype(str))}
    missing = [k for k in keys if k not in pos]
    if missing:
        raise KeyError(f"{len(missing)} trial keys missing from the loaded traces, e.g. {missing[:3]}")
    order = np.array([pos[k] for k in keys], dtype=int)
    sw = pp.window_frames(cd.T, pp.STORE_WIN_S)
    store = {s: np.asarray(tr[s])[order][:, sw].astype(np.float32) for s in SIGNALS}
    t = np.asarray(cd.T)[sw]
    aw = pp.window_frames(t, pp.AREA_WIN_S)
    max_lag = int(round(pp.XCORR_MAX_LAG_S * cd.FPS))

    n = len(r)
    partners = np.full((a.n_shuffle, n), -1, dtype=np.int64)
    for cohort in sorted(r["cohort"].unique()):
        rows = np.flatnonzero((r["cohort"] == cohort).to_numpy())
        r_c = r.iloc[rows].reset_index(drop=True)
        for s in range(a.n_shuffle):
            p = fs.matched_shuffle_partner(r_c, by=SHUFFLE_BY, seed=seed_of(f"shuffle|{cohort}|{s}"))
            partners[s, rows] = np.where(p >= 0, rows[np.maximum(p, 0)], -1)
    per, abd = store["per_eu"], store["abd_dist"]
    lags, obs = pp.trial_xcorr(per[:, aw], abd[:, aw], max_lag)
    null = np.full((a.n_shuffle, n, len(lags)), np.nan, dtype=np.float32)
    for s in range(a.n_shuffle):
        ok = partners[s] >= 0
        if ok.any():
            _, rr = pp.trial_xcorr(per[ok][:, aw], abd[partners[s][ok]][:, aw], max_lag)
            null[s][ok] = rr
    obs = np.asarray(obs, np.float32)

    data.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(data / "R_trials.parquet")
    r.to_parquet(tmp)
    os.replace(tmp, data / "R_trials.parquet")
    _atomic_npz(data / "R_traces.npz", keys=np.asarray(keys), t=t, abd_dist=abd, per_eu=per)
    _atomic_npz(data / "R_xcorr.npz", keys=np.asarray(keys), lags=np.asarray(lags), obs=obs, null=null,
                partners=partners)
    cmeta = Path(cd.DATA_DIR) / "coupling_build_meta.json"
    counts = (r.groupby(["cohort", "group", "phase"], dropna=False)
              .agg(n_trials=("trial_key", "size"), n_flies=("fly_id", "nunique")).reset_index())
    meta = dict(git_commit=_git_commit(), n_shuffle=int(a.n_shuffle),
                coupling_meta_sha1=hashlib.sha1(cmeta.read_bytes()).hexdigest() if cmeta.exists() else "missing",
                counts=counts.to_dict("records"),
                pool_counts=pp.pool_counts(trials).to_dict("records"),
                shared_odors=pp.shared_odors(r), odor_notes=pp.odor_notes(r),
                built_at=dt.datetime.now().isoformat(timespec="seconds"))
    _atomic_text(data / "R_build_meta.json", json.dumps(meta, default=_json_default, indent=1))
    by_c = r.groupby("cohort").agg(n=("trial_key", "size"), f=("fly_id", "nunique"))
    detail = ", ".join(f"{c} {row.n}/{row.f}" for c, row in by_c.iterrows())
    print(f"[build] done: {n} trials, {r['fly_id'].nunique()} flies ({detail}) -> {data}")
    return 0


# --- analyze: units of work -------------------------------------------------------------------------------

def _save_cell(path: Path, cell_id: str, res: dict) -> None:
    arrays = {k: np.asarray(res[k]) for k in pp.ARRAY_KEYS}
    scalars = {k: v for k, v in res.items() if k not in pp.ARRAY_KEYS}
    _atomic_npz(path, cell_id=np.array(cell_id), scalars=np.array(json.dumps(scalars, default=_json_default)),
                **arrays)


def _load_cell(path: Path, cell_id: str):
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["cell_id"]) != cell_id:
                return None
            res = json.loads(str(z["scalars"]))
            res.update({k: z[k] for k in pp.ARRAY_KEYS})
            return res
    except (OSError, ValueError, KeyError):
        return None


def run_cell(cell: pp.Cell) -> dict:
    S = _STATE
    path = S["cache"] / f"cell_{_sha1(cell.cell_id)[:16]}.npz"
    res = _load_cell(path, cell.cell_id)
    if res is not None:
        return res
    rows = np.flatnonzero(pp.cell_mask(S["r"], cell, S["shared"]))
    res = pp.summarize_cell(S["abd"][rows], S["per"][rows], S["fly"][rows], S["t"], S["obs"][rows],
                            S["null"][:, rows], S["lags"], fps=cd.FPS, n_boot=S["params"].n_boot,
                            seed=seed_of(cell.cell_id))
    r = S["r"].iloc[rows]
    cohort = pp.arm_cohort(cell.arm)
    res = dict(res)
    res.update(arm=cell.arm, cohort=cohort, sset=pp.arm_set(cell.arm) or "",
               n_batches=int((r["dataset"].astype(str) + "/" + r["batch"].astype(str)).nunique()),
               odor_s=float(cd.COHORTS[cohort].odor_s))
    _save_cell(path, cell.cell_id, res)
    return res


def _units(r: pd.DataFrame, unit: str) -> np.ndarray:
    if unit == "batch":
        return (r["dataset"].astype(str) + "/" + r["batch"].astype(str)).to_numpy()
    return r["fly_id"].astype(str).to_numpy()


TEST_METHOD = "unit_bootstrap_v3"      # a cached test of another method is recomputed (v2: batch tests reused fly draws)


def run_test(contrast: pp.Contrast) -> dict:
    S = _STATE
    path = S["cache"] / f"test_{_sha1(contrast.test_id)[:16]}.json"
    try:
        cached = json.loads(path.read_text())
        if cached.get("test_id") == contrast.test_id and cached.get("method") == TEST_METHOD:
            return cached
    except (OSError, ValueError):
        pass
    ca, cb = S["cell_by_id"][contrast.cell_a], S["cell_by_id"][contrast.cell_b]
    ra, rb = S["cell_res"][contrast.cell_a], S["cell_res"][contrast.cell_b]
    rows_a = np.flatnonzero(pp.cell_mask(S["r"], ca, S["shared"]))
    rows_b = np.flatnonzero(pp.cell_mask(S["r"], cb, S["shared"]))
    rows = np.concatenate([rows_a, rows_b])
    labels = np.array([contrast.cell_a] * len(rows_a) + [contrast.cell_b] * len(rows_b))
    sub = S["r"].iloc[rows]
    out = dict(test_id=contrast.test_id, method=TEST_METHOD, n_trials_a=int(ra["n_trials"]), n_flies_a=int(ra["n_flies"]),
               n_trials_b=int(rb["n_trials"]), n_flies_b=int(rb["n_flies"]), per_dir_a=float(ra["per_dir"]),
               per_dir_b=float(rb["per_dir"]), est_a=_NAN, est_b=_NAN, d=_NAN, d_lo=_NAN, d_hi=_NAN, p=_NAN,
               n_perm_valid=0, n_mixed_units=_NAN)
    if contrast.kind == "between":
        units = _units(sub, contrast.unit)
        out.update(n_units_a=len(set(units[: len(rows_a)])), n_units_b=len(set(units[len(rows_a):])))
    else:
        out.update(n_units_a=len(rows_a), n_units_b=len(rows_b))
    if not (ra["powered"] and rb["powered"]):
        _atomic_text(path, json.dumps(out, default=_json_default))
        return out
    params, seed = S["params"], seed_of(contrast.test_id)
    x, y, t = S["abd"][rows], S["per"][rows], S["t"]
    if contrast.kind == "between":
        key = "lead_area_reps" if contrast.statistic == "lead_area" else "lead_narea_reps"
        # the cells' own replicates are whole-FLY draws: reused only when the test's unit is the fly. A batch
        # contrast (3Oct July trained vs control, batch nested in group) lets between_area_test draw whole batches.
        reps = (dict(reps_a=np.asarray(ra[key], float), reps_b=np.asarray(rb[key], float))
                if contrast.unit == "fly" else {})
        res = pp.between_area_test(x, y, units, labels, t=t, a=contrast.cell_a, b=contrast.cell_b,
                                   n_perm=params.n_boot, seed=seed, statistic=contrast.statistic, **reps)
        lo, hi = res["d_lo"], res["d_hi"]
    else:
        strata = (sub["fly_id"].astype(str) + "/" + sub["phase"].astype(str)).to_numpy()
        res = pp.within_area_test(x, y, strata, labels, t=t, a=contrast.cell_a, b=contrast.cell_b,
                                  n_perm=params.n_perm, seed=seed, statistic=contrast.statistic)
        reps = pp.within_diff_bootstrap(x, y, sub["fly_id"].astype(str).to_numpy(), labels == contrast.cell_a,
                                        t=t, n_boot=params.n_boot, seed=seed + 1, statistic=contrast.statistic)
        lo, hi, _ = pp.ci_from_reps(reps)
    out.update(est_a=res["est_a"], est_b=res["est_b"], d=res["d"], d_lo=lo, d_hi=hi, p=res["p"],
               n_perm_valid=int(res["n_valid"]))
    if contrast.kind == "between":
        out.update(n_units_a=int(res["n_units_a"]), n_units_b=int(res["n_units_b"]))
    else:
        out.update(n_mixed_units=int(res["n_mixed_units"]))
    _atomic_text(path, json.dumps(out, default=_json_default))
    return out


def _map(fn, items, workers: int, label: str):
    """Results in order; one fork pool when workers > 1 (the workers read _STATE, nothing is pickled in)."""
    total = len(items)
    if workers <= 1:
        results = []
        for k, it in enumerate(items, 1):
            results.append(fn(it))
            print(f"[analyze] {label} {k}/{total} {getattr(it, 'cell_id', getattr(it, 'test_id', ''))}", flush=True)
        return results
    results = []
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for k, (it, res) in enumerate(zip(items, pool.imap(fn, items)), 1):
            results.append(res)
            print(f"[analyze] {label} {k}/{total} {getattr(it, 'cell_id', getattr(it, 'test_id', ''))}", flush=True)
    return results


# --- analyze: tables --------------------------------------------------------------------------------------

def _cells_frame(cells, results) -> pd.DataFrame:
    rows = []
    for c, res in zip(cells, results):
        row = {k: res.get(k, _NAN) for k in CELL_COLUMNS}
        row.update(cell_id=c.cell_id, split=c.split, arm=c.arm, level=c.level, odors=c.odors, label=c.label)
        rows.append(row)
    return pd.DataFrame(rows, columns=CELL_COLUMNS)


def _test_rows(contrasts, results, cell_res, cell_label) -> pd.DataFrame:
    rows = []
    for c, res in zip(contrasts, results):
        ra, rb = cell_res[c.cell_a], cell_res[c.cell_b]
        if not (ra["powered"] and rb["powered"]):
            note = "underpowered cell: not tested"
        else:
            note = pp.no_lead_note([(cell_label[c.cell_a], ra["sense"]), (cell_label[c.cell_b], rb["sense"])])
        row = {k: res.get(k, _NAN) for k in TEST_COLUMNS}
        row.update(test_id=c.test_id, family=c.family, kind=c.kind, unit=c.unit, statistic=c.statistic,
                   cell_a=c.cell_a, cell_b=c.cell_b, label_a=cell_label[c.cell_a], label_b=cell_label[c.cell_b],
                   note=note, p_holm=_NAN)
        rows.append(row)
    return pd.DataFrame(rows, columns=TEST_COLUMNS)


def _holm_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if len(df):
        df["p_holm"] = np.asarray(fs.holm(df["p"].to_numpy(float)), float)
    return df


def _comparison(root: Path) -> pd.DataFrame:
    rows = []
    g2 = root / "G_abdomen_phase" / "G2_speed_xcorr.csv"
    if g2.exists():
        for rec in pd.read_csv(g2).to_dict("records"):
            for q in ("n_trials", "peak_r", "peak_lag_s", "r_at_0", "null_r_at_0"):
                rows.append(dict(source="G2", file=g2.name, kind="", group=rec["group"], quantity=q, value=rec[q]))
    else:
        print(f"[analyze] comparison source missing: {g2}")
    c3 = root / "C_abdomen_coupling" / "C2_curl_within_1s.csv"
    if c3.exists():
        df = pd.read_csv(c3)
        for rec in df[df["when"] == "all"].to_dict("records"):
            for q in ("n_events", "n_flies", "median_lag_s", "abdomen_first_pct", "p_holm"):
                rows.append(dict(source="C3", file=c3.name, kind=rec["kind"], group=rec["group"], quantity=q,
                                 value=rec[q]))
    else:
        print(f"[analyze] comparison source missing: {c3}")
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def _cells_npz(path: Path, cells, results, t, lags, aw) -> None:
    n = len(cells)
    fly_cell, fly_x, fly_y = [], [], []
    for i, res in enumerate(results):
        k = len(res["fly_ids"])
        fly_cell.append(np.full(k, i, dtype=np.int64))
        fly_x.append(np.asarray(res["fly_x"], float).reshape(k, -1))
        fly_y.append(np.asarray(res["fly_y"], float).reshape(k, -1))
    stack = lambda key: np.stack([np.asarray(res[key], float) for res in results]) if n else np.empty(0)
    _atomic_npz(path, cell_ids=np.array([c.cell_id for c in cells]), t=t,
                x_median=stack("x_median"), y_mean=stack("y_mean"),
                fly_cell=np.concatenate(fly_cell) if n else np.empty(0, np.int64),
                fly_x=np.concatenate(fly_x) if n else np.empty((0, len(t))),
                fly_y=np.concatenate(fly_y) if n else np.empty((0, len(t))),
                ell_center=stack("ell_center"), ell_axes=stack("ell_axes"), ell_angle=stack("ell_angle"),
                xc_lags_s=np.asarray(lags, float) / cd.FPS, xc_mean=stack("xc_mean"), xc_lo=stack("xc_lo"),
                xc_hi=stack("xc_hi"), xc_null_mean=stack("xc_null_mean"), xc_null_lo=stack("xc_null_lo"),
                xc_null_hi=stack("xc_null_hi"), t_area=t[aw], delay_x=stack("delay_x"))


def cmd_analyze(a) -> int:
    started = dt.datetime.now().isoformat(timespec="seconds")
    P = paths(a.root)
    data, out, cache = P["data"], P["out"], P["cache"]
    if not all((data / f).exists() for f in BUILD_FILES):
        print("[analyze] run build first")
        return 1
    r = pd.read_parquet(data / "R_trials.parquet")
    tr = np.load(data / "R_traces.npz", allow_pickle=False)
    xc = np.load(data / "R_xcorr.npz", allow_pickle=False)
    keys = list(r["trial_key"])
    assert list(tr["keys"]) == keys and list(xc["keys"]) == keys, "R_traces / R_xcorr keys differ from R_trials"
    meta_bytes = (data / "R_build_meta.json").read_bytes()
    build_meta = json.loads(meta_bytes)
    t = np.asarray(tr["t"], float)
    aw = pp.window_frames(t, pp.AREA_WIN_S)
    shared = pp.shared_odors(r)
    cells = pp.plan_cells(r)
    contrasts = pp.plan_contrasts(cells)
    params = Params(n_boot=int(a.n_boot), n_perm=int(a.n_perm), data_sig=hashlib.sha1(meta_bytes).hexdigest(),
                    constants=_constants())
    out.mkdir(parents=True, exist_ok=True)
    if a.force:
        (cache / "_params.json").unlink(missing_ok=True)
    ensure_cache(cache, params)
    _STATE.clear()
    _STATE.update(r=r, abd=np.asarray(tr["abd_dist"]), per=np.asarray(tr["per_eu"]), fly=r["fly_id"].to_numpy().astype(str),
                  t=t, obs=np.asarray(xc["obs"]), null=np.asarray(xc["null"]), lags=np.asarray(xc["lags"]),
                  shared=shared, params=params, cache=cache, cell_by_id={c.cell_id: c for c in cells})

    results = _map(run_cell, cells, a.workers, "cell")
    cell_res = {c.cell_id: res for c, res in zip(cells, results)}
    cell_label = {c.cell_id: c.label for c in cells}
    _STATE["cell_res"] = cell_res
    test_res = _map(run_test, contrasts, a.workers, "test")

    cells_df = _cells_frame(cells, results)
    tests_all = _test_rows(contrasts, test_res, cell_res, cell_label)
    tab = np.array([c.table for c in contrasts])
    main_t = tests_all[(tab == "tests") & (tests_all["family"] != pp.FAMILY_3OCT).to_numpy()]
    oct_t = tests_all[(tab == "tests") & (tests_all["family"] == pp.FAMILY_3OCT).to_numpy()]
    # RULING R5: 3Oct July is its own exploratory Holm family; it never moves another test's Holm p
    tests = pd.concat([_holm_col(main_t.reset_index(drop=True)), _holm_col(oct_t.reset_index(drop=True))],
                      ignore_index=True)
    by_odor = _holm_col(tests_all[tab == "by_odor"].reset_index(drop=True))
    prim_tests = _holm_col(tests_all[tab == "primary"].reset_index(drop=True))

    odor_label = r.drop_duplicates("odor").set_index("odor")["odor_label"].to_dict()
    odor_rows = []
    for c, (_, row) in zip([c for c in contrasts if c.table == "by_odor"], by_odor.iterrows()):
        cb = _STATE["cell_by_id"][c.cell_b]
        odor_rows.append({"odor": cb.odors, "odor_label": odor_label.get(cb.odors, cd.ODOR_LABELS.get(cb.odors, "")),
                          "sset": pp.arm_set(cb.arm) or "", **row.to_dict()})
    by_odor_df = pd.DataFrame(odor_rows, columns=ODOR_COLUMNS)

    prim = []
    for arm in pp.R_ARMS:
        cid = f"cohort|{arm}|all|pooled"
        if cid not in cell_res:
            continue
        res, c = cell_res[cid], _STATE["cell_by_id"][cid]
        prim.append(dict(kind="cohort", id=cid, sset=res["sset"], label=c.label, n_trials=res["n_trials"],
                         n_flies=res["n_flies"], per_dir=res["per_dir"], estimate=res["lead_area"],
                         lo=res["lead_area_lo"], hi=res["lead_area_hi"], sense=res["sense"],
                         lead_narea=res["lead_narea"], lead_narea_lo=res["lead_narea_lo"],
                         lead_narea_hi=res["lead_narea_hi"], p=_NAN, p_holm=_NAN, n_valid=res["n_boot_valid"],
                         note=res["note"]))
    for _, row in prim_tests.iterrows():
        s = row["test_id"].rsplit("_", 1)[-1]
        prim.append(dict(kind="contrast", id=row["test_id"], sset=s,
                         label=f"starved minus unstarved, {pp.SET_WORDS[s]} (lead area)",
                         n_trials=row["n_trials_a"] + row["n_trials_b"], n_flies=row["n_flies_a"] + row["n_flies_b"],
                         per_dir=_NAN, estimate=row["d"], lo=row["d_lo"], hi=row["d_hi"], sense="",
                         lead_narea=_NAN, lead_narea_lo=_NAN, lead_narea_hi=_NAN, p=row["p"], p_holm=row["p_holm"],
                         n_valid=row["n_perm_valid"], note=row["note"]))
    primary = pd.DataFrame(prim, columns=PRIMARY_COLUMNS)

    comparison = _comparison(Path(a.root))
    pool = pd.DataFrame(build_meta["pool_counts"], columns=pp.POOL_COLUMNS)
    for c in ("flies_dropped", "phases", "sset"):
        pool[c] = pool[c].fillna("")
    _atomic_csv(out / "R_cells.csv", cells_df)
    _cells_npz(data / "R_cells.npz", cells, results, t, xc["lags"], aw)
    _atomic_csv(out / "R_primary.csv", primary)
    _atomic_csv(out / "R_area_tests.csv", tests)
    _atomic_csv(out / "R_area_by_odor.csv", by_odor_df)
    _atomic_csv(out / "R_comparison.csv", comparison)
    _atomic_csv(out / "R_pool_counts.csv", pool)
    _atomic_csv(out / "R_cohort_facts.csv", pp.cohort_facts(cd.load_trials(), cd.load_trials_all_hours()))
    n_powered = int(sum(bool(res["powered"]) for res in results))
    run_meta = dict(git_commit=_git_commit(), params=asdict(params), n_shuffle=int(build_meta["n_shuffle"]),
                    n_cells=len(cells), n_powered=n_powered, n_tests=len(contrasts), started=started,
                    finished=dt.datetime.now().isoformat(timespec="seconds"))
    _atomic_text(out / "R_run_meta.json", json.dumps(run_meta, indent=1))
    print(f"[analyze] {len(cells)} cells ({n_powered} powered), {len(contrasts)} tests -> {out}")
    return 0


# --- plot, all --------------------------------------------------------------------------------------------

def cmd_plot(a) -> int:
    from per_analysis import fig_style as st  # noqa: F401  (figure code pulls its colours from fig_style)
    import per_phase_portraits_figs as figs

    P = paths(a.root)
    if not ((P["out"] / "R_cells.csv").exists() and (P["data"] / "R_cells.npz").exists()):
        print("[plot] run analyze first")
        return 1
    inputs = figs.plot_inputs(a.root)
    ids = figs.figure_ids(inputs["cells"])
    only = [s.strip() for s in (a.only or "").split(",") if s.strip()]
    unknown = [s for s in only if s not in figs.FIGURES]
    if unknown:
        print(f"[plot] unknown figure id(s) {', '.join(unknown)}; known: {', '.join(figs.FIGURES)}")
        return 1
    if only:
        ids = [i for i in ids if i in only]
    P["out"].mkdir(parents=True, exist_ok=True)
    for fid in ids:
        path = figs.make(fid, inputs, P["out"])
        print(f"[plot] {fid} -> {path.name}", flush=True)
    print(f"[plot] wrote {len(ids)} figures -> {P['out']}")
    return 0


def cmd_animate(a) -> int:
    import importlib

    figs = importlib.import_module(f"{__package__}.per_phase_portraits_figs" if __package__
                                   else "per_phase_portraits_figs")

    P = paths(a.root)
    if not ((P["out"] / "R_cells.csv").exists() and (P["data"] / "R_cells.npz").exists()):
        print("[animate] run analyze first")
        return 1
    inputs = figs.plot_inputs(a.root)
    ids = [f"cohort|{arm}|all|pooled" for arm in figs._arms(inputs)]
    out_path = P["out"] / "R7_trajectory_animation.mp4"
    try:
        n = figs.render_animation(inputs, ids, out_path)
    except FileNotFoundError as e:
        if "ffmpeg" not in str(e):
            raise
        print("[animate] ffmpeg not found")
        return 1
    print(f"[animate] wrote {n} frames -> {out_path}")
    return 0


def cmd_all(a) -> int:
    for fn in (cmd_build, cmd_analyze, cmd_plot):
        rc = int(fn(a))
        if rc:
            return rc
    return 0


# --- parser -----------------------------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=RESULTS_ROOT)
    common.add_argument("--workers", type=int, default=4)
    common.add_argument("--force", action="store_true")
    common.add_argument("--n-shuffle", dest="n_shuffle", type=int, default=pp.N_SHUFFLE)
    common.add_argument("--n-boot", dest="n_boot", type=int, default=pp.N_BOOT)
    common.add_argument("--n-perm", dest="n_perm", type=int, default=pp.N_PERM)
    common.add_argument("--only", default="", help="plot: comma-separated figure ids (default all)")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "analyze", "plot", "all", "animate"):
        sub.add_parser(name, parents=[common])
    return ap


COMMANDS = {"build": cmd_build, "analyze": cmd_analyze, "plot": cmd_plot, "all": cmd_all, "animate": cmd_animate}


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    return int(COMMANDS[a.cmd](a))


if __name__ == "__main__":
    sys.exit(main())
