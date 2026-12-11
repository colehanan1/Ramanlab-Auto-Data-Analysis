#!/usr/bin/env python3
"""Branch L: event-triggered averages at 40 fps (spec section 9). Hand-run, never wired into the pipeline.

Real-data runs go through the slot and memory wrapper (3 global slots, MemoryMax=12G), always detached:

    PY="env PYTHONPATH=src /home/ramanlab/anaconda3/envs/yolo-env/bin/python3"
    scripts/analysis/run_heavy.sh --detach --name L-build   $PY scripts/analysis/per_triggered.py build
    scripts/analysis/run_heavy.sh --detach --name L-analyze $PY scripts/analysis/per_triggered.py analyze --workers 4
    scripts/analysis/run_heavy.sh --detach --name L-plot    $PY scripts/analysis/per_triggered.py plot
    (``all`` runs the three.)

Inputs (read-only): branch 0's data layer (``_data/coupling_*``) and Part C's ``_data/abdomen_coupling_events.csv``.
Outputs: ``Results/PER-Retractions/L_triggered_40fps/`` (CSVs, figures, run meta) and ``_data/L_*``
(``L_trials.parquet``, ``L_events.parquet``, the checkpoints in ``L_cells/``). Nothing else is written.

* ``build``   selects the analysis trials and every trigger's events (eligible and excluded, with the reason).
* ``analyze`` runs every analysis cell (checkpointed under ``_data/L_cells/``; the checkpoints are discarded when
  the parameters, the data-layer build or L's code change), applies the Holm families and writes the tables.
* ``plot``    draws the figures from the tables (Task 4).

The primary question is set in ONE place, ``PRIMARY = (trigger, signal)``: the primary cell ids, the L0 figure
and the rows of ``L_primary.csv`` all derive from it. Its family is the 4 vs-shuffle-null tests of
``PRIMARY_GROUPS`` (Odor10sP and the three Sensitivity sets), Holm over 4; every other test is exploratory,
Holm within its figure.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import warnings
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import abdomen_coupling as ac  # noqa: E402
from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fly_stats as fs  # noqa: E402
from per_analysis import triggered as tg  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

OUT = td.RESULTS_ROOT / "L_triggered_40fps"
CACHE = cd.DATA_DIR / "L_cells"
TRIALS_PQ = cd.DATA_DIR / "L_trials.parquet"
EVENTS_PQ = cd.DATA_DIR / "L_events.parquet"
C1_EVENTS = cd.DATA_DIR / "abdomen_coupling_events.csv"            # Part C's own event table (read-only)

SIGNALS = ("per_eu", "per_speed", "abd_bend_rel", "abd_dist", "abd_speed", "abd_bend")
FIGURE = {"groups": "L1_{trigger}_starved_vs_unstarved", "trained_vs_control": "L2_{trigger}_trained_vs_control",
          "window": "L3_{trigger}_by_window", "odor": "L4_{trigger}_by_odor"}
C1_FIGURE = "L5_comparison_with_C1"

PRIMARY = ("tuck", "abd_bend_rel")                  # (trigger, signal) of the primary question; the one switch
PRIMARY_GROUPS = ("odor10sp", *tg.SENS_GROUPS)

CODE_FILES = (Path(tg.__file__), Path(__file__), Path(fs.__file__))
_PRIMARY_P = "primary"
_COMPARISONS = ("vs_shuffle_null", "vs_jitter_null", "between_groups")
# C1's group labels -> L's cells (C1's "Unstarved" is the nearest to each of L's three Sensitivity sets)
C1_MAP = (("Odor10sP Trained", "trained_vs_control", "trained"), ("Odor10sP Control", "trained_vs_control", "control"),
          *(("Unstarved", "groups", g) for g in tg.SENS_GROUPS))
_GROUP_RANK = {g: i for i, g in enumerate([*tg.GROUP_ORDER, "trained", "control"])}


def primary_cell_ids() -> list[str]:
    """The 4 cells of the primary family, in ``PRIMARY_GROUPS`` order (reads ``PRIMARY`` at call time)."""
    return [f"{PRIMARY[0]}|groups|{g}|all|{PRIMARY[1]}" for g in PRIMARY_GROUPS]


def control_check_id() -> str:
    """The Odor10sP-control cell of the control-only check (section 4.1)."""
    return f"{PRIMARY[0]}|trained_vs_control|control|all|{PRIMARY[1]}"


def code_hash(paths: Sequence[Path] | None = None) -> str:
    h = hashlib.sha1()
    for p in (CODE_FILES if paths is None else paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Params:
    n_boot: int = 2000
    n_null: int = 200
    n_perm: int = 2000
    seed: int = 0
    data_meta: str = ""                              # sha1 of coupling_build_meta.json on real runs


# ---------------------------------------------------------------------------------------------- build
def _count_table(ev: pd.DataFrame) -> pd.DataFrame:
    cols = ["trigger", "cohort", "group", "phase", "window", "reason"]
    g = ev.groupby(cols, dropna=False, sort=False)
    out = g.agg(n_events=("event_id", "size"), n_trials=("trial_key", "nunique"), n_flies=("fly_id", "nunique"))
    return out.reset_index()


def build(trials: pd.DataFrame, events: pd.DataFrame, *, out_dir: Path, data_dir: Path):
    """Analysis trials and every trigger's events (eligible and excluded) -> ``L_trials/L_events`` + counts."""
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    atr = tg.analysis_trials(trials)
    ev = pd.concat([tg.select_events(events, atr, t).assign(trigger=t) for t in tg.TRIGGERS], ignore_index=True)
    atr.to_parquet(data_dir / "L_trials.parquet")
    ev.to_parquet(data_dir / "L_events.parquet")
    _count_table(ev).to_csv(out_dir / "L_event_counts.csv", index=False)
    for g in tg.split_groups(atr, "groups"):
        m = tg.group_mask(atr, "groups", g)
        print(f"  {g}: {int(m.sum())} trials, {atr.loc[m, 'fly_id'].nunique()} flies")
    el = ev[ev["eligible"]]
    for t in tg.TRIGGERS:
        parts = [f"{g} {int(tg.group_mask(el[el['trigger'] == t], 'groups', g).sum())}"
                 for g in tg.split_groups(atr, "groups")]
        print(f"  {t}: eligible events " + ", ".join(parts))
    return atr, ev


# ---------------------------------------------------------------------------------------------- cells
def plan_cells(atr: pd.DataFrame, ev: pd.DataFrame) -> list[dict]:
    """Every analysis cell (see the module docstring); ``primary`` marks the 4 cells of ``primary_cell_ids()``."""
    prim = set(primary_cell_ids())
    groups = tg.split_groups(atr, "groups")
    odors = tg.shared_odors(atr)
    cells = []

    def add(trig, split, group, stratum, signal, role):
        cid = f"{trig}|{split}|{group}|{stratum}|{signal}"
        cells.append(dict(cell_id=cid, figure=FIGURE[split].format(trigger=trig), trigger=trig, split=split,
                          group=group, stratum=stratum, signal=signal, role=role, primary=cid in prim))

    for trig in tg.TRIGGERS:
        for split in ("groups", "trained_vs_control"):
            for g in (groups if split == "groups" else tg.split_groups(atr, split)):
                add(trig, split, g, "all", tg.CONTEXT[trig], "context")
                for sig in tg.RESPONSES[trig]:
                    add(trig, split, g, "all", sig, "response")
        for split, strata in (("window", tg.WINDOWS), ("odor", odors)):
            for g in groups:
                for s in strata:
                    add(trig, split, g, s, tg.MAIN[trig], "response")
    return cells


def cell_events(ev: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Eligible events of the spec's trigger, group and stratum."""
    split = "trained_vs_control" if spec["split"] == "trained_vs_control" else "groups"
    m = ev["eligible"].to_numpy(bool) & (ev["trigger"] == spec["trigger"]).to_numpy()
    m &= tg.group_mask(ev, split, spec["group"])
    if spec["stratum"] != "all":
        m &= (ev["window" if spec["split"] == "window" else "odor"] == spec["stratum"]).to_numpy()
    return ev[m]


def ensure_cache(cache_dir: Path, params: Params, code: str | None = None) -> None:
    """Keep the checkpoints only while parameters, data-layer build and code are those of the last run."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    want = {**asdict(params), "code": code or code_hash()}
    pf = cache_dir / "_params.json"
    have = json.loads(pf.read_text()) if pf.exists() else None
    if have != want:
        for f in cache_dir.glob("*.npz"):            # L's own checkpoints only
            f.unlink()
        pf.write_text(json.dumps(want, indent=1, sort_keys=True))


_STATE: dict = {}          # atr, ev (eligible), traces (light-filtered), partners; set by analyze before the pool forks


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not serialisable: {type(o)}")


def _save_result(path: Path, res: dict) -> None:
    arrays, meta = {}, {}
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            arrays["a__" + k] = v.astype(str) if v.dtype == object else v
        else:
            meta[k] = v
    arrays["meta_json"] = np.array(json.dumps(meta, default=_json_default))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _load_result(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        res = json.loads(str(z["meta_json"]))
        for k in z.files:
            if k.startswith("a__"):
                res[k[3:]] = z[k]
    return res


def _cell_seed(params: Params, cell_id: str) -> int:
    return params.seed + zlib.crc32(cell_id.encode()) % 10 ** 6


def run_cell(spec: dict, *, cache_dir: Path, params: Params) -> dict:
    """``tg.analyze_cell`` of the spec, from its checkpoint when present, else computed and saved atomically."""
    path = Path(cache_dir) / f"{hashlib.sha1(spec['cell_id'].encode()).hexdigest()[:16]}.npz"
    if path.exists():
        return _load_result(path)
    res = tg.analyze_cell(
        _STATE["traces"][spec["signal"]], _STATE["atr"], cell_events(_STATE["ev"], spec), spec["signal"],
        partners=None if spec["role"] == "context" else _STATE["partners"], n_jitter=params.n_null,
        n_boot=params.n_boot, n_perm=params.n_perm, seed=_cell_seed(params, spec["cell_id"]))
    _save_result(path, res)
    return res


def _pool_worker(spec: dict):
    return spec["cell_id"], run_cell(spec, cache_dir=_STATE["cache_dir"], params=_STATE["params"])


# ---------------------------------------------------------------------------------------------- tests
def _between_row(spec: dict, ga: str, gb: str, ra: dict, rb: dict, params: Params, *, figure: str) -> dict:
    tid = f"{figure}|{spec['stratum']}|{spec['signal']}|{ga}|{gb}|between_groups"
    r = tg.compare_groups(ra["d_shuffle"], ra["flies"], ra["trial_rows"], rb["d_shuffle"], rb["flies"],
                          rb["trial_rows"], n_perm=params.n_perm, seed=_cell_seed(params, tid))
    return dict(test_id=tid, figure=figure, family=figure, primary=False, trigger=spec["trigger"],
                split=spec["split"], signal=spec["signal"], stratum=spec["stratum"], comparison="between_groups",
                group_a=ga, group_b=gb, **r)


def between_tests(results: dict, cells: list[dict], params: Params) -> list[dict]:
    """Group-vs-group tests on null-corrected curves (never two Sensitivity sets, never the ``after`` window,
    never an underpowered cell) and the control-only check in L1."""
    resp = [c for c in cells if c["role"] == "response" and c["cell_id"] in results]
    keyed: dict = {}
    for c in resp:
        keyed.setdefault((c["figure"], c["trigger"], c["split"], c["stratum"], c["signal"]), []).append(c)
    out = []
    for (fig, trig, split, stratum, signal), cs in keyed.items():
        if split == "window" and stratum == "after":                 # odor durations differ (10 s vs 30 s)
            continue
        pw = sorted((c for c in cs if results[c["cell_id"]]["powered"]), key=lambda c: _GROUP_RANK[c["group"]])
        for a, b in itertools.combinations(pw, 2):
            if a["group"] in tg.SENS_GROUPS and b["group"] in tg.SENS_GROUPS:      # they share flies
                continue
            out.append(_between_row(a, a["group"], b["group"], results[a["cell_id"]], results[b["cell_id"]],
                                    params, figure=fig))
    by_id = {c["cell_id"]: c for c in resp}
    for c in resp:                                                   # control-only check, L1 only
        if c["split"] != "groups" or c["group"] not in tg.SENS_GROUPS or not results[c["cell_id"]]["powered"]:
            continue
        ctl = by_id.get(f"{c['trigger']}|trained_vs_control|control|all|{c['signal']}")
        if ctl is not None and results[ctl["cell_id"]]["powered"]:
            out.append(_between_row(c, "odor10sp_control", c["group"], results[ctl["cell_id"]],
                                    results[c["cell_id"]], params, figure=c["figure"]))
    return out


def add_holm(tests: pd.DataFrame) -> pd.DataFrame:
    """``p_holm`` within each ``family``."""
    t = tests.copy()
    t["p_holm"] = np.nan
    for _, idx in t.groupby("family").groups.items():
        t.loc[idx, "p_holm"] = fs.holm(t.loc[idx, "p"].to_numpy(float))
    return t


_TEST_COLS = ["test_id", "figure", "family", "primary", "trigger", "split", "signal", "stratum", "comparison",
              "group_a", "group_b", "n_events_a", "n_trials_a", "n_flies_a", "n_events_b", "n_trials_b",
              "n_flies_b", "n_clusters", "best_start_s", "best_stop_s", "best_mass", "p", "p_holm", "effect",
              "effect_lo", "effect_hi"]


def _vs_row(spec: dict, comparison: str, v: dict, primary: bool) -> dict:
    return dict(test_id=f"{spec['cell_id']}|{comparison}", figure=spec["figure"],
                family=_PRIMARY_P if primary else spec["figure"], primary=primary, trigger=spec["trigger"],
                split=spec["split"], signal=spec["signal"], stratum=spec["stratum"], comparison=comparison,
                group_a=spec["group"], group_b=None, n_events_a=v["n_events"], n_trials_a=v["n_trials"],
                n_flies_a=v["n_flies"], p=v["p"], effect=v["effect"], effect_lo=v["effect_lo"],
                effect_hi=v["effect_hi"], clusters=v["clusters"])


def _finish_rows(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cl = []
    for r in rows:
        cs = r.pop("clusters")
        r["n_clusters"] = len(cs)
        best = min(cs, key=lambda c: c["p"]) if cs else None
        r["best_start_s"] = best["start_s"] if best else np.nan
        r["best_stop_s"] = best["stop_s"] if best else np.nan
        r["best_mass"] = best["mass"] if best else np.nan
        cl += [dict(test_id=r["test_id"], **c) for c in cs]
    tests = pd.DataFrame(rows)
    for c in _TEST_COLS:
        if c not in tests:
            tests[c] = np.nan
    clusters = pd.DataFrame(cl, columns=["test_id", "start_s", "stop_s", "mass", "p"])
    return tests, clusters


def _curve_rows(spec: dict, res: dict) -> list[pd.DataFrame]:
    out = []
    for name, pre in (("observed", ""), ("shuffle_null", "shuffle_"), ("jitter_null", "jitter_")):
        if f"{pre}mean" not in res:
            continue
        out.append(pd.DataFrame(dict(
            figure=spec["figure"], trigger=spec["trigger"], split=spec["split"], group=spec["group"],
            stratum=spec["stratum"], signal=spec["signal"], role=spec["role"], primary=spec["primary"],
            curve=name, t_s=tg.TAU, mean=np.asarray(res[f"{pre}mean"], float), lo=np.asarray(res[f"{pre}lo"], float),
            hi=np.asarray(res[f"{pre}hi"], float), n_events=res["n_events"], n_trials=res["n_trials"],
            n_flies=res["n_flies"], powered=bool(res["powered"]))))
    return out


_CURVE_COLS = ["figure", "trigger", "split", "group", "stratum", "signal", "role", "primary", "curve", "t_s",
               "mean", "lo", "hi", "n_events", "n_trials", "n_flies", "powered"]


def _mean_window(curve, lo=0.0, hi=3.0) -> float:
    m = (tg.TAU >= lo) & (tg.TAU < hi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(np.asarray(curve, float)[m])) if m.any() else float("nan")


def c1_comparison(ev: pd.DataFrame, raw_bend: np.ndarray, results: dict, c1_events: pd.DataFrame, params: Params):
    """L against Part C1 (tuck and extension x C1 group): counts, effects, C1's own method on L's events,
    and the ratio of L's band width to C1's 95 % SEM band. Returns ``(table, curves)``."""
    rows, curves = [], []
    nan = np.full(len(tg.TAU), np.nan)
    for trig in ("tuck", "extension"):
        for c1g, split, group in C1_MAP:
            spec = dict(cell_id=f"{trig}|{split}|{group}|all|abd_bend_rel", trigger=trig, split=split, group=group,
                        stratum="all", signal="abd_bend_rel", role="response", primary=False,
                        figure=C1_FIGURE)
            res = results.get(spec["cell_id"])
            if res is None:
                continue
            cev = cell_events(ev, spec)
            sub = c1_events[(c1_events["kind"] == trig) & (c1_events["group"] == c1g)]
            c1m, sem, null_m, null_lo, null_hi = nan, nan, nan, nan, nan
            if len(cev):
                win = tg.event_windows(raw_bend, cev["trial_row"].to_numpy(int), cev["onset_s"].to_numpy(float))
                c1m, sem = tg.c1_style(win)
                sig = {k: (cd.T, raw_bend[r]) for k, r in zip(cev["trial_key"], cev["trial_row"].astype(int))}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    nul = ac.null_triggered(cev[["trial_key", "onset_s"]], sig, half_window_s=3.0, dt=1 / cd.FPS,
                                            n_shifts=params.n_null, seed=1, baseline=(-2.0, -0.5))
                if len(nul):
                    null_m, null_lo, null_hi = (np.interp(tg.TAU, nul["t_rel"], nul[c]) for c in ("mean", "lo", "hi"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                width = (np.asarray(res["hi"], float) - np.asarray(res["lo"], float)) / (2 * 1.96 * sem)
                ratio = float(np.nanmedian(np.where(np.isfinite(width), width, np.nan))) \
                    if np.isfinite(width).any() else float("nan")
            v = res.get("vs_shuffle") or {}
            rows.append(dict(
                trigger=trig, c1_group=c1g, l_group=group, c1_n_events=int(len(sub)),
                c1_n_trials=int(sub["trial_key"].nunique()), c1_n_flies=int(sub["fly_id"].nunique()),
                l_n_events=res["n_events"], l_n_trials=res["n_trials"], l_n_flies=res["n_flies"],
                l_obs_0_3=_mean_window(res["mean"]), l_null_0_3=_mean_window(res.get("shuffle_mean", nan)),
                l_effect=v.get("effect", np.nan), l_effect_lo=v.get("effect_lo", np.nan),
                l_effect_hi=v.get("effect_hi", np.nan), c1style_0_3=_mean_window(c1m),
                c1style_circular_null_hi_0_3=_mean_window(null_hi), band_width_ratio=ratio))
            base = dict(figure=C1_FIGURE, trigger=trig, split=split, group=group, stratum="all",
                        signal="abd_bend", role="response", primary=False, t_s=tg.TAU, n_events=int(len(cev)),
                        n_trials=int(cev["trial_row"].nunique()), n_flies=int(cev["fly_id"].nunique()),
                        powered=bool(res["powered"]))
            curves.append(pd.DataFrame(dict(base, curve="c1_method", mean=c1m, lo=c1m - 1.96 * sem,
                                            hi=c1m + 1.96 * sem)))
            curves.append(pd.DataFrame(dict(base, curve="c1_circular_null", mean=null_m, lo=null_lo, hi=null_hi)))
    cols = ["trigger", "c1_group", "l_group", "c1_n_events", "c1_n_trials", "c1_n_flies", "l_n_events",
            "l_n_trials", "l_n_flies", "l_obs_0_3", "l_null_0_3", "l_effect", "l_effect_lo", "l_effect_hi",
            "c1style_0_3", "c1style_circular_null_hi_0_3", "band_width_ratio"]
    return pd.DataFrame(rows, columns=cols), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _threshold_rule() -> str:
    doc = " ".join((fs.cluster_perm_test.__doc__ or "").split())
    m = re.search(r"clusters are maximal runs of z above threshold \(default[^)]*\)", doc)
    return m.group(0) if m else doc


def _primary_table(tests: pd.DataFrame, results: dict) -> pd.DataFrame:
    fam = tests[tests["family"].eq(_PRIMARY_P)].copy()
    fam["_o"] = fam["group_a"].map({g: i for i, g in enumerate(PRIMARY_GROUPS)})
    fam = fam.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    by_id = tests.set_index("test_id")
    rows = []
    for r in fam.to_dict("records"):
        cid = r["test_id"].rsplit("|", 1)[0]
        res = results[cid]
        d = np.asarray(res["mean"], float) - np.asarray(res["shuffle_mean"], float)
        r["peak_s"], r["peak_value"] = tg.peak(d) if np.isfinite(d).any() else (np.nan, np.nan)
        j = by_id.loc[f"{cid}|vs_jitter_null"] if f"{cid}|vs_jitter_null" in by_id.index else None
        for k, src in (("jitter_p", "p"), ("jitter_effect", "effect"), ("jitter_effect_lo", "effect_lo"),
                       ("jitter_effect_hi", "effect_hi")):
            r[k] = j[src] if j is not None else np.nan
        ctl = by_id.loc[f"{control_check_id()}|vs_shuffle_null"] if (
            r["group_a"] == "odor10sp" and f"{control_check_id()}|vs_shuffle_null" in by_id.index) else None
        for k, src in (("control_p", "p"), ("control_p_holm", "p_holm"), ("control_effect", "effect"),
                       ("control_effect_lo", "effect_lo"), ("control_effect_hi", "effect_hi"),
                       ("control_n_events", "n_events_a"), ("control_n_trials", "n_trials_a"),
                       ("control_n_flies", "n_flies_a")):
            r[k] = ctl[src] if ctl is not None else np.nan
        rows.append(r)
    return pd.DataFrame(rows, columns=list(fam.columns) + ["peak_s", "peak_value", "jitter_p", "jitter_effect",
                                                           "jitter_effect_lo", "jitter_effect_hi", "control_p",
                                                           "control_p_holm", "control_effect",
                                                           "control_effect_lo", "control_effect_hi",
                                                           "control_n_events", "control_n_trials",
                                                           "control_n_flies"])


def analyze(atr: pd.DataFrame, ev: pd.DataFrame, traces: dict, *, out_dir: Path, cache_dir: Path, params: Params,
            workers: int, c1_events: pd.DataFrame | None) -> dict:
    """Run every cell (checkpointed), the between-group tests and the Holm families; write and return the tables."""
    started = datetime.now().isoformat(timespec="seconds")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_cache(Path(cache_dir), params)
    filt = {s: tg.light_filter(traces[s]) for s in SIGNALS if s != "abd_bend"}
    raw_bend = np.asarray(traces["abd_bend"], float)
    partners = tg.partner_matrix(atr, params.n_null, params.seed)
    cells = plan_cells(atr, ev)
    _STATE.update(atr=atr, ev=ev[ev["eligible"]], traces=filt, partners=partners, cache_dir=Path(cache_dir),
                  params=params)
    results: dict = {}
    if workers <= 1:
        for spec in cells:
            results[spec["cell_id"]] = run_cell(spec, cache_dir=Path(cache_dir), params=params)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for cid, res in pool.imap_unordered(_pool_worker, cells, chunksize=1):
                results[cid] = res

    prim = set(primary_cell_ids())
    rows, curve_parts, under = [], [], []
    for spec in cells:
        res = results[spec["cell_id"]]
        curve_parts += _curve_rows(spec, res)
        if not res["powered"]:
            under.append(dict(figure=spec["figure"], trigger=spec["trigger"], split=spec["split"],
                              group=spec["group"], stratum=spec["stratum"], signal=spec["signal"],
                              n_events=res["n_events"], n_trials=res["n_trials"], n_flies=res["n_flies"],
                              action="omitted (odor below floor)" if spec["split"] == "odor"
                              else "greyed, not tested"))
        if spec["role"] == "response" and res.get("vs_shuffle") is not None:
            rows.append(_vs_row(spec, "vs_shuffle_null", res["vs_shuffle"], spec["cell_id"] in prim))
            rows.append(_vs_row(spec, "vs_jitter_null", res["vs_jitter"], False))
    rows += between_tests(results, cells, params)
    tests, clusters = _finish_rows(rows)
    tests = add_holm(tests)[_TEST_COLS]
    prim_tbl = _primary_table(tests, results)

    out = {}
    if c1_events is not None:
        out["L5_comparison_with_C1"], c1_curves = c1_comparison(ev, raw_bend, results, c1_events, params)
        if len(c1_curves):
            curve_parts.append(c1_curves)
    out["L_curves"] = pd.concat(curve_parts, ignore_index=True)[_CURVE_COLS]
    out["L_tests"], out["L_clusters"], out["L_primary"] = tests, clusters, prim_tbl
    out["L_underpowered_cells"] = pd.DataFrame(under, columns=[
        "figure", "trigger", "split", "group", "stratum", "signal", "n_events", "n_trials", "n_flies", "action"])
    for name, df in out.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    meta = dict(git_commit=_git_commit(), params=asdict(params), code_hash=code_hash(), primary=list(PRIMARY),
                cluster_threshold_rule=_threshold_rule(), started=started,
                finished=datetime.now().isoformat(timespec="seconds"), n_cells=len(cells), n_tests=len(tests))
    (out_dir / "L_run_meta.json").write_text(json.dumps(meta, indent=1))
    return out


# ---------------------------------------------------------------------------------------------- commands
def _params(a, data_meta: str = "") -> Params:
    return Params(n_boot=a.n_boot, n_null=a.n_null, n_perm=a.n_perm, seed=a.seed, data_meta=data_meta)


def cmd_build(a) -> None:
    if not (cd.DATA_DIR / "coupling_trials.parquet").exists():
        raise SystemExit("run per_coupling_data.py build first")
    atr, ev = build(cd.load_trials(), cd.load_events(), out_dir=OUT, data_dir=cd.DATA_DIR)
    print(f"[build] {len(atr)} trials, {int(ev['eligible'].sum())} eligible events -> {cd.DATA_DIR}")


def cmd_analyze(a) -> None:
    if not (TRIALS_PQ.exists() and EVENTS_PQ.exists()):
        raise SystemExit("run per_triggered.py build first")
    atr, ev = pd.read_parquet(TRIALS_PQ), pd.read_parquet(EVENTS_PQ)
    meta = hashlib.sha1((cd.DATA_DIR / "coupling_build_meta.json").read_bytes()).hexdigest()
    tr = cd.load_traces(keys=list(atr["trial_key"]), signals=list(SIGNALS))
    assert [str(k) for k in tr["keys"]] == [str(k) for k in atr["trial_key"]], "trace key order differs"
    c1 = pd.read_csv(C1_EVENTS) if C1_EVENTS.exists() else None
    r = analyze(atr, ev, {s: tr[s] for s in SIGNALS}, out_dir=OUT, cache_dir=CACHE, params=_params(a, meta),
                workers=a.workers, c1_events=c1)
    n_cells = json.loads((OUT / "L_run_meta.json").read_text())["n_cells"]
    print(f"[analyze] {n_cells} cells, {len(r['L_tests'])} tests -> {OUT}")


def cmd_plot(a) -> None:
    raise SystemExit("plot is added with the figures (Task 4)")


def cmd_all(a) -> None:
    cmd_build(a)
    cmd_analyze(a)
    cmd_plot(a)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "analyze", "plot", "all"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--n-boot", type=int, default=2000)
        p.add_argument("--n-null", type=int, default=200)
        p.add_argument("--n-perm", type=int, default=2000)
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    {"build": cmd_build, "analyze": cmd_analyze, "plot": cmd_plot, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
