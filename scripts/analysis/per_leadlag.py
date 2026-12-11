#!/usr/bin/env python3
"""M: per-trial lead-lag between abdomen and proboscis (spec section 10). Hand-run.

    scripts/analysis/run_heavy.sh --detach --name m_build env PYTHONPATH=src <yolo-env python> \
        scripts/analysis/per_leadlag.py build [--workers 4] [--force]
    ... per_leadlag.py simulate [--reps 100] [--n-flies 20]     (checkpointed: a re-run continues)
    ... per_leadlag.py analyze | plot | all                      (later tasks)

``build`` refines every in-trace event, pairs PER events with abdomen onsets and computes the
prewhitened 40 fps correlograms with their matched-shuffle nulls.  ``simulate`` shifts real abdomen
traces by known amounts and evaluates the hard gate that ``plot`` enforces.

Outputs only to ``<root>/_data/M_*`` and ``<root>/M_lead_lag/`` (root = the PER-Retractions results tree).
Reads branch 0's data layer (``coupling_data``) read-only; never runs ``per_coupling_data.py``.
Exit codes: 0 ok, 1 missing inputs, 2 plot refused (gate not passed), 3 gate failed.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fly_stats as fs  # noqa: E402,F401
from per_analysis import leadlag as ll  # noqa: E402
from per_analysis import leadlag_sim as sim  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

M_COHORTS = ("odor10sp", "sensitivity", "3oct_july")
SIGNALS = ("per_eu", "per_speed", "abd_bend", "abd_speed")
META = ["cohort", "phase", "group", "dataset", "batch", "fly_id", "odor", "odor_dur_s"]
BUILD_FILES = ("M_events_refined.parquet", "M_events_outside.parquet", "M_pairs.parquet", "M_xcorr.npz",
               "M_build_meta.json")
LAGS = np.arange(-ll.XC_MAX_LAG, ll.XC_MAX_LAG + 1)


def paths(root: Path) -> SimpleNamespace:
    root = Path(root)
    return SimpleNamespace(out=root / "M_lead_lag", data=root / "_data", sim=root / "_data" / "M_sim")


def m_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Trials M uses: abdomen present, cohort in ``M_COHORTS`` (3Oct July stays its own group)."""
    keep = trials["has_abdomen"].astype(bool) & trials["cohort"].isin(M_COHORTS)
    return trials[keep].sort_values("trial_key").reset_index(drop=True)


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                                   # noqa: BLE001  not a git checkout
        return "unknown"


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, default=_jdefault))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------- build
_TRACES: dict = {}


def _refine_chunk(ev: pd.DataFrame) -> pd.DataFrame:
    return ll.refine_events(ev, _TRACES)


def _refine(events: pd.DataFrame, traces: dict, workers: int) -> pd.DataFrame:
    global _TRACES
    if workers <= 1 or len(events) == 0:
        return ll.refine_events(events, traces)
    keys = events["trial_key"].astype(str).to_numpy()
    uniq = pd.unique(keys)
    chunks = [set(c) for c in np.array_split(uniq, min(len(uniq), workers * 4)) if len(c)]
    parts = [events[np.isin(keys, list(c))] for c in chunks]
    _TRACES = traces
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        done = list(ex.map(_refine_chunk, parts))
    out = pd.concat(done, ignore_index=True)
    return out.sort_values("event_id", kind="stable").reset_index(drop=True)


def build_data(trials: pd.DataFrame, events: pd.DataFrame, traces: dict, *, workers: int = 4) -> dict:
    """Everything ``build`` writes: ``trials, refined, pairs, xcorr, outside``."""
    m = m_trials(trials)
    ev = events[events["trial_key"].isin(set(m["trial_key"]))].reset_index(drop=True)
    inside = ev["onset_s"].between(-cd.PRE_S, cd.POST_S, inclusive="left")
    outside = ev.loc[~inside, ["trial_key", "kind", "onset_s"]].reset_index(drop=True)
    inn = ev[inside].reset_index(drop=True)
    inn["event_id"] = np.arange(len(inn))
    refined = _refine(inn, traces, workers)
    pairs = ll.pair_events(refined).merge(m[["trial_key", *META]], on="trial_key", how="left")

    pos = {k: i for i, k in enumerate(np.asarray(traces["keys"]).astype(str))}
    order = np.array([pos[k] for k in m["trial_key"].astype(str)], dtype=int)
    per_speed = np.asarray(traces["per_speed"], dtype=float)[order]
    abd_speed = np.asarray(traces["abd_speed"], dtype=float)[order]
    partner = ll.null_partners(m, n_null=ll.N_NULL)
    xc = dict(keys=m["trial_key"].astype(str).to_numpy(), lags=LAGS, partner=partner)
    for name, seg in ll.SEGMENTS.items():
        xc[f"obs_{name}"] = ll.correlograms(per_speed, abd_speed, seg=seg).astype(np.float32)
        xc[f"null_{name}"] = np.stack([ll.correlograms(per_speed, abd_speed, seg=seg, partner=partner[d])
                                       for d in range(ll.N_NULL)]).astype(np.float32)
    xc["raw_whole"] = ll.correlograms(per_speed, abd_speed, seg=None, prewhiten=False).astype(np.float32)
    return dict(trials=m, refined=refined, pairs=pairs, xcorr=xc, outside=outside)


def _constants() -> dict:
    return dict(M_COHORTS=M_COHORTS, SIGNALS=SIGNALS, META=META, FPS=cd.FPS, PRE_S=cd.PRE_S, POST_S=cd.POST_S,
                FIT_HALF_S=ll.FIT_HALF_S, FIT_STEP_FRAMES=ll.FIT_STEP_FRAMES, MIN_FINITE=ll.MIN_FINITE,
                DBIC_MIN=ll.DBIC_MIN, PAIR_TOL_S=ll.PAIR_TOL_S, XC_MAX_LAG=ll.XC_MAX_LAG, AR_ORDER=ll.AR_ORDER,
                N_NULL=ll.N_NULL, SEGMENTS=ll.SEGMENTS, MIN_FLIES=ll.MIN_FLIES, MIN_EVENTS=ll.MIN_EVENTS)


def cmd_build(args) -> int:
    p = paths(args.root)
    if all((p.data / f).exists() for f in BUILD_FILES) and not args.force:
        print("[build] outputs exist; use --force to rebuild")
        return 0
    try:
        trials = cd.load_trials()
        events = cd.load_events()
        m = m_trials(trials)
        traces = cd.load_traces(keys=m["trial_key"].tolist(), signals=list(SIGNALS))
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[build] data layer not usable: {e}", file=sys.stderr)
        return 1
    b = build_data(trials, events, traces, workers=args.workers)
    p.data.mkdir(parents=True, exist_ok=True)
    b["refined"].to_parquet(p.data / "M_events_refined.parquet")
    b["outside"].to_parquet(p.data / "M_events_outside.parquet")
    b["pairs"].to_parquet(p.data / "M_pairs.parquet")
    np.savez_compressed(p.data / "M_xcorr.npz", **b["xcorr"])
    counts = ll.event_counts(b["pairs"], b["refined"], b["trials"], outside=b["outside"])
    _atomic_json(p.data / "M_build_meta.json", dict(commit=_commit(), constants=_constants(),
                                                    counts=counts.to_dict("records")))
    n_abd = int((b["refined"]["kind"] == ll.ABD_KIND).sum())
    print(f"[build] done: {len(b['trials'])} trials, {len(b['pairs'])} PER events, {int(b['pairs']['kept'].sum())} "
          f"kept pairs, {n_abd} abdomen moves, {len(b['outside'])} events outside the trace -> {p.data}")
    return 0


# ----------------------------------------------------------------------------------------- simulate
_SIM_DATA: dict = {}


def _sim_init(data: dict) -> None:
    global _SIM_DATA
    _SIM_DATA = data


def _sim_job(job: tuple) -> str:
    L, rep, sample_seed, seed, n_flies, path = job
    rows = sim.run_replicate(_SIM_DATA, lag_frames=L, seed=seed, sample_seed=sample_seed, n_flies=n_flies)
    _atomic_json(Path(path), dict(true_lag=L, rep=rep, rows=rows))
    return str(path)


def sim_inputs(p: SimpleNamespace) -> dict:
    """The shifted-copy simulation's data from the build outputs and the data layer's traces."""
    trials = m_trials(cd.load_trials())
    refined = pd.read_parquet(p.data / "M_events_refined.parquet")
    moves = refined[(refined["kind"] == ll.ABD_KIND) & refined["fit_ok"].astype(bool)]
    ok_keys = set(moves["trial_key"])
    pool = trials[trials["cohort"].isin(["odor10sp", "sensitivity"]) & trials["trial_key"].isin(ok_keys)]
    pool = pool.reset_index(drop=True)
    tr = cd.load_traces(keys=pool["trial_key"].tolist(), signals=list(SIGNALS))
    per_eu = np.asarray(tr["per_eu"], dtype=float)
    bend = np.asarray(tr["abd_bend"], dtype=float)
    quiet = ((pool["n_ext_pre"] == 0) & (pool["n_tucks_pre"] == 0)).to_numpy()
    if not quiet.any():
        raise ValueError("no quiet pre-odor trials in the pool to fit the noise model on")
    noise = sim.noise_model(per_eu[quiet])
    with np.errstate(all="ignore"):
        pp = np.nanpercentile(per_eu, [5, 95], axis=1)
        ap = np.nanpercentile(bend, [5, 95], axis=1)
        ratio = (pp[1] - pp[0]) / (ap[1] - ap[0])
    scale = float(np.nanmedian(ratio[np.isfinite(ratio) & (ratio > 0)]))
    row_of = {k: i for i, k in enumerate(pool["trial_key"])}
    mv = moves[moves["trial_key"].isin(row_of)].copy()
    mv["row"] = mv["trial_key"].map(row_of).astype(int)
    return dict(abd_bend=bend, abd_speed=np.asarray(tr["abd_speed"], dtype=float),
                flies=pool["fly_id"].astype(str).to_numpy(), cohort=pool["cohort"].astype(str).to_numpy(),
                moves=mv.reset_index(drop=True), scale=scale, phi=noise["phi"], sigma=noise["sigma"],
                noise=noise, n_pool_flies=int(pool["fly_id"].nunique()), n_pool_trials=int(len(pool)))


def cmd_simulate(args) -> int:
    p = paths(args.root)
    if not (p.data / "M_events_refined.parquet").exists():
        print("[simulate] build outputs missing: run `build` first", file=sys.stderr)
        return 1
    try:
        data = sim_inputs(p)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[simulate] inputs not usable: {e}", file=sys.stderr)
        return 1
    p.sim.mkdir(parents=True, exist_ok=True)
    shifts = tuple(sim.SHIFTS)
    jobs = []
    for si, L in enumerate(shifts):
        for rep in range(args.reps):
            path = p.sim / f"shift_{L:+.1f}_rep_{rep:03d}.json"
            jobs.append((float(L), rep, 10_000 + rep, 20_000 + 1000 * si + rep, args.n_flies, str(path)))
    todo = [j for j in jobs if not Path(j[-1]).exists()]
    done = len(jobs) - len(todo)
    if args.workers <= 1 or len(todo) <= 1:
        _sim_init(data)
        runner = map(_sim_job, todo)
        ex = None
    else:
        ex = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"),
                                 initializer=_sim_init, initargs=(data,))
        runner = ex.map(_sim_job, todo)
    for k, _ in enumerate(runner, 1):
        if (done + k) % 10 == 0:
            print(f"[simulate] {done + k}/{len(jobs)} replicates", flush=True)
    if ex is not None:
        ex.shutdown()
    recs = []
    for j in jobs:
        d = json.loads(Path(j[-1]).read_text())
        recs += [dict(r, rep=d["rep"]) for r in d["rows"]]
    reps = pd.DataFrame(recs)
    table, gate = sim.evaluate_gate(reps)
    p.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(p.out / "M_sim_recovery.csv", index=False)
    gate.update(n_reps=int(args.reps), shifts=list(shifts), noise=data["noise"],
                scale_eu_per_deg=data["scale"], n_pool_flies=data["n_pool_flies"],
                n_pool_trials=data["n_pool_trials"], commit=_commit())
    _atomic_json(p.out / "M_sim_gate.json", gate)
    if gate["pass"]:
        print("[simulate] gate: PASS")
        return 0
    bad = [s for s, v in gate["statistics"].items() if not v["pass"]]
    print(f"[simulate] gate: FAIL ({', '.join(bad)})")
    return 3


# --------------------------------------------------------------------------------------------- main
def _later(name: str):
    def run(args) -> int:
        print(f"[{name}] not implemented yet")
        return 1
    return run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "simulate", "analyze", "plot", "all"])
    ap.add_argument("--root", type=Path, default=td.RESULTS_ROOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reps", type=int, default=sim.N_REPS)
    ap.add_argument("--n-flies", type=int, default=sim.N_FLIES_REP)
    ap.add_argument("--n-boot", type=int, default=ll.N_BOOT)
    ap.add_argument("--n-perm", type=int, default=ll.N_PERM)
    ap.add_argument("--n-jitter", type=int, default=ll.N_JITTER)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    cmds = {"build": cmd_build, "simulate": cmd_simulate, "analyze": _later("analyze"), "plot": _later("plot"),
            "all": _later("all")}
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
