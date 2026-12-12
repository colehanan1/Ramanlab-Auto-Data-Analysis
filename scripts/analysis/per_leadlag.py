#!/usr/bin/env python3
"""M: per-trial lead-lag between abdomen and proboscis (spec section 10). Hand-run.

    scripts/analysis/run_heavy.sh --detach --name m_build env PYTHONPATH=src <yolo-env python> \
        scripts/analysis/per_leadlag.py build [--workers 4] [--force]
    ... per_leadlag.py simulate [--reps 100] [--n-flies 20]     (checkpointed: a re-run continues)
    ... per_leadlag.py simulate --b-abd-speed stored            (sensitivity, never gates; run it first)
    ... per_leadlag.py analyze | plot [--only M1,M2] | all

``build`` refines every in-trace event, pairs PER events with abdomen onsets and computes the
prewhitened 40 fps correlograms with their matched-shuffle nulls (``per_speed`` against
``abd_speed_matched`` = ``ll.speed_from_position(abd_bend)``: one filter on both signals).
``simulate`` shifts real abdomen traces by known amounts and evaluates the hard gate that ``plot``
enforces.  ``simulate --b-abd-speed stored`` repeats it with the data layer's ``abd_speed`` (the
column spec section 10 names) as a sensitivity: its own files, never the gate; a later plain
``simulate`` copies its result into ``M_sim_gate.json`` (``B_DEVIATION``, Task 10 ruling).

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
SIGNALS = ("per_eu", "per_speed", "abd_bend")       # no abd_speed: estimator B makes its own (Task 10 ruling)
B_SPEEDS = {
    "matched": "PER: per_speed = |d/dt| of the 0.1 s median of per_eu; abdomen: abd_speed_matched = the same filter "
               "on abd_bend (ll.speed_from_position), not the data layer's abd_speed",
    "stored": "PER: per_speed = |d/dt| of the 0.1 s median of per_eu; abdomen: the data layer's abd_speed "
              "(abdomen_phase.movement_table: 0.1 s median, |d/dt|, then a 0.1 s rolling mean that per_speed lacks)",
}
B_DEVIATION = (
    "Spec section 10 names abd_speed as estimator B's abdomen input. The data layer's abd_speed "
    "(abdomen_phase.movement_table) adds a 0.1 s (5-sample) rolling mean after |d/dt| that per_speed lacks; in the "
    "first gate run (commit dd8ad6e) it biased B's coupling peak by -0.14 to -0.39 frame (7 of 9 shifts beyond "
    "0.25) and in the diagnosis by about -0.4 to -0.6 frame. Estimator B therefore uses abd_speed_matched, "
    "per_speed's own filter (0.1 s median, then |d/dt|) applied to abd_bend, so both signals share one filter. "
    "Estimator A, the windows, the thresholds, the replicates and the shifts are unchanged. The gate with the "
    "spec's abd_speed is kept as a sensitivity row (sensitivity_stored_abd_speed; simulate --b-abd-speed stored).")
SIM_POOL_COHORTS = ("odor10sp", "sensitivity")    # the shifted-copy pool: their trials with a fitted abdomen move
# per estimator-B abdomen speed: replicate folder under _data, recovery table and gate file under M_lead_lag
SIM_FILES = {"matched": ("M_sim", "M_sim_recovery.csv", "M_sim_gate.json"),
             "stored": ("M_sim_stored_abd_speed", "M_sim_recovery_stored_abd_speed.csv",
                        "M_sim_gate_stored_abd_speed.json")}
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
    abd_speed_matched = ll.speed_from_position(np.asarray(traces["abd_bend"], dtype=float)[order])  # B_SPEEDS
    partner = ll.null_partners(m, n_null=ll.N_NULL)
    xc = dict(keys=np.asarray(m["trial_key"].astype(str).tolist(), dtype="U"), lags=LAGS, partner=partner)
    for name, seg in ll.SEGMENTS.items():
        xc[f"obs_{name}"] = ll.correlograms(per_speed, abd_speed_matched, seg=seg).astype(np.float32)
        xc[f"null_{name}"] = np.stack([ll.correlograms(per_speed, abd_speed_matched, seg=seg, partner=partner[d])
                                       for d in range(ll.N_NULL)]).astype(np.float32)
    xc["raw_whole"] = ll.correlograms(per_speed, abd_speed_matched, seg=None, prewhiten=False).astype(np.float32)
    return dict(trials=m, refined=refined, pairs=pairs, xcorr=xc, outside=outside)


def _constants() -> dict:
    return dict(M_COHORTS=M_COHORTS, SIGNALS=SIGNALS, B_SPEEDS=B_SPEEDS["matched"], META=META, FPS=cd.FPS,
                PRE_S=cd.PRE_S, POST_S=cd.POST_S, SPEED_MEDIAN_FRAMES=ll.SPEED_MEDIAN_FRAMES,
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
    L, rep, sample_seed, seed, n_flies, variant, path = job
    rows = sim.run_replicate(_SIM_DATA, lag_frames=L, seed=seed, sample_seed=sample_seed, n_flies=n_flies,
                             b_abd_speed=variant)
    _atomic_json(Path(path), dict(version=sim.REPLICATE_VERSIONS[variant], b_abd_speed=variant, true_lag=L, rep=rep,
                                  rows=rows))
    return str(path)


def _replicate_current(path: Path, version: int = sim.REPLICATE_VERSION) -> bool:
    """True for a finished replicate of ``version``; other versions (a file without one is version 1) and
    unreadable files are recomputed."""
    try:
        return json.loads(Path(path).read_text()).get("version", 1) == version
    except (OSError, ValueError):
        return False


def _sensitivity_row(p: SimpleNamespace) -> dict | None:
    """The stored-abd_speed gate as one sensitivity row for ``M_sim_gate.json``; None until it has been run."""
    _, rec_name, gate_name = SIM_FILES["stored"]
    if not ((p.out / rec_name).exists() and (p.out / gate_name).exists()):
        return None
    g = json.loads((p.out / gate_name).read_text())
    rec = pd.read_csv(p.out / rec_name)
    stats = {}
    for st, v in g["statistics"].items():
        b = rec.loc[(rec["statistic"] == st) & (rec["scope"] == "shift"), "bias_frames"].astype(float)
        stats[st] = dict(v, bias_range=[float(b.min()), float(b.max())])
    return {"pass": bool(g["pass"]), "n_reps": g.get("n_reps"), "b_speeds": g.get("b_speeds"),
            "recovery_csv": rec_name, "gate_json": gate_name, "commit": g.get("commit"), "statistics": stats}


def sim_inputs(p: SimpleNamespace, b_abd_speed: str = "matched") -> dict:
    """The shifted-copy simulation's data from the build outputs and the data layer's traces (plus the data
    layer's ``abd_speed`` for the stored-speed sensitivity)."""
    trials = m_trials(cd.load_trials())
    refined = pd.read_parquet(p.data / "M_events_refined.parquet")
    moves = refined[(refined["kind"] == ll.ABD_KIND) & refined["fit_ok"].astype(bool)]
    ok_keys = set(moves["trial_key"])
    pool = trials[trials["cohort"].isin(list(SIM_POOL_COHORTS)) & trials["trial_key"].isin(ok_keys)]
    pool = pool.reset_index(drop=True)
    stored = b_abd_speed == "stored"
    tr = cd.load_traces(keys=pool["trial_key"].tolist(), signals=list(SIGNALS) + (["abd_speed"] if stored else []))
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
    out = dict(abd_bend=bend,
               flies=pool["fly_id"].astype(str).to_numpy(), cohort=pool["cohort"].astype(str).to_numpy(),
               moves=mv.reset_index(drop=True), scale=scale, phi=noise["phi"], sigma=noise["sigma"],
               noise=noise, n_pool_flies=int(pool["fly_id"].nunique()), n_pool_trials=int(len(pool)))
    if stored:
        out["abd_speed"] = np.asarray(tr["abd_speed"], dtype=float)
    return out


def cmd_simulate(args) -> int:
    p = paths(args.root)
    if not (p.data / "M_events_refined.parquet").exists():
        print("[simulate] build outputs missing: run `build` first", file=sys.stderr)
        return 1
    variant = getattr(args, "b_abd_speed", "matched")
    sim_name, rec_name, gate_name = SIM_FILES[variant]
    try:
        data = sim_inputs(p, variant)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[simulate] inputs not usable: {e}", file=sys.stderr)
        return 1
    sim_dir = p.data / sim_name
    sim_dir.mkdir(parents=True, exist_ok=True)
    version = sim.REPLICATE_VERSIONS[variant]
    shifts = tuple(sim.SHIFTS)
    jobs = []
    for si, L in enumerate(shifts):
        for rep in range(args.reps):
            path = sim_dir / f"shift_{L:+.1f}_rep_{rep:03d}.json"
            jobs.append((float(L), rep, 10_000 + rep, 20_000 + 1000 * si + rep, args.n_flies, variant, str(path)))
    todo = [j for j in jobs if not _replicate_current(Path(j[-1]), version)]     # other versions: recomputed in place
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
    table.to_csv(p.out / rec_name, index=False)
    gate.update(n_reps=int(args.reps), shifts=list(shifts), noise=data["noise"],
                scale_eu_per_deg=data["scale"], n_pool_flies=data["n_pool_flies"],
                n_pool_trials=data["n_pool_trials"], n_flies_rep=int(min(args.n_flies, data["n_pool_flies"])),
                max_trials_per_fly=int(sim.MAX_TRIALS_PER_FLY), replicate_version=int(version),
                pool_cohorts=list(SIM_POOL_COHORTS), b_segment_s=[float(x) for x in ll.SEGMENTS["span"]],
                gating=variant == "matched", b_abd_speed=variant, b_speeds=B_SPEEDS[variant], commit=_commit())
    if variant == "matched":
        gate.update(deviation=B_DEVIATION, sensitivity_stored_abd_speed=_sensitivity_row(p))
    _atomic_json(p.out / gate_name, gate)
    if variant != "matched":
        bad = [s for s, v in gate["statistics"].items() if not v["pass"]]
        print(f"[simulate] sensitivity, not gated (data layer's abd_speed): would "
              f"{'PASS' if gate['pass'] else 'FAIL (' + ', '.join(bad) + ')'} -> {p.out / rec_name}")
        return 0
    if gate["pass"]:
        print("[simulate] gate: PASS")
        return 0
    bad = [s for s, v in gate["statistics"].items() if not v["pass"]]
    print(f"[simulate] gate: FAIL ({', '.join(bad)})")
    return 3


# ---------------------------------------------------------------------------------------------- analyze
SPAN = ll.SEGMENTS["span"]
SENS_SETS = tuple(f"sensitivity_{w}" for w in cd.SENSITIVITY_SETS)
PRIMARY_SETS = ("odor10sp", "odor10sp_control", *SENS_SETS, "3oct_july")
EXAMPLE_SETS = ("odor10sp", "sensitivity_pre", "sensitivity_post", "3oct_july")
KINDS = ("tuck", "extension")
MS_PER_FRAME = 1000.0 / cd.FPS
CONDITION_SETS = ("odor10sp", *SENS_SETS, "3oct_july")
WINDOWS = ("before", "onset_0_3", "during", "after")
WHOLE_TRACE = (-cd.PRE_S, cd.POST_S)                 # build keeps PER onsets in [-PRE_S, POST_S): the whole trace

PRIMARY_COLUMNS = ["set", "label", "kind", *ll.SUMMARY_KEYS]
# per_onset_from_s / per_onset_to_s: the row counts PER events whose detector onset lies in [from, to) s from odor onset
CONDITION_COLUMNS = ["split", "set", "label", "level", "per_onset_from_s", "per_onset_to_s", "kind",
                     *ll.SUMMARY_KEYS]
GROUP_COLUMNS = ["contrast", "sensitivity_set", "estimator", "unit", "kind", *ll.GROUP_TEST_KEYS, "p_holm"]
WINDOW_COLUMNS = ["set", "label", "kind", *ll.WINDOW_TEST_KEYS, "p_holm"]
JITTER_COLUMNS = ["set", "label", "kind", *ll.JITTER_KEYS, "p_holm"]
POOLED_COLUMNS = ["segment", "set", "label", "lag_ms", "obs", "obs_lo", "obs_hi", "null", "null_lo", "null_hi",
                  "coupling", "coupling_lo", "coupling_hi", "n_trials", "n_flies", "underpowered"]
PEAK_COLUMNS = ["segment", "set", "label", "statistic", "lag_ms", "ci_lo_ms", "ci_hi_ms", "peak_r", "frac_edge",
                "n_trials", "n_flies", "underpowered", "verdict"]
CLUSTER_COLUMNS = ["segment", "set", "label", "start_ms", "stop_ms", "mass", "p", "p_holm"]
COMPARE_COLUMNS = ["comparison", "source", "kind", "group", "n", "n_flies", "median_ms", "ci_lo_ms", "ci_hi_ms",
                   "frac_lag_neg", "peak_lag_ms", "peak_r"]
CURVE_COLUMNS = ["source", "group", "lag_ms", "r"]
EXAMPLE_COLUMNS = ["example", "set", "trial_key", "kind", "per_onset_s", "per_onset_ref_s", "abd_onset_ref_s",
                   "lag_ms", "dbic_per", "dbic_abd"]
TABLES = {
    "M_primary_lags.csv": PRIMARY_COLUMNS, "M_jitter_null.csv": JITTER_COLUMNS,
    "M_lags_by_condition.csv": CONDITION_COLUMNS, "M_group_tests.csv": GROUP_COLUMNS,
    "M_window_tests.csv": WINDOW_COLUMNS, "M_xcorr_pooled.csv": POOLED_COLUMNS,
    "M_xcorr_clusters.csv": CLUSTER_COLUMNS, "M_xcorr_peaks.csv": PEAK_COLUMNS,
    "M_vs_C3_G2.csv": COMPARE_COLUMNS, "M_vs_G2_curves.csv": CURVE_COLUMNS,
    "M_event_counts.csv": ll.COUNT_COLUMNS,
}
C3_SOURCE = "C3 (curl onsets, detector frames)"
G2_SOURCE = "G2 (10 Hz, raw, whole trial)"
M_DET_SOURCE = "M detector onsets (up + down moves)"
M_REF_SOURCE = "M refined (estimator A)"
M_RAW_SOURCE = "M (40 Hz, raw, whole trial)"
M_COUP_SOURCE = "M (40 Hz, prewhitened coupling, −10..+10 s)"
UNSTARVED_REF = "Unstarved (reference)"


def analysis_sets(trials: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks over ``trials`` (index kept), all from branch 0's selector (D1)."""
    cohort = trials["cohort"]
    sets = {}
    odor = cd.starved_contrast_mask(trials) & (cohort == "odor10sp")
    sets["odor10sp"] = odor
    sets["odor10sp_control"] = odor & (trials["group"] == "control")
    for w in cd.SENSITIVITY_SETS:
        sets[f"sensitivity_{w}"] = cd.sensitivity_set_mask(trials, w)
    if (cohort == "3oct_july").any():
        sets["3oct_july"] = cd.starved_contrast_mask(trials) & (cohort == "3oct_july")
    return sets


# The data layer's cohort labels carry no date (Fix1212); M states the test dates of these cohorts, read off the
# trial table it analyses, because the date confound has no shared test day to adjust on (spec §4.1).
DATED_COHORTS = ("odor10sp", "sensitivity")


def set_label(set_id: str, trials: pd.DataFrame) -> str:
    """Display name of an analysis set. Odor10sP (and the Sensitivity cohort) carry their test dates from
    ``trials``, M's trial table (``cd.date_range_text``, which raises rather than drop a date); the three
    Sensitivity sets keep their D1 names, whose dates the figure footer states."""
    if set_id.startswith("sensitivity_"):
        return cd.SENSITIVITY_SET_LABELS[set_id.split("_", 1)[1]]
    cohort = set_cohort(set_id)
    if cohort not in DATED_COHORTS:
        return cd.COHORTS[cohort].label
    label = f"{cd.COHORTS[cohort].label} ({cd.date_range_text(trials, cohort)})"
    return label + ", control only" if set_id == "odor10sp_control" else label


def cohort_test_dates(trials: pd.DataFrame) -> dict:
    """Each dated cohort's ``cd.date_range_text`` on ``trials`` and the number of test days they share."""
    days = {c: set(pd.to_datetime(trials.loc[trials["cohort"] == c, "date"], format="ISO8601").dt.date)
            for c in DATED_COHORTS}
    return {**{c: cd.date_range_text(trials, c) for c in DATED_COHORTS},
            "n_shared_days": len(set.intersection(*days.values()))}


def set_cohort(set_id: str) -> str:
    """The data-layer cohort an analysis set's trials come from."""
    if set_id.startswith("sensitivity_"):
        return "sensitivity"
    return "odor10sp" if set_id.startswith("odor10sp") else set_id


def window_bounds(odor_s: float) -> dict[str, tuple[float, float]]:
    """``[from, to)`` s from odor onset of each window, read off the data layer's ``cd.window_of`` on the
    trace's frame grid (``cd.T``), so the labels can never drift from the definition that labelled the events."""
    t = np.asarray(cd.T, dtype=float)
    lab = np.array([cd.window_of(float(x), float(odor_s)) for x in t])
    return {w: (round(float(t[lab == w].min()), 3), round(float(t[lab == w].max()) + 1.0 / cd.FPS, 3))
            for w in WINDOWS if (lab == w).any()}


def shared_odors(trials: pd.DataFrame, sets: dict) -> list[str]:
    """Odors present in Odor10sP and in every Sensitivity set."""
    common = set(trials.loc[sets["odor10sp"], "odor"].astype(str))
    for s in SENS_SETS:
        common &= set(trials.loc[sets[s], "odor"].astype(str))
    return sorted(common)


def _present(sets: dict, wanted) -> list[str]:
    return [s for s in wanted if s in sets]


def _pair_rows(pairs: pd.DataFrame, trials: pd.DataFrame, mask, *, kind=None, odors=None, span=True,
               kept=True) -> pd.DataFrame:
    sel = pairs["trial_key"].isin(set(trials.loc[mask, "trial_key"]))
    if kept:
        sel &= pairs["kept"].astype(bool)
    if kind is not None:
        sel &= pairs["kind"] == kind
    if odors is not None:
        sel &= pairs["odor"].isin(list(odors))
    if span:
        sel &= pairs["per_onset_s"].between(SPAN[0], SPAN[1], inclusive="left")
    return pairs[sel]


def _summ(rows: pd.DataFrame, col: str, *, n_boot: int) -> dict:
    return ll.lag_summary(rows[col].to_numpy(float), rows["fly_id"].to_numpy(), n_boot=n_boot)


def _frame(records: list, columns: list) -> pd.DataFrame:
    return pd.DataFrame(records, columns=columns)


def primary_table(pairs: pd.DataFrame, trials: pd.DataFrame, *, n_boot: int) -> pd.DataFrame:
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    recs = []
    for s in _present(sets, PRIMARY_SETS):
        for kind in KINDS:
            rows = _pair_rows(pairs, trials, sets[s], kind=kind, odors=shared)
            recs.append(dict(set=s, label=set_label(s, trials), kind=kind, **_summ(rows, "lag_s", n_boot=n_boot)))
    return _frame(recs, PRIMARY_COLUMNS)


def condition_table(pairs: pd.DataFrame, trials: pd.DataFrame, *, n_boot: int) -> pd.DataFrame:
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    recs = []

    def add(split, s, level, bounds, rows_of_kind):
        for kind in KINDS:
            recs.append(dict(split=split, set=s, label=set_label(s, trials), level=level, per_onset_from_s=bounds[0],
                             per_onset_to_s=bounds[1], kind=kind, **_summ(rows_of_kind(kind), "lag_s", n_boot=n_boot)))

    cond = _present(sets, CONDITION_SETS)
    for s in cond:                                                       # whole trace
        add("cohort_phase", s, "all windows", WHOLE_TRACE,
            lambda k, s=s: _pair_rows(pairs, trials, sets[s], kind=k, odors=shared, span=False))
    for lvl in ("trained", "control"):
        m = sets["odor10sp"] & (trials["group"] == lvl)
        add("training", "odor10sp", lvl, WHOLE_TRACE,
            lambda k, m=m: _pair_rows(pairs, trials, m, kind=k, odors=shared, span=False))
    for s in cond:                                                       # whole trace, split by the data layer's windows
        bounds = window_bounds(cd.COHORTS[set_cohort(s)].odor_s)
        for w in WINDOWS:
            add("window", s, w, bounds.get(w, (np.nan, np.nan)), lambda k, s=s, w=w: _pair_rows(
                pairs, trials, sets[s], kind=k, odors=shared, span=False).query("window == @w"))
    for s in _present(sets, ("odor10sp", *SENS_SETS)):                   # the primary table's span (plan Task 8)
        for od in shared:
            add("odor", s, od, SPAN, lambda k, s=s, od=od: _pair_rows(pairs, trials, sets[s], kind=k, odors=[od]))
    return _frame(recs, CONDITION_COLUMNS)


def _peak_seconds(trial_peaks: pd.DataFrame, keys: pd.Series, segment: str = "span") -> np.ndarray:
    tp = trial_peaks[trial_peaks["segment"] == segment].set_index("trial_key")["peak_lag"]
    return keys.map(tp).to_numpy(float) / cd.FPS


def group_tests_table(pairs: pd.DataFrame, trial_peaks: pd.DataFrame, trials: pd.DataFrame, *, n_boot: int,
                      n_perm: int) -> pd.DataFrame:
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    lab_o10 = set_label("odor10sp", trials)
    in_contrast = trials["cohort"].isin(["odor10sp", "sensitivity"])
    recs = []

    def run(contrast, w, mask, order, *, adjust, span=True):
        tmask = mask & trials["odor"].isin(shared) if adjust else mask
        sub = trials[tmask]
        lab_of = dict(zip(sub["trial_key"], sub["cohort"]))
        rename = {"odor10sp": order[0], "sensitivity": order[1]}
        for kind in KINDS:
            rows = _pair_rows(pairs, trials, tmask, kind=kind, odors=shared if adjust else None, span=span)
            labels = (rows["trial_key"].map(lab_of).map(rename) if adjust
                      else rows["trial_key"].map(dict(zip(sub["trial_key"], sub["group"]))))
            res = ll.group_test(rows["lag_s"].to_numpy(float), rows["fly_id"].to_numpy(), labels.to_numpy(),
                                order=order, odor=rows["odor"].to_numpy() if adjust else None,
                                n_boot=n_boot, n_perm=n_perm)
            recs.append(dict(contrast=contrast, sensitivity_set=w, estimator="A", unit="events", kind=kind, **res))
        v = _peak_seconds(trial_peaks, sub["trial_key"])
        labels = (sub["cohort"].map(rename) if adjust else sub["group"])
        res = ll.group_test(v, sub["fly_id"].to_numpy(), labels.to_numpy(), order=order,
                            odor=sub["odor"].to_numpy() if adjust else None, n_boot=n_boot, n_perm=n_perm,
                            unit="trials")
        recs.append(dict(contrast=contrast, sensitivity_set=w, estimator="B", unit="trials", kind="all", **res))

    for w in cd.SENSITIVITY_SETS:
        m = cd.contrast_set_mask(trials, w) & in_contrast
        run("starvation", w, m, (lab_o10, cd.SENSITIVITY_SET_LABELS[w]), adjust=True)
    for w in cd.SENSITIVITY_SETS:
        m = cd.contrast_set_mask(trials, w) & in_contrast
        m &= ~((trials["cohort"] == "odor10sp") & (trials["group"] != "control"))
        run("starvation_control_only", w, m, (set_label("odor10sp_control", trials), cd.SENSITIVITY_SET_LABELS[w]),
            adjust=True)
    run("training", "", sets["odor10sp"], ("trained", "control"), adjust=False, span=False)
    out = _frame(recs, GROUP_COLUMNS[:-1])
    out["p_holm"] = fs.holm(out["p_perm"])
    return out[GROUP_COLUMNS]


EXPLORATORY_SET = "3oct_july"


def _holm_families(df: pd.DataFrame, pcol: str) -> pd.Series:
    """Holm-adjusted ``pcol``: the primary rows are one family, the 3Oct July rows their own exploratory one (R5)."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    expl = (df["set"] == EXPLORATORY_SET).to_numpy()
    for part in (~expl, expl):
        if part.any():
            out[part] = fs.holm(df.loc[part, pcol])
    return out


def window_tests_table(pairs: pd.DataFrame, trials: pd.DataFrame, *, n_boot: int, n_perm: int) -> pd.DataFrame:
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    recs = []
    for s in _present(sets, CONDITION_SETS):
        for kind in KINDS:
            rows = _pair_rows(pairs, trials, sets[s], kind=kind, odors=shared, span=False)
            res = ll.window_test(rows["lag_s"].to_numpy(float), rows["fly_id"].to_numpy(),
                                 rows["window"].to_numpy(), n_boot=n_boot, n_perm=n_perm)
            recs.append(dict(set=s, label=set_label(s, trials), kind=kind, **res))
    out = _frame(recs, WINDOW_COLUMNS[:-1])
    out["p_holm"] = _holm_families(out, "p_signflip")
    return out[WINDOW_COLUMNS]


def jitter_table(refined: pd.DataFrame, trials: pd.DataFrame, *, n_jitter: int) -> pd.DataFrame:
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    fly = trials.set_index("trial_key")["fly_id"]
    odor = trials.set_index("trial_key")["odor"]
    ok = refined[refined["fit_ok"].astype(bool)]
    recs = []
    for s in _present(sets, PRIMARY_SETS):
        keys = set(trials.loc[sets[s] & trials["odor"].isin(shared), "trial_key"])
        moves = ok[(ok["kind"] == ll.ABD_KIND) & ok["trial_key"].isin(keys)]
        for kind in KINDS:
            per = ok[(ok["kind"] == kind) & ok["trial_key"].isin(keys)
                     & ok["onset_s"].between(SPAN[0], SPAN[1], inclusive="left")].copy()
            per["fly_id"] = per["trial_key"].map(fly)
            per["odor"] = per["trial_key"].map(odor)
            recs.append(dict(set=s, label=set_label(s, trials), kind=kind,
                             **ll.jitter_null(per, moves, n_jitter=n_jitter)))
    out = _frame(recs, JITTER_COLUMNS[:-1])
    out["p_holm"] = _holm_families(out, "p_sync")
    return out[JITTER_COLUMNS]


def _trial_peaks(xc: dict) -> pd.DataFrame:
    parts = []
    for name in ll.SEGMENTS:
        pk = ll.parabolic_peak(xc[f"obs_{name}"].astype(float), xc["lags"])
        pk.insert(0, "segment", name)
        pk.insert(0, "trial_key", np.asarray(xc["keys"]).astype(str))
        parts.append(pk)
    return pd.concat(parts, ignore_index=True)


def _aligned(trials: pd.DataFrame, xc: dict) -> pd.DataFrame:
    """``trials`` rows in the order of the correlogram rows."""
    return trials.set_index("trial_key").loc[np.asarray(xc["keys"]).astype(str)].reset_index()


def _mean_rows(R: np.ndarray) -> np.ndarray:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(R, axis=0)


def _powered(n_trials: int, n_flies: int) -> bool:
    return n_trials >= ll.MIN_EVENTS and n_flies >= ll.MIN_FLIES


def _cell_curves(xc: dict, seg: str, rows: np.ndarray) -> dict:
    """Observed rows, matched-null mean per trial and the coupling rows of one cell."""
    import warnings
    obs = xc[f"obs_{seg}"][rows].astype(float)
    null = xc[f"null_{seg}"][:, rows, :].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        null_mean = np.nanmean(null, axis=0)
    return dict(obs=obs, null=null, coupling=obs - null_mean)


def xcorr_tables(xc: dict, trials: pd.DataFrame, *, n_boot: int, n_perm: int):
    import warnings
    tr = _aligned(trials, xc)
    sets = analysis_sets(tr)
    shared = shared_odors(tr, sets)
    lags = np.asarray(xc["lags"])
    lag_ms = lags * MS_PER_FRAME
    trial_peaks = _trial_peaks(xc)
    tp = trial_peaks.set_index(["segment", "trial_key"])
    pooled_parts, peak_recs, cluster_recs = [], [], []
    for seg in ll.SEGMENTS:
        for s in _present(sets, PRIMARY_SETS):
            rows = np.flatnonzero((sets[s] & tr["odor"].isin(shared)).to_numpy())
            flies = tr["fly_id"].to_numpy()[rows]
            cell = _cell_curves(xc, seg, rows)
            finite = np.isfinite(cell["obs"]).any(axis=1)
            n_t, n_f = int(finite.sum()), int(np.unique(flies[finite]).size)
            powered = _powered(n_t, n_f)
            nan = np.full(len(lags), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                draw_means = np.nanmean(cell["null"][:, finite, :], axis=1) if n_t else np.full((1, len(lags)), np.nan)
                null_mean = np.nanmean(draw_means, axis=0)
            res = dict(obs=_mean_rows(cell["obs"][finite]), null=null_mean,
                       coupling=_mean_rows(cell["coupling"][finite]), obs_lo=nan, obs_hi=nan, null_lo=nan,
                       null_hi=nan, coupling_lo=nan, coupling_hi=nan)
            pc_c = None
            if powered:
                pc_o = ll.pooled_curve(cell["obs"], flies, n_boot=n_boot)
                pc_c = ll.pooled_curve(cell["coupling"], flies, n_boot=n_boot)
                res.update(obs_lo=pc_o["lo"], obs_hi=pc_o["hi"], coupling_lo=pc_c["lo"], coupling_hi=pc_c["hi"])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res["null_lo"], res["null_hi"] = np.nanpercentile(draw_means, [2.5, 97.5], axis=0)
            pooled_parts.append(pd.DataFrame(dict(
                segment=seg, set=s, label=set_label(s, trials), lag_ms=lag_ms, **{k: res[k] for k in
                ("obs", "obs_lo", "obs_hi", "null", "null_lo", "null_hi", "coupling", "coupling_lo", "coupling_hi")},
                n_trials=n_t, n_flies=n_f, underpowered=not powered)))
            keys = tr["trial_key"].to_numpy()[rows]
            pk = tp.loc[[(seg, k) for k in keys]]
            under = f"underpowered (n = {n_t} trials, {n_f} flies)"
            edge = float(pk["edge"][np.isfinite(pk["peak_lag"].to_numpy())].mean()) if powered else np.nan
            base = dict(segment=seg, set=s, label=set_label(s, trials), n_trials=n_t, n_flies=n_f,
                        underpowered=not powered)
            if powered:
                cp = ll.curve_peak(pc_c["mean"], pc_c["boot"], lags)
                lo, hi = cp["lo"] * MS_PER_FRAME, cp["hi"] * MS_PER_FRAME
                peak_recs.append(dict(base, statistic="coupling_peak", lag_ms=cp["lag"] * MS_PER_FRAME,
                                      ci_lo_ms=lo, ci_hi_ms=hi, peak_r=cp["peak_r"], frac_edge=edge,
                                      verdict=ll.lag_verdict(cp["lag"] * MS_PER_FRAME, lo, hi)))
                v = pk["peak_lag"].to_numpy(float)
                fin = np.isfinite(v)
                med = float(np.median(v[fin]) * MS_PER_FRAME) if fin.any() else np.nan
                lo, hi = (np.array(fs.hier_ci(v[fin] * MS_PER_FRAME, flies[fin], stat=np.nanmedian, n_boot=n_boot))
                          if fin.any() else (np.nan, np.nan))
                peak_recs.append(dict(base, statistic="trial_peak_median", lag_ms=med, ci_lo_ms=lo, ci_hi_ms=hi,
                                      peak_r=float(np.median(pk["peak_r"].to_numpy(float)[fin])) if fin.any()
                                      else np.nan, frac_edge=edge, verdict=ll.lag_verdict(med, lo, hi)))
                good = np.isfinite(cell["coupling"]).any(axis=1)
                for c in fs.cluster_perm_test(cell["coupling"][good], flies[good], n_perm=n_perm):
                    cluster_recs.append(dict(segment=seg, set=s, label=set_label(s, trials),
                                             start_ms=lag_ms[c["start"]], stop_ms=lag_ms[c["stop"] - 1],
                                             mass=c["mass"], p=c["p"]))
            else:
                for stat in ("coupling_peak", "trial_peak_median"):
                    peak_recs.append(dict(base, statistic=stat, lag_ms=np.nan, ci_lo_ms=np.nan, ci_hi_ms=np.nan,
                                          peak_r=np.nan, frac_edge=np.nan, verdict=under))
    pooled = pd.concat(pooled_parts, ignore_index=True)[POOLED_COLUMNS] if pooled_parts else _frame([], POOLED_COLUMNS)
    peaks = _frame(peak_recs, PEAK_COLUMNS)
    clusters = _frame(cluster_recs, CLUSTER_COLUMNS[:-1])
    clusters["p_holm"] = _holm_families(clusters, "p") if len(clusters) else pd.Series(dtype=float)
    return pooled, peaks, clusters[CLUSTER_COLUMNS], trial_peaks


def _dataset_group(dataset: str) -> str | None:
    if dataset in cd.COHORTS["odor10sp"].datasets:
        return "Odor10sP Trained" if "Training" in dataset else "Odor10sP Control"
    if dataset in cd.COHORTS["sensitivity"].datasets:
        return "Sensitivity"
    return None


def comparison_tables(pairs: pd.DataFrame, xc: dict, trials: pd.DataFrame, root: Path, *, n_boot: int = ll.N_BOOT):
    root = Path(root)
    vs, curves = [], []
    ref_label = {"Odor10sP Trained": "Odor10sP Trained", "Odor10sP Control": "Odor10sP Control",
                 "Unstarved": UNSTARVED_REF, "Sensitivity": UNSTARVED_REF}
    c2p = root / "C_abdomen_coupling" / "C2_curl_within_1s.csv"
    if c2p.exists():
        c2 = pd.read_csv(c2p)
        c2 = c2[c2["when"] == "all"]
        for r in c2.itertuples(index=False):
            vs.append(dict(comparison=ref_label.get(r.group, r.group), source=C3_SOURCE, kind=r.kind, group=r.group,
                           n=r.n_events, n_flies=r.n_flies, median_ms=1000 * r.median_lag_s,
                           frac_lag_neg=r.abdomen_first_pct / 100.0))
    else:
        print(f"[analyze] missing {c2p}; comparison rows skipped")
    groups = {"Odor10sP Trained": (trials["cohort"] == "odor10sp") & (trials["group"] == "trained"),
              "Odor10sP Control": (trials["cohort"] == "odor10sp") & (trials["group"] == "control")}
    for w in cd.SENSITIVITY_SETS:
        groups[cd.SENSITIVITY_SET_LABELS[w]] = cd.sensitivity_set_mask(trials, w)
    for g, mask in groups.items():
        for kind in KINDS:
            rows = _pair_rows(pairs, trials, mask, kind=kind, span=False, kept=False)
            for source, col, sub in ((M_DET_SOURCE, "det_lag_s", rows[rows["abd_event_id"].notna()]),
                                     (M_REF_SOURCE, "lag_s", rows[rows["kept"].astype(bool)])):
                s = _summ(sub, col, n_boot=n_boot)
                vs.append(dict(comparison=g, source=source, kind=kind, group=g, n=s["n"], n_flies=s["n_flies"],
                               median_ms=s["median_ms"], ci_lo_ms=s["ci_lo_ms"], ci_hi_ms=s["ci_hi_ms"],
                               frac_lag_neg=s["frac_lag_neg"]))
    tr = _aligned(trials, xc)
    lags = np.asarray(xc["lags"])
    lag_ms = lags * MS_PER_FRAME
    tr_groups = {"Odor10sP Trained": (tr["cohort"] == "odor10sp") & (tr["group"] == "trained"),
                 "Odor10sP Control": (tr["cohort"] == "odor10sp") & (tr["group"] == "control")}
    for w in cd.SENSITIVITY_SETS:
        tr_groups[cd.SENSITIVITY_SET_LABELS[w]] = cd.sensitivity_set_mask(tr, w)
    for g, mask in tr_groups.items():
        rows = np.flatnonzero(mask.to_numpy())
        flies = tr["fly_id"].to_numpy()[rows]
        for source, curve in ((M_RAW_SOURCE, _mean_rows(xc["raw_whole"][rows].astype(float))),
                              (M_COUP_SOURCE, _mean_rows(_cell_curves(xc, "span", rows)["coupling"]))):
            n_t = int(np.isfinite(xc["raw_whole"][rows]).any(axis=1).sum())
            n_f = int(np.unique(flies[np.isfinite(xc["raw_whole"][rows]).any(axis=1)]).size)
            pk = ll.parabolic_peak(curve[None], lags).iloc[0]
            ok = _powered(n_t, n_f) and np.isfinite(pk["peak_lag"])
            vs.append(dict(comparison=g, source=source, kind="all", group=g, n=n_t, n_flies=n_f,
                           peak_lag_ms=pk["peak_lag"] * MS_PER_FRAME if ok else np.nan,
                           peak_r=pk["peak_r"] if ok else np.nan))
            curves += [dict(source=source, group=g, lag_ms=a, r=b) for a, b in zip(lag_ms, curve)]
    g2p = root / "G_abdomen_phase" / "G2_speed_xcorr.csv"
    if g2p.exists():
        for r in pd.read_csv(g2p).itertuples(index=False):
            vs.append(dict(comparison=ref_label.get(r.group, r.group), source=G2_SOURCE, kind="all", group=r.group,
                           n=r.n_trials, peak_lag_ms=1000 * r.peak_lag_s, peak_r=r.peak_r))
    else:
        print(f"[analyze] missing {g2p}; comparison rows skipped")
    npz = root / "_data" / "abdomen_phase_xcorr.npz"
    if npz.exists():
        try:
            z = np.load(npz, allow_pickle=False)
            z["keys"]
        except ValueError:                                  # G2 saved its keys as an object array
            z = np.load(npz, allow_pickle=True)
        keys = z["keys"].astype(str)
        grp = np.array([_dataset_group(k.split("/")[0]) or "" for k in keys])
        lag_s = np.linspace(-5.0, 5.0, z["xc"].shape[1])
        keep = np.abs(lag_s * 1000) <= 1000 + 1e-9
        for g in ("Odor10sP Trained", "Odor10sP Control", "Sensitivity"):
            m = grp == g
            if m.any():
                cur = _mean_rows(z["xc"][m].astype(float))
                curves += [dict(source=G2_SOURCE, group=g, lag_ms=1000 * a, r=b)
                           for a, b, k in zip(lag_s, cur, keep) if k]
    else:
        print(f"[analyze] missing {npz}; comparison rows skipped")
    return _frame(vs, COMPARE_COLUMNS), _frame(curves, CURVE_COLUMNS)


def examples_table(pairs: pd.DataFrame, refined: pd.DataFrame, trials: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    sets = analysis_sets(trials)
    set_of = {}
    for s in _present(sets, EXAMPLE_SETS):
        for k in trials.loc[sets[s], "trial_key"]:
            set_of[k] = s
    ok = pairs[pairs["kept"].astype(bool) & pairs["trial_key"].isin(set_of)].copy()
    ok["set"] = ok["trial_key"].map(set_of)
    dbic = refined.set_index("event_id")["dbic"]
    rng = np.random.default_rng(seed)
    recs = []
    for kind in KINDS:
        sub = ok[ok["kind"] == kind]
        sub = sub.iloc[rng.permutation(len(sub))]
        sub = sub.drop_duplicates("fly_id").head(3)
        for i, r in enumerate(sub.itertuples(index=False), 1):
            recs.append(dict(example=f"{kind} {i}", set=r.set, trial_key=r.trial_key, kind=kind,
                             per_onset_s=r.per_onset_s, per_onset_ref_s=r.per_onset_ref_s,
                             abd_onset_ref_s=r.abd_onset_ref_s, lag_ms=1000 * r.lag_s,
                             dbic_per=dbic.get(r.per_event_id, np.nan), dbic_abd=dbic.get(r.abd_event_id, np.nan)))
    return _frame(recs, EXAMPLE_COLUMNS)


def cmd_analyze(args) -> int:
    p = paths(args.root)
    need = [p.data / f for f in BUILD_FILES]
    if not all(f.exists() for f in need):
        print("[analyze] build outputs missing: run `build` first", file=sys.stderr)
        return 1
    try:
        trials = m_trials(cd.load_trials())
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[analyze] data layer not usable: {e}", file=sys.stderr)
        return 1
    pairs = pd.read_parquet(p.data / "M_pairs.parquet")
    refined = pd.read_parquet(p.data / "M_events_refined.parquet")
    outside = pd.read_parquet(p.data / "M_events_outside.parquet")
    with np.load(p.data / "M_xcorr.npz", allow_pickle=False) as z:
        xc = {k: z[k] for k in z.files}
    nb = args.n_boot
    pooled, peaks, clusters, trial_peaks = xcorr_tables(xc, trials, n_boot=nb, n_perm=args.n_perm)
    vs, curves = comparison_tables(pairs, xc, trials, Path(args.root), n_boot=nb)
    tables = {
        "M_primary_lags.csv": primary_table(pairs, trials, n_boot=nb),
        "M_jitter_null.csv": jitter_table(refined, trials, n_jitter=args.n_jitter),
        "M_lags_by_condition.csv": condition_table(pairs, trials, n_boot=nb),
        "M_group_tests.csv": group_tests_table(pairs, trial_peaks, trials, n_boot=nb, n_perm=args.n_perm),
        "M_window_tests.csv": window_tests_table(pairs, trials, n_boot=nb, n_perm=args.n_perm),
        "M_xcorr_pooled.csv": pooled, "M_xcorr_clusters.csv": clusters, "M_xcorr_peaks.csv": peaks,
        "M_vs_C3_G2.csv": vs, "M_vs_G2_curves.csv": curves,
        "M_event_counts.csv": ll.event_counts(pairs, refined, trials, outside=outside),
    }
    p.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df[TABLES[name]].to_csv(p.out / name, index=False)
    examples_table(pairs, refined, trials).to_csv(p.out / "M0_examples.csv", index=False)
    trial_peaks.to_parquet(p.data / "M_trial_peaks.parquet")
    print(f"[analyze] wrote {len(tables) + 1} tables -> {p.out}")
    return 0


# ----------------------------------------------------------------------------------------------- plot
def lag_dots(pairs: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    """Single-event lags (ms) behind each primary row: the rows ``primary_table`` summarises."""
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    parts = []
    for s in _present(sets, PRIMARY_SETS):
        for kind in KINDS:
            rows = _pair_rows(pairs, trials, sets[s], kind=kind, odors=shared)
            parts.append(pd.DataFrame(dict(set=s, kind=kind, lag_ms=1000.0 * rows["lag_s"].to_numpy(float),
                                           fly_id=rows["fly_id"].to_numpy())))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["set", "kind", "lag_ms", "fly_id"])


def peak_rows(trial_peaks: pd.DataFrame, trials: pd.DataFrame, segment: str = "span") -> pd.DataFrame:
    """Per-trial peak lags (ms) of the trials behind each ``M_xcorr_peaks.csv`` cell (shared odors)."""
    sets = analysis_sets(trials)
    shared = shared_odors(trials, sets)
    tp = trial_peaks[trial_peaks["segment"] == segment].set_index("trial_key")
    parts = []
    for s in _present(sets, PRIMARY_SETS):
        keys = trials.loc[sets[s] & trials["odor"].isin(shared), "trial_key"].astype(str)
        keys = keys[keys.isin(tp.index)]
        parts.append(pd.DataFrame(dict(set=s, trial_key=keys.to_numpy(), peak_lag_ms=MS_PER_FRAME * tp.loc[keys, "peak_lag"].to_numpy(float),
                                       edge=tp.loc[keys, "edge"].to_numpy(bool))))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["set", "trial_key", "peak_lag_ms", "edge"])


FOOTER_FIGURES = frozenset({"M2", "M3", "M4", "M5", "M6"})        # per_leadlag_figs._footer: test dates needed


def plot_inputs(p: SimpleNamespace, ids) -> dict:
    """Only what the figures in ``ids`` read (keys documented per figure in the plan)."""
    ids = set(ids)
    out: dict = {}
    csv = lambda name: pd.read_csv(p.out / name)       # noqa: E731
    trials = m_trials(cd.load_trials()) if ids & FOOTER_FIGURES else None
    if trials is not None:
        out["test_dates"] = cohort_test_dates(trials)                  # the footer's date confound (Fix1212)
    if "M0" in ids:
        ex = csv("M0_examples.csv")
        out["examples"] = ex
        out["refined"] = pd.read_parquet(p.data / "M_events_refined.parquet")
        out["traces"] = cd.load_traces(keys=ex["trial_key"].astype(str).tolist(), signals=["per_eu", "abd_bend"])
    if "M1" in ids:
        out["recovery"] = csv("M_sim_recovery.csv")
        out["gate"] = json.loads((p.out / "M_sim_gate.json").read_text()) if (p.out / "M_sim_gate.json").exists() else {}
    if "M2" in ids:
        out["pairs"] = lag_dots(pd.read_parquet(p.data / "M_pairs.parquet"), trials)
        out["primary"] = csv("M_primary_lags.csv")
        out["jitter"] = csv("M_jitter_null.csv")
        out["group_tests"] = csv("M_group_tests.csv")
    if "M3" in ids:
        out["conditions"] = csv("M_lags_by_condition.csv")
    if ids & {"M4", "M5"}:
        out["peaks"] = csv("M_xcorr_peaks.csv")
    if "M4" in ids:
        out["pooled"] = csv("M_xcorr_pooled.csv")
        out["clusters"] = csv("M_xcorr_clusters.csv")
    if "M5" in ids:
        out["trial_peaks"] = peak_rows(pd.read_parquet(p.data / "M_trial_peaks.parquet"), trials)
    if "M6" in ids:
        out["vs"] = csv("M_vs_C3_G2.csv")
        out["curves"] = csv("M_vs_G2_curves.csv")
    return out


def _gate_passed(p: SimpleNamespace) -> bool:
    f = p.out / "M_sim_gate.json"
    if not f.exists():
        return False
    try:
        return json.loads(f.read_text()).get("pass") is True
    except (ValueError, OSError):
        return False


def cmd_plot(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    from per_analysis import fig_style as fst
    import per_leadlag_figs as figs
    p = paths(args.root)
    ids = [i.strip() for i in str(getattr(args, "only", "") or "").split(",") if i.strip()] or list(figs.FIGURES)
    bad = [i for i in ids if i not in figs.FIGURES]
    if bad:
        print(f"[plot] unknown figure id(s): {', '.join(bad)}", file=sys.stderr)
        return 1
    drawn = 0
    if "M1" in ids:
        if not (p.out / "M_sim_recovery.csv").exists():
            print("[plot] M_sim_recovery.csv missing: run `simulate` first", file=sys.stderr)
            return 1
        fst.save(figs.make("M1", plot_inputs(p, ["M1"])), p.out / figs.FIGURES["M1"])
        drawn += 1
    real = [i for i in ids if i != "M1"]
    if real and not _gate_passed(p):
        print("[plot] simulation gate not passed: real-data figures not drawn")
        return 2
    if real:
        need = [p.data / f for f in BUILD_FILES] + [p.out / n for n in TABLES]
        if not all(f.exists() for f in need):
            print("[plot] analysis outputs missing: run `build` and `analyze` first", file=sys.stderr)
            return 1
        for i in real:
            fst.save(figs.make(i, plot_inputs(p, [i])), p.out / figs.FIGURES[i])
            drawn += 1
    print(f"[plot] wrote {drawn} figures -> {p.out}")
    return 0


def cmd_all(args) -> int:
    rc = cmd_build(args)
    if rc:
        return rc
    rc = cmd_simulate(SimpleNamespace(**{**vars(args), "b_abd_speed": "stored"}))   # sensitivity row first
    if rc:
        return rc
    args.b_abd_speed = "matched"
    rc = cmd_simulate(args)
    if rc == 3:
        args.only = "M1"
        cmd_plot(args)
        return 3
    if rc:
        return rc
    rc = cmd_analyze(args)
    if rc:
        return rc
    args.only = ""
    return cmd_plot(args)


# --------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "simulate", "analyze", "plot", "all"])
    ap.add_argument("--root", type=Path, default=td.RESULTS_ROOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reps", type=int, default=sim.N_REPS)
    ap.add_argument("--n-flies", type=int, default=sim.N_FLIES_REP)
    ap.add_argument("--b-abd-speed", choices=sim.B_ABD_SPEEDS, default="matched",
                    help="simulate only: estimator B's abdomen speed; 'stored' (the data layer's abd_speed) is a "
                         "sensitivity that never gates")
    ap.add_argument("--n-boot", type=int, default=ll.N_BOOT)
    ap.add_argument("--n-perm", type=int, default=ll.N_PERM)
    ap.add_argument("--n-jitter", type=int, default=ll.N_JITTER)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    cmds = {"build": cmd_build, "simulate": cmd_simulate, "analyze": cmd_analyze, "plot": cmd_plot,
            "all": cmd_all}
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
