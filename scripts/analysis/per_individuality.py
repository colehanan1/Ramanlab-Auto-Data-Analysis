#!/usr/bin/env python3
"""O -- fly individuality within a session: build the per-trial measures, run the checkpointed repeatability
cells, write the O_*.csv tables, draw O1-O5.  Hand-run; "within-session consistency, not lifetime personality".

    scripts/analysis/run_heavy.sh --detach --name O_individuality \
        env PYTHONPATH=src <yolo-env python> scripts/analysis/per_individuality.py all --workers 4

    build    trials + traces -> <data-out>/O_trial_measures.parquet
    analyze  cells (checkpointed in <data-out>/O_cells/*.json), calibration, tables -> <out>/O_*.csv
    plot     figures O1-O5 -> <out>
    all      build, analyze, plot

Writes only <out> (default Results/PER-Retractions/O_individuality) and <data-out>/O_* (default
Results/PER-Retractions/_data).  Branch 0's coupling_* files are only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import individuality as ind  # noqa: E402
from per_analysis import individuality_stats as st  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

OUT = td.RESULTS_ROOT / "O_individuality"
TRUE_RS = (0.0, 0.3, 0.6)
FIGURES: dict = {}          # name -> function(out, data_out); filled by the figure code (Task 8)


def _load_inputs():
    trials = cd.load_trials()
    traces = cd.load_traces(keys=trials["trial_key"].tolist(), signals=list(ind.TRACE_SIGNALS))
    return trials, traces


def _sha(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def _rows_hash(df: pd.DataFrame) -> str:
    return _sha("\n".join(sorted(df["trial_key"].astype(str))).encode())


def _code_hash() -> str:
    return _sha(b"".join(Path(m.__file__).read_bytes() for m in (ind, st)))


def _seed(base: int, text: str) -> int:
    return int(base) + zlib.crc32(text.encode()) % 2 ** 31


def _slug(name: str) -> str:
    return name.replace(":", "--")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, default=_jsonable))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- jobs (top level: picklable)
def _cell_job(df, set_name, measure, n_boot, n_perm, seed):
    t0 = time.time()
    cell = ind.repeatability_cell(df, measure, n_boot=n_boot, n_perm=n_perm, seed=seed)
    cell.update(set=set_name)
    return cell, time.time() - t0


def _calib_job(design, r, n_sims, n_boot, seed, fixed, info):
    t0 = time.time()
    res = st.calibration_run(design, r, fixed=fixed, n_sims=n_sims, n_boot_sims=n_sims // 2, n_boot=n_boot,
                             n_perm=19, seed=seed)
    res.update(info)
    return res, time.time() - t0


# --------------------------------------------------------------------------- build
def cmd_build(a) -> None:
    trials, traces = _load_inputs()
    m = ind.build_measures(trials, traces)
    path = Path(a.data_out) / "O_trial_measures.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(path)
    print(f"[build] {len(m)} trials, {m['fly_id'].nunique()} flies -> {path}")
    print(m.groupby(["cohort", "phase"]).agg(trials=("trial_key", "size"), flies=("fly_id", "nunique"))
          .to_string())
    sets, _ = ind.analysis_sets(m)
    for name, df in sets.items():
        if not ind.is_contrast(name):
            e = ind.eligible(df, ind.PRIMARY)
            print(f"[build] {name}: {len(df)} trials, {df['fly_id'].nunique()} flies; "
                  f"{ind.PRIMARY} on {len(e)} trials, {e['fly_id'].nunique()} flies")


# --------------------------------------------------------------------------- analyze
def _plan_jobs(sets, a, parquet_sha):
    base_key = dict(inputs=parquet_sha, code=_code_hash(), n_boot=int(a.n_boot), seed=int(a.seed))
    cells_dir = Path(a.data_out) / "O_cells"
    jobs = []
    for name, df in sets.items():
        rows = _rows_hash(df)
        n_perm = 0 if ind.is_contrast(name) else int(a.n_perm)
        for m in ind.CONTINUOUS + ind.BINARY:
            seed = _seed(a.seed, f"{rows}|{m}")
            jobs.append(dict(kind="cell", name=f"{_slug(name)}__{m}", path=cells_dir / f"{_slug(name)}__{m}.json",
                             key={**base_key, "rows": rows, "n_perm": n_perm},
                             args=(df, name, m, int(a.n_boot), n_perm, seed), set=name, fn=_cell_job))
        if not ind.is_contrast(name) and ind.is_powered(df, ind.PRIMARY):
            design = ind.eligible(df, ind.PRIMARY)[list(st.DESIGN_COLUMNS)]
            info = dict(set=name, n_flies=int(design["fly_id"].nunique()), n_trials=int(len(design)),
                        n_batches=int(design["batch_id"].nunique()))
            for r in TRUE_RS:
                seed = _seed(a.seed, f"{rows}|calib|{r}")
                jobs.append(dict(kind="calib", name=f"calib__{_slug(name)}__R{r}",
                                 path=cells_dir / f"calib__{_slug(name)}__R{r}.json",
                                 key={**base_key, "rows": rows, "n_sims": int(a.n_sims), "n_perm": 19},
                                 args=(design, r, int(a.n_sims), min(200, int(a.n_boot)), seed, ind.ADJUST, info),
                                 set=name, fn=_calib_job))
    return jobs


def _reusable(job, force: bool) -> bool:
    if force or not job["path"].exists():
        return False
    try:
        return json.loads(job["path"].read_text()).get("key") == job["key"]
    except (ValueError, OSError):
        return False


def _run_jobs(pending, workers: int) -> None:
    def done(job, res, secs):
        _write_json(job["path"], {"key": job["key"], "result": res})
        print(f"[analyze] {job['name']} done ({secs:.1f} s)", flush=True)

    if workers <= 1:
        for job in pending:
            res, secs = job["fn"](*job["args"])
            done(job, res, secs)
        return
    with ProcessPoolExecutor(workers) as pool:
        futs = [(job, pool.submit(job["fn"], *job["args"])) for job in pending]
        for job, f in futs:
            res, secs = f.result()             # a failed job stops analyze; finished cells stay on disk
            done(job, res, secs)


def _caterpillar_null(cells) -> pd.DataFrame:
    rows = []
    for c in cells:
        if c.get("kind") != "continuous" or not c.get("powered") or not c.get("cat_lo"):
            continue
        for i, (lo, hi) in enumerate(zip(c["cat_lo"], c["cat_hi"]), start=1):
            rows.append(dict(set=c["set"], measure=c["measure"], rank=i, null_lo=lo, null_hi=hi,
                             n_flies=c["n_flies"], n_trials=c["n_trials"], n_perm=c["n_perm"]))
    return pd.DataFrame(rows, columns=["set", "measure", "rank", "null_lo", "null_hi", "n_flies", "n_trials",
                                       "n_perm"])


def cmd_analyze(a) -> None:
    data_out, out = Path(a.data_out), Path(a.out)
    pq = data_out / "O_trial_measures.parquet"
    if not pq.exists():
        sys.exit("O_trial_measures.parquet is missing: run build first")
    m = pd.read_parquet(pq)
    sets, pairs = ind.analysis_sets(m)
    own = [k for k in sets if not ind.is_contrast(k)]
    jobs = _plan_jobs(sets, a, _sha(pq.read_bytes()))
    pending = [j for j in jobs if not _reusable(j, a.force)]
    _run_jobs(pending, int(a.workers))

    loaded = {j["name"]: json.loads(j["path"].read_text())["result"] for j in jobs}
    cells = [loaded[j["name"]] for j in jobs if j["kind"] == "cell"]
    by_key = {(c["set"], c["measure"]): c for c in cells}
    out.mkdir(parents=True, exist_ok=True)

    rep = ind.assemble_repeatability([c for c in cells if c["set"] in own], own)
    rep.to_csv(out / "O_repeatability.csv", index=False)
    ind.starved_vs_unstarved(by_key, pairs).to_csv(out / "O_starved_vs_unstarved.csv", index=False)
    _caterpillar_null([c for c in cells if c["set"] in own]).to_csv(out / "O_caterpillar_null.csv", index=False)
    sim = pd.DataFrame([loaded[j["name"]] for j in jobs if j["kind"] == "calib"],
                       columns=["set", "n_flies", "n_trials", "n_batches", "true_R", "n_sims", "mean_R", "sd_R",
                                "bias", "coverage", "n_cov_sims", "reject_rate", "n_perm"])
    sim.to_csv(out / "O_simulation_check.csv", index=False)

    own_sets = {k: sets[k] for k in own}
    ind.split_half_table(own_sets, n_boot=int(a.n_boot), seed=int(a.seed)).to_csv(out / "O_split_half.csv",
                                                                                  index=False)
    ind.cross_trait_table(own_sets, n_boot=int(a.n_boot), n_perm=int(a.n_perm),
                          seed=int(a.seed)).to_csv(out / "O_cross_trait.csv", index=False)
    fm = []
    for s in own:
        for meas in ind.CONTINUOUS + ind.BINARY:
            f = ind.fly_means(sets[s], meas)
            f.insert(0, "measure", meas)
            f.insert(0, "set", s)
            fm.append(f)
    pd.concat(fm, ignore_index=True).to_csv(out / "O_fly_means.csv", index=False)
    ind.cohort_means(sets).to_csv(out / "O_cohort_means.csv", index=False)
    ind.counts_table(sets).to_csv(out / "O_counts.csv", index=False)
    print(f"[analyze] done: {len(jobs)} jobs ({len(jobs) - len(pending)} reused)")


# --------------------------------------------------------------------------- plot / main
def cmd_plot(a) -> None:
    for name, fn in FIGURES.items():
        fn(Path(a.out), Path(a.data_out))
        print(f"[plot] {name}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "analyze", "plot", "all"])
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--data-out", default=str(cd.DATA_DIR))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-perm", type=int, default=999)
    p.add_argument("--n-sims", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.cmd in ("build", "all"):
        cmd_build(a)
    if a.cmd in ("analyze", "all"):
        cmd_analyze(a)
    if a.cmd in ("plot", "all"):
        cmd_plot(a)
    if a.cmd == "all":
        print("[all] done")


if __name__ == "__main__":
    main()
