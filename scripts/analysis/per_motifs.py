#!/usr/bin/env python3
"""P: unsupervised movement motifs - the checkpointed CLI (spec section 13). Hand-run.

    PY="env PYTHONPATH=src /home/ramanlab/anaconda3/envs/yolo-env/bin/python3"
    scripts/analysis/run_heavy.sh --detach --name p_build $PY scripts/analysis/per_motifs.py build --workers 4
    scripts/analysis/run_heavy.sh --detach --name p_boot  $PY scripts/analysis/per_motifs.py bootstrap
    scripts/analysis/run_heavy.sh --detach --name p_ctrl  $PY scripts/analysis/per_motifs.py controls
    $PY scripts/analysis/per_motifs.py analyze
    $PY scripts/analysis/per_motifs.py gallery

Stages (``all`` runs them in this order): ``build`` (features, reference fit, labels, counts),
``bootstrap`` (refits over flies, Hungarian-matched Jaccard), ``controls`` (planted motifs, held-out flies,
250 ms chunk shuffle, HDBSCAN scan), ``analyze`` (profiles, names, usage tables), ``gallery`` (exemplar
clips), ``plot`` (Task 10).  Every stage is checkpointed: re-running it continues, and a checkpoint written
with other parameters raises ``CheckpointMismatch`` (re-run ``build --fresh``).

Outputs only: ``<data-dir>/P_*`` (``_data/P_*``) and ``<out-dir>`` (``P_motifs/``).  Nothing else is written.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import joblib  # noqa: E402  (only ever loads this script's own P_ref_rf.joblib)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import motif_gallery  # noqa: E402
from per_analysis import motif_usage  # noqa: E402
from per_analysis import motifs  # noqa: E402

OUT_DEFAULT = cd.DATA_DIR.parent / "P_motifs"
DATA_DEFAULT = cd.DATA_DIR
FIT_COHORTS = ("odor10sp", "sensitivity")
CSV_NAMES = (
    "P_counts.csv", "P_run_parameters.csv", "P_stability.csv", "P_bootstrap_jaccard.csv",
    "P_bootstrap_refits.csv", "P_planted_check.csv", "P_heldout_usage.csv", "P_shuffle_control.csv",
    "P_scan.csv", "P_motif_profiles.csv", "P_motifs.csv", "P_primary_onset_vs_before.csv",
    "P_onset_vs_before_by_odor.csv", "P_usage_by_window.csv", "P_usage_contrasts.csv", "P_transitions.csv",
    "P_transition_tests.csv", "P_usage_over_time.csv", "P_exemplars.csv")
STAGE_ORDER = ("build", "bootstrap", "controls", "analyze")
PLANTED_KW = dict(n_flies=12, n_trials=3, n_points=10_000, seed=1)     # planted_check's own defaults
N_USAGE_WINDOW_BOOT = 1000
N_USAGE_TIME_BOOT = 500


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    t = _tmp(path)
    df.to_csv(t, index=False)
    os.replace(t, path)


def _save_npz(path: Path, **arrays) -> None:
    t = _tmp(path)
    with open(t, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(t, path)


def _save_json(path: Path, obj) -> None:
    t = _tmp(path)
    t.write_text(json.dumps(obj, sort_keys=True))
    os.replace(t, path)


def _save_npy(path: Path, arr: np.ndarray) -> None:
    t = _tmp(path)
    with open(t, "wb") as fh:
        np.save(fh, arr)
    os.replace(t, path)


def _jsonable(params: Mapping) -> dict:
    return json.loads(json.dumps(params, sort_keys=True, default=str))


def _load_ckpt(path: Path, params: Mapping) -> dict:
    """The arrays of a checkpoint after ``check_params``; raises CheckpointMismatch."""
    with np.load(path, allow_pickle=False) as z:
        motifs.check_params(str(z["params_json"]), params, where=path.name)
        return {k: z[k] for k in z.files if k != "params_json"}


def _scalar(v):
    return v.item() if getattr(v, "ndim", 1) == 0 else v


def _count(trials: pd.DataFrame, rows) -> dict:
    rows = np.asarray(rows, dtype=int)
    return dict(n_trials=int(len(rows)), n_flies=int(trials["fly_id"].iloc[rows].nunique()) if len(rows) else 0)


def data_sha(trials: pd.DataFrame, data_dir: Path) -> str:
    """sha1 of the P trial keys in row order, their cohorts and the data layer's build meta bytes."""
    h = hashlib.sha1()
    h.update("\n".join(map(str, trials["trial_key"])).encode())
    h.update(b"\0")
    h.update("\n".join(map(str, trials["cohort"])).encode())
    meta = Path(data_dir) / "coupling_build_meta.json"
    if meta.exists():
        h.update(b"\0")
        h.update(meta.read_bytes())
    return h.hexdigest()


def fit_params(a, sha: str) -> dict:
    """Everything a fitted checkpoint depends on (never n_boot, workers, n_perm or n_boot_ci)."""
    return {
        "n_points": int(a.points), "seed": int(a.seed), "fit_cohorts": list(FIT_COHORTS), "data_sha": sha,
        "features": {"inputs": list(motifs.INPUTS), "freqs_hz": [float(f) for f in motifs.FREQS_HZ],
                     "omega0": float(motifs.OMEGA0), "smooth_frames": int(motifs.SMOOTH_FRAMES),
                     "max_gap_frames": int(motifs.MAX_GAP_FRAMES), "clip_z": float(motifs.CLIP_Z),
                     "edge_frames": int(motifs.EDGE_FRAMES)},
        "umap": dict(motifs.UMAP_KW),
        "hdbscan": {"min_cluster_frac": float(motifs.MIN_CLUSTER_FRAC), "min_samples": int(motifs.MIN_SAMPLES)},
        "rf": dict(motifs.RF_KW),
        "min_run_frames": int(motifs.MIN_RUN_FRAMES),
    }


def feature_params(params: Mapping) -> dict:
    return {"features": params["features"], "data_sha": params["data_sha"], "fit_cohorts": params["fit_cohorts"]}


def _flatten(prefix: str, v, out: dict) -> None:
    if isinstance(v, Mapping):
        for k, x in v.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), x, out)
    elif v is None:
        out[prefix] = ""
    elif isinstance(v, (list, tuple, np.ndarray)):
        out[prefix] = ",".join(str(x) for x in v)
    else:
        out[prefix] = str(v)


def write_run_parameters(out_dir: Path, stage: str, params: Mapping) -> Path:
    """Upsert ``P_run_parameters.csv`` (stage, parameter, value): the stage's old rows are replaced."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "P_run_parameters.csv"
    flat: dict = {}
    _flatten("", params, flat)
    new = pd.DataFrame({"stage": stage, "parameter": list(flat), "value": list(flat.values())})
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = pd.concat([old[old["stage"] != stage], new], ignore_index=True)
    rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    new = new.assign(_r=new["stage"].map(lambda s: rank.get(s, len(rank)))).sort_values(
        ["_r", "parameter"], kind="stable").drop(columns="_r")
    _save_csv(new, path)
    return path


def _version(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return ""


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------------------------
# --fresh: P's own outputs and nothing else
# ---------------------------------------------------------------------------------------------
_OWN_SUFFIXES = (".npz", ".npy", ".f32", ".json", ".parquet", ".joblib", ".csv", ".png", ".mp4", ".html", ".tmp")


def _remove_own(dirpath: Path) -> None:
    """Delete the files P wrote under ``dirpath`` (known suffixes) and the empty folders left."""
    for p in sorted(dirpath.rglob("*"), key=lambda q: len(q.parts), reverse=True):
        if p.is_file() and p.suffix in _OWN_SUFFIXES:
            p.unlink()
        elif p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass
    try:
        dirpath.rmdir()
    except OSError:
        pass


def _fresh(data_dir: Path, out_dir: Path) -> None:
    for p in sorted(Path(data_dir).glob("P_*")):
        if p.is_dir():
            _remove_own(p)
        elif p.is_file():
            p.unlink()
    for p in sorted(Path(out_dir).glob("P*")):
        if p.is_file():
            p.unlink()                                  # summary.md does not start with P
    g = Path(out_dir) / "gallery"
    if g.is_dir():
        _remove_own(g)


# ---------------------------------------------------------------------------------------------
# state shared by the stages
# ---------------------------------------------------------------------------------------------
class State:
    """What ``build`` left on disk, loaded for the later stages."""

    def __init__(self, a):
        self.data = Path(a.data_dir)
        self.out = Path(a.out_dir)
        need = ("P_trials.parquet", "P_norm.json", "P_features.json", "P_usable.npy", "P_valid.npy",
                "P_ref.npz", "P_ref_rf.joblib", "P_labels.npz", "P_runs.parquet")
        missing = [n for n in need if not (self.data / n).exists()]
        if missing:
            raise SystemExit(f"[{a.cmd}] needs build first (missing {', '.join(missing)}): run `build`")
        self.trials = pd.read_parquet(self.data / "P_trials.parquet").reset_index(drop=True)
        self.fly = self.trials["fly_id"].to_numpy().astype(str)
        self.fit_rows = np.flatnonzero(self.trials["fit"].to_numpy())
        self.norm = {k: tuple(v) for k, v in json.loads((self.data / "P_norm.json").read_text()).items()}
        self.usable = np.load(self.data / "P_usable.npy")
        self.valid = np.load(self.data / "P_valid.npy")
        self.feats = _open_features(self.data / "P_features.f32", self.data / "P_features.json")
        self.params = fit_params(a, data_sha(self.trials, self.data))
        z = _load_ckpt(self.data / "P_ref.npz", self.params)
        self.ref = motifs.MotifModel(
            rf=joblib.load(self.data / "P_ref_rf.joblib"), embedding=z["embedding"], cluster=z["cluster"],
            n_motifs=int(_scalar(z["n_motifs"])), noise_frac=float(_scalar(z["noise_frac"])),
            oob_acc=float(_scalar(z["oob_acc"])), fit_s=float(_scalar(z["fit_s"])))
        self.sample_idx = z["sample_idx"]
        lab = _load_ckpt(self.data / "P_labels.npz", self.params)
        self.labels, self.raw = lab["labels"], lab["raw"]
        self.K = self.ref.n_motifs
        self.eval_trials = motifs.eval_rows(self.fly, self.fit_rows, rng=np.random.default_rng([a.seed, 9]))


def _open_features(path: Path, meta_path: Path) -> np.memmap:
    shape = tuple(json.loads(meta_path.read_text())["shape"])
    return np.memmap(path, dtype=np.float32, mode="r", shape=shape)


def _compute_features(sig: Mapping[str, np.ndarray], norm, path: Path, workers: int):
    """Features of every row into a float32 memmap at ``path``; returns (memmap, usable, valid)."""
    n = len(next(iter(sig.values())))
    shape = (n, cd.N_FRAMES, motifs.N_FEATURES)
    t = _tmp(path)
    mm = np.memmap(t, dtype=np.float32, mode="w+", shape=shape)
    usable = np.zeros((n, cd.N_FRAMES), bool)
    valid = np.zeros((n, cd.N_FRAMES), bool)
    spans = [(i, min(i + motifs.CHUNK_TRIALS, n)) for i in range(0, n, motifs.CHUNK_TRIALS)]
    jobs = (joblib.delayed(motifs.stack_features)({s: np.asarray(sig[s][i:j]) for s in motifs.INPUTS}, norm,
                                                  cd.FPS, return_valid=True) for i, j in spans)
    for (i, j), (f, u, v) in zip(spans, joblib.Parallel(n_jobs=max(1, workers), return_as="generator")(jobs)):
        mm[i:j] = f
        usable[i:j] = u
        valid[i:j] = v
    mm.flush()
    del mm
    os.replace(t, path)
    return np.memmap(path, dtype=np.float32, mode="r", shape=shape), usable, valid


def _feature_meta(shape, fparams) -> dict:
    return {"shape": list(shape), "dtype": "float32", "feature_names": motifs.feature_names(),
            "params": _jsonable(fparams)}


def _load_traces(trials: pd.DataFrame, signals) -> dict:
    keys = trials["trial_key"].tolist()
    tr = cd.load_traces(keys=keys, signals=list(signals))
    if list(map(str, tr["keys"])) != list(map(str, keys)):
        raise ValueError("load_traces returned other trial keys than asked for, or in another order")
    return tr


# ---------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------
def cmd_build(a) -> None:
    data, out = Path(a.data_dir), Path(a.out_dir)
    data.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if a.fresh:
        _fresh(data, out)
    all_trials = cd.load_trials()
    trials = all_trials[all_trials["has_abdomen"].astype(bool)].reset_index(drop=True)
    trials["fit"] = trials["cohort"].isin(FIT_COHORTS)
    trials.to_parquet(data / "P_trials.parquet", index=False)
    sha = data_sha(trials, data)
    params = fit_params(a, sha)
    fparams = _jsonable(feature_params(params))
    fit_rows = np.flatnonzero(trials["fit"].to_numpy())
    fly = trials["fly_id"].to_numpy().astype(str)
    N = len(trials)

    tr = _load_traces(trials, motifs.INPUTS)
    norm = motifs.fit_norm({s: np.asarray(tr[s])[fit_rows] for s in motifs.INPUTS})
    _save_json(data / "P_norm.json", {k: [float(x) for x in v] for k, v in norm.items()})

    shape = (N, cd.N_FRAMES, motifs.N_FEATURES)
    meta_path = data / "P_features.json"
    reuse = False
    if meta_path.exists() and all((data / f).exists() for f in ("P_features.f32", "P_usable.npy", "P_valid.npy")):
        m = json.loads(meta_path.read_text())
        reuse = (m.get("params") == fparams and tuple(m.get("shape", ())) == shape
                 and (data / "P_features.f32").stat().st_size == int(np.prod(shape)) * 4)
    if reuse:
        feats = _open_features(data / "P_features.f32", meta_path)
        usable, valid = np.load(data / "P_usable.npy"), np.load(data / "P_valid.npy")
    else:
        feats, usable, valid = _compute_features(tr, norm, data / "P_features.f32", a.workers)
        _save_npy(data / "P_usable.npy", usable)
        _save_npy(data / "P_valid.npy", valid)
        _save_json(meta_path, _feature_meta(shape, fparams))                      # last: marks the files complete

    ref = _reference(a, data, params, feats, usable, fly, fit_rows)
    if ref.degenerate:
        raise SystemExit("[build] the reference fit found fewer than 2 motifs: check the data or the fit "
                         "settings before building anything on it")
    labels, raw, runs = _labels(data, params, ref, feats, usable, trials, N)

    metrics = motifs.structure_metrics(ref, labels[fit_rows], raw[fit_rows])
    sample_idx = np.load(data / "P_ref.npz")["sample_idx"]
    counts = _counts(all_trials, trials, labels, usable, valid, runs)
    _save_csv(counts, out / "P_counts.csv")

    rp = dict(params)
    rp.update(workers=int(a.workers), n_points_drawn=int(len(sample_idx)), fallback_reason=a.fallback_reason or "",
              fit_s=float(ref.fit_s), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
              n_motifs=int(ref.n_motifs), noise_frac=float(ref.noise_frac), oob_acc=float(ref.oob_acc),
              median_run_s=metrics["median_run_s"], persistence=metrics["persistence"],
              git_head=_git_head(),
              version={"numpy": np.__version__, "pandas": pd.__version__, "scipy": _version("scipy"),
                       "sklearn": _version("scikit-learn"), "umap": _version("umap-learn"),
                       "hdbscan": _version("hdbscan"), "matplotlib": matplotlib.__version__})
    for c, g in trials.groupby("cohort", sort=True):
        rp[f"n_trials.{c}"] = int(len(g))
        rp[f"n_flies.{c}"] = int(g["fly_id"].nunique())
        rp[f"n_fit_flies.{c}"] = int(g.loc[g["fit"], "fly_id"].nunique())
    write_run_parameters(out, "build", rp)

    fit_t = trials.iloc[fit_rows]
    asg = trials[~trials["fit"]]
    lost = counts["frames_lost_gap_edge"].sum() / max(counts["frames_valid_in_range"].sum(), 1)
    print(f"[build] {N} trials ({len(fit_t)} fitted from {fit_t['fly_id'].nunique()} flies; {len(asg)} assigned "
          f"only from {asg['fly_id'].nunique()} flies) | {ref.n_motifs} motifs, noise {100 * ref.noise_frac:.1f} %, "
          f"OOB {ref.oob_acc:.3f}, fit {ref.fit_s:.0f} s, peak {rp['peak_rss_mb']:.0f} MB | gap edges cost "
          f"{100 * lost:.1f} % of valid in-range frames")


def _reference(a, data, params, feats, usable, fly, fit_rows) -> "motifs.MotifModel":
    npz, rf_path = data / "P_ref.npz", data / "P_ref_rf.joblib"
    if npz.exists() and rf_path.exists():
        z = _load_ckpt(npz, params)
        return motifs.MotifModel(rf=joblib.load(rf_path), embedding=z["embedding"], cluster=z["cluster"],
                                 n_motifs=int(_scalar(z["n_motifs"])), noise_frac=float(_scalar(z["noise_frac"])),
                                 oob_acc=float(_scalar(z["oob_acc"])), fit_s=float(_scalar(z["fit_s"])))
    draws = {f: 1 for f in dict.fromkeys(fly[fit_rows].tolist())}
    idx = motifs.fly_balanced_sample(fly[fit_rows], usable[fit_rows], a.points,
                                     rng=np.random.default_rng([a.seed, 0]), draws=draws)
    idx[:, 0] = fit_rows[idx[:, 0]]
    X = np.asarray(feats[idx[:, 0], idx[:, 1]])
    model = motifs.fit_motifs(X, seed=a.seed, workers=a.workers)
    if model.degenerate:
        raise SystemExit("[build] the reference fit found fewer than 2 motifs: check the data or the fit "
                         "settings before building anything on it")
    t = _tmp(rf_path)
    joblib.dump(model.rf, t)
    os.replace(t, rf_path)
    _save_npz(npz, sample_idx=idx, embedding=model.embedding, cluster=model.cluster, n_motifs=model.n_motifs,
              noise_frac=model.noise_frac, oob_acc=model.oob_acc, fit_s=model.fit_s,
              params_json=np.array(json.dumps(params, sort_keys=True, default=str)))
    return model


def _labels(data, params, ref, feats, usable, trials, N):
    lp, rp = data / "P_labels.npz", data / "P_runs.parquet"
    if lp.exists() and rp.exists():
        z = _load_ckpt(lp, params)
        return z["labels"], z["raw"], pd.read_parquet(rp)
    labels = np.full((N, cd.N_FRAMES), -1, np.int16)
    raw = np.full((N, cd.N_FRAMES), -1, np.int16)
    parts = []
    for i in range(0, N, motifs.CHUNK_TRIALS):
        j = min(i + motifs.CHUNK_TRIALS, N)
        lab, rw, proba = motifs.label_trials(ref, np.asarray(feats[i:j]), usable[i:j], return_raw=True,
                                             return_proba=True)
        labels[i:j], raw[i:j] = lab, rw
        parts.append(motifs.run_table(lab, proba, rows=np.arange(i, j)))
        del proba
    runs = pd.concat(parts, ignore_index=True) if parts else motifs.run_table(np.empty((0, cd.N_FRAMES), np.int16))
    runs["trial_key"] = trials["trial_key"].to_numpy()[runs["trial_row"].to_numpy()]
    runs["cohort"] = trials["cohort"].to_numpy()[runs["trial_row"].to_numpy()]
    _save_npz(lp, labels=labels, raw=raw, params_json=np.array(json.dumps(params, sort_keys=True, default=str)))
    t = _tmp(rp)
    runs.to_parquet(t, index=False)
    os.replace(t, rp)
    return labels, raw, runs


def _counts(all_trials, trials, labels, usable, valid, runs) -> pd.DataFrame:
    E, NF = motifs.EDGE_FRAMES, cd.N_FRAMES
    run_n = np.bincount(runs["trial_row"].to_numpy(), minlength=len(trials)) if len(runs) else np.zeros(len(trials), int)
    recs = []
    for (c, g, ph), cell in all_trials.groupby(["cohort", "group", "phase"], sort=True):
        rows = np.flatnonzero(((trials["cohort"] == c) & (trials["group"] == g) & (trials["phase"] == ph)).to_numpy())
        masks = motif_usage.window_masks(float(cd.COHORTS[c].odor_s)) if c in cd.COHORTS else None
        v_in = int(valid[rows][:, E:NF - E].sum())
        u_n = int(usable[rows].sum())
        rec = dict(cohort=c, group=g, phase=ph, n_trials=int(len(rows)),
                   n_flies=int(trials["fly_id"].iloc[rows].nunique()) if len(rows) else 0,
                   fit=bool(c in FIT_COHORTS),
                   labelled_frac=float((labels[rows] >= 0).sum() / u_n) if u_n else float("nan"),
                   n_runs=int(run_n[rows].sum()), frames_valid_in_range=v_in, frames_usable=u_n,
                   frames_lost_gap_edge=v_in - u_n,
                   frames_lost_gap_edge_frac=(v_in - u_n) / v_in if v_in else float("nan"))
        for w in ("pre_3s", "onset_0_3"):
            vw = int(valid[rows][:, masks[w]].sum()) if masks is not None else 0
            uw = int(usable[rows][:, masks[w]].sum()) if masks is not None else 0
            rec[f"lost_frac_{w}"] = (vw - uw) / vw if vw else float("nan")
        rec["n_trials_no_abdomen"] = int((~cell["has_abdomen"].astype(bool)).sum())
        recs.append(rec)
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------------------------
def _stack_matched(refits) -> np.ndarray:
    return np.stack([np.asarray(r["matched"], dtype=float) for r in refits]) if refits else np.zeros((0, 0))


def cmd_bootstrap(a) -> None:
    st = State(a)
    inp = motifs.FitInputs(feats=st.feats, usable=st.usable, trial_fly=st.fly, rows=st.fit_rows,
                           eval_trials=st.eval_trials)
    ref_eval = st.labels[st.eval_trials]

    def refit(b: int) -> dict:
        t0 = time.time()
        res = motifs.bootstrap_refit(b, inp, ref_eval, st.K, n_points=a.points, seed=a.seed, stream=1,
                                     workers=a.workers)
        med = float(np.median(res["matched"])) if len(res["matched"]) else float("nan")
        print(f"[bootstrap] refit {b}: {res['n_motifs']} motifs, median matched Jaccard {med:.2f}, "
              f"{time.time() - t0:.0f} s", flush=True)
        return res

    refits = motifs.run_bootstrap(st.data / "P_boot", st.params, refit, n_boot=a.n_boot)
    cnt = _count(st.trials, st.eval_trials)
    stab = motifs.stability_table(_stack_matched(refits))
    _save_csv(stab.assign(**cnt), st.out / "P_stability.csv")
    recs = [dict(refit=b, motif=m, jaccard=float(j)) for b, r in enumerate(refits)
            for m, j in enumerate(np.asarray(r["matched"], dtype=float))]
    _save_csv(pd.DataFrame(recs, columns=["refit", "motif", "jaccard"]).assign(**cnt),
              st.out / "P_bootstrap_jaccard.csv")
    rr = pd.DataFrame([dict(refit=b, n_motifs=int(_scalar(r["n_motifs"])), noise_frac=float(_scalar(r["noise_frac"])),
                            oob_acc=float(_scalar(r["oob_acc"])), n_fly_draws=int(np.sum(r["fly_draws"])),
                            n_distinct_flies=int(len(r["fly_ids"]))) for b, r in enumerate(refits)])
    _save_csv(rr.assign(**cnt), st.out / "P_bootstrap_refits.csv")
    write_run_parameters(st.out, "bootstrap", dict(n_boot=a.n_boot, seed=a.seed, stable_jaccard=motifs.STABLE_JACCARD,
                                                   n_eval_trials=int(len(st.eval_trials))))


# ---------------------------------------------------------------------------------------------
# controls
# ---------------------------------------------------------------------------------------------
def _label_rows(model, feats, usable, rows, *, raw=False):
    rows = np.asarray(rows, dtype=int)
    lab = np.full((len(rows), cd.N_FRAMES), -1, np.int16)
    rw = np.full((len(rows), cd.N_FRAMES), -1, np.int16)
    for i in range(0, len(rows), motifs.CHUNK_TRIALS):
        sl = slice(i, i + motifs.CHUNK_TRIALS)
        out = motifs.label_trials(model, np.asarray(feats[rows[sl]]), usable[rows[sl]], return_raw=True)
        lab[sl], rw[sl] = out[0], out[1]
    return (lab, rw) if raw else lab


def _sample_fit(rows, st, rng, feats, usable):
    """Fly-balanced sample (one draw per fly) of ``rows``: (indices into all trials, feature rows)."""
    draws = {f: 1 for f in dict.fromkeys(st.fly[rows].tolist())}
    idx = motifs.fly_balanced_sample(st.fly[rows], usable[rows], int(st.params["n_points"]), rng=rng, draws=draws)
    idx[:, 0] = rows[idx[:, 0]]
    return idx, np.asarray(feats[idx[:, 0], idx[:, 1]])


def _read_matched(boot_dir: Path, params: Mapping) -> np.ndarray | None:
    files = sorted(Path(boot_dir).glob("refit_*.npz"))
    if not files:
        return None
    rows = []
    for f in files:
        z = _load_ckpt(f, params)
        rows.append(np.asarray(z["matched"], dtype=float))
    return np.stack(rows)


def cmd_controls(a) -> None:
    st = State(a)
    data, out, seed = st.data, st.out, a.seed
    # 1. planted motifs, and the same traces chunk-shuffled
    recs = []
    for variant, kw in (("planted", {}), ("planted, chunk-shuffled", {"shuffle_chunks": motifs.CHUNK_FRAMES})):
        res = motifs.planted_check(**PLANTED_KW, workers=a.workers, **kw)
        recs.append(dict(variant=variant, **res, n_flies=PLANTED_KW["n_flies"],
                         n_trials=PLANTED_KW["n_flies"] * PLANTED_KW["n_trials"]))
    _save_csv(pd.DataFrame(recs), out / "P_planted_check.csv")

    # 2. held-out flies
    hparams = {**st.params, "control": "heldout", "heldout_frac": motifs.HELDOUT_FRAC}
    hpath = data / "P_heldout.npz"
    if hpath.exists():
        h = _load_ckpt(hpath, hparams)
    else:
        train, ho = motifs.heldout_split(st.fly, st.trials["cohort"].to_numpy(), st.fit_rows,
                                         rng=np.random.default_rng([seed, 3]))
        idx, X = _sample_fit(train, st, np.random.default_rng([seed, 3, 1]), st.feats, st.usable)
        m80 = motifs.fit_motifs(X, seed=seed + 3000, workers=a.workers)
        ev_train = np.intersect1d(st.eval_trials, train)
        h = dict(train_rows=train, heldout_rows=ho, eval_train_rows=ev_train,
                 m80_heldout=_label_rows(m80, st.feats, st.usable, ho),
                 m80_train=_label_rows(m80, st.feats, st.usable, ev_train),
                 n_80=0 if m80.degenerate else m80.n_motifs, fit_s=m80.fit_s)
        _save_npz(hpath, params_json=np.array(json.dumps(hparams, sort_keys=True, default=str)), **h)
    ho, ev_train = h["heldout_rows"], h["eval_train_rows"]
    ht = motifs.heldout_table(st.labels[ho], h["m80_heldout"], h["m80_train"], st.K, int(_scalar(h["n_80"])),
                              st.fly[ho], st.fly[ev_train], n_boot=a.n_boot_ci, seed=seed)
    _save_csv(ht.assign(**_count(st.trials, ho)), out / "P_heldout_usage.csv")

    # 3. 250 ms chunk shuffle
    sparams = {**st.params, "control": "chunk_shuffle", "chunk_frames": motifs.CHUNK_FRAMES}
    spath, fpath = data / "P_shuffle.npz", data / "P_features_shuffled.f32"
    n = len(st.trials)
    size_ok = fpath.exists() and fpath.stat().st_size == n * cd.N_FRAMES * motifs.N_FEATURES * 4
    sh = _load_ckpt(spath, sparams) if spath.exists() and size_ok else None
    if sh is None:
        tr = _load_traces(st.trials, motifs.INPUTS)
        shuf = motifs.chunk_shuffle({s: np.asarray(tr[s]) for s in motifs.INPUTS},
                                    rng=np.random.default_rng([seed, 2]))
        feats_sh, usable_sh, _ = _compute_features(shuf, st.norm, fpath, a.workers)
        idx, X = _sample_fit(st.fit_rows, st, np.random.default_rng([seed, 2, 0]), feats_sh, usable_sh)
        msh = motifs.fit_motifs(X, seed=seed + 2000, workers=a.workers)
        lab_sh, raw_sh = _label_rows(msh, feats_sh, usable_sh, st.eval_trials, raw=True)
        sh = dict(usable=usable_sh, eval_trials=st.eval_trials, labels_eval=lab_sh, raw_eval=raw_sh,
                  n_motifs=0 if msh.degenerate else msh.n_motifs, noise_frac=msh.noise_frac,
                  oob_acc=msh.oob_acc, fit_s=msh.fit_s)
        _save_npz(spath, params_json=np.array(json.dumps(sparams, sort_keys=True, default=str)), **sh)
    feats_sh = _open_features_raw(fpath, (n, cd.N_FRAMES, motifs.N_FEATURES))
    usable_sh = sh["usable"]
    K_sh = int(_scalar(sh["n_motifs"]))
    inp = motifs.FitInputs(feats=feats_sh, usable=usable_sh, trial_fly=st.fly, rows=st.fit_rows,
                           eval_trials=st.eval_trials)
    refits_sh = motifs.run_bootstrap(
        data / "P_boot_shuffle", {**st.params, "control": "chunk_shuffle"},
        lambda b: motifs.bootstrap_refit(b, inp, sh["labels_eval"], K_sh, n_points=a.points, seed=seed, stream=2,
                                         workers=a.workers),
        n_boot=motifs.N_SHUFFLE_BOOT)
    real_matched = _read_matched(data / "P_boot", st.params)
    if real_matched is None:
        print("[controls] note: no bootstrap refits yet (run `bootstrap`); the real row's Jaccard stays NaN")
    ev = st.eval_trials
    real = motifs.control_row("real", motifs.structure_metrics(st.ref, st.labels[ev], st.raw[ev]), real_matched)
    sh_model = motifs.MotifModel(rf=None, embedding=np.empty((0, 2)), cluster=np.empty(0), n_motifs=K_sh,
                                 noise_frac=float(_scalar(sh["noise_frac"])), oob_acc=float(_scalar(sh["oob_acc"])),
                                 fit_s=float(_scalar(sh["fit_s"])))
    shuf_row = motifs.control_row("chunk-shuffled",
                                  motifs.structure_metrics(sh_model, sh["labels_eval"], sh["raw_eval"]),
                                  _stack_matched(refits_sh) if refits_sh else None)
    _save_csv(pd.DataFrame([real, shuf_row]).assign(**_count(st.trials, ev)), out / "P_shuffle_control.csv")

    # 4. HDBSCAN parameter scan on the reference embedding
    scan = motifs.param_scan(st.ref.embedding, st.ref.cluster, workers=a.workers)
    _save_csv(scan.assign(**_count(st.trials, np.unique(st.sample_idx[:, 0]))), out / "P_scan.csv")

    write_run_parameters(out, "controls", dict(
        n_shuffle_boot=motifs.N_SHUFFLE_BOOT, chunk_frames=motifs.CHUNK_FRAMES, heldout_frac=motifs.HELDOUT_FRAC,
        n_80=int(_scalar(h["n_80"])), heldout_seed=seed + 3000, shuffle_seed=seed + 2000,
        heldout_fit_s=float(_scalar(h["fit_s"])), planted=dict(PLANTED_KW)))


def _open_features_raw(path: Path, shape) -> np.memmap:
    return np.memmap(path, dtype=np.float32, mode="r", shape=tuple(shape))


# ---------------------------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------------------------
def _annotate(df: pd.DataFrame, names: Mapping[int, str], stable: set, col: str = "motif",
              prefix: str = "") -> pd.DataFrame:
    df = df.copy()
    pos = list(df.columns).index(col) + 1 if col in df.columns else len(df.columns)
    nm = df[col].map(lambda m: names.get(int(m), "")) if len(df) else pd.Series([], dtype=object)
    sb = df[col].map(lambda m: int(m) in stable).astype(bool) if len(df) else pd.Series([], dtype=bool)
    df.insert(pos, f"{prefix}name", nm.to_numpy() if len(df) else [])
    df.insert(pos + 1, f"{prefix}stable", sb.to_numpy() if len(df) else [])
    return df


def cmd_analyze(a) -> None:
    st = State(a)
    out, K = st.out, st.K
    sp = out / "P_stability.csv"
    if not sp.exists():
        raise SystemExit("[analyze] needs P_stability.csv: run `bootstrap` first")
    stab = pd.read_csv(sp)
    stable_list = [int(m) for m in stab.loc[stab["stable"].astype(bool), "motif"]]
    stable = set(stable_list)
    trials, labels, fit = st.trials, st.labels, st.fit_rows

    tr = _load_traces(trials, motifs.INPUTS)
    prof = motifs.motif_profiles(tr, labels, K, st.norm, rows=fit)
    mz = prof.pivot(index="motif", columns="signal", values="median_z")[list(motifs.INPUTS)].fillna(0.0)
    names = motifs.name_motifs(mz)
    fams = motifs.motif_families(mz)

    lab_fit = labels[fit]
    runs = pd.read_parquet(st.data / "P_runs.parquet")
    runs_fit = runs[runs["trial_row"].isin(fit)]
    tu = motifs.trial_usage(lab_fit, K)
    share = np.array([np.nanmean(tu[:, m]) if np.isfinite(tu[:, m]).any() else np.nan for m in range(K)])
    rows_m = []
    for m in range(K):
        r = runs_fit[runs_fit["motif"] == m]
        sr = stab[stab["motif"] == m].iloc[0]
        rows_m.append(dict(motif=m, name=names[m], family=fams[m], stable=bool(m in stable),
                           median_jaccard=float(sr["median_jaccard"]), q25=float(sr["q25"]), q75=float(sr["q75"]),
                           usage_share=float(share[m]), n_runs=int(len(r)),
                           median_run_s=float(r["dur_s"].median()) if len(r) else float("nan"),
                           n_trials=int(r["trial_row"].nunique()),
                           n_flies=int(len(np.unique(st.fly[r["trial_row"].to_numpy()])))))
    mt = pd.DataFrame(rows_m)
    fam_name = {}
    for f, g in mt.groupby("family"):
        fam_name[f] = g.sort_values(["usage_share", "motif"], ascending=[False, True]).iloc[0]["name"]
    mt["family_name"] = mt["family"].map(fam_name)
    mt["color"] = mt["family"].map(lambda f: motifs.family_color(int(f)))
    mt = mt[["motif", "name", "family", "family_name", "color", "stable", "median_jaccard", "q25", "q75",
             "usage_share", "n_runs", "median_run_s", "n_trials", "n_flies"]]
    _save_csv(mt, out / "P_motifs.csv")
    pc = prof.merge(mt[["motif", "name"]], on="motif")
    pc["stable"] = pc["motif"].map(lambda m: int(m) in stable)
    pc["n_trials"] = pc["motif"].map(mt.set_index("motif")["n_trials"])
    pc["n_flies"] = pc["motif"].map(mt.set_index("motif")["n_flies"])
    _save_csv(pc, out / "P_motif_profiles.csv")

    wu = motif_usage.window_usage(labels, K, trials)
    n_win = min(a.n_boot_ci, N_USAGE_WINDOW_BOOT)
    n_time = min(a.n_boot_ci, N_USAGE_TIME_BOOT)

    prim = motif_usage.onset_vs_before(wu, trials, stable_list, n_perm=a.n_perm, n_boot=a.n_boot_ci, seed=a.seed)
    prim = _annotate(prim, names, stable).sort_values("primary", ascending=False, kind="stable")
    _save_csv(prim.reset_index(drop=True), out / "P_primary_onset_vs_before.csv")
    byo = motif_usage.onset_vs_before(wu, trials, stable_list, by="odor", n_perm=a.n_perm, n_boot=a.n_boot_ci,
                                      seed=a.seed)
    _save_csv(_annotate(byo, names, stable), out / "P_onset_vs_before_by_odor.csv")
    _save_csv(_annotate(motif_usage.usage_by_window(wu, trials, K, n_boot=n_win, seed=a.seed), names, stable),
              out / "P_usage_by_window.csv")
    con = motif_usage.contrasts(wu, trials, K, n_perm=a.n_perm, n_boot=a.n_boot_ci, seed=a.seed)
    con = _annotate(con, names, stable)
    con["n_trials"] = con["n_trials_a"].fillna(0) + con["n_trials_b"].fillna(0)
    con["n_flies"] = con["n_flies_a"].fillna(0) + con["n_flies_b"].fillna(0)
    _save_csv(con, out / "P_usage_contrasts.csv")
    tcounts, ttests = motif_usage.transitions(labels, trials, K, n_perm=a.n_perm, seed=a.seed)
    tcounts = tcounts.merge(ttests[["state", "n_trials", "n_flies"]], on="state", how="left")
    tcounts = _annotate(_annotate(tcounts, names, stable, col="from_motif", prefix="from_"), names, stable,
                        col="to_motif", prefix="to_")
    _save_csv(tcounts, out / "P_transitions.csv")
    _save_csv(ttests, out / "P_transition_tests.csv")
    _save_csv(_annotate(motif_usage.usage_over_time(labels, trials, K, n_boot=n_time, seed=a.seed), names, stable),
              out / "P_usage_over_time.csv")

    nd = motif_usage.contrasts.__kwdefaults__.get("n_perm_mdd") if motif_usage.contrasts.__kwdefaults__ else None
    write_run_parameters(out, "analyze", dict(
        n_perm=a.n_perm, n_boot_ci=a.n_boot_ci, n_perm_mdd=nd, seed=a.seed, stable=stable_list,
        data_sha=st.params["data_sha"], n_boot_usage_by_window=n_win, n_boot_usage_over_time=n_time,
        min_flies=motif_usage.MIN_FLIES, min_trials=motif_usage.MIN_TRIALS,
        min_labelled_frac=motif_usage.MIN_LABELLED_FRAC))

    def f(x, fmt):
        return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)
    for _, r in prim[prim["primary"].astype(bool)].iterrows():
        print(f"[analyze] primary · {r['state']} · motif {int(r['motif'])} ({r['name']}): onset - before = "
              f"{f(r['diff'], '+.3f')} [{f(r['diff_lo'], '+.3f')}, {f(r['diff_hi'], '+.3f')}], "
              f"p = {f(r['p'], '.3g')}, Holm {f(r['p_holm'], '.3g')} "
              f"(n = {int(r['n_trials'])} trials, {int(r['n_flies'])} flies)")
    print("[analyze] done")


# ---------------------------------------------------------------------------------------------
# gallery
# ---------------------------------------------------------------------------------------------
def cmd_gallery(a) -> None:
    st = State(a)
    mp = st.out / "P_motifs.csv"
    if not mp.exists():
        raise SystemExit("[gallery] needs P_motifs.csv: run `analyze` first")
    mt = pd.read_csv(mp)
    runs = pd.read_parquet(st.data / "P_runs.parquet")
    runs_fit = runs[runs["trial_row"].isin(st.fit_rows)]
    cands = {int(m): motifs.exemplar_candidates(runs_fit, st.trials, int(m))
             for m in mt.loc[mt["stable"].astype(bool), "motif"]}
    tr = _load_traces(st.trials, ("per_eu", "abd_bend_rel"))
    sig = {s: np.asarray(tr[s]) for s in ("per_eu", "abd_bend_rel")}
    ex = motif_gallery.build_gallery(cands, st.trials, sig, mt, st.out / "gallery")
    _save_csv(ex.assign(n_trials=1, n_flies=1), st.out / "P_exemplars.csv")
    for _, r in mt.iterrows():
        m = int(r["motif"])
        if not bool(r["stable"]):
            print(f"[gallery] motif {m}: unstable, no exemplars cut")
            continue
        j = int((ex["motif"].eq(m) & ex["status"].eq("ok")).sum()) if len(ex) else 0
        print(f"[gallery] motif {m}: {j} of {motif_gallery.N_EXEMPLARS} exemplars")


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def cmd_plot(a) -> None:
    print("[plot] not implemented yet")


STAGES = {"build": cmd_build, "bootstrap": cmd_bootstrap, "controls": cmd_controls, "analyze": cmd_analyze,
          "gallery": cmd_gallery, "plot": cmd_plot}


def main(argv=None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workers", type=int, default=4)
    common.add_argument("--points", type=int, default=motifs.N_POINTS)
    common.add_argument("--n-boot", type=int, default=motifs.N_BOOT)
    common.add_argument("--n-perm", type=int, default=5000)
    common.add_argument("--n-boot-ci", type=int, default=2000)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--fresh", action="store_true", help="build: delete P's own outputs first")
    common.add_argument("--fallback-reason", default="")
    common.add_argument("--out-dir", default=str(OUT_DEFAULT))
    common.add_argument("--data-dir", default=str(DATA_DEFAULT))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in (*STAGES, "all"):
        sub.add_parser(name, parents=[common])
    a = ap.parse_args(argv)
    if a.cmd == "all":
        for name in ("build", "bootstrap", "controls", "analyze", "gallery", "plot"):
            a.cmd = name
            STAGES[name](a)
        a.cmd = "all"
    else:
        STAGES[a.cmd](a)


if __name__ == "__main__":
    main()
