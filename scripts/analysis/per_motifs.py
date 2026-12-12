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
# plot: figures P1-P10 (spec section 18)
# ---------------------------------------------------------------------------------------------
SET_STYLE = {"pre": dict(ls="--", marker="o"), "post": dict(ls="-", marker="s"), "pooled": dict(ls=":", marker="D")}
INPUT_LABELS = {"per_eu": "PER extension", "per_speed": "PER speed", "abd_bend_rel": "abdomen bend",
                "abd_dist": "abdomen tip distance", "tip_ap": "tip forward/back", "tip_dv": "tip up/down",
                "abd_speed": "abdomen speed"}
SET_SHORT = {"pre": "pre", "post": "post", "pooled": "pooled"}
_SET_OFFSET = {"pre": -0.24, "post": 0.0, "pooled": 0.24}
_STATE_TAG = {"odor10sp": "Odor10sP", "3oct_july": "3Oct July"}
CAP_PRE = ("Sensitivity three ways (pre = naive pre-test only; post = post-exposure test; "
           "pooled = both phases of the same flies, so its rows repeat flies of the other two Sensitivity panels).")
CAP_CONTRAST = ("Sensitivity three ways (pre: starved, after training vs unstarved, naive; post: post-exposure test; "
                "pooled: both phases of the same flies, so its rows repeat flies of the other two Sensitivity panels).")
CAP_BEFORE = "Odor10sP's 3 s before odor come after training (no pre-test)."
CAP_SHADE = "Shaded = odor on; the Sensitivity odor continues to 30 s, the Odor10sP odor ends at 10 s."
CAP_UNDER = "Underpowered = fewer than 8 flies or 20 trials: drawn grey, not tested."
_RC = {"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
       "legend.fontsize": 9, "text.color": None, "axes.labelcolor": None, "xtick.labelcolor": None,
       "ytick.labelcolor": None, "axes.edgecolor": None}


def _has_july(inp) -> bool:
    """True when a 3Oct July state is present in the plotted trials (it is absent from the real build)."""
    return bool((inp["trials"]["cohort"] == "3oct_july").any())


def _caps(*parts) -> str:
    return " ".join(p for p in parts if p)


# --- test dates: always from the data (fix 2026-12-12 r1), never typed into a caption ----------------------
_COHORT_TAG = {"odor10sp": "Odor10sP", "sensitivity": "Sensitivity", "3oct_july": "3Oct July"}
_SIDES = (("odor10sp", "starved"), ("sensitivity", "unstarved"))


def _test_days(trials: pd.DataFrame, cohort: str) -> set:
    d = trials.loc[trials["cohort"] == cohort, "date"]
    return set(pd.to_datetime(d, format="ISO8601").dt.strftime("%Y-%m-%d"))


def _fly_months(trials: pd.DataFrame, cohort: str) -> str:
    """``"16 flies in Nov, 30 in Dec"``: each fly counted once, by its first test date."""
    first = trials.loc[trials["cohort"] == cohort].groupby("fly_id")["date"].min()
    per = pd.to_datetime(first, format="ISO8601").dt.to_period("M").value_counts().sort_index()
    return ", ".join(f"{int(n)} {'flies ' if i == 0 else ''}in {p.strftime('%b')}" for i, (p, n) in enumerate(per.items()))


def _cap_dates(inp) -> str:
    """The date-confound caption, every number from the data.

    Test dates and flies per month come from the plotted trials (``cd.date_range_text``), shared test days from
    their dates, and the Sensitivity day-window count from the layer's ``coupling_day_window.csv``
    (``inp["day_window"]``); without that table the count is left out, never typed in.  Empty when either side
    of the starved-vs-unstarved comparison is absent.
    """
    t = inp["trials"]
    if not all((t["cohort"] == c).any() for c, _ in _SIDES):
        return ""
    sides = "; ".join(f"{who} flies are {_COHORT_TAG[c]}, tested {cd.date_range_text(t, c)} ({_fly_months(t, c)})"
                      for c, who in _SIDES)
    k = len(_test_days(t, "odor10sp") & _test_days(t, "sensitivity"))
    shared = "no test day is shared" if k == 0 else f"they share {k} test day{'s' if k > 1 else ''}"
    out = f"Date confound: {sides}; {shared}."
    dw = inp.get("day_window")
    if dw is not None:
        s = dw[dw["cohort"] == "sensitivity"]
        if len(s):
            out += (f" Sensitivity keeps the day window, {int(s['n_flies_in_window'].sum())} of "
                    f"{int(s['n_flies_all'].sum())} flies.")
    return out


def _cap_july(inp) -> str:
    """3Oct July beside the new-glue flies, with each side's test dates from the plotted trials."""
    t = inp["trials"]
    new = [c for c, _ in _SIDES if (t["cohort"] == c).any()]
    txt = (f"3Oct July is shown beside the {' and '.join(_COHORT_TAG[c] for c in new) or 'other'} flies: "
           f"3Oct July tested {cd.date_range_text(t, '3oct_july')}, old glue")
    if new:
        rng = [cd.test_date_range(t, c) for c in new]
        txt += f"; the others tested {min(a for a, _ in rng)} to {max(b for _, b in rng)}, new glue"
    return txt + "."


def _fit_flies_text(trials: pd.DataFrame) -> str:
    """``"Odor10sP (<first> to <last>) and Sensitivity (<first> to <last>)"`` over the fit trials."""
    fit = trials[trials["fit"].astype(bool)] if "fit" in trials else trials
    return " and ".join(f"{_COHORT_TAG.get(c, c)} ({cd.date_range_text(fit, c)})"
                        for c in FIT_COHORTS if (fit["cohort"] == c).any())


def _group_color(state: str) -> str:
    """The one place that maps a state label to a ``fig_style.GROUP`` colour."""
    from per_analysis import fig_style
    for c, spec in cd.COHORTS.items():
        if spec.label == state and c in fig_style.GROUP:
            return fig_style.GROUP[c]
    if state in cd.SENSITIVITY_SET_LABELS.values():
        return fig_style.GROUP["sensitivity"]
    raise KeyError(f"no group colour for state {state!r}")


def _set_of(label: str):
    for k, v in cd.SENSITIVITY_SET_LABELS.items():
        if v == label:
            return k
    return None


def load_plot_inputs(out_dir: Path, data_dir: Path) -> dict:
    """Every P CSV keyed by its stem, plus ``trials``, ``labels``, ``ref`` (embedding, cluster) and ``day_window``
    (the layer's ``coupling_day_window.csv``, read only; None when the data dir has none)."""
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    inp: dict = {}
    for name in CSV_NAMES:
        p = out_dir / name
        if p.exists():
            inp[Path(name).stem] = pd.read_csv(p)
    dw = data_dir / "coupling_day_window.csv"
    inp["day_window"] = pd.read_csv(dw) if dw.exists() else None
    inp["trials"] = pd.read_parquet(data_dir / "P_trials.parquet").reset_index(drop=True)
    with np.load(data_dir / "P_labels.npz", allow_pickle=False) as z:
        inp["labels"] = z["labels"]
    with np.load(data_dir / "P_ref.npz", allow_pickle=False) as z:
        inp["ref"] = {"embedding": z["embedding"], "cluster": z["cluster"]}
    return inp


def _ink(fig):
    from matplotlib.colors import to_hex
    from matplotlib.text import Text
    from per_analysis import fig_style
    ok = {to_hex(c) for c in (fig_style.TEXT, fig_style.TEXT2, "white")}
    for ax in fig.axes:
        ax.tick_params(labelcolor=fig_style.TEXT, labelsize=fig_style.FONT_MIN)
    for t in fig.findobj(Text):
        if t.get_text().strip() and to_hex(t.get_color()) not in ok:
            t.set_color(fig_style.TEXT)
        if t.get_text().strip() and t.get_fontsize() < fig_style.FONT_MIN:
            t.set_fontsize(fig_style.FONT_MIN)
    return fig


def _fig(width, height, title, subtitle, caption=None, *, top=0.84, bottom=0.12, **kw):
    import matplotlib.pyplot as plt
    from per_analysis import fig_style
    fig = plt.figure(figsize=(width, height), **kw)
    fig_style.figure_header(fig, title, subtitle)
    if caption:
        import textwrap
        fig.text(0.01, 0.005, "\n".join(textwrap.wrap(caption, int(width * 11))), ha="left", va="bottom",
                 fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)
    fig._p_top, fig._p_bottom = top, bottom
    return fig


def _rc():
    import matplotlib.pyplot as plt
    from per_analysis import fig_style
    d = dict(_RC)
    for k in d:
        if d[k] is None:
            d[k] = fig_style.TEXT
    return plt.rc_context(d)


def _figure(fn):
    """Build the figure under the P rc settings and ink it."""
    import functools

    @functools.wraps(fn)
    def wrap(inp):
        with _rc():
            return _ink(fn(inp))
    return wrap


def _n(trials, mask=None):
    from per_analysis import fig_style
    t = trials if mask is None else trials[mask]
    return fig_style.n_text(int(len(t)), int(t["fly_id"].nunique()))


def _state_list(inp) -> list[dict]:
    trials = inp["trials"]
    out = []
    for st, mask in motif_usage.states(trials):
        m = np.asarray(mask, dtype=bool)
        out.append(dict(st=st, label=st.label, mask=m, n_trials=int(m.sum()),
                        n_flies=int(trials.loc[m, "fly_id"].nunique())))
    return out


def _state_title(s) -> str:
    from per_analysis import fig_style
    return f"{s['label']} · {fig_style.n_text(s['n_trials'], s['n_flies'])}"


def _motif_labels(mt: pd.DataFrame, width: int = 30) -> dict:
    import textwrap
    out = {}
    for _, r in mt.iterrows():
        nm = f"{int(r['motif'])} · {r['name']}" + ("" if bool(r["stable"]) else " (unstable)")
        out[int(r["motif"])] = "\n".join(textwrap.wrap(nm, width))
    return out


def _odor_shading(ax, odor_s, *, label=True, sens=False):
    from per_analysis import fig_style
    fig_style.shade_odor(ax, 10.0 if sens else odor_s, label=label)
    if sens:
        ax.axvspan(10.0, odor_s, color=fig_style.ODOR_SHADE, alpha=0.45, lw=0, zorder=0)
        if label:
            ax.text(10.3, 0.90, "Sensitivity odor continues to 30 s", transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)


# --- P1 -------------------------------------------------------------------------------------
@_figure
def fig_p1(inp):
    from matplotlib.colors import ListedColormap, LogNorm
    from scipy.spatial import ConvexHull
    from scipy.spatial.qhull import QhullError  # noqa: F401  (scipy 1.12 location)
    import matplotlib.pyplot as plt
    from per_analysis import fig_style
    emb, cl = np.asarray(inp["ref"]["embedding"]), np.asarray(inp["ref"]["cluster"])
    mt = inp["P_motifs"]
    K, S = len(mt), int(mt["stable"].astype(bool).sum())
    sc = inp["P_scan"].iloc[0]
    n_txt = fig_style.n_text(int(sc["n_trials"]), int(sc["n_flies"]))
    fig = _fig(11.5, 8.6, f"Without labels, the frames fall into {K} recurring proboscis + abdomen patterns ({S} stable)",
               f"UMAP of {len(emb)} frames drawn fly-balanced from the {_fit_flies_text(inp['trials'])} flies; {n_txt}. "
               "Outline = the 80 % of a motif's points nearest its median point; dashed grey = unstable "
               "(bootstrap Jaccard < 0.75). Density is log-scaled.",
               "Axes are arbitrary UMAP units; motif numbers match P_motifs.csv.")
    gs = fig.add_gridspec(1, 2, width_ratios=[40, 1], left=0.07, right=0.95, top=fig._p_top, bottom=fig._p_bottom,
                          wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1], label="<colorbar>")
    cmap = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.0, 0.4, 256)))
    H, xe, ye = np.histogram2d(emb[:, 0], emb[:, 1], bins=120)
    mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(H, 0).T, cmap=cmap, norm=LogNorm(vmin=1, vmax=max(H.max(), 2)))
    fig.colorbar(mesh, cax=cax, label="frames per bin")
    for _, r in mt.iterrows():
        k, stable = int(r["motif"]), bool(r["stable"])
        pts = emb[cl == k]
        if len(pts) < 3:
            continue
        med = np.median(pts, axis=0)
        near = pts[np.argsort(((pts - med) ** 2).sum(1))[: max(3, int(0.8 * len(pts)))]]
        try:
            h = ConvexHull(near)
            v = np.append(h.vertices, h.vertices[0])
            ax.plot(near[v, 0], near[v, 1], color=fig_style.TEXT if stable else fig_style.NULL,
                    ls="-" if stable else "--", lw=1.4)
        except Exception:
            pass
        xm = float(np.mean(ax.get_xlim()))
        ax.text(med[0], med[1], f"{k} · {r['name']}" + ("" if stable else " (unstable)"),
                ha="right" if med[0] > xm + 0.25 * (xm - ax.get_xlim()[0]) else "center",
                va="center", fontsize=fig_style.FONT_MIN, color=fig_style.TEXT,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_xlabel("UMAP 1 (arbitrary units)")
    ax.set_ylabel("UMAP 2 (arbitrary units)")
    fig_style.style_axes(ax)
    fig.canvas.draw()                                        # keep every label inside the axes (shift, never clip)
    box = ax.get_window_extent()
    inv = ax.transData.inverted()
    for t in [t for t in ax.texts if " · " in t.get_text()]:
        bb = t.get_window_extent()
        dx = max(0.0, box.x0 + 2 - bb.x0) - max(0.0, bb.x1 - (box.x1 - 2))
        if dx:
            x0, y0 = t.get_position()
            px = ax.transData.transform((x0, y0))
            t.set_position(tuple(inv.transform((px[0] + dx, px[1]))))
    return fig


# --- P2 -------------------------------------------------------------------------------------
@_figure
def fig_p2(inp):
    import textwrap
    from per_analysis import fig_style
    mt, prof = inp["P_motifs"], inp["P_motif_profiles"]
    K = len(mt)
    nc = min(5, K)
    nr = int(np.ceil(K / nc))
    t = inp["trials"]
    n_txt = _n(t, t["fit"].to_numpy())
    fig = _fig(3.1 * nc + 1.2, 2.6 * nr + 3.4, "What each motif looks like: the median frame, in robust z-scores of the seven inputs",
               f"Bars = median robust z of each input over the motif's frames; whiskers = 25-75 % of frames; z = 0 is a "
               f"typical frame (clipped at ±{motifs.CLIP_Z:g}). Fitted flies: {n_txt}. "
               "'(unstable)' = median bootstrap Jaccard < 0.75; motif numbers match P_motifs.csv.", None, top=0.86, bottom=0.07)
    gs = fig.add_gridspec(nr, nc, left=0.13, right=0.98, top=1 - 2.1 / (2.6 * nr + 3.4), bottom=fig._p_bottom + 0.03,
                          hspace=0.9, wspace=0.12)
    axes = [[fig.add_subplot(gs[i, j]) for j in range(nc)] for i in range(nr)]
    sharex = axes[0][0]
    ys = np.arange(len(motifs.INPUTS))
    for idx in range(nr * nc):
        ax = axes[idx // nc][idx % nc]
        if idx >= K:
            ax.set_visible(False)
            continue
        ax.sharex(sharex)
        r = mt.iloc[idx]
        p = prof[prof["motif"] == int(r["motif"])].set_index("signal").reindex(list(motifs.INPUTS))
        med = p["median_z"].to_numpy(float)
        lo, hi = p["q25_z"].to_numpy(float), p["q75_z"].to_numpy(float)
        ax.barh(ys, med, color=fig_style.TEXT2, height=0.62)
        ax.errorbar(med, ys, xerr=[np.clip(med - lo, 0, None), np.clip(hi - med, 0, None)], fmt="none",
                    ecolor=fig_style.TEXT, elinewidth=1.0, capsize=2)
        ax.axvline(0, color=fig_style.TEXT, lw=0.8)
        ax.set_xlim(-motifs.CLIP_Z, motifs.CLIP_Z)
        ax.set_ylim(len(ys) - 0.4, -0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([INPUT_LABELS[s] for s in motifs.INPUTS] if idx % nc == 0 else [])
        if idx % nc != 0:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("robust z (0 = typical frame)")
        stable = bool(r["stable"])
        label = f"{int(r['motif'])} · {r['name']}" + ("" if stable else " (unstable)")
        ax.text(0.0, 1.06, "\n".join(textwrap.wrap(label, 30)), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=fig_style.FONT_MIN, color=fig_style.TEXT if stable else fig_style.TEXT2)
        fig_style.style_axes(ax)
    return fig


# --- P3 -------------------------------------------------------------------------------------
def _p3_rows(trials: pd.DataFrame, lab: np.ndarray, s: dict) -> np.ndarray:
    E = motifs.EDGE_FRAMES
    idx = np.flatnonzero(s["mask"])
    if not len(idx):
        return idx
    share = pd.Series((lab[idx][:, E:-E] >= 0).mean(axis=1), index=idx)
    fly = trials["fly_id"].to_numpy()[idx]
    per_fly = pd.DataFrame({"fly": fly, "share": share.to_numpy()}).groupby("fly")["share"].mean()
    order = sorted(per_fly.index, key=lambda f: (-per_fly[f], f))[:8]
    rows = []
    pooled = s["st"].sensitivity_set == "pooled"
    for f in order:
        r = idx[fly == f]
        key = pd.DataFrame({"i": r, "pos": trials["trial_pos"].to_numpy()[r], "key": trials["trial_key"].to_numpy()[r],
                            "pre": trials["phase"].to_numpy()[r] == "pretest"})
        if pooled and key["pre"].any() and (~key["pre"]).any():
            a = key[key["pre"]].sort_values(["pos", "key"]).iloc[0]["i"]
            b = key[~key["pre"]].sort_values(["pos", "key"]).iloc[0]["i"]
            rows += [a, b]
        else:
            rows += list(key.sort_values(["pos", "key"]).iloc[:2]["i"])
    return np.asarray(rows, dtype=int)


@_figure
def fig_p3(inp):
    from matplotlib.colors import ListedColormap, to_rgba
    from per_analysis import fig_style
    trials, lab, mt = inp["trials"], inp["labels"], inp["P_motifs"]
    sl = [s for s in _state_list(inp) if s["st"].cohort in ("odor10sp", "sensitivity")]
    mids = mt["motif"].astype(int).tolist()                  # one band per motif, never a family
    mlab = _motif_labels(mt, 24)
    NR, GAP = 16, 3.0
    H = len(mids) * (NR + GAP)
    fig = _fig(15, 4.6 + 2 * 0.042 * H, "Which pattern is on, trial by trial: the seconds around odor onset in four states",
               "Each band is one motif; a dark frame carries that motif, white = another motif or unlabelled. "
               "Rows are 8 flies (highest labelled share) × 2 trials per panel; dashed lines = odor on and off; "
               f"all flies unflagged, no light trials; n of the whole state in each panel title. {_n(trials)} in P.",
               _caps(CAP_PRE, CAP_BEFORE, CAP_SHADE), top=0.89, bottom=0.07)
    axes = fig.subplots(2, 2, sharex=True, sharey=True, gridspec_kw=dict(top=fig._p_top, bottom=fig._p_bottom,
                                                                         hspace=0.2, wspace=0.12, left=0.14))
    cmap = ListedColormap([to_rgba("white", 0.0), fig_style.TEXT])
    T = cd.T
    dt = 1.0 / cd.FPS
    ext = (T[0] - dt / 2, T[-1] + dt / 2)
    E = motifs.EDGE_FRAMES
    for ax, s in zip(axes.ravel(), sl):
        rows = _p3_rows(trials, lab, s)
        nfl = len(set(trials["fly_id"].to_numpy()[rows])) if len(rows) else 0
        ax.set_title(f"{s['label']}\n{fig_style.n_text(s['n_trials'], s['n_flies'])} · {len(rows)} trials of {nfl} flies shown",
                     loc="left", fontsize=10)
        odor_s = float(cd.COHORTS[s["st"].cohort].odor_s)
        _odor_shading(ax, odor_s, label=False, sens=s["st"].cohort == "sensitivity")
        centers = []
        for fi, m in enumerate(mids):
            M = np.zeros((NR, cd.N_FRAMES), float)
            if len(rows):
                M[: len(rows)] = lab[rows] == m
            y0 = fi * (NR + GAP)
            ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                      extent=(ext[0], ext[1], y0 + NR, y0), zorder=2)
            centers.append(y0 + NR / 2)
        for x in (0.0, odor_s):
            ax.axvline(x, color=fig_style.NULL, ls="--", lw=1.0, zorder=3)
        ax.set_xlim(T[E], T[-E - 1])
        ax.set_ylim(H - GAP, 0)
        ax.set_yticks(centers)
        ax.set_yticklabels([mlab[m] for m in mids], fontsize=fig_style.FONT_MIN)
        ax.set_xlabel("time from odor onset (s)")
        fig_style.style_axes(ax)
        ax.yaxis.grid(False)
    for ax in axes.ravel()[len(sl):]:
        ax.set_visible(False)
    return fig


# --- P4 -------------------------------------------------------------------------------------
def _line_kw(state: str):
    k = _set_of(state)
    return SET_STYLE[k] if k else dict(ls="-", marker=None)


def _short_state(state: str) -> str:
    k = _set_of(state)
    if k:
        return SET_SHORT[k]
    for c, v in cd.COHORTS.items():
        if v.label == state:
            return _STATE_TAG.get(c, c)
    return state


@_figure
def fig_p4(inp):
    from matplotlib.lines import Line2D
    from per_analysis import fig_style
    mt, ou = inp["P_motifs"], inp["P_usage_over_time"]
    sl = _state_list(inp)
    K = len(mt)
    nc = min(4, K)
    nr = int(np.ceil(K / nc))
    fig = _fig(4.0 * nc + 1.5, 2.9 * nr + 3.6, "When does each motif switch on? Usage across the trial, by state",
               "Share of valid frames in the motif per 0.25 s bin, pooled over all trials of the state (never a mean of fly means); "
               "band = 95 % hierarchical bootstrap over flies (none for the pooled set); grey = underpowered (< 8 flies or < 20 trials). "
               f"n per state in the legend. {_n(inp['trials'])} in P.",
               _caps(CAP_PRE, CAP_BEFORE, CAP_SHADE),
               top=0.85, bottom=0.27)
    axes = fig.subplots(nr, nc, sharex=True, sharey=True, squeeze=False,
                        gridspec_kw=dict(top=fig._p_top, bottom=fig._p_bottom, hspace=0.5, wspace=0.3,
                                         left=0.07, right=0.95))
    under = {s["label"]: motif_usage.floor_status(s["n_flies"], s["n_trials"]) != "ok" for s in sl}
    ymax = float(np.nanmax(ou["hi"].fillna(ou["usage"]))) if len(ou) else 1.0
    for idx, ax in enumerate(axes.ravel()):
        if idx >= K:
            ax.set_visible(False)
            continue
        r = mt.iloc[idx]
        m = int(r["motif"])
        stable = bool(r["stable"])
        ax.set_title(f"{m} · {r['name']}" + ("" if stable else " (unstable)"), loc="left", fontsize=10,
                     color=fig_style.TEXT if stable else fig_style.TEXT2)
        ends = []
        _odor_shading(ax, 30.0, label=idx == 0, sens=False)
        ax.axvspan(10.0, 30.0, color=fig_style.ODOR_SHADE, alpha=0.45, lw=0, zorder=0)
        for s in sl:
            d = ou[(ou["state"] == s["label"]) & (ou["motif"] == m)].sort_values("t_s")
            if d.empty:
                continue
            col = fig_style.NULL if under[s["label"]] else _group_color(s["label"])
            kw = _line_kw(s["label"])
            ax.plot(d["t_s"], d["usage"], color=col, lw=1.4, ls=kw["ls"], marker=kw["marker"], markevery=24, ms=4)
            if _set_of(s["label"]) != "pooled" and not under[s["label"]] and d["lo"].notna().any():
                ax.fill_between(d["t_s"], d["lo"], d["hi"], color=col, alpha=0.15, lw=0)
            ends.append((float(d["usage"].iloc[-1]), _short_state(s["label"]), float(d["t_s"].iloc[-1])))
        gap = 0.085 * min(1.0, ymax * 1.08)
        last_y = -9.0
        for y, nm_, tx in sorted(ends):                      # direct labels at the right end, nudged apart
            yy = max(y, last_y + gap)
            ax.text(tx + 0.3, yy, nm_, fontsize=fig_style.FONT_MIN, color=fig_style.TEXT, va="center", ha="left",
                    clip_on=False)
            last_y = yy
        ax.axhline(0, color=fig_style.NULL, lw=0.8)
        ax.set_xlim(-7.75, 32.75)
        ax.set_ylim(-0.02, min(1.0, ymax * 1.08))
        ax.set_xlabel("time from odor onset (s)")
        if idx % nc == 0:
            ax.set_ylabel("share of frames in this motif")
        fig_style.style_axes(ax)
    handles, labels = [], []
    for s in sl:
        kw = _line_kw(s["label"])
        col = fig_style.NULL if under[s["label"]] else _group_color(s["label"])
        handles.append(Line2D([0], [0], color=col, lw=1.6, ls=kw["ls"], marker=kw["marker"], ms=5))
        labels.append(f"{_state_title(s)}" + (" · underpowered" if under[s["label"]] else ""))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=2, frameon=False,
               fontsize=fig_style.FONT_MIN)
    return fig


# --- effect rows (P5, P8, P9, P10) ------------------------------------------------------------
def _is_under(status) -> bool:
    return isinstance(status, str) and status.startswith("underpowered")


def _effect(ax, y, row, *, marker="o", color=None, ms=5, hollow=False):
    """One effect: diff with its interval, or a hollow grey marker when underpowered. Returns tested?"""
    from per_analysis import fig_style
    if row is None or not np.isfinite(row["diff"]):
        return None
    if _is_under(row["status"]):
        ax.plot([row["diff"]], [y], marker=marker, ms=ms, mfc="none", mec=fig_style.NULL, ls="none")
        return False
    col = color or fig_style.TEXT
    if np.isfinite(row["diff_lo"]):
        ax.plot([row["diff_lo"], row["diff_hi"]], [y, y], color=col, lw=1.3, solid_capstyle="butt")
    if hollow:
        ax.plot([row["diff"]], [y], marker=marker, ms=ms, mfc="white", mec=col, ls="none")
    else:
        ax.plot([row["diff"]], [y], marker=marker, ms=ms, color=col, ls="none")
    return True


def _xlim_from(frames, cols=("diff", "diff_lo", "diff_hi"), pad_right=1.0):
    v = np.concatenate([np.asarray(f[c], float) for f in frames for c in cols if c in f]) if frames else np.array([0.0])
    v = v[np.isfinite(v)]
    m = max(float(np.abs(v).max()) if len(v) else 0.1, 0.05) * 1.1
    return -m, m * (1 + pad_right)


def _fmt_p(p):
    return "n/a" if not np.isfinite(p) else f"{p:.2g}"


# --- P5 -------------------------------------------------------------------------------------
@_figure
def fig_p5(inp):
    from matplotlib.lines import Line2D
    from per_analysis import fig_style
    prim, mt = inp["P_primary_onset_vs_before"], inp["P_motifs"]
    sl = _state_list(inp)
    july_on = _has_july(inp)
    stable_ids = [int(m) for m in mt.loc[mt["stable"].astype(bool), "motif"]]
    lab = _motif_labels(mt, 34)
    S = max(len(stable_ids), 1)
    hr = [S + 1.6] * len(sl)
    fig = _fig(15, 2.6 + 0.36 * sum(hr), "Primary: which stable motifs rise or fall in the first 3 s of odor, within fly?",
               "Change in the share of valid frames in the motif, first 3 s of odor minus the 3 s before (pooled trials); bars = 95 % hierarchical bootstrap "
               f"over flies; p = fly-level sign flip. Holm within two families: starved (Odor10sP, {S} rows) and unstarved (the three Sensitivity sets, 3 × {S} rows, one Holm)"
               + ("; 3Oct July exploratory" if july_on else "") + ". n of the test (trials with valid frames in both windows) in each panel title.",
               _caps(CAP_PRE, CAP_BEFORE, _cap_july(inp) if july_on else "", CAP_UNDER), top=0.86, bottom=0.07)
    gs = fig.add_gridspec(len(sl), 1, height_ratios=hr, left=0.27, right=0.66, top=fig._p_top, bottom=fig._p_bottom + 0.04,
                          hspace=0.75)
    xlim = _xlim_from([prim], pad_right=0.0)
    axes, first = [], None
    for i, s in enumerate(sl):
        ax = fig.add_subplot(gs[i, 0], sharex=first)
        first = first or ax
        axes.append(ax)
        july = s["st"].cohort == "3oct_july"
        d = prim[prim["state"] == s["label"]].set_index("motif")
        ns = sorted({(int(a), int(b)) for a, b in zip(d["n_trials"], d["n_flies"])})
        n_title = fig_style.n_text(*ns[0]) if len(ns) == 1 else "n differs by motif (printed per row)"
        if not ns:
            n_title = fig_style.n_text(s["n_trials"], s["n_flies"])
        ax.set_title(f"{s['label']} · {n_title}" + (" · exploratory" if july else ""), loc="left", fontsize=10, pad=15)
        ax.axvline(0, color=fig_style.TEXT, lw=0.9)
        ax.text(0, 1.0, "no change", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)
        if not stable_ids:
            ax.text(0.5, 0.5, "no stable motif", transform=ax.transAxes, ha="center", fontsize=10)
        for j, m in enumerate(stable_ids):
            r = d.loc[m] if m in d.index else None
            tested = _effect(ax, j, r)
            if tested is None:
                continue
            if tested:
                txt = f"p = {_fmt_p(r['p'])}, Holm {_fmt_p(r['p_holm'])}" if not july else f"p = {_fmt_p(r['p'])} (exploratory)"
                if len(ns) > 1:
                    txt += f" · {int(r['n_trials'])} trials, {int(r['n_flies'])} flies"
                ax.text(1.02, j, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=fig_style.FONT_MIN,
                        color=fig_style.TEXT)
            else:
                ax.text(1.02, j, r["status"], transform=ax.get_yaxis_transform(), va="center",
                        fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)
        ax.set_ylim(S - 0.4, -0.6)
        ax.set_yticks(range(len(stable_ids)))
        ax.set_yticklabels([lab[m] for m in stable_ids])
        ax.set_xlim(*xlim)
        ax.set_xlabel("change in share of frames, first 3 s of odor − 3 s before")
        fig_style.style_axes(ax)
    idx = [i for i, s in enumerate(sl) if s["st"].sensitivity_set]
    if idx:
        top = axes[idx[0]].get_position().y1
        bot = axes[idx[-1]].get_position().y0
        x = 0.905
        fig.add_artist(Line2D([x, x], [bot, top], transform=fig.transFigure, color=fig_style.TEXT, lw=1.2))
        fig.text(x + 0.008, (top + bot) / 2, "unstarved: one Holm across the three sets", rotation=90, va="center",
                 ha="left", fontsize=10, color=fig_style.TEXT)
    return fig


# --- P6 -------------------------------------------------------------------------------------
@_figure
def fig_p6(inp):
    from per_analysis import fig_style
    mt, bj, br = inp["P_motifs"], inp["P_bootstrap_jaccard"], inp["P_bootstrap_refits"]
    sh, ho, pl, sc = inp["P_shuffle_control"], inp["P_heldout_usage"], inp["P_planted_check"], inp["P_scan"]
    st = inp["P_stability"].iloc[0]
    K = len(mt)
    fig = _fig(16, 10.5, "Are the motifs real? Refits, held-out flies, shuffled controls, planted motifs and parameters",
               "Each panel is one check; stable = median bootstrap Jaccard ≥ 0.75. Refits resample flies (hierarchical); the shuffle control cuts every "
               "trace into 250 ms chunks and shuffles them. "
               f"Evaluated on {fig_style.n_text(int(st['n_trials']), int(st['n_flies']))}; per-panel n in the axis labels and CSVs.",
               "Held-out flies: 20 % of the fitted flies kept out of the 80 % refit. Planted-motif test: synthetic data with known motifs; "
               "acceptance ARI ≥ 0.8 applies to the planted variant only; the chunk-shuffled variant is a control for temporal structure, read by its run length.",
               top=0.85, bottom=0.125)
    gs = fig.add_gridspec(2, 3, top=fig._p_top, bottom=fig._p_bottom, left=0.07, right=0.95, hspace=0.55, wspace=0.28)
    # 1 Jaccard per motif
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(0)
    stable = {int(r["motif"]): bool(r["stable"]) for _, r in mt.iterrows()}
    for m in range(K):
        v = bj.loc[bj["motif"] == m, "jaccard"].to_numpy(float)
        col = fig_style.TEXT if stable.get(m, False) else fig_style.NULL
        ax.plot(m + rng.uniform(-0.18, 0.18, len(v)), v, "o", ms=3.5, color=col, alpha=0.8)
        if len(v):
            ax.plot([m - 0.3, m + 0.3], [np.median(v)] * 2, color=col, lw=2)
    ax.axhline(motifs.STABLE_JACCARD, color=fig_style.TEXT2, ls="--", lw=1)
    ax.text(K - 0.5, motifs.STABLE_JACCARD + 0.015, f"stable ≥ {motifs.STABLE_JACCARD:g}", ha="right", va="bottom",
            fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(K))
    ax.set_xlabel("motif (grey = unstable)")
    ax.set_ylabel("Jaccard with the reference motif, per refit")
    ax.set_title("Bootstrap stability", loc="left", fontsize=10)
    fig_style.style_axes(ax)
    # 2 refit counts
    ax = fig.add_subplot(gs[0, 1])
    nm = br["n_motifs"].to_numpy(int)
    bins = np.arange(min(nm.min(), K) - 0.5, max(nm.max(), K) + 1.5)
    ax.hist(nm, bins=bins, color=fig_style.TEXT2)
    ax.axvline(K, color=fig_style.TEXT, lw=1.5)
    ax.text(K, 1.0, f"reference K = {K}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=fig_style.FONT_MIN, color=fig_style.TEXT)
    ax.set_xlabel("motifs found in a refit")
    ax.set_ylabel("number of refits")
    ax.set_title("Number of motifs per refit", loc="left", fontsize=10, pad=14)
    fig_style.style_axes(ax)
    # 3 real vs shuffled
    sub = gs[0, 2].subgridspec(1, 3, wspace=0.65)
    metrics = (("median_run_s", "median run (s)"), ("persistence", "persistence (share of frames that continue the motif)"),
               ("median_jaccard", "median Jaccard"))
    for i, (col, name) in enumerate(metrics):
        a3 = fig.add_subplot(sub[0, i])
        vals = [float(sh.loc[sh["variant"] == v, col].iloc[0]) for v in ("real", "chunk-shuffled")]
        a3.bar([0, 1], vals, color=[fig_style.TEXT2, fig_style.NULL], width=0.7)
        for x, v in enumerate(vals):
            a3.text(x, v, f"{v:.2f}" if np.isfinite(v) else "n/a", ha="center", va="bottom", fontsize=fig_style.FONT_MIN,
                    color=fig_style.TEXT)
        a3.set_xticks([0, 1])
        nref = {v: int(sh.loc[sh["variant"] == v, "n_refits"].iloc[0]) for v in ("real", "chunk-shuffled")}
        a3.set_xticklabels([f"real\n{nref['real']}\nrefits", f"shuffled\n{nref['chunk-shuffled']}\nrefits"],
                           fontsize=fig_style.FONT_MIN)
        a3.set_xlabel("\n".join(__import__("textwrap").wrap(name, 16)))
        a3.set_ylim(0, max(max(v for v in vals if np.isfinite(v)), 1e-3) * 1.2)
        if i == 0:
            a3.set_title("Real vs shuffled", loc="left", fontsize=10, pad=14)
        fig_style.style_axes(a3)
    # 4 held-out
    ax = fig.add_subplot(gs[1, 0])
    ax.plot([0, 1], [0, 1], color=fig_style.NULL, ls="--", lw=1)
    ax.errorbar(ho["usage_ref_heldout"], ho["usage_80_heldout"],
                xerr=[ho["usage_ref_heldout"] - ho["usage_ref_heldout_lo"], ho["usage_ref_heldout_hi"] - ho["usage_ref_heldout"]],
                yerr=[ho["usage_80_heldout"] - ho["usage_80_heldout_lo"], ho["usage_80_heldout_hi"] - ho["usage_80_heldout"]],
                fmt="o", color=fig_style.TEXT, ms=4, elinewidth=1)
    for _, r in ho.iterrows():
        ax.text(r["usage_ref_heldout"], r["usage_80_heldout"], f" {int(r['motif'])}", fontsize=fig_style.FONT_MIN,
                color=fig_style.TEXT)
    t0 = ho.iloc[0]
    ax.text(0.03, 0.97, f"TVD reference vs 80 % refit = {t0['tvd_ref_vs_80']:.3f}\nTVD held-out vs train = {t0['tvd_heldout_vs_train']:.3f}",
            transform=ax.transAxes, va="top", fontsize=fig_style.FONT_MIN, color=fig_style.TEXT)
    matched = ho[ho["m80_partner"] >= 0]
    n80 = int(inp["P_run_parameters"].set_index("parameter")["value"].get("n_80", len(matched))) if {"parameter", "value"} <= set(inp["P_run_parameters"].columns) else len(matched)
    note = (f"80 % refit found {n80} motifs; only {len(matched)} of {len(ho)} reference motifs matched "
            f"(Jaccard {', '.join(f'{v:.3f}' for v in matched['jaccard_ref_vs_80'])}); the rest are unmatched and not drawn.")
    ax.text(0.03, 0.80, "\n".join(__import__("textwrap").wrap(note, 44)), transform=ax.transAxes, va="top",
            fontsize=fig_style.FONT_MIN, color=fig_style.TEXT)
    ax.text(0.97, 0.03, "identity line", transform=ax.transAxes, ha="right", fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)
    ax.set_xlabel(f"usage by the reference fit, held-out flies ({fig_style.n_text(int(t0['n_trials_heldout']), int(t0['n_flies_heldout']))})")
    ax.set_ylabel("usage by the 80 % refit, same flies")
    ax.set_title("Held-out flies", loc="left", fontsize=10)
    fig_style.style_axes(ax)
    # 5 planted: the acceptance line is the planted variant's check only. The chunk-shuffled variant keeps the
    # postures, so its ARI stays high; it is scored on far fewer frames (frames near a planted-state change are
    # skipped) and its collapse shows in run length, so every tick carries frames scored and median run.
    ax = fig.add_subplot(gs[1, 1])
    pl = pl.reset_index(drop=True)
    is_sh = pl["variant"].astype(str).str.contains("shuffled").to_numpy()
    ax.bar(range(len(pl)), pl["ari"], color=fig_style.TEXT2, width=0.5)
    ax.set_xlim(-0.5, max(len(pl), 2) - 0.5)
    for i in np.flatnonzero(~is_sh)[:1]:
        ax.plot([i - 0.4, i + 0.62], [0.8, 0.8], color=fig_style.TEXT, ls="--", lw=1)
        # in the white gap right of the planted bar, just above the line: never on a bar, never past the frame
        ax.text(i + 0.5, 0.82, "acceptance\nARI ≥ 0.8\n(planted only)", ha="center", va="bottom",
                fontsize=fig_style.FONT_MIN, color=fig_style.TEXT)
    for i, v in enumerate(pl["ari"]):
        ax.text(i, v / 2, f"{v:.2f}", ha="center", color="white", fontsize=fig_style.FONT_MIN)
    ax.set_xticks(range(len(pl)))
    ax.set_xticklabels([f"{str(r['variant']).replace('planted, ', '')}\n{int(r['n_frames_scored'])} frames scored\n"
                        f"median run {float(r['median_run_s']):.2f} s" for _, r in pl.iterrows()],
                       fontsize=fig_style.FONT_MIN)
    if is_sh.any() and (~is_sh).any():
        p0, p1 = pl[~is_sh].iloc[0], pl[is_sh].iloc[0]
        note = (f"Shuffling keeps the postures, so ARI stays high ({float(p1['ari']):.2f}), but it is scored on only "
                f"{int(p1['n_frames_scored'])} frames vs {int(p0['n_frames_scored'])} (frames near a planted-state change "
                f"are skipped). The collapse shows in run length: median run "
                f"{float(p0['median_run_s']):.2f} s → {float(p1['median_run_s']):.2f} s.")
        ax.text(0.03, 0.97, "\n".join(__import__("textwrap").wrap(note, 58)), transform=ax.transAxes, ha="left",
                va="top", fontsize=fig_style.FONT_MIN, color=fig_style.TEXT)
    ax.set_xlabel(f"planted-motif variant ({fig_style.n_text(int(pl['n_trials'].iloc[0]), int(pl['n_flies'].iloc[0]))}, synthetic)")
    ax.set_ylabel("adjusted Rand index vs the planted motifs")
    ax.set_ylim(0, 1.75)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("Planted motifs", loc="left", fontsize=10)
    fig_style.style_axes(ax)
    # 6 scan
    ax = fig.add_subplot(gs[1, 2])
    fr, ms_ = sorted(sc["min_cluster_frac"].unique()), sorted(sc["min_samples"].unique())
    A = np.full((len(ms_), len(fr)), np.nan)
    for _, r in sc.iterrows():
        A[ms_.index(r["min_samples"]), fr.index(r["min_cluster_frac"])] = r["ari_vs_reference"]
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for _, r in sc.iterrows():
        i, j = ms_.index(r["min_samples"]), fr.index(r["min_cluster_frac"])
        v = r["ari_vs_reference"]
        ax.text(j, i, f"{int(r['n_motifs'])} motifs\nARI {v:.2f}", ha="center", va="center", fontsize=fig_style.FONT_MIN,
                color="white" if np.isfinite(v) and v > 0.6 else fig_style.TEXT)
        if bool(r["is_reference"]):
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=fig_style.TEXT, lw=2.5))
    ax.set_xticks(range(len(fr)))
    ax.set_xticklabels([f"{v:g}" for v in fr])
    ax.set_yticks(range(len(ms_)))
    ax.set_yticklabels([f"{v:g}" for v in ms_])
    ax.set_xlabel("minimum cluster size (fraction of sampled frames)")
    ax.set_ylabel("HDBSCAN min samples")
    ax.set_title("Parameter scan (outlined = production)", loc="left", fontsize=10)
    cax = ax.inset_axes([1.03, 0.0, 0.04, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("colour = ARI vs the production setting", fontsize=fig_style.FONT_MIN)
    cb.ax.tick_params(labelsize=fig_style.FONT_MIN)
    return fig


# --- P7 -------------------------------------------------------------------------------------
P7_CAP_PCT = 99      # percentile of |odor − before| over every cell of every row: the shared colour cap


@_figure
def fig_p7(inp):
    from per_analysis import fig_style
    tr, tt, mt = inp["P_transitions"], inp["P_transition_tests"], inp["P_motifs"]
    sl = _state_list(inp)
    july_on = _has_july(inp)
    K = len(mt)
    allmats = {}
    for s in sl:
        for w in ("before", "odor"):
            d = tr[(tr["state"] == s["label"]) & (tr["window"] == w)]
            M = np.full((K, K), np.nan)
            for _, r in d.iterrows():
                M[int(r["from_motif"]), int(r["to_motif"])] = r["prob"]
            allmats[s["label"], w] = M
    # one symmetric colour limit for every odor − before row (spec 18.5), capped at a robust value so a few
    # low-count cells (e.g. the starved row's rare motifs) do not wash out the others; cells past it are clipped
    diffs = np.concatenate([(allmats[s["label"], "odor"] - allmats[s["label"], "before"]).ravel() for s in sl]) if sl else np.array([])
    diffs = diffs[np.isfinite(diffs)]
    lim = max(float(np.percentile(np.abs(diffs), P7_CAP_PCT)), 0.05) if len(diffs) else 0.1
    over, under = bool((diffs > lim).any()), bool((diffs < -lim).any())
    extend = {(True, True): "both", (True, False): "max", (False, True): "min"}.get((over, under), "neither")
    fig = _fig(13.5, 3.0 * len(sl) + 3.2, "Do the transitions between motifs change when the odor arrives?",
               "P(next motif | current motif), 7.75 s before vs 7.75 s from odor onset, pooled transitions per state; omnibus test = "
               "fly-level permutation of the total-variation distance, Holm within family (Sensitivity sets in one). "
               f"odor − before: one colour scale for every row, capped at ±{lim:.2f} ({P7_CAP_PCT:g}th percentile of |odor − before| "
               f"over all cells; cells beyond take the end colour). n per row title; {_n(inp['trials'])} in P.",
               _caps(CAP_PRE, CAP_BEFORE, _cap_july(inp) if july_on else "", "Motif numbers match P_motifs.csv."), top=0.88, bottom=0.07)
    gs = fig.add_gridspec(len(sl), 5, width_ratios=[10, 10, 10, 0.6, 0.6], left=0.06, right=0.97, top=fig._p_top - 0.03,
                          bottom=fig._p_bottom + 0.03, hspace=0.95, wspace=0.35)
    cols = (("before", "P(next motif), before odor"), ("odor", "P(next motif), from odor onset"),
            ("diff", "odor − before"))
    mappables = {}
    for i, s in enumerate(sl):
        mats = {w: allmats[s["label"], w] for w in ("before", "odor")}
        mats["diff"] = mats["odor"] - mats["before"]
        t = tt[tt["state"] == s["label"]]
        if len(t) and np.isfinite(t.iloc[0]["p"]):
            r = t.iloc[0]
            stat = (f"omnibus TV = {r['stat']:.3f}, null median {r['null_median']:.3f}, p = {_fmt_p(r['p'])}"
                    f", Holm {_fmt_p(r['p_holm'])}")
        elif len(t):
            stat = f"omnibus TV = {t.iloc[0]['stat']:.3f} · {t.iloc[0]['status']}"
        else:
            stat = "no transition test"
        for j, (key, name) in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            M = mats[key]
            if key == "diff":
                mappables["diff"] = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="equal")
            else:
                mappables["p"] = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="equal")
            ax.set_xticks(range(K))
            ax.set_yticks(range(K))
            ax.set_xlabel("to motif")
            ax.set_ylabel("from motif")
            ax.set_title(name, fontsize=10)
            if j == 0:
                ax.text(0, 1.38, f"{_state_title(s)}\n{stat}", transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=10, color=fig_style.TEXT, fontweight="bold")
    cax1 = fig.add_subplot(gs[:, 3], label="<colorbar>")
    cax2 = fig.add_subplot(gs[:, 4], label="<colorbar>")
    fig.colorbar(mappables["p"], cax=cax1, label="probability of the next motif")
    fig.colorbar(mappables["diff"], cax=cax2, extend=extend,
                 label=f"odor − before, one scale for every row (capped at ±{lim:.2f})")
    return fig


# --- P8 / P9 / P10 ---------------------------------------------------------------------------
def _rows_text(parts_tested, parts_under):
    out = []
    if parts_tested:
        out.append(" ".join(parts_tested))
    if parts_under:
        out.append(parts_under)
    return "\n".join(out)


def _contrast_panel(ax, d: pd.DataFrame, mids, *, sets: bool, xlabel: str):
    """Rows of motifs; ``sets`` draws the three Sensitivity sets as three markers per row."""
    from per_analysis import fig_style
    ax.axvline(0, color=fig_style.TEXT, lw=0.9)
    for j, m in enumerate(mids):
        dm = d[d["motif"] == m]
        if sets:
            tested, under = [], []
            for k in cd.SENSITIVITY_SETS:
                r = dm[dm["sensitivity_set"] == k]
                r = r.iloc[0] if len(r) else None
                res = _effect(ax, j + _SET_OFFSET[k], r, marker=SET_STYLE[k]["marker"], ms=4)
                if res:
                    tested.append(f"{SET_SHORT[k]} {_fmt_p(r['p_holm'])}")
                elif res is False:
                    under.append(SET_SHORT[k])
            txt = _rows_text(["Holm: " + ", ".join(tested)] if tested else [], ("underpowered: " + ", ".join(under)) if under else "")
        else:
            r = dm.iloc[0] if len(dm) else None
            res = _effect(ax, j, r)
            txt = "" if res is None else (f"Holm {_fmt_p(r['p_holm'])}" if res else r["status"])
        if txt:
            ax.text(0.995, j, txt, transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=fig_style.FONT_MIN,
                    color=fig_style.TEXT2 if "underpowered" in txt else fig_style.TEXT, linespacing=0.9)
    ax.set_ylim(len(mids) - 0.4, -0.6)
    ax.set_xlabel(xlabel)
    fig_style.style_axes(ax)


def _set_legend(fig, loc_y=0.075):
    from matplotlib.lines import Line2D
    from per_analysis import fig_style
    hs = [Line2D([0], [0], marker=SET_STYLE[k]["marker"], color=fig_style.TEXT, ls="none", ms=5) for k in cd.SENSITIVITY_SETS]
    fig.legend(hs, [cd.SENSITIVITY_SET_LABELS[k] for k in cd.SENSITIVITY_SETS], loc="lower center",
               bbox_to_anchor=(0.5, loc_y), ncol=3, frameon=False, fontsize=fig_style.FONT_MIN)


def _n_line(d: pd.DataFrame, key: str, sets: bool) -> str:
    """n trials (flies) of every side/set a contrast panel plots, so no set's n is left out of the title."""
    if d.empty:
        return ""
    r0 = d.iloc[0]
    if sets:
        a = "3Oct July" if key.startswith("3oct") else ("starved control" if "control_vs" in key else "starved")
        parts = [f"{a} {int(r0['n_trials_a'])} ({int(r0['n_flies_a'])})"]
        for k in cd.SENSITIVITY_SETS:
            r = d[d["sensitivity_set"] == k]
            if len(r):
                parts.append(f"{SET_SHORT[k]} {int(r.iloc[0]['n_trials_b'])} ({int(r.iloc[0]['n_flies_b'])})")
    else:
        parts = [f"{str(r0['side_a']).split(', ')[-1]} {int(r0['n_trials_a'])} ({int(r0['n_flies_a'])})",
                 f"{str(r0['side_b']).split(', ')[-1]} {int(r0['n_trials_b'])} ({int(r0['n_flies_b'])})"]
    import textwrap
    return "\n".join(textwrap.wrap("n trials (flies): " + " · ".join(parts), 50))


def _before_s() -> float:
    """Length of the contrast table's ``before`` window: every usable frame before odor (7.75 s), not 3 s."""
    return -float(cd.T[motif_usage.window_masks(10.0)["before"]].min())


_BEFORE = f"{_before_s():g}"
P8_WINDOWS = (("before", f"{_BEFORE} s before odor (−{_BEFORE} to 0 s)"), ("onset_0_3", "first 3 s of odor"),
              ("during_3_10", "3–10 s of odor"), (motif_usage.SHIFT, f"shift: first 3 s of odor − {_BEFORE} s before"))
CAP_N_CONTRAST = ("n trials (flies) of every side and Sensitivity set in each panel title; "
                  "full n in P_usage_contrasts.csv.")


def _contrast_holm(con: pd.DataFrame) -> str:
    """The contrast table's one Holm family (spec 18.6): its size, its members and what it does to the smallest p."""
    p = pd.to_numeric(con["p"], errors="coerce")
    tested = con[np.isfinite(p)]
    if tested.empty:
        return "no row was testable, so no Holm"
    best = tested.loc[p[np.isfinite(p)].idxmin()]
    return (f"one Holm over all {len(tested)} testable rows of P_usage_contrasts.csv (every comparison, window, odor, "
            f"motif and Sensitivity set), so the smallest p, {_fmt_p(best['p'])}, has Holm p {_fmt_p(best['p_holm'])}")


def _p8_rows(con):
    rows = []
    for key, title, xl, sets in (
            ("odor10sp_vs_unstarved", "Odor10sP vs unstarved", "difference in share of frames (unstarved − starved)", True),
            ("trained_vs_control · odor10sp", "Odor10sP: trained vs control", "difference in share of frames (control − trained)", False),
            ("odor10sp_control_vs_unstarved", "Odor10sP control only vs unstarved (check)", "difference in share of frames (unstarved − starved)", True),
            ("3oct_july_vs_unstarved", "3Oct July vs unstarved", "difference in share of frames (unstarved − starved)", True),
            ("trained_vs_control · 3oct_july", "3Oct July: trained vs control · " + motif_usage.BATCH_NOTE,
             "difference in share of frames (control − trained)", False)):
        if (con["comparison"] == key).any():
            rows.append((key, title, xl, sets))
    return rows


@_figure
def fig_p8(inp):
    from per_analysis import fig_style
    con, mt = inp["P_usage_contrasts"], inp["P_motifs"]
    pooled = con[con["odor"] == motif_usage.POOLED_ODORS]
    rows = _p8_rows(pooled)
    july_rows = any(r[0].startswith("3oct") for r in rows)
    K = len(mt)
    lab = _motif_labels(mt, 30)
    mids = list(range(K))
    batch = bool((pooled["perm_unit"] == "batch").any()) if "perm_unit" in pooled else False
    fig = _fig(22, 1.9 + 0.62 * K * len(rows) * 0.9 + 3.0, "Do starved and unstarved flies use the motifs differently? Contrasts by window",
               "Difference in the share of frames per motif between the two sides: mean of the per-odor differences over the shared "
               "odors, first 10 s of odor; bars = 95 % bootstrap over flies; p = fly-level permutation"
               + (" (3Oct July trained vs control: batch-level)" if batch else "") + "; " + _contrast_holm(con) + ".",
               _caps(CAP_CONTRAST, CAP_N_CONTRAST, CAP_UNDER, _cap_dates(inp),
                     (_cap_july(inp) + " 3Oct July trained vs control is a " + motif_usage.BATCH_NOTE
                      + ", with its minimum detectable difference (MDD) in the panel title.") if july_rows else ""),
               top=0.88, bottom=0.12)
    gs = fig.add_gridspec(len(rows), 4, left=0.10, right=0.995, top=fig._p_top - 0.03, bottom=fig._p_bottom + 0.05,
                          hspace=0.75, wspace=0.07)
    for i, (key, title, xl, sets) in enumerate(rows):
        dr = pooled[pooled["comparison"] == key]
        xlim = _xlim_from([dr[dr["window"].isin([w for w, _ in P8_WINDOWS])]], pad_right=1.1)
        for j, (w, wname) in enumerate(P8_WINDOWS):
            ax = fig.add_subplot(gs[i, j])
            d = dr[dr["window"] == w]
            _contrast_panel(ax, d, mids, sets=sets, xlabel=xl if i == len(rows) - 1 else xl)
            ax.set_xlim(*xlim)
            ax.set_yticks(mids)
            ax.set_yticklabels([lab[m] for m in mids] if j == 0 else [])
            if j > 0:
                ax.tick_params(labelleft=False)
            sub = ""
            if key.startswith("trained_vs_control · 3oct") and len(d) and np.isfinite(d["mdd"]).any():
                sub = f" · MDD = {np.nanmin(d['mdd']):.3f}"
            ax.set_title("\n".join(__import__("textwrap").wrap(title, 60)) + f"\n{wname}{sub}\n{_n_line(d, key, sets)}",
                         loc="left", fontsize=9.5)
    _set_legend(fig, 0.065)
    return fig


def _odor_grid(n_odors: int, ncol: int = 4) -> tuple[int, int]:
    """(rows, columns) that wrap the shared odors into rows of at most ``ncol`` panels."""
    nc = max(1, min(ncol, n_odors))
    return int(np.ceil(max(n_odors, 1) / nc)), nc


@_figure
def fig_p9(inp):
    from per_analysis import fig_style
    con, mt, trials = inp["P_usage_contrasts"], inp["P_motifs"], inp["trials"]
    omap = trials.drop_duplicates("odor").set_index("odor")["odor_label"].to_dict()
    cmp_ = [c for c in ("odor10sp_vs_unstarved", "3oct_july_vs_unstarved") if (con["comparison"] == c).any()]
    wins = tuple((w, wn) for w, wn in P8_WINDOWS if w != "during_3_10")     # one source for the window labels
    wl = dict(wins)
    sub = con[(con["comparison"].isin(cmp_)) & (con["odor"] != motif_usage.POOLED_ODORS) & (con["window"].isin([w for w, _ in wins]))]
    odors = sorted(sub["odor"].unique(), key=lambda o: (omap.get(o, o), o))
    nor, nc = _odor_grid(len(odors))
    K = len(mt)
    lab = _motif_labels(mt, 52)
    mids = list(range(K))
    rows = [(c, w, wn) for c in cmp_ for w, wn in wins]
    july_on = any(c.startswith("3oct") for c in cmp_)
    nrow = len(rows) * nor
    fig = _fig(5.4 * nc + 3.0, 0.5 * K * nrow + 4.0, "Is the difference between starved and unstarved flies the same for every shared odor?",
               "Unstarved − starved difference in the share of frames per motif, one panel per shared odor; windows: "
               f"{wl['before']}, {wl['onset_0_3']} and their shift; bars = 95 % bootstrap over flies; p = fly-level permutation; "
               + _contrast_holm(con) + ".",
               _caps(CAP_CONTRAST, CAP_N_CONTRAST, CAP_UNDER, _cap_dates(inp), "Trained vs control by odor is in P_usage_contrasts.csv only"
                     + ("; its 3Oct rows are a " + motif_usage.BATCH_NOTE + "." if july_on else "."),
                     _cap_july(inp) if july_on else "",
                     "3Oct July flies appear against the same three Sensitivity sets." if july_on else ""), top=0.9, bottom=0.1)
    gs = fig.add_gridspec(nrow, nc, left=0.185, right=0.99, top=fig._p_top - 0.02, bottom=fig._p_bottom + 0.04,
                          hspace=0.95, wspace=0.08)
    xlim = _xlim_from([sub], pad_right=1.1)
    for i, (c, w, wn) in enumerate(rows):
        for q, o in enumerate(odors):
            ri, j = i * nor + q // nc, q % nc
            d = sub[(sub["comparison"] == c) & (sub["window"] == w) & (sub["odor"] == o)]
            if d.empty:
                continue
            ax = fig.add_subplot(gs[ri, j])
            _contrast_panel(ax, d, mids, sets=True, xlabel="difference in share of frames (unstarved − starved)")
            ax.set_xlim(*xlim)
            ax.set_yticks(mids)
            ax.set_yticklabels([lab[m] for m in mids] if j == 0 else [])
            if j > 0:
                ax.tick_params(labelleft=False)
            ax.set_title(f"{omap.get(o, o)} · {'Odor10sP' if c.startswith('odor10') else '3Oct July'}\n{wn}\n"
                         + _n_line(d, c, True), loc="left", fontsize=9.5)
    _set_legend(fig, 0.04)
    return fig


@_figure
def fig_p10(inp):
    from matplotlib.lines import Line2D
    from per_analysis import fig_style
    bo, mt, trials = inp["P_onset_vs_before_by_odor"], inp["P_motifs"], inp["trials"]
    omap = trials.drop_duplicates("odor").set_index("odor")["odor_label"].to_dict()
    odors = sorted(bo["odor"].unique(), key=lambda o: (omap.get(o, o), o))
    stable_ids = [int(m) for m in mt.loc[mt["stable"].astype(bool), "motif"]]
    lab = _motif_labels(mt, 30)
    S = max(len(stable_ids), 1)
    sl = _state_list(inp)
    nor, nc = _odor_grid(len(odors))
    fam_n = bo.groupby("family").size()
    fams = ", ".join(f"{f} {int(n)} rows" for f, n in fam_n.items())
    fig = _fig(5.0 * nc + 3.0, (1.0 * S + 1.5) * nor + 4.2, "Exploratory: does the onset shift look the same for every odor?",
               "Change in the share of frames per stable motif, first 3 s of odor minus 3 s before, per odor; bars = 95 % bootstrap over flies; fly-level sign flip per row. "
               "Holm within each family, not across the table (" + fams + "; the three Sensitivity sets share one family). "
               "Filled + number = Holm p < 0.05; open = not significant after Holm; grey open = underpowered. No interaction test (primary test: P5).",
               _caps(CAP_PRE, CAP_BEFORE, _cap_july(inp) if _has_july(inp) else "", CAP_UNDER,
                     "Legend n = whole state, all odors; per-odor n in P_onset_vs_before_by_odor.csv."), top=0.86, bottom=0.14)
    axes = fig.subplots(nor, nc, sharex=True, sharey=True, squeeze=False,
                        gridspec_kw=dict(top=fig._p_top, bottom=fig._p_bottom + 0.06, wspace=0.08, hspace=0.5,
                                         left=0.16, right=0.99)).ravel()
    xlim = _xlim_from([bo], pad_right=0.35)
    for q, (ax, o) in enumerate(zip(axes, odors)):
        ax.axvline(0, color=fig_style.TEXT, lw=0.9)
        ax.text(0, 1.0, "no change", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=fig_style.FONT_MIN, color=fig_style.TEXT2)
        for s in sl:
            d = bo[(bo["odor"] == o) & (bo["state"] == s["label"])].set_index("motif")
            k = _set_of(s["label"])
            off = float(np.linspace(-0.33, 0.33, len(sl))[sl.index(s)]) if len(sl) > 1 else 0.0   # evenly spaced: labels never touch
            col = _group_color(s["label"])
            mk = SET_STYLE[k]["marker"] if k else "o"
            for j, m in enumerate(stable_ids):
                if m not in d.index:
                    continue
                r = d.loc[m]
                surv = bool(np.isfinite(r["p_holm"]) and r["p_holm"] < 0.05) and not _is_under(r["status"])
                tested = _effect(ax, j + off, r, marker=mk, color=col, ms=5, hollow=not surv)
                if tested and surv:
                    ax.annotate(_fmt_p(r["p_holm"]), (r["diff_hi"] if np.isfinite(r["diff_hi"]) else r["diff"], j + off),
                                xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                                fontsize=fig_style.FONT_MIN, color=fig_style.TEXT)
        ax.set_ylim(S - 0.4, -0.6)
        ax.set_yticks(range(len(stable_ids)))
        # sharey: all panels share one tick formatter, so the labels are written once for every panel and
        # hidden on the inner columns; writing [] there would blank the first column too
        ax.set_yticklabels([lab[m] for m in stable_ids])
        if q % nc:
            ax.tick_params(labelleft=False)
        ax.set_xlim(*xlim)
        ax.set_xlabel("change in share of frames, first 3 s of odor − 3 s before")
        ax.set_title(str(omap.get(o, o)), loc="left", fontsize=10, pad=14)
        fig_style.style_axes(ax)
    for ax in axes[len(odors):]:
        ax.set_visible(False)
    hs = [Line2D([0], [0], marker=(SET_STYLE[_set_of(s["label"])]["marker"] if _set_of(s["label"]) else "o"),
                 color=_group_color(s["label"]), ls="none", ms=6) for s in sl]
    fig.legend(hs, [_state_title(s) for s in sl], loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=2, frameon=False,
               fontsize=fig_style.FONT_MIN)
    return fig


FIGURES = {
    "P1_umap_motifs.png": fig_p1, "P2_motif_profiles.png": fig_p2, "P3_ethogram_onset.png": fig_p3,
    "P4_usage_over_time.png": fig_p4, "P5_primary_onset_vs_before.png": fig_p5, "P6_validation.png": fig_p6,
    "P7_transitions.png": fig_p7, "P8_usage_contrasts.png": fig_p8, "P9_contrast_by_odor.png": fig_p9,
    "P10_onset_shift_by_odor.png": fig_p10}
FIG_NAMES = tuple(FIGURES)


def cmd_plot(a) -> None:
    from per_analysis import fig_style
    import matplotlib.pyplot as plt
    out = Path(a.out_dir)
    inp = load_plot_inputs(out, a.data_dir)
    need = [Path(n).stem for n in CSV_NAMES if Path(n).stem not in inp]
    if need:
        raise SystemExit(f"[plot] missing tables {', '.join(need)}: run the earlier stages first")
    for name, fn in FIGURES.items():
        fig = fn(inp)
        fig_style.save(fig, out / name)
        plt.close("all")
    print(f"[plot] {len(FIGURES)} figures -> {out}")


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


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
