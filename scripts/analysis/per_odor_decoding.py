#!/usr/bin/env python3
"""Q (spec §14): can the odor be told from the PER + abdomen traces, and does the abdomen add beyond the PER?

Hand-run. Heavy real-data runs go through scripts/analysis/run_heavy.sh (checkpointed; re-running continues).

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_odor_decoding.py build   [--n-repeats 10] [--seed 0]
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_odor_decoding.py analyze [--workers 4 --n-perm-primary 1000 ...]
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_odor_decoding.py plot     (figures from the tables)
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_odor_decoding.py all      (build, analyze, plot)

Inputs (read only): branch 0's data layer (``coupling_data.load_trials`` / ``load_traces``). Nothing else.
Outputs: ``Results/PER-Retractions/Q_odor_decoding/`` (tables) and ``_data/Q_*`` (features, folds, checkpoints).

The decoding set (user decision D1) is the Odor10sP testing trials plus one Sensitivity set: ``pre`` (naive
pre-test), ``post`` (post-exposure test) or ``pooled`` (both). Every analysis runs on all three sets, every
table carries ``sensitivity_set``, and no set is privileged. The ``pre`` set pairs starved flies after
training with unstarved naive flies. 3Oct July is never trained on: it is scored once, on its shared odors.

The one primary question (``Q_primary.csv``, 6 questions x 3 sets, one Holm family): the combined (PER +
abdomen) logistic decoder vs the within-fly null; its excess over the pre-odor decoder; PER + abdomen minus
PER only; and the three leakage companions (whole batches held out; its excess over the pre-odor decoder
with batches held out; the batch-consistent position-preserving null). Everything else is exploratory.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style as st  # noqa: E402
from per_analysis import fly_stats as fs  # noqa: E402
from per_analysis import odor_decoding as od  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

OUT = td.RESULTS_ROOT / "Q_odor_decoding"
DATA = cd.DATA_DIR
CHECKPOINTS = "Q_checkpoints"
SETS = tuple(cd.SENSITIVITY_SETS)
SUBSETS = {"odor10sp": "Starved · Odor10sP, testing (after training)",
           "sensitivity_pre": cd.SENSITIVITY_SET_LABELS["pre"],
           "sensitivity_post": cd.SENSITIVITY_SET_LABELS["post"]}
FAMILY_VARIANT = {"per": "per_binned_logistic", "abdomen": "abdomen_binned_logistic",
                  "both": "both_binned_logistic"}

TABLES = ("Q_primary.csv", "Q_decoders.csv", "Q_paired_differences.csv", "Q_per_odor_recall.csv", "Q_confusion.csv",
          "Q_pairwise_auc.csv", "Q_time_resolved.csv", "Q_ba_by_subset.csv", "Q_c_sensitivity.csv",
          "Q_mean_traces_by_odor.csv", "Q_odor_order.csv", "Q_fixed_positions.csv", "Q_trial_counts.csv",
          "Q_dropped_trials.csv")
HELDOUT_TABLES = ("Q_3oct_heldout.csv", "Q_3oct_confusion.csv")


@dataclass(frozen=True)
class Opts:
    workers: int = 4
    n_perm_primary: int = 1000
    n_perm: int = 500
    perm_repeats: int = 2
    n_perm_xgb: int = 100
    n_perm_tr: int = 100
    n_boot: int = 2000
    seed: int = 0


@dataclass(frozen=True)
class Variant:
    name: str
    matrix: str
    family: str
    features: str
    model: str
    null: str
    role: str
    folds: str


_V = Variant
VARIANTS = (
    _V("both_binned_logistic", "binned_both", "both", "binned", "logistic", "primary", "primary", "fly"),
    _V("pre_both_logistic", "pre_both", "both", "pre_odor", "logistic", "secondary", "leakage control", "fly"),
    _V("per_binned_logistic", "binned_per", "per", "binned", "logistic", "secondary", "exploratory", "fly"),
    _V("abdomen_binned_logistic", "binned_abdomen", "abdomen", "binned", "logistic", "secondary", "exploratory", "fly"),
    _V("pre_per_logistic", "pre_per", "per", "pre_odor", "logistic", "secondary", "leakage control", "fly"),
    _V("pre_abdomen_logistic", "pre_abdomen", "abdomen", "pre_odor", "logistic", "secondary", "leakage control", "fly"),
    _V("position_logistic", "position_session", "none", "position", "logistic", "secondary", "leakage control", "fly"),
    _V("position_protocol_logistic", "position_protocol", "none", "position", "logistic", "secondary",
       "leakage control", "fly"),
    _V("batch_logistic", "batch", "none", "batch", "logistic", "secondary", "leakage control", "fly"),
    _V("batch_position_logistic", "batch_position", "none", "batch × trial", "logistic", "secondary",
       "leakage control", "fly"),
    _V("both_summary_logistic", "summary_both", "both", "summary", "logistic", "secondary", "exploratory", "fly"),
    _V("per_summary_logistic", "summary_per", "per", "summary", "logistic", "secondary", "exploratory", "fly"),
    _V("abdomen_summary_logistic", "summary_abdomen", "abdomen", "summary", "logistic", "secondary",
       "exploratory", "fly"),
    _V("both_binned_xgboost", "binned_both", "both", "binned", "xgboost", "xgb", "exploratory", "fly"),
    _V("per_binned_xgboost", "binned_per", "per", "binned", "xgboost", "none", "exploratory", "fly"),
    _V("abdomen_binned_xgboost", "binned_abdomen", "abdomen", "binned", "xgboost", "none", "exploratory", "fly"),
    _V("both_summary_xgboost", "summary_both", "both", "summary", "xgboost", "none", "exploratory", "fly"),
    _V("pre_both_xgboost", "pre_both", "both", "pre_odor", "xgboost", "none", "exploratory", "fly"),
    _V("both_binned_logistic_batchcv", "binned_both", "both", "binned", "logistic", "companion",
       "leakage control", "batch"),
    _V("pre_both_logistic_batchcv", "pre_both", "both", "pre_odor", "logistic", "secondary",
       "leakage control", "batch"),
)
POSITION_NULL = "both_binned_logistic_vs_position_null"
IN_PRIMARY = ("both_binned_logistic", "both_binned_logistic_batchcv", POSITION_NULL)   # Q_primary rows 1, 4, 6

COMPARISONS = (
    ("per_adds_logistic", "abdomen_binned_logistic", "both_binned_logistic"),
    ("per_beats_pre", "pre_per_logistic", "per_binned_logistic"),
    ("abdomen_beats_pre", "pre_abdomen_logistic", "abdomen_binned_logistic"),
    ("summary_vs_binned", "both_binned_logistic", "both_summary_logistic"),
    ("xgboost_vs_logistic", "both_binned_logistic", "both_binned_xgboost"),
    ("abdomen_adds_xgboost", "per_binned_xgboost", "both_binned_xgboost"),
    ("xgboost_beats_pre", "pre_both_xgboost", "both_binned_xgboost"),
    ("abdomen_adds_summary", "per_summary_logistic", "both_summary_logistic"),
)
PRIMARY_QUESTIONS = (
    ("decodable", "combined decoder vs within-fly null", "above chance", "not above chance"),
    ("beyond_pre_odor", "combined decoder minus pre-odor decoder", "beats pre-odor", "does not beat pre-odor"),
    ("abdomen_adds", "PER + abdomen minus PER only", "the abdomen adds information",
     "no evidence the abdomen adds information"),
    ("decodable_batch_held_out", "combined decoder vs within-fly null, whole batches held out",
     "above chance", "not above chance"),
    ("beyond_pre_odor_batch_held_out", "combined decoder minus pre-odor decoder, whole batches held out",
     "beats pre-odor", "does not beat pre-odor"),
    ("beyond_position", "combined decoder vs batch-consistent position-preserving null",
     "beyond the fixed odor order", "not beyond the fixed odor order"),
)


# ---------------------------------------------------------------------------------------- helpers
def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def _counts(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return (df.groupby(by).agg(n_trials=("fly_id", "size"), n_flies=("fly_id", "nunique")).reset_index())


def _str_array(values) -> np.ndarray:
    return np.asarray([str(v) for v in values], dtype=str)


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))
                              else v)
            if df[c].isna().all():
                df[c] = df[c].astype("string")
    return df


def _write(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / name, index=False)


def cached_oof(name: str, X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, model: str, *, data_dir,
               n_classes: int, C: float = od.C_PRIMARY, seed: int = 0, n_jobs: int = 1) -> np.ndarray:
    """Out-of-fold probabilities, checkpointed in ``Q_checkpoints/oof_<name>.npz`` and reused only when the
    X, y and fold hashes, the model, C and the seed all match."""
    path = Path(data_dir) / CHECKPOINTS / f"oof_{name}.npz"
    meta = json.dumps({"X": od.array_hash(np.asarray(X)), "y": od.array_hash(np.asarray(y)),
                       "folds": od.array_hash(np.asarray(fold_ids)), "model": model, "C": float(C),
                       "seed": int(seed), "n_classes": int(n_classes)}, sort_keys=True)
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["meta"]) == meta:
                    print(f"[reuse] oof_{name}", flush=True)
                    return z["P"]
        except Exception:
            pass
    P = od.oof_proba(X, y, fold_ids, model, n_classes=n_classes, C=C, seed=seed, n_jobs=n_jobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(meta), P=P)
    os.replace(tmp, path)
    return P


# ---------------------------------------------------------------------------------------- build
def _cells_with_several_odors(sel: pd.DataFrame) -> list:
    cell = od.position_values(sel, by="batch_trial")
    n = pd.Series(sel["odor"].to_numpy()).groupby(cell).nunique()
    return n[n > 1].index.tolist()


def build(*, data_dir=DATA, out_dir=OUT, n_repeats: int = od.N_REPEATS, seed: int = 0) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    panel = list(cd.ODOR_LABELS)
    trials = cd.load_trials().reset_index(drop=True)

    july = trials["cohort"].eq(od.HELDOUT_COHORT)
    bad = sorted(set(trials.loc[july, "odor"]) - set(panel))
    if bad:
        raise ValueError(f"3oct_july odor(s) {bad} are not panel keys: the data layer did not apply the config "
                         "odor_remap; rebuild its 3oct_july cohort")

    keys = [str(k) for k in trials["trial_key"]]
    tr = cd.load_traces(keys=keys, signals=list(od.LOAD_SIGNALS))
    pos = {str(k): i for i, k in enumerate(tr["keys"])}
    missing = [k for k in keys if k not in pos]
    if missing:
        raise ValueError(f"trace missing for {missing[0]}")
    order = np.array([pos[k] for k in keys])
    traces = {s: np.asarray(tr[s])[order] for s in od.LOAD_SIGNALS}

    ok = od.decodable_mask(traces)
    train_odors = trials.loc[trials["cohort"].isin(od.TRAIN_COHORTS), "odor"]
    classes = od.class_order(train_odors, panel)
    K = len(classes)

    sel, _ = od.select_decoding_trials(trials, ok, classes, in_set=od.decoding_set_mask(trials, "pooled"))
    sel = sel.reset_index(drop=True)
    cells = _cells_with_several_odors(sel)
    if cells:
        raise ValueError("the batch-consistent null needs one odor per batch × trial; "
                         f"cells with several: {cells[:5]}")

    drops, in_ = [], {}
    for s in SETS:
        sel_s, d = od.select_decoding_trials(trials, ok, classes, in_set=od.decoding_set_mask(trials, s))
        in_[s] = sel["trial_key"].isin(set(sel_s["trial_key"])).to_numpy()
        drops.append(d.assign(sensitivity_set=s))

    rows = sel["row"].to_numpy()
    tsel = {s: traces[s][rows] for s in od.LOAD_SIGNALS}
    mats: dict = {}
    for fam, sigs in od.FAMILIES.items():
        mats[f"binned_{fam}"] = od.feature_matrix(tsel, sigs)
        mats[f"summary_{fam}"] = od.summary_matrix(tsel, sigs)
        mats[f"pre_{fam}"] = od.pre_odor_matrix(tsel, sel, sigs)
    mats["position_session"] = od.onehot_matrix(od.position_values(sel, by="session"))
    mats["position_protocol"] = od.onehot_matrix(od.position_values(sel, by="protocol"))
    mats["batch"] = od.onehot_matrix(od.batch_values(sel))
    mats["batch_position"] = od.onehot_matrix(od.position_values(sel, by="batch_trial"))
    mats["tr_both"] = od.feature_matrix(tsel, od.FAMILIES["both"], od.TR_RANGE, baseline=None)

    y = sel["y"].to_numpy().astype(np.int64)
    groups = sel["fly_id"].astype(str).to_numpy()
    batch = od.batch_values(sel)
    folds, bfolds = {}, {}
    for s in SETS:
        m = in_[s]
        folds[s] = od.make_folds(y[m], groups[m], n_repeats=n_repeats, seed=seed)
        bfolds[s] = od.batch_folds(batch[m])
        od.assert_grouped(folds[s], groups[m])
        od.assert_grouped(bfolds[s], groups[m])

    held = None
    if july.any():
        shared = od.shared_classes(classes, trials.loc[july, "odor"], panel)
        print(f"[3oct] shared classes: {len(shared)} ({', '.join(shared)})")
        hsel, hdrops = od.select_decoding_trials(trials, ok, shared, cohorts=(od.HELDOUT_COHORT,))
        hsel = hsel.reset_index(drop=True)
        hdrops = hdrops[hdrops["cohort"].eq(od.HELDOUT_COHORT)].assign(sensitivity_set="")
        drops.append(hdrops)
        th = {s: traces[s][hsel["row"].to_numpy()] for s in od.LOAD_SIGNALS}
        Xh, _ = od.feature_matrix(th, od.FAMILIES["both"])
        held = (shared, hsel, Xh)

    # ---- write
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict = {}
    for name, (X, names) in mats.items():
        arrays[f"X_{name}"] = X
        arrays[f"names_{name}"] = _str_array(names)
    arrays.update(y=y, groups=_str_array(groups), batch=_str_array(batch), keys=_str_array(sel["trial_key"]),
                  cohort=_str_array(sel["cohort"]), phase=_str_array(sel["phase"]),
                  dataset=_str_array(sel["dataset"]), classes=_str_array(classes),
                  class_labels=_str_array([cd.ODOR_LABELS[c] for c in classes]))
    for s in SETS:
        arrays[f"in_{s}"] = in_[s]
    if held is not None:
        shared, hsel, Xh = held
        arrays.update(X_heldout=Xh, y_heldout=hsel["y"].to_numpy().astype(np.int64),
                      groups_heldout=_str_array(hsel["fly_id"]), keys_heldout=_str_array(hsel["trial_key"]),
                      shared_classes=_str_array(shared))
    np.savez(data_dir / "Q_features.npz", **arrays)

    q = sel.copy()
    q["y"] = y
    for s in SETS:
        q[f"in_{s}"] = in_[s]
    _parquet_safe(q).to_parquet(data_dir / "Q_trials.parquet", index=False)
    if held is not None:
        _parquet_safe(held[1]).to_parquet(data_dir / "Q_heldout_trials.parquet", index=False)
    fold_arrays = {}
    for s in SETS:
        fold_arrays[f"fold_ids_{s}"] = folds[s]
        fold_arrays[f"batch_fold_ids_{s}"] = bfolds[s]
        fold_arrays[f"fold_hash_{s}"] = np.array(od.array_hash(folds[s]))
        fold_arrays[f"batch_fold_hash_{s}"] = np.array(od.array_hash(bfolds[s]))
    np.savez(data_dir / "Q_folds.npz", **fold_arrays)

    cmeta = {}
    try:
        cmeta = json.loads((Path(cd.DATA_DIR) / "coupling_build_meta.json").read_text())
    except Exception:
        pass
    counts = {s: {f"{c}|{p}": {"n_trials": int(len(g)), "n_flies": int(g["fly_id"].nunique())}
                  for (c, p), g in sel[in_[s]].groupby(["cohort", "phase"])} for s in SETS}
    cell_n = pd.Series(sel["odor"].to_numpy()).groupby(od.position_values(sel, by="batch_trial")).nunique()
    meta = {
        "git_commit": _git_commit(), "built_at": pd.Timestamp.now().isoformat(),
        "coupling_build": {"git_commit": cmeta.get("git_commit"), "build_id": cmeta.get("build_id"),
                           "n_rows": cmeta.get("n_rows")},
        "constants": {k: getattr(od, k) for k in ("FPS", "BIN_S", "EVOKED_WIN", "BASELINE_WIN", "PRE_WIN",
                                                  "SUMMARY_WINS", "SUMMARY_BIN_S", "TR_RANGE", "TR_WIN_S",
                                                  "TR_STEP_S", "MIN_FINITE", "MIN_FLIES", "MIN_TRIALS",
                                                  "C_PRIMARY", "C_GRID", "N_SPLITS")},
        "n_repeats": int(n_repeats), "seed": int(seed),
        "sensitivity_sets": {k: list(v) for k, v in cd.SENSITIVITY_SETS.items()},
        "classes": classes, "counts": counts,
        "batch_trial_cells": {"n_cells": int(len(cell_n)), "max_odors_per_cell": int(cell_n.max()) if len(cell_n) else 0},
        "matrix_shapes": {k: list(v[0].shape) for k, v in mats.items()},
        "matrix_hashes": {k: od.array_hash(v[0]) for k, v in mats.items()},
        "n_classes": K,
    }
    (data_dir / "Q_build_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    _write(od.odor_order_table(trials), out_dir, "Q_odor_order.csv")
    _write(od.fixed_positions(trials), out_dir, "Q_fixed_positions.csv")
    tc = [_counts(sel[in_[s]], ["cohort", "dataset", "phase", "odor"]).assign(sensitivity_set=s) for s in SETS]
    tcd = pd.concat(tc, ignore_index=True)
    _write(tcd[["sensitivity_set", "cohort", "dataset", "phase", "odor", "n_trials", "n_flies"]], out_dir,
           "Q_trial_counts.csv")
    dd = pd.concat(drops, ignore_index=True)
    _write(dd[["sensitivity_set", "cohort", "reason", "n_trials", "n_flies"]], out_dir, "Q_dropped_trials.csv")
    parts = [f"{s} {int(in_[s].sum())} trials / {int(pd.Series(groups[in_[s]]).nunique())} flies" for s in SETS]
    print(f"[build] decoding sets ({K} classes): " + "; ".join(parts), flush=True)
    return meta


# ---------------------------------------------------------------------------------------- loading
@dataclass
class _Data:
    X: dict
    names: dict
    y: np.ndarray
    groups: np.ndarray
    batch: np.ndarray
    classes: list
    trials: pd.DataFrame
    in_: dict
    folds: dict
    bfolds: dict
    meta: dict


def _load(data_dir) -> _Data:
    data_dir = Path(data_dir)
    z = np.load(data_dir / "Q_features.npz", allow_pickle=False)
    F = np.load(data_dir / "Q_folds.npz", allow_pickle=False)
    X = {k[2:]: z[k] for k in z.files if k.startswith("X_")}
    names = {k[6:]: z[k].tolist() for k in z.files if k.startswith("names_")}
    return _Data(X=X, names=names, y=z["y"].astype(int), groups=z["groups"], batch=z["batch"],
                 classes=z["classes"].tolist(), trials=pd.read_parquet(data_dir / "Q_trials.parquet"),
                 in_={s: z[f"in_{s}"] for s in SETS}, folds={s: F[f"fold_ids_{s}"] for s in SETS},
                 bfolds={s: F[f"batch_fold_ids_{s}"] for s in SETS},
                 meta=json.loads((data_dir / "Q_build_meta.json").read_text()))


def _subset_masks(trials: pd.DataFrame) -> dict:
    return {"odor10sp": trials["cohort"].eq("odor10sp").to_numpy(),
            "sensitivity_pre": cd.sensitivity_set_mask(trials, "pre").to_numpy(),
            "sensitivity_post": cd.sensitivity_set_mask(trials, "post").to_numpy()}


def _null_spec(v: Variant, n_repeats: int, opts: Opts):
    if v.null == "none":
        return None
    if v.null == "primary":
        return opts.n_perm_primary, list(range(n_repeats))
    if v.null == "xgb":
        return opts.n_perm_xgb, [0]
    n = opts.n_perm_primary if v.null == "companion" else opts.n_perm
    return n, list(range(min(opts.perm_repeats, n_repeats)))


def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def _paired(y, g, Pa, Pb, K, opts):
    obs = (od.decoder_metrics(y, Pb, K)["ba"] - od.decoder_metrics(y, Pa, K)["ba"])
    boot = od.paired_diff_boot(y, Pa, Pb, g, n_classes=K, n_boot=opts.n_boot, seed=opts.seed)
    return od.excess_summary(obs, boot)


# ---------------------------------------------------------------------------------------- decoders
def decoders_stage(*, data_dir=DATA, out_dir=OUT, opts: Opts = Opts()) -> pd.DataFrame:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    D = _load(data_dir)
    K = len(D.classes)
    ck = data_dir / CHECKPOINTS
    sub_all = _subset_masks(D.trials)
    if opts.n_perm_primary < 1000:
        print(f"[warn] n_perm_primary {opts.n_perm_primary} < 1000: test-size run")
    dec, prim, paired, recall, conf, auc, subr, traces_rows = [], [], [], [], [], [], [], []

    for s in SETS:
        m = D.in_[s]
        y, g = D.y[m], D.groups[m]
        ts = D.trials[m].reset_index(drop=True)
        n_tr, n_fl = int(len(y)), int(pd.Series(g).nunique())
        F, B = D.folds[s], D.bfolds[s]
        R = F.shape[0]
        subs = {k: v[m] for k, v in sub_all.items() if v[m].any()}
        res: dict = {}
        hashes = {}
        for v in VARIANTS:
            X = D.X[v.matrix][m]
            fids = F if v.folds == "fly" else B
            P = cached_oof(f"{s}__{v.name}", X, y, fids, v.model, data_dir=data_dir, n_classes=K, seed=opts.seed,
                           n_jobs=opts.workers if v.model == "xgboost" else 1)
            met = od.decoder_metrics(y, P, K)
            lo, hi = od.interval(od.boot_metric(y, P, g, what="ba", n_classes=K, n_boot=opts.n_boot, seed=opts.seed))
            r = dict(v=v, P=P, ba=met["ba"], lo=float(lo), hi=float(hi), X=X, fids=fids, met=met,
                     null=None, reps=None, obs=None, n_perm=0)
            spec = _null_spec(v, fids.shape[0], opts)
            if spec is not None:
                n_perm, reps = spec
                use = subs if v.null == "primary" else None
                null = od.perm_null(X, y, fids, v.model, blocks=g, n_classes=K, n_perm=n_perm, seed=opts.seed,
                                    repeats=reps, subsets=use, checkpoint=ck / f"perm_{s}__{v.name}.npz",
                                    workers=opts.workers, label=f"{s}__{v.name}")
                r.update(null=null, reps=reps, n_perm=n_perm, obs=od.decoder_metrics(y, P[reps], K, subsets=use))
                r["p"] = od.perm_p(r["obs"]["ba"], null["ba"])
            res[v.name] = r
            if v.folds == "fly":
                hashes[v.name] = od.array_hash(fids)
        od.assert_same_folds(hashes)

        # batch-consistent position-preserving null on the primary's out-of-fold probabilities
        pr = res["both_binned_logistic"]
        reps = list(range(min(opts.perm_repeats, R)))
        pos_null = od.perm_null(pr["X"], y, F, "logistic", blocks=od.position_values(ts, by="protocol"),
                                units=od.batch_values(ts), n_classes=K, n_perm=opts.n_perm_primary, seed=opts.seed,
                                repeats=reps, checkpoint=ck / f"perm_{s}__{POSITION_NULL}.npz",
                                workers=opts.workers, label=f"{s}__{POSITION_NULL}")
        pos_obs = od.decoder_metrics(y, pr["P"][reps], K)
        pos_p = od.perm_p(pos_obs["ba"], pos_null["ba"])
        pos_lo, pos_hi = od.interval(od.boot_metric(y, pr["P"][reps], g, what="ba", n_classes=K,
                                                    n_boot=opts.n_boot, seed=opts.seed))

        def drow(name, role, kind, v, r, nullres, n_perm, reps_, obs_ba, p):
            return dict(
                sensitivity_set=s, variant=name, role=role, null_kind=kind, family=v.family, features=v.features,
                model=v.model, folds=(f"fly-grouped 5×{F.shape[0]}" if v.folds == "fly" else "whole batches held out"),
                C=od.C_PRIMARY, n_features=int(r["X"].shape[1]), n_classes=K, ba=r["ba"], ba_lo=r["lo"], ba_hi=r["hi"],
                perm_repeats=0 if nullres is None else len(reps_),
                ba_perm_folds=np.nan if nullres is None else obs_ba,
                n_perm=n_perm if nullres is not None else 0,
                null_median=np.nan if nullres is None else float(np.median(nullres["ba"])),
                null_lo=np.nan if nullres is None else _pct(nullres["ba"], 2.5),
                null_hi=np.nan if nullres is None else _pct(nullres["ba"], 97.5),
                p_perm=np.nan if nullres is None else p, p_holm=np.nan,
                folds_hash=od.array_hash(r["fids"]), x_hash=od.array_hash(r["X"]), n_trials=n_tr, n_flies=n_fl)

        for v in VARIANTS:
            r = res[v.name]
            dec.append(drow(v.name, v.role, "none" if r["null"] is None else "within fly", v, r, r["null"],
                            r["n_perm"], r["reps"], None if r["obs"] is None else r["obs"]["ba"], r.get("p")))
        pv = next(v for v in VARIANTS if v.name == "both_binned_logistic")
        dec.append(drow(POSITION_NULL, "leakage control", "batch-consistent position-preserving", pv, pr, pos_null,
                        opts.n_perm_primary, reps, pos_obs["ba"], pos_p))

        # ---- Q_primary rows
        fly_folds = f"fly-grouped 5×{R}"
        fh, bh = od.array_hash(F), od.array_hash(B)
        bc, pb = res["both_binned_logistic_batchcv"], res["pre_both_logistic_batchcv"]
        pre, per = res["pre_both_logistic"], res["per_binned_logistic"]
        q2 = _paired(y, g, pre["P"], pr["P"], K, opts)
        q3 = _paired(y, g, per["P"], pr["P"], K, opts)
        q5 = _paired(y, g, pb["P"], bc["P"], K, opts)

        def perm_row(key, test, est, lo, hi, null, n_perm, p, folds, fhash):
            return dict(sensitivity_set=s, key=key, question=_q(key)[1], test=test, estimate=est, ci_lo=float(lo),
                        ci_hi=float(hi), null_median=float(np.median(null["ba"])), null_lo=_pct(null["ba"], 2.5),
                        null_hi=_pct(null["ba"], 97.5), n_perm=n_perm, p=p, folds=folds, folds_hash=fhash,
                        n_trials=n_tr, n_flies=n_fl)

        def boot_row(key, test, q, folds, fhash):
            return dict(sensitivity_set=s, key=key, question=_q(key)[1], test=test, estimate=q["diff"],
                        ci_lo=q["lo"], ci_hi=q["hi"], null_median=np.nan, null_lo=np.nan, null_hi=np.nan,
                        n_perm=np.nan, p=q["p_boot"], folds=folds, folds_hash=fhash, n_trials=n_tr, n_flies=n_fl)

        prim += [
            perm_row("decodable", "balanced accuracy vs within-fly permutation null", pr["obs"]["ba"], pr["lo"],
                     pr["hi"], pr["null"], opts.n_perm_primary, pr["p"], fly_folds, fh),
            boot_row("beyond_pre_odor", "paired fly bootstrap, combined minus pre-odor", q2, fly_folds, fh),
            boot_row("abdomen_adds", "paired fly bootstrap, PER + abdomen minus PER only", q3, fly_folds, fh),
            perm_row("decodable_batch_held_out", "balanced accuracy vs within-fly null, whole batches held out",
                     bc["obs"]["ba"], bc["lo"], bc["hi"], bc["null"], opts.n_perm_primary, bc["p"],
                     "whole batches held out", bh),
            boot_row("beyond_pre_odor_batch_held_out", "paired fly bootstrap, whole batches held out", q5,
                     "whole batches held out", bh),
            perm_row("beyond_position", "balanced accuracy vs batch-consistent position-preserving null",
                     pos_obs["ba"], pos_lo, pos_hi, pos_null, opts.n_perm_primary, pos_p, fly_folds, fh),
        ]

        # ---- paired differences
        for name, a, b in COMPARISONS:
            q = _paired(y, g, res[a]["P"], res[b]["P"], K, opts)
            paired.append(dict(sensitivity_set=s, comparison=name, a=a, b=b, diff=q["diff"], ci_lo=q["lo"],
                               ci_hi=q["hi"], p_boot=q["p_boot"], n_trials=n_tr, n_flies=n_fl))

        # ---- per-odor recall, confusion
        for fam, vn in FAMILY_VARIANT.items():
            r = res[vn]
            rec_boot = od.boot_metric(y, r["P"], g, what="recall", n_classes=K, n_boot=opts.n_boot, seed=opts.seed)
            rlo, rhi = od.interval(rec_boot)
            null_rec = r["null"]["recall"]
            p_rec = od.perm_p(r["obs"]["recall"], null_rec)
            for k, odor in enumerate(D.classes):
                sel_k = y == k
                nt, nf = int(sel_k.sum()), int(pd.Series(g[sel_k]).nunique())
                under = not od.meets_floor(nt, nf)
                recall.append(dict(
                    sensitivity_set=s, family=fam, odor=odor, odor_label=cd.ODOR_LABELS.get(odor, odor),
                    recall=float(r["met"]["recall"][k]), ci_lo=np.nan if under else float(rlo[k]),
                    ci_hi=np.nan if under else float(rhi[k]), recall_perm_folds=float(r["obs"]["recall"][k]),
                    null_median=np.nan if under else float(np.nanmedian(null_rec[:, k])),
                    null_lo=np.nan if under else float(np.nanpercentile(null_rec[:, k], 2.5)),
                    null_hi=np.nan if under else float(np.nanpercentile(null_rec[:, k], 97.5)),
                    n_perm=r["n_perm"], p_perm=np.nan if under else float(p_rec[k]), p_holm=np.nan,
                    underpowered=under, n_trials=nt, n_flies=nf))
            cm = r["met"]["confusion"]
            for k, ta in enumerate(D.classes):
                sel_k = y == k
                tot = cm[k].sum()
                for j, pa in enumerate(D.classes):
                    conf.append(dict(sensitivity_set=s, family=fam, true_odor=ta, pred_odor=pa, count=int(cm[k, j]),
                                     frac=float(cm[k, j] / tot) if tot else np.nan, n_trials=int(sel_k.sum()),
                                     n_flies=int(pd.Series(g[sel_k]).nunique())))

        # ---- pairwise AUC (primary decoder, one Holm family per set)
        pa_obs = od.decoder_metrics(y, pr["P"], K)["pair_auc"]
        pa_boot = od.boot_metric(y, pr["P"], g, what="pair_auc", n_classes=K, n_boot=opts.n_boot, seed=opts.seed)
        alo, ahi = od.interval(pa_boot)
        null_auc = pr["null"]["pair_auc"]
        rows_s = []
        for a in range(K):
            for b in range(a + 1, K):
                nl = null_auc[:, a, b]
                sel_ab = (y == a) | (y == b)
                rows_s.append(dict(
                    sensitivity_set=s, odor_a=D.classes[a], odor_b=D.classes[b], auc=float(pa_obs[a, b]),
                    ci_lo=float(alo[a, b]), ci_hi=float(ahi[a, b]), null_median=float(np.nanmedian(nl)),
                    null_hi=float(np.nanpercentile(nl, 97.5)), n_perm=pr["n_perm"],
                    p_perm=float(od.perm_p(pr["obs"]["pair_auc"][a, b], nl)), p_holm=np.nan,
                    n_trials=int(sel_ab.sum()), n_flies=int(pd.Series(g[sel_ab]).nunique())))
        ph = fs.holm([r["p_perm"] for r in rows_s])
        for r, v in zip(rows_s, ph):
            r["p_holm"] = float(v)
        auc += rows_s

        # ---- BA by subset
        for name, label in SUBSETS.items():
            if name not in subs:
                continue
            sm = subs[name]
            nt, nf = int(sm.sum()), int(pd.Series(g[sm]).nunique())
            under = not od.meets_floor(nt, nf)
            met_s = od.decoder_metrics(y, pr["P"], K, subsets={name: sm})
            if under:
                lo_s = hi_s = nm = nlo = nhi = p_s = np.nan
            else:
                lo_s, hi_s = od.interval(od.boot_metric(y[sm], pr["P"][:, sm], g[sm], what="ba", n_classes=K,
                                                        n_boot=opts.n_boot, seed=opts.seed))
                nl = pr["null"][f"ba_{name}"]
                nm, nlo, nhi = float(np.median(nl)), _pct(nl, 2.5), _pct(nl, 97.5)
                p_s = float(od.perm_p(pr["obs"][f"ba_{name}"], nl))
            subr.append(dict(sensitivity_set=s, subset=name, label=label, underpowered=under, ba=met_s[f"ba_{name}"],
                             ci_lo=lo_s, ci_hi=hi_s, null_median=nm, null_lo=nlo, null_hi=nhi, p_perm=p_s,
                             p_holm=np.nan, n_trials=nt, n_flies=nf))

        # ---- mean traces by odor (the decoder's view: binned evoked columns)
        names = D.names["binned_both"]
        Xb = D.X["binned_both"][m]
        pcols = [i for i, n in enumerate(names) if n.startswith("per_eu@")]
        dcols = [i for i, n in enumerate(names) if n.startswith("abd_dist@")]
        t_s = [float(names[i].partition("@")[2][:-1]) + od.BIN_S / 2 for i in pcols]
        for k, odor in enumerate(D.classes):
            sel_k = y == k
            if not sel_k.any():
                continue
            gk = g[sel_k]
            pm = np.nanmean(Xb[sel_k][:, pcols].astype(float), axis=0)
            dm = np.nanmedian(Xb[sel_k][:, dcols].astype(float), axis=0)
            pb_ = fs.hier_bootstrap(Xb[sel_k][:, pcols], gk, stat=np.nanmean, n_boot=opts.n_boot, seed=opts.seed)
            db_ = fs.hier_bootstrap(Xb[sel_k][:, dcols], gk, stat=np.nanmedian, n_boot=opts.n_boot, seed=opts.seed)
            plo, phi = od.interval(pb_)
            dlo, dhi = od.interval(db_)
            for i, t in enumerate(t_s):
                traces_rows.append(dict(sensitivity_set=s, odor=odor, odor_label=cd.ODOR_LABELS.get(odor, odor),
                                        t_s=t, per_mean=float(pm[i]), per_lo=float(plo[i]), per_hi=float(phi[i]),
                                        abd_dist_median=float(dm[i]), abd_lo=float(dlo[i]), abd_hi=float(dhi[i]),
                                        n_trials=int(sel_k.sum()), n_flies=int(pd.Series(gk).nunique())))

    # ---- assemble, Holm, checks, write
    dec = pd.DataFrame(dec)
    od.assert_leakage_controls(dec)
    in_prim = dec["variant"].isin(IN_PRIMARY)
    for role in ("leakage control", "exploratory"):
        sel_ = (dec["role"] == role) & ~in_prim
        dec.loc[sel_, "p_holm"] = fs.holm(dec.loc[sel_, "p_perm"].to_numpy())
    prim = pd.DataFrame(prim)
    prim["p_holm"] = fs.holm(prim["p"].to_numpy())
    boot = prim["n_perm"].isna()
    prim["passes"] = (prim["p_holm"] < 0.05) & (~boot | (prim["ci_lo"] > 0))
    prim["verdict"] = [_q(k)[2] if ok_ else _q(k)[3] for k, ok_ in zip(prim["key"], prim["passes"])]
    prim = prim[["sensitivity_set", "key", "question", "test", "estimate", "ci_lo", "ci_hi", "null_median", "null_lo",
                 "null_hi", "n_perm", "p", "p_holm", "passes", "verdict", "n_trials", "n_flies", "folds",
                 "folds_hash"]]
    paired = pd.DataFrame(paired)
    paired["p_holm"] = fs.holm(paired["p_boot"].to_numpy())
    recall = pd.DataFrame(recall)
    for fam in FAMILY_VARIANT:
        sel_ = recall["family"] == fam
        recall.loc[sel_, "p_holm"] = fs.holm(recall.loc[sel_, "p_perm"].to_numpy())
    subr = pd.DataFrame(subr)
    subr["p_holm"] = fs.holm(subr["p_perm"].to_numpy())

    _write(dec, out_dir, "Q_decoders.csv")
    _write(prim, out_dir, "Q_primary.csv")
    _write(paired, out_dir, "Q_paired_differences.csv")
    _write(recall, out_dir, "Q_per_odor_recall.csv")
    _write(pd.DataFrame(conf), out_dir, "Q_confusion.csv")
    _write(pd.DataFrame(auc), out_dir, "Q_pairwise_auc.csv")
    _write(subr, out_dir, "Q_ba_by_subset.csv")
    _write(pd.DataFrame(traces_rows), out_dir, "Q_mean_traces_by_odor.csv")
    return dec


def _q(key: str) -> tuple:
    return next(q for q in PRIMARY_QUESTIONS if q[0] == key)


# ---------------------------------------------------------------------------------------- time, C, held-out
def time_stage(*, data_dir=DATA, out_dir=OUT, opts: Opts = Opts()) -> pd.DataFrame:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    D = _load(data_dir)
    K = len(D.classes)
    ck = data_dir / CHECKPOINTS
    parts = []
    for s in SETS:
        m = D.in_[s]
        y, g = D.y[m], D.groups[m]
        n_fl = int(pd.Series(g).nunique())
        for fam in ("per", "abdomen", "both"):
            df = od.time_resolved(D.X["tr_both"][m], D.names["tr_both"], y, g, D.folds[s][:2], n_classes=K,
                                  signals=od.FAMILIES[fam], n_boot=opts.n_boot,
                                  n_perm=opts.n_perm_tr if fam == "both" else 0, checkpoint_dir=ck,
                                  label=f"{s}__tr_{fam}", workers=opts.workers, seed=opts.seed)
            df.insert(0, "family", fam)
            df.insert(0, "sensitivity_set", s)
            df["n_trials"], df["n_flies"] = int(len(y)), n_fl
            parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    for c in ("null_median", "null_lo", "null_hi", "n_perm"):
        if c not in out.columns:
            out[c] = np.nan
    out = out[["sensitivity_set", "family", "start_s", "end_s", "center_s", "ba", "ba_lo", "ba_hi", "null_median",
               "null_lo", "null_hi", "n_perm", "n_trials", "n_flies"]]
    _write(out, out_dir, "Q_time_resolved.csv")
    return out


def c_sensitivity_stage(*, data_dir=DATA, out_dir=OUT, opts: Opts = Opts()) -> pd.DataFrame:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    D = _load(data_dir)
    K = len(D.classes)
    rows = []
    for s in SETS:
        m = D.in_[s]
        y, g = D.y[m], D.groups[m]
        n_tr, n_fl = int(len(y)), int(pd.Series(g).nunique())
        for C in od.C_GRID:
            Ps = {}
            for fam, vn in FAMILY_VARIANT.items():
                X = D.X[f"binned_{fam}"][m]
                name = f"{s}__{vn}" if C == od.C_PRIMARY else f"{s}__c_{fam}_{C:g}"
                P = cached_oof(name, X, y, D.folds[s], "logistic", data_dir=data_dir, n_classes=K, C=C,
                               seed=opts.seed)
                Ps[fam] = P
                lo, hi = od.interval(od.boot_metric(y, P, g, what="ba", n_classes=K, n_boot=opts.n_boot,
                                                    seed=opts.seed))
                rows.append(dict(sensitivity_set=s, family=fam, C=C, ba=od.decoder_metrics(y, P, K)["ba"],
                                 ba_lo=float(lo), ba_hi=float(hi), n_trials=n_tr, n_flies=n_fl))
            q = _paired(y, g, Ps["per"], Ps["both"], K, opts)
            rows.append(dict(sensitivity_set=s, family="both − per", C=C, ba=q["diff"], ba_lo=q["lo"], ba_hi=q["hi"],
                             n_trials=n_tr, n_flies=n_fl))
    out = pd.DataFrame(rows)
    _write(out, out_dir, "Q_c_sensitivity.csv")
    return out


def heldout_stage(*, data_dir=DATA, out_dir=OUT, opts: Opts = Opts()):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if not (data_dir / "Q_heldout_trials.parquet").exists():
        print("[3oct] no 3oct_july rows in the data layer; held-out check skipped")
        return None
    D = _load(data_dir)
    z = np.load(data_dir / "Q_features.npz", allow_pickle=False)
    shared = z["shared_classes"].tolist()
    Xh, yh, gh = z["X_heldout"], z["y_heldout"].astype(int), z["groups_heldout"]
    n_rep, seed = int(D.meta.get("n_repeats", od.N_REPEATS)), int(D.meta.get("seed", 0))
    to_shared = np.array([shared.index(c) if c in shared else -1 for c in D.classes])
    K = len(shared)
    ck = data_dir / CHECKPOINTS
    rows, conf = [], []
    for s in SETS:
        m = D.in_[s] & (to_shared[D.y] >= 0)
        Xs, ys, gs = D.X["binned_both"][m], to_shared[D.y[m]], D.groups[m]
        label = ", ".join(cd.ODOR_LABELS.get(c, c) for c in shared)
        # 1: cross-validated within the training cohorts
        F = od.make_folds(ys, gs, n_repeats=n_rep, seed=seed)
        P = cached_oof(f"{s}__heldout_cv", Xs, ys, F, "logistic", data_dir=data_dir, n_classes=K, seed=opts.seed)
        reps = list(range(min(opts.perm_repeats, F.shape[0])))
        null = od.perm_null(Xs, ys, F, "logistic", blocks=gs, n_classes=K, n_perm=opts.n_perm, seed=opts.seed,
                            repeats=reps, checkpoint=ck / f"perm_{s}__heldout_cv.npz", workers=opts.workers,
                            label=f"{s}__heldout_cv")
        obs = od.decoder_metrics(ys, P[reps], K)["ba"]
        lo, hi = od.interval(od.boot_metric(ys, P, gs, what="ba", n_classes=K, n_boot=opts.n_boot, seed=opts.seed))
        nt, nf = int(len(ys)), int(pd.Series(gs).nunique())
        under = not od.meets_floor(nt, nf)
        rows.append(dict(sensitivity_set=s, evaluation="cross-validated within Odor10sP + Sensitivity", classes=label,
                         n_classes=K, n_trials=nt, n_flies=nf, underpowered=under, ba=od.decoder_metrics(ys, P, K)["ba"],
                         ba_lo=float(lo), ba_hi=float(hi), null_median=float(np.median(null["ba"])),
                         null_lo=_pct(null["ba"], 2.5), null_hi=_pct(null["ba"], 97.5), n_perm=opts.n_perm,
                         p=np.nan if under else od.perm_p(obs, null["ba"]), p_holm=np.nan))
        # 2: trained on the training cohorts, tested on 3Oct July
        h = od.heldout_eval(Xs, ys, Xh, yh, gh, n_classes=K, n_perm=opts.n_perm_primary, n_boot=opts.n_boot,
                            seed=opts.seed)
        under = not od.meets_floor(h["n_trials"], h["n_flies"])
        rows.append(dict(sensitivity_set=s, evaluation="trained on Odor10sP + Sensitivity, tested on 3Oct July",
                         classes=label, n_classes=K, n_trials=h["n_trials"], n_flies=h["n_flies"], underpowered=under,
                         ba=h["ba"], ba_lo=h["ba_lo"], ba_hi=h["ba_hi"], null_median=h["null_median"],
                         null_lo=h["null_lo"], null_hi=h["null_hi"], n_perm=opts.n_perm_primary,
                         p=np.nan if under else h["p"], p_holm=np.nan))
        cm = h["confusion"]
        for k, ta in enumerate(shared):
            tot = cm[k].sum()
            sel_k = yh == k
            for j, pa in enumerate(shared):
                conf.append(dict(sensitivity_set=s, true_odor=ta, pred_odor=pa, count=int(cm[k, j]),
                                 frac=float(cm[k, j] / tot) if tot else np.nan, n_trials=int(sel_k.sum()),
                                 n_flies=int(pd.Series(gh[sel_k]).nunique())))
    out = pd.DataFrame(rows)
    out["p_holm"] = fs.holm(out["p"].to_numpy())
    _write(out, out_dir, "Q_3oct_heldout.csv")
    _write(pd.DataFrame(conf), out_dir, "Q_3oct_confusion.csv")
    return out


def analyze(*, data_dir=DATA, out_dir=OUT, opts: Opts = Opts()) -> None:
    if opts.n_perm < 480:
        print(f"[warn] n_perm {opts.n_perm} < 480: the 24-row Holm families cannot reject (test-size run)")
    decoders_stage(data_dir=data_dir, out_dir=out_dir, opts=opts)
    time_stage(data_dir=data_dir, out_dir=out_dir, opts=opts)
    c_sensitivity_stage(data_dir=data_dir, out_dir=out_dir, opts=opts)
    heldout_stage(data_dir=data_dir, out_dir=out_dir, opts=opts)
    print("[analyze] done", flush=True)


# ---------------------------------------------------------------------------------------- figures (Task 9)
FAMILY_COLOR = {"per": st.PER, "abdomen": st.ABD, "both": st.BOTH}
FAMILY_NAME = {"per": "PER only", "abdomen": "abdomen only", "both": "PER + abdomen"}
FAMILY_MARK = {"per": "o", "abdomen": "s", "both": "D"}
FIGURES = ("Q1_decoding_accuracy.png", "Q2_paired_differences.png", "Q3_confusion_matrices.png",
           "Q4_per_odor_recall.png", "Q5_pairwise_discriminability.png", "Q6_time_resolved.png",
           "Q7_by_cohort_and_phase.png", "Q8_what_the_decoder_sees.png")
HELDOUT_FIGURE = "Q9_3oct_heldout.png"
_RC = {"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
       "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.titlesize": 15}
_ORDER_CAPTION_HEAD = ("Fixed odor order: IAA is Odor10sP trials 1 and 9; paraffin is the first Sensitivity pre-test and the "
                       "last post-test. Batch-mates share that order, hence the whole-batch bars.")


def _md(d) -> str:
    return pd.Timestamp(d).strftime("%m-%d")


def order_caption(trials: pd.DataFrame | None = None) -> str:
    """The footer's order + date note; the dates come from the trial table (Q_trials), never a literal."""
    if trials is None or not len(trials):
        return _ORDER_CAPTION_HEAD
    d = pd.to_datetime(trials["date"])
    o, s = d[trials["cohort"] == "odor10sp"], d[trials["cohort"] == "sensitivity"]
    if o.empty or s.empty:
        return _ORDER_CAPTION_HEAD
    shared = set(o.dt.normalize()) & set(s.dt.normalize())
    return (f"{_ORDER_CAPTION_HEAD} Date: starved Odor10sP {o.min():%Y-%m-%d} to {_md(o.max())}, unstarved Sensitivity "
            f"{s.min():%Y-%m-%d} to {_md(s.max())} ("
            + ("no shared test day" if not shared else f"{len(shared)} shared test day(s)")
            + f"; Sensitivity day-window flies only, {trials.loc[trials['cohort'] == 'sensitivity', 'fly_id'].nunique()} flies).")


ORDER_CAPTION = _ORDER_CAPTION_HEAD          # date-free default; plot() replaces it from Q_trials.parquet
NOT_A_CONTRAST = "pre = starved, after training vs unstarved, naive"
NULL_NAME = "within-fly permutation null, 95 %"


def q1_title(prim: pd.DataFrame) -> str:
    """The primary figure's title: both of spec 14's clauses, from the Holm-corrected `passes` of Q_primary."""
    ok = {(r.sensitivity_set, r.key): bool(r.passes) for r in prim.itertuples()}
    n = len(SETS)

    def has(s, k):
        return ok.get((s, k), False)
    dec = [has(s, "decodable") and has(s, "decodable_batch_held_out") for s in SETS]
    pre = [d and has(s, "beyond_pre_odor") and has(s, "beyond_pre_odor_batch_held_out") for d, s in zip(dec, SETS)]
    n_dec, n_pre = sum(dec), sum(pre)
    any_decodable = any(has(s, "decodable") for s in SETS)
    if n_pre == n:
        odor = "Odor decodable beyond the pre-odor state"
    elif n_dec == n and n_pre == 0:
        odor = "Odor decodable, not beyond the pre-odor state"
    elif n_dec == 0 and any_decodable:
        odor = "Odor decodable only with batch-mates in the training folds"
    elif not any_decodable:
        odor = "Odor not decodable above chance"
    elif n_pre == 0:
        odor = f"Odor decodable in {n_dec} of {n} sets, not beyond the pre-odor state"
    else:
        odor = f"Odor decodable beyond the pre-odor state in {n_pre} of {n} sets"
    if n_dec:
        n_ord = sum(has(s, "beyond_position") for s in SETS)
        odor += ", " + ("not explained by the odor order" if n_ord == n else
                        "possibly explained by the odor order" if n_ord == 0 else
                        f"not explained by the odor order in {n_ord} of {n} sets")
    n_abd = sum(has(s, "abdomen_adds") for s in SETS)
    abd = ("the abdomen adds information" if n_abd == n else "no evidence the abdomen adds information"
           if n_abd == 0 else f"the abdomen adds information in {n_abd} of {n} sets")
    return f"{odor}; {abd}"


def _csv(out_dir, name) -> pd.DataFrame:
    return pd.read_csv(Path(out_dir) / name)


def _set_n(prim: pd.DataFrame) -> dict:
    """Each set's n trials / n flies, from Q_primary.csv (the set's own primary rows), never from a per-odor,
    per-pair or per-cohort row of the figure's own table."""
    g = prim.groupby("sensitivity_set")[["n_trials", "n_flies"]].first()
    return {s: (int(g.loc[s, "n_trials"]), int(g.loc[s, "n_flies"])) for s in SETS if s in g.index}


def _panel_title(s: str, n: tuple | None, *, width: int = 60) -> str:
    head = cd.SENSITIVITY_SET_LABELS[s] + " + Odor10sP testing"
    lines = textwrap.wrap(head, width)
    if s == "pre":
        lines.append(NOT_A_CONTRAST)
    if n is not None:
        lines.append(st.n_text(*n))
    return "\n".join(lines)


def _stars(p) -> str:
    return "" if not np.isfinite(p) or p >= 0.05 else "***" if p < 0.001 else "**" if p < 0.01 else "*"


def _fmt_p(p) -> str:
    return "p = n/a" if not np.isfinite(p) else ("p < 0.001" if p < 0.001 else f"p = {p:.3f}")


def _row(df, **kw):
    sel = df
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    return sel.iloc[0] if len(sel) else None


def _header(fig, title, subtitle, caption=None):
    st.figure_header(fig, title, subtitle)
    if caption:
        fig.text(0.01, 0.005, "\n".join(textwrap.wrap(caption, 190)), ha="left", va="bottom", fontsize=9, color=st.TEXT2)


def _legend_handles(items):
    out = []
    for kind, label, kw in items:
        if kind == "patch":
            out.append(Patch(label=label, **kw))
        else:
            out.append(Line2D([], [], label=label, **kw))
    return out


def _tested_estimate(r, prim_row=None):
    """(bar, dot, whisker low, whisker high) of a Q_decoders row. The bar is the balanced accuracy on the fold
    repeats the null was scored on (`ba_perm_folds`, 1 repeat in a --perm-repeats 1 run), so a bar is always compared
    with the null it was tested against. The whisker is the 95 % fly bootstrap of `ba`, the accuracy over all fold
    repeats, and the dot marks that `ba`: a whisker is never drawn as the interval of a bar it does not belong to.
    The position-preserving row takes Q_primary's estimate and interval, so its bar, dot and whisker are one
    estimate."""
    if prim_row is not None:
        e = float(prim_row["estimate"])
        return e, e, float(prim_row["ci_lo"]), float(prim_row["ci_hi"])
    t = r["ba_perm_folds"] if np.isfinite(r["null_lo"]) and np.isfinite(r["ba_perm_folds"]) else r["ba"]
    return float(t), float(r["ba"]), float(r["ba_lo"]), float(r["ba_hi"])


def _fly_repeats(dec: pd.DataFrame) -> int:
    """Number of fly-grouped fold repeats, from Q_decoders.csv's `folds` ("fly-grouped 5×R")."""
    f = dec.loc[dec["folds"].astype(str).str.startswith("fly-grouped"), "folds"]
    return int(str(f.iloc[0]).rsplit("×", 1)[1]) if len(f) else 0


Q1_ROWS = tuple(                                # Q1's rows, top to bottom: (variant, label, family, style)
    [row for fam in ("per", "abdomen", "both") for row in (
        (FAMILY_VARIANT[fam], f"{FAMILY_NAME[fam]}, odor window −2..+10 s" + (" ★" if fam == "both" else ""),
         fam, "window"),
        (f"pre_{fam}_logistic", f"{FAMILY_NAME[fam]}, pre-odor −10..0 s", fam, "pre"))]
    + [("both_binned_logistic_batchcv", "PER + abdomen, odor window, batches held out", "both", "batch_window"),
       ("pre_both_logistic_batchcv", "PER + abdomen, pre-odor, batches held out", "both", "batch_pre"),
       ("position_logistic", "trial position, session (control)", None, "control"),
       ("position_protocol_logistic", "trial position, protocol (control)", None, "control"),
       ("batch_logistic", "batch (control)", None, "control"),
       ("batch_position_logistic", "batch × trial (leak ceiling, control)", None, "control"),
       (POSITION_NULL, "PER + abdomen vs batch-consistent position-preserving null", "both", "posnull")])


def fig_accuracy(dec: pd.DataFrame, prim: pd.DataFrame):
    """Q1: balanced accuracy of every decoder, one panel per Sensitivity set."""
    rows = Q1_ROWS
    ns = _set_n(prim)
    R = _fly_repeats(dec)
    fig, axes = plt.subplots(1, len(SETS), figsize=(24, 9.5), sharex=True, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, s in zip(axes, SETS):
        d = dec[dec["sensitivity_set"] == s]
        for yy, (variant, label, fam, style) in zip(y, rows):
            r = _row(d, variant=variant)
            if r is None:
                continue
            tested, dot, lo, hi = _tested_estimate(r, _row(prim, sensitivity_set=s, key="beyond_position")
                                                   if variant == POSITION_NULL else None)
            col = FAMILY_COLOR.get(fam, st.TEXT2)
            if np.isfinite(r["null_lo"]):
                ax.barh(yy, r["null_hi"] - r["null_lo"], left=r["null_lo"], height=0.86, color=st.NULL, alpha=0.45,
                        lw=0, zorder=0, hatch="////" if style == "posnull" else None)
            kw = dict(height=0.6, zorder=2, lw=1.4)
            if style in ("window", "batch_window", "posnull"):
                ax.barh(yy, tested, color=col, edgecolor="white" if style == "batch_window" else col,
                        hatch="xx" if style == "batch_window" else None, **kw)
            elif style in ("pre", "batch_pre"):
                ax.barh(yy, tested, facecolor="white", edgecolor=col, hatch="xx" if style == "batch_pre" else "//", **kw)
            else:
                ax.barh(yy, tested, facecolor="white", edgecolor=st.TEXT2, **kw)
            ax.plot([lo, hi], [yy, yy], color=st.TEXT, lw=1.2, zorder=3, marker="|", ms=7)
            ax.plot([dot], [yy], "o", color=st.TEXT, ms=4.5, zorder=4)          # the estimate the whisker belongs to
            ax.text(max(hi, r["null_hi"] if np.isfinite(r["null_hi"]) else 0) + 0.008, yy, f"{tested:.3f}",
                    va="center", fontsize=9, color=st.TEXT)
        ax.axvline(1 / 8, color=st.TEXT2, lw=1, ls=":", zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_xlabel("balanced accuracy (8 odors)")
        ax.set_title(_panel_title(s, ns.get(s), width=50), loc="left")
        st.style_axes(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=st.GRID, lw=0.6)
    axes[0].set_xlim(0, max(0.6, float(dec["ba_hi"].max()) + 0.1))
    leg = _legend_handles([
        ("patch", "PER only", dict(facecolor=st.PER, edgecolor=st.PER)),
        ("patch", "abdomen only", dict(facecolor=st.ABD, edgecolor=st.ABD)),
        ("patch", "PER + abdomen", dict(facecolor=st.BOTH, edgecolor=st.BOTH)),
        ("patch", "filled = odor window; hatched white = pre-odor", dict(facecolor="white", edgecolor=st.TEXT, hatch="//")),
        ("patch", "cross-hatched = whole batches held out", dict(facecolor="white", edgecolor=st.TEXT, hatch="xx")),
        ("patch", "hollow grey = leakage control (position, batch)", dict(facecolor="white", edgecolor=st.TEXT2)),
        ("patch", NULL_NAME + " behind each bar", dict(facecolor=st.NULL, alpha=0.45)),
        ("patch", "hatched band = batch-consistent position-preserving null", dict(facecolor=st.NULL, alpha=0.45, hatch="////")),
        ("line", "chance (1/8)", dict(color=st.TEXT2, ls=":")),
        ("line", f"whisker = 95 % fly bootstrap of the {R}-repeat BA (dot);\nbar = BA on the repeat(s) its null was "
                 "scored on", dict(color=st.TEXT, marker="o", ms=4.5)),
        ("line", "★ = primary decoder (Q_primary.csv)", dict(color=st.TEXT, marker="*", ls="", ms=11))])
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.045))
    fig.subplots_adjust(left=0.2, right=0.985, top=0.76, bottom=0.2, wspace=0.05)
    _header(fig, q1_title(prim),
            f"Balanced accuracy (BA) of a multinomial logistic decoder, 5-fold fly-grouped cross-validation × {R} repeats "
            f"(whole batches held out where marked: 1 repeat, so dot = bar). Whisker = 95 % fly bootstrap of the {R}-repeat "
            f"BA (dot); bar = BA on the repeat(s) its null was scored on (value printed); position-preserving row: bar, dot "
            f"and whisker are Q_primary.csv's estimate and interval. Bands = {NULL_NAME}.",
            ORDER_CAPTION + " Panels: Odor10sP testing + Sensitivity pre-test / post-test / both (D1). Primary family: "
            "Q_primary.csv, 18 rows, Holm.")
    return fig


COMPARISON_LABELS = {
    "per_adds_logistic": "PER + abdomen minus abdomen only (logistic)",
    "per_beats_pre": "PER only, odor window minus pre-odor (logistic)",
    "abdomen_beats_pre": "abdomen only, odor window minus pre-odor (logistic)",
    "summary_vs_binned": "PER + abdomen, summary features minus binned traces (logistic)",
    "xgboost_vs_logistic": "PER + abdomen, xgboost minus logistic",
    "abdomen_adds_xgboost": "PER + abdomen minus PER only (xgboost)",
    "xgboost_beats_pre": "PER + abdomen, odor window minus pre-odor (xgboost)",
    "abdomen_adds_summary": "PER + abdomen minus PER only (summary features, logistic)"}


def fig_paired(pairs: pd.DataFrame, prim: pd.DataFrame):
    """Q2: paired differences with fly-bootstrap intervals, three Q_primary rows in bold, then the 8 comparisons."""
    keys = ("beyond_pre_odor", "beyond_pre_odor_batch_held_out", "abdomen_adds")
    names = {"beyond_pre_odor": "PER + abdomen minus pre-odor (primary)",
             "beyond_pre_odor_batch_held_out": "same, whole batches held out (primary)",
             "abdomen_adds": "PER + abdomen minus PER only (primary)"}
    ns = _set_n(prim)
    n_rows = len(keys) + len(COMPARISONS)
    fig, axes = plt.subplots(1, len(SETS), figsize=(24, 9), sharex=True, sharey=True)
    y = np.arange(n_rows)[::-1]
    labels = ["\n".join(textwrap.wrap(l, 46)) for l in
              [names[k] for k in keys] + [COMPARISON_LABELS[c[0]] for c in COMPARISONS]]
    for ax, s in zip(axes, SETS):
        recs = []
        for k in keys:
            r = _row(prim, sensitivity_set=s, key=k)
            recs.append((r["estimate"], r["ci_lo"], r["ci_hi"], r["p_holm"], True))
        for c in COMPARISONS:
            r = _row(pairs, sensitivity_set=s, comparison=c[0])
            recs.append((r["diff"], r["ci_lo"], r["ci_hi"], r["p_holm"], False))
        for yy, (est, lo, hi, p, bold) in zip(y, recs):
            excl = lo > 0 or hi < 0
            ax.plot([lo, hi], [yy, yy], color=st.BOTH if bold else st.TEXT2, lw=2.6 if bold else 1.6, zorder=2)
            ax.plot(est, yy, "o", ms=8, mfc=st.BOTH if bold and excl else ("white"),
                    mec=st.BOTH if bold else st.TEXT2, mew=1.8, zorder=3)
            ax.text(1.01, yy, f"Holm {_fmt_p(p)}", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                    fontweight="bold" if bold else "normal", color=st.TEXT)
        ax.axvline(0, color=st.TEXT, lw=1)
        ax.axhline(y[len(keys) - 1] - 0.5, color=st.GRID, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        for lab, bold in zip(ax.get_yticklabels(), [True] * len(keys) + [False] * len(COMPARISONS)):
            if bold:
                lab.set_fontweight("bold")
        ax.set_xlabel("difference in balanced accuracy (b − a)")
        ax.set_title(_panel_title(s, ns.get(s), width=50), loc="left")
        st.style_axes(ax)
        ax.yaxis.grid(False)
    leg = _legend_handles([
        ("line", "difference with 95 % fly bootstrap (zero = no difference)", dict(color=st.TEXT2, marker="o", mfc="white")),
        ("line", "filled dot = primary row whose interval excludes 0", dict(color=st.BOTH, marker="o")),
        ("line", "zero line", dict(color=st.TEXT))])
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.02))
    fig.subplots_adjust(left=0.24, right=0.93, top=0.76, bottom=0.12, wspace=0.55)
    _header(fig, "Does the abdomen add information, and does the odor window beat the pre-odor state?",
            "Difference in balanced accuracy of two decoders scored on the same trials and folds, resampling flies (95 % "
            "interval). Holm p: bold rows = Q_primary.csv (18 rows, one family); the 8 comparisons = Q_paired_differences.csv "
            "(24 rows over the three sets, one family; bootstrap p, floor 1/2,000). Panels: Odor10sP testing + Sensitivity "
            "pre / post / both (D1).")
    return fig


def _short_set(s):
    return {"pre": "Pre-exposure (naive)", "post": "Post-exposure", "pooled": "Pre + Post pooled"}[s]


CONF_VMAX = 0.4          # the confusion cells are 0.03-0.39; a 0..1 scale left them all near-white


def fig_confusion(conf: pd.DataFrame, prim: pd.DataFrame):
    """Q3: row-normalised confusion matrices, sets x families."""
    odors = list(dict.fromkeys(conf["true_odor"]))
    K = len(odors)
    fams = ("per", "abdomen", "both")
    fig = plt.figure(figsize=(26, 25))
    gs = fig.add_gridspec(len(SETS), len(fams) + 1, width_ratios=[1, 1, 1, 0.04], left=0.12, right=0.9,
                          top=0.88, bottom=0.11, hspace=0.62, wspace=0.34)
    im = None
    ns = _set_n(prim)
    for i, s in enumerate(SETS):
        for j, fam in enumerate(fams):
            ax = fig.add_subplot(gs[i, j])
            d = conf[(conf["sensitivity_set"] == s) & (conf["family"] == fam)]
            M = np.full((K, K), np.nan)
            ntr = {}
            for r in d.itertuples():
                M[odors.index(r.true_odor), odors.index(r.pred_odor)] = r.frac
                ntr[r.true_odor] = r.n_trials
            im = ax.imshow(M, cmap="Greys", vmin=0, vmax=CONF_VMAX, aspect="equal")
            for a in range(K):
                for b in range(K):
                    if np.isfinite(M[a, b]):
                        ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=9,
                                color="white" if M[a, b] > 0.6 * CONF_VMAX else st.TEXT)
            ax.set_xticks(range(K))
            ax.set_xticklabels([cd.ODOR_LABELS.get(o, o) for o in odors], rotation=60, ha="right", fontsize=9)
            ax.set_yticks(range(K))
            if j == 0:
                ax.set_yticklabels([f"{cd.ODOR_LABELS.get(o, o)} (n = {ntr.get(o, 0)})" for o in odors], fontsize=9)
                ax.set_ylabel("true odor")
            else:
                ax.set_yticklabels([])
            if i == len(SETS) - 1:
                ax.set_xlabel("predicted odor")
            ax.set_title(f"{FAMILY_NAME[fam]}\n" + _panel_title(s, ns.get(s), width=44), loc="left")
            ax.tick_params(labelsize=9)
    cax = fig.add_subplot(gs[:, -1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"share of the true odor's trials (row-normalised; colour capped at {CONF_VMAX:g};\n"
                 f"gold line = chance 1/{K})", color=st.TEXT)
    cb.ax.tick_params(labelsize=9)
    cax.axhline(1 / K, color=st.BOTH, lw=2)
    _header(fig, "Which odors the decoders confuse",
            "Out-of-fold predictions of the logistic decoders on the odor window (−2..+10 s), pooled over the 10 fold repeats; "
            "rows sum to 1, so a perfect decoder has a dark diagonal. Descriptive; no test. Rows = Sensitivity set, columns "
            "= PER only / abdomen only / PER + abdomen (D1).", ORDER_CAPTION)
    return fig


def _highest_null(rec: pd.DataFrame) -> str:
    """Q4's subtitle note: the decoder family and odor with the highest per-odor null (its 97.5 % limit)."""
    ok = rec[np.isfinite(rec["null_hi"])]
    if not len(ok):
        return ""
    h = ok.loc[ok["null_hi"].idxmax()]
    return f" (highest: {FAMILY_NAME[h['family']]} · {h['odor_label']}, up to {h['null_hi']:.2f})"


def fig_recall(rec: pd.DataFrame, prim: pd.DataFrame):
    """Q4: per-odor recall by family, each point on its own decoder's null box; Holm stars on the combined decoder."""
    odors = list(dict.fromkeys(rec["odor"]))
    ns = _set_n(prim)
    fig, axes = plt.subplots(len(SETS), 1, figsize=(18, 17), sharex=True, sharey=True)
    off = {"per": -0.25, "abdomen": 0.0, "both": 0.25}
    half = 0.1                                          # half-width of a decoder's own null box (points 0.25 apart)
    for ax, s in zip(axes, SETS):
        for k, o in enumerate(odors):
            for fam in ("per", "abdomen", "both"):
                r = _row(rec, sensitivity_set=s, family=fam, odor=o)
                if r is None:
                    continue
                col, under = FAMILY_COLOR[fam], bool(r["underpowered"])
                x = k + off[fam]
                if np.isfinite(r["null_lo"]):           # each family has its own null: a biased decoder's sits higher
                    ax.fill_between([x - half, x + half], [r["null_lo"]] * 2, [r["null_hi"]] * 2, color=st.NULL,
                                    alpha=0.3, lw=0, zorder=0)
                    for v in (r["null_lo"], r["null_hi"]):
                        ax.plot([x - half, x + half], [v, v], color=st.NULL, lw=1.2, zorder=1)
                if not under:
                    ax.errorbar(x, r["recall"], yerr=[[r["recall"] - r["ci_lo"]], [r["ci_hi"] - r["recall"]]], color=col,
                                lw=1.4, capsize=2.5, zorder=2)
                ax.plot(x, r["recall"], FAMILY_MARK[fam], ms=8, mfc="white" if under else col, mec=col if not under
                        else st.NULL, mew=1.5, zorder=3)
                if fam == "both":
                    if under:
                        ax.text(x, 0.02, f"underpowered (n = {int(r['n_trials'])})", rotation=90, ha="center",
                                va="bottom", fontsize=9, color=st.TEXT2)
                    elif _stars(r["p_holm"]):
                        ax.text(x, r["ci_hi"] + 0.02, _stars(r["p_holm"]), ha="center", fontsize=11, color=st.TEXT)
        ax.axhline(1 / len(odors), color=st.TEXT2, lw=1, ls=":")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("recall (share of the odor's trials decoded correctly)")
        ax.set_title(_panel_title(s, ns.get(s), width=120), loc="left")
        st.style_axes(ax)
    axes[-1].set_xticks(range(len(odors)))
    axes[-1].set_xticklabels([cd.ODOR_LABELS.get(o, o) for o in odors], rotation=20, ha="right")
    leg = _legend_handles([
        ("line", "PER only", dict(color=st.PER, marker="o", ls="")),
        ("line", "abdomen only", dict(color=st.ABD, marker="s", ls="")),
        ("line", "PER + abdomen", dict(color=st.BOTH, marker="D", ls="")),
        ("patch", "grey box = each decoder's own " + NULL_NAME, dict(facecolor=st.NULL, alpha=0.3)),
        ("line", "chance (1/8)", dict(color=st.TEXT2, ls=":")),
        ("line", "hollow = underpowered (< 8 flies or < 20 trials), no p", dict(color=st.NULL, marker="o", mfc="white", ls=""))])
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.035))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.15, hspace=0.45)
    _header(fig, "How well each odor is recognised, by what the decoder sees",
            "Recall per odor, 95 % fly-bootstrap whiskers. Each point sits on its own decoder's grey null box: a decoder "
            "that predicts an odor more often than it occurs has a higher null for it" + _highest_null(rec) + ". Stars: "
            "Holm p of the PER + abdomen decoder vs its within-fly null (* < 0.05, ** < 0.01, *** < 0.001), one family "
            "per decoder (Q_per_odor_recall.csv).",
            ORDER_CAPTION + " Panels: Odor10sP testing + Sensitivity (D1).")
    return fig


def fig_pairwise(auc: pd.DataFrame, prim: pd.DataFrame):
    """Q5: lower-triangle pairwise AUC of the combined decoder, one matrix per set."""
    odors = list(dict.fromkeys(list(auc["odor_a"]) + list(auc["odor_b"])))
    K = len(odors)
    ns = _set_n(prim)
    fig = plt.figure(figsize=(26, 10.5))
    gs = fig.add_gridspec(1, len(SETS) + 1, width_ratios=[1, 1, 1, 0.03], left=0.1, right=0.95, top=0.74,
                          bottom=0.2, wspace=0.12)
    im = None
    for i, s in enumerate(SETS):
        ax = fig.add_subplot(gs[0, i])
        M = np.full((K, K), np.nan)
        star = np.zeros((K, K), bool)
        for r in auc[auc["sensitivity_set"] == s].itertuples():
            a, b = odors.index(r.odor_a), odors.index(r.odor_b)
            M[b, a] = r.auc
            star[b, a] = r.p_holm < 0.05
        im = ax.imshow(M, cmap="Greys", vmin=0.5, vmax=1.0, aspect="equal")
        for a in range(K):
            for b in range(K):
                if np.isfinite(M[a, b]):
                    ax.text(b, a, f"{M[a, b]:.2f}" + ("\n★" if star[a, b] else ""), ha="center", va="center",
                            fontsize=9, color="white" if M[a, b] > 0.78 else st.TEXT)
        ax.set_xticks(range(K))
        ax.set_xticklabels([cd.ODOR_LABELS.get(o, o) for o in odors], rotation=60, ha="right")
        ax.set_yticks(range(K))
        ax.set_yticklabels([cd.ODOR_LABELS.get(o, o) for o in odors] if i == 0 else [])
        ax.tick_params(labelsize=9)
        ax.set_title(_panel_title(s, ns.get(s), width=44), loc="left")
    cax = fig.add_subplot(gs[0, -1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("pairwise AUC of the PER + abdomen decoder (0.5 = indistinguishable)")
    cb.ax.tick_params(labelsize=9)
    _header(fig, "Which pairs of odors the combined decoder can tell apart",
            "One-vs-one AUC of p_a / (p_a + p_b) on the trials of the two odors, out of fold (PER + abdomen logistic). ★ = "
            "Holm p < 0.05 against the within-fly permutation null (family: the set's 28 pairs; one family per set, "
            "Q_pairwise_auc.csv). Panels: Odor10sP testing + Sensitivity pre / post / both (D1).", ORDER_CAPTION)
    return fig


def fig_time_resolved(tr: pd.DataFrame, prim: pd.DataFrame):
    """Q6: balanced accuracy of 1 s windows around odor onset."""
    ns = _set_n(prim)
    fig, axes = plt.subplots(len(SETS), 1, figsize=(17, 16), sharex=True, sharey=True)
    for ax, s in zip(axes, SETS):
        ax.axvline(0, color=st.TEXT, lw=1)
        ax.axvline(10.0, color=st.TEXT2, lw=1, ls="--")                 # odor window = two edge lines, no tinted shade
        for fam in ("per", "abdomen", "both"):
            d = tr[(tr["sensitivity_set"] == s) & (tr["family"] == fam)].sort_values("center_s")
            if fam == "both":                                           # the one bootstrap band; the others are lines
                ax.fill_between(d["center_s"], d["ba_lo"], d["ba_hi"], color=FAMILY_COLOR[fam], alpha=0.18, lw=0)
            ax.plot(d["center_s"], d["ba"], color=FAMILY_COLOR[fam], lw=1.8, marker=FAMILY_MARK[fam], ms=4)
        d = tr[(tr["sensitivity_set"] == s) & (tr["family"] == "both")].sort_values("center_s")
        ok = d["null_lo"].notna()
        if ok.any():
            ax.fill_between(d["center_s"][ok], d["null_lo"][ok], d["null_hi"][ok], color=st.NULL, alpha=0.5, lw=0)
        ax.axhline(1 / 8, color=st.TEXT2, lw=1, ls=":")
        ax.set_ylabel("balanced accuracy (8 odors)")
        ax.set_title(_panel_title(s, ns.get(s), width=120), loc="left")
        st.style_axes(ax)
    axes[-1].set_xlabel("time from odor onset (s), centre of the 1 s window")
    leg = _legend_handles([
        ("line", "PER only", dict(color=st.PER, marker="o")),
        ("line", "abdomen only", dict(color=st.ABD, marker="s")),
        ("line", "PER + abdomen", dict(color=st.BOTH, marker="D")),
        ("patch", "PER + abdomen: 95 % fly bootstrap band", dict(facecolor=st.BOTH, alpha=0.18)),
        ("patch", "within-fly permutation null, 95 % (PER + abdomen)", dict(facecolor=st.NULL, alpha=0.5)),
        ("line", "odor on at 0 s (solid), off at 10 s (dashed; first 10 s of the odor only)", dict(color=st.TEXT2, ls="--")),
        ("line", "chance (1/8)", dict(color=st.TEXT2, ls=":"))])
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.025))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14, hspace=0.35)
    _header(fig, "When the odor becomes decodable",
            "Logistic decoder on 1 s windows of the rest-relative signals, without the −2..0 s re-baseline, so the curve before "
            "0 s is what the pre-odor state alone predicts. Fly-grouped folds (2 repeats); 95 % fly bootstrap; null = within-fly "
            "permutation (100). Only the PER + abdomen curve carries a bootstrap band. Descriptive. Panels: Odor10sP testing + Sensitivity pre / post / both (D1).", ORDER_CAPTION)
    return fig


def fig_subsets(sub: pd.DataFrame, prim: pd.DataFrame):
    """Q7: balanced accuracy of the primary decoder within each cohort and phase (descriptive)."""
    ns = _set_n(prim)
    style = {"odor10sp": (st.GROUP["odor10sp"], None, "starved, Odor10sP testing"),
             "sensitivity_pre": (st.GROUP["sensitivity"], "//", "unstarved, pre-test"),
             "sensitivity_post": (st.GROUP["sensitivity"], "..", "unstarved, post-test")}
    fig, axes = plt.subplots(1, len(SETS), figsize=(22, 9.5), sharey=True)
    for ax, s in zip(axes, SETS):
        d = sub[sub["sensitivity_set"] == s].reset_index(drop=True)
        for x, r in d.iterrows():
            col, hatch, name = style[r["subset"]]
            under = bool(r["underpowered"])
            if under:                                        # hollow dashed outline: cannot be mistaken for the null
                ax.bar(x, r["ba"], width=0.7, facecolor="white", edgecolor=st.TEXT2, ls="--", lw=1.4, zorder=2)
            else:
                ax.bar(x, r["ba"], width=0.7, color=col, edgecolor="white" if hatch else col, hatch=hatch, lw=1, zorder=2)
            if not under:                                    # the null is a strip beside the bar, never over it
                ax.add_patch(plt.Rectangle((x + 0.38, r["null_lo"]), 0.12, r["null_hi"] - r["null_lo"], color=st.NULL,
                                           alpha=0.8, lw=0, zorder=1))
                ax.errorbar(x, r["ba"], yerr=[[r["ba"] - r["ci_lo"]], [r["ci_hi"] - r["ba"]]], color=st.TEXT, capsize=4, zorder=3)
            txt = f"underpowered (n = {int(r['n_trials'])})" if under else f"{r['ba']:.3f}\n{_fmt_p(r['p_holm'])}"
            ax.text(x, (r["ba"] if under else r["ci_hi"]) + 0.012, txt, ha="center", va="bottom", fontsize=9, color=st.TEXT)
        ax.axhline(1 / 8, color=st.TEXT2, lw=1, ls=":")
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(["\n".join(textwrap.wrap(style[k][2], 16)) + f"\n{int(t)} trials, {int(f)} flies"
                            for k, t, f in zip(d["subset"], d["n_trials"], d["n_flies"])])
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylabel("balanced accuracy (8 odors)")
        ax.set_title(_panel_title(s, ns.get(s), width=46), loc="left")
        st.style_axes(ax)
    axes[0].set_ylim(0, max(0.6, float(sub["ci_hi"].max()) + 0.12))
    leg = _legend_handles([
        ("patch", "starved (Odor10sP testing)", dict(facecolor=st.GROUP["odor10sp"])),
        ("patch", "unstarved, pre-test (hatched //)", dict(facecolor=st.GROUP["sensitivity"], edgecolor="white", hatch="//")),
        ("patch", "unstarved, post-test (dotted ..)", dict(facecolor=st.GROUP["sensitivity"], edgecolor="white", hatch="..")),
        ("patch", "dashed hollow bar = underpowered, no p", dict(facecolor="white", edgecolor=st.TEXT2, ls="--")),
        ("patch", "grey strip beside each bar = within-fly permutation null, 95 %", dict(facecolor=st.NULL, alpha=0.8)),
        ("line", "chance (1/8)", dict(color=st.TEXT2, ls=":"))])
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.085))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.76, bottom=0.2, wspace=0.08)
    _header(fig, "Decoding accuracy by cohort and test phase (descriptive)",
            "Balanced accuracy of the primary decoder (PER + abdomen, fly-grouped folds) within each cohort and phase, "
            "95 % fly bootstrap, vs the within-fly null; p = Holm over Q_ba_by_subset.csv's tested rows. Not a starvation "
            "contrast: the cohorts differ in starvation, date, rig and protocol. Panels: Odor10sP testing + Sensitivity (D1).",
            "Odor10sP has no pre-test, so the pre-exposure panel pairs " + NOT_A_CONTRAST + ". " + ORDER_CAPTION)
    return fig


def fig_mean_traces(mt: pd.DataFrame, prim: pd.DataFrame):
    """Q8: what the decoder sees, abdomen tip distance (median) and PER (mean) per odor and set (twin axes)."""
    odors = list(dict.fromkeys(mt["odor"]))
    ns = _set_n(prim)
    a_lo, a_hi = float(mt["abd_lo"].min()), float(mt["abd_hi"].max())
    p_lo, p_hi = float(mt["per_lo"].min()), float(mt["per_hi"].max())
    pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    fig = plt.figure(figsize=(36, 15))
    gs = fig.add_gridspec(len(SETS), len(odors), left=0.04, right=0.975, top=0.82, bottom=0.09, hspace=0.95, wspace=0.55)
    tops = []
    for i, s in enumerate(SETS):
        for j, o in enumerate(odors):
            ax = fig.add_subplot(gs[i, j])
            d = mt[(mt["sensitivity_set"] == s) & (mt["odor"] == o)].sort_values("t_s")
            tw = st.twin_per_abdomen(
                ax, d["t_s"].to_numpy(), d["abd_dist_median"].to_numpy(), d["per_mean"].to_numpy(),
                abd_label="abdomen tip distance (eye units)" if j == 0 else "", per_label="PER (eye units)" if j == len(odors) - 1 else "",
                abd_band=(d["abd_lo"].to_numpy(), d["abd_hi"].to_numpy()), per_band=(d["per_lo"].to_numpy(), d["per_hi"].to_numpy()),
                abd_name="abdomen, median across trials", per_name="PER, mean across trials")
            ax.set_ylim(*pad(a_lo, a_hi))
            tw.set_ylim(*pad(p_lo, p_hi))
            st.shade_odor(ax, 10.0, label=(i == 0 and j == 0))
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            if j != 0:
                ax.set_ylabel("")
            if j != len(odors) - 1:
                tw.set_ylabel("")
            if i == len(SETS) - 1:
                ax.set_xlabel("time from odor onset (s)")
            n_t = int(d["n_trials"].iloc[0]) if len(d) else 0
            n_f = int(d["n_flies"].iloc[0]) if len(d) else 0
            ax.set_title(f"{cd.ODOR_LABELS.get(o, o)}\n{st.n_text(n_t, n_f)}", fontsize=9, loc="left")
        tops.append(gs[i, 0].get_position(fig).y1)
    fig.legend(handles=_legend_handles([
        ("line", "abdomen tip distance, median across trials (left axis)", dict(color=st.ABD, lw=1.6)),
        ("line", "PER, mean across trials (right axis)", dict(color=st.PER, lw=1.6)),
        ("patch", "odor, first 10 s", dict(facecolor=st.ODOR_SHADE))]), loc="lower center", ncol=3, frameon=False,
        fontsize=9, bbox_to_anchor=(0.5, 0.0))
    for s, y1 in zip(SETS, tops):
        fig.text(0.01, y1 + 0.045, _panel_title(s, ns.get(s), width=200).replace("\n", " · "), fontsize=11,
                 fontweight="bold", color=st.TEXT, ha="left", va="bottom")
    _header(fig, "What the decoder sees: the evoked abdomen and PER trace of each odor",
            "Abdomen tip distance = median across trials (violet, left axis); PER = mean across trials (green, right axis); "
            "bands = 95 % fly bootstrap; cohort curves pool trials. Baseline = −2..0 s before onset; shaded = odor, first 10 s. "
            "Same y-limits in all 24 panels. Rows: Odor10sP testing + Sensitivity pre / post / both (D1). The only twin-axis figure.",
            ORDER_CAPTION)
    return fig


def fig_heldout(h: pd.DataFrame, conf: pd.DataFrame, prim=None):
    """Q9: cross-validated vs transferred accuracy on the 7 odors shared with 3Oct July."""
    shared = list(dict.fromkeys(conf["true_odor"]))
    K = len(shared)
    ev = list(dict.fromkeys(h["evaluation"]))
    fig = plt.figure(figsize=(24, 15))
    gs = fig.add_gridspec(2, len(SETS) + 1, width_ratios=[1, 1, 1, 0.04], left=0.07, right=0.95, top=0.82, bottom=0.2,
                          hspace=0.62, wspace=0.25, height_ratios=[0.8, 1])
    im = None
    for i, s in enumerate(SETS):
        ax = fig.add_subplot(gs[0, i])
        d = h[h["sensitivity_set"] == s]
        for x, e in enumerate(ev):
            r = _row(d, evaluation=e)
            if r is None:
                continue
            ax.bar(x, r["ba"], width=0.6, color=st.GROUP["3oct_july"] if False else st.BOTH,
                   edgecolor="white" if x else st.BOTH, hatch="//" if x else None, zorder=2)
            ax.add_patch(plt.Rectangle((x - 0.38, r["null_lo"]), 0.76, r["null_hi"] - r["null_lo"], color=st.NULL,
                                       alpha=0.5, lw=0, zorder=1))
            ax.errorbar(x, r["ba"], yerr=[[r["ba"] - r["ba_lo"]], [r["ba_hi"] - r["ba"]]], color=st.TEXT, capsize=4, zorder=3)
            ax.text(x, r["ba_hi"] + 0.01, f"{r['ba']:.3f}\n{_fmt_p(r['p_holm'])}\n" + st.n_text(int(r["n_trials"]), int(r["n_flies"])),
                    ha="center", va="bottom", fontsize=9, color=st.TEXT)
        ax.axhline(1 / K, color=st.TEXT2, lw=1, ls=":")
        ax.set_xticks(range(len(ev)))
        ax.set_xticklabels(["cross-validated within\nOdor10sP + Sensitivity", "trained there,\ntested on 3Oct July"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, max(0.5, float(h["ba_hi"].max()) + 0.18))
        ax.set_ylabel(f"balanced accuracy ({K} shared odors)")
        ax.set_title(_panel_title(s, None, width=44), loc="left")
        st.style_axes(ax)
        ax2 = fig.add_subplot(gs[1, i])
        c = conf[conf["sensitivity_set"] == s]
        M = np.full((K, K), np.nan)
        for r in c.itertuples():
            M[shared.index(r.true_odor), shared.index(r.pred_odor)] = r.frac
        im = ax2.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="equal")
        for a in range(K):
            for b in range(K):
                if np.isfinite(M[a, b]):
                    ax2.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=9,
                             color="white" if M[a, b] > 0.5 else st.TEXT)
        ax2.set_xticks(range(K))
        ax2.set_xticklabels([cd.ODOR_LABELS.get(o, o) for o in shared], rotation=60, ha="right")
        ax2.set_yticks(range(K))
        ax2.set_yticklabels([cd.ODOR_LABELS.get(o, o) for o in shared] if i == 0 else [])
        ax2.set_xlabel("predicted odor (3Oct July)")
        if i == 0:
            ax2.set_ylabel("true odor (3Oct July)")
        ax2.tick_params(labelsize=9)
        ax2.set_title("transfer confusion, row-normalised", fontsize=10, loc="left")
    cax = fig.add_subplot(gs[1, -1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("share of the true odor's trials")
    cb.ax.tick_params(labelsize=9)
    leg = _legend_handles([
        ("patch", "cross-validated within Odor10sP + Sensitivity", dict(facecolor=st.BOTH)),
        ("patch", "trained there, tested on 3Oct July (hatched)", dict(facecolor=st.BOTH, edgecolor="white", hatch="//")),
        ("patch", NULL_NAME, dict(facecolor=st.NULL, alpha=0.5)),
        ("line", "chance (1/7)", dict(color=st.TEXT2, ls=":"))])
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.1))
    _header(fig, "Does the decoder transfer to 3Oct July?",
            "PER + abdomen logistic decoder, 7 odors shared with 3Oct July (paraffin was not given). Bars: balanced accuracy "
            "with 95 % fly bootstrap vs the null; p = Holm over Q_3oct_heldout.csv (6 rows). 3Oct July is never trained on. "
            "Panels: Odor10sP testing + Sensitivity pre / post / both (D1).",
            "3Oct July: old glue, July, starved ~27 h. Its order differs: 3-octanol is fixed at trials 1 and 8, and IAA (the July "
            "token acv, mapped by the config odor_remap) is random in trials 2-7, so the transfer cannot ride on the Nov-Dec order.")
    return fig


def figure_builders(out_dir) -> dict:
    out_dir = Path(out_dir)

    def wrap(fn, *tables, extra_prim=True):
        def make():
            with plt.rc_context(_RC):
                return fn(*[_csv(out_dir, t) for t in tables],
                          *([_csv(out_dir, "Q_primary.csv")] if extra_prim and "Q_primary.csv" not in tables else []))
        return make
    b = {FIGURES[0]: wrap(fig_accuracy, "Q_decoders.csv", "Q_primary.csv"),
         FIGURES[1]: wrap(fig_paired, "Q_paired_differences.csv", "Q_primary.csv"),
         FIGURES[2]: wrap(fig_confusion, "Q_confusion.csv"),
         FIGURES[3]: wrap(fig_recall, "Q_per_odor_recall.csv"),
         FIGURES[4]: wrap(fig_pairwise, "Q_pairwise_auc.csv"),
         FIGURES[5]: wrap(fig_time_resolved, "Q_time_resolved.csv"),
         FIGURES[6]: wrap(fig_subsets, "Q_ba_by_subset.csv"),
         FIGURES[7]: wrap(fig_mean_traces, "Q_mean_traces_by_odor.csv")}
    if all((out_dir / t).exists() for t in HELDOUT_TABLES):
        b[HELDOUT_FIGURE] = wrap(fig_heldout, *HELDOUT_TABLES, extra_prim=False)
    return b


def plot(*, out_dir=OUT, data_dir=DATA) -> list:
    global ORDER_CAPTION
    out_dir = Path(out_dir)
    q = Path(data_dir) / "Q_trials.parquet"
    ORDER_CAPTION = order_caption(pd.read_parquet(q, columns=["cohort", "date", "fly_id"]) if q.exists() else None)
    paths = [st.save(make(), out_dir / name) for name, make in figure_builders(out_dir).items()]
    print(f"[plot] {len(paths)} figures → {out_dir}", flush=True)
    return paths


# ---------------------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n-repeats", type=int, default=od.N_REPEATS)
    b.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyze")
    p = sub.add_parser("plot")
    al = sub.add_parser("all")
    al.add_argument("--n-repeats", type=int, default=od.N_REPEATS)
    for q in (a, al):
        for f in dataclasses.fields(Opts):
            if f.name != "seed" or q is a:
                q.add_argument("--" + f.name.replace("_", "-"), type=int, default=f.default)
    for q in (b, a, p, al):
        q.add_argument("--data-dir", type=Path, default=DATA)
        q.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(data_dir=args.data_dir, out_dir=args.out_dir, n_repeats=args.n_repeats, seed=args.seed)
    elif args.cmd == "plot":
        plot(out_dir=args.out_dir, data_dir=args.data_dir)
    else:
        opts = Opts(**{f.name: getattr(args, f.name, f.default) for f in dataclasses.fields(Opts)})
        if args.cmd == "all":
            build(data_dir=args.data_dir, out_dir=args.out_dir, n_repeats=args.n_repeats, seed=opts.seed)
        analyze(data_dir=args.data_dir, out_dir=args.out_dir, opts=opts)
        if args.cmd == "all":
            plot(out_dir=args.out_dir, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
