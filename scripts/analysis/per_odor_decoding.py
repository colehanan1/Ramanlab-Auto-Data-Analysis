#!/usr/bin/env python3
"""Q (spec §14): can the odor be told from the PER + abdomen traces, and does the abdomen add beyond the PER?

Hand-run. Heavy real-data runs go through scripts/analysis/run_heavy.sh (checkpointed; re-running continues).

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_odor_decoding.py build   [--n-repeats 10] [--seed 0]
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_odor_decoding.py analyze [--workers 4 --n-perm-primary 1000 ...]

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
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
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


# ---------------------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n-repeats", type=int, default=od.N_REPEATS)
    b.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyze")
    for f in dataclasses.fields(Opts):
        a.add_argument("--" + f.name.replace("_", "-"), type=int, default=f.default)
    for p in (b, a):
        p.add_argument("--data-dir", type=Path, default=DATA)
        p.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(data_dir=args.data_dir, out_dir=args.out_dir, n_repeats=args.n_repeats, seed=args.seed)
    else:
        opts = Opts(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Opts)})
        analyze(data_dir=args.data_dir, out_dir=args.out_dir, opts=opts)


if __name__ == "__main__":
    main()
