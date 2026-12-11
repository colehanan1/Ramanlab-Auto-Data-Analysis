"""Q: can the odor be told from the PER + abdomen traces, and does the abdomen add beyond the PER? (spec §14)

Decodes the 8 panel odors of the Odor10sP testing trials plus one Sensitivity set (D1: ``pre`` naive
pre-test, ``post`` post-exposure test, or ``pooled``) from the evoked window -2..+10 s around odor onset.
Fly is the unit: folds are grouped by fly, nulls permute within fly or among batches, intervals are fly
bootstraps. Leakage controls (trial position, batch, batch x trial, pre-odor state, whole-batch folds) are
reported beside every decoder, because the odor order is fixed and batch-mates share it.

This module holds pure functions; the hand-run CLI is ``scripts/analysis/per_odor_decoding.py``.
"""
from __future__ import annotations

import hashlib
import warnings
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs

FPS = cd.FPS
ONSET = cd.ONSET_FRAME
BIN_S = 0.5
EVOKED_WIN = (-2.0, 10.0)
BASELINE_WIN = (-2.0, 0.0)
PRE_WIN = (-10.0, 0.0)
SUMMARY_WINS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
SUMMARY_BIN_S = 0.1
TR_RANGE = (-5.0, 10.0)
TR_WIN_S = 1.0
TR_STEP_S = 0.5
PER_SIGNALS = ("per_eu", "per_speed")
ABD_SIGNALS = ("abd_bend_rel", "abd_dist", "tip_ap", "tip_dv", "abd_speed")
FAMILIES = {"per": PER_SIGNALS, "abdomen": ABD_SIGNALS, "both": PER_SIGNALS + ABD_SIGNALS}
LOAD_SIGNALS = FAMILIES["both"] + ("abd_bend",)
TRAIN_COHORTS = ("odor10sp", "sensitivity")
HELDOUT_COHORT = "3oct_july"
MIN_FINITE = 0.5
MIN_FLIES = 8
MIN_TRIALS = 20
C_PRIMARY = 1.0
C_GRID = (0.01, 0.1, 1.0)
N_SPLITS = 5
N_REPEATS = 10


def frames(win: tuple[float, float]) -> slice:
    """Frame slice of a (start_s, end_s) window relative to odor onset."""
    return slice(ONSET + int(round(win[0] * FPS)), ONSET + int(round(win[1] * FPS)))


def class_order(odors: Iterable[str], panel: Sequence[str]) -> list[str]:
    """Distinct odors: panel order first, any others alphabetical."""
    present = set(odors)
    return [o for o in panel if o in present] + sorted(present - set(panel))


def shared_classes(train_odors: Iterable[str], heldout_odors: Iterable[str], panel: Sequence[str]) -> list[str]:
    return class_order(set(train_odors) & set(heldout_odors), panel)


def decodable_mask(traces: Mapping[str, np.ndarray], *, signals: Sequence[str] = FAMILIES["both"],
                   min_finite: float = MIN_FINITE) -> np.ndarray:
    """True where every signal has >= min_finite finite frames in both the pre and the evoked window."""
    ok = None
    for s in signals:
        a = np.asarray(traces[s])
        for win in (PRE_WIN, EVOKED_WIN):
            f = np.isfinite(a[:, frames(win)]).mean(axis=1) >= min_finite
            ok = f if ok is None else ok & f
    return ok


def decoding_set_mask(trials: pd.DataFrame, which: str) -> np.ndarray:
    """The shared D1 selector, restricted to the decoded cohorts (3Oct July is never trained on)."""
    return (cd.contrast_set_mask(trials, which) & trials["cohort"].isin(TRAIN_COHORTS)).to_numpy()


def select_decoding_trials(trials: pd.DataFrame, ok: np.ndarray, classes: Sequence[str], *,
                           cohorts: Sequence[str] = TRAIN_COHORTS,
                           in_set: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kept rows (+ ``row`` position in ``trials``, ``y`` class index) and a table of drops with reasons."""
    n = len(trials)
    ok = np.asarray(ok, bool)
    in_set = np.ones(n, bool) if in_set is None else np.asarray(in_set, bool)
    is_cohort = trials["cohort"].isin(cohorts).to_numpy()
    in_class = trials["odor"].isin(classes).to_numpy()
    unusable = (trials["abdomen_unusable"].notna().to_numpy() if "abdomen_unusable" in trials.columns
                else np.zeros(n, bool))
    reason = np.full(n, "", dtype=object)
    alive = np.ones(n, bool)
    for name, bad in (("cohort not decoded", ~is_cohort), ("phase not in set", ~in_set),
                      ("odor not in classes", ~in_class), ("abdomen unusable", unusable),
                      ("tracking < 50 % finite", ~ok)):
        hit = alive & bad
        reason[hit] = name
        alive &= ~hit
    cols = ["cohort", "reason", "n_trials", "n_flies"]
    dropped = trials.loc[~alive, ["cohort", "fly_id"]].assign(reason=reason[~alive])
    if len(dropped):
        drops = (dropped.groupby(["cohort", "reason"]).agg(n_trials=("fly_id", "size"), n_flies=("fly_id", "nunique"))
                 .reset_index()[cols])
    else:
        drops = pd.DataFrame(columns=cols)
    pos = np.flatnonzero(alive)
    sel = trials.iloc[pos].copy()
    sel["row"] = pos
    sel["y"] = [list(classes).index(o) for o in sel["odor"]]
    return sel, drops


def odor_order_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Which odor sat at each trial number of each dataset x phase, with trial and fly counts."""
    return (trials.groupby(["cohort", "dataset", "phase", "trial_num", "odor"])
            .agg(n_trials=("fly_id", "size"), n_flies=("fly_id", "nunique")).reset_index())


def fixed_positions(trials: pd.DataFrame, *, max_positions: int = 2, min_share: float = 0.95,
                    min_flies: int = MIN_FLIES) -> pd.DataFrame:
    """Odors that sit at <= max_positions trial numbers in >= min_share of their trials (a fixed protocol slot)."""
    cols = ["cohort", "dataset", "phase", "odor", "positions", "share", "n_trials", "n_flies"]
    rows = []
    for (cohort, dataset, phase), g in trials.groupby(["cohort", "dataset", "phase"]):
        if g["fly_id"].nunique() < min_flies:
            continue
        for odor, go in g.groupby("odor"):
            counts = go["trial_num"].value_counts()
            for k in range(1, max_positions + 1):
                top = counts.iloc[:k]
                share = top.sum() / len(go)
                if share >= min_share:
                    rows.append(dict(cohort=cohort, dataset=dataset, phase=phase, odor=odor,
                                     positions=",".join(str(int(p)) for p in sorted(top.index)), share=float(share),
                                     n_trials=len(go), n_flies=go["fly_id"].nunique()))
                    break
    return pd.DataFrame(rows, columns=cols)


def meets_floor(n_trials: int, n_flies: int) -> bool:
    """Sample-size floor: estimate and test a cell only with >= 8 flies and >= 20 trials."""
    return n_flies >= MIN_FLIES and n_trials >= MIN_TRIALS


# ---- feature matrices ---------------------------------------------------------------------------------

def _nanmedian_rows(A: np.ndarray) -> np.ndarray:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(A, axis=1)


def binned(A: np.ndarray, win: tuple[float, float], *, bin_s: float = BIN_S,
           baseline: tuple[float, float] | None = BASELINE_WIN) -> np.ndarray:
    """(n, n_bins) NaN-means of ``bin_s`` bins over ``win``; each row first has its own NaN-median over
    ``baseline`` subtracted (none when ``baseline`` is None)."""
    from per_analysis import abdomen_odor
    A = np.asarray(A, float)
    if baseline is not None:
        A = A - _nanmedian_rows(A[:, frames(baseline)])[:, None]
    return abdomen_odor.bin_rows(A[:, frames(win)], int(round(bin_s * FPS)), "mean")


def _bin_names(sig: str, win: tuple[float, float], bin_s: float, n: int) -> list[str]:
    return [f"{sig}@{win[0] + i * bin_s:+.1f}s" for i in range(n)]


def feature_matrix(traces: Mapping[str, np.ndarray], signals: Sequence[str],
                   win: tuple[float, float] = EVOKED_WIN, *,
                   baseline: tuple[float, float] | None = BASELINE_WIN,
                   bin_s: float = BIN_S) -> tuple[np.ndarray, list[str]]:
    """Binned evoked features, signals side by side: float32 matrix and column names."""
    blocks, names = [], []
    for sig in signals:
        B = binned(traces[sig], win, bin_s=bin_s, baseline=baseline)
        blocks.append(B)
        names += _bin_names(sig, win, bin_s, B.shape[1])
    return np.hstack(blocks).astype(np.float32), names


def summary_matrix(traces: Mapping[str, np.ndarray], signals: Sequence[str], *,
                   windows: Sequence[tuple[float, float]] = SUMMARY_WINS,
                   baseline: tuple[float, float] | None = BASELINE_WIN) -> tuple[np.ndarray, list[str]]:
    """Per signal and window: peak_pos, peak_neg, latency_s, area, on 0.1 s bins (baseline-subtracted)."""
    import warnings
    cols, names = [], []
    for sig in signals:
        for a, b in windows:
            B = binned(traces[sig], (a, b), bin_s=SUMMARY_BIN_S, baseline=baseline)
            finite = np.isfinite(B)
            any_ok = finite.any(axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pos = np.nanmax(B, axis=1)
                neg = np.nanmin(B, axis=1)
                area = np.nanmean(B, axis=1) * (b - a)
            idx = np.argmax(np.where(finite, np.abs(B), -1.0), axis=1)
            lat = np.where(any_ok, a + (idx + 0.5) * SUMMARY_BIN_S, np.nan)
            for stat, v in (("peak_pos", pos), ("peak_neg", neg), ("latency_s", lat), ("area", area)):
                cols.append(np.where(any_ok, v, np.nan))
                names.append(f"{sig}|{a:g}-{b:g}s|{stat}")
    return np.column_stack(cols).astype(np.float32), names


def pre_odor_matrix(traces: Mapping[str, np.ndarray], trials: pd.DataFrame,
                    signals: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Leakage control: -10..0 s bins (no baseline subtraction) plus resting levels. Nothing at or after onset."""
    X, names = feature_matrix(traces, signals, PRE_WIN, baseline=None)
    blocks, extra = [X], list(names)
    if any(s in PER_SIGNALS for s in signals):
        blocks.append(trials["rest_per_eu"].to_numpy(float)[:, None].astype(np.float32))
        extra.append("rest_per_eu")
    if "abd_bend_rel" in signals:
        d = np.asarray(traces["abd_bend"], float)[:, :ONSET] - np.asarray(traces["abd_bend_rel"], float)[:, :ONSET]
        blocks.append(_nanmedian_rows(d)[:, None].astype(np.float32))
        extra.append("rest_bend_deg")
    return np.hstack(blocks), extra


def position_values(trials: pd.DataFrame, *, by: str = "protocol") -> np.ndarray:
    """Position labels per trial: protocol (dataset|phase|trial_num), session (trial_pos) or batch_trial."""
    if by == "protocol":
        v = trials["dataset"].astype(str) + "|" + trials["phase"].astype(str) + "|" + trials["trial_num"].astype(str)
    elif by == "session":
        v = trials["trial_pos"].astype(str)
    elif by == "batch_trial":
        v = (trials["dataset"].astype(str) + "|" + trials["batch"].astype(str) + "|"
             + trials["phase"].astype(str) + "|" + trials["trial_num"].astype(str))
    else:
        raise ValueError(f"unknown position kind {by!r}")
    return v.to_numpy(dtype=object)


def batch_values(trials: pd.DataFrame) -> np.ndarray:
    """``dataset/batch`` per trial."""
    return (trials["dataset"].astype(str) + "/" + trials["batch"].astype(str)).to_numpy(dtype=object)


def onehot_matrix(values) -> tuple[np.ndarray, list[str]]:
    """One-hot columns in sorted order of the distinct values."""
    values = np.asarray(values, dtype=object)
    names = sorted(set(values.tolist()))
    pos = {n: i for i, n in enumerate(names)}
    X = np.zeros((len(values), len(names)), np.float32)
    X[np.arange(len(values)), [pos[v] for v in values]] = 1.0
    return X, names


def tr_windows(range_s: tuple[float, float] = TR_RANGE, win_s: float = TR_WIN_S,
               step_s: float = TR_STEP_S) -> list[tuple[float, float]]:
    """Sliding windows (start, end) in s from onset, each fully inside ``range_s``."""
    out, a = [], range_s[0]
    while a + win_s <= range_s[1] + 1e-9:
        out.append((round(a, 6), round(a + win_s, 6)))
        a += step_s
    return out


def select_columns(names: Sequence[str], signals: Sequence[str], win: tuple[float, float]) -> np.ndarray:
    """Indices of ``signals``' binned columns whose bin start lies in [win[0], win[1])."""
    out = []
    for i, n in enumerate(names):
        sig, _, start = n.partition("@")
        if sig in signals and start.endswith("s") and win[0] - 1e-9 <= float(start[:-1]) < win[1] - 1e-9:
            out.append(i)
    return np.asarray(out, dtype=int)


# --------------------------------------------------------------------------------------- metrics

def confusion_counts(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(K, K) int counts, rows = true class, columns = predicted class."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    return np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def recall_per_class(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(K,) recall per class; NaN where the class is absent from ``y``."""
    cm = confusion_counts(y, pred, n_classes)
    n = cm.sum(axis=1).astype(float)
    out = np.full(n_classes, np.nan)
    present = n > 0
    out[present] = np.diag(cm)[present] / n[present]
    return out


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Mean recall over the classes present in ``y``."""
    r = recall_per_class(y, pred, n_classes)
    return float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))          # average ranks for ties
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n0))


def pairwise_auc(y: np.ndarray, proba: np.ndarray, n_classes: int) -> np.ndarray:
    """(K, K) symmetric one-vs-one AUC of p_a / (p_a + p_b) on the trials of odors a and b.

    0.5 = indistinguishable; NaN on the diagonal and for pairs with an absent odor.
    """
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    out = np.full((n_classes, n_classes), np.nan)
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            sel = (y == a) | (y == b)
            if not ((y == a).any() and (y == b).any()):
                continue
            pa, pb = proba[sel, a], proba[sel, b]
            den = pa + pb
            s = np.where(den > 0, pa / np.where(den > 0, den, 1.0), 0.5)
            ys = y[sel]
            out[a, b] = out[b, a] = _auc(s[ys == a], s[ys == b])
    return out


def decoder_metrics(y: np.ndarray, P: np.ndarray, n_classes: int, *,
                    subsets: Mapping[str, np.ndarray] | None = None) -> dict:
    """Metrics of out-of-fold probabilities ``P`` (R, n, K): BA and recall are means over repeats,
    the confusion matrix is summed over repeats, pairwise AUC uses the repeat-mean probabilities."""
    P = np.asarray(P, dtype=float)
    y = np.asarray(y)
    preds = P.argmax(axis=2)
    out: dict = {
        "ba": float(np.mean([balanced_accuracy(y, p, n_classes) for p in preds])),
        "recall": np.nanmean(np.stack([recall_per_class(y, p, n_classes) for p in preds]), axis=0),
        "pair_auc": pairwise_auc(y, P.mean(axis=0), n_classes),
        "confusion": sum(confusion_counts(y, p, n_classes) for p in preds),
    }
    for name, mask in (subsets or {}).items():
        m = np.asarray(mask, dtype=bool)
        out[f"ba_{name}"] = (float(np.mean([balanced_accuracy(y[m], p[m], n_classes) for p in preds]))
                             if m.any() else float("nan"))
    return out


# ---- folds, models, out-of-fold probabilities (Task 4) -------------------------------------------------
def make_folds(y: np.ndarray, groups: np.ndarray, *, n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS,
               seed: int = 0) -> np.ndarray:
    """(R, n) int16 test-fold ids; every fly sits in exactly one test fold per repeat."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y)
    out = np.full((n_repeats, len(y)), -1, dtype=np.int16)
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (_, test) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            out[r, test] = k
    return out


def batch_folds(batches: np.ndarray, *, n_splits: int = 10) -> np.ndarray:
    """(1, n) int16 test-fold ids that hold whole batches out."""
    from sklearn.model_selection import GroupKFold
    batches = np.asarray(batches)
    k = min(n_splits, len(np.unique(batches)))
    out = np.full((1, len(batches)), -1, dtype=np.int16)
    for i, (_, test) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(batches)), groups=batches)):
        out[0, test] = i
    return out


def assert_grouped(fold_ids: np.ndarray, groups: np.ndarray) -> None:
    """Every trial has a fold, and no fly sits in two test folds of one repeat."""
    F = np.atleast_2d(fold_ids)
    groups = np.asarray(groups)
    assert F.shape[1] == len(groups), "fold ids and groups differ in length"
    for r, row in enumerate(F):
        assert (row >= 0).all(), f"repeat {r}: a trial has no fold"
        n_folds = pd.Series(row).groupby(groups).nunique()
        bad = n_folds[n_folds > 1]
        assert bad.empty, f"repeat {r}: fly {bad.index[0]} sits in {int(bad.iloc[0])} test folds"


def array_hash(a: np.ndarray) -> str:
    """sha1 of dtype, shape and bytes: fold, feature and label fingerprints."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha1()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def assert_same_folds(hashes: Mapping[str, str]) -> None:
    """Paired feature-set comparisons must run on identical folds."""
    if len(set(hashes.values())) > 1:
        raise AssertionError("fold hashes differ between variants: "
                             + ", ".join(f"{k}={v[:8]}" for k, v in sorted(hashes.items())))


def make_model(name: str, *, C: float = C_PRIMARY, seed: int = 0, n_jobs: int = 1):
    if name == "logistic":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=n_jobs)
    raise ValueError(f"unknown model {name!r}")


def _fit_predict(name: str, Xtr, ytr, Xte, *, n_classes: int, C: float, seed: int, n_jobs: int) -> np.ndarray:
    """Probabilities (n_test, K); a class absent from the training fold gets 0."""
    model = make_model(name, C=C, seed=seed, n_jobs=n_jobs)
    out = np.zeros((len(Xte), n_classes), dtype=np.float32)
    if name == "logistic":
        model.fit(Xtr, ytr)
        out[:, model.classes_.astype(int)] = model.predict_proba(Xte)
        return out
    from sklearn.utils.class_weight import compute_sample_weight
    classes, enc = np.unique(ytr, return_inverse=True)       # xgboost needs contiguous labels
    if len(classes) < 2:
        out[:, classes.astype(int)] = 1.0
        return out
    model.fit(Xtr, enc, sample_weight=compute_sample_weight("balanced", enc))
    out[:, classes.astype(int)] = model.predict_proba(Xte)
    return out


def oof_proba(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, model: str, *, n_classes: int,
              C: float = C_PRIMARY, seed: int = 0, repeats: Sequence[int] | None = None,
              n_jobs: int = 1) -> np.ndarray:
    """Out-of-fold class probabilities (len(repeats), n, K) float32."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    F = np.atleast_2d(fold_ids)
    reps = list(range(F.shape[0])) if repeats is None else list(repeats)
    P = np.zeros((len(reps), len(y), n_classes), dtype=np.float32)
    for i, r in enumerate(reps):
        for k in np.unique(F[r]):
            test = F[r] == k
            P[i, test] = _fit_predict(model, X[~test], y[~test], X[test], n_classes=n_classes, C=C,
                                      seed=seed + r, n_jobs=n_jobs)
    return P


# ---- fly-bootstrap intervals and paired differences (Task 5) -------------------------------------------
def _hier_boot(score_of_idx, n: int, groups, n_boot: int, seed: int) -> np.ndarray:
    """``fly_stats.hier_bootstrap`` applied to a score of resampled trial indices (flies, then trials)."""
    stat = lambda x, axis=0: score_of_idx(np.asarray(x).astype(np.int64))   # noqa: E731
    return fs.hier_bootstrap(np.arange(n, dtype=float), groups, stat=stat, n_boot=n_boot, seed=seed)


def boot_metric(y: np.ndarray, P: np.ndarray, groups, *, what: str = "ba", n_classes: int,
                n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Score of each fly-bootstrap resample, averaged over repeats: (n_boot,) for ``"ba"``,
    (n_boot, K) for ``"recall"``, (n_boot, K, K) for ``"pair_auc"`` (the repeat-mean probabilities)."""
    if what not in ("ba", "recall", "pair_auc"):
        raise ValueError(f"unknown what={what!r}; expected 'ba', 'recall' or 'pair_auc'")
    y = np.asarray(y)
    P = np.asarray(P, dtype=float)
    preds = P.argmax(axis=2)
    Pm = P.mean(axis=0)
    if what == "ba":
        def score(i):
            return np.mean([balanced_accuracy(y[i], p[i], n_classes) for p in preds])
    elif what == "recall":
        def score(i):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(np.stack([recall_per_class(y[i], p[i], n_classes) for p in preds]), axis=0)
    else:
        def score(i):
            return pairwise_auc(y[i], Pm[i], n_classes)
    return _hier_boot(score, len(y), groups, n_boot, seed)


def paired_diff_boot(y: np.ndarray, P_a: np.ndarray, P_b: np.ndarray, groups, *, n_classes: int,
                     n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """(n_boot,) BA(b) - BA(a) on the same resampled trials (fly, then trial)."""
    y = np.asarray(y)
    pa = np.asarray(P_a, dtype=float).argmax(axis=2)
    pb = np.asarray(P_b, dtype=float).argmax(axis=2)

    def score(i):
        return (np.mean([balanced_accuracy(y[i], p[i], n_classes) for p in pb])
                - np.mean([balanced_accuracy(y[i], p[i], n_classes) for p in pa]))
    return _hier_boot(score, len(y), groups, n_boot, seed)


def interval(boot: np.ndarray, level: float = 0.95) -> tuple:
    """Percentile interval of ``boot`` along axis 0 (NaNs ignored; all-NaN columns give NaN)."""
    a = 50.0 * (1.0 - level)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(np.asarray(boot, dtype=float), [a, 100.0 - a], axis=0)
    return lo, hi


def excess_summary(obs_diff: float, boot: np.ndarray, *, level: float = 0.95) -> dict:
    """Observed difference, its interval, ``p_boot`` (share of resamples <= 0) and whether it beats zero."""
    boot = np.asarray(boot, dtype=float)
    boot = boot[np.isfinite(boot)]
    lo, hi = interval(boot, level)
    return {"diff": float(obs_diff), "lo": float(lo), "hi": float(hi),
            "p_boot": float(np.mean(boot <= 0)) if boot.size else float("nan"),
            "beats": bool(lo > 0)}


# ---- checkpointed permutation null (Task 6) ------------------------------------------------------------
def permute_within(y: np.ndarray, blocks: np.ndarray, rng: np.random.Generator, *, units=None) -> np.ndarray:
    """Shuffle labels among the trials sharing a ``blocks`` value (fly id: the within-fly null).

    With ``units`` (e.g. batches), each unit's single label in a block is shuffled among that block's
    units and every trial of a unit takes the unit's new label (batch-consistent position null)."""
    y = np.asarray(y)
    blocks = np.asarray(blocks)
    out = y.copy()
    for b in pd.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        if units is None:
            out[idx] = y[idx][rng.permutation(len(idx))]
            continue
        u = np.asarray(units)[idx]
        names = list(pd.unique(u))
        labels = []
        for name in names:
            vals = np.unique(y[idx][u == name])
            if len(vals) != 1:
                raise ValueError(f"unit {name!r} holds {len(vals)} labels in block {b!r}")
            labels.append(vals[0])
        new = np.asarray(labels)[rng.permutation(len(names))]
        for name, lab in zip(names, new):
            out[idx[u == name]] = lab
    return out


def perm_p(obs, null):
    """(1 + #null >= obs) / (1 + n_null); NaN where ``obs`` is NaN."""
    null = np.asarray(null, dtype=float)
    obs_a = np.asarray(obs, dtype=float)
    p = (1 + (null >= obs_a).sum(axis=0)) / (1 + len(null))
    p = np.where(np.isnan(obs_a), np.nan, p)
    return float(p) if np.ndim(p) == 0 else p


_PW: dict = {}


def _perm_init(state: dict) -> None:
    _PW.clear()
    _PW.update(state)
    try:
        from threadpoolctl import threadpool_limits
        _PW["_tp"] = threadpool_limits(1)
    except Exception:                                   # pragma: no cover - threadpoolctl is optional
        pass


def _one_perm(i: int, s: dict) -> dict:
    yp = permute_within(s["y"], s["blocks"], np.random.default_rng([s["seed"], i]), units=s["units"])
    P = oof_proba(s["X"], yp, s["fold_ids"], s["model"], n_classes=s["n_classes"], C=s["C"],
                  seed=s["seed"], repeats=s["repeats"], n_jobs=1)
    return decoder_metrics(yp, P, s["n_classes"], subsets=s["subsets"])


def _perm_chunk(idx: list) -> list:
    return [_one_perm(i, _PW) for i in idx]


def _stack(res: list, names: list) -> dict:
    out = {"ba": np.array([r["ba"] for r in res], dtype=float),
           "recall": np.array([r["recall"] for r in res], dtype=float),
           "pair_auc": np.array([r["pair_auc"] for r in res], dtype=float)}
    for n in names:
        out[f"ba_{n}"] = np.array([r[f"ba_{n}"] for r in res], dtype=float)
    return out


def perm_null(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, model: str, *, blocks: np.ndarray,
              units=None, n_classes: int, n_perm: int, seed: int = 0, C: float = C_PRIMARY,
              repeats: Sequence[int] | None = None, subsets: Mapping[str, np.ndarray] | None = None,
              checkpoint=None, chunk: int = 25, workers: int = 1, label: str = "") -> dict:
    """Null distribution of BA / recall / pairwise AUC under permuted labels, folds fixed.

    Permutation i draws from ``default_rng([seed, i])``, so chunked, resumed and parallel runs agree.
    ``checkpoint`` (an .npz path) is written after every chunk and reused only when its meta matches."""
    import json
    import os
    import time
    from pathlib import Path

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    F = np.atleast_2d(fold_ids)
    reps = list(range(F.shape[0])) if repeats is None else list(repeats)
    subsets = {k: np.asarray(v, dtype=bool) for k, v in (subsets or {}).items()}
    names = sorted(subsets)
    meta = json.dumps({
        "X": array_hash(X), "y": array_hash(y), "blocks": array_hash(np.asarray(blocks).astype(str)),
        "units": None if units is None else array_hash(np.asarray(units).astype(str)),
        "folds": array_hash(F[reps]), "model": model, "C": float(C), "seed": int(seed), "repeats": reps,
        "subsets": {k: array_hash(subsets[k]) for k in names}, "n_classes": int(n_classes)}, sort_keys=True)

    done: list = []
    ck = Path(checkpoint) if checkpoint is not None else None
    if ck is not None and ck.exists():
        try:
            with np.load(ck, allow_pickle=False) as z:
                if str(z["meta"]) == meta:
                    stored = {k: z[k] for k in z.files if k != "meta"}
                    n_done = len(stored["ba"])
                    done = [{"ba": stored["ba"][j], "recall": stored["recall"][j], "pair_auc": stored["pair_auc"][j],
                             **{f"ba_{n}": stored[f"ba_{n}"][j] for n in names}} for j in range(n_done)]
                else:
                    print(f"[perm] {label}: checkpoint stale, restarting")
        except Exception:
            print(f"[perm] {label}: checkpoint stale, restarting")
    if len(done) >= n_perm:
        return _stack(done[:n_perm], names)

    state = {"X": X, "y": y, "blocks": np.asarray(blocks), "units": None if units is None else np.asarray(units),
             "fold_ids": F, "model": model, "n_classes": n_classes, "C": C, "seed": seed,
             "repeats": reps, "subsets": subsets}
    ex = None
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_perm_init, initargs=(state,))
    else:
        _perm_init(state)
    t0, start = time.time(), len(done)
    try:
        while len(done) < n_perm:
            lo = len(done)
            idx = list(range(lo, min(lo + chunk, n_perm)))
            if ex is None:
                res = _perm_chunk(idx)
            else:
                parts = [idx[k::workers] for k in range(workers) if idx[k::workers]]
                outs = list(ex.map(_perm_chunk, parts))
                res = [None] * len(idx)
                for k, o in enumerate(outs):
                    for j, r in enumerate(o):
                        res[k + j * workers] = r
            done.extend(res)
            if ck is not None:
                st = _stack(done, names)
                tmp = ck.with_name(ck.stem + ".tmp.npz")
                ck.parent.mkdir(parents=True, exist_ok=True)
                np.savez(tmp, meta=np.array(meta), **st)
                os.replace(tmp, ck)
            el = (time.time() - t0) / 60
            eta = el / max(len(done) - start, 1) * (n_perm - len(done))
            print(f"[perm] {label} {len(done)}/{n_perm} · {el:.1f} min · ETA {eta:.1f} min", flush=True)
    finally:
        if ex is not None:
            ex.shutdown()
    return _stack(done, names)


# ---- leakage controls, time-resolved decoding and held-out evaluation (Task 7) -------------------------
REQUIRED_CONTROLS = ("pre_both_logistic", "pre_per_logistic", "pre_abdomen_logistic", "position_logistic",
                     "position_protocol_logistic", "batch_logistic", "batch_position_logistic",
                     "both_binned_logistic_batchcv", "pre_both_logistic_batchcv",
                     "both_binned_logistic_vs_position_null")


def assert_leakage_controls(table: pd.DataFrame) -> None:
    """Raise AssertionError naming any required control that is missing or has a NaN ``ba``.

    With a ``sensitivity_set`` column the check runs per set and the message starts with the set."""
    if "sensitivity_set" in table.columns:
        parts = [(str(s), g) for s, g in table.groupby("sensitivity_set", sort=False)]
    else:
        parts = [(None, table)]
    problems = []
    for name, part in parts:
        ba = part.groupby("variant")["ba"].apply(lambda v: bool(np.isfinite(v.astype(float)).any()))
        bad = [c for c in REQUIRED_CONTROLS if c not in ba.index or not ba[c]]
        if bad:
            problems.append((f"{name}: " if name is not None else "") + f"leakage controls missing or NaN: {', '.join(bad)}")
    assert not problems, "; ".join(problems)


def time_resolved(X: np.ndarray, names: Sequence[str], y: np.ndarray, groups: np.ndarray, fold_ids: np.ndarray, *,
                  n_classes: int, signals: Sequence[str], windows: Sequence[tuple[float, float]] | None = None,
                  model: str = "logistic", C: float = C_PRIMARY, n_boot: int = 500, n_perm: int = 0,
                  checkpoint_dir=None, label: str = "tr", workers: int = 1, seed: int = 0) -> pd.DataFrame:
    """Decode from each sliding window of ``X`` (baseline-free bins over the whole range), same folds throughout.

    One row per window: start_s, end_s, center_s, ba, ba_lo, ba_hi; with ``n_perm`` > 0 also the
    within-fly null's median / 2.5 / 97.5 percentiles (checkpointed per window under ``checkpoint_dir``)."""
    from pathlib import Path
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    wins = tr_windows() if windows is None else list(windows)
    rows = []
    for i, win in enumerate(wins):
        cols = select_columns(names, signals, win)
        if len(cols) == 0:
            raise ValueError(f"no columns for signals {tuple(signals)} in window {win}")
        Xw = X[:, cols]
        P = oof_proba(Xw, y, fold_ids, model, n_classes=n_classes, C=C, seed=seed)
        m = decoder_metrics(y, P, n_classes)
        lo, hi = interval(boot_metric(y, P, groups, what="ba", n_classes=n_classes, n_boot=n_boot, seed=seed))
        row = {"start_s": win[0], "end_s": win[1], "center_s": (win[0] + win[1]) / 2, "ba": m["ba"],
               "ba_lo": float(lo), "ba_hi": float(hi)}
        if n_perm > 0:
            ck = None if checkpoint_dir is None else Path(checkpoint_dir) / f"perm_{label}_{i:02d}.npz"
            null = perm_null(Xw, y, fold_ids, model, blocks=groups, n_classes=n_classes, n_perm=n_perm, seed=seed,
                             C=C, checkpoint=ck, workers=workers, label=f"{label}[{i}]")
            nl, nh = np.percentile(null["ba"], [2.5, 97.5])
            row.update(null_median=float(np.median(null["ba"])), null_lo=float(nl), null_hi=float(nh), n_perm=n_perm)
        rows.append(row)
    return pd.DataFrame(rows)


def heldout_eval(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
                 groups_test: np.ndarray, *, n_classes: int, model: str = "logistic", C: float = C_PRIMARY,
                 n_perm: int = 1000, n_boot: int = 2000, seed: int = 0) -> dict:
    """Fit once on the training trials, score a population never trained on (3Oct July).

    Null: the test labels permuted within test fly against the fixed predictions; interval: fly bootstrap."""
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)
    P = _fit_predict(model, np.asarray(X_train, float), y_train, np.asarray(X_test, float), n_classes=n_classes,
                     C=C, seed=seed, n_jobs=1)
    pred = P.argmax(axis=1)
    ba = balanced_accuracy(y_test, pred, n_classes)
    rng = np.random.default_rng([seed, 7919])
    null = np.array([balanced_accuracy(permute_within(y_test, groups_test, rng), pred, n_classes)
                     for _ in range(n_perm)], dtype=float)
    lo, hi = interval(boot_metric(y_test, P[None], groups_test, what="ba", n_classes=n_classes,
                                  n_boot=n_boot, seed=seed))
    nlo, nhi = np.percentile(null, [2.5, 97.5]) if n_perm else (np.nan, np.nan)
    return {"ba": ba, "ba_lo": float(lo), "ba_hi": float(hi), "null": null,
            "null_median": float(np.median(null)) if n_perm else float("nan"),
            "null_lo": float(nlo), "null_hi": float(nhi),
            "p": perm_p(ba, null) if n_perm else float("nan"),
            "recall": recall_per_class(y_test, pred, n_classes),
            "confusion": confusion_counts(y_test, pred, n_classes), "proba": P,
            "n_trials": int(len(y_test)), "n_flies": int(len(pd.unique(np.asarray(groups_test))))}
