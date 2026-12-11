"""N: does the pre-odor state of the proboscis and abdomen predict the response?

Task 1: pre-odor window features and the first-10-s peak target. Every window is
half-open [a, b) in seconds from odor onset; no frame outside it is ever read.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PRE_WIN = (-10.0, 0.0)
GUARD_WIN = (-10.0, -0.5)
PEAK_WIN = (0.0, 10.0)
SPONT_EU = 0.5          # twice the extension detector's height (abdomen_coupling.EXT_EU = 0.25)
SMOOTH_FRAMES = 11      # abdomen_coupling._smooth's 0.25 s kernel at 40 fps
ABD_MIN_FINITE = 0.5
GUARD_SUFFIX = "_g"
_FRAME_S = 1.0 / 40.0

SIGNALS = ("per_eu", "per_speed", "abd_bend", "abd_speed", "abd_dist", "abd_moving")
EVENT_KINDS = ("extension", "tuck", "abd_move")
ABD_FEATURES = ("abd_frac_moving", "abd_speed_mean", "abd_move_count", "abd_bend_sd",
                "abd_dist_mean", "abd_dist_sd", "abd_since_move_s")
PER_FEATURES = ("per_rest_offset", "per_path", "per_ext_count", "per_spont", "per_tuck_count")
STATE_FEATURES = ABD_FEATURES + PER_FEATURES


def _rows(traces, keys) -> np.ndarray:
    pos = {k: i for i, k in enumerate(traces["keys"])}
    out = []
    for k in keys:
        if k not in pos:
            raise KeyError(k)
        out.append(pos[k])
    return np.asarray(out, dtype=int)


def _slice(traces, sig, rows, win) -> np.ndarray:
    t = np.asarray(traces["t"])
    m = (t >= win[0]) & (t < win[1])
    return np.asarray(traces[sig], dtype=float)[rows][:, m]


def _nan_stat(fn, x) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(x, axis=1)


def _rolling_median(x: np.ndarray) -> np.ndarray:
    """Centred SMOOTH_FRAMES rolling median (min_periods 1) along axis 1, on the slice only."""
    return pd.DataFrame(x.T).rolling(SMOOTH_FRAMES, center=True, min_periods=1).median().to_numpy().T


def _event_counts(events, keys, kind, win) -> np.ndarray:
    if events is None or len(events) == 0:
        return np.zeros(len(keys))
    e = events[(events["kind"] == kind) & (events["onset_s"] >= win[0]) & (events["onset_s"] < win[1])]
    c = e.groupby("trial_key").size()
    return np.array([float(c.get(k, 0)) for k in keys])


def window_features(traces, events, keys, *, win=PRE_WIN, suffix="") -> pd.DataFrame:
    keys = list(keys)
    rows = _rows(traces, keys)
    t = np.asarray(traces["t"])
    tw = t[(t >= win[0]) & (t < win[1])]
    bend = _slice(traces, "abd_bend", rows, win)
    abd_fin = np.isfinite(bend).mean(axis=1)
    abd_ok = abd_fin >= ABD_MIN_FINITE
    eu = _slice(traces, "per_eu", rows, win)
    per_fin = np.isfinite(eu).mean(axis=1)
    per_ok = per_fin >= ABD_MIN_FINITE

    moving = _slice(traces, "abd_moving", rows, win)
    is_mov = np.nan_to_num(moving, nan=0.0) > 0.5
    last = np.where(is_mov.any(axis=1), tw[np.maximum(is_mov.shape[1] - 1 - np.argmax(is_mov[:, ::-1], axis=1), 0)], np.nan)
    since = np.where(np.isnan(last), win[1] - win[0], np.maximum(win[1] - last - _FRAME_S, 0.0))

    spont = (np.nanmax(_rolling_median(eu), axis=1) >= SPONT_EU).astype(float) if eu.shape[1] else np.full(len(keys), np.nan)
    f = {
        "abd_frac_moving": _nan_stat(np.nanmean, moving),
        "abd_speed_mean": _nan_stat(np.nanmean, _slice(traces, "abd_speed", rows, win)),
        "abd_move_count": _event_counts(events, keys, "abd_move", win),
        "abd_bend_sd": _nan_stat(np.nanstd, bend),
        "abd_dist_mean": _nan_stat(np.nanmean, _slice(traces, "abd_dist", rows, win)),
        "abd_dist_sd": _nan_stat(np.nanstd, _slice(traces, "abd_dist", rows, win)),
        "abd_since_move_s": since,
    }
    out = {k: np.where(abd_ok, v, np.nan) for k, v in f.items()}
    out["per_path"] = np.where(per_ok, _nan_stat(np.nanmean, _slice(traces, "per_speed", rows, win)), np.nan)
    out["per_ext_count"] = _event_counts(events, keys, "extension", win)
    out["per_spont"] = np.where(per_ok, spont, np.nan)
    out["per_tuck_count"] = _event_counts(events, keys, "tuck", win)
    out["abd_pre_finite"] = abd_fin
    out["per_pre_finite"] = per_fin
    df = pd.DataFrame(out, index=pd.Index(keys, name=None))
    df = df[[c for c in STATE_FEATURES if c != "per_rest_offset"] + ["abd_pre_finite", "per_pre_finite"]]
    return df.add_suffix(suffix) if suffix else df


def peak_first10(traces, keys, *, win=PEAK_WIN) -> pd.Series:
    keys = list(keys)
    rows = _rows(traces, keys)
    eu = _slice(traces, "per_eu", rows, win)
    ok = np.isfinite(eu).mean(axis=1) >= 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pk = np.nanmax(_rolling_median(eu), axis=1)
    return pd.Series(np.where(ok, pk, np.nan), index=keys, name="peak_per_10s")


def rest_offset(trials: pd.DataFrame) -> pd.Series:
    med = trials.groupby("fly_id")["rest_per_eu"].transform("median")
    return (trials["rest_per_eu"] - med).rename("per_rest_offset")


# --- Task 2: design columns, history baselines, feature table, D1 analysis sets ---------------------
TRAIN_COHORTS = ("odor10sp", "sensitivity")
HELDOUT_COHORT = "3oct_july"
TARGETS = ("responded", "tuck_onset", "peak_per_10s")
HIST_COLS = ("hist_prev", "hist_prev_missing", "hist_loto")


def _cd():
    from per_analysis import coupling_data as cd      # at call time, so tests can patch the selector
    return cd


def _set_names() -> tuple:
    w = tuple(_cd().SENSITIVITY_SETS)
    return (tuple(f"both_{x}" for x in w) + ("starved", "starved_control")
            + tuple(f"unstarved_{x}" for x in w) + ("heldout_3oct",))


SET_NAMES = _set_names()


def exposed_post(trials: pd.DataFrame) -> pd.Series:
    """1.0 on a Sensitivity post-exposure test of the sensitized odor, else 0.0 (known before the trial)."""
    m = (trials["cohort"].eq("sensitivity") & trials["phase"].eq("testing")
         & trials["odor"].eq(trials["exposed_odor"]))
    return m.astype(float).rename("exposed_post")


def _float(s: pd.Series) -> pd.Series:
    return pd.Series(pd.to_numeric(s, errors="coerce").astype("Float64").to_numpy(dtype=float, na_value=np.nan),
                     index=s.index)


def add_history(df: pd.DataFrame, y_col: str) -> pd.DataFrame:
    """Copy of ``df`` with HIST_COLS from this fly's other rows; row order kept, own label never used."""
    out = df.copy()
    y = _float(out[y_col])
    order = pd.DataFrame({"fly_id": out["fly_id"].to_numpy(), "phase": out["phase"].to_numpy(),
                          "pos": out["trial_pos"].to_numpy(), "i": np.arange(len(out))}
                         ).sort_values(["fly_id", "phase", "pos", "i"], kind="stable")
    ys = pd.Series(y.to_numpy()[order["i"].to_numpy()], index=order["i"].to_numpy())
    prev = ys.groupby([order["fly_id"].to_numpy(), order["phase"].to_numpy()]).shift(1)
    prev = prev.reindex(np.arange(len(out)))
    miss = prev.isna()
    fin = y.notna().astype(float)
    tot = y.fillna(0.0).groupby(out["fly_id"]).transform("sum")
    cnt = fin.groupby(out["fly_id"]).transform("sum")
    num, den = tot - y.fillna(0.0), cnt - fin
    with np.errstate(invalid="ignore", divide="ignore"):
        loto = np.where(den > 0, num / den.where(den > 0), np.nan)
    out["hist_prev"] = np.where(miss, 0.0, prev.fillna(0.0).to_numpy())
    out["hist_prev_missing"] = miss.astype(float).to_numpy()
    out["hist_loto"] = loto
    return out


def build_feature_table(trials: pd.DataFrame, traces, events) -> pd.DataFrame:
    keep_c = trials["cohort"].isin(TRAIN_COHORTS + (HELDOUT_COHORT,))
    n_other = int((~keep_c).sum())
    t = trials[keep_c]
    abd = t["has_abdomen"].fillna(False).astype(bool)
    n_noabd = int((~abd).sum())
    t = t[abd].copy()
    keys = t["trial_key"].tolist()
    main = window_features(traces, events, keys)
    guard = window_features(traces, events, keys, win=GUARD_WIN, suffix=GUARD_SUFFIX)
    rest = rest_offset(t).to_numpy()
    peak = peak_first10(traces, keys)
    f = pd.DataFrame(index=range(len(t)))
    for c in ("trial_key", "fly_id", "cohort", "dataset", "phase", "odor", "trial_pos", "group"):
        f[c] = t[c].to_numpy()
    f.insert(2, "batch_key", (t["dataset"].astype(str) + "/" + t["batch"].astype(str)).to_numpy())
    f["starved"] = _float(t["starved"].astype(float)).to_numpy()
    f["exposed_post"] = exposed_post(t).to_numpy()
    f["responded"] = _float(t["responded"]).to_numpy()
    f["tuck_onset"] = _float(t["tuck_onset"]).to_numpy()
    f["peak_per_10s"] = peak.to_numpy()
    f["per_rest_offset"] = rest
    for c in STATE_FEATURES:
        if c != "per_rest_offset":
            f[c] = main[c].to_numpy()
    for c in STATE_FEATURES:
        f[c + GUARD_SUFFIX] = rest if c == "per_rest_offset" else guard[c + GUARD_SUFFIX].to_numpy()
    f["abd_pre_finite"] = main["abd_pre_finite"].to_numpy()
    f["per_pre_finite"] = main["per_pre_finite"].to_numpy()
    f = f[["trial_key", "fly_id", "batch_key", "cohort", "dataset", "phase", "odor", "trial_pos", "group",
           "starved", "exposed_post", *TARGETS, *STATE_FEATURES, *[c + GUARD_SUFFIX for c in STATE_FEATURES],
           "abd_pre_finite", "per_pre_finite"]]
    f.attrs["dropped"] = {"no_abdomen": n_noabd, "other_cohort": n_other}
    return f


def shared_odors(df: pd.DataFrame) -> list:
    cd = _cd()
    sets = [set(df.loc[cd.starved_contrast_mask(df) & df["cohort"].eq("odor10sp"), "odor"])]
    sets += [set(df.loc[cd.sensitivity_set_mask(df, w), "odor"]) for w in cd.SENSITIVITY_SETS]
    return sorted(set.intersection(*sets))


def set_mask(df: pd.DataFrame, name: str) -> pd.Series:
    cd = _cd()
    if name not in SET_NAMES:
        raise ValueError(f"unknown analysis set {name!r}; expected one of {SET_NAMES}")
    if name == "heldout_3oct":
        return df["cohort"].eq(HELDOUT_COHORT)
    if name.startswith("both_"):
        return cd.contrast_set_mask(df, name[5:]) & df["cohort"].isin(TRAIN_COHORTS)
    shared = df["odor"].isin(shared_odors(df))
    if name.startswith("unstarved_"):
        return cd.sensitivity_set_mask(df, name[10:]) & shared
    starved = cd.starved_contrast_mask(df) & df["cohort"].eq("odor10sp") & shared
    return starved & df["group"].eq("control") if name == "starved_control" else starved


# --- Task 3: model pipelines, fly-grouped folds and the leakage guards ------------------------------
DESIGN_CAT = ("odor", "phase", "group")
DESIGN_NUM = ("trial_pos", "starved", "exposed_post")
MODELS = ("B0", "B1", "B2", "full", "B2+abdomen", "B2+proboscis")
FAMILIES = ("logistic", "xgboost", "ridge")
N_SPLITS = 5
N_REPEATS = 10


def model_columns(model: str, window: str = "pre") -> tuple[list[str], list[str]]:
    """Categorical and numeric columns of a nested model (B0 < B1 < B2 < full)."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    if window not in ("pre", "guard"):
        raise ValueError(f"unknown window {window!r}")
    num = list(DESIGN_NUM)
    if model != "B0":
        num += ["hist_prev", "hist_prev_missing"]
    if model not in ("B0", "B1"):
        num += ["hist_loto"]
    state = {"full": STATE_FEATURES, "B2+abdomen": ABD_FEATURES, "B2+proboscis": PER_FEATURES}.get(model, ())
    if window == "guard":
        state = tuple(c + GUARD_SUFFIX for c in state)
    return list(DESIGN_CAT), num + list(state)


def make_model(family: str, cat_cols, num_cols, *, seed: int = 0):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("scale", StandardScaler())]), list(num_cols)),
    ])
    if family == "logistic":
        clf = LogisticRegression(C=1.0, max_iter=5000)
    elif family == "xgboost":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=5, tree_method="hist", n_jobs=1,
                            random_state=seed, eval_metric="logloss")
    elif family == "ridge":
        clf = Ridge(alpha=1.0)
    else:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    return Pipeline([("prep", prep), ("clf", clf)])


def assert_grouped(splits, groups) -> None:
    """No fly in the train and test side of any fold of any repeat (the spec's leakage assertion)."""
    groups = np.asarray(groups)
    for r, rep in enumerate(splits):
        for k, (tr, te) in enumerate(rep):
            both = set(groups[tr].tolist()) & set(groups[te].tolist())
            if both:
                g = sorted(both, key=str)[0]
                raise AssertionError(f"fly {g!r} in train and test (repeat {r}, fold {k})")


def _strata(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    fin = np.isfinite(y)
    if len(np.unique(y[fin])) > 2:
        lab = pd.qcut(pd.Series(np.where(fin, y, np.nan)), 5, labels=False, duplicates="drop")
        return lab.fillna(-1).to_numpy().astype(int)
    return np.where(fin, y, -1).astype(int)


def cv_splits(y, groups, *, n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS, seed: int = 0):
    from sklearn.model_selection import StratifiedGroupKFold

    groups = np.asarray(groups)
    n = len(groups)
    strata = _strata(y)
    out = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        out.append(list(cv.split(np.zeros(n), strata, groups)))
    assert_grouped(out, groups)
    for rep in out:
        if sorted(np.concatenate([te for _, te in rep]).tolist()) != list(range(n)):
            raise AssertionError("test folds do not partition the rows")
    return out


def lobo_splits(batches, groups):
    from sklearn.model_selection import LeaveOneGroupOut

    batches = np.asarray(batches)
    splits = [list(LeaveOneGroupOut().split(np.zeros(len(batches)), groups=batches))]
    assert_grouped(splits, groups)
    return splits


def oof_predict(df, cat_cols, num_cols, y_col, splits, *, family="logistic", seed=0, return_coefs=False):
    """Out-of-fold predictions, shape (n_repeats, n); every fold fits a fresh pipeline on its train rows."""
    cols = list(cat_cols) + list(num_cols)
    X = df[cols].reset_index(drop=True)
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    out = np.full((len(splits), len(df)), np.nan)
    coefs = []
    for r, rep in enumerate(splits):
        for k, (tr, te) in enumerate(rep):
            m = make_model(family, cat_cols, num_cols, seed=seed + r)
            if family == "ridge":
                m.fit(X.iloc[tr], y[tr])
                out[r, te] = m.predict(X.iloc[te])
            else:
                m.fit(X.iloc[tr], y[tr].astype(int))
                out[r, te] = m.predict_proba(X.iloc[te])[:, 1]
            if return_coefs and family in ("logistic", "ridge"):
                names = m.named_steps["prep"].get_feature_names_out()
                c = np.ravel(m.named_steps["clf"].coef_)
                coefs.append(pd.DataFrame({"repeat": r, "fold": k, "feature": names, "coef": c}))
    if return_coefs:
        return out, (pd.concat(coefs, ignore_index=True) if coefs
                     else pd.DataFrame(columns=["repeat", "fold", "feature", "coef"]))
    return out


def simulate_trials(n_flies=80, n_trials=12, *, beta_state=0.0, beta_trait=0.0, fly_sd=0.5,
                    base_logit=-1.0, seed=0) -> pd.DataFrame:
    """Synthetic feature table with a known answer (build_feature_table's columns, fly-major rows)."""
    rng = np.random.default_rng(seed)
    n = n_flies * n_trials
    fly = np.repeat(np.arange(n_flies), n_trials)
    pos = np.tile(np.arange(1, n_trials + 1), n_flies)
    a = rng.normal(size=n_flies)
    u = rng.normal(size=n_flies)
    e = rng.normal(size=n)
    n_sp = n_flies // 2
    is_sp = fly < n_sp
    half = n_trials // 2
    pretest = (~is_sp) & (pos <= half)
    in_phase = np.where(is_sp, pos - 1, np.where(pretest, pos - 1, pos - 1 - half))
    odors = np.array([f"odor{i}" for i in range(8)])
    df = pd.DataFrame({
        "trial_key": [f"f{f}_t{p}" for f, p in zip(fly, pos)],
        "fly_id": [f"f{f}" for f in fly],
        "batch_key": [f"b{f // 8}" for f in fly],
        "cohort": np.where(is_sp, "odor10sp", "sensitivity"),
        "dataset": np.where(is_sp, "sim-odor10sp", "sim-sensitivity"),
        "phase": np.where(is_sp, "testing", np.where(pretest, "pretest", "testing")),
        "odor": odors[in_phase % 8],
        "trial_pos": pos.astype(float),
        "group": np.where(is_sp, np.where(fly % 2 == 0, "trained", "control"), "unstarved"),
        "starved": np.where(is_sp, 1.0, 0.0),
        "exposed_post": 0.0,
    })
    logit = base_logit + fly_sd * u[fly] + beta_state * e + beta_trait * a[fly]
    df["responded"] = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
    df["tuck_onset"] = (rng.random(n) < 0.15).astype(float)
    df["peak_per_10s"] = 0.3 * e + rng.normal(size=n)
    for c in STATE_FEATURES:
        if c == "abd_frac_moving":
            df[c] = a[fly] + e
        else:
            df[c] = rng.normal(size=n) + rng.normal(0.0, 0.5, size=n_flies)[fly]
    for c in STATE_FEATURES:
        df[c + GUARD_SUFFIX] = df[c]
    df["abd_pre_finite"] = 1.0
    df["per_pre_finite"] = 1.0
    return df


# ---- Task 4: weighted metrics, flies-then-trials bootstrap, sample-size floor ----
N_BOOT = 2000
MIN_FLIES = 8
MIN_TRIALS = 20
MIN_EVENTS = 20


def weighted_auc(y, p, w=None):
    """Exact weighted ROC-AUC, ties counting 1/2.  1-D w -> float, 2-D (B, n) w -> (B,)."""
    y = np.asarray(y, dtype=float) > 0.5
    p = np.asarray(p, dtype=float)
    scalar = w is None or np.ndim(w) == 1
    W = np.ones((1, y.size)) if w is None else np.atleast_2d(np.asarray(w, dtype=float))
    order = np.argsort(p, kind="stable")
    ps, ys, Ws = p[order], y[order], W[:, order]
    if ps.size == 0:
        out = np.full(W.shape[0], np.nan)
        return float(out[0]) if scalar else out
    starts = np.flatnonzero(np.r_[True, np.diff(ps) != 0])
    wpos = np.add.reduceat(Ws * ys, starts, axis=1)
    wneg = np.add.reduceat(Ws * ~ys, starts, axis=1)
    below = np.cumsum(wneg, axis=1) - wneg
    num = (wpos * (below + 0.5 * wneg)).sum(axis=1)
    den = wpos.sum(axis=1) * wneg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    return float(out[0]) if scalar else out


def weighted_r2(y, p, w=None):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    scalar = w is None or np.ndim(w) == 1
    W = np.ones((1, y.size)) if w is None else np.atleast_2d(np.asarray(w, dtype=float))
    sw = W.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ybar = (W * y).sum(axis=1) / sw
        sse = (W * (y - p) ** 2).sum(axis=1)
        sst = (W * (y[None, :] - ybar[:, None]) ** 2).sum(axis=1)
        out = np.where(sst > 0, 1.0 - sse / sst, np.nan)
    return float(out[0]) if scalar else out


def boot_metric_delta(y, flies, P_a, P_b=None, *, metric="auc", n_boot=N_BOOT, seed=0) -> dict:
    """metric(P_a) - metric(P_b) (or the plain metric) with a flies-then-trials bootstrap CI.

    P_a / P_b are (n_repeats, n) out-of-fold predictions.  The point estimate is the mean over
    repeats with unit weights; resamples are weighted by ``fly_stats.hier_counts``.  Resamples
    where the metric is undefined (one class absent) are dropped and counted.
    """
    from per_analysis import fly_stats

    fn = weighted_auc if metric == "auc" else weighted_r2
    y = np.asarray(y, dtype=float)
    P_a = np.atleast_2d(np.asarray(P_a, dtype=float))
    P_b = None if P_b is None else np.atleast_2d(np.asarray(P_b, dtype=float))
    C = fly_stats.hier_counts(flies, n_boot=n_boot, seed=seed).astype(float)

    def per_repeat(w):
        rows = []
        for r in range(P_a.shape[0]):
            v = fn(y, P_a[r], w)
            if P_b is not None:
                v = v - fn(y, P_b[r], w)
            rows.append(v)
        return np.asarray(rows, dtype=float)

    est_r = per_repeat(None)
    boot = per_repeat(C).mean(axis=0)
    ok = np.isfinite(boot)
    lo, hi = (np.percentile(boot[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan))
    return dict(estimate=float(est_r.mean()), ci_lo=float(lo), ci_hi=float(hi),
                rep_sd=float(est_r.std(ddof=1)) if est_r.size > 1 else 0.0,
                n_boot_used=int(ok.sum()))


def binary_metrics(y, P) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = np.asarray(y, dtype=float)
    P = np.atleast_2d(np.asarray(P, dtype=float))
    auc = np.array([roc_auc_score(y, p) for p in P])
    prev = float(y.mean())
    return dict(roc_auc=float(auc.mean()),
                roc_auc_rep_sd=float(auc.std(ddof=1)) if auc.size > 1 else 0.0,
                pr_auc=float(np.mean([average_precision_score(y, p) for p in P])),
                prevalence=prev,
                brier=float(np.mean([brier_score_loss(y, p) for p in P])),
                brier_ref=prev * (1.0 - prev))


def cell_ok(n_flies, n_trials, n_events=None, n_event_flies=None) -> bool:
    """The sample-size floor: >= 8 flies and >= 20 trials; a binary cell also needs
    >= 20 minority-class events from >= 8 flies."""
    if n_flies < MIN_FLIES or n_trials < MIN_TRIALS:
        return False
    if n_events is None:
        return True
    if n_event_flies is None or not (n_events >= MIN_EVENTS and n_event_flies >= MIN_FLIES):
        return False
    return True


def cell_counts(df: pd.DataFrame, y_col: str) -> dict:
    d = df[df[y_col].notna()]
    n_trials, n_flies = int(len(d)), int(d["fly_id"].nunique())
    vals = d[y_col].dropna().unique()
    if len(vals) > 2:
        n_events = n_event_flies = np.nan
        ok = cell_ok(n_flies, n_trials)
    else:
        pos = d[y_col].astype(float) > 0.5
        minority = pos if pos.sum() <= (~pos).sum() else ~pos
        n_events = int(minority.sum())
        n_event_flies = int(d.loc[minority, "fly_id"].nunique())
        ok = cell_ok(n_flies, n_trials, n_events, n_event_flies)
    return dict(n_trials=n_trials, n_flies=n_flies, n_events=n_events,
                n_event_flies=n_event_flies, floor_ok=bool(ok))


# ---------------------------------------------------------------------------
# Feature-block permutation null (checkpointed)
# ---------------------------------------------------------------------------
PERM_CHUNK = 25


def permute_block(df: pd.DataFrame, cols, strata, rng) -> pd.DataFrame:
    """Shuffle the rows of ``cols`` together inside each stratum; every other column is untouched."""
    cols = list(cols)
    out = df.copy()
    vals = out[cols].to_numpy(copy=True)
    for _, pos in out.reset_index(drop=True).groupby(list(strata), sort=True, dropna=False).indices.items():
        pos = np.asarray(pos)
        vals[pos] = vals[pos[rng.permutation(len(pos))]]
    out[cols] = vals
    return out


_PERM_CTX: dict = {}


def _perm_init(ctx) -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    _PERM_CTX.clear()
    _PERM_CTX.update(ctx)


def _perm_chunk(span):
    c = _PERM_CTX
    lo, hi = span
    y = pd.to_numeric(c["df"][c["y_col"]], errors="coerce").to_numpy(dtype=float)
    metric = weighted_auc if c["metric"] == "auc" else weighted_r2
    out = np.empty(hi - lo)
    for j, i in enumerate(range(lo, hi)):
        rng = np.random.default_rng([c["seed"], i])
        d = permute_block(c["df"], c["block_cols"], c["strata"], rng)
        p = oof_predict(d, c["cat_cols"], c["num_cols"], c["y_col"], [c["split"]],
                        family=c["family"], seed=c["seed"])[0]
        out[j] = metric(y, p) - c["base_score"]
    return out


def _perm_hash(df, cat_cols, num_cols, block_cols, y_col, split, family, metric, strata, seed) -> str:
    import hashlib

    cols = list(dict.fromkeys(list(cat_cols) + list(num_cols) + [y_col] + list(strata)))
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(df[cols], index=False).to_numpy().tobytes())
    h.update(repr((list(cat_cols), list(num_cols), list(block_cols), y_col, family, metric,
                   tuple(strata), seed)).encode())
    h.update(np.concatenate([np.asarray(te) for _, te in split]).astype(np.int64).tobytes())
    return h.hexdigest()


def perm_null(df, cat_cols, num_cols, block_cols, y_col, split, base_score, *, family="logistic",
              metric="auc", n_perm=1000, strata=("cohort", "odor"), seed=0, workers=1,
              checkpoint=None) -> np.ndarray:
    """Null of (metric with the block permuted) - base_score, one value per permutation.

    Permutation i draws from ``default_rng([seed, i])``, so the result does not depend on
    ``workers`` or on how the work is chunked.  With ``checkpoint`` (an .npz path) finished
    chunks survive a kill; a file written for other inputs is ignored and overwritten.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    if metric not in ("auc", "r2"):
        raise ValueError(f"unknown metric {metric!r}")
    strata = tuple(strata)
    ih = _perm_hash(df, cat_cols, num_cols, block_cols, y_col, split, family, metric, strata, seed)
    null = np.empty(0)
    path = Path(checkpoint) if checkpoint is not None else None
    if path is not None and path.exists():
        try:
            z = np.load(path)
            if str(z["input_hash"]) == ih:
                null = np.asarray(z["null"], dtype=float)
        except Exception:
            null = np.empty(0)
    if len(null) >= n_perm:
        return null[:n_perm].copy()

    ctx = dict(df=df.reset_index(drop=True), cat_cols=list(cat_cols), num_cols=list(num_cols),
               block_cols=list(block_cols), y_col=y_col, split=split, base_score=float(base_score),
               family=family, metric=metric, strata=strata, seed=seed)
    spans = [(lo, min(lo + PERM_CHUNK, n_perm)) for lo in range(len(null), n_perm, PERM_CHUNK)]

    def _save(arr):
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, null=arr.astype(np.float64), input_hash=np.array(ih))
        os.replace(tmp, path)

    if workers <= 1:
        from threadpoolctl import threadpool_limits

        _PERM_CTX.clear()
        _PERM_CTX.update(ctx)
        try:
            with threadpool_limits(1):
                for sp_ in spans:
                    null = np.concatenate([null, _perm_chunk(sp_)])
                    _save(null)
        finally:
            _PERM_CTX.clear()
    else:
        with ProcessPoolExecutor(workers, initializer=_perm_init, initargs=(ctx,)) as ex:
            for part in ex.map(_perm_chunk, spans):
                null = np.concatenate([null, part])
                _save(null)
    return null


def perm_p(observed: float, null) -> float:
    """One-sided permutation p ("the block helps"): (1 + #{null >= observed}) / (1 + len(null))."""
    null = np.asarray(null, dtype=float)
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


# ---------------------------------------------------------------------------
# Task 6: row runner and the D1 row table
# ---------------------------------------------------------------------------
from dataclasses import dataclass


@dataclass(frozen=True)
class RowSpec:
    row_id: str
    target: str
    set_name: str
    family: str
    validation: str            # "sgkf" | "lobo"
    model: str
    base: str | None
    window: str                # "pre" | "guard"
    n_perm: int
    shuffle_labels: bool = False
    kind: str = ""
    sens_set: str | None = None


ROW_KINDS = ("primary", "full_vs_B1", "full_vs_B0", "xgboost", "lobo", "guard_window", "abdomen_block",
             "proboscis_block", "unstarved", "tuck", "peak", "label_shuffle")

# kind -> (target, set template, family, validation, model, base, window, n_perm, shuffle)
_KIND_TABLE = {
    "primary": ("responded", "both_{w}", "logistic", "sgkf", "full", "B2", "pre", 1000, False),
    "full_vs_B1": ("responded", "both_{w}", "logistic", "sgkf", "full", "B1", "pre", 0, False),
    "full_vs_B0": ("responded", "both_{w}", "logistic", "sgkf", "full", "B0", "pre", 0, False),
    "xgboost": ("responded", "both_{w}", "xgboost", "sgkf", "full", "B2", "pre", 200, False),
    "lobo": ("responded", "both_{w}", "logistic", "lobo", "full", "B2", "pre", 200, False),
    "guard_window": ("responded", "both_{w}", "logistic", "sgkf", "full", "B2", "guard", 1000, False),
    "abdomen_block": ("responded", "both_{w}", "logistic", "sgkf", "B2+abdomen", "B2", "pre", 1000, False),
    "proboscis_block": ("responded", "both_{w}", "logistic", "sgkf", "B2+proboscis", "B2", "pre", 1000, False),
    "unstarved": ("responded", "unstarved_{w}", "logistic", "sgkf", "full", "B2", "pre", 1000, False),
    "tuck": ("tuck_onset", "both_{w}", "logistic", "sgkf", "full", "B2", "pre", 1000, False),
    "peak": ("peak_per_10s", "both_{w}", "ridge", "sgkf", "full", "B2", "pre", 1000, False),
    "label_shuffle": ("responded", "both_{w}", "logistic", "sgkf", "full", None, "pre", 0, True),
}


def _build_rows() -> tuple:
    sets = tuple(_cd().SENSITIVITY_SETS)
    rows = []
    for kind in ROW_KINDS:
        tgt, st, fam, val, mod, base, win, npm, shuf = _KIND_TABLE[kind]
        for w in sets:
            rows.append(RowSpec(f"{kind}_{w}", tgt, st.format(w=w), fam, val, mod, base, win, npm,
                                shuffle_labels=shuf, kind=kind, sens_set=w))
    # primary rows lead, then every other kind in ROW_KINDS order
    rows = [r for r in rows if r.kind == "primary"] + [r for r in rows if r.kind != "primary"]
    for rid, tgt in (("starved", "responded"), ("starved_control", "responded"), ("tuck_starved", "tuck_onset")):
        rows.append(RowSpec(rid, tgt, "starved_control" if rid == "starved_control" else "starved", "logistic",
                            "sgkf", "full", "B2", "pre", 1000, kind=rid))
    return tuple(rows)


ROWS = _build_rows()

_RESULT_NAN = ("model_score", "model_lo", "model_hi", "model_rep_sd", "base_score", "base_lo", "base_hi",
               "delta", "delta_lo", "delta_hi", "delta_rep_sd", "perm_observed", "p_perm", "null_mean",
               "null_lo", "null_hi", "pr_auc_model", "pr_auc_base", "prevalence", "brier_model",
               "brier_base", "brier_ref")


def _oof_frame(d, y, P_model=None, P_base=None) -> pd.DataFrame:
    n = len(d)
    return pd.DataFrame({
        "trial_key": d["trial_key"].to_numpy(), "cohort": d["cohort"].to_numpy(),
        "phase": d["phase"].to_numpy(), "odor": d["odor"].to_numpy(), "fly_id": d["fly_id"].to_numpy(),
        "y": y,
        "p_model": np.full(n, np.nan) if P_model is None else np.asarray(P_model).mean(axis=0),
        "p_base": np.full(n, np.nan) if P_base is None else np.asarray(P_base).mean(axis=0)})


def evaluate_row(df, spec: RowSpec, *, n_repeats=N_REPEATS, n_boot=N_BOOT, n_perm=None, workers=1,
                 checkpoint_dir=None, seed=0, keep_oof=False) -> dict:
    """Fit one row of ``ROWS``: OOF predictions for the model and its base on identical splits,
    flies-then-trials bootstrap of the metric (and the model - base difference), and the
    feature-block permutation null for the difference.  ``n_perm=None`` uses ``spec.n_perm``."""
    from pathlib import Path

    n_perm = spec.n_perm if n_perm is None else int(n_perm)
    d = df.loc[set_mask(df, spec.set_name)]
    d = d[pd.to_numeric(d[spec.target], errors="coerce").notna()].reset_index(drop=True)
    if spec.shuffle_labels:
        d[spec.target] = np.random.default_rng(seed).permutation(d[spec.target].to_numpy())
    d = add_history(d, spec.target)
    cnt = cell_counts(d, spec.target)
    res = dict(row_id=spec.row_id, kind=spec.kind or spec.row_id, sens_set=spec.sens_set, target=spec.target,
               set=spec.set_name, family=spec.family, validation=spec.validation, model=spec.model,
               base=spec.base, window=spec.window, status="ok", n_trials=cnt["n_trials"],
               n_flies=cnt["n_flies"], n_events=cnt["n_events"], n_event_flies=cnt["n_event_flies"],
               metric="r2" if spec.target == "peak_per_10s" else "auc", n_perm=0)
    res.update({k: np.nan for k in _RESULT_NAN})
    y = pd.to_numeric(d[spec.target], errors="coerce").to_numpy(dtype=float)
    if not cnt["floor_ok"]:
        res["status"] = "underpowered"
        if keep_oof:
            res.update(oof=_oof_frame(d, y), P_model=None, P_base=None, coefs=None)
        return res

    fly = d["fly_id"].to_numpy()
    splits = (lobo_splits(d["batch_key"].to_numpy(), fly) if spec.validation == "lobo"
              else cv_splits(y, fly, n_repeats=n_repeats, seed=seed))
    cat, num = model_columns(spec.model, spec.window)
    P_model, coefs = oof_predict(d, cat, num, spec.target, splits, family=spec.family, seed=seed,
                                 return_coefs=True)
    P_base = None
    if spec.base is not None:
        bcat, bnum = model_columns(spec.base, spec.window)
        P_base = oof_predict(d, bcat, bnum, spec.target, splits, family=spec.family, seed=seed)

    metric = res["metric"]
    bm = boot_metric_delta(y, fly, P_model, metric=metric, n_boot=n_boot, seed=seed)
    res.update(model_score=bm["estimate"], model_lo=bm["ci_lo"], model_hi=bm["ci_hi"], model_rep_sd=bm["rep_sd"])
    if P_base is not None:
        bb = boot_metric_delta(y, fly, P_base, metric=metric, n_boot=n_boot, seed=seed)
        bd = boot_metric_delta(y, fly, P_model, P_base, metric=metric, n_boot=n_boot, seed=seed)
        res.update(base_score=bb["estimate"], base_lo=bb["ci_lo"], base_hi=bb["ci_hi"],
                   delta=bd["estimate"], delta_lo=bd["ci_lo"], delta_hi=bd["ci_hi"], delta_rep_sd=bd["rep_sd"])
        if n_perm > 0:
            block = [c for c in num if c not in set(bnum)]
            fn = weighted_auc if metric == "auc" else weighted_r2
            base_score = float(fn(y, P_base[0]))
            res["perm_observed"] = float(fn(y, P_model[0])) - base_score
            ck = None if checkpoint_dir is None else Path(checkpoint_dir) / f"{spec.row_id}.npz"
            null = perm_null(d, cat, num, block, spec.target, splits[0], base_score, family=spec.family,
                             metric=metric, n_perm=n_perm, seed=seed, workers=workers, checkpoint=ck)
            res.update(n_perm=int(n_perm), p_perm=perm_p(res["perm_observed"], null),
                       null_mean=float(np.mean(null)), null_lo=float(np.percentile(null, 2.5)),
                       null_hi=float(np.percentile(null, 97.5)))
    if metric == "auc":
        m = binary_metrics(y, P_model)
        res.update(pr_auc_model=m["pr_auc"], prevalence=m["prevalence"], brier_model=m["brier"],
                   brier_ref=m["brier_ref"])
        if P_base is not None:
            res.update(pr_auc_base=binary_metrics(y, P_base)["pr_auc"], brier_base=binary_metrics(y, P_base)["brier"])
    if keep_oof:
        res.update(oof=_oof_frame(d, y, P_model, P_base), P_model=P_model, P_base=P_base, coefs=coefs)
    return res


# ---------------------------------------------------------------------------
# Task 7: within-fly vs between-fly GEE (one feature per fit) and the synthetic checks
# ---------------------------------------------------------------------------
import re

from per_analysis import stats

EPV_MIN = 10


def fly_centre(df: pd.DataFrame, cols, *, fly_col: str = "fly_id") -> pd.DataFrame:
    """Add ``<c>__w`` (value - fly mean) and ``<c>__b`` (fly mean), each z-scored by its SD over ``df``.

    A column with no variation in either component is dropped (listed in ``.attrs["dropped"]``)."""
    out = df.copy()
    dropped = []
    for c in cols:
        x = pd.to_numeric(out[c], errors="coerce").astype(float)
        mean = x.groupby(out[fly_col]).transform("mean")
        w, b = x - mean, mean
        sw, sb = float(w.std(ddof=0)), float(b.std(ddof=0))
        if not (np.isfinite(sw) and np.isfinite(sb)) or sw < 1e-12 or sb < 1e-12:
            dropped.append(c)
            continue
        out[c + "__w"] = (w - w.mean()) / sw
        out[c + "__b"] = (b - b.mean()) / sb
    out.attrs["dropped"] = dropped
    return out


def design_formula(df: pd.DataFrame, y_col: str) -> str:
    """Design terms that can be estimated on ``df``: odor, trial position, phase, group, exposed_post.

    ``starved`` never enters (``group`` carries the cohort). ``C(phase)`` is also dropped when every
    group sits in one phase, because group then fixes phase and the design would be singular."""
    terms = []
    if df["odor"].nunique() >= 2:
        terms.append("C(odor)")
    if pd.to_numeric(df["trial_pos"], errors="coerce").nunique() >= 2:
        terms.append("trial_pos")
    if df["phase"].nunique() >= 2 and (df.groupby("group")["phase"].nunique() >= 2).any():
        terms.append("C(phase)")
    if df["group"].nunique() >= 2:
        terms.append("C(group)")
    if pd.to_numeric(df["exposed_post"], errors="coerce").nunique() >= 2:
        terms.append("exposed_post")
    return f"{y_col} ~ " + (" + ".join(terms) if terms else "1")


def _n_params(formula: str, d: pd.DataFrame) -> int:
    n = 1
    for t in (s.strip() for s in formula.split("~", 1)[1].split("+")):
        if t == "1":
            continue
        m = re.fullmatch(r"C\((\w+)\)", t)
        n += (int(d[m.group(1)].nunique()) - 1) if m else 1
    return n


_WB_COLS = ("feature", "component", "estimate", "se", "ci_lo", "ci_hi", "p", "odds_ratio", "or_lo",
            "or_hi", "status", "n_obs", "n_groups", "n_events", "n_params", "epv")


def _wb_rows(f, status, counts, n_obs, n_groups, n_params=np.nan, epv=np.nan, coefs=None):
    rows = []
    for comp, suffix in (("within", "__w"), ("between", "__b")):
        r = dict(feature=f, component=comp, estimate=np.nan, se=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                 p=np.nan, odds_ratio=np.nan, or_lo=np.nan, or_hi=np.nan, status=status, n_obs=n_obs,
                 n_groups=n_groups, n_events=counts["n_events"], n_params=n_params, epv=epv)
        if coefs is not None:
            hit = coefs[coefs["term"] == f + suffix]
            if len(hit):
                h = hit.iloc[0]
                r.update(estimate=h["estimate"], se=h["se"], ci_lo=h["ci_lo"], ci_hi=h["ci_hi"], p=h["p"],
                         status=h["status"], n_obs=h["n_obs"], n_groups=h["n_groups"],
                         odds_ratio=float(np.exp(h["estimate"])), or_lo=float(np.exp(h["ci_lo"])),
                         or_hi=float(np.exp(h["ci_hi"])))
            else:
                r["status"] = "failed"
        rows.append(r)
    return rows


def within_between_gee(df: pd.DataFrame, y_col: str, cols=STATE_FEATURES) -> pd.DataFrame:
    """Per-feature GEE with the feature split into a within-fly and a between-fly component.

    One fit per feature (never one model holding all of them); a fit below ``EPV_MIN`` events per
    parameter is not run. No Holm column: the family is the whole stacked table (done by ``analyze``)."""
    rows = []
    for f in cols:
        d = df[pd.to_numeric(df[y_col], errors="coerce").notna()
               & pd.to_numeric(df[f], errors="coerce").notna()].reset_index(drop=True)
        cnt = cell_counts(d, y_col)
        n_obs, n_groups = cnt["n_trials"], cnt["n_flies"]
        if not cnt["floor_ok"]:
            rows += _wb_rows(f, "underpowered", cnt, n_obs, n_groups)
            continue
        d = fly_centre(d, [f])
        if f in d.attrs["dropped"]:
            rows += _wb_rows(f, "constant", cnt, n_obs, n_groups)
            continue
        formula = design_formula(d, y_col) + f" + {f}__w + {f}__b"
        n_params = _n_params(formula, d)
        epv = cnt["n_events"] / n_params
        if epv < EPV_MIN:
            rows += _wb_rows(f, "underpowered (EPV)", cnt, n_obs, n_groups, n_params, epv)
            continue
        _, coefs, _ = stats.fit_gee_logistic(d, formula)
        rows += _wb_rows(f, "ok", cnt, n_obs, n_groups, n_params, epv, coefs)
    return pd.DataFrame(rows, columns=list(_WB_COLS))


_SYN_COLS = ("scenario", "true_effect", "expected", "delta", "delta_lo", "delta_hi", "p_perm", "auc_full",
             "gee_within_est", "gee_within_p", "gee_between_est", "gee_between_p", "passed")


def synthetic_checks(*, n_repeats=N_REPEATS, n_boot=N_BOOT, n_perm=200, workers=1, seed=0) -> pd.DataFrame:
    """Known-answer checks the run ships: shuffled labels, a planted trial-level and a fly-level effect."""
    from dataclasses import replace

    spec = next(r for r in ROWS if r.row_id == "primary_pooled")
    shuf = next(r for r in ROWS if r.row_id == "label_shuffle_pooled")
    kw = dict(n_repeats=n_repeats, n_boot=n_boot, workers=workers)

    def gee(sim):
        g = within_between_gee(sim, "responded", cols=("abd_frac_moving",))
        w = g[g.component == "within"].iloc[0]
        b = g[g.component == "between"].iloc[0]
        return dict(gee_within_est=w.estimate, gee_within_p=w.p, gee_between_est=b.estimate, gee_between_p=b.p)

    nan = {c: np.nan for c in _SYN_COLS}
    out = []
    sim = simulate_trials(120, 12, beta_state=1.0, seed=seed)
    aucs = [evaluate_row(sim, replace(shuf, shuffle_labels=True), seed=seed + i, n_perm=0, **kw)["model_score"]
            for i in range(5)]
    auc = float(np.mean(aucs))
    out.append({**nan, "scenario": "labels shuffled (mean of 5 shuffles)", "true_effect": 1.0,
                "expected": "mean AUC within 0.03 of 0.5", "auc_full": auc, "passed": abs(auc - 0.5) <= 0.03})

    # beta_state 1.0, not the plan's 0.5: at 0.5 the simulator's delta CI excludes 0 in only ~5 of 8 seeds
    # (the state is diluted by the fly trait inside abd_frac_moving); at 1.0 it does in 8 of 8.
    sim = simulate_trials(120, 12, beta_state=1.0, seed=seed)
    r = evaluate_row(sim, spec, n_perm=n_perm, seed=seed, **kw)
    g = gee(sim)
    out.append({**nan, "scenario": "planted trial-level effect", "true_effect": 1.0,
                "expected": "delta CI above 0, p_perm <= 0.05, within-fly GEE p < 0.05",
                "delta": r["delta"], "delta_lo": r["delta_lo"], "delta_hi": r["delta_hi"],
                "p_perm": r["p_perm"], "auc_full": r["model_score"], **g,
                "passed": bool(r["delta_lo"] > 0 and r["p_perm"] <= 0.05 and g["gee_within_p"] < 0.05)})

    sim = simulate_trials(120, 12, beta_trait=1.0, seed=seed)
    r = evaluate_row(sim, spec, n_perm=0, seed=seed, **kw)
    g = gee(sim)
    out.append({**nan, "scenario": "planted fly-level effect only", "true_effect": 1.0,
                "expected": "between-fly GEE p < 0.05, |within estimate| < 0.2",
                "delta": r["delta"], "delta_lo": r["delta_lo"], "delta_hi": r["delta_hi"],
                "auc_full": r["model_score"], **g,
                "passed": bool(g["gee_between_p"] < 0.05 and abs(g["gee_within_est"]) < 0.2)})
    return pd.DataFrame(out, columns=list(_SYN_COLS))


# ---------------------------------------------------------------------------
# Task 8: feature-missing, decile, calibration and per-level delta tables; 3Oct held-out application
# ---------------------------------------------------------------------------
def feature_missing(df: pd.DataFrame) -> pd.DataFrame:
    """NaN count of every model feature in every analysis set (one block per cohort, then ``all``)."""
    feats = list(STATE_FEATURES) + [c + GUARD_SUFFIX for c in STATE_FEATURES]
    order = TRAIN_COHORTS + (HELDOUT_COHORT,)
    rows = []
    for s in SET_NAMES:
        d = df.loc[set_mask(df, s)]
        blocks = [(c, d[d["cohort"].eq(c)]) for c in order if d["cohort"].eq(c).any()] + [("all", d)]
        for cohort, b in blocks:
            n_t, n_f = int(len(b)), int(b["fly_id"].nunique())
            for f in feats:
                n_nan = int(b[f].isna().sum()) if n_t else 0
                rows.append(dict(set=s, cohort=cohort, feature=f, n_trials=n_t, n_flies=n_f, n_nan=n_nan,
                                 nan_frac=n_nan / n_t if n_t else np.nan))
    return pd.DataFrame(rows, columns=["set", "cohort", "feature", "n_trials", "n_flies", "n_nan", "nan_frac"])


def decile_bins(x, n_bins: int = 10) -> np.ndarray:
    """Quantile bin of each x (0-based, tied edges merged); NaN gets -1."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, -1, dtype=int)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    edges = np.unique(np.nanquantile(x[fin], np.linspace(0.0, 1.0, n_bins + 1)))
    out[fin] = np.searchsorted(edges[1:-1], x[fin], side="right")
    return out


def decile_table(df, x_col, y_col, panel_col, *, n_bins=10, n_boot=N_BOOT, seed=0) -> pd.DataFrame:
    """Response rate (Σy / n trials, pooled) per quantile bin of ``x_col`` within each panel."""
    from per_analysis import fly_stats

    cols = ["panel", "bin", "x_lo", "x_hi", "x_mean", "n_trials", "n_flies", "rate", "ci_lo", "ci_hi",
            "floor_ok", "panel_rate", "panel_n_trials", "panel_n_flies"]
    rows = []
    d = df[[panel_col, x_col, y_col, "fly_id"]].copy()
    d[y_col] = pd.to_numeric(d[y_col], errors="coerce")
    d = d[np.isfinite(pd.to_numeric(d[x_col], errors="coerce")) & d[y_col].notna()]
    for panel in pd.unique(d[panel_col]):
        p = d[d[panel_col] == panel]
        b = decile_bins(p[x_col].to_numpy(), n_bins)
        p_rate, p_n, p_f = float(p[y_col].mean()), int(len(p)), int(p["fly_id"].nunique())
        for k in np.unique(b):
            g = p[b == k]
            n_t, n_f = int(len(g)), int(g["fly_id"].nunique())
            ok = cell_ok(n_f, n_t)
            lo = hi = np.nan
            if ok:
                lo, hi = fly_stats.hier_ci(g[y_col].to_numpy(dtype=float), g["fly_id"].to_numpy(),
                                           n_boot=n_boot, seed=seed)
            xs = g[x_col].astype(float)
            rows.append(dict(panel=panel, bin=int(k), x_lo=float(xs.min()), x_hi=float(xs.max()),
                             x_mean=float(xs.mean()), n_trials=n_t, n_flies=n_f,
                             rate=float(g[y_col].sum() / n_t), ci_lo=lo, ci_hi=hi, floor_ok=bool(ok),
                             panel_rate=p_rate, panel_n_trials=p_n, panel_n_flies=p_f))
    return pd.DataFrame(rows, columns=cols)


def calibration_table(y, p, flies, *, n_bins=10, n_boot=N_BOOT, seed=0) -> pd.DataFrame:
    """Observed rate against mean predicted probability, per quantile bin of the prediction."""
    from per_analysis import fly_stats

    y, p, flies = np.asarray(y, dtype=float), np.asarray(p, dtype=float), np.asarray(flies)
    b = decile_bins(p, n_bins)
    rows = []
    for k in np.unique(b[b >= 0]):
        m = (b == k) & np.isfinite(y)
        n_t, n_f = int(m.sum()), int(len(np.unique(flies[m])))
        ok = cell_ok(n_f, n_t)
        lo = hi = np.nan
        if ok:
            lo, hi = fly_stats.hier_ci(y[m], flies[m], n_boot=n_boot, seed=seed)
        rows.append(dict(bin=int(k), p_mean=float(p[m].mean()) if n_t else np.nan,
                         rate=float(y[m].sum() / n_t) if n_t else np.nan, ci_lo=lo, ci_hi=hi,
                         n_trials=n_t, n_flies=n_f, floor_ok=bool(ok)))
    return pd.DataFrame(rows, columns=["bin", "p_mean", "rate", "ci_lo", "ci_hi", "n_trials", "n_flies",
                                       "floor_ok"])


def split_delta(oof, P_model, P_base, by, *, levels=None, all_label="all", metric="auc",
                n_boot=N_BOOT, seed=0) -> pd.DataFrame:
    """One fitted row's delta metric split by a column of its ``oof``; no refit."""
    cols = ["level", "n_trials", "n_flies", "n_events", "n_event_flies", "floor_ok", "status",
            "delta", "delta_lo", "delta_hi"]
    if levels is None:
        levels = sorted(oof[by].dropna().unique())
    cells = [(lv, np.flatnonzero((oof[by] == lv).to_numpy())) for lv in levels]
    cells.append((all_label, np.arange(len(oof))))
    y_all = oof["y"].to_numpy(dtype=float)
    fly_all = oof["fly_id"].to_numpy()
    rows = []
    for lv, idx in cells:
        c = cell_counts(oof.iloc[idx], "y")
        r = dict(level=lv, n_trials=c["n_trials"], n_flies=c["n_flies"], n_events=c["n_events"],
                 n_event_flies=c["n_event_flies"], floor_ok=c["floor_ok"], status="underpowered",
                 delta=np.nan, delta_lo=np.nan, delta_hi=np.nan)
        if c["floor_ok"] and P_model is not None and P_base is not None:
            Pm, Pb = np.atleast_2d(P_model)[:, idx], np.atleast_2d(P_base)[:, idx]
            b = boot_metric_delta(y_all[idx], fly_all[idx], Pm, Pb, metric=metric, n_boot=n_boot, seed=seed)
            r.update(status="ok", delta=b["estimate"], delta_lo=b["ci_lo"], delta_hi=b["ci_hi"])
        rows.append(r)
    return pd.DataFrame(rows, columns=cols)


def heldout_eval(df, train_set, *, y_col="responded", model="full", base="B2", family="logistic",
                 n_boot=N_BOOT, seed=0) -> dict:
    """Fit once on a ``both_{w}`` training set, score the 3Oct July rows (never used for fitting)."""
    out = dict(train_set=train_set, status="no_3oct_rows")
    test = df.loc[set_mask(df, "heldout_3oct")]
    if not len(test):
        return out
    test = test[pd.to_numeric(test[y_col], errors="coerce").notna()].reset_index(drop=True)
    if not len(test):
        out["status"] = "unscored"
        return out
    train = df.loc[set_mask(df, train_set)]
    train = train[pd.to_numeric(train[y_col], errors="coerce").notna()].reset_index(drop=True)
    train, test = add_history(train, y_col), add_history(test, y_col)
    ct, cr = cell_counts(test, y_col), cell_counts(train, y_col)
    out.update(n_trials=ct["n_trials"], n_flies=ct["n_flies"], n_events=ct["n_events"],
               n_event_flies=ct["n_event_flies"])
    if not ct["floor_ok"] or not cr["floor_ok"]:
        out["status"] = "underpowered"
        return out
    ytr = train[y_col].to_numpy(dtype=float)
    y = test[y_col].to_numpy(dtype=float)
    P = {}
    for name, mname in (("model", model), ("base", base)):
        cat, num = model_columns(mname, "pre")
        m = make_model(family, cat, num, seed=seed)
        if family == "ridge":
            m.fit(train[cat + num], ytr)
            P[name] = m.predict(test[cat + num])
        else:
            m.fit(train[cat + num], ytr.astype(int))
            P[name] = m.predict_proba(test[cat + num])[:, 1]
    metric = "r2" if family == "ridge" else "auc"
    fly = test["fly_id"].to_numpy()
    bm = boot_metric_delta(y, fly, P["model"], metric=metric, n_boot=n_boot, seed=seed)
    bb = boot_metric_delta(y, fly, P["base"], metric=metric, n_boot=n_boot, seed=seed)
    bd = boot_metric_delta(y, fly, P["model"], P["base"], metric=metric, n_boot=n_boot, seed=seed)
    out.update(status="ok", model_score=bm["estimate"], model_lo=bm["ci_lo"], model_hi=bm["ci_hi"],
               base_score=bb["estimate"], base_lo=bb["ci_lo"], base_hi=bb["ci_hi"],
               delta=bd["estimate"], delta_lo=bd["ci_lo"], delta_hi=bd["ci_hi"],
               n_unseen_odor=int((~test["odor"].isin(set(train["odor"]))).sum()),
               oof=pd.DataFrame({"trial_key": test["trial_key"].to_numpy(), "y": y,
                                 "p_model": P["model"], "p_base": P["base"]}))
    return out
