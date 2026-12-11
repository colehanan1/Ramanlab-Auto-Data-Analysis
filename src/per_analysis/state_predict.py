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
