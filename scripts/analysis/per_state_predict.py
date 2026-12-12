#!/usr/bin/env python3
"""N: does the pre-odor state of the proboscis and abdomen predict the response? CLI. Hand-run.

Real-data runs go through the slot and memory wrapper (3 global slots, MemoryMax=12G), never the foreground:

    PY="env PYTHONPATH=src /home/ramanlab/anaconda3/envs/yolo-env/bin/python3"
    scripts/analysis/run_heavy.sh --detach --name N-build   $PY scripts/analysis/per_state_predict.py build
    scripts/analysis/run_heavy.sh --detach --name N-analyze $PY scripts/analysis/per_state_predict.py analyze --workers 4

``build`` writes the feature table and the count tables; ``analyze`` fits every row of ``state_predict.ROWS``
(checkpointed under ``<data>/N_perm``, so a killed run continues); ``all`` runs build, analyze and plot.
Writes only ``Results/PER-Retractions/N_state_prediction/`` and ``Results/PER-Retractions/_data/N_*``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter, NullLocator  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style  # noqa: E402
from per_analysis import fly_stats  # noqa: E402
from per_analysis import state_predict as sp  # noqa: E402

DATA_DEFAULT = cd.DATA_DIR
# coupling_data labels this cohort "(Dec)", but its flies were tested 2026-11-24 to 12-08; N states no month.
STARVED_LABEL = cd.COHORTS["odor10sp"].label.replace(" (Dec)", "")
OUT_DEFAULT = cd.DATA_DIR.parent / "N_state_prediction"
CSV_NAMES = ("N_counts.csv", "N_feature_missing.csv", "N_model_metrics.csv", "N_primary.csv", "N_delta_auc.csv",
             "N_delta_auc_by_odor.csv", "N_peak_r2.csv", "N_calibration.csv", "N_coefficients.csv",
             "N_within_between_gee.csv", "N_response_by_decile.csv", "N_heldout_3oct.csv",
             "N_synthetic_checks.csv")
DATA_NAMES = ("N_features.parquet", "N_build_meta.json", "N_oof_primary.parquet")
META = "coupling_build_meta.json"

_ID_COLS = ["row_id", "kind", "sens_set", "target", "set", "family", "validation", "model", "base", "window",
            "status", "n_trials", "n_flies", "n_events", "n_event_flies", "metric", "n_perm"]
RESULT_COLS = _ID_COLS + list(sp._RESULT_NAN)
_HELD_COLS = ["train_set", "set_label", "status", "n_trials", "n_flies", "n_events", "n_event_flies",
              "model_score", "model_lo", "model_hi", "base_score", "base_lo", "base_hi", "delta", "delta_lo",
              "delta_hi", "n_unseen_odor"]
_COUNT_COLS = ["set", "set_label", "cohort", "phase", "odor", "n_trials", "n_flies", "n_responded",
               "n_tuck_onset", "floor_ok_responded", "floor_ok_tuck_onset"]
_GEE_COLS = list(sp._WB_COLS)


def layer_meta() -> dict:
    """The data layer's build meta. No fallback: a missing file or key stops the run."""
    path = Path(cd.DATA_DIR) / META
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/analysis/per_coupling_data.py build")
    meta = json.loads(path.read_text())
    if "binary_threshold" not in meta:
        raise KeyError(f"'binary_threshold' missing from {path}")
    return meta


def set_label(name: str) -> str:
    if name not in sp.SET_NAMES:
        raise ValueError(f"unknown analysis set {name!r}; expected one of {sp.SET_NAMES}")
    if name.startswith("both_"):
        return f"{STARVED_LABEL} test + {cd.SENSITIVITY_SET_LABELS[name[5:]]}"
    if name == "starved":
        return STARVED_LABEL + " test, shared odors"
    if name == "starved_control":
        return STARVED_LABEL + " test, shared odors, control flies only"
    if name.startswith("unstarved_"):
        return cd.SENSITIVITY_SET_LABELS[name[10:]] + ", shared odors"
    return cd.COHORTS["3oct_july"].label


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _write(df: pd.DataFrame, path: Path, cols=None) -> None:
    if cols is not None:
        df = df.reindex(columns=list(cols))
    df.to_csv(path, index=False)


def _insert_label(df: pd.DataFrame, col: str = "set") -> pd.DataFrame:
    df = df.copy()
    df.insert(list(df.columns).index(col) + 1, "set_label",
              [set_label(s) if s in sp.SET_NAMES else s for s in df[col]])
    return df


def _count_row(d: pd.DataFrame, **ids) -> dict:
    return dict(**ids, n_trials=int(len(d)), n_flies=int(d["fly_id"].nunique()),
                n_responded=int(pd.to_numeric(d["responded"], errors="coerce").sum()),
                n_tuck_onset=int(pd.to_numeric(d["tuck_onset"], errors="coerce").sum()),
                floor_ok_responded=sp.cell_counts(d, "responded")["floor_ok"],
                floor_ok_tuck_onset=sp.cell_counts(d, "tuck_onset")["floor_ok"])


def _counts_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (c, ph, od), d in df.groupby(["cohort", "phase", "odor"], sort=True):
        rows.append(_count_row(d, set="all_rows", set_label="All rows (no analysis set)", cohort=c, phase=ph,
                               odor=od))
    for s in sp.SET_NAMES:
        d = df.loc[sp.set_mask(df, s)]
        for c in list(d["cohort"].drop_duplicates()):
            rows.append(_count_row(d[d["cohort"] == c], set=s, set_label=set_label(s), cohort=c, phase="all",
                                   odor="all"))
        rows.append(_count_row(d, set=s, set_label=set_label(s), cohort="all", phase="all", odor="all"))
    return pd.DataFrame(rows, columns=_COUNT_COLS)


def cmd_build(a) -> None:
    lm = layer_meta()                                  # first: a missing meta stops before any loading
    out, data = Path(a.out_dir), Path(a.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    trials = cd.load_trials()
    traces = cd.load_traces(trials["trial_key"].tolist(), list(sp.SIGNALS))
    events = cd.load_events(list(sp.EVENT_KINDS))
    df = sp.build_feature_table(trials, traces, events)
    dropped = dict(df.attrs.get("dropped", {}))
    df.to_parquet(data / "N_features.parquet", index=False)

    _write(_counts_table(df), out / "N_counts.csv", _COUNT_COLS)
    miss = sp.feature_missing(df)
    _write(_insert_label(miss), out / "N_feature_missing.csv")

    counts = {c: {ph: dict(n_trials=int(len(g)), n_flies=int(g["fly_id"].nunique()))
                  for ph, g in d.groupby("phase")} for c, d in df.groupby("cohort")}
    set_counts = {}
    for s in sp.SET_NAMES:
        d = df.loc[sp.set_mask(df, s)]
        set_counts[s] = dict(n_trials=int(len(d)), n_flies=int(d["fly_id"].nunique()),
                             n_responded=int(pd.to_numeric(d["responded"], errors="coerce").sum()))
    meta = dict(
        git_commit=_git_commit(), time=datetime.now().astimezone().isoformat(timespec="seconds"),
        pre_win=list(sp.PRE_WIN), guard_win=list(sp.GUARD_WIN), peak_win=list(sp.PEAK_WIN),
        spont_eu=sp.SPONT_EU, abd_min_finite=sp.ABD_MIN_FINITE, counts=counts, dropped=dropped,
        binary_threshold=lm["binary_threshold"],
        layer=dict(git_commit=lm.get("git_commit"), build_id=lm.get("build_id"),
                   scorer_model_path=lm.get("scorer_model_path")),
        sensitivity_sets={k: list(v) for k, v in cd.SENSITIVITY_SETS.items()},
        sensitivity_set_labels=dict(cd.SENSITIVITY_SET_LABELS), shared_odors=sp.shared_odors(df),
        set_counts=set_counts)
    (data / "N_build_meta.json").write_text(json.dumps(meta, indent=2))

    def n(c):
        d = df[df["cohort"] == c]
        return f"{len(d)}/{d['fly_id'].nunique()} flies"

    print(f"[build] {len(df)} trials: odor10sp {n('odor10sp')}, sensitivity {n('sensitivity')}, "
          f"3oct_july {n('3oct_july')}")
    for s in sp.SET_NAMES:
        c = set_counts[s]
        print(f"[build] set {s}: {c['n_trials']} trials, {c['n_flies']} flies, {c['n_responded']} responses")


def _fmt(x) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.3f}"


def _result_frame(results: list) -> pd.DataFrame:
    rows = [{k: r.get(k, np.nan) for k in RESULT_COLS} for r in results]
    df = pd.DataFrame(rows, columns=RESULT_COLS)
    return _insert_label(df) if len(df) else df.assign(set_label=pd.Series(dtype=object))[
        _ID_COLS[:5] + ["set_label"] + RESULT_COLS[5:]]


def _with_holm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = fly_stats.holm(df["p_perm"].to_numpy(dtype=float)) if len(df) else np.array([])
    return df


def _best_baseline(res: dict, by_id: dict, w: str) -> str:
    cands = {}
    for name, rid in (("B0", f"full_vs_B0_{w}"), ("B1", f"full_vs_B1_{w}"), ("B2", f"primary_{w}")):
        r = by_id.get(rid)
        if r is not None and np.isfinite(r.get("base_score", np.nan)):
            cands[name] = r["base_score"]
    return max(cands, key=cands.get) if cands else ""


def _coef_block(f: str) -> str:
    return "abdomen" if f in sp.ABD_FEATURES else "proboscis" if f in sp.PER_FEATURES else "history"


def _brier(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.mean((p[m] - y[m]) ** 2)) if m.any() else np.nan


def cmd_analyze(a) -> None:
    out, data = Path(a.out_dir), Path(a.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    perm_dir = data / "N_perm"
    perm_dir.mkdir(parents=True, exist_ok=True)
    if a.force:
        for p in perm_dir.glob("*.npz"):
            p.unlink()
    df = pd.read_parquet(data / "N_features.parquet")
    cap = a.n_perm_cap if a.n_perm_cap is not None else 10 ** 9

    # 1. one evaluate_row per ROWS entry
    results = []
    for spec in sp.ROWS:
        keep = spec.kind in ("primary", "unstarved") or spec.row_id == "starved"
        r = sp.evaluate_row(df, spec, n_repeats=a.repeats, n_boot=a.boots, n_perm=min(spec.n_perm, cap),
                            workers=a.workers, checkpoint_dir=perm_dir, keep_oof=keep)
        results.append(r)
        if spec.base is None:
            print(f"[analyze] {spec.row_id}: {r['metric']} = {_fmt(r['model_score'])} "
                  f"(n = {r['n_trials']} trials, {r['n_flies']} flies) [{r['status']}]")
        else:
            print(f"[analyze] {spec.row_id}: {r['metric']} Δ = {_fmt(r['delta'])} "
                  f"[{_fmt(r['delta_lo'])}, {_fmt(r['delta_hi'])}], p = {_fmt(r['p_perm'])} "
                  f"(n = {r['n_trials']} trials, {r['n_flies']} flies) [{r['status']}]")
    by_id = {r["row_id"]: r for r in results}
    prim = [r for r in results if r["kind"] == "primary"]

    # 2. N_primary: D1's confirmatory family (three rows, Holm across them)
    P = _with_holm(_result_frame(prim))
    P["best_baseline"] = [_best_baseline(r, by_id, r["sens_set"]) for r in prim]
    _write(P, out / "N_primary.csv")

    # 3. N_delta_auc: every other row with a base on a binary target
    others = [r for r in results if r["kind"] != "primary" and r["base"] is not None
              and r["target"] in ("responded", "tuck_onset")]
    _write(_with_holm(_result_frame(others)), out / "N_delta_auc.csv")

    # 4. N_peak_r2
    _write(_with_holm(_result_frame([r for r in results if r["kind"] == "peak"])), out / "N_peak_r2.csv")

    # 5. N_model_metrics, one line per fitted model per row
    mm, seen = [], set()
    for r in results:
        sl = set_label(r["set"])
        shuffled = r["kind"] == "label_shuffle"
        lines = [("full (labels shuffled)" if shuffled else r["model"], r["model_score"], r["model_lo"],
                  r["model_hi"], r["model_rep_sd"], r["pr_auc_model"], r["brier_model"])]
        if r["base"] is not None:
            lines.append((r["base"], r["base_score"], r["base_lo"], r["base_hi"], np.nan, r["pr_auc_base"],
                          r["brier_base"]))
        for name, sc, lo, hi, sd, pr, br in lines:
            key = (r["target"], r["set"], r["family"], r["validation"], r["window"], name)
            if key in seen:
                continue
            seen.add(key)
            mm.append(dict(target=r["target"], set=r["set"], set_label=sl, family=r["family"],
                           validation=r["validation"], window=r["window"], model_name=name, metric=r["metric"],
                           status=r["status"], score=sc, ci_lo=lo, ci_hi=hi, rep_sd=sd, pr_auc=pr,
                           prevalence=r["prevalence"], brier=br, brier_ref=r["brier_ref"],
                           n_trials=r["n_trials"], n_flies=r["n_flies"], n_events=r["n_events"],
                           n_event_flies=r["n_event_flies"]))
    mm_cols = ["target", "set", "set_label", "family", "validation", "window", "model_name", "metric", "status",
               "score", "ci_lo", "ci_hi", "rep_sd", "pr_auc", "prevalence", "brier", "brier_ref", "n_trials",
               "n_flies", "n_events", "n_event_flies"]
    _write(pd.DataFrame(mm, columns=mm_cols), out / "N_model_metrics.csv")

    # 11 (run before 6). 3Oct held-out evaluation, one row per both_{w} training set
    held = {w: sp.heldout_eval(df, f"both_{w}", n_boot=a.boots) for w in cd.SENSITIVITY_SETS}
    hrows = []
    for w, h in held.items():
        hrows.append({**{k: h.get(k, np.nan) for k in _HELD_COLS}, "set_label": set_label(f"both_{w}")})
    _write(pd.DataFrame(hrows, columns=_HELD_COLS), out / "N_heldout_3oct.csv")

    # 6. OOF predictions and calibration
    oofs = []
    cal = []
    for r in prim:
        w = r["sens_set"]
        oof = r.get("oof")
        if oof is None or not oof["p_model"].notna().any():
            continue
        oofs.append(oof.assign(row_id=r["row_id"]))
        panels = [("All trials", np.ones(len(oof), bool)),
                  (STARVED_LABEL, (oof["cohort"] == "odor10sp").to_numpy()),
                  (cd.SENSITIVITY_SET_LABELS[w], cd.sensitivity_set_mask(oof, w).to_numpy())]
        for panel, m in panels:
            o = oof[m]
            for model, col in (("B2", "p_base"), ("full", "p_model")):
                t = sp.calibration_table(o["y"], o[col], o["fly_id"], n_boot=a.boots)
                t["row_id"], t["panel"], t["model"], t["brier"] = r["row_id"], panel, model, _brier(o["y"], o[col])
                t["panel_n_trials"], t["panel_n_flies"] = int(len(o)), int(o["fly_id"].nunique())
                cal.append(t)
    fly_of = df.drop_duplicates("trial_key").set_index("trial_key")["fly_id"]
    for w, h in held.items():
        if h["status"] != "ok":
            continue
        o = h["oof"].assign(fly_id=lambda x: x["trial_key"].map(fly_of))
        for model, col in (("B2", "p_base"), ("full", "p_model")):
            t = sp.calibration_table(o["y"], o[col], o["fly_id"], n_boot=a.boots)
            t["row_id"], t["panel"], t["model"], t["brier"] = (f"heldout_{w}", cd.COHORTS["3oct_july"].label,
                                                               model, _brier(o["y"], o[col]))
            t["panel_n_trials"], t["panel_n_flies"] = int(len(o)), int(o["fly_id"].nunique())
            cal.append(t)
    oof_all = pd.concat(oofs, ignore_index=True) if oofs else pd.DataFrame(
        columns=["trial_key", "cohort", "phase", "odor", "fly_id", "y", "p_model", "p_base", "row_id"])
    oof_all.to_parquet(data / "N_oof_primary.parquet", index=False)
    cal_cols = ["row_id", "panel", "model", "brier", "bin", "p_mean", "rate", "ci_lo", "ci_hi", "n_trials",
                "n_flies", "floor_ok", "panel_n_trials", "panel_n_flies"]
    _write(pd.concat(cal, ignore_index=True) if cal else pd.DataFrame(columns=cal_cols),
           out / "N_calibration.csv", cal_cols)

    # 7. coefficients
    keep_f = set(sp.STATE_FEATURES) | set(sp.HIST_COLS)
    co = []
    for r in prim:
        c = r.get("coefs")
        if c is None or not len(c):
            continue
        c = c.assign(feature=c["feature"].str.split("__", n=1).str[-1])
        c = c[c["feature"].isin(keep_f)]
        for f, g in c.groupby("feature"):
            co.append(dict(row_id=r["row_id"], feature=f, block=_coef_block(f), coef_mean=g["coef"].mean(),
                           coef_p2_5=np.percentile(g["coef"], 2.5), coef_p97_5=np.percentile(g["coef"], 97.5),
                           n_fits=int(len(g)), n_trials=r["n_trials"], n_flies=r["n_flies"]))
    co_cols = ["row_id", "feature", "block", "coef_mean", "coef_p2_5", "coef_p97_5", "n_fits", "n_trials",
               "n_flies"]
    _write(pd.DataFrame(co, columns=co_cols), out / "N_coefficients.csv")

    # 8. within/between GEE: one Holm family per component across every set x feature row
    gee_sets = [s for s in sp.SET_NAMES if s.startswith("both_")] + ["starved"] + \
               [s for s in sp.SET_NAMES if s.startswith("unstarved_")]
    parts = []
    for s in gee_sets:
        g = sp.within_between_gee(df[sp.set_mask(df, s)], "responded")
        g.insert(0, "set_label", set_label(s))
        g.insert(0, "set", s)
        parts.append(g)
    G = pd.concat(parts, ignore_index=True)
    G["p_holm"] = np.nan
    for comp in G["component"].unique():
        m = (G["component"] == comp).to_numpy()
        G.loc[m, "p_holm"] = fly_stats.holm(G.loc[m, "p"].to_numpy(dtype=float))
    cols = ["set", "set_label"] + [c for c in G.columns if c not in ("set", "set_label", "p_holm")]
    cols.insert(cols.index("p") + 1, "p_holm")
    _write(G, out / "N_within_between_gee.csv", cols)

    # 9. response by decile of the abdomen moving fraction
    panels = [(STARVED_LABEL + ", test after training",
               df["cohort"].eq("odor10sp") & df["phase"].eq("testing"))]
    for w in cd.SENSITIVITY_SETS:
        panels.append((cd.SENSITIVITY_SET_LABELS[w], cd.sensitivity_set_mask(df, w)))
    scored3 = df["cohort"].eq("3oct_july") & df["responded"].notna()
    if scored3.any():
        panels.append((cd.COHORTS["3oct_july"].label, scored3))
    big = pd.concat([df[m].assign(panel=p) for p, m in panels], ignore_index=True)
    dec_cols = ["panel", "bin", "x_lo", "x_hi", "x_mean", "n_trials", "n_flies", "rate", "ci_lo", "ci_hi",
                "floor_ok", "panel_rate", "panel_n_trials", "panel_n_flies"]
    _write(sp.decile_table(big, "abd_frac_moving", "responded", "panel", n_boot=a.boots),
           out / "N_response_by_decile.csv", dec_cols)

    # 10. per-odor delta AUC on the shared odors
    shared = sp.shared_odors(df)
    bo = []
    for rid in ["starved"] + [f"unstarved_{w}" for w in cd.SENSITIVITY_SETS]:
        res = by_id.get(rid)
        if res is None or res.get("oof") is None:
            continue
        t = sp.split_delta(res["oof"], res["P_model"], res["P_base"], "odor", levels=shared,
                           all_label="all shared odors", n_boot=a.boots, seed=0)
        t.insert(0, "set_label", set_label(res["set"]))
        t.insert(0, "row_id", rid)
        bo.append(t)
    bo_cols = ["row_id", "set_label", "level", "n_trials", "n_flies", "n_events", "n_event_flies", "floor_ok",
               "status", "delta", "delta_lo", "delta_hi"]
    _write(pd.concat(bo, ignore_index=True) if bo else pd.DataFrame(columns=bo_cols),
           out / "N_delta_auc_by_odor.csv", bo_cols)

    # 12. synthetic known-answer checks
    syn = sp.synthetic_checks(n_repeats=a.repeats, n_boot=a.boots, n_perm=min(200, cap), workers=a.workers)
    _write(syn, out / "N_synthetic_checks.csv")
    print("[analyze] done")


# ------------------------------------------------------------------------------------------------ figures N1-N8
FIG_NAMES = ("N1_response_rate_vs_preodor_abdomen_activity.png", "N2_delta_auc_vs_baselines.png",
             "N3_calibration.png", "N4_coefficients.png", "N5_within_vs_between_fly.png",
             "N6_secondary_and_tertiary_targets.png", "N8_contrast_delta_auc_by_odor.png")
HELDOUT_FIG = "N7_3oct_heldout.png"
OR_TICKS = (0.25, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
PRE_CAPTION = ("Pre set: starved, after training vs unstarved, naive. Odor10sP has no pre-test; "
               "its rows are always its test after training.")
FEATURE_LABELS = {
    "abd_frac_moving": "abdomen: fraction of time moving",
    "abd_speed_mean": "abdomen: mean speed",
    "abd_move_count": "abdomen: number of movements",
    "abd_bend_sd": "abdomen: spread of the bend angle",
    "abd_dist_mean": "abdomen: mean distance to rest position",
    "abd_dist_sd": "abdomen: spread of the distance to rest",
    "abd_since_move_s": "abdomen: seconds since last movement",
    "per_rest_offset": "proboscis: rest position vs fly's median",
    "per_path": "proboscis: path length (mean speed)",
    "per_ext_count": "proboscis: number of extensions",
    "per_spont": "proboscis: spontaneous extension",
    "per_tuck_count": "proboscis: number of tucks",
    "hist_prev": "previous trial's response",
    "hist_prev_missing": "no previous trial",
    "hist_loto": "fly's response rate on its other trials",
}
MODEL_LABELS = {"B0": "B0: odor, position, group", "B1": "B1: B0 + previous outcome",
                "B2": "B2: B1 + fly's rate", "full": "full: B2 + pre-odor state",
                "B2+abdomen": "B2 + abdomen state only", "B2+proboscis": "B2 + proboscis state only",
                "full (labels shuffled)": "full, labels shuffled"}
MODEL_ORDER = ("B0", "B1", "B2", "full", "B2+abdomen", "B2+proboscis", "full (labels shuffled)")
KIND_LABELS = {
    "primary": "primary (Holm across the three sets)",
    "full_vs_B1": "full vs B1 (no fly-rate baseline)",
    "full_vs_B0": "full vs B0 (design columns only)",
    "xgboost": "gradient-boosted trees instead of logistic",
    "lobo": "leave-one-batch-out validation",
    "guard_window": "state window ends 0.5 s before odor",
    "abdomen_block": "abdomen features only vs B2",
    "proboscis_block": "proboscis features only vs B2",
    "unstarved": "unstarved flies alone (shared odors)",
    "starved": "starved flies, Odor10sP test (shared odors)",
    "starved_control": "starved control flies only (shared odors)",
}
KIND_ORDER = ("full_vs_B1", "full_vs_B0", "xgboost", "lobo", "guard_window", "abdomen_block", "proboscis_block",
              "unstarved", "starved", "starved_control")
CONTRAST_KINDS = ("unstarved", "starved", "starved_control")
CONTRAST_NOTE = "contrast rows (shared odors; per-odor cells in N8)"
NOTE_BOX = dict(boxstyle="square,pad=0.2", fc="white", ec="none")      # backing for text a reference line crosses
PERM_KEY = "permutation-test statistic (first CV repeat)"               # the open diamond on each null band
PERM_MS = {False: 6.5, True: 7.5}      # its size on a plain / bold row; a 'D' spans 1.41 x its size, a circle 1 x
BAND_NOTE = ("grey band = feature-block permutation null (2.5-97.5 %) on the first cross-validation repeat; the "
             "permutation test compares the open diamond ({stat} on that same repeat) with it, not the filled point")


def response_label(threshold: int) -> str:
    return f"response (score ≥ {threshold})"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _short_set(name: str) -> str:
    """One-line name of an analysis set; the three Sensitivity sets are always named in words."""
    if name.startswith("both_"):
        return cd.SENSITIVITY_SET_LABELS[name[5:]]
    return set_label(name)


def _wrap(text: str, width: int = 40) -> str:
    """Break a set label at its joints only, so a Sensitivity set's name is never split across lines."""
    return text.replace(" + Sensitivity", " +\nSensitivity").replace(", shared odors", ",\nshared odors")


def _new_fig(w, h, title, subtitle, *, top_in=1.55, bottom_in=0.9, sub_width=150):
    plt = _plt()
    fig = plt.figure(figsize=(w, h))
    fig_style.figure_header(fig, title, subtitle, width=sub_width)
    fig._n_margins = (1 - top_in / h, bottom_in / h)
    return fig


def _foot(fig, *extra) -> None:
    """TEXT2 footnote under the panels: PRE_CAPTION on its own line, then any figure-specific lines."""
    h = fig.get_size_inches()[1]
    y0 = min([a.get_position().y0 for a in fig.axes if a.get_visible()] or [0.0])
    lines = [PRE_CAPTION]
    for e in extra:
        lines.extend(textwrap.wrap(e, 175))
    for i, ln in enumerate(lines):
        fig.text(0.01, y0 - (0.75 + 0.19 * i) / h, ln, ha="left", va="top", fontsize=9, color=fig_style.TEXT2)


def _note(ax, text, y=0.5, **kw):
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="center", fontsize=9, color=fig_style.TEXT2,
            **kw)


def _style(ax, title, xlabel, ylabel=None):
    fig_style.style_axes(ax)
    ax.set_title(title, fontsize=10, color=fig_style.TEXT)
    ax.set_xlabel(xlabel, fontsize=10, color=fig_style.TEXT)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=10, color=fig_style.TEXT)


def _tab(df: pd.DataFrame, col: str, value) -> pd.DataFrame:
    return df[df[col] == value] if col in df.columns else df.iloc[0:0]


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _bool(s) -> pd.Series:
    return s.map(lambda v: str(v).lower() in ("true", "1", "1.0"))


def _lims(vals, default, pad=0.06, include=()):
    v = np.array([x for x in list(vals) + list(include) if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return default
    lo, hi = float(v.min()), float(v.max())
    d = (hi - lo) * pad or 0.05
    return lo - d, hi + d


def _no_rows(ax):
    _note(ax, "no rows")


# ----------------------------------------------------------------------------------------------------- N1
def fig_n1(dec, *, threshold):
    ink = fig_style
    panels = [(STARVED_LABEL + ", test after training", ink.GROUP["odor10sp"])]
    panels += [(cd.SENSITIVITY_SET_LABELS[w], ink.GROUP["sensitivity"]) for w in cd.SENSITIVITY_SETS]
    if cd.COHORTS["3oct_july"].label in set(dec.get("panel", [])):
        panels.append((cd.COHORTS["3oct_july"].label, ink.GROUP["3oct_july"]))
    n = len(panels)
    fig = _new_fig(4.4 * n, 5.6, "Does a more active abdomen before the odor go with a response?",
                   f"{response_label(threshold)} rate by decile of the fraction of the 10 s before odor with the abdomen "
                   "moving. Points pool trials (responses over trials, never an average of per-fly averages); bars are "
                   "95 % flies-then-trials bootstrap intervals. Unflagged flies with a usable abdomen, no light-only "
                   "trials; Odor10sP flies are tested after training.")
    axs = fig.subplots(1, n, sharey=True)
    axs = np.atleast_1d(axs)
    fig.subplots_adjust(top=fig._n_margins[0] - 0.02, bottom=fig._n_margins[1] + 0.03, wspace=0.12,
                        left=0.05, right=0.99)
    xs = pd.to_numeric(dec.get("x_mean", pd.Series(dtype=float)), errors="coerce")
    xlim = _lims(xs, (0.0, 1.0), pad=0.08)
    for ax, (name, color) in zip(axs, panels):
        d = _tab(dec, "panel", name)
        title = _wrap(name)
        if len(d):
            title += "\n" + fig_style.n_text(int(d["panel_n_trials"].iloc[0]), int(d["panel_n_flies"].iloc[0]))
        _style(ax, title, "fraction of 10 s pre-odor, abdomen moving",
               "pooled " + response_label(threshold) + " rate" if ax is axs[0] else None)
        ax.set_ylim(0, 1)
        ax.set_xlim(*xlim)
        if d.empty:
            _no_rows(ax)
            continue
        ok = d[_bool(d["floor_ok"])]
        bad = d[~_bool(d["floor_ok"])]
        rate = float(d["panel_rate"].iloc[0])
        ax.axhline(rate, color=fig_style.NULL, ls="--", lw=1.2)
        ax.text(0.98, 0.97, "dashed line = this panel's\noverall rate (no relationship)", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=fig_style.TEXT2)
        if len(bad):
            ax.plot(bad["x_mean"], bad["rate"], ls="none", marker="o", mfc="none", mec=fig_style.NULL, color=fig_style.NULL, ms=7)
            ax.text(0.02, 0.80, f"underpowered (n = {int(bad['n_trials'].sum())} trials in {len(bad)} "
                    "deciles; hollow grey)", transform=ax.transAxes, ha="left", va="top", fontsize=9,
                    color=fig_style.TEXT2, wrap=True)
        if len(ok):
            ax.errorbar(ok["x_mean"], ok["rate"], yerr=[ok["rate"] - ok["ci_lo"], ok["ci_hi"] - ok["rate"]],
                        fmt="o", color=color, ms=6, capsize=3, lw=1.3)
    _foot(fig, "Descriptive; N2 tests it. Deciles of the abdomen-moving fraction in the 10 s before odor onset; "
               "a decile is drawn solid only with ≥ 8 flies and ≥ 20 trials.")
    return fig


# ----------------------------------------------------------------------------------------------------- shared
def _forest_rows(ax, rows, *, xlabel, count_cols, with_p, pad_bottom=3.2):
    """Draw forest rows. rows: list of ('header', text), ('note', text), ('gap',) or ('row', label, Series, bold).

    Headers (bold) and notes (TEXT2) sit in the label column on rows of their own, right-aligned with the row labels,
    so they never cross the zero line, a spine or the count column. Returns the y span drawn, in row units."""
    import matplotlib as mpl
    T, N = fig_style.TEXT, fig_style.NULL
    label_col = ax.get_yaxis_text1_transform(mpl.rcParams["ytick.major.size"] + mpl.rcParams["ytick.major.pad"])[0]
    ys, labels, y = [], [], 0.0
    for item in rows:
        y -= 1.0
        if item[0] == "gap":
            y -= 0.35
            continue
        if item[0] in ("header", "note"):
            head = item[0] == "header"
            ax.text(0, y, item[1], transform=label_col, ha="right", va="center", fontsize=9.5 if head else 9,
                    fontweight="bold" if head else "normal", color=T if head else fig_style.TEXT2)
            continue
        _, label, r, bold = item
        ys.append(y)
        labels.append(label)
        nt, nf = int(_num(r.get("n_trials"))), int(_num(r.get("n_flies")))
        ok = str(r.get("status")) == "ok" and np.isfinite(_num(r.get("delta")))
        fw = "bold" if bold else "normal"
        if not ok:
            txt = f"underpowered (n = {nt} trials, {nf} flies)"
            ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
                    color=fig_style.TEXT2)
            continue
        if np.isfinite(_num(r.get("null_lo"))) and np.isfinite(_num(r.get("null_hi"))):
            ax.plot([r["null_lo"], r["null_hi"]], [y, y], color=N, lw=9, solid_capstyle="butt", zorder=1)
            if np.isfinite(_num(r.get("perm_observed"))):
                # the statistic p_perm compares with this band (first CV repeat), not the bootstrap estimate: a hollow
                # diamond above the filled point, so neither hides the other when they coincide (leave-one-batch-out)
                ax.plot([r["perm_observed"]], [y], marker="D", ms=PERM_MS[bold], mfc="none", mec=T, mew=1.3,
                        color=T, ls="none", zorder=4.5)
        ax.plot([r["delta_lo"], r["delta_hi"]], [y, y], color=T, lw=2.4 if bold else 1.4, zorder=3)
        ax.plot([r["delta"]], [y], marker="o", color=T, ms=8 if bold else 6, ls="none", zorder=4)
        counts = " · ".join(f"{int(_num(r.get(c)))} {nm}" for c, nm in count_cols)
        if with_p:
            p, ph = _num(r.get("p_perm")), _num(r.get("p_holm"))
            counts += (f" | p = {p:.3f} (Holm {ph:.3f})" if np.isfinite(p) else " | not tested")
        ax.text(1.02, y, counts, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
                color=fig_style.TEXT2, fontweight=fw)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9, color=T)
    ax.set_ylim(y - pad_bottom, 0.6)
    ax.axvline(0, color=N, ls="--", lw=1.2, zorder=0)
    ax.set_xlabel(xlabel, fontsize=10, color=T)
    ax.yaxis.grid(False)
    return 0.6 - (y - pad_bottom)


def _forest_legend(ax, stat):
    """The key sits in the count column under the last row's counts, so the zero line never runs through it."""
    from matplotlib.lines import Line2D
    T = fig_style.TEXT
    h = [Line2D([], [], color=T, lw=1.6, marker="o", ms=6, label=f"{stat}, mean of the repeats, with 95 % CI"),
         Line2D([], [], color=fig_style.NULL, lw=9, solid_capstyle="butt", label="permutation null, 2.5-97.5 %"),
         Line2D([], [], color=T, ls="none", marker="D", ms=PERM_MS[False], mfc="none", mec=T, mew=1.3,
                label=PERM_KEY)]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(1.02, 0.0), borderaxespad=0.0, fontsize=9, frameon=False,
              labelcolor=fig_style.TEXT)


def _forest_vals(rows):
    """x values a forest axes must show: every drawn row's CI, null band and permutation-test statistic."""
    return [_num(it[2].get(c)) for it in rows if it[0] == "row" and str(it[2].get("status")) == "ok"
            for c in ("delta_lo", "delta_hi", "null_lo", "null_hi", "perm_observed")]


def _zero_label(ax, text):
    ax.text(0, 1.0, " " + text, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=9,
            color=fig_style.TEXT2)


def _frame_has(df, *cols):
    return all(c in df.columns for c in cols)


# ----------------------------------------------------------------------------------------------------- N2
def fig_n2(metrics, primary, deltas, *, threshold):
    plt = _plt()
    T, N = fig_style.TEXT, fig_style.NULL
    fig = _new_fig(21, 16, "Does the pre-odor state add to odor, trial position, cohort and the fly's own history?",
                   f"{response_label(threshold)}. Left: out-of-fold ROC AUC (fly-grouped 5-fold cross-validation, mean of the "
                   "repeats) with 95 % flies-then-trials bootstrap bars. Right: ΔAUC = full minus baseline; filled point "
                   "and bar = that bootstrap estimate and its 95 % CI; " + BAND_NOTE.format(stat="ΔAUC") + ". Top "
                   "right: the three confirmatory primary rows (Holm across them) on their own x scale; below: every "
                   "exploratory row.", sub_width=200)
    top, bot = fig._n_margins[0] - 0.03, fig._n_margins[1] + 0.02
    gs = fig.add_gridspec(3, 1, left=0.11, right=0.30, top=top, bottom=bot, hspace=0.75)
    m = metrics
    if _frame_has(m, "target", "family", "validation", "window"):
        m = m[(m["target"] == "responded") & (m["family"] == "logistic") & (m["validation"] == "sgkf")
              & (m["window"] == "pre")]
    vals = []
    for col in ("score", "ci_lo", "ci_hi"):
        if col in m.columns:
            vals += list(pd.to_numeric(m[col], errors="coerce"))
    xlim = _lims(vals, (0.3, 0.8), include=(0.5,))
    left_axes = []
    for i, w in enumerate(cd.SENSITIVITY_SETS):
        ax = fig.add_subplot(gs[i, 0])
        left_axes.append(ax)
        d = _tab(m, "set", f"both_{w}")
        n_txt = ""
        if len(d):
            n_txt = "\n" + fig_style.n_text(int(d["n_trials"].iloc[0]), int(d["n_flies"].iloc[0]))
        _style(ax, _wrap(set_label(f"both_{w}"), 46) + n_txt, "ROC AUC (out-of-fold, mean of the repeats)")
        ax.yaxis.grid(False)
        names = list(MODEL_ORDER)
        ys = {nm: len(names) - 1 - j for j, nm in enumerate(names)}
        ax.set_yticks(list(ys.values()))
        ax.set_yticklabels([MODEL_LABELS[nm] for nm in names], fontsize=9, color=T)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, len(names) + 0.4)
        ax.axvline(0.5, color=N, ls="--", lw=1.2)
        ax.text(0.5, 1.0, " chance", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=9,
                color=fig_style.TEXT2)
        if d.empty:
            _no_rows(ax)
            continue
        for nm in names:
            r = d[d["model_name"] == nm]
            if r.empty:
                continue
            r = r.iloc[0]
            if str(r["status"]) != "ok" or not np.isfinite(_num(r["score"])):
                continue
            ax.plot([r["ci_lo"], r["ci_hi"]], [ys[nm]] * 2, color=T, lw=1.5)
            shuffled = nm == "full (labels shuffled)"
            ax.plot([r["score"]], [ys[nm]], marker="o", ms=7, ls="none", color=T, mfc="white" if shuffled else T)
        if (d["status"].astype(str) != "ok").all():
            st = d.iloc[0]
            _note(ax, f"underpowered (n = {int(st['n_trials'])} trials, {int(st['n_flies'])} flies)")
    # right: the three confirmatory rows in their own axes and x scale (their CIs and nulls are ~0.03 wide, the starved
    # rows' ~0.3), then every exploratory responded row below on its own scale
    rows_p = []
    P = primary
    if len(P):
        rows_p.append(("header", KIND_LABELS["primary"]))
        for w in cd.SENSITIVITY_SETS:
            r = _tab(P, "sens_set", w)
            if len(r):
                rows_p.append(("row", _short_set(f"both_{w}"), r.iloc[0], True))
    rows_e = []
    D = deltas[deltas["target"] == "responded"] if _frame_has(deltas, "target") else deltas
    kinds = list(dict.fromkeys(D["kind"])) if _frame_has(D, "kind") else []
    kinds.sort(key=lambda k: KIND_ORDER.index(k) if k in KIND_ORDER else KIND_ORDER.index("unstarved") + 0.5)
    for k in kinds:
        rk = D[D["kind"] == k]
        rows_e.append(("header", KIND_LABELS.get(k, k)))
        if k in CONTRAST_KINDS:
            rows_e.append(("note", CONTRAST_NOTE))
        order = {w: i for i, w in enumerate(cd.SENSITIVITY_SETS)}
        rk = rk.assign(_o=[order.get(s, 9) for s in rk["sens_set"]]).sort_values("_o", kind="stable")
        for _, r in rk.iterrows():
            rows_e.append(("row", _short_set(str(r["set"])), r, False))
        rows_e.append(("gap",))
    xl = "ΔAUC (with pre-odor state − baseline)"

    def forest(ax, rows, title, pad_bottom):
        _style(ax, title, xl)
        if not any(it[0] == "row" for it in rows):
            _no_rows(ax)
            return 5.5
        vals = _forest_vals(rows)
        span = _forest_rows(ax, rows, xlabel=xl, with_p=True, pad_bottom=pad_bottom,
                            count_cols=[("n_trials", "trials"), ("n_flies", "flies"), ("n_events", "responses")])
        ax.set_xlim(*_lims(vals, (-0.2, 0.2), include=(0.0,)))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))     # room for "−0.015"-wide labels
        _zero_label(ax, "0 = no gain")
        return span

    x0, w_ax = 0.51, 0.21          # wide enough that a diamond 0.001 off its band visibly clears it
    ax_p, ax_e = fig.add_axes([x0, 0.6, w_ax, 0.1]), fig.add_axes([x0, 0.1, w_ax, 0.4])
    span_p = forest(ax_p, rows_p, "Confirmatory: ΔAUC of the full model over its baseline (responses)\n"
                    "x scale fitted to these three rows", 0.9)
    span_e = forest(ax_e, rows_e, "Exploratory: ΔAUC of the full model over its baseline (responses)\n"
                    "x scale fitted to these rows, not the confirmatory ones", 4.2)
    if any(it[0] == "row" for it in rows_e):
        _forest_legend(ax_e, "ΔAUC")
    # both axes get the same height per row; 1.2 in between holds the top axes' x label and the lower title
    unit = (top - bot - 1.2 / fig.get_size_inches()[1]) / (span_p + span_e)
    ax_p.set_position([x0, top - unit * span_p, w_ax, unit * span_p])
    ax_e.set_position([x0, bot, w_ax, unit * span_e])
    _foot(fig, "B0 = odor, trial position, cohort/group; B1 = B0 + previous outcome; B2 = B1 + the fly's response rate on "
               "its other trials; full = B2 + the pre-odor state. Primary and exploratory rows fit Odor10sP's test plus "
               "the Sensitivity rows of one set; contrast rows are restricted to the odors the starved and unstarved "
               "flies share. Leave-one-batch-out validation has one split, so its diamond sits on the filled point (the "
               "two statistics are the same number there).")
    return fig


# ----------------------------------------------------------------------------------------------------- N3 / N7
def _calib_panel(ax, sub, threshold, title):
    T, N = fig_style.TEXT, fig_style.NULL
    n_txt = ""
    if len(sub) and _frame_has(sub, "panel_n_trials", "panel_n_flies"):
        n_txt = "\n" + fig_style.n_text(int(sub["panel_n_trials"].iloc[0]), int(sub["panel_n_flies"].iloc[0]))
    _style(ax, title + n_txt, "predicted probability of a response", "observed " + response_label(threshold) + " rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0, 1], [0, 1], color=N, ls=":", lw=1.3)
    ax.text(0.98, 0.02, "dotted: perfect calibration", ha="right", va="bottom", fontsize=9, color=fig_style.TEXT2)
    if sub.empty:
        _no_rows(ax)
        return
    n_bad = 0
    for model, ls, mfc in (("full", "-", T), ("B2", "--", "white")):
        g = sub[sub["model"] == model].sort_values("bin")
        if g.empty:
            continue
        ok = g[_bool(g["floor_ok"])]
        bad = g[~_bool(g["floor_ok"])]
        n_bad += len(bad)
        b = float(g["brier"].iloc[0])
        label = f"{model} (Brier {b:.3f})"
        if len(bad):
            ax.plot(bad["p_mean"], bad["rate"], ls="none", marker="o", ms=5, mfc="none", mec=N, color=N)
        if len(ok):
            ax.errorbar(ok["p_mean"], ok["rate"], yerr=[ok["rate"] - ok["ci_lo"], ok["ci_hi"] - ok["rate"]], color=T,
                        ls=ls, marker="o", mfc=mfc, ms=5, capsize=2, lw=1.2, label=label)
        else:
            ax.plot([], [], color=T, ls=ls, marker="o", mfc=mfc, label=label)
    ax.legend(loc="upper left", fontsize=9, frameon=False, labelcolor=T)
    if n_bad:
        ax.text(0.02, 0.70, f"underpowered (n = {n_bad} bins, hollow grey)", fontsize=9, color=fig_style.TEXT2,
                transform=ax.transAxes, va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))


def fig_n3(cal, *, threshold):
    fig = _new_fig(15, 14.5, "Are the predicted response probabilities calibrated, and does the pre-odor state help?",
                   f"{response_label(threshold)}. Out-of-fold predicted probability (deciles of the prediction) against the "
                   "pooled observed rate; bars are 95 % flies-then-trials bootstrap intervals, drawn only for bins with "
                   "≥ 8 flies and ≥ 20 trials (smaller bins are hollow grey). One row per primary fit.",
                   top_in=1.5)
    gs = fig.add_gridspec(3, 3, left=0.07, right=0.99, top=fig._n_margins[0] - 0.045, bottom=fig._n_margins[1] + 0.03,
                          hspace=0.95, wspace=0.28)
    for i, w in enumerate(cd.SENSITIVITY_SETS):
        cols = ["All trials", STARVED_LABEL, cd.SENSITIVITY_SET_LABELS[w]]
        row = _tab(cal, "row_id", f"primary_{w}")
        for j, c in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            _calib_panel(ax, _tab(row, "panel", c), threshold, c)
            if j == 0:
                fig.text(ax.get_position().x0, ax.get_position().y1 + 0.62 / fig.get_size_inches()[1],
                         "Fit on " + set_label(f"both_{w}"), ha="left", va="bottom", fontsize=10.5,
                         fontweight="bold", color=fig_style.TEXT)
    _foot(fig, "Full is the model with the pre-odor state; B2 is odor, trial position, cohort/group, the previous outcome and "
               "the fly's response rate on its other trials. Legend values are Brier scores (lower is better).")
    return fig


def fig_n7(held, cal, *, threshold):
    T, N = fig_style.TEXT, fig_style.NULL
    fig = _new_fig(15, 13.5, "Does a model fitted on Odor10sP and Sensitivity carry over to 3Oct July?",
                   f"{response_label(threshold)}. Each Sensitivity set's fit is applied to the 3Oct July flies unchanged. "
                   "Left: ROC AUC with 95 % flies-then-trials bootstrap bars. Right: calibration of the same predictions. "
                   "3Oct July is never in a training set.", top_in=1.45)
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1], left=0.15, right=0.98, top=fig._n_margins[0] - 0.045,
                          bottom=fig._n_margins[1] + 0.03, hspace=0.9, wspace=0.35)
    vals = []
    for c in ("model_lo", "model_hi", "base_lo", "base_hi", "model_score", "base_score"):
        if c in held.columns:
            vals += list(pd.to_numeric(held[c], errors="coerce"))
    xlim = _lims(vals, (0.2, 0.9), include=(0.5,))
    for i, w in enumerate(cd.SENSITIVITY_SETS):
        ax = fig.add_subplot(gs[i, 0])
        h = _tab(held, "train_set", f"both_{w}")
        title = _wrap("Fit on " + set_label(f"both_{w}"), 44)
        if len(h):
            title += "\n" + fig_style.n_text(int(h["n_trials"].iloc[0]), int(h["n_flies"].iloc[0]))
        _style(ax, title, "ROC AUC on 3Oct July")
        ax.yaxis.grid(False)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, 2.0)
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["full", "B2"], fontsize=9, color=T)
        ax.axvline(0.5, color=N, ls="--", lw=1.2)
        ax.text(0.5, 1.0, " chance", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=9,
                color=fig_style.TEXT2)
        if h.empty:
            _no_rows(ax)
        elif str(h["status"].iloc[0]) != "ok":
            _note(ax, f"3Oct held-out: {h['status'].iloc[0]}")
        else:
            h = h.iloc[0]
            for y, pre, mfc in ((1, "model", T), (0, "base", "white")):
                ax.plot([h[f"{pre}_lo"], h[f"{pre}_hi"]], [y, y], color=T, lw=1.5)
                ax.plot([h[f"{pre}_score"]], [y], marker="o", ms=7, ls="none", color=T, mfc=mfc)
            if _num(h.get("n_unseen_odor")) > 0:
                ax.text(0.02, 0.5, f"{int(h['n_unseen_odor'])} trials use an odor the training set never had",
                        transform=ax.transAxes, fontsize=9, color=fig_style.TEXT2, va="center")
        ax2 = fig.add_subplot(gs[i, 1])
        _calib_panel(ax2, _tab(cal, "row_id", f"heldout_{w}"), threshold, "3Oct July calibration")
    _foot(fig, "Fitted on Odor10sP + Sensitivity, applied unchanged; never trained on 3Oct; old glue. Filled = full model, "
               "open = B2 baseline.")
    return fig


# ----------------------------------------------------------------------------------------------------- N4
def fig_n4(coefs, *, threshold):
    T, N = fig_style.TEXT, fig_style.NULL
    fig = _new_fig(17, 13.5, "Which pre-odor features carry the weight in the full model?",
                   f"{response_label(threshold)}. Coefficients of the full L2 logistic model per standard deviation of "
                   "each feature, averaged over the cross-validation fits; whiskers show the 2.5-97.5 % spread across "
                   "those fits. One panel per feature block and primary set; all panels share one x range.",
                   top_in=1.5)
    gs = fig.add_gridspec(3, 3, left=0.2, right=0.985, top=fig._n_margins[0] - 0.035, bottom=fig._n_margins[1] + 0.03,
                          hspace=0.6, wspace=0.95)
    blocks = (("abdomen", sp.ABD_FEATURES, fig_style.ABD), ("proboscis", sp.PER_FEATURES, fig_style.PER),
              ("history", sp.HIST_COLS, fig_style.TEXT2))
    lo = pd.to_numeric(coefs.get("coef_p2_5", pd.Series(dtype=float)), errors="coerce")
    hi = pd.to_numeric(coefs.get("coef_p97_5", pd.Series(dtype=float)), errors="coerce")
    xlim = _lims(list(lo) + list(hi), (-1, 1), include=(0.0,))
    for i, (block, feats, color) in enumerate(blocks):
        for j, w in enumerate(cd.SENSITIVITY_SETS):
            ax = fig.add_subplot(gs[i, j])
            c = _tab(_tab(coefs, "row_id", f"primary_{w}"), "block", block)
            title = f"{block}: {_wrap(set_label(f'both_{w}'), 40)}"
            if i == 0:
                allc = _tab(coefs, "row_id", f"primary_{w}")
                if len(allc):
                    title += "\n" + fig_style.n_text(int(allc["n_trials"].iloc[0]), int(allc["n_flies"].iloc[0]))
            _style(ax, title, "log-odds per SD (L2 logistic, full model)")
            ax.yaxis.grid(False)
            ax.set_xlim(*xlim)
            ax.set_ylim(len(feats) - 0.4, -1.1)
            ax.set_yticks(range(len(feats)))
            ax.set_yticklabels([FEATURE_LABELS[f] for f in feats], fontsize=9, color=T)
            ax.axvline(0, color=N, ls="--", lw=1.2)
            ax.text(0, 1.0, " 0 = no effect", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=9,
                    color=fig_style.TEXT2)
            if c.empty:
                _no_rows(ax)
                continue
            for k, f in enumerate(feats):
                r = c[c["feature"] == f]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.barh([k], [r["coef_mean"]], height=0.55, color=color)
                ax.plot([r["coef_p2_5"], r["coef_p97_5"]], [k, k], color=T, lw=1.4)
    _foot(fig, "Whiskers are the spread across the cross-validation fits, not a confidence interval. A feature block has one "
               "colour per panel; the panel title, not the colour, names the block.")
    return fig


# ----------------------------------------------------------------------------------------------------- N5
def fig_n5(gee, *, threshold):
    from matplotlib.lines import Line2D
    T, N = fig_style.TEXT, fig_style.NULL
    fig = _new_fig(20, 12, "Is the pre-odor state tied to a response within a fly, or only between flies?",
                   f"{response_label(threshold)}. GEE (logistic, exchangeable by fly) with one feature per fit, split into a "
                   "within-fly part (a trial's deviation from the fly's own mean) and a between-fly part (the fly's mean). "
                   "Odds ratio per SD with robust 95 % intervals. Sensitivity sets appear three ways; sets with too few "
                   "events per parameter are not fitted.", top_in=1.5)
    names = [f"both_{w}" for w in cd.SENSITIVITY_SETS] + ["starved"] + [f"unstarved_{w}" for w in cd.SENSITIVITY_SETS]
    gs = fig.add_gridspec(2, 4, left=0.2, right=0.985, top=fig._n_margins[0] - 0.045, bottom=fig._n_margins[1] + 0.03,
                          hspace=0.6, wspace=0.12)
    feats = list(sp.STATE_FEATURES)
    ors = []
    for c in ("or_lo", "or_hi"):
        if c in gee.columns:
            ors += list(pd.to_numeric(gee[c], errors="coerce"))
    ors = [v for v in ors if np.isfinite(v) and v > 0]
    xlim = (max(min(ors) * 0.8, 1e-2), min(max(ors) * 1.25, 1e2)) if ors else (0.25, 4.0)
    first = None
    for k, s in enumerate(names):
        ax = fig.add_subplot(gs[k // 4, k % 4])
        g = _tab(gee, "set", s)
        title = _wrap(set_label(s), 36)
        if len(g) and _frame_has(g, "n_obs", "n_groups"):
            title += "\n" + fig_style.n_text(int(g["n_obs"].iloc[0]), int(g["n_groups"].iloc[0]))
        _style(ax, title, "odds ratio per SD (GEE, robust 95 % CI)")
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ticks = [v for v in OR_TICKS if xlim[0] <= v <= xlim[1]]
        ax.set_xticks(ticks if len(ticks) >= 3 else [1.0])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.grid(False)
        ax.set_ylim(len(feats) - 0.4, -1.1)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([FEATURE_LABELS[f] if k % 4 == 0 else "" for f in feats], fontsize=9, color=T)
        ax.axvline(1, color=N, ls="--", lw=1.2)
        ax.text(1, 1.0, " 1 = no association", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=9, color=fig_style.TEXT2)
        if g.empty:
            _no_rows(ax)
            continue
        est = False
        for comp, off, mk, mfc in (("within", -0.17, "o", T), ("between", 0.17, "s", "white")):
            c = g[g["component"] == comp]
            for i, f in enumerate(feats):
                r = c[c["feature"] == f]
                if r.empty or not np.isfinite(_num(r.iloc[0].get("odds_ratio"))):
                    continue
                r = r.iloc[0]
                est = True
                ax.plot([r["or_lo"], r["or_hi"]], [i + off] * 2, color=T, lw=1.3)
                ax.plot([r["odds_ratio"]], [i + off], marker=mk, mfc=mfc, color=T, ms=6, ls="none")
                if np.isfinite(_num(r.get("p_holm"))) and r["p_holm"] < 0.05:
                    # star left of the significant component's own interval, on its own row
                    ax.text(r["or_lo"] / 1.06, i + off, "*", ha="right", va="center_baseline", fontsize=11,
                            color=T)
        if not est:
            st = str(g["status"].iloc[0])
            msg = f"{st}"
            if "EPV" in st:
                msg += (f"\n{int(g['n_events'].iloc[0])} events, {int(g['n_params'].iloc[0])} parameters "
                        f"(EPV {g['epv'].iloc[0]:.1f}; fitted only at EPV ≥ 10)")
            _note(ax, "\n".join(textwrap.fill(p, 26) for p in msg.split("\n")),
                  bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"), zorder=5)
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.axis("off")
    ax8.legend(handles=[Line2D([], [], color=T, marker="o", mfc=T, ls="-", label="within-fly (filled circle)"),
                        Line2D([], [], color=T, marker="s", mfc="white", ls="-", label="between-fly (open square)")],
               loc="center", fontsize=10, frameon=False, labelcolor=T)
    _foot(fig, "* marks the component (within or between) whose Holm p < 0.05, placed left of that component's "
               "interval. Holm-adjusted; Holm within each component (within-fly, between-fly) across all sets and features "
               "shown. GEE is a sensitivity check; the primary test is N2.")
    return fig


# ----------------------------------------------------------------------------------------------------- N6
def fig_n6(deltas, r2):
    fig = _new_fig(21, 7.5, "Do the pre-odor features also predict onset tucks or the size of the proboscis response?",
                   "Secondary targets, exploratory. Left: ΔAUC (full minus B2) for a proboscis tuck (retraction below rest) "
                   "starting 0-3 s after odor onset; right: "
                   "ΔR² (full minus B2) for the peak proboscis extension in the first 10 s of odor. Filled point and bar "
                   "= bootstrap estimate (mean of the repeats) and its 95 % flies-then-trials interval; "
                   + BAND_NOTE.format(stat="ΔAUC or ΔR²") + ". Each Sensitivity set is shown separately.",
                   top_in=1.45, sub_width=200)
    gs = fig.add_gridspec(1, 2, left=0.20, right=0.84, top=fig._n_margins[0] - 0.08, bottom=fig._n_margins[1] + 0.08,
                          wspace=1.15, width_ratios=[1, 1])
    specs = [("tuck", "tuck_starved", deltas, "ΔAUC, onset tuck (with pre-odor state − B2)", "n_events", "tucks",
              "onset tuck"),
             ("peak", None, r2, "ΔR², peak PER in the first 10 s of odor", None, None,
              "peak proboscis extension")]
    for i, (kind, extra, df, xl, ecol, ename, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        _style(ax, title, xl)
        rows = []
        for w in cd.SENSITIVITY_SETS:
            r = _tab(df, "row_id", f"{kind}_{w}")
            if len(r):
                rows.append(("row", _short_set(f"both_{w}"), r.iloc[0], False))
        if extra:
            r = _tab(df, "row_id", extra)
            if len(r):
                rows.append(("row", set_label("starved"), r.iloc[0], False))
        if not rows:
            _no_rows(ax)
            continue
        cc = [("n_trials", "trials"), ("n_flies", "flies")] + ([(ecol, ename)] if ecol else [])
        _forest_rows(ax, rows, xlabel=xl, count_cols=cc, with_p=False)
        ax.set_xlim(*_lims(_forest_vals(rows), (-0.2, 0.2), include=(0.0,)))
        if kind == "tuck":      # the key sits in the count column between the panels, under the tuck counts
            _forest_legend(ax, "ΔAUC or ΔR²")
        _zero_label(ax, "0 = no gain")
        if kind == "tuck":      # white backing above the zero line; inset so the box leaves the left spine whole
            ax.text(0.015, 0.02, "tuck detector validated on Odor10sP only", transform=ax.transAxes, ha="left",
                    va="bottom", fontsize=9, color=fig_style.TEXT2, bbox=NOTE_BOX, zorder=5)
    _foot(fig, "Rows fit Odor10sP's test plus the Sensitivity rows of one set (cohort as a feature); the starved row is "
               "Odor10sP's test alone.")
    return fig


# ----------------------------------------------------------------------------------------------------- N8
def fig_n8(by_odor, *, threshold):
    T, N = fig_style.TEXT, fig_style.NULL
    fig = _new_fig(20, 9.5, "Does the pre-odor state help more for starved or for unstarved flies, odor by odor?",
                   f"{response_label(threshold)}. ΔAUC (full − B2) on each odor's out-of-fold predictions of the row's "
                   "own fit (no refit); a cell needs ≥ 20 responses from ≥ 8 flies; confidence intervals only, no test. "
                   "Starved flies are Odor10sP's test after training; unstarved flies are Sensitivity, shown three ways.",
                   top_in=1.5)
    rows_ids = ["starved"] + [f"unstarved_{w}" for w in cd.SENSITIVITY_SETS]
    gs = fig.add_gridspec(1, 4, left=0.13, right=0.99, top=fig._n_margins[0] - 0.02, bottom=fig._n_margins[1] + 0.05,
                          wspace=0.08)
    levels = list(dict.fromkeys(by_odor["level"])) if _frame_has(by_odor, "level") else []
    vals = []
    for c in ("delta", "delta_lo", "delta_hi"):
        if c in by_odor.columns:
            vals += list(pd.to_numeric(by_odor[c], errors="coerce"))
    xlim = _lims(vals, (-0.3, 0.3), include=(0.0,))
    first = None
    for k, rid in enumerate(rows_ids):
        ax = fig.add_subplot(gs[0, k])
        d = _tab(by_odor, "row_id", rid)
        title = _wrap(set_label(rid), 34)
        alld = d[d["level"] == "all shared odors"] if len(d) else d
        if len(alld):
            title += "\n" + fig_style.n_text(int(alld["n_trials"].iloc[0]), int(alld["n_flies"].iloc[0]))
        _style(ax, title, "ΔAUC (full − B2) within the odor")
        ax.yaxis.grid(False)
        ax.set_xlim(*xlim)
        ax.axvline(0, color=N, ls="--", lw=1.2)
        ax.text(0, 0.0, " 0 = no gain", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=9,
                color=fig_style.TEXT2)
        if levels:
            ax.set_ylim(len(levels) - 0.4, -0.6)
            ax.set_yticks(range(len(levels)))
            ax.set_yticklabels(levels if k == 0 else [""] * len(levels), fontsize=9, color=T)
        if d.empty:
            _no_rows(ax)
            continue
        for i, lv in enumerate(levels):
            r = d[d["level"] == lv]
            if r.empty:
                continue
            r = r.iloc[0]
            if str(r["status"]) == "ok" and np.isfinite(_num(r["delta"])):
                bold = lv == "all shared odors"
                ax.plot([r["delta_lo"], r["delta_hi"]], [i, i], color=T, lw=2.2 if bold else 1.4)
                ax.plot([r["delta"]], [i], marker="o", color=T, ms=8 if bold else 6, ls="none")
            else:      # white backing above the zero line, which would otherwise run through the label
                ax.text(0.03, i, f"underpowered (n = {int(r['n_trials'])} trials, {int(r['n_events'])} responses)",
                        transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9, color=fig_style.TEXT2,
                        bbox=NOTE_BOX, zorder=5)
    _foot(fig, "Starved row: Odor10sP's test trials. Unstarved rows: the Sensitivity rows of one set. Both are restricted to "
               "the odors the two groups share; 'all shared odors' pools them.")
    return fig


# ----------------------------------------------------------------------------------------------------- plot
def cmd_plot(a) -> None:
    out, data = Path(a.out_dir), Path(a.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = int(json.loads((data / "N_build_meta.json").read_text())["binary_threshold"])

    def r(name):
        return pd.read_csv(out / name)

    held = r("N_heldout_3oct.csv")
    figs = {FIG_NAMES[0]: fig_n1(r("N_response_by_decile.csv"), threshold=k),
            FIG_NAMES[1]: fig_n2(r("N_model_metrics.csv"), r("N_primary.csv"), r("N_delta_auc.csv"), threshold=k),
            FIG_NAMES[2]: fig_n3(r("N_calibration.csv"), threshold=k),
            FIG_NAMES[3]: fig_n4(r("N_coefficients.csv"), threshold=k),
            FIG_NAMES[4]: fig_n5(r("N_within_between_gee.csv"), threshold=k),
            FIG_NAMES[5]: fig_n6(r("N_delta_auc.csv"), r("N_peak_r2.csv")),
            FIG_NAMES[6]: fig_n8(r("N_delta_auc_by_odor.csv"), threshold=k)}
    if (held["status"].astype(str) == "ok").any():
        figs[HELDOUT_FIG] = fig_n7(held, r("N_calibration.csv"), threshold=k)
    for name, fig in figs.items():
        fig_style.save(fig, out / name)
    print(f"[plot] {len(figs)} figures")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("build", "analyze", "plot", "all"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=sp.N_REPEATS)
    p.add_argument("--boots", type=int, default=sp.N_BOOT)
    p.add_argument("--n-perm-cap", type=int, default=None)
    p.add_argument("--force", action="store_true", help="delete <data>/N_perm/*.npz first")
    p.add_argument("--out-dir", default=str(OUT_DEFAULT))
    p.add_argument("--data-dir", default=str(DATA_DEFAULT))
    return p


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if a.command in ("build", "all"):
        cmd_build(a)
    if a.command in ("analyze", "all"):
        cmd_analyze(a)
    if a.command in ("plot", "all"):
        cmd_plot(a)


if __name__ == "__main__":
    main()
