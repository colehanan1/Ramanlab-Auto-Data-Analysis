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
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fly_stats  # noqa: E402
from per_analysis import state_predict as sp  # noqa: E402

DATA_DEFAULT = cd.DATA_DIR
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
        return f"{cd.COHORTS['odor10sp'].label} test + {cd.SENSITIVITY_SET_LABELS[name[5:]]}"
    if name == "starved":
        return cd.COHORTS["odor10sp"].label + " test, shared odors"
    if name == "starved_control":
        return cd.COHORTS["odor10sp"].label + " test, shared odors, control flies only"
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
                  (cd.COHORTS["odor10sp"].label, (oof["cohort"] == "odor10sp").to_numpy()),
                  (cd.SENSITIVITY_SET_LABELS[w], cd.sensitivity_set_mask(oof, w).to_numpy())]
        for panel, m in panels:
            o = oof[m]
            for model, col in (("B2", "p_base"), ("full", "p_model")):
                t = sp.calibration_table(o["y"], o[col], o["fly_id"], n_boot=a.boots)
                t["row_id"], t["panel"], t["model"], t["brier"] = r["row_id"], panel, model, _brier(o["y"], o[col])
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
            cal.append(t)
    oof_all = pd.concat(oofs, ignore_index=True) if oofs else pd.DataFrame(
        columns=["trial_key", "cohort", "phase", "odor", "fly_id", "y", "p_model", "p_base", "row_id"])
    oof_all.to_parquet(data / "N_oof_primary.parquet", index=False)
    cal_cols = ["row_id", "panel", "model", "brier", "bin", "p_mean", "rate", "ci_lo", "ci_hi", "n_trials",
                "n_flies", "floor_ok"]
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
                           n_fits=int(len(g))))
    co_cols = ["row_id", "feature", "block", "coef_mean", "coef_p2_5", "coef_p97_5", "n_fits"]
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
    panels = [(cd.COHORTS["odor10sp"].label + ", test after training",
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


def cmd_plot(a) -> None:                                   # figures N1-N8 arrive with Task 10
    raise NotImplementedError("plot arrives in Task 10")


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
    if a.command == "plot":
        cmd_plot(a)


if __name__ == "__main__":
    main()
