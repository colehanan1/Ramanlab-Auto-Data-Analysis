#!/usr/bin/env python3
"""PER retractions ("tucks"), resting position and pre-odor activity — hand-run analysis.

Spec: docs/superpowers/specs/2026-12-08-per-retraction-analysis-design.md
Proboscis data = production fbpipe tracking only. Output: /home/ramanlab/Documents/cole/Results/PER-Retractions/

    python3 scripts/analysis/per_retractions.py review [--n 15] [--round 1]
    python3 scripts/analysis/per_retractions.py mark [--round 1] [--port 8765]   # marking page
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import tuck_data as td  # noqa: E402
from per_analysis import tuck_review as tr  # noqa: E402
from per_analysis import tuck_timing as tt  # noqa: E402
from per_analysis.cohort import COHORT  # noqa: E402
from per_analysis.tucks import TuckParams  # noqa: E402

ODOR10SP = ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"]   # review rounds only (detector fit)
PARAMS_JSON = td.RESULTS_ROOT / "_validation" / "detector_params.json"


def params() -> TuckParams:
    return TuckParams.load(PARAMS_JSON) if PARAMS_JSON.exists() else TuckParams()


def cmd_review(a) -> None:
    out = td.RESULTS_ROOT / "_validation" / (f"round{a.round}" if a.round > 1 else "")
    p = params()
    # Odor10sP (24 h starved) only — the user excluded every other dataset from the tuck review
    idx = td.trial_index(td.load_roster(ODOR10SP))
    lab = pd.read_csv(td.DATA_DIR / "blinded_video_scores.csv")
    print(f"[review] {len(idx)} trials, {idx['fly_id'].nunique()} flies")
    ev = tr.build_events(idx, p, td.eye_scale_table())
    ev = tr.join_labels(ev, lab, "user_score")
    pred = pd.read_csv(td.DATA_DIR / "model_predictions.csv", usecols=["dataset", "fly", "fly_number", "trial_label", "score"])
    ev = tr.join_labels(ev, pred.rename(columns={"score": "model_score"}), "model_score")
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "events_first_pass.csv", index=False)
    print("[review] events:", ev.groupby(["kind", "strict"]).size().to_dict())
    rs = tr.pick_review_set(ev, n_per_group=a.n, seed=a.round, depth_eu=p.depth_eu)
    rendered = [tr.render_item(r, out, p) for r in rs.itertuples()]
    rs = pd.concat([rs.reset_index(drop=True), pd.DataFrame(rendered)], axis=1)
    page, csv = tr.write_review(rs, out)
    print("[review] groups:", rs.groupby("group").size().to_dict(), "no clip:", int((rs["clip_mp4"] == "").sum()))
    print(page)
    print(csv)


def cmd_review2(a) -> None:
    """Round 2: clear tucks (``detect_clear_tucks``, fitted to the round-1 verdicts) on trials not
    reviewed yet, plus big drops it rejected; clips 8 s before to 10 s after the whole tuck."""
    from per_analysis.tucks import ClearParams
    val = td.RESULTS_ROOT / "_validation"
    out = val / f"round{a.round}"
    cp = ClearParams()
    idx = td.trial_index(td.load_roster(ODOR10SP))
    ev = tr.build_clear_events(idx, td.eye_scale_table(), cp)
    lab = pd.read_csv(td.DATA_DIR / "blinded_video_scores.csv")
    ev = tr.join_labels(ev, lab, "user_score")
    pred = pd.read_csv(td.DATA_DIR / "model_predictions.csv", usecols=["dataset", "fly", "fly_number", "trial_label", "score"])
    ev = tr.join_labels(ev, pred.rename(columns={"score": "model_score"}), "model_score")
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "clear_events.csv", index=False)
    cp.save(out / "clear_params.json")
    seen = set()
    for f in sorted(val.glob("**/tuck_review.csv")):
        seen |= set(pd.read_csv(f, usecols=["trial_key"])["trial_key"])
    t = ev[ev["tuck"]]
    print(f"[review2] {len(idx)} trials: {len(t)} clear tucks in {t['trial_key'].nunique()} trials; "
          f"excluding {len(seen)} reviewed trials")
    rs = tr.pick_round2(ev, seen, n_tuck=a.n_tuck, n_reject=a.n_reject, seed=a.round)
    rendered = [tr.render_item(r, out, params(), pre=8.0, post=10.0) for r in rs.itertuples()]
    rs = pd.concat([rs.reset_index(drop=True), pd.DataFrame(rendered)], axis=1)
    page, csv = tr.write_review(rs, out)
    print("[review2] groups:", rs.groupby("group").size().to_dict(), "no clip:", int((rs["clip_mp4"] == "").sum()))
    print(page)


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join(out)


GROUP_COLOR = {"Training": "#257de0", "Control": "#f47230"}   # dataviz categorical slots 1-2 (validated)


def _odor10sp_events(datasets=tuple(COHORT.datasets), window=None, phases=("testing",)):
    """Frozen clear-tuck events + the trial index (light-only out), with group/rig/trial_end."""
    import json
    from per_analysis.tucks import ClearParams
    cp = ClearParams(**json.loads((td.RESULTS_ROOT / "_validation" / "detector_params.json").read_text()))
    idx = td.trial_index(td.load_roster(list(datasets), window=window, phases=phases), phases=phases)
    ev = tr.build_clear_events(idx, td.eye_scale_table(), cp)
    masks, ends = {}, {}
    for r in idx.itertuples():
        key = f"{r.fly_id}/{r.phase}_{r.trial_num}"
        if r.distances_path is None:
            continue
        x = td.per_signal(td.read_signals(r.distances_path))
        masks[key], ends[key] = (np.isnan(x), r.fps), len(x) / r.fps
    idx["trial_key"] = idx["fly_id"] + "/" + idx["phase"] + "_" + idx["trial_num"].astype(str)
    idx = idx[idx["trial_key"].isin(ends)].copy()
    idx["trial_end_s"] = idx["trial_key"].map(ends)
    idx["group"] = np.where(idx["dataset"].str.contains("Training"), "Training", "Control")
    idx["rig"] = idx["batch"].map(td.rig_of)
    if COHORT.is_pooled:
        idx["pair"] = idx["dataset"].map(COHORT.pair_of)
    return ev, idx, masks


def _bar_by(ax, r, cat, order, title):
    w = 0.38
    for k, (g, c) in enumerate(GROUP_COLOR.items()):
        d = r[r["group"] == g].set_index(cat).reindex(order)
        x = np.arange(len(order)) + (k - 0.5) * w
        ax.bar(x, d["rate"], w - 0.04, color=c, label=g)
        ax.errorbar(x, d["rate"], yerr=[d["rate"] - d["ci_lo"], d["ci_hi"] - d["rate"]], fmt="none",
                    ecolor="#444", lw=0.8, capsize=2)
        for xi, (v, n) in enumerate(zip(d["rate"], d["n_trials"])):
            if np.isfinite(v):
                ax.text(x[xi], 0.5, f"{int(n)}", ha="center", va="bottom", fontsize=6, color="#555", rotation=90)
    ax.set_xticks(np.arange(len(order)), [str(o) for o in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("trials with a tuck starting (%)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def cmd_timing(a) -> None:
    """Part A: when clear tucks happen (windows relative to each trial's odor) and what drives
    them (odor, trial position, rig, time of day), trained vs control."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_analysis import stats as st
    from per_analysis.tuck_metrics import WINDOW_ORDER, rates, window_table
    out = td.RESULTS_ROOT / "A_timing"
    data = td.RESULTS_ROOT / "_data"
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    ev, idx, masks = _odor10sp_events()
    tk = ev[ev["tuck"]].merge(idx[["trial_key", "group", "rig", "start_hour"]], on="trial_key")
    tk["t_rel"] = tk["onset_s"] - tk["odor_on_s"]
    tk.to_csv(data / "clear_tucks.csv", index=False)
    wt = window_table(ev, idx, masks, odor_cap_s=COHORT.odor_s if COHORT.is_pooled else None)
    if getattr(COHORT, "odor_alias", ()):   # e.g. 3Oct July: the "acv" channel delivered isoamyl acetate
        wt["odor"] = wt["odor"].astype(str).map(COHORT.canon_odor)
    wt["trial_pos"] = wt["trial_num"].astype(int)
    wt["hour_bin"] = (np.floor(wt["start_hour"] / 2) * 2).map(lambda h: f"{int(h):02d}-{int(h)+2:02d}h" if np.isfinite(h) else "?")
    wt.to_csv(data / "window_table.csv", index=False)
    n_fly = idx.groupby("group")["fly_id"].nunique().to_dict()
    n_tr = idx.groupby("group").size().to_dict()
    pairs = " + ".join(f"{p.label} ({p.odor_s:g} s odor)" for p in COHORT.pairs)
    lines = [(f"# Part A: tuck timing ({COHORT.label}: Training vs Control of {pairs}; testing, light-only "
              f"out; the during-odor window counts only the first {COHORT.odor_s:g} s of the odor, the time "
              "every pair shares; Training vs Control tests stratified by pair)") if COHORT.is_pooled else
             (f"# Part A: tuck timing ({COHORT.label}: {COHORT.training} vs {COHORT.control}, testing, "
              f"light-only out; odor {COHORT.odor_s:g} s)"), "",
             f"Flies: {n_fly}; trials: {n_tr}; clear tucks: {tk.groupby('group').size().to_dict()}", ""]

    # 1. onset histogram relative to odor onset
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    bins = tt.onset_hist_bins(max(p.odor_s for p in COHORT.pairs))
    for ax, g in zip(axs, GROUP_COLOR):
        d = tk[tk["group"] == g]
        nt = n_tr.get(g, 1)
        h, _ = np.histogram(d["t_rel"], bins)
        ax.bar(bins[:-1], 100 * h / nt, width=0.96, align="edge", color=GROUP_COLOR[g])
        ax.axvspan(0, COHORT.odor_s, color="#eeeeee", zorder=0)
        ax.set_ylabel("tuck onsets\n(% of trials per s)")
        ax.set_title(f"{g}: {len(d)} tucks, n = {nt} trials, {n_fly.get(g, 0)} flies", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].set_xlabel("time from odor onset (s); grey = odor")
    fig.tight_layout()
    fig.savefig(out / "A1_tuck_onset_histogram.png", dpi=150)
    plt.close(fig)

    # 2. rate per window x group (raw and at-risk) + GEE
    rw = rates(wt, ["window", "group"])
    rr = rates(wt, ["window", "group"], at_risk=True)
    rw.to_csv(out / "A2_rate_by_window.csv", index=False)
    rr.to_csv(out / "A2_rate_by_window_at_risk.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    _bar_by(ax, rw, "window", WINDOW_ORDER, "Tuck rate per window (bars: n trials; error: fly-clustered 95 % CI)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "A2_rate_by_window.png", dpi=150)
    plt.close(fig)

    # per-trial summaries: tucked during odor (onset to offset) and after odor
    odor_w = ["onset_0_1", "onset_1_3", "odor_3_end"]
    pkeys = ["trial_key", "fly_id", "group", "odor", "rig", "trial_pos", "start_hour", "hour_bin"]
    pt = (wt.assign(odor=wt["odor"].astype(str))
          .groupby(pkeys + (["pair"] if COHORT.is_pooled else []), dropna=False)
          .apply(lambda g: pd.Series(dict(
              tucked_odor=bool(g.loc[g["window"].isin(odor_w), "tucked"].any()),
              tucked_onset=bool(g.loc[g["window"].isin(odor_w[:2]), "tucked"].any()),
              tucked_after=bool(g.loc[g["window"].isin(["after_1_10", "after_late"]), "tucked"].any()),
              tucked_before=bool(g.loc[g["window"].isin(["base_A", "base_B"]), "tucked"].any()),
              insufficient=bool(g.loc[g["window"].isin(odor_w), "insufficient"].all()))), include_groups=False)
          .reset_index())
    pt.to_csv(data / "trial_tuck_summary.csv", index=False)
    lines += ["## Rate per window (raw)", "", _md(rw.round(2)), ""]
    for name, col in (("A3_rate_by_odor", "odor"), ("A4_rate_by_trial_position", "trial_pos"),
                      ("A5_rate_by_rig", "rig"), ("A6_rate_by_start_hour", "hour_bin")):
        tab = pt.assign(tucked=pt["tucked_odor"], at_risk=True, window="odor")
        r = rates(tab, [col, "group"])
        r.to_csv(out / f"{name}.csv", index=False)
        order = sorted(tab[col].dropna().unique(), key=lambda v: (str(type(v)), v))
        fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(order) + 2), 4))
        _bar_by(ax, r, col, order, f"Trials with a tuck starting during the odor, by {col.replace('_', ' ')}")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)
        lines += [f"## {name} (tuck starting during odor)", "", _md(r.round(2)), ""]
        if name == "A3_rate_by_odor":
            og = tt.odor_group_tests(pt, "tucked_odor", strata="pair" if COHORT.is_pooled else None)
            og.to_csv(out / "A3b_odor_training_vs_control.csv", index=False)
            lines += ["## A3b: per odor, Training vs Control (tuck starting during odor; pooled Σ tucked / Σ trials; "
                      "p from permuting group labels across flies, 10,000x; Holm across odors)", "",
                      _md(og.round(4)), ""]

    # 3. models (fly-clustered GEE)
    m = wt[~wt["insufficient"]].assign(tucked=lambda d: d["tucked"].astype(int))
    PC = " + C(pair)" if COHORT.is_pooled else ""
    st.save_model(st.fit_gee_logistic(m, "tucked ~ C(window) * C(group)" + PC, group="fly_id"), out / "gee_window_x_group")
    po = pt[~pt["insufficient"]].assign(y=lambda d: d["tucked_odor"].astype(int))
    for stem, f in (("gee_odor_period", "y ~ C(group) + C(odor) + trial_pos + C(rig) + start_hour" + PC),
                    ("gee_odor_period_group_only", "y ~ C(group)" + PC)):
        res = st.fit_gee_logistic(po, f, group="fly_id")
        st.save_model(res, out / stem)
        lines += [f"## {stem}: `{f}` (fly-clustered GEE, log-odds)", "", _md(res[1].round(4)), ""]
        if "C(odor)" in f and res[1]["estimate"].isna().all():
            # an odor with no tuck at all separates the logistic model (every estimate NaN): refit on
            # the odors with at least one tuck, which carry all the information about the group term
            keep = po.groupby("odor")["y"].transform("sum") > 0
            gone = sorted(set(po.loc[~keep, "odor"]))
            res = st.fit_gee_logistic(po[keep], f, group="fly_id")
            st.save_model(res, out / f"{stem}_tucked_odors_only")
            lines += [f"## {stem}, refit without the odors that never got a tuck ({', '.join(gone)})", "",
                      _md(res[1].round(4)), ""]
    no1 = po[~((po["rig"] == 1) & (po["group"] == "Training"))]
    res = st.fit_gee_logistic(no1, "y ~ C(group) + C(odor) + trial_pos + start_hour" + PC, group="fly_id")
    st.save_model(res, out / "gee_odor_period_without_rig1_training")
    lines += ["## same, without the rig-1 Training flies", "", _md(res[1].round(4)), ""]

    # 4. paraffin (click / air only) vs each odor, onset windows (0-3 s). Paraffin has ~0 onset
    # tucks, so a logistic model separates: Fisher exact on trials (1-2 trials per fly per odor), Holm
    pt_ref = (pt[pt["pair"].isin([p.label for p in COHORT.pairs if p.reference_odor == COHORT.reference_odor])]
              if COHORT.is_pooled else pt)
    ct = tt.onset_vs_reference(pt_ref, COHORT.reference_odor)
    if ct is None:
        lines += ["## A7: each odor vs paraffin at onset", "",
                  f"Skipped: {COHORT.label} has no paraffin (air/solvent) trial in its testing panel.", ""]
    else:
        ct.to_csv(out / "A7_onset_odor_vs_paraffin.csv", index=False)
        lines += ["## A7: tuck starting 0-3 s after odor onset, each odor vs paraffin (Fisher exact on trials, Holm)", "",
                  _md(ct.round(4)), ""]

    # 4b. tucks per minute in each window (windows differ in length), fly bootstrap 95 % CI
    rng = np.random.default_rng(0)
    rows = []
    ok = wt[~wt["insufficient"]]
    for (w, g), d in ok.groupby(["window", "group"]):
        pf = d.groupby("fly_id")[["n_tucks", "window_len_s"]].sum()
        val = 60 * pf["n_tucks"].sum() / pf["window_len_s"].sum()
        boot = []
        for _ in range(2000):
            sb = pf.iloc[rng.integers(0, len(pf), len(pf))]
            boot.append(60 * sb["n_tucks"].sum() / sb["window_len_s"].sum())
        rows.append(dict(window=w, group=g, tucks_per_min=val, ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5), n_tucks=int(pf["n_tucks"].sum()), n_trials=len(d),
                         n_flies=len(pf)))
    pm = pd.DataFrame(rows)
    pm.to_csv(out / "A2b_tucks_per_minute_by_window.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    _bar_by(ax, pm.rename(columns={"tucks_per_min": "rate"}), "window", WINDOW_ORDER,
            "Tuck onsets per minute in each window (bars: n trials; error: fly bootstrap 95 % CI)")
    ax.set_ylabel("tuck onsets per minute")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "A2b_tucks_per_minute_by_window.png", dpi=150)
    plt.close(fig)
    lines += ["## A2b: tuck onsets per minute per window (Σ tucks / Σ window time; fly bootstrap CI)", "",
              _md(pm.round(3)), ""]

    # 4c. same odor first vs last: each pair's repeated odor (its trained odor) at its two test slots
    for pr in COHORT.pairs:
        ppt = pt[pt["pair"].eq(pr.label)] if COHORT.is_pooled else pt
        ta, tb = pr.repeat_trials
        mc = tt.repeat_odor_mcnemar(ppt, pr.trained_odor, pr.repeat_trials)
        stem = tt.repeat_file_stem(pr) + (f"_{pr.key}" if COHORT.is_pooled else "")
        mc.to_csv(out / f"{stem}.csv", index=False)
        rep_odor = ", ".join(sorted(set(ppt.loc[ppt["odor"].astype(str).str.lower().str.startswith(pr.trained_odor),
                                                "odor"].astype(str))))
        lines += [f"## A9{f' ({pr.label})' if COHORT.is_pooled else ''}: {rep_odor} as "
                  + (f"trial {ta}" if ta else "first test (shuffled into 1-8, called trial 0)")
                  + f" vs as trial {tb} (same flies, tuck during odor; exact McNemar)", "", _md(mc.round(4)), ""]

    # 5. tuck size / duration by group (per-fly medians, Mann-Whitney)
    from scipy.stats import mannwhitneyu
    pf = tk.groupby(["group", "fly_id"])[["depth_eu", "duration_s"]].median().reset_index()
    rows = []
    for c in ("depth_eu", "duration_s"):
        x, y = (pf.loc[pf["group"] == g, c] for g in ("Training", "Control"))
        rows.append(dict(measure=c, training_median=x.median(), control_median=y.median(), n_train_flies=len(x),
                         n_control_flies=len(y), p=mannwhitneyu(x, y).pvalue if len(x) and len(y) else np.nan))
    sz = pd.DataFrame(rows)
    sz.to_csv(out / "A8_tuck_size_by_group.csv", index=False)
    lines += ["## A8: tuck depth / duration (per-fly medians, Mann-Whitney)", "", _md(sz.round(4)), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print((out / "summary.md"))


SENSITIVITY = {"IAA-Sensitivity-1-1": "isoamylacetate", "Hex-Sensitivity-1-0.1": "hexanol",
               "3Oct-Sensitivity-1-0.1": "3-octonol", "Paraffin-Sensitivity-1-100": "paraffinoil"}


def cmd_sensitivity(a) -> None:
    """Part F (tucks): Sensitivity cohorts (in-window, unflagged) -- tucks during the odor across
    pre-test, each repeat exposure and post-test; pre->post per odor; each cohort minus Paraffin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_analysis import stats as st
    from per_analysis.config import load_windows
    from per_analysis.tuck_metrics import exposure_index, phase_block, window_table
    out = td.RESULTS_ROOT / "F_sensitivity_exposures"
    out.mkdir(parents=True, exist_ok=True)
    w = load_windows()[0]
    win = (w.start.strftime("%H:%M"), w.end.strftime("%H:%M"))
    phases = ("pretest", "training", "testing")
    ev, idx, masks = _odor10sp_events(list(SENSITIVITY), window=win, phases=phases)
    idx["group"] = idx["dataset"]
    wt = window_table(ev, idx, masks)
    odor_w = ["onset_0_1", "onset_1_3", "odor_3_end"]
    keys = ["trial_key", "fly_id", "dataset", "phase", "trial_num", "odor"]
    pt = (wt.groupby(keys, dropna=False)
          .apply(lambda g: pd.Series(dict(
              tucked_odor=bool(g.loc[g["window"].isin(odor_w), "tucked"].any()),
              tucked_onset=bool(g.loc[g["window"].isin(odor_w[:2]), "tucked"].any()),
              tucked_before=bool(g.loc[g["window"].isin(["base_A", "base_B"]), "tucked"].any()),
              insufficient=bool(g.loc[g["window"].isin(odor_w), "insufficient"].all()))), include_groups=False)
          .reset_index())
    pt = pt[~pt["insufficient"]].copy()
    pt["exposure"] = exposure_index(pt)
    pt["block"] = phase_block(pt)
    pt["odor_base"] = pt["odor"].astype(str).str.replace(r"-[\d.]+$", "", regex=True)
    pt["sensitized"] = [str(o).lower().startswith(SENSITIVITY[d]) for d, o in zip(pt["dataset"], pt["odor_base"])]
    pt.to_csv(td.RESULTS_ROOT / "_data" / "sensitivity_trial_tucks.csv", index=False)
    lines = ["# Part F: tucks across Sensitivity exposures (in-window, unflagged, light-only out)", "",
             f"Window {win}; flies: {idx.groupby('dataset')['fly_id'].nunique().to_dict()}", ""]

    # F1: tuck rate during odor by block (pre / exp 1..6 / post), per cohort; sensitized odor and all odors
    blocks = ["pre"] + [f"exp {i}" for i in range(1, 7)] + ["post"]
    rows = []
    for (d, b), g in pt.groupby(["dataset", "block"]):
        for lab, gg in (("all odors", g), ("sensitized odor", g[g["sensitized"]])):
            for col in ("tucked_odor", "tucked_before"):
                if len(gg):
                    r = st.pooled_rate_ci(gg.assign(_t=gg[col].astype(float)), value="_t")
                    rows.append(dict(dataset=d, block=b, odors=lab, measure=col, **r, n_tucked=int(gg[col].sum())))
    f1 = pd.DataFrame(rows)
    f1.to_csv(out / "F1_tuck_rate_by_exposure.csv", index=False)
    colors = dict(zip(SENSITIVITY, ["#257de0", "#f47230", "#00b894", "#7a7a7a"]))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, lab in zip(axs, ("sensitized odor", "all odors")):
        for d in SENSITIVITY:
            q = f1[(f1["dataset"] == d) & (f1["odors"] == lab) & (f1["measure"] == "tucked_odor")].set_index("block").reindex(blocks)
            x = np.arange(len(blocks))
            ax.plot(x, q["rate"], "-o", color=colors[d], lw=2, ms=5, label=d)
            ax.fill_between(x, q["ci_lo"], q["ci_hi"], color=colors[d], alpha=0.08, lw=0)
        ax.set_xticks(np.arange(len(blocks)), blocks, fontsize=8)
        ax.set_title(f"Tuck starting during the odor: {lab}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axs[0].set_ylabel("trials with a tuck (%)")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "F1_tuck_rate_by_exposure.png", dpi=150)
    plt.close(fig)

    # F2: pre -> post per cohort x odor (pooled rates), per-fly change sign-flip test
    pp = pt[pt["block"].isin(["pre", "post"])]
    rows, changes = [], {}
    for (d, o), g in pp.groupby(["dataset", "odor_base"]):
        pre, post = g[g["block"] == "pre"], g[g["block"] == "post"]
        if not len(pre) or not len(post):
            continue
        pf = g.groupby(["fly_id", "block"])["tucked_odor"].mean().unstack().dropna()
        diff = pf["post"] - pf["pre"]
        t = st.sign_flip_test(diff.to_numpy()) if len(diff) > 1 else {"p": np.nan}
        rows.append(dict(dataset=d, odor=o, sensitized=o.lower().startswith(SENSITIVITY[d]),
                         pre=f"{int(pre['tucked_odor'].sum())}/{len(pre)}", post=f"{int(post['tucked_odor'].sum())}/{len(post)}",
                         pre_rate=100 * pre["tucked_odor"].mean(), post_rate=100 * post["tucked_odor"].mean(),
                         n_flies=len(diff), p_sign_flip=t["p"]))
    for d, g in pp.groupby("dataset"):
        for lab, gg in (("all", g), ("sensitized", g[g["sensitized"]])):
            pf = gg.groupby(["fly_id", "block"])["tucked_odor"].mean().unstack().dropna()
            changes[(d, lab)] = 100 * (pf["post"] - pf["pre"])
    f2 = pd.DataFrame(rows)
    f2["p_holm_within_cohort"] = f2.groupby("dataset")["p_sign_flip"].transform(lambda p: st.holm(p.to_numpy()))
    f2.to_csv(out / "F2_pre_vs_post_by_odor.csv", index=False)
    lines += ["## F2: tuck during odor, pre-test vs post-test, per odor (pooled; per-fly sign-flip, Holm within cohort)", "",
              _md(f2.round(4)), ""]

    # F3: each cohort's per-fly change minus Paraffin's (difference in differences)
    rows = []
    for d in SENSITIVITY:
        if d.startswith("Paraffin"):
            continue
        for lab in ("all", "sensitized"):
            ex, ctl = changes.get((d, lab)), changes.get(("Paraffin-Sensitivity-1-100", "all" if lab == "all" else "all"))
            if ex is None or ctl is None or len(ex) < 2:
                continue
            r = st.did_bootstrap(ex, ctl, seed=0)
            rows.append(dict(dataset=d, odors=lab, change_pp=ex.mean(), paraffin_change_pp=ctl.mean(),
                             did_pp=r.get("estimate"), ci_lo=r.get("ci_lo"), ci_hi=r.get("ci_hi"), p=r.get("p"),
                             n_flies=len(ex), n_paraffin_flies=len(ctl)))
    f3 = pd.DataFrame(rows)
    f3.to_csv(out / "F3_change_minus_paraffin.csv", index=False)
    lines += ["## F3: per-fly change in tuck rate (post - pre, percentage points) minus Paraffin cohort's", "",
              "(sensitized-odor rows are compared with Paraffin's all-odor change: Paraffin has no sensitized odor besides paraffin)", "",
              _md(f3.round(4)), ""]

    # F4: across the 6 repeat exposures, trend in tucks (GEE per cohort)
    rows = []
    for d, g in pt[pt["exposure"] > 0].groupby("dataset"):
        res = st.fit_gee_logistic(g.assign(y=g["tucked_odor"].astype(int)), "y ~ exposure", group="fly_id")
        c = res[1].set_index("term")
        rows.append(dict(dataset=d, n_trials=len(g), n_tucked=int(g["tucked_odor"].sum()),
                         slope_logodds_per_exposure=c.loc["exposure", "estimate"] if "exposure" in c.index else np.nan,
                         p=c.loc["exposure", "p"] if "exposure" in c.index else np.nan,
                         status=c.loc["exposure", "status"] if "exposure" in c.index else "failed"))
    f4 = pd.DataFrame(rows)
    f4.to_csv(out / "F4_trend_across_exposures.csv", index=False)
    lines += ["## F4: tucks across the 6 repeat exposures (GEE, fly-clustered)", "", _md(f4.round(4)), ""]
    lines += ["## F1 table", "", _md(f1[f1["measure"] == "tucked_odor"].round(2)), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print(out / "summary.md")


def cmd_mark(a) -> None:
    from per_analysis.review_server import make_server
    root = td.RESULTS_ROOT / "_validation" / (f"round{a.round}" if a.round > 1 else "")
    srv = make_server(root, port=a.port)
    print(f"[mark] open http://127.0.0.1:{a.port}/  (marks save to {root / 'tuck_review.csv'})", flush=True)
    srv.serve_forever()


def cmd_sensitivity_activity(a) -> None:
    """Part F (activity): pre-odor rest and activity of the Sensitivity cohorts across pre-test,
    each exposure and post-test (pooled trial means, fly-clustered CI); pre->post per cohort by
    paired sign-flip on per-fly differences (Holm across measures within a cohort)."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_analysis import activity as act
    from per_analysis import stats as st
    from per_analysis.config import load_windows
    from per_analysis.tucks import ClearParams
    from per_analysis.tuck_metrics import phase_block
    out = td.RESULTS_ROOT / "F_sensitivity_exposures" / "activity"
    out.mkdir(parents=True, exist_ok=True)
    w = load_windows()[0]
    win = (w.start.strftime("%H:%M"), w.end.strftime("%H:%M"))
    phases = ("pretest", "training", "testing")
    idx = td.trial_index(td.load_roster(list(SENSITIVITY), window=win, phases=phases), phases=phases)
    idx["light_off_s"] = np.nan
    p = ClearParams(**json.loads((td.RESULTS_ROOT / "_validation" / "detector_params.json").read_text()))
    overlay = Path("/home/ramanlab/Documents/cole/VSCode/Ramanlab-Auto-Data-Analysis/logs/"
                   "abdomen_odor10sp_2026-12-09/abdomen_odor10sp.yaml")
    t = act.activity_table(idx, td.eye_scale_table(), p, abd_root=td.ABDOMEN_ROOT,
                           curl=act.load_curl_params(overlay), workers=a.workers)
    t = t[~t["insufficient"].astype(bool)].copy()
    t["block"] = phase_block(t)
    t.to_csv(td.RESULTS_ROOT / "_data" / "sensitivity_activity_table.csv", index=False)
    measures = ["rest_eu", "rest_px", "path_eu_per_s", "ext_per_min", "tuck_per_min", "curls_per_min"]
    blocks = ["pre"] + [f"exp {i}" for i in range(1, 7)] + ["post"]
    rows = []
    for (d, b), g in t.groupby(["dataset", "block"]):
        for m in measures:
            if g[m].notna().any():
                rows.append(dict(dataset=d, block=b, measure=m, **st.pooled_mean_sem(g, value=m)))
    f5 = pd.DataFrame(rows)
    f5.to_csv(out / "F5_activity_by_exposure.csv", index=False)
    rows = []
    for d, g in t.groupby("dataset"):
        part = []
        for m in measures:
            dd = act.pre_post_diffs(g, m)
            if len(dd) >= 2:
                r = st.sign_flip_test(dd["diff"].to_numpy(float))
                part.append(dict(dataset=d, measure=m, n_flies=len(dd), pre=dd["pre"].mean(),
                                 post=dd["post"].mean(), mean_diff=r["mean"], p=r["p"], method=r["method"]))
        if part:
            part = pd.DataFrame(part)
            part["p_holm"] = st.holm(part["p"].to_numpy(float))
            rows.append(part)
    f6 = pd.concat(rows, ignore_index=True)
    f6.to_csv(out / "F6_pre_vs_post_activity.csv", index=False)
    colors = dict(zip(SENSITIVITY, ["#257de0", "#f47230", "#00b894", "#7a7a7a"]))
    show = [m for m in ["rest_eu", "path_eu_per_s", "ext_per_min", "tuck_per_min", "curls_per_min"] if m in set(f5["measure"])]
    fig, axs = plt.subplots(1, len(show), figsize=(4 * len(show), 3.8))
    x = np.arange(len(blocks))
    for ax, m in zip(np.atleast_1d(axs), show):
        for d in SENSITIVITY:
            q = f5[(f5["dataset"] == d) & (f5["measure"] == m)].set_index("block").reindex(blocks)
            if q["mean"].notna().any():
                ax.plot(x, q["mean"], "-o", color=colors[d], lw=2, ms=5, label=d)
                ax.fill_between(x, q["ci_lo"], q["ci_hi"], color=colors[d], alpha=0.08, lw=0)
        ax.set_xticks(x, blocks, fontsize=7, rotation=45)
        ax.set_title(m, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Pre-odor window: pooled trial mean, 95 % fly-clustered CI", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "F5_activity_by_exposure.png", dpi=150)
    plt.close(fig)
    n = t.groupby("dataset")["fly_id"].nunique().to_dict()
    lines = ["# Part F (activity): pre-odor window across Sensitivity exposures", "",
             f"Window {win}; flies {n}; trials {len(t)}; light-only out; pre window minus any light.", "",
             "## F6 pre -> post (per-fly mean of post-test minus pre-test; sign-flip; Holm within cohort)", "",
             _md(f6.round(4)), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


PAIR = ["IAA-PairFirst-Control-1-1", "IAA-PairSecond-Control-1-1"]
COUPLING_GROUPS = tt.coupling_groups(COHORT)   # {"<label> Trained", "<label> Control", "Unstarved"} -> colour


def _coupling_trial(row: dict, params, eye_px: float) -> dict:
    """One trial: clear tucks, extensions, odor onset, and the matched abdomen signals."""
    from per_analysis import abdomen_coupling as ac
    from per_analysis.tucks import _mode, detect_clear_tucks
    out = dict(trial_key=row["trial_key"], abd=None, curls=None, tucks=[], exts=[], geom=None, has_geom_dir=False)
    d = td.read_signals(row["distances_path"])
    dist, fps, on = d["distance_0_1"].to_numpy(float), float(row["fps"]), float(row["odor_on_s"])
    ev = detect_clear_tucks(td.per_signal(d), dist, fps, on, eye_px, params)
    if len(ev):
        out["tucks"] = ev.loc[ev["tuck"], "onset_s"].astype(float).tolist()
    sm = ac._smooth(dist, fps)
    pre = sm[: int(on * fps)]
    if np.isfinite(pre).sum() > fps:
        out["exts"] = ac.extension_events(dist, fps, _mode(pre[np.isfinite(pre)]), eye_px).tolist()
    gdir = td.ABDOMEN_ROOT / row["dataset"] / row["batch"] / "geometry" / Path(row["distances_path"]).parent.name
    out["has_geom_dir"] = gdir.is_dir()
    eye = (float(np.nanmedian(d["x_class0"])), float(np.nanmedian(d["y_class0"])))
    g = ac.match_geometry_fly(eye, gdir, row["fly_number"])
    if g is not None:
        a = ac.load_abdomen(g, fps=fps)                  # production frame clock, not camera time
        if a is not None and np.isfinite(a["bend"]).mean() >= 0.5:
            out["geom"] = g.name
            out["abd"] = a
            out["curls"] = ac.curl_onsets(a["t"], a["bend"])
    return out


def cmd_abdomen(a) -> None:
    """Part C: clear tucks and extensions vs abdomen movement (event-triggered abdomen bend and tip
    displacement with a circular-shift null; curl within +-1 s vs a shuffled-event null; odor-onset
    trials with vs without a tuck)."""
    import json
    from concurrent.futures import ProcessPoolExecutor
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_analysis import abdomen_coupling as ac
    from per_analysis import stats as st
    from per_analysis.config import load_windows
    from per_analysis.tucks import ClearParams
    out = td.RESULTS_ROOT / "C_abdomen_coupling"
    out.mkdir(parents=True, exist_ok=True)
    w = load_windows()[0]
    win = (w.start.strftime("%H:%M"), w.end.strftime("%H:%M"))
    parts = [td.trial_index(td.load_roster(COHORT.datasets), phases=("testing",))]
    for ds, ph in ((PAIR, ("testing",)), (list(SENSITIVITY), ("pretest", "testing"))):
        parts.append(td.trial_index(td.load_roster(ds, window=win, phases=ph), phases=ph))
    idx = pd.concat(parts, ignore_index=True)
    idx = idx[idx["distances_path"].notna() & np.isfinite(idx["odor_on_s"].astype(float))].reset_index(drop=True)
    idx["trial_key"] = idx["fly_id"] + "/" + idx["phase"] + "_" + idx["trial_num"].astype(str)
    idx["group"] = tt.coupling_group_of(idx["dataset"], COHORT)
    eyes = td.eye_scale_table()
    idx["eye_px"] = [td.eye_scale(eyes, d, b, f) for d, b, f in zip(idx["dataset"], idx["batch"], idx["fly_number"])]
    cp = ClearParams(**json.loads((td.RESULTS_ROOT / "_validation" / "detector_params.json").read_text()))
    rows = idx.to_dict("records")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_coupling_trial, rows, [cp] * len(rows), idx["eye_px"].tolist(), chunksize=8))
    by = {r["trial_key"]: r for r in res}
    idx["has_geom_dir"] = idx["trial_key"].map(lambda k: by[k]["has_geom_dir"])
    idx["matched"] = idx["trial_key"].map(lambda k: by[k]["abd"] is not None)
    cov = idx.groupby(["group", "dataset"]).agg(trials=("trial_key", "size"), with_geometry=("has_geom_dir", "sum"),
                                                matched=("matched", "sum"), flies=("fly_id", "nunique")).reset_index()
    um = idx[idx["has_geom_dir"] & ~idx["matched"]].groupby("fly_id").size().rename("unmatched_trials")
    cov.to_csv(out / "coverage.csv", index=False)
    um.to_csv(out / "unmatched_flies.csv")

    # events (only trials with matched abdomen)
    meta = idx.set_index("trial_key")
    ev = []
    for k, r in by.items():
        if r["abd"] is None:
            continue
        m = meta.loc[k]
        for kind, ons in (("tuck", r["tucks"]), ("extension", r["exts"])):
            for o in ons:
                rel = o - float(m["odor_on_s"])
                when = "odor onset 0-3 s" if 0 <= rel < 3 else ("before odor" if rel < 0 else "after onset")
                ev.append(dict(trial_key=k, onset_s=o, kind=kind, when=when, group=m["group"], fly_id=m["fly_id"],
                               dataset=m["dataset"]))
    ev = pd.DataFrame(ev)
    curls = {k: r["curls"] for k, r in by.items() if r["abd"] is not None}
    sig = {name: {k: (r["abd"]["t"], r["abd"][col]) for k, r in by.items() if r["abd"] is not None}
           for name, col in (("bend", "bend"), ("tip", "tip_disp"))}
    ev = ac.curl_within(ev, curls, tol_s=1.0)
    ev.to_csv(td.RESULTS_ROOT / "_data" / "abdomen_coupling_events.csv", index=False)

    # C2: curl within +-1 s, observed vs shuffled event times (each event moved to a random time in its trial)
    rng = np.random.default_rng(0)
    ends = {k: float(r["abd"]["t"][-1]) for k, r in by.items() if r["abd"] is not None}
    rows = []
    for (kind, grp, when), g in list(ev.groupby(["kind", "group", "when"])) + \
            [((kd, grp, "all"), gg) for (kd, grp), gg in ev.groupby(["kind", "group"])]:
        obs = float(g["curl"].mean())
        keys = g["trial_key"].to_numpy()
        e_hi = np.array([ends[k] - 1.0 for k in keys])
        null = np.array([ac.hit_rate(keys, rng.uniform(1.0, e_hi), curls, tol_s=1.0) for _ in range(a.n_null_c2)])
        r = st.pooled_rate_ci(g.assign(_c=g["curl"].astype(float)), value="_c")
        rows.append(dict(kind=kind, group=grp, when=when, n_events=len(g), n_flies=g["fly_id"].nunique(),
                         curl_pct=r["rate"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], null_pct=100 * null.mean(),
                         null_hi=100 * np.percentile(null, 97.5),
                         p_vs_null=(np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1),
                         median_lag_s=float(g["lag_s"].median()),
                         abdomen_first_pct=100 * float((g["lag_s"] < 0).sum() / max(1, g["lag_s"].notna().sum()))))
    c2 = pd.DataFrame(rows).sort_values(["kind", "group", "when"])
    c2["p_holm"] = st.holm(c2["p_vs_null"].to_numpy(float))   # across every row of the table
    c2.to_csv(out / "C2_curl_within_1s.csv", index=False)

    # C1: event-triggered abdomen bend / tip displacement, baseline [-2, -0.5) s subtracted, with null band
    trig, nulls = {}, {}
    for sname in ("bend", "tip"):
        for kind in ("tuck", "extension"):
            for grp in COUPLING_GROUPS:
                g = ev[(ev["kind"] == kind) & (ev["group"] == grp)].reset_index(drop=True)
                if len(g) < 5:
                    continue
                tr = ac.event_triggered(g, sig[sname], half_window_s=5.0, dt=0.05)
                base = tr[(tr["t_rel"] >= -2) & (tr["t_rel"] < -0.5)].groupby("event_id")["value"].mean()
                tr["value"] = tr["value"] - tr["event_id"].map(base)
                trig[(sname, kind, grp)] = (tr, len(g), g["fly_id"].nunique())
                # each shifted event is baselined like the observed ones before averaging
                nulls[(sname, kind, grp)] = ac.null_triggered(g, sig[sname], half_window_s=5.0, dt=0.05,
                                                              n_shifts=a.n_null, seed=1, baseline=(-2.0, -0.5))
    for sname, ylab in (("bend", "abdomen bend change (°)"), ("tip", "abdomen tip displacement change (px)")):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, kind in zip(axs, ("tuck", "extension")):
            for grp, c in COUPLING_GROUPS.items():
                if (sname, kind, grp) not in trig:
                    continue
                tr, n, nf = trig[(sname, kind, grp)]
                m = tr.groupby("t_rel")["value"].agg(["mean", "sem"])
                ax.plot(m.index, m["mean"], color=c, lw=2, label=f"{grp} ({n} events, {nf} flies)")
                ax.fill_between(m.index, m["mean"] - m["sem"], m["mean"] + m["sem"], color=c, alpha=0.15, lw=0)
                nl = nulls[(sname, kind, grp)]
                ax.plot(nl["t_rel"], nl["hi"], color=c, lw=0.8, ls=":")
            ax.axvline(0, color="#444", lw=0.8)
            ax.axhline(0, color="#bbb", lw=0.6)
            ax.set_title(f"{kind} onset", fontsize=10)
            ax.set_xlabel("time from proboscis event onset (s)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=7, loc="upper left")
        axs[0].set_ylabel(ylab)
        fig.suptitle("Event-triggered abdomen (mean ± SEM over events; dotted = 97.5 % of circular-shift null)",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"C1_triggered_{sname}.png", dpi=150)
        plt.close(fig)

    # C3: lag histogram (curl onset - event onset, within +-1 s)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), sharey=False)
    bins = np.arange(-1.0, 1.05, 0.1)
    for ax, kind in zip(axs, ("tuck", "extension")):
        for grp, c in COUPLING_GROUPS.items():
            lg = ev.loc[(ev["kind"] == kind) & (ev["group"] == grp), "lag_s"].dropna()
            if len(lg):
                ax.hist(lg, bins=bins, histtype="step", lw=2, color=c, label=f"{grp} (n={len(lg)})", density=True)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_title(f"{kind}: curl onset - event onset", fontsize=10)
        ax.set_xlabel("lag (s); negative = abdomen first")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "C3_lag_hist.png", dpi=150)
    plt.close(fig)

    # C4: odor onset itself -- abdomen bend around odor onset, trials with vs without a tuck in 0-3 s
    tucked = set(ev.loc[(ev["kind"] == "tuck") & (ev["when"] == "odor onset 0-3 s"), "trial_key"])
    ot = idx[idx["matched"]][["trial_key", "odor_on_s", "group", "fly_id"]].rename(columns={"odor_on_s": "onset_s"})
    ot["tucked"] = ot["trial_key"].isin(tucked)
    c4 = []
    fig, axs = plt.subplots(1, len(COUPLING_GROUPS), figsize=(13, 3.8), sharey=True)
    for ax, grp in zip(axs, COUPLING_GROUPS):
        for tk, c, lab in ((True, "#257de0", "tuck at onset"), (False, "#7a7a7a", "no tuck")):
            g = ot[(ot["group"] == grp) & (ot["tucked"] == tk)].reset_index(drop=True)
            if not len(g):
                continue
            tr = ac.event_triggered(g, sig["bend"], half_window_s=5.0, dt=0.05)
            base = tr[(tr["t_rel"] >= -2) & (tr["t_rel"] < -0.5)].groupby("event_id")["value"].mean()
            tr["value"] = tr["value"] - tr["event_id"].map(base)
            m = tr.groupby("t_rel")["value"].agg(["mean", "sem"])
            ax.plot(m.index, m["mean"], color=c, lw=2, label=f"{lab} ({len(g)} trials)")
            ax.fill_between(m.index, m["mean"] - m["sem"], m["mean"] + m["sem"], color=c, alpha=0.15, lw=0)
            post = tr[(tr["t_rel"] >= 0) & (tr["t_rel"] < 3)].groupby("event_id")["value"].mean()
            cu = ac.curl_within(g.assign(onset_s=g["onset_s"] + 1.0), curls, tol_s=1.0)  # curl in [0, 2] s
            c4.append(dict(group=grp, tucked=tk, n_trials=len(g), n_flies=g["fly_id"].nunique(),
                           bend_change_0_3s=float(post.mean()), curl_0_2s_pct=100 * float(cu["curl"].mean())))
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_title(grp, fontsize=10)
        ax.set_xlabel("time from odor onset (s)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylabel("abdomen bend change (°)")
    fig.tight_layout()
    fig.savefig(out / "C4_odor_onset_tuck_vs_no_tuck.png", dpi=150)
    plt.close(fig)
    c4 = pd.DataFrame(c4)
    c4.to_csv(out / "C4_odor_onset_tuck_vs_no_tuck.csv", index=False)

    lines = ["# Part C: proboscis events vs abdomen movement", "",
             (f"{COHORT.label} testing trials (Training vs Control of "
              + ", ".join(f"{p.label} ({p.odor_s:g} s odor)" for p in COHORT.pairs)
              + "; July roster flies, the others unflagged) + unstarved" if COHORT.is_pooled else
              f"{COHORT.label} testing trials ({COHORT.training} vs {COHORT.control}; "
              + ("roster flies, frozen included" if COHORT.roster_csv else "all flies, unflagged")
              + f"; odor {COHORT.odor_s:g} s) + unstarved")
             + " in-window Pair-Control (testing) and "
             "Sensitivity (pre-test + testing). Light-only trials out. Abdomen slot matched by eye position (25 px). "
             "Event windows: before odor = before onset; odor onset 0-3 s; after onset = 3 s after onset to trial end.",
             "", "## Coverage", "", _md(cov), "",
             f"Flies with geometry but no slot within 25 px: {len(um)} (unmatched_flies.csv).", "",
             "## C2 curl starting within ±1 s of the event (null: each event moved to a random time in its trial, "
             f"{a.n_null_c2}x; p_holm across all rows)", "", _md(c2.round(4)), "",
             "## C4 odor onset: trials with vs without a clear tuck in 0-3 s", "", _md(c4.round(3)), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review")
    r.add_argument("--n", type=int, default=15)
    r.add_argument("--round", type=int, default=1)
    r.set_defaults(fn=cmd_review)
    r2 = sub.add_parser("review2", help="round 2: clear tucks on trials not yet reviewed")
    r2.add_argument("--round", type=int, default=2)
    r2.add_argument("--n-tuck", type=int, default=30)
    r2.add_argument("--n-reject", type=int, default=10)
    r2.set_defaults(fn=cmd_review2)
    t = sub.add_parser("timing", help="Part A: when tucks happen, trained vs control")
    t.set_defaults(fn=cmd_timing)
    f = sub.add_parser("sensitivity", help="Part F: tucks across Sensitivity exposures")
    f.set_defaults(fn=cmd_sensitivity)
    fa = sub.add_parser("sensitivity-activity", help="Part F: pre-odor activity across Sensitivity exposures")
    fa.add_argument("--workers", type=int, default=8)
    fa.set_defaults(fn=cmd_sensitivity_activity)
    ab = sub.add_parser("abdomen", help="Part C: tucks/extensions vs abdomen movement")
    ab.add_argument("--workers", type=int, default=8)
    ab.add_argument("--n-null", type=int, default=200, help="circular shifts for the C1 null band")
    ab.add_argument("--n-null-c2", type=int, default=5000, help="shuffles for the C2 curl null")
    ab.set_defaults(fn=cmd_abdomen)
    m = sub.add_parser("mark", help="serve the marking page; verdicts save into tuck_review.csv")
    m.add_argument("--round", type=int, default=1)
    m.add_argument("--port", type=int, default=8765)
    m.set_defaults(fn=cmd_mark)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
