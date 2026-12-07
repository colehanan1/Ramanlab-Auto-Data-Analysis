#!/usr/bin/env python3
"""10 s IAA (Odor10sP) training vs control: rigs, days, batches, outliers, and
whether AUC during/before and peak z are usable response measures.

Hand-run (2026-11-30). Test trials only, flagged flies and light-only probes
dropped, IAA's two exposures kept apart ("IAA (1st)" / "IAA (2nd)").

Per trial (definitions from auc_before_during.py, so they match the
Sensitivity figures):
  score            production model score (model_predictions.csv); responded = score >= 2
  auc_log_ratio    the model's top input: log((AUC-During + eps)/(AUC-Before + eps)),
                   thresholded areas from the wide table, eps from the model
  auc_ratio_raw    area under the raw trace during / before (the raster's auc_ratio)
  peakz_during     peak |z| in the odor window, z against the before window
  peakz_ratio      peak |z| during / peak |z| before (the before peak = noise ceiling)

Rates pool trials (responses / trials); flies, not trials, are the unit of every
between-group test (per-fly values, Mann-Whitney / Kruskal-Wallis).

    python3 scripts/analysis/odor10sp_training_report.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kruskal, mannwhitneyu, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.analysis import auc_before_during as abd  # noqa: E402
from scripts.analysis import odor10sp_fly_traces as ft  # noqa: E402

DATA = Path("/home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys")
CONFIG = ROOT / "config" / "config_new.yaml"
OUT = Path("/home/ramanlab/Documents/cole/Results/Training/IAA-Odor10sP")
TRAIN, CTRL = "IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"
ARM = {TRAIN: "Training", CTRL: "Control"}
ARM_COLOR = {"Training": "#1f3a68", "Control": "#9a9a9a"}
RIG_COLOR = {"Pi 1": "#d1495b", "Pi 2": "#2e86ab", "Pi 3": "#edae49"}
METRICS = {
    "score": "Model score (0-5)",
    "auc_log_ratio": "AUC log ratio during/before\n(model input)",
    "auc_ratio_raw": "AUC during / before\n(raw trace, log scale)",
    "peakz_during": "Peak |z| during odor",
    "peakz_ratio": "Peak |z| during / before",
}
LOG_METRICS = {"auc_ratio_raw"}


# ── table ────────────────────────────────────────────────────────────────────
def rig_of(fly: str) -> str:
    """Folder suffix -> rig: _rig_2 is Pi 1 (behaviorlocust), _rig_3 is Pi 3,
    no suffix is Pi 2 (flybehavior2)."""
    m = re.search(r"_rig_(\d+)$", str(fly))
    return {"2": "Pi 1", "3": "Pi 3"}.get(m.group(1), f"rig {m.group(1)}") if m else "Pi 2"


def day_of(fly: str) -> str:
    m = re.match(r"^([a-z]+)_(\d+)_batch", str(fly))
    return f"{m.group(1)[:3].capitalize()} {int(m.group(2))}" if m else str(fly)


def odor_label(panel: str) -> str:
    title = ft.panel_title(panel)
    return re.sub(r"^Isoamyl acetate 1", "IAA", title)


def build_table(wide: Path, flagged: Path, predictions: Path, auc_eps: float | None) -> pd.DataFrame:
    frames = [ft.load(ds, wide, flagged) for ds in (TRAIN, CTRL)]
    df = pd.concat(frames, ignore_index=True)
    dv = [c for c in df.columns if c.startswith("dir_val_")]
    rows = []
    for _, r in df.iterrows():
        env = r[dv].to_numpy(dtype=float)
        timing = dict(fps=float(r["fps"]), odor_on_s=float(r["trial_odor_on_s"]),
                      odor_off_s=float(r["trial_odor_off_s"]))
        a = abd.trial_auc(env, **timing)
        z = abd.trial_peak_z(env, **timing)
        t = abd.trial_threshold_auc(r.get("AUC-Before", np.nan), r.get("AUC-During", np.nan),
                                    auc_eps=auc_eps)
        rows.append({
            "dataset": r["dataset"], "arm": ARM[r["dataset"]], "fly": r["fly"],
            "fly_number": str(r["fly_number"]), "fly_id": r["fly_id"],
            "rig": rig_of(r["fly"]), "day": day_of(r["fly"]), "batch": r["fly"],
            "trial_label": r["trial_label"], "trial_num": int(r["tnum"]),
            "panel": r["panel"], "odor": odor_label(r["panel"]),
            "auc_log_ratio": t["thr_auc_log_ratio"], "auc_ratio_raw": a["ratio_raw"],
            "auc_before_raw": a["auc_before_raw"], "auc_during_raw": a["auc_during_raw"],
            "peakz_before": z.get(abd.PEAKZ.col("before", "unsigned")),
            "peakz_during": z.get(abd.PEAKZ.col("during", "unsigned")),
            "peakz_ratio": z.get("zpeak_ratio_unsigned"),
            "baseline_sd": z.get("z_baseline_sd"),
        })
    t = pd.DataFrame(rows)
    pred = pd.read_csv(predictions)
    pred = pred[pred["dataset"].isin([TRAIN, CTRL])][
        ["dataset", "fly", "fly_number", "trial_label", "score"]].copy()
    pred["fly_number"] = pred["fly_number"].astype(str).str.replace(r"\.0$", "", regex=True)
    t["fly_number"] = t["fly_number"].str.replace(r"\.0$", "", regex=True)
    t = t.merge(pred, on=["dataset", "fly", "fly_number", "trial_label"], how="left")
    t["responded"] = (t["score"] >= 2).astype(float).where(t["score"].notna())
    return t


def odor_order(t: pd.DataFrame) -> list[str]:
    odors = list(dict.fromkeys(t.sort_values("panel")["odor"]))
    iaa = sorted(o for o in odors if o.startswith("IAA"))
    paraffin = [o for o in odors if o.lower().startswith("paraffin")]
    return iaa + sorted(o for o in odors if o not in iaa + paraffin) + paraffin


# ── stats helpers ────────────────────────────────────────────────────────────
def mwu(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2 or np.ptp(np.r_[a, b]) == 0:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def kw(groups) -> float:
    gs = [np.asarray(g, float)[np.isfinite(g)] for g in groups]
    gs = [g for g in gs if len(g) >= 2]
    if len(gs) < 2 or np.ptp(np.concatenate(gs)) == 0:
        return float("nan")
    return float(kruskal(*gs).pvalue)


def roc_auc(values, labels) -> float:
    """P(a responder's value > a non-responder's): Mann-Whitney U / (n1 n0)."""
    v, y = np.asarray(values, float), np.asarray(labels, float)
    ok = np.isfinite(v) & np.isfinite(y)
    pos, neg = v[ok & (y == 1)], v[ok & (y == 0)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def ptxt(p: float) -> str:
    return "p=n/a" if not np.isfinite(p) else f"p={p:.3f}" + ("*" if p < 0.05 else "")


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def _metric_values(sub: pd.DataFrame, metric: str) -> np.ndarray:
    v = sub[metric].to_numpy(float)
    return np.log10(np.clip(v, 1e-3, None)) if metric in LOG_METRICS else v


# ── figures ──────────────────────────────────────────────────────────────────
def fig_metrics_by_odor(t: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Every metric, training vs control, per odor; p on every odor."""
    odors = odor_order(t)
    stats = []
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(16, 3.3 * len(METRICS)), sharex=True)
    rng = np.random.default_rng(0)
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for i, odor in enumerate(odors):
            vals = {}
            for j, arm in enumerate(("Training", "Control")):
                sub = t[(t.odor == odor) & (t.arm == arm)]
                v = _metric_values(sub, metric)
                vals[arm] = v
                x = i + (j - 0.5) * 0.36
                fin = v[np.isfinite(v)]
                if fin.size:
                    ax.boxplot(fin, positions=[x], widths=0.3, showfliers=False,
                               medianprops=dict(color="black"),
                               boxprops=dict(color=ARM_COLOR[arm]),
                               whiskerprops=dict(color=ARM_COLOR[arm]), capprops=dict(color=ARM_COLOR[arm]))
                    ax.scatter(x + rng.uniform(-0.08, 0.08, fin.size), fin, s=10,
                               color=[RIG_COLOR.get(r, "k") for r in sub["rig"][np.isfinite(v)]],
                               alpha=0.8, zorder=3, linewidths=0)
            p = mwu(vals["Training"], vals["Control"])
            stats.append({"metric": metric, "odor": odor, "n_train": int(np.isfinite(vals["Training"]).sum()),
                          "n_ctrl": int(np.isfinite(vals["Control"]).sum()),
                          "median_train": np.nanmedian(vals["Training"]) if len(vals["Training"]) else np.nan,
                          "median_ctrl": np.nanmedian(vals["Control"]) if len(vals["Control"]) else np.nan,
                          "p_mannwhitney": p})
            ax.text(i, 1.01, ptxt(p), transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=8, fontweight="bold" if np.isfinite(p) and p < 0.05 else "normal")
        ax.set_ylabel(label + ("\n(log10)" if metric in LOG_METRICS else ""), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(range(len(odors)))
    axes[-1].set_xticklabels(odors, rotation=30, ha="right")
    handles = [plt.Rectangle((0, 0), 1, 1, fc="none", ec=c, label=a) for a, c in ARM_COLOR.items()]
    handles += [plt.Line2D([], [], marker="o", ls="", color=c, label=r) for r, c in RIG_COLOR.items()]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Training vs control, every metric per odor (box = arm, dots = trials coloured by rig; "
                 "Mann-Whitney per odor, one trial per fly)", y=1.02, fontsize=12)
    fig.tight_layout()
    _save(fig, out / "01_metrics_by_odor_train_vs_ctrl.png")
    return pd.DataFrame(stats)


def fig_metric_usability(t: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Can AUC ratio / peak z stand in for the model? Value by model score + ROC AUC."""
    cand = [m for m in METRICS if m != "score"]
    fig, axes = plt.subplots(1, len(cand), figsize=(4.2 * len(cand), 4.2))
    rows = []
    sub = t[t["score"].notna()]
    for ax, metric in zip(axes, cand):
        v = _metric_values(sub, metric)
        scores = sorted(sub["score"].dropna().unique().astype(int))
        data = [v[(sub["score"].to_numpy() == s) & np.isfinite(v)] for s in scores]
        ax.boxplot(data, positions=scores, widths=0.6, showfliers=True,
                   flierprops=dict(markersize=2, alpha=0.4))
        auc = roc_auc(v, sub["responded"])
        rho, prho = spearmanr(sub["score"], v, nan_policy="omit")
        rows.append({"metric": metric, "roc_auc_vs_responded": auc, "spearman_rho_vs_score": rho,
                     "spearman_p": prho, "n_trials": int(np.isfinite(v).sum())})
        ax.set_title(f"{METRICS[metric].splitlines()[0]}\nROC AUC {auc:.2f} · ρ {rho:.2f}", fontsize=10)
        ax.set_xlabel("Model score")
        ax.set_ylabel("log10" if metric in LOG_METRICS else "")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Does each measure track the model?  ROC AUC = how well it separates responded "
                 "(score ≥ 2) from not (0.5 chance, 1.0 perfect); all test trials, both arms",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, out / "02_measure_vs_model_score.png")
    return pd.DataFrame(rows)


def _per_fly(t: pd.DataFrame, odors: list[str] | None = None) -> pd.DataFrame:
    s = t if odors is None else t[t.odor.isin(odors)]
    g = s.groupby(["arm", "rig", "day", "batch", "fly_id"])
    return g.agg(n_trials=("responded", "size"), responses=("responded", "sum"),
                 mean_score=("score", "mean"), median_auc_log_ratio=("auc_log_ratio", "median"),
                 median_peakz_during=("peakz_during", "median"),
                 median_baseline_sd=("baseline_sd", "median")).reset_index()


def fig_group_breakdown(t: pd.DataFrame, by: str, out: Path, fname: str) -> pd.DataFrame:
    """Response rate (pooled trials) and per-fly metrics per <by> x arm, for
    all odors pooled, IAA (2nd) alone and paraffin alone."""
    sets = {"All odors": None, "IAA (2nd)": ["IAA (2nd)"],
            "Paraffin": [o for o in odor_order(t) if o.lower().startswith("paraffin")]}
    levels = sorted(t[by].unique())
    rows = []
    fig, axes = plt.subplots(2, len(sets), figsize=(5.5 * len(sets), 8.5))
    for col, (name, odors) in enumerate(sets.items()):
        s = t if odors is None else t[t.odor.isin(odors)]
        pf = _per_fly(s)
        ax_rate, ax_score = axes[0, col], axes[1, col]
        width = 0.38
        for j, arm in enumerate(("Training", "Control")):
            rates, ns, nfs = [], [], []
            for lv in levels:
                g = s[(s[by] == lv) & (s.arm == arm)]
                n, k = int(g["responded"].notna().sum()), float(g["responded"].sum())
                rates.append(100 * k / n if n else np.nan)
                ns.append(n)
                nfs.append(g["fly_id"].nunique())
                rows.append({"set": name, by: lv, "arm": arm, "n_flies": g["fly_id"].nunique(),
                             "n_trials": n, "responses": int(k),
                             "pct_responded": 100 * k / n if n else np.nan,
                             "mean_score": g["score"].mean()})
            x = np.arange(len(levels)) + (j - 0.5) * width
            ax_rate.bar(x, rates, width, color=ARM_COLOR[arm], label=arm)
            for xi, r, n, nf in zip(x, rates, ns, nfs):
                if n:
                    ax_rate.text(xi, (r if np.isfinite(r) else 0) + 1, f"{r:.0f}%\n{nf}f/{n}t",
                                 ha="center", fontsize=7)
            # per-fly mean score, dots
            for li, lv in enumerate(levels):
                v = pf[(pf[by] == lv) & (pf.arm == arm)]["mean_score"].to_numpy(float)
                ax_score.scatter(li + (j - 0.5) * width + np.random.default_rng(li).uniform(-0.07, 0.07, v.size),
                                 v, color=ARM_COLOR[arm], s=18, alpha=0.8)
        p_tr = kw([pf[(pf[by] == lv) & (pf.arm == "Training")]["mean_score"] for lv in levels])
        p_ct = kw([pf[(pf[by] == lv) & (pf.arm == "Control")]["mean_score"] for lv in levels])
        ax_rate.set_title(f"{name}: % trials responded", fontsize=11)
        ax_score.set_title(f"{name}: per-fly mean score\n{by} effect (Kruskal-Wallis, flies): "
                           f"training {ptxt(p_tr)}, control {ptxt(p_ct)}", fontsize=9)
        for ax in (ax_rate, ax_score):
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels(levels, rotation=20)
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        ax_rate.set_ylim(0, 105)
        ax_score.set_ylabel("Mean model score per fly")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_ylabel("% responded (pooled trials)")
    fig.suptitle(f"By {by}: label = %, flies (f) / trials (t)", fontsize=12)
    fig.tight_layout()
    _save(fig, out / fname)
    return pd.DataFrame(rows)


def fig_fly_matrix(t: pd.DataFrame, out: Path) -> None:
    """Every fly x odor score, grouped by arm then batch: spot flies or batches
    that respond to everything or nothing."""
    odors = odor_order(t)
    from scripts.analysis.score_summary import _score_cmap
    cmap, norm = _score_cmap()
    flies = (t[["arm", "day", "rig", "batch", "fly_id"]].drop_duplicates()
             .sort_values(["arm", "batch", "fly_id"], ascending=[False, True, True]))
    m = (t.pivot_table(index="fly_id", columns="odor", values="score", aggfunc="first")
         .reindex(index=flies["fly_id"], columns=odors))
    fig, ax = plt.subplots(figsize=(1.0 * len(odors) + 4, 0.3 * len(flies) + 2))
    im = ax.imshow(m.to_numpy(float), aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(odors)))
    ax.set_xticklabels(odors, rotation=30, ha="right")
    labels = [f"{a[:4]} · {r} · {fid}" for a, r, fid in zip(flies["arm"], flies["rig"], flies["fly_id"])]
    ax.set_yticks(range(len(flies)))
    ax.set_yticklabels(labels, fontsize=7)
    for i, v in enumerate(m.to_numpy(float)):
        for j, s in enumerate(v):
            if np.isfinite(s):
                ax.text(j, i, int(s), ha="center", va="center", fontsize=6)
    split = int((flies["arm"] == "Training").sum())
    ax.axhline(split - 0.5, color="black", lw=2)
    fig.colorbar(im, ax=ax, fraction=0.02, label="Model score")
    ax.set_title("Every fly x odor (model score): Training above the line, Control below; rows by batch")
    fig.tight_layout()
    _save(fig, out / "05_every_fly_x_odor_scores.png")


def fig_outliers(t: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Per fly: general responsiveness (non-IAA odors) vs before-window noise."""
    non_iaa = [o for o in odor_order(t) if not o.startswith("IAA")]
    pf = _per_fly(t, non_iaa)
    pf["pct_non_iaa_responded"] = 100 * pf["responses"] / pf["n_trials"]
    para = t[t.odor.str.lower().str.startswith("paraffin")].set_index("fly_id")["score"]
    pf["paraffin_score"] = pf["fly_id"].map(para)
    z = (pf["mean_score"] - pf["mean_score"].mean()) / pf["mean_score"].std(ddof=1)
    zn = (pf["median_baseline_sd"] - pf["median_baseline_sd"].mean()) / pf["median_baseline_sd"].std(ddof=1)
    pf["outlier"] = (z.abs() > 2) | (zn.abs() > 2) | (pf["paraffin_score"] >= 2)
    pf["outlier_reason"] = np.select(
        [z > 2, z < -2, zn.abs() > 2, pf["paraffin_score"] >= 2],
        ["responds to most odors", "never responds", "noisy baseline", "responded to paraffin"], "")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for (arm, rig), g in pf.groupby(["arm", "rig"]):
        ax.scatter(g["median_baseline_sd"], g["mean_score"], s=60,
                   marker="o" if arm == "Training" else "s", color=RIG_COLOR.get(rig, "k"),
                   edgecolor="black" if arm == "Training" else "none", label=f"{arm} · {rig}", alpha=0.85)
    for _, r in pf[pf["outlier"]].iterrows():
        ax.annotate(f"{r['fly_id']}\n({r['outlier_reason']})", (r["median_baseline_sd"], r["mean_score"]),
                    fontsize=7, xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Before-odor noise: median SD of the trace before odor (% of range)")
    ax.set_ylabel("Mean model score over the non-IAA odors")
    ax.set_title("Per-fly outliers: general responsiveness vs baseline noise\n"
                 "labelled = >2 SD from the flies' mean on either axis, or a response to paraffin")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out / "06_per_fly_outliers.png")
    return pf


def fig_iaa_by_batch(t: pd.DataFrame, out: Path) -> None:
    """IAA 1st and 2nd per batch: is any single batch carrying the effect?"""
    iaa = [o for o in odor_order(t) if o.startswith("IAA")]
    batches = (t[["arm", "batch", "rig", "day"]].drop_duplicates()
               .sort_values(["arm", "batch"], ascending=[False, True]))
    fig, axes = plt.subplots(1, len(iaa), figsize=(7 * len(iaa), 0.45 * len(batches) + 2), sharey=True)
    for ax, odor in zip(np.atleast_1d(axes), iaa):
        ys = np.arange(len(batches))
        for y, (_, b) in zip(ys, batches.iterrows()):
            g = t[(t.batch == b["batch"]) & (t.odor == odor) & (t.arm == b["arm"])]
            n, k = int(g["responded"].notna().sum()), float(g["responded"].sum())
            ax.barh(y, 100 * k / n if n else 0, color=ARM_COLOR[b["arm"]])
            ax.text((100 * k / n if n else 0) + 1, y, f"{int(k)}/{n}", va="center", fontsize=8)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{b.arm} · {b.rig} · {b.batch}" for b in batches.itertuples()], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 110)
        ax.set_xlabel("% flies responded")
        ax.set_title(odor)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("IAA responses batch by batch (responders / flies)")
    fig.tight_layout()
    _save(fig, out / "07_iaa_by_batch.png")


# ── main ─────────────────────────────────────────────────────────────────────
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wide", type=Path, default=DATA / "all_envelope_rows_wide_combined_base.parquet")
    ap.add_argument("--flagged-csv", type=Path, default=DATA / "flagged-flys-truth.csv")
    ap.add_argument("--predictions-csv", type=Path, default=DATA / "model_predictions.csv")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args(argv)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t = build_table(a.wide, a.flagged_csv, a.predictions_csv, abd.model_auc_eps(a.config))
    t.to_csv(out / "per_trial.csv", index=False)
    print(f"{t.fly_id.nunique()} flies ({t.groupby('arm').fly_id.nunique().to_dict()}), {len(t)} test trials")
    fig_metrics_by_odor(t, out).to_csv(out / "01_metrics_by_odor_stats.csv", index=False)
    fig_metric_usability(t, out).to_csv(out / "02_measure_vs_model_score.csv", index=False)
    fig_group_breakdown(t, "rig", out, "03_by_rig.png").to_csv(out / "03_by_rig.csv", index=False)
    fig_group_breakdown(t, "day", out, "04_by_day.png").to_csv(out / "04_by_day.csv", index=False)
    fig_fly_matrix(t, out)
    fig_outliers(t, out).to_csv(out / "06_per_fly.csv", index=False)
    fig_iaa_by_batch(t, out)


if __name__ == "__main__":
    main()
