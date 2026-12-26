"""Caleb manual-odor flies: one figure per fly, testing traces scored on the
Combined window (user 2026-12-22).

Combined = ``prepost_window_variants.VARIANTS["Combined"]``: scored
[on + 0.5, off + 0.5 + 2) s, baseline cut to [on - 10, on). The same ordinal
model the pipeline uses scores each trial on that window; each panel shows
the Combined score and, for comparison, the production score. Valve times are
per trial (``trial_odor_on_s``), so a trial whose recording started early
(testing_1 after the post-training wait) gets its own window.

Light-only probes are left out. Hand-run, not wired into the pipeline; writes
under Results/Figures/Caleb-Manual-Combined-Window/<dataset>/.

    python3 scripts/analysis/caleb_combined_window_traces.py \\
        --config config/config_caleb.yaml --dataset <dataset>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.analysis import prepost_window_variants as pwv  # noqa: E402
from scripts.analysis import window_rescore as wr  # noqa: E402

OUT_ROOT = Path("/home/ramanlab/Documents/cole/Results/Figures/Caleb-Manual-Combined-Window")
SCORE_COLORS = {-1: "#7b3294", 0: "#555555", 1: "#a6dba0", 2: "#5aae61", 3: "#1b7837",
                4: "#00441b", 5: "#00441b"}


def trial_index(label: str) -> int:
    m = re.search(r"testing_(\d+)", str(label))
    return int(m.group(1)) if m else 10**6


def odor_name(label: str) -> str:
    return re.sub(r"^testing_\d+_?", "", str(label)) or str(label)


def load(config_path: Path, dataset: str):
    cfg = yaml.safe_load(Path(config_path).read_text())
    rp = cfg["reaction_prediction"]
    pred = pd.read_csv(rp["output_csv"], low_memory=False)
    pred = pred.loc[(pred["dataset"].astype(str).str.strip() == dataset)
                    & (pred["trial_type"].astype(str).str.lower() == "testing")]
    pred = pred.loc[~pred["trial_label"].astype(str).str.lower().str.contains("lightonly")]
    wide = pwv.load_wide([Path(rp["data_csv"])], pred)
    return pred.reset_index(drop=True), wide, Path(rp["model_path"])


def rescore(pred: pd.DataFrame, wide: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    booster, mcfg = pwv.load_model(model_path)
    variant = pwv.VARIANTS["Combined"]
    scores = pwv.score_variant(wide, variant, booster, mcfg)
    out = wide.copy()
    out["score_combined"] = scores
    prod = wr._norm_keys(pred[wr.KEY]).assign(score_production=pred["score"].to_numpy())
    out = out.merge(prod, on=wr.KEY, how="left")
    out["delay_s"] = mcfg.odor_delay_s
    return out


def plot_fly(rows: pd.DataFrame, dataset: str, out_dir: Path, delay_s: float) -> Path:
    rows = rows.assign(_i=rows["trial_label"].map(trial_index)).sort_values("_i")
    cols = wr._dir_cols(rows)
    variant = pwv.VARIANTS["Combined"]
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.55 * n + 0.9), sharex=True, squeeze=False)
    fly = str(rows["fly"].iloc[0])
    for ax, (_, r) in zip(axes[:, 0], rows.iterrows()):
        fps = float(r.get("fps") or 40.0)
        y = pd.to_numeric(r[cols], errors="coerce").to_numpy(float)
        t = np.arange(len(y)) / fps
        on, off = float(r["trial_odor_on_s"]), float(r["trial_odor_off_s"])
        (b0, b1), (s0, s1) = pwv.window_seconds(variant, on=on, off=off, model_delay_s=delay_s)
        ax.axvspan(on, off, color="#e6e6e6", zorder=0, linewidth=0)
        ax.axvspan(b0, b1, color="#cfe3f5", alpha=0.6, zorder=0, linewidth=0)
        ax.axvline(s0, **pwv.WINDOW_LINE)
        ax.axvline(s1, **pwv.WINDOW_LINE)
        ax.plot(t, y, color="black", lw=1.0)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        ax.spines[["top", "right"]].set_visible(False)
        sc, sp = int(r["score_combined"]), r["score_production"]
        sp_txt = "–" if pd.isna(sp) else f"{int(sp)}"
        ax.text(0.005, 0.95, f"{trial_index(r['trial_label'])}. {odor_name(r['trial_label'])}",
                transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
        ax.text(0.995, 0.95, f"Combined score: {sc}", transform=ax.transAxes, va="top",
                ha="right", fontsize=9, fontweight="bold", color=SCORE_COLORS.get(sc, "black"))
        ax.text(0.995, 0.62, f"production: {sp_txt}", transform=ax.transAxes, va="top",
                ha="right", fontsize=7.5, color="#666666")
    axes[-1, 0].set_xlabel("Time (s)")
    axes[n // 2, 0].set_ylabel("Max distance x angle %  (trace the model scores)")
    fig.suptitle(f"{dataset}\n{fly} — testing trials scored on the Combined window",
                 fontsize=10, fontweight="bold")
    fig.text(0.01, 0.005, "grey = odor (valve) · light blue = the 10 s baseline the model sees · "
             "dashed = scored window (on+0.5 s → off+2.5 s) · same ordinal model as production",
             fontsize=7.5, color="#444444", style="italic")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{fly}_combined_window_traces.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config_caleb.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = ap.parse_args(argv)
    pred, wide, model_path = load(a.config, a.dataset)
    scored = rescore(pred, wide, model_path)
    out_dir = a.out_root / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["fly", "fly_number", "trial_label", "trial_odor_on_s", "score_production", "score_combined"]
    scored[keep].sort_values(["fly", "trial_label"]).to_csv(out_dir / "combined_window_scores.csv", index=False)
    for fly, rows in scored.groupby("fly"):
        print(plot_fly(rows, a.dataset, out_dir, float(scored["delay_s"].iloc[0])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
