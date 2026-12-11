#!/usr/bin/env python3
"""IAA-Odor10sP per-fly testing traces with abdomen curling: one figure per fly, one panel per
testing trial (light-only trial dropped), laid out like the pipeline's Raw-Testing-PER-Traces.

Each trial panel:
  * the production PER trace (wide table ``dir_val_*``, Max Distance x Angle %, the main
    YOLO model -- never the abdomen model) in black, odor window grey;
  * abdomen movements shaded purple: the bend leaves its resting level up OR down by >= 10 deg
    for >= 0.3 s, shaded from where it left rest until it is back at rest
    (``abdomen_coupling.movement_spans``; user rule 2026-12-09);
  * clear tucks (frozen detector, _data/clear_tucks.csv) as red down-triangles;
  * a thin strip under the panel with the abdomen bend itself (deg from its resting level).

Unflagged flies only. Abdomen time base = production frame / fps.
Hand-run:  PYTHONPATH=src <yolo-env python> scripts/analysis/per_iaa_curl_traces.py
Output:    Results/Training/IAA-Odor10sP/Per+Abdo/<dataset>/
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from per_analysis import abdomen_coupling as ac  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

DATASETS = ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"]
CURL_COL, TUCK_COL = "#8e44ad", "#d62728"


def _curl_spans(t, bend, rise=ac.CURL_RISE_DEG, min_s=ac.CURL_MIN_S):
    rest = float(np.nanmedian(bend))
    above = np.where(np.isfinite(bend), bend > rest + rise, False)
    need = max(1, int(round(min_s / float(np.nanmedian(np.diff(t))))))
    return [(t[a], t[min(b, len(t) - 1)]) for a, b in ac._merged_runs(above, 1) if (b - a) >= need]


def _wide_traces(keys: pd.DataFrame) -> dict:
    """(dataset, batch, fly_number, trial_label) -> PER % trace from the production wide table."""
    path = td.WIDE["testing"]
    names = pq.read_schema(path).names
    vals = [c for c in names if c.startswith("dir_val_")]
    w = pd.read_parquet(path, columns=["dataset", "fly", "fly_number", "trial_label", "trace_len", "frozen", *vals],
                        filters=[("dataset", "in", DATASETS)])
    w = w[~w["frozen"].fillna(False).astype(bool)]
    w["fly_number"] = w["fly_number"].map(td.canon_fly_number)
    w = w.sort_values("trace_len", ascending=False).drop_duplicates(["dataset", "fly", "fly_number", "trial_label"])
    out = {}
    for r in w.itertuples(index=False):
        n = int(r.trace_len)
        out[(r.dataset, r.fly, r.fly_number, r.trial_label)] = np.asarray(r[6:6 + n], float)
    return out


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    idx = td.trial_index(td.load_roster(DATASETS), phases=("testing",))
    idx = idx[idx["distances_path"].notna()].sort_values(["fly_id", "trial_num"]).reset_index(drop=True)
    idx["trial_key"] = idx["fly_id"] + "/" + idx["phase"] + "_" + idx["trial_num"].astype(str)
    traces = _wide_traces(idx)
    tucks = pd.read_csv(td.RESULTS_ROOT / "_data" / "clear_tucks.csv")
    tucks = tucks[tucks["tuck"].astype(bool)]
    root = Path("/home/ramanlab/Documents/cole/Results/Training/IAA-Odor10sP/Per+Abdo")
    made, rows = 0, []
    for fly_id, f in idx.groupby("fly_id", sort=False):
        ds, batch, num = f["dataset"].iloc[0], f["batch"].iloc[0], f["fly_number"].iloc[0]
        n = len(f)
        H = 1.95 * n + 1.3
        fig = plt.figure(figsize=(11, H))
        gs = fig.add_gridspec(2 * n, 1, height_ratios=[3, 1] * n, hspace=0.12, top=1 - 1.25 / H, bottom=0.5 / H)
        axes, any_abd = [], False
        for i, r in enumerate(f.itertuples()):
            ax = fig.add_subplot(gs[2 * i], sharex=axes[0] if axes else None)
            sx = fig.add_subplot(gs[2 * i + 1], sharex=ax)
            axes += [ax, sx]
            fps, on, off = float(r.fps), float(r.odor_on_s), float(r.odor_off_s)
            per = traces.get((ds, batch, num, r.trial_label))
            for a in (ax, sx):
                a.axvspan(on, off, color="0.9", zorder=0)
                a.spines[["top", "right"]].set_visible(False)
            if per is not None:
                ax.plot(np.arange(len(per)) / fps, per, color="k", lw=1.2, zorder=3)
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 100])
            ax.text(0.01, 0.93, r.odor or r.trial_label, transform=ax.transAxes, va="top", fontsize=11,
                    fontweight="bold")
            d = td.read_signals(r.distances_path)
            gdir = td.ABDOMEN_ROOT / ds / batch / "geometry" / Path(r.distances_path).parent.name
            g = ac.match_geometry_fly((float(np.nanmedian(d["x_class0"])), float(np.nanmedian(d["y_class0"]))),
                                      gdir, num)
            ab = ac.load_abdomen(g, fps=fps) if g is not None else None
            n_curl, rest = 0, None
            if ab is not None and np.isfinite(ab["bend"]).mean() >= 0.5:
                any_abd = True
                spans, rest = ac.movement_spans(ab["t"], ab["bend"], return_rest=True)
                n_curl = len(spans)
                for s0, s1 in spans:
                    for a in (ax, sx):
                        a.axvspan(s0, s1, color=CURL_COL, alpha=0.22, lw=0, zorder=1)
                sx.plot(ab["t"], ab["bend"] - rest, color=CURL_COL, lw=0.8)
                for y in (ac.MOVE_TRIGGER_DEG, -ac.MOVE_TRIGGER_DEG):
                    sx.axhline(y, color=CURL_COL, lw=0.6, ls=":")
            else:
                sx.text(0.01, 0.5, "no abdomen data", transform=sx.transAxes, va="center", fontsize=8, color="0.4")
            if rest is not None:
                rel = ab["bend"] - rest
                if np.isfinite(rel).any():
                    lo, hi = np.nanmin(rel), np.nanmax(rel)
                    sx.set_ylim(min(-20, lo - 5), max(30, hi + 5))
            sx.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
            sx.tick_params(labelsize=7)
            tk = tucks[(tucks["fly_id"] == fly_id) & (tucks["trial_label"] == r.trial_label)]
            for o in tk["onset_s"]:
                ax.plot(o, 3, marker="v", ms=9, color=TUCK_COL, mec="white", zorder=5)
            rows.append(dict(fly_id=fly_id, trial_label=r.trial_label, per_trace=per is not None,
                             abdomen=ab is not None, movements=n_curl, tucks=len(tk)))
        for a in axes[:-1]:
            a.tick_params(labelbottom=False)
        axes[-1].set_xlabel("Time (s)", fontsize=12)
        axes[-1].set_xlim(0, max(len(v) for k, v in traces.items() if k[:3] == (ds, batch, num)) / 40.0
                          if any(k[:3] == (ds, batch, num) for k in traces) else 70)
        fig.supylabel("PER: Max Distance x Angle %   |   strip: abdomen bend (deg from rest)", fontsize=11)
        fig.suptitle(f"Proboscis + abdomen across testing trials\n{ds}  {batch} - Fly {num}", fontsize=13,
                     fontweight="bold", y=1 - 0.05 / H)
        fig.legend(handles=[Patch(color="0.9", label="Odor"),
                            Patch(color=CURL_COL, alpha=0.3, label="abdomen movement (±10° from rest ≥ 0.3 s, until back at rest)"),
                            Line2D([], [], color="k", lw=1.2, label="PER % (main model)"),
                            Line2D([], [], marker="v", ls="", color=TUCK_COL, ms=8, label="clear tuck")],
                   loc="center", fontsize=8, frameon=False, ncol=4, bbox_to_anchor=(0.5, 1 - 0.95 / H))
        out = root / ds
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{batch}_fly{num}_testing_per_and_abdomen_curl.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        made += 1
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    print(made, "figures ->", root)
    m = pd.DataFrame(rows)
    print(m.groupby(m["fly_id"].str.split("/").str[0])[["per_trace", "abdomen"]].mean())


if __name__ == "__main__":
    main()
