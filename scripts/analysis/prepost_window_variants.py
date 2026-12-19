"""Pre-vs-post repeats figures re-scored on a changed window (user 2026-12-17).

Each variant changes ONE thing from how production scores a trial (Combined
applies all three together), and writes
NEW folders beside the production ones, never into them:

    variant        scored window ("during")      baseline
    production     [on + 1,   off + 1)           [0, on)
    Odor-Plus-2s   [on + 1,   off + 1 + 2)       [0, on)
    Delay-0.5s     [on + 0.5, off + 0.5)         [0, on)
    Baseline-10s   [on + 1,   off + 1)           [on - 10, on)
    Combined       [on + 0.5, off + 0.5 + 2)       [on - 10, on)   all three at once
    Odor-Plus-5s   [on + 1,   off + 1 + 5)         [0, on)
    Combined-Plus-5s [on + 0.5, off + 0.5 + 5)     [on - 10, on)   Combined, +5 s not +2

``on`` / ``off`` are the valve times: 30.075 / 40.075 s for the hexanol cohort,
so production scores 31.08 -> 41.08 s. The 1 s is the model's odor-arrival
delay (``fbr_odor_delay_s``); the second between valve-on and on + delay is
left out of every value. Delay-0.5s overrides that delay, which moves both
ends of the window, as production's delay does, and shortens the left-out
transit to 0.5 s.

Baseline-10s cuts the trace to start 10 s before valve-on, so every value the
model derives from the baseline (the AUC threshold, AUC-Before, the
before-window min/max, the base SD, the signal features' before-statistics)
sees only those 10 s. The whole-trial min/max (``local_min``, ``local_max``,
``local_max_over_global_min``) are put back from the full trace: they are not
baseline values, and leaving them cut would change two things at once. A
trial whose baseline is already 10 s or shorter (the light-only probe) is left
whole.

The model was trained on production's layout. A variant shows it trials in a
form it never saw, so read a variant as "what the same model says on this
window", not as a recalibrated scorer.

Per variant and dataset:

    Pre-vs-Post-Repeats-<variant>/<dataset>/          by_presentation + paired,
        their CSVs, and the rescored predictions
    Pre-vs-Post-Repeats-Traces-<variant>/<dataset>/   one figure per fly, the
        variant's scores, the scored window between dashed lines; for
        Baseline-10s the x axis starts where the baseline does

Everything else (flagged flies, light-only trials dropped, 2 + 2 presentations,
odor remaps, trace style) is what the production steps use. Hand-run; not wired
into the pipeline.

Usage
-----
    python3 scripts/analysis/prepost_window_variants.py --config config/config_new.yaml \
        [--variants Odor-Plus-2s Delay-0.5s Baseline-10s] [--datasets Hex-...]
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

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

from flybehavior_response import xgb_ordinal as xo  # noqa: E402
from flybehavior_response.window_features import (  # noqa: E402
    PROTOCOL_ODOR_OFF_S,
    PROTOCOL_ODOR_ON_S,
)

from fbpipe.config import canon_fly_number, load_flagged_fly_exclusions  # noqa: E402
from fbpipe.utils.tables import read_table  # noqa: E402
from scripts.analysis import prepost_repeats_comparison as prc  # noqa: E402
from scripts.analysis import prepost_repeats_traces as prt  # noqa: E402
from scripts.analysis import pretest_vs_test_traces as pvt  # noqa: E402
from scripts.analysis import window_rescore as wr  # noqa: E402

DEFAULT_DATASETS = ("Hex-PrePost10sTrain10sP-Training-24-0.1",)
DEFAULT_FPS = 40.0
#: The production steps' folders. A variant never writes into either.
PRODUCTION_FOLDERS = ("Pre-vs-Post-Repeats", "Pre-vs-Post-Repeats-Traces")
WINDOW_LINE = dict(color="#333333", linestyle=(0, (4, 2)), linewidth=0.9, zorder=1)
BASELINE_SHADE = dict(color="#9a9a9a", alpha=0.12, linewidth=0, zorder=0)


# ── variants ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Variant:
    name: str
    spec: wr.WindowSpec
    #: Odor-arrival delay in s. None: the model's own (1 s for guard60).
    delay_s: float | None = None
    #: Seconds of baseline kept before valve-on. None: all of it, [0, on).
    baseline_s: float | None = None


_ODOR = wr.window_spec("odor")
PRODUCTION = Variant("production", _ODOR)
VARIANTS: dict[str, Variant] = {
    v.name: v for v in (
        Variant("Odor-Plus-2s", wr.window_spec("odor_plus_after", after_s=2.0)),
        Variant("Delay-0.5s", _ODOR, delay_s=0.5),
        Variant("Baseline-10s", _ODOR, baseline_s=10.0),
        # All three at once (user 2026-12-18): scored 30.58 -> 42.58 s, baseline 20.08 -> 30.08 s.
        Variant("Combined", wr.window_spec("odor_plus_after", after_s=2.0),
                delay_s=0.5, baseline_s=10.0),
        # Extended 5 s past off instead of 2 (user 2026-12-18): alone, and in the combined set.
        Variant("Odor-Plus-5s", wr.window_spec("odor_plus_after", after_s=5.0)),
        Variant("Combined-Plus-5s", wr.window_spec("odor_plus_after", after_s=5.0),
                delay_s=0.5, baseline_s=10.0),
    )
}


def window_seconds(variant: Variant, *, on: float, off: float,
                   model_delay_s: float | None) -> tuple[tuple[float, float],
                                                         tuple[float, float]]:
    """``((baseline start, end), (scored start, end))`` in s of the full clip."""
    d = model_delay_s if variant.delay_s is None else variant.delay_s
    d = float(d or 0.0)
    ref = {"on": on + d, "off": off + d}
    spec = variant.spec
    scored = (ref[spec.start_ref] + spec.start_offset_s, ref[spec.end_ref] + spec.end_offset_s)
    b0 = 0.0 if variant.baseline_s is None else max(on - float(variant.baseline_s), 0.0)
    return (b0, on), scored


def fmt_s(x: float) -> str:
    """Seconds to 2 decimals, rounding half UP: 31.075 -> "31.08".

    Plain ``f"{x:.2f}"`` gives "31.07", because 30.075 + 1 is stored as
    31.07499...; the user specifies these windows as 31.08 / 41.08 / 43.08.
    """
    return f"{math.floor(x * 100 + 0.5 + 1e-6) / 100:.2f}"


def describe(variant: Variant, *, on: float, off: float, model_delay_s: float | None) -> str:
    """One line naming the windows, in the clip's own seconds."""
    (b0, b1), (s0, s1) = window_seconds(variant, on=on, off=off, model_delay_s=model_delay_s)
    return f"scored {fmt_s(s0)}–{fmt_s(s1)} s, baseline {fmt_s(b0)}–{fmt_s(b1)} s"


def variant_folders(results_root: Path, variant: Variant) -> tuple[Path, Path]:
    """``(bars folder, traces folder)`` for ``variant`` under ``results_root``."""
    root = Path(results_root)
    return (root / f"Pre-vs-Post-Repeats-{variant.name}",
            root / f"Pre-vs-Post-Repeats-Traces-{variant.name}")


def assert_not_production(path: Path) -> None:
    """Refuse any path inside a production folder: those are never overwritten."""
    for part in Path(path).parts:
        if part in PRODUCTION_FOLDERS:
            raise ValueError(f"refusing to write into production folder {part!r}: {path}")


# ── features and scores ─────────────────────────────────────────────────────
def crop_to_baseline(df: pd.DataFrame, baseline_s: float,
                     default_fps: float = DEFAULT_FPS) -> pd.DataFrame:
    """Each trace cut to start ``baseline_s`` before valve-on, timing shifted.

    The cut is whole frames, so valve-on stays on a frame and the baseline is
    exactly ``baseline_s``. A trial with less baseline than that is untouched.
    The tail is padded with NaN, never wrapped round. ``df`` is not modified.
    """
    cols = wr._dir_cols(df)
    x = df[cols].to_numpy(dtype=float)
    n = len(df)

    def col(name: str, fallback: float) -> np.ndarray:
        if name not in df.columns:
            return np.full(n, fallback)
        return pd.to_numeric(df[name], errors="coerce").fillna(fallback).to_numpy(float)

    fps = col("fps", default_fps)
    fps = np.where(fps > 0, fps, default_fps)
    on = col("trial_odor_on_s", PROTOCOL_ODOR_ON_S)
    off = col("trial_odor_off_s", PROTOCOL_ODOR_OFF_S)
    k = np.rint(np.maximum(on - float(baseline_s), 0.0) * fps).astype(int)
    if not k.any():
        return df.copy()
    y = np.full_like(x, np.nan)
    for i in range(n):
        y[i, : x.shape[1] - k[i]] = x[i, k[i]:]
    shift = k / fps
    out = df.copy()
    out[cols] = y
    out["trial_odor_on_s"] = on - shift
    out["trial_odor_off_s"] = off - shift
    if "trial_duration_s" in out.columns:
        out["trial_duration_s"] = pd.to_numeric(out["trial_duration_s"], errors="coerce") - shift
    out["fps"] = fps
    return out


def variant_raw_features(wide: pd.DataFrame, variant: Variant,
                         model_delay_s: float | None) -> pd.DataFrame:
    """Every window value and signal feature of each row under ``variant``."""
    d = model_delay_s if variant.delay_s is None else float(variant.delay_s)
    if d is None:
        raise ValueError("these variants assume a delay model (fbr_odor_delay_s); "
                         "a delay-free model reads the pipeline's AUC columns instead")
    if variant.baseline_s is None:
        return wr.raw_features(wide, variant.spec, odor_delay_s=d)
    raw = wr.raw_features(crop_to_baseline(wide, variant.baseline_s), variant.spec,
                          odor_delay_s=d)
    full = wr.raw_features(wide, _ODOR, odor_delay_s=d)
    for key in wr._WHOLE_TRIAL:
        raw[key] = full[key].to_numpy()
    return raw


def score_variant(wide: pd.DataFrame, variant: Variant, booster, cfg) -> np.ndarray:
    """Ordinal scores of every row of ``wide``: production's model and two-guard."""
    d = cfg.odor_delay_s if variant.delay_s is None else float(variant.delay_s)
    raw = variant_raw_features(wide, variant, cfg.odor_delay_s)
    cfg_v = replace(cfg, odor_delay_s=d)
    feats = xo._finish(raw, cfg_v.features, cfg_v.fill_values, cfg_v.auc_eps)
    return np.asarray(xo.predict_ordinal_scores(booster, feats)).astype(int)


# ── tables ──────────────────────────────────────────────────────────────────
def paths_from_config(config_path: Path) -> dict:
    """Every input path, read from the pipeline config (never typed in)."""
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh) or {}
    rp = cfg.get("reaction_prediction") or {}
    an = cfg.get("analysis") or {}
    traces = an.get("prepost_repeats_traces") or {}
    bars = an.get("prepost_repeats") or {}
    return {
        "predictions_csv": Path(rp["output_csv"]),
        "model_path": Path(rp["model_path"]),
        "wide": [Path(traces["pretest_wide_csv"]), Path(traces["testing_wide_csv"])],
        "flagged_flies_csv": str(cfg.get("flagged_flies_csv") or ""),
        "results_root": Path(bars["out_dir"]).parent,
        "binary_threshold": int(bars.get("binary_threshold", prc.BINARY_THRESHOLD)),
        "style": pvt.TraceStyle(
            fps_default=float(traces.get("fps_default", DEFAULT_FPS)),
            odor_on_s=float(traces.get("odor_on_s", PROTOCOL_ODOR_ON_S)),
            odor_off_s=float(traces.get("odor_off_s", PROTOCOL_ODOR_OFF_S))),
        "n_presentations": int(traces.get("n_presentations", prt.N_PRESENTATIONS)),
    }


def load_template(predictions_csv: Path, datasets: Sequence[str]) -> pd.DataFrame:
    """The production predictions of ``datasets``' pre- and post-test trials."""
    df = pd.read_csv(predictions_csv, low_memory=False)
    df = df.loc[df["dataset"].astype(str).str.strip().isin(set(datasets))]
    tt = df["trial_type"].astype(str).str.strip().str.lower()
    return df.loc[tt.isin({"pretest", "testing"})].reset_index(drop=True)


def load_wide(wide_paths: Sequence[Path], template: pd.DataFrame) -> pd.DataFrame:
    """Trace rows of the template's trials (frozen folders dropped)."""
    wide = wr.load_wide_rows(wide_paths, template["dataset"].astype(str).unique())
    keys = wr._norm_keys(template[wr.KEY]).drop_duplicates()
    return wide.merge(keys, on=wr.KEY, how="inner").reset_index(drop=True)


def load_model(model_path: Path):
    booster = xo.load_xgb_model(model_path)
    return booster, xo.scoring_config(booster)


def rescore(template: pd.DataFrame, wide: pd.DataFrame, variant: Variant, booster, cfg,
            *, binary_threshold: int, label: str) -> pd.DataFrame:
    """``template`` with every score from ``variant``; rows with no trace dropped."""
    scores = score_variant(wide, variant, booster, cfg)
    return wr.apply_scores(template, wide[wr.KEY].assign(score=scores),
                           binary_threshold=binary_threshold, window_label=label)


def cohort_timing(wide: pd.DataFrame) -> tuple[float, float]:
    """Median valve on / off of the odor trials (the light-only probe excluded)."""
    on = pd.to_numeric(wide["trial_odor_on_s"], errors="coerce")
    off = pd.to_numeric(wide["trial_odor_off_s"], errors="coerce")
    odor = ~wide["trial_label"].astype(str).str.lower().str.contains("lightonly")
    return float(on[odor].median()), float(off[odor].median())


# ── figures ─────────────────────────────────────────────────────────────────
def render_bars(rescored: pd.DataFrame, *, dataset: str, out_dir: Path, title: str,
                flagged_flies_csv: str, binary_threshold: int) -> list[Path]:
    """``prepost_repeats_comparison.render_dataset`` with the variant in the title."""
    assert_not_production(out_dir)
    trials = prc.load_trials(rescored, datasets=[dataset], flagged_flies_csv=flagged_flies_csv,
                             binary_threshold=binary_threshold)
    if trials.empty:
        print(f"[window-variants] {dataset}: no scored pre/post trials")
        return []
    sub, n_dropped = prc.complete_flies(trials[trials["dataset_canon"] == dataset])
    if sub.empty:
        print(f"[window-variants] {dataset}: no fly with 2 pre + 2 post per odor")
        return []
    trained = prc._trained_label(dataset)
    odors = prc.odor_order(sub["odor"].unique(), trained)
    n_flies = int(sub[prc.KEY].drop_duplicates().shape[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = prc._safe_dirname(dataset)
    pres = prc.presentation_summary(sub)
    rates = prc.per_fly_rates(sub)
    paired = prc.paired_summary(sub, rates)
    pres.to_csv(out_dir / f"{stem}_by_presentation.csv", index=False)
    paired.to_csv(out_dir / f"{stem}_paired_summary.csv", index=False)
    rates.to_csv(out_dir / f"{stem}_per_fly_rates.csv", index=False)
    p1 = out_dir / f"{stem}_by_presentation.png"
    p2 = out_dir / f"{stem}_paired.png"
    prc.plot_by_presentation(pres, odors, dataset=title, trained=trained, n_flies=n_flies, path=p1)
    prc.plot_paired(paired, rates, odors, dataset=title, trained=trained, n_flies=n_flies, path=p2)
    if n_dropped:
        print(f"[window-variants] {dataset}: {n_dropped} fly-odor pair(s) without 2+2 dropped")
    return [p1, p2]


def _mark_windows(fig, variant: Variant, *, on: float, off: float,
                  model_delay_s: float | None, note: str) -> None:
    """Dashed lines at the scored window; the baseline shaded when it is cut."""
    (b0, b1), (s0, s1) = window_seconds(variant, on=on, off=off, model_delay_s=model_delay_s)
    axes = [ax for ax in fig.axes if ax.get_subplotspec() is not None]
    for ax in axes:
        ax.axvline(s0, **WINDOW_LINE)
        ax.axvline(s1, **WINDOW_LINE)
        if variant.baseline_s is not None:
            ax.axvspan(b0, b1, **BASELINE_SHADE)
    if variant.baseline_s is not None and axes:
        axes[0].set_xlim(left=b0)   # shared x: every row starts at the baseline
    fig.text(0.01, 0.0, note, ha="left", va="top", fontsize=8, color="#444444",
             style="italic", transform=fig.transFigure)


def drop_flagged(df: pd.DataFrame, flagged_flies_csv: str) -> pd.DataFrame:
    """``df`` without the flies the flagged-flies CSV excludes (FLY-State != 1).

    The bar figures drop these through ``prc.load_trials``; the production traces
    step does not, so the variant traces apply the same rule here (user 2026-12-18).
    """
    if not flagged_flies_csv or df.empty:
        return df
    excluded = load_flagged_fly_exclusions(flagged_flies_csv)
    if not excluded:
        return df
    keys = zip(df["dataset"].astype(str).str.strip(), df["fly"].astype(str).str.strip(),
               df["fly_number"].map(canon_fly_number))
    keep = np.fromiter((k not in excluded for k in keys), dtype=bool, count=len(df))
    return df.loc[keep]


def render_traces(*, dataset: str, rescored_csv: Path, wide_paths: Sequence[Path],
                  out_dir: Path, variant: Variant, style, n_presentations: int,
                  on: float, off: float, model_delay_s: float | None,
                  config_path: Path | None, flagged_flies_csv: str = "") -> list[Path]:
    """One figure per fly, as ``prepost_repeats_traces``, with the variant's scores.

    Flagged flies are left out, as in the bar figures.
    """
    assert_not_production(out_dir)
    if config_path is not None:
        pvt._register_odor_remaps(config_path)
    scores = pvt.load_scores(rescored_csv)
    filt = [("dataset", "in", [dataset])]
    pretest = drop_flagged(read_table(wide_paths[0], filters=filt), flagged_flies_csv)
    testing = drop_flagged(read_table(wide_paths[1], filters=filt), flagged_flies_csv)
    flies = prt.pair_flies(pretest, testing, cohorts=[dataset], scores=scores,
                           n_presentations=n_presentations)
    (b0, b1), (s0, s1) = window_seconds(variant, on=on, off=off, model_delay_s=model_delay_s)
    prod = describe(PRODUCTION, on=on, off=off, model_delay_s=model_delay_s)
    note = (f"{variant.name}: dashed lines = scored window {fmt_s(s0)}–{fmt_s(s1)} s; "
            f"baseline {fmt_s(b0)}–{fmt_s(b1)} s"
            + (" (shaded; x axis starts there)" if variant.baseline_s is not None else "")
            + f". Scores from this window; production: {prod}.")
    written = []
    for entry in flies:
        path = prt.output_path(out_dir, entry)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig = prt.build_figure(entry, style)
        _mark_windows(fig, variant, on=on, off=off, model_delay_s=model_delay_s, note=note)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


# ── driver ──────────────────────────────────────────────────────────────────
def run(config_path: Path, variants: Sequence[str], datasets: Sequence[str],
        results_root: Path | None = None) -> dict[str, list[Path]]:
    paths = paths_from_config(config_path)
    root = Path(results_root) if results_root is not None else paths["results_root"]
    template = load_template(paths["predictions_csv"], datasets)
    wide = load_wide(paths["wide"], template)
    booster, cfg = load_model(paths["model_path"])
    written: dict[str, list[Path]] = {}
    for name in variants:
        variant = VARIANTS[name]
        bars_root, traces_root = variant_folders(root, variant)
        for dataset in datasets:
            t = template.loc[template["dataset"].astype(str).str.strip() == dataset]
            w = wide.loc[wide["dataset"].astype(str) == dataset]
            if t.empty or w.empty:
                print(f"[window-variants] {dataset}: no rows, skipped")
                continue
            on, off = cohort_timing(w)
            desc = describe(variant, on=on, off=off, model_delay_s=cfg.odor_delay_s)
            out = rescore(t, w, variant, booster, cfg,
                          binary_threshold=paths["binary_threshold"],
                          label=f"{variant.name}: {desc}")
            bars_dir = bars_root / prc._safe_dirname(dataset)
            assert_not_production(bars_dir)
            bars_dir.mkdir(parents=True, exist_ok=True)
            csv = bars_dir / f"{prc._safe_dirname(dataset)}_model_predictions_{variant.name}.csv"
            out.to_csv(csv, index=False)
            changed = int((out["score"].to_numpy() != t.set_index(wr.KEY).loc[
                out.set_index(wr.KEY).index, "score"].to_numpy()).sum())
            print(f"[window-variants] {variant.name} {dataset}: {desc}; "
                  f"{changed}/{len(out)} trial scores differ from production")
            files = render_bars(out, dataset=dataset, out_dir=bars_dir,
                                title=f"{dataset} — {variant.name} ({desc})",
                                flagged_flies_csv=paths["flagged_flies_csv"],
                                binary_threshold=paths["binary_threshold"])
            files += render_traces(dataset=dataset, rescored_csv=csv, wide_paths=paths["wide"],
                                   out_dir=traces_root, variant=variant, style=paths["style"],
                                   n_presentations=paths["n_presentations"], on=on, off=off,
                                   model_delay_s=cfg.odor_delay_s, config_path=config_path,
                                   flagged_flies_csv=paths["flagged_flies_csv"])
            written[f"{variant.name}/{dataset}"] = [csv, *files]
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config_new.yaml")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--results-root", type=Path, default=None,
                    help="Default: the parent of analysis.prepost_repeats.out_dir.")
    args = ap.parse_args(argv)
    written = run(args.config, args.variants, args.datasets, args.results_root)
    for key, files in written.items():
        print(f"[window-variants] {key}: {len(files)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
