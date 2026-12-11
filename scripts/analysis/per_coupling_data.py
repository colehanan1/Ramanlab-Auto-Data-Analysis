#!/usr/bin/env python3
"""Shared coupling data layer: build, regression checks and the QC figure (spec §8). Hand-run.

Real-data runs go through the slot and memory wrapper (3 global slots, MemoryMax=12G):

    PY="env PYTHONPATH=src /home/ramanlab/anaconda3/envs/yolo-env/bin/python3"
    scripts/analysis/run_heavy.sh --detach --name coupling_build $PY scripts/analysis/per_coupling_data.py build --workers 4
    scripts/analysis/run_heavy.sh --detach --name coupling_check $PY scripts/analysis/per_coupling_data.py check
    scripts/analysis/run_heavy.sh --detach --name coupling_qc    $PY scripts/analysis/per_coupling_data.py qc

``build [--cohorts odor10sp sensitivity ...] [--workers N]`` builds the four ``_data/coupling_*`` files
(default cohorts: odor10sp sensitivity; a later one-cohort build keeps the others); ``check`` writes
``coupling_checks.csv`` (+ ``coupling_day_window.csv``) and exits 1 when a gating check fails; ``qc`` writes
``coupling_qc_counts.csv``, ``coupling_qc_totals.csv``, ``coupling_sensitivity_sets.csv`` and ``coupling_qc.png``;
``all`` runs the three.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import config  # noqa: E402
from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import coupling_qc as qc  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

META = "coupling_build_meta.json"


def _meta() -> dict:
    return json.loads((Path(cd.DATA_DIR) / META).read_text())


def _built() -> list:
    return list(_meta()["cohorts"])


def cmd_build(a) -> dict:
    meta = cd.build(tuple(a.cohorts), workers=a.workers, out_dir=cd.DATA_DIR)
    for name, c in meta.get("cohorts", {}).items():
        print(f"[build] {name}: {c.get('n_trials')} trials, {c.get('n_flies')} flies, "
              f"{c.get('n_trials_in_window')} trials / {c.get('n_flies_in_window')} flies in the day window, "
              f"{c.get('n_has_abdomen')} with abdomen")
    return meta


def part_a_reference(ev_a: pd.DataFrame, idx_a: pd.DataFrame, eye_table: pd.DataFrame) -> tuple:
    """Part A's own view of each Odor10sP trial today, for A2's stale-input rule: ``(index rows, recompute)``.

    ``ev_a, idx_a`` come from ``per_retractions._odor10sp_events()`` (the path that wrote clear_tucks.csv). The
    rows carry the eye size Part A looks up (``td.eye_scale``); ``recompute(row)`` returns Part A's clear-tuck
    onsets in s from odor onset, or None for a trial Part A does not index.
    """
    part_a = idx_a.assign(eye_px=[td.eye_scale(eye_table, d, b, f) for d, b, f in
                                  zip(idx_a["dataset"], idx_a["batch"], idx_a["fly_number"])],
                          distances_path=idx_a["distances_path"].astype(str))
    tk = ev_a[ev_a["tuck"].astype(bool)] if len(ev_a) else ev_a
    onsets = {k: np.sort((g["onset_s"] - g["odor_on_s"]).to_numpy(float)) for k, g in tk.groupby("trial_key")} \
        if len(tk) else {}
    known = set(part_a["trial_key"])

    def recompute(row):
        k = row["trial_key"]
        return onsets.get(k, np.array([])) if k in known else None

    return part_a[["trial_key", "eye_px", "odor_on_s", "fps", "distances_path"]], recompute


def run_checks() -> list[dict]:
    from per_abdomen_odor_split import _j2_index, one_trial   # J's own code, scripts only
    from per_retractions import _odor10sp_events             # Part A's own code (wrote clear_tucks.csv)
    built = _built()
    trials = cd.load_trials_all_hours(built)
    window = trials[trials["in_window"].astype(bool)]
    traces = cd.load_traces(trials["trial_key"].tolist())
    events = cd.load_events()
    data = Path(td.RESULTS_ROOT) / "_data"
    j2 = _j2_index()
    recompute = lambda r: (lambda o: None if o is None else o[1:])(one_trial(r))   # noqa: E731
    flagged = td.load_flagged_fly_exclusions(td.FLAGGED_CSV)
    if "3oct_july" in built:
        rows3 = trials[trials["cohort"] == "3oct_july"]
    else:
        rows3 = cd.cohort_index(cd.COHORTS["3oct_july"], window=cd._tuple_window(config.load_windows(cd.operative_config())[0]))[0]
    out = [qc.check_j_identity(traces, data / "abdomen_odor_raw_windows.npz", ours=window, j_index=j2,
                               recompute=recompute)]
    out += qc.check_counts(window, j2)
    ev_a, idx_a, _ = _odor10sp_events()
    part_a, recompute_a = part_a_reference(ev_a, idx_a, td.eye_scale_table())
    out += qc.check_tucks(trials, events, pd.read_csv(data / "clear_tucks.csv"),
                          pd.read_csv(data / "trial_tuck_summary.csv"), part_a_index=part_a, recompute=recompute_a)
    out += qc.check_invariants(trials, flagged)
    out.append(qc.check_tip_frame(traces))
    out.append(qc.check_bend_sign(trials))
    out += qc.check_roster(rows3, cd.ROSTER_3OCT, unusable=cd.ABDOMEN_UNUSABLE)
    off = qc.odor_duration_table(trials)
    n_off = int(off["n_off_nominal"].sum())
    top = off[off["n_off_nominal"] > 0].sort_values("n_off_nominal", ascending=False).head(8)
    out.append(qc._row("info odor_dur_s off nominal", "reported, not gated", f"{n_off} of {len(trials)} trials", True,
                       False, "; ".join(f"{r.cohort}/{r.odor}: {r.n_off_nominal}/{r.n_trials}" for r in top.itertuples())))
    out.append(window_info_row())
    return out


def window_info_row() -> dict:
    """Info row: does J2's own config window (module default) equal the operative config's day window?"""
    j2_w = cd._tuple_window(config.load_windows()[0])
    cfg_w = cd._tuple_window(config.load_windows(cd.operative_config())[0])
    return qc._row("info J2 window", "J2's config window equals the operative config's", str(j2_w == cfg_w), True,
                   False, f"J2 reads {j2_w}; operative {cfg_w}")


def cmd_check(a=None) -> None:
    # A1 runs J's one_trial, which imports fbpipe.plot_style: Arial and 300 dpi for the whole process. Restore the
    # matplotlib state so that `all` draws the QC figure exactly as `qc` alone does.
    with matplotlib.rc_context():
        res = run_checks()
    out_dir = Path(cd.DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(res)[["check", "expected", "observed", "passed", "gating", "detail"]]
    df.to_csv(out_dir / "coupling_checks.csv", index=False)
    if (out_dir / META).exists():
        qc.day_window_table(_meta()).to_csv(out_dir / "coupling_day_window.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(df.drop(columns=["detail"]).to_string(index=False))
    failed = [r for r in res if r["gating"] and not r["passed"]]
    for r in failed:
        print(f"[check] FAILED {r['check']}: {r['observed']} | {r['detail'][:400]}")
    if failed:
        raise SystemExit(1)
    print(f"[check] all {sum(r['gating'] for r in res)} gating checks passed")


def cmd_qc(a=None) -> None:
    out_dir = Path(cd.DATA_DIR)
    trials = cd.load_trials(_built())
    counts = qc.qc_counts(trials)
    counts.to_csv(out_dir / "coupling_qc_counts.csv", index=False)
    totals = qc.qc_totals(trials)
    totals.to_csv(out_dir / "coupling_qc_totals.csv", index=False)
    if (trials["cohort"] == "sensitivity").any():
        qc.set_counts(trials).to_csv(out_dir / "coupling_sensitivity_sets.csv", index=False)
    window = _meta().get("day_window")
    png = qc.plot_qc(counts, out_dir / "coupling_qc.png", totals=totals, day_window=tuple(window) if window else None)
    print(f"[qc] {qc.qc_title(counts)}\n[qc] wrote {png}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cohorts", nargs="+", default=list(cd.DEFAULT_COHORTS))
    b.add_argument("--workers", type=int, default=4)
    sub.add_parser("check")
    sub.add_parser("qc")
    al = sub.add_parser("all")
    al.add_argument("--cohorts", nargs="+", default=list(cd.DEFAULT_COHORTS))
    al.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        cmd_build(a)
    elif a.cmd == "check":
        cmd_check(a)
    elif a.cmd == "qc":
        cmd_qc(a)
    else:
        cmd_build(a)
        try:
            cmd_check(a)
        finally:                      # the QC figure is still wanted when a check fails
            cmd_qc(a)


if __name__ == "__main__":
    main()
