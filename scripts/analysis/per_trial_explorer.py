#!/usr/bin/env python3
"""Clickable trial explorer (spec section 16). Hand-run.

    PY="env PYTHONPATH=src /home/ramanlab/anaconda3/envs/yolo-env/bin/python3"
    $PY scripts/analysis/per_trial_explorer.py serve [--port 8790] [--cohorts odor10sp sensitivity]
    scripts/analysis/run_heavy.sh --detach --name explorer_check $PY scripts/analysis/per_trial_explorer.py check

``serve`` opens the guarded local app (127.0.0.1 only; port 8777 belongs to the tuck-review GUI).
``check`` writes explorer_coverage.csv and explorer_video_rates.csv (video coverage per cohort and phase,
container frame rates per batch).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from per_analysis import coupling_data, trial_explorer as te  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    cohorts = list(coupling_data.COHORTS)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the explorer")
    s.add_argument("--port", type=int, default=te.DEFAULT_PORT)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--cohorts", nargs="+", choices=cohorts, default=None)
    s.add_argument("--notes", type=Path, default=te.NOTES_CSV)
    s.add_argument("--motifs", type=Path, default=te.MOTIFS_PATH,
                   help="P's P_runs.parquet (read-only); overlay is off, and says so, when the file is missing")
    s.add_argument("--motif-names", type=Path, default=te.MOTIF_NAMES_PATH, help="P's P_motifs.csv (motif id -> name)")
    c = sub.add_parser("check", help="write the video coverage and frame-rate tables")
    c.add_argument("--cohorts", nargs="+", choices=cohorts, default=None)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--out-dir", type=Path, default=te.OUT_DIR)
    return p


def _serve(a) -> None:
    data = te.ExplorerData.load(a.cohorts, motifs_path=a.motifs, motif_names_path=a.motif_names)
    srv = te.make_explorer_server(data, port=a.port, host=a.host, notes_path=a.notes)
    port = srv.server_address[1]
    cohorts = ", ".join(sorted(data.trials["cohort"].unique()))
    print(f"[explorer] {len(data.trials)} trials, {data.trials['fly_id'].nunique()} flies ({cohorts}): "
          f"open http://{a.host}:{port}/  (notes -> {a.notes})", flush=True)
    print(f"[explorer] {data.motif_status}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[explorer] stopped", flush=True)
    finally:
        srv.server_close()


def _check(a) -> None:
    trials = coupling_data.load_trials(a.cohorts)
    cov, rates = te.coverage_tables(trials, workers=a.workers)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cov.to_csv(a.out_dir / "explorer_coverage.csv", index=False)
    rates.to_csv(a.out_dir / "explorer_video_rates.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(cov.to_string(index=False))
        print(rates.to_string(index=False))


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    {"serve": _serve, "check": _check}[a.cmd](a)


if __name__ == "__main__":
    main()
