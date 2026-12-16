"""reactions.predict reads the wide table's Parquet sibling and hands the scorer Parquet.

Before 2026-12-15 the step parsed the 1.4 GB wide CSV and wrote a ~1.1 GB temp
CSV for flybehavior-response to re-parse: ~7 of its ~7.5 minutes, the model
itself ~15 s. The Parquet sibling is the CSV's own frame (build_wide_csv writes
``pd.read_csv(csv).to_parquet``), so it is used only when it is not older than
the CSV -- the rule ``run_workflows._read_wide_for_cache`` already follows.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fbpipe.steps import predict_reactions as pr  # noqa: E402
from fbpipe.utils.tables import read_csv_prefer_fresh_parquet  # noqa: E402


def _rows(tag: str) -> pd.DataFrame:
    return pd.DataFrame({
        "dataset": ["D", "D"], "fly": ["f", "f"], "fly_number": [1, 2],
        "trial_label": ["testing_1", "testing_1"], "trial_type": ["testing", "testing"],
        "tag": [tag, tag], "dir_val_0": [0.5, 1.5],
    })


def _pair(tmp_path, *, parquet_newer: bool) -> Path:
    csv = tmp_path / "wide.csv"
    _rows("csv").to_csv(csv, index=False)
    _rows("parquet").to_parquet(csv.with_suffix(".parquet"), index=False)
    old, new = 1_700_000_000, 1_700_000_100
    os.utime(csv, (new, old if parquet_newer else new))
    os.utime(csv.with_suffix(".parquet"), (new, new if parquet_newer else old))
    return csv


# --- the reader ------------------------------------------------------------------

def test_fresh_parquet_sibling_is_read_instead_of_the_csv(tmp_path):
    assert set(read_csv_prefer_fresh_parquet(_pair(tmp_path, parquet_newer=True))["tag"]) == {"parquet"}


def test_older_parquet_sibling_is_ignored(tmp_path):
    assert set(read_csv_prefer_fresh_parquet(_pair(tmp_path, parquet_newer=False))["tag"]) == {"csv"}


def test_no_sibling_reads_the_csv(tmp_path):
    csv = tmp_path / "wide.csv"
    _rows("csv").to_csv(csv, index=False)
    assert set(read_csv_prefer_fresh_parquet(csv)["tag"]) == {"csv"}


def test_unreadable_sibling_falls_back_to_the_csv(tmp_path):
    csv = _pair(tmp_path, parquet_newer=True)
    csv.with_suffix(".parquet").write_bytes(b"not parquet")
    os.utime(csv.with_suffix(".parquet"), (1_700_000_200, 1_700_000_200))
    assert set(read_csv_prefer_fresh_parquet(csv)["tag"]) == {"csv"}


def test_a_parquet_path_is_read_as_parquet(tmp_path):
    p = tmp_path / "x.parquet"
    _rows("parquet").to_parquet(p, index=False)
    assert set(read_csv_prefer_fresh_parquet(p)["tag"]) == {"parquet"}


# --- the step --------------------------------------------------------------------

def _cfg(tmp_path, data_csv: Path, flagged: str = "") -> SimpleNamespace:
    model = tmp_path / "model.json"
    model.write_text("{}")
    return SimpleNamespace(
        reaction_prediction=SimpleNamespace(
            data_csv=str(data_csv), model_path=str(model),
            output_csv=str(tmp_path / "out" / "model_predictions.csv"),
            extra_data_csvs=[], trial_types=["testing"], model_type="ordinal",
            binary_threshold=2, threshold=None,
        ),
        include_frozen=False, non_reactive_span_px=5.0, flagged_flies_csv=flagged,
    )


def _fake_scorer(captured: dict):
    def run(cmd, check, env):
        data = Path(cmd[cmd.index("--data-csv") + 1])
        captured["path"] = data
        df = pd.read_parquet(data) if data.suffix == ".parquet" else pd.read_csv(data)
        captured["df"] = df
        out = Path(cmd[cmd.index("--output-csv") + 1])
        df[["dataset", "fly", "fly_number", "trial_label"]].assign(prediction=0, score=0).to_csv(out, index=False)
    return run


def _flag_fly2(tmp_path) -> str:
    flagged = tmp_path / "flagged.csv"
    pd.DataFrame({"dataset": ["D"], "fly": ["f"], "fly_number": [2], "FLY-State": [0]}).to_csv(flagged, index=False)
    return str(flagged)


def test_step_hands_the_scorer_parquet_with_the_filtered_rows(tmp_path, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(pr.subprocess, "run", _fake_scorer(captured))
    csv = _pair(tmp_path, parquet_newer=True)
    pr.main(_cfg(tmp_path, csv, _flag_fly2(tmp_path)))

    assert captured["path"].suffix == ".parquet"
    assert list(captured["df"]["fly_number"]) == [1]          # fly 2 flagged out
    assert set(captured["df"]["tag"]) == {"parquet"}          # read the fresh sibling
    assert not captured["path"].exists()                      # temp removed afterwards
    assert (tmp_path / "out" / "model_predictions.csv").is_file()


def test_step_falls_back_to_a_csv_hand_off_when_parquet_cannot_hold_the_frame(tmp_path, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(pr.subprocess, "run", _fake_scorer(captured))

    def boom(self, *a, **k):
        raise TypeError("mixed object column")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    csv = tmp_path / "wide.csv"
    _rows("csv").to_csv(csv, index=False)
    pr.main(_cfg(tmp_path, csv, _flag_fly2(tmp_path)))

    assert captured["path"].suffix == ".csv"
    assert list(captured["df"]["fly_number"]) == [1]
