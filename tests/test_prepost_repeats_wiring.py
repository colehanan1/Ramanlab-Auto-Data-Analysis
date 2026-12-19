"""prepost_repeats runs from the pipeline: a pure command builder + cache key."""
from pathlib import Path

import pytest
import yaml

from scripts.pipeline.run_workflows import _prepost_repeats_command, _prepost_repeats_expected

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
PREDICTIONS = "/x/model_predictions.csv"
OUT = "/home/ramanlab/Documents/cole/Results/New-Opto-Fly-Figures/Pre-vs-Post-Repeats"


class _Reaction:
    output_csv = PREDICTIONS
    python = ""


class _Settings:
    reaction_prediction = _Reaction()
    flagged_flies_csv = "/x/flagged.csv"


def _cfg(**over):
    base = {"out_dir": OUT, "datasets": ["IAA-PrePost10sP-Training-24-1"]}
    base.update(over)
    return {"prepost_repeats": base}


def _cmd(cfg):
    return _prepost_repeats_command(cfg, _Settings(), python_exec="python3")


def test_absent_or_disabled_block_builds_nothing():
    assert _cmd({}) is None
    assert _cmd(_cfg(enabled=False)) is None
    assert _cmd(_cfg(out_dir="")) is None


def test_command_targets_the_script_with_every_input():
    cmd = _cmd(_cfg(binary_threshold=2))
    assert cmd[1].endswith("scripts/analysis/prepost_repeats_comparison.py")
    assert cmd[cmd.index("--predictions-csv") + 1] == PREDICTIONS
    assert cmd[cmd.index("--out-root") + 1] == OUT
    i = cmd.index("--datasets")
    assert cmd[i + 1] == "IAA-PrePost10sP-Training-24-1"
    assert cmd[cmd.index("--binary-threshold") + 1] == "2"
    assert cmd[cmd.index("--flagged-flies-csv") + 1] == "/x/flagged.csv"


def test_no_datasets_builds_nothing():
    """Every dataset would include single-presentation cohorts: refuse."""
    assert _cmd(_cfg(datasets=[])) is None


def test_cache_key_tracks_command_and_script():
    a = _prepost_repeats_expected(_cfg(), _Settings())
    b = _prepost_repeats_expected(_cfg(binary_threshold=3), _Settings())
    assert a["command"] != b["command"]
    assert "predictions_mtime" in a and "script_mtime" in a
    assert _prepost_repeats_expected({}, _Settings())["command"] == ""


def test_config_declares_the_step():
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    cfg = yaml.safe_load(CONFIG.read_text())["analysis"]
    block = cfg["prepost_repeats"]
    assert block["out_dir"].startswith("/home/ramanlab/Documents/cole/Results/New-Opto-Fly-Figures/")
    assert "IAA-PrePost10sP-Training-24-1" in block["datasets"]
    assert _prepost_repeats_command(cfg, _Settings(), python_exec="python3") is not None


def test_config_draws_the_30s_training_cohort():
    """IAA-PrePost10sTrain30sP (2026-12-15) shows every odor twice per panel,
    like IAA-PrePost10sP, so it is drawn here too (user 2026-12-16)."""
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    block = yaml.safe_load(CONFIG.read_text())["analysis"]["prepost_repeats"]
    assert "IAA-PrePost10sTrain30sP-Training-24-1" in block["datasets"]
