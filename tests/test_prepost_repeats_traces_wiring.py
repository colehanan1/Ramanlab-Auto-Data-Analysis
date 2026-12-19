"""prepost_repeats_traces runs from the pipeline: a pure command builder + cache key.

Also pins the other half of the arrangement: the one-trace-per-phase figure
(``pretest_vs_test_traces``) must LEAVE OUT the repeated-presentation cohorts,
because it keeps only the first presentation of each odor and would otherwise
draw a half-data copy of this cohort beside the full one.
"""
from pathlib import Path

import pytest
import yaml

from scripts.pipeline.run_workflows import (
    _prepost_repeats_traces_command,
    _prepost_repeats_traces_expected,
    _pretest_vs_test_traces_command,
)

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
PREDICTIONS = "/x/model_predictions.csv"
OUT = ("/home/ramanlab/Documents/cole/Results/New-Opto-Fly-Figures/"
       "Pre-vs-Post-Repeats-Traces")
COHORT = "IAA-PrePost10sP-Training-24-1"


class _Reaction:
    output_csv = PREDICTIONS


class _Settings:
    reaction_prediction = _Reaction()


def _cfg(**over):
    base = {
        "out_dir": OUT,
        "cohorts": [COHORT],
        "pretest_wide_csv": "/x/pre.parquet",
        "testing_wide_csv": "/x/post.parquet",
    }
    base.update(over)
    return {"prepost_repeats_traces": base}


def _cmd(cfg, **kw):
    return _prepost_repeats_traces_command(
        cfg, _Settings(), python_exec="python3", **kw
    )


def test_absent_or_disabled_block_builds_nothing():
    assert _cmd({}) is None
    assert _cmd(_cfg(enabled=False)) is None
    assert _cmd(_cfg(out_dir="")) is None
    assert _cmd(_cfg(pretest_wide_csv="")) is None


def test_no_cohorts_builds_nothing():
    """Without cohorts it would draw every pre/post fly, most with one
    presentation per phase — three empty colours per row."""
    assert _cmd(_cfg(cohorts=[])) is None


def test_command_targets_the_script_with_every_input():
    cmd = _cmd(_cfg(), config_path=Path("/x/config_new.yaml"))
    assert cmd[1].endswith("scripts/analysis/prepost_repeats_traces.py")
    assert cmd[cmd.index("--out-dir") + 1] == OUT
    assert cmd[cmd.index("--pretest-wide-csv") + 1] == "/x/pre.parquet"
    assert cmd[cmd.index("--testing-wide-csv") + 1] == "/x/post.parquet"
    assert cmd[cmd.index("--predictions-csv") + 1] == PREDICTIONS
    assert cmd[cmd.index("--config") + 1] == "/x/config_new.yaml"
    assert cmd[cmd.index("--cohorts") + 1] == COHORT


def test_presentation_count_and_fallbacks_are_forwarded():
    cmd = _cmd(_cfg(n_presentations=2, fps_default=40.0, odor_on_s=30.0,
                    odor_off_s=40.0))
    assert cmd[cmd.index("--n-presentations") + 1] == "2"
    assert cmd[cmd.index("--fps-default") + 1] == "40.0"
    assert cmd[cmd.index("--odor-off-s") + 1] == "40.0"


def test_cache_key_tracks_the_tables_command_and_code():
    a = _prepost_repeats_traces_expected(_cfg(), _Settings())
    b = _prepost_repeats_traces_expected(_cfg(odor_on_s=5.0), _Settings())
    assert a["command"] != b["command"]
    assert a["code_digest"] and a["code_digest"] == b["code_digest"]
    for key in ("pretest_mtime", "testing_mtime", "predictions_mtime"):
        assert key in a
    assert _prepost_repeats_traces_expected({}, _Settings())["command"] == ""


# ── the first-presentation-only figure must skip this cohort ───────────────


def test_pretest_vs_test_traces_excludes_the_repeat_cohorts():
    cfg = {
        "pretest_vs_test_traces": {
            "out_dir": "/x/out",
            "pretest_wide_csv": "/x/pre.parquet",
            "testing_wide_csv": "/x/post.parquet",
            "exclude_cohorts": [COHORT],
        }
    }
    cmd = _pretest_vs_test_traces_command(cfg, _Settings(), python_exec="python3")
    assert cmd[cmd.index("--exclude-cohorts") + 1] == COHORT


def test_config_declares_both_halves():
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    cfg = yaml.safe_load(CONFIG.read_text())["analysis"]
    block = cfg["prepost_repeats_traces"]
    assert block["out_dir"] == OUT
    assert COHORT in block["cohorts"]
    assert _prepost_repeats_traces_command(
        cfg, _Settings(), python_exec="python3") is not None
    # The same cohort, and only it, is kept out of the first-presentation figure.
    assert COHORT in cfg["pretest_vs_test_traces"]["exclude_cohorts"]
    assert COHORT in cfg["prepost_repeats"]["datasets"]


def test_config_draws_the_30s_training_cohort():
    """IAA-PrePost10sTrain30sP (2026-12-15) shows every odor twice per panel,
    so its per-fly traces are drawn here too (user 2026-12-16)."""
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    block = yaml.safe_load(CONFIG.read_text())["analysis"]["prepost_repeats_traces"]
    assert "IAA-PrePost10sTrain30sP-Training-24-1" in block["cohorts"]
