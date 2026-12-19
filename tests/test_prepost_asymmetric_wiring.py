"""The config's per-cohort `presentations:` map reaches both Repeats commands.

A cohort whose pre- and post-test panels differ in length (Benz-Pre1Post2*,
1 pre rep / 2 post reps) needs its counts passed through; without the flag both
steps fall back to 2+2 and render the cohort at n=0. The flag has to land in
the command AND in the cache key, or a changed map would be skipped as cached.
"""
from pathlib import Path

import pytest
import yaml

from scripts.pipeline.run_workflows import (
    _prepost_repeats_command,
    _prepost_repeats_expected,
    _prepost_repeats_traces_command,
)

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
BENZ = "Benz-Pre1Post2Train10sP-Training-24-0.1"
IAA = "IAA-PrePost10sP-Training-24-1"
PREDICTIONS = "/x/model_predictions.csv"


class _Reaction:
    output_csv = PREDICTIONS
    python = ""


class _Settings:
    reaction_prediction = _Reaction()
    flagged_flies_csv = "/x/flagged.csv"


def _bars_cfg(**over):
    base = {"out_dir": "/out/Pre-vs-Post-Repeats", "datasets": [IAA, BENZ]}
    base.update(over)
    return {"prepost_repeats": base}


def _traces_cfg(**over):
    base = {"out_dir": "/out/Pre-vs-Post-Repeats-Traces", "cohorts": [IAA, BENZ],
            "pretest_wide_csv": "/x/pre.parquet", "testing_wide_csv": "/x/post.parquet"}
    base.update(over)
    return {"prepost_repeats_traces": base}


def _flag_values(cmd):
    """Everything after --presentations up to the next flag."""
    if cmd is None or "--presentations" not in cmd:
        return None
    out = []
    for token in cmd[cmd.index("--presentations") + 1:]:
        if token.startswith("--"):
            break
        out.append(token)
    return out


# ── the bars command ───────────────────────────────────────────────────────
def test_no_presentations_map_leaves_the_flag_off():
    """The three 2+2 cohorts must keep byte-identical commands."""
    assert _flag_values(_prepost_repeats_command(_bars_cfg(), _Settings(),
                                                 python_exec="python3")) is None


def test_the_map_becomes_one_dataset_equals_pre_comma_post_token():
    cmd = _prepost_repeats_command(
        _bars_cfg(presentations={BENZ: {"pre": 1, "post": 2}}),
        _Settings(), python_exec="python3")
    assert _flag_values(cmd) == [f"{BENZ}=1,2"]


def test_a_two_item_list_form_is_accepted_too():
    cmd = _prepost_repeats_command(_bars_cfg(presentations={BENZ: [1, 2]}),
                                   _Settings(), python_exec="python3")
    assert _flag_values(cmd) == [f"{BENZ}=1,2"]


def test_the_map_is_part_of_the_cache_key():
    """Otherwise a corrected map is skipped as 'cached' and never redrawn."""
    plain = _prepost_repeats_expected(_bars_cfg(), _Settings())
    mapped = _prepost_repeats_expected(_bars_cfg(presentations={BENZ: [1, 2]}),
                                       _Settings())
    assert plain != mapped


def test_a_cohort_not_in_datasets_is_refused_in_the_map():
    """A typo there would silently do nothing; fail loudly instead."""
    with pytest.raises(ValueError, match="not in prepost_repeats.datasets"):
        _prepost_repeats_command(_bars_cfg(presentations={"Nope-24-1": [1, 2]}),
                                 _Settings(), python_exec="python3")


# ── the traces command ─────────────────────────────────────────────────────
def test_the_traces_command_carries_the_same_map():
    cmd = _prepost_repeats_traces_command(
        _traces_cfg(presentations={BENZ: {"pre": 1, "post": 2}}),
        _Settings(), python_exec="python3", config_path=None)
    assert _flag_values(cmd) == [f"{BENZ}=1,2"]


def test_the_traces_command_omits_the_flag_without_a_map():
    cmd = _prepost_repeats_traces_command(_traces_cfg(), _Settings(),
                                          python_exec="python3", config_path=None)
    assert _flag_values(cmd) is None


# ── the live config ────────────────────────────────────────────────────────
def _live():
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    return yaml.safe_load(CONFIG.read_text())["analysis"]


@pytest.mark.parametrize("step", ["prepost_repeats", "prepost_repeats_traces"])
def test_the_live_config_gives_benz_one_pre_and_two_post(step):
    pres = (_live()[step].get("presentations") or {})
    assert BENZ in pres, f"{step}.presentations must set the Benz panel's counts"
    got = pres[BENZ]
    pair = (got["pre"], got["post"]) if isinstance(got, dict) else tuple(got)
    assert pair == (1, 2)


@pytest.mark.parametrize("step", ["prepost_repeats", "prepost_repeats_traces"])
def test_the_live_config_leaves_the_symmetric_cohorts_alone(step):
    """IAA and hexanol are 2+2; an entry for them would be noise at best."""
    pres = (_live()[step].get("presentations") or {})
    assert not [k for k in pres if k.startswith(("IAA-", "Hex-"))]
