"""The benzaldehyde pre1/post2 cohort is wired into all five pre-vs-post figure sets.

Benz-Pre1Post2Train10sP-Training-24-0.1 (PiCode config_v2_B_pre1post2.yaml,
first batches 2026-12-18) shows every odor ONCE in the pre-test and TWICE in
the post-test, trained odor first in both panels, with a 10 s benzaldehyde
training odor. The user asked (2026-12-18) for the dataset to go into every
folder it belongs in:

  Pre-vs-Post-Sensitivity               analysis.pretest_vs_test
  Pre-vs-Post-Sensitivity-Odor-Plus-5s  analysis.pretest_vs_test_plus_after
  Pre-vs-Post-PER-Traces                analysis.pretest_vs_test_traces
  Pre-vs-Post-Repeats                   analysis.prepost_repeats
  Pre-vs-Post-Repeats-Traces            analysis.prepost_repeats_traces

The first three carry no cohort list — they draw every cohort with paired
pre/post trials, keeping the FIRST presentation of each phase, which on this
protocol is exactly pre-1 vs post-1 — so the cohort must stay OUT of every
exclude_cohorts list. The last two are opt-in, name their cohorts, AND need
this cohort's asymmetric counts in `presentations:` (see
tests/test_prepost_asymmetric_wiring.py); without them every fly-odor pair
fails the completeness filter and the figures render at n=0.

Sibling of tests/test_hex_prepost10_cohort_figures.py, which pins the same
five sets for the 2+2 hexanol cohort.
"""
from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
COHORT = "Benz-Pre1Post2Train10sP-Training-24-0.1"


def _cfg():
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    return yaml.safe_load(CONFIG.read_text())


def test_cohort_is_a_pipeline_dataset():
    """Nothing is read at all unless the dataset is listed."""
    assert COHORT in _cfg()["datasets"]


def test_cohort_is_not_frozen():
    override = (_cfg().get("dataset_overrides") or {}).get(COHORT) or {}
    freeze = override.get("freeze") or {}
    assert not freeze.get("data") and not freeze.get("figures")


def test_cohort_is_not_marked_testing_only():
    """It has a real pre-test panel; a trial_type_override would erase it."""
    override = (_cfg().get("dataset_overrides") or {}).get(COHORT) or {}
    assert not override.get("trial_type_override")


@pytest.mark.parametrize("step", ["pretest_vs_test", "pretest_vs_test_traces",
                                  "pretest_vs_test_plus_after"])
def test_cohort_is_not_excluded_from_the_all_cohort_steps(step):
    """These three draw every paired cohort; an exclusion is the only way out.

    pretest_vs_test_plus_after falls back to pretest_vs_test's list when it
    carries none of its own (run_workflows._pretest_vs_test_plus_after_commands),
    so both have to stay clear of the cohort.
    """
    analysis = _cfg()["analysis"]
    block = analysis[step]
    excluded = list(block.get("exclude_cohorts") or [])
    if step == "pretest_vs_test_plus_after" and not excluded:
        excluded = list(analysis["pretest_vs_test"].get("exclude_cohorts") or [])
    assert COHORT not in excluded


def test_cohort_is_drawn_by_prepost_repeats():
    assert COHORT in _cfg()["analysis"]["prepost_repeats"]["datasets"]


def test_cohort_is_drawn_by_prepost_repeats_traces():
    assert COHORT in _cfg()["analysis"]["prepost_repeats_traces"]["cohorts"]


def test_the_five_figure_sets_land_where_the_user_named_them():
    analysis = _cfg()["analysis"]
    tails = {
        "pretest_vs_test": "Pre-vs-Post-Sensitivity",
        "pretest_vs_test_plus_after": "Pre-vs-Post-Sensitivity-Odor-Plus-5s",
        "pretest_vs_test_traces": "Pre-vs-Post-PER-Traces",
        "prepost_repeats": "Pre-vs-Post-Repeats",
        "prepost_repeats_traces": "Pre-vs-Post-Repeats-Traces",
    }
    for step, tail in tails.items():
        assert Path(analysis[step]["out_dir"]).name == tail, step


def test_the_cohort_folder_name_matches_the_rig_push_target():
    """The rigs push to flys_New/<this name>/; a rename orphans the data.

    ~/run_benz_pre1post2.sh resolves the push target from the cohort key in
    PiCode/config_v2_B_pre1post2.yaml, so this string is the contract between
    the rigs and the pipeline.
    """
    cfg = _cfg()
    # roots:/sources:/main_directories: are auto-expanded from `datasets:`
    # against dataset_bases at config load time, so the name is the whole link.
    assert Path(cfg["dataset_bases"]["data"]).name == "flys_New"
    assert COHORT in cfg["datasets"]
