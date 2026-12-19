"""The hexanol pre/post cohort is wired into all five pre-vs-post figure sets.

Hex-PrePost10sTrain10sP-Training-24-0.1 (PiCode config_v2_H_prepost10train.yaml,
first batches 2026-12-16) runs the same 16-trial pre/post panels as
IAA-PrePost10sP with a 10 s hexanol training odor. The user asked
(2026-12-16) for every pre-vs-post figure set to cover it:

  Pre-vs-Post-Sensitivity          analysis.pretest_vs_test
  Pre-vs-Post-Sensitivity-Odor-Plus-5s  analysis.pretest_vs_test_plus_after
  Pre-vs-Post-PER-Traces           analysis.pretest_vs_test_traces
  Pre-vs-Post-Repeats              analysis.prepost_repeats
  Pre-vs-Post-Repeats-Traces       analysis.prepost_repeats_traces

The first three carry no cohort list — they draw every cohort with paired
pre/post trials — so for those the cohort must simply stay OUT of every
exclude_cohorts list. The last two are opt-in and name their cohorts.
"""
from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
COHORT = "Hex-PrePost10sTrain10sP-Training-24-0.1"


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
    """Both panels show every odor twice, so the 4-presentation figures apply."""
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
