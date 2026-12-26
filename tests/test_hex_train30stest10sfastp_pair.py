"""The hexanol fast-ITI TRAINED/CONTROL pair is a live pipeline dataset pair.

Hex-Train30sTest10sFastP-{Training,Control}-24-0.1, first batches 2026-12-21
(december_21_batch_2_rig_2 = TRAINING on Pi 1, _rig_3 = CONTROL on Pi 3). Same
PiCode protocol file as Hex-Odor30sFastP (config_v2_H_ctrl30sP.yaml), reached
through hex_ctrl30_next.py --arm, which stopped being control-only the same
day; the cohort key changed with the post-test odor length, so the two cohorts
are separate datasets.

Shape: train 6 x 30 s hexanol on a 60 s ITI (120 s odor-off -> odor-on), light
SOLID t=5->30 inside the odor on the TRAINING arm only; 480 s rest; then a
back-to-back 9-trial post-test panel of 10 s odors -- hexanol first AND last,
the 6 other vials and a paraffin click shuffled between -- then a 30/25/30
light probe as testing_10_LightOnly, which BOTH arms fire.

The two arms are byte-identical apart from the conditioning light, which is the
whole point: they are meant to be read side by side.

config/ is gitignored, so this test is the only versioned record.
"""
from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
TRAINED = "Hex-Train30sTest10sFastP-Training-24-0.1"
CONTROL = "Hex-Train30sTest10sFastP-Control-24-0.1"
# This morning's runs of the same protocol file, 30 s post-test odors.
SIBLING = "Hex-Odor30sFastP-Control-24-0.1"


@pytest.fixture
def cfg():
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    return yaml.safe_load(CONFIG.read_text())


@pytest.fixture
def cohort(cfg):
    return cfg["analysis"]["cohort_figures"]


def test_both_arms_are_pipeline_datasets(cfg):
    """Nothing is read at all unless the dataset is listed."""
    assert TRAINED in cfg["datasets"]
    assert CONTROL in cfg["datasets"]


@pytest.mark.parametrize("name", [TRAINED, CONTROL])
def test_neither_arm_is_frozen(cfg, name):
    freeze = ((cfg.get("dataset_overrides") or {}).get(name) or {}).get("freeze") or {}
    assert not freeze.get("data")
    assert not freeze.get("figures")


def test_flies_born_in_december_survive_the_freeze_window(cfg):
    """Born 2026-12-15, so rule 1b would retire them but 1c keeps them.

    The retired window is exactly [freeze_folders_born_on_or_after,
    keep_folders_born_on_or_after); move 1c past December and both batches
    vanish from every figure while staying in the wide CSV.
    """
    assert str(cfg["keep_folders_born_on_or_after"]) <= "2026-12-15"


def test_the_control_arm_gets_the_per_rasters_and_training_auc(cohort):
    """cohort_figures.datasets is the CONTROL list: odor-only conditioning."""
    assert CONTROL in (cohort.get("datasets") or [])


def test_the_trained_arm_is_a_trained_raster_dataset(cohort):
    """Its conditioning odor IS paired with light, so it belongs here.

    Putting it in cohort_figures.datasets instead would caption its figures as
    odor presented with nothing paired to it.
    """
    assert TRAINED in (cohort.get("trained_raster_datasets") or [])


def test_the_two_arms_are_not_swapped(cohort):
    """The arm lists are what every caption keys on -- a swap is invisible."""
    assert TRAINED not in (cohort.get("datasets") or [])
    assert CONTROL not in (cohort.get("trained_raster_datasets") or [])


def test_the_pair_shares_one_pipeline_figures_folder(cfg):
    """One linked folder per protocol, as each Odor30sP family has."""
    links = cfg["analysis"]["dataset_figure_links"]
    mine = [e for e in links if TRAINED in (e.get("names") or [])]
    assert mine, f"{TRAINED} has no dataset_figure_links entry"
    assert len(mine) == 1, "the arm is linked into two folders"
    assert CONTROL in mine[0]["names"], "the arms must share one folder"
    assert "Hex-Train30sTest10sFastP" in str(mine[0]["out_dir"])


@pytest.mark.parametrize("name", [TRAINED, CONTROL])
def test_the_pair_never_pools_with_this_mornings_30s_cohort(cfg, name):
    """Same protocol file and same rigs, but a 30 s vs 10 s post-test odor.

    Pooling them would average a 90 s test clip against a 70 s one.
    """
    assert name != SIBLING
    for entry in cfg["analysis"]["dataset_figure_links"]:
        names = entry.get("names") or []
        assert not (name in names and SIBLING in names), entry["out_dir"]


def test_the_pair_draws_the_full_trial_graded_rasters(cohort):
    """Its post-test odor is 10 s, which is what the 30+40 window is for.

    Both arms of every other 10 s post-test protocol are in this set; a 30 s
    protocol (3Oct-Odor30sP) is not, because 30+40 would cut its odor short.
    """
    full = cohort["graded_full_trial"]
    assert CONTROL in (full.get("datasets") or [])
    assert TRAINED in (full.get("trained_datasets") or [])
    assert (full["pre_s"], full["post_s"]) == (30, 40)
