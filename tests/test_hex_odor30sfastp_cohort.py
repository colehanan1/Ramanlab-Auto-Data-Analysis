"""The hexanol fast-ITI control cohort is a live, unfrozen pipeline dataset.

Hex-Odor30sFastP-Control-24-0.1 (PiCode config_v2_H_ctrl30sP.yaml via
hex_ctrl30_next.py / ~/run_hex_ctrl30.sh), first batches 2026-12-21
(december_21_batch_1_rig_2 on Pi 1, _rig_3 on Pi 3). Control arm only -- the
protocol has no trained version, so conditioning is odor-only with no light.

Structurally it is the twin of 3Oct-Odor30sP-Control-24-0.1 (train 6 x 30 s,
then a 9-trial post-test panel of the trained odor + 6 vials + a paraffin
click, trained odor first AND last, then a light probe), so it is registered
in the same places. It differs in the trained odor, a 60 s training ITI
(120 s odor-off -> odor-on, against 240 s) and a 480 s train->test rest
(against 1440 s), which is why it must never pool with it.

config/ is gitignored, so this test is the only versioned record.
"""
from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"
COHORT = "Hex-Odor30sFastP-Control-24-0.1"
TWIN = "3Oct-Odor30sP-Control-24-0.1"


@pytest.fixture
def cfg():
    if not CONFIG.exists():
        pytest.skip("config/ is gitignored")
    return yaml.safe_load(CONFIG.read_text())


def test_cohort_is_a_pipeline_dataset(cfg):
    """Nothing is read at all unless the dataset is listed."""
    assert COHORT in cfg["datasets"]


def test_cohort_is_not_frozen(cfg):
    freeze = ((cfg.get("dataset_overrides") or {}).get(COHORT) or {}).get("freeze") or {}
    assert not freeze.get("data")
    assert not freeze.get("figures")


def test_flies_born_in_december_survive_the_cohort_freeze_window(cfg):
    """Born 2026-12-15, so rule 1b would retire them but 1c keeps them.

    The retired window is exactly [freeze_folders_born_on_or_after,
    keep_folders_born_on_or_after); move 1c forward past December and these
    two batches vanish from every figure while staying in the wide CSV.
    """
    assert str(cfg["keep_folders_born_on_or_after"]) <= "2026-12-15"


def test_control_arm_gets_the_per_rasters_and_training_auc(cfg):
    """cohort_figures.datasets is the CONTROL list: odor-only conditioning.

    training_auc_vs_control_response needs exactly that premise, so a trained
    arm here would draw a figure whose premise does not hold.
    """
    assert COHORT in (cfg["analysis"]["cohort_figures"].get("datasets") or [])


def test_cohort_is_not_a_trained_raster_dataset(cfg):
    """There is no trained arm -- hex_ctrl30_next.py pins --control."""
    block = cfg["analysis"]["cohort_figures"]
    assert COHORT not in (block.get("trained_raster_datasets") or [])


def test_cohort_has_its_own_pipeline_figures_folder(cfg):
    """One linked folder per protocol, as the Odor30sP families each have."""
    links = cfg["analysis"]["dataset_figure_links"]
    mine = [e for e in links if COHORT in (e.get("names") or [])]
    assert mine, f"{COHORT} has no dataset_figure_links entry"
    assert "Hex-Odor30sFastP" in str(mine[0]["out_dir"])


def test_cohort_never_pools_with_the_3oct_twin(cfg):
    """Same shape, different odor and different timing -- separate datasets."""
    datasets = cfg["datasets"]
    assert COHORT in datasets and TWIN in datasets
    assert COHORT != TWIN
    for entry in cfg["analysis"]["dataset_figure_links"]:
        names = entry.get("names") or []
        assert not (COHORT in names and TWIN in names), entry["out_dir"]
