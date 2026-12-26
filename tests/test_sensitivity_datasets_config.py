"""config_new.yaml: the sensitivity cohorts are the only live datasets.

The no-light (``--control``) pre-test runs land in ``*-Sensitivity-*`` folders.
Everything else is finished for now and must be frozen for both data and
figures, so a pipeline run touches only the new cohorts.

config/ is gitignored, so this pins the operative file on disk — the half of
the change that can never be committed.
"""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config_new.yaml"

# Managed by auto-freeze (2026-10-12): no data/figures flag, so they rebuild
# only when something new lands in them. They were the explicitly thawed pair
# (2026-09-01, swapped with the 3Oct-24-0.1 pair). The value is the folder
# retirements each carries, which must survive -- ``None`` means none of its
# own: the global cutoffs at the top of config_new.yaml are its only folder
# rules, which is not the same thing as having lost them.
AUTOMATIC = {
    "Hex-Control-24-0.1": ["august_25_batch_1_rig_2", "august_25_batch_1_rig_3"],
    "Hex-Training-24-0.1": None,
}

SENSITIVITY = [
    "Hex-Sensitivity-24-0.1",
    "IAA-Sensitivity-24-1",
    # EB-Sensitivity-24-1 and IAA-Sensitivity-36-1 were registered here and in
    # config_new.yaml before their data existed. Neither has a folder under
    # flys_New or the secured mirror, and neither contributes a row to the wide
    # CSV, so every run crashed dataset_mean_traces_tvc.py ("No usable
    # post-training traces"). Deregistered 2026-10-12; re-add both here and in
    # the config's `datasets:` + figure lists once the recordings land.
    "3Oct-Sensitivity-24-0.1",
    # 1 h starved, 3-Octanol @ 0.1%.
    "3Oct-Sensitivity-1-0.1",
    # 1 h starved, Hexanol @ 0.1% (PiCode config_v2_H.yaml). Added 2026-11-02;
    # first batch november_01_batch_1_rig_3.
    "Hex-Sensitivity-1-0.1",
    # 40 h starved, IAA @ 1%. Added 2026-09-30.
    "IAA-Sensitivity-40-1",
    # The IAA starvation series (1-30 h), IAA @ 1%. Listed in `datasets:` from
    # early October but in none of the figure lists until 2026-10-10, so they
    # were analysed and never drawn.
    "IAA-Sensitivity-1-1",
    "IAA-Sensitivity-6-1",
    "IAA-Sensitivity-12-1",
    "IAA-Sensitivity-18-1",
    "IAA-Sensitivity-30-1",
    # Paraffin oil (master valve only, always 100 %), 1 h starved: the no-odor
    # exposure control. Registered 2026-11-04; moved here from OTHER_LIVE with
    # its first batch (november_05_batch_1).
    "Paraffin-Sensitivity-1-100",
]

# Live cohorts that are NOT sensitivity cohorts, so they carry no obligation
# to appear in the sensitivity figure lists below.
OTHER_LIVE = [
    # Hex test (PiCode/config_v2_hextest_L.yaml), 32 h starved, trained on
    # hexanol 1% with light. Added 2026-10-01.
    "Hex-HexTest-Training-32-1",
    # Same hex test at 24 h and 33 h starved.
    "Hex-HexTest-Training-24-1",
    "Hex-HexTest-Training-33-1",
    # IAA odor-pair protocol (config_v2_pairfirst_A / pairsecond_A), odor only.
    # Added 2026-11-13.
    "IAA-PairFirst-Control-1-1",
    "IAA-PairSecond-Control-1-1",
    # The 2026-11-12 no-fly end-to-end test of the same protocol.
    "IAA-PairFirstTest-Control-1-1",
    "IAA-PairSecondTest-Control-1-1",
    # NEW 10 s IAA protocol (cohort Odor10sP, PiCode config_v2_A_10s.yaml via
    # iaa_10s_next.py): light t=3, paraffin click, 10/15/10 probe as
    # testing_10_LightOnly. First batches landed 2026-11-24.
    "IAA-Odor10sP-Training-24-1",
    "IAA-Odor10sP-Control-24-1",
    # 3-Octanol, 30 s train / 10 s test (config_v2_O_10s.yaml via
    # oct_10s_next.py). Added 2026-12-09; first batches december_09_batch_1.
    "3Oct-Odor30s10sP-Training-24-0.1",
    "3Oct-Odor30s10sP-Control-24-0.1",
    # 3-Octanol normal protocol + paraffin (config_v2_O_P.yaml via
    # oct_p_next.py). Added 2026-12-14.
    "3Oct-Odor30sP-Training-24-0.1",
    "3Oct-Odor30sP-Control-24-0.1",
    # IAA pre/post 10 s, training only (config_v2_A_prepost10s.yaml). 2026-12-14.
    "IAA-PrePost10sP-Training-24-1",
    # Hexanol 0.1 pre/post, 10 s training odor + 5 s light, 10 min train->test
    # (config_v2_H_prepost10train.yaml). First batches 2026-12-16.
    "Hex-PrePost10sTrain10sP-Training-24-0.1",
    # Benzaldehyde 0.1, 1 pre rep / 2 post reps, 9 min train->test
    # (config_v2_B_pre1post2.yaml). First batches 2026-12-18; still collecting,
    # so it stays thawed under the auto-freeze policy.
    "Benz-Pre1Post2Train10sP-Training-24-0.1",
    # Hexanol 0.1 control-only, fast ITI: 60 s between training trials and only
    # 8 min of rest before a back-to-back post-test panel
    # (config_v2_H_ctrl30sP.yaml via hex_ctrl30_next.py). First batches
    # 2026-12-21; still collecting, so it stays thawed.
    "Hex-Odor30sFastP-Control-24-0.1",
    # The same protocol file run as a TRAINED/CONTROL pair with a 10 s
    # post-test odor (hex_ctrl30_next.py --arm, control-only until
    # 2026-12-21). First batches 2026-12-21; still collecting, so both
    # arms stay thawed.
    "Hex-Train30sTest10sFastP-Training-24-0.1",
    "Hex-Train30sTest10sFastP-Control-24-0.1",
]

# Every per-cohort figure list a sensitivity cohort must appear in. The
# pretest_vs_test step is absent on purpose: it renders every cohort with
# paired pre/post trials and takes no list.
COHORT_LISTS = [
    ("analysis", "dataset_mean_traces", "phase_cohorts"),
    ("analysis", "pretest_score_bars", "datasets"),
    ("analysis", "cohort_figures", "datasets"),
]


class _DupCheckLoader(yaml.SafeLoader):
    """YAML keeps the LAST duplicate key; a silently-lost block is a real bug."""


def _no_duplicates(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise AssertionError(f"duplicate key {key!r} in config_new.yaml")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_DupCheckLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


@pytest.fixture(scope="module")
def cfg():
    if not CONFIG.exists():
        pytest.skip("config/config_new.yaml not present (gitignored)")
    return yaml.load(CONFIG.read_text(), Loader=_DupCheckLoader)


def _freeze(cfg, name):
    return ((cfg.get("dataset_overrides") or {}).get(name) or {}).get("freeze") or {}


@pytest.mark.parametrize("name", SENSITIVITY)
def test_sensitivity_dataset_listed(cfg, name):
    assert name in cfg["datasets"]


@pytest.mark.parametrize("name", SENSITIVITY)
def test_sensitivity_dataset_is_live(cfg, name):
    """Live = not data-frozen and not figure-frozen; it is still collecting."""
    f = _freeze(cfg, name)
    assert f.get("data") is not True
    assert f.get("figures") is not True


@pytest.mark.parametrize("path", COHORT_LISTS, ids=lambda p: ".".join(p[1:]))
@pytest.mark.parametrize("name", SENSITIVITY)
def test_sensitivity_dataset_gets_its_figures(cfg, name, path):
    """Listed in `datasets:` alone, a cohort is analysed but never drawn."""
    node = cfg
    for key in path:
        node = (node or {}).get(key)
    assert name in (node or []), f"{name} missing from {'.'.join(path)}"


def test_pretest_score_bars_datasets_are_registered(cfg):
    """The step passes each name as `--dataset`, whose argparse `choices` is
    the script's hardcoded PRETEST_COHORTS. One unregistered name exits the
    whole step with code 2, losing the figures of every OTHER cohort too."""
    import scripts.analysis.naive_vs_trial_score_bars as nvt

    listed = cfg["analysis"]["pretest_score_bars"]["datasets"]
    missing = [d for d in listed if d not in nvt.PRETEST_COHORTS]
    assert missing == [], f"not in PRETEST_COHORTS: {missing}"


def test_every_other_dataset_is_frozen(cfg):
    stale = [d for d in cfg["datasets"]
             if d not in SENSITIVITY and d not in AUTOMATIC
             and d not in OTHER_LIVE
             and not (_freeze(cfg, d).get("data") is True
                      and _freeze(cfg, d).get("figures") is True)]
    assert stale == [], f"not frozen: {stale}"


def test_no_dataset_lost_from_the_list(cfg):
    """Freezing must not delete history — the old cohorts stay listed."""
    assert len(cfg["datasets"]) >= 20 + len(SENSITIVITY)


def test_frozen_datasets_keep_their_odor_remap(cfg):
    """Figures can be thawed later; the display labels must survive."""
    ov = cfg["dataset_overrides"]
    assert ov["Hex-Control-24-0.1"]["odor_remap"]["Hexanol"] == "Hexanol (0.1%)"
    assert "odor_remap" in ov["EB-Control-24-1"]


def test_folder_freeze_rules_survive(cfg):
    """A `freeze: {data,figures}` edit must not clobber a folder-freeze list."""
    folders = cfg["dataset_overrides"]["Hex-Control-24-0.1"]["freeze"]["folders"]
    assert "august_25_batch_1_rig_2" in folders


@pytest.mark.parametrize("name", AUTOMATIC)
def test_automatic_dataset_keeps_its_folder_retirements(cfg, name):
    """Auto-freeze decides when these rebuild (no data/figures flag), and the
    folder retirements -- live on every rebuild, --thaw included -- survive."""
    fz = (cfg["dataset_overrides"].get(name) or {}).get("freeze") or {}
    assert "data" not in fz and "figures" not in fz
    expected = AUTOMATIC[name]
    if expected is None:
        return
    folders = fz.get("folders") or []
    missing = [f for f in expected if f not in folders]
    assert not missing, f"{name} lost folder retirements: {missing}"


@pytest.mark.parametrize("name", ["3Oct-Training-24-0.1", "3Oct-Control-24-0.1"])
def test_refrozen_3oct_keeps_its_date_bounded_rig3_retirement(cfg, name):
    """Re-freezing the 3Oct pair 2026-09-01 must not drop the rig_3 rule.

    It is inert while ``data: true`` (a data-frozen dataset is never
    folder-frozen) and applies again the moment the pair is thawed -- and it
    must stay date-bounded, or it swallows every batch after the 2026-08-11
    repair.
    """
    rules = cfg["dataset_overrides"][name]["freeze"].get("folders") or []
    rig3 = [r for r in rules if isinstance(r, dict) and r.get("match") == "*_rig_3"]
    assert rig3, f"{name} lost its rig_3 retirement"
    assert rig3[0].get("before"), f"{name} rig_3 retirement is no longer date-bounded"


@pytest.mark.parametrize("name", OTHER_LIVE)
def test_other_live_cohorts_are_listed_and_unfrozen(cfg, name):
    assert name in cfg["datasets"]
    assert not _freeze(cfg, name).get("data")
    assert not _freeze(cfg, name).get("figures")


# The 10 s IAA protocol (Odor10sP) gets both PER raster sets, Graded and
# Binarized (user 2026-11-30): its control arm as a cohort_figures dataset,
# its trained arm as a trained_raster_datasets entry.
@pytest.mark.parametrize("name, key", [
    ("IAA-Odor10sP-Control-24-1", "datasets"),
    ("IAA-Odor10sP-Training-24-1", "trained_raster_datasets"),
])
def test_odor10sp_arms_get_the_per_rasters(cfg, name, key):
    block = cfg["analysis"]["cohort_figures"]
    assert name in (block.get(key) or [])
