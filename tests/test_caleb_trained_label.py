"""Caleb's manual-odor cohorts (``<Odor>-CalebManual``) resolve their trained odor.

``_trained_label`` only auto-derived names with a Training/Control/Sensitivity
token, so ``3Oct-CalebManual`` fell through to the dataset name: the trained
odor never matched, and the session's two 3-Octanol post-tests (testing_1 and
testing_9, Dec 9 2026) pooled into one bar / one unnumbered panel pair.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT, PROJECT_ROOT / "scripts", PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.analysis import envelope_visuals as ev  # noqa: E402


@pytest.mark.parametrize(
    "dataset, trial_odor",
    [
        ("3Oct-CalebManual", "3-Octonol"),
        ("IAA-CalebManual", "IsoamylAcetate"),
        ("IAA-Odor10sP-Training-CalebManual", "IsoamylAcetate"),
        ("Hex-CalebManual", "Hexanol"),
    ],
)
def test_caleb_dataset_matches_its_trained_odor(dataset, trial_odor):
    trained = ev._trained_label(dataset)
    assert trained != dataset
    assert ev.is_trained_odor(trial_odor, trained)


def test_caleb_3oct_other_odors_not_trained():
    trained = ev._trained_label("3Oct-CalebManual")
    for odor in ("Hexanol", "EthylButyrate", "ParaffinOil", "IsoamylAcetate", "LightOnly"):
        assert not ev.is_trained_odor(odor, trained)


def test_caleb_3oct_two_exposures_numbered():
    order = ["3-Octonol", "EthylButyrate", "Hexanol", "Linalool", "IsoamylAcetate",
             "Benzaldehyde", "ParaffinOil", "Citral", "3-Octonol"]
    trained = ev._trained_label("3Oct-CalebManual")
    titles = ev.number_repeated_trained_panels(order, [ev.is_trained_odor(o, trained) for o in order])
    assert titles[0] == "3-Octonol (1st)"
    assert titles[-1] == "3-Octonol (2nd)"
    assert titles[1:-1] == order[1:-1]


def test_caleb_config_fps_matches_v3_recordings():
    """manual_odor_pi v3 records at 40 fps (the rigs' rate). A 20 fps default
    halves the RMS/Hilbert envelope window (window_sec x fps_default frames)."""
    import yaml
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "tools"))
    import make_caleb_config as mcc

    cfg = mcc.build(yaml.safe_load(mcc.SRC.read_text()))
    assert mcc.FPS == 40.0
    assert cfg["fps_default"] == 40.0
    assert cfg["analysis"]["combined"]["combine"]["fps_default"] == 40.0


@pytest.mark.parametrize(
    "label, light",
    [
        ("testing_9_3-Octonol", False),       # Caleb's 2nd 3-Oct test
        ("testing_9_IsoamylAcetate", False),
        ("testing_9_Citral", False),
        ("testing_10_LightOnly", True),
        ("testing_9_lightonly", True),
        ("testing_9_isoamylacetate-1", False),
    ],
)
def test_light_only_by_label_switch_on(monkeypatch, label, light):
    """config_caleb sets light_only_by_label: Caleb's second 3-Oct test is
    testing_9_3-Octonol, which the v2 trial-number rule dropped as the probe
    (Dec 9 2026 session)."""
    monkeypatch.setattr(ev, "_ACTIVE_PROTOCOL", "v2")
    monkeypatch.setenv(ev.LIGHT_ONLY_BY_LABEL_ENV, "1")
    assert ev._is_light_only_label(label) is light


@pytest.mark.parametrize("protocol, label", [("v2", "testing_9_Citral"), ("v2", "testing_9"),
                                             ("legacy", "testing_11_citral")])
def test_switch_off_keeps_trial_number_rule(monkeypatch, protocol, label):
    monkeypatch.setattr(ev, "_ACTIVE_PROTOCOL", protocol)
    monkeypatch.delenv(ev.LIGHT_ONLY_BY_LABEL_ENV, raising=False)
    assert ev._is_light_only_label(label) is True


def test_caleb_config_sets_light_only_by_label_and_production_does_not():
    import yaml
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "tools"))
    import make_caleb_config as mcc

    prod = yaml.safe_load(mcc.SRC.read_text())
    assert not prod.get("light_only_by_label")
    assert mcc.build(prod)["light_only_by_label"] is True
