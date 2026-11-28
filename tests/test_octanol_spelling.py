"""3-octanol spelling (2026-11-24).

The rigs labelled valve O "3-Octonol" (a typo) in every trial file name. From
2026-11-24 they write the correct "3-Octanol". The analysis keeps its internal
key "3-octonol", so every place that reads an odor out of a RAW recording file
name maps the new spelling onto it -- otherwise new trials would become a
second, different odor and split every per-odor figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PICODE = ROOT / "PiCode"
for p in (ROOT, ROOT / "src", PICODE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# ── rigs: write the correct spelling, still accept the old one ─────────────
def test_pin_file_label_is_3_octanol():
    import odor_pins
    assert odor_pins.ODOR_NAMES["3oct"] == ("3-Octanol", "3Oct")   # push folder unchanged


@pytest.mark.parametrize("alias", ["3oct", "3-octanol", "3-octonol", "3-Octonol", "3Oct"])
def test_pin_file_accepts_every_spelling(alias):
    import odor_pins
    (pin, odor), = odor_pins.parse_pin_text(f"O  {alias}  0.1\n").items()
    assert pin == "OFM_O" and odor.odor == "3oct"
    assert odor.label == "3-Octanol"


def test_expand_config_label_is_3_octanol():
    from expand_config import _PIN_DISPLAY
    assert _PIN_DISPLAY["OFM_O"] == "3-Octanol"


def test_no_config_writes_the_typo():
    for path in PICODE.glob("config_v2_*.yaml"):
        text = path.read_text()
        cfg = yaml.safe_load(text)
        assert "octonol" not in yaml.safe_dump(cfg).lower(), path.name


# ── pipeline: both spellings are one odor ──────────────────────────────────
RAW_NEW = "output_november_25_batch_2_testing_3_3-Octanol-0.1_20261125_120000"
RAW_OLD = "output_november_24_batch_1_testing_3_3-Octonol-0.1_20261124_120000"


@pytest.mark.parametrize("token, expected", [
    ("3-Octanol-0.1", "3-Octonol-0.1"),
    ("3-octanol-0.1", "3-octonol-0.1"),
    ("3-OCTANOL", "3-OCTONOL"),
    ("3-Octonol-0.1", "3-Octonol-0.1"),
    ("IsoamylAcetate-1", "IsoamylAcetate-1"),
    ("3-Octanol-0.1_then_IsoamylAcetate-1", "3-Octonol-0.1_then_IsoamylAcetate-1"),
])
def test_canon_rig_odor_token(token, expected):
    from fbpipe.odor_constants import canon_rig_odor_token
    assert canon_rig_odor_token(token) == expected


@pytest.mark.parametrize("module", ["envelope_combined", "envelope_exports"])
def test_odor_map_merges_spellings(tmp_path, module):
    import importlib
    mod = importlib.import_module(f"scripts.analysis.{module}")
    fly_dir = tmp_path / "IAA-Odor10sP-Training-24-1" / "november_25_batch_2"
    fly_dir.mkdir(parents=True)
    (fly_dir / f"{RAW_NEW}.csv").write_text("x\n")
    assert mod._build_odor_map(fly_dir) == {"testing_3": "3-Octonol-0.1"}


def test_trial_metadata_odor_from_filename_merges_spellings():
    from fbpipe.utils.trial_metadata import _odor_from_filename
    new = _odor_from_filename(Path(f"{RAW_NEW}.mp4"))
    old = _odor_from_filename(Path(f"{RAW_OLD}.mp4"))
    assert new == old == "3-Octonol-0.1"


def test_per_analysis_and_b2b_name_both_spellings():
    from per_analysis import io
    from scripts.analysis import b2b_pair_figures as b2b
    for names in (io.NAMES, b2b.NAMES):
        assert names["3-octanol"] == names["3-octonol"] == "3-Octanol"
