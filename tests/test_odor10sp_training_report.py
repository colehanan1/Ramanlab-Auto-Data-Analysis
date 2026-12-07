"""odor10sp_training_report (2026-11-30): rig / day from the batch folder and the
ROC helper that judges whether AUC ratio / peak z track the model."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.analysis import odor10sp_training_report as r  # noqa: E402


@pytest.mark.parametrize("fly, rig", [
    ("november_30_batch_1_rig_2", "Pi 1"),   # behaviorlocust pushes with _rig_2
    ("november_30_batch_1", "Pi 2"),
    ("november_24_batch_2_rig_3", "Pi 3"),
])
def test_rig_of(fly, rig):
    assert r.rig_of(fly) == rig


def test_day_of():
    assert r.day_of("november_24_batch_2_rig_3") == "Nov 24"
    assert r.day_of("december_01_batch_1") == "Dec 1"


def test_roc_auc():
    assert r.roc_auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert r.roc_auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert r.roc_auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


def test_iaa_exposures_keep_their_order():
    assert r.odor_label("isoamylacetate-1 1") == "IAA (1st)"
    assert r.odor_label("isoamylacetate-1 2") == "IAA (2nd)"
