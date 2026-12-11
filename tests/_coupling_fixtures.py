"""Synthetic fixtures for the per_analysis coupling_data tests (Tasks 6-9 add to this)."""
from __future__ import annotations

import itertools
from pathlib import Path

import yaml

#: The live 3Oct July ``odor_remap`` (config_new.yaml, 2026-12-11): ``acv`` was isoamyl acetate 1 %.
REMAP_3OCT = {
    "Apple Cider Vinegar": "Isoamyl Acetate (1%)",
    "3-Octanol": "3-Octanol (0.1%)",
    "Ethyl Butyrate": "Ethyl Butyrate (1%)",
    "Benzaldehyde": "Benzaldehyde (0.1%)",
    "Hexanol": "Hexanol (0.1%)",
    "Citral": "Citral (1%)",
    "Linalool": "Linalool (1%)",
}

_COUNTER = itertools.count()


def config_with_remap(tmp_path, monkeypatch, remap, *,
                      datasets=("3Oct-Training-24-0.1", "3Oct-Control-24-0.1")) -> Path:
    """Write a minimal config holding ``remap`` for ``datasets`` and make it the operative one.

    A new file name on every call, so the remap cache keyed on the path never sees a reused one.
    """
    from per_analysis import coupling_data as cd

    path = Path(tmp_path) / f"config_remap_{next(_COUNTER)}.yaml"
    path.write_text(yaml.safe_dump(
        {"dataset_overrides": {ds: {"odor_remap": dict(remap)} for ds in datasets}}))
    monkeypatch.setattr(cd, "operative_config", lambda: path)
    return path
