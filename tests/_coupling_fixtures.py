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


_MONTHS = {m: i for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"), 1)}


def _batch_date(batch):
    import datetime as dt

    mon, day = str(batch).split("_")[:2]
    return dt.date(2026, _MONTHS[mon], int(day))


def patch_sources(monkeypatch, tmp_path, rows, *, pretest_starts=None, session_starts=None, geometry_batches=None,
                  flags=None, n_training=6, remap=REMAP_3OCT) -> None:
    """Replace every source ``cohort_index`` reads with synthetic ones (nothing touches the real data).

    ``rows`` are wide-table rows (dicts; ``dataset``, ``fly``, ``fly_number``, ``trial_label`` required).
    ``pretest_starts`` / ``session_starts`` map batch -> "HH:MM" on that batch's date; with ``None`` every
    batch starts at 12:00, with a dict a batch it does not name has no start. ``flags`` lists
    ``(dataset, fly, fly_number)`` of flagged flies.
    """
    import datetime as dt

    import pandas as pd

    from per_analysis import tuck_data as td

    tmp_path = Path(tmp_path)
    defaults = dict(trial_type="testing", trial_odor_on_s=30.0, trial_odor_off_s=40.0, trial_light_on_s=float("nan"),
                    fps=40.0, frozen=False, trace_len=2800)
    wide = pd.DataFrame([{**defaults, **r} for r in rows])
    flies = wide[["dataset", "fly", "fly_number"]].drop_duplicates()
    train = []
    for d, b, n in flies.itertuples(index=False):
        frozen = bool(wide[(wide["dataset"] == d) & (wide["fly"] == b) & (wide["fly_number"] == n)]["frozen"].any())
        for k in range(1, n_training + 1):
            train.append({**defaults, "dataset": d, "fly": b, "fly_number": n, "trial_type": "training",
                          "trial_label": f"training_{k}_isoamylacetate-1", "frozen": frozen})
    wide = pd.concat([wide, pd.DataFrame(train, columns=wide.columns)], ignore_index=True)

    def load_wide(phases, datasets):
        return wide[wide["trial_type"].isin(list(phases)) & wide["dataset"].isin(list(datasets))][
            list(td.META_COLS)].reset_index(drop=True)

    def stamp(table, batch):
        if table is None:
            hhmm = "12:00"
        elif batch in table:
            hhmm = table[batch]
        else:
            return None
        h, m = (int(x) for x in hhmm.split(":"))
        return dt.datetime.combine(_batch_date(batch), dt.time(h, m))

    def first_ts(dataset, batch, pattern, roots=None):
        return stamp(pretest_starts if pattern is td._PRETEST_TS else session_starts, batch)

    flag_csv = tmp_path / "flags.csv"
    pd.DataFrame([{"dataset": d, "fly": b, "fly_number": n, "FLY-State": 0} for d, b, n in (flags or [])],
                 columns=["dataset", "fly", "fly_number", "FLY-State"]).to_csv(flag_csv, index=False)

    abd = tmp_path / "abd"
    for d, b in wide[["dataset", "fly"]].drop_duplicates().itertuples(index=False):
        if geometry_batches is None or b in geometry_batches:
            (abd / d / b / "geometry").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(td, "load_wide", load_wide)
    monkeypatch.setattr(td, "_first_ts", first_ts)
    monkeypatch.setattr(td, "distances_path",
                        lambda dataset, batch, phase, trial_num, fly_number, roots=None:
                        f"/fake/{dataset}/{batch}/output_{phase}_{trial_num}/fly{fly_number}_distances.parquet")
    monkeypatch.setattr(td, "FLAGGED_CSV", flag_csv)
    monkeypatch.setattr(td, "eye_scale_table",
                        lambda root=None: pd.DataFrame(columns=["dataset", "batch", "rig", "fly_number", "eye_px"]))
    monkeypatch.setattr(td, "eye_scale", lambda table, dataset, batch, fly_number: 40.0)
    monkeypatch.setattr(td, "ABDOMEN_ROOT", abd)
    config_with_remap(tmp_path, monkeypatch, remap)
