"""Which starved Training-vs-Control cohort the PER-retraction scripts analyse.

Chosen by the ``PER_COHORT`` environment variable, read once at import:

* ``odor10sp`` (default) -- IAA-Odor10sP-Training/Control-24-1, results in ``PER-Retractions/``.
* ``3oct-july`` -- the July 3Oct-24-0.1 pubfig set (23 Training + 20 Control flies; July 21
  enclosure-flagged flies out, pre-Aug-11 rig_3 batches in, no August), results in
  ``PER-Retractions/3Oct-July/``. The fly list is an explicit roster CSV because most of these
  rows are ``frozen`` in the production wide tables.

* ``3oct-odor30s10sp`` -- the December 3Oct-Odor30s10sP pair, results in ``PER-Retractions/3Oct-Odor30s10sP/``.

Everything that differs between the cohorts lives here so the analysis scripts stay one code path.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PER_RETRACTIONS = Path("/home/ramanlab/Documents/cole/Results/PER-Retractions")


@dataclass(frozen=True)
class Cohort:
    key: str
    training: str                      # dataset names
    control: str
    label: str                         # short name used in titles / group labels ("Odor10sP")
    results_root: Path
    trained_odor: str                  # odor-name prefix of the trained / repeated odor
    repeat_trials: tuple[int, int]     # testing trial numbers where that odor is presented
    odor_s: float                      # nominal odor duration
    reference_odor: str | None         # air/solvent control odor in the testing panel, if any
    roster_csv: Path | None = None     # explicit fly list (dataset, batch, fly_number); None = all unflagged
    # odor label in this cohort's trial labels -> the canonical name the Sensitivity panel uses
    # (``isoamylacetate-1`` ...), so per-odor tables line up across cohorts; empty = labels kept as-is
    odor_alias: tuple[tuple[str, str], ...] = ()
    # model scores for this cohort's flies when the production model_predictions.csv lacks them
    # (frozen rows); None = production file only
    model_scores_csv: Path | None = None
    # pooled cohort: the single-pair cohorts it combines (empty = this cohort is one pair)
    members: tuple["Cohort", ...] = ()

    @property
    def is_pooled(self) -> bool:
        return bool(self.members)

    @property
    def pairs(self) -> tuple["Cohort", ...]:
        """The Training + Control pairs this cohort covers (itself, unless pooled)."""
        return self.members or (self,)

    @property
    def trainings(self) -> tuple[str, ...]:
        return tuple(p.training for p in self.pairs)

    @property
    def controls(self) -> tuple[str, ...]:
        return tuple(p.control for p in self.pairs)

    @property
    def datasets(self) -> list[str]:
        if not self.members:
            return [self.training, self.control]
        return list(self.trainings) + list(self.controls)

    def member_of(self, dataset: str) -> "Cohort | None":
        return next((p for p in self.pairs if dataset in (p.training, p.control)), None)

    def pair_of(self, dataset: str) -> str | None:
        m = self.member_of(dataset)
        return None if m is None else m.label

    def canon_odor(self, odor: str) -> str:
        return dict(self.odor_alias).get(odor, odor)


COHORTS = {
    "odor10sp": Cohort(
        key="odor10sp", training="IAA-Odor10sP-Training-24-1", control="IAA-Odor10sP-Control-24-1",
        label="Odor10sP", results_root=PER_RETRACTIONS, trained_odor="isoamyl", repeat_trials=(1, 9),
        odor_s=10.0, reference_odor="paraffinoil-100"),
    "3oct-july": Cohort(
        key="3oct-july", training="3Oct-Training-24-0.1", control="3Oct-Control-24-0.1",
        label="3Oct July", results_root=PER_RETRACTIONS / "3Oct-July", trained_odor="3-oct",
        repeat_trials=(1, 8), odor_s=30.0, reference_odor=None,
        roster_csv=PER_RETRACTIONS / "3Oct-July" / "_data" / "roster.csv",
        # config_new odor_remap for both datasets: the "acv" channel delivered Isoamyl Acetate (1%);
        # concentrations as in the Sensitivity panel
        odor_alias=(("3-octonol", "3-octonol-0.1"), ("acv", "isoamylacetate-1"),
                    ("benzaldehyde", "benzaldehyde-0.1"), ("citral", "citral-1"),
                    ("ethylbutyrate", "ethylbutyrate-1"), ("hexanol", "hexanol-0.1"),
                    ("linalool", "linalool-1")),
        model_scores_csv=PER_RETRACTIONS / "3Oct-July" / "_data" / "model_predictions_3oct_july.csv"),
    "3oct-odor30s10sp": Cohort(
        # December 3-Octanol 0.1 on the IAA 10sP protocol: 30 s training odor, 10 s test odor, paraffin
        # in the panel; 3-Octanol tested twice, once shuffled into slots 1-8 (0 = not fixed), always at 9.
        # Rows are unfrozen and odor labels canonical, so the normal unflagged rules and production scores.
        key="3oct-odor30s10sp", training="3Oct-Odor30s10sP-Training-24-0.1",
        control="3Oct-Odor30s10sP-Control-24-0.1", label="3Oct Odor30s10sP",
        results_root=PER_RETRACTIONS / "3Oct-Odor30s10sP", trained_odor="3-oct", repeat_trials=(0, 9),
        odor_s=10.0, reference_odor="paraffinoil-100"),
}


def _pooled(key: str, label: str, root: Path, keys: tuple[str, ...]) -> Cohort:
    ms = tuple(COHORTS[k] for k in keys)
    alias = tuple(dict(a for m in ms for a in m.odor_alias).items())
    scores = [m.model_scores_csv for m in ms if m.model_scores_csv is not None]
    return Cohort(key=key, training="(pooled)", control="(pooled)", label=label, results_root=root,
                  trained_odor="(per pair)", repeat_trials=(0, 0),
                  odor_s=min(m.odor_s for m in ms),      # the odor time every pair shares
                  reference_odor="paraffinoil-100", odor_alias=alias,
                  model_scores_csv=scores[0] if len(scores) == 1 else None, members=ms)


# all starved Training + Control pairs together (user 2026-12-14)
COHORTS["starved-pooled"] = _pooled("starved-pooled", "Starved pooled", PER_RETRACTIONS / "Starved-Pooled",
                                    ("odor10sp", "3oct-odor30s10sp", "3oct-july"))


def get_cohort(key: str | None = None) -> Cohort:
    key = (key or os.environ.get("PER_COHORT") or "odor10sp").strip().lower()
    if key not in COHORTS:
        raise SystemExit(f"PER_COHORT={key!r}: expected one of {sorted(COHORTS)}")
    return COHORTS[key]


COHORT = get_cohort()
