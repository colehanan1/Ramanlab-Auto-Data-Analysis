"""prepost_repeats_comparison.py: two presentations per odor per phase, paired within fly."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from scripts.analysis import prepost_repeats_comparison as pr  # noqa: E402

DS = "IAA-PrePost10sP-Training-24-1"
ODORS = ["IsoamylAcetate-1", "Hexanol-0.1", "ParaffinOil-100"]


def _frame(score_fn, n_flies=6):
    """Order: odors round 1, odors round 2, same order post; light-only last."""
    rows = []
    order = ODORS + ODORS
    for f in range(1, n_flies + 1):
        for phase, tt in (("pre", "pretest"), ("post", "testing")):
            for i, od in enumerate(order, start=1):
                pres = 1 if i <= len(ODORS) else 2
                rows.append(dict(dataset=DS, fly="december_14_batch_3_rig_2", fly_number=f,
                                 trial_type=tt, trial_label=f"{tt}_{i}_{od}",
                                 score=score_fn(f, phase, od, pres)))
        rows.append(dict(dataset=DS, fly="december_14_batch_3_rig_2", fly_number=f,
                         trial_type="testing", trial_label=f"testing_{len(order) + 1}_LightOnly",
                         score=5))
    return pd.DataFrame(rows)


def test_presentations_numbered_and_light_only_dropped():
    t = pr.load_trials(_frame(lambda *a: 0))
    assert set(t["phase"]) == {"pre", "post"}
    assert not t["odor"].str.contains("Light", case=False).any()
    assert sorted(t["presentation"].unique()) == [1, 2]
    assert t.groupby(pr.KEY + ["odor", "phase"]).size().eq(2).all()


def test_each_presentation_bar_counts_flies():
    # IAA: nobody pre; post 1st presentation 3 of 6 flies, post 2nd all 6
    def score(f, phase, od, pres):
        if od.startswith("Isoamyl") and phase == "post":
            return 3 if (pres == 2 or f <= 3) else 0
        return 0
    t, dropped = pr.complete_flies(pr.load_trials(_frame(score)))
    assert dropped == 0
    s = pr.presentation_summary(t)
    iaa = s[s.odor.str.startswith("Isoamyl")].set_index(["phase", "presentation"])
    assert iaa.loc[("pre", 1), "k"] == 0 and iaa.loc[("pre", 2), "k"] == 0
    assert iaa.loc[("post", 1), "k"] == 3 and iaa.loc[("post", 1), "n_flies"] == 6
    assert iaa.loc[("post", 2), "pct"] == pytest.approx(100.0)


def test_paired_rates_pool_trials_and_test_within_fly():
    # every fly: IAA pre 0/2, post 2/2 -> all 6 flies up; hexanol never changes
    def score(f, phase, od, pres):
        return 4 if (od.startswith("Isoamyl") and phase == "post") else 0
    t, _ = pr.complete_flies(pr.load_trials(_frame(score)))
    rates = pr.per_fly_rates(t)
    summ = pr.paired_summary(t, rates).set_index("odor")
    iaa = summ.loc[[o for o in summ.index if o.startswith("Isoamyl")][0]]
    assert iaa.pre_pct == 0 and iaa.post_pct == 100
    assert iaa.post_trials == 12 and iaa.n_flies == 6 and iaa.n_up == 6
    assert iaa.p_wilcoxon == pytest.approx(2 / 2 ** 6)   # exact: all 6 same sign
    hex_ = summ.loc[[o for o in summ.index if o.startswith("Hex")][0]]
    assert hex_.p_wilcoxon is None or not np.isfinite(hex_.p_wilcoxon)


def test_fly_with_missing_presentation_dropped_not_padded():
    df = _frame(lambda *a: 0)
    df = df[~((df.fly_number == 1) & (df.trial_label == "testing_5_Hexanol-0.1"))]
    t, dropped = pr.complete_flies(pr.load_trials(df))
    assert dropped == 1
    hexo = t[t.odor.str.startswith("Hex")]
    assert 1 not in set(hexo.fly_number)


def test_trained_first_paraffin_last():
    assert pr.odor_order(["Paraffin Oil", "Hexanol", "Isoamyl Acetate", "Citral"],
                         "Isoamyl Acetate") == ["Isoamyl Acetate", "Citral", "Hexanol",
                                                "Paraffin Oil"]


def test_render_writes_both_figures(tmp_path):
    def score(f, phase, od, pres):
        return 3 if (phase == "post" and f % 2 == 0) else 0
    t = pr.load_trials(_frame(score))
    out = pr.render_dataset(t, dataset=t["dataset_canon"].iloc[0], out_dir=tmp_path)
    assert [p.name.split("_")[-1] for p in out] == ["presentation.png", "paired.png"]
    assert all(p.exists() and p.with_suffix(".pdf").exists() for p in out)
