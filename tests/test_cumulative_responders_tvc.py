"""Cumulative responders, Training vs Control (hand-run figure script)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact

import scripts.analysis.cumulative_responders_train_vs_control as tvc


def _pred_rows(dataset, fly, labels_scores):
    return [{"dataset": dataset, "fly": fly, "fly_number": 1, "trial_label": lab,
             "trial_type": "testing", "score": s} for lab, s in labels_scores]


def test_scores_number_repeated_odor_remap_and_roster(tmp_path):
    rows = (_pred_rows("3Oct-Training-24-0.1", "july_22_batch_1",
                       [("testing_1_3-octonol", 3), ("testing_3_acv", 0),
                        ("testing_8_3-octonol", 1), ("testing_9_lightonly", 5)])
            + _pred_rows("3Oct-Control-24-0.1", "july_20_batch_1",
                         [("testing_1_3-octonol", 0), ("testing_3_acv", 4),
                          ("testing_8_3-octonol", 2)])
            + _pred_rows("3Oct-Control-24-0.1", "july_21_batch_1",       # not on the roster
                         [("testing_1_3-octonol", 5)]))
    csv = tmp_path / "pred.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    roster = {("july_22_batch_1", 1), ("july_20_batch_1", 1)}
    remap = {"3Oct-Training-24-0.1": {"Apple Cider Vinegar": "Isoamyl Acetate (1%)",
                                      "3-Octanol": "3-Octanol (0.1%)"},
             "3Oct-Control-24-0.1": {"Apple Cider Vinegar": "Isoamyl Acetate (1%)",
                                     "3-Octanol": "3-Octanol (0.1%)"}}
    groups = {"train": "3Oct-Training-24-0.1", "ctrl": "3Oct-Control-24-0.1"}
    s = tvc.load_group_scores(csv, groups=groups, remap=remap, roster=roster)

    assert set(s["fly"]) == {"july_22_batch_1", "july_20_batch_1"}      # roster applied
    assert "lightonly" not in " ".join(s["odor"]).lower()                # light-only dropped
    t = s[s["group"] == "train"].set_index("trial")["odor"].to_dict()
    assert t == {1: "3-Octanol (0.1%), exposure 1", 3: "Isoamyl Acetate (1%)",
                 8: "3-Octanol (0.1%), exposure 2"}
    c = s[s["group"] == "ctrl"].set_index("trial")["score"].to_dict()
    assert c == {1: 0, 3: 4, 8: 2}


def test_summary_uses_fisher_on_independent_groups():
    flies = []
    for g, resp in (("train", [1] * 12 + [0] * 11), ("ctrl", [1] * 5 + [0] * 15)):
        for i, r in enumerate(resp):
            flies.append({"group": g, "fly": f"{g}{i}", "fly_number": 1, "odor": "A",
                          "responding": bool(r), "onset_s": 3.0 if r else np.nan})
    s = tvc.odor_summary(pd.DataFrame(flies), ["A"], trained=("A",)).iloc[0]
    assert (s["n_train"], s["n_ctrl"]) == (23, 20)
    assert (s["responding_train"], s["responding_ctrl"]) == (12, 5)
    assert s["pct_train"] == pytest.approx(100 * 12 / 23)
    assert s["pct_ctrl"] == pytest.approx(25.0)
    assert s["p_fisher"] == pytest.approx(fisher_exact([[12, 11], [5, 15]])[1])
    assert bool(s["trained"])


def test_onset_counts_only_runs_inside_the_odor():
    fps = 10.0
    binary = np.zeros(100, dtype=bool)
    binary[5:20] = True           # before odor onset (2 s): ignored except the overlap
    binary[50:60] = True          # 1 s run starting 3 s after onset
    onset = tvc.cr.first_run_s(binary, fps=fps, start_s=2.0 + 0.5, end_s=8.0, min_run_s=0.5)
    assert onset == pytest.approx(2.5)
