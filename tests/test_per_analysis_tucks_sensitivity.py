"""Part F: exposure order of each fly's trials (numeric, not lexicographic)."""
from __future__ import annotations

import pandas as pd

from per_analysis.tuck_metrics import exposure_index, phase_block


def test_exposure_index_orders_training_trials_numerically_per_fly():
    idx = pd.DataFrame(dict(fly_id=["a"] * 4 + ["b"] * 2,
                            phase=["training", "training", "training", "testing", "training", "training"],
                            trial_num=[10, 2, 1, 1, 3, 1]))
    e = exposure_index(idx)
    assert list(e) == [3, 2, 1, 0, 2, 1]                     # 0 = not a training trial


def test_phase_block_labels():
    idx = pd.DataFrame(dict(phase=["pretest", "training", "testing"], trial_num=[3, 2, 5]))
    assert list(phase_block(idx)) == ["pre", "exp 2", "post"]


def test_pre_post_diffs_one_row_per_fly_with_both_blocks():
    import numpy as np
    from per_analysis.activity import pre_post_diffs
    t = pd.DataFrame(dict(fly_id=["a", "a", "a", "b", "b", "c"],
                          block=["pre", "pre", "post", "pre", "exp 1", "post"],
                          rest_px=[10.0, 20.0, 30.0, 5.0, 99.0, 7.0]))
    d = pre_post_diffs(t, "rest_px")
    assert list(d["fly_id"]) == ["a"]                       # b has no post, c no pre
    r = d.iloc[0]
    assert r["pre"] == 15.0 and r["post"] == 30.0 and r["diff"] == 15.0
    assert r["n_pre"] == 2 and r["n_post"] == 1
    t.loc[0, "rest_px"] = np.nan                            # NaN trials are skipped, not zero
    assert pre_post_diffs(t, "rest_px").iloc[0]["pre"] == 20.0
