"""pubfig_auc_ratio_odor10sp: pooling IAA 1st + 2nd into one value per fly."""
import pandas as pd
import pytest

from scripts.analysis import pubfig_auc_ratio_odor10sp as auc


def _trials():
    rows = []
    for arm in ("Training", "Control"):
        for fly in ("a", "b"):
            fid = f"{arm}-{fly}"
            for odor, before, during in (("IAA (1st)", 100.0, 300.0), ("IAA (2nd)", 300.0, 100.0),
                                         ("Hexanol 0.1", 50.0, 50.0)):
                rows.append({"arm": arm, "fly_id": fid, "odor": odor, "auc_before_raw": before,
                             "auc_during_raw": during, "auc_ratio_raw": during / before})
    return pd.DataFrame(rows)


def test_pool_iaa_gives_one_value_per_fly_from_summed_areas():
    p = auc.pool_iaa(_trials())
    iaa = p[p.odor == auc.POOLED]
    assert len(iaa) == 4, "one row per fly"
    # (300 + 100) / (100 + 300) = 1.0 -- not the mean of the ratios (3 + 1/3) / 2
    assert iaa.auc_ratio_raw.tolist() == pytest.approx([1.0] * 4)
    assert set(p.odor) == {auc.POOLED, "Hexanol 0.1"}
    assert len(p[p.odor == "Hexanol 0.1"]) == 4


def test_cli_pool_iaa_writes_pooled_stem(tmp_path):
    src = tmp_path / "per_trial.csv"
    _trials().to_csv(src, index=False)
    auc.main(["--per-trial", str(src), "--out-dir", str(tmp_path), "--pool-iaa"])
    out = pd.read_csv(tmp_path / "pubfig_auc_ratio_raw_train_vs_ctrl_IAA-Odor10sP_iaa_pooled.csv")
    assert out.odor.tolist()[0] == auc.POOLED
    assert (tmp_path / "pubfig_auc_ratio_raw_train_vs_ctrl_IAA-Odor10sP_iaa_pooled.png").exists()
