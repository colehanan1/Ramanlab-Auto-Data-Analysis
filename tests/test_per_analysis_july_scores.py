import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import _coupling_fixtures as fx
from per_analysis import july_scores as js

LABELS = ["testing_1_3-octonol", "testing_2_acv", "testing_3_benzaldehyde", "testing_4_citral",
          "testing_5_ethylbutyrate", "testing_6_hexanol", "testing_7_linalool", "testing_8_3-octonol",
          "testing_9_lightonly"]
HEADER = "dataset,fly,fly_number,FLY-State(1, 0, -1),comment\n"


@pytest.fixture(autouse=True)
def _remap(tmp_path, monkeypatch):
    """Hermetic: the odor remap comes from a temp config holding the live 3Oct entries, never config_new.yaml."""
    fx.config_with_remap(tmp_path, monkeypatch, fx.REMAP_3OCT)


def _wide():
    flies = ([("3Oct-Training-24-0.1", "july_20_batch_1_rig_2", n, False) for n in (1, 2)]
             + [("3Oct-Training-24-0.1", "july_24_batch_2_rig_3", n, True) for n in (1, 2)]
             + [("3Oct-Training-24-0.1", "july_21_batch_1_rig_3", 1, True),     # flagged
                ("3Oct-Control-24-0.1", "july_21_batch_2_rig_3", 1, True),      # unflagged, excluded by the user
                ("3Oct-Control-24-0.1", "july_26_batch_1", 1, False),
                ("3Oct-Control-24-0.1", "july_26_batch_1", 2, False),
                ("3Oct-Control-24-0.1", "august_14_batch_1_rig_2", 1, False),   # not July
                ("Hex-Control-24-0.1", "july_20_batch_1", 1, False)])           # another dataset
    return pd.DataFrame([dict(dataset=d, fly=b, fly_number=n, trial_label=lab, trial_type="testing", frozen=fr,
                              env_0=float(i), env_1=1.0)
                         for i, (d, b, n, fr) in enumerate(flies) for lab in LABELS])


def _flags(tmp_path):
    p = tmp_path / "flags.csv"
    p.write_text(HEADER + "3Oct-Training-24-0.1,july_21_batch_1_rig_3,1,0,enclosure failiure\n")
    return p


class _FakeCli:
    def __init__(self, reorder=False, drop_last=False, nan_first=False):
        self.calls, self.reorder, self.drop_last, self.nan_first = [], reorder, drop_last, nan_first

    def __call__(self, cmd):
        self.calls.append(list(cmd))
        a = dict(zip(cmd[2::2], cmd[3::2]))
        out = pd.read_csv(a["--data-csv"])[list(js.ID_COLS)].copy()
        out["score"] = [(-1, 0, 2, 3, 4, 5)[i % 6] for i in range(len(out))]
        out["prediction"] = (out["score"] >= 2).astype(int)
        if self.nan_first:
            out.loc[0, "score"] = np.nan
        if self.reorder:
            out = out.iloc[::-1]
        if self.drop_last:
            out = out.iloc[:-1]
        out.to_csv(a["--output-csv"], index=False)


def test_july_rows_keep_frozen_drop_flagged_july21_light_and_other_batches(tmp_path):
    r = js.july_rows(_wide(), flagged_csv=_flags(tmp_path))
    assert sorted(set(zip(r["dataset"], r["fly"], r["fly_number"].astype(str)))) == [
        ("3Oct-Control-24-0.1", "july_26_batch_1", "1"), ("3Oct-Control-24-0.1", "july_26_batch_1", "2"),
        ("3Oct-Training-24-0.1", "july_20_batch_1_rig_2", "1"), ("3Oct-Training-24-0.1", "july_20_batch_1_rig_2", "2"),
        ("3Oct-Training-24-0.1", "july_24_batch_2_rig_3", "1"), ("3Oct-Training-24-0.1", "july_24_batch_2_rig_3", "2")]
    assert len(r) == 6 * 8 and not r["trial_label"].str.contains("lightonly").any()
    assert int(r["frozen"].sum()) == 16 and "env_0" in r.columns
    c = js.roster_counts(r).set_index("dataset")
    assert c.loc["3Oct-Training-24-0.1", ["group", "n_flies", "n_batches", "n_trials", "n_frozen"]].tolist() == \
        ["trained", 4, 2, 32, 16]


def test_july_rows_refuse_duplicates_and_a_missing_flag_file(tmp_path):
    w = _wide()
    with pytest.raises(ValueError, match="duplicate"):
        js.july_rows(pd.concat([w, w.iloc[[0]]]), flagged_csv=_flags(tmp_path))
    with pytest.raises(FileNotFoundError):
        js.july_rows(w, flagged_csv=tmp_path / "missing.csv")


def test_score_july_calls_the_production_cli_with_config_model_and_threshold(tmp_path):
    rows = js.july_rows(_wide(), flagged_csv=_flags(tmp_path))
    fake = _FakeCli()
    s = js.score_july(rows, model_path=Path("/m/model.json"), threshold=2, runner=fake,
                      cli=Path("/env/bin/flybehavior-response"))
    cmd = fake.calls[0]
    assert cmd[:2] == ["/env/bin/flybehavior-response", "predict-ordinal"]
    assert cmd[cmd.index("--model-path") + 1] == "/m/model.json"
    assert cmd[cmd.index("--binary-threshold") + 1] == "2"
    assert len(s) == len(rows) and s["responded"].tolist() == (s["score"] >= 2).tolist()
    assert list(s.columns[:4]) == list(js.ID_COLS) and "frozen" in s.columns


def test_score_july_keeps_row_order_and_fails_on_missing_rows(tmp_path):
    rows = js.july_rows(_wide(), flagged_csv=_flags(tmp_path))
    kw = dict(model_path=Path("/m.json"), threshold=2, cli=Path("/x"))
    with pytest.raises(ValueError, match="order"):
        js.score_july(rows, runner=_FakeCli(reorder=True), **kw)
    with pytest.raises(ValueError, match="rows"):
        js.score_july(rows, runner=_FakeCli(drop_last=True), **kw)
    with pytest.raises(ValueError, match="NaN"):
        js.score_july(rows, runner=_FakeCli(nan_first=True), **kw)


def test_default_cli_is_the_one_next_to_this_python():
    assert js.default_cli() == Path(sys.executable).with_name("flybehavior-response")


def test_reproduction_check_flags_any_mismatch():
    s = pd.DataFrame(dict(dataset="D", fly="july_26_batch_1", fly_number=["1", "2", "3"],
                          trial_label="testing_1_3-octonol", score=[2.0, 0.0, 5.0]))
    live = pd.DataFrame(dict(dataset="D", fly="july_26_batch_1", fly_number=[1, 2],
                             trial_label="testing_1_3-octonol", score=[2, 3]))
    r = js.reproduction_check(s, live)
    assert len(r) == 2 and r["match"].tolist() == [True, False]


def test_pubfig_columns_read_the_remap_from_the_config_at_run_time(tmp_path, monkeypatch):
    from scripts.analysis import envelope_visuals as ev
    s = pd.DataFrame(dict(dataset="3Oct-Training-24-0.1", fly="july_20_batch_2", fly_number="1",
                          trial_label=["testing_8_3-octonol", "testing_1_3-octonol", "testing_2_acv"]))
    state = lambda: (ev.get_protocol(), {k: dict(v) for k, v in ev._DATASET_ODOR_REMAP.items()})  # noqa: E731
    before = state()
    assert js.pubfig_columns(s).tolist() == ["3-Octanol (0.1%) 2", "3-Octanol (0.1%) 1", "Isoamyl Acetate (1%)"]
    assert state() == before                                              # protocol and remap restored
    fx.config_with_remap(tmp_path, monkeypatch, {**fx.REMAP_3OCT, "3-Octanol": "3-Octanol (1%)",
                                                 "Apple Cider Vinegar": "Apple Cider Vinegar (5%)"})
    assert js.pubfig_columns(s).tolist() == ["3-Octanol (1%) 2", "3-Octanol (1%) 1", "Apple Cider Vinegar (5%)"]


def test_pubfig_check_reproduces_the_aggregates(tmp_path):
    s = pd.DataFrame(dict(dataset=["3Oct-Training-24-0.1"] * 3 + ["3Oct-Control-24-0.1"] * 2, fly="july_26_batch_1",
                          fly_number=["1", "2", "3", "1", "2"], trial_label="testing_3_benzaldehyde",
                          score=[2.0, 5.0, -1.0, 0.0, 3.0]))
    cols = "odor,is_trained,mean_train,sem_train,n_train,mean_ctrl,sem_ctrl,n_ctrl,p_value,p_holm\n"
    (tmp_path / "m.csv").write_text(cols + "Benzaldehyde (0.1%),False,2.0,0,3,1.5,0,2,1,1\n")
    (tmp_path / "p.csv").write_text(cols + "Benzaldehyde (0.1%),False,66.6667,0,3,50.0,0,2,1,1\n")
    r = js.pubfig_check(s, tmp_path / "m.csv", tmp_path / "p.csv", threshold=2)
    assert len(r) == 4 and r["match"].all()                               # 2 metrics x 2 groups
    (tmp_path / "p.csv").write_text(cols + "Benzaldehyde (0.1%),False,66.6667,0,3,0.0,0,2,1,1\n")
    assert not js.pubfig_check(s, tmp_path / "m.csv", tmp_path / "p.csv", threshold=2)["match"].all()


from _starvation_fixtures import empty_flags, july_scores_for, make_layer, write_roster  # noqa: E402


def _oct3(**kw):
    t = make_layer(with_3oct=True, **kw)["trials"]
    return t[t["cohort"] == "3oct_july"].reset_index(drop=True)


def test_check_roster_accepts_the_standard_set_and_counts_per_only_flies(tmp_path):
    o = _oct3(oct3_per_only=True)
    r = js.check_roster(o, roster_csv=write_roster(o, tmp_path / "roster.csv"),
                        flagged_csv=empty_flags(tmp_path)).set_index("group")
    cols = ["n_flies", "n_batches", "n_trials", "n_flies_abdomen", "n_batches_abdomen"]
    assert r.loc["trained", cols].tolist() == [23, 11, 184, 21, 11]
    assert r.loc["control", cols].tolist() == [20, 10, 160, 19, 9]
    assert r.loc["control", "per_only_flies"] == "3Oct-Control-24-0.1/july_26_batch_1/fly1"
    assert r.loc["trained", "per_only_flies"] == ("3Oct-Training-24-0.1/july_20_batch_1_rig_2/fly3;"
                                                 "3Oct-Training-24-0.1/july_30_batch_1_rig_3/fly1")
    assert "july_21" not in ";".join(r["batches"])


def test_check_roster_names_missing_and_extra_flies_when_counts_agree(tmp_path):
    o = _oct3()
    roster = write_roster(o, tmp_path / "roster.csv")
    swapped = pd.read_csv(roster)
    hit = (swapped["batch"] == "july_26_batch_1_rig_2") & (swapped["fly_number"] == 2)
    swapped.loc[hit, "fly_number"] = 1                                    # same counts, one fly swapped
    swapped.to_csv(roster, index=False)
    with pytest.raises(js.RosterError) as e:
        js.check_roster(o, roster_csv=roster, flagged_csv=empty_flags(tmp_path))
    first, second = str(e.value).splitlines()[:2]
    assert "missing 3Oct-Control-24-0.1/july_26_batch_1_rig_2/fly1" in first
    assert "extra 3Oct-Control-24-0.1/july_26_batch_1_rig_2/fly2" in first
    assert second == "counts: trained 23 flies (roster 23), control 20 flies (roster 20)"
    with pytest.raises(FileNotFoundError):
        js.check_roster(o, roster_csv=tmp_path / "absent.csv", flagged_csv=empty_flags(tmp_path))


def test_check_roster_rejects_july_21_light_flagged_and_other_phases(tmp_path):
    o = _oct3()
    roster, flags = write_roster(o, tmp_path / "roster.csv"), empty_flags(tmp_path)
    moved = o[o["batch"] == "july_26_batch_1_rig_2"].copy()               # 2 control flies -> a July 21 folder
    for col in ("batch", "fly_id", "trial_key"):
        moved[col] = moved[col].str.replace("july_26_batch_1_rig_2", "july_21_batch_2_rig_3")
    with pytest.raises(js.RosterError) as e:
        js.check_roster(pd.concat([o, moved]), roster_csv=roster, flagged_csv=flags)
    msg = str(e.value)
    assert "extra 3Oct-Control-24-0.1/july_21_batch_2_rig_3/fly2" in msg
    assert "control 22 flies (roster 20)" in msg and "batches matching ^july_21_: july_21_batch_2_rig_3" in msg
    light = o.head(1).assign(odor="lightonly", odor_label="lightonly", trial_label="testing_9_lightonly",
                             trial_num=9, trial_key=lambda d: d["fly_id"] + "/testing_9")
    with pytest.raises(js.RosterError, match="light trials"):
        js.check_roster(pd.concat([o, light]), roster_csv=roster, flagged_csv=flags)
    first = o.iloc[0]
    bad_flags = tmp_path / "f.csv"
    bad_flags.write_text("dataset,fly,fly_number,FLY-State(1, 0, -1),comment\n"
                         f"{first['dataset']},{first['batch']},{first['fly_number']},0,dead\n")
    with pytest.raises(js.RosterError, match="flagged flies"):
        js.check_roster(o, roster_csv=roster, flagged_csv=bad_flags)
    with pytest.raises(js.RosterError, match="phases other than testing"):
        js.check_roster(pd.concat([o, o.head(1).assign(phase="pretest")]), roster_csv=roster, flagged_csv=flags)


def test_crosscheck_scores_agrees_trial_by_trial_and_never_overwrites():
    o = _oct3()
    scores, before = july_scores_for(o), o.copy()
    x = js.crosscheck_scores(o, scores)
    assert list(x.columns) == list(js.CROSSCHECK_COLUMNS) and len(x) == 344 and x["match"].all()
    assert x["trial_key"].tolist() == o["trial_key"].tolist()
    assert set(x["score_source"]) == {"production", "3oct_july_rescore"}   # the layer's sources, unchanged
    assert (x["odor_layer"] == x["odor_t"]).all() and "isoamylacetate-1" in set(x["odor_t"])
    pd.testing.assert_frame_equal(o, before)                              # the layer rows are never changed
    with pytest.raises(js.CrosscheckError, match="missing from T's scores") as e:
        js.crosscheck_scores(o, scores.iloc[1:])
    assert len(e.value.table) == 344 and (~e.value.table["match"].astype(bool)).sum() == 1
    bad = scores.copy()
    bad.loc[bad.index[5], "score"] += 1
    with pytest.raises(js.CrosscheckError, match="disagree") as e:
        js.crosscheck_scores(o, bad)
    assert (~e.value.table["match"].astype(bool)).sum() == 1
    with pytest.raises(js.CrosscheckError, match="without a layer trial"):
        js.crosscheck_scores(o, pd.concat([scores, scores.head(1).assign(fly_number="9")]))
    with pytest.raises(ValueError, match="no finite layer score"):
        js.crosscheck_scores(o.assign(score=o["score"].mask(o.index == 0)), scores)
