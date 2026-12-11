"""Review set the user checks before the tuck detector is frozen."""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis import tuck_review as tr


def _trial(i, **kw):
    base = dict(fly_id=f"D/b{i % 9}/fly1", dataset="D", batch=f"b{i % 9}", fly_number="1",
                trial_label=f"testing_{i % 10 + 1}_odor", phase="testing", trial_num=i % 10 + 1,
                kind="tuck", onset_s=31.0, depth_eu=0.30, at_rest_before=True, reject_reason="",
                strict=True, user_score=np.nan, model_score=np.nan)
    return {**base, **kw, "trial_key": f"t{i}"}


def _events():
    rows = [_trial(i) for i in range(30)]                                        # clear tucks
    rows += [_trial(100 + i, kind="rejected", reject_reason=r, depth_eu=0.12)
             for i, r in enumerate(["glitch", "slow_drift", "per_return", "toward_anchor_extension"] * 6)]
    rows += [_trial(200 + i, depth_eu=0.11) for i in range(20)]                  # shallow tucks
    rows += [_trial(300, strict=False, depth_eu=0.07)]                           # loose-only near miss
    rows += [_trial(301, kind="none", user_score=-1)]                            # user -1, no tuck found
    rows += [_trial(302, user_score=0)]                                          # tuck, user said 0
    return pd.DataFrame(rows)


def test_groups_balanced():
    rs = tr.pick_review_set(_events(), n_per_group=15, seed=0)
    assert rs.groupby("group").size().to_dict() == {"clear": 15, "not_tuck": 15, "questionable": 15}
    assert rs["trial_key"].is_unique


def test_groups_short_without_error():
    rs = tr.pick_review_set(_events().head(5), n_per_group=15, seed=0)
    assert len(rs) == 5


def test_disagreements_and_near_misses_are_questionable():
    rs = tr.pick_review_set(_events(), n_per_group=15, seed=0).set_index("trial_key")
    for k in ("t300", "t301", "t302"):
        assert rs.loc[k, "group"] == "questionable"
    assert rs.loc["t301", "my_call"] == "no tuck"


def test_not_tuck_spreads_reasons():
    rs = tr.pick_review_set(_events(), n_per_group=15, seed=0)
    assert rs.loc[rs["group"] == "not_tuck", "reject_reason"].nunique() == 4


def test_label_join_no_nan_crossmatch():
    trials = pd.DataFrame(dict(dataset=["D", "D"], fly=["b1", "b1"], fly_number=["1", "1"],
                               trial_label=["testing_3_citral-1", "lightonly"]))
    labels = pd.DataFrame(dict(dataset=["D"], fly=["b1"], fly_number=[1], trial_label=["testing_3"],
                               user_score=[-1]))
    out = tr.join_labels(trials, labels, "user_score")
    assert out["user_score"].tolist()[0] == -1 and np.isnan(out["user_score"].tolist()[1])


def test_csv_columns_and_empty_verdict(tmp_path):
    rs = tr.pick_review_set(_events(), n_per_group=2, seed=0)
    rs["trace_png"], rs["clip_mp4"] = "a.png", "a.mp4"
    _, csv = tr.write_review(rs, tmp_path)
    got = pd.read_csv(csv)
    assert list(got.columns[:7]) == ["item", "group", "my_call", "reason", "user_score", "user_verdict", "user_comment"]
    assert got["user_verdict"].isna().all()


def test_disagreements_capped_so_other_kinds_fit():
    ev = _events()
    extra = pd.DataFrame([_trial(400 + i, kind="none", user_score=-1) for i in range(20)])
    rs = tr.pick_review_set(pd.concat([ev, extra], ignore_index=True), n_per_group=15, seed=0)
    q = rs[rs["group"] == "questionable"]
    assert (q["reason"].str.contains("you scored this -1")).sum() <= 4
    assert "t300" in set(q["trial_key"])                       # the near miss still gets in


def test_no_tuck_disagreement_shows_its_best_near_miss():
    ev = pd.DataFrame([_trial(500, kind="none", user_score=-1, onset_s=30.1),
                       _trial(500, kind="tuck", strict=False, depth_eu=0.06, onset_s=33.3, user_score=-1)])
    rs = tr.pick_review_set(ev, n_per_group=15, seed=0)
    assert rs["onset_s"].tolist() == [33.3]


def test_clear_tucks_half_during_odor():
    rows = [_trial(i, onset_s=60.0) for i in range(20)] + [_trial(50 + i, onset_s=31.0) for i in range(20)]
    ev = pd.DataFrame(rows).assign(odor_on_s=30.1, odor_off_s=40.1)
    rs = tr.pick_review_set(ev, n_per_group=10, seed=0)
    c = rs[rs["group"] == "clear"]
    assert (c["onset_s"] < 42.1).sum() >= 5


def test_not_tuck_at_most_three_light_only():
    rows = [_trial(600 + i, kind="rejected", reject_reason="toward_anchor_extension",
                   trial_label="testing_10_lightonly") for i in range(20)]
    rows += [_trial(700 + i, kind="rejected", reject_reason="glitch") for i in range(20)]
    rs = tr.pick_review_set(pd.DataFrame(rows), n_per_group=15, seed=0)
    nt = rs[rs["group"] == "not_tuck"]
    assert nt["trial_label"].str.contains("lightonly").sum() <= 3


def test_review_shows_tuck_duration(tmp_path):
    rs = tr.pick_review_set(_events(), n_per_group=2, seed=0)
    rs["trace_png"], rs["clip_mp4"] = "a.png", "a.mp4"
    rs["duration_s"] = 12.5
    page, csv = tr.write_review(rs, tmp_path)
    assert (pd.read_csv(csv)["duration_s"] == 12.5).all()
    assert '"duration_s": 12.5' in page.read_text()


def test_clip_window_covers_the_whole_tuck_plus_margins():
    assert tr.clip_window(30.0, 25.0, 70.0) == (25.0, 63.0)        # 5 s before, 8 s after it ends


def test_clip_window_minimum_length_and_trial_edges():
    assert tr.clip_window(2.0, np.nan, 70.0) == (0.0, 20.0)         # no duration: 20 s from the start
    assert tr.clip_window(66.0, 1.0, 70.0) == (50.0, 70.0)          # near the end: slide back to keep 20 s


def test_clip_window_caps_very_long_events():
    a, b = tr.clip_window(10.0, 200.0, 300.0)
    assert a == 5.0 and b - a == 75.0


def test_rewriting_the_review_keeps_verdicts_already_marked(tmp_path):
    rs = tr.pick_review_set(_events(), n_per_group=2, seed=0)
    rs["trace_png"], rs["clip_mp4"] = "a.png", "a.mp4"
    _, csv = tr.write_review(rs, tmp_path)
    got = pd.read_csv(csv).astype({"user_verdict": object, "user_comment": object})
    got.loc[0, ["user_verdict", "user_comment"]] = ["tuck", "long one"]
    got.to_csv(csv, index=False)
    _, csv = tr.write_review(rs, tmp_path)
    again = pd.read_csv(csv)
    assert again.loc[0, "user_verdict"] == "tuck" and again.loc[0, "user_comment"] == "long one"
    assert again["user_verdict"].notna().sum() == 1


def test_review_page_embeds_each_item_for_the_marking_gui(tmp_path):
    import json, re
    rs = tr.pick_review_set(_events(), n_per_group=2, seed=0)
    rs["trace_png"], rs["clip_mp4"] = "a.png", "a.mp4"
    rs["clip_start_s"], rs["layout"] = 25.0, json.dumps([[0.1, 0.6, 0.1, 0.9, 0.0, 70.0]])
    page, csv = tr.write_review(rs, tmp_path)
    data = json.loads(re.search(r'<script id="items" type="application/json">(.*?)</script>', page.read_text(), re.S).group(1))
    assert len(data) == len(rs) and {"item", "clip_mp4", "clip_start_s", "layout", "my_call"} <= set(data[0])
    assert data[0]["layout"] == [[0.1, 0.6, 0.1, 0.9, 0.0, 70.0]]


def test_round2_picks_clear_tucks_and_big_rejects_from_new_trials_only():
    from per_analysis.tuck_review import pick_round2
    rows = []
    for f in range(12):
        for t in range(4):
            key = f"fly{f}/testing_{t}"
            rows.append(dict(trial_key=key, fly_id=f"fly{f}", tuck=True, reject_reason="", depth_eu=0.4,
                             onset_s=31.0, duration_s=5.0))
            rows.append(dict(trial_key=key, fly_id=f"fly{f}", tuck=False, reject_reason="not_flat_before",
                             depth_eu=0.3, onset_s=50.0, duration_s=3.0))
            rows.append(dict(trial_key=key, fly_id=f"fly{f}", tuck=False, reject_reason="small",
                             depth_eu=0.13, onset_s=60.0, duration_s=1.0))
    ev = pd.DataFrame(rows)
    out = pick_round2(ev, exclude={"fly0/testing_0"}, n_tuck=20, n_reject=8, per_fly=2, seed=0)
    assert "fly0/testing_0" not in set(out["trial_key"])
    assert out["trial_key"].is_unique
    assert (out["group"] == "clear").sum() == 20 and (out["group"] == "not_tuck").sum() == 8
    assert out.groupby(["group", "fly_id"]).size().max() <= 2
    rej = out[out["group"] == "not_tuck"]
    assert (rej["depth_eu"] >= 0.25).all()          # only big drops: the hard negatives
    assert set(out["my_call"]) == {"tuck", "no tuck"}
