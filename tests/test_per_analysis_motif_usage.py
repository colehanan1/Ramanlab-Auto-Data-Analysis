import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import motif_usage as mu
from per_analysis import motifs

POOLED = "all shared odors"


@pytest.fixture(autouse=True)
def _windows():                                                                # masks come from the real cd.window_of
    mu.window_masks.cache_clear()
    yield
    mu.window_masks.cache_clear()


def _trials(*spec):
    """(cohort, n_flies, n_trials, phase, odor_dur_s, odors) -> one row per trial.

    odor_dur_s is the measured duration, which P must ignore. Batches nest in group (two flies each), as in 3Oct July.
    """
    rows = []
    for cohort, n_flies, n_trials, phase, odor_dur_s, odors in spec:
        for f in range(n_flies):
            group = "unstarved" if cohort == "sensitivity" else ("trained" if f % 2 else "control")
            for k in range(n_trials):
                rows.append(dict(cohort=cohort, fly_id=f"{cohort}-{f}", phase=phase, odor_dur_s=odor_dur_s,
                                 odor=odors[k % len(odors)], group=group, dataset=cohort,
                                 batch=f"{cohort}-{group}-b{f // 4}"))
    return pd.DataFrame(rows)


def test_window_masks_follow_window_of_and_the_usable_range():
    w10, w30 = mu.window_masks(10.0), mu.window_masks(30.0)
    assert {k: int(v.sum()) for k, v in w10.items()} == dict(pre_3s=120, before=310, onset_0_3=120, during=280,
                                                             after=910, during_3_10=280)
    assert int(w30["during"].sum()) == 1080 and int(w30["after"].sum()) == 110 and int(w30["during_3_10"].sum()) == 280
    assert not any(v[:motifs.EDGE_FRAMES].any() or v[-motifs.EDGE_FRAMES:].any() for v in w30.values())


def test_states_keep_3oct_separate_and_split_sensitivity_three_ways():          # Review Focus 3
    t = pd.DataFrame(dict(cohort=["odor10sp", "sensitivity", "sensitivity", "3oct_july"],
                          phase=["testing", "pretest", "testing", "testing"]))
    st = mu.states(t)
    labels = [s.label for s, _ in st]
    assert labels == [cd.COHORTS["odor10sp"].label, *(cd.SENSITIVITY_SET_LABELS[w] for w in cd.SENSITIVITY_SETS),
                      cd.COHORTS["3oct_july"].label]
    assert [m.tolist() for _, m in st] == [[True, False, False, False], [False, True, False, False],
                                           [False, False, True, False], [False, True, True, False],
                                           [False, False, False, True]]
    assert [s.family for s, _ in st] == ["starved", "unstarved", "unstarved", "unstarved", "3oct_july"]
    assert [s.sensitivity_set for s, _ in st] == [None, "pre", "post", "pooled", None]
    assert labels[-1] == "Starved · 3Oct July (old glue)" and len(set(labels)) == 5


def test_window_usage_shares_and_the_labelled_minimum():
    t = _trials(("odor10sp", 1, 2, "testing", 10.0, ["IAA"]))
    lab = np.full((2, 1800), -1, np.int16)
    lab[0, 280:400] = 0; lab[0, 400:460] = 1; lab[0, 460:520] = 0
    lab[1, 280:400] = 1; lab[1, 400:450] = 0                                  # onset window: 50 of 120 labelled
    wu = mu.window_usage(lab, 2, t).set_index(["trial_row", "window"])
    assert wu.loc[(0, "pre_3s"), ["m0", "m1"]].tolist() == [1.0, 0.0]
    assert wu.loc[(0, "onset_0_3"), ["m0", "m1"]].tolist() == [0.5, 0.5]
    assert not wu.loc[(1, "onset_0_3"), "ok"] and np.isnan(wu.loc[(1, "onset_0_3"), "m0"])
    assert wu.loc[(1, "onset_0_3"), "n_labelled"] == 50 and wu.loc[(1, "onset_0_3"), "n_frames"] == 120


def test_window_usage_uses_the_cohort_nominal_odor_duration():                  # Review Focus 2
    t = _trials(("sensitivity", 1, 1, "testing", 0.025, ["paraffin"]))         # a click logged one frame
    n = mu.window_usage(np.zeros((1, 1800), np.int16), 1, t).set_index("window")["n_frames"]
    assert cd.COHORTS["sensitivity"].odor_s == 30.0
    assert (n["onset_0_3"], n["during"], n["after"]) == (120, 1080, 110)


def test_primary_runs_starved_and_the_three_sensitivity_sets_within_flies():
    t = _trials(("odor10sp", 10, 3, "testing", 10.0, ["IAA", "HEX"]),
                ("sensitivity", 10, 3, "pretest", 30.0, ["IAA", "HEX"]),
                ("sensitivity", 10, 3, "testing", 30.0, ["IAA", "HEX"]),
                ("3oct_july", 6, 3, "testing", 30.0, ["IAA"]))
    lab = np.full((len(t), 1800), -1, np.int16)
    lab[:, 280:400] = 1                                                        # the 3 s before: motif 1
    rise = t.cohort.eq("odor10sp") | (t.cohort.eq("sensitivity") & t.phase.eq("testing"))
    lab[:, 400:520] = np.where(rise.to_numpy()[:, None], 0, 1)                # onset: motif 0, but not in the pre-test
    wu = mu.window_usage(lab, 3, t)
    r = mu.onset_vs_before(wu, t, stable=[0, 1], n_perm=2000, n_boot=200)
    x = r.set_index(["state", "motif"])
    starved, july = cd.COHORTS["odor10sp"].label, cd.COHORTS["3oct_july"].label
    pre, post, pooled = (cd.SENSITIVITY_SET_LABELS[w] for w in ("pre", "post", "pooled"))
    assert x.loc[(starved, 0), "diff"] == pytest.approx(1.0) and x.loc[(starved, 0), "p"] < 0.01
    assert x.loc[(starved, 1), "diff"] == pytest.approx(-1.0) and x.loc[(starved, 0), "n_flies"] == 10
    assert x.loc[(pre, 0), "diff"] == 0 and not x.loc[(pre, 0), "p"] < 0.05
    assert x.loc[(post, 0), "diff"] == pytest.approx(1.0) and x.loc[(post, 0), ["n_trials", "n_flies"]].tolist() == [30, 10]
    assert x.loc[(pooled, 0), "diff"] == pytest.approx(0.5) and x.loc[(pooled, 0), "n_trials"] == 60
    for fam, n in (("starved", 2), ("unstarved", 6)):                         # one Holm per family
        rows = r[r.family == fam]
        assert len(rows) == n and np.allclose(rows.p_holm, fs.holm(rows.p.to_numpy()), equal_nan=True)
    assert x.loc[(july, 0), "status"] == "underpowered (n = 6 flies, 18 trials)" and np.isnan(x.loc[(july, 0), "p"])
    assert r.loc[r.family != "3oct_july", "primary"].all() and not r.loc[r.family == "3oct_july", "primary"].any()
    assert set(r.motif) == {0, 1}                                              # unstable motif 2 is not tested
    assert mu.onset_vs_before(wu, t, stable=[]).empty


def test_contrasts_run_every_sensitivity_set_with_a_control_only_check():
    t = _trials(("odor10sp", 10, 2, "testing", 10.0, ["IAA", "HEX"]),
                ("sensitivity", 10, 3, "pretest", 30.0, ["IAA", "HEX", "BEN"]),
                ("sensitivity", 10, 3, "testing", 30.0, ["IAA", "HEX", "BEN"]))
    lab = np.zeros((len(t), 1800), np.int16)
    lab[t.group.eq("trained").to_numpy()] = 1                                 # trained flies: motif 1 only
    c = mu.contrasts(mu.window_usage(lab, 2, t), t, 2, n_perm=200, n_boot=100)
    sv = c[c.comparison == "odor10sp_vs_unstarved"]
    assert set(sv.sensitivity_set) == set(cd.SENSITIVITY_SETS) and set(sv.odor) == {"IAA", "HEX", POOLED}
    assert set(sv.window) == {"before", "onset_0_3", "during_3_10", "shift_onset_minus_before"}
    cell = sv[(sv.odor == POOLED) & (sv.window == "before") & (sv.motif == 0)].set_index("sensitivity_set")
    cell = cell.loc[["pre", "post", "pooled"]]
    assert cell.n_trials_a.tolist() == [20, 20, 20] and cell.n_trials_b.tolist() == [20, 20, 40]
    assert (cell.n_flies_b == 10).all() and (cell.usage_a == 0.5).all()
    ctl = c[(c.comparison == "odor10sp_control_vs_unstarved") & (c.odor == POOLED) & (c.window == "before")
            & (c.motif == 0)]
    assert set(ctl.sensitivity_set) == set(cd.SENSITIVITY_SETS)               # side a = control flies only
    assert (ctl.usage_a == 1.0).all() and (ctl.n_flies_a == 5).all() and (ctl.n_trials_a == 10).all()
    assert (c.comparison == "trained_vs_control · odor10sp").any() and (c.perm_unit == "fly").all()
    assert np.allclose(c.p_holm, fs.holm(c.p.to_numpy()), equal_nan=True)    # one Holm over the whole table


def test_pooled_odor_contrast_is_odor_stratified():
    t = _trials(("odor10sp", 10, 4, "testing", 10.0, ["IAA", "IAA", "IAA", "HEX"]),
                ("sensitivity", 10, 4, "testing", 30.0, ["IAA", "HEX", "HEX", "HEX"]))
    lab = np.repeat(np.where(t.odor.eq("IAA"), 0, 1).astype(np.int16)[:, None], 1800, axis=1)
    c = mu.contrasts(mu.window_usage(lab, 2, t), t, 2, n_perm=500, n_boot=200)
    row = c[(c.comparison == "odor10sp_vs_unstarved") & (c.sensitivity_set == "post") & (c.odor == POOLED)
            & (c.window == "before") & (c.motif == 0)].iloc[0]
    assert row.usage_a == pytest.approx(0.75) and row.usage_b == pytest.approx(0.25)    # only the odor mix differs
    assert row["diff"] == pytest.approx(0.0) and (row.diff_lo, row.diff_hi) == (pytest.approx(0.0), pytest.approx(0.0))
    assert row.status == "ok" and row.p > 0.5
    assert not (c.sensitivity_set == "pre").any()                              # no pre-test rows: no pre set rows


def test_3oct_trained_vs_control_permutes_whole_batches(monkeypatch):
    t = _trials(("odor10sp", 10, 2, "testing", 10.0, ["IAA", "HEX"]),
                ("sensitivity", 10, 2, "testing", 30.0, ["IAA", "HEX"]),
                ("3oct_july", 24, 3, "testing", 30.0, ["IAA"]))
    units, real = [], fs.fly_perm_test
    monkeypatch.setattr(fs, "fly_perm_test", lambda v, u, lab, **kw: units.append(set(u)) or real(v, u, lab, **kw))
    lab = np.random.default_rng(0).integers(0, 2, (len(t), 1800)).astype(np.int16)
    c = mu.contrasts(mu.window_usage(lab, 2, t), t, 2, n_perm=200, n_boot=50, n_perm_mdd=200)
    j = t[t.cohort.eq("3oct_july")]
    batches, flies = set(j.dataset + "/" + j.batch), set(j.fly_id)
    assert any(u <= batches for u in units) and not any(u <= flies for u in units)
    tc = c[c.comparison == "trained_vs_control · 3oct_july"]
    assert (tc.perm_unit == "batch").all() and (tc.n_batches_a == 6).all() and (tc.n_batches_b == 6).all()
    assert (tc.note == mu.BATCH_NOTE).all() and mu.BATCH_NOTE == "batch-level permutation (batch-confounded)"
    pooled = tc[tc.odor == POOLED]
    assert len(pooled) and np.isfinite(pooled.mdd).all() and (pooled.mdd > 0).all()
    assert tc.loc[tc.odor != POOLED, "mdd"].isna().all()
    assert (c.loc[c.comparison != "trained_vs_control · 3oct_july", "perm_unit"] == "fly").all()


def test_mdd_batch_is_the_smallest_detectable_shift():
    v = np.random.default_rng(0).normal(0, 1, 60)
    units, labels = np.repeat([f"b{i}" for i in range(12)], 5), np.where(np.arange(60) < 30, "a", "b")
    a = labels == "a"
    d = mu.mdd_batch(v, units, labels, n_perm=500)
    centred = np.where(a, v + (v[~a].mean() - v[a].mean()), v)               # observed statistic moved to 0
    p = lambda s: fs.fly_perm_test(np.where(a, centred + s, centred), units, labels, n_perm=500, seed=0)
    assert 0 < d < np.inf and p(d) < 0.05 and p(0.0) >= 0.05 and p(0.9 * d) >= 0.05
    assert mu.mdd_batch(3 * v, units, labels, n_perm=500) == pytest.approx(3 * d, rel=1e-3)


def test_transitions_count_touching_runs_and_detect_a_planted_change():
    t = _trials(("odor10sp", 12, 2, "testing", 10.0, ["IAA"]))
    lab = np.full((len(t), 1800), -1, np.int16)
    lab[:, 100:200], lab[:, 200:300] = 0, 1                                   # 0 -> 1 at -5 s: before
    lab[:, 400:500], lab[:, 500:600] = 0, 2                                   # 0 -> 2 at +2.5 s: odor
    lab[:, 600:610] = 1                                                       # 2 -> 1 at +5 s: odor
    lab[:, 650:700] = 2                                                       # after a gap: not a transition
    tr, tests = mu.transitions(lab, t, 3, n_perm=500)
    cnt = tr.set_index(["window", "from_motif", "to_motif"])["count"]
    assert cnt[("before", 0, 1)] == 24 and cnt[("odor", 0, 2)] == 24 and cnt[("odor", 2, 1)] == 24
    assert cnt.get(("odor", 1, 2), 0) == 0
    row = tests.iloc[0]
    assert (row.n_transitions_before, row.n_transitions_odor, row.status) == (24, 48, "ok") and row.p < 0.02


def test_usage_over_time_pools_trials_per_bin():
    t = _trials(("odor10sp", 8, 3, "testing", 10.0, ["IAA"]))
    lab = np.full((len(t), 1800), -1, np.int16)
    lab[:12, 400:410] = 0
    lab[12:, 400:410] = 1                                                     # bin [0, 0.25) s
    lab[0, 410:414] = 0                                                       # 4 of 10 frames: under 50 %
    u = mu.usage_over_time(lab, t, 2, n_boot=50).set_index(["state", "motif", "t_s"])
    s = cd.COHORTS["odor10sp"].label
    assert len(u.loc[(s, 0)]) == 162 and u.loc[(s, 0)].index.min() == pytest.approx(-7.625)
    assert u.loc[(s, 0, 0.125), "usage"] == pytest.approx(0.5) and u.loc[(s, 0, 0.125), "n_trials"] == 24
    assert u.loc[(s, 0, 0.375), "n_trials"] == 0 and np.isnan(u.loc[(s, 0, 0.375), "usage"])
