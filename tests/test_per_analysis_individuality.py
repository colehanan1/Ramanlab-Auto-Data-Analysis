import numpy as np, pandas as pd, pytest
from per_analysis import coupling_data as cd, individuality as ind
from _individuality_fixtures import make_trials_and_traces


def _traces(**sig):
    base = {k: np.zeros((1, cd.N_FRAMES), np.float32) for k in ind.TRACE_SIGNALS}
    base.update(sig); base["keys"] = np.array(["k0"]); base["t"] = cd.T
    return base


def _measures(**kw):
    return ind.build_measures(*make_trials_and_traces(**kw))


def test_window_measures_fraction_counts_only_tracked_frames():
    mv = np.zeros((1, cd.N_FRAMES), np.float32); mv[0, :100] = 1
    sp = np.ones((1, cd.N_FRAMES), np.float32); sp[0, 300:400] = np.nan
    m = ind.window_measures(_traces(abd_moving=mv, abd_speed=sp)).iloc[0]
    assert m["pre_frac_moving"] == pytest.approx(100 / 300) and m["pre_finite"] == pytest.approx(0.75)


def test_window_measures_nan_when_under_half_tracked():
    sp = np.ones((1, cd.N_FRAMES), np.float32); sp[0, :240] = np.nan        # 60 % of the pre window
    m = ind.window_measures(_traces(abd_speed=sp)).iloc[0]
    assert m[["pre_frac_moving", "pre_abd_speed", "evoked_abd_change"]].astype(float).isna().all()


def test_window_measures_evoked_change_uses_first_10_s_of_odor():
    sp = np.full((1, cd.N_FRAMES), 5.0, np.float32); sp[0, 400:800] = 25; sp[0, 800:] = 100
    assert ind.window_measures(_traces(abd_speed=sp)).iloc[0]["evoked_abd_change"] == pytest.approx(20.0)


def test_window_measures_tip_sd():
    dist = np.zeros((1, cd.N_FRAMES), np.float32); dist[0, :400] = np.tile([0.0, 2.0], 200)
    assert ind.window_measures(_traces(abd_dist=dist)).iloc[0]["pre_tip_sd"] == pytest.approx(1.0012523, rel=1e-6)


def test_build_measures_blanks_abdomen_without_has_abdomen_and_casts_binaries():
    trials, traces = make_trials_and_traces(seed=0)
    m = ind.build_measures(trials, traces)
    assert len(m) == len(trials)
    assert (~m["has_abdomen"]).any() and m.loc[~m["has_abdomen"], list(ind.WINDOW_MEASURES)].isna().all().all()
    assert m["responded"].dtype == float and set(m["responded"].dropna()) <= {0.0, 1.0}


def test_batch_id_is_unique_across_datasets():
    shared = _measures(seed=0).query("batch == 'november_24_batch_1'")
    assert shared["dataset"].nunique() == 2 and shared["batch_id"].nunique() == 2


def test_build_measures_names_missing_columns():
    trials, traces = make_trials_and_traces(seed=0)
    with pytest.raises(KeyError, match="rest_per_eu"):
        ind.build_measures(trials.drop(columns="rest_per_eu"), traces)


def test_eligible_drops_flies_with_few_trials_and_nan_binary_rows():
    df = pd.DataFrame({"fly_id": ["a"] * 4 + ["b"] * 4, "responded": [1, 0, 1, np.nan, 1, 0, 1, 0.]})
    out = ind.eligible(df, "responded")
    assert set(out["fly_id"]) == {"b"} and out["responded"].notna().all()


def test_is_powered_and_mean_powered_floors():
    def rows(n_flies, n_trials):
        return pd.DataFrame({"fly_id": np.repeat(np.arange(n_flies), n_trials).astype(str),
                             "pre_frac_moving": 0.5, "responded": 1.0})
    assert not ind.is_powered(rows(7, 9), "pre_frac_moving")
    assert ind.is_powered(rows(8, 4), "pre_frac_moving")
    assert not ind.is_powered(rows(8, 2), "pre_frac_moving")        # flies with < 4 trials do not count
    few = rows(8, 4).assign(responded=0.0); few.loc[:14, "responded"] = 1.0      # 15 events
    assert not ind.is_powered(few, "responded")
    assert ind.mean_powered(rows(8, 3), "pre_frac_moving") and not ind.mean_powered(rows(8, 2), "pre_frac_moving")
    assert not ind.mean_powered(rows(7, 9), "pre_frac_moving") and ind.mean_powered(few, "responded")   # no repeats, no events


def test_analysis_sets_keep_cohorts_apart_and_name_every_pair():
    sets, pairs = ind.analysis_sets(_measures(seed=0, with_3oct=True))
    own = [k for k in sets if not ind.is_contrast(k)]
    assert own == ["odor10sp", *(f"sensitivity:{w}" for w in cd.SENSITIVITY_SETS), "3oct_july"]
    assert all(sets[k]["cohort"].nunique() == 1 for k in own)
    assert {(p["cohort"], p["which"], p["starved_label"]) for p in pairs} == {
        (c, w, s) for c in ("odor10sp", "3oct_july") for w in cd.SENSITIVITY_SETS
        for s in ("trained + control", "control only")}
    for p in pairs:                                          # the masks select rows; grouping is by cohort
        assert set(sets[p["starved"]]["cohort"]) == {p["cohort"]}
        assert set(sets[p["unstarved"]]["cohort"]) == {"sensitivity"}


def test_sensitivity_three_ways_come_from_the_branch_0_selector(monkeypatch):
    m = _measures(seed=0, with_3oct=True)
    seen = []
    for name in ("sensitivity_set_mask", "contrast_set_mask"):
        def spy(trials, which, *a, _real=getattr(cd, name), _name=name, **k):
            seen.append((_name, which))
            return _real(trials, which, *a, **k)
        monkeypatch.setattr(cd, name, spy)
    sets, _ = ind.analysis_sets(m)
    for name in ("sensitivity_set_mask", "contrast_set_mask"):
        assert {w for n, w in seen if n == name} == set(cd.SENSITIVITY_SETS)
    for w, phases in cd.SENSITIVITY_SETS.items():
        assert set(sets[f"sensitivity:{w}"]["phase"]) == set(phases)
        assert sets[f"sensitivity:{w}"]["trial_key"].tolist() == m.loc[cd.sensitivity_set_mask(m, w), "trial_key"].tolist()
        for c in ("odor10sp", "3oct_july"):
            assert set(sets[f"contrast:{c}:{w}:unstarved"]["phase"]) == set(phases)
            assert set(sets[f"contrast:{c}:{w}:starved"]["phase"]) == {"testing"}     # no pre-test: always testing


def test_contrast_sets_keep_only_shared_odors():
    sets, pairs = ind.analysis_sets(_measures(seed=0, with_3oct=True))
    for w in cd.SENSITIVITY_SETS:
        u3 = set(sets[f"contrast:3oct_july:{w}:unstarved"]["odor"])
        assert "paraffinoil-100" not in u3 and "isoamylacetate-1" in u3      # no paraffin in July; acv is IAA (F1)
        assert u3 == set(sets[f"contrast:3oct_july:{w}:starved"]["odor"])
        assert "paraffinoil-100" in set(sets[f"contrast:odor10sp:{w}:unstarved"]["odor"])
        assert set(sets[f"contrast:odor10sp:{w}:control"]["group"]) == {"control"}
        p = next(p for p in pairs if (p["cohort"], p["which"]) == ("3oct_july", w))
        assert p["shared_odors"] == sorted(u3)


def test_set_labels_name_glue_once_and_use_the_branch_0_wording():
    sets, _ = ind.analysis_sets(_measures(seed=0, with_3oct=True))
    assert all(ind.set_label(k).count("glue") == 1 for k in sets)
    assert "new glue" in ind.set_label("odor10sp") and "old glue" in ind.set_label("3oct_july")
    for w, label in cd.SENSITIVITY_SET_LABELS.items():
        assert label in ind.set_label(f"sensitivity:{w}") and label in ind.set_label(f"contrast:odor10sp:{w}:unstarved")
    assert "control only" in ind.set_label("contrast:odor10sp:pre:control")
    assert "trained + control" in ind.set_label("contrast:3oct_july:post:starved")


def test_per_only_fly_counts_for_per_measures_only():
    s = ind.analysis_sets(_measures(seed=0, with_3oct=True))[0]["3oct_july"]
    per_only = s.groupby("fly_id")["has_abdomen"].any().loc[lambda x: ~x].index.tolist()
    assert len(per_only) == 1                                # the fixture's ABDOMEN_UNUSABLE-style fly
    assert per_only[0] not in set(ind.eligible(s, "pre_frac_moving")["fly_id"])
    assert per_only[0] in set(ind.eligible(s, "responded")["fly_id"])
    assert ind.is_powered(s, "pre_frac_moving")             # the other 11 flies still make a powered cell


def test_fly_means_ranks_and_t_interval():
    df = pd.DataFrame({"fly_id": ["a"] * 4 + ["b"] * 4, "batch_id": "x/b", "dataset": "x",
                       "pre_frac_moving": [0.2, 0.4, 0.6, 0.8, 0.0, 0.1, 0.0, 0.1]})
    fm = ind.fly_means(df, "pre_frac_moving").set_index("fly_id")
    assert fm.loc["a", "mean"] == pytest.approx(0.5) and fm.loc["a", "rank"] == 1
    assert fm.loc["a", "ci_lo"] == pytest.approx(0.0891479, abs=1e-6)
    assert fm.loc["a", "ci_hi"] == pytest.approx(0.9108521, abs=1e-6)
