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


def _sets(**kw):
    return ind.analysis_sets(_measures(**kw))[0]


def test_repeatability_cell_continuous_finds_planted_fly_effect():
    c = ind.repeatability_cell(_sets(seed=1)["odor10sp"], "pre_frac_moving", n_boot=50, n_perm=99, seed=0)
    assert (c["kind"], c["stat"], c["powered"]) == ("continuous", "R_adj", True)
    assert c["estimate"] > 0.3 and c["p_perm"] <= 0.05 and c["ci_lo"] < c["ci_hi"]
    assert np.isfinite([c["unadj"], c["v_fly"], c["v_batch"], c["v_resid"]]).all()
    assert c["n_flies"] >= 20 and len(c["cat_lo"]) == c["n_flies"]


def test_repeatability_cell_binary_uses_icc1_and_overdispersion():
    c = ind.repeatability_cell(_sets(seed=1)["sensitivity:pooled"], "responded", n_boot=50, n_perm=99, seed=0)
    assert (c["kind"], c["stat"]) == ("binary", "ICC1") and np.isfinite(c["disp_ratio"])
    assert np.isnan(c["v_fly"]) and np.isnan(c["unadj"])


def test_underpowered_cell_is_not_estimated():
    c = ind.repeatability_cell(_sets(seed=0, small_cohort="sensitivity")["sensitivity:pooled"], "pre_frac_moving",
                               n_boot=20, n_perm=19)
    assert not c["powered"] and np.isnan(c["estimate"]) and np.isnan(c["p_perm"])
    assert c["n_flies"] <= 6 and c["note"] == "underpowered"


def test_repeatability_cell_constant_measure_gives_nan_row():
    s = _sets(seed=0)["odor10sp"].assign(pre_frac_moving=0.0)
    c = ind.repeatability_cell(s, "pre_frac_moving", n_boot=20, n_perm=19)
    assert c["powered"] and np.isnan(c["estimate"]) and np.isnan(c["p_perm"]) and c["note"] == "no variance"


def test_assemble_holm_within_family_only():
    b = dict(kind="continuous", stat="R_adj", powered=True)
    cells = [dict(b, set="odor10sp", measure="pre_frac_moving", p_perm=0.01),
             dict(b, set="sensitivity:pre", measure="pre_frac_moving", p_perm=0.04),
             dict(b, set="sensitivity:post", measure="pre_frac_moving", p_perm=0.02),
             dict(b, set="sensitivity:pooled", measure="pre_frac_moving", p_perm=0.03),
             dict(b, set="odor10sp", measure="pre_abd_speed", p_perm=0.01),
             dict(b, set="odor10sp", measure="pre_tip_sd", p_perm=0.02),
             dict(b, set="sensitivity:pre", measure="pre_abd_speed", p_perm=0.03),
             dict(b, set="sensitivity:post", measure="pre_tip_sd", p_perm=np.nan, powered=False),
             dict(b, set="contrast:odor10sp:post:starved", measure="pre_frac_moving", p_perm=np.nan)]
    own = ["odor10sp", "sensitivity:pre", "sensitivity:post", "sensitivity:pooled"]
    raw = ind.assemble_repeatability(cells, own)
    assert list(raw.columns) == list(ind.REPEATABILITY_COLUMNS)
    t = raw.set_index(["set", "measure"])
    assert not t.index.get_level_values(0).map(ind.is_contrast).any()
    prim = t.xs("pre_frac_moving", level="measure")
    assert list(prim.index) == own and (prim["family"] == "primary").all()    # the three Sensitivity sets: one family
    assert prim["p_holm"].tolist() == pytest.approx([0.04, 0.06, 0.06, 0.06])
    assert t.loc[("odor10sp", "pre_abd_speed"), "p_holm"] == pytest.approx(0.03)
    assert t.loc[("odor10sp", "pre_tip_sd"), "p_holm"] == pytest.approx(0.04)
    assert t.loc[("sensitivity:pre", "pre_abd_speed"), "p_holm"] == pytest.approx(0.04)
    assert np.isnan(t.loc[("sensitivity:post", "pre_tip_sd"), "p_holm"])


def test_assemble_3oct_july_is_its_own_exploratory_family():
    b = dict(kind="continuous", stat="R_adj", powered=True)
    cells = [dict(b, set="odor10sp", measure="pre_frac_moving", p_perm=0.01),
             dict(b, set="sensitivity:pre", measure="pre_frac_moving", p_perm=0.02),
             dict(b, set="3oct_july", measure="pre_frac_moving", p_perm=0.001),
             dict(b, set="3oct_july", measure="pre_abd_speed", p_perm=0.02),
             dict(b, set="odor10sp", measure="pre_abd_speed", p_perm=0.03)]
    t = ind.assemble_repeatability(cells, ["odor10sp", "sensitivity:pre", "3oct_july"]).set_index(["set", "measure"])
    assert t.loc[("3oct_july", "pre_frac_moving"), "family"] == "3oct_exploratory"
    assert t.loc[("3oct_july", "pre_abd_speed"), "family"] == "3oct_exploratory"
    # primary family holds only odor10sp + sensitivity: 3Oct's tiny p does not enter it
    assert t.loc[("odor10sp", "pre_frac_moving"), "p_holm"] == pytest.approx(0.02)
    assert t.loc[("sensitivity:pre", "pre_frac_moving"), "p_holm"] == pytest.approx(0.02)
    # 3Oct's own Holm covers its two cells only
    assert t.loc[("3oct_july", "pre_frac_moving"), "p_holm"] == pytest.approx(0.002)
    assert t.loc[("3oct_july", "pre_abd_speed"), "p_holm"] == pytest.approx(0.02)
    assert t.loc[("odor10sp", "pre_abd_speed"), "family"] == "exploratory"


def test_starved_vs_unstarved_delta_from_independent_bootstraps():
    ok = dict(stat="R_adj", powered=True, v_fly=0.1, v_resid=0.2, n_trials=200, n_flies=40)
    cells = {("contrast:odor10sp:post:starved", "pre_frac_moving"): dict(ok, estimate=0.5, boot=list(np.linspace(0.4, 0.6, 101))),
             ("contrast:odor10sp:post:unstarved", "pre_frac_moving"): dict(ok, estimate=0.3, boot=list(np.linspace(0.2, 0.4, 101))),
             ("contrast:odor10sp:post:control", "pre_frac_moving"): dict(stat="R_adj", powered=False, estimate=np.nan,
                                                                          boot=[], n_trials=54, n_flies=6)}
    base = dict(unstarved="contrast:odor10sp:post:unstarved", cohort="odor10sp", which="post", shared_odors=["a", "b"])
    pairs = [dict(base, starved="contrast:odor10sp:post:starved", starved_label="trained + control"),
             dict(base, starved="contrast:odor10sp:post:control", starved_label="control only")]
    t = ind.starved_vs_unstarved(cells, pairs, measures=["pre_frac_moving"]).set_index("starved_label")
    assert t.loc["trained + control", "delta"] == pytest.approx(0.2)
    assert t.loc["trained + control", "ci_lo"] == pytest.approx(0.2) and t.loc["trained + control", "ci_hi"] == pytest.approx(0.2)
    assert t.loc["trained + control", "shared_odors"] == "a;b"
    assert (t["sens_set"] == "post").all() and (t["sens_set_label"] == cd.SENSITIVITY_SET_LABELS["post"]).all()
    assert np.isnan(t.loc["control only", "delta"]) and t.loc["control only", "note"] == "underpowered"


def test_starved_vs_unstarved_carries_all_three_variance_components_that_rebuild_R():
    """open-items fix 2026-12-12 r1: R_adj = v_fly / (v_fly + v_batch + v_resid), so the table needs the batch
    component of each side to say which component drives delta R.  The two sides get different components
    (the real rest_per_eu pre row: starved has batch variance, unstarved none) so a swapped or missing
    column cannot rebuild both estimates."""
    def side(v_fly, v_batch, v_resid, boot):
        return dict(stat="R_adj", powered=True, v_fly=v_fly, v_batch=v_batch, v_resid=v_resid, boot=boot,
                    estimate=v_fly / (v_fly + v_batch + v_resid), n_trials=300, n_flies=40)
    cells = {("contrast:sensitivity:pre:starved", "rest_per_eu"): side(0.198, 0.0128, 0.0179, [0.8, 0.9]),
             ("contrast:sensitivity:pre:unstarved", "rest_per_eu"): side(0.248, 0.0, 0.0078, [0.95, 0.97])}
    pairs = [dict(starved="contrast:sensitivity:pre:starved", unstarved="contrast:sensitivity:pre:unstarved",
                  starved_label="trained + control", cohort="odor10sp", which="pre", shared_odors=["a"])]
    row = ind.starved_vs_unstarved(cells, pairs, measures=["rest_per_eu"]).iloc[0]
    assert {"v_batch_starved", "v_batch_unstarved"} <= set(row.index)
    assert (row["v_batch_starved"], row["v_batch_unstarved"]) == pytest.approx((0.0128, 0.0))
    for side_ in ("starved", "unstarved"):
        v = [row[f"v_{c}_{side_}"] for c in ("fly", "batch", "resid")]
        assert v[0] / sum(v) == pytest.approx(row[f"estimate_{side_}"], abs=1e-12), side_


def test_cohort_means_pool_trials_not_fly_means():
    df = pd.DataFrame({"fly_id": np.repeat([f"f{i}" for i in range(8)], [4] * 4 + [12] * 4), "odor": "a",
                       "batch_id": "d/b", "dataset": "d", "pre_frac_moving": np.r_[np.ones(16), np.zeros(48)]})
    row = ind.cohort_means({"odor10sp": df}, measures=["pre_frac_moving"]).iloc[0]
    assert row["odor"] == "pooled" and row["mean"] == pytest.approx(0.25)     # fly-mean average = 0.5
    assert (row["n_trials"], row["n_flies"]) == (64, 8)


def test_cohort_means_per_odor_rows_pool_trials_and_apply_the_floor():
    fly = np.r_[np.repeat([f"f{i}" for i in range(4)], 4), [f"f{i}" for i in range(4, 8)],   # odor a: 20 trials, 8 flies
                np.repeat([f"f{i}" for i in range(8)], 2)]                                   # odor b: 16 trials
    df = pd.DataFrame({"fly_id": fly, "batch_id": "d/b", "dataset": "d", "odor": ["a"] * 20 + ["b"] * 16,
                       "pre_frac_moving": np.r_[np.ones(16), np.zeros(4), np.full(16, 0.5)]})
    t = ind.cohort_means({"contrast:odor10sp:post:starved": df, "odor10sp": df}, measures=["pre_frac_moving"])
    c = t[t["set"].map(ind.is_contrast)].set_index("odor")
    assert list(c.index) == ["a", "b", "pooled"]
    assert c.loc["a", "mean"] == pytest.approx(0.8) and (c.loc["a", "n_trials"], c.loc["a", "n_flies"]) == (20, 8)
    assert np.isnan(c.loc["b", "mean"]) and not c.loc["b", "powered"] and c.loc["b", "note"] == "underpowered"
    assert c.loc["pooled", "mean"] == pytest.approx(24 / 36) and c.loc["pooled", "n_trials"] == 36
    assert t.loc[t["set"].eq("odor10sp"), "odor"].tolist() == ["pooled"]        # own sets: the pooled row only


def test_counts_table_reports_dropped_flies():
    df = pd.DataFrame({"fly_id": np.repeat([f"f{i}" for i in range(9)], [4] * 8 + [3]), "batch_id": "d/b",
                       "dataset": "d", "pre_frac_moving": 0.5})
    row = ind.counts_table({"odor10sp": df}, measures=["pre_frac_moving"]).iloc[0]
    assert (row["n_flies_all"], row["n_flies_used"], row["n_flies_dropped"], row["n_trials_used"]) == (9, 8, 1, 32)


# --------------------------------------------------------------------------- Task 6: split-half and cross-trait
from per_analysis import individuality_stats as st


def _fly_codes(d):
    return pd.factorize(d["fly_id"])[0]


def test_spearman_brown_step_up():
    assert st.spearman_brown(0.5) == pytest.approx(2 / 3) and st.spearman_brown(0.0) == 0.0


def test_half_means_use_trial_pos_parity_and_need_two_per_half():
    df = pd.DataFrame({"fly_id": ["a"] * 5 + ["b"] * 5, "batch_id": "d/b", "dataset": "d",
                       "trial_pos": [1, 2, 3, 4, 5] * 2, "y": [1, 2, 3, 4, 5, 1, 2, 3, np.nan, 5.]})
    h = ind.half_means(df, "y")
    assert list(h.index) == ["a"] and h.loc["a", "odd"] == pytest.approx(3.0) and h.loc["a", "even"] == pytest.approx(3.0)


def test_split_half_consistent_flies_near_one():
    d = st.make_design(67, 3, 9, seed=0); rng = np.random.default_rng(0)
    y = rng.normal(0, 1, d["fly_id"].nunique())[_fly_codes(d)] + rng.normal(0, 0.05, len(d))
    r = ind.split_half(d.assign(y=y), "y", n_boot=50, seed=0)
    assert r["rho_sb"] >= 0.95 and r["ci_lo"] <= r["ci_hi"]


def test_split_half_noise_and_batch_only_effects_are_near_zero():
    d = st.make_design(100, 3, 8, seed=1); rng = np.random.default_rng(1)
    assert abs(ind.split_half(d.assign(y=rng.normal(0, 1, len(d))), "y", n_boot=0)["rho"]) < 0.2
    b = pd.factorize(d["batch_id"])[0]
    y = rng.normal(0, 3, b.max() + 1)[b] + rng.normal(0, 1, len(d))      # batch effect only: centring removes it
    assert abs(ind.split_half(d.assign(y=y), "y", n_boot=0)["rho"]) < 0.2


def test_bootstrap_replicates_keep_every_copy():
    d = st.make_design(12, 3, 8, seed=5); rng = np.random.default_rng(5)
    u = rng.normal(0, 1, d["fly_id"].nunique())[_fly_codes(d)]
    d = d.assign(a=u + rng.normal(0, 1, len(d)), b=u + rng.normal(0, 1, len(d)))
    sh = ind.split_half(d, "a", n_boot=40, seed=0)
    ct = ind.cross_trait(d, "a", "b", n_boot=40, n_perm=0, seed=0)
    assert (sh["n_flies"], sh["n_trials"], ct["n_flies"], ct["n_trials"]) == (36, 288, 36, 288)
    assert sh["boot_pairs"] == ct["boot_pairs"] == [36] * 40      # whole batches of 3: no copy is ever dropped
    assert np.isnan(ct["p_perm"])


def test_split_half_ci_covers_known_reliability():
    d = st.make_design(40, 3, 8, seed=4); f = _fly_codes(d)
    truth = st.spearman_brown(6 / np.pi * np.arcsin(0.25))  # halves of 4 trials: fly var 1 = noise var 4 / 4, so r = 0.5
    cover = []
    for s in range(50):
        rng = np.random.default_rng(100 + s)
        y = rng.normal(0, 1, f.max() + 1)[f] + rng.normal(0, 2, len(d))
        r = ind.split_half(d.assign(y=y), "y", n_boot=100, seed=s)
        cover.append(r["ci_lo"] <= truth <= r["ci_hi"])
    assert np.mean(cover) >= 0.85                           # 0.94 measured with whole-batch resampling


def test_cross_trait_recovers_planted_link():
    d = st.make_design(40, 3, 8, seed=2); rng = np.random.default_rng(2)
    u = rng.normal(0, 1, d["fly_id"].nunique())[_fly_codes(d)]
    d = d.assign(a=np.clip(0.4 + 0.15 * u + rng.normal(0, 0.05, len(d)), 0, 1),
                 b=(rng.random(len(d)) < 1 / (1 + np.exp(-2 * u))).astype(float))
    r = ind.cross_trait(d, "a", "b", n_boot=100, n_perm=999, seed=0)
    assert r["rho"] > 0.3 and r["p_perm"] <= 0.01 and r["ci_lo"] > 0


def test_cross_trait_ignores_same_trial_coupling():
    d = st.make_design(100, 3, 8, seed=3); rng = np.random.default_rng(3)
    e = rng.normal(0, 1, len(d))                             # trial-level link only, no fly trait
    d = d.assign(a=e + rng.normal(0, 0.3, len(d)), b=(e + rng.normal(0, 0.3, len(d)) > 0).astype(float))
    assert abs(ind.cross_trait(d, "a", "b", n_boot=0, n_perm=99, seed=0)["rho"]) < 0.2


def test_cross_trait_table_holm_across_rows():
    sets = {k: v for k, v in _sets(seed=1).items() if not ind.is_contrast(k)}
    t = ind.cross_trait_table(sets, n_boot=20, n_perm=99, seed=0)
    assert list(t.columns) == list(ind.CROSS_TRAIT_COLUMNS) and len(t) == len(sets) * len(ind.CROSS_PAIRS)
    assert (t["n_trials"] >= 4 * t["n_flies"]).all()         # every fly has >= 2 finite trials per half
    ok = t["p_perm"].notna()
    assert (t.loc[ok, "p_holm"] >= t.loc[ok, "p_perm"] - 1e-12).all()
    sh = ind.split_half_table(sets, n_boot=20, seed=0)
    assert list(sh.columns) == list(ind.SPLIT_HALF_COLUMNS) and (sh["n_trials"] >= 4 * sh["n_flies"]).all()
