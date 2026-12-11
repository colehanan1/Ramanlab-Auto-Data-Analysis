import warnings
import numpy as np, pandas as pd, pytest
import statsmodels.formula.api as smf
from per_analysis import individuality_stats as st


def _nested(seed=1):
    rng = np.random.default_rng(seed); rows = []
    for b in range(14):
        ub = rng.normal(0, np.sqrt(0.3))
        for f in range(3):
            uf = rng.normal(0, np.sqrt(0.8))
            for t in range(9):
                rows.append(dict(batch=b, fly=b * 3 + f, x=t, odor=t % 4,
                                 y=ub + uf + 0.05 * t + rng.normal(0, 1)))
    d = pd.DataFrame(rows).sample(frac=0.93, random_state=3).sort_values(["batch", "fly"]).reset_index(drop=True)
    d["fly"], d["batch"] = pd.factorize(d["fly"])[0], pd.factorize(d["batch"])[0]
    return d


def test_fit_reml_matches_statsmodels_nested():
    d = _nested()
    X = st.design_matrix(d.assign(odor=d["odor"].astype(str)), ["x", "odor"])
    ours = st.fit_reml(d["y"].to_numpy(), X, d["fly"].to_numpy(), d["batch"].to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = smf.mixedlm("y ~ x + C(odor)", d, groups=d["batch"], re_formula="1",
                         vc_formula={"fly": "0 + C(fly)"}).fit(reml=True)
    assert ours["v_fly"] == pytest.approx(float(sm.vcomp[0]), rel=1e-2, abs=1e-3)
    assert ours["v_batch"] == pytest.approx(float(sm.cov_re.iloc[0, 0]), rel=1e-2, abs=1e-3)
    assert ours["v_resid"] == pytest.approx(float(sm.scale), rel=1e-2, abs=1e-3)
    assert ours["converged"] is True


def test_fit_reml_matches_statsmodels_single_component():
    d = _nested()
    ours = st.fit_reml(d["y"].to_numpy(), np.ones((len(d), 1)), d["fly"].to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = smf.mixedlm("y ~ 1", d, groups=d["fly"]).fit(reml=True)
    assert ours["v_fly"] == pytest.approx(float(sm.cov_re.iloc[0, 0]), rel=1e-2, abs=1e-3)
    assert ours["v_resid"] == pytest.approx(float(sm.scale), rel=1e-2, abs=1e-3)
    assert ours["v_batch"] == 0.0


def test_fit_reml_constant_values_give_nan():
    out = st.fit_reml(np.full(50, 0.3), np.ones((50, 1)), np.repeat(np.arange(10), 5))
    assert np.isnan(out["R"]) and out["converged"] is False


def test_fit_reml_zero_within_fly_variance_is_finite():
    fly = np.repeat(np.arange(12), 6)
    y = np.repeat(np.r_[np.zeros(6), np.linspace(0.1, 0.9, 6)], 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = st.fit_reml(y, np.ones((72, 1)), fly)
    assert np.isfinite(out["R"]) and 0.99 <= out["R"] <= 1.0


def test_fit_reml_rejects_fly_in_two_batches():
    with pytest.raises(ValueError, match="batch"):
        st.fit_reml(np.arange(8.0), np.ones((8, 1)), np.repeat([0, 1], 4), np.array([0, 0, 1, 1, 1, 1, 1, 1]))


def test_design_matrix_drops_constant_and_collinear_columns():
    df = pd.DataFrame({"trial_pos": np.tile(np.arange(1, 5), 6), "phase": "testing",
                       "odor": np.repeat(list("abcdef"), 4), "dataset": np.repeat(list("xxxyyy"), 4)})
    X = st.design_matrix(df, ["trial_pos", "phase", "odor", "dataset"])
    assert (X[:, 0] == 1).all() and X.shape[1] == np.linalg.matrix_rank(X) == 7


def _args(d, fixed=("trial_pos", "odor")):
    c = st.design_codes(d)
    return st.design_matrix(d, list(fixed)), c


def test_make_design_shares_odor_order_within_batch():
    d = st.make_design(5, 3, 8, n_datasets=2, seed=0)
    assert len(d) == 120 and d["fly_id"].nunique() == 15 and list(d.columns) == list(st.DESIGN_COLUMNS)
    assert d.groupby(["batch_id", "trial_num"])["odor"].nunique().max() == 1
    assert d.groupby("batch_id")["dataset"].nunique().max() == 1 and d["dataset"].nunique() == 2


def test_permuted_flies_only_moves_labels_inside_strata():
    c = st.design_codes(st.make_design(6, 3, 8, seed=1))
    out = st.permuted_flies(c["fly"], c["strata"], np.random.default_rng(0))
    for s in np.unique(c["strata"]):
        m = c["strata"] == s
        assert sorted(out[m]) == sorted(c["fly"][m])
    assert (out != c["fly"]).any()


def test_boot_rows_keeps_whole_flies_and_moves_extra_copies_to_new_batches():
    c = st.design_codes(st.make_design(6, 3, 8, n_datasets=2, seed=2))
    fly, batch = c["fly"], c["batch"]
    rows, nf, nb = st.boot_rows(fly, batch, c["boot"], np.random.default_rng(3))
    assert len(np.unique(nf)) == len(np.unique(fly))
    for k in np.unique(nf):
        src = np.unique(fly[rows[nf == k]])
        assert len(src) == 1 and (rows[nf == k] == np.flatnonzero(fly == src[0])).all()
        assert len(np.unique(nb[nf == k])) == 1
    for s in np.unique(c["boot"]):                          # each dataset keeps its fly count
        assert len(np.unique(nf[c["boot"][rows] == s])) == len(np.unique(fly[c["boot"] == s]))
    dup = False
    for f in np.unique(fly[rows]):
        ks = np.unique(nf[fly[rows] == f])
        bs = [nb[nf == k][0] for k in ks]
        assert len(set(bs)) == len(ks) and batch[fly == f][0] in bs   # twins never share a batch
        dup |= len(ks) > 1
    assert dup                                              # seed 3 does draw a fly twice


@pytest.mark.parametrize("R", [0.0, 0.3, 0.6])
def test_known_R_is_recovered(R):
    d = st.make_design(16, 3, 9, seed=1)
    X, c = _args(d)
    est = [st.fit_reml(st.simulate_nested(d, R, v_batch=0.1, seed=s)["y"].to_numpy(), X, c["fly"], c["batch"])["R"]
           for s in range(100)]
    assert abs(np.mean(est) - R) <= 0.07


def _p(d, R, s, n_perm=19):
    X, c = _args(d)
    y = st.simulate_nested(d, R, v_batch=0.1, seed=s)["y"].to_numpy()
    return st.repeatability(y, X, c["fly"], c["batch"], strata=c["strata"], boot_stratum=c["boot"],
                            n_boot=0, n_perm=n_perm, seed=s)["p_perm"]


def test_permutation_false_positive_rate_at_R0():
    d = st.make_design(10, 3, 6, seed=2)
    assert 0.015 <= np.mean([_p(d, 0.0, s) <= 0.05 for s in range(200)]) <= 0.09


def test_permutation_detects_R03():
    d = st.make_design(16, 3, 9, seed=1)
    assert np.mean([_p(d, 0.3, s) <= 0.05 for s in range(50)]) >= 0.9


def test_fly_bootstrap_ci_coverage():
    d = st.make_design(16, 3, 9, n_datasets=2, seed=1)
    X, c = _args(d)
    cover = []
    for s in range(50):
        y = st.simulate_nested(d, 0.3, v_batch=0.1, seed=500 + s)["y"].to_numpy()
        r = st.repeatability(y, X, c["fly"], c["batch"], strata=c["strata"], boot_stratum=c["boot"],
                             n_boot=100, n_perm=0, seed=s)
        cover.append(r["ci_lo"] <= 0.3 <= r["ci_hi"])
    assert np.mean(cover) >= 0.80                           # ~0.96 when twins get new batches, ~0.48 if not


def test_repeatability_returns_null_summary_and_caterpillar_band():
    d = st.make_design(8, 3, 8, seed=4)
    X, c = _args(d)
    y = st.simulate_nested(d, 0.5, seed=0)["y"].to_numpy()
    r = st.repeatability(y, X, c["fly"], c["batch"], strata=c["strata"], boot_stratum=c["boot"],
                         n_boot=50, n_perm=49, seed=0)
    assert len(r["boot"]) == 50 and len(r["cat_lo"]) == len(r["cat_hi"]) == 24
    assert (np.asarray(r["cat_lo"]) <= np.asarray(r["cat_hi"])).all()
    assert 1 / 50 <= r["p_perm"] <= 1 and r["ci_lo"] < r["ci_hi"] and r["null_median"] <= r["null_q95"]
    none = st.repeatability(y, X, c["fly"], c["batch"], strata=c["strata"], boot_stratum=c["boot"],
                            n_boot=0, n_perm=0, seed=0)
    assert np.isnan(none["ci_lo"]) and np.isnan(none["p_perm"]) and none["boot"] == [] and none["cat_lo"] == []


def test_calibration_run_reports_bias_coverage_and_rejection():
    out = st.calibration_run(st.make_design(8, 3, 6, seed=5), 0.3, fixed=["trial_pos", "odor"],
                             n_sims=6, n_boot_sims=3, n_boot=20, n_perm=19, seed=0)
    assert set(out) == {"true_R", "n_sims", "mean_R", "sd_R", "bias", "coverage", "n_cov_sims", "reject_rate", "n_perm"}
    assert out["n_sims"] == 6 and out["n_cov_sims"] == 3 and 0.0 <= out["coverage"] <= 1.0
    assert out["bias"] == pytest.approx(out["mean_R"] - 0.3)


ODOR_P = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8, 0.9])


def _binary(d, fly_sd, seed):
    rng = np.random.default_rng(seed)
    c = st.design_codes(d)
    lin = np.log(ODOR_P / (1 - ODOR_P))[d["odor"].str[1:].astype(int)] + rng.normal(0, fly_sd, c["fly"].max() + 1)[c["fly"]]
    return (rng.random(len(d)) < 1 / (1 + np.exp(-lin))).astype(float), c


def _bp(d, fly_sd, s, n_perm=19):
    v, c = _binary(d, fly_sd, s)
    return st.binary_repeatability(v, c["fly"], strata=c["strata"], boot_stratum=c["boot"], n_boot=0, n_perm=n_perm, seed=s)


def test_icc1_known_answers():
    assert st.icc1(np.array([1, 1, 1, 1, 0, 0, 0, 0.]), np.repeat([0, 1], 4)) == pytest.approx(1.0)
    assert st.icc1(np.array([1, 0, 1, 0, 1, 0, 1, 0.]), np.repeat([0, 1], 4)) == pytest.approx(-1 / 3)
    v = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0.])
    assert st.icc1(v, np.repeat([0, 1, 2], [3, 5, 4])) == pytest.approx(0.130961, abs=1e-5)


def test_dispersion_ratio_is_about_one_for_binomial_flies():
    rng = np.random.default_rng(0)
    v = (rng.random(4000) < 0.3).astype(float)
    assert 0.8 <= st.dispersion_ratio(v, np.repeat(np.arange(200), 20)) <= 1.25


def test_constant_yes_no_gives_nan():
    f = np.repeat([0, 1], 4)
    assert np.isnan(st.icc1(np.zeros(8), f))
    assert np.isnan(st.dispersion_ratio(np.ones(8), f))


def test_overdispersion_false_positive_rate_with_odor_heterogeneity():
    d = st.make_design(12, 3, 8, seed=6)
    assert 0.015 <= np.mean([_bp(d, 0.0, s)["p_perm"] <= 0.05 for s in range(200)]) <= 0.09


def test_overdispersion_detects_planted_fly_effect():
    d = st.make_design(12, 3, 8, seed=6)
    assert np.mean([_bp(d, 1.5, s)["p_perm"] <= 0.05 for s in range(50)]) >= 0.75


def test_permutation_null_tracks_odor_heterogeneity():
    d = st.make_design(12, 3, 8, seed=6)
    res = [_bp(d, 0.0, s, n_perm=99) for s in range(40)]
    obs = np.median([r["disp_ratio"] for r in res]); null = np.median([r["disp_null_median"] for r in res])
    assert null < 0.8 and abs(obs - null) <= 0.1          # a common-p binomial null (1.0) would be wrong


def test_binary_repeatability_bootstrap_ci():
    d = st.make_design(12, 3, 8, seed=6)
    v, c = _binary(d, 1.5, 0)
    r = st.binary_repeatability(v, c["fly"], strata=c["strata"], boot_stratum=c["boot"], n_boot=100, n_perm=0, seed=0)
    assert len(r["boot"]) == 100 and r["ci_lo"] < r["ci_hi"] and np.isnan(r["p_perm"])
