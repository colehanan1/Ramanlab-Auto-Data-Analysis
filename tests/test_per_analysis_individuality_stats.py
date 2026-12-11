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
