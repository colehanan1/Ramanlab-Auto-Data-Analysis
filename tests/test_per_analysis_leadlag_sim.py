"""M: shifted-copy simulation gate (spec §10 'Simulation gate')."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import _leadlag_fixtures as fx
from per_analysis import coupling_data as cd
from per_analysis import leadlag as ll
from per_analysis import leadlag_sim as sim


def test_gate_constants_are_the_spec_values():
    assert sim.SHIFTS == (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
    assert (sim.MAX_BIAS_FRAMES, sim.MIN_COVERAGE) == (0.25, 0.90)
    assert sim.GATED == ("A_median", "B_trial_median", "B_coupling_peak")


def test_shifted_copy_integer_half_and_nan():
    x = np.arange(10.0)
    x[7] = np.nan
    y = sim.shifted_copy(x, 1.0)
    assert y[0] == 1.0 and np.isnan(y[6]) and np.isnan(y[9])
    h = sim.shifted_copy(x, -0.5)
    assert h[3] == pytest.approx(2.5) and np.isnan(h[0])


def test_ar1_noise_and_noise_model_recover_planted_values():
    e = sim.ar1_noise((200, 1800), 0.6, 0.02, np.random.default_rng(0))
    m = sim.noise_model(e + 0.001 * np.arange(1800)[None])          # linear drift does not matter
    assert m["phi"] == pytest.approx(0.6, abs=0.05) and m["sigma"] == pytest.approx(0.02, rel=0.10)
    assert not sim.ar1_noise((2, 50), 0.5, 0.0, np.random.default_rng(1)).any()


def test_speed_from_position_definition():
    x = np.random.default_rng(2).normal(size=(3, 200))
    want = np.abs(np.gradient(pd.DataFrame(x.T).rolling(5, center=True, min_periods=1).median().to_numpy().T,
                              1 / 40, axis=1))
    np.testing.assert_allclose(sim.speed_from_position(x), want)
    ramp = 0.5 * cd.T[None]
    assert np.allclose(sim.speed_from_position(ramp)[0, 10:-10], 0.5)


def test_synthetic_per_lag_sign():
    bend = 20 * np.clip((cd.T - 2.0) / 0.3, 0, 1)
    y = sim.synthetic_per(bend[None], 2.0, scale=0.02, phi=0.0, sigma=0.0, rng=np.random.default_rng(0))[0]
    f = ll.fit_onset(y, 2.0 - 2 / 40)
    assert f.ok and (2.0 - f.onset_s) * 40 == pytest.approx(2.0, abs=0.1)   # abdomen 2 frames after the PER


def test_run_replicate_recovers_known_shifts():
    data = fx.synthetic_abdomen(seed=0)
    data.update(scale=0.03, phi=0.5, sigma=0.01)
    for L in (-3.0, -0.5, 0.0, 1.0, 2.0):
        df = pd.DataFrame([r for s in range(6) for r in sim.run_replicate(data, lag_frames=L, seed=s, n_boot=100)])
        assert set(df.statistic) == set(sim.GATED)
        for stat, g in df.groupby("statistic"):
            assert abs(g.estimate.mean() - L) <= sim.MAX_BIAS_FRAMES, (stat, L)
            assert np.isfinite(g.ci_lo).all() and (g.ci_lo <= g.ci_hi).all()


def test_estimator_b_takes_both_speeds_through_one_filter():
    """B's abdomen speed is per_speed's own filter applied to the bend ([R]: identical filters on both signals).

    The data layer's ``abd_speed`` (an extra 0.1 s mean after |d/dt|) flattened the coupling peak over five lags
    and failed the real gate (Task 10 ruling); B must not read it.
    """
    assert sim.speed_from_position is ll.speed_from_position
    data = fx.synthetic_abdomen(n_flies=8, trials_per_fly=3, seed=1)
    data.update(scale=0.03, phi=0.5, sigma=0.01)
    a = pd.DataFrame(sim.run_replicate(data, lag_frames=1.0, seed=0, n_boot=50, n_flies=8))
    data.pop("abd_speed")
    b = pd.DataFrame(sim.run_replicate(data, lag_frames=1.0, seed=0, n_boot=50, n_flies=8))
    pd.testing.assert_frame_equal(a, b)


def test_stored_abd_speed_is_a_sensitivity_that_changes_only_estimator_b():
    """Coordinator ruling: the spec's abd_speed (section 10) stays available as a non-gating sensitivity.

    ``b_abd_speed="stored"`` reads the data layer's column, exactly as the first gate run did (version 1);
    estimator A never sees a speed, so its row is identical.
    """
    assert sim.B_ABD_SPEEDS == ("matched", "stored")
    assert sim.REPLICATE_VERSIONS == {"matched": 2, "stored": 1} and sim.REPLICATE_VERSION == 2
    data = fx.synthetic_abdomen(n_flies=8, trials_per_fly=3, seed=1)
    data.update(scale=0.03, phi=0.5, sigma=0.01)
    kw = dict(lag_frames=1.0, seed=0, n_boot=50, n_flies=8)
    m = pd.DataFrame(sim.run_replicate(data, **kw)).set_index("statistic")
    s = pd.DataFrame(sim.run_replicate(data, b_abd_speed="stored", **kw)).set_index("statistic")
    pd.testing.assert_series_equal(m.loc["A_median"], s.loc["A_median"])
    for st in ("B_trial_median", "B_coupling_peak"):
        assert not np.isclose(m.loc[st, "estimate"], s.loc[st, "estimate"]), st
    with pytest.raises(KeyError):
        sim.run_replicate({k: v for k, v in data.items() if k != "abd_speed"}, b_abd_speed="stored", **kw)
    with pytest.raises(ValueError):
        sim.run_replicate(data, b_abd_speed="raw", **kw)


def test_evaluate_gate_pass_and_fail():
    rows = [dict(statistic=s, true_lag=L, estimate=L + 0.01 * ((r % 3) - 1), ci_lo=L - 0.5, ci_hi=L + 0.5)
            for s in sim.GATED for L in sim.SHIFTS for r in range(20)]
    tab, gate = sim.evaluate_gate(pd.DataFrame(rows))
    assert list(tab.columns) == sim.RECOVERY_COLUMNS and gate["pass"] and set(gate["statistics"]) == set(sim.GATED)
    biased = pd.DataFrame(rows)
    biased.loc[(biased.statistic == "A_median") & (biased.true_lag == 2.0), "estimate"] += 0.3
    g2 = sim.evaluate_gate(biased)[1]
    assert not g2["pass"] and not g2["statistics"]["A_median"]["pass"] and g2["statistics"]["B_trial_median"]["pass"]
    missed = pd.DataFrame(rows)
    m = (missed.statistic == "B_coupling_peak") & (missed.index % 20 < 3)          # 15 % of its CIs miss
    missed.loc[m, ["ci_lo", "ci_hi"]] += 5.0
    assert not sim.evaluate_gate(missed)[1]["statistics"]["B_coupling_peak"]["pass"]
    assert not sim.evaluate_gate(pd.DataFrame(rows).query("true_lag != 3.0"))[1]["pass"]   # a shift missing
