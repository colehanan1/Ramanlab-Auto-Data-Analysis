"""Helpers for the abdomen-during-odor and PER-size-vs-abdomen analyses (user request 2026-12-10)."""
import numpy as np
import pandas as pd
import pytest

from per_analysis import abdomen_odor as ao


def test_align_to_onset_pads_with_nan_and_puts_onset_at_pre_samples():
    s = np.arange(100, dtype=float)                    # 10 s at 10 Hz
    w = ao.align_to_onset(s, onset_s=2.0, pre_s=3.0, post_s=1.0, hz=10.0)
    assert len(w) == 40
    assert np.isnan(w[:10]).all()                      # 3 s before a 2 s onset: first 1 s missing
    assert w[30] == 20.0                               # sample `pre` is the onset sample
    assert w[-1] == 29.0


def test_window_mean_uses_half_open_window_and_ignores_nan():
    s = np.array([0, 0, 1, 1, np.nan, 3, 9, 9], float)  # 1 Hz
    assert ao.window_mean(s, 2.0, 6.0, hz=1.0) == pytest.approx((1 + 1 + 3) / 3)
    assert np.isnan(ao.window_mean(s, 20.0, 30.0, hz=1.0))


def test_frac_above_counts_finite_samples_only():
    s = np.array([5, 25, 30, np.nan, 1], float)
    assert ao.frac_above(s, 0.0, 5.0, thr=20.0, hz=1.0) == pytest.approx(2 / 4)


def test_extension_auc_integrates_only_above_baseline_inside_the_event():
    disp = np.array([0, 0, 1, 3, 2, 0.5, 0, 5], float)  # 1 Hz, eye widths above rest
    # event 2..6 s, baseline 1 -> (0 + 2 + 1 + 0) * 1 s
    assert ao.extension_auc(disp, 2.0, 6.0, baseline=1.0, hz=1.0) == pytest.approx(3.0)
    # baseline 0 -> 1 + 3 + 2 + 0.5
    assert ao.extension_auc(disp, 2.0, 6.0, baseline=0.0, hz=1.0) == pytest.approx(6.5)


def test_pre_odor_mean_is_mean_before_onset():
    disp = np.array([1, 3, np.nan, 10, 10], float)
    assert ao.pre_odor_mean(disp, odor_on_s=3.0, hz=1.0) == pytest.approx(2.0)


def test_mean_relative_bins_split_at_multiples_of_the_mean():
    v = np.array([1, 2, 3, 4, 10], float)              # mean 4
    lab = ao.mean_relative_bins(v)
    assert list(lab) == ["< 0.5× mean", "0.5–1× mean", "0.5–1× mean", "1–2× mean", "≥ 2× mean"]
    assert list(ao.above_mean(v)) == [False, False, False, True, True]


def test_top_fraction_keeps_the_largest_70_percent():
    v = np.arange(10, dtype=float)
    keep = ao.top_fraction(v, 0.7)
    assert keep.sum() == 7 and not keep[:3].any() and keep[3:].all()


def test_split_category_separates_per_first_from_abdomen_first():
    assert ao.split_category("abdomen starts at PER end") == ao.PER_FIRST
    assert ao.split_category("abdomen returning to rest") == ao.ABD_FIRST
    assert ao.split_category("starts together") == ao.WITH
    assert ao.split_category("inside: abdomen moving") == ao.WITH
    assert ao.split_category("inside: abdomen held") == ao.HELD
    assert ao.split_category("no abdomen movement") == ao.ALONE
    assert ao.split_category("other") == ao.OTHER
    assert set(ao.SPLIT_CATS) == {ao.WITH, ao.HELD, ao.PER_FIRST, ao.ABD_FIRST, ao.ALONE, ao.OTHER}


def test_chance_of_split_category_sums_the_matching_null_columns():
    ev = pd.DataFrame({"null_starts together": [0.1], "null_inside: abdomen moving": [0.05],
                       "null_abdomen starts at PER end": [0.2], "null_abdomen returning to rest": [0.3],
                       "null_inside: abdomen held": [0.1], "null_no abdomen movement": [0.25], "null_other": [0.0]})
    assert ao.chance_of(ev, ao.WITH).iloc[0] == pytest.approx(0.15)
    assert ao.chance_of(ev, ao.PER_FIRST).iloc[0] == pytest.approx(0.2)
    assert ao.chance_of(ev, ao.ABD_FIRST).iloc[0] == pytest.approx(0.3)


def test_trial_windows_measures_before_and_first_10s_of_odor():
    hz = 10.0
    speed = np.zeros(600)                               # 60 s
    speed[300:350] = 40.0                               # moving 30-35 s (odor on at 30 s)
    m = ao.trial_windows(speed, odor_on_s=30.0, hz=hz, win_s=10.0, thr=20.0)
    assert m["frac_before"] == 0.0
    assert m["frac_during"] == pytest.approx(0.5)
    assert m["speed_during"] == pytest.approx(20.0)
    assert m["frac_onset2"] == 1.0                      # first 2 s of odor
    assert m["d_frac"] == pytest.approx(0.5)


def test_bin_rows_takes_mean_or_median_within_each_bin():
    A = np.array([[1, 2, 3, 100, 0, 0], [np.nan, 4, 4, 4, 5, 7]], float)
    assert ao.bin_rows(A, 3, "mean")[0].tolist() == [2.0, pytest.approx(100 / 3)]
    assert ao.bin_rows(A, 3, "median")[0].tolist() == [2.0, 0.0]
    assert ao.bin_rows(A, 3, "median")[1].tolist() == [4.0, 5.0]          # NaN ignored


def test_fly_median_then_mean_pools_a_flys_trials_before_the_median():
    # fly a: two trials; fly b: one trial. Per time point: median over fly a's trials, then mean over flies
    A = np.array([[0, 10], [2, 30], [4, 4]], float)
    flies = np.array(["a", "a", "b"])
    out = ao.fly_median_then_mean(A, flies)
    assert out.tolist() == [pytest.approx((1 + 4) / 2), pytest.approx((20 + 4) / 2)]


def test_fly_median_then_mean_uses_every_sample_of_a_fly_in_a_bin():
    # 2 samples per bin; fly a's bin = median of its 2 trials x 2 samples = 4 values
    A = np.array([[0, 1, 10, 10], [2, 100, 10, 10]], float)
    out = ao.fly_median_then_mean(A, np.array(["a", "a"]), bin_k=2)
    assert out.tolist() == [pytest.approx(1.5), 10.0]


def test_trial_windows_adds_1_2_5_s_and_whole_odor_against_the_same_10s_before():
    speed = np.zeros(900)                               # 90 s at 10 Hz, odor 30-60 s
    speed[250:300] = 40.0                               # moving 5 s before onset -> before = 50 %
    speed[300:310] = 40.0                               # moving the first 1 s of odor
    m = ao.trial_windows(speed, odor_on_s=30.0, hz=10.0, odor_dur_s=30.0)
    assert m["frac_before"] == pytest.approx(0.5)
    assert m["frac_during_1s"] == 1.0 and m["d_frac_1s"] == pytest.approx(0.5)
    assert m["frac_during_2s"] == pytest.approx(0.5)
    assert m["frac_during_5s"] == pytest.approx(0.2)
    assert m["frac_during_10s"] == pytest.approx(0.1) == m["frac_during"]
    assert m["frac_during_full"] == pytest.approx(10 / 300)
    assert m["d_frac_full"] == pytest.approx(10 / 300 - 0.5)


def test_trial_windows_has_a_5_to_10_s_window_against_the_same_10s_before():
    speed = np.zeros(900)                               # 10 Hz, odor at 30 s
    speed[250:300] = 40.0                               # before = 50 %
    speed[360:370] = 40.0                               # moving 6-7 s after onset only
    m = ao.trial_windows(speed, odor_on_s=30.0, hz=10.0, odor_dur_s=10.0)
    assert m["frac_during_5to10s"] == pytest.approx(0.2)
    assert m["d_frac_5to10s"] == pytest.approx(0.2 - 0.5)
    assert m["frac_during_5s"] == 0.0
