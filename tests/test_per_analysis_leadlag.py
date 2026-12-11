"""M: per-trial lead-lag between abdomen and proboscis (spec §10)."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from per_analysis import abdomen_phase as ap
from per_analysis import coupling_data as cd
from per_analysis import leadlag as ll

FPS = 40.0


def test_branch0_interface_contract():
    from per_analysis import fig_style as fst
    from per_analysis import fly_stats as fs
    assert (cd.FPS, cd.PRE_S, cd.POST_S, cd.N_FRAMES, cd.ONSET_FRAME) == (40.0, 10.0, 35.0, 1800, 400)
    assert cd.T.shape == (1800,) and cd.T[0] == -10.0 and cd.T[400] == 0.0
    assert {"odor10sp", "sensitivity", "3oct_july"} <= set(cd.COHORTS)
    assert cd.SENSITIVITY_SETS == {"pre": ("pretest",), "post": ("testing",), "pooled": ("pretest", "testing")}
    assert set(cd.SENSITIVITY_SET_LABELS) == set(cd.SENSITIVITY_SETS)
    for fn, names in [(cd.load_trials, ["cohorts"]), (cd.load_traces, ["keys", "signals"]),
                      (cd.load_events, ["kinds"]), (cd.starved_contrast_mask, ["trials"]),
                      (cd.sensitivity_set_mask, ["trials", "which", "cohorts"]),
                      (cd.contrast_set_mask, ["trials", "which"]), (cd.window_of, ["t_s", "odor_s"]),
                      (fs.hier_bootstrap, ["values", "flies", "stat", "n_boot", "seed"]),
                      (fs.hier_ci, ["values", "flies", "level"]),
                      (fs.fly_perm_test, ["values", "flies", "labels", "n_perm", "strata", "seed"]),
                      (fs.fly_sign_flip, ["values", "flies", "n_perm", "seed"]),
                      (fs.cluster_perm_test, ["a", "flies_a", "b", "flies_b", "n_perm", "threshold", "tail", "seed"]),
                      (fs.matched_shuffle_partner, ["trials", "by", "seed"])]:
        assert set(names) <= set(inspect.signature(fn).parameters), fn.__name__
    assert callable(fs.holm)
    for name in ("ABD", "PER", "TEXT", "TEXT2", "NULL", "GROUP", "CATEGORICAL", "ALL_PAIRS_SLOTS", "figure_header",
                 "n_text", "style_axes", "save"):
        assert hasattr(fst, name), name


def _ramp(onset, *, ramp_s=0.3, amp=1.0, noise=0.0, seed=0, n=1800):
    t = -10.0 + np.arange(n) / FPS
    y = amp * np.clip((t - onset) / ramp_s, 0.0, 1.0)
    return y + (np.random.default_rng(seed).normal(0, noise, n) if noise else 0.0)


def test_fit_onset_finds_subframe_onset_of_ramp_then_plateau():
    for true in (2.0, 2.0 + 0.4 / FPS, 2.0 - 0.7 / FPS):
        for det in (true - 4 / FPS, true + 3 / FPS):            # detector a few frames off
            f = ll.fit_onset(_ramp(true), det)
            assert f.ok and f.reason == ""
            assert abs(f.onset_s - true) * FPS <= 0.1


def test_fit_onset_fast_downward_step_even_with_a_late_detector():
    for det in (1.0, 1.0 + 8 / FPS):                            # 3-frame drop; detector 0 or 8 frames late
        f = ll.fit_onset(_ramp(1.0, ramp_s=0.075, amp=-0.4), det)
        assert f.ok and f.slope < 0 and abs(f.onset_s - 1.0) * FPS <= 0.1


def test_fit_onset_unbiased_under_noise():
    err = [ll.fit_onset(_ramp(5.0, amp=0.5, noise=0.03, seed=s), 5.0).onset_s - 5.0 for s in range(200)]
    assert abs(np.mean(err)) * FPS <= 0.25


def test_fit_onset_rejects_noise_and_constant():
    fits = [ll.fit_onset(np.random.default_rng(s).normal(0, 0.05, 1800), 5.0) for s in range(100)]
    assert np.mean([f.ok for f in fits]) <= 0.10
    assert all(f.reason == "dbic_below" and f.dbic < ll.DBIC_MIN for f in fits if not f.ok)
    g = ll.fit_onset(np.ones(1800), 5.0)
    assert not g.ok and g.reason == "flat"


def test_fit_onset_dbic_matches_definition():
    y = _ramp(3.0, amp=0.5, noise=0.05, seed=3)
    f = ll.fit_onset(y, 3.0)
    t = -10.0 + np.arange(1800) / FPS
    m = (t >= f.t_start - 1e-9) & (t <= f.t_end + 1e-9) & np.isfinite(y)
    fit = f.level + f.slope * np.clip(t[m] - f.onset_s, 0, None)
    rss1, rss0 = np.sum((y[m] - fit) ** 2), np.sum((y[m] - y[m].mean()) ** 2)
    assert f.n == m.sum()
    assert f.dbic == pytest.approx(m.sum() * np.log(rss0 / rss1) - 2 * np.log(m.sum()), rel=1e-6)


def test_fit_onset_rejects_sparse_window():            # Review Focus 1
    y = _ramp(3.0)
    i0 = int(round(13.0 * FPS))
    y[i0 - 20:i0 - 7] = np.nan                         # 13 of 41 window samples missing (32 %)
    f = ll.fit_onset(y, 3.0)
    assert not f.ok and f.reason == "insufficient_data"


def test_fit_onset_clips_at_trace_edges():             # Review Focus 2
    f = ll.fit_onset(_ramp(-9.9), -9.9)                # 16 of 41 window samples before the trace
    assert not f.ok and f.reason == "insufficient_data"
    g = ll.fit_onset(_ramp(34.6, ramp_s=0.2), 34.6)    # 5 of 41 samples past the end (12 %)
    assert g.ok and abs(g.onset_s - 34.6) * FPS <= 0.1


def test_fit_onset_refuses_detector_onsets_outside_the_trace():   # Review Focus 2
    y = _ramp(5.0, amp=0.5, noise=0.01, seed=4)        # a real ramp at +5 s that a wrapped window would find
    for det in (-25.0, -11.0, 37.0):                   # detector events span about -30..+40 s (plan 0 note 3)
        f = ll.fit_onset(y, det)
        assert not f.ok and f.reason == "insufficient_data" and np.isnan(f.onset_s)
