"""M: CLI build / simulate / analyze on a synthetic data layer."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import _leadlag_fixtures as fx
from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import leadlag as ll
from per_analysis import leadlag_sim as sim
from scripts.analysis import per_leadlag as pl


def test_m_trials_filters_cohorts_and_keeps_3oct_separate():    # Review Focus 5
    tr = fx.make_layer(with_3oct=True)["trials"].copy()
    tr.loc[0, "has_abdomen"] = False
    extra = tr.iloc[:2].assign(cohort="iaa_starve_series", trial_key=lambda d: d.trial_key + "_x")
    m = pl.m_trials(pd.concat([tr, extra], ignore_index=True))
    assert set(m.cohort) == {"odor10sp", "sensitivity", "3oct_july"} and tr.trial_key[0] not in set(m.trial_key)


def test_build_writes_data_files_and_recovers_planted_lag(tmp_path, monkeypatch):
    lay = fx.make_layer(lag_frames=-2.0)
    fx.install(monkeypatch, pl, lay)
    assert pl.main(["build", "--root", str(tmp_path), "--workers", "1"]) == 0
    d = tmp_path / "_data"
    for f in ("M_events_refined.parquet", "M_events_outside.parquet", "M_pairs.parquet", "M_xcorr.npz",
              "M_build_meta.json"):
        assert (d / f).exists(), f
    in_trace = lambda s: s.between(-cd.PRE_S, cd.POST_S, inclusive="left")          # noqa: E731  Review Focus 2
    out = pd.read_parquet(d / "M_events_outside.parquet")
    assert len(out) == lay["n_outside"] > 0 and not in_trace(out.onset_s).any()
    assert in_trace(pd.read_parquet(d / "M_events_refined.parquet").onset_s).all()
    pairs = pd.read_parquet(d / "M_pairs.parquet")
    assert in_trace(pairs.per_onset_s).all()
    assert set(ll.PAIR_COLUMNS + pl.META) <= set(pairs.columns)
    kept = pairs[pairs.kept]
    assert len(kept) >= 0.8 * lay["n_planted_pairs"] and abs(np.median(kept.lag_s) * 40 + 2.0) <= 0.25
    z = np.load(d / "M_xcorr.npz")
    n = len(lay["trials"])
    assert z["obs_span"].shape == (n, 81) and z["null_span"].shape == (ll.N_NULL, n, 81)
    assert z["raw_whole"].shape == (n, 81) and z["partner"].shape == (ll.N_NULL, n)


def test_build_skips_existing_outputs_unless_forced(tmp_path, monkeypatch):
    fx.install(monkeypatch, pl, fx.make_layer())
    pl.main(["build", "--root", str(tmp_path), "--workers", "1"])
    f = tmp_path / "_data" / "M_pairs.parquet"
    t0 = f.stat().st_mtime_ns
    pl.main(["build", "--root", str(tmp_path), "--workers", "1"])
    assert f.stat().st_mtime_ns == t0
    pl.main(["build", "--root", str(tmp_path), "--workers", "1", "--force"])
    assert f.stat().st_mtime_ns != t0


def test_simulate_writes_gate_and_resumes(tmp_path, monkeypatch):
    fx.install(monkeypatch, pl, fx.make_layer())
    pl.main(["build", "--root", str(tmp_path), "--workers", "1"])
    monkeypatch.setattr(sim, "SHIFTS", (0.0, 1.0))
    calls, real = [], sim.run_replicate
    monkeypatch.setattr(sim, "run_replicate", lambda *a, **k: calls.append(1) or real(*a, **k))
    argv = ["simulate", "--root", str(tmp_path), "--workers", "1", "--reps", "2", "--n-flies", "8"]
    assert pl.main(argv) in (0, 3)
    files = sorted((tmp_path / "_data" / "M_sim").glob("*.json"))
    assert len(files) == 4 and len(calls) == 4
    files[0].unlink()
    calls.clear()
    pl.main(argv)
    assert len(calls) == 1
    gate = json.loads((tmp_path / "M_lead_lag" / "M_sim_gate.json").read_text())
    assert {"pass", "statistics", "max_bias_frames", "min_coverage", "n_reps", "shifts", "noise",
            "scale_eu_per_deg", "n_pool_flies", "n_pool_trials", "commit"} <= set(gate)
    assert list(pd.read_csv(tmp_path / "M_lead_lag" / "M_sim_recovery.csv").columns) == sim.RECOVERY_COLUMNS


def test_build_data_parallel_refine_equals_serial():
    lay = fx.make_layer(n_flies=3)
    a = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=1)
    b = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=2)
    pd.testing.assert_frame_equal(a["pairs"], b["pairs"])
    pd.testing.assert_frame_equal(a["refined"], b["refined"])
    assert np.array_equal(a["xcorr"]["obs_span"], b["xcorr"]["obs_span"], equal_nan=True)
