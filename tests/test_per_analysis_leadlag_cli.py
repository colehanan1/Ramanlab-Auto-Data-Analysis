"""M: CLI build / simulate / analyze on a synthetic data layer."""
from __future__ import annotations

import json
import re
from pathlib import Path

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
    meta = json.loads((d / "M_build_meta.json").read_text())
    assert "abd_speed_matched" in meta["constants"]["B_SPEEDS"]          # estimator B's abdomen input, by name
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


def test_build_correlates_per_speed_with_a_same_filter_abdomen_speed():
    """Estimator B's correlograms pair per_speed with speed_from_position(abd_bend), never the stored abd_speed."""
    lay = fx.make_layer(n_flies=3)
    b = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=1)
    tr = lay["traces"]
    pos = {k: i for i, k in enumerate(tr["keys"])}
    order = np.array([pos[k] for k in b["trials"]["trial_key"]])
    per = tr["per_speed"][order].astype(float)
    abd = sim.speed_from_position(tr["abd_bend"][order].astype(float))
    xc = b["xcorr"]
    for name, seg in ll.SEGMENTS.items():
        np.testing.assert_allclose(xc[f"obs_{name}"], ll.correlograms(per, abd, seg=seg), atol=1e-6)
        np.testing.assert_allclose(xc[f"null_{name}"][0], ll.correlograms(per, abd, seg=seg, partner=xc["partner"][0]),
                                   atol=1e-6)
    np.testing.assert_allclose(xc["raw_whole"], ll.correlograms(per, abd, seg=None, prewhiten=False), atol=1e-6)
    stored = ll.correlograms(per, tr["abd_speed"][order].astype(float), seg=ll.SEGMENTS["span"])
    assert np.nanmax(np.abs(xc["obs_span"] - stored)) > 0.01                  # the fixture tells the two apart


def test_simulate_recomputes_replicates_of_an_older_estimator(tmp_path, monkeypatch):
    """A replicate written by an older estimator (no or another ``version``) is recomputed in place, never mixed."""
    fx.install(monkeypatch, pl, fx.make_layer())
    pl.main(["build", "--root", str(tmp_path), "--workers", "1"])
    monkeypatch.setattr(sim, "SHIFTS", (0.0, 1.0))
    argv = ["simulate", "--root", str(tmp_path), "--workers", "1", "--reps", "2", "--n-flies", "8"]
    pl.main(argv)
    files = sorted((tmp_path / "_data" / "M_sim").glob("*.json"))
    assert len(files) == 4 and all(json.loads(f.read_text())["version"] == sim.REPLICATE_VERSION for f in files)
    old = json.loads(files[0].read_text())
    del old["version"]                                       # as written before the Task 10 ruling
    files[0].write_text(json.dumps(old))
    calls, real = [], sim.run_replicate
    monkeypatch.setattr(sim, "run_replicate", lambda *a, **k: calls.append(1) or real(*a, **k))
    pl.main(argv)
    assert len(calls) == 1 and json.loads(files[0].read_text())["version"] == sim.REPLICATE_VERSION
    gate = json.loads((tmp_path / "M_lead_lag" / "M_sim_gate.json").read_text())
    assert gate["replicate_version"] == sim.REPLICATE_VERSION and gate["n_flies_rep"] == 8
    assert gate["max_trials_per_fly"] == sim.MAX_TRIALS_PER_FLY
    assert gate["pool_cohorts"] == list(pl.SIM_POOL_COHORTS) == ["odor10sp", "sensitivity"]
    assert gate["b_segment_s"] == list(ll.SEGMENTS["span"])


def test_simulate_keeps_the_spec_abd_speed_as_a_sensitivity_that_never_gates(tmp_path, monkeypatch):
    """Coordinator ruling: the gate with the spec's abd_speed is kept as a sensitivity row; M_sim_gate.json records
    the deviation and that row, and only the matched run writes the gate ``plot`` reads."""
    fx.install(monkeypatch, pl, fx.make_layer())
    pl.main(["build", "--root", str(tmp_path), "--workers", "1"])
    monkeypatch.setattr(sim, "SHIFTS", (0.0, 1.0))
    base = ["simulate", "--root", str(tmp_path), "--workers", "1", "--reps", "2", "--n-flies", "8"]
    out = tmp_path / "M_lead_lag"
    pl.main(base)
    gate = json.loads((out / "M_sim_gate.json").read_text())
    assert gate["gating"] is True and gate["b_abd_speed"] == "matched"
    assert "abd_speed_matched" in gate["deviation"] and "section 10" in gate["deviation"]
    assert gate["sensitivity_stored_abd_speed"] is None                  # not run yet
    before = (out / "M_sim_gate.json").read_text()
    assert pl.main(base + ["--b-abd-speed", "stored"]) == 0                # a sensitivity never fails the run
    assert (out / "M_sim_gate.json").read_text() == before                 # ... nor writes the gate plot reads
    files = sorted((tmp_path / "_data" / "M_sim_stored_abd_speed").glob("*.json"))
    assert len(files) == 4
    assert all(json.loads(f.read_text())["version"] == sim.REPLICATE_VERSIONS["stored"] for f in files)
    sens = json.loads((out / "M_sim_gate_stored_abd_speed.json").read_text())
    assert sens["gating"] is False and sens["b_abd_speed"] == "stored" and "abd_speed" in sens["b_speeds"]
    rec = pd.read_csv(out / "M_sim_recovery_stored_abd_speed.csv")
    assert list(rec.columns) == sim.RECOVERY_COLUMNS
    calls, real = [], sim.run_replicate
    monkeypatch.setattr(sim, "run_replicate", lambda *a, **k: calls.append(1) or real(*a, **k))
    pl.main(base)                                                          # re-evaluates: every replicate current
    assert not calls
    row = json.loads((out / "M_sim_gate.json").read_text())["sensitivity_stored_abd_speed"]
    assert row["pass"] == sens["pass"] and row["n_reps"] == 2 and set(row["statistics"]) == set(sim.GATED)
    assert row["recovery_csv"] == "M_sim_recovery_stored_abd_speed.csv"
    for st in sim.GATED:
        b = rec[(rec.statistic == st) & (rec.scope == "shift")]["bias_frames"]
        assert row["statistics"][st]["bias_range"] == pytest.approx([b.min(), b.max()])
        assert row["statistics"][st]["pass"] == sens["statistics"][st]["pass"]


def test_build_data_parallel_refine_equals_serial():
    lay = fx.make_layer(n_flies=3)
    a = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=1)
    b = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=2)
    pd.testing.assert_frame_equal(a["pairs"], b["pairs"])
    pd.testing.assert_frame_equal(a["refined"], b["refined"])
    assert np.array_equal(a["xcorr"]["obs_span"], b["xcorr"]["obs_span"], equal_nan=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("m_root")
    with pytest.MonkeyPatch.context() as mp:            # 3Oct: 6 flies, under the 8-fly floor (Review Focus 3)
        lay = fx.build_and_analyze(root, mp, with_3oct=True, extra_odor=True, lag_frames=-4.0, n_flies_3oct=3)
    return root, lay


def test_analyze_writes_every_table_with_its_columns(built):
    root, _ = built
    for name, cols in pl.TABLES.items():
        assert list(pd.read_csv(root / "M_lead_lag" / name).columns) == cols, name
    assert list(pd.read_csv(root / "M_lead_lag" / "M0_examples.csv").columns) == pl.EXAMPLE_COLUMNS
    assert (root / "_data" / "M_trial_peaks.parquet").exists()


def test_primary_rules(built):                                    # Review Focus 5 + §4.1
    root, lay = built
    prim = pd.read_csv(root / "M_lead_lag" / "M_primary_lags.csv")
    assert set(prim.set) == set(pl.PRIMARY_SETS) and set(prim.kind) == {"tuck", "extension"}
    pairs = pd.read_parquet(root / "_data" / "M_pairs.parquet")
    tr = lay["trials"]
    tucks = pairs.kept & (pairs.kind == "tuck") & pairs.per_onset_s.between(-10, 10, inclusive="left")
    post = set(tr.trial_key[(tr.cohort == "sensitivity") & (tr.phase == "testing")])
    sel = tucks & pairs.trial_key.isin(post) & (pairs.odor != "linalool-1")
    row = prim[(prim.set == "sensitivity_post") & (prim.kind == "tuck")].iloc[0]
    assert row.n == sel.sum() < (pairs.kept & (pairs.kind == "tuck") & pairs.cohort.eq("sensitivity")).sum()
    o10 = prim[(prim.set == "odor10sp") & (prim.kind == "tuck")].iloc[0]
    assert o10.n_flies <= tr[tr.cohort == "odor10sp"].fly_id.nunique()                    # no 3Oct fly inside
    assert "control only" in prim[prim.set == "odor10sp_control"].label.iloc[0]
    tr3 = tr[tr.cohort == "3oct_july"]                                                    # F1: acv is IAA, a shared odor
    sel3 = tucks & pairs.trial_key.isin(set(tr3.trial_key))
    row3 = prim[(prim.set == "3oct_july") & (prim.kind == "tuck")].iloc[0]
    assert row3.n == sel3.sum() and pairs[sel3].trial_key.isin(set(tr3.trial_key[tr3.odor_raw == "acv"])).any()
    assert row3.n_flies == 6 and row3.verdict.startswith("underpowered")


def test_primary_recovers_planted_lag(built):
    root, _ = built
    prim = pd.read_csv(root / "M_lead_lag" / "M_primary_lags.csv")
    r = prim[(prim.set == "odor10sp") & (prim.kind == "tuck")].iloc[0]
    assert abs(r.median_ms + 100.0) <= 6.25 and r.verdict == "abdomen first"   # -4 frames, clear of the 50 ms edge


def test_three_sensitivity_sets_from_the_shared_selector(built, monkeypatch):   # D1
    root, lay = built
    tr = lay["trials"]
    calls, real = [], cd.sensitivity_set_mask
    monkeypatch.setattr(cd, "sensitivity_set_mask",                    # same parameter names: keyword calls work
                        lambda trials, which, **k: calls.append(which) or real(trials, which, **k))
    sets = pl.analysis_sets(tr)
    assert set(calls) == set(cd.SENSITIVITY_SETS)
    assert pl.SENS_SETS == ("sensitivity_pre", "sensitivity_post", "sensitivity_pooled")
    for w in cd.SENSITIVITY_SETS:
        assert sets[f"sensitivity_{w}"].equals(real(tr, w))
        assert pl.set_label(f"sensitivity_{w}", tr) == cd.SENSITIVITY_SET_LABELS[w]
    assert not (sets["odor10sp"] & sets["3oct_july"]).any()                              # never pooled (spec §7)
    n = pd.read_csv(root / "M_lead_lag" / "M_primary_lags.csv").set_index(["set", "kind"]).n
    for k in ("tuck", "extension"):
        assert n["sensitivity_pooled", k] == n["sensitivity_pre", k] + n["sensitivity_post", k] > 0
    g = pd.read_csv(root / "M_lead_lag" / "M_group_tests.csv")
    starv = g[g.contrast.str.startswith("starvation")]
    assert len(g) == 21 and len(starv) == 18                                              # one Holm family
    for _, c in starv.groupby("contrast"):
        assert sorted(c.sensitivity_set) == sorted(3 * list(cd.SENSITIVITY_SETS))
    assert set(starv.label_b) == set(cd.SENSITIVITY_SET_LABELS.values())
    assert set(starv.diff_basis) == {"odor-adjusted"} and set(g[g.contrast == "training"].diff_basis) == {"raw"}


def test_pooled_and_jitter_tables_apply_the_floor(built):                        # Review Focus 3
    root, _ = built
    out = root / "M_lead_lag"
    jit = pd.read_csv(out / "M_jitter_null.csv")
    j3, jo = jit[jit.set == "3oct_july"], jit[jit.set == "odor10sp"]
    assert len(j3) == 2 and j3.underpowered.all() and not j3.tested.any() and (j3.n_flies == 6).all()
    assert j3.p_sync.isna().all() and j3.p_holm.isna().all()
    assert jo.tested.all() and jo.p_sync.notna().all()
    pooled = pd.read_csv(out / "M_xcorr_pooled.csv")
    p3, po = pooled[pooled.set == "3oct_july"], pooled[pooled.set == "odor10sp"]
    bands = ["obs_lo", "obs_hi", "null_lo", "null_hi", "coupling_lo", "coupling_hi"]
    assert len(p3) and p3.underpowered.all() and p3.coupling.notna().all() and p3[bands].isna().all().all()
    assert not po.underpowered.any() and po[bands].notna().all().all()
    pk3 = pd.read_csv(out / "M_xcorr_peaks.csv").query("set == '3oct_july'")
    assert len(pk3) == 2 * len(ll.SEGMENTS) and pk3.verdict.str.startswith("underpowered").all()
    assert "3oct_july" not in set(pd.read_csv(out / "M_xcorr_clusters.csv").set)


def test_jitter_table_reports_its_pairs_beside_its_per_events(built):               # Analyses r3 item 1
    root, _ = built
    out = root / "M_lead_lag"
    jit = pd.read_csv(out / "M_jitter_null.csv").set_index(["set", "kind"])
    prim = pd.read_csv(out / "M_primary_lags.csv").set_index(["set", "kind"])
    assert list(jit.index) == list(prim.index)
    assert (jit.n_pairs == prim.n).all() and (jit.n_pair_flies == prim.n_flies).all()   # the primary row's pairs
    assert (jit.n_events >= jit.n_pairs).all() and (jit.n_events > jit.n_pairs).any()   # share: every PER event
    med = ["obs_median_ms", "null_median_lo_ms", "null_median_hi_ms"]
    low = (jit.n_pairs < ll.MIN_EVENTS) | (jit.n_pair_flies < ll.MIN_FLIES)
    assert low.any() and jit.loc[low, med].isna().all().all()
    ok = ~low & jit.tested.astype(bool)
    assert ok.any() and jit.loc[ok, med].notna().all().all()
    np.testing.assert_allclose(jit.loc[ok, "obs_median_ms"], prim.loc[ok, "median_ms"])


def test_jitter_table_keeps_the_share_test_where_pairs_are_too_few_for_a_median():  # Analyses r3 item 1
    lay = fx.make_layer(n_flies=10)
    b = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=1)
    refined, trials = b["refined"].copy(), b["trials"]
    ctrl = trials[(trials.cohort == "odor10sp") & (trials.group == "control")]
    gone = set(ctrl.loc[ctrl.fly_id.isin(sorted(ctrl.fly_id.unique())[5:]), "trial_key"])  # 5 control flies keep moves
    refined.loc[(refined.kind == ll.ABD_KIND) & refined.trial_key.isin(gone), "fit_ok"] = False
    r = pl.jitter_table(refined, trials, n_jitter=20).set_index(["set", "kind"]).loc[("odor10sp_control", "tuck")]
    assert r.tested and np.isfinite(r.p_sync) and r.n_flies >= ll.MIN_FLIES and r.n_events >= ll.MIN_EVENTS
    assert r.n_pair_flies == 5 and r.n_pairs >= ll.MIN_EVENTS and r.n_events > r.n_pairs
    assert np.isnan([r.obs_median_ms, r.null_median_lo_ms, r.null_median_hi_ms]).all()


def test_condition_rows_carry_their_per_onset_span(built):                         # Analyses r3 item 2
    root, _ = built
    out = root / "M_lead_lag"
    cond = pd.read_csv(out / "M_lags_by_condition.csv")
    span = lambda d: set(zip(d.per_onset_from_s, d.per_onset_to_s))              # noqa: E731
    assert span(cond[cond.split.isin(["cohort_phase", "training"])]) == {(-10.0, 35.0)}   # whole trace
    assert span(cond[cond.split == "odor"]) == {(-10.0, 10.0)}                             # the primary table's span
    win = cond[cond.split == "window"].set_index(["set", "kind", "level"]).sort_index()
    o10 = {"before": (-10.0, 0.0), "onset_0_3": (0.0, 3.0), "during": (3.0, 10.0), "after": (10.0, 35.0)}  # 10 s odor
    s30 = {**o10, "during": (3.0, 30.0), "after": (30.0, 35.0)}                                         # 30 s odor
    for s, want in (("odor10sp", o10), ("sensitivity_pre", s30), ("sensitivity_post", s30),
                    ("sensitivity_pooled", s30), ("3oct_july", s30)):
        for kind in ("tuck", "extension"):
            got = {lvl: tuple(win.loc[(s, kind, lvl), ["per_onset_from_s", "per_onset_to_s"]]) for lvl in want}
            assert got == want, (s, kind)
    pairs = pd.read_parquet(root / "_data" / "M_pairs.parquet")                 # the labels the data layer gave
    checked = 0
    for cohort, s in (("odor10sp", "odor10sp"), ("sensitivity", "sensitivity_pre"), ("3oct_july", "3oct_july")):
        for lvl in o10:
            a, b = win.loc[(s, "tuck", lvl), ["per_onset_from_s", "per_onset_to_s"]]
            x = pairs.loc[(pairs.cohort == cohort) & (pairs.window == lvl), "per_onset_s"]
            assert x.between(a, b, inclusive="left").all(), (cohort, lvl)
            checked += len(x)
    assert checked == len(pairs)
    # what the spans mean: the windows add up to the whole-trace cohort row, the odors to the primary row
    prim = pd.read_csv(out / "M_primary_lags.csv").set_index(["set", "kind"])
    for r in cond[cond.split == "cohort_phase"].itertuples():
        assert win.loc[(r.set, r.kind)].n.sum() == r.n, (r.set, r.kind)
    for (s, k), g in cond[cond.split == "odor"].groupby(["set", "kind"]):
        assert g.n.sum() == prim.loc[(s, k), "n"], (s, k)


def test_event_counts_count_events_outside_the_trace(built):                     # Review Focus 2
    root, lay = built
    c = pd.read_csv(root / "M_lead_lag" / "M_event_counts.csv")
    out = c[c.status == ll.OUTSIDE_TRACE]
    assert out.n_events.sum() == lay["n_outside"] > 0 and set(out.kind) == {"tuck", "abd_move"}
    per_in = c[(c.status != ll.OUTSIDE_TRACE) & c.kind.isin(ll.PER_KINDS)]
    assert per_in.n_events.sum() == len(pd.read_parquet(root / "_data" / "M_pairs.parquet"))


def test_holm_within_each_table(built):
    root, _ = built
    for name, p in (("M_group_tests.csv", "p_perm"), ("M_window_tests.csv", "p_signflip"),
                    ("M_jitter_null.csv", "p_sync"), ("M_xcorr_clusters.csv", "p")):
        df = pd.read_csv(root / "M_lead_lag" / name)
        if len(df):
            np.testing.assert_allclose(df.p_holm, fs.holm(df[p]), equal_nan=True, err_msg=name)


def test_comparison_tables_read_c3_and_g2(built):
    root, _ = built
    vs = pd.read_csv(root / "M_lead_lag" / "M_vs_C3_G2.csv")
    c2 = pd.read_csv(root / "C_abdomen_coupling" / "C2_curl_within_1s.csv").query("when == 'all'")
    c3 = vs[vs.source.str.startswith("C3")].merge(c2, on=["kind", "group"])
    assert len(c3) == len(c2) and np.allclose(c3.median_ms, 1000 * c3.median_lag_s)
    assert {"M detector onsets (up + down moves)", "M refined (estimator A)",
            "G2 (10 Hz, raw, whole trial)", "M (40 Hz, raw, whole trial)"} <= set(vs.source)
    cur = pd.read_csv(root / "M_lead_lag" / "M_vs_G2_curves.csv")
    assert cur.lag_ms.abs().max() <= 1000 and set(cur.source) >= {"G2 (10 Hz, raw, whole trial)"}


def test_all_runs_the_stored_speed_sensitivity_before_the_gate(tmp_path, monkeypatch):
    """``all`` keeps the coordinator's sensitivity row: the stored-abd_speed gate runs first, so the gate that
    ``plot`` reads carries it (a re-run from scratch must not silently drop it)."""
    fx.install(monkeypatch, pl, fx.make_layer())
    monkeypatch.setattr(sim, "SHIFTS", (0.0, 1.0))
    seen, real = [], pl.cmd_simulate
    monkeypatch.setattr(pl, "cmd_simulate", lambda a: seen.append(a.b_abd_speed) or real(a))
    monkeypatch.setattr(pl, "cmd_analyze", lambda a: 0)
    monkeypatch.setattr(pl, "cmd_plot", lambda a: 0)
    pl.main(["all", "--root", str(tmp_path), "--workers", "1", "--reps", "2", "--n-flies", "8"])
    assert seen == ["stored", "matched"]
    gate = json.loads((tmp_path / "M_lead_lag" / "M_sim_gate.json").read_text())
    assert gate["b_abd_speed"] == "matched" and gate["sensitivity_stored_abd_speed"] is not None


def test_training_group_test_uses_the_whole_trial_like_the_condition_table(built):   # Analyses r2 item 4
    root, _ = built
    out = root / "M_lead_lag"
    g = pd.read_csv(out / "M_group_tests.csv").query("contrast == 'training' and estimator == 'A'")
    cond = pd.read_csv(out / "M_lags_by_condition.csv").query("split == 'training'")
    assert len(g) == 2
    for r in g.itertuples():
        for lvl, n, nf in (("trained", r.n_a, r.n_flies_a), ("control", r.n_b, r.n_flies_b)):
            c = cond[(cond.level == lvl) & (cond.kind == r.kind)].iloc[0]
            assert (n, nf) == (c.n, c.n_flies), (r.kind, lvl)


def test_training_pairs_outside_the_span_reach_the_group_test():                    # Analyses r2 item 4, direct
    lay = fx.make_layer(n_flies=10)
    b = pl.build_data(lay["trials"], lay["events"], lay["traces"], workers=1)
    pairs, trials = b["pairs"].copy(), b["trials"]
    kept = pairs[pairs.kept & (pairs.kind == "tuck")]
    tr_keys = set(trials.loc[trials.cohort == "odor10sp", "trial_key"])
    pairs.loc[kept[kept.trial_key.isin(tr_keys)].index[:6], "per_onset_s"] = 20.0         # outside -10..+10 s
    tp = pl._trial_peaks({"lags": np.arange(-40, 41), "keys": trials.trial_key.to_numpy(),
                          **{f"obs_{s}": np.full((len(trials), 81), np.nan) for s in ll.SEGMENTS}})
    g = pl.group_tests_table(pairs, tp, trials, n_boot=20, n_perm=20).query(
        "contrast == 'training' and estimator == 'A' and kind == 'tuck'").iloc[0]
    sets = pl.analysis_sets(trials)
    want = [len(pl._pair_rows(pairs, trials, sets["odor10sp"] & (trials.group == lvl), kind="tuck", span=False)
                .lag_s.dropna()) for lvl in ("trained", "control")]
    assert [g.n_a, g.n_b] == want


@pytest.fixture(scope="module")
def built_powered_3oct(tmp_path_factory):
    root = tmp_path_factory.mktemp("m_root_3oct")
    with pytest.MonkeyPatch.context() as mp:            # 3Oct: 20 flies, over the 8-fly floor
        lay = fx.build_and_analyze(root, mp, with_3oct=True, extra_odor=True, lag_frames=-4.0, n_flies_3oct=10)
    return root, lay


def test_3oct_july_is_its_own_holm_family_in_every_table(built_powered_3oct):        # Analyses r2 item 3 (R5)
    root, _ = built_powered_3oct
    for name, p in (("M_window_tests.csv", "p_signflip"), ("M_jitter_null.csv", "p_sync"),
                    ("M_xcorr_clusters.csv", "p"), ("M_group_tests.csv", "p_perm")):
        df = pd.read_csv(root / "M_lead_lag" / name)
        is3 = df["set"].eq("3oct_july") if "set" in df else pd.Series(False, index=df.index)
        for part in (df[is3], df[~is3]):
            if len(part):
                np.testing.assert_allclose(part.p_holm, fs.holm(part[p]), equal_nan=True, err_msg=name)
        if name != "M_group_tests.csv":
            assert is3.any() and df.loc[is3, p].notna().any(), f"{name}: 3Oct must be powered in this fixture"
    j = pd.read_csv(root / "M_lead_lag" / "M_jitter_null.csv")
    j3 = j[j.set == "3oct_july"]
    assert len(j3) == 2 and j3.tested.all()
    assert not np.allclose(j3.p_holm, fs.holm(j.p_sync)[j.set.eq("3oct_july").to_numpy()], equal_nan=True) \
        or len(j) == 2                                  # a joint family would give different adjusted p values


def test_cohort_labels_take_their_test_dates_from_the_trial_table():
    """Fix1212: the data layer's cohort labels are month-free; M adds each cohort's test dates read off the
    trial table it analyses (``cd.date_range_text``), never a typed-in range or month tag. The fixture's dates
    are unlike the real ones, so a hand-typed date fails here, and so does a label that lost its date."""
    tr = fx.make_layer(n_flies=3)["trials"]
    o10 = pl.set_label("odor10sp", tr)
    assert o10 == f"{cd.COHORTS['odor10sp'].label} (2031-03-01 to 2031-03-03)"
    assert pl.set_label("odor10sp_control", tr) == o10 + ", control only"
    assert pl.set_label("sensitivity", tr) == f"{cd.COHORTS['sensitivity'].label} (2031-01-10 to 2031-01-12)"
    moved = tr.assign(date=np.where(tr["cohort"] == "odor10sp", "2032-06-15", tr["date"]))
    assert pl.set_label("odor10sp", moved) == f"{cd.COHORTS['odor10sp'].label} (2032-06-15 to 2032-06-15)"
    for w in cd.SENSITIVITY_SETS:                                                    # D1 names unchanged
        assert pl.set_label(f"sensitivity_{w}", tr) == cd.SENSITIVITY_SET_LABELS[w]
    assert pl.set_label("3oct_july", tr) == cd.COHORTS["3oct_july"].label          # its name, not a test date
    with pytest.raises(ValueError):                                                  # never silently undated
        pl.set_label("odor10sp", tr[tr["cohort"] != "odor10sp"])


def test_figure_caveats_take_their_test_dates_from_the_data():
    """Fix1212: the footer's date confound reads both ranges and their shared test days off the trial table."""
    from scripts.analysis import per_leadlag_figs as plf
    tr = fx.make_layer(n_flies=3)["trials"]
    dates = pl.cohort_test_dates(tr)
    assert dates == {"odor10sp": "2031-03-01 to 2031-03-03", "sensitivity": "2031-01-10 to 2031-01-12",
                     "n_shared_days": 0}
    c = plf.caveats(dates)
    assert "Odor10sP tested 2031-03-01 to 2031-03-03, Sensitivity 2031-01-10 to 2031-01-12: no shared test day" in c
    assert "09:40" in c and "day-window" in c
    both = tr.assign(date=np.where(tr["cohort"] == "sensitivity", "2031-03-02", tr["date"]))
    c2 = plf.caveats(pl.cohort_test_dates(both))
    assert "Sensitivity 2031-03-02 to 2031-03-02: 1 shared test day" in c2 and "no shared test day" not in c2


TYPED_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b"                                     # ISO date
                        r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b"   # "Nov 24"
                        r"|\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\)"            # "(Dec)"
                        r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* vs "          # "Dec vs Nov"
                        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b")
M_CODE = ("scripts/analysis/per_leadlag.py", "scripts/analysis/per_leadlag_figs.py", "src/per_analysis/leadlag.py",
          "src/per_analysis/leadlag_sim.py")


def test_m_code_types_no_test_date_or_month_tag():
    """Fix1212: M's test dates come from the data (``cd.date_range_text``), so its code holds none."""
    root = Path(__file__).resolve().parents[1]
    hits = [f"{f}:{i}: {line.strip()}" for f in M_CODE
            for i, line in enumerate((root / f).read_text().splitlines(), 1) if TYPED_DATE.search(line)]
    assert not hits, "\n".join(hits)
