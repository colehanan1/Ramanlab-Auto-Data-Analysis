"""R: phase portraits (spec §15), CLI, figures and animation, on a synthetic data layer."""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import phase_portraits as pp
from scripts.analysis import per_phase_portraits as cli
from _portraits_fixtures import install, make_layer, run_cli


def read(path):
    """A result CSV with its text columns as str and empty cells as "" (an all-empty column reads as NaN)."""
    df = pd.read_csv(path)
    for c in ("label", "label_a", "label_b", "sense", "control_note", "note", "odor_label", "sset", "phases",
              "flies_dropped"):
        if c in df:
            df[c] = df[c].fillna("").astype(str)
    return df


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    """Two built and analyzed roots: 'plain' (Odor10sP + Sensitivity) and 'with3' (plus 3Oct July)."""
    out = {}
    for name, kw in (("plain", {}), ("with3", {"with_3oct": True})):
        root = tmp_path_factory.mktemp(name)
        if name == "plain":                                              # earlier parts' tables, for R_comparison
            (root / "G_abdomen_phase").mkdir()
            pd.DataFrame(dict(group=["Odor10sP Trained", "Sensitivity"], n_trials=[207, 3083], peak_r=[0.18, 0.2],
                              peak_lag_s=[0.0, 0.0], r_at_0=[0.18, 0.2], null_r_at_0=[-0.01, -0.007])).to_csv(
                root / "G_abdomen_phase" / "G2_speed_xcorr.csv", index=False)
            (root / "C_abdomen_coupling").mkdir()
            pd.DataFrame(dict(kind=["tuck", "tuck"], group=["Unstarved", "Unstarved"], when=["all", "after onset"],
                              n_events=[2457, 10], n_flies=[271, 5], median_lag_s=[-0.075, 0.1],
                              abdomen_first_pct=[53.7, 40.0], p_holm=[0.005, 0.5])).to_csv(
                root / "C_abdomen_coupling" / "C2_curl_within_1s.csv", index=False)
        with pytest.MonkeyPatch.context() as mp:
            install(mp, *make_layer(**kw), layer_dir=root / "layer")
            assert run_cli(root, "build") == 0 and run_cli(root, "analyze") == 0
        out[name] = root
    return out


def test_build_writes_the_pool_reordered_traces_and_correlograms(roots):
    _, traces = make_layer()
    d = roots["plain"] / "_data"
    r = pd.read_parquet(d / "R_trials.parquet")
    assert len(r) == 480 and list(r["trial_key"]) == sorted(r["trial_key"])
    assert set(r.loc[r["cohort"] == "sensitivity", "phase"]) == {"pretest", "testing"}       # D1
    tr = np.load(d / "R_traces.npz", allow_pickle=False)
    sw = pp.window_frames(cd.T, pp.STORE_WIN_S)
    assert list(tr["keys"]) == list(r["trial_key"]) and np.allclose(tr["t"], cd.T[sw])
    i = [list(traces["keys"]).index(k) for k in r["trial_key"]]
    for s in ("abd_dist", "per_eu"):                                    # re-ordered despite the reversed loader
        assert np.array_equal(tr[s], traces[s][i][:, sw], equal_nan=True)
    xc = np.load(d / "R_xcorr.npz", allow_pickle=False)
    aw = pp.window_frames(tr["t"], pp.AREA_WIN_S)
    assert list(xc["lags"]) == list(range(-120, 121)) and xc["null"].shape == (3, 480, 241)
    _, ref = pp.trial_xcorr(tr["per_eu"][:5, aw], tr["abd_dist"][:5, aw], 120)
    assert np.allclose(xc["obs"][:5], ref, atol=1e-6, equal_nan=True)
    P, rows = xc["partners"], np.arange(len(r))
    fly, odor, phase = (r[c].to_numpy() for c in ("fly_id", "odor", "phase"))
    assert ((P >= 0) & (P < len(r))).all()                              # every synthetic stratum has partners
    assert (fly[P] != fly[rows]).all() and (odor[P] == odor[rows]).all() and (phase[P] == phase[rows]).all()
    for c, sign, lag in (("odor10sp", -1, 0.2), ("sensitivity", 1, -0.2)):     # planted on responded trials
        m = ((r["cohort"] == c) & r["responded"].eq(True).fillna(False)).to_numpy()
        assert abs(pp.peak_lag(xc["lags"], sign * np.nanmean(xc["obs"][m], 0), cd.FPS)[0] - lag) <= 0.025


def test_build_skips_existing_outputs_unless_forced(roots, tmp_path, monkeypatch, capsys):
    root = tmp_path / "r"
    shutil.copytree(roots["plain"], root)
    f = root / "_data" / "R_trials.parquet"
    before = f.stat().st_mtime_ns
    install(monkeypatch, *make_layer(), layer_dir=tmp_path / "layer")
    assert run_cli(root, "build") == 0 and f.stat().st_mtime_ns == before
    assert "[build] outputs exist; use --force to rebuild" in capsys.readouterr().out
    assert run_cli(root, "build", "--force") == 0 and f.stat().st_mtime_ns != before
    install(monkeypatch, None, None, layer_dir=tmp_path / "none")
    assert run_cli(tmp_path / "empty", "build") == 1
    assert "[build] data layer missing: run per_coupling_data.py build first" in capsys.readouterr().out
    trials, traces = make_layer(with_3oct=True)
    trials.loc[trials["cohort"].eq("3oct_july") & trials["odor"].eq(pp.IAA), "odor"] = "acv"   # a stale layer (F1)
    install(monkeypatch, trials, traces, layer_dir=tmp_path / "stale_layer")
    with pytest.raises(ValueError, match="acv"):
        run_cli(tmp_path / "stale", "build")
    assert not (tmp_path / "stale" / "_data" / "R_trials.parquet").exists()


def test_analyze_writes_every_table_with_its_columns(roots, tmp_path, capsys):
    out = roots["plain"] / "R_phase_portraits"
    for name, cols in (("R_cells.csv", cli.CELL_COLUMNS), ("R_area_tests.csv", cli.TEST_COLUMNS),
                       ("R_area_by_odor.csv", cli.ODOR_COLUMNS), ("R_primary.csv", cli.PRIMARY_COLUMNS),
                       ("R_comparison.csv", cli.COMPARISON_COLUMNS), ("R_pool_counts.csv", pp.POOL_COLUMNS)):
        assert list(read(out / name).columns) == cols
    pool = read(out / "R_pool_counts.csv").set_index("arm")                # review item 7: kept = the pool
    r = pd.read_parquet(roots["plain"] / "_data" / "R_trials.parquet")
    assert pool["n_trials_kept"].to_dict() == {a: int(pp.arm_mask(r, a).sum()) for a in pp.R_ARMS[:4]}
    assert (pool["n_trials_loaded"] - pool["n_trials_no_abdomen"] == pool["n_trials_kept"]).all()
    cells = read(out / "R_cells.csv")
    assert len(cells) == 42 and cells["cell_id"].is_unique and cells["powered"].all()
    assert cells["t_peak_per_s"].between(0.8, 1.3).all()                # largest excursion at the bump peak, 1 s
    comp = read(out / "R_comparison.csv")
    g2, c3 = comp[comp["source"] == "G2"], comp[comp["source"] == "C3"]
    assert len(g2) == 2 * 5 and g2.loc[(g2["group"] == "Sensitivity") & (g2["quantity"] == "peak_r"), "value"].item() == 0.2
    assert len(c3) == 5 and (c3["kind"] == "tuck").all()                # only the when == "all" row is copied
    z = np.load(roots["plain"] / "_data" / "R_cells.npz", allow_pickle=False)
    assert list(z["cell_ids"]) == list(cells["cell_id"]) and z["x_median"].shape == (42, 641) and "x_mean" not in z
    assert z["xc_mean"].shape == (42, 241) and z["delay_x"].shape == (42, 401) and z["ell_axes"].shape == (42, 4, 2)
    i, aw = list(cells["cell_id"]).index("cohort|odor10sp|all|pooled"), pp.window_frames(z["t"], pp.AREA_WIN_S)
    row = cells.iloc[i]                                                 # review item 7: traceable ranges
    assert row["per_dir"] == -1 and row["per_range_eu"] == pytest.approx(np.ptp(z["y_mean"][i][aw]), rel=1e-4)
    assert row["abd_range_eu"] == pytest.approx(np.ptp(z["x_median"][i][aw]), rel=1e-4)
    meta = json.loads((out / "R_run_meta.json").read_text())
    assert (meta["params"]["n_boot"], meta["n_shuffle"], meta["n_cells"], meta["n_powered"], meta["n_tests"]) == (
        200, 3, 42, 42, 33)                                             # n_shuffle sits in the folder (§18.7)
    assert run_cli(tmp_path, "analyze") == 1 and "[analyze] run build first" in capsys.readouterr().out


def test_primary_recovers_the_planted_senses(roots):
    out = roots["plain"] / "R_phase_portraits"
    p = read(out / "R_primary.csv").set_index("id")
    assert list(p["kind"]) == ["cohort"] * 4 + ["contrast"] * 3
    s = p.loc["cohort|odor10sp|all|pooled"]
    assert s["sense"] == "PER leads" and s["hi"] < 0 and s["per_dir"] == -1      # a PER dip, abdomen 0.2 s late
    for st_ in cd.SENSITIVITY_SETS:
        u = p.loc[f"cohort|sensitivity_{st_}|all|pooled"]
        assert u["sense"] == "abdomen leads" and u["lo"] > 0 and u["per_dir"] == 1
        c = p.loc[f"starved_vs_unstarved_{st_}"]
        assert c["estimate"] < 0 and c["hi"] < 0 and c["p"] <= 0.01 and c["sset"] == st_
        assert (c["n_trials"], c["n_flies"]) == ((320, 32) if st_ == "pooled" else (224, 32))
    con = p[p["kind"] == "contrast"]
    assert np.allclose(con["p_holm"], fs.holm(con["p"].to_numpy()))              # Holm across the three sets (D1)
    cells = read(out / "R_cells.csv").set_index("cell_id")
    assert cells.loc["cohort|odor10sp|all|pooled", "area"] > 0                    # drawn counter-clockwise ...
    assert cells.loc["cohort|odor10sp|all|pooled", "lead_area"] < 0               # ... but the PER dips: PER leads
    for cid, lag in (("responded|odor10sp|responder|pooled", 0.2), ("responded|sensitivity_post|responder|pooled", -0.2)):
        row = cells.loc[cid]
        assert abs(row["xc_lag_s"] - lag) <= 0.025 and row["xc_above_null"] and row["control_note"] == ""
        assert np.sign(row["area_delay"]) == np.sign(row["area"])


def test_holm_within_each_table_and_responder_split(roots):
    out = roots["plain"] / "R_phase_portraits"
    for name in ("R_area_tests.csv", "R_area_by_odor.csv"):
        t = read(out / name)
        assert np.allclose(t["p_holm"], fs.holm(t["p"].to_numpy()), equal_nan=True)
    assert len(read(out / "R_area_by_odor.csv")) == 12                      # 4 odors x 3 Sensitivity sets
    t = read(out / "R_area_tests.csv").set_index("test_id")
    assert len(t) == 18
    for arm, sign in (("odor10sp", -1), *((f"sensitivity_{s}", 1) for s in cd.SENSITIVITY_SETS)):
        row = t.loc[f"{arm}_responders_vs_non_responders"]                   # planted: a lag on responded trials
        assert (row["kind"], row["statistic"]) == ("within", "lead_narea") and row["p"] <= 0.01
        assert row["n_mixed_units"] == (32 if arm == "sensitivity_pooled" else 16)   # strata = fly x phase
        assert np.sign(row["d"]) == sign and ((row["d_lo"] > 0) if sign > 0 else (row["d_hi"] < 0))


def test_contrasts_with_a_guarded_cell_say_no_lead_difference_is_read(roots, tmp_path, monkeypatch):
    root = tmp_path / "r"
    shutil.copytree(roots["plain"], root)
    cid, g = "cohort|sensitivity_post|all|pooled", pp.SENSES[4]
    (root / "_data" / "R_cache" / f"cell_{hashlib.sha1(cid.encode()).hexdigest()[:16]}.npz").unlink()
    real = pp.summarize_cell                                            # only this cell is recomputed
    monkeypatch.setattr(pp, "summarize_cell", lambda *a, **k: {**real(*a, **k), "sense": g})
    assert run_cli(root, "analyze") == 0
    out = root / "R_phase_portraits"
    lab = read(out / "R_cells.csv").set_index("cell_id").loc[cid, "label"]
    p = read(out / "R_primary.csv").set_index("id")
    assert p.loc[cid, "sense"] == g and np.isfinite(p.loc["starved_vs_unstarved_post", "p"])   # still tested
    assert p.loc["starved_vs_unstarved_post", "note"] == f"not a lead difference ({lab}: {g})"
    assert (p.loc[["starved_vs_unstarved_pre", "starved_vs_unstarved_pooled"], "note"] == "").all()
    t = read(out / "R_area_tests.csv").set_index("test_id")
    hit = ((t["cell_a"] == cid) | (t["cell_b"] == cid)).to_numpy()    # the shape and control-only checks
    assert hit.sum() == 2 and t.loc[hit, "note"].str.contains(g, regex=False).all()
    assert (t.loc[~hit, "note"] == "").all()


def test_analyze_resumes_from_its_cache_and_resets_when_parameters_change(roots, tmp_path, monkeypatch):
    root = tmp_path / "r"
    shutil.copytree(roots["plain"], root)
    cache = root / "_data" / "R_cache"
    cells = sorted(cache.glob("cell_*.npz"))
    assert len(cells) == 42 and len(list(cache.glob("test_*.json"))) == 33
    before = read(root / "R_phase_portraits" / "R_cells.csv")
    calls, real = [], pp.summarize_cell
    monkeypatch.setattr(pp, "summarize_cell", lambda *a, **k: calls.append(1) or real(*a, **k))
    for f in cells[:5]:
        f.unlink()                                                      # an interrupted run
    assert run_cli(root, "analyze") == 0 and len(calls) == 5
    pd.testing.assert_frame_equal(read(root / "R_phase_portraits" / "R_cells.csv"), before)
    calls.clear()
    assert run_cli(root, "analyze", "--n-boot", "150") == 0 and len(calls) == 42    # parameters changed
    assert json.loads((cache / "_params.json").read_text())["n_boot"] == 150
    calls.clear()
    meta = root / "_data" / "R_build_meta.json"
    meta.write_text(meta.read_text() + " ")                            # a new build resets the cache too
    assert run_cli(root, "analyze", "--n-boot", "150") == 0 and len(calls) == 42


def test_underpowered_cells_have_no_numbers_and_are_not_tested(roots):
    out = roots["with3"] / "R_phase_portraits"
    c = read(out / "R_cells.csv").set_index("cell_id").loc["tuck|3oct_july|onset_tuck|pooled"]
    assert not c["powered"] and c["note"] == "underpowered (n = 16 trials, 16 flies)" and c["sense"] == ""
    assert c[["area", "lead_area", "lead_area_lo", "lead_area_hi", "lead_narea", "per_dir", "xc_lag_s",
              "area_delay"]].isna().all()
    assert c["control_note"] == pp.CONTROL_NOTES["underpowered"]
    t = read(out / "R_area_tests.csv").set_index("test_id").loc["3oct_july_onset_tuck_vs_no_onset_tuck"]
    assert t["note"] == "underpowered cell: not tested" and np.isnan(t["p"]) and np.isnan(t["p_holm"])
    z = np.load(roots["with3"] / "_data" / "R_cells.npz", allow_pickle=False)
    i = list(z["cell_ids"]).index("tuck|3oct_july|onset_tuck|pooled")
    assert np.isfinite(z["x_median"][i]).all() and np.isnan(z["ell_axes"][i]).all()


def test_3oct_cells_and_the_batch_level_test_appear_only_with_3oct_rows(roots):
    p_out, w_out = roots["plain"] / "R_phase_portraits", roots["with3"] / "R_phase_portraits"
    pc, wc = read(p_out / "R_cells.csv"), read(w_out / "R_cells.csv")
    assert not pc["cell_id"].str.contains("3oct_july").any() and len(wc) == 52
    assert wc.set_index("cell_id").loc["cohort|3oct_july|all|pooled", "n_trials"] == 64   # 4 odors incl. IAA (F1)
    wt, pt = read(w_out / "R_area_tests.csv").set_index("test_id"), read(p_out / "R_area_tests.csv").set_index("test_id")
    b = wt.loc["3oct_july_trained_vs_control"]
    assert b["unit"] == "batch" and b["n_units_a"] == b["n_units_b"] == 4 and np.isfinite(b["p"])
    assert {"3oct_july_vs_odor10sp", *(f"3oct_july_vs_sensitivity_{s}" for s in cd.SENSITIVITY_SETS)} <= set(wt.index)
    assert len(wt) == 25 and len(read(w_out / "R_primary.csv")) == 8 and len(read(p_out / "R_primary.csv")) == 7
    same = wc[wc["cell_id"].isin(pc["cell_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(same, pc)                             # adding 3Oct changes no other number
    pd.testing.assert_frame_equal(wt.loc[pt.index].drop(columns="p_holm"), pt.drop(columns="p_holm"))
    assert (w_out / "R_area_by_odor.csv").read_bytes() == (p_out / "R_area_by_odor.csv").read_bytes()
    wpool, ppool = (read(o / "R_pool_counts.csv").set_index("arm") for o in (w_out, p_out))
    j = wpool.loc["3oct_july"]                                          # review item 7: the PER-only fly (F4)
    assert (j["n_trials_loaded"], j["n_trials_no_abdomen"], j["n_trials_kept"], j["n_flies_dropped"]) == (69, 5, 64, 1)
    assert j["flies_dropped"] == "3Oct-Training-24-0.1/july_18_batch_1/fly1"
    pd.testing.assert_frame_equal(wpool.drop(index="3oct_july"), ppool)


def test_analyze_with_two_workers_matches_one_worker(roots, tmp_path):
    root = tmp_path / "r"
    shutil.copytree(roots["plain"], root)
    shutil.rmtree(root / "_data" / "R_cache")
    assert run_cli(root, "analyze", "--workers", "2") == 0
    for name in ("R_cells.csv", "R_primary.csv", "R_area_tests.csv", "R_area_by_odor.csv"):
        assert (root / "R_phase_portraits" / name).read_bytes() == \
            (roots["plain"] / "R_phase_portraits" / name).read_bytes()
