"""R: phase portraits (spec §15), CLI, figures and animation, on a synthetic data layer."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import phase_portraits as pp
from scripts.analysis import per_phase_portraits as cli
from scripts.analysis import per_phase_portraits_figs as figs
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.text import Text
from per_analysis import fig_style as st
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
    pd.testing.assert_frame_equal(wt.loc[pt.index], pt)                 # p_holm included: 3Oct is its own Holm family
    oct_ids = [i for i in wt.index if i.startswith("3oct_july")]
    assert set(wt.loc[oct_ids, "family"]) == {pp.FAMILY_3OCT} and not (pt["family"] == pp.FAMILY_3OCT).any()
    ok = wt.loc[oct_ids, "p"].dropna()
    assert (wt.loc[ok.index, "p_holm"] >= ok).all() and wt.loc[ok.index, "p_holm"].le(1).all()
    assert (w_out / "R_area_by_odor.csv").read_bytes() == (p_out / "R_area_by_odor.csv").read_bytes()
    wpool, ppool = (read(o / "R_pool_counts.csv").set_index("arm") for o in (w_out, p_out))
    j = wpool.loc["3oct_july"]                                          # review item 7: the PER-only fly (F4)
    assert (j["n_trials_loaded"], j["n_trials_no_abdomen"], j["n_trials_kept"], j["n_flies_dropped"]) == (69, 5, 64, 1)
    assert j["flies_dropped"] == "3Oct-Training-24-0.1/july_18_batch_1/fly1"
    pd.testing.assert_frame_equal(wpool.drop(index="3oct_july"), ppool)


def _delayed(row, k):
    """row shifted k samples later (k < 0: earlier), NaN where no sample moves in."""
    out = np.full_like(row, np.nan)
    if k > 0:
        out[k:] = row[:-k]
    elif k < 0:
        out[:k] = row[-k:]
    else:
        out[:] = row
    return out


def test_3oct_trained_vs_control_resamples_whole_batches(tmp_path):   # Analyses review round 3, item 1; spec §17 T2
    """Every July batch is all-trained or all-control, so the 3Oct test must bootstrap whole batches.

    Planted: 4 batches of 4 flies per arm; each batch delays its flies' PER by its own amount (+0.6, +0.2, -0.2,
    -0.6 s), so the flies of a batch move together. The cells' own replicates resample 16 flies per arm as if
    independent and give too narrow a CI; resampling the 4 whole batches per arm gives one about 1.8x wider
    (sqrt(4 flies per batch), times the plug-in factors sqrt(3/4) / sqrt(15/16)). The PER is pooled by the mean,
    so the planted effect is linear in the drawn mix (a median-pooled abdomen would snap to one mode)."""
    trials, traces = make_layer(with_3oct=True, n_flies_3oct=32, oct_flies_per_batch=4)
    per = traces["per_eu"].copy()
    oct_ = trials["cohort"].eq("3oct_july").to_numpy()
    for group in ("trained", "control"):
        batches = sorted(trials.loc[oct_ & trials["group"].eq(group).to_numpy(), "batch"].unique())
        for k, batch in enumerate(batches):                 # a 5th trained batch holds only the PER-only fly
            for i in np.flatnonzero(oct_ & trials["batch"].eq(batch).to_numpy()):
                per[i] = _delayed(per[i], (24, 8, -8, -24, 0)[k])
    root = tmp_path / "r"
    with pytest.MonkeyPatch.context() as mp:
        install(mp, trials, {**traces, "per_eu": per}, layer_dir=root / "layer")
        assert run_cli(root, "build") == 0 and run_cli(root, "analyze") == 0
    tests = read(root / "R_phase_portraits" / "R_area_tests.csv").set_index("test_id")
    cache = root / "_data" / "R_cache"

    def cell_reps_ci(a, b):                     # the CI the two cells' own (whole-fly) replicates give
        ra, rb = (cli._load_cell(cache / f"cell_{cli._sha1(c)[:16]}.npz", c)["lead_area_reps"] for c in (a, b))
        return pp.ci_from_reps(np.asarray(ra, float) - np.asarray(rb, float))[:2]

    b = tests.loc["3oct_july_trained_vs_control"]
    lo, hi = cell_reps_ci(b["cell_a"], b["cell_b"])
    assert b["unit"] == "batch" and (b["n_units_a"], b["n_units_b"]) == (4, 4)
    assert b["n_flies_a"] == b["n_flies_b"] == 16
    assert b["d_hi"] - b["d_lo"] > 1.4 * (hi - lo), (b["d_lo"], b["d_hi"], lo, hi)
    f = tests.loc["odor10sp_trained_vs_control"]            # a fly-unit contrast keeps the cells' own replicates
    lo, hi = cell_reps_ci(f["cell_a"], f["cell_b"])
    assert f["unit"] == "fly" and np.allclose([f["d_lo"], f["d_hi"]], [lo, hi], rtol=1e-5)


def test_analyze_with_two_workers_matches_one_worker(roots, tmp_path):
    root = tmp_path / "r"
    shutil.copytree(roots["plain"], root)
    shutil.rmtree(root / "_data" / "R_cache")
    assert run_cli(root, "analyze", "--workers", "2") == 0
    for name in ("R_cells.csv", "R_primary.csv", "R_area_tests.csv", "R_area_by_odor.csv"):
        assert (root / "R_phase_portraits" / name).read_bytes() == \
            (roots["plain"] / "R_phase_portraits" / name).read_bytes()


def test_plot_writes_every_figure_and_r3b_only_with_3oct(roots, tmp_path, capsys):
    for name, n in (("plain", 6), ("with3", 7)):
        root = tmp_path / name
        shutil.copytree(roots[name], root)
        assert run_cli(root, "plot") == 0
        pngs = sorted(p.name for p in (root / "R_phase_portraits").glob("*.png"))
        assert pngs == sorted(v for k, v in figs.FIGURES.items() if name == "with3" or k != "R3b")
        assert f"[plot] wrote {n} figures" in capsys.readouterr().out
    assert run_cli(tmp_path / "nothing", "plot") == 1
    assert "[plot] run analyze first" in capsys.readouterr().out


@pytest.mark.parametrize("fig_id", ["R1", "R2", "R3", "R3b", "R4", "R5", "R6"])
def test_every_figure_follows_the_rules(roots, fig_id):
    fig = figs.draw(fig_id, figs.plot_inputs(roots["with3"]))
    try:
        assert fig.get_suptitle().rstrip().endswith("?")                                   # §18.1: a question
        texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        assert texts and min(t.get_fontsize() for t in texts) >= 9                        # §18.5
        boxes = {}
        for ax in fig.axes:
            if ax.get_visible():
                boxes.setdefault(tuple(np.round(ax.get_position().bounds, 6)), []).append(ax)
        for group in boxes.values():                                                        # §18.4
            assert len(group) == 1 or all(ax.get_gid() == "companion" for ax in group)
        ports = [ax for ax in fig.axes if ax.get_gid() == "portrait" and ax.get_visible()]
        assert bool(ports) == (fig_id != "R2")
        if ports:
            assert {ax.get_xlabel() for ax in ports} - {""} == {figs.PORTRAIT_X}
            assert {ax.get_ylabel() for ax in ports} - {""} == {figs.PORTRAIT_Y}
            assert len({(ax.get_xlim(), ax.get_ylim()) for ax in ports}) == 1                # shared limits
        allowed = {to_hex(c) for c in (st.ABD, st.PER, st.TEXT, st.TEXT2, st.NULL, *st.GROUP.values())}
        for ax in fig.axes:
            for ln in ax.get_lines():
                if ln.get_gid() in figs.R_GIDS:
                    assert to_hex(ln.get_color()) in allowed                                # §18.3
    finally:
        plt.close(fig)


def test_portraits_carry_time_marks_ellipses_and_the_pure_delay_loop(roots):
    fig = figs.draw("R1", figs.plot_inputs(roots["plain"]))
    try:
        ports = [ax for ax in fig.axes if ax.get_gid() == "portrait"]
        assert len(ports) == 4                                                             # one per arm (D1)
        for ax in ports:
            assert {"0 s", "1 s", "2 s", "5 s", "10 s"} <= {t.get_text() for t in ax.texts}
            assert sum(p.get_gid() == "ellipse" for p in ax.patches) == 4
            delay = [ln for ln in ax.get_lines() if ln.get_gid() == "delay"]
            assert len(delay) == 1 and delay[0].get_linestyle() == ":"
            assert to_hex(delay[0].get_color()) == to_hex(st.TEXT2)
            dots = [ln for ln in ax.get_lines() if ln.get_gid() == "dots"]
            assert len(dots) == 1 and len(dots[0].get_xdata()) == 49                         # -2..10 s every 0.25 s
            assert sum(t.get_gid() == "arrow" for t in ax.texts) == 5                       # -1, 0.75, 1.5, 3.5, 7.5 s
    finally:
        plt.close(fig)


def test_underpowered_panels_are_grey_and_labelled(roots):
    inputs = figs.plot_inputs(roots["with3"])
    fig = figs.draw("R5", inputs)                                                         # 3Oct onset tuck: 16 trials
    try:
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any("underpowered (n = 16 trials, 16 flies)" in s for s in texts)
        grey = [ln for ax in fig.axes for ln in ax.get_lines()
                if ln.get_gid() == "mean" and to_hex(ln.get_color()) == to_hex(st.NULL)]
        assert len(grey) == 1
    finally:
        plt.close(fig)
    fig = figs.draw("R2", inputs)
    try:
        label = inputs["cells"].loc["tuck|3oct_july|onset_tuck|pooled", "label"]
        assert f"{label} · underpowered (n = 16 trials, 16 flies)" in {t.get_text() for t in fig.findobj(Text)}
    finally:
        plt.close(fig)


LEVELS = {"R3": ("trained", "control"), "R3b": ("trained", "control"),
          "R4": ("PER response", "no PER response"), "R5": ("onset tuck (0–3 s)", "no onset tuck")}
LEVEL_CELLS = {"R3": ("training", "trained", "control"), "R3b": ("training", "trained", "control"),
               "R4": ("responded", "responder", "non_responder"), "R5": ("tuck", "onset_tuck", "no_onset_tuck")}


@pytest.mark.parametrize("fig_id", list(LEVELS))
def test_overlays_name_each_level_with_its_style_deflection_and_n(roots, fig_id):        # §18.3; review items 1, 6
    inputs = figs.plot_inputs(roots["with3"])
    split, *levels = LEVEL_CELLS[fig_id]
    fig = figs.draw(fig_id, inputs)
    try:
        axes = [ax for ax in fig.axes if ax.get_gid() in ("portrait", "correlogram") and ax.get_visible()]
        assert axes
        for ax in axes:
            legend = [t.get_text() for t in ax.get_legend().get_texts()]
            powered_styles = []
            for word, level, style, ls in zip(LEVELS[fig_id], levels, ("solid", "dashed"), ("-", "--")):
                c = inputs["cells"].loc[f"{split}|{ax.get_label()}|{level}|pooled"]
                entry = [s for s in legend if s.startswith(f"{word} ({style}):")]
                assert len(entry) == 1 and st.n_text(c["n_trials"], c["n_flies"]) in entry[0], (ax.get_gid(), word)
                if c["powered"]:
                    assert {1.0: "PER extension", -1.0: "PER dip"}[c["per_dir"]] in entry[0]       # review item 1
                    powered_styles.append(ls)
                else:
                    assert "underpowered" in entry[0]
            if ax.get_gid() == "correlogram":                                                       # review item 6
                assert sorted(ln.get_linestyle() for ln in ax.get_lines() if ln.get_gid() == "null") == sorted(
                    powered_styles)
                assert sum(s.startswith("matched-shuffle null, ") for s in legend) == len(powered_styles)
            else:
                ends = [t.get_text() for t in ax.texts if t.get_gid() == "delay_label"]
                assert len(ends) == sum(ln.get_gid() == "delay" for ln in ax.get_lines())
                assert all(e.removeprefix("pure delay, ") in LEVELS[fig_id] for e in ends)
                if fig_id in ("R3", "R3b"):
                    assert {"trained", "control"} <= {t.get_text() for t in ax.texts}           # direct labels (< 3:1)
    finally:
        plt.close(fig)


def test_text_boxes_companions_and_captions_follow_the_lead_and_display_rules(roots):   # review items 1, 2, 6, 8; D1
    inputs = figs.plot_inputs(roots["plain"])
    fig = figs.draw("R1", inputs)
    try:
        words = " ".join(t.get_text().replace("\n", " ") for t in fig.findobj(Text))
        assert "abdomen: median across trials; PER: mean across trials" in words               # F6 subtitle
        assert "starved, after training vs unstarved, naive" in words                          # D1 pre caption
        assert any("single flies" in t.get_text() for lg in fig.legends for t in lg.get_texts())   # per-fly key
        for ax in (a for a in fig.axes if a.get_gid() == "portrait"):
            box = [t.get_text() for t in ax.texts if "PER deflection: " in t.get_text()]
            want = "dip" if ax.get_label() == "cohort|odor10sp|all|pooled" else "extension"    # as planted
            assert len(box) == 1 and f"PER deflection: {want}" in box[0] and "n = " in ax.get_title()
        comp = [ax for ax in fig.axes if ax.get_gid() == "companion" and ax.get_legend() is not None]
        assert comp
        for ax in comp:
            assert {t.get_text() for t in ax.get_legend().get_texts()} == {
                "abdomen median, left axis", "PER mean, right axis"}
    finally:
        plt.close(fig)
    fig = figs.draw("R2", inputs)
    try:
        words = {t.get_text() for t in fig.findobj(Text)}
        assert {"abdomen leads →", "← PER leads", "0 = no net lead"} <= words
        for _, c in inputs["cells"].iterrows():                          # review item 8, D1: deflection and n per row
            dip = {1.0: "PER extension", -1.0: "PER dip"}[c["per_dir"]]  # every "plain" cell is powered
            assert f"{c['label']} · {dip} · {st.n_text(c['n_trials'], c['n_flies'])}" in words
    finally:
        plt.close(fig)


def test_r6_shows_the_3oct_iaa_panel_and_its_odor_note(roots):                           # F1
    fig = figs.draw("R6", figs.plot_inputs(roots["with3"]))
    try:
        ports = {ax.get_label() for ax in fig.axes if ax.get_gid() == "portrait" and ax.get_visible()}
        assert "odor|3oct_july|all|isoamylacetate-1" in ports and "odor|3oct_july|all|paraffinoil-100" not in ports
        notes = [t.get_text() for ax in fig.axes if ax.get_gid() == "note" for t in ax.texts]
        assert notes == ["no paraffin trial; acv channel = IAA 1 %"]
    finally:
        plt.close(fig)


def test_r_code_has_no_hex_colour_literals():
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/per_analysis/phase_portraits.py", "scripts/analysis/per_phase_portraits.py",
                "scripts/analysis/per_phase_portraits_figs.py"):
        assert not re.findall(r"""["']#[0-9a-fA-F]{3,8}["']""", (root / rel).read_text()), rel


@pytest.mark.parametrize("fig_id", ["R1", "R3", "R6"])
def test_legends_text_boxes_and_footers_stay_clear(roots, fig_id):   # §18.3, §18.5: nothing covers data or leaves the figure
    fig = figs.draw(fig_id, figs.plot_inputs(roots["plain"]))
    try:
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        fb = fig.bbox
        for ax in (a for a in fig.axes if a.get_gid() == "companion" and a.get_legend() is not None):
            lb = ax.get_legend().get_window_extent(rend)
            for a in (ax, *[c for c in fig.axes if c.bbox.bounds == ax.bbox.bounds]):
                for ln in a.get_lines():
                    if ln.get_gid() != "signal":
                        continue
                    xy = a.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
                    inside = (xy[:, 0] > lb.x0) & (xy[:, 0] < lb.x1) & (xy[:, 1] > lb.y0) & (xy[:, 1] < lb.y1)
                    assert not inside.any()
        ports = [a for a in fig.axes if a.get_gid() == "portrait" and a.get_visible()]
        for ax in ports:
            for t in ax.texts:
                if "PER deflection: " in t.get_text():
                    tb = t.get_window_extent(rend)
                    assert tb.x1 <= ax.get_window_extent(rend).x1 + 0.12 * ax.get_window_extent(rend).width
        for t in fig.texts:
            tb = t.get_window_extent(rend)
            assert tb.x0 >= fb.x0 - 1 and tb.x1 <= fb.x1 + 1
    finally:
        plt.close(fig)


def test_animate_writes_an_mp4(roots, tmp_path, monkeypatch):
    inputs = figs.plot_inputs(roots["plain"])
    ids = ["cohort|odor10sp|all|pooled", *(f"cohort|sensitivity_{s}|all|pooled" for s in cd.SENSITIVITY_SETS)]
    out = tmp_path / "a.mp4"
    n = figs.render_animation(inputs, ids, out, window=(0.0, 1.0), step=8, dpi=50)   # samples 0, 8, ..., 40
    assert n == 6 and out.read_bytes()[4:8] == b"ftyp"
    root = tmp_path / "r"
    shutil.copytree(roots["plain"], root)
    seen = {}
    monkeypatch.setattr(figs, "render_animation", lambda i, c, p, **k: seen.update(ids=c, path=p) or 1)
    assert run_cli(root, "animate") == 0
    assert seen == {"ids": ids, "path": root / "R_phase_portraits" / "R7_trajectory_animation.mp4"}


TEXT_INKS = {to_hex(st.TEXT), to_hex(st.TEXT2)}
LABEL_GIDS = ("time_label", "delay_label", "direct_label")


def _drawn_path_px(ax, per_segment: int = 8) -> np.ndarray:
    """Display points along every drawn path (cell trajectories, pure-delay loops): the samples plus points on each
    drawn segment (a segment touching a NaN is not drawn), so a box a segment crosses between samples is caught."""
    pts = [np.empty((0, 2))]
    f = np.linspace(0.0, 1.0, per_segment, endpoint=False)[None, :, None]
    for ln in ax.get_lines():
        if ln.get_gid() not in ("mean", "delay"):
            continue
        xy = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float))
        ok = np.isfinite(xy).all(axis=1)
        seg = ok[:-1] & ok[1:]
        a, b = xy[:-1][seg], xy[1:][seg]
        pts += [xy[ok], (a[:, None, :] + f * (b - a)[:, None, :]).reshape(-1, 2)]
    return np.vstack(pts)


@pytest.mark.parametrize("fig_id", ["R1", "R3", "R3b", "R4", "R5", "R6"])
def test_time_labels_do_not_overlap_each_other_or_leave_the_axes(roots, fig_id):   # Analyses review rounds 2 and 3
    """Time, pure-delay and direct labels: in a text ink (the series colour stays on the marker rim and the leader
    line), joined to their path by a leader line, clear of each other, inside the axes, and the pure-delay and
    direct labels clear of every drawn path."""
    fig = figs.draw(fig_id, figs.plot_inputs(roots["with3"]))
    try:
        fig.canvas.draw()                                     # measure the layout as drawn
        rend = fig.canvas.get_renderer()
        n, n_end = 0, 0
        for ax in (a for a in fig.axes if a.get_gid() == "portrait" and a.get_visible()):
            labs = [t for t in ax.texts if t.get_gid() in LABEL_GIDS]
            if not any(t.get_gid() == "time_label" for t in labs):                  # an underpowered panel
                continue
            for t in labs:                                                          # §18: text in text inks
                assert to_hex(t.get_color()) in TEXT_INKS, (fig_id, t.get_text(), to_hex(t.get_color()))
                assert t.arrow_patch is not None, (fig_id, t.get_text())
            rims = {to_hex(ln.get_markeredgecolor()) for ln in ax.get_lines() if ln.get_gid() == "tmark"}
            assert all(to_hex(t.arrow_patch.get_edgecolor()) in rims for t in labs if t.get_gid() == "time_label")
            boxes = [Text.get_window_extent(t, rend) for t in labs]            # the text alone, not its leader line
            n += sum(t.get_gid() == "time_label" for t in labs)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    assert not boxes[i].overlaps(boxes[j]), (fig_id, labs[i].get_text(), labs[j].get_text())
            axb = ax.get_window_extent(rend)
            assert all(b.x0 >= axb.x0 - 2 and b.x1 <= axb.x1 + 2 and b.y0 >= axb.y0 - 2 and b.y1 <= axb.y1 + 2
                       for b in boxes)
            P = _drawn_path_px(ax)
            for t, b in zip(labs, boxes):                                           # §18.5: no label on a path
                if t.get_gid() == "time_label":
                    continue
                n_end += 1
                inside = (P[:, 0] > b.x0) & (P[:, 0] < b.x1) & (P[:, 1] > b.y0) & (P[:, 1] < b.y1)
                assert not inside.any(), (fig_id, ax.get_label(), t.get_text(), int(inside.sum()))
            marks = [ln for ln in ax.get_lines() if ln.get_gid() == "tmark"]       # dots, labelled markers, arrows
            assert len(marks) == sum(t.get_gid() == "time_label" for t in labs)
            assert all(ln.get_markerfacecolor() == "white" for ln in marks)
            dots = [ln for ln in ax.get_lines() if ln.get_gid() == "dots"]
            assert all(ln.get_markerfacecolor() == "white" and ln.get_markersize() >= 4 for ln in dots)
            arrows = [t for t in ax.texts if t.get_gid() == "arrow"]
            assert arrows and all(t.arrow_patch.get_mutation_scale() >= 20 and t.arrow_patch.get_path_effects()
                                  for t in arrows)
        assert n >= 5
        assert (n_end > 0) == (fig_id in figs.OVERLAY)                    # only the overlays carry end labels
    finally:
        plt.close(fig)


def test_label_placement_geometry_helpers():                               # Analyses review round 3, item 2
    from matplotlib.transforms import Bbox
    pts = np.array([[10.5, 10.5], [10.5, 10.5], [60.2, 40.7], [99.9, 49.9], [150.0, 25.0]])   # the last: off grid
    count = figs._Counts(Bbox([[0, 0], [100, 50]]), pts, margin=10)
    got = count(np.array([0.0, 50.0, 0.0]), np.array([0.0, 30.0, 0.0]), np.array([20.0, 70.0, 100.0]),
                np.array([20.0, 45.0, 50.0]))
    assert got.tolist() == [2, 1, 4]
    p = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 5.0]])
    q = np.array([[10.0, 10.0], [10.0, 0.0], [10.0, 5.0]])
    segs = np.array([[0.0, 10.0, 10.0, 0.0], [20.0, 0.0, 20.0, 10.0]])   # the other diagonal; a far vertical
    assert figs._n_crossings(p, q, segs).tolist() == [1, 0, 1]          # an end touching a segment is no crossing
    d = figs._drawn_points(np.array([[0, 0], [4, 0], [np.nan, np.nan], [10, 0], [10, 3]], float), 1.0)
    assert not ((d[:, 0] > 4) & (d[:, 0] < 10)).any()                   # nothing across the NaN gap
    assert {(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (10, 0), (10, 1), (10, 2), (10, 3)} == {tuple(r) for r in d}


def test_overlay_time_labels_name_their_level(roots):
    fig = figs.draw("R5", figs.plot_inputs(roots["plain"]))
    try:
        for ax in (a for a in fig.axes if a.get_gid() == "portrait" and a.get_visible()):
            labs = {t.get_text() for t in ax.texts if t.get_gid() == "time_label"}
            assert {"tuck 0 s", "no tuck 0 s", "tuck 10 s", "no tuck 10 s"} <= labs
    finally:
        plt.close(fig)


def test_r2_draws_the_primary_rows_on_their_own_zoomed_scale(roots):
    inputs = figs.plot_inputs(roots["plain"])
    fig = figs.draw("R2", inputs)
    try:
        zoom = [a for a in fig.axes if a.get_gid() == "zoom"]
        assert len(zoom) == 1 and "own zoomed scale" in zoom[0].get_xlabel()
        shared = [a for a in fig.axes if "shared by every row" in a.get_xlabel()]
        assert len(shared) == 1
        cells = inputs["cells"]
        prim = cells[cells["split"].isin(figs.ZOOM_SPLITS) & cells["powered"].astype(bool)]
        lo, hi = zoom[0].get_xlim()
        assert (prim["lead_area_lo"] >= lo).all() and (prim["lead_area_hi"] <= hi).all() and lo < 0 < hi
        # the zoom scale is set by those rows alone, so it is narrower than the shared one unless a split cell is as small
        assert (hi - lo) <= (shared[0].get_xlim()[1] - shared[0].get_xlim()[0]) + 1e-9
    finally:
        plt.close(fig)


def test_cell_labels_and_footer_carry_no_false_month_claims(roots):      # Critic review rounds 1 and 2
    inputs = figs.plot_inputs(roots["plain"])
    for lab in inputs["cells"]["label"]:
        assert "(Dec)" not in lab and "(Nov)" not in lab
    txt = figs.footer_text("R1", inputs)
    assert "from December" not in txt and "from November" not in txt
    assert "day-window" in txt.lower() or "day window" in txt.lower()
    # provenance numbers come from the fixture's own trial table (R_cohort_facts.csv), not from literals
    facts = read(roots["plain"] / "R_phase_portraits" / "R_cohort_facts.csv").set_index("cohort")
    trials, _ = make_layer()
    for cohort in ("odor10sp", "sensitivity"):
        g = trials[trials["cohort"] == cohort]
        f = facts.loc[cohort]
        assert f["date_first"] == g["date"].min() and f["date_last"] == g["date"].max()
        assert f["n_flies_in_window"] == g["fly_id"].nunique()
        assert f["date_first"] in txt and f["date_last"] in txt
        assert f"{f['first_trial_start_min']}-{f['first_trial_start_max']}" in txt
    s = facts.loc["sensitivity"]
    assert s["n_flies_all_hours"] == s["n_flies_in_window"] + 1
    assert f"{int(s['n_flies_in_window'])} of {int(s['n_flies_all_hours'])} flies" in txt
    for stale in ("206 of 247", "2026-11-24", "11:53", "16:08"):
        assert stale not in txt


@pytest.mark.parametrize("fig_id", ["R1", "R3", "R3b", "R4", "R5", "R6"])
def test_compared_companion_and_correlogram_panels_share_y_limits(roots, fig_id):   # Critic review round 2, item 1
    inputs = figs.plot_inputs(roots["with3" if fig_id == "R3b" else "plain"])
    # make the cells differ ten-fold so an autoscaled panel could not match by accident
    z = inputs["z"]
    z["x_median"] = np.array(z["x_median"], dtype=float)
    z["x_median"][0] = z["x_median"][0] * 10
    fig = figs.draw(fig_id, inputs)
    try:
        comp = [a for a in fig.axes if a.get_gid() == "companion"]
        assert comp
        for key in ("abdomen", "PER"):
            lims = {tuple(np.round(a.get_ylim(), 9)) for a in comp if a.get_ylabel().startswith(key)}
            assert len(lims) == 1, (key, lims)
        xc = [a for a in fig.axes if a.get_gid() == "correlogram"]
        if fig_id != "R6":
            assert xc
        assert len({tuple(np.round(a.get_ylim(), 9)) for a in xc}) <= 1
    finally:
        plt.close(fig)


def _marker_half(ln) -> float:
    """Half the drawn height of a Line2D's marker, in points (edge included)."""
    from matplotlib.markers import MarkerStyle
    m = MarkerStyle(ln.get_marker())
    ext = m.get_path().transformed(m.get_transform()).get_extents()
    return ext.y1 * ln.get_markersize() + ln.get_markeredgewidth() / 2


def test_r2_explains_its_markers_and_names_the_guarded_rows_in_the_zoom(roots):   # Critic r2 item 2; fix 2026-12-12
    inputs = figs.plot_inputs(roots["plain"])
    cells = inputs["cells"].copy()
    pick = cells[cells["split"].isin(figs.ZOOM_SPLITS) & cells["powered"].astype(bool)].index[0]
    cells.loc[pick, "sense"] = figs._GUARDED[0]
    cells["lead_area_delay"] = cells["lead_area"]     # worst case: every pure-delay diamond sits on its estimate
    inputs["cells"] = cells
    fig = figs.draw("R2", inputs)
    try:
        legs = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        joined = " | ".join(legs)
        for must in ("filled circle", "open circle", "open diamond", "grey band"):
            assert must in joined
        # open-items fix 2026-12-12, item 1: a filled circle is every unguarded cell, CI-through-0 rows included
        assert "a lead is read" not in joined
        filled = [s for s in legs if s.startswith("filled circle")]
        assert len(filled) == 1
        for must in ("lead rule applies", "read the CI", "through 0 = no consistent lead", "left of 0 = PER leads",
                     "right of 0 = abdomen leads"):
            assert must in filled[0]
        diamond = [s for s in legs if s.startswith("open diamond")]
        assert len(diamond) == 1 and "just below" in diamond[0]
        zoom = [a for a in fig.axes if a.get_gid() == "zoom"][0]
        cells = inputs["cells"]
        guarded = cells[cells["split"].isin(figs.ZOOM_SPLITS) & cells["powered"].astype(bool)
                        & cells["sense"].isin(figs._GUARDED)]
        notes = {t.get_text() for t in zoom.texts}
        assert len(guarded) > 0
        assert set(guarded["sense"]) <= notes
        # open-items fix 2026-12-12, item 0: no estimate circle is hidden by a pure-delay diamond, in any row
        pt = fig.dpi / 72.0

        def at(ln):                                   # where the marker is drawn, in display pixels (y up)
            return ln.get_transform().transform((ln.get_xdata()[0], ln.get_ydata()[0]))

        n_diamonds = 0
        for ax in fig.axes:
            lines = [ln for ln in ax.get_lines() if ln.get_gid() == "forest"]
            circles = [ln for ln in lines if ln.get_marker() == "o"]
            row = abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1])   # one row unit
            for d in (ln for ln in lines if ln.get_marker() == "D"):
                n_diamonds += 1
                dx, dy = at(d)
                above = []
                for c in circles:
                    assert c.get_zorder() > d.get_zorder()                    # the estimate is drawn on top
                    cx, cy = at(c)
                    reach = (_marker_half(c) + _marker_half(d)) * pt
                    assert abs(dx - cx) >= reach or abs(dy - cy) >= reach       # and the two marks do not touch
                    above.append(cy - dy)
                own = min(above, key=abs)                                       # just below its own row's bar
                assert 0 < own < 0.5 * row
        assert n_diamonds > 0
    finally:
        plt.close(fig)


def test_r2_key_clears_the_axis_labels_and_the_footer(roots):     # open-items fix 2026-12-12 (the longer key)
    fig = figs.draw("R2", figs.plot_inputs(roots["plain"]))
    try:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        keys = [lg.get_window_extent(r) for lg in fig.legends]
        assert keys
        others = [t.get_window_extent(r) for ax in fig.axes if ax.get_visible()
                  for t in [ax.xaxis.label, *ax.get_xticklabels()] if t.get_visible() and t.get_text()]
        others += [t.get_window_extent(r) for t in fig.texts if t.get_text()]     # footer, group heads, header
        assert others
        for k in keys:
            for o in others:
                assert not k.overlaps(o), (k, o)
    finally:
        plt.close(fig)


def test_git_commit_is_marked_dirty_when_the_tree_is_not_clean(tmp_path, monkeypatch):   # Critic review round 2, item 4
    import subprocess
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                       check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    clean = cli._git_commit()
    assert re.fullmatch(r"[0-9a-f]{40}", clean)
    (tmp_path / "f.txt").write_text("b")
    assert cli._git_commit() == clean + "-dirty"


@pytest.mark.parametrize("fig_id", ["R2", "R4", "R5"])
def test_within_fly_figures_say_the_ci_and_the_p_come_from_different_procedures(roots, fig_id):   # Critic r2, item 3
    txt = figs.footer_text(fig_id, figs.plot_inputs(roots["plain"]))
    assert "sign fixed" in txt and "recomputes" in txt and "can disagree" in txt and "Holm p is the test" in txt
