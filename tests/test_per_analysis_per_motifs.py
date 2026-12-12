"""scripts/analysis/per_motifs.py: the checkpointed P CLI on a fake data layer (plan task 9)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from per_analysis import coupling_data as cd
from per_analysis import motif_usage
from per_analysis import motifs
from per_analysis import tuck_review as tr
from scripts.analysis import per_motifs as cli

QUICK = ["--workers", "1", "--points", "3000", "--n-boot", "2", "--n-perm", "200", "--n-boot-ci", "100"]
PLANTED = dict(ari=0.9, n_planted=4, n_motifs=4, n_frames_scored=30_000, median_run_s=2.0, persistence=0.99,
               noise_frac=0.01, oob_acc=0.99)
ODORS10 = ("isoamylacetate-1", "hexanol-0.1", "benzaldehyde-0.1")


def _layer(with_3oct: bool = True, seed: int = 0):
    """A fake data layer shaped like the real one: (trials, traces)."""
    sig, _truth, _fly = motifs.planted_traces(n_flies=26, n_trials=4, seed=seed)
    sig = {k: np.array(v, dtype=np.float32) for k, v in sig.items()}
    recs = []

    def add(i, k, cohort, group, phase, num, odor, dur, dataset, starved, glue, exposed=None):
        batch = f"dec_01_batch_{i}_rig_1"
        fly_id = f"{dataset}/{batch}/fly1"
        key = f"{fly_id}/{phase}_{num}"
        recs.append(dict(
            trial_key=key, cohort=cohort, dataset=dataset, batch=batch, fly_number="1", fly_id=fly_id,
            rig="rig_1", date="2026-12-01", phase=phase, trial_num=num, trial_pos=num, odor=odor,
            odor_label=cd.ODOR_LABELS[odor], odor_on_s=30.0, odor_off_s=30.0 + dur, odor_dur_s=float(dur),
            fps=40.0, eye_px=100.0, start_hour=10.0, group=group, starved=starved, glue=glue,
            exposed_odor=exposed, score=0.0, responded=False, human_score=np.nan, rest_per_px=1.0,
            rest_per_eu=0.1, has_abdomen=True, abd_frac_finite=1.0, n_ext_pre=0, n_tucks_pre=0,
            tuck_onset=False, tuck_odor=False, first_tuck_s=np.nan, starve_h=24.0 if starved else 0.0,
            in_window=True, trial_label=f"{phase}_{num}", odor_raw=odor,
            distances_path=f"/nonexistent/{key}.parquet", geometry_path=None, score_source="production",
            abdomen_unusable=None, ventral_side=1, bend_sign=1, _row=4 * i + k))

    for i in range(10):
        trained = i % 2 == 1
        ds = "IAA-Odor10sP-Training-24-1" if trained else "IAA-Odor10sP-Control-24-1"
        for k in range(3):
            add(i, k, "odor10sp", "trained" if trained else "control", "testing", k + 1,
                ODORS10[k % 3], 10, ds, True, "new")
    for i in range(10, 20):
        for k, (ph, num) in enumerate((("pretest", 1), ("pretest", 2), ("testing", 1), ("testing", 2))):
            add(i, k, "sensitivity", "unstarved", ph, num, ODORS10[k % 2], 30, "IAA-Sensitivity-1-1", False,
                "new", exposed="isoamylacetate-1")
    if with_3oct:
        for i in range(20, 26):
            trained = i % 2 == 1
            ds = "3Oct-Training-24-0.1" if trained else "3Oct-Control-24-0.1"
            for k in range(2):
                add(i, k, "3oct_july", "trained" if trained else "control", "testing", k + 1,
                    "isoamylacetate-1", 30, ds, True, "old")
    trials = pd.DataFrame(recs)
    rows = trials.pop("_row").to_numpy()
    trials.loc[(trials.cohort == "sensitivity") & (trials.fly_id.str.contains("batch_10_"))
               & (trials.phase == "pretest"), "has_abdomen"] = False
    arr = {s: sig[s][rows].copy() for s in motifs.INPUTS}
    is3 = (trials.cohort == "3oct_july").to_numpy()
    for s in motifs.INPUTS:
        arr[s][is3] += 5.0
    gap = int(np.flatnonzero(trials.fly_id.str.contains("batch_0_") & trials.trial_key.str.endswith("testing_2"))[0])
    arr["abd_bend_rel"][gap, 600:700] = np.nan
    trials = trials[list(cd.TRIAL_COLUMNS)].reset_index(drop=True)
    assert list(trials.columns) == list(cd.TRIAL_COLUMNS)
    traces = {"keys": trials["trial_key"].to_numpy(), "t": cd.T, **arr}
    return trials, traces


def _subset(traces, keys, signals):
    pos = {k: i for i, k in enumerate(traces["keys"])}
    idx = np.arange(len(traces["keys"])) if keys is None else np.array([pos[k] for k in keys])
    return {"keys": np.asarray(traces["keys"])[idx], "t": cd.T,
            **{s: traces[s][idx] for s in (signals or motifs.INPUTS)}}


def _install(mp, with_3oct=True):
    trials, traces = _layer(with_3oct)
    mp.setattr(cd, "load_trials", lambda cohorts=None: trials.copy())
    mp.setattr(cd, "load_traces", lambda keys=None, signals=None: _subset(traces, keys, signals))
    mp.setattr(motifs, "_embed", lambda X, seed: PCA(2, random_state=seed).fit_transform(X).astype(np.float32))
    mp.setattr(motifs, "_cluster", lambda emb, **kw: KMeans(4, n_init=4, random_state=0).fit_predict(emb))
    mp.setattr(motifs, "N_SHUFFLE_BOOT", 1)
    mp.setattr(motifs, "planted_check", lambda **kw: dict(PLANTED))
    mp.setattr(tr, "_video_for", lambda *a: None)
    return trials


def _run(root, *cmds, extra=()):
    for c in cmds:
        cli.main([c, *QUICK, *extra, "--out-dir", str(root / "out"), "--data-dir", str(root / "data")])


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    trials = _install(mp)
    mp.setattr(motifs, "STABLE_JACCARD", 0.0)                       # every fake motif counts as stable
    root = tmp_path_factory.mktemp("p")
    _run(root, "all")
    yield root, trials
    mp.undo()


def test_build_writes_features_labels_and_counts(full_run):
    root, trials = full_run
    data = root / "data"
    assert {"P_trials.parquet", "P_norm.json", "P_features.f32", "P_usable.npy", "P_valid.npy", "P_features.json",
            "P_ref.npz", "P_ref_rf.joblib", "P_labels.npz", "P_runs.parquet"} <= {p.name for p in data.iterdir()}
    pt = pd.read_parquet(data / "P_trials.parquet")
    assert len(pt) == trials.has_abdomen.sum() and pt.has_abdomen.all()
    lab = np.load(data / "P_labels.npz")["labels"]
    assert lab.shape == (len(pt), 1800) and (lab[:, :motifs.EDGE_FRAMES] == -1).all() and (lab >= 0).mean() > 0.8


def test_build_counts_frames_lost_to_gap_edges(full_run):                     # Review Focus 1
    root, _ = full_run
    c = pd.read_csv(root / "out" / "P_counts.csv").set_index(["cohort", "group", "phase"])
    gap = c.loc[("odor10sp", "control", "testing")]                            # 5 flies x 3 trials, one gap
    assert gap.frames_valid_in_range == 15 * 1620 - 100 and gap.frames_lost_gap_edge == 180
    assert gap.frames_usable == gap.frames_valid_in_range - 180
    assert (c.drop(index=[("odor10sp", "control", "testing")]).frames_lost_gap_edge == 0).all()
    assert c.loc[("sensitivity", "unstarved", "pretest"), "n_trials_no_abdomen"] == 2 and c.n_trials_no_abdomen.sum() == 2
    pt = pd.read_parquet(root / "data" / "P_trials.parquet")
    row = int(np.flatnonzero(pt.trial_key.str.contains("dec_01_batch_0_rig_1/fly1/testing_2"))[0])
    assert (np.load(root / "data" / "P_labels.npz")["labels"][row, 510:790] == -1).all()


def test_run_parameters_csv_lists_every_fit_setting(full_run):
    root, _ = full_run
    rp = pd.read_csv(root / "out" / "P_run_parameters.csv", dtype=str, keep_default_na=False)
    v = rp.set_index(["stage", "parameter"])["value"]
    assert v[("build", "n_points")] == "3000" and v[("bootstrap", "n_boot")] == "2"
    assert v[("analyze", "n_perm")] == "200" and v[("analyze", "n_boot_ci")] == "100"
    for key in ("umap.n_neighbors", "umap.min_dist", "hdbscan.min_cluster_frac", "hdbscan.min_samples",
                "rf.n_estimators", "rf.min_samples_leaf", "seed", "fit_s", "peak_rss_mb", "noise_frac", "oob_acc",
                "fallback_reason", "data_sha", "version.numpy", "version.umap", "version.hdbscan", "version.sklearn"):
        assert ("build", key) in v.index, key
    assert v[("build", "fallback_reason")] == "" and v[("build", "data_sha")] == v[("analyze", "data_sha")]
    assert set(rp.stage) == {"build", "bootstrap", "controls", "analyze"}
    assert not rp.duplicated(["stage", "parameter"]).any()                     # a re-run replaces its stage's rows


def test_fit_uses_only_fit_cohorts_and_assigns_others(full_run, tmp_path):     # Review Focus 3
    root, _ = full_run
    pt = pd.read_parquet(root / "data" / "P_trials.parquet")
    sample_rows = np.unique(np.load(root / "data" / "P_ref.npz")["sample_idx"][:, 0])
    assert set(pt.cohort.iloc[sample_rows]) == {"odor10sp", "sensitivity"}
    july = pt.cohort.eq("3oct_july").to_numpy()
    assert july.any() and (np.load(root / "data" / "P_labels.npz")["labels"][july] >= 0).mean() > 0.8
    counts = pd.read_csv(root / "out" / "P_counts.csv")
    assert not counts.loc[counts.cohort == "3oct_july", "fit"].any()
    assert counts.loc[counts.cohort != "3oct_july", "fit"].all()
    with pytest.MonkeyPatch.context() as mp:
        _install(mp, with_3oct=False)
        _run(tmp_path, "build")
    norm = lambda r: json.loads((r / "data" / "P_norm.json").read_text())
    assert norm(tmp_path) == norm(root)                                        # 3Oct never enters the normalisation


def test_fit_reuses_reference_unless_fresh(tmp_path, monkeypatch):           # Review Focus 4
    _install(monkeypatch)
    _run(tmp_path, "build")
    calls, real_fit = [], motifs.fit_motifs
    monkeypatch.setattr(motifs, "fit_motifs", lambda *a, **k: calls.append(1) or real_fit(*a, **k))
    _run(tmp_path, "build")
    assert calls == []
    (tmp_path / "out" / "summary.md").write_text("keep")
    _run(tmp_path, "build", extra=["--fresh"])
    assert calls == [1] and (tmp_path / "out" / "summary.md").read_text() == "keep"


def test_build_refuses_a_reference_fitted_with_other_points(tmp_path, monkeypatch):   # Review Focus 4
    _install(monkeypatch)
    _run(tmp_path, "build")
    args = [a for a in QUICK]
    args[args.index("--points") + 1] = "2000"
    with pytest.raises(motifs.CheckpointMismatch, match=r"n_points.*--fresh"):
        cli.main(["build", *args, "--out-dir", str(tmp_path / "out"), "--data-dir", str(tmp_path / "data")])


def test_stages_write_every_table_and_keep_3oct_separate(full_run):
    root, _ = full_run
    out, data = root / "out", root / "data"
    assert set(cli.CSV_NAMES) <= {p.name for p in out.iterdir()}
    assert sorted(p.name for p in (data / "P_boot").iterdir()) == ["refit_00.npz", "refit_01.npz"]
    assert (pd.read_csv(out / "P_stability.csv")["n_refits"] == 2).all()
    assert pd.read_csv(out / "P_shuffle_control.csv")["variant"].tolist() == ["real", "chunk-shuffled"]
    prim = pd.read_csv(out / "P_primary_onset_vs_before.csv")
    july = cd.COHORTS["3oct_july"].label
    assert prim.loc[prim.state != july, "primary"].all() and not prim.loc[prim.state == july, "primary"].any()
    assert prim.loc[prim.state == july, "status"].str.startswith("underpowered").all()
    assert set(cd.SENSITIVITY_SET_LABELS.values()) <= set(prim.state)          # pre, post and pooled, side by side
    con = pd.read_csv(out / "P_usage_contrasts.csv")
    assert set(con.sensitivity_set.dropna()) == set(cd.SENSITIVITY_SETS)
    assert "odor10sp_control_vs_unstarved" in set(con.comparison)
    assert "0 of 6 exemplars found" in (out / "gallery" / "index.html").read_text()


def test_rerun_is_idempotent_and_writes_only_p_files(full_run):
    root, _ = full_run
    first = pd.read_csv(root / "out" / "P_primary_onset_vs_before.csv")
    _run(root, "bootstrap", "analyze")                                         # the module fixture's patches still hold
    pd.testing.assert_frame_equal(first, pd.read_csv(root / "out" / "P_primary_onset_vs_before.csv"))
    for p in root.rglob("*"):
        rel = p.relative_to(root).parts
        assert rel[0] in ("out", "data") and (len(rel) == 1 or rel[1].startswith("P") or rel[1] == "gallery")


# --- Task 10: figures P1-P10 ---------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from per_analysis import fig_style  # noqa: E402


def _texts(fig):                                                            # wrapped captions read as one line
    return " ".join(" ".join(t.get_text().split()) for t in fig.findobj(Text))


def _has_xlabel(ax):
    return any(s.get_xlabel() for s in ax.get_shared_x_axes().get_siblings(ax))


def _colors(fig):
    out = set()
    for ax in fig.axes:
        out |= {to_hex(l.get_color()) for l in ax.lines}
        for c in ax.collections:
            out |= {to_hex(x) for x in np.atleast_2d(c.get_facecolor())}
            out |= {to_hex(x) for x in np.atleast_2d(c.get_edgecolor())}
        out |= {to_hex(p.get_facecolor()) for p in ax.patches} | {to_hex(p.get_edgecolor()) for p in ax.patches}
        out |= {to_hex(im.cmap(v)) for im in ax.images for v in (0.0, 1.0)}
    return out


@pytest.fixture(scope="module")
def figs(full_run):
    root, _ = full_run
    inputs = cli.load_plot_inputs(root / "out", root / "data")
    return {name: fn(inputs) for name, fn in cli.FIGURES.items()}


def test_plot_writes_every_figure(full_run):
    root, _ = full_run
    assert len(cli.FIG_NAMES) == 10 and set(cli.FIG_NAMES) <= {p.name for p in (root / "out").iterdir()}


def test_figures_state_n_and_label_axes_without_twins(figs):
    for name, fig in figs.items():
        txt = _texts(fig)
        assert "trials" in txt and "flies" in txt, name
        data = [a for a in fig.axes if a.get_visible() and a.has_data() and a.get_label() != "<colorbar>"]
        assert data and all(_has_xlabel(a) for a in data), name
        pos = [tuple(np.round(a.get_position().bounds, 4)) for a in fig.axes]
        assert len(pos) == len(set(pos)), f"{name}: twin axes"


def test_underpowered_cells_are_grey_and_labelled(figs):
    hits = [t for t in figs["P5_primary_onset_vs_before.png"].findobj(Text) if "underpowered (n = " in t.get_text()]
    assert hits and all(matplotlib.colors.same_color(t.get_color(), fig_style.TEXT2) for t in hits)


def test_group_colors_come_from_fig_style():
    cols = [cli._group_color(cd.COHORTS[c].label) for c in ("odor10sp", "sensitivity", "3oct_july")]
    assert len(set(cols)) == 3 and set(cols) <= set(fig_style.GROUP.values())
    assert {cli._group_color(s) for s in cd.SENSITIVITY_SET_LABELS.values()} == {fig_style.GROUP["sensitivity"]}


def test_figures_show_the_three_sensitivity_sets(figs):
    for name in ("P3_ethogram_onset.png", "P4_usage_over_time.png", "P5_primary_onset_vs_before.png",
                 "P7_transitions.png", "P8_usage_contrasts.png", "P9_contrast_by_odor.png",
                 "P10_onset_shift_by_odor.png"):
        txt = _texts(figs[name])
        assert all(s in txt for s in cd.SENSITIVITY_SET_LABELS.values()), name
    p3 = figs["P3_ethogram_onset.png"]
    titles = " ".join(" ".join(a.get_title(loc=loc).split()) for a in p3.axes for loc in ("left", "center", "right"))
    assert all(s in titles for s in cd.SENSITIVITY_SET_LABELS.values())          # a P3 panel per set, pooled too
    for name in ("P8_usage_contrasts.png", "P9_contrast_by_odor.png"):
        assert "starved, after training vs unstarved, naive" in _texts(figs[name]), name


def test_text_is_ink_and_p1_p3_use_no_family_hue(figs):
    ink = {to_hex(c) for c in (fig_style.TEXT, fig_style.TEXT2, fig_style.NULL, "white")}
    for name, fig in figs.items():
        bad = {t.get_text() for t in fig.findobj(Text) if t.get_text().strip() and to_hex(t.get_color()) not in ink}
        assert not bad, (name, sorted(bad)[:3])
    for name in ("P1_umap_motifs.png", "P3_ethogram_onset.png"):
        assert not _colors(figs[name]) & {to_hex(c) for c in fig_style.CATEGORICAL}, name


def test_p1_labels_stay_inside_the_axes(figs):
    fig = figs["P1_umap_motifs.png"]
    fig.canvas.draw()
    ax = next(a for a in fig.axes if a.get_visible() and a.has_data() and a.get_label() != "<colorbar>")
    box = ax.get_window_extent()
    labels = [t for t in ax.texts if " · " in t.get_text()]
    assert labels
    for t in labels:
        bb = t.get_window_extent()
        assert bb.x0 >= box.x0 - 1 and bb.x1 <= box.x1 + 1, t.get_text()


def test_p4_direct_labels_do_not_overlap(figs):
    fig = figs["P4_usage_over_time.png"]
    fig.canvas.draw()
    for ax in fig.axes:
        if not ax.get_visible() or not ax.has_data():
            continue
        boxes = [t.get_window_extent() for t in ax.texts if t.get_text() in {"pre", "post", "pooled", "Odor10sP"}]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                assert not (a.overlaps(b) and min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0)


# --- Analyses review round 2 -------------------------------------------------------------------
@pytest.fixture(scope="module")
def inputs(full_run):
    root, _ = full_run
    return cli.load_plot_inputs(root / "out", root / "data")


def _without_3oct(inp):
    out = dict(inp)
    t = inp["trials"]
    keep = (t["cohort"] != "3oct_july").to_numpy()
    out["trials"] = t[keep].reset_index(drop=True)
    out["labels"] = inp["labels"][keep]
    for k, v in inp.items():
        if isinstance(v, pd.DataFrame) and k != "trials":
            m = pd.Series(False, index=v.index)
            if "cohort" in v:
                m |= v["cohort"].eq("3oct_july")
            if "state" in v:
                m |= v["state"].astype(str).str.contains("3Oct")
            if "comparison" in v:
                m |= v["comparison"].astype(str).str.contains("3oct")
            out[k] = v[~m].reset_index(drop=True)
    return out


def _axes_titles(fig):
    return " ".join(" ".join(a.get_title(loc=loc).split()) for a in fig.axes for loc in ("left", "center", "right"))


def test_p5_panel_n_is_the_n_of_the_test(inputs):                          # item 1
    inp = dict(inputs)
    prim = inputs["P_primary_onset_vs_before"].copy()
    prim["n_trials"] = prim["n_trials"] + 7000
    prim["n_flies"] = prim["n_flies"] + 900
    inp["P_primary_onset_vs_before"] = prim
    fig = cli.FIGURES["P5_primary_onset_vs_before.png"](inp)
    titles = " ".join(" ".join(a.get_title(loc="left").split()) for a in fig.axes)
    for s, g in prim.groupby("state"):
        n = f"{int(g['n_trials'].iloc[0])} trials"
        assert n in titles, (s, n)
    assert "whole-state" not in _texts(fig)


def test_p8_p9_titles_give_n_for_every_sensitivity_set(inputs):            # item 2
    con = inputs["P_usage_contrasts"]
    d = con[(con["comparison"] == "odor10sp_vs_unstarved") & (con["odor"] == "all shared odors")
            & (con["window"] == "before")]
    for name in ("P8_usage_contrasts.png", "P9_contrast_by_odor.png"):
        fig = cli.FIGURES[name](inputs)
        titles = _axes_titles(fig)
        for k in cd.SENSITIVITY_SETS:
            if name.startswith("P9"):
                dk = con[(con["comparison"] == "odor10sp_vs_unstarved") & (con["sensitivity_set"] == k)
                         & (con["odor"] != "all shared odors") & (con["window"] == "before")]
            else:
                dk = d[d["sensitivity_set"] == k]
            for nt in dk["n_trials_b"].unique():
                assert f"{cli.SET_SHORT[k]} {int(nt)} (" in titles, (name, k, nt)


def test_captions_name_only_what_is_plotted(inputs):                       # item 3
    inp = _without_3oct(inputs)
    for name in ("P3_ethogram_onset.png", "P4_usage_over_time.png", "P5_primary_onset_vs_before.png",
                 "P7_transitions.png", "P8_usage_contrasts.png", "P9_contrast_by_odor.png",
                 "P10_onset_shift_by_odor.png"):
        txt = _texts(cli.FIGURES[name](inp))
        assert "3Oct" not in txt and "July" not in txt, name
        if name[:2] in ("P8", "P9"):
            assert "starved, after training vs unstarved, naive" in txt, name
        else:
            assert "starved, after training vs unstarved, naive" not in txt, name
            assert "pre = naive pre-test only" in txt, name
    assert "3Oct July is shown" in _texts(cli.FIGURES["P5_primary_onset_vs_before.png"](inputs))


def test_p3_one_band_per_motif_and_notes_clear_of_the_data(inputs):        # item 4
    fig = cli.FIGURES["P3_ethogram_onset.png"](inputs)
    fig.canvas.draw()
    K = len(inputs["P_motifs"])
    left = [a for a in fig.axes if a.get_visible() and a.has_data()][0]
    lab = " ".join(t.get_text() for t in left.get_yticklabels())
    for m in inputs["P_motifs"]["motif"]:
        assert f"{int(m)} ·" in lab
    for ax in [a for a in fig.axes if a.get_visible() and a.has_data()]:
        assert len(ax.get_yticks()) == K
        box = ax.get_window_extent()
        for t in ax.texts:
            if t.get_text().strip() in ("odor",) or "continues to 30 s" in t.get_text():
                assert t.get_window_extent().y0 >= box.y1 - 1, t.get_text()
    for t in fig.findobj(Text):
        if t.get_text().strip() == "odor" or "continues to 30 s" in t.get_text():
            for ax in [a for a in fig.axes if a.get_visible() and a.has_data()]:
                bb = t.get_window_extent()
                box = ax.get_window_extent()
                assert not (bb.overlaps(box) and bb.y0 < box.y1 - 1), t.get_text()


def test_p2_has_no_unkeyed_family_swatch(inputs):
    fig = cli.FIGURES["P2_motif_profiles.png"](inputs)
    assert "Swatch" not in _texts(fig)
    assert not [p for a in fig.axes for p in a.patches if getattr(p, "get_width", lambda: 1)() == 0.05]


def test_p9_has_before_window_and_wraps_odors(inputs):                     # item 5 (window length: r3 item 2)
    fig = cli.FIGURES["P9_contrast_by_odor.png"](inputs)
    assert "7.75 s before odor" in _axes_titles(fig)
    assert fig.get_figwidth() <= 26
    cols = {round(a.get_position().x0, 3) for a in fig.axes if a.get_visible() and a.has_data()}
    assert len(cols) <= 4


def test_p10_marks_holm_survivors_and_wraps(inputs):                       # items 6, 7
    inp = dict(inputs)
    bo = inputs["P_onset_vs_before_by_odor"].copy()
    bo["p_holm"] = 0.5
    i = bo.index[bo["stable"].astype(bool) & bo["diff"].notna()][0]
    bo.loc[i, ["status", "diff_lo", "diff_hi", "p_holm"]] = ["ok", bo.loc[i, "diff"] - 0.01, bo.loc[i, "diff"] + 0.01, 0.0123]
    inp["P_onset_vs_before_by_odor"] = bo
    fig = cli.FIGURES["P10_onset_shift_by_odor.png"](inp)
    txt = _texts(fig)
    assert "0.012" in txt
    assert "Holm within each family" in txt
    for fam, g in bo.groupby("family"):
        assert f"{fam} {len(g)} rows" in txt, fam
    assert fig.get_figwidth() <= 26
    cols = {round(a.get_position().x0, 3) for a in fig.axes if a.get_visible() and a.has_data()}
    assert len(cols) <= 4
    fig.canvas.draw()                                                       # r3 item 1: sharey shares one formatter
    vis = [a for a in fig.axes if a.get_visible() and a.has_data()]
    left = min(round(a.get_position().x0, 3) for a in vis)
    stable = [int(m) for m in inputs["P_motifs"].loc[inputs["P_motifs"]["stable"].astype(bool), "motif"]]
    for ax in [a for a in vis if round(a.get_position().x0, 3) == left]:
        lab = [t.get_text() for t in ax.get_yticklabels()]                 # visible labels only
        assert len(lab) == len(stable) and all(s.strip() for s in lab), lab
        for m in stable:
            assert any(s.startswith(f"{m} ·") for s in lab), (m, lab)


def test_no_figure_text_uses_the_null_grey(inputs):                        # item 8
    for name, fn in cli.FIGURES.items():
        fig = fn.__wrapped__(inputs)
        bad = {t.get_text() for t in fig.findobj(Text)
               if t.get_text().strip() and to_hex(t.get_color()) == to_hex(fig_style.NULL)}
        assert not bad, (name, sorted(bad)[:3])


# --- Analyses review round 3 -------------------------------------------------------------------
def test_p8_p9_name_the_whole_before_window_and_the_holm_family(inputs):  # r3 item 2
    # The contrast table's `before` is every usable frame before odor: the trace starts at -10 s and its first
    # 90 frames (2.25 s at 40 fps) are edge frames, so it is [-7.75, 0) s, not the primary test's 3 s.
    t = cd.T[motif_usage.window_masks(10.0)["before"]]
    assert t.min() == -7.75 and t.max() < 0.0
    con = inputs["P_usage_contrasts"]
    tested = con[np.isfinite(con["p"].astype(float))]
    best = tested.loc[tested["p"].astype(float).idxmin()]
    for name in ("P8_usage_contrasts.png", "P9_contrast_by_odor.png"):
        fig = cli.FIGURES[name](inputs)
        titles, txt = _axes_titles(fig), _texts(fig)
        assert "7.75 s before odor (−7.75 to 0 s)" in titles, name
        assert "first 3 s of odor − 7.75 s before" in titles, name
        assert "3 s before odor" not in txt, name
        assert "fly-level permutation" in txt, name
        assert f"one Holm over all {len(tested)} testable rows of P_usage_contrasts.csv" in txt, name
        assert "every comparison, window, odor, motif and Sensitivity set" in txt, name
        assert f"smallest p, {best['p']:.2g}, has Holm p {best['p_holm']:.2g}" in txt, name
        assert "Holm within" not in txt, name


def test_p6_acceptance_label_sits_in_white_space(inputs):                  # r3 item 3
    fig = cli.FIGURES["P6_validation.png"](inputs)
    fig.canvas.draw()
    ax = next(a for a in fig.axes if a.get_title(loc="left") == "Planted motifs")
    lab = [t for t in ax.texts if "acceptance" in t.get_text()]
    assert len(lab) == 1
    bb, box = lab[0].get_window_extent(), ax.get_window_extent()
    assert box.x0 <= bb.x0 and bb.x1 <= box.x1 and box.y0 <= bb.y0 and bb.y1 <= box.y1, "label leaves the axes"
    assert ax.patches
    for p in ax.patches:
        assert not bb.overlaps(p.get_window_extent()), "label sits on a bar"
    y_line = ax.transData.transform((0.0, 0.8))[1]
    assert bb.y0 >= y_line or bb.y1 <= y_line, "label straddles the acceptance line"


# --- fix 2026-12-12 r1, motifs items 2 and 3: every test date and day-window count comes from the data ------
# The fixture dates and day-window counts are deliberately far from the real ones (Odor10sP 2026-11-24 to
# 2026-12-08, Sensitivity 2026-10-09 to 2026-11-12, 206 of 247 flies), so a typed-in caption cannot pass.
_FAKE_DATES = {"odor10sp": ("2025-03-03", "2025-04-07"), "sensitivity": ("2025-01-15", "2025-02-20"),
               "3oct_july": ("2024-07-01", "2024-07-09")}
_FAKE_WINDOW = pd.DataFrame({
    "cohort": ["odor10sp", "sensitivity", "sensitivity"],
    "dataset": ["IAA-Odor10sP-Training-24-1", "IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1"],
    "n_flies_all": [10, 30, 13], "n_flies_in_window": [10, 21, 12], "n_removed": [0, 9, 1],
    "pct_removed": [0.0, 30.0, 7.69], "over_30pct": [False, False, False]})
_REAL_TEXT = ("24 Nov", "8 Dec", "9 Oct", "12 Nov", "2026-11-24", "2026-12-08", "2026-10-09", "2026-11-12",
              "206 of 247", "Oct-Dec", "Oct–Dec", "(Dec)", "(Nov)", "overlap only in November")
_MONTH_TAG = r"\((Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\)"


def _redate(inp, *, shared_day=False, window=True):
    """``inp`` with one fixture test date per fly, spread evenly from the first to the last date of _FAKE_DATES."""
    out = dict(inp)
    t = inp["trials"].copy()
    for c, (a, b) in _FAKE_DATES.items():
        m = t["cohort"] == c
        flies = sorted(t.loc[m, "fly_id"].unique())
        days = pd.date_range(a, b, periods=len(flies)).strftime("%Y-%m-%d")
        t.loc[m, "date"] = t.loc[m, "fly_id"].map(dict(zip(flies, days)))
    if shared_day:                                                  # one Sensitivity fly on the first Odor10sP day
        fly = sorted(t.loc[t["cohort"] == "sensitivity", "fly_id"].unique())[-1]
        t.loc[t["fly_id"] == fly, "date"] = _FAKE_DATES["odor10sp"][0]
    out["trials"] = t
    out["day_window"] = _FAKE_WINDOW.copy() if window else None
    return out


def _months_text(t, cohort):
    """'8 flies in Mar, 2 in Apr': flies counted by their first test date, re-derived here, not by the code."""
    first = pd.to_datetime(t[t["cohort"] == cohort].groupby("fly_id")["date"].min())
    vc = first.dt.to_period("M").value_counts().sort_index()
    parts = [f"{int(n)} in {p.strftime('%b')}" for p, n in vc.items()]
    return parts[0].replace(" in ", " flies in ", 1) + "".join(", " + p for p in parts[1:])


@pytest.mark.parametrize("name", ["P8_usage_contrasts.png", "P9_contrast_by_odor.png"])
@pytest.mark.parametrize("july", [False, True])
def test_date_confound_caption_follows_the_trial_table(inputs, name, july):
    inp = _redate(inputs if july else _without_3oct(inputs))
    t = inp["trials"]
    txt = _texts(cli.FIGURES[name](inp))
    for c, who, tag in (("odor10sp", "starved", "Odor10sP"), ("sensitivity", "unstarved", "Sensitivity")):
        want = f"{who} flies are {tag}, tested {cd.date_range_text(t, c)} ({_months_text(t, c)})"
        assert want in txt, (name, want)
    assert "2025-03-03 to 2025-04-07" in txt and "2025-01-15 to 2025-02-20" in txt   # the fixture, not the code
    assert "no test day is shared" in txt
    assert "Sensitivity keeps the day window, 33 of 43 flies" in txt            # 21 + 12 of 30 + 13
    for s in _REAL_TEXT:
        assert s not in txt, (name, s)


def test_date_confound_caption_counts_shared_days_and_never_invents_a_day_window(inputs):
    inp = _redate(_without_3oct(inputs), shared_day=True, window=False)
    txt = _texts(cli.FIGURES["P8_usage_contrasts.png"](inp))
    assert "they share 1 test day" in txt and "no test day is shared" not in txt
    assert f"tested {cd.date_range_text(inp['trials'], 'sensitivity')}" in txt
    assert "keeps the day window" not in txt and " of 43 flies" not in txt


def test_p1_and_july_captions_date_the_flies_from_the_data(inputs):
    inp = _redate(inputs)
    t = inp["trials"]
    fit = t[t["fit"].astype(bool)]
    p1 = _texts(cli.FIGURES["P1_umap_motifs.png"](inp))
    assert (f"from the Odor10sP ({cd.date_range_text(fit, 'odor10sp')}) and Sensitivity "
            f"({cd.date_range_text(fit, 'sensitivity')}) flies") in p1
    p5 = _texts(cli.FIGURES["P5_primary_onset_vs_before.png"](inp))
    assert (f"3Oct July is shown beside the Odor10sP and Sensitivity flies: 3Oct July tested "
            f"{cd.date_range_text(t, '3oct_july')}, old glue; the others tested 2025-01-15 to 2025-04-07, new glue") in p5
    for txt in (p1, p5):
        for s in _REAL_TEXT:
            assert s not in txt, s


def test_load_plot_inputs_reads_the_layer_day_window(full_run, tmp_path):
    root, _ = full_run
    assert cli.load_plot_inputs(root / "out", root / "data")["day_window"] is None   # no file: nothing invented
    data = tmp_path / "data"
    data.mkdir()
    for n in ("P_trials.parquet", "P_labels.npz", "P_ref.npz"):
        (data / n).symlink_to(root / "data" / n)
    _FAKE_WINDOW.to_csv(data / "coupling_day_window.csv", index=False)
    dw = cli.load_plot_inputs(root / "out", data)["day_window"]
    assert dw[["cohort", "n_flies_all", "n_flies_in_window"]].equals(
        _FAKE_WINDOW[["cohort", "n_flies_all", "n_flies_in_window"]])


def test_p_tables_and_captions_carry_no_month_tag(full_run, inputs):
    import re
    root, _ = full_run
    labels = {c.label for c in cd.COHORTS.values()} | set(cd.SENSITIVITY_SET_LABELS.values())
    assert not any(re.search(_MONTH_TAG, s) for s in labels)
    seen = 0
    for p in sorted((root / "out").glob("P_*.csv")):
        df = pd.read_csv(p, dtype=str)
        for col in df.columns:                                      # side_a / side_b of the contrasts too
            hit = df[col].dropna().map(lambda s: bool(re.search(_MONTH_TAG, s)))
            assert not hit.any(), (p.name, col, df[col][hit.reindex(df.index, fill_value=False)].iloc[0])
        if "state" in df:
            vals = set(df["state"].dropna())
            assert vals <= labels, (p.name, vals - labels)
            seen += 1
    assert seen == 6                                                # onset x2, by-window, over-time, transitions x2
    for name, fn in cli.FIGURES.items():
        assert not re.search(_MONTH_TAG, _texts(fn(inputs))), name


def test_p6_explains_heldout_failure_refit_counts_and_scan_colour(inputs):  # Critic review round 2, item 4
    ho, sh = inputs["P_heldout_usage"], inputs["P_shuffle_control"]
    txt = _texts(cli.FIGURES["P6_validation.png"](inputs))
    n_match = int((ho["m80_partner"] >= 0).sum())
    assert f"only {n_match} of {len(ho)} reference motifs matched" in txt and "unmatched" in txt
    for _, r in sh.iterrows():
        assert f"{int(r['n_refits'])} refits" in txt
    assert "colour = ARI vs the production setting" in txt
    for _, r in inputs["P_planted_check"].iterrows():                       # fix 2026-12-12 r1, motifs item 1
        assert f"{int(r['n_frames_scored'])} frames scored" in txt, r["variant"]
        assert f"median run {float(r['median_run_s']):.2f} s" in txt, r["variant"]
    assert "acceptance ARI ≥ 0.8 applies to the planted variant only" in txt


# --- Open-items fix 2026-12-12 r1 --------------------------------------------------------------
def _p7_cap(tr):
    piv = tr.pivot_table(index=["state", "from_motif", "to_motif"], columns="window", values="prob", dropna=False)
    d = (piv["odor"] - piv["before"]).to_numpy(float)
    d = d[np.isfinite(d)]
    return max(float(np.percentile(np.abs(d), 99)), 0.05), d


def test_p7_every_diff_row_shares_one_capped_colour_scale(inputs):          # fix 2026-12-12 r1, motifs item 0
    inp = dict(inputs)
    tr = inputs["P_transitions"].copy()
    starved = tr.loc[tr["family"] == "starved", "state"].iloc[0]
    for w, p in (("before", 0.0), ("odor", 0.97)):                         # one huge low-count cell, starved row
        tr.loc[(tr["state"] == starved) & (tr["window"] == w) & (tr["from_motif"] == 0) & (tr["to_motif"] == 1),
               "prob"] = p
    inp["P_transitions"] = tr
    cap, d = _p7_cap(tr)
    assert cap < 0.97 and d.max() > cap                                     # the planted cell is capped
    fig = cli.FIGURES["P7_transitions.png"](inp)
    diff_axes = [a for a in fig.axes if a.get_title() == "odor − before"]
    assert len(diff_axes) == tr["state"].nunique()
    cbs = [a._colorbar for a in fig.axes if getattr(a, "_colorbar", None) is not None
           and a._colorbar.cmap.name == "RdBu_r"]
    assert len(cbs) == 1
    cb = cbs[0]
    clim = (cb.norm.vmin, cb.norm.vmax)
    assert clim == pytest.approx((-cap, cap))
    for a in diff_axes:
        assert a.images[0].get_clim() == pytest.approx(clim), a
    assert cb.extend == ("both" if d.min() < -cap else "max")
    txt = _texts(fig)
    assert "one colour scale for every row" in txt
    assert f"capped at ±{cap:.2f}" in txt and "99th percentile of |odor − before|" in txt
    for a in [a for a in fig.axes if a.get_title().startswith("P(next motif)")]:
        assert a.images[0].get_clim() == pytest.approx((0.0, 1.0))


def test_p6_planted_panel_explains_the_shuffled_ari(inputs):                 # fix 2026-12-12 r1, motifs item 1
    inp = dict(inputs)
    pl = inputs["P_planted_check"].copy().reset_index(drop=True)
    assert len(pl) == 2 and pl["variant"].str.contains("shuffled").sum() == 1
    sh = pl.index[pl["variant"].str.contains("shuffled")][0]
    pv = pl.index[~pl["variant"].str.contains("shuffled")][0]
    pl.loc[pv, ["n_frames_scored", "median_run_s"]] = [35133, 2.45]
    pl.loc[sh, ["n_frames_scored", "median_run_s"]] = [416, 0.25]
    pl["ari"] = 1.0
    inp["P_planted_check"] = pl
    fig = cli.FIGURES["P6_validation.png"](inp)
    fig.canvas.draw()
    ax = next(a for a in fig.axes if a.get_title(loc="left") == "Planted motifs")
    ticks = [" ".join(t.get_text().split()) for t in ax.get_xticklabels()]
    assert any("35133 frames scored" in t and "median run 2.45 s" in t for t in ticks), ticks
    assert any("416 frames scored" in t and "median run 0.25 s" in t for t in ticks), ticks
    # the acceptance line and its label belong to the planted bar only
    bars = sorted(ax.patches, key=lambda p: p.get_x())
    shuf_left = bars[sh].get_x()
    acc = [ln for ln in ax.lines if len(ln.get_ydata()) and np.allclose(ln.get_ydata(), 0.8)]
    assert len(acc) == 1, [ln.get_xdata() for ln in acc]
    xs = np.asarray(acc[0].get_xdata(), float)
    assert xs.min() <= bars[pv].get_x() and xs.max() < shuf_left, xs
    lab = [t for t in ax.texts if "acceptance" in t.get_text()]
    assert len(lab) == 1 and "planted only" in " ".join(lab[0].get_text().split())
    note = [t for t in ax.texts if "shuffling keeps" in " ".join(t.get_text().split()).lower()]
    assert len(note) == 1
    nt = " ".join(note[0].get_text().split())
    assert "ARI stays high" in nt and "416" in nt and "35133" in nt and "2.45 s → 0.25 s" in nt, nt
    box = ax.get_window_extent()
    nb = note[0].get_window_extent()
    assert box.x0 <= nb.x0 and nb.x1 <= box.x1 and box.y0 <= nb.y0 and nb.y1 <= box.y1, "note leaves the axes"
    for p in ax.patches:
        assert not nb.overlaps(p.get_window_extent()), "note sits on a bar"
    assert not nb.overlaps(lab[0].get_window_extent()), "note sits on the acceptance label"
    assert max(ax.get_yticks()) <= 1.0                                     # ARI axis ticks stop at 1


def test_p6_axis_labels_clear_the_caption(inputs):                          # fix 2026-12-12 r1, motifs item 1
    fig = cli.FIGURES["P6_validation.png"](inputs)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    cap = [t for t in fig.texts if "Planted-motif test" in t.get_text()]
    assert len(cap) == 1
    top = cap[0].get_window_extent(r).y1
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in [ax.xaxis.label, *ax.get_xticklabels()]:
            if t.get_text().strip():
                bb = t.get_window_extent(r)
                assert bb.y0 > top, " ".join(t.get_text().split())
                for other in fig.axes:                                      # nor any panel title below
                    tt = other.title if other.get_title() else other._left_title
                    if other is not ax and tt.get_text().strip():
                        assert not bb.overlaps(tt.get_window_extent(r)), (t.get_text(), tt.get_text())
