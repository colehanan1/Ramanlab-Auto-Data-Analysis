import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np, pandas as pd, pytest
from per_analysis import fig_style
from per_analysis import coupling_data as cd
from per_analysis import fly_stats
from per_analysis import state_predict as sp
from scripts.analysis import per_state_predict as cli

QUICK = ["--workers", "1", "--repeats", "2", "--boots", "100", "--n-perm-cap", "5"]
ODORS = ["isoamylacetate-1", "3-octonol-0.1", "hexanol-0.1", "benzaldehyde-0.1", "citral-1",
         "linalool-1", "ethylbutyrate-1", "paraffinoil-100"]


def _layer(with_3oct, scored_3oct, seed):
    rng = np.random.default_rng(seed)
    rows = []

    def add(cohort, dataset, batch, fly, phase, n, group, starved, exposed, p, odor0=None):
        for i in range(n):
            odor = ODORS[i % 8]
            if odor0 is not None and i == 0:
                odor = odor0
            rows.append(dict(
                trial_key=f"{dataset}/{batch}/{fly}/{phase}/{i + 1}", cohort=cohort, dataset=dataset,
                batch=batch, fly_number=fly, fly_id=f"{dataset}/{batch}/{fly}", phase=phase,
                trial_pos=i + 1, odor=odor, group=group, starved=starved, exposed_odor=exposed,
                responded=float(rng.random() < p), tuck_onset=float(rng.random() < 0.15),
                rest_per_eu=float(rng.normal()), has_abdomen=True))

    for f in range(12):
        trained = f % 2 == 0
        ds = "IAA-Odor10sP-Training-24-1" if trained else "IAA-Odor10sP-Control-24-1"
        add("odor10sp", ds, f"december_0{1 + (f // 2) % 2}_batch_1", f, "testing", 9,
            "trained" if trained else "control", True, None, 0.3)
    for f in range(12):
        for ph in ("pretest", "testing"):
            add("sensitivity", "IAA-Sensitivity-1-1", f"november_0{1 + f % 3}_batch_1", f, ph, 6,
                "unstarved", False, ODORS[[0, 2, 1, 7][f % 4]], 0.3)
    if with_3oct:
        for f in range(10):
            add("3oct_july", "3Oct-Training-24-0.1", f"july_2{f % 2}_batch_1", f, "testing", 8,
                "trained", True, None, 0.5, odor0="july-only-odor")
    trials = pd.DataFrame(rows)
    if with_3oct and not scored_3oct:
        trials.loc[trials.cohort == "3oct_july", "responded"] = np.nan
    trials.loc[trials.index[trials.cohort == "odor10sp"][:3], "has_abdomen"] = False
    n = len(trials)
    t = cd.T
    tr = {"keys": trials.trial_key.to_numpy().astype(str), "t": t.copy()}
    bend = np.cumsum(rng.normal(size=(n, cd.N_FRAMES)), axis=1).astype(np.float32)
    d = np.abs(np.diff(bend, axis=1, prepend=bend[:, :1]))
    tr["abd_bend"] = bend
    tr["abd_moving"] = (d > 1).astype(np.float32)
    tr["abd_speed"] = (40 * d).astype(np.float32)
    tr["abd_dist"] = rng.normal(size=(n, cd.N_FRAMES)).astype(np.float32)
    eu = rng.normal(size=(n, cd.N_FRAMES)).astype(np.float32)
    tr["per_eu"] = eu
    tr["per_speed"] = (40 * np.abs(np.diff(eu, axis=1, prepend=eu[:, :1]))).astype(np.float32)
    ev = []
    for k in trials.trial_key:
        for kind in sp.EVENT_KINDS:
            for on in rng.uniform(-30, 35, size=3):
                ev.append(dict(trial_key=k, kind=kind, onset_s=float(on), end_s=float(on) + 1.0))
    return trials, tr, pd.DataFrame(ev)


def _subset(traces, keys, signals):
    allk = traces["keys"].tolist()
    pos = {k: i for i, k in enumerate(allk)}
    if keys is None:
        rows = np.arange(len(allk))
        keys = allk
    else:
        rows = np.array([pos[k] for k in keys], dtype=int)      # unknown key -> KeyError
    sigs = [s for s in traces if s not in ("keys", "t")] if signals is None else list(signals)
    out = {"keys": np.array(list(keys), dtype=str), "t": traces["t"].copy()}
    for s in sigs:
        out[s] = traces[s][rows]
    return out


def _layer_meta(factory, threshold):
    d = factory.mktemp("layer")                  # outside tmp_path: the write-scope check sees only N's files
    (d / "coupling_build_meta.json").write_text(json.dumps(
        {"binary_threshold": threshold, "git_commit": "0" * 40, "build_id": "fake",
         "scorer_model_path": "/x/model.json"}))
    return d


@pytest.fixture
def layer(monkeypatch, tmp_path_factory):
    def install(with_3oct=True, scored_3oct=True, threshold=3):      # 3, not the live 2: labels follow the meta
        trials, traces, events = _layer(with_3oct, scored_3oct, seed=0)
        monkeypatch.setattr(cd, "load_trials", lambda cohorts=None: trials.copy())
        monkeypatch.setattr(cd, "load_traces", lambda keys=None, signals=None: _subset(traces, keys, signals))
        monkeypatch.setattr(cd, "load_events",
                            lambda kinds=None: events if kinds is None else events[events.kind.isin(kinds)])
        monkeypatch.setattr(cd, "DATA_DIR", _layer_meta(tmp_path_factory, threshold))
    return install


def _run(tmp_path, *cmds):
    for c in cmds:
        cli.main([c, *QUICK, "--out-dir", str(tmp_path / "out"), "--data-dir", str(tmp_path / "data")])


def _fast(monkeypatch):
    monkeypatch.setattr(sp, "ROWS", sp.ROWS[:3])                          # the three primary rows
    monkeypatch.setattr(sp, "synthetic_checks", lambda **k: pd.DataFrame([dict(scenario="stub", passed=True)]))


def test_cli_build_and_analyze_write_expected_outputs(layer, tmp_path):
    layer()
    _run(tmp_path, "build", "analyze")
    out, data = tmp_path / "out", tmp_path / "data"
    assert set(cli.CSV_NAMES) <= {p.name for p in out.iterdir()}
    assert set(cli.DATA_NAMES) <= {p.name for p in data.iterdir()} and (data / "N_perm").is_dir()
    miss = pd.read_csv(out / "N_feature_missing.csv")           # D1: every set, side by side, each with its n
    assert miss.set.unique().tolist() == list(sp.SET_NAMES) and {"set_label", "n_trials", "n_flies"} <= set(miss)
    prim = pd.read_csv(out / "N_primary.csv")
    assert prim.row_id.tolist() == [f"primary_{w}" for w in cd.SENSITIVITY_SETS] and "p_holm" in prim
    d = pd.read_csv(out / "N_delta_auc.csv")
    assert not d.row_id.str.startswith("primary").any()
    assert "underpowered" in set(d.status)                     # starved_control: 6 flies
    meta = json.loads((data / "N_build_meta.json").read_text())
    by_odor = pd.read_csv(out / "N_delta_auc_by_odor.csv")
    for rid in ["starved"] + [f"unstarved_{w}" for w in cd.SENSITIVITY_SETS]:
        assert by_odor[by_odor.row_id == rid].level.tolist() == meta["shared_odors"] + ["all shared odors"], rid
    assert set(by_odor.status) <= {"ok", "underpowered"}
    assert pd.read_csv(out / "N_heldout_3oct.csv").status.tolist() == ["ok"] * 3
    assert meta["spont_eu"] == sp.SPONT_EU
    co = pd.read_csv(out / "N_coefficients.csv")                # the three primary rows, three blocks
    assert set(co.row_id) == set(prim.row_id) and set(co.block) == {"abdomen", "proboscis", "history"}
    cal = pd.read_csv(out / "N_calibration.csv")
    assert {f"heldout_{w}" for w in cd.SENSITIVITY_SETS} <= set(cal.row_id)
    assert cd.COHORTS["3oct_july"].label in set(cal.panel) and set(cal.model) == {"B2", "full"}
    dec = pd.read_csv(out / "N_response_by_decile.csv")
    assert {cd.SENSITIVITY_SET_LABELS[w] for w in cd.SENSITIVITY_SETS} <= set(dec.panel)
    assert pd.read_csv(out / "N_synthetic_checks.csv").scenario.nunique() == 3
    assert pd.read_csv(out / "N_peak_r2.csv").row_id.tolist() == [f"peak_{w}" for w in cd.SENSITIVITY_SETS]
    for p in tmp_path.rglob("*"):                              # N_perm/<row_id>.npz sits under an N_* folder
        rel = p.relative_to(tmp_path)
        assert p.is_dir() or (rel.parts[0] in ("out", "data") and rel.parts[1].startswith("N")), rel


def test_cli_analyze_is_idempotent(layer, tmp_path, monkeypatch):
    layer()
    _fast(monkeypatch)
    _run(tmp_path, "build", "analyze")
    first = pd.read_csv(tmp_path / "out" / "N_primary.csv")
    _run(tmp_path, "analyze")                                  # resumes from data/N_perm
    pd.testing.assert_frame_equal(first, pd.read_csv(tmp_path / "out" / "N_primary.csv"))


def test_cli_gee_holm_is_one_family_per_component_across_the_table(layer, tmp_path, monkeypatch):
    layer()
    _fast(monkeypatch)
    call = iter(range(1, 100))

    def fake_gee(d, y_col, cols=sp.STATE_FEATURES):            # call k: p = k x (feature rank) / 1000
        k = next(call)
        return pd.DataFrame([dict(feature=f, component=c, p=k * (i + 1) / 1000, status="ok")
                             for i, f in enumerate(cols) for c in ("within", "between")])

    monkeypatch.setattr(sp, "within_between_gee", fake_gee)
    _run(tmp_path, "build", "analyze")
    g = pd.read_csv(tmp_path / "out" / "N_within_between_gee.csv")
    assert g.set.unique().tolist() == [s for s in sp.SET_NAMES if s not in ("starved_control", "heldout_3oct")]
    for _, gc in g.groupby("component"):                       # one family: all 7 sets x 12 features
        assert len(gc) == 7 * len(sp.STATE_FEATURES) and np.allclose(gc.p_holm, fly_stats.holm(gc.p.to_numpy()))
    pre = g[(g.set == "both_pre") & (g.component == "within")]
    assert not np.allclose(pre.p_holm, fly_stats.holm(pre.p.to_numpy()))     # never corrected within one set


def test_cli_without_3oct_skips_heldout(layer, tmp_path, monkeypatch):
    layer(with_3oct=False)
    _fast(monkeypatch)
    _run(tmp_path, "build", "analyze")
    assert pd.read_csv(tmp_path / "out" / "N_heldout_3oct.csv").status.tolist() == ["no_3oct_rows"] * 3
    _run(tmp_path, "plot")
    assert not (tmp_path / "out" / cli.HELDOUT_FIG).exists()


def test_cli_unscored_3oct_reports_status(layer, tmp_path, monkeypatch):
    layer(scored_3oct=False)
    _fast(monkeypatch)
    _run(tmp_path, "build", "analyze")
    assert pd.read_csv(tmp_path / "out" / "N_heldout_3oct.csv").status.tolist() == ["unscored"] * 3


def test_cli_build_copies_the_layer_threshold_and_refuses_without_it(layer, tmp_path):
    layer(threshold=3)
    _run(tmp_path, "build")
    meta = json.loads((tmp_path / "data" / "N_build_meta.json").read_text())
    assert meta["binary_threshold"] == 3 and meta["layer"]["build_id"] == "fake"
    assert meta["sensitivity_sets"] == {k: list(v) for k, v in cd.SENSITIVITY_SETS.items()}
    assert set(meta["set_counts"]) == set(sp.SET_NAMES)
    (cd.DATA_DIR / "coupling_build_meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="per_coupling_data.py build"):
        _run(tmp_path, "build")


# ---------------------------------------------------------------------------------------------- figures (Task 10)
@pytest.fixture(scope="module")
def quick_out(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    trials, traces, events = _layer(True, True, seed=0)
    mp.setattr(cd, "load_trials", lambda cohorts=None: trials.copy())
    mp.setattr(cd, "load_traces", lambda keys=None, signals=None: _subset(traces, keys, signals))
    mp.setattr(cd, "load_events", lambda kinds=None: events if kinds is None else events[events.kind.isin(kinds)])
    mp.setattr(cd, "DATA_DIR", _layer_meta(tmp_path_factory, 3))
    root = tmp_path_factory.mktemp("n")
    _run(root, "all")
    yield root / "out"
    mp.undo()


def _texts(fig):
    return " ".join(t.get_text() for t in fig.findobj(Text))


def _thr(out):
    return json.loads((out.parent / "data" / "N_build_meta.json").read_text())["binary_threshold"]


def _figs(out):
    r, k = (lambda n: pd.read_csv(out / n)), _thr(out)
    return {"N1": cli.fig_n1(r("N_response_by_decile.csv"), threshold=k),
            "N2": cli.fig_n2(r("N_model_metrics.csv"), r("N_primary.csv"), r("N_delta_auc.csv"), threshold=k),
            "N3": cli.fig_n3(r("N_calibration.csv"), threshold=k),
            "N4": cli.fig_n4(r("N_coefficients.csv"), threshold=k),
            "N5": cli.fig_n5(r("N_within_between_gee.csv"), threshold=k),
            "N6": cli.fig_n6(r("N_delta_auc.csv"), r("N_peak_r2.csv")),
            "N7": cli.fig_n7(r("N_heldout_3oct.csv"), r("N_calibration.csv"), threshold=k),
            "N8": cli.fig_n8(r("N_delta_auc_by_odor.csv"), threshold=k)}


def test_figures_have_titles_labels_and_n(quick_out):
    for name, fig in _figs(quick_out).items():
        txt = _texts(fig)
        assert "trials" in txt and "flies" in txt, name
        assert all(lbl in txt for lbl in cd.SENSITIVITY_SET_LABELS.values()) and cli.PRE_CAPTION in txt, name
        axes = [a for a in fig.axes if a.get_visible() and a.has_data()]
        assert axes and all(a.get_xlabel() for a in axes), name
        for a in axes:      # one line ink per panel besides NULL (F8); TEXT with TEXT2 fails the validator:
            # node "$V" "#191919,#666666" --mode light --pairs all      (2026-12-11; $V as in the N4 test)
            #   [FAIL] Lightness band (#191919 0.213); [FAIL] Chroma floor (both read gray);
            #   [PASS] CVD dE 29.7 (deutan); [PASS] normal 29.7; [PASS] contrast  -> FAILED (rc=1)
            inks = {matplotlib.colors.to_hex(ln.get_color()) for ln in a.get_lines()} - {fig_style.NULL}
            assert len(inks) <= 1, f"{name}: {a.get_title()!r} draws {sorted(inks)}"
        pos = [tuple(np.round(a.get_position().bounds, 4)) for a in fig.axes]
        assert len(pos) == len(set(pos)), f"{name}: twin axes"
    plt.close("all")


def test_underpowered_rows_are_greyed_and_labelled(quick_out):
    # Text ink (2026-12-11): #666666 5.74 (APCA 78.8) TEXT2 passes the 4.5:1 text minimum;
    #                        #9a9a9a 2.81 (APCA 54.1) NULL: marks and fills only, never text.
    k = _thr(quick_out)
    fig = cli.fig_n2(pd.read_csv(quick_out / "N_model_metrics.csv"), pd.read_csv(quick_out / "N_primary.csv"),
                     pd.read_csv(quick_out / "N_delta_auc.csv"), threshold=k)
    hits = [t for t in fig.findobj(Text) if "underpowered (n = " in t.get_text()]
    assert hits and all(matplotlib.colors.same_color(t.get_color(), fig_style.TEXT2) for t in hits)
    for name, f in _figs(quick_out).items():              # no figure writes any text in NULL
        assert not [t.get_text() for t in f.findobj(Text)
                    if t.get_text() and matplotlib.colors.same_color(t.get_color(), fig_style.NULL)], name
    plt.close("all")


def test_figures_label_the_response_from_the_build_meta(quick_out):
    assert _thr(quick_out) == 3                            # the fake layer's threshold, not the live 2
    for name, fig in _figs(quick_out).items():
        txt = _texts(fig)
        assert "score \u2265 2" not in txt and (name == "N6" or cli.response_label(3) in txt), name
    plt.close("all")


def test_n4_puts_one_feature_block_in_each_panel(quick_out):
    # V = <dataviz base>/scripts/validate_palette.js, 2026-12-11
    # node "$V" "#7b3fa0,#0f8a6c,#666666" --mode light --pairs all      (ABD, PER, TEXT2 in one panel)
    #   [FAIL] Chroma floor (#666666 reads gray); [FAIL] CVD separation worst #666666<->#0f8a6c dE 5.4 (deutan);
    #   [FAIL] Normal-vision floor dE 12.2 (<15)                                    -> FAILED (rc=1)
    # node "$V" "#7b3fa0,#0f8a6c,#9a9a9a" --mode light --pairs all      (one-panel variant with NULL for history)
    #   [FAIL] Chroma floor (#9a9a9a reads gray); [WARN] contrast 2.81              -> FAILED (rc=1)
    # Hence one block per panel: no panel holds two of ABD / PER / TEXT2, and the title names the block.
    fig = cli.fig_n4(pd.read_csv(quick_out / "N_coefficients.csv"), threshold=_thr(quick_out))
    ink = {"abdomen": fig_style.ABD, "proboscis": fig_style.PER, "history": fig_style.TEXT2}
    seen = set()
    for a in [a for a in fig.axes if a.patches]:
        block = next(b for b in ink if a.get_title().startswith(b))
        assert {matplotlib.colors.to_hex(p.get_facecolor()) for p in a.patches} == {ink[block]}, a.get_title()
        seen.add(block)
    assert seen == set(ink)
    plt.close(fig)


def test_cli_all_writes_every_figure(quick_out):
    assert set(cli.FIG_NAMES) | {cli.HELDOUT_FIG} <= {p.name for p in quick_out.iterdir()}


def test_empty_tables_give_no_rows_panels_not_errors():
    k = 2
    e = pd.DataFrame
    for fig in (cli.fig_n1(e(columns=["panel"]), threshold=k), cli.fig_n3(e(columns=["row_id"]), threshold=k),
                cli.fig_n4(e(columns=["row_id"]), threshold=k), cli.fig_n5(e(columns=["set"]), threshold=k),
                cli.fig_n6(e(columns=["row_id"]), e(columns=["row_id"])),
                cli.fig_n8(e(columns=["row_id"]), threshold=k)):
        assert "no rows" in _texts(fig)
        plt.close(fig)


def test_n5_draws_estimates_and_stars_for_a_fitted_set():
    rows = [dict(set="both_post", feature=f, component=c, odds_ratio=1.3, or_lo=0.9, or_hi=1.9, p_holm=0.01,
                 status="ok", n_obs=100, n_groups=20, n_events=40, n_params=5, epv=8.0)
            for f in sp.STATE_FEATURES[:3] for c in ("within", "between")]
    fig = cli.fig_n5(pd.DataFrame(rows), threshold=2)
    assert "*" in _texts(fig) and "n = 100 trials, 20 flies" in _texts(fig)
    plt.close(fig)


# ---- Analyses review round 2
def test_n6_subtitle_calls_the_onset_tuck_a_proboscis_tuck():
    fig = cli.fig_n6(pd.DataFrame(columns=["row_id"]), pd.DataFrame(columns=["row_id"]))
    txt = " ".join(_texts(fig).split())
    assert "abdomen tuck" not in txt
    assert "proboscis tuck (retraction below rest) starting 0-3 s after odor onset" in txt
    plt.close(fig)


def _n5_rows(sig_comp="within"):
    rows = []
    for f in sp.STATE_FEATURES[:3]:
        for c in ("within", "between"):
            rows.append(dict(set="both_post", feature=f, component=c, odds_ratio=1.3 if c == sig_comp else 1.1,
                             or_lo=0.9, or_hi=1.9, p_holm=0.01 if c == sig_comp else 0.5, status="ok",
                             n_obs=100, n_groups=20, n_events=40, n_params=5, epv=8.0))
    rows.append(dict(set="starved", feature="x", component="within", odds_ratio=np.nan, or_lo=np.nan, or_hi=np.nan,
                     p_holm=np.nan, status="underpowered (EPV)", n_obs=414, n_groups=46, n_events=45, n_params=12,
                     epv=3.8))
    return pd.DataFrame(rows)


def test_n5_star_sits_on_the_significant_component_row_left_of_its_interval():
    fig = cli.fig_n5(_n5_rows("within"), threshold=2)
    ax = [a for a in fig.axes if a.get_title().startswith("Sensitivity") or "Post" in a.get_title()][0]
    stars = [t for t in ax.texts if t.get_text().strip().startswith("*")]
    assert len(stars) == 3
    for t in stars:
        x, y = t.get_position()
        assert y - round(y) == pytest.approx(-0.17, abs=1e-6), "star must sit at the within-fly row's own y"
        assert x <= 0.9, "star must sit left of the interval's lower end"
        assert t.get_ha() == "right"
    assert "marks the component (within or between) whose Holm p < 0.05" in " ".join(_texts(fig).split())
    plt.close(fig)


def test_n5_x_axis_has_plain_decimal_ticks_and_the_epv_note_fits_its_axes():
    fig = cli.fig_n5(_n5_rows(), threshold=2)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for a in fig.axes:
        if not a.get_visible() or not a.get_xlabel():
            continue
        labs = [t.get_text() for t in a.get_xticklabels()]
        assert "1" in labs and len(labs) >= 3, labs
        assert all(float(s) > 0 for s in labs) and not any("^" in s or "×" in s for s in labs), labs
        assert not any(t.get_text() for t in a.get_xminorticklabels())
        for t in a.texts:
            if "EPV" in t.get_text():
                assert t.get_window_extent(r).width <= a.get_window_extent(r).width, a.get_title()
    plt.close(fig)
