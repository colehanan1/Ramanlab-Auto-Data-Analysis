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


# ---- Analyses review round 3
def _prod_rc():
    """The plot command draws with matplotlib's default font; conftest's envelope_visuals import switches the session to
    Arial at 300 dpi, which is narrower. Overlap checks run under the production font."""
    d = matplotlib.rcParamsDefault
    return matplotlib.rc_context({"font.family": d["font.family"], "font.sans-serif": d["font.sans-serif"],
                                  "figure.dpi": 100.0})


def _struck_through(fig):
    """Texts a dashed zero line runs through inside its axes without an opaque white backing above the line."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for ax in fig.axes:
        zeros = [ln for ln in ax.lines if ln.get_linestyle() == "--" and list(ln.get_xdata()) == [0, 0]]
        if not zeros:
            continue
        ab, zx = ax.get_window_extent(r), ax.transData.transform((0.0, 0.0))[0]
        z = max(ln.get_zorder() for ln in zeros)
        leg = ax.get_legend()
        backed = [(t, t.get_bbox_patch(), t.get_zorder()) for t in ax.texts]
        if leg is not None:       # a legend's texts are backed by its frame, drawn at the legend's zorder
            backed += [(t, leg.get_frame() if leg.get_frame_on() else None, leg.get_zorder()) for t in leg.get_texts()]
        for t, patch, zorder in backed:
            bb = t.get_window_extent(r)
            if not t.get_text().strip() or not (bb.x0 < zx - 1 < zx + 1 < bb.x1 and bb.y0 < ab.y1 and bb.y1 > ab.y0):
                continue
            opaque = patch is not None and matplotlib.colors.to_rgba(patch.get_facecolor()) == (1.0, 1.0, 1.0, 1.0)
            if not (opaque and zorder > z):
                bad.append(t.get_text())
    return bad


def _crowded_ticks(fig):
    """Axes whose x tick labels (inside the view) touch or overlap their neighbour."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for ax in fig.axes:
        lo, hi = ax.get_xlim()
        boxes = sorted((lab.get_window_extent(r) for loc, lab in zip(ax.get_xticks(), ax.get_xticklabels())
                        if lo <= loc <= hi and lab.get_text()), key=lambda b: b.x0)
        if any(a.x1 + 2 > b.x0 for a, b in zip(boxes, boxes[1:])):
            bad.append(ax.get_title())
    return bad


def _n2_frames():
    """Shaped like the 2026-12-11 real N_primary.csv / N_delta_auc.csv: tiny primary rows, wide starved rows."""
    prim = pd.DataFrame([
        dict(sens_set="pre", delta=0.0038, delta_lo=-0.0113, delta_hi=0.0188, null_lo=-0.0149, null_hi=0.0015,
             perm_observed=0.0025, p_perm=0.014, p_holm=0.028, n_trials=1955, n_events=445),
        dict(sens_set="post", delta=-0.0017, delta_lo=-0.0117, delta_hi=0.0081, null_lo=-0.0122, null_hi=0.0005,
             perm_observed=-0.0051, p_perm=0.413, p_holm=0.413, n_trials=1956, n_events=488),
        dict(sens_set="pooled", delta=0.0075, delta_lo=-0.0024, delta_hi=0.0173, null_lo=-0.0072, null_hi=0.0002,
             perm_observed=0.0062, p_perm=0.001, p_holm=0.003, n_trials=3497, n_events=888)]).assign(status="ok",
                                                                                                     n_flies=252,
                                                                                target="responded")
    rows = []
    for k in cli.KIND_ORDER:
        if k in ("starved", "starved_control"):
            sets = [(k, np.nan)]
        else:
            sets = [(("unstarved_" if k == "unstarved" else "both_") + w, w) for w in cd.SENSITIVITY_SETS]
        tested = k not in ("full_vs_B1", "full_vs_B0")
        for s, w in sets:
            rows.append(dict(kind=k, set=s, sens_set=w, target="responded", status="ok", n_trials=1541, n_flies=206,
                             n_events=400, delta=0.006, delta_lo=-0.013, delta_hi=0.025,
                             null_lo=-0.018 if tested else np.nan, null_hi=0.003 if tested else np.nan,
                             perm_observed=0.004 if tested else np.nan,
                             p_perm=0.03 if tested else np.nan, p_holm=0.3 if tested else np.nan))
    d = pd.DataFrame(rows)
    d.loc[d.kind == "starved", ["delta", "delta_lo", "delta_hi", "null_lo", "null_hi", "perm_observed"]] = \
        [-0.057, -0.169, 0.035, -0.105, 0.013, -0.052]
    d.loc[d.kind == "starved_control", ["delta", "delta_lo", "delta_hi", "null_lo", "null_hi", "perm_observed"]] = \
        [-0.041, -0.206, 0.095, -0.155, 0.054, -0.048]
    return prim, d


def test_n2_forest_headers_stay_clear_of_the_zero_line_and_the_spines():
    with _prod_rc():
        prim, d = _n2_frames()
        fig = cli.fig_n2(pd.DataFrame(columns=["set"]), prim, d, threshold=2)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        heads = tuple(cli.KIND_LABELS.values()) + (cli.CONTRAST_NOTE,)
        found = [(ax, t) for ax in fig.axes for t in ax.texts if t.get_text().startswith(heads)]
        assert len(found) >= len(cli.KIND_ORDER) + 1, [t.get_text() for _, t in found]       # every kind + primary
        for ax, t in found:
            bb, ab = t.get_window_extent(r), ax.get_window_extent(r)
            assert bb.x1 <= ab.x1, f"{t.get_text()!r} runs past the axes' right edge"
            if bb.y0 < ab.y1 and bb.y1 > ab.y0:
                for name, x in (("left spine", ab.x0), ("zero line", ax.transData.transform((0.0, 0.0))[0]),
                                ("right spine", ab.x1)):
                    assert not (bb.x0 < x - 1 and bb.x1 > x + 1), f"{t.get_text()!r} crosses the {name}"
        assert _struck_through(fig) == []
        plt.close(fig)


def test_n2_primary_rows_have_their_own_axes_so_each_point_clears_its_null_band():
    with _prod_rc():
        prim, d = _n2_frames()
        fig = cli.fig_n2(pd.DataFrame(columns=["set"]), prim, d, threshold=2)
        fig.canvas.draw()

        def marker(x):
            hits = [(ax, ln) for ax in fig.axes for ln in ax.lines
                    if ln.get_marker() == "o" and len(ln.get_xdata()) == 1 and np.isclose(ln.get_xdata()[0], x)]
            assert len(hits) == 1, x
            return hits[0]

        starved_ax = marker(-0.041)[0]
        for _, row in prim.iterrows():
            ax, ln = marker(row["delta"])
            assert ax is not starved_ax, "the primary rows share an x scale with the starved rows"
            assert any(list(z.get_xdata()) == [0, 0] for z in ax.lines), "the primary axes needs its own zero line"
            lo, hi = row["null_lo"], row["null_hi"]
            edge = min((lo, hi), key=lambda e: abs(e - row["delta"]))
            y = ln.get_ydata()[0]
            gap = abs(ax.transData.transform((row["delta"], y))[0] - ax.transData.transform((edge, y))[0])
            radius = ln.get_markersize() / 2 * fig.dpi / 72
            assert gap > radius + 3, (f"{row['sens_set']}: point sits {gap:.1f} px from its null band's edge, "
                                      f"marker radius {radius:.1f} px")
        assert _crowded_ticks(fig) == []
        plt.close(fig)


def test_n8_underpowered_labels_are_not_struck_through_by_the_zero_line():
    with _prod_rc():
        rows = []
        for rid in ["starved"] + [f"unstarved_{w}" for w in cd.SENSITIVITY_SETS]:
            for lv in ODORS + ["all shared odors"]:
                weak = rid == "starved" and lv != "all shared odors"
                rows.append(dict(row_id=rid, level=lv, n_trials=46 if weak else 205, n_flies=46 if weak else 205,
                                 n_events=3 if weak else 30, status="underpowered" if weak else "ok",
                                 delta=np.nan if weak else 0.01, delta_lo=np.nan if weak else -0.03,
                                 delta_hi=np.nan if weak else 0.05))
        d = pd.DataFrame(rows)
        d.loc[(d.row_id == "starved") & (d.level == "all shared odors"),
              ["delta", "delta_lo", "delta_hi", "n_trials", "n_flies", "n_events"]] = \
            [-0.057, -0.169, 0.035, 414, 46, 45]
        d.loc[(d.row_id == "unstarved_pre") & (d.level == "paraffinoil-100"), ["delta", "delta_lo", "delta_hi"]] = \
            [0.064, 0.003, 0.131]
        fig = cli.fig_n8(d, threshold=2)
        assert sum(t.get_text().startswith("underpowered (n = ") for t in fig.findobj(Text)) == 8
        assert _struck_through(fig) == []
        plt.close(fig)


def test_n6_tuck_note_is_not_struck_through_by_the_zero_line():
    with _prod_rc():
        tuck = pd.DataFrame([dict(row_id=f"tuck_{w}", status="ok", n_trials=1955, n_flies=252, n_events=191,
                                  delta=0.037, delta_lo=0.005, delta_hi=0.065, null_lo=-0.027, null_hi=-0.0004)
                             for w in cd.SENSITIVITY_SETS]
                            + [dict(row_id="tuck_starved", status="ok", n_trials=414, n_flies=46, n_events=37,
                                    delta=0.023, delta_lo=-0.082, delta_hi=0.100, null_lo=-0.112, null_hi=0.033)])
        r2 = pd.DataFrame([dict(row_id=f"peak_{w}", status="ok", n_trials=1954, n_flies=251, delta=0.051,
                                delta_lo=0.001, delta_hi=0.104, null_lo=-0.013, null_hi=0.0)
                           for w in cd.SENSITIVITY_SETS])
        fig = cli.fig_n6(tuck, r2)
        assert "tuck detector validated on Odor10sP only" in _texts(fig)
        assert _struck_through(fig) == []
        plt.close(fig)


def test_n_starved_label_carries_no_month():
    """Critic review round 1: coupling_data labels the starved cohort 'Odor10sP (Dec)', but those flies were
    tested 2026-11-24 to 12-08 (16 flies in Nov), so N's panel and row labels must not state a month."""
    import re
    from per_analysis import coupling_data as cd
    lab = cli.STARVED_LABEL
    assert lab == "Starved · Odor10sP" and not re.search(r"\b(Nov|Dec)\b", lab)
    assert lab in cd.COHORTS["odor10sp"].label
    for name in cli.sp.SET_NAMES:
        assert not re.search(r"\b(Nov|Dec)\b", cli.set_label(name)), name


def test_n_code_has_no_typed_month_tags_and_takes_the_label_from_coupling_data():
    """Open-items fix 2026-12-12 r1: the merged coupling_data labels are month-free, so N takes the starved label
    as is (no string surgery) and its code carries no typed test date or month tag; dates come from
    cd.date_range_text over the trial table (branch 0 helper, pinned on the real tables below)."""
    import re
    src = open(cli.__file__).read()
    assert cli.STARVED_LABEL == cd.COHORTS["odor10sp"].label
    assert ".replace(" not in src.split("STARVED_LABEL =")[1].split("\n")[0]
    assert not re.search(r"\(\s*(Dec|Nov|Oct)\s*\)|\bDec vs Nov\b|\b(Oct|Nov|Dec) \d", src)
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", src)
    trials = pd.DataFrame({"cohort": ["odor10sp"] * 2 + ["sensitivity"] * 2,
                           "date": ["2026-11-24", "2026-12-08", "2026-10-09", "2026-11-12"]})
    assert cd.date_range_text(trials, "odor10sp") == "2026-11-24 to 2026-12-08"
    assert cd.date_range_text(trials, "sensitivity") == "2026-10-09 to 2026-11-12"


# ---- open-items fix 2026-12-12 r1: the mark on each permutation band is the statistic the test uses
PERM_KEY = "permutation-test statistic (first CV repeat)"


def _band_marks(fig):
    """For every grey permutation band drawn in fig: ((lo, hi), y, axes, [(marker, x) of every single-point mark at the
    band's y whose x lies on the band])."""
    out = []
    for ax in fig.axes:
        for b in ax.lines:
            if not (b.get_linewidth() >= 8 and matplotlib.colors.same_color(b.get_color(), fig_style.NULL)):
                continue
            lo, hi = sorted(float(v) for v in b.get_xdata())
            y = float(b.get_ydata()[0])
            marks = [(ln.get_marker(), float(ln.get_xdata()[0])) for ln in ax.lines
                     if len(ln.get_xdata()) == 1 and ln.get_marker() not in (None, "None", "", " ")
                     and np.isclose(float(ln.get_ydata()[0]), y) and lo <= float(ln.get_xdata()[0]) <= hi]
            out.append(((lo, hi), y, ax, marks))
    return out


def _marks_at(ax, y, marker):
    return [float(ln.get_xdata()[0]) for ln in ax.lines if len(ln.get_xdata()) == 1 and ln.get_marker() == marker
            and np.isclose(float(ln.get_ydata()[0]), y)]


def _key_clear_of_counts(fig):
    """The forest key names the open diamond and its box overlaps no count text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    legs = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None
            and any(t.get_text() == PERM_KEY for t in ax.get_legend().get_texts())]
    assert len(legs) == 1, "exactly one forest key names the permutation-test statistic"
    leg = legs[0]
    h = [hd for hd, t in zip(leg.legend_handles, leg.get_texts()) if t.get_text() == PERM_KEY][0]
    assert h.get_marker() == "D" and str(h.get_markerfacecolor()).lower() == "none"
    lb = leg.get_window_extent(r)
    hits = [t.get_text() for ax in fig.axes for t in ax.texts
            if t.get_text().strip() and lb.overlaps(t.get_window_extent(r))]
    assert hits == [], hits


def test_n2_band_mark_is_the_permutation_statistic_not_the_bootstrap_estimate():
    """Items N2/N6 (2026-12-12): p_perm compares perm_observed (repeat-0 model minus repeat-0 base) with the null band,
    so the mark drawn on the band must sit at perm_observed; delta with its CI stays as the bootstrap estimate."""
    with _prod_rc():
        prim, d = _n2_frames()
        sel = (d.kind == "abdomen_block") & (d.sens_set == "pre")      # real 2026-12-11 row: delta right of the band,
        d.loc[sel, ["delta", "delta_lo", "delta_hi", "null_lo", "null_hi", "perm_observed"]] = \
            [0.0023, -0.0087, 0.0126, -0.0098, 0.0022, 0.0017]          # the tested statistic inside it (p 0.037)
        fig = cli.fig_n2(pd.DataFrame(columns=["set"]), prim, d, threshold=2)
        bands = _band_marks(fig)
        tested = pd.concat([prim, d[d["null_lo"].notna()]], ignore_index=True)
        assert len(bands) == len(tested)
        for (lo, hi), y, ax, marks in bands:
            row = tested[np.isclose(tested.null_lo, lo) & np.isclose(tested.null_hi, hi)]
            assert len(row), (lo, hi)
            row = row.iloc[0]
            assert _marks_at(ax, y, "D") == pytest.approx([row.perm_observed]), "open diamond at perm_observed"
            d_ln = [ln for ln in ax.lines if ln.get_marker() == "D" and np.isclose(ln.get_ydata()[0], y)][0]
            o_ln = [ln for ln in ax.lines if ln.get_marker() == "o" and np.isclose(ln.get_ydata()[0], y)][0]
            assert str(d_ln.get_markerfacecolor()).lower() == "none" and d_ln.get_zorder() > o_ln.get_zorder(), \
                "a hollow diamond above the point, so neither hides the other when they coincide"
            assert _marks_at(ax, y, "o") == pytest.approx([row.delta]), "filled point stays the bootstrap estimate"
        hit = [m for (lo, hi), y, ax, m in bands if np.isclose(lo, -0.0098) and np.isclose(hi, 0.0022)]
        assert hit == [[("D", pytest.approx(0.0017))]], "the only mark on that band is the tested statistic"
        fig.canvas.draw()
        for _, row in prim.iterrows():     # confirmatory rows: a diamond off its band must visibly clear the band
            if row.null_lo <= row.perm_observed <= row.null_hi:
                continue
            (lo, hi), y, ax, _m = [b for b in bands if np.isclose(b[0][0], row.null_lo)][0]
            d_ln = [ln for ln in ax.lines if ln.get_marker() == "D" and np.isclose(ln.get_ydata()[0], y)][0]
            edge = min((lo, hi), key=lambda e: abs(e - row.perm_observed))
            gap = abs(ax.transData.transform((row.perm_observed, y))[0] - ax.transData.transform((edge, y))[0])
            half = d_ln.get_markersize() / 2 * np.sqrt(2) * fig.dpi / 72       # a 'D' is a square on its corner
            assert gap > half + 3, f"{row.sens_set}: diamond {gap:.1f} px from its band edge, half-width {half:.1f}"
        txt = " ".join(_texts(fig).split())
        assert "compares the open diamond" in txt and "not the filled point" in txt
        assert "one split, so its diamond sits on the filled point" in txt      # leave-one-batch-out rows
        _key_clear_of_counts(fig)
        plt.close(fig)


def test_n6_band_mark_is_the_permutation_statistic_not_the_bootstrap_estimate():
    with _prod_rc():
        tuck = pd.DataFrame([dict(row_id=f"tuck_{w}", status="ok", n_trials=1955, n_flies=252, n_events=191,
                                  delta=0.037, delta_lo=0.005, delta_hi=0.065, null_lo=-0.027, null_hi=-0.0004,
                                  perm_observed=0.030) for w in cd.SENSITIVITY_SETS]
                            + [dict(row_id="tuck_starved", status="ok", n_trials=414, n_flies=46, n_events=37,
                                    delta=0.040, delta_lo=-0.082, delta_hi=0.100, null_lo=-0.112, null_hi=0.033,
                                    perm_observed=0.0088)])
        r2 = pd.DataFrame([dict(row_id=f"peak_{w}", status="ok", n_trials=1954, n_flies=251, delta=0.051,
                                delta_lo=0.001, delta_hi=0.104, null_lo=-0.013, null_hi=0.0003, perm_observed=0.047)
                           for w in cd.SENSITIVITY_SETS])
        r2.loc[r2.row_id == "peak_post", ["delta", "null_hi", "perm_observed"]] = [0.002, 0.0015, 0.0005]
        fig = cli.fig_n6(tuck, r2)
        bands = _band_marks(fig)
        assert len(bands) == len(tuck) + len(r2)
        both = pd.concat([tuck, r2], ignore_index=True)
        for (lo, hi), y, ax, marks in bands:
            row = both[np.isclose(both.null_lo, lo) & np.isclose(both.null_hi, hi)
                       & np.isclose(both.delta, _marks_at(ax, y, "o")[0])].iloc[0]
            assert _marks_at(ax, y, "D") == pytest.approx([row.perm_observed])
        for lo, hi, x in ((-0.112, 0.033, 0.0088), (-0.013, 0.0015, 0.0005)):     # delta off the band, statistic on it
            hit = [m for (l, h), y, ax, m in bands if np.isclose(l, lo) and np.isclose(h, hi)]
            assert hit == [[("D", pytest.approx(x))]], (lo, hi)
        txt = " ".join(_texts(fig).split())
        assert "compares the open diamond" in txt and "not the filled point" in txt
        assert "proboscis tuck (retraction below rest) starting 0-3 s after odor onset" in txt
        _key_clear_of_counts(fig)
        assert _struck_through(fig) == []
        plt.close(fig)


def test_cli_plot_draws_perm_observed_on_every_band(quick_out):
    """Through the plot command's own CSVs: one open diamond per drawn band, at that row's perm_observed."""
    k = _thr(quick_out)
    r = lambda n: pd.read_csv(quick_out / n)      # noqa: E731
    ok = lambda f: f[(f["status"].astype(str) == "ok") & f["delta"].notna() & f["null_lo"].notna()  # noqa: E731
                     & f["null_hi"].notna()]
    dl = r("N_delta_auc.csv")
    cases = ((cli.fig_n2(r("N_model_metrics.csv"), r("N_primary.csv"), dl, threshold=k),
              pd.concat([ok(r("N_primary.csv")), ok(dl[dl["target"] == "responded"])])),
             (cli.fig_n6(dl, r("N_peak_r2.csv")),
              pd.concat([ok(dl[dl["row_id"].astype(str).str.startswith("tuck_")]), ok(r("N_peak_r2.csv"))])))
    for fig, rows in cases:
        assert len(rows)
        drawn = sorted(x for _, y, ax, _m in _band_marks(fig) for x in _marks_at(ax, y, "D"))
        assert drawn == pytest.approx(sorted(rows["perm_observed"].astype(float)))
        plt.close(fig)
