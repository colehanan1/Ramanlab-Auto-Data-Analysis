import numpy as np, pandas as pd, pytest
from scripts.analysis import per_individuality as pi
from per_analysis import coupling_data as cd, individuality as ind
from _individuality_fixtures import make_trials_and_traces

CSVS = ["O_repeatability.csv", "O_split_half.csv", "O_cross_trait.csv", "O_starved_vs_unstarved.csv",
        "O_fly_means.csv", "O_caterpillar_null.csv", "O_cohort_means.csv", "O_counts.csv", "O_simulation_check.csv"]
FAST = ["--workers", "1", "--n-boot", "20", "--n-perm", "19", "--n-sims", "4"]
OWN = ["odor10sp", *(f"sensitivity:{w}" for w in cd.SENSITIVITY_SETS)]


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(pi, "_load_inputs", lambda: make_trials_and_traces(seed=0))
    return tmp_path / "O_individuality", tmp_path / "_data"


def _run(cmd, d, *extra):
    pi.main([cmd, "--out", str(d[0]), "--data-out", str(d[1]), *(extra or FAST)])


def test_build_writes_measures_parquet(dirs):
    _run("build", dirs)
    m = pd.read_parquet(dirs[1] / "O_trial_measures.parquet")
    assert {"trial_key", "batch_id", *ind.CONTINUOUS, *ind.BINARY} <= set(m.columns)


def test_analyze_writes_every_table_and_only_owned_data(dirs):
    _run("build", dirs); _run("analyze", dirs)
    assert set(CSVS) <= {p.name for p in dirs[0].iterdir()}
    assert all(p.name.startswith("O_") for p in dirs[1].iterdir())
    rep = pd.read_csv(dirs[0] / "O_repeatability.csv")
    assert rep["set"].unique().tolist() == OWN                  # D1: the three Sensitivity sets, no contrast set
    prim = rep[rep["family"].eq("primary")]
    assert prim["measure"].unique().tolist() == ["pre_frac_moving"] and prim["set"].tolist() == OWN
    need = {"O_split_half.csv": {"n_flies", "n_trials"}, "O_cross_trait.csv": {"n_flies", "n_trials"},
            "O_caterpillar_null.csv": {"n_flies", "n_trials", "n_perm"},
            "O_cohort_means.csv": {"odor", "n_trials", "n_flies", "powered", "note"},
            "O_starved_vs_unstarved.csv": {"sens_set", "n_trials_starved", "n_flies_starved",
                                           "n_trials_unstarved", "n_flies_unstarved"}}
    for name, cols in need.items():
        assert cols <= set(pd.read_csv(dirs[0] / name).columns), name
    sv = pd.read_csv(dirs[0] / "O_starved_vs_unstarved.csv")
    assert sv["sens_set"].unique().tolist() == list(cd.SENSITIVITY_SETS)
    cm = pd.read_csv(dirs[0] / "O_cohort_means.csv")
    assert (cm.loc[cm["set"].map(ind.is_contrast), "odor"] != "pooled").any()     # per-odor rows for the contrasts
    assert set(OWN) <= set(pd.read_csv(dirs[0] / "O_counts.csv")["set"])
    sim = pd.read_csv(dirs[0] / "O_simulation_check.csv")
    assert set(sim["true_R"]) == {0.0, 0.3, 0.6}


def test_analyze_reuses_checkpoints_and_recomputes_on_new_settings(dirs, monkeypatch):
    _run("build", dirs); _run("analyze", dirs)
    before = (dirs[0] / "O_repeatability.csv").read_bytes()

    def boom(*a, **k):
        raise AssertionError("recomputed")
    monkeypatch.setattr(ind, "repeatability_cell", boom)
    _run("analyze", dirs)
    assert (dirs[0] / "O_repeatability.csv").read_bytes() == before
    with pytest.raises(AssertionError, match="recomputed"):
        _run("analyze", dirs, "--workers", "1", "--n-boot", "20", "--n-perm", "29", "--n-sims", "4")


def test_analyze_recomputes_a_cell_whose_rows_change(dirs, monkeypatch):
    _run("build", dirs); _run("analyze", dirs)
    real = ind.analysis_sets

    def post_only_pooled(m):                                   # what a redefined cd.SENSITIVITY_SETS would do
        sets, pairs = real(m)
        sets["sensitivity:pooled"] = sets["sensitivity:pooled"].query("phase == 'testing'")
        return sets, pairs

    def boom(*a, **k):
        raise AssertionError("recomputed")
    monkeypatch.setattr(ind, "analysis_sets", post_only_pooled)
    monkeypatch.setattr(ind, "repeatability_cell", boom)
    with pytest.raises(AssertionError, match="recomputed"):
        _run("analyze", dirs)


import matplotlib.pyplot as plt
import matplotlib.text as mtext

FIGS = ["O1_fly_by_trial_heatmap.png", "O2_caterpillar_pre_frac_moving.png", "O3_repeatability_vs_null.png",
        "O4_starved_minus_unstarved_R.png", "O5_restlessness_vs_response.png"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _texts(fig):
    fig.canvas.draw()
    return [t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]


def _words(fig):
    return " ".join(" ".join(t.get_text() for t in _texts(fig)).split())


def _contrast_on_white(rgba):
    c = np.asarray(rgba[:3], float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 1.05 / (float(lin @ [0.2126, 0.7152, 0.0722]) + 0.05)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("O")
    d = (root / "O_individuality", root / "_data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pi, "_load_inputs", lambda: make_trials_and_traces(seed=0))
        _run("build", d); _run("analyze", d)
    return pi.load_outputs(*d)


def test_cohort_color_uses_fig_style_group():
    from per_analysis import fig_style as fst
    assert [pi.cohort_color(c) for c in ("odor10sp", "sensitivity", "3oct_july")] == [
        fst.GROUP["odor10sp"], fst.GROUP["sensitivity"], fst.GROUP["3oct_july"]] == ["#1f6fb2", "#c4541a", "#9f003e"]
    with pytest.raises(KeyError, match="nope"):
        pi.cohort_color("nope")


@pytest.mark.parametrize("name", FIGS)
def test_figure_states_n_glue_and_the_three_sensitivity_sets_without_twin_axes(built, name):
    fig = pi.FIGURES[name](built)
    words = _words(fig)
    assert "trials" in words and "flies" in words and "glue" in words
    assert all(" ".join(label.split()) in words for label in cd.SENSITIVITY_SET_LABELS.values())   # D1
    boxes = [tuple(np.round(ax.get_position().bounds, 4)) for ax in fig.axes]
    assert len(boxes) == len(set(boxes))                     # no twinx / twiny
    assert min(t.get_fontsize() for t in _texts(fig)) >= 9


def test_heatmap_colorbar_has_its_own_axes(built):
    fig = pi.FIGURES["O1_fly_by_trial_heatmap.png"](built)
    assert len([ax for ax in fig.axes if "fraction" in ax.get_ylabel() + ax.get_xlabel()]) == 1


def test_heatmap_hatches_empty_cells_and_its_ramp_starts_visible(built):
    fig = pi.FIGURES["O1_fly_by_trial_heatmap.png"](built)
    images = [im for ax in fig.axes for im in ax.get_images()]
    hatched = [c for ax in fig.axes for c in ax.collections if c.get_hatch()]
    n_empty = sum(int(np.ma.getmaskarray(im.get_array()).sum()) for im in images)
    assert n_empty > 0 and sum(len(c.get_paths()) for c in hatched) == n_empty   # every gap is the hatch, never a ramp colour
    assert all((im.norm.vmin, im.norm.vmax) == (0, 1) and im.cmap.name == pi.O1_RAMP.name for im in images)
    assert _contrast_on_white(pi.O1_RAMP(0.0)) >= 1.2        # Purples(0.2) = #e2e2ef, 1.29:1 (Purples(0.15) is 1.198:1)
    assert "no abdomen data" in _words(fig)


def test_o3_and_o4_say_how_cohorts_are_compared(built):
    assert "compared only in O4" in _words(pi.FIGURES["O3_repeatability_vs_null.png"](built))
    o4 = _words(pi.FIGURES["O4_starved_minus_unstarved_R.png"](built))
    assert "not estimable" in o4 and "after training" in o4


def test_underpowered_set_is_greyed_and_labelled(tmp_path, monkeypatch):
    monkeypatch.setattr(pi, "_load_inputs", lambda: make_trials_and_traces(seed=0, small_cohort="sensitivity"))
    d = (tmp_path / "O", tmp_path / "_data"); _run("build", d); _run("analyze", d)
    fig = pi.FIGURES["O3_repeatability_vs_null.png"](pi.load_outputs(*d))
    assert "underpowered (n = 6 flies" in " ".join(t.get_text() for t in _texts(fig))


def test_all_writes_every_output(dirs):
    _run("all", dirs)
    assert set(FIGS) | set(CSVS) <= {p.name for p in dirs[0].iterdir()}
    assert all(p.name.startswith("O_") for p in dirs[1].iterdir())


# ---------------------------------------------------------------- Analyses review round 2
def test_measure_labels_name_the_real_units():
    labs = ind.MEASURE_LABELS
    assert not any("px/s" in v for v in labs.values())        # abd_speed is a bend-angle speed
    assert "deg/s" in labs["pre_abd_speed"] and "deg/s" in labs["evoked_abd_change"]
    assert "eye widths" in labs["pre_tip_sd"]                 # abd_dist is in eye widths


@pytest.mark.parametrize("name", FIGS)
def test_figures_do_not_claim_glue_differs_when_every_set_is_new_glue(built, name):
    words = _words(pi.FIGURES[name](built)).lower()
    assert "all sets new glue" in words
    assert "differ by cohort" not in words and "differs by cohort" not in words and "glue differs" not in words
    assert "differ in glue" not in words


def test_glue_note_states_a_difference_only_when_glues_differ():
    m = pd.DataFrame({"cohort": ["odor10sp", "sensitivity", "3oct_july"], "glue": ["new", "new", "old"]})
    assert "differ" in pi._glue_note({"measures": m}, ["odor10sp", "3oct_july"])
    assert pi._glue_note({"measures": m}, ["odor10sp", "sensitivity:pre"]) == "all sets new glue"


def test_o2_band_sits_above_recessive_intervals_that_stay_inside_0_1(built):
    from matplotlib.collections import LineCollection, PolyCollection
    fig = pi.FIGURES["O2_caterpillar_pre_frac_moving.png"](built)
    saw_band = False
    for ax in fig.axes:
        bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
        ivs = [c for c in ax.collections if isinstance(c, LineCollection)]
        for c in ivs:
            ys = np.concatenate([np.asarray(s)[:, 1] for s in c.get_segments()])
            assert ys.min() >= 0 and ys.max() <= 1
            assert (c.get_alpha() or 1) <= 0.5
            assert all(b.get_zorder() > c.get_zorder() for b in bands)
        saw_band |= bool(bands)
    assert saw_band
    assert "clipped" in _words(fig)


def test_o3_states_the_p_floor_best_mark_and_what_the_binary_p_tests(built):
    words = _words(pi.FIGURES["O3_repeatability_vs_null.png"](built))
    assert "cannot go below" in words and "best possible mark" in words
    assert "overdispersion" in words and "not ICC(1)" in words


def test_under_label_for_binary_cells_gives_the_event_count_and_series():
    row = pd.Series(dict(measure="tuck_onset", n_flies_starved=23, n_flies_unstarved=206, n_trials_starved=207,
                         n_trials_unstarved=1548, n_events_starved=19, n_events_unstarved=155))
    assert pi._under_cell(row, "control only") == "control only: underpowered (19 tuck events, floor 20)"
    cont = row.copy(); cont["measure"] = "pre_frac_moving"; cont["n_flies_starved"] = 6
    assert pi._under_cell(cont, "control only") == "control only: underpowered (n = 6 flies, 207 trials)"


def test_starved_vs_unstarved_reports_events_per_side(built):
    assert {"n_events_starved", "n_events_unstarved"} <= set(built["starved_vs_unstarved"].columns)


def test_starved_vs_unstarved_variance_components_rebuild_the_fitted_R(built):
    """open-items fix 2026-12-12 r1, end to end on real REML fits: every estimated R_adj row of the written
    CSV is v_fly / (v_fly + v_batch + v_resid) of its own side."""
    sv = built["starved_vs_unstarved"]
    assert {"v_batch_starved", "v_batch_unstarved"} <= set(sv.columns)
    est = sv[sv["stat"].eq("R_adj") & sv["delta"].notna()]
    assert len(est) > 0
    for side in ("starved", "unstarved"):
        tot = est[f"v_fly_{side}"] + est[f"v_batch_{side}"] + est[f"v_resid_{side}"]
        np.testing.assert_allclose(est[f"v_fly_{side}"] / tot, est[f"estimate_{side}"], rtol=1e-9, atol=1e-12)


def test_o4_labels_the_null_line(built):
    assert "no difference" in _words(pi.FIGURES["O4_starved_minus_unstarved_R.png"](built))


# ---------------------------------------------------------------- Analyses review round 3
def test_o4_underpowered_label_masks_the_null_line_it_crosses(built):
    sv = built["starved_vs_unstarved"].copy()
    hit = sv["starved_label"].eq("control only") & sv["measure"].eq("tuck_onset")
    sv.loc[hit, ["delta", "ci_lo", "ci_hi"]] = np.nan
    sv.loc[hit, "n_events_starved"] = 19                      # the real-data label: "... (19 tuck events, floor 20)"
    fig = pi.FIGURES["O4_starved_minus_unstarved_R.png"]({**built, "starved_vs_unstarved": sv})
    fig.canvas.draw()
    crossed = 0
    for ax in fig.axes:
        labels = [t for t in ax.texts if "underpowered" in t.get_text()]
        if not labels:
            continue
        null = [ln for ln in ax.lines if list(ln.get_xdata()) == [0, 0] and list(ln.get_ydata()) == [0, 1]]
        marks = [ln.get_zorder() for ln in ax.lines if ln.get_marker() not in (None, "None", "", " ")]
        assert len(null) == 1 and marks
        x0 = ax.transData.transform((0, 0))[0]
        for t in labels:
            box = t.get_window_extent()
            crossed += bool(box.x0 < x0 < box.x1)
            patch = t.get_bbox_patch()
            assert patch is not None, f"no background behind {t.get_text()!r}: the null line shows through it"
            assert patch.get_facecolor()[3] == 1 and np.allclose(patch.get_facecolor(), ax.get_facecolor())
            assert null[0].get_zorder() < t.get_zorder() < min(marks)   # hides the line, never an estimate
    assert crossed == 3                                       # one label per panel, each on the null line


def test_tuck_onset_is_labelled_a_proboscis_tuck_not_an_abdomen_tuck():
    lab = ind.MEASURE_LABELS["tuck_onset"].lower()
    assert "proboscis" in lab and "abdomen" not in lab


def test_cohort_labels_take_their_date_range_from_the_trial_table_not_from_typed_text():
    """Dates come from cd.date_range_text on the table the figure shows; branch 0's labels carry no month."""
    t = pd.DataFrame({"cohort": ["odor10sp", "odor10sp", "sensitivity", "sensitivity"],
                      "date": ["2031-03-05", "2031-04-09", "2030-01-02", "2030-02-20"]})
    assert "2031-03-05 to 2031-04-09" in ind.cohort_label("odor10sp", t)
    assert "2030-01-02 to 2030-02-20" in ind.set_label("sensitivity:pre", t)
    assert "2031-03-05 to 2031-04-09" in ind.set_label("contrast:odor10sp:pre:control", t)
    for lab in (ind.cohort_label("odor10sp"), ind.set_label("sensitivity:post")):
        assert "(Dec" not in lab and "(Nov" not in lab and "2026" not in lab and "Nov-" not in lab
    assert not hasattr(ind, "COHORT_DATES")                      # no typed ranges left in code


def test_o4_caption_dates_equal_the_data_dates(built):
    words = _words(pi.FIGURES["O4_starved_minus_unstarved_R.png"](built))
    for c in ("odor10sp", "sensitivity"):
        assert cd.date_range_text(built["measures"], c) in words


@pytest.mark.parametrize("name", FIGS)
def test_figures_never_say_dec_vs_nov_or_abdomen_tuck(built, name):
    words = _words(pi.FIGURES[name](built))
    assert "Dec vs Nov" not in words and "Abdomen tuck" not in words and "(Dec)" not in words and "(Nov)" not in words


def test_panel_title_puts_the_date_range_on_its_own_line():
    t = pd.DataFrame({"cohort": ["sensitivity"] * 2, "date": ["2030-01-02", "2030-02-20"]})
    lines = pi._panel_title("sensitivity:pre", (10, 2), trials=t).split("\n")
    assert any(l.startswith("(2030-01-02 to 2030-02-20)") for l in lines)
    assert max(len(l) for l in lines) < 60                          # narrow enough for a three-panel row
