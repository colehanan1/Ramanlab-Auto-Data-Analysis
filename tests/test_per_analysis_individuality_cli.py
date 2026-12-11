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
