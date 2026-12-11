import pandas as pd, pytest
from per_analysis import coupling_data as cd, trial_explorer as te
from scripts.analysis import per_trial_explorer as cli
from _explorer_fixtures import K0, K1, fake_layer, fake_raw_tree, write_tiny_mp4

def test_serve_defaults():
    a = cli.build_parser().parse_args(["serve"])
    assert (a.port, a.host, a.notes, a.motifs, a.cohorts) == (8790, "127.0.0.1", te.NOTES_CSV, None, None)

def test_check_defaults():
    a = cli.build_parser().parse_args(["check"])
    assert (a.workers, a.out_dir, a.cohorts) == (4, te.OUT_DIR, None)

def test_serve_says_how_to_build_when_the_data_layer_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "DATA_DIR", tmp_path)
    with pytest.raises(SystemExit, match="per_coupling_data.py build"):
        cli.main(["serve", "--port", "0", "--notes", str(tmp_path / "n.csv")])

def test_coverage_tables_count_videos_and_rates(tmp_path):
    trials, _, _ = fake_layer()
    raw, abd = tmp_path / "raw", tmp_path / "abd"
    fake_raw_tree(raw, abd, [K0], video=write_tiny_mp4(tmp_path / "tiny.mp4")); fake_raw_tree(raw, abd, [K1], garbage=True)
    cov, rates = te.coverage_tables(trials, raw_roots=(raw,), workers=2)
    assert list(cov.columns) == ["cohort", "phase", "n_trials", "n_flies", "n_with_abdomen", "n_with_video",
                                 "n_video_unreadable", "n_no_video", "pct_video"]
    r = cov.set_index(["cohort", "phase"]).loc[("odor10sp", "testing")]
    assert (r.n_trials, r.n_flies, r.n_with_abdomen, r.n_with_video, r.n_video_unreadable, r.n_no_video, r.pct_video) == \
        (30, 10, 30, 5, 5, 20, 16.7)   # K0 and K1 are each one trial shared by 5 flies (rows)
    assert list(rates.columns) == ["dataset", "batch", "rig", "n_videos", "video_fps_min", "video_fps_max", "max_naive_drift_s"]
    b = rates.set_index(["dataset", "batch"]).loc[("IAA-Odor10sP-Control-24-1", "december_02_batch_1")]
    assert (b.n_videos, b.video_fps_min, b.video_fps_max) == (5, pytest.approx(40.0), pytest.approx(40.0))
    assert abs(b.max_naive_drift_s) < 0.01

def test_check_writes_both_csvs(tmp_path, monkeypatch):
    trials, _, _ = fake_layer()
    monkeypatch.setattr(cd, "load_trials", lambda cohorts=None: trials)
    monkeypatch.setattr(te, "RAW_ROOTS", (tmp_path / "empty",))
    cli.main(["check", "--out-dir", str(tmp_path / "S"), "--workers", "2"])
    cov = pd.read_csv(tmp_path / "S" / "explorer_coverage.csv")
    assert cov["n_trials"].sum() == 36 and cov["n_no_video"].sum() == 36
    assert pd.read_csv(tmp_path / "S" / "explorer_video_rates.csv").empty

def test_record_checks_replaces_rows_by_name(tmp_path):                         # §18.7 source CSV
    p = tmp_path / "S" / "explorer_checks.csv"
    te.record_checks(p, [dict(check="a", expected="1", observed="1", passed=True),
                         dict(check="b", expected="2", observed="3", passed=False)])
    got = te.record_checks(p, [dict(check="b", expected="2", observed="2", passed=True)])   # a re-run replaces b
    assert list(got.columns) == list(te.CHECK_COLUMNS) and te.CHECKS_CSV.name == "explorer_checks.csv"
    assert pd.read_csv(p, dtype=str, keep_default_na=False).values.tolist() == [["a", "1", "1", "True"],
                                                                                 ["b", "2", "2", "True"]]
    with pytest.raises(ValueError, match="passed"):
        te.record_checks(p, [dict(check="c", expected="1", observed="1", passed="yes")])
    assert not list(p.parent.glob("*.tmp"))

