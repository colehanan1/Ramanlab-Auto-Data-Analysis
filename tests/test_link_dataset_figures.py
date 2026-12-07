"""Results/Training/<cohort>/Pipeline-Figures (user 2026-11-30): one folder that
reaches every pipeline figure of a training/control pair, as links that follow the
pipeline's own files, refreshed every run."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.analysis import link_dataset_figures as ldf  # noqa: E402

NAMES = ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1", "IAA-Odor10sP-24-1"]


def _tree(root: Path) -> None:
    for rel in [
        "Graded-PER-Rasters/IAA-Odor10sP-Control-24-1/x_testing_graded.png",
        "Graded-PER-Rasters/Hex-Control-24-0.1/other.png",
        "Matrix-PER-Reactions-Model/all/reaction_matrix_IAA-Odor10sP-Training-24-1_30.png",
        "Matrix-PER-Reactions-Model/all/reaction_matrix_Hex-Training-24-0.1_30.png",
        "dataset_mean_comparisons/IAA-Odor10sP-24-1/iaa_training_vs_control.png",
        "Odor10sP-Fly-Traces/Median/IAA-Odor10sP-Training-24-1/01_iaa.png",
        "Odor10sP-Fly-Traces/IAA-Odor10sP-Training-24-1_test_traces_every_fly_and_mean.png",
    ]:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")


def test_links_every_matching_file_and_folder_keeping_the_set_name(tmp_path):
    figs, out = tmp_path / "figs", tmp_path / "out"
    _tree(figs)
    n = ldf.link_figures(figs, NAMES, out)
    expect = {
        "Graded-PER-Rasters/IAA-Odor10sP-Control-24-1",
        "Matrix-PER-Reactions-Model/all/reaction_matrix_IAA-Odor10sP-Training-24-1_30.png",
        "dataset_mean_comparisons/IAA-Odor10sP-24-1",
        "Odor10sP-Fly-Traces/Median/IAA-Odor10sP-Training-24-1",
        "Odor10sP-Fly-Traces/IAA-Odor10sP-Training-24-1_test_traces_every_fly_and_mean.png",
    }
    links = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_symlink()}
    assert links == expect and n == len(expect)
    for rel in expect:
        assert (out / rel).resolve() == (figs / rel).resolve()


def test_other_cohorts_are_not_linked(tmp_path):
    figs, out = tmp_path / "figs", tmp_path / "out"
    _tree(figs)
    ldf.link_figures(figs, NAMES, out)
    assert not any("Hex" in str(p) for p in out.rglob("*"))


def test_rerun_drops_dead_links_and_never_touches_real_files(tmp_path):
    figs, out = tmp_path / "figs", tmp_path / "out"
    _tree(figs)
    ldf.link_figures(figs, NAMES, out)
    (figs / "Matrix-PER-Reactions-Model/all/reaction_matrix_IAA-Odor10sP-Training-24-1_30.png").unlink()
    real = out / "my_notes.txt"
    real.write_text("keep me")
    ldf.link_figures(figs, NAMES, out)
    assert not (out / "Matrix-PER-Reactions-Model/all").exists()       # dead link and empty dir gone
    assert real.read_text() == "keep me"


def test_link_folder_inside_the_figures_root_is_skipped(tmp_path):
    """The out dir must never link to itself if it sits under the figures root."""
    figs = tmp_path / "figs"
    _tree(figs)
    out = figs / "IAA-Odor10sP-24-1-links"
    ldf.link_figures(figs, NAMES, out)
    assert not any(p.is_symlink() and p.resolve() == out.resolve() for p in out.rglob("*"))


# ── pipeline wiring: analysis.dataset_figure_links ──────────────────────────
import scripts.pipeline.run_workflows as rw  # noqa: E402


def test_pipeline_step_links_each_configured_group(tmp_path):
    figs = tmp_path / "figs"
    _tree(figs)
    cfg = {"dataset_figure_links": [
        {"root": str(figs), "out_dir": str(tmp_path / "a"), "names": NAMES},
        {"root": str(figs), "out_dir": str(tmp_path / "b"), "names": ["Hex-Control-24-0.1"]},
    ]}
    rw._run_dataset_figure_links(cfg)
    assert (tmp_path / "a/Graded-PER-Rasters/IAA-Odor10sP-Control-24-1").is_symlink()
    assert (tmp_path / "b/Graded-PER-Rasters/Hex-Control-24-0.1").is_symlink()


def test_pipeline_step_never_raises(tmp_path):
    rw._run_dataset_figure_links({"dataset_figure_links": [{"out_dir": "", "names": []},
                                                           {"names": ["x"]}, "junk"]})
    rw._run_dataset_figure_links({})
    rw._run_dataset_figure_links(None)


def test_config_new_links_the_odor10sp_pair():
    import yaml
    path = ROOT / "config" / "config_new.yaml"
    if not path.is_file():
        import pytest
        pytest.skip("config_new.yaml not present")
    groups = yaml.safe_load(path.read_text())["analysis"]["dataset_figure_links"]
    g = next(g for g in groups if "IAA-Odor10sP-Training-24-1" in g["names"])
    assert set(NAMES) <= set(g["names"])
    assert g["out_dir"] == "/home/ramanlab/Documents/cole/Results/Training/IAA-Odor10sP/Pipeline-Figures"
