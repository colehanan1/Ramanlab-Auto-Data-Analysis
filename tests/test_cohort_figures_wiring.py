"""The three cohort figure sets run on every pipeline run.

``Binarized-PER-Rasters``, ``Graded-PER-Rasters`` and
``Training-AUC-vs-Testing-Response`` were hand-run one-offs: they existed on disk
for whichever cohorts someone had last typed a command for, at whatever threshold
that command carried. Two of the three disagreed about which cohorts they
covered. Wiring them into ``run_workflows`` makes the set reproducible and ties
their threshold to the pipeline's.

All three read the wide envelope tables plus ``model_predictions.csv``, so they
run after ``combined`` and after the reactions step, alongside
``naive_vs_trained`` -- and like it, they are skipped when no predictions CSV
exists rather than rendering a figure from nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import scripts.pipeline.run_workflows as rw


DATASETS = [
    "EB-Control-24-1",
    "3Oct-Control-24-0.1",
    "Hex-Control-24-0.01",
    "Hex-Control-24-0.1",
]


class _ReactionPrediction:
    python = ""
    output_csv = "/tmp/preds/model_predictions.csv"


class _Settings:
    reaction_prediction = _ReactionPrediction()


def cfg_block(**over):
    block = {
        "enabled": True,
        "datasets": list(DATASETS),
        "training_wide_csv": "/tmp/csv/wide_training.parquet",
        "testing_wide_csv": "/tmp/csv/wide.parquet",
        "binarized_out_dir": "/tmp/fig/Binarized-PER-Rasters",
        "graded_out_dir": "/tmp/fig/Graded-PER-Rasters",
        "training_auc_out_dir": "/tmp/fig/Training-AUC-vs-Testing-Response",
    }
    block.update(over)
    return {"cohort_figures": block}


def commands(analysis_cfg, config_path=Path("/tmp/config_new.yaml")):
    return rw._cohort_figure_commands(
        analysis_cfg, _Settings(), python_exec="/usr/bin/python3",
        config_path=config_path,
    )


def by_script(cmds, name):
    hits = [c for c in cmds if any(str(p).endswith(name) for p in c)]
    assert len(hits) == 1, f"expected exactly one {name} command, got {len(hits)}"
    return hits[0]


def flag_values(cmd, flag):
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == flag]


# ── what gets built ───────────────────────────────────────────────────────


def test_all_three_figure_sets_are_commanded():
    cmds = commands(cfg_block())
    assert len(cmds) == 3
    # The raster script appears twice (binary + graded); the AUC script once.
    scripts = [Path(c[1]).name for c in cmds]
    assert sorted(scripts) == [
        "binarized_per_rasters.py",
        "binarized_per_rasters.py",
        "training_auc_vs_control_response.py",
    ]


def test_binary_and_graded_are_separate_runs_of_the_raster_script():
    cmds = commands(cfg_block())
    raster = [c for c in cmds if any(str(p).endswith("binarized_per_rasters.py") for p in c)]
    assert len(raster) == 2
    modes = sorted(flag_values(c, "--mode")[0] for c in raster)
    assert modes == ["binary", "graded"]


def test_each_mode_writes_to_its_own_directory():
    cmds = commands(cfg_block())
    out = {
        flag_values(c, "--mode")[0]: flag_values(c, "--out-dir")[0]
        for c in cmds
        if any(str(p).endswith("binarized_per_rasters.py") for p in c)
    }
    assert out["binary"].endswith("Binarized-PER-Rasters")
    assert out["graded"].endswith("Graded-PER-Rasters")


def test_every_configured_cohort_is_passed_to_every_set():
    """The three sets disagreed about their cohort list before this existed."""
    for cmd in commands(cfg_block()):
        assert flag_values(cmd, "--dataset") == DATASETS


def test_training_auc_gets_both_wide_tables_and_the_predictions():
    cmd = by_script(commands(cfg_block()), "training_auc_vs_control_response.py")
    assert flag_values(cmd, "--training-wide-csv") == ["/tmp/csv/wide_training.parquet"]
    assert flag_values(cmd, "--testing-wide-csv") == ["/tmp/csv/wide.parquet"]
    assert flag_values(cmd, "--predictions-csv") == ["/tmp/preds/model_predictions.csv"]


def test_predictions_csv_defaults_to_the_reaction_step_output():
    cmd = by_script(commands(cfg_block()), "training_auc_vs_control_response.py")
    assert flag_values(cmd, "--predictions-csv") == [_ReactionPrediction.output_csv]


# ── the threshold tie-in ──────────────────────────────────────────────────


def test_rasters_are_handed_the_pipeline_config():
    """This is what makes them binarise at the pipeline's theta: the raster
    script resolves its ThresholdRule out of this file's wide block."""
    cmds = commands(cfg_block(), config_path=Path("/tmp/config_new.yaml"))
    for cmd in cmds:
        if any(str(p).endswith("binarized_per_rasters.py") for p in cmd):
            assert flag_values(cmd, "--config") == ["/tmp/config_new.yaml"]


def test_no_threshold_overrides_are_passed():
    """Passing -k here would re-introduce the drift: the rule must come from
    config alone, so retuning it in one place moves the rasters too."""
    for cmd in commands(cfg_block()):
        for flag in ("-k", "--threshold-k", "--threshold-min-delta",
                     "--threshold-anchor-s"):
            assert flag not in cmd


# ── when it must not run ──────────────────────────────────────────────────


def test_absent_block_produces_nothing():
    assert commands({}) == []
    assert commands(None) == []


def test_disabled_block_produces_nothing():
    assert commands(cfg_block(enabled=False)) == []


def test_empty_dataset_list_produces_nothing():
    assert commands(cfg_block(datasets=[])) == []


def test_missing_out_dir_drops_only_that_set():
    """A cohort figure set with nowhere to write is skipped; the others run."""
    cmds = commands(cfg_block(graded_out_dir=""))
    assert len(cmds) == 2
    assert not any(flag_values(c, "--mode") == ["graded"] for c in cmds)


# ── cache key ─────────────────────────────────────────────────────────────


def test_cache_key_tracks_the_dataset_list():
    a = rw._cohort_figures_expected(cfg_block(), _Settings(), config_path=None)
    b = rw._cohort_figures_expected(
        cfg_block(datasets=DATASETS[:2]), _Settings(), config_path=None
    )
    assert a != b


def test_cache_key_tracks_the_output_directories():
    a = rw._cohort_figures_expected(cfg_block(), _Settings(), config_path=None)
    b = rw._cohort_figures_expected(
        cfg_block(graded_out_dir="/tmp/other"), _Settings(), config_path=None
    )
    assert a != b


def test_cache_key_is_stable_for_an_unchanged_config():
    a = rw._cohort_figures_expected(cfg_block(), _Settings(), config_path=None)
    b = rw._cohort_figures_expected(cfg_block(), _Settings(), config_path=None)
    assert a == b


# ── force flag + figures-only ─────────────────────────────────────────────


def test_force_settings_carries_the_new_step():
    from fbpipe.config import ForceSettings

    assert hasattr(ForceSettings(), "cohort_figures")


def test_config_new_declares_the_block():
    """The operative config must actually turn this on, or 'every run' is a lie."""
    import yaml

    path = Path(rw.REPO_ROOT) / "config" / "config_new.yaml"
    if not path.is_file():
        pytest.skip("config_new.yaml not present")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = (data.get("analysis") or {}).get("cohort_figures")
    assert block, "analysis.cohort_figures missing from config_new.yaml"
    assert block.get("enabled", True) is True
    assert block.get("datasets"), "no cohorts configured"


# ── the trained arms, unranked ────────────────────────────────────────────


def trained_block(**over):
    block = dict(cfg_block()["cohort_figures"])
    block["trained_raster_datasets"] = [
        "EB-Training-24-1",
        "3Oct-Training-24-0.1",
        "Hex-Training-24-0.01",
        "Hex-Training-24-0.1",
    ]
    block.update(over)
    return {"cohort_figures": block}


def raster_cmds(analysis_cfg):
    return [
        c for c in commands(analysis_cfg)
        if any(str(p).endswith("binarized_per_rasters.py") for p in c)
    ]


def test_trained_arms_add_a_full_second_set():
    """Both arms get all three figure sets: 3 + 3."""
    assert len(commands(trained_block())) == 6


def test_trained_rasters_sort_like_the_controls():
    """Superseded both the earlier random order and the first-exposure ratio:
    the arms are meant to be read side by side, which a different sort on each
    would defeat."""
    trained = [c for c in raster_cmds(trained_block()) if "EB-Training-24-1" in c]
    assert len(trained) == 2                      # binary + graded
    for cmd in trained:
        assert flag_values(cmd, "--sort-by") == ["ratio"]


def test_control_rasters_use_the_mean_ratio():
    for cmd in raster_cmds(trained_block()):
        if "EB-Training-24-1" in cmd:
            continue
        assert flag_values(cmd, "--sort-by") == ["ratio"]


def test_trained_raster_covers_every_trained_cohort():
    trained = [c for c in raster_cmds(trained_block())
               if "EB-Training-24-1" in c]
    assert len(trained) == 2
    assert flag_values(trained[0], "--dataset") == [
        "EB-Training-24-1", "3Oct-Training-24-0.1",
        "Hex-Training-24-0.01", "Hex-Training-24-0.1",
    ]


def test_trained_raster_writes_into_the_binarized_dir():
    trained = [c for c in raster_cmds(trained_block())
               if "EB-Training-24-1" in c][0]
    assert flag_values(trained, "--out-dir")[0].endswith("Binarized-PER-Rasters")


def test_trained_raster_still_gets_the_pipeline_config():
    trained = [c for c in raster_cmds(trained_block())
               if "EB-Training-24-1" in c][0]
    assert flag_values(trained, "--config") == ["/tmp/config_new.yaml"]


def test_no_trained_datasets_changes_nothing():
    assert len(commands(trained_block(trained_raster_datasets=[]))) == 3
    assert len(commands(cfg_block())) == 3


def test_trained_arms_get_a_graded_raster_too():
    graded = [c for c in raster_cmds(trained_block())
              if flag_values(c, "--mode") == ["graded"]]
    named = {c[i + 1] for c in graded for i, t in enumerate(c) if t == "--dataset"}
    assert "EB-Training-24-1" in named


def test_both_arms_reach_the_training_auc_set():
    """It used to be control-only. The analysis transfers -- "does conditioning
    vigor predict the test response" is well posed for a trained arm too -- and
    that module's captions follow the arm, so no trained figure claims its odor
    was presented unpaired."""
    auc = [c for c in commands(trained_block())
           if any(str(p).endswith("training_auc_vs_control_response.py") for p in c)]
    assert len(auc) == 2
    named = {c[i + 1] for c in auc for i, t in enumerate(c) if t == "--dataset"}
    assert set(DATASETS) <= named
    assert "EB-Training-24-1" in named


def test_config_new_declares_the_trained_arms():
    import yaml

    path = Path(rw.REPO_ROOT) / "config" / "config_new.yaml"
    if not path.is_file():
        pytest.skip("config_new.yaml not present")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = (data.get("analysis") or {}).get("cohort_figures") or {}
    assert block.get("trained_raster_datasets"), "no trained arms configured"



# ── ratio sorting reaches the pipeline ────────────────────────────────────


def test_control_rasters_sort_by_ratio():
    """Fold-change over each fly's own baseline, averaged across conditioning
    trials -- not bare AUC-During, and not the odor-fraction default."""
    for cmd in raster_cmds(cfg_block()):
        assert flag_values(cmd, "--sort-by") == ["ratio"]


def test_every_raster_command_sorts_by_ratio():
    for cmd in raster_cmds(trained_block()):
        assert flag_values(cmd, "--sort-by") == ["ratio"]


def test_trained_rasters_are_no_longer_random():
    for cmd in raster_cmds(trained_block()):
        assert flag_values(cmd, "--sort-by") not in (["random"], ["ratio_first"])


def test_sort_keys_the_pipeline_asks_for_actually_exist():
    """Guards a typo that argparse would reject only at figure time, after the
    rest of the run had already succeeded."""
    import matplotlib
    matplotlib.use("Agg")
    from scripts.analysis import binarized_per_rasters as bpr

    for cmd in raster_cmds(trained_block()):
        for key in flag_values(cmd, "--sort-by"):
            assert key in bpr.SORT_KEYS, key


# ── the training-AUC sidecar keeps held datasets' entries ────────────────────


def _auc_night(tmp_path, monkeypatch, frozen):
    """One _run_cohort_figures; each AUC run rewrites the sidecar with the
    datasets it was given, as the real script does."""
    import json
    import subprocess

    out = tmp_path / "Training-AUC-vs-Testing-Response"
    block = trained_block(training_auc_out_dir=str(out),
                          binarized_out_dir=str(tmp_path / "bin"),
                          graded_out_dir=str(tmp_path / "graded"))
    ran = []

    def _run(cmd, env=None, capture_output=False):
        if str(cmd[1]).endswith("training_auc_vs_control_response.py"):
            names = flag_values(cmd, "--dataset")
            ran.append(names)
            out.mkdir(parents=True, exist_ok=True)
            meta = {n: {"dataset": n, "n_flies": len(n)} for n in names}
            (out / "training_auc_vs_control_response.json").write_text(
                json.dumps(meta, indent=2, default=float), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rw.subprocess, "run", _run)
    monkeypatch.setattr(rw, "_figure_frozen_datasets", lambda settings: list(frozen))
    rw._run_cohort_figures(block, _Settings(), config_path=Path("/tmp/config_new.yaml"))
    sidecar = out / "training_auc_vs_control_response.json"
    return ran, json.loads(sidecar.read_text()) if sidecar.exists() else None


def test_the_training_auc_sidecar_keeps_held_datasets(tmp_path, monkeypatch):
    """Night 1 draws every cohort (the trained run, last, writes the sidecar);
    on night 3 only Hex-Control-24-0.1 is redrawn. The entries of the held
    datasets an earlier run wrote must stay."""
    trained = ["EB-Training-24-1", "3Oct-Training-24-0.1",
               "Hex-Training-24-0.01", "Hex-Training-24-0.1"]
    ran, first = _auc_night(tmp_path, monkeypatch, frozen=())
    assert ran == [DATASETS, trained]
    assert list(first) == trained
    held = [d for d in DATASETS + trained if d != "Hex-Control-24-0.1"]
    ran, third = _auc_night(tmp_path, monkeypatch, frozen=held)
    assert ran == [["Hex-Control-24-0.1"]]
    assert third["Hex-Control-24-0.1"] == {"dataset": "Hex-Control-24-0.1", "n_flies": 18}
    assert {k: third[k] for k in trained} == first


def test_the_training_auc_sidecar_drops_datasets_no_longer_configured(tmp_path, monkeypatch):
    _auc_night(tmp_path, monkeypatch, frozen=())
    sidecar = tmp_path / "Training-AUC-vs-Testing-Response" / "training_auc_vs_control_response.json"
    import json

    meta = json.loads(sidecar.read_text())
    meta["Gone-Training-24-1"] = {"dataset": "Gone-Training-24-1"}
    sidecar.write_text(json.dumps(meta))
    held = [d for d in DATASETS if d != "Hex-Control-24-0.1"] + list(meta)
    _, third = _auc_night(tmp_path, monkeypatch, frozen=held)
    assert "Gone-Training-24-1" not in third


# ── full-trial graded rasters + per-fly trace figures (user 2026-11-30) ──
# Two hand-run sets for the 10 s IAA cohort, wired into the same step so they
# rebuild with it: graded rasters over the whole trial (30 s before odor onset
# to 40 s after), and every fly's test trace + the mean / median per odor.

ODOR10SP = ["IAA-Odor10sP-Control-24-1", "IAA-Odor10sP-Training-24-1"]


def extras_block(**over):
    block = dict(cfg_block()["cohort_figures"])
    block["graded_full_trial"] = {
        "out_dir": "/tmp/fig/Graded-PER-Rasters-Full-Trial",
        "pre_s": 30, "post_s": 40,
        "datasets": ["IAA-Odor10sP-Control-24-1"],
        "trained_datasets": ["IAA-Odor10sP-Training-24-1"],
    }
    block["fly_traces"] = {
        "out_dir": "/tmp/fig/Odor10sP-Fly-Traces",
        "datasets": list(ODOR10SP),
        "stats": ["mean", "median"],
    }
    block.update(over)
    return {"cohort_figures": block}


def full_trial_cmds(cmds):
    return [c for c in cmds if "/tmp/fig/Graded-PER-Rasters-Full-Trial" in c]


def trace_cmds(cmds):
    return [c for c in cmds if any(str(p).endswith("odor10sp_fly_traces.py") for p in c)]


def test_full_trial_rasters_are_graded_over_the_whole_trial():
    cmds = full_trial_cmds(commands(extras_block()))
    assert len(cmds) == 2                      # control arm, trained arm
    for c in cmds:
        assert flag_values(c, "--mode") == ["graded"]
        assert flag_values(c, "--pre-s") == ["30.0"]
        assert flag_values(c, "--post-s") == ["40.0"]
        assert flag_values(c, "--config") == ["/tmp/config_new.yaml"]
    assert sorted(d for c in cmds for d in flag_values(c, "--dataset")) == sorted(ODOR10SP)


def test_fly_traces_run_once_per_stat_over_every_dataset():
    cmds = trace_cmds(commands(extras_block()))
    assert sorted(flag_values(c, "--stat")[0] for c in cmds) == ["mean", "median"]
    for c in cmds:
        assert flag_values(c, "--dataset") == ODOR10SP
        assert flag_values(c, "--out-dir") == ["/tmp/fig/Odor10sP-Fly-Traces"]
        assert flag_values(c, "--wide") == ["/tmp/csv/wide.parquet"]


def test_extras_leave_the_original_six_untouched():
    base = commands(trained_block())
    with_extras = commands(dict(extras_block(trained_raster_datasets=trained_block()
                                             ["cohort_figures"]["trained_raster_datasets"])))
    assert [c for c in with_extras if c in base] == base
    assert len(with_extras) == len(base) + 4


def test_frozen_datasets_are_dropped_from_the_extras(monkeypatch):
    monkeypatch.setattr(rw, "_figure_frozen_datasets", lambda s: ["IAA-Odor10sP-Training-24-1"])
    cmds = commands(extras_block())
    assert len(full_trial_cmds(cmds)) == 1
    for c in trace_cmds(cmds):
        assert flag_values(c, "--dataset") == ["IAA-Odor10sP-Control-24-1"]


def test_extras_change_the_cache_key():
    a = rw._cohort_figures_expected(cfg_block(), _Settings(), config_path=None)
    b = rw._cohort_figures_expected(extras_block(), _Settings(), config_path=None)
    assert a["commands"] != b["commands"]


def test_config_new_wires_the_odor10sp_extras():
    import yaml
    path = Path(rw.REPO_ROOT) / "config" / "config_new.yaml"
    if not path.is_file():
        pytest.skip("config_new.yaml not present")
    block = yaml.safe_load(path.read_text())["analysis"]["cohort_figures"]
    full = block["graded_full_trial"]
    assert full["out_dir"].endswith("New-Opto-Fly-Figures/Graded-PER-Rasters-Full-Trial")
    assert set(full["datasets"]) | set(full["trained_datasets"]) == set(ODOR10SP)
    traces = block["fly_traces"]
    assert traces["out_dir"].endswith("New-Opto-Fly-Figures/Odor10sP-Fly-Traces")
    assert set(traces["datasets"]) == set(ODOR10SP)
    assert set(traces["stats"]) == {"mean", "median"}
