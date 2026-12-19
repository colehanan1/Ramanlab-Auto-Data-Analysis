"""iaa_prepost30_next.py: launcher for the 30 s-training IAA pre/post protocol.

Same session as iaa_prepost_next.py (always --training, no control arm) with
config_v2_A_prepost30train.yaml, its own batch history, and its own
IAA-PrePost10sTrain30sP-Training-<h>-<conc> push folder. The two protocols must
not share a history file, or their batch numbers collide.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

PICODE = Path(__file__).resolve().parents[1] / "PiCode"
sys.path.insert(0, str(PICODE))


def _load_mod(name):
    spec = importlib.util.spec_from_file_location(name, PICODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nxt30 = _load_mod("iaa_prepost30_next")
nxt10 = _load_mod("iaa_prepost_next")

FULL = ["--fly", "3", "--n-flies", "4", "--fly-type", "GR5a-Old",
        "--born-date", "12/14/2026", "--starved-date", "12/15/2026",
        "--starved-time", "11:32", "--starvation-hours", "24",
        "--odor-vial-conc", "1", "--odor-vial-created-date", "11/30/2026",
        "--retinal-vial-activate-date", "12/07/2026"]


def test_it_launches_the_30s_training_config():
    assert nxt30.CONFIG == "config_v2_A_prepost30train.yaml"
    assert (PICODE / nxt30.CONFIG).is_file()


def test_it_keeps_its_own_history_and_tag():
    """Sharing iaa_prepost_history.txt would mis-number both protocols' batches."""
    assert nxt30.DEFAULT_HISTORY != nxt10.DEFAULT_HISTORY
    assert nxt30.TAG != nxt10.TAG
    assert "30" in str(nxt30.DEFAULT_HISTORY)


def test_the_10s_launcher_is_untouched():
    assert nxt10.CONFIG == "config_v2_A_prepost10s.yaml"
    assert str(nxt10.DEFAULT_HISTORY).endswith("iaa_prepost_history.txt")


@pytest.mark.parametrize("host, script", [
    ("behaviorlocust", "combinedv2_1_pi1.py"),
    ("flybehavior3", "combinedv2_1_pi3.py"),
])
def test_the_dry_run_builds_a_training_command_for_each_rig(host, script, capsys, tmp_path):
    nxt30.main(["--host", host, "--dry-run", "--history", str(tmp_path / "h.txt"),
                *FULL])
    out = capsys.readouterr().out
    assert script in out
    assert "--training" in out
    assert nxt30.CONFIG in out
    assert "nothing launched, nothing recorded" in out.lower()


def test_a_dry_run_records_nothing(tmp_path, capsys):
    hist = tmp_path / "h.txt"
    nxt30.main(["--host", "flybehavior3", "--dry-run", "--history", str(hist), *FULL])
    assert not hist.exists()


def test_a_missing_intake_flag_refuses_before_touching_the_history(tmp_path):
    hist = tmp_path / "h.txt"
    with pytest.raises(SystemExit) as e:
        nxt30.main(["--host", "flybehavior3", "--history", str(hist),
                    "--fly", "3", "--n-flies", "4"])
    assert "Missing required flag" in str(e.value)
    assert not hist.exists()


def test_show_reports_the_history_without_launching(tmp_path, capsys):
    hist = tmp_path / "h.txt"
    hist.write_text("2026-12-15 10:00  training  fly=1\n")
    nxt30.main(["--show", "--history", str(hist)])
    out = capsys.readouterr().out
    assert "1 session" in out and "TRAINING" in out


def test_undo_drops_the_last_entry(tmp_path, capsys):
    hist = tmp_path / "h.txt"
    hist.write_text("2026-12-15 10:00  training  fly=1\n"
                    "2026-12-15 12:00  training  fly=2\n")
    nxt30.main(["--undo", "--history", str(hist)])
    assert hist.read_text().count("\n") == 1
    assert "fly=1" in hist.read_text()


def test_the_10s_launcher_still_builds_its_own_command(capsys, tmp_path):
    """iaa_prepost_next.main() gained keyword arguments; its own run must be
    unchanged, because the live 10 s protocol launches through it."""
    nxt10.main(["--host", "flybehavior3", "--dry-run",
                "--history", str(tmp_path / "h.txt"), *FULL])
    out = capsys.readouterr().out
    assert "config_v2_A_prepost10s.yaml" in out
    assert "config_v2_A_prepost30train.yaml" not in out
    assert "combinedv2_1_pi3.py" in out and "--training" in out
