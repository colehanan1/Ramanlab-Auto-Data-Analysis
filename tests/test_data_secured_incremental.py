"""Incremental Data-secured sync: push only files that arrived since the last good sync.

Before 2026-12-15 every pipeline run handed rsync and rclone the whole 277k-file
tree (17-29 min) to move the ~2k files a run adds. secure_copy_and_cleanup uses
shutil.copy2, which KEEPS the source mtime, so "modified since" misses fresh
copies (402 of 1,902 on 2026-12-14). A file's ctime is set when it lands in
secured storage and cannot be copied over, so that is the signal. A full sync
still runs on the first run and every ``full_sync_every_days`` as a safety net.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from fbpipe.utils import data_secured_sync as dss


def _write(p: Path, text: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _cfg(tmp_path: Path, **sync_extra) -> dict:
    return {"backups": {"data_secured_sync": {
        "enabled": True, "source": str(tmp_path / "src"),
        "file_server": {"enabled": True, "path": str(tmp_path / "fs")},
        "box": {"enabled": True, "remote": "Box-Folder", "folder": "Data-Secured"},
        "incremental": True, "state_file": str(tmp_path / "state" / "sync_state.json"),
        **sync_extra,
    }}}


@pytest.fixture
def runs(monkeypatch):
    """Capture each command and the --files-from payload it was given."""
    calls: list[dict] = []
    outcome = {"file_server": True, "box": True}

    def fake(label, cmd):
        files = None
        if "--files-from" in cmd:
            files = Path(cmd[cmd.index("--files-from") + 1]).read_text().split()
        dest = "box" if cmd[0] == "rclone" else "file_server"
        calls.append({"dest": dest, "cmd": list(cmd), "files": files})
        return outcome[dest]

    monkeypatch.setattr(dss, "_run_command", fake)
    # Production re-offers the last 2 min (ctime granularity slack; the tools skip
    # identical files). These tests write files milliseconds apart, so no slack.
    monkeypatch.setattr(dss, "CTIME_MARGIN_S", 0.0)
    return calls, outcome


def _state(tmp_path) -> dict:
    return json.loads((tmp_path / "state" / "sync_state.json").read_text())


# --- listing ---------------------------------------------------------------------

def test_changed_files_since_uses_ctime_so_copy2_preserved_mtimes_still_count(tmp_path):
    src = tmp_path / "src"
    _write(src / "old" / "a.csv")
    since = time.time()
    time.sleep(0.05)
    fresh = _write(src / "new" / "b.parquet")
    os.utime(fresh, (1_600_000_000, 1_600_000_000))   # copy2 keeps an old mtime
    _write(src / "new" / ".b2.parquet.partial")        # killed-copy leftover
    assert dss.changed_files_since(src, since) == ["new/b.parquet"]


# --- sync behaviour --------------------------------------------------------------

def test_first_run_is_a_full_sync_and_records_state(tmp_path, runs):
    calls, _ = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    res = dss.sync_data_secured(_cfg(tmp_path))
    assert res == {"file_server": True, "box": True}
    assert [c["files"] for c in calls] == [None, None]          # whole tree
    st = _state(tmp_path)
    assert set(st) == {"file_server", "box"}
    assert all(st[d]["last_ok"] and st[d]["last_full"] for d in st)


def test_next_run_pushes_only_new_files_to_both_destinations(tmp_path, runs):
    calls, _ = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    dss.sync_data_secured(_cfg(tmp_path))
    time.sleep(0.05)
    _write(tmp_path / "src" / "d2" / "b.csv")
    calls.clear()
    res = dss.sync_data_secured(_cfg(tmp_path))
    assert res == {"file_server": True, "box": True}
    assert [c["files"] for c in calls] == [["d2/b.csv"], ["d2/b.csv"]]
    box = next(c["cmd"] for c in calls if c["dest"] == "box")
    assert box[:2] == ["rclone", "copy"] and "--exclude" not in box   # rclone refuses filters with --files-from


def test_nothing_new_runs_no_command_and_reports_success(tmp_path, runs):
    calls, _ = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    dss.sync_data_secured(_cfg(tmp_path))
    calls.clear()
    assert dss.sync_data_secured(_cfg(tmp_path)) == {"file_server": True, "box": True}
    assert calls == []


def test_a_failed_destination_keeps_its_files_for_the_next_run(tmp_path, runs):
    calls, outcome = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    dss.sync_data_secured(_cfg(tmp_path))
    time.sleep(0.05)
    _write(tmp_path / "src" / "d" / "b.csv")
    outcome["box"] = False
    assert dss.sync_data_secured(_cfg(tmp_path)) == {"file_server": True, "box": False}
    outcome["box"] = True
    calls.clear()
    dss.sync_data_secured(_cfg(tmp_path))
    assert [(c["dest"], c["files"]) for c in calls] == [("box", ["d/b.csv"])]


def test_stale_full_sync_forces_a_full_pass(tmp_path, runs):
    calls, _ = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    dss.sync_data_secured(_cfg(tmp_path))
    st = _state(tmp_path)
    for d in st:
        st[d]["last_full"] -= 8 * 86400
    (tmp_path / "state" / "sync_state.json").write_text(json.dumps(st))
    calls.clear()
    dss.sync_data_secured(_cfg(tmp_path, full_sync_every_days=7))
    assert [c["files"] for c in calls] == [None, None]


def test_full_flag_and_incremental_off_both_sync_everything(tmp_path, runs):
    calls, _ = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    dss.sync_data_secured(_cfg(tmp_path))
    calls.clear()
    dss.sync_data_secured(_cfg(tmp_path), full=True)
    dss.sync_data_secured(_cfg(tmp_path, incremental=False))
    assert [c["files"] for c in calls] == [None, None, None, None]


def test_dry_run_and_sample_syncs_never_touch_the_state(tmp_path, runs):
    calls, _ = runs
    _write(tmp_path / "src" / "d" / "a.csv")
    dss.sync_data_secured(_cfg(tmp_path), dry_run=True)
    dss.sync_data_secured(_cfg(tmp_path), sample_files=["d/a.csv"])
    assert not (tmp_path / "state" / "sync_state.json").exists()
    assert calls[-1]["files"] == ["d/a.csv"]
