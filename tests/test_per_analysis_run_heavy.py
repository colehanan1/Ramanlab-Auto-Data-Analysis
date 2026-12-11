"""scripts/analysis/run_heavy.sh: global slots, thread cap, memory cap, detach."""
from __future__ import annotations

import fcntl
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "run_heavy.sh"
GIB12 = 12 * 1024 ** 3


def _run(state: Path, args, **env):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "RUN_HEAVY_DIR": str(state), **env})


def _scopes_work() -> bool:
    return subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True).returncode == 0


def test_foreground_caps_threads_and_returns_the_exit_code(tmp_path):
    r = _run(tmp_path, ["bash", "-c", 'echo "omp=$OMP_NUM_THREADS"; exit 7'])
    assert r.returncode == 7 and "omp=4" in r.stdout


@pytest.mark.skipif(not _scopes_work(), reason="no systemd user scopes here")
def test_command_runs_in_a_12g_scope_without_swap(tmp_path):
    cg = 'd=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); cat "$d/memory.max" "$d/memory.swap.max"'
    r = _run(tmp_path, ["bash", "-c", cg])
    assert r.returncode == 0 and r.stdout.split() == [str(GIB12), "0"]


def test_prlimit_fallback_caps_address_space(tmp_path):
    r = _run(tmp_path, ["bash", "-c", "ulimit -v"], RUN_HEAVY_NO_SYSTEMD="1")
    assert r.returncode == 0 and r.stdout.strip() == str(GIB12 // 1024) and "prlimit" in r.stderr


def test_waits_for_a_slot_and_times_out_when_all_three_are_held(tmp_path):
    held = []
    for i in range(3):
        fh = open(tmp_path / f"slot{i}.lock", "a")
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held.append(fh)
    r = _run(tmp_path, ["true"], RUN_HEAVY_WAIT="1")
    assert r.returncode == 75 and "no free slot" in r.stderr
    held[1].close()                                                  # free slot 1
    assert _run(tmp_path, ["true"], RUN_HEAVY_WAIT="5").returncode == 0


def test_detach_returns_at_once_and_logs_the_job(tmp_path):
    t0 = time.monotonic()
    r = _run(tmp_path, ["--detach", "--name", "dummy", "bash", "-c", "sleep 1; echo done-$OMP_NUM_THREADS"])
    assert r.returncode == 0 and time.monotonic() - t0 < 1.0
    m = re.search(r"pid=(\d+) log=(\S+) pidfile=(\S+)", r.stdout)
    pid, log, pidfile = int(m[1]), Path(m[2]), Path(m[3])
    assert pidfile.read_text().strip() == str(pid) and log.parent == tmp_path / "logs"
    subprocess.run(["timeout", "30", "tail", f"--pid={pid}", "-f", "/dev/null"], check=True)
    text = log.read_text()
    assert "done-4" in text and text.rstrip().splitlines()[-1].startswith("[run_heavy] exit=0")


def _wait_for(pred, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.parametrize("sig, code", [("TERM", 143), ("HUP", 129)])   # HUP fails if the launch uses nohup
def test_term_or_hup_to_the_printed_pid_stops_the_whole_job_and_frees_the_slot(tmp_path, sig, code):
    gc = tmp_path / "gc.pid"
    r = _run(tmp_path, ["--detach", "--name", "sig", "bash", "-c", f"sleep 300 & echo $! > {gc}; wait"])
    m = re.search(r"pid=(\d+) log=(\S+)", r.stdout)
    pid, log = int(m[1]), Path(m[2])
    assert _wait_for(lambda: gc.exists() and gc.read_text().strip())
    grandchild = int(gc.read_text())
    os.kill(pid, getattr(signal, f"SIG{sig}"))
    subprocess.run(["timeout", "30", "tail", f"--pid={pid}", "-f", "/dev/null"], check=True)
    assert _wait_for(lambda: _gone(grandchild), 5.0)             # a zombie lingers briefly until it is reaped
    last = log.read_text().rstrip().splitlines()[-1]
    assert last.startswith(f"[run_heavy] exit={code}") and last.endswith(f"signal={sig}")
    with open(tmp_path / "slot0.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)            # raises BlockingIOError if the slot were held
