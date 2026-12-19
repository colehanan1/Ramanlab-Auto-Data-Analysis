"""PiCode/camera_guard.py: a stalled camera must never again cost a silent session.

2026-12-08, flybehavior3 december_08_batch_2_rig_3: every recording thread hung in
its first picam2.capture_request(), the trial loop's join(timeout=10) moved on
regardless, 16 trials ran with odor and light but wrote header-only frame CSVs
and no video, and the run ended with "Experiment Complete ... data landed".
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import pytest

PICODE = Path(__file__).resolve().parent.parent / "PiCode"
sys.path.insert(0, str(PICODE))

import camera_guard as cg  # noqa: E402


# ---------------------------------------------------------------- fakes
class FakeRequest:
    def __init__(self, cam):
        self.cam = cam
        self.released = False

    def make_array(self, name):
        return [[1]]

    def get_metadata(self):
        return {"SensorTimestamp": time.monotonic_ns()}

    def release(self):
        self.released = True
        self.cam.released += 1


class FakeCam:
    """Mimics picamera2: capture_request(wait=False) returns a job; wait(job, timeout)."""

    def __init__(self, stalled=False, cancel=False, block=False):
        self.stalled = stalled
        self.cancel = cancel      # job is cancelled by another thread's flush
        self.block = block        # dispatch blocks (picamera2's lock held by a wedged loop)
        self.released = 0
        self.flushed = 0
        self.grabs = 0

    def capture_request(self, wait=None):
        assert wait is False, "camera_guard must never call a blocking capture_request"
        if self.block:
            time.sleep(10)
        fut = Future()
        if self.cancel:
            from concurrent.futures import CancelledError
            fut.set_exception(CancelledError())
        elif not self.stalled:
            self.grabs += 1
            fut.set_result(FakeRequest(self))
        return fut

    def capture_array(self, name="main", wait=None):
        assert wait is False
        fut = Future()
        if self.cancel:
            from concurrent.futures import CancelledError
            fut.set_exception(CancelledError())
        elif not self.stalled:
            fut.set_result([[7]])
        return fut

    def wait(self, job, timeout=None):
        return job.result(timeout=timeout)

    def cancel_all_and_flush(self):
        self.flushed += 1


class Notes:
    def __init__(self):
        self.sent = []

    def __call__(self, title, message, priority="default", tags=""):
        self.sent.append((title, message, priority))


def make_guard(tmp_path, cams, *, reinit_hangs=False, attempts=2):
    """cams: list of cameras; reinit advances to the next one."""
    state = {"i": 0, "reinits": 0}

    def get_camera():
        return cams[state["i"]]

    def reinit():
        state["reinits"] += 1
        if reinit_hangs:
            time.sleep(5)
        state["i"] = min(state["i"] + 1, len(cams) - 1)

    notes = Notes()
    guard = cg.CameraGuard(
        get_camera=get_camera, reinit_camera=reinit, notify=notes,
        rig_label="Pi3", batch_dir=tmp_path,
        frame_timeout_s=0.05, reinit_timeout_s=0.3, reinit_attempts=attempts,
        log=lambda *a: None, notify_async=False,
    )
    return guard, notes, state


def write_trial(tmp_path, *, frames=3, video_bytes=1000, name="trial"):
    video = tmp_path / f"{name}.h264"
    if video_bytes is not None:
        video.write_bytes(b"\0" * video_bytes)
    frames_csv = tmp_path / f"{name}.csv"
    with frames_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["FrameNumber", "SensorNs", "UTC_ISO", "ActiveOFM", "FrameInterval_s", "Deviation_s"])
        for i in range(frames):
            w.writerow([i + 1, i, "x", "", "0", "0"])
    return str(video), str(frames_csv)


# ---------------------------------------------------------------- timed grabs
def test_grab_request_returns_frame_from_healthy_camera():
    cam = FakeCam()
    req = cg.grab_request(cam, timeout_s=0.1)
    assert isinstance(req, FakeRequest)


def test_grab_request_raises_instead_of_hanging_and_flushes_the_job():
    cam = FakeCam(stalled=True)
    t0 = time.monotonic()
    with pytest.raises(cg.CameraStall):
        cg.grab_request(cam, timeout_s=0.05)
    assert time.monotonic() - t0 < 1.0
    assert cam.flushed == 1, "a timed-out job must be cancelled so it cannot leak a buffer later"


def test_grab_request_turns_a_cancelled_job_into_a_stall():
    """Another thread's flush cancels our job: must be CameraStall, never CancelledError."""
    with pytest.raises(cg.CameraStall):
        cg.grab_request(FakeCam(cancel=True), timeout_s=0.1)
    with pytest.raises(cg.CameraStall):
        cg.grab_array(FakeCam(cancel=True), "main", timeout_s=0.1)


def test_grab_array_can_skip_the_global_flush():
    """The idle preview feeder must not cancel the recorder's in-flight grab."""
    cam = FakeCam(stalled=True)
    with pytest.raises(cg.CameraStall):
        cg.grab_array(cam, "main", timeout_s=0.05, flush=False)
    assert cam.flushed == 0


def test_preflight_cannot_hang_even_if_dispatch_blocks():
    cam = FakeCam(block=True)
    t0 = time.monotonic()
    with pytest.raises(cg.CameraStall):
        cg.preflight(cam, n_frames=3, timeout_s=0.05)
    assert time.monotonic() - t0 < 2.0


def test_grab_metadata_times_out():
    class MetaCam(FakeCam):
        def capture_metadata(self, wait=None):
            assert wait is False
            fut = Future()
            if not self.stalled:
                fut.set_result({"SensorTimestamp": 1})
            return fut
    assert cg.grab_metadata(MetaCam(), 0.1) == {"SensorTimestamp": 1}
    with pytest.raises(cg.CameraStall):
        cg.grab_metadata(MetaCam(stalled=True), 0.05)


def test_grab_array_times_out():
    with pytest.raises(cg.CameraStall):
        cg.grab_array(FakeCam(stalled=True), "main", timeout_s=0.05)
    assert cg.grab_array(FakeCam(), "main", timeout_s=0.1) == [[7]]


def test_preflight_releases_every_request():
    cam = FakeCam()
    cg.preflight(cam, n_frames=3, timeout_s=0.1)
    assert cam.grabs == 3 and cam.released == 3


def test_call_with_timeout_reports_a_hung_call():
    assert cg.call_with_timeout(lambda: None, 0.5) is True
    assert cg.call_with_timeout(lambda: time.sleep(2), 0.05) is False


# ---------------------------------------------------------------- trial check
def test_check_trial_ok(tmp_path):
    video, frames = write_trial(tmp_path)
    chk = cg.check_trial(video, frames, thread_alive=False)
    assert chk.ok and chk.frames == 3 and chk.video_bytes == 1000


def test_check_trial_flags_the_dec08_failure(tmp_path):
    """Header-only frame CSV, no video file, thread still stuck: all three reasons."""
    video, frames = write_trial(tmp_path, frames=0, video_bytes=None)
    chk = cg.check_trial(video, frames, thread_alive=True)
    assert not chk.ok
    assert chk.frames == 0 and chk.video_bytes == -1
    assert "still running" in chk.reason
    assert "no video" in chk.reason
    assert "no frames" in chk.reason


def test_check_trial_flags_a_mid_trial_stall_even_with_a_partial_video(tmp_path):
    video, frames = write_trial(tmp_path, frames=500, video_bytes=10_000)
    chk = cg.check_trial(video, frames, thread_alive=False, stalled=True)
    assert not chk.ok and "mid-trial" in chk.reason


def test_check_trial_flags_a_recorder_that_died(tmp_path):
    """Recorder raised mid-trial: partial video + rows must still be a lost trial."""
    video, frames = write_trial(tmp_path, frames=300, video_bytes=10_000)
    chk = cg.check_trial(video, frames, thread_alive=False, completed=False,
                         error="RuntimeError('lgpio')")
    assert not chk.ok and "did not finish" in chk.reason and "lgpio" in chk.reason


def test_check_trial_flags_too_few_frames(tmp_path):
    video, frames = write_trial(tmp_path, frames=100, video_bytes=10_000)
    chk = cg.check_trial(video, frames, thread_alive=False, expected_frames=2400)
    assert not chk.ok and "100 of ~2400" in chk.reason
    ok = cg.check_trial(video, frames, thread_alive=False, expected_frames=150)
    assert ok.ok, "the floor is lenient (50%) so fps clamping never false-alarms"


def test_check_trial_flags_empty_video(tmp_path):
    video, frames = write_trial(tmp_path, frames=10, video_bytes=0)
    chk = cg.check_trial(video, frames, thread_alive=False)
    assert not chk.ok and "empty" in chk.reason


def test_check_trial_finds_mp4_when_h264_was_already_remuxed(tmp_path):
    """Some rigs remux on the Pi; a .h264 name whose .mp4 sibling exists is fine."""
    (tmp_path / "t.mp4").write_bytes(b"\0" * 50)
    _, frames = write_trial(tmp_path, name="t", video_bytes=None)
    chk = cg.check_trial(str(tmp_path / "t.h264"), frames, thread_alive=False)
    assert chk.ok and chk.video_bytes == 50


# ---------------------------------------------------------------- guard flow
def test_before_trial_healthy_camera_needs_no_reinit(tmp_path):
    guard, notes, state = make_guard(tmp_path, [FakeCam()])
    guard.before_trial("training_1")
    assert state["reinits"] == 0 and notes.sent == []


def test_before_trial_recovers_a_camera_stalled_during_the_wait(tmp_path):
    guard, notes, state = make_guard(tmp_path, [FakeCam(stalled=True), FakeCam()])
    guard.before_trial("training_1")
    assert state["reinits"] == 1
    assert any("recovered" in t.lower() for t, _, _ in notes.sent)
    assert not guard.any_failed, "a stall fixed before the trial started loses no data"


def test_before_trial_raises_camera_dead_with_urgent_alert(tmp_path):
    guard, notes, state = make_guard(tmp_path, [FakeCam(stalled=True)])
    with pytest.raises(cg.CameraDead):
        guard.before_trial("training_1")
    assert state["reinits"] == 2
    assert notes.sent[-1][2] == "urgent"
    assert "STOPPED" in notes.sent[-1][0].upper()


def test_summary_counts_a_good_trial_then_a_pre_trial_stop(tmp_path):
    """Found in the Pi 3 e2e run: a good trial then a dead camera read '0 of 1'."""
    guard, _, _ = make_guard(tmp_path, [FakeCam()])
    v, f = write_trial(tmp_path)
    guard.after_trial("training_1", v, f, thread_alive=False)
    guard.get_camera = lambda: FakeCam(stalled=True)
    guard.reinit_camera = lambda: None
    with pytest.raises(cg.CameraDead):
        guard.before_trial("training_2")
    assert guard.summary_line().startswith("1 of 2 trials recorded video")


def test_camera_dead_before_a_trial_shows_in_the_summary(tmp_path):
    guard, notes, _ = make_guard(tmp_path, [FakeCam(stalled=True)])
    with pytest.raises(cg.CameraDead):
        guard.before_trial("testing_5")
    assert guard.any_failed
    assert "STOPPED at testing_5" in guard.summary_line()


def test_after_trial_alerts_before_attempting_recovery(tmp_path):
    """The urgent ntfy must not wait behind a (possibly slow) reinit."""
    order = []
    cams = [FakeCam(stalled=True), FakeCam()]
    state = {"i": 0}
    def reinit():
        order.append("reinit")
        state["i"] = 1
    guard = cg.CameraGuard(
        get_camera=lambda: cams[state["i"]], reinit_camera=reinit,
        notify=lambda t, m, priority="default", tags="": order.append(("ntfy", priority)),
        rig_label="Pi3", batch_dir=tmp_path, frame_timeout_s=0.05,
        reinit_timeout_s=0.3, log=lambda *a: None, notify_async=False)
    video, frames = write_trial(tmp_path, frames=0, video_bytes=None)
    guard.after_trial("training_3", video, frames, thread_alive=True)
    assert order[0] == ("ntfy", "urgent") and order[1] == "reinit"


def test_hung_reinit_is_abandoned_not_waited_on(tmp_path):
    guard, notes, state = make_guard(tmp_path, [FakeCam(stalled=True)], reinit_hangs=True, attempts=1)
    t0 = time.monotonic()
    with pytest.raises(cg.CameraDead):
        guard.before_trial("training_1")
    assert time.monotonic() - t0 < 2.0


def test_after_trial_failure_alerts_immediately_logs_and_recovers(tmp_path):
    guard, notes, state = make_guard(tmp_path, [FakeCam(stalled=True), FakeCam()])
    video, frames = write_trial(tmp_path, frames=0, video_bytes=None, name="training_1")
    chk = guard.after_trial("training_1", video, frames, thread_alive=True)
    assert not chk.ok
    urgent = [n for n in notes.sent if n[2] == "urgent"]
    assert urgent and "training_1" in urgent[0][1]
    assert state["reinits"] == 1
    rows = list(csv.DictReader((tmp_path / cg.FAILURE_LOG).open()))
    assert [r["phase_tag"] for r in rows] == ["training_1"]
    assert rows[0]["recovered"] == "yes"
    assert guard.any_failed and guard.failed_tags == ["training_1"]


def test_after_trial_ok_is_silent(tmp_path):
    guard, notes, _ = make_guard(tmp_path, [FakeCam()])
    video, frames = write_trial(tmp_path)
    assert guard.after_trial("testing_1", video, frames, thread_alive=False).ok
    assert notes.sent == [] and not (tmp_path / cg.FAILURE_LOG).exists()


def test_after_trial_unrecoverable_raises_camera_dead(tmp_path):
    guard, notes, _ = make_guard(tmp_path, [FakeCam(stalled=True)])
    video, frames = write_trial(tmp_path, frames=0, video_bytes=None)
    with pytest.raises(cg.CameraDead):
        guard.after_trial("testing_4", video, frames, thread_alive=True)
    rows = list(csv.DictReader((tmp_path / cg.FAILURE_LOG).open()))
    assert rows[0]["recovered"] == "no"


def test_summary_line_counts_trials(tmp_path):
    guard, _, _ = make_guard(tmp_path, [FakeCam(stalled=True), FakeCam()])
    ok_v, ok_f = write_trial(tmp_path, name="a")
    bad_v, bad_f = write_trial(tmp_path, name="b", frames=0, video_bytes=None)
    guard.after_trial("training_1", ok_v, ok_f, thread_alive=False)
    guard.after_trial("training_2", bad_v, bad_f, thread_alive=False)
    assert guard.trials_checked == 2
    assert "1 of 2" in guard.summary_line()
    assert "training_2" in guard.summary_line()


def test_guard_is_safe_to_call_from_two_threads(tmp_path):
    guard, _, _ = make_guard(tmp_path, [FakeCam()])
    v, f = write_trial(tmp_path)
    ts = [threading.Thread(target=guard.after_trial, args=(f"t{i}", v, f, False)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert guard.trials_checked == 8


# ---------------------------------------------------------------- deployment pins
RIG_SCRIPTS = ["combinedv2_1_pi1.py", "combinedv2_1.py", "combinedv2_1_pi3.py"]


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_never_calls_a_blocking_capture(script):
    """Every frame fetch in a rig script must go through camera_guard's timed grabs."""
    import re
    src = (PICODE / script).read_text()
    blocking = re.findall(r"\.capture_(?:request|metadata)\(\s*\)|\.capture_array\(\s*[\w\"']*\s*\)", src)
    assert blocking == [], f"{script}: blocking camera call(s) {blocking}"


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_uses_the_guard_around_every_trial(script):
    src = (PICODE / script).read_text()
    assert "from camera_guard import" in src
    assert "before_trial(" in src and "after_trial(" in src
    assert "CameraDead" in src


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_camera_lock_is_reentrant(script):
    """safe_capture_array holds camera_lock and may call reinitialize_camera_safe,
    which takes camera_lock again: a plain Lock deadlocks there."""
    src = (PICODE / script).read_text()
    assert "camera_lock = threading.RLock()" in src


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_reinit_closes_the_old_camera(script):
    """libcamera refuses Picamera2(0) while the old object is acquired; without
    close() reinitialize_camera_safe could never recover (verified on Pi 3)."""
    import re
    src = (PICODE / script).read_text()
    body = re.search(r"def reinitialize_camera_safe\(\):\n(.*?)\n(?=def )", src, re.S).group(1)
    assert '"close"' in body or "picam2.close()" in body or "old.close()" in body


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_success_ntfy_is_gated_on_the_camera_summary(script):
    """Every 'Experiment Complete' ntfy must be conditional on _cam_bad."""
    lines = (PICODE / script).read_text().splitlines()
    for i, line in enumerate(lines):
        if "Experiment Complete" in line and "ntfy_notify(" in line:
            window = "\n".join(lines[max(0, i - 4): i + 4])
            assert "_cam_bad" in window or "_cam_summary" in window, \
                f"{script}:{i + 1}: ungated success ntfy: {line.strip()}"


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_has_no_module_global_stall_flag(script):
    """A stale recorder thread must not be able to flag the next trial."""
    src = (PICODE / script).read_text()
    assert "_trial_stalled" not in src
    assert "trial_state" in src


@pytest.mark.parametrize("script", RIG_SCRIPTS)
def test_rig_script_cleanup_releases_gpio_before_touching_the_camera(script):
    src = (PICODE / script).read_text()
    tail = src[src.rindex("finally:"):]
    assert tail.index("release_gpio()") < tail.index("picam2.stop")
    assert "call_with_timeout(picam2.stop" in tail
