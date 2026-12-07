"""Speed-ups for the light-leak QC (2026-12-07: 192 new trials took ~11 min).

* ``sample_video`` must give the same redness values as the original
  per-pixel numpy mean (it now uses ``grab``/``retrieve`` + ``cv2.mean``).
* The leak step samples every 4th frame (10 Hz at 40 fps) instead of every
  2nd; a cached result from a *finer* stride is still valid and must be
  reused, so the change does not force a re-decode of every live trial.
* Trials in a batch are checked on a thread pool; the rows must not depend
  on the number of workers.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from fbpipe.steps import check_light_leak as step
from fbpipe.utils.light_stimulus import check_trial_light_leak, sample_video

FPS = 40.0
BATCH = "november_10_batch_1_rig_3"


def _write_video(path: Path, lit: tuple[float, float] | None, seconds: float = 6.0,
                 seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (96, 64))
    for i in range(int(seconds * FPS)):
        t = i / FPS
        frame = rng.integers(40, 90, size=(64, 96, 3), dtype=np.uint8)
        if lit and lit[0] <= t < lit[1]:
            frame[..., 2] = 160
        w.write(frame)
    w.release()


def _reference_sample(video: Path, roi=None, stride: int = 1) -> list[tuple[float, float]]:
    """The pre-2026-12-07 implementation, verbatim."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            crop = frame[roi[1]:roi[3], roi[0]:roi[2]] if roi is not None else frame
            b, g, r = crop[..., 0].mean(), crop[..., 1].mean(), crop[..., 2].mean()
            out.append((i / fps, r - (g + b) / 2.0))
        i += 1
    cap.release()
    return out


@pytest.mark.parametrize("roi", [None, (10, 5, 70, 50)], ids=["full", "roi"])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_sample_video_matches_the_numpy_reference(tmp_path, roi, stride):
    video = tmp_path / "v.mp4"
    _write_video(video, lit=(2.0, 3.0))
    got = [(s.t, s.redness) for s in sample_video(video, roi=roi, stride=stride)]
    ref = _reference_sample(video, roi=roi, stride=stride)
    assert len(got) == len(ref)
    np.testing.assert_allclose(np.array(got), np.array(ref), rtol=0, atol=1e-9)


def test_leak_step_samples_every_fourth_frame():
    assert step.DEFAULT_STRIDE == 4


def test_cache_from_a_finer_stride_is_reused(tmp_path):
    trial = tmp_path / "batch" / "x_testing_1"
    _write_video(trial / f"{trial.name}_distance_annotated.mp4", lit=(3.0, 4.5))

    first = check_trial_light_leak(trial, allowed_windows=[], stride=2)
    assert first["from_cache"] is False and first["leaked"] is True

    coarser = check_trial_light_leak(trial, allowed_windows=[], stride=4)
    assert coarser["from_cache"] is True and coarser["leaked"] is True


def test_cache_from_a_coarser_stride_is_not_reused(tmp_path):
    trial = tmp_path / "batch" / "x_testing_1"
    _write_video(trial / f"{trial.name}_distance_annotated.mp4", lit=None)
    check_trial_light_leak(trial, allowed_windows=[], stride=4)
    finer = check_trial_light_leak(trial, allowed_windows=[], stride=2)
    assert finer["from_cache"] is False


@pytest.mark.parametrize("lit", [(3.0, 3.6), (2.0, 5.0)], ids=["0.6s", "3s"])
def test_stride_4_still_catches_a_short_leak(tmp_path, lit):
    trial = tmp_path / "batch" / "x_testing_1"
    _write_video(trial / f"{trial.name}_distance_annotated.mp4", lit=lit)
    row = check_trial_light_leak(trial, allowed_windows=[], stride=4)
    assert row["leaked"] is True


def _trial_with(root: Path, phase_idx: str, *, lit, seed: int) -> Path:
    batch = root / "IAA-Test-24-1" / BATCH
    trial = batch / f"{BATCH}_{phase_idx}"
    _write_video(trial / f"{trial.name}_distance_annotated.mp4", lit=lit, seed=seed)
    start = 1_000_000_000_000
    pd.DataFrame([{"MonoNs": start, "OFM_Event": "RECORDING_START"}]).to_csv(
        batch / f"sensors_output_{BATCH}_{phase_idx}_20261110_120000.csv", index=False)
    return trial


def _cfg(root: Path, force: bool):
    return SimpleNamespace(force=SimpleNamespace(pipeline=force), datasets=(),
                           parallel=SimpleNamespace(enabled=False, n_jobs=1), main_directory=str(root))


def test_rows_do_not_depend_on_the_number_of_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(step, "DEFAULT_PLOTS_DIR", tmp_path / "plots")
    root = tmp_path / "data"
    for i in range(1, 9):
        _trial_with(root, f"testing_{i}", lit=(3.0, 4.5) if i in (3, 6) else None, seed=i)
    batch = root / "IAA-Test-24-1" / BATCH

    def rows(n):
        monkeypatch.setattr(step, "LEAK_WORKERS", n)
        out = step._process_fly_dir(batch, _cfg(root, force=True))
        return [{k: v for k, v in r.items() if k != "from_cache"} for r in out]

    serial, threaded = rows(1), rows(6)
    assert [r["trial_dir"] for r in threaded] == sorted(r["trial_dir"] for r in threaded)
    assert serial == threaded
    assert [Path(r["trial_dir"]).name for r in threaded if r["leaked"]] == [
        f"{BATCH}_testing_3", f"{BATCH}_testing_6"]
    assert (tmp_path / "plots" / f"{BATCH}_testing_3_leak_timeseries.png").exists()
