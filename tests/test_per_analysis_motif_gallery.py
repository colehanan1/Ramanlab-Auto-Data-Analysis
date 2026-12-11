import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from per_analysis import motif_gallery as mg
from per_analysis import tuck_data as td
from per_analysis import tuck_review as tr

SIG = ("per_eu", "abd_bend_rel")


def _row(**kw):
    base = dict(dataset="DS", batch="b1", phase="testing", trial_num=3, fly_number="1", odor_on_s=30.0, fps=40.0,
                trial_key="DS/b1/fly1/testing_3", fly_id="DS/b1/fly1", cohort="odor10sp", odor="isoamylacetate-1",
                distances_path="/nonexistent/d.parquet", geometry_path=None)
    return pd.Series({**base, **kw})


def _cand(trial_row=0):
    return pd.Series(dict(trial_row=trial_row, motif=1, start=580, stop=620, centre=600, fly_id="DS/b1/fly1"))


def _video(path):                                                              # 15 s at a container-like rate
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x320:rate=39.05",
                    "-t", "15", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_trace_index_maps_to_the_raw_frame_and_container_time():
    assert mg.trace_to_frame(377, 30.0) == 1177
    assert mg.trace_to_video_s(377, 30.0, 39.052531) == pytest.approx(1177 / 39.052531)
    assert mg.trace_to_video_s(np.array([400]), 2.5, 40.0)[0] == pytest.approx(2.5)


def test_crop_points_reads_the_rows_tracking_and_geometry_files(tmp_path):
    dist, geo = tmp_path / "b1_testing_3_fly1_distances.parquet", tmp_path / "b1_testing_3_fly1_geometry.parquet"
    cols = {c: np.full(40, np.nan) for c in td.SIGNAL_COLS}
    cols.update(x_class0=np.full(40, 100.0), y_class0=np.full(40, 200.0), x_class1=np.full(40, 130.0),
                y_class1=np.full(40, 260.0))
    pd.DataFrame(cols).to_parquet(dist)
    pd.DataFrame(dict(frame=np.arange(40), eye_x=101.0, eye_y=199.0, abdomen_x=60.0, abdomen_y=150.0,
                      tip_x=40.0, tip_y=120.0)).to_parquet(geo)
    pts = mg.crop_points(_row(distances_path=str(dist), geometry_path=str(geo)), 10, 20)
    assert len(pts) == 40 and {tuple(p) for p in pts} == {(100, 200), (130, 260), (60, 150), (40, 120)}
    assert len(mg.crop_points(_row(distances_path=str(dist)), 10, 20)) == 20                # no geometry file
    assert len(mg.crop_points(_row(), 10, 20)) == 0                                         # nothing on disk


def test_build_exemplar_skips_missing_video(tmp_path):                         # Review Focus 5
    r = mg.build_exemplar(_cand(), _row(), {s: np.zeros(1800) for s in SIG}, tmp_path / "g",
                          video_for=lambda *a: None)
    assert r["status"] == "no_video" and not (tmp_path / "g").exists()


def test_build_exemplar_cuts_the_clip_at_the_container_rate(tmp_path, monkeypatch):
    vid = _video(tmp_path / "src.mp4")
    monkeypatch.setattr(mg, "crop_points", lambda row, f0, f1: np.array([[150.0, 150.0], [170.0, 180.0]]))
    r = mg.build_exemplar(_cand(), _row(odor_on_s=5.0), {s: np.zeros(1800) for s in SIG}, tmp_path / "g",
                          video_for=lambda *a: vid)
    # centre trace frame 600 -> raw frame 200 - 400 + 600 = 400; the clip spans raw frames 340-460
    assert r["status"] == "ok" and r["video_fps"] == pytest.approx(39.05)
    assert r["start_s"] == pytest.approx(340 / 39.05) and r["dur_s"] == pytest.approx(120 / 39.05)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=nw=1:nk=1", str(r["clip"])], capture_output=True, text=True).stdout
    assert abs(float(dur) - 120 / 39.05) < 0.1 and Path(r["strip"]).exists()
    assert Path(r["clip"]).parent == tmp_path / "g" / "clips"


def test_build_exemplar_reuses_a_finished_clip(tmp_path, monkeypatch):         # Review Focus 5
    vid = _video(tmp_path / "src.mp4")
    sig = {s: np.zeros(1800) for s in SIG}
    monkeypatch.setattr(mg, "crop_points", lambda row, f0, f1: np.array([[150.0, 150.0], [170.0, 180.0]]))
    first = mg.build_exemplar(_cand(), _row(odor_on_s=5.0), sig, tmp_path / "g", video_for=lambda *a: vid)
    assert first["status"] == "ok" and not list((tmp_path / "g").rglob("*.part*"))
    boom = lambda *a, **k: pytest.fail("a finished exemplar was rebuilt")
    for mod, name in ((tr, "fly_clip"), (mg, "trace_strip"), (mg, "crop_points")):
        monkeypatch.setattr(mod, name, boom)
    assert mg.build_exemplar(_cand(), _row(odor_on_s=5.0), sig, tmp_path / "g", video_for=boom) == first


def test_gallery_reports_fewer_than_six(tmp_path, monkeypatch):                # Review Focus 5
    def fake_exemplar(cand, row, sig_row, out_dir, *, video_for=None):
        ok = cand.trial_row != 1
        return dict(status="ok" if ok else "no_video", clip=f"clips/c{cand.trial_row}.mp4" if ok else "",
                    strip=f"strips/s{cand.trial_row}.png" if ok else "", video="", video_fps=np.nan,
                    start_s=np.nan, dur_s=np.nan, box=None, trial_key=row.trial_key, motif=int(cand.motif),
                    start=int(cand.start), stop=int(cand.stop))
    monkeypatch.setattr(mg, "build_exemplar", fake_exemplar)
    cands = {0: pd.DataFrame(dict(trial_row=[0, 1, 2], motif=0, start=500, stop=540, centre=520,
                                  fly_id=["a", "b", "c"]))}
    tbl = pd.DataFrame(dict(motif=[0], name=["PER out · abdomen still"], family=[0], stable=[True],
                            median_jaccard=[0.82]))
    ex = mg.build_gallery(cands, pd.DataFrame([_row(fly_id=f) for f in "abc"]),
                          {s: np.zeros((3, 1800)) for s in SIG}, tbl, tmp_path / "P_motifs" / "gallery")
    html = (tmp_path / "P_motifs" / "gallery" / "index.html").read_text()
    assert "2 of 6 exemplars found" in html and "PER out · abdomen still" in html and "#257de0" in html
    assert ex["status"].tolist() == ["ok", "no_video", "ok"]
    assert ex.loc[ex.status == "ok", "rank"].tolist() == [1, 2]


def test_gallery_lists_unstable_motifs_without_clips(tmp_path, monkeypatch):  # Review Focus 5
    built = []
    def fake_exemplar(cand, row, sig_row, out_dir, *, video_for=None):
        built.append(int(cand.motif))
        return dict(status="ok", clip=f"clips/c{cand.motif}.mp4", strip=f"strips/s{cand.motif}.png", video="",
                    video_fps=np.nan, start_s=np.nan, dur_s=np.nan, box=None, trial_key=row.trial_key,
                    motif=int(cand.motif), start=int(cand.start), stop=int(cand.stop))
    monkeypatch.setattr(mg, "build_exemplar", fake_exemplar)
    cand = lambda m: pd.DataFrame(dict(trial_row=[0], motif=m, start=500, stop=540, centre=520, fly_id=["a"]))
    names = ["PER out · abdomen still", "proboscis at rest · abdomen moving", "proboscis flicking · abdomen still"]
    tbl = pd.DataFrame(dict(motif=[0, 1, 2], name=names, family=[0, 1, 2], stable=[True, False, True],
                            median_jaccard=[0.82, 0.41, 0.9]))
    # unstable motif 1 has a candidate; stable motif 2 has no cands entry
    ex = mg.build_gallery({0: cand(0), 1: cand(1)}, pd.DataFrame([_row()]), {s: np.zeros((1, 1800)) for s in SIG},
                          tbl, tmp_path / "gallery")
    assert built == [0] and ex["motif"].tolist() == [0]
    sections, unstable = (tmp_path / "gallery" / "index.html").read_text().split("unstable: no exemplars cut")
    assert "1 of 6 exemplars found" in sections and "0 of 6 exemplars found" in sections
    assert names[0] in sections and names[2] in sections and names[1] not in sections
    assert names[1] in unstable and "0.41" in unstable and "read with care" not in sections + unstable


def test_gallery_refuses_raw_roots(tmp_path):                                  # Review Focus 5
    with pytest.raises(ValueError):
        mg.build_gallery({}, pd.DataFrame(), {}, pd.DataFrame(), tmp_path / "raw" / "gallery",
                         forbidden_roots=(tmp_path / "raw",))
    assert not (tmp_path / "raw").exists()
    with pytest.raises(ValueError):                                             # the default roots, nothing created
        mg.build_gallery({}, pd.DataFrame(), {}, pd.DataFrame(), tr.DATA_ROOT / "P_motifs" / "gallery")
