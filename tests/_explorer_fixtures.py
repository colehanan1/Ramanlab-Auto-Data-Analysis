"""Synthetic data layer for the explorer tests (plan S Task 2): small, pinned, no real data."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd

N = cd.N_FRAMES
_CTRL = "IAA-Odor10sP-Control-24-1"
_TRAIN = "IAA-Odor10sP-Training-24-1"
_SENS = "IAA-Sensitivity-1-1"
_EVENT_COLS = list(cd.EVENT_COLUMNS)


def _keyof(ds, batch, fly, label):
    return f"{ds}/{batch}/fly{fly}/{label}"


def _row(ds, batch, fly, phase, num, *, cohort, group, rig, on_s, dur_s, pos):
    return dict(trial_key=_keyof(ds, batch, fly, f"{phase}_{num}"), cohort=cohort, dataset=ds, batch=batch,
                fly_number=str(fly), fly_id=f"{ds}/{batch}/fly{fly}", rig=rig, phase=phase, trial_num=num,
                trial_pos=pos, odor="isoamylacetate-1", odor_label="IAA", odor_on_s=on_s,
                odor_off_s=on_s + dur_s, odor_dur_s=dur_s, fps=40.0, group=group)


def _finish(rows, n_extra_cols=True):
    t = pd.DataFrame(rows).sort_values("trial_key").reset_index(drop=True)
    n = len(t)
    t["abdomen_unusable"] = pd.Series([None] * n, dtype=object)
    return t


def _events(rows):
    return pd.DataFrame(rows, columns=_EVENT_COLS)


def _traces(trials, per, abd_speed, abd_bend, abd_dist):
    n = len(trials)
    keys = np.array(trials["trial_key"].tolist()[::-1], dtype=str)           # reversed on purpose
    order = np.arange(n)[::-1]

    def blk(v):
        return np.repeat(np.asarray(v, dtype=np.float32)[order, None], N, axis=1)
    return {"keys": keys, "t": cd.T.copy(), "per_eu": blk(per), "abd_speed": blk(abd_speed),
            "abd_bend_rel": blk(abd_bend), "abd_dist": blk(abd_dist)}


def fake_layer():
    rows = []
    for ds, batch, group in ((_CTRL, "december_02_batch_1", "control"), (_TRAIN, "december_01_batch_1", "trained")):
        for fly in range(1, 6):
            for k in range(1, 4):
                rows.append(_row(ds, batch, fly, "testing", k, cohort="odor10sp", group=group, rig=1,
                                 on_s=29.425, dur_s=0.0, pos=6 + k))
    for fly in range(1, 4):
        for phase, pos in (("pretest", 1), ("testing", 8)):
            rows.append(_row(_SENS, "november_03_batch_1_rig_2", fly, phase, 1, cohort="sensitivity",
                             group="unstarved", rig=2, on_s=30.0, dur_s=0.0, pos=pos))
    t = _finish(rows)
    n = len(t)
    odd = np.arange(n) % 2 == 1
    sens = (t["cohort"] == "sensitivity").to_numpy()
    dur = np.where(sens, np.where(odd, 30.2, 29.4), np.where(odd, 10.1, 9.75))
    t["odor_dur_s"] = dur
    t["odor_off_s"] = t["odor_on_s"] + dur
    t["score"] = pd.array([[-1, 0, 1, 2, 3, pd.NA][i % 6] for i in range(n)], dtype="Int64")
    t["responded"] = (t["score"] >= 2).astype("boolean")
    t["human_score"] = pd.array([pd.NA] * n, dtype="Int64")
    pre_sens = sens & (t["phase"] == "pretest").to_numpy()
    t["has_abdomen"] = ~pre_sens
    t["tuck_onset"] = [i == 0 for i in range(n)]
    t["tuck_odor"] = [i in (0, 1) for i in range(n)]
    t.loc[30, "abdomen_unusable"] = "abdomen clipped by the frame edge"
    i = np.arange(n, dtype=float)
    tr = _traces(t, i, 2 * i, i - 5, 0.1 * i)
    # traces rows are in reversed table order: row for table index j sits at n-1-j
    for s in ("abd_speed", "abd_bend_rel", "abd_dist"):
        for j in np.flatnonzero(pre_sens):
            tr[s][n - 1 - j, :] = np.nan
    tr["per_eu"][n - 1, 500:520] = np.nan
    ev = _events([
        (t.loc[0, "trial_key"], "tuck", 1.0, 2.0, 1.5, 1.0, "none", "onset_0_3"),
        (t.loc[0, "trial_key"], "abd_move", 0.5, 2.0, 1.0, 5.0, "up", "onset_0_3"),
        (t.loc[1, "trial_key"], "tuck", 5.0, 6.0, 5.5, 1.0, "none", "during"),
        (t.loc[2, "trial_key"], "tuck", -5.0, -4.0, -4.5, 1.0, "none", "before"),
        (t.loc[3, "trial_key"], "extension", 2.0, 3.0, 2.5, 1.0, "none", "onset_0_3"),
    ])
    return t, tr, ev


def mini_layer(values_by_fly):
    rows, vals = [], []
    for fly, vs in values_by_fly.items():
        for k, v in enumerate(vs, 1):
            rows.append(_row(_TRAIN, "december_01_batch_1", fly, "testing", k, cohort="odor10sp",
                             group="trained", rig=1, on_s=29.425, dur_s=10.0, pos=6 + k))
            vals.append((rows[-1]["trial_key"], v))
    t = _finish(rows)
    n = len(t)
    t["score"] = pd.array([2] * n, dtype="Int64")
    t["responded"] = pd.array([True] * n, dtype="boolean")
    t["human_score"] = pd.array([pd.NA] * n, dtype="Int64")
    t["has_abdomen"] = True
    t["tuck_onset"] = False
    t["tuck_odor"] = False
    v = dict(vals)
    x = np.array([v[k] for k in t["trial_key"]], dtype=float)
    return t, _traces(t, x, x, x, x), _events([])


def _keys():
    t, _, _ = fake_layer()
    return t["trial_key"].tolist()


_K = _keys()
K0, K1, K2, K3 = _K[0], _K[1], _K[2], _K[3]
KS_PRE = _K[30]


def _ffmpeg():
    return shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))


def write_tiny_mp4(path: Path) -> Path:
    """64x48 at 40 fps, 40 frames (1 s)."""
    exe = _ffmpeg()
    if not Path(exe).exists():
        pytest.skip("ffmpeg not available")
    subprocess.run([exe, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=40",
                    "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return Path(path)


def fake_raw_tree(raw: Path, abd: Path, keys, *, video: Path | None = None, garbage: bool = False) -> None:
    """Per key: a production distances parquet, a matching abdomen geometry parquet and (optionally) a video."""
    from per_analysis import tuck_data
    t, _, _ = fake_layer()
    by_key = t.set_index("trial_key")
    for key in keys:
        r = by_key.loc[key]
        ds, batch, phase, n, fly = r["dataset"], r["batch"], r["phase"], int(r["trial_num"]), str(r["fly_number"])
        stem = f"{batch}_{phase}_{n}"
        d = Path(raw) / ds / batch / stem
        d.mkdir(parents=True, exist_ok=True)
        cols = {c: np.full(10, np.nan) for c in tuck_data.SIGNAL_COLS}
        cols.update(x_class0=np.full(10, 40.0), y_class0=np.full(10, 20.0), eye_live_x=np.full(10, 40.0),
                    eye_live_y=np.full(10, 20.0), x_class1=np.full(10, 41.0), y_class1=np.full(10, 30.0))
        pd.DataFrame(cols).to_parquet(d / f"{stem}_fly{fly}_distances.parquet")
        g = Path(abd) / ds / batch / "geometry" / stem
        g.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"eye_x": np.full(10, 40.5), "eye_y": np.full(10, 20.5), "abdomen_x": np.full(10, 20.0),
                      "abdomen_y": np.full(10, 22.0), "tip_x": np.full(10, 10.0),
                      "tip_y": np.full(10, 30.0)}).to_parquet(g / f"{stem}_fly{fly}_geometry.parquet")
        name = Path(raw) / ds / batch / f"output_{stem}_Odor-1_20261201_115222.mp4"
        if garbage:
            name.write_bytes(b"not a video")
        elif video is not None:
            shutil.copy(video, name)


@pytest.fixture
def live_server(tmp_path):
    """The explorer on port 0 over ``fake_layer()``: K0 has a tiny mp4, tables and a two-motif table."""
    import threading
    from types import SimpleNamespace
    from per_analysis import trial_explorer as te
    t, tr, ev = fake_layer()
    raw, abd = tmp_path / "raw", tmp_path / "abd"
    tiny = write_tiny_mp4(tmp_path / "tiny.mp4")
    fake_raw_tree(raw, abd, [K0], video=tiny)
    mcsv = tmp_path / "motifs.csv"
    pd.DataFrame([{"trial_key": K0, "start_s": 0.0, "end_s": 0.5, "motif": "3", "name": "abdomen curl"},
                  {"trial_key": K0, "start_s": 1.0, "end_s": 2.0, "motif": "1", "name": "proboscis flick"},
                  ]).to_csv(mcsv, index=False)
    data = te.ExplorerData.from_frames(t, tr, ev, motifs=te.load_motifs(mcsv), raw_roots=(raw,),
                                       abdomen_root=abd)
    notes = tmp_path / "S" / "explorer_notes.csv"
    srv = te.make_explorer_server(data, port=0, notes_path=notes)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield SimpleNamespace(srv=srv, port=srv.server_address[1], notes=notes,
                              tiny=raw / K0.split("/")[0] / K0.split("/")[1] /
                              next(p.name for p in (raw / K0.split("/")[0] / K0.split("/")[1]).glob("output_*.mp4")))
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
