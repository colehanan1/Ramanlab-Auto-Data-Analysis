"""P exemplar gallery: short clips cut from the raw videos, a trace strip under each, and an index.html.

Time mapping: the traces are sample-indexed with the odor onset at ``round(odor_on_s * fps)`` mapped to
trace index ``cd.ONSET_FRAME``, so trace index ``i`` is raw frame ``round(odor_on_s*fps) - ONSET_FRAME + i``.
The mp4 containers run at ~39.05-39.82 fps while trace times count frames at 40 fps, so a clip seeks by
frame number / container rate, never by trace seconds (that would drift ~0.5 s by mid-trial).

The gallery only reads videos; clips and strips are written under the gallery folder, and any folder under
a raw-data root is refused before anything is created. Finished exemplars are reused: each file is written
as ``*.part.*`` and renamed atomically, and the JSON sidecar is written last, so a stopped run continues
where it stopped. Only stable motifs get clips; unstable ones are listed at the end.

The trial key appears only in the HTML captions as a lookup aid (like the tuck-review GUI). Nothing is
burned into a clip or a strip (``fly_clip`` draws only the red run border and ``trace_strip`` never
receives the trial row). Any later presentation montage follows the montage text rules (no fly, batch or
trial names; genotype only).
"""
from __future__ import annotations

import html
import json
import os
import subprocess
from pathlib import Path
from typing import Callable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import config  # noqa: E402
from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import fig_style  # noqa: E402
from per_analysis import motifs  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from per_analysis import tuck_review as tr  # noqa: E402

N_EXEMPLARS = 6
CLIP_HALF_FRAMES = int(round(motifs.EXEMPLAR_EDGE_S * 40))   # 60

EXEMPLAR_COLUMNS = ["motif", "rank", "status", "trial_key", "fly_id", "cohort", "odor", "run_start_s",
                    "run_stop_s", "clip", "strip", "video", "video_fps", "start_s", "dur_s"]


def trace_to_frame(i, odor_on_s: float, fps: float = cd.FPS):
    """Raw video / parquet frame under trace index ``i`` (int or array)."""
    return int(round(odor_on_s * fps)) - cd.ONSET_FRAME + i


def trace_to_video_s(i, odor_on_s: float, video_fps: float, fps: float = cd.FPS):
    """Container seconds of trace index ``i``: frame number over the container's own rate."""
    return trace_to_frame(i, odor_on_s, fps) / video_fps


def video_size(path: Path) -> tuple[int, int]:
    """ffprobe width and height of the first video stream; (1080, 1080) on failure."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
                           capture_output=True, text=True, timeout=30)
        w, h = r.stdout.strip().split("x")
        return int(w), int(h)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 1080, 1080


def _path_ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v)) and v is not pd.NA \
        and str(v) not in ("", "nan", "<NA>", "None")


def crop_points(row: pd.Series, f0: int, f1: int) -> np.ndarray:
    """(n, 2) finite pixel points (eye, proboscis tip, abdomen, abdomen tip) for raw frames [f0, f1)."""
    pts: list[np.ndarray] = []
    dp = row.get("distances_path") if hasattr(row, "get") else None
    if _path_ok(dp) and Path(str(dp)).exists():
        d = td.read_signals(dp).iloc[f0:f1]
        ex = d["eye_live_x"].fillna(d["x_class0"]).to_numpy(float)
        ey = d["eye_live_y"].fillna(d["y_class0"]).to_numpy(float)
        pts.append(np.column_stack([ex, ey]))
        pts.append(np.column_stack([d["x_class1"].to_numpy(float), d["y_class1"].to_numpy(float)]))
    gp = row.get("geometry_path") if hasattr(row, "get") else None
    if _path_ok(gp) and Path(str(gp)).exists():
        g = pd.read_parquet(gp)
        g = g[(g["frame"] >= f0) & (g["frame"] < f1)]
        for cx, cy in (("abdomen_x", "abdomen_y"), ("tip_x", "tip_y")):
            if cx in g and cy in g:
                pts.append(np.column_stack([g[cx].to_numpy(float), g[cy].to_numpy(float)]))
    if not pts:
        return np.empty((0, 2))
    a = np.vstack(pts)
    return a[np.isfinite(a).all(axis=1)]


def trace_strip(sig_row: Mapping[str, np.ndarray], i0: int, i1: int, run: tuple[int, int], out: Path) -> Path:
    """5 x 2 in PNG: PER over abdomen bend, shared time axis, the run shaded."""
    t = cd.T[i0:i1]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5, 2), sharex=True)
    for ax, key, col, lab in ((a1, "per_eu", fig_style.PER, "PER\n(eye widths)"),
                              (a2, "abd_bend_rel", fig_style.ABD, "abdomen bend\nfrom rest (deg)")):
        ax.plot(t, np.asarray(sig_row[key], float)[i0:i1], color=col, lw=1.2)
        ax.axvspan(cd.T[run[0]], cd.T[min(run[1], len(cd.T) - 1)], color="#e6e6e6", zorder=0)
        if t[0] <= 0 <= t[-1]:
            ax.axvline(0, color=fig_style.TEXT2, lw=0.8)
        ax.set_ylabel(lab, fontsize=9, color=col, rotation=0, ha="right", va="center")
        fig_style.style_axes(ax)
    a2.set_xlabel("time from odor onset (s)", fontsize=9)
    a2.set_xlim(t[0], t[-1])
    fig.tight_layout()
    return fig_style.save(fig, out)


def _jsonable(d: dict) -> dict:
    def conv(v):
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, np.ndarray):
            return [conv(x) for x in v.tolist()]
        if isinstance(v, (tuple, list)):
            return [conv(x) for x in v]
        if isinstance(v, Path):
            return str(v)
        return v
    return {k: conv(v) for k, v in d.items()}


def _result(status: str, cand: pd.Series, row: pd.Series, **kw) -> dict:
    d = dict(status=status, clip="", strip="", video="", video_fps=float("nan"), start_s=float("nan"),
             dur_s=float("nan"), box=None, trial_key=str(row.get("trial_key", "")), motif=int(cand["motif"]),
             start=int(cand["start"]), stop=int(cand["stop"]))
    d.update(kw)
    return _jsonable(d)


def build_exemplar(cand: pd.Series, row: pd.Series, sig_row: Mapping[str, np.ndarray], out_dir: Path, *,
                   video_for: Callable | None = None) -> dict:
    """Cut one exemplar clip + trace strip (or reuse a finished one). See the module docstring."""
    out_dir = Path(out_dir)
    stem = f"motif{int(cand['motif']):02d}_row{int(cand['trial_row'])}"
    clip, strip, side = out_dir / "clips" / f"{stem}.mp4", out_dir / "strips" / f"{stem}.png", \
        out_dir / "clips" / f"{stem}.json"
    if all(p.exists() and p.stat().st_size > 0 for p in (clip, strip, side)):
        try:
            prev = json.loads(side.read_text())
            if (prev.get("trial_key") == str(row.get("trial_key", "")) and prev.get("motif") == int(cand["motif"])
                    and prev.get("start") == int(cand["start"]) and prev.get("stop") == int(cand["stop"])):
                return prev
        except (OSError, ValueError):
            pass
    vf = video_for if video_for is not None else tr._video_for
    video = vf(row["dataset"], row["batch"], row["phase"], int(row["trial_num"]))
    if not video:
        return _result("no_video", cand, row)
    centre = int(cand["centre"])
    i0, i1 = centre - CLIP_HALF_FRAMES, centre + CLIP_HALF_FRAMES
    fps_v = tr.video_fps(video)
    on = float(row["odor_on_s"])
    start_s = float(trace_to_video_s(i0, on, fps_v))
    base = dict(video=str(video), video_fps=float(fps_v), start_s=start_s, dur_s=(i1 - i0) / fps_v)
    if start_s < 0 or i0 < 0 or i1 > len(cd.T):
        return _result("outside_video", cand, row, **base)
    f0 = int(trace_to_frame(i0, on))
    box = tr.fly_box(crop_points(row, f0, f0 + (i1 - i0)), frame_wh=video_size(video))
    mark = ((int(cand["start"]) - i0) / fps_v, (int(cand["stop"]) - i0) / fps_v)
    for d in ("clips", "strips"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    pclip, pstrip, pside = (out_dir / "clips" / f"{stem}.part.mp4", out_dir / "strips" / f"{stem}.part.png",
                            out_dir / "clips" / f"{stem}.part.json")
    try:
        ok = tr.fly_clip(video, pclip, start_s=start_s, dur_s=base["dur_s"], box=box, mark=mark)
        ok = ok and pclip.exists() and pclip.stat().st_size > 0
        if ok:
            trace_strip(sig_row, i0, i1, (int(cand["start"]), int(cand["stop"])), pstrip)
    except Exception:
        ok = False
    if not ok:
        for p in (pclip, pstrip):
            if p.exists():
                p.unlink()
        return _result("clip_failed", cand, row, box=list(box), **base)
    os.replace(pclip, clip)
    os.replace(pstrip, strip)
    res = _result("ok", cand, row, clip=str(clip), strip=str(strip), box=list(box), **base)
    pside.write_text(json.dumps(res))
    os.replace(pside, side)
    return res


def _rel(p, out_dir: Path) -> str:
    p = Path(str(p))
    return os.path.relpath(p, out_dir) if p.is_absolute() else str(p)


def _section(m, name, family, jac, found, n, items, out_dir) -> str:
    try:
        col = motifs.family_color(int(family))
    except IndexError:
        col = fig_style.TEXT2
    h = [f'<section><h2><span class="sw" style="background:{col}"></span>{m} · {html.escape(str(name))}</h2>',
         f'<p>stable, median Jaccard {jac:.2f} · {found} of {n} exemplars found</p><div class="grid">']
    for e in items:
        cap = html.escape(f"{e['cohort']} · {e['odor']} · run {e['run_start_s']:.1f} to {e['run_stop_s']:.1f} s "
                          f"from odor onset · {e['trial_key']}")
        h.append(f'<figure><video controls loop muted src="{html.escape(_rel(e["clip"], out_dir))}"></video>'
                 f'<img src="{html.escape(_rel(e["strip"], out_dir))}" alt="trace strip">'
                 f'<figcaption>{cap}</figcaption></figure>')
    h.append("</div></section>")
    return "\n".join(h)


def build_gallery(cands: Mapping[int, pd.DataFrame], trials: pd.DataFrame, sig: Mapping[str, np.ndarray],
                  motifs_tbl: pd.DataFrame, out_dir: Path, *, n: int = N_EXEMPLARS,
                  video_for: Callable | None = None, forbidden_roots: Sequence[Path] | None = None) -> pd.DataFrame:
    """Cut up to ``n`` exemplars per stable motif, write ``index.html``, return the exemplar table."""
    out_dir = Path(out_dir)
    roots = (*config.RAW_ROOTS, tr.DATA_ROOT) if forbidden_roots is None else tuple(forbidden_roots)
    res = out_dir.resolve()
    for r in roots:
        rr = Path(r).resolve()
        if res == rr or rr in res.parents:
            raise ValueError(f"refusing to build the gallery under {r}: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs: list[dict] = []
    sections: list[str] = []
    unstable: list[str] = []
    for _, mrow in motifs_tbl.sort_values("motif").iterrows():
        m, name, jac = int(mrow["motif"]), mrow["name"], float(mrow["median_jaccard"])
        if not bool(mrow["stable"]):
            unstable.append(f"<li>{m} · {html.escape(str(name))} (median Jaccard {jac:.2f})</li>")
            continue
        c = cands.get(m)
        mine: list[dict] = []
        n_ok = 0
        if c is not None:
            for _, cand in c.iterrows():
                if n_ok >= n:
                    break
                tr_row = int(cand["trial_row"])
                row = trials.iloc[tr_row]
                sig_row = {k: np.asarray(v[tr_row]) for k, v in sig.items()}
                r = build_exemplar(cand, row, sig_row, out_dir, video_for=video_for)
                ok = r["status"] == "ok"
                n_ok += ok
                rec = dict(motif=m, rank=float(n_ok) if ok else np.nan, status=r["status"],
                           trial_key=row.get("trial_key", ""), fly_id=row.get("fly_id", ""),
                           cohort=row.get("cohort", ""), odor=row.get("odor", ""),
                           run_start_s=(int(cand["start"]) - cd.ONSET_FRAME) / cd.FPS,
                           run_stop_s=(int(cand["stop"]) - cd.ONSET_FRAME) / cd.FPS,
                           clip=r["clip"], strip=r["strip"], video=r["video"], video_fps=r["video_fps"],
                           start_s=r["start_s"], dur_s=r["dur_s"])
                recs.append(rec)
                if ok:
                    mine.append(rec)
        sections.append(_section(m, name, mrow["family"], jac, n_ok, n, mine, out_dir))
    body = "\n".join(sections)
    if unstable:
        body += f"\n<section><h2>unstable: no exemplars cut</h2><ul>{''.join(unstable)}</ul></section>"
    page = ("<!doctype html><html><head><meta charset=\"utf-8\"><title>P motif exemplars</title><style>"
            "body{font-family:sans-serif;margin:1.5em;color:#222}.grid{display:flex;flex-wrap:wrap;gap:12px}"
            "figure{margin:0;width:300px}video,img{width:300px;display:block}figcaption{font-size:12px}"
            ".sw{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:middle}"
            "</style></head><body><h1>Movement-motif exemplars</h1>" + body + "</body></html>")
    (out_dir / "index.html").write_text(page)
    return pd.DataFrame(recs, columns=EXEMPLAR_COLUMNS)
