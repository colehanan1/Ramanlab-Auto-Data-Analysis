"""Review set for agreeing on what a tuck is, before the detector is frozen.

Three groups as the detector calls them: clear tucks, things that are NOT tucks but could
look like one (glitches, slow drifts, PER returns, toward-anchor extensions), and
questionable ones (label/model disagreements, near misses found only with looser
thresholds, shallow tucks, tucks from an already-tucked position).
"""
from __future__ import annotations

import html
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from per_analysis.config import RAW_ROOTS

#: The raw-data root; clips are never written under it or under ``RAW_ROOTS``.
DATA_ROOT = Path("/home/ramanlab/Documents/cole/Data")

_CORE = re.compile(r"^((?:testing|pretest|training)_\d+)")

REASON_TEXT = {"glitch": "drop too brief (tracking glitch)",
               "slow_drift": "PER value sank below rest slowly, no fast step",
               "per_return": "PER value falling back at the end of an extension",
               "toward_anchor_extension": "PER value drops while eye→tip distance grows (extension toward the tube)"}


def _core(label) -> str | float:
    m = _CORE.match(str(label))
    return m.group(1) if m else np.nan


def join_labels(trials: pd.DataFrame, labels: pd.DataFrame, col: str) -> pd.DataFrame:
    """Left-join ``labels[col]`` on (dataset, fly, fly_number, trial core). A trial whose
    label has no ``testing_N``-style core never matches anything."""
    def keyed(df):
        return df.assign(_core=df["trial_label"].map(_core),
                         _n=df["fly_number"].astype(str).str.replace(r"\.0$", "", regex=True))
    t, lab = keyed(trials), keyed(labels)
    lab = lab.dropna(subset=["_core"]).drop_duplicates(["dataset", "fly", "_n", "_core"], keep="last")
    out = t.merge(lab[["dataset", "fly", "_n", "_core", col]], on=["dataset", "fly", "_n", "_core"], how="left")
    out.loc[out["_core"].isna(), col] = np.nan
    return out.drop(columns=["_core", "_n"])


def _cap_per_fly(df: pd.DataFrame, cap: int, rng) -> pd.DataFrame:
    df = df.sample(frac=1, random_state=rng)
    return df[df.groupby("fly_id").cumcount() < cap]


def pick_review_set(events: pd.DataFrame, n_per_group: int = 15, seed: int = 0,
                    depth_eu: float = 0.10) -> pd.DataFrame:
    """One row per trial: ``group`` (clear / not_tuck / questionable), ``my_call``, ``reason``."""
    rng = np.random.RandomState(seed)
    ev = events.copy()
    strict_tuck = ev[(ev["kind"] == "tuck") & ev["strict"].astype(bool)]
    has_tuck = set(strict_tuck["trial_key"])
    user = ev.get("user_score", pd.Series(np.nan, index=ev.index))
    model = ev.get("model_score", pd.Series(np.nan, index=ev.index))
    picked: list[pd.DataFrame] = []
    taken: set = set()

    def take(df, group, call, reason, n):
        df = df[~df["trial_key"].isin(taken)].drop_duplicates("trial_key")
        df = df.head(max(0, n))
        if len(df):
            taken.update(df["trial_key"])
            picked.append(df.assign(group=group, my_call=call,
                                    reason=reason(df) if callable(reason) else reason))
        return len(df)

    def best_near_miss(keys) -> pd.DataFrame:
        """One focal row per trial: its largest loose-only tuck if any, else its 'none' row."""
        sub = ev[ev["trial_key"].isin(keys)]
        sub = sub.assign(_o=np.where((sub["kind"] == "tuck") & ~sub["strict"].astype(bool), 0,
                                     np.where(sub["kind"] == "none", 1, 2)))
        sub = sub.sort_values(["_o", "depth_eu"], ascending=[True, False])
        return sub.drop_duplicates("trial_key").drop(columns="_o")

    def in_odor(df) -> pd.Series:
        if "odor_on_s" not in df:
            return pd.Series(False, index=df.index)
        return (df["onset_s"] >= df["odor_on_s"]) & (df["onset_s"] < df["odor_off_s"] + 2)

    # questionable: a few disagreements, then near misses, then shallow / already-tucked tucks
    no_tuck = ~ev["trial_key"].isin(has_tuck)
    n_dis = max(1, n_per_group * 4 // 15)
    left = n_per_group
    u_keys = ev.loc[no_tuck & (user == -1), "trial_key"].unique()
    left -= take(_cap_per_fly(best_near_miss(u_keys), 1, rng), "questionable", "no tuck",
                 "you scored this -1; detector found no tuck (shown: its best near miss, else odor onset)",
                 min(left, n_dis))
    left -= take(strict_tuck[user.loc[strict_tuck.index] == 0], "questionable", "tuck",
                 "detector tuck; you scored 0", min(left, max(1, n_dis // 2)))
    m_keys = ev.loc[no_tuck & (model == -1), "trial_key"].unique()
    left -= take(_cap_per_fly(best_near_miss(m_keys), 1, rng), "questionable", "no tuck",
                 "model scored -1; detector found no tuck (shown: its best near miss, else odor onset)",
                 min(left, max(1, n_dis // 2)))
    near = ev[(ev["kind"] == "tuck") & ~ev["strict"].astype(bool) & no_tuck]
    left -= take(_cap_per_fly(near.sort_values("depth_eu", ascending=False), 1, rng), "questionable",
                 "no tuck (near miss)",
                 lambda d: [f"small drop below rest {x:.2f} eu: below threshold" for x in d["depth_eu"]],
                 min(left, max(1, n_per_group // 3)))
    shallow = strict_tuck[(strict_tuck["depth_eu"] < 1.5 * depth_eu) | ~strict_tuck["at_rest_before"].astype(bool)]
    take(_cap_per_fly(shallow, 2, rng), "questionable", "tuck",
         lambda d: [("shallow " if x < 1.5 * depth_eu else "") + f"tuck {x:.2f} eu"
                    + ("" if r else ", started already tucked") for x, r in zip(d["depth_eu"], d["at_rest_before"])],
         left)

    clear = strict_tuck[(strict_tuck["depth_eu"] >= 2 * depth_eu) & strict_tuck["at_rest_before"].astype(bool)]
    clear = _cap_per_fly(clear, 2, rng)
    why = lambda d: [f"fast drop below rest {x:.2f} eu at {t:.1f} s" for x, t in zip(d["depth_eu"], d["onset_s"])]
    got = take(clear[in_odor(clear)], "clear", "tuck", why, (n_per_group + 1) // 2)
    take(clear, "clear", "tuck", why, n_per_group - got)

    rej = _cap_per_fly(ev[(ev["kind"] == "rejected") & no_tuck], 2, rng)
    light = rej["trial_label"].astype(str).str.contains("lightonly")
    rej = pd.concat([rej[~light], rej[light].head(3)])
    rej = rej.assign(_r=rej.groupby("reject_reason").cumcount()).sort_values(["_r", "reject_reason"]).drop(columns="_r")
    take(rej, "not_tuck", "no tuck", lambda d: [REASON_TEXT.get(r, r) for r in d["reject_reason"]], n_per_group)

    if not picked:
        return pd.DataFrame(columns=[*events.columns, "group", "my_call", "reason"])
    return pd.concat(picked, ignore_index=True)


CLEAR_REASON = {"after_PER": "right after a PER", "unstable_before": "trace unsteady just before",
                "not_flat_before": "trace not flat in the 5 s before", "slow": "slow sag, no fast step",
                "short": "too brief", "small": "too small and short", "dist_rises": "distance grows (extension)",
                "starts_at_0": "already low at trial start"}


def pick_round2(ev: pd.DataFrame, exclude: set, n_tuck: int = 30, n_reject: int = 10, per_fly: int = 2,
                seed: int = 2, big_eu: float = 0.25) -> pd.DataFrame:
    """Round 2: ``n_tuck`` clear tucks and ``n_reject`` big drops the clear-tuck rule rejected,
    one per trial, none from ``exclude`` (already reviewed), at most ``per_fly`` per fly per group."""
    rng = np.random.RandomState(seed)
    ev = ev[~ev["trial_key"].isin(exclude)]
    t = _cap_per_fly(ev[ev["tuck"]].sort_values("depth_eu", ascending=False).drop_duplicates("trial_key"),
                     per_fly, rng).head(n_tuck)
    r = ev[~ev["tuck"] & (ev["depth_eu"] >= big_eu) & ~ev["trial_key"].isin(t["trial_key"])]
    r = _cap_per_fly(r.drop_duplicates("trial_key"), per_fly, rng).head(n_reject)
    why = lambda d: [f"clear tuck {x:.2f} eu deep, {s:.1f} s long" for x, s in zip(d["depth_eu"], d["duration_s"])]
    rej = lambda d: ["big drop rejected: " + "; ".join(CLEAR_REASON.get(w, w) for w in rr.split(","))
                     for rr in d["reject_reason"]]
    out = pd.concat([t.assign(group="clear", my_call="tuck", reason=why(t)),
                     r.assign(group="not_tuck", my_call="no tuck", reason=rej(r))], ignore_index=True)
    return out.sample(frac=1, random_state=rng).reset_index(drop=True)


def clip_window(onset_s: float, duration_s: float, trial_end_s: float, pre: float = 5.0, post: float = 8.0,
                min_len: float = 20.0, max_len: float = 75.0) -> tuple[float, float]:
    """Seconds of the trial to show for one event: ``pre`` before it, through its whole duration
    and ``post`` after it ends; at least ``min_len`` (slid back from the trial end if needed),
    at most ``max_len``."""
    dur = duration_s if np.isfinite(duration_s) else 0.0
    start = max(0.0, onset_s - pre)
    end = min(trial_end_s, max(onset_s + dur + post, start + min_len), start + max_len)
    start = max(0.0, min(start, end - min_len))
    return float(start), float(end)


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else (int(v) if float(v).is_integer() and abs(v) < 1e6 else float(v))
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v if isinstance(v, (int, str, bool, list)) else str(v)


_ITEM_FIELDS = ["item", "group", "my_call", "reason", "user_score", "model_score", "dataset", "batch", "fly_number",
                "trial_label", "onset_s", "duration_s", "trace_png", "clip_mp4", "clip_start_s", "clip_end_s",
                "user_verdict", "user_comment"]


def write_review(items: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    """``tuck_review.csv`` (``user_verdict`` / ``user_comment`` to fill; verdicts already in an
    existing CSV are kept, matched on trial and event time) and ``tuck_review.html``, the
    marking page (one item at a time; saves through ``review_server``)."""
    import json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    it = items.sample(frac=1, random_state=1).reset_index(drop=True)
    it.insert(0, "item", np.arange(1, len(it) + 1))
    it["user_verdict"], it["user_comment"] = pd.Series([None] * len(it), dtype=object), pd.Series([None] * len(it), dtype=object)
    if "user_score" not in it:
        it["user_score"] = np.nan
    csv = out_dir / "tuck_review.csv"
    if csv.exists() and "trial_key" in it:
        old = pd.read_csv(csv)
        if {"trial_key", "onset_s", "user_verdict"} <= set(old.columns):
            old = old[old["user_verdict"].notna() | old["user_comment"].notna()]
            keep = {(k, round(float(o), 2)): (v, c) for k, o, v, c in
                    zip(old["trial_key"], old["onset_s"], old["user_verdict"], old["user_comment"])}
            for i, (k, o) in enumerate(zip(it["trial_key"], it["onset_s"])):
                if (k, round(float(o), 2)) in keep:
                    v, c = keep[(k, round(float(o), 2))]
                    it.at[i, "user_verdict"] = None if pd.isna(v) else v
                    it.at[i, "user_comment"] = None if pd.isna(c) else c
    first = ["item", "group", "my_call", "reason", "user_score", "user_verdict", "user_comment"]
    rest = [c for c in ["model_score", "dataset", "batch", "fly_number", "trial_label", "onset_s", "duration_s",
                        "depth_eu", "kind", "reject_reason", "trial_key", "clip_start_s", "clip_end_s",
                        "trace_png", "clip_mp4"] if c in it]
    it[first + rest].to_csv(csv, index=False)

    data = []
    for r in it.to_dict("records"):
        d = {k: _jsonable(r.get(k)) for k in _ITEM_FIELDS}
        lay = r.get("layout")
        d["layout"] = json.loads(lay) if isinstance(lay, str) else None
        data.append(d)
    tpl = (Path(__file__).with_name("review_gui.html")).read_text()
    page = out_dir / "tuck_review.html"
    page.write_text(tpl.replace("/*ITEMS*/", json.dumps(data).replace("</", "<\\/")))
    return page, csv


# ── building the event table and rendering items (real data; exercised by the CLI) ──────────

def build_events(index: pd.DataFrame, params, eye_table: pd.DataFrame, loose: float = 0.5) -> pd.DataFrame:
    """Strict events of every trial, loose-only tucks (thresholds x ``loose``) as near misses
    (strict=False), and one ``kind == 'none'`` row for each trial without a strict tuck."""
    from dataclasses import replace
    from per_analysis import tuck_data as td
    from per_analysis.tucks import detect_events
    lp = replace(params, drop_eu=params.drop_eu * loose, depth_eu=params.depth_eu * loose)
    out = []
    for row in index.itertuples():
        if row.distances_path is None:
            continue
        d = td.read_signals(row.distances_path)
        fwd, dist = td.per_signal(d), d["distance_0_1"].to_numpy(float)
        on = row.odor_on_s if np.isfinite(row.odor_on_s) else (row.light_on_s if np.isfinite(row.light_on_s) else 30.0)
        eye = td.eye_scale(eye_table, row.dataset, row.batch, row.fly_number)
        keys = dict(fly_id=row.fly_id, dataset=row.dataset, batch=row.batch, fly=row.batch,
                    fly_number=row.fly_number, trial_label=row.trial_label, phase=row.phase,
                    trial_num=row.trial_num, odor=row.odor, fps=row.fps, odor_on_s=row.odor_on_s,
                    odor_off_s=row.odor_off_s, light_on_s=row.light_on_s, eye_px=eye,
                    distances_path=str(row.distances_path),
                    trial_key=f"{row.fly_id}/{row.phase}_{row.trial_num}")
        rw = (on - 10.0, on)
        s = detect_events(fwd, row.fps, rw, params, eye, dist_px=dist).assign(strict=True)
        lo = detect_events(fwd, row.fps, rw, lp, eye, dist_px=dist)
        lo = lo[lo["kind"] == "tuck"]
        st = s.loc[s["kind"] == "tuck", "onset_s"].to_numpy()
        lo = lo[[not np.any(np.abs(st - t) < 0.5) for t in lo["onset_s"]]].assign(strict=False)
        ev = pd.concat([s, lo], ignore_index=True)
        if not (s["kind"] == "tuck").any():
            ev = pd.concat([ev, pd.DataFrame([dict(kind="none", onset_s=on, depth_eu=0.0, depth_px=0.0,
                                                   at_rest_before=True, reject_reason="", strict=True,
                                                   rest_px=np.nan, half_recovery_s=np.nan)])], ignore_index=True)
        out.append(ev.assign(**keys))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _video_for(dataset: str, batch: str, phase: str, num: int) -> Path | None:
    from per_analysis.config import RAW_ROOTS
    for r in RAW_ROOTS:
        hits = sorted((Path(r) / dataset / batch).glob(f"output_*_{phase}_{num}_*.mp4"))
        if hits:
            return hits[0]
    return None


def video_fps(path: Path) -> float:
    """Frame rate of the first video stream: ``avg_frame_rate``, or ``r_frame_rate`` when the
    average is ``0/0``; 40.0 when ffprobe fails. (The mp4s run at ~39.82 fps while trace times
    count frames at 40 fps, so a clip seeks by frame number / this rate.)"""
    def frac(txt: str) -> float:
        num, _, den = txt.strip().partition("/")
        try:
            return float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            return 0.0
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=avg_frame_rate,r_frame_rate", "-of", "default=nw=1:nk=1", str(path)],
                           capture_output=True, text=True, timeout=30)
        vals = [frac(x) for x in r.stdout.split()]
    except (OSError, subprocess.SubprocessError):
        return 40.0
    for v in vals:                      # avg first, then r_frame_rate
        if v > 0:
            return v
    return 40.0


def fly_box(points_xy: np.ndarray, *, margin_px: float = 40.0, min_box: int = 260,
            frame_wh: tuple[int, int] = (1080, 1080)) -> tuple[int, int, int]:
    """``(x0, y0, side)``: a square around the finite points' bounding box (side = longest edge +
    2 margins, at least ``min_box``, at most the smaller frame side), centred on the box centre and
    shifted to lie inside the frame."""
    pts = np.asarray(points_xy, float).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        raise ValueError("fly_box: no finite point")
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    side = int(min(max(np.ceil((hi - lo).max() + 2 * margin_px), min_box), min(frame_wh)))
    cx, cy = (lo + hi) / 2
    x0 = int(np.clip(round(cx - side / 2), 0, frame_wh[0] - side))
    y0 = int(np.clip(round(cy - side / 2), 0, frame_wh[1] - side))
    return x0, y0, side


def fly_clip(video: Path, out: Path, *, start_s: float, dur_s: float, box: tuple[int, int, int],
             scale: int = 520, mark: tuple[float, float] | None = None,
             forbidden_roots: Sequence[Path] = (*RAW_ROOTS, DATA_ROOT)) -> bool:
    """Cut ``dur_s`` seconds from ``start_s`` of ``video``, cropped to ``box = (x0, y0, side)`` and
    scaled to ``scale`` px; ``mark`` = (t0, t1) seconds into the clip draws a red frame. Raises
    ``ValueError`` before running anything when ``out`` lies under a forbidden root. Returns whether
    ``out`` exists."""
    out = Path(out)
    resolved = out.resolve()
    for root in forbidden_roots:
        if resolved == Path(root).resolve() or Path(root).resolve() in resolved.parents:
            raise ValueError(f"refusing to write a clip under {root}: {out}")
    x0, y0, side = box
    vf = f"crop={side}:{side}:{x0}:{y0},scale={scale}:{scale}"
    if mark is not None:
        vf += f",drawbox=x=0:y=0:w=iw:h=ih:color=red:t=10:enable='between(t,{mark[0]:.2f},{mark[1]:.2f})'"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start_s:.3f}",
                    "-i", str(video), "-t", f"{dur_s:.3f}", "-vf", vf, "-an", "-c:v", "libx264", "-crf", "23",
                    "-pix_fmt", "yuv420p", str(out)], check=False)
    return out.exists()


def render_item(row, out_dir: Path, params, pre: float = 5.0, post: float = 8.0) -> dict:
    """Trace PNG (full trial + a zoom on the clip window) and a clip cropped to the fly that
    covers the whole event (``clip_window``). Returns paths, the clip window and the plot layout
    (per column: axes x0, x1, y0, y1 in figure fractions and its time limits) for the playhead."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_analysis import tuck_data as td
    from per_analysis.tucks import _smooth, trial_rest

    out_dir = Path(out_dir)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", row.trial_key)
    d = td.read_signals(row.distances_path)
    fwd, dist = td.per_signal(d), d["distance_0_1"].to_numpy(float)
    fps, t = row.fps, np.arange(len(fwd)) / row.fps
    on = row.odor_on_s if np.isfinite(row.odor_on_s) else (row.light_on_s if np.isfinite(row.light_on_s) else 30.0)
    rw = (on - 10.0, on)
    fr, dr = (float(getattr(row, k, np.nan)) for k in ("rest_per", "rest_dist"))
    if not np.isfinite(fr):
        fr = trial_rest(fwd, fps, rw, params, row.eye_px)
    if not np.isfinite(dr):
        dr = trial_rest(dist, fps, rw, params, row.eye_px)
    dur = getattr(row, "duration_s", np.nan)
    dur = float(dur) if dur is not None and np.isfinite(dur) else np.nan
    c0, c1 = clip_window(row.onset_s, dur, len(fwd) / fps, pre=pre, post=post)
    fig, axes = plt.subplots(2, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.6, 1]), sharey="row")
    for col, (a, b) in enumerate([(0, t[-1]), (c0, c1)]):
        for ax, y, rest, c, lab in ((axes[0, col], fwd, fr, "#2a78d6", "PER value (dist × angle)"),
                                    (axes[1, col], dist, dr, "#777777", "eye→tip distance (px)")):
            m = (t >= a) & (t <= b)
            ax.plot(t[m], _smooth(y, params.smooth_frames)[m], color=c, lw=1.2)
            ax.axhline(rest, ls="--", color="k", lw=0.8)
            if np.isfinite(row.odor_on_s):
                ax.axvspan(row.odor_on_s, row.odor_off_s, color="#dddddd", zorder=0)
            elif np.isfinite(row.light_on_s):
                ax.axvspan(row.light_on_s, row.light_on_s + 10, color="#f6d5d5", zorder=0)
            if np.isfinite(dur) and dur > 0:
                ax.axvspan(row.onset_s, row.onset_s + dur, color="#d62728", alpha=0.13, zorder=0.5)
            ax.axvline(row.onset_s, color="#d62728", lw=1.2)
            ax.set_xlim(a, b)
            if col == 0:
                ax.set_ylabel(lab)
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 1].set_xlabel("time (s), zoom")
    dtxt = f", lasting {dur:.1f} s" if np.isfinite(dur) else ""
    fig.suptitle(f"{row.odor} · event {row.onset_s:.2f} s{dtxt}", fontsize=11)
    fig.tight_layout()
    layout = []
    for col, (a, b) in enumerate([(0, float(t[-1])), (c0, c1)]):
        top, bot = axes[0, col].get_position(), axes[1, col].get_position()
        layout.append([round(top.x0, 5), round(top.x1, 5), round(bot.y0, 5), round(top.y1, 5), a, b])
    png = out_dir / "items" / f"{stem}.png"
    fig.savefig(png, dpi=90)
    plt.close(fig)

    clip = out_dir / "items" / f"{stem}.mp4"
    vid = _video_for(row.dataset, row.batch, row.phase, int(row.trial_num))
    if vid is not None and not clip.exists():
        i0, i1 = int(c0 * fps), int(c1 * fps)
        seg = d.iloc[max(0, i0):i1]
        ex = np.nanmedian(np.r_[seg["eye_live_x"].fillna(seg["x_class0"]), seg["x_class1"]])
        ey = np.nanmedian(np.r_[seg["eye_live_y"].fillna(seg["y_class0"]), seg["y_class1"]])
        box, ev = 260, row.onset_s - c0
        x0, y0 = int(max(0, ex - box / 2)), int(max(0, ey - box / 2))
        fly_clip(vid, clip, start_s=c0, dur_s=c1 - c0, box=(x0, y0, box), mark=(ev - 0.05, ev + 0.25))
    return dict(trace_png=f"items/{png.name}", clip_mp4=f"items/{clip.name}" if clip.exists() else "",
                clip_start_s=c0, clip_end_s=c1, layout=json.dumps(layout))


def build_clear_events(index: pd.DataFrame, eye_table: pd.DataFrame, p=None) -> pd.DataFrame:
    """``detect_clear_tucks`` on every trial of ``index``, with the trial's keys and rests."""
    from per_analysis import tuck_data as td
    from per_analysis.tucks import ClearParams, detect_clear_tucks
    p = p or ClearParams()
    out = []
    for row in index.itertuples():
        if row.distances_path is None:
            continue
        d = td.read_signals(row.distances_path)
        on = row.odor_on_s if np.isfinite(row.odor_on_s) else (row.light_on_s if np.isfinite(row.light_on_s) else 30.0)
        eye = td.eye_scale(eye_table, row.dataset, row.batch, row.fly_number)
        ev = detect_clear_tucks(td.per_signal(d), d["distance_0_1"].to_numpy(float), row.fps, on, eye, p)
        if not len(ev):
            continue
        out.append(ev.assign(rest_per=ev.attrs["rest"], rest_dist=ev.attrs["dist_rest"], fly_id=row.fly_id,
                             dataset=row.dataset, batch=row.batch, fly=row.batch, fly_number=row.fly_number,
                             trial_label=row.trial_label, phase=row.phase, trial_num=row.trial_num, odor=row.odor,
                             fps=row.fps, odor_on_s=row.odor_on_s, odor_off_s=row.odor_off_s,
                             light_on_s=row.light_on_s, eye_px=eye, distances_path=str(row.distances_path),
                             kind=np.where(ev["tuck"], "tuck", "rejected"),
                             trial_key=f"{row.fly_id}/{row.phase}_{row.trial_num}"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
