#!/usr/bin/env python3
"""PER vs abdomen movement phase, with abdomen movement = up OR down from rest until back at rest
(user rule 2026-12-09; ``abdomen_coupling.movement_spans``). Hand-run.

    PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_phase.py build [--workers 8]
    PYTHONPATH=src <yolo-env python> scripts/analysis/per_abdomen_phase.py analyze

Trials: Part C's set -- the starved Training + Control testing trials of the ``PER_COHORT`` cohort
(default IAA-Odor10sP, unflagged; ``PER_COHORT=3oct-july``: the 3Oct-24-0.1 roster), Pair First/Second
testing and the four Sensitivity cohorts' pre-test + testing (unflagged, day-window flies).
Light-only trials dropped. PER = production tracking (main YOLO model) only.

Output: <cohort results root>/G_abdomen_phase/ (default Results/PER-Retractions/G_abdomen_phase/)
"""
from __future__ import annotations

import argparse
import json
import zlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from per_analysis import abdomen_coupling as ac  # noqa: E402
from per_analysis import abdomen_phase as ap  # noqa: E402
from per_analysis import activity as act  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from per_analysis.cohort import COHORT  # noqa: E402

OUT = td.RESULTS_ROOT / "G_abdomen_phase"
DATA = td.RESULTS_ROOT / "_data"
ODOR10SP = COHORT.datasets                    # the starved Training + Control pair (name kept from Odor10sP)
TRAINED_GRP, CONTROL_GRP = f"{COHORT.label} Trained", f"{COHORT.label} Control"
STARVED_SET = f"{COHORT.label} (trained + control)"
PAIR = ["IAA-PairFirst-Control-1-1", "IAA-PairSecond-Control-1-1"]
SENS = ["IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1", "3Oct-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"]
E_UNSTARVED = PAIR + ["Hex-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"]   # Part E's unstarved set
N_SHIFT = 100
COUPLED = ("starts together", "inside: abdomen moving")
TRIG = (30, 50)                     # samples before / after onset at XC_HZ
XC_HZ = 10.0
XC_LAG_S = 5.0
PREDICTIONS = Path("/home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys/model_predictions.csv")
HUMAN = Path("/home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys/blinded_video_scores.csv")
SCORE_KEY = ["dataset", "fly", "fly_number", "trial_label"]


def group_of(ds: str, cohort=COHORT) -> str:
    if ds in cohort.trainings:
        return f"{cohort.label} Trained"
    if ds in cohort.controls:
        return f"{cohort.label} Control"
    return "Sensitivity" if ds in SENS else "Pair"


PAIR_TERM = " + C(pair)" if COHORT.is_pooled else ""    # pooled cohort: source pair as a covariate


def _with_pair(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(pair=d["dataset"].map(COHORT.pair_of)) if COHORT.is_pooled else d


def merge_model_scores(prod: pd.DataFrame, extra: pd.DataFrame | None, datasets) -> pd.DataFrame:
    """Model scores, one row per trial: ``extra`` (the cohort's own predictions file) wins for its
    ``datasets``; every other trial -- and any of those datasets' trials ``extra`` lacks -- comes from
    the production file ``prod``."""
    cols = SCORE_KEY + ["score"]
    prod = prod[cols].copy()
    if extra is None or not len(extra):
        return prod.reset_index(drop=True)
    extra = extra.loc[extra["dataset"].isin(list(datasets)), cols].copy()
    key = lambda d: list(zip(*(d[c].astype(str) for c in SCORE_KEY)))  # noqa: E731
    have = set(key(extra))
    keep = prod[[k not in have for k in key(prod)]]
    return pd.concat([extra, keep], ignore_index=True)


# ---------------------------------------------------------------- per trial ----
def _bin(x: np.ndarray, k: int) -> np.ndarray:
    n = len(x) // k
    return np.nanmean(x[: n * k].reshape(n, k), axis=1) if n else np.array([])


def _frac_in(t, fin, spans, lo, hi):
    m = (t >= lo) & (t < hi) & fin
    if m.sum() < 0.5 * max(1, ((t >= lo) & (t < hi)).sum()) or not m.any():
        return np.nan
    inside = np.zeros(len(t), bool)
    for s0, s1 in spans:
        inside |= (t >= s0) & (t < s1)
    return float((inside & m).sum() / m.sum())


def one_trial(row: dict, params) -> dict:
    from per_analysis.tucks import _mode, detect_clear_tucks
    out = dict(trial=None, events=[], xc=None, xc_null=None)
    d = td.read_signals(row["distances_path"])
    dist = d["distance_0_1"].to_numpy(float)
    fps, on, off = float(row["fps"]), float(row["odor_on_s"]), float(row["odor_off_s"])
    eye = float(row["eye_px"])
    gdir = td.ABDOMEN_ROOT / row["dataset"] / row["batch"] / "geometry" / Path(row["distances_path"]).parent.name
    g = ac.match_geometry_fly((float(np.nanmedian(d["x_class0"])), float(np.nanmedian(d["y_class0"]))),
                              gdir, row["fly_number"])
    ab = ac.load_abdomen(g, fps=fps) if g is not None else None
    if ab is None or np.isfinite(ab["bend"]).mean() < 0.5:
        return out
    t, bend = ab["t"], ab["bend"]
    moves, rest_b, speed = ap.movement_table(t, bend)
    spans = list(zip(moves["start_s"], moves["end_s"]))
    T = float(len(dist) / fps)
    fin = np.isfinite(bend)

    def still(s, sp=speed):
        m = (t >= s - 0.25) & (t <= s + 0.25)
        v = sp[m]
        return bool(np.isfinite(v).any() and np.nanmean(v) < ap.STILL_DEG_S)

    # trial measures (pre-odor window cut at light on, if any light falls inside it)
    pre = act.pre_intervals(on, row.get("light_on_s", np.nan))
    pre_s = sum(b - a for a, b in pre)
    n_pre = sum(int(((moves["start_s"] >= a) & (moves["start_s"] < b)).sum()) for a, b in pre)
    pre_fin = sum(int(((t >= a) & (t < b) & fin).sum()) for a, b in pre) / max(1.0, pre_s * fps)
    frac_pre = np.nansum([_frac_in(t, fin, spans, a, b) * (b - a) for a, b in pre]) / pre_s if pre_s > 0 else np.nan
    trial = dict(trial_key=row["trial_key"], n_moves=len(moves),
                 move_per_min_pre=(60.0 * n_pre / pre_s) if pre_s > 0 and pre_fin >= 0.5 else np.nan,
                 frac_moving_pre=frac_pre if pre_fin >= 0.5 else np.nan,
                 frac_moving_odor=_frac_in(t, fin, spans, on, off),
                 move_start_odor=bool(((moves["start_s"] >= on) & (moves["start_s"] < off)).any()),
                 any_move_odor=bool(((moves["start_s"] < off) & (moves["end_s"] > on)).any()),
                 up_first_pct=float((moves["direction"] == "up").mean() * 100) if len(moves) else np.nan)

    # PER events: extensions (main-model distance) and clear tucks
    sm = ac._smooth(dist, fps)
    pre_d = sm[: int(on * fps)]
    rest = _mode(pre_d[np.isfinite(pre_d)]) if np.isfinite(pre_d).sum() > fps else np.nan
    ext = ap.extension_spans(dist, fps, rest, eye)
    tk = detect_clear_tucks(td.per_signal(d), dist, fps, on, eye, params)
    tk = tk[tk["tuck"]] if len(tk) else tk
    evs = [("extension", r.onset_s, r.end_s, r.peak_s, r.peak_eu) for r in ext.itertuples()]
    evs += [("tuck", float(r.onset_s), float(r.end_s), np.nan, np.nan) for r in tk.itertuples()]
    rng = np.random.default_rng(zlib.crc32(row["trial_key"].encode()))
    shifts = rng.uniform(5.0, max(5.5, T - 5.0), N_SHIFT)
    shifted = [ap.shift_moves(moves, s, T) for s in shifts] if len(evs) else []
    sp_t = lambda s, k: np.interp(s - k, t, speed, period=T)  # noqa: E731 - shifted speed lookup
    dev = bend - rest_b
    for kind, o, e, pk, peu in evs:
        cls = ap.classify_event(o, e, moves, still=still)
        # the movement this PER belongs to: nearest start for "together", else the one containing it
        mv = moves[(moves["start_s"] <= e + ap.TOL_S) & (moves["end_s"] >= o - ap.TOL_S)]
        direction = mv.iloc[int(np.argmin(np.abs(mv["start_s"] - o)))]["direction"] if len(mv) else "none"
        a0 = (t >= o - 1.0) & (t < o)
        a1 = (t >= o) & (t < o + 1.0)
        dbend = float(np.nanmean(dev[a1]) - np.nanmean(dev[a0])) if fin[a0].any() and fin[a1].any() else np.nan
        null = [ap.classify_event(o, e, m, still=lambda s, k=k: bool(np.nanmean(
            [sp_t(s + dd, k) for dd in (-0.25, 0.0, 0.25)]) < ap.STILL_DEG_S)) for m, k in zip(shifted, shifts)]
        w = "before odor" if o < on else ("during odor" if o < off else "after odor")
        out["events"].append(dict(trial_key=row["trial_key"], kind=kind, onset_s=o, end_s=e, peak_s=pk, peak_eu=peu,
                                  t_rel=o - on, window=w, cls=cls, direction=direction, dbend_1s=dbend,
                                  **{f"null_{c}": null.count(c) / len(null) for c in ap.CLASSES}))
    out["trial"] = trial

    # speed cross-correlation at 10 Hz: PER speed (eu/s) vs abdomen speed (deg/s), same frame clock
    k = max(1, int(round(fps / XC_HZ)))
    per_sp = np.abs(np.gradient(sm, 1.0 / fps)) / eye
    abd_sp = np.interp(np.arange(len(dist)) / fps, t, speed, left=np.nan, right=np.nan)
    a, b = _bin(per_sp, k), _bin(abd_sp, k)
    # signed abdomen bend from its local rest (deg) and proboscis distance from rest (eye widths), 10 Hz
    c_dev = _bin(np.interp(np.arange(len(dist)) / fps, t, dev, left=np.nan, right=np.nan), k)
    c_disp = _bin((sm - rest) / eye, k)
    out["series"] = tuple(np.asarray(x, np.float32) for x in (a, b, c_dev, c_disp))
    L = int(XC_LAG_S * XC_HZ)
    _, out["xc"] = ap.lagged_corr(a, b, L)
    nl = []
    for s in rng.integers(int(5 * XC_HZ), max(int(5 * XC_HZ) + 1, len(b) - int(5 * XC_HZ)), 5):
        nl.append(ap.lagged_corr(a, np.roll(b, int(s)), L)[1])
    out["xc_null"] = np.nanmean(nl, axis=0)
    # r at lag 0 again with the PER events cut out (+-1 s around each): the coupled ones
    # (starts together / inside a moving abdomen), and every PER event
    def _masked(which):
        am, bm = a.copy(), b.copy()
        for e in out["events"]:
            if which == "all" or e["cls"] in COUPLED:
                i0, i1 = int(np.floor((e["onset_s"] - 1.0) * XC_HZ)), int(np.ceil((e["end_s"] + 1.0) * XC_HZ))
                am[max(0, i0):i1] = np.nan
                bm[max(0, i0):i1] = np.nan
        return float(ap.lagged_corr(am, bm, 0)[1][0])
    def _odor_only():  # lag-0 r over the odor window alone
        keep = np.zeros(len(a), bool)
        keep[int(np.floor(on * XC_HZ)):int(np.ceil(off * XC_HZ))] = True
        return float(ap.lagged_corr(np.where(keep, a, np.nan), np.where(keep, b, np.nan), 0)[1][0])
    out["r0"] = dict(all=float(out["xc"][L]), no_coupled=_masked("coupled"), no_per=_masked("all"),
                     odor=_odor_only())
    # event-triggered PER speed and abdomen speed, -3..+5 s around each PER onset (10 Hz)
    for e in out["events"]:
        i = int(round(e["onset_s"] * XC_HZ))
        idx = np.arange(i - TRIG[0], i + TRIG[1] + 1)
        ok = (idx >= 0) & (idx < len(a))
        tp, tb, tv, td_ = (np.full(len(idx), np.nan) for _ in range(4))
        tp[ok], tb[ok], tv[ok], td_[ok] = a[idx[ok]], b[idx[ok]], c_dev[idx[ok]], c_disp[idx[ok]]
        e["_trig"] = (tp, tb, tv, td_)
    # abdomen movements with no PER event (extension or tuck) within 1 s of them: same triggered
    # speeds, aligned on the movement's start
    out["alone"] = []
    for m in moves.itertuples():
        if any(e["onset_s"] <= m.end_s + ap.TOL_S and e["end_s"] >= m.start_s - ap.TOL_S for e in out["events"]):
            continue
        i = int(round(m.start_s * XC_HZ))
        idx = np.arange(i - TRIG[0], i + TRIG[1] + 1)
        ok = (idx >= 0) & (idx < len(a))
        tp, tb = np.full(len(idx), np.nan), np.full(len(idx), np.nan)
        tp[ok], tb[ok] = a[idx[ok]], b[idx[ok]]
        w = "before odor" if m.start_s < on else ("during odor" if m.start_s < off else "after odor")
        out["alone"].append((tp, tb, m.direction, w))
    return out


def build_index() -> pd.DataFrame:
    from per_analysis.config import load_windows
    w = load_windows()[0]
    win = (w.start.strftime("%H:%M"), w.end.strftime("%H:%M"))
    own = td.trial_index(td.load_roster(ODOR10SP), phases=("testing",))
    own["odor"] = own["odor"].map(COHORT.canon_odor)      # 3Oct: bare names -> the Sensitivity panel's keys
    parts = [own]
    for ds, ph in ((PAIR, ("testing",)), (SENS, ("pretest", "testing"))):
        parts.append(td.trial_index(td.load_roster(ds, window=win, phases=ph), phases=ph))
    idx = pd.concat(parts, ignore_index=True)
    idx = idx[idx["distances_path"].notna() & np.isfinite(idx["odor_on_s"].astype(float))].reset_index(drop=True)
    idx["trial_key"] = idx["fly_id"] + "/" + idx["phase"] + "_" + idx["trial_num"].astype(str)
    idx["group"] = idx["dataset"].map(group_of)
    eyes = td.eye_scale_table()
    idx["eye_px"] = [td.eye_scale(eyes, d, b, f) for d, b, f in zip(idx["dataset"], idx["batch"], idx["fly_number"])]
    return idx


def cmd_build(a) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from per_analysis.tucks import ClearParams
    idx = build_index()
    print(f"[build] {len(idx)} trials, {idx['fly_id'].nunique()} flies")
    cp = ClearParams(**json.loads((td.RESULTS_ROOT / "_validation" / "detector_params.json").read_text()))
    rows = idx.to_dict("records")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one_trial, rows, [cp] * len(rows), chunksize=8))
    trig = [e.pop("_trig") for r in res for e in r["events"]]
    trials = pd.DataFrame([r["trial"] for r in res if r["trial"]])
    trials = idx.drop(columns=["distances_path"]).merge(trials, on="trial_key", how="inner")
    ev = pd.DataFrame([e for r in res for e in r["events"]])
    ev = ev.merge(idx[["trial_key", "fly_id", "dataset", "group", "phase", "odor", "trial_label", "batch",
                       "fly_number"]], on="trial_key", how="left")
    np.savez_compressed(DATA / "abdomen_phase_event_speeds.npz", per=np.array([x[0] for x in trig]),
                        abd=np.array([x[1] for x in trig]), bend=np.array([x[2] for x in trig]),
                        disp=np.array([x[3] for x in trig]))
    sk = [(r0_["trial_key"], r["series"]) for r0_, r in zip(rows, res) if r.get("series") is not None]
    np.savez_compressed(DATA / "abdomen_phase_series.npz", keys=np.array([x[0] for x in sk]),
                        **{n: np.array([x[1][i] for x in sk], dtype=object)
                           for i, n in enumerate(("per_speed", "abd_speed", "bend", "disp"))})
    al = [(r0_["trial_key"], r0_["dataset"], r0_["fly_id"], x) for r0_, r in zip(rows, res) for x in r.get("alone", [])]
    np.savez_compressed(DATA / "abdomen_alone_speeds.npz", per=np.array([x[3][0] for x in al]),
                        abd=np.array([x[3][1] for x in al]), direction=np.array([x[3][2] for x in al]),
                        window=np.array([x[3][3] for x in al]),
                        trial_key=np.array([x[0] for x in al]), dataset=np.array([x[1] for x in al]),
                        fly_id=np.array([x[2] for x in al]))
    r0 = pd.DataFrame([dict(trial_key=r0_["trial_key"], **r["r0"]) for r0_, r in zip(rows, res) if r["xc"] is not None])
    r0.to_csv(DATA / "abdomen_phase_r0.csv", index=False)
    xc = np.array([r["xc"] for r in res if r["xc"] is not None])
    xn = np.array([r["xc_null"] for r in res if r["xc"] is not None])
    xk = [r0["trial_key"] for r0, r in zip(rows, res) if r["xc"] is not None]
    DATA.mkdir(parents=True, exist_ok=True)
    trials.to_csv(DATA / "abdomen_phase_trials.csv", index=False)
    ev.to_csv(DATA / "abdomen_phase_events.csv", index=False)
    np.savez_compressed(DATA / "abdomen_phase_xcorr.npz", xc=xc, xn=xn, keys=np.array(xk))
    print(f"[build] {len(trials)} trials with abdomen, {len(ev)} PER events -> {DATA}")


# ---------------------------------------------------------------- analysis ----
def _scores() -> pd.DataFrame:
    m = pd.read_csv(PREDICTIONS, usecols=SCORE_KEY + ["score"])
    extra = (pd.read_csv(COHORT.model_scores_csv, usecols=SCORE_KEY + ["score"])
             if COHORT.model_scores_csv is not None else None)
    m["fly_number"] = m["fly_number"].map(td.canon_fly_number)
    if extra is not None:
        extra["fly_number"] = extra["fly_number"].map(td.canon_fly_number)
    m = merge_model_scores(m, extra, ODOR10SP)
    h = pd.read_csv(HUMAN, usecols=["dataset", "fly", "fly_number", "trial_type", "trial_label", "user_score"])
    h["fly_number"] = h["fly_number"].map(td.canon_fly_number)
    h["trial_label"] = h["trial_type"] + "_" + h["trial_label"].str.extract(r"_(\d+)$")[0]
    return m, h.drop(columns="trial_type")


def _score_bin(s) -> str | float:
    if pd.isna(s):
        return np.nan
    return ">=3" if s >= 3 else ("2" if s == 2 else "-1/0/1")


def _gee(df: pd.DataFrame, y: str, x: str, ref: str, family="binomial", covars: str = "") -> pd.DataFrame:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    extra = [c for c in ("pair",) if f"C({c})" in covars]
    d = df[[y, x, "fly_id"] + extra].dropna()
    if d[x].nunique() < 2 or len(d) < 10:
        return pd.DataFrame()
    if family == "binomial":
        lv = d.groupby(x)[y].mean()
        if ((lv == 0) | (lv == 1)).any():     # a level at 0 % or 100 %: the odds ratio is not estimable
            return pd.DataFrame([dict(term=f"{l} vs {ref}", coef=np.nan, p=np.nan, n_obs=len(d),
                                      n_flies=d["fly_id"].nunique(),
                                      note="not estimable: a level is 0 % or 100 %")
                                 for l in sorted(d[x].unique()) if l != ref])
    fam = sm.families.Binomial() if family == "binomial" else sm.families.Gaussian()
    try:
        r = smf.gee(f"{y} ~ C({x}, Treatment('{ref}')){covars}", "fly_id", d.assign(**{y: d[y].astype(float)}),
                    family=fam, cov_struct=sm.cov_struct.Exchangeable()).fit()
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame([dict(term="failed", note=str(exc)[:80])])
    rows = []
    for term in [t for t in r.params.index[1:] if t.startswith(f"C({x}")]:   # covariate terms left out
        lvl = term.split("[T.")[-1].rstrip("]")
        rows.append(dict(term=f"{lvl} vs {ref}", coef=r.params[term], p=r.pvalues[term], n_obs=len(d),
                         n_flies=d["fly_id"].nunique()))
    return pd.DataFrame(rows)


def _rate_table(ev: pd.DataFrame, by: list[str], flag: str) -> pd.DataFrame:
    from per_analysis.stats import pooled_rate_ci
    rows = []
    for k, g in ev.groupby(by):
        r = pooled_rate_ci(g.assign(_v=g[flag].astype(float)), value="_v")
        rows.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), n_events=len(g), n_flies=g["fly_id"].nunique(),
                         pct=r["rate"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"]))
    return pd.DataFrame(rows)


def cmd_analyze(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from per_analysis.stats import holm
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(DATA / "abdomen_phase_trials.csv")
    ev = pd.read_csv(DATA / "abdomen_phase_events.csv")
    pair_tr = tr.copy()                        # Pair (b2b) flies: only in the starved-vs-unstarved G6
    tr, ev = tr[tr["group"].ne("Pair")], ev[ev["group"].ne("Pair")]
    ev["with_abdomen"] = ev["cls"].ne("no abdomen movement")
    md = ["# G — PER vs abdomen movement phase", "",
          (f"Starved cohort: **{COHORT.label}** = Training vs Control of "
           + ", ".join(f"{p.label} ({p.odor_s:g} s odor)" for p in COHORT.pairs)
           + ". Trained vs Control GEEs carry the source pair as a covariate; permutations stay within pair."
           if COHORT.is_pooled else
           f"Starved cohort: **{COHORT.label}** ({ODOR10SP[0]} = trained, {ODOR10SP[1]} = control; "
           f"{COHORT.odor_s:g} s odor).") + " Comparison: the 4 Sensitivity cohorts (unstarved).", "",
          "Abdomen movement = bend >= 10° from a local rest, up OR down, >= 0.3 s, lasting until it is back",
          "at rest (user rule 2026-12-09). PER events from the main YOLO model's tracking: extensions",
          "(>= 0.25 eye widths above rest, >= 0.3 s) and the frozen clear-tuck detector. Chance = the same",
          f"events against the trial's abdomen movements shifted circularly ({N_SHIFT} shifts per trial).",
          "Rates are pooled over events with fly-clustered Wilson CIs; tests are GEE (exchangeable, clustered",
          "by fly) unless noted; Holm within each table.", ""]

    # G1 phase classes vs chance
    rows = []
    ev["set"] = ev["group"]
    for (grp, kind), g in ev.groupby(["set", "kind"]):
        n = len(g)
        for c in ap.CLASSES:
            obs = float((g["cls"] == c).mean() * 100)
            exp = float(g[f"null_{c}"].mean() * 100)
            # fly-level sign-flip of (observed - expected) per fly
            pf = g.groupby("fly_id").apply(lambda x: (x["cls"] == c).mean() - x[f"null_{c}"].mean())
            from per_analysis.stats import sign_flip_test
            p = sign_flip_test(pf.to_numpy(float), n_perm=5000)["p"] if len(pf) >= 5 else np.nan
            rows.append(dict(group=grp, kind=kind, cls=c, n_events=n, n_flies=g["fly_id"].nunique(),
                             observed_pct=obs, chance_pct=exp, ratio=obs / exp if exp > 0 else np.nan, p_signflip=p))
    g1 = pd.DataFrame(rows)
    g1["p_holm"] = holm(g1["p_signflip"].to_numpy(float))
    g1.to_csv(OUT / "G1_phase_classes_vs_chance.csv", index=False)
    md += ["## G1 Where PER events fall in the abdomen movement (observed vs chance)", "",
           _md(g1.round(3)), ""]
    _fig_g1(g1, OUT / "G1_phase_classes.png", plt)

    # G2 speed cross-correlation
    z = np.load(DATA / "abdomen_phase_xcorr.npz")
    lags = np.arange(-int(XC_LAG_S * XC_HZ), int(XC_LAG_S * XC_HZ) + 1) / XC_HZ
    key_grp = pd.Series(z["keys"]).map(tr.set_index("trial_key")["group"])
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    g2 = []
    for grp, col in GROUP_COL.items():
        m = (key_grp == grp).to_numpy()
        if not m.any():
            continue
        mu, nu = np.nanmean(z["xc"][m], 0), np.nanmean(z["xn"][m], 0)
        ax.plot(lags, mu, color=col, lw=2, label=f"{grp} (n={m.sum()} trials)")
        ax.plot(lags, nu, color=col, lw=1, ls=":")
        i = int(np.nanargmax(mu))
        g2.append(dict(group=grp, n_trials=int(m.sum()), peak_r=mu[i], peak_lag_s=lags[i], r_at_0=mu[len(lags) // 2],
                       null_r_at_0=nu[len(lags) // 2]))
    ax.axvline(0, color="0.5", lw=0.8)
    ax.set_xlabel("lag (s): + = abdomen speed follows PER speed")
    ax.set_ylabel("r (PER speed vs abdomen speed)")
    ax.set_title("Speed (derivative) cross-correlation, mean over trials; dotted = time-shifted abdomen", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "G2_speed_xcorr.png", dpi=150)
    plt.close(fig)
    g2 = pd.DataFrame(g2)
    g2.to_csv(OUT / "G2_speed_xcorr.csv", index=False)
    md += ["## G2 PER speed vs abdomen speed (10 Hz, |d/dt|), cross-correlation", "", _md(g2.round(3)), ""]

    # G3 direction: abdomen first moves up or down, tucks vs extensions (events coupled to a movement)
    cp = ev[ev["direction"].isin(["up", "down"])]
    g3 = cp.groupby(["group", "kind", "direction"]).size().unstack(fill_value=0)
    g3["down_pct"] = 100 * g3.get("down", 0) / g3.sum(axis=1)
    g3.to_csv(OUT / "G3_direction_counts.csv")
    tests = []
    for grp, g in cp.groupby("group"):
        r = _gee(g.assign(down=(g["direction"] == "down").astype(float)), "down", "kind", "extension")
        if len(r):
            tests.append(r.assign(group=grp, test="abdomen first moves down: tuck vs extension"))
        d = g.dropna(subset=["dbend_1s"])
        r = _gee(d, "dbend_1s", "kind", "extension", family="gaussian")
        if len(r):
            tests.append(r.assign(group=grp, test="bend change 1 s after vs before onset (deg): tuck vs extension"))
    g3t = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    if len(g3t):
        g3t["p_holm"] = holm(g3t["p"].to_numpy(float))
    g3t.to_csv(OUT / "G3_direction_tests.csv", index=False)
    db = ev.groupby(["group", "kind"])["dbend_1s"].agg(["mean", "median", "count"]).reset_index()
    base = tr.assign(n_down=lambda d: d["n_moves"] * (100 - d["up_first_pct"].fillna(0)) / 100).groupby("group")[
        ["n_moves", "n_down"]].sum()
    base["down_first_pct_all_movements"] = 100 * base["n_down"] / base["n_moves"]
    base.reset_index().to_csv(OUT / "G3_direction_baseline_all_movements.csv", index=False)
    md += ["## G3 Direction of the abdomen movement at tucks vs extensions", "",
           "Counts are events with an abdomen movement overlapping [onset - 1 s, end + 1 s]; direction = the",
           "movement's first big deviation (up = curl).", "", _md(g3.reset_index().round(1)), "",
           "Baseline -- every abdomen movement in these trials, PER or not:", "",
           _md(base.reset_index().round(1)), "",
           _md(g3t.round(4)) if len(g3t) else "(no test)", "",
           "Mean bend change (1 s after minus 1 s before onset, deg from rest):", "", _md(db.round(2)), ""]

    # G4 windows and odors: PER with vs without abdomen movement
    g4w = _rate_table(ev, ["group", "kind", "window"], "with_abdomen")
    g4w.to_csv(OUT / "G4_with_abdomen_by_window.csv", index=False)
    tests = []
    for (grp, kind), g in ev.groupby(["group", "kind"]):
        r = _gee(g.assign(y=g["with_abdomen"].astype(float)), "y", "window", "before odor")
        if len(r):
            tests.append(r.assign(group=grp, kind=kind))
    g4t = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    if len(g4t):
        g4t["p_holm"] = holm(g4t["p"].to_numpy(float))
    g4t.to_csv(OUT / "G4_window_tests.csv", index=False)
    dur = ev[ev["window"].eq("during odor")]
    g4o = _rate_table(dur, ["group", "kind", "odor"], "with_abdomen")
    g4o.to_csv(OUT / "G4_with_abdomen_by_odor_during.csv", index=False)
    g4c = ev.groupby(["group", "kind", "window"])["cls"].value_counts(normalize=True).mul(100).round(1)
    g4c.rename("pct").reset_index().to_csv(OUT / "G4_classes_by_window.csv", index=False)
    md += ["## G4 PER with an abdomen movement, by window", "", _md(g4w.round(1)), "",
           "GEE, window vs before odor:", "", _md(g4t.round(4)) if len(g4t) else "(no test)", "",
           "During odor, by odor: `G4_with_abdomen_by_odor_during.csv`; full class split by window:",
           "`G4_classes_by_window.csv`.", ""]
    _fig_g4(g4w, OUT / "G4_with_abdomen_by_window.png", plt)

    # G5 scores: abdomen movement during the odor by trial score
    m, h = _scores()
    tr["fly_number"] = tr["fly_number"].map(td.canon_fly_number)
    t5 = tr.merge(m, left_on=["dataset", "batch", "fly_number", "trial_label"],
                  right_on=["dataset", "fly", "fly_number", "trial_label"], how="left")
    hl = h.rename(columns={"trial_label": "trial_short"})
    t5["trial_short"] = t5["phase"] + "_" + t5["trial_num"].astype(str)
    t5 = t5.merge(hl, left_on=["dataset", "batch", "fly_number", "trial_short"],
                  right_on=["dataset", "fly", "fly_number", "trial_short"], how="left", suffixes=("", "_h"))
    t5["model_bin"] = t5["score"].map(_score_bin)
    t5["human_bin"] = t5["user_score"].map(_score_bin)
    t5["set"] = np.where(t5["group"].isin([TRAINED_GRP, CONTROL_GRP]), STARVED_SET,
                         np.where(t5["group"].eq("Sensitivity"), "Sensitivity (pre-test + testing)", "Pair"))
    t5 = t5[t5["set"].ne("Pair")]
    t5["frac_moving_change"] = t5["frac_moving_odor"] - t5["frac_moving_pre"]
    t5.to_csv(DATA / "abdomen_phase_scored_trials.csv", index=False)
    rows, tests = [], []
    for src in ("model_bin", "human_bin"):
        for s, g in t5.groupby("set"):
            for b, gb in g.dropna(subset=[src]).groupby(src):
                rows.append(dict(scores=src.replace("_bin", ""), set=s, score=b, n_trials=len(gb),
                                 n_flies=gb["fly_id"].nunique(),
                                 any_move_odor_pct=100 * gb["any_move_odor"].mean(),
                                 move_start_odor_pct=100 * gb["move_start_odor"].mean(),
                                 frac_moving_odor=gb["frac_moving_odor"].mean(),
                                 frac_moving_pre=gb["frac_moving_pre"].mean(),
                                 frac_moving_change=gb["frac_moving_change"].mean()))
            gg = g.dropna(subset=[src])
            for y, fam in (("move_start_odor", "binomial"), ("any_move_odor", "binomial"),
                           ("frac_moving_odor", "gaussian"), ("frac_moving_change", "gaussian")):
                for ref in ("-1/0/1", "2"):
                    r = _gee(gg if ref == "-1/0/1" else gg[gg[src].ne("-1/0/1")], y, src, ref, family=fam)
                    if len(r):
                        tests.append(r.assign(scores=src.replace("_bin", ""), set=s, measure=y))
    g5 = pd.DataFrame(rows)
    g5.to_csv(OUT / "G5_abdomen_during_odor_by_score.csv", index=False)
    g5t = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    if len(g5t):
        g5t = g5t.drop_duplicates(["scores", "set", "measure", "term"])
        g5t["p_holm"] = np.nan
        for k, idx in g5t.groupby(["scores", "set"]).groups.items():
            g5t.loc[idx, "p_holm"] = holm(g5t.loc[idx, "p"].to_numpy(float))
    g5t.to_csv(OUT / "G5_score_tests.csv", index=False)
    # coupling of the odor-window extensions by trial score
    evs = ev.drop(columns="set").merge(t5[["trial_key", "model_bin", "human_bin", "set"]], on="trial_key", how="inner")
    evs = evs[evs["window"].eq("during odor") & evs["kind"].eq("extension")]
    g5e = pd.concat([_rate_table(evs.dropna(subset=[src]).assign(score=lambda d, s=src: d[s]),
                                 ["set", "score"], "with_abdomen").assign(scores=src.replace("_bin", ""))
                     for src in ("model_bin", "human_bin")], ignore_index=True)
    g5e.to_csv(OUT / "G5_odor_extensions_with_abdomen_by_score.csv", index=False)
    tests = []
    for src in ("model_bin", "human_bin"):
        for st, g in evs.dropna(subset=[src]).groupby("set"):
            gg = g.assign(y=g["with_abdomen"].astype(float))
            for ref in ("-1/0/1", "2"):
                r = _gee(gg if ref == "-1/0/1" else gg[gg[src].ne("-1/0/1")], "y", src, ref)
                if len(r):
                    tests.append(r.assign(scores=src.replace("_bin", ""), set=st))
    g5et = pd.concat(tests, ignore_index=True).drop_duplicates(["scores", "set", "term"]) if tests else pd.DataFrame()
    if len(g5et):
        g5et["p_holm"] = holm(g5et["p"].to_numpy(float))
    g5et.to_csv(OUT / "G5_odor_extensions_score_tests.csv", index=False)
    own = t5[t5["set"].eq(STARVED_SET)]
    cov = (f"Score coverage, {COHORT.label}: model {int(own['score'].notna().sum())} / {len(own)} trials"
           + (f" (cohort file `{COHORT.model_scores_csv.name}`, production model; production "
              "`model_predictions.csv` for every other dataset)" if COHORT.model_scores_csv is not None else "")
           + f"; human {int(own['user_score'].notna().sum())} / {len(own)} trials from "
           f"{own.loc[own['user_score'].notna(), 'fly_id'].nunique()} flies.")
    md += ["## G5 Abdomen movement during the odor, by trial score (>=3 vs 2 vs -1/0/1)", "", cov, "",
           "model = ordinal scorer (`model_predictions.csv`, every trial); human = blinded video labels",
           "(`blinded_video_scores.csv`, the labelled subset). frac_moving_change = fraction of the odor window",
           "the abdomen is moving minus the same for the pre-odor window (controls for generally active flies).",
           "", _md(g5.round(3)), "", "GEE (Holm within scores x set):", "", _md(g5t.round(4)) if len(g5t) else "",
           "", "Odor-window extensions with an abdomen movement, by trial score:", "", _md(g5e.round(1)), "",
           "GEE (event-level, clustered by fly; Holm across the table):", "",
           _md(g5et.round(4)) if len(g5et) else "(no test)", ""]
    _fig_g5(g5, OUT / "G5_by_score.png", plt)

    # G6 pre-odor activity with the new rule (Part E re-run)
    pf = pair_tr.groupby("fly_id").agg(move_per_min_pre=("move_per_min_pre", "median"),
                                  frac_moving_pre=("frac_moving_pre", "median"),
                                  dataset=("dataset", "first"), batch=("batch", "first"), group=("group", "first"))
    pf = pf.reset_index()
    pf["starved"] = pf["dataset"].isin(ODOR10SP)
    # the Nov 24 / Dec split is an Odor10sP recording-date question; other cohorts have one era
    pf["era"] = np.where(~pf["starved"], "unstarved",
                         np.where(pf["batch"].str.startswith("november"), "starved Nov 24", "starved Dec")
                         if COHORT.key == "odor10sp" else "starved")
    meas = ["move_per_min_pre", "frac_moving_pre"]
    parts = [(act.compare_groups(_with_pair(pf[pf["starved"]]), "group", TRAINED_GRP, CONTROL_GRP, meas, strata="pair")
              if COHORT.is_pooled else
              act.compare_groups(pf[pf["starved"]], "dataset", ODOR10SP[0], ODOR10SP[1], meas)).assign(
                 comparison="trained vs control"),
             act.compare_groups(pf[pf["starved"] | pf["dataset"].isin(E_UNSTARVED)], "starved", True, False, meas
                                ).assign(comparison="starved vs unstarved (Part E set)"),
             act.compare_groups(pf, "starved", True, False, meas).assign(
                 comparison="starved vs unstarved (all 6 unstarved cohorts)")]
    for era in (("starved Nov 24", "starved Dec") if COHORT.key == "odor10sp" else ()):
        sub = pf[pf["era"].isin([era, "unstarved"]) & (pf["starved"] | pf["dataset"].isin(E_UNSTARVED))]
        parts.append(act.compare_groups(sub, "era", era, "unstarved", meas).assign(comparison=f"{era} vs unstarved"))
    g6 = pd.concat(parts, ignore_index=True)
    g6.to_csv(OUT / "G6_preodor_movement_tests.csv", index=False)
    md += ["## G6 Pre-odor abdomen movement (new rule), per-fly medians", "",
           "move_per_min_pre = movements starting in the pre-odor window per minute; frac_moving_pre = fraction",
           "of the pre-odor window inside a movement. Permutation p on the median difference, Holm across the",
           "two measures within each row pair.", "",
           _md(g6[["comparison", "measure", "n_a", "n_b", "median_a", "median_b", "p_perm", "p_perm_holm"]].round(4)),
           ""]
    if COHORT.key != "odor10sp":
        md += ["The Odor10sP Nov 24 / Dec split is not made for this cohort (one recording period). Starved vs",
               "unstarved is also a recording-date contrast here: the starved flies are from "
               f"{', '.join(sorted({b.split('_')[0] for b in pf.loc[pf['starved'], 'batch']}))}, the unstarved "
               "ones from November.", ""]

    # G7 trained vs control, directly (GEE clustered by fly; Holm across the table)
    ev7 = _with_pair(ev[ev["group"].isin([TRAINED_GRP, CONTROL_GRP])]).assign(
        coupled=lambda d: d["cls"].isin(COUPLED).astype(float), with_abd=lambda d: d["with_abdomen"].astype(float))
    rows7 = []
    for kind, g in ev7.groupby("kind"):
        for y, lab in (("coupled", "starts together / inside a moving abdomen"),
                       ("with_abd", "any abdomen movement within 1 s")):
            for grp in (TRAINED_GRP, CONTROL_GRP):
                gg = g[g["group"].eq(grp)]
                rows7.append(dict(kind=kind, measure=lab, group=grp, n_events=len(gg),
                                  n_flies=gg["fly_id"].nunique(), pct=100 * gg[y].mean() if len(gg) else np.nan))
            r = _gee(g, y, "group", CONTROL_GRP, covars=PAIR_TERM)
            if len(r):
                rows7.append(r.assign(kind=kind, measure=lab).iloc[0].to_dict())
    r0 = _with_pair(pd.read_csv(DATA / "abdomen_phase_r0.csv").drop(columns="dataset", errors="ignore").merge(
        tr[["trial_key", "fly_id", "group", "dataset"]], on="trial_key"))
    r0 = r0[r0["group"].isin([TRAINED_GRP, CONTROL_GRP])]
    for grp in (TRAINED_GRP, CONTROL_GRP):
        gg = r0[r0["group"].eq(grp)]
        rows7.append(dict(kind="trial", measure="PER-abdomen speed r at lag 0", group=grp, n_events=len(gg),
                          n_flies=gg["fly_id"].nunique(), pct=gg["all"].mean()))
    r = _gee(r0.rename(columns={"all": "r_all"}), "r_all", "group", CONTROL_GRP, family="gaussian", covars=PAIR_TERM)
    if len(r):
        rows7.append(r.assign(kind="trial", measure="PER-abdomen speed r at lag 0").iloc[0].to_dict())
    g7 = pd.DataFrame(rows7)
    if "p" in g7:
        g7["p_holm"] = np.nan
        ok = g7["p"].notna()
        g7.loc[ok, "p_holm"] = holm(g7.loc[ok, "p"].to_numpy(float))
    g7.to_csv(OUT / "G7_trained_vs_control.csv", index=False)
    md += [f"## G7 {COHORT.label}: trained vs control, directly", "",
           "Rows with a group: pooled % of events (or the trial-mean r; n_events = trials there). Rows with a",
           f"term: GEE clustered by fly, {TRAINED_GRP} vs {CONTROL_GRP} (coef = log-odds, or r difference);",
           "Holm across the p values of this table.", "",
           _md(g7.round(4)), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def _md(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return "(none)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


GROUP_COL = {TRAINED_GRP: "#257de0", CONTROL_GRP: "#f47230", "Sensitivity": "#7a7a7a", "Pair": "#2ca02c"}


def _fig_g1(g1, path, plt):
    kinds = ["extension", "tuck"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
    groups = [g for g in GROUP_COL if g in set(g1["group"])]
    w = 0.8 / len(groups)
    classes = [c for c in ap.CLASSES if c != "other"]          # "other" is empty by construction here
    for ax, kind in zip(axes, kinds):
        y = np.arange(len(classes))
        for i, grp in enumerate(groups):
            d = g1[(g1["group"] == grp) & (g1["kind"] == kind)].set_index("cls").reindex(classes)
            n = int(d["n_events"].max()) if d["n_events"].notna().any() else 0
            ax.barh(y + i * w, d["observed_pct"], height=w, color=GROUP_COL[grp], label=f"{grp} (n={n})")
            ax.scatter(d["chance_pct"], y + i * w, marker="|", s=120, color="k", zorder=5)
        ax.set_yticks(y + w * (len(groups) - 1) / 2, classes)
        ax.invert_yaxis()
        ax.set_title(f"{kind}s", fontsize=11)
        ax.set_xlabel("% of events  (black tick = chance)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="center right")   # the middle classes are the short bars
    fig.suptitle("Where PER events fall relative to abdomen movement", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_g4(g4w, path, plt):
    wins = ["before odor", "during odor", "after odor"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    for ax, kind in zip(axes, ["extension", "tuck"]):
        groups = [g for g in GROUP_COL if g in set(g4w["group"])]
        w = 0.8 / len(groups)
        for i, grp in enumerate(groups):
            d = g4w[(g4w["group"] == grp) & (g4w["kind"] == kind)].set_index("window").reindex(wins)
            x = np.arange(3) + i * w
            ax.bar(x, d["pct"], width=w, color=GROUP_COL[grp], label=grp)
            ax.errorbar(x, d["pct"], yerr=[d["pct"] - d["ci_lo"], d["ci_hi"] - d["pct"]], fmt="none", ecolor="k",
                        lw=0.8)
        ax.set_xticks(np.arange(3) + w * (len(groups) - 1) / 2, wins)
        ax.set_title(f"{kind}s with an abdomen movement", fontsize=10)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of events (fly-clustered 95 % CI)")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, fontsize=8, loc="outside lower center", ncol=len(lb))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_g5(g5, path, plt):
    order = ["-1/0/1", "2", ">=3"]
    sets = sorted(g5["set"].unique())
    fig, axes = plt.subplots(len(sets), 2, figsize=(10, 3.4 * len(sets)), constrained_layout=True, squeeze=False)
    for r, s in enumerate(sets):
        for c, src in enumerate(["model", "human"]):
            ax = axes[r, c]
            d = g5[(g5["set"] == s) & (g5["scores"] == src)].set_index("score").reindex(order)
            ax.bar(np.arange(3) - 0.2, d["move_start_odor_pct"], 0.4, color="#8e44ad", label="movement starts in odor (%)")
            ax.bar(np.arange(3) + 0.2, 100 * d["frac_moving_odor"], 0.4, color="#c39bd3",
                   label="odor time moving (%)")
            for i, n in enumerate(d["n_trials"]):
                if pd.notna(n):
                    ax.text(i, 2, f"n={int(n)}", ha="center", fontsize=8, color="w")
            ax.set_xticks(np.arange(3), order)
            ax.set_ylim(0, 100)
            ax.set_title(f"{s} — {src} scores", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=8)
    sub.add_parser("analyze")
    a = ap_.parse_args(argv)
    {"build": cmd_build, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
