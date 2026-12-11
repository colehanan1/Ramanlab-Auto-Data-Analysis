"""Regression checks, QC counts and the QC figure of the shared coupling data layer (spec §8, §18).

Every ``check_*`` returns dicts ``{"check", "expected", "observed", "passed", "gating", "detail"}``.
Nothing here reads the raw data; the CLI (``scripts/analysis/per_coupling_data.py``) loads the inputs.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from fbpipe.config import canon_fly_number

from per_analysis import coupling_data as cd
from per_analysis import fig_style as fs
from per_analysis import tuck_data as td

J_INDEX_FIELDS = ("eye_px", "odor_on_s", "odor_off_s", "fps", "distances_path", "geometry_dir")
TUCK_INDEX_FIELDS = ("eye_px", "odor_on_s", "fps", "distances_path")   # the tuck detector's per-trial inputs
FLY_FLOOR, TRIAL_FLOOR = 8, 20
TRACE_TOL = 1e-5
TUCK_TOL_S = 0.5 / cd.FPS
_J_ARRAYS = (("per_eu", "per"), ("abd_speed", "abdomen"), ("abd_dist", "abd_dist"))


def _row(check, expected, observed, passed, gating=True, detail=""):
    return {"check": check, "expected": expected, "observed": observed, "passed": bool(passed),
            "gating": bool(gating), "detail": detail}


def _head(items, n=20) -> str:
    items = list(items)
    more = f" (+{len(items) - n} more)" if len(items) > n else ""
    return ", ".join(str(i) for i in items[:n]) + more


def _same(a, b, tol=TRACE_TOL) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    m = np.isfinite(a)
    return bool(not m.any() or np.max(np.abs(a[m] - b[m])) <= tol)


def _field_diff(field, ours_row, j_row, labels=("ours", "J")):
    """None when equal, else ``"<field> ours=… J=…"`` (``labels`` name the two rows); None also where ours cannot
    be compared."""
    a_lab, b_lab = labels
    if field == "geometry_dir":
        gp = ours_row.get("geometry_path")
        if gp is None or (not isinstance(gp, str) and pd.isna(gp)):
            return None
        mine = str(Path(gp).parent)
        theirs = str(Path(td.ABDOMEN_ROOT) / j_row["dataset"] / j_row["batch"] / "geometry"
                     / Path(j_row["distances_path"]).parent.name)
        return None if mine == theirs else f"{field} {a_lab}={mine} {b_lab}={theirs}"
    a, b = ours_row.get(field), j_row.get(field)
    if field == "distances_path":
        return None if str(a) == str(b) else f"{field} {a_lab}={a} {b_lab}={b}"
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return None
    return None if abs(a - b) <= 1e-9 else f"{field} {a_lab}={a} {b_lab}={b}"


def check_j_identity(traces: dict, j_npz, *, ours: pd.DataFrame, j_index: pd.DataFrame, recompute=None) -> dict:
    """A1: coupling traces equal J's stored npz, with stale J inputs told apart from real mismatches."""
    z = np.load(Path(j_npz), allow_pickle=False)
    j_keys = [str(k) for k in z["keys"]]
    my_pos = {str(k): i for i, k in enumerate(traces["keys"])}
    ours_rows = ours.drop_duplicates("trial_key").set_index("trial_key").to_dict("index")
    j_rows = j_index.drop_duplicates("trial_key").set_index("trial_key").to_dict("index")
    n_equal, stale, mism, missing, index_diffs = 0, [], [], [], []
    for jp, key in enumerate(j_keys):
        if key not in my_pos:
            missing.append(key)
            continue
        if key in ours_rows and key in j_rows:
            diffs = [d for f in J_INDEX_FIELDS if (d := _field_diff(f, ours_rows[key], j_rows[key])) is not None]
            if diffs:
                index_diffs.append(f"{key}: " + "; ".join(diffs))
                continue
        i = my_pos[key]
        if all(_same(traces[m][i], z[j][jp]) for m, j in _J_ARRAYS):
            n_equal += 1
            continue
        today = recompute({"trial_key": key, **j_rows[key]}) if (recompute is not None and key in j_rows) else None
        if today is not None and all(_same(traces[m][i], t) for (m, _j), t in zip(_J_ARRAYS, today)):
            stale.append(key)
        else:
            mism.append(key)
    n = len(j_keys)
    parts = []
    if index_diffs:
        parts.append("index: " + _head(index_diffs))
    if mism:
        parts.append("mismatched: " + _head(mism))
    if missing:
        parts.append("missing: " + _head(missing))
    r = _row("A1 J identity", "every J key equal to the stored J npz (stale J inputs listed)",
             f"{n_equal}/{n} equal to the stored J npz; {len(stale)} stale J input; {len(mism)} mismatched; "
             f"{len(missing)} missing; {len(index_diffs)} index-field differences",
             not (mism or missing or index_diffs), True, "; ".join(parts))
    r["stale_keys"] = stale
    return r


def _fly_set(df) -> set:
    return {(str(d).strip(), str(b).strip(), canon_fly_number(f))
            for d, b, f in zip(df["dataset"], df["batch"], df["fly_number"])}


def _fly_name(t) -> str:
    return f"{t[0]}/{t[1]}/fly{t[2]}"


def check_roster(rows: pd.DataFrame, roster_csv, *, unusable) -> list[dict]:
    a6, x2 = "A6 3oct_july roster = roster.csv", "X2 ABDOMEN_UNUSABLE flies are in roster.csv"
    path = Path(roster_csv)
    if not path.exists():
        why = f"roster file missing: {path}"
        return [_row(a6, "fly sets equal", "no roster.csv", False, True, why),
                _row(x2, "every listed fly in roster.csv", "no roster.csv", False, True, why)]
    roster = _fly_set(pd.read_csv(path, dtype=str))
    mine = _fly_set(rows) if len(rows) else set()
    missing, extra = sorted(roster - mine), sorted(mine - roster)
    out = [_row(a6, "fly sets equal", f"{len(mine)} flies; {len(missing)} missing, {len(extra)} extra",
                not (missing or extra), True,
                f"missing: {_head(map(_fly_name, missing))}; extra: {_head(map(_fly_name, extra))}")]
    keys = {(d, b, canon_fly_number(f)) for d, b, f in unusable}
    absent = sorted(keys - roster)
    out.append(_row(x2, "every listed fly in roster.csv", f"{len(keys) - len(absent)}/{len(keys)} in roster.csv",
                    not absent, True, "not in roster.csv: " + _head(map(_fly_name, absent)) if absent else ""))
    return out


def check_bend_sign(trials: pd.DataFrame) -> dict:
    ab = trials[trials["has_abdomen"].fillna(False).astype(bool)]
    s = ab["bend_sign"]
    n_plus, n_minus, n_na = int((s == 1).sum()), int((s == -1).sum()), int(s.isna().sum())
    flipped = ab[s == -1]
    detail = ""
    if len(flipped):
        g = flipped.groupby(["cohort", "rig", "date"]).size()
        detail = "; ".join(f"{c} rig {r} {d}: {n}" for (c, r, d), n in g.items())
        detail += "; keys: " + _head(flipped["trial_key"])
    return _row("X1 bend sign follows the body (+ = toward the proboscis)", "no trial with bend_sign = -1",
                f"{n_plus} +1, {n_minus} -1, {n_na} undetermined of {len(ab)} trials with abdomen",
                n_minus == 0, True, detail)


def check_tip_frame(traces: dict) -> dict:
    ap, dv, dist = (np.asarray(traces[k], float) for k in ("tip_ap", "tip_dv", "abd_dist"))
    ok = np.isfinite(ap) & np.isfinite(dv) & np.isfinite(dist)
    worst = float(np.max(np.abs(np.hypot(ap[ok], dv[ok]) - dist[ok]))) if ok.any() else 0.0
    return _row("A4 tip frame", "max |hypot(tip_ap, tip_dv) - abd_dist| <= 1e-3", f"{worst:.2e} over {int(ok.sum())} samples",
                worst <= 1e-3)


def check_invariants(trials: pd.DataFrame, flagged: set) -> list[dict]:
    flagged = {(d, b, canon_fly_number(f)) for d, b, f in flagged}
    keys = [(str(d), str(b), canon_fly_number(f)) for d, b, f in zip(trials["dataset"], trials["batch"],
                                                                     trials["fly_number"])]
    n_flag = sum(k in flagged for k in keys)
    light = trials["trial_label"].astype(str).str.lower().str.contains("lightonly", regex=False)
    pair = trials["dataset"].astype(str).str.contains("Pair", regex=False)
    eye = pd.to_numeric(trials["eye_px"], errors="coerce")
    bad_eye = ~(eye > 0)
    dup = trials["trial_key"].duplicated(keep=False)
    return [
        _row("A3 no flagged fly", "0 trials of flagged flies", f"{n_flag} trials", n_flag == 0),
        _row("A3 no light-only trial", "0 light-only trials", f"{int(light.sum())} trials", not light.any()),
        _row("A3 no Pair dataset", "0 Pair-dataset trials", f"{int(pair.sum())} trials", not pair.any()),
        _row("A3 eye_px > 0", "every trial has eye_px > 0", f"{int(bad_eye.sum())} not", not bad_eye.any(),
             True, _head(trials.loc[bad_eye, "trial_key"])),
        _row("A3 trial_key unique", "no duplicate trial_key", f"{int(dup.sum())} duplicated rows", not dup.any(),
             True, _head(trials.loc[dup, "trial_key"].unique())),
    ]


def check_counts(trials: pd.DataFrame, j2: pd.DataFrame, *, odor10sp_expected=(414, 46)) -> list[dict]:
    o = trials[(trials["cohort"] == "odor10sp") & (trials["phase"] == "testing")]
    got = (len(o), int(o["fly_id"].nunique()))
    out = [_row("A2 Odor10sP trials / flies", f"{odor10sp_expected[0]} trials / {odor10sp_expected[1]} flies",
                f"{got[0]} trials / {got[1]} flies", got == tuple(odor10sp_expected))]
    s = trials[(trials["cohort"] == "sensitivity") & trials["has_abdomen"].fillna(False).astype(bool)]
    j = j2[j2["dataset"].isin(cd.COHORTS["sensitivity"].datasets)]
    diff = set(s["trial_key"]) ^ set(j["trial_key"])
    out.append(_row("A2 Sensitivity trials with abdomen = J2", f"{len(j)} trials (J2)", f"{len(s)} trials",
                    len(s) == len(j), True, f"key-set symmetric difference: {len(diff)}"))
    out.append(_row("A2 Sensitivity flies with abdomen = J2", f"{j['fly_id'].nunique()} flies (J2)",
                    f"{s['fly_id'].nunique()} flies", s["fly_id"].nunique() == j["fly_id"].nunique()))
    return out


def _onsets_equal(a, b) -> bool:
    return len(a) == len(b) and (not len(a) or float(np.max(np.abs(a - b))) <= TUCK_TOL_S)


def _stale_evidence(key, stored: pd.DataFrame, today_row: dict) -> str:
    """The detector inputs clear_tucks.csv used for this trial (the eye size: for this fly) that differ today."""
    rows = stored[stored["trial_key"] == key]
    fly = stored[stored["trial_key"].astype(str).str.rsplit("/", n=1).str[0] == key.rsplit("/", 1)[0]]
    diffs = []
    for f in TUCK_INDEX_FIELDS:
        src = fly if (f == "eye_px" and not len(rows)) else rows
        if f in src and len(src):
            d = _field_diff(f, src.iloc[0].to_dict(), today_row, labels=("clear_tucks.csv", "today"))
            if d is not None:
                diffs.append(d)
    return "; ".join(diffs) or "no input change visible in clear_tucks.csv"


def check_tucks(trials: pd.DataFrame, events: pd.DataFrame, clear_tucks: pd.DataFrame,
                tuck_summary: pd.DataFrame, *, part_a_index: pd.DataFrame | None = None,
                recompute=None) -> list[dict]:
    """A2: our tucks equal ``clear_tucks.csv`` trial by trial (count, onsets within half a frame).

    A1's stale-input rule applies: a trial that differs passes as ``stale Part A input`` only where Part A's own
    code today, ``recompute(row) -> onsets (s from odor onset) or None``, run on Part A's own row from
    ``part_a_index``, gives exactly our tucks; the detail names the inputs clear_tucks.csv used that changed. An
    index-field difference between our row and Part A's (``TUCK_INDEX_FIELDS``) and every other difference fail.
    """
    universe = set(trials["trial_key"]) & set(tuck_summary["trial_key"])
    ct = clear_tucks[clear_tucks["tuck"].astype(bool) & clear_tucks["trial_key"].isin(universe)]
    ev = events[(events["kind"] == "tuck") & events["trial_key"].isin(universe)]
    theirs = {k: np.sort(g["t_rel"].to_numpy(float)) for k, g in ct.groupby("trial_key")}
    mine = {k: np.sort(g["onset_s"].to_numpy(float)) for k, g in ev.groupby("trial_key")}
    ours_rows = trials.drop_duplicates("trial_key").set_index("trial_key").to_dict("index")
    a_rows = {} if part_a_index is None else \
        part_a_index.drop_duplicates("trial_key").set_index("trial_key").to_dict("index")
    none = np.array([])
    n_equal, stale, evidence, mism, index_diffs = 0, [], {}, [], []
    for k in sorted(universe):
        if k in a_rows:
            diffs = [d for f in TUCK_INDEX_FIELDS
                     if (d := _field_diff(f, ours_rows[k], a_rows[k], labels=("ours", "Part A"))) is not None]
            if diffs:
                index_diffs.append(f"{k}: " + "; ".join(diffs))
                continue
        a = mine.get(k, none)
        if _onsets_equal(a, theirs.get(k, none)):
            n_equal += 1
            continue
        today = recompute({"trial_key": k, **a_rows[k]}) if (recompute is not None and k in a_rows) else None
        if today is not None and _onsets_equal(a, np.sort(np.asarray(today, float))):
            stale.append(k)
            evidence[k] = _stale_evidence(k, clear_tucks, a_rows[k])
        else:
            mism.append(k)
    parts = []
    if stale:
        parts.append("stale Part A input: " + _head(f"{k} ({evidence[k]})" for k in stale))
    if mism:
        parts.append("mismatched: " + _head(mism))
    if index_diffs:
        parts.append("index: " + _head(index_diffs))
    r1 = _row("A2 tucks = clear_tucks.csv",
              f"{len(ct)} tucks in {ct['trial_key'].nunique()} trials (clear_tucks.csv), onsets within "
              f"{TUCK_TOL_S:.4f} s; stale Part A inputs listed",
              f"{len(ev)} tucks in {ev['trial_key'].nunique()} trials; {n_equal}/{len(universe)} trials equal to "
              f"clear_tucks.csv; {len(stale)} stale Part A input; {len(mism)} mismatched; "
              f"{len(index_diffs)} index-field differences",
              not (mism or index_diffs), True, "; ".join(parts))
    r1["stale_keys"] = stale
    m = trials[trials["trial_key"].isin(universe)].set_index("trial_key")["tuck_onset"].fillna(False).astype(bool)
    s = tuck_summary.drop_duplicates("trial_key").set_index("trial_key")["tucked_onset"].astype(bool)
    s = s.reindex(m.index)
    diff = m.index[(m != s).to_numpy() | s.isna().to_numpy()]
    r2 = _row("A2 tuck_onset = trial_tuck_summary.csv", "tuck_onset equal on every shared trial",
              f"{len(diff)} of {len(m)} trials differ", len(diff) == 0, True, _head(diff))
    return [r1, r2]


def odor_duration_table(trials: pd.DataFrame) -> pd.DataFrame:
    nominal = trials["cohort"].map(lambda c: cd.COHORTS[c].odor_s)
    off = (pd.to_numeric(trials["odor_dur_s"], errors="coerce") - nominal).abs() > 0.5
    g = trials.assign(_off=off).groupby(["cohort", "odor"], sort=False)
    return g.agg(n_trials=("_off", "size"), n_off_nominal=("_off", "sum")).astype(int).reset_index()


def day_window_table(meta: dict) -> pd.DataFrame:
    parts = []
    for name, c in meta.get("cohorts", {}).items():
        d = pd.DataFrame(c.get("day_window") or [])
        if len(d):
            parts.append(d.assign(cohort=name))
    if not parts:
        return pd.DataFrame(columns=["cohort"])
    out = pd.concat(parts, ignore_index=True)
    return out[["cohort"] + [c for c in out.columns if c != "cohort"]]


def _cell_counts(df: pd.DataFrame) -> dict:
    ab = df[df["has_abdomen"].fillna(False).astype(bool)]
    return dict(n_trials=len(df), n_flies=int(df["fly_id"].nunique()), n_trials_abdomen=len(ab),
                n_flies_abdomen=int(ab["fly_id"].nunique()))


def _underpowered(c: dict) -> bool:
    return c["n_flies_abdomen"] < FLY_FLOOR or c["n_trials_abdomen"] < TRIAL_FLOOR


def _odor_order(odors) -> list:
    known = [o for o in cd.ODOR_LABELS if o in set(odors)]
    return known + sorted(set(odors) - set(known))


def qc_counts(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cohort, phase), g in trials.groupby(["cohort", "phase"], sort=False):
        for odor in _odor_order(g["odor"].unique()):
            h = g[g["odor"] == odor]
            c = _cell_counts(h)
            label = h["odor_label"].dropna().iloc[0] if "odor_label" in h and h["odor_label"].notna().any() \
                else cd.ODOR_LABELS.get(odor, odor)
            rows.append(dict(cohort=cohort, phase=phase, odor=odor, odor_label=label, **c,
                             n_scored=int(h["score"].notna().sum()) if "score" in h else 0,
                             underpowered=_underpowered(c)))
    cols = ["cohort", "phase", "odor", "odor_label", "n_trials", "n_flies", "n_trials_abdomen",
            "n_flies_abdomen", "n_scored", "underpowered"]
    return pd.DataFrame(rows, columns=cols)


def set_counts(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for which in cd.SENSITIVITY_SETS:
        sub = trials[cd.sensitivity_set_mask(trials, which)]
        for odor in [*_odor_order(sub["odor"].unique()), "all odors"]:
            h = sub if odor == "all odors" else sub[sub["odor"] == odor]
            c = _cell_counts(h)
            rows.append(dict(set=which, odor=odor, **c, underpowered=_underpowered(c)))
    return pd.DataFrame(rows, columns=["set", "odor", "n_trials", "n_flies", "n_trials_abdomen",
                                       "n_flies_abdomen", "underpowered"])


def qc_totals(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per cohort × phase (first-seen order), then an ``all`` / ``all`` row: trials and flies, with and
    without abdomen tracking (each fly counted once), and the starvation levels present (``starve_h``, h)."""
    groups = [*trials.groupby(["cohort", "phase"], sort=False), (("all", "all"), trials)]
    rows = []
    for (cohort, phase), g in groups:
        levels = sorted(pd.to_numeric(g["starve_h"], errors="coerce").dropna().unique()) if "starve_h" in g else []
        rows.append(dict(cohort=cohort, phase=phase, **_cell_counts(g), starve_h=", ".join(f"{h:g}" for h in levels)))
    return pd.DataFrame(rows, columns=["cohort", "phase", "n_trials", "n_flies", "n_trials_abdomen",
                                       "n_flies_abdomen", "starve_h"])


def qc_title(counts: pd.DataFrame) -> str:
    k = int((~counts["underpowered"].astype(bool)).sum())
    return (f"{k} of {len(counts)} cohort × phase × odor cells reach {FLY_FLOOR} flies and {TRIAL_FLOOR} "
            "trials with abdomen tracking")


_SENSITIVITY_RE = re.compile(r"(?:^|[-_ ])sensitivity", re.IGNORECASE)        # as phase_terms.is_sensitivity
_PHASE_WORDS = {True: {"pretest": "Pre-exposure", "testing": "Post-exposure"},
                False: {"pretest": "pre-test", "testing": "post-training test"}}


def _phase_label(cohort: str, phase: str) -> str:
    """A phase's display name. *-Sensitivity-* cohorts say Pre-exposure / Post-exposure (the user's wording,
    2026-10-28, written out from ``scripts/analysis/phase_terms.py``: src must not import scripts); light-trained
    cohorts keep pre-test / post-training test. CSVs keep the phase codes."""
    c = cd.COHORTS.get(cohort)
    sens = c is not None and all(_SENSITIVITY_RE.search(d) for d in c.datasets)
    return _PHASE_WORDS[sens].get(phase, phase)


def _panel_note(cohort: str, t) -> str:
    """A panel's n: ``"<t> trials, <f> flies"``, then ``day window`` and, for a cohort that spans several
    starvation levels, the levels present (e.g. ``12, 18 h of 6–30 h``)."""
    note = f"{int(t.n_trials)} trials, {int(t.n_flies)} flies"
    c = cd.COHORTS.get(cohort)
    if c is None:
        return note
    if c.day_window:
        note += " · day window"
    levels = sorted({cd.starve_h_of(d) for d in c.datasets})
    if len(levels) > 1 and isinstance(t.starve_h, str) and t.starve_h:
        note += f" · {t.starve_h} h of {levels[0]:g}–{levels[-1]:g} h"
    return note


def plot_qc(counts: pd.DataFrame, path, *, totals: pd.DataFrame | None = None, day_window=None) -> Path:
    """Coverage per cohort × phase × odor (§8 acceptance 7). ``totals`` (``qc_totals``) adds each panel's n trials
    and flies and the overall n to the subtitle; ``day_window`` = (start, end) of the first-pre-test window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cohorts = list(dict.fromkeys(counts["cohort"]))
    phases = list(dict.fromkeys(counts["phase"]))
    odors = _odor_order(counts["odor"].unique())
    tot = {} if totals is None else {(r.cohort, r.phase): r for r in totals.itertuples(index=False)}
    fig, axes = plt.subplots(len(cohorts), len(phases), squeeze=False, sharex=True,
                             figsize=(6.9 * len(phases) + 0.4, len(cohorts) * (0.42 * len(odors) + 0.95) + 2.6))
    labels = []                                                       # (axes, bar end, direct label)
    for i, cohort in enumerate(cohorts):
        base = fs.GROUP.get(cohort, fs.CATEGORICAL[0])
        name = cd.COHORTS[cohort].label if cohort in cd.COHORTS else cohort
        for j, phase in enumerate(phases):
            ax = axes[i, j]
            fs.style_axes(ax)
            ax.yaxis.grid(False)                                      # horizontal bars: grid along the counts
            ax.xaxis.grid(True, color=fs.GRID, lw=0.6)
            ax.set_title(f"{name} · {_phase_label(cohort, phase)}", loc="left", fontsize=10.5, color=fs.TEXT, fontweight="bold", pad=17)
            if (cohort, phase) in tot:
                ax.annotate(_panel_note(cohort, tot[(cohort, phase)]), (0, 1), xycoords="axes fraction",
                            xytext=(0, 3), textcoords="offset points", ha="left", va="bottom",
                            fontsize=fs.FONT_MIN, color=fs.TEXT2)
            if i == len(cohorts) - 1:
                ax.set_xlabel("trials", color=fs.TEXT2, fontsize=fs.FONT_MIN)
            cell = counts[(counts["cohort"] == cohort) & (counts["phase"] == phase)].set_index("odor")
            if cell.empty:
                ax.text(0.5, 0.5, f"no {_phase_label(cohort, phase)} in this cohort", ha="center", va="center",
                        transform=ax.transAxes, color=fs.TEXT2, fontsize=fs.FONT_MIN)
                ax.set_yticks([])
                continue
            for y, odor in enumerate(odors):
                if odor not in cell.index:                            # an odor this cohort never ran
                    ax.annotate("no trials", (0, y), xytext=(4, 0), textcoords="offset points", va="center",
                                ha="left", fontsize=fs.FONT_MIN, color=fs.TEXT2).set_in_layout(False)
                    continue
                r = cell.loc[odor]
                low = bool(r["underpowered"])
                col = fs.NULL if low else base
                ax.barh(y, r["n_trials"], color=col, alpha=0.35, height=0.7)
                ax.barh(y, r["n_trials_abdomen"], color=col, height=0.7)
                txt = (f"underpowered (n = {int(r['n_trials_abdomen'])} trials, {int(r['n_flies_abdomen'])} flies)"
                       if low else f"{int(r['n_trials_abdomen'])} trials (abdomen), {int(r['n_flies_abdomen'])} flies")
                lab = ax.annotate(txt, (float(r["n_trials"]), y), xytext=(4, 0), textcoords="offset points",
                                  va="center", ha="left", fontsize=fs.FONT_MIN, color=fs.TEXT)
                lab.set_in_layout(False)                              # fitted inside the panel below
                labels.append((ax, float(r["n_trials"]), lab))
            ax.set_yticks(range(len(odors)), [cd.ODOR_LABELS.get(o, o) for o in odors], fontsize=fs.FONT_MIN)
            ax.set_ylim(len(odors) - 0.5, -0.5)                       # first odor on top; every tick inside
    from matplotlib.legend_handler import HandlerTuple
    # the key is drawn in the marks' own colours: per cohort a light (all trials) + solid (abdomen) pair; grey is
    # only ever "underpowered" (fs.NULL), as on the bars
    handles = [(Patch(facecolor=fs.GROUP.get(c, fs.CATEGORICAL[0]), alpha=0.35),
                Patch(facecolor=fs.GROUP.get(c, fs.CATEGORICAL[0]))) for c in cohorts]
    names = [cd.COHORTS[c].label if c in cd.COHORTS else c for c in cohorts]
    handles.append(Patch(facecolor=fs.NULL))
    names.append(f"underpowered (< {FLY_FLOOR} flies or < {TRIAL_FLOOR} trials with abdomen)")
    every = tot.get(("all", "all"))
    n_txt = (f"n = {int(every.n_trials)} trials ({int(every.n_trials_abdomen)} with abdomen tracking) from "
             f"{int(every.n_flies)} flies." if every is not None else
             f"n = {int(counts['n_trials'].sum())} trials, {int(counts['n_trials_abdomen'].sum())} with abdomen "
             "tracking.")
    windowed = any(cd.COHORTS[c].day_window for c in cohorts if c in cd.COHORTS)
    dw = (f'"day window" = flies whose first Pre-exposure trial started {day_window[0]}–{day_window[1]}. '
          if day_window is not None and windowed else "")
    sub = ("Bars: trials per cohort, phase and odor; colour = cohort, light = all trials, solid = trials with "
           f"abdomen tracking, grey = underpowered (< {FLY_FLOOR} flies or < {TRIAL_FLOOR} trials with abdomen "
           "tracking). Unflagged flies; light-only, training and exposure-block trials left out. " + dw + n_txt)
    fs.figure_header(fig, qc_title(counts), sub)
    h = fig.get_figheight()
    y_leg = 0.945 - 0.55 / h                                          # just under the 3-line subtitle
    fig.legend(handles=handles, labels=names, loc="upper right", bbox_to_anchor=(0.995, y_leg), ncol=len(handles),
               frameon=False, fontsize=fs.FONT_MIN, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               title="light tint = all trials, full colour = trials with abdomen tracking",
               title_fontsize=fs.FONT_MIN)
    fig.tight_layout(rect=(0, 0, 1, y_leg - 0.35 / h))
    fig.canvas.draw()                                                 # widen the shared x-axis so labels fit
    rend = fig.canvas.get_renderer()
    gap = 4 * fig.dpi / 72 + 4
    xmax = max(1.0, float(counts["n_trials"].max())) * 1.05
    for ax, n, lab in labels:
        aw = ax.get_window_extent(rend).width
        w = lab.get_window_extent(rend).width + gap
        if w < aw:
            xmax = max(xmax, n * aw / (aw - w))
    axes[0, 0].set_xlim(0, xmax)
    return fs.save(fig, path)
