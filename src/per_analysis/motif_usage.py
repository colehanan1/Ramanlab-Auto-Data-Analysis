"""P: motif usage statistics (spec section 13).

The primary question, and the only confirmatory test of the branch: for each *stable*
motif, is its usage in the first 3 s of odor, ``[0, 3) s``, different from its usage in
the 3 s before, ``[-3, 0) s``, within fly (fly-level sign flip of the per-trial
difference)?  Two primary families, each with one Holm across its rows: starved (Odor10sP
testing, trained and control pooled) and unstarved (the Sensitivity flies shown three ways,
user decision D1: ``pre`` = naive pre-test, ``post`` = post-exposure test, ``pooled`` =
both; one table, no set privileged, one Holm).  3Oct July is its own exploratory family
(ruling R5: its batches are nested in group and the real data arrive in Phase C); it gets
the same test but never joins a primary family.  Everything else is exploratory.

Never average an average: a cell's usage is the mean over all of its trials of each
trial's fraction of valid frames in the motif (sum over N); fly-level resampling appears
only inside tests and intervals.  A cell is estimated and tested only with at least
``MIN_FLIES`` flies and ``MIN_TRIALS`` trials; smaller cells keep their pooled means and are
labelled ``underpowered (n = F flies, N trials)``.

Windows come from the cohort's *nominal* odor duration (``cd.COHORTS[cohort].odor_s``),
never from the measured ``odor_dur_s`` (a paraffin click logs a one-frame window), and are
clipped to the usable range ``[EDGE_FRAMES, N_FRAMES - EDGE_FRAMES)``.

Contrasts, starved vs unstarved (exploratory), run once per Sensitivity set (D1) on
``cd.contrast_set_mask`` rows grouped by cohort, on shared odors only, with odor as a
stratum (per-odor rows and an odor-stratified pooled row, so a difference in odor mix alone
gives 0), and only the first 10 s of odor.  Every difference is side b minus side a
(unstarved minus starved; control minus trained).  Odor10sP's "before" is post-training, so a
``pre`` comparison is "starved, after training vs unstarved, naive".  3Oct July trained vs
control permutes whole batch folders (batch is nested in group) and reports the minimum
detectable difference of that test.

Holm in the transition table runs within family, as in the onset table.
"""
from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import motifs

PRIMARY_FAMILIES = ("starved", "unstarved")
MIN_FLIES = 8
MIN_TRIALS = 20
MIN_LABELLED_FRAC = 0.5
BIN_S = 0.25
WINDOWS = ("pre_3s", "before", "onset_0_3", "during", "after", "during_3_10")
CONTRAST_WINDOWS = ("before", "onset_0_3", "during_3_10")
TRANSITION_WINDOWS = {"before": (-7.75, 0.0), "odor": (0.0, 7.75)}
POOLED_ODORS = "all shared odors"
BATCH_NOTE = "batch-level permutation (batch-confounded)"
STATE_COLUMNS = ("state", "cohort", "sensitivity_set", "family")
SHIFT = "shift_onset_minus_before"
_BIN_FRAMES = int(round(BIN_S * cd.FPS))


# --- states ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class State:
    label: str
    cohort: str
    sensitivity_set: str | None
    family: str


def _cohort_label(c: str) -> str:
    return cd.COHORTS[c].label if c in cd.COHORTS else c


def states(trials: pd.DataFrame) -> list[tuple[State, pd.Series]]:
    """One (State, row mask) per state with at least one row.

    Order: Odor10sP; the Sensitivity sets in ``cd.SENSITIVITY_SETS`` order; 3Oct July; any
    other cohort alphabetically.  The masks overlap (``pooled`` = ``pre`` + ``post``), so
    callers loop over states and never treat them as a partition.
    """
    out: list[tuple[State, pd.Series]] = []

    def add(st: State, mask: pd.Series) -> None:
        if bool(mask.any()):
            out.append((st, mask))

    coh = trials["cohort"]
    add(State(_cohort_label("odor10sp"), "odor10sp", None, "starved"), coh == "odor10sp")
    for which in cd.SENSITIVITY_SETS:
        add(State(cd.SENSITIVITY_SET_LABELS[which], "sensitivity", which, "unstarved"),
            cd.sensitivity_set_mask(trials, which))
    add(State(_cohort_label("3oct_july"), "3oct_july", None, "3oct_july"), coh == "3oct_july")
    for c in sorted(set(coh.unique()) - {"odor10sp", "sensitivity", "3oct_july"}):
        add(State(_cohort_label(c), c, None, c), coh == c)
    return out


def _state_cols(st: State) -> dict:
    return dict(state=st.label, cohort=st.cohort, sensitivity_set=st.sensitivity_set, family=st.family)


def floor_status(n_flies: int, n_trials: int) -> str:
    if n_flies < MIN_FLIES or n_trials < MIN_TRIALS:
        return f"underpowered (n = {n_flies} flies, {n_trials} trials)"
    return "ok"


# --- windows and per-trial usage --------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def window_masks(odor_s: float) -> dict[str, np.ndarray]:
    T = cd.T
    usable = np.zeros(cd.N_FRAMES, bool)
    usable[motifs.EDGE_FRAMES:cd.N_FRAMES - motifs.EDGE_FRAMES] = True
    names = np.array([cd.window_of(float(t), odor_s) for t in T])
    out = {"pre_3s": (T >= -3.0) & (T < 0.0), "during_3_10": (T >= 3.0) & (T < 10.0)}
    for w in ("before", "onset_0_3", "during", "after"):
        out[w] = names == w
    return {w: out[w] & usable for w in WINDOWS}


def window_usage(labels: np.ndarray, n_motifs: int, trials: pd.DataFrame) -> pd.DataFrame:
    """One row per trial x window: ``trial_row, window, n_frames, n_labelled, ok, m0 .. m{K-1}``."""
    labels = np.asarray(labels)
    cohort = trials["cohort"].to_numpy()
    mcols = [f"m{k}" for k in range(n_motifs)]
    frames = []
    for c in np.unique(cohort):
        rows = np.flatnonzero(cohort == c)
        masks = window_masks(float(cd.COHORTS[c].odor_s))
        for w in WINDOWS:
            m = masks[w]
            n_frames = int(m.sum())
            sub = labels[rows][:, m]
            n_lab = (sub >= 0).sum(axis=1)
            ok = (n_lab >= 1) & (n_lab >= MIN_LABELLED_FRAC * max(n_frames, 1)) & (n_frames > 0)
            u = motifs.trial_usage(labels[rows], n_motifs, m)
            u[~ok] = np.nan
            df = pd.DataFrame(u, columns=mcols)
            df.insert(0, "ok", ok)
            df.insert(0, "n_labelled", n_lab.astype(int))
            df.insert(0, "n_frames", n_frames)
            df.insert(0, "window", w)
            df.insert(0, "trial_row", rows)
            frames.append(df)
    wu = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["trial_row", "window", "n_frames", "n_labelled", "ok", *mcols])
    return wu.sort_values(["trial_row", "window"], kind="stable",
                          key=lambda s: s.map({w: i for i, w in enumerate(WINDOWS)}) if s.name == "window" else s
                          ).reset_index(drop=True)


def _matrices(wu: pd.DataFrame, n_trials: int, n_motifs: int) -> dict[str, np.ndarray]:
    """window -> (n_trials, n_motifs) usage, NaN where the trial's window is not ok."""
    mcols = [f"m{k}" for k in range(n_motifs)]
    out = {}
    for w in WINDOWS:
        sub = wu[wu["window"] == w]
        M = np.full((n_trials, n_motifs), np.nan)
        M[sub["trial_row"].to_numpy()] = sub[mcols].to_numpy(dtype=float)
        out[w] = M
    return out


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float("nan")


# --- primary test ------------------------------------------------------------------------------------
_ONSET_COLS = [*STATE_COLUMNS, "motif", "n_trials", "n_flies", "usage_pre", "usage_onset", "diff", "diff_lo",
               "diff_hi", "p", "status", "p_holm", "primary"]


def _holm_by_family(df: pd.DataFrame) -> np.ndarray:
    out = np.full(len(df), np.nan)
    fam = df["family"].to_numpy()
    p = df["p"].to_numpy(dtype=float)
    for f in pd.unique(fam):
        idx = np.flatnonzero(fam == f)
        out[idx] = fs.holm(p[idx])
    return out


def onset_vs_before(wu: pd.DataFrame, trials: pd.DataFrame, stable: Sequence[int], *, by: str | None = None,
                    n_perm: int = 5000, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Usage in ``onset_0_3`` minus ``pre_3s``, per state (x ``by``) x stable motif, within fly."""
    cols = list(_ONSET_COLS)
    if by:
        cols.insert(len(STATE_COLUMNS), by)
    stable = [int(m) for m in stable]
    if not stable or wu.empty:
        return pd.DataFrame(columns=cols)
    n_motifs = max(int(c[1:]) for c in wu.columns if c[0] == "m" and c[1:].isdigit()) + 1
    mats = _matrices(wu, len(trials), n_motifs)
    pre, onset = mats["pre_3s"], mats["onset_0_3"]
    fly = trials["fly_id"].to_numpy()
    rows = []
    for st, mask in states(trials):
        idx = np.flatnonzero(mask.to_numpy())
        groups = [(None, idx)]
        if by:
            vals = trials[by].to_numpy()[idx]
            groups = [(v, idx[vals == v]) for v in sorted(pd.unique(vals))]
        for v, sub in groups:
            for m in stable:
                both = sub[np.isfinite(pre[sub, m]) & np.isfinite(onset[sub, m])]
                d = onset[both, m] - pre[both, m]
                fl = fly[both]
                nf = len(np.unique(fl))
                status = floor_status(nf, len(both))
                rec = dict(_state_cols(st))
                if by:
                    rec[by] = v
                rec.update(motif=m, n_trials=len(both), n_flies=nf, usage_pre=_nanmean(pre[both, m]),
                           usage_onset=_nanmean(onset[both, m]), diff=_nanmean(d), status=status,
                           diff_lo=np.nan, diff_hi=np.nan, p=np.nan)
                if status == "ok":
                    rec["diff_lo"], rec["diff_hi"] = fs.hier_ci(d, fl, n_boot=n_boot, seed=seed)
                    rec["p"] = fs.fly_sign_flip(d, fl, n_perm=n_perm, seed=seed)
                rec["primary"] = by is None and st.family in PRIMARY_FAMILIES
                rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["p_holm"] = _holm_by_family(df)
    return df[cols]


def usage_by_window(wu: pd.DataFrame, trials: pd.DataFrame, n_motifs: int, *, n_boot: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """Descriptive pooled usage per state x group x odor (+ "all") x window x motif."""
    mats = _matrices(wu, len(trials), n_motifs)
    fly = trials["fly_id"].to_numpy()
    grp = trials["group"].to_numpy()
    odor = trials["odor"].to_numpy()
    rows = []
    for st, mask in states(trials):
        idx = np.flatnonzero(mask.to_numpy())
        for g in sorted(pd.unique(grp[idx])):
            ig = idx[grp[idx] == g]
            for o in ["all", *sorted(pd.unique(odor[ig]))]:
                io = ig if o == "all" else ig[odor[ig] == o]
                for w in WINDOWS:
                    M = mats[w][io]
                    ok = np.isfinite(M).any(axis=1)
                    if not ok.any():
                        continue
                    Mo, fo = M[ok], fly[io][ok]
                    nf = len(np.unique(fo))
                    status = floor_status(nf, len(Mo))
                    boot = (fs.hier_bootstrap(Mo, fo, n_boot=n_boot, seed=seed) if status == "ok" else None)
                    for m in range(n_motifs):
                        rec = dict(_state_cols(st), group=g, odor=o, window=w, motif=m,
                                   usage=_nanmean(Mo[:, m]), lo=np.nan, hi=np.nan, n_trials=len(Mo), n_flies=nf,
                                   status=status)
                        if boot is not None:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", RuntimeWarning)
                                rec["lo"], rec["hi"] = np.nanpercentile(boot[:, m], [2.5, 97.5])
                        rows.append(rec)
    cols = [*STATE_COLUMNS, "group", "odor", "window", "motif", "usage", "lo", "hi", "n_trials", "n_flies", "status"]
    return pd.DataFrame(rows, columns=cols)


# --- contrasts ---------------------------------------------------------------------------------------
def odor_stratified_stat(odor_codes: np.ndarray, n_odors: int) -> Callable[[np.ndarray, np.ndarray], float]:
    """``stat(values, is_b)``: mean over odors of (mean of side b - mean of side a) within the odor."""
    codes = np.asarray(odor_codes, dtype=np.int64)

    def stat(values, is_b) -> float:
        x = np.asarray(values, dtype=float)
        b = np.asarray(is_b, dtype=bool)
        fin = np.isfinite(x)
        xv = np.where(fin, x, 0.0)
        fb, fa = (fin & b).astype(float), (fin & ~b).astype(float)
        sb = np.bincount(codes, weights=xv * fb, minlength=n_odors)
        sa = np.bincount(codes, weights=xv * fa, minlength=n_odors)
        nb = np.bincount(codes, weights=fb, minlength=n_odors)
        na = np.bincount(codes, weights=fa, minlength=n_odors)
        keep = (nb > 0) & (na > 0)
        if not keep.any():
            return float("nan")
        return float(np.mean(sb[keep] / nb[keep] - sa[keep] / na[keep]))
    return stat


def mdd_batch(values, units, labels, *, stat=None, n_perm: int = 1000, seed: int = 0,
              alpha: float = 0.05) -> float:
    """Smallest shift d >= 0 of side a's values for which the permutation test gives p < alpha.

    Side a is the first sorted label.  The observed statistic is first removed (added to side
    a's values), so the statistic is 0 and a shift d moves it by -d.
    """
    x = np.asarray(values, dtype=float)
    lab = np.asarray(labels)
    levels = np.unique(lab)
    is_b = lab == levels[1]
    obs = float(stat(x, is_b)) if stat is not None else _nanmean(x[is_b]) - _nanmean(x[~is_b])
    if not np.isfinite(obs):
        return float("nan")
    base = np.where(is_b, x, x + obs)

    def p(shift: float) -> float:
        return fs.fly_perm_test(np.where(is_b, base, base + shift), units, labels, stat=stat, n_perm=n_perm,
                                seed=seed)

    fin = x[np.isfinite(x)]
    sd = float(np.std(fin)) if fin.size else 0.0
    hi = 10.0 * sd if sd > 0 else 1.0
    for _ in range(7):
        if p(hi) < alpha:
            break
        hi *= 2.0
    else:
        return float("inf")
    lo = 0.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if p(mid) < alpha:
            hi = mid
        else:
            lo = mid
    return float(hi)


def _pct(draws: np.ndarray) -> tuple[float, float]:
    draws = draws[np.isfinite(draws)]
    if not draws.size:
        return float("nan"), float("nan")
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def _contrast_cell(va, fa, ua, oa, vb, fb, ub, ob, shared, *, pooled, perm_unit, n_perm, n_boot, n_perm_mdd, seed,
                   want_mdd) -> dict:
    """One comparison x odor x window x motif cell; values are already finite."""
    n_a, n_b = len(va), len(vb)
    rec = dict(usage_a=_nanmean(va), usage_b=_nanmean(vb), n_trials_a=n_a, n_trials_b=n_b,
               n_flies_a=len(np.unique(fa)), n_flies_b=len(np.unique(fb)))
    rec["diff"] = np.nan
    rec.update(diff_lo=np.nan, diff_hi=np.nan, p=np.nan, mdd=np.nan)
    codes_map = {o: i for i, o in enumerate(shared)}
    ca = np.array([codes_map[o] for o in oa], dtype=np.int64)
    cb = np.array([codes_map[o] for o in ob], dtype=np.int64)
    n_od = len(shared)
    stat = odor_stratified_stat(np.concatenate([ca, cb]), n_od) if pooled else None
    vals = np.concatenate([va, vb])
    is_b = np.concatenate([np.zeros(n_a, bool), np.ones(n_b, bool)])
    if pooled:
        rec["diff"] = stat(vals, is_b)
    else:
        rec["diff"] = rec["usage_b"] - rec["usage_a"]
    nf = min(rec["n_flies_a"], rec["n_flies_b"])
    nt = min(n_a, n_b)
    rec["status"] = floor_status(nf, nt)
    if rec["status"] != "ok":
        return rec
    units = np.concatenate([ua, ub])
    labels = np.where(is_b, "b", "a")
    rec["p"] = fs.fly_perm_test(vals, units, labels, stat=stat, n_perm=n_perm, seed=seed)
    if pooled:
        def mat(v, c):
            m = np.full((len(v), n_od), np.nan)
            m[np.arange(len(v)), c] = v
            return m
        ba = fs.hier_bootstrap(mat(va, ca), fa, n_boot=n_boot, seed=seed)
        bb = fs.hier_bootstrap(mat(vb, cb), fb, n_boot=n_boot, seed=seed + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            draws = np.nanmean(bb - ba, axis=1)
    else:
        draws = (fs.hier_bootstrap(vb, fb, n_boot=n_boot, seed=seed + 1)
                 - fs.hier_bootstrap(va, fa, n_boot=n_boot, seed=seed))
    rec["diff_lo"], rec["diff_hi"] = _pct(draws)
    if want_mdd and pooled:
        rec["mdd"] = mdd_batch(vals, units, labels, stat=stat, n_perm=n_perm_mdd, seed=seed)
    return rec


_CONTRAST_COLS = ["comparison", "sensitivity_set", "side_a", "side_b", "odor", "window", "motif", "usage_a",
                  "usage_b", "diff", "diff_lo", "diff_hi", "p", "p_holm", "n_trials_a", "n_flies_a", "n_batches_a",
                  "n_trials_b", "n_flies_b", "n_batches_b", "status", "perm_unit", "mdd", "note"]


def contrasts(wu: pd.DataFrame, trials: pd.DataFrame, n_motifs: int, *, n_perm: int = 5000, n_boot: int = 2000,
              n_perm_mdd: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Starved vs unstarved (three Sensitivity sets), control-only check, and trained vs control."""
    mats = _matrices(wu, len(trials), n_motifs)
    mats[SHIFT] = mats["onset_0_3"] - mats["before"]
    windows = (*CONTRAST_WINDOWS, SHIFT)
    cohort = trials["cohort"].to_numpy()
    group = trials["group"].to_numpy()
    odor = trials["odor"].to_numpy()
    fly = trials["fly_id"].to_numpy()
    batch_unit = (trials["dataset"].astype(str) + "/" + trials["batch"].astype(str)).to_numpy()
    starved = [c for c in ("odor10sp", "3oct_july") if (cohort == c).any()]

    specs = []                                   # (comparison, set, a_idx, b_idx, side_a, side_b, batch_level)
    for c in starved:
        for which in cd.SENSITIVITY_SETS:
            cm = cd.contrast_set_mask(trials, which).to_numpy()
            b_idx = np.flatnonzero(cm & (cohort == "sensitivity"))
            a_idx = np.flatnonzero(cm & (cohort == c))
            specs.append((f"{c}_vs_unstarved", which, a_idx, b_idx, _cohort_label(c),
                          cd.SENSITIVITY_SET_LABELS[which], False))
            if c == "odor10sp":
                specs.append(("odor10sp_control_vs_unstarved", which, np.flatnonzero(cm & (cohort == c)
                                                                                    & (group == "control")),
                              b_idx, _cohort_label(c) + " (control only)", cd.SENSITIVITY_SET_LABELS[which], False))
    for c in starved:
        cm = cd.contrast_set_mask(trials, "post").to_numpy() & (cohort == c)
        specs.append((f"trained_vs_control · {c}", "", np.flatnonzero(cm & (group == "trained")),
                      np.flatnonzero(cm & (group == "control")), f"{_cohort_label(c)}, trained",
                      f"{_cohort_label(c)}, control", c == "3oct_july"))

    rows = []
    for comp, which, a_idx, b_idx, side_a, side_b, batch_level in specs:
        shared = sorted(set(odor[a_idx]) & set(odor[b_idx]))
        if not shared:
            continue
        for o in [*shared, POOLED_ODORS]:
            pooled = o == POOLED_ODORS
            sa = a_idx[np.isin(odor[a_idx], shared if pooled else [o])]
            sb = b_idx[np.isin(odor[b_idx], shared if pooled else [o])]
            for w in windows:
                for m in range(n_motifs):
                    keep_a = sa[np.isfinite(mats[w][sa, m])]
                    keep_b = sb[np.isfinite(mats[w][sb, m])]
                    rec = _contrast_cell(
                        mats[w][keep_a, m], fly[keep_a], batch_unit[keep_a] if batch_level else fly[keep_a],
                        odor[keep_a], mats[w][keep_b, m], fly[keep_b],
                        batch_unit[keep_b] if batch_level else fly[keep_b], odor[keep_b], shared,
                        pooled=pooled, perm_unit="batch" if batch_level else "fly", n_perm=n_perm, n_boot=n_boot,
                        n_perm_mdd=n_perm_mdd, seed=seed, want_mdd=batch_level)
                    rec.update(comparison=comp, sensitivity_set=which, side_a=side_a, side_b=side_b, odor=o,
                               window=w, motif=m, perm_unit="batch" if batch_level else "fly",
                               n_batches_a=len(np.unique(batch_unit[keep_a])),
                               n_batches_b=len(np.unique(batch_unit[keep_b])),
                               note=BATCH_NOTE if batch_level else "")
                    rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=_CONTRAST_COLS)
    df["p_holm"] = fs.holm(df["p"].to_numpy(dtype=float))
    return df[_CONTRAST_COLS]


# --- transitions -----------------------------------------------------------------------------------------
def _transition_counts(labels: np.ndarray, rows: np.ndarray, n_motifs: int) -> dict[str, np.ndarray]:
    """window -> (len(rows), K, K) counts of touching run pairs, by the second run's first frame."""
    out = {w: np.zeros((len(rows), n_motifs, n_motifs)) for w in TRANSITION_WINDOWS}
    runs = motifs.run_table(labels[rows], rows=np.arange(len(rows)))
    if runs.empty:
        return out
    runs = runs.sort_values(["trial_row", "start"], kind="stable")
    same = runs["trial_row"].to_numpy()[1:] == runs["trial_row"].to_numpy()[:-1]
    touch = same & (runs["start"].to_numpy()[1:] == runs["stop"].to_numpy()[:-1])
    i = np.flatnonzero(touch)
    tr = runs["trial_row"].to_numpy()[i + 1]
    frm = runs["motif"].to_numpy()[i]
    to = runs["motif"].to_numpy()[i + 1]
    t0 = runs["onset_s"].to_numpy()[i + 1]
    for w, (lo, hi) in TRANSITION_WINDOWS.items():
        sel = (t0 >= lo) & (t0 < hi)
        np.add.at(out[w], (tr[sel], frm[sel], to[sel]), 1.0)
    return out


def _tv_stat(Bt: np.ndarray, Ot: np.ndarray) -> np.ndarray:
    """(draws, K, K) before and odor counts -> stat per draw: 1/2 sum_i w_i sum_j |P_odor - P_before|."""
    rb, ro = Bt.sum(axis=2, keepdims=True), Ot.sum(axis=2, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        Pb = np.where(rb > 0, Bt / rb, 0.0)
        Po = np.where(ro > 0, Ot / ro, 0.0)
    tot = (rb + ro)[..., 0]
    allt = tot.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(allt > 0, tot / allt, 0.0)
    stat = 0.5 * (w * np.abs(Po - Pb).sum(axis=2)).sum(axis=1)
    return np.where(allt[:, 0] > 0, stat, np.nan)


def transitions(labels: np.ndarray, trials: pd.DataFrame, n_motifs: int, *, n_perm: int = 2000,
                seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(counts and probabilities per window, omnibus before-vs-odor test per state)."""
    labels = np.asarray(labels)
    fly = trials["fly_id"].to_numpy()
    K = n_motifs
    crow, trow = [], []
    for st, mask in states(trials):
        idx = np.flatnonzero(mask.to_numpy())
        cnt = _transition_counts(labels, idx, K)
        for w in TRANSITION_WINDOWS:
            tot = cnt[w].sum(axis=0)
            rs = tot.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                prob = np.where(rs > 0, tot / rs, 0.0)
            for i in range(K):
                for j in range(K):
                    crow.append(dict(_state_cols(st), window=w, from_motif=i, to_motif=j, count=int(tot[i, j]),
                                     prob=float(prob[i, j])))
        uf, inv = np.unique(fly[idx].astype(str), return_inverse=True)
        F = len(uf)
        Cb = np.zeros((F, K, K))
        Co = np.zeros((F, K, K))
        np.add.at(Cb, inv, cnt["before"])
        np.add.at(Co, inv, cnt["odor"])
        Bobs, Oobs = Cb.sum(axis=0)[None], Co.sum(axis=0)[None]
        stat = float(_tv_stat(Bobs, Oobs)[0])
        status = floor_status(F, len(idx))
        rec = dict(_state_cols(st), n_transitions_before=int(Bobs.sum()), n_transitions_odor=int(Oobs.sum()),
                   n_trials=len(idx), n_flies=F, stat=stat, null_median=np.nan, p=np.nan, status=status)
        if status == "ok" and np.isfinite(stat):
            rng = np.random.default_rng(seed)
            S = rng.integers(0, 2, size=(n_perm, F)).astype(float)
            D = (Co - Cb).reshape(F, -1)
            base = Cb.sum(axis=0).reshape(1, -1)
            tot = (Cb + Co).sum(axis=0).reshape(1, -1)
            null = []
            for a in range(0, n_perm, 500):
                B = (base + S[a:a + 500] @ D).reshape(-1, K, K)
                O = tot.reshape(1, K, K) - B
                null.append(_tv_stat(B, O))
            null = np.concatenate(null)
            rec["null_median"] = float(np.nanmedian(null))
            rec["p"] = float((1 + np.sum(null >= stat - 1e-12)) / (1 + n_perm))
        trow.append(rec)
    ccols = [*STATE_COLUMNS, "window", "from_motif", "to_motif", "count", "prob"]
    tcols = [*STATE_COLUMNS, "n_transitions_before", "n_transitions_odor", "n_trials", "n_flies", "stat",
             "null_median", "p", "status", "p_holm"]
    tests = pd.DataFrame(trow)
    if tests.empty:
        return pd.DataFrame(columns=ccols), pd.DataFrame(columns=tcols)
    tests["p_holm"] = _holm_by_family(tests)
    return pd.DataFrame(crow, columns=ccols), tests[tcols]


# --- usage over time ---------------------------------------------------------------------------------------
def usage_over_time(labels: np.ndarray, trials: pd.DataFrame, n_motifs: int, *, n_boot: int = 500,
                    seed: int = 0) -> pd.DataFrame:
    """Per state x motif x 0.25 s bin over the usable range; a trial counts in a bin when >= 50 % labelled."""
    labels = np.asarray(labels)
    a, b = motifs.EDGE_FRAMES, cd.N_FRAMES - motifs.EDGE_FRAMES
    nb = (b - a) // _BIN_FRAMES
    centres = cd.T[a] + (np.arange(nb) + 0.5) * BIN_S
    fly = trials["fly_id"].to_numpy()
    rows = []
    for st, mask in states(trials):
        idx = np.flatnonzero(mask.to_numpy())
        lab = labels[idx][:, a:b].reshape(len(idx), nb, _BIN_FRAMES)
        n_lab = (lab >= 0).sum(axis=2)
        valid = n_lab >= MIN_LABELLED_FRAC * _BIN_FRAMES
        fl = fly[idx]
        n_tr = valid.sum(axis=0)
        n_fl = np.array([len(np.unique(fl[valid[:, k]])) for k in range(nb)])
        for m in range(n_motifs):
            with np.errstate(invalid="ignore", divide="ignore"):
                U = np.where(valid, (lab == m).sum(axis=2) / np.where(n_lab > 0, n_lab, 1), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(U, axis=0)
                boot = fs.hier_bootstrap(U, fl, n_boot=n_boot, seed=seed)
                lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            fin = n_tr > 0
            df = pd.DataFrame(dict(_state_cols(st), motif=m, t_s=centres, usage=mean,
                                   lo=np.where(fin, lo, np.nan), hi=np.where(fin, hi, np.nan), n_trials=n_tr,
                                   n_flies=n_fl))
            rows.append(df)
    cols = [*STATE_COLUMNS, "motif", "t_s", "usage", "lo", "hi", "n_trials", "n_flies"]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)
