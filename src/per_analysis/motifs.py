"""P: unsupervised movement motifs - per-frame features.

Inputs (per trial, 40 fps, one value per frame): proboscis ``per_eu`` and
``per_speed`` (production tracking) and abdomen ``abd_bend_rel``, ``abd_dist``,
``tip_ap``, ``tip_dv``, ``abd_speed`` (geometry tables), as the shared data
layer delivers them.

Scaling: every input is robust-z scaled with the median and 1.4826 * MAD of
the fit cohorts' frames (``fit_norm``), clipped to +-``CLIP_Z`` (a tracking
glitch, or the tiny MAD of a resting proboscis, would otherwise give z of 50
and more).  Interior gaps of up to ``MAX_GAP_FRAMES`` are bridged linearly;
longer gaps stay NaN and make the frame invalid.

Features per input (11, so 77 in all): the log1p Morlet-wavelet amplitude at
10 log-spaced frequencies from 0.5 to 10 Hz, and a 5-frame centred rolling
median of z.  The wavelet is a complex Morlet with omega0 = 5, as in
MotionMapper (Berman et al. 2014): omega0 = 5 makes the wavelet's admissibility
error negligible (the mean of the Gaussian-windowed oscillation is ~1e-3 of its
peak) while keeping the frequency resolution (relative bandwidth 1/omega0 =
20 %) fine enough to separate the 1.4x-spaced bands.  Morlet kernels are numpy
(pywt is not installed).

Sampling, fit and assignment (Task 3).  The fit is blind to odor, cohort and
window: it sees only feature rows.  Frames are drawn fly-balanced (every fly
gives the same number of frames, so a fly with many trials does not dominate),
embedded with UMAP and clustered with HDBSCAN.  UMAP ``min_dist = 0`` packs
points of one behaviour tightly, which density clustering needs (B-SOiD,
Hsu & Yttri 2021).  HDBSCAN calls part of the sample noise; a random forest
trained on the non-noise points relabels every frame, noise included, so every
usable frame gets a motif.  Runs shorter than 200 ms (``MIN_RUN_FRAMES``) are
merged into the more probable neighbouring motif, or dropped when isolated.
A frame within ``EDGE_FRAMES`` (2.25 s, the e-folding time of the 0.5 Hz
wavelet) of either trace end or of any invalid run is never sampled, labelled
or counted: the zero-filled wavelet input rings that long on both sides of a
gap, exactly as at the trace ends.

Stability (Task 4).  A motif's stability is the median, over bootstrap refits
of the flies, of its Hungarian-matched Jaccard on the same evaluation frames.
A reference motif a refit does not reproduce scores 0, so a refit with fewer
(or no) motifs can only lower stability.  Motifs below ``STABLE_JACCARD``
(0.75) are flagged "unstable" in every table and figure, never dropped.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from scipy.signal import fftconvolve

from per_analysis import coupling_data as cd
from per_analysis import fig_style
from per_analysis import fly_stats as fs

INPUTS = ("per_eu", "per_speed", "abd_bend_rel", "abd_dist", "tip_ap", "tip_dv", "abd_speed")
FREQS_HZ = tuple(np.geomspace(0.5, 10.0, 10))
OMEGA0 = 5.0
SMOOTH_FRAMES = 5
MAX_GAP_FRAMES = 10
CHUNK_FRAMES = 10
CLIP_Z = 8.0
N_FEATURES = 77

EDGE_FRAMES = 90          # 2.25 s: e-folding time of the 0.5 Hz wavelet
MIN_RUN_FRAMES = 8        # 200 ms (spec section 13)
N_POINTS = 200_000
UMAP_KW = dict(n_neighbors=30, min_dist=0.0, n_components=2, metric="euclidean", low_memory=True)
MIN_CLUSTER_FRAC = 0.005
MIN_SAMPLES = 50
RF_KW = dict(n_estimators=100, min_samples_leaf=5)
CHUNK_TRIALS = 64
N_BOOT = 20
STABLE_JACCARD = 0.75
EVAL_PER_FLY = 2
HELDOUT_FRAC = 0.2
N_SHUFFLE_BOOT = 5
SCAN_GRID = tuple((f, m) for f in (0.0025, 0.005, 0.01) for m in (25, 50, 100))
PLANTED_STATES = ("rest", "PER out", "abdomen 2 Hz rhythm", "abdomen twitch")


def robust_scale(x: np.ndarray) -> tuple[float, float]:
    """(median, 1.4826 * MAD) of the finite values; SD, then 1.0, as fallbacks."""
    v = np.asarray(x, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    med = float(np.median(v))
    scale = 1.4826 * float(np.median(np.abs(v - med)))
    if scale < 1e-9:
        scale = float(np.std(v))
    if not scale >= 1e-9:
        scale = 1.0
    return med, scale


def fill_short_gaps(x: np.ndarray, max_gap: int = MAX_GAP_FRAMES) -> np.ndarray:
    """Linearly interpolate interior NaN runs of <= max_gap frames; others stay NaN."""
    y = np.array(x, dtype=float)
    bad = ~np.isfinite(y)
    if not bad.any():
        return y
    good = np.flatnonzero(~bad)
    if good.size == 0:
        return y
    d = np.diff(np.concatenate(([0], bad.astype(np.int8), [0])))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if a == 0 or b == len(y) or (b - a) > max_gap:
            continue
        y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
    return y


def _kernel(f: float, fps: float, omega0: float) -> np.ndarray:
    s = omega0 / (2 * np.pi * f)
    K = int(math.ceil(4 * s * fps))
    k = np.arange(-K, K + 1)
    env = np.exp(-((k / fps) ** 2) / (2 * s ** 2))
    psi = np.exp(1j * 2 * np.pi * f * k / fps) * env
    return psi / (0.5 * env.sum())


def morlet_amplitude(x: np.ndarray, fps: float = 40.0, freqs: Sequence[float] = FREQS_HZ,
                     omega0: float = OMEGA0) -> np.ndarray:
    """Morlet amplitude, shape (len(x), len(freqs)); unit sinusoid at f -> 1."""
    x = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0)
    kernels = [_kernel(f, fps, omega0) for f in freqs]
    pad = max((len(k) - 1) // 2 for k in kernels)
    xp = np.pad(x, pad, mode="reflect") if len(x) > 1 else np.pad(x, pad, mode="edge")
    out = np.empty((len(x), len(kernels)))
    for j, ker in enumerate(kernels):
        full = fftconvolve(xp, ker, mode="same")
        out[:, j] = np.abs(full[pad:pad + len(x)])
    return out


def fit_norm(traces: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """robust_scale of every finite value of each input (fit-cohort rows only)."""
    return {s: robust_scale(np.asarray(v)) for s, v in traces.items()}


def feature_names() -> list[str]:
    names = []
    for s in INPUTS:
        names += [f"{s}_amp_{f:.2f}Hz" for f in FREQS_HZ]
        names.append(f"{s}_smooth")
    return names


def trial_features(sig: Mapping[str, np.ndarray], norm: Mapping[str, tuple[float, float]],
                   fps: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """One trial's (X float32 (n_frames, 77), valid bool (n_frames,))."""
    cols = []
    valid = None
    for s in INPUTS:
        med, scale = norm[s]
        z = (fill_short_gaps(np.asarray(sig[s], dtype=float)) - med) / scale
        ok = np.isfinite(z)
        valid = ok if valid is None else valid & ok
        z = np.clip(z, -CLIP_Z, CLIP_Z)
        amp = np.log1p(morlet_amplitude(z, fps))
        sm = pd.Series(z).rolling(SMOOTH_FRAMES, center=True, min_periods=1).median().to_numpy()
        cols.append(amp)
        cols.append(sm[:, None])
    X = np.concatenate(cols, axis=1).astype(np.float32)
    X[~valid] = np.nan
    return X, valid


def chunk_shuffle(sig: Mapping[str, np.ndarray], chunk: int = CHUNK_FRAMES, *,
                  rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Permute whole ``chunk``-frame blocks of each row, identically for every signal."""
    first = next(iter(sig.values()))
    n, nf = np.asarray(first).shape
    nc = nf // chunk
    out = {k: np.array(v, copy=True) for k, v in sig.items()}
    for i in range(n):
        perm = rng.permutation(nc)
        idx = np.concatenate([np.arange(c * chunk, (c + 1) * chunk) for c in perm]) if nc else np.array([], int)
        for k, v in sig.items():
            out[k][i, :nc * chunk] = np.asarray(v)[i, idx]
    return out


# --------------------------------------------------------------------------
# Task 3: sample, fit, assign
# --------------------------------------------------------------------------

def usable_mask(valid: np.ndarray, edge: int = EDGE_FRAMES) -> np.ndarray:
    """``valid`` eroded by ``edge`` frames around every False run and both trace ends."""
    v = np.asarray(valid, dtype=bool)
    shape = (1,) * (v.ndim - 1) + (2 * edge + 1,)
    return binary_erosion(v, structure=np.ones(shape, bool), border_value=0)


def stack_features(sig: Mapping[str, np.ndarray], norm: Mapping[str, tuple[float, float]],
                   fps: float = 40.0, *, return_valid: bool = False):
    """``trial_features`` on every row: (feats (N, n_frames, 77), usable[, valid])."""
    n = np.asarray(sig[INPUTS[0]]).shape[0]
    feats = valid = None
    for i in range(n):
        X, v = trial_features({k: np.asarray(sig[k])[i] for k in INPUTS}, norm, fps)
        if feats is None:
            feats = np.empty((n,) + X.shape, np.float32)
            valid = np.empty((n, X.shape[0]), bool)
        feats[i] = X
        valid[i] = v
    if feats is None:
        feats = np.empty((0, 0, N_FEATURES), np.float32)
        valid = np.empty((0, 0), bool)
    usable = usable_mask(valid) if valid.size else valid
    return (feats, usable, valid) if return_valid else (feats, usable)


def fly_balanced_sample(trial_fly: np.ndarray, usable: np.ndarray, n_points: int, *,
                        rng: np.random.Generator, draws: Mapping[str, int] | None = None) -> np.ndarray:
    """(n, 2) int64 (trial_row, frame), every fly draw getting an equal share of usable frames."""
    trial_fly = np.asarray(trial_fly)
    usable = np.asarray(usable, dtype=bool)
    if draws is None:
        draws = {f: 1 for f in dict.fromkeys(trial_fly.tolist())}
    n_draws = int(sum(draws.values()))
    if n_draws == 0:
        return np.empty((0, 2), np.int64)
    share = n_points // n_draws
    nf = usable.shape[1]
    parts = []
    for fly, k in draws.items():
        rows = np.flatnonzero(trial_fly == fly)
        if k <= 0 or rows.size == 0:
            continue
        key = np.flatnonzero(usable[rows].ravel())          # flat index over (row, frame)
        if key.size == 0:
            continue
        need = int(k) * share
        take = min(need, key.size)
        pick = rng.permutation(key.size)[:take]
        if need > take:
            pick = np.concatenate([pick, rng.integers(0, key.size, need - take)])
        sel = key[pick]
        parts.append(np.stack([rows[sel // nf], sel % nf], axis=1))
    if not parts:
        return np.empty((0, 2), np.int64)
    idx = np.concatenate(parts).astype(np.int64)
    return idx[np.lexsort((idx[:, 1], idx[:, 0]))]


def _embed(X: np.ndarray, seed: int) -> np.ndarray:
    import umap
    return np.asarray(umap.UMAP(**UMAP_KW, random_state=seed).fit_transform(X), dtype=np.float32)


def _cluster(emb: np.ndarray, *, min_cluster_size: int, min_samples: int, workers: int) -> np.ndarray:
    import hdbscan
    return hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                           core_dist_n_jobs=workers).fit_predict(emb)


@dataclass
class MotifModel:
    rf: object
    embedding: np.ndarray
    cluster: np.ndarray
    n_motifs: int
    noise_frac: float
    oob_acc: float
    fit_s: float

    @property
    def degenerate(self) -> bool:
        return self.n_motifs < 2


def fit_motifs(X: np.ndarray, *, seed: int, workers: int = 4,
               min_cluster_frac: float = MIN_CLUSTER_FRAC, min_samples: int = MIN_SAMPLES,
               embedding: np.ndarray | None = None) -> MotifModel:
    """UMAP -> HDBSCAN -> random-forest relabeller on the sampled feature rows."""
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time()
    emb = _embed(X, seed) if embedding is None else np.asarray(embedding, dtype=np.float32)
    mcs = max(10, int(round(min_cluster_frac * len(X))))
    raw = np.asarray(_cluster(emb, min_cluster_size=mcs, min_samples=min_samples, workers=workers))
    ids = [int(c) for c in np.unique(raw) if c >= 0]
    sizes = {c: int((raw == c).sum()) for c in ids}
    order = sorted(ids, key=lambda c: (-sizes[c], c))
    cluster = np.full(len(raw), -1, np.int16)
    for new, c in enumerate(order):
        cluster[raw == c] = new
    k = len(order)
    noise = float((cluster < 0).mean()) if len(cluster) else float("nan")
    rf, oob = None, float("nan")
    if k >= 2:
        keep = cluster >= 0
        rf = RandomForestClassifier(**RF_KW, oob_score=True, n_jobs=workers, random_state=seed)
        rf.fit(X[keep], cluster[keep])
        oob = float(rf.oob_score_)
    return MotifModel(rf=rf, embedding=emb, cluster=cluster, n_motifs=k, noise_frac=noise,
                      oob_acc=oob, fit_s=time.time() - t0)


def predict_proba(model: MotifModel, X: np.ndarray) -> np.ndarray:
    if model.rf is None:
        return np.zeros((len(X), 0), np.float32)
    return model.rf.predict_proba(X).astype(np.float32)


def min_duration(labels: np.ndarray, proba: np.ndarray, min_frames: int = MIN_RUN_FRAMES) -> np.ndarray:
    """One trial: merge runs shorter than ``min_frames`` into the more probable touching neighbour."""
    lab = np.asarray(labels)
    out = lab.copy()
    runs: list[list[int]] = []                      # [start, stop, label]
    i, n = 0, len(lab)
    while i < n:
        if lab[i] < 0:
            i += 1
            continue
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        runs.append([i, j, int(lab[i])])
        i = j
    while True:
        short = [r for r in range(len(runs)) if runs[r][1] - runs[r][0] < min_frames]
        if not short:
            break
        r = min(short, key=lambda q: (runs[q][1] - runs[q][0], q))
        a, b, _ = runs[r]
        cands = []
        if r > 0 and runs[r - 1][1] == a:
            cands.append((0, r - 1))
        if r + 1 < len(runs) and runs[r + 1][0] == b:
            cands.append((1, r + 1))
        if not cands:
            del runs[r]
            continue

        def score(c):
            side, q = c
            m = runs[q][2]
            p = float(np.nanmean(proba[a:b, m])) if proba.shape[1] > m else 0.0
            return (p, runs[q][1] - runs[q][0], -side)
        side, q = max(cands, key=score)
        runs[r][2] = runs[q][2]
        # merge touching same-label runs around r
        if r + 1 < len(runs) and runs[r + 1][0] == runs[r][1] and runs[r + 1][2] == runs[r][2]:
            runs[r][1] = runs[r + 1][1]
            del runs[r + 1]
        if r > 0 and runs[r - 1][1] == runs[r][0] and runs[r - 1][2] == runs[r][2]:
            runs[r - 1][1] = runs[r][1]
            del runs[r]
    out[:] = -1
    for a, b, m in runs:
        out[a:b] = m
    return out


def label_trials(model: MotifModel, feats: np.ndarray, usable: np.ndarray, *,
                 min_frames: int = MIN_RUN_FRAMES, return_raw: bool = False, return_proba: bool = False):
    """Label every usable frame; -1 elsewhere.  Extras: raw argmax, then proba."""
    n, nf = usable.shape
    labels = np.full((n, nf), -1, np.int16)
    raw = np.full((n, nf), -1, np.int16)
    k = model.n_motifs if not model.degenerate else 0
    proba = np.full((n, nf, k), np.nan, np.float32)
    if k and usable.any():
        p = predict_proba(model, feats[usable])
        proba[usable] = p
        raw[usable] = p.argmax(1).astype(np.int16)
        for i in range(n):
            if (raw[i] >= 0).any():
                labels[i] = min_duration(raw[i], proba[i], min_frames)
    extras = []
    if return_raw:
        extras.append(raw)
    if return_proba:
        extras.append(proba)
    return (labels, *extras) if extras else labels


def run_table(labels: np.ndarray, proba: np.ndarray | None = None, *,
              rows: np.ndarray | None = None) -> pd.DataFrame:
    """One row per maximal run of a label >= 0."""
    labels = np.atleast_2d(labels)
    recs = []
    for i in range(labels.shape[0]):
        lab = labels[i]
        d = np.flatnonzero(np.diff(lab)) + 1
        starts = np.concatenate(([0], d))
        stops = np.concatenate((d, [len(lab)]))
        for a, b in zip(starts, stops):
            m = int(lab[a])
            if m < 0:
                continue
            mp = float(np.mean(proba[i, a:b, m])) if proba is not None else float("nan")
            recs.append((int(rows[i]) if rows is not None else i, m, int(a), int(b),
                         float(cd.T[a]), (b - a) / cd.FPS, mp))
    return pd.DataFrame(recs, columns=["trial_row", "motif", "start", "stop", "onset_s", "dur_s", "mean_p"])


def structure_metrics(model: MotifModel, labels: np.ndarray, raw: np.ndarray) -> dict:
    r = run_table(labels)
    a, b = raw[:, :-1], raw[:, 1:]
    both = (a >= 0) & (b >= 0)
    return dict(n_motifs=model.n_motifs, noise_frac=model.noise_frac, oob_acc=model.oob_acc,
                median_run_s=float(r["dur_s"].median()) if len(r) else float("nan"),
                persistence=float((a[both] == b[both]).mean()) if both.any() else float("nan"))


def planted_traces(n_flies: int, n_trials: int, seed: int):
    """Synthetic traces with four planted states; returns (sig, truth, trial_fly)."""
    rng = np.random.default_rng(seed)
    n = n_flies * n_trials
    nf = 1800
    t = np.arange(nf) / 40.0
    sig = {s: rng.normal(0, 0.3, (n, nf)).astype(np.float32) for s in INPUTS}
    truth = np.zeros((n, nf), int)
    for i in range(n):
        a, prev = 0, -1
        while a < nf:
            while True:
                st = int(rng.integers(0, 4))
                if st != prev:
                    break
            b = min(nf, a + int(round(rng.uniform(1.5, 3.5) * 40)))
            sl = slice(a, b)
            truth[i, sl] = st
            if st == 1:
                sig["per_eu"][i, sl] += 4
            elif st == 2:
                sig["abd_bend_rel"][i, sl] += np.sin(2 * np.pi * 2 * t[sl])
                sig["tip_dv"][i, sl] += 3
            elif st == 3:
                sig["abd_speed"][i, sl] += 4
                sig["abd_dist"][i, sl] += 3
                sig["tip_ap"][i, sl] += np.sin(2 * np.pi * 6 * t[sl])
            a, prev = b, st
    trial_fly = np.array([f"fly{i // n_trials}" for i in range(n)])
    return sig, truth, trial_fly


def planted_check(*, n_flies: int = 12, n_trials: int = 3, n_points: int = 10_000, seed: int = 1,
                  workers: int = 1, shuffle_chunks: int | None = None) -> dict:
    """The production pipeline on planted traces; ARI of the labels against the truth."""
    from sklearn.metrics import adjusted_rand_score
    sig, truth, flies = planted_traces(n_flies, n_trials, seed)
    if shuffle_chunks:
        sh = chunk_shuffle({**sig, "truth": truth}, shuffle_chunks, rng=np.random.default_rng(seed))
        truth = sh.pop("truth")
        sig = sh
    norm = fit_norm(sig)
    feats, usable = stack_features(sig, norm)
    idx = fly_balanced_sample(flies, usable, n_points, rng=np.random.default_rng(seed))
    model = fit_motifs(feats[idx[:, 0], idx[:, 1]], seed=seed, workers=workers)
    labels, raw = label_trials(model, feats, usable, return_raw=True)
    near = np.zeros(truth.shape, bool)
    for i in range(truth.shape[0]):
        for c in np.flatnonzero(np.diff(truth[i]) != 0):
            near[i, max(0, c + 1 - 20):c + 1 + 20] = True
    scored = (labels >= 0) & ~near
    out = dict(ari=float(adjusted_rand_score(truth[scored], labels[scored])) if scored.any() else float("nan"),
               n_planted=len(PLANTED_STATES), n_frames_scored=int(scored.sum()))
    out.update(structure_metrics(model, labels, raw))
    return out


# --- Task 4: Hungarian-matched Jaccard and the checkpointed bootstrap over flies ---------------

class CheckpointMismatch(ValueError):
    """A stored checkpoint was written with other parameters than the current run."""


def check_params(stored_json: str, params: Mapping, *, where: str) -> None:
    """Raise ``CheckpointMismatch`` when the stored parameters differ from ``params``."""
    stored = json.loads(str(stored_json))
    now = json.loads(json.dumps(params, sort_keys=True, default=str))
    keys = sorted(k for k in set(stored) | set(now) if stored.get(k, object()) != now.get(k, object()))
    if keys:
        raise CheckpointMismatch(
            f"{where} was written with other parameters ({', '.join(keys)}): re-run with --fresh")


def jaccard_matrix(ref: np.ndarray, other: np.ndarray, n_ref: int, n_other: int) -> np.ndarray:
    """(n_ref, n_other) |A & B| / |A | B| between motif frame sets; -1 belongs to no set."""
    ref = np.asarray(ref).ravel().astype(np.int64)
    other = np.asarray(other).ravel().astype(np.int64)
    if ref.shape != other.shape:
        raise ValueError("label arrays must have the same shape")
    out = np.zeros((n_ref, n_other))
    if n_ref == 0 or n_other == 0:
        return out
    both = (ref >= 0) & (other >= 0)
    inter = np.bincount(ref[both] * n_other + other[both], minlength=n_ref * n_other)
    inter = inter[: n_ref * n_other].reshape(n_ref, n_other).astype(float)
    a = np.bincount(ref[ref >= 0], minlength=n_ref)[:n_ref].astype(float)
    b = np.bincount(other[other >= 0], minlength=n_other)[:n_other].astype(float)
    union = a[:, None] + b[None, :] - inter
    np.divide(inter, union, out=out, where=union > 0)
    return out


def match_partners(J: np.ndarray) -> np.ndarray:
    """Refit motif paired with each reference motif (Hungarian, maximising Jaccard); -1 unpaired."""
    from scipy.optimize import linear_sum_assignment
    J = np.asarray(J, dtype=float)
    partner = np.full(J.shape[0], -1, np.int64)
    if J.size:
        r, c = linear_sum_assignment(J, maximize=True)
        partner[r] = c
    return partner


def match_motifs(J: np.ndarray) -> np.ndarray:
    """Matched Jaccard of each reference motif; 0.0 when unpaired."""
    J = np.asarray(J, dtype=float)
    partner = match_partners(J)
    out = np.zeros(J.shape[0])
    ok = partner >= 0
    out[ok] = J[np.flatnonzero(ok), partner[ok]]
    return out


def stability_table(matched: np.ndarray) -> pd.DataFrame:
    """One row per reference motif from ``matched`` (n_refits, n_ref)."""
    m = np.asarray(matched, dtype=float)
    if m.ndim != 2:
        raise ValueError("matched must be (n_refits, n_ref)")
    med = np.median(m, axis=0) if len(m) else np.full(m.shape[1], np.nan)
    return pd.DataFrame({
        "motif": np.arange(m.shape[1]),
        "median_jaccard": med,
        "q25": np.percentile(m, 25, axis=0) if len(m) else med,
        "q75": np.percentile(m, 75, axis=0) if len(m) else med,
        "frac_matched": (m > 0).mean(axis=0) if len(m) else med,
        "n_refits": len(m),
        "stable": med >= STABLE_JACCARD,
    })


@dataclass
class FitInputs:
    feats: np.ndarray        # (N, n_frames, N_FEATURES), array or memmap
    usable: np.ndarray       # (N, n_frames) bool
    trial_fly: np.ndarray    # (N,) str
    rows: np.ndarray         # sorted trial rows of the fit cohorts
    eval_trials: np.ndarray  # sorted trial rows every refit labels


def eval_rows(trial_fly: np.ndarray, rows: np.ndarray, *, per_fly: int = EVAL_PER_FLY,
              rng: np.random.Generator) -> np.ndarray:
    """Sorted: up to ``per_fly`` trials of each fly, drawn without replacement from ``rows``."""
    trial_fly = np.asarray(trial_fly)
    rows = np.asarray(rows, dtype=np.int64)
    keep = []
    for fly in np.unique(trial_fly[rows]):
        mine = rows[trial_fly[rows] == fly]
        keep.append(rng.permutation(mine)[:per_fly])
    return np.sort(np.concatenate(keep)) if keep else np.empty(0, np.int64)


def bootstrap_refit(b: int, inp: FitInputs, ref_eval: np.ndarray, n_ref: int, *, n_points: int,
                    seed: int, stream: int = 1, workers: int = 4) -> dict:
    """Refit on flies drawn with replacement; score against the reference on ``eval_trials``."""
    rng = np.random.default_rng([seed, stream, b])
    rows = np.asarray(inp.rows, dtype=np.int64)
    fly_rows = np.asarray(inp.trial_fly)[rows]
    flies = np.unique(fly_rows)                                   # sorted unique fit flies
    counts = np.bincount(rng.integers(0, len(flies), len(flies)), minlength=len(flies))
    draws = {str(f): int(k) for f, k in zip(flies, counts) if k > 0}
    idx = fly_balanced_sample(fly_rows, np.asarray(inp.usable)[rows], n_points, rng=rng, draws=draws)
    idx[:, 0] = rows[idx[:, 0]]
    X = np.asarray(inp.feats[idx[:, 0], idx[:, 1]])
    model = fit_motifs(X, seed=seed + 1000 * stream + b, workers=workers)
    ev = np.asarray(inp.eval_trials, dtype=np.int64)
    labels = label_trials(model, np.asarray(inp.feats[ev]), np.asarray(inp.usable)[ev])
    k = 0 if model.degenerate else model.n_motifs
    J = jaccard_matrix(np.asarray(ref_eval), labels, n_ref, k)
    drawn = sorted(draws)
    return dict(labels=labels.astype(np.int16), J=J.astype(np.float32),
                matched=match_motifs(J).astype(np.float32), n_motifs=int(model.n_motifs),
                noise_frac=float(model.noise_frac), oob_acc=float(model.oob_acc),
                fly_ids=np.array(drawn, dtype=str), fly_draws=np.array([draws[f] for f in drawn], np.int64))


def run_bootstrap(boot_dir: Path, params: Mapping, refit: Callable[[int], dict], n_boot: int) -> list[dict]:
    """Refit ``n_boot`` times, continuing from saved refits; refuses other-parameter checkpoints."""
    boot_dir = Path(boot_dir)
    boot_dir.mkdir(parents=True, exist_ok=True)
    params_json = json.dumps(params, sort_keys=True, default=str)
    out = []
    for b in range(n_boot):
        path = boot_dir / f"refit_{b:02d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                check_params(str(z["params_json"]), params, where=path.name)
                res = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files if k != "params_json"}
        else:
            res = refit(b)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as fh:
                np.savez(fh, params_json=np.array(params_json), **res)
            os.replace(tmp, path)
        out.append(res)
    return out


# --- Task 5: held-out flies, the chunk-shuffle control and the parameter scan -------------------
#
# Three outside judges, each answering one question and no other.  Held-out flies ask whether
# motifs found on some flies describe other flies: a model (M80) fitted on 80 % of the flies is
# compared with the reference on the 20 % it never saw.  The 250 ms chunk shuffle keeps every
# frame's values and the joint values inside each chunk but destroys their order beyond 250 ms,
# so whatever survives it is instantaneous posture rather than movement over time.  The planted
# test (Task 3) checks recovery when the truth is known.  None of them shows the motifs are
# behaviourally meaningful; the exemplar gallery and the outside-judge tables do that work.


def trial_usage(labels: np.ndarray, n_motifs: int, frames: slice | np.ndarray | None = None, *,
                min_labelled_frac: float = 0.0) -> np.ndarray:
    """(n_trials, n_motifs): each trial's share of its labelled frames in each motif.

    ``frames`` (a slice or boolean mask on the frame axis) restricts the frames counted.  A trial
    with no labelled frame there, or whose labelled share of those frames is below
    ``min_labelled_frac``, is a NaN row.
    """
    lab = np.asarray(labels)
    sub = lab if frames is None else lab[:, frames]
    n_all = sub.shape[1]
    ok = sub >= 0
    n_lab = ok.sum(axis=1).astype(float)
    out = np.full((sub.shape[0], n_motifs), np.nan)
    for m in range(n_motifs):
        out[:, m] = (sub == m).sum(axis=1) / np.where(n_lab > 0, n_lab, np.nan)
    bad = (n_lab == 0) | (n_lab / max(n_all, 1) < min_labelled_frac)
    out[bad] = np.nan
    return out


def heldout_split(trial_fly: np.ndarray, trial_cohort: np.ndarray, rows: np.ndarray,
                  frac: float = HELDOUT_FRAC, *, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(train_rows, heldout_rows): whole flies, ``max(1, round(frac * n_flies))`` per cohort held out."""
    trial_fly = np.asarray(trial_fly)
    trial_cohort = np.asarray(trial_cohort)
    rows = np.asarray(rows, dtype=np.int64)
    held: list = []
    for c in np.unique(trial_cohort[rows]):
        flies = np.unique(trial_fly[rows][trial_cohort[rows] == c])
        k = min(len(flies), max(1, int(round(frac * len(flies)))))
        held.extend(rng.choice(flies, size=k, replace=False).tolist())
    is_ho = np.isin(trial_fly[rows], np.array(held, dtype=trial_fly.dtype))
    return np.sort(rows[~is_ho]), np.sort(rows[is_ho])


def _pooled_usage(u: np.ndarray, flies: np.ndarray, col: int, n_boot: int, seed: int):
    """Mean over trials of one column, with the hierarchical interval; NaN trials dropped."""
    v = u[:, col]
    ok = np.isfinite(v)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    lo, hi = fs.hier_ci(v[ok], np.asarray(flies)[ok], n_boot=n_boot, seed=seed)
    return float(v[ok].mean()), float(lo), float(hi)


def heldout_table(ref_ho, m80_ho, m80_train, n_ref: int, n_80: int, flies_ho, flies_train, *,
                  n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per reference motif: how M80 (fitted on the training flies) reproduces it on held-out flies."""
    ref_ho, m80_ho, m80_train = (np.asarray(a) for a in (ref_ho, m80_ho, m80_train))
    flies_ho, flies_train = np.asarray(flies_ho), np.asarray(flies_train)
    J = jaccard_matrix(ref_ho, m80_ho, n_ref, n_80)
    partner = match_partners(J)
    u_ref = trial_usage(ref_ho, n_ref)
    u_80h = trial_usage(m80_ho, n_80)
    u_80t = trial_usage(m80_train, n_80)
    recs = []
    for m in range(n_ref):
        p = int(partner[m])
        r = dict(motif=m, m80_partner=p,
                 jaccard_ref_vs_80=float(J[m, p]) if p >= 0 else 0.0)
        for name, u, fl, col in (("usage_ref_heldout", u_ref, flies_ho, m),
                                 ("usage_80_heldout", u_80h, flies_ho, p),
                                 ("usage_80_train", u_80t, flies_train, p)):
            if col < 0:
                est = lo = hi = float("nan")
            else:
                est, lo, hi = _pooled_usage(u, fl, col, n_boot, seed)
            r[name], r[name + "_lo"], r[name + "_hi"] = est, lo, hi
        recs.append(r)
    t = pd.DataFrame(recs, columns=["motif", "m80_partner", "jaccard_ref_vs_80",
                                    *(c for n in ("usage_ref_heldout", "usage_80_heldout", "usage_80_train")
                                      for c in (n, n + "_lo", n + "_hi"))])
    paired = t["m80_partner"] >= 0
    tvd_ref = 0.5 * float((t.loc[paired, "usage_ref_heldout"] - t.loc[paired, "usage_80_heldout"]).abs().sum())
    tvd_ho = 0.5 * float((t.loc[paired, "usage_80_heldout"] - t.loc[paired, "usage_80_train"]).abs().sum())
    t["tvd_ref_vs_80"] = tvd_ref if paired.any() else float("nan")
    t["tvd_heldout_vs_train"] = tvd_ho if paired.any() else float("nan")
    t["n_trials_heldout"] = int(len(ref_ho))
    t["n_flies_heldout"] = int(len(np.unique(flies_ho)))
    t["n_trials_train"] = int(len(m80_train))
    t["n_flies_train"] = int(len(np.unique(flies_train)))
    return t


def control_row(variant: str, metrics: Mapping, matched: np.ndarray | None) -> dict:
    """One row of the shuffle-control table: structure metrics plus bootstrap stability."""
    row = dict(variant=variant, **dict(metrics))
    m = None if matched is None else np.asarray(matched, dtype=float)
    if m is None or m.size == 0:
        row.update(median_jaccard=float("nan"), n_stable=0, n_refits=0 if m is None else int(len(m)))
    else:
        row.update(median_jaccard=float(np.median(m)),
                   n_stable=int((np.median(m, axis=0) >= STABLE_JACCARD).sum()), n_refits=int(len(m)))
    return row


def param_scan(embedding: np.ndarray, ref_cluster: np.ndarray, *, grid=SCAN_GRID, workers: int = 4) -> pd.DataFrame:
    """HDBSCAN alone on the reference embedding over the grid; ARI against the reference clusters."""
    from sklearn.metrics import adjusted_rand_score
    emb = np.asarray(embedding)
    ref = np.asarray(ref_cluster)
    recs = []
    for f, ms in grid:
        mcs = max(10, int(round(f * len(emb))))
        raw = np.asarray(_cluster(emb, min_cluster_size=mcs, min_samples=ms, workers=workers))
        both = (raw >= 0) & (ref >= 0)
        ari = float(adjusted_rand_score(ref[both], raw[both])) if both.any() else float("nan")
        recs.append(dict(min_cluster_frac=f, min_samples=ms, min_cluster_size=mcs,
                         n_motifs=int(len(np.unique(raw[raw >= 0]))),
                         noise_frac=float((raw < 0).mean()) if len(raw) else float("nan"),
                         ari_vs_reference=ari,
                         is_reference=bool(f == MIN_CLUSTER_FRAC and ms == MIN_SAMPLES)))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# Profiles, names, families, exemplar choice (Task 6)
#
# Motif names are generated from the profiles by fixed rules (not chosen by
# hand), so a name says what the median frame looks like; the gallery (Task 8)
# is where a person checks it.
# ---------------------------------------------------------------------------
PROFILE_UNITS = {"per_eu": "eye widths", "per_speed": "eye widths/s", "abd_bend_rel": "deg",
                 "abd_dist": "eye widths", "tip_ap": "eye widths", "tip_dv": "eye widths",
                 "abd_speed": "deg/s"}
NAME_Z = 1.0
EXEMPLAR_EDGE_S = 1.5


def family_color(family: int) -> str:
    """The shared categorical slot for a family; IndexError from 8 up. P keeps no palette."""
    return fig_style.categorical(family)


def motif_profiles(sig: Mapping[str, np.ndarray], labels: np.ndarray, n_motifs: int,
                   norm: Mapping[str, tuple[float, float]], *, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Long table, one row per motif x input: median / quartiles of the robust z (and the raw
    median) over every labelled frame of `rows` (default all trials)."""
    labels = np.atleast_2d(labels)
    sel = np.arange(labels.shape[0]) if rows is None else np.asarray(rows)
    lab = labels[sel]
    recs = []
    for s in INPUTS:
        raw = np.atleast_2d(np.asarray(sig[s], dtype=float))[sel]
        med, scale = norm[s]
        z = np.clip((raw - med) / scale, -CLIP_Z, CLIP_Z)
        for m in range(n_motifs):
            hit = (lab == m) & np.isfinite(raw)
            if not hit.any():
                recs.append((m, s, np.nan, np.nan, np.nan, np.nan, PROFILE_UNITS[s], 0))
                continue
            zz = z[hit]
            recs.append((m, s, float(np.median(zz)), float(np.percentile(zz, 25)),
                         float(np.percentile(zz, 75)), float(np.median(raw[hit])),
                         PROFILE_UNITS[s], int(hit.sum())))
    return pd.DataFrame(recs, columns=["motif", "signal", "median_z", "q25_z", "q75_z",
                                       "median_raw", "unit", "n_frames"])


def _proboscis_part(r) -> str:
    if r["per_eu"] >= NAME_Z:
        return "PER out"
    if r["per_eu"] <= -NAME_Z:
        return "proboscis pulled in"
    if r["per_speed"] >= NAME_Z:
        return "proboscis flicking"
    return "proboscis at rest"


def _abdomen_part(r) -> str:
    # + abd_bend_rel is a curl toward the proboscis side as the layer delivers it (never re-signed)
    if r["abd_bend_rel"] >= NAME_Z:
        return "abdomen curled up"
    if r["abd_bend_rel"] <= -NAME_Z:
        return "abdomen bent down"
    if r["abd_speed"] >= NAME_Z:
        return "abdomen moving"
    if r["abd_dist"] >= NAME_Z:
        return "abdomen tip displaced"
    return "abdomen still"


def name_motifs(median_z: pd.DataFrame) -> dict[int, str]:
    """Rule-based names from the median-z profile (index = motif, columns = INPUTS)."""
    base = {int(m): f"{_proboscis_part(r)} · {_abdomen_part(r)}" for m, r in median_z.iterrows()}
    out = {}
    seen: dict[str, int] = {}
    total: dict[str, int] = {}
    for n in base.values():
        total[n] = total.get(n, 0) + 1
    for m in sorted(base):
        n = base[m]
        if total[n] > 1:
            k = seen.get(n, 0)
            seen[n] = k + 1
            out[m] = f"{n} ({chr(ord('a') + k)})"
        else:
            out[m] = n
    return out


def motif_families(median_z: pd.DataFrame, max_families: int = 8) -> dict[int, int]:
    """Identity with <= max_families motifs; else average-linkage clusters of the profiles,
    numbered 0, 1, ... in order of their lowest motif."""
    from scipy.cluster.hierarchy import fcluster, linkage
    motifs_ = [int(m) for m in median_z.index]
    if len(motifs_) <= max_families:
        return {m: i for i, m in enumerate(motifs_)}
    cl = fcluster(linkage(median_z.values, "average"), t=max_families, criterion="maxclust")
    renum: dict[int, int] = {}
    out = {}
    for m, c in zip(motifs_, cl):
        if c not in renum:
            renum[c] = len(renum)
        out[m] = renum[c]
    return out


def exemplar_candidates(runs: pd.DataFrame, trials: pd.DataFrame, motif: int, *,
                        n_max: int = 30) -> pd.DataFrame:
    """Typical (own 25-75 % duration), confident (mean_p) runs clear of the trace edge, one per fly."""
    r = runs[runs["motif"] == motif]
    if r.empty:
        return r.assign(fly_id=pd.Series(dtype=object), centre=pd.Series(dtype=int))
    lo, hi = r["dur_s"].quantile(0.25), r["dur_s"].quantile(0.75)
    r = r[(r["dur_s"] >= lo) & (r["dur_s"] <= hi)].copy()
    r["centre"] = (r["start"] + r["stop"]) // 2
    half = int(round(EXEMPLAR_EDGE_S * cd.FPS))
    r = r[(r["centre"] - half >= EDGE_FRAMES) & (r["centre"] + half <= cd.N_FRAMES - EDGE_FRAMES)]
    r = r.sort_values(["mean_p", "trial_row", "start"], ascending=[False, True, True], kind="stable")
    fly = trials["fly_id"].to_numpy()
    r["fly_id"] = fly[r["trial_row"].to_numpy()]
    r = r.drop_duplicates("fly_id", keep="first").head(n_max)
    return r.reset_index(drop=True)
