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
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

INPUTS = ("per_eu", "per_speed", "abd_bend_rel", "abd_dist", "tip_ap", "tip_dv", "abd_speed")
FREQS_HZ = tuple(np.geomspace(0.5, 10.0, 10))
OMEGA0 = 5.0
SMOOTH_FRAMES = 5
MAX_GAP_FRAMES = 10
CHUNK_FRAMES = 10
CLIP_Z = 8.0
N_FEATURES = 77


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
