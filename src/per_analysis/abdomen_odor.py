"""Abdomen movement during the odor, and PER size vs the abdomen (user request 2026-12-10).

Works on the 10 Hz per-trial series and the PER events that ``scripts/analysis/per_abdomen_phase.py
build`` writes (abdomen speed in deg/s, proboscis distance above rest in eye widths).

* abdomen "moving" = smoothed abdomen speed >= 20 deg/s (``abdomen_phase.STILL_DEG_S``);
* before = the 10 s before odor onset, during = the first 10 s of odor (every protocol has >= 10 s);
* extension AUC = area of the proboscis distance above the trial's pre-odor MEAN, from the
  extension's onset to its end (eye widths x s); no median / k*MAD threshold;
* the "just before / after" coupling class is split into its two directions: the PER starts first
  and the abdomen follows (``PER_FIRST``) or the abdomen was already on its way back to rest
  (``ABD_FIRST``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MOVING_DEG_S = 20.0
WIN_S = 10.0

WITH = "Abdomen moves with the PER"
HELD = "PER while abdomen is held curled"
PER_FIRST = "PER first, abdomen starts as it ends"
ABD_FIRST = "Abdomen first: PER as it settles back"
ALONE = "PER alone (abdomen at rest)"
OTHER = "other"
SPLIT_CATS = [WITH, HELD, PER_FIRST, ABD_FIRST, ALONE, OTHER]
_CLS = {"starts together": WITH, "inside: abdomen moving": WITH, "inside: abdomen held": HELD,
        "abdomen starts at PER end": PER_FIRST, "abdomen returning to rest": ABD_FIRST,
        "no abdomen movement": ALONE, "other": OTHER}


def split_category(cls: str) -> str:
    """The abdomen-phase class (``abdomen_phase.CLASSES``) -> one of ``SPLIT_CATS``."""
    return _CLS[cls]


def chance_of(ev: pd.DataFrame, cat: str) -> pd.Series:
    """Per event: the chance (shifted-abdomen) probability of landing in ``cat``."""
    cols = [f"null_{c}" for c, k in _CLS.items() if k == cat]
    return ev[cols].sum(axis=1)


def _idx(t_s: float, hz: float) -> int:
    return int(round(t_s * hz))


def align_to_onset(series: np.ndarray, onset_s: float, pre_s: float, post_s: float, hz: float) -> np.ndarray:
    """``series`` from ``onset_s - pre_s`` to ``onset_s + post_s`` (half-open), NaN where the
    trial has no sample; the onset sample sits at index ``round(pre_s * hz)``."""
    s = np.asarray(series, float)
    n_pre, n_post = _idx(pre_s, hz), _idx(post_s, hz)
    i0 = _idx(onset_s, hz) - n_pre
    idx = np.arange(i0, i0 + n_pre + n_post)
    out = np.full(len(idx), np.nan)
    ok = (idx >= 0) & (idx < len(s))
    out[ok] = s[idx[ok]]
    return out


def _slice(series, a_s, b_s, hz):
    s = np.asarray(series, float)
    return s[max(0, _idx(a_s, hz)):max(0, _idx(b_s, hz))]


def window_mean(series: np.ndarray, a_s: float, b_s: float, hz: float) -> float:
    """NaN-aware mean of ``series`` over [a_s, b_s)."""
    x = _slice(series, a_s, b_s, hz)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def frac_above(series: np.ndarray, a_s: float, b_s: float, *, thr: float, hz: float) -> float:
    """Fraction of the finite samples in [a_s, b_s) at or above ``thr``."""
    x = _slice(series, a_s, b_s, hz)
    x = x[np.isfinite(x)]
    return float((x >= thr).mean()) if x.size else np.nan


ONSET_WINDOWS_S = (1.0, 2.0, 5.0, 10.0)


def trial_windows(speed: np.ndarray, odor_on_s: float, hz: float, *, win_s: float = WIN_S,
                  thr: float = MOVING_DEG_S, odor_dur_s: float | None = None) -> dict:
    """Abdomen movement before (``win_s`` before onset) and during the odor, plus ``d_*`` = during
    minus before. "During" is measured over the first 1, 2, 5 and 10 s of odor (``*_1s`` ...
    ``*_10s``), over 5-10 s after onset (``*_5to10s``) and, when ``odor_dur_s`` is given, over the whole odor (``*_full``); every window is
    compared with the same ``win_s`` before onset. ``frac_during``/``d_frac`` stay the 10 s window."""
    on = float(odor_on_s)
    m = dict(frac_before=frac_above(speed, on - win_s, on, thr=thr, hz=hz),
             speed_before=window_mean(speed, on - win_s, on, hz),
             frac_onset2=frac_above(speed, on, on + 2.0, thr=thr, hz=hz))
    wins = {f"{w:g}s": (0.0, w) for w in ONSET_WINDOWS_S}
    wins["5to10s"] = (5.0, 10.0)                          # the last 5 s of a 10 s puff
    if odor_dur_s is not None and np.isfinite(odor_dur_s) and odor_dur_s > 0:
        wins["full"] = (0.0, float(odor_dur_s))
    for name, (a, b) in wins.items():
        m[f"frac_during_{name}"] = frac_above(speed, on + a, on + b, thr=thr, hz=hz)
        m[f"speed_during_{name}"] = window_mean(speed, on + a, on + b, hz)
        m[f"d_frac_{name}"] = m[f"frac_during_{name}"] - m["frac_before"]
        m[f"d_speed_{name}"] = m[f"speed_during_{name}"] - m["speed_before"]
    m["frac_during"], m["speed_during"] = m["frac_during_10s"], m["speed_during_10s"]
    m["d_frac"], m["d_speed"] = m["d_frac_10s"], m["d_speed_10s"]
    return m


def pre_odor_mean(disp: np.ndarray, odor_on_s: float, hz: float) -> float:
    """Mean of the proboscis distance before odor onset (the AUC baseline)."""
    return window_mean(disp, 0.0, odor_on_s, hz)


def extension_auc(disp: np.ndarray, onset_s: float, end_s: float, *, baseline: float, hz: float) -> float:
    """Area of ``disp`` above ``baseline`` over [onset_s, end_s) (units of disp x s)."""
    x = _slice(disp, onset_s, end_s, hz) - baseline
    x = x[np.isfinite(x)]
    return float(np.clip(x, 0, None).sum() / hz) if x.size else np.nan


BIN_LABELS = ["< 0.5× mean", "0.5–1× mean", "1–2× mean", "≥ 2× mean"]


def mean_relative_bins(values: np.ndarray) -> np.ndarray:
    """Each value's bin relative to the mean of ``values`` (``BIN_LABELS``)."""
    v = np.asarray(values, float)
    r = v / np.nanmean(v)
    i = np.digitize(r, [0.5, 1.0, 2.0])
    return np.array([BIN_LABELS[k] for k in i], dtype=object)


def above_mean(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, float)
    return v >= np.nanmean(v)


def top_fraction(values: np.ndarray, keep: float = 0.7) -> np.ndarray:
    """True for the largest ``keep`` share of ``values`` (at or above the (1 - keep) quantile)."""
    v = np.asarray(values, float)
    return v >= np.nanquantile(v, 1.0 - keep)


def bin_rows(A: np.ndarray, k: int, how: str = "mean") -> np.ndarray:
    """Each row of ``A`` cut into bins of ``k`` samples (a trailing partial bin dropped); NaN-aware
    ``mean`` or ``median`` within each bin."""
    import warnings
    A = np.asarray(A, float)
    n = A.shape[1] // k
    B = A[:, : n * k].reshape(A.shape[0], n, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(B, axis=2) if how == "median" else np.nanmean(B, axis=2)


def fly_median_then_mean(A: np.ndarray, flies: np.ndarray, bin_k: int = 1) -> np.ndarray:
    """Per time bin: the median of every sample a fly has in that bin (all its trials x the ``bin_k``
    samples of the bin), then the mean of those per-fly medians across flies. Not used for J6: with one
    trial per fly per odor it equals the mean (dropped 2026-12-10)."""
    import warnings
    A = np.asarray(A, float)
    flies = np.asarray(flies)
    n = A.shape[1] // bin_k
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for f in pd.unique(flies):
            B = A[flies == f, : n * bin_k].reshape(-1, n, bin_k)          # trials x bins x samples
            out.append(np.nanmedian(B.transpose(1, 0, 2).reshape(n, -1), axis=1))
        return np.nanmean(np.array(out), axis=0)
