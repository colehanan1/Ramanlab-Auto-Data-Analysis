"""M: shifted-copy simulation gate for the lead-lag estimators (spec §10, 'Simulation gate').

A synthetic PER trace is the real abdomen trace shifted by a known number of frames
plus PER-matched AR(1) noise.  Each gated statistic must recover the shift.  Estimator B
sees exactly what it sees on real data: both speeds made by ``ll.speed_from_position``
(``abd_speed_matched`` for the abdomen); the data layer's ``abd_speed`` is a sensitivity only.
Sign: true lag = abdomen onset - PER onset, in frames (positive = abdomen follows).
Pure functions, no I/O.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from statsmodels.stats.proportion import proportion_confint

from . import coupling_data as cd
from . import fly_stats as fs
from . import leadlag as ll

SHIFTS = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
MAX_BIAS_FRAMES = 0.25
MIN_COVERAGE = 0.90
GATED = ("A_median", "B_trial_median", "B_coupling_peak")
N_REPS = 100
N_FLIES_REP = 20
MAX_TRIALS_PER_FLY = 9
N_BOOT_SIM = 1000
COPY_SMOOTH_S = 0.25
RECOVERY_COLUMNS = ["statistic", "scope", "true_lag_frames", "n_reps", "mean_estimate_frames", "bias_frames",
                    "sd_frames", "coverage", "coverage_lo", "coverage_hi", "bias_ok"]
# Estimator B's abdomen speed (Task 10 ruling).  "matched", the gated one: abd_speed_matched =
# speed_from_position(abd_bend), per_speed's own filter.  "stored", a sensitivity only: the data layer's abd_speed
# that spec section 10 names (abdomen_phase.movement_table adds a 0.1 s rolling mean after |d/dt|).
B_ABD_SPEEDS = ("matched", "stored")
# Version of the estimators a replicate was computed with, per B_ABD_SPEEDS entry; the CLI recomputes replicates
# of any other version.  Files without the field predate the ruling and used the stored speed: version 1.
REPLICATE_VERSIONS = {"matched": 2, "stored": 1}
REPLICATE_VERSION = REPLICATE_VERSIONS["matched"]

speed_from_position = ll.speed_from_position      # section 8's per_speed filter; estimator B uses it on both signals


def _rolling(x: np.ndarray, window: int, how: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    flat = x.reshape(-1, x.shape[-1])
    r = pd.DataFrame(flat.T).rolling(window, center=True, min_periods=1)
    out = (r.median() if how == "median" else r.mean()).to_numpy().T
    return out.reshape(x.shape)


def noise_model(per_eu: np.ndarray, *, t=cd.T, window=(-10.0, -0.5)) -> dict:
    """Drift-robust AR(1) ``phi``, ``sigma`` (medians over rows) from first differences in ``window``."""
    X = np.atleast_2d(np.asarray(per_eu, dtype=float))
    m = (np.asarray(t) >= window[0]) & (np.asarray(t) < window[1])
    phis, sigmas = [], []
    for row in X[:, m]:
        d = np.diff(row)
        d = d[np.isfinite(d)]
        if len(d) < 10 or np.var(d) == 0:
            continue
        dc = d - d.mean()
        rho = float(np.sum(dc[1:] * dc[:-1]) / np.sum(dc * dc))
        phi = float(np.clip(1 + 2 * rho, 0.0, 0.99))
        g0 = np.var(d) / (2 * (1 - phi))
        phis.append(phi)
        sigmas.append(float(np.sqrt(g0 * (1 - phi ** 2))))
    if not phis:
        return dict(phi=float("nan"), sigma=float("nan"), n_trials=0)
    return dict(phi=float(np.median(phis)), sigma=float(np.median(sigmas)), n_trials=len(phis))


def ar1_noise(shape, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) noise along the last axis; ``sigma=0`` gives zeros."""
    e = rng.normal(0.0, 1.0, size=shape) * sigma
    if sigma == 0:
        return np.zeros(shape)
    e[..., 0] = e[..., 0] / np.sqrt(1 - phi ** 2)
    return lfilter([1.0], [1.0, -phi], e, axis=-1)


def shifted_copy(x: np.ndarray, lag_frames: float) -> np.ndarray:
    """``y[..., i] = x(i + lag)`` by linear interpolation; NaN if a needed sample is NaN or outside."""
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    pos = np.arange(n) + float(lag_frames)
    j = np.floor(pos + 1e-12).astype(int)
    f = pos - j
    f[np.abs(f) < 1e-12] = 0.0
    need_hi = f > 0
    ok = (j >= 0) & (j < n) & (~need_hi | (j + 1 < n))
    jc = np.clip(j, 0, n - 1)
    jh = np.clip(j + 1, 0, n - 1)
    lo = x[..., jc]
    hi = x[..., jh]
    y = np.where(need_hi, lo * (1 - f) + hi * f, lo)
    y = np.where(ok, y, np.nan)
    return y


def synthetic_per(abd_bend, lag_frames: float, *, scale: float, phi: float, sigma: float,
                  rng: np.random.Generator, fps: float = 40.0, smooth_s: float = COPY_SMOOTH_S) -> np.ndarray:
    """``scale * shifted_copy(rolling_median(abd_bend), lag) + AR(1)``: true lag (abdomen - PER) = +lag frames."""
    bend = np.asarray(abd_bend, dtype=float)
    w = int(round(smooth_s * fps)) | 1
    base = shifted_copy(_rolling(bend, w, "median"), lag_frames)
    return scale * base + ar1_noise(bend.shape, phi, sigma, rng)


def sample_rows(pool: pd.DataFrame, n_flies: int, max_trials: int, seed: int) -> np.ndarray:
    """Seeded pick of ``n_flies`` flies and up to ``max_trials`` rows of each (``pool`` has ``row, fly_id``)."""
    rng = np.random.default_rng(seed)
    flies = np.array(sorted(pool["fly_id"].astype(str).unique()))
    pick = rng.choice(flies, size=min(n_flies, len(flies)), replace=False)
    rows = []
    for f in sorted(pick):
        r = pool.loc[pool["fly_id"].astype(str) == f, "row"].to_numpy()
        rows.extend(rng.choice(r, size=min(max_trials, len(r)), replace=False))
    return np.sort(np.asarray(rows, dtype=int))


def _median_ci(vals, flies, n_boot, seed):
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    if not ok.any():
        return float("nan"), float("nan"), float("nan"), 0, 0
    v, f = vals[ok], np.asarray(flies)[ok]
    lo, hi = fs.hier_ci(v, f, stat=np.nanmedian, n_boot=n_boot, seed=seed)
    return float(np.median(v)), lo, hi, int(len(v)), int(len(np.unique(f)))


def run_replicate(data: dict, *, lag_frames: float, seed: int, n_boot: int = N_BOOT_SIM,
                  seg=ll.SEGMENTS["span"], sample_seed: int | None = None,
                  n_flies: int | None = None, b_abd_speed: str = "matched") -> list[dict]:
    """One simulated cohort at a known shift; one result dict per gated statistic (frames).

    ``data`` holds ``abd_bend, flies, cohort, moves, scale, phi, sigma``.  Estimator B correlates
    ``speed_from_position`` of the synthetic PER with ``abd_speed_matched`` =
    ``speed_from_position`` of the real bend, as the CLI's ``build`` does with ``per_speed`` and
    ``abd_bend``.  ``b_abd_speed="stored"`` (sensitivity) uses ``data["abd_speed"]`` instead, the
    data layer's column, exactly as the first gate run did; estimator A never sees a speed.
    ``sample_seed`` (default ``seed``) picks the flies, so the CLI can reuse the same flies across shifts
    while the noise seed changes; ``n_flies`` (default ``N_FLIES_REP``) is the cohort size.
    """
    if b_abd_speed not in B_ABD_SPEEDS:
        raise ValueError(f"b_abd_speed must be one of {B_ABD_SPEEDS}, not {b_abd_speed!r}")
    L = float(lag_frames)
    fps = cd.FPS
    flies_all = np.asarray(data["flies"]).astype(str)
    pool = pd.DataFrame({"row": np.arange(len(flies_all)), "fly_id": flies_all})
    rows = sample_rows(pool, N_FLIES_REP if n_flies is None else int(n_flies), MAX_TRIALS_PER_FLY,
                       seed if sample_seed is None else sample_seed)
    local = {int(r): i for i, r in enumerate(rows)}
    flies = flies_all[rows]
    rng = np.random.default_rng(seed + 10_000)
    bend = np.asarray(data["abd_bend"], dtype=float)[rows]
    syn = synthetic_per(bend, L, scale=data["scale"], phi=data["phi"], sigma=data["sigma"], rng=rng, fps=fps)
    out = []

    mv = data["moves"]
    mv = mv[mv["fit_ok"].astype(bool) & mv["row"].isin(list(local))]
    lags, mflies = [], []
    for r, t0, ref in zip(mv["row"], mv["onset_s"], mv["onset_ref_s"]):
        f = ll.fit_onset(syn[local[int(r)]], float(t0) - L / fps)
        if f.ok:
            lags.append((float(ref) - f.onset_s) * fps)
            mflies.append(flies[local[int(r)]])
    est, lo, hi, n, nf = _median_ci(lags, mflies, n_boot, seed)
    out.append(dict(statistic="A_median", true_lag=L, estimate=est, ci_lo=lo, ci_hi=hi, n=n, n_flies=nf))

    per_speed = speed_from_position(syn, fps)
    abd_b = (speed_from_position(bend, fps) if b_abd_speed == "matched"    # abd_speed_matched: one filter on both
             else np.asarray(data["abd_speed"], dtype=float)[rows])        # the spec's abd_speed: sensitivity only
    lag_axis = np.arange(-ll.XC_MAX_LAG, ll.XC_MAX_LAG + 1, dtype=float)
    R = ll.correlograms(per_speed, abd_b, seg=seg)
    pk = ll.parabolic_peak(R, lag_axis)["peak_lag"].to_numpy()
    est, lo, hi, n, nf = _median_ci(pk, flies, n_boot, seed)
    out.append(dict(statistic="B_trial_median", true_lag=L, estimate=est, ci_lo=lo, ci_hi=hi, n=n, n_flies=nf))

    part = ll.null_partners(pd.DataFrame({"fly_id": flies, "cohort": np.asarray(data["cohort"])[rows]}),
                            n_null=1, by=("cohort",), seed=seed)[0]
    Rn = ll.correlograms(per_speed, abd_b, seg=seg, partner=part)
    curve = ll.pooled_curve(R - Rn, flies, n_boot=n_boot, seed=seed)
    cp = ll.curve_peak(curve["mean"], curve["boot"], lag_axis)
    out.append(dict(statistic="B_coupling_peak", true_lag=L, estimate=cp["lag"], ci_lo=cp["lo"], ci_hi=cp["hi"],
                    n=curve["n_trials"], n_flies=curve["n_flies"]))
    return out


def _cover(g: pd.DataFrame):
    ok = g["ci_lo"].notna() & g["ci_hi"].notna() & g["estimate"].notna()
    hit = ((g["ci_lo"] <= g["true_lag"]) & (g["true_lag"] <= g["ci_hi"]) & ok)
    n = len(g)
    k = int(hit.sum())
    lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return (k / n if n else np.nan), float(lo), float(hi)


def _row(stat, scope, true_lag, g, max_bias):
    est = g["estimate"].astype(float)
    cov, lo, hi = _cover(g)
    bias = float(est.mean() - true_lag) if scope == "shift" and est.notna().any() else np.nan
    return dict(statistic=stat, scope=scope, true_lag_frames=true_lag, n_reps=int(len(g)),
                mean_estimate_frames=float(est.mean()) if est.notna().any() else np.nan,
                bias_frames=bias, sd_frames=float(est.std(ddof=1)) if est.notna().sum() > 1 else np.nan,
                coverage=cov, coverage_lo=lo, coverage_hi=hi,
                bias_ok=bool(np.isfinite(bias) and abs(bias) <= max_bias) if scope == "shift" else np.nan)


def evaluate_gate(reps: pd.DataFrame, *, max_bias: float = MAX_BIAS_FRAMES,
                  min_coverage: float = MIN_COVERAGE) -> tuple[pd.DataFrame, dict]:
    """Recovery table (per statistic x shift, plus pooled coverage) and the gate verdict."""
    rows, stats = [], {}
    for stat in GATED:
        g = reps[reps["statistic"] == stat]
        shift_ok = True
        max_abs = 0.0
        for L in SHIFTS:
            gl = g[np.isclose(g["true_lag"].astype(float), L)]
            if gl.empty:
                shift_ok = False
                continue
            r = _row(stat, "shift", L, gl, max_bias)
            rows.append(r)
            shift_ok &= bool(r["bias_ok"])
            max_abs = max(max_abs, abs(r["bias_frames"]) if np.isfinite(r["bias_frames"]) else np.inf)
        pr = _row(stat, "pooled", np.nan, g, max_bias) if len(g) else None
        if pr is not None:
            rows.append(pr)
        cov = float(pr["coverage"]) if pr is not None else float("nan")
        stats[stat] = dict(max_abs_bias=float(max_abs), pooled_coverage=cov,
                           **{"pass": bool(shift_ok and np.isfinite(cov) and cov >= min_coverage)})
    gate = dict({"pass": bool(all(s["pass"] for s in stats.values()))},
                max_bias_frames=float(max_bias), min_coverage=float(min_coverage), statistics=stats)
    return pd.DataFrame(rows, columns=RECOVERY_COLUMNS), gate
