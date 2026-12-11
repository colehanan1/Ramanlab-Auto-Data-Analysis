"""Synthetic inputs for the R phase-portrait tests."""
import numpy as np

FPS, ON = 40.0, 400
T = (np.arange(1800) - ON) / FPS
W = (T >= 0) & (T <= 10 + 1e-9)                       # the area window, 401 samples
TS = T[(T >= -3 - 1e-9) & (T <= 13 + 1e-9)]           # the store window, 641 samples

def bump(t, tau=1.0):                                  # 0 before onset, peak 1 at t = tau
    t = np.asarray(t, float)
    return np.where(t > 0, (t / tau) * np.exp(1 - t / tau), 0.0)

def synth_flies(n_flies, n_trials, lag_s, seed, amp_x=0.8, amp_y=1.0, t=None):
    """x = abd_dist, y = per_eu, sampled at t (default: the store window TS, so the -2..0 s base exists).
    The abdomen lags the PER by lag_s. The PER is scaled by amp_y: -1 gives a dip, 0 a PER that never moves.
    Each trial has its own onset jitter (±0.1 s, shared by both signals). Amplitudes are lognormal(0, 0.3)
    per fly and per trial, with white noise of sigma 0.05. Fly ids are 'f0'..'f{n-1}'."""
    t = TS if t is None else np.asarray(t, float)
    r = np.random.default_rng(seed); X, Y, F = [], [], []
    for f in range(n_flies):
        af, bf = r.lognormal(0, 0.3), r.lognormal(0, 0.3)
        for _ in range(n_trials):
            j = r.uniform(-0.1, 0.1)
            a, b = af * r.lognormal(0, 0.3), bf * r.lognormal(0, 0.3)
            Y.append(amp_y * b * bump(t - j) + r.normal(scale=0.05, size=t.size))
            X.append(amp_x * a * bump(t - j - lag_s) + r.normal(scale=0.05, size=t.size))
            F.append(f"f{f}")
    return np.array(X), np.array(Y), np.array(F)
