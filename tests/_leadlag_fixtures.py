"""Synthetic abdomen traces for the M lead-lag simulation tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import leadlag as ll
from per_analysis import leadlag_sim as sim


def _onsets(rng, n=4, lo=-8.0, hi=30.0, gap=4.0):
    while True:
        a = np.sort(rng.uniform(lo, hi, n))
        if np.all(np.diff(a) >= gap):
            return a


def synthetic_abdomen(n_flies: int = 16, trials_per_fly: int = 4, *, seed: int = 0) -> dict:
    """Abdomen bend/speed traces with known movements: ``abd_bend, abd_speed, flies, cohort, moves``."""
    rng = np.random.default_rng(seed)
    n = n_flies * trials_per_fly
    t = cd.T
    bend = np.zeros((n, len(t)))
    true_on = []
    for i in range(n):
        for a in _onsets(rng):
            ramp = rng.uniform(0.2, 0.6)
            amp = rng.uniform(10, 30) * rng.choice([-1.0, 1.0])
            hold = rng.uniform(0.5, 2.0)
            knots_t = [a, a + ramp, a + ramp + hold, a + 2 * ramp + hold]
            bend[i] += np.interp(t, knots_t, [0, amp, amp, 0], left=0.0, right=0.0)
            true_on.append((i, a))
    bend += sim.ar1_noise(bend.shape, 0.5, 0.6, rng)
    speed = sim.speed_from_position(bend)
    flies = np.repeat([f"f{k:02d}" for k in range(n_flies)], trials_per_fly)
    cohort = np.where(np.repeat(np.arange(n_flies), trials_per_fly) % 2 == 0, "odor10sp", "sensitivity")
    ev = pd.DataFrame({
        "trial_key": [str(i) for i, _ in true_on], "kind": ll.ABD_KIND,
        "onset_s": [a + rng.uniform(-2, 2) / cd.FPS for _, a in true_on],
        "row": [i for i, _ in true_on]})
    traces = {"keys": np.array([str(i) for i in range(n)]), "abd_bend": bend}
    moves = ll.refine_events(ev, traces, abd_signal="abd_bend")
    moves["row"] = ev["row"].to_numpy()
    return dict(abd_bend=bend, abd_speed=speed, flies=flies, cohort=cohort, moves=moves)
