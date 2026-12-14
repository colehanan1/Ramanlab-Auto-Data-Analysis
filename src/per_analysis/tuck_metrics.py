"""Part A: clear tucks per trial window, and pooled tuck rates.

Windows are relative to each trial's own odor onset/offset (never a fixed 30/40 s). A window
counts as *tucked* when a clear tuck starts inside it; a trial already tucked when the window
opens is not *at risk* there. Rates are Σ tucked trials / Σ trials (never a mean of per-fly
rates), with a fly-clustered Wilson CI.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from per_analysis.stats import pooled_rate_ci

# (name, start, end): ("on"|"off"|"end", offset s)
WINDOWS = [
    ("base_A", ("on", -20.0), ("on", -10.0)),
    ("base_B", ("on", -10.0), ("on", 0.0)),
    ("onset_0_1", ("on", 0.0), ("on", 1.0)),
    ("onset_1_3", ("on", 1.0), ("on", 3.0)),
    ("odor_3_end", ("on", 3.0), ("off", -1.0)),
    ("offset", ("off", -1.0), ("off", 1.0)),
    ("after_1_10", ("off", 1.0), ("off", 10.0)),
    ("after_late", ("off", 10.0), ("end", 0.0)),
]
WINDOW_ORDER = [w[0] for w in WINDOWS]
MAX_NAN_FRAC = 0.20


def _bounds(row, ref) -> float:
    kind, off = ref
    base = {"on": row.odor_on_s, "off": row.odor_off_s, "end": row.trial_end_s}[kind]
    return float(base) + off


def window_table(events: pd.DataFrame, index: pd.DataFrame,
                 nan_masks: Mapping[str, tuple[np.ndarray, float]] | None = None,
                 odor_cap_s: float | None = None) -> pd.DataFrame:
    """One row per trial x window: ``tucked`` (a clear tuck starts in it), ``n_tucks``,
    ``at_risk`` (not inside a tuck when the window opens), ``insufficient`` (> 20 % of its frames
    untracked, from ``nan_masks[trial_key] = (isnan per frame, fps)``), ``window_len_s``,
    plus every column of ``index``. ``events`` = clear tucks (``tuck`` True) with ``trial_key``,
    ``onset_s``, ``end_s``. ``odor_cap_s`` ends ``odor_3_end`` at onset + cap (cohorts pooled
    across odor lengths count only the odor time they share); the other windows are unchanged."""
    ev = events[events["tuck"].astype(bool)] if "tuck" in events else events
    by_trial = {k: g for k, g in ev.groupby("trial_key")}
    rows = []
    for row in index.itertuples(index=False):
        if not np.isfinite(row.odor_on_s):
            continue
        e = by_trial.get(row.trial_key)
        on = e["onset_s"].to_numpy(float) if e is not None else np.empty(0)
        end = e["end_s"].to_numpy(float) if e is not None else np.empty(0)
        mask = (nan_masks or {}).get(row.trial_key)
        for name, a_ref, b_ref in WINDOWS:
            a, b = max(0.0, _bounds(row, a_ref)), min(float(row.trial_end_s), _bounds(row, b_ref))
            if odor_cap_s is not None and name == "odor_3_end":
                b = min(b, float(row.odor_on_s) + float(odor_cap_s))
            if b <= a:
                continue
            n = int(((on >= a) & (on < b)).sum())
            insufficient = False
            if mask is not None:
                isnan, fps = mask
                seg = isnan[int(round(a * fps)):int(round(b * fps))]
                insufficient = bool(seg.size == 0 or seg.mean() > MAX_NAN_FRAC)
            rows.append(dict(row._asdict(), window=name, win_start_s=a, win_end_s=b, window_len_s=b - a,
                             tucked=n > 0, n_tucks=n, at_risk=not bool(((on < a) & (end > a)).any()),
                             insufficient=insufficient))
    return pd.DataFrame(rows)


def rates(table: pd.DataFrame, by: Sequence[str], at_risk: bool = False) -> pd.DataFrame:
    """Pooled tuck rate (%) per ``by`` cell: Σ tucked / Σ trials (insufficient windows out; with
    ``at_risk`` only trials not already tucked), fly-clustered 95 % Wilson CI."""
    t = table[~table["insufficient"].astype(bool)]
    if at_risk:
        t = t[t["at_risk"].astype(bool)]
    out = []
    keys = table[list(by)].drop_duplicates()
    for k in keys.itertuples(index=False):
        g = t
        for c, v in zip(by, k):
            g = g[g[c] == v]
        if not len(g):
            out.append(dict(zip(by, k), rate=np.nan, ci_lo=np.nan, ci_hi=np.nan, n_flies=0, n_trials=0, n_tucked=0))
            continue
        r = pooled_rate_ci(g.assign(_t=g["tucked"].astype(float)), value="_t")
        out.append(dict(zip(by, k), **r, n_tucked=int(g["tucked"].sum())))
    return pd.DataFrame(out)


def exposure_index(index: pd.DataFrame) -> pd.Series:
    """1..N over each fly's ``training`` trials in trial-number order (numeric); 0 otherwise."""
    tr = index["phase"].eq("training")
    out = pd.Series(0, index=index.index, dtype=int)
    out[tr] = (index[tr].assign(_n=index.loc[tr, "trial_num"].astype(int))
               .groupby("fly_id")["_n"].rank(method="first").astype(int))
    return out


def phase_block(index: pd.DataFrame) -> pd.Series:
    """'pre' (pretest), 'exp N' (training trial N), 'post' (testing)."""
    return pd.Series([{"pretest": "pre", "testing": "post"}.get(p, f"exp {int(n)}")
                      for p, n in zip(index["phase"], index["trial_num"])], index=index.index)
