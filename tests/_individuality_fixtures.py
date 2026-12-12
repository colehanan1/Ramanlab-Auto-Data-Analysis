"""Synthetic ``coupling_trials`` rows and traces for the O (individuality) tests."""
import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd

_ODORS = list(cd.ODOR_LABELS)
_IAA = "isoamylacetate-1"
_PARAFFIN = "paraffinoil-100"
_DAY0 = {"odor10sp": "2031-03-05", "sensitivity": "2030-01-02", "3oct_july": "2029-07-10"}   # fictional test days


def _odor_order(rng, kind, n_trials):
    if kind == "odor10sp":
        mid = [o for o in _ODORS if o != _IAA]
        mid = [mid[i] for i in rng.permutation(len(mid))]
        return [_IAA, *mid, _IAA][:n_trials]
    if kind == "sensitivity":
        return [_ODORS[i] for i in rng.permutation(len(_ODORS))][:n_trials]
    pool = [o for o in _ODORS if o != _PARAFFIN]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    return [pool[i % len(pool)] for i in range(n_trials)]


def make_trials_and_traces(*, seed: int = 0, with_3oct: bool = False, small_cohort: str | None = None):
    rng = np.random.default_rng(seed)
    n_b = lambda c, default: 1 if small_cohort == c else default       # noqa: E731
    specs = [("odor10sp", "IAA-Odor10sP-Training-24-1", "trained", n_b("odor10sp", 4), ("testing",), 9, True, "new"),
             ("odor10sp", "IAA-Odor10sP-Control-24-1", "control", n_b("odor10sp", 4), ("testing",), 9, True, "new"),
             ("sensitivity", "IAA-Sensitivity-1-1", "unstarved", n_b("sensitivity", 3), ("pretest", "testing"), 8, False, "new"),
             ("sensitivity", "Hex-Sensitivity-1-0.1", "unstarved", n_b("sensitivity", 3), ("pretest", "testing"), 8, False, "new")]
    if with_3oct:
        specs += [("3oct_july", "3Oct-Training-24-0.1", "trained", n_b("3oct_july", 2), ("testing",), 8, True, "old"),
                  ("3oct_july", "3Oct-Control-24-0.1", "control", n_b("3oct_july", 2), ("testing",), 8, True, "old")]
    rows, sig = [], {s: [] for s in ("abd_moving", "abd_speed", "abd_dist")}
    for cohort, dataset, group, n_batch, phases, n_trials, starved, glue in specs:
        first_ds_batch = "november_24_batch_1" if cohort == "odor10sp" else None
        for b in range(1, n_batch + 1):
            batch = first_ds_batch if (first_ds_batch and b == 1) else f"batch_{b}_{dataset[:3]}"
            test_date = (pd.Timestamp(_DAY0[cohort]) + pd.Timedelta(days=7 * (b - 1))).strftime("%Y-%m-%d")
            orders = {ph: _odor_order(rng, cohort, n_trials) for ph in phases}
            for n in range(1, 4):
                per_only = cohort == "3oct_july" and group == "trained" and b == 1 and n == 1
                u = rng.normal()
                q = float(np.clip(0.4 + 0.2 * u, 0, 0.95))
                fly_id = f"{dataset}/{batch}/fly{n}"
                n_pre = n_trials if "pretest" in phases else 0
                for ph in phases:
                    for k in range(1, n_trials + 1):
                        has_abd = (not per_only) and rng.random() > 0.05
                        pos = k if ph == "pretest" else n_pre + 6 + k
                        if has_abd:
                            qt = float(np.clip(q + rng.normal(0, 0.08), 0, 1))
                            mv = np.zeros(cd.N_FRAMES, np.float32)
                            mv[cd.ONSET_FRAME - 400: cd.ONSET_FRAME - 400 + round(qt * 400)] = 1
                            mv[cd.ONSET_FRAME: cd.ONSET_FRAME + round(min(qt + 0.1, 1) * 400)] = 1
                            sp = (30 * mv + np.abs(rng.normal(0, 2, cd.N_FRAMES))).astype(np.float32)
                            ds = rng.normal(0.3, 0.05 + 0.1 * q, cd.N_FRAMES).astype(np.float32)
                        else:
                            mv = sp = ds = np.full(cd.N_FRAMES, np.nan, np.float32)
                        sig["abd_moving"].append(mv); sig["abd_speed"].append(sp); sig["abd_dist"].append(ds)
                        rows.append(dict(
                            trial_key=f"{fly_id}/{ph}_{k}", cohort=cohort, dataset=dataset, batch=batch, date=test_date,
                            fly_number=n, fly_id=fly_id, group=group, starved=starved, glue=glue, phase=ph,
                            trial_num=k, trial_pos=pos, odor=orders[ph][k - 1], has_abdomen=bool(has_abd),
                            rest_per_eu=1.5 + 0.2 * u + rng.normal(0, 0.05),
                            responded=bool(rng.random() < 1 / (1 + np.exp(-u))),
                            tuck_onset=bool(rng.random() < 0.25)))
    trials = pd.DataFrame(rows)
    traces = {"keys": trials["trial_key"].to_numpy(str), "t": cd.T.copy()}
    for s, v in sig.items():
        traces[s] = np.vstack(v).astype(np.float32)
    return trials, traces
