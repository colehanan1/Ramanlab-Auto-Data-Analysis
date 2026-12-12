"""Synthetic abdomen traces for the M lead-lag simulation tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd
from per_analysis import leadlag as ll
from per_analysis import leadlag_sim as sim


def movement_speed(x: np.ndarray) -> np.ndarray:
    """The data layer's ``abd_speed`` filter (``abdomen_phase.movement_table``): 0.1 s median, |d/dt|, then a
    centred 5-sample (0.1 s) rolling mean that ``per_speed`` lacks."""
    s = sim.speed_from_position(x)
    flat = np.atleast_2d(s)
    out = pd.DataFrame(flat.T).rolling(5, center=True, min_periods=1).mean().to_numpy().T
    return out.reshape(s.shape)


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
    speed = movement_speed(bend)                       # the real abd_speed's filter (plan Task 6)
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


# ---------------------------------------------------------------------------------------------
# A synthetic coupling data layer (trials, events, traces) with a planted abdomen-PER lag
# ---------------------------------------------------------------------------------------------
_ODORS = (("isoamylacetate-1", "IAA"), ("hexanol-0.1", "Hexanol"))
_EXTRA_ODOR = ("linalool-1", "Linalool")


def _ramp_trace(t, onset, ramp_s, amp, hold_s):
    """0 -> amp over ``ramp_s`` from ``onset``, hold ``hold_s``, back to 0 over ``ramp_s``."""
    knots = [onset, onset + ramp_s, onset + ramp_s + hold_s, onset + 2 * ramp_s + hold_s]
    return np.interp(t, knots, [0.0, amp, amp, 0.0], left=0.0, right=0.0)


def _trial_layer(rng, key, odor_s, lag_frames, *, outside, quiet=False):
    """One trial: arrays ``per_eu, abd_bend`` and its event rows (detector onsets jittered by +-1 frame).

    A ``quiet`` trial has all its early movements after odor onset, so it has no pre-odor PER event
    (the simulation fits its noise model on such trials).
    """
    t = cd.T
    lo = 0.5 if quiet else -8.0
    while True:
        early = _onsets(rng, n=3, lo=lo, hi=8.0, gap=3.0)
        late = rng.uniform(12.0, 30.0)
        if late - early[-1] >= 3.0:
            break
    onsets = np.append(early, late)
    bend = np.zeros(len(t))
    per = np.zeros(len(t))
    ev = []
    for j, a in enumerate(onsets):
        amp = rng.uniform(10, 30) * rng.choice([-1.0, 1.0])
        bend += _ramp_trace(t, a, rng.uniform(0.2, 0.6), amp, rng.uniform(0.5, 1.5))
        ev.append(("abd_move", a, a + 1.0, np.sign(amp) * abs(amp), "up" if amp > 0 else "down"))
        p_on = a - lag_frames / cd.FPS
        if j % 2 == 0:
            per += _ramp_trace(t, p_on, 0.1, -0.4, 0.6)
            ev.append(("tuck", p_on, p_on + 0.8, -0.4, "down"))
        else:
            per += _ramp_trace(t, p_on, 0.25, 0.6, 0.6)
            ev.append(("extension", p_on, p_on + 1.0, 0.6, "up"))
    for cand in rng.permutation(np.arange(-9.0, 33.0, 0.5)):                 # one PER event far from any movement
        if np.min(np.abs(onsets - cand)) >= 2.5 and cand > 0:
            per += _ramp_trace(t, cand, 0.25, 0.6, 0.6)
            ev.append(("extension", cand, cand + 1.0, 0.6, "up"))
            break
    if outside:                                                              # detector events beyond the trace
        ev.append(("tuck", -25.0, -24.0, -0.4, "down"))
        ev.append(("abd_move", 37.0, 38.0, 12.0, "up"))
    bend += sim.ar1_noise(bend.shape, 0.5, 0.5, rng)
    per += sim.ar1_noise(per.shape, 0.5, 0.01, rng)
    rows = []
    for kind, on, end, amp, direction in ev:
        det = on + rng.uniform(-1, 1) / cd.FPS
        rows.append(dict(trial_key=key, kind=kind, onset_s=det, end_s=end, peak_s=0.5 * (det + end), amp=amp,
                         direction=direction, window=cd.window_of(det, odor_s)))
    return per, bend, rows


# Test dates per cohort (fly f gets day f % 3), deliberately unlike the real ones (Fix1212): a typed-in real date or
# month tag can never match what the code reads off these trials.
FIXTURE_DAYS = {"odor10sp": ("2031-03-01", "2031-03-02", "2031-03-03"),
                "sensitivity": ("2031-01-10", "2031-01-11", "2031-01-12"),
                "3oct_july": ("2030-07-20", "2030-07-21", "2030-07-22")}


def make_layer(*, n_flies: int = 10, lag_frames: float = -2.0, with_3oct: bool = False, extra_odor: bool = False,
               n_flies_3oct: int | None = None, seed: int = 0) -> dict:
    """Synthetic ``trials``, ``events``, ``traces`` with planted lag ``lag_frames`` (abdomen - PER, frames)."""
    rng = np.random.default_rng(seed)
    specs = [("IAA-Odor10sP-Training-24-1", "odor10sp", "trained", ("testing",), 10.0, "new", True, n_flies),
             ("IAA-Odor10sP-Control-24-1", "odor10sp", "control", ("testing",), 10.0, "new", True, n_flies),
             ("IAA-Sensitivity-1-1", "sensitivity", "unstarved", ("pretest", "testing"), 30.0, "new", False, n_flies),
             ("Hex-Sensitivity-1-0.1", "sensitivity", "unstarved", ("pretest", "testing"), 30.0, "new", False,
              n_flies)]
    if with_3oct:
        n3 = n_flies if n_flies_3oct is None else n_flies_3oct
        specs += [("3Oct-Training-24-0.1", "3oct_july", "trained", ("testing",), 30.0, "old", True, n3),
                  ("3Oct-Control-24-0.1", "3oct_july", "control", ("testing",), 30.0, "old", True, n3)]
    trial_rows, ev_rows, pers, bends = [], [], [], []
    n_pairs = n_outside = 0
    counter = 0
    for dataset, cohort, group, phases, odor_s, glue, starved, nf in specs:
        odors = list(_ODORS) + ([_EXTRA_ODOR] if (extra_odor and cohort == "sensitivity") else [])
        for f in range(nf):
            batch = f"batch_{f % 2 + 1}"
            fly_id = f"{dataset}/{batch}/{f + 1}"
            for phase in phases:
                num = 0
                for odor, label in odors:
                    for _ in range(2):
                        num += 1
                        counter += 1
                        key = f"{dataset}/{batch}/{f + 1}/{phase}_{num}"
                        outside = counter % 5 == 0
                        per, bend, rows = _trial_layer(rng, key, odor_s, lag_frames, outside=outside, quiet=counter % 3 == 0)
                        n_pairs += sum(r["kind"] != "abd_move" for r in rows if -10.0 <= r["onset_s"] < 35.0) - 1
                        n_outside += 2 if outside else 0
                        ev_rows += rows
                        pers.append(per)
                        bends.append(bend)
                        pre = [r for r in rows if r["onset_s"] < 0]
                        trial_rows.append(dict(
                            trial_key=key, cohort=cohort, dataset=dataset, batch=batch, fly_number=str(f + 1),
                            fly_id=fly_id, date=FIXTURE_DAYS[cohort][f % 3], phase=phase, trial_num=num,
                            odor=odor, odor_label=label,
                            odor_on_s=30.0, odor_off_s=30.0 + odor_s, odor_dur_s=odor_s, group=group,
                            starved=starved, glue=glue, has_abdomen=True,
                            n_ext_pre=sum(r["kind"] == "extension" for r in pre),
                            n_tucks_pre=sum(r["kind"] == "tuck" for r in pre),
                            odor_raw="acv" if (cohort == "3oct_july" and odor == "isoamylacetate-1") else label))
    per_eu = np.array(pers)
    bend = np.array(bends)
    traces = {"keys": np.array([r["trial_key"] for r in trial_rows]), "t": cd.T.copy(),
              "per_eu": per_eu.astype(np.float32), "abd_bend": bend.astype(np.float32),
              "per_speed": sim.speed_from_position(per_eu).astype(np.float32),
              "abd_speed": movement_speed(bend).astype(np.float32)}           # as the data layer stores it
    trials = pd.DataFrame(trial_rows).sort_values("trial_key").reset_index(drop=True)
    return dict(trials=trials, events=pd.DataFrame(ev_rows), traces=traces, n_planted_pairs=int(n_pairs),
                n_outside=int(n_outside))


def install(monkeypatch, module, layer) -> None:
    """Make ``module.cd.load_trials / load_events / load_traces`` serve ``layer``."""
    def load_trials(cohorts=None):
        tr = layer["trials"]
        if cohorts is not None:
            tr = tr[tr["cohort"].isin(list(cohorts))]
        return tr.sort_values("trial_key").reset_index(drop=True).copy()

    def load_events(kinds=None):
        ev = layer["events"]
        if kinds is not None:
            ev = ev[ev["kind"].isin(list(kinds))]
        return ev.reset_index(drop=True).copy()

    def load_traces(keys=None, signals=None):
        tr = layer["traces"]
        keys = [str(k) for k in (load_trials()["trial_key"] if keys is None else keys)]
        pos = {k: i for i, k in enumerate(tr["keys"])}
        sel = np.array([pos[k] for k in keys], dtype=int)
        out = {"keys": np.array(keys, dtype=str), "t": cd.T.copy()}
        for s in (["per_eu", "per_speed", "abd_bend", "abd_speed"] if signals is None else signals):
            out[s] = tr[s][sel]
        return out

    monkeypatch.setattr(module.cd, "load_trials", load_trials)
    monkeypatch.setattr(module.cd, "load_events", load_events)
    monkeypatch.setattr(module.cd, "load_traces", load_traces)


def write_fake_c_g(root, layer) -> None:
    """Fake C2 / G2 comparison inputs under ``root`` (known medians and peaks)."""
    from pathlib import Path
    root = Path(root)
    (root / "C_abdomen_coupling").mkdir(parents=True, exist_ok=True)
    (root / "G_abdomen_phase").mkdir(parents=True, exist_ok=True)
    (root / "_data").mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("tuck", "extension"):
        for group, med, pct in (("Odor10sP Control", -0.05, 60.0), ("Odor10sP Trained", -0.05, 58.0),
                                ("Unstarved", 0.0, 50.0)):
            rows.append(dict(kind=kind, group=group, when="all", n_events=100, n_flies=20, median_lag_s=med,
                             abdomen_first_pct=pct, p_holm=0.5))
    pd.DataFrame(rows).to_csv(root / "C_abdomen_coupling" / "C2_curl_within_1s.csv", index=False)
    pd.DataFrame([dict(group=g, n_trials=100, peak_r=0.2, peak_lag_s=lag, r_at_0=0.1, null_r_at_0=0.0)
                  for g, lag in (("Odor10sP Trained", -0.1), ("Odor10sP Control", -0.1),
                                 ("Sensitivity", 0.0))]).to_csv(
        root / "G_abdomen_phase" / "G2_speed_xcorr.csv", index=False)
    tr = layer["trials"]
    tr = tr[tr["cohort"].isin(["odor10sp", "sensitivity"])]
    keys = np.array([f"{d}/{k}" for d, k in zip(tr["dataset"], tr["trial_key"])])
    lag_s = np.arange(-50, 51) / 10.0
    xc = np.tile(0.2 * np.exp(-0.5 * ((lag_s + 0.1) / 0.5) ** 2), (len(keys), 1))
    np.savez(root / "_data" / "abdomen_phase_xcorr.npz", xc=xc, xn=0.0 * xc, keys=keys)


def build_and_analyze(root, monkeypatch, **layer_kw) -> dict:
    """Install a synthetic layer, write fake C/G inputs, run ``build`` then ``analyze`` on ``root``."""
    from scripts.analysis import per_leadlag as pl
    lay = make_layer(**layer_kw)
    install(monkeypatch, pl, lay)
    write_fake_c_g(root, lay)
    assert pl.main(["build", "--root", str(root), "--workers", "1"]) == 0
    assert pl.main(["analyze", "--root", str(root), "--n-boot", "100", "--n-perm", "200", "--n-jitter", "100"]) == 0
    return lay
