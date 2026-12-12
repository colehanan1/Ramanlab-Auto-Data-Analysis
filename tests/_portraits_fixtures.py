"""Synthetic inputs for the R phase-portrait tests."""
import json
import zlib

import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd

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


def trials_table(*, n_flies=16, reps=2, with_3oct=False, n_flies_3oct=16, oct_flies_per_batch=2):
    """A coupling_trials-like table, sorted by trial_key like the real one.
    odor10sp: fly i trained when i is even, testing, odors [IAA, IAA, hexanol, 3-octanol, paraffin] * reps.
    sensitivity: pretest and testing, odors [IAA, hexanol, 3-octanol, linalool, paraffin] * reps.
    One iaa_starve_series testing row. Each cohort's first fly gets one extra has_abdomen=False testing row.
    with_3oct: fly i in batch july_{10 + i // k}_batch_1 (k = oct_flies_per_batch, default 2) as fly
    number i % k + 1, trained when (i // k) is even, testing odors
    [IAA, hexanol, 3-octanol, 3-octanol] once, carrying the July tokens in odor_raw (acv, hexanol, 3-octonol;
    F1), plus one more fly with has_abdomen False on every trial (a PER-only fly, F4).
    odor_label = cd.ODOR_LABELS[odor]. responded = even trial_pos, tuck_onset = trial_pos % 3 == 0 ("boolean"
    dtype); both are NA on the first testing trial of each cohort's first fly."""
    IAA, PAR, HEX, OCT = "isoamylacetate-1", "paraffinoil-100", "hexanol-0.1", "3-octonol-0.1"
    rows, firsts = [], set()
    def fly(cohort, dataset, batch, number, group, starved, glue, odor_s, phases, first, raw=None):
        fid = f"{dataset}/{batch}/fly{number}"
        if first:
            firsts.add(fid)
            phases = [*phases, ("testing", phases[-1][1][:1], False)]
        for phase, odors, abd in phases:
            for o in odors:
                rows.append(dict(cohort=cohort, dataset=dataset, batch=batch, fly_number=str(number), fly_id=fid,
                                 phase=phase, odor=o, odor_raw=(raw or {}).get(o, o), odor_label=cd.ODOR_LABELS[o],
                                 group=group, starved=starved, glue=glue, odor_dur_s=odor_s, has_abdomen=abd))
    for i in range(n_flies):
        tr = i % 2 == 0
        fly("odor10sp", f"IAA-Odor10sP-{'Training' if tr else 'Control'}-24-1", "december_04_batch_1", i + 1,
            "trained" if tr else "control", True, "new", 10.0,
            [("testing", [IAA, IAA, HEX, OCT, PAR] * reps, True)], i == 0)
        fly("sensitivity", "Hex-Sensitivity-1-0.1", "november_04_batch_1", i + 1, "unstarved", False, "new", 30.0,
            [(ph, [IAA, HEX, OCT, "linalool-1", PAR] * reps, True) for ph in ("pretest", "testing")], i == 0)
    fly("iaa_starve_series", "IAA-Sensitivity-24-1", "october_08_batch_1", 1, "series", True, "new", 30.0,
        [("testing", [IAA], True)], False)
    if with_3oct:
        k = oct_flies_per_batch
        for i in range(n_flies_3oct + 1):                      # the last fly: no usable abdomen on any trial
            tr = (i // k) % 2 == 0
            fly("3oct_july", f"3Oct-{'Training' if tr else 'Control'}-24-0.1", f"july_{10 + i // k}_batch_1",
                i % k + 1, "trained" if tr else "control", True, "old", 30.0,
                [("testing", [IAA, HEX, OCT, OCT], i < n_flies_3oct)], i == 0,
                raw={IAA: "acv", HEX: "hexanol", OCT: "3-octonol"})
    df = pd.DataFrame(rows)
    df["trial_num"] = df.groupby(["fly_id", "phase"]).cumcount() + 1
    df["trial_pos"] = df.groupby("fly_id").cumcount() + 1
    df["trial_key"] = df["fly_id"] + "/" + df["phase"] + "_" + df["trial_num"].astype(str)
    # recording date and clock time differ per cohort and fly, so the figures' provenance text can be checked
    day0 = {"odor10sp": 4, "sensitivity": 14, "iaa_starve_series": 8, "3oct_july": 21}
    fno = df["fly_number"].astype(int)
    df["date"] = [f"2026-{12 if c == 'odor10sp' else 11 if c == 'sensitivity' else 10}-{day0[c] + n % 3:02d}"
                  for c, n in zip(df["cohort"], fno)]
    df["start_hour"] = 11.0 + 0.25 * fno + 0.01 * df["trial_pos"]
    df["in_window"] = True
    df["responded"] = pd.array(df["trial_pos"] % 2 == 0, dtype="boolean")
    df["tuck_onset"] = pd.array(df["trial_pos"] % 3 == 0, dtype="boolean")
    na = df["fly_id"].isin(firsts) & (df["phase"] == "testing") & (df["trial_num"] == 1)
    df.loc[na, ["responded", "tuck_onset"]] = pd.NA
    return df.sort_values("trial_key").reset_index(drop=True)


FAST = ["--workers", "1", "--n-boot", "200", "--n-perm", "199", "--n-shuffle", "3"]


def make_layer(*, with_3oct=False, n_flies=16, n_flies_3oct=16, oct_flies_per_batch=2, seed=0):
    """(trials, traces): trials_table(...) plus per_eu and abd_dist over T, float32.
    PER = sign * b * bump(T - j) + N(0, 0.02), sign = -1 for odor10sp (a PER dip) and +1 otherwise.
    abdomen = 0.5 + 0.8 * a * bump(T - j - lag) + N(0, 0.02). The lag is planted on responded trials only:
    +0.2 s odor10sp (the abdomen follows: PER leads), -0.2 s sensitivity (abdomen leads); 0 on every other
    trial and on 3Oct. a, b ~ lognormal(0, 0.3) on every trial: responders differ in timing, not in size.
    2 % of samples are NaN. Each row draws from its own RNG seeded by (seed, crc32(trial_key)), so adding rows
    changes no other row. (Scratch check while planning, n_boot 200 / n_perm 199: odor10sp raw area +0.137 but
    lead -0.137, "PER leads"; Sensitivity arms lead +0.10 to +0.11, "abdomen leads"; 3Oct lead -0.022, CI
    includes 0; responder correlograms peak at +0.200 / -0.200 s, above the 3-draw null; every primary
    contrast p = 0.005; responder splits on lead_narea p = 0.005; 3Oct batch-level test p = 0.70.)"""
    trials = trials_table(n_flies=n_flies, with_3oct=with_3oct, n_flies_3oct=n_flies_3oct,
                          oct_flies_per_batch=oct_flies_per_batch)
    lag_of, sign_of = {"odor10sp": 0.2, "sensitivity": -0.2}, {"odor10sp": -1.0}
    per = np.empty((len(trials), T.size), np.float32)
    abd = np.empty_like(per)
    for i, row in enumerate(trials.itertuples()):
        r = np.random.default_rng([seed, zlib.crc32(row.trial_key.encode())])
        j = r.uniform(-0.1, 0.1)
        a, b = r.lognormal(0, 0.3, 2)
        lag = lag_of.get(row.cohort, 0.0) if (not pd.isna(row.responded) and bool(row.responded)) else 0.0
        p = sign_of.get(row.cohort, 1.0) * b * bump(T - j) + r.normal(scale=0.02, size=T.size)
        q = 0.5 + 0.8 * a * bump(T - j - lag) + r.normal(scale=0.02, size=T.size)
        p[r.random(T.size) < 0.02] = np.nan
        q[r.random(T.size) < 0.02] = np.nan
        per[i], abd[i] = p, q
    return trials, {"keys": trials["trial_key"].to_numpy(), "t": T, "per_eu": per, "abd_dist": abd}


def install(mp, trials, traces, *, layer_dir):
    """Point coupling_data at a synthetic layer through the MonkeyPatch mp; trials=None means no data layer.
    The fake load_traces returns the requested rows in REVERSED key order: callers must re-order by 'keys'."""
    from per_analysis import coupling_data as cd
    layer_dir.mkdir(parents=True, exist_ok=True)
    (layer_dir / "coupling_build_meta.json").write_text(json.dumps({"synthetic": True}))
    mp.setattr(cd, "DATA_DIR", layer_dir)

    def load_trials(cohorts=None):
        if trials is None:
            raise FileNotFoundError(layer_dir / "coupling_trials.parquet")
        return trials.copy()

    def load_traces(keys=None, signals=None):
        pos = {k: i for i, k in enumerate(traces["keys"])}
        idx = [pos[k] for k in (traces["keys"] if keys is None else keys)][::-1]
        return {"keys": traces["keys"][idx], "t": traces["t"],
                **{s: traces[s][idx] for s in (signals or ("per_eu", "abd_dist"))}}

    def load_trials_all_hours(cohorts=None):
        if trials is None:
            raise FileNotFoundError(layer_dir / "coupling_trials.parquet")
        out = trials[trials["cohort"] == "sensitivity"].head(5).copy()      # one out-of-window Sensitivity fly
        out["fly_id"] = "Hex-Sensitivity-1-0.1/november_04_batch_9/fly99"
        out["trial_key"] = out["fly_id"] + "/" + out["phase"] + "_" + out["trial_num"].astype(str)
        out["in_window"] = False
        out["start_hour"] = 18.5
        return pd.concat([trials, out], ignore_index=True)

    mp.setattr(cd, "load_trials", load_trials)
    mp.setattr(cd, "load_trials_all_hours", load_trials_all_hours)
    mp.setattr(cd, "load_traces", load_traces)


def run_cli(root, cmd, *extra):
    from scripts.analysis import per_phase_portraits as cli   # lazy: the module tests must not need the CLI
    return cli.main([cmd, "--root", str(root), *FAST, *extra])
