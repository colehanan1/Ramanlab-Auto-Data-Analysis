"""Synthetic inputs for the R phase-portrait tests."""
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


def trials_table(*, n_flies=16, reps=2, with_3oct=False, n_flies_3oct=16):
    """A coupling_trials-like table, sorted by trial_key like the real one.
    odor10sp: fly i trained when i is even, testing, odors [IAA, IAA, hexanol, 3-octanol, paraffin] * reps.
    sensitivity: pretest and testing, odors [IAA, hexanol, 3-octanol, linalool, paraffin] * reps.
    One iaa_starve_series testing row. Each cohort's first fly gets one extra has_abdomen=False testing row.
    with_3oct: fly i in batch july_{10 + i // 2}_batch_1, trained when (i // 2) is even, testing odors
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
        for i in range(n_flies_3oct + 1):                      # the last fly: no usable abdomen on any trial
            tr = (i // 2) % 2 == 0
            fly("3oct_july", f"3Oct-{'Training' if tr else 'Control'}-24-0.1", f"july_{10 + i // 2}_batch_1",
                i % 2 + 1, "trained" if tr else "control", True, "old", 30.0,
                [("testing", [IAA, HEX, OCT, OCT], i < n_flies_3oct)], i == 0,
                raw={IAA: "acv", HEX: "hexanol", OCT: "3-octonol"})
    df = pd.DataFrame(rows)
    df["trial_num"] = df.groupby(["fly_id", "phase"]).cumcount() + 1
    df["trial_pos"] = df.groupby("fly_id").cumcount() + 1
    df["trial_key"] = df["fly_id"] + "/" + df["phase"] + "_" + df["trial_num"].astype(str)
    df["responded"] = pd.array(df["trial_pos"] % 2 == 0, dtype="boolean")
    df["tuck_onset"] = pd.array(df["trial_pos"] % 3 == 0, dtype="boolean")
    na = df["fly_id"].isin(firsts) & (df["phase"] == "testing") & (df["trial_num"] == 1)
    df.loc[na, ["responded", "tuck_onset"]] = pd.NA
    return df.sort_values("trial_key").reset_index(drop=True)
