"""Q (odor decoding): trial sets, odor order, features, folds, models, nulls and the CLI on a synthetic layer."""
import json
import zlib

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import odor_decoding as od

PANEL = ["isoamylacetate-1", "hexanol-0.1", "3-octonol-0.1", "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1",
         "linalool-1", "paraffinoil-100"]
_W = np.random.default_rng(123).normal(size=(8, 7))          # planted odor -> signal response, fixed
_OTHERS7 = [o for o in PANEL if o != "paraffinoil-100"]
_SENS_DS = ["IAA-Sensitivity-1-1", "Hex-Sensitivity-1-0.1", "3Oct-Sensitivity-1-0.1", "Paraffin-Sensitivity-1-100"]
_JULY_ODORS = ["isoamylacetate-1", "hexanol-0.1", "benzaldehyde-0.1", "citral-1", "ethylbutyrate-1", "linalool-1"]


def _cell_z(cell, n_sig=7, n_bins=20):
    return np.random.default_rng(zlib.crc32(cell.encode())).normal(size=(n_sig, n_bins))


def fake_layer(n_o10=12, n_sens=12, *, n_3oct=0, flies_per_batch=3, planted=0.0, planted_in="abdomen",
               habituation=0.0, drift=0.0, batch_signature=0.0, traces=True, seed=0):
    """Shaped like cd.load_trials() / cd.load_traces(); batch-mates share one odor order (Facts)."""
    rng = np.random.default_rng(seed)
    orders = {}

    def order(dataset, batch, phase, make):
        key = (dataset, batch, phase)
        if key not in orders:
            orders[key] = make()
        return orders[key]

    rows = []
    specs = [("odor10sp", n_o10, ["IAA-Odor10sP-Training-24-1", "IAA-Odor10sP-Control-24-1"], "december_{:02d}_batch_1", 1),
             ("sensitivity", n_sens, _SENS_DS, "november_{:02d}_batch_1", 10),
             ("3oct_july", n_3oct, ["3Oct-Training-24-0.1", "3Oct-Control-24-0.1"], "july_{:02d}_batch_1", 20)]
    for cohort, n, datasets, bfmt, b0 in specs:
        for i in range(n):
            dataset = datasets[i % len(datasets)]
            j = i // len(datasets)
            b, k = j // flies_per_batch, 1 + j % flies_per_batch
            batch = bfmt.format(b0 + b)
            fly_id = f"{dataset}/{batch}/fly{k}"
            if cohort == "odor10sp":
                phases = {"testing": order(dataset, batch, "testing", lambda: ["isoamylacetate-1"] + list(rng.permutation(
                    [o for o in PANEL if o != "isoamylacetate-1"])) + ["isoamylacetate-1"])}
                dur = 10
            elif cohort == "sensitivity":
                par = dataset != "IAA-Sensitivity-1-1"
                phases = {}
                for ph in ("pretest", "testing"):
                    o7 = order(dataset, batch, ph, lambda: list(rng.permutation(_OTHERS7)))
                    phases[ph] = (["paraffinoil-100"] + o7 if ph == "pretest" else o7 + ["paraffinoil-100"]) if par else o7
                dur = 30
            else:
                phases = {"testing": order(dataset, batch, "testing", lambda: ["3-octonol-0.1"] + list(
                    rng.permutation(_JULY_ODORS)) + ["3-octonol-0.1"])}
                dur = 30
            n_pre = len(phases.get("pretest", []))
            for ph, odors in phases.items():
                for tn, odor in enumerate(odors, 1):
                    pos = tn if ph == "pretest" else n_pre + 6 + tn
                    grp = ("trained" if "Training" in dataset else "control") if cohort != "sensitivity" else "unstarved"
                    rows.append(dict(trial_key=f"{fly_id}/{ph}_{tn}", cohort=cohort, dataset=dataset, batch=batch,
                                     fly_number=k, fly_id=fly_id, rig=1 + b % 3, phase=ph, trial_num=tn, trial_pos=pos,
                                     odor=odor, odor_label=cd.ODOR_LABELS[odor], rest_per_eu=1.5 + drift * pos,
                                     has_abdomen=True, abdomen_unusable=pd.NA, group=grp,
                                     starved=cohort != "sensitivity", glue="new", odor_dur_s=dur))
    trials = pd.DataFrame(rows).reset_index(drop=True)
    if not traces:
        return trials, {}
    n = len(trials)
    t = (np.arange(cd.N_FRAMES) - cd.ONSET_FRAME) / cd.FPS
    sigs = od.LOAD_SIGNALS
    tr = {"keys": trials["trial_key"].to_numpy(), "t": t}
    for s in sigs:
        tr[s] = rng.normal(size=(n, cd.N_FRAMES)).astype("float32")
    tr["abd_bend"] = (tr["abd_bend_rel"] + 20.0).astype("float32")
    pos = trials["trial_pos"].to_numpy(float)
    if drift:
        ramp = ((t + 10) / 45)[None, :]
        for s in sigs:
            tr[s] += (drift * pos[:, None] * ramp).astype("float32")
    win = (t >= 0.5) & (t < 3.0)
    if habituation:
        h = habituation * (1 - (pos - 1) / 15)
        for s in sigs:
            tr[s][:, win] += h[:, None].astype("float32")
    if planted:
        oi = np.array([PANEL.index(o) for o in trials["odor"]])
        fam = od.FAMILIES[planted_in]
        for si, s in enumerate(od.FAMILIES["both"]):
            if s in fam:
                tr[s][:, win] += (planted * _W[oi, si])[:, None].astype("float32")
    if batch_signature:
        cells = (trials["dataset"] + "|" + trials["batch"] + "|" + trials["phase"] + "|" + trials["trial_num"].astype(str))
        zc = {c: _cell_z(c) for c in cells.unique()}
        for si, s in enumerate(od.FAMILIES["both"]):
            add = np.stack([np.repeat(zc[c][si], 20) for c in cells]) * batch_signature     # (n, 400)
            tr[s][:, cd.ONSET_FRAME:cd.ONSET_FRAME + 400] += add.astype("float32")
    return trials, tr


def flies_xy(n_flies=60, n_classes=8, p=40, *, signal=0.0, cols=slice(None), iaa_twice=0, seed=0):
    rng = np.random.default_rng(seed)
    y, g = [], []
    for i in range(n_flies):
        ys = list(rng.permutation(n_classes))
        if i < iaa_twice:
            ys.append(0)
        y += ys
        g += [f"fly{i:03d}"] * len(ys)
    y = np.array(y)
    X = rng.normal(size=(len(y), p))
    if signal > 0:
        M = np.random.default_rng(99).normal(size=(n_classes, p))
        X[:, cols] += signal * M[y][:, cols]
    return X, y, np.array(g)


def test_select_keeps_both_iaa_trials_and_only_the_decoded_cohorts():
    trials, _ = fake_layer(n_o10=4, n_sens=4, n_3oct=3, traces=False)
    starve = trials.head(3).assign(cohort="iaa_starve_series", trial_key=lambda d: "s/" + d["trial_key"])
    trials = pd.concat([trials, starve], ignore_index=True)
    classes = od.class_order(trials.loc[trials["cohort"].isin(od.TRAIN_COHORTS), "odor"], PANEL)
    sel, drops = od.select_decoding_trials(trials, np.ones(len(trials), bool), classes)
    assert classes == PANEL and set(sel["cohort"]) == {"odor10sp", "sensitivity"}
    iaa = sel[sel["cohort"].eq("odor10sp") & sel["odor"].eq("isoamylacetate-1")]
    assert (iaa.groupby("fly_id").size() == 2).all()
    assert sel["y"].tolist() == [classes.index(o) for o in sel["odor"]]
    assert (trials.loc[sel["row"], "trial_key"].to_numpy() == sel["trial_key"].to_numpy()).all()
    d = drops.set_index(["cohort", "reason"])["n_trials"]
    assert d[("3oct_july", "cohort not decoded")] == 3 * 8 and d[("iaa_starve_series", "cohort not decoded")] == 3


def test_select_drops_trials_without_enough_tracking_and_counts_why():                 # Review Focus 4
    trials, _ = fake_layer(n_o10=3, n_sens=3, traces=False)
    ok = np.ones(len(trials), bool)
    ok[:3] = False
    gone = trials["fly_id"].eq(trials["fly_id"].iloc[-1]).to_numpy()   # a fly without usable abdomen (F4)
    trials.loc[gone, "abdomen_unusable"] = "abdomen clipped by the frame edge"
    ok[gone] = False
    sel, drops = od.select_decoding_trials(trials, ok, PANEL)
    assert len(sel) == len(trials) - 3 - gone.sum() and 0 not in set(sel["row"])
    d = drops.set_index(["cohort", "reason"])
    assert d.loc[("odor10sp", "tracking < 50 % finite"), "n_trials"] == 3
    assert d.loc[("odor10sp", "tracking < 50 % finite"), "n_flies"] == 1
    assert d.loc[("sensitivity", "abdomen unusable"), "n_flies"] == 1


def test_decodable_mask_needs_half_finite_in_both_windows_for_every_signal():
    _, tr = fake_layer(n_o10=1, n_sens=0)                    # 9 trials
    tr["per_eu"][0, 0:240] = np.nan                          # pre window 40 % finite -> out
    tr["tip_dv"][1, 400:700] = np.nan                        # evoked window 37.5 % finite -> out
    tr["abd_speed"][2, 0:150] = np.nan                       # pre window 62.5 % finite -> kept
    tr["abd_bend"][3, :] = np.nan                            # not a decoding signal -> kept
    assert od.decodable_mask(tr).tolist() == [False, False, True, True] + [True] * 5


def test_class_order_and_shared_classes():
    assert PANEL == list(cd.ODOR_LABELS)                     # the panel is branch 0's odor list
    assert od.class_order(["linalool-1", "mystery-1", "isoamylacetate-1", "mystery-1"], PANEL) == \
        ["isoamylacetate-1", "linalool-1", "mystery-1"]
    assert od.shared_classes(PANEL, ["3-octonol-0.1", "isoamylacetate-1", "mystery-1"], PANEL) == \
        ["isoamylacetate-1", "3-octonol-0.1"]


def test_fixed_positions_finds_the_protocol_order():
    trials, _ = fake_layer(n_o10=40, n_sens=40, n_3oct=16, traces=False)
    fx = od.fixed_positions(trials).set_index(["dataset", "phase", "odor"])["positions"]
    assert fx[("IAA-Odor10sP-Training-24-1", "testing", "isoamylacetate-1")] == "1,9"
    assert fx[("Paraffin-Sensitivity-1-100", "pretest", "paraffinoil-100")] == "1"
    assert fx[("Paraffin-Sensitivity-1-100", "testing", "paraffinoil-100")] == "8"
    assert fx[("3Oct-Training-24-0.1", "testing", "3-octonol-0.1")] == "1,8"
    assert ("IAA-Odor10sP-Training-24-1", "testing", "citral-1") not in fx.index


def test_odor_order_table_counts_trials_and_flies_per_position():
    trials, _ = fake_layer(n_o10=4, n_sens=0, traces=False)
    t = od.odor_order_table(trials)
    first = t[t["trial_num"].eq(1)]
    assert set(first["odor"]) == {"isoamylacetate-1"} and first["n_flies"].sum() == 4
    assert t["n_trials"].sum() == len(trials)


def test_meets_floor_needs_8_flies_and_20_trials():
    assert od.meets_floor(20, 8) and not od.meets_floor(19, 8) and not od.meets_floor(200, 7)


def test_fake_layer_gives_batch_mates_one_order_and_session_positions():              # Facts
    trials, _ = fake_layer(n_o10=12, n_sens=24, n_3oct=6, traces=False)
    assert trials.groupby(["dataset", "batch", "phase", "trial_num"])["odor"].nunique().max() == 1
    assert trials.groupby(["dataset", "batch"])["fly_id"].nunique().eq(3).all()
    o10 = trials[trials["cohort"].eq("odor10sp")]
    assert o10.groupby("fly_id")["trial_pos"].apply(list).map(lambda p: p == list(range(7, 16))).all()
    par = trials[trials["dataset"].eq("Paraffin-Sensitivity-1-100") & trials["phase"].eq("testing")]
    assert par["trial_pos"].min() == 8 + 6 + 1


def test_decoding_set_mask_is_the_shared_selector_without_3oct():                      # D1
    trials, _ = fake_layer(n_o10=2, n_sens=4, n_3oct=2, traces=False)
    for s in cd.SENSITIVITY_SETS:
        want = cd.contrast_set_mask(trials, s) & trials["cohort"].isin(od.TRAIN_COHORTS)
        assert od.decoding_set_mask(trials, s).tolist() == want.tolist()
    sens = trials["cohort"].eq("sensitivity").to_numpy()
    assert set(trials.loc[od.decoding_set_mask(trials, "pre") & sens, "phase"]) == {"pretest"}
    assert not od.decoding_set_mask(trials, "pooled")[trials["cohort"].eq("3oct_july").to_numpy()].any()


def test_select_restricted_to_a_set_counts_the_phase_drops():                          # D1
    trials, _ = fake_layer(n_o10=4, n_sens=8, traces=False)
    ok = np.ones(len(trials), bool)
    pooled, _ = od.select_decoding_trials(trials, ok, PANEL, in_set=od.decoding_set_mask(trials, "pooled"))
    post, drops = od.select_decoding_trials(trials, ok, PANEL, in_set=od.decoding_set_mask(trials, "post"))
    assert not (post["cohort"].eq("sensitivity") & post["phase"].eq("pretest")).any()
    o10 = lambda d: d.loc[d["cohort"].eq("odor10sp"), "trial_key"].tolist()
    assert o10(post) == o10(pooled) == o10(trials)          # the starved side is the same in every set
    n_pre = int((trials["cohort"].eq("sensitivity") & trials["phase"].eq("pretest")).sum())
    assert drops.set_index(["cohort", "reason"]).loc[("sensitivity", "phase not in set"), "n_trials"] == n_pre
