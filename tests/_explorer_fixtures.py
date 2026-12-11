"""Synthetic data layer for the explorer tests (plan S Task 2): small, pinned, no real data."""
import numpy as np
import pandas as pd

from per_analysis import coupling_data as cd

N = cd.N_FRAMES
_CTRL = "IAA-Odor10sP-Control-24-1"
_TRAIN = "IAA-Odor10sP-Training-24-1"
_SENS = "IAA-Sensitivity-1-1"
_EVENT_COLS = list(cd.EVENT_COLUMNS)


def _keyof(ds, batch, fly, label):
    return f"{ds}/{batch}/fly{fly}/{label}"


def _row(ds, batch, fly, phase, num, *, cohort, group, rig, on_s, dur_s, pos):
    return dict(trial_key=_keyof(ds, batch, fly, f"{phase}_{num}"), cohort=cohort, dataset=ds, batch=batch,
                fly_number=str(fly), fly_id=f"{ds}/{batch}/fly{fly}", rig=rig, phase=phase, trial_num=num,
                trial_pos=pos, odor="isoamylacetate-1", odor_label="IAA", odor_on_s=on_s,
                odor_off_s=on_s + dur_s, odor_dur_s=dur_s, fps=40.0, group=group)


def _finish(rows, n_extra_cols=True):
    t = pd.DataFrame(rows).sort_values("trial_key").reset_index(drop=True)
    n = len(t)
    t["abdomen_unusable"] = pd.Series([None] * n, dtype=object)
    return t


def _events(rows):
    return pd.DataFrame(rows, columns=_EVENT_COLS)


def _traces(trials, per, abd_speed, abd_bend, abd_dist):
    n = len(trials)
    keys = np.array(trials["trial_key"].tolist()[::-1], dtype=str)           # reversed on purpose
    order = np.arange(n)[::-1]

    def blk(v):
        return np.repeat(np.asarray(v, dtype=np.float32)[order, None], N, axis=1)
    return {"keys": keys, "t": cd.T.copy(), "per_eu": blk(per), "abd_speed": blk(abd_speed),
            "abd_bend_rel": blk(abd_bend), "abd_dist": blk(abd_dist)}


def fake_layer():
    rows = []
    for ds, batch, group in ((_CTRL, "december_02_batch_1", "control"), (_TRAIN, "december_01_batch_1", "trained")):
        for fly in range(1, 6):
            for k in range(1, 4):
                rows.append(_row(ds, batch, fly, "testing", k, cohort="odor10sp", group=group, rig=1,
                                 on_s=29.425, dur_s=0.0, pos=6 + k))
    for fly in range(1, 4):
        for phase, pos in (("pretest", 1), ("testing", 8)):
            rows.append(_row(_SENS, "november_03_batch_1_rig_2", fly, phase, 1, cohort="sensitivity",
                             group="unstarved", rig=2, on_s=30.0, dur_s=0.0, pos=pos))
    t = _finish(rows)
    n = len(t)
    odd = np.arange(n) % 2 == 1
    sens = (t["cohort"] == "sensitivity").to_numpy()
    dur = np.where(sens, np.where(odd, 30.2, 29.4), np.where(odd, 10.1, 9.75))
    t["odor_dur_s"] = dur
    t["odor_off_s"] = t["odor_on_s"] + dur
    t["score"] = pd.array([[-1, 0, 1, 2, 3, pd.NA][i % 6] for i in range(n)], dtype="Int64")
    t["responded"] = (t["score"] >= 2).astype("boolean")
    t["human_score"] = pd.array([pd.NA] * n, dtype="Int64")
    pre_sens = sens & (t["phase"] == "pretest").to_numpy()
    t["has_abdomen"] = ~pre_sens
    t["tuck_onset"] = [i == 0 for i in range(n)]
    t["tuck_odor"] = [i in (0, 1) for i in range(n)]
    t.loc[30, "abdomen_unusable"] = "abdomen clipped by the frame edge"
    i = np.arange(n, dtype=float)
    tr = _traces(t, i, 2 * i, i - 5, 0.1 * i)
    # traces rows are in reversed table order: row for table index j sits at n-1-j
    for s in ("abd_speed", "abd_bend_rel", "abd_dist"):
        for j in np.flatnonzero(pre_sens):
            tr[s][n - 1 - j, :] = np.nan
    tr["per_eu"][n - 1, 500:520] = np.nan
    ev = _events([
        (t.loc[0, "trial_key"], "tuck", 1.0, 2.0, 1.5, 1.0, "none", "onset_0_3"),
        (t.loc[0, "trial_key"], "abd_move", 0.5, 2.0, 1.0, 5.0, "up", "onset_0_3"),
        (t.loc[1, "trial_key"], "tuck", 5.0, 6.0, 5.5, 1.0, "none", "during"),
        (t.loc[2, "trial_key"], "tuck", -5.0, -4.0, -4.5, 1.0, "none", "before"),
        (t.loc[3, "trial_key"], "extension", 2.0, 3.0, 2.5, 1.0, "none", "onset_0_3"),
    ])
    return t, tr, ev


def mini_layer(values_by_fly):
    rows, vals = [], []
    for fly, vs in values_by_fly.items():
        for k, v in enumerate(vs, 1):
            rows.append(_row(_TRAIN, "december_01_batch_1", fly, "testing", k, cohort="odor10sp",
                             group="trained", rig=1, on_s=29.425, dur_s=10.0, pos=6 + k))
            vals.append((rows[-1]["trial_key"], v))
    t = _finish(rows)
    n = len(t)
    t["score"] = pd.array([2] * n, dtype="Int64")
    t["responded"] = pd.array([True] * n, dtype="boolean")
    t["human_score"] = pd.array([pd.NA] * n, dtype="Int64")
    t["has_abdomen"] = True
    t["tuck_onset"] = False
    t["tuck_odor"] = False
    v = dict(vals)
    x = np.array([v[k] for k in t["trial_key"]], dtype=float)
    return t, _traces(t, x, x, x, x), _events([])


def _keys():
    t, _, _ = fake_layer()
    return t["trial_key"].tolist()


_K = _keys()
K0, K1, K2, K3 = _K[0], _K[1], _K[2], _K[3]
KS_PRE = _K[30]
