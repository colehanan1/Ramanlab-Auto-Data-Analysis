"""Cohort-dependent pieces of Part A (tuck timing) and Part C (abdomen coupling).

Pure functions on the per-trial tuck summary (``trial_tuck_summary.csv``: one row per trial with
``fly_id``, ``group``, ``odor``, ``trial_pos``, ``tucked_odor``, ``tucked_onset``, ``insufficient``),
so the IAA-Odor10sP numbers stay exactly as before and another cohort (30 s odor, other repeat
odor, no paraffin trial) runs the same code path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from per_analysis.cohort import Cohort
from per_analysis.stats import holm

ODOR_SLUG = {"isoamyl": "iaa"}   # file-name tag of the repeated odor (keeps Odor10sP's A9 name)


def onset_hist_bins(odor_s: float, pre_s: float = 30.0, post_s: float = 30.0, step: float = 1.0) -> np.ndarray:
    """1 s bins from ``pre_s`` before odor onset to ``post_s`` after odor offset
    (10 s odor -> -30..40 s, the Odor10sP figure; 30 s odor -> -30..60 s)."""
    return np.arange(-pre_s, odor_s + post_s + step / 2, step)


def repeat_file_stem(cohort: Cohort) -> str:
    a, b = cohort.repeat_trials
    tag = ODOR_SLUG.get(cohort.trained_odor, cohort.trained_odor.replace("-", ""))
    return f"A9_{tag}_first_vs_trial{b}" if a == 0 else f"A9_{tag}_trial{a}_vs_trial{b}"


def repeat_odor_mcnemar(pt: pd.DataFrame, prefix: str, trials: tuple[int, int]) -> pd.DataFrame:
    """The repeated odor (name starting with ``prefix``) at testing trials ``trials`` = (a, b) in the
    same flies: tucked during the odor at a vs at b, exact McNemar (binomial on discordant flies),
    for all flies and per group. Flies missing either trial (or with it insufficient) are out.
    Columns: group, n_flies, tucked_trial{a}, tucked_trial{b}, only_trial{a}, only_trial{b},
    mcnemar_exact_p. ``a == 0`` = the first presentation is shuffled: each fly's presentation before
    ``b`` stands in as "trial 0"."""
    from scipy.stats import binomtest
    a, b = (int(t) for t in trials)
    rep = pt[pt["odor"].astype(str).str.lower().str.startswith(prefix.lower())]
    if a == 0:
        rep = rep.assign(trial_pos=np.where(rep["trial_pos"].astype(int) < b, 0, rep["trial_pos"].astype(int)))
    sel = rep[rep["trial_pos"].astype(int).isin([a, b]) & ~rep["insufficient"].astype(bool)]
    wide = sel.pivot_table(index=["fly_id", "group"], columns="trial_pos", values="tucked_odor",
                           aggfunc="max").reindex(columns=[a, b]).dropna()
    rows = []
    for g, d in [("all", wide)] + list(wide.groupby(level="group")):
        only_a = int(((d[a] == 1) & (d[b] == 0)).sum())
        only_b = int(((d[a] == 0) & (d[b] == 1)).sum())
        rows.append({"group": g, "n_flies": len(d), f"tucked_trial{a}": int(d[a].sum()),
                     f"tucked_trial{b}": int(d[b].sum()), f"only_trial{a}": only_a, f"only_trial{b}": only_b,
                     "mcnemar_exact_p": binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else np.nan})
    return pd.DataFrame(rows)


def onset_vs_reference(pt: pd.DataFrame, reference: str | None) -> pd.DataFrame | None:
    """A7: tuck starting 0-3 s after onset, each odor vs the reference (air/solvent) odor, Fisher
    exact on trials, Holm across odors. None when the cohort has no reference odor."""
    if reference is None:
        return None
    from scipy.stats import fisher_exact
    rows = []
    pr = pt[(pt["odor"] == reference) & ~pt["insufficient"]]["tucked_onset"]
    for od in sorted(set(pt["odor"]) - {reference}):
        x = pt[(pt["odor"] == od) & ~pt["insufficient"]]["tucked_onset"]
        tab = [[int(x.sum()), int((~x).sum())], [int(pr.sum()), int((~pr).sum())]]
        rows.append(dict(odor=od, onset_tucks=f"{tab[0][0]}/{len(x)}", paraffin=f"{tab[1][0]}/{len(pr)}",
                         onset_rate_odor=100 * x.mean(), onset_rate_paraffin=100 * pr.mean(),
                         p=fisher_exact(tab)[1]))
    ct = pd.DataFrame(rows)
    ct["p_holm"] = holm(ct["p"].to_numpy())
    return ct


def group_diff_perm(d: pd.DataFrame, value: str, *, a: str = "Training", b: str = "Control",
                    n_perm: int = 10000, seed: int = 0, strata: str | None = None) -> dict:
    """Pooled rate a minus pooled rate b (Σ events / Σ trials, in %), p from permuting the group
    label across flies (each fly's trials move together; two-sided, +1 corrected). With
    ``strata`` (a column, e.g. the source pair) labels are permuted only within each stratum."""
    keys = ["fly_id", "group"] + ([strata] if strata else [])
    pf = d.groupby(keys)[value].agg(["sum", "size"]).reset_index()
    pf = pf[pf["group"].isin([a, b])]
    s, n, isa = pf["sum"].to_numpy(float), pf["size"].to_numpy(float), pf["group"].eq(a).to_numpy()
    blocks = ([np.flatnonzero(pf[strata].to_numpy() == v) for v in pd.unique(pf[strata])] if strata
              else [np.arange(len(pf))])

    def stat(m):
        return 100 * (s[m].sum() / n[m].sum() - s[~m].sum() / n[~m].sum())

    if not isa.any() or isa.all():
        return dict(diff_pp=np.nan, p=np.nan)
    obs = stat(isa)
    rng = np.random.default_rng(seed)

    def perm():
        m = isa.copy()
        for bl in blocks:
            m[bl] = rng.permutation(isa[bl])
        return m

    null = np.array([stat(perm()) for _ in range(n_perm)])
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return dict(diff_pp=obs, p=float(p))


def odor_group_tests(pt: pd.DataFrame, value: str = "tucked_odor", **kw) -> pd.DataFrame:  # kw -> group_diff_perm
    """Per odor: Training vs Control pooled tuck rate with a fly-label permutation p, Holm across
    odors (every odor gets a p)."""
    ok = pt[~pt["insufficient"].astype(bool)]
    rows = []
    for od, g in ok.groupby("odor"):
        r = group_diff_perm(g.assign(_v=g[value].astype(float)), "_v", **kw)
        tr, ct = g[g["group"] == "Training"], g[g["group"] == "Control"]
        rows.append(dict(odor=od, training=f"{int(tr[value].sum())}/{len(tr)}",
                         control=f"{int(ct[value].sum())}/{len(ct)}",
                         training_rate=100 * tr[value].mean() if len(tr) else np.nan,
                         control_rate=100 * ct[value].mean() if len(ct) else np.nan,
                         n_train_flies=tr["fly_id"].nunique(), n_control_flies=ct["fly_id"].nunique(),
                         diff_pp=r["diff_pp"], p_perm=r["p"]))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_perm"].to_numpy(float))
    return out


def coupling_groups(cohort: Cohort) -> dict[str, str]:
    """Part C group names -> colour: the cohort's trained and control flies, and the unstarved."""
    return {f"{cohort.label} Trained": "#257de0", f"{cohort.label} Control": "#f47230", "Unstarved": "#7a7a7a"}


def coupling_group_of(datasets: pd.Series, cohort: Cohort) -> np.ndarray:
    return np.where(datasets.isin(cohort.trainings), f"{cohort.label} Trained",
                    np.where(datasets.isin(cohort.controls), f"{cohort.label} Control", "Unstarved"))
