"""3Oct July production scores, rerun independently as a cross-check (branch T).

How the July pubfig got its scores: ``make_pubfig_july_with_jul21.py`` only re-plots
aggregates; the per-trial scores came from ``flybehavior-response predict-ordinal`` run with
config_new's model and binary threshold on the wide rows. This module reruns exactly that call
through ``scripts.analysis.mean_trace_score.score_rows``. It never changes the scorer, and its
result is a cross-check of the data layer's scores, never a replacement (F3): the route is
accepted only after ``reproduction_check`` and ``pubfig_check`` pass on real data (Task 10).
No file I/O except what the caller passes in.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fbpipe.config import canon_fly_number  # noqa: E402
from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402
from scripts.analysis import mean_trace_score as mts  # noqa: E402

JULY_DATASETS = ("3Oct-Training-24-0.1", "3Oct-Control-24-0.1")
GROUP_OF = {"3Oct-Training-24-0.1": "trained", "3Oct-Control-24-0.1": "control"}
JULY_BATCH = r"^july_"
#: Every July 21 folder is flagged "enclosure failiure" except july_21_batch_2_rig_3, which the user excluded.
EXCLUDED_BATCH = r"^july_21_"
ROSTER_CSV = cd.ROSTER_3OCT
ID_COLS = ("dataset", "fly", "fly_number", "trial_label")
PUBFIG_DIR = Path("/home/ramanlab/Documents/cole/Results/Figures/3Oct-24-0.1_July-rig3-compare")
PUBFIG_SCORE_CSV = PUBFIG_DIR / "pubfig_mean_score_3Oct-24-0.1_july_pub.csv"
PUBFIG_PCT_CSV = PUBFIG_DIR / "pubfig_pct_responding_3Oct-24-0.1_july_pub.csv"


def _canon_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(ID_COLS)].copy()
    out["fly_number"] = out["fly_number"].map(canon_fly_number)
    return out


def july_rows(wide: pd.DataFrame, *, flagged_csv: Path | None = None) -> pd.DataFrame:
    """Testing rows of the July flies: frozen kept, flagged / July 21 / light-only dropped."""
    path = Path(flagged_csv) if flagged_csv is not None else td.FLAGGED_CSV
    if not path.exists():
        raise FileNotFoundError(f"flag file not found: {path}")
    df = wide[wide["dataset"].isin(JULY_DATASETS)]
    if "trial_type" in df.columns:
        df = df[df["trial_type"].astype(str) == "testing"]
    fly = df["fly"].astype(str)
    df = df[fly.str.contains(JULY_BATCH) & ~fly.str.contains(EXCLUDED_BATCH)]
    df = td._drop_flagged(df, path)
    df = td.drop_light_only(df).reset_index(drop=True)
    ids = _canon_ids(df)
    dup = ids.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"duplicate trial keys in the July rows: {ids[dup].head(5).values.tolist()}")
    return df


def roster_counts(rows: pd.DataFrame) -> pd.DataFrame:
    frozen = rows["frozen"].fillna(False).astype(bool) if "frozen" in rows else pd.Series(False, index=rows.index)
    out = []
    for ds, g in rows.assign(_f=frozen).groupby("dataset", sort=True):
        out.append(dict(dataset=ds, group=GROUP_OF.get(ds, ""),
                        n_flies=int(g[["fly", "fly_number"]].astype(str).drop_duplicates().shape[0]),
                        n_batches=int(g["fly"].nunique()), n_trials=int(len(g)), n_frozen=int(g["_f"].sum())))
    return pd.DataFrame(out, columns=["dataset", "group", "n_flies", "n_batches", "n_trials", "n_frozen"])


def default_cli() -> Path:
    p = Path(sys.executable).with_name("flybehavior-response")
    if not p.exists():
        raise FileNotFoundError(f"flybehavior-response not found next to {sys.executable}")
    return p


def score_july(rows: pd.DataFrame, *, model_path: Path, threshold: int, runner=None,
               cli: Path | None = None) -> pd.DataFrame:
    """Score ``rows`` with the production CLI; the output keeps the input's order (checked)."""
    cli = cli or default_cli()
    out = mts.score_rows(rows, model_path=model_path, binary_threshold=threshold, runner=runner, cli=str(cli))
    if len(out) != len(rows):
        raise ValueError(f"{len(rows)} rows in, {len(out)} rows out")
    a = _canon_ids(rows).reset_index(drop=True)
    b = _canon_ids(out).reset_index(drop=True)
    for col in ID_COLS:
        bad = np.flatnonzero((a[col] != b[col]).to_numpy())
        if len(bad):
            i = int(bad[0])
            raise ValueError(f"order/alignment differs at row {i}: {a.loc[i].tolist()} vs {b.loc[i].tolist()}")
    score = pd.to_numeric(out["score"], errors="coerce").reset_index(drop=True)
    if score.isna().any():
        i = int(np.flatnonzero(score.isna().to_numpy())[0])
        raise ValueError(f"NaN score for {a.loc[i].tolist()}")
    res = a.copy()
    res["frozen"] = (rows["frozen"].fillna(False).astype(bool).reset_index(drop=True)
                     if "frozen" in rows else False)
    res["score"] = score
    res["prediction"] = out["prediction"].reset_index(drop=True) if "prediction" in out else (score >= threshold).astype(int)
    res["responded"] = score >= threshold
    return res


def reproduction_check(scores: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """Inner join with the live ``model_predictions.csv`` rows: ``ID_COLS, score_t, score_live, match``."""
    a = _canon_ids(scores)
    a["score_t"] = pd.to_numeric(scores["score"], errors="coerce").to_numpy()
    b = _canon_ids(live)
    b["score_live"] = pd.to_numeric(live["score"], errors="coerce").to_numpy()
    m = a.merge(b, on=list(ID_COLS), how="inner")
    m["match"] = m["score_t"] == m["score_live"]
    return m


def pubfig_columns(scores: pd.DataFrame) -> pd.Series:
    """The pubfig odor column of each row, built at run time from the config's ``odor_remap``."""
    from scripts.analysis import envelope_visuals as ev

    prev_protocol, prev_remap = ev.get_protocol(), {k: dict(v) for k, v in ev._DATASET_ODOR_REMAP.items()}
    labels = pd.Series(index=scores.index, dtype=object)
    try:
        ev.set_protocol("v2")
        ev.set_dataset_odor_remap({ds: cd.odor_remap_of(ds) for ds in scores["dataset"].astype(str).unique()})
        for i, ds, lab in zip(scores.index, scores["dataset"], scores["trial_label"]):
            labels[i] = ev._display_odor(ev._canon_dataset(str(ds)), str(lab))
    finally:
        ev.set_protocol(prev_protocol)
        ev.set_dataset_odor_remap(prev_remap)
    num = scores["trial_label"].astype(str).str.extract(r"_(\d+)(?:_|$)")[0].astype(float)
    fly = scores[["dataset", "fly", "fly_number"]].astype(str).agg("|".join, axis=1)
    frame = pd.DataFrame({"ds": scores["dataset"].astype(str), "fly": fly, "lab": labels, "num": num})
    repeats = frame.groupby(["ds", "fly", "lab"]).size().gt(1)
    repeated = {(d, lab) for (d, _f, lab), v in repeats.items() if v}
    out = labels.copy()
    rank = frame.groupby(["fly", "lab"])["num"].rank(method="first").astype(int)
    for i in scores.index:
        if (frame.at[i, "ds"], frame.at[i, "lab"]) in repeated:
            out[i] = f"{labels[i]} {rank[i]}"
    return out


def pubfig_check(scores: pd.DataFrame, score_csv: Path, pct_csv: Path, *, threshold: int) -> pd.DataFrame:
    s = scores.copy()
    s["odor"] = pubfig_columns(s).to_numpy()
    s["group"] = s["dataset"].map(GROUP_OF)
    s["_fly"] = _canon_ids(s).drop(columns="trial_label").astype(str).agg("|".join, axis=1)
    dup = s.duplicated(["_fly", "odor"], keep=False)
    if dup.any():
        raise ValueError(f"a fly has two trials in one pubfig column: {s.loc[dup, ['_fly', 'odor']].head(3).values.tolist()}")
    s["score"] = pd.to_numeric(s["score"])
    rows = []
    for metric, csv in (("mean_score", score_csv), ("pct_responding", pct_csv)):
        pub = pd.read_csv(csv).set_index("odor")
        for odor in sorted(set(s["odor"]) | set(pub.index)):
            for group, sfx in (("trained", "train"), ("control", "ctrl")):
                g = s[(s["odor"] == odor) & (s["group"] == group)]["score"]
                if metric == "mean_score":
                    ours = float(g.mean()) if len(g) else np.nan
                else:
                    ours = float(100.0 * (g >= threshold).mean()) if len(g) else np.nan
                if odor in pub.index:
                    pf, npub = float(pub.at[odor, f"mean_{sfx}"]), int(pub.at[odor, f"n_{sfx}"])
                else:
                    pf, npub = np.nan, 0
                match = bool(len(g) == npub and np.isfinite(ours) and np.isfinite(pf) and abs(ours - pf) < 5e-5)
                rows.append(dict(odor=odor, metric=metric, group=group, ours=ours, pubfig=pf,
                                 n_ours=int(len(g)), n_pubfig=npub, match=match))
    return pd.DataFrame(rows)
