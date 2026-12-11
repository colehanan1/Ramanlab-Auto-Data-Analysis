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


# --- Roster equality and the score cross-check (Task 5) ------------------------------------------------
class RosterError(ValueError):
    """The 3Oct July rows break the standard set; the message is the problem lines, one per line."""


def roster_flies(path: Path) -> set[tuple[str, str, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"roster not found: {path}")
    df = pd.read_csv(path, dtype=str)
    return {(str(d), str(b), canon_fly_number(n)) for d, b, n in zip(df["dataset"], df["batch"], df["fly_number"])}


def fly_set(rows: pd.DataFrame, *, batch_col: str = "batch") -> set[tuple[str, str, str]]:
    return {(str(d), str(b), canon_fly_number(n))
            for d, b, n in zip(rows["dataset"], rows[batch_col], rows["fly_number"])}


def _fly_name(f: tuple[str, str, str]) -> str:
    return f"{f[0]}/{f[1]}/fly{f[2]}"


def _names(flies) -> str:
    return ", ".join(sorted(_fly_name(f) for f in flies)) or "none"


def roster_diff(flies: set, roster_csv: Path) -> list[str]:
    roster = roster_flies(roster_csv)
    if set(flies) == roster:
        return []

    def n(s, ds):
        return sum(1 for f in s if f[0] == ds)

    trained, control = (next(d for d, g in GROUP_OF.items() if g == k) for k in ("trained", "control"))
    return [f"fly set differs from {Path(roster_csv).name}: missing {_names(roster - set(flies))}; "
            f"extra {_names(set(flies) - roster)}",
            f"counts: trained {n(flies, trained)} flies (roster {n(roster, trained)}), "
            f"control {n(flies, control)} flies (roster {n(roster, control)})"]


def check_roster(trials: pd.DataFrame, *, roster_csv: Path | None = None,
                 flagged_csv: Path | None = None) -> pd.DataFrame:
    """Every problem is collected, then raised once as a ``RosterError``; returns one row per group."""
    from fbpipe.config import load_flagged_fly_exclusions

    roster_csv = Path(roster_csv) if roster_csv is not None else ROSTER_CSV
    flagged_csv = Path(flagged_csv) if flagged_csv is not None else td.FLAGGED_CSV
    if not flagged_csv.exists():
        raise FileNotFoundError(f"flag file not found: {flagged_csv}")
    problems = list(roster_diff(fly_set(trials), roster_csv))
    batch = trials["batch"].astype(str)
    bad_b = sorted(set(batch[batch.str.contains(EXCLUDED_BATCH)]))
    if bad_b:
        problems.append(f"batches matching {EXCLUDED_BATCH}: {', '.join(bad_b)}")
    light = pd.Series(False, index=trials.index)
    for col in ("odor", "odor_label", "trial_label"):
        if col in trials:
            light |= trials[col].astype(str).str.contains("light", case=False)
    if light.any():
        problems.append(f"light trials: {', '.join(trials.loc[light, 'trial_key'].astype(str).head(5))}")
    flagged = load_flagged_fly_exclusions(flagged_csv)
    hit = fly_set(trials) & {(d, b, canon_fly_number(n)) for d, b, n in flagged}
    if hit:
        problems.append(f"flagged flies: {_names(hit)}")
    other = trials["phase"].astype(str) != "testing"
    if other.any():
        problems.append(f"phases other than testing: {', '.join(sorted(set(trials.loc[other, 'phase'].astype(str))))}")
    if problems:
        raise RosterError("\n".join(problems))
    rows = []
    for group in ("trained", "control"):
        g = trials[trials["group"].astype(str) == group]
        ab = g[g["has_abdomen"].fillna(False).astype(bool)]
        flies, flies_ab = fly_set(g), fly_set(ab)
        rows.append(dict(group=group, n_flies=len(flies), n_batches=int(g["batch"].nunique()),
                         n_trials=int(len(g)), n_flies_abdomen=len(flies_ab),
                         n_batches_abdomen=int(ab["batch"].nunique()),
                         batches=";".join(sorted(set(g["batch"].astype(str)))),
                         per_only_flies=";".join(sorted(_fly_name(f) for f in flies - flies_ab))))
    return pd.DataFrame(rows)


CROSSCHECK_COLUMNS = ("trial_key", "dataset", "batch", "fly_number", "phase", "trial_num", "trial_label",
                      "score_source", "odor_layer", "odor_t", "score_layer", "score_t", "match")
_LABEL = r"^(pretest|testing|training)_(\d+)_(.+)$"


class CrosscheckError(ValueError):
    """T's rescoring and the data layer disagree; ``table`` is the per-row comparison."""

    def __init__(self, message: str, table: pd.DataFrame):
        super().__init__(message)
        self.table = table


def crosscheck_scores(trials: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Trial-by-trial comparison of the layer's scores with T's rescoring (F3).

    The data layer is the single score source; this builds new frames only and nothing it returns
    is ever written back over a layer value.
    """
    score_l = pd.to_numeric(trials["score"], errors="coerce")
    nf = ~np.isfinite(score_l.to_numpy(dtype=float))
    if nf.any():
        keys = ", ".join(trials.loc[nf, "trial_key"].astype(str).head(5))
        raise ValueError(f"{int(nf.sum())} 3oct_july trials have no finite layer score: {keys}")
    keys = ["dataset", "batch", "fly_number", "phase", "trial_num"]
    a = trials[["trial_key", "dataset", "batch", "fly_number", "phase", "trial_num", "trial_label",
                "score_source", "odor"]].copy()
    a["fly_number"] = a["fly_number"].map(canon_fly_number)
    a["trial_num"] = a["trial_num"].astype(int)
    a["score_layer"] = score_l.to_numpy(dtype=float)
    a = a.rename(columns={"odor": "odor_layer"})
    a["_ord"] = range(len(a))
    parts = scores["trial_label"].astype(str).str.extract(_LABEL)
    if parts[0].isna().any():
        raise ValueError(f"unparseable T trial labels: {scores.loc[parts[0].isna(), 'trial_label'].head(5).tolist()}")
    b = pd.DataFrame({"dataset": scores["dataset"].astype(str).to_numpy(),
                      "batch": scores["fly"].astype(str).to_numpy(),
                      "fly_number": scores["fly_number"].map(canon_fly_number).to_numpy(),
                      "phase": parts[0].to_numpy(), "trial_num": parts[1].astype(int).to_numpy(),
                      "trial_label_t": scores["trial_label"].astype(str).to_numpy(),
                      "score_t": pd.to_numeric(scores["score"], errors="coerce").to_numpy(dtype=float)})
    b["odor_t"] = [cd.canonical_odor(tok, ds) for tok, ds in zip(parts[2], b["dataset"])]
    m = a.merge(b, on=keys, how="outer", indicator=True)
    m["_ord"] = m["_ord"].fillna(len(a) + m.groupby("_merge", sort=False).cumcount()).astype(int)
    m = m.sort_values("_ord", kind="stable").reset_index(drop=True)
    m["trial_label"] = m["trial_label"].fillna(m["trial_label_t"])
    both = m["_merge"] == "both"
    m["match"] = both & (m["score_layer"] == m["score_t"]) & (m["odor_layer"] == m["odor_t"])
    m["trial_key"] = m["trial_key"].fillna(m["dataset"] + "/" + m["batch"] + "/fly" + m["fly_number"]
                                           + "/" + m["phase"] + "_" + m["trial_num"].astype(str))
    table = m[list(CROSSCHECK_COLUMNS)]
    problems = []
    for mask, text in ((m["_merge"] == "left_only", "3oct_july trials missing from T's scores"),
                       (m["_merge"] == "right_only", "T scores without a layer trial"),
                       (both & ~m["match"], "trials disagree with the data layer (score or odor)")):
        if mask.any():
            problems.append(f"{int(mask.sum())} {text}: {', '.join(m.loc[mask, 'trial_key'].head(5))}")
    if problems:
        raise CrosscheckError("\n".join(problems), table)
    return table
