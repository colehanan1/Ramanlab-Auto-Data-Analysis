#!/usr/bin/env python3
"""O -- fly individuality within a session: build the per-trial measures, run the checkpointed repeatability
cells, write the O_*.csv tables, draw O1-O5.  Hand-run; "within-session consistency, not lifetime personality".

    scripts/analysis/run_heavy.sh --detach --name O_individuality \
        env PYTHONPATH=src <yolo-env python> scripts/analysis/per_individuality.py all --workers 4

    build    trials + traces -> <data-out>/O_trial_measures.parquet
    analyze  cells (checkpointed in <data-out>/O_cells/*.json), calibration, tables -> <out>/O_*.csv
    plot     figures O1-O5 -> <out>
    all      build, analyze, plot

Writes only <out> (default Results/PER-Retractions/O_individuality) and <data-out>/O_* (default
Results/PER-Retractions/_data).  Branch 0's coupling_* files are only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import textwrap
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from per_analysis import coupling_data as cd  # noqa: E402
from per_analysis import individuality as ind  # noqa: E402
from per_analysis import fig_style as fst  # noqa: E402
from per_analysis import individuality_stats as st  # noqa: E402
from per_analysis.stats import stars  # noqa: E402
from per_analysis import tuck_data as td  # noqa: E402

OUT = td.RESULTS_ROOT / "O_individuality"
TRUE_RS = (0.0, 0.3, 0.6)


def _load_inputs():
    trials = cd.load_trials()
    traces = cd.load_traces(keys=trials["trial_key"].tolist(), signals=list(ind.TRACE_SIGNALS))
    return trials, traces


def _sha(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def _rows_hash(df: pd.DataFrame) -> str:
    return _sha("\n".join(sorted(df["trial_key"].astype(str))).encode())


def _code_hash() -> str:
    return _sha(b"".join(Path(m.__file__).read_bytes() for m in (ind, st)))


def _seed(base: int, text: str) -> int:
    return int(base) + zlib.crc32(text.encode()) % 2 ** 31


def _slug(name: str) -> str:
    return name.replace(":", "--")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, default=_jsonable))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- jobs (top level: picklable)
def _cell_job(df, set_name, measure, n_boot, n_perm, seed):
    t0 = time.time()
    cell = ind.repeatability_cell(df, measure, n_boot=n_boot, n_perm=n_perm, seed=seed)
    cell.update(set=set_name)
    return cell, time.time() - t0


def _calib_job(design, r, n_sims, n_boot, seed, fixed, info):
    t0 = time.time()
    res = st.calibration_run(design, r, fixed=fixed, n_sims=n_sims, n_boot_sims=n_sims // 2, n_boot=n_boot,
                             n_perm=19, seed=seed)
    res.update(info)
    return res, time.time() - t0


# --------------------------------------------------------------------------- build
def cmd_build(a) -> None:
    trials, traces = _load_inputs()
    m = ind.build_measures(trials, traces)
    path = Path(a.data_out) / "O_trial_measures.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(path)
    print(f"[build] {len(m)} trials, {m['fly_id'].nunique()} flies -> {path}")
    print(m.groupby(["cohort", "phase"]).agg(trials=("trial_key", "size"), flies=("fly_id", "nunique"))
          .to_string())
    sets, _ = ind.analysis_sets(m)
    for name, df in sets.items():
        if not ind.is_contrast(name):
            e = ind.eligible(df, ind.PRIMARY)
            print(f"[build] {name}: {len(df)} trials, {df['fly_id'].nunique()} flies; "
                  f"{ind.PRIMARY} on {len(e)} trials, {e['fly_id'].nunique()} flies")


# --------------------------------------------------------------------------- analyze
def _plan_jobs(sets, a, parquet_sha):
    base_key = dict(inputs=parquet_sha, code=_code_hash(), n_boot=int(a.n_boot), seed=int(a.seed))
    cells_dir = Path(a.data_out) / "O_cells"
    jobs = []
    for name, df in sets.items():
        rows = _rows_hash(df)
        n_perm = 0 if ind.is_contrast(name) else int(a.n_perm)
        for m in ind.CONTINUOUS + ind.BINARY:
            seed = _seed(a.seed, f"{rows}|{m}")
            jobs.append(dict(kind="cell", name=f"{_slug(name)}__{m}", path=cells_dir / f"{_slug(name)}__{m}.json",
                             key={**base_key, "rows": rows, "n_perm": n_perm},
                             args=(df, name, m, int(a.n_boot), n_perm, seed), set=name, fn=_cell_job))
        if not ind.is_contrast(name) and ind.is_powered(df, ind.PRIMARY):
            design = ind.eligible(df, ind.PRIMARY)[list(st.DESIGN_COLUMNS)]
            info = dict(set=name, n_flies=int(design["fly_id"].nunique()), n_trials=int(len(design)),
                        n_batches=int(design["batch_id"].nunique()))
            for r in TRUE_RS:
                seed = _seed(a.seed, f"{rows}|calib|{r}")
                jobs.append(dict(kind="calib", name=f"calib__{_slug(name)}__R{r}",
                                 path=cells_dir / f"calib__{_slug(name)}__R{r}.json",
                                 key={**base_key, "rows": rows, "n_sims": int(a.n_sims), "n_perm": 19},
                                 args=(design, r, int(a.n_sims), min(200, int(a.n_boot)), seed, ind.ADJUST, info),
                                 set=name, fn=_calib_job))
    return jobs


def _reusable(job, force: bool) -> bool:
    if force or not job["path"].exists():
        return False
    try:
        return json.loads(job["path"].read_text()).get("key") == job["key"]
    except (ValueError, OSError):
        return False


def _run_jobs(pending, workers: int) -> None:
    def done(job, res, secs):
        _write_json(job["path"], {"key": job["key"], "result": res})
        print(f"[analyze] {job['name']} done ({secs:.1f} s)", flush=True)

    if workers <= 1:
        for job in pending:
            res, secs = job["fn"](*job["args"])
            done(job, res, secs)
        return
    with ProcessPoolExecutor(workers) as pool:
        futs = [(job, pool.submit(job["fn"], *job["args"])) for job in pending]
        for job, f in futs:
            res, secs = f.result()             # a failed job stops analyze; finished cells stay on disk
            done(job, res, secs)


def _caterpillar_null(cells) -> pd.DataFrame:
    rows = []
    for c in cells:
        if c.get("kind") != "continuous" or not c.get("powered") or not c.get("cat_lo"):
            continue
        for i, (lo, hi) in enumerate(zip(c["cat_lo"], c["cat_hi"]), start=1):
            rows.append(dict(set=c["set"], measure=c["measure"], rank=i, null_lo=lo, null_hi=hi,
                             n_flies=c["n_flies"], n_trials=c["n_trials"], n_perm=c["n_perm"]))
    return pd.DataFrame(rows, columns=["set", "measure", "rank", "null_lo", "null_hi", "n_flies", "n_trials",
                                       "n_perm"])


def cmd_analyze(a) -> None:
    data_out, out = Path(a.data_out), Path(a.out)
    pq = data_out / "O_trial_measures.parquet"
    if not pq.exists():
        sys.exit("O_trial_measures.parquet is missing: run build first")
    m = pd.read_parquet(pq)
    sets, pairs = ind.analysis_sets(m)
    own = [k for k in sets if not ind.is_contrast(k)]
    jobs = _plan_jobs(sets, a, _sha(pq.read_bytes()))
    pending = [j for j in jobs if not _reusable(j, a.force)]
    _run_jobs(pending, int(a.workers))

    loaded = {j["name"]: json.loads(j["path"].read_text())["result"] for j in jobs}
    cells = [loaded[j["name"]] for j in jobs if j["kind"] == "cell"]
    by_key = {(c["set"], c["measure"]): c for c in cells}
    out.mkdir(parents=True, exist_ok=True)

    rep = ind.assemble_repeatability([c for c in cells if c["set"] in own], own)
    rep.to_csv(out / "O_repeatability.csv", index=False)
    ind.starved_vs_unstarved(by_key, pairs).to_csv(out / "O_starved_vs_unstarved.csv", index=False)
    _caterpillar_null([c for c in cells if c["set"] in own]).to_csv(out / "O_caterpillar_null.csv", index=False)
    sim = pd.DataFrame([loaded[j["name"]] for j in jobs if j["kind"] == "calib"],
                       columns=["set", "n_flies", "n_trials", "n_batches", "true_R", "n_sims", "mean_R", "sd_R",
                                "bias", "coverage", "n_cov_sims", "reject_rate", "n_perm"])
    sim.to_csv(out / "O_simulation_check.csv", index=False)

    own_sets = {k: sets[k] for k in own}
    ind.split_half_table(own_sets, n_boot=int(a.n_boot), seed=int(a.seed)).to_csv(out / "O_split_half.csv",
                                                                                  index=False)
    ind.cross_trait_table(own_sets, n_boot=int(a.n_boot), n_perm=int(a.n_perm),
                          seed=int(a.seed)).to_csv(out / "O_cross_trait.csv", index=False)
    fm = []
    for s in own:
        for meas in ind.CONTINUOUS + ind.BINARY:
            f = ind.fly_means(sets[s], meas)
            f.insert(0, "measure", meas)
            f.insert(0, "set", s)
            fm.append(f)
    pd.concat(fm, ignore_index=True).to_csv(out / "O_fly_means.csv", index=False)
    ind.cohort_means(sets).to_csv(out / "O_cohort_means.csv", index=False)
    ind.counts_table(sets).to_csv(out / "O_counts.csv", index=False)
    print(f"[analyze] done: {len(jobs)} jobs ({len(jobs) - len(pending)} reused)")


# --------------------------------------------------------------------------- figures O1-O5
O1_RAMP = ListedColormap(matplotlib.colormaps["Purples"](np.linspace(0.2, 1, 256)), name="O1_purples")
WORDING = "within-session consistency, not lifetime personality"
CSV_KEYS = {"repeatability": "O_repeatability.csv", "split_half": "O_split_half.csv",
            "cross_trait": "O_cross_trait.csv", "starved_vs_unstarved": "O_starved_vs_unstarved.csv",
            "fly_means": "O_fly_means.csv", "caterpillar_null": "O_caterpillar_null.csv",
            "cohort_means": "O_cohort_means.csv", "counts": "O_counts.csv"}
COHORT_MARKER = {"odor10sp": "o", "3oct_july": "s", "sensitivity": "D"}
PHASE_ORDER = {"pretest": 0, "testing": 1}


def cohort_color(cohort: str) -> str:
    """The cohort's colour from ``fig_style.GROUP``; never invents one."""
    try:
        return fst.GROUP[cohort]
    except KeyError:
        raise KeyError(f"no colour for cohort {cohort!r} in fig_style.GROUP") from None


def load_outputs(out_dir: Path, data_dir: Path) -> dict:
    out = {"measures": pd.read_parquet(Path(data_dir) / "O_trial_measures.parquet")}
    for key, name in CSV_KEYS.items():
        out[key] = pd.read_csv(Path(out_dir) / name)
    return out


def _cohort_of(set_name: str) -> str:
    return set_name.split(":", 1)[0] if set_name.startswith("sensitivity:") else set_name


def _own_sets(d: dict) -> list[str]:
    return list(dict.fromkeys(d["repeatability"]["set"]))


def _count(d: dict, set_name: str, measure: str = ind.PRIMARY) -> tuple[int, int]:
    r = d["counts"][(d["counts"]["set"] == set_name) & (d["counts"]["measure"] == measure)]
    return (int(r["n_trials_used"].iloc[0]), int(r["n_flies_used"].iloc[0])) if len(r) else (0, 0)


def _panel_title(set_name: str, n: tuple[int, int] | None = None, extra: str = "", trials=None) -> str:
    head = ind.set_label(set_name, trials).replace(" — ", " —\n", 1)
    head = re.sub(r" \((\d{4}-\d\d-\d\d to )", r"\n(\1", head)          # the date range gets its own line
    lines = [head] + ([fst.n_text(*(n if n is not None else (0, 0)))] if n is not None else [])
    return "\n".join(lines + ([extra] if extra else []))


def _grid(fig, n: int, *, width_ratios=None, top: float = 0.74, bottom: float = 0.13, extra_cols: int = 0, **kw):
    ratios = list(width_ratios or [1] * n) + [0.05] * extra_cols
    return fig.add_gridspec(1, n + extra_cols, width_ratios=ratios, top=top, bottom=bottom, left=0.07,
                            right=0.97, wspace=kw.pop("wspace", 0.12), **kw)


def _style(ax) -> None:
    fst.style_axes(ax)
    ax.title.set_fontsize(fst.FONT_MIN + 1)


def _fmt_p(p) -> str:
    return "n.a." if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def _under(n_flies, n_trials) -> str:
    return f"underpowered (n = {int(n_flies)} flies, {int(n_trials)} trials)"


def _glue_note(d: dict, sets) -> str:
    """Say that glue differs only when the plotted sets carry more than one glue value."""
    cohorts = {_cohort_of(s) for s in sets}
    m = d["measures"]
    glues = sorted(set(m.loc[m["cohort"].isin(cohorts), "glue"].astype(str)))
    if len(glues) > 1:
        return "glue differs between cohorts (see the panel titles)"
    return f"all sets {glues[0]} glue" if glues else "glue not recorded"


def _under_cell(r, series: str) -> str:
    """O4 label for a cell that is not estimated: names the series and the floor that was missed."""
    if r["measure"] in ind.BINARY:
        ev = np.nanmin([r.get("n_events_starved", np.nan), r.get("n_events_unstarved", np.nan)])
        if np.isfinite(ev) and ev < ind.MIN_EVENTS:
            what = "tuck" if r["measure"] == "tuck_onset" else "response"
            return f"{series}: underpowered ({int(ev)} {what} events, floor {ind.MIN_EVENTS})"
    return f"{series}: " + _under(min(r["n_flies_starved"], r["n_flies_unstarved"]),
                                  min(r["n_trials_starved"], r["n_trials_unstarved"]))


def _p_floor_note(rep: pd.DataFrame) -> str:
    n_perm = int(rep.loc[rep["powered"].astype(bool), "n_perm"].max())
    floor = 1.0 / (n_perm + 1)
    parts = []
    for fam, g in rep.groupby("family", sort=False):
        k = int(g["p_perm"].notna().sum())
        if not k:
            continue
        best = min(1.0, floor * k)
        parts.append(f"{stars(best) or 'no mark'} in the {k}-row {fam.replace('_', ' ')} family (p_holm {best:.3g})")
    return (f"Permutation p cannot go below {floor:.3g} ({n_perm} permutations), so after Holm the best possible mark "
            f"is " + " and ".join(parts) + ": a star count is not comparable across families or with R_adj. For the "
            "yes/no rows p tests the overdispersion ratio (observed against permuted), not ICC(1).")


def _primary_row(d: dict, set_name: str):
    r = d["repeatability"]
    r = r[(r["set"] == set_name) & (r["measure"] == ind.PRIMARY)]
    return r.iloc[0] if len(r) else None


def _o1(d: dict):
    m = d["measures"]
    sets, _ = ind.analysis_sets(m)
    own = [s for s in _own_sets(d) if s in sets]
    grids, slots_all = [], []
    for s in own:
        e = ind.eligible(sets[s], ind.PRIMARY)
        slots = sorted({(PHASE_ORDER[p], int(k)) for p, k in zip(e["phase"], e["trial_num"])})
        order = e.groupby("fly_id")[ind.PRIMARY].mean().sort_values(ascending=False)
        grid = np.full((len(order), len(slots)), np.nan)
        ri = {f: i for i, f in enumerate(order.index)}
        ci = {sl: j for j, sl in enumerate(slots)}
        for f, p, k, v in zip(e["fly_id"], e["phase"], e["trial_num"], e[ind.PRIMARY].astype(float)):
            grid[ri[f], ci[(PHASE_ORDER[p], int(k))]] = v
        grids.append(grid)
        slots_all.append(slots)
    fig = plt.figure(figsize=(max(14, 2.2 * sum(len(s) for s in slots_all) / 4 + 6), 8.5))
    gs = _grid(fig, len(own), width_ratios=[max(len(s), 4) for s in slots_all], extra_cols=1, wspace=0.14, top=0.78)
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(own))]
    cax = fig.add_subplot(gs[0, len(own)])
    empty_style = dict(facecolor="white", edgecolor=fst.TEXT2, hatch="////", linewidth=0)
    for ax, s, grid, slots in zip(axes, own, grids, slots_all):
        ax.imshow(np.ma.masked_invalid(grid), cmap=O1_RAMP, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        holes = np.argwhere(~np.isfinite(grid))
        if len(holes):
            rects = [Rectangle((j - 0.5, i - 0.5), 1, 1) for i, j in holes]
            ax.add_collection(PatchCollection(rects, zorder=3, **empty_style))
        ax.set_title(_panel_title(s, _count(d, s), trials=d["measures"]), loc="left")
        ax.set_xticks(range(len(slots)))
        ax.set_xticklabels([str(k) for _, k in slots])
        ax.set_xlabel("trial number within the test phase")
        ax.set_yticks([])
        ax.set_ylabel("flies, most restless at the top" if ax is axes[0] else "")
        phases = [p for p, _ in slots]
        if len(set(phases)) > 1:
            cut = phases.index(1) - 0.5
            ax.axvline(cut, color=fst.TEXT, lw=1.2)
            tr = ax.get_xaxis_transform()
            ax.text(cut / 2, -0.13, "Pre-exposure (naive)", transform=tr, ha="center", va="top",
                    fontsize=fst.FONT_MIN, color=fst.TEXT2)
            ax.text((cut + len(slots) - 0.5) / 2, -0.13, "Post-exposure", transform=tr, ha="center", va="top",
                    fontsize=fst.FONT_MIN, color=fst.TEXT2)
        _style(ax)
        ax.yaxis.grid(False)
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), O1_RAMP), cax=cax)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cax.set_ylabel("fraction of the 10 s before odor onset spent moving", fontsize=fst.FONT_MIN)
    cax.tick_params(labelsize=fst.FONT_MIN)
    axes[0].legend([Patch(**empty_style)], ["no abdomen data (or no trial)"], loc="upper left",
                   bbox_to_anchor=(0, -0.22), frameon=False, fontsize=fst.FONT_MIN)
    fst.figure_header(
        fig, "Do restless flies stay restless from trial to trial?",
        "Movement = at least 10 deg from local rest until back at rest. Each row is one fly (a per-fly summary, "
        "because the fly is the object here); each cell is that fly's fraction of the 10 s before odor onset "
        "spent moving. Odor10sP's pre-odor state comes after training; " + _glue_note(d, own) + "; " + WORDING + ".")
    return fig


def _o2(d: dict):
    own = _own_sets(d)
    fm, nul = d["fly_means"], d["caterpillar_null"]
    fig = plt.figure(figsize=(5.6 * len(own) + 1.5, 7.4))
    gs = _grid(fig, len(own), wspace=0.1, top=0.72, bottom=0.18)
    axes, band = [], None
    for i, s in enumerate(own):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        f = fm[(fm["set"] == s) & (fm["measure"] == ind.PRIMARY)].sort_values("mean", ascending=False)
        row = _primary_row(d, s)
        powered = bool(row is not None and row["powered"])
        col = cohort_color(_cohort_of(s)) if powered else fst.TEXT2
        x = np.arange(1, len(f) + 1)
        n_tr = int(f["n_trials"].sum())
        if powered:
            nu = nul[(nul["set"] == s) & (nul["measure"] == ind.PRIMARY)].sort_values("rank")
            if len(nu):
                band = ax.fill_between(nu["rank"], nu["null_lo"], nu["null_hi"], color=fst.NULL, alpha=0.5, lw=0,
                                       zorder=2)
                for edge in ("null_lo", "null_hi"):
                    ax.plot(nu["rank"], nu[edge], color=fst.TEXT2, lw=0.9, zorder=2)
        ax.vlines(x, np.clip(f["ci_lo"], 0, 1), np.clip(f["ci_hi"], 0, 1), color=col, lw=0.8, alpha=0.3, zorder=1)
        ax.plot(x, f["mean"], "o", ms=3.5, color=col, zorder=3)
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(_panel_title(s, (n_tr, len(f)), trials=d["measures"]), loc="left")
        ax.set_xlabel("flies, ranked by their mean")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_ylabel("pre-odor abdomen movement (fraction of 10 s)" if i == 0 else "")
        if i:
            ax.tick_params(labelleft=False)
        if powered:
            ax.text(0.02, 0.98, f"R_adj = {row['estimate']:.2f} [{row['ci_lo']:.2f}, {row['ci_hi']:.2f}]\n"
                    f"null 95 % ≤ {row['null_q95']:.2f} · p_holm = {_fmt_p(row['p_holm'])}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=fst.FONT_MIN, color=fst.TEXT)
        else:
            ax.text(0.5, 0.5, _under(f["fly_id"].nunique(), n_tr), transform=ax.transAxes, ha="center",
                    fontsize=fst.FONT_MIN, color=fst.TEXT2)
        _style(ax)
    if band is not None:
        fig.legend([band], ["fly labels shuffled within each batch and trial: 95 % range"], loc="lower center",
                   frameon=False, fontsize=fst.FONT_MIN, ncol=1)
    fst.figure_header(
        fig, "Are some flies consistently more restless before the odor than others?",
        "Each point is one fly's mean fraction of the 10 s before odor onset spent moving (a per-fly summary: the "
        "fly is the object here); faint lines are 95 % t-intervals, clipped to 0-1. Grey band: what the ranked "
        "fly means look like when fly labels are permuted within each batch and trial slot. R_adj is the adjusted "
        "repeatability (primary family: all panels, one Holm). " + _glue_note(d, own) + "; " + WORDING + ".")
    return fig


def _wrap(s: str, w: int = 34) -> str:
    return "\n".join(textwrap.wrap(s, w))


def _measure_ticklabel(m: str) -> str:
    lab = ind.MEASURE_LABELS[m]
    return _wrap(lab + (" — ICC(1), observed scale" if m in ind.BINARY else ""))


def _o3(d: dict):
    own = _own_sets(d)
    rep = d["repeatability"]
    measures = list(ind.CONTINUOUS + ind.BINARY)
    fig = plt.figure(figsize=(5.6 * len(own) + 3.2, 9))
    gs = _grid(fig, len(own), wspace=0.08, top=0.76, bottom=0.2)
    axes = []
    for i, s in enumerate(own):
        ax = fig.add_subplot(gs[0, i], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        col = cohort_color(_cohort_of(s))
        for j, meas in enumerate(measures):
            r = rep[(rep["set"] == s) & (rep["measure"] == meas)]
            if r.empty:
                continue
            r = r.iloc[0]
            if not bool(r["powered"]):
                ax.text(0.0, j, _under(r["n_flies"], r["n_trials"]), va="center", ha="left", fontsize=fst.FONT_MIN,
                        color=fst.TEXT2)
                continue
            if np.isfinite(r["null_q95"]):
                ax.barh(j, r["null_q95"], height=0.5, color=fst.NULL, alpha=0.45, lw=0, zorder=1)
                ax.plot([r["null_median"]] * 2, [j - 0.25, j + 0.25], color=fst.TEXT2, lw=1.2, zorder=2)
            if np.isfinite(r["unadj"]):
                ax.plot(r["unadj"], j + 0.2, "o", mfc="white", mec=col, ms=6, zorder=3)
            if np.isfinite(r["estimate"]):
                lo, hi = r["ci_lo"], r["ci_hi"]
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [j, j], color=col, lw=1.6, zorder=3)
                ax.plot(r["estimate"], j, "o", color=col, ms=6, zorder=4)
                st_ = stars(r["p_holm"])
                if st_:
                    ax.text(max(hi if np.isfinite(hi) else r["estimate"], r["estimate"]) + 0.02, j, st_,
                            va="center", fontsize=fst.FONT_MIN + 1, color=fst.TEXT)
            elif str(r["note"]):
                ax.text(0.0, j, str(r["note"]), va="center", ha="left", fontsize=fst.FONT_MIN, color=fst.TEXT2)
        ax.axvline(0, color=fst.TEXT2, lw=0.8)
        ax.set_xlim(-0.4, 1.12)
        ax.set_ylim(len(measures) - 0.5, -0.6)
        ax.set_yticks(range(len(measures)))
        if i == 0:
            ax.set_yticklabels([_measure_ticklabel(m) for m in measures])
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("repeatability (share of variance due to the fly)")
        ax.set_title(_panel_title(s, _count(d, s), trials=d["measures"]), loc="left")
        _style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=fst.GRID, lw=0.6)
    handles = [Line2D([], [], marker="o", color=fst.TEXT2, ms=6, lw=1.6),
               Line2D([], [], marker="o", mfc="white", mec=fst.TEXT2, color="none", ms=6),
               Patch(facecolor=fst.NULL, alpha=0.45), Line2D([], [], color=fst.TEXT2, lw=1.2)]
    fig.legend(handles, ["adjusted estimate with 95 % fly-bootstrap CI (cohort colour)",
                         "unadjusted (no covariates, no batch)", "permutation null, 0 to its 95th percentile",
                         "null median"], loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=2, frameon=False,
               fontsize=fst.FONT_MIN)
    fst.figure_header(
        fig, "Which behaviours are consistent traits of a fly within one session?",
        "R_adj = share of variance due to the fly after trial position, odor, phase and dataset, with batch as its "
        "own component in the denominator. Stars: permutation p, Holm within family (* < 0.05, ** < 0.01, "
        "*** < 0.001); the pre_frac_moving rows of all panels are one family, 3Oct July its own. "
        + WORDING + "; cohorts are compared only in O4; " + _glue_note(d, own) + ".")
    fig.text(0.07, 0.012, _wrap(_p_floor_note(rep), 190), ha="left", va="bottom", fontsize=fst.FONT_MIN,
             color=fst.TEXT2)
    return fig


def _o4(d: dict):
    sv = d["starved_vs_unstarved"]
    measures = list(ind.CONTINUOUS + ind.BINARY)
    whiches = list(cd.SENSITIVITY_SETS)
    cohorts = [c for c in cd.COHORTS if c in set(sv["cohort"])]
    slots = [(c, lab) for c in cohorts for lab in ("trained + control", "control only")]
    fig = plt.figure(figsize=(7.2 * len(whiches) + 2.5, 9.5))
    gs = _grid(fig, len(whiches), wspace=0.08, top=0.76, bottom=0.2)
    axes = []
    for i, which in enumerate(whiches):
        ax = fig.add_subplot(gs[0, i], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        leg = []
        for k, (c, lab) in enumerate(slots):
            off = (k - (len(slots) - 1) / 2) * 0.17
            col, mk = cohort_color(c), COHORT_MARKER[c]
            filled = lab == "trained + control"
            for j, meas in enumerate(measures):
                r = sv[(sv["sens_set"] == which) & (sv["cohort"] == c) & (sv["starved_label"] == lab)
                       & (sv["measure"] == meas)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = j + off
                if not np.isfinite(r["delta"]):
                    # the label crosses delta = 0: an opaque box above the null line (zorder 2), below the markers (3)
                    ax.text(0.32, y, _under_cell(r, lab), va="center", ha="right", fontsize=fst.FONT_MIN,
                            color=fst.TEXT2, zorder=2.5,
                            bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none", pad=1.5))
                    continue
                if np.isfinite(r["ci_lo"]) and np.isfinite(r["ci_hi"]):
                    ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col, lw=1.4)
                ax.plot(r["delta"], y, mk, ms=6, mfc=col if filled else "white", mec=col, zorder=3)
            n = _count(d, f"contrast:{c}:{which}:{'starved' if filled else 'control'}")
            nm = ind.cohort_label(c, d["measures"])
            leg.append(Line2D([], [], marker=mk, color=col, mfc=col if filled else "white", mec=col, ms=6, lw=1.4,
                              label=f"{nm}, {'trained + control' if filled else 'control only'}: "
                                    f"{fst.n_text(*n)}"))
        ax.axvline(0, color=fst.TEXT2, lw=0.8)
        ax.text(0, 0.015, " no difference", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                fontsize=fst.FONT_MIN, color=fst.TEXT2)
        ax.set_ylim(len(measures) - 0.4, -0.6)
        ax.set_yticks(range(len(measures)))
        if i == 0:
            ax.set_yticklabels([_measure_ticklabel(m) for m in measures])
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("difference in repeatability, starved − unstarved")
        un = []
        for c in cohorts:
            n = _count(d, f"contrast:{c}:{which}:unstarved")
            if n != (0, 0) and fst.n_text(*n) not in un:
                un.append(fst.n_text(*n))
        extra = "starved after training vs unstarved naive" if which == "pre" else ""
        ax.set_title("\n".join([cd.SENSITIVITY_SET_LABELS[which], "unstarved side: " + " / ".join(un)]
                               + ([extra] if extra else [])), loc="left")
        _style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=fst.GRID, lw=0.6)
        ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False,
                  fontsize=fst.FONT_MIN)
    fst.figure_header(
        fig, "Is fly-to-fly consistency different in starved and unstarved flies?",
        "Delta R with independent whole-fly-bootstrap 95 % CIs, no test; shared odors only, odor adjusted. Per-odor "
        "delta R is not estimable: each fly sees each shared odor once per phase (IAA twice in Odor10sP). Odor10sP "
        "has no pre-test, so its side is its post-training test trials in every panel. Test dates (Odor10sP " + cd.date_range_text(d["measures"], "odor10sp") + ", Sensitivity "
        + cd.date_range_text(d["measures"], "sensitivity") + ") and protocol are confounded with starvation; " + _glue_note(d, [*cohorts, "sensitivity"]) + ".")
    return fig


def _o5(d: dict):
    own = _own_sets(d)
    fm, ct = d["fly_means"], d["cross_trait"]
    fig = plt.figure(figsize=(5.6 * len(own) + 1.5, 7.2))
    gs = _grid(fig, len(own), wspace=0.1, top=0.68, bottom=0.14)
    axes = []
    for i, s in enumerate(own):
        ax = fig.add_subplot(gs[0, i], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        a = fm[(fm["set"] == s) & (fm["measure"] == ind.PRIMARY)][["fly_id", "mean", "n_trials"]]
        b = fm[(fm["set"] == s) & (fm["measure"] == "responded")][["fly_id", "mean"]]
        j = a.merge(b, on="fly_id", suffixes=("_x", "_y"))
        r = ct[(ct["set"] == s) & (ct["trait_a"] == ind.PRIMARY) & (ct["trait_b"] == "responded")]
        r = r.iloc[0] if len(r) else None
        powered = bool(r is not None and r["powered"])
        col = cohort_color(_cohort_of(s)) if powered else fst.TEXT2
        ax.scatter(j["mean_x"], j["mean_y"], s=26, color=col, alpha=0.75, lw=0)
        n = (int(j["n_trials"].sum()) if len(j) else 0, len(j))
        if powered:
            line = (f"split-half ρ = {r['rho']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}], "
                    f"p_holm = {_fmt_p(r['p_holm'])}")
        else:
            line = _under(r["n_flies"] if r is not None else len(j), r["n_trials"] if r is not None else n[0])
        ax.set_title(_panel_title(s, n, line, trials=d["measures"]), loc="left")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("pre-odor abdomen movement (fraction of 10 s)")
        ax.set_ylabel("response rate (fraction of trials with a PER)" if i == 0 else "")
        if i:
            ax.tick_params(labelleft=False)
        _style(ax)
        ax.xaxis.grid(True, color=fst.GRID, lw=0.6)
    fst.figure_header(
        fig, "Do restless flies respond more often?",
        "Each point is one fly (a per-fly summary: the fly is the object here): its mean pre-odor movement against "
        "its response rate. rho pairs restlessness on odd trials with responding on even trials (and the reverse), "
        "centred within batch; p is a within-batch fly-label permutation, Holm across this table; "
        + _glue_note(d, own) + "; " + WORDING + ".")
    return fig


FIGURES = {"O1_fly_by_trial_heatmap.png": _o1, "O2_caterpillar_pre_frac_moving.png": _o2,
           "O3_repeatability_vs_null.png": _o3, "O4_starved_minus_unstarved_R.png": _o4,
           "O5_restlessness_vs_response.png": _o5}


# --------------------------------------------------------------------------- plot / main
def cmd_plot(a) -> None:
    d = load_outputs(Path(a.out), Path(a.data_out))
    for name, fn in FIGURES.items():
        fst.save(fn(d), Path(a.out) / name)
    print(f"[plot] done: {len(FIGURES)} figures")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "analyze", "plot", "all"])
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--data-out", default=str(cd.DATA_DIR))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-perm", type=int, default=999)
    p.add_argument("--n-sims", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.cmd in ("build", "all"):
        cmd_build(a)
    if a.cmd in ("analyze", "all"):
        cmd_analyze(a)
    if a.cmd in ("plot", "all"):
        cmd_plot(a)
    if a.cmd == "all":
        print("[all] done")


if __name__ == "__main__":
    main()
