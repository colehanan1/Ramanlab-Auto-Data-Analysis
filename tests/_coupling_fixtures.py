"""Synthetic fixtures for the per_analysis coupling_data tests (Tasks 6-9 add to this)."""
from __future__ import annotations

import itertools
from pathlib import Path

import yaml

#: The live 3Oct July ``odor_remap`` (config_new.yaml, 2026-12-11): ``acv`` was isoamyl acetate 1 %.
REMAP_3OCT = {
    "Apple Cider Vinegar": "Isoamyl Acetate (1%)",
    "3-Octanol": "3-Octanol (0.1%)",
    "Ethyl Butyrate": "Ethyl Butyrate (1%)",
    "Benzaldehyde": "Benzaldehyde (0.1%)",
    "Hexanol": "Hexanol (0.1%)",
    "Citral": "Citral (1%)",
    "Linalool": "Linalool (1%)",
}

_COUNTER = itertools.count()


def config_with_remap(tmp_path, monkeypatch, remap, *,
                      datasets=("3Oct-Training-24-0.1", "3Oct-Control-24-0.1")) -> Path:
    """Write a minimal config holding ``remap`` for ``datasets`` and make it the operative one.

    A new file name on every call, so the remap cache keyed on the path never sees a reused one.
    """
    from per_analysis import coupling_data as cd

    path = Path(tmp_path) / f"config_remap_{next(_COUNTER)}.yaml"
    path.write_text(yaml.safe_dump(
        {"dataset_overrides": {ds: {"odor_remap": dict(remap)} for ds in datasets}}))
    monkeypatch.setattr(cd, "operative_config", lambda: path)
    return path


_MONTHS = {m: i for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"), 1)}


def _batch_date(batch):
    import datetime as dt

    mon, day = str(batch).split("_")[:2]
    return dt.date(2026, _MONTHS[mon], int(day))


def patch_sources(monkeypatch, tmp_path, rows, *, pretest_starts=None, session_starts=None, geometry_batches=None,
                  flags=None, n_training=6, remap=REMAP_3OCT) -> None:
    """Replace every source ``cohort_index`` reads with synthetic ones (nothing touches the real data).

    ``rows`` are wide-table rows (dicts; ``dataset``, ``fly``, ``fly_number``, ``trial_label`` required).
    ``pretest_starts`` / ``session_starts`` map batch -> "HH:MM" on that batch's date; with ``None`` every
    batch starts at 12:00, with a dict a batch it does not name has no start. ``flags`` lists
    ``(dataset, fly, fly_number)`` of flagged flies.
    """
    import datetime as dt

    import pandas as pd

    from per_analysis import tuck_data as td

    tmp_path = Path(tmp_path)
    defaults = dict(trial_type="testing", trial_odor_on_s=30.0, trial_odor_off_s=40.0, trial_light_on_s=float("nan"),
                    fps=40.0, frozen=False, trace_len=2800)
    wide = pd.DataFrame([{**defaults, **r} for r in rows])
    flies = wide[["dataset", "fly", "fly_number"]].drop_duplicates()
    train = []
    for d, b, n in flies.itertuples(index=False):
        frozen = bool(wide[(wide["dataset"] == d) & (wide["fly"] == b) & (wide["fly_number"] == n)]["frozen"].any())
        for k in range(1, n_training + 1):
            train.append({**defaults, "dataset": d, "fly": b, "fly_number": n, "trial_type": "training",
                          "trial_label": f"training_{k}_isoamylacetate-1", "frozen": frozen})
    wide = pd.concat([wide, pd.DataFrame(train, columns=wide.columns)], ignore_index=True)

    def load_wide(phases, datasets):
        return wide[wide["trial_type"].isin(list(phases)) & wide["dataset"].isin(list(datasets))][
            list(td.META_COLS)].reset_index(drop=True)

    def stamp(table, batch):
        if table is None:
            hhmm = "12:00"
        elif batch in table:
            hhmm = table[batch]
        else:
            return None
        h, m = (int(x) for x in hhmm.split(":"))
        return dt.datetime.combine(_batch_date(batch), dt.time(h, m))

    def first_ts(dataset, batch, pattern, roots=None):
        return stamp(pretest_starts if pattern is td._PRETEST_TS else session_starts, batch)

    flag_csv = tmp_path / "flags.csv"
    pd.DataFrame([{"dataset": d, "fly": b, "fly_number": n, "FLY-State": 0} for d, b, n in (flags or [])],
                 columns=["dataset", "fly", "fly_number", "FLY-State"]).to_csv(flag_csv, index=False)

    abd = tmp_path / "abd"
    for d, b in wide[["dataset", "fly"]].drop_duplicates().itertuples(index=False):
        if geometry_batches is None or b in geometry_batches:
            (abd / d / b / "geometry").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(td, "load_wide", load_wide)
    monkeypatch.setattr(td, "_first_ts", first_ts)
    monkeypatch.setattr(td, "distances_path",
                        lambda dataset, batch, phase, trial_num, fly_number, roots=None:
                        f"/fake/{dataset}/{batch}/output_{phase}_{trial_num}/fly{fly_number}_distances.parquet")
    monkeypatch.setattr(td, "FLAGGED_CSV", flag_csv)
    monkeypatch.setattr(td, "eye_scale_table",
                        lambda root=None: pd.DataFrame(columns=["dataset", "batch", "rig", "fly_number", "eye_px"]))
    monkeypatch.setattr(td, "eye_scale", lambda table, dataset, batch, fly_number: 40.0)
    monkeypatch.setattr(td, "ABDOMEN_ROOT", abd)
    config_with_remap(tmp_path, monkeypatch, remap)


def make_trial(root, *, trial_num=1, n=2800, on_s=30.0, eye_px=40.0, slot=2, per_bumps=(), per_dips=(),
               tip_moves=(), mirrored=False, foreign=(), stats=True, geometry=True, proboscis=True,
               bend_flipped=False, abdomen_unusable=None) -> dict:
    """One synthetic trial on disk (production distances, geometry table, stats JSON); returns its index row.

    ``per_bumps`` = (start_s, dur_s, +px); ``per_dips`` = (start_s, dur_s, depth_eu); ``tip_moves`` =
    (start_s, end_s, d_px) moves the tip ``d`` px toward +y (-y when ``mirrored``) and adds ``d`` degrees to
    the bend; ``foreign`` = (start_s, end_s) neighbour-abdomen spans (bend finite, angle and tip NaN).
    """
    import json

    import numpy as np
    import pandas as pd

    root = Path(root)
    name = f"b1_testing_{trial_num}"
    t = np.arange(n) / 40.0
    dist = np.full(n, 60.0)
    for s, dur, px in per_bumps:
        dist[(t >= s) & (t < s + dur)] += px
    for s, dur, eu in per_dips:
        dist[(t >= s) & (t < s + dur)] -= eu * eye_px
    d_path = root / "raw" / "D" / "b1" / name / f"{name}_fly1_distances.parquet"
    d_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"x_class0": 300.0, "y_class0": 200.0, "x_class1": 300.0, "y_class1": 200.0 + dist,
                  "distance_0_1": dist, "angle_centered_pct": 0.0, "x_anchor": 0.0}).to_parquet(d_path)
    g_dir = root / "abd" / "D" / "b1" / "geometry"
    sgn = -1.0 if mirrored else 1.0
    rest_y = 200.0 + 10.0 * sgn
    if geometry:
        move = np.zeros(n)
        tip_y = np.full(n, rest_y)
        for s, e, d in tip_moves:
            m = (t >= s) & (t < e)
            move[m] += d
            tip_y[m] += sgn * d
        bend = 20.0 + move
        ang = np.full(n, 10.0)
        tip_x = np.full(n, 430.0)
        disp = np.hypot(tip_x - 430.0, tip_y - rest_y)
        fg = np.zeros(n, bool)
        for s, e in foreign:
            fg |= (t >= s) & (t < e)
        ang[fg] = np.nan
        disp[fg] = np.nan
        g = pd.DataFrame({"frame": np.arange(n), "timestamp": t, "eye_x": 300.0, "eye_y": 200.0,
                          "abdomen_x": 400.0, "abdomen_y": 200.0, "tip_x": tip_x, "tip_y": tip_y,
                          "abdomen_bend_deg": -bend if bend_flipped else bend, "abdomen_angle_pct": ang,
                          "geometry_status": "ok", "abdomen_tip_disp_px": disp})
        if proboscis:
            g["proboscis_x"] = 300.0
            g["proboscis_y"] = 200.0 + 60.0 * sgn
        gp = g_dir / name / f"{name}_fly{slot}_geometry.parquet"
        gp.parent.mkdir(parents=True, exist_ok=True)
        g.to_parquet(gp)
        if stats:
            (g_dir / f"fly{slot}_geometry_stats.json").write_text(json.dumps(
                {"abdomen_tip_movement": {"rest_x_px": 430.0, "rest_y_px": rest_y}}))
    return {"trial_key": f"D/b1/1/testing_{trial_num}", "dataset": "D", "batch": "b1", "fly_number": "1",
            "fps": 40.0, "odor_on_s": on_s, "odor_s": 30.0, "eye_px": eye_px, "distances_path": str(d_path),
            "geometry_dir": str(g_dir / name), "abdomen_unusable": abdomen_unusable}


# --- Task 9: build fixtures ------------------------------------------------------------------------------
_WORKER_COLS = ("rest_per_px", "rest_per_eu", "has_abdomen", "abd_frac_finite", "n_ext_pre", "n_tucks_pre",
                "tuck_onset", "tuck_odor", "first_tuck_s", "geometry_path", "ventral_side", "bend_sign")


def _fake_index(cohort_name, n, out_of_window=0):
    import numpy as np
    import pandas as pd

    from per_analysis import coupling_data as cd

    keys = [f"{cohort_name}-D/b1/fly{i:03d}/testing_1" for i in range(n)]
    idx = pd.DataFrame({
        "trial_key": keys, "cohort": cohort_name, "dataset": f"{cohort_name}-D", "batch": "b1",
        "fly_number": [str(i) for i in range(n)], "fly_id": [k.rsplit("/", 1)[0] for k in keys],
        "rig": 1, "date": "2026-10-12", "phase": "testing", "trial_num": 1, "trial_pos": 7,
        "odor": "isoamylacetate-1", "odor_label": "IAA", "odor_on_s": 30.0, "odor_off_s": 60.0,
        "odor_dur_s": 30.0, "fps": 40.0, "eye_px": 40.0, "start_hour": 12.0, "group": "trained",
        "starved": True, "glue": "new", "exposed_odor": "isoamylacetate-1", "starve_h": 24.0,
        "in_window": [i >= out_of_window for i in range(n)], "trial_label": "testing_1_isoamylacetate-1",
        "odor_raw": "isoamylacetate-1", "distances_path": [f"/fake/{k}.parquet" for k in keys],
        "abdomen_unusable": pd.Series([pd.NA] * n, dtype="str"), "odor_s": 30.0,
        "geometry_dir": [f"/fake/geo/{k}" for k in keys]})
    idx.attrs["dropped"] = {"light_trials": 0}
    assert set(cd.TRIAL_COLUMNS) <= set(idx.columns) | set(_WORKER_COLS) | {
        "score", "responded", "human_score", "score_source"}
    report = pd.DataFrame({"cohort": [cohort_name], "dataset": [f"{cohort_name}-D"], "n_flies_all": [n],
                           "n_flies_in_window": [n - out_of_window]})
    return idx, report


def fake_build_env(monkeypatch, tmp_path, sizes, *, crash_on_key=None, geometry=True, out_of_window=None):
    """Patch every outside input of ``cd.build``; returns the output folder ``tmp_path / "_data"``."""
    import numpy as np
    import pandas as pd
    import yaml

    from per_analysis import coupling_data as cd
    from per_analysis.tucks import ClearParams

    tmp_path = Path(tmp_path)
    out_of_window = out_of_window or {}

    def cohort_index(cohort, *, window, **kw):
        return _fake_index(cohort.name, sizes[cohort.name], out_of_window.get(cohort.name, 0))

    def attach_scores(idx, **kw):
        out = idx.assign(score=pd.array([2] * len(idx), dtype="Int64"),
                         responded=pd.array([True] * len(idx), dtype="boolean"),
                         human_score=pd.array([pd.NA] * len(idx), dtype="Int64"),
                         score_source=pd.Series(["production"] * len(idx), dtype="str"))
        out.attrs = dict(idx.attrs)
        return out

    def trial_record(row, params):
        key = row["trial_key"]
        if crash_on_key is not None and key == crash_on_key:
            raise RuntimeError("planted crash")
        pos = float(int(key.split("/fly")[1].split("/")[0]))
        tr = {s: np.full(cd.N_FRAMES, pos, np.float32) for s in cd.SIGNALS}
        ev = [dict(trial_key=key, kind="tuck", onset_s=1.0, end_s=2.0, peak_s=1.5, amp=0.2, direction=None,
                   window="onset_0_3"),
              dict(trial_key=key, kind="extension", onset_s=3.0, end_s=4.0, peak_s=3.5, amp=0.5, direction=None,
                   window="during")]
        cols = dict(rest_per_px=60.0, rest_per_eu=1.5, has_abdomen=True, abd_frac_finite=1.0, n_ext_pre=0,
                    n_tucks_pre=0, tuck_onset=False, tuck_odor=False, first_tuck_s=float("nan"),
                    geometry_path="/fake/g.parquet", ventral_side=1, bend_sign=1)
        return dict(key=key, drop=None, traces=tr, events=ev, cols=cols)

    cfg = tmp_path / "config_build.yaml"
    cfg.write_text(yaml.safe_dump({
        "reaction_prediction": {"binary_threshold": 3, "model_path": "/x/model.json"},
        "analysis": {"b2b_pair_figures": {"windows": [{"start": "10:00", "end": "15:00"}]}}}))
    monkeypatch.setattr(cd, "cohort_index", cohort_index)
    monkeypatch.setattr(cd, "attach_scores", attach_scores)
    monkeypatch.setattr(cd, "trial_record", trial_record)
    monkeypatch.setattr(cd, "_cohort_has_geometry", lambda cohort, idx: geometry)
    monkeypatch.setattr(cd, "operative_config", lambda: cfg)
    monkeypatch.setattr(cd, "load_detector_params", lambda path=None: ClearParams())
    return tmp_path / "_data"


def count_worker_calls(monkeypatch):
    """Wrap the current ``cd.trial_record``; returns a callable giving the number of calls so far."""
    from per_analysis import coupling_data as cd

    inner, n = cd.trial_record, [0]

    def counted(row, params):
        n[0] += 1
        return inner(row, params)

    monkeypatch.setattr(cd, "trial_record", counted)
    return lambda: n[0]


def real_worker_env(monkeypatch, tmp_path, rows):
    """Patch only the outside inputs; the real ``trial_record`` runs on ``rows`` (made by ``make_trial``)."""
    import pandas as pd

    from per_analysis import coupling_data as cd

    real = cd.trial_record
    fake = fake_build_env(monkeypatch, tmp_path, {"odor10sp": 0})

    def cohort_index(cohort, *, window, **kw):
        idx, report = _fake_index(cohort.name, len(rows))
        for col in ("trial_key", "dataset", "batch", "fly_number", "fps", "odor_on_s", "odor_s", "eye_px",
                    "distances_path", "geometry_dir", "abdomen_unusable"):
            idx[col] = pd.Series([r.get(col) for r in rows], dtype=idx[col].dtype if col != "fps" else float)
        idx["fly_id"] = idx["dataset"] + "/" + idx["batch"] + "/" + idx["fly_number"]
        idx["trial_num"] = range(1, len(rows) + 1)
        return idx, report

    monkeypatch.setattr(cd, "cohort_index", cohort_index)
    monkeypatch.setattr(cd, "trial_record", real)
    return fake
