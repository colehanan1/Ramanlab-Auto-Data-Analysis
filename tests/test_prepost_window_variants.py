"""Pre-vs-post repeats re-scored on a changed window (user 2026-12-17).

Each variant changes ONE thing from production's scoring and writes NEW
folders, never the production ones:

    Odor-Plus-2s   scored [on + 1, off + 1 + 2)        (31.08 -> 43.08 s here)
    Delay-0.5s     scored [on + 0.5, off + 0.5)        (30.58 -> 40.58 s)
    Baseline-10s   baseline [on - 10, on), not [0, on) (20.08 -> 30.08 s)

The unit tests pin the arithmetic on synthetic rows. The integration tests run
the real model on the real hexanol rows and are skipped where those are absent:
production settings pushed through the variant code must reproduce
model_predictions.csv exactly, or no variant number can be trusted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.analysis import prepost_window_variants as pwv  # noqa: E402
from scripts.analysis import window_rescore as wr  # noqa: E402

HEX = "Hex-PrePost10sTrain10sP-Training-24-0.1"
DATA = Path("/home/ramanlab/Documents/cole/Data/CSVs-New-Opto-Flys")
PREDICTIONS = DATA / "model_predictions.csv"
WIDE = [DATA / "all_envelope_rows_wide_combined_base_pretest.parquet",
        DATA / "all_envelope_rows_wide_combined_base.parquet"]
CONFIG = REPO_ROOT / "config" / "config_new.yaml"


def _row(on=30.0, off=40.0, dur=70.0, fps=40.0, n_cols=3000):
    trace = np.arange(n_cols, dtype=float)
    row = {f"dir_val_{i}": trace[i] for i in range(n_cols)}
    row.update(fps=fps, trial_odor_on_s=on, trial_odor_off_s=off, trial_duration_s=dur)
    return pd.DataFrame([row])


# ── synthetic: the arithmetic ────────────────────────────────────────────────
def test_crop_to_baseline_keeps_only_the_last_10_s_before_odor():
    df = _row(on=30.0, off=40.0, dur=70.0, fps=40.0)
    out = pwv.crop_to_baseline(df, 10.0)
    # 20 s * 40 fps = 800 frames dropped: the trace now starts at old frame 800
    assert out.loc[0, "dir_val_0"] == 800.0
    assert out.loc[0, "trial_odor_on_s"] == pytest.approx(10.0)
    assert out.loc[0, "trial_odor_off_s"] == pytest.approx(20.0)
    assert out.loc[0, "trial_duration_s"] == pytest.approx(50.0)
    # the tail is padded, never wrapped round
    assert np.isnan(out.loc[0, "dir_val_2999"])
    # the input is not modified
    assert df.loc[0, "dir_val_0"] == 0.0 and df.loc[0, "trial_odor_on_s"] == 30.0


def test_crop_shift_is_whole_frames_so_the_baseline_is_exactly_10_s():
    df = _row(on=30.075, off=40.075, dur=70.1, fps=40.0)
    out = pwv.crop_to_baseline(df, 10.0)
    on = out.loc[0, "trial_odor_on_s"]
    assert on * 40.0 == pytest.approx(round(on * 40.0))   # valve-on on a frame
    assert on == pytest.approx(10.0)


def test_crop_leaves_a_trial_with_a_shorter_baseline_alone():
    df = _row(on=5.0, off=15.0, dur=20.0)      # the light-only probe's layout
    out = pwv.crop_to_baseline(df, 10.0)
    pd.testing.assert_frame_equal(out, df)


@pytest.mark.parametrize("name, scored, baseline", [
    ("production",   (31.075, 41.075), (0.0, 30.075)),
    ("Odor-Plus-2s", (31.075, 43.075), (0.0, 30.075)),
    ("Delay-0.5s",   (30.575, 40.575), (0.0, 30.075)),
    # +5 s past off instead of +2 (user 2026-12-18): alone, and in the combined set
    ("Odor-Plus-5s", (31.075, 46.075), (0.0, 30.075)),
    ("Combined-Plus-5s", (30.575, 45.575), (20.075, 30.075)),
    ("Baseline-10s", (31.075, 41.075), (20.075, 30.075)),
    # all three together (user 2026-12-18): 0.5 s delay, +2 s past off, 10 s baseline
    ("Combined",     (30.575, 42.575), (20.075, 30.075)),
])
def test_window_seconds_match_what_the_user_asked_for(name, scored, baseline):
    v = pwv.PRODUCTION if name == "production" else pwv.VARIANTS[name]
    b, s = pwv.window_seconds(v, on=30.075, off=40.075, model_delay_s=1.0)
    assert s == pytest.approx(scored)
    assert b == pytest.approx(baseline)


def test_each_variant_changes_exactly_one_thing():
    p = pwv.PRODUCTION
    for v in pwv.VARIANTS.values():
        if v.name.startswith("Combined"):
            continue
        changed = [v.spec != p.spec, v.delay_s != p.delay_s, v.baseline_s != p.baseline_s]
        assert sum(changed) == 1, v.name


def test_combined_is_exactly_the_three_single_changes_together():
    c, v = pwv.VARIANTS["Combined"], pwv.VARIANTS
    assert c.spec == v["Odor-Plus-2s"].spec
    assert c.delay_s == v["Delay-0.5s"].delay_s
    assert c.baseline_s == v["Baseline-10s"].baseline_s


def test_combined_plus_5s_differs_from_combined_only_in_the_extension():
    c, c5 = pwv.VARIANTS["Combined"], pwv.VARIANTS["Combined-Plus-5s"]
    assert c5.spec == pwv.VARIANTS["Odor-Plus-5s"].spec
    assert (c5.delay_s, c5.baseline_s) == (c.delay_s, c.baseline_s)


def test_combined_prints_its_windows_the_way_the_user_writes_them():
    text = pwv.describe(pwv.VARIANTS["Combined"], on=30.075, off=40.075, model_delay_s=1.0)
    assert text == "scored 30.58–42.58 s, baseline 20.08–30.08 s"


def test_variant_folders_never_land_on_a_production_folder(tmp_path):
    for v in pwv.VARIANTS.values():
        bars, traces = pwv.variant_folders(tmp_path, v)
        assert bars.name not in pwv.PRODUCTION_FOLDERS
        assert traces.name not in pwv.PRODUCTION_FOLDERS
        assert bars.parent == tmp_path and traces.parent == tmp_path
    with pytest.raises(ValueError):
        pwv.assert_not_production(tmp_path / "Pre-vs-Post-Repeats")
    with pytest.raises(ValueError):
        pwv.assert_not_production(tmp_path / "Pre-vs-Post-Repeats-Traces" / HEX)


# ── integration: the real model on the real hexanol rows ─────────────────────
_needs_data = pytest.mark.skipif(
    not (PREDICTIONS.exists() and all(p.exists() for p in WIDE) and CONFIG.exists()),
    reason="pipeline tables / config not on this machine",
)


@pytest.fixture(scope="module")
def hex_rows():
    paths = pwv.paths_from_config(CONFIG)
    template = pwv.load_template(paths["predictions_csv"], [HEX])
    wide = pwv.load_wide(paths["wide"], template)
    booster, cfg = pwv.load_model(paths["model_path"])
    return template, wide, booster, cfg


@_needs_data
def test_production_settings_reproduce_model_predictions_exactly(hex_rows):
    template, wide, booster, cfg = hex_rows
    scores = pwv.score_variant(wide, pwv.PRODUCTION, booster, cfg)
    got = wide[wr.KEY].assign(new=scores).merge(
        wr._norm_keys(template[wr.KEY + ["score"]]), on=wr.KEY)
    assert len(got) == len(template) > 500
    assert (got["new"] == got["score"].astype(int)).all(), \
        got.loc[got["new"] != got["score"], wr.KEY + ["new", "score"]]


@_needs_data
def test_delay_override_equal_to_the_models_own_delay_is_production(hex_rows):
    _t, wide, booster, cfg = hex_rows
    assert cfg.odor_delay_s == 1.0
    same = pwv.Variant("d1", pwv.PRODUCTION.spec, delay_s=1.0)
    np.testing.assert_array_equal(pwv.score_variant(wide, same, booster, cfg),
                                  pwv.score_variant(wide, pwv.PRODUCTION, booster, cfg))


@_needs_data
def test_baseline_10s_changes_baseline_values_and_nothing_else(hex_rows):
    _t, wide, _b, cfg = hex_rows
    prod = pwv.variant_raw_features(wide, pwv.PRODUCTION, cfg.odor_delay_s)
    ten = pwv.variant_raw_features(wide, pwv.VARIANTS["Baseline-10s"], cfg.odor_delay_s)
    # untouched: the whole-trial extremes, the fly-level values, the odor window's own
    for col in ("local_min", "local_max", "local_max_over_global_min", "global_max",
                "trimmed_global_min", "local_min_during", "local_max_during"):
        np.testing.assert_allclose(ten[col], prod[col], equal_nan=True, err_msg=col)
    # moved: baseline-derived values differ on at least some trials
    for col in ("local_min_before", "AUC-Before", "base_sd", "mean_shift_z"):
        assert not np.allclose(ten[col], prod[col], equal_nan=True), col


@pytest.mark.parametrize("x, text", [(31.075, "31.08"), (41.075, "41.08"),
                                     (43.075, "43.08"), (30.575, "30.58"),
                                     (20.075, "20.08"), (0.0, "0.00")])
def test_times_print_the_way_the_user_writes_them(x, text):
    assert pwv.fmt_s(x) == text


def test_traces_drop_flagged_flies_like_the_bar_figures(tmp_path):
    """State 0 / -1 flies are left out; state 1 and unlisted flies stay (user 2026-12-18)."""
    flagged = tmp_path / "flagged.csv"
    pd.DataFrame({
        "dataset": ["D", "D", "D"],
        "fly": ["b_rig_2", "b_rig_2", "b_rig_3"],
        "fly_number": [1.0, 2.0, None],      # one blank promotes the column to float
        "FLY-State(1, 0, -1)": [0, 1, -1],
        "comment": ["badrtraining", "", ""],
    }).to_csv(flagged, index=False)
    wide = pd.DataFrame({
        "dataset": ["D", "D", "D", "E"],
        "fly": ["b_rig_2", "b_rig_2", "b_rig_2", "b_rig_2"],
        "fly_number": [1, 2, 3, 1],
        "x": [0, 1, 2, 3],
    })
    kept = pwv.drop_flagged(wide, str(flagged))
    assert kept["x"].tolist() == [1, 2, 3]   # D/b_rig_2/1 flagged; E/... is another dataset
    assert pwv.drop_flagged(wide, "")["x"].tolist() == [0, 1, 2, 3]
