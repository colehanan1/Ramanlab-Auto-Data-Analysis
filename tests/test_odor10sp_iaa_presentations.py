"""IAA-Odor10sP (PiCode config_v2_A_10s.yaml, 2026-11-24): the post-test opens
AND closes with IAA (testing_1 and testing_9), then runs the light-only probe
as testing_10_LightOnly.

Two things broke the training-vs-control bars for it:

* the v2 rule "testing_9 is the light trial" dropped the second IAA exposure,
  although its label names an odor (``testing_9_isoamylacetate-1``);
* the trained-odor match compared ``"Isoamyl Acetate"`` with the pins-file
  label ``"isoamylacetate-1"`` and failed on the space, so the two IAA
  presentations were never numbered and the tick was never bolded.

The two exposures must stay SEPARATE bars (first / second exposure), each
scored over its own trials -- never merged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT, PROJECT_ROOT / "scripts", PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.analysis import envelope_visuals as ev  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rm_tvc_odor10sp",
    PROJECT_ROOT / "scripts" / "analysis" / "reaction_matrix_training_vs_control.py",
)
tvc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tvc
_spec.loader.exec_module(tvc)

DS = "IAA-Odor10sP-Training-24-1"


@pytest.fixture(autouse=True)
def _v2():
    saved = ev.get_protocol()
    ev.set_protocol("v2")
    yield
    ev.set_protocol(saved)


# ── light-only detection ────────────────────────────────────────────────────
@pytest.mark.parametrize("label", [
    "testing_9_isoamylacetate-1",
    "testing_9_paraffinoil-100",
    "testing_9_3-octonol-0.1",
    "testing_9_benzaldehyde-0.1",
])
def test_testing_9_with_odor_conc_label_is_an_odor_trial(label):
    assert ev._is_light_only_label(label) is False


@pytest.mark.parametrize("label", [
    "testing_10_lightonly",
    "testing_10_LightOnly",
    # unchanged: every older testing_9 form stays the light trial
    "testing_9",
    "testing_9_lightonly",
    "testing_9_Citral",
    "testing_9_fly1_distances_fly1_angle_distance_rms_envelope",
])
def test_light_only_labels_unchanged(label):
    assert ev._is_light_only_label(label) is True


def test_legacy_protocol_unaffected():
    ev.set_protocol("legacy")
    assert ev._is_light_only_label("testing_9_isoamylacetate-1") is False
    assert ev._is_light_only_label("testing_11_citral") is True


# ── bars: two IAA exposures, kept separate ─────────────────────────────────
def _binary_csv(tmp_path, hits_first, hits_second):
    out_dir = tmp_path / "matrix"
    ds_dir = ev.resolve_dataset_output_dir(out_dir, DS)
    ds_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (h1, h2) in enumerate(zip(hits_first, hits_second), start=1):
        fly = ("november_24_batch_1", i)
        rows += [
            (*fly, 1, "isoamylacetate-1", h1),
            (*fly, 2, "citral-1", 0),
            (*fly, 3, "paraffinoil-100", 0),
            (*fly, 9, "isoamylacetate-1", h2),
        ]
    pd.DataFrame(rows, columns=["fly", "fly_number", "trial_num", "odor_sent", "during_hit"]).to_csv(
        ds_dir / f"binary_reactions_{DS}_unordered.csv", index=False
    )
    return out_dir


def test_iaa_first_and_second_exposure_are_separate_bars(tmp_path):
    out_dir = _binary_csv(tmp_path, hits_first=[1, 0, 0, 0], hits_second=[1, 1, 1, 0])
    stats = tvc._load_rates_from_binary_csv(out_dir, DS, DS, include_hexanol=True)
    s = stats.set_index("odor")
    assert "isoamylacetate-1" not in s.index          # never merged
    first, second = s.loc["isoamylacetate-1 1"], s.loc["isoamylacetate-1 2"]
    # each exposure is scored over its own 4 trials, not pooled to 8
    assert (first.num_trials, first.num_reactions, first.rate) == (4, 1, 25.0)
    assert (second.num_trials, second.num_reactions, second.rate) == (4, 3, 75.0)
    assert bool(first.is_trained) and bool(second.is_trained)
    assert not s.loc["citral-1", "is_trained"]
    assert not s.loc["paraffinoil-100", "is_trained"]


def test_bar_ticks_read_first_and_second_exposure(tmp_path):
    out_dir = _binary_csv(tmp_path, [1, 0, 0, 0], [1, 1, 1, 0])
    stats = tvc._load_rates_from_binary_csv(out_dir, DS, DS, include_hexanol=True)
    fig, ax = plt.subplots()
    try:
        tvc.plot_training_vs_control_bars(ax, stats, stats.copy(), title="t")
        ticks = {t.get_text(): t for t in ax.get_xticklabels()}
    finally:
        plt.close(fig)
    assert "isoamylacetate-1 (1st)" in ticks
    assert "isoamylacetate-1 (2nd)" in ticks
    assert ticks["isoamylacetate-1 (1st)"].get_weight() == "bold"
    assert "citral-1" in ticks and ticks["citral-1"].get_weight() != "bold"


# ── score summary (mean_score_train_vs_ctrl_*): same split ─────────────────
def test_score_summary_numbers_both_iaa_exposures():
    from scripts.analysis import score_summary as ss
    rows = []
    for fn in (1, 2):
        for label, score in [("testing_1_isoamylacetate-1", 1.0), ("testing_2_citral-1", 0.0),
                             ("testing_9_isoamylacetate-1", 3.0), ("testing_10_lightonly", 5.0)]:
            rows.append({"dataset": DS, "fly": "november_24_batch_1", "fly_number": fn,
                         "trial_label": label, "trial_type": "testing", "score": score})
    df = ss._load_scores(pd.DataFrame(rows))
    iaa = df[df["odor_col"].str.startswith("isoamylacetate")]
    assert sorted(set(iaa["odor_col"])) == ["isoamylacetate-1 1", "isoamylacetate-1 2"]
    assert iaa.groupby("odor_col")["score"].mean().to_dict() == {
        "isoamylacetate-1 1": 1.0, "isoamylacetate-1 2": 3.0}
    assert not df["trial"].astype(str).str.contains("lightonly").any()
