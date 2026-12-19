"""3-Octanol's two post-test exposures plot as 1st and 2nd, not one pooled odor.

The rigs label 3-Octanol ``3-octonol-0.1`` (pins-file spelling, with an *o*),
while ``_trained_label`` resolves every 3Oct cohort to ``"3-Octanol"``. The
odor keys then differed (``3octonol`` vs ``3octanol``), ``is_trained_odor``
never matched, and the cohort's two 3-Oct exposures (one shuffled in among the
post-test odors, one last; config_v2_O_10s.yaml) merged into one reaction-rate
bar and one matrix column.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT, PROJECT_ROOT / "scripts", PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.analysis import envelope_visuals as ev  # noqa: E402
from scripts.analysis.envelope_visuals import resolve_dataset_output_dir  # noqa: E402

_TVC_PATH = PROJECT_ROOT / "scripts" / "analysis" / "reaction_matrix_training_vs_control.py"
_spec = importlib.util.spec_from_file_location("reaction_matrix_training_vs_control", _TVC_PATH)
tvc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tvc
_spec.loader.exec_module(tvc)

DS = "3Oct-Odor30s10sP-Training-24-0.1"


@pytest.mark.parametrize("label", ["3-octonol-0.1", "3-Octonol", "3-octanol-0.1", "3-Octanol (0.1%)"])
def test_rig_spelling_matches_the_trained_3oct(label):
    assert ev.is_trained_odor(label, ev._trained_label(DS))


@pytest.mark.parametrize("label", ["hexanol-0.1", "isoamylacetate-1", "linalool-1", "paraffinoil-100"])
def test_other_odors_are_not_the_trained_3oct(label):
    assert not ev.is_trained_odor(label, ev._trained_label(DS))


def test_iaa_matching_unchanged():
    trained = ev._trained_label("IAA-Odor10sP-Training-24-1")
    assert ev.is_trained_odor("isoamylacetate-1", trained)
    assert not ev.is_trained_odor("3-octonol-0.1", trained)


def _write_binary_csv(out_dir: Path) -> None:
    """Two flies; 3-Oct first shuffled to trial 3 (fly 1) / trial 6 (fly 2), last at 9."""
    rows = []
    orders = {
        "1": ["linalool-1", "citral-1", "3-octonol-0.1", "hexanol-0.1", "paraffinoil-100",
              "benzaldehyde-0.1", "ethylbutyrate-1", "isoamylacetate-1", "3-octonol-0.1"],
        "2": ["citral-1", "hexanol-0.1", "linalool-1", "paraffinoil-100", "benzaldehyde-0.1",
              "3-octonol-0.1", "isoamylacetate-1", "ethylbutyrate-1", "3-octonol-0.1"],
    }
    # Fly 1 responds to its 1st 3-Oct only; fly 2 to both.
    hits = {("1", 3): 1, ("2", 6): 1, ("2", 9): 1}
    for fn, odors in orders.items():
        for t, odor in enumerate(odors, start=1):
            rows.append({"dataset": DS, "fly": "december_09_batch_1_rig_3", "fly_number": fn,
                         "trial_num": t, "odor_sent": odor, "during_hit": hits.get((fn, t), 0),
                         "after_hit": 0})
    ds_dir = resolve_dataset_output_dir(out_dir, DS)
    ds_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ds_dir / f"binary_reactions_{DS}_unordered.csv", index=False)


def test_reaction_rate_bars_split_3oct_by_exposure(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "_ACTIVE_PROTOCOL", "v2")
    _write_binary_csv(tmp_path)
    stats = tvc._load_rates_from_binary_csv(tmp_path, DS, DS, include_hexanol=True)
    by = stats.set_index("odor")
    assert "3-octonol-0.1" not in by.index
    # 1st exposure = earliest 3-Oct trial of each fly, wherever it was shuffled.
    assert by.loc["3-octonol-0.1 1", "num_trials"] == 2
    assert by.loc["3-octonol-0.1 1", "num_reactions"] == 2
    assert by.loc["3-octonol-0.1 2", "num_trials"] == 2
    assert by.loc["3-octonol-0.1 2", "num_reactions"] == 1
    assert by.loc["3-octonol-0.1 1", "is_trained"] and by.loc["3-octonol-0.1 2", "is_trained"]
    # Untrained odors given once stay one bar each.
    assert by.loc["hexanol-0.1", "num_trials"] == 2


def test_tick_label_reads_1st_and_2nd():
    assert ev.presentation_tick_label("3-octonol-0.1 1", True) == "3-octonol-0.1 (1st)"
    assert ev.presentation_tick_label("3-octonol-0.1 2", True) == "3-octonol-0.1 (2nd)"


def test_per_fly_panel_titles_number_repeated_trained_odor():
    names = ["benzaldehyde-0.1", "3-octonol-0.1", "hexanol-0.1", "3-octonol-0.1"]
    flags = [False, True, False, True]
    assert ev.number_repeated_trained_panels(names, flags) == [
        "benzaldehyde-0.1", "3-octonol-0.1 (1st)", "hexanol-0.1", "3-octonol-0.1 (2nd)",
    ]


def test_per_fly_panel_titles_leave_single_and_untrained_repeats_alone():
    # A trained odor given once gets no suffix; an untrained repeat is not numbered.
    assert ev.number_repeated_trained_panels(["iaa", "hex", "hex"], [True, False, False]) == [
        "iaa", "hex", "hex",
    ]


def test_fly_traces_trained_key_follows_the_dataset():
    spec = importlib.util.spec_from_file_location(
        "odor10sp_fly_traces", PROJECT_ROOT / "scripts" / "analysis" / "odor10sp_fly_traces.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.trained_key("3Oct-Odor30s10sP-Training-24-0.1") == "3-octonol"
    assert m.trained_key("IAA-Odor10sP-Control-24-1") == "isoamylacetate"
    m.TRAINED_KEY = "3-octonol"
    order = m.panel_order(["hexanol-0.1", "paraffinoil-100", "3-octonol-0.1 2", "3-octonol-0.1 1"])
    assert order == ["3-octonol-0.1 1", "3-octonol-0.1 2", "hexanol-0.1", "paraffinoil-100"]
    assert m.panel_title("3-octonol-0.1 1") == "3-Octanol 0.1 (1st)"
    assert m.panel_title("3-octonol-0.1 2") == "3-Octanol 0.1 (2nd)"
