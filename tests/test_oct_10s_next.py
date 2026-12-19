"""3-Octanol protocol (Odor30s10sP cohort): config_v2_O_10s.yaml + oct_10s_next.py.

Same session as the IAA one (config_v2_A_10s.yaml / iaa_10s_next.py) with
OFM_O as the trained odor, its own per-rig rotation history, and its own
3Oct-Odor30s10sP-<mode>-24-0.1 push folder.
"""
import importlib.util
import random
import sys
from pathlib import Path

import pytest
import yaml

PICODE = Path(__file__).resolve().parents[1] / "PiCode"
sys.path.insert(0, str(PICODE))

import expand_config as ec  # noqa: E402
from expand_config import expand_config  # noqa: E402


def _load_mod(name):
    spec = importlib.util.spec_from_file_location(name, PICODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oct_nxt = _load_mod("oct_10s_next")
iaa_nxt = _load_mod("iaa_10s_next")

VIALS = ["OFM_A", "OFM_B", "OFM_C", "OFM_E", "OFM_H", "OFM_L", "OFM_O"]
O_CFG = PICODE / "config_v2_O_10s.yaml"
A_CFG = PICODE / "config_v2_A_10s.yaml"
FULL = ["--fly", "1", "--n-flies", "4", "--fly-type", "GR5a", "--born-date", "12/01/2026",
        "--starved-date", "12/07/2026", "--starved-time", "20:00", "--starvation-hours", "24",
        "--odor-vial-conc", "E=1,H=0.1,O=0.1,I=1,C=1,B=0.1,L=1",
        "--odor-vial-created-date", "12/01/2026", "--retinal-vial-activate-date", "12/01/2026"]


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _load(p):
    return yaml.safe_load(p.read_text())


def _pins(cyc):
    return [a["pin"] for s in cyc["steps"] if s["name"] == "Testing Odor Only"
            for a in s.get("actions", [])]


# ── config ─────────────────────────────────────────────────────────────
def test_o_config_settings():
    o = _load(O_CFG)["experiment"]
    assert o["trained_odor"] == "OFM_O"
    assert o.get("expect_trained_odor") == "3Oct"
    assert o["cohort"] == "Odor30s10sP"
    assert o["odor_duration"] == 10            # post-test odor
    assert o["training_odor_duration"] == 30   # user 2026-12-09
    assert o["light_schedule"] == [{"start": 4, "end": 30}]
    assert o["testing_sequence"] == "trained_last"
    assert o["testing_paraffin"] is True


@pytest.mark.parametrize("control", [False, True])
def test_training_is_six_30s_3oct_light_4_to_30_only_when_training(control):
    out = expand_config(_load(O_CFG), control=control)
    train = out["cycles"][0]
    assert train["repeat"] == 6
    odor = [s for s in train["steps"] if any(
        a.get("pin") == "OFM_O" for a in s.get("actions", []))]
    assert len(odor) == 1 and odor[0]["duration"] == 30
    if control:
        assert "light_schedule" not in odor[0]
    else:
        assert odor[0]["light_schedule"] == [{"start": 4, "end": 30}]
        assert odor[0]["light_duty"] == 100.0


@pytest.mark.parametrize("control", [False, True])
def test_post_test_odors_stay_10s(control):
    out = expand_config(_load(O_CFG), control=control)
    durs = [st["duration"] for st in out["cycles"][1]["steps"]
            if st["name"] == "Testing Odor Only" and st.get("actions")]
    assert len(durs) == 9 and set(durs) == {10}   # incl. the paraffin click trial


def test_training_odor_duration_validated():
    with pytest.raises(ValueError):
        expand_config({"format": "v2", "experiment": {
            "trained_odor": "OFM_O", "training_odor_duration": 0}})


def test_light_past_training_odor_refused():
    with pytest.raises(ValueError):
        expand_config({"format": "v2", "experiment": {
            "trained_odor": "OFM_O", "odor_duration": 30, "training_odor_duration": 10,
            "light_schedule": [{"start": 4, "end": 30}]}}, control=False)


@pytest.mark.parametrize("control", [False, True])
def test_post_test_3oct_shuffled_in_and_last(control):
    """User 2026-12-09: the first 3-Oct test is shuffled in with the 6 other
    vials + paraffin (any of slots 1-8); the second 3-Oct stays last."""
    out = expand_config(_load(O_CFG), control=control)
    pins = _pins(out["cycles"][1])
    assert len(pins) == 9
    assert pins[-1] == "OFM_O"
    assert sorted(pins[:-1]) == sorted(["OFM_O", "OFM_A", "OFM_B", "OFM_C", "OFM_E",
                                        "OFM_H", "OFM_L", "OFM_P"])
    assert pins.count("OFM_O") == 2
    probe = [s for s in out["cycles"][1]["steps"]
             if s.get("odor_label") == "LightOnly" and s.get("light_schedule")]
    assert len(probe) == 1 and probe[0]["duration"] == 15


def test_first_3oct_position_varies_including_slot_1():
    seen = set()
    for seed in range(300):
        random.seed(seed)
        pins = _pins(expand_config(_load(O_CFG), control=True)["cycles"][1])
        seen.add(pins.index("OFM_O"))
        assert pins[-1] == "OFM_O"
    assert seen == set(range(8))


def test_iaa_10s_keeps_trained_first():
    for seed in range(20):
        random.seed(seed)
        pins = _pins(expand_config(_load(A_CFG), control=True)["cycles"][1])
        assert pins[0] == "OFM_A" and pins[-1] == "OFM_A"


def test_trained_last_sequence_without_paraffin():
    for seed in range(50):
        random.seed(seed)
        seq = ec._testing_odor_sequence("OFM_O", "trained_last")
        assert len(seq) == 8 and seq[-1] == "OFM_O" and seq.count("OFM_O") == 2
        assert sorted(seq[:-1]) == sorted(VIALS)


@pytest.mark.parametrize("mode", ["Training", "Control"])
def test_push_folder_is_3oct_odor30s10sp(mode):
    from experiment_scheduler import get_push_folder
    cohort = _load(O_CFG)["experiment"]["cohort"]
    got = get_push_folder("OFM_O", mode, "h:/base", starvation_hours=24,
                          odor_vial_conc="0.1", cohort=cohort)
    assert got == f"h:/base/3Oct-Odor30s10sP-{mode}-24-0.1/"


# ── launcher ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("version,flag", [("training", "--training"), ("control", "--control")])
def test_oct_argv_uses_o_config(version, flag):
    argv = oct_nxt.build_argv("combinedv2_1_pi3.py", version, FULL)
    assert argv[:6] == ["combinedv2_1_pi3.py", "--config", "config_v2_O_10s.yaml",
                        flag, "--push-mode", "hub"]


def test_iaa_launcher_unchanged():
    argv = iaa_nxt.build_argv("combinedv2_1_pi3.py", "training", FULL)
    assert argv[:3] == ["combinedv2_1_pi3.py", "--config", "config_v2_A_10s.yaml"]
    assert iaa_nxt.DEFAULT_HISTORY.name == "iaa_10s_history.txt"


def test_oct_history_is_its_own_file():
    assert oct_nxt.DEFAULT_HISTORY.name == "oct_10s_history.txt"
    assert oct_nxt.DEFAULT_HISTORY != iaa_nxt.DEFAULT_HISTORY


def test_oct_rotation_balanced_in_blocks_of_two():
    rng = random.Random(5)
    hist = []
    for _ in range(40):
        hist.append(oct_nxt.choose(hist, rng))
    for i in range(0, 40, 2):
        assert sorted(hist[i:i + 2]) == ["control", "training"]


def test_oct_dry_run_records_nothing_and_prints_o_config(tmp_path, capsys):
    h = tmp_path / "h.txt"
    oct_nxt.main(["--history", str(h), "--host", "flybehavior3", "--dry-run", *FULL])
    out = capsys.readouterr().out
    assert "config_v2_O_10s.yaml" in out and "config_v2_A_10s.yaml" not in out
    assert not h.exists()


def test_oct_show_reads_its_history(tmp_path, capsys):
    h = tmp_path / "h.txt"
    h.write_text("2026-12-08 20:00  training  fly=1\n")
    oct_nxt.main(["--history", str(h), "--show"])
    assert "CONTROL" in capsys.readouterr().out


def test_iaa_dry_run_still_prints_a_config(tmp_path, capsys):
    iaa_nxt.main(["--history", str(tmp_path / "h"), "--host", "flybehavior3",
                  "--dry-run", *FULL])
    assert "config_v2_A_10s.yaml" in capsys.readouterr().out


# ── pipeline: config_new.yaml lists the folders the rig pushes to ──────
CONFIG_NEW = Path(__file__).resolve().parents[1] / "config" / "config_new.yaml"


@pytest.mark.skipif(not CONFIG_NEW.exists(), reason="config/ is gitignored")
@pytest.mark.parametrize("mode", ["Training", "Control"])
def test_config_new_lists_3oct_odor30s10sp_push_folder(mode):
    from experiment_scheduler import get_push_folder
    folder = get_push_folder("OFM_O", mode, "h:/b", starvation_hours=24,
                             odor_vial_conc="0.1",
                             cohort=_load(O_CFG)["experiment"]["cohort"])
    name = folder.rstrip("/").rsplit("/", 1)[-1]
    assert name in yaml.safe_load(CONFIG_NEW.read_text())["datasets"]
