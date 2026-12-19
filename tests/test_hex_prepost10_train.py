#!/usr/bin/env python3
"""The hexanol 0.1 pre/post protocol and its split second half (user 2026-12-16:
"want to do training with hexanol 0.1 not iaa", "training should be 10s odor and
5s light not 30s", "the wait between training and testing is 10 minutes").

  config_v2_H_prepost10train.yaml  - pre-test / train / post-test, one launch
  config_v2_H_train10_post.yaml    - training + post-test only, for a fly whose
                                     pre-test already ran under another launch

Both train HEXANOL (valve H), 10 s odor, 5 s of solid light starting 5 s in, and
rest 10 min from the last training odor OFF to the first post-test odor ON.
"""
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

PICODE = Path(__file__).resolve().parent.parent / "PiCode"
sys.path.insert(0, str(PICODE))

import expand_config as ec
from expand_config import expand_config

VIALS = ["OFM_A", "OFM_B", "OFM_C", "OFM_E", "OFM_H", "OFM_L", "OFM_O"]
FULL = PICODE / "config_v2_H_prepost10train.yaml"
SPLIT = PICODE / "config_v2_H_train10_post.yaml"

# the order behaviorlocust actually recorded on 2026-12-16, by valve letter
RECORDED = ["A", "C", "H", "E", "B", "L", "P", "O",
            "H", "L", "P", "B", "A", "O", "E", "C"]


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _cfg(path, **overrides):
    cfg = yaml.safe_load(path.read_text())
    for k, v in overrides.items():
        if v is None:
            cfg["experiment"].pop(k, None)
        else:
            cfg["experiment"][k] = v
    return cfg


def _trials(cycle):
    out, gaps, cur = [], [], None
    for s in cycle["steps"]:
        name = s.get("name", "")
        if name == "Start Recording":
            cur = {"label": s.get("odor_label"), "pins": [], "secs": 0,
                   "odor_s": 0, "light": None}
        elif name == "Stop Recording":
            out.append(cur)
            cur = None
        elif cur is not None:
            cur["secs"] += s.get("duration", 0)
            pins = [a["pin"] for a in s.get("actions", []) if a.get("device") == "ofm"]
            if pins:
                cur["pins"] += pins
                cur["odor_s"] = s["duration"]
            if s.get("light_schedule"):
                cur["light"] = s["light_schedule"]
        elif s.get("duration"):
            gaps.append(s)
    return out, gaps


def _pins(cycle):
    return [t["pins"][0] for t in _trials(cycle)[0] if t["pins"]]


# ── the full session ───────────────────────────────────────────────────────


def test_full_session_is_pretest_training_posttest():
    assert [c["cycle"] for c in expand_config(_cfg(FULL))["cycles"]] == [5, 6, 7]


def test_training_is_hexanol_10s_odor_with_5s_of_light():
    tr = expand_config(_cfg(FULL))["cycles"][1]
    assert tr["repeat"] == 6
    (t,) = _trials(tr)[0]
    assert t["pins"] == ["OFM_H"]
    assert t["odor_s"] == 10
    assert t["secs"] == 70                       # 30 + 10 odor + 30
    assert t["light"] == [{"start": 5, "end": 10}]
    (seg,) = t["light"]
    assert seg["end"] - seg["start"] == 5        # 5 s of light
    assert seg["end"] <= t["odor_s"]             # never outlasts the odor


def test_the_training_light_is_solid():
    odor = [s for s in expand_config(_cfg(FULL))["cycles"][1]["steps"]
            if s.get("light_schedule")]
    (step,) = odor
    assert step["light_duty"] == 100.0


def test_a_control_run_is_the_same_odor_unlit():
    tr = expand_config(_cfg(FULL), control=True)["cycles"][1]
    (t,) = _trials(tr)[0]
    assert t["pins"] == ["OFM_H"] and t["odor_s"] == 10 and t["light"] is None


def test_120s_from_odor_off_to_the_next_training_odor_on():
    tr = expand_config(_cfg(FULL))["cycles"][1]
    _, gaps = _trials(tr)
    assert [g["duration"] for g in gaps] == [60]
    assert 30 + 60 + 30 == 120


def test_ten_minutes_from_training_to_testing():
    """User 2026-12-16: 10 minutes, odor off -> odor on, so delay_after is 480
    once the 30 s post, the trailing 60 s gap and the 30 s baseline are counted."""
    tr = expand_config(_cfg(FULL))["cycles"][1]
    assert tr["delay_after"] == 480
    assert 30 + 60 + tr["delay_after"] + 30 == 600


def test_the_pretest_rest_stays_30_min():
    pre = expand_config(_cfg(FULL))["cycles"][0]
    assert pre["delay_after"] == 1740
    assert 30 + pre["delay_after"] + 30 == 1800


def test_panels_are_16_trials_opening_on_hexanol():
    """Every stimulus twice in BOTH panels, hexanol included: the user tried a
    15-trial pre-test (hexanol once) on 2026-12-16 and reverted the same day
    ("just make it the same as what we did earlier today batch 2 group"), so
    experiment.pretest_trained_repeats stays out of this config."""
    cfg = _cfg(FULL)
    assert "pretest_trained_repeats" not in cfg["experiment"]
    assert "posttest_trained_repeats" not in cfg["experiment"]
    for seed in range(20):
        random.seed(seed)
        pre, _, post = expand_config(cfg)["cycles"]
        pins = _pins(pre)
        assert len(pins) == 16
        assert Counter(pins) == Counter({p: 2 for p in VIALS + ["OFM_P"]})
        assert pins[0] == "OFM_H"                # panel_trained_first
        assert all(a != b for a, b in zip(pins, pins[1:]))
        assert _pins(post) == pins               # posttest_same_order
        assert all(t["odor_s"] == 10 and t["secs"] == 70
                   for t in _trials(pre)[0])


def test_the_probe_rides_inside_the_post_test_cycle():
    post = expand_config(_cfg(FULL))["cycles"][2]
    trials, _ = _trials(post)
    probe = trials[-1]
    assert len(trials) == 17
    assert probe["label"] == "LightOnly" and probe["pins"] == []
    assert probe["secs"] == 20 and probe["light"] == [{"start": 0, "end": 10}]


def test_full_session_length():
    total = 0
    for c in expand_config(_cfg(FULL))["cycles"]:
        per = sum(s.get("duration", 0) for s in c["steps"])
        total += per * c["repeat"] + c["delay_after"]
    # 16x70 + 1740 + 6x(70+60) + 480 + 16x70 + 20
    assert total == 1120 + 1740 + 780 + 480 + 1120 + 20
    assert total == 5260          # 1 h 27 min 40 s


def test_it_refuses_to_run_if_valve_H_holds_something_else():
    cfg = _cfg(FULL)
    ec.ODOR_CONFIG_MAP["OFM_H"] = dict(ec.ODOR_CONFIG_MAP["OFM_H"], folder="Lin")
    try:
        with pytest.raises(ValueError, match="this config trains"):
            expand_config(cfg)
    finally:
        ec.ODOR_CONFIG_MAP["OFM_H"] = dict(ec.ODOR_CONFIG_MAP["OFM_H"], folder="Hex")


def test_push_folder_is_the_hexanol_cohort():
    from experiment_scheduler import get_push_folder
    cohort = yaml.safe_load(FULL.read_text())["experiment"]["cohort"]
    path = get_push_folder("OFM_H", "Training", "u@h:/base", starvation_hours=24,
                           odor_vial_conc="0.1", sensitivity=True, cohort=cohort)
    assert path.rstrip("/").endswith("/Hex-PrePost10sTrain10sP-Training-24-0.1")


# ── the split second half ──────────────────────────────────────────────────


def test_split_session_is_training_then_posttest_only():
    cfg = _cfg(SPLIT, posttest_odors=RECORDED)
    cycles = expand_config(cfg)["cycles"]
    assert [c["cycle"] for c in cycles] == [6, 7]      # no pre-test cycle
    assert _pins(cycles[0]) == ["OFM_H"]


def test_the_split_posttest_replays_the_recorded_order():
    cfg = _cfg(SPLIT, posttest_odors=RECORDED)
    for seed in range(10):                            # order must not depend on the draw
        random.seed(seed)
        post = expand_config(cfg)["cycles"][1]
        assert _pins(post) == [f"OFM_{x}" for x in RECORDED]
        assert len(_trials(post)[0]) == 17            # 16 + the light probe


def test_the_split_half_keeps_the_same_training_and_rest():
    cfg = _cfg(SPLIT, posttest_odors=RECORDED)
    tr = expand_config(cfg)["cycles"][0]
    (t,) = _trials(tr)[0]
    assert tr["repeat"] == 6 and tr["delay_after"] == 480
    assert t["pins"] == ["OFM_H"] and t["odor_s"] == 10
    assert t["light"] == [{"start": 5, "end": 10}]
    assert [g["duration"] for g in _trials(tr)[1]] == [60]


def test_the_split_half_refuses_without_a_recorded_order():
    """Drawing a fresh order here would silently break the pre/post pairing the
    whole protocol exists for."""
    with pytest.raises(ValueError, match="skip_pretest_cycle needs"):
        expand_config(_cfg(SPLIT))                     # posttest_odors: []


def test_posttest_odors_rejects_a_valve_that_is_not_on_the_panel():
    with pytest.raises(ValueError, match="not a panel valve"):
        expand_config(_cfg(SPLIT, posttest_odors=["H", "Z"]))


def test_posttest_odors_takes_letters_a_string_or_full_pins():
    want = ["OFM_H", "OFM_P", "OFM_C"]
    for spec in (["H", "P", "C"], "H P C", ["OFM_H", "OFM_P", "OFM_C"], ["h", "p", "c"]):
        cfg = _cfg(SPLIT, posttest_odors=spec)
        assert _pins(expand_config(cfg)["cycles"][1]) == want, spec


def test_an_explicit_order_also_overrides_a_full_sessions_draw():
    """The key works in a session that does have a pre-test, where it replaces
    both posttest_same_order and the fresh draw."""
    cfg = _cfg(FULL, posttest_odors=["H", "P"])
    random.seed(0)
    pre, _, post = expand_config(cfg)["cycles"]
    assert len(_pins(pre)) == 16                      # pre-test untouched
    assert _pins(post) == ["OFM_H", "OFM_P"]


# ── the IAA protocols must not have moved ──────────────────────────────────


def test_the_iaa_protocols_are_untouched():
    for name, odor_s, light in (("config_v2_A_prepost30train.yaml", 30, [{"start": 5, "end": 30}]),
                                ("config_v2_A_prepost10s.yaml", 10, [{"start": 4, "end": 10}])):
        cfg = yaml.safe_load((PICODE / name).read_text())
        random.seed(3)
        cycles = expand_config(cfg)["cycles"]
        assert [c["cycle"] for c in cycles] == [5, 6, 7], name
        (t,) = _trials(cycles[1])[0]
        assert t["pins"] == ["OFM_A"] and t["odor_s"] == odor_s and t["light"] == light, name
        assert cycles[1]["delay_after"] == 1680 if "30train" in name else True
