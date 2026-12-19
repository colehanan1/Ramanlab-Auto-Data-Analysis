#!/usr/bin/env python3
"""config_v2_A_prepost30train.yaml: IAA pre-test / training / post-test where the
pre- and post-test keep the 10 s odor but TRAINING runs a 30 s odor (user
2026-12-15).

  pre-test  - 7 vials + the paraffin click, each twice (two shuffled rounds of 8),
              70 s clip (30 s + 10 s odor + 30 s), back to back - unchanged
  rest      - 30 min, last pre-test odor-off -> first training odor-on
  training  - 6 x IAA, 30 s odor, light SOLID t=5 -> t=30 (on 5 s into the odor,
              off with it: 25 s of light), 90 s clip + 60 s gap, so 120 s from
              each odor OFF to the next odor ON (= 150 s onset to onset)
  rest      - 30 min, last training odor-off -> first post-test odor-on
  post-test - the pre-test's exact order, back to back - unchanged
  probe     - 5 s + 10 s solid light + 5 s, tagged testing_17_LightOnly

The pre/post half must come out byte-identical to the 10 s protocol's: the only
difference between the two configs is the training block.
"""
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
CFG_PATH = PICODE / "config_v2_A_prepost30train.yaml"
TEN_S_PATH = PICODE / "config_v2_A_prepost10s.yaml"

TRIAL_S = 90          # 30 s baseline + 30 s odor + 30 s post
TRAIN_GAP_S = 60      # user 2026-12-15: a minute between training trials
LIGHT_ON_S = 5        # light starts 5 s into the odor
ODOR_S = 30


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _cfg(path=CFG_PATH):
    return yaml.safe_load(path.read_text())


def _trials(cycle):
    """[(label, pins, recording seconds, odor seconds, light)] per recording,
    plus the idle gap steps that sit between recordings."""
    out, gaps, cur = [], [], None
    for s in cycle["steps"]:
        name = s.get("name", "")
        if name == "Start Recording":
            cur = {"label": s.get("odor_label"), "pins": [], "secs": 0, "light": None,
                   "odor_s": 0}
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


def _expand(path=CFG_PATH, control=False):
    return expand_config(_cfg(path), control=control)


def test_three_cycles_no_separate_light_cycle():
    assert [c["cycle"] for c in _expand()["cycles"]] == [5, 6, 7]


# ── the half that must NOT change ──────────────────────────────────────────


def test_pretest_keeps_the_10s_protocols_shape():
    pre = _expand()["cycles"][0]
    trials, gaps = _trials(pre)
    assert gaps == []                            # back to back
    odors = [t["pins"][0] for t in trials]
    assert len(odors) == 16
    assert odors[0] == "OFM_A"                   # panel_trained_first
    assert Counter(odors) == Counter({p: 2 for p in VIALS + ["OFM_P"]})
    assert sorted(odors[:8]) == sorted(VIALS + ["OFM_P"])
    assert sorted(odors[8:]) == sorted(VIALS + ["OFM_P"])
    assert all(a != b for a, b in zip(odors, odors[1:]))
    for t in trials:
        assert t["secs"] == 70 and t["odor_s"] == 10 and t["light"] is None


def test_posttest_repeats_the_pretest_order_then_the_light_probe():
    random_state = __import__("random").getstate()
    for seed in range(20):
        __import__("random").seed(seed)
        pre, _, post = _expand()["cycles"]
        pre_odors = [t["pins"][0] for t in _trials(pre)[0]]
        post_trials, gaps = _trials(post)
        assert gaps == []
        assert [t["pins"][0] for t in post_trials[:-1]] == pre_odors
        probe = post_trials[-1]
        assert probe["label"] == "LightOnly" and probe["pins"] == []
        assert probe["secs"] == 20 and probe["light"] == [{"start": 0, "end": 10}]
        assert all(t["light"] is None for t in post_trials[:-1])
        assert post["delay_after"] == 0
    __import__("random").setstate(random_state)


def test_the_two_configs_draw_the_same_panel_bar_the_front_loaded_slot():
    """Same seed, same panel — except this protocol moves the trained valve to
    slot 1 (user 2026-12-15). Front-loading is a swap and draws no extra random
    numbers, so the ten-second panel with the same swap applied IS this one:
    the protocols stay comparable trial for trial."""
    import random

    def swapped(panel):
        panel = list(panel)
        i = panel.index(["OFM_A"])
        panel[0], panel[i] = panel[i], panel[0]
        return panel

    moved = 0
    for seed in range(20):
        out = {}
        for name, path in (("new", CFG_PATH), ("ten", TEN_S_PATH)):
            random.seed(seed)
            pre, _, post = _expand(path)["cycles"]
            out[name] = [[t["pins"] for t in _trials(pre)[0]],
                         [t["pins"] for t in _trials(post)[0]]]
        assert out["new"] == [swapped(p) for p in out["ten"]], seed
        assert out["new"][0][0] == ["OFM_A"]
        moved += out["new"] != out["ten"]
    # most seeds do not hand slot 1 to the trained odor by chance (1 in 8)
    assert moved >= 15


# ── the half the user changed ──────────────────────────────────────────────


def test_training_is_a_30s_odor_with_light_5s_in_until_odor_off():
    tr = _expand()["cycles"][1]
    assert tr["repeat"] == 6
    trials, gaps = _trials(tr)
    (t,) = trials
    assert t["pins"] == ["OFM_A"]
    assert t["odor_s"] == ODOR_S
    assert t["secs"] == TRIAL_S                 # 30 baseline + 30 odor + 30 post
    assert t["light"] == [{"start": LIGHT_ON_S, "end": ODOR_S}]
    # 25 s of light, and it never outlasts the odor.
    (seg,) = t["light"]
    assert seg["end"] - seg["start"] == 25
    assert seg["end"] <= t["odor_s"]


def test_a_minute_between_training_trials():
    """Odor OFF to the next trial's odor ON is 120 s: 30 s post + the 60 s gap
    + the next clip's 30 s baseline (user 2026-12-16: "I want 120s from odor off
    to next trial odor on"). Onset to onset is 150 s, the same timeline."""
    tr = _expand()["cycles"][1]
    _, gaps = _trials(tr)
    assert [g["duration"] for g in gaps] == [TRAIN_GAP_S]
    assert 30 + TRAIN_GAP_S + 30 == 120         # odor off -> next odor on
    assert TRIAL_S + TRAIN_GAP_S == 150         # odor onset -> next odor onset


def test_the_light_is_solid_not_pulsed():
    odor = [s for s in _expand()["cycles"][1]["steps"] if s.get("light_schedule")]
    (step,) = odor
    assert step["light_duty"] == 100.0


def test_a_control_run_gets_the_same_odor_with_no_light():
    tr = _expand(control=True)["cycles"][1]
    trials, _ = _trials(tr)
    (t,) = trials
    assert t["pins"] == ["OFM_A"] and t["odor_s"] == ODOR_S and t["light"] is None


# ── spacing and length ─────────────────────────────────────────────────────


def test_both_rests_are_30_min_odor_off_to_odor_on():
    """The trailing training gap counts toward the rest, so wait_before_testing
    is 60 s shorter than the 10 s protocol's — the spacing, not the number,
    is what stays the same. (A 5 min rest was tried and reverted 2026-12-15.)"""
    pre, tr, _ = _expand()["cycles"]
    post_s = 30          # the post-stimulus period that ends every trial
    baseline_s = 30      # the baseline that opens the next one
    assert post_s + pre["delay_after"] + baseline_s == 1800
    assert tr["delay_after"] == 1680
    assert post_s + TRAIN_GAP_S + tr["delay_after"] + baseline_s == 1800


def test_total_session_length():
    total = 0
    for c in _expand()["cycles"]:
        per = sum(s.get("duration", 0) for s in c["steps"])
        total += per * c["repeat"] + c["delay_after"]
    # 16x70 + 1740 + 6x(90+60) + 1680 + 16x70 + 20
    assert total == 1120 + 1740 + 900 + 1680 + 1120 + 20
    assert total == 6580          # 1 h 49 min 40 s


def test_push_folder_is_its_own_training_cohort():
    from experiment_scheduler import get_push_folder
    cohort = _cfg()["experiment"]["cohort"]
    assert cohort != yaml.safe_load(TEN_S_PATH.read_text())["experiment"]["cohort"]
    path = get_push_folder("OFM_A", "Training", "u@h:/base", starvation_hours=24,
                           odor_vial_conc="1", sensitivity=True, cohort=cohort)
    assert path.rstrip("/").endswith(f"/IAA-{cohort}-Training-24-1")


def test_the_10s_protocol_is_untouched():
    tr = _expand(TEN_S_PATH)["cycles"][1]
    trials, gaps = _trials(tr)
    (t,) = trials
    assert gaps == [] and t["odor_s"] == 10 and t["light"] == [{"start": 4, "end": 10}]
    assert t["secs"] == 70                       # 30 + 10 + 30
