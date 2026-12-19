#!/usr/bin/env python3
"""config_v2_A_prepost10s.yaml: IAA pre-test / training / post-test, 10 s odors,
TRAINING only (user 2026-12-14).

  pre-test  - 7 vials + the paraffin click, each twice (two shuffled rounds of 8),
              70 s clip (30 s + 10 s odor + 30 s), back to back (odor every 70 s)
  rest      - 29 min idle (= 30 min odor-off -> odor-on)
  training  - 6 x IAA, 10 s odor, light SOLID t=4 -> t=10, back to back
  rest      - 29 min idle
  post-test - the pre-test's exact order, back to back
  probe     - straight after the last test: 5 s + 10 s solid light + 5 s,
              tagged testing_17_LightOnly (inside cycle 7)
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
CFG_PATH = PICODE / "config_v2_A_prepost10s.yaml"


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _cfg():
    return yaml.safe_load(CFG_PATH.read_text())


def _trials(cycle):
    """[(odor pins, recording seconds, light schedule or None)] per recording,
    plus the list of idle gap steps between recordings."""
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


def _expand(control=False):
    return expand_config(_cfg(), control=control)


def test_three_cycles_no_separate_light_cycle():
    cycles = _expand()["cycles"]
    assert [c["cycle"] for c in cycles] == [5, 6, 7]


def test_pretest_each_stimulus_twice_in_two_rounds():
    pre = _expand()["cycles"][0]
    trials, gaps = _trials(pre)
    assert gaps == []                       # back to back
    odors = [t["pins"][0] for t in trials]
    assert len(odors) == 16
    assert Counter(odors) == Counter({p: 2 for p in VIALS + ["OFM_P"]})
    # each round of 8 holds every stimulus once; no odor twice in a row
    assert sorted(odors[:8]) == sorted(VIALS + ["OFM_P"])
    assert sorted(odors[8:]) == sorted(VIALS + ["OFM_P"])
    assert all(a != b for a, b in zip(odors, odors[1:]))
    for t in trials:
        assert t["secs"] == 70 and t["odor_s"] == 10 and t["light"] is None
    assert pre["delay_after"] == 1740       # 29 min idle


def test_training_iaa_10s_light_4_to_10_back_to_back():
    tr = _expand()["cycles"][1]
    assert tr["repeat"] == 6
    trials, gaps = _trials(tr)
    assert gaps == []
    (t,) = trials
    assert t["pins"] == ["OFM_A"] and t["odor_s"] == 10 and t["secs"] == 70
    assert t["light"] == [{"start": 4, "end": 10}]
    assert tr["delay_after"] == 1740


def test_posttest_repeats_pretest_order_then_light_probe():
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


def test_total_session_length():
    cycles = _expand()["cycles"]
    total = 0
    for c in cycles:
        per = sum(s.get("duration", 0) for s in c["steps"])
        total += per * c["repeat"] + c["delay_after"]
    # 16x70 + 1740 + 6x70 + 1740 + 16x70 + 20 = 6160 s
    assert total == 6160


def test_push_folder_is_its_own_training_cohort():
    from experiment_scheduler import get_push_folder
    cohort = _cfg()["experiment"]["cohort"]
    path = get_push_folder("OFM_A", "Training", "u@h:/base", starvation_hours=24,
                           odor_vial_conc="1", sensitivity=True, cohort=cohort)
    assert path.rstrip("/").endswith(f"/IAA-{cohort}-Training-24-1")


def test_old_pretest_configs_unchanged():
    """The new keys default off: the 5 s IAA pre-test keeps cycles 5-8,
    one round of 8 (paraffin bookend + 7 vials), a fresh post-test shuffle."""
    cfg = yaml.safe_load((PICODE / "config_v2_A_pretest.yaml").read_text())
    cycles = expand_config(cfg, control=True)["cycles"]
    assert [c["cycle"] for c in cycles] == [5, 6, 7, 8]
    pre, _ = _trials(cycles[0])
    assert len(pre) == 8 and pre[0]["pins"] == ["OFM_P"]
