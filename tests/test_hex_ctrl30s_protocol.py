#!/usr/bin/env python3
"""The 30 s hexanol CONTROL protocol with a fast schedule (user 2026-12-21).

  "run an exp wait 5400 seconds from now, then do hex 0.1 control 30s pre odor
   post so 90s trial no light / 60 second iti so 120 seconds from odor off to
   next on than wait 10 minutes and do testing where hex is first the all other
   odors random plus paraffin oil then another hexanol then light only"
  "for testing 0 seconds between trials"
  "testing odor length should be 10s"

  config_v2_H_ctrl30sP.yaml   hexanol 0.1 (valve H), control arm only

Shape: no pre-test (so expand_config's non-pre-test branch), 30 s TRAINING odor
and 10 s TESTING odor, 60 s training gap, 480 s rest, a back-to-back 9-trial
post-test with the paraffin click shuffled into the middle, then the light-only
probe.

Two things this pins that the pre-test configs do not:
  * the non-pre-test branch must honour experiment.testing_inter_trial_baseline
    (it hardcoded the 240 s default until 2026-12-21, so "0 s between trials"
    silently ran 240 s apart);
  * the cohort folder must stay separate from 3Oct-Odor30sP, whose ITI, rest
    and testing gap all differ.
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

CONFIG = PICODE / "config_v2_H_ctrl30sP.yaml"
VIALS = ["OFM_A", "OFM_B", "OFM_C", "OFM_E", "OFM_H", "OFM_L", "OFM_O"]
TRAINED = "OFM_H"
PARAFFIN = "OFM_P"


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _cfg(**overrides):
    cfg = yaml.safe_load(CONFIG.read_text())
    for k, v in overrides.items():
        if v is None:
            cfg["experiment"].pop(k, None)
        else:
            cfg["experiment"][k] = v
    return cfg


def _trials(cycle):
    """(trials, gaps) for one cycle; a trial is one Start..Stop recording."""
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


def _expand(control=True, **overrides):
    return expand_config(_cfg(**overrides), control=control)


# ── the config file itself ────────────────────────────────────────────

def test_the_config_exists_and_is_v2_hexanol():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["format"] == "v2"
    assert cfg["experiment"]["trained_odor"] == TRAINED
    # Refuse to run if ~/odor_pins.txt says the H valve holds something else.
    assert cfg["experiment"]["expect_trained_odor"] == "Hex"


def test_it_is_not_a_pretest_protocol():
    """The user asked for training straight away, no naive panel."""
    assert not yaml.safe_load(CONFIG.read_text())["experiment"].get("pretest", False)


def test_the_cohort_is_its_own_folder_segment():
    from experiment_scheduler import get_push_folder
    cohort = yaml.safe_load(CONFIG.read_text())["experiment"]["cohort"]
    assert cohort.isalnum(), "cohort must be one alphanumeric folder segment"
    folder = get_push_folder(TRAINED, "Control", "base", starvation_hours=24,
                             odor_vial_conc="0.1", cohort=cohort)
    assert "Hex-Train30sTest10sFastP-Control-24-0.1" in folder


def test_the_cohort_does_not_pool_with_the_3oct_30s_paraffin_protocol():
    """Same 30 s training trial, but a 10 s testing odor, a 60 s ITI, a 10 min
    rest and a 0 s testing gap where 3Oct-Odor30sP has 30 s / 240 / 24 min / 240.
    Pooling them would average two different schedules."""
    mine = yaml.safe_load(CONFIG.read_text())["experiment"]
    theirs = yaml.safe_load((PICODE / "config_v2_O_P.yaml").read_text())["experiment"]
    assert mine["cohort"] != theirs["cohort"]
    assert mine["inter_trial_baseline"] != theirs.get("inter_trial_baseline", 240)
    assert mine["odor_duration"] != theirs.get("odor_duration", 30)


# ── training ──────────────────────────────────────────────────────────

def test_training_is_six_ninety_second_hexanol_trials():
    cycles = _expand()["cycles"]
    train = cycles[0]
    assert train["repeat"] == 6
    trials, gaps = _trials(train)
    assert len(trials) == 1, "the training cycle is one trial repeated 6 times"
    t = trials[0]
    assert t["pins"] == [TRAINED]
    assert t["odor_s"] == 30
    assert t["secs"] == 90, "30 s baseline + 30 s odor + 30 s post"
    assert [g["duration"] for g in gaps] == [60]


def test_control_training_carries_no_light():
    trials, _ = _trials(_expand(control=True)["cycles"][0])
    assert trials[0]["light"] is None


def test_the_training_arm_would_still_light_if_asked():
    """The config is launched --control, but the light block is the stock one:
    a mistaken --training must be visibly different, not silently identical."""
    trials, _ = _trials(_expand(control=False)["cycles"][0])
    assert trials[0]["light"] is not None


def test_odor_off_to_next_odor_on_is_120_seconds():
    train = _expand()["cycles"][0]
    trials, gaps = _trials(train)
    post = trials[0]["secs"] - 30 - trials[0]["odor_s"]   # post-stimulus period
    assert post + gaps[0]["duration"] + 30 == 120


# ── the rest before testing ───────────────────────────────────────────

def test_ten_minutes_from_the_last_training_odor_to_the_first_test_odor():
    """30 s training post + the 60 s gap (emitted after the LAST trial too)
    + wait_before_testing + the post-test's 30 s baseline."""
    cycles = _expand()["cycles"]
    trials, gaps = _trials(cycles[0])
    post = trials[0]["secs"] - 30 - trials[0]["odor_s"]
    rest = post + gaps[0]["duration"] + cycles[0]["delay_after"] + 30
    assert rest == 600, f"wanted 10 min odor-off -> odor-on, got {rest} s"


# ── testing ───────────────────────────────────────────────────────────

def test_the_post_test_is_hexanol_then_the_rest_shuffled_then_hexanol():
    random.seed(7)
    trials, _ = _trials(_expand()["cycles"][1])
    odor = [t for t in trials if t["pins"]]
    assert len(odor) == 9, "7 vials + the paraffin click + the trained repeat"
    assert odor[0]["pins"] == [TRAINED]
    assert odor[-1]["pins"] == [TRAINED]
    middle = [t["pins"][0] for t in odor[1:-1]]
    assert sorted(middle) == sorted([p for p in VIALS if p != TRAINED] + [PARAFFIN])


def test_every_test_trial_is_ten_seconds_of_odor_without_light():
    """The user shortened the TESTING odor to 10 s on 2026-12-21; baseline and
    post-stimulus stay 30 s, so the clip is 70 s."""
    trials, _ = _trials(_expand()["cycles"][1])
    for t in [x for x in trials if x["pins"]]:
        assert t["odor_s"] == 10
        assert t["secs"] == 70
        assert t["light"] is None


def test_the_training_odor_stays_thirty_seconds():
    """experiment.odor_duration and experiment.training_odor_duration are read
    in different places: shortening the test must not shorten training."""
    trials, _ = _trials(_expand()["cycles"][0])
    assert trials[0]["odor_s"] == 30
    assert trials[0]["secs"] == 90


def test_test_trials_run_back_to_back():
    """experiment.testing_inter_trial_baseline: 0 — the user asked for
    0 seconds between testing trials. The non-pre-test branch ignored this
    key until 2026-12-21 and ran them 240 s apart."""
    _, gaps = _trials(_expand()["cycles"][1])
    assert [g["duration"] for g in gaps] == [], \
        f"expected no inter-trial gaps, got {[g['duration'] for g in gaps]}"


def test_a_non_zero_testing_gap_is_still_honoured():
    """The fix must read the key, not hardcode 0: an unset key keeps 240 s."""
    _, gaps = _trials(_expand(testing_inter_trial_baseline=None)["cycles"][1])
    assert [g["duration"] for g in gaps] == [240] * 8


def test_the_light_only_probe_is_the_last_trial_of_the_testing_cycle():
    cycles = _expand()["cycles"]
    assert len(cycles) == 2, "the probe rides inside cycle 2, not a cycle 3 " \
                             "that the rigs would tag testing_9"
    trials, _ = _trials(cycles[1])
    probe = trials[-1]
    assert probe["label"] == "LightOnly"
    assert probe["pins"] == []
    assert probe["light"] is not None
    assert probe["secs"] == 85, "30 s + 25 s solid light + 30 s"


def test_the_whole_session_is_about_35_minutes():
    cycles = _expand()["cycles"]
    train_trials, train_gaps = _trials(cycles[0])
    train = cycles[0]["repeat"] * (train_trials[0]["secs"]
                                  + sum(g["duration"] for g in train_gaps))
    test_trials, test_gaps = _trials(cycles[1])
    test = sum(t["secs"] for t in test_trials) + sum(g["duration"] for g in test_gaps)
    total = train + cycles[0]["delay_after"] + test
    assert total == 900 + 480 + 715, total
    assert total == 2095, f"{total} s = {total / 60:.1f} min"


# ── launcher ──────────────────────────────────────────────────────────

def test_the_launcher_carries_the_arm_it_is_given():
    """Control-only until 2026-12-21; see test_hex_fast_training_arm.py.

    The arm is now an argument, so this only pins that it reaches the rig
    script and that the config travels with it.
    """
    import hex_ctrl30_next as L
    argv = L.build_argv("combinedv2_1_pi1.py", "control", [])
    assert "--control" in argv and "--training" not in argv
    assert argv[argv.index("--config") + 1] == CONFIG.name


def test_the_launcher_pushes_through_the_hub():
    import hex_ctrl30_next as L
    argv = L.build_argv("combinedv2_1_pi1.py", "control", [])
    assert argv[argv.index("--push-mode") + 1] == "hub"
