#!/usr/bin/env python3
"""experiment.panel_trained_first: the testing panel opens with the trained
valve, every other slot still shuffled (user 2026-12-15, "lets make the trained
odor always the first one presented in testing").

The key is about POSITION 1 of the panel only. Inside a pre-test round every
stimulus appears at most once, so moving the trained valve to the front is a
swap that cannot create a back-to-back repeat; the second presentation of the
trained odor stays wherever the shuffle put it.

With posttest_same_order the post-test copies the pre-test, so pinning the
pre-test's first slot pins the post-test's too and keeps every odor in the same
position before and after training - the comparison the protocol exists for.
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
CFG_PATH = PICODE / "config_v2_A_prepost30train.yaml"


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _cfg(**overrides):
    cfg = yaml.safe_load(CFG_PATH.read_text())
    for key, value in overrides.items():
        if value is None:
            cfg["experiment"].pop(key, None)
        else:
            cfg["experiment"][key] = value
    return cfg


def _pins(cycle):
    """The valve each recording in this cycle opens, in order."""
    out = []
    for s in cycle["steps"]:
        out += [a["pin"] for a in s.get("actions", []) if a.get("device") == "ofm"]
    return out


# ── the key does what it says ──────────────────────────────────────────────


def test_trained_odor_opens_the_panel_on_every_seed():
    cfg = _cfg()
    for seed in range(40):
        random.seed(seed)
        pre, _, post = expand_config(cfg)["cycles"]
        assert _pins(pre)[0] == "OFM_A"
        assert _pins(post)[0] == "OFM_A"


def test_without_the_key_the_first_slot_is_not_pinned():
    """Proof the test above measures the key and not the shuffle."""
    cfg = _cfg(panel_trained_first=None)
    firsts = set()
    for seed in range(40):
        random.seed(seed)
        firsts.add(_pins(expand_config(cfg)["cycles"][0])[0])
    assert len(firsts) > 1
    assert firsts <= set(VIALS) | {"OFM_P"}


def test_only_the_first_slot_is_pinned():
    """Slots 2-16 still vary seed to seed, and the trained odor's SECOND
    presentation is not forced anywhere."""
    cfg = _cfg()
    tails, second_a = set(), set()
    for seed in range(40):
        random.seed(seed)
        pins = _pins(expand_config(cfg)["cycles"][0])
        tails.add(tuple(pins[1:]))
        second_a.add(pins[1:].index("OFM_A") + 1)
    assert len(tails) > 1
    assert len(second_a) > 1


def test_the_second_block_is_a_free_shuffle():
    """User 2026-12-15: slot 1 of the panel is pinned, the SECOND round of 8
    stays random — including where the trained odor falls in it."""
    cfg = _cfg()
    openers, a_slot = set(), set()
    for seed in range(40):
        random.seed(seed)
        second = _pins(expand_config(cfg)["cycles"][0])[8:]
        openers.add(second[0])
        a_slot.add(second.index("OFM_A"))
    assert len(openers) > 1                       # round 2 opens on anything
    assert len(a_slot) > 1                        # IAA lands anywhere in it
    assert max(a_slot) > 0                        # not pinned to the front


def test_the_pretest_and_posttest_open_on_the_same_odor():
    """The point of pinning the PRE-test's first slot: posttest_same_order
    copies it, so every odor keeps its position across training."""
    cfg = _cfg()
    for seed in range(20):
        random.seed(seed)
        pre, _, post = expand_config(cfg)["cycles"]
        assert _pins(pre) == _pins(post)
        assert _pins(pre)[0] == "OFM_A"


def test_the_panel_still_holds_every_stimulus_twice_in_two_rounds():
    """Front-loading must not drop, duplicate or re-round anything."""
    cfg = _cfg()
    for seed in range(40):
        random.seed(seed)
        pins = _pins(expand_config(cfg)["cycles"][0])
        assert len(pins) == 16
        assert Counter(pins) == Counter({p: 2 for p in VIALS + ["OFM_P"]})
        assert sorted(pins[:8]) == sorted(VIALS + ["OFM_P"])
        assert sorted(pins[8:]) == sorted(VIALS + ["OFM_P"])
        assert all(a != b for a, b in zip(pins, pins[1:])), pins


def test_a_freshly_drawn_post_panel_is_front_loaded_too():
    """posttest_same_order off: the post-test draws its own order and that
    order must open with the trained odor as well."""
    cfg = _cfg(posttest_same_order=None)
    for seed in range(20):
        random.seed(seed)
        pre, _, post = expand_config(cfg)["cycles"]
        post_pins = _pins(post)
        assert post_pins[0] == "OFM_A"
        assert post_pins != _pins(pre)[:len(post_pins)] or len(post_pins) < 16


def test_paraffin_bookends_and_the_key_cannot_both_own_slot_1():
    cfg = _cfg(paraffin_bookends=True, pretest_paraffin=None)
    with pytest.raises(ValueError, match="first"):
        expand_config(cfg)


def test_the_key_needs_the_trained_valve_in_the_panel():
    """other_odors_random drops the trained compound, so there is nothing to
    front-load - say so instead of silently leaving the panel alone."""
    cfg = _cfg(pretest_sequence="other_odors_random", pretest_paraffin=None,
               pretest_repeats=1)
    with pytest.raises(ValueError, match="panel_trained_first"):
        expand_config(cfg)


def test_the_10s_protocol_keeps_its_free_first_slot():
    """The sister config was not changed; only the 30 s training protocol
    front-loads (user asked for it on the new experiment)."""
    ten = yaml.safe_load((PICODE / "config_v2_A_prepost10s.yaml").read_text())
    assert "panel_trained_first" not in ten["experiment"]
    firsts = set()
    for seed in range(40):
        random.seed(seed)
        firsts.add(_pins(expand_config(ten)["cycles"][0])[0])
    assert len(firsts) > 1


# ── the config half ────────────────────────────────────────────────────────


def test_config_declares_the_key():
    assert yaml.safe_load(CFG_PATH.read_text())["experiment"]["panel_trained_first"] is True
