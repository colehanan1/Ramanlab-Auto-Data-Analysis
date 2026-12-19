#!/usr/bin/env python3
"""The trained odor can run fewer times in the pre-test than in the post-test.

Asked for and then reverted on 2026-12-16 ("i want only 1x repeat in pre test
not two for the trained odor" / "for testing make there 2", then "just make it
the same as what we did earlier today batch 2 group"), so NO shipped config
carries these keys — the tests drive them directly. Kept because the capability
is wanted again the moment a pre-test should expose the CS+ less than testing.

Two keys, both default to today's behaviour so every other protocol is
untouched:

  experiment.pretest_trained_repeats  - how many of the pre-test's shuffled
      rounds carry the trained odor (default: all of them). The trained odor is
      kept in the FIRST n rounds and dropped from the rest, so with
      panel_trained_first the pre-test still opens on it.
  experiment.posttest_trained_repeats - how many trained-odor trials the
      post-test holds (default: however many it drew). Extra trials are
      APPENDED after the last test trial, so every other stimulus keeps the
      pre-test position it replayed (user picked "append as the last test
      trial" over inserting into round 2).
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
HEX = "OFM_H"
PAR = "OFM_P"
FULL = PICODE / "config_v2_H_prepost10train.yaml"
IAA_10S = PICODE / "config_v2_A_prepost10s.yaml"
IAA_30S = PICODE / "config_v2_A_prepost30train.yaml"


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


def _pins(cycle):
    """The odor pin of every recorded trial of a cycle, in order."""
    out, cur = [], None
    for s in cycle["steps"]:
        name = s.get("name", "")
        if name == "Start Recording":
            cur = []
        elif name == "Stop Recording":
            if cur:
                out.append(cur[0])
            cur = None
        elif cur is not None:
            cur += [a["pin"] for a in s.get("actions", []) if a.get("device") == "ofm"]
    return out


def _panels(cfg, seed=0):
    random.seed(seed)
    cycles = expand_config(cfg)["cycles"]
    by_num = {c["cycle"]: c for c in cycles}
    return _pins(by_num[5]), _pins(by_num[7])


# ── defaults: nothing changes without the keys ────────────────────────────

def _no_keys(**over):
    """The shipped configs carry neither key; this is belt and braces, so the
    default tests keep their meaning if one ever gains them."""
    keys = {"pretest_trained_repeats": None, "posttest_trained_repeats": None}
    keys.update(over)
    return _cfg(FULL, **keys)


@pytest.mark.parametrize("seed", range(6))
def test_without_the_keys_the_panels_are_todays(seed):
    pre, post = _panels(_no_keys(), seed=seed)
    assert len(pre) == 16 and pre.count(HEX) == 2
    # the light probe is the last "trial" of cycle 7 and carries no odor
    assert post[:16] == pre
    assert Counter(pre) == Counter({v: 2 for v in VIALS} | {PAR: 2})


# ── 1 x hexanol in the pre-test, 2 x in the post-test ─────────────────────

@pytest.mark.parametrize("seed", range(8))
def test_pretest_drops_the_trained_odor_from_round_two(seed):
    pre, _ = _panels(_cfg(FULL, pretest_trained_repeats=1), seed=seed)
    assert len(pre) == 15
    assert pre.count(HEX) == 1
    assert pre[0] == HEX, "panel_trained_first still opens the panel on hexanol"
    # every other stimulus still runs twice
    rest = Counter(pre)
    del rest[HEX]
    assert rest == Counter({v: 2 for v in VIALS if v != HEX} | {PAR: 2})


@pytest.mark.parametrize("seed", range(8))
def test_posttest_replays_the_pretest_then_appends_the_second_trained_trial(seed):
    cfg = _cfg(FULL, pretest_trained_repeats=1, posttest_trained_repeats=2)
    pre, post = _panels(cfg, seed=seed)
    assert len(pre) == 15
    assert len(post) == 16
    assert post[:15] == pre, "trials 1-15 keep their pre-test position"
    assert post[15] == HEX, "the extra trained trial is the LAST test trial"
    assert post.count(HEX) == 2


def test_the_appended_trial_is_a_normal_odor_trial():
    """Same clip and odor length as the rest of the post-test, no light."""
    cfg = _cfg(FULL, pretest_trained_repeats=1, posttest_trained_repeats=2)
    random.seed(3)
    cycles = {c["cycle"]: c for c in expand_config(cfg)["cycles"]}
    trials, cur = [], None
    for s in cycles[7]["steps"]:
        if s.get("name") == "Start Recording":
            cur = {"secs": 0, "odor": 0, "light": None}
        elif s.get("name") == "Stop Recording":
            trials.append(cur)
            cur = None
        elif cur is not None:
            cur["secs"] += s.get("duration", 0)
            if [a for a in s.get("actions", []) if a.get("device") == "ofm"]:
                cur["odor"] = s["duration"]
            if s.get("light_schedule"):
                cur["light"] = s["light_schedule"]
    odor_trials = [t for t in trials if t["odor"]]
    assert len(odor_trials) == 16
    assert odor_trials[-1] == odor_trials[-2] == {"secs": 70, "odor": 10, "light": None}


# ── validation ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "1"])
def test_pretest_trained_repeats_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="pretest_trained_repeats"):
        expand_config(_cfg(FULL, pretest_trained_repeats=bad))


def test_pretest_trained_repeats_cannot_exceed_the_round_count():
    with pytest.raises(ValueError, match="pretest_trained_repeats"):
        expand_config(_cfg(FULL, pretest_trained_repeats=3))


@pytest.mark.parametrize("bad", [0, -1, True, "2"])
def test_posttest_trained_repeats_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="posttest_trained_repeats"):
        expand_config(_cfg(FULL, posttest_trained_repeats=bad))


def test_posttest_trained_repeats_never_removes_a_drawn_trial():
    """Asking for fewer than the panel already holds would drop a recorded
    stimulus silently; refuse instead."""
    cfg = _no_keys(posttest_trained_repeats=1)     # the replayed panel holds 2
    with pytest.raises(ValueError, match="posttest_trained_repeats"):
        expand_config(cfg)


def test_posttest_trained_repeats_tops_up_an_explicit_replay():
    """A split session replays a recorded pre-test; the extra trial still lands
    at the end."""
    cfg = _cfg(FULL, posttest_odors=["H", "A", "C", "P"], posttest_trained_repeats=2)
    _, post = _panels(cfg, seed=1)
    assert post[:4] == [HEX, "OFM_A", "OFM_C", PAR]
    assert post[4] == HEX and len(post) == 5


# ── the IAA protocols keep both presentations in both panels ──────────────

@pytest.mark.parametrize("path", [IAA_10S, IAA_30S, FULL])
def test_no_shipped_protocol_carries_the_keys(path):
    if not path.exists():
        pytest.skip(f"{path.name} not on disk")
    cfg = yaml.safe_load(path.read_text())
    assert "pretest_trained_repeats" not in cfg["experiment"]
    assert "posttest_trained_repeats" not in cfg["experiment"]
    pre, post = _panels(cfg, seed=0)
    assert len(pre) == 16 and post[:16] == pre
    assert pre.count("OFM_A") == 2
