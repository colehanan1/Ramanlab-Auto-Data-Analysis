#!/usr/bin/env python3
"""The 1-rep pre-test / 2-rep post-test protocol (user 2026-12-18).

  "only 1 pre rep so all odors 1x the trained odor 1st ... wait 30 minutes
   between pre test and training, training the odor is 10s light 5s on halfway
   through odor off, 60s between trials, then we wait 9 minutes between
   training and testing, in testing each odor 2x with trained odor first then
   light only trial ... lets make 3-octanol and benz configs"

  config_v2_O_pre1post2.yaml   3-octanol (valve O)
  config_v2_B_pre1post2.yaml   benzaldehyde (valve B)

Both differ from config_v2_H_prepost10train.yaml in three ways: the pre-test
runs ONE round instead of two, the post-test keeps its two rounds through the
new experiment.posttest_repeats key, and the rest before testing is 9 min
instead of 10.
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
CONFIGS = {
    "3oct": (PICODE / "config_v2_O_pre1post2.yaml", "OFM_O"),
    "benz": (PICODE / "config_v2_B_pre1post2.yaml", "OFM_B"),
}
ALL = pytest.mark.parametrize("odor", sorted(CONFIGS))


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _cfg(path, **overrides):
    cfg = yaml.safe_load(Path(path).read_text())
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


def _panels(cfg):
    """(pre-test pins, post-test pins) of one expansion."""
    cycles = expand_config(cfg)["cycles"]
    return _pins(cycles[0]), _pins(cycles[2])


# ── the shape of the session ────────────────────────────────────────────────
@ALL
def test_session_is_pretest_training_posttest(odor):
    path, _ = CONFIGS[odor]
    assert [c["cycle"] for c in expand_config(_cfg(path))["cycles"]] == [5, 6, 7]


@ALL
def test_the_right_odor_is_trained(odor):
    path, pin = CONFIGS[odor]
    tr = expand_config(_cfg(path))["cycles"][1]
    assert {t["pins"][0] for t in _trials(tr)[0]} == {pin}


# ── the panels: 1 round before, 2 rounds after ──────────────────────────────
@ALL
def test_pretest_is_one_round_of_eight_opening_on_the_trained_odor(odor):
    path, pin = CONFIGS[odor]
    for seed in range(8):
        random.seed(seed)
        pre, _ = _panels(_cfg(path))
        assert len(pre) == 8                       # 7 vials + the paraffin click
        assert Counter(pre) == Counter(VIALS + [ec._PARAFFIN_PIN])
        assert pre[0] == pin                       # trained odor first


@ALL
def test_posttest_is_two_rounds_of_eight_opening_on_the_trained_odor(odor):
    path, pin = CONFIGS[odor]
    for seed in range(8):
        random.seed(seed)
        _, post = _panels(_cfg(path))
        assert len(post) == 16                     # each stimulus twice
        assert Counter(post) == Counter((VIALS + [ec._PARAFFIN_PIN]) * 2)
        assert post[0] == pin


@ALL
def test_the_posttest_replays_the_pretest_then_shuffles_again(odor):
    """Round 1 of the post-test is the pre-test stimulus for stimulus, so the
    trained odor is tested first; round 2 is a fresh draw, as the pre/post
    protocols' second rounds always are."""
    path, _ = CONFIGS[odor]
    random.seed(0)
    pre, post = _panels(_cfg(path))
    assert post[:8] == pre
    assert Counter(post[8:]) == Counter(VIALS + [ec._PARAFFIN_PIN])


@ALL
def test_no_stimulus_runs_twice_in_a_row_across_the_round_edge(odor):
    path, _ = CONFIGS[odor]
    for seed in range(25):
        random.seed(seed)
        _, post = _panels(_cfg(path))
        assert post[7] != post[8], seed


# ── training ────────────────────────────────────────────────────────────────
@ALL
def test_training_is_six_trials_of_10s_odor_with_5s_of_light(odor):
    path, pin = CONFIGS[odor]
    tr = expand_config(_cfg(path))["cycles"][1]
    assert tr["repeat"] == 6
    (t,) = _trials(tr)[0]
    assert t["pins"] == [pin]
    assert t["odor_s"] == 10
    assert t["secs"] == 70                         # 30 + 10 odor + 30
    assert t["light"] == [{"start": 5, "end": 10}]
    (seg,) = t["light"]
    assert seg["start"] == t["odor_s"] / 2         # on halfway through the odor
    assert seg["end"] == t["odor_s"]               # off when the odor goes off


@ALL
def test_the_training_light_is_solid(odor):
    path, _ = CONFIGS[odor]
    lit = [s for s in expand_config(_cfg(path))["cycles"][1]["steps"]
           if s.get("light_schedule")]
    (step,) = lit
    assert step["light_duty"] == 100.0


@ALL
def test_a_control_run_is_the_same_odor_unlit(odor):
    path, pin = CONFIGS[odor]
    tr = expand_config(_cfg(path), control=True)["cycles"][1]
    (t,) = _trials(tr)[0]
    assert t["pins"] == [pin] and t["odor_s"] == 10 and t["light"] is None


# ── the three rests the user specified ──────────────────────────────────────
@ALL
def test_thirty_minutes_from_the_pretest_to_training(odor):
    path, _ = CONFIGS[odor]
    pre = expand_config(_cfg(path))["cycles"][0]
    assert pre["delay_after"] == 1740
    assert 30 + pre["delay_after"] + 30 == 1800    # odor off -> odor on


@ALL
def test_sixty_second_gap_between_training_trials(odor):
    """The user kept the hexanol protocol's spacing (2026-12-18): a 60 s dark
    gap, which is 120 s from each training odor OFF to the next odor ON."""
    path, _ = CONFIGS[odor]
    _, gaps = _trials(expand_config(_cfg(path))["cycles"][1])
    assert [g["duration"] for g in gaps] == [60]
    assert 30 + 60 + 30 == 120


@ALL
def test_nine_minutes_from_training_to_testing(odor):
    path, _ = CONFIGS[odor]
    tr = expand_config(_cfg(path))["cycles"][1]
    assert tr["delay_after"] == 420
    assert 30 + 60 + tr["delay_after"] + 30 == 540      # 9 min odor off -> on


# ── the light-only probe ────────────────────────────────────────────────────
@ALL
def test_light_only_probe_is_the_last_trial_of_the_posttest(odor):
    path, _ = CONFIGS[odor]
    post = expand_config(_cfg(path))["cycles"][2]
    trials, _ = _trials(post)
    assert len(trials) == 17                       # 16 odor trials + the probe
    probe = trials[-1]
    assert probe["pins"] == []                     # no odor at all
    assert probe["secs"] == 20                     # 5 s + 10 s light + 5 s
    assert probe["light"] is not None


# ── the new key, on its own ─────────────────────────────────────────────────
def test_posttest_repeats_absent_leaves_the_panel_as_it_was():
    """Regression guard: every config without the key keeps its old post-test."""
    path, _ = CONFIGS["3oct"]
    random.seed(3)
    with_key = _panels(_cfg(path))[1]
    random.seed(3)
    without = _panels(_cfg(path, posttest_repeats=None))[1]
    assert len(without) == 8 and with_key[:8] == without


@pytest.mark.parametrize("bad", [0, -1, "2", 2.0, True, None])
def test_posttest_repeats_rejects_anything_but_a_positive_int(bad):
    path, _ = CONFIGS["3oct"]
    if bad is None:
        pytest.skip("None means 'key absent', covered above")
    with pytest.raises(ValueError, match="posttest_repeats"):
        expand_config(_cfg(path, posttest_repeats=bad))


def test_posttest_repeats_three_gives_three_rounds():
    path, _ = CONFIGS["3oct"]
    random.seed(1)
    _, post = _panels(_cfg(path, posttest_repeats=3))
    assert len(post) == 24
    assert Counter(post) == Counter((VIALS + [ec._PARAFFIN_PIN]) * 3)


# ── the launchers ───────────────────────────────────────────────────────────
def _load_mod(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, PICODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LAUNCHERS = {"3oct": ("oct_pre1post2", "config_v2_O_pre1post2.yaml", "3Oct"),
             "benz": ("benz_pre1post2", "config_v2_B_pre1post2.yaml", "Benz")}


@ALL
def test_each_launcher_points_at_its_own_config(odor):
    slug, cfg, _ = LAUNCHERS[odor]
    mod = _load_mod(f"{slug}_next")
    assert mod.CONFIG == cfg
    assert (PICODE / mod.CONFIG).exists()


@ALL
def test_each_launcher_keeps_its_own_history_and_tag(odor):
    """A shared history file would make two protocols fight over batch numbers."""
    slug, _, _ = LAUNCHERS[odor]
    mod = _load_mod(f"{slug}_next")
    assert mod.DEFAULT_HISTORY.name == f"{slug}_history.txt"
    assert mod.TAG == slug.replace("_", "-")


def test_the_two_launchers_share_nothing():
    a = _load_mod("oct_pre1post2_next")
    b = _load_mod("benz_pre1post2_next")
    assert a.CONFIG != b.CONFIG
    assert a.DEFAULT_HISTORY != b.DEFAULT_HISTORY
    assert a.TAG != b.TAG


def test_neither_launcher_collides_with_the_hexanol_protocol():
    hx = _load_mod("hex_prepost10_next")
    for slug, _, _ in LAUNCHERS.values():
        mod = _load_mod(f"{slug}_next")
        assert mod.DEFAULT_HISTORY != hx.DEFAULT_HISTORY
        assert mod.CONFIG != hx.CONFIG


@ALL
def test_the_shell_wrapper_drives_its_own_launcher(odor):
    slug, cfg, _ = LAUNCHERS[odor]
    sh = (PICODE / f"run_{slug}.sh").read_text()
    assert f"{slug}_next.py" in sh
    assert f"{slug}_history.txt" in sh
    assert cfg in sh
    assert "hex_prepost10" not in sh          # no leftover from the template
    assert "--delete" not in sh               # never on a rig push
