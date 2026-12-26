"""The hexanol fast protocol runs a TRAINING arm as well as a control one.

config_v2_H_ctrl30sP.yaml was written control-only on 2026-12-21 because the
user asked for a control. Its light block was always the stock one, so the
trained arm needs no second config -- only a launcher that can reach it
(user 2026-12-21: "start 1 train 1 control behavior and fly3").

The two arms must differ in exactly one thing: 25 s of SOLID light inside the
30 s training odor. Everything else -- the 6 x 90 s training trials, the 120 s
odor-off -> odor-on spacing, the 10 min rest, the back-to-back 10 s post-test
panel and the light probe -- is identical, so the arms stay comparable.
"""
import random
import sys
from pathlib import Path

import pytest

PICODE = str(Path(__file__).resolve().parent.parent / "PiCode")
if PICODE not in sys.path:
    sys.path.insert(0, PICODE)

import expand_config as ec  # noqa: E402
from expand_config import expand_config  # noqa: E402
import yaml  # noqa: E402

CONFIG = Path(PICODE) / "config_v2_H_ctrl30sP.yaml"
VIALS = ["OFM_A", "OFM_B", "OFM_C", "OFM_E", "OFM_H", "OFM_L", "OFM_O"]


@pytest.fixture(autouse=True)
def _default_pins():
    saved = list(ec._ALL_ODOR_PINS)
    ec._ALL_ODOR_PINS[:] = VIALS
    yield
    ec._ALL_ODOR_PINS[:] = saved


def _trials(cycle):
    """(trials, gaps) for one cycle; a trial is one Start..Stop recording."""
    out, gaps, cur = [], [], None
    for s in cycle["steps"]:
        name = s.get("name", "")
        if name == "Start Recording":
            cur = {"pins": [], "secs": 0, "odor_s": 0, "light": None,
                   "light_duty": None}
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
                cur["light_duty"] = s.get("light_duty")
        elif s.get("duration"):
            gaps.append(s)
    return out, gaps


def _expand(control):
    random.seed(0)
    return expand_config(yaml.safe_load(CONFIG.read_text()), control=control)


# ── the one difference ────────────────────────────────────────────────

def test_the_training_arm_lights_every_conditioning_trial():
    trials, _ = _trials(_expand(control=False)["cycles"][0])
    lit = [t for t in trials if t["pins"]]
    assert lit, "no conditioning trial found"
    for t in lit:
        assert t["light"] is not None, "a training trial ran unlit"


def test_the_training_light_is_solid_for_25_s_inside_the_30_s_odor():
    """SOLID t=5->30 at 100 % duty: the same light 3Oct-Odor30sP's arm uses.

    It also has to END at the odor, not past it -- _trial_steps_classical
    refuses a schedule that outlasts a shortened odor, and this config pins
    training_odor_duration: 30, so end=30 is the last value that is allowed.
    """
    trials, _ = _trials(_expand(control=False)["cycles"][0])
    t = [x for x in trials if x["pins"]][0]
    assert t["light"] == [{"start": 5, "end": 30}]
    assert t["light_duty"] == 100.0
    assert t["light"][0]["end"] <= t["odor_s"], "light outlasts the odor"


def test_the_control_arm_stays_dark():
    trials, _ = _trials(_expand(control=True)["cycles"][0])
    for t in [x for x in trials if x["pins"]]:
        assert t["light"] is None


# ── everything else is identical, so the arms stay comparable ─────────

@pytest.mark.parametrize("control", [True, False])
def test_training_is_six_ninety_second_hexanol_trials_either_way(control):
    cycle = _expand(control=control)["cycles"][0]
    trials, gaps = _trials(cycle)
    lit = [t for t in trials if t["pins"]]
    assert cycle["repeat"] * len(lit) == 6
    for t in lit:
        assert t["pins"] == ["OFM_H"]
        assert t["odor_s"] == 30
        assert t["secs"] == 90
    assert [g["duration"] for g in gaps] == [60]


@pytest.mark.parametrize("control", [True, False])
def test_the_post_test_panel_is_identical_in_both_arms(control):
    """10 s odors, back to back, unlit -- the arm must not reach the testing."""
    trials, gaps = _trials(_expand(control=control)["cycles"][1])
    odor = [t for t in trials if t["pins"]]
    assert len(odor) == 9
    for t in odor:
        assert t["odor_s"] == 10
        assert t["secs"] == 70
        assert t["light"] is None, "a POST-TEST trial was lit"
    assert [g["duration"] for g in gaps] == []


def test_both_arms_run_the_same_total_length():
    """The light rides inside the odor, so it costs no extra seconds."""
    def total(control):
        return sum(c.get("repeat", 1) * sum(s.get("duration", 0) for s in c["steps"])
                   + (c.get("delay_after") or 0)
                   for c in _expand(control=control)["cycles"])
    assert total(True) == total(False) == 2095


# ── the launcher can reach the arm ────────────────────────────────────

def test_the_launcher_is_no_longer_pinned_to_control():
    """It was force='control' while the protocol had one arm; now it rotates.

    Checked through behaviour, not the source text: --show must not claim the
    training arm is missing, and both arms must build a command.
    """
    import hex_ctrl30_next as hx
    assert hx.MODE is None, "the launcher still pins one arm"
    for arm, flag in (("training", "--training"), ("control", "--control")):
        assert flag in hx.build_argv("combinedv2_1_pi1.py", arm, [])


def test_an_arm_that_contradicts_a_one_armed_protocol_is_refused(capsys):
    """--arm must not invent an arm that has no config behind it."""
    import iaa_10s_next as base
    with pytest.raises(SystemExit) as e:
        base.main(["--arm", "training", "--show"], force="control")
    assert "control-only" in str(e.value)


@pytest.mark.parametrize("arm, flag", [("training", "--training"),
                                       ("control", "--control")])
def test_an_explicit_arm_reaches_the_rig_script(arm, flag):
    """--arm is how 1-train-1-control is launched: the rotation balances per
    rig, so left to itself it would have given the SAME arm on both rigs."""
    import iaa_10s_next as base
    argv = base.build_argv("combinedv2_1_pi1.py", arm, [], "config_v2_H_ctrl30sP.yaml")
    assert flag in argv
    other = "--control" if arm == "training" else "--training"
    assert other not in argv
    assert "--push-mode" in argv and "hub" in argv


def test_the_rotation_would_not_have_split_the_arms():
    """Both rigs ran CONTROL on 2026-12-21, so both would roll TRAINING.

    This is the whole reason --arm exists; if the rotation ever starts
    splitting a one-session-each history on its own, revisit the flag.
    """
    import iaa_10s_next as base
    assert base.choose(["control"], random.Random(0)) == "training"
