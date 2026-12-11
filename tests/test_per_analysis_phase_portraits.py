"""R: phase portraits (spec §15), module functions."""
import warnings

import numpy as np
import pandas as pd
import pytest

from per_analysis import coupling_data as cd
from per_analysis import fly_stats as fs
from per_analysis import phase_portraits as pp
from _portraits_fixtures import FPS, ON, T, TS, W, bump, synth_flies



def test_consumed_interface_matches_plan_0():
    import inspect
    from per_analysis import fig_style as st
    assert (cd.FPS, cd.ONSET_FRAME, cd.N_FRAMES) == (40.0, 400, 1800) and cd.T[400] == 0.0
    assert [cd.COHORTS[c].label for c in ("odor10sp", "sensitivity", "3oct_july")] == [
        "Starved · Odor10sP (Dec)", "Unstarved · Sensitivity (Nov)", "Starved · 3Oct July (old glue)"]
    assert cd.SENSITIVITY_SETS == {"pre": ("pretest",), "post": ("testing",), "pooled": ("pretest", "testing")}
    assert list(cd.SENSITIVITY_SET_LABELS) == ["pre", "post", "pooled"]
    assert {pp.IAA, pp.PARAFFIN} <= set(cd.ODOR_LABELS) and "acv" not in cd.ODOR_LABELS          # F1
    for f, names in [(cd.load_trials, ["cohorts"]), (cd.load_traces, ["keys", "signals"]),
                     (cd.sensitivity_set_mask, ["trials", "which", "cohorts"]),
                     (cd.contrast_set_mask, ["trials", "which"]),
                     (fs.hier_bootstrap, ["values", "flies", "stat", "n_boot", "seed"]),
                     (fs.hier_counts, ["flies", "n_boot", "seed"]),
                     (fs.matched_shuffle_partner, ["trials", "by", "seed"]),
                     (st.twin_per_abdomen, ["ax", "t", "abd", "per", "abd_label", "per_label", "abd_name", "per_name"])]:
        assert [p for p in inspect.signature(f).parameters if p in names] == names
    assert {"odor10sp", "sensitivity", "3oct_july", "trained", "control"} <= set(st.GROUP)
    for name in ("ABD", "PER", "TEXT", "TEXT2", "NULL", "figure_header", "n_text", "shade_odor", "style_axes", "save"):
        assert hasattr(st, name)
    y, f = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 0.0], [9.0, 1.0]]), np.array(["a", "a", "b", "b"])
    C = fs.hier_counts(f, n_boot=30, seed=2)
    med = fs.hier_bootstrap(y, f, stat=np.nanmedian, n_boot=30, seed=2)               # generic path
    mean = fs.hier_bootstrap(y, f, n_boot=30, seed=2)                                  # fast path, same draws
    for k in (0, 29):
        rows = y[np.repeat(np.arange(4), C[k])]
        assert np.allclose(med[k], np.median(rows, 0)) and np.allclose(mean[k], rows.mean(0))
    tr = pd.DataFrame({"fly_id": ["f1", "f1", "f2"], "cohort": "c", "phase": "testing", "odor": ["o1", "o9", "o1"]})
    assert fs.matched_shuffle_partner(tr, seed=0).tolist() == [2, -1, 0]               # -1: no partner

def test_signed_area_abdomen_lagging_200ms_is_negative():          # spec §15 acceptance
    a_lag = pp.signed_area(0.8 * bump(T[W] - 0.2), bump(T[W]))
    a_lead = pp.signed_area(0.8 * bump(T[W] + 0.2), bump(T[W]))
    assert a_lag < -0.2 and a_lead > 0.2                           # -0.242 / +0.242 eye widths^2
    assert abs(a_lag + a_lead) < 0.01 * abs(a_lag)                  # swapping who leads flips the sign

def test_signed_area_zero_lag_is_zero():                            # spec §15 acceptance
    assert abs(pp.signed_area(0.8 * bump(T[W]), bump(T[W]))) < 1e-12

def test_signed_area_orientation_chord_nan_and_rows():
    assert pp.signed_area([0, 1, 1, 0], [0, 0, 1, 1]) == pytest.approx(1.0)       # counter-clockwise
    assert pp.signed_area([0, 1, 1], [0, 0, 1]) == pytest.approx(0.5)             # open path + chord
    assert np.isnan(pp.signed_area([0, 1, np.nan, 0], [0, 0, 1, 1]))
    assert np.isnan(pp.signed_area([0, 1], [0, 1]))
    r = pp.signed_area(np.array([[0, 1, 1, 0.], [0, 1, 1, 0.]]), np.array([[0, 0, 1, 1.], [1, 1, 0, 0.]]))
    assert r.shape == (2,) and r[0] == pytest.approx(1.0) and r[1] == pytest.approx(-1.0)

def test_normalized_area_sense_label_and_floor():
    assert pp.normalized_area([0, 2, 2, 0], [0, 0, 3, 3]) == pytest.approx(1.0)
    assert np.isnan(pp.normalized_area([0, 1, 2], [1, 1, 1]))
    assert pp.sense_label(0.01, 0.2) == "abdomen leads" and pp.sense_label(-0.2, -0.01) == "PER leads"
    assert pp.sense_label(-0.1, 0.1) == pp.sense_label(np.nan, np.nan) == "no consistent lead (CI includes 0)"
    assert pp.sense_label(0.01, 0.2, per_dir_ok=False) == "no consistent PER direction"
    assert pp.sense_label(0.01, 0.2, abd_rises=False) == "abdomen median falls: no lead read"
    assert pp.sense_label(0.01, 0.2, per_dir_ok=False, abd_rises=False) == "no consistent PER direction"
    g = pp.SENSES[4]
    assert pp.no_lead_note([("A", "PER leads"), ("B", pp.SENSES[2])]) == ""          # "CI includes 0" is a reading
    assert pp.no_lead_note([("A", "PER leads"), ("B", g)]) == f"not a lead difference (B: {g})"
    assert pp.no_lead_note([("A", pp.SENSES[3]), ("B", g)]) == (
        f"not a lead difference (A: {pp.SENSES[3]}); not a lead difference (B: {g})")
    assert pp.floor_ok(20, 8) and not pp.floor_ok(19, 8) and not pp.floor_ok(200, 7)
    assert list(pp.window_frames(T, pp.AREA_WIN_S)[[0, -1]]) == [400, 800]
    assert list(pp.window_frames(T, pp.BASE_WIN_S)[[0, -1]]) == [320, 400]

def test_lead_follows_the_per_deflection():                       # review item 1, test (1)
    x = 0.8 * bump(T + 0.2)                                        # the abdomen moves 0.2 s before the PER
    for sign in (1.0, -1.0):                                       # a PER extension, then a PER dip
        y = sign * bump(T)
        raw = pp.signed_area(x[W], y[W])
        assert pp.excursion_sign(y, T) == sign and np.sign(raw) == sign       # a dip mirrors the drawn loop ...
        lead = pp.lead("lead_area", x, y, T)
        assert lead == pytest.approx(0.2417, abs=5e-4)                         # ... the lead stays the same
        assert pp.sense_label(lead, lead) == "abdomen leads"
        assert pp.lead("lead_narea", x, y, T) == pytest.approx(pp.lead("lead_narea", x, bump(T), T))
    assert pp.excursion_integral(-bump(T), T) == pytest.approx(-np.e, abs=0.01)  # integral of the bump over 0-10 s
    assert pp.excursion_sign(np.stack([bump(T), -bump(T)]), T).tolist() == [1.0, -1.0]
    assert np.isnan(pp.excursion_sign(np.zeros_like(T), T))                     # a flat curve has no direction
    with pytest.raises(ValueError):
        pp.lead("area", x, bump(T), T)

def test_ellipse_95_matches_known_covariance():
    rng = np.random.default_rng(1)
    cov = np.array([[4.0, 1.0], [1.0, 1.0]])
    pts = rng.multivariate_normal([2.0, -1.0], cov, 20000)
    c, ax, ang = pp.ellipse_95(pts)
    assert np.allclose(c, [2.0, -1.0], atol=0.05)
    assert np.allclose(ax, np.sqrt(5.991464547107979 * np.sort(np.linalg.eigvalsh(cov))[::-1]), rtol=0.03)
    th = np.deg2rad(ang)
    u, v = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ (pts - c).T
    assert 0.94 <= np.mean((u / ax[0]) ** 2 + (v / ax[1]) ** 2 <= 1) <= 0.96
    assert np.isnan(pp.ellipse_95(np.full((5, 2), np.nan))[0]).all()
