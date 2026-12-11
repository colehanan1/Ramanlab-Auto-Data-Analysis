"""per_analysis.fig_style: shared colours and figure helpers (spec §8, §18)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from per_analysis import fig_style as st  # noqa: E402


def test_pinned_colours():
    assert (st.ABD, st.PER, st.TEXT, st.TEXT2, st.NULL) == ("#7b3fa0", "#0f8a6c", "#191919", "#666666", "#9a9a9a")
    # validate_palette.js "#0f8a6c,#7b3fa0,#b8860b" --mode light --pairs all -> ALL CHECKS PASS (rc 0)
    #   (re-run 2026-12-11 by the Task 4 implementer; same result as the plan recorded)
    assert st.BOTH == "#b8860b"


def test_group_palette_is_the_validated_set():
    # validate_palette.js "#1f6fb2,#9f003e,#d4a600,#c4541a,#e87ba4,#4f9fe0" --mode light --pairs all
    #   CVD PASS: worst all-pairs #4f9fe0<->#e87ba4 dE 9.0 (protan); tritan 7.6
    #   Normal-vision PASS: worst all-pairs #4f9fe0<->#1f6fb2 dE 15.1
    #   Contrast WARN below 3:1 on white: #d4a600 2.27, #e87ba4 2.69, #4f9fe0 2.85 -> ALL CHECKS PASS (rc 0)
    # "#7b3fa0,#1f6fb2" -> FAIL CVD 3.9 deutan (tritan 15.5), normal 15.4   (ABD + odor10sp: FORBIDDEN_PAIRS)
    # every other GROUP colour with ABD and with PER passes (re-run 2026-12-11, identical to the plan's table).
    assert st.GROUP == {"odor10sp": "#1f6fb2", "sensitivity": "#c4541a", "3oct_july": "#9f003e",
                        "iaa_starve_series": "#d4a600", "trained": "#e87ba4", "control": "#4f9fe0",
                        "unstarved": "#c4541a", "series": "#d4a600"}
    assert st.FORBIDDEN_PAIRS == {frozenset({st.ABD, st.GROUP["odor10sp"]}): "CVD ΔE 3.9 (deutan)"}


def test_categorical_palette_is_the_dataviz_default_in_order():
    # 8 slots, adjacent: ALL CHECKS PASS; first 3 --pairs all: PASS; first 4 --pairs all: FAIL
    # (normal #f2a600<->#f47230 12.4 < 15), hence ALL_PAIRS_SLOTS = 3
    assert st.CATEGORICAL == ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
    assert [st.categorical(i) for i in range(8)] == list(st.CATEGORICAL) and st.ALL_PAIRS_SLOTS == 3
    for bad in (8, -1):
        with pytest.raises(IndexError):
            st.categorical(bad)


def test_n_text():
    assert st.n_text(40, 8) == "n = 40 trials, 8 flies"


def test_figure_header_limits_the_subtitle_to_three_lines():
    fig = plt.figure(figsize=(10, 4))
    st.figure_header(fig, "Title", "short subtitle")
    with pytest.raises(ValueError, match="3 lines"):
        st.figure_header(fig, "Title", "word " * 200)
    plt.close(fig)


def test_shade_and_twin_axes_follow_the_j11_style():
    fig, ax = plt.subplots()
    st.shade_odor(ax, 10.0)
    tw = st.twin_per_abdomen(ax, np.arange(5.0), np.ones(5), np.zeros(5),
                             abd_label="abdomen speed (deg/s)", per_label="PER (eye widths)")
    assert ax.yaxis.label.get_color() == st.ABD and tw.yaxis.label.get_color() == st.PER
    legend = " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert "abdomen, left axis" in legend and "PER, right axis" in legend
    assert any(t.get_text() == "odor" for t in ax.texts)
    plt.close(fig)


def test_save_writes_a_200_dpi_png_and_closes_the_figure(tmp_path):
    fig, ax = plt.subplots()
    st.style_axes(ax)
    out = st.save(fig, tmp_path / "sub" / "f.png")
    assert out.exists() and round(Image.open(out).info["dpi"][0]) == 200 and not plt.fignum_exists(fig.number)
    with pytest.raises(ValueError):
        st.save(plt.figure(), tmp_path / "f.svg")


def test_check_panel_and_save_refuse_abd_with_the_odor10sp_blue(tmp_path):
    st.check_panel([st.ABD, st.PER, st.GROUP["sensitivity"], st.BOTH])
    with pytest.raises(ValueError, match="#1f6fb2 and #7b3fa0"):
        st.check_panel(["#7B3FA0", matplotlib.colors.to_rgba(st.GROUP["odor10sp"], 0.5)])   # case, alpha ignored
    fig, (a, b) = plt.subplots(1, 2)
    a.plot([0, 1], color=st.ABD)
    b.plot([0, 1], color=st.GROUP["odor10sp"])                       # two panels: allowed
    assert st.save(fig, tmp_path / "ok.png").exists()
    fig, ax = plt.subplots()
    ax.plot([0, 1], color=st.ABD)
    ax.twinx().fill_between([0, 1], [0, 1], color=st.GROUP["odor10sp"], alpha=0.2)   # twin axes = one panel
    with pytest.raises(ValueError, match="CVD"):
        st.save(fig, tmp_path / "bad.png")
    assert not (tmp_path / "bad.png").exists() and not plt.fignum_exists(fig.number)
