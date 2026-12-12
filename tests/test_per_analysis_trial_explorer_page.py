import json, re, shutil, subprocess, urllib.parse
from pathlib import Path
import pytest
from per_analysis import coupling_data as cd, trial_explorer as te
from _explorer_fixtures import K0, live_server  # noqa: F401  (fixture)

CORE, PAGE = (Path(te.__file__).with_name(n) for n in ("explorer_core.js", "explorer.html"))

def _node(expr):
    node = shutil.which("node") or pytest.skip("node not installed")
    js = f"const C = require({json.dumps(str(CORE))}); console.log(JSON.stringify({expr}));"
    return json.loads(subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout)

def test_core_sync_matches_python():                                              # Review Focus 1
    s = te.sync_params(29.425, 40.0, 39.052531); S = json.dumps(s)
    v, back, early = _node(f"[C.videoTime(10, {S}), C.trialTime(C.videoTime(10, {S}), {S}), C.videoTime(-10, {S})]")
    assert v == pytest.approx(s["t0"] + 10 * s["rate"]) and back == pytest.approx(10.0)
    assert early == pytest.approx(s["t0"] - 10 * s["rate"])

def test_core_crop_transform_maps_the_box_onto_the_viewport():
    assert _node("C.cropTransform({x0: 400, y0: 100, side: 300}, 480)") == \
        {"scale": 1.6, "tx": -640, "ty": -160, "css": "translate(-640px, -160px) scale(1.6)"}

def test_core_axis_mapping_round_trips():
    ax = "{left: 50, width: 900, tMin: -10, tMax: 35}"
    assert _node(f"[C.timeToX(0, {ax}), C.xToTime(250, {ax})]") == [pytest.approx(250), pytest.approx(0, abs=1e-9)]

def test_core_segments_break_at_gaps():                                           # Review Focus 3
    assert _node("C.segments([1, null, 2, 3, null], -10, 0.025)") == \
        [[[-10, 1]], [[pytest.approx(-9.95), 2], [pytest.approx(-9.925), 3]]]

def test_core_nearest_sample_clamps():
    assert _node("[C.nearestSample(0, -10, 0.025, 1800), C.nearestSample(-99, -10, 0.025, 1800), "
                 "C.nearestSample(99, -10, 0.025, 1800)]") == [400, 0, 1799]

def test_core_nice_ticks():
    assert _node("C.niceTicks(-10, 35, 10)") == [-10, -5, 0, 5, 10, 15, 20, 25, 30, 35]

def test_page_is_self_contained():
    html = PAGE.read_text()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html)          # no CDN, works offline
    assert '<script src="static/explorer_core.js"></script>' in html and '<link rel="icon" href="data:,">' in html
    for needle in ("api/config", "api/facets", "api/trials", "api/trial?key=", "api/group", "api/note", "video?key="):
        assert needle in html
    for el in ("filters", "counts", "trial-list", "video", "video-msg", "plot", "tooltip", "group-plot",
               "note-flag", "note", "note-save", "status"):
        assert f'id="{el}"' in html

def test_page_scripts_parse(tmp_path):
    node = shutil.which("node") or pytest.skip("node not installed")
    (tmp_path / "inline.js").write_text("\n;\n".join(re.findall(r"<script>(.*?)</script>", PAGE.read_text(), flags=re.S)))
    for f in (tmp_path / "inline.js", CORE):
        assert subprocess.run([node, "--check", str(f)], capture_output=True).returncode == 0, f

def _chrome(tmp_path, url):
    """The rendered DOM, without <script>/<style> bodies, once the page is ready; fails on any console error."""
    chrome = shutil.which("google-chrome") or pytest.skip("google-chrome not installed")
    r = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'c'}",
                        "--enable-logging=stderr", "--v=0", "--virtual-time-budget=10000", "--dump-dom", url],
                       capture_output=True, text=True, timeout=90)
    assert 'data-state="ready"' in r.stdout
    assert "Uncaught" not in r.stderr and not re.search(r"CONSOLE.*source: http://127\.0\.0\.1", r.stderr)
    return re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", r.stdout, flags=re.S)

def test_page_renders_in_headless_chrome_without_console_errors(tmp_path, live_server):
    dom = _chrome(tmp_path, f"http://127.0.0.1:{live_server.port}/#cohort=odor10sp&key={urllib.parse.quote(K0, safe='')}&t=1")
    assert len(re.findall(r"<tr[^>]*data-key=", dom)) == 30 and "<polyline" in dom
    assert te.TRIAL_TITLE in dom                                                   # §18.1 plain-words title
    assert dom.count('class="motif-label"') == 2 and "abdomen curl" in dom        # labelled lanes, no colour code
    assert "motif overlay on: 2 segments" in dom                                  # ruling R1: the page says its overlay state
    for text in ("green strip = how long it lasts", "purple strip = how long it lasts", "beige band = odor on"):
        assert text in dom, text                                                  # §18.3: the legend explains every mark
    assert "movement motifs (P, unsupervised clusters): dark bar = motif active" in dom   # Critic review round 2: lanes explained
    assert "dark bar = motif active (lane below the panels)" in dom                        # ... and in the legend
    assert 'class="event-span"' in dom and "odor band:" in dom                    # spans are strips, label sits above panel

def test_group_view_shows_title_rules_and_phase_split(tmp_path, live_server):     # §18.1, user decision D1
    dom = _chrome(tmp_path, f"http://127.0.0.1:{live_server.port}/#view=group")
    head = dom[dom.index('id="group-head"'):dom.index('id="group-plot"')]
    for text in (f"{te.GROUP_TITLE} (n = 36 trials, 13 flies)", te.DATA_RULES, "pretest: 3 trials, 3 flies",
                 "testing: 33 trials, 13 flies", cd.SENSITIVITY_SET_LABELS["pooled"], te.CAVEAT_PRE_NAIVE,
                 "descriptive only"):
        assert text in head, text

def test_core_axis_left_widens_for_long_motif_names():                            # Critic review round 1: real P names were clipped
    long = "proboscis at rest · abdomen curled up (b)"                             # 41 characters, the longest real P name
    left = _node(f"C.axisLeft([{json.dumps(long)}, 'x'], 140)")
    assert left >= len(long) * 6.5 + 12                                          # 12 px font ~6.5 px a character, plus margin
    assert _node("C.axisLeft([], 140)") == 140 and _node("C.axisLeft(['ab'], 140)") == 140
