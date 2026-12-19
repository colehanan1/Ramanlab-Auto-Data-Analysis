"""Pi 2's opto script pins the IMX477 sensor mode (2026-12-16).

On kernel 6.12.119 libcamera listed every mode with a bogus crop and picked
1332x990 by itself -- a smaller field of view than the 2028x1520 every earlier
recording used. combinedv2_1.py runs its argparse at import, so this pins the
source of initialize_camera_safe() instead: the mode is requested, a refusal
falls back to libcamera's choice (the run still records), and the mode in use
is printed.
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "PiCode" / "combinedv2_1.py"


def _init_source():
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "initialize_camera_safe")
    return ast.get_source_segment(SRC.read_text(), fn) or ""


def test_sensor_mode_constant_is_the_pre_6_12_119_mode():
    src = SRC.read_text()
    assert 'SENSOR_MODE = {"output_size": (2028, 1520), "bit_depth": 12}' in src


def test_initialize_requests_the_mode_and_falls_back():
    body = _init_source()
    assert "sensor=SENSOR_MODE" in body
    assert body.count("create_video_configuration(") == 2          # pinned + fallback
    assert "letting libcamera choose" in body
    assert "camera_configuration()" in body                        # prints the mode in use
    assert '"size": (1080, 1080)' in body                          # output unchanged
