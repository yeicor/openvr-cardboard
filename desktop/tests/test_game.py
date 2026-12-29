"""Tests for the built-in stereo demo game source."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from openvrcardboard.config import PhoneConfig
from openvrcardboard.game import (
    GameInput,
    StereoGameSource,
    _draw_cached_text,
    _font,
)
from openvrcardboard.video import create_source


def test_game_source_renders_each_stereo_layout():
    for layout, expected in (
        ("sbs", (320, 180)),
        ("top_bottom", (160, 360)),
        ("mono", (160, 180)),
    ):
        source = StereoGameSource(layout, 160, 180)
        source.open()
        image = source.read()
        assert image.size == expected
        assert image.mode == "RGB"
        source.close()


def test_game_frames_animate():
    source = StereoGameSource("sbs", 160, 180)
    source.open()
    first = source.read()
    time.sleep(0.06)
    second = source.read()
    assert first.tobytes() != second.tobytes()
    source.close()


def test_game_tracks_relative_phone_orientation():
    angle = math.radians(35.0)
    quaternion = np.array(
        [0.0, float(math.sin(angle / 2.0)), 0.0, float(math.cos(angle / 2.0))]
    )
    state = {"quaternion": np.array([0.0, 0.0, 0.0, 1.0]), "reads": 0}

    def provider():
        state["reads"] += 1
        return GameInput(orientation=state["quaternion"])

    source = StereoGameSource("mono", 160, 180, view_provider=provider)
    source.open()
    source.read()
    assert abs(source._yaw) < 1e-6
    state["quaternion"] = quaternion
    for _ in range(40):
        source.read()
    assert abs(source._yaw) > math.radians(5.0)
    source.close()


def test_game_steering_integrates_frame_time(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr("openvrcardboard.game.time.monotonic", lambda: clock["now"])
    orientation = np.array([0.0, 0.0, 0.0, 1.0])
    source = StereoGameSource(
        "mono",
        160,
        180,
        view_provider=lambda: GameInput(
            orientation=orientation, steer_x=1.0, steer_y=1.0
        ),
    )
    source.open()
    for _ in range(120):
        clock["now"] += 1.0 / 120.0
        source.read()
    # One second of steering at 120 FPS matches one second at 60 FPS.
    yaw_120 = source._yaw
    pitch_120 = source._pitch

    clock["now"] = 200.0
    source.open()
    for _ in range(60):
        clock["now"] += 1.0 / 60.0
        source.read()
    assert yaw_120 == pytest.approx(source._yaw, abs=1e-6)
    assert pitch_120 == pytest.approx(source._pitch, abs=1e-6)
    assert source._yaw == pytest.approx(
        0.55 / StereoGameSource.ORIENTATION_BLEND_RATE, abs=1e-4
    )
    assert source._pitch == pytest.approx(
        0.35 / StereoGameSource.ORIENTATION_BLEND_RATE, abs=1e-4
    )
    source.close()


def test_game_uses_gamepad_steering_and_boost():
    source = StereoGameSource(
        "mono",
        160,
        180,
        view_provider=lambda: GameInput(
            steer_x=1.0, steer_y=1.0, trigger=0.8
        ),
    )
    source.open()
    for _ in range(30):
        source.read()
    assert source._yaw > 0.05
    assert source._pitch > 0.02
    assert source._trigger == 0.8
    source.close()


def test_game_sanitizes_nonfinite_inputs():
    for kwargs in (
        {"steer_x": float("nan")},
        {"steer_y": float("inf")},
        {"steer_x": float("-inf"), "steer_y": float("nan")},
        {"steer_x": 10**400, "orientation": [10**400, 0, 0, 0]},
        {"trigger": float("nan")},
        {"trigger": float("inf")},
        {"trigger": 10**400},
    ):
        source = StereoGameSource(
            "mono",
            160,
            180,
            view_provider=lambda values=kwargs: GameInput(**values),
        )
        source.open()
        image = source.read()
        assert image.size == (160, 180)
        assert np.all(np.isfinite(source._steer))
        assert source._steer == pytest.approx([0.0, 0.0])
        assert source._trigger == 0.0
        assert math.isfinite(source._yaw)
        assert math.isfinite(source._pitch)
        source.close()


def test_game_clamps_out_of_range_axes():
    source = StereoGameSource(
        "mono",
        160,
        180,
        view_provider=lambda: GameInput(steer_x=2.5, steer_y=-3.0, trigger=4.0),
    )
    source.open()
    source.read()
    assert source._steer == pytest.approx([1.0, -1.0])
    assert source._trigger == 1.0
    source.close()


@pytest.mark.parametrize(
    "orientation",
    (
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [float("nan"), 0.0, 0.0, 1.0],
        [float("inf"), 0.0, 0.0, 1.0],
        "not a quaternion",
    ),
)
def test_game_ignores_malformed_orientation_samples(orientation):
    source = StereoGameSource(
        "mono",
        160,
        180,
        view_provider=lambda: GameInput(orientation=orientation),
    )
    source.open()
    image = source.read()
    assert image.size == (160, 180)
    assert source._reference is None
    assert math.isfinite(source._yaw)
    assert math.isfinite(source._pitch)
    source.close()


def test_create_source_selects_the_game():
    config = PhoneConfig()
    config.capture_source = "game"
    config.layout = "sbs"
    config.width = 160
    config.height = 120
    source = create_source(config, lambda: GameInput())
    try:
        assert source.name == "game"
        assert getattr(source, "stereo", False)
        assert source.read().size == (320, 120)
    finally:
        source.close()


def test_project_uses_exact_rotation_math():
    from openvrcardboard.game import _project

    yaw = math.radians(17.5)
    pitch = math.radians(-9.25)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x, y, z = 1.3, -2.1, 14.5
    eye_offset = 0.032
    width, height = 320, 180

    x1 = x * cy - z * sy
    z1 = x * sy + z * cy
    y1 = y * cp - z1 * sp
    z2 = y * sp + z1 * cp
    x1 -= eye_offset
    focal = width * 0.95
    expected = (
        width * 0.5 + x1 * focal / z2,
        height * 0.5 - y1 * focal / z2,
        z2,
    )
    assert _project(x, y, z, cy, sy, cp, sp, eye_offset, width, height) == expected


def _cached_text_image(
    size,
    xy,
    text,
    font,
    fill,
    anchor=None,
    *,
    cache=None,
    fontmode=None,
):
    from collections import OrderedDict

    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, (12, 18, 30))
    draw = ImageDraw.Draw(image)
    if fontmode is not None:
        draw.fontmode = fontmode
    if cache is None:
        cache = OrderedDict()
    _draw_cached_text(draw, xy, text, font, fill, anchor, cache)
    return image, cache


def _reference_text_image(
    size, xy, text, font, fill, anchor=None, *, fontmode=None
):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, (12, 18, 30))
    draw = ImageDraw.Draw(image)
    if fontmode is not None:
        draw.fontmode = fontmode
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)
    return image


def test_cached_text_matches_pillow_blending():
    from collections import OrderedDict

    from PIL import ImageFont

    font = _font(18, bold=True)
    small = _font(13)
    cache = OrderedDict()
    cases = (
        ((4, 3), "SCORE 00042", font, (255, 220, 90), None),
        ((10.4, 7.6), "SPEED 60  BOOST 007", small, (150, 220, 255), "ma"),
        ((60.25, 24.75), "DEMO FLIGHT", small, (190, 205, 230), "mm"),
    )
    for xy, text, face, fill, anchor in cases:
        expected = _reference_text_image(
            (180, 60), xy, text, face, fill, anchor
        )
        for _ in range(2):  # miss, then cache hit
            actual, cache = _cached_text_image(
                (180, 60), xy, text, face, fill, anchor, cache=cache
            )
            assert np.array_equal(np.asarray(expected), np.asarray(actual))

    # Fallback paths still match Pillow exactly.
    fallback_cases = (
        ("two\nlines", font, (255, 255, 255), None, None),
        ("TINY", small, (200, 210, 220), None, "1"),
        (
            "bitmap",
            ImageFont.load_default_imagefont(),
            (120, 230, 255),
            None,
            None,
        ),
    )
    for text, face, fill, anchor, fontmode in fallback_cases:
        expected = _reference_text_image(
            (180, 60), (5, 4), text, face, fill, anchor, fontmode=fontmode
        )
        actual, _ = _cached_text_image(
            (180, 60),
            (5, 4),
            text,
            face,
            fill,
            anchor,
            cache=OrderedDict(),
            fontmode=fontmode,
        )
        assert np.array_equal(np.asarray(expected), np.asarray(actual))


def test_cached_text_evicts_old_masks():
    from collections import OrderedDict

    cache = OrderedDict()
    font = _font(10)
    for index in range(140):
        _, cache = _cached_text_image(
            (70, 24),
            (2, 2),
            f"{index:03d}",
            font,
            (255, 255, 255),
            cache=cache,
        )
    assert len(cache) == 128


def test_hud_panel_matches_live_drawing():
    from PIL import Image, ImageDraw

    for width, height in ((160, 180), (320, 180), (640, 360)):
        source = StereoGameSource("mono", width, height)
        background = Image.new("RGB", (width, height), (30, 40, 60))
        panel_image = background.copy()
        source._draw_hud(ImageDraw.Draw(panel_image), 3.25, panel_image)

        live_image = background.copy()
        panel = source._hud_panel
        try:
            source._hud_panel = None
            source._draw_hud(ImageDraw.Draw(live_image), 3.25, live_image)
        finally:
            source._hud_panel = panel
        assert np.array_equal(
            np.asarray(panel_image), np.asarray(live_image)
        )
        if (width, height) == (160, 180):
            assert source._hud_panel is None
        elif (width, height) == (640, 360):
            assert source._hud_panel is not None


@pytest.mark.parametrize("layout", ("sbs", "top_bottom"))
def test_stereo_layout_matches_individual_eye_rendering(layout, monkeypatch):
    clock = {"now": 50.0}
    orientation = np.array([0.0, 0.15, 0.0, 0.99])
    source = StereoGameSource(
        layout,
        160,
        120,
        view_provider=lambda: GameInput(
            orientation=orientation, steer_x=0.4, steer_y=-0.2, trigger=0.5
        ),
    )
    monkeypatch.setattr(
        "openvrcardboard.game.time.monotonic", lambda: clock["now"]
    )
    source.open()
    clock["now"] = 50.1
    frame = source.read()
    elapsed = 0.1
    assert frame.size == ((320, 120) if layout == "sbs" else (160, 240))
    mono = StereoGameSource("mono", 160, 120)
    mono._yaw = source._yaw
    mono._pitch = source._pitch
    mono._steer[:] = source._steer
    mono._trigger = source._trigger
    mono._reference = source._reference
    left = np.asarray(mono._render_eye(-1.0, elapsed))
    right = np.asarray(mono._render_eye(1.0, elapsed))
    pixels = np.asarray(frame)
    if layout == "sbs":
        assert np.array_equal(pixels[:, :160], left)
        assert np.array_equal(pixels[:, 160:], right)
    else:
        assert np.array_equal(pixels[:120, :], left)
        assert np.array_equal(pixels[120:, :], right)
