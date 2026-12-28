"""Tests for the built-in stereo demo game source."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from openvrcardboard.config import PhoneConfig
from openvrcardboard.game import GameInput, StereoGameSource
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
