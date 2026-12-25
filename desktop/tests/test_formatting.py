"""Pure snapshot formatting helpers used by the desktop dashboard."""

from __future__ import annotations

from types import SimpleNamespace

from openvrcardboard.ui.formatting import (
    board_state_text,
    camera_summary,
    link_summary,
    tracker_summary,
)


def _status(**overrides):
    defaults = {
        "marker_count": 2,
        "hands_visible": False,
        "body_visible": False,
        "driver_connected": False,
        "driver_packets": 0,
        "driver_status": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_tracker_summary_uses_actual_board_count():
    tracking = {
        "running": True,
        "markers": True,
        "marker_status": {
            "boards": [
                {"name": "hmd", "state": "TRACKING"},
                {"name": "left", "state": "TRACKING"},
                {"name": "right", "state": "TRACKING"},
                {"name": "extra", "state": "TRACKING"},
            ]
        },
    }
    summary = tracker_summary(_status(marker_count=2), tracking)
    assert summary.value == "2 / 4 boards"
    assert summary.detail == (
        "HMD TRACKING · LEFT TRACKING · RIGHT TRACKING · EXTRA TRACKING"
    )
    assert summary.tone == "ok"


def test_tracker_summary_warns_when_a_board_is_degraded():
    tracking = {
        "running": True,
        "markers": True,
        "marker_status": {
            "boards": [
                {"name": "hmd", "state": "TRACKING"},
                {"name": "left", "state": "DEGRADED"},
            ]
        },
    }
    summary = tracker_summary(_status(marker_count=2), tracking)
    assert summary.value == "2 / 2 boards"
    assert summary.tone == "warn"
    assert "LEFT DEGRADED" in summary.detail


def test_tracker_summary_falls_back_to_three_boards_without_details():
    tracking = {"running": True, "markers": True, "marker_status": {}}
    summary = tracker_summary(_status(marker_count=1), tracking)
    assert summary.value == "1 / 3 boards"
    assert summary.tone == "ok"
    assert summary.detail == "Board poses are streaming"


def test_camera_link_and_board_formatting():
    camera = camera_summary(
        {
            "running": True,
            "camera": {
                "opened": True,
                "source": "webcam",
                "width": 1920,
                "height": 1080,
                "fps": 60.0,
                "fourcc": "MJPG",
                "dropped_frames": 2,
                "mode_ok": False,
            },
        }
    )
    assert camera.value == "60 fps"
    assert camera.detail == "1920×1080 · webcam · MJPG · 2 dropped · fallback mode"
    assert camera.tone == "warn"

    waiting = link_summary(
        _status(driver_packets=5, driver_status={"waiting": True})
    )
    assert waiting.value == "Waiting for SteamVR"
    assert "waiting for SteamVR" in waiting.detail
    assert waiting.tone == "warn"

    assert board_state_text(
        {"boards": [{"name": "hmd", "state": "TRACKING"}]}
    ) == "HMD: TRACKING"
