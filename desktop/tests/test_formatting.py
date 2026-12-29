"""Pure snapshot formatting helpers used by the desktop dashboard."""

from __future__ import annotations

import time
from types import SimpleNamespace

from openvrcardboard.ui.formatting import (
    board_state_text,
    camera_summary,
    link_summary,
    phone_is_connected,
    phone_summary,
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


def test_phone_connection_rejects_non_finite_timestamps():
    assert not phone_is_connected(
        _status(phone_address="192.168.1.9:5555", phone_last_seen=float("inf")),
        now=100.0,
    )
    assert not phone_is_connected(
        _status(phone_address="192.168.1.9:5555", phone_last_seen=99.0),
        now=float("nan"),
    )
    assert not phone_is_connected(
        _status(phone_address="192.168.1.9:5555", phone_last_seen=99.0),
        now=float("inf"),
    )
    assert not phone_is_connected(
        _status(phone_address="192.168.1.9:5555", phone_last_seen=10**400),
        now=100.0,
    )
    assert not phone_is_connected(
        _status(phone_address="192.168.1.9:5555", phone_last_seen=99.0),
        now=10**400,
    )


def test_summaries_ignore_non_finite_numeric_status_values():
    now = time.monotonic()
    camera = camera_summary(
        {
            "running": True,
            "camera": {
                "opened": True,
                "source": "webcam",
                "width": float("inf"),
                "height": "bad",
                "fps": float("nan"),
                "dropped_frames": float("nan"),
            },
        }
    )
    assert camera.value == "0 fps"
    assert "nan" not in camera.detail.lower()
    assert "inf" not in camera.detail.lower()

    phone = phone_summary(
        _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=now,
            phone_rate_hz=float("inf"),
            phone_accurate=True,
        )
    )
    assert phone.value == "0 Hz"
    assert "inf" not in phone.value.lower()
    assert phone.tone == "warn"


def test_phone_summary_marks_low_rate_or_accuracy_as_warning():
    now = time.monotonic()
    accurate = phone_summary(
        _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=now,
            phone_rate_hz=72.0,
            phone_accurate=True,
        )
    )
    assert accurate.value == "72 Hz"
    assert accurate.detail == "192.168.1.9:5555 · accurate"
    assert accurate.tone == "ok"

    slow = phone_summary(
        _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=now,
            phone_rate_hz=4.0,
            phone_accurate=True,
        )
    )
    assert slow.tone == "warn"

    inaccurate = phone_summary(
        _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=now,
            phone_rate_hz=72.0,
            phone_accurate=False,
        )
    )
    assert "low accuracy" in inaccurate.detail
    assert inaccurate.tone == "warn"


def test_finite_number_helpers_reject_malformed_values():
    from openvrcardboard.ui.formatting import finite_float, finite_int

    for bad in ("bad", None, float("nan"), float("inf"), 10**400):
        assert finite_float(bad, 1.5) == 1.5
        assert finite_int(bad, 7) == 7
    assert finite_float("2.5") == 2.5
    assert finite_int("3") == 3


def test_finite_int_matches_conversion_through_finite_float():
    from openvrcardboard.ui.formatting import finite_float, finite_int

    values = [
        0,
        1280,
        -3,
        2**53,
        -(2**53),
        2**53 + 1,
        10**20,
        10**400,
        1.9,
        -1.9,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "3",
        "3.9",
        None,
        "bad",
    ]
    for value in values:
        assert finite_int(value, 7) == int(finite_float(value, 7))
        assert finite_int(value, 4.5) == int(finite_float(value, 4.5))


def test_float_format_helpers_match_reference_conversion():
    from openvrcardboard.ui.formatting import (
        finite_float,
        format_float_0,
        format_float_1,
    )

    values = [
        0.0,
        -0.0,
        59.5,
        -12.34,
        72.0,
        1e20,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        10**20,
        "3.25",
        None,
        True,
        [],
    ]
    for default in (0.0, -1.5):
        for value in values:
            expected = finite_float(value, default)
            assert format_float_0(value, default) == f"{expected:.0f}"
            assert format_float_1(value, default) == f"{expected:.1f}"
        # Repeated formatting exercises the bounded fast caches.
        for value in (59.5, -0.0, 72.0):
            expected = finite_float(value, default)
            assert format_float_0(value, default) == f"{expected:.0f}"
            assert format_float_1(value, default) == f"{expected:.1f}"


def test_phone_summary_reuses_precomputed_connection_state():
    now = time.monotonic()
    status = _status(
        phone_address="192.168.1.9:5555",
        phone_last_seen=now,
        phone_rate_hz=72.0,
        phone_accurate=True,
    )
    assert phone_summary(status, now=now, connected=True) == phone_summary(
        status, now=now
    )
    disconnected = phone_summary(status, now=now, connected=False)
    assert disconnected.value == "No phone"
    assert disconnected.tone == "muted"
