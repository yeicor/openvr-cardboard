"""Camera mode probing and dialog formatting helpers."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import openvrcardboard.camera_probe as probe
from openvrcardboard.camera_modes import DEFAULT_CAMERA_MODES, CameraMode
from openvrcardboard.config import CameraConfig


def _fake_v4l2(monkeypatch):
    mjpg = probe._fourcc_code("MJPG")
    yuyv = probe._fourcc_code("YUYV")
    monkeypatch.setattr(probe, "_load_libc", lambda: object())
    monkeypatch.setattr(probe, "_open_v4l2_device", lambda index: -1)
    monkeypatch.setattr(
        probe, "_enum_formats", lambda fd, libc: [mjpg, yuyv]
    )
    sizes = {
        mjpg: [(1920, 1080), (1280, 720), (320, 240)],
        yuyv: [(1280, 720), (640, 480)],
    }
    intervals = {
        (mjpg, 1920, 1080): [30, 60, 60],
        (mjpg, 1280, 720): [120, 60],
        (mjpg, 320, 240): [30],
        (yuyv, 1280, 720): [30],
        (yuyv, 640, 480): [30],
    }
    monkeypatch.setattr(
        probe, "_enum_sizes", lambda fd, libc, pixel_format: sizes[pixel_format]
    )
    monkeypatch.setattr(
        probe,
        "_enum_intervals",
        lambda fd, libc, pixel_format, width, height: intervals.get(
            (pixel_format, width, height), []
        ),
    )
    return mjpg, yuyv


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="V4L2 is Linux-only")
def test_probe_v4l2_filters_configured_fourcc_and_sorts_modes(monkeypatch):
    _fake_v4l2(monkeypatch)
    modes = probe.probe_v4l2_modes(0, "mjpg")
    assert modes == [
        CameraMode(1920, 1080, 60),
        CameraMode(1920, 1080, 30),
        CameraMode(1280, 720, 120),
        CameraMode(1280, 720, 60),
        CameraMode(320, 240, 30),
    ]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="V4L2 is Linux-only")
def test_probe_v4l2_without_fourcc_unions_formats_without_duplicates(monkeypatch):
    _fake_v4l2(monkeypatch)
    modes = probe.probe_v4l2_modes(0, "")
    assert modes == [
        CameraMode(1920, 1080, 60),
        CameraMode(1920, 1080, 30),
        CameraMode(1280, 720, 120),
        CameraMode(1280, 720, 60),
        CameraMode(1280, 720, 30),
        CameraMode(640, 480, 30),
        CameraMode(320, 240, 30),
    ]


def test_probe_stepwise_sizes_picks_aligned_standard_resolutions():
    stepwise = SimpleNamespace(
        min_width=320,
        max_width=1920,
        step_width=160,
        min_height=180,
        max_height=1080,
        step_height=60,
    )
    sizes = probe._stepwise_sizes(stepwise)
    assert (1920, 1080) in sizes
    assert (1280, 720) in sizes
    assert (640, 480) in sizes
    assert (320, 180) in sizes
    assert (1234, 567) not in sizes


def test_probe_camera_modes_falls_back_for_synthetic_and_missing_device():
    assert probe.probe_camera_modes(
        CameraConfig(source="synthetic"), use_cache=False
    ) == list(DEFAULT_CAMERA_MODES)
    # A very unlikely device index must not raise; probing failure returns the
    # shared canonical ladder.
    modes = probe.probe_camera_modes(
        CameraConfig(index=9999, fourcc="MJPG"), use_cache=False
    )
    assert modes == list(DEFAULT_CAMERA_MODES)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="V4L2 is Linux-only")
def test_probe_camera_modes_caches_successful_hardware_probe(monkeypatch):
    calls = []

    def fake_probe(index, fourcc):
        calls.append((index, fourcc))
        return [CameraMode(1280, 720, 60), CameraMode(1280, 720, 30)]

    monkeypatch.setattr(probe, "probe_v4l2_modes", fake_probe)
    probe.clear_probe_cache()
    config = CameraConfig(index=2, fourcc="mjpg")
    first = probe.probe_camera_modes(config)
    second = probe.probe_camera_modes(config)
    assert first == second == [
        CameraMode(1280, 720, 60),
        CameraMode(1280, 720, 30),
    ]
    assert calls == [(2, "MJPG")]
    probe.probe_camera_modes(CameraConfig(index=2, fourcc="YUYV"))
    assert calls[-1] == (2, "YUYV")
    probe.clear_probe_cache()


def test_canonicalize_camera_modes_rejects_invalid_and_formats_labels():
    modes = probe.canonicalize_camera_modes(
        [
            CameraMode(640, 480, 30),
            CameraMode(640, 480, 30),
            CameraMode(1280, 720, 0),
            CameraMode(0, 720, 60),
            CameraMode(1280, 720, 60),
        ]
    )
    assert modes == [CameraMode(1280, 720, 60), CameraMode(640, 480, 30)]
    assert probe.format_camera_mode(modes[0]) == "1280 × 720 @ 60 fps"
