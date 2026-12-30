"""Preview overlay tests: raw detections vs. driver-bound smooth poses.

The preview must keep the current per-frame board detections visible while also
drawing the smoothed, offset, predicted pose the driver actually receives, in
distinct colours and with a strong-difference warning.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

import openvrcardboard.overlay as overlay_module
from openvrcardboard import markers as markers_module
from openvrcardboard.boards import boards_from_config
from openvrcardboard.calibration import CameraModel
from openvrcardboard.config import AppConfig
from openvrcardboard.fusion import ComposedFrame, DriverPosePreview
from openvrcardboard.markers import (
    BOARD_OUTLINE_COLOR,
    CORNER_INLIER_COLOR,
    CORNER_OUTLIER_COLOR,
    DRIVER_AXIS_COLOR,
    DRIVER_LOST_COLOR,
    DRIVER_STALE_COLOR,
    LEGEND_BG_COLOR,
    RAW_AXIS_COLOR,
    STRONG_DIFF_ANGLE_RAD,
    STRONG_DIFF_COLOR,
    STRONG_DIFF_POSITION_M,
    BoardTracker,
)
from openvrcardboard.mathutil import (
    IDENTITY,
    from_axis_angle,
    multiply,
    normalize,
    rotate,
    to_matrix,
)
from openvrcardboard.overlay import (
    CircleOp,
    LabelLayout,
    LabelLine,
    LineOp,
    MirroredTextCv2,
    OverlayScene,
    OverlayStyle,
    PolylineOp,
    RectOp,
    SceneCv2,
    TextOp,
    overlay_scale,
    put_text,
    text_size,
)
from openvrcardboard.protocol import DeviceId
from openvrcardboard.types import Pose

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV aruco module is required for overlay tests", allow_module_level=True)

from openvrcardboard.synthetic import SyntheticScene  # noqa: E402

RGB_FALLBACK_COLORS = ((40, 40, 240), (40, 220, 40), (240, 160, 40))


class _CvRecorder:
    """Transparent cv2 proxy that records draw calls for assertions."""

    def __init__(self, real):
        self._real = real
        self.calls = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def _record(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))
        return getattr(self._real, name)(*args, **kwargs)

    def line(self, *args, **kwargs):
        return self._record("line", args, kwargs)

    def arrowedLine(self, *args, **kwargs):
        return self._record("arrowedLine", args, kwargs)

    def circle(self, *args, **kwargs):
        return self._record("circle", args, kwargs)

    def rectangle(self, *args, **kwargs):
        return self._record("rectangle", args, kwargs)

    def putText(self, *args, **kwargs):
        return self._record("putText", args, kwargs)

    def polylines(self, *args, **kwargs):
        return self._record("polylines", args, kwargs)


def _setup():
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(1280, 720, boards=boards)
    scene.camera_position = np.array([0.0, 1.20, -2.00], dtype=np.float64)
    tracker = BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=boards,
        dictionary=config.camera.dictionary,
        max_reprojection_error=config.camera.max_reprojection_error,
    )
    marker_devices = {
        int(config.tracking.hmd_marker_id): int(DeviceId.HMD),
        int(config.tracking.left_marker_id): int(DeviceId.LEFT),
        int(config.tracking.right_marker_id): int(DeviceId.RIGHT),
    }
    return scene, tracker, boards, config, marker_devices


def _recording_draw(tracker, frame, detections, previews, marker_devices):
    recorder = _CvRecorder(tracker._load_cv2())
    previous = tracker._cv2
    tracker._cv2 = recorder
    try:
        tracker.draw(
            frame,
            detections,
            now=0.0,
            driver_poses=previews,
            marker_devices=marker_devices,
        )
    finally:
        tracker._cv2 = previous
    return recorder


def _lines_with_color(recorder, color):
    """Non-legend line calls of one colour."""
    result = []
    for name, args, _kwargs in recorder.calls:
        if name != "line" or args[3] != color:
            continue
        start, end = args[1], args[2]
        if max(start[0], end[0]) < 320 and max(start[1], end[1]) < 120:
            continue
        result.append(args)
    return result


def _texts(recorder):
    return [args[1] for name, args, _kwargs in recorder.calls if name == "putText"]


def _preview(
    position,
    rotation=IDENTITY,
    *,
    device_id=DeviceId.HMD,
    source="markers",
    valid=True,
    stale=False,
    prediction_ms=35.0,
    horizon_ms=None,
):
    pose = Pose(
        position=np.asarray(position, dtype=np.float64).copy(),
        rotation=normalize(rotation),
        timestamp=0.0,
        valid=valid,
        source=source,
    )
    return DriverPosePreview(
        device_id=int(device_id),
        pose=pose,
        source=source,
        prediction_ms=float(prediction_ms),
        age_ms=10.0,
        horizon_ms=float(prediction_ms if horizon_ms is None else horizon_ms),
        stale=bool(stale),
    )


def test_draw_shows_raw_detections_and_driver_pose_in_distinct_colors():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    assert set(detections) == {0, 5, 10}
    previews = {
        marker_devices[marker_id]: _preview(
            detections[marker_id].raw_position,
            detections[marker_id].raw_rotation,
            device_id=device_id,
        )
        for marker_id, device_id in marker_devices.items()
    }
    recorder = _recording_draw(tracker, frame, detections, previews, marker_devices)

    # Every board keeps its amber raw axes; each device also has a cyan driver
    # triad at the same pose because both poses match within the strong
    # threshold.
    assert len(_lines_with_color(recorder, RAW_AXIS_COLOR)) >= 9
    driver_lines = _lines_with_color(recorder, DRIVER_AXIS_COLOR)
    assert len(driver_lines) == 9
    assert all(args[4] == 2 for args in driver_lines)
    assert not [c for c in recorder.calls if c[0] == "arrowedLine"]
    assert not _lines_with_color(recorder, STRONG_DIFF_COLOR)

    texts = _texts(recorder)
    assert any("DRIVER HMD markers +35ms" in text for text in texts)
    assert any("d=" in text and "a=" in text for text in texts)
    assert any("RAW current detection" in text for text in texts)
    assert any("DRIVER smooth+predict +35 ms" in text for text in texts)
    # Board outlines and detected marker corners are still drawn.
    outline_calls = [
        args
        for name, args, _kwargs in recorder.calls
        if name == "polylines" and args[3] == BOARD_OUTLINE_COLOR
    ]
    assert outline_calls
    assert any(
        name == "polylines" and args[3] == CORNER_INLIER_COLOR
        for name, args, _kwargs in recorder.calls
    )


def test_detection_timestamps_reject_nonfinite_and_negative_values():
    scene, tracker, _boards, _config, _marker_devices = _setup()
    frame = scene.render(0.0).copy()
    assert set(tracker.detect(frame, timestamp=0.0)) == {0, 5, 10}
    for bad in (float("nan"), float("inf"), -5.0):
        detections = tracker.detect(frame, timestamp=bad)
        assert set(detections) == {0, 5, 10}
        assert all(
            math.isfinite(detection.capture_time)
            and detection.capture_time >= 0.0
            for detection in detections.values()
        )
    prepared = tracker._prepare_detection(frame, timestamp=0.0)
    assert prepared is not None
    prepared.capture_time = float("nan")
    detections = tracker._finish_detection(prepared)
    assert set(detections) == {0, 5, 10}
    assert all(
        math.isfinite(detection.capture_time)
        and detection.capture_time >= 0.0
        for detection in detections.values()
    )


def test_draw_uses_detection_corners_not_a_newer_last_estimate():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    assert "hmd" in tracker._last_estimates
    # Simulate the tracking thread solving a newer frame while preview is
    # still rendering this one.  The shared newest estimate used to leak its
    # corners into the older preview frame.
    tracker._last_estimates["hmd"].corners = {
        0: np.full((4, 2), 9999.0, dtype=np.float64)
    }
    recorder = _recording_draw(tracker, frame, detections, None, marker_devices)
    corner_polylines = [
        args[1]
        for name, args, _kwargs in recorder.calls
        if name == "polylines" and args[3] == CORNER_INLIER_COLOR
    ]
    assert corner_polylines
    points = np.concatenate(
        [
            np.asarray(quad, dtype=np.float64).reshape(-1, 2)
            for group in corner_polylines
            for quad in group
        ],
        axis=0,
    )
    assert points.min() >= 0.0
    assert points.max() < 5000.0


def test_draw_strong_difference_uses_magenta_and_connects_central_marker_anchors():
    scene, tracker, boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    hmd = detections[int(DeviceId.HMD)]
    raw_position = np.asarray(hmd.raw_position, dtype=np.float64)
    raw_rotation = normalize(hmd.raw_rotation)
    driver_position = raw_position + np.array(
        [STRONG_DIFF_POSITION_M * 4.0, 0.0, 0.0], dtype=np.float64
    )
    previews = {
        int(DeviceId.HMD): _preview(
            driver_position, raw_rotation, device_id=DeviceId.HMD
        )
    }
    recorder = _recording_draw(tracker, frame, detections, previews, marker_devices)

    strong_lines = _lines_with_color(recorder, STRONG_DIFF_COLOR)
    assert len(strong_lines) >= 3
    assert all(args[4] == 3 for args in strong_lines)

    arrows = [
        args
        for name, args, _ in recorder.calls
        if name == "arrowedLine" and args[3] == STRONG_DIFF_COLOR
    ]
    assert len(arrows) == 1
    arrow = arrows[0]
    board = boards["hmd"]
    expected_raw = tracker._project_play_point(
        tracker._board_anchor_play(board, raw_position, raw_rotation), scene.model
    )
    expected_driver = tracker._project_play_point(
        tracker._board_anchor_play(board, driver_position, raw_rotation), scene.model
    )
    assert expected_raw is not None and expected_driver is not None
    assert tuple(arrow[1]) == expected_raw
    assert tuple(arrow[2]) == expected_driver

    circles = [
        args
        for name, args, _ in recorder.calls
        if name == "circle" and args[3] == STRONG_DIFF_COLOR
    ]
    assert len(circles) == 1
    assert circles[0][1] == expected_driver

    texts = _texts(recorder)
    assert any(text.startswith("STRONG DRIVER HMD") for text in texts)
    assert any("RAW current detection" in text for text in texts)
    # The raw overlay is still present.
    assert len(_lines_with_color(recorder, RAW_AXIS_COLOR)) >= 9


def test_draw_strong_difference_triggers_on_rotation_alone():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    hmd = detections[int(DeviceId.HMD)]
    rotated = normalize(
        multiply_quat(
            from_axis_angle((0.0, 1.0, 0.0), STRONG_DIFF_ANGLE_RAD * 2.0),
            hmd.raw_rotation,
        )
    )
    previews = {
        int(DeviceId.HMD): _preview(
            hmd.raw_position, rotated, device_id=DeviceId.HMD
        )
    }
    recorder = _recording_draw(tracker, frame, detections, previews, marker_devices)
    assert len(_lines_with_color(recorder, STRONG_DIFF_COLOR)) >= 3
    assert any(text.startswith("STRONG DRIVER HMD") for text in _texts(recorder))


def test_draw_stale_strong_diff_uses_stale_color_not_magenta():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    hmd = detections[int(DeviceId.HMD)]
    driver_position = np.asarray(hmd.raw_position) + np.array([0.05, 0.0, 0.0])
    previews = {
        int(DeviceId.HMD): _preview(
            driver_position,
            hmd.raw_rotation,
            device_id=DeviceId.HMD,
            stale=True,
        )
    }
    recorder = _recording_draw(tracker, frame, detections, previews, marker_devices)
    assert len(_lines_with_color(recorder, DRIVER_STALE_COLOR)) >= 3
    arrows = [
        args
        for name, args, _ in recorder.calls
        if name == "arrowedLine" and args[3] == DRIVER_STALE_COLOR
    ]
    assert len(arrows) == 1
    circles = [
        args
        for name, args, _ in recorder.calls
        if name == "circle" and args[3] == DRIVER_STALE_COLOR
    ]
    assert len(circles) == 1
    assert not _lines_with_color(recorder, STRONG_DIFF_COLOR)
    assert any("STALE" in text for text in _texts(recorder))


def test_draw_lost_and_non_marker_devices_without_detections():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    hmd_position = np.array([0.0, 1.2, -1.4], dtype=np.float64)
    previews = {
        int(DeviceId.HMD): _preview(
            hmd_position,
            IDENTITY,
            device_id=DeviceId.HMD,
            source="phone",
            prediction_ms=35.0,
        ),
        int(DeviceId.LEFT): _preview(
            (0.4, 1.1, -1.4),
            IDENTITY,
            device_id=DeviceId.LEFT,
            source="markers (lost)",
            valid=False,
        ),
    }
    recorder = _recording_draw(tracker, frame, {}, previews, marker_devices)

    # Generic cyan triad for a phone-sourced HMD plus the legend, even though
    # this frame contained no marker detections at all.
    assert len(_lines_with_color(recorder, DRIVER_AXIS_COLOR)) == 3
    texts = _texts(recorder)
    assert any("DRIVER HMD phone +35ms" in text for text in texts)
    assert any("DRIVER left markers (lost) LOST" in text for text in texts)
    lost_lines = _lines_with_color(recorder, DRIVER_LOST_COLOR)
    assert len(lost_lines) == 2
    assert not _lines_with_color(recorder, RAW_AXIS_COLOR)
    assert any(
        name == "rectangle" and args[3] == (24, 24, 24)
        for name, args, _kwargs in recorder.calls
    )


def test_draw_filtered_rgb_fallback_only_runs_before_any_driver_frame():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    only_hmd = {int(DeviceId.HMD): detections[int(DeviceId.HMD)]}

    # No driver frame published yet: show the smoothed EKF interpolation in RGB
    # alongside the amber raw detection.
    no_driver = _recording_draw(tracker, frame.copy(), only_hmd, None, marker_devices)
    for color in RGB_FALLBACK_COLORS:
        assert len(_lines_with_color(no_driver, color)) == 1
    assert len(_lines_with_color(no_driver, RAW_AXIS_COLOR)) == 3
    assert not any(
        name == "rectangle" and args[3] == (24, 24, 24)
        for name, args, _kwargs in no_driver.calls
    )

    # A published but invalid marker-sourced driver pose shows the lost X; it
    # must not fall back to the RGB filtered triad.
    lost_preview = {
        int(DeviceId.HMD): _preview(
            detections[int(DeviceId.HMD)].raw_position,
            IDENTITY,
            device_id=DeviceId.HMD,
            source="markers (lost)",
            valid=False,
        )
    }
    with_driver = _recording_draw(
        tracker, frame.copy(), only_hmd, lost_preview, marker_devices
    )
    for color in RGB_FALLBACK_COLORS:
        assert _lines_with_color(with_driver, color) == []
    assert len(_lines_with_color(with_driver, RAW_AXIS_COLOR)) == 3
    assert len(_lines_with_color(with_driver, DRIVER_LOST_COLOR)) == 2


def test_draw_empty_preview_map_does_not_draw_legend():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    recorder = _recording_draw(tracker, frame, {}, {}, marker_devices)
    assert recorder.calls == []


def test_draw_reuses_the_reserved_legend_layout(monkeypatch):
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    previews = {
        marker_devices[marker_id]: _preview(
            detections[marker_id].raw_position,
            detections[marker_id].raw_rotation,
            device_id=device_id,
        )
        for marker_id, device_id in marker_devices.items()
    }
    original = tracker._legend_layout
    calls = 0

    def count_layout(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(tracker, "_legend_layout", count_layout)
    recorder = _recording_draw(tracker, frame, detections, previews, marker_devices)
    assert calls == 1
    assert "RAW current detection" in _texts(recorder)


def test_scene_legend_recording_cache_reuses_ops_per_style_and_horizon():
    _scene, tracker, _boards, _config, _marker_devices = _setup()
    style = OverlayStyle(1.0, 1280, 720)
    first_scene = OverlayScene(1280, 720)
    tracker._draw_legend(SceneCv2(first_scene, cv2), None, 35.0, style=style)
    second_scene = OverlayScene(1280, 720)
    tracker._draw_legend(SceneCv2(second_scene, cv2), None, 35.0, style=style)
    assert first_scene.ops
    assert first_scene.ops == second_scene.ops
    assert any(
        "DRIVER smooth+predict +35 ms" in op.text
        for op in first_scene.ops
        if hasattr(op, "text")
    )

    other_scene = OverlayScene(1280, 720)
    tracker._draw_legend(SceneCv2(other_scene, cv2), None, 70.0, style=style)
    assert other_scene.ops != first_scene.ops
    assert any(
        "DRIVER smooth+predict +70 ms" in op.text
        for op in other_scene.ops
        if hasattr(op, "text")
    )


def test_scene_cv2_records_numpy_polyline_groups_as_float_pairs():
    corners = np.array(
        [[[1, 2]], [[3, 4]], [[5, 6]], [[7, 8]]], dtype=np.int32
    )
    floats = np.array(
        [[[10.5, 20.25]], [[30.5, 40.25]], [[50.5, 60.25]], [[70.5, 80.25]]],
        dtype=np.float64,
    )
    groups = [corners, floats]
    scene = OverlayScene(100, 100)
    SceneCv2(scene).polylines(None, groups, True, (1, 2, 3), 2)
    reference_scene = OverlayScene(100, 100)
    nested = [corners.tolist(), floats.tolist()]
    SceneCv2(reference_scene).polylines(None, nested, True, (1, 2, 3), 2)
    assert scene.ops == reference_scene.ops
    assert scene.ops == [
        PolylineOp(
            ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)),
            (1, 2, 3),
            2,
            True,
        ),
        PolylineOp(
            ((10.5, 20.25), (30.5, 40.25), (50.5, 60.25), (70.5, 80.25)),
            (1, 2, 3),
            2,
            True,
        ),
    ]


def test_draw_legend_uses_layout_cache_key_when_supplied(monkeypatch):
    _scene, tracker, _boards, _config, _marker_devices = _setup()
    style = OverlayStyle(1.0, 1280, 720)
    legend = tracker._legend_layout(cv2, style, 35.0)

    def fail_recompute(*_args, **_kwargs):
        raise AssertionError("legend cache key was recomputed")

    monkeypatch.setattr(tracker, "_legend_cache_key", fail_recompute)
    first = OverlayScene(1280, 720)
    tracker._draw_legend(
        SceneCv2(first, cv2), None, 35.0, style=style, legend=legend
    )
    second = OverlayScene(1280, 720)
    tracker._draw_legend(
        SceneCv2(second, cv2), None, 35.0, style=style, legend=legend
    )
    assert first.ops
    assert first.ops == second.ops


def test_scene_draw_groups_outlier_corner_quads_separately():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    hmd = detections[int(DeviceId.HMD)]
    outlier_id = hmd.marker_ids[1]
    hmd.outlier_ids = (outlier_id,)
    expected_outlier = tuple(
        (float(x), float(y))
        for x, y in hmd.corners.astype(np.int32).reshape(-1, 2)[4:8]
    )
    overlay = OverlayScene(1280, 720)
    tracker.draw(
        frame,
        detections,
        now=0.0,
        marker_devices=marker_devices,
        cv2_module=SceneCv2(overlay, cv2),
    )
    outlier_ops = [
        op
        for op in overlay.ops
        if isinstance(op, PolylineOp) and op.color == CORNER_OUTLIER_COLOR
    ]
    assert len(outlier_ops) == 1
    assert outlier_ops[0].closed is True
    assert outlier_ops[0].points == expected_outlier
    inlier_ops = [
        op
        for op in overlay.ops
        if isinstance(op, PolylineOp) and op.color == CORNER_INLIER_COLOR
    ]
    assert inlier_ops
    assert all(len(op.points) == 4 for op in inlier_ops)


def test_scene_draw_ops_match_subclass_recording_fallback():
    class _FallbackScene(SceneCv2):
        pass

    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    previews = {
        marker_devices[marker_id]: _preview(
            detections[marker_id].raw_position,
            detections[marker_id].raw_rotation,
            device_id=device_id,
        )
        for marker_id, device_id in marker_devices.items()
    }

    def record(proxy_type):
        tracker._legend_recording_cache.clear()
        layout = LabelLayout()
        layout.begin_frame(0.0, 1280, 720)
        overlay = OverlayScene(1280, 720)
        tracker.draw(
            frame,
            detections,
            now=0.0,
            driver_poses=previews,
            marker_devices=marker_devices,
            cv2_module=proxy_type(overlay, cv2),
            model=scene.model,
            label_layout=layout,
        )
        return overlay.ops

    exact_ops = record(SceneCv2)
    fallback_ops = record(_FallbackScene)
    assert exact_ops
    assert exact_ops == fallback_ops
    assert any(isinstance(op, LineOp) for op in exact_ops)
    assert any(isinstance(op, PolylineOp) for op in exact_ops)
    assert any(isinstance(op, TextOp) for op in exact_ops)


def test_put_text_scene_fast_path_matches_scene_cv2_put_text():
    style = OverlayStyle(1.0, 320, 240)
    text = "near the edge of the frame"
    scale = 0.72
    thickness = 2
    color = (255, 220, 0)
    metrics = text_size(cv2, text, scale, thickness)
    for origin in ((4.0, 30.0), (310.0, 235.0), (100.0, 80.0)):
        fast_scene = OverlayScene(320, 240)
        recorder = SceneCv2(fast_scene, cv2)
        returned = put_text(
            recorder,
            None,
            text,
            origin,
            color,
            font_scale=scale,
            thickness=thickness,
            style=style,
            size=metrics,
        )
        measured_scene = OverlayScene(320, 240)
        measured = put_text(
            SceneCv2(measured_scene, cv2),
            None,
            text,
            origin,
            color,
            font_scale=scale,
            thickness=thickness,
            style=style,
        )
        assert returned == measured
        assert fast_scene.ops == measured_scene.ops

        reference_scene = OverlayScene(320, 240)
        reference = SceneCv2(reference_scene, cv2)
        width, height, baseline = metrics
        margin = max(1, style.px(1))
        x = min(max(margin, origin[0]), max(margin, style.width - width - margin))
        min_y = min(style.height - margin, height + margin)
        y = min(
            max(min_y, origin[1]),
            max(min_y, style.height - baseline - margin),
        )
        reference.putText(
            None,
            text,
            (int(round(x)), int(round(y))),
            cv2.FONT_HERSHEY_SIMPLEX,
            float(scale),
            color,
            int(thickness),
            cv2.LINE_AA,
        )
        assert fast_scene.ops == reference_scene.ops


class _TextMetrics:
    FONT_HERSHEY_SIMPLEX = 0
    __version__ = ""

    def getTextSize(self, text, font, scale, thickness):
        return (max(1, len(str(text)) * 10), 14, 4)


def _label_rect(origin, text):
    width = max(1, len(text) * 10)
    return (origin[0], origin[1] - 14, origin[0] + width, origin[1] + 4)


def _rects_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def test_label_layout_avoids_overlaps_and_respects_reserved_areas():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 800, 600)
    layout = LabelLayout()
    layout.begin_frame(1.0, 800, 600)
    text = "BOARD HMD TRACKING"
    first = layout.place_text(("a",), (300, 300), text, metrics, style, font_scale=1.0, thickness=2, now=1.0)
    second = layout.place_text(("b",), (302, 302), text, metrics, style, font_scale=1.0, thickness=2, now=1.0)
    assert first == (300, 300)
    assert second != first
    assert not _rects_overlap(_label_rect(first, text), _label_rect(second, text))

    layout.begin_frame(2.0, 800, 600)
    legend = (20, 20, 220, 100)
    layout.reserve(*legend)
    placed = layout.place_text(("c",), (30, 60), text, metrics, style, font_scale=1.0, thickness=2, now=2.0)
    assert not _rects_overlap(_label_rect(placed, text), legend)


def test_label_layout_smooths_fast_anchor_changes_and_settles():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 800, 600)
    layout = LabelLayout()
    text = "BOARD HMD"
    layout.begin_frame(1.0, 800, 600)
    start = layout.place_text(("board",), (100, 100), text, metrics, style, font_scale=0.8, thickness=2, now=1.0)
    assert start == (100, 100)

    dt = 1.0 / 30.0
    stamp = 1.0 + dt
    layout.begin_frame(stamp, 800, 600)
    moved = layout.place_text(("board",), (700, 500), text, metrics, style, font_scale=0.8, thickness=2, now=stamp)
    dx = moved[0] - start[0]
    dy = moved[1] - start[1]
    assert 0 < dx < 60 and 0 < dy < 60
    assert moved[0] < 300 and moved[1] < 300

    # Repeated frames at the new position converge without overshooting.
    origin = moved
    for _ in range(120):
        stamp += dt
        layout.begin_frame(stamp, 800, 600)
        origin = layout.place_text(("board",), (700, 500), text, metrics, style, font_scale=0.8, thickness=2, now=stamp)
    assert origin[0] == pytest.approx(700, abs=3)
    assert origin[1] == pytest.approx(500, abs=3)


def test_label_layout_keeps_its_slot_stable_across_nearby_frames():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 800, 600)
    layout = LabelLayout()
    text = "DRIVER HMD markers +35ms"
    first_frame = None
    side = 0
    for index in range(8):
        stamp = 1.0 + index / 30.0
        layout.begin_frame(stamp, 800, 600)
        first = layout.place_text(("a",), (300, 300), text, metrics, style, font_scale=0.8, thickness=2, now=stamp)
        jitter = 2.0 if index % 2 == 0 else -2.0
        second = layout.place_text(
            ("b",),
            (301 + jitter, 301 - jitter),
            text,
            metrics,
            style,
            font_scale=0.8,
            thickness=2,
            now=stamp,
        )
        assert not _rects_overlap(_label_rect(first, text), _label_rect(second, text))
        if side == 0:
            side = 1 if second[1] > first[1] else -1
        assert (second[1] - first[1]) * side > 10
        if first_frame is not None:
            assert abs(second[1] - first_frame[1]) <= 8
            assert abs(second[0] - first_frame[0]) <= 8
        first_frame = second


def test_label_layout_clamps_edge_candidates_and_keeps_slots_inside_frame():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 240, 160)
    layout = LabelLayout()
    layout.begin_frame(1.0, 240, 160)
    text = "EDGE"
    for corner in ((0, 0), (240, 160)):
        placed = [
            layout.place_text(
                (corner, index),
                corner,
                text,
                metrics,
                style,
                font_scale=1.0,
                thickness=2,
                now=1.0,
            )
            for index in range(3)
        ]
        rects = [_label_rect(origin, text) for origin in placed]
        for rect in rects:
            assert rect[0] >= 1
            assert rect[1] >= 1
            assert rect[2] <= 239
            assert rect[3] <= 159
        for first in range(len(rects)):
            for second in range(first + 1, len(rects)):
                assert not _rects_overlap(rects[first], rects[second])


def test_label_layout_ignores_non_finite_anchors_without_freezing():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 800, 600)
    layout = LabelLayout()
    text = "BOARD HMD"
    layout.begin_frame(1.0, 800, 600)
    first = layout.place_text(
        ("board",),
        (float("nan"), float("inf")),
        text,
        metrics,
        style,
        font_scale=0.8,
        thickness=2,
        now=1.0,
    )
    assert 0 <= first[0] < 800
    assert 0 <= first[1] < 600

    stamp = 1.0 + 1.0 / 30.0
    layout.begin_frame(stamp, 800, 600)
    moved = layout.place_text(
        ("board",),
        (500, 300),
        text,
        metrics,
        style,
        font_scale=0.8,
        thickness=2,
        now=stamp,
    )
    assert moved[0] > first[0]

    for _ in range(120):
        stamp += 1.0 / 30.0
        layout.begin_frame(stamp, 800, 600)
        settled = layout.place_text(
            ("board",),
            (500, 300),
            text,
            metrics,
            style,
            font_scale=0.8,
            thickness=2,
            now=stamp,
        )
    assert settled[0] == pytest.approx(500, abs=3)
    assert settled[1] == pytest.approx(300, abs=3)


def test_overlay_scale_is_resolution_aware_and_text_stays_in_bounds():
    assert overlay_scale(1280, 720) == pytest.approx(1.0)
    assert overlay_scale(640, 360) == pytest.approx(1.0)
    assert overlay_scale(1920, 1080) == pytest.approx(1.5)
    assert overlay_scale(3840, 2160) == pytest.approx(3.0)
    assert overlay_scale(7680, 4320) == pytest.approx(3.0)
    style = OverlayStyle.for_frame(np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert style.px(2) == 3
    assert style.font(0.5) == pytest.approx(0.75)

    # Helper text placed near the bottom-right corner is pulled back inside
    # the frame instead of being clipped or disappearing.
    text = "a long readable helper label"
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    small = OverlayStyle(1.0, 320, 240)
    x, y = put_text(
        cv2,
        frame,
        text,
        (319, 239),
        (255, 255, 255),
        font_scale=0.8,
        thickness=2,
        style=small,
    )
    width, _height, baseline = text_size(cv2, text, 0.8, 2)
    assert 1 <= x and x + width <= 320 - 1
    assert y <= 240 - baseline - 1
    assert frame.any()


def test_mirrored_text_queue_keeps_upright_glyphs_at_mirrored_position():
    frame = np.zeros((80, 240, 3), dtype=np.uint8)
    queue = MirroredTextCv2(cv2)
    text = "DRIVER HMD +35ms"
    scale = 0.7
    thickness = 2
    color = (255, 220, 0)
    origin = (20, 45)

    # Shapes pass through immediately so the later image flip mirrors them.
    queue.line(frame, (0, 10), (40, 10), (0, 255, 0), 1)
    assert frame.any()
    before_shapes = frame.copy()

    queue.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    # Text is deferred until the frame has been flipped.
    assert np.array_equal(frame, before_shapes)

    mirrored = cv2.flip(frame, 1)
    queue.replay(mirrored)
    assert queue._pending == []

    width, _height, _baseline = text_size(cv2, text, scale, thickness)
    expected = np.zeros_like(frame)
    cv2.putText(
        expected,
        text,
        (239 - origin[0] - width, origin[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    # The glyphs sit at the mirrored location, upright.
    text_only = mirrored[20:60, :]
    expected_only = expected[20:60, :]
    assert np.array_equal(text_only, expected_only)
    # The old whole-frame flip mirrored the glyphs themselves horizontally.
    old_flip = np.zeros_like(frame)
    cv2.putText(
        old_flip,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    old_flip = cv2.flip(old_flip, 1)
    assert not np.array_equal(text_only, old_flip[20:60, :])


def test_mirrored_legend_is_cached_and_its_text_stays_upright():
    _scene, tracker, _boards, _config, _markers = _setup()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    style = OverlayStyle.for_frame(frame)
    queue = MirroredTextCv2(cv2)
    annotated = frame.copy()
    tracker._draw_legend(queue, annotated, 35.0, style=style)
    # The mirrored legend is rendered into a cached patch, so no text is
    # deferred per frame and the geometry is pre-flipped for the pipeline.
    assert queue._pending == []
    assert not np.array_equal(annotated, frame)
    second = frame.copy()
    tracker._draw_legend(queue, second, 35.0, style=style)
    assert np.array_equal(annotated, second)

    mirrored = cv2.flip(annotated, 1)
    ys, xs = np.where(np.any(mirrored != 0, axis=2))
    assert ys.size > 0
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())
    # The legend moved to the mirrored top-right corner.
    assert left > style.width // 2
    assert top == style.px(2)
    assert right == style.width - 1 - style.px(2)

    # Recreate the upright first-row legend text at its final mirrored layout.
    font_scale = style.font(0.72)
    thickness = max(2, style.px(2))
    padding = style.px(7)
    swatch = style.px(18)
    gap = style.px(7)
    rows = (
        "RAW current detection",
        "DRIVER smooth+predict +35 ms",
        f"STRONG diff >= {STRONG_DIFF_POSITION_M * 1000:.0f} mm / "
        f"{math.degrees(STRONG_DIFF_ANGLE_RAD):.1f} deg",
    )
    text_height = max(
        text_size(cv2, text, font_scale, thickness)[1] for text in rows
    )
    first_width = text_size(cv2, rows[0], font_scale, thickness)[0]
    text_x = right - padding - swatch - gap - first_width
    text_y = top + padding + text_height
    text_layer = np.zeros_like(frame)
    cv2.putText(
        text_layer,
        rows[0],
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        RAW_AXIS_COLOR,
        thickness,
        cv2.LINE_AA,
    )
    mask = np.any(text_layer != 0, axis=2)
    assert mask.any()
    expected = frame.copy()
    expected[top : bottom + 1, left : right + 1] = LEGEND_BG_COLOR
    cv2.putText(
        expected,
        rows[0],
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        RAW_AXIS_COLOR,
        thickness,
        cv2.LINE_AA,
    )
    # The first row matches upright glyphs exactly, not the reversed glyphs
    # produced by flipping the whole annotated image.
    assert np.array_equal(mirrored[mask], expected[mask])


def test_marker_overlay_text_grows_with_1080p_resolution():
    scene, tracker, _boards, _config, marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    previews = {
        marker_devices[int(DeviceId.HMD)]: _preview(
            detections[int(DeviceId.HMD)].raw_position,
            detections[int(DeviceId.HMD)].raw_rotation,
            device_id=DeviceId.HMD,
        )
    }
    small = _recording_draw(tracker, frame.copy(), detections, previews, marker_devices)
    large_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    large = _recording_draw(tracker, large_frame, detections, previews, marker_devices)

    def legend_call(recorder):
        for name, args, _kwargs in recorder.calls:
            if name == "putText" and args[1].startswith("RAW current detection"):
                return args
        raise AssertionError("legend text was not drawn")

    small_legend = legend_call(small)
    large_legend = legend_call(large)
    assert small_legend[4] == pytest.approx(0.72)
    assert large_legend[4] == pytest.approx(0.72 * 1.5)
    assert small_legend[6] >= 2
    assert large_legend[6] > small_legend[6]

    # The board labels are readable (not 0.36-0.42 as before) at 720p and
    # scale proportionally at 1080p.
    small_scales = [
        args[4]
        for name, args, _kwargs in small.calls
        if name == "putText" and "TRACKING" in args[1]
    ]
    large_scales = [
        args[4]
        for name, args, _kwargs in large.calls
        if name == "putText" and "TRACKING" in args[1]
    ]
    assert small_scales
    assert min(small_scales) >= 0.7
    assert large_scales
    assert min(large_scales) / min(small_scales) == pytest.approx(1.5)


def multiply_quat(a, b):
    from openvrcardboard.mathutil import multiply

    return multiply(a, b)


def test_composed_frame_used_for_driver_previews_does_not_leak_offsets():
    # Preview evaluation copies poses before extrapolating, so the shared
    # composed frame stays untouched for the 250 Hz driver link.
    position = np.array([0.1, 1.6, -0.4], dtype=np.float64)
    pose = Pose(
        position=position,
        rotation=IDENTITY.copy(),
        velocity=np.array([1.0, 0.0, 0.0]),
        timestamp=10.0,
    )
    frame = ComposedFrame(hmd=pose, sources={"hmd": "markers"})
    from openvrcardboard.fusion import build_driver_previews

    previews = build_driver_previews(frame, 10.0, 10.02, 35.0)
    assert previews[int(DeviceId.HMD)].pose.position[0] == pytest.approx(0.155)
    assert pose.position[0] == pytest.approx(0.1)
    assert math.isfinite(previews[int(DeviceId.HMD)].pose.position[1])


def test_label_layout_ignores_malformed_timestamps():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 800, 600)
    layout = LabelLayout()
    layout.begin_frame(1.0, 800, 600)
    layout.place_text(
        ("a",), (300, 300), "label", metrics, style,
        font_scale=1.0, thickness=2, now=1.0,
    )
    for bad in ("bad", None, float("nan"), 10**400):
        layout.begin_frame(bad, 800, 600)
        origin = layout.place_text(
            ("a",), (340, 360), "label", metrics, style,
            font_scale=1.0, thickness=2, now=bad,
        )
        assert all(math.isfinite(value) for value in origin)


def _reference_place_block(
    layout,
    key,
    anchor,
    lines,
    cv2,
    style,
    *,
    now=None,
    gap=None,
):
    """Unpruned copy of the placement scoring loop used as a parity oracle."""
    if not lines:
        return []
    if now is None:
        stamp = layout._now
    else:
        try:
            stamp = float(now)
        except (TypeError, ValueError, OverflowError):
            stamp = float("nan")
        if not math.isfinite(stamp):
            stamp = layout._now
    width = layout._width or int(style.width)
    height = layout._height or int(style.height)
    margin = max(1.0, float(style.px(1)))
    pad = max(1.0, float(style.px(2)))
    spacing = max(pad, float(style.px(4))) if gap is None else max(0.0, float(gap))
    sizes = [text_size(cv2, line.text, line.font_scale, line.thickness) for line in lines]
    box_width = max(size[0] for size in sizes)
    box_top = min(line.dy - size[1] for line, size in zip(lines, sizes))
    box_bottom = max(line.dy + size[2] for line, size in zip(lines, sizes))
    box_height = max(1.0, float(box_bottom - box_top))
    state = layout._states.get(key)
    raw_x = float(anchor[0])
    raw_y = float(anchor[1])
    if not math.isfinite(raw_x):
        raw_x = float(state.anchor[0]) if state is not None else margin
    if not math.isfinite(raw_y):
        raw_y = float(state.anchor[1]) if state is not None else margin
    if state is None:
        smooth_x, smooth_y = raw_x, raw_y
        previous_offset = (0.0, 0.0)
    else:
        dt = stamp - state.timestamp
        if not math.isfinite(dt) or dt <= 0.0:
            smooth_x, smooth_y = state.anchor
        else:
            dt_eff = min(dt, 0.25)
            alpha = 1.0 - math.exp(-dt_eff / layout.SMOOTHING_S)
            target_x = state.anchor[0] + (raw_x - state.anchor[0]) * alpha
            target_y = state.anchor[1] + (raw_y - state.anchor[1]) * alpha
            step_x = target_x - state.anchor[0]
            step_y = target_y - state.anchor[1]
            step_length = math.hypot(step_x, step_y)
            max_step = layout.MAX_SPEED_PX * max(0.25, float(style.scale)) * dt_eff
            if step_length > max_step > 0.0:
                factor = max_step / step_length
                step_x *= factor
                step_y *= factor
            smooth_x = state.anchor[0] + step_x
            smooth_y = state.anchor[1] + step_y
        previous_offset = state.offset
    max_left = max(margin, width - box_width - margin)
    max_top = max(margin, height - box_height - margin)
    base_left = min(max(margin, smooth_x), max_left)
    base_top = min(max(margin, smooth_y + box_top), max_top)
    horizontal = max(1.0, box_width + spacing)
    vertical = max(1.0, box_height + spacing)
    small_step = max(spacing * 2.0, box_height * 0.5)
    candidates = [previous_offset, (0.0, 0.0)]
    for step_i, step_j in OVERLAY_RING_OFFSETS:
        candidates.append((step_i * horizontal, step_j * vertical))
    candidates.extend(
        (
            (0.0, small_step),
            (0.0, -small_step),
            (0.0, 2.0 * small_step),
            (0.0, -2.0 * small_step),
        )
    )
    offsets = []
    seen = set()
    for ox, oy in candidates:
        marker_key = (int(round(ox * 4.0)), int(round(oy * 4.0)))
        if marker_key not in seen:
            seen.add(marker_key)
            offsets.append((ox, oy))
    switch_penalty = max(24.0, float(style.px(18))) + 0.15 * min(
        float(box_width), 260.0 * max(0.25, float(style.scale))
    )
    best_score = float("inf")
    best_left = base_left
    best_top = base_top
    previous_x, previous_y = previous_offset
    for ox, oy in offsets:
        left = min(max(margin, base_left + ox), max_left)
        top = min(max(margin, base_top + oy), max_top)
        right = left + box_width
        bottom = top + box_height
        overlap = 0.0
        for occ_left, occ_top, occ_right, occ_bottom in layout._occupied:
            occ_left_edge = occ_left - pad
            occ_right_edge = occ_right + pad
            if right <= occ_left_edge or left >= occ_right_edge:
                continue
            occ_top_edge = occ_top - pad
            occ_bottom_edge = occ_bottom + pad
            if bottom <= occ_top_edge or top >= occ_bottom_edge:
                continue
            ix = min(right, occ_right_edge) - max(left, occ_left_edge)
            iy = min(bottom, occ_bottom_edge) - max(top, occ_top_edge)
            overlap += ix * iy
        distance = math.hypot(left - base_left, top - base_top)
        switched = (
            ox - previous_x > 0.25
            or previous_x - ox > 0.25
            or oy - previous_y > 0.25
            or previous_y - oy > 0.25
        )
        score = overlap * 1_000_000.0 + distance + (switch_penalty if switched else 0.0)
        if score < best_score - 1e-6:
            best_score = score
            best_left = left
            best_top = top
    return [
        (int(round(best_left)), int(round(best_top - box_top + line.dy)))
        for line in lines
    ]


OVERLAY_RING_OFFSETS = tuple(
    (i, j)
    for ring in range(1, 3)
    for i in range(-ring, ring + 1)
    for j in range(-ring, ring + 1)
    if max(abs(i), abs(j)) == ring
)


def test_label_layout_matches_unpruned_reference_placements():
    metrics = _TextMetrics()
    rng = random.Random(20261229)
    for trial in range(18):
        width = rng.choice((240, 640, 800, 1280))
        height = rng.choice((160, 360, 600, 720))
        scale = rng.choice((0.75, 1.0, 1.5))
        style = OverlayStyle(scale, width, height)
        layout = LabelLayout()
        layout.begin_frame(0.0, width, height)
        for frame in range(5):
            stamp = 0.25 + frame * rng.choice((0.0, 1.0 / 30.0, 1.0 / 60.0))
            layout.begin_frame(stamp, width, height)
            for _ in range(rng.randrange(0, 3)):
                x = rng.uniform(-40.0, width + 40.0)
                y = rng.uniform(-40.0, height + 40.0)
                layout.reserve(
                    x,
                    y,
                    x + rng.uniform(5.0, width / 2.0),
                    y + rng.uniform(5.0, height / 2.0),
                )
            for block in range(rng.randrange(1, 5)):
                key = ("random", trial, block)
                lines = [
                    LabelLine(
                        "x" * rng.randrange(1, 28),
                        rng.choice((0.5, 0.75, 1.0)),
                        rng.choice((1, 2)),
                        (255, 255, 255),
                        row * rng.choice((12.0, 16.0)),
                    )
                    for row in range(rng.randrange(1, 4))
                ]
                anchor = (
                    rng.choice(
                        (
                            -15.0,
                            0.0,
                            width * 0.5,
                            float(width + 20),
                            rng.uniform(0.0, width),
                            float("nan"),
                        )
                    ),
                    rng.choice(
                        (
                            -15.0,
                            0.0,
                            height * 0.5,
                            float(height + 20),
                            rng.uniform(0.0, height),
                            float("inf"),
                        )
                    ),
                )
                gap = rng.choice((None, 0.0, 3.0))
                now = stamp if rng.random() < 0.8 else stamp + 0.05
                expected = _reference_place_block(
                    layout,
                    key,
                    anchor,
                    lines,
                    metrics,
                    style,
                    now=now,
                    gap=gap,
                )
                actual = layout.place_block(
                    key,
                    anchor,
                    lines,
                    metrics,
                    style,
                    now=now,
                    gap=gap,
                )
                assert actual == expected


def test_place_block_accepts_precomputed_text_metrics():
    metrics = _TextMetrics()
    style = OverlayStyle(1.0, 800, 600)
    lines = (
        LabelLine("HMD TRACKING n=5 err=0.3px conf=0.95", 0.78, 2, (255, 240, 180)),
        LabelLine("d=1.50m sp=1.2mm sq=50deg", 0.72, 2, (220, 220, 220), 25.0),
    )
    default_layout = LabelLayout()
    sized_layout = LabelLayout()
    for layout in (default_layout, sized_layout):
        layout.begin_frame(1.0, 800, 600)
        layout.reserve(2.0, 2.0, 260.0, 80.0)
    sizes = [text_size(metrics, line.text, line.font_scale, line.thickness) for line in lines]
    expected = default_layout.place_block(
        ("board", "hmd"), (300.0, 300.0), lines, metrics, style, now=1.0
    )
    actual = sized_layout.place_block(
        ("board", "hmd"),
        (300.0, 300.0),
        lines,
        metrics,
        style,
        now=1.0,
        sizes=sizes,
    )
    assert actual == expected


def test_project_board_debug_pinhole_matches_numpy_reference():
    scene, tracker, _boards, _config, _marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = sorted(
        tracker.detect(frame, timestamp=0.0).values(), key=lambda d: d.marker_id
    )
    detection = detections[0]
    board = tracker.boards[detection.board]
    model = CameraModel(1280, 720, 900.0, 910.0, 640.0, 360.0)
    position = np.asarray(detection.raw_position, dtype=np.float64)
    rotation = normalize(np.asarray(detection.raw_rotation, dtype=np.float64))
    expected_outline = tracker._project_board_outline(board, position, rotation, model)
    assert expected_outline.any()
    matrix = to_matrix(multiply(rotation, board.object_quaternion))
    origin = position + rotate(rotation, board.object_offset)
    axis_points = tracker._axis_points[board.name] @ matrix.T + origin
    expected_axes = tracker._project_play_points(axis_points, model)
    assert expected_axes is not None
    extra_point = origin + matrix @ np.array([0.02, 0.03, 0.0])
    expected_extra = tracker._project_play_points(extra_point.reshape(1, 3), model)
    assert expected_extra is not None

    outline, triads, extras = tracker._project_board_debug(
        board,
        (position, rotation),
        [(position, rotation), (position, rotation)],
        [None, extra_point],
        model,
    )
    assert np.allclose(outline, expected_outline, rtol=0.0, atol=1e-9)
    expected_triad = [
        (int(round(float(point[0]))), int(round(float(point[1]))))
        for point in expected_axes
    ]
    assert triads == [expected_triad, expected_triad]
    assert extras == [
        None,
        (
            int(round(float(expected_extra[0, 0]))),
            int(round(float(expected_extra[0, 1]))),
        ),
    ]


def test_project_board_debug_failure_returns_empty_arrays():
    scene, tracker, _boards, _config, _marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = sorted(
        tracker.detect(frame, timestamp=0.0).values(), key=lambda d: d.marker_id
    )
    board = tracker.boards[detections[0].board]
    model = CameraModel(1280, 720, 900.0, 910.0, 640.0, 360.0)
    behind = tracker.camera_position + tracker._camera_inv_matrix.T @ np.array(
        [0.0, 0.0, -10.0]
    )
    rotation = normalize(np.asarray(detections[0].raw_rotation))
    outline, triads, extras = tracker._project_board_debug(
        board,
        (behind, rotation),
        [(behind, rotation), (behind, rotation)],
        [None, np.asarray(behind, dtype=np.float64)],
        model,
    )
    assert outline.shape == (4, 2)
    assert not outline.any()
    assert triads == [None, None]
    assert extras == [None, None]


def test_scene_cv2_polyline_fast_paths_match_flattened_reference():
    cases = (
        np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int32),
        np.array(
            [[1.5, 2.5], [3.5, 4.5], [5.5, 6.5], [7.5, 8.5]], dtype=np.float64
        ),
        np.array([[1.25, 2.5], [3.75, 5.0]], dtype=np.float32),
        np.arange(12, dtype=np.float64).reshape(3, 4),
        np.arange(16, dtype=np.float64).reshape(4, 4)[:, ::2],
        np.arange(8, dtype=np.float64),
        np.arange(8, dtype=np.float64).reshape(2, 2, 2),
    )
    for array in cases:
        scene = OverlayScene(100, 100)
        SceneCv2(scene).polylines(None, array, True, (1, 2, 3), 2)
        expected = tuple(
            (float(x), float(y))
            for x, y in np.asarray(array).reshape(-1, 2).tolist()
        )
        assert scene.ops == [PolylineOp(expected, (1, 2, 3), 2, True)]
        assert all(
            type(value) is float
            for point in scene.ops[0].points
            for value in point
        )


def test_scene_cv2_polyline_noncontiguous_signed_zero_and_subclass():
    class QuadArray(np.ndarray):
        pass

    base = np.arange(64, dtype=np.float64).reshape(8, 8)
    noncontiguous = base[::2, ::2][:4, :2]
    assert noncontiguous.shape == (4, 2)
    assert not noncontiguous.flags.c_contiguous
    subclass = np.array(
        [[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float64
    ).view(QuadArray)
    for array in (noncontiguous, subclass):
        scene = OverlayScene(100, 100)
        SceneCv2(scene).polylines(None, array, True, (1, 2, 3), 2)
        expected = tuple(
            (float(x), float(y))
            for x, y in np.asarray(array).reshape(-1, 2).tolist()
        )
        assert scene.ops == [PolylineOp(expected, (1, 2, 3), 2, True)]

    signed = np.array(
        [[-0.0, 0.0], [1.0, -0.0], [2.0, 3.0], [4.0, 5.0]],
        dtype=np.float64,
    )
    scene = OverlayScene(100, 100)
    SceneCv2(scene).polylines(None, signed, True, (1, 2, 3), 2)
    points = scene.ops[0].points
    assert all(type(value) is float for point in points for value in point)
    assert math.copysign(1.0, points[0][0]) == -1.0
    assert math.copysign(1.0, points[0][1]) == 1.0
    assert math.copysign(1.0, points[1][1]) == -1.0
    assert points[1][0] == 1.0


def test_normalized_quaternion_tuple_fast_paths_match_scalar_reference():
    def reference(q):
        x = float(q[0])
        y = float(q[1])
        z = float(q[2])
        w = float(q[3])
        length = math.sqrt(x * x + y * y + z * z + w * w)
        if not math.isfinite(length) or length < 1e-12:
            return (0.0, 0.0, 0.0, 1.0)
        inverse = 1.0 / length
        return (x * inverse, y * inverse, z * inverse, w * inverse)

    cases = (
        np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float64),
        np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32),
        np.array([1, 2, 3, 4], dtype=np.int64),
        (0.1, -0.2, 0.3, 0.4),
        [0.1, -0.2, 0.3, 0.4],
        np.zeros(4, dtype=np.float64),
        np.array([float("nan"), 0.0, 0.0, 1.0], dtype=np.float64),
        np.array([float("inf"), 0.0, 0.0, 1.0], dtype=np.float64),
        np.array([1e308, 1e308, 0.0, 0.0], dtype=np.float64),
    )
    for q in cases:
        assert markers_module._normalized_quaternion_tuple(q) == reference(q)


def test_draw_label_centroid_fast_path_and_fallback_match_numpy_reference():
    scene, tracker, _boards, _config, _marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    marker_id, detection = next(iter(detections.items()))
    style = OverlayStyle.for_frame(frame)

    def origin_for(corners):
        detection.corners = corners
        recorder = _CvRecorder(tracker._load_cv2())
        previous = tracker._cv2
        tracker._cv2 = recorder
        try:
            tracker.draw(
                frame,
                {marker_id: detection},
                now=0.0,
                marker_devices={marker_id: int(DeviceId.HMD)},
                label_layout=LabelLayout(),
            )
        finally:
            tracker._cv2 = previous
        calls = [
            args
            for name, args, _kwargs in recorder.calls
            if name == "putText" and str(args[1]).startswith(f"{detection.board} ")
        ]
        assert len(calls) == 1
        return calls[0][2]

    def expected_origin(corners):
        values = np.asarray(corners)
        centre = np.add.reduce(values, axis=0) / len(values)
        return (int(centre[0]) + style.px(6), int(centre[1]) - style.px(8))

    points = np.array(
        [[500.1, 300.2], [501.3, 301.4], [502.5, 302.6], [503.7, 303.8]],
        dtype=np.float64,
    )
    assert origin_for(points.copy()) == expected_origin(points)
    assert origin_for(points.astype(np.float32)) == expected_origin(
        points.astype(np.float32)
    )
    assert origin_for(points.astype(object)) == expected_origin(points)

    # With no detected corners the label falls back to the projected board
    # outline, which also uses the float64 scalar path.
    detection.corners = np.empty((0, 2), dtype=np.float64)
    outline_origin = origin_for(detection.corners)
    assert outline_origin == expected_origin(detection.board_corners)


def test_text_size_cache_and_scene_proxy_metadata(monkeypatch):
    class CountingCv2:
        FONT_HERSHEY_SIMPLEX = 1
        __version__ = "test-version"

        def __init__(self):
            self.calls = []

        def getTextSize(self, text, font, scale, thickness):
            self.calls.append((text, font, scale, thickness))
            return ((len(str(text)) * 7, 13), 4)

    backend = CountingCv2()
    monkeypatch.setattr(overlay_module, "_TEXT_SIZE_CACHE", {})
    monkeypatch.setattr(overlay_module, "_TEXT_SIZE_CACHE_MAX", 2)

    assert text_size(backend, "Aa", 0.5, 1) == (14, 13, 4)
    assert text_size(backend, "Aa", 0.5000001, 1) == (14, 13, 4)
    assert len(backend.calls) == 1

    # SceneCv2 forwards the same font and version metadata, so it shares
    # measurements with the real module instead of measuring again.
    proxy = SceneCv2(OverlayScene(100, 100), backend)
    assert text_size(proxy, "Aa", 0.5, 1) == (14, 13, 4)
    assert len(backend.calls) == 1

    assert text_size(backend, "Bb", 0.5, 1) == (14, 13, 4)
    assert len(overlay_module._TEXT_SIZE_CACHE) == 2
    assert text_size(backend, "Cc", 0.5, 1) == (14, 13, 4)
    assert len(overlay_module._TEXT_SIZE_CACHE) == 2
    # Bounded FIFO eviction keeps the cache small while still returning the
    # same deterministic fallback/measurement results.
    assert text_size(backend, "Aa", 0.5, 1) == (14, 13, 4)
    assert len(backend.calls) == 4

    offline_scene = SceneCv2(OverlayScene(100, 100))
    assert text_size(offline_scene, "xyz", 0.5, 1) == (18, 15, 3)


def test_put_text_explicit_margin_and_rounding_match_reference():
    style = OverlayStyle(1.5, 640, 360)
    text = "edge label"
    scale = 0.72
    thickness = 2
    color = (255, 220, 0)
    metrics = text_size(cv2, text, scale, thickness)
    width, height, baseline = metrics
    for margin in (style.px(1), 5):
        for origin in ((0.4, 40.5), (639.5, 359.5), (100.0, 80.0)):
            actual_scene = OverlayScene(640, 360)
            returned = put_text(
                SceneCv2(actual_scene, cv2),
                None,
                text,
                origin,
                color,
                font_scale=scale,
                thickness=thickness,
                style=style,
                size=metrics,
                margin=margin,
            )
            x = min(
                max(margin, origin[0]),
                max(margin, style.width - width - margin),
            )
            min_y = min(style.height - margin, height + margin)
            y = min(
                max(min_y, origin[1]),
                max(min_y, style.height - baseline - margin),
            )
            assert returned == (round(x), round(y))
            assert actual_scene.ops == [
                TextOp(
                    text,
                    (float(round(x)), float(round(y))),
                    float(scale),
                    color,
                    thickness,
                    width,
                )
            ]


def test_put_text_clamps_nonfinite_origins_like_builtin_bounds():
    style = OverlayStyle(1.5, 640, 360)
    text = "edge label"
    scale = 0.72
    thickness = 2
    color = (255, 220, 0)
    metrics = text_size(cv2, text, scale, thickness)
    width, height, baseline = metrics
    margin = style.px(1)
    max_x = max(margin, style.width - width - margin)
    min_y = min(style.height - margin, height + margin)
    max_y = max(min_y, style.height - baseline - margin)
    for origin in (
        (float("nan"), float("nan")),
        (float("inf"), float("inf")),
        (float("-inf"), float("-inf")),
        (float("nan"), float("inf")),
        (float("inf"), float("-inf")),
    ):
        scene = OverlayScene(640, 360)
        returned = put_text(
            SceneCv2(scene, cv2),
            None,
            text,
            origin,
            color,
            font_scale=scale,
            thickness=thickness,
            style=style,
            size=metrics,
            margin=margin,
        )
        x = min(max(margin, origin[0]), max_x)
        y = min(max(min_y, origin[1]), max_y)
        assert returned == (round(x), round(y))
        assert scene.ops == [
            TextOp(
                text,
                (float(round(x)), float(round(y))),
                float(scale),
                color,
                thickness,
                width,
            )
        ]


def test_color_normalization_handles_tuple_fast_paths_and_fallbacks():
    color = (1, 2, 3)
    assert overlay_module._color(color) is color
    assert overlay_module._color((1.9, 2.1, -3.9)) == (1, 2, -3)
    assert overlay_module._color((True, 2.0, 3)) == (1, 2, 3)
    assert overlay_module._color((7,)) == (7, 7, 7)
    assert overlay_module._color(5) == (5, 5, 5)
    assert overlay_module._color(5.9) == (5, 5, 5)
    assert overlay_module._color([4, 5, 6]) == (4, 5, 6)
    assert overlay_module._color((4, 5)) == (4, 4, 4)
    assert overlay_module._color(()) == (0, 0, 0)
    assert overlay_module._color(np.array([2, 3, 4])) == (2, 3, 4)
    assert overlay_module._color((x for x in (8, 9, 10))) == (8, 9, 10)


def test_scene_cv2_direct_op_construction_matches_namedtuple_constructors():
    scene = OverlayScene(320, 240)
    proxy = SceneCv2(scene, cv2)
    proxy.line(None, (1, 2), (3, 4), (5, 6, 7), 2)
    proxy.arrowedLine(None, (1, 2), (3, 4), (5, 6, 7), 3, tipLength=0.25)
    proxy.circle(None, (5, 6), 7, (8, 9, 10), -1)
    proxy.rectangle(None, (1, 2), (3, 4), (5, 6, 7), 1)
    proxy.polylines(
        None, [np.array([[1, 2], [3, 4]], dtype=np.int32)], True, (5, 6, 7), 2
    )
    proxy.putText(
        None, "hi", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (1, 2, 3), 2
    )
    width, _height, _baseline = text_size(proxy, "hi", 0.5, 2)
    assert scene.ops == [
        LineOp((1.0, 2.0), (3.0, 4.0), (5, 6, 7), 2, False, 0.1),
        LineOp((1.0, 2.0), (3.0, 4.0), (5, 6, 7), 3, True, 0.25),
        CircleOp((5.0, 6.0), 7.0, (8, 9, 10), -1),
        RectOp((1.0, 2.0), (3.0, 4.0), (5, 6, 7), 1),
        PolylineOp(((1.0, 2.0), (3.0, 4.0)), (5, 6, 7), 2, True),
        TextOp("hi", (10.0, 20.0), 0.5, (1, 2, 3), 2, width),
    ]


def test_axis_triad_scene_fast_path_matches_generic_recording_fallback():
    class _FallbackScene(SceneCv2):
        pass

    style = OverlayStyle(1.5, 1280, 720)
    points = [(100, 200), (150, 210), (110, 250), (90, 160)]
    for color in (None, (12, 34, 56)):
        fast_scene = OverlayScene(1280, 720)
        markers_module.BoardTracker._paint_axis_triad(
            None, SceneCv2(fast_scene, cv2), None, points, color, 3, style
        )
        fallback_scene = OverlayScene(1280, 720)
        markers_module.BoardTracker._paint_axis_triad(
            None,
            _FallbackScene(fallback_scene, cv2),
            None,
            points,
            color,
            3,
            style,
        )
        assert fast_scene.ops == fallback_scene.ops
        if color is None:
            assert [op.color for op in fast_scene.ops[:3]] == list(
                RGB_FALLBACK_COLORS
            )
            circle = fast_scene.ops[3]
            assert isinstance(circle, CircleOp)
            assert circle.radius == float(max(2, style.px(4)))
            assert circle.color == (255, 255, 255)
            assert circle.thickness == -1
        else:
            assert len(fast_scene.ops) == 3
            assert all(op.color == color for op in fast_scene.ops)
        assert all(
            isinstance(op, LineOp)
            and op.arrow is False
            and op.tip_length == 0.1
            and type(op.start[0]) is float
            for op in fast_scene.ops[:3]
        )


def test_overlay_primitives_and_label_lines_keep_namedtuple_semantics():
    line = LineOp((1.0, 2.0), (3.0, 4.0), (5, 6, 7), 2)
    assert isinstance(line, tuple)
    assert line._fields == (
        "start",
        "end",
        "color",
        "thickness",
        "arrow",
        "tip_length",
    )
    assert line.arrow is False and line.tip_length == 0.1
    assert line == ((1.0, 2.0), (3.0, 4.0), (5, 6, 7), 2, False, 0.1)
    assert hash(line) == hash(((1.0, 2.0), (3.0, 4.0), (5, 6, 7), 2, False, 0.1))
    assert line._replace(thickness=4).thickness == 4
    assert PolylineOp(((1.0, 2.0),), (1, 2, 3), 2).closed is False
    assert CircleOp((1.0, 2.0), 3.0, (1, 2, 3), -1).radius == 3.0
    assert RectOp((1.0, 2.0), (3.0, 4.0), (1, 2, 3), 2).end == (3.0, 4.0)
    assert TextOp("x", (1.0, 2.0), 0.5, (1, 2, 3), 1, 9).width == 9
    label_line = LabelLine("text", 0.8, 2, (1, 2, 3))
    assert isinstance(label_line, tuple)
    assert label_line.dy == 0.0
    assert label_line == ("text", 0.8, 2, (1, 2, 3), 0.0)
    with pytest.raises(AttributeError):
        line.thickness = 3


def test_pose_axis_projection_matches_numpy_reference():
    scene, tracker, _boards, _config, _marker_devices = _setup()
    frame = scene.render(0.0).copy()
    detections = sorted(tracker.detect(frame, timestamp=0.0).values(), key=lambda d: d.marker_id)
    models = (
        None,
        CameraModel(1280, 720, 900.0, 910.0, 640.0, 360.0),
        CameraModel(
            1280,
            720,
            900.0,
            910.0,
            640.0,
            360.0,
            [0.08, -0.05, 0.0, 0.0, 0.01],
        ),
    )
    cv2_module = tracker._load_cv2()
    style = OverlayStyle(1.0, 1280, 720)
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    length = 0.06
    for model_index, model in enumerate(models):
        for index, detection in enumerate(detections):
            position = np.asarray(detection.raw_position, dtype=np.float64) + np.array(
                [0.03 * index, -0.02 * index, 0.15 + 0.05 * model_index]
            )
            rotation = normalize(
                np.asarray(detection.raw_rotation)
                + np.array([0.05 * (index + 1), 0.0, 0.0, 0.0])
            )
            pose = Pose(
                position=position,
                rotation=rotation,
                timestamp=0.0,
                valid=True,
                source="markers",
            )
            matrix = to_matrix(rotation)
            local = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [length, 0.0, 0.0],
                    [0.0, length, 0.0],
                    [0.0, 0.0, length],
                ]
            )
            expected = tracker._project_play_points(local @ matrix.T + position, model)
            assert expected is not None
            sequence = (
                (float(position[0]), float(position[1]), float(position[2])),
                tuple(float(value) for value in position + length * matrix[:, 0]),
                tuple(float(value) for value in position + length * matrix[:, 1]),
                tuple(float(value) for value in position + length * matrix[:, 2]),
            )
            projected = tracker._project_play_sequence(sequence, model)
            assert projected is not None
            assert np.allclose(projected, expected, rtol=0.0, atol=1e-9)
            drawn_origin = tracker._draw_pose_axes(
                cv2_module,
                blank.copy(),
                pose,
                (0, 0, 255),
                2,
                model=model,
                length_m=length,
                style=style,
            )
            expected_origin = (
                int(round(float(expected[0, 0]))),
                int(round(float(expected[0, 1]))),
            )
            assert drawn_origin == expected_origin

    behind = tracker.camera_position + tracker._camera_inv_matrix.T @ np.array(
        [0.0, 0.0, -10.0]
    )
    assert tracker._project_play_sequence(
        ((float(behind[0]), float(behind[1]), float(behind[2])),), None
    ) is None
