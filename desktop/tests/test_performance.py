"""Performance headroom checks for 720p120/720p240 and 1080p60 tracking.

The exact multi-second proof and measured numbers live in
``scripts/benchmark_high_fps.py`` and ``docs/BENCHMARKS.md``.  These tests are
fast regression guards: they catch a return of per-frame Python overhead or a
blocking preview path without imposing a strict machine-specific timing gate on
every CI runner.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
import pytest

from openvrcardboard.boards import boards_from_config
from openvrcardboard.camera import CameraFrame, CameraStats
from openvrcardboard.config import AppConfig
from openvrcardboard.driver_link import DriverLinkStats
from openvrcardboard.fusion import PhonePoseEstimator, PoseComposer
from openvrcardboard.markers import BoardTracker
from openvrcardboard.pipeline import FusionWorker, TrackingWorker
from openvrcardboard.state import SharedState
from openvrcardboard.synthetic import SyntheticScene


def _scene(width: int, height: int):
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(width, height, boards=boards)
    scene.camera_position = np.array([0.0, 1.20, -2.00], dtype=np.float64)
    return config, boards, scene


def _tracker(scene, config, boards) -> BoardTracker:
    return BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=boards,
        dictionary=config.camera.dictionary,
        max_reprojection_error=config.camera.max_reprojection_error,
    )


@pytest.mark.parametrize(
    "width,height,budget_ms",
    [(1280, 720, 15.0), (1920, 1080, 25.0)],
)
def test_detect_throughput_leaves_headroom_for_high_fps(
    width: int, height: int, budget_ms: float
) -> None:
    config, boards, scene = _scene(width, height)
    frame = scene.render(0.0)
    tracker = _tracker(scene, config, boards)
    base = time.monotonic()
    for index in range(4):
        tracker.detect(frame, timestamp=base + index / 120.0)
    timings = []
    for index in range(20):
        started = time.perf_counter()
        detections = tracker.detect(frame, timestamp=base + 1.0 + index / 120.0)
        timings.append((time.perf_counter() - started) * 1000.0)
        assert set(detections) == {0, 5, 10}
        assert all(detection.valid for detection in detections.values())
    assert float(np.mean(timings)) < budget_ms
    status = tracker.status()
    assert status["full_detect_mean_ms"] > 0.0
    assert status["full_detect_p95_ms"] > 0.0
    assert status["opencv_threads"] <= 4


def test_board_tracker_status_is_locked_against_timing_updates() -> None:
    config, boards, scene = _scene(1280, 720)
    tracker = _tracker(scene, config, boards)
    locked = threading.Event()
    reader_started = threading.Event()
    release = threading.Event()
    result: dict = {}

    def writer() -> None:
        with tracker._lock:
            tracker._timings.append(1.5)
            tracker._full_timings.append(2.5)
            tracker._detection_ms = 1.5
            tracker._full_detect_ms = 2.5
            locked.set()
            assert release.wait(2.0)

    def reader() -> None:
        reader_started.set()
        result["status"] = tracker.status()

    holder = threading.Thread(target=writer, daemon=True)
    holder.start()
    try:
        assert locked.wait(2.0)
        consumer = threading.Thread(target=reader, daemon=True)
        consumer.start()
        assert reader_started.wait(2.0)
        time.sleep(0.05)
        assert consumer.is_alive(), "status() did not wait for the bookkeeping lock"
        release.set()
        consumer.join(timeout=2.0)
        assert not consumer.is_alive()
    finally:
        release.set()
        holder.join(timeout=2.0)
        assert not holder.is_alive()
    status = result["status"]
    assert status["dictionary"] == tracker.dictionary_name
    assert status["detection_ms"] == pytest.approx(1.5)
    assert status["full_detect_ms"] == pytest.approx(2.5)
    assert status["detection_mean_ms"] == pytest.approx(1.5)
    assert status["detection_p95_ms"] == pytest.approx(1.5)


class _PacedCamera:
    """Publishes one repeated frame at a fixed cadence, like a 120 Hz camera."""

    def __init__(self, image: np.ndarray, fps: float):
        self.image = image
        self.fps = float(fps)
        self.config = type("Config", (), {"source": "webcam"})()
        self.delivered = 0
        self._lock = threading.Lock()
        self._frame = None
        self._stop = threading.Event()
        self._thread = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self) -> None:
        period = 1.0 / self.fps
        next_deadline = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_deadline:
                self._stop.wait(next_deadline - now)
                if self._stop.is_set():
                    return
            self.delivered += 1
            with self._lock:
                self._frame = CameraFrame(
                    image=self.image,
                    timestamp=time.monotonic(),
                    sequence=self.delivered,
                    width=self.image.shape[1],
                    height=self.image.shape[0],
                    source="webcam",
                )
            next_deadline += period
            if next_deadline < time.monotonic():
                next_deadline = time.monotonic()

    def latest(self):
        with self._lock:
            return self._frame

    def stats(self) -> CameraStats:
        height, width = self.image.shape[:2]
        return CameraStats(
            running=self._running,
            opened=True,
            fps=self.fps,
            frame_ms=1000.0 / self.fps,
            width=width,
            height=height,
            frames=self.delivered,
            source="webcam",
        )

    def report_marker_detection(self, detected, visible) -> None:
        return None


class _StubDriver:
    def __init__(self, prediction_ms: float):
        self.prediction_ms = float(prediction_ms)
        self.frames = 0

    def update_frame(self, frame, now=None, prediction_ms=None):
        frame.copy()
        if prediction_ms is not None:
            self.prediction_ms = float(prediction_ms)
        self.frames += 1

    def stats(self, now=None):
        return DriverLinkStats(
            running=True,
            connected=self.frames > 0,
            send_packets=self.frames,
            prediction_ms=self.prediction_ms,
        )


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="wall-clock pacing guard is calibrated for Linux runners",
)
@pytest.mark.parametrize("fps", [120.0, 240.0])
def test_tracking_worker_keeps_up_with_paced_720p_and_mirrored_preview(
    fps: float,
) -> None:
    config, boards, scene = _scene(1280, 720)
    frame = scene.render(0.0)
    config.tracking.markers_enabled = True
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    config.camera.mirror_preview = True
    config.ui.preview_fps = 30
    camera = _PacedCamera(frame, fps)
    state = SharedState()
    driver = _StubDriver(0.0)
    estimator = PhonePoseEstimator(
        neutral_position=config.tracking.manual_hmd_position,
        recenter_on_start=config.tracking.phone_recenter_on_start,
        auto_recenter=config.tracking.phone_auto_recenter,
    )
    composer = PoseComposer(config.tracking, phone_estimator=estimator)
    fusion = FusionWorker(
        state,
        config,
        composer,
        estimator,
        driver,
        rate_hz=config.driver.state_rate_hz,
    )
    worker = TrackingWorker(
        state,
        config,
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        camera=camera,
    )
    worker.start()
    fusion.start()
    try:
        time.sleep(0.25)
        started = time.monotonic()
        delivered0 = camera.delivered
        processed0 = worker.frames_processed
        skipped0 = worker.frames_skipped
        preview0 = state.preview()[2]
        fusion0 = fusion.frames
        time.sleep(0.75)
        elapsed = time.monotonic() - started
        delivered = camera.delivered - delivered0
        processed = worker.frames_processed - processed0
        skipped = worker.frames_skipped - skipped0
        preview_delta = state.preview()[2] - preview0
        fusion_delta = fusion.frames - fusion0
        preview_stats = worker.preview_stats()
        driver_active = state.driver_frame() is not None
        status = worker.markers.status()
        assert delivered > 0
        assert processed / max(1, delivered) >= 0.7
        assert processed / elapsed >= 0.7 * fps
        assert skipped <= max(2, int(0.35 * delivered))
        assert preview_delta > 0
        assert driver_active
        assert fusion_delta > 0
        assert driver.frames > 0
        assert preview_stats["count"] > 0
        assert preview_stats["p95_ms"] < 40.0
        assert {
            board["state"] for board in status["boards"]
        } == {"TRACKING"}
        assert status["full_detect_p95_ms"] < 40.0
    finally:
        fusion.stop()
        worker.stop()
