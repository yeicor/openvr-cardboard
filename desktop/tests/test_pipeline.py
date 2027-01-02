import math
import sys
import threading
import time

import numpy as np
import pytest

from openvrcardboard.boards import boards_from_config
from openvrcardboard.calibration import CameraModel
from openvrcardboard.camera import CameraFrame, CameraStats
from openvrcardboard.config import AppConfig
from openvrcardboard.driver_link import DriverLinkStats
from openvrcardboard.fusion import ComposedFrame, PhonePoseEstimator, PoseComposer
from openvrcardboard.markers import (
    DRIVER_AXIS_COLOR,
    RAW_AXIS_COLOR,
    MarkerDetection,
)
from openvrcardboard.mathutil import OPTICAL_TO_VIEW, rotate
from openvrcardboard.overlay import LineOp, TextOp
from openvrcardboard.pipeline import (
    FusionWorker,
    TrackingWorker,
    _downscale_preview,
    _InferenceWorker,
    _preview_display_size,
    _preview_surface_bgra,
    _PreviewJob,
    _resize_for_inference,
    _scale_preview_surface_bgra,
    gpu_artifact_rates,
)
from openvrcardboard.pose_tracking import body_joint_names
from openvrcardboard.state import SharedState
from openvrcardboard.synthetic import SyntheticScene
from openvrcardboard.types import PhoneSample, Pose


def test_inference_downscale_preserves_aspect():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = _resize_for_inference(image, 960, 0)
    assert resized.shape == (540, 960, 3)


def test_inference_downscale_can_be_disabled():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert _resize_for_inference(image, 0, 0) is image


def test_inference_does_not_upscale():
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    assert _resize_for_inference(image, 960, 0) is image


def test_inference_height_cap():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = _resize_for_inference(image, 0, 540)
    assert resized.shape == (540, 960, 3)


def test_body_roles_distinguish_none_and_empty():
    assert body_joint_names(None) is None
    assert body_joint_names([]) == set()
    assert body_joint_names(["waist", "chest"]) == {"hips", "chest"}
    assert body_joint_names(["left_foot"]) == {"left_foot"}
    assert body_joint_names(["custom_joint"]) == {"custom_joint"}


def test_gpu_artifact_rates_track_preview_and_mediapipe_budget():
    config = AppConfig()
    config.ui.preview_fps = 30
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    assert gpu_artifact_rates(config) == (30.0, -1.0)

    config.tracking.body_enabled = True
    config.tracking.mediapipe_max_fps = 24
    assert gpu_artifact_rates(config) == (30.0, 24.0)

    config.ui.preview_fps = 0
    assert gpu_artifact_rates(config) == (-1.0, 24.0)


def test_inference_worker_accepts_gpu_rgb_without_bgr():
    config = AppConfig()
    config.tracking.inference_width = 8
    config.tracking.inference_height = 6
    state = SharedState()
    calls = []

    class FakeHands:
        model = None

        def process(self, image, timestamp, rgb=None, model=None):
            calls.append((image, timestamp, rgb))
            return {}

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    worker = _InferenceWorker(state, config, FakeHands(), None)
    worker.start()
    try:
        worker.submit(None, 12.5, inference_rgb=rgb, frame_size=(16, 12))
        deadline = time.monotonic() + 2.0
        result = None
        while time.monotonic() < deadline:
            result = worker.latest()
            if result is not None:
                break
            time.sleep(0.01)
        assert result is not None
        assert calls == [(None, 12.5, rgb)]
        assert result[0] == 12.5
    finally:
        worker.stop()


def test_inference_worker_passes_explicit_model_without_mutating_tracker():
    config = AppConfig()
    config.tracking.inference_width = 8
    config.tracking.inference_height = 6
    state = SharedState()
    initial = CameraModel.estimate(1920, 1080, 60.0)
    frame_model = CameraModel.estimate(1280, 720, 70.0)
    calls = []

    class FakeHands:
        model = initial

        def process(self, image, timestamp, rgb=None, model=None):
            calls.append(("hands", image, timestamp, rgb, self.model, model))
            return {}

    class FakeBody:
        model = initial

        def process(self, image, timestamp, rgb=None, model=None):
            calls.append(("body", image, timestamp, rgb, self.model, model))
            return None

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    hands = FakeHands()
    body = FakeBody()
    worker = _InferenceWorker(state, config, hands, body)
    worker.start()
    try:
        worker.submit(
            None,
            3.5,
            model=frame_model,
            inference_rgb=rgb,
            frame_size=(16, 12),
        )
        deadline = time.monotonic() + 2.0
        result = None
        while time.monotonic() < deadline:
            result = worker.latest()
            if result is not None:
                break
            time.sleep(0.01)
        assert result is not None
        assert result[0] == 3.5
        assert result[3] is frame_model
        assert hands.model is initial
        assert body.model is initial
        assert calls == [
            ("hands", None, 3.5, rgb, initial, frame_model),
            ("body", None, 3.5, rgb, initial, frame_model),
        ]
    finally:
        worker.stop()


def test_inference_worker_does_not_republish_identical_cached_results():
    config = AppConfig()
    config.tracking.inference_width = 8
    config.tracking.inference_height = 6
    state = SharedState()
    hand_calls = []
    body_calls = []
    original_set_hands = state.set_hands
    original_set_body = state.set_body

    def counted_hands(observations, timestamp=None):
        hand_calls.append((observations, timestamp))
        original_set_hands(observations, timestamp)

    def counted_body(observation, timestamp=None):
        body_calls.append((observation, timestamp))
        original_set_body(observation, timestamp)

    state.set_hands = counted_hands  # type: ignore[method-assign]
    state.set_body = counted_body  # type: ignore[method-assign]
    cached_hands = {}
    cached_body = None

    class CachedHands:
        model = None

        def process(self, image, timestamp, rgb=None, model=None):
            return cached_hands

    class CachedBody:
        model = None

        def process(self, image, timestamp, rgb=None, model=None):
            return cached_body

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    worker = _InferenceWorker(state, config, CachedHands(), CachedBody())
    worker.start()
    try:
        def wait_for(timestamp):
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                result = worker.latest()
                if result is not None and result[0] == timestamp:
                    return
                time.sleep(0.01)
            raise AssertionError(f"worker did not finish timestamp {timestamp}")

        worker.submit(None, 1.0, inference_rgb=rgb, frame_size=(16, 12))
        wait_for(1.0)
        worker.submit(None, 2.0, inference_rgb=rgb, frame_size=(16, 12))
        wait_for(2.0)
        assert len(hand_calls) == 1
        assert hand_calls[0][0] is cached_hands
        assert len(body_calls) == 1
        assert body_calls[0][0] is None
        worker.submit(None, 3.0, inference_rgb=rgb, frame_size=(16, 12))
        wait_for(3.0)
        assert len(hand_calls) == 1
        assert len(body_calls) == 1
    finally:
        worker.stop()


def test_inference_worker_sanitizes_invalid_timestamp():
    config = AppConfig()
    config.tracking.inference_width = 8
    config.tracking.inference_height = 6
    state = SharedState()
    calls = []

    class FakeHands:
        model = None

        def process(self, image, timestamp, rgb=None, model=None):
            calls.append(timestamp)
            return {}

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    worker = _InferenceWorker(state, config, FakeHands(), None)
    worker.start()
    try:
        worker.submit(
            None,
            "bad",  # type: ignore[arg-type]
            inference_rgb=rgb,
            frame_size=(16, 12),
        )
        deadline = time.monotonic() + 2.0
        result = None
        while time.monotonic() < deadline:
            result = worker.latest()
            if result is not None:
                break
            time.sleep(0.01)
        assert result is not None
        assert calls and math.isfinite(calls[0]) and calls[0] >= 0.0
        assert result[0] == pytest.approx(calls[0])
    finally:
        worker.stop()


def test_inference_worker_survives_invalid_frame_size():
    config = AppConfig()
    config.tracking.inference_width = 8
    config.tracking.inference_height = 6
    state = SharedState()
    calls = []

    class FakeHands:
        model = None

        def process(self, image, timestamp, rgb=None, model=None):
            calls.append(timestamp)
            return {}

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    worker = _InferenceWorker(state, config, FakeHands(), None)
    worker.start()
    try:
        worker.submit(None, 1.0, inference_rgb=rgb, frame_size=("bad", None))  # type: ignore[arg-type]
        time.sleep(0.05)
        assert calls == []
        worker.submit(None, 2.0, inference_rgb=rgb, frame_size=(16, 12))
        deadline = time.monotonic() + 2.0
        result = None
        while time.monotonic() < deadline:
            result = worker.latest()
            if result is not None and result[0] == 2.0:
                break
            time.sleep(0.01)
        assert result is not None and result[0] == 2.0
        assert calls == [2.0]
    finally:
        worker.stop()


class _SingleFrameCamera:
    def __init__(self, frame):
        self.frame = frame
        self.running = False
        self.config = type("Config", (), {"source": "webcam"})()

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def latest(self):
        return self.frame if self.running else None

    def stats(self):
        return CameraStats(
            running=self.running,
            opened=self.running,
            width=self.frame.width,
            height=self.frame.height,
            source="webcam",
        )

    def report_marker_detection(self, detected, visible):
        return None


def test_inference_worker_stop_timeout_and_restart_cleanup():
    config = AppConfig()
    state = SharedState()
    started = threading.Event()
    release = threading.Event()

    class BlockingHands:
        model = None

        def process(self, image, timestamp, rgb=None, model=None):
            started.set()
            release.wait(2.0)
            return {}

    hands = BlockingHands()
    worker = _InferenceWorker(state, config, hands, None)
    worker.start()
    worker.submit(np.zeros((4, 4, 3), dtype=np.uint8), 1.0)
    assert started.wait(1.0)
    try:
        assert worker.stop(timeout=0.01) is False
        assert worker.alive
        release.set()
        assert worker.stop(timeout=2.0) is True
        assert not worker.alive
        assert worker.latest() is not None
        worker.start()
        try:
            # Restarting must not expose results from the previous run.
            assert worker.latest() is None
            worker.submit(np.zeros((4, 4, 3), dtype=np.uint8), 2.0)
            deadline = time.monotonic() + 2.0
            result = None
            while time.monotonic() < deadline:
                result = worker.latest()
                if result is not None and result[0] == 2.0:
                    break
                time.sleep(0.01)
            assert result is not None and result[0] == 2.0
        finally:
            worker.stop(timeout=2.0)
    finally:
        release.set()
        worker.stop(timeout=2.0)


def test_tracking_worker_start_failure_cleans_partial_resources():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False

    class FailingCamera(_SingleFrameCamera):
        def start(self):
            super().start()
            raise RuntimeError("simulated camera failure")

    camera = FailingCamera(frame)
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=camera,
    )
    with pytest.raises(RuntimeError):
        worker.start()
    assert not camera.running
    assert not worker.running
    assert worker.inference is None
    assert worker._thread is None
    assert worker._feed_thread is None
    assert worker._preview_thread is None
    # A failed start can be retried cleanly after cleanup.
    camera.start = lambda: setattr(camera, "running", True)
    worker.start()
    try:
        assert worker.running
    finally:
        worker.stop()


@pytest.mark.parametrize("fail_index", [0, 1, 2])
def test_tracking_worker_thread_start_failure_cleans_partial_resources(
    monkeypatch, fail_index
):
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False

    camera = _SingleFrameCamera(frame)
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=camera,
    )
    real_thread = threading.Thread
    started: list[threading.Thread] = []
    starts = 0

    class FailingThread:
        def __init__(self, *args, **kwargs):
            self._inner = real_thread(*args, **kwargs)

        def start(self):
            nonlocal starts
            index = starts
            starts += 1
            if index == fail_index:
                raise RuntimeError("could not start thread")
            self._inner.start()
            started.append(self)

        def is_alive(self):
            return self._inner.is_alive()

        def join(self, timeout=None):
            self._inner.join(timeout)

    monkeypatch.setattr(threading, "Thread", FailingThread)
    with pytest.raises(RuntimeError, match="could not start thread"):
        worker.start()

    assert not worker.running
    assert not camera.running
    assert worker.inference is None
    assert worker._thread is None
    assert worker._feed_thread is None
    assert worker._preview_thread is None
    assert all(not thread.is_alive() for thread in started)

    monkeypatch.setattr(threading, "Thread", real_thread)
    worker.start()
    try:
        assert worker.running
    finally:
        worker.stop()


def test_tracking_worker_stop_defers_tracker_close_when_inference_lingers():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False

    class Tracker:
        closed = False

        def close(self):
            self.closed = True

    class Inference:
        def __init__(self, stopped):
            self.stopped = stopped

        def stop(self):
            return self.stopped

    deferred = Tracker()
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    worker.hands = deferred
    worker.inference = Inference(False)
    worker.stop()
    assert not deferred.closed
    assert worker.hands is None

    closed = Tracker()
    worker.hands = closed
    worker.inference = Inference(True)
    worker.stop()
    assert closed.closed
    assert worker.hands is None


def test_tracking_preview_publishes_downscaled_mirrored_display_image():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, :3] = (10, 20, 30)
    image[:, 3:] = (200, 150, 100)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.camera.mirror_preview = True
    config.ui.preview_width = 3
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    worker.start()
    try:
        preview = None
        display = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            preview, _, sequence = state.preview()
            display, display_sequence = state.preview_display()
            if (
                preview is not None
                and display is not None
                and sequence > 0
                and display_sequence == sequence
            ):
                break
            time.sleep(0.01)
        assert preview is not None
        assert display is not None
        assert np.array_equal(preview, image[:, ::-1])
        assert display.shape == (2, 3, 4)
        assert np.all(display[:, :, 3] == 255)
        # Mirrored, downscaled and laid out as BGRA for QImage.Format_RGB32:
        # the bright original right side is now left and the channel order is
        # preserved (B=200, G=150, R=100).
        assert display[0, 0].tolist() == [200, 150, 100, 255]
        assert display[0, 2].tolist() == [10, 20, 30, 255]
    finally:
        worker.stop()


@pytest.mark.parametrize(
    ("image_size", "preview_width", "target", "expected"),
    [
        ((1280, 720), 560, None, (560, 315)),
        ((1280, 720), 1280, None, (0, 0)),
        ((1280, 720), 1280, (1000, 562), (1000, 562)),
        ((1280, 720), 240, (1000, 562), (240, 135)),
        ((1280, 720), 0, (800, 450), (800, 450)),
        ((640, 360), 1280, (1000, 562), (0, 0)),
        ((1280, 720), 1280, (1280, 720), (0, 0)),
        ((1280, 720), 1280, (1000, 900), (1000, 562)),
        ((1280, 720), 1280, (None, 562), (0, 0)),
        ((0, 720), 560, (1000, 562), (0, 0)),
    ],
)
def test_preview_display_size_uses_surface_hint_without_upscaling(
    image_size, preview_width, target, expected
):
    width, height = image_size
    assert _preview_display_size(width, height, preview_width, target) == expected


def test_tracking_preview_scales_to_reported_widget_surface():
    image = np.zeros((72, 128, 3), dtype=np.uint8)
    frame_model = CameraModel.estimate(128, 72, 60.0)
    config = AppConfig()
    config.ui.preview_width = 96
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    state.set_preview_target(80, 45)
    worker = TrackingWorker(
        state,
        config,
        frame_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(
            CameraFrame(
                image=image,
                timestamp=1.0,
                sequence=1,
                width=128,
                height=72,
                source="webcam",
            )
        ),
    )
    job = _PreviewJob(
        image=image,
        timestamp=1.0,
        model=frame_model,
        detections={},
        hands={},
        body=None,
    )
    worker._render_preview(job)
    preview, display, _, _, sequence = state.preview_bundle()
    assert sequence == 1
    assert preview is not None and preview.shape == image.shape
    assert display is not None and display.shape == (45, 80, 4)

    # The surface hint still obeys the configured preview width cap.
    state.set_preview_target(120, 68)
    worker._render_preview(job)
    _, display, _, _, sequence = state.preview_bundle()
    assert sequence == 2
    assert display is not None and display.shape == (54, 96, 4)


def test_preview_surface_bgra_converts_masks_and_preserves_existing_surfaces():
    cv2 = pytest.importorskip("cv2")
    bgr = np.array([[[1, 2, 3]]], dtype=np.uint8)
    bgra = _preview_surface_bgra(cv2, bgr)
    assert bgra.shape == (1, 1, 4)
    assert bgra[0, 0].tolist() == [1, 2, 3, 255]

    gray = np.array([[7]], dtype=np.uint8)
    gray_bgra = _preview_surface_bgra(cv2, gray)
    assert gray_bgra.shape == (1, 1, 4)
    assert gray_bgra[0, 0].tolist() == [7, 7, 7, 255]

    existing = np.zeros((2, 2, 4), dtype=np.uint8)
    assert _preview_surface_bgra(cv2, existing) is existing
    view = np.zeros((2, 4, 4), dtype=np.uint8)[:, ::2]
    contiguous = _preview_surface_bgra(cv2, view)
    assert contiguous.flags.c_contiguous
    assert contiguous.shape == (2, 2, 4)


@pytest.mark.parametrize("mirrored", [False, True])
def test_single_pass_warp_surface_matches_flip_resize_bgra(mirrored):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(31)
    source = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    target = (133, 75)
    legacy_source = cv2.flip(source, 1) if mirrored else source.copy()
    legacy = _preview_surface_bgra(
        cv2,
        _downscale_preview(cv2, legacy_source, *target),
    )
    fast = _scale_preview_surface_bgra(
        cv2,
        source,
        *target,
        mirrored=mirrored,
    )
    assert fast is not None
    assert legacy is not None
    assert fast.shape == (target[1], target[0], 4)
    assert fast.dtype == np.uint8
    assert np.all(fast[..., 3] == 255)
    difference = np.abs(fast.astype(np.int16) - legacy.astype(np.int16))
    assert int(difference.max()) <= 1


def test_single_pass_warp_surface_skips_large_reductions():
    cv2 = pytest.importorskip("cv2")
    source = np.zeros((90, 160, 3), dtype=np.uint8)
    # Width 160 is exactly twice the 80 px target; keep the stepped
    # INTER_AREA path for anti-aliasing.
    assert _scale_preview_surface_bgra(
        cv2,
        source,
        80,
        45,
        mirrored=True,
    ) is None


def test_tracking_preview_uses_single_pass_mirrored_surface():
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    image[:, :80] = (10, 20, 30)
    image[:, 80:] = (200, 150, 100)
    frame_model = CameraModel.estimate(160, 90, 60.0)
    config = AppConfig()
    config.camera.mirror_preview = True
    config.ui.preview_width = 1280
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    state.set_preview_target(100, 56)
    worker = TrackingWorker(
        state,
        config,
        frame_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=object(),
    )
    job = _PreviewJob(
        image=image,
        timestamp=1.0,
        model=frame_model,
        detections={},
        hands={},
        body=None,
    )
    worker._render_preview(job)
    preview, display, _, _, sequence = state.preview_bundle()
    assert sequence == 1
    assert preview is not None
    assert np.array_equal(preview, image[:, ::-1])
    assert display is not None
    assert display.shape == (56, 100, 4)
    assert np.all(display[..., 3] == 255)
    assert display[10, 10].tolist() == [200, 150, 100, 255]
    assert display[10, 90].tolist() == [10, 20, 30, 255]


def _preview_worker_with_job(image, *, mirrored, preview_width, target=None):
    frame_model = CameraModel.estimate(
        int(image.shape[1]), int(image.shape[0]), 60.0
    )
    config = AppConfig()
    config.camera.mirror_preview = mirrored
    config.ui.preview_width = preview_width
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    if target is not None:
        state.set_preview_target(*target)
    worker = TrackingWorker(
        state,
        config,
        frame_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=object(),
    )
    job = _PreviewJob(
        image=image,
        timestamp=1.0,
        model=frame_model,
        detections={},
        hands={},
        body=None,
    )
    return state, worker, job


@pytest.mark.parametrize("mirrored", [False, True])
def test_tracking_preview_direct_surface_skips_full_frame_copy(
    mirrored, monkeypatch
):
    cv2 = pytest.importorskip("cv2")
    if mirrored:

        def fail_flip(*args, **kwargs):
            raise AssertionError("direct preview path flipped a full frame")

        monkeypatch.setattr(cv2, "flip", fail_flip)
    rng = np.random.default_rng(17)
    image = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    original = image.copy()
    state, worker, job = _preview_worker_with_job(
        image,
        mirrored=mirrored,
        preview_width=1280,
        target=(100, 56),
    )
    worker._render_preview(job)
    preview, display, _, _, sequence = state.preview_bundle()
    assert sequence == 1
    expected_preview = image[:, ::-1] if mirrored else image
    assert preview is not None
    assert preview.dtype == np.uint8
    assert np.array_equal(preview, expected_preview)
    assert np.shares_memory(preview, image)
    assert np.array_equal(image, original)
    assert display is not None and display.shape == (56, 100, 4)
    assert np.array_equal(
        display,
        _scale_preview_surface_bgra(
            cv2, original, 100, 56, mirrored=mirrored
        ),
    )


def test_tracking_preview_large_reduction_fallback_keeps_exact_pixels():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(23)
    image = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    state, worker, job = _preview_worker_with_job(
        image,
        mirrored=True,
        preview_width=1280,
        target=(60, 34),
    )
    worker._render_preview(job)
    preview, display, _, _, sequence = state.preview_bundle()
    legacy_preview = cv2.flip(image, 1)
    legacy_display = _preview_surface_bgra(
        cv2,
        _downscale_preview(cv2, legacy_preview, 60, 34),
    )
    assert sequence == 1
    assert preview is not None
    assert np.array_equal(preview, legacy_preview)
    assert not np.shares_memory(preview, image)
    assert display is not None
    assert np.array_equal(display, legacy_display)


def test_tracking_preview_without_target_keeps_exact_full_frame_pixels():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(29)
    image = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    state, worker, job = _preview_worker_with_job(
        image,
        mirrored=True,
        preview_width=0,
    )
    worker._render_preview(job)
    preview, display, _, _, sequence = state.preview_bundle()
    legacy_preview = cv2.flip(image, 1)
    assert sequence == 1
    assert preview is not None
    assert np.array_equal(preview, legacy_preview)
    assert not np.shares_memory(preview, image)
    assert display is not None
    assert np.array_equal(
        display,
        _preview_surface_bgra(cv2, legacy_preview),
    )


def test_tracking_preview_without_cv2_keeps_mirrored_fallback(monkeypatch):
    rng = np.random.default_rng(37)
    image = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", None)
    state, worker, job = _preview_worker_with_job(
        image,
        mirrored=True,
        preview_width=1280,
        target=(100, 56),
    )
    worker._render_preview(job)
    preview, display, _, _, sequence = state.preview_bundle()
    assert sequence == 1
    assert preview is not None
    assert preview.flags.c_contiguous
    assert np.array_equal(preview, image[:, ::-1])
    assert not np.shares_memory(preview, image)
    assert display is preview


def test_tracking_preview_skips_rendering_while_hidden():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame_model = CameraModel.estimate(6, 4, 60.0)
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    state.set_preview_enabled(False)
    worker = TrackingWorker(
        state,
        config,
        frame_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(
            CameraFrame(
                image=image,
                timestamp=1.0,
                sequence=1,
                width=6,
                height=4,
                source="webcam",
            )
        ),
    )
    job = _PreviewJob(
        image=image,
        timestamp=1.0,
        model=frame_model,
        detections={},
        hands={},
        body=None,
    )
    worker._render_preview(job)
    assert state.preview()[2] == 0
    assert worker.preview_stats()["count"] == 0

    state.set_preview_enabled(True)
    worker._render_preview(job)
    assert state.preview()[2] == 1
    assert worker.preview_stats()["count"] == 1


def test_tracking_preview_mirrors_the_base_frame_and_keeps_camera_unmodified():
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.camera.mirror_preview = True
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        CameraModel.estimate(1920, 1080, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    worker.start()
    try:
        preview = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            preview, _, sequence = state.preview()
            if preview is not None and sequence > 0:
                break
            time.sleep(0.01)
        assert preview is not None
        assert np.array_equal(preview, image[:, ::-1])
        # The tracking frame itself remains in its physical orientation.
        assert np.array_equal(frame.image, image)
    finally:
        worker.stop()


def test_tracking_worker_publishes_smoothed_capture_age_and_timing():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    captured_at = time.monotonic() - 0.05
    frame = CameraFrame(
        image=image,
        timestamp=captured_at,
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and worker.frames_processed < 1:
            time.sleep(0.005)
        assert worker.frames_processed >= 1
        # The first capture age is used directly; it includes elapsed
        # processing time since the frame timestamp. Allow for the coarse
        # monotonic-clock resolution some platforms round the 50 ms offset to.
        assert 30.0 <= worker.capture_age_ms < 500.0
        age_ms, processed_fps = state.tracking_timing()
        assert age_ms == pytest.approx(worker.capture_age_ms)
        assert processed_fps == pytest.approx(worker.processed_fps)
        status = state.status()
        assert status.capture_age_ms == pytest.approx(worker.capture_age_ms)
        assert status.processed_fps == pytest.approx(worker.processed_fps)
    finally:
        worker.stop()


def test_tracking_worker_bridges_processed_rate_across_a_stall():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    now = 10.0
    for _ in range(30):
        worker.processed_fps = worker._update_processed_fps(now)
        now += 1.0 / 30.0
    steady = worker.processed_fps
    assert steady == pytest.approx(30.0, rel=0.1)

    # A 0.35 s stall followed by catch-up frames must not depress the processed
    # rate (which would temporarily inflate the adaptive prediction horizon).
    now += 0.35
    recovery_rates = []
    for _ in range(4):
        worker.processed_fps = worker._update_processed_fps(now)
        recovery_rates.append(worker.processed_fps)
        now += 0.001
    assert all(rate == pytest.approx(steady) for rate in recovery_rates)
    for _ in range(30):
        worker.processed_fps = worker._update_processed_fps(now)
        now += 1.0 / 30.0
        assert worker.processed_fps >= steady * 0.9
    assert worker.processed_fps == pytest.approx(30.0, rel=0.1)

    # A genuinely sustained slower cadence is still reported eventually.
    for _ in range(25):
        worker.processed_fps = worker._update_processed_fps(now)
        now += 0.1
    assert worker.processed_fps == pytest.approx(10.0, rel=0.2)


def test_tracking_worker_reports_visible_marker_counts_per_board():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = True
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    boards = boards_from_config(config.tracking)
    board_name, board = next(iter(boards.items()))
    detection = MarkerDetection(
        marker_id=board.primary_id,
        position=np.zeros(3, dtype=np.float64),
        rotation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        optical_position=np.zeros(3, dtype=np.float64),
        optical_rotation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        reprojection_error=0.0,
        distance=1.0,
        valid=True,
        board=board_name,
        marker_ids=(board.primary_id,),
        marker_count=1,
    )
    reported: list[tuple[int, int]] = []

    class FakeMarkers:
        def _prepare_detection(self, *args, **kwargs):
            return "prepared"

        def _finish_detection(self, prepared):
            assert prepared == "prepared"
            # Detections are keyed by primary marker ID, while the visible
            # board count must be looked up through the board name.
            return {board.primary_id: detection}

        def close(self):
            pass

    class RecordingCamera(_SingleFrameCamera):
        def report_marker_detection(self, detected, visible):
            reported.append((int(detected), int(visible)))

    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=RecordingCamera(frame),
    )
    worker.markers = FakeMarkers()
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not reported:
            time.sleep(0.01)
        assert reported
        assert reported[0] == (1, len(board.markers))
        assert state.status().marker_count == 1
    finally:
        worker.stop()


def test_tracking_worker_passes_frame_model_without_mutating_tracker():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    sentinel = CameraModel.estimate(1920, 1080, 60.0)
    calls = []

    class FakeHands:
        model = sentinel

        def process(self, frame_bgr, timestamp, rgb=None, model=None):
            calls.append((self.model, model, frame_bgr))
            return {}

        def close(self):
            pass

    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        sentinel,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    worker.hands = FakeHands()
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not calls:
            time.sleep(0.01)
        assert calls
        tracker_model, frame_model, frame_bgr = calls[0]
        assert tracker_model is sentinel
        assert worker.hands.model is sentinel
        assert frame_model is not None
        assert (frame_model.width, frame_model.height) == (6, 4)
        assert frame_bgr is image
    finally:
        worker.stop()


def test_tracking_worker_start_clears_init_errors_and_model_cache():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    state = SharedState()
    model = CameraModel.estimate(6, 4, 60.0)
    worker = TrackingWorker(
        state,
        config,
        model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    worker._init_errors.append("stale error from previous run")
    worker._frame_models[("stale", 1, 1)] = model
    worker.start()
    try:
        assert worker._init_errors == []
        assert "stale" not in worker._frame_models
        assert all(
            "stale error" not in note for note in state.status().notes
        )
    finally:
        worker.stop()


def test_preview_backpressure_requires_sustained_prepared_queue_wait():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source="webcam",
    )
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(6, 4, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(frame),
    )
    for _ in range(40):
        worker._observe_prepared_wait(0.0005)
    assert worker._pipeline_backpressure is False

    # A healthy hand-off plus one scheduling spike must not throttle preview.
    worker._observe_prepared_wait(0.03)
    for _ in range(10):
        worker._observe_prepared_wait(0.0005)
    assert worker._pipeline_backpressure is False

    # Sustained wait means the tracking thread is behind: throttle preview.
    for _ in range(20):
        worker._observe_prepared_wait(0.02)
    assert worker._pipeline_backpressure is True

    # Recover promptly when tracking catches up instead of holding a timeout.
    for _ in range(20):
        worker._observe_prepared_wait(0.0005)
    assert worker._pipeline_backpressure is False


def test_tracking_preview_passes_inference_model_to_hand_and_body_overlays():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    frame_model = CameraModel.estimate(1280, 720, 65.0)
    inference_model = CameraModel.estimate(1920, 1080, 60.0)
    calls = []

    class FakeHands:
        model = CameraModel.estimate(640, 480, 60.0)

        def draw(
            self,
            frame_bgr,
            observations,
            cv2_module=None,
            model=None,
            **kwargs,
        ):
            calls.append(("hands", model))
            return frame_bgr

    class FakeBody:
        model = CameraModel.estimate(640, 480, 60.0)

        def draw(
            self,
            frame_bgr,
            observation,
            cv2_module=None,
            model=None,
            **kwargs,
        ):
            calls.append(("body", model))
            return frame_bgr

    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    worker = TrackingWorker(
        SharedState(),
        config,
        frame_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=_SingleFrameCamera(
            CameraFrame(
                image=image,
                timestamp=1.0,
                sequence=1,
                width=6,
                height=4,
                source="webcam",
            )
        ),
    )
    worker.hands = FakeHands()
    worker.body = FakeBody()
    job = _PreviewJob(
        image=image,
        timestamp=1.0,
        model=frame_model,
        detections={},
        hands={"right": object()},
        body=object(),
        inference_model=inference_model,
    )
    worker._render_preview(job)
    assert calls == [
        ("hands", inference_model),
        ("body", inference_model),
    ]
    assert worker.hands.model.width == 640
    assert worker.body.model.width == 640


def test_tracking_worker_sanitizes_invalid_phone_fov_fallback():
    config = AppConfig()
    config.camera.horizontal_fov_deg = float("nan")
    frame = CameraFrame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=1.0,
        sequence=1,
        width=640,
        height=480,
        source="webcam",
    )
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(640, 480, 65.0),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        camera=_SingleFrameCamera(frame),
    )

    class PhoneCamera:
        def horizontal_fov(self):
            return 0.0

    worker.phone_camera = PhoneCamera()
    phone_frame = type(
        "Frame", (), {"source": "phone", "width": 640, "height": 480}
    )()
    model = worker._camera_model(phone_frame)
    expected = CameraModel.estimate(640, 480, 65.0)
    assert model.fx == pytest.approx(expected.fx)
    assert model.fy == pytest.approx(expected.fy)


def test_fusion_worker_sanitizes_invalid_clock_and_phone_timestamps():
    config = AppConfig()
    state = SharedState()
    driver = _StubDriver(prediction_ms=0.0)
    composer = PoseComposer(config.tracking)
    estimator = PhonePoseEstimator(neutral_position=config.tracking.manual_hmd_position)
    worker = FusionWorker(state, config, composer, estimator, driver, rate_hz=250)
    try:
        worker.step(now="bad")  # type: ignore[arg-type]
        published = state.driver_frame()
        assert published is not None
        assert math.isfinite(published[1]) and published[1] >= 0.0

        sample = PhoneSample(
            sequence=1,
            timestamp=float("nan"),
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            gyroscope=np.zeros(3, dtype=np.float64),
            acceleration=np.zeros(3, dtype=np.float64),
            accuracy=3,
            received_at=float("nan"),
        )
        state.set_phone(sample)
        worker.step(now=10.0)
        pose = state.snapshot(now=10.0).phone_pose
        assert pose is not None and pose.valid

        corrupt = sample.copy()
        corrupt.sequence = 2
        corrupt.quaternion = np.zeros(3, dtype=np.float64)
        state.set_phone(corrupt)
        worker.step(now=10.004)
        pose = state.snapshot(now=10.004).phone_pose
        assert pose is not None and pose.valid
    finally:
        worker.stop()


def test_fusion_worker_phone_fast_path_keeps_published_state_isolated():
    config = AppConfig()
    state = SharedState()
    driver = _StubDriver(prediction_ms=0.0)
    composer = PoseComposer(config.tracking)
    estimator = PhonePoseEstimator(neutral_position=config.tracking.manual_hmd_position)
    worker = FusionWorker(state, config, composer, estimator, driver, rate_hz=250)
    try:
        sample = PhoneSample(
            sequence=1,
            timestamp=10.0,
            quaternion=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            gyroscope=np.array([0.0, 0.0, 0.2], dtype=np.float64),
            acceleration=np.array([0.0, 0.0, 9.8], dtype=np.float64),
            accuracy=3,
            received_at=10.0,
        )
        state.set_phone(sample)
        worker.step(now=10.0)
        public = state.snapshot(now=10.0)
        assert public.phone is not None
        assert public.phone.sequence == 1
        assert public.phone_pose is not None
        assert public.phone_pose.source == "phone"
        assert public.phone_pose.timestamp == pytest.approx(10.0)
        assert public._reuse_tracked_markers is False
        assert state._snapshot_for_composer(10.0)._reuse_tracked_markers is True

        # Mutating a public snapshot copy must not corrupt the live sample or
        # the estimator/state pose shared by the internal composer snapshot.
        first_rotation = public.phone_pose.rotation.copy()
        public.phone_pose.position[0] = 50.0
        public.phone.quaternion[0] = 50.0
        next_public = state.snapshot(now=10.004)
        assert next_public.phone_pose is not None
        assert next_public.phone_pose.position[0] == pytest.approx(0.0)
        assert next_public.phone is not None
        assert next_public.phone.quaternion[0] == pytest.approx(0.0)

        # Producer-side mutation after set_phone is also isolated.
        sample.quaternion[0] = -5.0
        worker.step(now=10.004)
        assert state.phone(copy=False).quaternion[0] == pytest.approx(0.0)

        # A new sequence is still processed through the fast path.
        updated = sample.copy()
        updated.sequence = 2
        updated.received_at = 10.008
        updated.timestamp = 10.008
        updated.quaternion = np.array(
            [0.0, math.sin(math.radians(15.0)), 0.0, math.cos(math.radians(15.0))],
            dtype=np.float64,
        )
        state.set_phone(updated)
        worker.step(now=10.008)
        changed = state.snapshot(now=10.008)
        assert changed.phone is not None and changed.phone.sequence == 2
        assert changed.phone_pose is not None
        assert changed.phone_pose.timestamp == pytest.approx(10.008)
        assert changed.phone_pose.rotation.tobytes() != first_rotation.tobytes()
    finally:
        worker.stop()


class _StubDriver:
    def __init__(self, prediction_ms=0.0):
        self.prediction_ms = prediction_ms
        self.frames = []
        self.prediction_history = []
        self.stats_calls = 0

    def update_frame(self, frame, stamp=None, prediction_ms=None):
        self.frames.append((frame, stamp))
        if prediction_ms is not None:
            self.prediction_ms = float(prediction_ms)
            self.prediction_history.append(self.prediction_ms)

    def stats(self, now=None):
        self.stats_calls += 1
        return DriverLinkStats(
            connected=True,
            send_packets=self.stats_calls,
            prediction_ms=self.prediction_ms,
        )


class _NoPredictionDriver:
    def __init__(self):
        self.frames = []

    def update_frame(self, frame, stamp=None):
        self.frames.append((frame, stamp))

    def stats(self, now=None):
        return DriverLinkStats(connected=False, send_packets=0)


def test_fusion_worker_publishes_adaptive_prediction_horizon():
    config = AppConfig()
    config.camera.fps = 50
    config.tracking.pose_prediction_strength = 100
    state = SharedState()
    # One 20 ms processed-frame interval; the pose is already propagated to
    # the fusion tick, so the 20 ms capture age is not added again.
    state.set_tracking_timing(20.0, 50.0)
    driver = _StubDriver(prediction_ms=42.5)
    composer = PoseComposer(config.tracking)
    estimator = PhonePoseEstimator(neutral_position=config.tracking.manual_hmd_position)
    worker = FusionWorker(state, config, composer, estimator, driver, rate_hz=250)
    assert state.driver_frame() is None

    frame = worker.step(now=10.0)
    published = state.driver_frame()
    assert published is not None
    published_frame, publish_time, prediction_ms = published
    assert published_frame is frame
    assert publish_time == 10.0
    assert prediction_ms == pytest.approx(20.0)
    assert worker.prediction_ms == pytest.approx(20.0)
    assert driver.frames and driver.frames[0][0] is frame
    assert driver.prediction_ms == pytest.approx(20.0)
    status = state.status()
    assert status.driver_connected
    assert status.driver_packets == 1
    assert status.prediction_ms == pytest.approx(20.0)

    # A long capture age (stall) does not inflate the published horizon.
    state.set_tracking_timing(500.0, 50.0)
    worker.step(now=10.002)
    assert state.driver_frame()[2] == pytest.approx(20.0)
    state.set_tracking_timing(20.0, 50.0)

    # Strength scales the derived horizon; zero is exactly zero.
    config.tracking.pose_prediction_strength = 50
    worker.step(now=10.004)
    assert state.driver_frame()[2] == pytest.approx(10.0)
    config.tracking.pose_prediction_strength = 0
    worker.step(now=10.008)
    assert state.driver_frame()[2] == 0.0

    # stop() is safe even when the thread was never started and clears the
    # preview publication so no stale pose survives shutdown.
    worker.stop()
    assert state.driver_frame() is None


def test_fusion_worker_falls_back_to_camera_fps_until_rate_is_measured():
    config = AppConfig()
    config.camera.fps = 60
    config.tracking.pose_prediction_strength = 100
    state = SharedState()
    driver = _NoPredictionDriver()
    composer = PoseComposer(config.tracking)
    estimator = PhonePoseEstimator(neutral_position=config.tracking.manual_hmd_position)
    worker = FusionWorker(state, config, composer, estimator, driver, rate_hz=250)
    worker.step(now=5.0)
    published = state.driver_frame()
    assert published is not None
    _, _, prediction_ms = published
    assert prediction_ms == pytest.approx(1000.0 / 60.0)
    worker.stop()


def test_tracking_preview_draws_driver_pose_without_detections_and_mirrors_it():
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(1280, 720, boards=boards)
    scene.camera_position = np.array([0.0, 1.20, -2.00], dtype=np.float64)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame = CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="webcam",
    )
    config.tracking.markers_enabled = True
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    config.camera.mirror_preview = True
    config.ui.preview_fps = 30
    state = SharedState()

    # A phone-sourced HMD pose off to the right of the camera axis.  With no
    # marker detections, only the driver overlay can show where the driver
    # thinks the device is.
    optical_point = np.array([0.45, 0.15, 1.20], dtype=np.float64)
    world_point = scene.camera_position + rotate(
        scene.camera_rotation, rotate(OPTICAL_TO_VIEW, optical_point)
    )
    driver_pose = Pose(
        position=world_point.copy(),
        rotation=np.array([0.0, 1.0, 0.0, 0.0]),
        timestamp=0.0,
        valid=True,
        source="phone",
    )
    driver_frame = ComposedFrame(hmd=driver_pose, sources={"hmd": "phone"})
    state.set_driver_frame(driver_frame, time.monotonic(), prediction_ms=35.0)

    worker = TrackingWorker(
        state,
        config,
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        camera=_SingleFrameCamera(frame),
    )
    worker.start()
    try:
        preview = None
        overlay_scene = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            preview, overlay_scene, _, sequence = state.preview_frame()
            if preview is not None and sequence > 0:
                break
            time.sleep(0.01)
        assert preview is not None
        assert overlay_scene is not None
        assert worker.markers is not None
        assert all(
            board["state"] == "LOST"
            for board in worker.markers.status()["boards"]
        )
        assert worker.preview_stats()["count"] >= 1

        # The camera pixels stay unannotated; overlays are published as a
        # vector scene that the desktop preview paints natively at display
        # resolution.  The base image itself is flipped for the mirrored view.
        assert np.array_equal(preview, image[:, ::-1])
        assert overlay_scene.mirrored is True
        assert (overlay_scene.width, overlay_scene.height) == (1280, 720)

        projected = scene._project(world_point)
        assert projected is not None
        u, v = projected[0]
        assert 100.0 < u < 1180.0
        cyan_lines = [
            op
            for op in overlay_scene.ops
            if isinstance(op, LineOp)
            and op.color == DRIVER_AXIS_COLOR
            and not op.arrow
        ]
        assert cyan_lines
        assert any(
            min(
                math.hypot(op.start[0] - u, op.start[1] - v),
                math.hypot(op.end[0] - u, op.end[1] - v),
            )
            < 2.0
            for op in cyan_lines
        )
        assert not any(
            isinstance(op, LineOp)
            and op.color == RAW_AXIS_COLOR
            and max(op.start[0], op.end[0]) >= 320
            and max(op.start[1], op.end[1]) >= 120
            for op in overlay_scene.ops
        )
        labels = [
            op
            for op in overlay_scene.ops
            if isinstance(op, TextOp)
            and op.text.startswith("DRIVER HMD phone +")
            and op.text.endswith("ms")
        ]
        assert labels
        assert labels[0].color == DRIVER_AXIS_COLOR
        assert 0 <= labels[0].origin[0] < 1280
        assert 0 <= labels[0].origin[1] < 720
    finally:
        worker.stop()


def test_pipeline_timestamp_sanitizer_handles_overflow():
    from openvrcardboard.pipeline import _finite_timestamp

    for bad in ("bad", None, float("nan"), float("inf"), 10**400):
        stamp = _finite_timestamp(bad)
        assert math.isfinite(stamp) and stamp >= 0.0


def test_tracking_worker_sanitizes_overflowing_calibration_revision():
    config = AppConfig()
    config.camera.horizontal_fov_deg = 65.0
    frame = CameraFrame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=1.0,
        sequence=1,
        width=640,
        height=480,
        source="webcam",
    )
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(640, 480, 65.0),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        camera=_SingleFrameCamera(frame),
    )

    class PhoneCamera:
        def camera_key(self):
            return "phone:test:0"

        def horizontal_fov(self):
            return 65.0

    class OverflowRevisionStore:
        @property
        def revision(self):
            return float("inf")

        def get(self, camera_key, width, height):
            return None

    worker.phone_camera = PhoneCamera()
    worker.phone_calibrations = OverflowRevisionStore()
    phone_frame = type(
        "Frame", (), {"source": "phone", "width": 640, "height": 480}
    )()
    model = worker._camera_model(phone_frame)
    expected = CameraModel.estimate(640, 480, 65.0)
    assert model.fx == pytest.approx(expected.fx)
    assert model.fy == pytest.approx(expected.fy)


def test_tracking_worker_sanitizes_overflowing_phone_fov_fallback():
    config = AppConfig()
    config.camera.horizontal_fov_deg = 10**400
    frame = CameraFrame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=1.0,
        sequence=1,
        width=640,
        height=480,
        source="webcam",
    )
    worker = TrackingWorker(
        SharedState(),
        config,
        CameraModel.estimate(640, 480, 65.0),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        camera=_SingleFrameCamera(frame),
    )

    class PhoneCamera:
        def horizontal_fov(self):
            return 10**400

    worker.phone_camera = PhoneCamera()
    phone_frame = type(
        "Frame", (), {"source": "phone", "width": 640, "height": 480}
    )()
    model = worker._camera_model(phone_frame)
    expected = CameraModel.estimate(640, 480, 65.0)
    assert model.fx == pytest.approx(expected.fx)
    assert model.fy == pytest.approx(expected.fy)
