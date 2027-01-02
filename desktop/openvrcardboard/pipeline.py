"""Tracking loop and 250 Hz pose fusion worker.

``TrackingWorker`` owns the webcam and the optional marker/MediaPipe trackers.
``FusionWorker`` consumes the shared state, advances the phone pose estimator,
composes driver poses with :class:`PoseComposer` and feeds the UDP driver link.
"""

from __future__ import annotations

import logging
import math
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .boards import boards_from_config
from .calibration import CameraModel
from .camera import CameraCapture, CameraRouter, FrameRateMeter
from .config import AppConfig
from .driver_link import DriverLink
from .fusion import (
    ComposedFrame,
    PhonePoseEstimator,
    PoseComposer,
    build_driver_previews,
    prediction_horizon_ms,
)
from .markers import BoardTracker
from .overlay import LabelLayout, OverlayScene, SceneCv2
from .pose_geometry import BodyObservation
from .pose_tracking import (
    BodyTracker,
    HandTracker,
    TrackingUnavailable,
)
from .protocol import DeviceId
from .state import SharedState

LOGGER = logging.getLogger(__name__)

# The preparation queue is a one-frame hand-off, so a healthy tracking thread
# briefly blocks ``put`` on many frames.  Smooth the wait and only treat a
# sustained wait above the frame budget as load: fast preview rendering must
# not be throttled by ordinary hand-offs or single scheduling spikes.
_BACKPRESSURE_WAIT_EMA_ALPHA = 0.1
_BACKPRESSURE_ENTER_WAIT_S = 0.008
_BACKPRESSURE_RELEASE_WAIT_S = 0.004
# While tracking is genuinely behind, keep the preview alive but at most 10 Hz.
_BACKPRESSURE_PREVIEW_INTERVAL_S = 0.1
# Smooth capture-to-tracking latency for status/diagnostics; the first sample
# is used directly.
_CAPTURE_AGE_EMA_ALPHA = 0.2
# A gap well beyond the current processed cadence is a tracking stall/catch-up,
# not a new steady frame rate.  Restart the rate window at the first frame
# after the stall so recovery does not temporarily inflate the prediction
# horizon.
_PROCESSED_STALL_GAP_MIN_S = 0.15
_PROCESSED_STALL_GAP_RATE_FACTOR = 3.0
_UNSET = object()


def _finite_timestamp(value: Any) -> float:
    """Return a valid non-negative timestamp, falling back to monotonic time."""
    try:
        stamp = float(value)
    except (TypeError, ValueError, OverflowError):
        return time.monotonic()
    if not math.isfinite(stamp) or stamp < 0.0:
        return time.monotonic()
    return stamp


def _downscale_preview(cv2, image, target_width: int, target_height: int):
    """Return a smooth, inexpensive preview-sized copy of ``image``.

    A direct ``INTER_AREA`` resize from 1080p to the preview surface takes
    several milliseconds in software.  Repeated exact halving with
    ``INTER_AREA`` (releasing the GIL) followed by one bilinear pass keeps the
    anti-aliased quality while cutting the cost to well under a millisecond.
    """
    height, width = image.shape[:2]
    current = image
    current_width = int(width)
    current_height = int(height)
    while current_width >= target_width * 2:
        next_width = current_width // 2
        if next_width < target_width:
            break
        next_height = max(
            target_height,
            int(round(current_height * next_width / max(1, current_width))),
        )
        if next_width <= 0 or next_height <= 0:
            break
        current = cv2.resize(
            current,
            (next_width, next_height),
            interpolation=cv2.INTER_AREA,
        )
        current_width, current_height = next_width, next_height
    return cv2.resize(
        current,
        (int(target_width), int(target_height)),
        interpolation=cv2.INTER_LINEAR,
    )


def _copy_preview_image(cv2, image, mirrored: bool) -> np.ndarray:
    """Return a contiguous full-resolution copy of the published preview."""
    if mirrored:
        if cv2 is not None:
            try:
                return cv2.flip(image, 1)
            except Exception:
                pass
        return np.ascontiguousarray(image[:, ::-1])
    return image.copy()


def _scale_preview_surface_bgra(
    cv2,
    image,
    target_width: int,
    target_height: int,
    *,
    mirrored: bool,
) -> Optional[np.ndarray]:
    """Scale (and optionally mirror) directly into a BGRA preview surface.

    For reductions up to 2x, OpenCV's 4-channel ``warpAffine`` combines the
    optional horizontal flip, the linear resample and BGRA conversion in one
    pass with edge replication, avoiding a full-resolution flipped copy and a
    separate 3-channel resize.  The pixel centres match ``cv2.flip`` followed
    by ``cv2.resize(..., INTER_LINEAR)`` to within one LSB.  Larger reductions
    return ``None`` so the caller keeps the stepped ``INTER_AREA`` downscale
    in :func:`_downscale_preview` and its anti-aliasing quality.
    """
    try:
        height, width = image.shape[:2]
    except Exception:
        return None
    try:
        width = int(width)
        height = int(height)
        target_width = int(target_width)
        target_height = int(target_height)
    except (TypeError, ValueError, OverflowError):
        return None
    if width <= 0 or height <= 0 or target_width <= 0 or target_height <= 0:
        return None
    if width >= target_width * 2:
        return None
    surface = _preview_surface_bgra(cv2, image)
    if surface is None:
        return None
    sx = float(target_width) / float(width)
    sy = float(target_height) / float(height)
    if mirrored:
        matrix_values = (
            (-sx, 0.0, (width - 0.5) * sx - 0.5),
            (0.0, sy, 0.5 * sy - 0.5),
        )
    else:
        matrix_values = (
            (sx, 0.0, 0.5 * sx - 0.5),
            (0.0, sy, 0.5 * sy - 0.5),
        )
    matrix = np.asarray(matrix_values, dtype=np.float32)
    try:
        result = cv2.warpAffine(
            surface,
            matrix,
            (target_width, target_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        return None
    if result is None or result.shape[:2] != (target_height, target_width):
        return None
    return result


def _preview_surface_bgra(cv2, image):
    """Return a 32-bit BGRA preview surface for QImage's native format.

    Qt's raster backend can wrap a ``Format_RGB32`` image into a ``QPixmap``
    without converting pixels, but a 3-channel ``Format_BGR888`` image forces
    a full-frame format conversion on the GUI thread on every preview update.
    Doing the conversion here keeps that work on the tracking preview worker.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2BGRA)
    if array.ndim != 3:
        return None
    channels = int(array.shape[2])
    if channels == 4:
        return array if array.flags.c_contiguous else np.ascontiguousarray(array)
    if channels != 3:
        return None
    return cv2.cvtColor(array, cv2.COLOR_BGR2BGRA)


def _bake_preview_overlays(
    display_image: np.ndarray,
    scene,
    width: int,
    height: int,
) -> bool:
    """Render ``scene`` directly into a BGRA display surface off the GUI thread.

    Painting the native vector overlays onto the already-scaled surface avoids
    re-rasterising every polygon and text glyph on the GUI thread at 30 Hz.
    The result is pixel-identical because the surface matches the exact paint
    rectangle, so the GUI only has to upload and blit one image.  This requires
    a running ``QGuiApplication`` and the optional Qt UI dependency; callers
    otherwise keep painting the scene on the GUI thread.
    """
    if scene is None or not getattr(scene, "ops", None):
        return False
    array = np.asarray(display_image)
    if (
        array.ndim != 3
        or array.shape[2] != 4
        or array.dtype != np.uint8
        or not array.flags.c_contiguous
        or int(array.shape[1]) != int(width)
        or int(array.shape[0]) != int(height)
    ):
        return False
    try:
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QGuiApplication, QImage, QPainter

        from .ui.overlay_painter import paint_overlay_scene
    except Exception:
        return False
    if QGuiApplication.instance() is None:
        return False
    image = QImage(
        array.data,
        int(width),
        int(height),
        int(array.strides[0]),
        QImage.Format.Format_RGB32,
    )
    if image.isNull():
        return False
    painter = QPainter(image)
    if not painter.isActive():
        painter.end()
        return False
    try:
        paint_overlay_scene(
            painter,
            scene,
            QRectF(0.0, 0.0, float(width), float(height)),
        )
    finally:
        painter.end()
    return True


def _preview_display_size(
    image_width: int,
    image_height: int,
    preview_width: int,
    target: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    """Return the off-thread preview size, or ``(0, 0)`` if no resize is needed.

    The Preview widget reports the exact rectangle it will paint, so the
    tracking worker can scale the display copy to that size and the GUI does
    a 1:1 blit instead of a smooth scale.  The configured ``ui.preview_width``
    still caps the resolution and is used until the widget has reported a
    size.  Small source frames are never upscaled here; Qt's smooth transform
    handles that case on the GUI thread.
    """
    width = int(image_width)
    height = int(image_height)
    if width <= 0 or height <= 0:
        return (0, 0)
    cap = int(preview_width or 0)
    desired_width = 0
    if target is not None:
        try:
            target_width = int(target[0])
        except (TypeError, ValueError, IndexError, OverflowError):
            target_width = 0
        if target_width > 0:
            desired_width = target_width
    if desired_width <= 0 and cap > 0:
        desired_width = cap
    if desired_width <= 0:
        return (0, 0)
    if cap > 0 and desired_width > cap:
        desired_width = cap
    if desired_width >= width:
        return (0, 0)
    desired_height = max(
        1,
        int(round(height * desired_width / max(1, width))),
    )
    if desired_height <= 0:
        return (0, 0)
    return (desired_width, desired_height)


def gpu_artifact_rates(config: AppConfig) -> tuple[float, float]:
    """Return canonical CUDA output-plane cadences for a configuration.

    Full-resolution BGR is only consumed by the preview/calibration paths, so
    it is generated at the preview cadence instead of every camera frame.
    The MediaPipe RGB plane is skipped entirely while hand and body tracking
    are both disabled.  ``0`` means every frame and a negative value disables
    a plane.
    """
    preview_fps = float(getattr(config.ui, "preview_fps", 30) or 0.0)
    color_fps = preview_fps if preview_fps > 0.0 else -1.0
    tracking = config.tracking
    if tracking.hands_enabled or tracking.body_enabled:
        inference_fps = float(max(1, int(tracking.mediapipe_max_fps)))
    else:
        inference_fps = -1.0
    return color_fps, inference_fps


def _inference_dimensions(
    width: int, height: int, max_width: int, max_height: int
) -> tuple[int, int]:
    """Return the ``(height, width)`` MediaPipe input for a camera frame."""
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        return max(0, height), max(0, width)
    if max_width <= 0 and max_height <= 0:
        return height, width
    scale = 1.0
    if max_width > 0:
        scale = min(scale, float(max_width) / width)
    if max_height > 0:
        scale = min(scale, float(max_height) / height)
    if scale >= 1.0:
        return height, width
    target_width = max(2, int(round(width * scale)))
    target_height = max(2, int(round(height * scale)))
    return target_height, target_width


def _resize_for_inference(image, max_width: int, max_height: int):
    """Downscale a camera frame before MediaPipe inference.

    MediaPipe's hand and pose networks internally crop to a small square, so
    feeding a 1080p frame only adds RGB conversion and cache pressure. Marker
    detection still runs on the full-resolution frame. ``max_width=0`` and
    ``max_height=0`` leave the frame untouched; a zero side preserves the
    camera aspect ratio.
    """
    if max_width <= 0 and max_height <= 0:
        return image
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return image
    target_height, target_width = _inference_dimensions(
        width, height, max_width, max_height
    )
    if target_height == height and target_width == width:
        return image
    try:
        import cv2
    except ImportError:
        # Nearest-neighbour fallback: slower than cv2 but always available.
        rows = np.linspace(0, height - 1, target_height).astype(np.int32)
        columns = np.linspace(0, width - 1, target_width).astype(np.int32)
        return image[rows][:, columns]
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _run_tracker(
    tracker: Any,
    image: Optional[np.ndarray],
    timestamp: float,
    *,
    rgb: Optional[np.ndarray] = None,
    model: Optional[CameraModel] = None,
) -> Any:
    """Invoke a MediaPipe tracker thread-safely with explicit frame context.

    Tracker instances are shared with the preview thread, which reads their
    drawing configuration. Passing the active camera model per call avoids
    mutating ``tracker.model`` from the inference thread while preview may be
    rendering an older frame.
    """
    return tracker.process(image, timestamp, rgb=rgb, model=model)


class _InferenceWorker:
    """One-slot MediaPipe worker, decoupled from marker detection.

    Marker detection is the latency-critical path for the head pose.  Running
    hand and body inference on the same thread made a slow pose model delay
    every camera frame.  This worker keeps only the newest submitted frame, so
    inference can never build a backlog, and the tracking loop continues to
    detect markers while it runs.
    """

    def __init__(self, state: SharedState, config: AppConfig,
                 hands: Optional[HandTracker], body: Optional[BodyTracker]):
        self.state = state
        self.config = config
        self.hands = hands
        self.body = body
        self.inference_ms = 0.0
        self._lock = threading.Lock()
        self._job: Optional[
            tuple[
                Optional[np.ndarray],
                float,
                Optional[CameraModel],
                Optional[np.ndarray],
                Optional[tuple[int, int]],
            ]
        ] = None
        self._results: Optional[
            tuple[float, dict, Optional[BodyObservation], Optional[CameraModel]]
        ] = None
        self._published_hands: Any = _UNSET
        self._published_body: Any = _UNSET
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = None
            self._stop.clear()
            with self._lock:
                self._job = None
                self._results = None
                self.inference_ms = 0.0
            self._published_hands = _UNSET
            self._published_body = _UNSET
            thread = threading.Thread(
                target=self._loop, name="openvrcardboard-mediapipe", daemon=True
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                self._stop.set()
                raise

    @property
    def alive(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def stop(self, timeout: float = 2.0) -> bool:
        """Stop the worker and report whether its thread actually exited.

        Callers share the MediaPipe tracker instances with the preview thread
        and close them on shutdown.  Closing while inference is still inside a
        native call would be a use-after-free, so a timed-out join reports
        ``False`` and lets the caller defer tracker cleanup.
        """
        with self._lifecycle_lock:
            self._stop.set()
            self._ready.set()
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=timeout)
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
            return self._thread is None

    def submit(
        self,
        image: Optional[np.ndarray],
        timestamp: float,
        model: Optional[CameraModel] = None,
        inference_rgb: Optional[np.ndarray] = None,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> None:
        if image is None and inference_rgb is None:
            return
        with self._lock:
            self._job = (
                image,
                _finite_timestamp(timestamp),
                model,
                inference_rgb,
                frame_size,
            )
        self._ready.set()

    def latest(
        self,
    ) -> Optional[
        tuple[float, dict, Optional[BodyObservation], Optional[CameraModel]]
    ]:
        with self._lock:
            return self._results

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._ready.wait(0.1)
            self._ready.clear()
            if self._stop.is_set():
                return
            with self._lock:
                job = self._job
                self._job = None
            if job is None:
                continue
            image, timestamp, model, prepared_rgb, frame_size = job
            started = time.perf_counter()
            hands: dict = {}
            body = None
            inference_rgb = None
            if prepared_rgb is not None and (
                image is not None or frame_size is not None
            ):
                candidate = np.asarray(prepared_rgb)
                source_size: Optional[tuple[int, int]] = None
                if image is not None:
                    try:
                        source_size = (int(image.shape[1]), int(image.shape[0]))
                    except (
                        AttributeError,
                        IndexError,
                        TypeError,
                        ValueError,
                        OverflowError,
                    ):
                        source_size = None
                elif frame_size is not None:
                    try:
                        source_size = (int(frame_size[0]), int(frame_size[1]))
                    except (
                        TypeError,
                        ValueError,
                        IndexError,
                        KeyError,
                        OverflowError,
                    ):
                        source_size = None
                if (
                    source_size is not None
                    and source_size[0] > 0
                    and source_size[1] > 0
                ):
                    target_height, target_width = _inference_dimensions(
                        source_size[0],
                        source_size[1],
                        self.config.tracking.inference_width,
                        self.config.tracking.inference_height,
                    )
                    if (
                        candidate.ndim == 3
                        and candidate.shape[2] == 3
                        and candidate.dtype == np.uint8
                        and candidate.shape[0] == target_height
                        and candidate.shape[1] == target_width
                    ):
                        if not candidate.flags["C_CONTIGUOUS"]:
                            candidate = np.ascontiguousarray(candidate)
                        inference_rgb = candidate
            if inference_rgb is not None:
                # GPU-prepared RGB is already the exact downsized image
                # MediaPipe needs: no BGR->RGB copy or CPU resize per frame.
                inference_image = image
            elif image is not None:
                inference_image = _resize_for_inference(
                    image,
                    self.config.tracking.inference_width,
                    self.config.tracking.inference_height,
                )
            else:
                # A GPU frame whose inference plane was skipped (cadence) or
                # failed shape validation has neither BGR nor RGB input.
                continue
            if self.hands is not None:
                try:
                    # Marker detection and MediaPipe must use the intrinsics
                    # of the camera that produced this frame.  The router can
                    # switch between the local webcam and the phone without
                    # restarting the trackers, so pass the model explicitly
                    # instead of mutating a tracker shared with preview.
                    hands = _run_tracker(
                        self.hands,
                        inference_image,
                        timestamp,
                        rgb=inference_rgb,
                        model=model,
                    )
                    # A throttled MediaPipe result is the exact same cached
                    # mapping every frame until the next inference runs.  It
                    # has already been published with its own timestamp, so
                    # republishing it would only copy the state and relock it.
                    if hands is not self._published_hands:
                        # A throttled MediaPipe result still describes the
                        # frame it was inferred from.  Publishing it with the
                        # camera timestamp would make a stale pose look fresh.
                        hand_time = max(
                            (
                                observation.timestamp
                                for observation in hands.values()
                            ),
                            default=timestamp,
                        )
                        self.state.set_hands(hands, hand_time)
                        self._published_hands = hands
                except Exception as exc:
                    LOGGER.debug("hand tracking failed: %s", exc)
            if self.body is not None:
                try:
                    body = _run_tracker(
                        self.body,
                        inference_image,
                        timestamp,
                        rgb=inference_rgb,
                        model=model,
                    )
                    if body is not self._published_body:
                        body_time = (
                            body.timestamp
                            if body is not None and body.timestamp > 0.0
                            else timestamp
                        )
                        self.state.set_body(body, body_time)
                        self._published_body = body
                except Exception as exc:
                    LOGGER.debug("body tracking failed: %s", exc)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self.inference_ms = elapsed_ms
                self._results = (timestamp, hands, body, model)


@dataclass(slots=True)
class _PreparedFrame:
    """A camera frame plus its asynchronously detected marker corners."""

    image: Optional[np.ndarray]
    timestamp: float
    model: CameraModel
    prepared: Optional[Any] = None
    error: Optional[BaseException] = None
    inference_rgb: Optional[np.ndarray] = None
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class _PreviewJob:
    """Snapshot of one detected frame waiting for the preview worker."""

    image: np.ndarray
    timestamp: float
    model: CameraModel
    detections: dict
    hands: dict
    body: Optional[BodyObservation]
    # Intrinsics of the frame MediaPipe actually processed.  It can lag the
    # marker frame briefly after a source switch, and observations carry pixel
    # landmarks in that inference frame's coordinate system.
    inference_model: Optional[CameraModel] = None


class TrackingWorker:
    """Camera capture plus marker, hand and body inference."""

    def __init__(
        self,
        state: SharedState,
        config: AppConfig,
        model: CameraModel,
        camera_position,
        camera_rotation,
        camera: Optional[CameraCapture] = None,
        phone_camera=None,
        phone_calibrations=None,
    ):
        self.state = state
        self.config = config
        self.model = model
        self.camera_position = np.asarray(camera_position, dtype=np.float64).reshape(3)
        self.camera_rotation = np.asarray(camera_rotation, dtype=np.float64).reshape(4)
        self.boards = boards_from_config(config.tracking)
        base_camera = camera or CameraCapture(
            config.camera,
            marker_ids=(
                config.tracking.hmd_marker_id,
                config.tracking.left_marker_id,
                config.tracking.right_marker_id,
            ),
            boards=self.boards,
        )
        self.base_camera = base_camera
        self.phone_camera = phone_camera
        self.phone_calibrations = phone_calibrations
        self.camera = (
            CameraRouter(
                base_camera,
                phone_camera,
                timeout_s=float(getattr(config.phone, "camera_timeout_s", 0.5)),
            )
            if phone_camera is not None
            else base_camera
        )
        self.frames_processed = 0
        self.frames_skipped = 0
        # Actual processed (not delivered) frame rate feeds the adaptive
        # prediction horizon and smoothed capture age is reported for
        # diagnostics.  Skipped frames never update the processed-rate meter.
        self.processed_fps = 0.0
        self.capture_age_ms = 0.0
        self._processed_meter = FrameRateMeter()
        self._last_processed_at: Optional[float] = None
        self._capture_age_ema: Optional[float] = None
        self._preview_timings: deque[float] = deque(maxlen=240)
        self._preview_timing_lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._preview_ready = threading.Event()
        self._preview_stop = threading.Event()
        self._preview_job: Optional[_PreviewJob] = None
        self._preview_thread: Optional[threading.Thread] = None
        # True while tracking is genuinely under load (the preparation queue
        # wait stays high).  The preview worker then slows to a few updates per
        # second so overlay recording and mirroring cannot steal the CPU and
        # GIL budget that the tracking pipeline needs.  Queue wait is smoothed
        # so a normal hand-off or a single scheduling spike never throttles
        # preview.
        self._pipeline_backpressure = False
        self._queue_wait_ema = 0.0
        self._last_preview_render = 0.0
        self._frame_models: dict[tuple, CameraModel] = {}
        self._phone_model_cache: dict[tuple[int, int, str], Optional[CameraModel]] = {}
        self._phone_models_revision: Optional[int] = None
        # Board primary marker ID -> OpenVR device ID whose composed pose is
        # compared with the board's raw detection on the preview overlay.
        self._marker_devices = {
            int(config.tracking.hmd_marker_id): int(DeviceId.HMD),
            int(config.tracking.left_marker_id): int(DeviceId.LEFT),
            int(config.tracking.right_marker_id): int(DeviceId.RIGHT),
        }
        # Shared per-frame text layout keeps overlay labels stable and avoids
        # overlaps across marker, hand and body annotations without changing
        # any marker or skeleton geometry.
        self._label_layout = LabelLayout()

        self.markers: Optional[BoardTracker] = None
        self.hands: Optional[HandTracker] = None
        self.body: Optional[BodyTracker] = None
        self.inference: Optional[_InferenceWorker] = None
        self._init_errors: list[str] = []

        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._feed_thread: Optional[threading.Thread] = None
        self._prepared_queue: Optional[queue.Queue[_PreparedFrame]] = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    def preview_stats(self) -> dict:
        """Timing summary of the preview scene recording/mirroring path."""
        with self._preview_timing_lock:
            timings = sorted(float(value) for value in self._preview_timings)
        count = len(timings)
        if count == 0:
            return {"count": 0, "mean_ms": 0.0, "p95_ms": 0.0}
        return {
            "count": count,
            "mean_ms": round(sum(timings) / count, 3),
            "p95_ms": round(timings[min(count - 1, int(count * 0.95))], 3),
        }

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start_locked()

    def _start_locked(self) -> None:
        if self._running:
            return
        for name in ("_thread", "_feed_thread", "_preview_thread"):
            old = getattr(self, name)
            if old is not None and old.is_alive():
                LOGGER.warning(
                    "tracking worker is still stopping; not starting another worker"
                )
                return
        # OpenCV releases the GIL while scanning for markers, but Python's
        # default 5 ms switch interval lets the PnP/EKF and preview threads
        # hold the GIL long enough to delay detection's return and next frame.
        # A 1 ms cap keeps 240 Hz hand-offs responsive without the overhead of
        # sub-millisecond switching.
        try:
            if float(sys.getswitchinterval()) > 0.001:
                sys.setswitchinterval(0.001)
        except Exception:
            pass
        self._stop.clear()
        self._init_errors.clear()
        self._frame_models.clear()
        self._phone_model_cache.clear()
        self._phone_models_revision = None
        self._label_layout.clear()
        self.processed_fps = 0.0
        self.capture_age_ms = 0.0
        self._processed_meter.reset()
        self._last_processed_at = None
        self._capture_age_ema = None
        self.state.set_tracking_timing(0.0, 0.0)
        try:
            set_rates = getattr(self.phone_camera, "set_artifact_rates", None)
            if callable(set_rates):
                color_fps, inference_fps = gpu_artifact_rates(self.config)
                try:
                    set_rates(color_fps, inference_fps)
                except Exception:
                    LOGGER.debug(
                        "could not set phone artifact rates", exc_info=True
                    )
            self._init_trackers()
            self.state.set_hand_input_options(
                self.config.tracking.hand_inputs,
                self.config.tracking.hand_trigger_pinch,
            )
            for note in self._init_errors:
                self.state.add_note(note)
            if self.hands is not None or self.body is not None:
                self.inference = _InferenceWorker(
                    self.state, self.config, self.hands, self.body
                )
                self.inference.start()
            self.camera.start()
            self._running = True
            # Prepare marker corners on a dedicated thread so the tracking
            # thread can solve the previous frame's PnP/EKF update and draw its
            # preview while OpenCV searches the next frame.  OpenCV releases
            # the GIL inside detectMarkers, so the two stages genuinely run in
            # parallel.
            self._prepared_queue = queue.Queue(maxsize=1)
            self._preview_stop.clear()
            self._preview_ready.clear()
            self._pipeline_backpressure = False
            self._queue_wait_ema = 0.0
            self._last_preview_render = 0.0
            with self._preview_lock:
                self._preview_job = None
            preview_thread = threading.Thread(
                target=self._preview_loop,
                name="openvrcardboard-preview",
                daemon=True,
            )
            preview_thread.start()
            self._preview_thread = preview_thread
            feed_thread = threading.Thread(
                target=self._feed_loop, name="openvrcardboard-capture", daemon=True
            )
            feed_thread.start()
            self._feed_thread = feed_thread
            thread = threading.Thread(
                target=self._loop, name="openvrcardboard-tracking", daemon=True
            )
            thread.start()
            self._thread = thread
        except Exception:
            self.stop()
            raise
        LOGGER.info("tracking worker started")

    def _init_trackers(self) -> None:
        tracking = self.config.tracking
        if tracking.markers_enabled and self.markers is None:
            try:
                self.markers = BoardTracker(
                    self.model,
                    self.camera_position,
                    self.camera_rotation,
                    boards=self.boards,
                    dictionary=self.config.camera.dictionary,
                    detection_width=self.config.camera.marker_detection_width,
                    refine_pose=self.config.camera.marker_refine_pose,
                    max_reprojection_error=self.config.camera.max_reprojection_error,
                    hold_time_s=tracking.marker_hold_s,
                    lost_timeout_s=tracking.marker_lost_s,
                    reacquire_frames=tracking.marker_reacquire_frames,
                    process_noise=tracking.marker_process_noise,
                    angular_process_noise=tracking.marker_angular_noise,
                    adaptive_noise=tracking.marker_adaptive_noise,
                    static_noise_scale=tracking.marker_static_noise_scale,
                    exposure_s=tracking.marker_exposure_s,
                    min_markers_tracking=tracking.marker_min_markers,
                    min_confidence=tracking.marker_min_confidence,
                    lost_position_sigma_m=tracking.marker_lost_position_sigma_m,
                    lost_orientation_sigma_deg=(
                        tracking.marker_lost_orientation_sigma_deg
                    ),
                    reinitialize_gap_s=tracking.marker_reinitialize_gap_s,
                )
                # Fail early when OpenCV is missing or the dictionary is bad.
                self.markers._load_cv2()
                self.markers._make_detector()
                self.state.set_marker_tracker(self.markers)
            except Exception as exc:
                self._init_errors.append(f"marker tracking unavailable: {exc}")
                LOGGER.warning("marker tracking unavailable: %s", exc)
                self.markers = None
                self.state.set_marker_tracker(None)
        if tracking.hands_enabled and self.hands is None:
            try:
                self.hands = HandTracker(
                    self.model,
                    self.camera_position,
                    self.camera_rotation,
                    max_fps=tracking.mediapipe_max_fps,
                    swap_hands=tracking.hand_swap,
                    landmark_cutoff=tracking.landmark_cutoff,
                    landmark_beta=tracking.landmark_beta,
                    delegate=tracking.mediapipe_delegate,
                    model_dir=tracking.model_dir or None,
                )
                self.hands._ensure()
            except TrackingUnavailable as exc:
                self._init_errors.append(f"hand tracking unavailable: {exc}")
                LOGGER.warning("hand tracking unavailable: %s", exc)
                self.hands = None
        if tracking.body_enabled and self.body is None:
            try:
                self.body = BodyTracker(
                    self.model,
                    self.camera_position,
                    self.camera_rotation,
                    body_scale=tracking.body_scale,
                    position_offset=tracking.body_position_offset,
                    max_fps=tracking.mediapipe_max_fps,
                    roles=tracking.tracker_roles[: self.config.driver.tracker_count],
                    pose_model=tracking.body_model,
                    min_visibility=tracking.body_min_visibility,
                    landmark_cutoff=tracking.landmark_cutoff,
                    landmark_beta=tracking.landmark_beta,
                    delegate=tracking.mediapipe_delegate,
                    model_dir=tracking.model_dir or None,
                )
                self.body._ensure()
            except TrackingUnavailable as exc:
                self._init_errors.append(f"body tracking unavailable: {exc}")
                LOGGER.warning("body tracking unavailable: %s", exc)
                self.body = None

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        was_active = bool(
            self._running
            or self._thread is not None
            or self._feed_thread is not None
            or self._preview_thread is not None
            or self.inference is not None
            or self.markers is not None
            or self.hands is not None
            or self.body is not None
        )
        self._running = False
        self._stop.set()
        lingering: list[str] = []
        for name in ("_thread", "_feed_thread"):
            thread = getattr(self, name)
            if thread is not None:
                if thread is not threading.current_thread():
                    thread.join(timeout=2.0)
                if thread.is_alive():
                    lingering.append(name)
                else:
                    setattr(self, name, None)
            else:
                setattr(self, name, None)
        self._prepared_queue = None
        self._preview_stop.set()
        self._preview_ready.set()
        preview_thread = self._preview_thread
        if preview_thread is not None:
            if preview_thread is not threading.current_thread():
                preview_thread.join(timeout=2.0)
            if preview_thread.is_alive():
                lingering.append("_preview_thread")
            else:
                self._preview_thread = None
        with self._preview_lock:
            self._preview_job = None
        self.camera.stop()
        if self.inference is not None:
            inference = self.inference
            self.inference = None
            if not inference.stop():
                lingering.append("inference")
        trackers = [
            tracker
            for tracker in (self.hands, self.body, self.markers)
            if tracker is not None
        ]
        self.hands = None
        self.body = None
        self.markers = None
        if lingering:
            # Never close MediaPipe/OpenCV objects while a timed-out worker
            # thread may still be inside a native call.  Dropping our
            # references lets the worker release them when it finally exits.
            LOGGER.warning(
                "tracking worker stopped with worker threads still running (%s); "
                "deferring tracker close",
                ", ".join(lingering),
            )
        else:
            for tracker in trackers:
                try:
                    tracker.close()
                except Exception:
                    LOGGER.debug("tracker close failed", exc_info=True)
        self.state.clear_markers()
        if was_active:
            LOGGER.info("tracking worker stopped")

    def __enter__(self) -> "TrackingWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def _camera_model(self, frame) -> CameraModel:
        """Pick intrinsics for the source that produced ``frame``.

        A phone can be calibrated per camera key, which is persisted by the
        desktop and takes precedence over the approximate FOV in its hello
        message. Uncalibrated phones use that reported FOV, or the configured
        generic default when the handshake has none, so marker PnP and body
        scaling never inherit the local webcam's calibration file.
        """
        if frame.source == "phone" and self.phone_camera is not None:
            camera_key = ""
            getter = getattr(self.phone_camera, "camera_key", None)
            if callable(getter):
                try:
                    camera_key = str(getter() or "")
                except (TypeError, ValueError, OverflowError):
                    camera_key = ""
            if self.phone_calibrations is not None and camera_key:
                try:
                    revision = int(self.phone_calibrations.revision)
                except (AttributeError, TypeError, ValueError, OverflowError):
                    revision = None
                if revision is not None:
                    if self._phone_models_revision != revision:
                        self._phone_model_cache.clear()
                        self._phone_models_revision = revision
                    phone_cache_key = (
                        int(frame.width),
                        int(frame.height),
                        camera_key,
                    )
                    if phone_cache_key not in self._phone_model_cache:
                        try:
                            model = self.phone_calibrations.get(
                                camera_key, frame.width, frame.height
                            )
                        except (AttributeError, TypeError, ValueError, OverflowError):
                            model = None
                        self._phone_model_cache[phone_cache_key] = model
                    model = self._phone_model_cache[phone_cache_key]
                    if model is not None:
                        return model
            try:
                fov = float(self.phone_camera.horizontal_fov())
            except (AttributeError, TypeError, ValueError, OverflowError):
                fov = 0.0
            if not 10.0 <= fov <= 150.0:
                try:
                    fov = float(
                        getattr(
                            getattr(self.config, "camera", None),
                            "horizontal_fov_deg",
                            65.0,
                        )
                        or 65.0
                    )
                except (TypeError, ValueError, OverflowError):
                    fov = 0.0
                if not 10.0 <= fov <= 150.0:
                    fov = 65.0
            phone_fov_cache_key = (
                "phone",
                int(frame.width),
                int(frame.height),
                round(fov, 3),
            )
            model = self._frame_models.get(phone_fov_cache_key)
            if model is None:
                model = CameraModel.estimate(
                    frame.width, frame.height, fov
                )
                self._frame_models[phone_fov_cache_key] = model
            return model
        # The camera fallback ladder can negotiate a lower resolution than the
        # configured mode (for example 1280x720 instead of 1920x1080).  All
        # overlays and MediaPipe pixel coordinates must use intrinsics scaled
        # to the actual frame, not the configured resolution, otherwise every
        # projection is offset from the real image.
        width = int(getattr(frame, "width", 0) or 0)
        height = int(getattr(frame, "height", 0) or 0)
        if width <= 0 or height <= 0:
            return self.model
        if width == self.model.width and height == self.model.height:
            return self.model
        local_cache_key = ("local", width, height)
        cached = self._frame_models.get(local_cache_key)
        if cached is None:
            cached = self.model.scaled(width, height)
            self._frame_models[local_cache_key] = cached
        return cached

    def _submit_preview(
        self,
        image: np.ndarray,
        timestamp: float,
        model: CameraModel,
        detections: dict,
        hands: dict,
        body: Optional[BodyObservation],
        inference_model: Optional[CameraModel] = None,
    ) -> None:
        job = _PreviewJob(
            image=image,
            timestamp=timestamp,
            model=model,
            detections=detections,
            hands=hands,
            body=body,
            inference_model=inference_model,
        )
        with self._preview_lock:
            self._preview_job = job
            self._preview_ready.set()

    def _preview_loop(self) -> None:
        while not self._preview_stop.is_set():
            self._preview_ready.wait(0.1)
            with self._preview_lock:
                job = self._preview_job
                self._preview_job = None
                self._preview_ready.clear()
            if self._preview_stop.is_set():
                return
            if job is None or not self.state.preview_enabled:
                continue
            now = time.monotonic()
            if self._pipeline_backpressure and (
                now - self._last_preview_render
                < _BACKPRESSURE_PREVIEW_INTERVAL_S
            ):
                # Keep the UI alive during sustained tracking load, but let
                # the tracking pipeline win the CPU/GIL most of the time.
                continue
            try:
                self._render_preview(job)
            except Exception:
                LOGGER.debug("preview rendering failed", exc_info=True)
            self._last_preview_render = time.monotonic()

    def _render_preview(self, job: _PreviewJob) -> None:
        if not self.state.preview_enabled:
            return
        preview_started = time.perf_counter()
        now = time.monotonic()
        driver_poses = None
        if self.markers is not None:
            try:
                published = self.state.driver_frame()
                if published is not None:
                    driver_frame, frame_time, prediction_ms = published
                    driver_poses = build_driver_previews(
                        driver_frame, frame_time, now, prediction_ms
                    )
            except Exception:
                driver_poses = None
        mirror = bool(getattr(self.config.camera, "mirror_preview", False))
        real_cv2: Any = None
        try:
            import cv2 as _cv2

            real_cv2 = _cv2
        except ImportError:
            pass
        try:
            image_height, image_width = job.image.shape[:2]
        except Exception:
            image_width, image_height = 1280, 720
        self._label_layout.begin_frame(now, image_width, image_height)
        scene = OverlayScene(
            width=int(image_width),
            height=int(image_height),
            mirrored=mirror,
        )
        canvas = SceneCv2(scene, real_cv2)
        if self.markers is not None and (job.detections or driver_poses is not None):
            try:
                self.markers.draw(
                    job.image,
                    job.detections,
                    now=now,
                    driver_poses=driver_poses,
                    marker_devices=self._marker_devices,
                    cv2_module=canvas,
                    model=job.model,
                    label_layout=self._label_layout,
                )
            except Exception:
                pass
        if self.hands is not None and job.hands:
            try:
                self.hands.draw(
                    job.image,
                    job.hands,
                    cv2_module=canvas,
                    model=job.inference_model or job.model,
                    now=now,
                    label_layout=self._label_layout,
                )
            except Exception:
                pass
        if self.body is not None and job.body is not None:
            try:
                self.body.draw(
                    job.image,
                    job.body,
                    cv2_module=canvas,
                    model=job.inference_model or job.model,
                    now=now,
                    label_layout=self._label_layout,
                )
            except Exception:
                pass
        # The camera pixels stay unannotated.  Overlays are painted natively
        # at widget resolution by the desktop preview from this vector scene.
        # The UI setting caps the displayed preview size and the Preview
        # widget reports the exact rectangle it paints.  Scaling here with cv2
        # (which releases the GIL and runs off the GUI thread) avoids a smooth
        # Qt image scale on every preview update, which used to starve the
        # tracking loop and cause visible pose hitching.
        preview_width = 0
        try:
            ui_config = getattr(self.config, "ui", None)
            preview_width = int(
                getattr(ui_config, "preview_width", 0) or 0
            )
        except (TypeError, ValueError, OverflowError):
            preview_width = 0
        target = None
        get_target = getattr(self.state, "preview_target", None)
        if callable(get_target):
            try:
                target = get_target()
            except Exception:
                target = None
        target_width, target_height = _preview_display_size(
            image_width,
            image_height,
            preview_width,
            target,
        )
        preview_image: Optional[np.ndarray] = None
        preview_is_view = False
        display_image = None
        if real_cv2 is not None:
            try:
                if target_width > 0 and target_height > 0:
                    # Single-pass reductions can convert and resample the
                    # original frame directly with warpAffine.  The camera
                    # frame is immutable after publication, so the raw
                    # preview can be published as a mirrored view without a
                    # full-resolution copy or flip on this common path.
                    display_image = _scale_preview_surface_bgra(
                        real_cv2,
                        job.image,
                        target_width,
                        target_height,
                        mirrored=mirror,
                    )
                if display_image is None:
                    preview_image = _copy_preview_image(
                        real_cv2, job.image, mirror
                    )
                    if target_width > 0 and target_height > 0:
                        # Larger reductions keep the stepped INTER_AREA path
                        # for anti-aliasing quality.
                        scaled = _downscale_preview(
                            real_cv2,
                            preview_image,
                            target_width,
                            target_height,
                        )
                        display_image = _preview_surface_bgra(real_cv2, scaled)
                    else:
                        display_image = _preview_surface_bgra(
                            real_cv2, preview_image
                        )
            except Exception:
                display_image = None
        if display_image is not None:
            if preview_image is None:
                preview_image = (
                    job.image[:, ::-1] if mirror else job.image
                )
                preview_is_view = True
        elif preview_image is None:
            preview_image = _copy_preview_image(real_cv2, job.image, mirror)
        if display_image is None:
            display_image = preview_image
        overlays_baked = False
        if scene.ops and display_image is not preview_image and target is not None:
            try:
                display_height, display_width = display_image.shape[:2]
                if (
                    int(target[0]) == int(display_width)
                    and int(target[1]) == int(display_height)
                ):
                    overlays_baked = _bake_preview_overlays(
                        display_image,
                        scene,
                        int(display_width),
                        int(display_height),
                    )
            except Exception:
                # A failed off-thread bake must not publish a half-painted
                # surface; fall back to the full frame and let the GUI paint
                # the vector scene.
                if preview_is_view:
                    preview_image = _copy_preview_image(
                        real_cv2, job.image, mirror
                    )
                display_image = preview_image
                overlays_baked = False
        self.state.set_preview(
            preview_image,
            job.timestamp,
            scene=scene if scene.ops else None,
            display_image=display_image,
            overlays_baked=overlays_baked,
        )
        elapsed_ms = (time.perf_counter() - preview_started) * 1000.0
        with self._preview_timing_lock:
            self._preview_timings.append(elapsed_ms)

    def _feed_loop(self) -> None:
        """Capture frames in order and prepare marker corners off the main loop."""
        output = self._prepared_queue
        if output is None:
            return
        last_sequence = -1
        last_source = ""
        while not self._stop.is_set():
            wait_next = getattr(self.camera, "wait_frame", None)
            frame = None
            if callable(wait_next):
                try:
                    frame = wait_next(last_sequence, timeout=0.005)
                except Exception:
                    frame = None
            if frame is None:
                frame = self.camera.latest()
            if frame is None:
                self._stop.wait(0.01)
                continue
            # The router changes sources without restarting this worker. Its
            # sequence counters are independent, so a switch is not a gap.
            if frame.source != last_source:
                last_source = frame.source
                last_sequence = frame.sequence
            elif frame.sequence == last_sequence:
                # Poll at 1 ms rather than 2 ms.  At 120 Hz a 2 ms wait adds
                # up to a quarter of a frame of scheduling latency and makes
                # an otherwise idle loop occasionally miss a camera tick.
                self._stop.wait(0.001)
                continue
            elif frame.sequence > last_sequence:
                self.frames_skipped += frame.sequence - last_sequence - 1
            last_sequence = frame.sequence

            model = self._camera_model(frame)
            timestamp = _finite_timestamp(frame.timestamp)
            prepared = None
            error: Optional[BaseException] = None
            markers = self.markers
            if markers is not None:
                try:
                    gray = getattr(frame, "gray", None)
                    detection_gray = getattr(frame, "detection_gray", None)
                    prepared = markers._prepare_detection(
                        frame.image,
                        timestamp,
                        model=model,
                        gray=gray,
                        detection_gray=detection_gray,
                        marker_ids=getattr(frame, "marker_ids", None),
                        marker_corners=getattr(frame, "marker_corners", None),
                        marker_scale=getattr(frame, "marker_scale", None),
                        width=int(getattr(frame, "width", 0) or 0),
                        height=int(getattr(frame, "height", 0) or 0),
                    )
                except Exception as exc:  # keep tracking alive across OpenCV hiccups
                    error = exc
            item = _PreparedFrame(
                image=frame.image,
                timestamp=timestamp,
                model=model,
                prepared=prepared,
                error=error,
                inference_rgb=getattr(frame, "inference_rgb", None),
                width=int(getattr(frame, "width", 0) or 0),
                height=int(getattr(frame, "height", 0) or 0),
            )
            while not self._stop.is_set():
                put_started = time.monotonic()
                try:
                    output.put(item, timeout=0.05)
                    self._observe_prepared_wait(time.monotonic() - put_started)
                    break
                except queue.Full:
                    self._enter_backpressure()
                    continue

    def _update_processed_fps(self, finished_at: float) -> float:
        """Update the processed-frame rate while bridging tracking stalls."""
        last = self._last_processed_at
        self._last_processed_at = finished_at
        rate = self.processed_fps
        gap_limit = _PROCESSED_STALL_GAP_MIN_S
        if rate > 0.0:
            gap_limit = max(
                gap_limit, _PROCESSED_STALL_GAP_RATE_FACTOR / rate
            )
        if last is not None and finished_at - last > gap_limit:
            return self._processed_meter.restart(finished_at)
        return self._processed_meter.update(finished_at)

    def _observe_prepared_wait(self, wait_s: float) -> None:
        """Track preparation-queue wait and throttle preview only under load.

        The preparation queue intentionally holds one frame, so a healthy
        tracking thread blocks ``put`` briefly on almost every hand-off.  Only
        a sustained wait (an exponential moving average above the frame
        budget) means the tracking thread is actually falling behind; single
        jitter spikes must not cut the preview to a few frames per second.
        """
        wait = max(0.0, float(wait_s))
        self._queue_wait_ema += (
            wait - self._queue_wait_ema
        ) * _BACKPRESSURE_WAIT_EMA_ALPHA
        if self._queue_wait_ema > _BACKPRESSURE_ENTER_WAIT_S:
            self._pipeline_backpressure = True
        elif self._queue_wait_ema < _BACKPRESSURE_RELEASE_WAIT_S:
            self._pipeline_backpressure = False

    def _enter_backpressure(self) -> None:
        self._pipeline_backpressure = True
        self._queue_wait_ema = max(
            self._queue_wait_ema, _BACKPRESSURE_ENTER_WAIT_S
        )

    def _loop(self) -> None:
        input_queue = self._prepared_queue
        if input_queue is None:
            return
        preview_interval = 1.0 / max(
            1, int(getattr(self.config.ui, "preview_fps", 30))
        )
        next_preview = 0.0
        while not self._stop.is_set():
            try:
                item = input_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if self._stop.is_set():
                break
            self.frames_processed += 1

            started = time.perf_counter()
            image = item.image
            timestamp = item.timestamp
            model = item.model
            detections = {}

            if self.markers is not None:
                if item.error is not None:
                    LOGGER.debug("marker tracking failed: %s", item.error)
                elif item.prepared is not None:
                    try:
                        detections = self.markers._finish_detection(item.prepared)
                        self.state.set_markers(detections, timestamp)
                        # Feed the camera's exposure loop with how complete the
                        # currently visible boards are.  A board that produced no
                        # markers at all is not counted as expected, so pointing
                        # the camera at a wall does not drive exposure.
                        detected_markers = sum(
                            len(detection.marker_ids)
                            for detection in detections.values()
                        )
                        visible_markers = sum(
                            len(self.boards[detection.board].markers)
                            for detection in detections.values()
                            if detection.board in self.boards
                        )
                        self.camera.report_marker_detection(
                            detected_markers, visible_markers
                        )
                    except Exception as exc:  # keep tracking alive across OpenCV hiccups
                        LOGGER.debug("marker tracking failed: %s", exc)
            if self.inference is not None:
                self.inference.submit(
                    image,
                    timestamp,
                    model,
                    inference_rgb=item.inference_rgb,
                    frame_size=(item.width, item.height),
                )
            results = self.inference.latest() if self.inference is not None else None
            hands = {}
            body = None
            inference_model = model
            if results is not None and abs(results[0] - timestamp) <= 0.12:
                hands = results[1]
                body = results[2]
                if results[3] is not None:
                    inference_model = results[3]
            inference_ms = (
                self.inference.inference_ms if self.inference is not None else 0.0
            )

            # Recording overlay primitives and publishing a 720p preview at
            # 120 Hz costs more than marker detection.  The UI only refreshes
            # at ``preview_fps``, so hand the job to a dedicated worker at that
            # rate.  The tracking thread never blocks on preview recording or
            # mirroring; only the newest pending preview is kept so the image
            # stays fresh.
            # On the CUDA path ``image`` is only present at the preview
            # cadence, so frames without BGR are simply skipped without
            # advancing the schedule (which would lose the next colored frame).
            if image is not None and self.state.preview_enabled:
                now = time.monotonic()
                if now + preview_interval * 0.5 >= next_preview:
                    # Advance the schedule from the previous tick instead of
                    # from ``now``.  Resetting to ``now + interval`` after
                    # preview work lets a few milliseconds of detection latency
                    # drift past the next 30 Hz camera frame whenever the
                    # source also runs at 30 Hz, cutting the real preview rate
                    # to ~20 updates/s.  The early window absorbs sub-frame
                    # jitter from the decoder cadence and detection hand-off.
                    next_preview += preview_interval
                    if next_preview <= now:
                        next_preview = now + preview_interval
                    self._submit_preview(
                        image,
                        timestamp,
                        model,
                        detections,
                        hands,
                        body,
                        inference_model=inference_model,
                    )

            finished_at = time.monotonic()
            if math.isfinite(timestamp) and timestamp > 0.0:
                raw_age_ms = max(
                    0.0,
                    min(1000.0, (finished_at - timestamp) * 1000.0),
                )
            else:
                raw_age_ms = 0.0
            if self._capture_age_ema is None:
                self._capture_age_ema = raw_age_ms
            else:
                self._capture_age_ema += (
                    raw_age_ms - self._capture_age_ema
                ) * _CAPTURE_AGE_EMA_ALPHA
            self.capture_age_ms = max(0.0, self._capture_age_ema)
            self.processed_fps = self._update_processed_fps(finished_at)
            self.state.set_tracking_timing(self.capture_age_ms, self.processed_fps)

            stats = self.camera.stats()
            self.state.set_status(
                camera_fps=stats.fps,
                camera_frame_ms=stats.frame_ms,
                camera_resolution=(stats.width, stats.height),
                camera_error=stats.last_error,
                inference_ms=inference_ms,
                processed_fps=self.processed_fps,
                capture_age_ms=self.capture_age_ms,
            )
            elapsed = time.perf_counter() - started
            # If inference took longer than a frame, drop the pending frame and
            # pick up the newest one instead of building a backlog.
            if elapsed < 0.001:
                self._stop.wait(0.001)


class FusionWorker:
    """Runs pose composition at a fixed rate and feeds the driver link."""

    def __init__(
        self,
        state: SharedState,
        config: AppConfig,
        composer: PoseComposer,
        estimator: PhonePoseEstimator,
        driver: DriverLink,
        rate_hz: int = 250,
        on_frame: Optional[Callable[[ComposedFrame, float], None]] = None,
    ):
        self.state = state
        self.config = config
        self.composer = composer
        self.estimator = estimator
        self.driver = driver
        self.on_frame = on_frame
        self.rate_hz = max(30, int(rate_hz))
        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._last_phone_sequence: Optional[int] = None
        self._last_phone_time = 0.0
        self._last_frame: Optional[ComposedFrame] = None
        self._frames = 0
        self._started_at = time.monotonic()
        self.prediction_ms = 0.0

    @property
    def running(self) -> bool:
        return self._running

    @property
    def last_frame(self) -> Optional[ComposedFrame]:
        return self._last_frame

    @property
    def frames(self) -> int:
        """Number of composed frames published so far."""
        return int(self._frames)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            old = self._thread
            if old is not None:
                if old.is_alive():
                    LOGGER.warning(
                        "fusion worker is still stopping; not starting another worker"
                    )
                    return
                self._thread = None
            self._stop.clear()
            self._running = True
            self._started_at = time.monotonic()
            thread = threading.Thread(
                target=self._loop, name="openvrcardboard-fusion", daemon=True
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                self._running = False
                self._stop.set()
                raise
        LOGGER.info("fusion worker started at %d Hz", self.rate_hz)

    def stop(self) -> None:
        with self._lifecycle_lock:
            if not self._running and self._thread is None:
                # A headless caller may have used step() without start(); never
                # leave a stale composed frame pointing at preview state.
                self.state.clear_driver_frame()
                return
            self._running = False
            self._stop.set()
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
                if not thread.is_alive():
                    self._thread = None
            self.state.clear_driver_frame()
            LOGGER.info("fusion worker stopped")

    def step(self, now: Optional[float] = None) -> ComposedFrame:
        """Compose and publish one frame (also used by headless/tests)."""
        stamp = _finite_timestamp(now)
        if self.state.take_recenter():
            self.estimator.recenter(stamp)
            LOGGER.info("phone HMD recentered")

        sample = self.state.phone(copy=False)
        if sample is not None:
            try:
                received_at = float(sample.received_at)
            except (TypeError, ValueError, OverflowError):
                received_at = 0.0
            if not math.isfinite(received_at) or received_at < 0.0:
                received_at = 0.0
            if (
                received_at != self._last_phone_time
                or sample.sequence != self._last_phone_sequence
            ):
                # Phone timestamps were converted to desktop monotonic time by
                # the receiver's clock-offset estimate.  Feeding the fusion
                # tick instead would add socket and scheduler jitter to every
                # filter step.
                try:
                    sample_time = float(sample.timestamp)
                except (TypeError, ValueError, OverflowError):
                    sample_time = 0.0
                update_time = (
                    sample_time
                    if math.isfinite(sample_time) and sample_time > 0.0
                    else stamp
                )
                self.estimator.update(sample, update_time)
                self._last_phone_time = received_at
                self._last_phone_sequence = sample.sequence
            self.state.set_phone_pose(self.estimator.pose(stamp), copy=False)
        else:
            self.state.set_phone_pose(self.estimator.pose(stamp), copy=False)

        snapshot = self.state._snapshot_for_composer(stamp)
        frame = self.composer.update(snapshot, stamp)
        self._last_frame = frame
        self._frames += 1
        capture_age_ms, processed_fps = self.state.tracking_timing()
        prediction_ms = prediction_horizon_ms(
            capture_age_ms,
            processed_fps,
            float(
                getattr(
                    self.config.tracking,
                    "pose_prediction_strength",
                    100.0,
                )
            ),
            fallback_fps=float(getattr(self.config.camera, "fps", 60.0) or 60.0),
        )
        self.prediction_ms = prediction_ms
        self.state.set_driver_frame(frame, stamp, prediction_ms)
        try:
            self.driver.update_frame(frame, stamp, prediction_ms)
        except TypeError:
            # Keep compatibility with minimal driver doubles that only accept
            # (frame, now); the horizon is still published through state.
            self.driver.update_frame(frame, stamp)
        if self.on_frame is not None:
            try:
                self.on_frame(frame, stamp)
            except Exception:
                LOGGER.debug("frame callback failed", exc_info=True)

        link_stats = self.driver.stats(stamp)
        self.state.set_status(
            driver_connected=link_stats.connected,
            driver_packets=link_stats.send_packets,
            prediction_ms=prediction_ms,
        )
        return frame

    def _loop(self) -> None:
        period = 1.0 / self.rate_hz
        next_time = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                self.step(now)
            except Exception as exc:  # never let the fusion thread die
                LOGGER.exception("fusion step failed: %s", exc)
                self.state.set_status(last_error=f"fusion: {exc}")
            next_time += period
            delay = next_time - time.monotonic()
            if delay > 0.0:
                self._stop.wait(delay)
            else:
                next_time = time.monotonic()
