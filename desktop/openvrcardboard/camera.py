"""Webcam capture thread feeding marker and MediaPipe tracking.

Capture runs in its own thread with a one-frame buffer so tracking can never
fall behind a stale backlog. If the camera disappears (USB glitch, another app
taking it) the thread retries once per second and reports the error through
``CameraStats``.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .camera_modes import CameraMode, camera_mode_attempts
from .config import CameraConfig

LOGGER = logging.getLogger(__name__)


class FrameRateMeter:
    """Sliding-window wall-clock event rate estimator.

    Exponential smoothing of ``1 / dt`` is unusable for bursty sources: one
    pair of frames delivered back-to-back by a decoder or socket buffer can
    report hundreds of frames per second even though the stream is paced at
    120 fps. Counting events inside a fixed wall-time window bounds the rate
    by frames / seconds instead of by the shortest inter-arrival gap.
    """

    def __init__(self, window_s: float = 0.5) -> None:
        self.window_s = max(0.05, float(window_s))
        self._times: deque[float] = deque()
        self._started: Optional[float] = None
        self._rate = 0.0

    def reset(self) -> None:
        self._times.clear()
        self._started = None
        self._rate = 0.0

    @property
    def rate(self) -> float:
        return float(self._rate)

    def restart(self, now: float) -> float:
        """Start a fresh window while keeping the last published rate.

        A long stall followed by fresh frames would otherwise depress the
        windowed rate for a full window and make consumers overreact during
        recovery.  Keeping the previous rate until a fresh window completes
        lets the caller bridge known stalls without a transient rate drop.
        """
        try:
            stamp = float(now)
        except (TypeError, ValueError, OverflowError):
            return self._rate
        if not math.isfinite(stamp):
            return self._rate
        self._times.clear()
        self._times.append(stamp)
        self._started = stamp
        return self._rate

    def update(self, now: float) -> float:
        try:
            stamp = float(now)
        except (TypeError, ValueError, OverflowError):
            return self._rate
        if not math.isfinite(stamp):
            return self._rate
        if self._times and stamp < self._times[-1]:
            # Wall-clock samples must be monotonic; a backward jump would
            # corrupt the ordered window and freeze the estimate.
            return self._rate
        if self._started is None:
            self._started = stamp
        times = self._times
        times.append(stamp)
        cutoff = stamp - self.window_s + 1e-9
        while times and times[0] <= cutoff:
            times.popleft()
        # Wait for one full window so a burst at startup cannot set a bogus
        # initial rate from a tiny elapsed denominator.
        if stamp - self._started >= self.window_s:
            self._rate = len(times) / self.window_s
        return self._rate

# Linux V4L2 control used to stop UVC auto-exposure from stretching exposure
# over several frames (which drops the frame rate and adds motion blur).
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
# _IOWR('V', 28, struct v4l2_control) with v4l2_control = {__u32 id; __s32 value}.
_VIDIOC_S_CTRL = (3 << 30) | (8 << 16) | (ord("V") << 8) | 28


def _set_v4l2_control(index: int, control_id: int, value: int) -> bool:
    """Best-effort write of one V4L2 integer control on Linux.

    Opening the device a second time for a control ioctl works while OpenCV is
    streaming. Any failure (non-Linux platform, missing device, unsupported
    control) is ignored so capture still works everywhere else.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX platform
        return False
    try:
        fd = os.open(f"/dev/video{int(index)}", os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, struct.pack("Ii", int(control_id), int(value)))
    except OSError:
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    return True


class CameraError(RuntimeError):
    """Raised when OpenCV is unavailable or the camera cannot be opened."""


@dataclass(slots=True)
class CameraFrame:
    # ``None`` is only used by the on-demand CUDA phone path, where most
    # frames carry just gray/detection planes and full BGR is produced at the
    # preview cadence.
    image: Optional[np.ndarray]
    timestamp: float
    sequence: int
    width: int
    height: int
    # "webcam", "synthetic" or "phone". Tracking uses it to reset its sequence
    # bookkeeping when the active source changes.
    source: str = ""
    # Optional precomputed artifacts from a hardware decoder (currently the
    # CUDA phone-camera pipeline).  They are plain NumPy views into the
    # decoder's pinned host buffer; keeping any view alive also keeps the
    # underlying buffer alive.  CPU capture paths leave them as ``None`` and
    # the existing image-based fallbacks run unchanged.
    gray: Optional[np.ndarray] = None
    detection_gray: Optional[np.ndarray] = None
    inference_rgb: Optional[np.ndarray] = None
    brightness: float = -1.0
    # Optional GPU marker detections from a hardware decoder.  ``marker_scale``
    # is the analysis-image scale stored in the marker header; ``None`` means
    # no GPU result is available and the CPU ArUco path must run.
    marker_ids: Optional[np.ndarray] = None
    marker_corners: Optional[np.ndarray] = None
    marker_scale: Optional[float] = None

    def copy(self) -> "CameraFrame":
        """Return an independent copy of the frame and all prepared views."""
        return CameraFrame(
            image=None if self.image is None else self.image.copy(),
            timestamp=self.timestamp,
            sequence=self.sequence,
            width=self.width,
            height=self.height,
            source=self.source,
            gray=None if self.gray is None else self.gray.copy(),
            detection_gray=(
                None
                if self.detection_gray is None
                else self.detection_gray.copy()
            ),
            inference_rgb=(
                None
                if self.inference_rgb is None
                else self.inference_rgb.copy()
            ),
            brightness=self.brightness,
            marker_ids=(
                None if self.marker_ids is None else self.marker_ids.copy()
            ),
            marker_corners=(
                None
                if self.marker_corners is None
                else self.marker_corners.copy()
            ),
            marker_scale=self.marker_scale,
        )


@dataclass(slots=True)
class CameraStats:
    running: bool = False
    opened: bool = False
    fps: float = 0.0
    frame_ms: float = 0.0
    width: int = 0
    height: int = 0
    frames: int = 0
    read_errors: int = 0
    last_error: str = ""
    device: str = ""
    fourcc: str = ""
    requested_width: int = 0
    requested_height: int = 0
    requested_fps: int = 0
    mode_ok: bool = False
    backend: str = ""
    # Live camera-control evidence.  These are the values the marker-aware
    # loop actually applied, not the configured requests.
    timestamp_source: str = "read"
    exposure: float = -1.0
    gain: float = -1.0
    brightness: float = 0.0
    detected_markers: int = 0
    visible_markers: int = 0
    auto_control: bool = False
    auto_actions: int = 0
    source: str = ""
    phone_connected: bool = False
    phone_active: bool = False
    dropped_frames: int = 0


def _fourcc_text(cv2, value: int) -> str:
    value = int(value or 0)
    if value <= 0:
        return ""
    text = "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))
    return "".join(char if 32 <= ord(char) < 127 else "." for char in text)


def _fourcc_value(cv2, text: str) -> int:
    text = (text or "").strip()
    if len(text) != 4:
        return 0
    value = 0
    for index, char in enumerate(text[:4]):
        # OpenCV uses the same packing as VideoWriter::fourcc: the first
        # character occupies the least significant byte.
        value |= ord(char) << 8 * index
    return value


class CameraCapture:
    """Owns a ``cv2.VideoCapture`` and publishes the newest BGR frame."""

    def __init__(
        self,
        config: CameraConfig,
        marker_ids: Optional[tuple[int, int, int]] = None,
        boards=None,
    ):
        self.config = config
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.RLock()
        self._marker_ids = tuple(int(value) for value in (marker_ids or (0, 5, 10)))
        self._boards = boards

        self._lock = threading.Lock()
        self._frame: Optional[CameraFrame] = None
        self._stats = CameraStats()
        self._fps_meter = FrameRateMeter()
        self._running = False

        self._cv2 = None
        self._capture = None

        # POS_MSEC is a stream clock, not a wall clock.  One anchor converts
        # its deltas to monotonic time; the first frame's transport delay is
        # removed by the calibrated offset if the user sets one.
        self._pos_anchor_value: Optional[float] = None
        self._pos_anchor_time = 0.0
        self._timestamp_source = "read"

        # Marker-aware exposure/gain loop.  Detection results arrive from the
        # tracking thread; exposure changes are rate-limited so the camera and
        # the detector can settle between steps.
        self._detection_lock = threading.Lock()
        self._detected_markers = 0
        self._visible_markers = 0
        self._last_detection_time = 0.0
        self._last_visible_time = 0.0
        self._last_auto_action = 0.0
        self._exposure_level: Optional[float] = None
        self._gain_level: Optional[float] = None
        self._auto_exposure_hint = 0.0
        self._dynamic_framerate_disabled = False
        # Flipped off during open when the camera has no usable manual gain
        # control and sensor automatic exposure must stay in charge.
        self._marker_control_enabled = bool(
            config.auto_marker_control
        ) and float(config.camera_aggressiveness) > 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    @property
    def stopping(self) -> bool:
        """True while a previous capture thread is still unwinding."""
        with self._lifecycle_lock:
            thread = self._thread
            return thread is not None and thread.is_alive()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            previous = self._thread
            if previous is not None and previous.is_alive():
                # The previous capture thread is still unwinding its blocked
                # read.  Starting another thread would open a second capture
                # and race the first thread's release, so wait for it to exit
                # before allowing a restart.
                LOGGER.warning(
                    "camera capture thread is still stopping; not starting a second thread"
                )
                return
            self._thread = None
            self._running = True
            self._stop.clear()
            with self._lock:
                self._frame = None
                self._stats.running = True
                self._stats.opened = False
                self._stats.last_error = ""
                self._stats.fps = 0.0
                self._fps_meter.reset()
            thread = threading.Thread(
                target=self._run_capture,
                name="openvrcardboard-camera",
                daemon=True,
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                # A failed thread start must not leave the capture marked
                # running with a dead handle, or stop() would try to join an
                # unstarted thread and future restarts would be refused.
                self._thread = None
                self._running = False
                self._stop.set()
                with self._lock:
                    self._stats.running = False
                    self._stats.opened = False
                raise
        if getattr(self.config, "source", "webcam") == "synthetic":
            LOGGER.info("camera capture starting (synthetic scene)")
        else:
            LOGGER.info("camera capture starting (index %d)", self.config.index)

    def stop(self) -> None:
        with self._lock:
            self._frame = None
        with self._lifecycle_lock:
            thread = self._thread
            if not self._running and thread is None:
                self._stop.set()
                return
            self._running = False
            self._stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lifecycle_lock:
            current = self._thread
            if current is not None and not current.is_alive():
                self._thread = None
            still_alive = current is not None and current.is_alive()
        if not still_alive:
            # The capture thread performs its own release in ``_run_capture``;
            # only release here when there was no live owner (for example a
            # manually supplied capture in tests).
            self._release()
        else:
            LOGGER.warning(
                "camera capture thread did not stop within 2.0 s; deferring release until it exits"
            )
        with self._lock:
            self._frame = None
            self._stats.running = False
            self._stats.opened = False
        LOGGER.info("camera capture stopped")

    def _run_capture(self) -> None:
        try:
            self._capture_loop()
        finally:
            # The capture thread owns closing the device and clearing its own
            # handle, so stop() can never release a device while read() runs
            # or start a second thread over a live one.
            self._release()
            with self._lifecycle_lock:
                if self._thread is threading.current_thread():
                    self._thread = None

    def __enter__(self) -> "CameraCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------
    def _load_cv2(self):
        if self._cv2 is not None:
            return self._cv2
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise CameraError(
                "webcam tracking needs the 'opencv-python' package"
            ) from exc
        self._cv2 = cv2
        return cv2

    def _open(self) -> bool:
        try:
            cv2 = self._load_cv2()
        except CameraError as exc:
            with self._lock:
                self._stats.last_error = str(exc)
            LOGGER.warning("%s", exc)
            return False

        backend_id = None
        backend = (self.config.backend or "auto").lower()
        if backend == "v4l2" and hasattr(cv2, "CAP_V4L2"):
            backend_id = cv2.CAP_V4L2
        elif backend == "dshow" and hasattr(cv2, "CAP_DSHOW"):
            backend_id = cv2.CAP_DSHOW
        elif backend == "msmf" and hasattr(cv2, "CAP_MSMF"):
            backend_id = cv2.CAP_MSMF
        elif backend == "any":
            backend_id = cv2.CAP_ANY

        requested = (
            str(self.config.fourcc or "").strip(),
            int(self.config.width),
            int(self.config.height),
            int(self.config.fps),
        )
        attempts = [requested]
        if self.config.allow_mode_fallback and self.config.verify_mode:
            # A mode the camera driver refuses must not silently leave the
            # app decoding 720p at 5 FPS. Retry the shared ladder from the
            # closest entry to the request, then let the camera negotiate
            # whatever it accepts as the final attempt.
            attempts.extend(self._fallback_attempts(requested))
            attempts.extend(
                [
                    (str(self.config.fourcc or "").strip(), 0, 0, 0),
                    ("", 0, 0, 0),
                ]
            )

        capture = None
        for fourcc, width, height, fps in attempts:
            candidate = self._open_capture(cv2, backend_id, fourcc, width, height, fps)
            if candidate is None:
                continue
            mode = self._capture_mode(cv2, candidate)
            capture = candidate
            # Zero geometry/frame rate marks the terminal "whatever the
            # camera accepts" attempt; do not keep reopening it.
            unconstrained = width <= 0 or height <= 0 or fps <= 0
            if (
                not self.config.verify_mode
                or unconstrained
                or self._mode_matches(mode, (width, height, fps))
            ):
                break
            LOGGER.warning(
                "camera requested %s %dx%d@%d but negotiated %s %dx%d@%.0f",
                fourcc or "default",
                width,
                height,
                fps,
                mode[3],
                mode[0],
                mode[1],
                mode[2],
            )
            try:
                candidate.release()
            except Exception:
                pass
            capture = None

        if capture is None:
            with self._lock:
                self._stats.last_error = (
                    f"could not open camera index {self.config.index}"
                )
            return False

        self._capture = capture
        self._disable_dynamic_framerate(cv2)
        self._apply_camera_controls(cv2, capture)
        width, height, actual_fps, actual_fourcc = self._capture_mode(cv2, capture)
        requested_fps = int(self.config.fps)
        mode_ok = self._mode_matches(
            (width, height, actual_fps, actual_fourcc),
            (int(self.config.width), int(self.config.height), requested_fps),
        )
        with self._lock:
            self._stats.opened = True
            self._stats.width = width
            self._stats.height = height
            self._stats.last_error = ""
            self._stats.device = f"index {self.config.index}"
            self._stats.fourcc = actual_fourcc
            self._stats.requested_width = int(self.config.width)
            self._stats.requested_height = int(self.config.height)
            self._stats.requested_fps = requested_fps
            self._stats.mode_ok = mode_ok
            self._stats.backend = backend
        LOGGER.info(
            "camera opened: %s %dx%d @ %.1f fps (requested %s %dx%d@%d)",
            actual_fourcc or "default",
            width,
            height,
            actual_fps,
            self.config.fourcc or "default",
            self.config.width,
            self.config.height,
            requested_fps,
        )
        if not mode_ok:
            LOGGER.warning(
                "camera negotiated a lower mode; check USB bandwidth, cable, "
                "and whether %s is supported by the camera",
                self.config.fourcc or "the requested format",
            )
        return True

    def _open_capture(self, cv2, backend_id, fourcc, width, height, fps):
        try:
            if backend_id is None:
                capture = cv2.VideoCapture(int(self.config.index))
            else:
                capture = cv2.VideoCapture(int(self.config.index), backend_id)
        except Exception as exc:
            with self._lock:
                self._stats.last_error = f"could not open camera: {exc}"
            LOGGER.warning("could not open camera: %s", exc)
            return None
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            return None
        try:
            # Order matters: UVC negotiates its frame-size/frame-rate list from
            # the selected pixel format. Selecting MJPG first is what turns a
            # 1080p webcam from 5 FPS YUYV into 60 FPS MJPG.
            value = _fourcc_value(cv2, fourcc)
            if value and hasattr(cv2, "CAP_PROP_FOURCC"):
                capture.set(cv2.CAP_PROP_FOURCC, float(value))
            if width > 0:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            if height > 0:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            if fps > 0:
                capture.set(cv2.CAP_PROP_FPS, float(fps))
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                # Two buffers keep delivery continuous while still limiting
                # the backlog to a single frame. A one-buffer V4L2 queue makes
                # some UVC webcams (e.g. Bison/SunplusIT 5986:211c) alternate
                # capture and delivery, halving 30 FPS to 15 FPS.
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000)
        except Exception as exc:
            with self._lock:
                self._stats.last_error = f"could not configure camera: {exc}"
            LOGGER.warning("could not configure camera: %s", exc)
            try:
                capture.release()
            except Exception:
                pass
            return None
        return capture

    @staticmethod
    def _capture_mode(cv2, capture) -> tuple[int, int, float, str]:
        def get(prop, fallback=0.0):
            try:
                return capture.get(prop)
            except Exception:
                return fallback

        width = int(get(cv2.CAP_PROP_FRAME_WIDTH, 0) or 0)
        height = int(get(cv2.CAP_PROP_FRAME_HEIGHT, 0) or 0)
        fps = float(get(cv2.CAP_PROP_FPS, 0.0) or 0.0)
        fourcc = ""
        if hasattr(cv2, "CAP_PROP_FOURCC"):
            fourcc = _fourcc_text(cv2, int(get(cv2.CAP_PROP_FOURCC, 0) or 0))
        return width, height, fps, fourcc

    @staticmethod
    def _fallback_attempts(
        requested: tuple[str, int, int, int],
    ) -> list[tuple[str, int, int, int]]:
        """Return the shared camera ladder after the requested mode.

        The ladder is resolution/FPS based and shared with the Android phone
        camera.  A manual target keeps its exact request as the first attempt;
        this method returns the fallback entries that follow it.
        """
        fourcc, width, height, fps = requested
        if width <= 0 or height <= 0:
            return []
        modes = camera_mode_attempts(CameraMode(int(width), int(height), int(fps)))
        return [
            (str(fourcc or ""), mode.width, mode.height, mode.fps)
            for mode in modes[1:]
        ]

    @staticmethod
    def _mode_matches(actual: tuple[int, int, float, str], requested: tuple[int, int, int]) -> bool:
        width, height, fps, _fourcc = actual
        req_width, req_height, req_fps = requested
        if width <= 0 or height <= 0:
            return False
        # Some backends only report the real frame rate once frames flow. Do
        # not reject a correctly sized mode because of an FPS placeholder.
        if width < req_width or height < req_height:
            return False
        if fps > 1.0 and req_fps > 1 and fps < req_fps * 0.8:
            return False
        return True

    def _disable_dynamic_framerate(self, cv2) -> None:
        """Keep Linux UVC auto-exposure from lowering the frame rate.

        ``V4L2_CID_EXPOSURE_AUTO_PRIORITY`` (``exposure_dynamic_framerate``)
        allows the camera's auto-exposure to stretch exposure across frame
        intervals. In dim light that halves the frame rate and adds motion
        blur, so tracking disables it. Cameras that do not expose the control
        simply ignore the request.
        """
        # CAP_V4L2 is only present in Linux builds of OpenCV; test doubles
        # also omit it, which keeps unit tests away from real devices.
        if not hasattr(cv2, "CAP_V4L2"):
            return
        backend = (self.config.backend or "auto").lower()
        if backend not in ("auto", "v4l2", "any"):
            return
        accepted = _set_v4l2_control(
            self.config.index, _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0
        )
        self._dynamic_framerate_disabled = accepted
        if accepted:
            LOGGER.debug("disabled V4L2 exposure_dynamic_framerate")

    def _probe_gain_control(self, cv2, capture) -> tuple[bool, Optional[float]]:
        """Return whether the backend accepts a manual gain control.

        Some UVC webcams expose no gain control to V4L2 even though their
        sensor uses internal gain in auto-exposure mode. Forcing manual
        exposure on those cameras turns off that gain and makes the image
        much darker; the marker loop keeps sensor auto-exposure instead.
        """
        prop = getattr(cv2, "CAP_PROP_GAIN", None)
        if prop is None:
            return False, None
        requested = float(self.config.gain) if float(self.config.gain) >= 0.0 else 16.0
        try:
            accepted = capture.set(prop, requested)
        except Exception:
            return False, None
        if accepted is False:
            return False, None
        readback = self._get_prop(cv2, capture, "CAP_PROP_GAIN", -1.0)
        if not math.isfinite(readback) or readback < 0.0:
            return False, None
        return True, readback

    def _apply_camera_controls(self, cv2, capture) -> None:
        config = self.config
        marker_requested = bool(config.auto_marker_control) and float(
            config.camera_aggressiveness
        ) > 0.0
        marker_control = marker_requested
        if marker_requested and config.auto_exposure:
            gain_supported, _gain_readback = self._probe_gain_control(cv2, capture)
            if not gain_supported:
                # Without manual gain, taking manual exposure would disable
                # the sensor's own auto gain and cap brightness at the frame
                # interval. Leave the camera's automatic exposure in charge.
                marker_control = False
                LOGGER.info(
                    "camera has no usable manual gain control; "
                    "keeping sensor automatic exposure"
                )
        self._marker_control_enabled = marker_control
        controls: list[tuple[str, bool, float]] = []
        if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
            controls.append(("CAP_PROP_AUTOFOCUS", True, 1.0 if config.autofocus else 0.0))
        if not config.autofocus and config.focus >= 0 and hasattr(cv2, "CAP_PROP_FOCUS"):
            controls.append(("CAP_PROP_FOCUS", False, config.focus))
        if hasattr(cv2, "CAP_PROP_AUTO_EXPOSURE"):
            # V4L2 uses 3 for automatic and 1 for manual exposure; DirectShow
            # ignores this property, so failures are harmless.  Marker-aware
            # control always takes ownership of exposure.
            automatic = bool(config.auto_exposure) and not marker_control
            controls.append(
                ("CAP_PROP_AUTO_EXPOSURE", True, 3.0 if automatic else 1.0)
            )
        if not config.auto_exposure or marker_control:
            initial = self._initial_exposure(cv2, capture)
            if initial is not None and hasattr(cv2, "CAP_PROP_EXPOSURE"):
                controls.append(("CAP_PROP_EXPOSURE", False, initial))
                self._exposure_level = initial
            if config.gain >= 0 and hasattr(cv2, "CAP_PROP_GAIN"):
                gain = float(config.gain)
                if marker_control:
                    gain = min(gain, float(config.camera_max_gain))
                controls.append(("CAP_PROP_GAIN", False, gain))
                self._gain_level = gain
            elif marker_control and hasattr(cv2, "CAP_PROP_GAIN"):
                # Start from the camera's current gain instead of jumping to
                # the maximum.
                current = self._get_prop(cv2, capture, "CAP_PROP_GAIN", 0.0)
                if self._valid_prop(current):
                    controls.append(("CAP_PROP_GAIN", False, current))
                    self._gain_level = float(current)
        if hasattr(cv2, "CAP_PROP_AUTO_WB"):
            controls.append(("CAP_PROP_AUTO_WB", True, 1.0 if config.auto_white_balance else 0.0))
        if (
            not config.auto_white_balance
            and config.white_balance >= 0
            and hasattr(cv2, "CAP_PROP_WB_TEMPERATURE")
        ):
            controls.append(("CAP_PROP_WB_TEMPERATURE", False, config.white_balance))
        for name, always, value in controls:
            if not always and value < 0:
                continue
            try:
                capture.set(getattr(cv2, name), float(value))
            except Exception:
                pass
        with self._lock:
            self._stats.auto_control = marker_control
            self._stats.exposure = (
                float(self._exposure_level)
                if self._exposure_level is not None
                else -1.0
            )
            self._stats.gain = (
                float(self._gain_level) if self._gain_level is not None else -1.0
            )

    @staticmethod
    def _get_prop(cv2, capture, name: str, fallback: float = 0.0) -> float:
        prop = getattr(cv2, name, None)
        if prop is None:
            return float(fallback)
        try:
            return float(capture.get(prop))
        except Exception:
            return float(fallback)

    @staticmethod
    def _valid_prop(value: float) -> bool:
        return math.isfinite(value) and value >= 0.0

    def _initial_exposure(self, cv2, capture) -> Optional[float]:
        """Choose a manual starting exposure for the marker-aware loop.

        V4L2/UVC reports absolute exposure (often 100 us units), while
        DirectShow reports log2 seconds (negative).  Start from the user's
        manual value when present, otherwise from the current value, and keep
        the loop's steps within the convention the camera reports.
        """
        if hasattr(cv2, "CAP_PROP_EXPOSURE"):
            if float(self.config.exposure) >= 0.0:
                return float(self.config.exposure)
            current = self._get_prop(cv2, capture, "CAP_PROP_EXPOSURE", 0.0)
            if math.isfinite(current) and current != 0.0:
                return current
        backend = (self.config.backend or "auto").lower()
        if backend in ("dshow", "msmf"):
            return -6.0
        return 80.0

    def report_marker_detection(self, detected: int, visible: int) -> None:
        """Publish marker coverage for the automatic exposure controller.

        When a previously visible board disappears entirely, the last visible
        count is retained so the loop can lengthen exposure and recover it
        instead of freezing at a too-short setting.
        """
        with self._detection_lock:
            self._detected_markers = max(0, int(detected))
            if int(visible) > 0:
                self._visible_markers = int(visible)
                self._last_visible_time = time.monotonic()
            self._last_detection_time = time.monotonic()

    def _release(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
        self._capture = None
        with self._lock:
            self._stats.opened = False

    def _frame_timestamp(self, cv2, pos_msec: float, read_time: float) -> float:
        """Map the camera stream clock to monotonic time.

        ``CAP_PROP_POS_MSEC`` removes the jitter of the read call from frame
        intervals, which is what the Kalman filters integrate.  A backend that
        reports zero (or jumps) falls back to the read time.  The first frame
        anchors the stream clock, so no absolute clock sync is required.
        """
        source = str(getattr(self.config, "camera_timestamp_source", "auto") or "auto").lower()
        offset_s = float(getattr(self.config, "camera_timestamp_offset_ms", 0.0)) / 1000.0
        use_pos = math.isfinite(float(pos_msec)) and float(pos_msec) > 1e-3
        if source == "read":
            use_pos = False
        elif source == "pos_msec" and not use_pos:
            use_pos = False

        stamp = read_time
        self._timestamp_source = "read"
        if use_pos and hasattr(cv2, "CAP_PROP_POS_MSEC"):
            value = float(pos_msec) / 1000.0
            anchor_value = self._pos_anchor_value
            if (
                anchor_value is None
                or value < anchor_value - 1.0
                or value > anchor_value + 30.0
            ):
                self._pos_anchor_value = value
                self._pos_anchor_time = read_time
                anchor_value = value
            stamp = self._pos_anchor_time + (value - anchor_value)
            # A broken backend clock must not move a pose seconds away from
            # the frame that actually produced it.
            if abs(stamp - read_time) > 0.5:
                self._pos_anchor_value = value
                self._pos_anchor_time = read_time
                stamp = read_time
            self._timestamp_source = "pos_msec"
        return stamp - offset_s

    def _maybe_adapt_camera(self, cv2, image: np.ndarray, now: float) -> None:
        """Shorten exposure until marker coverage drops, then back off.

        Exposure is reduced while every currently visible board is detected
        and the image is bright enough, because that is the setting with the
        least motion blur.  Gain is raised first when the image is dark; if
        gain is already at the limit, exposure is lengthened.  Marker coverage
        that drops while the exposure is being shortened immediately restores
        the previous value.
        """
        config = self.config
        if not config.auto_marker_control or float(config.camera_aggressiveness) <= 0.0:
            return
        aggressiveness = max(0.0, min(1.0, float(config.camera_aggressiveness)))
        interval = 1.0 - 0.75 * aggressiveness
        if now - self._last_auto_action < interval:
            return
        with self._detection_lock:
            detected = self._detected_markers
            visible = self._visible_markers
            detection_age = now - self._last_detection_time
            visible_age = now - self._last_visible_time
            had_visible = self._last_visible_time > 0.0
        if not self._marker_control_enabled:
            # Sensor auto-exposure is in charge (no usable manual gain
            # control). Do not change controls; only refresh the evidence
            # shown in the status panel, throttled to the same interval.
            self._last_auto_action = now
            brightness = 0.0
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                brightness = float(np.mean(gray)) / 255.0
            except Exception:
                pass
            live_exposure = -1.0
            live_gain = -1.0
            if self._capture is not None:
                live_exposure = self._get_prop(
                    cv2, self._capture, "CAP_PROP_EXPOSURE", -1.0
                )
                live_gain = self._get_prop(cv2, self._capture, "CAP_PROP_GAIN", -1.0)
            with self._lock:
                self._stats.brightness = brightness
                self._stats.exposure = live_exposure
                self._stats.gain = live_gain
                self._stats.detected_markers = detected
                self._stats.visible_markers = visible
            return
        recent_visible = (
            detection_age <= 1.0 and visible > 0 and visible_age <= 1.0
        )
        if not recent_visible and had_visible:
            # Only recover markers that were on screen moments ago.  Without
            # this, pointing the camera at a wall would drive exposure to the
            # limit because the last seen board never expires.
            return

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray)) / 255.0
        except Exception:
            return
        target = max(0.1, min(0.9, float(config.camera_target_brightness)))
        # Once every marker is visible, a dimmer image is acceptable: the
        # shortest exposure that still detects the whole board is what removes
        # motion blur.  Only recover brightness below this floor, or when
        # marker coverage actually drops.
        minimum_brightness = max(0.10, target * 0.35)
        dark_without_markers = not recent_visible and brightness < minimum_brightness
        if not recent_visible and not dark_without_markers:
            # No board has ever been seen and the image is already usable:
            # leave exposure alone rather than shortening it blindly.
            return
        self._last_auto_action = now
        coverage = detected / max(1, visible) if visible > 0 else 0.0
        changed = False

        exposure = self._exposure_level
        current_gain = self._gain_level
        if exposure is None:
            exposure = self._initial_exposure(cv2, self._capture)
        if current_gain is None:
            current_gain = max(0.0, float(config.gain) if config.gain >= 0 else 0.0)

        def apply(name: str, value: float) -> Optional[float]:
            prop = getattr(cv2, name, None)
            if prop is None or self._capture is None:
                return None
            try:
                accepted = self._capture.set(prop, float(value))
            except Exception:
                return None
            if accepted is False:
                return None
            actual = float(value)
            try:
                reported = float(self._capture.get(prop))
            except Exception:
                reported = 0.0
            # V4L2 clamps controls to the sensor range and reports the
            # effective value. Ignore 0/unknown values used by test doubles.
            if math.isfinite(reported) and reported != 0.0:
                actual = reported
            return actual

        log2_exposure = exposure is not None and exposure <= 0.0
        step = 0.25 + 0.75 * aggressiveness
        if log2_exposure:
            exposure_step = step * 0.5
        else:
            exposure_step = max(1.0, (exposure or 1.0) * 0.12 * step)
        dark_ratio = max(0.0, target - brightness) / max(target, 1e-6)
        if dark_ratio > 0.35:
            # Move much faster when the frame is nearly black so a camera
            # starting from a stale minimum exposure recovers in seconds.
            if log2_exposure:
                exposure_step = max(exposure_step, step * (0.5 + 2.0 * dark_ratio))
            else:
                exposure_step = max(
                    exposure_step,
                    max(1.0, (exposure or 1.0) * (0.15 + 0.7 * dark_ratio) * step),
                )

        max_gain = float(config.camera_max_gain)
        gain_level: float = min(float(current_gain), max_gain)

        def add_light() -> None:
            nonlocal gain_level, exposure, changed
            if gain_level < max_gain:
                candidate = min(max_gain, max(gain_level + 8.0 * step, 8.0))
                applied = apply("CAP_PROP_GAIN", candidate)
                if applied is not None and applied > gain_level + 1e-9:
                    gain_level = applied
                    changed = True
                    return
                # The camera rejected or clamped the gain control (many laptop
                # webcams have none); remember that and use exposure instead.
                gain_level = max_gain
            if exposure is not None:
                candidate = self._step_exposure(
                    exposure, +1, exposure_step, log2_exposure
                )
                applied = apply("CAP_PROP_EXPOSURE", candidate)
                if (
                    applied is not None
                    and abs(applied - exposure) > 1e-9
                ):
                    exposure = applied
                    changed = True

        def shorten_exposure() -> None:
            nonlocal exposure, changed
            if exposure is None:
                return
            shorter = self._step_exposure(
                exposure, -1, exposure_step, log2_exposure
            )
            if abs(shorter - exposure) <= 1e-9:
                return
            # Predict the brightness after shortening.  Stop at the floor so
            # the controller settles at the shortest usable exposure instead
            # of oscillating between "too dark" and "too blurry".
            if exposure > 0.0 and log2_exposure is False:
                projected = brightness * (shorter / max(exposure, 1e-6))
                if projected < minimum_brightness and brightness >= minimum_brightness:
                    return
            applied = apply("CAP_PROP_EXPOSURE", shorter)
            if applied is not None and abs(applied - exposure) > 1e-9:
                exposure = applied
                changed = True

        if dark_without_markers:
            add_light()
        elif coverage < 0.75:
            # Missing markers: recover light first.  If gain can still rise
            # that is blur-free, otherwise lengthen exposure.
            add_light()
        elif brightness < minimum_brightness:
            add_light()
        else:
            # Every marker is visible and the image is above the dark floor:
            # trade excess gain for shorter exposure, the only way to remove
            # motion blur.  Trim gain when the frame is much brighter than the
            # target; otherwise shorten exposure directly.  If shortening
            # makes the frame dark, compensate with gain when available.
            if brightness > target + 0.18 and gain_level > 0.0:
                candidate = max(0.0, gain_level - 8.0 * step)
                applied = apply("CAP_PROP_GAIN", candidate)
                if applied is not None and applied < gain_level - 1e-9:
                    gain_level = applied
                    changed = True
            else:
                shorten_exposure()
                if brightness < target - 0.10 and gain_level < max_gain:
                    candidate = min(max_gain, max(gain_level + 4.0 * step, 4.0))
                    applied = apply("CAP_PROP_GAIN", candidate)
                    if applied is not None and applied > gain_level + 1e-9:
                        gain_level = applied
                        changed = True

        self._exposure_level = exposure
        self._gain_level = gain_level
        with self._lock:
            self._stats.exposure = float(exposure) if exposure is not None else -1.0
            self._stats.gain = float(gain_level)
            self._stats.brightness = brightness
            self._stats.detected_markers = detected
            self._stats.visible_markers = visible
            if changed:
                self._stats.auto_actions += 1

    @staticmethod
    def _step_exposure(current: float, direction: int, step: float, log2: bool) -> float:
        # direction +1 = longer exposure (more light); -1 = shorter.  For
        # DirectShow's log2-seconds scale, larger values are longer too.
        if log2:
            return max(-13.0, min(-1.0, float(current) + direction * step))
        return max(1.0, min(10000.0, float(current) + direction * step))

    def _publish_frame(self, image: np.ndarray, elapsed_ms: float, stamp: float) -> None:
        image = np.asarray(image)
        # Keep the captured frame in its true camera orientation.  Marker,
        # hand and body tracking all work in the physical optical frame, so
        # mirroring here would invert handedness and break ArUco decoding.
        # ``mirror_preview`` is applied only when publishing the UI preview
        # frame in the tracking pipeline.
        with self._lock:
            if self._stop.is_set():
                return
            self._stats.frames += 1
            self._stats.frame_ms = (
                0.9 * self._stats.frame_ms + 0.1 * elapsed_ms
                if self._stats.frame_ms
                else elapsed_ms
            )
            if stamp > 0.0:
                self._stats.fps = self._fps_meter.update(stamp)
            self._stats.width = int(image.shape[1]) if image.ndim >= 2 else 0
            self._stats.height = int(image.shape[0]) if image.ndim >= 2 else 0
            sequence = self._stats.frames
            self._frame = CameraFrame(
                image=image,
                timestamp=stamp,
                sequence=sequence,
                width=self._stats.width,
                height=self._stats.height,
                source=str(getattr(self.config, "source", "webcam") or "webcam"),
            )
            self._stats.source = self._frame.source
            self._stats.last_error = ""

    def _synthetic_loop(self) -> None:
        from .synthetic import SyntheticClip, SyntheticError, SyntheticScene

        try:
            scene = SyntheticScene(
                width=self.config.width,
                height=self.config.height,
                horizontal_fov_deg=self.config.horizontal_fov_deg,
                dictionary=self.config.dictionary,
                boards=self._boards,
            )
        except (SyntheticError, RuntimeError, ValueError) as exc:
            with self._lock:
                self._stats.last_error = f"synthetic camera unavailable: {exc}"
            LOGGER.warning("synthetic camera unavailable: %s", exc)
            self._running = False
            return

        # Marker identifiers are filled by the tracking configuration; the
        # scene's defaults match the documented 0/1/2 layout.
        with self._lock:
            self._stats.opened = True
            self._stats.device = "synthetic scene"
            self._stats.width = scene.width
            self._stats.height = scene.height
            self._stats.last_error = ""
        clip = SyntheticClip(scene, fps=int(self.config.fps))
        LOGGER.info(
            "synthetic camera running: %dx%d at %.1f fps (%d-frame loop)",
            scene.width,
            scene.height,
            float(self.config.fps),
            clip.loop_frames,
        )

        start = time.monotonic()
        period = 1.0 / max(1, int(self.config.fps))
        next_frame = start
        while not self._stop.is_set():
            stamp = time.monotonic()
            started = time.perf_counter()
            try:
                image = clip.render(stamp - start)
            except Exception as exc:
                with self._lock:
                    self._stats.last_error = f"synthetic render failed: {exc}"
                LOGGER.warning("synthetic render failed: %s", exc)
                self._stop.wait(0.2)
                continue
            elapsed = (time.perf_counter() - started) * 1000.0
            self._publish_frame(image, elapsed, stamp)

            next_frame += period
            delay = next_frame - time.monotonic()
            if delay > 0.0:
                self._stop.wait(delay)
            else:
                next_frame = time.monotonic()

        with self._lock:
            self._stats.opened = False

    def _capture_loop(self) -> None:
        if getattr(self.config, "source", "webcam") == "synthetic":
            self._synthetic_loop()
            return
        cv2 = None
        retry_at = 0.0
        errors = 0
        period = 1.0 / max(1, int(self.config.fps))
        next_frame = time.monotonic()

        while not self._stop.is_set():
            now = time.monotonic()
            if self._capture is None:
                if now < retry_at:
                    self._stop.wait(0.1)
                    continue
                if not self._open():
                    retry_at = now + 1.0
                    self._stop.wait(0.2)
                    continue
                cv2 = self._cv2
                errors = 0
                next_frame = time.monotonic()

            capture = self._capture
            if capture is None:
                retry_at = time.monotonic() + 0.5
                self._stop.wait(0.2)
                continue

            started = time.perf_counter()
            frame = None
            try:
                ok, frame = capture.read()
            except Exception as exc:
                ok, frame = False, None
                with self._lock:
                    self._stats.last_error = str(exc)
                LOGGER.debug("camera read raised: %s", exc)
            elapsed = (time.perf_counter() - started) * 1000.0
            read_time = time.monotonic()
            pos_msec = self._get_prop(cv2, capture, "CAP_PROP_POS_MSEC", 0.0)

            if not ok or frame is None:
                errors += 1
                with self._lock:
                    self._stats.read_errors += 1
                    self._stats.last_error = "camera returned no frame"
                if errors >= 5:
                    LOGGER.warning("camera stopped returning frames; reopening")
                    self._release()
                    retry_at = time.monotonic() + 0.5
                else:
                    self._stop.wait(0.005)
                continue
            errors = 0

            image = np.asarray(frame)
            stamp = self._frame_timestamp(cv2, pos_msec, read_time)
            self._publish_frame(image, elapsed, stamp)
            self._maybe_adapt_camera(cv2, image, read_time)
            with self._lock:
                self._stats.timestamp_source = self._timestamp_source

            # Pace reads to the configured rate. The capture thread keeps only
            # the newest frame, so this only prevents a busy loop when the
            # driver returns buffered frames faster than the sensor rate.
            next_frame += period
            delay = next_frame - time.monotonic()
            if delay > 0.0:
                self._stop.wait(delay)
            else:
                next_frame = time.monotonic()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def latest(self) -> Optional[CameraFrame]:
        """Return the newest frame. The image array must not be mutated."""
        with self._lock:
            return self._frame

    def latest_copy(self) -> Optional[CameraFrame]:
        frame = self.latest()
        if frame is None:
            return None
        return frame.copy()

    def stats(self) -> CameraStats:
        with self._lock:
            return CameraStats(
                running=self._stats.running,
                opened=self._stats.opened,
                fps=self._stats.fps,
                frame_ms=self._stats.frame_ms,
                width=self._stats.width,
                height=self._stats.height,
                frames=self._stats.frames,
                read_errors=self._stats.read_errors,
                last_error=self._stats.last_error,
                device=self._stats.device,
                fourcc=self._stats.fourcc,
                requested_width=self._stats.requested_width,
                requested_height=self._stats.requested_height,
                requested_fps=self._stats.requested_fps,
                mode_ok=self._stats.mode_ok,
                backend=self._stats.backend,
                timestamp_source=self._stats.timestamp_source,
                exposure=self._stats.exposure,
                gain=self._stats.gain,
                brightness=self._stats.brightness,
                detected_markers=self._stats.detected_markers,
                visible_markers=self._stats.visible_markers,
                auto_control=self._stats.auto_control,
                auto_actions=self._stats.auto_actions,
                source=self._stats.source,
                phone_connected=self._stats.phone_connected,
                phone_active=self._stats.phone_active,
                dropped_frames=self._stats.dropped_frames,
            )


class CameraRouter:
    """Route tracking between a fresh phone stream and the local capture.

    Only the active source is kept open. While fresh phone frames arrive the
    local camera is stopped, releasing the USB/device resources it holds. When
    the phone goes stale, the router reopens the local camera on a background
    manager thread so the capture loop never blocks on device startup. The
    previous instant fallback was deliberately removed: a short gap while the
    local camera reopens is cheaper than keeping two cameras running.
    """

    def __init__(self, base: CameraCapture, phone=None, timeout_s: float = 0.5):
        self.base = base
        self.phone = phone
        self.timeout_s = max(0.05, float(timeout_s))
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._base_lock = threading.Lock()
        self._running = False
        self._phone_active = False
        self._want_local: Optional[bool] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> None:
        with self._lifecycle_lock:
            with self._lock:
                if self._running:
                    return
                self._stop.clear()
                self._wake.clear()
                self._running = True
                self._phone_active = False
                # Wait for the first latest() call before choosing a source,
                # so a phone that is already streaming never opens the local
                # camera.
                self._want_local = None
                thread = threading.Thread(
                    target=self._manage_loop,
                    name="openvrcardboard-camera-router",
                    daemon=True,
                )
                self._thread = thread
                try:
                    thread.start()
                except BaseException:
                    self._thread = None
                    self._running = False
                    self._stop.set()
                    raise
        LOGGER.info("camera router started")

    def stop(self) -> None:
        with self._lifecycle_lock:
            with self._lock:
                self._running = False
                self._phone_active = False
                self._want_local = None
                self._stop.set()
                self._wake.set()
                thread = self._thread
                self._thread = None
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=3.0)
            self._stop_base()
        LOGGER.info("camera router stopped")

    def __enter__(self) -> "CameraRouter":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def _manage_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                want_local = self._want_local
            if want_local is True:
                self._start_base()
            elif want_local is False:
                self._stop_base()
            self._wake.wait(0.1)
            self._wake.clear()

    def _start_base(self) -> None:
        with self._base_lock:
            if self._stop.is_set() or getattr(self.base, "running", False):
                return
            if getattr(self.base, "stopping", False):
                # The previous capture thread is still unwinding its read;
                # retrying start() would only spam warnings and cannot open a
                # second capture until that thread exits.
                return
            try:
                self.base.start()
            except Exception:
                LOGGER.exception("could not reopen the local camera")

    def _stop_base(self) -> None:
        with self._base_lock:
            if not getattr(self.base, "running", False):
                return
            try:
                self.base.stop()
            except Exception:
                LOGGER.exception("could not release the local camera")

    def _phone_frame(self) -> Optional[CameraFrame]:
        if self.phone is None:
            return None
        getter = getattr(self.phone, "frame_if_active", None)
        if getter is None:
            return None
        try:
            return getter(self.timeout_s)
        except Exception:
            return None

    def _activate_phone(self) -> None:
        with self._lock:
            changed = not self._phone_active or self._want_local is not False
            self._phone_active = True
            self._want_local = False
        if changed:
            self._wake.set()

    def _fall_back_to_local(self) -> Optional[CameraFrame]:
        with self._lock:
            was_active = self._phone_active
            changed = was_active or self._want_local is not True
            self._phone_active = False
            self._want_local = True
        if changed:
            self._wake.set()
        if was_active:
            LOGGER.info("phone camera stopped; reopening the local camera")
        if not getattr(self.base, "running", False):
            return None
        return self.base.latest()

    def latest(self) -> Optional[CameraFrame]:
        frame = self._phone_frame()
        if frame is not None:
            self._activate_phone()
            return frame
        return self._fall_back_to_local()

    def wait_frame(
        self, after_sequence: int, timeout: float = 0.005
    ) -> Optional[CameraFrame]:
        """Wait for the next frame from the active source.

        Phone streams deliver a small ordered queue through ``wait_frame`` so
        bursts are processed rather than overwritten by ``latest()``. Local
        captures keep the existing newest-frame polling behaviour.
        """
        phone = self.phone
        if phone is not None:
            waiter = getattr(phone, "wait_frame", None)
            if callable(waiter):
                try:
                    frame = waiter(after_sequence, timeout)
                except Exception:
                    frame = None
                if frame is not None:
                    self._activate_phone()
                    return frame
            fresh = self._phone_frame()
            if fresh is not None:
                # The phone stream is still fresh even though no newer frame
                # was ready within the short wait (for example while the
                # decoder is recovering to a requested keyframe). Keep the
                # phone selected instead of tearing down to the local camera
                # on every brief gap.
                self._activate_phone()
                if fresh.sequence > int(after_sequence):
                    return fresh
                return None
        return self._fall_back_to_local()

    def latest_copy(self) -> Optional[CameraFrame]:
        phone_copy = getattr(self.phone, "latest_copy", None) if self.phone else None
        if callable(phone_copy) and self.phone_active():
            try:
                frame = phone_copy()
            except Exception:
                frame = None
            if frame is not None:
                return frame
        frame = self.latest()
        if frame is None:
            return None
        return frame.copy()

    def phone_active(self) -> bool:
        with self._lock:
            return self._phone_active

    def stats(self) -> CameraStats:
        if self.phone_active():
            getter = getattr(self.phone, "stats", None)
            if getter is not None:
                try:
                    stats = getter()
                    stats.phone_active = True
                    return stats
                except Exception:
                    pass
        stats = self.base.stats()
        stats.source = stats.source or str(
            getattr(self.base.config, "source", "webcam") or "webcam"
        )
        stats.phone_active = self.phone_active()
        if self.phone is not None:
            getter = getattr(self.phone, "connected", None)
            try:
                stats.phone_connected = bool(getter() if callable(getter) else getter)
            except Exception:
                stats.phone_connected = False
        return stats

    def report_marker_detection(self, detected: int, visible: int) -> None:
        # Only the local camera exposes exposure/gain controls. Feeding it
        # marker coverage while the phone is active would make an unused
        # camera drift.
        if self.phone_active():
            return
        reporter = getattr(self.base, "report_marker_detection", None)
        if reporter is not None:
            reporter(detected, visible)
