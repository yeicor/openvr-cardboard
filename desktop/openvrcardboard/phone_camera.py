"""Phone-as-webcam WebSocket receiver and low-latency H.264 decoder.

The Android app captures its rear or front camera, encodes H.264 with
MediaCodec and uploads Annex-B access units to ``/camera`` on
``phone.camera_port``. When the optional ``_cuda`` extension and an NVIDIA GPU
are available the desktop decodes with ``h264_cuvid`` and one fused CUDA
preprocessing kernel (gray, detection gray, cadenced preview BGR, cadenced
MediaPipe RGB and brightness) into pinned zero-copy buffers; otherwise it uses
the bundled ffmpeg decoder. Decoded frames are published through the same
interface as :class:`openvrcardboard.camera.CameraCapture`.

Only one phone is accepted at a time. Paired tokens from the shared registry
are checked in the URL, so camera mode reuses the phone's normal connection
settings. A phone frame becomes stale after ``phone.camera_timeout_s``;
:class:`CameraRouter` then falls back to the local camera until frames arrive
again.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import queue
import secrets
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional, cast
from urllib.parse import parse_qs, urlparse

import numpy as np

from .camera import CameraFrame, CameraStats, FrameRateMeter
from .config import PhoneConfig
from .gpu import cuda_extension_status, find_ffmpeg
from .pairing import TokenRegistry
from .rtp_transport import RTP_PAYLOAD_CAMERA, RtpUdpReceiver

LOGGER = logging.getLogger(__name__)

CAMERA_MAGIC = b"OVRC"
CAMERA_VERSION = 1
CAMERA_TYPE = 0x30
CAMERA_FLAG_KEYFRAME = 0x01
CAMERA_HEADER = struct.Struct("<4sBBHIdII")
CAMERA_HEADER_SIZE = CAMERA_HEADER.size
assert CAMERA_HEADER_SIZE == 28

_MAX_FRAME_BYTES = 8 << 20
_QUEUE_DEPTH = 120
# Decoded frames waiting for the tracking worker. Eight frames absorb a
# MediaCodec/network burst at 240 fps without accumulating a stale backlog;
# the oldest frame is dropped when this limit is exceeded.
_PENDING_FRAME_LIMIT = 8
# The CUDA decode thread keeps up with 1080p240 comfortably; a small input
# queue bounds burst latency, and overflowing it requests a fresh keyframe
# instead of decoding a broken reference chain.  Keep enough headroom for
# the one-off cold first decode / short desktop scheduling jitter (~100 ms).
_CUDA_QUEUE_DEPTH = 24
# While waiting for a keyframe, retry the request at this cadence. A dropped
# or ignored request must not leave the stream stalled until the encoder's
# next periodic keyframe (typically a full second later).
_KEYFRAME_REQUEST_INTERVAL_S = 0.15
# How long the decoder waits for another access unit before finalizing a
# pipelined frame when the phone stream goes quiet.
_PIPELINE_IDLE_FLUSH_S = 0.05

# Optional GPU marker result region appended to each CUDA decoder frame.
_MARKER_HEADER = struct.Struct("<Iiiiiif9i")
_MARKER_HEADER_SIZE = _MARKER_HEADER.size
_MARKER_ENTRY_SIZE = 40
_MARKER_MAX_RESULTS = 128
_MARKER_MAGIC = 0x4D4B5254
_MARKER_ENTRY_DTYPE = np.dtype(
    [("id", "<i4"), ("corners", "<f4", (8,)), ("refine_win", "<i4")]
)
assert _MARKER_ENTRY_DTYPE.itemsize == _MARKER_ENTRY_SIZE

# CUDA driver initialization can block for a couple of seconds in a fresh
# process. Warm it once on a background thread so the phone WebSocket receive
# loop never blocks on the first frame and the desktop UI stays responsive.
_CUDA_WARMUP_LOCK = threading.Lock()
_CUDA_WARMUP_DONE = threading.Event()
_CUDA_WARMUP_STARTED = False


def _start_cuda_warmup() -> None:
    global _CUDA_WARMUP_STARTED
    if not cuda_extension_status()[0]:
        _CUDA_WARMUP_DONE.set()
        return
    with _CUDA_WARMUP_LOCK:
        if _CUDA_WARMUP_STARTED:
            return
        _CUDA_WARMUP_STARTED = True

    def warm() -> None:
        try:
            module = importlib.import_module("openvrcardboard._cuda")
            callback = getattr(module, "warmup", None)
            if callable(callback):
                callback()
        except Exception:
            LOGGER.debug("CUDA warmup failed", exc_info=True)
        finally:
            _CUDA_WARMUP_DONE.set()

    try:
        threading.Thread(
            target=warm,
            name="openvrcardboard-cuda-warmup",
            daemon=True,
        ).start()
    except Exception:
        _CUDA_WARMUP_DONE.set()
        LOGGER.warning("could not start CUDA warmup thread", exc_info=True)


def _wait_cuda_warmup(timeout: float = 10.0) -> None:
    if not _CUDA_WARMUP_STARTED:
        return
    _CUDA_WARMUP_DONE.wait(max(0.0, float(timeout)))


def camera_key_for_info(info: dict) -> str:
    """Build a stable calibration key from a ``camera_hello`` payload.

    The Camera2 ID is only unique within one phone, so the key includes the
    device name reported by the app. A hello without a camera ID returns an
    empty key and keeps using the FOV estimate.
    """
    camera_id = str(info.get("camera_id", "") or "").strip()
    if not camera_id:
        return ""
    device = str(info.get("device", "") or info.get("name", "") or "phone").strip()
    return f"phone:{device}:{camera_id}"


class PhoneCameraError(RuntimeError):
    """Raised when the phone camera server cannot start."""


@dataclass(slots=True)
class _FrameArtifacts:
    """Prepared GPU views for one decoded phone frame.

    Every array is a zero-copy view into the decoder's pinned host buffer;
    keeping any view (or the ``CameraFrame`` built from it) alive keeps the
    pinned slot alive until the tracking, preview and inference workers drop
    it.  ``image`` is the CPU-compatible BGR frame used by overlays and the
    local-camera fallback paths; it is ``None`` on demand-driven frames where
    the decoder copied only luma/detection/inference planes.
    """

    image: Optional[np.ndarray]
    gray: Optional[np.ndarray]
    detection_gray: Optional[np.ndarray]
    inference_rgb: Optional[np.ndarray]
    brightness: float
    marker_ids: Optional[np.ndarray] = None
    marker_corners: Optional[np.ndarray] = None
    marker_scale: Optional[float] = None
    width: int = 0
    height: int = 0


class _FlushRequest:
    __slots__ = ("done", "frames", "error", "generation")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.frames = 0
        self.error = ""
        self.generation: Optional[int] = None


def pack_camera_frame(
    sequence: int,
    timestamp: float,
    width: int,
    height: int,
    payload: bytes,
    keyframe: bool = False,
) -> bytes:
    """Build one binary WebSocket camera message."""
    numeric_width = int(width)
    numeric_height = int(height)
    if not 16 <= numeric_width <= 7680 or not 16 <= numeric_height <= 4320:
        raise ValueError(
            f"invalid camera dimensions {numeric_width}x{numeric_height}"
        )
    stamp = float(timestamp)
    if not math.isfinite(stamp):
        raise ValueError("non-finite camera frame timestamp")
    flags = CAMERA_FLAG_KEYFRAME if keyframe else 0
    return (
        CAMERA_HEADER.pack(
            CAMERA_MAGIC,
            CAMERA_VERSION,
            CAMERA_TYPE,
            flags,
            int(sequence) & 0xFFFFFFFF,
            stamp,
            numeric_width,
            numeric_height,
        )
        + bytes(payload)
    )


def parse_camera_frame(data: bytes) -> tuple[int, float, int, int, bytes, bool]:
    """Return ``(sequence, timestamp, width, height, payload, keyframe)``."""
    if len(data) < CAMERA_HEADER_SIZE:
        raise ValueError("camera frame is shorter than its header")
    magic, version, kind, flags, sequence, timestamp, width, height = CAMERA_HEADER.unpack_from(
        data
    )
    if magic != CAMERA_MAGIC:
        raise ValueError("camera frame has a bad magic")
    if version != CAMERA_VERSION:
        raise ValueError(f"unsupported camera protocol version {version}")
    if kind != CAMERA_TYPE:
        raise ValueError(f"unexpected camera packet type {kind}")
    if not 16 <= width <= 7680 or not 16 <= height <= 4320:
        raise ValueError(f"implausible camera dimensions {width}x{height}")
    if not math.isfinite(timestamp):
        raise ValueError("non-finite camera frame timestamp")
    return (
        int(sequence),
        float(timestamp),
        int(width),
        int(height),
        bytes(data[CAMERA_HEADER_SIZE:]),
        bool(flags & CAMERA_FLAG_KEYFRAME),
    )


class _H264Decoder:
    """ffmpeg child process fed one Annex-B access unit at a time."""

    backend = "ffmpeg"
    supports_capture_timestamps = True

    def __init__(
        self,
        width: int,
        height: int,
        on_frame: Callable[[np.ndarray, float], None],
        on_error: Optional[Callable[[str], None]] = None,
        on_keyframe_request: Optional[Callable[[], None]] = None,
        on_frame_timestamped: Optional[Callable[..., None]] = None,
    ):
        self.width = int(width)
        self.height = int(height)
        self.on_frame = on_frame
        self.on_frame_timestamped = on_frame_timestamped
        self.on_error = on_error
        self.on_keyframe_request = on_keyframe_request
        self._capture_times: deque[Optional[float]] = deque()
        self._queue: queue.Queue[tuple[bytes, bool]] = queue.Queue(_QUEUE_DEPTH)
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._waiting_keyframe = False
        self._last_keyframe_request = 0.0
        # Incremented by reset_stream() so a frame that was already being
        # decoded for a replaced session cannot be published as new.
        self._generation = 0
        self._stream_reset_pending = False
        self._error = ""
        self._failed = False
        self.dropped = 0
        self.frames = 0
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._threads: list[threading.Thread] = []

        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise PhoneCameraError(
                "phone camera decoding needs ffmpeg (install it or the "
                "'video' extra)"
            )
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-flags",
            "low_delay",
            "-probesize",
            "200000",
            "-analyzeduration",
            "0",
            # Keep decode latency and CPU contention bounded on high-core
            # hosts; a 720p240 H.264 stream is comfortable on two threads.
            "-threads",
            "2",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-fps_mode",
            "passthrough",
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            raise PhoneCameraError(f"could not start ffmpeg: {exc}") from exc

        writer = threading.Thread(
            target=self._write_loop, name="openvrcardboard-camera-h264-write", daemon=True
        )
        reader = threading.Thread(
            target=self._read_loop, name="openvrcardboard-camera-h264-read", daemon=True
        )
        stderr = threading.Thread(
            target=self._stderr_loop, name="openvrcardboard-camera-h264-log", daemon=True
        )
        self._threads = []
        try:
            for thread in (writer, reader, stderr):
                thread.start()
                self._threads.append(thread)
        except BaseException:
            # A failed thread start must not leak the ffmpeg process or any
            # threads that already started before the failure.
            self.close()
            raise

    @property
    def error(self) -> str:
        return self._error

    @property
    def failed(self) -> bool:
        return self._failed

    def feed(
        self,
        data: bytes,
        keyframe: bool,
        capture_time: Optional[float] = None,
    ) -> None:
        if not data:
            return
        with self._lock:
            if self._stop.is_set():
                return
            if self._waiting_keyframe and not keyframe:
                self.dropped += 1
                self._retry_keyframe_request()
                return
            capture_times = getattr(self, "_capture_times", None)
            if capture_times is None:
                capture_times = deque()
                self._capture_times = capture_times
            try:
                self._queue.put_nowait((bytes(data), bool(keyframe)))
                capture_times.append(capture_time)
                if keyframe:
                    self._waiting_keyframe = False
                    self._stream_reset_pending = False
                return
            except queue.Full:
                pass
            # The decoder or the network fell behind: queued access units
            # have already lost their reference chain. Drop them, but keep an
            # incoming keyframe because it restarts decoding immediately.
            drained = 0
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
                drained += 1
                if capture_times:
                    capture_times.popleft()
            self.dropped += drained
            if keyframe:
                try:
                    self._queue.put_nowait((bytes(data), True))
                    capture_times.append(capture_time)
                    self._waiting_keyframe = False
                    self._stream_reset_pending = False
                    return
                except queue.Full:
                    pass
            self.dropped += 1
            self._waiting_keyframe = True
            self._retry_keyframe_request()

    def _retry_keyframe_request(self, force: bool = False) -> None:
        """Ask the phone for an IDR, retrying while the decoder waits.

        Keeping this check on every dropped frame guarantees a request is
        eventually sent even when an earlier attempt was rate-limited. Without
        it an overflow that repeated within the debounce window could leave
        the decoder waiting for the encoder's one-second periodic keyframe.
        """
        callback = getattr(self, "on_keyframe_request", None)
        if callback is None:
            return
        now = time.monotonic()
        last = float(getattr(self, "_last_keyframe_request", 0.0) or 0.0)
        if not force and now - last < _KEYFRAME_REQUEST_INTERVAL_S:
            return
        self._last_keyframe_request = now
        try:
            callback()
        except Exception:
            pass

    def reset_stream(self) -> None:
        """Drop queued access units when a new phone session takes over."""
        with self._lock:
            self._generation = getattr(self, "_generation", 0) + 1
            self._stream_reset_pending = True
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            capture_times = getattr(self, "_capture_times", None)
            if capture_times is not None:
                capture_times.clear()
            self._waiting_keyframe = True

    def _write_loop(self) -> None:
        process = self._process
        stream = process.stdin if process is not None else None
        while not self._stop.is_set():
            try:
                data, _keyframe = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if stream is None:
                return
            try:
                stream.write(data)
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._fail(f"ffmpeg input closed: {exc}")
                return

    def _read_loop(self) -> None:
        process = self._process
        stream = cast(Any, process.stdout) if process is not None else None
        if stream is None:
            return
        frame_bytes = self.width * self.height * 3
        while not self._stop.is_set():
            image = np.empty((self.height, self.width, 3), dtype=np.uint8)
            view = memoryview(image).cast("B")
            offset = 0
            started = time.perf_counter()
            with self._lock:
                generation = getattr(self, "_generation", 0)
            while offset < frame_bytes:
                try:
                    count = stream.readinto(view[offset:])
                except (BrokenPipeError, OSError, ValueError) as exc:
                    self._fail(f"ffmpeg output closed: {exc}")
                    return
                if not count:
                    if not self._stop.is_set():
                        self._fail(self._error or "ffmpeg stopped producing frames")
                    return
                offset += int(count)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                if (
                    self._stop.is_set()
                    or generation != getattr(self, "_generation", 0)
                    or getattr(self, "_stream_reset_pending", False)
                ):
                    continue
                self.frames += 1
                capture_times = getattr(self, "_capture_times", None)
                capture_time = (
                    capture_times.popleft()
                    if capture_times
                    else None
                )
                timestamped = getattr(self, "on_frame_timestamped", None)
                try:
                    if timestamped is not None:
                        timestamped(image, elapsed_ms, None, capture_time)
                    else:
                        self.on_frame(image, elapsed_ms)
                except Exception:
                    LOGGER.debug("phone camera frame callback failed", exc_info=True)

    def _stderr_loop(self) -> None:
        process = self._process
        stream = process.stderr if process is not None else None
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    self._error = line[-500:]
                    LOGGER.debug("phone camera ffmpeg: %s", line)
        except (OSError, ValueError):
            return

    def _fail(self, message: str) -> None:
        if self._error:
            message = f"{message} ({self._error})"
        self._error = message
        self._failed = True
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:
                pass

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        process = self._process
        if process is not None:
            # Kill ffmpeg before touching stdin. A writer thread may be blocked
            # in a pipe write (notably on Windows when ffmpeg stopped reading),
            # and closing stdin first can then deadlock with that write. Once
            # the child is gone the blocked write fails and the pipe can be
            # closed safely.
            try:
                process.kill()
            except Exception:
                pass
            try:
                process.wait(timeout=1.0)
            except Exception:
                pass
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
        for thread in self._threads:
            if thread is not threading.current_thread() and thread.is_alive():
                thread.join(timeout=1.0)
        self._threads = []


_DEFAULT_H264_DECODER = _H264Decoder


class _CudaH264Decoder:
    """Optional CUDA/NVDEC decoder with one fused preprocessing kernel.

    The public surface matches :class:`_H264Decoder` (``feed``, ``close``,
    ``failed``, ``error``, ``dropped`` and ``frames``) so the receiver's
    session lifecycle is identical for both backends.  Encoded access units
    are decoded on a dedicated thread; each decoded NV12 frame becomes one
    pinned host slot containing full-resolution BGR and gray, an optional
    area-downscaled detection gray, an optional area-downscaled RGB plane for
    MediaPipe and the native GPU ArUco marker region.  If the extension is
    missing or initialization fails the receiver falls back to the ffmpeg
    decoder, and malformed or absent marker headers fall back to CPU OpenCV.
    """

    backend = "cuda"
    supports_capture_timestamps = True

    def __init__(
        self,
        width: int,
        height: int,
        on_frame: Callable[..., None],
        on_error: Optional[Callable[[str], None]] = None,
        on_keyframe_request: Optional[Callable[[], None]] = None,
        on_frame_timestamped: Optional[Callable[..., None]] = None,
        pipeline_decode: bool = True,
        detection_width: int = 0,
        detection_height: int = 0,
        inference_width: int = 0,
        inference_height: int = 0,
        cuda_module: Optional[Any] = None,
        color_fps: float = 0.0,
        inference_fps: float = 0.0,
        marker_size: float = 0.08,
        horizontal_fov_deg: float = 65.0,
        focal_length_px: float = 0.0,
        copy_gray: bool = True,
    ):
        self.width = int(width)
        self.height = int(height)
        self.detection_width = max(0, int(detection_width))
        self.detection_height = max(0, int(detection_height))
        self.inference_width = max(0, int(inference_width))
        self.inference_height = max(0, int(inference_height))
        self.marker_size = float(marker_size)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.focal_length_px = float(focal_length_px)
        self._copy_gray = bool(copy_gray)
        self._pipeline_decode = bool(pipeline_decode)
        self._pipeline_has_pending = False
        self._pts_generation: dict[int, int] = {}
        self._pts_capture_time: dict[int, Optional[float]] = {}
        self.on_frame = on_frame
        self.on_frame_timestamped = on_frame_timestamped
        self.on_error = on_error
        self.on_keyframe_request = on_keyframe_request
        self._queue: queue.Queue[Optional[Any]] = queue.Queue(_CUDA_QUEUE_DEPTH)
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._waiting_keyframe = False
        self._last_keyframe_request = 0.0
        self._error = ""
        self._failed = False
        self._closed = False
        self.dropped = 0
        self.frames = 0
        self._pts = 0
        self._generation = 0
        self._thread: Optional[threading.Thread] = None
        # 0 = every frame, > 0 = maximum cadence in Hz, < 0 = never.  The
        # tracking worker drops full-resolution BGR to a preview-rate cadence
        # and skips the MediaPipe plane when hand/body tracking is disabled.
        self._color_fps = float(color_fps)
        self._inference_fps = float(inference_fps)
        self._next_color = 0.0
        self._next_inference = 0.0

        module: Any = cuda_module
        if module is None:
            if not cuda_extension_status()[0]:
                raise PhoneCameraError("CUDA decoder is not available")
            try:
                module = importlib.import_module("openvrcardboard._cuda")
            except Exception as exc:
                raise PhoneCameraError(
                    f"could not import the CUDA decoder: {exc}"
                ) from exc
        if not int(getattr(module, "available", 0) or 0):
            raise PhoneCameraError("CUDA decoder extension is unavailable")
        try:
            decoder_args = (
                self.width,
                self.height,
                self.detection_width,
                self.detection_height,
                self.inference_width,
                self.inference_height,
            )
            decoder = module.CudaDecoder(
                *decoder_args,
                marker_size=self.marker_size,
                horizontal_fov_deg=self.horizontal_fov_deg,
                focal_length_px=self.focal_length_px,
            )
            offsets = tuple(int(value) for value in decoder.plane_offsets)
            marker_offset = int(decoder.marker_offset)
        except Exception as exc:
            raise PhoneCameraError(f"could not initialize CUDA decoder: {exc}") from exc
        if len(offsets) != 6:
            raise PhoneCameraError("CUDA decoder returned invalid plane offsets")
        (
            self._off_gray,
            self._off_det,
            self._off_bgr,
            self._off_inf,
            _off_stats,
            self._total_bytes,
        ) = offsets
        if (
            marker_offset < 0
            or marker_offset + _MARKER_HEADER_SIZE > self._total_bytes
        ):
            raise PhoneCameraError("CUDA decoder returned invalid marker offset")
        self._marker_offset = marker_offset
        self._marker_empty_count = 0
        self._decoder = decoder
        thread = threading.Thread(
            target=self._decode_loop,
            name="openvrcardboard-camera-cuda-decode",
            daemon=True,
        )
        self._thread = thread
        try:
            thread.start()
        except BaseException:
            self._thread = None
            self.close()
            raise

    @property
    def error(self) -> str:
        return self._error

    @property
    def failed(self) -> bool:
        return self._failed

    def set_artifact_rates(self, color_fps: float, inference_fps: float) -> None:
        """Change output-plane cadences while the decoder is running.

        ``0`` requests a plane on every frame, a positive value limits it to
        that many frames per second, and a negative value disables it.  The
        tracking worker drops full-resolution BGR to the preview cadence and
        skips the MediaPipe RGB plane whenever hand/body tracking is off.
        """
        with self._lock:
            previous_color = self._color_fps
            previous_inference = self._inference_fps
            self._color_fps = float(color_fps)
            self._inference_fps = float(inference_fps)
            # Apply a changed cadence immediately instead of waiting for the
            # previous (unrelated) deadline to expire.
            if self._color_fps != previous_color:
                self._next_color = 0.0
            if self._inference_fps != previous_inference:
                self._next_inference = 0.0

    @staticmethod
    def _rate_due(fps: float, now: float, next_time: float) -> tuple[bool, float]:
        """Return ``(include, new_next_time)`` for one output-plane cadence."""
        if fps == 0.0:
            return True, 0.0
        if fps < 0.0:
            return False, 0.0
        period = 1.0 / fps
        if next_time <= 0.0:
            return True, now + period
        # A tiny early window keeps a 240 Hz stream from skipping a whole
        # frame when its 30 Hz cadence deadline falls a few microseconds
        # between two arrivals.
        if now + period * 0.15 >= next_time:
            next_time += period
            if next_time <= now - period:
                next_time = now + period
            return True, next_time
        return False, next_time

    def feed(
        self,
        data: bytes,
        keyframe: bool,
        capture_time: Optional[float] = None,
    ) -> None:
        if not data:
            return
        with self._lock:
            if self._stop.is_set() or self._failed:
                return
            if self._waiting_keyframe and not keyframe:
                self.dropped += 1
                self._retry_keyframe_request()
                return
            pts = self._pts
            self._pts += 1
            item = (bytes(data), pts, bool(keyframe), self._generation)
            try:
                self._queue.put_nowait(item)
                if keyframe:
                    self._waiting_keyframe = False
                self._record_pts_generation_locked(pts, item[3])
                self._record_pts_capture_time_locked(pts, capture_time)
                return
            except queue.Full:
                pass
            # The decoder fell behind. A queued flush request must still be
            # completed, and an incoming keyframe restarts decoding at once.
            self.dropped += self._drain_queue_locked("queue overflow")
            if keyframe:
                try:
                    self._queue.put_nowait(item)
                    self._waiting_keyframe = False
                    self._record_pts_generation_locked(pts, item[3])
                    self._record_pts_capture_time_locked(pts, capture_time)
                    return
                except queue.Full:
                    pass
            self.dropped += 1
            self._waiting_keyframe = True
            self._retry_keyframe_request()

    def _retry_keyframe_request(self, force: bool = False) -> None:
        """Ask the phone for an IDR, retrying while the decoder waits."""
        callback = getattr(self, "on_keyframe_request", None)
        if callback is None:
            return
        now = time.monotonic()
        last = float(getattr(self, "_last_keyframe_request", 0.0) or 0.0)
        if not force and now - last < _KEYFRAME_REQUEST_INTERVAL_S:
            return
        self._last_keyframe_request = now
        try:
            callback()
        except Exception:
            pass

    def _record_pts_generation_locked(self, pts: int, generation: int) -> None:
        mapping = getattr(self, "_pts_generation", None)
        if mapping is not None:
            mapping[int(pts)] = int(generation)

    def _record_pts_capture_time_locked(
        self, pts: int, capture_time: Optional[float]
    ) -> None:
        mapping = getattr(self, "_pts_capture_time", None)
        if mapping is not None:
            if capture_time is None:
                mapping.pop(int(pts), None)
            else:
                mapping[int(pts)] = float(capture_time)

    def _drain_queue_locked(self, error: str) -> int:
        """Empty the pending queue under ``_lock``.

        Pending flush requests are completed with ``error`` so callers never
        wait out their timeout, and the number of discarded media frames is
        returned for drop accounting.
        """
        dropped = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, _FlushRequest):
                if not item.done.is_set():
                    item.error = error
                    item.done.set()
            elif isinstance(item, tuple):
                dropped += 1
                mapping = getattr(self, "_pts_generation", None)
                if mapping is not None and len(item) >= 2:
                    mapping.pop(int(item[1]), None)
                capture_times = getattr(self, "_pts_capture_time", None)
                if capture_times is not None and len(item) >= 2:
                    capture_times.pop(int(item[1]), None)
            try:
                self._queue.task_done()
            except ValueError:
                pass
        return dropped

    def reset_stream(self) -> None:
        """Discard pending and in-flight frames when a new phone takes over."""
        with self._lock:
            self._generation += 1
            self._drain_queue_locked("session replaced")
            mapping = getattr(self, "_pts_generation", None)
            if mapping is not None:
                mapping.clear()
            capture_times = getattr(self, "_pts_capture_time", None)
            if capture_times is not None:
                capture_times.clear()
            self._waiting_keyframe = True
            self._next_color = 0.0
            self._next_inference = 0.0
            self._marker_empty_count = 0

    def _retry_allowed(self) -> bool:
        """Whether the next frame should schedule a full-resolution retry."""
        if not (
            self.detection_width > 0
            and self.detection_height > 0
            and self.detection_width < self.width
        ):
            return False
        with self._lock:
            return self._marker_empty_count % 3 == 2

    def flush(self, timeout: float = 1.0) -> int:
        """Flush libavcodec's delayed frame through the decode thread."""
        request = _FlushRequest()
        with self._lock:
            if self._stop.is_set() or self._failed or self._thread is None:
                return 0
            request.generation = self._generation
            try:
                self._queue.put_nowait(request)
            except queue.Full:
                return 0
        if not request.done.wait(max(0.0, float(timeout))):
            return 0
        if request.error:
            return 0
        return request.frames

    def _decode_loop(self) -> None:
        while not self._stop.is_set():
            pipeline_pending = bool(self._pipeline_has_pending)
            try:
                item = self._queue.get(
                    timeout=_PIPELINE_IDLE_FLUSH_S if pipeline_pending else 0.1
                )
            except queue.Empty:
                if (
                    pipeline_pending
                    and not self._stop.is_set()
                    and not self._failed
                ):
                    try:
                        started = time.perf_counter()
                        results = self._decoder.flush_pending()
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        self._pipeline_has_pending = False
                        self._emit_results(
                            results,
                            elapsed_ms,
                            True,
                            True,
                            generation=self._generation,
                        )
                    except Exception as exc:
                        self._fail(f"CUDA pending flush failed: {exc}")
                        return
                continue
            if item is None:
                try:
                    self._queue.task_done()
                except ValueError:
                    pass
                break
            if isinstance(item, _FlushRequest):
                try:
                    started = time.perf_counter()
                    flush_results: list[Any] = list(
                        self._decoder.flush_pending()
                    )
                    self._pipeline_has_pending = False
                    flush_results.extend(self._decoder.flush())
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    count = self._emit_results(
                        flush_results,
                        elapsed_ms,
                        True,
                        True,
                        generation=getattr(item, "generation", None),
                    )
                    item.frames = count
                except Exception as exc:
                    item.error = str(exc)
                    self._fail(f"CUDA flush failed: {exc}")
                finally:
                    request = item
                    try:
                        self._queue.task_done()
                    except ValueError:
                        pass
                    request.done.set()
                continue
            data, pts, keyframe, generation = item
            if generation != self._generation:
                mapping = getattr(self, "_pts_generation", None)
                if mapping is not None:
                    mapping.pop(int(pts), None)
                capture_times = getattr(self, "_pts_capture_time", None)
                if capture_times is not None:
                    capture_times.pop(int(pts), None)
                try:
                    self._queue.task_done()
                except ValueError:
                    pass
                continue
            now = time.monotonic()
            color_fps = self._color_fps
            inference_fps = self._inference_fps
            include_color, self._next_color = self._rate_due(
                color_fps, now, self._next_color
            )
            include_inference, self._next_inference = self._rate_due(
                inference_fps, now, self._next_inference
            )
            started = time.perf_counter()
            try:
                decode_results: Any = self._decoder.decode(
                    data,
                    pts,
                    keyframe,
                    color=include_color,
                    inference=include_inference,
                    retry_allowed=self._retry_allowed(),
                    copy_gray=self._copy_gray,
                    pipeline=bool(getattr(self, "_pipeline_decode", True)),
                )
                self._pipeline_has_pending = bool(
                    getattr(self, "_pipeline_decode", True)
                )
            except Exception as exc:
                self._fail(f"CUDA decode failed: {exc}")
                try:
                    self._queue.task_done()
                except ValueError:
                    pass
                return
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if generation != self._generation:
                # A replacement phone session took over while this frame was
                # decoding; never publish the previous session's picture and
                # release the pinned slot immediately.
                decode_results = ()
                try:
                    self._queue.task_done()
                except ValueError:
                    pass
                continue
            try:
                self._emit_results(
                    decode_results,
                    elapsed_ms,
                    include_color,
                    include_inference,
                    generation=generation,
                )
            except Exception as exc:
                self._fail(f"CUDA frame preparation failed: {exc}")
                try:
                    self._queue.task_done()
                except ValueError:
                    pass
                return
            try:
                self._queue.task_done()
            except ValueError:
                pass

    def _emit_results(
        self,
        results: Any,
        elapsed_ms: float,
        include_color: bool,
        include_inference: bool,
        generation: Optional[int] = None,
    ) -> int:
        count = 0
        mapping = getattr(self, "_pts_generation", None)
        for result in results or ():
            buffer, brightness, pts = result
            session_generation = None
            if mapping is not None:
                session_generation = mapping.pop(int(pts), None)
            capture_times = getattr(self, "_pts_capture_time", None)
            capture_time = (
                capture_times.pop(int(pts), None)
                if capture_times is not None
                else None
            )
            if mapping is not None and (
                session_generation is None
                or session_generation != self._generation
                or (
                    generation is not None
                    and session_generation != generation
                )
            ):
                # Frame launched for an earlier phone session.
                continue
            artifacts = self._build_artifacts(
                buffer,
                float(brightness),
                bool(getattr(buffer, "has_color", include_color)),
                bool(getattr(buffer, "has_inference", include_inference)),
            )
            with self._lock:
                if self._stop.is_set() or (
                    generation is not None and generation != self._generation
                ):
                    break
                self.frames += 1
                count += 1
                timestamped = getattr(self, "on_frame_timestamped", None)
                try:
                    if timestamped is not None:
                        timestamped(
                            artifacts.image, elapsed_ms, artifacts, capture_time
                        )
                    else:
                        self.on_frame(artifacts.image, elapsed_ms, artifacts)
                except Exception:
                    LOGGER.debug("phone camera frame callback failed", exc_info=True)
        return count

    def _build_artifacts(
        self,
        buffer: Any,
        brightness: float,
        include_color: bool = True,
        include_inference: bool = True,
    ) -> _FrameArtifacts:
        raw = np.frombuffer(buffer, dtype=np.uint8)
        if raw.ndim != 1 or raw.size < self._total_bytes:
            raise ValueError("CUDA pinned frame buffer is smaller than expected")
        pixels = self.width * self.height
        gray: Optional[np.ndarray] = raw[
            self._off_gray : self._off_gray + pixels
        ].reshape(self.height, self.width)
        bgr: Optional[np.ndarray] = None
        if include_color:
            bgr = raw[self._off_bgr : self._off_bgr + pixels * 3].reshape(
                self.height, self.width, 3
            )
        detection_gray = None
        if self.detection_width > 0 and self.detection_height > 0:
            det_pixels = self.detection_width * self.detection_height
            detection_gray = raw[
                self._off_det : self._off_det + det_pixels
            ].reshape(self.detection_height, self.detection_width)
        inference_rgb = None
        if (
            include_inference
            and self.inference_width > 0
            and self.inference_height > 0
        ):
            inf_pixels = self.inference_width * self.inference_height
            inference_rgb = raw[
                self._off_inf : self._off_inf + inf_pixels * 3
            ].reshape(self.inference_height, self.inference_width, 3)
        marker_ids: Optional[np.ndarray] = None
        marker_corners: Optional[np.ndarray] = None
        marker_scale: Optional[float] = None
        gray_skipped = False
        reserved: tuple[Any, ...] = ()
        try:
            header = _MARKER_HEADER.unpack_from(raw, self._marker_offset)
            magic = int(header[0])
            marker_count = int(header[3])
            raw_scale = float(header[6])
            reserved = tuple(header[7:])
        except struct.error:
            magic = 0
            marker_count = 0
            raw_scale = 0.0
        if magic == _MARKER_MAGIC and raw_scale > 0.0 and np.isfinite(raw_scale):
            gray_skipped = bool(reserved and (reserved[0] & 1))
            count = max(0, min(int(marker_count), _MARKER_MAX_RESULTS))
            entry_start = self._marker_offset + _MARKER_HEADER_SIZE
            available = max(
                0, (raw.size - entry_start) // _MARKER_ENTRY_SIZE
            )
            count = min(count, available)
            if count:
                records = np.frombuffer(
                    raw,
                    dtype=_MARKER_ENTRY_DTYPE,
                    count=count,
                    offset=entry_start,
                )
                marker_ids = np.array(
                    records["id"], dtype=np.int32, copy=True
                )
                marker_corners = np.array(
                    records["corners"], dtype=np.float32, copy=True
                ).reshape(count, 4, 2)
            else:
                marker_ids = np.empty((0,), dtype=np.int32)
                marker_corners = np.empty((0, 4, 2), dtype=np.float32)
            marker_scale = float(raw_scale)
            with self._lock:
                if count == 0:
                    self._marker_empty_count += 1
                else:
                    self._marker_empty_count = 0
        if gray_skipped:
            # Native only omits the large full-resolution gray D2H copy when
            # the marker header is a valid full-resolution GPU result.
            gray = None
        return _FrameArtifacts(
            image=bgr,
            gray=gray,
            detection_gray=detection_gray,
            inference_rgb=inference_rgb,
            brightness=float(brightness),
            marker_ids=marker_ids,
            marker_corners=marker_corners,
            marker_scale=marker_scale,
            width=self.width,
            height=self.height,
        )

    def _fail(self, message: str) -> None:
        with self._lock:
            if self._failed:
                return
            if self._error:
                message = f"{message} ({self._error})"
            self._error = message
            self._failed = True
            self._drain_queue_locked(message)
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            already = self._closed
            self._closed = True
            self._stop.set()
            thread = self._thread
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        if already:
            return
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if thread is None or not thread.is_alive():
            try:
                self._decoder.close()
            except Exception:
                pass


class PhoneCameraReceiver:
    """WebSocket server that turns a phone's H.264 stream into camera frames."""

    def __init__(
        self,
        config: PhoneConfig,
        host: str = "0.0.0.0",
        token_registry=None,
        *,
        detection_width: int = 0,
        inference_width: int = 0,
        inference_height: int = 0,
        color_fps: float = 0.0,
        inference_fps: float = 0.0,
        marker_size: float = 0.08,
        horizontal_fov_deg: float = 65.0,
        copy_gray: bool = True,
    ):
        self.config = config
        self.host = host
        self.token_registry = token_registry or TokenRegistry()
        # Tracking settings used to size the CUDA preprocessing planes.  The
        # marker pipeline accepts a GPU detection gray only when its shape
        # matches its configured downscale target, and MediaPipe accepts the
        # GPU RGB only when it matches its inference dimensions.
        self._cuda_detection_width = max(0, int(detection_width))
        self._cuda_inference_width = max(0, int(inference_width))
        self._cuda_inference_height = max(0, int(inference_height))
        self._cuda_color_fps = float(color_fps)
        self._cuda_inference_fps = float(inference_fps)
        self._cuda_marker_size = float(marker_size)
        self._cuda_horizontal_fov_deg = float(horizontal_fov_deg)
        self._cuda_copy_gray = bool(copy_gray)
        self._cuda_failed = False
        self._requested_width = 0
        self._requested_height = 0
        self._requested_fps = 0
        self._bitrate_mbps = float(getattr(config, "camera_bitrate_mbps", 40.0))

        self._lifecycle_lock = threading.RLock()
        self._running = False
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._start_error = ""
        self._server: Optional[Any] = None
        self._server_thread: Optional[threading.Thread] = None
        self._local_port = int(getattr(config, "camera_port", 8766))
        self._session = secrets.token_hex(2)

        # Condition so the tracking worker waits for the next decoded frame
        # instead of polling or missing frames that arrive in a burst.
        self._lock = threading.Condition()
        self._frame: Optional[CameraFrame] = None
        self._latest_color: Optional[CameraFrame] = None
        self._pending: deque[tuple[int, CameraFrame]] = deque()
        self._frames = 0
        self._sequence = 0
        self._fps = 0.0
        self._fps_meter = FrameRateMeter()
        self._frame_ms = 0.0
        self._last_error = ""
        self._connected = False
        self._accept_frames = False
        self._address = ""
        self._info: dict = {}
        self._horizontal_fov_deg = 0.0
        self._camera_id = ""
        self._camera_key = ""
        self._camera_name = ""
        # Each accepted phone connection gets a session id so a slow
        # cleanup from a replaced connection can never clear the new
        # session's state or close its decoder.
        self._active_session = 0
        self._next_session = 0

        self._client_lock = threading.Lock()
        self._connection: Optional[Any] = None
        self._send_lock = threading.Lock()
        self._rtp_lock = threading.Lock()
        self._rtp_receiver: Optional[RtpUdpReceiver] = None
        self._rtp_session = 0
        self._rtp_port = 0
        self._keyframe_lock = threading.Lock()
        self._last_keyframe_request = 0.0

        self._decoder_lock = threading.Lock()
        self._decoder: Optional[Any] = None
        self._decoder_size = (0, 0)
        self._decoder_session = 0
        # Asynchronous decoder creation for the live server path. Frames that
        # arrive while a slow cold CUDA initialization runs are kept only if
        # they form a contiguous sequence starting with a keyframe.
        self._decoder_starting_size: Optional[tuple[int, int]] = None
        self._decoder_starting_session = 0
        self._decoder_starting_generation = 0
        self._decoder_warmup_pending = False
        self._decoder_pending: deque[tuple[bytes, bool]] = deque()
        self._decoder_pending_capture_times: deque[Optional[float]] = deque()
        self._decoder_pending_waiting = True
        self._predecode_dropped = 0
        self._last_predecode_keyframe_request = 0.0
        self._decoder_precreate_cancel: Optional[threading.Event] = None

        # Phone camera packets carry the MediaCodec presentation timestamp
        # from the phone's monotonic clock. A rolling minimum of arrival - pts
        # estimates the clock offset without needing the (camera-mode-off)
        # IMU clock sync, removing socket/encoder jitter from frame timestamps
        # while keeping them anchored to real capture cadence.
        self._capture_clock_offset: Optional[float] = None
        self._capture_clock_candidates: deque[float] = deque(maxlen=256)
        self._last_capture_pts: Optional[float] = None
        self._last_capture_arrival = 0.0
        self._last_mapped_capture = 0.0
        self._timestamp_source = "arrival"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    @property
    def local_port(self) -> int:
        return self._local_port

    @property
    def udp_port(self) -> int:
        with self._rtp_lock:
            return self._rtp_port

    def horizontal_fov(self) -> float:
        """Reported phone camera horizontal FOV in degrees (0 when unknown)."""
        with self._lock:
            return float(self._horizontal_fov_deg)

    def camera_id(self) -> str:
        """Camera2 ID reported by the connected phone (empty when unknown)."""
        with self._lock:
            return self._camera_id

    def camera_key(self) -> str:
        """Stable calibration key for the connected phone camera."""
        with self._lock:
            return self._camera_key

    def camera_name(self) -> str:
        """Human-readable name for the connected phone camera."""
        with self._lock:
            return self._camera_name

    def start(self, timeout: float = 5.0) -> None:
        with self._lifecycle_lock:
            self._start_locked(timeout)

    def _start_locked(self, timeout: float) -> None:
        if self._running:
            return
        old = self._server_thread
        if old is not None and old.is_alive():
            LOGGER.warning(
                "phone camera server is still stopping; not starting another listener"
            )
            return
        self._server_thread = None
        self._stop.clear()
        self._ready.clear()
        self._start_error = ""
        self._accept_frames = False
        self._running = True
        if (
            not self._cuda_failed
            and _H264Decoder is _DEFAULT_H264_DECODER
            and cuda_extension_status()[0]
        ):
            _start_cuda_warmup()
        self._server_thread = threading.Thread(
            target=self._server_loop,
            name="openvrcardboard-phone-camera",
            daemon=True,
        )
        try:
            self._server_thread.start()
        except BaseException:
            self._running = False
            self._stop.set()
            self._server_thread = None
            raise
        if not self._ready.wait(timeout):
            self.stop()
            raise PhoneCameraError("phone camera server did not start in time")
        if self._start_error:
            error = self._start_error
            self.stop()
            raise PhoneCameraError(error)
        LOGGER.info(
            "phone camera listening on port %d (token %s)",
            self._local_port,
            "required" if self._tokens_required() else "not set",
        )

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if (
            not self._running
            and self._server is None
            and self._server_thread is None
        ):
            return
        self._running = False
        self._stop.set()
        self._close_rtp_receiver()
        self._close_client()
        self._close_decoder()
        server = self._server
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
        thread = self._server_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
            if not thread.is_alive():
                self._server_thread = None
        elif thread is None:
            self._server_thread = None
        self._server = None
        with self._lock:
            self._frame = None
            self._latest_color = None
            self._pending.clear()
            self._connected = False
            self._accept_frames = False
            self._active_session = 0
            self._reset_capture_clock_locked()
            self._lock.notify_all()
        with self._decoder_lock:
            self._decoder_starting_size = None
            self._decoder_starting_session = 0
            self._decoder_starting_generation += 1
            self._decoder_warmup_pending = False
            self._clear_decoder_pending_locked()
            cancel_precreate = self._decoder_precreate_cancel
            if cancel_precreate is not None:
                cancel_precreate.set()
                self._decoder_precreate_cancel = None
        LOGGER.info("phone camera stopped")

    def __enter__(self) -> "PhoneCameraReceiver":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Server thread
    # ------------------------------------------------------------------
    def _server_loop(self) -> None:
        try:
            from websockets.sync.server import serve
        except ImportError:
            self._start_error = "phone camera needs the 'websockets' package"
            self._ready.set()
            return
        listener = None
        try:
            listener = socket.create_server(
                (self.host, int(getattr(self.config, "camera_port", 8766))),
                backlog=8,
            )
            self._local_port = int(listener.getsockname()[1])
            with serve(
                self._handle_client,
                sock=listener,
                max_size=_MAX_FRAME_BYTES,
                compression=None,
                ping_interval=10.0,
                ping_timeout=10.0,
            ) as server:
                self._server = server
                self._ready.set()
                server.serve_forever()
        except Exception as exc:
            self._start_error = (
                f"could not start phone camera on port "
                f"{getattr(self.config, 'camera_port', 8766)}: {exc}"
            )
            self._ready.set()
            LOGGER.warning("%s", self._start_error)
        finally:
            if listener is not None:
                try:
                    listener.close()
                except OSError:
                    pass
            if not self._running:
                self._ready.set()

    def _handle_client(self, connection: Any) -> None:
        path = ""
        try:
            path = connection.request.path
        except Exception:
            pass
        parsed = urlparse(path)
        if parsed.path != "/camera":
            self._send_json({"type": "error", "message": "unknown path"}, connection)
            connection.close()
            return
        query = parse_qs(parsed.query)
        supplied = (query.get("token") or [""])[0]
        if self._tokens_required() and not self._token_authorized(supplied):
            self._send_json(
                {"type": "error", "message": "invalid pairing token"}, connection
            )
            connection.close()
            return

        with self._client_lock:
            previous = self._connection
            self._connection = connection

        address = str(getattr(connection, "remote_address", "") or "")
        with self._lock:
            self._next_session += 1
            session = self._next_session
            self._active_session = session
            self._connected = True
            # Suppress publication until any carried decoder has dropped its
            # previous session's state below.
            self._accept_frames = False
            self._address = address
            self._last_error = ""
            self._frame = None
            self._latest_color = None
            self._pending.clear()
            self._fps = 0.0
            self._fps_meter.reset()
            self._lock.notify_all()
            self._info = {}
            self._horizontal_fov_deg = 0.0
            self._camera_id = ""
            self._camera_key = ""
            self._camera_name = ""
            self._reset_capture_clock_locked()
        # Carry an existing decoder into the new session so its cleanup
        # cannot close it while the replacement is taking over. The first
        # frame will replace it if the size changed or it failed. Flush any
        # frames queued by the old phone so they cannot be published as new.
        with self._decoder_lock:
            self._clear_decoder_pending_locked()
            self._last_predecode_keyframe_request = 0.0
            with self._keyframe_lock:
                self._last_keyframe_request = 0.0
            cancel_precreate = self._decoder_precreate_cancel
            if cancel_precreate is not None:
                cancel_precreate.set()
                self._decoder_precreate_cancel = None
            if self._decoder_starting_size is not None:
                self._decoder_starting_session = session
            if self._decoder is not None:
                self._decoder_session = session
                reset_stream = getattr(self._decoder, "reset_stream", None)
                if callable(reset_stream):
                    try:
                        reset_stream()
                    except Exception:
                        LOGGER.debug(
                            "could not reset carried decoder stream",
                            exc_info=True,
                        )
        with self._lock:
            if self._active_session == session:
                self._accept_frames = True
                self._lock.notify_all()
        if previous is not None and previous is not connection:
            try:
                previous.close(1012, "replaced by another phone")
            except Exception:
                pass
        udp_port = self._start_rtp_receiver(session, connection, supplied)
        with self._rtp_lock:
            udp_transport = self._rtp_port > 0 and self._rtp_session == session
        welcome = {
            "type": "camera_welcome",
            "protocol": 1,
            "session": self._session,
            "codec": "h264",
            "bitrate_mbps": self._bitrate_mbps,
            "camera_transport": "rtp_udp" if udp_transport else "websocket",
            "camera_udp_port": int(udp_port),
        }
        self._send_json(welcome, connection)
        LOGGER.info("phone camera connected: %s", address)

        try:
            while self._running:
                try:
                    message = connection.recv(timeout=0.5)
                except TimeoutError:
                    continue
                except Exception:
                    break
                if message is None:
                    break
                with self._lock:
                    if self._active_session != session:
                        break
                if isinstance(message, bytes):
                    self._handle_binary(message, connection, session)
                else:
                    self._handle_text(message, connection, session)
        finally:
            self._close_rtp_receiver(session)
            with self._client_lock:
                current = self._connection is connection
                if current:
                    self._connection = None
            with self._lock:
                if self._active_session == session:
                    self._active_session = 0
                    self._connected = False
                    self._accept_frames = False
                    self._frame = None
                    self._latest_color = None
                    self._pending.clear()
                    self._fps = 0.0
                    self._fps_meter.reset()
                    self._info = {}
                    self._horizontal_fov_deg = 0.0
                    self._camera_id = ""
                    self._camera_key = ""
                    self._camera_name = ""
                    self._reset_capture_clock_locked()
                    self._lock.notify_all()
            try:
                connection.close()
            except Exception:
                pass
            old_decoder = self._detach_decoder(session)
            if old_decoder is not None:
                old_decoder.close()
            LOGGER.info("phone camera disconnected: %s", address)

    def _tokens_required(self) -> bool:
        return bool(self.token_registry.required)

    def _token_authorized(self, supplied: str) -> bool:
        return bool(self.token_registry.verify_token(str(supplied or "")))

    def _start_rtp_receiver(
        self, session: int, connection: Any, token: str = ""
    ) -> int:
        remote = getattr(connection, "remote_address", None)
        allowed_host = ""
        if isinstance(remote, (tuple, list)) and remote:
            allowed_host = str(remote[0])

        def on_frame(frame: bytes) -> None:
            if not self._running:
                return
            with self._lock:
                if self._active_session != session:
                    return
            self._handle_binary(frame, connection, session)

        try:
            udp = RtpUdpReceiver(
                self.host,
                0,
                payload_type=RTP_PAYLOAD_CAMERA,
                token=str(token or ""),
                on_frame=on_frame,
                allowed_host=allowed_host,
                initial_bitrate_kbps=max(
                    100, int(self._bitrate_mbps * 1000.0)
                ),
                on_frame_lost=lambda _frame_id: self._request_keyframe(),
            )
            udp.start()
        except Exception as exc:
            LOGGER.warning("could not start phone camera RTP receiver: %s", exc)
            return 0
        previous: Optional[RtpUdpReceiver] = None
        with self._rtp_lock:
            previous = self._rtp_receiver
            self._rtp_receiver = udp
            self._rtp_session = session
            self._rtp_port = udp.local_port
        if previous is not None and previous is not udp:
            try:
                previous.close()
            except Exception:
                pass
        return self._rtp_port

    def _close_rtp_receiver(self, session: Optional[int] = None) -> None:
        receiver: Optional[RtpUdpReceiver] = None
        with self._rtp_lock:
            if session is not None and self._rtp_session != session:
                return
            receiver = self._rtp_receiver
            self._rtp_receiver = None
            self._rtp_session = 0
            self._rtp_port = 0
        if receiver is not None:
            try:
                receiver.close()
            except Exception:
                pass

    def _handle_text(self, message: str, connection: Any, session: int = 0) -> None:
        try:
            payload = json.loads(message)
        except (ValueError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        kind = payload.get("type")
        if kind == "ping":
            with self._lock:
                if session and self._active_session != session:
                    return
            self._send_json({"type": "pong", "t": payload.get("t")}, connection)
            return
        if kind in ("camera_hello", "hello"):
            info = dict(payload)
            try:
                fov = float(payload.get("hfov_deg", 0.0) or 0.0)
            except (TypeError, ValueError, OverflowError):
                fov = 0.0
            if not 10.0 <= fov <= 150.0:
                fov = 0.0

            def as_int(key: str) -> int:
                try:
                    return int(payload.get(key, 0) or 0)
                except (TypeError, ValueError, OverflowError):
                    return 0

            requested_width = as_int("width")
            requested_height = as_int("height")
            with self._lock:
                if session and self._active_session != session:
                    return
                self._info = info
                self._horizontal_fov_deg = fov
                self._camera_id = str(payload.get("camera_id", "") or "").strip()
                self._camera_key = camera_key_for_info(info)
                self._camera_name = str(
                    payload.get("camera_name", "")
                    or payload.get("name", "")
                    or "phone camera"
                ).strip()
                self._requested_width = requested_width
                self._requested_height = requested_height
                self._requested_fps = as_int("fps")
            LOGGER.info(
                "phone camera hello: %s %sx%s @ %s fps (%s, hfov %.1f)",
                payload.get("name", "phone"),
                payload.get("width", "?"),
                payload.get("height", "?"),
                payload.get("fps", "?"),
                payload.get("codec", "h264"),
                fov,
            )
            # Pre-create the decoder shortly after hello while the phone is
            # still starting its encoder.  Cancelled immediately if a frame
            # arrives first (the normal first-frame path handles that case).
            if (
                self._running
                and 16 <= requested_width <= 7680
                and 16 <= requested_height <= 4320
            ):
                self._schedule_decoder_precreate(
                    requested_width, requested_height, session
                )
        elif kind == "camera_stats":
            LOGGER.debug("phone camera stats: %s", payload)

    def _handle_binary(
        self, data: bytes, connection: Any, session: int = 0
    ) -> None:
        try:
            _sequence, timestamp, width, height, payload, keyframe = parse_camera_frame(
                data
            )
        except ValueError as exc:
            with self._lock:
                self._last_error = str(exc)
            return
        if not payload:
            return
        arrival = time.monotonic()
        if not self._running:
            # Direct calls from lifecycle tests use the synchronous helper; the
            # live server path below never blocks its WebSocket reader on a
            # cold CUDA initialization.
            decoder = self._ensure_decoder(width, height, session)
            if decoder is None:
                return
            with self._decoder_lock:
                with self._lock:
                    if session and self._active_session != session:
                        return
                    capture_time = self._map_capture_timestamp(timestamp, arrival)
                if self._decoder is not decoder:
                    return
                assert decoder is not None
                self._feed_decoder(decoder, payload, keyframe, capture_time)
            return

        spawn = False
        request_keyframe = False
        generation = 0
        capture_time = None
        with self._decoder_lock:
            cancel_precreate = self._decoder_precreate_cancel
            if cancel_precreate is not None:
                cancel_precreate.set()
                self._decoder_precreate_cancel = None
            with self._lock:
                if session and self._active_session != session:
                    return
                capture_time = self._map_capture_timestamp(timestamp, arrival)
            decoder = self._decoder
            if (
                decoder is not None
                and self._decoder_size == (width, height)
                and not decoder.failed
            ):
                self._feed_decoder(decoder, payload, keyframe, capture_time)
                return
            size = (int(width), int(height))
            if self._decoder_starting_size != size:
                # A previous decoder failed or changed resolution. It is left
                # to the creation thread to close after the new decoder exists.
                self._decoder_starting_size = size
                self._decoder_starting_session = session or self._active_session
                self._decoder_starting_generation += 1
                generation = self._decoder_starting_generation
                self._decoder_warmup_pending = (
                    _CUDA_WARMUP_STARTED and not _CUDA_WARMUP_DONE.is_set()
                )
                self._clear_decoder_pending_locked()
                self._last_predecode_keyframe_request = 0.0
                spawn = True
            else:
                generation = self._decoder_starting_generation
            request_keyframe = not self._buffer_decoder_frame_locked(
                payload, keyframe, capture_time
            )
            if self._decoder_warmup_pending:
                # While the driver's cold CUDA initialization runs, keep any
                # contiguous keyframe-anchored frames but do not spam keyframe
                # requests; one request is sent when initialization finishes
                # if no usable frames are buffered.
                request_keyframe = False
        if spawn:
            try:
                threading.Thread(
                    target=self._create_decoder_async,
                    args=(size[0], size[1], generation),
                    name="openvrcardboard-camera-decoder-init",
                    daemon=True,
                ).start()
            except Exception as exc:
                with self._decoder_lock:
                    self._abort_decoder_start_locked(generation, size)
                with self._lock:
                    self._last_error = f"could not start camera decoder: {exc}"
                LOGGER.warning(
                    "could not start phone camera decoder thread: %s", exc
                )
        if request_keyframe:
            # Non-keyframes cannot start a stream; ask for an IDR while the
            # creation thread finishes (the phone also sends periodic IDRs).
            self._request_predecode_keyframe()

    def _reset_capture_clock_locked(self) -> None:
        self._capture_clock_offset = None
        self._capture_clock_candidates.clear()
        self._last_capture_pts = None
        self._last_capture_arrival = 0.0
        self._last_mapped_capture = 0.0
        self._timestamp_source = "arrival"

    def _map_capture_timestamp(
        self, timestamp: float, arrival: float
    ) -> Optional[float]:
        """Convert a phone capture PTS to desktop monotonic time.

        Returns ``None`` when the packet timestamp is unusable so the caller
        can fall back to the arrival time.  The rolling minimum mirrors the
        IMU clock sync: a delayed packet only overestimates the offset, so the
        minimum over a short window is the best estimate of clock skew plus
        baseline transport latency.  The resulting timestamps follow the
        camera's real cadence instead of socket scheduling jitter.
        """
        if not math.isfinite(timestamp) or timestamp <= 0.0:
            return None
        if not math.isfinite(arrival):
            return None
        candidate = arrival - timestamp
        if not math.isfinite(candidate):
            return None
        with self._lock:
            offset = self._capture_clock_offset
            last_pts = self._last_capture_pts
            if offset is None or last_pts is None:
                reset = True
            else:
                pts_delta = timestamp - last_pts
                arrival_delta = arrival - self._last_capture_arrival
                reset = (
                    pts_delta <= 0.0
                    or pts_delta > 2.0
                    or abs(arrival_delta - pts_delta) > 1.0
                    or abs(candidate - offset) > 2.0
                )
            if reset:
                effective_offset = candidate
                self._capture_clock_candidates = deque(
                    [candidate], maxlen=256
                )
            else:
                candidates = self._capture_clock_candidates
                candidates.append(candidate)
                effective_offset = min(candidates)
            self._capture_clock_offset = effective_offset
            mapped = timestamp + effective_offset
            if (
                not math.isfinite(mapped)
                or mapped > arrival + 0.02
                or arrival - mapped > 0.5
            ):
                self._reset_capture_clock_locked()
                return None
            if (
                self._last_mapped_capture > 0.0
                and mapped <= self._last_mapped_capture
            ):
                # Keep timestamps strictly increasing even when arrival did
                # not advance (or regressed) relative to the last mapped
                # frame; clamping to arrival alone could return the previous
                # timestamp unchanged.
                bumped = self._last_mapped_capture + 0.0001
                if arrival > self._last_mapped_capture:
                    mapped = min(arrival, bumped)
                else:
                    mapped = bumped
            self._last_capture_pts = timestamp
            self._last_capture_arrival = arrival
            self._last_mapped_capture = mapped
            return mapped

    @staticmethod
    def _feed_decoder(
        decoder: Any,
        payload: bytes,
        keyframe: bool,
        capture_time: Optional[float] = None,
    ) -> None:
        if capture_time is not None and getattr(
            decoder, "supports_capture_timestamps", False
        ):
            decoder.feed(payload, keyframe, capture_time)
        else:
            decoder.feed(payload, keyframe)

    def _buffer_decoder_frame_locked(
        self,
        payload: bytes,
        keyframe: bool,
        capture_time: Optional[float] = None,
    ) -> bool:
        """Queue a frame received before the decoder finished initializing."""
        if self._decoder_pending_waiting:
            if not keyframe:
                self._predecode_dropped += 1
                return False
            self._clear_decoder_pending_locked()
            self._decoder_pending_waiting = False
        if len(self._decoder_pending) >= _CUDA_QUEUE_DEPTH:
            self._predecode_dropped += len(self._decoder_pending)
            self._clear_decoder_pending_locked()
            if keyframe:
                self._decoder_pending.append((payload, True))
                self._decoder_pending_capture_times.append(capture_time)
                self._decoder_pending_waiting = False
                return True
            self._decoder_pending_waiting = True
            self._predecode_dropped += 1
            return False
        self._decoder_pending.append((payload, bool(keyframe)))
        self._decoder_pending_capture_times.append(capture_time)
        return True

    def _clear_decoder_pending_locked(self) -> None:
        self._decoder_pending.clear()
        self._decoder_pending_capture_times.clear()
        self._decoder_pending_waiting = True

    def _request_predecode_keyframe(self) -> None:
        now = time.monotonic()
        with self._decoder_lock:
            if (
                now - self._last_predecode_keyframe_request
                < _KEYFRAME_REQUEST_INTERVAL_S
            ):
                return
            self._last_predecode_keyframe_request = now
        self._request_keyframe()

    def _schedule_decoder_precreate(
        self, width: int, height: int, session: int
    ) -> None:
        """Warm up a decoder after hello if the phone pauses before streaming."""
        cancel = threading.Event()
        with self._decoder_lock:
            previous = self._decoder_precreate_cancel
            if previous is not None:
                previous.set()
            self._decoder_precreate_cancel = cancel

        def run() -> None:
            if cancel.wait(0.1):
                return
            size = (int(width), int(height))
            with self._decoder_lock:
                if cancel.is_set() or not self._running:
                    return
                with self._lock:
                    if session and self._active_session != session:
                        return
                decoder = self._decoder
                if self._decoder_starting_size == size:
                    return
                if (
                    decoder is not None
                    and self._decoder_size == size
                    and not getattr(decoder, "failed", False)
                ):
                    return
                self._decoder_precreate_cancel = None
                self._decoder_starting_size = size
                self._decoder_starting_session = session or self._active_session
                self._decoder_starting_generation += 1
                generation = self._decoder_starting_generation
                self._decoder_warmup_pending = (
                    _CUDA_WARMUP_STARTED and not _CUDA_WARMUP_DONE.is_set()
                )
                self._clear_decoder_pending_locked()
                self._last_predecode_keyframe_request = 0.0
            self._create_decoder_async(
                size[0], size[1], generation, request_keyframe=False
            )

        try:
            threading.Thread(
                target=run,
                name="openvrcardboard-camera-decoder-precreate",
                daemon=True,
            ).start()
        except Exception:
            with self._decoder_lock:
                if self._decoder_precreate_cancel is cancel:
                    self._decoder_precreate_cancel = None
            LOGGER.warning(
                "could not start phone camera decoder precreate thread",
                exc_info=True,
            )

    def _abort_decoder_start_locked(
        self, generation: int, size: tuple[int, int]
    ) -> None:
        """Reset a pending decoder start after its worker could not launch."""
        if (
            self._decoder_starting_generation == generation
            and self._decoder_starting_size == size
        ):
            self._decoder_starting_size = None
            self._decoder_starting_session = 0
            self._decoder_warmup_pending = False
            self._predecode_dropped += len(self._decoder_pending)
            self._clear_decoder_pending_locked()

    def _create_decoder_async(
        self,
        width: int,
        height: int,
        generation: int,
        request_keyframe: bool = True,
    ) -> None:
        size = (int(width), int(height))
        wait_for_warmup = False
        with self._decoder_lock:
            if self._decoder_starting_generation != generation:
                return
            wait_for_warmup = self._decoder_warmup_pending
        if wait_for_warmup:
            _wait_cuda_warmup()
            with self._decoder_lock:
                if (
                    self._decoder_starting_generation != generation
                    or self._decoder_starting_size != size
                ):
                    return
                self._decoder_warmup_pending = False
                self._last_predecode_keyframe_request = 0.0
                need_pre_keyframe = not self._decoder_pending
            if request_keyframe and need_pre_keyframe:
                # Ask for an IDR as soon as the GPU is ready; the request and
                # decoder creation overlap so the first decoded frame is prompt.
                self._request_predecode_keyframe()
        fresh: Optional[Any] = None
        error: Optional[BaseException] = None
        try:
            with self._decoder_lock:
                current = self._decoder
                if (
                    current is not None
                    and getattr(current, "failed", False)
                    and getattr(current, "backend", "") == "cuda"
                ):
                    # Do not retry a GPU decoder that failed mid-stream; the
                    # CPU ffmpeg fallback is always available.
                    self._cuda_failed = True
            fresh = self._create_decoder(size[0], size[1])
        except BaseException as exc:  # failure reported to the UI/status
            error = exc
        stale: Optional[Any] = None
        need_keyframe = False
        if fresh is None:
            with self._decoder_lock:
                self._abort_decoder_start_locked(generation, size)
            with self._lock:
                self._last_error = str(error or "could not create camera decoder")
            LOGGER.warning("phone camera decoder creation failed: %s", error)
            return
        try:
            with self._decoder_lock:
                with self._lock:
                    active = bool(self._active_session) and self._running
                    current_session = self._active_session
                if (
                    not active
                    or self._decoder_starting_generation != generation
                    or self._decoder_starting_size != size
                    or self._decoder_starting_session != current_session
                ):
                    stale = fresh
                    if self._decoder_starting_generation == generation:
                        self._decoder_starting_size = None
                        self._decoder_starting_session = 0
                        self._decoder_warmup_pending = False
                        self._predecode_dropped += len(self._decoder_pending)
                        self._clear_decoder_pending_locked()
                else:
                    stale = self._decoder
                    self._decoder = fresh
                    self._decoder_size = size
                    self._decoder_session = current_session
                    self._decoder_starting_size = None
                    self._decoder_starting_session = 0
                    self._decoder_warmup_pending = False
                    pending = list(self._decoder_pending)
                    pending_times = list(self._decoder_pending_capture_times)
                    self._clear_decoder_pending_locked()
                    if len(pending_times) < len(pending):
                        pending_times.extend(
                            [None] * (len(pending) - len(pending_times))
                        )
                    need_keyframe = not pending or not pending[0][1]
                    if need_keyframe:
                        if pending:
                            # A non-keyframe can never start a clean reference
                            # chain; discard it and wait for the requested IDR.
                            self._predecode_dropped += len(pending)
                            pending = []
                            pending_times = []
                        try:
                            fresh._waiting_keyframe = True
                        except Exception:
                            reset_stream = getattr(fresh, "reset_stream", None)
                            if callable(reset_stream):
                                try:
                                    reset_stream()
                                except Exception:
                                    LOGGER.debug(
                                        "could not arm fresh decoder for keyframe",
                                        exc_info=True,
                                    )
                    for (frame_payload, frame_keyframe), capture_time in zip(
                        pending, pending_times
                    ):
                        self._feed_decoder(
                            fresh, frame_payload, frame_keyframe, capture_time
                        )
        finally:
            if stale is not None:
                try:
                    stale.close()
                except Exception:
                    LOGGER.debug("failed to close replaced decoder", exc_info=True)
        if (
            request_keyframe
            and need_keyframe
            and self._running
            and self._connected
        ):
            self._request_keyframe()

    def _cuda_decoder_dimensions(
        self, width: int, height: int
    ) -> tuple[int, int, int, int]:
        detection_width = self._cuda_detection_width
        if detection_width <= 0 or width <= detection_width:
            det_width = 0
            det_height = 0
        else:
            det_width = detection_width
            det_height = max(1, int(round(height * (det_width / float(width)))))
        max_width = self._cuda_inference_width
        max_height = self._cuda_inference_height
        scale = 1.0
        if max_width > 0:
            scale = min(scale, float(max_width) / float(width))
        if max_height > 0:
            scale = min(scale, float(max_height) / float(height))
        if scale < 1.0:
            inf_width = max(2, int(round(width * scale)))
            inf_height = max(2, int(round(height * scale)))
        else:
            # Full-size RGB would duplicate the BGR plane for no benefit; the
            # CPU conversion fallback handles the rare full-size inference
            # configuration without extra pinned memory.
            inf_width = 0
            inf_height = 0
        return det_width, det_height, inf_width, inf_height

    def set_artifact_rates(self, color_fps: float, inference_fps: float) -> None:
        """Update CUDA output-plane cadences for the current and future decoders."""
        with self._decoder_lock:
            self._cuda_color_fps = float(color_fps)
            self._cuda_inference_fps = float(inference_fps)
            decoder = self._decoder
            setter = getattr(decoder, "set_artifact_rates", None)
            if callable(setter):
                try:
                    setter(self._cuda_color_fps, self._cuda_inference_fps)
                except Exception:
                    LOGGER.debug("could not update CUDA artifact rates", exc_info=True)

    def _create_decoder(
        self, width: int, height: int
    ) -> Any:
        # Respect decoder replacement in tests and user plugin hooks: only
        # take the CUDA path while the module's stock ffmpeg class is active.
        if (
            not self._cuda_failed
            and _H264Decoder is _DEFAULT_H264_DECODER
            and cuda_extension_status()[0]
        ):
            det_width, det_height, inf_width, inf_height = (
                self._cuda_decoder_dimensions(width, height)
            )
            try:
                return _CudaH264Decoder(
                    width,
                    height,
                    self._publish,
                    on_error=self._decoder_error,
                    on_keyframe_request=self._request_keyframe,
                    on_frame_timestamped=self._publish_capture,
                    pipeline_decode=False,
                    detection_width=det_width,
                    detection_height=det_height,
                    inference_width=inf_width,
                    inference_height=inf_height,
                    color_fps=self._cuda_color_fps,
                    inference_fps=self._cuda_inference_fps,
                    marker_size=self._cuda_marker_size,
                    horizontal_fov_deg=(
                        self.horizontal_fov() or self._cuda_horizontal_fov_deg
                    ),
                    copy_gray=self._cuda_copy_gray,
                )
            except Exception as exc:
                self._cuda_failed = True
                LOGGER.warning(
                    "CUDA phone camera decoder unavailable (%s); falling back to ffmpeg",
                    exc,
                )
        fallback_kwargs: dict[str, Any] = {}
        if getattr(_H264Decoder, "supports_capture_timestamps", False):
            fallback_kwargs["on_frame_timestamped"] = self._publish_capture
        return _H264Decoder(
            width,
            height,
            self._publish,
            on_error=self._decoder_error,
            on_keyframe_request=self._request_keyframe,
            **fallback_kwargs,
        )

    def _ensure_decoder(
        self, width: int, height: int, session: int = 0
    ) -> Optional[Any]:
        stale: Optional[Any] = None
        decoder: Optional[Any] = None
        error: Optional[PhoneCameraError] = None
        with self._decoder_lock:
            with self._lock:
                if session and self._active_session != session:
                    return None
            current = self._decoder
            if (
                current is not None
                and self._decoder_size == (width, height)
                and not current.failed
            ):
                self._decoder_session = session
                return current
            if current is not None:
                if getattr(current, "backend", "") == "cuda":
                    # Do not retry a GPU decoder that failed mid-stream; the
                    # CPU ffmpeg fallback is always available.
                    self._cuda_failed = True
                stale = current
                self._decoder = None
                self._decoder_size = (0, 0)
                self._decoder_session = 0
            try:
                decoder = self._create_decoder(width, height)
            except PhoneCameraError as exc:
                error = exc
            else:
                self._decoder = decoder
                self._decoder_size = (width, height)
                self._decoder_session = session
        if stale is not None:
            stale.close()
        if error is not None:
            with self._lock:
                self._last_error = str(error)
            return None
        return decoder

    def _detach_decoder(self, session: int) -> Optional[Any]:
        with self._decoder_lock:
            if self._decoder_starting_session == session:
                self._decoder_starting_size = None
                self._decoder_starting_session = 0
                self._decoder_starting_generation += 1
                self._decoder_warmup_pending = False
                self._predecode_dropped += len(self._decoder_pending)
                self._clear_decoder_pending_locked()
            if self._decoder_session != session:
                return None
            decoder = self._decoder
            self._decoder = None
            self._decoder_size = (0, 0)
            self._decoder_session = 0
            return decoder

    def _close_decoder(self) -> None:
        with self._decoder_lock:
            decoder = self._decoder
            self._decoder = None
            self._decoder_size = (0, 0)
            self._decoder_session = 0
            self._decoder_starting_size = None
            self._decoder_starting_session = 0
            self._decoder_starting_generation += 1
            self._decoder_warmup_pending = False
            self._clear_decoder_pending_locked()
        if decoder is not None:
            decoder.close()

    def _decoder_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message
        LOGGER.warning("phone camera decoder: %s", message)
        # This callback runs on a decoder thread, so it must not close the
        # decoder: close() joins those threads and would wait on itself.
        # The decoder marks itself failed; the connection thread replaces it
        # when the next frame arrives.
        self._request_keyframe()

    def _request_keyframe(self) -> None:
        # Several paths (predecode buffering, an existing decoder's overflow
        # retry and a fresh decoder waiting for its first IDR) can notice the
        # same stall at once.  Debounce them centrally so the phone receives
        # one keyframe request instead of a burst.
        now = time.monotonic()
        with self._keyframe_lock:
            if now - self._last_keyframe_request < _KEYFRAME_REQUEST_INTERVAL_S:
                return
            self._last_keyframe_request = now
        self._send_current_json({"type": "camera_request_keyframe"})

    def _send_current_json(self, payload: dict) -> None:
        with self._client_lock:
            connection = self._connection
        if connection is not None:
            self._send_json(payload, connection)

    def _send_json(self, payload: dict, connection: Any) -> None:
        try:
            with self._send_lock:
                connection.send(json.dumps(payload, separators=(",", ":")))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Frame publication
    # ------------------------------------------------------------------
    def _publish_capture(
        self,
        image: Optional[np.ndarray],
        elapsed_ms: float,
        artifacts: Optional[Any],
        capture_time: Optional[float],
    ) -> None:
        self._publish(image, elapsed_ms, artifacts, capture_time=capture_time)

    def _publish(
        self,
        image: Optional[np.ndarray],
        elapsed_ms: float,
        artifacts: Optional[Any] = None,
        capture_time: Optional[float] = None,
    ) -> None:
        now = time.monotonic()
        gray = getattr(artifacts, "gray", None)
        detection_gray = getattr(artifacts, "detection_gray", None)
        inference_rgb = getattr(artifacts, "inference_rgb", None)
        marker_ids = getattr(artifacts, "marker_ids", None)
        marker_corners = getattr(artifacts, "marker_corners", None)
        marker_scale = getattr(artifacts, "marker_scale", None)
        brightness = float(getattr(artifacts, "brightness", -1.0)) if artifacts is not None else -1.0
        with self._lock:
            # A decoder thread can finish a frame after the phone disconnected
            # or while another connection is taking over the receiver. Never
            # let that stale callback republish a frame or advance counters.
            if (
                not self._running
                or not self._connected
                or not self._accept_frames
            ):
                return
            self._frames += 1
            self._sequence = (self._sequence + 1) & 0xFFFFFFFF
            self._frame_ms = (
                0.9 * self._frame_ms + 0.1 * float(elapsed_ms)
                if self._frame_ms
                else float(elapsed_ms)
            )
            self._fps = self._fps_meter.update(now)
            if image is not None:
                height, width = image.shape[:2]
            elif gray is not None:
                height, width = gray.shape[:2]
            elif (
                int(getattr(artifacts, "width", 0) or 0) > 0
                and int(getattr(artifacts, "height", 0) or 0) > 0
            ):
                width = int(getattr(artifacts, "width"))
                height = int(getattr(artifacts, "height"))
            else:
                height, width = self._cuda_inference_height, self._cuda_inference_width
            frame_timestamp = now
            if (
                capture_time is not None
                and math.isfinite(capture_time)
                and capture_time > 0.0
                and capture_time <= now + 0.05
                and now - capture_time <= 0.5
            ):
                frame_timestamp = float(capture_time)
                self._timestamp_source = "phone_pts"
            else:
                self._timestamp_source = "arrival"
            frame = CameraFrame(
                image=image,
                timestamp=frame_timestamp,
                sequence=self._sequence,
                width=int(width),
                height=int(height),
                source="phone",
                gray=gray,
                detection_gray=detection_gray,
                inference_rgb=inference_rgb,
                brightness=brightness,
                marker_ids=marker_ids,
                marker_corners=marker_corners,
                marker_scale=marker_scale,
            )
            self._frame = frame
            if image is not None:
                self._latest_color = frame
            self._pending.append((self._sequence, frame))
            while len(self._pending) > _PENDING_FRAME_LIMIT:
                self._pending.popleft()
            self._last_error = ""
            self._lock.notify_all()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    def active(self, timeout: Optional[float] = None) -> bool:
        with self._lock:
            if self._frame is None or not self._connected:
                return False
            limit = (
                max(0.05, float(timeout))
                if timeout is not None
                else max(0.05, float(getattr(self.config, "camera_timeout_s", 0.5)))
            )
            return time.monotonic() - self._frame.timestamp <= limit

    def latest(self) -> Optional[CameraFrame]:
        with self._lock:
            return self._frame

    def latest_copy(self) -> Optional[CameraFrame]:
        with self._lock:
            frame = self._frame
            if frame is None or frame.image is None:
                frame = self._latest_color
        if frame is None:
            return None
        return frame.copy()

    def frame_if_active(self, timeout: Optional[float] = None) -> Optional[CameraFrame]:
        with self._lock:
            frame = self._frame
            if frame is None or not self._connected:
                return None
            limit = (
                max(0.05, float(timeout))
                if timeout is not None
                else max(0.05, float(getattr(self.config, "camera_timeout_s", 0.5)))
            )
            if time.monotonic() - frame.timestamp > limit:
                return None
            return frame

    def wait_frame(
        self, after_sequence: int, timeout: float = 0.005
    ) -> Optional[CameraFrame]:
        """Return the next decoded frame after ``after_sequence``.

        The condition wakes immediately when a frame is published and a small
        FIFO preserves frames that arrive in bursts (for example several
        MediaCodec outputs or network packets delivered back to back). When
        the consumer falls behind, the oldest pending frames are discarded so
        tracking stays on the newest image instead of building latency.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        sequence = int(after_sequence)
        with self._lock:
            while True:
                pending = self._pending
                while pending and pending[0][0] <= sequence:
                    pending.popleft()
                if pending:
                    return pending.popleft()[1]
                if not self._connected:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._lock.wait(remaining)

    def stats(self) -> CameraStats:
        with self._decoder_lock:
            predecode_dropped = int(self._predecode_dropped)
        with self._lock:
            decoder = self._decoder
            dropped = int(decoder.dropped) if decoder is not None else 0
            dropped += predecode_dropped
            width = self._frame.width if self._frame is not None else 0
            height = self._frame.height if self._frame is not None else 0
            return CameraStats(
                running=self._running,
                opened=self._connected and self._frame is not None,
                fps=self._fps,
                frame_ms=self._frame_ms,
                width=width,
                height=height,
                frames=self._frames,
                read_errors=0,
                last_error=self._last_error,
                device=(
                    f"phone camera {self._address}".strip()
                    if self._connected
                    else "phone camera (waiting)"
                ),
                fourcc="H264",
                requested_width=self._requested_width,
                requested_height=self._requested_height,
                requested_fps=self._requested_fps,
                mode_ok=True,
                backend="phone",
                timestamp_source=self._timestamp_source,
                source="phone",
                phone_connected=self._connected,
                phone_active=self._frame is not None,
                dropped_frames=dropped,
            )

    def status(self) -> dict:
        with self._decoder_lock:
            predecode_dropped = int(self._predecode_dropped)
        with self._lock:
            decoder = self._decoder
            connected = self._connected
            address = self._address
            width = self._frame.width if self._frame is not None else 0
            height = self._frame.height if self._frame is not None else 0
            return {
                "enabled": bool(getattr(self.config, "camera_enabled", True)),
                "running": self._running,
                "connected": connected,
                "address": address,
                "camera_id": self._camera_id,
                "camera_key": self._camera_key,
                "camera_name": self._camera_name,
                "port": self._local_port,
                "width": width,
                "height": height,
                "fps": self._fps,
                "frames": self._frames,
                "dropped": (
                    (int(decoder.dropped) if decoder is not None else 0)
                    + predecode_dropped
                ),
                "decoder_frames": int(decoder.frames) if decoder is not None else 0,
                "decoder": (
                    str(getattr(decoder, "backend", "ffmpeg"))
                    if decoder is not None
                    else ""
                ),
                "cuda": bool(
                    decoder is not None
                    and getattr(decoder, "backend", "") == "cuda"
                ),
                "artifact_rates": [
                    float(self._cuda_color_fps),
                    float(self._cuda_inference_fps),
                ],
                "brightness": (
                    float(self._frame.brightness)
                    if self._frame is not None
                    else -1.0
                ),
                "error": self._last_error,
                "info": dict(self._info),
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _close_client(self) -> None:
        with self._client_lock:
            connection = self._connection
            self._connection = None
        if connection is not None:
            try:
                connection.close(1001, "stopping")
            except Exception:
                pass
