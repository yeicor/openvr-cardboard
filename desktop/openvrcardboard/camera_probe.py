"""Enumerate the capture modes a camera actually advertises.

The settings dialog shows a drop-down of valid modes instead of making users
guess which width/height/FPS combinations their webcam supports.  On Linux the
modes are read directly with read-only V4L2 ioctls (format, frame-size and
frame-interval enumeration); no streaming is started, so probing never
interrupts an active capture.  Other platforms, synthetic cameras and failed
probes fall back to the shared canonical mode ladder.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Optional

from .camera_modes import DEFAULT_CAMERA_MODES, CameraMode

_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
_V4L2_FRMSIZE_TYPE_DISCRETE = 1
_V4L2_FRMSIZE_TYPE_STEPWISE = 2
_V4L2_FRMIVAL_TYPE_DISCRETE = 1
_V4L2_FRMIVAL_TYPE_STEPWISE = 2

# Common resolutions offered when a driver reports a continuous/stepwise size
# range instead of a discrete list.
_STANDARD_SIZES = (
    (3840, 2160),
    (2560, 1440),
    (1920, 1080),
    (1600, 900),
    (1280, 720),
    (1024, 576),
    (960, 540),
    (848, 480),
    (800, 600),
    (640, 480),
    (640, 360),
    (424, 240),
    (352, 288),
    (320, 240),
    (320, 180),
)
_COMMON_FPS = (240, 120, 90, 60, 50, 30, 25, 24, 20, 15, 10, 5)


class _V4L2FormatDesc(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("description", ctypes.c_uint8 * 32),
        ("pixelformat", ctypes.c_uint32),
        ("mbus_code", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class _V4L2SizeDiscrete(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
    ]


class _V4L2SizeStepwise(ctypes.Structure):
    _fields_ = [
        ("min_width", ctypes.c_uint32),
        ("max_width", ctypes.c_uint32),
        ("step_width", ctypes.c_uint32),
        ("min_height", ctypes.c_uint32),
        ("max_height", ctypes.c_uint32),
        ("step_height", ctypes.c_uint32),
    ]


class _V4L2SizeUnion(ctypes.Union):
    _fields_ = [
        ("discrete", _V4L2SizeDiscrete),
        ("stepwise", _V4L2SizeStepwise),
        ("raw", ctypes.c_uint32 * 6),
    ]


class _V4L2FrameSizeEnum(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("pixel_format", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("u", _V4L2SizeUnion),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _V4L2Fract(ctypes.Structure):
    _fields_ = [
        ("numerator", ctypes.c_uint32),
        ("denominator", ctypes.c_uint32),
    ]


class _V4L2IntervalStepwise(ctypes.Structure):
    _fields_ = [
        ("min", _V4L2Fract),
        ("max", _V4L2Fract),
        ("step", _V4L2Fract),
    ]


class _V4L2IntervalUnion(ctypes.Union):
    _fields_ = [
        ("discrete", _V4L2Fract),
        ("stepwise", _V4L2IntervalStepwise),
        ("raw", ctypes.c_uint32 * 6),
    ]


class _V4L2FrameIntervalEnum(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("pixel_format", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("u", _V4L2IntervalUnion),
        ("reserved", ctypes.c_uint32 * 2),
    ]


def _iowr(number: int, size: int) -> int:
    return (3 << 30) | (int(size) << 16) | (ord("V") << 8) | int(number)


_VIDIOC_ENUM_FMT = _iowr(2, ctypes.sizeof(_V4L2FormatDesc))
_VIDIOC_ENUM_FRAMESIZES = _iowr(74, ctypes.sizeof(_V4L2FrameSizeEnum))
_VIDIOC_ENUM_FRAMEINTERVALS = _iowr(75, ctypes.sizeof(_V4L2FrameIntervalEnum))

_LIBC = None
_CACHE: dict[tuple[int, str, str], tuple[CameraMode, ...]] = {}
_CACHE_LOCK = threading.Lock()


def clear_probe_cache() -> None:
    """Forget cached probe results (used by tests and hot-plug refresh)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _load_libc():
    global _LIBC
    if _LIBC is not None:
        return _LIBC
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.ioctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p]
        libc.ioctl.restype = ctypes.c_int
    except Exception:  # pragma: no cover - exotic platforms without libc
        return None
    _LIBC = libc
    return libc


def _open_v4l2_device(index: int) -> Optional[int]:
    path = f"/dev/video{int(index)}"
    for flags in (os.O_RDONLY | os.O_NONBLOCK, os.O_RDWR | os.O_NONBLOCK):
        try:
            return os.open(path, flags)
        except OSError:
            continue
    return None


def _fourcc_code(text: str) -> int:
    value = str(text or "").strip().upper()
    if len(value) != 4:
        return 0
    code = 0
    for index, char in enumerate(value):
        code |= (ord(char) & 0xFF) << (8 * index)
    return code


def _fps_from_fraction(fraction) -> int:
    numerator = int(fraction.numerator)
    denominator = int(fraction.denominator)
    if numerator <= 0 or denominator <= 0:
        return 0
    return max(1, int(round(denominator / float(numerator))))


def _ioctl(libc, fd: int, request: int, structure) -> bool:
    return libc.ioctl(fd, request, ctypes.byref(structure)) == 0


def _enum_formats(fd: int, libc) -> list[int]:
    formats: list[int] = []
    for index in range(64):
        description = _V4L2FormatDesc()
        description.index = index
        description.type = _V4L2_BUF_TYPE_VIDEO_CAPTURE
        if not _ioctl(libc, fd, _VIDIOC_ENUM_FMT, description):
            break
        formats.append(int(description.pixelformat))
    return formats


def _stepwise_sizes(stepwise) -> list[tuple[int, int]]:
    min_width = int(stepwise.min_width)
    max_width = int(stepwise.max_width)
    min_height = int(stepwise.min_height)
    max_height = int(stepwise.max_height)
    step_width = max(1, int(stepwise.step_width))
    step_height = max(1, int(stepwise.step_height))
    if min_width <= 0 or min_height <= 0 or max_width < min_width or max_height < min_height:
        return []
    candidates = {(min_width, min_height), (max_width, max_height)}
    for width, height in _STANDARD_SIZES:
        if not (min_width <= width <= max_width and min_height <= height <= max_height):
            continue
        if (width - min_width) % step_width:
            continue
        if (height - min_height) % step_height:
            continue
        candidates.add((width, height))
    return sorted(candidates)


def _enum_sizes(fd: int, libc, pixel_format: int) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    for index in range(256):
        frame_size = _V4L2FrameSizeEnum()
        frame_size.index = index
        frame_size.pixel_format = pixel_format
        if not _ioctl(libc, fd, _VIDIOC_ENUM_FRAMESIZES, frame_size):
            break
        if frame_size.type == _V4L2_FRMSIZE_TYPE_DISCRETE:
            width = int(frame_size.discrete.width)
            height = int(frame_size.discrete.height)
            if width > 0 and height > 0:
                sizes.append((width, height))
        elif frame_size.type == _V4L2_FRMSIZE_TYPE_STEPWISE:
            sizes.extend(_stepwise_sizes(frame_size.stepwise))
    return sizes


def _enum_intervals(
    fd: int, libc, pixel_format: int, width: int, height: int
) -> list[int]:
    values: list[int] = []
    for index in range(128):
        interval = _V4L2FrameIntervalEnum()
        interval.index = index
        interval.pixel_format = pixel_format
        interval.width = width
        interval.height = height
        if not _ioctl(libc, fd, _VIDIOC_ENUM_FRAMEINTERVALS, interval):
            break
        if interval.type == _V4L2_FRMIVAL_TYPE_DISCRETE:
            fps = _fps_from_fraction(interval.discrete)
            if fps > 0:
                values.append(fps)
        elif interval.type == _V4L2_FRMIVAL_TYPE_STEPWISE:
            stepwise = interval.stepwise
            min_interval = _fps_from_fraction(stepwise.min)
            max_interval = _fps_from_fraction(stepwise.max)
            for fps in (min_interval, max_interval):
                if fps > 0:
                    values.append(fps)
            # Some UVC drivers report a wide stepwise range instead of the
            # usual discrete frame rates; include common rates inside it.
            if min_interval > 0 and max_interval > 0:
                low, high = sorted((min_interval, max_interval))
                for fps in _COMMON_FPS:
                    if low <= fps <= high:
                        values.append(fps)
    return values


def canonicalize_camera_modes(modes) -> list[CameraMode]:
    """Return unique positive modes ordered resolution and FPS descending."""
    unique: set[CameraMode] = set()
    for mode in modes:
        width = int(getattr(mode, "width", 0) or 0)
        height = int(getattr(mode, "height", 0) or 0)
        fps = int(getattr(mode, "fps", 0) or 0)
        if width <= 0 or height <= 0 or fps <= 0:
            continue
        unique.add(CameraMode(width, height, fps))
    return sorted(
        unique,
        key=lambda mode: (
            -(mode.width * mode.height),
            -mode.width,
            -mode.height,
            -mode.fps,
        ),
    )


def probe_v4l2_modes(index: int, fourcc: str = "") -> list[CameraMode]:
    """Enumerate V4L2 capture modes for ``/dev/video<index>`` without streaming."""
    if not sys.platform.startswith("linux"):
        return []
    fd = _open_v4l2_device(index)
    if fd is None:
        return []
    try:
        libc = _load_libc()
        if libc is None:
            return []
        formats = _enum_formats(fd, libc)
        if not formats:
            return []
        wanted = _fourcc_code(fourcc)
        selected = [code for code in formats if code == wanted] if wanted in formats else formats
        modes: list[CameraMode] = []
        for pixel_format in selected:
            for width, height in _enum_sizes(fd, libc, pixel_format):
                for fps in _enum_intervals(fd, libc, pixel_format, width, height):
                    modes.append(CameraMode(width, height, fps))
        return canonicalize_camera_modes(modes)
    except Exception:
        return []
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def probe_camera_modes(
    config=None,
    *,
    source: Optional[str] = None,
    index: Optional[int] = None,
    backend: Optional[str] = None,
    fourcc: Optional[str] = None,
    use_cache: bool = True,
) -> list[CameraMode]:
    """Return valid capture modes for a camera configuration.

    ``config`` may be a :class:`~openvrcardboard.config.CameraConfig` or any
    object with ``source``/``index``/``backend``/``fourcc`` attributes.
    """
    if config is not None:
        if source is None:
            source = getattr(config, "source", "webcam")
        if index is None:
            index = getattr(config, "index", 0)
        if backend is None:
            backend = getattr(config, "backend", "auto")
        if fourcc is None:
            fourcc = getattr(config, "fourcc", "")
    source_name = str(source or "webcam").lower()
    if source_name == "synthetic":
        return list(DEFAULT_CAMERA_MODES)
    backend_name = str(backend or "auto").lower()
    if not (sys.platform.startswith("linux") and backend_name in ("auto", "v4l2", "any")):
        return list(DEFAULT_CAMERA_MODES)
    device_index = max(0, int(index or 0))
    fourcc_text = str(fourcc or "").strip().upper()
    key = (device_index, fourcc_text, backend_name)
    if use_cache:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
        if cached is not None:
            return list(cached)
    modes = canonicalize_camera_modes(probe_v4l2_modes(device_index, fourcc_text))
    if not modes:
        return list(DEFAULT_CAMERA_MODES)
    with _CACHE_LOCK:
        _CACHE[key] = tuple(modes)
    return modes


def format_camera_mode(mode: CameraMode) -> str:
    return f"{int(mode.width)} × {int(mode.height)} @ {int(mode.fps)} fps"


__all__ = [
    "canonicalize_camera_modes",
    "clear_probe_cache",
    "format_camera_mode",
    "probe_camera_modes",
    "probe_v4l2_modes",
]
