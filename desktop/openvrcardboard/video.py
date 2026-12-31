"""Phone video capture, JPEG encoding and WebSocket streaming.

The desktop renders a mono or stereo frame, JPEG-encodes it and streams binary
frames to the Android app. Capture can come from the desktop (mss), a camera
(OpenCV) or a built-in animated test pattern, which is useful before SteamVR is
running.

``PhoneConfig.width`` / ``height`` are **per-eye** dimensions for stereo
layouts; the encoded frame is twice as wide (side-by-side) or twice as tall
(top-bottom). For mono they are the full frame dimensions.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import io
import json
import logging
import mmap
import os
import shutil
import stat
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import PhoneConfig
from .protocol import VideoLayout

LOGGER = logging.getLogger(__name__)

_CV2 = None
_CUDA_RENDERER = None
_CUDA_RENDER_CHECKED = False
_CUDA_RENDER_FAILED = False


def _cv2_encoder():
    """Return OpenCV when available (much faster JPEG encoding than Pillow)."""
    global _CV2
    if _CV2 is None:
        try:
            import cv2 as _module
        except ImportError:
            _CV2 = False
        else:
            _CV2 = _module
    return _CV2 or None


def _cuda_i420_renderer():
    """Return the optional CUDA compositor callable, or ``None``."""
    global _CUDA_RENDERER, _CUDA_RENDER_CHECKED, _CUDA_RENDER_FAILED
    if _CUDA_RENDER_FAILED:
        return None
    if not _CUDA_RENDER_CHECKED:
        _CUDA_RENDER_CHECKED = True
        try:
            from .gpu import cuda_extension_status

            available, _reason = cuda_extension_status()
            if available:
                module = importlib.import_module("openvrcardboard._cuda")
                renderer = getattr(module, "render_i420", None)
                if callable(renderer):
                    _CUDA_RENDERER = renderer
        except Exception:
            _CUDA_RENDERER = None
    return _CUDA_RENDERER


class VideoError(RuntimeError):
    """Raised when the stream cannot be started or a source fails."""


class VideoSourceError(VideoError):
    """Raised when a capture source cannot open or read a frame."""


@dataclass(slots=True)
class VideoStreamStats:
    running: bool = False
    clients: int = 0
    frames: int = 0
    fps: float = 0.0
    jpeg_bytes: int = 0
    last_error: str = ""
    source: str = ""
    layout: str = ""
    width: int = 0
    height: int = 0
    per_eye_width: int = 0
    per_eye_height: int = 0
    local_port: int = 0
    raw_frames: int = 0
    composed_frames: int = 0
    prepare_ms: float = 0.0
    codec: str = "jpeg"
    encoded_bytes: int = 0
    keyframes: int = 0
    encoder_error: str = ""


# ---------------------------------------------------------------------------
# Image composition
# ---------------------------------------------------------------------------
def frame_dimensions(layout: str, width: int, height: int) -> tuple[int, int]:
    """Return the encoded ``(width, height)`` for a layout and per-eye size."""
    width = max(16, int(width))
    height = max(16, int(height))
    if layout == "sbs":
        return width * 2, height
    if layout == "top_bottom":
        return width, height * 2
    return width, height


def layout_value(layout: str) -> VideoLayout:
    if layout == "sbs":
        return VideoLayout.SBS
    if layout == "top_bottom":
        return VideoLayout.TOP_BOTTOM
    return VideoLayout.MONO


@functools.lru_cache(maxsize=32)
def _load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    if image.size == size:
        return image
    source = image if image.mode == "RGB" else image.convert("RGB")
    return ImageOps.pad(
        source,
        size,
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )


def compose_image(
    source: Image.Image,
    layout: str,
    width: int,
    height: int,
    annotate_eyes: bool = False,
) -> Image.Image:
    """Resize a mono source and duplicate it into the requested stereo layout."""
    eye = _fit(source, (max(16, int(width)), max(16, int(height))))
    if layout == "sbs":
        output = Image.new("RGB", (eye.width * 2, eye.height))
        output.paste(eye, (0, 0))
        output.paste(eye, (eye.width, 0))
    elif layout == "top_bottom":
        output = Image.new("RGB", (eye.width, eye.height * 2))
        output.paste(eye, (0, 0))
        output.paste(eye, (0, eye.height))
    else:
        output = eye

    if annotate_eyes and layout != "mono":
        draw = ImageDraw.Draw(output)
        font = _load_font(max(18, output.height // 12), bold=True)
        if layout == "sbs":
            draw.text((8, 8), "L", font=font, fill=(255, 220, 0))
            draw.text((eye.width + 8, 8), "R", font=font, fill=(255, 220, 0))
        else:
            draw.text((8, 8), "L", font=font, fill=(255, 220, 0))
            draw.text((8, eye.height + 8), "R", font=font, fill=(255, 220, 0))
    return output


def _encode_bgr_jpeg(array: np.ndarray, quality: int) -> Optional[bytes]:
    """Encode a contiguous BGR uint8 array with OpenCV, or return ``None``."""
    cv2 = _cv2_encoder()
    if cv2 is None:
        return None
    quality = max(20, min(95, int(quality)))
    try:
        if isinstance(array, np.ndarray) and array.flags.c_contiguous:
            contiguous = array
        else:
            contiguous = np.ascontiguousarray(array)
        ok, buffer = cv2.imencode(
            ".jpg",
            contiguous,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
    except Exception:
        return None
    if not ok:
        return None
    try:
        return buffer.tobytes()
    except AttributeError:
        return bytes(buffer)


def _rgb_from_bgr(array: np.ndarray) -> np.ndarray:
    """Return a contiguous RGB array from a BGR array with exact channels."""
    cv2 = _cv2_encoder()
    if cv2 is not None:
        try:
            return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        except Exception:
            pass
    return np.ascontiguousarray(array[:, :, ::-1])


def _rgb_from_bgra(array: np.ndarray) -> np.ndarray:
    """Return a contiguous RGB array from a BGRA array, dropping alpha."""
    cv2 = _cv2_encoder()
    if cv2 is not None:
        try:
            return cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)
        except Exception:
            pass
    return np.ascontiguousarray(array[:, :, [2, 1, 0]])


def _bgr_from_bgra(array: np.ndarray) -> np.ndarray:
    """Return a contiguous BGR array from a BGRA array, dropping alpha."""
    cv2 = _cv2_encoder()
    if cv2 is not None:
        try:
            return cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
        except Exception:
            pass
    return np.ascontiguousarray(array[:, :, :3])


def _duplicate_bgr_layout(
    frame: np.ndarray, layout: str
) -> np.ndarray:
    """Duplicate one BGR eye into a stereo layout without a PIL round trip."""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    if layout == "sbs":
        output = np.empty((height, width * 2, 3), dtype=np.uint8)
        output[:, :width] = frame
        output[:, width:] = frame
        return output
    if layout == "top_bottom":
        output = np.empty((height * 2, width, 3), dtype=np.uint8)
        output[:height] = frame
        output[height:] = frame
        return output
    return frame


def _compose_bgr_frame(
    image: Image.Image,
    layout: str,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Compose an RGB image into the requested layout as BGR bytes.

    Matches Pillow's ``compose_image`` pixel-for-pixel (including aspect-fit
    resizing and centered black padding) while avoiding the RGB to BGR
    conversion after composition. Returns ``None`` for layouts or degenerate
    sizes so callers can fall back to the Pillow path.
    """
    if image.mode != "RGB" or image.width <= 0 or image.height <= 0:
        return None
    if layout not in ("mono", "sbs", "top_bottom"):
        return None
    target_width = max(16, int(width))
    target_height = max(16, int(height))
    if image.size == (target_width, target_height):
        resized = image
        resized_width, resized_height = target_width, target_height
        pad_left = pad_top = 0
    else:
        image_ratio = image.width / image.height
        target_ratio = target_width / target_height
        resized_width, resized_height = target_width, target_height
        if image_ratio != target_ratio:
            if image_ratio > target_ratio:
                new_height = round(image.height / image.width * target_width)
                if new_height != target_height:
                    resized_height = new_height
            else:
                new_width = round(image.width / image.height * target_height)
                if new_width != target_width:
                    resized_width = new_width
        if resized_width <= 0 or resized_height <= 0:
            return None
        if image.size == (resized_width, resized_height):
            resized = image
        else:
            resized = image.resize(
                (resized_width, resized_height),
                resample=Image.Resampling.BILINEAR,
            )
        if (resized_width, resized_height) == (target_width, target_height):
            pad_left = pad_top = 0
        elif resized_width != target_width:
            pad_left = round((target_width - resized_width) * 0.5)
            pad_top = 0
        else:
            pad_left = 0
            pad_top = round((target_height - resized_height) * 0.5)
    resized_bgr = np.frombuffer(
        resized.tobytes("raw", "BGR"), dtype=np.uint8
    ).reshape(resized_height, resized_width, 3)
    row_slice = slice(pad_top, pad_top + resized_height)
    column_slice = slice(pad_left, pad_left + resized_width)
    if layout == "sbs":
        output = np.zeros(
            (target_height, target_width * 2, 3), dtype=np.uint8
        )
        output[row_slice, column_slice] = resized_bgr
        right = target_width + pad_left
        output[row_slice, right : right + resized_width] = resized_bgr
        return output
    if layout == "top_bottom":
        output = np.zeros(
            (target_height * 2, target_width, 3), dtype=np.uint8
        )
        output[row_slice, column_slice] = resized_bgr
        bottom = target_height + pad_top
        output[bottom : bottom + resized_height, column_slice] = resized_bgr
        return output
    if (
        pad_top == 0
        and pad_left == 0
        and resized_width == target_width
        and resized_height == target_height
    ):
        return resized_bgr
    output = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    output[row_slice, column_slice] = resized_bgr
    return output


def _encode_pil_frame(
    image: Image.Image,
    layout: str,
    eye_width: int,
    eye_height: int,
    quality: int,
    annotate_eyes: bool = False,
) -> "EncodedFrame":
    if (
        not annotate_eyes
        and layout in ("mono", "sbs", "top_bottom")
        and image.mode == "RGB"
        and _cv2_encoder() is not None
    ):
        bgr = _compose_bgr_frame(image, layout, eye_width, eye_height)
        if bgr is not None:
            encoded = _encode_bgr_jpeg(bgr, quality)
            if encoded is not None:
                target_width, target_height = frame_dimensions(
                    layout, eye_width, eye_height
                )
                return EncodedFrame(
                    jpeg=encoded,
                    width=target_width,
                    height=target_height,
                )
    output = compose_image(
        image,
        layout,
        eye_width,
        eye_height,
        annotate_eyes=annotate_eyes,
    )
    return EncodedFrame(
        jpeg=encode_jpeg(output, quality),
        width=output.width,
        height=output.height,
    )


def encode_jpeg(image: Image.Image, quality: int = 70) -> bytes:
    quality = max(20, min(95, int(quality)))
    cv2 = _cv2_encoder()
    if cv2 is not None:
        if (
            image.mode == "RGB"
            and image.width > 0
            and image.height > 0
        ):
            bgr = np.frombuffer(
                image.tobytes("raw", "BGR"), dtype=np.uint8
            ).reshape(image.height, image.width, 3)
            encoded = _encode_bgr_jpeg(bgr, quality)
            if encoded is not None:
                return encoded
        else:
            array = np.asarray(image)
            if array.ndim == 3 and array.shape[2] == 3:
                try:
                    bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
                except Exception:
                    bgr = np.ascontiguousarray(array[:, :, ::-1])
                encoded = _encode_bgr_jpeg(bgr, quality)
                if encoded is not None:
                    return encoded
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=False)
    return buffer.getvalue()


@dataclass(slots=True)
class EncodedFrame:
    """One JPEG frame ready for the wire, with its encoded dimensions."""

    jpeg: bytes
    width: int
    height: int
    raw: bool = False


# ---------------------------------------------------------------------------
# Capture sources
# ---------------------------------------------------------------------------
class VideoSource:
    name = "none"
    stereo = False

    def open(self) -> None:
        pass

    def read(self) -> Image.Image:
        raise NotImplementedError

    def read_frame(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        annotate_eyes: bool = False,
    ) -> Image.Image:
        """Return a complete RGB frame for the requested layout."""
        image = self.read()
        if self.stereo:
            return _fit(image, frame_dimensions(layout, eye_width, eye_height))
        return compose_image(
            image,
            layout,
            eye_width,
            eye_height,
            annotate_eyes=annotate_eyes,
        )

    def read_frame_array(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        annotate_eyes: bool = False,
    ) -> np.ndarray:
        """Return a contiguous RGB uint8 frame for the requested layout.

        Sources that render directly into NumPy arrays override this to avoid
        a Pillow round trip in the hardware-encoder capture path.
        """
        return np.asarray(
            self.read_frame(layout, eye_width, eye_height, annotate_eyes),
            dtype=np.uint8,
        )

    def read_encoded(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        quality: int,
        annotate_eyes: bool = False,
    ) -> EncodedFrame:
        """Capture and encode one frame for the phone.

        Sources that already produce a suitable JPEG (the OpenXR shim) override
        this to pass the compressed bytes through untouched.
        """
        if not self.stereo:
            return _encode_pil_frame(
                self.read(),
                layout,
                eye_width,
                eye_height,
                quality,
                annotate_eyes,
            )
        output = self.read_frame(layout, eye_width, eye_height, annotate_eyes)
        return EncodedFrame(
            jpeg=encode_jpeg(output, quality),
            width=output.width,
            height=output.height,
        )

    def close(self) -> None:
        pass


class TestPatternSource(VideoSource):
    """Animated test card with a moving sweep and timing information."""

    __test__ = False
    name = "test"

    def __init__(self, width: int, height: int, pattern: str = "sbs"):
        self.width = max(32, int(width))
        self.height = max(32, int(height))
        self.pattern = pattern if pattern in ("sbs", "grid", "bars") else "sbs"
        self._font = _load_font(max(14, self.height // 24), bold=True)
        self._small = _load_font(max(10, self.height // 40))
        self._base = self._make_base()
        self._frames = 0

    def _make_base(self) -> Image.Image:
        width, height = self.width, self.height
        image = Image.new("RGB", (width, height), (12, 14, 20))
        draw = ImageDraw.Draw(image)
        if self.pattern == "bars":
            colors = [
                (192, 192, 192),
                (192, 192, 0),
                (0, 192, 192),
                (0, 192, 0),
                (192, 0, 192),
                (192, 0, 0),
                (0, 0, 192),
            ]
            bar_width = width / len(colors)
            for index, color in enumerate(colors):
                draw.rectangle(
                    [int(index * bar_width), 0, int((index + 1) * bar_width), int(height * 0.72)],
                    fill=color,
                )
            draw.rectangle([0, int(height * 0.72), width, height], fill=(20, 20, 20))
        else:
            # Subtle vertical gradient.
            for y in range(height):
                value = int(18 + 28 * y / max(1, height - 1))
                draw.line([(0, y), (width, y)], fill=(value, value + 2, value + 8))
            step = max(40, width // 16)
            for x in range(0, width, step):
                draw.line([(x, 0), (x, height)], fill=(40, 60, 85), width=1)
            for y in range(0, height, step):
                draw.line([(0, y), (width, y)], fill=(40, 60, 85), width=1)

        center = (width // 2, height // 2)
        radius = max(20, min(width, height) // 6)
        draw.ellipse(
            [center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius],
            outline=(255, 210, 0),
            width=max(2, height // 240),
        )
        draw.line([(center[0] - radius, center[1]), (center[0] + radius, center[1])], fill=(255, 210, 0), width=2)
        draw.line([(center[0], center[1] - radius), (center[0], center[1] + radius)], fill=(255, 210, 0), width=2)

        margin = max(8, height // 40)
        draw.text((margin, margin), "OpenVR Cardboard", font=self._font, fill=(245, 245, 245))
        draw.text(
            (margin, margin + self._font.size + 4),
            f"{self.width}x{self.height}  {self.pattern}",
            font=self._small,
            fill=(160, 200, 255),
        )
        return image

    def read(self) -> Image.Image:
        image = self._base.copy()
        draw = ImageDraw.Draw(image)
        sweep_width = max(6, self.width // 90)
        position = int((time.monotonic() * 160.0) % (self.width + sweep_width * 4)) - sweep_width * 2
        draw.rectangle(
            [position, 0, position + sweep_width, self.height], fill=(0, 220, 120)
        )
        draw.text(
            (max(8, self.height // 40), self.height - max(18, self.height // 22)),
            f"frame {self._frames}  {time.strftime('%H:%M:%S')}",
            font=self._small,
            fill=(255, 255, 255),
        )
        self._frames += 1
        return image


_KWIN_SERVICE = "org.kde.KWin"
_KWIN_PATH = "/org/kde/KWin/ScreenShot2"
_KWIN_INTERFACE = "org.kde.KWin.ScreenShot2"
_KWIN_TIMEOUT_S = 2.0


def _wayland_kwin_available() -> bool:
    """Return True when the KDE KWin screenshot D-Bus API can be used."""
    session = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if session != "wayland" and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    if desktop and "kde" not in desktop:
        return False
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS") and not os.environ.get("XDG_RUNTIME_DIR"):
        return False
    try:
        if importlib.util.find_spec("jeepney") is not None:
            return True
    except (ImportError, ValueError):
        pass
    return shutil.which("busctl") is not None


def _kwin_screen_names() -> list[str]:
    """Return KWin output names in priority order, primary first."""
    executable = shutil.which("kscreen-doctor")
    if executable is not None:
        try:
            proc = subprocess.run(
                [executable, "-j", "-o"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
        except (OSError, subprocess.SubprocessError):
            proc = None
        if proc is not None and proc.returncode == 0:
            try:
                payload, _ = json.JSONDecoder().raw_decode(proc.stdout.lstrip())
            except ValueError:
                payload = None
            outputs = payload.get("outputs") if isinstance(payload, dict) else None
            if isinstance(outputs, list):
                entries: list[tuple[int, int, str]] = []
                for position, output in enumerate(outputs):
                    if not isinstance(output, dict):
                        continue
                    name = output.get("name")
                    if not isinstance(name, str) or not name:
                        continue
                    if output.get("enabled") is False or output.get("connected") is False:
                        continue
                    priority = output.get("priority")
                    if not isinstance(priority, int) or isinstance(priority, bool):
                        priority = position + 1
                    entries.append((priority, position, name))
                entries.sort()
                if entries:
                    return [name for _, _, name in entries]
    try:
        from PySide6.QtGui import QGuiApplication
    except ImportError:
        return []
    app: Any = QGuiApplication.instance()
    if app is None:
        return []
    return [screen.name() for screen in app.screens() if screen.name()]


def _kwin_variant(entry: dict[str, Any], key: str) -> Any:
    """Return one value from a KWin ``a{sv}`` reply in either D-Bus encoding."""
    if key not in entry:
        raise VideoSourceError(f"Wayland screen capture metadata is missing {key!r}")
    item = entry[key]
    # jeepney decodes variants as (signature, value); busctl JSON uses
    # {"type": signature, "data": value}.
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
        return item[1]
    if isinstance(item, dict) and "data" in item:
        return item["data"]
    raise VideoSourceError(f"Wayland screen capture metadata has invalid {key!r}")


def _parse_kwin_metadata_map(entry: Any) -> tuple[int, int, int, int]:
    """Validate the decoded ScreenShot2 metadata mapping."""
    if not isinstance(entry, dict):
        raise VideoSourceError("Wayland screen capture returned empty metadata")

    def integer(key: str) -> int:
        value = _kwin_variant(entry, key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise VideoSourceError(f"Wayland screen capture metadata has invalid {key!r}")
        return int(value)

    image_type = _kwin_variant(entry, "type")
    if image_type != "raw":
        raise VideoSourceError(f"Wayland screen capture returned unsupported type {image_type!r}")
    width = integer("width")
    height = integer("height")
    stride = integer("stride")
    format_code = integer("format")
    if width <= 0 or height <= 0 or stride < width * 4:
        raise VideoSourceError("Wayland screen capture returned invalid frame dimensions")
    return width, height, stride, format_code


def _parse_kwin_metadata(stdout: str) -> tuple[int, int, int, int]:
    """Parse the ``a{sv}`` metadata returned by KWin ScreenShot2 via busctl."""
    try:
        payload = json.loads(stdout)
    except ValueError as exc:
        raise VideoSourceError("Wayland screen capture returned invalid metadata") from exc
    if not isinstance(payload, dict) or payload.get("type") != "a{sv}":
        raise VideoSourceError("Wayland screen capture returned unexpected metadata")
    data = payload.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise VideoSourceError("Wayland screen capture returned empty metadata")
    return _parse_kwin_metadata_map(data[0])


def _decode_kwin_frame(
    data: bytes,
    width: int,
    height: int,
    stride: int,
    format_code: int,
) -> Image.Image:
    expected = stride * height
    if len(data) < expected:
        raise VideoSourceError("Wayland screen capture returned an incomplete frame")
    pixels = (
        np.frombuffer(data, dtype=np.uint8)[:expected]
        .reshape(height, stride)[:, : width * 4]
        .reshape(height, width, 4)
    )
    if format_code in (16, 17, 18):
        # QImage::Format_RGBX8888/RGBA8888 are stored as R, G, B, X/A.
        rgb = np.ascontiguousarray(pixels[:, :, :3])
    elif format_code in (4, 5, 6):
        # QImage::Format_RGB32/ARGB32 store 0xffRRGGBB, little-endian B, G, R, A.
        rgb = _rgb_from_bgra(pixels)
    else:
        raise VideoSourceError(
            f"Wayland screen capture uses unsupported pixel format {format_code}"
        )
    return Image.fromarray(rgb, mode="RGB")


class _KWinScreenCapture:
    """Capture the desktop through KWin's native Wayland ScreenShot2 API."""

    def __init__(self, monitor: int, region: Optional[list[int]]):
        self.monitor = int(monitor)
        self.region = list(region) if region else None
        self._method = ""
        self._signature = ""
        self._screen_name = ""
        self._region_coords: Optional[tuple[int, int, int, int]] = None
        self._connection: Any = None
        self._use_jeepney = False

    def open(self) -> None:
        self.close()
        if self.region is not None:
            if len(self.region) != 4:
                raise VideoSourceError("screen capture region has an invalid size")
            try:
                x, y, width, height = (int(value) for value in self.region)
            except (TypeError, ValueError, OverflowError) as exc:
                raise VideoSourceError("screen capture region has invalid coordinates") from exc
            if width <= 0 or height <= 0:
                raise VideoSourceError("screen capture region has an invalid size")
            self._method = "CaptureArea"
            self._signature = "iiuua{sv}h"
            self._region_coords = (x, y, width, height)
        else:
            screens = _kwin_screen_names()
            if screens:
                index = self.monitor - 1 if self.monitor >= 1 else 0
                if index < 0 or index >= len(screens):
                    index = 0
                self._screen_name = screens[index]
                self._method = "CaptureScreen"
                self._signature = "sa{sv}h"
            else:
                self._method = "CaptureActiveScreen"
                self._signature = "a{sv}h"

        try:
            from jeepney.io.blocking import open_dbus_connection
        except ImportError:
            pass
        else:
            try:
                self._connection = open_dbus_connection(enable_fds=True)
            except Exception as exc:
                LOGGER.debug("KWin ScreenShot2 D-Bus connection failed: %s", exc)
            else:
                self._use_jeepney = True
        if not self._use_jeepney and shutil.which("busctl") is None:
            raise VideoSourceError("Wayland screen capture needs the 'jeepney' or 'busctl' tool")

    def _busctl_arguments(self) -> list[str]:
        if self._region_coords is not None:
            return [str(value) for value in self._region_coords]
        if self._screen_name:
            return [self._screen_name]
        return []

    def _grab_jeepney(self, output: Any) -> tuple[int, int, int, int]:
        from jeepney import DBusAddress, new_method_call
        from jeepney.wrappers import unwrap_msg

        options = {
            "include-cursor": ("b", False),
            "native-resolution": ("b", True),
        }
        body: tuple[Any, ...]
        if self._region_coords is not None:
            body = (*self._region_coords, options, output.fileno())
        elif self._screen_name:
            body = (self._screen_name, options, output.fileno())
        else:
            body = (options, output.fileno())
        address = DBusAddress(
            _KWIN_PATH,
            bus_name=_KWIN_SERVICE,
            interface=_KWIN_INTERFACE,
        )
        message = new_method_call(address, self._method, self._signature, body)
        try:
            reply = self._connection.send_and_get_reply(message, timeout=_KWIN_TIMEOUT_S)
            reply_body = unwrap_msg(reply)
        except Exception as exc:
            raise VideoSourceError(f"Wayland screen capture failed: {exc}") from exc
        if not reply_body:
            raise VideoSourceError("Wayland screen capture returned empty metadata")
        return _parse_kwin_metadata_map(reply_body[0])

    def _grab_busctl(self, output: Any) -> tuple[int, int, int, int]:
        fd = output.fileno()
        command = [
            "busctl",
            "--user",
            "--json=short",
            "call",
            _KWIN_SERVICE,
            _KWIN_PATH,
            _KWIN_INTERFACE,
            self._method,
            self._signature,
            *self._busctl_arguments(),
            "2",
            "include-cursor",
            "b",
            "false",
            "native-resolution",
            "b",
            "true",
            str(fd),
        ]
        try:
            proc = subprocess.run(
                command,
                pass_fds=(fd,),
                capture_output=True,
                text=True,
                timeout=_KWIN_TIMEOUT_S,
            )
        except FileNotFoundError as exc:
            raise VideoSourceError("Wayland screen capture needs the 'busctl' tool") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise VideoSourceError(f"Wayland screen capture failed: {exc}") from exc
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            raise VideoSourceError(f"Wayland screen capture failed: {detail}")
        return _parse_kwin_metadata(proc.stdout)

    def grab(self) -> Image.Image:
        if not self._method:
            raise VideoSourceError("Wayland screen capture is not open")
        with tempfile.TemporaryFile() as output:
            fd = output.fileno()
            if self._use_jeepney:
                width, height, stride, format_code = self._grab_jeepney(output)
            else:
                width, height, stride, format_code = self._grab_busctl(output)
            expected = stride * height
            deadline = time.monotonic() + _KWIN_TIMEOUT_S
            size = os.fstat(fd).st_size
            while size < expected:
                if time.monotonic() >= deadline:
                    raise VideoSourceError(
                        "Wayland screen capture returned an incomplete frame "
                        f"({size}/{expected} bytes)"
                    )
                time.sleep(0.001)
                size = os.fstat(fd).st_size
            output.seek(0)
            data = output.read(expected)
        if len(data) != expected:
            raise VideoSourceError("Wayland screen capture returned an incomplete frame")
        return _decode_kwin_frame(data, width, height, stride, format_code)

    def close(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:
                pass
        self._connection = None
        self._use_jeepney = False
        self._method = ""
        self._signature = ""
        self._screen_name = ""
        self._region_coords = None


class ScreenSource(VideoSource):
    name = "screen"

    def __init__(
        self,
        monitor: int = 1,
        region: Optional[list[int]] = None,
        backend: Optional[str] = None,
    ):
        self.monitor = int(monitor)
        self.region = list(region) if region and len(region) == 4 else None
        self.backend = backend
        self._mss: Any = None
        self._capture: Any = None
        self._kwin: Optional[_KWinScreenCapture] = None

    def open(self) -> None:
        self.close()
        backend = self.backend
        if backend in (None, "auto"):
            if _wayland_kwin_available():
                capture = _KWinScreenCapture(self.monitor, self.region)
                try:
                    capture.open()
                except VideoSourceError as exc:
                    capture.close()
                    LOGGER.debug("Wayland screen capture unavailable, falling back to mss: %s", exc)
                else:
                    self._kwin = capture
                    return
            backend = "mss"
        elif backend == "kwin":
            capture = _KWinScreenCapture(self.monitor, self.region)
            try:
                capture.open()
            except Exception:
                capture.close()
                raise
            self._kwin = capture
            return
        if backend != "mss":
            raise VideoSourceError(f"unknown screen capture backend: {backend}")
        try:
            import mss
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VideoSourceError("screen capture needs the 'mss' package") from exc
        instance = mss.MSS()
        try:
            monitors = instance.monitors
            if not monitors:
                raise VideoSourceError("screen capture found no monitors")
            mss_capture: Any
            if self.region:
                try:
                    x, y, width, height = (int(v) for v in self.region)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise VideoSourceError(
                        "screen capture region has invalid coordinates"
                    ) from exc
                if width <= 0 or height <= 0:
                    raise VideoSourceError("screen capture region has an invalid size")
                mss_capture = {
                    "left": x,
                    "top": y,
                    "width": width,
                    "height": height,
                }
            else:
                index = self.monitor
                if index < 1 or index >= len(monitors):
                    index = 1 if len(monitors) > 1 else 0
                mss_capture = monitors[index]
        except Exception:
            try:
                instance.close()
            except Exception:
                pass
            self._mss = None
            self._capture = None
            raise
        self._mss = instance
        self._capture = mss_capture

    def _grab_mss_bgra(self) -> np.ndarray:
        if self._mss is None or self._capture is None:
            raise VideoSourceError("screen capture is not open")
        shot = self._mss.grab(self._capture)
        return np.asarray(shot, dtype=np.uint8)

    def read(self) -> Image.Image:
        if self._kwin is not None:
            return self._kwin.grab()
        array = self._grab_mss_bgra()
        # mss returns BGRA; drop alpha and swap blue/red.
        return Image.fromarray(_rgb_from_bgra(array), mode="RGB")

    def read_encoded(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        quality: int,
        annotate_eyes: bool = False,
    ) -> EncodedFrame:
        if self._kwin is not None:
            return _encode_pil_frame(
                self._kwin.grab(),
                layout,
                eye_width,
                eye_height,
                quality,
                annotate_eyes,
            )
        array = self._grab_mss_bgra()
        eye_pixel_width = max(16, int(eye_width))
        eye_pixel_height = max(16, int(eye_height))
        if (
            not annotate_eyes
            and layout in ("mono", "sbs", "top_bottom")
            and array.ndim == 3
            and array.shape[2] == 4
            and int(array.shape[1]) == eye_pixel_width
            and int(array.shape[0]) == eye_pixel_height
        ):
            bgr = _bgr_from_bgra(array)
            output = _duplicate_bgr_layout(bgr, layout)
            encoded = _encode_bgr_jpeg(output, quality)
            if encoded is not None:
                target_width, target_height = frame_dimensions(
                    layout, eye_width, eye_height
                )
                return EncodedFrame(
                    jpeg=encoded,
                    width=target_width,
                    height=target_height,
                )
            image = Image.fromarray(_rgb_from_bgr(output), mode="RGB")
            return EncodedFrame(
                jpeg=encode_jpeg(image, quality),
                width=image.width,
                height=image.height,
            )
        if (
            isinstance(array, np.ndarray)
            and array.ndim == 3
            and array.shape[2] == 4
            and array.dtype == np.uint8
            and array.flags.c_contiguous
        ):
            image = Image.frombuffer(
                "RGB",
                (int(array.shape[1]), int(array.shape[0])),
                array,
                "raw",
                "BGRX",
                0,
                1,
            )
        else:
            image = Image.fromarray(_rgb_from_bgra(array), mode="RGB")
        return _encode_pil_frame(
            image,
            layout,
            eye_width,
            eye_height,
            quality,
            annotate_eyes,
        )

    def close(self) -> None:
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
        self._mss = None
        self._capture = None
        if self._kwin is not None:
            self._kwin.close()
            self._kwin = None


class CameraSource(VideoSource):
    name = "camera"

    def __init__(self, index: int = 1, width: int = 1280, height: int = 720, fps: int = 30):
        self.index = int(index)
        self.width = max(160, int(width))
        self.height = max(120, int(height))
        self.fps = max(1, int(fps))
        self._capture: Any = None

    def open(self) -> None:
        self.close()
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VideoSourceError("camera capture needs the 'opencv-python' package") from exc
        capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            capture.release()
            raise VideoSourceError(f"could not open camera index {self.index}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        self._capture = capture

    def _read_bgr(self) -> np.ndarray:
        if self._capture is None:
            raise VideoSourceError("camera is not open")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise VideoSourceError("camera returned no frame")
        return frame

    def read(self) -> Image.Image:
        frame = self._read_bgr()
        return Image.fromarray(_rgb_from_bgr(frame), mode="RGB")

    def read_encoded(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        quality: int,
        annotate_eyes: bool = False,
    ) -> EncodedFrame:
        frame = self._read_bgr()
        eye_pixel_width = max(16, int(eye_width))
        eye_pixel_height = max(16, int(eye_height))
        if (
            not annotate_eyes
            and layout in ("mono", "sbs", "top_bottom")
            and frame.ndim == 3
            and frame.shape[2] == 3
            and frame.dtype == np.uint8
            and int(frame.shape[1]) == eye_pixel_width
            and int(frame.shape[0]) == eye_pixel_height
        ):
            output = _duplicate_bgr_layout(frame, layout)
            encoded = _encode_bgr_jpeg(output, quality)
            if encoded is not None:
                target_width, target_height = frame_dimensions(
                    layout, eye_width, eye_height
                )
                return EncodedFrame(
                    jpeg=encoded,
                    width=target_width,
                    height=target_height,
                )
            image = Image.fromarray(_rgb_from_bgr(output), mode="RGB")
            return EncodedFrame(
                jpeg=encode_jpeg(image, quality),
                width=image.width,
                height=image.height,
            )
        image = Image.fromarray(_rgb_from_bgr(frame), mode="RGB")
        return _encode_pil_frame(
            image,
            layout,
            eye_width,
            eye_height,
            quality,
            annotate_eyes,
        )

    def close(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
        self._capture = None


class OpenXRCaptureSource(VideoSource):
    """Live SBS eye textures received from the OpenXR capture shim.

    The shim already sends a complete JPEG. When the requested phone frame has
    the same dimensions, that JPEG is forwarded byte-for-byte: no decode, no
    resize and no second JPEG generation. This is what keeps the 1200x1080
    per-eye stream comfortably above 120 FPS on a CPU.
    """

    name = "openxr"
    stereo = True

    def __init__(self, capture, timeout: float = 2.0):
        self.capture = capture
        self.timeout = max(0.1, float(timeout))
        self._sequence: Optional[int] = None

    def open(self) -> None:
        if self.capture is None:
            raise VideoSourceError("OpenXR capture is not configured")
        frame = self.capture.latest(timeout=self.timeout)
        if frame is None:
            raise VideoSourceError(
                "waiting for the OpenXR application to connect to the capture shim"
            )
        self._sequence = int(frame.sequence)

    def _next_frame(self):
        frame = self.capture.latest(
            after_sequence=self._sequence, timeout=self.timeout
        )
        if frame is None:
            raise VideoSourceError("OpenXR capture has no frames")
        if self._sequence is not None and int(frame.sequence) == self._sequence:
            raise VideoSourceError("OpenXR capture stopped producing frames")
        self._sequence = int(frame.sequence)
        return frame

    def read(self) -> Image.Image:
        frame = self._next_frame()
        image = Image.open(io.BytesIO(frame.jpeg))
        image.load()
        return image.convert("RGB")

    def read_encoded(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        quality: int,
        annotate_eyes: bool = False,
    ) -> EncodedFrame:
        frame = self._next_frame()
        target = frame_dimensions(layout, eye_width, eye_height)
        if (
            layout == "sbs"
            and int(frame.width) == target[0]
            and int(frame.height) == target[1]
        ):
            return EncodedFrame(
                jpeg=frame.jpeg,
                width=target[0],
                height=target[1],
                raw=True,
            )
        image = Image.open(io.BytesIO(frame.jpeg))
        image.load()
        output = _fit(image.convert("RGB"), target)
        return EncodedFrame(
            jpeg=encode_jpeg(output, quality),
            width=output.width,
            height=output.height,
        )

    def close(self) -> None:
        self._sequence = None


_STEAMVR_RING_MAGIC = 0x4F565243
_STEAMVR_RING_VERSION = 1
_STEAMVR_RING_HEADER_SIZE = 4096
_STEAMVR_RING_MAX_DIMENSION = 4096
_STEAMVR_RING_PREFIX = struct.Struct("<IIIIQIIQQQ")
_STEAMVR_RING_SLOT = struct.Struct("<QQQIIIIQQ")
_STEAMVR_RING_PIXEL_FORMATS = {0: "RGBA", 1: "BGRA"}

_SteamVRRawFrame = tuple[bytes, bytes, int, int, int, int]
_SteamVRSnapshot = tuple[int, int, int, int, int, int, int, int, int]


def steamvr_frame_ring_path() -> str:
    """Return the shared-memory frame ring written by the SteamVR driver."""
    override = os.environ.get("OVRC_STEAMVR_FRAME_PATH")
    if override:
        return override
    # SteamVR runs inside Steam Linux Runtime's pressure-vessel container,
    # whose XDG_RUNTIME_DIR is private to the container. /tmp is shared with
    # the host desktop app, so both sides use this uid-scoped path.
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return f"/tmp/openvrcardboard-steamvr-frames-{uid}"


class SteamVRFrameSource(VideoSource):
    """Live stereo eye images exported by our SteamVR direct-mode driver.

    The driver publishes the left/right textures it receives from SteamVR into
    a single-producer/multi-slot shared-memory ring (raw RGBA/BGRA with a
    seqlock sequence per slot). This source follows the newest complete frame
    and converts each eye to RGB, preserving the requested phone layout.
    """

    name = "steamvr"
    stereo = True

    def __init__(self, path: Optional[str] = None, timeout: float = 2.0):
        self.path = path
        self.timeout = max(0.1, float(timeout))
        self._mapping: Optional[mmap.mmap] = None
        self._slot_offsets: list[int] = []
        self._last_frame_id: Optional[int] = None
        self._initial_raw: Optional[_SteamVRRawFrame] = None
        self._eye_resize_buffer: Optional[np.ndarray] = None

    def open(self) -> None:
        self.close()
        path = self.path or steamvr_frame_ring_path()
        try:
            fd = os.open(
                path,
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
        except OSError as exc:
            raise VideoSourceError(
                f"waiting for SteamVR frames at {path}: {exc}"
            ) from exc
        try:
            file_stat = os.fstat(fd)
            if not stat.S_ISREG(file_stat.st_mode):
                raise VideoSourceError(
                    f"SteamVR frame ring {path} is not a regular file"
                )
            if hasattr(os, "getuid") and file_stat.st_uid != os.getuid():
                raise VideoSourceError(
                    f"SteamVR frame ring {path} is not owned by this user"
                )
            if file_stat.st_size < _STEAMVR_RING_HEADER_SIZE:
                raise VideoSourceError(
                    f"SteamVR frame ring {path} is not initialized"
                )
            mapping = mmap.mmap(fd, file_stat.st_size, access=mmap.ACCESS_READ)
        except Exception:
            os.close(fd)
            raise
        os.close(fd)
        self._mapping = mapping
        try:
            self._slot_offsets = self._parse_ring_header(mapping)
            self._initial_raw = self._wait_raw(None, self.timeout)
        except Exception:
            self.close()
            raise

    def _parse_ring_header(self, mapping: mmap.mmap) -> list[int]:
        try:
            (
                magic,
                version,
                header_size,
                slot_count,
                _slot_stride,
                _latest_slot,
                _padding,
                _write_count,
                _timestamp,
                _generation,
            ) = _STEAMVR_RING_PREFIX.unpack_from(mapping, 0)
        except struct.error as exc:
            raise VideoSourceError("SteamVR frame ring header is truncated") from exc
        if magic != _STEAMVR_RING_MAGIC:
            raise VideoSourceError("SteamVR frame ring has an invalid magic")
        if version != _STEAMVR_RING_VERSION:
            raise VideoSourceError(
                f"SteamVR frame ring has unsupported version {version}"
            )
        if header_size < 64 or header_size > len(mapping):
            raise VideoSourceError("SteamVR frame ring has an invalid header size")
        if slot_count < 1 or slot_count > 16:
            raise VideoSourceError(
                f"SteamVR frame ring has invalid slot count {slot_count}"
            )
        if 64 + slot_count * 8 > header_size:
            raise VideoSourceError("SteamVR frame ring slot table is truncated")
        slot_offsets = list(struct.unpack_from(f"<{slot_count}Q", mapping, 64))
        size = len(mapping)
        for offset in slot_offsets:
            if offset < header_size or offset + _STEAMVR_RING_SLOT.size > size:
                raise VideoSourceError("SteamVR frame ring has an invalid slot offset")
        return slot_offsets

    def _try_read_snapshot(
        self, after_frame_id: Optional[int]
    ) -> Optional[_SteamVRSnapshot]:
        mapping = self._mapping
        if mapping is None:
            raise VideoSourceError("SteamVR frame source is not open")
        try:
            (
                magic,
                version,
                header_size,
                slot_count,
                _slot_stride,
                latest_slot,
                _padding,
                _write_count,
                _timestamp,
                _generation,
            ) = _STEAMVR_RING_PREFIX.unpack_from(mapping, 0)
        except struct.error as exc:
            raise VideoSourceError("SteamVR frame ring header is truncated") from exc
        if magic != _STEAMVR_RING_MAGIC or version != _STEAMVR_RING_VERSION:
            raise VideoSourceError("SteamVR frame ring is no longer valid")
        if header_size < 64 or header_size > len(mapping):
            raise VideoSourceError("SteamVR frame ring has an invalid header size")
        if slot_count != len(self._slot_offsets) or not slot_count:
            raise VideoSourceError("SteamVR frame ring layout changed")
        if latest_slot >= slot_count:
            return None
        slot_offset = self._slot_offsets[latest_slot]
        try:
            sequence_before = struct.unpack_from("<Q", mapping, slot_offset)[0]
            if sequence_before & 1:
                return None
            (
                sequence,
                _slot_timestamp,
                frame_id,
                width,
                height,
                pixel_format,
                eye_bytes,
                left_offset,
                right_offset,
            ) = _STEAMVR_RING_SLOT.unpack_from(mapping, slot_offset)
        except struct.error as exc:
            raise VideoSourceError("SteamVR frame ring slot is truncated") from exc
        if sequence != sequence_before or (sequence & 1):
            return None
        # Check the sequence once more before validating fields: a writer may
        # have started the next frame after sequence_before was loaded, in
        # which case metadata can be torn until the sequence flips odd.
        sequence_mid = struct.unpack_from("<Q", mapping, slot_offset)[0]
        if sequence_mid != sequence:
            return None
        if after_frame_id is not None and frame_id <= after_frame_id:
            return None
        if (
            width <= 0
            or height <= 0
            or width > _STEAMVR_RING_MAX_DIMENSION
            or height > _STEAMVR_RING_MAX_DIMENSION
        ):
            raise VideoSourceError(
                f"SteamVR frame ring has invalid dimensions {width}x{height}"
            )
        if pixel_format not in _STEAMVR_RING_PIXEL_FORMATS:
            raise VideoSourceError(
                f"SteamVR frame ring has unsupported pixel format {pixel_format}"
            )
        expected_bytes = width * height * 4
        if eye_bytes != expected_bytes or eye_bytes <= 0:
            raise VideoSourceError("SteamVR frame ring has invalid eye byte size")
        size = len(mapping)
        left_end = left_offset + eye_bytes
        right_end = right_offset + eye_bytes
        if (
            left_offset < header_size
            or right_offset < header_size
            or left_end > size
            or right_end > size
        ):
            raise VideoSourceError("SteamVR frame ring has out-of-range eye data")
        if left_offset < right_end and right_offset < left_end:
            raise VideoSourceError("SteamVR frame ring eye data overlaps")
        return (
            sequence,
            slot_offset,
            frame_id,
            width,
            height,
            pixel_format,
            eye_bytes,
            left_offset,
            right_offset,
        )

    def _try_read_raw(
        self, after_frame_id: Optional[int]
    ) -> Optional[_SteamVRRawFrame]:
        mapping = self._mapping
        if mapping is None:
            raise VideoSourceError("SteamVR frame source is not open")
        snapshot = self._try_read_snapshot(after_frame_id)
        if snapshot is None:
            return None
        (
            sequence,
            slot_offset,
            frame_id,
            width,
            height,
            pixel_format,
            eye_bytes,
            left_offset,
            right_offset,
        ) = snapshot
        left_data = mapping[left_offset : left_offset + eye_bytes]
        right_data = mapping[right_offset : right_offset + eye_bytes]
        sequence_after = struct.unpack_from("<Q", mapping, slot_offset)[0]
        if (
            len(left_data) != eye_bytes
            or len(right_data) != eye_bytes
            or sequence_after != sequence
            or (sequence_after & 1)
        ):
            return None
        return (
            left_data,
            right_data,
            width,
            height,
            pixel_format,
            frame_id,
        )

    def _wait_raw(
        self, after_frame_id: Optional[int], timeout: float
    ) -> _SteamVRRawFrame:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            frame = self._try_read_raw(after_frame_id)
            if frame is not None:
                return frame
            if time.monotonic() >= deadline:
                if after_frame_id is None:
                    raise VideoSourceError("SteamVR frame ring has no complete frame")
                raise VideoSourceError("SteamVR frame ring stopped producing frames")
            time.sleep(0.002)

    def _next_raw(self) -> _SteamVRRawFrame:
        if self._initial_raw is not None:
            frame = self._initial_raw
            self._initial_raw = None
        else:
            frame = self._wait_raw(self._last_frame_id, self.timeout)
        self._last_frame_id = frame[5]
        return frame

    def _next_render_array(
        self,
        layout: str,
        eye_width: Optional[int],
        eye_height: Optional[int],
        annotate_eyes: bool = False,
    ) -> np.ndarray:
        """Render the next ring frame directly from the shared mapping.

        Copying both eyes out of the mapping costs about as much as resizing
        them. Instead, render from zero-copy views and confirm the slot's
        seqlock sequence after rendering; if the writer reused the slot in the
        meantime the result is discarded and the next complete frame is used.
        """
        if self._initial_raw is not None:
            raw = self._initial_raw
            self._initial_raw = None
            self._last_frame_id = raw[5]
            target_width = raw[2] if eye_width is None else eye_width
            target_height = raw[3] if eye_height is None else eye_height
            return self._render_frame_array(
                raw, layout, target_width, target_height, annotate_eyes
            )
        mapping = self._mapping
        if mapping is None:
            raise VideoSourceError("SteamVR frame source is not open")
        after_frame_id = self._last_frame_id
        deadline = time.monotonic() + max(0.0, self.timeout)
        while True:
            snapshot = self._try_read_snapshot(after_frame_id)
            if snapshot is not None:
                (
                    sequence,
                    slot_offset,
                    frame_id,
                    width,
                    height,
                    pixel_format,
                    eye_bytes,
                    left_offset,
                    right_offset,
                ) = snapshot
                target_width = (
                    max(16, int(eye_width if eye_width is not None else width))
                )
                target_height = (
                    max(16, int(eye_height if eye_height is not None else height))
                )
                view = memoryview(mapping)
                try:
                    result = self._render_frame_buffers(
                        view[left_offset : left_offset + eye_bytes],
                        view[right_offset : right_offset + eye_bytes],
                        width,
                        height,
                        pixel_format,
                        layout,
                        target_width,
                        target_height,
                        annotate_eyes,
                    )
                finally:
                    view.release()
                sequence_after = struct.unpack_from("<Q", mapping, slot_offset)[0]
                if sequence_after == sequence and not (sequence_after & 1):
                    self._last_frame_id = frame_id
                    return result
            if time.monotonic() >= deadline:
                if after_frame_id is None:
                    raise VideoSourceError(
                        "SteamVR frame ring has no complete frame"
                    )
                raise VideoSourceError(
                    "SteamVR frame ring stopped producing frames"
                )
            time.sleep(0.002)

    @staticmethod
    def _decode_eye(
        raw: bytes, width: int, height: int, pixel_format: int
    ) -> Image.Image:
        image = Image.frombytes("RGBA", (width, height), raw)
        if pixel_format == 1:
            red, green, blue, _alpha = image.split()
            return Image.merge("RGB", (blue, green, red))
        return image.convert("RGB")

    def _decode_pair(
        self, raw: _SteamVRRawFrame
    ) -> tuple[Image.Image, Image.Image]:
        left_data, right_data, width, height, pixel_format, _frame_id = raw
        return (
            self._decode_eye(left_data, width, height, pixel_format),
            self._decode_eye(right_data, width, height, pixel_format),
        )

    def _render_frame_array(
        self,
        raw: _SteamVRRawFrame,
        layout: str,
        eye_width: int,
        eye_height: int,
        annotate_eyes: bool = False,
    ) -> np.ndarray:
        left_data, right_data, src_width, src_height, pixel_format, _frame_id = raw
        width = max(16, int(eye_width))
        height = max(16, int(eye_height))
        if _cv2_encoder() is None:
            return np.asarray(
                self._render_frame_pil(
                    raw, layout, width, height, annotate_eyes
                ),
                dtype=np.uint8,
            )
        return self._render_frame_buffers(
            left_data,
            right_data,
            src_width,
            src_height,
            pixel_format,
            layout,
            width,
            height,
            annotate_eyes,
        )

    def _draw_eye_rgb(
        self,
        output: np.ndarray,
        raw: Any,
        src_width: int,
        src_height: int,
        pixel_format: int,
        new_width: int,
        new_height: int,
        x: int,
        y: int,
        cv2: Any,
    ) -> None:
        eye = np.frombuffer(raw, dtype=np.uint8).reshape(
            src_height, src_width, 4
        )
        if (new_width, new_height) != (src_width, src_height):
            # Resize the 4-channel texture before converting colour: OpenCV's
            # single-pass resize is cheaper than resizing three sRGB channels.
            # Reuse the scratch buffer across frames to avoid repeated 4 MB
            # allocations in the capture loop.
            resized = self._eye_resize_buffer
            if (
                resized is None
                or resized.shape[0] != new_height
                or resized.shape[1] != new_width
            ):
                resized = np.empty((new_height, new_width, 4), dtype=np.uint8)
                self._eye_resize_buffer = resized
            cv2.resize(
                eye,
                (new_width, new_height),
                dst=resized,
                interpolation=cv2.INTER_LINEAR,
            )
            eye = resized
        code = cv2.COLOR_BGRA2RGB if pixel_format == 1 else cv2.COLOR_RGBA2RGB
        cv2.cvtColor(
            eye,
            code,
            dst=output[y : y + new_height, x : x + new_width],
        )

    def _render_frame_buffers(
        self,
        left_data: Any,
        right_data: Any,
        src_width: int,
        src_height: int,
        pixel_format: int,
        layout: str,
        width: int,
        height: int,
        annotate_eyes: bool = False,
    ) -> np.ndarray:
        cv2 = _cv2_encoder()
        if cv2 is None:
            raise VideoSourceError("OpenCV is required for array rendering")
        scale = min(width / src_width, height / src_height)
        new_width = min(width, max(1, int(round(src_width * scale))))
        new_height = min(height, max(1, int(round(src_height * scale))))
        x_offset = (width - new_width) // 2
        y_offset = (height - new_height) // 2
        if layout == "mono":
            output = np.zeros((height, width, 3), dtype=np.uint8)
            self._draw_eye_rgb(
                output,
                left_data,
                src_width,
                src_height,
                pixel_format,
                new_width,
                new_height,
                x_offset,
                y_offset,
                cv2,
            )
        elif layout == "sbs":
            output = np.zeros((height, width * 2, 3), dtype=np.uint8)
            self._draw_eye_rgb(
                output,
                left_data,
                src_width,
                src_height,
                pixel_format,
                new_width,
                new_height,
                x_offset,
                y_offset,
                cv2,
            )
            self._draw_eye_rgb(
                output,
                right_data,
                src_width,
                src_height,
                pixel_format,
                new_width,
                new_height,
                width + x_offset,
                y_offset,
                cv2,
            )
        else:
            output = np.zeros((height * 2, width, 3), dtype=np.uint8)
            self._draw_eye_rgb(
                output,
                left_data,
                src_width,
                src_height,
                pixel_format,
                new_width,
                new_height,
                x_offset,
                y_offset,
                cv2,
            )
            self._draw_eye_rgb(
                output,
                right_data,
                src_width,
                src_height,
                pixel_format,
                new_width,
                new_height,
                x_offset,
                height + y_offset,
                cv2,
            )
        if annotate_eyes and layout != "mono":
            font_scale = max(0.5, output.shape[0] / 720.0)
            thickness = max(1, output.shape[0] // 240)
            baseline = 8 + int(36 * font_scale)
            cv2.putText(
                output,
                "L",
                (8, baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 220, 0),
                thickness,
                cv2.LINE_AA,
            )
            x = width + 8 if layout == "sbs" else 8
            y = height + baseline if layout == "top_bottom" else baseline
            cv2.putText(
                output,
                "R",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 220, 0),
                thickness,
                cv2.LINE_AA,
            )
        return output

    def _render_frame_i420_buffers(
        self,
        left_data: Any,
        right_data: Any,
        src_width: int,
        src_height: int,
        pixel_format: int,
        layout: str,
        eye_width: int,
        eye_height: int,
    ) -> np.ndarray:
        out_width = eye_width * 2 if layout == "sbs" else eye_width
        out_height = eye_height * 2 if layout == "top_bottom" else eye_height
        out = np.empty(out_width * out_height * 3 // 2, dtype=np.uint8)
        renderer = _cuda_i420_renderer()
        if renderer is not None:
            layout_code = 0 if layout == "mono" else (1 if layout == "sbs" else 2)
            try:
                renderer(
                    left_data,
                    right_data,
                    src_width,
                    src_height,
                    pixel_format,
                    layout_code,
                    eye_width,
                    eye_height,
                    out,
                )
                return out
            except Exception as exc:
                global _CUDA_RENDER_FAILED
                _CUDA_RENDER_FAILED = True
                LOGGER.warning(
                    "CUDA I420 compositor failed, using CPU fallback: %s", exc
                )
        cv2 = _cv2_encoder()
        if cv2 is None:
            raise VideoSourceError("OpenCV is required for array rendering")
        frame = self._render_frame_buffers(
            left_data,
            right_data,
            src_width,
            src_height,
            pixel_format,
            layout,
            eye_width,
            eye_height,
            False,
        )
        yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420)
        out[:] = np.ascontiguousarray(yuv).reshape(-1)
        return out

    def read_frame_i420(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        annotate_eyes: bool = False,
    ) -> np.ndarray:
        """Return the next ring frame as packed I420 bytes for the encoder.

        The desktop stream pipeline requests this directly so the compositor
        can resize, lay out both eyes and convert RGB to I420 on the GPU in
        one pass.  The existing ``read_frame_array`` API remains the
        pixel-exact CPU/PIL implementation used by previews and tests.
        """
        width = max(16, int(eye_width))
        height = max(16, int(eye_height))
        layout = "mono" if layout == "mono" else (
            "sbs" if layout == "sbs" else "top_bottom"
        )
        out_width = width * 2 if layout == "sbs" else width
        out_height = height * 2 if layout == "top_bottom" else height
        if (
            annotate_eyes
            or (out_width & 1) != 0
            or (out_height & 1) != 0
            or _cuda_i420_renderer() is None
        ):
            frame = self.read_frame_array(
                layout, width, height, annotate_eyes=annotate_eyes
            )
            cv2 = _cv2_encoder()
            if cv2 is None:
                raise VideoSourceError("OpenCV is required for array rendering")
            yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420)
            return np.ascontiguousarray(yuv).reshape(-1)
        if self._initial_raw is not None:
            raw = self._initial_raw
            self._initial_raw = None
            self._last_frame_id = raw[5]
            left_data, right_data, src_width, src_height, pixel_format, _ = raw
            return self._render_frame_i420_buffers(
                left_data,
                right_data,
                src_width,
                src_height,
                pixel_format,
                layout,
                width,
                height,
            )
        mapping = self._mapping
        if mapping is None:
            raise VideoSourceError("SteamVR frame source is not open")
        after_frame_id = self._last_frame_id
        deadline = time.monotonic() + max(0.0, self.timeout)
        while True:
            snapshot = self._try_read_snapshot(after_frame_id)
            if snapshot is not None:
                (
                    sequence,
                    slot_offset,
                    frame_id,
                    src_width,
                    src_height,
                    pixel_format,
                    eye_bytes,
                    left_offset,
                    right_offset,
                ) = snapshot
                view = memoryview(mapping)
                try:
                    result = self._render_frame_i420_buffers(
                        view[left_offset : left_offset + eye_bytes],
                        view[right_offset : right_offset + eye_bytes],
                        src_width,
                        src_height,
                        pixel_format,
                        layout,
                        width,
                        height,
                    )
                finally:
                    view.release()
                sequence_after = struct.unpack_from("<Q", mapping, slot_offset)[0]
                if sequence_after == sequence and not (sequence_after & 1):
                    self._last_frame_id = frame_id
                    return result
            if time.monotonic() >= deadline:
                if after_frame_id is None:
                    raise VideoSourceError(
                        "SteamVR frame ring has no complete frame"
                    )
                raise VideoSourceError(
                    "SteamVR frame ring stopped producing frames"
                )
            time.sleep(0.002)

    def _render_frame_pil(
        self,
        raw: _SteamVRRawFrame,
        layout: str,
        width: int,
        height: int,
        annotate_eyes: bool = False,
    ) -> Image.Image:
        left_data, right_data, src_width, src_height, pixel_format, _frame_id = raw
        left = self._decode_eye(
            left_data, src_width, src_height, pixel_format
        )
        left = _fit(left, (width, height))
        if layout == "mono":
            output = left
        else:
            right = self._decode_eye(
                right_data, src_width, src_height, pixel_format
            )
            right = _fit(right, (width, height))
            if layout == "sbs":
                output = Image.new("RGB", (width * 2, height))
                output.paste(left, (0, 0))
                output.paste(right, (width, 0))
            else:
                output = Image.new("RGB", (width, height * 2))
                output.paste(left, (0, 0))
                output.paste(right, (0, height))
        if annotate_eyes and layout != "mono":
            draw = ImageDraw.Draw(output)
            font = _load_font(max(18, output.height // 12), bold=True)
            if layout == "sbs":
                draw.text((8, 8), "L", font=font, fill=(255, 220, 0))
                draw.text((width + 8, 8), "R", font=font, fill=(255, 220, 0))
            else:
                draw.text((8, 8), "L", font=font, fill=(255, 220, 0))
                draw.text((8, height + 8), "R", font=font, fill=(255, 220, 0))
        return output

    def read(self) -> Image.Image:
        if _cv2_encoder() is None:
            left, right = self._decode_pair(self._next_raw())
            image = Image.new("RGB", (left.width + right.width, left.height))
            image.paste(left, (0, 0))
            image.paste(right, (left.width, 0))
            return image
        array = self._next_render_array("sbs", None, None)
        return Image.fromarray(array, mode="RGB")

    def read_frame_array(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        annotate_eyes: bool = False,
    ) -> np.ndarray:
        if _cv2_encoder() is None:
            return np.asarray(
                self._render_frame_pil(
                    self._next_raw(),
                    layout,
                    max(16, int(eye_width)),
                    max(16, int(eye_height)),
                    annotate_eyes,
                ),
                dtype=np.uint8,
            )
        return self._next_render_array(
            layout,
            eye_width,
            eye_height,
            annotate_eyes,
        )

    def read_frame(
        self,
        layout: str,
        eye_width: int,
        eye_height: int,
        annotate_eyes: bool = False,
    ) -> Image.Image:
        width = max(16, int(eye_width))
        height = max(16, int(eye_height))
        if _cv2_encoder() is None:
            return self._render_frame_pil(
                self._next_raw(), layout, width, height, annotate_eyes
            )
        array = self._next_render_array(
            layout, width, height, annotate_eyes
        )
        return Image.fromarray(array, mode="RGB")

    def close(self) -> None:
        self._initial_raw = None
        self._last_frame_id = None
        self._slot_offsets = []
        self._eye_resize_buffer = None
        if self._mapping is not None:
            try:
                self._mapping.close()
            except Exception:
                pass
        self._mapping = None

def create_source(
    config: PhoneConfig,
    view_provider=None,
    capture_provider=None,
) -> VideoSource:
    if config.capture_source == "screen":
        return ScreenSource(config.capture_monitor, config.capture_region)
    if config.capture_source == "camera":
        return CameraSource(config.camera_index, config.width, config.height, config.fps)
    if config.capture_source == "openxr":
        return OpenXRCaptureSource(capture_provider)
    if config.capture_source == "steamvr":
        return SteamVRFrameSource()
    if config.capture_source == "game":
        from .game import StereoGameSource

        return StereoGameSource(
            config.layout,
            config.width,
            config.height,
            view_provider=view_provider,
        )
    return TestPatternSource(config.width, config.height, config.test_pattern)
