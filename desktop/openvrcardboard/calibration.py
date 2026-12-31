"""Camera intrinsics and camera-to-play-space helpers.

Marker tracking needs a pinhole camera model. When no calibration file exists we
fall back to a sensible pinhole estimate based on a horizontal field of view, so
the app still works out of the box. A proper calibration file removes the
biggest source of marker pose error.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .config import CameraConfig, _float_list, resolve_relative
from .fsutil import atomic_write_text
from .mathutil import (
    OPTICAL_TO_VIEW,
    camera_optical_to_play,
    multiply_many,
    normalize,
    rotate,
)

LOGGER = logging.getLogger(__name__)

# Generic centered pinhole intrinsics used until a real lens calibration is
# available. Most webcams and phone lenses sit near 60-70 degrees horizontal
# FOV; square pixels and a zero-distortion model keep depth estimates usable
# without inheriting another camera's calibration file.
DEFAULT_HORIZONTAL_FOV_DEG = 65.0


def _distortion_coefficients(distortion):
    """Return ``(k1, k2, p1, p2, k3, k4, k5, k6, rational)``.

    Matches OpenCV's 4/5 coefficient plumb-bob model and the 8 coefficient
    rational model used by marker projection.  Non-finite values are ignored
    rather than poisoning every projected pixel with NaNs.
    """
    values = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    count = int(values.size)
    k1 = float(values[0]) if count > 0 else 0.0
    k2 = float(values[1]) if count > 1 else 0.0
    p1 = float(values[2]) if count > 2 else 0.0
    p2 = float(values[3]) if count > 3 else 0.0
    k3 = float(values[4]) if count > 4 else 0.0
    rational = count >= 8
    k4 = float(values[5]) if rational else 0.0
    k5 = float(values[6]) if rational else 0.0
    k6 = float(values[7]) if rational else 0.0
    return (k1, k2, p1, p2, k3, k4, k5, k6, rational)


def _distort_normalized(x: float, y: float, coefficients):
    k1, k2, p1, p2, k3, k4, k5, k6, rational = coefficients
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    if rational:
        denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        if abs(denominator) < 1e-15 or not math.isfinite(denominator):
            return float("nan"), float("nan")
        radial /= denominator
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def _distort_normalized_jacobian(x: float, y: float, coefficients):
    k1, k2, p1, p2, k3, k4, k5, k6, rational = coefficients
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    numerator = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    d_numerator = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
    if rational:
        denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        if abs(denominator) < 1e-15 or not math.isfinite(denominator):
            nan = float("nan")
            return nan, nan, nan, nan, nan, nan
        d_denominator = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4
        radial = numerator / denominator
        d_radial = (
            d_numerator * denominator - numerator * d_denominator
        ) / (denominator * denominator)
    else:
        radial = numerator
        d_radial = d_numerator
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    j00 = radial + 2.0 * x * x * d_radial + 2.0 * p1 * y + 6.0 * p2 * x
    j01 = 2.0 * x * y * d_radial + 2.0 * p1 * x + 2.0 * p2 * y
    j10 = j01
    j11 = radial + 2.0 * y * y * d_radial + 6.0 * p1 * y + 2.0 * p2 * x
    return xd, yd, j00, j01, j10, j11


def _undistort_normalized(xd: float, yd: float, coefficients):
    """Invert the distortion model with residual-checked Newton iterations.

    Strong lens distortion can create folds near or beyond the image border.
    Returning the final iterate unconditionally can jump into such a fold even
    when the residual is huge, so keep the best finite iterate and only accept
    it when it actually improves on the input.
    """
    x = float(xd)
    y = float(yd)
    isfinite = math.isfinite
    if not (isfinite(x) and isfinite(y)):
        return xd, yd
    k1, k2, p1, p2, k3, k4, k5, k6, rational = coefficients
    best_x, best_y = x, y
    best_error = float("inf")

    # Inline the distortion and Jacobian evaluation: this runs for every
    # unprojected landmark on distorted cameras, where the Python call and
    # tuple allocations of the generic helpers dominated the Newton loop.
    # Arithmetic order is kept identical to ``_distort_normalized`` and
    # ``_distort_normalized_jacobian`` so results remain bit-for-bit equal.
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    finite_residual = True
    if rational:
        denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        if abs(denominator) < 1e-15 or not isfinite(denominator):
            finite_residual = False
        else:
            radial /= denominator
    if finite_residual:
        fx = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        fy = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        if isfinite(fx) and isfinite(fy):
            error_x = fx - xd
            error_y = fy - yd
            if isfinite(error_x) and isfinite(error_y):
                best_error = max(abs(error_x), abs(error_y))
                if best_error <= 1e-12:
                    return best_x, best_y

    for _ in range(16):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        numerator = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        d_numerator = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
        if rational:
            denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
            if abs(denominator) < 1e-15 or not isfinite(denominator):
                break
            d_denominator = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4
            radial = numerator / denominator
            d_radial = (
                d_numerator * denominator - numerator * d_denominator
            ) / (denominator * denominator)
        else:
            radial = numerator
            d_radial = d_numerator
        fx = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        fy = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        j00 = radial + 2.0 * x * x * d_radial + 2.0 * p1 * y + 6.0 * p2 * x
        j01 = 2.0 * x * y * d_radial + 2.0 * p1 * x + 2.0 * p2 * y
        j10 = j01
        j11 = radial + 2.0 * y * y * d_radial + 6.0 * p1 * y + 2.0 * p2 * x
        if not (
            isfinite(fx)
            and isfinite(fy)
            and isfinite(j00)
            and isfinite(j01)
            and isfinite(j10)
            and isfinite(j11)
        ):
            break
        error_x = fx - xd
        error_y = fy - yd
        error = max(abs(error_x), abs(error_y))
        if error < best_error:
            best_x, best_y, best_error = x, y, error
        if error <= 1e-12:
            return best_x, best_y
        determinant = j00 * j11 - j01 * j10
        if not isfinite(determinant) or abs(determinant) < 1e-15:
            break
        step_x = (j11 * error_x - j01 * error_y) / determinant
        step_y = (-j10 * error_x + j00 * error_y) / determinant
        next_x = x - step_x
        next_y = y - step_y
        if not (isfinite(next_x) and isfinite(next_y)):
            break
        x, y = next_x, next_y

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    finite_residual = True
    if rational:
        denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        if abs(denominator) < 1e-15 or not isfinite(denominator):
            finite_residual = False
        else:
            radial /= denominator
    if finite_residual:
        fx = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        fy = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        if isfinite(fx) and isfinite(fy):
            error_x = fx - xd
            error_y = fy - yd
            if isfinite(error_x) and isfinite(error_y):
                error = max(abs(error_x), abs(error_y))
                if error < best_error:
                    return x, y
    return best_x, best_y


_MAX_FOCAL_ASPECT_RATIO = 2.0
_MAX_TANGENTIAL_DISTORTION = 0.25
_MAX_RADIAL_DISTORTION = 5.0


def _calibration_problem(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    distortion: np.ndarray,
) -> str:
    """Return why intrinsics look unusable, or ``""`` when plausible.

    A checkerboard run with mismatched object/image point ordering (or a hand
    edited file) can produce finite but wildly anisotropic focal lengths,
    far-off principal points or huge tangential distortion.  Feeding such a
    model into PnP makes every board estimate fail even though the markers are
    detected perfectly, so reject it and let callers fall back to the estimated
    pinhole model with a visible warning.
    """
    if not all(math.isfinite(value) for value in (fx, fy, cx, cy)):
        return "camera intrinsics contain non-finite values"
    if fx <= 0.0 or fy <= 0.0:
        return f"focal lengths must be positive (got fx={fx:g}, fy={fy:g})"
    if distortion.size and not np.all(np.isfinite(distortion)):
        return "distortion coefficients contain non-finite values"
    aspect = fx / fy
    if aspect < 1.0 / _MAX_FOCAL_ASPECT_RATIO or aspect > _MAX_FOCAL_ASPECT_RATIO:
        return (
            f"implausible focal length aspect ratio fx/fy={aspect:.3g} "
            f"(fx={fx:g}, fy={fy:g})"
        )
    # A pinhole lens with a 10-150 degree field of view has fx/width
    # between ~0.13 and ~5.7; keep a generous margin so unusual optics are
    # still accepted while degenerate calibrations are rejected.
    fx_ratio = fx / float(width)
    fy_ratio = fy / float(height)
    if not (0.05 <= fx_ratio <= 10.0 and 0.05 <= fy_ratio <= 10.0):
        return (
            f"focal lengths fx={fx:g}, fy={fy:g} are implausible for "
            f"{width}x{height} (fx/width={fx_ratio:.3g}, "
            f"fy/height={fy_ratio:.3g})"
        )
    if not (
        -0.25 * width <= cx <= 1.25 * width
        and -0.25 * height <= cy <= 1.25 * height
    ):
        return (
            f"principal point ({cx:g}, {cy:g}) lies outside "
            f"the {width}x{height} image"
        )
    k1, k2, p1, p2, k3, k4, k5, k6, _rational = _distortion_coefficients(
        distortion
    )
    tangential = max(abs(p1), abs(p2))
    if tangential > _MAX_TANGENTIAL_DISTORTION:
        return (
            f"implausible tangential distortion p1={p1:g}, p2={p2:g} "
            f"(limit {_MAX_TANGENTIAL_DISTORTION:g})"
        )
    radial = max(abs(k1), abs(k2), abs(k3), abs(k4), abs(k5), abs(k6))
    if radial > _MAX_RADIAL_DISTORTION:
        return (
            f"implausible radial distortion {radial:g} "
            f"(limit {_MAX_RADIAL_DISTORTION:g})"
        )
    return ""


@dataclass(slots=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: np.ndarray = field(
        default_factory=lambda: np.zeros(5, dtype=np.float64)
    )
    _matrix: np.ndarray = field(init=False, repr=False, compare=False)
    _coefficients: tuple = field(init=False, repr=False, compare=False)
    _has_distortion: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        try:
            self.width = int(self.width)
            self.height = int(self.height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("calibration dimensions must be integers") from exc
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"invalid calibration dimensions {self.width}x{self.height}"
            )
        try:
            self.fx = float(self.fx)
            self.fy = float(self.fy)
            self.cx = float(self.cx)
            self.cy = float(self.cy)
            self.distortion = np.asarray(
                self.distortion, dtype=np.float64
            ).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("calibration intrinsics must be numeric") from exc
        if self.distortion.size < 5:
            padded = np.zeros(5, dtype=np.float64)
            padded[: self.distortion.size] = self.distortion
            self.distortion = padded
        problem = _calibration_problem(
            self.width,
            self.height,
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            self.distortion,
        )
        if problem:
            raise ValueError(problem)
        self._matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._coefficients = _distortion_coefficients(self.distortion)
        self._has_distortion = any(self._coefficients[:8])

    @classmethod
    def estimate(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float = DEFAULT_HORIZONTAL_FOV_DEG,
    ) -> "CameraModel":
        """Build the default pinhole model for an uncalibrated camera."""
        width = max(1, int(width))
        height = max(1, int(height))
        fov = max(10.0, min(150.0, float(horizontal_fov_deg)))
        fx = (width * 0.5) / math.tan(math.radians(fov) * 0.5)
        return cls(width, height, fx, fx, width * 0.5, height * 0.5)

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix

    @property
    def has_distortion(self) -> bool:
        """Whether the lens model has any non-zero distortion coefficient."""
        return self._has_distortion

    def scaled(self, width: int, height: int) -> "CameraModel":
        width = max(1, int(width))
        height = max(1, int(height))
        if width == self.width and height == self.height:
            return self
        sx = width / float(self.width)
        sy = height / float(self.height)
        return CameraModel(
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            distortion=self.distortion.copy(),
        )

    def unproject(self, u: float, v: float, depth: float) -> np.ndarray:
        """Unproject a pixel at a given optical depth (metres, +Z forward).

        When calibration distortion is present the pixel is first undistorted
        back to a normalized ray so landmark geometry uses the same camera
        model as marker PnP.
        """
        depth = float(depth)
        if not math.isfinite(depth) or depth < 1e-4:
            depth = 1e-4
        xd = (float(u) - self.cx) / self.fx
        yd = (float(v) - self.cy) / self.fy
        if self._has_distortion:
            x, y = _undistort_normalized(xd, yd, self._coefficients)
        else:
            x, y = xd, yd
        return np.array([x * depth, y * depth, depth], dtype=np.float64)

    def project(self, point) -> tuple[float, float]:
        point = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(point)):
            return (float("nan"), float("nan"))
        z = float(point[2])
        if abs(z) < 1e-9:
            return (float("nan"), float("nan"))
        x = float(point[0]) / z
        y = float(point[1]) / z
        if self._has_distortion:
            x, y = _distort_normalized(x, y, self._coefficients)
        if not (math.isfinite(x) and math.isfinite(y)):
            return (float("nan"), float("nan"))
        u = self.fx * x + self.cx
        v = self.fy * y + self.cy
        return (float(u), float(v))

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "camera_matrix": self.matrix.tolist(),
            "distortion_coefficients": self.distortion.tolist(),
        }

    @classmethod
    def from_dict(cls, values: dict) -> "CameraModel":
        if not isinstance(values, dict):
            raise ValueError("calibration root is not an object")
        raw_width = values.get("width")
        raw_height = values.get("height")
        if raw_width is None or raw_height is None:
            raise ValueError("calibration must specify both width and height")
        try:
            width = int(raw_width)
            height = int(raw_height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "calibration dimensions must be integers"
            ) from exc
        if width <= 0 or height <= 0:
            raise ValueError(
                f"invalid calibration dimensions {width}x{height}"
            )
        matrix = values.get("camera_matrix")
        if matrix is not None:
            try:
                matrix = np.asarray(matrix, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("camera_matrix must be numeric") from exc
            if matrix.shape != (3, 3):
                raise ValueError("camera_matrix must be 3x3")
            if not np.all(np.isfinite(matrix)):
                raise ValueError("camera_matrix contains non-finite values")
            # The runtime camera model is a zero-skew pinhole camera. Accepting
            # unsupported matrix terms would silently load different
            # intrinsics than the file says.
            if (
                abs(matrix[0, 1]) > 1e-6
                or abs(matrix[1, 0]) > 1e-6
                or abs(matrix[2, 0]) > 1e-9
                or abs(matrix[2, 1]) > 1e-9
                or abs(matrix[2, 2] - 1.0) > 1e-6
            ):
                raise ValueError(
                    "camera_matrix is not a supported zero-skew pinhole model"
                )
            fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
            cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
        else:
            try:
                fx = float(values["fx"])
                fy = float(values.get("fy", fx))
                cx = float(values["cx"])
                cy = float(values["cy"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("calibration intrinsics must be numeric") from exc
        distortion = values.get("distortion_coefficients", values.get("distortion", []))
        try:
            distortion_array = np.asarray(distortion, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "distortion coefficients must be numeric"
            ) from exc
        return cls(width, height, fx, fy, cx, cy, distortion_array)

    def save(self, path: str | Path) -> Path:
        target = Path(path).expanduser()
        return atomic_write_text(
            target, json.dumps(self.to_dict(), indent=2) + "\n"
        )

    @classmethod
    def load(cls, path: str | Path, width: int, height: int) -> "CameraModel":
        values = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("calibration root is not an object")
        return cls.from_dict(values).scaled(width, height)


CALIBRATION_STORE_VERSION = 1


class CameraCalibrationStore:
    """Persist intrinsics keyed by a stable camera identifier.

    Phone cameras come and go and their Camera2 IDs are only meaningful on
    one device, so a single calibration file would make one phone overwrite
    another. This store keeps a JSON object per ``camera_key`` (the Android
    app reports the device and camera ID). Entries are merged and replaced
    atomically, and a corrupt file is moved aside before a new calibration is
    written instead of being silently overwritten.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()
        self._entries: dict[str, dict] = {}
        self._parsed_models: dict[str, CameraModel] = {}
        self._scaled_models: dict[tuple[str, int, int], CameraModel] = {}
        self._signature: Optional[tuple[int, int, int, int]] = None
        self._loaded = False
        self._revision = 0
        self._parse_error = ""
        self._read_error: Optional[OSError] = None

    @property
    def revision(self) -> int:
        """Monotonic counter that changes when the store content changes."""
        with self._lock:
            self._refresh_locked()
            return self._revision

    def get(
        self, camera_key: str, width: int, height: int
    ) -> Optional[CameraModel]:
        """Return the calibration for ``camera_key`` scaled to the frame.

        Parsed and scaled models are cached until the store changes, so the
        live UI and tracking loop do not rebuild intrinsics on every sample.
        """
        if not camera_key:
            return None
        key = str(camera_key)
        with self._lock:
            self._refresh_locked()
            entry = self._entries.get(key)
            if entry is None:
                return None
            model = self._parsed_models.get(key)
            if model is None:
                try:
                    model = CameraModel.from_dict(entry)
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    LOGGER.warning(
                        "ignoring invalid calibration for %s in %s: %s",
                        camera_key,
                        self.path,
                        exc,
                    )
                    return None
                self._parsed_models[key] = model
            cache_key = (key, int(width), int(height))
            scaled = self._scaled_models.get(cache_key)
            if scaled is None:
                scaled = model.scaled(width, height)
                self._scaled_models[cache_key] = scaled
            return scaled

    def count(self) -> int:
        """Number of stored phone-camera calibrations."""
        with self._lock:
            self._refresh_locked()
            return len(self._entries)

    def save(
        self,
        camera_key: str,
        model: CameraModel,
        name: str = "",
    ) -> Path:
        """Store one camera's calibration without disturbing the others."""
        key = str(camera_key or "").strip()
        if not key:
            raise ValueError("camera key is empty")
        with self._lock:
            self._refresh_locked()
            if self._read_error is not None and self.path.exists():
                raise self._read_error
            if self._parse_error and self.path.exists():
                self._backup_corrupt_locked()
            entry = model.to_dict()
            entry["camera_key"] = key
            entry["name"] = str(name or "").strip()
            entry["saved_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            previous = self._entries.get(key)
            self._entries[key] = entry
            try:
                self._write_locked()
            except Exception:
                if previous is None:
                    self._entries.pop(key, None)
                else:
                    self._entries[key] = previous
                raise
            self._parsed_models.clear()
            self._scaled_models.clear()
            self._revision += 1
            return self.path

    def _stat_signature(self) -> Optional[tuple[int, int, int, int]]:
        try:
            info = self.path.stat()
        except OSError:
            return None
        return (
            int(info.st_mtime_ns),
            int(info.st_ctime_ns),
            int(info.st_size),
            int(info.st_ino),
        )

    def _refresh_locked(self) -> None:
        signature = self._stat_signature()
        if signature is None:
            self._parse_error = ""
            self._read_error = None
            if self._loaded and self._signature is not None:
                self._entries = {}
                self._parsed_models.clear()
                self._scaled_models.clear()
                self._signature = None
                self._revision += 1
            self._loaded = True
            return
        if self._loaded and signature == self._signature:
            return
        self._load_locked(signature)

    def _record_corrupt_locked(
        self, message: str, signature: tuple[int, int, int, int]
    ) -> None:
        self._read_error = None
        self._parse_error = message
        LOGGER.warning("%s", message)
        self._entries = {}
        self._parsed_models.clear()
        self._scaled_models.clear()
        self._signature = signature
        self._loaded = True
        self._revision += 1

    def _record_read_error_locked(self, exc: OSError) -> None:
        message = f"could not read {self.path}: {exc}"
        if self._read_error is None or str(self._read_error) != str(exc):
            LOGGER.warning("%s", message)
        self._read_error = exc
        self._parse_error = ""
        self._parsed_models.clear()
        self._scaled_models.clear()
        # Do not cache the stat signature: the next access retries the read so
        # a transient failure cannot hide the file or lead a later save to
        # treat it as corrupt and move it aside.
        self._signature = None
        if self._entries:
            self._entries = {}
            self._revision += 1

    def _load_locked(self, signature: tuple[int, int, int, int]) -> None:
        self._parsed_models.clear()
        self._scaled_models.clear()
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            self._record_read_error_locked(exc)
            return
        except UnicodeError as exc:
            self._record_corrupt_locked(
                f"could not decode {self.path}: {exc}", signature
            )
            return
        self._read_error = None
        try:
            values = json.loads(text)
        except ValueError as exc:
            self._record_corrupt_locked(
                f"could not parse {self.path}: {exc}", signature
            )
            return
        if not isinstance(values, dict):
            self._record_corrupt_locked(
                f"calibration store root is not an object: {self.path}",
                signature,
            )
            return
        try:
            version = int(values.get("version", CALIBRATION_STORE_VERSION))
        except (TypeError, ValueError, OverflowError):
            version = 0
        if version != CALIBRATION_STORE_VERSION:
            self._record_corrupt_locked(
                f"unsupported calibration store version {version} in {self.path}",
                signature,
            )
            return
        cameras = values.get("cameras", {})
        entries: dict[str, dict] = {}
        parsed: dict[str, CameraModel] = {}
        if isinstance(cameras, dict):
            for key, entry in cameras.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    model = CameraModel.from_dict(entry)
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    LOGGER.warning(
                        "ignoring invalid calibration for %s in %s: %s",
                        key,
                        self.path,
                        exc,
                    )
                    continue
                entries[str(key)] = dict(entry)
                parsed[str(key)] = model
        self._entries = entries
        self._parsed_models = parsed
        self._parse_error = ""
        self._signature = signature
        self._loaded = True
        self._revision += 1

    def _backup_corrupt_locked(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        stem = f"{self.path.name}.corrupt-{stamp}"
        backup: Optional[Path] = None
        try:
            for attempt in range(1000):
                candidate = self.path.with_name(
                    stem if attempt == 0 else f"{stem}-{attempt}"
                )
                try:
                    fd = os.open(
                        candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                    )
                except FileExistsError:
                    continue
                os.close(fd)
                backup = candidate
                break
            if backup is None:
                raise OSError("could not choose a unique backup filename")
            os.replace(self.path, backup)
            LOGGER.warning(
                "moved unreadable calibration store %s to %s", self.path, backup
            )
        except OSError as exc:
            if backup is not None:
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    pass
            LOGGER.warning(
                "could not back up unreadable calibration store %s: %s",
                self.path,
                exc,
            )
        self._entries = {}
        self._parsed_models.clear()
        self._scaled_models.clear()
        self._parse_error = ""
        self._read_error = None
        self._signature = None

    def _write_locked(self) -> None:
        payload = {
            "version": CALIBRATION_STORE_VERSION,
            "cameras": self._entries,
        }
        atomic_write_text(
            self.path, json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        self._signature = self._stat_signature()
        self._loaded = True
        self._parse_error = ""
        self._read_error = None


def camera_model_for_config(
    config: CameraConfig, base_dir: Path
) -> tuple[CameraModel, list[str]]:
    """Load ``config.calibration_file`` or estimate intrinsics."""
    warnings: list[str] = []
    if getattr(config, "source", "webcam") == "synthetic":
        # The synthetic scene uses exactly the estimated pinhole model, so a
        # real camera calibration would only add error.
        return CameraModel.estimate(
            config.width, config.height, config.horizontal_fov_deg
        ), warnings
    path = resolve_relative(config.calibration_file, base_dir)
    if path.exists():
        try:
            model = CameraModel.load(path, config.width, config.height)
            LOGGER.info("loaded camera calibration from %s", path)
            return model, warnings
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            warnings.append(
                f"camera calibration {path} unusable ({exc}); using default "
                f"{config.horizontal_fov_deg:g}° pinhole calibration"
            )
            LOGGER.info(
                "camera calibration %s unusable (%s); using default "
                f"{config.horizontal_fov_deg:g}° pinhole calibration",
                path,
                exc,
            )
    else:
        warnings.append(
            f"camera calibration {path} not found; using default "
            f"{config.horizontal_fov_deg:g}° pinhole calibration"
        )
    model = CameraModel.estimate(
        config.width, config.height, config.horizontal_fov_deg
    )
    return model, warnings


def camera_pose(config: CameraConfig) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(
        _float_list(config.position, 3, [0.0, 1.5, -1.5]), dtype=np.float64
    )
    rotation = normalize(
        _float_list(config.rotation, 4, [0.0, 1.0, 0.0, 0.0])
    )
    return position, rotation


def checkerboard_object_points(
    cols: int, rows: int, square_mm: float
) -> np.ndarray:
    """3D coordinates of a chessboard's inner corners, in millimetres.

    The board lies on the z=0 plane with the first corner at the origin, so
    calibration is independent of where the board is in the camera view.
    """
    cols = max(2, int(cols))
    rows = max(2, int(rows))
    square_mm = max(0.1, float(square_mm))
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    # OpenCV reports chessboard corners row by row: the column index changes
    # fastest and the row index changes slowest.  ``np.mgrid[0:cols, 0:rows]``
    # has shape (2, cols, rows), so transpose it before flattening; the old
    # reshape(2, -1).T produced column-major points and corrupted every
    # calibration solved by the desktop wizard.
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] = grid * square_mm
    return points


@dataclass(frozen=True, slots=True)
class CalibrationCoverage:
    """Summary of how widely a set of chessboard views covers the image.

    ``zones`` is a row-major 3x3 occupancy grid for chessboard centres.
    ``tilt_directions`` counts distinct non-frontal board orientations from
    edge-length convergence, and ``min_scale``/``max_scale`` bound the board's
    geometric-mean size as a fraction of the image dimensions.  The wizard uses
    these values to suggest the next useful view instead of only counting
    captures.
    """

    zones: tuple[bool, ...]
    tilt_directions: int
    min_scale: float
    max_scale: float

    @property
    def zone_count(self) -> int:
        return sum(1 for occupied in self.zones if occupied)


_CALIBRATION_GRID = 3
_CALIBRATION_TILT_LOG_RATIO = 0.08


def assess_calibration_coverage(
    views: list[np.ndarray],
    image_size: tuple[int, int],
    cols: int,
    rows: int,
) -> CalibrationCoverage:
    """Summarize image-zone, tilt and scale spread of captured board views."""
    width, height = (max(1, int(value)) for value in image_size)
    cols = max(2, int(cols))
    rows = max(2, int(rows))
    expected = cols * rows
    occupied = [False] * (_CALIBRATION_GRID * _CALIBRATION_GRID)
    tilt_directions: set[tuple[int, int]] = set()
    scales: list[float] = []
    for view in views:
        try:
            points = np.asarray(view, dtype=np.float64).reshape(-1, 2)
        except (TypeError, ValueError, OverflowError):
            continue
        if points.shape[0] < expected:
            continue
        finite = np.isfinite(points).all(axis=1)
        if not bool(finite.all()):
            continue
        center_x = float(points[:, 0].mean()) / width
        center_y = float(points[:, 1].mean()) / height
        center_x = min(max(center_x, 0.0), 0.999999)
        center_y = min(max(center_y, 0.0), 0.999999)
        column = min(_CALIBRATION_GRID - 1, int(center_x * _CALIBRATION_GRID))
        row = min(_CALIBRATION_GRID - 1, int(center_y * _CALIBRATION_GRID))
        occupied[row * _CALIBRATION_GRID + column] = True

        span_x = float(points[:, 0].max() - points[:, 0].min()) / width
        span_y = float(points[:, 1].max() - points[:, 1].min()) / height
        if span_x > 0.0 and span_y > 0.0:
            scales.append(math.sqrt(span_x * span_y))

        top_left = points[0]
        top_right = points[cols - 1]
        bottom_left = points[(rows - 1) * cols]
        bottom_right = points[-1]
        top = float(np.linalg.norm(top_right - top_left))
        bottom = float(np.linalg.norm(bottom_right - bottom_left))
        left = float(np.linalg.norm(bottom_left - top_left))
        right = float(np.linalg.norm(bottom_right - top_right))
        if min(top, bottom, left, right) <= 1e-9:
            continue
        horizontal = math.log(top / bottom)
        vertical = math.log(left / right)
        if max(abs(horizontal), abs(vertical)) < _CALIBRATION_TILT_LOG_RATIO:
            continue
        horizontal_sign = (
            0
            if abs(horizontal) < _CALIBRATION_TILT_LOG_RATIO
            else (1 if horizontal > 0 else -1)
        )
        vertical_sign = (
            0
            if abs(vertical) < _CALIBRATION_TILT_LOG_RATIO
            else (1 if vertical > 0 else -1)
        )
        tilt_directions.add((horizontal_sign, vertical_sign))
    return CalibrationCoverage(
        zones=tuple(occupied),
        tilt_directions=len(tilt_directions),
        min_scale=min(scales) if scales else 0.0,
        max_scale=max(scales) if scales else 0.0,
    )


_CHESSBOARD_LIVE_MAX_SIDE = 640
_CHESSBOARD_REFINE_WINDOW = (7, 7)


def _detect_symmetric_chessboard(cv2, image, pattern, flags) -> Optional[np.ndarray]:
    try:
        found, corners = cv2.findChessboardCornersSB(
            image, pattern, flags=flags
        )
    except Exception:
        return None
    if not found or corners is None:
        return None
    return np.asarray(corners, dtype=np.float32)


def _scaled_detection_image(
    cv2, image: np.ndarray
) -> tuple[np.ndarray, float, float]:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= _CHESSBOARD_LIVE_MAX_SIDE:
        return image, 1.0, 1.0
    scale = _CHESSBOARD_LIVE_MAX_SIDE / float(longest)
    scaled_width = max(1, int(round(width * scale)))
    scaled_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        image,
        (scaled_width, scaled_height),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scaled_width / float(width), scaled_height / float(height)


def _refine_chessboard_corners(cv2, image, corners) -> np.ndarray:
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )
    corners = np.ascontiguousarray(corners, dtype=np.float32)
    try:
        refined = cv2.cornerSubPix(
            image,
            corners,
            _CHESSBOARD_REFINE_WINDOW,
            (-1, -1),
            criteria,
        )
    except Exception:
        return corners
    if refined is None:
        return corners
    return np.ascontiguousarray(refined, dtype=np.float32)


def detect_chessboard(
    gray: np.ndarray,
    cols: int,
    rows: int,
    *,
    accurate: bool = False,
) -> Optional[np.ndarray]:
    """Find chessboard inner corners, with sub-pixel refinement when possible.

    Returns an ``(N, 1, 2)`` float32 array or ``None``. The symmetric pattern
    detector is preferred because it is much less sensitive to motion blur and
    uneven lighting than the standard corner detector. Live preview frames
    (``accurate=False``) run pattern detection on a copy capped at 640 px on
    the long side and refine the scaled-back corners with ``cornerSubPix`` on
    the full-resolution image, falling back to full-resolution pattern
    detection when the small board is not found. That is about 4x faster on
    1280x720 while giving the same sub-pixel corner accuracy. Pass
    ``accurate=True`` for captures to search the full-resolution frame
    directly, still with ``cornerSubPix`` rather than OpenCV's much slower
    symmetric-detector accuracy pass.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("camera calibration needs the 'opencv-python' package") from exc
    pattern = (max(2, int(cols)), max(2, int(rows)))
    image = np.asarray(gray)
    if image.ndim != 2 or image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    expected = pattern[0] * pattern[1]
    corners = None
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = (
            getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0)
            | getattr(cv2, "CALIB_CB_NORMALIZE_IMAGE", 0)
        )
        if not accurate:
            resized, scale_x, scale_y = _scaled_detection_image(cv2, image)
            if resized is not image:
                corners = _detect_symmetric_chessboard(
                    cv2, resized, pattern, flags
                )
                if corners is not None and corners.size == expected * 2:
                    mapped = corners.reshape(-1, 2).copy()
                    mapped[:, 0] /= scale_x
                    mapped[:, 1] /= scale_y
                    corners = mapped.reshape(-1, 1, 2)
                else:
                    corners = None
        if corners is None:
            corners = _detect_symmetric_chessboard(
                cv2, image, pattern, flags
            )
    if corners is None:
        found, corners = cv2.findChessboardCorners(
            image,
            pattern,
            flags=(
                cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK
            ),
        )
        if not found or corners is None:
            return None
        corners = np.asarray(corners, dtype=np.float32)
    if corners.size != expected * 2:
        return None
    corners = _refine_chessboard_corners(
        cv2, image, corners.reshape(-1, 1, 2)
    )
    if corners.size != expected * 2:
        return None
    return corners.reshape(-1, 1, 2)


_OUTLIER_MIN_ERROR_PX = 2.0
_OUTLIER_MEDIAN_FACTOR = 4.0


class CalibrationResult(tuple):
    """Tuple-compatible ``(model, rms_error_px, errors)`` solve result.

    The extra ``rejected_indices`` attribute records outlier views that were
    excluded from the intrinsic solve.  ``errors`` still contains one RMS
    reprojection error per input view, in input order, so callers can diagnose
    which captures were ignored without changing the historical 3-tuple API.
    """

    rejected_indices: tuple[int, ...]

    def __new__(
        cls,
        model: CameraModel,
        rms_error: float,
        errors: np.ndarray,
        *,
        rejected_indices: tuple[int, ...] = (),
    ) -> "CalibrationResult":
        result = super().__new__(cls, (model, rms_error, errors))
        result.rejected_indices = tuple(rejected_indices)
        return result


def _projection_errors(
    cv2,
    object_views: list[np.ndarray],
    image_views: list[np.ndarray],
    indices: list[int],
    matrix: np.ndarray,
    distortion: np.ndarray,
    rvecs,
    tvecs,
) -> dict[int, float]:
    errors: dict[int, float] = {}
    for local, index in enumerate(indices):
        projected, _ = cv2.projectPoints(
            object_views[index],
            rvecs[local],
            tvecs[local],
            matrix,
            distortion,
        )
        difference = projected.reshape(-1, 2) - image_views[index].reshape(-1, 2)
        errors[index] = float(
            np.sqrt(np.mean(np.sum(difference * difference, axis=1)))
        )
    return errors


def _rejected_view_error(
    cv2,
    object_view: np.ndarray,
    image_view: np.ndarray,
    matrix: np.ndarray,
    distortion: np.ndarray,
    fallback: float,
) -> float:
    try:
        solved, rvec, tvec = cv2.solvePnP(
            np.asarray(object_view, dtype=np.float64),
            np.asarray(image_view, dtype=np.float64),
            matrix,
            distortion,
        )
        if solved:
            projected, _ = cv2.projectPoints(
                object_view, rvec, tvec, matrix, distortion
            )
            difference = projected.reshape(-1, 2) - image_view.reshape(-1, 2)
            error = float(
                np.sqrt(np.mean(np.sum(difference * difference, axis=1)))
            )
            if math.isfinite(error):
                return error
    except Exception as exc:
        LOGGER.debug("could not evaluate rejected calibration view: %s", exc)
    return float(fallback)


def calibrate_camera_views(
    views: list[np.ndarray],
    image_size: tuple[int, int],
    cols: int,
    rows: int,
    square_mm: float,
) -> CalibrationResult:
    """Calibrate intrinsics from chessboard corner views.

    Returns a tuple-compatible ``(model, rms_error_px, per_view_errors)``
    result with an extra ``rejected_indices`` attribute. At least three views
    are required; the wizard normally asks for twelve. When more than three
    views are supplied, a view with a grossly larger reprojection error than
    the other views is excluded iteratively so one blurry capture cannot skew
    the intrinsics. The final ``rms_error_px`` covers the views actually used
    while ``per_view_errors`` still has one entry per input view.
    """
    if len(views) < 3:
        raise ValueError("at least three chessboard views are required")
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("camera calibration needs the 'opencv-python' package") from exc
    width, height = (max(1, int(value)) for value in image_size)
    object_points = checkerboard_object_points(cols, rows, square_mm)
    object_views = [object_points.copy() for _ in views]
    image_views = [
        np.asarray(view, dtype=np.float32).reshape(-1, 1, 2) for view in views
    ]
    calibration_flags = (
        cv2.CALIB_FIX_K3 if hasattr(cv2, "CALIB_FIX_K3") else 0
    )
    active = list(range(len(views)))
    rejected: list[int] = []
    error_history: dict[int, float] = {}
    while True:
        rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
            [object_views[index] for index in active],
            [image_views[index] for index in active],
            (width, height),
            None,
            None,
            flags=calibration_flags,
        )
        matrix = np.asarray(matrix, dtype=np.float64)
        distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
        active_errors = _projection_errors(
            cv2,
            object_views,
            image_views,
            active,
            matrix,
            distortion,
            rvecs,
            tvecs,
        )
        error_history.update(active_errors)
        if len(active) > 3:
            values = np.asarray(
                [active_errors[index] for index in active], dtype=np.float64
            )
            median = float(np.median(values))
            threshold = max(
                _OUTLIER_MIN_ERROR_PX,
                median * _OUTLIER_MEDIAN_FACTOR,
            )
            worst_position = int(np.argmax(values))
            worst = float(values[worst_position])
            if math.isfinite(worst) and worst >= threshold:
                rejected.append(active.pop(worst_position))
                continue
        break

    all_errors = np.asarray(
        [
            active_errors[index]
            if index in active_errors
            else _rejected_view_error(
                cv2,
                object_views[index],
                image_views[index],
                matrix,
                distortion,
                error_history.get(index, 0.0),
            )
            for index in range(len(image_views))
        ],
        dtype=np.float64,
    )
    model = CameraModel(
        width=width,
        height=height,
        fx=float(matrix[0, 0]),
        fy=float(matrix[1, 1]),
        cx=float(matrix[0, 2]),
        cy=float(matrix[1, 2]),
        distortion=distortion,
    )
    return CalibrationResult(
        model,
        float(rms),
        all_errors,
        rejected_indices=tuple(sorted(rejected)),
    )


def optical_point_to_play(
    camera_position, camera_rotation, optical_point
) -> np.ndarray:
    position, _ = camera_optical_to_play(
        camera_position,
        camera_rotation,
        optical_point,
        (0.0, 0.0, 0.0, 1.0),
    )
    return position


def optical_pose_to_play(
    camera_position, camera_rotation, optical_position, optical_rotation
):
    return camera_optical_to_play(
        camera_position, camera_rotation, optical_position, optical_rotation
    )


def local_point_from_pixel(
    model: CameraModel,
    camera_position,
    camera_rotation,
    u: float,
    v: float,
    depth: float,
) -> np.ndarray:
    optical = model.unproject(u, v, depth)
    return optical_point_to_play(camera_position, camera_rotation, optical)


def direction_from_pixel(
    model: CameraModel, camera_rotation, u: float, v: float
) -> np.ndarray:
    """Unit direction in play space for a pixel ray (distortion-aware)."""
    optical = model.unproject(u, v, 1.0)
    x = float(optical[0])
    y = float(optical[1])
    z = float(optical[2])
    # math.hypot avoids the intermediate overflow of a dot-product norm for
    # extreme out-of-frame pixels and keeps the result a real unit vector.
    length = math.hypot(x, y, z)
    if not math.isfinite(length) or length < 1e-12:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    optical = np.array([x / length, y / length, z / length], dtype=np.float64)
    rotation = multiply_many(normalize(camera_rotation), OPTICAL_TO_VIEW)
    return rotate(rotation, optical)
