"""Rigid five-marker boards and board-level pose estimation.

A board is a flat, rigid plate carrying one large central ArUco marker and four
smaller peripheral markers.  All markers are measured in a single board frame
(``+X`` right, ``+Y`` up, ``+Z`` out of the printed face), so every visible
marker contributes corners to *one* PnP problem.  Solving and averaging five
independent marker poses is deliberately not supported: that approach throws
away the rigid geometry that makes a board accurate.

The default layout is 200 x 112 mm with an 80 mm central marker and 40 mm
peripheral markers at ``x = +/-70 mm`` and ``y = +/-26 mm``.  The four small
markers give a 180 mm horizontal baseline, the central marker keeps the board
usable when the periphery is occluded, and the 12 mm gap between the peripheral
pairs leaves a full 3x3-marker module of white quiet zone at the default
marker size.  Three boards carry the fifteen codes of the custom 3x3
dictionary; body trackers are MediaPipe-only and do not use markers.

OpenCV is imported lazily so configuration, UI and tests that do not need a
camera can still import this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

try:
    from . import _native  # type: ignore[attr-defined]
except Exception:  # optional native extension; pure Python remains the fallback
    _native = None

from .calibration import CameraModel
from .config import (
    DEFAULT_BOARD_CENTRAL_M,
    DEFAULT_BOARD_HEIGHT_M,
    DEFAULT_BOARD_PERIPHERAL_M,
    DEFAULT_BOARD_PERIPHERAL_X_M,
    DEFAULT_BOARD_PERIPHERAL_Y_M,
    DEFAULT_BOARD_WIDTH_M,
)
from .mathutil import conjugate, multiply, normalize, rotate, to_matrix

# ---------------------------------------------------------------------------
# Default physical layout
# ---------------------------------------------------------------------------
BOARD_WIDTH_M = DEFAULT_BOARD_WIDTH_M
BOARD_HEIGHT_M = DEFAULT_BOARD_HEIGHT_M
CENTRAL_MARKER_M = DEFAULT_BOARD_CENTRAL_M
PERIPHERAL_MARKER_M = DEFAULT_BOARD_PERIPHERAL_M
PERIPHERAL_X_M = DEFAULT_BOARD_PERIPHERAL_X_M
PERIPHERAL_Y_M = DEFAULT_BOARD_PERIPHERAL_Y_M
_BOARD_NORMAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _vec3(values: Iterable[float]) -> tuple[float, float, float]:
    items = tuple(float(value) for value in values)
    if len(items) != 3:
        raise ValueError(f"expected 3 values, got {len(items)}")
    return items[0], items[1], items[2]


def _quat4(values: Iterable[float]) -> tuple[float, float, float, float]:
    items = tuple(float(value) for value in values)
    if len(items) != 4:
        raise ValueError(f"expected 4 values, got {len(items)}")
    return items[0], items[1], items[2], items[3]


# The board is mounted on the front of a device.  Board +Z points out of the
# printed face (towards the camera); OpenVR device forward is -Z, so the board
# frame is a half turn around Y relative to the device frame.
DEFAULT_BOARD_ROTATION = (0.0, 1.0, 0.0, 0.0)

# Default IDs.  The first ID of each board is the central marker and is also
# the key used by the fusion layer for the device pose.
DEFAULT_BOARD_IDS: dict[str, tuple[int, int, int, int, int]] = {
    "hmd": (0, 1, 2, 3, 4),
    "left": (5, 6, 7, 8, 9),
    "right": (10, 11, 12, 13, 14),
}
BOARD_NAMES = ("hmd", "left", "right")


class BoardError(RuntimeError):
    """Raised when the board detector cannot be initialised."""


@dataclass(frozen=True, slots=True)
class MarkerSpec:
    """One square marker in board coordinates."""

    marker_id: int
    size_m: float
    center_x_m: float
    center_y_m: float
    role: str = "peripheral"
    # Object points are constant geometry.  The pose estimator reads them
    # several times per frame, so allocate once instead of rebuilding a small
    # NumPy array on every PnP/outlier/drawing pass.
    _points: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        h = float(self.size_m) * 0.5
        x = float(self.center_x_m)
        y = float(self.center_y_m)
        # Top-left, top-right, bottom-right, bottom-left as seen from the
        # printed side.  +Y is up, so the top row has +h.
        object.__setattr__(
            self,
            "_points",
            np.array(
                [
                    [x - h, y + h, 0.0],
                    [x + h, y + h, 0.0],
                    [x + h, y - h, 0.0],
                    [x - h, y - h, 0.0],
                ],
                dtype=np.float64,
            ),
        )

    @property
    def half_m(self) -> float:
        return float(self.size_m) * 0.5

    def object_points(self) -> np.ndarray:
        """Corner coordinates in the board frame (ArUco corner order)."""
        return self._points

    def to_dict(self) -> dict:
        return {
            "id": int(self.marker_id),
            "size_m": float(self.size_m),
            "center_m": [float(self.center_x_m), float(self.center_y_m)],
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class BoardSpec:
    """Geometry and object mounting of one rigid marker board."""

    name: str
    markers: tuple[MarkerSpec, ...]
    width_m: float = BOARD_WIDTH_M
    height_m: float = BOARD_HEIGHT_M
    # Pose of the board frame in the tracked object frame (metres, quaternion
    # x/y/z/w).  Calibrate these per device; the defaults put the board origin
    # at the object origin facing forward.
    object_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    object_rotation: tuple[float, float, float, float] = DEFAULT_BOARD_ROTATION

    _marker_lookup: dict[int, MarkerSpec] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _central: MarkerSpec = field(
        init=False, repr=False, compare=False, hash=False
    )
    _object_quaternion: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )
    _object_offset: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )
    _outer_points: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )
    _object_points_cache: dict[tuple[int, ...], np.ndarray] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _observed_span_cache: dict[tuple[int, ...], float] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _object_rotation_inverse: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name).strip().lower())
        object.__setattr__(self, "markers", tuple(self.markers))
        object.__setattr__(
            self,
            "object_position",
            tuple(float(value) for value in self.object_position),
        )
        object.__setattr__(self, "object_rotation", normalize(self.object_rotation).tolist())
        markers = self.markers
        lookup = {int(marker.marker_id): marker for marker in markers}
        central = next(
            (marker for marker in markers if marker.role == "central"),
            markers[0],
        )
        object.__setattr__(self, "_marker_lookup", lookup)
        object.__setattr__(self, "_central", central)
        object.__setattr__(
            self,
            "_object_quaternion",
            np.asarray(self.object_rotation, dtype=np.float64).copy(),
        )
        object.__setattr__(
            self,
            "_object_offset",
            np.asarray(self.object_position, dtype=np.float64).reshape(3).copy(),
        )
        half_w = float(self.width_m) * 0.5
        half_h = float(self.height_m) * 0.5
        object.__setattr__(
            self,
            "_outer_points",
            np.array(
                [
                    [-half_w, half_h, 0.0],
                    [half_w, half_h, 0.0],
                    [half_w, -half_h, 0.0],
                    [-half_w, -half_h, 0.0],
                ],
                dtype=np.float64,
            ),
        )
        object.__setattr__(self, "_object_points_cache", {})
        object.__setattr__(self, "_observed_span_cache", {})
        object.__setattr__(
            self,
            "_object_rotation_inverse",
            np.array(
                [
                    -self._object_quaternion[0],
                    -self._object_quaternion[1],
                    -self._object_quaternion[2],
                    self._object_quaternion[3],
                ],
                dtype=np.float64,
            ),
        )

    @property
    def marker_ids(self) -> tuple[int, ...]:
        return tuple(marker.marker_id for marker in self.markers)

    @property
    def primary_id(self) -> int:
        return self.markers[0].marker_id

    @property
    def central(self) -> MarkerSpec:
        return self._central

    def marker(self, marker_id: int) -> Optional[MarkerSpec]:
        return self._marker_lookup.get(int(marker_id))

    def object_points_for(self, marker_ids) -> np.ndarray:
        """Return cached board-frame corners for a set of marker IDs."""
        cache = self._object_points_cache
        if type(marker_ids) is tuple:
            try:
                cached = cache.get(marker_ids)
            except TypeError:
                cached = None
            if cached is not None:
                return cached
        key = tuple(sorted(int(value) for value in marker_ids))
        cached = cache.get(key)
        if cached is None:
            if not key:
                cached = np.empty((0, 3), dtype=np.float64)
            else:
                cached = np.concatenate(
                    [self._marker_lookup[marker_id].object_points() for marker_id in key],
                    axis=0,
                )
            cache[key] = cached
        return cached

    def observed_span_for(self, marker_ids) -> float:
        """Physical diagonal span of the marker subset that was solved."""
        cache = self._observed_span_cache
        if type(marker_ids) is tuple:
            try:
                cached = cache.get(marker_ids)
            except TypeError:
                cached = None
            if cached is not None:
                return cached
        key = tuple(sorted(int(value) for value in marker_ids))
        cached = cache.get(key)
        if cached is not None:
            return cached
        points = self.object_points_for(key)
        if points.size == 0:
            span = float(self.width_m)
        else:
            span_x = float(points[:, 0].max() - points[:, 0].min())
            span_y = float(points[:, 1].max() - points[:, 1].min())
            span = max(1e-4, math.hypot(span_x, span_y))
        self._observed_span_cache[key] = span
        return span

    @property
    def object_quaternion(self) -> np.ndarray:
        return self._object_quaternion

    @property
    def object_rotation_inverse(self) -> np.ndarray:
        return self._object_rotation_inverse

    @property
    def object_offset(self) -> np.ndarray:
        return self._object_offset

    @property
    def outer_points(self) -> np.ndarray:
        """Four board corners in the board frame, used for debug drawing."""
        return self._outer_points

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "width_m": float(self.width_m),
            "height_m": float(self.height_m),
            "object_position": [float(value) for value in self.object_position],
            "object_rotation": [float(value) for value in self.object_rotation],
            "markers": [marker.to_dict() for marker in self.markers],
        }


def default_board(name: str, ids: Optional[Iterable[int]] = None) -> BoardSpec:
    """Build one board with the default physical layout and custom IDs."""
    key = str(name).strip().lower()
    if key not in DEFAULT_BOARD_IDS:
        raise BoardError(f"unknown board {name!r}")
    values = tuple(int(value) for value in (ids if ids is not None else DEFAULT_BOARD_IDS[key]))
    if len(values) != 5:
        raise BoardError(f"board {key!r} needs exactly five marker IDs")
    if len(set(values)) != 5:
        raise BoardError(f"board {key!r} marker IDs must be unique")
    central = MarkerSpec(values[0], CENTRAL_MARKER_M, 0.0, 0.0, "central")
    peripherals = (
        MarkerSpec(values[1], PERIPHERAL_MARKER_M, -PERIPHERAL_X_M, PERIPHERAL_Y_M),
        MarkerSpec(values[2], PERIPHERAL_MARKER_M, -PERIPHERAL_X_M, -PERIPHERAL_Y_M),
        MarkerSpec(values[3], PERIPHERAL_MARKER_M, PERIPHERAL_X_M, PERIPHERAL_Y_M),
        MarkerSpec(values[4], PERIPHERAL_MARKER_M, PERIPHERAL_X_M, -PERIPHERAL_Y_M),
    )
    return BoardSpec(key, (central, *peripherals))


def default_boards(
    ids: Optional[dict[str, Iterable[int]]] = None,
    object_offsets: Optional[dict[str, Iterable[float]]] = None,
    object_rotations: Optional[dict[str, Iterable[float]]] = None,
) -> dict[str, BoardSpec]:
    """Return the three default boards, optionally with custom IDs/offsets."""
    boards: dict[str, BoardSpec] = {}
    for name in BOARDS_NAMES:
        board = default_board(name, None if ids is None else ids.get(name))
        position = (
            _vec3(object_offsets[name])
            if object_offsets and name in object_offsets
            else board.object_position
        )
        rotation = (
            _quat4(object_rotations[name])
            if object_rotations and name in object_rotations
            else board.object_rotation
        )
        boards[name] = BoardSpec(
            board.name,
            board.markers,
            board.width_m,
            board.height_m,
            position,
            rotation,
        )
    return boards


BOARDS_NAMES = BOARD_NAMES


def board_from_config(name: str, first_marker_id: int, config) -> BoardSpec:
    """Build a five-marker board from a ``BoardConfig``-like object."""
    first = int(first_marker_id)
    central = MarkerSpec(
        first, float(config.central_marker_m), 0.0, 0.0, "central"
    )
    peripheral_size = float(config.peripheral_marker_m)
    x = float(config.peripheral_x_m)
    y = float(config.peripheral_y_m)
    peripherals = (
        MarkerSpec(first + 1, peripheral_size, -x, y),
        MarkerSpec(first + 2, peripheral_size, -x, -y),
        MarkerSpec(first + 3, peripheral_size, x, y),
        MarkerSpec(first + 4, peripheral_size, x, -y),
    )
    return BoardSpec(
        name=str(name),
        markers=(central, *peripherals),
        width_m=float(config.width_m),
        height_m=float(config.height_m),
        object_position=_vec3(config.object_position),
        object_rotation=_quat4(config.object_rotation),
    )


def boards_from_config(tracking) -> dict[str, BoardSpec]:
    """Return the three device boards.

    ``tracking`` is duck-typed so this module stays independent of the config
    dataclasses: it needs ``boards.hmd/left/right`` and the three primary
    marker IDs.  Body trackers are MediaPipe-only, so no single-marker boards
    are built even when markers are enabled.
    """
    boards: dict[str, BoardSpec] = {}
    for name in BOARD_NAMES:
        board_config = getattr(tracking.boards, name)
        primary = int(getattr(tracking, f"{name}_marker_id"))
        boards[name] = board_from_config(name, primary, board_config)
    return boards


@dataclass(slots=True)
class BoardPoseEstimate:
    """Raw board pose in the optical camera frame plus quality evidence."""

    board: str
    marker_ids: tuple[int, ...]
    outlier_ids: tuple[int, ...]
    corners: dict[int, np.ndarray]
    rvec: np.ndarray
    tvec: np.ndarray
    rotation: np.ndarray
    reprojection_error: float
    per_marker_error: dict[int, float]
    marker_count: int
    distance: float
    incidence_rad: float
    inlier_ratio: float
    board_span_px: float
    image_sigma_px: float = 1.0
    board_area_fraction: float = 0.0

    def copy(self) -> "BoardPoseEstimate":
        return BoardPoseEstimate(
            board=self.board,
            marker_ids=tuple(self.marker_ids),
            outlier_ids=tuple(self.outlier_ids),
            corners={key: value.copy() for key, value in self.corners.items()},
            rvec=self.rvec.copy(),
            tvec=self.tvec.copy(),
            rotation=self.rotation.copy(),
            reprojection_error=float(self.reprojection_error),
            per_marker_error=dict(self.per_marker_error),
            marker_count=int(self.marker_count),
            distance=float(self.distance),
            incidence_rad=float(self.incidence_rad),
            inlier_ratio=float(self.inlier_ratio),
            board_span_px=float(self.board_span_px),
            image_sigma_px=float(self.image_sigma_px),
            board_area_fraction=float(self.board_area_fraction),
        )


def _projected_points(
    cv2, points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, matrix, distortion
) -> np.ndarray:
    if _native is not None:
        try:
            objects = (
                points
                if type(points) is np.ndarray and points.dtype == np.float64
                else np.asarray(points, dtype=np.float64)
            )
            npoints = objects.size // 3
            if (
                npoints > 0
                and objects.shape == (npoints, 3)
                and objects.flags.c_contiguous
            ):
                rot = (
                    rvec
                    if type(rvec) is np.ndarray
                    and rvec.dtype == np.float64
                    and rvec.shape == (3,)
                    else np.asarray(rvec, dtype=np.float64).reshape(3)
                )
                trans = (
                    tvec
                    if type(tvec) is np.ndarray
                    and tvec.dtype == np.float64
                    and tvec.shape == (3,)
                    else np.asarray(tvec, dtype=np.float64).reshape(3)
                )
                camera_matrix = (
                    matrix
                    if type(matrix) is np.ndarray and matrix.dtype == np.float64
                    else np.asarray(matrix, dtype=np.float64)
                )
                if camera_matrix.shape != (3, 3):
                    camera_matrix = camera_matrix.reshape(3, 3)
                if distortion is None:
                    dist = None
                elif (
                    type(distortion) is np.ndarray
                    and distortion.dtype == np.float64
                ):
                    dist = (
                        distortion
                        if distortion.ndim == 1
                        else distortion.reshape(-1)
                    )
                else:
                    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
                projected_out = np.empty((npoints, 2), dtype=np.float64)
                result = _native.project_points(
                    objects, rot, trans, camera_matrix, dist, projected_out
                )
                if result is not NotImplemented and result is not None:
                    return projected_out
        except Exception:
            pass
    projected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    return np.asarray(projected, dtype=np.float64).reshape(-1, 2)


def _corner_rms(projected: np.ndarray, observed: np.ndarray) -> float:
    if _native is not None:
        try:
            value = _native.rms_difference(projected, observed)
            if value is not NotImplemented and value is not None:
                return float(value)
        except Exception:
            pass
    difference = projected - observed
    return math.sqrt(float(np.sum(difference * difference)) / max(1, difference.size))


def _marker_squared_error_batch(
    projected: np.ndarray, observed: np.ndarray, marker_count: int
) -> np.ndarray:
    difference = projected - observed
    squared = difference * difference
    # Each marker contributes four corners with two coordinates (8 values).
    return squared.reshape(marker_count, 8).sum(axis=1)


def _quaternion_from_rvec(cv2, rvec: np.ndarray) -> np.ndarray:
    """Convert a rotation vector to a unit quaternion without OpenCV trips.

    The old path called ``cv2.Rodrigues`` and then converted the 3x3 matrix
    to a quaternion.  That ran several times per board per frame (candidate
    ranking, refinement and finalization).  The closed form is scalar
    arithmetic and has no intermediate matrix or array allocation beyond the
    returned quaternion.
    """
    x = float(rvec[0])
    y = float(rvec[1])
    z = float(rvec[2])
    angle = math.sqrt(x * x + y * y + z * z)
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    half = 0.5 * angle
    scale = math.sin(half) / angle
    x *= scale
    y *= scale
    z *= scale
    w = math.cos(half)
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    inverse = 1.0 / length
    return np.array(
        [x * inverse, y * inverse, z * inverse, w * inverse],
        dtype=np.float64,
    )


def _quaternion_from_matrix(matrix: np.ndarray) -> np.ndarray:
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (matrix[2, 1] - matrix[1, 2]) / s
        y = (matrix[0, 2] - matrix[2, 0]) / s
        z = (matrix[1, 0] - matrix[0, 1]) / s
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
        w = (matrix[2, 1] - matrix[1, 2]) / s
        x = 0.25 * s
        y = (matrix[0, 1] + matrix[1, 0]) / s
        z = (matrix[0, 2] + matrix[2, 0]) / s
    elif matrix[1, 1] > matrix[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
        w = (matrix[0, 2] - matrix[2, 0]) / s
        x = (matrix[0, 1] + matrix[1, 0]) / s
        y = 0.25 * s
        z = (matrix[1, 2] + matrix[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
        w = (matrix[1, 0] - matrix[0, 1]) / s
        x = (matrix[0, 2] + matrix[2, 0]) / s
        y = (matrix[1, 2] + matrix[2, 1]) / s
        z = 0.25 * s
    return normalize(np.array([x, y, z, w], dtype=np.float64))


class BoardPoseEstimator:
    """Solve one rigid pose from every visible marker of a board.

    The estimator uses RANSAC on the combined corner set when more than one
    marker is visible, refines the inliers with Levenberg-Marquardt, and then
    removes individual markers whose reprojection error is inconsistent with
    the known rigid geometry.  A single marker is solved with IPPE's square
    solver; the two planar solutions are disambiguated by continuity and
    reprojection error.
    """

    def __init__(
        self,
        max_reprojection_error: float = 4.0,
        refine_pose: bool = True,
        ransac_threshold_px: Optional[float] = None,
        ransac_iterations: int = 40,
    ):
        self.max_reprojection_error = max(0.1, float(max_reprojection_error))
        self.refine_pose = bool(refine_pose)
        self.ransac_threshold_px = max(
            0.5,
            float(ransac_threshold_px)
            if ransac_threshold_px is not None
            else min(6.0, self.max_reprojection_error),
        )
        self.ransac_iterations = max(10, int(ransac_iterations))
        self._cv2 = None

    def _load_cv2(self):
        if self._cv2 is not None:
            return self._cv2
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise BoardError("board tracking needs the 'opencv-contrib-python' package") from exc
        if not hasattr(cv2, "aruco"):
            raise BoardError("board tracking needs OpenCV's aruco module")
        self._cv2 = cv2
        return cv2

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def estimate(
        self,
        board: BoardSpec,
        corners: dict[int, np.ndarray],
        model: CameraModel,
        matrix: Optional[np.ndarray] = None,
        distortion: Optional[np.ndarray] = None,
        previous_rotation: Optional[np.ndarray] = None,
        previous_time: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[BoardPoseEstimate]:
        """Estimate ``board`` from ``{marker_id: corners(4,2)}``.

        ``previous_rotation`` is the last accepted board orientation in the
        optical camera frame.  It only breaks genuinely ambiguous planar
        solutions; reprojection error always remains the primary criterion.
        """
        cv2 = self._load_cv2()
        matrix = model.matrix if matrix is None else np.asarray(matrix, dtype=np.float64)
        distortion = (
            model.distortion
            if distortion is None
            else np.asarray(distortion, dtype=np.float64).reshape(-1)
        )

        known: dict[int, np.ndarray] = {}
        for marker_id, raw in corners.items():
            marker = board.marker(int(marker_id))
            if marker is None:
                continue
            if (
                isinstance(raw, np.ndarray)
                and raw.dtype == np.float64
                and raw.shape == (4, 2)
            ):
                points = raw
            else:
                try:
                    points = np.asarray(raw, dtype=np.float64).reshape(4, 2)
                except (TypeError, ValueError, OverflowError):
                    continue
            if not np.isfinite(points).all():
                continue
            known[int(marker_id)] = points
        if not known:
            return None
        return self._estimate_known(
            cv2,
            board,
            known,
            model,
            matrix,
            distortion,
            previous_rotation,
            previous_time,
            now,
        )

    def _estimate_validated(
        self,
        board: BoardSpec,
        corners: dict[int, np.ndarray],
        model: CameraModel,
        previous_rotation: Optional[np.ndarray] = None,
        previous_time: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[BoardPoseEstimate]:
        """Solve validated float64 corners already mapped by the board tracker."""
        cv2 = self._load_cv2()
        return self._estimate_known(
            cv2,
            board,
            corners,
            model,
            model.matrix,
            model.distortion,
            previous_rotation,
            previous_time,
            now,
            copy_corners=False,
        )

    def _estimate_known(
        self,
        cv2,
        board: BoardSpec,
        known: dict[int, np.ndarray],
        model: CameraModel,
        matrix: np.ndarray,
        distortion: np.ndarray,
        previous_rotation: Optional[np.ndarray],
        previous_time: Optional[float],
        now: Optional[float],
        copy_corners: bool = True,
    ) -> Optional[BoardPoseEstimate]:
        # Sort IDs for deterministic solving and debug output.  OpenCV
        # normally reports marker IDs in ascending order already, so avoid
        # rebuilding the dict when insertion order is already sorted.
        sorted_ids = sorted(known)
        if list(known) != sorted_ids:
            known = {marker_id: known[marker_id] for marker_id in sorted_ids}
        inlier_ids = tuple(known.keys())
        object_points = board.object_points_for(inlier_ids)
        if len(inlier_ids) == 1:
            image_points = known[inlier_ids[0]]
        else:
            image_points = np.concatenate(tuple(known.values()), axis=0)
        solutions = self._solve(
            cv2, object_points, image_points, matrix, distortion, len(known)
        )
        solution = None
        initial_diagnostics: list = []
        if solutions:
            solution = self._choose_solution(
                cv2,
                solutions,
                object_points,
                image_points,
                matrix,
                distortion,
                board,
                known,
                previous_rotation,
                previous_time,
                now,
                marker_ids=inlier_ids,
                diagnostics_sink=initial_diagnostics,
            )
        if solution is None and len(inlier_ids) > 1:
            # IPPE is exact for an uncorrupted planar board but can be pulled
            # away by a grossly corrupted marker.  Only pay for RANSAC when
            # the cheap solve could not produce a usable candidate.
            fallback = self._solve_fallback(
                cv2, object_points, image_points, matrix, distortion
            )
            if fallback:
                solution = self._choose_solution(
                    cv2,
                    fallback,
                    object_points,
                    image_points,
                    matrix,
                    distortion,
                    board,
                    known,
                    previous_rotation,
                    previous_time,
                    now,
                    marker_ids=inlier_ids,
                    diagnostics_sink=initial_diagnostics,
                )
        if solution is None:
            return None

        # Remove markers whose individual reprojection is inconsistent with
        # the common rigid pose.  The loop is bounded by the marker count so a
        # bad detection cannot keep the solver oscillating.
        current_ids = inlier_ids
        active_solution = solution
        diagnostics = initial_diagnostics[0] if initial_diagnostics else None
        for _ in range(len(current_ids) - 1):
            if diagnostics is None:
                diagnostics = self._projection_diagnostics(
                    cv2,
                    active_solution,
                    board,
                    known,
                    current_ids,
                    matrix,
                    distortion,
                )
            errors = diagnostics[2]
            worst_id = max(errors, key=errors.get)
            worst = errors[worst_id]
            if worst <= self.max_reprojection_error:
                break
            # Keep the central marker and at least one marker when possible;
            # the caller will downgrade the tracking state if only one is left.
            if len(current_ids) <= 1:
                break
            candidate_ids = tuple(value for value in current_ids if value != worst_id)
            object_subset = board.object_points_for(candidate_ids)
            if len(candidate_ids) == 1:
                image_subset = known[candidate_ids[0]]
            else:
                image_subset = np.concatenate(
                    tuple(known[marker_id] for marker_id in candidate_ids), axis=0
                )
            subset_solutions = self._solve(
                cv2, object_subset, image_subset, matrix, distortion, len(candidate_ids)
            )
            subset = None
            subset_diagnostics: list = []
            if subset_solutions:
                subset = self._choose_solution(
                    cv2,
                    subset_solutions,
                    object_subset,
                    image_subset,
                    matrix,
                    distortion,
                    board,
                    known,
                    previous_rotation,
                    previous_time,
                    now,
                    marker_ids=candidate_ids,
                    diagnostics_sink=subset_diagnostics,
                )
            if subset is None:
                fallback = self._solve_fallback(
                    cv2, object_subset, image_subset, matrix, distortion
                )
                if fallback:
                    subset = self._choose_solution(
                        cv2,
                        fallback,
                        object_subset,
                        image_subset,
                        matrix,
                        distortion,
                        board,
                        known,
                        previous_rotation,
                        previous_time,
                        now,
                        marker_ids=candidate_ids,
                        diagnostics_sink=subset_diagnostics,
                    )
            if subset is None:
                break
            current_ids = candidate_ids
            active_solution = subset
            diagnostics = subset_diagnostics[0] if subset_diagnostics else None

        return self._finalize(
            cv2,
            board,
            known,
            inlier_ids,
            current_ids,
            active_solution,
            matrix,
            distortion,
            model,
            diagnostics=diagnostics,
            copy_corners=copy_corners,
        )

    # ------------------------------------------------------------------
    # Solving
    # ------------------------------------------------------------------
    def _solve(self, cv2, object_points, image_points, matrix, distortion, marker_count):
        """Return candidate ``(rvec, tvec)`` solutions for the point set."""
        candidates: list[tuple[np.ndarray, np.ndarray]] = []
        if marker_count == 1:
            if hasattr(cv2, "solvePnPGeneric") and hasattr(cv2, "SOLVEPNP_IPPE_SQUARE"):
                try:
                    count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                        object_points,
                        image_points,
                        matrix,
                        distortion,
                        flags=cv2.SOLVEPNP_IPPE_SQUARE,
                    )
                    for index in range(int(count)):
                        raw_rvec = rvecs[index]
                        raw_tvec = tvecs[index]
                        candidates.append(
                            (
                                raw_rvec.reshape(3)
                                if isinstance(raw_rvec, np.ndarray)
                                and raw_rvec.dtype == np.float64
                                else np.asarray(raw_rvec, dtype=np.float64).reshape(3),
                                raw_tvec.reshape(3)
                                if isinstance(raw_tvec, np.ndarray)
                                and raw_tvec.dtype == np.float64
                                else np.asarray(raw_tvec, dtype=np.float64).reshape(3),
                            )
                        )
                except Exception:
                    candidates = []
            if not candidates:
                ok, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    matrix,
                    distortion,
                    flags=getattr(cv2, "SOLVEPNP_ITERATIVE", 0),
                )
                if ok:
                    candidates.append((rvec.reshape(3), tvec.reshape(3)))
            return candidates

        # A planar board has an exact, cheap IPPE solution.  Candidate quality
        # is evaluated once in ``_choose_solution``; projecting here as well
        # only duplicated work on every board every frame.  RANSAC remains a
        # fallback for the rare case where IPPE cannot explain any two markers.
        candidates: list[tuple[np.ndarray, np.ndarray]] = []
        if hasattr(cv2, "solvePnPGeneric") and hasattr(cv2, "SOLVEPNP_IPPE"):
            try:
                count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    object_points,
                    image_points,
                    matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_IPPE,
                )
                for index in range(int(count)):
                    raw_rvec = rvecs[index]
                    raw_tvec = tvecs[index]
                    candidates.append(
                        (
                            raw_rvec.reshape(3)
                            if isinstance(raw_rvec, np.ndarray)
                            and raw_rvec.dtype == np.float64
                            else np.asarray(raw_rvec, dtype=np.float64).reshape(3),
                            raw_tvec.reshape(3)
                            if isinstance(raw_tvec, np.ndarray)
                            and raw_tvec.dtype == np.float64
                            else np.asarray(raw_tvec, dtype=np.float64).reshape(3),
                        )
                    )
            except Exception:
                candidates = []
        if candidates:
            return candidates
        return self._solve_fallback(
            cv2, object_points, image_points, matrix, distortion
        )

    def _solve_fallback(
        self, cv2, object_points, image_points, matrix, distortion
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Heavier solver for corrupted/partially mis-detected corners."""
        candidates: list[tuple[np.ndarray, np.ndarray]] = []
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points,
                image_points,
                matrix,
                distortion,
                iterationsCount=self.ransac_iterations,
                reprojectionError=self.ransac_threshold_px,
                confidence=0.995,
                flags=getattr(cv2, "SOLVEPNP_ITERATIVE", 0),
            )
            if ok and rvec is not None and tvec is not None:
                candidates.append((rvec.reshape(3), tvec.reshape(3)))
        except Exception:
            pass
        if not candidates:
            for flag in (
                getattr(cv2, "SOLVEPNP_IPPE", None),
                getattr(cv2, "SOLVEPNP_ITERATIVE", None),
            ):
                if flag is None:
                    continue
                try:
                    ok, rvec, tvec = cv2.solvePnP(
                        object_points, image_points, matrix, distortion, flags=flag
                    )
                except Exception:
                    continue
                if ok:
                    candidates.append((rvec.reshape(3), tvec.reshape(3)))
                    break
        return candidates

    def _choose_solution_with_prior(
        self,
        cv2,
        solutions,
        object_points,
        image_points,
        matrix,
        distortion,
        previous_rotation,
        count,
        keep_count,
        marker_ids,
        diagnostics_sink,
    ):
        """Select and refine the continuity-compatible candidate.

        With a valid prior only the highest-ranked planar branch is refined,
        so the hot tracking path skips materialising every scored candidate
        tuple, sorting them and recomputing the unused refined continuity
        angle.  The no-prior path below keeps the full ranking and two-branch
        refinement.
        """
        max_marker_squared_error = 8.0 * self.max_reprojection_error**2
        best = None
        native_evaluated = False
        if _native is not None and solutions and count <= 64:
            try:
                n_candidates = len(solutions)
                rvecs = np.empty((n_candidates, 3), dtype=np.float64)
                tvecs = np.empty((n_candidates, 3), dtype=np.float64)
                for index, (rvec, tvec) in enumerate(solutions):
                    rvecs[index] = (
                        rvec
                        if isinstance(rvec, np.ndarray)
                        and rvec.dtype == np.float64
                        and rvec.shape == (3,)
                        else np.asarray(rvec, dtype=np.float64).reshape(3)
                    )
                    tvecs[index] = (
                        tvec
                        if isinstance(tvec, np.ndarray)
                        and tvec.dtype == np.float64
                        and tvec.shape == (3,)
                        else np.asarray(tvec, dtype=np.float64).reshape(3)
                    )
                objects = (
                    object_points
                    if isinstance(object_points, np.ndarray)
                    and object_points.dtype == np.float64
                    else np.asarray(object_points, dtype=np.float64)
                )
                images = (
                    image_points
                    if isinstance(image_points, np.ndarray)
                    and image_points.dtype == np.float64
                    else np.asarray(image_points, dtype=np.float64)
                )
                camera_matrix = (
                    matrix
                    if isinstance(matrix, np.ndarray) and matrix.dtype == np.float64
                    else np.asarray(matrix, dtype=np.float64)
                )
                if distortion is None:
                    dist = None
                elif isinstance(distortion, np.ndarray) and distortion.dtype == np.float64:
                    dist = distortion if distortion.ndim == 1 else distortion.reshape(-1)
                else:
                    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
                projected_buffer = np.empty(
                    (n_candidates, count * 4, 2), dtype=np.float64
                )
                native_result = _native.evaluate_candidates(
                    objects,
                    images,
                    rvecs,
                    tvecs,
                    camera_matrix,
                    dist,
                    count,
                    keep_count,
                    max_marker_squared_error,
                    previous_rotation,
                    True,
                    projected_buffer,
                )
                if native_result is not NotImplemented and native_result is not None:
                    native_evaluated = True
                    for (
                        candidate_index,
                        error,
                        supported,
                        all_supported,
                        angle,
                    ) in native_result:
                        index = int(candidate_index)
                        error_value = float(error)
                        score = error_value + 0.12 * min(float(angle), 90.0)
                        if best is None or score < best[0]:
                            rvec, tvec = solutions[index]
                            best = (
                                score,
                                error_value,
                                rvec,
                                tvec,
                                supported,
                                all_supported,
                                projected_buffer[index],
                            )
            except Exception:
                best = None
                native_evaluated = False
        if not native_evaluated:
            previous_values = (
                previous_rotation.tolist()
                if isinstance(previous_rotation, np.ndarray)
                else previous_rotation
            )
            prev_x = float(previous_values[0])
            prev_y = float(previous_values[1])
            prev_z = float(previous_values[2])
            prev_w = float(previous_values[3])
            for rvec, tvec in solutions:
                if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                    continue
                if float(tvec[2]) <= 1e-4:
                    continue
                projected = _projected_points(
                    cv2, object_points, rvec, tvec, matrix, distortion
                )
                marker_squared = _marker_squared_error_batch(
                    projected, image_points, count
                )
                if float(np.max(marker_squared)) <= max_marker_squared_error:
                    supported = list(range(count))
                    all_supported = supported
                    error = math.sqrt(float(marker_squared.sum()) / (8.0 * count))
                else:
                    supported = [
                        index
                        for index, value in enumerate(marker_squared)
                        if math.isfinite(float(value))
                        and float(value) <= max_marker_squared_error
                    ]
                    required = count if count == 1 else min(2, count)
                    if len(supported) < required:
                        continue
                    all_supported = sorted(supported, key=marker_squared.__getitem__)
                    supported = all_supported[:keep_count]
                    error = math.sqrt(
                        float(marker_squared[supported].sum())
                        / (8.0 * len(supported))
                    )
                if type(rvec) is np.ndarray and rvec.dtype == np.float64:
                    rx, ry, rz = rvec.tolist()
                else:
                    rx = float(rvec[0])
                    ry = float(rvec[1])
                    rz = float(rvec[2])
                magnitude = math.sqrt(rx * rx + ry * ry + rz * rz)
                if magnitude < 1e-12:
                    qx = qy = qz = 0.0
                    qw = 1.0
                else:
                    half = 0.5 * magnitude
                    scale = math.sin(half) / magnitude
                    qx = rx * scale
                    qy = ry * scale
                    qz = rz * scale
                    qw = math.cos(half)
                dot = abs(
                    prev_x * qx
                    + prev_y * qy
                    + prev_z * qz
                    + prev_w * qw
                )
                angle = math.degrees(
                    2.0 * math.acos(min(1.0, max(-1.0, dot)))
                )
                score = error + 0.12 * min(angle, 90.0)
                if best is None or score < best[0]:
                    best = (
                        score,
                        error,
                        rvec,
                        tvec,
                        supported,
                        all_supported,
                        projected,
                    )
        if best is None:
            return None

        (
            _score,
            error,
            rvec,
            tvec,
            supported,
            all_supported,
            initial_projected,
        ) = best
        full_subset = len(all_supported) == count
        full_eval = len(supported) == count
        if full_subset:
            subset_object = object_points
            subset_image = image_points
        else:
            subset_object = (
                object_points.reshape(count, 4, 3)[all_supported].reshape(-1, 3)
            )
            subset_image = (
                image_points.reshape(count, 4, 2)[all_supported].reshape(-1, 2)
            )
        if full_eval:
            eval_object = object_points
            eval_image = image_points
        else:
            eval_object = (
                object_points.reshape(count, 4, 3)[supported].reshape(-1, 3)
            )
            eval_image = (
                image_points.reshape(count, 4, 2)[supported].reshape(-1, 2)
            )
        refined = self._refine(
            cv2, subset_object, subset_image, matrix, distortion, rvec, tvec
        )
        want_diagnostic = diagnostics_sink is not None and marker_ids is not None
        full_diagnostic = want_diagnostic and full_eval and full_subset
        diagnostic = None
        if refined is not None:
            refined_projected = _projected_points(
                cv2, eval_object, *refined, matrix, distortion
            )
            if full_diagnostic:
                diagnostic = self._projection_diagnostics_from_projection(
                    refined_projected, eval_image, marker_ids
                )
                refined_error = diagnostic[1]
            else:
                refined_error = _corner_rms(refined_projected, eval_image)
            if math.isfinite(refined_error) and refined_error <= error * 1.5:
                rvec, tvec = refined[0], refined[1]
                if not full_diagnostic:
                    diagnostic = None
            elif full_diagnostic:
                diagnostic = self._projection_diagnostics_from_projection(
                    initial_projected, image_points, marker_ids
                )
        elif full_diagnostic:
            diagnostic = self._projection_diagnostics_from_projection(
                initial_projected, image_points, marker_ids
            )
        if diagnostic is not None:
            diagnostics_sink.append(diagnostic)
        return rvec, tvec

    def _choose_solution(
        self,
        cv2,
        solutions,
        object_points,
        image_points,
        matrix,
        distortion,
        board,
        corners,
        previous_rotation,
        previous_time=None,
        now=None,
        marker_ids=None,
        diagnostics_sink=None,
    ):
        # Score each candidate on its best-supported markers instead of the
        # whole point set.  One misdetected peripheral marker must not make a
        # perfectly good RANSAC solution look invalid before the outlier loop
        # has had a chance to remove it.
        count = max(1, len(image_points) // 4)
        keep_count = count if count <= 2 else max(2, int(math.ceil(count * 0.6)))

        usable = previous_rotation is not None
        if usable and previous_time is not None and now is not None:
            try:
                gap = float(now) - float(previous_time)
            except (TypeError, ValueError, OverflowError):
                gap = float("nan")
            usable = math.isfinite(gap) and 0.0 <= gap <= 0.25
        if usable:
            return self._choose_solution_with_prior(
                cv2,
                solutions,
                object_points,
                image_points,
                matrix,
                distortion,
                previous_rotation,
                count,
                keep_count,
                marker_ids,
                diagnostics_sink,
            )

        # First score every candidate with a single projection.  Only the
        # winning candidates are refined: running Levenberg-Marquardt on all
        # three planar solutions tripled the PnP cost for sub-micron gain.
        max_marker_squared_error = 8.0 * self.max_reprojection_error**2
        evaluated = []
        evaluated_angles: list[float] = []
        native_evaluated = False
        if _native is not None and solutions and count <= 64:
            try:
                n_candidates = len(solutions)
                rvecs = np.empty((n_candidates, 3), dtype=np.float64)
                tvecs = np.empty((n_candidates, 3), dtype=np.float64)
                for index, (rvec, tvec) in enumerate(solutions):
                    rvecs[index] = (
                        rvec
                        if isinstance(rvec, np.ndarray)
                        and rvec.dtype == np.float64
                        and rvec.shape == (3,)
                        else np.asarray(rvec, dtype=np.float64).reshape(3)
                    )
                    tvecs[index] = (
                        tvec
                        if isinstance(tvec, np.ndarray)
                        and tvec.dtype == np.float64
                        and tvec.shape == (3,)
                        else np.asarray(tvec, dtype=np.float64).reshape(3)
                    )
                objects = (
                    object_points
                    if isinstance(object_points, np.ndarray)
                    and object_points.dtype == np.float64
                    else np.asarray(object_points, dtype=np.float64)
                )
                images = (
                    image_points
                    if isinstance(image_points, np.ndarray)
                    and image_points.dtype == np.float64
                    else np.asarray(image_points, dtype=np.float64)
                )
                camera_matrix = (
                    matrix
                    if isinstance(matrix, np.ndarray) and matrix.dtype == np.float64
                    else np.asarray(matrix, dtype=np.float64)
                )
                if distortion is None:
                    dist = None
                elif isinstance(distortion, np.ndarray) and distortion.dtype == np.float64:
                    dist = distortion if distortion.ndim == 1 else distortion.reshape(-1)
                else:
                    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
                projected_buffer = np.empty(
                    (n_candidates, count * 4, 2), dtype=np.float64
                )
                native_result = _native.evaluate_candidates(
                    objects,
                    images,
                    rvecs,
                    tvecs,
                    camera_matrix,
                    dist,
                    count,
                    keep_count,
                    max_marker_squared_error,
                    previous_rotation if usable else None,
                    usable,
                    projected_buffer,
                )
                if native_result is not NotImplemented and native_result is not None:
                    native_evaluated = True
                    for (
                        candidate_index,
                        error,
                        supported,
                        all_supported,
                        angle,
                    ) in native_result:
                        index = int(candidate_index)
                        rvec, tvec = solutions[index]
                        evaluated.append(
                            (
                                float(error),
                                rvec,
                                tvec,
                                supported,
                                all_supported,
                                projected_buffer[index],
                            )
                        )
                        evaluated_angles.append(float(angle))
            except Exception:
                evaluated = []
                evaluated_angles = []
                native_evaluated = False
        if not native_evaluated:
            for rvec, tvec in solutions:
                if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                    continue
                if float(tvec[2]) <= 1e-4:
                    continue
                projected = _projected_points(
                    cv2, object_points, rvec, tvec, matrix, distortion
                )
                marker_squared = _marker_squared_error_batch(
                    projected, image_points, count
                )
                if float(np.max(marker_squared)) <= max_marker_squared_error:
                    # Clean board: every marker passed the per-marker threshold and
                    # is already sorted by marker order, so skip the list filters,
                    # sorts and slices.
                    supported = list(range(count))
                    all_supported = supported
                    error = math.sqrt(float(marker_squared.sum()) / (8.0 * count))
                    evaluated.append(
                        (error, rvec, tvec, supported, all_supported, projected)
                    )
                    continue
                supported = [
                    index
                    for index, value in enumerate(marker_squared)
                    if math.isfinite(float(value))
                    and float(value) <= max_marker_squared_error
                ]
                required = count if count == 1 else min(2, count)
                if len(supported) < required:
                    continue
                all_supported = sorted(supported, key=marker_squared.__getitem__)
                supported = all_supported[:keep_count]
                error = math.sqrt(
                    float(marker_squared[supported].sum())
                    / (8.0 * len(supported))
                )
                evaluated.append(
                    (error, rvec, tvec, supported, all_supported, projected)
                )
        if not evaluated:
            return None

        if usable:
            previous_values = (
                previous_rotation.tolist()
                if isinstance(previous_rotation, np.ndarray)
                else previous_rotation
            )
            prev_x = float(previous_values[0])
            prev_y = float(previous_values[1])
            prev_z = float(previous_values[2])
            prev_w = float(previous_values[3])
        else:
            prev_x = prev_y = prev_z = prev_w = 0.0

        def continuity_angle(rvec) -> float:
            if not usable:
                return 0.0
            # Inline scalar rotation-vector -> quaternion conversion so the
            # candidate loop does not allocate an intermediate array for
            # every continuity check.
            if type(rvec) is np.ndarray and rvec.dtype == np.float64:
                rx, ry, rz = rvec.tolist()
            else:
                rx = float(rvec[0])
                ry = float(rvec[1])
                rz = float(rvec[2])
            magnitude = math.sqrt(rx * rx + ry * ry + rz * rz)
            if magnitude < 1e-12:
                qx = qy = qz = 0.0
                qw = 1.0
            else:
                half = 0.5 * magnitude
                scale = math.sin(half) / magnitude
                qx = rx * scale
                qy = ry * scale
                qz = rz * scale
                qw = math.cos(half)
            dot = abs(
                prev_x * qx
                + prev_y * qy
                + prev_z * qz
                + prev_w * qw
            )
            return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))

        minimum_error = min(item[0] for item in evaluated)
        raw_scored = []
        for entry_index, (
            error,
            rvec,
            tvec,
            supported,
            all_supported,
            projected,
        ) in enumerate(evaluated):
            angle = (
                evaluated_angles[entry_index]
                if native_evaluated
                else continuity_angle(rvec)
            )
            # The two planar solutions reproject almost identically, so
            # sub-pixel noise alone can flip the board orientation by tens of
            # degrees.  Continuity is therefore a strong tie-breaker; it still
            # accepts a candidate up to two pixels worse, which covers fast
            # motion and partial occlusion without following random flips.
            score = (
                error + 0.12 * min(angle, 90.0) if usable else error
            )
            raw_scored.append(
                (
                    score,
                    error,
                    rvec,
                    tvec,
                    supported,
                    all_supported,
                    angle,
                    projected,
                )
            )
        raw_scored.sort(key=lambda item: item[0])
        # With a continuity prior the branch is already selected by rank_key;
        # refining the runner-up planar solution as well doubled the LM cost
        # for no change in the chosen pose.  Keep refining both only on the
        # first acquisition / after a gap, when no prior is available.
        refine_candidates = raw_scored[:1] if usable else raw_scored[:2]
        refined_entries = []
        for (
            _score,
            error,
            rvec,
            tvec,
            supported,
            all_supported,
            angle,
            initial_projected,
        ) in refine_candidates:
            if refined_entries and error > minimum_error + 2.0:
                continue
            # Score the candidate on its best-supported subset, but refine on
            # every marker that passed the per-marker threshold.  Using the
            # full inlier set removes the subset corner-bias tradeoff without
            # a second LM pass after the outlier loop.
            full_subset = len(all_supported) == count
            full_eval = len(supported) == count
            if full_subset:
                subset_object = object_points
                subset_image = image_points
            else:
                # Boolean/fancy selection on the reshaped view avoids the
                # index-concatenation arrays of the general path.
                subset_object = (
                    object_points.reshape(count, 4, 3)[all_supported]
                    .reshape(-1, 3)
                )
                subset_image = (
                    image_points.reshape(count, 4, 2)[all_supported]
                    .reshape(-1, 2)
                )
            if full_eval:
                eval_object = object_points
                eval_image = image_points
            else:
                eval_object = (
                    object_points.reshape(count, 4, 3)[supported]
                    .reshape(-1, 3)
                )
                eval_image = (
                    image_points.reshape(count, 4, 2)[supported]
                    .reshape(-1, 2)
                )
            refined = self._refine(
                cv2, subset_object, subset_image, matrix, distortion, rvec, tvec
            )
            diagnostic_projection = None
            diagnostic_observed = None
            if refined is not None:
                refined_projected = _projected_points(
                    cv2, eval_object, *refined, matrix, distortion
                )
                refined_error = _corner_rms(refined_projected, eval_image)
                if math.isfinite(refined_error) and refined_error <= error * 1.5:
                    rvec, tvec, error = refined[0], refined[1], refined_error
                    angle = continuity_angle(rvec)
                    if full_eval and full_subset:
                        diagnostic_projection = refined_projected
                        diagnostic_observed = eval_image
                elif full_eval and full_subset:
                    diagnostic_projection = initial_projected
                    diagnostic_observed = image_points
            elif full_eval and full_subset:
                diagnostic_projection = initial_projected
                diagnostic_observed = image_points
            refined_entries.append(
                (
                    error,
                    rvec,
                    tvec,
                    angle,
                    diagnostic_projection,
                    diagnostic_observed,
                )
            )

        if not refined_entries:
            return None
        chosen = refined_entries[0]
        if len(refined_entries) > 1:
            best = min(refined_entries, key=lambda item: item[0])
            chosen = best
            if usable:
                winner = min(
                    refined_entries,
                    key=lambda item: item[0] + 0.12 * min(item[3], 90.0),
                )
                if winner[0] <= best[0] + 2.0:
                    chosen = winner
        if (
            diagnostics_sink is not None
            and marker_ids is not None
            and chosen[4] is not None
        ):
            diagnostics_sink.append(
                self._projection_diagnostics_from_projection(
                    chosen[4], chosen[5], marker_ids
                )
            )
        return chosen[1], chosen[2]

    def _refine(self, cv2, object_points, image_points, matrix, distortion, rvec, tvec):
        if not self.refine_pose or not hasattr(cv2, "solvePnPRefineLM"):
            return None
        try:
            rvec_input = (
                rvec.reshape(3, 1)
                if isinstance(rvec, np.ndarray)
                and rvec.dtype == np.float64
                and rvec.shape == (3,)
                else np.asarray(rvec, dtype=np.float64).reshape(3, 1)
            )
            tvec_input = (
                tvec.reshape(3, 1)
                if isinstance(tvec, np.ndarray)
                and tvec.dtype == np.float64
                and tvec.shape == (3,)
                else np.asarray(tvec, dtype=np.float64).reshape(3, 1)
            )
            refined_rvec, refined_tvec = cv2.solvePnPRefineLM(
                object_points,
                image_points,
                matrix,
                distortion,
                rvec_input,
                tvec_input,
                # IPPE is already within millimetres on a planar board; a
                # 15-iteration, 0.1 mm convergence LM reaches the same
                # solution in half the time of the old 40-iteration 1e-5 run.
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1e-4),
            )
        except Exception:
            return None
        return (
            refined_rvec.reshape(3)
            if isinstance(refined_rvec, np.ndarray)
            and refined_rvec.dtype == np.float64
            else np.asarray(refined_rvec, dtype=np.float64).reshape(3),
            refined_tvec.reshape(3)
            if isinstance(refined_tvec, np.ndarray)
            and refined_tvec.dtype == np.float64
            else np.asarray(refined_tvec, dtype=np.float64).reshape(3),
        )

    def _projection_diagnostics(
        self, cv2, solution, board, corners, marker_ids, matrix, distortion
    ):
        """Project once and return total/per-marker errors plus observations."""
        rvec, tvec = solution
        ids = tuple(int(value) for value in marker_ids)
        if not ids:
            empty = np.empty((0, 2), dtype=np.float64)
            return empty, 0.0, {}, empty
        if len(ids) == 1:
            observed = corners[ids[0]]
        else:
            observed = np.concatenate([corners[marker_id] for marker_id in ids], axis=0)
        object_points = board.object_points_for(ids)
        projected = _projected_points(
            cv2, object_points, rvec, tvec, matrix, distortion
        )
        return self._projection_diagnostics_from_projection(
            projected, observed, ids
        )

    @staticmethod
    def _projection_diagnostics_from_projection(projected, observed, marker_ids):
        if type(marker_ids) is tuple and all(
            type(value) is int for value in marker_ids
        ):
            ids = marker_ids
        else:
            ids = tuple(int(value) for value in marker_ids)
        if ids and _native is not None:
            try:
                per_values, error = _native.diagnostics_from_projection(
                    projected, observed, len(ids)
                )
                if per_values is not NotImplemented and per_values is not None:
                    per_marker = dict(zip(ids, per_values))
                    return projected, float(error), per_marker, observed
            except Exception:
                pass
        difference = projected - observed
        squared = difference * difference
        per_marker_squared = squared.reshape(len(ids), 8).sum(axis=1)
        per_marker_values = np.sqrt(per_marker_squared * 0.125)
        per_marker = {
            marker_id: float(per_marker_values[index])
            for index, marker_id in enumerate(ids)
        }
        error = math.sqrt(
            float(per_marker_squared.sum()) / max(1.0, float(len(ids) * 8))
        )
        return projected, error, per_marker, observed

    def _marker_errors(
        self, cv2, solution, board, corners, marker_ids, matrix, distortion
    ):
        return self._projection_diagnostics(
            cv2, solution, board, corners, marker_ids, matrix, distortion
        )[2]

    def _finalize(
        self,
        cv2,
        board,
        corners,
        original_ids,
        inlier_ids,
        solution,
        matrix,
        distortion,
        model,
        diagnostics=None,
        copy_corners=True,
    ):
        rvec, tvec = solution
        if diagnostics is None:
            projected, error, per_marker, all_points = self._projection_diagnostics(
                cv2, solution, board, corners, inlier_ids, matrix, distortion
            )
        else:
            projected, error, per_marker, all_points = diagnostics
        rotation = _quaternion_from_rvec(cv2, rvec)
        tvec_array = (
            tvec
            if isinstance(tvec, np.ndarray)
            and tvec.dtype == np.float64
            and tvec.shape == (3,)
            else np.asarray(tvec, dtype=np.float64).reshape(3)
        )
        tx, ty, tz = tvec_array.tolist()
        distance = math.hypot(tx, ty, tz)
        if type(inlier_ids) is tuple:
            active_ids = inlier_ids
        else:
            active_ids = tuple(inlier_ids)
        if not all(type(value) is int for value in active_ids):
            active_ids = tuple(int(value) for value in active_ids)
        if type(original_ids) is tuple:
            original_tuple = original_ids
        else:
            original_tuple = tuple(original_ids)
        if not all(type(value) is int for value in original_tuple):
            original_tuple = tuple(int(value) for value in original_tuple)
        if active_ids == original_tuple:
            outlier_ids = ()
        else:
            initial_ids = set(original_tuple)
            outlier_ids = tuple(sorted(initial_ids - set(active_ids)))

        # Incidence angle between the board normal and the line of sight.
        # ``rotation`` is already normalized, so the z-axis rotation reduces
        # to scalar arithmetic instead of allocating two small arrays via
        # ``rotate`` and ``np.dot``.
        rx, ry, rz, rw = rotation.tolist()
        normal_x = 2.0 * (rz * rx + rw * ry)
        normal_y = 2.0 * (rz * ry - rw * rx)
        normal_z = 1.0 - 2.0 * (rx * rx + ry * ry)
        line_scale = max(distance, 1e-6)
        incidence_cos = abs(
            normal_x * (tx / line_scale)
            + normal_y * (ty / line_scale)
            + normal_z * (tz / line_scale)
        )
        incidence = math.acos(max(-1.0, min(1.0, incidence_cos)))
        summary = None
        if _native is not None and all_points.size:
            try:
                summary_out = np.empty(2, dtype=np.float64)
                if _native.points_summary(all_points, summary_out) is True:
                    summary = float(summary_out[0]), float(summary_out[1])
            except Exception:
                summary = None
        if summary is None:
            span_px = self._span_px(all_points)
            area_fraction = self._area_fraction(all_points, model)
        else:
            span_px = summary[0]
            area_fraction = summary[1] / max(
                1.0, float(model.width * model.height)
            )
        image_sigma = max(0.1, float(error))
        rvec_value = (
            rvec.copy()
            if isinstance(rvec, np.ndarray)
            and rvec.dtype == np.float64
            and rvec.shape == (3,)
            else np.asarray(rvec, dtype=np.float64).reshape(3).copy()
        )
        tvec_value = tvec_array.copy()
        # Positional construction avoids a 15-key keyword-argument dictionary
        # on every solved board.
        return BoardPoseEstimate(
            board.name,
            active_ids,
            outlier_ids,
            (
                {key: value.copy() for key, value in corners.items()}
                if copy_corners
                else corners
            ),
            rvec_value,
            tvec_value,
            rotation,
            float(error),
            per_marker,
            len(active_ids),
            distance,
            float(incidence),
            float(len(active_ids)) / max(1, len(original_tuple)),
            float(span_px),
            float(image_sigma),
            float(area_fraction),
        )

    @staticmethod
    def _span_px(points: np.ndarray) -> float:
        if points.size == 0:
            return 0.0
        width = float(points[:, 0].max() - points[:, 0].min())
        height = float(points[:, 1].max() - points[:, 1].min())
        return math.hypot(width, height)

    @staticmethod
    def _area_fraction(points: np.ndarray, model: CameraModel) -> float:
        if points.shape[0] < 3:
            return 0.0
        try:
            import cv2

            hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
            area = float(cv2.contourArea(hull))
        except Exception:
            return 0.0
        return area / max(1.0, float(model.width * model.height))


def board_optical_rotation(
    board: BoardSpec,
    object_rotation: np.ndarray,
    camera_rotation: np.ndarray,
    optical_to_view: np.ndarray,
    q_camera: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return the board orientation in the camera optical frame.

    This is the inverse of the rotation part of :func:`board_object_pose`.
    The pose estimator expects its continuity prior in the same frame as the
    PnP solution, so the estimated object pose is converted back here instead
    of comparing quaternions expressed in two different frames.
    """
    if q_camera is None:
        q_camera = normalize(multiply(camera_rotation, optical_to_view))
    if _native is not None:
        try:
            output = np.empty(4, dtype=np.float64)
            result = _native.board_optical_rotation(
                board.object_quaternion,
                object_rotation,
                q_camera,
                output,
            )
            if result is True:
                return output
        except Exception:
            pass
    q_view_board = normalize(
        multiply(object_rotation, board.object_quaternion)
    )
    return normalize(multiply(conjugate(q_camera), q_view_board))


def board_object_pose(
    board: BoardSpec,
    optical_position: np.ndarray,
    optical_rotation: np.ndarray,
    camera_position: np.ndarray,
    camera_rotation: np.ndarray,
    optical_to_view: np.ndarray,
    q_camera: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a board pose in the optical camera frame to the object frame.

    Returns ``(position, rotation)`` in play space.  The board mounting
    transform is applied here so callers never have to know whether the board
    origin coincides with the device origin.
    """
    if q_camera is None:
        q_camera = normalize(multiply(camera_rotation, optical_to_view))
    if _native is not None:
        try:
            output_position = np.empty(3, dtype=np.float64)
            output_rotation = np.empty(4, dtype=np.float64)
            result = _native.board_pose_transform(
                board.object_quaternion,
                board.object_rotation_inverse,
                board.object_offset,
                optical_position,
                optical_rotation,
                camera_position,
                q_camera,
                output_position,
                output_rotation,
            )
            if result is True:
                return output_position, output_rotation
        except Exception:
            pass
    q_view_board = normalize(multiply(q_camera, optical_rotation))
    p_view_board = np.asarray(camera_position, dtype=np.float64).reshape(3) + rotate(
        q_camera, np.asarray(optical_position, dtype=np.float64).reshape(3)
    )
    q_view_object = normalize(
        multiply(q_view_board, board.object_rotation_inverse)
    )
    p_view_object = p_view_board - rotate(q_view_object, board.object_offset)
    return p_view_object, q_view_object


def board_measurement_covariance(
    estimate: BoardPoseEstimate,
    model: CameraModel,
    board: BoardSpec,
    camera_rotation: np.ndarray,
    optical_to_view: np.ndarray,
    base_sigma_px: float = 0.8,
    camera_rotation_matrix: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(position_covariance, orientation_covariance)`` in play space.

    The estimate is intentionally conservative: corner quantization, board
    manufacturing tolerance and calibration error add a floor that a pure
    pixel-noise model misses.  Depth uncertainty grows with ``z^2`` while
    lateral uncertainty grows with ``z``, which is the behaviour that keeps a
    Kalman filter from trusting a distant board too much.
    """
    if camera_rotation_matrix is None:
        rotation = to_matrix(multiply(camera_rotation, optical_to_view))
    else:
        rotation = camera_rotation_matrix
    if _native is not None:
        try:
            position_covariance = np.empty((3, 3), dtype=np.float64)
            orientation_covariance = np.empty((3, 3), dtype=np.float64)
            result = _native.measurement_covariance(
                float(estimate.distance),
                float(estimate.image_sigma_px),
                int(estimate.marker_count),
                float(estimate.incidence_rad),
                float(model.fx),
                float(model.fy),
                float(board.width_m),
                rotation,
                float(base_sigma_px),
                position_covariance,
                orientation_covariance,
            )
            if result is True:
                return position_covariance, orientation_covariance
        except Exception:
            pass

    z = max(0.05, float(estimate.distance))
    f = max(1.0, 0.5 * (float(model.fx) + float(model.fy)))
    sigma_px = max(float(base_sigma_px), float(estimate.image_sigma_px))
    count = max(1, int(estimate.marker_count))
    corner_count = max(4, 4 * count)
    incidence = max(0.25, math.cos(min(1.35, float(estimate.incidence_rad))))
    lateral = z * sigma_px / (f * math.sqrt(corner_count)) / incidence
    depth = (
        z
        * z
        * sigma_px
        / (f * max(0.05, float(board.width_m)) * math.sqrt(count))
        / incidence
    )
    # Calibration, corner-quantization and board-print tolerances, metres.
    # These floors are calibrated against real corner noise: a clean-looking
    # 0.5 px residual still contains correlated corner quantization, which is
    # what actually limits a small planar board at 1.5-2 m.  Treating the
    # residual as independent noise makes the filter overconfident.
    lateral = max(lateral, 0.003)
    depth = max(depth, 0.008)
    if count == 1:
        lateral *= 1.5
        depth *= 2.0
    covariance_optical = np.diag([lateral * lateral, lateral * lateral, depth * depth])
    position_covariance = rotation @ covariance_optical @ rotation.T

    angular = sigma_px / (f * math.sqrt(corner_count)) / incidence
    angular = max(angular, math.radians(1.7))
    if count == 1:
        angular *= 2.0
    orientation_covariance = np.eye(3) * (angular * angular)
    return position_covariance, orientation_covariance


def board_axis_points(board: BoardSpec, length_m: float = 0.03) -> np.ndarray:
    """Board-frame points for X/Y/Z axes anchored at the central marker.

    The axes are a visual reference for the *middle marker centre*, not an
    arbitrary board corner or the board plate origin.  Keeping the anchor in
    the central marker's own coordinates also keeps custom boards whose
    central marker is not at ``(0, 0)`` aligned.
    """
    central = board.central
    origin_x = float(central.center_x_m)
    origin_y = float(central.center_y_m)
    length = float(length_m)
    return np.array(
        [
            [origin_x, origin_y, 0.0],
            [origin_x + length, origin_y, 0.0],
            [origin_x, origin_y + length, 0.0],
            [origin_x, origin_y, length],
        ],
        dtype=np.float64,
    )
