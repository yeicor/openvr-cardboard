"""Board-based ArUco tracking for the HMD, left hand and right hand.

This module replaces the old one-marker-per-device tracker.  Every frame is
decoded once, markers are grouped by their rigid board, and each board is
solved as a single PnP problem.  The resulting measurement is fed to an
independent :class:`~openvrcardboard.tracking_state.TrackedObject` filter,
which owns velocity, acceleration, uncertainty, prediction and the per-board
tracking state machine.

Detection uses OpenCV's CPU ArUco implementation by default.  When the phone
camera path is backed by the optional CUDA/NVDEC extension, the native decoder
runs an OpenCV-compatible ArUco pipeline on the GPU and publishes its marker
region alongside the frame planes; :meth:`BoardTracker._prepare_detection`
consumes those results and falls back to the CPU detector whenever the region
is missing or malformed.  Both paths use the same detector parameters, corner
refinement window and full-resolution retry cadence.  Detection defaults to full
capture resolution because the 40 mm peripheral markers are only about 33
pixels wide at 2 m with a 60-degree camera.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import types
from collections import deque
from dataclasses import dataclass, field
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .aruco import get_dictionary
from .boards import (
    BoardError,
    BoardPoseEstimate,
    BoardPoseEstimator,
    BoardSpec,
    board_axis_points,
    board_measurement_covariance,
    board_object_pose,
    board_optical_rotation,
    default_boards,
)
from .calibration import CameraModel
from .config import CUSTOM_DICTIONARY_3X3
from .mathutil import (
    OPTICAL_TO_VIEW,
    conjugate,
    multiply,
    normalize,
    rotate,
    to_matrix,
)
from .overlay import (
    CircleOp,
    LabelLayout,
    LabelLine,
    LineOp,
    OverlayScene,
    OverlayStyle,
    SceneCv2,
    _color,
    put_text,
    text_size,
)
from .protocol import DeviceId
from .tracking_state import (
    ObjectPose,
    TrackedObject,
    TrackingState,
    _trusted_measurement,
)

if TYPE_CHECKING:
    from .fusion import DriverPosePreview

LOGGER = logging.getLogger(__name__)

# Preview annotation palette (BGR, as used by OpenCV).
RAW_AXIS_COLOR = (0, 220, 255)  # amber: current per-frame raw board PnP
DRIVER_AXIS_COLOR = (255, 220, 0)  # cyan: smooth+predicted pose sent to driver
STRONG_DIFF_COLOR = (255, 0, 255)  # magenta: large raw-vs-driver mismatch
DRIVER_STALE_COLOR = (140, 190, 220)  # dim cyan/gray: stale driver frame
DRIVER_LOST_COLOR = (60, 60, 220)  # dim red: invalid/lost driver pose
CORNER_INLIER_COLOR = (0, 220, 120)  # green
CORNER_OUTLIER_COLOR = (0, 0, 230)  # red
BOARD_OUTLINE_COLOR = (150, 190, 230)
LEGEND_BG_COLOR = (24, 24, 24)
# A raw detection and the driver's smooth/predicted pose legitimately differ
# while an object moves or while the driver applies its prediction horizon.
# Above these thresholds the preview switches the driver overlay to the
# strong-difference colour and draws a connector so the divergence is obvious.
STRONG_DIFF_POSITION_M = 0.012
STRONG_DIFF_ANGLE_RAD = math.radians(2.0)
_LABEL_SORT_KEY = itemgetter(0, 1)
_TUPLE_NEW = tuple.__new__
_FLOAT64 = np.dtype(np.float64)


def _device_name(device_id: int) -> str:
    device_id = int(device_id)
    if device_id == int(DeviceId.HMD):
        return "HMD"
    if device_id == int(DeviceId.LEFT):
        return "left"
    if device_id == int(DeviceId.RIGHT):
        return "right"
    return f"tracker {device_id}"


def _source_is_markers(source: str) -> bool:
    return str(source or "").startswith("markers")


def _debug_projection_failure(axis_count: int, extra_count: int):
    """Return the empty debug-projection result used on failed projections."""
    return (
        np.zeros((4, 2), dtype=np.float64),
        [None] * axis_count,
        [None] * extra_count,
    )


def _normalized_quaternion_tuple(q) -> tuple[float, float, float, float]:
    if (
        type(q) is np.ndarray
        and q.dtype is _FLOAT64
        and q.ndim == 1
        and q.shape[0] == 4
    ):
        # Converting the whole tiny float64 quaternion in C avoids four scalar
        # NumPy element conversions on the hot preview path; tolist() yields
        # Python floats with the exact same values.
        x, y, z, w = q.tolist()
    else:
        x = float(q[0])
        y = float(q[1])
        z = float(q[2])
        w = float(q[3])
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    inverse = 1.0 / length
    return (x * inverse, y * inverse, z * inverse, w * inverse)


def _quaternion_angle_between(first, second) -> float:
    """Return the absolute rotation angle between two quaternions.

    Scalar arithmetic avoids building two normalized NumPy arrays and calling
    ``np.dot`` for every board while matching ``angle_between`` semantics for
    zero and non-finite inputs.
    """
    ax, ay, az, aw = _normalized_quaternion_tuple(first)
    bx, by, bz, bw = _normalized_quaternion_tuple(second)
    dot = ax * bx + ay * by + az * bz + aw * bw
    if dot < 0.0:
        dot = -dot
    if dot > 1.0:
        dot = 1.0
    return 2.0 * math.acos(dot)


def _rotation_matrix_from_quaternion(
    rx: float,
    ry: float,
    rz: float,
    rw: float,
    board_quaternion,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return the 3x3 matrix of normalized ``quaternion * board_quaternion``."""
    bx, by, bz, bw = board_quaternion
    qx = rw * bx + rx * bw + ry * bz - rz * by
    qy = rw * by - rx * bz + ry * bw + rz * bx
    qz = rw * bz + rx * by - ry * bx + rz * bw
    qw = rw * bw - rx * bx - ry * by - rz * bz
    length = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(length) or length < 1e-12:
        qx = qy = qz = 0.0
        qw = 1.0
    else:
        inverse = 1.0 / length
        qx *= inverse
        qy *= inverse
        qz *= inverse
        qw *= inverse
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return (
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy - wz),
        2.0 * (xz + wy),
        2.0 * (xy + wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz - wx),
        2.0 * (xz - wy),
        2.0 * (yz + wx),
        1.0 - 2.0 * (xx + yy),
    )


def _scalar_rotation_matrix(
    rotation, board_quaternion
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return the 3x3 rotation matrix of ``rotation * board_quaternion``."""
    rx, ry, rz, rw = _normalized_quaternion_tuple(rotation)
    return _rotation_matrix_from_quaternion(rx, ry, rz, rw, board_quaternion)


def _scalar_rotate_quaternion(quaternion, vector) -> tuple[float, float, float]:
    qx, qy, qz, qw = quaternion
    vx = float(vector[0])
    vy = float(vector[1])
    vz = float(vector[2])
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


@dataclass(slots=True)
class MarkerDetection:
    """Filtered pose of one tracked board, keyed by its central marker ID.

    The shared-state and fusion layers address boards by their central marker
    ID, while the detection itself represents the whole board.
    """

    marker_id: int
    position: np.ndarray
    rotation: np.ndarray
    optical_position: np.ndarray
    optical_rotation: np.ndarray
    reprojection_error: float
    distance: float
    corners: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))
    valid: bool = True
    board: str = ""
    marker_ids: tuple[int, ...] = ()
    inlier_ids: tuple[int, ...] = ()
    outlier_ids: tuple[int, ...] = ()
    marker_count: int = 0
    confidence: float = 0.0
    state: TrackingState = TrackingState.LOST
    position_sigma: float = 0.0
    orientation_sigma: float = 0.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    linear_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    raw_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    raw_rotation: np.ndarray = field(default_factory=lambda: np.zeros(4))
    capture_time: float = 0.0
    detection_time: float = 0.0
    pose_time: float = 0.0
    update_time: float = 0.0
    per_marker_error: dict[int, float] = field(default_factory=dict)
    board_corners: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))

    def copy(self) -> "MarkerDetection":
        return MarkerDetection(
            marker_id=int(self.marker_id),
            position=self.position.copy(),
            rotation=self.rotation.copy(),
            optical_position=self.optical_position.copy(),
            optical_rotation=self.optical_rotation.copy(),
            reprojection_error=float(self.reprojection_error),
            distance=float(self.distance),
            corners=self.corners.copy(),
            valid=bool(self.valid),
            board=self.board,
            marker_ids=tuple(self.marker_ids),
            inlier_ids=tuple(self.inlier_ids),
            outlier_ids=tuple(self.outlier_ids),
            marker_count=int(self.marker_count),
            confidence=float(self.confidence),
            state=self.state,
            position_sigma=float(self.position_sigma),
            orientation_sigma=float(self.orientation_sigma),
            velocity=self.velocity.copy(),
            angular_velocity=self.angular_velocity.copy(),
            linear_acceleration=self.linear_acceleration.copy(),
            angular_acceleration=self.angular_acceleration.copy(),
            raw_position=self.raw_position.copy(),
            raw_rotation=self.raw_rotation.copy(),
            capture_time=float(self.capture_time),
            detection_time=float(self.detection_time),
            pose_time=float(self.pose_time),
            update_time=float(self.update_time),
            per_marker_error=dict(self.per_marker_error),
            board_corners=self.board_corners.copy(),
        )


@dataclass(slots=True)
class _PreparedDetection:
    """Corner detection result ready for PnP/filtering on another thread.

    Detection only converts the frame to grayscale and locates the ArUco
    corners.  Pose solving and filter updates happen in :meth:`_finish_detection`
    on the tracking thread, so the expensive OpenCV detector can run in
    parallel with PnP/EKF work for the previous frame.
    """

    capture_time: float
    detection_end: float
    model: CameraModel
    corners: list
    ids: Optional[np.ndarray]
    error: str = ""
    failed: bool = False
    detection_ms: float = 0.0
    prepare_ms: float = 0.0
    backend: str = "opencv-cpu"


@dataclass(frozen=True, slots=True)
class _LegendLayout:
    left: int
    top: int
    width: int
    height: int
    samples: tuple[tuple[tuple[int, int, int], str], ...]
    font_scale: float
    thickness: int
    padding: int
    swatch: int
    gap: int
    line_height: int
    text_height: int
    line_width: int
    cache_key: tuple


class BoardTracker:
    """Detects five-marker boards and tracks three independent 6DOF objects."""

    def __init__(
        self,
        model: CameraModel,
        camera_position,
        camera_rotation,
        boards: Optional[dict[str, BoardSpec]] = None,
        dictionary: str = CUSTOM_DICTIONARY_3X3,
        detection_width: int = 0,
        refine_pose: bool = True,
        max_reprojection_error: float = 4.0,
        hold_time_s: float = 0.22,
        lost_timeout_s: float = 1.0,
        reacquire_frames: int = 3,
        process_noise: float = 3.0,
        angular_process_noise: float = 12.0,
        adaptive_noise: bool = True,
        static_noise_scale: float = 0.2,
        exposure_s: float = 0.005,
        min_markers_tracking: int = 3,
        min_confidence: float = 0.25,
        lost_position_sigma_m: float = 0.5,
        lost_orientation_sigma_deg: float = 30.0,
        reinitialize_gap_s: float = 0.30,
        min_marker_side_px: float = 10.0,
    ):
        self.model = model
        self.camera_position = np.asarray(camera_position, dtype=np.float64).reshape(3)
        self.camera_rotation = normalize(camera_rotation)
        # Cache the fixed camera transform and its rotation matrix.  Drawing
        # and outline projection happen every preview frame, and rebuilding
        # quaternions/matrices for every point was a measurable share of the
        # tracking loop.
        self._q_camera = normalize(multiply(self.camera_rotation, OPTICAL_TO_VIEW))
        self._q_camera_inv = conjugate(self._q_camera)
        self._camera_inv_matrix = to_matrix(self._q_camera_inv)
        # Scalar copies for the preview projection inner loops; converting the
        # fixed camera position/matrix elements on every board and frame was a
        # measurable part of overlay recording.
        self._camera_position_scalar = (
            float(self.camera_position[0]),
            float(self.camera_position[1]),
            float(self.camera_position[2]),
        )
        self._camera_inv_scalar = (
            float(self._camera_inv_matrix[0, 0]),
            float(self._camera_inv_matrix[0, 1]),
            float(self._camera_inv_matrix[0, 2]),
            float(self._camera_inv_matrix[1, 0]),
            float(self._camera_inv_matrix[1, 1]),
            float(self._camera_inv_matrix[1, 2]),
            float(self._camera_inv_matrix[2, 0]),
            float(self._camera_inv_matrix[2, 1]),
            float(self._camera_inv_matrix[2, 2]),
        )
        # Keep a contiguous transpose for the pinhole projection inner loop;
        # ``matrix.T`` is a strided view and a slower matmul operand.
        self._camera_inv_matrix_t = np.ascontiguousarray(self._camera_inv_matrix.T)
        self._camera_rotation_matrix = to_matrix(self._q_camera)
        self.boards = boards or default_boards()
        if not self.boards:
            raise BoardError("at least one board is required")
        # Axis/outline geometry and board mounting are constant; rebuilding
        # them (and their NumPy arrays) on every preview frame was a
        # measurable share of the overlay cost.
        self._axis_points = {
            name: board_axis_points(board) for name, board in self.boards.items()
        }
        self._board_outer_rows = {
            name: tuple(
                (float(row[0]), float(row[1]), float(row[2]))
                for row in board.outer_points
            )
            for name, board in self.boards.items()
        }
        self._board_axis_rows = {
            name: tuple(
                (float(row[0]), float(row[1]), float(row[2]))
                for row in self._axis_points[name]
            )
            for name in self.boards
        }
        self._board_quaternions = {
            name: tuple(float(value) for value in board.object_quaternion)
            for name, board in self.boards.items()
        }
        self._board_offsets = {
            name: tuple(float(value) for value in board.object_offset)
            for name, board in self.boards.items()
        }
        self._board_debug_geometry = {
            name: (
                self._board_outer_rows[name],
                self._board_axis_rows[name],
                self._board_quaternions[name],
                self._board_offsets[name],
            )
            for name in self.boards
        }
        self.dictionary_name = str(dictionary).upper()
        self.detection_width = max(0, int(detection_width))
        self.refine_pose = bool(refine_pose)
        self.max_reprojection_error = max(0.1, float(max_reprojection_error))
        self.exposure_s = max(0.0, float(exposure_s))
        self.min_markers_tracking = max(1, int(min_markers_tracking))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        # Reject tiny accidental ArUco-like texture patterns.  The smallest
        # printed peripheral marker is 40 mm, which stays above ~13 px at 720p
        # out to the working range; sub-10 px detections are noise and used to
        # seed a bogus board pose (and briefly TRACKING) on a cluttered scene.
        self.min_marker_side_px = max(0.0, float(min_marker_side_px))

        self._marker_to_board: dict[int, str] = {}
        for name, board in self.boards.items():
            for marker_id in board.marker_ids:
                if marker_id in self._marker_to_board:
                    raise BoardError(f"marker ID {marker_id} is used by more than one board")
                self._marker_to_board[int(marker_id)] = name

        self.estimator = BoardPoseEstimator(
            max_reprojection_error=self.max_reprojection_error,
            refine_pose=self.refine_pose,
        )
        self._cv2 = None
        self._detector = None
        self._backend = "opencv-cpu"
        self._opencv_threads = 0
        self._detection_ms = 0.0
        self._full_detect_ms = 0.0
        self._timings: deque[float] = deque(maxlen=240)
        self._full_timings: deque[float] = deque(maxlen=240)
        self._error = ""
        self._empty_frames = 0
        # ``_timings``/``_full_timings`` are appended by the tracking thread
        # while the UI reads ``status()`` and the feed thread checks the empty
        # frame cadence.  Keep the bookkeeping guarded so concurrent deque
        # iteration cannot raise "deque mutated during iteration".
        self._lock = threading.RLock()
        self._last_estimates: dict[str, BoardPoseEstimate] = {}
        self._last_previous_object: dict[str, np.ndarray] = {}
        self._last_previous_times: dict[str, float] = {}
        self._last_update_times: dict[str, float] = {}
        self._legend_cache: dict[tuple, np.ndarray] = {}
        self._legend_layout_cache: dict[tuple, _LegendLayout] = {}
        self._legend_recording_cache: dict[tuple, tuple] = {}
        self._label_layout = LabelLayout()

        self.objects: dict[int, TrackedObject] = {}
        self.object_names: dict[str, TrackedObject] = {}
        for name, board in self.boards.items():
            tracker = TrackedObject(
                name=name,
                primary_marker_id=board.primary_id,
                process_noise=process_noise,
                angular_process_noise=angular_process_noise,
                adaptive_noise=adaptive_noise,
                static_noise_scale=static_noise_scale,
                max_prediction_s=lost_timeout_s,
                hold_time_s=hold_time_s,
                lost_timeout_s=lost_timeout_s,
                reacquire_frames=reacquire_frames,
                reacquire_blend_s=0.16,
                reinitialize_gap_s=reinitialize_gap_s,
                lost_position_sigma_m=lost_position_sigma_m,
                lost_orientation_sigma_deg=lost_orientation_sigma_deg,
                min_markers_tracking=min(
                    self.min_markers_tracking, len(board.markers)
                ),
                max_reprojection_px=self.max_reprojection_error,
                min_confidence=self.min_confidence,
            )
            self.objects[board.primary_id] = tracker
            self.object_names[name] = tracker

    def set_process_noise(
        self, process_noise: float, angular_process_noise: float
    ) -> None:
        """Retune every board filter live (used by the preview smoothness slider)."""
        for tracker in tuple(self.objects.values()):
            tracker.set_process_noise(process_noise, angular_process_noise)

    # ------------------------------------------------------------------
    # OpenCV plumbing
    # ------------------------------------------------------------------
    def _load_cv2(self):
        if self._cv2 is not None:
            return self._cv2
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise BoardError(
                "marker tracking needs the 'opencv-contrib-python' package"
            ) from exc
        if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
            raise BoardError("marker tracking needs OpenCV 4.7 or newer with aruco")
        self._cv2 = cv2
        return cv2

    def _make_detector(self):
        cv2 = self._load_cv2()
        name = self.dictionary_name
        try:
            dictionary = get_dictionary(cv2, name)
        except ValueError as exc:
            LOGGER.warning("%s; using %s", exc, CUSTOM_DICTIONARY_3X3)
            name = CUSTOM_DICTIONARY_3X3
            dictionary = get_dictionary(cv2, name)
        self.dictionary_name = name
        parameters = cv2.aruco.DetectorParameters()
        # The default threshold schedule is both faster and less prone to
        # false contours than the old wide schedule; the markers are high
        # contrast and the detector runs at full resolution.
        parameters.adaptiveThreshWinSizeMin = 3
        parameters.adaptiveThreshWinSizeMax = 23
        # Windows 3 and 23 are sufficient for high-contrast board markers;
        # dropping the middle window is ~10% faster on the ArUco hot path.
        parameters.adaptiveThreshWinSizeStep = 20
        parameters.minMarkerPerimeterRate = 0.012
        parameters.maxMarkerPerimeterRate = 4.0
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.cornerRefinementWinSize = 5
        parameters.cornerRefinementMaxIterations = 50
        parameters.cornerRefinementMinAccuracy = 0.01
        parameters.polygonalApproxAccuracyRate = 0.04
        parameters.minOtsuStdDev = 3.0
        parameters.perspectiveRemovePixelPerCell = 4
        parameters.perspectiveRemoveIgnoredMarginPerCell = 0.13
        # Cap OpenCV's internal pool at four workers.  On a 6c/12t desktop
        # ArUco is ~30% faster with four threads than with twelve because the
        # latter saturates the pool with synchronisation and cache traffic.
        # This also leaves CPU headroom for the decoupled MediaPipe worker.
        threads = min(4, max(1, os.cpu_count() or 1))
        try:
            cv2.setNumThreads(threads)
        except Exception:
            pass
        self._opencv_threads = threads
        self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        return self._detector

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def detect(
        self, frame_bgr, timestamp: Optional[float] = None
    ) -> dict[int, MarkerDetection]:
        """Detect boards in a BGR frame and return one entry per visible board."""
        prepared = self._prepare_detection(frame_bgr, timestamp)
        if prepared is None:
            return {}
        return self._finish_detection(prepared)

    def _prepare_detection(
        self,
        frame_bgr,
        timestamp: Optional[float] = None,
        model: Optional[CameraModel] = None,
        gray=None,
        detection_gray=None,
        marker_ids=None,
        marker_corners=None,
        marker_scale: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Optional[_PreparedDetection]:
        """Convert and detect ArUco corners without touching tracker state.

        This is the part of :meth:`detect` that benefits from running on a
        dedicated thread: OpenCV's detector releases the GIL while it works.
        All mutable tracker statistics are updated later by
        :meth:`_finish_detection` on the tracking thread.

        ``gray`` and ``detection_gray`` may be precomputed by a hardware
        decoder (the CUDA phone-camera path fills them in one fused GPU pass)
        to skip the CPU BGR-to-gray conversion and detection downscale.  When
        either is absent or the wrong size the existing CPU path runs
        unchanged, so local webcams and the ffmpeg fallback are unaffected.
        ``marker_ids``/``marker_corners``/``marker_scale`` may carry a complete
        GPU marker result (including an explicit empty result); only when all
        three are absent does the CPU ArUco detector run.  A full-resolution
        GPU marker result can also be processed without the gray plane (for
        example when the native decoder skips that D2H copy); ``width`` and
        ``height`` then supply the frame dimensions.
        """
        cv2 = self._load_cv2()
        started = time.monotonic()
        total_started = time.perf_counter()
        capture_time = started if timestamp is None else float(timestamp)
        if not math.isfinite(capture_time) or capture_time < 0.0:
            capture_time = started
        has_gpu_markers = (
            marker_ids is not None
            and marker_corners is not None
            and marker_scale is not None
        )
        prepared_gray = None
        if gray is not None:
            prepared_gray = np.asarray(gray)
            if prepared_gray.ndim != 2 or prepared_gray.size == 0:
                prepared_gray = None
            elif not prepared_gray.flags.c_contiguous:
                prepared_gray = np.ascontiguousarray(prepared_gray)
        gray_image = None
        frame_width: Optional[int] = None
        frame_height: Optional[int] = None
        if prepared_gray is not None:
            gray_image = prepared_gray
            frame_height, frame_width = gray_image.shape[:2]
        elif frame_bgr is not None:
            image = np.asarray(frame_bgr)
            if image.ndim == 3:
                gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray_image = image
            frame_height, frame_width = gray_image.shape[:2]
        else:
            if width is not None and height is not None:
                try:
                    parsed_width = int(width)
                    parsed_height = int(height)
                except (TypeError, ValueError, OverflowError):
                    parsed_width = 0
                    parsed_height = 0
                if parsed_width > 0 and parsed_height > 0:
                    frame_width = parsed_width
                    frame_height = parsed_height
            if (
                not has_gpu_markers
                or frame_width is None
                or frame_height is None
            ):
                return None
        base_model = self.model if model is None else model
        if frame_width is None or frame_height is None:
            if gray_image is None:
                return None
            frame_height, frame_width = gray_image.shape[:2]
        scaled_model = base_model.scaled(frame_width, frame_height)
        detection_started = time.perf_counter()
        failed = False
        error = ""
        backend = "opencv-cpu"
        try:
            if has_gpu_markers:
                assert marker_scale is not None
                try:
                    corners, ids = self._prepare_gpu_markers(
                        cv2,
                        gray_image,
                        marker_ids,
                        marker_corners,
                        float(marker_scale),
                    )
                    backend = "cuda-gpu"
                except Exception as exc:
                    LOGGER.debug("GPU marker result rejected: %s", exc)
                    if gray_image is None:
                        raise RuntimeError(
                            "GPU marker result is invalid and the gray plane "
                            "is unavailable for CPU fallback"
                        ) from exc
                    corners, ids = self._detect_corners(
                        cv2, gray_image, detection_gray=detection_gray
                    )
            else:
                if gray_image is None:
                    raise RuntimeError("marker detection requires an image")
                corners, ids = self._detect_corners(
                    cv2, gray_image, detection_gray=detection_gray
                )
        except Exception as exc:
            LOGGER.debug("board detection failed: %s", exc)
            error = f"ArUco detection failed: {exc}"
            corners, ids = [], None
            failed = True
        detection_end = time.monotonic()
        detection_ms = (time.perf_counter() - detection_started) * 1000.0
        prepare_ms = (time.perf_counter() - total_started) * 1000.0
        return _PreparedDetection(
            capture_time,
            detection_end,
            scaled_model,
            corners,
            ids,
            error,
            failed,
            detection_ms,
            prepare_ms,
            backend,
        )

    def _finish_detection(
        self, prepared: _PreparedDetection
    ) -> dict[int, MarkerDetection]:
        """Solve board poses and update filters from prepared corners."""
        finish_started = time.perf_counter()
        backend = str(getattr(prepared, "backend", "opencv-cpu") or "opencv-cpu")
        if prepared.failed:
            with self._lock:
                self._error = prepared.error
                self._backend = backend
            elapsed_ms = prepared.prepare_ms + (
                time.perf_counter() - finish_started
            ) * 1000.0
            self._record_full_detect_ms(elapsed_ms)
            return {}
        corners = prepared.corners
        ids = prepared.ids
        empty = ids is None or len(ids) == 0
        with self._lock:
            self._error = ""
            self._backend = backend
            self._detection_ms = prepared.detection_ms
            self._timings.append(self._detection_ms)
            if empty:
                self._empty_frames += 1
            else:
                self._empty_frames = 0
        if empty:
            elapsed_ms = prepared.prepare_ms + (
                time.perf_counter() - finish_started
            ) * 1000.0
            self._record_full_detect_ms(elapsed_ms)
            return {}

        capture_time = float(prepared.capture_time)
        if not math.isfinite(capture_time) or capture_time < 0.0:
            capture_time = time.monotonic()
        detection_end = prepared.detection_end
        model = prepared.model
        # Store (corners, mean side length) together: the side gate and the
        # close-range primary-marker evidence otherwise recomputed the same
        # four edges with np.roll twice per marker per frame.
        grouped: dict[str, dict[int, np.ndarray]] = {}
        marker_sides: dict[int, float] = {}
        marker_ids_array = (
            ids.reshape(-1)
            if isinstance(ids, np.ndarray)
            else np.asarray(ids).reshape(-1)
        )
        marker_id_values = marker_ids_array.tolist()
        marker_to_board = self._marker_to_board
        min_marker_side_px = self.min_marker_side_px
        # OpenCV normally hands back a clean list of finite (4, 2) corner
        # arrays.  Validate and coerce the whole frame in one NumPy pass;
        # fall back to per-marker checking for malformed/corrupt input.
        marker_points = None
        try:
            candidate_points = np.asarray(corners, dtype=np.float64)
            if (
                candidate_points.shape == (len(marker_id_values), 4, 2)
                and bool(np.isfinite(candidate_points).all())
            ):
                marker_points = candidate_points
        except (TypeError, ValueError, OverflowError):
            marker_points = None
        if marker_points is not None:
            for index, marker_id in enumerate(marker_id_values):
                marker_id = int(marker_id)
                board_name = marker_to_board.get(marker_id)
                if board_name is None:
                    continue
                points = marker_points[index]
                # ArUco corners are ordered around the square, so pair 0-1,
                # 1-2, 2-3 and 3-0 are the four marker sides.  ``ravel`` +
                # ``tolist`` converts all eight coordinates in C with the
                # exact same Python floats as repeated scalar indexing.
                x0, y0, x1, y1, x2, y2, x3, y3 = points.ravel().tolist()
                mean_side = 0.25 * (
                    math.hypot(x1 - x0, y1 - y0)
                    + math.hypot(x2 - x1, y2 - y1)
                    + math.hypot(x3 - x2, y3 - y2)
                    + math.hypot(x0 - x3, y0 - y3)
                )
                if min_marker_side_px > 0.0 and mean_side < min_marker_side_px:
                    continue
                board_group = grouped.get(board_name)
                if board_group is None:
                    board_group = {}
                    grouped[board_name] = board_group
                board_group[marker_id] = points
                marker_sides[marker_id] = mean_side
        else:
            for marker_corners, marker_id in zip(corners, marker_id_values):
                marker_id = int(marker_id)
                board_name = marker_to_board.get(marker_id)
                if board_name is None:
                    continue
                if (
                    isinstance(marker_corners, np.ndarray)
                    and marker_corners.dtype is _FLOAT64
                    and marker_corners.shape == (4, 2)
                ):
                    points = marker_corners
                else:
                    points = np.asarray(marker_corners, dtype=np.float64).reshape(
                        4, 2
                    )
                if not np.isfinite(points).all():
                    continue
                x0, y0, x1, y1, x2, y2, x3, y3 = points.ravel().tolist()
                mean_side = 0.25 * (
                    math.hypot(x1 - x0, y1 - y0)
                    + math.hypot(x2 - x1, y2 - y1)
                    + math.hypot(x3 - x2, y3 - y2)
                    + math.hypot(x0 - x3, y0 - y3)
                )
                if min_marker_side_px > 0.0 and mean_side < min_marker_side_px:
                    continue
                board_group = grouped.get(board_name)
                if board_group is None:
                    board_group = {}
                    grouped[board_name] = board_group
                board_group[marker_id] = points
                marker_sides[marker_id] = mean_side

        results: dict[int, MarkerDetection] = {}
        frame_extent = max(1.0, float(min(model.width, model.height)))
        for name, board in self.boards.items():
            board_corners = grouped.get(name)
            if not board_corners:
                continue
            state = self.object_names[name]
            primary_side_px = float(marker_sides.get(board.primary_id, 0.0))
            primary_fraction = primary_side_px / frame_extent
            # The prior for the planar-ambiguity tie-break is the last
            # *accepted raw* orientation, advanced by the filter's angular
            # velocity over the gap.  Using the filtered pose itself would let
            # one over-confident velocity estimate steer the next solve onto
            # the mirrored IPPE branch.
            prior_rotation = None
            with self._lock:
                prior_time = self._last_previous_times.get(name)
                previous_object = self._last_previous_object.get(name)
            if previous_object is not None and prior_time is not None:
                gap = capture_time - prior_time
                if 0.0 <= gap <= 0.25:
                    prior_rotation = board_optical_rotation(
                        board,
                        previous_object,
                        self.camera_rotation,
                        OPTICAL_TO_VIEW,
                        q_camera=self._q_camera,
                    )
                else:
                    prior_time = None
            estimate = self.estimator._estimate_validated(
                board,
                board_corners,
                model,
                previous_rotation=prior_rotation,
                previous_time=prior_time,
                now=capture_time,
            )
            if estimate is None:
                continue
            pose_time = time.monotonic()
            with self._lock:
                self._last_estimates[name] = estimate

            raw_position, raw_rotation = board_object_pose(
                board,
                estimate.tvec,
                estimate.rotation,
                self.camera_position,
                self.camera_rotation,
                OPTICAL_TO_VIEW,
                q_camera=self._q_camera,
            )
            position_covariance, orientation_covariance = board_measurement_covariance(
                estimate,
                model,
                board,
                self.camera_rotation,
                OPTICAL_TO_VIEW,
                camera_rotation_matrix=self._camera_rotation_matrix,
            )
            speed = math.hypot(
                float(state.filter.velocity[0]),
                float(state.filter.velocity[1]),
                float(state.filter.velocity[2]),
            )
            angular_speed = math.hypot(
                float(state.filter.angular_velocity[0]),
                float(state.filter.angular_velocity[1]),
                float(state.filter.angular_velocity[2]),
            )
            confidence = self._measurement_confidence(
                estimate, board, model, speed, angular_speed
            )
            # These finite pose, covariance and confidence values were just
            # produced by the estimator and board transforms, so the trusted
            # builder skips the public constructor's defensive coercion.
            measurement = _trusted_measurement(
                raw_position,
                raw_rotation,
                position_covariance,
                orientation_covariance,
                confidence,
                capture_time,
                detection_end,
                pose_time,
                estimate.reprojection_error,
                estimate.marker_count,
                estimate.distance,
                estimate.incidence_rad,
                estimate.image_sigma_px,
                estimate.board_area_fraction,
                estimate.marker_ids,
                primary_side_px,
                primary_fraction,
            )
            update_time = time.monotonic()
            # The filter advances on capture time, never on processing time:
            # a delayed frame must not look like a long prediction step.  The
            # driver applies the only configured prediction horizon.
            # The tracking worker reads the filtered pose immediately below;
            # defer the extra ``_remember_output`` pose copy to that call.
            _, accepted = state._observe_internal(
                measurement, now=capture_time, remember_output=False
            )
            with self._lock:
                self._last_update_times[name] = max(
                    float(self._last_update_times.get(name, capture_time)),
                    capture_time,
                )
            filtered = state.pose_at(capture_time)
            if filtered is None:
                continue
            if accepted:
                # Only an accepted measurement may move the continuity prior;
                # otherwise a rejected outlier would steer the next solve.  A
                # stale/out-of-order accepted frame must not rewind the prior.
                with self._lock:
                    previous_time = self._last_previous_times.get(name)
                    if previous_time is None or capture_time >= previous_time:
                        self._last_previous_object[name] = raw_rotation.copy()
                        self._last_previous_times[name] = capture_time

            # ``estimate.corners`` is built from the sorted marker map, so its
            # insertion order already matches the previous sorted-key order.
            all_corners = np.concatenate(
                tuple(estimate.corners.values()),
                axis=0,
            )
            # ``pose_at`` already returns fresh arrays; keep them directly
            # instead of copying every vector a second time on each frame.
            # Positional construction of the 30-field result avoids building
            # a keyword-argument dictionary per visible board per frame.
            results[board.primary_id] = MarkerDetection(
                board.primary_id,
                filtered.position,
                filtered.rotation,
                estimate.tvec.copy(),
                estimate.rotation.copy(),
                float(estimate.reprojection_error),
                float(estimate.distance),
                all_corners,
                bool(filtered.valid),
                name,
                tuple(estimate.corners.keys()),
                tuple(estimate.marker_ids),
                tuple(estimate.outlier_ids),
                int(estimate.marker_count),
                float(confidence),
                filtered.state,
                float(filtered.position_sigma),
                float(filtered.orientation_sigma),
                filtered.velocity,
                filtered.angular_velocity,
                filtered.linear_acceleration,
                filtered.angular_acceleration,
                raw_position,
                raw_rotation,
                capture_time,
                detection_end,
                pose_time,
                update_time,
                dict(estimate.per_marker_error),
                # Filled lazily by draw(); projecting debug geometry on
                # every detection frame wasted time when no preview was due.
                np.zeros((4, 2), dtype=np.float64),
            )
        elapsed_ms = prepared.prepare_ms + (
            time.perf_counter() - finish_started
        ) * 1000.0
        self._record_full_detect_ms(elapsed_ms)
        return results

    def _record_full_detect_ms(self, elapsed_ms: float) -> None:
        with self._lock:
            self._full_detect_ms = float(elapsed_ms)
            self._full_timings.append(float(elapsed_ms))

    def _prepare_gpu_markers(
        self,
        cv2,
        gray,
        marker_ids,
        marker_corners,
        marker_scale: float,
    ):
        """Filter, rescale and refine GPU-detected marker corners."""
        scale = float(marker_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"invalid GPU marker scale {scale!r}")
        ids_array = np.asarray(marker_ids).reshape(-1)
        corners_array = np.asarray(marker_corners, dtype=np.float64)
        if corners_array.size == 0:
            corners_array = np.empty((0, 4, 2), dtype=np.float64)
        else:
            corners_array = corners_array.reshape(-1, 4, 2)
        if corners_array.shape[0] != ids_array.size:
            raise ValueError("GPU marker ids and corners counts differ")
        if corners_array.size and not np.isfinite(corners_array).all():
            raise ValueError("non-finite GPU marker corners")
        kept_corners = []
        kept_ids = []
        for corner, marker_id in zip(corners_array, ids_array):
            marker_id = int(marker_id)
            if marker_id not in self._marker_to_board:
                continue
            points = corner.reshape(4, 2)
            if scale != 1.0:
                points = points / scale
            kept_corners.append(points)
            kept_ids.append(marker_id)
        if not kept_ids:
            return [], None
        if scale < 1.0:
            if gray is None:
                raise ValueError(
                    "full-resolution gray plane is required to refine "
                    "downscaled GPU markers"
                )
            kept_corners = self._refine_full_resolution_corners(
                cv2, gray, kept_corners
            )
        return kept_corners, np.asarray(kept_ids, dtype=np.int32).reshape(-1, 1)

    def _refine_full_resolution_corners(self, cv2, gray, corners):
        """Run the existing full-resolution sub-pixel refinement pass."""
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            20,
            0.05,
        )
        try:
            flat = np.concatenate(corners, axis=0).astype(np.float32)
            refined = cv2.cornerSubPix(
                gray,
                flat.reshape(-1, 1, 2),
                (3, 3),
                (-1, -1),
                criteria,
            ).reshape(-1, 4, 2)
            candidate = [row.astype(np.float64) for row in refined]
            if all(np.isfinite(row).all() for row in candidate):
                return candidate
        except Exception:
            pass
        return corners

    def _detect_corners(self, cv2, gray, detection_gray=None):
        detector = self._detector if self._detector is not None else self._make_detector()
        height, width = gray.shape[:2]
        scale = 1.0
        detection_image = gray
        if self.detection_width and width > self.detection_width:
            scale = self.detection_width / float(width)
            target_height = max(1, int(round(height * scale)))
            prepared = None
            if detection_gray is not None:
                candidate = np.asarray(detection_gray)
                if (
                    candidate.ndim == 2
                    and candidate.shape == (target_height, self.detection_width)
                ):
                    if not candidate.flags.c_contiguous:
                        candidate = np.ascontiguousarray(candidate)
                    prepared = candidate
            if prepared is not None:
                detection_image = prepared
            else:
                # INTER_AREA has a fast decimation path for integer factors
                # (for example 1920->960) but is several times slower for
                # fractional ratios such as 1920->1280.  LINEAR is fast there
                # and the full-resolution sub-pixel refinement below recovers
                # the same corner accuracy.
                integer_ratio = width % self.detection_width == 0
                detection_image = cv2.resize(
                    gray,
                    (self.detection_width, target_height),
                    interpolation=(
                        cv2.INTER_AREA if integer_ratio else cv2.INTER_LINEAR
                    ),
                )
        corners, ids, _ = detector.detectMarkers(detection_image)
        if ids is None or len(ids) == 0:
            # A distant peripheral marker can vanish in a downscaled image;
            # retry at full resolution every third empty frame.
            with self._lock:
                empty_frames = self._empty_frames
            if scale < 1.0 and empty_frames % 3 == 2:
                corners, ids, _ = detector.detectMarkers(gray)
                scale = 1.0
            if ids is None or len(ids) == 0:
                return [], None
        # Ignore unrelated ArUco tags before copying/refining corners.  In a
        # cluttered room the detector can report dozens of tags that this app
        # does not track, and sub-pixel refinement is the expensive part.
        marker_ids = np.asarray(ids).reshape(-1).tolist()
        marker_to_board = self._marker_to_board
        kept_ids = []
        for marker_id in marker_ids:
            marker_id = int(marker_id)
            if marker_id in marker_to_board:
                kept_ids.append(marker_id)
        if not kept_ids:
            return [], None
        kept_corners = []
        if len(kept_ids) == len(marker_ids):
            # In the common all-markers-tracked case, casting the detector's
            # tuple in one call avoids 15 separate NumPy array allocations;
            # each row is a separate (4, 2) float64 view into that array.
            try:
                detected = np.asarray(corners, dtype=np.float64).reshape(-1, 4, 2)
                kept_corners = [
                    detected[index] if scale == 1.0 else detected[index] / scale
                    for index in range(len(kept_ids))
                ]
            except (TypeError, ValueError, OverflowError):
                kept_corners = []
        if not kept_corners:
            for corner, marker_id in zip(corners, marker_ids):
                marker_id = int(marker_id)
                if marker_id not in marker_to_board:
                    continue
                points = np.asarray(corner, dtype=np.float64).reshape(4, 2)
                if scale != 1.0:
                    points = points / scale
                kept_corners.append(points)
        if scale < 1.0:
            # Refine the downscaled initial corners on the full-resolution
            # image.  A small 3x3 search window reaches sub-pixel accuracy on
            # the sharp marker border without jumping to the neighbouring
            # inner/outer edge (5x5 and larger windows can lock onto the wrong
            # edge on these 3x3 tags and double the pose error).  Batching all
            # corners into one call avoids a Python call per marker; 20
            # iterations at 0.05 px is already converged for the 3x3 window.
            kept_corners = self._refine_full_resolution_corners(
                cv2, gray, kept_corners
            )
        return kept_corners, np.asarray(kept_ids, dtype=np.int32).reshape(-1, 1)

    # ------------------------------------------------------------------
    # Quality and debug helpers
    # ------------------------------------------------------------------
    def _measurement_confidence(
        self,
        estimate: BoardPoseEstimate,
        board: BoardSpec,
        model: CameraModel,
        speed: float,
        angular_speed: float,
    ) -> float:
        max_error = max(0.5, self.max_reprojection_error)
        error_score = math.exp(-((estimate.reprojection_error / max_error) ** 2) * 2.0)
        count_score = min(1.0, 0.35 + 0.13 * estimate.marker_count)
        incidence_score = max(
            0.25, math.sqrt(max(0.0, math.cos(min(1.45, estimate.incidence_rad))))
        )
        # Motion blur is not directly measurable without exposure metadata, so
        # estimate the smear from the previous velocity and a configurable
        # exposure time.  It only reduces confidence; calibration is never
        # modified during tracking.
        f = max(1.0, 0.5 * (model.fx + model.fy))
        distance = max(0.1, estimate.distance)
        span = estimate.board_span_px
        blur_px = self.exposure_s * (
            speed * f / distance
            + angular_speed * max(1.0, span * 0.5)
        )
        blur_score = math.exp(-blur_px / 8.0)
        # Compare the detected span with the physical span of the markers
        # that were actually solved.  Penalising a lone central marker against
        # the full 200 mm board made a large, close centre marker look
        # low-quality precisely when the peripheral markers had left the frame.
        observed_span_m = board.observed_span_for(estimate.marker_ids)
        spread_score = min(
            1.0,
            span / max(1.0, f * observed_span_m / distance),
        )
        quality = error_score * count_score * incidence_score * blur_score * spread_score
        return float(max(0.02, min(1.0, quality)))

    def _project_board_debug(
        self,
        board: BoardSpec,
        outline_pose: tuple[Any, Any],
        axis_poses,
        extra_points,
        model: CameraModel,
    ) -> tuple[
        np.ndarray,
        list[Optional[list[tuple[int, int]]]],
        list[Optional[tuple[int, int]]],
    ]:
        """Project outline, axis triads and anchor points in one scalar pass.

        The preview used to call the pinhole projection once for the outline
        and once for the combined triads of every board.  Grouping all of a
        board's debug geometry by pose and doing the small rigid transforms in
        scalar Python removes duplicate transforms and the NumPy call overhead
        that dominated the per-frame overlay profile.
        """
        try:
            projection_model = self.model if model is None else model
            if not projection_model.has_distortion:
                return self._project_board_debug_pinhole(
                    board,
                    outline_pose,
                    axis_poses,
                    extra_points,
                    projection_model,
                )
        except Exception:
            return (
                np.zeros((4, 2), dtype=np.float64),
                [None] * len(axis_poses),
                [None] * len(extra_points),
            )
        outline = np.zeros((4, 2), dtype=np.float64)
        triads: list[Optional[list[tuple[int, int]]]] = [None] * len(axis_poses)
        extras: list[Optional[tuple[int, int]]] = [None] * len(extra_points)
        try:
            axis_rows = self._board_axis_rows[board.name]
            outer_rows = self._board_outer_rows[board.name]
            board_quaternion = self._board_quaternions[board.name]
            board_offset = self._board_offsets[board.name]
            requests: list[
                tuple[Any, Any, list[tuple[Any, tuple[str, int]]]]
            ] = []

            def add_request(position, rotation, points, slot) -> None:
                for request in requests:
                    if request[0] is position and request[1] is rotation:
                        request[2].append((points, slot))
                        return
                requests.append((position, rotation, [(points, slot)]))

            add_request(
                outline_pose[0], outline_pose[1], outer_rows, ("outline", 0)
            )
            for index, (position, rotation) in enumerate(axis_poses):
                add_request(position, rotation, axis_rows, ("triad", index))

            extra_rows: list[tuple[int, tuple[float, float, float]]] = []
            for index, point in enumerate(extra_points):
                if point is not None:
                    extra_rows.append(
                        (index, (float(point[0]), float(point[1]), float(point[2])))
                    )

            row_count = 0
            assignments: list[tuple[int, int, tuple[str, int]]] = []
            for _position, _rotation, items in requests:
                for points, slot in items:
                    assignments.append((row_count, len(points), slot))
                    row_count += len(points)
            for offset, (index, _point) in enumerate(extra_rows):
                assignments.append((row_count + offset, 1, ("extra", index)))
            row_count += len(extra_rows)
            if row_count == 0:
                return outline, triads, extras

            projection_model = self.model if model is None else model
            distortion = projection_model.has_distortion
            cam_x, cam_y, cam_z = self._camera_position_scalar
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = (
                self._camera_inv_scalar
            )
            fx = float(projection_model.fx)
            fy = float(projection_model.fy)
            cx = float(projection_model.cx)
            cy = float(projection_model.cy)
            projected = None if distortion else np.empty((row_count, 2), dtype=np.float64)
            transformed_all: Optional[list[tuple[float, float, float]]] = (
                [] if distortion else None
            )
            row = 0

            for position, rotation, items in requests:
                quaternion = _normalized_quaternion_tuple(rotation)
                rotation_matrix = _scalar_rotation_matrix(rotation, board_quaternion)
                rotated_offset = _scalar_rotate_quaternion(quaternion, board_offset)
                origin_x = float(position[0]) + rotated_offset[0]
                origin_y = float(position[1]) + rotated_offset[1]
                origin_z = float(position[2]) + rotated_offset[2]
                r00, r01, r02, r10, r11, r12, r20, r21, r22 = rotation_matrix
                for points, _slot in items:
                    for point in points:
                        px, py, pz = point
                        wx = r00 * px + r01 * py + r02 * pz + origin_x
                        wy = r10 * px + r11 * py + r12 * pz + origin_y
                        wz = r20 * px + r21 * py + r22 * pz + origin_z
                        if projected is not None:
                            vx = wx - cam_x
                            vy = wy - cam_y
                            vz = wz - cam_z
                            ox = vx * m00 + vy * m01 + vz * m02
                            oy = vx * m10 + vy * m11 + vz * m12
                            oz = vx * m20 + vy * m21 + vz * m22
                            if oz <= 1e-4:
                                return outline, triads, extras
                            inverse_depth = 1.0 / oz
                            u = fx * ox * inverse_depth + cx
                            v = fy * oy * inverse_depth + cy
                            if not (math.isfinite(u) and math.isfinite(v)):
                                return outline, triads, extras
                            projected[row, 0] = u
                            projected[row, 1] = v
                        else:
                            assert transformed_all is not None
                            transformed_all.append((wx, wy, wz))
                        row += 1

            for index, (px, py, pz) in extra_rows:
                if projected is not None:
                    vx = px - cam_x
                    vy = py - cam_y
                    vz = pz - cam_z
                    ox = vx * m00 + vy * m01 + vz * m02
                    oy = vx * m10 + vy * m11 + vz * m12
                    oz = vx * m20 + vy * m21 + vz * m22
                    if oz <= 1e-4:
                        return outline, triads, extras
                    inverse_depth = 1.0 / oz
                    u = fx * ox * inverse_depth + cx
                    v = fy * oy * inverse_depth + cy
                    if not (math.isfinite(u) and math.isfinite(v)):
                        return outline, triads, extras
                    projected[row, 0] = u
                    projected[row, 1] = v
                else:
                    assert transformed_all is not None
                    transformed_all.append((px, py, pz))
                row += 1

            if projected is None:
                assert transformed_all is not None
                projected = self._project_play_points(
                    np.asarray(transformed_all, dtype=np.float64), projection_model
                )
                if projected is None or projected.shape != (row_count, 2):
                    return outline, triads, extras

            for start, count, (kind, index) in assignments:
                if kind == "outline":
                    outline = projected[start : start + count]
                elif kind == "triad":
                    triads[index] = [
                        (round(float(point[0])), round(float(point[1])))
                        for point in projected[start : start + 4]
                    ]
                else:
                    point = projected[start]
                    extras[index] = (
                        round(float(point[0])),
                        round(float(point[1])),
                    )
            return outline, triads, extras
        except Exception:
            return outline, triads, extras

    def _project_board_debug_pinhole(
        self,
        board: BoardSpec,
        outline_pose,
        axis_poses,
        extra_points,
        projection_model: CameraModel,
    ):
        """Fast path for an undistorted camera: project every point in one pass.

        The generic path below builds request/assignment tables so that poses
        shared between the outline and axis triads are transformed only once
        and distorted cameras can still go through ``projectPoints``.  That
        bookkeeping was a measurable part of the 30 Hz overlay cost; with the
        common pinhole camera we can share transforms by identity and write
        projected output directly.
        """
        try:
            outer_rows, axis_rows, board_quaternion, board_offset = (
                self._board_debug_geometry[board.name]
            )
            cam_x, cam_y, cam_z = self._camera_position_scalar
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = (
                self._camera_inv_scalar
            )
            fx = float(projection_model.fx)
            fy = float(projection_model.fy)
            cx = float(projection_model.cx)
            cy = float(projection_model.cy)
            isfinite = math.isfinite
            normalize_quat = _normalized_quaternion_tuple
            rotation_matrix = _rotation_matrix_from_quaternion
            rotate_quat = _scalar_rotate_quaternion

            position, rotation = outline_pose
            rx, ry, rz, rw = normalize_quat(rotation)
            quaternion = (rx, ry, rz, rw)
            r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                rotation_matrix(
                    rx, ry, rz, rw, board_quaternion
                )
            )
            offset_x, offset_y, offset_z = rotate_quat(
                quaternion, board_offset
            )
            ox = float(position[0]) + offset_x
            oy = float(position[1]) + offset_y
            oz = float(position[2]) + offset_z
            last_position = position
            last_rotation = rotation

            outline = np.empty((4, 2), dtype=np.float64)
            for row, (px, py, pz) in enumerate(outer_rows):
                wx = r00 * px + r01 * py + r02 * pz + ox
                wy = r10 * px + r11 * py + r12 * pz + oy
                wz = r20 * px + r21 * py + r22 * pz + oz
                vx = wx - cam_x
                vy = wy - cam_y
                vz = wz - cam_z
                oxp = vx * m00 + vy * m01 + vz * m02
                oyp = vx * m10 + vy * m11 + vz * m12
                ozp = vx * m20 + vy * m21 + vz * m22
                if ozp <= 1e-4:
                    return _debug_projection_failure(
                        len(axis_poses), len(extra_points)
                    )
                inverse_depth = 1.0 / ozp
                u = fx * oxp * inverse_depth + cx
                v = fy * oyp * inverse_depth + cy
                if not (isfinite(u) and isfinite(v)):
                    return _debug_projection_failure(
                        len(axis_poses), len(extra_points)
                    )
                outline[row, 0] = u
                outline[row, 1] = v

            triads: list[Optional[list[tuple[int, int]]]] = []
            for position, rotation in axis_poses:
                if position is not last_position or rotation is not last_rotation:
                    rx, ry, rz, rw = normalize_quat(rotation)
                    quaternion = (rx, ry, rz, rw)
                    r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                        rotation_matrix(
                            rx, ry, rz, rw, board_quaternion
                        )
                    )
                    offset_x, offset_y, offset_z = rotate_quat(
                        quaternion, board_offset
                    )
                    ox = float(position[0]) + offset_x
                    oy = float(position[1]) + offset_y
                    oz = float(position[2]) + offset_z
                    last_position = position
                    last_rotation = rotation
                quad: list[tuple[int, int]] = []
                for px, py, pz in axis_rows:
                    wx = r00 * px + r01 * py + r02 * pz + ox
                    wy = r10 * px + r11 * py + r12 * pz + oy
                    wz = r20 * px + r21 * py + r22 * pz + oz
                    vx = wx - cam_x
                    vy = wy - cam_y
                    vz = wz - cam_z
                    oxp = vx * m00 + vy * m01 + vz * m02
                    oyp = vx * m10 + vy * m11 + vz * m12
                    ozp = vx * m20 + vy * m21 + vz * m22
                    if ozp <= 1e-4:
                        return _debug_projection_failure(
                            len(axis_poses), len(extra_points)
                        )
                    inverse_depth = 1.0 / ozp
                    u = fx * oxp * inverse_depth + cx
                    v = fy * oyp * inverse_depth + cy
                    if not (isfinite(u) and isfinite(v)):
                        return _debug_projection_failure(
                            len(axis_poses), len(extra_points)
                        )
                    quad.append((round(u), round(v)))
                triads.append(quad)

            projected_extras: list[Optional[tuple[int, int]]] = []
            for point3 in extra_points:
                if point3 is None:
                    projected_extras.append(None)
                    continue
                wx = float(point3[0])
                wy = float(point3[1])
                wz = float(point3[2])
                vx = wx - cam_x
                vy = wy - cam_y
                vz = wz - cam_z
                oxp = vx * m00 + vy * m01 + vz * m02
                oyp = vx * m10 + vy * m11 + vz * m12
                ozp = vx * m20 + vy * m21 + vz * m22
                if ozp <= 1e-4:
                    return _debug_projection_failure(
                        len(axis_poses), len(extra_points)
                    )
                inverse_depth = 1.0 / ozp
                u = fx * oxp * inverse_depth + cx
                v = fy * oyp * inverse_depth + cy
                if not (isfinite(u) and isfinite(v)):
                    return _debug_projection_failure(
                        len(axis_poses), len(extra_points)
                    )
                projected_extras.append((round(u), round(v)))
            return outline, triads, projected_extras
        except Exception:
            return (
                np.zeros((4, 2), dtype=np.float64),
                [None] * len(axis_poses),
                [None] * len(extra_points),
            )

    def _project_board_outline(
        self,
        board: BoardSpec,
        position: np.ndarray,
        rotation: np.ndarray,
        model: CameraModel,
    ) -> np.ndarray:
        """Project the board outline into the current image for debug drawing."""
        try:
            points = board.outer_points
            q_view_board = multiply(rotation, board.object_quaternion)
            board_origin = position + rotate(rotation, board.object_offset)
            rotation_matrix = to_matrix(q_view_board)
            points_view = points @ rotation_matrix.T + board_origin
            projected = self._project_play_points(points_view, model)
            if projected is None or projected.shape != (len(points), 2):
                return np.zeros((4, 2), dtype=np.float64)
            return projected
        except Exception:
            return np.zeros((4, 2), dtype=np.float64)

    def object_states(self) -> dict[int, TrackedObject]:
        return dict(self.objects)

    def pose_at(self, marker_id: int, timestamp: float) -> Optional[ObjectPose]:
        tracker = self.objects.get(int(marker_id))
        if tracker is None:
            return None
        return tracker.pose_at(timestamp)

    def status(self) -> dict:
        with self._lock:
            timings = sorted(self._timings)
            full_timings = sorted(self._full_timings)
            detection_ms = float(self._detection_ms)
            full_detect_ms = float(self._full_detect_ms)
            error = self._error
        count = len(timings)
        percentile = (
            (timings[min(count - 1, int(count * 0.95))] if count else 0.0)
        )
        mean_detection = sum(timings) / count if count else 0.0
        full_count = len(full_timings)
        full_percentile = (
            full_timings[min(full_count - 1, int(full_count * 0.95))]
            if full_timings
            else 0.0
        )
        mean_full_detect = sum(full_timings) / full_count if full_count else 0.0
        with self._lock:
            backend = self._backend
        return {
            "backend": backend,
            "dictionary": self.dictionary_name,
            "detection_ms": round(detection_ms, 3),
            "detection_mean_ms": round(float(mean_detection), 3),
            "detection_p95_ms": round(float(percentile), 3),
            "full_detect_ms": round(full_detect_ms, 3),
            "full_detect_mean_ms": round(float(mean_full_detect), 3),
            "full_detect_p95_ms": round(float(full_percentile), 3),
            "error": error,
            "version": getattr(self._cv2, "__version__", "") if self._cv2 is not None else "",
            "width": self.detection_width,
            "opencv_threads": int(self._opencv_threads),
            "min_marker_side_px": round(float(self.min_marker_side_px), 2),
            "refine_pose": self.refine_pose,
            "boards": [tracker.status() for tracker in self.object_names.values()],
        }

    def close(self) -> None:
        self._detector = None
        with self._lock:
            self._last_estimates.clear()

    # ------------------------------------------------------------------
    # Preview helpers
    # ------------------------------------------------------------------
    def draw(
        self,
        frame_bgr,
        detections: dict[int, MarkerDetection],
        now: Optional[float] = None,
        *,
        driver_poses: Optional[dict[int, "DriverPosePreview"]] = None,
        marker_devices: Optional[dict[int, int]] = None,
        cv2_module=None,
        model: Optional[CameraModel] = None,
        label_layout: Optional[LabelLayout] = None,
    ):
        """Draw current detections and the poses actually sent to the driver.

        Raw per-frame PnP detections stay amber/orange.  When the fusion worker
        publishes its latest :class:`ComposedFrame`, each device's smooth and
        driver-predicted pose is drawn in cyan (including marker/pose offsets,
        source selection and the driver prediction horizon).  A large
        difference between a raw board detection and the driver pose turns the
        driver overlay magenta, adds a connector arrow and reports both the
        positional and angular delta.
        """
        cv2 = self._load_cv2() if cv2_module is None else cv2_module
        stamp = time.monotonic() if now is None else float(now)
        style = OverlayStyle.for_frame(frame_bgr)
        style_px = style.px
        style_font = style.font
        isfinite = math.isfinite
        hypot = math.hypot
        sqrt = math.sqrt
        degrees = math.degrees
        boards = self.boards
        project_board_debug = self._project_board_debug
        paint_axis_triad = self._paint_axis_triad
        if label_layout is None:
            label_layout = self._label_layout
            label_layout.begin_frame(stamp, style.width, style.height)
        label_blocks: list[
            tuple[
                int,
                str,
                tuple,
                tuple[float, float],
                tuple[LabelLine, ...],
            ]
        ] = []
        thin = style_px(1)
        medium = style_px(2)
        bold = style_px(3)
        text_thickness = max(2, medium)
        font_label = style_font(0.78)
        font_detail = style_font(0.72)
        font_driver = style_font(0.70)
        label_dx = style_px(6)
        label_dy = style_px(8)
        detail_dy = style_px(25)
        driver_dy = style_px(50)
        driver_label_dx = style_px(8)
        lost_arm = style_px(7)
        # Project with intrinsics matching the actual image dimensions even if
        # the caller forgot to update ``self.model`` after a camera fallback
        # picked a lower resolution.
        if model is None:
            model = self.model
        try:
            height, width = frame_bgr.shape[:2]
            if width > 0 and height > 0:
                model = model.scaled(width, height)
        except Exception:
            pass
        marker_devices = {
            int(marker_id): int(device_id)
            for marker_id, device_id in (marker_devices or {}).items()
        }
        previews = driver_poses
        device_boards: dict[int, BoardSpec] = {}
        marker_to_board = self._marker_to_board
        for marker_id, device_id in marker_devices.items():
            board_name = marker_to_board.get(marker_id)
            if board_name is None:
                continue
            board = boards.get(board_name)
            if board is not None:
                device_boards[device_id] = board
        drawn_devices: set[int] = set()

        # Corner quads for every detection in at most two OpenCV calls instead
        # of one or two per board on each preview frame.
        corner_inliers: list[np.ndarray] = []
        corner_outliers: list[np.ndarray] = []
        for detection in detections.values():
            outlier_ids = detection.outlier_ids
            # Draw the corners carried by this exact detection rather than
            # looking up ``_last_estimates``.  The tracking thread may already
            # have solved a newer frame while preview is rendering an older
            # one, which used to draw the newer frame's marker quads over the
            # older image.
            if detection.corners.size:
                corners = detection.corners
                if type(corners) is np.ndarray:
                    flat = corners.astype(np.int32)
                else:
                    flat = np.asarray(corners, dtype=np.int32)
                if flat.ndim != 2 or flat.shape[1] != 2:
                    flat = flat.reshape(-1, 2)
                marker_ids = tuple(detection.marker_ids)
                if marker_ids and flat.shape[0] == 4 * len(marker_ids):
                    if outlier_ids:
                        inlier_append = corner_inliers.append
                        outlier_append = corner_outliers.append
                        for index, marker_id in enumerate(marker_ids):
                            quad = flat[index * 4 : index * 4 + 4]
                            if int(marker_id) in outlier_ids:
                                outlier_append(quad)
                            else:
                                inlier_append(quad)
                    else:
                        inlier_append = corner_inliers.append
                        for index in range(len(marker_ids)):
                            inlier_append(flat[index * 4 : index * 4 + 4])
                else:
                    inlier_append = corner_inliers.append
                    for start in range(0, len(flat) - 3, 4):
                        inlier_append(flat[start : start + 4])
        if corner_inliers:
            cv2.polylines(
                frame_bgr, corner_inliers, True, CORNER_INLIER_COLOR, medium
            )
        if corner_outliers:
            cv2.polylines(
                frame_bgr, corner_outliers, True, CORNER_OUTLIER_COLOR, medium
            )

        for marker_id, detection in detections.items():
            board = boards.get(detection.board)
            if board is None:
                continue
            raw_position = detection.raw_position
            if not (
                type(raw_position) is np.ndarray
                and raw_position.dtype is _FLOAT64
                and raw_position.shape == (3,)
            ):
                raw_position = np.asarray(raw_position, dtype=np.float64).reshape(3)
            raw_rotation_raw = detection.raw_rotation
            if not (
                type(raw_rotation_raw) is np.ndarray
                and raw_rotation_raw.dtype is _FLOAT64
                and raw_rotation_raw.shape == (4,)
            ):
                raw_rotation_raw = np.asarray(
                    raw_rotation_raw, dtype=np.float64
                ).reshape(4)
            pos_x, pos_y, pos_z = raw_position.tolist()
            rot_x, rot_y, rot_z, rot_w = raw_rotation_raw.tolist()
            if (
                not (
                    isfinite(pos_x)
                    and isfinite(pos_y)
                    and isfinite(pos_z)
                    and isfinite(rot_x)
                    and isfinite(rot_y)
                    and isfinite(rot_z)
                    and isfinite(rot_w)
                )
                or hypot(rot_x, rot_y, rot_z, rot_w) < 0.5
            ):
                raw_position = np.asarray(detection.position, dtype=np.float64).reshape(3)
                raw_rotation = _normalized_quaternion_tuple(detection.rotation)
            else:
                length = sqrt(rot_x * rot_x + rot_y * rot_y + rot_z * rot_z + rot_w * rot_w)
                if not isfinite(length) or length < 1e-12:
                    raw_rotation = (0.0, 0.0, 0.0, 1.0)
                else:
                    inverse = 1.0 / length
                    raw_rotation = (
                        rot_x * inverse,
                        rot_y * inverse,
                        rot_z * inverse,
                        rot_w * inverse,
                    )

            device_id_opt = marker_devices.get(int(marker_id))
            device_key = int(device_id_opt) if device_id_opt is not None else None
            preview = (
                previews.get(device_key)
                if previews is not None and device_key is not None
                else None
            )
            marker_sourced = preview is not None and _source_is_markers(preview.source)
            use_driver_pose = bool(
                preview is not None and preview.pose.valid and marker_sourced
            )
            filtered = None
            outline_position: Any = raw_position
            outline_rotation: Any = raw_rotation
            if use_driver_pose and preview is not None:
                outline_position = preview.pose.position
                outline_rotation = preview.pose.rotation
            else:
                filtered = self.pose_at(marker_id, stamp)
                if filtered is not None:
                    outline_position = filtered.position
                    outline_rotation = filtered.rotation

            driver_line = ""
            driver_color = DRIVER_AXIS_COLOR
            # Thin the raw axes only when another pose triad is drawn at the
            # same origin: the amber centre line then stays visible inside the
            # two-pixel driver/RGB triad instead of being painted over.
            raw_thickness = medium
            axis_poses: list[tuple[Any, Any]] = []
            axis_styles: list[tuple[object, int]] = []
            extras: list[Optional[np.ndarray]] = []
            strong = False
            driver_axis_index = -1
            rgb_arrow_indices: Optional[tuple[int, int]] = None
            if use_driver_pose and preview is not None and device_key is not None:
                drawn_devices.add(int(device_key))
                delta_position = hypot(
                    float(preview.pose.position[0]) - float(raw_position[0]),
                    float(preview.pose.position[1]) - float(raw_position[1]),
                    float(preview.pose.position[2]) - float(raw_position[2]),
                )
                delta_angle = _quaternion_angle_between(
                    preview.pose.rotation, raw_rotation
                )
                strong = (
                    delta_position >= STRONG_DIFF_POSITION_M
                    or delta_angle >= STRONG_DIFF_ANGLE_RAD
                )
                if preview.stale:
                    driver_color = DRIVER_STALE_COLOR
                    thickness = medium
                elif strong:
                    driver_color = STRONG_DIFF_COLOR
                    thickness = bold
                else:
                    driver_color = DRIVER_AXIS_COLOR
                    thickness = medium
                driver_axis_index = len(axis_poses)
                axis_poses.append((preview.pose.position, preview.pose.rotation))
                axis_styles.append((driver_color, thickness))
                driver_line = (
                    ("STRONG " if strong else "")
                    + f"DRIVER {_device_name(device_key)} "
                    + f"{preview.source or '?'} +{preview.horizon_ms:.0f}ms "
                    + f"d={delta_position * 1000:.1f}mm "
                    + f"a={degrees(delta_angle):.1f}deg"
                    + (" STALE" if preview.stale else "")
                )
                raw_thickness = thin
            elif preview is None and filtered is not None:
                # No driver preview exists for this board yet: show the
                # smoothed EKF interpolation in RGB so motion is visible
                # immediately after startup, before the first fusion tick is
                # published.  When a preview does exist, the driver loop below
                # renders its actual source (markers, hands, body or lost), so
                # an extra RGB board triad would only duplicate it.
                axis_poses.append((filtered.position, filtered.rotation))
                axis_styles.append((None, medium))
                rgb_arrow_indices = (len(extras), len(extras) + 1)
                extras.append(filtered.position)
                extras.append(filtered.position + filtered.velocity * 0.08)
                raw_thickness = thin

            # Always show the current raw PnP detection in amber, on top of
            # the driver/RGB triad so the current frame remains readable.
            raw_axis_index = len(axis_poses)
            axis_poses.append((raw_position, raw_rotation))
            axis_styles.append((RAW_AXIS_COLOR, raw_thickness))
            outline, triads, extra_points = project_board_debug(
                board,
                (outline_position, outline_rotation),
                axis_poses,
                extras,
                model,
            )
            detection.board_corners = outline
            # Debug outlines are 4x2 arrays; truthiness preserves the exact
            # non-zero test of ndarray.any() without ufunc dispatch overhead.
            if type(outline) is np.ndarray and outline.shape == (4, 2):
                has_outline = bool(
                    outline[0, 0]
                    or outline[0, 1]
                    or outline[1, 0]
                    or outline[1, 1]
                    or outline[2, 0]
                    or outline[2, 1]
                    or outline[3, 0]
                    or outline[3, 1]
                )
            else:
                has_outline = bool(outline.any())
            if has_outline:
                cv2.polylines(
                    frame_bgr,
                    [outline.astype(np.int32)],
                    True,
                    BOARD_OUTLINE_COLOR,
                    thin,
                    cv2.LINE_AA,
                )
            driver_triad = (
                triads[driver_axis_index] if driver_axis_index >= 0 else None
            )
            raw_triad = triads[raw_axis_index]
            if strong and driver_triad is not None and raw_triad is not None:
                raw_point = raw_triad[0]
                driver_point = driver_triad[0]
                if raw_point != driver_point:
                    cv2.arrowedLine(
                        frame_bgr,
                        raw_point,
                        driver_point,
                        driver_color,
                        medium,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )
                cv2.circle(
                    frame_bgr,
                    driver_point,
                    label_dx,
                    driver_color,
                    medium,
                    cv2.LINE_AA,
                )
            if rgb_arrow_indices is not None:
                origin = extra_points[rgb_arrow_indices[0]]
                tip = extra_points[rgb_arrow_indices[1]]
                if origin is not None and tip is not None:
                    cv2.arrowedLine(
                        frame_bgr,
                        origin,
                        tip,
                        (0, 255, 255),
                        medium,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )
            for triad, (axis_color, axis_thickness) in zip(triads, axis_styles):
                if triad is not None:
                    paint_axis_triad(
                        cv2,
                        frame_bgr,
                        triad,
                        axis_color,
                        axis_thickness,
                        style,
                    )

            if detection.corners.size:
                centre_points = detection.corners
            elif outline.size:
                centre_points = outline
            else:
                centre_points = None
            centre_x = 0.0
            centre_y = 0.0
            if centre_points is not None:
                if (
                    type(centre_points) is np.ndarray
                    and centre_points.dtype is _FLOAT64
                    and centre_points.ndim == 2
                    and centre_points.shape[1] == 2
                ):
                    # Mean corner labels: summing in row order matches
                    # np.add.reduce(..., axis=0) bit-for-bit for these small
                    # float64 corner arrays without NumPy dispatch overhead.
                    rows = centre_points.tolist()
                    for row_x, row_y in rows:
                        centre_x += row_x
                        centre_y += row_y
                    count = float(len(rows))
                    centre_x /= count
                    centre_y /= count
                else:
                    centre = np.add.reduce(centre_points, axis=0) / len(centre_points)
                    centre_x = float(centre[0])
                    centre_y = float(centre[1])
            x = int(centre_x) + label_dx
            y = int(centre_y) - label_dy
            label = (
                f"{detection.board} {detection.state.value} "
                f"n={detection.marker_count} err={detection.reprojection_error:.1f}px "
                f"conf={detection.confidence:.2f}"
            )
            detail = (
                f"d={detection.distance:.2f}m "
                f"sp={detection.position_sigma * 1000:.1f}mm "
                f"sq={degrees(detection.orientation_sigma):.2f}deg"
            )
            board_lines = [
                LabelLine(
                    label,
                    font_label,
                    text_thickness,
                    (255, 240, 180),
                    0.0,
                ),
                LabelLine(
                    detail,
                    font_detail,
                    text_thickness,
                    (220, 220, 220),
                    float(detail_dy),
                ),
            ]
            if driver_line:
                board_lines.append(
                    LabelLine(
                        driver_line,
                        font_driver,
                        text_thickness,
                        driver_color,
                        float(driver_dy),
                    )
                )
            board_name = str(detection.board)
            label_blocks.append(
                (
                    0,
                    f"{board_name}:{marker_id}",
                    ("board", board_name, int(marker_id)),
                    (float(x), float(y)),
                    tuple(board_lines),
                )
            )

        # Show driver devices that are not tied to a freshly detected board:
        # hands/body/phone sources, predicted boards between detections, body
        # trackers, and lost devices.
        if previews is not None:
            for device_id in sorted(previews):
                if int(device_id) in drawn_devices:
                    continue
                preview = previews[device_id]
                pose = preview.pose
                source = preview.source or "?"
                if not pose.valid:
                    point = self._project_play_point(pose.position, model)
                    if point is not None:
                        px, py = point
                        arm = lost_arm
                        cv2.line(
                            frame_bgr,
                            (px - arm, py - arm),
                            (px + arm, py + arm),
                            DRIVER_LOST_COLOR,
                            medium,
                            cv2.LINE_AA,
                        )
                        cv2.line(
                            frame_bgr,
                            (px - arm, py + arm),
                            (px + arm, py - arm),
                            DRIVER_LOST_COLOR,
                            medium,
                            cv2.LINE_AA,
                        )
                        label_blocks.append(
                            (
                                1,
                                f"driver:{int(device_id)}:lost",
                                ("driver", int(device_id)),
                                (
                                    float(px + driver_label_dx),
                                    float(py - label_dx),
                                ),
                                (
                                    LabelLine(
                                        f"DRIVER {_device_name(device_id)} "
                                        f"{source} LOST",
                                        font_driver,
                                        text_thickness,
                                        DRIVER_LOST_COLOR,
                                        0.0,
                                    ),
                                ),
                            )
                        )
                    continue
                color = DRIVER_STALE_COLOR if preview.stale else DRIVER_AXIS_COLOR
                board = device_boards.get(int(device_id))
                if board is not None and _source_is_markers(source):
                    point = self._draw_axes(
                        cv2,
                        frame_bgr,
                        board,
                        pose.position,
                        pose.rotation,
                        color,
                        medium,
                        model,
                        style=style,
                    )
                else:
                    point = self._draw_pose_axes(
                        cv2,
                        frame_bgr,
                        pose,
                        color,
                        medium,
                        model,
                        style=style,
                    )
                if point is not None:
                    label = (
                        f"DRIVER {_device_name(device_id)} {source} "
                        f"+{preview.horizon_ms:.0f}ms"
                    )
                    if preview.stale:
                        label += " STALE"
                    if pose.orientation_only:
                        label += " ORIENT"
                    label_blocks.append(
                        (
                            1,
                            f"driver:{int(device_id)}",
                            ("driver", int(device_id)),
                            (
                                float(point[0] + driver_label_dx),
                                float(point[1] - label_dx),
                            ),
                            (
                                LabelLine(
                                    label,
                                    font_driver,
                                    text_thickness,
                                    color,
                                    0.0,
                                ),
                            ),
                        )
                    )
        prediction_ms = 0.0
        legend: Optional[_LegendLayout] = None
        if previews:
            for preview in previews.values():
                prediction_ms = preview.prediction_ms
                break
            try:
                legend = self._legend_layout(cv2, style, prediction_ms)
                if (
                    legend.width > legend.padding * 2 + legend.swatch
                    and legend.height < style.height
                ):
                    label_layout.reserve(
                        legend.left,
                        legend.top,
                        legend.left + legend.width + 1,
                        legend.top + legend.height + 1,
                    )
            except Exception:
                legend = None
        label_blocks.sort(key=_LABEL_SORT_KEY)
        for _priority, _sort_key, key, anchor, lines in label_blocks:
            # Measure each label row once and share the metrics between layout
            # and text recording instead of measuring it in both places.
            line_sizes = [
                text_size(cv2, line.text, line.font_scale, line.thickness)
                for line in lines
            ]
            origins = label_layout.place_block(
                key, anchor, lines, cv2, style, now=stamp, sizes=line_sizes
            )
            for line, origin, size in zip(lines, origins, line_sizes):
                put_text(
                    cv2,
                    frame_bgr,
                    line.text,
                    origin,
                    line.color,
                    font_scale=line.font_scale,
                    thickness=line.thickness,
                    style=style,
                    size=size,
                    margin=thin,
                )
        if previews:
            self._draw_legend(
                cv2,
                frame_bgr,
                prediction_ms,
                style=style,
                legend=legend,
            )
        return frame_bgr

    def _draw_pose_axes(
        self,
        cv2,
        frame,
        pose,
        color,
        thickness: int,
        model: Optional[CameraModel] = None,
        length_m: float = 0.05,
        style: Optional[OverlayStyle] = None,
    ) -> Optional[tuple[int, int]]:
        """Draw a device-frame RGB-style axis triad in one colour.

        Returns the projected origin so the caller can anchor a label without
        projecting the same point a second time.
        """
        try:
            if style is None:
                style = OverlayStyle.for_frame(frame)
            origin = pose.position
            ox = float(origin[0])
            oy = float(origin[1])
            oz = float(origin[2])
            qx, qy, qz, qw = _normalized_quaternion_tuple(pose.rotation)
            xx, yy, zz = qx * qx, qy * qy, qz * qz
            xy, xz, yz = qx * qy, qx * qz, qy * qz
            wx, wy, wz = qw * qx, qw * qy, qw * qz
            r00 = 1.0 - 2.0 * (yy + zz)
            r01 = 2.0 * (xy - wz)
            r02 = 2.0 * (xz + wy)
            r10 = 2.0 * (xy + wz)
            r11 = 1.0 - 2.0 * (xx + zz)
            r12 = 2.0 * (yz - wx)
            r20 = 2.0 * (xz - wy)
            r21 = 2.0 * (yz + wx)
            r22 = 1.0 - 2.0 * (xx + yy)
            length = float(length_m)
            projected = self._project_play_sequence(
                (
                    (ox, oy, oz),
                    (ox + length * r00, oy + length * r10, oz + length * r20),
                    (ox + length * r01, oy + length * r11, oz + length * r21),
                    (ox + length * r02, oy + length * r12, oz + length * r22),
                ),
                model,
            )
            if projected is None:
                return None
            points = [
                (round(float(point[0])), round(float(point[1])))
                for point in projected
            ]
            axis_origin, x_tip, y_tip, z_tip = points
            cv2.line(frame, axis_origin, x_tip, color, thickness, cv2.LINE_AA)
            cv2.line(frame, axis_origin, y_tip, color, thickness, cv2.LINE_AA)
            cv2.line(frame, axis_origin, z_tip, color, thickness, cv2.LINE_AA)
            cv2.circle(
                frame,
                axis_origin,
                style.px(2),
                (255, 255, 255),
                -1,
                cv2.LINE_AA,
            )
            return axis_origin
        except Exception:
            return None

    @staticmethod
    def _legend_cache_key(cv2, style: OverlayStyle, prediction_ms: float) -> tuple:
        real_cv2 = getattr(cv2, "real_cv2", cv2)
        return (
            id(real_cv2),
            round(float(style.scale), 6),
            int(style.width),
            int(style.height),
            int(round(float(prediction_ms))),
        )

    def _legend_layout(
        self,
        cv2,
        style: OverlayStyle,
        prediction_ms: float,
    ) -> _LegendLayout:
        cache_key = self._legend_cache_key(cv2, style, prediction_ms)
        cached = self._legend_layout_cache.get(cache_key)
        if cached is not None:
            return cached
        lines = (
            (RAW_AXIS_COLOR, "RAW current detection"),
            (
                DRIVER_AXIS_COLOR,
                f"DRIVER smooth+predict +{prediction_ms:.0f} ms",
            ),
            (
                STRONG_DIFF_COLOR,
                f"STRONG diff >= {STRONG_DIFF_POSITION_M * 1000:.0f} mm / "
                f"{math.degrees(STRONG_DIFF_ANGLE_RAD):.1f} deg",
            ),
        )
        font_scale = style.font(0.72)
        thickness = max(2, style.px(2))
        size_margin = style.px(2)
        padding = style.px(7)
        swatch = style.px(18)
        gap = style.px(7)
        line_height = style.px(26)
        samples = []
        text_height = 0
        baseline = 0
        text_width = 0
        for color, text in lines:
            width, height, depth = text_size(
                cv2, text, font_scale, thickness
            )
            samples.append((color, text))
            text_height = max(text_height, height)
            baseline = max(baseline, depth)
            text_width = max(text_width, width)
        width = min(
            max(1, style.width - size_margin * 2),
            padding * 2 + swatch + gap + text_width,
        )
        height = padding * 2 + line_height * len(lines)
        layout = _LegendLayout(
            left=size_margin,
            top=size_margin,
            width=width,
            height=height,
            samples=tuple(samples),
            font_scale=font_scale,
            thickness=thickness,
            padding=padding,
            swatch=swatch,
            gap=gap,
            line_height=line_height,
            text_height=text_height,
            line_width=max(2, style.px(2)),
            cache_key=cache_key,
        )
        if len(self._legend_layout_cache) >= 8:
            self._legend_layout_cache.clear()
        self._legend_layout_cache[cache_key] = layout
        return layout

    def _draw_legend(
        self,
        cv2,
        frame,
        prediction_ms: float,
        style: Optional[OverlayStyle] = None,
        legend: Optional[_LegendLayout] = None,
    ) -> None:
        try:
            if style is None:
                style = OverlayStyle.for_frame(frame)
            if legend is None:
                legend = self._legend_layout(cv2, style, prediction_ms)
            font_scale = legend.font_scale
            thickness = legend.thickness
            padding = legend.padding
            swatch = legend.swatch
            gap = legend.gap
            line_height = legend.line_height
            text_height = legend.text_height
            line_width = legend.line_width
            samples = legend.samples
            width = legend.width
            height = legend.height
            if width <= padding * 2 + swatch or height >= style.height:
                return
            left = legend.left
            top = legend.top
            mirrored = bool(getattr(cv2, "mirrors_preview", False))
            if isinstance(cv2, types.ModuleType) or mirrored:
                # The legend text is static for a given resolution and
                # prediction horizon.  Render it once into a small patch and
                # blit that patch on later frames instead of re-rasterising
                # three strings at 30 Hz.  In a mirrored preview the cached
                # patch holds the horizontally flipped geometry with upright
                # glyphs, so the later whole-frame flip restores the glyphs.
                real_cv2 = cv2.real_cv2 if mirrored else cv2
                key = (
                    id(real_cv2),
                    mirrored,
                    round(float(style.scale), 6),
                    int(style.width),
                    int(style.height),
                    int(round(float(prediction_ms))),
                )
                patch = self._legend_cache.get(key)
                if patch is None:
                    patch = np.empty(
                        (height + 1, width + 1, 3), dtype=np.uint8
                    )
                    patch[:] = LEGEND_BG_COLOR
                    patch_style = OverlayStyle(
                        style.scale, width + 1, height + 1
                    )
                    self._paint_legend_rows(
                        real_cv2,
                        patch,
                        samples,
                        font_scale=font_scale,
                        thickness=thickness,
                        style=patch_style,
                        left=0,
                        top=0,
                        padding=padding,
                        swatch=swatch,
                        gap=gap,
                        line_height=line_height,
                        text_height=text_height,
                        line_width=line_width,
                        mirror_max_x=(
                            patch.shape[1] - 1 if mirrored else None
                        ),
                    )
                    if mirrored:
                        patch = np.ascontiguousarray(patch[:, ::-1])
                    if len(self._legend_cache) >= 8:
                        self._legend_cache.clear()
                    self._legend_cache[key] = patch
                if (
                    top + patch.shape[0] <= style.height
                    and left + patch.shape[1] <= style.width
                ):
                    frame[
                        top : top + patch.shape[0],
                        left : left + patch.shape[1],
                    ] = patch
                return
            if isinstance(cv2, SceneCv2):
                # The vector recorder only needs the legend primitives once
                # per resolution and prediction horizon.  Reuse the immutable
                # recorded ops on later frames instead of re-measuring and
                # re-creating seven ops at 30 Hz.
                key = (
                    legend.cache_key
                    if legend is not None
                    else self._legend_cache_key(cv2, style, prediction_ms)
                )
                recorded = self._legend_recording_cache.get(key)
                if recorded is None:
                    legend_scene = OverlayScene(
                        int(style.width), int(style.height)
                    )
                    recorder = SceneCv2(legend_scene, cv2.real_cv2)
                    recorder.rectangle(
                        None,
                        (left, top),
                        (left + width, top + height),
                        LEGEND_BG_COLOR,
                        -1,
                    )
                    self._paint_legend_rows(
                        recorder,
                        None,
                        samples,
                        font_scale=font_scale,
                        thickness=thickness,
                        style=style,
                        left=left,
                        top=top,
                        padding=padding,
                        swatch=swatch,
                        gap=gap,
                        line_height=line_height,
                        text_height=text_height,
                        line_width=line_width,
                    )
                    recorded = tuple(legend_scene.ops)
                    if len(self._legend_recording_cache) >= 8:
                        self._legend_recording_cache.clear()
                    self._legend_recording_cache[key] = recorded
                cv2.scene.ops.extend(recorded)
                return
            cv2.rectangle(
                frame,
                (left, top),
                (left + width, top + height),
                LEGEND_BG_COLOR,
                -1,
            )
            self._paint_legend_rows(
                cv2,
                frame,
                samples,
                font_scale=font_scale,
                thickness=thickness,
                style=style,
                left=left,
                top=top,
                padding=padding,
                swatch=swatch,
                gap=gap,
                line_height=line_height,
                text_height=text_height,
                line_width=line_width,
            )
        except Exception:
            return

    def _paint_legend_rows(
        self,
        cv2,
        frame,
        samples,
        *,
        font_scale: float,
        thickness: int,
        style: OverlayStyle,
        left: int,
        top: int,
        padding: int,
        swatch: int,
        gap: int,
        line_height: int,
        text_height: int,
        line_width: int,
        mirror_max_x: Optional[int] = None,
    ) -> None:
        for index, (color, text) in enumerate(samples):
            row_top = top + padding + index * line_height
            center_y = row_top + max(1, text_height // 2)
            swatch_left = left + padding
            if mirror_max_x is None:
                swatch_start = (swatch_left, center_y)
                swatch_end = (swatch_left + swatch, center_y)
                text_x = swatch_left + swatch + gap
            else:
                swatch_start = (
                    mirror_max_x - swatch_left - swatch,
                    center_y,
                )
                swatch_end = (mirror_max_x - swatch_left, center_y)
                text_width, _height, _baseline = text_size(
                    cv2, text, font_scale, thickness
                )
                text_x = (
                    mirror_max_x - swatch_left - swatch - gap - text_width
                )
            cv2.line(
                frame,
                swatch_start,
                swatch_end,
                color,
                line_width,
                cv2.LINE_AA,
            )
            put_text(
                cv2,
                frame,
                text,
                (text_x, row_top + text_height),
                color,
                font_scale=font_scale,
                thickness=thickness,
                style=style,
            )

    def _board_anchor_play(
        self,
        board: BoardSpec,
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> np.ndarray:
        """Return the play-space point at the board's central-marker centre."""
        axis_points = self._axis_points.get(board.name)
        if axis_points is None:
            axis_points = board_axis_points(board)
        q_view_board = multiply(rotation, board.object_quaternion)
        origin_play = position + rotate(rotation, board.object_offset)
        return origin_play + rotate(q_view_board, axis_points[0])

    def _project_axis_triads(
        self,
        board: BoardSpec,
        poses,
        model: Optional[CameraModel] = None,
    ) -> list[Optional[list[tuple[int, int]]]]:
        """Project one or more board axis triads in a single batch."""
        try:
            axis_points = self._axis_points.get(board.name)
            if axis_points is None:
                axis_points = board_axis_points(board)
            chunks = []
            for position, rotation in poses:
                q_view_board = multiply(rotation, board.object_quaternion)
                origin_play = np.asarray(position, dtype=np.float64).reshape(3) + rotate(
                    rotation, board.object_offset
                )
                rotation_matrix = to_matrix(q_view_board)
                chunks.append(axis_points @ rotation_matrix.T + origin_play)
            if not chunks:
                return []
            combined = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            projected = self._project_play_points(combined, model)
            if projected is None or projected.shape != (len(chunks) * 4, 2):
                return [None] * len(chunks)
            result: list[Optional[list[tuple[int, int]]]] = []
            for index in range(len(chunks)):
                slice_points = projected[index * 4 : index * 4 + 4]
                result.append(
                    [
                        (round(float(point[0])), round(float(point[1])))
                        for point in slice_points
                    ]
                )
            return result
        except Exception:
            return [None] * len(poses)

    def _paint_axis_triad(
        self,
        cv2,
        frame,
        points: list[tuple[int, int]],
        color,
        thickness: int,
        style: OverlayStyle,
    ) -> None:
        origin, x_tip, y_tip, z_tip = points
        if type(cv2) is SceneCv2:
            # Recording a triad is the hottest primitive group in the marker
            # overlay: reuse the converted origin and resolved colour for all
            # three segments instead of replaying three proxy calls.
            ops = cv2.scene.ops
            origin_point = (float(origin[0]), float(origin[1]))
            stroke = int(thickness)
            append = ops.append
            if color is None:
                # RGB axes: X red, Y green, Z blue.
                for tip, rgb in (
                    (x_tip, (40, 40, 240)),
                    (y_tip, (40, 220, 40)),
                    (z_tip, (240, 160, 40)),
                ):
                    append(
                        _TUPLE_NEW(
                            LineOp,
                            (
                                origin_point,
                                (float(tip[0]), float(tip[1])),
                                rgb,
                                stroke,
                                False,
                                0.1,
                            ),
                        )
                    )
                append(
                    _TUPLE_NEW(
                        CircleOp,
                        (
                            origin_point,
                            float(max(2, style.px(thickness + 1))),
                            (255, 255, 255),
                            -1,
                        ),
                    )
                )
            else:
                color_value = _color(color)
                for tip in (x_tip, y_tip, z_tip):
                    append(
                        _TUPLE_NEW(
                            LineOp,
                            (
                                origin_point,
                                (float(tip[0]), float(tip[1])),
                                color_value,
                                stroke,
                                False,
                                0.1,
                            ),
                        )
                    )
            return
        line = cv2.line
        line_type = cv2.LINE_AA
        if color is None:
            # RGB axes: X red, Y green, Z blue.
            line(frame, origin, x_tip, (40, 40, 240), thickness, line_type)
            line(frame, origin, y_tip, (40, 220, 40), thickness, line_type)
            line(frame, origin, z_tip, (240, 160, 40), thickness, line_type)
            cv2.circle(
                frame,
                origin,
                max(2, style.px(thickness + 1)),
                (255, 255, 255),
                -1,
                line_type,
            )
        else:
            line(frame, origin, x_tip, color, thickness, line_type)
            line(frame, origin, y_tip, color, thickness, line_type)
            line(frame, origin, z_tip, color, thickness, line_type)

    def _draw_axes(
        self,
        cv2,
        frame,
        board: BoardSpec,
        position: np.ndarray,
        rotation: np.ndarray,
        color,
        thickness: int,
        model: Optional[CameraModel] = None,
        style: Optional[OverlayStyle] = None,
    ) -> Optional[tuple[int, int]]:
        try:
            if style is None:
                style = OverlayStyle.for_frame(frame)
            projected = self._project_axis_triads(
                board, [(position, rotation)], model
            )
            if not projected or projected[0] is None:
                return None
            self._paint_axis_triad(
                cv2, frame, projected[0], color, thickness, style
            )
            return projected[0][0]
        except Exception:
            return None

    def _project_play_sequence(self, points, model: Optional[CameraModel] = None):
        """Project a small sequence of play-space tuples without NumPy setup."""
        try:
            projection_model = self.model if model is None else model
            if projection_model.has_distortion:
                array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
                return self._project_play_points(array, projection_model)
            cam_x, cam_y, cam_z = self._camera_position_scalar
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = (
                self._camera_inv_scalar
            )
            fx = float(projection_model.fx)
            fy = float(projection_model.fy)
            cx = float(projection_model.cx)
            cy = float(projection_model.cy)
            result: list[tuple[float, float]] = []
            append = result.append
            for row in points:
                vx = float(row[0]) - cam_x
                vy = float(row[1]) - cam_y
                vz = float(row[2]) - cam_z
                ox = vx * m00 + vy * m01 + vz * m02
                oy = vx * m10 + vy * m11 + vz * m12
                oz = vx * m20 + vy * m21 + vz * m22
                if oz <= 1e-4:
                    return None
                inverse_depth = 1.0 / oz
                u = fx * ox * inverse_depth + cx
                v = fy * oy * inverse_depth + cy
                if not (math.isfinite(u) and math.isfinite(v)):
                    return None
                append((u, v))
            return result
        except Exception:
            return None

    def _project_play_points(self, positions, model: Optional[CameraModel] = None):
        try:
            projection_model = self.model if model is None else model
            points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
            if not projection_model.has_distortion and len(points) <= 24:
                # Preview geometry is tiny (typically 4-12 points).  Scalar
                # arithmetic on a contiguous output avoids the fixed NumPy
                # matmul/broadcast overhead on every board, which dominated the
                # draw profile at 30 Hz.  Larger or distorted projections use
                # the vectorised path below.
                cam_x, cam_y, cam_z = self._camera_position_scalar
                m00, m01, m02, m10, m11, m12, m20, m21, m22 = (
                    self._camera_inv_scalar
                )
                fx = float(projection_model.fx)
                fy = float(projection_model.fy)
                cx = float(projection_model.cx)
                cy = float(projection_model.cy)
                result = np.empty((len(points), 2), dtype=np.float64)
                for index in range(len(points)):
                    row = points[index]
                    vx = float(row[0]) - cam_x
                    vy = float(row[1]) - cam_y
                    vz = float(row[2]) - cam_z
                    ox = vx * m00 + vy * m01 + vz * m02
                    oy = vx * m10 + vy * m11 + vz * m12
                    oz = vx * m20 + vy * m21 + vz * m22
                    if oz <= 1e-4:
                        return None
                    inverse_depth = 1.0 / oz
                    u = fx * ox * inverse_depth + cx
                    v = fy * oy * inverse_depth + cy
                    if not (math.isfinite(u) and math.isfinite(v)):
                        return None
                    result[index, 0] = u
                    result[index, 1] = v
                return result
            optical = (points - self.camera_position) @ self._camera_inv_matrix_t
            depth = optical[:, 2]
            if np.any(depth <= 1e-4):
                return None
            if not projection_model.has_distortion:
                # Common uncalibrated path: pinhole projection in NumPy avoids
                # calling cv2.projectPoints once per outline, axis triad and
                # label anchor, which was a measurable share of preview time.
                inverse_depth = 1.0 / depth
                result = np.empty((len(optical), 2), dtype=np.float64)
                result[:, 0] = (
                    projection_model.fx * optical[:, 0] * inverse_depth
                    + projection_model.cx
                )
                result[:, 1] = (
                    projection_model.fy * optical[:, 1] * inverse_depth
                    + projection_model.cy
                )
                if not np.all(np.isfinite(result)):
                    return None
                return result
            cv2 = self._load_cv2()
            projected, _ = cv2.projectPoints(
                optical.reshape(-1, 1, 3),
                np.zeros(3),
                np.zeros(3),
                projection_model.matrix,
                projection_model.distortion,
            )
            result = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
            if not np.all(np.isfinite(result)):
                return None
            return result
        except Exception:
            return None

    def _project_play_point(
        self, position: np.ndarray, model: Optional[CameraModel] = None
    ):
        projected = self._project_play_points(
            np.asarray(position).reshape(1, 3), model
        )
        if projected is None:
            return None
        point = projected[0]
        return (round(point[0]), round(point[1]))


__all__ = ["BoardError", "BoardTracker", "MarkerDetection"]
