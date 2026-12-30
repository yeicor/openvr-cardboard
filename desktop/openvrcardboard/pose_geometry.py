"""MediaPipe landmark geometry for hand and body tracking.

These helpers turn MediaPipe's normalised image landmarks into play-space
poses. They are plain numpy so they can be tested without a camera, model or
MediaPipe installation; :mod:`openvrcardboard.pose_tracking` owns the optional
runtime and the tracker classes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from .calibration import CameraModel, _undistort_normalized, camera_optical_to_play
from .mathutil import (
    _camera_play_transform,
    _quaternion_from_matrix_components,
    clamp,
    normalize,
)

_FLOAT64_DTYPE = np.dtype(np.float64)
_ORIGINAL_UNPROJECT = CameraModel.unproject
_ISFINITE = math.isfinite
_SQRT = math.sqrt
_SIN = math.sin
_COS = math.cos
_ATAN2 = math.atan2
_ACOS = math.acos
_PI = math.pi
_DEFAULT_YAW_FORWARD = (0.0, 0.0, -1.0)


def _default_unproject(model: CameraModel) -> bool:
    return (
        type(model) is CameraModel
        and CameraModel.unproject is _ORIGINAL_UNPROJECT
    )


def _unproject_components_cached(
    model: CameraModel, u: float, v: float, depth: float
) -> tuple[float, float, float]:
    depth = float(depth)
    if not _ISFINITE(depth) or depth < 1e-4:
        depth = 1e-4
    xd = (float(u) - model.cx) / model.fx
    yd = (float(v) - model.cy) / model.fy
    if model._has_distortion:
        x, y = _undistort_normalized(xd, yd, model._coefficients)
    else:
        x, y = xd, yd
    return x * depth, y * depth, depth


def _point_components(point) -> tuple[float, float, float]:
    if (
        isinstance(point, np.ndarray)
        and point.ndim == 1
        and point.shape[0] == 3
    ):
        return float(point[0]), float(point[1]), float(point[2])
    raw = np.asarray(point, dtype=np.float64).reshape(3)
    return float(raw[0]), float(raw[1]), float(raw[2])


def _optical_components_to_play(
    transform, vx: float, vy: float, vz: float
) -> tuple[float, float, float]:
    px, py, pz, qx, qy, qz, qw, ox, oy, oz, ow = transform
    # Inline the two vector rotations (same arithmetic order as
    # _rotate_normalized) because this runs for every unprojected landmark.
    tx = 2.0 * (oy * vz - oz * vy)
    ty = 2.0 * (oz * vx - ox * vz)
    tz = 2.0 * (ox * vy - oy * vx)
    vx, vy, vz = (
        vx + ow * tx + (oy * tz - oz * ty),
        vy + ow * ty + (oz * tx - ox * tz),
        vz + ow * tz + (ox * ty - oy * tx),
    )
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    vx, vy, vz = (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )
    return px + vx, py + vy, pz + vz

HAND_WRIST = 0
HAND_INDEX_MCP = 5
HAND_MIDDLE_MCP = 9
HAND_RING_MCP = 13
HAND_PINKY_MCP = 17
HAND_THUMB_TIP = 4
HAND_INDEX_TIP = 8
HAND_MIDDLE_TIP = 12
HAND_RING_TIP = 16
HAND_PINKY_TIP = 20
HAND_FINGERTIPS = (8, 12, 16, 20)

# MediaPipe Pose landmark indices.
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_HIP = 23
POSE_RIGHT_HIP = 24
POSE_LEFT_KNEE = 25
POSE_RIGHT_KNEE = 26
POSE_LEFT_ANKLE = 27
POSE_RIGHT_ANKLE = 28
POSE_LEFT_HEEL = 29
POSE_RIGHT_HEEL = 30
POSE_LEFT_FOOT = 31
POSE_RIGHT_FOOT = 32

# Driver tracker roles are named from the user's point of view ("waist"),
# while MediaPipe's landmark names are anatomical ("hips"). A role can map to
# more than one body joint so explicit tracker configurations keep working.
BODY_ROLE_JOINTS = {
    "waist": ("hips",),
    "pelvis": ("hips",),
    "spine_base": ("hips",),
    "chest": ("chest",),
    "spine_chest": ("chest",),
    "neck": ("chest",),
    "upper_chest": ("chest",),
    "left_foot": ("left_foot",),
    "left_ankle": ("left_foot",),
    "left_toe": ("left_foot",),
    "right_foot": ("right_foot",),
    "right_ankle": ("right_foot",),
    "right_toe": ("right_foot",),
    "left_shoulder": ("left_shoulder",),
    "left_clavicle": ("left_shoulder",),
    "right_shoulder": ("right_shoulder",),
    "right_clavicle": ("right_shoulder",),
    "left_hand": ("left_hand",),
    "left_wrist": ("left_hand",),
    "right_hand": ("right_hand",),
    "right_wrist": ("right_hand",),
    "left_knee": ("left_knee",),
    "right_knee": ("right_knee",),
    "head": ("head",),
}

# (joint role, landmark index or None for a midpoint, visibility indices).
# Kept at module scope so every frame reuses the immutable tuples.
_BODY_CANDIDATE_SPECS = (
    ("hips", None, (POSE_LEFT_HIP, POSE_RIGHT_HIP)),
    ("chest", None, (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER)),
    ("left_foot", POSE_LEFT_ANKLE, (POSE_LEFT_ANKLE,)),
    ("right_foot", POSE_RIGHT_ANKLE, (POSE_RIGHT_ANKLE,)),
    ("left_shoulder", POSE_LEFT_SHOULDER, (POSE_LEFT_SHOULDER,)),
    ("right_shoulder", POSE_RIGHT_SHOULDER, (POSE_RIGHT_SHOULDER,)),
    ("left_hand", POSE_LEFT_WRIST, (POSE_LEFT_WRIST,)),
    ("right_hand", POSE_RIGHT_WRIST, (POSE_RIGHT_WRIST,)),
    ("left_knee", POSE_LEFT_KNEE, (POSE_LEFT_KNEE,)),
    ("right_knee", POSE_RIGHT_KNEE, (POSE_RIGHT_KNEE,)),
    ("head", 0, (0,)),
)


def body_joint_names(roles: Optional[Iterable[str]]) -> Optional[set[str]]:
    """Expand tracker role names into body landmark names.

    ``None`` means every joint; an empty list means no joints. Keeping those
    two cases distinct lets a user disable body trackers without disabling the
    body detector used for controller/HMD fallback.
    """
    if roles is None:
        return None
    names: set[str] = set()
    for role in roles:
        names.update(BODY_ROLE_JOINTS.get(role, (role,)))
    return names


class TrackingUnavailable(RuntimeError):
    """Raised when MediaPipe is not installed or cannot start."""


@dataclass(slots=True)
class HandObservation:
    side: str
    position: np.ndarray
    rotation: np.ndarray
    pinch: float
    grip: float
    # 21 x 2 pixel coordinates, kept for preview drawing.
    landmarks: np.ndarray = field(default_factory=lambda: np.zeros((21, 2)))
    depth: float = 0.0
    confidence: float = 1.0
    valid: bool = True
    timestamp: float = 0.0

    def copy(self) -> "HandObservation":
        return HandObservation(
            side=self.side,
            position=self.position.copy(),
            rotation=self.rotation.copy(),
            pinch=float(self.pinch),
            grip=float(self.grip),
            landmarks=self.landmarks.copy(),
            depth=float(self.depth),
            confidence=float(self.confidence),
            valid=bool(self.valid),
            timestamp=float(self.timestamp),
        )


@dataclass(slots=True)
class BodyObservation:
    # Play-space joint positions keyed by tracker role.
    joints: dict[str, np.ndarray] = field(default_factory=dict)
    # Yaw-only orientations keyed by tracker role.
    rotations: dict[str, np.ndarray] = field(default_factory=dict)
    landmarks: np.ndarray = field(default_factory=lambda: np.zeros((33, 2)))
    depth: float = 0.0
    confidence: float = 1.0
    valid: bool = True
    timestamp: float = 0.0

    def copy(self) -> "BodyObservation":
        return BodyObservation(
            joints={key: value.copy() for key, value in self.joints.items()},
            rotations={key: value.copy() for key, value in self.rotations.items()},
            landmarks=self.landmarks.copy(),
            depth=float(self.depth),
            confidence=float(self.confidence),
            valid=bool(self.valid),
            timestamp=float(self.timestamp),
        )


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def _pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        raise ValueError("landmarks must be an N x 2 array")
    if points.shape[1] == 2:
        points = points.copy()
    else:
        points = points[:, :2].copy()
    # Fast path for complete finite landmarks: min/max are finite exactly when
    # every coordinate is finite, avoiding the boolean mask allocation on the
    # common all-visible frame.
    low = float(points.min())
    high = float(points.max())
    if _ISFINITE(low) and _ISFINITE(high):
        scale = high <= 1.5 and low >= -0.5
    else:
        # MediaPipe normalised landmarks. Missing (NaN) points must not hide
        # the normalised range check from the remaining finite coordinates.
        finite = points[np.isfinite(points)]
        scale = bool(
            finite.size
            and finite.max() <= 1.5
            and finite.min() >= -0.5
        )
    if scale:
        points[:, 0] *= max(1, width)
        points[:, 1] *= max(1, height)
    return points


def _components3(value) -> tuple[float, float, float]:
    if (
        isinstance(value, np.ndarray)
        and value.ndim == 1
        and value.shape[0] == 3
        and value.dtype == np.float64
    ):
        return float(value[0]), float(value[1]), float(value[2])
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return float(value[0]), float(value[1]), float(value[2])
    vector = np.asarray(value, dtype=np.float64).reshape(3)
    return float(vector[0]), float(vector[1]), float(vector[2])


def _normalize_components(
    x: float, y: float, z: float
) -> tuple[float, float, float]:
    length = _SQRT(x * x + y * y + z * z)
    if not _ISFINITE(length) or length < 1e-12:
        return (0.0, 0.0, 1.0)
    return (x / length, y / length, z / length)


def _cross_components(
    ax: float, ay: float, az: float, bx: float, by: float, bz: float
) -> tuple[float, float, float]:
    return (
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    )


def _basis_rotation(x_axis, y_axis, z_axis) -> np.ndarray:
    xx, xy, xz = _components3(x_axis)
    yx, yy, yz = _components3(y_axis)
    zx, zy, zz = _components3(z_axis)
    return _quaternion_from_matrix_components(
        xx, yx, zx, xy, yy, zy, xz, yz, zz
    )


def _orthonormal_components(fx, fy, fz, ax, ay, az):
    fx, fy, fz = _normalize_components(fx, fy, fz)
    dot = ax * fx + ay * fy + az * fz
    ax = ax - fx * dot
    ay = ay - fy * dot
    az = az - fz * dot
    length = _SQRT(ax * ax + ay * ay + az * az)
    if length < 1e-8:
        ax, ay, az = _cross_components(fx, fy, fz, 0.0, 1.0, 0.0)
    ax, ay, az = _normalize_components(ax, ay, az)
    ux, uy, uz = _normalize_components(
        *_cross_components(fx, fy, fz, ax, ay, az)
    )
    nx, ny, nz = _normalize_components(
        *_cross_components(ux, uy, uz, fx, fy, fz)
    )
    return (fx, fy, fz), (nx, ny, nz), (ux, uy, uz)


def _orthonormal(forward, across):
    fx, fy, fz = _components3(forward)
    ax, ay, az = _components3(across)
    forward_components, across_components, up_components = (
        _orthonormal_components(fx, fy, fz, ax, ay, az)
    )
    return (
        np.array(forward_components, dtype=np.float64),
        np.array(across_components, dtype=np.float64),
        np.array(up_components, dtype=np.float64),
    )


def normalize_vector(value) -> np.ndarray:
    x, y, z = _normalize_components(*_components3(value))
    return np.array([x, y, z], dtype=np.float64)


HAND_MODEL_FINGERS = (
    # mcp, pip, dip, tip, local x, finger fan
    (5, 6, 7, 8, -0.50, -0.03),
    (9, 10, 11, 12, -0.17, 0.00),
    (13, 14, 15, 16, 0.17, 0.03),
    (17, 18, 19, 20, 0.50, 0.07),
)


def hand_model_points(
    palm_width_m: float = 0.085,
    grip: float = 0.0,
    pinch: float = 0.0,
    side: str = "right",
) -> np.ndarray:
    """Return a canonical 21-joint hand model in the hand's local frame.

    The origin is the palm centroid used by :func:`hand_pose_from_landmarks`,
    +X is across the palm, +Y is the palm normal, and the fingers extend along
    -Z.  Coordinates are scaled from the measured palm width so the projected
    preview follows the tracked hand's actual size and play-space pose.
    ``grip`` curls the fingers toward the palm and ``pinch`` brings the thumb
    and index tips together.
    """
    scale = max(0.03, float(palm_width_m))
    grip = clamp(float(grip), 0.0, 1.0)
    pinch = clamp(float(pinch), 0.0, 1.0)
    points = np.zeros((21, 3), dtype=np.float64)
    # The wrist and the four MCPs average to the origin: 0.80 - 4 * 0.20 = 0.
    points[HAND_WRIST] = (0.0, 0.0, 0.80 * scale)
    for mcp, pip, dip, tip, x, fan in HAND_MODEL_FINGERS:
        cx = x * scale
        cy = 0.0
        cz = -0.20 * scale
        points[mcp] = (cx, cy, cz)
        for joint, length, curl in (
            (pip, 0.45, 0.35),
            (dip, 0.30, 0.70),
            (tip, 0.22, 1.05),
        ):
            angle = grip * curl
            dx = fan
            dy = -_SIN(angle)
            dz = -_COS(angle)
            denominator = max(1e-9, _SQRT(dx * dx + dy * dy + dz * dz))
            step = length * scale
            cx = cx + (dx / denominator) * step
            cy = cy + (dy / denominator) * step
            cz = cz + (dz / denominator) * step
            points[joint] = (cx, cy, cz)
    # Thumb chain: CMC, MCP, IP, tip, on the index side of the palm.
    points[1] = (-0.28 * scale, 0.0, 0.50 * scale)
    points[2] = (-0.55 * scale, 0.0, 0.38 * scale)
    points[3] = (-0.74 * scale, -0.04 * scale, 0.16 * scale)
    points[4] = (-0.88 * scale, -0.06 * scale, -0.06 * scale)
    if pinch > 0.0:
        middle = 0.5 * (points[HAND_THUMB_TIP] + points[HAND_INDEX_TIP])
        blend = 0.55 * pinch
        points[HAND_THUMB_TIP] += (middle - points[HAND_THUMB_TIP]) * blend
        points[HAND_INDEX_TIP] += (middle - points[HAND_INDEX_TIP]) * blend
    # The device frame's +X follows the anatomical right side; left hands
    # mirror the canonical right-hand layout around the palm normal.
    if str(side).lower() == "left":
        points[:, 0] *= -1.0
    return points


def _distance2(x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x1 - x2
    dy = y1 - y2
    return _SQRT(dx * dx + dy * dy)


def _hand_inputs_from_points(rows) -> tuple[float, float]:
    wrist_x, wrist_y = rows[HAND_WRIST]
    index_x, index_y = rows[HAND_INDEX_MCP]
    pinky_x, pinky_y = rows[HAND_PINKY_MCP]
    dx = index_x - pinky_x
    dy = index_y - pinky_y
    palm_width = math.sqrt(dx * dx + dy * dy)
    middle_x, middle_y = rows[HAND_MIDDLE_MCP]
    dx = middle_x - wrist_x
    dy = middle_y - wrist_y
    palm_length = math.sqrt(dx * dx + dy * dy)
    if (
        not math.isfinite(palm_width)
        or not math.isfinite(palm_length)
        or palm_width < 1e-3
        or palm_length < 1e-3
    ):
        return 0.0, 0.0

    thumb_x, thumb_y = rows[HAND_THUMB_TIP]
    index_tip_x, index_tip_y = rows[HAND_INDEX_TIP]
    dx = thumb_x - index_tip_x
    dy = thumb_y - index_tip_y
    pinch_distance = math.sqrt(dx * dx + dy * dy)
    pinch = (
        clamp(1.0 - (pinch_distance / palm_width - 0.15) / 0.85, 0.0, 1.0)
        if math.isfinite(pinch_distance)
        else 0.0
    )

    openness = 0.0
    fingertips = 0
    for tip in HAND_FINGERTIPS:
        tip_x, tip_y = rows[tip]
        dx = tip_x - wrist_x
        dy = tip_y - wrist_y
        distance = math.sqrt(dx * dx + dy * dy)
        if not math.isfinite(distance):
            continue
        fingertips += 1
        openness += clamp((distance / palm_length - 0.75) / 1.05, 0.0, 1.0)
    grip = (
        clamp(1.0 - openness / fingertips, 0.0, 1.0)
        if fingertips
        else 0.0
    )
    return pinch, grip


def _hand_inputs_from_pixels(pixels: np.ndarray) -> tuple[float, float]:
    return _hand_inputs_from_points(pixels[:21, :2].tolist())

def hand_inputs_from_landmarks(pixels: np.ndarray) -> tuple[float, float]:
    """Return ``(pinch, grip)`` in 0..1 from 21 hand pixels.

    Missing/non-finite landmarks (for example occluded fingers left as NaN by
    the landmark smoother) are skipped instead of propagating NaN inputs to
    the controllers.
    """
    try:
        pixels = np.asarray(pixels, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if pixels.ndim != 2 or pixels.shape[0] < 21 or pixels.shape[1] < 2:
        return 0.0, 0.0
    return _hand_inputs_from_pixels(pixels[:21, :2])


def hand_pose_from_landmarks(
    landmarks,
    model: CameraModel,
    camera_position,
    camera_rotation,
    palm_width_m: float = 0.085,
    side: str = "right",
    max_depth_m: float = 6.0,
    min_depth_m: float = 0.12,
) -> Optional[HandObservation]:
    """Turn 21 normalised/pixel hand landmarks into a play-space pose."""
    side = str(side).lower()
    height, width = model.height, model.width
    try:
        pixels = _pixels(np.asarray(landmarks, dtype=np.float64), width, height)
    except (TypeError, ValueError, OverflowError):
        return None
    if pixels.shape[0] < 21:
        return None
    rows = pixels.tolist()
    # The palm frame needs the wrist and all four knuckles.  Fingertips may be
    # missing (NaN) on occluded hands and are handled by the input helper.
    palm_points = (
        rows[HAND_WRIST],
        rows[HAND_INDEX_MCP],
        rows[HAND_MIDDLE_MCP],
        rows[HAND_RING_MCP],
        rows[HAND_PINKY_MCP],
    )
    for point in palm_points:
        if not (math.isfinite(point[0]) and math.isfinite(point[1])):
            return None
    wrist_x, wrist_y = rows[HAND_WRIST]
    index_x, index_y = rows[HAND_INDEX_MCP]
    pinky_x, pinky_y = rows[HAND_PINKY_MCP]
    dx = index_x - pinky_x
    dy = index_y - pinky_y
    palm_width_px = math.sqrt(dx * dx + dy * dy)
    if not math.isfinite(palm_width_px) or palm_width_px < 2.0:
        return None
    default_unproject = _default_unproject(model)
    calibrated_geometry = model._has_distortion or model.fx != model.fy

    def optical(
        x: float, y: float, point_depth: float
    ) -> tuple[float, float, float]:
        if default_unproject:
            return _unproject_components_cached(model, x, y, point_depth)
        return _point_components(model.unproject(x, y, point_depth))

    # Estimate depth in undistorted normalised coordinates so lens distortion
    # and unequal fx/fy do not bias the apparent palm width. Scale the unit-ray
    # palm points by that depth below, which matches unprojecting directly at
    # the final depth while keeping five unproject calls per hand.
    index_ray = optical(index_x, index_y, 1.0)
    pinky_ray = optical(pinky_x, pinky_y, 1.0)
    ndx = index_ray[0] - pinky_ray[0]
    ndy = index_ray[1] - pinky_ray[1]
    palm_width_normalized = math.sqrt(ndx * ndx + ndy * ndy)
    if (
        not math.isfinite(palm_width_normalized)
        or palm_width_normalized <= 1e-9
    ):
        return None
    depth = max(0.01, float(palm_width_m)) / palm_width_normalized
    depth = clamp(depth, min_depth_m, max_depth_m)

    middle_x, middle_y = rows[HAND_MIDDLE_MCP]
    ring_x, ring_y = rows[HAND_RING_MCP]
    wrist_ray = optical(wrist_x, wrist_y, 1.0)
    middle_ray = optical(middle_x, middle_y, 1.0)
    ring_ray = optical(ring_x, ring_y, 1.0)
    wrist = (
        wrist_ray[0] * depth,
        wrist_ray[1] * depth,
        depth,
    )
    index_mcp = (
        index_ray[0] * depth,
        index_ray[1] * depth,
        depth,
    )
    pinky_mcp = (
        pinky_ray[0] * depth,
        pinky_ray[1] * depth,
        depth,
    )
    middle_mcp = (
        middle_ray[0] * depth,
        middle_ray[1] * depth,
        depth,
    )
    ring_mcp = (
        ring_ray[0] * depth,
        ring_ray[1] * depth,
        depth,
    )
    cx = (
        ((((wrist[0] + index_mcp[0]) + middle_mcp[0]) + ring_mcp[0])
        + pinky_mcp[0]) / 5.0
    )
    cy = (
        ((((wrist[1] + index_mcp[1]) + middle_mcp[1]) + ring_mcp[1])
        + pinky_mcp[1]) / 5.0
    )
    cz = (
        ((((wrist[2] + index_mcp[2]) + middle_mcp[2]) + ring_mcp[2])
        + pinky_mcp[2]) / 5.0
    )
    forward_components, across_components, _ = _orthonormal_components(
        index_mcp[0] - wrist[0],
        index_mcp[1] - wrist[1],
        index_mcp[2] - wrist[2],
        index_mcp[0] - pinky_mcp[0],
        index_mcp[1] - pinky_mcp[1],
        index_mcp[2] - pinky_mcp[2],
    )
    # Device frame: -Z along the fingers, +X to the anatomical right of the
    # hand. For a right hand the index is on the pinky side of +X and for a
    # left hand it is the other way around.
    sign = 1.0 if side == "left" else -1.0
    fx, fy, fz = forward_components
    ax, ay, az = across_components
    zx, zy, zz = -fx, -fy, -fz
    xx, xy, xz = ax * sign, ay * sign, az * sign
    yx, yy, yz = _normalize_components(
        *_cross_components(zx, zy, zz, xx, xy, xz)
    )
    xx, xy, xz = _normalize_components(
        *_cross_components(yx, yy, yz, zx, zy, zz)
    )
    optical_rotation = _quaternion_from_matrix_components(
        xx, yx, zx, xy, yy, zy, xz, yz, zz
    )
    centre = np.array((cx, cy, cz), dtype=np.float64)

    position, rotation = camera_optical_to_play(
        camera_position, camera_rotation, centre, optical_rotation
    )
    for value in (
        float(position[0]),
        float(position[1]),
        float(position[2]),
        float(rotation[0]),
        float(rotation[1]),
        float(rotation[2]),
        float(rotation[3]),
    ):
        if not math.isfinite(value):
            return None
    if not calibrated_geometry:
        pinch, grip = _hand_inputs_from_points(rows)
    else:
        # Pinch and grip are length ratios.  On a distorted or anisotropic
        # camera raw pixel lengths are biased across the image (and between
        # horizontal and vertical features), so measure the ratio in the same
        # undistorted normalized coordinates used for depth.  The square-pixel
        # path below stays pixel-based and bit-for-bit unchanged.
        normalized_rows = list(rows)
        normalized_rows[HAND_WRIST] = (wrist_ray[0], wrist_ray[1])
        normalized_rows[HAND_INDEX_MCP] = (index_ray[0], index_ray[1])
        normalized_rows[HAND_MIDDLE_MCP] = (middle_ray[0], middle_ray[1])
        normalized_rows[HAND_RING_MCP] = (ring_ray[0], ring_ray[1])
        normalized_rows[HAND_PINKY_MCP] = (pinky_ray[0], pinky_ray[1])
        for index in (HAND_THUMB_TIP, *HAND_FINGERTIPS):
            tip_x, tip_y = rows[index]
            if math.isfinite(tip_x) and math.isfinite(tip_y):
                normalized_rows[index] = _normalized_ray_2d(
                    model, tip_x, tip_y
                )
            else:
                normalized_rows[index] = (tip_x, tip_y)
        pinch, grip = _hand_inputs_from_points(normalized_rows)
    return HandObservation(
        side=side,
        position=position,
        rotation=normalize(rotation),
        pinch=pinch,
        grip=grip,
        landmarks=pixels,
        depth=depth,
        confidence=1.0,
    )


def _visibility_ok(visibility, indices, minimum: float) -> bool:
    if visibility is None:
        return True
    try:
        values = [float(visibility[index]) for index in indices]
    except (TypeError, ValueError, IndexError, OverflowError):
        return True
    return all(_ISFINITE(value) and value >= minimum for value in values)


def _visibility_score(visibility, index: int) -> float:
    """Return a finite visibility score, defaulting malformed input to 1."""
    if visibility is None:
        return 1.0
    try:
        value = float(visibility[index])
    except (TypeError, ValueError, IndexError, OverflowError):
        return 1.0
    return value if _ISFINITE(value) else 0.0


def _normalized_ray_2d(model: CameraModel, u: float, v: float) -> tuple[float, float]:
    """Return an undistorted normalized image coordinate for one pixel."""
    xd = (float(u) - model.cx) / model.fx
    yd = (float(v) - model.cy) / model.fy
    if model._has_distortion:
        return _undistort_normalized(xd, yd, model._coefficients)
    return xd, yd


def _body_depth(
    pixels: np.ndarray,
    model: CameraModel,
    shoulder_width_m: float,
    hip_width_m: float,
    visibility=None,
    min_visibility: float = 0.0,
) -> Optional[float]:
    """Estimate body depth from visible body widths and torso height.

    Shoulder and hip widths shrink when the player turns, while the vertical
    shoulder-to-hip distance stays roughly constant. Taking a weighted median of
    all three estimates makes depth noticeably steadier than relying on a
    single pair, especially when one side of the body is partly occluded.
    Returns ``None`` when no finite, visible width or torso estimate exists
    instead of fabricating a fixed depth pose.
    """
    isfinite = _ISFINITE
    sqrt = _SQRT
    normalized_ray = _normalized_ray_2d
    focal = max(1.0, 0.5 * (model.fx + model.fy))
    if not isfinite(focal):
        return None
    # A plain square-pixel pinhole camera is exactly modelled by the legacy
    # focal approximation below.  Distortion or unequal fx/fy biases pixel
    # widths by several percent, so those cameras estimate depth from
    # undistorted normalized rays instead.
    calibrated_geometry = model._has_distortion or model.fx != model.fy
    estimates: list[float] = []
    weights: list[float] = []
    torso_indices = (
        POSE_LEFT_SHOULDER,
        POSE_RIGHT_SHOULDER,
        POSE_LEFT_HIP,
        POSE_RIGHT_HIP,
    )
    two_columns = pixels.ndim == 2 and pixels.shape[1] == 2
    if two_columns:
        shoulder_left = (
            float(pixels[POSE_LEFT_SHOULDER, 0]),
            float(pixels[POSE_LEFT_SHOULDER, 1]),
        )
        shoulder_right = (
            float(pixels[POSE_RIGHT_SHOULDER, 0]),
            float(pixels[POSE_RIGHT_SHOULDER, 1]),
        )
        hip_left = (
            float(pixels[POSE_LEFT_HIP, 0]),
            float(pixels[POSE_LEFT_HIP, 1]),
        )
        hip_right = (
            float(pixels[POSE_RIGHT_HIP, 0]),
            float(pixels[POSE_RIGHT_HIP, 1]),
        )

    fast_visibility = (
        type(visibility) is np.ndarray
        and visibility.ndim == 1
        and visibility.dtype == _FLOAT64_DTYPE
        and visibility.shape[0] > POSE_RIGHT_HIP
    )
    if visibility is None:
        shoulder_left_vis = 1.0
        shoulder_right_vis = 1.0
        hip_left_vis = 1.0
        hip_right_vis = 1.0
        torso_visibility_ok = True
    elif fast_visibility:
        raw_shoulder_left = float(visibility[POSE_LEFT_SHOULDER])
        raw_shoulder_right = float(visibility[POSE_RIGHT_SHOULDER])
        raw_hip_left = float(visibility[POSE_LEFT_HIP])
        raw_hip_right = float(visibility[POSE_RIGHT_HIP])
        shoulder_left_vis = (
            raw_shoulder_left if isfinite(raw_shoulder_left) else 0.0
        )
        shoulder_right_vis = (
            raw_shoulder_right if isfinite(raw_shoulder_right) else 0.0
        )
        hip_left_vis = raw_hip_left if isfinite(raw_hip_left) else 0.0
        hip_right_vis = raw_hip_right if isfinite(raw_hip_right) else 0.0
        torso_visibility_ok = (
            isfinite(raw_shoulder_left)
            and raw_shoulder_left >= min_visibility
            and isfinite(raw_shoulder_right)
            and raw_shoulder_right >= min_visibility
            and isfinite(raw_hip_left)
            and raw_hip_left >= min_visibility
            and isfinite(raw_hip_right)
            and raw_hip_right >= min_visibility
        )
    else:
        shoulder_left_vis = _visibility_score(
            visibility, POSE_LEFT_SHOULDER
        )
        shoulder_right_vis = _visibility_score(
            visibility, POSE_RIGHT_SHOULDER
        )
        hip_left_vis = _visibility_score(visibility, POSE_LEFT_HIP)
        hip_right_vis = _visibility_score(visibility, POSE_RIGHT_HIP)
        torso_visibility_ok = _visibility_ok(
            visibility, torso_indices, min_visibility
        )

    pair_visibilities = (
        (shoulder_left_vis, shoulder_right_vis),
        (hip_left_vis, hip_right_vis),
    )
    if two_columns:
        width_pairs = (
            (shoulder_left, shoulder_right, shoulder_width_m),
            (hip_left, hip_right, hip_width_m),
        )
        for (left, right, real_width), pair_scores in zip(
            width_pairs, pair_visibilities
        ):
            dx = left[0] - right[0]
            dy = left[1] - right[1]
            if not (isfinite(dx) and isfinite(dy)):
                continue
            pixel_width = sqrt(dx * dx + dy * dy)
            if not isfinite(pixel_width) or pixel_width <= 4.0:
                continue
            pair_visibility = min(pair_scores)
            if pair_visibility < min_visibility:
                continue
            if calibrated_geometry:
                left_x, left_y = normalized_ray(model, left[0], left[1])
                right_x, right_y = normalized_ray(
                    model, right[0], right[1]
                )
                ndx = left_x - right_x
                ndy = left_y - right_y
                normalized_width = sqrt(ndx * ndx + ndy * ndy)
                if (
                    not isfinite(normalized_width)
                    or normalized_width <= 1e-9
                ):
                    continue
                estimate = float(real_width) / normalized_width
            else:
                estimate = focal * float(real_width) / pixel_width
            if not isfinite(estimate) or estimate <= 0.0:
                continue
            estimates.append(estimate)
            weights.append(max(0.05, pair_visibility))
    else:
        row_pairs = (
            (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER, shoulder_width_m),
            (POSE_LEFT_HIP, POSE_RIGHT_HIP, hip_width_m),
        )
        for (left_index, right_index, real_width), pair_scores in zip(
            row_pairs, pair_visibilities
        ):
            pair = pixels[left_index] - pixels[right_index]
            if not np.all(np.isfinite(pair)):
                continue
            pixel_width = float(np.linalg.norm(pair))
            if not isfinite(pixel_width) or pixel_width <= 4.0:
                continue
            pair_visibility = min(pair_scores)
            if pair_visibility < min_visibility:
                continue
            if calibrated_geometry:
                left_x, left_y = normalized_ray(
                    model,
                    float(pixels[left_index, 0]),
                    float(pixels[left_index, 1]),
                )
                right_x, right_y = normalized_ray(
                    model,
                    float(pixels[right_index, 0]),
                    float(pixels[right_index, 1]),
                )
                ndx = left_x - right_x
                ndy = left_y - right_y
                norm_squared = ndx * ndx + ndy * ndy
                if pixels.shape[1] > 2:
                    extra = pixels[left_index, 2:] - pixels[right_index, 2:]
                    norm_squared += float(np.dot(extra, extra)) / (focal * focal)
                if not isfinite(norm_squared) or norm_squared <= 1e-18:
                    continue
                estimate = float(real_width) / sqrt(norm_squared)
            else:
                estimate = focal * float(real_width) / pixel_width
            if not isfinite(estimate) or estimate <= 0.0:
                continue
            estimates.append(estimate)
            weights.append(max(0.05, pair_visibility))

    # Torso height: shoulders to hips. This estimate is stable when the body
    # is rotated away from the camera, where width-based estimates collapse.
    if two_columns:
        torso_finite = True
        for point in (shoulder_left, shoulder_right, hip_left, hip_right):
            if not (isfinite(point[0]) and isfinite(point[1])):
                torso_finite = False
                break
    else:
        torso_points = pixels[list(torso_indices)]
        torso_finite = bool(np.all(np.isfinite(torso_points)))
    if torso_finite and torso_visibility_ok:
        if two_columns:
            shoulder_x = 0.5 * (shoulder_left[0] + shoulder_right[0])
            shoulder_y = 0.5 * (shoulder_left[1] + shoulder_right[1])
            hip_x = 0.5 * (hip_left[0] + hip_right[0])
            hip_y = 0.5 * (hip_left[1] + hip_right[1])
            dx = shoulder_x - hip_x
            dy = shoulder_y - hip_y
            torso_height = sqrt(dx * dx + dy * dy)
        else:
            shoulder_mid = 0.5 * (
                pixels[POSE_LEFT_SHOULDER] + pixels[POSE_RIGHT_SHOULDER]
            )
            hip_mid = 0.5 * (pixels[POSE_LEFT_HIP] + pixels[POSE_RIGHT_HIP])
            torso_height = float(np.linalg.norm(shoulder_mid - hip_mid))
        if isfinite(torso_height) and torso_height > 4.0:
            torso_visibility = min(
                shoulder_left_vis,
                shoulder_right_vis,
                hip_left_vis,
                hip_right_vis,
            )
            if calibrated_geometry:
                points_2d = (
                    (float(pixels[POSE_LEFT_SHOULDER, 0]), float(pixels[POSE_LEFT_SHOULDER, 1])),
                    (float(pixels[POSE_RIGHT_SHOULDER, 0]), float(pixels[POSE_RIGHT_SHOULDER, 1])),
                    (float(pixels[POSE_LEFT_HIP, 0]), float(pixels[POSE_LEFT_HIP, 1])),
                    (float(pixels[POSE_RIGHT_HIP, 0]), float(pixels[POSE_RIGHT_HIP, 1])),
                )
                rays = [normalized_ray(model, x, y) for x, y in points_2d]
                shoulder_nx = 0.5 * (rays[0][0] + rays[1][0])
                shoulder_ny = 0.5 * (rays[0][1] + rays[1][1])
                hip_nx = 0.5 * (rays[2][0] + rays[3][0])
                hip_ny = 0.5 * (rays[2][1] + rays[3][1])
                ndx = shoulder_nx - hip_nx
                ndy = shoulder_ny - hip_ny
                norm_squared = ndx * ndx + ndy * ndy
                if pixels.shape[1] > 2:
                    shoulder_extra = 0.5 * (
                        pixels[POSE_LEFT_SHOULDER, 2:]
                        + pixels[POSE_RIGHT_SHOULDER, 2:]
                    )
                    hip_extra = 0.5 * (
                        pixels[POSE_LEFT_HIP, 2:]
                        + pixels[POSE_RIGHT_HIP, 2:]
                    )
                    extra = shoulder_extra - hip_extra
                    norm_squared += float(np.dot(extra, extra)) / (
                        focal * focal
                    )
                estimate = (
                    0.50 / sqrt(norm_squared)
                    if isfinite(norm_squared) and norm_squared > 1e-18
                    else float("nan")
                )
            else:
                estimate = focal * 0.50 / torso_height
            if isfinite(estimate) and estimate > 0.0:
                estimates.append(estimate)
                weights.append(max(0.05, torso_visibility))

    if not estimates:
        return None
    if len(estimates) == 1:
        selected = estimates[0]
    else:
        order = sorted(range(len(estimates)), key=estimates.__getitem__)
        ordered_weights = [weights[index] for index in order]
        total = 0.0
        for weight in ordered_weights:
            total += weight
        threshold = 0.5 * total
        cumulative = 0.0
        selected = estimates[order[-1]]
        for position, index in enumerate(order):
            cumulative += ordered_weights[position]
            if cumulative >= threshold:
                selected = estimates[index]
                break
    return clamp(selected, 0.4, 8.0)

def _axis_angle_quaternion_components(
    ax: float, ay: float, az: float, angle_rad: float
) -> tuple[float, float, float, float]:
    length = _SQRT(ax * ax + ay * ay + az * az)
    if (
        not _ISFINITE(length)
        or length < 1e-12
        or not _ISFINITE(angle_rad)
    ):
        return (0.0, 0.0, 0.0, 1.0)
    half = float(angle_rad) * 0.5
    s = _SIN(half) / length
    return (ax * s, ay * s, az * s, _COS(half))


def _yaw_from_direction(
    direction, forward=_DEFAULT_YAW_FORWARD
) -> np.ndarray:
    isfinite = _ISFINITE
    sqrt = _SQRT
    cross = _cross_components
    axis_angle = _axis_angle_quaternion_components
    x, _, z = _components3(direction)
    horizontal_length = sqrt(x * x + z * z)
    if horizontal_length < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not isfinite(horizontal_length):
        nx, nz = 0.0, 1.0
    else:
        nx = x / horizontal_length
        nz = z / horizontal_length

    default_forward = forward is _DEFAULT_YAW_FORWARD
    if default_forward:
        # The default (-Z) forward vector is already unit length. Skipping
        # parsing and re-normalizing it preserves the exact arithmetic while
        # keeping the common body/foot yaw path fast.
        fx, fy, fz = 0.0, 0.0, -1.0
    else:
        if (
            isinstance(forward, np.ndarray)
            and forward.ndim == 1
            and forward.shape[0] == 3
            and forward.dtype.kind in "fiu"
        ):
            fx = float(forward[0])
            fy = float(forward[1])
            fz = float(forward[2])
        elif isinstance(forward, (tuple, list)) and len(forward) == 3:
            fx = float(forward[0])
            fy = float(forward[1])
            fz = float(forward[2])
        else:
            raw = np.asarray(forward, dtype=np.float64).reshape(3)
            fx = float(raw[0])
            fy = float(raw[1])
            fz = float(raw[2])
        forward_length = sqrt(fx * fx + fy * fy + fz * fz)
        if not isfinite(forward_length) or forward_length <= 1e-12:
            fx, fy, fz = 0.0, 0.0, 1.0
        else:
            fx = fx / forward_length
            fy = fy / forward_length
            fz = fz / forward_length

    bx = nx
    by = 0.0
    bz = nz
    across_length = sqrt(bx * bx + by * by + bz * bz)
    if not isfinite(across_length) or across_length <= 1e-12:
        bx, by, bz = 0.0, 0.0, 1.0
    else:
        bx = bx / across_length
        by = by / across_length
        bz = bz / across_length

    dot = fx * bx + fy * by + fz * bz
    if dot < -1.0:
        dot = -1.0
    elif dot > 1.0:
        dot = 1.0
    if dot > 0.999999:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    elif dot < -0.999999:
        cx, cy, cz = cross(fx, fy, fz, 1.0, 0.0, 0.0)
        if sqrt(cx * cx + cy * cy + cz * cz) < 1e-6:
            cx, cy, cz = cross(fx, fy, fz, 0.0, 1.0, 0.0)
        qx, qy, qz, qw = axis_angle(
            cx, cy, cz, _PI
        )
    else:
        cx, cy, cz = cross(fx, fy, fz, bx, by, bz)
        qx, qy, qz, qw = axis_angle(
            cx, cy, cz, _ACOS(dot)
        )

    q_length = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not isfinite(q_length) or q_length < 1e-12:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    else:
        inv = 1.0 / q_length
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv
    yaw = _ATAN2(
        2.0 * (qw * qy + qx * qz), 1.0 - 2.0 * (qy * qy + qx * qx)
    )
    if default_forward:
        # Equivalent to axis_angle(0, 1, 0, yaw) with the unit-axis
        # normalization and divisions folded away bit-for-bit.
        half = yaw * 0.5
        s = _SIN(half)
        return np.array((0.0 * s, s, 0.0 * s, _COS(half)), dtype=np.float64)
    rx, ry, rz, rw = axis_angle(0.0, 1.0, 0.0, yaw)
    return np.array((rx, ry, rz, rw), dtype=np.float64)

def sanitize_body_scale(value) -> float:
    """Return a finite body scale, using the neutral value for bad input."""
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not _ISFINITE(scale):
        return 1.0
    return clamp(scale, 0.2, 3.0)


def sanitize_position_offset(value) -> np.ndarray:
    """Return a finite three-component play-space offset."""
    if type(value) in (tuple, list) and len(value) == 3:
        try:
            x = float(value[0])
            y = float(value[1])
            z = float(value[2])
        except (TypeError, ValueError, OverflowError):
            return np.zeros(3, dtype=np.float64)
        if _ISFINITE(x) and _ISFINITE(y) and _ISFINITE(z):
            return np.array((x, y, z), dtype=np.float64)
        return np.zeros(3, dtype=np.float64)
    try:
        offset = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return np.zeros(3, dtype=np.float64)
    if offset.shape != (3,) or not np.all(np.isfinite(offset)):
        return np.zeros(3, dtype=np.float64)
    return offset.copy()


def body_pose_from_landmarks(
    landmarks,
    model: CameraModel,
    camera_position,
    camera_rotation,
    shoulder_width_m: float = 0.40,
    hip_width_m: float = 0.32,
    body_scale: float = 1.0,
    position_offset=(0.0, 0.0, 0.0),
    roles: Optional[Iterable[str]] = None,
    visibility=None,
    min_visibility: float = 0.0,
    depth: Optional[float] = None,
) -> Optional[BodyObservation]:
    """Map MediaPipe Pose landmarks to play-space tracker poses.

    Landmarks below ``min_visibility`` are not turned into joints. That keeps a
    tracker from snapping to a hallucinated occluded limb, which MediaPipe
    sometimes reports with a confident-looking but impossible position.
    """
    isfinite = _ISFINITE
    sqrt = _SQRT
    try:
        pixels = _pixels(
            np.asarray(landmarks, dtype=np.float64), model.width, model.height
        )
    except (TypeError, ValueError, OverflowError):
        return None
    if pixels.shape[0] < 33:
        return None
    if depth is None:
        estimated_depth = _body_depth(
            pixels,
            model,
            shoulder_width_m,
            hip_width_m,
            visibility=visibility,
            min_visibility=min_visibility,
        )
        if estimated_depth is None:
            # Keep the observation object for callers that inspect visibility,
            # but do not invent a fixed-depth pose from invisible/occluded
            # body landmarks.
            return BodyObservation(
                joints={},
                rotations={},
                landmarks=pixels,
                depth=0.0,
                confidence=0.0,
            )
        depth = estimated_depth
    try:
        depth = float(depth)
    except (TypeError, ValueError, OverflowError):
        return None
    if not isfinite(depth) or depth <= 0.0:
        return None

    transform = _camera_play_transform(camera_position, camera_rotation)
    points = pixels[:33].tolist()
    default_unproject = _default_unproject(model)
    unproject_cached = _unproject_components_cached
    point_components = _point_components
    optical_to_play = _optical_components_to_play
    yaw_from_direction = _yaw_from_direction
    play_cache: list[Optional[tuple[float, float, float]]] = [None] * 33
    play_finite = [False] * 33

    def play(index: int) -> tuple[float, float, float]:
        cached = play_cache[index]
        if cached is None:
            u, v = points[index]
            if default_unproject:
                optical_x, optical_y, optical_z = unproject_cached(
                    model, u, v, depth
                )
            else:
                optical_x, optical_y, optical_z = point_components(
                    model.unproject(u, v, depth)
                )
            cached = optical_to_play(
                transform, optical_x, optical_y, optical_z
            )
            play_cache[index] = cached
            play_finite[index] = (
                isfinite(cached[0])
                and isfinite(cached[1])
                and isfinite(cached[2])
            )
        return cached

    if (
        type(visibility) is np.ndarray
        and visibility.dtype == _FLOAT64_DTYPE
        and visibility.ndim == 1
        and visibility.shape[0] >= 33
    ):
        visibility_values = visibility.tolist()
    else:
        visibility_values = None

    if visibility is None or visibility_values is not None:
        # Common path: avoid tuple-keyed cache hashing and per-call closure
        # dispatch; the visibility and pixel checks are cheap and the list is
        # already materialised.
        def visible(indices: tuple[int, ...]) -> bool:
            if visibility_values is not None:
                for index in indices:
                    px, py = points[index]
                    if not (isfinite(px) and isfinite(py)):
                        return False
                    value = visibility_values[index]
                    if not (isfinite(value) and value >= min_visibility):
                        return False
                return True
            for index in indices:
                px, py = points[index]
                if not (isfinite(px) and isfinite(py)):
                    return False
            return True
    else:
        visible_cache: dict[tuple[int, ...], bool] = {}

        def visible(indices: tuple[int, ...]) -> bool:
            cached = visible_cache.get(indices)
            if cached is not None:
                return cached
            result = _visibility_ok(visibility, indices, min_visibility)
            if result:
                for index in indices:
                    px, py = points[index]
                    if not (isfinite(px) and isfinite(py)):
                        result = False
                        break
            visible_cache[indices] = result
            return result

    def finite_point(point: tuple[float, float, float]) -> bool:
        return (
            isfinite(point[0])
            and isfinite(point[1])
            and isfinite(point[2])
        )

    def safe_midpoint(
        left: int, right: int
    ) -> Optional[tuple[float, float, float]]:
        left_point = play_cache[left]
        if left_point is None:
            left_point = play(left)
        right_point = play_cache[right]
        if right_point is None:
            right_point = play(right)
        left_ok = play_finite[left]
        right_ok = play_finite[right]
        if left_ok and right_ok:
            return (
                0.5 * (left_point[0] + right_point[0]),
                0.5 * (left_point[1] + right_point[1]),
                0.5 * (left_point[2] + right_point[2]),
            )
        if left_ok:
            return left_point
        if right_ok:
            return right_point
        return None

    hips_mid = safe_midpoint(POSE_LEFT_HIP, POSE_RIGHT_HIP)
    shoulder_mid = safe_midpoint(POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER)
    hips_visible = visible((POSE_LEFT_HIP, POSE_RIGHT_HIP))
    shoulders_visible = visible((POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER))
    if (hips_visible or not shoulders_visible) and hips_mid is not None:
        anchor = hips_mid
    elif shoulder_mid is not None:
        anchor = shoulder_mid
    elif hips_mid is not None:
        anchor = hips_mid
    else:
        anchor = (0.0, 0.0, 0.0)
    scale = sanitize_body_scale(body_scale)
    offset = sanitize_position_offset(position_offset)
    offset_x = float(offset[0])
    offset_y = float(offset[1])
    offset_z = float(offset[2])
    anchor_x, anchor_y, anchor_z = anchor

    accepted = body_joint_names(roles)
    joints: dict[str, np.ndarray] = {}
    for role, index, required in _BODY_CANDIDATE_SPECS:
        if accepted is not None and role not in accepted:
            continue
        if index is None:
            point = hips_mid if role == "hips" else shoulder_mid
            if point is None or not finite_point(point):
                continue
        else:
            point = play_cache[index]
            if point is None:
                point = play(index)
            if not play_finite[index]:
                continue
        if role == "hips":
            visible_ok = hips_visible
        elif role == "chest":
            visible_ok = shoulders_visible
        else:
            visible_ok = visible(required)
        if not visible_ok:
            continue
        point_x, point_y, point_z = point
        joints[role] = np.array(
            (
                anchor_x + (point_x - anchor_x) * scale + offset_x,
                anchor_y + (point_y - anchor_y) * scale + offset_y,
                anchor_z + (point_z - anchor_z) * scale + offset_z,
            ),
            dtype=np.float64,
        )

    # The hip/shoulder line runs across the body, from its right side to its
    # left side in play space. Yaw turns the reference forward (-Z) to face
    # perpendicular to that line: for a body facing -Z with right at +X, the
    # across vector is +X and the forward vector is -Z.
    left_hip = play_cache[POSE_LEFT_HIP]
    right_hip = play_cache[POSE_RIGHT_HIP]
    left_shoulder = play_cache[POSE_LEFT_SHOULDER]
    right_shoulder = play_cache[POSE_RIGHT_SHOULDER]
    body_yaw: Optional[np.ndarray] = None
    if (
        hips_visible
        and left_hip is not None
        and right_hip is not None
        and play_finite[POSE_LEFT_HIP]
        and play_finite[POSE_RIGHT_HIP]
    ):
        hip_dx = right_hip[0] - left_hip[0]
        hip_dz = right_hip[2] - left_hip[2]
        body_yaw = yaw_from_direction((hip_dz, 0.0, -hip_dx))
        if sqrt(hip_dx * hip_dx + hip_dz * hip_dz) < 0.05:
            if (
                left_shoulder is not None
                and right_shoulder is not None
                and play_finite[POSE_LEFT_SHOULDER]
                and play_finite[POSE_RIGHT_SHOULDER]
            ):
                shoulder_dx = right_shoulder[0] - left_shoulder[0]
                shoulder_dz = right_shoulder[2] - left_shoulder[2]
                body_yaw = yaw_from_direction(
                    (shoulder_dz, 0.0, -shoulder_dx)
                )
    elif (
        shoulders_visible
        and left_shoulder is not None
        and right_shoulder is not None
        and play_finite[POSE_LEFT_SHOULDER]
        and play_finite[POSE_RIGHT_SHOULDER]
    ):
        shoulder_dx = right_shoulder[0] - left_shoulder[0]
        shoulder_dz = right_shoulder[2] - left_shoulder[2]
        body_yaw = yaw_from_direction((shoulder_dz, 0.0, -shoulder_dx))

    if body_yaw is None:
        body_yaw = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
    rotations: dict[str, np.ndarray] = {}
    for role in joints:
        if role in ("left_foot", "right_foot"):
            heel = POSE_LEFT_HEEL if role == "left_foot" else POSE_RIGHT_HEEL
            toe = POSE_LEFT_FOOT if role == "left_foot" else POSE_RIGHT_FOOT
            if visible((heel, toe)):
                heel_point = play_cache[heel]
                if heel_point is None:
                    heel_point = play(heel)
                toe_point = play_cache[toe]
                if toe_point is None:
                    toe_point = play(toe)
                if play_finite[heel] and play_finite[toe]:
                    rotations[role] = yaw_from_direction(
                        (
                            toe_point[0] - heel_point[0],
                            toe_point[1] - heel_point[1],
                            toe_point[2] - heel_point[2],
                        )
                    )
                else:
                    rotations[role] = body_yaw
            else:
                rotations[role] = body_yaw
        else:
            rotations[role] = body_yaw

    return BodyObservation(
        joints=joints,
        rotations=rotations,
        landmarks=pixels,
        depth=float(depth),
        confidence=1.0,
    )

def _horizontal(vector: np.ndarray) -> np.ndarray:
    result = np.asarray(vector, dtype=np.float64).reshape(3).copy()
    result[1] = 0.0
    return result


# ---------------------------------------------------------------------------
# MediaPipe Tasks wrappers
# ---------------------------------------------------------------------------
# Connection lists from the MediaPipe Tasks topology. Keeping them local means
# drawing works even before the optional MediaPipe import has happened.
HAND_CONNECTIONS = (
    (0, 1), (0, 5), (9, 13), (13, 17), (5, 9), (0, 17), (1, 2), (2, 3),
    (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14),
    (14, 15), (15, 16), (17, 18), (18, 19), (19, 20),
)
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)
