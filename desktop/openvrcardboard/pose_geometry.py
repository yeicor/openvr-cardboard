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

from .calibration import CameraModel, camera_optical_to_play
from .mathutil import (
    _camera_play_transform,
    _optical_point_to_play_transformed,
    _quaternion_from_matrix_components,
    clamp,
    from_two_vectors,
    normalize,
    yaw_only,
)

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
    points = points[:, :2].copy()
    finite = points[np.isfinite(points)]
    if (
        finite.size
        and finite.max() <= 1.5
        and finite.min() >= -0.5
    ):
        # MediaPipe normalised landmarks. Missing (NaN) points must not hide
        # the normalised range check from the remaining finite coordinates.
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
    length = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(length) or length < 1e-12:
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


def _orthonormal(forward, across):
    fx, fy, fz = _components3(forward)
    fx, fy, fz = _normalize_components(fx, fy, fz)
    ax, ay, az = _components3(across)
    dot = ax * fx + ay * fy + az * fz
    ax = ax - fx * dot
    ay = ay - fy * dot
    az = az - fz * dot
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length < 1e-8:
        ax, ay, az = _cross_components(fx, fy, fz, 0.0, 1.0, 0.0)
    ax, ay, az = _normalize_components(ax, ay, az)
    ux, uy, uz = _normalize_components(
        *_cross_components(fx, fy, fz, ax, ay, az)
    )
    nx, ny, nz = _normalize_components(
        *_cross_components(ux, uy, uz, fx, fy, fz)
    )
    return (
        np.array([fx, fy, fz], dtype=np.float64),
        np.array([nx, ny, nz], dtype=np.float64),
        np.array([ux, uy, uz], dtype=np.float64),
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
            dy = -math.sin(angle)
            dz = -math.cos(angle)
            denominator = max(1e-9, math.sqrt(dx * dx + dy * dy + dz * dz))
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
    return math.sqrt(dx * dx + dy * dy)


def _hand_inputs_from_pixels(pixels: np.ndarray) -> tuple[float, float]:
    wrist_x = float(pixels[HAND_WRIST, 0])
    wrist_y = float(pixels[HAND_WRIST, 1])
    palm_width = _distance2(
        float(pixels[HAND_INDEX_MCP, 0]),
        float(pixels[HAND_INDEX_MCP, 1]),
        float(pixels[HAND_PINKY_MCP, 0]),
        float(pixels[HAND_PINKY_MCP, 1]),
    )
    palm_length = _distance2(
        float(pixels[HAND_MIDDLE_MCP, 0]),
        float(pixels[HAND_MIDDLE_MCP, 1]),
        wrist_x,
        wrist_y,
    )
    if (
        not math.isfinite(palm_width)
        or not math.isfinite(palm_length)
        or palm_width < 1e-3
        or palm_length < 1e-3
    ):
        return 0.0, 0.0

    pinch_distance = _distance2(
        float(pixels[HAND_THUMB_TIP, 0]),
        float(pixels[HAND_THUMB_TIP, 1]),
        float(pixels[HAND_INDEX_TIP, 0]),
        float(pixels[HAND_INDEX_TIP, 1]),
    )
    pinch = (
        clamp(1.0 - (pinch_distance / palm_width - 0.15) / 0.85, 0.0, 1.0)
        if math.isfinite(pinch_distance)
        else 0.0
    )

    openness = 0.0
    fingertips = 0
    for tip in HAND_FINGERTIPS:
        distance = _distance2(
            float(pixels[tip, 0]),
            float(pixels[tip, 1]),
            wrist_x,
            wrist_y,
        )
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
    # The palm frame needs the wrist and all four knuckles.  Fingertips may be
    # missing (NaN) on occluded hands and are handled by the input helper.
    palm_indices = (
        HAND_WRIST,
        HAND_INDEX_MCP,
        HAND_MIDDLE_MCP,
        HAND_RING_MCP,
        HAND_PINKY_MCP,
    )
    for index in palm_indices:
        if not (
            math.isfinite(float(pixels[index, 0]))
            and math.isfinite(float(pixels[index, 1]))
        ):
            return None
    palm_width_px = _distance2(
        float(pixels[HAND_INDEX_MCP, 0]),
        float(pixels[HAND_INDEX_MCP, 1]),
        float(pixels[HAND_PINKY_MCP, 0]),
        float(pixels[HAND_PINKY_MCP, 1]),
    )
    if not math.isfinite(palm_width_px) or palm_width_px < 2.0:
        return None
    focal = max(1.0, 0.5 * (model.fx + model.fy))
    depth = focal * max(0.01, float(palm_width_m)) / palm_width_px
    depth = clamp(depth, min_depth_m, max_depth_m)

    def optical(index: int) -> np.ndarray:
        return model.unproject(float(pixels[index, 0]), float(pixels[index, 1]), depth)

    wrist = optical(HAND_WRIST)
    index_mcp = optical(HAND_INDEX_MCP)
    pinky_mcp = optical(HAND_PINKY_MCP)
    middle_mcp = optical(HAND_MIDDLE_MCP)
    ring_mcp = optical(HAND_RING_MCP)
    centre = (wrist + index_mcp + middle_mcp + ring_mcp + pinky_mcp) / 5.0
    forward_optical, across_optical, _ = _orthonormal(
        index_mcp - wrist, index_mcp - pinky_mcp
    )
    # Device frame: -Z along the fingers, +X to the anatomical right of the
    # hand. For a right hand the index is on the pinky side of +X and for a
    # left hand it is the other way around.
    sign = 1.0 if side == "left" else -1.0
    x_axis = across_optical * sign
    z_axis = -forward_optical
    fx, fy, fz = _components3(z_axis)
    xx, xy, xz = _components3(x_axis)
    yx, yy, yz = _normalize_components(
        *_cross_components(fx, fy, fz, xx, xy, xz)
    )
    y_axis = np.array([yx, yy, yz], dtype=np.float64)
    xx, xy, xz = _normalize_components(
        *_cross_components(yx, yy, yz, fx, fy, fz)
    )
    x_axis = np.array([xx, xy, xz], dtype=np.float64)
    optical_rotation = _basis_rotation(x_axis, y_axis, z_axis)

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
    pinch, grip = _hand_inputs_from_pixels(pixels)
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
    return all(math.isfinite(value) and value >= minimum for value in values)


def _visibility_score(visibility, index: int) -> float:
    """Return a finite visibility score, defaulting malformed input to 1."""
    if visibility is None:
        return 1.0
    try:
        value = float(visibility[index])
    except (TypeError, ValueError, IndexError, OverflowError):
        return 1.0
    return value if math.isfinite(value) else 0.0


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
    focal = max(1.0, 0.5 * (model.fx + model.fy))
    if not math.isfinite(focal):
        return None
    estimates: list[float] = []
    weights: list[float] = []
    pairs = (
        (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER, shoulder_width_m),
        (POSE_LEFT_HIP, POSE_RIGHT_HIP, hip_width_m),
    )
    two_columns = pixels.ndim == 2 and pixels.shape[1] == 2
    for left, right, real_width in pairs:
        if two_columns:
            dx = float(pixels[left, 0]) - float(pixels[right, 0])
            dy = float(pixels[left, 1]) - float(pixels[right, 1])
            if not (math.isfinite(dx) and math.isfinite(dy)):
                continue
            pixel_width = math.sqrt(dx * dx + dy * dy)
        else:
            pair = pixels[left] - pixels[right]
            if not np.all(np.isfinite(pair)):
                continue
            pixel_width = float(np.linalg.norm(pair))
        if not math.isfinite(pixel_width) or pixel_width <= 4.0:
            continue
        pair_visibility = min(
            _visibility_score(visibility, left),
            _visibility_score(visibility, right),
        )
        if pair_visibility < min_visibility:
            continue
        estimate = focal * float(real_width) / pixel_width
        if not math.isfinite(estimate) or estimate <= 0.0:
            continue
        estimates.append(estimate)
        weights.append(max(0.05, pair_visibility))

    # Torso height: shoulders to hips. This estimate is stable when the body
    # is rotated away from the camera, where width-based estimates collapse.
    torso_indices = (
        POSE_LEFT_SHOULDER,
        POSE_RIGHT_SHOULDER,
        POSE_LEFT_HIP,
        POSE_RIGHT_HIP,
    )
    if two_columns:
        torso_finite = True
        for index in torso_indices:
            if not (
                math.isfinite(float(pixels[index, 0]))
                and math.isfinite(float(pixels[index, 1]))
            ):
                torso_finite = False
                break
    else:
        torso_points = pixels[list(torso_indices)]
        torso_finite = bool(np.all(np.isfinite(torso_points)))
    if torso_finite and _visibility_ok(
        visibility, torso_indices, min_visibility
    ):
        if two_columns:
            shoulder_x = 0.5 * (
                float(pixels[POSE_LEFT_SHOULDER, 0])
                + float(pixels[POSE_RIGHT_SHOULDER, 0])
            )
            shoulder_y = 0.5 * (
                float(pixels[POSE_LEFT_SHOULDER, 1])
                + float(pixels[POSE_RIGHT_SHOULDER, 1])
            )
            hip_x = 0.5 * (
                float(pixels[POSE_LEFT_HIP, 0])
                + float(pixels[POSE_RIGHT_HIP, 0])
            )
            hip_y = 0.5 * (
                float(pixels[POSE_LEFT_HIP, 1])
                + float(pixels[POSE_RIGHT_HIP, 1])
            )
            dx = shoulder_x - hip_x
            dy = shoulder_y - hip_y
            torso_height = math.sqrt(dx * dx + dy * dy)
        else:
            shoulder_mid = 0.5 * (
                pixels[POSE_LEFT_SHOULDER] + pixels[POSE_RIGHT_SHOULDER]
            )
            hip_mid = 0.5 * (pixels[POSE_LEFT_HIP] + pixels[POSE_RIGHT_HIP])
            torso_height = float(np.linalg.norm(shoulder_mid - hip_mid))
        if math.isfinite(torso_height) and torso_height > 4.0:
            torso_visibility = min(
                _visibility_score(visibility, index)
                for index in torso_indices
            )
            estimate = focal * 0.50 / torso_height
            if math.isfinite(estimate) and estimate > 0.0:
                estimates.append(estimate)
                weights.append(max(0.05, torso_visibility))

    if not estimates:
        return None
    order = np.argsort(np.asarray(estimates, dtype=np.float64))
    ordered_estimates = np.asarray(estimates, dtype=np.float64)[order]
    ordered_weights = np.asarray(weights, dtype=np.float64)[order]
    cumulative = np.cumsum(ordered_weights)
    median_index = int(
        np.searchsorted(cumulative, 0.5 * float(cumulative[-1]))
    )
    median_index = min(median_index, len(ordered_estimates) - 1)
    return clamp(float(ordered_estimates[median_index]), 0.4, 8.0)


def _yaw_from_direction(direction, forward=(0.0, 0.0, -1.0)) -> np.ndarray:
    x, _, z = _components3(direction)
    horizontal_length = math.sqrt(x * x + z * z)
    if horizontal_length < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    nx, _, nz = _normalize_components(x, 0.0, z)
    return yaw_only(
        from_two_vectors(
            forward, np.array([nx, 0.0, nz], dtype=np.float64)
        )
    )


def sanitize_body_scale(value) -> float:
    """Return a finite body scale, using the neutral value for bad input."""
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(scale):
        return 1.0
    return clamp(scale, 0.2, 3.0)


def sanitize_position_offset(value) -> np.ndarray:
    """Return a finite three-component play-space offset."""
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
    if not math.isfinite(depth) or depth <= 0.0:
        return None

    transform = _camera_play_transform(camera_position, camera_rotation)
    play_cache: dict[int, np.ndarray] = {}

    def play(index: int) -> np.ndarray:
        cached = play_cache.get(index)
        if cached is None:
            optical = model.unproject(
                float(pixels[index, 0]), float(pixels[index, 1]), depth
            )
            cached = _optical_point_to_play_transformed(transform, optical)
            play_cache[index] = cached
        return cached

    visible_cache: dict[tuple[int, ...], bool] = {}

    def visible(indices: tuple[int, ...]) -> bool:
        cached = visible_cache.get(indices)
        if cached is not None:
            return cached
        result = _visibility_ok(visibility, indices, min_visibility)
        if result:
            for index in indices:
                if not (
                    math.isfinite(float(pixels[index, 0]))
                    and math.isfinite(float(pixels[index, 1]))
                ):
                    result = False
                    break
        visible_cache[indices] = result
        return result

    def finite_point(point: np.ndarray) -> bool:
        return (
            math.isfinite(float(point[0]))
            and math.isfinite(float(point[1]))
            and math.isfinite(float(point[2]))
        )

    def safe_midpoint(left: int, right: int) -> Optional[np.ndarray]:
        left_point = play(left)
        right_point = play(right)
        left_ok = finite_point(left_point)
        right_ok = finite_point(right_point)
        if left_ok and right_ok:
            return 0.5 * (left_point + right_point)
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
        anchor = np.zeros(3, dtype=np.float64)
    scale = sanitize_body_scale(body_scale)
    offset = sanitize_position_offset(position_offset)

    def scaled(point: np.ndarray) -> np.ndarray:
        return anchor + (point - anchor) * scale + offset

    candidate_specs = (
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
    accepted = body_joint_names(roles)
    joints: dict[str, np.ndarray] = {}
    for role, index, required in candidate_specs:
        if accepted is not None and role not in accepted:
            continue
        if index is None:
            point = hips_mid if role == "hips" else shoulder_mid
        else:
            point = play(index)
        if point is None or not finite_point(point):
            continue
        if not visible(required):
            continue
        joints[role] = scaled(point)

    # Yaw from the hip line, falling back to the shoulder line when the hips
    # are not visible or half-turned.
    left_hip = play(POSE_LEFT_HIP)
    right_hip = play(POSE_RIGHT_HIP)
    left_shoulder = play(POSE_LEFT_SHOULDER)
    right_shoulder = play(POSE_RIGHT_SHOULDER)
    body_yaw = normalize(np.array([0.0, 0.0, 0.0, 1.0]))
    if (
        hips_visible
        and finite_point(left_hip)
        and finite_point(right_hip)
    ):
        body_yaw = _yaw_from_direction(right_hip - left_hip)
        if np.linalg.norm(_horizontal(right_hip - left_hip)) < 0.05:
            if finite_point(left_shoulder) and finite_point(right_shoulder):
                body_yaw = _yaw_from_direction(right_shoulder - left_shoulder)
    elif (
        shoulders_visible
        and finite_point(left_shoulder)
        and finite_point(right_shoulder)
    ):
        body_yaw = _yaw_from_direction(right_shoulder - left_shoulder)

    rotations: dict[str, np.ndarray] = {}
    for role in joints:
        if role in ("left_foot", "right_foot"):
            heel = POSE_LEFT_HEEL if role == "left_foot" else POSE_RIGHT_HEEL
            toe = POSE_LEFT_FOOT if role == "left_foot" else POSE_RIGHT_FOOT
            if visible((heel, toe)):
                heel_point = play(heel)
                toe_point = play(toe)
                if finite_point(heel_point) and finite_point(toe_point):
                    rotations[role] = _yaw_from_direction(toe_point - heel_point)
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
