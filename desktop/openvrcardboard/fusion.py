"""Sensor fusion and pose composition.

This module turns raw tracking observations into the device poses and controller
inputs that the OpenVR driver consumes. It is deliberately free of OpenCV, Qt
and socket code so the behaviour can be unit tested headlessly.

Coordinate conventions
----------------------
* Play space is OpenVR: +X right, +Y up, -Z forward (the HMD looks down -Z).
* Marker and body poses arriving in ``TrackingSnapshot`` are already in play
  space.
* Phone quaternions arrive in the Android world frame (ENU) with the standard
  Android device axes (+X right, +Y up the screen, +Z out of the screen).
  Because OpenVR play space is also +X right / +Y up / +Z towards the viewer,
  only the world frame needs converting: ``q_play = R_x(-90°) * q_android``.
  The device axes are left untouched.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, cast

import numpy as np

from .config import TrackingConfig
from .filters import (  # noqa: F401 - re-exported for existing callers
    AdaptiveQuaternionFilter,
    LandmarkSmoother,
    OneEuroFilter,
    OneEuroVec3,
    _finite_vector,
    _smoothing_factor,
)
from .mathutil import (
    IDENTITY,
    clamp,
    conjugate,
    from_axis_angle,
    from_rotvec,
    multiply,
    normalize,
    rotate,
    to_rotvec,
)
from .protocol import ControllerInput, DeviceId
from .types import PhoneSample, Pose, TrackingSnapshot

_FLOAT64_DTYPE = np.dtype(np.float64)
_SQRT = math.sqrt
_ISFINITE = math.isfinite
_ATAN2 = math.atan2
_SIN = math.sin
_COS = math.cos
_EXP = math.exp
_ACOS = math.acos
_ZERO3 = np.zeros(3, dtype=np.float64)

# Android world frame (X east, Y north, Z up) -> OpenVR play frame
# (X right/east, Y up, Z south/backward).
ANDROID_TO_OPENVR = from_axis_angle((1.0, 0.0, 0.0), -math.pi / 2.0)

# Android Surface.ROTATION_* values -> rotation around the device screen normal
# (+Z device axis, which is the axis pointing towards the viewer).
SCREEN_ROTATIONS = {
    0: 0.0,
    1: math.pi / 2.0,
    2: math.pi,
    3: -math.pi / 2.0,
}


def _clock(value) -> float:
    """Return a finite clock value, replacing invalid input with monotonic time."""
    if type(value) is float:
        return value if _ISFINITE(value) else time.monotonic()
    if value is None:
        return time.monotonic()
    try:
        stamp = float(value)
    except (TypeError, ValueError, OverflowError):
        return time.monotonic()
    return stamp if _ISFINITE(stamp) else time.monotonic()


def _finite_quaternion(value) -> Optional[np.ndarray]:
    """Return a normalized finite quaternion, or ``None`` for corrupt input.

    Unlike :func:`normalize`, this distinguishes an invalid quaternion from a
    valid one instead of silently substituting identity for NaN/zero values.
    Tracking paths use it to hold the previous orientation on noisy frames.
    """
    components = _finite_quaternion_components(value)
    if components is None:
        return None
    x, y, z, w = components
    return np.array((x, y, z, w), dtype=_FLOAT64_DTYPE)


def _finite_quaternion_components(value):
    """Return normalized ``(x, y, z, w)`` floats, or ``None`` if invalid."""
    if (
        type(value) is np.ndarray
        and value.dtype is _FLOAT64_DTYPE
        and value.ndim == 1
        and value.shape[0] == 4
    ):
        raw = value
        x, y, z, w = raw.tolist()
    else:
        try:
            raw = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return None
        if raw.size < 4:
            return None
        raw = raw[:4]
        x, y, z, w = raw.tolist()
    # A single sum is non-finite whenever any component is NaN or infinite.
    # Finite components whose sum overflows (magnitudes near the float64
    # limit) also produce a non-finite squared norm below, so the result is
    # identical to checking each component separately.
    if not _ISFINITE(x + y + z + w):
        return None
    # Match the original ``np.linalg.norm(raw); raw / length`` path bit for
    # bit on every platform.  BLAS/SIMD reduction order can differ from a
    # scalar sum by an ulp on some targets (notably Windows), so keep the
    # NumPy dot reduction while the divisions and finite checks stay scalar.
    # Contiguous 1-D arrays dot directly (same buffer and reduction order as
    # ravel(order="K")), avoiding a temporary view on the hot path.
    if raw.flags.c_contiguous:
        length = _SQRT(float(raw.dot(raw)))
    else:
        flat = raw.ravel(order="K")
        length = _SQRT(float(flat.dot(flat)))
    if not _ISFINITE(length) or length < 1e-12:
        return None
    return (x / length, y / length, z / length, w / length)


def _quat_normalize_components(x: float, y: float, z: float, w: float):
    length = _SQRT(x * x + y * y + z * z + w * w)
    if not _ISFINITE(length) or length < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv, w * inv)


def _quat_multiply_components(
    ax: float,
    ay: float,
    az: float,
    aw: float,
    bx: float,
    by: float,
    bz: float,
    bw: float,
):
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _relative_rotvec_components(
    current: np.ndarray, previous: np.ndarray
) -> tuple[float, float, float]:
    """Return ``to_rotvec(multiply(current, conjugate(previous)))``.

    The scalar arithmetic mirrors :func:`mathutil.multiply`,
    :func:`mathutil.conjugate` and :func:`mathutil.to_rotvec` operation for
    operation so pose smoothing derives bit-identical angular velocities
    without allocating the intermediate quaternion arrays.
    """
    ax = float(current[0])
    ay = float(current[1])
    az = float(current[2])
    aw = float(current[3])
    bx = -float(previous[0])
    by = -float(previous[1])
    bz = -float(previous[2])
    bw = float(previous[3])
    qx = aw * bx + ax * bw + ay * bz - az * by
    qy = aw * by - ax * bz + ay * bw + az * bx
    qz = aw * bz + ax * by - ay * bx + az * bw
    qw = aw * bw - ax * bx - ay * by - az * bz
    length = _SQRT(qx * qx + qy * qy + qz * qz + qw * qw)
    if not _ISFINITE(length) or length < 1e-12:
        return 0.0, 0.0, 0.0
    inv = 1.0 / length
    qx *= inv
    qy *= inv
    qz *= inv
    qw *= inv
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    w = max(-1.0, min(1.0, qw))
    angle = 2.0 * _ACOS(w)
    s = _SQRT(max(0.0, 1.0 - w * w))
    if s < 1e-8:
        return 0.0, 0.0, 0.0
    scale = angle / s
    return qx * scale, qy * scale, qz * scale


def _quat_slerp_components(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    t: float,
):
    ax, ay, az, aw = a
    length = _SQRT(ax * ax + ay * ay + az * az + aw * aw)
    if not _ISFINITE(length) or length < 1e-12:
        ax = ay = az = 0.0
        aw = 1.0
    else:
        inv = 1.0 / length
        ax = ax * inv
        ay = ay * inv
        az = az * inv
        aw = aw * inv
    bx, by, bz, bw = b
    length = _SQRT(bx * bx + by * by + bz * bz + bw * bw)
    if not _ISFINITE(length) or length < 1e-12:
        bx = by = bz = 0.0
        bw = 1.0
    else:
        inv = 1.0 / length
        bx = bx * inv
        by = by * inv
        bz = bz * inv
        bw = bw * inv
    t = max(0.0, min(1.0, float(t)))
    # The branch decision only needs the sign of the dot product and whether
    # it exceeds 0.9995.  A scalar preview avoids two temporary arrays and a
    # NumPy dot call on the common near-identity path; borderline values fall
    # back to the exact NumPy dot used by ``mathutil.slerp`` so cross-platform
    # reduction order can never change the chosen branch.
    rough_dot = ax * bx + ay * by + az * bz + aw * bw
    if rough_dot > 0.999500001:
        ox = ax + t * (bx - ax)
        oy = ay + t * (by - ay)
        oz = az + t * (bz - az)
        ow = aw + t * (bw - aw)
    elif rough_dot < -0.999500001:
        ox = ax + t * (-bx - ax)
        oy = ay + t * (-by - ay)
        oz = az + t * (-bz - az)
        ow = aw + t * (-bw - aw)
    else:
        # Use NumPy's dot here to reproduce ``slerp`` bit for bit on every
        # platform regardless of its reduction order or FMA contraction.
        dot = float(
            np.dot(
                np.array((ax, ay, az, aw), dtype=_FLOAT64_DTYPE),
                np.array((bx, by, bz, bw), dtype=_FLOAT64_DTYPE),
            )
        )
        if dot < 0.0:
            bx, by, bz, bw = -bx, -by, -bz, -bw
            dot = -dot
        if dot > 0.9995:
            ox = ax + t * (bx - ax)
            oy = ay + t * (by - ay)
            oz = az + t * (bz - az)
            ow = aw + t * (bw - aw)
        else:
            theta_0 = _ACOS(max(-1.0, min(1.0, dot)))
            sin_theta_0 = _SIN(theta_0)
            theta = theta_0 * t
            s0 = _SIN(theta_0 - theta) / sin_theta_0
            s1 = _SIN(theta) / sin_theta_0
            ox = s0 * ax + s1 * bx
            oy = s0 * ay + s1 * by
            oz = s0 * az + s1 * bz
            ow = s0 * aw + s1 * bw
    length = _SQRT(ox * ox + oy * oy + oz * oz + ow * ow)
    if not _ISFINITE(length) or length < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / length
    return ox * inv, oy * inv, oz * inv, ow * inv


def _quat_yaw_only_components(x: float, y: float, z: float, w: float):
    length = _SQRT(x * x + y * y + z * z + w * w)
    if not _ISFINITE(length) or length < 1e-12:
        x = y = z = 0.0
        w = 1.0
    else:
        inv = 1.0 / length
        x = x * inv
        y = y * inv
        z = z * inv
        w = w * inv
    yaw = _ATAN2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + x * x))
    half = yaw * 0.5
    s = _SIN(half)
    # Match ``from_axis_angle((0, 1, 0), yaw)`` exactly, including the sign
    # of zero in the x/z components when sine is negative.
    zero = 0.0 * s
    return zero, s, zero, _COS(half)


class PoseSmoother:
    """Smooths position and orientation and derives velocities."""

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.08,
        orientation_cutoff: float = 3.0,
        orientation_beta: float = 0.5,
    ):
        self.position_filter = OneEuroVec3(min_cutoff, beta)
        self.rotation_filter = AdaptiveQuaternionFilter(orientation_cutoff, orientation_beta)
        self.reset()

    def reset(self) -> None:
        self.position_filter.reset()
        self.rotation_filter.reset()
        self._initialized = False
        self._last_time = 0.0
        self._last_position = np.zeros(3, dtype=np.float64)
        self._last_rotation = IDENTITY.copy()
        self._last_velocity = np.zeros(3, dtype=np.float64)
        self._last_angular_velocity = np.zeros(3, dtype=np.float64)

    @property
    def initialized(self) -> bool:
        return self._initialized

    def predict(
        self,
        timestamp: float,
        max_horizon: float = 0.08,
        max_displacement: float = 0.20,
        max_angle: float = math.radians(20.0),
    ) -> Optional[Pose]:
        """Extrapolate the last filtered pose to ``timestamp``.

        Camera tracking updates at 24-60 Hz while the driver consumes poses at
        250 Hz. Repeating the last filtered pose makes motion visibly step;
        extrapolating with the filter's (already smoothed) velocity keeps the
        intermediate frames continuous. The horizon and displacement are
        clamped so a lost or noisy measurement can never fling a device across
        the play space.
        """
        if not self._initialized:
            return None
        try:
            stamp = float(timestamp)
        except (TypeError, ValueError, OverflowError):
            return None
        if not _ISFINITE(stamp):
            return None
        horizon = stamp - self._last_time
        if horizon <= 1e-4:
            return None
        horizon = min(horizon, max(0.0, float(max_horizon)))
        if horizon <= 1e-4:
            return None

        velocity = self._last_velocity.copy()
        speed = math.hypot(
            float(velocity[0]), float(velocity[1]), float(velocity[2])
        )
        if speed < 0.02:
            velocity[:] = 0.0
        elif speed * horizon > max_displacement:
            velocity *= max_displacement / (speed * horizon)
        position = self._last_position + velocity * horizon

        omega = self._last_angular_velocity.copy()
        angular_speed = math.hypot(
            float(omega[0]), float(omega[1]), float(omega[2])
        )
        if angular_speed < 0.05:
            omega[:] = 0.0
        elif angular_speed * horizon > max_angle:
            omega *= max_angle / (angular_speed * horizon)
        rotation = (
            normalize(multiply(from_rotvec(omega * horizon), self._last_rotation))
            if angular_speed > 0.0
            else self._last_rotation.copy()
        )
        return Pose(
            position=position,
            rotation=rotation,
            velocity=velocity,
            angular_velocity=omega,
            timestamp=stamp,
            valid=True,
            source="predicted",
        )

    def update(self, pose: Pose, timestamp: Optional[float] = None) -> Pose:
        if not pose.valid:
            return pose.copy()

        stamp = _clock(timestamp if timestamp is not None else pose.timestamp)

        raw_position = pose.position
        if (
            type(raw_position) is np.ndarray
            and raw_position.dtype is _FLOAT64_DTYPE
            and raw_position.ndim == 1
            and raw_position.shape == (3,)
        ):
            px = float(raw_position[0])
            py = float(raw_position[1])
            pz = float(raw_position[2])
            position = (
                raw_position
                if _ISFINITE(px) and _ISFINITE(py) and _ISFINITE(pz)
                else None
            )
        else:
            try:
                position = np.asarray(pose.position, dtype=np.float64).reshape(3)
            except (TypeError, ValueError, OverflowError):
                position = None
            if position is not None and not np.all(np.isfinite(position)):
                position = None
        rotation = _finite_quaternion(pose.rotation)
        if position is None or rotation is None:
            # Reject a corrupt measurement instead of feeding a zeroed
            # position or normalized identity into the smoother.
            if self._initialized:
                held = pose.copy()
                held.position = self._last_position.copy()
                held.rotation = self._last_rotation.copy()
                held.velocity = self._last_velocity.copy()
                held.angular_velocity = self._last_angular_velocity.copy()
                held.timestamp = stamp
                return held
            result = pose.copy()
            result.position = np.zeros(3, dtype=np.float64)
            result.rotation = IDENTITY.copy()
            result.velocity = np.zeros(3, dtype=np.float64)
            result.angular_velocity = np.zeros(3, dtype=np.float64)
            result.timestamp = stamp
            result.valid = False
            return result

        if not self._initialized:
            # Seed the One-Euro filters with the first valid sample so later
            # measurements are smoothed relative to it. Without this the
            # *second* valid sample would bypass filtering entirely.
            self._initialized = True
            self._last_time = stamp
            self._last_position = self.position_filter.filter(position, stamp)
            self._last_rotation = self.rotation_filter.filter(rotation, stamp)
            result = pose.copy()
            result.position = self._last_position.copy()
            result.rotation = self._last_rotation.copy()
            result.velocity = _finite_vector(pose.velocity, 3)
            result.angular_velocity = _finite_vector(pose.angular_velocity, 3)
            result.timestamp = stamp
            self._last_velocity = result.velocity.copy()
            self._last_angular_velocity = result.angular_velocity.copy()
            return result

        dt = stamp - self._last_time
        if dt <= 0.0:
            # Same measurement already filtered.
            cached = pose.copy()
            cached.position = self._last_position.copy()
            cached.rotation = self._last_rotation.copy()
            cached.velocity = self._last_velocity.copy()
            cached.angular_velocity = self._last_angular_velocity.copy()
            cached.timestamp = self._last_time
            return cached

        if dt > 1.0:
            # Tracking resumed after a long gap: restart from the measurement
            # instead of dragging the old pose in.
            self.reset()
            return self.update(pose, stamp)

        filtered_position = self.position_filter.filter(position, stamp)
        filtered_rotation = self.rotation_filter.filter(rotation, stamp)

        previous_position = self._last_position
        velocity = np.array(
            (
                (float(filtered_position[0]) - float(previous_position[0])) / dt,
                (float(filtered_position[1]) - float(previous_position[1])) / dt,
                (float(filtered_position[2]) - float(previous_position[2])) / dt,
            ),
            dtype=np.float64,
        )
        # The wire format carries angular velocity in the tracking frame.
        # Compute the world-frame increment directly from the old and new
        # orientations; rotating a body-frame increment by the new orientation
        # introduces error on large per-step corrections.
        rx, ry, rz = _relative_rotvec_components(
            filtered_rotation, self._last_rotation
        )
        angular_velocity = np.array(
            (rx / dt, ry / dt, rz / dt), dtype=np.float64
        )

        result = pose.copy()
        result.position = filtered_position
        result.rotation = filtered_rotation
        result.velocity = velocity
        result.angular_velocity = angular_velocity
        result.timestamp = stamp

        self._last_time = stamp
        self._last_position = filtered_position
        self._last_rotation = filtered_rotation
        self._last_velocity = velocity
        self._last_angular_velocity = angular_velocity
        return result


def screen_rotation_quaternion(rotation: int) -> np.ndarray:
    """Return the rotation around the screen normal for an Android rotation."""
    try:
        index = int(rotation) & 0x03
    except (TypeError, ValueError, OverflowError):
        index = 0
    return from_axis_angle((0.0, 0.0, 1.0), SCREEN_ROTATIONS.get(index, 0.0))


def android_quaternion_to_play(quaternion) -> np.ndarray:
    """Convert an Android rotation-vector quaternion to OpenVR play space."""
    return normalize(multiply(ANDROID_TO_OPENVR, normalize(quaternion)))


_ANDROID_TO_OPENVR_COMPONENTS = tuple(float(v) for v in ANDROID_TO_OPENVR)
_SCREEN_ROTATION_COMPONENTS: dict[
    int, tuple[float, float, float, float]
] = {
    index: cast(
        tuple[float, float, float, float],
        tuple(float(v) for v in from_axis_angle((0.0, 0.0, 1.0), angle)),
    )
    for index, angle in SCREEN_ROTATIONS.items()
}


def _screen_rotation_index(rotation) -> int:
    if type(rotation) is int:
        return rotation & 0x03
    try:
        return int(rotation) & 0x03
    except (TypeError, ValueError, OverflowError):
        return 0


def _screen_rotation_components(rotation: int) -> tuple[float, float, float, float]:
    return cast(
        tuple[float, float, float, float],
        _SCREEN_ROTATION_COMPONENTS[_screen_rotation_index(rotation)],
    )


def _normalized_conjugate_components(
    screen: tuple[float, float, float, float],
):
    rx = -screen[0]
    ry = -screen[1]
    rz = -screen[2]
    rw = screen[3]
    length = _SQRT(rx * rx + ry * ry + rz * rz + rw * rw)
    if not _ISFINITE(length) or length < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / length
    return rx * inv, ry * inv, rz * inv, rw * inv


_SCREEN_CONJUGATE_BY_INDEX = {
    index: _normalized_conjugate_components(components)
    for index, components in _SCREEN_ROTATION_COMPONENTS.items()
}


def _phone_screen_quaternion_components(
    quaternion: tuple[float, float, float, float],
    screen: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Return the equivalent of ``multiply(android_to_play(q), screen(q))``.

    ``PhonePoseEstimator.update`` runs this conversion on every 240 Hz IMU
    sample.  Each intermediate normalization and multiplication uses the same
    scalar arithmetic and expression order as ``normalize``/``multiply``/
    ``from_axis_angle`` so the resulting components are bit-for-bit identical,
    without allocating the three temporary quaternion arrays.
    """
    qx, qy, qz, qw = quaternion
    length = _SQRT(qx * qx + qy * qy + qz * qz + qw * qw)
    if not _ISFINITE(length) or length < 1e-12:
        nx = ny = nz = 0.0
        nw = 1.0
    else:
        inv = 1.0 / length
        nx = qx * inv
        ny = qy * inv
        nz = qz * inv
        nw = qw * inv

    ax, ay, az, aw = _ANDROID_TO_OPENVR_COMPONENTS
    mx = aw * nx + ax * nw + ay * nz - az * ny
    my = aw * ny - ax * nz + ay * nw + az * nx
    mz = aw * nz + ax * ny - ay * nx + az * nw
    mw = aw * nw - ax * nx - ay * ny - az * nz

    length = _SQRT(mx * mx + my * my + mz * mz + mw * mw)
    if not _ISFINITE(length) or length < 1e-12:
        px = py = pz = 0.0
        pw = 1.0
    else:
        inv = 1.0 / length
        px = mx * inv
        py = my * inv
        pz = mz * inv
        pw = mw * inv

    sx, sy, sz, sw = screen
    return (
        pw * sx + px * sw + py * sz - pz * sy,
        pw * sy - px * sz + py * sw + pz * sx,
        pw * sz + px * sy - py * sx + pz * sw,
        pw * sw - px * sx - py * sy - pz * sz,
    )


def _phone_screen_quaternion_array(value, screen):
    """Normalize an input quaternion and convert it to a screen quaternion.

    Fusing the finite-quaternion validation and screen conversion avoids the
    intermediate Python tuple and array allocation on every 240 Hz IMU sample.
    The scalar operations and expression order are identical to
    ``_finite_quaternion_components`` followed by
    ``_phone_screen_quaternion_components``.
    """
    if (
        type(value) is np.ndarray
        and value.dtype is _FLOAT64_DTYPE
        and value.ndim == 1
        and value.shape[0] == 4
    ):
        raw = value
        x, y, z, w = raw.tolist()
    else:
        try:
            raw = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return None
        if raw.size < 4:
            return None
        raw = raw[:4]
        x, y, z, w = raw.tolist()
    if not _ISFINITE(x + y + z + w):
        return None
    if raw.flags.c_contiguous:
        length = _SQRT(float(raw.dot(raw)))
    else:
        flat = raw.ravel(order="K")
        length = _SQRT(float(flat.dot(flat)))
    if not _ISFINITE(length) or length < 1e-12:
        return None
    qx = x / length
    qy = y / length
    qz = z / length
    qw = w / length

    length = _SQRT(qx * qx + qy * qy + qz * qz + qw * qw)
    if not _ISFINITE(length) or length < 1e-12:
        nx = ny = nz = 0.0
        nw = 1.0
    else:
        inv = 1.0 / length
        nx = qx * inv
        ny = qy * inv
        nz = qz * inv
        nw = qw * inv

    ax, ay, az, aw = _ANDROID_TO_OPENVR_COMPONENTS
    mx = aw * nx + ax * nw + ay * nz - az * ny
    my = aw * ny - ax * nz + ay * nw + az * nx
    mz = aw * nz + ax * ny - ay * nx + az * nw
    mw = aw * nw - ax * nx - ay * ny - az * nz

    length = _SQRT(mx * mx + my * my + mz * mz + mw * mw)
    if not _ISFINITE(length) or length < 1e-12:
        px = py = pz = 0.0
        pw = 1.0
    else:
        inv = 1.0 / length
        px = mx * inv
        py = my * inv
        pz = mz * inv
        pw = mw * inv

    sx, sy, sz, sw = screen
    return np.array(
        (
            pw * sx + px * sw + py * sz - pz * sy,
            pw * sy - px * sz + py * sw + pz * sx,
            pw * sz + px * sy - py * sx + pz * sw,
            pw * sw - px * sx - py * sy - pz * sz,
        ),
        dtype=_FLOAT64_DTYPE,
    )


def _screen_body_omega_components(
    conjugate: tuple[float, float, float, float],
    vx: float,
    vy: float,
    vz: float,
) -> np.ndarray:
    qx, qy, qz, qw = conjugate
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.array(
        (
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        ),
        dtype=_FLOAT64_DTYPE,
    )


def _screen_body_omega_prepared(
    conjugate: tuple[float, float, float, float],
    gyroscope: np.ndarray,
) -> np.ndarray:
    if (
        type(gyroscope) is np.ndarray
        and gyroscope.dtype is _FLOAT64_DTYPE
        and gyroscope.ndim == 1
        and gyroscope.shape == (3,)
    ):
        vx, vy, vz = gyroscope.tolist()
    else:
        vx = float(gyroscope[0])
        vy = float(gyroscope[1])
        vz = float(gyroscope[2])
    return _screen_body_omega_components(conjugate, vx, vy, vz)


def _screen_body_omega(
    screen: tuple[float, float, float, float],
    gyroscope: np.ndarray,
) -> np.ndarray:
    """Return ``rotate(conjugate(screen), gyroscope)`` without temporaries."""
    return _screen_body_omega_prepared(
        _normalized_conjugate_components(screen), gyroscope
    )


def apply_local_offset(pose: Pose, offset) -> Pose:
    """Translate ``pose`` along its local axes (marker/hand mounting offset)."""
    if offset is None:
        return pose
    vector = _finite_vector(offset, 3)
    if math.hypot(float(vector[0]), float(vector[1]), float(vector[2])) < 1e-12:
        return pose
    result = pose.copy()
    result.position = result.position + rotate(result.rotation, vector)
    return result


def apply_local_rotation(pose: Pose, rotation) -> Pose:
    """Rotate ``pose`` about its local axes (marker mounting rotation).

    ``rotation`` is an ``x, y, z, w`` quaternion in the marker's local frame,
    matching ``marker_rotation_offsets``. A zero/invalid quaternion is treated
    as identity by :func:`normalize`. World-frame angular velocity is
    unchanged because a constant body-frame rotation does not alter it.
    """
    if rotation is None:
        return pose
    quaternion = normalize(rotation)
    if float(np.max(np.abs(quaternion - IDENTITY))) < 1e-12:
        return pose
    result = pose.copy()
    result.rotation = normalize(multiply(result.rotation, quaternion))
    return result


def pose_is_fresh(pose: Optional[Pose], now: float, max_age: float) -> bool:
    if pose is None or not pose.valid:
        return False
    if pose.timestamp <= 0.0:
        return True
    return (now - pose.timestamp) <= max_age


def _hold_pose(pose: Pose) -> Pose:
    """Keep private position/orientation copies for a last-known fallback.

    Velocity fields are replaced by zeros when a held pose is emitted as
    invalid, so only position and rotation need to be isolated here.
    """
    position = pose.position
    if type(position) is np.ndarray and position.dtype == _FLOAT64_DTYPE:
        position = position.copy(order="K")
    else:
        position = np.array(position, dtype=np.float64, copy=True)
    rotation = pose.rotation
    if type(rotation) is np.ndarray and rotation.dtype == _FLOAT64_DTYPE:
        rotation = rotation.copy(order="K")
    else:
        rotation = np.array(rotation, dtype=np.float64, copy=True)
    return Pose(
        position,
        rotation,
        pose.velocity,
        pose.angular_velocity,
        float(pose.timestamp),
        bool(pose.valid),
        bool(pose.orientation_only),
        pose.source,
    )


def _invalid_copy(pose: Pose) -> Pose:
    result = _hold_pose(pose)
    result.valid = False
    result.velocity = np.zeros(3, dtype=np.float64)
    result.angular_velocity = np.zeros(3, dtype=np.float64)
    return result


@dataclass(slots=True)
class ComposedFrame:
    """Device poses and inputs ready to be sent to the driver."""

    hmd: Optional[Pose] = None
    left_controller: Optional[Pose] = None
    right_controller: Optional[Pose] = None
    trackers: dict[int, Pose] = field(default_factory=dict)
    inputs: dict[int, ControllerInput] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def devices(self) -> list[tuple[int, Pose]]:
        """Return ``(device_id, pose)`` pairs for every pose in the frame."""
        result: list[tuple[int, Pose]] = []
        if self.hmd is not None:
            result.append((int(DeviceId.HMD), self.hmd))
        if self.left_controller is not None:
            result.append((int(DeviceId.LEFT), self.left_controller))
        if self.right_controller is not None:
            result.append((int(DeviceId.RIGHT), self.right_controller))
        result.extend(sorted(self.trackers.items()))
        return result

    def copy(self) -> "ComposedFrame":
        return ComposedFrame(
            hmd=self.hmd.copy() if self.hmd is not None else None,
            left_controller=(
                self.left_controller.copy() if self.left_controller is not None else None
            ),
            right_controller=(
                self.right_controller.copy() if self.right_controller is not None else None
            ),
            trackers={key: pose.copy() for key, pose in self.trackers.items()},
            inputs=dict(self.inputs),
            sources=dict(self.sources),
            warnings=list(self.warnings),
        )

    def pose_for(self, device_id: int) -> Optional[Pose]:
        if device_id == DeviceId.HMD:
            return self.hmd
        if device_id == DeviceId.LEFT:
            return self.left_controller
        if device_id == DeviceId.RIGHT:
            return self.right_controller
        return self.trackers.get(int(device_id))


PREVIEW_STALE_AFTER_S = 0.5


@dataclass(slots=True)
class DriverPosePreview:
    """Preview-only view of one pose the driver will use at a target time.

    The composed pose is already smoothed and propagated to its composition
    tick.  The driver receives it in a STATE packet and maps the packet's
    ``prediction_ms`` horizon to OpenVR's ``poseTimeOffset``.  This structure
    evaluates that same velocity/angular-velocity extrapolation to the preview
    instant without touching driver-owned prediction semantics.

    ``age_ms`` is how old the published frame is at the preview instant,
    regardless of staleness, so the UI can report the real age.  ``horizon_ms``
    is the extrapolation actually applied: ``prediction_ms`` plus the frame age
    while fresh, and only ``prediction_ms`` once the frame is stale so a stalled
    fusion thread freezes the overlay instead of flinging it away.
    """

    device_id: int
    pose: Pose
    source: str = ""
    prediction_ms: float = 0.0
    age_ms: float = 0.0
    horizon_ms: float = 0.0
    stale: bool = False


def _extrapolated_rotation(rotation_value, angular, horizon: float) -> np.ndarray:
    """Rotate a pose by the world angular velocity over ``horizon``.

    The common NumPy-array path keeps normalization and quaternion
    composition in scalar Python floats, avoiding three temporary arrays per
    device per preview frame.  Each arithmetic expression keeps the same
    operation order as ``normalize``/``multiply``/``from_rotvec`` so the
    result is bit-for-bit identical to those helpers.
    """
    a0 = float(angular[0])
    a1 = float(angular[1])
    a2 = float(angular[2])
    if (
        type(rotation_value) is np.ndarray
        and rotation_value.dtype is _FLOAT64_DTYPE
        and rotation_value.ndim == 1
        and rotation_value.shape[0] == 4
    ):
        rx = float(rotation_value[0])
        ry = float(rotation_value[1])
        rz = float(rotation_value[2])
        rw = float(rotation_value[3])
        length = _SQRT(rx * rx + ry * ry + rz * rz + rw * rw)
        if not _ISFINITE(length) or length < 1e-12:
            rx = 0.0
            ry = 0.0
            rz = 0.0
            rw = 1.0
            rotation = IDENTITY.copy()
        else:
            inverse = 1.0 / length
            rx *= inverse
            ry *= inverse
            rz *= inverse
            rw *= inverse
            rotation = np.array([rx, ry, rz, rw], dtype=np.float64)
        if math.hypot(a0, a1, a2) <= 1e-12:
            return rotation
        sx = a0 * horizon
        sy = a1 * horizon
        sz = a2 * horizon
        angle = _SQRT(sx * sx + sy * sy + sz * sz)
        if not _ISFINITE(angle) or angle < 1e-12:
            qx = 0.0
            qy = 0.0
            qz = 0.0
            qw = 1.0
        else:
            half = 0.5 * angle
            scale = _SIN(half) / angle
            qx = sx * scale
            qy = sy * scale
            qz = sz * scale
            qw = _COS(half)
        mx = qw * rx + qx * rw + qy * rz - qz * ry
        my = qw * ry - qx * rz + qy * rw + qz * rx
        mz = qw * rz + qx * ry - qy * rx + qz * rw
        mw = qw * rw - qx * rx - qy * ry - qz * rz
        length = _SQRT(mx * mx + my * my + mz * mz + mw * mw)
        if not _ISFINITE(length) or length < 1e-12:
            return IDENTITY.copy()
        inverse = 1.0 / length
        return np.array(
            [mx * inverse, my * inverse, mz * inverse, mw * inverse],
            dtype=np.float64,
        )
    rotation = normalize(rotation_value)
    if math.hypot(a0, a1, a2) > 1e-12:
        rotation = normalize(multiply(from_rotvec(angular * horizon), rotation))
    return rotation


def extrapolate_pose(pose: Pose, horizon_s: float) -> Pose:
    """Extrapolate ``pose`` with the velocity fields sent to the driver.

    OpenVR predicts a ``DriverPose_t`` forward with its linear velocity and
    world-frame angular velocity.  The desktop wire format carries exactly
    those two quantities, so the preview uses the same constant-velocity
    model (left-multiplied world angular velocity) instead of peeking at the
    EKF's acceleration estimate, which the driver never receives.
    """
    try:
        horizon = float(horizon_s)
    except (TypeError, ValueError, OverflowError):
        horizon = 0.0
    if not _ISFINITE(horizon) or horizon <= 0.0 or not pose.valid:
        return pose.copy()
    velocity = _finite_vector(pose.velocity, 3)
    angular = _finite_vector(pose.angular_velocity, 3)
    position_value = pose.position
    if (
        type(position_value) is np.ndarray
        and position_value.dtype is _FLOAT64_DTYPE
        and position_value.shape == (3,)
    ):
        # Scalar arithmetic matches the elementwise NumPy result bit-for-bit
        # without dispatching a three-element ufunc for every device.
        position = np.array(
            [
                float(position_value[0]) + float(velocity[0]) * horizon,
                float(position_value[1]) + float(velocity[1]) * horizon,
                float(position_value[2]) + float(velocity[2]) * horizon,
            ],
            dtype=np.float64,
        )
    else:
        position = (
            np.asarray(pose.position, dtype=np.float64).reshape(3)
            + velocity * horizon
        )
    rotation = _extrapolated_rotation(pose.rotation, angular, horizon)
    timestamp = float(pose.timestamp)
    if timestamp > 0.0:
        timestamp += horizon
    return Pose(
        position=position,
        rotation=rotation,
        velocity=velocity,
        angular_velocity=angular,
        timestamp=timestamp,
        valid=bool(pose.valid),
        orientation_only=bool(pose.orientation_only),
        source=pose.source,
    )


def _device_source(frame: ComposedFrame, device_id: int) -> str:
    if device_id == int(DeviceId.HMD):
        return frame.sources.get("hmd", "")
    if device_id == int(DeviceId.LEFT):
        return frame.sources.get("left", "")
    if device_id == int(DeviceId.RIGHT):
        return frame.sources.get("right", "")
    return frame.sources.get(f"tracker:{int(device_id)}", "")


MAX_PREDICTION_MS = 1000.0


def prediction_horizon_ms(
    capture_age_ms: float,
    processed_fps: float,
    strength_percent: float = 100.0,
    *,
    fallback_fps: float = 60.0,
) -> float:
    """Derive the driver prediction horizon from measured pipeline timing.

    Composed poses are already propagated to the fusion tick, so
    ``capture_age_ms`` must not be added again: doing so would stack an extra
    copy of camera/network latency on top of the tracker's extrapolation and
    make a stalled frame fling the driver pose far past the measured pose.
    The base horizon is therefore one interval of the actually processed
    pipeline frame rate.  ``capture_age_ms`` is kept in the signature for
    compatibility with existing callers and diagnostics.  ``strength_percent``
    scales the result from 0% (pose sent exactly as measured) to 100%; the
    final horizon is clamped to the protocol's 0..1000 ms range.
    """
    try:
        strength = float(strength_percent)
    except (TypeError, ValueError, OverflowError):
        strength = 0.0
    if not _ISFINITE(strength) or strength <= 0.0:
        return 0.0
    strength = min(100.0, strength) / 100.0

    try:
        fps = float(processed_fps)
    except (TypeError, ValueError, OverflowError):
        fps = 0.0
    if not _ISFINITE(fps) or fps <= 0.0:
        try:
            fps = float(fallback_fps)
        except (TypeError, ValueError, OverflowError):
            fps = 0.0
    if not _ISFINITE(fps) or fps <= 0.0:
        fps = 0.0
    frame_interval_ms = 1000.0 / fps if fps > 0.0 else 0.0
    horizon = frame_interval_ms * strength
    if not _ISFINITE(horizon):
        return 0.0
    return max(0.0, min(MAX_PREDICTION_MS, horizon))


def build_driver_previews(
    frame: ComposedFrame,
    frame_time: float,
    now: float,
    prediction_ms: float,
    stale_after_s: float = PREVIEW_STALE_AFTER_S,
) -> dict[int, DriverPosePreview]:
    """Evaluate every driver device pose at the preview target time.

    The target horizon is the age of the latest published frame (how long the
    VR runtime has been extrapolating it since the last STATE packet) plus the
    configured driver prediction horizon, mirroring what OpenVR is asked to
    render for the current instant.  A stale frame stops accumulating age so a
    paused fusion thread cannot fling the overlay across the room; its
    ``age_ms`` still reports the true frame age for diagnostics.
    """
    try:
        horizon_ms = float(prediction_ms)
    except (TypeError, ValueError, OverflowError):
        horizon_ms = 0.0
    if not _ISFINITE(horizon_ms):
        horizon_ms = 0.0
    horizon_ms = clamp(horizon_ms, 0.0, 1000.0)
    try:
        published = float(frame_time)
        stamp = float(now)
    except (TypeError, ValueError, OverflowError):
        published = stamp = 0.0
    age_s = 0.0
    if _ISFINITE(published) and published > 0.0 and _ISFINITE(stamp):
        age_s = max(0.0, stamp - published)
    try:
        stale_after = max(0.0, float(stale_after_s))
    except (TypeError, ValueError, OverflowError):
        stale_after = PREVIEW_STALE_AFTER_S
    stale = bool(age_s > stale_after and published > 0.0)
    effective_age = 0.0 if stale else age_s
    total_horizon = horizon_ms / 1000.0 + effective_age
    previews: dict[int, DriverPosePreview] = {}
    for device_id, pose in frame.devices():
        preview_pose = (
            extrapolate_pose(pose, total_horizon)
            if pose.valid
            else pose.copy()
        )
        previews[int(device_id)] = DriverPosePreview(
            device_id=int(device_id),
            pose=preview_pose,
            source=_device_source(frame, int(device_id)),
            prediction_ms=horizon_ms,
            age_ms=age_s * 1000.0,
            horizon_ms=total_horizon * 1000.0,
            stale=stale,
        )
    return previews


class PoseComposer:
    """Merges tracking snapshots into a single frame for the driver.

    Source selection is a preference order with a graceful fallback:

    * ``auto`` HMD: marker/body position + phone orientation when both exist,
      otherwise marker, body, phone, then the fixed manual pose.
    * ``auto`` controllers: marker -> MediaPipe hands -> body -> synthetic pose.
    * Explicit sources only use that source, but still fall back to the manual
      pose (HMD) or synthetic pose (controllers) if the device has never been
      tracked. Once a real pose has been seen and is then lost, the last pose is
      emitted with ``valid=False`` so the driver reports tracking loss instead
      of snapping to a synthetic location.
    """

    def __init__(
        self,
        tracking: TrackingConfig,
        tracker_count: int = 0,
        phone_estimator: Optional["PhonePoseEstimator"] = None,
    ):
        self.tracking = tracking
        self.tracker_count = max(0, min(int(tracker_count), 16))
        # The estimator owns the phone's yaw reference.  Passing it here lets
        # hybrid HMD mode fold the marker yaw into that reference instead of
        # overwriting the phone rotation every frame.
        self.phone_estimator = phone_estimator
        self._smoothers: dict[str, PoseSmoother] = {}
        self._smoothed_cache: dict[str, tuple[float, Pose]] = {}
        self._board_smoothers: dict[
            int, tuple[OneEuroVec3, AdaptiveQuaternionFilter]
        ] = {}
        self._board_smoothing_raw = getattr(
            self.tracking, "marker_output_smoothing_hz", 0.0
        )
        self._board_smoothing_cutoff = max(
            0.0, float(self._board_smoothing_raw or 0.0)
        )
        self._ever_tracked_hmd = False
        self._ever_tracked_controller = {"left": False, "right": False}
        self._last_hmd: Optional[Pose] = None
        self._hmd_held_position: Optional[np.ndarray] = None
        self._last_controller: dict[str, Optional[Pose]] = {"left": None, "right": None}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._smoothers.clear()
        self._smoothed_cache.clear()
        self._board_smoothers.clear()
        self._ever_tracked_hmd = False
        self._ever_tracked_controller = {"left": False, "right": False}
        self._last_hmd = None
        self._hmd_held_position = None
        self._last_controller = {"left": None, "right": None}

    def update(self, snapshot: TrackingSnapshot, now: Optional[float] = None) -> ComposedFrame:
        now = _clock(now)
        max_age = self.max_age
        frame = ComposedFrame()
        frame.hmd = self._compose_hmd(snapshot, now, frame, max_age)
        frame.left_controller = self._compose_controller(
            "left", snapshot, now, frame, max_age
        )
        frame.right_controller = self._compose_controller(
            "right", snapshot, now, frame, max_age
        )
        self._compose_trackers(snapshot, now, frame, max_age)
        frame.inputs = self._compose_inputs(snapshot)
        return frame

    # ------------------------------------------------------------------
    # Source helpers
    # ------------------------------------------------------------------
    @property
    def max_age(self) -> float:
        return max(0.0, float(self.tracking.pose_max_age_s))

    def _fresh_marker(
        self, snapshot: TrackingSnapshot, marker_id: int, now: float, max_age: float
    ) -> Optional[Pose]:
        pose = snapshot.markers.get(int(marker_id))
        return pose if pose_is_fresh(pose, now, max_age) else None

    def _smooth_board_output(self, marker_id: int, pose: Pose) -> Pose:
        """Optionally soften the final board pose for comfort tuning.

        The board's Kalman filter is the primary smoother.  Some users still
        prefer a still softer image and accept the extra latency, so this
        second stage is explicit, off by default and never replaces the
        source-level filter tuning.
        """
        raw = getattr(self.tracking, "marker_output_smoothing_hz", 0.0)
        cutoff = self._board_smoothing_cutoff
        if raw != self._board_smoothing_raw:
            cutoff = max(0.0, float(raw or 0.0))
            self._board_smoothing_raw = raw
            if abs(cutoff - self._board_smoothing_cutoff) > 1e-9:
                # The configuration can be retuned live from the preview sliders.
                # Reset the second-stage filters in the fusion thread so a changed
                # cutoff never reuses state from the previous filter.
                self._board_smoothing_cutoff = cutoff
                self._board_smoothers.clear()
        if cutoff <= 0.0 or pose.timestamp <= 0.0:
            return pose
        smoother = self._board_smoothers.get(int(marker_id))
        if smoother is None:
            smoother = (
                OneEuroVec3(cutoff, 0.0),
                AdaptiveQuaternionFilter(cutoff, 0.0),
            )
            self._board_smoothers[int(marker_id)] = smoother
        position_filter, rotation_filter = smoother
        result = pose.copy()
        result.position = position_filter.filter(pose.position, pose.timestamp)
        result.rotation = rotation_filter.filter(pose.rotation, pose.timestamp)
        return result

    def _marker_pose(
        self, snapshot: TrackingSnapshot, marker_id: int, now: float, max_age: float
    ) -> tuple[Optional[Pose], bool]:
        """Return ``(pose, from_board_filter)`` for one primary marker ID.

        A live board tracker has already filtered and predicted the pose to
        ``now``; reusing it avoids stacking a second smoother over the Kalman
        filter. Plain marker snapshots use the marker smoothing path.
        """
        tracked = snapshot.tracked_objects.get(int(marker_id))
        if tracked is not None:
            if not tracked.valid:
                return None, True
            key = int(marker_id)
            if snapshot._reuse_tracked_markers:
                reusable = snapshot.markers.get(key)
                if reusable is not None:
                    # The snapshot wrapper shares arrays with the tracker
                    # pose, but each consumer still gets its own Pose object:
                    # hybrid HMD composition mutates the wrapper fields in
                    # place, and one marker ID may be configured for several
                    # devices.
                    return (
                        self._smooth_board_output(
                            key,
                            Pose(
                                reusable.position,
                                reusable.rotation,
                                reusable.velocity,
                                reusable.angular_velocity,
                                reusable.timestamp,
                                reusable.valid,
                                reusable.orientation_only,
                                reusable.source,
                            ),
                        ),
                        True,
                    )
            return (
                self._smooth_board_output(
                    key,
                    Pose(
                        np.array(tracked.position, copy=True),
                        np.array(tracked.rotation, copy=True),
                        np.array(tracked.velocity, copy=True),
                        np.array(tracked.angular_velocity, copy=True),
                        float(tracked.timestamp),
                        True,
                        False,
                        "markers",
                    ),
                ),
                True,
            )
        return self._fresh_marker(snapshot, marker_id, now, max_age), False

    def _fresh_hand(
        self, snapshot: TrackingSnapshot, side: str, now: float, max_age: float
    ) -> Optional[Pose]:
        keys = (0, int(DeviceId.LEFT)) if side == "left" else (1, int(DeviceId.RIGHT))
        for key in keys:
            pose = snapshot.hands.get(key)
            if pose_is_fresh(pose, now, max_age):
                return pose
        return None

    def _fresh_body(
        self, snapshot: TrackingSnapshot, names: Iterable[str], now: float, max_age: float
    ) -> Optional[Pose]:
        for name in names:
            pose = snapshot.body.get(name)
            if pose_is_fresh(pose, now, max_age):
                return pose
        return None

    def _smooth(self, key: str, pose: Pose, now: Optional[float] = None) -> Pose:
        if not self._smoothing_enabled:
            return pose.copy()
        smoother = self._smoothers.get(key)
        if smoother is None:
            smoother = PoseSmoother(
                min_cutoff=self.tracking.smoothing_min_cutoff,
                beta=self.tracking.smoothing_beta,
                orientation_cutoff=self.tracking.orientation_cutoff,
                orientation_beta=max(0.0, self.tracking.smoothing_beta * 5.0),
            )
            self._smoothers[key] = smoother
        filtered = None
        if pose.timestamp > 0.0:
            cached = self._smoothed_cache.get(key)
            if cached is not None and cached[0] == pose.timestamp:
                filtered = cached[1]
        if filtered is None:
            filtered = smoother.update(pose)
            if pose.timestamp > 0.0:
                # Keep the cache entry private from callers; the returned copy
                # below is the only array set exposed to composition.
                self._smoothed_cache[key] = (pose.timestamp, filtered)
        # Prediction is the driver's job.  Adding a horizon here as well
        # would stack two extrapolations and make fast motion overshoot.
        return filtered.copy()

    @property
    def _smoothing_enabled(self) -> bool:
        return (
            self.tracking.smoothing_min_cutoff > 0.0
            or self.tracking.smoothing_beta > 0.0
            or self.tracking.orientation_cutoff > 0.0
        )

    def _manual_hmd(self, now: float) -> Pose:
        return Pose(
            position=_finite_vector(self.tracking.manual_hmd_position, 3, [0.0, 1.65, 0.0]),
            rotation=normalize(self.tracking.manual_hmd_rotation),
            timestamp=now,
            source="manual",
        )

    def _synthetic_controller(self, side: str, now: float) -> Pose:
        position = (
            self.tracking.controller_offset_left
            if side == "left"
            else self.tracking.controller_offset_right
        )
        return Pose(
            position=_finite_vector(position, 3),
            rotation=IDENTITY.copy(),
            timestamp=now,
            source="synthetic",
        )

    def _marker_offset(self, key: str):
        return self.tracking.marker_offsets.get(key)

    def _marker_rotation_offset(self, key: str):
        return self.tracking.marker_rotation_offsets.get(key)

    def _apply_marker_mount(self, pose: Pose, key: str) -> Pose:
        offset = self.tracking.marker_offsets.get(key)
        if offset is not None:
            pose = apply_local_offset(pose, offset)
        rotation = self.tracking.marker_rotation_offsets.get(key)
        if rotation is not None:
            pose = apply_local_rotation(pose, rotation)
        return pose

    def _hand_offset(self, key: str):
        return self.tracking.hand_offsets.get(key)

    def _pose_offset(self, key: str):
        return self.tracking.pose_offsets.get(key)

    # ------------------------------------------------------------------
    # HMD
    # ------------------------------------------------------------------
    def _compose_hmd(
        self,
        snapshot: TrackingSnapshot,
        now: float,
        frame: ComposedFrame,
        max_age: float,
    ) -> Optional[Pose]:
        mode = (self.tracking.hmd_source or "auto").lower()

        if mode == "manual":
            manual_pose = self._manual_hmd(now)
            self._last_hmd = _hold_pose(manual_pose)
            self._hmd_held_position = manual_pose.position.copy()
            frame.sources["hmd"] = "manual"
            return manual_pose

        marker = None
        marker_filtered = False
        if self.tracking.markers_enabled and mode in ("auto", "markers"):
            marker, marker_filtered = self._marker_pose(
                snapshot, self.tracking.hmd_marker_id, now, max_age
            )
        body = None
        if (
            marker is None
            and self.tracking.body_enabled
            and mode in ("auto", "body")
        ):
            body = self._fresh_body(
                snapshot, ("head", "hmd", "neck", "nose"), now, max_age
            )
        phone = None
        if mode in ("auto", "phone"):
            phone = (
                snapshot.phone_pose
                if pose_is_fresh(snapshot.phone_pose, now, max_age)
                else None
            )

        pose: Optional[Pose] = None
        source = ""

        if mode == "phone":
            if phone is not None:
                pose = self._place_phone(phone, now)
                source = "phone"
        elif mode == "markers":
            if marker is not None:
                pose = marker if marker_filtered else self._smooth("hmd", marker, now)
                pose = self._apply_marker_mount(pose, "hmd")
                source = "markers"
        elif mode == "body":
            if body is not None:
                pose = self._smooth("hmd", body, now)
                source = "body"
        else:  # auto
            if marker is not None:
                pose = marker if marker_filtered else self._smooth("hmd", marker, now)
                pose = self._apply_marker_mount(pose, "hmd")
                source = "markers"
                if phone is not None:
                    # Hybrid: webcam gives the position and the slow absolute
                    # yaw, the phone's fast IMU gives the orientation between
                    # camera frames.  The marker residual is folded into the
                    # phone reference so marker yaw is never discarded.
                    pose.rotation = self._hybrid_rotation(pose.rotation, phone, now)
                    pose.angular_velocity = phone.angular_velocity.copy()
                    pose.orientation_only = False
                    source = "markers+phone"
            elif body is not None:
                pose = self._smooth("hmd", body, now)
                source = "body"
                if phone is not None:
                    pose.rotation = self._hybrid_rotation(pose.rotation, phone, now)
                    pose.angular_velocity = phone.angular_velocity.copy()
                    pose.orientation_only = False
                    source = "body+phone"
            elif phone is not None:
                pose = self._place_phone(phone, now)
                source = "phone"
                # The webcam position was lost but the phone IMU is still
                # alive. Hold the last known position instead of snapping
                # back to the neutral standing point.  Remember the raw
                # tracked position separately from the stored pose so the
                # hold survives beyond the first phone-only frame and the
                # HMD pose offset is not applied twice.
                if self._hmd_held_position is not None:
                    pose.position = self._hmd_held_position.copy()
                    pose.orientation_only = True
                    source = "phone+held"

        if pose is not None:
            if source != "phone+held" and not pose.orientation_only:
                self._hmd_held_position = pose.position.copy()
            offset = self.tracking.pose_offsets.get("hmd")
            if offset is not None:
                pose = apply_local_offset(pose, offset)
            self._ever_tracked_hmd = True
            self._last_hmd = _hold_pose(pose)
            frame.sources["hmd"] = source
            return pose

        if self._ever_tracked_hmd and self._last_hmd is not None:
            frame.sources["hmd"] = f"{self._last_hmd.source or 'last'} (lost)"
            return _invalid_copy(self._last_hmd)

        pose = self._manual_hmd(now)
        self._last_hmd = _hold_pose(pose)
        frame.sources["hmd"] = "manual"
        if mode not in ("auto", "manual"):
            frame.warnings.append(f"no {mode} HMD pose; using manual pose")
        return pose

    def _hybrid_rotation(self, marker_rotation, phone: Pose, now: float) -> np.ndarray:
        """Blend a marker yaw into the phone reference and return the result."""
        if self.phone_estimator is not None:
            blended = self.phone_estimator.align_to_marker_orientation(
                marker_rotation, now
            )
            if blended is not None:
                return blended
        return phone.rotation.copy()

    def _place_phone(self, phone: Pose, now: float) -> Pose:
        pose = phone.copy()
        if pose.orientation_only and float(np.linalg.norm(pose.position)) < 1e-9:
            pose.position = _finite_vector(
                self.tracking.manual_hmd_position, 3, [0.0, 1.65, 0.0]
            )
        pose.timestamp = now
        return pose

    # ------------------------------------------------------------------
    # Controllers
    # ------------------------------------------------------------------
    def _compose_controller(
        self,
        side: str,
        snapshot: TrackingSnapshot,
        now: float,
        frame: ComposedFrame,
        max_age: float,
    ) -> Optional[Pose]:
        mode = (self.tracking.left_source if side == "left" else self.tracking.right_source)
        mode = (mode or "auto").lower()
        marker_id = self.tracking.left_marker_id if side == "left" else self.tracking.right_marker_id

        marker = None
        marker_filtered = False
        if self.tracking.markers_enabled and mode in ("auto", "markers"):
            marker, marker_filtered = self._marker_pose(
                snapshot, marker_id, now, max_age
            )
        hand = None
        if (
            marker is None
            and self.tracking.hands_enabled
            and mode in ("auto", "hands")
        ):
            hand = self._fresh_hand(snapshot, side, now, max_age)
        body = None
        if (
            marker is None
            and hand is None
            and self.tracking.body_enabled
            and mode in ("auto", "body")
        ):
            body = self._fresh_body(
                snapshot,
                (f"{side}_hand", f"{side}_wrist", f"{side}_palm"),
                now,
                max_age,
            )

        pose: Optional[Pose] = None
        source = ""
        if marker is not None:
            pose = (
                marker
                if marker_filtered
                else self._smooth(f"{side}:markers", marker, now)
            )
            pose = self._apply_marker_mount(pose, side)
            source = "markers"
        elif hand is not None:
            pose = self._smooth(f"{side}:hands", hand, now)
            offset = self.tracking.hand_offsets.get(side)
            if offset is not None:
                pose = apply_local_offset(pose, offset)
            source = "hands"
        elif body is not None:
            pose = self._smooth(f"{side}:body", body, now)
            source = "body"
        elif mode == "synthetic" or (mode == "auto" and not self._ever_tracked_controller[side]):
            pose = self._synthetic_controller(side, now)
            source = "synthetic"

        if pose is not None:
            offset = self.tracking.pose_offsets.get(side)
            if offset is not None:
                pose = apply_local_offset(pose, offset)
            if source != "synthetic":
                self._ever_tracked_controller[side] = True
                self._last_controller[side] = _hold_pose(pose)
            frame.sources[side] = source
            return pose

        last = self._last_controller[side]
        if last is not None:
            frame.sources[side] = f"{last.source or 'last'} (lost)"
            return _invalid_copy(last)

        # Explicit source that has never produced a pose: keep the controller
        # usable at its configured neutral location.
        pose = self._synthetic_controller(side, now)
        frame.sources[side] = "synthetic"
        return pose

    # ------------------------------------------------------------------
    # Trackers
    # ------------------------------------------------------------------
    def _compose_trackers(
        self,
        snapshot: TrackingSnapshot,
        now: float,
        frame: ComposedFrame,
        max_age: float,
    ) -> None:
        if self.tracker_count <= 0:
            return
        roles = self.tracking.tracker_roles
        for index in range(self.tracker_count):
            device_id = int(DeviceId.TRACKER_BASE) + index
            role = roles[index] if index < len(roles) else "waist"

            # Body trackers are MediaPipe- or externally-tracked only.  Marker
            # IDs are reserved for the HMD and hands, so a tracker can never
            # consume one of the fifteen printed codes.
            pose: Optional[Pose] = None
            source = ""
            body = None
            if self.tracking.body_enabled:
                body = self._fresh_body(
                    snapshot, self._body_names_for_role(role), now, max_age
                )
            if body is not None:
                pose = self._smooth(f"tracker:{device_id}:body", body, now)
                source = f"body:{role}"
            else:
                external = snapshot.tracker_poses.get(device_id)
                if external is not None and pose_is_fresh(external, now, max_age):
                    pose = external.copy()
                    source = "tracker"

            if pose is None:
                continue
            pose_offsets = self.tracking.pose_offsets
            offset = pose_offsets.get(role)
            if offset is not None:
                pose = apply_local_offset(pose, offset)
            offset = pose_offsets.get(str(device_id))
            if offset is not None:
                pose = apply_local_offset(pose, offset)
            frame.trackers[device_id] = pose
            frame.sources[f"tracker:{device_id}"] = source

    _BODY_NAMES_BY_ROLE = {
        "waist": ("hips", "pelvis", "spine_base", "waist"),
        "chest": ("chest", "spine_chest", "neck", "upper_chest"),
        "left_foot": ("left_foot", "left_ankle", "left_toe"),
        "right_foot": ("right_foot", "right_ankle", "right_toe"),
        "left_shoulder": ("left_shoulder", "left_clavicle"),
        "right_shoulder": ("right_shoulder", "right_clavicle"),
        "left_hand": ("left_hand", "left_wrist"),
        "right_hand": ("right_hand", "right_wrist"),
    }

    @classmethod
    def _body_names_for_role(cls, role: str) -> tuple[str, ...]:
        return cls._BODY_NAMES_BY_ROLE.get(role, (role,))

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    def _compose_inputs(self, snapshot: TrackingSnapshot) -> dict[int, ControllerInput]:
        result: dict[int, ControllerInput] = {}
        # Hand inputs are the fallback; real gamepads win.
        for items in (snapshot.hand_inputs, snapshot.gamepads):
            for item in items.values():
                if item is None:
                    continue
                device_id = int(item.device_id)
                if device_id not in (int(DeviceId.LEFT), int(DeviceId.RIGHT)):
                    continue
                result[device_id] = self._sanitize_input(item)
        return result

    @staticmethod
    def _sanitize_input(item: ControllerInput) -> ControllerInput:
        def finite(value: float, fallback: float) -> float:
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                return fallback
            return value if _ISFINITE(value) else fallback

        return ControllerInput(
            device_id=int(item.device_id),
            buttons=item.buttons,
            trigger=clamp(finite(item.trigger, 0.0), 0.0, 1.0),
            grip=clamp(finite(item.grip, 0.0), 0.0, 1.0),
            joystick_x=clamp(finite(item.joystick_x, 0.0), -1.0, 1.0),
            joystick_y=clamp(finite(item.joystick_y, 0.0), -1.0, 1.0),
            trackpad_x=clamp(finite(item.trackpad_x, 0.0), -1.0, 1.0),
            trackpad_y=clamp(finite(item.trackpad_y, 0.0), -1.0, 1.0),
        )


class PhonePoseEstimator:
    """Turns Android IMU samples into an orientation-only HMD pose.

    The estimator maps the Android world frame to play space, applies the
    screen rotation and removes the orientation captured at the last recenter.
    Position is fixed at ``neutral_position`` because a phone IMU cannot
    observe it.  Prediction belongs to the driver, so the estimator only
    extrapolates the newest sample to the consumer timestamp instead of adding
    a second configured horizon.

    A marker board can yaw-align the phone through
    :meth:`align_to_marker_orientation`.  The correction is folded into
    ``_reference`` as a low-passed ``q_marker * conj(q_phone)`` residual, so
    the fast gyro motion stays intact while the slow absolute yaw comes from
    the camera.
    """

    def __init__(
        self,
        neutral_position=(0.0, 1.65, 0.0),
        recenter_on_start: bool = True,
        auto_recenter: bool = True,
        orientation_cutoff: float = 0.0,
        orientation_beta: float = 0.0,
        max_prediction_ms: int = 50,
        timeout_s: float = 1.0,
        marker_blend_tau_s: float = 0.45,
    ):
        self.neutral_position = _finite_vector(neutral_position, 3, [0.0, 1.65, 0.0])
        self.recenter_on_start = bool(recenter_on_start)
        self.auto_recenter = bool(auto_recenter)
        self.orientation_cutoff = max(0.0, float(orientation_cutoff))
        self.orientation_beta = max(0.0, float(orientation_beta))
        self.max_prediction_s = max(0.0, float(max_prediction_ms) / 1000.0)
        self.timeout_s = max(0.0, float(timeout_s))
        self.marker_blend_tau_s = max(0.0, float(marker_blend_tau_s))
        self._filter = (
            AdaptiveQuaternionFilter(self.orientation_cutoff, self.orientation_beta)
            if self.orientation_cutoff > 0.0 or self.orientation_beta > 0.0
            else None
        )
        self.reset()

    def reset(self) -> None:
        self._reference: Optional[np.ndarray] = None
        # Reference before the marker correction is folded in.  Keeping the
        # two separate prevents the correction from being measured against
        # itself and slowly decaying back to the un-aligned yaw.
        self._reference_base: Optional[np.ndarray] = None
        self._marker_correction = IDENTITY.copy()
        self._marker_update_time = 0.0
        self._marker_initialized = False
        self._recenter_pending = self.recenter_on_start
        self._last_sample: Optional[PhoneSample] = None
        self._last_q_screen: Optional[np.ndarray] = None
        self._base_rotation: Optional[np.ndarray] = None
        self._base_timestamp = 0.0
        self._sample_timestamp = 0.0
        self._body_angular_velocity = np.zeros(3, dtype=np.float64)
        self._last_pose: Optional[Pose] = None
        self._rate_hz = 0.0
        self._last_sample_time = 0.0
        if self._filter is not None:
            self._filter.reset()

    @property
    def last_sample(self) -> Optional[PhoneSample]:
        return self._last_sample

    def set_neutral_position(self, position) -> None:
        self.neutral_position = _finite_vector(position, 3, [0.0, 1.65, 0.0])

    def recenter(self, now: Optional[float] = None) -> None:
        """Capture the current orientation as the new forward direction."""
        if self._last_q_screen is None:
            self._recenter_pending = True
            return
        self._reference = self._last_q_screen.copy()
        self._reference_base = self._reference.copy()
        self._marker_correction = IDENTITY.copy()
        self._marker_update_time = 0.0
        self._marker_initialized = False
        self._recenter_pending = False
        stamp = _clock(now)
        self._body_angular_velocity = np.zeros(3, dtype=np.float64)
        self._base_rotation = IDENTITY.copy()
        self._base_timestamp = stamp
        self._sample_timestamp = stamp
        self._last_pose = self._build_pose(IDENTITY.copy(), stamp, valid=True)

    def align_to(self, play_rotation, now: Optional[float] = None) -> None:
        """Make the current phone orientation read as ``play_rotation``.

        This is useful when a marker has already established the play-space
        forward direction and the phone should be yaw-aligned with it.
        """
        if self._last_q_screen is None:
            return
        target = _finite_quaternion(play_rotation)
        if target is None:
            return
        self._reference = normalize(multiply(self._last_q_screen, conjugate(target)))
        self._reference_base = self._reference.copy()
        self._marker_correction = IDENTITY.copy()
        self._marker_update_time = 0.0
        self._marker_initialized = False
        self._recenter_pending = False
        stamp = _clock(now)
        self._body_angular_velocity = np.zeros(3, dtype=np.float64)
        self._base_rotation = target
        self._base_timestamp = stamp
        self._sample_timestamp = stamp
        self._last_pose = self._build_pose(target, stamp, valid=True)

    def align_to_marker_orientation(
        self, marker_rotation, now: Optional[float] = None
    ) -> Optional[np.ndarray]:
        """Blend a marker's absolute yaw into the phone reference.

        ``q_marker * conj(q_phone)`` is the slowly varying residual between
        the camera and the phone.  It is low-passed so camera jitter and the
        phone's own gyro integration do not fight, then folded into
        ``_reference``.  Returns the corrected phone rotation, or ``None``
        when no phone sample is available yet.
        """
        last_q = self._last_q_screen
        reference = self._reference
        if last_q is None or reference is None:
            return None
        marker = _finite_quaternion_components(marker_rotation)
        if marker is None:
            return None
        stamp = _clock(now)

        # Phone orientation before the marker correction.  Measuring the
        # residual against the raw orientation keeps the low-pass from
        # converging to identity and erasing the alignment.  Only yaw is
        # folded in: the phone's gravity-stable pitch and roll are more
        # trustworthy than the planar board's tilt.
        reference_base = self._reference_base
        base = reference_base if reference_base is not None else reference
        if (
            type(base) is np.ndarray
            and base.dtype is _FLOAT64_DTYPE
            and base.ndim == 1
            and base.shape[0] == 4
        ):
            bx, by, bz, bw = base.tolist()
        else:
            bx = float(base[0])
            by = float(base[1])
            bz = float(base[2])
            bw = float(base[3])
        if (
            type(last_q) is np.ndarray
            and last_q.dtype is _FLOAT64_DTYPE
            and last_q.ndim == 1
            and last_q.shape[0] == 4
        ):
            qsx, qsy, qsz, qsw = last_q.tolist()
        else:
            qsx = float(last_q[0])
            qsy = float(last_q[1])
            qsz = float(last_q[2])
            qsw = float(last_q[3])
        # Inline the scalar quaternion helpers below.  Each arithmetic
        # expression matches ``_quat_multiply_components``,
        # ``_quat_normalize_components`` and ``_quat_yaw_only_components``
        # operation for operation so the result stays bit-identical while
        # avoiding tuple/function overhead on every 250 Hz alignment tick.
        ax = -bx
        ay = -by
        az = -bz
        aw = bw
        rx = aw * qsx + ax * qsw + ay * qsz - az * qsy
        ry = aw * qsy - ax * qsz + ay * qsw + az * qsx
        rz = aw * qsz + ax * qsy - ay * qsx + az * qsw
        rw = aw * qsw - ax * qsx - ay * qsy - az * qsz
        length = _SQRT(rx * rx + ry * ry + rz * rz + rw * rw)
        if not _ISFINITE(length) or length < 1e-12:
            px = py = pz = 0.0
            pw = 1.0
        else:
            inv = 1.0 / length
            px = rx * inv
            py = ry * inv
            pz = rz * inv
            pw = rw * inv

        mkx, mky, mkz, mkw = marker
        cpx = -px
        cpy = -py
        cpz = -pz
        mx = mkw * cpx + mkx * pw + mky * cpz - mkz * cpy
        my = mkw * cpy - mkx * cpz + mky * pw + mkz * cpx
        mz = mkw * cpz + mkx * cpy - mky * cpx + mkz * pw
        mw = mkw * pw - mkx * cpx - mky * cpy - mkz * cpz

        length = _SQRT(mx * mx + my * my + mz * mz + mw * mw)
        if not _ISFINITE(length) or length < 1e-12:
            nx = ny = nz = 0.0
            nw = 1.0
        else:
            inv = 1.0 / length
            nx = mx * inv
            ny = my * inv
            nz = mz * inv
            nw = mw * inv
        yaw = _ATAN2(
            2.0 * (nw * ny + nx * nz), 1.0 - 2.0 * (ny * ny + nx * nx)
        )
        half = yaw * 0.5
        s = _SIN(half)
        zero = 0.0 * s
        target = (zero, s, zero, _COS(half))

        if self.marker_blend_tau_s <= 1e-6:
            correction = target
            self._marker_initialized = True
            self._marker_update_time = stamp
        else:
            dt = stamp - self._marker_update_time
            if not self._marker_initialized:
                alpha = 1.0
            elif dt <= 0.0:
                # Duplicate or backward timestamp: keep the existing correction
                # instead of snapping the whole marker residual at once.
                alpha = 0.0
            elif dt > 1.0:
                alpha = 1.0
            else:
                alpha = 1.0 - _EXP(-dt / self.marker_blend_tau_s)
            existing = self._marker_correction
            if (
                type(existing) is np.ndarray
                and existing.dtype is _FLOAT64_DTYPE
                and existing.ndim == 1
                and existing.shape[0] == 4
            ):
                existing_components = cast(
                    tuple[float, float, float, float],
                    tuple(existing.tolist()),
                )
            else:
                existing_components = (
                    float(existing[0]),
                    float(existing[1]),
                    float(existing[2]),
                    float(existing[3]),
                )
            blended = _quat_slerp_components(
                existing_components,
                target,
                max(0.0, min(1.0, alpha)),
            )
            qx, qy, qz, qw = blended
            length = _SQRT(qx * qx + qy * qy + qz * qz + qw * qw)
            if not _ISFINITE(length) or length < 1e-12:
                nx = ny = nz = 0.0
                nw = 1.0
            else:
                inv = 1.0 / length
                nx = qx * inv
                ny = qy * inv
                nz = qz * inv
                nw = qw * inv
            yaw = _ATAN2(
                2.0 * (nw * ny + nx * nz), 1.0 - 2.0 * (ny * ny + nx * nx)
            )
            half = yaw * 0.5
            s = _SIN(half)
            zero = 0.0 * s
            correction = (zero, s, zero, _COS(half))
            if not self._marker_initialized or dt > 0.0:
                self._marker_update_time = stamp
            self._marker_initialized = True
        cx, cy, cz, cw = correction
        existing_correction = self._marker_correction
        if (
            type(existing_correction) is np.ndarray
            and existing_correction.dtype is _FLOAT64_DTYPE
            and existing_correction.shape == (4,)
            and existing_correction.flags.writeable
            and existing_correction is not self._reference
            and existing_correction is not self._reference_base
            and existing_correction is not self._last_q_screen
        ):
            existing_correction[0] = cx
            existing_correction[1] = cy
            existing_correction[2] = cz
            existing_correction[3] = cw
        else:
            self._marker_correction = np.array(correction, dtype=np.float64)
        ncx = -cx
        ncy = -cy
        ncz = -cz
        fx = bw * ncx + bx * cw + by * ncz - bz * ncy
        fy = bw * ncy - bx * ncz + by * cw + bz * ncx
        fz = bw * ncz + bx * ncy - by * ncx + bz * cw
        fw = bw * cw - bx * ncx - by * ncy - bz * ncz
        length = _SQRT(fx * fx + fy * fy + fz * fz + fw * fw)
        if not _ISFINITE(length) or length < 1e-12:
            fx = fy = fz = 0.0
            fw = 1.0
        else:
            inv = 1.0 / length
            fx = fx * inv
            fy = fy * inv
            fz = fz * inv
            fw = fw * inv
        existing_reference = self._reference
        if (
            type(existing_reference) is np.ndarray
            and existing_reference.dtype is _FLOAT64_DTYPE
            and existing_reference.shape == (4,)
            and existing_reference.flags.writeable
            and existing_reference is not self._reference_base
            and existing_reference is not self._last_q_screen
            and existing_reference is not self._marker_correction
        ):
            existing_reference[0] = fx
            existing_reference[1] = fy
            existing_reference[2] = fz
            existing_reference[3] = fw
        else:
            self._reference = np.array([fx, fy, fz, fw], dtype=np.float64)
        ax = -fx
        ay = -fy
        az = -fz
        aw = fw
        rx = aw * qsx + ax * qsw + ay * qsz - az * qsy
        ry = aw * qsy - ax * qsz + ay * qsw + az * qsx
        rz = aw * qsz + ax * qsy - ay * qsx + az * qsw
        rw = aw * qsw - ax * qsx - ay * qsy - az * qsz
        length = _SQRT(rx * rx + ry * ry + rz * rz + rw * rw)
        if not _ISFINITE(length) or length < 1e-12:
            rx = ry = rz = 0.0
            rw = 1.0
        else:
            inv = 1.0 / length
            rx = rx * inv
            ry = ry * inv
            rz = rz * inv
            rw = rw * inv
        existing_base_rotation = self._base_rotation
        if (
            type(existing_base_rotation) is np.ndarray
            and existing_base_rotation.dtype is _FLOAT64_DTYPE
            and existing_base_rotation.shape == (4,)
            and existing_base_rotation.flags.writeable
            and existing_base_rotation is not self._reference
            and existing_base_rotation is not self._reference_base
            and existing_base_rotation is not self._last_q_screen
            and existing_base_rotation is not self._marker_correction
        ):
            existing_base_rotation[0] = rx
            existing_base_rotation[1] = ry
            existing_base_rotation[2] = rz
            existing_base_rotation[3] = rw
            rotation = existing_base_rotation
        else:
            rotation = np.array([rx, ry, rz, rw], dtype=np.float64)
        sample_stamp = (
            self._sample_timestamp
            if self._sample_timestamp > 0.0
            else self._base_timestamp
        )
        # ``_predict`` returns a fresh array (or a copy on the zero-horizon
        # path), so the freshly built rotation can be stored without another
        # defensive copy.
        self._base_rotation = rotation
        self._base_timestamp = sample_stamp
        horizon = min(max(0.0, stamp - sample_stamp), self.max_prediction_s)
        return self._predict(rotation, self._body_angular_velocity, horizon)

    def update(self, sample: PhoneSample, now: Optional[float] = None) -> Optional[Pose]:
        """Process a new IMU sample and return the current predicted pose."""
        now = _clock(now)

        screen_rotation = sample.screen_rotation
        if type(screen_rotation) is int:
            screen_index = screen_rotation & 0x03
        else:
            screen_index = _screen_rotation_index(screen_rotation)
        screen_components = _SCREEN_ROTATION_COMPONENTS[screen_index]
        q_screen = _phone_screen_quaternion_array(
            sample.quaternion, screen_components
        )
        if q_screen is None:
            return self._last_pose
        if self._filter is not None:
            q_screen = self._filter.filter(q_screen, now)

        self._last_sample = sample
        self._last_q_screen = q_screen

        if self._reference is None:
            if self._recenter_pending or self.recenter_on_start:
                self._reference = q_screen.copy()
                self._reference_base = self._reference.copy()
                self._recenter_pending = False
        elif self._recenter_pending:
            self._reference = q_screen.copy()
            self._reference_base = self._reference.copy()
            self._marker_correction = IDENTITY.copy()
            self._marker_update_time = 0.0
            self._marker_initialized = False
            self._recenter_pending = False

        if self._reference is not None:
            ref = self._reference
            if (
                type(ref) is np.ndarray
                and ref.dtype is _FLOAT64_DTYPE
                and ref.ndim == 1
                and ref.shape[0] == 4
            ):
                rx, ry, rz, rw = ref.tolist()
            else:
                rx = float(ref[0])
                ry = float(ref[1])
                rz = float(ref[2])
                rw = float(ref[3])
            if (
                type(q_screen) is np.ndarray
                and q_screen.dtype is _FLOAT64_DTYPE
                and q_screen.ndim == 1
                and q_screen.shape[0] == 4
            ):
                sx, sy, sz, sw = q_screen.tolist()
            else:
                sx = float(q_screen[0])
                sy = float(q_screen[1])
                sz = float(q_screen[2])
                sw = float(q_screen[3])
            ax = -rx
            ay = -ry
            az = -rz
            aw = rw
            q_relative = np.array(
                (
                    aw * sx + ax * sw + ay * sz - az * sy,
                    aw * sy - ax * sz + ay * sw + az * sx,
                    aw * sz + ax * sy - ay * sx + az * sw,
                    aw * sw - ax * sx - ay * sy - az * sz,
                ),
                dtype=_FLOAT64_DTYPE,
            )
        else:
            q_relative = q_screen.copy()

        # Gyroscope values are in the physical device frame. After applying the
        # screen rotation the sensor axes are the screen frame, hence the
        # inverse screen rotation on the angular velocity.
        gyroscope = sample.gyroscope
        if (
            type(gyroscope) is np.ndarray
            and gyroscope.dtype is _FLOAT64_DTYPE
            and gyroscope.ndim == 1
            and gyroscope.shape == (3,)
        ):
            gx, gy, gz = gyroscope.tolist()
            if not (_ISFINITE(gx) and _ISFINITE(gy) and _ISFINITE(gz)):
                gyroscope = _finite_vector(gyroscope, 3)
                gx, gy, gz = gyroscope.tolist()
        else:
            gyroscope = _finite_vector(gyroscope, 3)
            gx, gy, gz = gyroscope.tolist()
        body_omega = _screen_body_omega_components(
            _SCREEN_CONJUGATE_BY_INDEX[screen_index], gx, gy, gz
        )
        # ``np.linalg.norm`` on a 1-D float64 array is sqrt(ravel(x).dot(...)),
        # so keep the same NumPy dot reduction without the Python dispatcher
        # on every 240 Hz IMU sample.
        omega_dot = float(body_omega.dot(body_omega))
        if _SQRT(omega_dot) < 1e-5 and self._base_rotation is not None:
            dt = now - self._base_timestamp
            if 0.0 < dt < 0.5:
                body_omega = to_rotvec(
                    multiply(conjugate(self._base_rotation), q_relative)
                ) / dt

        try:
            rate_stamp = float(sample.timestamp)
        except (TypeError, ValueError, OverflowError):
            rate_stamp = float("nan")
        if _ISFINITE(rate_stamp) and rate_stamp > 0.0:
            if self._last_sample_time > 0.0:
                delta = rate_stamp - self._last_sample_time
                if 1e-4 < delta < 1.0:
                    instant = 1.0 / delta
                    self._rate_hz = (
                        instant if self._rate_hz <= 0.0 else 0.9 * self._rate_hz + 0.1 * instant
                    )
            self._last_sample_time = rate_stamp

        self._base_rotation = q_relative
        self._base_timestamp = now
        self._sample_timestamp = now
        self._body_angular_velocity = body_omega

        pose = self._build_pose(q_relative, now, valid=True)
        self._last_pose = pose
        return pose

    @property
    def valid_age_s(self) -> float:
        """Maximum sample age that still counts as live tracking.

        Three missed samples at the observed rate is the useful definition;
        ``timeout_s`` remains a hard cutoff for a phone that vanished
        completely.
        """
        if self._rate_hz > 0.5:
            return min(self.timeout_s, 3.0 / self._rate_hz)
        return min(self.timeout_s, 0.12)

    def pose(self, now: Optional[float] = None) -> Optional[Pose]:
        """Return the latest pose, extrapolated to ``now``."""
        base = self._base_rotation
        if self._last_pose is None or base is None:
            return None
        now = _clock(now)
        age = max(0.0, now - self._base_timestamp)
        stale = age > self.valid_age_s
        omega = self._body_angular_velocity
        if (
            type(base) is np.ndarray
            and base.dtype is _FLOAT64_DTYPE
            and base.ndim == 1
            and base.shape[0] == 4
            and type(omega) is np.ndarray
            and omega.dtype is _FLOAT64_DTYPE
            and omega.ndim == 1
            and omega.shape[0] == 3
        ):
            # Fuse the prediction, normalization and pose construction while
            # keeping both normalization passes of the historical
            # ``_predict`` + ``_build_pose`` path.  Dropping the second pass
            # would change the last bit of the reported orientation.
            if stale:
                self._body_angular_velocity = np.zeros(3, dtype=np.float64)
                bx, by, bz, bw = base.tolist()
                length = _SQRT(bx * bx + by * by + bz * bz + bw * bw)
                if not _ISFINITE(length) or length < 1e-12:
                    qx = qy = qz = 0.0
                    qw = 1.0
                else:
                    inv = 1.0 / length
                    qx = bx * inv
                    qy = by * inv
                    qz = bz * inv
                    qw = bw * inv
                pose = Pose(
                    self.neutral_position.copy(),
                    np.array((qx, qy, qz, qw), dtype=_FLOAT64_DTYPE),
                    _ZERO3.copy(),
                    np.zeros(3, dtype=np.float64),
                    float(now),
                    False,
                    True,
                    "phone",
                )
                self._last_pose = pose
                return pose
            horizon = min(age, self.max_prediction_s)
            rx, ry, rz, rw = base.tolist()
            wx, wy, wz = omega.tolist()
            if horizon > 0.0 and _SQRT(wx * wx + wy * wy + wz * wz) >= 1e-8:
                dx = wx * horizon
                dy = wy * horizon
                dz = wz * horizon
                angle = _SQRT(dx * dx + dy * dy + dz * dz)
                if not _ISFINITE(angle) or angle < 1e-12:
                    sx = sy = sz = 0.0
                    sw = 1.0
                else:
                    half = 0.5 * angle
                    scale = _SIN(half) / angle
                    sx = dx * scale
                    sy = dy * scale
                    sz = dz * scale
                    sw = _COS(half)
                mx = rw * sx + rx * sw + ry * sz - rz * sy
                my = rw * sy - rx * sz + ry * sw + rz * sx
                mz = rw * sz + rx * sy - ry * sx + rz * sw
                mw = rw * sw - rx * sx - ry * sy - rz * sz
                length = _SQRT(mx * mx + my * my + mz * mz + mw * mw)
                if not _ISFINITE(length) or length < 1e-12:
                    rx = ry = rz = 0.0
                    rw = 1.0
                else:
                    inv = 1.0 / length
                    rx = mx * inv
                    ry = my * inv
                    rz = mz * inv
                    rw = mw * inv
            length = _SQRT(rx * rx + ry * ry + rz * rz + rw * rw)
            if not _ISFINITE(length) or length < 1e-12:
                qx = qy = qz = 0.0
                qw = 1.0
            else:
                inv = 1.0 / length
                qx = rx * inv
                qy = ry * inv
                qz = rz * inv
                qw = rw * inv
            tx = 2.0 * (qy * wz - qz * wy)
            ty = 2.0 * (qz * wx - qx * wz)
            tz = 2.0 * (qx * wy - qy * wx)
            angular_velocity = np.array(
                (
                    wx + qw * tx + (qy * tz - qz * ty),
                    wy + qw * ty + (qz * tx - qx * tz),
                    wz + qw * tz + (qx * ty - qy * tx),
                ),
                dtype=_FLOAT64_DTYPE,
            )
            pose = Pose(
                self.neutral_position.copy(),
                np.array((qx, qy, qz, qw), dtype=_FLOAT64_DTYPE),
                _ZERO3.copy(),
                angular_velocity,
                float(now),
                age <= self.timeout_s,
                True,
                "phone",
            )
            self._last_pose = pose
            return pose

        if stale:
            # Do not extrapolate stale gyro data even on the first stale call.
            # A frozen orientation with a live gyro vector makes the driver
            # keep rotating a pose that no longer receives samples.
            rotation = base.copy()
            self._body_angular_velocity = np.zeros(3, dtype=np.float64)
        else:
            horizon = min(age, self.max_prediction_s)
            rotation = self._predict(base, omega, horizon)
        valid = age <= self.timeout_s and not stale
        pose = self._build_pose(rotation, now, valid=valid)
        if stale:
            pose.angular_velocity = np.zeros(3, dtype=np.float64)
        self._last_pose = pose
        return pose

    def _predict(self, rotation: np.ndarray, body_omega: np.ndarray, seconds: float) -> np.ndarray:
        if seconds <= 0.0:
            return rotation.copy()
        if (
            type(rotation) is np.ndarray
            and rotation.dtype is _FLOAT64_DTYPE
            and rotation.ndim == 1
            and rotation.shape[0] == 4
            and type(body_omega) is np.ndarray
            and body_omega.dtype is _FLOAT64_DTYPE
            and body_omega.ndim == 1
            and body_omega.shape[0] == 3
        ):
            wx, wy, wz = body_omega.tolist()
            if _SQRT(wx * wx + wy * wy + wz * wz) < 1e-8:
                return rotation.copy()
            dx = wx * seconds
            dy = wy * seconds
            dz = wz * seconds
            angle = _SQRT(dx * dx + dy * dy + dz * dz)
            if not _ISFINITE(angle) or angle < 1e-12:
                qx = qy = qz = 0.0
                qw = 1.0
            else:
                half = 0.5 * angle
                scale = _SIN(half) / angle
                qx = dx * scale
                qy = dy * scale
                qz = dz * scale
                qw = _COS(half)
            rx, ry, rz, rw = rotation.tolist()
            mx = rw * qx + rx * qw + ry * qz - rz * qy
            my = rw * qy - rx * qz + ry * qw + rz * qx
            mz = rw * qz + rx * qy - ry * qx + rz * qw
            mw = rw * qw - rx * qx - ry * qy - rz * qz
            length = _SQRT(mx * mx + my * my + mz * mz + mw * mw)
            if not _ISFINITE(length) or length < 1e-12:
                nx = ny = nz = 0.0
                nw = 1.0
            else:
                inv = 1.0 / length
                nx = mx * inv
                ny = my * inv
                nz = mz * inv
                nw = mw * inv
            return np.array((nx, ny, nz, nw), dtype=_FLOAT64_DTYPE)
        if float(np.linalg.norm(body_omega)) < 1e-8:
            return rotation.copy()
        return normalize(multiply(rotation, from_rotvec(body_omega * seconds)))

    def _build_pose(self, rotation: np.ndarray, timestamp: float, valid: bool) -> Pose:
        omega = self._body_angular_velocity
        if (
            type(rotation) is np.ndarray
            and rotation.dtype is _FLOAT64_DTYPE
            and rotation.ndim == 1
            and rotation.shape[0] == 4
            and type(omega) is np.ndarray
            and omega.dtype is _FLOAT64_DTYPE
            and omega.ndim == 1
            and omega.shape[0] == 3
        ):
            qx, qy, qz, qw = rotation.tolist()
            length = _SQRT(qx * qx + qy * qy + qz * qz + qw * qw)
            if not _ISFINITE(length) or length < 1e-12:
                qx = qy = qz = 0.0
                qw = 1.0
            else:
                inv = 1.0 / length
                qx = qx * inv
                qy = qy * inv
                qz = qz * inv
                qw = qw * inv
            vx, vy, vz = omega.tolist()
            tx = 2.0 * (qy * vz - qz * vy)
            ty = 2.0 * (qz * vx - qx * vz)
            tz = 2.0 * (qx * vy - qy * vx)
            angular_velocity = np.array(
                (
                    vx + qw * tx + (qy * tz - qz * ty),
                    vy + qw * ty + (qz * tx - qx * tz),
                    vz + qw * tz + (qx * ty - qy * tx),
                ),
                dtype=_FLOAT64_DTYPE,
            )
            normalized = np.array((qx, qy, qz, qw), dtype=_FLOAT64_DTYPE)
        else:
            angular_velocity = rotate(rotation, omega)
            normalized = normalize(rotation)
        return Pose(
            self.neutral_position.copy(),
            normalized,
            _ZERO3.copy(),
            angular_velocity,
            float(timestamp),
            bool(valid),
            True,
            "phone",
        )
