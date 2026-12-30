"""Quaternion and small vector helpers.

Quaternions are numpy arrays in ``(x, y, z, w)`` order, matching OpenVR and the
wire protocol. The functions are intentionally dependency light: numpy only.
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-12
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def normalize(q) -> np.ndarray:
    if isinstance(q, np.ndarray):
        if q.ndim == 1 and q.shape[0] == 4:
            x = float(q[0])
            y = float(q[1])
            z = float(q[2])
            w = float(q[3])
        else:
            raw = q.reshape(-1)
            x = float(raw[0])
            y = float(raw[1])
            z = float(raw[2])
            w = float(raw[3])
    else:
        raw = np.asarray(q, dtype=np.float64).reshape(-1)
        x = float(raw[0])
        y = float(raw[1])
        z = float(raw[2])
        w = float(raw[3])
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < _EPS:
        return IDENTITY.copy()
    inv = 1.0 / length
    return np.array([x * inv, y * inv, z * inv, w * inv], dtype=np.float64)


def conjugate(q) -> np.ndarray:
    if isinstance(q, np.ndarray) and q.ndim == 1 and q.shape[0] == 4:
        return np.array([-float(q[0]), -float(q[1]), -float(q[2]), float(q[3])])
    raw = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([-float(raw[0]), -float(raw[1]), -float(raw[2]), float(raw[3])])


def inverse(q) -> np.ndarray:
    raw = np.asarray(q, dtype=np.float64).reshape(4)
    x = float(raw[0])
    y = float(raw[1])
    z = float(raw[2])
    w = float(raw[3])
    length_sq = x * x + y * y + z * z + w * w
    if not math.isfinite(length_sq) or length_sq < _EPS * _EPS:
        return IDENTITY.copy()
    inv = 1.0 / length_sq
    return np.array([-x * inv, -y * inv, -z * inv, w * inv], dtype=np.float64)


def multiply(a, b) -> np.ndarray:
    if (
        isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
        and a.ndim == 1
        and b.ndim == 1
        and a.shape[0] == 4
        and b.shape[0] == 4
    ):
        ax = float(a[0])
        ay = float(a[1])
        az = float(a[2])
        aw = float(a[3])
        bx = float(b[0])
        by = float(b[1])
        bz = float(b[2])
        bw = float(b[3])
    else:
        ax, ay, az, aw = np.asarray(a, dtype=np.float64).reshape(4)
        bx, by, bz, bw = np.asarray(b, dtype=np.float64).reshape(4)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def multiply_many(*quaternions) -> np.ndarray:
    result = IDENTITY.copy()
    for q in quaternions:
        result = multiply(result, q)
    return result


def rotate(q, v) -> np.ndarray:
    """Rotate a 3-vector by quaternion ``q``.

    Scalar arithmetic avoids the per-call allocations and overhead of
    ``np.cross``: this helper sits on the hot path of every projection and
    pose conversion.
    """
    if isinstance(q, np.ndarray) and q.ndim == 1 and q.shape[0] == 4:
        rx = float(q[0])
        ry = float(q[1])
        rz = float(q[2])
        rw = float(q[3])
    else:
        raw = np.asarray(q, dtype=np.float64).reshape(4)
        rx = float(raw[0])
        ry = float(raw[1])
        rz = float(raw[2])
        rw = float(raw[3])
    length = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
    if not math.isfinite(length) or length < _EPS:
        qx = qy = qz = 0.0
        qw = 1.0
    else:
        inv = 1.0 / length
        qx = rx * inv
        qy = ry * inv
        qz = rz * inv
        qw = rw * inv
    if isinstance(v, np.ndarray) and v.ndim == 1 and v.shape[0] == 3:
        vx = float(v[0])
        vy = float(v[1])
        vz = float(v[2])
    else:
        vector = np.asarray(v, dtype=np.float64).reshape(3)
        vx, vy, vz = float(vector[0]), float(vector[1]), float(vector[2])
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.array(
        [
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        ],
        dtype=np.float64,
    )


def _rotation_components(q) -> tuple[float, float, float, float]:
    """Return normalized quaternion components exactly as :func:`rotate`."""
    if isinstance(q, np.ndarray) and q.ndim == 1 and q.shape[0] == 4:
        rx = float(q[0])
        ry = float(q[1])
        rz = float(q[2])
        rw = float(q[3])
    else:
        raw = np.asarray(q, dtype=np.float64).reshape(4)
        rx = float(raw[0])
        ry = float(raw[1])
        rz = float(raw[2])
        rw = float(raw[3])
    length = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
    if not math.isfinite(length) or length < _EPS:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / length
    return (rx * inv, ry * inv, rz * inv, rw * inv)


def _rotate_normalized(
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    vx: float,
    vy: float,
    vz: float,
) -> tuple[float, float, float]:
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _multiply_components(
    ax: float,
    ay: float,
    az: float,
    aw: float,
    bx: float,
    by: float,
    bz: float,
    bw: float,
) -> tuple[float, float, float, float]:
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quaternion_components(q) -> tuple[float, float, float, float]:
    """Extract components with :func:`multiply`'s accepted input shapes."""
    if isinstance(q, np.ndarray) and q.ndim == 1 and q.shape[0] == 4:
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    raw = np.asarray(q, dtype=np.float64).reshape(4)
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _axis_angle_quaternion(
    ax: float, ay: float, az: float, angle_rad: float
) -> np.ndarray:
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if (
        not math.isfinite(length)
        or length < _EPS
        or not math.isfinite(angle_rad)
    ):
        return IDENTITY.copy()
    half = float(angle_rad) * 0.5
    s = math.sin(half) / length
    return np.array(
        [ax * s, ay * s, az * s, math.cos(half)],
        dtype=np.float64,
    )


def from_axis_angle(axis, angle_rad: float) -> np.ndarray:
    raw = np.asarray(axis, dtype=np.float64)
    ax = float(raw.flat[0])
    ay = float(raw.flat[1])
    az = float(raw.flat[2])
    return _axis_angle_quaternion(ax, ay, az, angle_rad)


def from_rotvec(rotvec) -> np.ndarray:
    if isinstance(rotvec, np.ndarray):
        if rotvec.ndim == 1 and rotvec.shape[0] == 3:
            x = float(rotvec[0])
            y = float(rotvec[1])
            z = float(rotvec[2])
        else:
            raw = rotvec.reshape(-1)
            x = float(raw[0])
            y = float(raw[1])
            z = float(raw[2])
    else:
        raw = np.asarray(rotvec, dtype=np.float64).reshape(-1)
        x = float(raw[0])
        y = float(raw[1])
        z = float(raw[2])
    angle = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(angle) or angle < _EPS:
        return IDENTITY.copy()
    half = 0.5 * angle
    scale = math.sin(half) / angle
    return np.array(
        [x * scale, y * scale, z * scale, math.cos(half)],
        dtype=np.float64,
    )


def to_rotvec(q) -> np.ndarray:
    if isinstance(q, np.ndarray):
        if q.ndim == 1 and q.shape[0] == 4:
            qx = float(q[0])
            qy = float(q[1])
            qz = float(q[2])
            qw = float(q[3])
        else:
            raw = q.reshape(-1)
            qx = float(raw[0])
            qy = float(raw[1])
            qz = float(raw[2])
            qw = float(raw[3])
    else:
        raw = np.asarray(q, dtype=np.float64).reshape(-1)
        qx = float(raw[0])
        qy = float(raw[1])
        qz = float(raw[2])
        qw = float(raw[3])
    length = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(length) or length < _EPS:
        return np.zeros(3)
    inv = 1.0 / length
    qx *= inv
    qy *= inv
    qz *= inv
    qw *= inv
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    w = max(-1.0, min(1.0, qw))
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-8:
        return np.zeros(3)
    scale = angle / s
    return np.array([qx * scale, qy * scale, qz * scale], dtype=np.float64)


def from_euler_zyx_deg(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Yaw (Y), then pitch (X), then roll (Z), in degrees."""
    qy = from_axis_angle((0.0, 1.0, 0.0), math.radians(yaw_deg))
    qx = from_axis_angle((1.0, 0.0, 0.0), math.radians(pitch_deg))
    qz = from_axis_angle((0.0, 0.0, 1.0), math.radians(roll_deg))
    return multiply_many(qy, qx, qz)


def to_euler_zyx_deg(q) -> tuple[float, float, float]:
    """Return ``(yaw, pitch, roll)`` in degrees.

    Inverse of :func:`from_euler_zyx_deg`: yaw is around +Y, pitch around +X
    and roll around +Z, applied as ``R_y(yaw) * R_x(pitch) * R_z(roll)``.
    """
    m = to_matrix(q)
    sin_pitch = max(-1.0, min(1.0, -float(m[1, 2])))
    pitch = math.asin(sin_pitch)
    if abs(sin_pitch) < 0.999999:
        yaw = math.atan2(float(m[0, 2]), float(m[2, 2]))
        roll = math.atan2(float(m[1, 0]), float(m[1, 1]))
    else:
        # Gimbal lock: yaw and roll describe the same rotation; put it all
        # into yaw and leave roll at zero.
        if sin_pitch > 0.0:
            yaw = math.atan2(float(m[0, 1]), float(m[0, 0]))
        else:
            yaw = math.atan2(-float(m[0, 1]), float(m[0, 0]))
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _quaternion_from_matrix_components(
    m00: float,
    m01: float,
    m02: float,
    m10: float,
    m11: float,
    m12: float,
    m20: float,
    m21: float,
    m22: float,
) -> np.ndarray:
    if not (
        math.isfinite(m00)
        and math.isfinite(m01)
        and math.isfinite(m02)
        and math.isfinite(m10)
        and math.isfinite(m11)
        and math.isfinite(m12)
        and math.isfinite(m20)
        and math.isfinite(m21)
        and math.isfinite(m22)
    ):
        return IDENTITY.copy()
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        if not math.isfinite(s) or s <= 0.0:
            return IDENTITY.copy()
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(0.0, 1.0 + m00 - m11 - m22)) * 2.0
        if not math.isfinite(s) or s <= 0.0:
            return IDENTITY.copy()
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(0.0, 1.0 + m11 - m00 - m22)) * 2.0
        if not math.isfinite(s) or s <= 0.0:
            return IDENTITY.copy()
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + m22 - m00 - m11)) * 2.0
        if not math.isfinite(s) or s <= 0.0:
            return IDENTITY.copy()
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < _EPS:
        return IDENTITY.copy()
    inv = 1.0 / length
    return np.array(
        [x * inv, y * inv, z * inv, w * inv], dtype=np.float64
    )


def from_matrix(matrix) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a quaternion."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError("expected a 3x3 matrix")
    return _quaternion_from_matrix_components(
        float(m[0, 0]),
        float(m[0, 1]),
        float(m[0, 2]),
        float(m[1, 0]),
        float(m[1, 1]),
        float(m[1, 2]),
        float(m[2, 0]),
        float(m[2, 1]),
        float(m[2, 2]),
    )


def to_matrix(q) -> np.ndarray:
    x, y, z, w = normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ]
    )


def slerp(a, b, t: float) -> np.ndarray:
    a = normalize(a)
    b = normalize(b)
    t = max(0.0, min(1.0, float(t)))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return normalize(a + t * (b - a))
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return normalize(s0 * a + s1 * b)


def angle_between(a, b) -> float:
    a = normalize(a)
    b = normalize(b)
    dot = abs(float(np.dot(a, b)))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))


def yaw_only(q) -> np.ndarray:
    x, y, z, w = _rotation_components(q)
    yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + x * x))
    return _axis_angle_quaternion(0.0, 1.0, 0.0, yaw)


def project_on_plane(q, normal=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Remove rotation around ``normal`` from a quaternion (best effort)."""
    n = normalize_axis(normal)
    v = rotate(q, n)
    v = v - n * float(np.dot(v, n))
    if float(np.linalg.norm(v)) < 1e-8:
        return IDENTITY.copy()
    tilt = from_two_vectors(n, v / np.linalg.norm(v))
    return tilt


def _normalized_axis_components(v) -> tuple[float, float, float]:
    if (
        isinstance(v, np.ndarray)
        and v.ndim == 1
        and v.shape[0] == 3
        and v.dtype.kind in "fiu"
    ):
        vx = float(v[0])
        vy = float(v[1])
        vz = float(v[2])
    elif isinstance(v, (tuple, list)) and len(v) == 3:
        vx = float(v[0])
        vy = float(v[1])
        vz = float(v[2])
    else:
        raw = np.asarray(v, dtype=np.float64).reshape(3)
        vx = float(raw[0])
        vy = float(raw[1])
        vz = float(raw[2])
    length = math.sqrt(vx * vx + vy * vy + vz * vz)
    if not math.isfinite(length) or length <= _EPS:
        return (0.0, 0.0, 1.0)
    return (vx / length, vy / length, vz / length)


def normalize_axis(v) -> np.ndarray:
    x, y, z = _normalized_axis_components(v)
    return np.array([x, y, z], dtype=np.float64)


def _cross_components(
    ax: float, ay: float, az: float, bx: float, by: float, bz: float
) -> tuple[float, float, float]:
    return (
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    )


def from_two_vectors(a, b) -> np.ndarray:
    ax, ay, az = _normalized_axis_components(a)
    bx, by, bz = _normalized_axis_components(b)
    dot = ax * bx + ay * by + az * bz
    if dot < -1.0:
        dot = -1.0
    elif dot > 1.0:
        dot = 1.0
    if dot > 0.999999:
        return IDENTITY.copy()
    if dot < -0.999999:
        cx, cy, cz = _cross_components(ax, ay, az, 1.0, 0.0, 0.0)
        if math.sqrt(cx * cx + cy * cy + cz * cz) < 1e-6:
            cx, cy, cz = _cross_components(ax, ay, az, 0.0, 1.0, 0.0)
        return _axis_angle_quaternion(cx, cy, cz, math.pi)
    cx, cy, cz = _cross_components(ax, ay, az, bx, by, bz)
    angle = math.acos(dot)
    return _axis_angle_quaternion(cx, cy, cz, angle)


def clamp(value: float, low: float, high: float) -> float:
    if math.isnan(value):
        return low
    return low if value < low else high if value > high else value


def apply_deadzone(value: float, deadzone: float) -> float:
    try:
        value = float(value)
        deadzone = float(deadzone)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    if not math.isfinite(deadzone) or deadzone <= 0.0:
        return clamp(value, -1.0, 1.0)
    deadzone = min(deadzone, 0.999999)
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    scaled = (magnitude - deadzone) / (1.0 - deadzone)
    return math.copysign(clamp(scaled, 0.0, 1.0), value)


# Camera optical frame (x right, y down, z forward) -> view frame
# (x right, y up, z backward, i.e. OpenVR/HMD convention).
OPTICAL_TO_VIEW = from_axis_angle((1.0, 0.0, 0.0), math.pi)
_OPTICAL_TO_VIEW_ROTATION = _rotation_components(OPTICAL_TO_VIEW)
_OPTICAL_TO_VIEW_QUATERNION = _quaternion_components(OPTICAL_TO_VIEW)


def _normalized_quaternion_components(q) -> tuple[float, float, float, float]:
    """Return normalized quaternion components with :func:`normalize` semantics."""
    if isinstance(q, np.ndarray):
        if q.ndim == 1 and q.shape[0] == 4:
            x = float(q[0])
            y = float(q[1])
            z = float(q[2])
            w = float(q[3])
        else:
            raw = q.reshape(-1)
            x = float(raw[0])
            y = float(raw[1])
            z = float(raw[2])
            w = float(raw[3])
    else:
        raw = np.asarray(q, dtype=np.float64).reshape(-1)
        x = float(raw[0])
        y = float(raw[1])
        z = float(raw[2])
        w = float(raw[3])
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < _EPS:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv, w * inv)


def _normalize_components(
    x: float, y: float, z: float, w: float
) -> tuple[float, float, float, float]:
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < _EPS:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv, w * inv)


def _vector3_components(value) -> tuple[float, float, float]:
    if (
        isinstance(value, np.ndarray)
        and value.ndim == 1
        and value.shape[0] == 3
        and value.dtype.kind in "fiub"
    ):
        return (float(value[0]), float(value[1]), float(value[2]))
    raw = np.asarray(value, dtype=np.float64).reshape(3)
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _camera_play_transform(camera_position, camera_rotation):
    """Precompute scalar camera-to-play rotation terms for many points."""
    px, py, pz = _vector3_components(camera_position)
    # Match normalize(camera_rotation) followed by _rotation_components():
    # the historical path normalized the rounded quaternion a second time.
    camera_components = _normalized_quaternion_components(camera_rotation)
    qx, qy, qz, qw = _normalize_components(*camera_components)
    return (
        px,
        py,
        pz,
        qx,
        qy,
        qz,
        qw,
        *_OPTICAL_TO_VIEW_ROTATION,
    )


def _optical_point_to_play_transformed(transform, optical_point) -> np.ndarray:
    if (
        isinstance(optical_point, np.ndarray)
        and optical_point.ndim == 1
        and optical_point.shape[0] == 3
    ):
        vx = float(optical_point[0])
        vy = float(optical_point[1])
        vz = float(optical_point[2])
    else:
        raw = np.asarray(optical_point, dtype=np.float64).reshape(3)
        vx = float(raw[0])
        vy = float(raw[1])
        vz = float(raw[2])
    px, py, pz, qx, qy, qz, qw, ox, oy, oz, ow = transform
    vx, vy, vz = _rotate_normalized(ox, oy, oz, ow, vx, vy, vz)
    vx, vy, vz = _rotate_normalized(qx, qy, qz, qw, vx, vy, vz)
    return np.array([px + vx, py + vy, pz + vz], dtype=np.float64)


def camera_optical_to_play(camera_position, camera_rotation, optical_position, optical_rotation):
    """Transform a pose expressed in OpenCV camera coordinates to play space.

    ``camera_rotation`` is the orientation of the camera as if it were an HMD:
    looking down -Z with +Y up. Pass the optical frame rotation (from solvePnP)
    and this function applies the one-time optical-to-view axis conversion.
    """
    px, py, pz = _vector3_components(camera_position)
    cx, cy, cz, cw = _normalized_quaternion_components(camera_rotation)
    qx, qy, qz, qw = _normalize_components(cx, cy, cz, cw)
    vx, vy, vz = _vector3_components(optical_position)
    vx, vy, vz = _rotate_normalized(*_OPTICAL_TO_VIEW_ROTATION, vx, vy, vz)
    vx, vy, vz = _rotate_normalized(qx, qy, qz, qw, vx, vy, vz)
    pose_position = np.array(
        [px + vx, py + vy, pz + vz],
        dtype=np.float64,
    )
    # multiply_many(camera_q, OPTICAL_TO_VIEW, optical_rotation)
    ox, oy, oz, ow = _OPTICAL_TO_VIEW_QUATERNION
    rx, ry, rz, rw = _quaternion_components(optical_rotation)
    sx = cw * ox + cx * ow + cy * oz - cz * oy
    sy = cw * oy - cx * oz + cy * ow + cz * ox
    sz = cw * oz + cx * oy - cy * ox + cz * ow
    sw = cw * ow - cx * ox - cy * oy - cz * oz
    tx = sw * rx + sx * rw + sy * rz - sz * ry
    ty = sw * ry - sx * rz + sy * rw + sz * rx
    tz = sw * rz + sx * ry - sy * rx + sz * rw
    tw = sw * rw - sx * rx - sy * ry - sz * rz
    length = math.sqrt(tx * tx + ty * ty + tz * tz + tw * tw)
    if not math.isfinite(length) or length < _EPS:
        pose_rotation = IDENTITY.copy()
    else:
        inv = 1.0 / length
        pose_rotation = np.array(
            [tx * inv, ty * inv, tz * inv, tw * inv], dtype=np.float64
        )
    return pose_position, pose_rotation


def euler_deg_to_quaternion(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    return from_euler_zyx_deg(yaw_deg, pitch_deg, roll_deg)
