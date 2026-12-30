import math
import struct

import numpy as np
import pytest

from openvrcardboard.mathutil import (
    _OPTICAL_TO_VIEW_ROTATION,
    IDENTITY,
    OPTICAL_TO_VIEW,
    _camera_play_transform,
    _multiply_components,
    _optical_point_to_play_transformed,
    _quaternion_components,
    _quaternion_from_matrix_components,
    _rotate_normalized,
    _rotation_components,
    angle_between,
    apply_deadzone,
    camera_optical_to_play,
    clamp,
    conjugate,
    from_axis_angle,
    from_euler_zyx_deg,
    from_matrix,
    from_rotvec,
    from_two_vectors,
    inverse,
    multiply,
    normalize,
    normalize_axis,
    rotate,
    slerp,
    to_euler_zyx_deg,
    to_matrix,
    to_rotvec,
)


def test_quaternion_identity_and_inverse():
    q = normalize([0.1, 0.2, 0.3, 0.9])
    assert np.allclose(multiply(q, IDENTITY), q)
    assert np.allclose(multiply(q, inverse(q)), IDENTITY, atol=1e-9)
    assert np.allclose(multiply(q, conjugate(q)), IDENTITY, atol=1e-9)


def test_inverse_accepts_small_quaternions_that_normalize_accepts():
    q = 1e-7 * normalize([0.1, 0.2, 0.3, 0.9])
    assert np.allclose(multiply(q, inverse(q)), IDENTITY, atol=1e-9)


def test_rotate_matches_matrix():
    q = from_euler_zyx_deg(35.0, -20.0, 12.0)
    vector = np.array([1.0, 2.0, 3.0])
    assert rotate(q, vector) == pytest.approx(to_matrix(q) @ vector)


def test_matrix_roundtrip():
    q = from_euler_zyx_deg(-70.0, 25.0, 40.0)
    result = from_matrix(to_matrix(q))
    assert angle_between(q, result) < 1e-6


@pytest.mark.parametrize(
    "yaw,pitch,roll",
    [
        (0.0, 0.0, 0.0),
        (90.0, 0.0, 0.0),
        (0.0, 45.0, 0.0),
        (0.0, 0.0, -30.0),
        (35.0, -20.0, 12.0),
        (-170.0, 60.0, 5.0),
    ],
)
def test_euler_roundtrip(yaw, pitch, roll):
    q = from_euler_zyx_deg(yaw, pitch, roll)
    result = to_euler_zyx_deg(q)
    assert result[0] == pytest.approx(yaw, abs=1e-6)
    assert result[1] == pytest.approx(pitch, abs=1e-6)
    assert result[2] == pytest.approx(roll, abs=1e-6)


def test_euler_gimbal_lock_keeps_pitch():
    q = from_euler_zyx_deg(30.0, 90.0, 0.0)
    yaw, pitch, roll = to_euler_zyx_deg(q)
    assert pitch == pytest.approx(90.0)
    assert roll == pytest.approx(0.0)
    rebuilt = from_euler_zyx_deg(yaw, pitch, roll)
    assert angle_between(q, rebuilt) < 1e-6


def test_rotvec_roundtrip():
    rotvec = np.array([0.3, -0.4, 0.5])
    q = from_rotvec(rotvec)
    assert to_rotvec(q) == pytest.approx(rotvec)
    assert angle_between(q, IDENTITY) == pytest.approx(np.linalg.norm(rotvec))


def test_slerp_handles_shortest_path():
    a = from_axis_angle((0.0, 1.0, 0.0), math.radians(170.0))
    b = from_axis_angle((0.0, 1.0, 0.0), math.radians(-170.0))
    middle = slerp(a, b, 0.5)
    yaw = to_euler_zyx_deg(middle)[0]
    assert abs(abs(yaw) - 180.0) < 1e-6


def test_clamp_and_deadzone_handle_nonfinite_values():
    assert clamp(float("nan"), 0.0, 1.0) == 0.0
    assert apply_deadzone(float("inf"), 0.1) == 0.0
    assert apply_deadzone(float("nan"), 0.1) == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_math_inputs_fall_back_to_safe_values(bad):
    for q in (
        inverse([bad, 0.0, 0.0, 1.0]),
        from_rotvec([bad, 0.0, 0.0]),
        from_axis_angle((bad, 0.0, 0.0), 1.0),
        from_axis_angle((1.0, 0.0, 0.0), bad),
        from_matrix(np.full((3, 3), bad)),
    ):
        assert np.all(np.isfinite(q))
        assert angle_between(q, IDENTITY) < 1e-6
    axis = normalize_axis([bad, 0.0, 0.0])
    assert np.all(np.isfinite(axis))
    assert float(np.linalg.norm(axis)) == pytest.approx(1.0)
    assert math.isfinite(clamp(bad, 0.0, 1.0))


def test_from_two_vectors_and_deadzone():
    q = from_two_vectors((0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
    assert rotate(q, (0.0, 1.0, 0.0)) == pytest.approx([0.0, 0.0, -1.0])
    assert apply_deadzone(0.05, 0.1) == 0.0
    assert apply_deadzone(-1.0, 0.1) == -1.0
    assert apply_deadzone(0.55, 0.1) == pytest.approx(0.5)


def test_deadzone_handles_overflowing_values():
    assert apply_deadzone(10**400, 0.1) == 0.0
    assert apply_deadzone(0.5, 10**400) == 0.0


def test_matrix_components_helper_matches_public_from_matrix():
    matrices = [
        to_matrix(from_euler_zyx_deg(35.0, -20.0, 12.0)),
        np.eye(3),
        np.diag([-1.0, -1.0, 1.0]),
        np.full((3, 3), float("nan")),
    ]
    for matrix in matrices:
        rows = matrix.reshape(-1)
        result = _quaternion_from_matrix_components(*rows)
        assert np.array_equal(result, from_matrix(matrix))


def test_vector_helpers_accept_sequence_and_array_inputs_identically():
    a = [0.3, -0.4, 0.5]
    b = (0.2, 0.7, -0.1)
    expected = from_two_vectors(np.asarray(a), np.asarray(b))
    assert np.array_equal(from_two_vectors(a, b), expected)
    assert np.array_equal(from_two_vectors(tuple(a), list(b)), expected)
    assert np.array_equal(normalize_axis(a), normalize_axis(np.asarray(a)))


def test_camera_play_transform_matches_public_rotation_helpers():
    position = np.array([0.2, 1.3, -2.1])
    rotation = normalize([0.1, -0.2, 0.3, 0.9])
    transform = _camera_play_transform(position, rotation)
    for optical in (
        [0.0, 0.0, 0.0],
        [1.2, -0.4, 3.1],
        (0.2, 0.7, -1.5),
    ):
        expected = position + rotate(
            rotation, rotate(OPTICAL_TO_VIEW, optical)
        )
        assert np.array_equal(
            _optical_point_to_play_transformed(transform, optical), expected
        )


def _reference_camera_play_transform(camera_position, camera_rotation):
    position = np.asarray(camera_position, dtype=np.float64).reshape(3)
    camera_q = normalize(camera_rotation)
    qx, qy, qz, qw = _rotation_components(camera_q)
    return (
        float(position[0]),
        float(position[1]),
        float(position[2]),
        qx,
        qy,
        qz,
        qw,
        *_OPTICAL_TO_VIEW_ROTATION,
    )


def _reference_optical_point_to_play_transformed(transform, optical_point):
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


def _reference_camera_optical_to_play(
    camera_position, camera_rotation, optical_position, optical_rotation
):
    position = np.asarray(camera_position, dtype=np.float64).reshape(3)
    camera_q = normalize(camera_rotation)
    optical = np.asarray(optical_position, dtype=np.float64).reshape(3)
    qx, qy, qz, qw = _rotation_components(camera_q)
    vx, vy, vz = _rotate_normalized(
        *_OPTICAL_TO_VIEW_ROTATION,
        float(optical[0]),
        float(optical[1]),
        float(optical[2]),
    )
    vx, vy, vz = _rotate_normalized(qx, qy, qz, qw, vx, vy, vz)
    pose_position = np.array(
        [
            float(position[0]) + vx,
            float(position[1]) + vy,
            float(position[2]) + vz,
        ],
        dtype=np.float64,
    )
    qcx, qcy, qcz, qcw = _quaternion_components(camera_q)
    ox, oy, oz, ow = _quaternion_components(OPTICAL_TO_VIEW)
    rx, ry, rz, rw = _quaternion_components(optical_rotation)
    sx, sy, sz, sw = _multiply_components(
        qcx, qcy, qcz, qcw, ox, oy, oz, ow
    )
    tx, ty, tz, tw = _multiply_components(sx, sy, sz, sw, rx, ry, rz, rw)
    length = math.sqrt(tx * tx + ty * ty + tz * tz + tw * tw)
    if not math.isfinite(length) or length < 1e-12:
        pose_rotation = IDENTITY.copy()
    else:
        inv = 1.0 / length
        pose_rotation = np.array(
            [tx * inv, ty * inv, tz * inv, tw * inv], dtype=np.float64
        )
    return pose_position, pose_rotation


def _float_bits(value: float) -> bytes:
    return struct.pack("!d", value)


@pytest.mark.parametrize(
    "position",
    [
        np.array([0.2, 1.3, -2.1]),
        np.array([0.2, 1.3, -2.1], dtype=np.float32),
        [0.2, 1.3, -2.1],
        (0.2, 1.3, -2.1),
    ],
)
@pytest.mark.parametrize(
    "rotation",
    [
        normalize([0.1, -0.2, 0.3, 0.9]),
        np.array([0.1, -0.2, 0.3, 2.7], dtype=np.float32),
        [0.1, -0.2, 0.3, 0.9],
        np.zeros(4),
        np.full(4, float("nan")),
        np.eye(2),
    ],
)
def test_camera_transform_scalar_path_is_bit_exact(position, rotation):
    transform = _camera_play_transform(position, rotation)
    expected = _reference_camera_play_transform(position, rotation)
    assert tuple(_float_bits(value) for value in transform) == tuple(
        _float_bits(value) for value in expected
    )
    for optical in (
        np.array([1.2, -0.4, 3.1]),
        np.array([1.2, -0.4, 3.1], dtype=np.float32),
        [1.2, -0.4, 3.1],
        (0.2, 0.7, -1.5),
        np.array([float("nan"), 0.0, 1.0]),
    ):
        actual_point = _optical_point_to_play_transformed(transform, optical)
        expected_point = _reference_optical_point_to_play_transformed(
            transform, optical
        )
        assert actual_point.tobytes() == expected_point.tobytes()


@pytest.mark.parametrize(
    "position,optical_position",
    [
        (np.array([0.2, 1.3, -2.1]), np.array([0.1, 0.2, 2.0])),
        (
            np.array([0.2, 1.3, -2.1], dtype=np.float32),
            [0.1, 0.2, 2.0],
        ),
        ([0.2, 1.3, -2.1], (0.1, 0.2, 2.0)),
    ],
)
@pytest.mark.parametrize(
    "camera_rotation,optical_rotation",
    [
        (
            normalize([0.1, -0.2, 0.3, 0.9]),
            normalize([0.2, 0.1, -0.3, 0.8]),
        ),
        (
            np.array([0.1, -0.2, 0.3, 2.7], dtype=np.float32),
            [0.2, 0.1, -0.3, 0.8],
        ),
        (np.zeros(4), np.zeros(4)),
        (np.full(4, float("nan")), np.full(4, float("nan"))),
        (np.eye(2), np.eye(2)),
    ],
)
def test_camera_optical_to_play_scalar_path_is_bit_exact(
    position, optical_position, camera_rotation, optical_rotation
):
    position_out, rotation_out = camera_optical_to_play(
        position,
        camera_rotation,
        optical_position,
        optical_rotation,
    )
    expected_position, expected_rotation = _reference_camera_optical_to_play(
        position,
        camera_rotation,
        optical_position,
        optical_rotation,
    )
    assert position_out.tobytes() == expected_position.tobytes()
    assert rotation_out.tobytes() == expected_rotation.tobytes()
