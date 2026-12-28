"""Parity and fallback tests for the optional C hot-path extension."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openvrcardboard import boards, tracking_state
from openvrcardboard.boards import (
    BoardPoseEstimator,
    _corner_rms,
    _projected_points,
    board_measurement_covariance,
    board_object_pose,
    board_optical_rotation,
    default_boards,
)
from openvrcardboard.mathutil import (
    OPTICAL_TO_VIEW,
    from_rotvec,
    multiply,
    normalize,
    to_matrix,
)
from openvrcardboard.tracking_state import (
    _covariance_sigmas,
    _ErrorStateEkf,
    _safe_sigma,
)


@pytest.fixture
def native():
    module = getattr(boards, "_native", None)
    if module is None:
        pytest.skip("optional native extension is not built")
    return module


def _ekf_sequence(module, *, noise_gain: float = 1.0) -> tuple[list[tuple], list[tuple]]:
    saved = tracking_state._native
    tracking_state._native = module
    try:
        ekf = _ErrorStateEkf(noise_gain=noise_gain)
        ekf.reset(np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.0, 1.0]), 10.0)
        ekf.velocity = np.array([0.05, -0.02, 0.01])
        ekf.angular_velocity = np.array([0.02, 0.01, -0.03])
        rng = np.random.default_rng(123)
        records = []
        for index in range(80):
            stamp = 10.0 + (index + 1) * 0.01
            if index in (25, 26):
                position = np.array([5.0, 2.0, -3.0])
                rotation = np.array([0.0, 0.0, 0.0, 1.0])
            else:
                position = (
                    np.array([0.1, 0.2, 0.3])
                    + np.array([0.05 * (index + 1) * 0.01, 0.0, 0.0])
                    + rng.normal(0.0, 0.001, 3)
                )
                angle = 0.01 * math.sin(index * 0.2)
                rotation = np.array([0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)])
            diagnostics = ekf.update(
                position,
                rotation,
                np.eye(3) * 1e-4,
                np.eye(3) * 1e-4,
                0.9,
                stamp,
            )
            records.append(
                (
                    diagnostics,
                    ekf.position.copy(),
                    ekf.rotation.copy(),
                    ekf.velocity.copy(),
                    ekf.angular_velocity.copy(),
                    ekf.linear_acceleration.copy(),
                    ekf.angular_acceleration.copy(),
                    ekf.covariance.copy(),
                    ekf.update_count,
                    ekf.rejected_count,
                    ekf.nis_gate_rejections,
                    list(ekf.nis_history),
                )
            )
        predictions = [
            ekf.predict_to(10.0 + 81 * 0.01),
            ekf.predict_to(12.0),
        ]
        return records, predictions
    finally:
        tracking_state._native = saved


def _compare_array(left: np.ndarray, right: np.ndarray, message: str = "") -> None:
    np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-9, err_msg=message)


def test_python_fallback_works_without_native_extension(monkeypatch):
    monkeypatch.setattr(tracking_state, "_native", None)
    ekf = _ErrorStateEkf()
    ekf.reset(np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.0, 1.0]), 10.0)
    result = ekf.update(
        np.array([0.11, 0.2, 0.3]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.eye(3) * 1e-4,
        np.eye(3) * 1e-4,
        0.9,
        10.01,
    )
    assert result is not None and result["accepted"]
    assert np.isfinite(ekf.position).all()
    predicted, horizon = ekf.predict_to(10.05)
    assert horizon > 0.0
    assert np.isfinite(predicted["position"]).all()
    assert math.isfinite(ekf.position_sigma)
    assert math.isfinite(ekf.orientation_sigma)

    monkeypatch.setattr(boards, "_native", None)
    projected = np.array([[1.0, 2.0], [3.0, 4.0]])
    observed = np.array([[1.5, 2.0], [3.0, 4.0]])
    assert _corner_rms(projected, observed) == pytest.approx(0.25)


def test_board_fallback_works_without_native_extension(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(boards, "_native", None)
    points = np.array(
        [[-0.04, 0.04, 0.0], [0.04, 0.04, 0.0], [0.04, -0.04, 0.0], [-0.04, -0.04, 0.0]]
    )
    rvec = np.array([0.1, 0.2, 0.3])
    tvec = np.array([0.02, -0.01, 1.5])
    matrix = np.array([[900.0, 0.0, 640.0], [0.0, 905.0, 360.0], [0.0, 0.0, 1.0]])
    distortion = np.array([-0.05, 0.01, 0.001, -0.002, 0.0])
    actual = _projected_points(cv2, points, rvec, tvec, matrix, distortion)
    expected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    np.testing.assert_allclose(actual, expected.reshape(-1, 2), rtol=0.0, atol=1e-9)


def test_native_rejects_unsupported_buffers(native):
    rvec = np.zeros(3, dtype=np.float64)
    tvec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    matrix = np.eye(3, dtype=np.float64)
    output = np.empty((4, 2), dtype=np.float64)
    wrong_dtype = np.zeros((4, 3), dtype=np.float32)
    assert native.project_points(wrong_dtype, rvec, tvec, matrix, None, output) is NotImplemented
    noncontiguous = np.zeros((4, 6), dtype=np.float64)[:, ::2]
    assert native.project_points(noncontiguous, rvec, tvec, matrix, None, output) is NotImplemented
    points = np.zeros((4, 3), dtype=np.float64)
    assert native.project_points(points, rvec, tvec, matrix, np.zeros(3), output) is NotImplemented


def test_native_sigma_helpers_match_reference(native, monkeypatch):
    rng = np.random.default_rng(17)
    for scale in (1.0, 1e-6, 1e3):
        for _ in range(8):
            matrix = (rng.normal(size=(3, 3)) @ rng.normal(size=(3, 3)).T) * scale
            matrix = 0.5 * (matrix + matrix.T)
            if _ % 2:
                matrix = matrix - np.eye(3) * (scale * 0.5)
            with monkeypatch.context() as patch:
                patch.setattr(tracking_state, "_native", None)
                expected = _safe_sigma(matrix)
            actual = float(native.safe_sigma3(matrix))
            assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)

    nonfinite = np.array([[math.nan, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert native.safe_sigma3(nonfinite) is NotImplemented

    covariance = rng.normal(size=(12, 12))
    covariance = covariance @ covariance.T + np.eye(12) * 0.25
    with monkeypatch.context() as patch:
        patch.setattr(tracking_state, "_native", None)
        expected = _covariance_sigmas(covariance)
    actual = native.ekf_sigmas(covariance)
    assert actual[0] == pytest.approx(expected[0], rel=1e-9, abs=1e-12)
    assert actual[1] == pytest.approx(expected[1], rel=1e-9, abs=1e-12)


def test_native_ekf_update_and_prediction_match_reference(native, monkeypatch):
    native_records, native_predictions = _ekf_sequence(native)
    saved = tracking_state._native
    tracking_state._native = None
    try:
        python_records, python_predictions = _ekf_sequence(None)
    finally:
        tracking_state._native = saved
    assert any(record[0] is None for record in native_records)
    assert sum(1 for record in native_records if record[0] is not None) > 70
    for index, (left, right) in enumerate(zip(native_records, python_records)):
        left_diag, right_diag = left[0], right[0]
        if left_diag is None or right_diag is None:
            assert left_diag is None and right_diag is None, f"diagnostics presence at {index}"
        else:
            for key in ("accepted", "nis", "correction", "angle"):
                assert left_diag[key] == pytest.approx(right_diag[key], rel=1e-9, abs=1e-9), (
                    index,
                    key,
                )
        for offset, label in enumerate(
            ("position", "rotation", "velocity", "angular_velocity",
             "linear_acceleration", "angular_acceleration", "covariance"),
            start=1,
        ):
            _compare_array(left[offset], right[offset], f"{label}[{index}]")
        assert left[8:11] == right[8:11], f"counters at {index}"
        assert left[11] == pytest.approx(right[11], rel=1e-9, abs=1e-9)

    for (left_state, left_horizon), (right_state, right_horizon) in zip(
        native_predictions, python_predictions
    ):
        assert left_horizon == pytest.approx(right_horizon, rel=0.0, abs=1e-12)
        for key in ("position", "velocity", "rotation", "covariance"):
            _compare_array(left_state[key], right_state[key], f"prediction {key}")


def test_native_adaptive_noise_gain_matches_python(native):
    native_records, native_predictions = _ekf_sequence(native, noise_gain=5.0)
    saved = tracking_state._native
    tracking_state._native = None
    try:
        python_records, python_predictions = _ekf_sequence(None, noise_gain=5.0)
    finally:
        tracking_state._native = saved
    assert native_records[-1][8:11] == python_records[-1][8:11]
    for left, right in zip(native_records, python_records):
        if left[0] is None or right[0] is None:
            assert left[0] is None and right[0] is None
        else:
            assert left[0]["nis"] == pytest.approx(right[0]["nis"], rel=1e-9, abs=1e-9)
        for offset, label in enumerate(
            ("position", "rotation", "velocity", "angular_velocity",
             "linear_acceleration", "angular_acceleration", "covariance"),
            start=1,
        ):
            _compare_array(left[offset], right[offset], label)
    for (left_state, left_horizon), (right_state, right_horizon) in zip(
        native_predictions, python_predictions
    ):
        assert left_horizon == pytest.approx(right_horizon, rel=0.0, abs=1e-12)
        for key in ("position", "velocity", "rotation", "covariance"):
            _compare_array(left_state[key], right_state[key], key)


def test_native_covariance_stabilization_matches_reference(native):
    rng = np.random.default_rng(3)
    rotation, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    eigenvalues = np.linspace(-1.2, 10.0, 12)
    covariance = (rotation * eigenvalues) @ rotation.T
    covariance = 0.5 * (covariance + covariance.T)

    def propagate(module):
        saved = tracking_state._native
        tracking_state._native = module
        try:
            ekf = _ErrorStateEkf()
            ekf.reset(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0)
            ekf.covariance = covariance.copy()
            state = ekf._nominal_state()
            ekf._propagate(state, 0.01, 0.1, stabilize=True)
            return state["covariance"]
        finally:
            tracking_state._native = saved

    _compare_array(propagate(native), propagate(None))


def test_native_engine_rejects_bad_configure_without_partial_update(native):
    def make_engine(lin_noise: float):
        engine = native.EkfEngine()
        assert engine.configure(
            lin_noise, 2.0, True, 0.2, 0.02, 0.10, 0.12, 30.0, 200.0
        ) is True
        engine.bind(
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(12, dtype=np.float64),
        )
        return engine

    baseline = make_engine(1.0)
    engine = make_engine(1.0)
    # The failure on the second scalar must not apply the first one.
    assert engine.configure(
        99.0, object(), True, 0.2, 0.02, 0.10, 0.12, 30.0, 200.0
    ) is NotImplemented

    def predict(target):
        outputs = [np.empty(3), np.empty(3), np.empty(4), np.empty((12, 12))]
        assert target.predict(0.01, *outputs) is True
        return outputs

    expected = predict(baseline)
    actual = predict(engine)
    for left, right in zip(actual, expected):
        _compare_array(left, right)


@pytest.mark.parametrize(
    "distortion",
    [
        None,
        np.zeros(4, dtype=np.float64),
        np.array([-0.05, 0.01, 0.001, -0.002, 0.0]),
        np.array([-0.05, 0.01, 0.001, -0.002, 0.0, 0.001, 0.002, -0.001]),
    ],
    ids=("none", "4", "5", "8"),
)
def test_native_projection_matches_opencv(native, monkeypatch, distortion):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(5)
    points = rng.normal(0.0, 0.08, (20, 3))
    rvec = np.array([0.1, 0.2, 0.3])
    tvec = np.array([0.05, -0.02, 1.5])
    matrix = np.array([[900.0, 0.0, 640.0], [0.0, 905.0, 360.0], [0.0, 0.0, 1.0]])
    actual = _projected_points(cv2, points, rvec, tvec, matrix, distortion)
    native_expected = np.empty_like(actual)
    assert (
        native.project_points(points, rvec, tvec, matrix, distortion, native_expected)
        is True
    )
    _compare_array(actual, native_expected)
    with monkeypatch.context() as patch:
        patch.setattr(boards, "_native", None)
        expected = _projected_points(cv2, points, rvec, tvec, matrix, distortion)
    _compare_array(actual, expected)


def test_native_projection_ignores_skew_like_opencv(native):
    cv2 = pytest.importorskip("cv2")
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rvec = np.array([0.2, 0.3, -0.1])
    tvec = np.array([0.1, -0.2, 2.0])
    matrix = np.array(
        [[900.0, 12.0, 640.0], [3.0, 910.0, 360.0], [0.001, -0.002, 1.0]]
    )
    distortion = np.array([-0.05, 0.01, 0.001, -0.002, 0.0, 0.01, -0.02, 0.03])
    actual = np.empty((4, 2), dtype=np.float64)
    assert native.project_points(points, rvec, tvec, matrix, distortion, actual) is True
    expected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    _compare_array(actual, expected.reshape(-1, 2))


def test_native_rms_and_diagnostics_match_reference(native, monkeypatch):
    rng = np.random.default_rng(11)
    projected = rng.normal(size=(4, 4, 2))
    observed = projected + rng.normal(0.0, 0.3, size=projected.shape)
    difference = projected - observed
    expected_rms = math.sqrt(float(np.sum(difference * difference)) / difference.size)
    assert native.rms_difference(projected, observed) == pytest.approx(expected_rms)
    per_values, error = native.diagnostics_from_projection(projected, observed, 4)
    estimator = BoardPoseEstimator()
    with monkeypatch.context() as patch:
        patch.setattr(boards, "_native", None)
        _, expected_error, expected_per, _ = (
            estimator._projection_diagnostics_from_projection(projected, observed, (0, 1, 2, 3))
        )
    assert error == pytest.approx(expected_error)
    for index in range(4):
        assert per_values[index] == pytest.approx(expected_per[index])


@pytest.mark.parametrize("with_prior", [False, True])
def test_native_candidate_scoring_matches_reference(native, monkeypatch, with_prior):
    cv2 = pytest.importorskip("cv2")
    board = default_boards()["hmd"]
    estimator = BoardPoseEstimator(max_reprojection_error=4.0)
    matrix = np.array([[900.0, 0.0, 640.0], [0.0, 905.0, 360.0], [0.0, 0.0, 1.0]])
    distortion = np.array([-0.04, 0.01, 0.0, 0.0, 0.0])
    marker_ids = board.marker_ids
    object_points = board.object_points_for(marker_ids)
    rvec = np.array([0.1, 0.2, 0.3])
    tvec = np.array([0.05, -0.02, 1.5])
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    image_points = projected.reshape(-1, 2)
    # Corrupt one peripheral marker so both the outlier and clean branches are
    # exercised across the parameterized cases.
    image_points[16:20] += np.array([20.0, -15.0])
    corners = {
        marker_id: image_points[index * 4 : (index + 1) * 4].copy()
        for index, marker_id in enumerate(marker_ids)
    }
    solutions = [
        (rvec.copy(), tvec.copy()),
        (rvec + np.array([0.05, 0.0, 0.0]), tvec.copy()),
        (rvec + np.array([0.0, 0.08, 0.0]), tvec + np.array([0.0, 0.0, 0.1])),
    ]
    previous = from_rotvec(rvec + np.array([0.01, 0.0, 0.0])) if with_prior else None

    def choose():
        sink = []
        result = estimator._choose_solution(
            cv2,
            copy.deepcopy(solutions),
            object_points,
            image_points,
            matrix,
            distortion,
            board,
            corners,
            previous,
            1.0,
            1.01,
            marker_ids=marker_ids,
            diagnostics_sink=sink,
        )
        return result, sink

    native_result, native_sink = choose()
    saved = boards._native
    boards._native = None
    try:
        python_result, python_sink = choose()
    finally:
        boards._native = saved
    assert native_result is not None and python_result is not None
    _compare_array(native_result[0], python_result[0])
    _compare_array(native_result[1], python_result[1])
    assert len(native_sink) == len(python_sink)
    if native_sink:
        assert native_sink[0][1] == pytest.approx(python_sink[0][1], rel=1e-9, abs=1e-9)

def test_native_board_transforms_match_python(native, monkeypatch):
    rng = np.random.default_rng(31)
    board = default_boards()["hmd"]
    optical_position = rng.uniform(-0.2, 0.2, 3)
    optical_rotation = normalize(rng.normal(size=4))
    camera_position = rng.uniform(-0.1, 0.1, 3)
    camera_rotation = normalize(rng.normal(size=4))
    q_camera = normalize(multiply(camera_rotation, OPTICAL_TO_VIEW))

    native_pose = board_object_pose(
        board,
        optical_position,
        optical_rotation,
        camera_position,
        camera_rotation,
        OPTICAL_TO_VIEW,
        q_camera=q_camera,
    )
    native_optical = board_optical_rotation(
        board,
        native_pose[1],
        camera_rotation,
        OPTICAL_TO_VIEW,
        q_camera=q_camera,
    )
    saved = boards._native
    boards._native = None
    try:
        python_pose = board_object_pose(
            board,
            optical_position,
            optical_rotation,
            camera_position,
            camera_rotation,
            OPTICAL_TO_VIEW,
            q_camera=q_camera,
        )
        python_optical = board_optical_rotation(
            board,
            python_pose[1],
            camera_rotation,
            OPTICAL_TO_VIEW,
            q_camera=q_camera,
        )
    finally:
        boards._native = saved
    _compare_array(native_pose[0], python_pose[0])
    _compare_array(native_pose[1], python_pose[1])
    _compare_array(native_optical, python_optical)


@pytest.mark.parametrize("marker_count", [1, 2, 5])
def test_native_measurement_covariance_matches_python(native, monkeypatch, marker_count):
    rng = np.random.default_rng(32)
    board = default_boards()["hmd"]
    model = SimpleNamespace(fx=920.0, fy=918.0, width=1280, height=720)
    estimate = SimpleNamespace(
        distance=float(rng.uniform(0.4, 2.5)),
        image_sigma_px=float(rng.uniform(0.2, 1.4)),
        marker_count=marker_count,
        incidence_rad=float(rng.uniform(0.0, 1.1)),
    )
    rotation = to_matrix(normalize(rng.normal(size=4)))
    native_result = board_measurement_covariance(
        estimate,
        model,
        board,
        np.zeros(4),
        OPTICAL_TO_VIEW,
        camera_rotation_matrix=rotation,
    )
    saved = boards._native
    boards._native = None
    try:
        python_result = board_measurement_covariance(
            estimate,
            model,
            board,
            np.zeros(4),
            OPTICAL_TO_VIEW,
            camera_rotation_matrix=rotation,
        )
    finally:
        boards._native = saved
    for actual, expected in zip(native_result, python_result):
        _compare_array(actual, expected)


def test_native_points_summary_matches_opencv(native):
    pytest.importorskip("cv2")
    rng = np.random.default_rng(33)
    model = SimpleNamespace(width=1920, height=1080)
    for count in (0, 4, 20, 40):
        points = (
            np.empty((0, 2), dtype=np.float64)
            if count == 0
            else rng.normal(0.0, 180.0, (count, 2)) + np.array([960.0, 540.0])
        )
        summary = np.empty(2, dtype=np.float64)
        assert native.points_summary(points, summary) is True
        assert summary[0] == pytest.approx(
            BoardPoseEstimator._span_px(points), rel=1e-12, abs=1e-12
        )
        expected_area = (
            BoardPoseEstimator._area_fraction(points, model) * model.width * model.height
        )
        assert summary[1] == pytest.approx(expected_area, rel=1e-12, abs=1e-9)
    # Collinear points have zero hull area but still report a positive span.
    points = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]], dtype=np.float64)
    summary = np.empty(2, dtype=np.float64)
    assert native.points_summary(points, summary) is True
    assert summary[0] == pytest.approx(10.0)
    assert summary[1] == 0.0
    assert (
        native.points_summary(points.astype(np.float32), summary)
        is NotImplemented
    )


def test_native_board_helpers_reject_unsupported_inputs(native):
    board = default_boards()["hmd"]
    output4 = np.empty(4, dtype=np.float64)
    output3 = np.empty(3, dtype=np.float64)
    rotation = normalize(np.array([0.1, 0.2, 0.3, 0.9]))
    q_camera = normalize(np.array([-0.05, 0.08, -0.04, 0.99]))
    assert (
        native.board_optical_rotation(
            board.object_quaternion.astype(np.float32),
            rotation,
            q_camera,
            output4,
        )
        is NotImplemented
    )
    assert (
        native.board_pose_transform(
            board.object_quaternion,
            board.object_rotation_inverse,
            board.object_offset,
            np.zeros(3, dtype=np.float32),
            rotation,
            np.zeros(3),
            q_camera,
            output3,
            output4,
        )
        is NotImplemented
    )
    assert (
        native.board_pose_transform(
            board.object_quaternion,
            board.object_rotation_inverse,
            board.object_offset,
            np.zeros(3),
            rotation,
            np.zeros(3),
            q_camera,
            np.empty(2),
            output4,
        )
        is NotImplemented
    )

    covariance = np.eye(3)
    position_out = np.empty((3, 3), dtype=np.float64)
    orientation_out = np.empty((3, 3), dtype=np.float64)
    assert (
        native.measurement_covariance(
            1.0,
            float("nan"),
            2,
            0.2,
            900.0,
            900.0,
            0.1,
            covariance,
            0.5,
            position_out,
            orientation_out,
        )
        is NotImplemented
    )
    assert (
        native.measurement_covariance(
            1.0,
            0.5,
            2,
            0.2,
            900.0,
            900.0,
            0.1,
            covariance.T[::-1],
            0.5,
            position_out,
            orientation_out,
        )
        is NotImplemented
    )


def test_native_points_summary_rejects_unsupported_inputs(native):
    summary = np.empty(2, dtype=np.float64)
    assert (
        native.points_summary(np.zeros((3, 3), dtype=np.float64), summary)
        is NotImplemented
    )
    assert (
        native.points_summary(np.zeros((4, 3), dtype=np.float64), summary)
        is NotImplemented
    )
    assert (
        native.points_summary(np.zeros((2, 2, 2), dtype=np.float64), summary)
        is NotImplemented
    )
    assert (
        native.points_summary(
            np.array([[0.0, 0.0], [float("nan"), 1.0], [2.0, 2.0]]), summary
        )
        is NotImplemented
    )
    assert (
        native.points_summary(np.zeros((4, 2), dtype=np.float64), np.empty(1))
        is NotImplemented
    )
