import numpy as np
import pytest

from openvrcardboard.boards import (
    BOARD_HEIGHT_M,
    BOARD_WIDTH_M,
    CENTRAL_MARKER_M,
    PERIPHERAL_MARKER_M,
    PERIPHERAL_X_M,
    PERIPHERAL_Y_M,
    BoardPoseEstimator,
    BoardSpec,
    MarkerSpec,
    board_axis_points,
    board_from_config,
    board_measurement_covariance,
    board_object_pose,
    boards_from_config,
    default_boards,
)
from openvrcardboard.config import AppConfig
from openvrcardboard.mathutil import (
    OPTICAL_TO_VIEW,
    conjugate,
    from_rotvec,
    multiply,
    to_rotvec,
)
from openvrcardboard.synthetic import SyntheticScene

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV aruco module is required for board tests", allow_module_level=True)


def make_scene():
    boards = default_boards()
    return SyntheticScene(1280, 720, boards=boards), boards


def exact_corners(scene, board, object_position, object_rotation):
    return {
        marker.marker_id: scene._project_board_points(
            board, object_position, object_rotation, marker.object_points()
        )
        for marker in board.markers
    }


def test_default_boards_use_the_configured_geometry():
    boards = boards_from_config(AppConfig().tracking)
    board = boards["hmd"]
    assert board.marker_ids == (0, 1, 2, 3, 4)
    assert board.width_m == pytest.approx(BOARD_WIDTH_M)
    assert board.height_m == pytest.approx(BOARD_HEIGHT_M)
    assert board.central.size_m == pytest.approx(CENTRAL_MARKER_M)
    assert board.marker(1).size_m == pytest.approx(PERIPHERAL_MARKER_M)
    assert (board.marker(1).center_x_m, board.marker(1).center_y_m) == pytest.approx(
        (-PERIPHERAL_X_M, PERIPHERAL_Y_M)
    )
    assert boards["left"].marker_ids == (5, 6, 7, 8, 9)
    assert boards["right"].marker_ids == (10, 11, 12, 13, 14)


def test_board_pnp_recovers_an_exact_synthetic_pose():
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    estimate = BoardPoseEstimator(max_reprojection_error=2.0).estimate(
        board, corners, scene.model
    )
    assert estimate is not None
    assert estimate.marker_count == 5
    assert estimate.outlier_ids == ()
    assert estimate.reprojection_error < 1e-3
    solved_position, solved_rotation = board_object_pose(
        board,
        estimate.tvec,
        estimate.rotation,
        scene.camera_position,
        scene.camera_rotation,
        OPTICAL_TO_VIEW,
    )
    assert np.linalg.norm(solved_position - position) < 1e-5
    error = np.degrees(
        np.linalg.norm(to_rotvec(multiply(solved_rotation, conjugate(rotation))))
    )
    assert error < 1e-3


def test_board_pnp_rejects_one_corrupted_marker():
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    corrupted = dict(corners)
    corrupted[3] = corrupted[3] + np.array([35.0, -25.0], dtype=np.float64)
    estimate = BoardPoseEstimator(max_reprojection_error=3.0).estimate(
        board, corrupted, scene.model
    )
    assert estimate is not None
    assert 3 in estimate.outlier_ids
    assert estimate.marker_count == 4
    assert estimate.reprojection_error < 1.0
    solved_position, _ = board_object_pose(
        board,
        estimate.tvec,
        estimate.rotation,
        scene.camera_position,
        scene.camera_rotation,
        OPTICAL_TO_VIEW,
    )
    assert np.linalg.norm(solved_position - position) < 0.01


def test_branch_refinement_uses_every_inlier_marker(monkeypatch):
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    estimator = BoardPoseEstimator(max_reprojection_error=2.0)
    calls = []
    original = estimator._refine

    def recording_refine(cv2, object_points, image_points, *args, **kwargs):
        calls.append(len(object_points))
        return original(cv2, object_points, image_points, *args, **kwargs)

    monkeypatch.setattr(estimator, "_refine", recording_refine)
    estimate = estimator.estimate(board, corners, scene.model)
    assert estimate is not None
    # Branch-selection refinement uses every marker that passed the
    # per-marker threshold, not just the 60% scoring subset: all 5 markers /
    # 20 corners.
    assert calls
    assert calls[-1] == 20
    assert estimate.marker_count == 5


def test_board_pnp_skips_malformed_corners_and_clock_values():
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    malformed = dict(corners)
    malformed[3] = np.zeros((4, 3), dtype=np.float64)
    malformed[4] = [[0.0, 0.0]]
    estimator = BoardPoseEstimator(max_reprojection_error=2.0)
    estimate = estimator.estimate(
        board,
        malformed,
        scene.model,
        previous_rotation=np.array([0.0, 0.0, 0.0, 1.0]),
        previous_time="bad",  # type: ignore[arg-type]
        now="bad",  # type: ignore[arg-type]
    )
    assert estimate is not None
    assert estimate.marker_count == 3
    solved_position, _ = board_object_pose(
        board,
        estimate.tvec,
        estimate.rotation,
        scene.camera_position,
        scene.camera_rotation,
        OPTICAL_TO_VIEW,
    )
    assert np.linalg.norm(solved_position - position) < 0.02


def test_board_pnp_solves_from_the_central_marker_alone():
    scene, boards = make_scene()
    board = boards["left"]
    position, rotation = scene.object_poses(0.5)["left"]
    corners = exact_corners(scene, board, position, rotation)
    estimate = BoardPoseEstimator(max_reprojection_error=2.0).estimate(
        board, {board.primary_id: corners[board.primary_id]}, scene.model
    )
    assert estimate is not None
    assert estimate.marker_count == 1
    solved_position, _ = board_object_pose(
        board,
        estimate.tvec,
        estimate.rotation,
        scene.camera_position,
        scene.camera_rotation,
        OPTICAL_TO_VIEW,
    )
    # A single square has a planar ambiguity, but the chosen solution must be
    # geometrically consistent with the observed square.
    assert np.linalg.norm(solved_position - position) < 0.03


def test_usable_prior_refines_only_the_continuity_branch(monkeypatch):
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    marker_ids = board.marker_ids
    object_points = board.object_points_for(marker_ids)
    image_points = np.concatenate(
        [corners[marker_id] for marker_id in marker_ids], axis=0
    )
    estimator = BoardPoseEstimator(max_reprojection_error=2.0)
    solutions = estimator._solve(
        cv2,
        object_points,
        image_points,
        scene.model.matrix,
        scene.model.distortion,
        len(marker_ids),
    )
    assert len(solutions) >= 2
    refine_calls = []
    original = estimator._refine

    def recording_refine(*args, **kwargs):
        refine_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(estimator, "_refine", recording_refine)
    chosen_branches = []
    for source_index in (0, 1):
        refine_calls.clear()
        prior = from_rotvec(solutions[source_index][0])
        sink = []
        result = estimator._choose_solution(
            cv2,
            [tuple(part.copy() for part in item) for item in solutions],
            object_points,
            image_points,
            scene.model.matrix,
            scene.model.distortion,
            board,
            corners,
            prior,
            1.0,
            1.01,
            marker_ids=marker_ids,
            diagnostics_sink=sink,
        )
        assert result is not None
        assert refine_calls == [1]
        chosen = from_rotvec(result[0])
        best_source = max(
            range(len(solutions)),
            key=lambda index: abs(
                float(np.dot(chosen, from_rotvec(solutions[index][0])))
            ),
        )
        chosen_branches.append(best_source)
        assert len(sink) == 1
        _, _, per_marker, _ = sink[0]
        assert tuple(per_marker) == marker_ids
        assert all(isinstance(value, float) for value in per_marker.values())
    assert chosen_branches == [0, 1]


def test_board_covariance_is_positive_definite_and_range_aware():
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    estimator = BoardPoseEstimator(max_reprojection_error=2.0)
    near = estimator.estimate(board, corners, scene.model)
    assert near is not None
    far = near.copy()
    far.tvec = far.tvec * 2.0
    far.distance = float(np.linalg.norm(far.tvec))
    near_position, near_orientation = board_measurement_covariance(
        near, scene.model, board, scene.camera_rotation, OPTICAL_TO_VIEW
    )
    far_position, far_orientation = board_measurement_covariance(
        far, scene.model, board, scene.camera_rotation, OPTICAL_TO_VIEW
    )
    for covariance in (near_position, near_orientation, far_position, far_orientation):
        assert np.allclose(covariance, covariance.T)
        assert np.all(np.linalg.eigvalsh(covariance) > 0.0)
    # Depth uncertainty grows faster than lateral uncertainty, so the largest
    # eigenvalue must grow by more than the 2x range change.
    assert np.linalg.eigvalsh(far_position)[-1] > 2.5 * np.linalg.eigvalsh(near_position)[-1]


def test_board_marker_caches_handle_order_duplicates_and_iterables():
    board = default_boards()["hmd"]
    ordered = tuple(board.marker_ids)
    reference_points = board.object_points_for(ordered)
    reference_span = board.observed_span_for(ordered)
    for marker_ids in (
        tuple(reversed(ordered)),
        (marker_id for marker_id in reversed(ordered)),
        [np.int64(marker_id) for marker_id in reversed(ordered)],
    ):
        assert np.array_equal(board.object_points_for(marker_ids), reference_points)
    assert (
        board.observed_span_for(
            (marker_id for marker_id in reversed(ordered))
        )
        == reference_span
    )

    # Unsorted duplicate marker IDs retain the historical sorted expansion.
    duplicate_ids = (ordered[4], ordered[1], ordered[4], ordered[0])
    expected_points = np.concatenate(
        [
            board.marker(marker_id).object_points()
            for marker_id in sorted(duplicate_ids)
        ],
        axis=0,
    )
    duplicate_points = board.object_points_for(duplicate_ids)
    assert np.array_equal(duplicate_points, expected_points)
    expected_span = max(
        1e-4,
        float(
            np.hypot(
                expected_points[:, 0].max() - expected_points[:, 0].min(),
                expected_points[:, 1].max() - expected_points[:, 1].min(),
            )
        ),
    )
    assert board.observed_span_for(duplicate_ids) == pytest.approx(expected_span)
    with pytest.raises(TypeError):
        board.object_points_for((ordered[0], []))
    with pytest.raises(TypeError):
        board.observed_span_for((ordered[0], []))


def test_validated_estimator_matches_public_estimate_and_public_copies_corners():
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    reverse = {
        marker_id: np.asarray(corners[marker_id], dtype=np.float64)
        for marker_id in reversed(board.marker_ids)
    }
    originals = {marker_id: value.copy() for marker_id, value in reverse.items()}
    estimator = BoardPoseEstimator(max_reprojection_error=2.0)
    public = estimator.estimate(board, reverse, scene.model)
    validated = estimator._estimate_validated(board, reverse, scene.model)
    assert public is not None and validated is not None
    for field in ("rvec", "tvec", "rotation"):
        assert np.array_equal(getattr(public, field), getattr(validated, field))
    assert public.marker_ids == validated.marker_ids == tuple(sorted(board.marker_ids))
    assert public.outlier_ids == validated.outlier_ids == ()
    assert list(public.corners) == list(validated.corners) == sorted(board.marker_ids)
    for marker_id in board.marker_ids:
        assert np.array_equal(public.corners[marker_id], validated.corners[marker_id])
        assert not np.shares_memory(public.corners[marker_id], reverse[marker_id])
        assert not np.shares_memory(public.corners[marker_id], validated.corners[marker_id])
        assert np.array_equal(reverse[marker_id], originals[marker_id])


def test_board_estimate_rejects_non_finite_corners():
    scene, boards = make_scene()
    board = boards["hmd"]
    position, rotation = scene.object_poses(0.0)["hmd"]
    corners = exact_corners(scene, board, position, rotation)
    corrupt = dict(corners)
    corrupt[1] = np.full((4, 2), np.nan, dtype=np.float64)
    corrupt[2] = np.full((4, 2), np.inf, dtype=np.float64)
    estimate = BoardPoseEstimator(max_reprojection_error=2.0).estimate(
        board, corrupt, scene.model
    )
    assert estimate is not None
    assert estimate.marker_ids == (0, 3, 4)
    assert estimate.marker_count == 3
    assert estimate.outlier_ids == ()


def test_board_from_config_uses_every_custom_field():
    config = AppConfig().tracking
    board = board_from_config("custom", 20, config.boards.left)
    assert board.primary_id == 20
    assert board.marker_ids == (20, 21, 22, 23, 24)
    assert board.object_position == pytest.approx(tuple(config.boards.left.object_position))
    assert board.object_rotation == pytest.approx(tuple(config.boards.left.object_rotation))


def test_board_axis_origin_is_the_middle_marker_centre():
    board = BoardSpec(
        "custom",
        (
            MarkerSpec(30, 0.08, 0.015, -0.020, "central"),
            MarkerSpec(31, 0.04, -0.070, 0.026),
        ),
    )
    points = board_axis_points(board, length_m=0.03)
    assert points[0] == pytest.approx([0.015, -0.020, 0.0])
    assert points[1] == pytest.approx([0.045, -0.020, 0.0])
    assert points[2] == pytest.approx([0.015, 0.010, 0.0])
    assert points[3] == pytest.approx([0.015, -0.020, 0.030])
    # The default board keeps its middle marker at the board origin.
    assert board_axis_points(default_boards()["hmd"])[0] == pytest.approx(
        [0.0, 0.0, 0.0]
    )
