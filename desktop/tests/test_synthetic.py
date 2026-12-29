import math
import time

import numpy as np
import pytest

from openvrcardboard.boards import boards_from_config
from openvrcardboard.calibration import CameraModel, camera_model_for_config
from openvrcardboard.config import AppConfig, CameraConfig
from openvrcardboard.markers import BoardTracker
from openvrcardboard.mathutil import OPTICAL_TO_VIEW, angle_between, rotate

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV aruco module is required for synthetic scene tests", allow_module_level=True)

from openvrcardboard.synthetic import (  # noqa: E402
    SYNTHETIC_BOARD_NAMES,
    SYNTHETIC_HORIZONTAL_FOV_DEG,
    SYNTHETIC_LOOP_S,
    SyntheticClip,
    SyntheticScene,
)


def make_scene():
    boards = boards_from_config(AppConfig().tracking)
    return SyntheticScene(1280, 720, boards=boards), boards


def make_tracker(scene, config=None):
    config = config or AppConfig()
    return BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=scene.boards,
        dictionary=config.camera.dictionary,
        max_reprojection_error=8.0,
    )


@pytest.fixture(scope="module")
def scene():
    return make_scene()[0]


def test_synthetic_scene_renders_moving_board_frame(scene):
    first = scene.render(0.0)
    later = scene.render(1.6)
    assert first.shape == (720, 1280, 3)
    assert first.dtype == np.uint8
    difference = np.abs(first.astype(np.int16) - later.astype(np.int16)).mean()
    assert difference > 1.0
    assert int((first.max(axis=2) > 200).sum()) > 1000


def test_synthetic_scene_exposes_every_marker_pose(scene):
    poses = scene.marker_poses(0.0)
    assert set(poses) == set(range(15))
    # Every marker on a rigid board shares the board orientation.
    for name in SYNTHETIC_BOARD_NAMES:
        board = scene.boards[name]
        for marker in board.markers:
            position, rotation = poses[marker.marker_id]
            assert np.all(np.isfinite(position))
            assert np.linalg.norm(rotation) == pytest.approx(1.0)


def test_tracker_rejects_markers_below_minimum_pixel_size(scene):
    tracker = make_tracker(scene)
    tracker.min_marker_side_px = 50.0
    assert tracker.detect(scene.render(0.0), timestamp=0.0) == {}
    # The default threshold keeps real printed markers at this test range
    # (peripheral markers are ~13-15 px at 2.6 m).
    default = make_tracker(scene)
    detections = default.detect(scene.render(0.0), timestamp=0.0)
    assert set(detections) == {0, 5, 10}


def test_synthetic_boards_decode_into_six_dof_poses(scene):
    tracker = make_tracker(scene)
    base = time.monotonic()
    samples = []
    for index in range(0, 121):
        elapsed = index / 30.0
        detections = tracker.detect(scene.render(elapsed), timestamp=base + elapsed)
        if index in (0, 60, 120):
            samples.append((elapsed, detections))
    for elapsed, detections in samples:
        assert set(detections) == {0, 5, 10}
        assert all(item.valid for item in detections.values())
        assert all(item.marker_count >= 3 for item in detections.values())
        assert all(item.reprojection_error < 2.0 for item in detections.values())
        ground_truth = scene.board_poses(elapsed)
        for marker_id, name in ((0, "hmd"), (5, "left"), (10, "right")):
            expected = ground_truth[name][0]
            # The synthetic scene deliberately renders 40 mm peripheral
            # markers at 2.6 m on a 720p frame, which is harsher than the
            # 1080p / 2 m deployment target.  PnP position error at that scale
            # is dominated by the renderer's sub-pixel edge bias, so allow a
            # wider bound than the production benchmark.
            assert np.linalg.norm(detections[marker_id].position - expected) < 0.10

    # The HMD board stays near head height while the controllers stay below it
    # and on opposite sides, which is what gives the OpenXR app 6DoF motion.
    for _, detections in samples:
        assert detections[0].position[1] == pytest.approx(1.55, abs=0.12)
        assert detections[5].position[0] < -0.2
        assert detections[10].position[0] > 0.2
        assert detections[5].position[1] < detections[0].position[1] - 0.2
        assert detections[10].position[1] < detections[0].position[1] - 0.2

    first = samples[0][1]
    last = samples[-1][1]
    assert np.linalg.norm(last[0].position - first[0].position) > 0.03
    assert np.linalg.norm(last[5].position - first[5].position) > 0.03


def test_finish_detection_skips_malformed_and_unknown_corner_arrays(scene):
    tracker = make_tracker(scene)
    prepared = tracker._prepare_detection(scene.render(0.0), timestamp=0.0)
    assert prepared is not None
    ids = prepared.ids.reshape(-1).tolist()
    corners = list(prepared.corners)
    corrupt_index = ids.index(1)
    corners[corrupt_index] = corners[corrupt_index].copy()
    corners[corrupt_index][0, 0] = np.nan
    corners.append(np.zeros((4, 3), dtype=np.float64))
    prepared.corners = corners
    prepared.ids = np.array(ids + [999], dtype=np.int32).reshape(-1, 1)
    detections = tracker._finish_detection(prepared)
    assert set(detections) == {0, 5, 10}
    hmd = detections[0]
    assert 1 not in hmd.marker_ids
    assert hmd.marker_count == 4
    assert hmd.valid


def test_synthetic_board_rotation_stays_continuous_under_noise(scene):
    tracker = make_tracker(scene)
    rng = np.random.default_rng(7)
    base = time.monotonic()
    previous = {}
    worst = 0.0
    for index in range(90):
        elapsed = index / 30.0
        frame = scene.render(elapsed).astype(np.int16)
        frame = np.clip(frame + rng.normal(0.0, 2.0, frame.shape), 0, 255).astype(np.uint8)
        detections = tracker.detect(frame, timestamp=base + elapsed)
        for marker_id, detection in detections.items():
            last = previous.get(marker_id)
            if last is not None:
                worst = max(
                    worst,
                    math.degrees(angle_between(last, detection.rotation)),
                )
            previous[marker_id] = detection.rotation
    # Without IPPE candidate continuity the planar ambiguity produces frequent
    # 60-180 degree flips even on this clean synthetic footage.
    assert worst < 30.0


def test_synthetic_camera_model_ignores_calibration_file(tmp_path):
    config = CameraConfig(
        source="synthetic",
        width=1280,
        height=720,
        horizontal_fov_deg=SYNTHETIC_HORIZONTAL_FOV_DEG,
        calibration_file=str(tmp_path / "missing.json"),
    )
    model, warnings = camera_model_for_config(config, tmp_path)
    expected = CameraModel.estimate(1280, 720, SYNTHETIC_HORIZONTAL_FOV_DEG)
    assert warnings == []
    assert model.fx == pytest.approx(expected.fx)
    assert model.fy == pytest.approx(expected.fy)
    assert model.cx == pytest.approx(expected.cx)
    assert model.cy == pytest.approx(expected.cy)


def test_synthetic_scene_motion_repeats_after_one_loop(scene):
    first = scene.render(0.0)
    looped = scene.render(SYNTHETIC_LOOP_S)
    assert np.array_equal(first, looped)
    joints = scene.body_joints(0.0)
    looped_joints = scene.body_joints(SYNTHETIC_LOOP_S)
    assert set(joints) == set(looped_joints)
    for name in joints:
        assert np.allclose(joints[name], looped_joints[name])


def test_synthetic_joints_and_boards_move_more_than_before(scene):
    start = scene.body_joints(0.0)
    later = scene.body_joints(1.05)
    assert np.linalg.norm(later["left_wrist"] - start["left_wrist"]) > 0.12
    assert np.linalg.norm(later["right_wrist"] - start["right_wrist"]) > 0.12
    assert np.linalg.norm(later["left_knee"] - start["left_knee"]) > 0.03

    first_poses = scene.object_poses(0.0)
    later_poses = scene.object_poses(1.05)
    for name in SYNTHETIC_BOARD_NAMES:
        rotation_change = math.degrees(
            angle_between(first_poses[name][1], later_poses[name][1])
        )
        assert rotation_change > 8.0


def test_synthetic_clip_caches_frames_and_loops(scene):
    clip = SyntheticClip(scene, fps=10, quality=92, max_frames=100)
    assert clip.loop_frames == int(round(10 * SYNTHETIC_LOOP_S))
    first = clip.render(0.0)
    assert clip.cached_frames == 1
    repeated = clip.render(SYNTHETIC_LOOP_S)
    assert clip.cached_frames == 1
    assert repeated.shape == first.shape
    assert np.abs(repeated.astype(np.int16) - first.astype(np.int16)).mean() < 4.0
    clip.clear()
    assert clip.cached_frames == 0


def test_tracker_draw_uses_actual_frame_intrinsics_after_resolution_fallback(scene):
    tracker = make_tracker(scene)
    # Simulate a camera configured at 1080p that negotiated a 720p stream.
    tracker.model = scene.model.scaled(1920, 1080)
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    assert set(detections) == {0, 5, 10}
    tracker.draw(frame, detections, now=0.0)
    ground_truth = scene.board_poses(0.0)
    for marker_id, name in ((0, "hmd"), (5, "left"), (10, "right")):
        position, rotation = ground_truth[name]
        expected = scene._project_board_points(
            tracker.boards[name], position, rotation, tracker.boards[name].outer_points
        )
        assert expected is not None
        assert np.max(np.abs(detections[marker_id].board_corners - expected)) < 2.0


def test_close_board_tracks_from_large_central_marker_when_periphery_leaves_frame(
    scene,
):
    tracker = make_tracker(scene)
    board = scene.boards["hmd"]
    _, board_rotation = scene.object_poses(0.0)["hmd"]
    # At 0.14 m the 80 mm centre marker fits the 720p frame, while the small
    # peripheral markers are clipped by the image borders.
    optical = np.array([0.0, 0.0, 0.14], dtype=np.float64)
    position = scene.camera_position + rotate(
        scene.camera_rotation, rotate(OPTICAL_TO_VIEW, optical)
    )
    frame = np.zeros((scene.height, scene.width, 3), dtype=np.uint8)
    scene._draw_board(frame, board, position, board_rotation)
    base = time.monotonic()
    for index in range(5):
        detections = tracker.detect(frame, timestamp=base + index / 30.0)
        assert set(detections) == {board.primary_id}
        detection = detections[board.primary_id]
        assert detection.marker_count == 1
        assert detection.valid
        assert detection.state.value == "DEGRADED"
        assert 0.11 < detection.distance < 0.17
        # A consecutive close frame must stay usable and keep filtering.
        frame = frame.copy()


def _render_partial_board(scene, board_name, visible_ids, elapsed=0.0):
    """Render the scene with all but ``visible_ids`` on one board erased."""
    board = scene.boards[board_name]
    frame = scene.render(elapsed).copy()
    position, rotation = scene.object_poses(elapsed)[board_name]
    for marker in board.markers:
        if marker.marker_id in visible_ids:
            continue
        corners = scene._project_board_points(
            board, position, rotation, marker.object_points()
        )
        if corners is None:
            continue
        hull = cv2.convexHull(corners.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(frame, hull, (248, 248, 248))
    return frame


def test_pair_of_visible_markers_reports_degraded_not_lost(scene):
    tracker = make_tracker(scene)
    board = scene.boards["hmd"]
    visible = {board.marker_ids[3], board.marker_ids[4]}
    frame = _render_partial_board(scene, "hmd", visible)
    base = time.monotonic()
    for index in range(3):
        detections = tracker.detect(frame, timestamp=base + index / 30.0)
        assert set(detections) == {0, 5, 10}
        detection = detections[board.primary_id]
        assert detection.marker_count == 2
        assert detection.valid
        assert detection.state.value == "DEGRADED"


def test_pair_of_visible_markers_reacquires_after_board_loss(scene):
    tracker = make_tracker(scene)
    board = scene.boards["hmd"]
    base = time.monotonic()
    full = scene.render(0.0).copy()
    detections = tracker.detect(full, timestamp=base)
    assert detections[board.primary_id].state.value == "TRACKING"
    reacquire_at = base + 2.0
    lost = tracker.object_states()[board.primary_id].pose_at(reacquire_at)
    assert lost is not None and lost.state.value == "LOST"
    visible = {board.marker_ids[3], board.marker_ids[4]}
    partial = _render_partial_board(scene, "hmd", visible)
    states = []
    for index in range(4):
        detections = tracker.detect(
            partial, timestamp=reacquire_at + index / 30.0
        )
        detection = detections[board.primary_id]
        assert detection.marker_count == 2
        assert detection.valid
        states.append(detection.state.value)
        assert detection.state.value != "LOST"
    assert states[0] == "REACQUIRING"
    assert states[-1] == "DEGRADED"
