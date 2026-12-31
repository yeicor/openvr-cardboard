
import math
import types

import numpy as np
import pytest

import openvrcardboard.pose_tracking as pose_tracking
from openvrcardboard.calibration import CameraModel, camera_pose
from openvrcardboard.config import CameraConfig
from openvrcardboard.filters import LandmarkSmoother, OneEuroFilter
from openvrcardboard.mathutil import rotate
from openvrcardboard.pose_geometry import (
    _body_depth,
    _hand_inputs_from_points,
    _pixels,
    _visibility_ok,
    _visibility_score,
    _yaw_from_direction,
    normalize_vector,
    sanitize_body_scale,
    sanitize_position_offset,
)
from openvrcardboard.pose_tracking import (
    HAND_CONNECTIONS,
    BodyTracker,
    HandTracker,
    body_pose_from_landmarks,
    hand_inputs_from_landmarks,
    hand_model_points,
    hand_pose_from_landmarks,
)


def make_hand(pixels_width=60.0, open_hand=True):
    """Synthetic right-hand landmarks in pixels, palm facing the camera."""
    points = np.zeros((21, 2), dtype=np.float64)
    wrist = np.array([640.0, 520.0])
    index_mcp = np.array([640.0 + pixels_width / 2, 420.0])
    pinky_mcp = np.array([640.0 - pixels_width / 2, 420.0])
    middle_mcp = np.array([640.0, 410.0])
    ring_mcp = np.array([620.0, 420.0])
    points[0] = wrist
    points[5] = index_mcp
    points[9] = middle_mcp
    points[13] = ring_mcp
    points[17] = pinky_mcp
    tip_distance = 170.0 if open_hand else 20.0
    for base, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        points[tip] = points[base] + np.array([0.0, -tip_distance])
    points[4] = np.array([740.0, 470.0]) if open_hand else np.array([690.0, 460.0])
    points[1:4] = [points[4] + np.array([-12.0, 12.0]), points[4] + np.array([-6.0, 18.0]), points[4]]
    return points


def make_body():
    points = np.full((33, 2), 0.5, dtype=np.float64)
    # Player's left appears on the right of a camera facing them.
    points[11] = (740.0, 300.0)  # left shoulder
    points[12] = (540.0, 300.0)  # right shoulder
    points[23] = (710.0, 450.0)  # left hip
    points[24] = (570.0, 450.0)  # right hip
    points[25] = (710.0, 540.0)  # left knee
    points[26] = (570.0, 540.0)
    points[27] = (700.0, 650.0)  # left ankle
    points[28] = (580.0, 650.0)
    points[29] = (700.0, 675.0)  # left heel
    points[30] = (580.0, 675.0)
    points[31] = (730.0, 660.0)  # left foot index
    points[32] = (550.0, 660.0)
    points[15] = (760.0, 430.0)  # left wrist
    points[16] = (520.0, 430.0)
    points[0] = (640.0, 160.0)  # nose
    return points


@pytest.fixture
def camera():
    model = CameraModel.estimate(1280, 720)
    position, rotation = camera_pose(CameraConfig())
    return model, position, rotation


def test_open_hand_inputs(camera):
    model, position, rotation = camera
    pixels = make_hand(open_hand=True)
    pinch, grip = hand_inputs_from_landmarks(pixels)
    assert pinch < 0.3
    assert grip < 0.3

    closed = make_hand(open_hand=False)
    closed[4] = closed[8] + np.array([3.0, 3.0])
    pinch, grip = hand_inputs_from_landmarks(closed)
    assert pinch > 0.8
    assert grip > 0.5


def test_hand_pose_is_in_front_of_camera(camera):
    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    # Palm width 60 px at f=1108 px -> ~1.57 m depth.
    assert 1.4 < observation.depth < 1.75
    # Centre pixel is below the principal point, so the hand is below the
    # camera and between the camera and the player.
    assert observation.position[1] < 1.5
    assert observation.position[1] > 0.9
    assert -0.5 < observation.position[2] < 0.5
    assert np.linalg.norm(observation.rotation) == pytest.approx(1.0)


def test_hand_points_fingers_up_in_play_space(camera):
    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    fingers = rotate(observation.rotation, np.array([0.0, 0.0, -1.0]))
    assert fingers[1] > 0.9
    right = rotate(observation.rotation, np.array([1.0, 0.0, 0.0]))
    assert right[0] > 0.9


def test_left_hand_mirrors_local_x(camera):
    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="left"
    )
    right = rotate(observation.rotation, np.array([1.0, 0.0, 0.0]))
    assert right[0] < -0.9


def test_hand_rejects_degenerate_landmarks(camera):
    model, position, rotation = camera
    assert (
        hand_pose_from_landmarks(
            np.zeros((21, 2)), model, position, rotation, side="right"
        )
        is None
    )


def test_body_joints_are_placed_anatomically(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(
        make_body(), model, position, rotation, roles=["hips", "chest", "left_foot", "right_foot"]
    )
    assert observation is not None
    assert set(observation.joints) == {"hips", "chest", "left_foot", "right_foot"}
    assert observation.joints["left_foot"][0] < observation.joints["right_foot"][0]
    assert observation.joints["chest"][1] > observation.joints["hips"][1]
    assert observation.joints["hips"][1] > observation.joints["left_foot"][1]
    assert observation.depth > 1.5
    for rotation in observation.rotations.values():
        assert np.linalg.norm(rotation) == pytest.approx(1.0)


def test_body_roles_filter(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(
        make_body(), model, position, rotation, roles=[]
    )
    assert observation is not None
    assert observation.joints == {}


def test_body_role_aliases(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(
        make_body(), model, position, rotation, roles=["waist"]
    )
    assert observation is not None
    assert set(observation.joints) == {"hips"}


def test_body_scale_and_offset(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(
        make_body(),
        model,
        position,
        rotation,
        body_scale=1.0,
        position_offset=(0.0, 0.25, 0.0),
    )
    assert observation is not None
    # Every accepted joint is lifted by the configured offset.
    assert "hips" in observation.joints
    assert observation.joints["hips"][1] > 0.8


def test_body_pose_sanitizes_invalid_scale_and_offset(camera):
    model, position, rotation = camera
    valid = body_pose_from_landmarks(make_body(), model, position, rotation)
    assert valid is not None
    for scale, offset in (
        (float("nan"), (float("nan"), 0.0, 0.0)),
        (float("inf"), (1.0, 2.0)),
        (10**400, (10**400, 0.0, 0.0)),
        ("bad", ("bad", 0.0, 0.0)),
        (None, None),
    ):
        observation = body_pose_from_landmarks(
            make_body(),
            model,
            position,
            rotation,
            body_scale=scale,
            position_offset=offset,
        )
        assert observation is not None
        assert observation.joints.keys() == valid.joints.keys()
        for role, point in observation.joints.items():
            assert np.all(np.isfinite(point))
            assert np.allclose(point, valid.joints[role])


def test_body_tracker_sanitizes_invalid_scale_and_offset(camera):
    model, position, rotation = camera
    tracker = BodyTracker(
        model,
        position,
        rotation,
        body_scale=float("nan"),
        position_offset=(float("nan"), 1.0, 2.0),
    )
    assert tracker.body_scale == 1.0
    assert tracker.position_offset == (0.0, 0.0, 0.0)

    huge = BodyTracker(
        model,
        position,
        rotation,
        body_scale=10**400,
        position_offset=(10**400, 1.0, 2.0),
    )
    assert huge.body_scale == 1.0
    assert huge.position_offset == (0.0, 0.0, 0.0)


def test_pose_geometry_rejects_overflowing_numeric_inputs(camera):
    model, position, rotation = camera
    assert sanitize_body_scale(10**400) == 1.0
    assert np.allclose(sanitize_position_offset((10**400, 0.0, 0.0)), 0.0)
    assert hand_inputs_from_landmarks(
        np.full((21, 2), 10**400, dtype=object)
    ) == (0.0, 0.0)
    landmarks = make_hand().astype(object)
    landmarks[0, 0] = 10**400
    assert hand_pose_from_landmarks(landmarks, model, position, rotation) is None
    body = make_body().astype(object)
    body[0, 0] = 10**400
    assert body_pose_from_landmarks(body, model, position, rotation) is None


def test_body_yaw_faces_perpendicular_to_shoulder_line(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(make_body(), model, position, rotation)
    assert observation is not None
    forward = rotate(observation.rotations["hips"], np.array([0.0, 0.0, -1.0]))
    right = rotate(observation.rotations["hips"], np.array([1.0, 0.0, 0.0]))
    assert forward[1] == pytest.approx(0.0, abs=1e-9)
    assert np.linalg.norm(forward) == pytest.approx(1.0)
    # Facing the camera in front of the player means facing play-space -Z,
    # perpendicular to the left/right shoulder line.
    assert np.allclose(forward, (0.0, 0.0, -1.0), atol=1e-9)
    assert np.allclose(right, (1.0, 0.0, 0.0), atol=1e-9)
    shoulder_line = (
        observation.joints["right_shoulder"]
        - observation.joints["left_shoulder"]
    )
    assert float(np.dot(forward, shoulder_line)) == pytest.approx(0.0, abs=1e-9)


def test_yaw_from_direction_does_not_mutate_or_require_writeable_input():
    source = np.array([1.0, 2.0, -3.0], dtype=np.float64)
    expected = _yaw_from_direction(source)
    assert np.allclose(source, [1.0, 2.0, -3.0])
    source.flags.writeable = False
    assert np.allclose(_yaw_from_direction(source), expected)


def test_landmark_smoother_reduces_subpixel_jitter():
    smoother = LandmarkSmoother(1, 2, min_cutoff=4.0, beta=0.0)
    values = []
    for index in range(40):
        x = 100.0 + (0.5 if index % 2 else -0.5)
        filtered = smoother.filter([[x, 50.0]], index / 60.0)
        values.append(float(filtered[0, 0]))
    assert np.std(values[10:]) < 0.2


def test_body_visibility_drops_occluded_joints(camera):
    model, position, rotation = camera
    visibility = np.ones(33, dtype=np.float64)
    visibility[[27, 28, 29, 30, 31, 32]] = 0.1
    observation = body_pose_from_landmarks(
        make_body(),
        model,
        position,
        rotation,
        visibility=visibility,
        min_visibility=0.45,
    )
    assert observation is not None
    assert "hips" in observation.joints
    assert "left_foot" not in observation.joints
    assert "right_foot" not in observation.joints


def test_body_visibility_can_drop_every_joint(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(
        make_body(),
        model,
        position,
        rotation,
        visibility=np.zeros(33),
        min_visibility=0.45,
    )
    assert observation is not None
    assert observation.joints == {}


def test_body_depth_override_is_used(camera):
    model, position, rotation = camera
    observation = body_pose_from_landmarks(
        make_body(), model, position, rotation, depth=3.25
    )
    assert observation is not None
    assert observation.depth == pytest.approx(3.25)


def test_observation_copy_keeps_timestamp(camera):
    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, side="right"
    )
    assert observation is not None
    observation.timestamp = 12.5
    assert observation.copy().timestamp == pytest.approx(12.5)


def test_hand_model_preview_geometry_matches_inputs():
    points = hand_model_points(0.085, grip=0.0, pinch=0.0)
    assert points.shape == (21, 3)
    # The wrist and four MCPs are centred on the observation origin.
    centroid = points[[0, 5, 9, 13, 17]].mean(axis=0)
    assert np.allclose(centroid, 0.0, atol=1e-9)
    # Fingers extend along -Z and the palm spans the configured width.
    assert points[12, 2] < points[9, 2] < points[0, 2]
    assert points[17, 0] - points[5, 0] == pytest.approx(0.085)
    curled = hand_model_points(0.085, grip=1.0, pinch=0.0)
    # Grip curls the fingertips toward the palm (negative Y) and shortens
    # their forward reach.
    assert curled[12, 1] < -0.005
    assert curled[12, 2] > points[12, 2]
    pinched = hand_model_points(0.085, grip=0.0, pinch=1.0)
    before = np.linalg.norm(points[4] - points[8])
    after = np.linalg.norm(pinched[4] - pinched[8])
    assert after < before
    left = hand_model_points(0.085, grip=0.0, pinch=0.0, side="left")
    assert np.allclose(left[:, 0], -points[:, 0])
    assert np.allclose(left[:, 1:], points[:, 1:])


class FakeCv2Drawing:
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16

    def __init__(self):
        self.lines = []
        self.circles = []
        self.texts = []
        self.text_styles = []

    def line(self, image, start, end, color, thickness=1, line_type=0):
        self.lines.append((tuple(start), tuple(end), color, thickness))

    def circle(self, image, center, radius, color, thickness=0, line_type=0):
        self.circles.append((tuple(center), radius, color))

    def putText(self, image, text, origin, font, scale, color, thickness=1, line_type=0):
        self.texts.append((text, tuple(origin)))
        self.text_styles.append((text, float(scale), int(thickness)))


def test_hand_preview_draws_projected_model_and_axes(camera, monkeypatch):
    import sys
    import types

    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    drawing = FakeCv2Drawing()
    fake_cv2 = types.SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=FakeCv2Drawing.FONT_HERSHEY_SIMPLEX,
        LINE_AA=FakeCv2Drawing.LINE_AA,
        line=drawing.line,
        circle=drawing.circle,
        putText=drawing.putText,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tracker = HandTracker(model, position, rotation)
    result = tracker.draw(frame, {"right": observation})
    assert result is frame
    assert len(drawing.lines) >= len(HAND_CONNECTIONS) + 3
    # Skeleton joints plus model axes origin are drawn.
    assert len(drawing.circles) >= 21
    assert any("right" in text and "d=" in text for text, _ in drawing.texts)
    # The projected model lands near the observed image landmarks instead of
    # falling back to a disconnected 2D overlay.
    line_ends = [end for _, end, _, thickness in drawing.lines if thickness == 2]
    assert line_ends
    xs = [point[0] for point in line_ends]
    ys = [point[1] for point in line_ends]
    assert 500 < np.mean(xs) < 800
    assert 250 < np.mean(ys) < 600


def test_hand_and_body_overlays_scale_up_for_1080p(camera, monkeypatch):
    import sys
    import types

    model, position, rotation = camera
    hand = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    body = body_pose_from_landmarks(
        make_body(), model, position, rotation, roles=["waist", "chest"]
    )
    assert hand is not None and body is not None
    tracker_hand = HandTracker(model, position, rotation)
    tracker_body = BodyTracker(model, position, rotation)

    def draw_at(width, height):
        drawing = FakeCv2Drawing()
        fake_cv2 = types.SimpleNamespace(
            FONT_HERSHEY_SIMPLEX=FakeCv2Drawing.FONT_HERSHEY_SIMPLEX,
            LINE_AA=FakeCv2Drawing.LINE_AA,
            line=drawing.line,
            circle=drawing.circle,
            putText=drawing.putText,
        )
        monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        tracker_hand.draw(frame, {"right": hand})
        hand_styles = list(drawing.text_styles)
        hand_thickness = drawing.lines[0][3]
        drawing.lines.clear()
        drawing.circles.clear()
        drawing.texts.clear()
        drawing.text_styles.clear()
        tracker_body.draw(frame, body)
        return (
            hand_styles,
            hand_thickness,
            list(drawing.text_styles),
            drawing.lines[0][3],
        )

    hand_720, hand_line_720, body_720, body_line_720 = draw_at(1280, 720)
    hand_1080, hand_line_1080, body_1080, body_line_1080 = draw_at(1920, 1080)
    assert hand_720[0][1] == pytest.approx(0.65)
    assert hand_1080[0][1] == pytest.approx(0.65 * 1.5)
    assert hand_line_1080 > hand_line_720
    assert body_720[0][1] == pytest.approx(0.65)
    assert body_1080[0][1] == pytest.approx(0.65 * 1.5)
    assert body_line_1080 > body_line_720
    # Both labels are thicker than the old single-pixel text even at 720p.
    assert hand_720[0][2] >= 2
    assert body_720[0][2] >= 2


def test_hand_and_body_process_use_explicit_model_without_mutating_self(
    camera, monkeypatch
):
    model, position, rotation = camera
    target = CameraModel.estimate(1920, 1080, 60.0)

    class FakeImage:
        def __init__(self, image_format=None, data=None):
            self.image_format = image_format
            self.data = data

    fake_mp = types.SimpleNamespace(
        Image=FakeImage,
        ImageFormat=types.SimpleNamespace(SRGB="srgb"),
    )
    monkeypatch.setattr(
        pose_tracking, "_load_mediapipe", lambda: (fake_mp, None, None)
    )
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)

    hand_pixels = make_hand()
    hand_normalised = hand_pixels / np.array([model.width, model.height])
    hand_landmarks = [
        types.SimpleNamespace(x=float(x), y=float(y))
        for x, y in hand_normalised
    ]
    hand_result = types.SimpleNamespace(
        hand_landmarks=[hand_landmarks],
        handedness=[[types.SimpleNamespace(category_name="Right", score=0.9)]],
    )
    hands = HandTracker(model, position, rotation)
    hands._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: hand_result
    )
    observations = hands.process(
        None, timestamp=1.0, rgb=rgb, model=target
    )
    assert hands.model is model
    assert "right" in observations
    observation = observations["right"]
    # The same normalised landmarks must be converted with the supplied
    # 1920x1080 model, not the tracker's initial 1280x720 model.
    assert observation.landmarks[0, 0] == pytest.approx(
        hand_normalised[0, 0] * target.width, abs=0.5
    )
    assert observation.landmarks[0, 1] == pytest.approx(
        hand_normalised[0, 1] * target.height, abs=0.5
    )

    body_pixels = make_body()
    body_normalised = body_pixels / np.array([model.width, model.height])
    body_landmarks = [
        types.SimpleNamespace(
            x=float(x), y=float(y), visibility=1.0
        )
        for x, y in body_normalised
    ]
    body_result = types.SimpleNamespace(pose_landmarks=[body_landmarks])
    body = BodyTracker(model, position, rotation)
    body._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: body_result
    )
    body_observation = body.process(
        None, timestamp=1.0, rgb=rgb, model=target
    )
    assert body.model is model
    assert body_observation is not None
    assert body_observation.landmarks[11, 0] == pytest.approx(
        body_normalised[11, 0] * target.width, abs=0.5
    )
    assert body_observation.landmarks[11, 1] == pytest.approx(
        body_normalised[11, 1] * target.height, abs=0.5
    )


def test_hand_preview_falls_back_on_unprojectable_pose(camera, monkeypatch):
    import sys
    import types

    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    # Put the hand behind the camera plane.
    observation.position = np.array([0.0, 1.5, -3.0])
    drawing = FakeCv2Drawing()
    fake_cv2 = types.SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=FakeCv2Drawing.FONT_HERSHEY_SIMPLEX,
        LINE_AA=FakeCv2Drawing.LINE_AA,
        line=drawing.line,
        circle=drawing.circle,
        putText=drawing.putText,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tracker = HandTracker(model, position, rotation)
    tracker.draw(frame, {"right": observation})
    assert len(drawing.lines) == len(HAND_CONNECTIONS)
    assert drawing.texts


def test_body_depth_requires_visible_finite_landmarks(camera):
    from openvrcardboard.pose_geometry import _body_depth

    model, _, _ = camera
    pixels = make_body()
    assert _body_depth(
        pixels, model, 0.40, 0.32, visibility=np.zeros(33), min_visibility=0.45
    ) is None
    nan_pixels = pixels.copy()
    nan_pixels[:] = np.nan
    assert _body_depth(nan_pixels, model, 0.40, 0.32) is None


def test_body_tracker_filters_occluded_landmarks_and_drops_missing_depth(
    camera, monkeypatch
):
    model, position, rotation = camera

    class FakeImage:
        def __init__(self, image_format=None, data=None):
            self.image_format = image_format
            self.data = data

    fake_mp = types.SimpleNamespace(
        Image=FakeImage,
        ImageFormat=types.SimpleNamespace(SRGB="srgb"),
    )
    monkeypatch.setattr(
        pose_tracking, "_load_mediapipe", lambda: (fake_mp, None, None)
    )
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    body_pixels = make_body()
    normalised = body_pixels / np.array([model.width, model.height])

    def run(visibility_values):
        landmarks = [
            types.SimpleNamespace(
                x=float(x), y=float(y), visibility=float(visibility_values[index])
            )
            for index, (x, y) in enumerate(normalised)
        ]
        result = types.SimpleNamespace(pose_landmarks=[landmarks])
        tracker = BodyTracker(model, position, rotation, min_visibility=0.45)
        tracker._landmarker = types.SimpleNamespace(
            detect_for_video=lambda image, stamp: result
        )
        return tracker, tracker.process(None, timestamp=1.0, rgb=rgb)

    visibility = np.ones(33, dtype=np.float64)
    visibility[[27, 28, 29, 30, 31, 32]] = 0.1
    _tracker, observation = run(visibility)
    assert observation is not None
    # Occluded rows must be handed to geometry as NaN instead of smoothed.
    assert np.isnan(observation.landmarks[27]).all()
    assert "left_foot" not in observation.joints
    assert "hips" in observation.joints

    tracker, observation = run(np.full(33, 0.1, dtype=np.float64))
    assert observation is None
    assert tracker._last_result is None


def test_body_pose_from_landmarks_does_not_invent_depth(camera):
    model, position, rotation = camera
    pixels = make_body()
    pixels[:] = np.nan
    observation = body_pose_from_landmarks(pixels, model, position, rotation)
    assert observation is not None
    assert observation.joints == {}
    assert observation.depth == pytest.approx(0.0)


def test_landmark_smoother_preserves_missing_coordinates_without_resetting_others():
    smoother = LandmarkSmoother(2, 2, min_cutoff=4.0, beta=0.0)
    for index in range(10):
        smoother.filter([[100.0, 50.0], [200.0, 60.0]], index / 60.0)

    filtered = smoother.filter(
        [[float("nan"), 50.0], [200.0, 60.0]],
        10 / 60.0,
        weights=[1.0, 0.0],
    )
    assert np.isnan(filtered[0, 0])
    assert np.isfinite(filtered[0, 1])
    assert np.isnan(filtered[1]).all()

    # Missing samples did not turn into zeros or reset the surviving axes.
    resumed = smoother.filter(
        [[100.0, 50.0], [200.0, 60.0]],
        11 / 60.0,
        weights=[1.0, 1.0],
    )
    assert np.all(np.isfinite(resumed))
    assert resumed[0, 0] == pytest.approx(100.0, abs=1e-6)
    assert resumed[0, 1] == pytest.approx(50.0, abs=1e-6)
    assert resumed[1, 0] == pytest.approx(200.0, abs=1e-6)


def test_hand_pose_rejects_malformed_landmark_arrays(camera):
    model, position, rotation = camera
    for landmarks in (
        np.zeros((21, 1)),
        np.zeros(21),
        np.zeros((1, 2)),
        [[1.0, 2.0], [3.0]],
        [["x", "y"]] * 21,
    ):
        assert hand_pose_from_landmarks(
            landmarks, model, position, rotation
        ) is None


def test_hand_inputs_reject_malformed_landmark_arrays():
    for pixels in (
        np.zeros((21, 1)),
        np.zeros(21),
        np.zeros((20, 2)),
        [[1.0, 2.0], [3.0]],
        [["x", "y"]] * 21,
    ):
        assert hand_inputs_from_landmarks(pixels) == (0.0, 0.0)


def test_hand_depth_is_distortion_and_anisotropy_aware(camera):
    _, position, rotation = camera
    model = CameraModel(
        1280,
        720,
        900.0,
        1150.0,
        640.0,
        360.0,
        [0.25, -0.18, 0.02, -0.01, 0.08, -0.05, 0.0, 0.0],
    )
    true_depth = 1.8
    half_width = 0.085 / 2.0
    centre_x = 0.60
    centre_y = 0.25
    points = np.full((21, 2), np.nan, dtype=np.float64)
    # Project a palm plane off-axis through the distorted camera so both the
    # distortion and the unequal fx/fy affect the apparent pixel width.
    points[0] = model.project(
        np.array([centre_x, centre_y + 0.06, true_depth])
    )
    points[5] = model.project(
        np.array([centre_x + half_width, centre_y, true_depth])
    )
    points[9] = model.project(
        np.array([centre_x, centre_y - 0.01, true_depth])
    )
    points[13] = model.project(
        np.array([centre_x - 0.02, centre_y - 0.005, true_depth])
    )
    points[17] = model.project(
        np.array([centre_x - half_width, centre_y, true_depth])
    )
    observation = hand_pose_from_landmarks(
        points, model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    assert observation.depth == pytest.approx(true_depth, rel=2e-3)


def test_hand_inputs_use_undistorted_normalized_geometry(camera):
    _, position, rotation = camera
    model = CameraModel(
        1280,
        720,
        900.0,
        1150.0,
        640.0,
        360.0,
        [0.25, -0.18, 0.02, -0.01, 0.08, -0.05, 0.0, 0.0],
    )
    centre = np.array([0.35, 0.18], dtype=np.float64)
    normalized = np.tile(centre, (21, 1))
    normalized[0] = centre + [0.0, 0.16]
    normalized[5] = centre + [0.045, 0.05]
    normalized[9] = centre + [0.0, 0.04]
    normalized[13] = centre + [-0.022, 0.05]
    normalized[17] = centre + [-0.045, 0.05]
    for base, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        normalized[tip] = [normalized[base, 0], centre[1] + 0.02]
    normalized[8] = [centre[0] + 0.03, centre[1] + 0.02]
    normalized[4] = [centre[0] + 0.055, centre[1] + 0.045]
    normalized[1:4] = normalized[4]
    depth = 1.8
    pixels = np.array(
        [
            model.project([x * depth, y * depth, depth])
            for x, y in normalized
        ]
    )
    expected_pinch, expected_grip = _hand_inputs_from_points(
        normalized.tolist()
    )
    raw_pinch, _raw_grip = hand_inputs_from_landmarks(pixels)
    observation = hand_pose_from_landmarks(
        pixels, model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    assert observation.pinch == pytest.approx(expected_pinch, abs=1e-6)
    assert observation.grip == pytest.approx(expected_grip, abs=1e-6)
    assert abs(raw_pinch - observation.pinch) > 0.05


def test_square_pixel_hand_inputs_stay_pixel_based(camera):
    model, position, rotation = camera
    pixels = make_hand(open_hand=False)
    pixels[4] = pixels[8] + np.array([3.0, 3.0])
    expected = hand_inputs_from_landmarks(pixels)
    observation = hand_pose_from_landmarks(
        pixels, model, position, rotation, side="right"
    )
    assert observation is not None
    assert (observation.pinch, observation.grip) == expected


def test_calibrated_hand_pose_skips_nonfinite_fingertips(camera):
    _, position, rotation = camera
    model = CameraModel(
        1280,
        720,
        900.0,
        1150.0,
        640.0,
        360.0,
        [0.2, -0.1, 0.01, -0.01, 0.03],
    )
    pixels = make_hand()
    pixels[8] = np.nan
    observation = hand_pose_from_landmarks(
        pixels, model, position, rotation, side="right"
    )
    assert observation is not None
    assert np.isfinite([observation.pinch, observation.grip]).all()
    assert 0.0 <= observation.pinch <= 1.0
    assert 0.0 <= observation.grip <= 1.0


def test_body_depth_is_distortion_and_anisotropy_aware(camera):
    _, position, rotation = camera
    model = CameraModel(
        1280,
        720,
        900.0,
        1150.0,
        640.0,
        360.0,
        [0.25, -0.18, 0.02, -0.01, 0.08, -0.05, 0.0, 0.0],
    )
    true_depth = 1.8
    centre_x = 0.55
    centre_y = 0.15
    points = np.full((33, 2), np.nan, dtype=np.float64)
    # Project shoulders and hips off-axis at known widths and torso height.
    # The old focal-average estimate was biased by about 6% for this lens.
    points[11] = model.project(
        np.array([centre_x + 0.20, centre_y + 0.15, true_depth])
    )
    points[12] = model.project(
        np.array([centre_x - 0.20, centre_y + 0.15, true_depth])
    )
    points[23] = model.project(
        np.array([centre_x + 0.16, centre_y - 0.35, true_depth])
    )
    points[24] = model.project(
        np.array([centre_x - 0.16, centre_y - 0.35, true_depth])
    )
    observation = body_pose_from_landmarks(
        points,
        model,
        position,
        rotation,
        shoulder_width_m=0.40,
        hip_width_m=0.32,
    )
    assert observation is not None
    assert observation.depth == pytest.approx(true_depth, rel=2e-3)


def test_one_euro_derivative_cutoff_updates_cached_tau():
    for cutoff in (0.5, 0.0, float("nan"), -1.0):
        filter_ = OneEuroFilter(1.0, 0.5, 1.0)
        reference = OneEuroFilter(1.0, 0.5, cutoff)
        filter_.derivative_cutoff = cutoff
        for timestamp, value in ((0.0, 0.0), (0.1, 10.0), (0.2, 12.0), (0.3, 5.0)):
            assert filter_.filter(value, timestamp) == reference.filter(
                value, timestamp
            )


def test_hand_pose_normalises_side_name(camera):
    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="LEFT"
    )
    assert observation is not None
    assert observation.side == "left"
    right = rotate(observation.rotation, np.array([1.0, 0.0, 0.0]))
    assert right[0] < -0.9


def test_hand_pose_rejects_missing_palm_landmarks(camera):
    model, position, rotation = camera
    pixels = make_hand()
    pixels[0] = np.nan
    assert hand_pose_from_landmarks(pixels, model, position, rotation) is None


def test_hand_inputs_ignore_nonfinite_landmarks():
    pixels = make_hand()
    pixels[8] = np.nan
    pinch, grip = hand_inputs_from_landmarks(pixels)
    assert np.isfinite(pinch) and np.isfinite(grip)
    assert 0.0 <= pinch <= 1.0
    assert 0.0 <= grip <= 1.0

    pixels[5] = np.nan
    assert hand_inputs_from_landmarks(pixels) == (0.0, 0.0)


def test_pose_overlays_skip_missing_landmarks(camera, monkeypatch):
    import sys

    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    # Force the fallback 2D branch and corrupt two landmarks.
    observation.position = np.array([0.0, 1.5, -3.0])
    observation.landmarks = observation.landmarks.copy()
    observation.landmarks[0] = np.nan
    observation.landmarks[8] = np.nan

    body = body_pose_from_landmarks(
        make_body(), model, position, rotation, roles=["waist", "chest"]
    )
    assert body is not None
    body.landmarks = body.landmarks.copy()
    body.landmarks[11] = np.nan
    body.landmarks[12] = np.nan

    drawing = FakeCv2Drawing()
    fake_cv2 = types.SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=FakeCv2Drawing.FONT_HERSHEY_SIMPLEX,
        LINE_AA=FakeCv2Drawing.LINE_AA,
        line=drawing.line,
        circle=drawing.circle,
        putText=drawing.putText,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tracker_hand = HandTracker(model, position, rotation)
    tracker_body = BodyTracker(model, position, rotation)
    tracker_hand.draw(frame, {"right": observation})
    hand_lines = len(drawing.lines)
    assert 0 < hand_lines < len(HAND_CONNECTIONS)
    for line in drawing.lines:
        for point in line[:2]:
            assert all(abs(value) < 100000 for value in point)
    drawing.lines.clear()
    drawing.circles.clear()
    tracker_body.draw(frame, body)
    assert 0 < len(drawing.lines)
    assert len(drawing.circles) == 31
    for line in drawing.lines:
        for point in line[:2]:
            assert all(abs(value) < 100000 for value in point)


def test_normalised_landmarks_with_missing_fingertip_still_scale(camera):
    model, position, rotation = camera
    pixels = make_hand()
    pixels[8] = np.nan
    pixel_observation = hand_pose_from_landmarks(
        pixels, model, position, rotation, side="right"
    )
    normalised = pixels / np.array([model.width, model.height], dtype=np.float64)
    normalised_observation = hand_pose_from_landmarks(
        normalised, model, position, rotation, side="right"
    )
    assert pixel_observation is not None and normalised_observation is not None
    assert normalised_observation.position == pytest.approx(
        pixel_observation.position, abs=1e-9
    )
    assert normalised_observation.rotation == pytest.approx(
        pixel_observation.rotation, abs=1e-9
    )
    assert np.isnan(normalised_observation.landmarks[8]).all()
    assert normalised_observation.landmarks[0] == pytest.approx(
        pixel_observation.landmarks[0], abs=1e-9
    )


def test_pixels_preserves_scaling_and_nonfinite_semantics():
    normalised = np.array(
        [[0.25, 0.5], [0.75, 0.1], [-0.5, 1.5], [1.5, -0.5]]
    )
    scaled = _pixels(normalised, 1280, 720)
    expected = normalised.copy()
    expected[:, 0] *= 1280
    expected[:, 1] *= 720
    assert scaled.tobytes() == expected.tobytes()

    pixels = np.array([[640.0, 360.0], [700.0, 400.0]])
    unscaled = _pixels(pixels, 1280, 720)
    assert unscaled.tobytes() == pixels.tobytes()
    unscaled[0, 0] = -1.0
    assert pixels[0, 0] == 640.0

    # Non-finite values are ignored when checking the finite range, and
    # extra columns are sliced before that check.
    with_nan = np.array([[0.25, 0.5], [np.nan, 0.25], [0.75, 1.25]])
    assert _pixels(with_nan, 100, 50).tobytes() == (
        np.array([[25.0, 25.0], [np.nan, 12.5], [75.0, 62.5]]).tobytes()
    )
    with_inf = np.array([[640.0, 360.0], [np.inf, 1.0]])
    assert _pixels(with_inf, 1280, 720).tobytes() == with_inf.tobytes()
    with_extra = np.column_stack((normalised, np.full(4, 99.0)))
    assert _pixels(with_extra, 1280, 720).tobytes() == scaled.tobytes()

    for bad in (
        np.zeros(3),
        np.zeros((1, 2)),
        np.zeros((4, 1)),
        np.zeros((2, 2, 2)),
    ):
        with pytest.raises(ValueError):
            _pixels(bad, 1280, 720)


def test_normalize_vector_rejects_non_finite_vectors():
    for value in (
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 1.0),
        (float("-inf"), float("nan"), 0.0),
    ):
        vector = normalize_vector(value)
        assert np.isfinite(vector).all()
        assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_optical_components_to_play_matches_sequential_rotation_bit_exactly():
    from openvrcardboard.mathutil import _rotate_normalized
    from openvrcardboard.pose_geometry import _optical_components_to_play

    transform = (
        1.25,
        -0.5,
        2.75,
        0.18257418583505536,
        -0.3651483716701107,
        0.5477225575051661,
        0.7302967433402214,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    for vector in (
        (0.0, 0.0, 0.0),
        (1.0, -2.0, 3.0),
        (-0.3, 0.7, 1.9),
        (float("nan"), 1.0, 2.0),
    ):
        vx, vy, vz = _rotate_normalized(*transform[7:], *vector)
        vx, vy, vz = _rotate_normalized(*transform[3:7], vx, vy, vz)
        expected = (transform[0] + vx, transform[1] + vy, transform[2] + vz)
        actual = _optical_components_to_play(transform, *vector)
        assert (
            np.array(actual, dtype=np.float64).tobytes()
            == np.array(expected, dtype=np.float64).tobytes()
        )


def test_sanitize_position_offset_tuple_and_list_fast_paths():
    assert sanitize_position_offset([1, 2, 3]).tobytes() == np.array(
        [1.0, 2.0, 3.0], dtype=np.float64
    ).tobytes()
    assert sanitize_position_offset((1.5, -2.5, 0.25)).tobytes() == np.array(
        [1.5, -2.5, 0.25], dtype=np.float64
    ).tobytes()
    for bad in (
        (float("nan"), 0.0, 0.0),
        [0.0, float("inf"), 0.0],
        (1.0, 2.0),
        ["x", 0.0, 0.0],
        (10**400, 0.0, 0.0),
    ):
        assert np.array_equal(sanitize_position_offset(bad), np.zeros(3))


def test_body_pose_unprojects_each_needed_landmark_once(camera, monkeypatch):
    model, position, rotation = camera
    original = CameraModel.unproject
    calls = []

    def counted(self, u, v, depth):
        calls.append((u, v, depth))
        return original(self, u, v, depth)

    monkeypatch.setattr(CameraModel, "unproject", counted)
    observation = body_pose_from_landmarks(make_body(), model, position, rotation)
    assert observation is not None
    assert len(calls) == 15


def test_cached_unproject_matches_camera_model_unproject():
    from openvrcardboard.pose_geometry import _unproject_components_cached

    models = (
        CameraModel.estimate(1280, 720),
        CameraModel(
            1280,
            720,
            900.0,
            910.0,
            640.0,
            360.0,
            [0.12, -0.03, 0.001, 0.002, 0.01, 0.02, 0.0, 0.0],
        ),
    )
    cases = (
        (0.0, 0.0, 1.5),
        (1279.0, 719.0, 0.2),
        (640.0, 360.0, 1e-6),
        (float("nan"), 10.0, 2.0),
        (10.0, 20.0, float("nan")),
    )
    for model in models:
        for u, v, depth in cases:
            expected = model.unproject(u, v, depth)
            actual = np.asarray(
                _unproject_components_cached(model, u, v, depth),
                dtype=np.float64,
            )
            assert actual.tobytes() == expected.tobytes()


def test_cached_unproject_matches_fallback_for_hand_and_body(
    camera, monkeypatch
):
    model, position, rotation = camera
    distorted = CameraModel(
        1280,
        720,
        900.0,
        910.0,
        640.0,
        360.0,
        [0.12, -0.03, 0.001, 0.002, 0.01, 0.02, 0.0, 0.0],
    )
    hand_fast = hand_pose_from_landmarks(
        make_hand(), distorted, position, rotation
    )
    body_fast = body_pose_from_landmarks(
        make_body(), distorted, position, rotation
    )
    assert hand_fast is not None and body_fast is not None

    original = CameraModel.unproject
    calls = []

    def counted(self, u, v, depth):
        calls.append((u, v, depth))
        return original(self, u, v, depth)

    monkeypatch.setattr(CameraModel, "unproject", counted)
    hand_fallback = hand_pose_from_landmarks(
        make_hand(), distorted, position, rotation
    )
    body_fallback = body_pose_from_landmarks(
        make_body(), distorted, position, rotation
    )
    assert hand_fallback is not None and body_fallback is not None
    assert len(calls) == 20
    assert hand_fast.position.tobytes() == hand_fallback.position.tobytes()
    assert hand_fast.rotation.tobytes() == hand_fallback.rotation.tobytes()
    assert hand_fast.landmarks.tobytes() == hand_fallback.landmarks.tobytes()
    assert (hand_fast.pinch, hand_fast.grip, hand_fast.depth) == (
        hand_fallback.pinch,
        hand_fallback.grip,
        hand_fallback.depth,
    )
    assert body_fast.depth == body_fallback.depth
    assert body_fast.landmarks.tobytes() == body_fallback.landmarks.tobytes()
    assert list(body_fast.joints) == list(body_fallback.joints)
    for role, value in body_fast.joints.items():
        assert value.tobytes() == body_fallback.joints[role].tobytes()
    assert list(body_fast.rotations) == list(body_fallback.rotations)
    for role, value in body_fast.rotations.items():
        assert value.tobytes() == body_fallback.rotations[role].tobytes()


def test_yaw_from_direction_default_forward_matches_explicit_path():
    explicit_forward = tuple([0.0, 0.0, -1.0])
    for direction in (
        (0.0, 0.0, -1.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 2.0, -3.0),
        (-0.4, 100.0, 0.9),
        (1e-9, 2.0, -1e-9),
        (float("nan"), 1.0, 0.0),
        (float("inf"), 0.0, 1.0),
    ):
        assert (
            _yaw_from_direction(direction).tobytes()
            == _yaw_from_direction(direction, explicit_forward).tobytes()
        )


def test_yaw_from_direction_matches_rotation_reference():
    from openvrcardboard.mathutil import from_two_vectors, yaw_only

    for direction in (
        (1.0, 2.0, -3.0),
        (0.4, 100.0, 0.9),
        (-1.0, 0.0, 0.0),
        (0.0, 0.0, -2.0),
        (0.0, 0.0, 2.0),
    ):
        x = float(direction[0])
        z = float(direction[2])
        length = math.sqrt(x * x + z * z)
        nx, nz = x / length, z / length
        expected = yaw_only(
            from_two_vectors(
                (0.0, 0.0, -1.0),
                np.array([nx, 0.0, nz], dtype=np.float64),
            )
        )
        assert (
            _yaw_from_direction(direction).tobytes() == expected.tobytes()
        )


def test_hand_pose_converts_camera_frame_once(camera, monkeypatch):
    import openvrcardboard.calibration as calibration
    import openvrcardboard.pose_geometry as pose_geometry

    model, position, rotation = camera
    calls = []
    original = calibration.camera_optical_to_play

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(pose_geometry, "camera_optical_to_play", counted)
    monkeypatch.setattr(calibration, "camera_optical_to_play", counted)
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, side="right"
    )
    assert observation is not None
    assert len(calls) == 1


def _fake_mediapipe(monkeypatch):
    class FakeImage:
        def __init__(self, image_format=None, data=None):
            self.image_format = image_format
            self.data = data

    fake_mp = types.SimpleNamespace(
        Image=FakeImage,
        ImageFormat=types.SimpleNamespace(SRGB="srgb"),
    )
    monkeypatch.setattr(
        pose_tracking, "_load_mediapipe", lambda: (fake_mp, None, None)
    )
    return np.zeros((8, 8, 3), dtype=np.uint8)


def test_trackers_throttle_from_zero_timestamp(camera, monkeypatch):
    model, position, rotation = camera
    rgb = _fake_mediapipe(monkeypatch)
    hand_stamps = []
    empty_hand = types.SimpleNamespace(hand_landmarks=[], handedness=[])

    def detect_hand(image, stamp):
        hand_stamps.append(stamp)
        return empty_hand

    hands = HandTracker(model, position, rotation, max_fps=10)
    hands._landmarker = types.SimpleNamespace(detect_for_video=detect_hand)
    assert hands.process(None, timestamp=0.0, rgb=rgb) == {}
    assert hands.process(None, timestamp=0.01, rgb=rgb) == {}
    assert len(hand_stamps) == 1
    assert hands.process(None, timestamp=0.2, rgb=rgb) == {}
    assert len(hand_stamps) == 2

    body_stamps = []
    empty_body = types.SimpleNamespace(pose_landmarks=[])

    def detect_body(image, stamp):
        body_stamps.append(stamp)
        return empty_body

    body = BodyTracker(model, position, rotation, max_fps=10)
    body._landmarker = types.SimpleNamespace(detect_for_video=detect_body)
    assert body.process(None, timestamp=0.0, rgb=rgb) is None
    assert body.process(None, timestamp=0.01, rgb=rgb) is None
    assert len(body_stamps) == 1
    assert body.process(None, timestamp=0.2, rgb=rgb) is None
    assert len(body_stamps) == 2


def test_trackers_replace_non_finite_timestamps(camera, monkeypatch):
    model, position, rotation = camera
    rgb = _fake_mediapipe(monkeypatch)
    clock = iter([100.0, 101.0])

    class FakeTime:
        @staticmethod
        def monotonic():
            return next(clock)

        @staticmethod
        def perf_counter():
            return 0.0

    monkeypatch.setattr(pose_tracking, "time", FakeTime)
    stamps = []
    empty_hand = types.SimpleNamespace(hand_landmarks=[], handedness=[])
    empty_body = types.SimpleNamespace(pose_landmarks=[])
    hands = HandTracker(model, position, rotation)
    hands._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: (
            stamps.append(("hand", stamp)),
            empty_hand,
        )[1]
    )
    body = BodyTracker(model, position, rotation)
    body._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: (
            stamps.append(("body", stamp)),
            empty_body,
        )[1]
    )
    assert hands.process(None, timestamp=float("nan"), rgb=rgb) == {}
    assert body.process(None, timestamp=float("inf"), rgb=rgb) is None
    assert stamps == [("hand", 100000), ("body", 101000)]


def test_hand_tracker_drops_stale_filter_after_zero_timestamp(camera, monkeypatch):
    model, position, rotation = camera
    rgb = _fake_mediapipe(monkeypatch)
    pixels = make_hand()
    normalised = pixels / np.array([model.width, model.height])
    landmarks = [
        types.SimpleNamespace(x=float(x), y=float(y)) for x, y in normalised
    ]
    hand_result = types.SimpleNamespace(
        hand_landmarks=[landmarks],
        handedness=[[types.SimpleNamespace(category_name="Right", score=0.9)]],
    )
    empty_result = types.SimpleNamespace(hand_landmarks=[], handedness=[])
    results = iter([hand_result, empty_result])
    tracker = HandTracker(model, position, rotation)
    tracker._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: next(results)
    )
    assert "right" in tracker.process(None, timestamp=0.0, rgb=rgb)
    assert set(tracker._landmark_filters) == {"right"}
    assert tracker.process(None, timestamp=2.0, rgb=rgb) == {}
    assert tracker._landmark_filters == {}
    assert tracker._last_seen == {}


def test_trackers_reset_stale_smoother_after_zero_timestamp(camera, monkeypatch):
    model, position, rotation = camera
    rgb = _fake_mediapipe(monkeypatch)
    reset_calls = []
    original_reset = LandmarkSmoother.reset

    def counted_reset(smoother):
        reset_calls.append(smoother.count)
        original_reset(smoother)

    monkeypatch.setattr(LandmarkSmoother, "reset", counted_reset)

    hand_pixels = make_hand()
    hand_normalised = hand_pixels / np.array([model.width, model.height])
    hand_landmarks = [
        types.SimpleNamespace(x=float(x), y=float(y)) for x, y in hand_normalised
    ]
    hand_result = types.SimpleNamespace(
        hand_landmarks=[hand_landmarks],
        handedness=[[types.SimpleNamespace(category_name="Right", score=0.9)]],
    )
    hands = HandTracker(model, position, rotation)
    hands._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: hand_result
    )
    assert "right" in hands.process(None, timestamp=0.0, rgb=rgb)
    assert reset_calls == []
    assert "right" in hands.process(None, timestamp=2.0, rgb=rgb)
    assert reset_calls == [21]

    reset_calls.clear()
    body_pixels = make_body()
    body_normalised = body_pixels / np.array([model.width, model.height])
    body_landmarks = [
        types.SimpleNamespace(x=float(x), y=float(y), visibility=1.0)
        for x, y in body_normalised
    ]
    body_result = types.SimpleNamespace(pose_landmarks=[body_landmarks])
    body = BodyTracker(model, position, rotation)
    body._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: body_result
    )
    assert body.process(None, timestamp=0.0, rgb=rgb) is not None
    assert reset_calls == []
    assert body.process(None, timestamp=2.0, rgb=rgb) is not None
    assert reset_calls == [33]


def test_trackers_sanitize_overflowing_confidence_and_visibility(
    camera, monkeypatch
):
    model, position, rotation = camera
    rgb = _fake_mediapipe(monkeypatch)
    hand_pixels = make_hand()
    hand_normalised = hand_pixels / np.array([model.width, model.height])
    hand_landmarks = [
        types.SimpleNamespace(x=float(x), y=float(y)) for x, y in hand_normalised
    ]
    hand_result = types.SimpleNamespace(
        hand_landmarks=[hand_landmarks],
        handedness=[[types.SimpleNamespace(category_name="Right", score=10**400)]],
    )
    hands = HandTracker(model, position, rotation)
    hands._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: hand_result
    )
    hand_observations = hands.process(None, timestamp=1.0, rgb=rgb)
    assert hand_observations["right"].confidence == 1.0

    body_pixels = make_body()
    body_normalised = body_pixels / np.array([model.width, model.height])
    body_landmarks = [
        types.SimpleNamespace(
            x=float(x),
            y=float(y),
            visibility=10**400 if index == 0 else 1.0,
        )
        for index, (x, y) in enumerate(body_normalised)
    ]
    body_result = types.SimpleNamespace(pose_landmarks=[body_landmarks])
    body = BodyTracker(model, position, rotation)
    body._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: body_result
    )
    observation = body.process(None, timestamp=1.0, rgb=rgb)
    assert observation is not None
    assert math.isfinite(observation.confidence)


def test_landmark_smoother_rejects_overflowing_landmarks_and_weights():
    smoother = LandmarkSmoother(2, 2, min_cutoff=4.0, beta=0.0)
    with pytest.raises(ValueError):
        smoother.filter([[10**400, 0.0], [1.0, 2.0]], 0.0)
    filtered = smoother.filter(
        [[1.0, 2.0], [3.0, 4.0]], 0.0, weights=[1.0, 10**400]
    )
    assert np.all(np.isfinite(filtered[0]))
    assert np.isnan(filtered[1]).all()


def test_trackers_replace_malformed_and_overflowing_timestamps(camera, monkeypatch):
    model, position, rotation = camera
    rgb = _fake_mediapipe(monkeypatch)
    clock = iter([300.0, 301.0, 302.0, 303.0])

    class FakeTime:
        @staticmethod
        def monotonic():
            return next(clock)

        @staticmethod
        def perf_counter():
            return 0.0

    monkeypatch.setattr(pose_tracking, "time", FakeTime)
    stamps = []
    empty_hand = types.SimpleNamespace(hand_landmarks=[], handedness=[])
    empty_body = types.SimpleNamespace(pose_landmarks=[])
    hands = HandTracker(model, position, rotation)
    hands._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: (
            stamps.append(("hand", stamp)),
            empty_hand,
        )[1]
    )
    body = BodyTracker(model, position, rotation)
    body._landmarker = types.SimpleNamespace(
        detect_for_video=lambda image, stamp: (
            stamps.append(("body", stamp)),
            empty_body,
        )[1]
    )
    assert hands.process(None, timestamp="bad", rgb=rgb) == {}
    assert hands.process(None, timestamp=10**400, rgb=rgb) == {}
    assert body.process(None, timestamp="bad", rgb=rgb) is None
    assert body.process(None, timestamp=10**400, rgb=rgb) is None
    assert stamps == [
        ("hand", 300000),
        ("hand", 301000),
        ("body", 302000),
        ("body", 303000),
    ]
    assert pose_tracking._video_timestamp("bad", 5) == 6
    assert pose_tracking._video_timestamp(10**400, 5) == 6
    assert pose_tracking._video_timestamp(1e308, 5) == 6


def test_tracker_draw_ignores_malformed_label_timestamp(camera, monkeypatch):
    import sys
    import types

    model, position, rotation = camera
    observation = hand_pose_from_landmarks(
        make_hand(), model, position, rotation, palm_width_m=0.085, side="right"
    )
    assert observation is not None
    drawing = FakeCv2Drawing()
    fake_cv2 = types.SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=FakeCv2Drawing.FONT_HERSHEY_SIMPLEX,
        LINE_AA=FakeCv2Drawing.LINE_AA,
        line=drawing.line,
        circle=drawing.circle,
        putText=drawing.putText,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tracker = HandTracker(model, position, rotation)
    for bad in ("bad", 10**400):
        result = tracker.draw(frame, {"right": observation}, now=bad)
        assert result is frame
    assert drawing.texts


def test_yaw_from_direction_vertical_and_near_vertical_fall_back_to_identity():
    for direction in (
        (0.0, 1.0, 0.0),
        (1e-9, 2.0, -1e-9),
        (-1e-9, -2.0, 1e-9),
    ):
        assert np.array_equal(
            _yaw_from_direction(direction),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )


def test_yaw_from_direction_malformed_matches_existing_fallback():
    expected = np.array([0.0, -1.0, 0.0, 0.0])
    for direction in (
        (float("nan"), 1.0, 0.0),
        (float("inf"), 0.0, 1.0),
        (float("-inf"), 0.0, -1.0),
    ):
        result = _yaw_from_direction(direction)
        assert np.allclose(result, expected, atol=1e-12)
        assert np.isclose(np.linalg.norm(result), 1.0)


def test_visibility_helpers_preserve_malformed_input_semantics():
    values = np.array([1.0, 0.2, np.nan, np.inf, -np.inf])
    assert _visibility_ok(None, (0,), 0.5)
    assert not _visibility_ok(values, (0, 1), 0.5)
    assert not _visibility_ok(values, (0, 3), 0.5)
    assert not _visibility_ok(values, (0, 2), 0.5)
    assert not _visibility_ok(values, (0, 4), 0.5)
    assert _visibility_ok(values, (99,), 0.5)
    assert _visibility_ok([0.1, "bad"], (0, 1), 0.5)
    assert _visibility_score(values, 0) == 1.0
    assert _visibility_score(values, 1) == 0.2
    assert _visibility_score(values, 2) == 0.0
    assert _visibility_score(values, 3) == 0.0
    assert _visibility_score(values, 99) == 1.0
    assert _visibility_score([1.0], 5) == 1.0
    assert _visibility_score([1.0], "x") == 1.0


def test_body_depth_fast_visibility_matches_generic_path(camera):
    model, _, _ = camera
    pixels = make_body()
    for visibility, minimum in (
        (np.ones(33, dtype=np.float64), 0.45),
        (np.zeros(33, dtype=np.float64), 0.45),
    ):
        fast = _body_depth(
            pixels,
            model,
            0.40,
            0.32,
            visibility=visibility,
            min_visibility=minimum,
        )
        generic = _body_depth(
            pixels,
            model,
            0.40,
            0.32,
            visibility=visibility.tolist(),
            min_visibility=minimum,
        )
        assert fast == generic
    visibility = np.ones(33, dtype=np.float64)
    visibility[11] = np.nan
    fast = _body_depth(
        pixels, model, 0.40, 0.32, visibility=visibility, min_visibility=-1.0
    )
    generic = _body_depth(
        pixels,
        model,
        0.40,
        0.32,
        visibility=visibility.tolist(),
        min_visibility=-1.0,
    )
    assert fast == generic


def test_body_pose_drops_nonfinite_visible_joint(camera):
    model, position, rotation = camera
    visibility = np.ones(33, dtype=np.float64)
    visibility[27] = np.nan
    observation = body_pose_from_landmarks(
        make_body(),
        model,
        position,
        rotation,
        roles=["waist", "left_foot"],
        visibility=visibility,
        min_visibility=0.45,
    )
    assert observation is not None
    assert set(observation.joints) == {"hips"}


def test_body_depth_extra_columns_use_full_row_width(camera):
    model, _, _ = camera
    pixels = make_body()
    plain = _body_depth(pixels, model, 0.40, 0.32)
    assert plain is not None
    constant = np.column_stack((pixels, np.full(33, 100.0)))
    assert _body_depth(constant, model, 0.40, 0.32) == plain
    varying = np.column_stack((pixels, np.arange(33, dtype=np.float64)))
    with_depth = _body_depth(varying, model, 0.40, 0.32)
    assert with_depth is not None
    assert with_depth != plain


def test_hand_inputs_and_pose_ignore_extra_landmark_columns(camera):
    model, position, rotation = camera
    pixels = make_hand()
    widened = np.column_stack((pixels, np.full(21, np.nan)))
    assert hand_inputs_from_landmarks(widened) == hand_inputs_from_landmarks(
        pixels
    )
    plain = hand_pose_from_landmarks(pixels, model, position, rotation)
    extra = hand_pose_from_landmarks(widened, model, position, rotation)
    assert plain is not None and extra is not None
    assert np.array_equal(plain.position, extra.position)
    assert np.array_equal(plain.rotation, extra.rotation)
    assert np.array_equal(plain.landmarks, extra.landmarks)


def test_landmark_smoother_matches_direct_typed_filters_bit_exactly():
    rng = np.random.default_rng(97531)
    smoother = LandmarkSmoother(
        3, 2, min_cutoff=5.0, beta=0.7, derivative_cutoff=1.2
    )
    reference = LandmarkSmoother(
        3, 2, min_cutoff=5.0, beta=0.7, derivative_cutoff=1.2
    ).filters
    base = rng.uniform(50.0, 500.0, size=(3, 2))
    for step in range(60):
        stamp = 2.0 + step / 60.0
        if step % 19 == 0:
            stamp = float("nan")
        elif step % 17 == 0:
            stamp = 2.0
        elif step % 29 == 0:
            stamp += 3.0
        points = base + rng.normal(size=(3, 2)) * 0.5 + step * 0.02
        if step % 7 == 0:
            points[1, 0] = float("nan")
        if step % 11 == 0:
            points[2, 1] = float("inf")
        weights = None
        min_weight = 0.0
        if step % 3 == 0:
            weights = np.array([rng.uniform(-0.2, 1.2), 0.8, 0.5])
            if step % 9 == 0:
                weights[2] = float("nan")
            min_weight = 0.25

        expected = np.asarray(points, dtype=np.float64)[:, :2].copy()
        for row_idx in range(3):
            if weights is not None:
                try:
                    weight = float(weights[row_idx])
                except (TypeError, ValueError, IndexError, OverflowError):
                    weight = 0.0
                if (
                    not math.isfinite(weight)
                    or weight <= 0.0
                    or weight < min_weight
                ):
                    expected[row_idx] = np.nan
                    continue
            for axis in range(2):
                value = float(expected[row_idx, axis])
                if not math.isfinite(value):
                    expected[row_idx, axis] = np.nan
                    continue
                expected[row_idx, axis] = reference[row_idx][axis].filter(
                    value, stamp
                )
        result = smoother.filter(
            points, stamp, weights=weights, min_weight=min_weight
        )
        assert np.array_equal(result, expected, equal_nan=True)
        assert smoother.filters is smoother.filters


def test_landmark_smoother_exposes_live_nested_filters():
    smoother = LandmarkSmoother(1, 2, min_cutoff=1.0, beta=0.0)
    smoother.filter([[1.0, 2.0]], 0.0)
    x_filter = smoother.filters[0][0]
    assert isinstance(x_filter, OneEuroFilter)
    assert x_filter.initialized

    # Mutating the public per-axis filter state must be visible to filter().
    x_filter._last_value = 12.0
    reference = OneEuroFilter(1.0, 0.0, 1.5)
    reference._initialized = True
    reference._last_time = 0.0
    reference._last_raw = 1.0
    reference._last_value = 12.0
    reference._derivative = 0.0
    expected = reference.filter(20.0, 0.1)
    result = smoother.filter([[20.0, 2.0]], 0.1)
    assert result[0, 0] == expected

    # Direct calls on an exposed filter update the state used by filter().
    smoother.reset()
    y_filter = smoother.filters[0][1]
    reference_y = OneEuroFilter(1.0, 0.0, 1.5)
    first_x = y_filter.filter(4.0, 1.0)
    second_x = y_filter.filter(6.0, 1.1)
    assert first_x == reference_y.filter(4.0, 1.0)
    assert second_x == reference_y.filter(6.0, 1.1)
    expected_y = OneEuroFilter(1.0, 0.0, 1.5)
    expected_y.filter(4.0, 1.0)
    expected_y.filter(6.0, 1.1)
    result = smoother.filter([[3.0, 5.0]], 1.2)
    assert result[0, 0] == pytest.approx(3.0)
    assert result[0, 1] == expected_y.filter(5.0, 1.2)
