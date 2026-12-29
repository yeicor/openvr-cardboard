import numpy as np
import pytest

from openvrcardboard.fusion import ComposedFrame
from openvrcardboard.markers import MarkerDetection
from openvrcardboard.mathutil import IDENTITY
from openvrcardboard.pose_tracking import BodyObservation, HandObservation
from openvrcardboard.protocol import Buttons, ControllerInput, DeviceId
from openvrcardboard.state import SharedState
from openvrcardboard.tracking_state import ObjectPose, TrackingState
from openvrcardboard.types import Pose


def detection(marker_id=1, position=(0.1, 1.2, -0.4)):
    return MarkerDetection(
        marker_id=marker_id,
        position=np.array(position, dtype=np.float64),
        rotation=IDENTITY.copy(),
        optical_position=np.array([0.0, 0.0, 1.0]),
        optical_rotation=IDENTITY.copy(),
        reprojection_error=0.5,
        distance=1.0,
    )


def hand(side="left", pinch=0.8, grip=0.7):
    return HandObservation(
        side=side,
        position=np.array([-0.2, 1.2, -0.3]),
        rotation=IDENTITY.copy(),
        pinch=pinch,
        grip=grip,
        landmarks=np.zeros((21, 2)),
    )


def test_snapshot_converts_markers_and_hands():
    state = SharedState()
    state.set_hand_input_options(True, 0.35)
    state.set_markers({1: detection(), 2: detection(2, (0.3, 1.1, -0.4))}, timestamp=5.0)
    state.set_hands({"left": hand("left"), "right": hand(side="right")}, timestamp=5.0)
    snapshot = state.snapshot(now=5.2)

    assert set(snapshot.markers) == {1, 2}
    assert snapshot.markers[1].position == pytest.approx([0.1, 1.2, -0.4])
    assert snapshot.markers[1].source == "markers"
    assert snapshot.markers[1].timestamp == pytest.approx(5.0)
    assert set(snapshot.hands) == {int(DeviceId.LEFT), int(DeviceId.RIGHT)}
    left = snapshot.hand_inputs[int(DeviceId.LEFT)]
    assert left.trigger == pytest.approx(0.8)
    assert int(left.buttons) & int(Buttons.TRIGGER_CLICK)
    assert int(left.buttons) & int(Buttons.GRIP_CLICK)
    assert left.grip == pytest.approx(0.7)


def test_hand_inputs_can_be_disabled_and_threshold_respected():
    state = SharedState()
    state.set_hands({"left": hand("left", pinch=0.2, grip=0.1)})
    snapshot = state.snapshot()
    left = snapshot.hand_inputs[int(DeviceId.LEFT)]
    assert left.trigger == pytest.approx(0.0)
    assert left.buttons == Buttons(0)
    assert left.grip == pytest.approx(0.1)

    state.set_hand_input_options(False, 0.2)
    snapshot = state.snapshot()
    assert snapshot.hand_inputs == {}


def test_hand_input_options_use_default_threshold_for_malformed_values():
    state = SharedState()
    state.set_hands({"left": hand("left", pinch=0.45, grip=0.7)})
    state.set_hand_input_options(True, 0.5)
    assert state.snapshot().hand_inputs[int(DeviceId.LEFT)].trigger == 0.0

    for bad in ("bad", None, float("nan"), float("inf"), 10**400):
        state.set_hand_input_options(True, bad)
        left = state.snapshot().hand_inputs[int(DeviceId.LEFT)]
        assert left.trigger == pytest.approx(0.45)
        assert int(left.buttons) & int(Buttons.TRIGGER_CLICK)


def test_snapshot_converts_body_joints():
    state = SharedState()
    state.set_body(
        BodyObservation(
            joints={
                "hips": np.array([0.0, 1.0, 0.0]),
                "left_foot": np.array([-0.2, 0.1, 0.0]),
            },
            rotations={"hips": IDENTITY.copy(), "left_foot": IDENTITY.copy()},
        ),
        timestamp=7.0,
    )
    snapshot = state.snapshot()
    assert snapshot.body["hips"].position == pytest.approx([0.0, 1.0, 0.0])
    assert snapshot.body["hips"].timestamp == pytest.approx(7.0)
    assert state.status().body_visible


def test_gamepad_and_status_updates():
    state = SharedState()
    state.set_gamepads(
        {
            int(DeviceId.LEFT): ControllerInput(DeviceId.LEFT, trigger=0.4),
            int(DeviceId.RIGHT): ControllerInput(DeviceId.RIGHT, trigger=0.9),
        },
        {int(DeviceId.LEFT): "Left XInput", int(DeviceId.RIGHT): "Right XInput"},
        timestamp=3.0,
    )
    snapshot = state.snapshot()
    assert snapshot.gamepads[int(DeviceId.RIGHT)].trigger == pytest.approx(0.9)
    assert snapshot.gamepad_names[int(DeviceId.LEFT)] == "Left XInput"
    assert state.status().gamepads == ["Left XInput", "Right XInput"]

    state.set_status(camera_fps=59.5, camera_error="")
    state.add_note("test note")
    status = state.status()
    assert status.camera_fps == pytest.approx(59.5)
    assert "test note" in status.notes


def test_recenter_is_a_one_shot_event():
    state = SharedState()
    assert not state.take_recenter()
    state.request_recenter()
    state.request_recenter()
    assert state.recenter_count == 2
    assert state.take_recenter()
    assert not state.take_recenter()


def test_preview_and_phone_are_shared():
    state = SharedState()
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    state.set_preview(image, timestamp=2.0)
    preview, stamp, sequence = state.preview()
    assert preview is image
    assert stamp == pytest.approx(2.0)
    assert sequence == 1

    state.set_phone(None)
    assert state.phone() is None
    assert state.snapshot().phone is None


def test_preview_enabled_defaults_true_and_toggles():
    state = SharedState()
    assert state.preview_enabled is True
    state.set_preview_enabled(False)
    assert state.preview_enabled is False
    state.set_preview_enabled(True)
    assert state.preview_enabled is True


def test_preview_target_hint_validates_and_clears():
    state = SharedState()
    assert state.preview_target() is None

    state.set_preview_target(1000, 562)
    assert state.preview_target() == (1000, 562)

    for width, height in (
        (0, 562),
        (-1, 562),
        (1000, 0),
        (None, 562),
        (1000, None),
        ("bad", 562),
        (1000, float("inf")),
    ):
        state.set_preview_target(width, height)
        assert state.preview_target() is None

    state.set_preview_target(800, 450)
    state.set_preview_target(None)
    assert state.preview_target() is None


def test_preview_bundle_returns_matching_frame_parts_atomically():
    state = SharedState()
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    display = np.zeros((2, 2, 3), dtype=np.uint8)
    scene = object()
    state.set_preview(
        image, timestamp=3.5, scene=scene, display_image=display
    )
    bundled_image, bundled_display, bundled_scene, stamp, sequence = (
        state.preview_bundle()
    )
    assert bundled_image is image
    assert bundled_display is display
    assert bundled_scene is scene
    assert stamp == pytest.approx(3.5)
    assert sequence == 1

    # Clearing the preview clears every part and advances the sequence.
    state.set_preview(None, timestamp=4.0, scene=scene, display_image=display)
    assert state.preview_bundle() == (None, None, None, pytest.approx(4.0), 2)


def test_preview_bundle_records_overlay_bake_metadata():
    state = SharedState()
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    display = np.zeros((2, 2, 4), dtype=np.uint8)
    scene = object()
    state.set_preview(
        image,
        timestamp=1.0,
        scene=scene,
        display_image=display,
        overlays_baked=True,
    )
    bundle = state.preview_bundle()
    assert bundle.overlays_baked is True
    assert bundle == (image, display, scene, 1.0, 1)

    # Plain tuples keep their historical behaviour and default to unbaked.
    state.set_preview(image, timestamp=2.0, scene=scene, display_image=display)
    assert state.preview_bundle().overlays_baked is False

    # Clearing the frame also clears the bake flag.
    state.set_preview(
        None,
        timestamp=3.0,
        scene=scene,
        display_image=display,
        overlays_baked=True,
    )
    bundle = state.preview_bundle()
    assert bundle.overlays_baked is False
    assert bundle == (None, None, None, 3.0, 3)


def test_preview_bundle_never_mixes_parts_from_two_publications():
    import threading

    state = SharedState()
    first = (
        np.full((2, 2, 3), 1, dtype=np.uint8),
        np.full((1, 1, 3), 11, dtype=np.uint8),
        object(),
    )
    second = (
        np.full((2, 2, 3), 2, dtype=np.uint8),
        np.full((1, 1, 3), 22, dtype=np.uint8),
        object(),
    )
    stop = threading.Event()
    errors: list[str] = []

    def writer() -> None:
        index = 0
        while not stop.is_set() and index < 3000:
            image, display, scene = first if index % 2 == 0 else second
            state.set_preview(
                image, timestamp=float(index), scene=scene, display_image=display
            )
            index += 1

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        while thread.is_alive():
            image, display, scene, stamp, sequence = state.preview_bundle()
            if image is None:
                continue
            expected = first if image is first[0] else second
            if image is not expected[0]:
                errors.append("unknown image")
                break
            if display is not expected[1]:
                errors.append(f"display {display} did not match image at {sequence}")
                break
            if scene is not expected[2]:
                errors.append(f"scene did not match image at {sequence}")
                break
            if int(stamp) % 2 != (0 if expected is first else 1):
                errors.append("timestamp did not match publication")
                break
    finally:
        stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert errors == []


def test_preview_listeners_are_notified_outside_the_lock_and_isolated():
    state = SharedState()
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    events: list[str] = []

    def failing() -> None:
        events.append("failing")
        raise RuntimeError("listener failure")

    def healthy() -> None:
        # Reading preview state from the callback must not deadlock and the
        # publication must already be visible when listeners run.
        assert state.preview()[0] is image
        events.append("healthy")

    state.add_preview_listener(failing)
    state.add_preview_listener(healthy)
    state.add_preview_listener(healthy)
    state.set_preview(image, timestamp=1.0)
    assert events == ["failing", "healthy"]

    events.clear()
    state.remove_preview_listener(healthy)
    state.set_preview(image, timestamp=2.0)
    assert events == ["failing"]
    # Removing an absent listener is harmless.
    state.remove_preview_listener(healthy)


def test_snapshot_uses_live_tracker_poses_instead_of_raw_detections():
    tracked_pose = ObjectPose(
        position=np.array([0.25, 1.0, -0.5]),
        rotation=IDENTITY.copy(),
        velocity=np.zeros(3),
        angular_velocity=np.zeros(3),
        linear_acceleration=np.zeros(3),
        angular_acceleration=np.zeros(3),
        position_sigma=0.003,
        orientation_sigma=0.01,
        confidence=0.9,
        state=TrackingState.TRACKING,
        timestamp=6.0,
        capture_time=6.0,
        last_detection_time=6.0,
        valid=True,
    )

    class TrackerObject:
        def pose_at(self, now):
            return tracked_pose

    class Tracker:
        def object_states(self):
            return {1: TrackerObject()}

    state = SharedState()
    state.set_markers(
        {
            1: detection(1, position=(9.0, 9.0, 9.0)),
            2: detection(2, position=(8.0, 8.0, 8.0)),
        },
        timestamp=5.0,
    )
    state.set_marker_tracker(Tracker())
    snapshot = state.snapshot(now=6.0)
    assert set(snapshot.markers) == {1}
    assert set(snapshot.tracked_objects) == {1}
    assert snapshot.markers[1].position == pytest.approx([0.25, 1.0, -0.5])
    assert snapshot.markers[1].source == "markers"
    assert snapshot.tracked_objects[1] is tracked_pose


def test_invalid_markers_are_not_snapshotted():
    state = SharedState()
    marker = detection()
    marker.valid = False
    state.set_markers({1: marker})
    assert state.snapshot().markers == {}


def test_driver_frame_is_published_by_reference_and_can_be_cleared():
    state = SharedState()
    assert state.driver_frame() is None

    frame = ComposedFrame(
        hmd=Pose(position=np.array([0.1, 1.6, -0.2]), rotation=IDENTITY.copy())
    )
    state.set_driver_frame(frame, timestamp=3.0, prediction_ms=42.5)
    published = state.driver_frame()
    assert published is not None
    published_frame, publish_time, prediction_ms = published
    # The 250 Hz fusion loop publishes the immutable composed frame directly.
    assert published_frame is frame
    assert publish_time == pytest.approx(3.0)
    assert prediction_ms == pytest.approx(42.5)

    state.set_driver_frame(frame, timestamp=4.0, prediction_ms=5000.0)
    assert state.driver_frame()[2] == pytest.approx(1000.0)
    state.set_driver_frame(frame, timestamp=5.0, prediction_ms=-10.0)
    assert state.driver_frame()[2] == pytest.approx(0.0)
    state.set_driver_frame(frame, timestamp=6.0, prediction_ms=float("nan"))
    assert state.driver_frame()[2] == pytest.approx(0.0)

    state.clear_driver_frame()
    assert state.driver_frame() is None
    state.set_driver_frame(None)
    assert state.driver_frame() is None


def test_producer_and_snapshot_timestamps_reject_invalid_clocks(monkeypatch):
    monkeypatch.setattr("openvrcardboard.state.time.monotonic", lambda: 100.0)
    state = SharedState()
    body = BodyObservation(
        joints={"hips": np.array([0.0, 1.0, 0.0])},
        rotations={"hips": IDENTITY.copy()},
    )
    for bad in (float("nan"), float("inf"), -5.0, 10**400):
        state.set_markers({1: detection()}, timestamp=bad)
        state.set_hands({"left": hand("left")}, timestamp=bad)
        state.set_body(body, timestamp=bad)
        state.set_preview(np.zeros((4, 4, 3), dtype=np.uint8), timestamp=bad)
        frame = ComposedFrame()
        state.set_driver_frame(frame, timestamp=bad, prediction_ms=10**400)
        snapshot = state.snapshot(now=bad)
        assert snapshot.markers[1].timestamp == pytest.approx(100.0)
        assert snapshot.hands[int(DeviceId.LEFT)].timestamp == pytest.approx(100.0)
        assert snapshot.body["hips"].timestamp == pytest.approx(100.0)
        assert state.preview()[1] == pytest.approx(100.0)
        assert state.driver_frame()[1] == pytest.approx(100.0)
        assert state.driver_frame()[2] == pytest.approx(0.0)

    # Timestamp zero remains a valid un-timed sentinel when explicitly supplied.
    state.set_markers({1: detection()}, timestamp=0.0)
    assert state.snapshot(now=0.1).markers[1].timestamp == pytest.approx(0.0)


def test_snapshot_sanitizes_live_tracker_query_time():
    seen = []

    class TrackerObject:
        def pose_at(self, now):
            seen.append(now)
            return None

    class Tracker:
        def object_states(self):
            return {1: TrackerObject()}

    state = SharedState()
    state.set_marker_tracker(Tracker())
    for bad in (float("nan"), float("inf"), -1.0):
        state.snapshot(now=bad)
    assert len(seen) == 3
    assert all(np.isfinite(value) and value >= 0.0 for value in seen)


def test_tracking_timing_is_published_clamped_and_in_status():
    state = SharedState()
    assert state.tracking_timing() == (0.0, 0.0)

    state.set_tracking_timing(33.5, 59.5)
    assert state.tracking_timing() == pytest.approx((33.5, 59.5))
    status = state.status()
    assert status.capture_age_ms == pytest.approx(33.5)
    assert status.processed_fps == pytest.approx(59.5)

    state.set_tracking_timing(5000.0, -12.0)
    assert state.tracking_timing() == (1000.0, 0.0)
    state.set_tracking_timing(float("nan"), float("inf"))
    assert state.tracking_timing() == (0.0, 0.0)
    state.set_tracking_timing(10**400, 10**400)
    assert state.tracking_timing() == (0.0, 0.0)


def test_hand_inputs_sanitize_malformed_pinch_and_grip():
    state = SharedState()
    state.set_hand_input_options(True, 0.35)
    for bad in ("bad", None, float("nan"), float("inf"), 10**400):
        state.set_hands({"left": hand("left", pinch=bad, grip=bad)})
        left = state.snapshot().hand_inputs[int(DeviceId.LEFT)]
        assert left.trigger == pytest.approx(0.0)
        assert left.grip == pytest.approx(0.0)
        assert left.buttons == Buttons(0)
