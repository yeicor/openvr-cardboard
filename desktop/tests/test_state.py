import numpy as np
import pytest

from openvrcardboard.fusion import ComposedFrame
from openvrcardboard.markers import MarkerDetection
from openvrcardboard.mathutil import IDENTITY
from openvrcardboard.pose_tracking import BodyObservation, HandObservation
from openvrcardboard.protocol import Buttons, ControllerInput, DeviceId
from openvrcardboard.state import SharedState
from openvrcardboard.tracking_state import ObjectPose, TrackingState
from openvrcardboard.types import PhoneSample, Pose, TrackingSnapshot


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


def _tracked_pose(position=(0.25, 1.0, -0.5), timestamp=6.0):
    return ObjectPose(
        position=np.array(position, dtype=np.float64),
        rotation=IDENTITY.copy(),
        velocity=np.zeros(3, dtype=np.float64),
        angular_velocity=np.zeros(3, dtype=np.float64),
        linear_acceleration=np.zeros(3, dtype=np.float64),
        angular_acceleration=np.zeros(3, dtype=np.float64),
        position_sigma=0.003,
        orientation_sigma=0.01,
        confidence=0.9,
        state=TrackingState.TRACKING,
        timestamp=float(timestamp),
        capture_time=float(timestamp),
        last_detection_time=float(timestamp),
        valid=True,
    )


def test_phone_accessors_preserve_copy_isolation_and_allow_shared_reads():
    state = SharedState()
    sample = PhoneSample(
        sequence=7,
        timestamp=2.0,
        quaternion=np.array([0.1, 0.2, 0.3, 0.9], dtype=np.float64),
        gyroscope=np.array([0.4, 0.5, 0.6], dtype=np.float64),
        acceleration=np.array([0.7, 0.8, 0.9], dtype=np.float64),
        accuracy=3,
        received_at=2.0,
    )
    state.set_phone(sample)
    sample.quaternion[0] = 99.0
    assert state.phone(copy=False).quaternion[0] == pytest.approx(0.1)

    public = state.phone()
    shared = state.phone(copy=False)
    assert public is not None and shared is not None
    assert public is not shared
    assert state.phone(copy=False) is shared
    assert not np.shares_memory(public.quaternion, shared.quaternion)
    assert not np.shares_memory(public.gyroscope, shared.gyroscope)
    assert not np.shares_memory(public.acceleration, shared.acceleration)
    public.quaternion[0] = -1.0
    assert shared.quaternion[0] == pytest.approx(0.1)

    replacement = PhoneSample(
        sequence=8,
        timestamp=3.0,
        quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        gyroscope=np.zeros(3, dtype=np.float64),
        acceleration=np.zeros(3, dtype=np.float64),
        accuracy=1,
        received_at=3.0,
    )
    state.set_phone(replacement)
    assert shared.sequence == 7
    assert shared.quaternion[0] == pytest.approx(0.1)
    assert state.phone(copy=False) is not shared
    assert state.phone(copy=False).sequence == 8

    state.set_phone(None)
    assert state.phone() is None
    assert state.phone(copy=False) is None


def test_phone_pose_accessors_preserve_copy_isolation_and_allow_shared_publish():
    state = SharedState()
    pose = Pose(
        position=np.array([0.1, 1.2, -0.3], dtype=np.float64),
        rotation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        velocity=np.array([0.2, 0.0, 0.0], dtype=np.float64),
        angular_velocity=np.array([0.0, 0.3, 0.0], dtype=np.float64),
        timestamp=5.0,
        valid=True,
        source="phone",
    )
    state.set_phone_pose(pose)
    assert state._phone_pose is not pose
    copied = state.snapshot(now=5.0).phone_pose
    assert copied is not None and copied is not pose
    assert not np.shares_memory(copied.position, pose.position)
    copied.position[0] = 77.0
    assert pose.position[0] == pytest.approx(0.1)
    assert state.snapshot(now=5.0).phone_pose.position[0] == pytest.approx(0.1)

    state.set_phone_pose(pose, copy=False)
    assert state._phone_pose is pose
    public = state.snapshot(now=5.0).phone_pose
    assert public is not None and public is not pose
    assert not np.shares_memory(public.position, pose.position)
    assert not np.shares_memory(public.rotation, pose.rotation)
    public.position[0] = 123.0
    assert pose.position[0] == pytest.approx(0.1)

    pose.position[0] = 4.0
    assert state.snapshot(now=5.0).phone_pose.position[0] == pytest.approx(4.0)
    assert public.position[0] == pytest.approx(123.0)

    state.set_phone_pose(None)
    assert state._phone_pose is None
    assert state.snapshot(now=5.0).phone_pose is None


def test_composer_snapshot_matches_public_snapshot_with_shared_arrays():
    state = SharedState()
    tracked_pose = _tracked_pose()

    class TrackerObject:
        def pose_at(self, now):
            return tracked_pose

    class Tracker:
        def object_states(self):
            return {1: TrackerObject()}

    state.set_marker_tracker(Tracker())
    state.set_hand_input_options(True, 0.35)
    state.set_hands({"left": hand("left")}, timestamp=6.0)
    state.set_body(
        BodyObservation(
            joints={"hips": np.array([0.0, 1.0, 0.0])},
            rotations={"hips": IDENTITY.copy()},
        ),
        timestamp=6.0,
    )
    state.set_gamepads(
        {int(DeviceId.LEFT): ControllerInput(DeviceId.LEFT, trigger=0.5)},
        names={int(DeviceId.LEFT): "pad"},
        timestamp=6.0,
    )
    state.set_phone(
        PhoneSample(
            sequence=4,
            timestamp=6.0,
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            gyroscope=np.zeros(3),
            acceleration=np.zeros(3),
            accuracy=3,
            received_at=6.0,
        )
    )
    phone_pose = Pose(
        position=np.array([0.0, 1.65, 0.0], dtype=np.float64),
        rotation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        velocity=np.zeros(3, dtype=np.float64),
        angular_velocity=np.zeros(3, dtype=np.float64),
        timestamp=6.0,
        valid=True,
        orientation_only=True,
        source="phone",
    )
    state.set_phone_pose(phone_pose, copy=False)

    public = state.snapshot(now=6.0)
    composer = state._snapshot_for_composer(now=6.0)
    assert public._reuse_tracked_markers is False
    assert composer._reuse_tracked_markers is True
    assert public.phone is not None
    assert composer.phone is None
    assert composer.phone_pose is phone_pose
    assert public.phone_pose is not phone_pose
    assert not np.shares_memory(public.phone_pose.position, phone_pose.position)
    assert public.phone_pose.position.tobytes() == composer.phone_pose.position.tobytes()
    assert public.tracked_objects[1] is tracked_pose
    assert composer.tracked_objects[1] is tracked_pose
    assert composer.markers[1] is not tracked_pose
    assert np.shares_memory(composer.markers[1].position, tracked_pose.position)
    assert composer.markers[1].position.tobytes() == tracked_pose.position.tobytes()
    assert not np.shares_memory(public.markers[1].position, tracked_pose.position)
    assert public.markers[1].position.tobytes() == composer.markers[1].position.tobytes()
    assert set(composer.markers) == set(public.markers) == {1}
    assert public.markers[1].source == composer.markers[1].source == "markers"
    assert public.markers[1].timestamp == pytest.approx(
        composer.markers[1].timestamp
    )
    assert (
        composer.hands[int(DeviceId.LEFT)].position.tobytes()
        == public.hands[int(DeviceId.LEFT)].position.tobytes()
    )
    assert (
        composer.body["hips"].position.tobytes()
        == public.body["hips"].position.tobytes()
    )
    assert (
        composer.hand_inputs[int(DeviceId.LEFT)].trigger
        == pytest.approx(0.8)
    )
    assert composer.gamepads[int(DeviceId.LEFT)].trigger == pytest.approx(0.5)
    assert composer.gamepad_names[int(DeviceId.LEFT)] == "pad"

    # Mutating a public snapshot never leaks back into shared state/tracker.
    public.markers[1].position[0] = 77.0
    public.phone_pose.position[0] = 88.0
    public.phone.quaternion[0] = 99.0
    assert tracked_pose.position[0] == pytest.approx(0.25)
    assert phone_pose.position[0] == pytest.approx(0.0)
    assert state.phone(copy=False).quaternion[0] == pytest.approx(0.0)


def test_tracking_snapshot_copy_preserves_reuse_marker_flag():
    snapshot = TrackingSnapshot(
        markers={1: Pose(position=np.array([0.1, 0.2, 0.3]))},
        _reuse_tracked_markers=True,
    )
    copied = snapshot.copy()
    assert copied._reuse_tracked_markers is True
    assert copied.markers[1] is not snapshot.markers[1]
    assert copied.markers[1].position.tobytes() == snapshot.markers[1].position.tobytes()
    assert TrackingSnapshot(_reuse_tracked_markers=True) == TrackingSnapshot()
    default = TrackingSnapshot()
    assert default._reuse_tracked_markers is False
    assert "_reuse_tracked_markers" not in repr(default)
    assert default.copy()._reuse_tracked_markers is False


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

def test_pose_and_phone_sample_copies_preserve_values_and_dtypes():
    readonly = np.array([0.1, 1.2, -3.4], dtype=np.float64)
    readonly.flags.writeable = False
    noncontiguous = np.arange(6, dtype=np.float64)[::2]
    for source in (
        np.array([0.1, 1.2, -3.4], dtype=np.float64),
        readonly,
        noncontiguous,
        np.asfortranarray(np.array([[0.1, 1.2, -3.4]], dtype=np.float64)),
        np.array([0.1, 1.2, -3.4], dtype=np.float32),
        [0.1, 1.2, -3.4],
    ):
        pose = Pose(
            position=source,
            rotation=IDENTITY,
            velocity=source,
            angular_velocity=source,
        )
        copied = pose.copy()
        expected = np.array(source, dtype=np.float64)
        for original, field in (
            (pose.position, copied.position),
            (pose.velocity, copied.velocity),
            (pose.angular_velocity, copied.angular_velocity),
        ):
            assert field.dtype == np.float64
            assert field.shape == expected.shape
            assert field.strides == expected.strides
            assert field.tobytes() == expected.tobytes()
            assert field is not original
            if isinstance(original, np.ndarray):
                assert not np.shares_memory(field, original)
        assert copied.rotation.tobytes() == IDENTITY.tobytes()
        assert copied.rotation is not pose.rotation
        copied.position[0] = 77.0
        if isinstance(pose.position, np.ndarray):
            assert pose.position.reshape(-1)[0] != 77.0

    sample = PhoneSample(
        sequence=1,
        timestamp=2.0,
        quaternion=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        gyroscope=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        acceleration=[0.0, 0.1, 9.8],
        accuracy=3,
        received_at=2.5,
    )
    sample_copy = sample.copy()
    assert sample_copy.quaternion.dtype == np.float64
    assert sample_copy.quaternion is not sample.quaternion
    assert sample_copy.gyroscope.dtype == np.float32
    assert sample_copy.gyroscope.tobytes() == sample.gyroscope.tobytes()
    assert np.asarray(sample_copy.acceleration).tolist() == pytest.approx(
        [0.0, 0.1, 9.8]
    )
    assert not np.shares_memory(sample_copy.acceleration, sample.acceleration)
    sample_copy.quaternion[0] = 1.0
    assert sample.quaternion[0] == 0.0

    layout = np.asfortranarray(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    layout_sample = PhoneSample(
        sequence=2,
        timestamp=3.0,
        quaternion=layout,
        gyroscope=layout[:, 0],
        acceleration=layout.T,
        accuracy=1,
        received_at=3.5,
    )
    layout_copy = layout_sample.copy()
    assert layout_copy.quaternion.strides == layout.strides
    assert layout_copy.gyroscope.strides == layout_sample.gyroscope.strides
    assert layout_copy.acceleration.strides == layout_sample.acceleration.strides
    assert layout_copy.quaternion.tobytes() == layout.tobytes()
    assert layout_copy.acceleration.tobytes() == layout.T.tobytes()
    layout_copy.acceleration[0, 0] = 99.0
    assert layout.T[0, 0] == 1.0

def test_pose_and_phone_sample_copy_preserve_malformed_field_errors():
    pose = Pose()
    pose.velocity = "bad"  # type: ignore[assignment]
    pose.timestamp = None  # type: ignore[assignment]
    with pytest.raises(ValueError):
        pose.copy()
    pose.velocity = np.zeros(3, dtype=np.float64)
    with pytest.raises(TypeError):
        pose.copy()

    sample = PhoneSample(
        sequence=1,
        timestamp=2.0,
        quaternion=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        gyroscope=np.zeros(3, dtype=np.float64),
        acceleration=np.zeros(3, dtype=np.float64),
        accuracy=3,
        received_at=2.5,
    )
    sample.timestamp = None  # type: ignore[assignment]
    sample.quaternion = "bad"  # type: ignore[assignment]
    with pytest.raises(TypeError):
        sample.copy()
