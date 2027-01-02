import copy
import math
import time

import numpy as np
import pytest

from openvrcardboard.config import TrackingConfig
from openvrcardboard.filters import _finite_vector
from openvrcardboard.fusion import (
    _SCREEN_CONJUGATE_BY_INDEX,
    PREVIEW_STALE_AFTER_S,
    AdaptiveQuaternionFilter,
    ComposedFrame,
    OneEuroFilter,
    OneEuroVec3,
    PhonePoseEstimator,
    PoseComposer,
    PoseSmoother,
    _clock,
    _finite_quaternion,
    _finite_quaternion_components,
    _hold_pose,
    _invalid_copy,
    _normalized_conjugate_components,
    _phone_screen_quaternion_array,
    _phone_screen_quaternion_components,
    _quat_multiply_components,
    _quat_normalize_components,
    _quat_slerp_components,
    _quat_yaw_only_components,
    _relative_rotvec_components,
    _screen_body_omega,
    _screen_body_omega_prepared,
    _screen_rotation_components,
    android_quaternion_to_play,
    apply_local_offset,
    apply_local_rotation,
    build_driver_previews,
    extrapolate_pose,
    pose_is_fresh,
    prediction_horizon_ms,
    screen_rotation_quaternion,
)
from openvrcardboard.mathutil import (
    IDENTITY,
    angle_between,
    conjugate,
    from_axis_angle,
    from_euler_zyx_deg,
    from_rotvec,
    multiply,
    normalize,
    rotate,
    slerp,
    to_euler_zyx_deg,
    to_rotvec,
    yaw_only,
)
from openvrcardboard.protocol import Buttons, ControllerInput, DeviceId
from openvrcardboard.tracking_state import ObjectPose, TrackingState
from openvrcardboard.types import PhoneSample, Pose, TrackingSnapshot


def make_pose(position=(0.0, 0.0, 0.0), rotation=IDENTITY, timestamp=0.0, **kwargs) -> Pose:
    return Pose(
        position=np.array(position, dtype=np.float64),
        rotation=normalize(rotation),
        timestamp=float(timestamp),
        **kwargs,
    )


def make_tracked_object(position, timestamp):
    return ObjectPose(
        position=np.array(position, dtype=np.float64),
        rotation=IDENTITY.copy(),
        velocity=np.zeros(3, dtype=np.float64),
        angular_velocity=np.zeros(3, dtype=np.float64),
        linear_acceleration=np.zeros(3, dtype=np.float64),
        angular_acceleration=np.zeros(3, dtype=np.float64),
        position_sigma=0.003,
        orientation_sigma=math.radians(1.0),
        confidence=0.9,
        state=TrackingState.TRACKING,
        timestamp=float(timestamp),
        capture_time=float(timestamp),
        last_detection_time=float(timestamp),
        measurement_confidence=0.9,
        valid=True,
    )


def world_yaw_phone_quaternion(yaw_deg: float) -> np.ndarray:
    """Android quaternion for an upright phone rotated by ``yaw_deg``."""
    upright = from_axis_angle((1.0, 0.0, 0.0), math.pi / 2.0)
    yaw = from_axis_angle((0.0, 0.0, 1.0), math.radians(yaw_deg))
    return multiply(yaw, upright)


def phone_sample(
    quaternion=IDENTITY,
    gyroscope=(0.0, 0.0, 0.0),
    screen_rotation: int = 0,
    accuracy: int = 3,
) -> PhoneSample:
    return PhoneSample(
        sequence=1,
        timestamp=1.0,
        quaternion=np.asarray(quaternion, dtype=np.float64),
        gyroscope=np.asarray(gyroscope, dtype=np.float64),
        acceleration=np.zeros(3),
        accuracy=accuracy,
        received_at=1.0,
        screen_rotation=screen_rotation,
    )


# ---------------------------------------------------------------------------
# Adaptive prediction horizon
# ---------------------------------------------------------------------------
def test_prediction_horizon_uses_processed_interval_without_capture_age_double_count():
    assert prediction_horizon_ms(0.0, 50.0) == pytest.approx(20.0)
    assert prediction_horizon_ms(20.0, 50.0) == pytest.approx(20.0)
    # Poses are already propagated to the fusion tick, so a large capture age
    # (for example after a tracking stall) must not inflate the horizon.
    assert prediction_horizon_ms(500.0, 50.0) == pytest.approx(20.0)
    assert prediction_horizon_ms(20.0, 50.0, 50.0) == pytest.approx(10.0)
    assert prediction_horizon_ms(20.0, 50.0, 150.0) == pytest.approx(20.0)


def test_prediction_horizon_zero_strength_is_exactly_zero():
    assert prediction_horizon_ms(100.0, 30.0, 0.0) == 0.0
    assert prediction_horizon_ms(100.0, 30.0, -25.0) == 0.0


def test_prediction_horizon_falls_back_to_configured_fps_without_a_measurement():
    assert prediction_horizon_ms(0.0, 0.0, fallback_fps=50.0) == pytest.approx(20.0)
    assert prediction_horizon_ms(10.0, float("nan"), fallback_fps=80.0) == pytest.approx(
        12.5
    )
    assert prediction_horizon_ms(10.0, -5.0, fallback_fps=0.0) == 0.0


def test_prediction_horizon_clamps_invalid_and_extreme_inputs():
    assert prediction_horizon_ms(1e6, 60.0) == pytest.approx(1000.0 / 60.0)
    assert prediction_horizon_ms(-50.0, 60.0) == pytest.approx(1000.0 / 60.0)
    assert prediction_horizon_ms(0.0, 0.001) == pytest.approx(1000.0)
    assert prediction_horizon_ms(float("nan"), float("inf"), fallback_fps=50.0) == (
        pytest.approx(20.0)
    )
    assert prediction_horizon_ms("bad", object(), 100.0, fallback_fps=100.0) == (
        pytest.approx(10.0)
    )


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def test_one_euro_filter_converges_and_ignores_non_finite():
    filter_ = OneEuroFilter(1.0, 0.0)
    for index in range(200):
        value = filter_.filter(2.0, index * 0.01)
    assert value == pytest.approx(2.0, abs=1e-9)
    assert filter_.filter(float("nan"), 3.0) == pytest.approx(2.0)


def test_one_euro_filter_tracks_steps_faster_with_high_cutoff():
    slow = OneEuroFilter(1.0, 0.0)
    fast = OneEuroFilter(20.0, 0.0)
    for index in range(20):
        stamp = index * 0.01
        slow.filter(0.0, stamp)
        fast.filter(0.0, stamp)
    slow_value = slow.filter(1.0, 0.2)
    fast_value = fast.filter(1.0, 0.2)
    assert fast_value > slow_value


def test_one_euro_filter_rejected_duplicate_timestamp_does_not_poison_history():
    baseline = OneEuroFilter(1.0, 5.0)
    with_duplicate = OneEuroFilter(1.0, 5.0)
    for index in range(40):
        stamp = index * 0.01
        baseline.filter(0.0, stamp)
        with_duplicate.filter(0.0, stamp)
    # A same-timestamp outlier must be ignored completely, including its raw
    # value, so it cannot inflate the next derivative and cutoff.
    held = with_duplicate.filter(100.0, 39 * 0.01)
    assert held == pytest.approx(0.0)
    expected = baseline.filter(1.0, 0.4)
    actual = with_duplicate.filter(1.0, 0.4)
    assert actual == pytest.approx(expected)


def test_one_euro_vec3_filters_each_axis():
    filter_ = OneEuroVec3(10.0, 0.0)
    for index in range(5):
        result = filter_.filter((1.0, 2.0, 3.0), index * 0.01)
    assert result == pytest.approx([1.0, 2.0, 3.0])


def test_one_euro_vec3_holds_nonfinite_axes_without_corrupting_others():
    filter_ = OneEuroVec3(10.0, 0.0)
    result = filter_.filter((1.0, 2.0, 3.0), 0.0)
    assert result == pytest.approx([1.0, 2.0, 3.0])

    for bad in (float("nan"), float("inf"), float("-inf")):
        result = filter_.filter((2.0, bad, 4.0), 0.01)
        assert np.all(np.isfinite(result))
        # The valid axes keep tracking the new sample; the bad axis holds.
        assert result[0] > 1.0
        assert result[1] == pytest.approx(2.0)
        assert result[2] > 3.0

    # Malformed input must not zero the vector either.
    malformed = filter_.filter((2.0, float("nan")), 0.02)
    assert malformed == pytest.approx(result)

    # Once finite again, the held axis resumes filtering from its last value.
    resumed = filter_.filter((2.0, 5.0, 4.0), 0.03)
    assert 2.0 < resumed[1] < 5.0
    assert resumed[1] > result[1]


def test_adaptive_quaternion_filter_held_results_do_not_alias_state():
    filter_ = AdaptiveQuaternionFilter(5.0, 0.1)
    target = from_euler_zyx_deg(30.0, 20.0, 10.0)
    filter_.filter(target, 0.0)
    held = filter_.filter(target, 0.0)
    held[:] = 0.0
    assert angle_between(filter_.value, target) < 1e-6
    assert angle_between(filter_.filter(target, 0.01), target) < math.radians(0.5)

    flipped = multiply(from_axis_angle((0.0, 1.0, 0.0), math.pi), target)
    glitch = filter_.filter(flipped, 0.02)
    glitch[:] = 0.0
    recovered = filter_.filter(target, 0.03)
    assert angle_between(recovered, target) < math.radians(0.5)


def test_adaptive_quaternion_filter_preserves_orientation():
    filter_ = AdaptiveQuaternionFilter(5.0, 0.1)
    target = from_euler_zyx_deg(30.0, 20.0, 10.0)
    result = target
    for index in range(10):
        result = filter_.filter(target, index * 0.01)
    assert angle_between(result, target) < math.radians(0.5)


def test_adaptive_quaternion_filter_ignores_invalid_input_before_initialization():
    filter_ = AdaptiveQuaternionFilter(5.0, 0.1)
    assert angle_between(filter_.filter([float("nan"), 0.0, 0.0, 1.0], 0.0), IDENTITY) < 1e-6
    assert angle_between(filter_.filter([0.0, 0.0, 0.0, 0.0], 0.01), IDENTITY) < 1e-6
    assert not filter_.initialized
    target = from_euler_zyx_deg(30.0, 20.0, 10.0)
    assert angle_between(filter_.filter(target, 0.02), target) < 1e-6
    assert filter_.initialized


def test_adaptive_quaternion_filter_holds_last_orientation_on_invalid_input():
    filter_ = AdaptiveQuaternionFilter(5.0, 0.1)
    target = from_euler_zyx_deg(30.0, 20.0, 10.0)
    result = filter_.filter(target, 0.0)
    assert angle_between(result, target) < 1e-6

    invalid_inputs = (
        [float("nan"), 0.0, 0.0, 1.0],
        [float("inf"), 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0],
        None,
    )
    for index, invalid in enumerate(invalid_inputs, start=1):
        held = filter_.filter(invalid, 0.01 * index)
        assert angle_between(held, result) < 1e-6
        assert filter_.initialized

    # The filter resumes normally; invalid samples did not pull it to identity.
    resumed = filter_.filter(target, 0.2)
    assert angle_between(resumed, target) < math.radians(0.5)


def test_adaptive_quaternion_filter_holds_a_single_frame_glitch():
    filter_ = AdaptiveQuaternionFilter(5.0, 0.1)
    target = from_euler_zyx_deg(30.0, 20.0, 10.0)
    flipped = multiply(from_axis_angle((0.0, 1.0, 0.0), math.pi), target)
    result = target
    for index in range(10):
        result = filter_.filter(target, index * 0.01)
    assert angle_between(result, target) < math.radians(0.5)

    # A one-frame 180 degree jump must be held, never chased with a raised
    # alpha; the next normal sample is accepted immediately afterwards.
    held = filter_.filter(flipped, 0.10)
    assert angle_between(held, result) < 1e-6
    recovered = filter_.filter(target, 0.11)
    assert angle_between(recovered, target) < math.radians(0.5)


def test_adaptive_quaternion_filter_accepts_a_consistent_teleport():
    filter_ = AdaptiveQuaternionFilter(5.0, 0.1)
    target = from_euler_zyx_deg(30.0, 20.0, 10.0)
    flipped = multiply(from_axis_angle((0.0, 1.0, 0.0), math.pi), target)
    filter_.filter(target, 0.0)
    filter_.filter(target, 0.01)
    first = filter_.filter(flipped, 0.02)
    second = filter_.filter(flipped, 0.03)
    assert angle_between(first, target) < 1e-6
    assert angle_between(second, target) < 1e-6
    accepted = filter_.filter(flipped, 0.04)
    assert angle_between(accepted, flipped) < 1e-6



def test_pose_smoother_derives_world_angular_velocity():
    smoother = PoseSmoother(10.0, 0.0, 20.0, 0.0)
    rotation = IDENTITY
    result = make_pose()
    for index in range(51):
        timestamp = index * 0.01
        rotation = from_axis_angle((0.0, 1.0, 0.0), math.radians(90.0) * index / 50.0)
        result = smoother.update(make_pose(rotation=rotation, timestamp=timestamp), timestamp)
    assert result.angular_velocity[1] == pytest.approx(math.pi, abs=0.1)
    assert abs(result.angular_velocity[0]) < 0.1
    assert abs(result.angular_velocity[2]) < 0.1


def test_pose_smoother_computes_world_angular_velocity_without_frame_error():
    smoother = PoseSmoother(10.0, 0.0, 0.0, 0.0)
    previous = from_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0)
    local_step = from_axis_angle((1.0, 0.0, 0.0), math.radians(30.0))
    current = multiply(previous, local_step)
    smoother.update(make_pose(rotation=previous, timestamp=10.0), 10.0)
    result = smoother.update(
        make_pose(rotation=current, timestamp=10.01), 10.01
    )
    expected = to_rotvec(multiply(current, conjugate(previous))) / 0.01
    assert result.angular_velocity == pytest.approx(expected, abs=1e-6)


def test_pose_smoother_restarts_after_long_gap():
    smoother = PoseSmoother()
    smoother.update(make_pose(position=(0, 0, 0), timestamp=0.0), 0.0)
    result = smoother.update(make_pose(position=(5, 0, 0), timestamp=2.0), 2.0)
    assert result.position == pytest.approx([5.0, 0.0, 0.0])


def test_pose_smoother_holds_last_pose_on_corrupt_samples():
    smoother = PoseSmoother(10.0, 0.0, 20.0, 0.0)
    target = from_euler_zyx_deg(20.0, 10.0, 5.0)
    first = smoother.update(
        Pose(
            position=np.array([0.5, 1.5, -0.2]),
            rotation=target,
            timestamp=10.0,
        ),
        10.0,
    )
    assert first.position == pytest.approx([0.5, 1.5, -0.2])

    for index, (position, rotation) in enumerate(
        (
            ((float("nan"), 1.5, -0.2), target),
            ((0.5, 1.5, -0.2), (float("nan"), 0.0, 0.0, 1.0)),
            ((0.5, float("inf"), -0.2), (0.0, 0.0, 0.0, 0.0)),
        ),
        start=1,
    ):
        held = smoother.update(
            Pose(
                position=np.array(position, dtype=np.float64),
                rotation=np.array(rotation, dtype=np.float64),
                timestamp=10.0 + index * 0.01,
            ),
            10.0 + index * 0.01,
        )
        assert held.position == pytest.approx(first.position)
        assert angle_between(held.rotation, first.rotation) < 1e-6
        assert held.timestamp == pytest.approx(10.0 + index * 0.01)

    # Valid measurements resume from the held state with no poisoned filter.
    resumed = smoother.update(
        Pose(
            position=np.array([0.6, 1.5, -0.2]),
            rotation=target,
            timestamp=10.04,
        ),
        10.04,
    )
    assert 0.5 < resumed.position[0] < 0.6
    assert angle_between(resumed.rotation, target) < math.radians(1.0)


def test_pose_smoother_does_not_initialize_from_corrupt_pose():
    smoother = PoseSmoother()
    corrupt = Pose(
        position=np.array([float("nan"), float("nan"), float("nan")]),
        rotation=np.array([float("nan"), 0.0, 0.0, 1.0]),
        timestamp=1.0,
    )
    rejected = smoother.update(corrupt, 1.0)
    assert not rejected.valid
    assert np.all(np.isfinite(rejected.position))
    assert np.all(np.isfinite(rejected.rotation))
    assert not smoother.initialized

    target = from_euler_zyx_deg(15.0, 5.0, 0.0)
    initialized = smoother.update(
        Pose(
            position=np.array([0.2, 1.6, -0.3]),
            rotation=target,
            timestamp=2.0,
        ),
        2.0,
    )
    assert smoother.initialized
    assert initialized.valid
    assert initialized.position == pytest.approx([0.2, 1.6, -0.3])
    assert angle_between(initialized.rotation, target) < 1e-6


# ---------------------------------------------------------------------------
# Phone pose estimation
# ---------------------------------------------------------------------------
def test_android_upright_phone_maps_to_identity_play_rotation():
    quaternion = world_yaw_phone_quaternion(0.0)
    result = android_quaternion_to_play(quaternion)
    assert angle_between(result, IDENTITY) < 1e-6


def test_phone_estimator_recenters_initial_heading():
    estimator = PhonePoseEstimator(recenter_on_start=True)
    pose = estimator.update(phone_sample(world_yaw_phone_quaternion(35.0)), now=10.0)
    assert pose is not None
    assert pose.orientation_only
    assert angle_between(pose.rotation, IDENTITY) < 1e-6
    assert pose.position == pytest.approx([0.0, 1.65, 0.0])


def test_phone_estimator_keeps_relative_yaw_after_recenter():
    estimator = PhonePoseEstimator(recenter_on_start=True)
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    pose = estimator.update(phone_sample(world_yaw_phone_quaternion(45.0)), now=10.01)
    yaw, pitch, roll = to_euler_zyx_deg(pose.rotation)
    assert yaw == pytest.approx(45.0, abs=0.5)
    assert pitch == pytest.approx(0.0, abs=0.5)
    assert roll == pytest.approx(0.0, abs=0.5)


def test_phone_estimator_applies_screen_rotation():
    estimator = PhonePoseEstimator(recenter_on_start=True)
    estimator.update(phone_sample(screen_rotation=0), now=10.0)
    pose = estimator.update(phone_sample(screen_rotation=1), now=10.01)
    _, _, roll = to_euler_zyx_deg(pose.rotation)
    assert abs(roll) == pytest.approx(90.0, abs=1.0)


def test_phone_estimator_recenter_removes_relative_rotation():
    estimator = PhonePoseEstimator(recenter_on_start=True)
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    estimator.update(phone_sample(world_yaw_phone_quaternion(60.0)), now=10.01)
    estimator.recenter(now=10.02)
    pose = estimator.update(phone_sample(world_yaw_phone_quaternion(60.0)), now=10.03)
    assert angle_between(pose.rotation, IDENTITY) < 1e-6


def test_phone_estimator_predicts_with_gyroscope():
    estimator = PhonePoseEstimator(recenter_on_start=True, max_prediction_ms=20)
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    estimator.update(
        phone_sample(world_yaw_phone_quaternion(0.0), gyroscope=(0.0, 0.0, 2.0)),
        now=10.01,
    )
    pose = estimator.pose(now=10.03)
    _, _, roll = to_euler_zyx_deg(pose.rotation)
    assert abs(roll) == pytest.approx(math.degrees(0.04), abs=0.5)


def test_phone_estimator_marks_stale_pose_invalid():
    estimator = PhonePoseEstimator(recenter_on_start=True, timeout_s=0.2)
    estimator.update(phone_sample(), now=10.0)
    pose = estimator.pose(now=10.5)
    assert pose is not None
    assert not pose.valid


def test_phone_estimator_stale_pose_does_not_extrapolate_once():
    estimator = PhonePoseEstimator(
        recenter_on_start=True, max_prediction_ms=100, timeout_s=1.0
    )
    estimator.update(
        phone_sample(world_yaw_phone_quaternion(0.0), gyroscope=(0.0, 0.0, 2.0)),
        now=10.0,
    )
    first = estimator.pose(now=10.13)
    second = estimator.pose(now=10.2)
    assert first is not None and second is not None
    assert not first.valid
    assert angle_between(first.rotation, IDENTITY) < 1e-9
    assert angle_between(second.rotation, first.rotation) < 1e-9
    assert np.linalg.norm(first.angular_velocity) == pytest.approx(0.0)


def test_phone_estimator_align_to_places_current_heading():
    estimator = PhonePoseEstimator(recenter_on_start=True)
    estimator.update(phone_sample(world_yaw_phone_quaternion(10.0)), now=10.0)
    target = from_euler_zyx_deg(90.0, 0.0, 0.0)
    estimator.align_to(target, now=10.01)
    pose = estimator.update(phone_sample(world_yaw_phone_quaternion(10.0)), now=10.02)
    assert angle_between(pose.rotation, target) < 1e-6


def test_phone_estimator_marker_alignment_blends_yaw_only():
    estimator = PhonePoseEstimator(recenter_on_start=True, marker_blend_tau_s=0.0)
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    marker = from_euler_zyx_deg(30.0, 12.0, -7.0)
    aligned = estimator.align_to_marker_orientation(marker, now=10.01)
    yaw, pitch, roll = to_euler_zyx_deg(aligned)
    assert yaw == pytest.approx(30.0, abs=1.0)
    # The phone's gravity-aligned pitch and roll survive the yaw correction.
    assert pitch == pytest.approx(0.0, abs=0.5)
    assert roll == pytest.approx(0.0, abs=0.5)


def test_phone_estimator_marker_alignment_ignores_duplicate_timestamp():
    estimator = PhonePoseEstimator(
        recenter_on_start=True, marker_blend_tau_s=0.5
    )
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    first = estimator.align_to_marker_orientation(
        from_euler_zyx_deg(40.0, 0.0, 0.0), now=10.01
    )
    duplicate = estimator.align_to_marker_orientation(
        from_euler_zyx_deg(80.0, 0.0, 0.0), now=10.01
    )
    assert first is not None and duplicate is not None
    assert to_euler_zyx_deg(duplicate)[0] == pytest.approx(
        to_euler_zyx_deg(first)[0], abs=0.1
    )
    # Backward timestamps must not move the blend clock backwards either.
    backward = estimator.align_to_marker_orientation(
        from_euler_zyx_deg(80.0, 0.0, 0.0), now=10.005
    )
    assert backward is not None
    assert to_euler_zyx_deg(backward)[0] == pytest.approx(
        to_euler_zyx_deg(first)[0], abs=0.1
    )


def test_phone_estimator_marker_alignment_reuses_buffers_without_aliasing_outputs():
    estimator = PhonePoseEstimator(
        recenter_on_start=True, max_prediction_ms=50, marker_blend_tau_s=0.0
    )
    estimator.update(
        phone_sample(
            world_yaw_phone_quaternion(10.0), gyroscope=(0.2, 0.1, 0.3)
        ),
        now=10.0,
    )
    marker = from_euler_zyx_deg(30.0, 5.0, -2.0)
    first = estimator.align_to_marker_orientation(marker, now=10.01)
    assert first is not None
    assert estimator._reference_base is not None
    reference_base = estimator._reference_base.copy()
    assert not np.shares_memory(first, estimator._base_rotation)
    assert not np.shares_memory(first, estimator._reference)
    assert not np.shares_memory(first, estimator._marker_correction)
    assert not np.shares_memory(estimator._reference, estimator._reference_base)
    assert not np.shares_memory(estimator._reference, estimator._marker_correction)
    assert not np.shares_memory(estimator._base_rotation, estimator._last_q_screen)

    first_copy = first.copy()
    second = estimator.align_to_marker_orientation(
        from_euler_zyx_deg(-20.0, 0.0, 0.0), now=10.02
    )
    assert second is not None
    assert first.tobytes() == first_copy.tobytes()
    assert estimator._reference_base.tobytes() == reference_base.tobytes()
    assert not np.shares_memory(second, estimator._base_rotation)


def test_phone_estimator_marker_alignment_predicts_between_samples():
    estimator = PhonePoseEstimator(
        recenter_on_start=True, max_prediction_ms=50, marker_blend_tau_s=0.0
    )
    estimator.update(
        phone_sample(world_yaw_phone_quaternion(0.0), gyroscope=(0.0, 0.0, 2.0)),
        now=10.0,
    )
    aligned = estimator.align_to_marker_orientation(IDENTITY, now=10.02)
    _, _, roll = to_euler_zyx_deg(aligned)
    assert abs(roll) == pytest.approx(math.degrees(0.04), abs=0.5)


def test_phone_estimator_rejects_corrupt_marker_and_nonfinite_clock():
    estimator = PhonePoseEstimator(
        recenter_on_start=True, max_prediction_ms=50, marker_blend_tau_s=0.0
    )
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    target = from_euler_zyx_deg(30.0, 0.0, 0.0)
    aligned = estimator.align_to_marker_orientation(target, now=10.01)
    assert aligned is not None
    yaw, _, _ = to_euler_zyx_deg(aligned)
    assert yaw == pytest.approx(30.0, abs=0.5)

    # A corrupt marker must not normalize to identity and erase the alignment.
    assert (
        estimator.align_to_marker_orientation(
            [float("nan"), 0.0, 0.0, 1.0], now=10.02
        )
        is None
    )
    pose = estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.03)
    yaw, _, _ = to_euler_zyx_deg(pose.rotation)
    assert yaw == pytest.approx(30.0, abs=0.5)

    # Non-finite clock arguments must not poison stored timestamps.
    corrupt_pose = estimator.pose(now=float("nan"))
    assert corrupt_pose is not None
    assert math.isfinite(corrupt_pose.timestamp)
    estimator.align_to([float("nan"), 0.0, 0.0, 1.0], now=10.04)
    pose = estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.05)
    yaw, _, _ = to_euler_zyx_deg(pose.rotation)
    assert yaw == pytest.approx(30.0, abs=0.5)

    estimator.recenter(now=float("nan"))
    assert math.isfinite(estimator.pose().timestamp)
    estimator.align_to(IDENTITY, now=float("nan"))
    assert math.isfinite(estimator.pose().timestamp)


def test_phone_estimator_rejects_malformed_samples_and_clock_values():
    estimator = PhonePoseEstimator(recenter_on_start=True)
    initial = estimator.update(phone_sample(world_yaw_phone_quaternion(20.0)), now=10.0)
    assert initial is not None
    for bad_quaternion in (
        np.array([0.0, 0.0, 1.0]),
        "not-a-quaternion",
        np.full(4, np.nan),
    ):
        corrupt = phone_sample()
        corrupt.quaternion = bad_quaternion  # type: ignore[assignment]
        assert estimator.update(corrupt, now=10.01) is initial

    sample = phone_sample(world_yaw_phone_quaternion(20.0))
    sample.screen_rotation = "bad"  # type: ignore[assignment]
    sample.timestamp = "bad"  # type: ignore[assignment]
    updated = estimator.update(sample, now="bad")  # type: ignore[arg-type]
    assert updated is not None
    assert math.isfinite(updated.timestamp)
    assert angle_between(updated.rotation, initial.rotation) < 1e-6
    pose = estimator.pose(now="bad")  # type: ignore[arg-type]
    assert pose is not None and math.isfinite(pose.timestamp)
    estimator.recenter(now="bad")  # type: ignore[arg-type]
    estimator.align_to(IDENTITY, now="bad")  # type: ignore[arg-type]
    assert estimator.align_to_marker_orientation(
        IDENTITY, now="bad"  # type: ignore[arg-type]
    ) is not None
    assert math.isfinite(estimator.pose(now=10.02).timestamp)


def test_composer_sanitizes_invalid_clock_value():
    composer = PoseComposer(TrackingConfig(hmd_source="manual"))
    frame = composer.update(TrackingSnapshot(), now="bad")  # type: ignore[arg-type]
    assert frame.hmd is not None
    assert math.isfinite(frame.hmd.timestamp)


def test_phone_estimator_marker_alignment_stays_locked_across_ticks():
    estimator = PhonePoseEstimator(recenter_on_start=True, marker_blend_tau_s=0.0)
    estimator.update(phone_sample(world_yaw_phone_quaternion(0.0)), now=10.0)
    marker = from_euler_zyx_deg(40.0, 0.0, 0.0)
    aligned = None
    for tick in range(10):
        aligned = estimator.align_to_marker_orientation(
            marker, now=10.01 + 0.01 * tick
        )
    assert aligned is not None
    yaw, _, _ = to_euler_zyx_deg(aligned)
    assert yaw == pytest.approx(40.0, abs=0.1)


def _reference_finite_quaternion(value):
    try:
        raw = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    if raw.size < 4:
        return None
    raw = raw[:4]
    if not np.all(np.isfinite(raw)):
        return None
    length = float(np.linalg.norm(raw))
    if not math.isfinite(length) or length < 1e-12:
        return None
    return raw / length


def test_finite_quaternion_helpers_match_reference_bit_for_bit():
    rng = np.random.default_rng(20261229)
    cases = [
        None,
        [],
        np.zeros(4, dtype=np.float64),
        np.array([np.nan, 0.0, 0.0, 1.0], dtype=np.float64),
        np.array([np.inf, 0.0, 0.0, 1.0], dtype=np.float64),
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
        (1.0, 2.0, 3.0, 4.0),
        [0.0, 0.0, 0.0, 2.0, 99.0],
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        "not-a-quaternion",
        5,
        [10**400, 0.0, 0.0, 1.0],
    ]
    for scale in (1e-15, 1e-6, 1.0, 1e6, 1e20):
        for _ in range(20):
            cases.append(rng.standard_normal(4) * scale)

    for value in cases:
        expected = _reference_finite_quaternion(value)
        components = _finite_quaternion_components(value)
        actual = _finite_quaternion(value)
        if expected is None:
            assert components is None
            assert actual is None
            continue
        assert len(components) == 4
        assert np.array(components, dtype=np.float64).tobytes() == expected.tobytes()
        assert actual is not None
        assert actual.dtype == np.float64
        assert actual.tobytes() == expected.tobytes()
        assert not np.shares_memory(actual, np.asarray(value))


def test_finite_quaternion_components_strided_views_and_extremes_match_reference():
    base = np.array(
        [0.5, -1.25, 0.75, 2.0, 3.0, -0.125, 0.625, 1.5], dtype=np.float64
    )
    views = [
        base[::2],
        base[1::2],
        base[::-2],
        np.asfortranarray(base[:4]).reshape(1, 4)[0],
    ]
    for view in views:
        assert not view.flags.c_contiguous or view is views[-1]
        expected = _reference_finite_quaternion(view)
        components = _finite_quaternion_components(view)
        assert components is not None
        assert expected is not None
        assert (
            np.array(components, dtype=np.float64).tobytes()
            == expected.tobytes()
        )
    with np.errstate(over="ignore", invalid="ignore"):
        for scale in (1e-200, 1e-13, 1e-12, 1e-11, 1.0, 1e154, 1e155, 1e200):
            raw = np.array([1.0, -2.0, 0.5, 0.75], dtype=np.float64) * scale
            expected = _reference_finite_quaternion(raw)
            components = _finite_quaternion_components(raw)
            if expected is None:
                assert components is None
            else:
                assert components is not None
                assert (
                    np.array(components, dtype=np.float64).tobytes()
                    == expected.tobytes()
                )


def test_quat_slerp_components_near_threshold_and_edges_match_reference():
    rng = np.random.default_rng(20261230)
    a = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    threshold = math.acos(0.9995)
    b_cases = [
        a.copy(),
        np.array([0.0, math.sin(threshold), 0.0, math.cos(threshold)]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        -a,
        np.zeros(4, dtype=np.float64),
        np.array([np.nan, 0.0, 0.0, 1.0], dtype=np.float64),
    ]
    for delta in (
        -1e-6,
        -2e-9,
        -5e-10,
        -1e-10,
        -1e-12,
        0.0,
        1e-12,
        1e-10,
        5e-10,
        2e-9,
        1e-6,
    ):
        angle = threshold + delta
        b_cases.append(
            normalize(
                np.array(
                    [0.0, math.sin(angle), 0.0, math.cos(angle)],
                    dtype=np.float64,
                )
            )
        )
        b_cases.append(
            normalize(
                np.array(
                    [0.0, -math.sin(angle), 0.0, -math.cos(angle)],
                    dtype=np.float64,
                )
            )
        )
    for _ in range(40):
        qa = rng.standard_normal(4)
        qb = rng.standard_normal(4)
        b_cases.append(qa)
        b_cases.append(qb)
    pairs = [(a, b) for b in b_cases]
    pairs.extend(
        (
            (b_cases[2], b_cases[3]),
            (b_cases[-2], b_cases[-1]),
            (np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])),
        )
    )
    for qa, qb in pairs:
        for t in (-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, float("nan")):
            expected = slerp(qa, qb, t)
            actual = np.array(
                _quat_slerp_components(
                    tuple(float(value) for value in qa),
                    tuple(float(value) for value in qb),
                    t,
                ),
                dtype=np.float64,
            )
            assert actual.tobytes() == expected.tobytes()


def test_phone_screen_conversion_helpers_match_mathutil_bit_for_bit():
    rng = np.random.default_rng(20261231)
    rotations = [
        0,
        1,
        2,
        3,
        -1,
        4,
        7,
        1.9,
        3.9,
        True,
        "bad",
        None,
        float("nan"),
        float("inf"),
    ]
    quaternions = [
        np.zeros(4, dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 2.0], dtype=np.float64),
        np.array([np.nan, 0.0, 0.0, 1.0], dtype=np.float64),
        np.array([np.inf, 0.0, 0.0, 1.0], dtype=np.float64),
        IDENTITY,
    ]
    for scale in (1e-13, 1e-6, 1.0, 1e6, 1e150):
        for _ in range(10):
            quaternions.append(rng.standard_normal(4) * scale)
    for rotation in rotations:
        screen = screen_rotation_quaternion(rotation)
        screen_components = _screen_rotation_components(rotation)
        assert (
            np.array(screen_components, dtype=np.float64).tobytes()
            == screen.tobytes()
        )
        for quaternion in quaternions:
            expected = multiply(
                android_quaternion_to_play(quaternion), screen
            )
            actual = np.array(
                _phone_screen_quaternion_components(
                    tuple(float(value) for value in quaternion),
                    screen_components,
                ),
                dtype=np.float64,
            )
            assert actual.tobytes() == expected.tobytes()

    gyro_base = np.array(
        [0.1, 9.0, -0.2, 8.0, 0.3, 7.0], dtype=np.float64
    )
    gyroscopes = [
        np.zeros(3, dtype=np.float64),
        np.array([0.01, -0.02, 0.1], dtype=np.float64),
        gyro_base[::2],
        np.array([1e-150, -1e-150, 5e-151], dtype=np.float64),
        np.array([1e6, -2e6, 3e6], dtype=np.float64),
    ]
    for rotation in rotations:
        screen = screen_rotation_quaternion(rotation)
        for gyro in gyroscopes:
            expected = rotate(conjugate(screen), gyro)
            actual = _screen_body_omega(
                _screen_rotation_components(rotation), gyro
            )
            assert actual.dtype == np.float64
            assert actual.tobytes() == expected.tobytes()


def _reference_phone_update(state, sample, now, neutral_position, recenter_on_start):
    quaternion = _finite_quaternion(sample.quaternion)
    if quaternion is None:
        return state["last_pose"]
    q_play = android_quaternion_to_play(quaternion)
    screen_rotation = screen_rotation_quaternion(sample.screen_rotation)
    q_screen = multiply(q_play, screen_rotation)
    state["last_sample"] = sample
    state["last_q_screen"] = q_screen
    if state["reference"] is None:
        if state["recenter_pending"] or recenter_on_start:
            state["reference"] = q_screen.copy()
            state["reference_base"] = state["reference"].copy()
            state["recenter_pending"] = False
    elif state["recenter_pending"]:
        state["reference"] = q_screen.copy()
        state["reference_base"] = state["reference"].copy()
        state["recenter_pending"] = False
    q_relative = (
        multiply(conjugate(state["reference"]), q_screen)
        if state["reference"] is not None
        else q_screen.copy()
    )
    gyroscope = _finite_vector(sample.gyroscope, 3)
    body_omega = rotate(conjugate(screen_rotation), gyroscope)
    if (
        float(np.linalg.norm(body_omega)) < 1e-5
        and state["base_rotation"] is not None
    ):
        dt = now - state["base_timestamp"]
        if 0.0 < dt < 0.5:
            body_omega = (
                to_rotvec(
                    multiply(conjugate(state["base_rotation"]), q_relative)
                )
                / dt
            )
    try:
        rate_stamp = float(sample.timestamp)
    except (TypeError, ValueError, OverflowError):
        rate_stamp = float("nan")
    if math.isfinite(rate_stamp) and rate_stamp > 0.0:
        if state["last_sample_time"] > 0.0:
            delta = rate_stamp - state["last_sample_time"]
            if 1e-4 < delta < 1.0:
                instant = 1.0 / delta
                state["rate_hz"] = (
                    instant
                    if state["rate_hz"] <= 0.0
                    else 0.9 * state["rate_hz"] + 0.1 * instant
                )
        state["last_sample_time"] = rate_stamp
    state["base_rotation"] = q_relative.copy()
    state["base_timestamp"] = now
    state["sample_timestamp"] = now
    state["body_angular_velocity"] = body_omega
    pose = Pose(
        position=neutral_position.copy(),
        rotation=normalize(q_relative),
        velocity=np.zeros(3, dtype=np.float64),
        angular_velocity=rotate(q_relative, body_omega),
        timestamp=float(now),
        valid=True,
        orientation_only=True,
        source="phone",
    )
    state["last_pose"] = pose
    return pose


@pytest.mark.parametrize("recenter_on_start", (True, False))
def test_phone_estimator_update_and_state_match_legacy_formulas(recenter_on_start):
    estimator = PhonePoseEstimator(
        neutral_position=(0.2, 1.7, -0.3),
        recenter_on_start=recenter_on_start,
    )
    state = {
        "reference": None,
        "reference_base": None,
        "recenter_pending": recenter_on_start,
        "last_sample": None,
        "last_q_screen": None,
        "base_rotation": None,
        "base_timestamp": 0.0,
        "sample_timestamp": 0.0,
        "body_angular_velocity": np.zeros(3, dtype=np.float64),
        "last_pose": None,
        "rate_hz": 0.0,
        "last_sample_time": 0.0,
    }
    samples = []
    for index in range(18):
        screen_rotation = (0, 1, 2, 3, "bad", 1, 0)[index % 7]
        yaw = 20.0 + index * 1.7
        gyro = (
            (0.0, 0.0, 0.0)
            if index % 5 == 0
            else (0.03 * (index + 1), -0.02, 0.15)
        )
        sample = phone_sample(
            world_yaw_phone_quaternion(yaw),
            gyroscope=gyro,
            screen_rotation=screen_rotation,
        )
        sample.sequence = index + 1
        sample.timestamp = (
            "bad" if index == 9 else 10.0 + index * (1.0 / 240.0)
        )
        sample.received_at = 10.0 + index * (1.0 / 240.0)
        samples.append(sample)
    samples.insert(
        6,
        phone_sample(
            np.array([np.nan, 0.0, 0.0, 1.0]), screen_rotation=0
        ),
    )
    samples[6].timestamp = 10.02

    now = 10.0
    for sample in samples:
        now += 1.0 / 240.0
        expected = _reference_phone_update(
            state, sample, now, estimator.neutral_position, recenter_on_start
        )
        actual = estimator.update(sample, now=now)
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert actual.rotation.tobytes() == expected.rotation.tobytes()
            assert (
                actual.angular_velocity.tobytes()
                == expected.angular_velocity.tobytes()
            )
            assert actual.position.tobytes() == expected.position.tobytes()
            assert actual.velocity.tobytes() == expected.velocity.tobytes()
            assert actual.timestamp == expected.timestamp
            assert actual.valid is expected.valid
            assert actual.orientation_only is expected.orientation_only
            assert actual.source == expected.source
        assert estimator._last_sample is state["last_sample"]
        assert estimator._last_q_screen is not None
        assert (
            estimator._last_q_screen.tobytes()
            == state["last_q_screen"].tobytes()
        )
        assert estimator._base_rotation is not None
        assert (
            estimator._base_rotation.tobytes()
            == state["base_rotation"].tobytes()
        )
        assert estimator._base_timestamp == state["base_timestamp"]
        assert estimator._sample_timestamp == state["sample_timestamp"]
        assert (
            estimator._body_angular_velocity.tobytes()
            == state["body_angular_velocity"].tobytes()
        )
        assert estimator._rate_hz == state["rate_hz"]
        assert estimator._last_sample_time == state["last_sample_time"]
        for key, attr in (
            ("reference", "_reference"),
            ("reference_base", "_reference_base"),
        ):
            expected_array = state[key]
            actual_array = getattr(estimator, attr)
            if expected_array is None:
                assert actual_array is None
            else:
                assert actual_array is not None
                assert actual_array.tobytes() == expected_array.tobytes()
        assert estimator._recenter_pending is state["recenter_pending"]


def test_quaternion_component_helpers_match_mathutil_bit_for_bit():
    rng = np.random.default_rng(4321)
    samples = [
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        IDENTITY,
        from_euler_zyx_deg(25.0, -12.0, 7.0),
    ]
    for _ in range(60):
        q = rng.standard_normal(4)
        samples.append(q / np.linalg.norm(q))

    for q in samples:
        x, y, z, w = (float(value) for value in q)
        expected_normalize = normalize(q)
        assert (
            np.array(_quat_normalize_components(x, y, z, w)).tobytes()
            == expected_normalize.tobytes()
        )
        expected_yaw = yaw_only(q)
        assert (
            np.array(_quat_yaw_only_components(x, y, z, w)).tobytes()
            == expected_yaw.tobytes()
        )

    for index in range(80):
        qa = samples[index % len(samples)]
        qb = samples[(index * 7 + 1) % len(samples)]
        if index % 13 == 0:
            qb = -qa
        elif index % 17 == 0:
            qb = qa
        ax, ay, az, aw = (float(value) for value in qa)
        bx, by, bz, bw = (float(value) for value in qb)
        expected_multiply = multiply(qa, qb)
        assert (
            np.array(
                _quat_multiply_components(ax, ay, az, aw, bx, by, bz, bw)
            ).tobytes()
            == expected_multiply.tobytes()
        )
        for t in (-0.25, 0.0, 0.37, 1.0, 1.25):
            expected_slerp = slerp(qa, qb, t)
            actual_slerp = np.array(
                _quat_slerp_components((ax, ay, az, aw), (bx, by, bz, bw), t)
            )
            assert actual_slerp.tobytes() == expected_slerp.tobytes()


def test_phone_estimator_predict_and_build_pose_match_mathutil_bit_for_bit():
    estimator = PhonePoseEstimator(neutral_position=(0.2, 1.7, -0.3))
    estimator._body_angular_velocity = np.array([0.7, -0.4, 0.9], dtype=np.float64)
    rotations = [
        np.array([0.36, -0.48, 0.6, 0.52], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.36, -0.48, 0.6, 0.52], dtype=np.float32),
        [0.25, 0.5, -0.25, 0.75],
    ]
    omegas = [
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.3, -0.2, 0.5], dtype=np.float64),
        np.array([0.3, -0.2, 0.5], dtype=np.float32),
        np.array([1e-10, 0.0, 0.0], dtype=np.float64),
    ]
    for rotation in rotations:
        for omega in omegas:
            for seconds in (-0.05, 0.0, 0.0875, 0.25):
                expected = rotation.copy()
                if (
                    seconds > 0.0
                    and float(np.linalg.norm(omega)) >= 1e-8
                ):
                    expected = normalize(
                        multiply(rotation, from_rotvec(omega * seconds))
                    )
                result = estimator._predict(rotation, omega, seconds)
                if isinstance(expected, np.ndarray):
                    assert isinstance(result, np.ndarray)
                    assert result.dtype == expected.dtype
                    assert result.tobytes() == expected.tobytes()
                else:
                    assert result == expected

        expected_rotation = normalize(rotation)
        expected_angular_velocity = rotate(rotation, estimator._body_angular_velocity)
        pose = estimator._build_pose(rotation, 12.5, True)
        assert pose.rotation.tobytes() == expected_rotation.tobytes()
        assert (
            pose.angular_velocity.tobytes() == expected_angular_velocity.tobytes()
        )
        assert pose.position.tobytes() == estimator.neutral_position.tobytes()
        assert pose.velocity.tobytes() == np.zeros(3, dtype=np.float64).tobytes()
        assert pose.timestamp == pytest.approx(12.5)
        assert pose.valid is True
        assert pose.orientation_only is True
        assert pose.source == "phone"


@pytest.mark.parametrize("blend_tau", (0.0, 0.35))
def test_phone_estimator_marker_alignment_matches_mathutil_reference(blend_tau):
    estimator = PhonePoseEstimator(
        recenter_on_start=True, marker_blend_tau_s=blend_tau, max_prediction_ms=50
    )
    estimator.update(
        phone_sample(
            world_yaw_phone_quaternion(25.0), gyroscope=(0.1, 0.2, 0.3)
        ),
        now=10.0,
    )
    reference = estimator._reference.copy()
    reference_base = (
        estimator._reference_base.copy()
        if estimator._reference_base is not None
        else None
    )
    correction = estimator._marker_correction.copy()
    update_time = estimator._marker_update_time
    initialized = estimator._marker_initialized
    last_q = estimator._last_q_screen.copy()
    body_omega = estimator._body_angular_velocity.copy()
    sample_stamp = (
        estimator._sample_timestamp
        if estimator._sample_timestamp > 0.0
        else estimator._base_timestamp
    )
    markers = (
        from_euler_zyx_deg(40.0, 8.0, -4.0),
        np.array([0.3, -0.2, 0.1, 0.9], dtype=np.float64),
        from_euler_zyx_deg(-55.0, 0.0, 0.0),
    )
    schedule = (10.02, 10.02, 10.06, 10.11)
    for index, now in enumerate(schedule):
        marker_rotation = markers[index % len(markers)]
        marker = _finite_quaternion(marker_rotation)
        base = reference_base if reference_base is not None else reference
        raw_phone = normalize(multiply(conjugate(base), last_q))
        target = yaw_only(multiply(marker, conjugate(raw_phone)))
        if blend_tau <= 1e-6:
            correction = target
            initialized = True
            update_time = now
        else:
            dt = now - update_time
            if not initialized:
                alpha = 1.0
            elif dt <= 0.0:
                alpha = 0.0
            elif dt > 1.0:
                alpha = 1.0
            else:
                alpha = 1.0 - math.exp(-dt / blend_tau)
            correction = yaw_only(slerp(correction, target, max(0.0, min(1.0, alpha))))
            if not initialized or dt > 0.0:
                update_time = now
            initialized = True
        reference = normalize(multiply(base, conjugate(correction)))
        rotation = normalize(multiply(conjugate(reference), last_q))
        horizon = min(max(0.0, now - sample_stamp), estimator.max_prediction_s)
        if horizon > 0.0 and float(np.linalg.norm(body_omega)) >= 1e-8:
            expected_rotation = normalize(
                multiply(rotation, from_rotvec(body_omega * horizon))
            )
        else:
            expected_rotation = rotation.copy()

        aligned = estimator.align_to_marker_orientation(marker_rotation, now=now)
        assert aligned is not None
        assert aligned.tobytes() == expected_rotation.tobytes()
        assert estimator._reference.tobytes() == reference.tobytes()
        assert estimator._marker_correction.tobytes() == correction.tobytes()
        assert estimator._marker_update_time == pytest.approx(update_time)
        assert estimator._marker_initialized is initialized



# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------
def test_composer_manual_and_synthetic_fallbacks():
    config = TrackingConfig(markers_enabled=False, hands_enabled=False, body_enabled=False)
    config.manual_hmd_position = [0.1, 1.7, 0.2]
    composer = PoseComposer(config)
    frame = composer.update(TrackingSnapshot(), now=5.0)
    assert frame.hmd is not None
    assert frame.hmd.position == pytest.approx([0.1, 1.7, 0.2])
    assert frame.sources["hmd"] == "manual"
    assert frame.left_controller is not None
    assert frame.right_controller is not None
    assert frame.sources["left"] == "synthetic"
    assert frame.sources["right"] == "synthetic"


def test_composer_hybrid_hmd_uses_marker_position_and_phone_rotation():
    config = TrackingConfig(markers_enabled=True)
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[0] = make_pose(position=(0.2, 1.6, -0.4), rotation=IDENTITY, timestamp=10.0)
    phone_rotation = from_euler_zyx_deg(25.0, 5.0, 0.0)
    snapshot.phone_pose = make_pose(
        position=(0.0, 1.65, 0.0),
        rotation=phone_rotation,
        timestamp=10.0,
        orientation_only=True,
        source="phone",
    )
    frame = composer.update(snapshot, now=10.01)
    assert frame.hmd.source == ""
    assert frame.hmd.position == pytest.approx([0.2, 1.6, -0.4])
    assert angle_between(frame.hmd.rotation, phone_rotation) < 1e-6
    assert frame.sources["hmd"] == "markers+phone"
    assert not frame.hmd.orientation_only


def test_composer_holds_last_hmd_position_while_phone_remains_live():
    config = TrackingConfig(markers_enabled=True, body_enabled=False)
    config.pose_offsets = {"hmd": [0.1, 0.0, 0.0]}
    composer = PoseComposer(config)
    phone_rotation = from_euler_zyx_deg(25.0, 5.0, 0.0)
    tracked = TrackingSnapshot()
    tracked.markers[0] = make_pose(position=(0.2, 1.6, -0.4), timestamp=10.0)
    tracked.phone_pose = make_pose(
        position=(0.0, 1.65, 0.0),
        rotation=phone_rotation,
        timestamp=10.0,
        orientation_only=True,
        source="phone",
    )
    first = composer.update(tracked, now=10.01)
    assert first.sources["hmd"] == "markers+phone"
    expected_position = first.hmd.position.copy()

    # The board is gone, the phone IMU stays alive: the position must stay
    # held across every subsequent frame instead of snapping back to the
    # neutral point or accumulating the local pose offset each frame.
    for index in range(3):
        phone_only = TrackingSnapshot()
        phone_only.phone_pose = make_pose(
            position=(0.0, 1.65, 0.0),
            rotation=phone_rotation,
            timestamp=10.02 + index * 0.01,
            orientation_only=True,
            source="phone",
        )
        frame = composer.update(phone_only, now=10.03 + index * 0.01)
        assert frame.sources["hmd"] == "phone+held"
        assert frame.hmd.orientation_only
        assert frame.hmd.position == pytest.approx(expected_position)
        assert angle_between(frame.hmd.rotation, phone_rotation) < 1e-6


def test_composer_controller_source_priority_and_offsets():
    config = TrackingConfig(markers_enabled=True, hands_enabled=True, body_enabled=True)
    config.marker_offsets = {"left": [0.0, 0.05, 0.0]}
    config.hand_offsets = {"left": [0.0, 0.0, -0.02]}
    config.pose_offsets = {"right": [0.0, 0.0, 0.1]}
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[5] = make_pose(position=(1.0, 1.0, 1.0), timestamp=10.0)
    snapshot.markers[10] = make_pose(position=(2.0, 2.0, 2.0), timestamp=10.0)
    snapshot.hands[0] = make_pose(position=(9.0, 9.0, 9.0), timestamp=10.0)
    snapshot.hands[1] = make_pose(position=(8.0, 8.0, 8.0), timestamp=10.0)
    snapshot.body["right_hand"] = make_pose(position=(7.0, 7.0, 7.0), timestamp=10.0)
    frame = composer.update(snapshot, now=10.01)
    assert frame.sources["left"] == "markers"
    assert frame.left_controller.position == pytest.approx([1.0, 1.05, 1.0])
    assert frame.sources["right"] == "markers"
    assert frame.right_controller.position == pytest.approx([2.0, 2.0, 2.1])


def test_composer_hands_fall_back_before_body():
    config = TrackingConfig(markers_enabled=False, hands_enabled=True, body_enabled=True)
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.hands[0] = make_pose(position=(4.0, 5.0, 6.0), timestamp=10.0)
    snapshot.body["left_hand"] = make_pose(position=(1.0, 1.0, 1.0), timestamp=10.0)
    frame = composer.update(snapshot, now=10.01)
    assert frame.sources["left"] == "hands"
    assert frame.left_controller.position == pytest.approx([4.0, 5.0, 6.0])


def test_composer_marks_last_pose_invalid_when_marker_disappears():
    config = TrackingConfig(markers_enabled=True)
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[5] = make_pose(position=(1.0, 1.5, -0.5), timestamp=10.0)
    first = composer.update(snapshot, now=10.01)
    assert first.left_controller.valid

    lost = composer.update(TrackingSnapshot(), now=10.02)
    assert lost.left_controller is not None
    assert not lost.left_controller.valid
    assert lost.left_controller.position == pytest.approx([1.0, 1.5, -0.5])
    assert "lost" in lost.sources["left"]


def test_composer_rejects_stale_sources():
    config = TrackingConfig(markers_enabled=True)
    config.pose_max_age_s = 0.1
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[5] = make_pose(position=(1.0, 1.0, 1.0), timestamp=10.0)
    composer.update(snapshot, now=10.01)
    frame = composer.update(snapshot, now=10.5)
    assert not frame.left_controller.valid


def test_composer_uses_live_pose_max_age_between_updates():
    config = TrackingConfig(markers_enabled=True)
    config.pose_max_age_s = 1.0
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[5] = make_pose(position=(1.0, 1.0, 1.0), timestamp=10.0)
    assert composer.update(snapshot, now=10.01).sources["left"] == "markers"
    config.pose_max_age_s = 0.1
    assert not composer.update(snapshot, now=10.5).left_controller.valid
    config.pose_max_age_s = 1.0
    recovered = composer.update(snapshot, now=10.5)
    assert recovered.left_controller.valid
    assert recovered.sources["left"] == "markers"


def test_composer_uses_board_filter_output_without_extra_smoothing():
    config = TrackingConfig(markers_enabled=True)
    config.marker_output_smoothing_hz = 0.0
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[0] = make_tracked_object((0.1, 1.6, -0.4), 10.0)
    frame = composer.update(snapshot, now=10.01)
    assert frame.sources["hmd"] == "markers"
    assert frame.hmd is not None
    assert frame.hmd.position == pytest.approx([0.1, 1.6, -0.4])


def test_composer_reused_marker_arrays_keep_per_device_wrappers_isolated():
    config = TrackingConfig(markers_enabled=True, body_enabled=False)
    config.hmd_source = "auto"
    config.left_source = "auto"
    config.right_source = "auto"
    config.hmd_marker_id = 0
    config.left_marker_id = 0
    config.right_marker_id = 0
    composer = PoseComposer(config)
    tracked = make_tracked_object((0.1, 1.6, -0.4), 10.0)
    tracked.rotation = from_euler_zyx_deg(15.0, 5.0, -3.0)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[0] = tracked
    snapshot.markers[0] = Pose(
        position=tracked.position,
        rotation=tracked.rotation,
        velocity=tracked.velocity,
        angular_velocity=tracked.angular_velocity,
        timestamp=tracked.timestamp,
        valid=True,
        source="markers",
    )
    snapshot._reuse_tracked_markers = True
    phone_angular = np.array([0.3, -0.4, 0.5], dtype=np.float64)
    snapshot.phone_pose = make_pose(
        position=(0.0, 1.65, 0.0),
        rotation=from_euler_zyx_deg(70.0, 0.0, 0.0),
        timestamp=10.0,
        orientation_only=True,
        source="phone",
    )
    snapshot.phone_pose.angular_velocity = phone_angular.copy()

    frame = composer.update(snapshot, now=10.01)
    assert frame.sources["hmd"] == "markers+phone"
    assert frame.sources["left"] == "markers"
    assert frame.sources["right"] == "markers"
    assert frame.hmd is not None
    assert frame.left_controller is not None
    assert frame.right_controller is not None
    assert frame.hmd is not frame.left_controller
    assert frame.left_controller is not frame.right_controller
    # Hybrid HMD uses the phone rotation while both controllers keep the
    # marker rotation from the shared tracker arrays.
    assert angle_between(frame.hmd.rotation, tracked.rotation) > 0.1
    assert frame.left_controller.rotation.tobytes() == tracked.rotation.tobytes()
    assert frame.right_controller.rotation.tobytes() == tracked.rotation.tobytes()
    assert frame.hmd.angular_velocity.tobytes() == phone_angular.tobytes()
    assert frame.left_controller.angular_velocity.tobytes() == np.zeros(
        3, dtype=np.float64
    ).tobytes()
    assert frame.right_controller.angular_velocity.tobytes() == np.zeros(
        3, dtype=np.float64
    ).tobytes()
    # The shared snapshot wrapper and tracker-owned pose stay untouched.
    assert snapshot.markers[0].rotation.tobytes() == tracked.rotation.tobytes()
    assert snapshot.markers[0].angular_velocity.tobytes() == np.zeros(
        3, dtype=np.float64
    ).tobytes()
    assert snapshot.markers[0].orientation_only is False


def test_composer_marker_pose_falls_back_to_copies_without_reuse_flag():
    config = TrackingConfig(markers_enabled=True, body_enabled=False)
    config.hmd_source = "markers"
    composer = PoseComposer(config)
    tracked = make_tracked_object((0.1, 1.6, -0.4), 10.0)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[0] = tracked
    snapshot._reuse_tracked_markers = True
    # Missing marker wrapper forces the full-copy fallback path.
    frame = composer.update(snapshot, now=10.01)
    assert frame.hmd is not None
    assert frame.hmd.position.tobytes() == tracked.position.tobytes()
    assert not np.shares_memory(frame.hmd.position, tracked.position)
    assert not np.shares_memory(frame.hmd.rotation, tracked.rotation)
    assert not np.shares_memory(frame.hmd.velocity, tracked.velocity)
    assert not np.shares_memory(
        frame.hmd.angular_velocity, tracked.angular_velocity
    )


def test_composer_phone_hmd_mode_does_not_advance_board_smoothers():
    config = TrackingConfig(markers_enabled=True, body_enabled=False)
    config.hmd_source = "phone"
    config.marker_output_smoothing_hz = 4.0
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[0] = make_tracked_object((0.1, 1.6, -0.4), 10.0)
    snapshot.phone_pose = make_pose(
        position=(0.0, 1.65, 0.0),
        rotation=from_euler_zyx_deg(25.0, 0.0, 0.0),
        timestamp=10.0,
        orientation_only=True,
        source="phone",
    )
    frame = composer.update(snapshot, now=10.01)
    assert frame.sources["hmd"] == "phone"
    assert composer._board_smoothers == {}


def test_composer_optional_board_output_smoothing_softens_a_step():
    config = TrackingConfig(markers_enabled=True)
    config.marker_output_smoothing_hz = 4.0
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[5] = make_tracked_object((0.0, 0.0, 0.0), 10.0)
    composer.update(snapshot, now=10.01)

    moved = TrackingSnapshot()
    moved.tracked_objects[5] = make_tracked_object((1.0, 0.0, 0.0), 10.01)
    frame = composer.update(moved, now=10.02)
    assert frame.left_controller is not None
    assert 0.0 < frame.left_controller.position[0] < 1.0


def test_composer_gamepad_inputs_override_hand_inputs_and_are_clamped():
    config = TrackingConfig()
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.hand_inputs[1] = ControllerInput(
        device_id=DeviceId.LEFT, trigger=0.3, joystick_x=0.2
    )
    snapshot.gamepads[1] = ControllerInput(
        device_id=DeviceId.LEFT,
        buttons=Buttons.TRIGGER_CLICK,
        trigger=4.0,
        joystick_x=-3.0,
    )
    snapshot.gamepads[2] = ControllerInput(
        device_id=DeviceId.RIGHT, grip=-2.0, joystick_y=0.5
    )
    frame = composer.update(snapshot, now=10.0)
    left = frame.inputs[int(DeviceId.LEFT)]
    right = frame.inputs[int(DeviceId.RIGHT)]
    assert left.trigger == 1.0
    assert left.joystick_x == -1.0
    assert left.buttons == Buttons.TRIGGER_CLICK
    assert right.grip == 0.0
    assert right.joystick_y == 0.5


def test_composer_maps_trackers_from_body_joints():
    config = TrackingConfig(body_enabled=True)
    config.tracker_roles = ["left_foot", "right_foot"]
    composer = PoseComposer(config, tracker_count=2)
    snapshot = TrackingSnapshot()
    snapshot.body["left_foot"] = make_pose(position=(0.1, 0.1, 0.0), timestamp=10.0)
    snapshot.body["right_foot"] = make_pose(position=(-0.1, 0.1, 0.0), timestamp=10.0)
    frame = composer.update(snapshot, now=10.01)
    assert frame.trackers[100].position == pytest.approx([0.1, 0.1, 0.0])
    assert frame.trackers[101].position == pytest.approx([-0.1, 0.1, 0.0])
    assert frame.sources["tracker:100"] == "body:left_foot"


def test_composed_frame_devices_and_pose_for():
    frame = ComposedFrame(
        hmd=make_pose(),
        left_controller=make_pose(),
        right_controller=make_pose(),
        trackers={100: make_pose(), 101: make_pose()},
    )
    ids = [device_id for device_id, _ in frame.devices()]
    assert ids == [0, 1, 2, 100, 101]
    assert frame.pose_for(100) is frame.trackers[100]
    assert frame.pose_for(42) is None


def test_apply_local_offset_rotates_translation():
    pose = make_pose(rotation=from_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0))
    offset = apply_local_offset(pose, (1.0, 0.0, 0.0))
    assert offset.position == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)


def test_apply_local_rotation_composes_on_pose_local_frame():
    pose = make_pose(
        position=(0.2, 1.0, -0.5),
        rotation=from_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0),
        velocity=np.array([0.1, 0.0, 0.0]),
        angular_velocity=np.array([0.0, 0.5, 0.0]),
    )
    local = from_axis_angle((0.0, 0.0, 1.0), math.pi / 2.0)
    rotated = apply_local_rotation(pose, local)
    assert rotated is not pose
    assert rotated.rotation == pytest.approx(
        multiply(pose.rotation, local), abs=1e-9
    )
    assert rotated.position == pytest.approx(pose.position)
    assert rotated.velocity == pytest.approx(pose.velocity)
    assert rotated.angular_velocity == pytest.approx(pose.angular_velocity)
    # A zero quaternion (unset/invalid config) is treated as identity.
    assert apply_local_rotation(pose, (0.0, 0.0, 0.0, 0.0)).rotation == pytest.approx(
        pose.rotation
    )


def test_composer_applies_marker_rotation_offsets():
    config = TrackingConfig(markers_enabled=True, body_enabled=False)
    config.marker_offsets = {"left": [0.0, 0.05, 0.0]}
    config.marker_rotation_offsets = {
        "hmd": [0.0, 0.0, 0.0, 1.0],
        "left": from_axis_angle((0.0, 0.0, 1.0), math.pi / 2.0).tolist(),
    }
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[0] = make_pose(position=(0.0, 1.5, -0.5), timestamp=10.0)
    snapshot.markers[5] = make_pose(position=(1.0, 1.0, 1.0), timestamp=10.0)
    snapshot.markers[10] = make_pose(position=(2.0, 2.0, 2.0), timestamp=10.0)
    frame = composer.update(snapshot, now=10.01)
    assert frame.sources["hmd"] == "markers"
    assert frame.hmd.rotation == pytest.approx(IDENTITY)
    assert frame.sources["left"] == "markers"
    expected_left = np.array([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
    assert angle_between(frame.left_controller.rotation, expected_left) < 1e-6
    # Translation is still along the original marker axes (local +Y).
    assert frame.left_controller.position == pytest.approx([1.0, 1.05, 1.0])
    # Unconfigured marker rotations stay identity.
    assert frame.right_controller.rotation == pytest.approx(IDENTITY)


def test_pose_is_fresh_handles_invalid_and_zero_timestamp():
    now = time.monotonic()
    stale = make_pose(timestamp=now - 5.0)
    assert not pose_is_fresh(stale, now, 0.5)
    assert pose_is_fresh(make_pose(timestamp=0.0), now, 0.5)
    invalid = make_pose(timestamp=now)
    invalid.valid = False
    assert not pose_is_fresh(invalid, now, 0.5)


# ---------------------------------------------------------------------------
# Driver pose previews
# ---------------------------------------------------------------------------
def test_extrapolate_pose_matches_wire_velocity_and_left_multiplied_rotation():
    omega = np.array([0.0, 0.0, math.pi / 2.0], dtype=np.float64)
    pose = make_pose(
        position=(0.1, 1.6, -0.4),
        rotation=from_euler_zyx_deg(20.0, 10.0, 5.0),
        timestamp=10.0,
        velocity=np.array([1.0, -2.0, 0.5], dtype=np.float64),
        angular_velocity=omega,
        orientation_only=True,
        source="markers",
    )
    result = extrapolate_pose(pose, 0.2)
    assert result is not pose
    assert result.position == pytest.approx(pose.position + pose.velocity * 0.2)
    expected_rotation = normalize(
        multiply(from_rotvec(omega * 0.2), pose.rotation)
    )
    assert angle_between(result.rotation, expected_rotation) < 1e-9
    assert result.velocity == pytest.approx(pose.velocity)
    assert result.angular_velocity == pytest.approx(omega)
    assert result.timestamp == pytest.approx(10.2)
    assert result.valid is True
    assert result.orientation_only is True
    assert result.source == "markers"
    # The published pose itself must stay untouched.
    assert pose.position == pytest.approx([0.1, 1.6, -0.4])
    assert pose.timestamp == pytest.approx(10.0)


def test_extrapolate_pose_handles_nonpositive_invalid_and_nonfinite_horizon():
    pose = make_pose(
        position=(1.0, 2.0, 3.0),
        timestamp=5.0,
        velocity=np.array([10.0, 0.0, 0.0], dtype=np.float64),
        angular_velocity=np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    for horizon in (0.0, -0.1, float("nan"), float("inf")):
        result = extrapolate_pose(pose, horizon)
        assert result.position == pytest.approx(pose.position)
        assert angle_between(result.rotation, pose.rotation) < 1e-9
        assert result.timestamp == pytest.approx(5.0)
    invalid = pose.copy()
    invalid.valid = False
    result = extrapolate_pose(invalid, 0.1)
    assert not result.valid
    assert result.position == pytest.approx(pose.position)


@pytest.mark.parametrize(
    "rotation",
    (
        np.array([0.36, -0.48, 0.6, 0.52], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        [0.25, 0.5, -0.25, 0.75],
    ),
)
def test_extrapolate_pose_fast_paths_match_vector_reference_exactly(rotation):
    pose = Pose(
        position=np.array([0.125, -1.75, 3.5], dtype=np.float64),
        rotation=rotation,
        velocity=np.array([0.25, -0.5, 1.25], dtype=np.float64),
        angular_velocity=np.array([-0.75, 1.5, 0.375], dtype=np.float64),
        timestamp=12.5,
        valid=True,
        orientation_only=True,
        source="markers",
    )
    horizon = 0.0875
    result = extrapolate_pose(pose, horizon)
    expected_position = pose.position + pose.velocity * horizon
    expected_rotation = normalize(
        multiply(
            from_rotvec(pose.angular_velocity * horizon),
            normalize(pose.rotation),
        )
    )
    assert result.position.tobytes() == expected_position.tobytes()
    assert result.rotation.tobytes() == expected_rotation.tobytes()
    assert result.timestamp == pytest.approx(12.5875)
    assert result.valid is True
    assert result.orientation_only is True
    assert result.source == "markers"
    assert np.shares_memory(result.velocity, pose.velocity)
    assert np.shares_memory(result.angular_velocity, pose.angular_velocity)


def test_extrapolate_pose_nonfinite_velocities_and_foreign_inputs_fallback():
    pose = Pose(
        position=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        rotation=[0.0, 0.0, 0.0, 1.0],
        velocity=np.array([np.nan, 1.0, np.inf], dtype=np.float64),
        angular_velocity=np.array([1.0, -np.inf, 0.0], dtype=np.float64),
        timestamp=5.0,
        valid=True,
    )
    result = extrapolate_pose(pose, 0.25)
    assert result.position.tobytes() == np.array(
        [1.0, 2.0, 3.0], dtype=np.float64
    ).tobytes()
    assert result.rotation.tobytes() == IDENTITY.tobytes()
    assert result.velocity.tobytes() == np.zeros(3, dtype=np.float64).tobytes()
    assert (
        result.angular_velocity.tobytes()
        == np.zeros(3, dtype=np.float64).tobytes()
    )
    assert result.timestamp == pytest.approx(5.25)


def test_finite_vector_fast_path_preserves_views_and_fallback_semantics():
    from openvrcardboard.filters import _finite_vector

    source = np.array([1.0, -2.0, 3.5], dtype=np.float64)
    result = _finite_vector(source, 3)
    assert result.dtype == np.float64
    assert result.shape == (3,)
    assert result.tobytes() == source.tobytes()
    assert np.shares_memory(result, source)
    result[1] = 7.0
    assert source[1] == 7.0

    fallback = [9.0, 8.0, 7.0]
    for bad in (
        np.array([1.0, np.nan, 3.0], dtype=np.float64),
        np.array([1.0, np.inf, 3.0], dtype=np.float64),
        np.array([1.0, -np.inf, 3.0], dtype=np.float64),
    ):
        zeros = _finite_vector(bad, 3)
        assert zeros.tobytes() == np.zeros(3, dtype=np.float64).tobytes()
        filled = _finite_vector(bad, 3, fallback)
        assert filled.tobytes() == np.array(fallback).tobytes()
        filled[0] = 0.0
        assert fallback == [9.0, 8.0, 7.0]

    assert _finite_vector([1, 2, 3], 3).dtype == np.float64
    assert _finite_vector((1.0, 2.0, 3.0), 3).tobytes() == np.array(
        [1.0, 2.0, 3.0]
    ).tobytes()
    assert _finite_vector(
        np.array([1.0, 2.0, 3.0], dtype=np.float32), 3
    ).tobytes() == np.array([1.0, 2.0, 3.0]).tobytes()
    assert _finite_vector(
        np.array([1.0, 2.0], dtype=np.float64), 3
    ).tobytes() == np.zeros(3, dtype=np.float64).tobytes()
    assert _finite_vector(
        np.array([1.0, 2.0], dtype=np.float64), 3, fallback
    ).tobytes() == np.array(fallback).tobytes()
    assert _finite_vector([10**400, 0.0, 0.0], 3).tobytes() == np.zeros(
        3, dtype=np.float64
    ).tobytes()


def test_build_driver_previews_reports_age_horizon_sources_and_lost_devices():
    hmd = make_pose(
        position=(0.0, 1.6, -0.2),
        timestamp=10.0,
        velocity=np.array([2.0, 0.0, 0.0], dtype=np.float64),
    )
    left = make_pose(
        position=(0.2, 1.2, -0.1),
        timestamp=10.0,
        velocity=np.array([0.0, 0.5, 0.0], dtype=np.float64),
    )
    lost = make_pose(position=(0.3, 1.0, 0.0), timestamp=10.0, valid=False)
    tracker = make_pose(position=(-0.3, 0.5, 0.0), timestamp=10.0)
    frame = ComposedFrame(
        hmd=hmd,
        left_controller=left,
        right_controller=lost,
        trackers={100: tracker},
        sources={
            "hmd": "markers",
            "left": "markers+phone",
            "right": "markers (lost)",
            "tracker:100": "body:left_foot",
        },
    )
    previews = build_driver_previews(frame, frame_time=10.0, now=10.02, prediction_ms=35.0)
    assert set(previews) == {0, 1, 2, 100}

    hmd_preview = previews[int(DeviceId.HMD)]
    assert hmd_preview.source == "markers"
    assert hmd_preview.prediction_ms == pytest.approx(35.0)
    assert hmd_preview.age_ms == pytest.approx(20.0)
    assert hmd_preview.horizon_ms == pytest.approx(55.0)
    assert not hmd_preview.stale
    assert hmd_preview.pose.position == pytest.approx([0.11, 1.6, -0.2])
    assert hmd_preview.pose.timestamp == pytest.approx(10.055)
    assert frame.hmd is not None
    assert frame.hmd.position == pytest.approx([0.0, 1.6, -0.2])

    assert previews[int(DeviceId.LEFT)].source == "markers+phone"
    assert previews[int(DeviceId.LEFT)].pose.position == pytest.approx(
        [0.2, 1.2 + 0.5 * 0.055, -0.1]
    )
    right_preview = previews[int(DeviceId.RIGHT)]
    assert not right_preview.pose.valid
    assert right_preview.source == "markers (lost)"
    assert right_preview.pose.position == pytest.approx([0.3, 1.0, 0.0])
    assert previews[100].source == "body:left_foot"


def test_build_driver_previews_freezes_extrapolation_when_stale_but_reports_age():
    pose = make_pose(
        position=(0.0, 1.6, 0.0),
        timestamp=10.0,
        velocity=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    frame = ComposedFrame(hmd=pose, sources={"hmd": "markers"})

    at_limit = build_driver_previews(
        frame, 10.0, 10.0 + PREVIEW_STALE_AFTER_S, 35.0
    )[int(DeviceId.HMD)]
    assert not at_limit.stale
    assert at_limit.age_ms == pytest.approx(PREVIEW_STALE_AFTER_S * 1000.0)
    assert at_limit.horizon_ms == pytest.approx(
        35.0 + PREVIEW_STALE_AFTER_S * 1000.0
    )

    age_s = PREVIEW_STALE_AFTER_S + 0.25
    stale = build_driver_previews(frame, 10.0, 10.0 + age_s, 35.0)[
        int(DeviceId.HMD)
    ]
    assert stale.stale
    # The UI still reports the real frame age, but extrapolation stops
    # accumulating age so a paused fusion thread cannot fling the overlay.
    assert stale.age_ms == pytest.approx(age_s * 1000.0)
    assert stale.horizon_ms == pytest.approx(35.0)
    assert stale.pose.position == pytest.approx([0.035, 1.6, 0.0])


def test_build_driver_previews_clamps_horizon_and_handles_missing_frame_time():
    pose = make_pose(
        position=(0.0, 1.6, 0.0),
        timestamp=10.0,
        velocity=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    frame = ComposedFrame(hmd=pose, sources={"hmd": "markers"})
    clamped = build_driver_previews(
        frame, frame_time=float("nan"), now=10.0, prediction_ms=5000.0
    )[int(DeviceId.HMD)]
    assert clamped.prediction_ms == pytest.approx(1000.0)
    assert clamped.age_ms == pytest.approx(0.0)
    assert clamped.horizon_ms == pytest.approx(1000.0)
    assert not clamped.stale
    negative = build_driver_previews(
        frame, frame_time=0.0, now=10.0, prediction_ms=-5.0
    )[int(DeviceId.HMD)]
    assert negative.prediction_ms == pytest.approx(0.0)
    assert negative.age_ms == pytest.approx(0.0)
    assert negative.horizon_ms == pytest.approx(0.0)
    assert not negative.stale
    assert negative.pose.position == pytest.approx([0.0, 1.6, 0.0])


def test_phone_estimator_recenter_and_align_clear_angular_velocity():
    estimator = PhonePoseEstimator(recenter_on_start=True, max_prediction_ms=50)
    estimator.update(
        phone_sample(world_yaw_phone_quaternion(0.0), gyroscope=(0.0, 0.0, 2.0)),
        now=10.0,
    )
    estimator.recenter(now=10.01)
    recentered = estimator.pose(now=10.03)
    assert recentered is not None
    assert angle_between(recentered.rotation, IDENTITY) < 1e-6
    assert np.linalg.norm(recentered.angular_velocity) == pytest.approx(0.0)

    estimator.update(
        phone_sample(world_yaw_phone_quaternion(0.0), gyroscope=(0.0, 0.0, 2.0)),
        now=10.04,
    )
    target = from_euler_zyx_deg(90.0, 0.0, 0.0)
    estimator.align_to(target, now=10.05)
    aligned = estimator.pose(now=10.07)
    assert aligned is not None
    assert angle_between(aligned.rotation, target) < 1e-6
    assert np.linalg.norm(aligned.angular_velocity) == pytest.approx(0.0)


def test_composer_smoothing_cache_returns_isolated_bit_identical_copies():
    config = TrackingConfig(
        markers_enabled=True,
        hands_enabled=False,
        body_enabled=False,
    )
    config.hmd_source = "manual"
    config.left_source = "markers"
    config.right_source = "markers"
    config.left_marker_id = 5
    config.right_marker_id = 6
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.markers[5] = make_pose(
        position=(0.1, 1.2, -0.4),
        rotation=from_euler_zyx_deg(15.0, 5.0, -3.0),
        timestamp=10.0,
        source="markers",
    )
    snapshot.markers[6] = make_pose(
        position=(-0.1, 1.1, -0.5),
        rotation=from_euler_zyx_deg(-20.0, 4.0, 2.0),
        timestamp=10.0,
        source="markers",
    )
    first = composer.update(snapshot, now=10.01)
    cached = composer._smoothed_cache["left:markers"][1]
    assert first.left_controller is not None
    assert first.left_controller is not cached
    assert not np.shares_memory(first.left_controller.position, cached.position)
    assert first.left_controller.position.tobytes() == cached.position.tobytes()
    expected_rotation = first.left_controller.rotation.tobytes()

    # Mutating a returned frame must not alter the cache or smoother state.
    first.left_controller.position[0] = 99.0
    second = composer.update(snapshot, now=10.01)
    assert second.left_controller is not None
    assert second.left_controller.position.tobytes() == cached.position.tobytes()
    assert second.left_controller.rotation.tobytes() == expected_rotation
    assert not np.shares_memory(second.left_controller.position, cached.position)
    assert first.left_controller is not second.left_controller
    assert composer._smoothed_cache["left:markers"][1] is cached


def test_composer_reset_clears_board_output_smoothers():
    config = TrackingConfig(markers_enabled=True)
    config.marker_output_smoothing_hz = 4.0
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[5] = make_tracked_object((0.0, 0.0, 0.0), 10.0)
    composer.update(snapshot, now=10.01)
    assert composer._board_smoothers
    composer.reset()
    assert composer._board_smoothers == {}
    assert composer._smoothers == {}
    assert composer._smoothed_cache == {}

def test_filters_hold_last_value_for_non_finite_timestamp():
    scalar = OneEuroFilter(1.0, 0.0)
    scalar.filter(1.0, 0.0)
    for index in range(1, 50):
        scalar.filter(1.0, index * 0.01)
    assert scalar.filter(5.0, float("nan")) == pytest.approx(1.0)
    assert scalar.filter(5.0, float("inf")) == pytest.approx(1.0)

    vector = OneEuroVec3(1.0, 0.0)
    vector.filter((1.0, 2.0, 3.0), 0.0)
    for index in range(1, 50):
        vector.filter((1.0, 2.0, 3.0), index * 0.01)
    assert vector.filter((8.0, 9.0, 10.0), float("nan")) == pytest.approx(
        [1.0, 2.0, 3.0], abs=0.1
    )

    quaternion = AdaptiveQuaternionFilter(1.0, 0.0)
    target = from_euler_zyx_deg(20.0, 10.0, 5.0)
    quaternion.filter(target, 0.0)
    for index in range(1, 50):
        result = quaternion.filter(target, index * 0.01)
    held = quaternion.filter(from_euler_zyx_deg(170.0, 0.0, 0.0), float("nan"))
    assert angle_between(held, result) < 1e-9


def test_composer_retunes_board_output_smoothing_live():
    config = TrackingConfig(markers_enabled=True)
    config.marker_output_smoothing_hz = 4.0
    composer = PoseComposer(config)
    snapshot = TrackingSnapshot()
    snapshot.tracked_objects[5] = make_tracked_object((0.0, 0.0, 0.0), 10.0)
    composer.update(snapshot, now=10.01)
    first = composer._board_smoothers[5]

    # Turning output smoothing off from the preview slider must drop the
    # second-stage filters immediately instead of holding their old state.
    config.marker_output_smoothing_hz = 0.0
    moved = TrackingSnapshot()
    moved.tracked_objects[5] = make_tracked_object((1.0, 0.0, 0.0), 10.02)
    frame = composer.update(moved, now=10.03)
    assert frame.left_controller is not None
    assert frame.left_controller.position == pytest.approx([1.0, 0.0, 0.0])
    assert composer._board_smoothers == {}

    # Changing to a different cutoff starts fresh filters.
    config.marker_output_smoothing_hz = 6.0
    composer.update(snapshot, now=10.04)
    assert 5 in composer._board_smoothers
    assert composer._board_smoothers[5] is not first


def test_filters_ignore_malformed_and_overflowing_inputs():
    scalar = OneEuroFilter(1.0, 0.0)
    scalar.filter(1.0, 0.0)
    for index in range(1, 50):
        scalar.filter(1.0, index * 0.01)
    for bad in ("bad", None, 10**400):
        assert scalar.filter(bad, 1.0) == pytest.approx(1.0)
    for bad in ("bad", None, 10**400):
        assert scalar.filter(5.0, bad) == pytest.approx(1.0)

    vector = OneEuroVec3(1.0, 0.0)
    vector.filter((1.0, 2.0, 3.0), 0.0)
    for index in range(1, 50):
        vector.filter((1.0, 2.0, 3.0), index * 0.01)
    for bad in (("bad", 0.0, 0.0), (10**400, 0.0, 0.0)):
        assert vector.filter(bad, 1.0) == pytest.approx(
            [1.0, 2.0, 3.0], abs=0.1
        )
    for bad in ("bad", None, 10**400):
        assert vector.filter((8.0, 9.0, 10.0), bad) == pytest.approx(
            [1.0, 2.0, 3.0], abs=0.1
        )

    quaternion = AdaptiveQuaternionFilter(1.0, 0.0)
    target = from_euler_zyx_deg(20.0, 10.0, 5.0)
    quaternion.filter(target, 0.0)
    for index in range(1, 50):
        result = quaternion.filter(target, index * 0.01)
    for bad in ("bad", 10**400):
        assert angle_between(quaternion.filter(bad, 1.0), result) < 1e-9
    held = quaternion.filter(from_euler_zyx_deg(170.0, 0.0, 0.0), "bad")
    assert angle_between(held, result) < 1e-9


def test_fusion_helpers_reject_overflowing_numeric_inputs():
    import openvrcardboard.fusion as fusion

    assert math.isfinite(fusion._clock(10**400))
    assert fusion._finite_quaternion([10**400, 0.0, 0.0, 1.0]) is None
    smoother = PoseSmoother()
    smoother.update(make_pose(position=(0.0, 0.0, 0.0), timestamp=0.0), 0.0)
    result = smoother.update(
        make_pose(position=(1.0, 0.0, 0.0), timestamp=0.0), 10**400
    )
    assert result is not None
    assert math.isfinite(result.timestamp) and result.timestamp > 0.0
    assert math.isfinite(fusion.prediction_horizon_ms(10**400, 50.0))


def test_adaptive_quaternion_filter_fast_path_is_bit_exact():
    rng = np.random.default_rng(4242)
    inputs = []
    target = from_euler_zyx_deg(25.0, -15.0, 10.0)
    for index in range(80):
        if index % 17 == 0:
            quaternion = target.copy()
        elif index % 23 == 0:
            quaternion = multiply(
                from_axis_angle((0.0, 1.0, 0.0), math.pi), target
            )
        elif index % 11 == 0:
            quaternion = np.concatenate((target, np.array([1.0])))
        else:
            quaternion = from_axis_angle(
                tuple(rng.normal(size=3)), rng.uniform(-2.4, 2.4)
            )
        inputs.append((quaternion, index / 60.0))

    smooth = AdaptiveQuaternionFilter(3.0, 0.4)
    last = IDENTITY.copy()
    last_time = 0.0
    pending = None
    pending_count = 0
    initialized = False
    for quaternion, timestamp in inputs:
        raw = np.asarray(quaternion, dtype=np.float64).reshape(-1)[:4]
        length = float(np.linalg.norm(raw))
        sample = raw / length
        if not initialized:
            initialized = True
            last = sample
            last_time = timestamp
            expected = sample.copy()
        else:
            dt = timestamp - last_time
            angle = angle_between(last, sample)
            if angle > math.radians(140.0):
                if (
                    pending is not None
                    and angle_between(pending, sample) <= math.radians(25.0)
                ):
                    pending_count += 1
                    pending = sample
                else:
                    pending = sample
                    pending_count = 1
                last_time = timestamp
                if pending_count >= 3:
                    last = sample
                    pending = None
                    pending_count = 0
                expected = last.copy()
            else:
                pending = None
                pending_count = 0
                cutoff = 3.0 + 0.4 * (angle / dt)
                alpha = max(
                    0.0,
                    min(1.0, 1.0 - math.exp(-2.0 * math.pi * cutoff * dt)),
                )
                last = slerp(last, sample, alpha)
                last_time = timestamp
                expected = last.copy()
        actual = smooth.filter(quaternion, timestamp)
        assert np.array_equal(actual, expected)


def test_relative_rotvec_components_matches_mathutil():
    rng = np.random.default_rng(777)
    pairs = [
        (IDENTITY.copy(), IDENTITY.copy()),
        (
            from_axis_angle((1.0, 0.0, 0.0), math.radians(179.9)),
            IDENTITY.copy(),
        ),
        (
            from_axis_angle((0.0, 1.0, 0.0), math.pi),
            from_axis_angle((0.0, 1.0, 0.0), -math.pi / 2.0),
        ),
        (
            multiply(
                from_axis_angle((0.3, 0.5, 0.8), 0.9),
                from_axis_angle((1.0, 0.0, 0.0), -0.4),
            ),
            from_axis_angle((0.3, 0.5, 0.8), 0.9),
        ),
    ]
    for _ in range(80):
        previous = from_axis_angle(tuple(rng.normal(size=3)), rng.uniform(-3.0, 3.0))
        current = from_axis_angle(tuple(rng.normal(size=3)), rng.uniform(-3.0, 3.0))
        pairs.append((current, previous))
    for current, previous in pairs:
        expected = to_rotvec(multiply(current, conjugate(previous)))
        actual = np.array(_relative_rotvec_components(current, previous))
        assert np.array_equal(actual, expected)


def test_pose_smoother_preserves_pose_copy_validation_errors():
    smoother = PoseSmoother()
    smoother.update(make_pose(position=(0.0, 0.0, 0.0), timestamp=1.0), 1.0)

    bad_velocity = make_pose(position=(0.1, 0.0, 0.0))
    bad_velocity.velocity = "bad"
    with pytest.raises(ValueError):
        smoother.update(bad_velocity, 2.0)

    bad_timestamp = make_pose(position=(0.1, 0.0, 0.0), timestamp=2.0)
    bad_timestamp.timestamp = None
    with pytest.raises(TypeError):
        smoother.update(bad_timestamp, 2.0)


def test_phone_screen_quaternion_array_matches_reference_and_fallbacks():
    rng = np.random.default_rng(1234)
    base = rng.normal(size=12)
    inputs = [
        np.array([0.1, 0.2, 0.3, 0.9], dtype=np.float64),
        base[::2][:4],
        np.asarray([0.1, 0.2, 0.3, 0.9], dtype=np.float32),
        np.array([0.4, -0.2, 0.8, 1.2, 9.0, 8.0])[::2],
        [0.4, -0.2, 0.8, 1.2],
        (0.4, -0.2, 0.8, 1.2, 8.0),
        np.zeros(4, dtype=np.float64),
        np.array([float("nan"), 0.0, 0.0, 1.0]),
        np.array([float("inf"), 0.0, 0.0, 1.0]),
        np.array([1e-300, 0.0, 0.0, 0.0]),
        "bad",
        None,
        np.zeros(3, dtype=np.float64),
    ]
    for rotation in (0, 1, 2, 3, -1, 4, 1.9, "bad", None):
        screen = _screen_rotation_components(rotation)
        index = int(rotation) & 3 if isinstance(rotation, (int, float)) else 0
        conjugate = _normalized_conjugate_components(screen)
        assert conjugate == _SCREEN_CONJUGATE_BY_INDEX[index]
        for value in inputs:
            components = _finite_quaternion_components(value)
            expected = (
                None
                if components is None
                else _phone_screen_quaternion_components(components, screen)
            )
            actual = _phone_screen_quaternion_array(value, screen)
            if expected is None:
                assert actual is None
            else:
                assert actual is not None
                assert actual.dtype == np.float64
                assert actual.shape == (4,)
                assert actual.tobytes() == np.array(
                    expected, dtype=np.float64
                ).tobytes()
                gyro = np.array([0.3, -0.5, 0.7], dtype=np.float64)
                assert _screen_body_omega_prepared(
                    conjugate, gyro
                ).tobytes() == _screen_body_omega(screen, gyro).tobytes()


def _reference_phone_pose(estimator, now):
    base = estimator._base_rotation
    if estimator._last_pose is None or base is None:
        return None
    now = _clock(now)
    age = max(0.0, now - estimator._base_timestamp)
    stale = age > estimator.valid_age_s
    if stale:
        rotation = base.copy()
        estimator._body_angular_velocity = np.zeros(3, dtype=np.float64)
    else:
        horizon = min(age, estimator.max_prediction_s)
        rotation = estimator._predict(
            base, estimator._body_angular_velocity, horizon
        )
    valid = age <= estimator.timeout_s and not stale
    pose = estimator._build_pose(rotation, now, valid=valid)
    if stale:
        pose.angular_velocity = np.zeros(3, dtype=np.float64)
    estimator._last_pose = pose
    return pose


def _assert_pose_bit_exact(actual, expected):
    assert actual.position.tobytes() == expected.position.tobytes()
    assert actual.rotation.tobytes() == expected.rotation.tobytes()
    assert actual.velocity.tobytes() == expected.velocity.tobytes()
    assert actual.angular_velocity.tobytes() == expected.angular_velocity.tobytes()
    assert actual.timestamp == expected.timestamp
    assert actual.valid == expected.valid
    assert actual.orientation_only == expected.orientation_only
    assert actual.source == expected.source


def test_phone_estimator_pose_fast_path_matches_reference_paths():
    rng = np.random.default_rng(4321)
    estimator = PhonePoseEstimator()
    estimator.update(
        phone_sample(
            [0.2, -0.1, 0.3, 0.9],
            gyroscope=(0.4, -0.3, 0.2),
            screen_rotation=1,
        ),
        now=10.0,
    )
    stamp = 10.0
    horizons = (0.0, 0.001, 0.004, 0.02, 0.06, 0.25, 1.5)
    for step in range(120):
        now = stamp + horizons[step % len(horizons)]
        reference_state = copy.copy(estimator)
        expected = _reference_phone_pose(reference_state, now)
        actual = estimator.pose(now)
        assert actual is not None and expected is not None
        _assert_pose_bit_exact(actual, expected)
        assert estimator._body_angular_velocity.tobytes() == (
            reference_state._body_angular_velocity.tobytes()
        )
        if step % 3 == 0:
            quaternion = rng.normal(size=4)
            quaternion /= np.linalg.norm(quaternion)
            gyro = rng.normal(size=3) * (0.0 if step % 9 == 0 else 1.5)
            stamp = max(now, stamp) + 0.004
            estimator.update(
                phone_sample(
                    quaternion,
                    gyroscope=gyro,
                    screen_rotation=step % 4,
                ),
                now=stamp,
            )

    # Stale first call must zero the gyro and still match the reference.
    stale = PhonePoseEstimator()
    stale.update(phone_sample([0.1, 0.2, 0.3, 0.9], (0.4, 0.5, 0.6)), now=1.0)
    reference_state = copy.copy(stale)
    expected = _reference_phone_pose(reference_state, 5.0)
    actual = stale.pose(5.0)
    assert actual is not None and expected is not None
    _assert_pose_bit_exact(actual, expected)
    assert not actual.valid
    assert not np.any(stale._body_angular_velocity)

    # Non-float64 arrays take the historical fallback path.
    fallback = PhonePoseEstimator()
    fallback.update(phone_sample([0.1, 0.2, 0.3, 0.9], (0.4, 0.5, 0.6)), now=1.0)
    fallback._base_rotation = np.array([0.1, 0.2, 0.3, 0.9], dtype=np.float32)
    fallback._body_angular_velocity = np.array(
        [0.4, 0.5, 0.6], dtype=np.float32
    )
    reference_state = copy.copy(fallback)
    expected = _reference_phone_pose(reference_state, 1.01)
    actual = fallback.pose(1.01)
    assert actual is not None and expected is not None
    _assert_pose_bit_exact(actual, expected)


def test_hold_pose_and_invalid_copy_isolate_last_known_arrays():
    pose = Pose(
        position=np.array([0.1, 1.5, -0.2], dtype=np.float64),
        rotation=np.array([0.0, 0.1, 0.0, 0.99], dtype=np.float64),
        velocity=np.array([0.3, 0.0, 0.0], dtype=np.float64),
        angular_velocity=np.array([0.0, 0.4, 0.0], dtype=np.float64),
        timestamp=4.0,
        valid=True,
        source="markers",
    )
    held = _hold_pose(pose)
    assert held is not pose
    assert held.position is not pose.position
    assert held.rotation is not pose.rotation
    assert not np.shares_memory(held.position, pose.position)
    assert not np.shares_memory(held.rotation, pose.rotation)
    assert held.position.tobytes() == pose.position.tobytes()
    assert held.rotation.tobytes() == pose.rotation.tobytes()
    invalid = _invalid_copy(held)
    assert not invalid.valid
    assert invalid.source == "markers"
    assert not np.any(invalid.velocity)
    assert not np.any(invalid.angular_velocity)
    assert not np.shares_memory(invalid.position, held.position)
    assert not np.shares_memory(invalid.rotation, held.rotation)
    invalid.position[0] = 99.0
    invalid.rotation[3] = -1.0
    assert held.position[0] == pytest.approx(0.1)
    assert held.rotation[3] == pytest.approx(0.99)
