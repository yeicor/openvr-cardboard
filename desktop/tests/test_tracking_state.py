import math
from dataclasses import replace

import numpy as np
import pytest

import openvrcardboard.tracking_state as tracking_state
from openvrcardboard.config import TrackingConfig
from openvrcardboard.fusion import PoseComposer
from openvrcardboard.mathutil import (
    conjugate,
    from_axis_angle,
    multiply,
    normalize,
    to_rotvec,
)
from openvrcardboard.tracking_state import (
    ObjectMeasurement,
    ObjectPose,
    TrackedObject,
    TrackingState,
    _ErrorStateEkf,
    _trusted_measurement,
)
from openvrcardboard.types import TrackingSnapshot


def measurement(timestamp, position, rotation=(0.0, 0.0, 0.0, 1.0), **overrides):
    values = dict(
        position=np.asarray(position, dtype=np.float64),
        rotation=normalize(rotation),
        position_covariance=np.eye(3) * 0.002**2,
        orientation_covariance=np.eye(3) * math.radians(0.3) ** 2,
        confidence=0.9,
        capture_time=timestamp,
        detection_time=timestamp + 0.002,
        pose_time=timestamp + 0.003,
        reprojection_error=0.4,
        marker_count=5,
        distance=1.5,
        incidence_rad=0.1,
        image_sigma_px=0.4,
        board_area_fraction=0.01,
        marker_ids=(0, 1, 2, 3, 4),
    )
    values.update(overrides)
    return ObjectMeasurement(**values)


def tracker():
    return TrackedObject(
        "hmd",
        0,
        process_noise=3.0,
        angular_process_noise=12.0,
        hold_time_s=0.22,
        lost_timeout_s=1.0,
        reacquire_frames=3,
        reinitialize_gap_s=0.30,
    )


def feed(tracked, times, position, rotation=(0.0, 0.0, 0.0, 1.0)):
    states = []
    for index, stamp in enumerate(times):
        value = position(index) if callable(position) else position
        turn = rotation(index) if callable(rotation) else rotation
        states.append(tracked.observe(measurement(stamp, value, turn)))
    return states


def test_object_pose_copy_preserves_fields_and_isolates_arrays():
    source = ObjectPose(
        np.array([0.1, 1.5, -0.2]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.3, -0.4, 0.5]),
        np.array([0.6, -0.7, 0.8]),
        np.array([0.9, -1.0, 1.1]),
        np.array([-1.2, 1.3, -1.4]),
        0.003,
        0.01,
        0.85,
        TrackingState.DEGRADED,
        12.5,
        12.25,
        12.4,
        0.75,
        0.45,
        4,
        1.9,
        True,
    )
    copied = source.copy()
    assert copied is not source
    for field in (
        "position",
        "rotation",
        "velocity",
        "angular_velocity",
        "linear_acceleration",
        "angular_acceleration",
    ):
        original = getattr(source, field)
        clone = getattr(copied, field)
        assert clone is not original
        assert not np.shares_memory(clone, original)
        assert clone.tobytes() == original.tobytes()
        clone[0] = 99.0
        assert np.array_equal(getattr(source, field), original)
    assert copied.position_sigma == source.position_sigma
    assert copied.orientation_sigma == source.orientation_sigma
    assert copied.confidence == source.confidence
    assert copied.state == source.state
    assert copied.timestamp == source.timestamp
    assert copied.capture_time == source.capture_time
    assert copied.last_detection_time == source.last_detection_time
    assert copied.measurement_confidence == source.measurement_confidence
    assert copied.reprojection_error == source.reprojection_error
    assert copied.marker_count == source.marker_count
    assert copied.distance == source.distance
    assert copied.valid is source.valid


def test_trusted_measurement_matches_public_constructor_contract():
    position = np.array([0.25, 1.5, -0.4], dtype=np.float64)
    rotation = np.array([0.1, -0.2, 0.3, 0.9], dtype=np.float64)
    position_covariance = np.eye(3, dtype=np.float64) * 0.002**2
    orientation_covariance = np.eye(3, dtype=np.float64) * 0.01**2
    values = (
        position,
        rotation,
        position_covariance,
        orientation_covariance,
        0.8,
        12.5,
        12.502,
        12.503,
        0.35,
        5,
        1.4,
        0.2,
        0.4,
        0.02,
        (0, 1, 2, 3, 4),
        0.15,
        0.01,
    )
    expected = ObjectMeasurement(
        *values,
        raw_position=position,
        raw_rotation=rotation,
    )
    actual = _trusted_measurement(*values)
    assert expected.valid is actual.valid is True
    np.testing.assert_array_equal(expected.position, actual.position)
    np.testing.assert_allclose(expected.rotation, actual.rotation, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(
        expected.position_covariance, actual.position_covariance
    )
    np.testing.assert_array_equal(
        expected.orientation_covariance, actual.orientation_covariance
    )
    for field in (
        "confidence",
        "capture_time",
        "detection_time",
        "pose_time",
        "reprojection_error",
        "marker_count",
        "distance",
        "incidence_rad",
        "image_sigma_px",
        "board_area_fraction",
        "marker_ids",
        "primary_marker_side_px",
        "primary_marker_fraction",
    ):
        assert getattr(actual, field) == getattr(expected, field), field
    assert actual.position is position
    assert actual.raw_position is actual.position
    assert actual.raw_rotation is actual.rotation
    assert not np.shares_memory(actual.rotation, rotation)


def test_first_measurement_acquires_tracking():
    tracked = tracker()
    assert tracked.observe(measurement(10.0, (0.0, 1.5, 0.0))) == TrackingState.TRACKING
    pose = tracked.pose_at(10.0)
    assert pose is not None
    assert pose.valid
    assert pose.state == TrackingState.TRACKING
    assert np.linalg.norm(pose.position - [0.0, 1.5, 0.0]) < 1e-6


def test_first_measurement_at_zero_does_not_force_reacquisition():
    tracked = tracker()
    assert tracked.observe(measurement(0.0, (0.0, 1.5, 0.0))) == TrackingState.TRACKING
    assert (
        tracked.observe(measurement(1.0 / 30.0, (0.0, 1.5, 0.0)))
        == TrackingState.TRACKING
    )
    assert tracked.reacquire_streak == 0
    assert tracked.accepted_count == 2
    assert tracked.last_detection_time == pytest.approx(1.0 / 30.0)


def test_constant_velocity_is_estimated_from_pose_measurements():
    tracked = tracker()
    times = np.arange(0.0, 1.0, 1.0 / 30.0)
    feed(tracked, times, lambda index: (0.01 * index, 1.5, 0.0))
    pose = tracked.pose_at(times[-1])
    assert pose is not None
    # 10 mm per 33.3 ms frame is 0.3 m/s; allow the filter a little lag.
    assert pose.velocity[0] == pytest.approx(0.3, abs=0.05)
    assert abs(pose.velocity[1]) < 0.03
    assert abs(pose.velocity[2]) < 0.03
    assert pose.position_sigma < 0.01


def test_prediction_moves_with_velocity_and_grows_uncertainty():
    tracked = tracker()
    times = np.arange(0.0, 1.0, 1.0 / 30.0)
    feed(tracked, times, lambda index: (0.01 * index, 1.5, 0.0))
    before = tracked.pose_at(times[-1])
    predicted = tracked.pose_at(times[-1] + 0.3)
    assert before is not None and predicted is not None
    assert predicted.state == TrackingState.PREDICTING
    assert predicted.position[0] > before.position[0] + 0.03
    assert predicted.position_sigma > before.position_sigma
    assert predicted.confidence < before.confidence
    # Prediction is capped, so a very long call cannot run away.
    far = tracked.pose_at(times[-1] + 5.0)
    assert far is not None
    assert far.state == TrackingState.LOST
    assert not far.valid


def test_predicted_pose_angular_velocity_does_not_alias_filter(monkeypatch):
    """Predicted snapshots must own their vectors on native and Python paths."""
    times = np.arange(0.0, 0.5, 1.0 / 30.0)
    for module in (getattr(tracking_state, "_native", None), None):
        monkeypatch.setattr(tracking_state, "_native", module)
        tracked = tracker()
        yaw = from_axis_angle((0.0, 1.0, 0.0), 0.25)
        feed(
            tracked,
            times,
            (0.0, 1.5, 0.0),
            lambda index: multiply(
                from_axis_angle((0.0, 1.0, 0.0), 0.004 * index), yaw
            ),
        )
        predicted = tracked.pose_at(times[-1] + 0.2)
        assert predicted is not None
        assert predicted.angular_velocity is not tracked.filter.angular_velocity
        expected = predicted.angular_velocity.copy()
        tracked.filter.angular_velocity[:] = expected + 5.0
        assert predicted.angular_velocity == pytest.approx(expected)


def test_rotation_is_filtered_as_a_quaternion():
    tracked = tracker()
    times = np.arange(0.0, 1.0, 1.0 / 30.0)
    yaw = from_axis_angle((0.0, 1.0, 0.0), 0.8)
    feed(
        tracked,
        times,
        lambda index: (0.0, 1.5, 0.0),
        lambda index: multiply(from_axis_angle((0.0, 1.0, 0.0), 0.002 * index), yaw),
    )
    pose = tracked.pose_at(times[-1])
    assert pose is not None
    assert np.linalg.norm(pose.rotation) == pytest.approx(1.0)
    angle = np.degrees(
        np.linalg.norm(to_rotvec(multiply(pose.rotation, conjugate(yaw))))
    )
    assert angle < 5.0


def test_gross_outlier_is_rejected_and_recovery_continues():
    tracked = tracker()
    times = np.arange(0.0, 1.0, 1.0 / 30.0)
    feed(tracked, times, lambda index: (0.0, 1.5, 0.0))
    assert tracked.observe(measurement(1.1, (3.0, 1.5, 0.0))) != TrackingState.TRACKING
    pose = tracked.pose_at(1.1)
    assert pose is not None
    assert np.linalg.norm(pose.position - (0.0, 1.5, 0.0)) < 0.02
    # The next plausible measurements recover normal tracking.
    states = feed(tracked, [1.13, 1.16, 1.19, 1.22], (0.0, 1.5, 0.0))
    assert states[-1] == TrackingState.TRACKING


def test_reacquisition_after_a_long_gap_blends_without_snapping():
    tracked = tracker()
    tracked.observe(measurement(0.0, (0.0, 1.5, 0.0)))
    for index in range(1, 8):
        tracked.observe(measurement(index / 30.0, (0.0, 1.5, 0.0)))
    previous = tracked.pose_at(7.0 / 30.0)
    assert previous is not None
    # A 0.5 s gap exceeds the reinitialize threshold.
    state = tracked.observe(measurement(0.74, (0.4, 1.5, 0.0)))
    assert state == TrackingState.REACQUIRING
    blended = tracked.pose_at(0.75)
    assert blended is not None
    assert 0.0 < blended.position[0] < 0.4
    assert blended.state == TrackingState.REACQUIRING


def test_incomplete_first_measurement_does_not_acquire_tracking():
    tracked = tracker()
    assert (
        tracked.observe(
            measurement(
                0.0,
                (0.0, 1.5, 0.0),
                marker_count=1,
                marker_ids=(1,),
            )
        )
        == TrackingState.LOST
    )
    assert tracked.pose_at(0.0) is None
    # The next complete board measurement acquires normally.
    assert tracked.observe(measurement(1.0 / 30.0, (0.0, 1.5, 0.0))) == TrackingState.TRACKING


def test_close_central_marker_acquires_degraded_tracking():
    tracked = tracker()
    state = tracked.observe(
        measurement(
            0.0,
            (0.0, 1.5, 0.0),
            marker_count=1,
            marker_ids=(0,),
            primary_marker_side_px=320.0,
            primary_marker_fraction=0.44,
        )
    )
    assert state == TrackingState.DEGRADED
    pose = tracked.pose_at(0.0)
    assert pose is not None
    assert pose.valid
    assert pose.state == TrackingState.DEGRADED


def test_distant_central_marker_does_not_seed_tracking():
    tracked = tracker()
    assert (
        tracked.observe(
            measurement(
                0.0,
                (0.0, 1.5, 0.0),
                marker_count=1,
                marker_ids=(0,),
                primary_marker_side_px=35.0,
                primary_marker_fraction=0.05,
            )
        )
        == TrackingState.LOST
    )


def test_close_central_marker_reacquires_without_sticking_in_reacquiring():
    tracked = tracker()
    times = np.arange(0.0, 0.3, 1.0 / 30.0)
    feed(tracked, times, (0.0, 1.5, 0.0))
    # After a gap only the central marker is visible (peripherals out of frame).
    state = tracked.observe(
        measurement(
            1.0,
            (0.0, 1.5, 0.0),
            marker_count=1,
            marker_ids=(0,),
            primary_marker_side_px=320.0,
            primary_marker_fraction=0.44,
        )
    )
    assert state == TrackingState.REACQUIRING
    states = []
    for index in range(1, 5):
        states.append(
            tracked.observe(
                measurement(
                    1.0 + index / 30.0,
                    (0.0, 1.5, 0.0),
                    marker_count=1,
                    marker_ids=(0,),
                    primary_marker_side_px=320.0,
                    primary_marker_fraction=0.44,
                )
            )
        )
    assert TrackingState.DEGRADED in states
    pose = tracked.pose_at(1.0 + 4 / 30.0)
    assert pose is not None and pose.valid


def test_incomplete_measurement_does_not_reacquire_after_gap():
    tracked = tracker()
    tracked.observe(measurement(0.0, (0.0, 1.5, 0.0)))
    state = tracked.observe(
        measurement(
            1.0,
            (0.0, 1.5, 0.0),
            marker_count=1,
            marker_ids=(0,),
        )
    )
    assert state != TrackingState.TRACKING
    pose = tracked.pose_at(1.0)
    assert pose is None or not pose.valid or pose.state != TrackingState.TRACKING


def test_degraded_state_when_markers_are_missing():
    tracked = tracker()
    tracked.observe(measurement(0.0, (0.0, 1.5, 0.0)))
    for index in range(1, 5):
        tracked.observe(measurement(index / 30.0, (0.0, 1.5, 0.0)))
    state = tracked.observe(
        measurement(5 / 30.0, (0.0, 1.5, 0.0), marker_count=2, marker_ids=(0, 1))
    )
    assert state == TrackingState.DEGRADED
    assert tracked.pose_at(5 / 30.0).state == TrackingState.DEGRADED


def test_pair_measurement_acquires_degraded_tracking():
    tracked = tracker()
    state = tracked.observe(
        measurement(1.0, (0.0, 1.5, 0.0), marker_count=2, marker_ids=(3, 4))
    )
    assert state == TrackingState.DEGRADED
    pose = tracked.pose_at(1.0)
    assert pose is not None
    assert pose.valid
    assert pose.state == TrackingState.DEGRADED


def test_pair_measurement_reacquires_after_loss_without_reporting_lost():
    tracked = tracker()
    times = 1.0 + np.arange(0.0, 0.3, 1.0 / 30.0)
    feed(tracked, times, (0.0, 1.5, 0.0))
    assert tracked.state == TrackingState.TRACKING
    lost_pose = tracked.pose_at(3.0)
    assert lost_pose is not None
    assert lost_pose.state == TrackingState.LOST
    assert not lost_pose.valid
    states = [
        tracked.observe(
            measurement(
                3.0 + index / 30.0,
                (0.0, 1.5, 0.0),
                marker_count=2,
                marker_ids=(3, 4),
            )
        )
        for index in range(3)
    ]
    assert states[0] == TrackingState.REACQUIRING
    assert TrackingState.LOST not in states
    assert states[-1] == TrackingState.DEGRADED
    pose = tracked.pose_at(3.0 + 2 / 30.0)
    assert pose is not None
    assert pose.valid
    assert pose.state == TrackingState.DEGRADED


@pytest.mark.parametrize(
    "overrides",
    [
        {"confidence": 0.1},
        {"reprojection_error": 4.5},
    ],
)
def test_pair_measurement_respects_quality_gates(overrides):
    tracked = tracker()
    state = tracked.observe(
        measurement(
            1.0,
            (0.0, 1.5, 0.0),
            marker_count=2,
            marker_ids=(3, 4),
            **overrides,
        )
    )
    assert state == TrackingState.LOST
    assert tracked.pose_at(1.0) is None


def test_adaptive_noise_drops_at_rest_and_recovers_with_motion():
    adaptive = _ErrorStateEkf(
        linear_acceleration_noise=1.0,
        adaptive_noise=True,
        static_noise_scale=0.2,
    )
    assert adaptive._linear_noise_scale(0.0) == pytest.approx(0.2)
    assert adaptive._linear_noise_scale(0.02) == pytest.approx(0.2)
    assert adaptive._linear_noise_scale(0.06) == pytest.approx(0.6)
    assert adaptive._linear_noise_scale(0.10) == pytest.approx(1.0)
    assert adaptive._linear_noise_scale(2.0) == pytest.approx(1.0)

    fixed = _ErrorStateEkf(
        linear_acceleration_noise=1.0,
        adaptive_noise=False,
        static_noise_scale=0.2,
    )
    assert fixed._linear_noise_scale(0.0) == pytest.approx(1.0)


def test_adaptive_noise_gain_expands_only_the_moving_ceiling():
    adaptive = _ErrorStateEkf(
        linear_acceleration_noise=2.0,
        angular_acceleration_noise=4.0,
        adaptive_noise=True,
        static_noise_scale=0.2,
        noise_gain=5.0,
    )
    assert adaptive._propagation_noise_scales(0.0) == pytest.approx((0.2, 0.2))
    assert adaptive._propagation_noise_scales(0.02) == pytest.approx((0.2, 0.2))
    assert adaptive._propagation_noise_scales(0.10) == pytest.approx((5.0, 5.0))
    linear, angular, is_adaptive, static_scale = adaptive._native_noise_config()
    assert is_adaptive is True
    assert linear == pytest.approx(10.0)
    assert angular == pytest.approx(20.0)
    assert static_scale == pytest.approx(0.04)

    fixed = _ErrorStateEkf(
        linear_acceleration_noise=2.0,
        angular_acceleration_noise=4.0,
        adaptive_noise=False,
        noise_gain=5.0,
    )
    assert fixed._propagation_noise_scales(0.0) == pytest.approx((5.0, 5.0))
    linear, angular, is_adaptive, static_scale = fixed._native_noise_config()
    assert is_adaptive is False
    assert linear == pytest.approx(10.0)
    assert angular == pytest.approx(20.0)
    assert static_scale == pytest.approx(1.0)


def test_tracked_motion_estimate_boosts_gain_and_resets_after_gap():
    tracked = tracker()
    for index in range(24):
        tracked.observe(measurement(index / 30.0, (0.0, 1.5, 0.0)))
    assert tracked.filter.noise_gain == 1.0

    # 20 mm per 33 ms frame is 0.6 m/s: comfortably above the moving band.
    for index in range(24, 48):
        tracked.observe(
            measurement(index / 30.0, (0.02 * (index - 24), 1.5, 0.0))
        )
    assert tracked.filter.noise_gain > 5.0

    # A long interruption re-anchors the filter and clears stale motion.
    tracked.observe(measurement(48 / 30.0 + 1.0, (0.48, 1.5, 0.0)))
    assert tracked.filter.noise_gain == 1.0
    assert tracked.state == TrackingState.REACQUIRING


def test_tracked_angular_motion_alone_raises_noise_gain():
    tracked = tracker()
    for index in range(24):
        rotation = from_axis_angle((0.0, 1.0, 0.0), 0.06 * index)
        tracked.observe(
            measurement(index / 30.0, (0.0, 1.5, 0.0), rotation)
        )
    # 0.06 rad per 33 ms frame is 1.8 rad/s.
    assert tracked.filter.noise_gain > 5.0


def test_propagate_matches_dense_transition_and_process_noise():
    rng = np.random.default_rng(11)
    ekf = _ErrorStateEkf(
        linear_acceleration_noise=2.5,
        angular_acceleration_noise=7.0,
        adaptive_noise=True,
        static_noise_scale=0.2,
    )
    ekf.reset((0.0, 1.5, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0)
    ekf.velocity = rng.normal(0.0, 0.4, 3)
    ekf.angular_velocity = rng.normal(0.0, 0.2, 3)
    ekf.linear_acceleration = rng.normal(0.0, 0.5, 3)
    base = rng.normal(0.0, 0.05, (12, 12))
    ekf.covariance = base @ base.T + np.eye(12) * 1e-4
    state = ekf._nominal_state()
    state["covariance"] = ekf.covariance.copy()
    state["velocity"] = ekf.velocity.copy()
    state["angular_velocity"] = ekf.angular_velocity.copy()
    dt = 1.0 / 120.0
    acceleration_gain = 0.5
    initial_covariance = ekf.covariance.copy()
    ekf._propagate(state, dt, acceleration_gain)

    transition = np.eye(12, dtype=np.float64)
    transition[0:3, 3:6] = np.eye(3) * dt
    transition[6:9, 9:12] = np.eye(3) * dt
    speed = math.sqrt(float(np.dot(state["velocity"], state["velocity"])))
    sa = ekf.linear_acceleration_noise * ekf._linear_noise_scale(speed)
    sal = ekf.angular_acceleration_noise
    process = np.zeros((12, 12), dtype=np.float64)
    process[0:3, 0:3] = np.eye(3) * (sa * dt * dt * 0.5) ** 2
    process[3:6, 3:6] = np.eye(3) * (sa * dt) ** 2
    process[6:9, 6:9] = np.eye(3) * (sal * dt * dt * 0.5) ** 2
    process[9:12, 9:12] = np.eye(3) * (sal * dt) ** 2
    expected = transition @ initial_covariance @ transition.T + process
    expected = ekf._stabilize_covariance(expected)
    assert state["covariance"] == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_ten_thousand_updates_keep_covariance_positive_definite():
    """A long stationary run must not accumulate negative eigenvalues."""
    tracked = tracker()
    timestamp = 0.0
    for index in range(10_000):
        timestamp = index / 100.0
        tracked.observe(measurement(timestamp, (0.0, 1.5, 0.0)))
    covariance = tracked.filter.covariance
    assert np.all(np.isfinite(covariance))
    assert covariance == pytest.approx(covariance.T, abs=1e-12)
    eigenvalues = np.linalg.eigvalsh(covariance)
    assert eigenvalues[0] > 0.0
    pose = tracked.pose_at(timestamp)
    assert pose is not None
    assert pose.valid
    assert np.linalg.norm(pose.position - (0.0, 1.5, 0.0)) < 0.01


def test_composed_stationary_hmd_is_steadier_than_raw_measurements():
    """The tracker -> composer path must reject measurement jitter at rest."""
    tracked = tracker()
    config = TrackingConfig(markers_enabled=True)
    config.marker_output_smoothing_hz = 0.0
    composer = PoseComposer(config)
    rng = np.random.default_rng(3)
    centre = np.array([0.1, 1.6, -0.4])
    raw = []
    composed = []

    for index in range(360):
        timestamp = index / 90.0
        position = centre + rng.normal(0.0, 0.003, 3)
        tracked.observe(measurement(timestamp, position))
        pose = tracked.pose_at(timestamp)
        assert pose is not None
        snapshot = TrackingSnapshot()
        snapshot.tracked_objects[0] = pose
        frame = composer.update(snapshot, now=timestamp)
        assert frame.hmd is not None and frame.hmd.valid
        if index > 10:
            raw.append(position)
            composed.append(np.asarray(frame.hmd.position, dtype=np.float64))

    def jitter(values):
        steps = np.diff(np.asarray(values, dtype=np.float64), axis=0)
        return float(np.sqrt(np.mean(np.sum(steps * steps, axis=1))))

    raw_jitter = jitter(raw)
    composed_jitter = jitter(composed)
    assert composed_jitter < 0.5 * raw_jitter
    assert np.mean(composed, axis=0) == pytest.approx(centre, abs=0.005)


@pytest.mark.parametrize("native_module", ["native", None])
def test_ekf_rejection_consumes_elapsed_time_without_double_propagation(
    monkeypatch, native_module
):
    native = getattr(tracking_state, "_native", None)
    if native_module == "native" and native is None:
        pytest.skip("optional native extension is not built")
    monkeypatch.setattr(
        tracking_state, "_native", native if native_module == "native" else None
    )
    ekf = _ErrorStateEkf()
    ekf.reset((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0)
    ekf.velocity[:] = (1.0, 0.0, 0.0)
    rejected = ekf.update(
        np.array([10.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.eye(3) * 1e-8,
        np.eye(3) * 1e-8,
        0.9,
        0.1,
    )
    assert rejected is None
    assert ekf.last_update_time == pytest.approx(0.1)
    state, horizon = ekf.predict_to(0.2)
    assert horizon == pytest.approx(0.1)
    # 0.1 m was consumed by the rejected update and 0.1 m by the prediction.
    assert state["position"][0] == pytest.approx(0.2, abs=0.03)


@pytest.mark.parametrize("native_module", ["native", None])
def test_ekf_backward_timestamp_does_not_rewind_clock(monkeypatch, native_module):
    native = getattr(tracking_state, "_native", None)
    if native_module == "native" and native is None:
        pytest.skip("optional native extension is not built")
    monkeypatch.setattr(
        tracking_state, "_native", native if native_module == "native" else None
    )
    ekf = _ErrorStateEkf()
    ekf.reset((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 10.0)
    accepted = ekf.update(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.eye(3) * 1e-4,
        np.eye(3) * 1e-4,
        0.9,
        9.0,
    )
    assert accepted is not None and accepted["accepted"]
    assert ekf.last_update_time == pytest.approx(10.0)
    assert ekf.last_measurement_time == pytest.approx(10.0)
    _, horizon = ekf.predict_to(10.5)
    assert horizon == pytest.approx(0.5)


def test_tracked_object_acceptance_counter_and_clock_monotonicity():
    tracked = tracker()
    assert tracked.observe(measurement(1.0, (0.0, 1.5, 0.0))) == TrackingState.TRACKING
    assert tracked.accepted_count == 1
    # A duplicate timestamp that the gate rejects must not look accepted.
    rejected = tracked.observe(measurement(1.0, (5.0, 1.5, 0.0)))
    assert rejected != TrackingState.TRACKING
    assert tracked.accepted_count == 1
    # An out-of-order observation is ignored before touching the filter.
    state_before = tracked.state
    update_count = tracked.filter.update_count
    rejected_count = tracked.filter.rejected_count
    assert tracked.observe(measurement(0.5, (5.0, 1.5, 0.0))) == state_before
    assert tracked.accepted_count == 1
    assert tracked.filter.update_count == update_count
    assert tracked.filter.rejected_count == rejected_count
    assert tracked.last_detection_time == pytest.approx(1.0)
    assert tracked.last_capture_time == pytest.approx(1.0)
    assert tracked.last_update_time == pytest.approx(1.0)
    pose = tracked.pose_at(1.1)
    assert pose is not None
    assert pose.capture_time == pytest.approx(1.0)
    assert pose.last_detection_time == pytest.approx(1.0)
    assert np.linalg.norm(pose.position - [0.0, 1.5, 0.0]) < 1e-6


def test_internal_observe_reports_acceptance_and_defers_output_copy():
    reference = tracker()
    deferred = tracker()
    times = np.arange(0.0, 0.2, 1.0 / 30.0)
    accepted_flags = []
    for index, stamp in enumerate(times):
        position = (0.01 * index, 1.5, 0.0)
        expected_state = reference.observe(measurement(stamp, position))
        accepted_before = deferred.accepted_count
        state, accepted = deferred._observe_internal(
            measurement(stamp, position), remember_output=False
        )
        assert state == expected_state
        assert accepted is (deferred.accepted_count != accepted_before)
        accepted_flags.append(accepted)
    assert accepted_flags and all(accepted_flags)
    assert deferred._last_output is None

    pose = deferred.pose_at(times[-1])
    assert pose is not None
    assert deferred._last_output is pose
    reference_pose = reference.pose_at(times[-1])
    assert reference_pose is not None
    for field in (
        "position",
        "rotation",
        "velocity",
        "angular_velocity",
        "linear_acceleration",
        "angular_acceleration",
    ):
        assert np.array_equal(
            getattr(pose, field), getattr(reference_pose, field)
        )
    assert pose.position_sigma == reference_pose.position_sigma
    assert pose.orientation_sigma == reference_pose.orientation_sigma
    assert pose.confidence == reference_pose.confidence
    assert pose.state == reference_pose.state
    assert pose.timestamp == reference_pose.timestamp

    # A rejected observation reports ``False`` and must not replace the last
    # public output snapshot.
    state_before = deferred.state
    _, accepted = deferred._observe_internal(
        measurement(times[0], (5.0, 1.5, 0.0)), remember_output=True
    )
    assert accepted is False
    assert deferred.state == state_before
    assert deferred._last_output is pose

    # The default internal path remembers the output like public observe().
    defaulted = tracker()
    state, accepted = defaulted._observe_internal(
        measurement(0.0, (0.0, 1.5, 0.0))
    )
    assert accepted is True
    assert state == TrackingState.TRACKING
    assert defaulted._last_output is not None


def test_out_of_order_measurement_does_not_mutate_tracking_state():
    tracked = tracker()
    feed(tracked, [0.0, 0.1, 0.2, 0.3], (0.0, 1.5, 0.0))
    assert tracked.state == TrackingState.TRACKING
    pose_before = tracked.pose_at(0.3)
    assert pose_before is not None
    accepted_before = tracked.accepted_count
    updates_before = tracked.filter.update_count
    # Older capture timestamp is stale.
    assert (
        tracked.observe(measurement(0.15, (5.0, 1.5, 0.0)))
        == TrackingState.TRACKING
    )
    # A newer capture processed at an older output timestamp is stale too.
    assert (
        tracked.observe(measurement(0.4, (5.0, 1.5, 0.0)), now=0.25)
        == TrackingState.TRACKING
    )
    assert tracked.accepted_count == accepted_before
    assert tracked.filter.update_count == updates_before
    assert tracked.last_capture_time == pytest.approx(0.3)
    assert tracked.last_update_time == pytest.approx(0.3)
    pose_after = tracked.pose_at(0.3)
    assert pose_after is not None
    assert pose_after.position == pytest.approx(pose_before.position)
    assert pose_after.capture_time == pytest.approx(0.3)

def test_corrupt_measurement_fields_are_dropped_without_mutating_tracking():
    corruptions = [
        {"position": (float("nan"), 1.5, 0.0)},
        {"rotation": (float("nan"), 0.0, 0.0, 1.0)},
        {"rotation": (0.0, 0.0, 0.0, 0.0)},
        {"rotation": (1e200, 0.0, 0.0, 0.0)},
        {"position_covariance": np.full((3, 3), np.nan)},
        {"orientation_covariance": np.full((3, 3), np.inf)},
        {"confidence": float("nan")},
        {"reprojection_error": float("inf")},
    ]
    for overrides in corruptions:
        fresh = tracker()
        bad = replace(measurement(0.0, (0.0, 1.5, 0.0)), **overrides)
        assert fresh.observe(bad) == TrackingState.LOST
        assert fresh.accepted_count == 0
        assert fresh.pose_at(0.0) is None

        tracked = tracker()
        tracked.observe(measurement(0.0, (0.0, 1.5, 0.0)))
        before = tracked.pose_at(0.0)
        assert before is not None
        state_before = tracked.state
        updates_before = tracked.filter.update_count
        accepted_before = tracked.accepted_count
        bad_next = replace(
            measurement(1.0 / 30.0, (0.0, 1.5, 0.0)), **overrides
        )
        assert tracked.observe(bad_next) == state_before
        assert tracked.accepted_count == accepted_before
        assert tracked.filter.update_count == updates_before
        after = tracked.pose_at(0.0)
        assert after is not None
        assert after.position == pytest.approx(before.position)
        assert after.rotation == pytest.approx(before.rotation)


def test_nan_confidence_clamps_to_reject_instead_of_maximum_confidence():
    value = replace(
        measurement(0.0, (0.0, 1.5, 0.0)), confidence=float("nan")
    )
    assert value.confidence == pytest.approx(0.01)
    tracked = tracker()
    assert tracked.observe(value) == TrackingState.LOST
    assert tracked.accepted_count == 0


def test_pose_at_rejects_non_finite_timestamps_without_mutating_state():
    tracked = tracker()
    tracked.observe(measurement(0.0, (0.0, 1.5, 0.0)))
    pose = tracked.pose_at(0.0)
    assert pose is not None
    state_before = tracked.state
    last_output = tracked._last_output
    assert tracked.pose_at(float("nan")) is None
    assert tracked.pose_at(float("inf")) is None
    assert tracked.pose_at(float("-inf")) is None
    assert tracked.state == state_before
    assert tracked._last_output is last_output


def test_set_process_noise_retunes_live_filter_without_resetting_state():
    tracked = tracker()
    assert tracked.observe(measurement(10.0, (0.0, 1.5, 0.0))) == TrackingState.TRACKING
    covariance = tracked.filter.covariance.copy()
    updates = tracked.filter.update_count
    tracked.set_process_noise(2.0, 4.0)
    assert tracked.filter.linear_acceleration_noise == pytest.approx(2.0)
    assert tracked.filter.angular_acceleration_noise == pytest.approx(4.0)
    assert tracked.filter.covariance == pytest.approx(covariance)
    assert tracked.filter.update_count == updates
    assert tracked.state == TrackingState.TRACKING

    tracked.set_process_noise("bad", 1.0)
    tracked.set_process_noise(float("nan"), 1.0)
    tracked.set_process_noise(10**400, 1.0)
    assert tracked.filter.linear_acceleration_noise == pytest.approx(2.0)
    assert tracked.filter.angular_acceleration_noise == pytest.approx(4.0)

    tracked.set_process_noise(-5.0, 0.0)
    assert tracked.filter.linear_acceleration_noise == pytest.approx(1e-3)
    assert tracked.filter.angular_acceleration_noise == pytest.approx(1e-3)


def test_status_samples_covariance_sigmas_once(monkeypatch):
    tracked = tracker()
    feed(tracked, np.arange(0.0, 0.2, 1.0 / 30.0), (0.0, 1.5, 0.0))
    calls = []
    original = tracking_state._covariance_sigmas

    def counted(covariance):
        calls.append(1)
        return original(covariance)

    monkeypatch.setattr(tracking_state, "_covariance_sigmas", counted)
    status = tracked.status()
    assert len(calls) == 1
    position_sigma, orientation_sigma = original(tracked.filter.covariance)
    assert status["position_sigma"] == pytest.approx(round(float(position_sigma), 4))
    assert status["orientation_sigma_deg"] == pytest.approx(
        round(math.degrees(orientation_sigma), 3)
    )


def test_pose_at_internal_prediction_matches_public_predict_without_aliasing(monkeypatch):
    times = np.arange(0.0, 0.5, 1.0 / 30.0)
    measurements = []
    for index, stamp in enumerate(times):
        measurements.append(
            measurement(
                stamp,
                (0.02 * index, 1.5, 0.01 * index),
                from_axis_angle((0.0, 1.0, 0.0), 0.04 * index),
            )
        )

    for native in (getattr(tracking_state, "_native", None), None):
        monkeypatch.setattr(tracking_state, "_native", native)
        tracked = tracker()
        for value in measurements:
            tracked.observe(value)
        assert tracked._blend is None
        for max_prediction in (1.0, 0.0):
            tracked.filter.max_prediction_s = max_prediction
            last_update = tracked.filter.last_update_time
            for now in (
                last_update,
                last_update + 0.004,
                last_update + 0.2,
                last_update + 2.0,
            ):
                immediate = now <= last_update
                predicted = tracked.pose_at(now)
                assert predicted is not None
                assert tracked._last_output is predicted
                assert predicted.angular_velocity is not tracked.filter.angular_velocity
                assert predicted.position is not tracked.filter.position
                assert predicted.rotation is not tracked.filter.rotation
                assert predicted.velocity is not tracked.filter.velocity
                for field in (
                    "position",
                    "rotation",
                    "velocity",
                    "angular_velocity",
                    "linear_acceleration",
                    "angular_acceleration",
                ):
                    value = getattr(predicted, field)
                    assert not np.shares_memory(
                        value, getattr(tracked.filter, field)
                    )
                if immediate:
                    expected_position = tracked.filter.position
                    expected_rotation = tracked.filter.rotation
                    expected_velocity = tracked.filter.velocity
                else:
                    state, horizon = tracked.filter.predict_to(now)
                    expected_position = state["position"]
                    expected_rotation = state["rotation"]
                    expected_velocity = state["velocity"]
                    assert np.array_equal(
                        predicted.position, expected_position
                    )
                    assert np.array_equal(
                        predicted.rotation, expected_rotation
                    )
                    assert np.array_equal(
                        predicted.velocity, expected_velocity
                    )
                assert predicted.position.tobytes() == expected_position.tobytes()
                assert predicted.rotation.tobytes() == expected_rotation.tobytes()
                assert predicted.velocity.tobytes() == expected_velocity.tobytes()
                # Public predictions must not share the private scratch matrix.
                predicted_cov = state["covariance"] if not immediate else None
                if predicted_cov is not None:
                    assert not np.shares_memory(
                        predicted_cov, tracked._prediction_covariance
                    )
                    assert not np.shares_memory(
                        predicted_cov, tracked.filter.covariance
                    )

        # Repeated public predictions own distinct covariance buffers.
        first, _ = tracked.filter.predict_to(tracked.filter.last_update_time + 0.1)
        second, _ = tracked.filter.predict_to(tracked.filter.last_update_time + 0.1)
        assert first["covariance"] is not second["covariance"]
        assert not np.shares_memory(first["covariance"], second["covariance"])
