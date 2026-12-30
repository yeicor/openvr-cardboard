"""Per-object 6DOF state estimation for board tracking.

Each tracked object (HMD, left hand, right hand) owns an independent
error-state Kalman filter.  The nominal state is position, linear velocity,
orientation quaternion and world-frame angular velocity; the 12-element error
state is ``[dp, dv, dtheta, domega]`` with orientation errors applied on the
left (``q_true = Exp(dtheta) * q``), so no Euler angles are ever filtered.

Measurements arrive as a rigid board pose from :mod:`openvrcardboard.boards`.
The filter predicts with the last reliable acceleration estimate, performs a
robust measurement update, and exposes a prediction at any output timestamp.
The per-object state machine implements ``TRACKING``, ``DEGRADED``,
``PREDICTING``, ``REACQUIRING`` and ``LOST`` without sharing mutable state
between objects.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

try:
    from . import _native  # type: ignore[attr-defined]
except Exception:  # optional native extension; pure Python remains the fallback
    _native = None

from .mathutil import (
    IDENTITY,
    clamp,
    conjugate,
    from_rotvec,
    multiply,
    normalize,
    slerp,
    to_rotvec,
)

_EPS = 1e-9
LOGGER = logging.getLogger(__name__)

# Read-only identity template copied for the sparse 12-state transition
# matrix.  Two tiny dense BLAS products (F P F^T) are measurably faster than
# four strided slice updates while matching the dense reference to round-off.
_PROPAGATION_EYE = np.eye(12, dtype=np.float64)

# The user-facing smoothness presets are relative controls whose Balanced
# anchor (1.0 / 2.0) was tuned around a slow moving filter.  Moving board
# measurements need higher acceleration process noise to follow real motion
# without lagging behind the raw solve; applying a calibration gain keeps the
# persisted configuration and preset round-tripping unchanged.
_TRACKED_NOISE_GAIN = 10.0

# Motion detection for the adaptive noise schedule uses a smoothed derivative
# of accepted measurement positions instead of the filter's instantaneous
# velocity.  A high-noise moving filter has a noisy velocity estimate, which
# would otherwise keep even a stationary target on the high-noise branch and
# defeat the static jitter floor.  Position smoothing separates real board
# motion from millimetre measurement jitter.
_MOTION_POSITION_TAU_S = 0.20
_MOTION_SPEED_TAU_S = 0.08
_MOTION_STATIONARY_SPEED_M_S = 0.03
_MOTION_MOVING_SPEED_M_S = 0.12
_MOTION_ANGULAR_TAU_S = 0.08
_MOTION_STATIONARY_ANGULAR_RAD_S = 0.15
_MOTION_MOVING_ANGULAR_RAD_S = 1.0
_MOTION_LINEAR_SPAN_M_S = max(
    1e-6, _MOTION_MOVING_SPEED_M_S - _MOTION_STATIONARY_SPEED_M_S
)
_MOTION_ANGULAR_SPAN_RAD_S = max(
    1e-6, _MOTION_MOVING_ANGULAR_RAD_S - _MOTION_STATIONARY_ANGULAR_RAD_S
)


class TrackingState(str, Enum):
    """Per-board tracking states exposed to the UI and diagnostics."""

    TRACKING = "TRACKING"
    DEGRADED = "DEGRADED"
    PREDICTING = "PREDICTING"
    REACQUIRING = "REACQUIRING"
    LOST = "LOST"


def _safe_sigma(covariance: np.ndarray) -> float:
    """Largest axis standard deviation of a 3x3 covariance.

    Closed-form symmetric 3x3 eigenvalues are ~3x faster than calling
    ``np.linalg.eigvalsh`` and this property is sampled multiple times per
    board per frame by the tracking and fusion paths.
    """
    try:
        if _native is not None:
            value = _native.safe_sigma3(covariance)
            if value is not None and value is not NotImplemented:
                return float(value)
        cov = covariance
        a = float(cov[0, 0])
        b = float(cov[1, 1])
        c = float(cov[2, 2])
        d = 0.5 * float(cov[0, 1] + cov[1, 0])
        e = 0.5 * float(cov[0, 2] + cov[2, 0])
        f = 0.5 * float(cov[1, 2] + cov[2, 1])
        mean = (a + b + c) / 3.0
        p1 = d * d + e * e + f * f
        p2 = (a - mean) ** 2 + (b - mean) ** 2 + (c - mean) ** 2 + 2.0 * p1
        p = math.sqrt(max(0.0, p2 / 6.0))
        if p < 1e-30:
            return math.sqrt(max(0.0, max(a, b, c)))
        inv_p = 1.0 / p
        b00 = (a - mean) * inv_p
        b11 = (b - mean) * inv_p
        b22 = (c - mean) * inv_p
        b01 = d * inv_p
        b02 = e * inv_p
        b12 = f * inv_p
        det = (
            b00 * (b11 * b22 - b12 * b12)
            - b01 * (b01 * b22 - b12 * b02)
            + b02 * (b01 * b12 - b11 * b02)
        )
        r = max(-1.0, min(1.0, det * 0.5))
        phi = math.acos(r) / 3.0
        largest = mean + 2.0 * p * math.cos(phi)
        return math.sqrt(max(0.0, largest))
    except Exception:
        return float("inf")


def _covariance_sigmas(covariance: np.ndarray) -> tuple[float, float]:
    """Return position and orientation sigma from a 12x12 covariance."""
    if _native is not None:
        try:
            result = _native.ekf_sigmas(covariance)
            if result is not None and result is not NotImplemented:
                return float(result[0]), float(result[1])
        except Exception:
            pass
    return (
        _safe_sigma(covariance[0:3, 0:3]),
        _safe_sigma(covariance[6:9, 6:9]),
    )


@dataclass(slots=True)
class ObjectMeasurement:
    """One validated board pose with its uncertainty and timestamps."""

    position: np.ndarray
    rotation: np.ndarray
    position_covariance: np.ndarray
    orientation_covariance: np.ndarray
    confidence: float
    capture_time: float
    detection_time: float
    pose_time: float
    reprojection_error: float = 0.0
    marker_count: int = 5
    distance: float = 0.0
    incidence_rad: float = 0.0
    image_sigma_px: float = 1.0
    board_area_fraction: float = 0.0
    marker_ids: tuple[int, ...] = ()
    # Size of the board's central/primary marker in the image.  A close board
    # often pushes its small peripheral markers out of frame, leaving only the
    # large central marker; this evidence distinguishes that reliable case
    # from a lone tiny peripheral false positive.
    primary_marker_side_px: float = 0.0
    primary_marker_fraction: float = 0.0
    raw_position: Optional[np.ndarray] = None
    raw_rotation: Optional[np.ndarray] = None
    valid: bool = field(init=False, default=True)

    def __post_init__(self) -> None:
        valid = True
        position_input = self.position
        raw_position_input = self.raw_position
        position = position_input
        if not (
            isinstance(position, np.ndarray)
            and position.dtype == np.float64
            and position.shape == (3,)
        ):
            position = np.asarray(position, dtype=np.float64).reshape(3)
        self.position = position
        px, py, pz = position.tolist()
        if not (
            math.isfinite(px)
            and math.isfinite(py)
            and math.isfinite(pz)
        ):
            valid = False
        rotation_input = self.rotation
        raw_rotation = None
        if isinstance(rotation_input, np.ndarray) and rotation_input.dtype == np.float64:
            if rotation_input.shape == (4,):
                raw_rotation = rotation_input
        if raw_rotation is None:
            try:
                raw_rotation = np.asarray(
                    rotation_input, dtype=np.float64
                ).reshape(4)
            except (TypeError, ValueError, OverflowError):
                raw_rotation = None
        if raw_rotation is not None:
            rx, ry, rz, rw = raw_rotation.tolist()
            if (
                math.isfinite(rx)
                and math.isfinite(ry)
                and math.isfinite(rz)
                and math.isfinite(rw)
            ):
                length = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
                if length >= 1e-12:
                    if math.isfinite(length):
                        inv = 1.0 / length
                        self.rotation = np.array(
                            [rx * inv, ry * inv, rz * inv, rw * inv],
                            dtype=np.float64,
                        )
                    else:
                        # Huge finite components overflow the squared norm;
                        # keep the orientation invalid instead of silently
                        # turning it into identity.
                        self.rotation = np.full(4, np.nan, dtype=np.float64)
                        valid = False
                else:
                    self.rotation = np.full(4, np.nan, dtype=np.float64)
                    valid = False
            else:
                self.rotation = np.full(4, np.nan, dtype=np.float64)
                valid = False
        else:
            # Keep corrupt orientations invalid instead of silently replacing
            # them with identity, which looks like a 180-degree tracking snap.
            self.rotation = np.full(4, np.nan, dtype=np.float64)
            valid = False
        position_covariance = self.position_covariance
        if not (
            isinstance(position_covariance, np.ndarray)
            and position_covariance.dtype == np.float64
            and position_covariance.shape == (3, 3)
        ):
            position_covariance = np.asarray(
                position_covariance, dtype=np.float64
            ).reshape(3, 3)
        self.position_covariance = position_covariance
        orientation_covariance = self.orientation_covariance
        if not (
            isinstance(orientation_covariance, np.ndarray)
            and orientation_covariance.dtype == np.float64
            and orientation_covariance.shape == (3, 3)
        ):
            orientation_covariance = np.asarray(
                orientation_covariance, dtype=np.float64
            ).reshape(3, 3)
        self.orientation_covariance = orientation_covariance
        if not np.isfinite(position_covariance).all():
            valid = False
        if not np.isfinite(orientation_covariance).all():
            valid = False
        try:
            confidence_value = float(self.confidence)
        except (TypeError, ValueError, OverflowError):
            confidence_value = 0.0
            valid = False
        # NaN compares false against both clamp bounds, so an unguarded
        # min/max would turn it into maximum confidence.
        if not math.isfinite(confidence_value):
            confidence_value = 0.0
            valid = False
        self.confidence = max(0.01, min(1.0, confidence_value))
        try:
            reprojection = float(self.reprojection_error)
        except (TypeError, ValueError, OverflowError):
            reprojection = math.inf
            valid = False
        if not math.isfinite(reprojection):
            valid = False
        self.marker_ids = tuple(map(int, self.marker_ids))
        self.primary_marker_side_px = max(0.0, float(self.primary_marker_side_px))
        self.primary_marker_fraction = max(0.0, float(self.primary_marker_fraction))
        if self.raw_position is not None:
            if raw_position_input is position_input:
                self.raw_position = self.position
            else:
                self.raw_position = np.asarray(
                    self.raw_position, dtype=np.float64
                ).reshape(3)
        if self.raw_rotation is not None:
            if self.raw_rotation is rotation_input:
                # Callers that pass the same already-validated array for both
                # fields (the hot tracking path does) must not normalise twice.
                self.raw_rotation = (
                    self.rotation if valid else normalize(self.raw_rotation)
                )
            else:
                self.raw_rotation = normalize(self.raw_rotation)
        self.valid = valid

    @property
    def position_sigma(self) -> float:
        return _safe_sigma(self.position_covariance)

    @property
    def orientation_sigma(self) -> float:
        return _safe_sigma(self.orientation_covariance)


def _trusted_measurement(
    position: np.ndarray,
    rotation: np.ndarray,
    position_covariance: np.ndarray,
    orientation_covariance: np.ndarray,
    confidence: float,
    capture_time: float,
    detection_time: float,
    pose_time: float,
    reprojection_error: float,
    marker_count: int,
    distance: float,
    incidence_rad: float,
    image_sigma_px: float,
    board_area_fraction: float,
    marker_ids: tuple[int, ...],
    primary_marker_side_px: float,
    primary_marker_fraction: float,
) -> ObjectMeasurement:
    """Build a measurement from already-validated board-tracker values.

    The public dataclass constructor performs defensive coercion, finite
    checks and normalization for external callers.  The board tracker already
    produces finite float64 arrays, a unit clamped confidence and integer
    marker IDs, so the hot tracking loop sets those fields directly while
    preserving the same normalization and raw-field aliasing contract.
    """
    normalized_rotation = normalize(rotation)
    measurement = object.__new__(ObjectMeasurement)
    measurement.position = position
    measurement.rotation = normalized_rotation
    measurement.position_covariance = position_covariance
    measurement.orientation_covariance = orientation_covariance
    measurement.confidence = confidence
    measurement.capture_time = capture_time
    measurement.detection_time = detection_time
    measurement.pose_time = pose_time
    measurement.reprojection_error = reprojection_error
    measurement.marker_count = marker_count
    measurement.distance = distance
    measurement.incidence_rad = incidence_rad
    measurement.image_sigma_px = image_sigma_px
    measurement.board_area_fraction = board_area_fraction
    measurement.marker_ids = marker_ids
    measurement.primary_marker_side_px = primary_marker_side_px
    measurement.primary_marker_fraction = primary_marker_fraction
    measurement.raw_position = position
    measurement.raw_rotation = normalized_rotation
    measurement.valid = True
    return measurement


@dataclass(slots=True)
class ObjectPose:
    """Predicted/filtered object pose at a requested output timestamp."""

    position: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    angular_velocity: np.ndarray
    linear_acceleration: np.ndarray
    angular_acceleration: np.ndarray
    position_sigma: float
    orientation_sigma: float
    confidence: float
    state: TrackingState
    timestamp: float
    capture_time: float
    last_detection_time: float
    measurement_confidence: float = 0.0
    reprojection_error: float = 0.0
    marker_count: int = 0
    distance: float = 0.0
    valid: bool = True

    @property
    def orientation_sigma_deg(self) -> float:
        return math.degrees(self.orientation_sigma)

    def copy(self) -> "ObjectPose":
        # Positional construction avoids building a keyword dictionary for
        # every object copied into a public snapshot.
        return ObjectPose(
            self.position.copy(),
            self.rotation.copy(),
            self.velocity.copy(),
            self.angular_velocity.copy(),
            self.linear_acceleration.copy(),
            self.angular_acceleration.copy(),
            float(self.position_sigma),
            float(self.orientation_sigma),
            float(self.confidence),
            self.state,
            float(self.timestamp),
            float(self.capture_time),
            float(self.last_detection_time),
            float(self.measurement_confidence),
            float(self.reprojection_error),
            int(self.marker_count),
            float(self.distance),
            bool(self.valid),
        )


class _ErrorStateEkf:
    """Small 12-state multiplicative Kalman filter.

    The implementation is deliberately compact: all matrices are at most
    12x12, so a pure NumPy solve is faster and easier to audit than a large
    filtering dependency.
    """

    def __init__(
        self,
        linear_acceleration_noise: float = 1.0,
        angular_acceleration_noise: float = 2.0,
        acceleration_tau_s: float = 0.12,
        acceleration_clamp: float = 30.0,
        angular_acceleration_clamp: float = 200.0,
        max_prediction_s: float = 1.0,
        adaptive_noise: bool = True,
        static_noise_scale: float = 0.2,
        noise_gain: float = 1.0,
    ):
        self.linear_acceleration_noise = max(1e-3, float(linear_acceleration_noise))
        self.angular_acceleration_noise = max(1e-3, float(angular_acceleration_noise))
        self.noise_gain = max(1e-3, float(noise_gain))
        self.acceleration_tau_s = max(0.01, float(acceleration_tau_s))
        self.acceleration_clamp = max(0.1, float(acceleration_clamp))
        self.angular_acceleration_clamp = max(0.1, float(angular_acceleration_clamp))
        self.max_prediction_s = max(0.0, float(max_prediction_s))
        self.adaptive_noise = bool(adaptive_noise)
        self.static_noise_scale = clamp(float(static_noise_scale), 0.0, 1.0)
        # Speeds below the first threshold count as stationary; above the
        # second the filter uses its full configured process noise.
        self.stationary_speed_m_s = 0.02
        self.moving_speed_m_s = 0.10

        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.rotation = IDENTITY.copy()
        self.angular_velocity = np.zeros(3, dtype=np.float64)
        self.linear_acceleration = np.zeros(3, dtype=np.float64)
        self.angular_acceleration = np.zeros(3, dtype=np.float64)

        self.covariance = np.eye(12, dtype=np.float64)
        self.initialized = False
        self.update_count = 0
        self.rejected_count = 0
        self.last_update_time = 0.0
        self.last_measurement_time = 0.0
        self.last_confidence = 0.0
        self.last_reprojection_error = 0.0
        self.last_marker_count = 0
        self.last_distance = 0.0
        # Accepted NIS values are compared with chi-square(6), whose mean is
        # 6.  A persistent mean far above or below that indicates measurement
        # floors that are too small or too large.
        self.nis_history: deque[float] = deque(maxlen=2000)
        self.nis_total = 0
        self.nis_gate_rejections = 0
        # Optional persistent C engine holding borrowed pointers to the state
        # arrays above.  Keeping it across frames removes the 23-argument
        # buffer/float marshalling from the EKF hot path while the Python
        # arrays remain the source of truth and the fallback path is intact.
        self._native_engine = None
        self._native_module = None
        self._native_bound = None
        self._native_config = None

    # ------------------------------------------------------------------
    # Initialisation and resets
    # ------------------------------------------------------------------
    def reset(
        self,
        position,
        rotation,
        timestamp: float,
        position_sigma: float = 0.02,
        orientation_sigma: float = 0.08,
    ) -> None:
        # Update the existing arrays in place so a bound native engine keeps
        # its pointers valid across reacquisition resets.
        self.position[:] = np.asarray(position, dtype=np.float64).reshape(3)
        self.rotation[:] = normalize(rotation)
        self.velocity[:] = 0.0
        self.angular_velocity[:] = 0.0
        self.linear_acceleration[:] = 0.0
        self.angular_acceleration[:] = 0.0
        self.covariance[:] = 0.0
        self.covariance[0, 0] = position_sigma**2
        self.covariance[1, 1] = position_sigma**2
        self.covariance[2, 2] = position_sigma**2
        self.covariance[3, 3] = 0.5**2
        self.covariance[4, 4] = 0.5**2
        self.covariance[5, 5] = 0.5**2
        self.covariance[6, 6] = orientation_sigma**2
        self.covariance[7, 7] = orientation_sigma**2
        self.covariance[8, 8] = orientation_sigma**2
        self.covariance[9, 9] = 0.6**2
        self.covariance[10, 10] = 0.6**2
        self.covariance[11, 11] = 0.6**2
        self.initialized = True
        self.update_count = 0
        self.rejected_count = 0
        stamp = float(timestamp)
        if math.isfinite(stamp):
            if stamp > self.last_update_time:
                self.last_update_time = stamp
            if stamp > self.last_measurement_time:
                self.last_measurement_time = stamp
        self.nis_history.clear()
        self.nis_total = 0
        self.nis_gate_rejections = 0

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _motion_amount(self, speed_m_s: float) -> float:
        """Smoothstep ramp from stationary (0) to moving (1) speed."""
        span = max(1e-6, self.moving_speed_m_s - self.stationary_speed_m_s)
        amount = clamp(
            (float(speed_m_s) - self.stationary_speed_m_s) / span, 0.0, 1.0
        )
        return amount * amount * (3.0 - 2.0 * amount)

    def _linear_noise_scale(self, speed_m_s: float) -> float:
        """Process-noise scale for the current linear speed.

        At rest the estimate is dominated by measurement noise, so a smaller
        process noise gives a much steadier pose.  Once the board really moves
        the filter returns to its configured noise so it does not lag behind
        acceleration or direction changes.
        """
        if not self.adaptive_noise or self.static_noise_scale >= 1.0:
            return 1.0
        amount = self._motion_amount(speed_m_s)
        return self.static_noise_scale + (1.0 - self.static_noise_scale) * amount

    def _propagation_noise_scales(self, speed_m_s: float) -> tuple[float, float]:
        """Effective translation/rotation process-noise multipliers.

        The calibrated gain only expands the moving-noise ceiling; the
        configured static-noise floor stays unchanged so stationary poses keep
        their low jitter.  Rotation noise follows the same motion ramp instead
        of staying constant at rest, which removes orientation lag while
        moving without amplifying static rotation jitter.
        """
        gain = self.noise_gain
        if not self.adaptive_noise or self.static_noise_scale >= 1.0:
            return gain, gain
        amount = self._motion_amount(speed_m_s)
        step = (gain - self.static_noise_scale) * amount
        return self.static_noise_scale + step, self.static_noise_scale + step

    def _native_noise_config(self) -> tuple[float, float, bool, float]:
        """Return native propagation noise arguments equivalent to the Python path."""
        gain = self.noise_gain
        linear = self.linear_acceleration_noise * gain
        angular = self.angular_acceleration_noise * gain
        if self.adaptive_noise and self.static_noise_scale < 1.0:
            # The native engine ramps from static_scale to 1, so dividing the
            # floor by the gain preserves the configured static floor while
            # the already-multiplied base noise supplies the moving ceiling.
            return linear, angular, True, self.static_noise_scale / gain
        return linear, angular, False, 1.0

    def _native_filter_engine(self):
        """Return a configured native engine bound to this filter, if any."""
        module = _native
        if module is None:
            return None
        engine = self._native_engine
        if engine is None or self._native_module is not module:
            engine_cls = getattr(module, "EkfEngine", None)
            if engine_cls is None:
                return None
            if engine is None:
                engine = engine_cls()
                self._native_engine = engine
                self._native_bound = None
                self._native_config = None
            self._native_module = module
        bound = self._native_bound
        if (
            bound is None
            or bound[0] is not self.position
            or bound[1] is not self.velocity
            or bound[2] is not self.rotation
            or bound[3] is not self.angular_velocity
            or bound[4] is not self.linear_acceleration
            or bound[5] is not self.angular_acceleration
            or bound[6] is not self.covariance
        ):
            try:
                result = engine.bind(
                    self.position,
                    self.velocity,
                    self.rotation,
                    self.angular_velocity,
                    self.linear_acceleration,
                    self.angular_acceleration,
                    self.covariance,
                )
            except Exception:
                return None
            if result is not True:
                self._native_bound = None
                return None
            self._native_bound = (
                self.position,
                self.velocity,
                self.rotation,
                self.angular_velocity,
                self.linear_acceleration,
                self.angular_acceleration,
                self.covariance,
            )
        config = (
            self.linear_acceleration_noise,
            self.angular_acceleration_noise,
            self.adaptive_noise,
            self.static_noise_scale,
            self.noise_gain,
            self.stationary_speed_m_s,
            self.moving_speed_m_s,
            self.acceleration_tau_s,
            self.acceleration_clamp,
            self.angular_acceleration_clamp,
        )
        if config != self._native_config:
            linear, angular, adaptive, static_scale = self._native_noise_config()
            try:
                result = engine.configure(
                    linear,
                    angular,
                    adaptive,
                    static_scale,
                    self.stationary_speed_m_s,
                    self.moving_speed_m_s,
                    self.acceleration_tau_s,
                    self.acceleration_clamp,
                    self.angular_acceleration_clamp,
                )
            except Exception:
                return None
            if result is not True:
                self._native_config = None
                return None
            self._native_config = config
        return engine

    def _propagate(
        self,
        state: dict,
        dt: float,
        acceleration_gain: float,
        *,
        stabilize: bool = True,
    ) -> None:
        if dt <= 0.0:
            return
        if _native is not None:
            try:
                out_pos = np.empty(3, dtype=np.float64)
                out_vel = np.empty(3, dtype=np.float64)
                out_rot = np.empty(4, dtype=np.float64)
                out_cov = np.empty((12, 12), dtype=np.float64)
                linear_noise, angular_noise, adaptive, static_scale = (
                    self._native_noise_config()
                )
                result = _native.ekf_propagate(
                    state["position"],
                    state["velocity"],
                    state["rotation"],
                    state["angular_velocity"],
                    self.linear_acceleration,
                    state["covariance"],
                    float(dt),
                    float(acceleration_gain),
                    linear_noise,
                    angular_noise,
                    adaptive,
                    static_scale,
                    self.stationary_speed_m_s,
                    self.moving_speed_m_s,
                    bool(stabilize),
                    out_pos,
                    out_vel,
                    out_rot,
                    out_cov,
                )
                if result is not NotImplemented:
                    state["position"] = out_pos
                    state["velocity"] = out_vel
                    state["rotation"] = out_rot
                    state["covariance"] = out_cov
                    return
            except Exception:
                pass
        acceleration = self.linear_acceleration * acceleration_gain
        state["position"] = (
            state["position"]
            + state["velocity"] * dt
            + 0.5 * acceleration * dt * dt
        )
        state["velocity"] = state["velocity"] + acceleration * dt
        angular = state["angular_velocity"]
        ax = float(angular[0])
        ay = float(angular[1])
        az = float(angular[2])
        if abs(ax) + abs(ay) + abs(az) > 1e-12:
            # Inline from_rotvec(angular * dt) * rotation followed by
            # normalisation; this runs on every fusion tick and avoids three
            # temporary quaternion arrays.
            dx = ax * dt
            dy = ay * dt
            dz = az * dt
            angle = math.sqrt(dx * dx + dy * dy + dz * dz)
            if angle < 1e-12:
                qdx = qdy = qdz = 0.0
                qdw = 1.0
            else:
                half = 0.5 * angle
                scale = math.sin(half) / angle
                qdx = dx * scale
                qdy = dy * scale
                qdz = dz * scale
                qdw = math.cos(half)
            current = state["rotation"]
            rx = float(current[0])
            ry = float(current[1])
            rz = float(current[2])
            rw = float(current[3])
            qx = qdw * rx + qdx * rw + qdy * rz - qdz * ry
            qy = qdw * ry - qdx * rz + qdy * rw + qdz * rx
            qz = qdw * rz + qdx * ry - qdy * rx + qdz * rw
            qw = qdw * rw - qdx * rx - qdy * ry - qdz * rz
            length = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if not math.isfinite(length) or length < 1e-12:
                state["rotation"] = IDENTITY.copy()
            else:
                inv = 1.0 / length
                state["rotation"] = np.array(
                    [qx * inv, qy * inv, qz * inv, qw * inv],
                    dtype=np.float64,
                )
        else:
            state["rotation"] = normalize(state["rotation"])

        velocity = state["velocity"]
        speed = math.sqrt(
            float(velocity[0]) ** 2
            + float(velocity[1]) ** 2
            + float(velocity[2]) ** 2
        )
        linear_scale, angular_scale = self._propagation_noise_scales(speed)
        sa = self.linear_acceleration_noise * linear_scale
        sal = self.angular_acceleration_noise * angular_scale
        q_pos = (sa * dt * dt * 0.5) ** 2
        q_vel = (sa * dt) ** 2
        q_rot = (sal * dt * dt * 0.5) ** 2
        q_omega = (sal * dt) ** 2
        transition = _PROPAGATION_EYE.copy()
        transition[0, 3] = dt
        transition[1, 4] = dt
        transition[2, 5] = dt
        transition[6, 9] = dt
        transition[7, 10] = dt
        transition[8, 11] = dt
        covariance = (transition @ state["covariance"]) @ transition.T
        covariance[0, 0] += q_pos
        covariance[1, 1] += q_pos
        covariance[2, 2] += q_pos
        covariance[3, 3] += q_vel
        covariance[4, 4] += q_vel
        covariance[5, 5] += q_vel
        covariance[6, 6] += q_rot
        covariance[7, 7] += q_rot
        covariance[8, 8] += q_rot
        covariance[9, 9] += q_omega
        covariance[10, 10] += q_omega
        covariance[11, 11] += q_omega
        if stabilize:
            covariance = self._stabilize_covariance(covariance)
        state["covariance"] = covariance

    def _copy_state(self) -> dict:
        return {
            "position": self.position.copy(),
            "velocity": self.velocity.copy(),
            "rotation": self.rotation.copy(),
            "angular_velocity": self.angular_velocity.copy(),
            "covariance": self.covariance.copy(),
        }

    @staticmethod
    def _stabilize_covariance(covariance: np.ndarray) -> np.ndarray:
        """Symmetrise and floor eigenvalues so the matrix stays positive definite.

        Joseph-form updates are symmetric in exact arithmetic, but repeated
        floating-point updates can leave tiny negative eigenvalues that later
        make a solve fail or produce a huge gain.  A 1e-12 floor is far below
        any physical uncertainty, so it only removes numerical noise.
        """
        covariance = covariance + covariance.T
        covariance *= 0.5
        try:
            # Cholesky is the cheap positive-definite check; only pay for the
            # full eigendecomposition if rounding has actually pushed an
            # eigenvalue negative.
            np.linalg.cholesky(covariance)
            return covariance
        except np.linalg.LinAlgError:
            pass
        try:
            values, vectors = np.linalg.eigh(covariance)
        except np.linalg.LinAlgError:
            return covariance
        if values[0] < 1e-12:
            values = np.maximum(values, 1e-12)
            covariance = (vectors * values) @ vectors.T
            covariance = 0.5 * (covariance + covariance.T)
        return covariance

    def nis_summary(self) -> dict:
        """NIS statistics for calibration against chi-square(6).

        The expected mean is 6 for a correctly scaled filter.  A mean much
        larger than 6 means the measurement covariance is too optimistic
        (floors too small); much smaller means it is too pessimistic.
        """
        values = np.asarray(self.nis_history, dtype=np.float64)
        if values.size == 0:
            return {
                "count": 0,
                "mean": 0.0,
                "median": 0.0,
                "p95": 0.0,
                "expected": 6.0,
                "gate_rejections": int(self.nis_gate_rejections),
            }
        return {
            "count": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95.0)),
            "expected": 6.0,
            "gate_rejections": int(self.nis_gate_rejections),
        }

    def _acceleration_gain(self, horizon: float) -> float:
        # Acceleration is a short-term aid.  It contributes at most half of the
        # measured value and fades quickly, which prevents long-horizon
        # overshoot after a direction change.
        decay = math.exp(-max(0.0, horizon) / 0.10)
        return 0.5 * decay

    def _predict_arrays(self, limited: float, covariance_out=None):
        """Return fresh predicted pose arrays and covariance for ``limited``."""
        # ``_propagate`` allocates fresh pose arrays and a fresh covariance
        # matrix, so the filter's own arrays can be read without copying them
        # first.  Predicted covariance is only read for its sigma in
        # ``pose_at``, never stored back into the filter, so the expensive
        # positive-definiteness check can be skipped on this throwaway copy.
        engine = self._native_filter_engine()
        if engine is not None:
            out_pos = np.empty(3, dtype=np.float64)
            out_vel = np.empty(3, dtype=np.float64)
            out_rot = np.empty(4, dtype=np.float64)
            out_cov = (
                covariance_out
                if covariance_out is not None
                else np.empty((12, 12), dtype=np.float64)
            )
            try:
                result = engine.predict(
                    limited, out_pos, out_vel, out_rot, out_cov
                )
            except Exception:
                result = None
            if result is True:
                return (
                    out_pos,
                    out_rot,
                    out_vel,
                    # Angular velocity is constant over the prediction
                    # horizon, but callers receive snapshots that must not
                    # alias the live filter array.
                    self.angular_velocity.copy(),
                    out_cov,
                )
        state = self._nominal_state()
        self._propagate(
            state,
            limited,
            self._acceleration_gain(limited),
            stabilize=False,
        )
        return (
            state["position"],
            state["rotation"],
            state["velocity"],
            self.angular_velocity.copy(),
            state["covariance"],
        )

    def predict_to(self, timestamp: float) -> tuple[dict, float]:
        """Return a predicted state copy and the horizon actually used."""
        if not self.initialized:
            return self._copy_state(), 0.0
        horizon = max(0.0, float(timestamp) - self.last_update_time)
        limited = min(horizon, self.max_prediction_s) if self.max_prediction_s > 0 else horizon
        if limited > 0.0:
            position, rotation, velocity, angular_velocity, covariance = (
                self._predict_arrays(limited)
            )
            return {
                "position": position,
                "velocity": velocity,
                "rotation": rotation,
                "angular_velocity": angular_velocity,
                "covariance": covariance,
            }, limited
        state = self._copy_state()
        return state, limited

    # ------------------------------------------------------------------
    # Measurement update
    # ------------------------------------------------------------------
    def _advance_clock(self, timestamp: float) -> None:
        """Advance the filter clock after a propagated measurement rejection.

        The state is propagated before the innovation gate is evaluated, so a
        rejection still consumes the elapsed ``dt``.  Keeping the old clock
        would propagate the same interval again on the next update or
        prediction.
        """
        stamp = float(timestamp)
        if math.isfinite(stamp) and stamp > self.last_update_time:
            self.last_update_time = stamp

    def _finish_accepted_update(
        self,
        timestamp: float,
        confidence: float,
        nis: float,
        correction: float,
        angle: float,
    ) -> dict:
        stamp = float(timestamp)
        if math.isfinite(stamp):
            if stamp > self.last_update_time:
                self.last_update_time = stamp
            if stamp > self.last_measurement_time:
                self.last_measurement_time = stamp
        self.last_confidence = float(confidence)
        self.update_count += 1
        self.rejected_count = 0
        self.nis_history.append(float(nis))
        if self.update_count % 250 == 0:
            summary = self.nis_summary()
            LOGGER.debug(
                "NIS mean %.2f median %.2f p95 %.2f (expected 6.0, n=%d, "
                "gate rejections %d)",
                summary["mean"],
                summary["median"],
                summary["p95"],
                summary["count"],
                summary["gate_rejections"],
            )
        return {
            "accepted": True,
            "nis": float(nis),
            "correction": float(correction),
            "angle": float(angle),
        }

    def update(
        self,
        position,
        rotation,
        position_covariance,
        orientation_covariance,
        confidence: float,
        timestamp: float,
    ) -> Optional[dict]:
        """Apply one pose measurement.

        Returns a diagnostics dictionary when the measurement was accepted and
        ``None`` when it was rejected by the innovation gate.  A rejected
        measurement leaves the state unchanged.
        """
        if not self.initialized:
            self.reset(position, rotation, timestamp)
            stamp = float(timestamp)
            if math.isfinite(stamp) and stamp > self.last_measurement_time:
                self.last_measurement_time = stamp
            self.last_confidence = float(confidence)
            return {"accepted": True, "nis": 0.0, "correction": 0.0, "angle": 0.0}

        dt = max(0.0, float(timestamp) - self.last_update_time)
        if _native is not None:
            native_result = None
            try:
                engine = self._native_filter_engine()
                if engine is not None:
                    native_result = engine.update(
                        dt,
                        float(confidence),
                        position,
                        rotation,
                        position_covariance,
                        orientation_covariance,
                    )
            except Exception:
                native_result = None
            if native_result is None or native_result is NotImplemented:
                try:
                    linear_noise, angular_noise, adaptive, static_scale = (
                        self._native_noise_config()
                    )
                    native_result = _native.ekf_update(
                        self.position,
                        self.velocity,
                        self.rotation,
                        self.angular_velocity,
                        self.linear_acceleration,
                        self.angular_acceleration,
                        self.covariance,
                        dt,
                        self._acceleration_gain(dt),
                        linear_noise,
                        angular_noise,
                        adaptive,
                        static_scale,
                        self.stationary_speed_m_s,
                        self.moving_speed_m_s,
                        self.acceleration_tau_s,
                        self.acceleration_clamp,
                        self.angular_acceleration_clamp,
                        position,
                        rotation,
                        position_covariance,
                        orientation_covariance,
                        float(confidence),
                    )
                except Exception:
                    native_result = None
            if native_result is not None and native_result is not NotImplemented:
                (
                    accepted,
                    nis,
                    residual_position_norm,
                    residual_angle_norm,
                    gate_rejected,
                ) = native_result
                nis = float(nis)
                if gate_rejected:
                    self.nis_gate_rejections += 1
                if not accepted:
                    self.rejected_count += 1
                    self._advance_clock(timestamp)
                    return None
                return self._finish_accepted_update(
                    timestamp,
                    confidence,
                    nis,
                    residual_position_norm,
                    residual_angle_norm,
                )

        if dt > 0.0:
            state = self._nominal_state()
            # The post-update covariance is stabilised below on every path;
            # deferring the check here avoids a redundant Cholesky
            # factorisation on each accepted frame.
            self._propagate(
                state, dt, self._acceleration_gain(dt), stabilize=False
            )
            self.position = state["position"]
            self.velocity = state["velocity"]
            self.rotation = state["rotation"]
            self.angular_velocity = state["angular_velocity"]
            self.covariance = state["covariance"]

        measured_position = np.asarray(position, dtype=np.float64).reshape(3)
        measured_rotation = normalize(rotation)
        residual_position = measured_position - self.position
        residual_rotation = to_rotvec(multiply(measured_rotation, conjugate(self.rotation)))

        position_covariance = np.asarray(position_covariance, dtype=np.float64).reshape(3, 3)
        orientation_covariance = np.asarray(
            orientation_covariance, dtype=np.float64
        ).reshape(3, 3)
        # A less reliable detection gets a larger measurement covariance.
        scale = 1.0 / max(0.05, min(1.0, float(confidence)))
        position_covariance = position_covariance * scale
        orientation_covariance = orientation_covariance * scale

        covariance = self.covariance
        # H selects position rows 0:3 and rotation error rows 6:9.  Computing
        # H P and H P H^T by slicing avoids two dense matmuls per update.
        hp = np.empty((6, 12), dtype=np.float64)
        hp[0:3, :] = covariance[0:3, :]
        hp[3:6, :] = covariance[6:9, :]
        innovation_covariance = np.empty((6, 6), dtype=np.float64)
        innovation_covariance[0:3, 0:3] = covariance[0:3, 0:3] + position_covariance
        innovation_covariance[0:3, 3:6] = covariance[0:3, 6:9]
        innovation_covariance[3:6, 0:3] = covariance[6:9, 0:3]
        innovation_covariance[3:6, 3:6] = (
            covariance[6:9, 6:9] + orientation_covariance
        )
        residual = np.empty(6, dtype=np.float64)
        residual[0:3] = residual_position
        residual[3:6] = residual_rotation
        # Solve the innovation covariance against the residual and H P in one
        # call on the common accepted path; forming S^-1 is slower and less
        # stable.
        rhs = np.empty((6, 13), dtype=np.float64)
        rhs[:, 0] = residual
        rhs[:, 1:] = hp
        solved_both = None
        try:
            solved_both = np.linalg.solve(innovation_covariance, rhs)
            nis = float(residual @ solved_both[:, 0])
        except np.linalg.LinAlgError:
            nis = float("inf")

        gate = 25.0  # chi-square 6 DOF, ~99.97%
        if not math.isfinite(nis):
            self.covariance = self._stabilize_covariance(self.covariance)
            self.rejected_count += 1
            self.nis_gate_rejections += 1
            self._advance_clock(timestamp)
            return None
        if nis > gate:
            # Down-weight instead of immediately discarding: one bad pixel
            # cluster should not freeze tracking, but two consecutive gross
            # outliers trigger the reacquisition path in TrackedObject.
            self.nis_gate_rejections += 1
            inflation = min(64.0, nis / gate)
            innovation_covariance[0:3, 0:3] += position_covariance * (inflation - 1.0)
            innovation_covariance[3:6, 3:6] += (
                orientation_covariance * (inflation - 1.0)
            )
            solved_both = None
            try:
                solved_both = np.linalg.solve(innovation_covariance, rhs)
                nis = float(residual @ solved_both[:, 0])
            except np.linalg.LinAlgError:
                self.covariance = self._stabilize_covariance(self.covariance)
                self.rejected_count += 1
                self._advance_clock(timestamp)
                return None
            if nis > gate * 2.0:
                self.covariance = self._stabilize_covariance(self.covariance)
                self.rejected_count += 1
                self._advance_clock(timestamp)
                return None

        if solved_both is None:
            try:
                solved_both = np.linalg.solve(innovation_covariance, rhs)
            except np.linalg.LinAlgError:
                self.covariance = self._stabilize_covariance(self.covariance)
                self.rejected_count += 1
                self._advance_clock(timestamp)
                return None
        gain = solved_both[:, 1:].T
        correction = gain @ residual
        if not np.all(np.isfinite(correction)):
            self.covariance = self._stabilize_covariance(self.covariance)
            self.rejected_count += 1
            self._advance_clock(timestamp)
            return None

        self.position = self.position + correction[0:3]
        self.velocity = self.velocity + correction[3:6]
        self.rotation = normalize(
            multiply(from_rotvec(correction[6:9]), self.rotation)
        )
        self.angular_velocity = self.angular_velocity + correction[9:12]

        # P_new = (I - K H) P = P - K (H P).  The Joseph form is algebraically
        # identical for the optimal gain; the compact form saves three 12x12
        # matmuls and _stabilize_covariance symmetrises/floors it afterwards.
        self.covariance = self._stabilize_covariance(covariance - gain @ hp)

        # Acceleration is derived from the velocity correction, then smoothed
        # with a time-aware first-order filter.  A genuine direction change
        # produces a large correction in one frame; the smoothing prevents
        # that single frame from driving the prediction.  Since the update is
        # additive, the velocity delta is exactly the correction slice.
        if dt > 1e-3:
            measured_acceleration = correction[3:6] / dt
            measured_angular_acceleration = correction[9:12] / dt
            blend = 1.0 - math.exp(-dt / self.acceleration_tau_s)
            self.linear_acceleration += blend * (
                measured_acceleration - self.linear_acceleration
            )
            self.angular_acceleration += blend * (
                measured_angular_acceleration - self.angular_acceleration
            )
            speed = math.hypot(
                float(self.linear_acceleration[0]),
                float(self.linear_acceleration[1]),
                float(self.linear_acceleration[2]),
            )
            if speed > self.acceleration_clamp:
                self.linear_acceleration *= self.acceleration_clamp / speed
            angular_speed = math.hypot(
                float(self.angular_acceleration[0]),
                float(self.angular_acceleration[1]),
                float(self.angular_acceleration[2]),
            )
            if angular_speed > self.angular_acceleration_clamp:
                self.angular_acceleration *= (
                    self.angular_acceleration_clamp / angular_speed
                )

        return self._finish_accepted_update(
            timestamp,
            confidence,
            nis,
            math.hypot(
                float(residual_position[0]),
                float(residual_position[1]),
                float(residual_position[2]),
            ),
            math.hypot(
                float(residual_rotation[0]),
                float(residual_rotation[1]),
                float(residual_rotation[2]),
            ),
        )

    def _nominal_state(self) -> dict:
        return {
            "position": self.position,
            "velocity": self.velocity,
            "rotation": self.rotation,
            "angular_velocity": self.angular_velocity,
            "covariance": self.covariance,
        }

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    @property
    def position_sigma(self) -> float:
        return _covariance_sigmas(self.covariance)[0]

    @property
    def orientation_sigma(self) -> float:
        return _covariance_sigmas(self.covariance)[1]


@dataclass(slots=True)
class _Blend:
    start_position: np.ndarray
    start_rotation: np.ndarray
    started_at: float
    duration: float

    def done(self, now: float) -> bool:
        return now >= self.started_at + self.duration


class TrackedObject:
    """Independent state machine and filter for one board-tracked object."""

    def __init__(
        self,
        name: str,
        primary_marker_id: int,
        *,
        process_noise: float = 1.0,
        angular_process_noise: float = 2.0,
        adaptive_noise: bool = True,
        static_noise_scale: float = 0.2,
        max_prediction_s: float = 1.0,
        hold_time_s: float = 0.22,
        lost_timeout_s: float = 1.0,
        reacquire_frames: int = 3,
        reacquire_blend_s: float = 0.16,
        reinitialize_gap_s: float = 0.30,
        lost_position_sigma_m: float = 0.5,
        lost_orientation_sigma_deg: float = 30.0,
        min_markers_tracking: int = 3,
        max_reprojection_px: float = 4.0,
        min_confidence: float = 0.25,
        acceleration_tau_s: float = 0.12,
        min_central_marker_fraction: float = 0.12,
    ):
        self.name = str(name)
        self.primary_marker_id = int(primary_marker_id)
        self.hold_time_s = max(0.02, float(hold_time_s))
        self.lost_timeout_s = max(self.hold_time_s, float(lost_timeout_s))
        self.reacquire_frames = max(1, int(reacquire_frames))
        self.reacquire_blend_s = max(0.0, float(reacquire_blend_s))
        self.reinitialize_gap_s = max(0.0, float(reinitialize_gap_s))
        self.lost_position_sigma_m = max(0.01, float(lost_position_sigma_m))
        self.lost_orientation_sigma = math.radians(
            max(0.1, float(lost_orientation_sigma_deg))
        )
        self.min_markers_tracking = max(1, int(min_markers_tracking))
        self.max_reprojection_px = max(0.1, float(max_reprojection_px))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        # A central-marker-only measurement is accepted for (re)acquisition
        # only when the marker is large in the image, i.e. the board is close
        # enough that its 40 mm periphery can legitimately fall outside the
        # frame.  This preserves the rejection of tiny false marker seeds.
        self.min_central_marker_fraction = max(
            0.0, min(1.0, float(min_central_marker_fraction))
        )
        self.filter = _ErrorStateEkf(
            linear_acceleration_noise=process_noise,
            angular_acceleration_noise=angular_process_noise,
            acceleration_tau_s=acceleration_tau_s,
            max_prediction_s=max_prediction_s,
            adaptive_noise=adaptive_noise,
            static_noise_scale=static_noise_scale,
            noise_gain=_TRACKED_NOISE_GAIN,
        )
        self.state = TrackingState.LOST
        self.last_detection_time = 0.0
        self.last_update_time = 0.0
        self.last_capture_time = 0.0
        self.last_measurement_confidence = 0.0
        self.last_reprojection_error = 0.0
        self.last_marker_count = 0
        self.last_distance = 0.0
        self.reacquire_streak = 0
        self.rejected_streak = 0
        self._accepted_count = 0
        self._blend: Optional[_Blend] = None
        self._last_output: Optional[ObjectPose] = None
        self._motion_position: Optional[np.ndarray] = None
        self._motion_rotation: Optional[np.ndarray] = None
        self._motion_time = 0.0
        self._motion_speed = 0.0
        self._motion_angular_speed = 0.0
        # Reusable scratch covariance for throwaway EKF predictions in
        # ``pose_at``; only the two 3x3 sigma blocks are read before the next
        # locked call overwrites it.
        self._prediction_covariance = np.empty((12, 12), dtype=np.float64)
        self._lock = threading.RLock()

    @property
    def accepted_count(self) -> int:
        """Monotonic count of observations accepted by the state machine."""
        with self._lock:
            return self._accepted_count

    def set_process_noise(
        self, process_noise: float, angular_process_noise: float
    ) -> None:
        """Retune the EKF process noise live without resetting filter state."""
        try:
            process = float(process_noise)
            angular = float(angular_process_noise)
        except (TypeError, ValueError, OverflowError):
            return
        if not (math.isfinite(process) and math.isfinite(angular)):
            return
        with self._lock:
            self.filter.linear_acceleration_noise = max(1e-3, process)
            self.filter.angular_acceleration_noise = max(1e-3, angular)

    def _reset_motion_estimate(
        self, measurement: ObjectMeasurement, capture: float
    ) -> None:
        self._motion_position = measurement.position.copy()
        self._motion_rotation = measurement.rotation.copy()
        self._motion_time = capture
        self._motion_speed = 0.0
        self._motion_angular_speed = 0.0
        self.filter.noise_gain = 1.0

    def _note_accepted_motion(
        self, measurement: ObjectMeasurement, capture: float
    ) -> None:
        previous = self._motion_position
        previous_time = self._motion_time
        if previous is None or capture <= previous_time:
            self._motion_position = measurement.position.copy()
            self._motion_rotation = measurement.rotation.copy()
            self._motion_time = capture
            return
        dt = capture - previous_time
        if dt <= 1e-6:
            return
        max_dt = min(dt, 0.5)
        alpha = 1.0 - math.exp(-max_dt / _MOTION_POSITION_TAU_S)
        position = measurement.position
        px = float(previous[0])
        py = float(previous[1])
        pz = float(previous[2])
        dx = float(position[0]) - px
        dy = float(position[1]) - py
        dz = float(position[2]) - pz
        self._motion_position = np.array(
            [px + alpha * dx, py + alpha * dy, pz + alpha * dz],
            dtype=np.float64,
        )
        self._motion_time = capture
        instantaneous = (
            math.sqrt(dx * dx + dy * dy + dz * dz) / _MOTION_POSITION_TAU_S
        )
        speed_alpha = 1.0 - math.exp(-max_dt / _MOTION_SPEED_TAU_S)
        self._motion_speed += speed_alpha * (instantaneous - self._motion_speed)

        previous_rotation = self._motion_rotation
        rotation = measurement.rotation
        if previous_rotation is not None:
            dot = abs(
                float(rotation[0]) * float(previous_rotation[0])
                + float(rotation[1]) * float(previous_rotation[1])
                + float(rotation[2]) * float(previous_rotation[2])
                + float(rotation[3]) * float(previous_rotation[3])
            )
            angular_instant = 2.0 * math.acos(min(1.0, dot)) / max(dt, 1e-6)
        else:
            angular_instant = 0.0
        self._motion_rotation = rotation.copy()
        angular_alpha = 1.0 - math.exp(-max_dt / _MOTION_ANGULAR_TAU_S)
        self._motion_angular_speed += angular_alpha * (
            angular_instant - self._motion_angular_speed
        )

        linear_amount = (
            self._motion_speed - _MOTION_STATIONARY_SPEED_M_S
        ) / _MOTION_LINEAR_SPAN_M_S
        if math.isnan(linear_amount) or linear_amount < 0.0:
            linear_amount = 0.0
        elif linear_amount > 1.0:
            linear_amount = 1.0
        linear_amount = linear_amount * linear_amount * (3.0 - 2.0 * linear_amount)
        angular_amount = (
            self._motion_angular_speed - _MOTION_STATIONARY_ANGULAR_RAD_S
        ) / _MOTION_ANGULAR_SPAN_RAD_S
        if math.isnan(angular_amount) or angular_amount < 0.0:
            angular_amount = 0.0
        elif angular_amount > 1.0:
            angular_amount = 1.0
        angular_amount = (
            angular_amount * angular_amount * (3.0 - 2.0 * angular_amount)
        )
        amount = max(linear_amount, angular_amount)
        gain = 1.0 + (_TRACKED_NOISE_GAIN - 1.0) * amount
        # Quantise the gain so the native engine configuration rarely changes
        # during slowly varying motion.
        self.filter.noise_gain = round(gain * 4.0) / 4.0

    def _mark_accepted(self, capture: float, stamp: float) -> None:
        first = self._accepted_count == 0
        self._accepted_count += 1
        if first or capture > self.last_detection_time:
            self.last_detection_time = capture
        if first or capture > self.last_capture_time:
            self.last_capture_time = capture
        if first or stamp > self.last_update_time:
            self.last_update_time = stamp

    # ------------------------------------------------------------------
    # Observation handling
    # ------------------------------------------------------------------
    def observe(
        self, measurement: ObjectMeasurement, now: Optional[float] = None
    ) -> TrackingState:
        """Feed one validated board measurement into the filter/state machine.

        ``now`` defaults to the measurement's capture timestamp.  Every
        timestamp in the tracker therefore shares one timebase; processing
        time is carried separately in ``measurement.detection_time``.
        """
        return self._observe_internal(measurement, now)[0]

    def _observe_internal(
        self,
        measurement: ObjectMeasurement,
        now: Optional[float] = None,
        *,
        remember_output: bool = True,
    ) -> tuple[TrackingState, bool]:
        """Observe one measurement and report whether it was accepted.

        The internal return value lets the tracking hot path learn whether
        the state machine accepted the measurement without re-acquiring the
        state lock through :attr:`accepted_count`.  Public callers keep the
        :meth:`observe` signature and return value.
        """
        capture = float(measurement.capture_time)
        stamp = capture if now is None else float(now)
        with self._lock:
            if not (math.isfinite(capture) and math.isfinite(stamp)):
                return self.state, False
            if (
                not measurement.valid
                or not math.isfinite(measurement.confidence)
                or not math.isfinite(measurement.reprojection_error)
            ):
                # ObjectMeasurement.__post_init__ validates all array fields
                # and sets ``valid``; avoid re-running the same finite scans
                # on every accepted frame.
                return self.state, False
            had_state = self.filter.initialized
            if had_state and (
                capture < self.last_capture_time
                or stamp < self.last_update_time
            ):
                # An out-of-order measurement must not roll the state machine
                # or filter back behind already-processed frames.
                return self.state, False
            gap = (
                capture - self.last_detection_time
                if self._accepted_count > 0
                else math.inf
            )
            previous_state = self.state
            quality_ok = (
                measurement.reprojection_error <= self.max_reprojection_px
                and measurement.confidence >= self.min_confidence
            )
            good_measurement = (
                measurement.marker_count >= self.min_markers_tracking
                and quality_ok
            )
            central_only = (
                measurement.marker_count == 1
                and len(measurement.marker_ids) == 1
                and int(measurement.marker_ids[0]) == self.primary_marker_id
            )
            # Two or more markers on the same rigid board determine its pose
            # even below the preferred tracking threshold.  Accept them as a
            # degraded measurement so a partially occluded/cropped board
            # acquires, degrades and reacquires instead of staying LOST while
            # its markers are still solved and drawn.
            pair_measurement = measurement.marker_count >= 2 and quality_ok
            strong_central = (
                central_only
                and measurement.primary_marker_fraction
                >= self.min_central_marker_fraction
                and quality_ok
            )
            acceptable_measurement = (
                good_measurement or pair_measurement or strong_central
            )

            if not had_state:
                # A lone peripheral marker (or other low-quality solve) must
                # not seed the filter or publish a pose.  A large, low-error
                # central marker is still allowed to acquire at DEGRADED,
                # because close to the camera the peripheral markers can leave
                # the field of view while the board remains perfectly usable.
                if not acceptable_measurement:
                    self.rejected_streak += 1
                    return self.state, False
                self.filter.reset(
                    measurement.position,
                    measurement.rotation,
                    capture,
                    position_sigma=max(0.005, measurement.position_sigma),
                    orientation_sigma=max(math.radians(0.1), measurement.orientation_sigma),
                )
                self.state = (
                    TrackingState.TRACKING if good_measurement else TrackingState.DEGRADED
                )
                self._mark_accepted(capture, stamp)
                self._accept_metadata(measurement)
                self._reset_motion_estimate(measurement, capture)
                if remember_output:
                    self._remember_output()
                return self.state, True

            reinitialize = (
                previous_state == TrackingState.LOST
                or gap > self.reinitialize_gap_s
                or self.rejected_streak >= self.reacquire_frames
            )
            if reinitialize:
                # Never re-anchor the filter on a lone peripheral marker.  A
                # close central marker is a valid degraded reacquisition.
                if not acceptable_measurement:
                    self.rejected_streak += 1
                    if self.state in (
                        TrackingState.TRACKING,
                        TrackingState.DEGRADED,
                    ):
                        self.state = TrackingState.DEGRADED
                    return self.state, False
                # A long interruption invalidates velocity.  Restart from the
                # measurement and blend the visible output over a short window
                # so the virtual object does not snap.
                self.filter.reset(
                    measurement.position,
                    measurement.rotation,
                    capture,
                    position_sigma=max(0.005, measurement.position_sigma),
                    orientation_sigma=max(math.radians(0.1), measurement.orientation_sigma),
                )
                self.state = TrackingState.REACQUIRING
                self.reacquire_streak = 1
                self.rejected_streak = 0
                start = self._last_output
                if start is not None:
                    self._blend = _Blend(
                        start_position=start.position.copy(),
                        start_rotation=start.rotation.copy(),
                        started_at=stamp,
                        duration=self.reacquire_blend_s,
                    )
                self._mark_accepted(capture, stamp)
                self._accept_metadata(measurement)
                self._reset_motion_estimate(measurement, capture)
                if remember_output:
                    self._remember_output()
                return self.state, True

            # During prediction/reacquisition the estimate is already
            # uncertain; inflate the measurement covariance so the correction
            # is gradual instead of a snap.  On the common TRACKING path the
            # filter only reads the covariances, so skip the two copies.
            position_covariance = measurement.position_covariance
            orientation_covariance = measurement.orientation_covariance
            confidence = measurement.confidence
            if previous_state in (TrackingState.PREDICTING, TrackingState.REACQUIRING):
                position_covariance = position_covariance.copy()
                orientation_covariance = orientation_covariance.copy()
                position_covariance *= 2.5
                orientation_covariance *= 2.5
                confidence *= 0.8

            diagnostics = self.filter.update(
                measurement.position,
                measurement.rotation,
                position_covariance,
                orientation_covariance,
                confidence,
                capture,
            )
            if diagnostics is None:
                self.rejected_streak += 1
                self.state = (
                    TrackingState.DEGRADED
                    if previous_state
                    in (TrackingState.TRACKING, TrackingState.DEGRADED)
                    else TrackingState.PREDICTING
                )
                if self.rejected_streak >= self.reacquire_frames:
                    self.state = TrackingState.REACQUIRING
                return self.state, False

            self.rejected_streak = 0
            self._mark_accepted(capture, stamp)
            self._accept_metadata(measurement)
            self._note_accepted_motion(measurement, capture)

            if previous_state in (
                TrackingState.PREDICTING,
                TrackingState.REACQUIRING,
                TrackingState.LOST,
            ):
                self.reacquire_streak += 1
                if self.reacquire_streak >= self.reacquire_frames:
                    if good_measurement:
                        self.state = TrackingState.TRACKING
                        self.reacquire_streak = 0
                    elif acceptable_measurement:
                        self.state = TrackingState.DEGRADED
                        self.reacquire_streak = 0
                    else:
                        self.state = TrackingState.REACQUIRING
                else:
                    self.state = TrackingState.REACQUIRING
            elif good_measurement:
                self.state = TrackingState.TRACKING
            else:
                self.state = TrackingState.DEGRADED
            if remember_output:
                self._remember_output()
            return self.state, True

    def _accept_metadata(self, measurement: ObjectMeasurement) -> None:
        self.last_measurement_confidence = float(measurement.confidence)
        self.last_reprojection_error = float(measurement.reprojection_error)
        self.last_marker_count = int(measurement.marker_count)
        try:
            distance = float(measurement.distance)
        except (TypeError, ValueError, OverflowError):
            distance = 0.0
        self.last_distance = distance if math.isfinite(distance) else 0.0

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    def pose_at(self, now: float) -> Optional[ObjectPose]:
        """Return the estimated pose at ``now`` or ``None`` before acquisition.

        The caller decides whether to ask for an earlier measurement time or
        for a future display time; this method never adds a hidden horizon.
        """
        stamp = float(now)
        if not math.isfinite(stamp):
            # An invalid query time must not predict to a bogus horizon or
            # advance the state machine into LOST.
            return None
        with self._lock:
            if not self.filter.initialized:
                return None
            age = max(0.0, stamp - self.last_detection_time)
            if self.state not in (TrackingState.LOST,):
                if age > self.lost_timeout_s:
                    self.state = TrackingState.LOST
                elif age > self.hold_time_s and self.state != TrackingState.REACQUIRING:
                    self.state = TrackingState.PREDICTING

            # On the common immediate-read path ``stamp`` is the just-updated
            # filter time, so there is nothing to propagate.  Building the
            # output from the filter arrays directly avoids copying the full
            # 12x12 covariance just to read two 3x3 sigmas from it.
            filter_state = self.filter
            stamp_time = float(stamp)
            last_update = filter_state.last_update_time
            if stamp_time <= last_update:
                covariance = filter_state.covariance
                output_arrays = (
                    filter_state.position.copy(),
                    filter_state.rotation.copy(),
                    filter_state.velocity.copy(),
                    filter_state.angular_velocity.copy(),
                )
            else:
                horizon = max(0.0, stamp_time - last_update)
                max_prediction = filter_state.max_prediction_s
                limited = (
                    min(horizon, max_prediction)
                    if max_prediction > 0
                    else horizon
                )
                if limited > 0.0:
                    # Predicted covariance is only sampled for the two sigmas,
                    # so reuse a private scratch buffer instead of allocating
                    # and zeroing a fresh 12x12 matrix for every output pose.
                    (
                        output_position,
                        output_rotation,
                        output_velocity,
                        output_angular_velocity,
                        covariance,
                    ) = filter_state._predict_arrays(
                        limited, self._prediction_covariance
                    )
                    output_arrays = (
                        output_position,
                        output_rotation,
                        output_velocity,
                        output_angular_velocity,
                    )
                else:
                    # A zero prediction cap behaves like the immediate path;
                    # copying the covariance is unnecessary since only the
                    # sigma values are read.
                    covariance = filter_state.covariance
                    output_arrays = (
                        filter_state.position.copy(),
                        filter_state.rotation.copy(),
                        filter_state.velocity.copy(),
                        filter_state.angular_velocity.copy(),
                    )
            position_sigma, orientation_sigma = _covariance_sigmas(covariance)
            if (
                self.state != TrackingState.LOST
                and (
                    position_sigma > self.lost_position_sigma_m
                    or orientation_sigma > self.lost_orientation_sigma
                )
            ):
                if age >= self.lost_timeout_s:
                    self.state = TrackingState.LOST

            confidence = (
                self.last_measurement_confidence
                * math.exp(-age / max(0.05, self.hold_time_s))
                * math.exp(-position_sigma / max(0.05, self.lost_position_sigma_m))
            )
            confidence = float(max(0.0, min(1.0, confidence)))
            output = ObjectPose(
                output_arrays[0],
                output_arrays[1],
                output_arrays[2],
                output_arrays[3],
                self.filter.linear_acceleration.copy(),
                self.filter.angular_acceleration.copy(),
                float(position_sigma),
                float(orientation_sigma),
                confidence,
                self.state,
                stamp,
                self.last_capture_time,
                self.last_detection_time,
                self.last_measurement_confidence,
                self.last_reprojection_error,
                self.last_marker_count,
                self.last_distance,
                self.state != TrackingState.LOST,
            )
            if self._blend is not None:
                blend = self._blend
                if blend.done(stamp) or blend.duration <= 0.0:
                    self._blend = None
                else:
                    alpha = (stamp - blend.started_at) / blend.duration
                    alpha = max(0.0, min(1.0, alpha))
                    # Smoothstep avoids a velocity discontinuity at both ends.
                    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                    output.position = (
                        blend.start_position * (1.0 - alpha) + output.position * alpha
                    )
                    output.rotation = slerp(
                        blend.start_rotation, output.rotation, alpha
                    )
            self._last_output = output
            return output

    def _remember_output(self) -> None:
        # Store the current filtered pose for the next reacquisition blend.
        position_sigma, orientation_sigma = _covariance_sigmas(self.filter.covariance)
        output = ObjectPose(
            position=self.filter.position.copy(),
            rotation=self.filter.rotation.copy(),
            velocity=self.filter.velocity.copy(),
            angular_velocity=self.filter.angular_velocity.copy(),
            linear_acceleration=self.filter.linear_acceleration.copy(),
            angular_acceleration=self.filter.angular_acceleration.copy(),
            position_sigma=position_sigma,
            orientation_sigma=orientation_sigma,
            confidence=self.last_measurement_confidence,
            state=self.state,
            timestamp=self.last_update_time,
            capture_time=self.last_capture_time,
            last_detection_time=self.last_detection_time,
            measurement_confidence=self.last_measurement_confidence,
            reprojection_error=self.last_reprojection_error,
            marker_count=self.last_marker_count,
            distance=self.last_distance,
            valid=True,
        )
        self._last_output = output

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            pose = self._last_output
            position_sigma, orientation_sigma = _covariance_sigmas(
                self.filter.covariance
            )
            return {
                "name": self.name,
                "primary_marker_id": self.primary_marker_id,
                "state": self.state.value,
                "confidence": round(float(self.last_measurement_confidence), 3),
                "reprojection_error": round(float(self.last_reprojection_error), 3),
                "marker_count": int(self.last_marker_count),
                "distance": round(float(self.last_distance), 3),
                "position_sigma": round(float(position_sigma), 4),
                "orientation_sigma_deg": round(
                    math.degrees(orientation_sigma), 3
                ),
                "velocity": [round(float(value), 4) for value in self.filter.velocity],
                "angular_velocity": [
                    round(float(value), 4) for value in self.filter.angular_velocity
                ],
                "linear_acceleration": [
                    round(float(value), 4)
                    for value in self.filter.linear_acceleration
                ],
                "last_detection_age": round(
                    max(0.0, time.monotonic() - self.last_detection_time), 3
                ),
                "pose": (
                    None
                    if pose is None
                    else {
                        "position": [round(float(value), 5) for value in pose.position],
                        "rotation": [round(float(value), 5) for value in pose.rotation],
                        "timestamp": round(float(pose.timestamp), 6),
                    }
                ),
            }


__all__ = [
    "ObjectMeasurement",
    "ObjectPose",
    "TrackingState",
    "TrackedObject",
]
