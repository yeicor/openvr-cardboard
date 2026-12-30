"""Small, dependency-free temporal filters used by tracking and fusion.

The One-Euro filters (Casiez et al., CHI 2012) smooth slow motion heavily while
staying responsive when the signal moves quickly. They are shared by marker,
landmark and device-pose smoothing so every tracking stage has the same
behaviour and can be tuned from one place.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .mathutil import (
    IDENTITY,
    clamp,
)

_TWO_PI = 2.0 * math.pi
_ISFINITE = math.isfinite
_FLOAT64_DTYPE = np.dtype(np.float64)


def _finite_vector(value, length: int, fallback=None) -> np.ndarray:
    # Pose velocities and other tracking vectors are already contiguous
    # float64 arrays on the hot path.  Scalar checks avoid the NumPy
    # ``isfinite``/``all`` dispatch that dominated this helper in preview pose
    # extrapolation while preserving the exact view, dtype and fallback
    # semantics for every other input.
    if (
        type(value) is np.ndarray
        and value.dtype is _FLOAT64_DTYPE
        and value.ndim == 1
    ):
        if length == 3 and value.shape == (3,):
            if (
                _ISFINITE(value[0])
                and _ISFINITE(value[1])
                and _ISFINITE(value[2])
            ):
                return value.reshape(3)
            if fallback is None:
                return np.zeros(3, dtype=np.float64)
        elif value.shape[0] == length:
            finite = True
            for item in value:
                if not _ISFINITE(item):
                    finite = False
                    break
            if finite:
                return value.reshape(length)
            if fallback is None:
                return np.zeros(length, dtype=np.float64)
    try:
        result = np.asarray(value, dtype=np.float64).reshape(length)
    except (TypeError, ValueError, OverflowError):
        result = None
    if result is None or not np.all(np.isfinite(result)):
        if fallback is None:
            return np.zeros(length, dtype=np.float64)
        return np.asarray(fallback, dtype=np.float64).reshape(length).copy()
    return result


def _smoothing_factor(cutoff_hz: float, dt: float) -> float:
    """One-Euro low-pass alpha. A zero cutoff disables smoothing."""
    if not _ISFINITE(cutoff_hz) or cutoff_hz <= 0.0 or dt <= 0.0:
        return 1.0
    tau = 1.0 / (_TWO_PI * cutoff_hz)
    return clamp(dt / (dt + tau), 0.0, 1.0)


class OneEuroFilter:
    """Scalar One-Euro filter (Casiez et al., CHI 2012)."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        derivative_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self.reset()

    @property
    def derivative_cutoff(self) -> float:
        return self._derivative_cutoff

    @derivative_cutoff.setter
    def derivative_cutoff(self, value: float) -> None:
        cutoff = float(value)
        self._derivative_cutoff = cutoff
        if math.isfinite(cutoff) and cutoff > 0.0:
            self._derivative_tau: Optional[float] = 1.0 / (_TWO_PI * cutoff)
        else:
            self._derivative_tau = None

    def reset(self) -> None:
        self._initialized = False
        self._last_time = 0.0
        self._last_raw = 0.0
        self._last_value = 0.0
        self._derivative = 0.0

    @property
    def initialized(self) -> bool:
        return self._initialized

    def filter(self, value: float, timestamp: float) -> float:
        isfinite = _ISFINITE
        if type(value) is not float:
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                return self._last_value if self._initialized else 0.0
        if not isfinite(value):
            return self._last_value if self._initialized else 0.0
        if type(timestamp) is not float:
            try:
                timestamp = float(timestamp)
            except (TypeError, ValueError, OverflowError):
                timestamp = float("nan")
        if not isfinite(timestamp):
            # Without a usable clock, hold the smoothed value instead of
            # leaking a raw spike through the filter.
            return self._last_value if self._initialized else value

        if not self._initialized:
            self._initialized = True
            self._last_time = timestamp
            self._last_raw = value
            self._last_value = value
            self._derivative = 0.0
            return value

        dt = timestamp - self._last_time
        if dt <= 0.0:
            # Duplicate or out-of-order sample: hold without mutating state so
            # the rejected value cannot contaminate the next derivative.
            return self._last_value
        if dt > 1.0:
            # Reacquisition after a long gap should not drag old state along.
            self.reset()
            return self.filter(value, timestamp)

        raw_derivative = (value - self._last_raw) / dt
        tau = self._derivative_tau
        if tau is None:
            alpha_d = 1.0
        else:
            alpha_d = dt / (dt + tau)
        self._derivative = alpha_d * raw_derivative + (1.0 - alpha_d) * self._derivative

        cutoff = self.min_cutoff + self.beta * abs(self._derivative)
        if not isfinite(cutoff) or cutoff <= 0.0:
            alpha = 1.0
        else:
            tau = 1.0 / (_TWO_PI * cutoff)
            alpha = dt / (dt + tau)
        self._last_value = alpha * value + (1.0 - alpha) * self._last_value
        self._last_raw = value
        self._last_time = timestamp
        return self._last_value

    @property
    def value(self) -> float:
        return self._last_value


class OneEuroVec3:
    """Component-wise One-Euro filter for 3-vectors."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        derivative_cutoff: float = 1.0,
    ):
        self.filters = [
            OneEuroFilter(min_cutoff, beta, derivative_cutoff) for _ in range(3)
        ]

    @property
    def initialized(self) -> bool:
        return all(item.initialized for item in self.filters)

    def reset(self) -> None:
        for item in self.filters:
            item.reset()

    def filter(self, value, timestamp: float) -> np.ndarray:
        # Sanitize per axis: each OneEuroFilter holds its previous value for a
        # non-finite component, so one corrupt coordinate cannot zero the
        # others or drag valid filter state toward the origin.  Extract the
        # three components without materialising an intermediate array on the
        # common float64-array and tuple/list paths.
        if (
            type(value) is np.ndarray
            and value.dtype is _FLOAT64_DTYPE
            and value.ndim == 1
            and value.shape[0] == 3
        ):
            x, y, z = value.tolist()
        elif isinstance(value, (tuple, list)) and len(value) == 3:
            try:
                x = float(value[0])
                y = float(value[1])
                z = float(value[2])
            except (TypeError, ValueError, OverflowError):
                x = y = z = float("nan")
        else:
            try:
                vector = np.asarray(value, dtype=np.float64).reshape(3)
                x = float(vector[0])
                y = float(vector[1])
                z = float(vector[2])
            except (TypeError, ValueError, OverflowError):
                x = y = z = float("nan")
        x_filter, y_filter, z_filter = self.filters
        result = np.empty(3, dtype=np.float64)
        result[0] = x_filter.filter(x, timestamp)
        result[1] = y_filter.filter(y, timestamp)
        result[2] = z_filter.filter(z, timestamp)
        return result


def _normalize4_components(
    x: float, y: float, z: float, w: float
) -> tuple[float, float, float, float]:
    """Component form of :func:`mathutil.normalize` for a 4-vector."""
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / length
    return x * inv, y * inv, z * inv, w * inv


def _quat4_array(
    x: float, y: float, z: float, w: float
) -> np.ndarray:
    return np.array([x, y, z, w], dtype=np.float64)


class AdaptiveQuaternionFilter:
    """One-Euro-style adaptive low-pass filter on orientations.

    The cutoff rises with angular speed so fast head movements stay responsive
    while slow jitter is smoothed. Filtering happens with slerp, which keeps the
    quaternion normalised and avoids the discontinuities of filtering Euler
    angles or rotation vectors around a fixed reference.
    """

    def __init__(self, min_cutoff: float = 2.0, beta: float = 0.1):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._initialized = False
        self._last_time = 0.0
        self._last_components = (0.0, 0.0, 0.0, 1.0)
        self._pending_components: Optional[
            tuple[float, float, float, float]
        ] = None
        self._pending_count = 0

    def _held(self) -> np.ndarray:
        if not self._initialized:
            return IDENTITY.copy()
        x, y, z, w = self._last_components
        return np.array((x, y, z, w), dtype=np.float64)

    def filter(self, quaternion, timestamp: float) -> np.ndarray:
        # Reject non-finite or degenerate quaternions before normalize() can
        # substitute identity: a corrupt sample must hold the last orientation
        # rather than pull the filter toward identity.
        if (
            type(quaternion) is np.ndarray
            and quaternion.dtype is _FLOAT64_DTYPE
            and quaternion.ndim == 1
            and quaternion.shape[0] >= 4
        ):
            raw = quaternion if quaternion.shape[0] == 4 else quaternion[:4]
            rx, ry, rz, rw = raw.tolist()
            if not (
                _ISFINITE(rx)
                and _ISFINITE(ry)
                and _ISFINITE(rz)
                and _ISFINITE(rw)
            ):
                return self._held()
        else:
            try:
                raw = np.asarray(quaternion, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError, OverflowError):
                return self._held()
            if raw.size < 4:
                return self._held()
            raw = raw[:4]
            if not np.all(np.isfinite(raw)):
                return self._held()
            rx, ry, rz, rw = raw.tolist()
        # NumPy norm uses the same dot reduction on contiguous 1-D arrays;
        # computing it directly avoids the generic norm dispatch overhead on
        # every tracked sample while preserving bit-identical rounding.
        if raw.flags.c_contiguous:
            length = math.sqrt(float(raw.dot(raw)))
        else:
            length = float(np.linalg.norm(raw))
        if not math.isfinite(length) or length < 1e-12:
            return self._held()
        # Scalar division matches ``raw / length`` bit for bit while avoiding
        # an intermediate normalized-array allocation on every sample.
        qx = rx / length
        qy = ry / length
        qz = rz / length
        qw = rw / length
        if type(timestamp) is not float:
            try:
                timestamp = float(timestamp)
            except (TypeError, ValueError, OverflowError):
                timestamp = float("nan")
        if not math.isfinite(timestamp):
            if self._initialized:
                return self._held()
            return np.array((qx, qy, qz, qw), dtype=np.float64)

        if not self._initialized:
            self._initialized = True
            self._last_time = timestamp
            self._last_components = (qx, qy, qz, qw)
            self._pending_components = None
            self._pending_count = 0
            return np.array((qx, qy, qz, qw), dtype=np.float64)

        dt = timestamp - self._last_time
        if dt <= 0.0:
            return self._held()
        if dt > 1.0:
            # Re-normalize the same q array the old recursive call received;
            # long gaps are rare and this preserves its exact rounding.
            q = np.array((qx, qy, qz, qw), dtype=np.float64)
            self.reset()
            return self.filter(q, timestamp)

        # Compute the normalized components once with the exact same scalar
        # arithmetic used by the quaternion helpers and reuse them for the
        # angle, glitch check and slerp.
        ax, ay, az, aw = _normalize4_components(*self._last_components)
        bx, by, bz, bw = _normalize4_components(qx, qy, qz, qw)
        a_norm = _quat4_array(ax, ay, az, aw)
        b_norm = _quat4_array(bx, by, bz, bw)
        dot = float(np.dot(a_norm, b_norm))
        angle = 2.0 * math.acos(max(-1.0, min(1.0, abs(dot))))
        if angle > math.radians(140.0):
            # A >140 degree single-frame jump is almost always a decoding or
            # tracking glitch.  Never raise alpha to chase it: hold the last
            # good orientation and wait for a short run of consistent samples
            # before accepting that the device really was teleported.
            pending = self._pending_components
            consistent = False
            if pending is not None:
                px, py, pz, pw = _normalize4_components(*pending)
                pending_dot = float(
                    np.dot(_quat4_array(px, py, pz, pw), b_norm)
                )
                pending_angle = 2.0 * math.acos(
                    max(-1.0, min(1.0, abs(pending_dot)))
                )
                consistent = pending_angle <= math.radians(25.0)
            sample = (qx, qy, qz, qw)
            if consistent:
                self._pending_count += 1
                self._pending_components = sample
            else:
                self._pending_components = sample
                self._pending_count = 1
            self._last_time = timestamp
            if self._pending_count >= 3:
                self._last_components = sample
                self._pending_components = None
                self._pending_count = 0
            return self._held()

        self._pending_components = None
        self._pending_count = 0
        angular_speed = angle / dt
        cutoff = self.min_cutoff + self.beta * angular_speed
        if cutoff <= 0.0:
            alpha = 1.0
        else:
            alpha = clamp(1.0 - math.exp(-2.0 * math.pi * cutoff * dt), 0.0, 1.0)

        # Inline slerp(a_norm, b_norm, alpha) using the same operation order
        # as mathutil.slerp.  The near-identity and spherical interpolation
        # branches keep their exact arithmetic and final normalization.
        if dot < 0.0:
            bx = -bx
            by = -by
            bz = -bz
            bw = -bw
            dot = -dot
        if dot > 0.9995:
            fx, fy, fz, fw = _normalize4_components(
                ax + alpha * (bx - ax),
                ay + alpha * (by - ay),
                az + alpha * (bz - az),
                aw + alpha * (bw - aw),
            )
        else:
            theta_0 = math.acos(max(-1.0, min(1.0, dot)))
            sin_theta_0 = math.sin(theta_0)
            theta = theta_0 * alpha
            s0 = math.sin(theta_0 - theta) / sin_theta_0
            s1 = math.sin(theta) / sin_theta_0
            fx, fy, fz, fw = _normalize4_components(
                s0 * ax + s1 * bx,
                s0 * ay + s1 * by,
                s0 * az + s1 * bz,
                s0 * aw + s1 * bw,
            )
        self._last_components = (fx, fy, fz, fw)
        self._last_time = timestamp
        return np.array((fx, fy, fz, fw), dtype=np.float64)

    @property
    def value(self) -> np.ndarray:
        return self._held()


class LandmarkSmoother:
    """One-Euro smoothing for a fixed-length set of 2D or 3D landmarks.

    MediaPipe already has optional temporal smoothing, but it is deliberately
    conservative and does not stop per-frame IPPE/pose jitter. Filtering the
    landmark coordinates before geometry also stabilises the depth estimated
    from shoulder/palm widths. Missing or low-visibility landmarks can be
    marked non-finite so the caller can skip them without resetting the filter
    for every other point.
    """

    def __init__(
        self,
        count: int,
        dimensions: int = 2,
        min_cutoff: float = 6.0,
        beta: float = 0.6,
        derivative_cutoff: float = 1.5,
    ):
        self.count = max(1, int(count))
        self.dimensions = max(1, int(dimensions))
        self.filters = [
            [
                OneEuroFilter(min_cutoff, beta, derivative_cutoff)
                for _ in range(self.dimensions)
            ]
            for _ in range(self.count)
        ]

    def reset(self) -> None:
        for row in self.filters:
            for item in row:
                item.reset()

    def filter(
        self,
        points,
        timestamp: float,
        weights: Optional[np.ndarray] = None,
        min_weight: float = 0.0,
    ) -> np.ndarray:
        try:
            values = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("landmarks must be numeric") from exc
        if values.ndim != 2 or values.shape[0] != self.count:
            raise ValueError(f"expected {self.count} landmarks")
        dimensions = self.dimensions
        if values.shape[1] < dimensions:
            raise ValueError(f"expected at least {dimensions} coordinates")

        has_weights = weights is not None
        try:
            stamp = float(timestamp)
        except (TypeError, ValueError, OverflowError):
            stamp = float("nan")
        finite_time = _ISFINITE(stamp)
        nan = float("nan")
        isfinite = _ISFINITE
        two_pi = _TWO_PI
        filters = self.filters
        count = self.count

        if dimensions == 2:
            rows = values[:, :2].tolist()
            for index in range(count):
                row = rows[index]
                if has_weights:
                    try:
                        weight = float(weights[index])  # type: ignore[index]
                    except (TypeError, ValueError, IndexError, OverflowError):
                        weight = 0.0
                    if (
                        not isfinite(weight)
                        or weight <= 0.0
                        or weight < min_weight
                    ):
                        row[0] = nan
                        row[1] = nan
                        continue
                items = filters[index]

                item = items[0]
                value = row[0]
                if not isfinite(value):
                    row[0] = nan
                elif not finite_time:
                    if item._initialized:
                        row[0] = item._last_value
                elif not item._initialized:
                    item._initialized = True
                    item._last_time = stamp
                    item._last_raw = value
                    item._last_value = value
                    item._derivative = 0.0
                else:
                    dt = stamp - item._last_time
                    if dt <= 0.0:
                        row[0] = item._last_value
                    elif dt > 1.0:
                        item._initialized = True
                        item._last_time = stamp
                        item._last_raw = value
                        item._last_value = value
                        item._derivative = 0.0
                    else:
                        raw_derivative = (value - item._last_raw) / dt
                        tau = item._derivative_tau
                        if tau is None:
                            alpha_d = 1.0
                        else:
                            alpha_d = dt / (dt + tau)
                        derivative = (
                            alpha_d * raw_derivative
                            + (1.0 - alpha_d) * item._derivative
                        )
                        item._derivative = derivative
                        cutoff = item.min_cutoff + item.beta * abs(derivative)
                        if not isfinite(cutoff) or cutoff <= 0.0:
                            alpha = 1.0
                        else:
                            tau = 1.0 / (two_pi * cutoff)
                            alpha = dt / (dt + tau)
                        filtered = (
                            alpha * value
                            + (1.0 - alpha) * item._last_value
                        )
                        item._last_value = filtered
                        item._last_raw = value
                        item._last_time = stamp
                        row[0] = filtered

                item = items[1]
                value = row[1]
                if not isfinite(value):
                    row[1] = nan
                elif not finite_time:
                    if item._initialized:
                        row[1] = item._last_value
                elif not item._initialized:
                    item._initialized = True
                    item._last_time = stamp
                    item._last_raw = value
                    item._last_value = value
                    item._derivative = 0.0
                else:
                    dt = stamp - item._last_time
                    if dt <= 0.0:
                        row[1] = item._last_value
                    elif dt > 1.0:
                        item._initialized = True
                        item._last_time = stamp
                        item._last_raw = value
                        item._last_value = value
                        item._derivative = 0.0
                    else:
                        raw_derivative = (value - item._last_raw) / dt
                        tau = item._derivative_tau
                        if tau is None:
                            alpha_d = 1.0
                        else:
                            alpha_d = dt / (dt + tau)
                        derivative = (
                            alpha_d * raw_derivative
                            + (1.0 - alpha_d) * item._derivative
                        )
                        item._derivative = derivative
                        cutoff = item.min_cutoff + item.beta * abs(derivative)
                        if not isfinite(cutoff) or cutoff <= 0.0:
                            alpha = 1.0
                        else:
                            tau = 1.0 / (two_pi * cutoff)
                            alpha = dt / (dt + tau)
                        filtered = (
                            alpha * value
                            + (1.0 - alpha) * item._last_value
                        )
                        item._last_value = filtered
                        item._last_raw = value
                        item._last_time = stamp
                        row[1] = filtered
            return np.asarray(rows, dtype=np.float64)

        rows = values[:, :dimensions].tolist()
        for index in range(count):
            row = rows[index]
            if has_weights:
                try:
                    weight = float(weights[index])  # type: ignore[index]
                except (TypeError, ValueError, IndexError, OverflowError):
                    weight = 0.0
                if not isfinite(weight) or weight <= 0.0 or weight < min_weight:
                    for axis in range(dimensions):
                        row[axis] = nan
                    continue
            items = filters[index]
            for axis in range(dimensions):
                value = row[axis]
                if not isfinite(value):
                    # Preserve missing coordinates as NaN so geometry skips
                    # them instead of filtering a fabricated zero or holding a
                    # stale point forever.
                    row[axis] = nan
                    continue
                item = items[axis]
                if not finite_time:
                    if item._initialized:
                        row[axis] = item._last_value
                    continue
                if not item._initialized:
                    item._initialized = True
                    item._last_time = stamp
                    item._last_raw = value
                    item._last_value = value
                    item._derivative = 0.0
                    continue
                dt = stamp - item._last_time
                if dt <= 0.0:
                    # Duplicate or out-of-order sample: hold without mutating
                    # state so the rejected value cannot contaminate the next
                    # derivative.
                    row[axis] = item._last_value
                    continue
                if dt > 1.0:
                    # Reacquisition after a long gap restarts this coordinate.
                    item._initialized = True
                    item._last_time = stamp
                    item._last_raw = value
                    item._last_value = value
                    item._derivative = 0.0
                    continue
                raw_derivative = (value - item._last_raw) / dt
                tau = item._derivative_tau
                if tau is None:
                    alpha_d = 1.0
                else:
                    alpha_d = dt / (dt + tau)
                derivative = (
                    alpha_d * raw_derivative
                    + (1.0 - alpha_d) * item._derivative
                )
                item._derivative = derivative
                cutoff = item.min_cutoff + item.beta * abs(derivative)
                if not isfinite(cutoff) or cutoff <= 0.0:
                    alpha = 1.0
                else:
                    tau = 1.0 / (two_pi * cutoff)
                    alpha = dt / (dt + tau)
                filtered = (
                    alpha * value
                    + (1.0 - alpha) * item._last_value
                )
                item._last_value = filtered
                item._last_raw = value
                item._last_time = stamp
                row[axis] = filtered

        return np.asarray(rows, dtype=np.float64)
