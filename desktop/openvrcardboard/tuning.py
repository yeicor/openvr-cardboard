"""User-facing tracking feel controls shared by the UI and runtime.

Prediction strength and movement smoothness are independent controls.  The
prediction strength scales the driver-owned adaptive horizon, while movement
smoothness maps a single 0-100 slider onto the board tracker's existing filter
parameters so the long-standing presets stay the source of truth:

* 0%   -> Responsive (process noise 2.0, rotation noise 4.0, no output filter)
* 50%  -> Balanced   (process noise 1.0, rotation noise 2.0, no output filter)
* 100% -> Comfort    (process noise 0.5, rotation noise 1.0, 6 Hz output filter)

Process/rotation noise scale geometrically between the anchors, and the
optional output filter only fades in above 50% so the default Balanced pose
path is untouched.
"""

from __future__ import annotations

import math
from typing import Any

PREDICTION_STRENGTH_MIN = 0
PREDICTION_STRENGTH_MAX = 100
PREDICTION_STRENGTH_DEFAULT = 100
SMOOTHNESS_MIN = 0
SMOOTHNESS_MAX = 100
SMOOTHNESS_DEFAULT = 50
# Canonical board filter presets: (process noise, rotation noise, output Hz).
# SettingsDialog re-exports these values so the presets, slider anchors and
# advanced spin boxes stay in one place.
BOARD_PRESETS = {
    "Comfort": (0.5, 1.0, 6.0),
    "Balanced": (1.0, 2.0, 0.0),
    "Responsive": (2.0, 4.0, 0.0),
}
SMOOTHNESS_PRESETS = {
    0: "Responsive",
    50: "Balanced",
    100: "Comfort",
}
_SMOOTHNESS_OUTPUT_HZ_MAX = BOARD_PRESETS["Comfort"][2]
_SMOOTHNESS_MATCH_EPS = 1e-3


def _finite(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def clamp_smoothness(value: Any) -> int:
    number = _finite(value, SMOOTHNESS_DEFAULT)
    return int(round(max(SMOOTHNESS_MIN, min(SMOOTHNESS_MAX, number))))


def clamp_prediction_strength(value: Any) -> int:
    number = _finite(value, float(PREDICTION_STRENGTH_DEFAULT))
    return int(
        round(
            max(
                float(PREDICTION_STRENGTH_MIN),
                min(float(PREDICTION_STRENGTH_MAX), number),
            )
        )
    )


def smoothness_params(value: Any) -> tuple[float, float, float]:
    """Return ``(process_noise, angular_noise, output_smoothing_hz)``."""
    smoothness = float(clamp_smoothness(value))
    responsive = BOARD_PRESETS["Responsive"]
    factor = 0.5 ** (smoothness / 50.0)
    process_noise = responsive[0] * factor
    angular_noise = responsive[1] * factor
    output_hz = (
        0.0
        if smoothness <= 50.0
        else _SMOOTHNESS_OUTPUT_HZ_MAX * (smoothness - 50.0) / 50.0
    )
    return (
        round(process_noise, 4),
        round(angular_noise, 4),
        round(output_hz, 4),
    )


def _matches(value: float, target: float) -> bool:
    return abs(float(value) - float(target)) <= _SMOOTHNESS_MATCH_EPS


def smoothness_from_params(
    process_noise: Any,
    angular_noise: Any,
    output_smoothing_hz: Any = 0.0,
) -> int:
    """Map existing board filter fields back onto the 0-100 slider.

    Exact preset tuples round-trip to their named anchor values.  Custom
    combinations are approximated from the geometric mean of the two process
    noise fields (and the output filter when enabled) so manually edited
    values still show a sensible slider position without rewriting config.
    """
    balanced = BOARD_PRESETS["Balanced"]
    process = _finite(process_noise, balanced[0])
    angular = _finite(angular_noise, balanced[1])
    output = _finite(output_smoothing_hz, 0.0)
    for anchor in sorted(SMOOTHNESS_PRESETS):
        expected = smoothness_params(anchor)
        if (
            _matches(process, expected[0])
            and _matches(angular, expected[1])
            and _matches(output, expected[2])
        ):
            return anchor

    ratios = []
    responsive = BOARD_PRESETS["Responsive"]
    if process > 0.0:
        ratios.append(process / responsive[0])
    if angular > 0.0:
        ratios.append(angular / responsive[1])
    if ratios:
        ratio = math.prod(ratios) ** (1.0 / len(ratios))
        estimate = -50.0 * math.log2(max(1e-9, ratio))
    else:
        estimate = float(SMOOTHNESS_DEFAULT)
    if output > 0.0:
        output_estimate = 50.0 + 50.0 * output / _SMOOTHNESS_OUTPUT_HZ_MAX
        estimate = 0.5 * (estimate + output_estimate)
    return clamp_smoothness(estimate)


def motion_smoothness(tracking: Any) -> int:
    """Return the current movement smoothness slider value for *tracking*."""
    return smoothness_from_params(
        getattr(tracking, "marker_process_noise", 1.0),
        getattr(tracking, "marker_angular_noise", 2.0),
        getattr(tracking, "marker_output_smoothing_hz", 0.0),
    )


def apply_smoothness(tracking: Any, value: Any) -> int:
    """Write the board filter fields for *value* and return the clamped slider."""
    smoothness = clamp_smoothness(value)
    process, angular, output = smoothness_params(smoothness)
    tracking.marker_process_noise = process
    tracking.marker_angular_noise = angular
    tracking.marker_output_smoothing_hz = output
    return smoothness


def smoothness_name(value: Any) -> str:
    return SMOOTHNESS_PRESETS.get(clamp_smoothness(value), "")


def smoothness_label(value: Any) -> str:
    smoothness = clamp_smoothness(value)
    name = smoothness_name(smoothness)
    return f"{name} · {smoothness}%" if name else f"{smoothness}%"
