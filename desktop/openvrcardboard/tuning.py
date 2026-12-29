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
_ISFINITE = math.isfinite
_SMOOTHNESS_PARAMS_CACHE: dict[tuple[int, tuple[float, float, float]], tuple[float, float, float]] = {}
_SMOOTHNESS_ANCHOR_CACHE: dict[
    tuple[tuple[float, float, float], tuple[int, ...]],
    tuple[tuple[int, tuple[float, float, float]], ...],
] = {}
_SMOOTHNESS_RESULT_CACHE: dict[
    tuple[
        tuple[tuple[float, float, float], tuple[int, ...]],
        tuple[float, float, float],
    ],
    int,
] = {}


def _finite(value: Any, default: float) -> float:
    kind = type(value)
    if kind is float:
        return value if _ISFINITE(value) else default
    if kind is int:
        try:
            return float(value)
        except OverflowError:
            return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if _ISFINITE(number) else default


def clamp_smoothness(value: Any) -> int:
    if type(value) is int and SMOOTHNESS_MIN <= value <= SMOOTHNESS_MAX:
        return value
    number = _finite(value, SMOOTHNESS_DEFAULT)
    if number < SMOOTHNESS_MIN:
        number = SMOOTHNESS_MIN
    elif number > SMOOTHNESS_MAX:
        number = SMOOTHNESS_MAX
    return int(round(number))


def clamp_prediction_strength(value: Any) -> int:
    if (
        type(value) is int
        and PREDICTION_STRENGTH_MIN <= value <= PREDICTION_STRENGTH_MAX
    ):
        return value
    number = _finite(value, float(PREDICTION_STRENGTH_DEFAULT))
    if number < PREDICTION_STRENGTH_MIN:
        number = float(PREDICTION_STRENGTH_MIN)
    elif number > PREDICTION_STRENGTH_MAX:
        number = float(PREDICTION_STRENGTH_MAX)
    return int(round(number))


def smoothness_params(value: Any) -> tuple[float, float, float]:
    """Return ``(process_noise, angular_noise, output_smoothing_hz)``."""
    smoothness = clamp_smoothness(value)
    responsive = BOARD_PRESETS["Responsive"]
    key = (smoothness, responsive)
    cached = _SMOOTHNESS_PARAMS_CACHE.get(key)
    if cached is not None:
        return cached
    factor = 0.5 ** (smoothness / 50.0)
    process_noise = responsive[0] * factor
    angular_noise = responsive[1] * factor
    output_hz = (
        0.0
        if smoothness <= 50.0
        else _SMOOTHNESS_OUTPUT_HZ_MAX * (smoothness - 50.0) / 50.0
    )
    result = (
        round(process_noise, 4),
        round(angular_noise, 4),
        round(output_hz, 4),
    )
    if len(_SMOOTHNESS_PARAMS_CACHE) < 256:
        _SMOOTHNESS_PARAMS_CACHE[key] = result
    return result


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
    anchors_key = (
        BOARD_PRESETS["Responsive"],
        tuple(sorted(SMOOTHNESS_PRESETS)),
    )
    cache_key = (anchors_key, (process, angular, output))
    cached = _SMOOTHNESS_RESULT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    anchors = _SMOOTHNESS_ANCHOR_CACHE.get(anchors_key)
    if anchors is None:
        anchors = tuple(
            (anchor, smoothness_params(anchor))
            for anchor in anchors_key[1]
        )
        if len(_SMOOTHNESS_ANCHOR_CACHE) < 16:
            _SMOOTHNESS_ANCHOR_CACHE[anchors_key] = anchors
    result: int | None = None
    for anchor, expected in anchors:
        if (
            abs(process - expected[0]) <= _SMOOTHNESS_MATCH_EPS
            and abs(angular - expected[1]) <= _SMOOTHNESS_MATCH_EPS
            and abs(output - expected[2]) <= _SMOOTHNESS_MATCH_EPS
        ):
            result = anchor
            break

    if result is None:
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
        result = clamp_smoothness(estimate)
    if len(_SMOOTHNESS_RESULT_CACHE) < 1024:
        _SMOOTHNESS_RESULT_CACHE[cache_key] = result
    return result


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
