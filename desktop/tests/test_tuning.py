import math
from types import SimpleNamespace

import pytest

from openvrcardboard.tuning import (
    BOARD_PRESETS,
    SMOOTHNESS_PRESETS,
    apply_smoothness,
    clamp_prediction_strength,
    clamp_smoothness,
    motion_smoothness,
    smoothness_from_params,
    smoothness_label,
    smoothness_params,
)


def test_smoothness_anchors_match_board_presets():
    for value, name in SMOOTHNESS_PRESETS.items():
        assert smoothness_params(value) == pytest.approx(BOARD_PRESETS[name])
        assert smoothness_from_params(*smoothness_params(value)) == value
        assert smoothness_label(value) == f"{name} · {value}%"


@pytest.mark.parametrize("value", range(101))
def test_every_smoothness_step_round_trips(value):
    params = smoothness_params(value)
    assert smoothness_from_params(*params) == value
    # Settings' board spin boxes show two decimals; the slider must still
    # recover the exact same position after a dialog round trip.
    rounded = tuple(round(component, 2) for component in params)
    assert smoothness_from_params(*rounded) == value


def test_smoothness_is_monotonic_between_anchors():
    values = [smoothness_params(value) for value in range(101)]
    processes = [params[0] for params in values]
    angulars = [params[1] for params in values]
    outputs = [params[2] for params in values]
    assert processes == sorted(processes, reverse=True)
    assert angulars == sorted(angulars, reverse=True)
    assert outputs == sorted(outputs)
    assert all(output == 0.0 for output in outputs[:51])
    assert outputs[-1] == pytest.approx(6.0)


def test_tuning_clamps_invalid_values_and_accepts_custom_params():
    assert clamp_prediction_strength(-20) == 0
    assert clamp_prediction_strength(250) == 100
    assert clamp_prediction_strength(float("nan")) == 100
    assert clamp_prediction_strength("not-a-number") == 100
    assert clamp_prediction_strength(10**400) == 100
    assert clamp_smoothness(-1) == 0
    assert clamp_smoothness(101) == 100
    assert clamp_smoothness(float("inf")) == 50
    assert clamp_smoothness(10**400) == 50

    # Manually edited board fields still map to a sensible slider position.
    assert smoothness_from_params(0.05, 0.05, 0.0) == 100
    assert smoothness_from_params(50.0, 200.0, 0.0) == 0
    assert smoothness_from_params(1.0, 2.0, 6.0) == 75


def _reference_smoothness_from_params(process_noise, angular_noise, output_hz=0.0):
    def finite(value, default):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        return number if math.isfinite(number) else default

    balanced = BOARD_PRESETS["Balanced"]
    process = finite(process_noise, balanced[0])
    angular = finite(angular_noise, balanced[1])
    output = finite(output_hz, 0.0)
    for anchor in sorted(SMOOTHNESS_PRESETS):
        expected = smoothness_params(anchor)
        if all(
            abs(actual - target) <= 1e-3
            for actual, target in zip(
                (process, angular, output), expected, strict=True
            )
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
        estimate = 50.0
    if output > 0.0:
        estimate = 0.5 * (estimate + 50.0 + 50.0 * output / 6.0)
    return clamp_smoothness(estimate)


def test_smoothness_result_cache_matches_reference_and_malformed_values():
    values = [
        -1.0,
        -0.0,
        0.0,
        1e-6,
        0.5,
        1.0,
        2.0,
        4.0,
        6.0,
        50.0,
        200.0,
        float("nan"),
        float("inf"),
        10**400,
        "bad",
        None,
    ]
    for process in values:
        for angular in values:
            for output in (0.0, 6.0, float("nan"), -0.0):
                case = (process, angular, output)
                expected = _reference_smoothness_from_params(*case)
                assert smoothness_from_params(*case) == expected
                # Second call exercises the result cache.
                assert smoothness_from_params(*case) == expected


def test_apply_smoothness_writes_board_fields_only():
    tracking = SimpleNamespace(
        marker_process_noise=1.0,
        marker_angular_noise=2.0,
        marker_output_smoothing_hz=0.0,
        pose_prediction_strength=35,
    )
    assert apply_smoothness(tracking, 100) == 100
    assert tracking.marker_process_noise == pytest.approx(0.5)
    assert tracking.marker_angular_noise == pytest.approx(1.0)
    assert tracking.marker_output_smoothing_hz == pytest.approx(6.0)
    assert motion_smoothness(tracking) == 100
    # Smoothness must never rewrite the independent prediction strength.
    assert tracking.pose_prediction_strength == 35

    assert apply_smoothness(tracking, 500) == 100
    assert apply_smoothness(tracking, -5) == 0
    assert tracking.marker_process_noise == pytest.approx(2.0)
    assert tracking.marker_angular_noise == pytest.approx(4.0)
    assert tracking.marker_output_smoothing_hz == pytest.approx(0.0)
