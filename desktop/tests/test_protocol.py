"""Decoder validation and bit-masking edge cases for the wire protocol."""

import math
import struct

import pytest

from openvrcardboard.protocol import (
    DeviceId,
    ProtocolError,
    pack_haptic,
    pack_imu,
    pack_state,
    pack_time_ping,
    pack_time_pong,
    parse_packet,
    unpack_haptic,
    unpack_imu,
    unpack_state,
    unpack_time_ping,
    unpack_time_pong,
)


def _mutate(packet: bytes, offset: int, fmt: str, value: float) -> bytes:
    data = bytearray(packet)
    struct.pack_into(fmt, data, offset, value)
    return bytes(data)


def test_pack_imu_masks_accuracy_without_corrupting_screen_rotation():
    packet = pack_imu(
        1,
        2.0,
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        accuracy=7,
        screen_rotation=2,
    )
    # Header (12) + timestamp (8) + three 4-float/3-float vectors (40) = 60.
    assert packet[60] == ((7 & 0x03) | ((2 & 0x03) << 2))
    parsed = unpack_imu(packet)
    assert parsed.accuracy == 3
    assert parsed.screen_rotation == 2


@pytest.mark.parametrize("bad_timestamp", [math.nan, math.inf, -math.inf])
def test_unpack_state_rejects_non_finite_timestamp(bad_timestamp):
    packet = _mutate(pack_state(1, 1.0, []), 12, "<d", bad_timestamp)
    with pytest.raises(ProtocolError, match="non-finite STATE timestamp"):
        unpack_state(packet)
    with pytest.raises(ProtocolError, match="non-finite STATE timestamp"):
        parse_packet(packet)


@pytest.mark.parametrize(
    ("wire_value", "expected"),
    [
        (-5.0, 0.0),
        (0.0, 0.0),
        (35.0, 35.0),
        (1000.0, 1000.0),
        (5000.0, 1000.0),
        (math.nan, 0.0),
        (math.inf, 0.0),
        (-math.inf, 0.0),
    ],
)
def test_unpack_state_clamps_prediction_horizon(wire_value, expected):
    packet = _mutate(pack_state(1, 1.0, []), 24, "<f", wire_value)
    assert unpack_state(packet).prediction_ms == pytest.approx(expected)


@pytest.mark.parametrize("device_id", [0, 3, 100, 255])
def test_unpack_haptic_rejects_unknown_device_id(device_id):
    packet = bytearray(pack_haptic(1, DeviceId.LEFT, 0.5, 120.0, 0.05))
    packet[12] = device_id
    with pytest.raises(ProtocolError, match="invalid haptic device id"):
        unpack_haptic(bytes(packet))
    with pytest.raises(ProtocolError, match="invalid haptic device id"):
        parse_packet(bytes(packet))


@pytest.mark.parametrize("offset", [16, 20, 24])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_unpack_haptic_rejects_non_finite_fields(offset, bad_value):
    packet = _mutate(pack_haptic(1, DeviceId.RIGHT, 0.5, 120.0, 0.05), offset, "<f", bad_value)
    with pytest.raises(ProtocolError, match="non-finite HAPTIC field"):
        unpack_haptic(packet)
    with pytest.raises(ProtocolError, match="non-finite HAPTIC field"):
        parse_packet(packet)


@pytest.mark.parametrize("bad_timestamp", [math.nan, math.inf, -math.inf])
def test_unpack_time_ping_rejects_non_finite_timestamp(bad_timestamp):
    packet = _mutate(pack_time_ping(1, 12.5), 12, "<d", bad_timestamp)
    with pytest.raises(ProtocolError, match="non-finite TIME_PING timestamp"):
        unpack_time_ping(packet)
    with pytest.raises(ProtocolError, match="non-finite TIME_PING timestamp"):
        parse_packet(packet)


@pytest.mark.parametrize("offset", [12, 20])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_unpack_time_pong_rejects_non_finite_timestamps(offset, bad_value):
    packet = _mutate(pack_time_pong(1, 12.5, 13.0), offset, "<d", bad_value)
    with pytest.raises(ProtocolError, match="non-finite TIME_PONG timestamp"):
        unpack_time_pong(packet)
    with pytest.raises(ProtocolError, match="non-finite TIME_PONG timestamp"):
        parse_packet(packet)
