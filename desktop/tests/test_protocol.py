"""Decoder validation and bit-masking edge cases for the wire protocol."""

import math
import struct

import pytest

from openvrcardboard.protocol import (
    ControllerInput,
    DeviceId,
    DevicePose,
    PacketType,
    ProtocolError,
    VideoLayout,
    pack_haptic,
    pack_imu,
    pack_net_feedback,
    pack_state,
    pack_status,
    pack_time_ping,
    pack_time_pong,
    pack_video_frame,
    parse_packet,
    unpack_haptic,
    unpack_imu,
    unpack_net_feedback,
    unpack_state,
    unpack_status,
    unpack_time_ping,
    unpack_time_pong,
    unpack_video_frame_details,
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


@pytest.mark.parametrize("bad_timestamp", [math.nan, math.inf, -math.inf])
def test_unpack_imu_rejects_non_finite_timestamp(bad_timestamp):
    packet = _mutate(
        pack_imu(1, 2.0, (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 3),
        12,
        "<d",
        bad_timestamp,
    )
    with pytest.raises(ProtocolError, match="non-finite IMU timestamp"):
        unpack_imu(packet)
    with pytest.raises(ProtocolError, match="non-finite IMU timestamp"):
        parse_packet(packet)


@pytest.mark.parametrize(
    "offset", [20, 24, 28, 32, 36, 40, 44, 48, 52, 56]
)
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_unpack_imu_rejects_non_finite_vectors(offset, bad_value):
    packet = _mutate(
        pack_imu(1, 2.0, (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 3),
        offset,
        "<f",
        bad_value,
    )
    with pytest.raises(ProtocolError, match="non-finite IMU vector"):
        unpack_imu(packet)
    with pytest.raises(ProtocolError, match="non-finite IMU vector"):
        parse_packet(packet)


def test_unpack_imu_requires_exact_plain_or_authenticated_size():
    plain = pack_imu(
        1, 2.0, (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 3
    )
    assert unpack_imu(plain).auth == b""
    with pytest.raises(ProtocolError, match="invalid IMU packet size"):
        unpack_imu(plain + b"\x00")
    with pytest.raises(ProtocolError, match="invalid IMU packet size"):
        parse_packet(plain + b"\x00")
    authenticated = pack_imu(
        1,
        2.0,
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        3,
        token="secret",
    )
    assert len(authenticated) == len(plain) + 16
    assert unpack_imu(authenticated).auth == authenticated[-16:]
    with pytest.raises(ProtocolError, match="invalid IMU packet size"):
        unpack_imu(authenticated + b"\x00")


def test_unpack_time_ping_requires_exact_plain_or_authenticated_size():
    plain = pack_time_ping(1, 2.0)
    with pytest.raises(ProtocolError, match="invalid TIME_PING packet size"):
        unpack_time_ping(plain + b"\x00")
    authenticated = pack_time_ping(1, 2.0, token="secret")
    assert len(authenticated) == len(plain) + 16
    with pytest.raises(ProtocolError, match="invalid TIME_PING packet size"):
        unpack_time_ping(authenticated + b"\x00")


@pytest.mark.parametrize(
    ("packet", "unpack", "message"),
    [
        (
            pack_haptic(1, DeviceId.LEFT, 0.5, 120.0, 0.05),
            unpack_haptic,
            "invalid HAPTIC packet size",
        ),
        (
            pack_status(1, 1, 10, 2, 0),
            unpack_status,
            "invalid STATUS packet size",
        ),
        (
            pack_time_pong(1, 2.0, 3.0),
            unpack_time_pong,
            "invalid TIME_PONG packet size",
        ),
        (
            pack_state(
                1,
                1.0,
                [],
                [ControllerInput(device_id=DeviceId.LEFT)],
            ),
            unpack_state,
            "trailing bytes in STATE packet",
        ),
    ],
)
def test_fixed_size_packets_reject_trailing_bytes(packet, unpack, message):
    with pytest.raises(ProtocolError, match=message):
        unpack(packet + b"\x00")
    with pytest.raises(ProtocolError, match=message):
        parse_packet(packet + b"\x00")


@pytest.mark.parametrize("offset", [32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_unpack_state_rejects_non_finite_device_fields(offset, bad_value):
    packet = _mutate(
        pack_state(1, 1.0, [DevicePose(device_id=DeviceId.HMD)]),
        offset,
        "<f",
        bad_value,
    )
    with pytest.raises(ProtocolError, match="non-finite device pose"):
        unpack_state(packet)
    with pytest.raises(ProtocolError, match="non-finite device pose"):
        parse_packet(packet)


@pytest.mark.parametrize("offset", [40, 44, 48, 52, 56, 60])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_unpack_state_rejects_non_finite_controller_fields(offset, bad_value):
    packet = _mutate(
        pack_state(
            1,
            1.0,
            [],
            [ControllerInput(device_id=DeviceId.LEFT)],
        ),
        offset,
        "<f",
        bad_value,
    )
    with pytest.raises(ProtocolError, match="non-finite controller input"):
        unpack_state(packet)
    with pytest.raises(ProtocolError, match="non-finite controller input"):
        parse_packet(packet)


@pytest.mark.parametrize("bad_timestamp", [math.nan, math.inf, -math.inf])
def test_unpack_video_frame_rejects_non_finite_timestamp(bad_timestamp):
    packet = _mutate(
        pack_video_frame(1, 2.0, VideoLayout.SBS, 320, 90, b"jpeg"),
        12,
        "<d",
        bad_timestamp,
    )
    with pytest.raises(ProtocolError, match="non-finite video frame timestamp"):
        unpack_video_frame_details(packet)


def test_pack_video_frame_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="invalid video dimensions"):
        pack_video_frame(1, 2.0, VideoLayout.SBS, 0, 90, b"jpeg")
    with pytest.raises(ValueError, match="invalid video dimensions"):
        pack_video_frame(1, 2.0, VideoLayout.SBS, 320, 0, b"jpeg")
    with pytest.raises(ValueError, match="invalid video dimensions"):
        pack_video_frame(1, 2.0, VideoLayout.SBS, -1, 90, b"jpeg")
    with pytest.raises(ValueError, match="invalid video dimensions"):
        pack_video_frame(1, 2.0, VideoLayout.SBS, 320, 0x10000, b"jpeg")


@pytest.mark.parametrize("layout", [-1, 3, 99])
def test_pack_video_frame_rejects_unknown_layout(layout):
    with pytest.raises(ValueError, match="video layout"):
        pack_video_frame(1, 2.0, layout, 320, 90, b"jpeg")


@pytest.mark.parametrize("bad_timestamp", [math.nan, math.inf, -math.inf])
def test_pack_video_frame_rejects_non_finite_timestamp(bad_timestamp):
    with pytest.raises(ValueError, match="timestamp"):
        pack_video_frame(
            1, bad_timestamp, VideoLayout.SBS, 320, 90, b"jpeg"
        )


def test_unpack_video_frame_rejects_invalid_layout_and_dimensions():
    packet = pack_video_frame(1, 2.0, VideoLayout.SBS, 320, 90, b"jpeg")
    malformed = bytearray(packet)
    malformed[1] = 9
    with pytest.raises(ProtocolError, match="unknown video layout"):
        unpack_video_frame_details(bytes(malformed))
    with pytest.raises(ProtocolError, match="invalid video dimensions"):
        unpack_video_frame_details(_mutate(packet, 2, "<H", 0))
    with pytest.raises(ProtocolError, match="invalid video dimensions"):
        unpack_video_frame_details(_mutate(packet, 4, "<H", 0))

def test_parse_packet_imu_accepts_bytes_like_inputs_with_auth():
    packet = pack_imu(
        0x01020304,
        12.5,
        (0.1, 0.2, 0.3, 0.9),
        (0.1, -0.2, 0.3),
        (0.0, 0.1, 9.8),
        3,
        screen_rotation=2,
        token="secret",
    )
    for data in (packet, bytearray(packet), memoryview(packet)):
        direct = unpack_imu(data)
        kind, parsed = parse_packet(data)
        assert kind == PacketType.IMU
        assert parsed.sequence == direct.sequence == 0x01020304
        assert parsed.quaternion == direct.quaternion
        assert parsed.auth == direct.auth == packet[-16:]
        assert isinstance(parsed.auth, bytes)


def test_pack_state_fast_path_preserves_counts_and_sequence_handling():
    pose = DevicePose(
        DeviceId.HMD,
        (0.1, 1.2, -1.5),
        (0.9, 0.1, 0.2, 0.3),
        (0.1, 0.2, 0.3),
        (0.4, 0.5, 0.6),
    )
    input_item = ControllerInput(DeviceId.LEFT, trigger=0.5)
    with pytest.raises(ValueError, match="device count out of range"):
        pack_state(1, 1.0, [pose] * 17)
    with pytest.raises(ValueError, match="input count out of range"):
        pack_state(1, 1.0, [pose], [input_item] * 9)
    wrapped = pack_state(-1, 1.0, [pose], [input_item], float("inf"))
    state = unpack_state(wrapped)
    assert state.sequence == 0xFFFFFFFF
    assert state.prediction_ms == 0.0
    assert [device.device_id for device in state.devices] == [int(DeviceId.HMD)]
    assert len(state.inputs) == 1


def test_pack_and_unpack_net_feedback_round_trip():
    packet = pack_net_feedback(
        sequence=7,
        loss_ratio=0.25,
        reorder_ratio=0.125,
        jitter_ms=18.5,
        reorder_depth=3,
        flags=0b10101,
        dropped_total=12,
        reordered_total=5,
    )
    assert len(packet) == 36
    feedback = unpack_net_feedback(packet)
    assert feedback.sequence == 7
    assert feedback.loss_ratio == pytest.approx(0.25)
    assert feedback.reorder_ratio == pytest.approx(0.125)
    assert feedback.jitter_ms == pytest.approx(18.5)
    assert feedback.reorder_depth == 3
    assert feedback.flags == 0b10101
    assert feedback.dropped_total == 12
    assert feedback.reordered_total == 5

    kind, parsed = parse_packet(packet)
    assert kind == PacketType.NET_FEEDBACK
    assert parsed == feedback


def test_pack_net_feedback_clamps_and_masks_values():
    packet = pack_net_feedback(
        sequence=-1,
        loss_ratio=2.5,
        reorder_ratio=-1.0,
        jitter_ms=float("nan"),
        reorder_depth=99,
        flags=0x1FF,
        dropped_total=-5,
        reordered_total=0x1_0000_0003,
    )
    feedback = unpack_net_feedback(packet)
    assert feedback.sequence == 0xFFFFFFFF
    assert feedback.loss_ratio == 1.0
    assert feedback.reorder_ratio == 0.0
    assert feedback.jitter_ms == 0.0
    assert feedback.reorder_depth == 8
    assert feedback.flags == 0xFF
    assert feedback.dropped_total == 0
    assert feedback.reordered_total == 3


@pytest.mark.parametrize(
    ("packet", "message"),
    [
        (pack_net_feedback(1, 0.0, 0.0, 0.0, 1)[:-1], "truncated NET_FEEDBACK"),
        (pack_net_feedback(1, 0.0, 0.0, 0.0, 1) + b"\x00", "invalid NET_FEEDBACK packet size"),
        (pack_net_feedback(1, 0.0, 0.0, 0.0, 1)[:20], "truncated NET_FEEDBACK"),
    ],
)
def test_unpack_net_feedback_rejects_bad_lengths(packet, message):
    with pytest.raises(ProtocolError, match=message):
        unpack_net_feedback(packet)
    if len(packet) >= 12:
        with pytest.raises(ProtocolError, match=message):
            parse_packet(packet)


def test_unpack_net_feedback_rejects_invalid_fields():
    packet = pack_net_feedback(1, 0.2, 0.1, 5.0, 2)
    with pytest.raises(ProtocolError, match="truncated NET_FEEDBACK"):
        unpack_net_feedback(packet[:-1])
    # Header says NET_FEEDBACK but payload is from another packet type.
    wrong_type = bytearray(packet)
    wrong_type[5] = int(PacketType.IMU)
    with pytest.raises(ProtocolError, match="not a NET_FEEDBACK packet"):
        unpack_net_feedback(bytes(wrong_type))
    unhandled = bytearray(packet)
    unhandled[5] = 0x7F
    with pytest.raises(ProtocolError, match="unknown packet type"):
        parse_packet(bytes(unhandled))

    for offset, fmt, value, message in [
        (12, "<f", math.nan, "non-finite NET_FEEDBACK"),
        (16, "<f", math.inf, "non-finite NET_FEEDBACK"),
        (20, "<f", -math.inf, "non-finite NET_FEEDBACK"),
        (12, "<f", 1.5, "ratio out of range"),
        (16, "<f", -0.1, "ratio out of range"),
        (20, "<f", -1.0, "value out of range"),
        (24, "<B", 9, "value out of range"),
    ]:
        corrupted = _mutate(packet, offset, fmt, value)
        with pytest.raises(ProtocolError, match=message):
            unpack_net_feedback(corrupted)
        with pytest.raises(ProtocolError, match=message):
            parse_packet(corrupted)
