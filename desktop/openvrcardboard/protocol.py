"""Wire protocol shared by the desktop app, the OpenVR driver and the phone.

The struct layouts below are the byte-level specification. This module
deliberately uses only the standard library so it can be tested without OpenCV
or Qt.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import Iterable, Sequence

MAGIC = b"OVRC"
VERSION = 1

HEADER = struct.Struct("<4sBBHI")
DEVICE_POSE = struct.Struct("<BBH13f")
CONTROLLER_INPUT = struct.Struct("<B3xI7f")
HAPTIC = struct.Struct("<B3x3f")
STATUS = struct.Struct("<5I")
IMU = struct.Struct("<d4f3f3fB3x")
TIME_PING = struct.Struct("<d")
TIME_PONG = struct.Struct("<dd")
# Desktop -> phone network telemetry used to adapt the sender and reorder
# buffer.  Floats are loss ratio, reorder ratio and inter-arrival jitter (ms);
# bytes carry the recommended reorder depth and flags; the two integers count
# total losses and reorders since the stream started.
NET_FEEDBACK = struct.Struct("<fffBBHII")
VIDEO_FRAME = struct.Struct("<BBHHHId")
STATE_PREFIX = struct.Struct("<4sBBHIdB3xf")

# Phone IMU and TIME_PING packets carry this many trailing bytes when a
# pairing token is configured: the first 16 bytes of SHA-256(token).  It is a
# fixed-size authenticator, so the token itself never travels over UDP.
AUTH_SIZE = 16

assert HEADER.size == 12
assert DEVICE_POSE.size == 56
assert CONTROLLER_INPUT.size == 36
assert HAPTIC.size == 16
assert STATUS.size == 20
assert IMU.size == 52
assert NET_FEEDBACK.size == 24
assert VIDEO_FRAME.size == 20
assert STATE_PREFIX.size == HEADER.size + 16
IMU_PLAIN_SIZE = HEADER.size + IMU.size


class ProtocolError(ValueError):
    """Raised when a datagram or frame is malformed."""


class PacketType(IntEnum):
    STATE = 0x01
    HAPTIC = 0x02
    STATUS = 0x03
    IMU = 0x20
    TIME_PING = 0x21
    TIME_PONG = 0x22
    NET_FEEDBACK = 0x23


_PACKET_TYPE_IMU = int(PacketType.IMU)


class DeviceFlags(IntFlag):
    POSE_VALID = 1 << 0
    CONNECTED = 1 << 1
    ORIENTATION_ONLY = 1 << 2


class Buttons(IntFlag):
    TRIGGER_CLICK = 1 << 0
    GRIP_CLICK = 1 << 1
    APPLICATION_MENU = 1 << 2
    SYSTEM = 1 << 3
    A = 1 << 4
    B = 1 << 5
    TRACKPAD_CLICK = 1 << 6
    JOYSTICK_CLICK = 1 << 7
    TRACKPAD_TOUCH = 1 << 8
    TRIGGER_TOUCH = 1 << 9
    JOYSTICK_TOUCH = 1 << 10
    GRIP_TOUCH = 1 << 11
    X = 1 << 12
    Y = 1 << 13
    DPAD_UP = 1 << 14
    DPAD_DOWN = 1 << 15
    DPAD_LEFT = 1 << 16
    DPAD_RIGHT = 1 << 17
    SELECT = 1 << 18
    START = 1 << 19


class DeviceId(IntEnum):
    HMD = 0
    LEFT = 1
    RIGHT = 2
    TRACKER_BASE = 100


class VideoLayout(IntEnum):
    MONO = 0
    SBS = 1
    TOP_BOTTOM = 2


@dataclass(slots=True)
class DevicePose:
    device_id: int
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    flags: DeviceFlags = DeviceFlags.POSE_VALID | DeviceFlags.CONNECTED

    def __post_init__(self) -> None:
        if not 0 <= int(self.device_id) <= 255:
            raise ValueError("device_id out of range")


@dataclass(slots=True)
class ControllerInput:
    device_id: int
    buttons: Buttons = Buttons(0)
    trigger: float = 0.0
    grip: float = 0.0
    joystick_x: float = 0.0
    joystick_y: float = 0.0
    trackpad_x: float = 0.0
    trackpad_y: float = 0.0

    def __post_init__(self) -> None:
        if self.device_id not in (DeviceId.LEFT, DeviceId.RIGHT):
            raise ValueError("controller input id must be LEFT or RIGHT")


@dataclass(slots=True)
class StatePacket:
    sequence: int
    timestamp: float
    devices: list[DevicePose] = field(default_factory=list)
    inputs: list[ControllerInput] = field(default_factory=list)
    # Horizon already applied by the sender, in milliseconds.  The driver uses
    # it for ``DriverPose_t::poseTimeOffset`` instead of predicting again.
    prediction_ms: float = 0.0


@dataclass(slots=True)
class HapticEvent:
    sequence: int
    device_id: int
    amplitude: float
    frequency: float
    duration: float


@dataclass(slots=True)
class DriverStatus:
    sequence: int
    protocol_version: int
    device_count: int
    uptime_ms: int
    state_packets: int
    parse_errors: int


@dataclass(slots=True)
class PhoneImuPacket:
    sequence: int
    timestamp: float
    quaternion: tuple[float, float, float, float]
    gyroscope: tuple[float, float, float]
    acceleration: tuple[float, float, float]
    accuracy: int
    screen_rotation: int = 0
    auth: bytes = b""


@dataclass(slots=True)
class TimePing:
    sequence: int
    client_time: float
    auth: bytes = b""


@dataclass(slots=True)
class TimePong:
    sequence: int
    client_time: float
    server_time: float


@dataclass(slots=True)
class NetFeedback:
    sequence: int
    loss_ratio: float
    reorder_ratio: float
    jitter_ms: float
    reorder_depth: int
    flags: int = 0
    dropped_total: int = 0
    reordered_total: int = 0


def _header(packet_type: PacketType, sequence: int) -> bytes:
    return HEADER.pack(MAGIC, VERSION, int(packet_type), 0, sequence & 0xFFFFFFFF)


def _validate_count(count: int, maximum: int, what: str) -> None:
    if not 0 <= count <= maximum:
        raise ValueError(f"{what} count out of range: {count}")


def pack_state(
    sequence: int,
    timestamp: float,
    devices: Iterable[DevicePose],
    inputs: Iterable[ControllerInput] = (),
    prediction_ms: float = 0.0,
) -> bytes:
    """Serialise a STATE packet. Counts are limited to the protocol maxima."""
    device_list = list(devices)
    input_list = list(inputs)
    _validate_count(len(device_list), 16, "device")
    _validate_count(len(input_list), 8, "input")
    horizon_ms = float(prediction_ms)
    if not math.isfinite(horizon_ms):
        horizon_ms = 0.0
    horizon_ms = min(1000.0, max(0.0, horizon_ms))

    parts = [
        STATE_PREFIX.pack(
            MAGIC,
            VERSION,
            int(PacketType.STATE),
            0,
            sequence & 0xFFFFFFFF,
            float(timestamp),
            len(device_list),
            horizon_ms,
        )
    ]
    for pose in device_list:
        position = pose.position
        rotation = pose.rotation
        velocity = pose.velocity
        angular_velocity = pose.angular_velocity
        if (
            type(position) is tuple
            and len(position) == 3
            and type(rotation) is tuple
            and len(rotation) == 4
            and type(velocity) is tuple
            and len(velocity) == 3
            and type(angular_velocity) is tuple
            and len(angular_velocity) == 3
        ):
            parts.append(
                DEVICE_POSE.pack(
                    int(pose.device_id) & 0xFF,
                    int(pose.flags) & 0xFF,
                    0,
                    float(position[0]),
                    float(position[1]),
                    float(position[2]),
                    float(rotation[0]),
                    float(rotation[1]),
                    float(rotation[2]),
                    float(rotation[3]),
                    float(velocity[0]),
                    float(velocity[1]),
                    float(velocity[2]),
                    float(angular_velocity[0]),
                    float(angular_velocity[1]),
                    float(angular_velocity[2]),
                )
            )
        else:
            parts.append(
                DEVICE_POSE.pack(
                    int(pose.device_id) & 0xFF,
                    int(pose.flags) & 0xFF,
                    0,
                    *map(float, position),
                    *map(float, rotation),
                    *map(float, velocity),
                    *map(float, angular_velocity),
                )
            )
    parts.append(struct.pack("<B3x", len(input_list)))
    for item in input_list:
        parts.append(
            CONTROLLER_INPUT.pack(
                int(item.device_id) & 0xFF,
                int(item.buttons) & 0xFFFFFFFF,
                float(item.trigger),
                float(item.grip),
                float(item.joystick_x),
                float(item.joystick_y),
                float(item.trackpad_x),
                float(item.trackpad_y),
                0.0,
            )
        )
    return b"".join(parts)


def unpack_state(data: bytes) -> StatePacket:
    if len(data) < HEADER.size + 16:
        raise ProtocolError("truncated STATE packet")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.STATE:
        raise ProtocolError("not a STATE packet")
    offset = HEADER.size
    timestamp, device_count, prediction_ms = struct.unpack_from("<dB3xf", data, offset)
    offset += 16
    if not math.isfinite(timestamp):
        raise ProtocolError("non-finite STATE timestamp")
    prediction_ms = float(prediction_ms)
    if not math.isfinite(prediction_ms) or prediction_ms < 0.0:
        prediction_ms = 0.0
    elif prediction_ms > 1000.0:
        prediction_ms = 1000.0
    if device_count > 16:
        raise ProtocolError("too many devices")
    needed = offset + device_count * DEVICE_POSE.size + 4
    if len(data) < needed:
        raise ProtocolError("truncated device array")
    devices: list[DevicePose] = []
    for _ in range(device_count):
        values = DEVICE_POSE.unpack_from(data, offset)
        offset += DEVICE_POSE.size
        (device_id, flags, _reserved, *floats) = values
        if not all(math.isfinite(value) for value in floats):
            raise ProtocolError("non-finite device pose")
        try:
            devices.append(
                DevicePose(
                    device_id=device_id,
                    position=tuple(floats[0:3]),
                    rotation=tuple(floats[3:7]),
                    velocity=tuple(floats[7:10]),
                    angular_velocity=tuple(floats[10:13]),
                    flags=DeviceFlags(flags),
                )
            )
        except ValueError as exc:
            raise ProtocolError(f"invalid device pose: {exc}") from exc
    if len(data) < offset + 4:
        raise ProtocolError("missing input count")
    input_count = data[offset]
    offset += 4
    if input_count > 8:
        raise ProtocolError("too many inputs")
    if len(data) < offset + input_count * CONTROLLER_INPUT.size:
        raise ProtocolError("truncated input array")
    inputs: list[ControllerInput] = []
    for _ in range(input_count):
        values = CONTROLLER_INPUT.unpack_from(data, offset)
        offset += CONTROLLER_INPUT.size
        device_id, buttons, trigger, grip, joy_x, joy_y, pad_x, pad_y, _reserved = values
        if not all(
            math.isfinite(value)
            for value in (trigger, grip, joy_x, joy_y, pad_x, pad_y)
        ):
            raise ProtocolError("non-finite controller input")
        try:
            inputs.append(
                ControllerInput(
                    device_id=device_id,
                    buttons=Buttons(buttons),
                    trigger=trigger,
                    grip=grip,
                    joystick_x=joy_x,
                    joystick_y=joy_y,
                    trackpad_x=pad_x,
                    trackpad_y=pad_y,
                )
            )
        except ValueError as exc:
            raise ProtocolError(
                f"invalid controller input (device id {device_id}): {exc}"
            ) from exc
    if len(data) != offset:
        raise ProtocolError("trailing bytes in STATE packet")
    return StatePacket(
        sequence=sequence,
        timestamp=timestamp,
        devices=devices,
        inputs=inputs,
        prediction_ms=prediction_ms,
    )


def pack_haptic(sequence: int, device_id: int, amplitude: float, frequency: float, duration: float) -> bytes:
    return _header(PacketType.HAPTIC, sequence) + HAPTIC.pack(
        int(device_id) & 0xFF, float(amplitude), float(frequency), float(duration)
    )


def unpack_haptic(data: bytes) -> HapticEvent:
    if len(data) < HEADER.size + HAPTIC.size:
        raise ProtocolError("truncated HAPTIC packet")
    if len(data) != HEADER.size + HAPTIC.size:
        raise ProtocolError("invalid HAPTIC packet size")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.HAPTIC:
        raise ProtocolError("not a HAPTIC packet")
    device_id, amplitude, frequency, duration = HAPTIC.unpack_from(data, HEADER.size)
    if device_id not in (DeviceId.LEFT, DeviceId.RIGHT):
        raise ProtocolError(f"invalid haptic device id {device_id}")
    if not all(math.isfinite(value) for value in (amplitude, frequency, duration)):
        raise ProtocolError("non-finite HAPTIC field")
    return HapticEvent(sequence, device_id, amplitude, frequency, duration)


def pack_status(
    sequence: int,
    device_count: int,
    uptime_ms: int,
    state_packets: int,
    parse_errors: int,
) -> bytes:
    return _header(PacketType.STATUS, sequence) + STATUS.pack(
        VERSION, int(device_count), int(uptime_ms), int(state_packets), int(parse_errors)
    )


def unpack_status(data: bytes) -> DriverStatus:
    if len(data) < HEADER.size + STATUS.size:
        raise ProtocolError("truncated STATUS packet")
    if len(data) != HEADER.size + STATUS.size:
        raise ProtocolError("invalid STATUS packet size")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.STATUS:
        raise ProtocolError("not a STATUS packet")
    protocol_version, device_count, uptime_ms, state_packets, parse_errors = STATUS.unpack_from(data, HEADER.size)
    return DriverStatus(sequence, protocol_version, device_count, uptime_ms, state_packets, parse_errors)


def auth_tag(token: str) -> bytes:
    """Return the fixed-size authenticator appended to phone UDP packets.

    An empty token returns an empty tag: authentication is opt-in and the
    desktop accepts unauthenticated phone packets only when no token is set.
    """
    if not token:
        return b""
    return hashlib.sha256(str(token).encode("utf-8")).digest()[:AUTH_SIZE]


def pack_imu_payload(
    timestamp: float,
    quaternion: Sequence[float],
    gyroscope: Sequence[float],
    acceleration: Sequence[float],
    accuracy: int,
    screen_rotation: int = 0,
) -> bytes:
    """Serialise the 52-byte IMU payload without the OVRC header or auth tag."""
    if len(quaternion) != 4 or len(gyroscope) != 3 or len(acceleration) != 3:
        raise ValueError("invalid IMU vector length")
    tail = (int(accuracy) & 0x03) | ((int(screen_rotation) & 0x03) << 2)
    return IMU.pack(
        float(timestamp),
        *map(float, quaternion),
        *map(float, gyroscope),
        *map(float, acceleration),
        tail,
    )


def pack_imu(
    sequence: int,
    timestamp: float,
    quaternion: Sequence[float],
    gyroscope: Sequence[float],
    acceleration: Sequence[float],
    accuracy: int,
    screen_rotation: int = 0,
    token: str = "",
) -> bytes:
    packet = _header(PacketType.IMU, sequence) + pack_imu_payload(
        timestamp,
        quaternion,
        gyroscope,
        acceleration,
        accuracy,
        screen_rotation,
    )
    return packet + auth_tag(token)


def _unpack_imu_values(
    payload: bytes,
    sequence: int,
    auth: bytes = b"",
) -> PhoneImuPacket:
    values = IMU.unpack_from(payload, 0)
    (timestamp, qx, qy, qz, qw, gx, gy, gz, ax, ay, az, tail) = values
    isfinite = math.isfinite
    if not isfinite(timestamp):
        raise ProtocolError("non-finite IMU timestamp")
    if not (
        isfinite(qx)
        and isfinite(qy)
        and isfinite(qz)
        and isfinite(qw)
        and isfinite(gx)
        and isfinite(gy)
        and isfinite(gz)
        and isfinite(ax)
        and isfinite(ay)
        and isfinite(az)
    ):
        raise ProtocolError("non-finite IMU vector")
    return PhoneImuPacket(
        sequence=sequence,
        timestamp=timestamp,
        quaternion=(qx, qy, qz, qw),
        gyroscope=(gx, gy, gz),
        acceleration=(ax, ay, az),
        accuracy=tail & 0x03,
        screen_rotation=(tail >> 2) & 0x03,
        auth=bytes(auth),
    )


def _unpack_imu_payload(data: bytes, sequence: int) -> PhoneImuPacket:
    auth = (
        bytes(data[IMU_PLAIN_SIZE : IMU_PLAIN_SIZE + AUTH_SIZE])
        if len(data) > IMU_PLAIN_SIZE
        else b""
    )
    return _unpack_imu_values(data[HEADER.size : IMU_PLAIN_SIZE], sequence, auth)


def unpack_imu_payload(
    payload: bytes,
    sequence: int,
    auth: bytes = b"",
) -> PhoneImuPacket:
    """Validate and decode the 52-byte IMU payload used by RTP IMU packets."""
    if len(payload) != IMU.size:
        raise ProtocolError("invalid IMU payload size")
    if len(auth) not in (0, AUTH_SIZE):
        raise ProtocolError("invalid IMU auth size")
    return _unpack_imu_values(payload, sequence, auth)


def unpack_imu(data: bytes) -> PhoneImuPacket:
    if len(data) < IMU_PLAIN_SIZE:
        raise ProtocolError("truncated IMU packet")
    if len(data) not in (IMU_PLAIN_SIZE, IMU_PLAIN_SIZE + AUTH_SIZE):
        raise ProtocolError("invalid IMU packet size")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.IMU:
        raise ProtocolError("not an IMU packet")
    return _unpack_imu_payload(data, sequence)


def pack_time_ping(sequence: int, client_time: float, token: str = "") -> bytes:
    return (
        _header(PacketType.TIME_PING, sequence)
        + TIME_PING.pack(float(client_time))
        + auth_tag(token)
    )


def unpack_time_ping(data: bytes) -> TimePing:
    plain_size = HEADER.size + TIME_PING.size
    if len(data) < plain_size:
        raise ProtocolError("truncated TIME_PING packet")
    if len(data) not in (plain_size, plain_size + AUTH_SIZE):
        raise ProtocolError("invalid TIME_PING packet size")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.TIME_PING:
        raise ProtocolError("not a TIME_PING packet")
    (client_time,) = TIME_PING.unpack_from(data, HEADER.size)
    if not math.isfinite(client_time):
        raise ProtocolError("non-finite TIME_PING timestamp")
    auth_offset = HEADER.size + TIME_PING.size
    return TimePing(
        sequence=sequence,
        client_time=client_time,
        auth=bytes(data[auth_offset : auth_offset + AUTH_SIZE]),
    )


def pack_time_pong(sequence: int, client_time: float, server_time: float) -> bytes:
    return _header(PacketType.TIME_PONG, sequence) + TIME_PONG.pack(float(client_time), float(server_time))


def unpack_time_pong(data: bytes) -> TimePong:
    if len(data) < HEADER.size + TIME_PONG.size:
        raise ProtocolError("truncated TIME_PONG packet")
    if len(data) != HEADER.size + TIME_PONG.size:
        raise ProtocolError("invalid TIME_PONG packet size")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.TIME_PONG:
        raise ProtocolError("not a TIME_PONG packet")
    client_time, server_time = TIME_PONG.unpack_from(data, HEADER.size)
    if not (math.isfinite(client_time) and math.isfinite(server_time)):
        raise ProtocolError("non-finite TIME_PONG timestamp")
    return TimePong(sequence=sequence, client_time=client_time, server_time=server_time)


def pack_net_feedback(
    sequence: int,
    loss_ratio: float,
    reorder_ratio: float,
    jitter_ms: float,
    reorder_depth: int,
    flags: int = 0,
    dropped_total: int = 0,
    reordered_total: int = 0,
) -> bytes:
    """Serialise adaptive network feedback from desktop to phone."""

    def clamp01(value: float) -> float:
        number = float(value)
        if not math.isfinite(number):
            return 0.0
        return min(1.0, max(0.0, number))

    jitter = float(jitter_ms)
    if not math.isfinite(jitter) or jitter < 0.0:
        jitter = 0.0
    jitter = min(10000.0, jitter)
    return _header(PacketType.NET_FEEDBACK, sequence) + NET_FEEDBACK.pack(
        clamp01(loss_ratio),
        clamp01(reorder_ratio),
        jitter,
        max(0, min(8, int(reorder_depth))),
        int(flags) & 0xFF,
        0,
        max(0, int(dropped_total)) & 0xFFFFFFFF,
        max(0, int(reordered_total)) & 0xFFFFFFFF,
    )


def unpack_net_feedback(data: bytes) -> NetFeedback:
    if len(data) < HEADER.size + NET_FEEDBACK.size:
        raise ProtocolError("truncated NET_FEEDBACK packet")
    if len(data) != HEADER.size + NET_FEEDBACK.size:
        raise ProtocolError("invalid NET_FEEDBACK packet size")
    magic, version, packet_type, _flags, sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or packet_type != PacketType.NET_FEEDBACK:
        raise ProtocolError("not a NET_FEEDBACK packet")
    (
        loss_ratio,
        reorder_ratio,
        jitter_ms,
        reorder_depth,
        flags,
        _reserved,
        dropped_total,
        reordered_total,
    ) = NET_FEEDBACK.unpack_from(data, HEADER.size)
    if not (
        math.isfinite(loss_ratio)
        and math.isfinite(reorder_ratio)
        and math.isfinite(jitter_ms)
    ):
        raise ProtocolError("non-finite NET_FEEDBACK field")
    if loss_ratio < 0.0 or loss_ratio > 1.0 or reorder_ratio < 0.0 or reorder_ratio > 1.0:
        raise ProtocolError("NET_FEEDBACK ratio out of range")
    if jitter_ms < 0.0 or reorder_depth > 8:
        raise ProtocolError("NET_FEEDBACK value out of range")
    return NetFeedback(
        sequence=sequence,
        loss_ratio=loss_ratio,
        reorder_ratio=reorder_ratio,
        jitter_ms=jitter_ms,
        reorder_depth=reorder_depth,
        flags=flags,
        dropped_total=dropped_total,
        reordered_total=reordered_total,
    )


def parse_packet(data: bytes):
    """Return ``(PacketType, unpacked_object)`` for any known UDP packet."""
    if len(data) < HEADER.size:
        raise ProtocolError("packet shorter than header")
    magic, version, packet_type, _flags, _sequence = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ProtocolError("bad magic")
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    # IMU packets dominate the 240 Hz phone link.  Return the validated
    # payload without constructing a throwaway IntEnum instance just to
    # compare it against every packet kind.
    if packet_type == _PACKET_TYPE_IMU:
        if len(data) < IMU_PLAIN_SIZE:
            raise ProtocolError("truncated IMU packet")
        if len(data) not in (IMU_PLAIN_SIZE, IMU_PLAIN_SIZE + AUTH_SIZE):
            raise ProtocolError("invalid IMU packet size")
        return PacketType.IMU, _unpack_imu_payload(data, _sequence)
    try:
        kind = PacketType(packet_type)
    except ValueError as exc:
        raise ProtocolError(f"unknown packet type {packet_type}") from exc
    if kind == PacketType.STATE:
        return kind, unpack_state(data)
    if kind == PacketType.HAPTIC:
        return kind, unpack_haptic(data)
    if kind == PacketType.STATUS:
        return kind, unpack_status(data)
    if kind == PacketType.TIME_PING:
        return kind, unpack_time_ping(data)
    if kind == PacketType.TIME_PONG:
        return kind, unpack_time_pong(data)
    if kind == PacketType.NET_FEEDBACK:
        return kind, unpack_net_feedback(data)
    raise ProtocolError("unhandled packet type")


VIDEO_CODEC_JPEG = 0
VIDEO_CODEC_HEVC = 1
VIDEO_CODEC_AV1 = 2
VIDEO_CODEC_H264 = 3


def video_codec_value(codec: str) -> int:
    return {
        "jpeg": VIDEO_CODEC_JPEG,
        "hevc": VIDEO_CODEC_HEVC,
        "av1": VIDEO_CODEC_AV1,
        "h264": VIDEO_CODEC_H264,
    }.get((codec or "jpeg").lower(), VIDEO_CODEC_JPEG)


def video_codec_name(value: int) -> str:
    return {
        VIDEO_CODEC_JPEG: "jpeg",
        VIDEO_CODEC_HEVC: "hevc",
        VIDEO_CODEC_AV1: "av1",
        VIDEO_CODEC_H264: "h264",
    }.get(int(value), "jpeg")


def pack_video_frame(
    sequence: int,
    timestamp: float,
    layout: VideoLayout | int,
    width: int,
    height: int,
    payload: bytes,
    codec: str = "jpeg",
    keyframe: bool = True,
    config: bool = False,
) -> bytes:
    if not 1 <= width <= 0xFFFF or not 1 <= height <= 0xFFFF:
        raise ValueError("invalid video dimensions")
    layout_value = int(layout)
    if layout_value not in (
        int(VideoLayout.MONO),
        int(VideoLayout.SBS),
        int(VideoLayout.TOP_BOTTOM),
    ):
        raise ValueError(f"unknown video layout {layout}")
    stamp = float(timestamp)
    if not math.isfinite(stamp):
        raise ValueError("non-finite video frame timestamp")
    flags = video_codec_value(codec) & 0x07
    if keyframe:
        flags |= 0x08
    if config:
        flags |= 0x10
    return (
        VIDEO_FRAME.pack(
            0x01,
            layout_value,
            width,
            height,
            flags,
            sequence & 0xFFFFFFFF,
            stamp,
        )
        + payload
    )


def unpack_video_frame_details(
    data: bytes,
) -> tuple[int, int, int, int, float, bytes, str, bool, bool]:
    if len(data) < VIDEO_FRAME.size:
        raise ProtocolError("truncated video frame")
    kind, layout, width, height, flags, sequence, timestamp = VIDEO_FRAME.unpack_from(
        data, 0
    )
    if kind != 0x01:
        raise ProtocolError(f"unknown video frame kind {kind}")
    if layout not in (
        int(VideoLayout.MONO),
        int(VideoLayout.SBS),
        int(VideoLayout.TOP_BOTTOM),
    ):
        raise ProtocolError(f"unknown video layout {layout}")
    if width == 0 or height == 0:
        raise ProtocolError("invalid video dimensions")
    if not math.isfinite(timestamp):
        raise ProtocolError("non-finite video frame timestamp")
    return (
        layout,
        width,
        height,
        sequence,
        timestamp,
        data[VIDEO_FRAME.size :],
        video_codec_name(flags & 0x07),
        bool(flags & 0x08),
        bool(flags & 0x10),
    )
