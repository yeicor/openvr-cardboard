import socket
import threading

import numpy as np
import pytest

import openvrcardboard.driver_link as driver_link_module
from openvrcardboard.driver_link import (
    DriverLink,
    _finite3,
    _finite4,
    _finite4_rotation,
    build_state_packet,
)
from openvrcardboard.fusion import ComposedFrame
from openvrcardboard.mathutil import IDENTITY, from_axis_angle, normalize
from openvrcardboard.protocol import (
    Buttons,
    ControllerInput,
    DeviceFlags,
    DeviceId,
    DevicePose,
    ProtocolError,
    pack_haptic,
    pack_state,
    pack_status,
    parse_packet,
    unpack_state,
)
from openvrcardboard.types import Pose


def make_pose(position=(0.0, 0.0, 0.0), rotation=IDENTITY, **kwargs) -> Pose:
    return Pose(
        position=np.array(position, dtype=np.float64),
        rotation=np.asarray(rotation, dtype=np.float64),
        **kwargs,
    )


def test_build_state_packet_sets_flags_and_inputs():
    frame = ComposedFrame(
        hmd=make_pose(
            position=(0.0, 1.6, 0.0),
            rotation=from_axis_angle((0.0, 1.0, 0.0), 0.5),
            orientation_only=True,
        ),
        left_controller=make_pose(position=(-0.2, 1.2, -0.4)),
        trackers={100: make_pose(position=(0.0, 1.0, 0.0), valid=False)},
        inputs={
            1: ControllerInput(
                device_id=DeviceId.LEFT,
                buttons=Buttons.TRIGGER_CLICK,
                trigger=0.75,
                joystick_y=-0.5,
            )
        },
    )
    data = build_state_packet(frame, sequence=7, timestamp=12.5, prediction_ms=35.0)
    state = unpack_state(data)
    assert state.sequence == 7
    assert state.timestamp == pytest.approx(12.5)
    assert state.prediction_ms == pytest.approx(35.0)
    assert len(state.devices) == 3
    assert len(state.inputs) == 1

    hmd = state.devices[0]
    assert hmd.device_id == DeviceId.HMD
    assert int(hmd.flags) & int(DeviceFlags.POSE_VALID)
    assert int(hmd.flags) & int(DeviceFlags.CONNECTED)
    assert int(hmd.flags) & int(DeviceFlags.ORIENTATION_ONLY)

    tracker = state.devices[2]
    assert tracker.device_id == 100
    assert not (int(tracker.flags) & int(DeviceFlags.POSE_VALID))
    assert int(tracker.flags) & int(DeviceFlags.CONNECTED)

    controller_input = state.inputs[0]
    assert controller_input.trigger == pytest.approx(0.75)
    assert controller_input.joystick_y == pytest.approx(-0.5)
    assert controller_input.buttons == Buttons.TRIGGER_CLICK


def test_driver_link_closes_socket_if_bind_fails():
    class FailingSocket:
        def __init__(self):
            self.closed = False

        def setblocking(self, value):
            pass

        def bind(self, address):
            raise OSError("bind failed")

        def close(self):
            self.closed = True

    failing = FailingSocket()
    with pytest.raises(OSError):
        DriverLink(port=9, socket_factory=lambda *args: failing)
    assert failing.closed


def test_driver_link_sends_state_to_target():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(1.0)
    link = DriverLink(port=server.getsockname()[1])
    try:
        link.update_frame(ComposedFrame(hmd=make_pose(position=(0.0, 1.65, 0.0))), now=1.0)
        assert link.send_once(now=1.01)
        data, _ = server.recvfrom(4096)
        state = unpack_state(data)
        assert state.devices[0].device_id == DeviceId.HMD
        assert link.stats(now=1.01).send_packets == 1
    finally:
        link.stop()
        server.close()


def test_driver_link_sends_the_per_frame_adaptive_prediction_horizon():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(1.0)
    link = DriverLink(port=server.getsockname()[1], prediction_ms=16.0)
    try:
        frame = ComposedFrame(hmd=make_pose(position=(0.0, 1.65, 0.0)))
        link.update_frame(frame, now=1.0, prediction_ms=42.5)
        assert link.prediction_ms == pytest.approx(42.5)
        assert link.send_once(now=1.01)
        state = unpack_state(server.recvfrom(4096)[0])
        assert state.prediction_ms == pytest.approx(42.5)
        assert link.stats(now=1.01).prediction_ms == pytest.approx(42.5)

        # Zero strength must put an exact zero horizon on the wire, and the
        # stored horizon travels with its frame even if the fallback changes.
        link.update_frame(frame, now=1.02, prediction_ms=0.0)
        link.set_prediction_ms(75.0)
        assert link.send_once(now=1.03)
        state = unpack_state(server.recvfrom(4096)[0])
        assert state.prediction_ms == 0.0

        # Two-argument callers keep using the current fallback horizon.
        link.update_frame(frame, now=1.04)
        assert link.send_once(now=1.05)
        state = unpack_state(server.recvfrom(4096)[0])
        assert state.prediction_ms == pytest.approx(75.0)

        # Invalid dynamic horizons are sanitized instead of breaking the link.
        link.update_frame(frame, now=1.06, prediction_ms=float("nan"))
        assert link.prediction_ms == 0.0
        link.update_frame(frame, now=1.07, prediction_ms=5000.0)
        assert link.prediction_ms == pytest.approx(1000.0)
    finally:
        link.stop()
        server.close()


def test_driver_link_suppresses_stale_frames():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    link = DriverLink(port=server.getsockname()[1], stale_after_s=0.5)
    try:
        link.update_frame(ComposedFrame(hmd=make_pose()), now=1.0)
        assert not link.send_once(now=2.0)
    finally:
        link.stop()
        server.close()


def test_driver_link_receives_haptics_and_status():
    haptic_event = threading.Event()
    status_event = threading.Event()
    received = {}

    def on_haptic(event):
        received["haptic"] = event
        haptic_event.set()

    def on_status(status):
        received["status"] = status
        status_event.set()

    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    link = DriverLink(
        host="127.0.0.1",
        port=server.getsockname()[1],
        on_haptic=on_haptic,
        on_status=on_status,
    )
    link.start()
    try:
        link.update_frame(ComposedFrame(hmd=make_pose()), now=1.0)
        link.send_once(now=1.0)
        target = ("127.0.0.1", link.local_port)
        server.sendto(pack_haptic(3, DeviceId.LEFT, 0.8, 160.0, 0.05), target)
        server.sendto(pack_status(4, device_count=3, uptime_ms=50, state_packets=9, parse_errors=1), target)
        assert haptic_event.wait(1.0)
        assert status_event.wait(1.0)

        haptic = received["haptic"]
        assert haptic.device_id == DeviceId.LEFT
        assert haptic.amplitude == pytest.approx(0.8)
        status = received["status"]
        assert status.device_count == 3
        assert status.state_packets == 9

        stats = link.stats()
        assert stats.haptic_packets == 1
        assert stats.status_packets == 1
        assert stats.connected
    finally:
        link.stop()
        server.close()


def test_driver_link_drains_queued_datagrams_without_inner_select(monkeypatch):
    statuses = []
    link = DriverLink(port=9, on_status=statuses.append)
    packets = [
        pack_status(
            10,
            device_count=2,
            uptime_ms=20,
            state_packets=5,
            parse_errors=0,
        ),
        pack_status(
            11,
            device_count=2,
            uptime_ms=30,
            state_packets=6,
            parse_errors=0,
        ),
    ]
    timeouts = []

    class FakeSocket:
        def recvfrom(self, size):
            if packets:
                return packets.pop(0), ("127.0.0.1", 39100)
            raise BlockingIOError

    def fake_select(readable, writable, exceptional, timeout=None):
        timeouts.append(timeout)
        assert readable == [link._socket]
        return [link._socket], [], []

    original_select = driver_link_module.select.select
    monkeypatch.setattr(driver_link_module.select, "select", fake_select)
    original_socket = link._socket
    link._socket = FakeSocket()
    # Stop as soon as both queued datagrams are delivered so the loop drains
    # them in one batch instead of blocking on the next select.
    original_count = len(statuses)

    def stop_after_two(payload):
        statuses.append(payload)
        if len(statuses) - original_count == 2:
            link._stop.set()

    link.on_status = stop_after_two
    try:
        link._receive_loop()
        assert [status.sequence for status in statuses] == [10, 11]
        assert timeouts == [0.1]
    finally:
        link._socket = original_socket
        monkeypatch.setattr(driver_link_module.select, "select", original_select)
        link.stop()
    assert not packets


def test_unpack_state_rejects_unknown_input_device_id():
    packet = bytearray(
        pack_state(
            1,
            1.0,
            [],
            [ControllerInput(device_id=DeviceId.LEFT, trigger=0.5)],
        )
    )
    # Input count occupies four bytes after the 12-byte header, 16-byte
    # timestamp/count block and the (empty) device array.
    input_offset = 12 + 16 + 4
    packet[input_offset] = 9
    with pytest.raises(ProtocolError, match="invalid controller input"):
        unpack_state(bytes(packet))
    with pytest.raises(ProtocolError):
        parse_packet(bytes(packet))


def test_driver_link_survives_a_malformed_state_input_id():
    status_event = threading.Event()
    received = {}

    def on_status(status):
        received["status"] = status
        status_event.set()

    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    link = DriverLink(
        host="127.0.0.1",
        port=server.getsockname()[1],
        on_status=on_status,
    )
    link.start()
    try:
        link.update_frame(ComposedFrame(hmd=make_pose()), now=1.0)
        link.send_once(now=1.0)
        target = ("127.0.0.1", link.local_port)
        malformed = bytearray(
            pack_state(
                2,
                1.0,
                [],
                [ControllerInput(device_id=DeviceId.RIGHT)],
            )
        )
        malformed[12 + 16 + 4] = 42
        server.sendto(bytes(malformed), target)
        server.sendto(
            pack_status(3, device_count=1, uptime_ms=10, state_packets=1, parse_errors=0),
            target,
        )
        assert status_event.wait(1.0)
        assert received["status"].device_count == 1
        assert link.stats().parse_errors == 1
        assert link.stats().status_packets == 1
    finally:
        link.stop()
        server.close()


def test_driver_link_stop_closes_unstarted_socket_and_can_start_again():
    link = DriverLink(port=9)
    try:
        assert link.local_port > 0
        link.stop()
        assert link.local_port == 0
        link.start()
        assert link.running
        assert link.local_port > 0
    finally:
        link.stop()
    assert not link.running
    assert link.local_port == 0


def test_driver_link_can_restart():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(1.0)
    link = DriverLink(port=server.getsockname()[1])
    try:
        link.start()
        link.stop()
        link.start()
        link.update_frame(ComposedFrame(hmd=make_pose()), now=1.0)
        assert link.send_once(now=1.0)
        data, _ = server.recvfrom(4096)
        assert unpack_state(data).devices
    finally:
        link.stop()
        server.close()


def test_driver_link_does_not_overlap_a_lingering_worker_thread():
    link = DriverLink(port=9)
    fake_threads = [
        type(
            "LingeringThread",
            (),
            {"is_alive": lambda self: True, "join": lambda self, timeout=None: None},
        )()
    ]
    link._threads = fake_threads
    try:
        link.start()
        assert not link.running
        assert link._threads is fake_threads
        assert link.local_port > 0
    finally:
        link._threads = []
        link.stop()


def test_driver_link_stop_retains_a_non_current_lingering_worker_thread():
    link = DriverLink(port=9)
    lingering = type(
        "LingeringThread",
        (),
        {"is_alive": lambda self: True, "join": lambda self, timeout=None: None},
    )()
    link._threads = [lingering]
    try:
        link.stop()
        assert link._threads == [lingering]
        link.start()
        assert not link.running
        assert link._threads == [lingering]
    finally:
        link._threads = []
        link.stop()


def test_driver_link_cleans_up_when_a_worker_thread_fails_to_start(monkeypatch):
    import openvrcardboard.driver_link as driver_link_module

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("cannot start worker")

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(driver_link_module.threading, "Thread", FailingThread)
    link = DriverLink(port=9)
    try:
        with pytest.raises(RuntimeError, match="cannot start worker"):
            link.start()
        assert not link.running
        assert link._stop.is_set()
        assert link._threads == []
    finally:
        link.stop()

def test_build_state_packet_fast_path_matches_generic_inputs_and_edges():
    position = np.array([0.1, -1.2, 3.4], dtype=np.float64)
    rotation = np.array([0.9, 0.1, 0.2, 0.3], dtype=np.float64)
    velocity = np.array([0.4, 0.5, 0.6], dtype=np.float64)
    angular = np.array([-0.1, 0.2, -0.3], dtype=np.float64)
    fast_frame = ComposedFrame(
        hmd=Pose(
            position=position,
            rotation=rotation,
            velocity=velocity,
            angular_velocity=angular,
            valid=True,
            orientation_only=True,
        )
    )
    generic_frame = ComposedFrame(
        hmd=Pose(
            position=position.tolist(),
            rotation=rotation.tolist(),
            velocity=velocity.tolist(),
            angular_velocity=angular.tolist(),
            valid=True,
            orientation_only=True,
        )
    )
    assert build_state_packet(fast_frame, 3, 1.5, 42.0) == build_state_packet(
        generic_frame, 3, 1.5, 42.0
    )

    # Foreign dtypes, wrapped shapes, non-contiguous views and malformed
    # vectors keep the generic conversion semantics.
    wrapped = ComposedFrame(
        hmd=Pose(
            position=np.array([[0.1, -1.2, 3.4]], dtype=np.float64),
            rotation=np.array([0.9, 0.1, 0.2, 0.3], dtype=np.float32),
            velocity=position[::-1],
            angular_velocity=np.array([1.0, 2.0], dtype=np.float64),
        )
    )
    wrapped_state = unpack_state(build_state_packet(wrapped, 4, 1.5, 0.0))
    assert wrapped_state.devices[0].position == pytest.approx((0.1, -1.2, 3.4))
    assert wrapped_state.devices[0].velocity == pytest.approx((3.4, -1.2, 0.1))
    assert wrapped_state.devices[0].angular_velocity == pytest.approx((0.0, 0.0, 0.0))
    assert wrapped_state.devices[0].rotation == pytest.approx(
        tuple(float(v) for v in normalize(np.asarray(rotation, dtype=np.float32)))
    )

    # Non-finite device fields sanitize to zeros/identity, matching the old
    # NumPy path, while degenerate quaternions use the original norm gate.
    bad_frame = ComposedFrame(
        hmd=Pose(
            position=np.array([float("nan"), 2.0, float("inf")], dtype=np.float64),
            rotation=np.array([float("nan"), 0.0, 0.0, 1.0], dtype=np.float64),
            velocity=np.array([float("inf"), float("nan"), -float("inf")]),
            angular_velocity=np.array([float("nan"), 0.0, 0.0]),
        )
    )
    bad_state = unpack_state(build_state_packet(bad_frame, 5, 1.5, 0.0))
    assert bad_state.devices[0].position == pytest.approx((0.0, 2.0, 0.0))
    assert bad_state.devices[0].velocity == pytest.approx((0.0, 0.0, 0.0))
    assert bad_state.devices[0].angular_velocity == pytest.approx((0.0, 0.0, 0.0))
    assert bad_state.devices[0].rotation == pytest.approx((0.0, 0.0, 0.0, 1.0))

    for tiny in (
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([8e-9, 0.0, 0.0, 0.0], dtype=np.float64),
    ):
        expected = tuple(float(v) for v in normalize(_finite4(tiny, (0.0, 0.0, 0.0, 1.0))))
        assert _finite4_rotation(tiny) == expected
        assert build_state_packet(
            ComposedFrame(hmd=Pose(rotation=tiny)), 6, 1.0, 0.0
        ) == build_state_packet(
            ComposedFrame(hmd=Pose(rotation=tiny.tolist())), 6, 1.0, 0.0
        )
    assert _finite4_rotation(np.array([2e-8, 0.0, 0.0, 0.0])) == (1.0, 0.0, 0.0, 0.0)
    huge = np.array([1e308, 1e308, 0.0, 0.0], dtype=np.float64)
    assert _finite4_rotation(huge) == (0.0, 0.0, 0.0, 1.0)


def test_driver_link_sanitizes_overflowing_vectors_and_prediction():
    huge = 10**400
    assert _finite3([huge, 1.0, 2.0]).tolist() == [0.0, 0.0, 0.0]
    assert _finite4([huge, 0.0, 0.0, 1.0]).tolist() == [0.0, 0.0, 0.0, 1.0]
    assert DriverLink._clamp_prediction(huge) == 0.0


def test_pack_state_tuple_fast_path_matches_generic_sequences():
    tuple_pose = DevicePose(
        device_id=DeviceId.HMD,
        position=(0.1, 1.2, -1.5),
        rotation=(0.9, 0.1, 0.2, 0.3),
        velocity=(0.1, 0.2, 0.3),
        angular_velocity=(0.4, 0.5, 0.6),
        flags=DeviceFlags.POSE_VALID | DeviceFlags.CONNECTED,
    )
    list_pose = DevicePose(
        device_id=DeviceId.HMD,
        position=[0.1, 1.2, -1.5],
        rotation=[0.9, 0.1, 0.2, 0.3],
        velocity=[0.1, 0.2, 0.3],
        angular_velocity=[0.4, 0.5, 0.6],
        flags=DeviceFlags.POSE_VALID | DeviceFlags.CONNECTED,
    )
    inputs = [ControllerInput(DeviceId.LEFT, trigger=0.75)]
    assert pack_state(9, 12.5, [tuple_pose], inputs, 35.0) == pack_state(
        9, 12.5, [list_pose], inputs, 35.0
    )
    assert pack_state(10, 12.5, (p for p in [list_pose]), inputs, 35.0) == pack_state(
        10, 12.5, [tuple_pose], inputs, 35.0
    )
    malformed = DevicePose(device_id=DeviceId.HMD, position=(1.0, 2.0))
    with pytest.raises(Exception):
        pack_state(11, 12.5, [malformed], inputs, 0.0)


def test_build_state_packet_validates_device_and_input_limits():
    pose = make_pose()
    too_many_devices = ComposedFrame(
        trackers={DeviceId.TRACKER_BASE + index: pose for index in range(17)}
    )
    with pytest.raises(ValueError, match="device count out of range"):
        build_state_packet(too_many_devices, 1, 1.0)

    too_many_inputs = ComposedFrame(
        inputs={
            index: ControllerInput(DeviceId.LEFT, trigger=index / 10.0)
            for index in range(9)
        }
    )
    with pytest.raises(ValueError, match="input count out of range"):
        build_state_packet(too_many_inputs, 1, 1.0)

    invalid_device = ComposedFrame(trackers={256: pose})
    with pytest.raises(ValueError, match="device_id out of range"):
        build_state_packet(invalid_device, 1, 1.0)
