import socket
import threading
import time

import numpy as np
import pytest

from openvrcardboard.phone_link import PhoneImuReceiver
from openvrcardboard.protocol import (
    PhoneImuPacket,
    pack_imu,
    pack_time_ping,
    unpack_time_pong,
)


def valid_imu(sequence: int, **kwargs):
    values = dict(
        timestamp=10.0,
        quaternion=[0.0, 0.0, 0.0, 1.0],
        gyroscope=[0.1, 0.2, 0.3],
        acceleration=[0.0, 0.0, 9.81],
        accuracy=3,
        screen_rotation=2,
    )
    values.update(kwargs)
    return pack_imu(sequence=sequence, **values)


def feed(receiver, sequence, now, phone_time=None, address=("192.168.1.20", 5555)):
    """Deliver one packet and flush the reorder buffer deterministically."""
    if phone_time is None:
        phone_time = now
    accepted = receiver.handle_datagram(
        valid_imu(sequence, timestamp=phone_time), address, now=now
    )
    receiver.flush(now + 1.0)
    return accepted


def test_receiver_closes_socket_if_udp_bind_fails():
    class FailingSocket:
        def __init__(self):
            self.closed = False

        def setsockopt(self, *args):
            pass

        def bind(self, address):
            raise OSError("bind failed")

        def close(self):
            self.closed = True

    failing = FailingSocket()
    with pytest.raises(OSError):
        PhoneImuReceiver(port=0, socket_factory=lambda *args: failing)
    assert failing.closed


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_receiver_start_failure_cleans_up_threads(monkeypatch, fail_at):
    import openvrcardboard.phone_link as phone_link_module

    real_thread = threading.Thread
    created = []

    class FailingThread:
        def __init__(self, *args, **kwargs):
            self._thread = real_thread(*args, **kwargs)
            self._started = False
            self._number = len(created) + 1
            created.append(self)

        def start(self):
            if self._number == fail_at:
                raise RuntimeError("cannot start worker")
            self._thread.start()
            self._started = True

        def is_alive(self):
            return self._started and self._thread.is_alive()

        def join(self, timeout=None):
            if self._started:
                self._thread.join(timeout)

    monkeypatch.setattr(phone_link_module.threading, "Thread", FailingThread)
    receiver = PhoneImuReceiver(port=0, tcp=True)
    try:
        with pytest.raises(RuntimeError, match="cannot start worker"):
            receiver.start()
        assert not receiver.running
        assert receiver._thread is None
        assert receiver._tcp_thread is None
        assert receiver._flush_thread is None
        assert created and all(not thread.is_alive() for thread in created)
        receiver.stop()
        assert receiver.local_port == 0
    finally:
        receiver.stop()


def test_receiver_accepts_samples_and_rejects_out_of_order():
    events = []
    receiver = PhoneImuReceiver(port=0, on_sample=events.append)
    try:
        address = ("192.168.1.20", 5555)
        assert receiver.handle_datagram(valid_imu(10, timestamp=1.0), address, now=1.0)
        receiver.flush(2.0)
        assert receiver.handle_datagram(valid_imu(9, timestamp=0.99), address, now=1.01) is False
        assert receiver.handle_datagram(valid_imu(10, timestamp=1.0), address, now=1.02) is False
        assert receiver.handle_datagram(valid_imu(11, timestamp=1.03), address, now=1.03)
        receiver.flush(2.0)

        assert [sample.sequence for sample in events] == [10, 11]
        sample = receiver.latest()
        assert sample.sequence == 11
        assert sample.source_address == "192.168.1.20:5555"
        assert sample.screen_rotation == 2
        assert sample.quaternion == pytest.approx([0.0, 0.0, 0.0, 1.0])
        assert sample.received_at == 1.03
        assert sample.timestamp == pytest.approx(1.03)
    finally:
        receiver.stop()


def test_receiver_rejects_malformed_packet_from_other_source_without_takeover():
    events = []
    receiver = PhoneImuReceiver(port=0, on_sample=events.append)
    address = ("10.0.0.2", 1000)
    other = ("10.0.0.3", 2000)
    try:
        assert feed(receiver, 500, 1.0, phone_time=10.0, address=address)
        before = receiver.stats(now=1.05)
        assert not receiver.handle_datagram(
            valid_imu(1, timestamp=10.01, quaternion=[0.0, 0.0, float("nan"), 1.0]),
            other,
            now=1.01,
        )
        assert not receiver.handle_datagram(
            valid_imu(1, timestamp=10.01, quaternion=[0.0, 0.0, 0.0, 0.0]),
            other,
            now=1.01,
        )
        assert not receiver.handle_datagram(
            valid_imu(1, timestamp=float("inf")), other, now=1.01
        )
        after = receiver.stats(now=1.05)
        assert after.address == before.address == "10.0.0.2:1000"
        assert after.last_sequence == 500
        assert after.clock_offset_ms == pytest.approx(before.clock_offset_ms)
        assert after.buffered_samples == before.buffered_samples == 0
        # The original phone keeps streaming from sequence 501.
        assert feed(receiver, 501, 1.04, phone_time=10.04, address=address)
        assert [sample.sequence for sample in events] == [500, 501]
    finally:
        receiver.stop()


def test_malformed_packet_from_other_source_keeps_pending_reorder_buffer():
    events = []
    receiver = PhoneImuReceiver(port=0, on_sample=events.append)
    address = ("10.0.0.2", 1000)
    other = ("10.0.0.3", 2000)
    try:
        assert receiver.handle_datagram(
            valid_imu(2, timestamp=10.05), address, now=1.05
        )
        assert receiver.stats(now=1.05).buffered_samples == 1
        assert not receiver.handle_datagram(
            valid_imu(1, timestamp=10.01, quaternion=[0.0, 0.0, float("nan"), 1.0]),
            other,
            now=1.051,
        )
        assert receiver.stats(now=1.051).buffered_samples == 1
        assert receiver.handle_datagram(
            valid_imu(3, timestamp=10.06), address, now=1.052
        )
        receiver.flush(2.0)
        assert [sample.sequence for sample in events] == [2, 3]
    finally:
        receiver.stop()


def test_receiver_resets_sequence_and_clock_for_new_phone():
    receiver = PhoneImuReceiver(port=0)
    try:
        feed(receiver, 500, 1.0, phone_time=10.0, address=("10.0.0.2", 1000))
        feed(receiver, 1, 1.1, phone_time=20.0, address=("10.0.0.3", 2000))
        feed(receiver, 2, 1.11, phone_time=20.01, address=("10.0.0.3", 2000))
        sample = receiver.latest()
        assert sample.source_address == "10.0.0.3:2000"
        assert sample.timestamp == pytest.approx(1.11, abs=0.02)
        assert receiver.stats(now=1.2).rate_hz > 0.0
    finally:
        receiver.stop()


def test_receiver_reorders_network_packets_and_drops_stale_ones():
    events = []
    receiver = PhoneImuReceiver(port=0, on_sample=events.append)
    address = ("10.0.0.2", 1000)
    try:
        # Sequence 2 overtakes sequence 1 on the network.  Both are still
        # emitted in sensor-time order once the buffer fills.
        assert receiver.handle_datagram(
            valid_imu(2, timestamp=10.05), address, now=1.05
        )
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=10.04), address, now=1.06
        )
        assert receiver.handle_datagram(
            valid_imu(3, timestamp=10.06), address, now=1.06
        )
        receiver.flush(2.0)
        assert [sample.sequence for sample in events] == [1, 2, 3]
        assert [sample.timestamp for sample in events] == pytest.approx(
            [1.04, 1.05, 1.06]
        )
        # A late sample older than the emit watermark is discarded, not
        # delivered with an old pose.
        assert receiver.handle_datagram(
            valid_imu(4, timestamp=10.03), address, now=1.07
        ) is False
        assert receiver.stats().dropped_samples >= 1
    finally:
        receiver.stop()


def test_receiver_requires_the_pairing_token_when_configured():
    from openvrcardboard.pairing import TokenRegistry

    events = []
    receiver = PhoneImuReceiver(
        port=0,
        token_registry=TokenRegistry(["correct horse"]),
        on_sample=events.append,
    )
    address = ("192.168.1.20", 5555)
    try:
        assert not receiver.handle_datagram(valid_imu(1, timestamp=1.0), address, now=1.0)
        assert not receiver.handle_datagram(
            valid_imu(2, timestamp=1.01, token="wrong"), address, now=1.01
        )
        assert receiver.handle_datagram(
            valid_imu(3, timestamp=1.02, token="correct horse"), address, now=1.02
        )
        receiver.flush(2.0)
        assert [sample.sequence for sample in events] == [3]
        stats = receiver.stats()
        assert stats.auth_failures == 2
        assert stats.samples == 1
    finally:
        receiver.stop()


def test_receiver_rejects_unauthenticated_time_pings():
    from openvrcardboard.pairing import TokenRegistry

    receiver = PhoneImuReceiver(
        port=0, token_registry=TokenRegistry(["secret"])
    )
    try:
        assert not receiver.handle_datagram(
            pack_time_ping(1, 10.0), ("10.0.0.2", 1000), now=1.0
        )
        assert not receiver.handle_datagram(
            pack_time_ping(2, 10.0, token="wrong"), ("10.0.0.2", 1000), now=1.0
        )
        assert receiver.handle_datagram(
            pack_time_ping(3, 10.0, token="secret"), ("10.0.0.2", 1000), now=1.0
        ) is False  # pings are answered, not samples
        stats = receiver.stats()
        assert stats.pings == 1
        assert stats.auth_failures == 2
    finally:
        receiver.stop()


def test_time_ping_from_other_source_does_not_corrupt_active_phone_clock():
    receiver = PhoneImuReceiver(port=0)
    active = ("10.0.0.2", 1000)
    other = ("10.0.0.3", 2000)
    pongs = []
    try:
        assert feed(receiver, 5, 1.0, phone_time=10.0, address=active)
        before = receiver.stats(now=1.05)
        # An authenticated ping from another device is still answered, but its
        # unrelated clock must not reset the active phone's clock window.
        assert receiver.handle_datagram(
            pack_time_ping(1, 500.0), other, now=1.05, reply=pongs.append
        ) is False
        after = receiver.stats(now=1.05)
        assert after.pings == before.pings + 1
        assert after.clock_offset_ms == pytest.approx(before.clock_offset_ms)
        assert after.address == before.address == "10.0.0.2:1000"

        # Pings from the active phone still participate in clock sync.
        assert receiver.handle_datagram(
            pack_time_ping(2, 10.06), active, now=1.06, reply=pongs.append
        ) is False
        decoded = [unpack_time_pong(pong) for pong in pongs]
        assert [pong.sequence for pong in decoded] == [1, 2]
        assert decoded[0].client_time == pytest.approx(500.0)
        assert decoded[1].client_time == pytest.approx(10.06)
        assert receiver.stats(now=1.06).pings == before.pings + 2
        assert feed(receiver, 6, 1.06, phone_time=10.06, address=active)
        sample = receiver.latest()
        assert sample.sequence == 6
        assert sample.timestamp == pytest.approx(1.06, abs=0.01)
    finally:
        receiver.stop()

    # Before any phone streams, a ping is still allowed to seed the clock.
    fresh = PhoneImuReceiver(port=0)
    try:
        assert fresh.handle_datagram(pack_time_ping(1, 10.0), other, now=1.0) is False
        assert fresh.stats().clock_offset_ms == pytest.approx(-9000.0)
    finally:
        fresh.stop()


def test_receiver_rejects_non_finite_and_malformed_packets():
    receiver = PhoneImuReceiver(port=0)
    try:
        address = ("10.0.0.2", 1000)
        assert not receiver.handle_datagram(valid_imu(1, quaternion=[0, 0, float("nan"), 1]), address)
        assert not receiver.handle_datagram(valid_imu(2, gyroscope=[float("inf"), 0, 0]), address)
        assert not receiver.handle_datagram(b"junk", address)
        stats = receiver.stats()
        assert stats.samples == 0
        assert stats.parse_errors >= 3
    finally:
        receiver.stop()


def test_receiver_estimates_rate():
    receiver = PhoneImuReceiver(port=0)
    try:
        address = ("10.0.0.2", 1000)
        for index in range(20):
            now = 1.0 + index * 0.01
            assert feed(receiver, index, now, phone_time=10.0 + index * 0.01,
                        address=address)
        stats = receiver.stats(now=1.19)
        assert stats.rate_hz == pytest.approx(100.0, rel=0.15)
        assert stats.samples == 20
        assert stats.last_sequence == 19
    finally:
        receiver.stop()


def test_receiver_answers_time_ping():
    receiver = PhoneImuReceiver(port=0)
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    client.settimeout(1.0)
    try:
        receiver.start()
        client.sendto(pack_time_ping(7, 123.5), ("127.0.0.1", receiver.local_port))
        data, _ = client.recvfrom(4096)
        pong = unpack_time_pong(data)
        assert pong.sequence == 7
        assert pong.client_time == pytest.approx(123.5)
        assert pong.server_time > 0.0
        assert receiver.stats().pings == 1
    finally:
        client.close()
        receiver.stop()


def test_receiver_thread_receives_sample_and_restarts():
    received = threading.Event()
    receiver = PhoneImuReceiver(port=0, on_sample=lambda sample: received.set())
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        receiver.start()
        client.sendto(valid_imu(1, timestamp=10.0), ("127.0.0.1", receiver.local_port))
        assert received.wait(1.0)
        assert receiver.stats().connected
        receiver.stop()
        receiver.start()
        assert receiver.running
    finally:
        receiver.stop()
        client.close()


def _send_tcp_frame(connection, packet: bytes, chunked: bool = False) -> None:
    frame = len(packet).to_bytes(4, "big") + packet
    if chunked:
        for byte in frame:
            connection.sendall(bytes([byte]))
    else:
        connection.sendall(frame)


def _recv_tcp_exact(connection, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        chunk = connection.recv(count - len(data))
        assert chunk, "connection closed before frame completed"
        data.extend(chunk)
    return bytes(data)


def _recv_tcp_frame(connection) -> bytes:
    header = _recv_tcp_exact(connection, 4)
    length = int.from_bytes(header, "big")
    return _recv_tcp_exact(connection, length)


def test_receiver_accepts_framed_tcp_imu_across_socket_timeouts():
    events = []
    receiver = PhoneImuReceiver(port=0, tcp=True, on_sample=events.append)
    connection = None
    try:
        receiver.start()
        connection = socket.create_connection(
            ("127.0.0.1", receiver.tcp_port), timeout=3.0
        )
        connection.settimeout(3.0)
        packet = valid_imu(7, timestamp=10.0)
        frame = len(packet).to_bytes(4, "big") + packet
        # Pause longer than the server's 0.5 s socket timeout both in the
        # middle of the length header and in the middle of the payload. The
        # receiver must retain partial bytes instead of desynchronising.
        connection.sendall(frame[:2])
        time.sleep(0.65)
        connection.sendall(frame[2:10])
        time.sleep(0.65)
        connection.sendall(frame[10:])
        deadline = time.monotonic() + 2.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [sample.sequence for sample in events] == [7]

        # Framing is still aligned for a following time ping.
        _send_tcp_frame(connection, pack_time_ping(8, 25.5))
        pong = unpack_time_pong(_recv_tcp_frame(connection))
        assert pong.sequence == 8
        assert pong.client_time == pytest.approx(25.5)
    finally:
        if connection is not None:
            connection.close()
        receiver.stop()


def test_receiver_accepts_framed_tcp_imu_and_time_pings():
    from openvrcardboard.pairing import TokenRegistry

    registry = TokenRegistry(["paired-token"])
    events = []
    receiver = PhoneImuReceiver(
        port=0,
        tcp=True,
        token_registry=registry,
        on_sample=events.append,
    )
    connection = socket.create_connection(("127.0.0.1", receiver.tcp_port), timeout=3.0)
    connection.settimeout(3.0)
    try:
        receiver.start()
        # Unauthenticated samples are rejected even over loopback TCP.
        _send_tcp_frame(connection, valid_imu(1, timestamp=10.0))
        # The framed TIME_PONG confirms the server processed the bad frame
        # before the next authenticated frame in order.
        _send_tcp_frame(
            connection, pack_time_ping(5, 123.25, token="paired-token")
        )
        pong = unpack_time_pong(_recv_tcp_frame(connection))
        assert pong.sequence == 5
        assert pong.client_time == pytest.approx(123.25)
        assert receiver.stats().auth_failures == 1
        assert receiver.stats().samples == 0

        # Split frames across TCP writes to verify length-prefix framing.
        _send_tcp_frame(
            connection,
            valid_imu(2, timestamp=10.1, token="paired-token"),
            chunked=True,
        )
        deadline = time.monotonic() + 2.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [sample.sequence for sample in events] == [2]
        sample = receiver.latest()
        assert sample.source_address.startswith("127.0.0.1:")
        assert sample.timestamp > 0.0
        assert sample.screen_rotation == 2

        # Wrong tokens are rejected over the framed TCP path as well.
        _send_tcp_frame(
            connection, valid_imu(3, timestamp=10.2, token="wrong-token")
        )
        _send_tcp_frame(
            connection, pack_time_ping(6, 200.0, token="paired-token")
        )
        pong = unpack_time_pong(_recv_tcp_frame(connection))
        assert pong.sequence == 6
        assert receiver.stats().auth_failures == 2
        assert receiver.stats().samples == 1
        assert receiver.stats().pings == 2
    finally:
        connection.close()
        receiver.stop()


def test_receiver_parses_multiple_framed_tcp_packets_from_one_chunk():
    events = []
    receiver = PhoneImuReceiver(port=0, tcp=True, on_sample=events.append)
    connection = None
    try:
        receiver.start()
        connection = socket.create_connection(
            ("127.0.0.1", receiver.tcp_port), timeout=3.0
        )
        connection.settimeout(3.0)
        packets = (
            pack_time_ping(11, 10.0),
            valid_imu(1, timestamp=10.0),
            pack_time_ping(12, 10.1),
            pack_time_ping(13, 10.2),
        )
        chunk = b"".join(len(packet).to_bytes(4, "big") + packet for packet in packets)
        connection.sendall(chunk)
        pongs = [_recv_tcp_frame(connection) for _ in range(3)]
        decoded = [unpack_time_pong(pong) for pong in pongs]
        assert [pong.sequence for pong in decoded] == [11, 12, 13]
        assert [pong.client_time for pong in decoded] == pytest.approx(
            [10.0, 10.1, 10.2]
        )
        deadline = time.monotonic() + 2.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [sample.sequence for sample in events] == [1]
        stats = receiver.stats()
        assert stats.pings == 3
        assert stats.samples == 1
    finally:
        if connection is not None:
            connection.close()
        receiver.stop()


def test_receiver_uses_separate_tcp_port_when_udp_port_is_ephemeral(monkeypatch):
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    blocked_port = blocker.getsockname()[1]

    class FakeUdpSocket:
        def getsockname(self):
            return ("127.0.0.1", blocked_port)

        def close(self):
            pass

    monkeypatch.setattr(
        PhoneImuReceiver, "_open_socket", lambda self: FakeUdpSocket()
    )
    receiver = PhoneImuReceiver(host="127.0.0.1", port=0, tcp=True)
    try:
        assert receiver.tcp_port > 0
        assert receiver.tcp_port != blocked_port
    finally:
        receiver._tcp_socket.close()
        blocker.close()


@pytest.mark.parametrize("length", [0, 4097])
def test_receiver_closes_tcp_connection_on_invalid_frame_length(length):
    receiver = PhoneImuReceiver(port=0, tcp=True)
    receiver.start()
    connection = socket.create_connection(("127.0.0.1", receiver.tcp_port), timeout=3.0)
    try:
        connection.settimeout(3.0)
        connection.sendall(length.to_bytes(4, "big"))
        try:
            closed = connection.recv(1) == b""
        except (ConnectionResetError, BrokenPipeError):
            closed = True
        assert closed
    finally:
        connection.close()
        receiver.stop()


def test_receiver_bounds_tcp_clients_and_accepts_after_disconnect():
    receiver = PhoneImuReceiver(port=0, tcp=True)
    receiver.MAX_TCP_CLIENTS = 1
    first = None
    second = None
    try:
        receiver.start()
        first = socket.create_connection(("127.0.0.1", receiver.tcp_port), timeout=3.0)
        deadline = time.monotonic() + 2.0
        while len(receiver._tcp_clients) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(receiver._tcp_clients) == 1

        second = socket.create_connection(
            ("127.0.0.1", receiver.tcp_port), timeout=3.0
        )
        second.settimeout(2.0)
        try:
            closed = second.recv(1) == b""
        except (ConnectionResetError, BrokenPipeError):
            closed = True
        assert closed
        assert len(receiver._tcp_clients) == 1

        # The accepted connection still works with length-prefixed framing.
        first.settimeout(3.0)
        _send_tcp_frame(first, pack_time_ping(9, 33.5))
        pong = unpack_time_pong(_recv_tcp_frame(first))
        assert pong.sequence == 9

        second.close()
        second = None
        first.close()
        first = None
        deadline = time.monotonic() + 2.0
        while receiver._tcp_clients and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not receiver._tcp_clients

        replacement = socket.create_connection(
            ("127.0.0.1", receiver.tcp_port), timeout=3.0
        )
        try:
            replacement.settimeout(3.0)
            _send_tcp_frame(replacement, pack_time_ping(10, 44.5))
            pong = unpack_time_pong(_recv_tcp_frame(replacement))
            assert pong.sequence == 10
        finally:
            replacement.close()
    finally:
        if first is not None:
            first.close()
        if second is not None:
            second.close()
        receiver.stop()


def test_receiver_accept_loop_survives_client_thread_start_failure(monkeypatch):
    import openvrcardboard.phone_link as phone_link_module

    receiver = PhoneImuReceiver(port=0, tcp=True)
    first = None
    try:
        receiver.start()
        real_thread = threading.Thread
        failed = threading.Event()

        class FailingThread:
            def __init__(self, *args, **kwargs):
                self._thread = real_thread(*args, **kwargs)

            def start(self):
                failed.set()
                raise RuntimeError("cannot start client")

        monkeypatch.setattr(phone_link_module.threading, "Thread", FailingThread)
        first = socket.create_connection(
            ("127.0.0.1", receiver.tcp_port), timeout=3.0
        )
        assert failed.wait(2.0)
        deadline = time.monotonic() + 2.0
        while receiver._tcp_clients and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not receiver._tcp_clients
        first.settimeout(2.0)
        try:
            closed = first.recv(1) == b""
        except (ConnectionResetError, BrokenPipeError):
            closed = True
        assert closed

        monkeypatch.setattr(phone_link_module.threading, "Thread", real_thread)
        replacement = socket.create_connection(
            ("127.0.0.1", receiver.tcp_port), timeout=3.0
        )
        try:
            replacement.settimeout(3.0)
            _send_tcp_frame(replacement, pack_time_ping(11, 55.5))
            pong = unpack_time_pong(_recv_tcp_frame(replacement))
            assert pong.sequence == 11
        finally:
            replacement.close()
    finally:
        if first is not None:
            first.close()
        receiver.stop()


def test_rejected_duplicate_packet_does_not_mutate_clock_window_or_state():
    receiver = PhoneImuReceiver(port=0)
    address = ("10.0.0.2", 1000)
    try:
        assert feed(receiver, 5, 2.0, phone_time=10.0, address=address)
        before = receiver.stats(now=2.05)
        # Same sequence with a wildly different timestamp would reset the
        # clock window if it were applied before sequence validation.
        assert not receiver.handle_datagram(
            valid_imu(5, timestamp=50.0), address, now=2.05
        )
        after = receiver.stats(now=2.05)
        assert after.clock_offset_ms == pytest.approx(before.clock_offset_ms)
        assert after.last_sequence == before.last_sequence == 5
        assert after.last_seen == pytest.approx(before.last_seen)
        assert feed(receiver, 6, 2.1, phone_time=10.1, address=address)
        sample = receiver.latest()
        assert sample.sequence == 6
        assert sample.timestamp == pytest.approx(2.1)
    finally:
        receiver.stop()


def test_prospective_clock_offset_matches_bounded_deque_without_copy():
    receiver = PhoneImuReceiver(port=0)
    try:
        candidates = receiver._clock_candidates
        assert candidates.maxlen == 256
        for index in range(256):
            candidates.append(float(index))
        # Appending 255 to a full window drops the oldest entry (0), so the
        # prospective minimum is 1 rather than the stale minimum 0.
        assert receiver._prospective_clock_offset(255.0) == pytest.approx(1.0)
        assert len(candidates) == 256
        assert candidates[0] == pytest.approx(0.0)
        candidates.pop()
        assert receiver._prospective_clock_offset(0.5) == pytest.approx(0.0)
    finally:
        receiver.stop()

def test_imu_validation_scalar_fast_path_and_fallback_edges():
    receiver = PhoneImuReceiver(port=0)
    address = ("10.0.0.2", 1000)
    try:
        base = PhoneImuPacket(
            sequence=7,
            timestamp=10.0,
            quaternion=(0.1, 0.2, 0.3, 0.9),
            gyroscope=(0.1, -0.2, 0.3),
            acceleration=(0.0, 0.1, 9.8),
            accuracy=5,
            screen_rotation=3,
        )
        scalar = receiver._validate_imu_payload(base, address)
        generic = receiver._validate_imu_payload(
            PhoneImuPacket(
                sequence=7,
                timestamp=10.0,
                quaternion=[0.1, 0.2, 0.3, 0.9],
                gyroscope=np.array([0.1, -0.2, 0.3], dtype=np.float64),
                acceleration=[0.0, 0.1, 9.8],
                accuracy=5,
                screen_rotation=3,
            ),
            address,
        )
        assert scalar is not None and generic is not None
        assert scalar.accuracy == 1 and scalar.screen_rotation == 3
        assert scalar.quaternion.tobytes() == generic.quaternion.tobytes()
        assert scalar.gyroscope.tobytes() == generic.gyroscope.tobytes()
        assert scalar.acceleration.tobytes() == generic.acceleration.tobytes()
        # Integer sequences and malformed shapes/values still use validation.
        integer = receiver._validate_imu_payload(
            PhoneImuPacket(1, 1.0, (0, 0, 0, 1), (0, 0, 0), (0, 0, 0), 0),
            address,
        )
        assert integer is not None
        assert integer.quaternion.tolist() == [0.0, 0.0, 0.0, 1.0]
        for bad in (
            PhoneImuPacket(1, 1.0, (0, 0, float("nan"), 1), (0, 0, 0), (0, 0, 0), 0),
            PhoneImuPacket(1, 1.0, (0, 0, 0, 1), (0, float("inf"), 0), (0, 0, 0), 0),
            PhoneImuPacket(1, 1.0, (0, 0, 0, 1), (0, 0, 0), (0, 0, float("-inf")), 0),
            PhoneImuPacket(1, float("nan"), (0, 0, 0, 1), (0, 0, 0), (0, 0, 0), 0),
            PhoneImuPacket(1, 1.0, (0, 0, 0, 0), (0, 0, 0), (0, 0, 0), 0),
            PhoneImuPacket(1, 1.0, (0, 0, 0), (0, 0, 0), (0, 0, 0), 0),
        ):
            before = receiver._parse_errors
            assert receiver._validate_imu_payload(bad, address) is None
            assert receiver._parse_errors == before + 1

        # The near-threshold norm gate remains identical to NumPy's.
        for magnitude in (0.0, 5e-9, 9.999999e-9, 1e-8, 1.000001e-8, 2e-8):
            payload = PhoneImuPacket(
                1,
                1.0,
                (magnitude, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                0,
            )
            expected = bool(np.linalg.norm(np.asarray(payload.quaternion)) >= 1e-8)
            before = receiver._parse_errors
            validated = receiver._validate_imu_payload(payload, address)
            assert (validated is not None) is expected
            assert receiver._parse_errors == before + (0 if expected else 1)
            if validated is not None:
                expected_q = np.asarray(payload.quaternion) / np.linalg.norm(
                    np.asarray(payload.quaternion)
                )
                assert validated.quaternion.tobytes() == expected_q.tobytes()
    finally:
        receiver.stop()


def test_receiver_reorder_buffer_keeps_stable_order_for_equal_timestamps():
    receiver = PhoneImuReceiver(port=0)
    address = ("10.0.0.2", 1000)
    try:
        receiver._reorder_samples = 4
        assert receiver.handle_datagram(
            valid_imu(3, timestamp=10.06), address, now=1.06
        )
        assert receiver.handle_datagram(
            valid_imu(2, timestamp=10.05), address, now=1.05
        )
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=10.05), address, now=1.05
        )
        assert [sample.sequence for sample in receiver._pending] == [2, 1, 3]
    finally:
        receiver.stop()


def test_prospective_clock_offset_fast_path_matches_full_window_scan():
    receiver = PhoneImuReceiver(port=0)
    try:
        candidates = receiver._clock_candidates
        candidates.extend([5.0] + [float(index) for index in range(1, 256)])
        assert len(candidates) == 256
        receiver._clock_offset = 1.0
        # The oldest sample expires on append, but the cached minimum is in
        # the remaining window so no scan is needed.
        assert receiver._prospective_clock_offset(10.0) == pytest.approx(1.0)
        assert receiver._prospective_clock_offset(0.5) == pytest.approx(0.5)
        assert len(candidates) == 256
        assert candidates[0] == pytest.approx(5.0)

        # When the oldest entry is the cached minimum, it expires and the
        # slower scan must find the next smallest value in the window.
        candidates.clear()
        candidates.extend(float(index) for index in range(1, 257))
        receiver._clock_offset = 1.0
        assert receiver._prospective_clock_offset(300.0) == pytest.approx(2.0)
        assert len(candidates) == 256

        # The monotonic queue used by the live hot path must return the same
        # prospective minimum as the reference scan over many window sizes.
        receiver._reset_clock_window_locked(0.0)
        for index in range(600):
            candidate = float((index * 37) % 101)
            assert receiver._prospective_clock_offset_fast(
                candidate
            ) == receiver._prospective_clock_offset(candidate)
            receiver._append_clock_candidate_locked(candidate)
            assert receiver._clock_offset == min(candidates)
            assert len(candidates) == min(index + 2, 256)
    finally:
        receiver.stop()

def test_receive_loop_waits_for_pending_reorder_deadline(monkeypatch):
    import openvrcardboard.phone_link as phone_link_module

    receiver = PhoneImuReceiver(port=0)
    try:
        calls = []

        def stop_select(_read, _write, _error, timeout):
            calls.append(timeout)
            receiver._stop.set()
            return [], [], []

        monkeypatch.setattr(phone_link_module.select, "select", stop_select)
        receiver._receive_loop()
        assert calls == [pytest.approx(0.05)]

        calls.clear()
        now = time.monotonic()
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=now),
            ("10.0.0.2", 1000),
            now=now,
        )
        assert receiver._pending
        receiver._stop.clear()
        receiver._receive_loop()
        assert len(calls) == 1
        assert 0.0 <= calls[0] <= receiver._reorder_deadline_s + 1e-6
    finally:
        receiver.stop()


def test_receiver_tracks_loss_reordering_recovery_and_sends_feedback():
    from openvrcardboard.phone_link import FEEDBACK_FLAG_LOSS
    from openvrcardboard.protocol import unpack_net_feedback

    events = []
    warnings = []
    feedback = []
    receiver = PhoneImuReceiver(
        port=0,
        on_sample=events.append,
        on_warning=warnings.append,
        feedback_interval_s=0.5,
    )
    address = ("10.0.0.2", 2000)

    def send(sequence, now, phone_time):
        return receiver.handle_datagram(
            valid_imu(sequence, timestamp=phone_time),
            address,
            now=now,
            reply=feedback.append,
        )

    try:
        assert send(1, 1.0, 10.0)
        assert send(4, 1.2, 10.2)
        stats = receiver.stats(now=1.2)
        assert stats.lost_samples == 2
        assert stats.late_samples == 0
        assert stats.reorder_depth == 1
        assert "2 lost" in stats.warning
        assert warnings and "2 lost" in warnings[0]
        assert feedback
        packet = unpack_net_feedback(feedback[-1])
        assert packet.flags & FEEDBACK_FLAG_LOSS
        assert packet.dropped_total == 2
        assert packet.reorder_depth == 1
        assert packet.loss_ratio > 0.0
        assert receiver.stats(now=1.2).feedback_sent == 1

        # The missing samples arrive later inside the reorder window, so the
        # receiver recovers them instead of reporting them lost.
        assert send(2, 1.24, 10.01)
        assert send(3, 1.26, 10.02)
        stats = receiver.stats(now=1.26)
        assert stats.lost_samples == 0
        assert stats.reordered_samples == 2
        assert stats.reorder_depth == 3
        assert stats.max_reorder_depth == 3
        assert "reordered" in stats.warning
        receiver.flush(2.0)
        assert [sample.sequence for sample in events] == [1, 2, 3, 4]
    finally:
        receiver.stop()


def test_receiver_records_late_and_duplicate_packets_and_flags_feedback():
    from openvrcardboard.phone_link import FEEDBACK_FLAG_DUPLICATE, FEEDBACK_FLAG_LATE
    from openvrcardboard.protocol import unpack_net_feedback

    events = []
    feedback = []
    warnings = []
    receiver = PhoneImuReceiver(
        port=0,
        on_sample=events.append,
        on_warning=warnings.append,
        feedback_interval_s=0.5,
    )
    address = ("10.0.0.2", 3000)

    def send(sequence, now, phone_time):
        return receiver.handle_datagram(
            valid_imu(sequence, timestamp=phone_time),
            address,
            now=now,
            reply=feedback.append,
        )

    try:
        assert send(10, 1.0, 10.0)
        receiver.flush(2.0)
        assert [sample.sequence for sample in events] == [10]

        # Exact duplicate sequence and timestamp.
        assert not send(10, 1.01, 10.0)
        # Sequence older than the reorder recovery window.
        assert not send(1, 1.03, 10.02)
        # Newer sequence but timestamp already behind the emit watermark.
        assert not send(11, 1.04, 10.0)
        stats = receiver.stats(now=1.04)
        assert stats.duplicate_samples == 1
        assert stats.late_samples == 2
        assert stats.lost_samples == 0
        assert stats.dropped_samples == 3
        assert "duplicate" in stats.warning
        assert "late dropped" in stats.warning
        assert warnings

        # The stream continues and the next feedback carries the flags.
        assert send(11, 1.2, 10.04)
        assert feedback
        packet = unpack_net_feedback(feedback[-1])
        assert packet.flags & FEEDBACK_FLAG_LATE
        assert packet.flags & FEEDBACK_FLAG_DUPLICATE
        receiver.flush(2.0)
        assert receiver.latest().sequence == 11
    finally:
        receiver.stop()


def test_receiver_estimates_jitter_and_reports_it():
    from openvrcardboard.phone_link import FEEDBACK_FLAG_JITTER
    from openvrcardboard.protocol import unpack_net_feedback

    feedback = []
    warnings = []
    receiver = PhoneImuReceiver(
        port=0,
        on_warning=warnings.append,
        feedback_interval_s=0.5,
    )
    address = ("10.0.0.2", 4000)
    try:
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=10.0), address, now=1.0, reply=feedback.append
        )
        # The second packet arrives 50 ms later than its sensor cadence.
        assert receiver.handle_datagram(
            valid_imu(2, timestamp=10.05), address, now=1.10, reply=feedback.append
        )
        stats = receiver.stats(now=1.10)
        assert stats.jitter_ms == pytest.approx(50.0)
        assert "jitter" in stats.warning
        assert warnings and "jitter" in warnings[-1]
        assert feedback
        packet = unpack_net_feedback(feedback[-1])
        assert packet.flags & FEEDBACK_FLAG_JITTER
        assert packet.jitter_ms == pytest.approx(50.0)
    finally:
        receiver.stop()


def test_receiver_bounds_reorder_adaptation_and_decays_after_clean_window():
    events = []
    receiver = PhoneImuReceiver(port=0, on_sample=events.append)
    address = ("10.0.0.2", 5000)
    try:
        assert receiver.handle_datagram(
            valid_imu(10, timestamp=10.0), address, now=1.0
        )
        # Sequence 6 overtakes 10: the distance would ask for depth 5, clamped
        # to the maximum of 4 samples.
        assert receiver.handle_datagram(
            valid_imu(6, timestamp=9.99), address, now=1.02
        )
        stats = receiver.stats(now=1.02)
        assert stats.reorder_depth == 4
        assert stats.max_reorder_depth == 4
        assert receiver._reorder_deadline_s == pytest.approx(0.05)
        assert receiver._pending_deadline() == pytest.approx(1.02 + 0.05)

        # Samples remain buffered inside the adapted deadline and flush after.
        receiver.flush(1.06)
        assert events == []
        receiver.flush(1.08)
        assert [sample.sequence for sample in events] == [6, 10]

        # Five seconds without reordering decays one step at a time.
        for step, now in enumerate((6.2, 11.3, 16.4), start=1):
            sequence = 10 + step
            assert receiver.handle_datagram(
                valid_imu(sequence, timestamp=now + 9.0),
                address,
                now=now,
            )
            assert receiver.stats(now=now).reorder_depth == 4 - step
        assert receiver.stats(now=16.4).max_reorder_depth == 4
        assert receiver._reorder_deadline_s == pytest.approx(0.02)
    finally:
        receiver.stop()


def test_receiver_rate_limits_updates_and_clears_network_warnings():
    warnings = []
    receiver = PhoneImuReceiver(
        port=0,
        on_warning=warnings.append,
        feedback_interval_s=0.5,
    )
    address = ("10.0.0.2", 6000)
    try:
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=10.0), address, now=1.0
        )
        assert receiver.handle_datagram(
            valid_imu(3, timestamp=10.1), address, now=1.1
        )
        assert len(warnings) == 1
        assert "1 lost" in warnings[0]

        assert receiver.handle_datagram(
            valid_imu(4, timestamp=10.2), address, now=1.2
        )
        assert receiver.handle_datagram(
            valid_imu(6, timestamp=10.3), address, now=1.3
        )
        # The callback is rate limited but the stored status still updates.
        assert len(warnings) == 1
        assert "2 lost" in receiver.stats(now=1.3).warning

        assert receiver.handle_datagram(
            valid_imu(7, timestamp=10.4), address, now=1.4
        )
        assert receiver.handle_datagram(
            valid_imu(9, timestamp=11.2), address, now=2.2
        )
        assert len(warnings) == 2
        assert "3 lost" in warnings[1]

        # A clean packet after the clear timeout clears the warning.
        assert receiver.handle_datagram(
            valid_imu(10, timestamp=13.5), address, now=4.5
        )
        assert receiver.stats(now=4.5).warning == ""
        assert len(warnings) == 2
    finally:
        receiver.stop()


def test_receiver_sends_clean_and_loss_feedback_over_udp_when_running():
    from openvrcardboard.phone_link import FEEDBACK_FLAG_LOSS
    from openvrcardboard.protocol import unpack_net_feedback

    receiver = PhoneImuReceiver(port=0, feedback_interval_s=0.1)
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    client.settimeout(2.0)
    address = client.getsockname()
    try:
        receiver.start()
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=10.0), address, now=1.0
        )
        # The first packet establishes the stream window; feedback begins on
        # the next interval or immediately for meaningful loss.
        assert receiver.handle_datagram(
            valid_imu(4, timestamp=10.2), address, now=1.2
        )
        first, _ = client.recvfrom(4096)
        loss = unpack_net_feedback(first)
        assert loss.flags & FEEDBACK_FLAG_LOSS
        assert loss.dropped_total == 2
        assert loss.loss_ratio > 0.0
        assert loss.reorder_depth == 1

        assert receiver.handle_datagram(
            valid_imu(5, timestamp=10.4), address, now=1.4
        )
        second, _ = client.recvfrom(4096)
        clean = unpack_net_feedback(second)
        assert clean.flags == 0
        assert clean.reorder_depth == 1
        assert clean.loss_ratio == pytest.approx(0.0)
        assert receiver.stats(now=1.4).feedback_sent == 2
    finally:
        client.close()
        receiver.stop()


def test_receiver_keeps_tcp_clean_streams_free_of_feedback_frames():
    events = []
    replies = []
    receiver = PhoneImuReceiver(port=0, on_sample=events.append)
    address = ("10.0.0.2", 7000)
    try:
        assert receiver.handle_datagram(
            valid_imu(1, timestamp=10.0),
            address,
            now=1.0,
            reply=replies.append,
        )
        assert receiver.handle_datagram(
            valid_imu(2, timestamp=10.01),
            address,
            now=1.01,
            reply=replies.append,
        )
        assert replies == []
        receiver.flush(2.0)
        assert [sample.sequence for sample in events] == [1, 2]
    finally:
        receiver.stop()
