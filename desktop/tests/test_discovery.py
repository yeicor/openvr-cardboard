"""Discovery responder and pairing handshake tests."""

import json
import socket
import struct
import threading
import time

import pytest

from openvrcardboard.config import PhoneConfig
from openvrcardboard.discovery import PairRequest, PhoneDiscoveryServer, _LineReader
from openvrcardboard.pairing import (
    PairingStore,
    TokenRegistry,
    auth_proof,
    confirm_proof,
    pairing_key,
    unseal_token,
)
from openvrcardboard.protocol import auth_tag


def _send_json(connection: socket.socket, payload: dict) -> None:
    connection.sendall((json.dumps(payload) + "\n").encode("utf-8"))


def _read_json(connection: socket.socket) -> dict:
    data = bytearray()
    while len(data) < 64 * 1024:
        chunk = connection.recv(1)
        if not chunk:
            break
        if chunk == b"\n":
            break
        data.extend(chunk)
    return json.loads(data.decode("utf-8"))


def _connect(port: int) -> socket.socket:
    connection = socket.create_connection(("127.0.0.1", port), timeout=3.0)
    connection.settimeout(3.0)
    return connection


def _config(**kwargs) -> PhoneConfig:
    values = dict(
        discovery_enabled=True,
        discovery_port=0,
        imu_port=39101,
        video_port=8765,
        camera_enabled=True,
        camera_port=8766,
    )
    values.update(kwargs)
    return PhoneConfig(**values)


def test_udp_discovery_replies_with_desktop_identity(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    store.desktop_name = "Studio PC"
    config = _config()
    server = PhoneDiscoveryServer(config, store)
    server.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.settimeout(2.0)
    try:
        port = server.udp_port
        assert port > 0
        probe = json.dumps(
            {
                "type": "ovrc_discover",
                "protocol": 2,
                "phone_id": "phone-a",
            }
        ).encode("utf-8")
        client.sendto(probe, ("127.0.0.1", port))
        data, _address = client.recvfrom(4096)
        reply = json.loads(data.decode("utf-8"))
        assert reply["type"] == "desktop_info"
        assert reply["protocol"] == 2
        assert reply["desktop_id"] == store.desktop_id
        assert reply["desktop_name"] == "Studio PC"
        assert reply["control_port"] == server.control_port
        assert reply["imu_port"] == 39101
        assert reply["video_port"] == 8765
        assert reply["camera_port"] == 8766
        assert reply["paired"] is False

        # Wrong protocol and unrelated packets are ignored.
        client.sendto(
            json.dumps(
                {"type": "ovrc_discover", "protocol": 1, "phone_id": "phone-a"}
            ).encode("utf-8"),
            ("127.0.0.1", port),
        )
        client.settimeout(0.3)
        with pytest.raises(socket.timeout):
            client.recvfrom(4096)
    finally:
        client.close()
        server.stop()


def test_udp_loop_waits_for_readability_without_busy_polling(monkeypatch):
    from types import SimpleNamespace

    import openvrcardboard.discovery as discovery_module

    server = PhoneDiscoveryServer(_config(), PairingStore(None))

    class IdleSocket:
        def recvfrom(self, _size):
            raise AssertionError("recvfrom called while socket is idle")

    server._udp_socket = IdleSocket()
    timeouts = []

    def fake_select(_readable, _writable, _exceptional, timeout):
        timeouts.append(timeout)
        if len(timeouts) >= 2:
            server._stop.set()
        return ([], [], [])

    monkeypatch.setattr(
        discovery_module, "select", SimpleNamespace(select=fake_select)
    )
    server._udp_loop()
    assert len(timeouts) == 2
    assert all(timeout is not None and timeout >= 0.1 for timeout in timeouts)


def test_udp_loop_recovers_from_connection_reset(monkeypatch):
    from types import SimpleNamespace

    import openvrcardboard.discovery as discovery_module

    store = PairingStore(None)
    server = PhoneDiscoveryServer(_config(), store)
    probe = json.dumps(
        {"type": "ovrc_discover", "protocol": 2, "phone_id": "phone-a"}
    ).encode("utf-8")
    sent = []

    class ResettingSocket:
        calls = 0

        def recvfrom(self, _size):
            self.calls += 1
            if self.calls == 1:
                raise ConnectionResetError("simulated ICMP port unreachable")
            return probe, ("127.0.0.1", 45678)

        def sendto(self, data, address):
            sent.append((data, address))

    sock = ResettingSocket()
    server._udp_socket = sock
    select_calls = 0

    def fake_select(_readable, _writable, _exceptional, timeout):
        nonlocal select_calls
        select_calls += 1
        if select_calls <= 2:
            return ([sock], [], [])
        server._stop.set()
        return ([], [], [])

    monkeypatch.setattr(
        discovery_module, "select", SimpleNamespace(select=fake_select)
    )
    server._udp_loop()
    assert sock.calls == 2
    assert len(sent) == 1
    reply = json.loads(sent[0][0].decode("utf-8"))
    assert reply["type"] == "desktop_info"
    assert reply["desktop_id"] == store.desktop_id


def test_udp_discovery_uses_separate_port_when_configured_port_is_ephemeral(
    tmp_path, monkeypatch
):
    blocker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    blocker.bind(("127.0.0.1", 0))
    blocked_port = blocker.getsockname()[1]
    real_socket = socket.socket

    class FakeSocket:
        """Report the blocked TCP port while delegating real socket I/O."""

        def __init__(self, family=socket.AF_INET, kind=socket.SOCK_STREAM, proto=0):
            self._socket = real_socket(family, kind, proto)
            self._tcp = kind == socket.SOCK_STREAM

        def getsockname(self):
            if self._tcp:
                host, _port = self._socket.getsockname()
                return (host, blocked_port)
            return self._socket.getsockname()

        def __getattr__(self, name):
            return getattr(self._socket, name)

    monkeypatch.setattr(socket, "socket", FakeSocket)
    server = PhoneDiscoveryServer(_config(), PairingStore(tmp_path / "peers.json"))
    try:
        server.start()
        assert server.control_port == blocked_port
        assert server.udp_port > 0
        assert server.udp_port != blocked_port
    finally:
        server.stop()
        blocker.close()


def test_tcp_discover_and_auth_pairing_flow(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    store.desktop_name = "Desk"
    registry = TokenRegistry()
    events = []
    requests = []
    approved = threading.Event()

    def on_pair(request: PairRequest) -> bool:
        requests.append(request)
        approved.set()
        return True

    config = _config()
    server = PhoneDiscoveryServer(
        config,
        store,
        token_registry=registry,
        on_pair_request=on_pair,
        on_event=lambda message, detail: events.append((message, detail)),
    )
    server.start()
    try:
        port = server.control_port

        # TCP discovery works on loopback (the ADB reverse path).
        with _connect(port) as connection:
            _send_json(
                connection,
                {"type": "discover", "phone_id": "phone-a"},
            )
            info = _read_json(connection)
            assert info["type"] == "desktop_info"
            assert info["desktop_id"] == store.desktop_id
            assert info["paired"] is False

        # An unknown phone is asked to pair.
        with _connect(port) as connection:
            nonce = "11" * 16
            _send_json(
                connection,
                {
                    "type": "auth",
                    "phone_id": "phone-a",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "proof": auth_proof("wrong-token", "phone-a", store.desktop_id, nonce),
                },
            )
            reply = _read_json(connection)
            assert reply["type"] == "pair_required"
            assert reply["desktop_id"] == store.desktop_id
            assert reply["desktop_name"] == "Desk"

        # Pairing request is forwarded to the UI handler and the encrypted
        # token can only be opened with the displayed code.
        code = "654321"
        nonce = "22" * 16
        with _connect(port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-a",
                    "phone_name": "My Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "code": code,
                },
            )
            response = _read_json(connection)
            assert response["type"] == "pair_response"
            assert response["protocol"] == 2
            assert response["desktop_id"] == store.desktop_id
            assert response["desktop_name"] == "Desk"
            assert approved.wait(1.0)
            assert requests[-1].phone_name == "My Phone"
            assert requests[-1].code == code
            assert requests[-1].address.startswith("127.0.0.1:")

            nonce2 = response["nonce"]
            token = unseal_token(
                response["token"],
                response["proof"],
                code,
                nonce,
                nonce2,
                "phone-a",
                store.desktop_id,
            )
            assert token
            assert unseal_token(
                response["token"],
                response["proof"],
                "000000",
                nonce,
                nonce2,
                "phone-a",
                store.desktop_id,
            ) is None
            confirm = confirm_proof(
                pairing_key(code, nonce),
                "phone-a",
                store.desktop_id,
                nonce,
                nonce2,
            )
            _send_json(
                connection,
                {"type": "pair_confirm", "proof": confirm},
            )
            ok = _read_json(connection)
            assert ok["type"] == "pair_ok"
            assert ok["paired"] is True

        assert store.is_paired("phone-a")
        assert store.peer("phone-a")["token"] == token
        assert registry.verify_token(token)
        assert registry.verify_auth_tag(auth_tag(token))
        assert any(detail.get("event") == "paired" for _, detail in events)

        # The paired phone authenticates without pairing again.
        with _connect(port) as connection:
            nonce = "33" * 16
            _send_json(
                connection,
                {
                    "type": "auth",
                    "phone_id": "phone-a",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "proof": auth_proof(token, "phone-a", store.desktop_id, nonce),
                },
            )
            reply = _read_json(connection)
            assert reply["type"] == "auth_ok"
            assert reply["paired"] is True

        # A bad proof for a paired phone is still rejected.
        with _connect(port) as connection:
            _send_json(
                connection,
                {
                    "type": "auth",
                    "phone_id": "phone-a",
                    "desktop_id": store.desktop_id,
                    "nonce": "44" * 16,
                    "proof": "00" * 32,
                },
            )
            reply = _read_json(connection)
            assert reply["type"] == "pair_required"

        # Discovery now reports the phone as paired.
        with _connect(port) as connection:
            _send_json(
                connection,
                {"type": "discover", "phone_id": "phone-a"},
            )
            info = _read_json(connection)
            assert info["paired"] is True
    finally:
        server.stop()


def test_pairing_reuses_derived_key_for_confirmation(tmp_path, monkeypatch):
    import openvrcardboard.pairing as pairing_module

    original = pairing_module.hashlib.pbkdf2_hmac
    derivations = []

    def counting_pbkdf2(*args, **kwargs):
        derivations.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        pairing_module.hashlib, "pbkdf2_hmac", counting_pbkdf2
    )
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(
        _config(), store, on_pair_request=lambda request: True
    )
    server.start()
    try:
        code = "123456"
        nonce = "a1" * 16
        with _connect(server.control_port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-key",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "code": code,
                },
            )
            response = _read_json(connection)
            assert response["type"] == "pair_response"
            confirm = confirm_proof(
                pairing_key(code, nonce),
                "phone-key",
                store.desktop_id,
                nonce,
                response["nonce"],
            )
            before_confirm = len(derivations)
            _send_json(connection, {"type": "pair_confirm", "proof": confirm})
            assert _read_json(connection)["type"] == "pair_ok"
            assert len(derivations) == before_confirm
        assert store.is_paired("phone-key")
    finally:
        server.stop()


def test_pairing_refreshes_token_registry_from_store(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    store.add_peer("phone-old", "Old Phone", "old-token")
    registry = TokenRegistry(["stale-token"])
    server = PhoneDiscoveryServer(
        _config(),
        store,
        token_registry=registry,
        on_pair_request=lambda request: True,
    )
    server.start()
    try:
        for index, phone_id in enumerate(("phone-new", "phone-replaced")):
            nonce = f"{80 + index:02d}" * 16
            code = "123456"
            with _connect(server.control_port) as connection:
                _send_json(
                    connection,
                    {
                        "type": "pair_request",
                        "protocol": 2,
                        "phone_id": phone_id,
                        "phone_name": "Phone",
                        "desktop_id": store.desktop_id,
                        "nonce": nonce,
                        "code": code,
                    },
                )
                response = _read_json(connection)
                assert response["type"] == "pair_response"
                nonce2 = response["nonce"]
                confirm = confirm_proof(
                    pairing_key(code, nonce),
                    phone_id,
                    store.desktop_id,
                    nonce,
                    nonce2,
                )
                _send_json(
                    connection,
                    {"type": "pair_confirm", "proof": confirm},
                )
                assert _read_json(connection)["type"] == "pair_ok"
            assert set(registry.tokens()) == set(store.all_tokens())
            assert not registry.verify_token("stale-token")
        old_token = store.peer("phone-new")["token"]
        # Re-pairing an existing phone replaces its token in the store, so
        # the previous token must stop being accepted by the live registry.
        nonce = "90" * 16
        with _connect(server.control_port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-new",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "code": "123456",
                },
            )
            response = _read_json(connection)
            confirm = confirm_proof(
                pairing_key("123456", nonce),
                "phone-new",
                store.desktop_id,
                nonce,
                response["nonce"],
            )
            _send_json(connection, {"type": "pair_confirm", "proof": confirm})
            assert _read_json(connection)["type"] == "pair_ok"
        new_token = store.peer("phone-new")["token"]
        assert new_token != old_token
        assert set(registry.tokens()) == set(store.all_tokens())
        assert registry.verify_token(new_token)
        assert not registry.verify_token(old_token)
    finally:
        server.stop()


def test_pairing_request_can_be_denied_or_invalid(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    seen = []

    def deny(request: PairRequest) -> bool:
        seen.append(request)
        return False

    registry = TokenRegistry()
    server = PhoneDiscoveryServer(
        _config(),
        store,
        token_registry=registry,
        on_pair_request=deny,
    )
    server.start()
    try:
        port = server.control_port
        code = "123456"
        nonce = "55" * 16
        with _connect(port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-a",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "code": code,
                },
            )
            reply = _read_json(connection)
        assert reply["type"] == "pair_denied"
        assert len(seen) == 1
        assert not store.is_paired("phone-a")
        assert not registry.required

        with _connect(port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-a",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "code": "12ab56",
                },
            )
            reply = _read_json(connection)
        assert reply["type"] == "error"
        assert len(seen) == 1

        with _connect(port) as connection:
            _send_json(connection, {"type": "unknown"})
            reply = _read_json(connection)
        assert reply["type"] == "error"
    finally:
        server.stop()


def test_pairing_is_denied_when_confirmation_proof_fails(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(
        _config(), store, token_registry=TokenRegistry(), on_pair_request=lambda r: True
    )
    server.start()
    try:
        port = server.control_port
        nonce = "66" * 16
        with _connect(port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-a",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": nonce,
                    "code": "123456",
                },
            )
            assert _read_json(connection)["type"] == "pair_response"
            _send_json(connection, {"type": "pair_confirm", "proof": "00" * 32})
            reply = _read_json(connection)
        assert reply["type"] == "pair_denied"
        assert not store.is_paired("phone-a")
    finally:
        server.stop()


def test_pairing_without_ui_handler_is_declined(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    server.start()
    try:
        with _connect(server.control_port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-a",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": "77" * 16,
                    "code": "123456",
                },
            )
            reply = _read_json(connection)
        assert reply["type"] == "pair_denied"
        assert not store.is_paired("phone-a")
    finally:
        server.stop()


def test_discovery_server_restarts_on_same_port(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    server.start()
    try:
        port = server.control_port
        assert port > 0
        server.stop()
        assert not server.running
        with pytest.raises(OSError):
            _connect(port).close()
        server.start()
        assert server.running
        with _connect(server.control_port) as connection:
            _send_json(connection, {"type": "discover"})
            assert _read_json(connection)["type"] == "desktop_info"
    finally:
        server.stop()


def test_line_reader_buffers_chunked_and_pipelined_lines():
    left, right = socket.socketpair()
    try:
        reader = _LineReader(left)
        right.sendall(b'{"type":"disc')
        time.sleep(0.02)
        right.sendall(b'over"}\n{"type":"auth"}\n')
        assert reader.read_line(1.0) == {"type": "discover"}
        assert reader.read_line(1.0) == {"type": "auth"}
        left.settimeout(0.1)
        right.sendall(b"x" * 100)
        assert reader.read_line(0.05, max_bytes=32) is None
    finally:
        left.close()
        right.close()


def test_line_reader_accepts_exact_limit_and_rejects_overlong():
    left, right = socket.socketpair()
    try:
        reader = _LineReader(left)
        base = json.dumps({"type": "discover"}).encode("utf-8")
        limit = 64
        padded = base + b" " * (limit - len(base))
        assert len(padded) == limit
        # Send the payload and newline separately so the reader must handle
        # reaching the byte limit before the newline arrives.
        right.sendall(padded)
        right.sendall(b"\n")
        assert reader.read_line(1.0, max_bytes=limit) == {"type": "discover"}
        right.sendall(padded + b" \n")
        assert reader.read_line(0.2, max_bytes=limit) is None
        right.sendall(b"\n")
        assert reader.read_line(0.2, max_bytes=0) is None
    finally:
        left.close()
        right.close()


def test_tcp_discovery_accepts_fragmented_request(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    server.start()
    try:
        with _connect(server.control_port) as connection:
            payload = json.dumps(
                {"type": "discover", "phone_id": "phone-chunks"}
            ).encode("utf-8") + b"\n"
            for start in range(0, len(payload), 5):
                connection.sendall(payload[start : start + 5])
                time.sleep(0.01)
            reply = _read_json(connection)
        assert reply["type"] == "desktop_info"
        assert reply["desktop_id"] == store.desktop_id
    finally:
        server.stop()


def test_discovery_rejects_overlong_request_line(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    server.start()
    try:
        with _connect(server.control_port) as connection:
            connection.sendall(b"{" + b"x" * (20 * 1024))
            connection.settimeout(1.0)
            try:
                data = connection.recv(1)
            except ConnectionResetError:
                data = b""
            assert data == b""
    finally:
        server.stop()


def test_discovery_client_cap_closes_extra_connections(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store, max_clients=1)
    server.start()
    try:
        with _connect(server.control_port) as first:
            first.sendall(b'{"type":')
            time.sleep(0.1)
            with _connect(server.control_port) as second:
                second.settimeout(1.0)
                assert second.recv(1) == b""
            # The original client keeps working after the rejected extra one.
            first.sendall(b'"discover"}\n')
            assert _read_json(first)["type"] == "desktop_info"
    finally:
        server.stop()


def test_tcp_connection_accepted_during_stop_is_closed_without_handler(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)

    class AcceptedConnection:
        def __init__(self):
            self.closed = False
            self.timeout_calls = 0

        def settimeout(self, _timeout):
            self.timeout_calls += 1
            raise OSError("closed")

        def close(self):
            self.closed = True

    connection = AcceptedConnection()

    class StopDuringAcceptSocket:
        def accept(self):
            # stop() wins the race just after accept() returns a connection.
            server._stop.set()
            server._running = False
            return connection, ("127.0.0.1", 54321)

        def close(self):
            pass

    server._running = True
    server._tcp_socket = StopDuringAcceptSocket()
    server._tcp_loop()
    assert connection.closed
    assert connection.timeout_calls == 0
    assert server._clients == set()
    assert server._client_threads == []


def test_tcp_client_thread_is_started_before_stop_can_join_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    loop_entered = threading.Event()
    release_start = threading.Event()
    real_thread = threading.Thread

    class FakeConnection:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    connection = FakeConnection()

    class OnceAcceptSocket:
        def __init__(self):
            self.calls = 0

        def accept(self):
            self.calls += 1
            if self.calls == 1:
                return connection, ("127.0.0.1", 5555)
            raise OSError("closed")

        def close(self):
            pass

    delayed = []

    class DelayedThread:
        def __init__(self, target=None, args=(), name=None, daemon=None):
            self.target = target
            self.args = args
            self.started = False
            self.joins = []
            delayed.append(self)

        def start(self):
            loop_entered.set()
            assert release_start.wait(2.0)
            self.started = True

        def is_alive(self):
            return self.started

        def join(self, timeout=None):
            if not self.started:
                raise RuntimeError("cannot join thread before it is started")
            self.joins.append(timeout)

    monkeypatch.setattr(
        "openvrcardboard.discovery.threading",
        SimpleNamespace(
            Thread=DelayedThread,
            Event=threading.Event,
            Lock=threading.Lock,
            RLock=threading.RLock,
            current_thread=threading.current_thread,
        ),
    )
    server._running = True
    server._tcp_socket = OnceAcceptSocket()
    loop_thread = real_thread(target=server._tcp_loop, daemon=True)
    loop_thread.start()
    assert loop_entered.wait(2.0)

    errors = []
    stopper = real_thread(
        target=lambda: _capture_error(server.stop, errors), daemon=True
    )
    stopper.start()
    # stop() must wait for the handler thread to be started rather than
    # snapshotting and joining an unstarted thread.
    time.sleep(0.05)
    assert stopper.is_alive()
    release_start.set()
    loop_thread.join(2.0)
    stopper.join(2.0)
    assert not stopper.is_alive()
    assert errors == []
    assert len(delayed) == 1
    assert delayed[0].started
    assert delayed[0].joins == [1.0]
    assert connection.closed
    assert server._clients == set()
    assert server._client_threads == []


def test_discovery_accept_loop_survives_client_thread_start_failure(
    tmp_path, monkeypatch
):
    import openvrcardboard.discovery as discovery_module

    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    first = None
    try:
        server.start()
        real_thread = threading.Thread
        failed = threading.Event()

        class FailingThread:
            def __init__(self, *args, **kwargs):
                self._thread = real_thread(*args, **kwargs)

            def start(self):
                failed.set()
                raise RuntimeError("cannot start client")

        monkeypatch.setattr(discovery_module.threading, "Thread", FailingThread)
        first = _connect(server.control_port)
        assert failed.wait(2.0)
        deadline = time.monotonic() + 2.0
        while (server._clients or server._client_threads) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not server._clients
        assert not server._client_threads
        first.settimeout(2.0)
        try:
            closed = first.recv(1) == b""
        except (ConnectionResetError, BrokenPipeError):
            closed = True
        assert closed

        monkeypatch.setattr(discovery_module.threading, "Thread", real_thread)
        with _connect(server.control_port) as replacement:
            _send_json(
                replacement,
                {"type": "discover", "phone_id": "phone-after-failure"},
            )
            reply = _read_json(replacement)
            assert reply["type"] == "desktop_info"
            assert reply["desktop_id"] == store.desktop_id
    finally:
        if first is not None:
            first.close()
        server.stop()


def _capture_error(callback, errors):
    try:
        callback()
    except BaseException as exc:
        errors.append(exc)


def test_auth_attempts_are_rate_limited_per_source(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    server.start()
    try:
        payload = {
            "type": "auth",
            "phone_id": "phone-a",
            "desktop_id": store.desktop_id,
            "nonce": "11" * 16,
            "proof": "00" * 32,
        }
        replies = []
        for _ in range(10):
            with _connect(server.control_port) as connection:
                _send_json(connection, payload)
                replies.append(_read_json(connection))
        assert all(reply["type"] == "pair_required" for reply in replies[:8])
        assert replies[8]["type"] == "error"
        assert "too many authentication" in replies[8]["message"]
    finally:
        server.stop()


def test_discovery_start_failure_releases_sockets_and_joins_started_thread(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    store = PairingStore(tmp_path / "peers.json")
    server = PhoneDiscoveryServer(_config(), store)
    created = []

    class FakeThread:
        def __init__(self, target=None, name=None, daemon=None):
            self.target = target
            self.name = name
            self.started = False
            self.joins = []
            created.append(self)

        def start(self):
            if self.name and self.name.endswith("-tcp"):
                raise RuntimeError("cannot start TCP thread")
            self.started = True

        def is_alive(self):
            return self.started and not self.joins

        def join(self, timeout=None):
            assert self.started
            self.joins.append(timeout)

    monkeypatch.setattr(
        "openvrcardboard.discovery.threading",
        SimpleNamespace(
            Thread=FakeThread,
            current_thread=threading.current_thread,
        ),
    )
    with pytest.raises(RuntimeError, match="cannot start TCP thread"):
        server.start()
    assert not server.running
    assert server._stop.is_set()
    assert server._udp_socket is None
    assert server._tcp_socket is None
    assert server._udp_thread is None
    assert server._tcp_thread is None
    assert len(created) == 2
    assert created[0].started and created[0].joins == [1.0]
    assert not created[1].started and created[1].joins == []

    port = server._tcp_port
    assert port > 0
    for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
        probe = socket.socket(socket.AF_INET, kind)
        try:
            probe.bind(("127.0.0.1", port))
        finally:
            probe.close()


def test_pairing_rejects_non_ascii_proofs_without_dropping_the_connection(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    store.add_peer("phone-a", "Phone", "paired-token")
    server = PhoneDiscoveryServer(
        _config(),
        store,
        token_registry=TokenRegistry(),
        on_pair_request=lambda request: True,
    )
    server.start()
    try:
        with _connect(server.control_port) as connection:
            _send_json(
                connection,
                {
                    "type": "auth",
                    "phone_id": "phone-a",
                    "desktop_id": store.desktop_id,
                    "nonce": "12" * 16,
                    "proof": "\u00e9" * 64,
                },
            )
            reply = _read_json(connection)
        assert reply["type"] == "pair_required"

        with _connect(server.control_port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-b",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": "34" * 16,
                    "code": "123456",
                },
            )
            assert _read_json(connection)["type"] == "pair_response"
            _send_json(connection, {"type": "pair_confirm", "proof": "\u00e9" * 64})
            reply = _read_json(connection)
        assert reply["type"] == "pair_denied"
        assert not store.is_paired("phone-b")
    finally:
        server.stop()


def test_pairing_rejects_non_ascii_digits(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    requests = []
    server = PhoneDiscoveryServer(
        _config(),
        store,
        on_pair_request=lambda request: requests.append(request) or True,
    )
    server.start()
    try:
        with _connect(server.control_port) as connection:
            _send_json(
                connection,
                {
                    "type": "pair_request",
                    "protocol": 2,
                    "phone_id": "phone-a",
                    "phone_name": "Phone",
                    "desktop_id": store.desktop_id,
                    "nonce": "12" * 16,
                    "code": "\u0661\u0662\u0663\u0664\u0665\u0666",
                },
            )
            reply = _read_json(connection)
        assert reply["type"] == "error"
        assert "invalid pairing request" in reply["message"]
        assert requests == []
        assert not store.is_paired("phone-a")
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# mDNS / DNS-SD responder
# ---------------------------------------------------------------------------


def _dns_query(name: str, qtype: int, query_id: int = 0x1234) -> bytes:
    from openvrcardboard.discovery import _dns_encode_name

    return (
        struct.pack(">HHHHHH", query_id, 0, 1, 0, 0, 0)
        + _dns_encode_name(name)
        + struct.pack(">HH", qtype, 1)
    )


def _parse_dns_response(data: bytes) -> dict:
    from openvrcardboard.discovery import _dns_decode_name

    query_id, flags, qdcount, ancount, _ns, _ar = struct.unpack_from(
        ">HHHHHH", data, 0
    )
    offset = 12
    questions = []
    for _ in range(qdcount):
        name, offset = _dns_decode_name(data, offset)
        qtype, qclass = struct.unpack_from(">HH", data, offset)
        offset += 4
        questions.append((name, qtype, qclass))
    records = []
    for _ in range(ancount):
        name, offset = _dns_decode_name(data, offset)
        rtype, rclass, ttl, rdlength = struct.unpack_from(">HHIH", data, offset)
        offset += 10
        rdata_offset = offset
        rdata = data[offset : offset + rdlength]
        offset += rdlength
        value: object = rdata
        if rtype in (12, 16, 33):
            if rtype == 12:
                value = _dns_decode_name(data, rdata_offset)[0]
            elif rtype == 33:
                priority, weight, port = struct.unpack_from(">HHH", data, rdata_offset)
                target = _dns_decode_name(data, rdata_offset + 6)[0]
                value = (priority, weight, port, target)
            else:
                entries = {}
                cursor = 0
                while cursor < len(rdata):
                    length = rdata[cursor]
                    cursor += 1
                    item = rdata[cursor : cursor + length].decode("utf-8")
                    cursor += length
                    key, _, text = item.partition("=")
                    entries[key] = text
                value = entries
        elif rtype == 1:
            value = socket.inet_ntoa(rdata)
        records.append((name.rstrip("."), rtype, rclass, ttl, value))
    return {
        "id": query_id,
        "flags": flags,
        "questions": questions,
        "answers": records,
    }


def test_dns_name_codec_round_trips_and_follows_compression_pointers():
    from openvrcardboard.discovery import _dns_decode_name, _dns_encode_name

    encoded = _dns_encode_name("_openvrcardboard._tcp.local.")
    name, end = _dns_decode_name(encoded, 0)
    assert name == "_openvrcardboard._tcp.local"
    assert end == len(encoded)
    assert encoded == b"\x10_openvrcardboard\x04_tcp\x05local\x00"

    # A pointer in a suffix must resolve relative to the start of the message.
    message = encoded + b"\x03abc\xc0\x00"
    compressed_name, _ = _dns_decode_name(message, len(encoded))
    assert compressed_name == "abc._openvrcardboard._tcp.local"

    with pytest.raises(ValueError, match="loop"):
        _dns_decode_name(b"\xc0\x00", 0)
    with pytest.raises(ValueError, match="truncated"):
        _dns_decode_name(b"\xc0", 0)


def test_mdns_responder_answers_ptr_srv_txt_and_a_queries():
    from openvrcardboard.discovery import (
        DNS_TYPE_A,
        DNS_TYPE_PTR,
        DNS_TYPE_SRV,
        DNS_TYPE_TXT,
        MdnsResponder,
    )

    info = {
        "desktop_id": "abcdef1234567890",
        "desktop_name": "Studio PC",
        "protocol": 2,
        "control_port": 39103,
        "imu_port": 39101,
        "video_port": 8765,
        "camera_port": 8766,
    }
    responder = MdnsResponder(
        lambda: info,
        hostname="studio.local.",
        port=0,
        group="",
        bind_host="127.0.0.1",
        interval=60.0,
    )
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    client.settimeout(2.0)
    try:
        responder.start()
        responder.start()  # idempotent
        assert responder.running
        assert responder.port > 0

        client.sendto(
            _dns_query("_openvrcardboard._tcp.local", DNS_TYPE_PTR, 0x4242),
            ("127.0.0.1", responder.port),
        )
        response = _parse_dns_response(client.recvfrom(4096)[0])
        assert response["id"] == 0x4242
        assert response["flags"] & 0x8400 == 0x8400
        answers = response["answers"]
        by_type = {}
        for name, rtype, rclass, _ttl, value in answers:
            assert rclass & 0x7FFF == 1
            by_type.setdefault(rtype, []).append((name, value))

        ptr_name, ptr_value = by_type[DNS_TYPE_PTR][0]
        assert ptr_name == "_openvrcardboard._tcp.local"
        instance = ptr_value
        assert instance == "Studio PC (abcdef)._openvrcardboard._tcp.local"

        srv_name, srv_value = by_type[DNS_TYPE_SRV][0]
        assert srv_name == instance
        priority, weight, port, target = srv_value
        assert (priority, weight, port) == (0, 0, 39103)
        assert target == "studio.local"

        txt_name, txt = by_type[DNS_TYPE_TXT][0]
        assert txt_name == instance
        assert txt == {
            "desktop_id": "abcdef1234567890",
            "desktop_name": "Studio PC",
            "protocol": "2",
            "control_port": "39103",
            "imu_port": "39101",
            "video_port": "8765",
            "camera_port": "8766",
        }

        a_records = by_type[DNS_TYPE_A]
        assert a_records
        assert all(name == "studio.local" for name, _value in a_records)

        # Service enumeration returns the service type PTR.
        client.sendto(
            _dns_query("_services._dns-sd._udp.local", DNS_TYPE_PTR, 0x1111),
            ("127.0.0.1", responder.port),
        )
        enumeration = _parse_dns_response(client.recvfrom(4096)[0])
        ptr_names = [
            value
            for _name, rtype, _cls, _ttl, value in enumeration["answers"]
            if rtype == DNS_TYPE_PTR
        ]
        assert "_openvrcardboard._tcp.local" in ptr_names

        # Malformed packets are ignored and the responder keeps serving.
        client.sendto(b"not-dns", ("127.0.0.1", responder.port))
        client.sendto(
            _dns_query("_other._tcp.local", DNS_TYPE_PTR, 0x2222),
            ("127.0.0.1", responder.port),
        )
        client.settimeout(0.2)
        with pytest.raises(socket.timeout):
            client.recvfrom(4096)
        client.settimeout(2.0)
        client.sendto(
            _dns_query(
                "Studio PC (abcdef)._openvrcardboard._tcp.local",
                DNS_TYPE_SRV,
                0x3333,
            ),
            ("127.0.0.1", responder.port),
        )
        assert _parse_dns_response(client.recvfrom(4096)[0])["id"] == 0x3333
    finally:
        client.close()
        responder.stop()
    assert not responder.running
    responder.stop()  # idempotent

    # Starting again after a stop binds a fresh socket and answers queries.
    responder.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    client.settimeout(2.0)
    try:
        client.sendto(
            _dns_query("_openvrcardboard._tcp.local", DNS_TYPE_PTR),
            ("127.0.0.1", responder.port),
        )
        assert _parse_dns_response(client.recvfrom(4096)[0])["answers"]
    finally:
        client.close()
        responder.stop()


def test_discovery_server_advertises_and_stops_mdns(tmp_path):
    from openvrcardboard.discovery import MDNS_GROUP, MdnsResponder

    store = PairingStore(tmp_path / "peers.json")
    store.desktop_name = "Living Room PC"
    server = PhoneDiscoveryServer(
        _config(),
        store,
        mdns_port=0,
        mdns_group=MDNS_GROUP,
        mdns_interval=60.0,
    )
    server.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    client.settimeout(2.0)
    try:
        assert server.mdns_running
        responder = server.mdns
        assert isinstance(responder, MdnsResponder)
        assert responder.running
        client.sendto(
            _dns_query(
                "_openvrcardboard._tcp.local", 12, 0x7777
            ),
            ("127.0.0.1", responder.port),
        )
        response = _parse_dns_response(client.recvfrom(4096)[0])
        assert response["id"] == 0x7777
        assert any(
            rtype == 16 and value["desktop_id"] == store.desktop_id
            for _name, rtype, _cls, _ttl, value in response["answers"]
        )
    finally:
        client.close()
        server.stop()

    assert server.mdns is None
    assert not server.mdns_running

    disabled = PhoneDiscoveryServer(
        _config(),
        PairingStore(tmp_path / "disabled.json"),
        mdns_enabled=False,
    )
    disabled.start()
    try:
        assert disabled.mdns is None
        assert not disabled.mdns_running
        assert disabled.running
    finally:
        disabled.stop()
