import io
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openvrcardboard.fusion import ComposedFrame
from openvrcardboard.openxr import (
    CAPTURE_MAGIC,
    REMOTE_HEADER,
    REMOTE_PACKET_SIZE,
    OpenXRCaptureServer,
    pack_remote_data,
)
from openvrcardboard.protocol import Buttons, ControllerInput, DeviceId
from openvrcardboard.types import Pose


def _pose(position, rotation=(0.0, 0.0, 0.0, 1.0), valid=True):
    return Pose(
        position=np.asarray(position, dtype=np.float64),
        rotation=np.asarray(rotation, dtype=np.float64),
        timestamp=time.monotonic(),
        valid=valid,
        source="markers",
    )


def test_pack_remote_data_layout_and_offsets():
    frame = ComposedFrame(
        hmd=_pose((0.2, 1.8, -0.4)),
        left_controller=_pose((-0.3, 1.2, -0.5)),
        right_controller=_pose((0.3, 1.2, -0.5), valid=False),
        inputs={
            int(DeviceId.LEFT): ControllerInput(
                device_id=DeviceId.LEFT,
                buttons=(
                    Buttons.TRIGGER_CLICK
                    | Buttons.A
                    | Buttons.B
                    | Buttons.SYSTEM
                    | Buttons.TRACKPAD_CLICK
                ),
                trigger=0.8,
                grip=0.4,
                joystick_x=0.25,
                joystick_y=-0.5,
            )
        },
    )
    packet = pack_remote_data(frame)
    assert len(packet) == REMOTE_PACKET_SIZE == 376
    assert struct.unpack_from("<Q", packet, 0)[0] == REMOTE_HEADER

    # Head centre pose: xrt quaternion (x, y, z, w) then position. Positions
    # stay in tracking (stage) space; Monado maps them into LOCAL itself.
    head = struct.unpack_from("<7f", packet, 104)
    assert head[:4] == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)
    assert head[4:] == pytest.approx((0.2, 1.8, -0.4), abs=1e-6)
    assert packet[132] == 0  # per-view data is left for the runtime to derive

    left = struct.unpack_from("<7f", packet, 136)
    assert left[4:] == pytest.approx((-0.3, 1.2, -0.5), abs=1e-6)
    assert struct.unpack_from("<f", packet, 136 + 72)[0] == pytest.approx(0.8)
    assert struct.unpack_from("<f", packet, 136 + 76)[0] == pytest.approx(0.4)
    assert struct.unpack_from("<2f", packet, 136 + 84) == pytest.approx((0.25, -0.5))
    assert struct.unpack_from("<f", packet, 136 + 92)[0] == 1.0  # trackpad force
    assert packet[136 + 104] == 0  # hand tracking inactive
    assert packet[136 + 105] == 1  # controller active
    assert packet[136 + 106] == 1  # system click
    assert packet[136 + 107] == 0  # system touch
    assert packet[136 + 108] == 1  # A click
    assert packet[136 + 109] == 1  # A touch mirrors click for gamepads
    assert packet[136 + 110] == 1  # B click
    assert packet[136 + 111] == 1  # B touch mirrors click for gamepads
    assert packet[136 + 112] == 1  # trigger click
    assert packet[136 + 113] == 1  # trigger touch

    right = struct.unpack_from("<7f", packet, 256)
    assert right[:4] == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)
    assert right[4:] == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert packet[256 + 105] == 0  # invalid pose means inactive controller


def test_pack_remote_data_without_devices_is_neutral():
    packet = pack_remote_data(ComposedFrame())
    assert len(packet) == REMOTE_PACKET_SIZE
    head = struct.unpack_from("<7f", packet, 104)
    assert head[:4] == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)
    assert head[4:] == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def _jpeg(width=64, height=32, color=(30, 120, 200)):
    image = Image.new("RGB", (width, height), color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return width, height, buffer.getvalue()


def _send_message(sock, kind, payload):
    sock.sendall(struct.pack("<4sB3xI", CAPTURE_MAGIC, kind, len(payload)) + payload)


def test_capture_server_receives_frames_and_events():
    haptics = []
    server = OpenXRCaptureServer(port=0, on_haptic=lambda hand, amp, dur: haptics.append((hand, amp, dur)))
    server.start()
    client = None
    try:
        client = socket.create_connection(("127.0.0.1", server.local_port), timeout=2.0)
        client.settimeout(2.0)

        _send_message(client, 2, b'{"type":"ready","width":1280,"height":720,"fps":30}')
        width, height, jpeg = _jpeg()
        payload = struct.pack("<IdII", 7, 1.5, width, height) + jpeg
        _send_message(client, 1, payload)
        _send_message(client, 2, b'{"type":"grab","hand":"right","value":0.75,"active":true}')
        _send_message(
            client,
            2,
            b'{"type":"haptic","hand":"right","amplitude":0.5,"duration_ms":-1,"frequency":0}',
        )

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stats = server.stats()
            if stats.frames >= 1 and len(server.events()) >= 3 and server.stats().haptic_events >= 1:
                break
            time.sleep(0.02)

        stats = server.stats()
        assert stats.running
        assert stats.connected
        assert stats.frames == 1
        assert (stats.width, stats.height) == (width, height)
        assert stats.grab_right == pytest.approx(0.75)
        assert stats.grab_active_right
        assert stats.haptic_events == 1

        frame = server.latest(timeout=0.1)
        assert frame is not None
        assert frame.sequence == 7
        assert frame.jpeg[:2] == b"\xff\xd8"
        assert Image.open(io.BytesIO(frame.jpeg)).size == (width, height)

        # XR_MIN_HAPTIC_DURATION (-1 ns) becomes a concrete 25 ms pulse for
        # the synthetic gamepad.
        assert haptics == [("right", 0.5, 0.025)]
        assert server.stats().last_haptic["duration_ms"] == -1.0
    finally:
        if client is not None:
            client.close()
        server.stop()
    assert not server.running


def test_capture_server_rejects_bad_magic():
    server = OpenXRCaptureServer(port=0)
    server.start()
    client = None
    try:
        client = socket.create_connection(("127.0.0.1", server.local_port), timeout=2.0)
        client.sendall(struct.pack("<4sB3xI", b"NOPE", 1, 0))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and server.stats().last_error == "":
            time.sleep(0.02)
        assert "magic" in server.stats().last_error.lower()
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_capture_server_can_restart_after_stop():
    server = OpenXRCaptureServer(port=0)
    server.start()
    server.stop()
    assert not server.running
    server.start()
    client = None
    try:
        client = socket.create_connection(
            ("127.0.0.1", server.local_port), timeout=2.0
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not server.stats().connected:
            time.sleep(0.02)
        assert server.stats().running
        assert server.stats().connected
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_capture_server_sanitizes_overflowing_event_numbers():
    assert OpenXRCaptureServer._finite_number(10**400) is None
    assert OpenXRCaptureServer._finite_number(float("inf")) is None
    assert OpenXRCaptureServer._finite_number("0.5") == pytest.approx(0.5)


def test_capture_server_ignores_malformed_events_and_keeps_stream():
    haptics = []
    server = OpenXRCaptureServer(
        port=0,
        on_haptic=lambda hand, amplitude, duration: haptics.append(
            (hand, amplitude, duration)
        ),
    )
    server.start()
    client = None
    try:
        client = socket.create_connection(("127.0.0.1", server.local_port), timeout=2.0)
        client.settimeout(2.0)
        _send_message(client, 2, b"not json")
        _send_message(client, 2, b"\xff\xfe")
        _send_message(
            client,
            2,
            b'{"type":"haptic","hand":"left","amplitude":"nan","duration_ms":50}',
        )
        _send_message(
            client,
            2,
            b'{"type":"haptic","hand":"left","amplitude":NaN,"duration_ms":50}',
        )
        _send_message(
            client,
            2,
            b'{"type":"haptic","hand":"left","amplitude":0.5,"duration_ms":Infinity}',
        )
        _send_message(
            client,
            2,
            b'{"type":"grab","hand":"right","value":"oops","active":true}',
        )
        _send_message(
            client,
            2,
            b'{"type":"grab","hand":"right","value":0.5,"active":true}',
        )
        _send_message(
            client,
            2,
            b'{"type":"haptic","hand":"left","amplitude":0.4,"duration_ms":30}',
        )
        width, height, jpeg = _jpeg()
        payload = struct.pack("<IdII", 9, 1.5, width, height) + jpeg
        _send_message(client, 1, payload)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stats = server.stats()
            if stats.frames == 1 and haptics:
                break
            time.sleep(0.02)
        stats = server.stats()
        assert stats.connected
        assert stats.frames == 1
        assert stats.grab_right == pytest.approx(0.5)
        assert stats.haptic_events == 1
        assert haptics == [("left", 0.4, 0.03)]
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_capture_server_ignores_malformed_frame_metadata_and_trusts_server_time():
    found = []
    server = OpenXRCaptureServer(
        port=0,
        on_haptic=lambda hand, amplitude, duration: found.append(
            (hand, amplitude, duration)
        ),
    )
    server.start()
    client = None
    try:
        client = socket.create_connection(("127.0.0.1", server.local_port), timeout=2.0)
        client.settimeout(2.0)
        width, height, jpeg = _jpeg()
        _send_message(
            client,
            1,
            struct.pack("<IdII", 1, float("nan"), width, height) + jpeg,
        )
        _send_message(
            client,
            1,
            struct.pack("<IdII", 2, 1.5, 0, height) + jpeg,
        )
        _send_message(
            client,
            1,
            struct.pack("<IdII", 3, 1.5, width, 99999) + jpeg,
        )
        _send_message(
            client,
            2,
            b'{"type":"haptic","hand":"right","amplitude":0.5,'
            b'"duration_ms":20,"time":-999}',
        )
        _send_message(
            client,
            1,
            struct.pack("<IdII", 4, 1.5, width, height) + jpeg,
        )

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and server.stats().frames < 1:
            time.sleep(0.02)
        stats = server.stats()
        assert stats.connected
        assert stats.frames == 1
        assert server.latest(timeout=0.1).sequence == 4
        assert found == [("right", 0.5, 0.02)]
        events = server.events()
        assert events and all(item["time"] > 0.0 for item in events)
        assert stats.last_haptic is not None
        assert stats.last_haptic["time"] > 0.0
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_capture_server_keeps_idle_connection_alive():
    server = OpenXRCaptureServer(port=0)
    server.start()
    client = None
    try:
        client = socket.create_connection(("127.0.0.1", server.local_port), timeout=2.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not server.stats().connected:
            time.sleep(0.02)
        assert server.stats().connected

        # Longer than the socket's 1 s idle timeout: the capture connection
        # must stay up and remain usable without any events in between.
        time.sleep(1.3)
        stats = server.stats()
        assert stats.connected
        assert stats.last_error == ""

        width, height, jpeg = _jpeg()
        payload = struct.pack("<IdII", 11, 1.5, width, height) + jpeg
        _send_message(client, 1, payload)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and server.stats().frames < 1:
            time.sleep(0.02)
        assert server.stats().frames == 1
        assert server.stats().connected
        assert server.stats().last_error == ""
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_capture_server_does_not_overlap_while_old_listener_is_stopping():
    server = OpenXRCaptureServer(port=0)

    class StuckThread:
        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            pass

    stuck = StuckThread()
    server._running = True
    server._thread = stuck
    server.stop()
    assert server._thread is stuck
    assert server._stop.is_set()

    server.start()
    assert server._thread is stuck
    assert not server.running
    assert server._stop.is_set()
    assert server._server is None

    stuck.alive = False
    server.start()
    try:
        assert server.running
        assert server._thread is not stuck
        assert not server._stop.is_set()
        assert server.local_port > 0
    finally:
        server.stop()
    assert not server.running


def test_unpacked_remote_packet_has_no_padding_surprises():
    packet = pack_remote_data(ComposedFrame())
    assert len(packet) == 376
    assert structure_is_aligned(packet)


def structure_is_aligned(packet):
    # Two optional views (48 bytes each), head centre pose (28 bytes), and a
    # single padded flag byte between the head and the controllers.
    return 8 + 48 * 2 + 28 + 4 + 120 * 2 == len(packet)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="the fake monado-service uses a POSIX shebang",
)
def test_monado_service_starts_and_stops_a_bundled_service(tmp_path):
    from openvrcardboard.openxr import MonadoService

    port = _free_port()
    script = tmp_path / "monado-service"
    script.write_text(
        f"""#!{sys.executable}
import socket
import time

server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("127.0.0.1", {port}))
server.listen(4)
print("Config selected remote", flush=True)
print("null_compositor", flush=True)
while True:
    time.sleep(1)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    service = MonadoService(
        service=script,
        remote_port=port,
        log_path=tmp_path / "service.log",
        startup_timeout=5.0,
    )
    try:
        service.start()
        stats = service.stats()
        assert stats.running
        assert stats.managed
        assert not stats.external
        assert stats.pid > 0
        assert "Config selected remote" in (tmp_path / "service.log").read_text()
    finally:
        service.stop()
    assert not service.running


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="the Monado service integration is Linux-only",
)
def test_monado_service_uses_an_external_service(tmp_path):
    from openvrcardboard.openxr import MonadoService

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])
    service = MonadoService(
        service=tmp_path / "missing-service",
        remote_port=port,
        log_path=tmp_path / "service.log",
        startup_timeout=1.0,
    )
    try:
        service.start()
        stats = service.stats()
        assert stats.running
        assert stats.external
        assert not stats.managed
        assert stats.pid == 0
    finally:
        service.stop()
    assert not service.running
    # The external listener must survive our shutdown.
    with socket.create_connection(("127.0.0.1", port), timeout=1.0):
        pass
    listener.close()


def test_monado_service_start_and_stop_are_serialized(tmp_path, monkeypatch):
    from openvrcardboard.openxr import MonadoService

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])
    service = MonadoService(
        service=tmp_path / "missing-service",
        remote_port=port,
        log_path=tmp_path / "service.log",
        startup_timeout=1.0,
    )
    entered = threading.Event()
    release = threading.Event()
    original_start = service._start_locked

    def slow_start():
        entered.set()
        assert release.wait(2.0)
        original_start()

    monkeypatch.setattr(service, "_start_locked", slow_start)
    start_thread = threading.Thread(target=service.start, daemon=True)
    stop_thread = threading.Thread(target=service.stop, daemon=True)
    try:
        start_thread.start()
        assert entered.wait(1.0)
        stop_thread.start()
        time.sleep(0.1)
        assert stop_thread.is_alive()
        release.set()
        start_thread.join(timeout=2.0)
        stop_thread.join(timeout=2.0)
        assert not start_thread.is_alive()
        assert not stop_thread.is_alive()
        assert not service.running
    finally:
        release.set()
        listener.close()
        service.stop()


def test_openxr_manager_start_and_stop_are_serialized():
    import types

    from openvrcardboard.openxr import OpenXRManager

    config = types.SimpleNamespace(
        enabled=True,
        manage_service=True,
        capture_host="127.0.0.1",
        capture_port=0,
        remote_host="127.0.0.1",
        remote_port=0,
        send_rate_hz=100,
    )
    manager = OpenXRManager(config)

    class FakeService:
        def __init__(self):
            self.entered = threading.Event()
            self.release = threading.Event()
            self.starts = 0
            self.stops = 0

        def start(self):
            self.starts += 1
            self.entered.set()
            assert self.release.wait(2.0)

        def stop(self):
            self.stops += 1

        def note_error(self, message):
            pass

    class FakeLink:
        def __init__(self):
            self.starts = 0
            self.stops = 0

        def start(self):
            self.starts += 1

        def stop(self):
            self.stops += 1

    service = FakeService()
    capture = FakeLink()
    remote = FakeLink()
    manager.service = service
    manager.capture = capture
    manager.remote = remote

    first = threading.Thread(target=manager.start, daemon=True)
    second = threading.Thread(target=manager.start, daemon=True)
    try:
        first.start()
        assert service.entered.wait(1.0)
        second.start()
        time.sleep(0.1)
        assert service.starts == 1
        assert capture.starts == 0
        assert second.is_alive()
        service.release.set()
        first.join(timeout=2.0)
        second.join(timeout=2.0)
        assert service.starts == 2
        assert capture.starts == 2
        assert remote.starts == 2
    finally:
        service.release.set()
        manager.stop()
    assert service.stops == 1
    assert capture.stops == 1
    assert remote.stops == 1


def test_monado_service_reports_a_missing_runtime(tmp_path, monkeypatch):
    from openvrcardboard import openxr as openxr_module
    from openvrcardboard.openxr import MonadoService, MonadoServiceError

    monkeypatch.setattr(openxr_module, "find_monado_service", lambda: None)
    service = MonadoService(
        remote_port=_free_port(),
        log_path=tmp_path / "service.log",
        startup_timeout=0.5,
    )
    with pytest.raises(MonadoServiceError):
        service.start()
    assert not service.running


def test_monado_service_environment_uses_matching_vulkan_icd(
    tmp_path, monkeypatch
):
    from openvrcardboard import openxr as openxr_module
    from openvrcardboard import openxr_stack
    from openvrcardboard.openxr import MonadoService, MonadoServiceError

    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg-runtime"))
    monkeypatch.setattr(
        openxr_stack,
        "choose_vulkan_icd",
        lambda: Path("/fake/nvidia_icd.json"),
    )
    captured = {}

    def fake_popen(command, **kwargs):
        captured.update(kwargs.get("env", {}))
        raise OSError("boom")

    monkeypatch.setattr(openxr_module.subprocess, "Popen", fake_popen)
    service = MonadoService(
        service=tmp_path / "monado-service",
        remote_port=_free_port(),
        log_path=tmp_path / "service.log",
        startup_timeout=0.5,
    )
    with pytest.raises(MonadoServiceError, match="could not start"):
        service.start()
    assert captured["VK_DRIVER_FILES"] == str(Path("/fake/nvidia_icd.json"))
    assert "VK_ICD_FILENAMES" not in captured


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="the fake monado-service uses a POSIX shebang",
)
def test_monado_service_cleans_temporary_runtime_after_start_failure(
    tmp_path, monkeypatch
):
    from openvrcardboard.openxr import MonadoService, MonadoServiceError

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / ("x" * 120)))
    service = MonadoService(
        service=tmp_path / "missing-service",
        remote_port=_free_port(),
        log_path=tmp_path / "service.log",
        startup_timeout=0.5,
    )
    runtime = service._runtime_directory(tmp_path / "cache")
    assert runtime.is_dir()
    # Repeated calls reuse the live temporary directory.
    assert service._runtime_directory(tmp_path / "cache") == runtime

    with pytest.raises(MonadoServiceError, match="could not start"):
        service.start()

    assert not runtime.exists()
    assert service._temporary_runtime_dir is None
    assert not service.running


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="the fake monado-service uses a POSIX shebang",
)
def test_monado_service_cleans_temporary_runtime_when_service_exits(
    tmp_path, monkeypatch
):
    from openvrcardboard.openxr import MonadoService, MonadoServiceError

    script = tmp_path / "monado-service"
    script.write_text(
        f"#!{sys.executable}\nimport sys\nprint('startup failed', flush=True)\nsys.exit(2)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / ("x" * 120)))
    service = MonadoService(
        service=script,
        remote_port=_free_port(),
        log_path=tmp_path / "service.log",
        startup_timeout=5.0,
    )
    runtime = service._runtime_directory(tmp_path / "cache")
    assert runtime.is_dir()

    with pytest.raises(MonadoServiceError, match="exited during startup"):
        service.start()

    assert not runtime.exists()
    assert service._temporary_runtime_dir is None
    assert not service.running


def test_monado_service_cleans_temporary_runtime_when_terminate_fails(tmp_path):
    from openvrcardboard.openxr import MonadoService

    class FakeStdin:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self):
            self.stdin = FakeStdin()
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            raise ProcessLookupError("already gone")

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def kill(self):
            raise AssertionError("kill should not be needed")

    service = MonadoService(
        service=tmp_path / "monado-service",
        remote_port=_free_port(),
        log_path=tmp_path / "service.log",
    )
    process = FakeProcess()
    temporary = tmp_path / "temporary-runtime"
    temporary.mkdir()
    service._process = process
    service._temporary_runtime_dir = temporary
    service._runtime_dir_used = temporary

    service.stop()

    assert process.stdin.closed
    assert process.returncode == 0
    assert not temporary.exists()
    assert service._process is None
    assert service._temporary_runtime_dir is None
    assert service._runtime_dir_used is None


def test_remote_link_does_not_publish_socket_after_stop(monkeypatch):
    from openvrcardboard import openxr as openxr_module
    from openvrcardboard.openxr import MonadoRemoteLink

    class FakeSocket:
        def __init__(self):
            self.closed = False

        def setsockopt(self, *args):
            pass

        def settimeout(self, timeout):
            pass

        def close(self):
            self.closed = True

    fake = FakeSocket()
    monkeypatch.setattr(
        openxr_module.socket, "create_connection", lambda *args, **kwargs: fake
    )
    link = MonadoRemoteLink(port=_free_port())
    link._stop.set()
    assert not link._connect()
    assert fake.closed
    assert link._socket is None
    assert not link.stats().connected


def test_remote_link_survives_socket_closed_before_send(monkeypatch):
    from openvrcardboard import openxr as openxr_module
    from openvrcardboard.openxr import MonadoRemoteLink

    class FakeSocket:
        def __init__(self):
            self.closed = False

        def sendall(self, data):
            if self.closed:
                raise OSError("closed")
            raise AssertionError("unexpected send")

        def close(self):
            self.closed = True

    link = MonadoRemoteLink(port=_free_port())
    sock = FakeSocket()
    link._socket = sock
    link._connected = True
    link.update_frame(ComposedFrame())

    def pack_and_close(frame):
        link._close_socket()
        link._stop.set()
        return b"packet"

    monkeypatch.setattr(openxr_module, "pack_remote_data", pack_and_close)
    thread = threading.Thread(target=link._loop, daemon=True)
    thread.start()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert link.stats().send_errors == 1
    assert sock.closed


def test_remote_link_does_not_overlap_while_old_thread_is_stopping():
    from openvrcardboard.openxr import MonadoRemoteLink

    class StuckThread:
        def is_alive(self):
            return True

        def join(self, timeout=None):
            pass

    link = MonadoRemoteLink(port=_free_port())
    stuck = StuckThread()
    link._thread = stuck
    link._running = True
    link.stop()
    assert link._thread is stuck
    assert link._stop.is_set()

    link.start()
    assert link._thread is stuck
    assert not link.running
    assert link._stop.is_set()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="non-connecting /proc socket inspection is Linux-only",
)
def test_port_is_open_detects_listeners_without_connecting():
    from openvrcardboard.openxr import _port_is_open

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.setblocking(False)
    port = int(listener.getsockname()[1])
    try:
        assert _port_is_open("127.0.0.1", port)
        # A connect/close probe would have queued a connection for the server;
        # inspecting /proc/net/tcp must leave the listener completely idle.
        with pytest.raises(BlockingIOError):
            listener.accept()
    finally:
        listener.close()
    assert not _port_is_open("127.0.0.1", port)


def test_port_is_open_matches_wildcard_listener():
    from openvrcardboard.openxr import _port_is_open

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("0.0.0.0", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])
    try:
        assert _port_is_open("127.0.0.1", port)
    finally:
        listener.close()


def test_monado_ipc_discovers_socket_directory(tmp_path):
    from openvrcardboard.monado_ipc import runtime_directory_from_proc_unix

    runtime = tmp_path / "short-runtime"
    runtime.mkdir()
    proc_net_unix = (
        "Num       RefCount Protocol Flags    Type St Inode Path\n"
        "0000000000000000: 00000002 00000000 00010000 0001 01 12345 "
        f"{runtime / 'monado_comp_ipc'}\n"
        "0000000000000000: 00000002 00000000 00010000 0001 01 12346 "
        "/run/user/1000/other.sock\n"
    )
    assert runtime_directory_from_proc_unix(proc_net_unix) == runtime
    assert runtime_directory_from_proc_unix("Num RefCount Protocol\n") is None


def test_monado_service_client_runtime_directory_prefers_active_socket(
    tmp_path, monkeypatch
):
    from openvrcardboard import openxr as openxr_module
    from openvrcardboard.openxr import MonadoService

    discovered = tmp_path / "external-runtime"
    discovered.mkdir()
    monkeypatch.setattr(
        openxr_module, "discover_monado_runtime_directory", lambda: discovered
    )
    service = MonadoService(
        service=tmp_path / "missing-service",
        remote_port=4242,
        log_path=tmp_path / "service.log",
    )
    assert service.client_runtime_directory() == discovered

    managed = tmp_path / "managed-runtime"
    managed.mkdir()
    service._runtime_dir_used = managed
    assert service.client_runtime_directory() == managed
