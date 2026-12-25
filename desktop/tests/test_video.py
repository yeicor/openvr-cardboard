import io
import json
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from openvrcardboard.config import PhoneConfig
from openvrcardboard.openxr import CaptureFrame
from openvrcardboard.protocol import (
    VideoLayout,
    pack_video_frame,
    unpack_video_frame,
    unpack_video_frame_details,
)
from openvrcardboard.video import (
    EncodedFrame,
    OpenXRCaptureSource,
    ScreenSource,
    TestPatternSource,
    VideoSourceError,
    compose_image,
    encode_jpeg,
    frame_dimensions,
)
from openvrcardboard.video_server import VideoStreamServer


class FakeCapture:
    """Minimal stand-in for OpenXRCaptureServer.latest()."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.calls = 0

    def latest(self, after_sequence=None, timeout=2.0):
        if not self.frames:
            return None
        if after_sequence is None:
            self.calls += 1
            return self.frames[0]
        self.calls += 1
        if self.calls > 200:
            return None
        base = self.frames[self.calls % len(self.frames)]
        return CaptureFrame(
            sequence=(after_sequence or 0) + 1,
            timestamp=time.monotonic(),
            width=base.width,
            height=base.height,
            jpeg=base.jpeg,
        )


def _sbs_frame(eye_width=160, eye_height=90, sequence=1):
    image = TestPatternSource(eye_width, eye_height, "grid").read()
    sbs = compose_image(image, "sbs", eye_width, eye_height)
    return CaptureFrame(
        sequence=sequence,
        timestamp=time.monotonic(),
        width=sbs.width,
        height=sbs.height,
        jpeg=encode_jpeg(sbs, 70),
    )


def test_openxr_source_forwards_matching_jpeg_without_reencoding():
    frame = _sbs_frame()
    source = OpenXRCaptureSource(FakeCapture([frame]))
    source.open()
    encoded = source.read_encoded("sbs", 160, 90, 60)
    assert encoded.raw
    assert encoded.jpeg is frame.jpeg
    assert (encoded.width, encoded.height) == (320, 90)


def test_openxr_source_resizes_when_layout_or_size_changes():
    frame = _sbs_frame()
    source = OpenXRCaptureSource(FakeCapture([frame]))
    source.open()
    encoded = source.read_encoded("sbs", 80, 45, 60)
    assert not encoded.raw
    assert (encoded.width, encoded.height) == (160, 45)
    decoded = Image.open(io.BytesIO(encoded.jpeg))
    assert decoded.size == (160, 45)

    source = OpenXRCaptureSource(FakeCapture([frame]))
    source.open()
    encoded = source.read_encoded("top_bottom", 160, 90, 60)
    assert not encoded.raw
    assert (encoded.width, encoded.height) == (160, 180)


def test_video_server_counts_raw_openxr_passthrough_frames():
    frame = _sbs_frame()
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="sbs",
        capture_source="openxr",
        width=160,
        height=90,
        fps=15,
        jpeg_quality=55,
        token="secret",
    )
    server = VideoStreamServer(
        config, host="127.0.0.1", capture_provider=FakeCapture([frame])
    )
    server.start(timeout=5.0)
    connection = None
    try:
        connect = websocket_client()
        connection = connect(
            f"ws://127.0.0.1:{server.local_port}/video?token=secret",
            open_timeout=2.0,
            max_size=1 << 20,
            legacy=True,
        )
        assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
        packet = connection.recv(timeout=3.0)
        assert isinstance(packet, bytes)
        layout, width, height, _, _, jpeg = unpack_video_frame(packet)
        assert layout == VideoLayout.SBS
        assert (width, height) == (320, 90)
        assert jpeg == frame.jpeg
        deadline = time.monotonic() + 2.0
        stats = server.stats()
        while time.monotonic() < deadline and stats.raw_frames == 0:
            time.sleep(0.05)
            stats = server.stats()
        assert stats.raw_frames >= 1
        assert stats.composed_frames == 0
    finally:
        if connection is not None:
            connection.close()
        server.stop()



def websocket_client():
    from websockets.sync.client import connect

    return connect


def test_video_frame_flags_carry_codec_keyframe_and_config():
    packet = pack_video_frame(
        7,
        12.5,
        VideoLayout.SBS,
        2400,
        1080,
        b"\x00\x00\x01\x26payload",
        codec="hevc",
        keyframe=True,
        config=False,
    )
    (
        layout,
        width,
        height,
        sequence,
        timestamp,
        payload,
        codec,
        keyframe,
        config,
    ) = unpack_video_frame_details(packet)
    assert layout == VideoLayout.SBS
    assert (width, height) == (2400, 1080)
    assert sequence == 7
    assert timestamp == pytest.approx(12.5)
    assert payload == b"\x00\x00\x01\x26payload"
    assert codec == "hevc"
    assert keyframe
    assert not config
    # The legacy tuple stays compatible with older phone builds.
    assert unpack_video_frame(packet)[:5] == (
        VideoLayout.SBS,
        2400,
        1080,
        7,
        pytest.approx(12.5),
    )


def test_frame_dimensions():
    assert frame_dimensions("mono", 1280, 720) == (1280, 720)
    assert frame_dimensions("sbs", 1280, 720) == (2560, 720)
    assert frame_dimensions("top_bottom", 1280, 720) == (1280, 1440)


def test_screen_source_releases_mss_instance_on_invalid_region(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(region=[0, 0, 0, 10])
    with pytest.raises(VideoSourceError, match="invalid size"):
        source.open()
    assert len(instances) == 1
    assert instances[0].closed
    assert source._mss is None
    assert source._capture is None


def test_screen_source_rejects_empty_monitor_list(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = []
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(monitor=1)
    with pytest.raises(VideoSourceError, match="no monitors"):
        source.open()
    assert instances[0].closed
    assert source._mss is None
    assert source._capture is None


def test_screen_source_reopen_closes_previous_instance(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(region=[0, 0, 20, 10])
    source.open()
    first = source._mss
    source.open()
    second = source._mss
    assert first is not second
    assert first.closed
    assert second is not None and not second.closed
    assert source._capture == {
        "left": 0,
        "top": 0,
        "width": 20,
        "height": 10,
    }
    source.close()
    assert second.closed
    assert source._mss is None


def test_compose_image_duplicates_eyes():
    source = TestPatternSource(160, 90, "grid").read()
    sbs = compose_image(source, "sbs", 160, 90)
    assert sbs.size == (320, 90)
    assert sbs.getpixel((10, 10)) == sbs.getpixel((170, 10))

    top_bottom = compose_image(source, "top_bottom", 160, 90)
    assert top_bottom.size == (160, 180)
    assert top_bottom.getpixel((10, 10)) == top_bottom.getpixel((10, 100))

    mono = compose_image(source, "mono", 320, 180)
    assert mono.size == (320, 180)


def test_compose_preserves_aspect_with_letterbox():
    source = Image.new("RGB", (160, 90), (255, 0, 0))
    output = compose_image(source, "mono", 100, 100)
    assert output.size == (100, 100)
    # Top and bottom are padded black, centre is the red source.
    assert output.getpixel((50, 5)) == (0, 0, 0)
    assert output.getpixel((50, 50)) == (255, 0, 0)


def test_encode_jpeg_is_decodable():
    image = TestPatternSource(120, 80, "bars").read()
    data = encode_jpeg(image, quality=60)
    assert data[:2] == b"\xff\xd8"
    decoded = Image.open(io.BytesIO(data))
    assert decoded.size == (120, 80)


def test_video_server_streams_frames_and_answers_ping():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="sbs",
        capture_source="test",
        test_pattern="grid",
        width=160,
        height=90,
        fps=15,
        jpeg_quality=55,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server.start(timeout=5.0)
    connection = None
    try:
        connect = websocket_client()
        connection = connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
            max_size=1 << 20,
            legacy=True,
        )
        welcome = json.loads(connection.recv(timeout=2.0))
        assert welcome["type"] == "welcome"
        assert welcome["video"]["layout"] == "sbs"
        assert welcome["video"]["width"] == 320
        assert welcome["video"]["height"] == 90

        packet = connection.recv(timeout=3.0)
        assert isinstance(packet, bytes)
        layout, width, height, sequence, timestamp, jpeg = unpack_video_frame(packet)
        assert layout == VideoLayout.SBS
        assert (width, height) == (320, 90)
        assert jpeg[:2] == b"\xff\xd8"
        assert timestamp > 0.0

        connection.send(json.dumps({"type": "ping", "t": 42.5}))
        deadline = time.monotonic() + 2.0
        pong = None
        while time.monotonic() < deadline:
            message = connection.recv(timeout=2.0)
            if isinstance(message, str):
                parsed = json.loads(message)
                if parsed.get("type") == "pong":
                    pong = parsed
                    break
        assert pong is not None
        assert pong["t"] == 42.5

        stats = server.stats()
        assert stats.running
        assert stats.clients == 1
        assert stats.frames >= 1
        assert stats.last_error == ""
        assert stats.width == 320
        assert stats.height == 90
    finally:
        if connection is not None:
            connection.close()
        server.stop()


def test_video_server_rejects_bad_token():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
        token="secret",
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server.start(timeout=5.0)
    connection = None
    try:
        connect = websocket_client()
        connection = connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
            legacy=True,
        )
        message = json.loads(connection.recv(timeout=2.0))
        assert message["type"] == "error"
        assert "token" in message["message"]
    finally:
        if connection is not None:
            connection.close()
        server.stop()


def test_video_server_registers_client_before_sending_welcome():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    server._video_ready.set()

    class Connection:
        def __init__(self):
            self.request = SimpleNamespace(path="/video")
            self.remote_address = ("127.0.0.1", 1)
            self.registered_at_welcome = None
            self.closed = False

        def send(self, message):
            if json.loads(message).get("type") == "welcome":
                with server._clients_lock:
                    self.registered_at_welcome = len(server._clients)

        def recv(self, timeout=None):
            raise ConnectionError("client done")

        def close(self):
            self.closed = True

    connection = Connection()
    server._handle_client(connection)
    assert connection.registered_at_welcome == 1
    assert connection.closed
    assert server.recenter() == 0


def test_video_server_broadcast_recenter():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server.start(timeout=5.0)
    connection = None
    try:
        connect = websocket_client()
        connection = connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
            legacy=True,
        )
        assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
        assert server.recenter() == 1
        deadline = time.monotonic() + 2.0
        found = False
        while time.monotonic() < deadline:
            message = connection.recv(timeout=2.0)
            if isinstance(message, str) and json.loads(message).get("type") == "recenter":
                found = True
                break
        assert found
    finally:
        if connection is not None:
            connection.close()
        server.stop()


def test_video_server_uses_paired_tokens_from_registry():
    from openvrcardboard.pairing import TokenRegistry

    registry = TokenRegistry(["paired-token"])
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
        token="ignored-legacy",
    )
    server = VideoStreamServer(
        config, host="127.0.0.1", token_registry=registry
    )
    server.start(timeout=5.0)
    connection = None
    try:
        connect = websocket_client()
        rejected = connect(
            f"ws://127.0.0.1:{server.local_port}/video?token=ignored-legacy",
            open_timeout=2.0,
            legacy=True,
        )
        try:
            message = json.loads(rejected.recv(timeout=2.0))
            assert message["type"] == "error"
            assert "token" in message["message"]
        finally:
            rejected.close()

        connection = connect(
            f"ws://127.0.0.1:{server.local_port}/video?token=paired-token",
            open_timeout=2.0,
            max_size=1 << 20,
            legacy=True,
        )
        assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
    finally:
        if connection is not None:
            connection.close()
        server.stop()


class _FakeCaptureSource:
    name = "fake"

    def __init__(self):
        self.opens = 0
        self.closed = 0
        self.reads = 0
        self.fail_read = False

    def open(self):
        self.opens += 1

    def close(self):
        self.closed += 1

    def read_frame(self, layout, width, height, annotate_eyes=False):
        self.reads += 1
        if self.fail_read:
            raise RuntimeError("source read failed")
        return object()

    def read_encoded(self, layout, width, height, quality, annotate_eyes=False):
        self.reads += 1
        if self.fail_read:
            raise RuntimeError("source read failed")
        return EncodedFrame(jpeg=b"\xff\xd8fake", width=width, height=height)


class _FakeEncoder:
    def __init__(self, codec="hevc", fail_after=None):
        self.codec = codec
        self.fail_after = fail_after
        self.encodes = 0
        self.closed = 0

    def encode(self, image, timeout=0.25):
        self.encodes += 1
        if self.fail_after is not None and self.encodes > self.fail_after:
            raise RuntimeError("encoder failed")
        return [
            SimpleNamespace(
                data=b"frame",
                width=80,
                height=60,
                codec=self.codec,
                keyframe=False,
                timestamp=time.monotonic(),
            )
        ]

    def close(self):
        self.closed += 1


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met in time")


def test_video_server_source_failure_recovers_without_encoder_fallback(monkeypatch):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    source = _FakeCaptureSource()
    encoder = _FakeEncoder("hevc")
    encoders_created = []
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)

    def make_encoder(*args):
        encoders_created.append(args)
        return encoder

    monkeypatch.setattr(video_server, "create_stream_encoder", make_encoder)
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.stats().frames >= 1)
        source.fail_read = True
        _wait_until(lambda: source.closed >= 1)
        source.fail_read = False
        _wait_until(lambda: source.opens >= 2)
        frames_after_restart = server.stats().frames
        _wait_until(lambda: server.stats().frames > frames_after_restart)
        assert encoder.closed == 0
        assert len(encoders_created) == 1
        assert server.stats().codec == "hevc"
        assert all(payload.get("codec") != "jpeg" for payload in announcements)
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_encoder_failure_falls_back_to_jpeg_and_announces(
    monkeypatch,
):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    source = _FakeCaptureSource()
    encoder = _FakeEncoder("hevc", fail_after=1)
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(
            lambda: any(
                payload.get("codec") == "jpeg" for payload in announcements
            )
        )
        assert encoder.closed >= 1
        assert source.closed == 0
        _wait_until(lambda: server.stats().frames >= 2)
        jpeg_config = next(
            payload for payload in announcements if payload.get("codec") == "jpeg"
        )
        assert jpeg_config == {
            "type": "video_config",
            "codec": "jpeg",
            "csd": "",
        }
        assert server.stats().codec == "jpeg"
        assert server.stats().encoder_error
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_announces_av1_codec_selection(monkeypatch):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    source = _FakeCaptureSource()
    encoder = _FakeEncoder("av1")
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.stats().frames >= 1)
        assert {
            "type": "video_config",
            "codec": "av1",
            "csd": "",
        } in announcements
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_sender_shutdown_unblocks_and_control_queue_is_nonblocking():
    from openvrcardboard.video_server import _Client

    class BlockingConnection:
        def __init__(self):
            self.started = threading.Event()
            self.closed = threading.Event()

        def send(self, item):
            self.started.set()
            self.closed.wait(2.0)
            if self.closed.is_set():
                raise ConnectionError("closed")

        def close(self):
            self.closed.set()

        def close_socket(self):
            self.closed.set()

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    connection = BlockingConnection()
    client = _Client(
        connection=connection,
        queue=__import__("queue").Queue(maxsize=1),
        send_lock=threading.Lock(),
    )
    client.queue.put(b"frame")
    sender = threading.Thread(
        target=server._client_sender, args=(client,), daemon=True
    )
    sender.start()
    try:
        assert connection.started.wait(1.0)
        started = time.monotonic()
        server._client_send_text(client, {"type": "recenter"})
        assert time.monotonic() - started < 0.2
        assert client.control.qsize() == 1

        client.active = False
        client.wake.set()
        started = time.monotonic()
        server._abort_connection(connection)
        sender.join(timeout=1.5)
        assert not sender.is_alive()
        assert time.monotonic() - started < 1.0
        assert connection.closed.is_set()
    finally:
        server._running = False
        connection.closed.set()
        sender.join(timeout=1.0)


def test_video_server_slow_source_welcome_then_video_config():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    waits = []

    class SlowReady:
        def is_set(self):
            return False

        def wait(self, timeout=None):
            waits.append(timeout)
            return False

        def set(self):
            pass

    server._video_ready = SlowReady()
    closed = threading.Event()

    class Connection:
        def __init__(self):
            self.request = SimpleNamespace(path="/video")
            self.remote_address = ("127.0.0.1", 2)
            self.messages = []

        def send(self, message):
            self.messages.append(json.loads(message))

        def recv(self, timeout=None):
            if closed.wait(min(timeout or 0.05, 0.05)):
                raise ConnectionError("closed")
            raise TimeoutError()

        def close(self):
            closed.set()

    connection = Connection()
    thread = threading.Thread(
        target=server._handle_client, args=(connection,), daemon=True
    )
    thread.start()
    try:
        _wait_until(lambda: len(connection.messages) >= 1)
        assert connection.messages[0]["type"] == "welcome"
        assert connection.messages[0]["video"]["codec"] == "jpeg"
        assert waits == [2.0]
        with server._format_lock:
            server._codec = "av1"
            server._csd = b""
        server._announce_format_if_needed()
        _wait_until(
            lambda: any(
                message.get("type") == "video_config"
                for message in connection.messages
            )
        )
        config_message = next(
            message
            for message in connection.messages
            if message.get("type") == "video_config"
        )
        assert config_message["codec"] == "av1"
        assert config_message["csd"] == ""
        assert connection.messages[0]["type"] == "welcome"
    finally:
        server._running = False
        closed.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
