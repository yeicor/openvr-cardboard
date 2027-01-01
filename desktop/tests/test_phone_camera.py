"""Phone-as-webcam protocol, receiver and camera routing tests."""

import json
import math
import struct
import threading
import time

import numpy as np
import pytest

from openvrcardboard import phone_camera
from openvrcardboard.camera import CameraFrame, CameraRouter, CameraStats
from openvrcardboard.config import AppConfig, PhoneConfig
from openvrcardboard.phone_camera import (
    CAMERA_HEADER_SIZE,
    PhoneCameraReceiver,
    pack_camera_frame,
    parse_camera_frame,
)
from openvrcardboard.pipeline import TrackingWorker
from openvrcardboard.state import SharedState


class FakeDecoder:
    instances: list["FakeDecoder"] = []

    def __init__(
        self,
        width,
        height,
        on_frame,
        on_error=None,
        on_keyframe_request=None,
    ):
        self.width = width
        self.height = height
        self.on_frame = on_frame
        self.on_error = on_error
        self.on_keyframe_request = on_keyframe_request
        self.feeds: list[tuple[bytes, bool]] = []
        self.dropped = 0
        self.frames = 0
        self.closed = False
        self.failed = False
        self.reset_calls = 0
        FakeDecoder.instances.append(self)

    def feed(self, data: bytes, keyframe: bool) -> None:
        self.feeds.append((bytes(data), bool(keyframe)))

    def reset_stream(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self.closed = True


class BlockingCloseDecoder(FakeDecoder):
    close_started = threading.Event()
    release_close = threading.Event()

    def close(self) -> None:
        self.close_started.set()
        self.release_close.wait(5.0)
        super().close()


class FakeBaseCamera:
    def __init__(self, frame: CameraFrame):
        self.frame = frame
        self.reports: list[tuple[int, int]] = []
        self.config = type("Config", (), {"source": "webcam"})()
        self.running = False
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.running = True
        self.starts += 1

    def stop(self) -> None:
        self.running = False
        self.stops += 1

    def latest(self):
        return self.frame if self.running else None

    def stats(self) -> CameraStats:
        return CameraStats(
            running=self.running,
            opened=self.running,
            fps=60.0,
            frame_ms=2.0,
            width=self.frame.width,
            height=self.frame.height,
            frames=10,
            source="webcam",
        )

    def report_marker_detection(self, detected: int, visible: int) -> None:
        self.reports.append((detected, visible))


class FakePhoneCamera:
    def __init__(
        self,
        frame: CameraFrame,
        fov: float = 0.0,
        camera_key: str = "",
    ):
        self.frame = frame
        self.connected = True
        self.fov = fov
        self.camera_key_value = camera_key

    def camera_key(self) -> str:
        return self.camera_key_value

    def camera_name(self) -> str:
        return "Fake phone camera"

    def frame_if_active(self, timeout=None):
        return self.frame if self.connected else None

    def horizontal_fov(self) -> float:
        return self.fov

    def stats(self) -> CameraStats:
        return CameraStats(
            running=True,
            opened=True,
            fps=120.0,
            frame_ms=3.0,
            width=self.frame.width,
            height=self.frame.height,
            frames=100,
            source="phone",
            phone_connected=True,
            phone_active=True,
            dropped_frames=4,
        )

    def connected_value(self) -> bool:
        return self.connected


def make_frame(value: int, source: str) -> CameraFrame:
    image = np.full((4, 6, 3), value, dtype=np.uint8)
    return CameraFrame(
        image=image,
        timestamp=time.monotonic(),
        sequence=1,
        width=6,
        height=4,
        source=source,
    )


def test_camera_frame_roundtrip_and_header_size():
    payload = b"\x00\x00\x00\x01\x65payload"
    packet = pack_camera_frame(7, 12.5, 1280, 720, payload, keyframe=True)
    assert len(packet) == CAMERA_HEADER_SIZE + len(payload)
    sequence, timestamp, width, height, body, keyframe = parse_camera_frame(packet)
    assert sequence == 7
    assert timestamp == pytest.approx(12.5)
    assert (width, height) == (1280, 720)
    assert body == payload
    assert keyframe


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda data: data[:10], "shorter"),
        (lambda data: b"XVRC" + data[4:], "magic"),
        (lambda data: data[:4] + b"\x02" + data[5:], "version"),
        (lambda data: data[:5] + b"\x31" + data[6:], "type"),
        (lambda data: data[:20] + b"\x00\x00\x00\x00" + data[24:], "dimensions"),
    ],
)
def test_camera_frame_rejects_malformed_packets(mutate, message):
    packet = pack_camera_frame(1, 0.0, 1280, 720, b"data")
    with pytest.raises(ValueError, match=message):
        parse_camera_frame(mutate(packet))


@pytest.mark.parametrize("bad_timestamp", [float("nan"), float("inf"), -float("inf")])
def test_camera_frame_rejects_non_finite_timestamp(bad_timestamp):
    packet = bytearray(pack_camera_frame(1, 12.5, 1280, 720, b"data"))
    struct.pack_into("<d", packet, 12, bad_timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        parse_camera_frame(bytes(packet))


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 720), (1280, 0), (-1, 720), (15, 16), (7681, 720), (1280, 4321)],
)
def test_pack_camera_frame_rejects_invalid_dimensions(width, height):
    with pytest.raises(ValueError, match="camera dimensions"):
        pack_camera_frame(1, 1.0, width, height, b"data")


@pytest.mark.parametrize("bad_timestamp", [math.nan, math.inf, -math.inf])
def test_pack_camera_frame_rejects_non_finite_timestamp(bad_timestamp):
    with pytest.raises(ValueError, match="timestamp"):
        pack_camera_frame(1, bad_timestamp, 1280, 720, b"data")


def test_receiver_authenticates_and_decodes_camera_frames(monkeypatch):
    from openvrcardboard.pairing import TokenRegistry

    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    config = PhoneConfig(
        camera_enabled=True,
        camera_port=0,
        camera_bitrate_mbps=55.0,
    )
    receiver = PhoneCameraReceiver(
        config,
        host="127.0.0.1",
        token_registry=TokenRegistry(["shared-token"]),
    )
    try:
        receiver.start()
        port = receiver.local_port
        assert port > 0
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.client import connect

        with connect(
            f"ws://127.0.0.1:{port}/camera?token=wrong",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as rejected:
            try:
                message = json.loads(rejected.recv(timeout=2.0))
            except ConnectionClosed:
                message = {"type": "error"}
            assert message["type"] == "error"

        with connect(
            f"ws://127.0.0.1:{port}/camera?token=shared-token",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as connection:
            welcome = json.loads(connection.recv(timeout=2.0))
            assert welcome["type"] == "camera_welcome"
            assert welcome["bitrate_mbps"] == pytest.approx(55.0)

            # A malformed hello must not tear down the session before the
            # phone retries the handshake.
            connection.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": "wide",
                        "height": None,
                        "fps": "fast",
                        "hfov_deg": "wide",
                    }
                )
            )
            connection.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": 1280,
                        "height": 720,
                        "fps": 120,
                        "hfov_deg": 10**400,
                    }
                )
            )
            connection.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": 1280,
                        "height": 720,
                        "fps": 120,
                        "codec": "h264",
                        "hfov_deg": 66.5,
                        "device": "Test Phone",
                        "camera_id": "0",
                        "camera_name": "Test Phone rear camera",
                    }
                )
            )
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                status = receiver.status()
                if (
                    status["info"].get("fps") == 120
                    and status["info"].get("hfov_deg") == 66.5
                    and status["camera_key"] == "phone:Test Phone:0"
                ):
                    break
                time.sleep(0.02)
            assert status["info"]["fps"] == 120
            assert receiver.horizontal_fov() == pytest.approx(66.5)
            assert receiver.camera_id() == "0"
            assert receiver.camera_key() == "phone:Test Phone:0"
            assert receiver.camera_name() == "Test Phone rear camera"
            assert status["camera_key"] == "phone:Test Phone:0"

            packet = pack_camera_frame(
                1, 12.5, 1280, 720, b"\x00\x00\x00\x01\x65frame", keyframe=True
            )
            connection.send(packet)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not FakeDecoder.instances:
                time.sleep(0.02)
            assert FakeDecoder.instances
            decoder = FakeDecoder.instances[0]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not decoder.feeds:
                time.sleep(0.02)
            assert decoder.feeds == [(b"\x00\x00\x00\x01\x65frame", True)]
            assert receiver.connected()
            assert receiver.status()["connected"]
    finally:
        receiver.stop()


def _wait_for(predicate, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    return predicate()


def test_camera_router_start_and_stop_are_serialized(monkeypatch):
    from types import SimpleNamespace

    from openvrcardboard import camera as camera_module

    real_thread = threading.Thread
    base = FakeBaseCamera(make_frame(10, "webcam"))
    router = CameraRouter(base)
    start_entered = threading.Event()
    release_start = threading.Event()

    class DelayedThread:
        def __init__(self, target=None, name=None, daemon=None):
            self.target = target
            self.started = False
            self.joins = []

        def start(self):
            start_entered.set()
            assert release_start.wait(2.0)
            self.started = True

        def is_alive(self):
            return self.started

        def join(self, timeout=None):
            if not self.started:
                raise RuntimeError("cannot join thread before it is started")
            self.joins.append(timeout)

    threads = []

    class Factory(DelayedThread):
        def __init__(self, target=None, name=None, daemon=None):
            super().__init__(target=target, name=name, daemon=daemon)
            threads.append(self)

    monkeypatch.setattr(
        camera_module,
        "threading",
        SimpleNamespace(
            Thread=Factory,
            Event=threading.Event,
            Lock=threading.Lock,
            RLock=threading.RLock,
            current_thread=threading.current_thread,
        ),
    )
    start_errors = []
    starter = real_thread(
        target=lambda: _capture_error(router.start, start_errors), daemon=True
    )
    starter.start()
    assert start_entered.wait(2.0)
    stop_errors = []
    stopper = real_thread(
        target=lambda: _capture_error(router.stop, stop_errors), daemon=True
    )
    stopper.start()
    time.sleep(0.05)
    # stop() must not join the unstarted router thread or clear the running
    # start state's stop flag while start() is still establishing it.
    assert stopper.is_alive()
    release_start.set()
    starter.join(2.0)
    stopper.join(2.0)
    assert not starter.is_alive()
    assert not stopper.is_alive()
    assert start_errors == []
    assert stop_errors == []
    assert len(threads) == 1
    assert threads[0].started
    assert threads[0].joins == [3.0]
    assert not router.running
    assert router._stop.is_set()
    assert not base.running


def _capture_error(callback, errors):
    try:
        callback()
    except BaseException as exc:
        errors.append(exc)


def test_camera_router_releases_local_camera_and_reopens_it():
    local = make_frame(10, "webcam")
    phone = make_frame(200, "phone")
    base = FakeBaseCamera(local)
    phone_camera = FakePhoneCamera(phone)
    router = CameraRouter(base, phone_camera, timeout_s=0.5)

    try:
        router.start()
        # A phone that is already streaming must not open the local camera.
        frame = router.latest()
        assert frame is phone
        assert router.phone_active()
        assert _wait_for(lambda: not base.running)
        assert base.starts == 0

        phone_camera.connected = False
        frame = _wait_for(router.latest)
        assert frame is local
        assert not router.phone_active()
        assert _wait_for(lambda: base.starts == 1)
        assert base.running

        phone_camera.connected = True
        frame = router.latest()
        assert frame is phone
        assert _wait_for(lambda: not base.running)
        assert base.stops == 1

        copied = router.latest_copy()
        assert copied is not None and copied is not phone
        copied.image[0, 0, 0] = 99
        assert phone.image[0, 0, 0] == 200
    finally:
        router.stop()
    assert not base.running


def test_camera_router_does_not_return_stale_local_frame_while_reopening():
    local = make_frame(10, "webcam")
    phone = make_frame(200, "phone")
    start_entered = threading.Event()
    release_start = threading.Event()

    class StaleBaseCamera(FakeBaseCamera):
        def start(self):
            start_entered.set()
            release_start.wait(2.0)
            super().start()

        def latest(self):
            return self.frame

    base = StaleBaseCamera(local)
    phone_camera = FakePhoneCamera(phone)
    router = CameraRouter(base, phone_camera, timeout_s=0.5)
    try:
        router.start()
        assert router.latest() is phone
        assert _wait_for(lambda: not base.running)
        phone_camera.connected = False
        assert router.latest() is None
        assert not router.phone_active()
        assert start_entered.wait(2.0)
        assert not base.running
        release_start.set()
        assert _wait_for(lambda: base.running)
        assert _wait_for(router.latest) is local
    finally:
        release_start.set()
        router.stop()
    assert not base.running


def test_camera_router_stats_and_marker_reporting():
    local = make_frame(10, "webcam")
    phone = make_frame(200, "phone")
    base = FakeBaseCamera(local)
    phone_camera = FakePhoneCamera(phone)
    router = CameraRouter(base, phone_camera)

    try:
        router.start()
        router.latest()
        stats = router.stats()
        assert stats.source == "phone"
        assert stats.phone_active
        assert stats.dropped_frames == 4
        router.report_marker_detection(5, 10)
        assert base.reports == []

        phone_camera.connected = False
        assert _wait_for(router.latest) is local
        stats = router.stats()
        assert stats.source == "webcam"
        assert not stats.phone_active
        assert not stats.phone_connected
        router.report_marker_detection(3, 10)
        assert base.reports == [(3, 10)]
    finally:
        router.stop()


def test_text_ping_replies_on_originating_connection_and_validates_session():
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )

    class RecordingConnection:
        def __init__(self):
            self.sent: list[dict] = []

        def send(self, message: str) -> None:
            self.sent.append(json.loads(message))

    sender = RecordingConnection()
    replacement = RecordingConnection()
    with receiver._client_lock:
        receiver._connection = replacement
    receiver._active_session = 2
    receiver._handle_text(
        json.dumps({"type": "ping", "t": 1.5}), sender, session=2
    )
    assert sender.sent == [{"type": "pong", "t": 1.5}]
    assert replacement.sent == []
    receiver._handle_text(
        json.dumps({"type": "ping", "t": 2.5}), sender, session=1
    )
    assert sender.sent == [{"type": "pong", "t": 1.5}]
    assert replacement.sent == []


def test_receiver_replacement_keeps_new_connection_and_decoder(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    config = PhoneConfig(camera_enabled=True, camera_port=0)
    receiver = PhoneCameraReceiver(config, host="127.0.0.1")
    try:
        receiver.start()
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.client import connect

        url = f"ws://127.0.0.1:{receiver.local_port}/camera"
        with connect(url, open_timeout=5.0, close_timeout=2.0) as first:
            assert json.loads(first.recv(timeout=2.0))["type"] == "camera_welcome"
            first.send(json.dumps({"type": "camera_hello", "width": 1280, "height": 720, "fps": 120}))
            first.send(pack_camera_frame(1, 1.0, 1280, 720, b"\x00\x00\x01\x65one", True))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not FakeDecoder.instances:
                time.sleep(0.02)
            decoder = FakeDecoder.instances[0]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and len(decoder.feeds) < 1:
                time.sleep(0.02)

            with connect(url, open_timeout=5.0, close_timeout=2.0) as second:
                assert json.loads(second.recv(timeout=2.0))["type"] == "camera_welcome"
                second.send(json.dumps({"type": "camera_hello", "width": 1280, "height": 720, "fps": 90}))
                second.send(pack_camera_frame(3, 2.0, 1280, 720, b"\x00\x00\x01\x65two", True))
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and len(decoder.feeds) < 2:
                    time.sleep(0.02)
                assert [keyframe for _, keyframe in decoder.feeds] == [True, True]

                # The replaced client's handler must not tear down the new
                # session when its socket finally unwinds.
                try:
                    first.recv(timeout=2.0)
                except (ConnectionClosed, TimeoutError):
                    pass
                first.close()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if receiver.status()["info"].get("fps") == 90:
                        break
                    time.sleep(0.02)
                assert receiver.connected()
                assert not decoder.closed
                assert decoder.reset_calls == 1
                assert receiver.status()["info"]["fps"] == 90

                second.send(pack_camera_frame(4, 3.0, 1280, 720, b"\x00\x00\x01\x65three", True))
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and len(decoder.feeds) < 3:
                    time.sleep(0.02)
                assert len(decoder.feeds) == 3
    finally:
        receiver.stop()


def test_old_connection_cleanup_cannot_clobber_replacement_session(monkeypatch):
    FakeDecoder.instances.clear()
    BlockingCloseDecoder.close_started.clear()
    BlockingCloseDecoder.release_close.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", BlockingCloseDecoder)
    config = PhoneConfig(camera_enabled=True, camera_port=0)
    receiver = PhoneCameraReceiver(config, host="127.0.0.1")
    try:
        receiver.start()
        from websockets.sync.client import connect

        url = f"ws://127.0.0.1:{receiver.local_port}/camera"
        with connect(url, open_timeout=5.0, close_timeout=2.0) as first:
            assert json.loads(first.recv(timeout=2.0))["type"] == "camera_welcome"
            first.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": 1280,
                        "height": 720,
                        "fps": 120,
                        "camera_id": "0",
                    }
                )
            )
            first.send(pack_camera_frame(1, 1.0, 1280, 720, b"\x00\x00\x01\x65one", True))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not FakeDecoder.instances:
                time.sleep(0.02)
            assert FakeDecoder.instances

            # Drop the first phone socket abruptly. Its handler enters the
            # cleanup path and blocks closing the old decoder.
            first.close_socket()
            assert BlockingCloseDecoder.close_started.wait(2.0)

            # The phone reconnects with another camera while that cleanup is
            # still blocked; the stale cleanup must not clear the new session.
            with connect(url, open_timeout=5.0, close_timeout=2.0) as second:
                assert json.loads(second.recv(timeout=2.0))["type"] == "camera_welcome"
                second.send(
                    json.dumps(
                        {
                            "type": "camera_hello",
                            "width": 1280,
                            "height": 720,
                            "fps": 120,
                            "camera_id": "1",
                            "camera_name": "Test front camera",
                        }
                    )
                )
                second.send(pack_camera_frame(2, 2.0, 1280, 720, b"\x00\x00\x01\x65two", True))
                assert _wait_for(
                    lambda: receiver.status()["info"].get("camera_id") == "1"
                )
                assert receiver.status()["connected"]
                assert receiver.connected()

                BlockingCloseDecoder.release_close.set()
                time.sleep(0.2)
                assert receiver.status()["connected"]
                assert receiver.connected()
                assert receiver.status()["camera_id"] == "1"
                assert receiver.camera_name() == "Test front camera"

                # Frames on the replacement session still reach its decoder
                # after the old handler has finished unwinding.
                second.send(pack_camera_frame(3, 3.0, 1280, 720, b"\x00\x00\x01\x65three", True))
                assert len(FakeDecoder.instances) >= 2
                replacement = FakeDecoder.instances[-1]
                assert _wait_for(lambda: len(replacement.feeds) >= 2)
    finally:
        BlockingCloseDecoder.release_close.set()
        receiver.stop()


def test_receiver_replaces_a_failed_decoder_on_the_next_frame(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    config = PhoneConfig(camera_enabled=True, camera_port=0)
    receiver = PhoneCameraReceiver(config, host="127.0.0.1")
    try:
        receiver.start()
        from websockets.sync.client import connect

        url = f"ws://127.0.0.1:{receiver.local_port}/camera"
        with connect(url, open_timeout=5.0, close_timeout=2.0) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "camera_welcome"
            connection.send(json.dumps({"type": "camera_hello", "width": 1280, "height": 720}))
            connection.send(pack_camera_frame(1, 1.0, 1280, 720, b"\x00\x00\x01\x65one", True))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not FakeDecoder.instances:
                time.sleep(0.02)
            assert len(FakeDecoder.instances) == 1
            first = FakeDecoder.instances[0]

            # A decoder thread reports the failure and must not close the
            # decoder from inside its own callbacks.
            first.failed = True
            first.on_error("ffmpeg stopped producing frames")
            # Closing here would join the decoder's own threads and deadlock.
            assert not first.closed

            connection.send(pack_camera_frame(2, 2.0, 1280, 720, b"\x00\x00\x01\x65two", True))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and len(FakeDecoder.instances) < 2:
                time.sleep(0.02)
            assert first.closed
            assert len(FakeDecoder.instances) == 2
            second = FakeDecoder.instances[1]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not second.feeds:
                time.sleep(0.02)
            assert second.feeds == [(b"\x00\x00\x01\x65two", True)]
    finally:
        receiver.stop()


def test_tracking_worker_uses_reported_phone_intrinsics():
    from openvrcardboard.calibration import CameraModel

    local = make_frame(10, "webcam")
    phone_frame = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="phone",
    )
    local_model = CameraModel.estimate(1920, 1080, 60.0)
    phone_camera = FakePhoneCamera(make_frame(200, "phone"), fov=70.0)
    worker = TrackingWorker(
        SharedState(),
        AppConfig(),
        local_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=FakeBaseCamera(local),
        phone_camera=phone_camera,
    )
    try:
        phone_model = worker._camera_model(phone_frame)
        assert (phone_model.width, phone_model.height) == (1280, 720)
        assert phone_model.fx == pytest.approx(
            (1280 * 0.5) / np.tan(np.radians(70.0) * 0.5)
        )
        local_scaled = worker._camera_model(local)
        assert (local_scaled.width, local_scaled.height) == (local.width, local.height)
        assert local_scaled.fx == pytest.approx(
            local_model.fx * local.width / local_model.width
        )
        assert worker._camera_model(local) is local_scaled
        assert worker._camera_model(phone_frame) is phone_model
    finally:
        worker.stop()


def test_tracking_worker_uses_default_calibration_for_unreported_phone_fov():
    from openvrcardboard.calibration import CameraModel

    local = make_frame(10, "webcam")
    phone_frame = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="phone",
    )
    config = AppConfig()
    config.camera.horizontal_fov_deg = 65.0
    # A laptop calibration must never leak into an uncalibrated phone.
    local_model = CameraModel.estimate(1920, 1080, 90.0)
    phone_camera = FakePhoneCamera(make_frame(200, "phone"), fov=0.0)
    worker = TrackingWorker(
        SharedState(),
        config,
        local_model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=FakeBaseCamera(local),
        phone_camera=phone_camera,
    )
    try:
        phone_model = worker._camera_model(phone_frame)
        expected_fx = (1280 * 0.5) / np.tan(np.radians(65.0) * 0.5)
        assert phone_model.fx == pytest.approx(expected_fx)
        assert phone_model.fy == pytest.approx(expected_fx)
        assert phone_model.cx == pytest.approx(640.0)
        assert phone_model.cy == pytest.approx(360.0)
    finally:
        worker.stop()


def test_tracking_worker_scales_local_intrinsics_to_fallback_resolution():
    from openvrcardboard.calibration import CameraModel

    local = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="webcam",
    )
    configured = CameraModel.estimate(1920, 1080, 60.0)
    worker = TrackingWorker(
        SharedState(),
        AppConfig(),
        configured,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=FakeBaseCamera(local),
    )
    try:
        model = worker._camera_model(local)
        assert (model.width, model.height) == (1280, 720)
        assert model.fx == pytest.approx(configured.fx * 2.0 / 3.0)
        assert model.fy == pytest.approx(configured.fy * 2.0 / 3.0)
        assert model.cx == pytest.approx(640.0)
        assert model.cy == pytest.approx(360.0)
        assert worker._camera_model(local) is model
        matching = CameraFrame(
            image=np.zeros((1080, 1920, 3), dtype=np.uint8),
            timestamp=time.monotonic(),
            sequence=2,
            width=1920,
            height=1080,
            source="webcam",
        )
        assert worker._camera_model(matching) is configured
    finally:
        worker.stop()


def test_tracking_worker_prefers_stored_phone_calibration(tmp_path):
    from openvrcardboard.calibration import (
        CameraCalibrationStore,
        CameraModel,
    )

    local = make_frame(10, "webcam")
    phone_frame = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="phone",
    )
    store = CameraCalibrationStore(tmp_path / "phone_calibrations.json")
    store.save(
        "phone:Test Phone:0",
        CameraModel(1280, 720, 1010.0, 1020.0, 650.0, 370.0),
        "Test Phone rear camera",
    )
    phone_camera = FakePhoneCamera(
        make_frame(200, "phone"),
        fov=70.0,
        camera_key="phone:Test Phone:0",
    )
    worker = TrackingWorker(
        SharedState(),
        AppConfig(),
        CameraModel.estimate(1920, 1080, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=FakeBaseCamera(local),
        phone_camera=phone_camera,
        phone_calibrations=store,
    )
    try:
        model = worker._camera_model(phone_frame)
        assert model.fx == pytest.approx(1010.0)
        assert model.fy == pytest.approx(1020.0)
        assert model.cx == pytest.approx(650.0)
        assert model.cy == pytest.approx(370.0)
    finally:
        worker.stop()


def test_tracking_worker_caches_phone_calibration_lookups(tmp_path, monkeypatch):
    from openvrcardboard.calibration import (
        CameraCalibrationStore,
        CameraModel,
    )

    local = make_frame(10, "webcam")
    phone_frame = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="phone",
    )
    store = CameraCalibrationStore(tmp_path / "phone_calibrations.json")
    store.save(
        "phone:Cache:0",
        CameraModel(1280, 720, 1010.0, 1020.0, 650.0, 370.0),
    )
    lookups: list[tuple] = []
    original_get = store.get

    def counted_get(camera_key, width, height):
        lookups.append((camera_key, width, height))
        return original_get(camera_key, width, height)

    monkeypatch.setattr(store, "get", counted_get)
    phone_camera = FakePhoneCamera(
        make_frame(200, "phone"),
        fov=70.0,
        camera_key="phone:Cache:0",
    )
    worker = TrackingWorker(
        SharedState(),
        AppConfig(),
        CameraModel.estimate(1920, 1080, 60.0),
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=FakeBaseCamera(local),
        phone_camera=phone_camera,
        phone_calibrations=store,
    )
    try:
        first = worker._camera_model(phone_frame)
        assert worker._camera_model(phone_frame) is first
        assert lookups == [("phone:Cache:0", 1280, 720)]

        store.save(
            "phone:Cache:0",
            CameraModel(1280, 720, 1110.0, 1120.0, 650.0, 370.0),
        )
        updated = worker._camera_model(phone_frame)
        assert updated is not first
        assert updated.fx == pytest.approx(1110.0)
        assert len(lookups) == 2

        phone_camera.camera_key_value = "phone:Missing:0"
        missing_first = worker._camera_model(phone_frame)
        assert worker._camera_model(phone_frame) is missing_first
        assert len(lookups) == 3
        assert missing_first.fx == pytest.approx(
            (1280 * 0.5) / np.tan(np.radians(70.0) * 0.5)
        )
    finally:
        worker.stop()


def test_h264_decoder_decodes_an_annex_b_stream():
    import subprocess

    from openvrcardboard.gpu import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg is not available")
    try:
        encoded = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=0.2:size=160x90:rate=10",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-x264-params",
                "keyint=1",
                "-f",
                "h264",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        pytest.skip("this ffmpeg build cannot encode a test H.264 stream")
    if not encoded:
        pytest.skip("ffmpeg produced an empty test stream")

    frames: list[np.ndarray] = []
    errors: list[str] = []
    decoder = phone_camera._H264Decoder(
        160,
        90,
        lambda image, _elapsed: frames.append(image.copy()),
        on_error=errors.append,
    )
    try:
        # A bare stream ends after its last NAL, so the H.264 parser cannot
        # know the final access unit is complete until the next start code.
        # Live streams get that from the following frame; the test repeats the
        # short clip so ffmpeg sees a continuous Annex-B stream (and enough
        # data to finish its probe) before stdin is closed.
        decoder.feed((encoded + b"\x00\x00\x00\x01") * 40, keyframe=True)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not frames and not errors:
            time.sleep(0.02)
        assert not errors
        assert frames
        assert frames[0].shape == (90, 160, 3)
        assert decoder.frames >= 1
    finally:
        decoder.close()


def test_h264_decoder_cleans_up_ffmpeg_when_thread_start_fails(monkeypatch):
    class FakeStream:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self):
            self.stdin = FakeStream()
            self.stdout = FakeStream()
            self.stderr = FakeStream()
            self.killed = False
            self.waited = False

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.waited = True
            return 0

    process = FakeProcess()
    real_thread = threading.Thread
    started: list[threading.Thread] = []
    start_count = 0

    class FailingThread:
        def __init__(self, *args, **kwargs):
            self._inner = real_thread(*args, **kwargs)

        def start(self):
            nonlocal start_count
            start_count += 1
            if start_count == 2:
                raise RuntimeError("could not start thread")
            self._inner.start()
            started.append(self)

        def is_alive(self):
            return self._inner.is_alive()

        def join(self, timeout=None):
            self._inner.join(timeout)

    monkeypatch.setattr(phone_camera, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        phone_camera.subprocess, "Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(threading, "Thread", FailingThread)
    with pytest.raises(RuntimeError, match="could not start thread"):
        phone_camera._H264Decoder(4, 4, lambda *_args: None)

    assert process.killed
    assert process.waited
    assert process.stdin.closed
    assert process.stdout.closed
    assert process.stderr.closed
    assert len(started) == 1
    assert not started[0].is_alive()


def test_h264_decoder_survives_closed_ffmpeg_streams():
    import queue
    from types import SimpleNamespace

    class ClosedStdin:
        def write(self, _data):
            raise ValueError("I/O operation on closed file")

    class ClosedStderr:
        def readline(self):
            raise ValueError("I/O operation on closed file")

    def bare_decoder(process):
        decoder = phone_camera._H264Decoder.__new__(phone_camera._H264Decoder)
        decoder._stop = threading.Event()
        decoder._queue = queue.Queue()
        decoder._process = process
        decoder._error = ""
        decoder._failed = False
        decoder.on_error = errors.append
        return decoder

    errors: list[str] = []
    decoder = bare_decoder(SimpleNamespace(stdin=ClosedStdin()))
    decoder._queue.put((b"frame", True))
    decoder._write_loop()
    assert decoder.failed
    assert errors and "ffmpeg input closed" in errors[0]

    errors.clear()
    decoder = bare_decoder(SimpleNamespace(stderr=ClosedStderr()))
    decoder._stderr_loop()
    assert not decoder.failed


def test_h264_decoder_reset_stream_drops_queued_frames_until_keyframe():
    import queue

    decoder = phone_camera._H264Decoder.__new__(phone_camera._H264Decoder)
    decoder._stop = threading.Event()
    decoder._lock = threading.Lock()
    decoder._queue = queue.Queue(8)
    decoder._waiting_keyframe = False
    decoder._last_keyframe_request = 0.0
    decoder.on_keyframe_request = lambda: None
    decoder.dropped = 0
    decoder.feed(b"old-key", True)
    decoder.feed(b"old-delta", False)
    assert decoder._queue.qsize() == 2

    decoder.reset_stream()
    assert decoder._queue.empty()
    assert decoder._waiting_keyframe
    decoder.feed(b"stale-delta", False)
    assert decoder.dropped == 1
    assert decoder._queue.empty()
    decoder.feed(b"new-key", True)
    assert decoder._queue.qsize() == 1
    assert not decoder._waiting_keyframe


def test_h264_decoder_drops_decoded_frames_across_stream_reset():
    import queue
    from types import SimpleNamespace

    frame_bytes = 4 * 6 * 3
    payloads = [bytes([index + 1]) * frame_bytes for index in range(4)]

    class FakeStdout:
        def __init__(self):
            self.calls = 0

        def readinto(self, buffer):
            index = self.calls
            self.calls += 1
            if index == 1:
                decoder.reset_stream()
            elif index == 3:
                decoder.feed(b"new-key", True)
            payload = payloads[index]
            buffer[:] = payload
            return len(payload)

    received = []
    decoder = phone_camera._H264Decoder.__new__(phone_camera._H264Decoder)
    decoder.width = 4
    decoder.height = 6
    decoder._stop = threading.Event()
    decoder._lock = threading.RLock()
    decoder._generation = 0
    decoder._stream_reset_pending = False
    decoder._queue = queue.Queue(maxsize=8)
    decoder._waiting_keyframe = False
    decoder._last_keyframe_request = 0.0
    decoder.dropped = 0
    decoder.frames = 0
    decoder._error = ""
    decoder._failed = False
    decoder.on_keyframe_request = None
    decoder.on_error = None
    decoder._process = SimpleNamespace(stdout=FakeStdout())

    def on_frame(image, _elapsed_ms):
        received.append(int(image[0, 0, 0]))
        if len(received) == 2:
            decoder._stop.set()

    decoder.on_frame = on_frame
    decoder._read_loop()
    assert received == [1, 4]
    assert decoder.frames == 2


def test_h264_decoder_overflow_keeps_keyframe_and_requests_when_missing():
    import queue

    decoder = phone_camera._H264Decoder.__new__(phone_camera._H264Decoder)
    decoder._stop = threading.Event()
    decoder._lock = threading.Lock()
    decoder._queue = queue.Queue(maxsize=2)
    decoder._waiting_keyframe = False
    decoder._last_keyframe_request = 0.0
    requests: list[float] = []
    decoder.on_keyframe_request = lambda: requests.append(time.monotonic())
    decoder.dropped = 0

    decoder.feed(b"old-key", True)
    decoder.feed(b"old-delta", False)
    decoder.feed(b"new-key", True)
    assert decoder._queue.qsize() == 1
    assert decoder._queue.get_nowait() == (b"new-key", True)
    assert decoder.dropped == 2
    assert not decoder._waiting_keyframe
    assert not requests

    decoder.feed(b"delta-0", False)
    decoder.feed(b"delta-1", False)
    decoder.feed(b"delta-2", False)
    assert decoder._queue.empty()
    assert decoder._waiting_keyframe
    assert decoder.dropped == 5
    assert len(requests) == 1
    decoder.feed(b"stale-delta", False)
    assert decoder.dropped == 6


def test_capture_timestamp_mapping_removes_arrival_jitter_and_falls_back():
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    # First packet anchors the phone/desktop clock offset.
    assert receiver._map_capture_timestamp(100.0, 500.0) == pytest.approx(500.0)
    # The next frame arrived 25 ms late from the transport, but its mapped
    # timestamp follows the phone's 120 Hz capture cadence.
    mapped = receiver._map_capture_timestamp(100.008333, 500.033333)
    assert mapped == pytest.approx(500.008333)
    # A later packet with no extra delay establishes the better minimum and
    # keeps the mapped timestamp monotonic and aligned to capture time.
    mapped = receiver._map_capture_timestamp(100.016667, 500.016667)
    assert mapped == pytest.approx(500.016667)
    assert receiver._map_capture_timestamp(0.0, 500.03) is None
    assert receiver._map_capture_timestamp(float("nan"), 500.03) is None
    assert receiver._map_capture_timestamp(-1.0, 500.03) is None
    # A phone reboot/stream restart resets the PTS baseline cleanly.
    reset = receiver._map_capture_timestamp(5.0, 500.05)
    assert reset == pytest.approx(500.05)


def test_capture_timestamp_mapping_stays_strictly_monotonic_when_arrival_stalls():
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    first = receiver._map_capture_timestamp(100.0, 500.0)
    assert first == pytest.approx(500.0)
    # A duplicate PTS with the same arrival would otherwise clamp back to the
    # previous mapped timestamp (or earlier when arrival regresses).
    same_arrival = receiver._map_capture_timestamp(100.0, 500.0)
    assert same_arrival is not None
    assert same_arrival > first
    earlier_arrival = receiver._map_capture_timestamp(100.0, 499.99)
    assert earlier_arrival is not None
    assert earlier_arrival > same_arrival


def test_receiver_threads_capture_timestamp_to_timestamped_decoder(monkeypatch):
    class TimestampedFakeDecoder(FakeDecoder):
        supports_capture_timestamps = True

        def __init__(
            self,
            width,
            height,
            on_frame,
            on_error=None,
            on_keyframe_request=None,
            on_frame_timestamped=None,
        ):
            super().__init__(
                width,
                height,
                on_frame,
                on_error=on_error,
                on_keyframe_request=on_keyframe_request,
            )
            self.on_frame_timestamped = on_frame_timestamped
            self.capture_times = []

        def feed(self, data: bytes, keyframe: bool, capture_time=None) -> None:
            super().feed(data, keyframe)
            self.capture_times.append(capture_time)

    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", TimestampedFakeDecoder)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    receiver._accept_frames = True
    with receiver._lock:
        receiver._active_session = 1
    try:
        receiver._handle_binary(
            pack_camera_frame(1, 123.5, 16, 16, b"\x00\x00\x01\x65key", True),
            None,
            session=1,
        )
        assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
        decoder = FakeDecoder.instances[0]
        assert _wait_for(lambda: len(decoder.capture_times) == 1, timeout=2.0)
        capture_time = decoder.capture_times[0]
        assert capture_time is not None
        assert capture_time == pytest.approx(time.monotonic(), abs=1.0)
        assert decoder.on_frame_timestamped is not None

        image = np.zeros((4, 6, 3), dtype=np.uint8)
        decoder.on_frame_timestamped(image, 1.5, None, capture_time)
        frame = receiver.latest()
        assert frame is not None
        assert frame.timestamp == pytest.approx(capture_time)
        assert receiver.stats().timestamp_source == "phone_pts"

        # A frame without usable capture metadata keeps the arrival timestamp.
        before = time.monotonic()
        decoder.on_frame_timestamped(image, 1.5, None, None)
        frame = receiver.latest()
        assert frame is not None
        assert frame.timestamp >= before
        assert receiver.stats().timestamp_source == "arrival"
    finally:
        receiver.stop()


def test_stale_decoder_callback_cannot_publish_after_disconnect_or_stop(
    monkeypatch,
):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    receiver._accept_frames = True
    receiver._active_session = 1
    decoder = receiver._ensure_decoder(4, 6, session=1)
    assert isinstance(decoder, FakeDecoder)
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:] = 42
    decoder.on_frame(image, 1.0)
    assert receiver.latest() is not None
    assert receiver.stats().frames == 1

    # Disconnect invalidates publication before an in-flight callback returns.
    with receiver._lock:
        receiver._connected = False
        receiver._accept_frames = False
        receiver._frame = None
        receiver._pending.clear()
    late = np.full((4, 6, 3), 99, dtype=np.uint8)
    decoder.on_frame(late, 2.0)
    assert receiver.latest() is None
    assert receiver.wait_frame(0, timeout=0.01) is None
    assert receiver.stats().frames == 1
    assert receiver.stats().opened is False

    # stop() must also reject callbacks from a decoder detached by shutdown.
    with receiver._lock:
        receiver._connected = True
        receiver._accept_frames = True
        receiver._active_session = 2
        receiver._running = True
    decoder.on_frame(image, 3.0)
    assert receiver.stats().frames == 2
    receiver.stop()
    assert receiver.latest() is None
    decoder.on_frame(late, 4.0)
    assert receiver.latest() is None
    assert receiver.stats().frames == 2


def test_receiver_uses_paired_tokens_from_registry(monkeypatch):
    from openvrcardboard.pairing import TokenRegistry

    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    registry = TokenRegistry(["paired-token"])
    config = PhoneConfig(
        camera_enabled=True,
        camera_port=0,
        camera_bitrate_mbps=55.0,
    )
    receiver = PhoneCameraReceiver(
        config, host="127.0.0.1", token_registry=registry
    )
    try:
        receiver.start()
        port = receiver.local_port
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.client import connect

        with connect(
            f"ws://127.0.0.1:{port}/camera?token=unpaired-token",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as rejected:
            try:
                message = json.loads(rejected.recv(timeout=2.0))
            except ConnectionClosed:
                message = {"type": "error"}
            assert message["type"] == "error"

        with connect(
            f"ws://127.0.0.1:{port}/camera?token=paired-token",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as connection:
            welcome = json.loads(connection.recv(timeout=2.0))
            assert welcome["type"] == "camera_welcome"

        # New pairings added to the live registry are accepted without a
        # restart.
        registry.update(["paired-token", "second-paired-token"])
        with connect(
            f"ws://127.0.0.1:{port}/camera?token=second-paired-token",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as second:
            welcome = json.loads(second.recv(timeout=2.0))
            assert welcome["type"] == "camera_welcome"
    finally:
        receiver.stop()


def test_binary_frame_feed_is_serialized_with_decoder_session_lock(monkeypatch):
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._active_session = 1
    observed = {}

    class LockCheckingDecoder(FakeDecoder):
        def feed(self, data: bytes, keyframe: bool) -> None:
            observed["lock_held"] = receiver._decoder_lock.locked()
            observed["session"] = receiver._active_session
            super().feed(data, keyframe)

    monkeypatch.setattr(phone_camera, "_H264Decoder", LockCheckingDecoder)
    packet = pack_camera_frame(1, 1.0, 1280, 720, b"\x00\x00\x01\x65", True)
    receiver._handle_binary(packet, None, session=1)
    assert observed == {"lock_held": True, "session": 1}
    assert FakeDecoder.instances
    assert FakeDecoder.instances[-1].feeds == [(b"\x00\x00\x01\x65", True)]

    # A stale session packet is dropped before it can reach the decoder.
    stale = pack_camera_frame(2, 2.0, 1280, 720, b"\x00\x00\x01\x65", True)
    receiver._active_session = 2
    receiver._handle_binary(stale, None, session=1)
    assert len(FakeDecoder.instances[-1].feeds) == 1


class WaitingFakeDecoder(FakeDecoder):
    """Fake decoder with the real keyframe-wait behaviour."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._waiting_keyframe = False

    def feed(self, data: bytes, keyframe: bool) -> None:
        if self._waiting_keyframe and not keyframe:
            self.dropped += 1
            if self.on_keyframe_request is not None:
                self.on_keyframe_request()
            return
        if keyframe:
            self._waiting_keyframe = False
        super().feed(data, keyframe)


def test_receiver_precreates_decoder_after_hello_without_keyframe_burst(
    monkeypatch,
):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", WaitingFakeDecoder)
    monkeypatch.setattr(phone_camera, "_KEYFRAME_REQUEST_INTERVAL_S", 5.0)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0),
        host="127.0.0.1",
    )
    requests: list[dict] = []
    monkeypatch.setattr(
        receiver, "_send_current_json", lambda payload: requests.append(payload)
    )
    try:
        receiver.start()
        from websockets.sync.client import connect

        with connect(
            f"ws://127.0.0.1:{receiver.local_port}/camera",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "camera_welcome"
            connection.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": 1280,
                        "height": 720,
                        "fps": 120,
                        "codec": "h264",
                        "camera_id": "0",
                    }
                )
            )
            assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
            decoder = FakeDecoder.instances[0]
            assert decoder._waiting_keyframe is True
            time.sleep(0.15)
            assert requests == []

            # A delta before the first IDR is dropped and asks for one
            # keyframe; a second delta inside the debounce window must not
            # duplicate it.
            connection.send(
                pack_camera_frame(1, 1.0, 1280, 720, b"\x00\x00\x01\x41one", False)
            )
            assert _wait_for(lambda: decoder.dropped == 1, timeout=2.0)
            assert _wait_for(lambda: len(requests) == 1, timeout=2.0)
            connection.send(
                pack_camera_frame(2, 2.0, 1280, 720, b"\x00\x00\x01\x41two", False)
            )
            assert _wait_for(lambda: decoder.dropped == 2, timeout=2.0)
            time.sleep(0.05)
            assert len(requests) == 1
            assert requests[0] == {"type": "camera_request_keyframe"}

            connection.send(
                pack_camera_frame(3, 3.0, 1280, 720, b"\x00\x00\x01\x65key", True)
            )
            assert _wait_for(lambda: len(decoder.feeds) == 1, timeout=2.0)
            assert decoder.feeds == [(b"\x00\x00\x01\x65key", True)]
            assert len(FakeDecoder.instances) == 1
    finally:
        receiver.stop()


def test_receiver_precreate_is_cancelled_by_the_first_frame(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    try:
        receiver._schedule_decoder_precreate(16, 16, 1)
        receiver._handle_binary(
            pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x65key", True),
            None,
            session=1,
        )
        assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
        time.sleep(0.25)
        assert len(FakeDecoder.instances) == 1
        assert receiver._decoder is FakeDecoder.instances[0]
        assert receiver._decoder_starting_size is None
    finally:
        receiver.stop()


def _failing_thread_factory(monkeypatch, fail_when):
    real_thread = threading.Thread

    class FailingThread:
        def __init__(self, *args, **kwargs):
            self._thread = real_thread(*args, **kwargs)

        def start(self):
            if fail_when():
                raise RuntimeError("cannot start decoder thread")
            self._thread.start()

        def is_alive(self):
            return self._thread.is_alive()

        def join(self, timeout=None):
            self._thread.join(timeout)

    monkeypatch.setattr(phone_camera.threading, "Thread", FailingThread)


def test_receiver_retries_decoder_spawn_after_thread_start_fails(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    fail = {"value": True}
    _failing_thread_factory(monkeypatch, lambda: fail["value"])
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    packet = pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x65key", True)
    try:
        receiver._handle_binary(packet, None, session=1)
        assert receiver._decoder is None
        assert receiver._decoder_starting_size is None
        assert receiver._decoder_starting_session == 0
        assert not receiver._decoder_pending
        assert "cannot start decoder thread" in receiver._last_error
        assert FakeDecoder.instances == []

        fail["value"] = False
        receiver._handle_binary(packet, None, session=1)
        assert _wait_for(lambda: receiver._decoder is not None, timeout=2.0)
        assert receiver._decoder is FakeDecoder.instances[0]
        assert receiver._decoder.feeds == [(b"\x00\x00\x01\x65key", True)]
    finally:
        fail["value"] = False
        receiver.stop()


def test_receiver_precreate_thread_start_failure_is_ignored(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    fail = {"value": True}
    _failing_thread_factory(monkeypatch, lambda: fail["value"])
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    try:
        receiver._schedule_decoder_precreate(16, 16, 1)
        assert receiver._decoder_precreate_cancel is None
        assert FakeDecoder.instances == []

        fail["value"] = False
        receiver._schedule_decoder_precreate(16, 16, 1)
        assert _wait_for(lambda: receiver._decoder is not None, timeout=2.0)
        assert receiver._decoder is FakeDecoder.instances[0]
        assert receiver._decoder_starting_size is None
    finally:
        fail["value"] = False
        receiver.stop()


def test_receiver_async_decoder_buffers_frames_during_cuda_warmup(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    monkeypatch.setattr(phone_camera, "_KEYFRAME_REQUEST_INTERVAL_S", 5.0)
    warmup = threading.Event()
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_STARTED", True)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_DONE", warmup)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    requests: list[dict] = []
    monkeypatch.setattr(
        receiver, "_send_current_json", lambda payload: requests.append(payload)
    )
    try:
        receiver._handle_binary(
            pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x41delta", False),
            None,
            session=1,
        )
        assert not FakeDecoder.instances
        assert receiver._decoder_warmup_pending
        assert receiver._predecode_dropped == 1
        assert requests == []

        receiver._handle_binary(
            pack_camera_frame(2, 2.0, 16, 16, b"\x00\x00\x01\x65key", True),
            None,
            session=1,
        )
        receiver._handle_binary(
            pack_camera_frame(3, 3.0, 16, 16, b"\x00\x00\x01\x41delta2", False),
            None,
            session=1,
        )
        assert not FakeDecoder.instances
        assert [keyframe for _payload, keyframe in receiver._decoder_pending] == [
            True,
            False,
        ]

        warmup.set()
        assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
        decoder = FakeDecoder.instances[0]
        assert _wait_for(lambda: len(decoder.feeds) == 2, timeout=2.0)
        assert decoder.feeds == [
            (b"\x00\x00\x01\x65key", True),
            (b"\x00\x00\x01\x41delta2", False),
        ]
        assert receiver._decoder is decoder
        assert receiver._decoder_starting_size is None
        assert receiver._predecode_dropped == 1
        time.sleep(0.05)
        assert requests == []
    finally:
        warmup.set()
        receiver.stop()


def test_receiver_requests_keyframe_after_warmup_when_buffer_is_empty(
    monkeypatch,
):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    monkeypatch.setattr(phone_camera, "_KEYFRAME_REQUEST_INTERVAL_S", 5.0)
    warmup = threading.Event()
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_STARTED", True)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_DONE", warmup)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    requests: list[dict] = []
    monkeypatch.setattr(
        receiver, "_send_current_json", lambda payload: requests.append(payload)
    )
    try:
        receiver._handle_binary(
            pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x41delta", False),
            None,
            session=1,
        )
        assert receiver._predecode_dropped == 1
        # No keyframe request bursts while the cold warmup is still running.
        assert requests == []
        warmup.set()
        assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
        assert _wait_for(lambda: len(requests) == 1, timeout=2.0)
        decoder = FakeDecoder.instances[0]
        assert decoder._waiting_keyframe is True
        time.sleep(0.05)
        assert len(requests) == 1
        assert requests[0] == {"type": "camera_request_keyframe"}
        assert receiver._decoder is decoder
    finally:
        warmup.set()
        receiver.stop()


def test_receiver_predecode_overflow_keeps_incoming_keyframe(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    monkeypatch.setattr(phone_camera, "_KEYFRAME_REQUEST_INTERVAL_S", 5.0)
    warmup = threading.Event()
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_STARTED", True)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_DONE", warmup)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    requests: list[dict] = []
    monkeypatch.setattr(
        receiver, "_send_current_json", lambda payload: requests.append(payload)
    )
    try:
        receiver._handle_binary(
            pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x65key1", True),
            None,
            session=1,
        )
        assert len(receiver._decoder_pending) == 1
        depth = phone_camera._CUDA_QUEUE_DEPTH
        for index in range(depth):
            receiver._handle_binary(
                pack_camera_frame(
                    index + 2,
                    float(index + 2),
                    16,
                    16,
                    f"\x00\x00\x01\x41delta-{index}".encode(),
                    False,
                ),
                None,
                session=1,
            )
        assert receiver._predecode_dropped == depth + 1
        assert not receiver._decoder_pending
        assert receiver._decoder_pending_waiting
        assert requests == []

        new_key = b"\x00\x00\x01\x65key2"
        receiver._handle_binary(
            pack_camera_frame(999, 99.0, 16, 16, new_key, True),
            None,
            session=1,
        )
        assert [payload for payload, _key in receiver._decoder_pending] == [
            new_key
        ]
        warmup.set()
        assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
        decoder = FakeDecoder.instances[0]
        assert _wait_for(lambda: len(decoder.feeds) == 1, timeout=2.0)
        assert decoder.feeds == [(new_key, True)]
        assert receiver._predecode_dropped == depth + 1
        assert requests == []
    finally:
        warmup.set()
        receiver.stop()


def test_receiver_discards_async_decoder_when_session_is_replaced(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    monkeypatch.setattr(phone_camera, "_KEYFRAME_REQUEST_INTERVAL_S", 5.0)
    warmup = threading.Event()
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_STARTED", True)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_DONE", warmup)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    try:
        receiver._handle_binary(
            pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x65old-key", True),
            None,
            session=1,
        )
        assert receiver._decoder_starting_session == 1
        with receiver._lock:
            receiver._active_session = 2
        warmup.set()
        assert _wait_for(lambda: len(FakeDecoder.instances) == 1, timeout=2.0)
        stale = FakeDecoder.instances[0]
        assert _wait_for(lambda: stale.closed, timeout=2.0)
        assert stale.feeds == []
        assert receiver._decoder is None
        assert receiver._decoder_starting_size is None
        assert receiver._decoder_starting_session == 0
        assert receiver._predecode_dropped == 1
    finally:
        warmup.set()
        receiver.stop()


def test_receiver_detach_cancels_pending_async_decoder_creation(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    monkeypatch.setattr(phone_camera, "_KEYFRAME_REQUEST_INTERVAL_S", 5.0)
    warmup = threading.Event()
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_STARTED", True)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_DONE", warmup)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    try:
        receiver._handle_binary(
            pack_camera_frame(1, 1.0, 16, 16, b"\x00\x00\x01\x65key", True),
            None,
            session=1,
        )
        assert receiver._detach_decoder(1) is None
        assert receiver._decoder_starting_size is None
        assert receiver._decoder_starting_session == 0
        assert receiver._predecode_dropped == 1
        warmup.set()
        time.sleep(0.25)
        assert FakeDecoder.instances == []
        assert receiver._decoder is None
    finally:
        warmup.set()
        receiver.stop()


def test_receiver_disconnect_cancels_scheduled_precreate(monkeypatch):
    FakeDecoder.instances.clear()
    monkeypatch.setattr(phone_camera, "_H264Decoder", FakeDecoder)
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    receiver._running = True
    receiver._connected = True
    with receiver._lock:
        receiver._active_session = 1
    try:
        receiver._schedule_decoder_precreate(16, 16, 1)
        with receiver._lock:
            receiver._active_session = 0
            receiver._connected = False
            receiver._accept_frames = False
        receiver._detach_decoder(1)
        time.sleep(0.25)
        assert FakeDecoder.instances == []
        assert receiver._decoder is None
        assert receiver._decoder_starting_size is None
    finally:
        receiver.stop()


def test_receiver_keyframe_requests_are_debounced(monkeypatch):
    assert phone_camera._KEYFRAME_REQUEST_INTERVAL_S > 0.0
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    sent: list[dict] = []
    monkeypatch.setattr(
        receiver, "_send_current_json", lambda payload: sent.append(payload)
    )
    for _ in range(4):
        receiver._request_keyframe()
    assert sent == [{"type": "camera_request_keyframe"}]
    receiver._last_keyframe_request -= (
        phone_camera._KEYFRAME_REQUEST_INTERVAL_S + 0.01
    )
    receiver._request_keyframe()
    assert len(sent) == 2


def test_receiver_predecode_keyframe_requests_are_throttled(monkeypatch):
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0)
    )
    sent: list[dict] = []
    monkeypatch.setattr(
        receiver, "_send_current_json", lambda payload: sent.append(payload)
    )
    receiver._request_predecode_keyframe()
    receiver._request_predecode_keyframe()
    assert sent == [{"type": "camera_request_keyframe"}]
    interval = phone_camera._KEYFRAME_REQUEST_INTERVAL_S + 0.01
    receiver._last_predecode_keyframe_request -= interval
    receiver._last_keyframe_request -= interval
    receiver._request_predecode_keyframe()
    assert len(sent) == 2


def test_start_cuda_warmup_marks_done_when_thread_start_fails(monkeypatch):
    done = threading.Event()
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_STARTED", False)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_DONE", done)
    monkeypatch.setattr(phone_camera, "_CUDA_WARMUP_LOCK", threading.Lock())
    monkeypatch.setattr(phone_camera, "cuda_extension_status", lambda: (True, "ok"))

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("could not start thread")

    monkeypatch.setattr(threading, "Thread", FailingThread)

    phone_camera._start_cuda_warmup()

    assert phone_camera._CUDA_WARMUP_STARTED is True
    assert done.is_set()
    started = time.monotonic()
    phone_camera._wait_cuda_warmup(10.0)
    assert time.monotonic() - started < 0.5


def test_camera_router_wait_frame_keeps_phone_during_gap_and_falls_back():
    local = make_frame(10, "webcam")

    def phone_frame(sequence: int) -> CameraFrame:
        image = np.full((4, 6, 3), 200, dtype=np.uint8)
        return CameraFrame(
            image=image,
            timestamp=time.monotonic(),
            sequence=sequence,
            width=6,
            height=4,
            source="phone",
        )

    class QueuePhone:
        def __init__(self, frame: CameraFrame):
            self.frame = frame
            self.connected = True
            self.waiter_result = None
            self.waiter_error = None
            self.waited: list[tuple[int, float]] = []

        def wait_frame(self, after_sequence: int, timeout: float = 0.005):
            self.waited.append((int(after_sequence), float(timeout)))
            if self.waiter_error is not None:
                raise self.waiter_error
            return self.waiter_result

        def frame_if_active(self, timeout=None):
            return self.frame if self.connected else None

    first = phone_frame(5)
    phone = QueuePhone(first)
    base = FakeBaseCamera(local)
    router = CameraRouter(base, phone, timeout_s=0.5)
    try:
        router.start()
        phone.waiter_result = first
        assert router.wait_frame(4, timeout=0.02) is first
        assert router.phone_active()
        assert phone.waited == [(4, 0.02)]
        assert _wait_for(lambda: not base.running)
        assert base.starts == 0

        # The phone is still active but no newer frame arrived in the short
        # wait; keep the phone selected instead of reopening the local camera.
        phone.waiter_result = None
        assert router.wait_frame(5, timeout=0.01) is None
        assert router.phone_active()
        time.sleep(0.15)
        assert base.starts == 0

        # A broken waiter falls back to frame_if_active freshness.
        newer = phone_frame(6)
        phone.frame = newer
        phone.waiter_error = RuntimeError("phone link closing")
        assert router.wait_frame(5, timeout=0.01) is newer
        assert router.phone_active()
        assert base.starts == 0

        # Once the phone goes stale the router hands control to the local
        # camera, which reopens asynchronously.
        phone.waiter_error = None
        phone.waiter_result = None
        phone.connected = False
        fallback = router.wait_frame(5, timeout=0.01)
        assert fallback is None or fallback is local
        assert _wait_for(lambda: not router.phone_active())
        assert _wait_for(lambda: base.running)
        assert _wait_for(lambda: router.wait_frame(5, timeout=0.01) is local)
        assert router.latest() is local
    finally:
        router.stop()
    assert not base.running
