import socket
import time
from pathlib import Path

import numpy as np
import pytest

import openvrcardboard.runtime as runtime_module
from openvrcardboard.camera import CameraRouter
from openvrcardboard.config import AppConfig, load_config, save_config
from openvrcardboard.markers import MarkerDetection
from openvrcardboard.mathutil import IDENTITY
from openvrcardboard.phone_link import PhoneImuReceiver
from openvrcardboard.runtime import Runtime, create_runtime
from openvrcardboard.types import PhoneSample


def make_config() -> AppConfig:
    config = AppConfig()
    config.driver.udp_port = 39400
    config.phone.imu_port = 39401
    config.phone.video_enabled = False
    config.phone.camera_enabled = False
    config.gamepad.enabled = False
    config.openxr.enabled = False
    config.ui.start_tracking_on_launch = False
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    return config


def test_runtime_start_records_component_failures_and_continues(monkeypatch):
    class BrokenGamepads:
        running = False

        def start(self):
            raise RuntimeError("no input devices")

        def stop(self):
            self.running = False

        def status(self):
            return {"pads": {}}

    config = make_config()
    config.phone.discovery_enabled = True
    config.phone.discovery_port = 0
    config.phone.usb_bridge = False
    config.gamepad.enabled = True
    runtime = Runtime(config)
    runtime.gamepads = BrokenGamepads()
    try:
        monkeypatch.setattr(
            runtime.discovery,
            "start",
            lambda: (_ for _ in ()).throw(RuntimeError("discovery exploded")),
        )
        problems = runtime.start(start_tracking=False)
        assert any("phone discovery: discovery exploded" in item for item in problems)
        assert any("gamepads: no input devices" in item for item in problems)
        # Later components still start and the runtime stays usable.
        assert runtime.phone.running
        assert runtime.fusion.running
        assert runtime.driver.running
        assert "gamepads: no input devices" in runtime.state.status().last_error
    finally:
        runtime.stop()


def test_runtime_stop_continues_after_component_error(monkeypatch):
    runtime = Runtime(make_config())
    try:
        runtime.start(start_tracking=False)
        stop_calls: list[str] = []
        real_stop = runtime.discovery.stop

        def broken_stop():
            stop_calls.append("discovery")
            real_stop()
            raise RuntimeError("discovery stop failed")

        monkeypatch.setattr(runtime.discovery, "stop", broken_stop)
        runtime.stop()
        assert stop_calls == ["discovery"]
        assert not runtime.driver.running
        assert not runtime.phone.running
        assert not runtime.fusion.running
        notes = runtime.state.status().notes
        assert any("failed to stop phone discovery" in note for note in notes)
    finally:
        runtime.stop()


def test_runtime_start_video_failure_is_reported_and_cleared(monkeypatch):
    class FakeVideoServer:
        def __init__(self, config, **kwargs):
            self.config = config
            self.running = False
            self.local_port = 39999

        def start(self):
            if fail["value"]:
                raise runtime_module.VideoError("video port is in use")
            self.running = True

        def stop(self):
            self.running = False

        def stats(self):
            return type(
                "Stats",
                (),
                {"clients": 0, "fps": 0.0, "frames": 0, "last_error": ""},
            )()

    fail = {"value": True}
    monkeypatch.setattr(runtime_module, "VideoStreamServer", FakeVideoServer)
    config = make_config()
    config.phone.video_enabled = True
    runtime = Runtime(config)
    try:
        with pytest.raises(runtime_module.VideoError, match="port is in use"):
            runtime.start_video()
        assert runtime.video_error == "video port is in use"
        assert runtime.status().video_last_error == "video port is in use"

        fail["value"] = False
        runtime.start_video()
        assert runtime.video_error == ""
        assert runtime.status().video_last_error == ""
        assert runtime.video is not None
    finally:
        runtime.stop()


def test_runtime_starts_and_stops_without_optional_dependencies():
    runtime = Runtime(make_config())
    try:
        problems = runtime.start()
        assert isinstance(problems, list)
        assert runtime.fusion.running
        assert runtime.driver.running
        assert runtime.phone.running
        status = runtime.status()
        assert status.driver_packets >= 0
        assert status.camera_resolution == (0, 0)
        runtime.recenter()
        assert runtime.state.recenter_count == 1
    finally:
        runtime.stop()
    assert not runtime.fusion.running
    assert not runtime.driver.running
    assert not runtime.phone.running


def test_runtime_falls_back_to_estimated_camera_model(tmp_path):
    config = make_config()
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    try:
        assert runtime.model.width == config.camera.width
        assert runtime.model.height == config.camera.height
        assert any("calibration" in note for note in runtime.warnings)
    finally:
        runtime.stop()


class FakePhoneCamera:
    def __init__(self, config, **kwargs):
        self.config = config
        self.running = False
        self.local_port = config.camera_port
        self.starts = 0

    def start(self):
        self.running = True
        self.starts += 1

    def stop(self):
        self.running = False

    def status(self):
        return {
            "enabled": True,
            "running": self.running,
            "connected": False,
            "port": self.local_port,
        }


def test_runtime_starts_phone_camera_and_routes_tracking(monkeypatch):
    monkeypatch.setattr(runtime_module, "PhoneCameraReceiver", FakePhoneCamera)
    config = make_config()
    config.phone.camera_enabled = True
    config.phone.camera_port = 39402
    runtime = Runtime(config)
    try:
        assert isinstance(runtime.phone_camera, FakePhoneCamera)
        assert isinstance(runtime.tracking.camera, CameraRouter)
        assert runtime.tracking.camera.phone is runtime.phone_camera
        problems = runtime.start(start_tracking=False)
        assert problems == []
        assert runtime.phone_camera.starts == 1
        assert runtime.phone_camera.running
        assert runtime.tracking_status()["phone_camera"]["running"] is True
    finally:
        runtime.stop()
    assert not runtime.phone_camera.running


def test_tracking_status_samples_each_component_once(monkeypatch):
    runtime = Runtime(make_config())
    counts = {name: 0 for name in ("state", "phone", "driver", "gamepads", "openxr")}

    def counted(name, original):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        return wrapper

    try:
        monkeypatch.setattr(
            runtime.state, "status", counted("state", runtime.state.status)
        )
        monkeypatch.setattr(runtime.phone, "stats", counted("phone", runtime.phone.stats))
        monkeypatch.setattr(
            runtime.driver, "stats", counted("driver", runtime.driver.stats)
        )
        monkeypatch.setattr(
            runtime.gamepads, "status", counted("gamepads", runtime.gamepads.status)
        )
        monkeypatch.setattr(
            runtime.openxr, "stats", counted("openxr", runtime.openxr.stats)
        )
        tracking = runtime.tracking_status()
        assert counts == {
            "state": 1,
            "phone": 1,
            "driver": 1,
            "gamepads": 1,
            "openxr": 1,
        }
        assert tracking["phone"]["address"] == runtime.phone.stats().address
        assert tracking["openxr"]["enabled"] is False
    finally:
        runtime.stop()


def test_status_snapshot_samples_each_component_once(monkeypatch):
    runtime = Runtime(make_config())
    counts = {
        name: 0
        for name in (
            "state",
            "camera",
            "phone",
            "driver",
            "video",
            "gamepads",
            "openxr",
        )
    }

    def counted(name, original):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        return wrapper

    try:
        monkeypatch.setattr(
            runtime.state, "status", counted("state", runtime.state.status)
        )
        monkeypatch.setattr(
            runtime.tracking.camera,
            "stats",
            counted("camera", runtime.tracking.camera.stats),
        )
        monkeypatch.setattr(runtime.phone, "stats", counted("phone", runtime.phone.stats))
        monkeypatch.setattr(
            runtime.driver, "stats", counted("driver", runtime.driver.stats)
        )
        monkeypatch.setattr(
            runtime, "video_stats", counted("video", runtime.video_stats)
        )
        monkeypatch.setattr(
            runtime.gamepads, "status", counted("gamepads", runtime.gamepads.status)
        )
        monkeypatch.setattr(
            runtime.openxr, "stats", counted("openxr", runtime.openxr.stats)
        )
        status, tracking = runtime.status_snapshot()
        assert counts == {
            "state": 1,
            "camera": 1,
            "phone": 1,
            "driver": 1,
            "video": 1,
            "gamepads": 1,
            "openxr": 1,
        }
        assert status.phone_address == tracking["phone"]["address"]
        assert status.openxr == tracking["openxr"]
        assert tracking["openxr"]["enabled"] is False
    finally:
        runtime.stop()


def test_diagnostics_samples_each_component_once(monkeypatch):
    runtime = Runtime(make_config())
    counts = {
        name: 0
        for name in (
            "state",
            "camera",
            "phone",
            "driver",
            "video",
            "gamepads",
            "openxr",
        )
    }

    def counted(name, original):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        return wrapper

    try:
        monkeypatch.setattr(
            runtime.state, "status", counted("state", runtime.state.status)
        )
        monkeypatch.setattr(
            runtime.tracking.camera,
            "stats",
            counted("camera", runtime.tracking.camera.stats),
        )
        monkeypatch.setattr(runtime.phone, "stats", counted("phone", runtime.phone.stats))
        monkeypatch.setattr(
            runtime.driver, "stats", counted("driver", runtime.driver.stats)
        )
        monkeypatch.setattr(
            runtime, "video_stats", counted("video", runtime.video_stats)
        )
        monkeypatch.setattr(
            runtime.gamepads, "status", counted("gamepads", runtime.gamepads.status)
        )
        monkeypatch.setattr(
            runtime.openxr, "stats", counted("openxr", runtime.openxr.stats)
        )
        payload = runtime.diagnostics()
        assert counts == {
            "state": 1,
            "camera": 1,
            "phone": 1,
            "driver": 1,
            "video": 1,
            "gamepads": 1,
            "openxr": 1,
        }
        assert payload["openxr"] == payload["status"]["openxr"]
        assert payload["tracking"]["phone"]["address"] == payload["status"]["phone_address"]
        assert payload["setup"]["items"]
    finally:
        runtime.stop()


def test_diagnostics_sanitizes_non_finite_values(monkeypatch):
    import json

    runtime = Runtime(make_config())
    try:
        runtime.state.set_status(
            camera_fps=float("nan"),
            prediction_ms=float("inf"),
            marker_count=3,
        )
        graph = runtime.openxr.stats()
        graph["latency_ms"] = float("-inf")
        graph["nested"] = {"rate": float("nan"), "finite": 1.5}
        monkeypatch.setattr(runtime.openxr, "stats", lambda: graph)

        payload = runtime.diagnostics()
        serialized = json.dumps(payload, allow_nan=False)
        assert "NaN" not in serialized
        assert "Infinity" not in serialized
        assert payload["status"]["camera_fps"] is None
        assert payload["status"]["prediction_ms"] is None
        assert payload["status"]["marker_count"] == 3
        assert payload["openxr"]["latency_ms"] is None
        assert payload["tracking"]["openxr"]["nested"] == {
            "rate": None,
            "finite": 1.5,
        }
    finally:
        runtime.stop()


def test_runtime_uses_local_camera_when_phone_camera_is_disabled():
    runtime = Runtime(make_config())
    try:
        assert runtime.tracking.camera is runtime.tracking.base_camera
        assert runtime.tracking.phone_camera is None
    finally:
        runtime.stop()


def test_runtime_releases_local_camera_while_phone_frames_are_active(monkeypatch):
    import time

    import openvrcardboard.pipeline as pipeline_module
    from openvrcardboard.camera import CameraFrame, CameraStats

    base_captures = []

    class FakeBaseCapture:
        def __init__(self, config, **kwargs):
            self.config = config
            self.running = False
            self.starts = 0
            self.stops = 0
            self.frame = CameraFrame(
                image=np.full((16, 24, 3), 42, dtype=np.uint8),
                timestamp=time.monotonic(),
                sequence=1,
                width=24,
                height=16,
                source="webcam",
            )
            base_captures.append(self)

        def start(self):
            self.running = True
            self.starts += 1

        def stop(self):
            self.running = False
            self.stops += 1

        def latest(self):
            return self.frame if self.running else None

        def stats(self):
            return CameraStats(
                running=self.running,
                opened=self.running,
                source="webcam",
                width=self.frame.width,
                height=self.frame.height,
            )

        def report_marker_detection(self, detected, visible):
            pass

    class FakeRuntimePhoneCamera:
        def __init__(self, config, **kwargs):
            self.config = config
            self.running = False
            self.connected = True
            self.local_port = config.camera_port
            self.starts = 0
            self.frame = CameraFrame(
                image=np.full((16, 24, 3), 200, dtype=np.uint8),
                timestamp=time.monotonic(),
                sequence=1,
                width=24,
                height=16,
                source="phone",
            )

        def start(self):
            self.running = True
            self.starts += 1

        def stop(self):
            self.running = False

        def frame_if_active(self, timeout=None):
            if not self.connected:
                return None
            self.frame.timestamp = time.monotonic()
            return self.frame

        def camera_key(self):
            return "phone:Test Phone:0"

        def horizontal_fov(self):
            return 70.0

        def stats(self):
            return CameraStats(
                running=self.running,
                opened=self.running and self.connected,
                fps=120.0,
                width=self.frame.width,
                height=self.frame.height,
                source="phone",
                phone_connected=self.connected,
                phone_active=self.connected,
            )

        def status(self):
            return {
                "enabled": True,
                "running": self.running,
                "connected": self.connected,
                "port": self.local_port,
            }

    def wait_for(predicate, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    monkeypatch.setattr(pipeline_module, "CameraCapture", FakeBaseCapture)
    monkeypatch.setattr(runtime_module, "PhoneCameraReceiver", FakeRuntimePhoneCamera)
    config = make_config()
    config.phone.camera_enabled = True
    config.phone.camera_timeout_s = 0.2
    runtime = Runtime(config)
    base = base_captures[0]
    phone = runtime.phone_camera
    try:
        assert isinstance(runtime.tracking.camera, CameraRouter)
        runtime.start(start_tracking=True)

        # Fresh phone frames keep the local webcam released without ever
        # opening it.
        assert wait_for(lambda: runtime.tracking.frames_processed > 0)
        assert wait_for(lambda: runtime.tracking.camera.stats().source == "phone")
        assert base.starts == 0
        assert not base.running

        # Once the phone stream times out, tracking reopens the local camera
        # on the router's manager thread and resumes with its frames.
        phone.connected = False
        assert wait_for(lambda: base.running and base.starts == 1)
        assert wait_for(lambda: runtime.tracking.camera.stats().source == "webcam")

        # Returning phone frames release the local webcam again.
        phone.connected = True
        assert wait_for(lambda: not base.running)
        assert base.stops == 1
        assert wait_for(lambda: runtime.tracking.camera.stats().source == "phone")
    finally:
        runtime.stop()
    assert not base.running


def test_fusion_step_composes_marker_hmd():
    config = make_config()
    config.tracking.markers_enabled = True
    runtime = Runtime(config)
    try:
        detection = MarkerDetection(
            marker_id=0,
            position=np.array([0.1, 1.7, -0.2]),
            rotation=IDENTITY.copy(),
            optical_position=np.zeros(3),
            optical_rotation=IDENTITY.copy(),
            reprojection_error=0.5,
            distance=1.0,
        )
        runtime.state.set_markers({0: detection}, timestamp=100.0)
        frame = runtime.fusion.step(now=100.1)
        assert frame.hmd is not None
        assert frame.hmd.position == pytest.approx([0.1, 1.7, -0.2])
        assert frame.sources["hmd"] == "markers"
        assert frame.left_controller is not None
        assert frame.right_controller is not None
    finally:
        runtime.stop()


def test_fusion_step_consumes_phone_sample():
    config = make_config()
    runtime = Runtime(config)
    try:
        sample = PhoneSample(
            sequence=1,
            timestamp=time_now(),
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            gyroscope=np.zeros(3),
            acceleration=np.zeros(3),
            accuracy=3,
            received_at=time_now(),
        )
        runtime.state.set_phone(sample)
        runtime.fusion.step(now=time_now() + 0.01)
        pose = runtime.state.snapshot().phone_pose
        assert pose is not None
        assert pose.valid
    finally:
        runtime.stop()


def test_save_and_load_config_roundtrip(tmp_path):
    config = make_config()
    config.driver.udp_port = 39123
    config.tracking.hand_swap = True
    path = save_config(config, tmp_path / "config.json")
    loaded, warnings = load_config(path)
    assert loaded.driver.udp_port == 39123
    assert loaded.tracking.hand_swap
    assert warnings == []


def test_create_runtime_reads_config(tmp_path):
    config = make_config()
    config.phone.video_port = 8766
    path = save_config(config, tmp_path / "config.json")
    runtime = create_runtime(str(path))
    try:
        assert runtime.config.phone.video_port == 8766
        assert runtime.config_path == Path(path)
    finally:
        runtime.stop()


@pytest.mark.parametrize("tracking", [True, False])
def test_apply_config_preserves_tracking_state(monkeypatch, tracking):
    config = make_config()
    # Starting tracking in a unit test must never open a physical webcam:
    # stopping a real V4L2 capture under load can race with the capture
    # thread's blocking read.
    config.camera.source = "synthetic"
    runtime = Runtime(config)
    try:
        runtime.start(start_tracking=tracking)
        assert runtime.running
        assert runtime.tracking.running == tracking

        calls = []
        monkeypatch.setattr(
            Runtime,
            "start",
            lambda self, start_tracking=None: calls.append(start_tracking) or [],
        )
        runtime.apply_config(make_config())
        assert calls == [tracking]
    finally:
        runtime.stop()


class ExclusivePhoneReceiver(PhoneImuReceiver):
    """Receiver that binds without SO_REUSEADDR, exposing double binds."""

    def _open_socket(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((self.host, self.port))
            sock.setblocking(False)
            return sock
        except Exception:
            sock.close()
            raise


def test_apply_config_closes_old_imu_socket_before_rebinding(monkeypatch):
    runtime = Runtime(make_config())
    try:
        runtime.start(start_tracking=False)
        monkeypatch.setattr(runtime_module, "PhoneImuReceiver", ExclusivePhoneReceiver)
        warnings = runtime.apply_config(make_config())
        assert warnings == []
        assert runtime.running
        assert isinstance(runtime.phone, ExclusivePhoneReceiver)
        assert runtime.phone.local_port == make_config().phone.imu_port
    finally:
        runtime.stop()


def test_apply_config_failure_restores_previous_runtime(monkeypatch):
    runtime = Runtime(make_config())
    try:
        runtime.start(start_tracking=False)
        attempts = []

        class FlakyReceiver(ExclusivePhoneReceiver):
            def __init__(self, *args, **kwargs):
                attempts.append(1)
                if len(attempts) == 1:
                    raise OSError("simulated bind failure")
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(runtime_module, "PhoneImuReceiver", FlakyReceiver)
        warnings = runtime.apply_config(make_config())
        assert any("could not apply configuration" in item for item in warnings)
        assert runtime.running
        assert isinstance(runtime.phone, FlakyReceiver)
        assert len(attempts) == 2
    finally:
        runtime.stop()


def test_apply_config_cleans_partial_runtime_before_restore(monkeypatch):
    real_gamepad_manager = runtime_module.GamepadManager
    fail_next = {"value": False}

    class FlakyGamepadManager(real_gamepad_manager):
        def __init__(self, *args, **kwargs):
            if fail_next["value"]:
                fail_next["value"] = False
                raise RuntimeError("simulated component failure")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "GamepadManager", FlakyGamepadManager)
    monkeypatch.setattr(runtime_module, "PhoneImuReceiver", ExclusivePhoneReceiver)
    config = make_config()
    config.phone.discovery_port = 0
    config.phone.usb_bridge = False
    runtime = Runtime(config)
    try:
        runtime.start(start_tracking=False)
        assert runtime.phone.local_port == config.phone.imu_port
        fail_next["value"] = True
        warnings = runtime.apply_config(config)
        assert any("could not apply configuration" in item for item in warnings)
        assert not any("could not restore" in item for item in warnings)
        assert runtime.running
        assert isinstance(runtime.phone, ExclusivePhoneReceiver)
        assert runtime.phone.local_port == config.phone.imu_port
        assert runtime.driver.on_haptic.__self__ is runtime
        assert runtime.phone.on_sample.__self__ is runtime
        assert runtime.discovery.on_pair_request.__self__ is runtime
        assert runtime.discovery.on_event.__self__ is runtime
        assert runtime.fusion.on_frame == runtime.openxr.update_frame
        assert runtime.openxr.capture.on_haptic.__self__ is runtime
    finally:
        runtime.stop()


def test_apply_config_restore_failure_keeps_all_warnings(monkeypatch):
    runtime = Runtime(make_config())
    try:
        def fail_construct(cls, config, config_path=None):
            raise RuntimeError("simulated construction failure")

        monkeypatch.setattr(Runtime, "_construct", classmethod(fail_construct))
        config = make_config()
        config.camera.source = "bogus"
        warnings = runtime.apply_config(config)
        assert any("unknown camera source" in item for item in warnings)
        assert any("could not apply configuration" in item for item in warnings)
        assert any(
            "could not restore previous configuration" in item
            for item in warnings
        )
        notes = runtime.state.status().notes
        for warning in warnings:
            assert warning in notes
    finally:
        runtime.stop()


def time_now() -> float:
    import time

    return time.monotonic()


def test_openxr_haptics_are_routed_to_synthetic_gamepad():
    import time

    config = make_config()
    config.gamepad.enabled = True
    config.gamepad.synthetic = True
    runtime = Runtime(config)
    try:
        runtime.start(start_tracking=False)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not runtime.gamepads.status()["pads"]:
            time.sleep(0.02)
        assert runtime.gamepads.status()["pads"]
        runtime._on_openxr_haptic("left", 0.5, 0.025)
        status = runtime.gamepads.status()["haptics"]
        assert status["count"] == 1
        assert status["last"]["side"] == "left"
        assert status["last"]["amplitude"] == pytest.approx(0.5)
        assert status["last"]["duration_ms"] == 25
    finally:
        runtime.stop()



def _pair_with_runtime(runtime: Runtime, phone_id: str = "phone-a") -> str:
    import json

    from openvrcardboard.pairing import confirm_proof, pairing_key, unseal_token

    code = "246810"
    nonce = "aa" * 16
    connection = socket.create_connection(
        ("127.0.0.1", runtime.discovery.control_port), timeout=3.0
    )
    connection.settimeout(3.0)
    try:
        def send(payload: dict) -> None:
            connection.sendall((json.dumps(payload) + "\n").encode("utf-8"))

        def receive() -> dict:
            data = bytearray()
            while not data.endswith(b"\n"):
                chunk = connection.recv(4096)
                if not chunk:
                    break
                data.extend(chunk)
            return json.loads(data.decode("utf-8"))

        send(
            {
                "type": "pair_request",
                "protocol": 2,
                "phone_id": phone_id,
                "phone_name": "Test Phone",
                "desktop_id": runtime.pairing_store.desktop_id,
                "nonce": nonce,
                "code": code,
            }
        )
        first = receive()
        assert first["type"] == "pair_response"
        token = unseal_token(
            first["token"],
            first["proof"],
            code,
            nonce,
            first["nonce"],
            phone_id,
            runtime.pairing_store.desktop_id,
        )
        assert token
        confirm = confirm_proof(
            pairing_key(code, nonce),
            phone_id,
            runtime.pairing_store.desktop_id,
            nonce,
            first["nonce"],
        )
        send({"type": "pair_confirm", "proof": confirm})
        ok = receive()
        assert ok["type"] == "pair_ok"
        return token
    finally:
        connection.close()


def test_runtime_pairs_phone_and_persists_trusted_tokens(tmp_path):
    from openvrcardboard.protocol import auth_tag

    config = make_config()
    config.phone.discovery_enabled = True
    config.phone.discovery_port = 0
    config.phone.usb_bridge = False
    config.phone.imu_port = 0
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    seen = []
    runtime.set_pair_request_handler(lambda request: seen.append(request) or True)
    try:
        runtime.start(start_tracking=False)
        assert runtime.discovery.running
        token = _pair_with_runtime(runtime)
        assert seen and seen[0].phone_name == "Test Phone"
        assert seen[0].code == "246810"
        assert runtime.pairing_store.is_paired("phone-a")
        assert runtime.token_registry.verify_token(token)
        assert runtime.token_registry.verify_auth_tag(auth_tag(token))
        assert (tmp_path / "phone_peers.json").exists()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            "paired" in note for note in runtime.state.status().notes
        ):
            time.sleep(0.01)
        assert any("paired" in note for note in runtime.state.status().notes)
    finally:
        runtime.stop()
    assert not runtime.discovery.running

    # A restarted runtime restores the paired phone and its token.
    restored = Runtime(config, config_path=tmp_path / "config.json")
    try:
        assert restored.pairing_store.is_paired("phone-a")
        assert restored.token_registry.verify_token(token)
        assert restored.token_registry.verify_auth_tag(auth_tag(token))
        assert restored.clear_paired_phones() == 1
        assert not restored.pairing_store.is_paired("phone-a")
        assert not restored.token_registry.required
        assert restored.token_registry.tokens() == ()
        assert not (tmp_path / "phone_peers.json").exists() or (
            '"peers": {}' in (tmp_path / "phone_peers.json").read_text()
        )
    finally:
        restored.stop()


def test_runtime_without_ui_declines_pairing(tmp_path):
    config = make_config()
    config.phone.discovery_enabled = True
    config.phone.discovery_port = 0
    config.phone.usb_bridge = False
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    try:
        runtime.start(start_tracking=False)
        assert runtime.pairing_store.count() == 0
        assert runtime._handle_pair_request(
            runtime_module.PairRequest("phone-b", "Phone", "123456", "10.0.0.2:1")
        ) is False
        assert any("no approval UI" in note for note in runtime.state.status().notes)
    finally:
        runtime.stop()


def test_start_video_stops_stale_and_failed_servers(monkeypatch):
    class FakeVideoServer:
        instances = []
        fail = {"value": True}

        def __init__(self, config, **kwargs):
            self.running = False
            self.stops = 0
            self.local_port = 39997
            FakeVideoServer.instances.append(self)

        def start(self):
            if FakeVideoServer.fail["value"]:
                raise runtime_module.VideoError("video port is in use")
            self.running = True

        def stop(self):
            self.stops += 1
            self.running = False

    monkeypatch.setattr(runtime_module, "VideoStreamServer", FakeVideoServer)
    config = make_config()
    config.phone.video_enabled = True
    runtime = Runtime(config)
    stale = FakeVideoServer(config.phone)
    runtime.video = stale
    try:
        with pytest.raises(runtime_module.VideoError):
            runtime.start_video()
        assert stale.stops == 1
        failed = FakeVideoServer.instances[-1]
        assert failed is not stale
        assert failed.stops == 1
        assert runtime.video is None
        assert runtime.video_error == "video port is in use"

        FakeVideoServer.fail["value"] = False
        runtime.start_video()
        assert runtime.video is FakeVideoServer.instances[-1]
        assert runtime.video.running
        assert runtime.video.stops == 0
        assert runtime.video_error == ""
    finally:
        runtime.stop()


def test_apply_config_restores_manual_video_when_runtime_not_running(monkeypatch):
    class FakeVideoServer:
        def __init__(self, config, **kwargs):
            self.config = config
            self.running = False
            self.stops = 0
            self.local_port = 39998

        def start(self):
            self.running = True

        def stop(self):
            self.stops += 1
            self.running = False

    monkeypatch.setattr(runtime_module, "VideoStreamServer", FakeVideoServer)
    config = make_config()
    config.phone.video_enabled = True
    runtime = Runtime(config)
    try:
        runtime.start_video()
        old_video = runtime.video
        assert old_video is not None and old_video.running
        assert not runtime.running
        warnings = runtime.apply_config(config)
        assert warnings == []
        assert not runtime.running
        assert runtime.video is not None
        assert runtime.video is not old_video
        assert runtime.video.running
        assert old_video.stops == 1
    finally:
        runtime.stop()


def test_run_gui_stops_runtime_when_window_init_fails(monkeypatch):
    import sys
    import types

    from openvrcardboard import app as app_module

    runtime = Runtime(make_config())
    original_stop = runtime.stop
    stopped = []

    def stop():
        stopped.append(True)
        original_stop()

    monkeypatch.setattr(runtime, "stop", stop)

    class FakeApplication:
        def __init__(self, argv):
            self.argv = argv

        def setApplicationName(self, name):
            pass

        def setApplicationVersion(self, version):
            pass

    class FailingWindow:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("window init failed")

    fake_qt = types.ModuleType("PySide6.QtWidgets")
    fake_qt.QApplication = FakeApplication
    fake_pyside = types.ModuleType("PySide6")
    fake_main = types.ModuleType("openvrcardboard.ui.main_window")
    fake_main.MainWindow = FailingWindow
    monkeypatch.setitem(sys.modules, "PySide6", fake_pyside)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", fake_qt)
    monkeypatch.setitem(sys.modules, "openvrcardboard.ui.main_window", fake_main)
    try:
        with pytest.raises(RuntimeError, match="window init failed"):
            app_module.run_gui(runtime, False)
        assert stopped
    finally:
        original_stop()


def test_stop_video_clears_previous_error_without_active_server():
    runtime = Runtime(make_config())
    try:
        runtime._video_error = "old video failure"
        assert runtime.status().video_last_error == "old video failure"
        runtime.stop_video()
        assert runtime.video_error == ""
        assert runtime.status().video_last_error == ""
    finally:
        runtime.stop()


def test_apply_config_surfaces_start_and_video_warnings(monkeypatch):
    config = make_config()
    config.phone.video_enabled = True
    runtime = Runtime(config)
    try:
        runtime.start(start_tracking=False)
        runtime.video = type(
            "Video", (), {"running": True, "stop": lambda self: None}
        )()
        monkeypatch.setattr(
            Runtime,
            "start",
            lambda self, start_tracking=None: ["tracking: simulated failure"],
        )
        monkeypatch.setattr(
            Runtime,
            "start_video",
            lambda self: (_ for _ in ()).throw(RuntimeError("video restore failed")),
        )
        warnings = runtime.apply_config(config)
        assert "tracking: simulated failure" in warnings
        assert "video: video restore failed" in warnings
        notes = runtime.state.status().notes
        assert "video: video restore failed" in notes
    finally:
        runtime.stop()


def test_apply_config_restore_branch_surfaces_start_warnings(monkeypatch):
    runtime = Runtime(make_config())
    original_construct = Runtime._construct.__func__
    attempts = {"count": 0}

    def flaky_construct(cls, config, config_path=None):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("simulated construction failure")
        return original_construct(cls, config, config_path)

    try:
        runtime.start(start_tracking=False)
        monkeypatch.setattr(
            Runtime, "_construct", classmethod(flaky_construct)
        )
        monkeypatch.setattr(
            Runtime,
            "start",
            lambda self, start_tracking=None: ["driver link: simulated failure"],
        )
        warnings = runtime.apply_config(make_config())
        assert any("could not apply configuration" in item for item in warnings)
        assert "driver link: simulated failure" in warnings
    finally:
        runtime.stop()


def test_runtime_set_motion_tuning_updates_components_live_and_saves(tmp_path, monkeypatch):
    class FakeMarkers:
        def __init__(self):
            self.calls = []
            self.closed = False

        def set_process_noise(self, process_noise, angular_noise):
            self.calls.append((float(process_noise), float(angular_noise)))

        def close(self):
            self.closed = True

    config = make_config()
    config_path = tmp_path / "config.json"
    runtime = Runtime(config, config_path=config_path)
    markers = FakeMarkers()
    runtime.tracking.markers = markers
    monkeypatch.setattr(
        runtime,
        "apply_config",
        lambda config: (_ for _ in ()).throw(AssertionError("restarted runtime")),
    )
    try:
        assert runtime.motion_tuning() == (100, 50)
        # Prediction strength updates only its independent field.
        assert runtime.set_motion_tuning(prediction_strength=35) == (35, 50)
        assert runtime.config.tracking.pose_prediction_strength == 35
        assert runtime.config.tracking.marker_process_noise == pytest.approx(1.0)
        assert runtime.config.tracking.marker_angular_noise == pytest.approx(2.0)
        assert markers.calls == []

        # Movement smoothness updates board filter fields and the live tracker.
        assert runtime.set_motion_tuning(smoothness=100) == (35, 100)
        assert runtime.config.tracking.pose_prediction_strength == 35
        assert runtime.config.tracking.marker_process_noise == pytest.approx(0.5)
        assert runtime.config.tracking.marker_angular_noise == pytest.approx(1.0)
        assert runtime.config.tracking.marker_output_smoothing_hz == pytest.approx(6.0)
        assert markers.calls == [(0.5, 1.0)]

        assert runtime.set_motion_tuning(prediction_strength=500, smoothness=-4) == (
            100,
            0,
        )
        assert markers.calls[-1] == (2.0, 4.0)
        # The fusion worker and composer share the mutated config object.
        assert runtime.fusion.config is runtime.config
        assert runtime.composer.tracking is runtime.config.tracking

        runtime.save()
        loaded, warnings = load_config(config_path)
        assert warnings == []
        assert loaded.tracking.pose_prediction_strength == 100
        assert loaded.tracking.marker_process_noise == pytest.approx(2.0)
        assert loaded.tracking.marker_angular_noise == pytest.approx(4.0)
        assert loaded.tracking.marker_output_smoothing_hz == pytest.approx(0.0)
    finally:
        runtime.stop()


def _write_openxr_test_state(base: Path):
    import json

    from openvrcardboard import integration

    runtime_dir = base / "openxr" / "runtime"
    (runtime_dir / "lib").mkdir(parents=True)
    (runtime_dir / "lib" / "libopenxr_monado.so").write_bytes(b"runtime")
    (runtime_dir / "lib" / "libovrc_xr_capture.so").write_bytes(b"shim")
    manifest = base / "openxr" / "openxr_monado.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "runtime": {
                    "name": "OpenVR Cardboard Monado",
                    "library_path": str(runtime_dir / "lib" / "libopenxr_monado.so"),
                }
            }
        ),
        encoding="utf-8",
    )
    state = integration.InstallState(
        openxr_runtime=str(runtime_dir),
        openxr_manifest=str(manifest),
    )
    state.save(base / "integration.json")
    return runtime_dir, manifest


def test_runtime_xr_environment_merges_env_and_runtime_dir(tmp_path, monkeypatch):
    import os

    config = make_config()
    config.openxr.enabled = True
    config.driver.udp_port = 39410
    config.phone.imu_port = 39411
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    runtime_dir, manifest = _write_openxr_test_state(tmp_path)
    client_dir = tmp_path / "short-runtime"
    client_dir.mkdir()
    monkeypatch.setattr(
        runtime.openxr.service, "client_runtime_directory", lambda: client_dir
    )
    try:
        env = runtime.xr_environment({"CUSTOM_MARKER": "1"})
        assert env["CUSTOM_MARKER"] == "1"
        assert env["PATH"] == os.environ.get("PATH")
        assert env["XR_RUNTIME_JSON"] == str(manifest)
        shim = runtime_dir / "lib" / "libovrc_xr_capture.so"
        assert env["LD_PRELOAD"] == str(shim) or env["LD_PRELOAD"].startswith(
            f"{shim}:"
        )
        assert env["XDG_RUNTIME_DIR"] == str(client_dir)
        assert env["P_OVERRIDE_ACTIVE_CONFIG"] == "remote"
    finally:
        runtime.stop()


def test_runtime_launch_xr_application_tracks_and_stops_process(
    tmp_path, monkeypatch
):
    import subprocess
    import sys

    from openvrcardboard import xr_apps

    config = make_config()
    config.openxr.enabled = True
    config.driver.udp_port = 39412
    config.phone.imu_port = 39413
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    _write_openxr_test_state(tmp_path)
    runtime._running = True
    captured = {}

    def fake_launch(target, **kwargs):
        captured["target"] = target
        captured["env"] = kwargs.get("env", {})
        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )

    monkeypatch.setattr(xr_apps, "launch_xr_application", fake_launch)
    try:
        process = runtime.launch_xr_application("example-xr --openxr")
        assert captured["target"] == "example-xr --openxr"
        assert "XR_RUNTIME_JSON" in captured["env"]
        assert runtime.xr_process_status() == [
            {"pid": process.pid, "running": True}
        ]
        runtime.stop()
        assert process.poll() is not None
        assert runtime.xr_process_status() == []
    finally:
        if "process" in locals() and process.poll() is None:
            process.kill()
        runtime.stop()


def test_runtime_launch_xr_application_rejects_disabled_openxr(tmp_path):
    from openvrcardboard import xr_apps

    config = make_config()
    config.openxr.enabled = False
    config.driver.udp_port = 39414
    config.phone.imu_port = 39415
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    try:
        with pytest.raises(xr_apps.XRLaunchError, match="OpenXR is disabled"):
            runtime.launch_xr_application("example-xr")
    finally:
        runtime.stop()


def test_cli_xr_listing_and_command_resolution(tmp_path, monkeypatch, capsys):
    import json

    from openvrcardboard import app as app_module
    from openvrcardboard import xr_apps

    sample = [
        xr_apps.XRApplication(
            "samplexr.desktop", "Sample XR", ("sample-xr", "--openxr")
        ),
        xr_apps.XRApplication("other.desktop", "Other XR", ("other-xr",)),
    ]
    monkeypatch.setattr(
        xr_apps, "discover_xr_applications", lambda: sample
    )
    monkeypatch.setattr(
        xr_apps,
        "find_xr_application",
        lambda identifier, applications=None: next(
            (
                item
                for item in sample
                if identifier.lower()
                in {item.id.lower(), item.name.lower(), item.executable.lower()}
            ),
            None,
        ),
    )
    assert app_module.run_list_xr_apps(as_json=True) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in payload["applications"]] == [
        "samplexr.desktop",
        "other.desktop",
    ]

    assert app_module._resolve_cli_xr_command(
        ["Sample XR", "--openxr", "--fullscreen"]
    ) == ("sample-xr", "--openxr", "--fullscreen")
    assert app_module._resolve_cli_xr_command(
        ["Sample XR --openxr --fullscreen"]
    ) == ("sample-xr", "--openxr", "--fullscreen")
    assert app_module._resolve_cli_xr_command(["/bin/custom", "--flag"]) == (
        "/bin/custom",
        "--flag",
    )
    assert app_module._resolve_cli_xr_command(["/bin/custom --flag"]) == (
        "/bin/custom",
        "--flag",
    )
    sample.append(
        xr_apps.XRApplication(
            "args.desktop", "Args XR", ("args-xr", "--mode", "openxr")
        )
    )
    assert app_module._resolve_cli_xr_command(["Args XR", "openxr"]) == (
        "args-xr",
        "--mode",
        "openxr",
        "openxr",
    )


def test_cli_print_openxr_vulkan_icd_and_disabled_launch(
    tmp_path, monkeypatch, capsys
):
    from openvrcardboard import app as app_module
    from openvrcardboard import openxr_stack

    monkeypatch.setattr(
        openxr_stack,
        "apply_openxr_vulkan_environment",
        lambda env: "/fake/nvidia_icd.json",
    )
    assert app_module.main(["--print-openxr-vulkan-icd"]) == 0
    assert capsys.readouterr().out.strip() == "/fake/nvidia_icd.json"

    config = make_config()
    config.openxr.enabled = False
    config_path = tmp_path / "config.json"
    from openvrcardboard.config import save_config

    save_config(config, config_path)
    assert (
        app_module.main(
            ["--config", str(config_path), "--launch-xr", "/bin/true"]
        )
        == 2
    )
    assert "OpenXR is disabled" in capsys.readouterr().err


def test_cli_override_warnings_are_reported_before_launch_xr(
    tmp_path, monkeypatch
):
    import json

    from openvrcardboard import app as app_module
    from openvrcardboard.config import CONFIG_VERSION

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "phone": {
                    "imu_port": 39101,
                    "video_port": 39101,
                    "video_enabled": True,
                },
            }
        ),
        encoding="utf-8",
    )

    parser = app_module.build_parser()
    args = parser.parse_args(["--video"])
    config = make_config()
    config.phone.imu_port = 39101
    config.phone.video_port = 39101
    warnings = app_module.apply_overrides(config, args)
    assert config.phone.video_enabled is False
    assert any("phone.video_port must differ" in item for item in warnings)

    logged = []
    launched = []
    monkeypatch.setattr(
        app_module.LOGGER,
        "warning",
        lambda message, *values: logged.append(message % values),
    )
    monkeypatch.setattr(
        app_module,
        "run_xr_launch",
        lambda tokens, config, config_path: launched.append(tokens) or 0,
    )
    assert (
        app_module.main(
            [
                "--config",
                str(config_path),
                "--video",
                "--launch-xr",
                "/bin/true",
            ]
        )
        == 0
    )
    assert launched == [["/bin/true"]]
    assert any("phone.video_port must differ" in item for item in logged)


def test_runtime_launch_xr_application_switches_and_restores_capture_source(
    tmp_path, monkeypatch
):
    import subprocess
    import sys

    from openvrcardboard import xr_apps

    config = make_config()
    config.openxr.enabled = True
    config.phone.video_enabled = True
    config.phone.video_port = 39555
    config.phone.capture_source = "test"
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    _write_openxr_test_state(tmp_path)
    runtime._running = True
    started = []
    stopped = []
    stops = []

    class FakeVideo:
        running = True

        def __init__(self, source):
            self.source = source

        def stop(self):
            started[-1].running = False
            stopped.append(self.source)

    monkeypatch.setattr(
        runtime,
        "start_video",
        lambda: started.append(FakeVideo(config.phone.capture_source))
        or setattr(runtime, "video", started[-1]),
    )
    def fake_stop():
        stops.append(config.phone.capture_source)
        if runtime.video is not None:
            runtime.video.running = False
        runtime.video = None

    monkeypatch.setattr(runtime, "stop_video", fake_stop)

    def fake_launch(target, **kwargs):
        assert config.phone.capture_source == "openxr"
        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )

    monkeypatch.setattr(xr_apps, "launch_xr_application", fake_launch)
    try:
        process = runtime.launch_xr_application("example-xr --openxr")
        assert config.phone.capture_source == "openxr"
        runtime.stop()
        assert process.poll() is not None
        assert config.phone.capture_source == "test"
    finally:
        if "process" in locals() and process.poll() is None:
            process.kill()
        runtime.stop()


def test_runtime_watcher_activates_and_releases_cli_capture_requests(
    tmp_path, monkeypatch
):
    import threading

    config = make_config()
    config.phone.video_enabled = True
    config.phone.video_port = 39556
    config.phone.capture_source = "test"
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    runtime._running = True

    class FakeVideo:
        running = True

        def __init__(self, source):
            self.source = source

    def fake_start_video():
        runtime.video = FakeVideo(config.phone.capture_source)

    def fake_stop_video():
        if runtime.video is not None:
            runtime.video.running = False
        runtime.video = None

    monkeypatch.setattr(runtime, "start_video", fake_start_video)
    monkeypatch.setattr(runtime, "stop_video", fake_stop_video)
    runtime.video = FakeVideo("test")

    def wait_for(predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    runtime._capture_request_stop.clear()
    watcher = threading.Thread(
        target=runtime._watch_capture_requests, daemon=True
    )
    watcher.start()
    request = tmp_path / "xr-capture-requests" / "1234-test.req"
    try:
        request.parent.mkdir(parents=True, exist_ok=True)
        request.write_text("1234", encoding="utf-8")
        assert wait_for(
            lambda: config.phone.capture_source == "openxr"
            and runtime.video is not None
            and runtime.video.source == "openxr"
        )
        request.unlink()
        assert wait_for(
            lambda: config.phone.capture_source == "test"
            and runtime.video is not None
            and runtime.video.source == "test"
        )
    finally:
        runtime._capture_request_stop.set()
        watcher.join(timeout=2.0)
        request.unlink(missing_ok=True)
        runtime.stop()


def test_runtime_watcher_activates_for_external_capture_client(
    tmp_path, monkeypatch
):
    import threading

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        capture_port = int(probe.getsockname()[1])

    config = make_config()
    config.openxr.enabled = True
    config.openxr.capture_port = capture_port
    config.phone.video_enabled = True
    config.phone.video_port = 39557
    config.phone.capture_source = "test"
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    runtime._running = True

    class FakeVideo:
        running = True

        def __init__(self, source):
            self.source = source

    def fake_start_video():
        runtime.video = FakeVideo(config.phone.capture_source)

    def fake_stop_video():
        if runtime.video is not None:
            runtime.video.running = False
        runtime.video = None

    monkeypatch.setattr(runtime, "start_video", fake_start_video)
    monkeypatch.setattr(runtime, "stop_video", fake_stop_video)
    runtime.video = FakeVideo("test")

    def wait_for(predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    runtime.openxr.capture.start()
    client = None
    runtime._capture_request_stop.clear()
    watcher = threading.Thread(
        target=runtime._watch_capture_requests, daemon=True
    )
    watcher.start()
    try:
        client = socket.create_connection(
            ("127.0.0.1", capture_port), timeout=2.0
        )
        assert wait_for(
            lambda: config.phone.capture_source == "openxr"
            and runtime.video is not None
            and runtime.video.source == "openxr"
        )
        request = tmp_path / "xr-capture-requests" / "1234-test.req"
        request.parent.mkdir(parents=True, exist_ok=True)
        request.write_text("1234", encoding="utf-8")
        time.sleep(0.25)
        client.close()
        client = None
        time.sleep(0.25)
        # The temporary request keeps OpenXR active after the external client
        # disconnects.
        assert config.phone.capture_source == "openxr"
        assert runtime.video is not None
        assert runtime.video.source == "openxr"
        request.unlink()
        assert wait_for(
            lambda: config.phone.capture_source == "test"
            and runtime.video is not None
            and runtime.video.source == "test"
        )
    finally:
        if client is not None:
            client.close()
        request = tmp_path / "xr-capture-requests" / "1234-test.req"
        request.unlink(missing_ok=True)
        runtime._capture_request_stop.set()
        watcher.join(timeout=2.0)
        runtime.openxr.capture.stop()
        runtime.stop()


def test_cli_xr_launch_posts_capture_request_while_reusing_runtime(
    tmp_path, monkeypatch
):
    from openvrcardboard import app as app_module
    from openvrcardboard import openxr as openxr_module
    from openvrcardboard import xr_apps

    config = make_config()
    config.openxr.enabled = True
    config.phone.video_enabled = True
    config.phone.capture_source = "test"
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(openxr_module, "_port_is_open", lambda host, port: True)
    monkeypatch.setattr(
        xr_apps,
        "build_openxr_environment",
        lambda config, state_path=None: {"XR_RUNTIME_JSON": "/fake/manifest.json"},
    )
    seen = []

    def fake_launch(command, *, env, state_path, wait):
        requests = list((tmp_path / "xr-capture-requests").glob("*.req"))
        assert len(requests) == 1
        assert wait is True
        assert env["XR_RUNTIME_JSON"] == "/fake/manifest.json"
        seen.append((command, requests[0].read_text(encoding="utf-8")))
        return 0

    monkeypatch.setattr(xr_apps, "launch_xr_application", fake_launch)
    assert (
        app_module.run_xr_launch(["/bin/true"], config, config_path) == 0
    )
    assert seen and seen[0][0] == ("/bin/true",)
    assert seen[0][1].isdigit()
    assert not (tmp_path / "xr-capture-requests").exists()
