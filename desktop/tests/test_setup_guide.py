"""Setup checklist model and runtime integration."""

from __future__ import annotations

import copy
import dataclasses
import sys
import time
import types

import pytest

from openvrcardboard import integration
from openvrcardboard.config import AppConfig, validate_config
from openvrcardboard.runtime import Runtime
from openvrcardboard.setup_guide import (
    SETUP_STATE_BAD,
    SETUP_STATE_INFO,
    SETUP_STATE_OK,
    SETUP_STATE_WARN,
    evaluate_setup,
)


@pytest.fixture(autouse=True)
def _isolated_xdg_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))


def _quiet_config() -> AppConfig:
    config = AppConfig()
    config.camera.source = "synthetic"
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    config.phone.video_enabled = False
    config.phone.camera_enabled = False
    config.gamepad.enabled = False
    config.openxr.enabled = False
    return config


class _Status:
    def __init__(self, **values):
        defaults = {
            "phone_address": "",
            "phone_last_seen": 0.0,
            "phone_rate_hz": 0.0,
            "phone_accurate": True,
            "video_clients": 0,
            "video_fps": 0.0,
            "video_last_error": "",
            "driver_connected": False,
            "gamepads": [],
        }
        defaults.update(values)
        self.__dict__.update(defaults)


class _Store:
    def __init__(self, entries: int = 0, calibrated: bool = True):
        self.entries = entries
        self.calibrated = calibrated

    def count(self) -> int:
        return self.entries

    def get(self, key, width, height):
        return object() if self.calibrated else None


def test_evaluate_setup_orders_items_and_reports_next_step(tmp_path):
    config = _quiet_config()
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[],
    )
    ids = [item.id for item in report.items]
    assert ids == [
        "camera",
        "calibration",
        "boards",
        "phone",
        "phone_video",
        "gamepads",
    ]
    by_id = {item.id: item for item in report.items}
    assert by_id["camera"].state == SETUP_STATE_INFO
    assert by_id["camera"].action == "settings_camera"
    assert by_id["calibration"].state == SETUP_STATE_OK
    assert "synthetic" in by_id["calibration"].summary
    assert by_id["boards"].state == SETUP_STATE_INFO
    assert by_id["phone"].state == SETUP_STATE_INFO
    assert by_id["phone"].action == "phone_help"
    assert by_id["phone_video"].state == SETUP_STATE_INFO
    assert by_id["gamepads"].state == SETUP_STATE_INFO
    assert report.action_count == 0
    assert report.ok_count == 1
    assert report.total_count == len(ids)
    assert report.next_item is None

    payload = report.to_dict()
    assert payload["next_item"] is None
    assert payload["total_count"] == len(ids)
    assert payload["items"][1]["id"] == "calibration"
    assert payload["summary"] == f"1/{len(ids)} checks ready"

    config.tracking.markers_enabled = True
    warned = evaluate_setup(
        config,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[
            "board 'hmd' geometry is impossible or overlapping; using the default layout"
        ],
    )
    by_id = {item.id: item for item in warned.items}
    assert warned.items[0].id == "config"
    assert by_id["config"].state == SETUP_STATE_WARN
    assert by_id["boards"].state == SETUP_STATE_WARN
    assert by_id["boards"].action == "settings_boards"
    assert warned.next_item is not None
    assert warned.next_item.id == "config"
    assert warned.next_item.action == "open_settings"
    assert warned.action_count == 2
    assert "2 setup item(s) need attention" == warned.summary


def test_evaluate_setup_uses_default_camera_calibration_until_calibrated(tmp_path):
    config = _quiet_config()
    config.camera.source = "webcam"
    config.camera.calibration_file = "missing_calibration.json"
    report = evaluate_setup(
        config, base_dir=tmp_path, check_integration=False, validation_warnings=[]
    )
    item = report.item("calibration")
    assert item is not None
    assert item.state == SETUP_STATE_OK
    assert "Default camera calibration active" in item.summary
    assert f"{config.camera.horizontal_fov_deg:g}°" in item.summary
    assert item.action == "calibrate_camera"
    assert report.next_item is None

    # A readable calibration file is preferred when present.
    config.camera.calibration_file = "camera_calibration.json"
    path = tmp_path / "camera_calibration.json"
    path.write_text("{}", encoding="utf-8")
    report = evaluate_setup(
        config, base_dir=tmp_path, check_integration=False, validation_warnings=[]
    )
    assert report.item("calibration").state == SETUP_STATE_OK
    assert "Using camera_calibration.json" == report.item("calibration").summary

    # An unusable file for another lens degrades to the default, not a failure.
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[],
        runtime=types.SimpleNamespace(
            base_dir=tmp_path,
            warnings=[
                "camera calibration camera_calibration.json unusable "
                "(implausible focal length aspect ratio); using default 65° "
                "pinhole calibration"
            ],
            running=False,
        ),
    )
    item = report.item("calibration")
    assert item is not None
    assert item.state == SETUP_STATE_OK
    assert "Default camera calibration active" in item.summary
    assert "ignored camera_calibration.json" in item.summary


def test_evaluate_setup_integration_items_and_missing_registration(tmp_path):
    steamvr = tmp_path / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin").mkdir()
    driver = tmp_path / "installed_driver"
    driver.mkdir()
    (driver / "driver.vrdrivermanifest").write_text("{}", encoding="utf-8")
    active = tmp_path / "active_runtime.json"
    active.write_text(
        '{"runtime": {"name": "OpenVR Cardboard Monado"}}', encoding="utf-8"
    )
    state_path = tmp_path / "integration.json"
    integration.InstallState(
        steamvr=str(steamvr),
        driver=str(driver),
        openxr_active_runtime=str(active),
    ).save(state_path)

    config = _quiet_config()
    config.openxr.enabled = True
    config.phone.discovery_enabled = False
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
    )
    driver_item = report.item("steamvr_driver")
    openxr_item = report.item("openxr")
    assert driver_item is not None and driver_item.state == SETUP_STATE_OK
    assert driver_item.action == "open_integration"
    assert openxr_item is not None and openxr_item.state == SETUP_STATE_OK
    assert openxr_item.action == "open_integration"
    # OpenXR was enabled and registered, so it must not be the blocking step.
    assert report.next_item is not None
    assert report.next_item.id == "phone"

    # Without the integration check those rows are omitted entirely.
    no_integration = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        check_integration=False,
        validation_warnings=[],
        status=_Status(),
    )
    assert no_integration.item("steamvr_driver") is None
    assert no_integration.item("openxr") is None

    # Missing installation files produce repair warnings.
    active.unlink()
    (driver / "driver.vrdrivermanifest").unlink()
    broken = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
    )
    assert broken.item("steamvr_driver").state == SETUP_STATE_WARN
    assert "missing" in broken.item("steamvr_driver").summary
    assert broken.item("steamvr_driver").action == "open_integration"
    assert broken.item("openxr").state == SETUP_STATE_WARN
    assert broken.item("openxr").action == "open_integration"

    # A directory at the registration path is not a valid runtime file either.
    active.mkdir()
    directory = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
    )
    assert directory.item("openxr").state == SETUP_STATE_WARN
    assert "missing" in directory.item("openxr").summary
    assert directory.item("openxr").action == "open_integration"


def test_evaluate_setup_uses_actual_state_without_integration_record(tmp_path):
    steamvr = tmp_path / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin").mkdir()
    driver = steamvr / "drivers" / "openvrcardboard"
    driver.mkdir()
    (driver / "driver.vrdrivermanifest").write_text(
        '{"name": "openvrcardboard"}', encoding="utf-8"
    )
    active = (
        tmp_path
        / "xdg-config"
        / "openxr"
        / "1"
        / "active_runtime.json"
    )
    active.parent.mkdir(parents=True)
    active.write_text(
        '{"runtime": {"name": "OpenVR Cardboard Monado"}}', encoding="utf-8"
    )
    config = _quiet_config()
    config.openxr.enabled = True
    config.phone.discovery_enabled = False
    state_path = tmp_path / "missing-integration.json"

    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
        steamvr=steamvr,
    )
    driver_item = report.item("steamvr_driver")
    openxr_item = report.item("openxr")
    assert driver_item is not None and driver_item.state == SETUP_STATE_OK
    assert driver_item.summary == f"Installed at {driver}"
    assert openxr_item is not None and openxr_item.state == SETUP_STATE_OK
    assert openxr_item.summary == f"Registered at {active}"

    # Foreign files at the same paths are disclosed, not mistaken for ours.
    (driver / "driver.vrdrivermanifest").write_text(
        '{"name": "other-driver"}', encoding="utf-8"
    )
    active.write_text(
        '{"runtime": {"name": "SteamVR"}}', encoding="utf-8"
    )
    foreign = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
        steamvr=steamvr,
    )
    driver_item = foreign.item("steamvr_driver")
    openxr_item = foreign.item("openxr")
    assert driver_item is not None and driver_item.state == SETUP_STATE_WARN
    assert "belongs to another driver" in driver_item.summary
    assert openxr_item is not None and openxr_item.state == SETUP_STATE_WARN
    assert "Another OpenXR runtime is registered" in openxr_item.summary


def test_evaluate_setup_unregistered_openxr_points_at_integration(tmp_path):
    steamvr = tmp_path / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin").mkdir()
    config = _quiet_config()
    config.openxr.enabled = True
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=tmp_path / "integration.json",
        validation_warnings=[],
        status=_Status(),
        steamvr=steamvr,
    )
    openxr = report.item("openxr")
    assert openxr is not None and openxr.state == SETUP_STATE_WARN
    assert openxr.action == "open_integration"
    driver = report.item("steamvr_driver")
    assert driver is not None and driver.state == SETUP_STATE_WARN
    assert "SteamVR found" in driver.summary


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="bundled OpenXR runtime is Linux-only",
)
def test_evaluate_setup_distinguishes_missing_openxr_runtime(tmp_path, monkeypatch):
    config = _quiet_config()
    config.openxr.enabled = True

    # The runtime files exist but were never registered: point at the
    # one-click registration action.
    monkeypatch.setattr(
        integration, "bundled_paths", lambda: (None, tmp_path / "openxr")
    )
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=tmp_path / "integration.json",
        validation_warnings=[],
        status=_Status(),
    )
    openxr = report.item("openxr")
    assert openxr is not None and openxr.state == SETUP_STATE_WARN
    assert openxr.summary == "Bundled OpenXR runtime is not registered"
    assert openxr.action == "open_integration"
    assert openxr.action_label == "Register OpenXR runtime…"
    assert "Register OpenXR runtime" in openxr.guidance

    # Without the bundled runtime files the user needs package guidance
    # instead of an impossible registration step or build instructions.
    monkeypatch.setattr(integration, "bundled_paths", lambda: (None, None))
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=tmp_path / "integration.json",
        validation_warnings=[],
        status=_Status(),
    )
    openxr = report.item("openxr")
    assert openxr is not None and openxr.state == SETUP_STATE_WARN
    assert "missing" in openxr.summary
    assert openxr.action == "open_integration"
    assert "portable" in openxr.guidance.lower()
    assert "build" not in openxr.guidance.lower()


def test_evaluate_setup_phone_connection_and_phone_camera(tmp_path):
    config = _quiet_config()
    config.phone.camera_enabled = True
    runtime = types.SimpleNamespace(
        base_dir=tmp_path,
        warnings=[],
        running=True,
        pairing_store=_Store(1),
        discovery=types.SimpleNamespace(running=True),
        video=None,
        phone_camera=types.SimpleNamespace(
            status=lambda: {
                "running": True,
                "connected": True,
                "error": "",
            },
            camera_key=lambda: "phone:Pixel:0",
            camera_name=lambda: "Pixel rear",
        ),
        phone_calibrations=_Store(1, calibrated=True),
        gamepads=None,
    )
    status = _Status(
        phone_address="192.168.1.20",
        phone_last_seen=time.monotonic(),
        phone_rate_hz=120.0,
    )
    tracking = {
        "running": True,
        "camera": {
            "error": "",
            "opened": True,
            "source": "webcam",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
        },
    }
    report = evaluate_setup(
        config,
        runtime=runtime,
        check_integration=False,
        validation_warnings=[],
        status=status,
        tracking=tracking,
    )
    phone = report.item("phone")
    assert phone is not None and phone.state == SETUP_STATE_OK
    assert "192.168.1.20" in phone.summary
    assert "120 Hz" in phone.summary
    camera = report.item("camera")
    assert camera is not None and camera.state == SETUP_STATE_OK
    assert "webcam" in camera.summary
    phone_camera = report.item("phone_camera")
    assert phone_camera is not None and phone_camera.state == SETUP_STATE_OK
    assert "Pixel rear" in phone_camera.summary
    assert phone_camera.action == "calibrate_phone_camera"
    assert report.next_item is None

    runtime.phone_calibrations = _Store(1, calibrated=False)
    report = evaluate_setup(
        config,
        runtime=runtime,
        check_integration=False,
        validation_warnings=[],
        status=status,
        tracking=tracking,
    )
    phone_camera = report.item("phone_camera")
    assert phone_camera is not None and phone_camera.state == SETUP_STATE_OK
    assert "default calibration" in phone_camera.summary
    assert phone_camera.action == "calibrate_phone_camera"


def test_evaluate_setup_uses_default_phone_calibration_when_uncalibrated(tmp_path):
    config = _quiet_config()
    config.camera.source = "webcam"
    config.phone.camera_enabled = True
    runtime = types.SimpleNamespace(
        base_dir=tmp_path,
        warnings=[],
        running=True,
        pairing_store=_Store(0),
        discovery=None,
        video=None,
        phone_camera=types.SimpleNamespace(
            status=lambda: {
                "running": True,
                "connected": True,
                "error": "",
                "height": 1080,
            },
            camera_key=lambda: "phone:Xiaomi M2012K11AG:0",
            camera_name=lambda: "Xiaomi M2012K11AG rear camera",
            horizontal_fov=lambda: 68.4,
        ),
        phone_calibrations=_Store(0, calibrated=False),
        gamepads=None,
    )
    tracking = {
        "running": True,
        "camera": {
            "error": "",
            "opened": True,
            "source": "phone",
            "width": 1920,
            "height": 1080,
            "fps": 200.0,
        },
    }
    report = evaluate_setup(
        config,
        runtime=runtime,
        check_integration=False,
        validation_warnings=[],
        status=_Status(),
        tracking=tracking,
    )
    calibration = report.item("calibration")
    assert calibration is not None
    assert calibration.state == SETUP_STATE_OK
    assert "Default phone calibration active" in calibration.summary
    assert "68.4°" in calibration.summary
    assert calibration.action == "calibrate_phone_camera"
    phone_camera = report.item("phone_camera")
    assert phone_camera is not None
    assert phone_camera.state == SETUP_STATE_OK
    assert "default calibration" in phone_camera.summary


def test_evaluate_setup_reports_phone_camera_error(tmp_path):
    config = _quiet_config()
    config.phone.camera_enabled = True
    runtime = types.SimpleNamespace(
        base_dir=tmp_path,
        warnings=[],
        running=True,
        pairing_store=_Store(0),
        discovery=types.SimpleNamespace(running=True),
        video=None,
        phone_camera=types.SimpleNamespace(
            status=lambda: {
                "running": True,
                "connected": False,
                "error": "camera decoder unavailable",
            },
            camera_key=lambda: "",
            camera_name=lambda: "",
        ),
        phone_calibrations=_Store(0, calibrated=False),
        gamepads=None,
    )
    report = evaluate_setup(
        config,
        runtime=runtime,
        check_integration=False,
        validation_warnings=[],
        status=_Status(),
        tracking={
            "running": True,
            "camera": {
                "error": "",
                "opened": True,
                "source": "webcam",
                "width": 1280,
                "height": 720,
                "fps": 30.0,
            },
        },
    )
    item = report.item("phone_camera")
    assert item is not None
    assert item.state == SETUP_STATE_BAD
    assert item.summary == "camera decoder unavailable"
    assert item.action == "settings_phone"
    assert report.next_item is not None
    assert report.next_item.id == "phone_camera"


def test_evaluate_setup_reports_unavailable_tracking_engines(tmp_path, monkeypatch):
    config = _quiet_config()
    config.tracking.markers_enabled = True
    config.tracking.hands_enabled = True
    config.tracking.body_enabled = True
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace())
    monkeypatch.setattr(
        "openvrcardboard.setup_guide.importlib.util.find_spec",
        lambda name: None,
    )
    runtime = types.SimpleNamespace(
        base_dir=tmp_path,
        warnings=[],
        running=False,
    )
    report = evaluate_setup(
        config,
        runtime=runtime,
        check_integration=False,
        validation_warnings=[],
        status=_Status(),
        tracking={"running": False, "camera": {}},
    )
    engines = report.item("tracking_engines")
    assert engines is not None
    assert engines.state == SETUP_STATE_BAD
    assert "ArUco markers" in engines.summary
    assert "MediaPipe hands" in engines.summary
    assert "MediaPipe body" in engines.summary
    assert engines.action == "settings_tracking"


def test_runtime_setup_report_is_cached_and_invalidated(tmp_path, monkeypatch):
    import openvrcardboard.runtime as runtime_module

    calls = []
    real_evaluate = runtime_module.evaluate_setup

    def counting_evaluate(*args, **kwargs):
        calls.append(kwargs.get("check_integration"))
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "evaluate_setup", counting_evaluate)

    config = _quiet_config()
    config.phone.discovery_enabled = False
    config.phone.usb_bridge = False
    config.ui.start_tracking_on_launch = False
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    try:
        first = runtime.setup_report()
        assert len(calls) == 1
        assert calls[-1] is True
        # A cached report is returned within the max age.
        assert runtime.setup_report() is first
        assert len(calls) == 1

        # Asking for a live-only report first must not poison the cache for a
        # caller that needs integration checks.
        runtime.invalidate_setup()
        live_only = runtime.setup_report(check_integration=False)
        assert len(calls) == 2
        assert calls[-1] is False
        assert live_only.item("openxr") is None
        with_integration = runtime.setup_report(check_integration=True)
        assert len(calls) == 3
        assert calls[-1] is True
        assert with_integration.item("openxr") is not None

        # Forgetting paired phones invalidates the cache.
        runtime.pairing_store.add_peer("phone-1", "Test Phone", "paired-token")
        runtime.invalidate_setup()
        runtime.setup_report()
        calls_before = len(calls)
        assert runtime.clear_paired_phones() == 1
        runtime.setup_report()
        assert len(calls) == calls_before + 1

        diagnostics = runtime.diagnostics()
        assert diagnostics["setup"]["summary"] == runtime.setup_report().summary
        assert "items" in diagnostics["setup"]
        assert diagnostics["integration"]["installed"] is False
        assert diagnostics["integration"]["cleanup_available"] is False
        assert "foreign_openxr_runtime" in diagnostics["integration"]
    finally:
        runtime.stop()


def test_runtime_diagnostics_refreshes_cached_setup_report(tmp_path):
    config = _quiet_config()
    config.phone.discovery_enabled = True
    config.phone.usb_bridge = False
    config.ui.start_tracking_on_launch = False
    runtime = Runtime(config, config_path=tmp_path / "config.json")
    try:
        first = runtime.setup_report(check_integration=False)
        assert first.item("phone").summary == "No phone paired yet"

        # The UI cache is still fresh, but diagnostics must describe the
        # current configuration rather than returning the older report.
        config.phone.discovery_enabled = False
        diagnostics = runtime.diagnostics()
        phone = next(
            item
            for item in diagnostics["setup"]["items"]
            if item["id"] == "phone"
        )
        assert phone["summary"] == "Automatic phone discovery is disabled"
    finally:
        runtime.stop()


def test_evaluate_setup_ignores_non_finite_status_values(tmp_path):
    config = _quiet_config()
    config.phone.video_enabled = True
    runtime = types.SimpleNamespace(
        base_dir=tmp_path,
        warnings=[],
        running=True,
        video=types.SimpleNamespace(running=True),
        pairing_store=None,
        discovery=types.SimpleNamespace(running=True),
        phone_camera=None,
        phone_calibrations=None,
        gamepads=None,
    )
    status = _Status(
        phone_address="192.168.1.20",
        phone_last_seen=float("inf"),
        phone_rate_hz=float("nan"),
        video_clients=1,
        video_fps=float("nan"),
    )
    tracking = {
        "running": True,
        "camera": {
            "opened": True,
            "source": "webcam",
            "width": 1280,
            "height": 720,
            "fps": float("nan"),
        },
    }
    report = evaluate_setup(
        config,
        runtime=runtime,
        base_dir=tmp_path,
        status=status,
        tracking=tracking,
        check_integration=False,
        validation_warnings=[],
    )
    camera = report.item("camera")
    assert camera is not None and camera.state == SETUP_STATE_OK
    assert "nan" not in camera.summary.lower()
    assert "NaN" not in camera.summary
    phone = report.item("phone")
    assert phone is not None
    assert "not connected" in phone.summary.lower() or "no phone" in phone.summary.lower()
    assert "inf" not in phone.summary.lower()
    video = report.item("phone_video")
    assert video is not None
    assert "0.0 fps" in video.summary
    assert "nan" not in video.summary.lower()


def test_evaluate_setup_treats_calibration_directory_as_missing(tmp_path):
    config = _quiet_config()
    config.camera.source = "webcam"
    config.camera.calibration_file = "calibration_folder"
    (tmp_path / "calibration_folder").mkdir()
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[],
    )
    item = report.item("calibration")
    assert item is not None
    assert item.state == SETUP_STATE_OK
    assert "Default camera calibration active" in item.summary
    assert item.action == "calibrate_camera"


def test_evaluate_setup_connected_phone_ok_with_discovery_disabled(tmp_path):
    config = _quiet_config()
    config.phone.discovery_enabled = False
    runtime = types.SimpleNamespace(
        base_dir=tmp_path,
        warnings=[],
        running=True,
        pairing_store=_Store(0),
        discovery=None,
        video=None,
        phone_camera=None,
        phone_calibrations=None,
        gamepads=None,
    )
    connected = _Status(
        phone_address="192.168.1.7",
        phone_last_seen=time.monotonic(),
        phone_rate_hz=60.0,
    )
    report = evaluate_setup(
        config,
        runtime=runtime,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[],
        status=connected,
    )
    phone = report.item("phone")
    assert phone is not None
    assert phone.state == SETUP_STATE_OK
    assert "192.168.1.7" in phone.summary
    assert "connected and streaming" in phone.guidance
    assert report.next_item is None

    report = evaluate_setup(
        config,
        runtime=runtime,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[],
        status=_Status(),
    )
    phone = report.item("phone")
    assert phone is not None
    assert phone.state == SETUP_STATE_WARN
    assert "discovery is disabled" in phone.summary


def test_evaluate_setup_marker_controller_guidance_is_generic(tmp_path):
    config = _quiet_config()
    config.tracking.markers_enabled = True
    config.gamepad.enabled = True
    config.phone.discovery_enabled = False
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        check_integration=False,
        validation_warnings=[],
        status=_Status(),
    )
    item_ids = [item.id for item in report.items]
    assert item_ids == [
        "camera",
        "calibration",
        "boards",
        "phone",
        "phone_video",
        "gamepads",
    ]
    boards = report.item("boards")
    assert boards is not None and boards.state == SETUP_STATE_OK
    assert "left-controller" in boards.guidance
    assert "right-controller" in boards.guidance
    assert str(config.tracking.left_marker_id) in boards.guidance
    assert str(config.tracking.right_marker_id) in boards.guidance

    gamepads = report.item("gamepads")
    assert gamepads is not None and gamepads.state == SETUP_STATE_INFO
    assert "Marker boards" in gamepads.guidance
    assert "Xbox-style pad per hand" in gamepads.guidance
    assert "6DoF" in gamepads.guidance


def test_phone_camera_fov_rejects_overflowing_values():
    from openvrcardboard.setup_guide import _phone_camera_fov

    config = _quiet_config()
    config.camera.horizontal_fov_deg = 10**400
    receiver = types.SimpleNamespace(horizontal_fov=lambda: 10**400)
    assert _phone_camera_fov(receiver, config) == pytest.approx(65.0)


def test_evaluate_setup_discovers_steamvr_once_and_honors_status_override(
    tmp_path, monkeypatch
):
    steamvr = tmp_path / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin").mkdir()
    config = _quiet_config()
    config.openxr.enabled = True
    config.phone.discovery_enabled = False
    state_path = tmp_path / "integration.json"

    calls = []
    real_find = integration.find_steamvr

    def counting_find(explicit=None):
        calls.append(explicit)
        return real_find(explicit)

    monkeypatch.setattr(integration, "find_steamvr", counting_find)
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
        steamvr=steamvr,
    )
    driver = report.item("steamvr_driver")
    assert driver is not None and driver.state == SETUP_STATE_WARN
    assert f"SteamVR found at {steamvr}" in driver.summary
    assert calls == [steamvr]

    # A monkeypatched status wrapper keeps working; failures still fall back
    # to discovery so the checklist reports SteamVR accurately.
    status_calls = []

    def failing_status(*args, **kwargs):
        status_calls.append((args, kwargs))
        raise RuntimeError("state unreadable")

    monkeypatch.setattr(integration, "status", failing_status)
    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        integration_state_path=state_path,
        validation_warnings=[],
        status=_Status(),
        steamvr=steamvr,
    )
    assert len(status_calls) == 1
    driver = report.item("steamvr_driver")
    assert driver is not None and driver.state == SETUP_STATE_WARN
    assert f"SteamVR found at {steamvr}" in driver.summary


def test_evaluate_setup_validation_probe_matches_and_preserves_config(tmp_path):
    config = _quiet_config()
    config.camera.source = "hologram"
    config.camera.position = [1.0, "bad", 3.0]
    config.tracking.left_marker_id = 1
    config.tracking.tracker_roles = "waist"
    config.tracking.marker_offsets = {"hmd": "bad", "left": [1, 2, 3]}
    config.phone.capture_region = "full"
    config.openxr.enabled = True
    config.openxr.remote_port = 40000
    config.openxr.capture_port = 40000
    config.driver.controller_profile = "odd"
    original = copy.deepcopy(dataclasses.asdict(config))
    expected_warnings = validate_config(copy.deepcopy(config))

    report = evaluate_setup(
        config,
        base_dir=tmp_path,
        check_integration=False,
        status=_Status(),
    )
    assert list(report.warnings) == expected_warnings
    assert dataclasses.asdict(config) == original
    assert config.camera.source == "hologram"
    assert config.camera.position == [1.0, "bad", 3.0]
    assert config.tracking.left_marker_id == 1
    assert config.tracking.tracker_roles == "waist"
    assert config.tracking.marker_offsets == {"hmd": "bad", "left": [1, 2, 3]}
    assert config.phone.capture_region == "full"
    assert config.openxr.remote_port == 40000
    assert config.openxr.capture_port == 40000
    assert config.driver.controller_profile == "odd"
    config_item = report.item("config")
    assert config_item is not None
    assert config_item.state == SETUP_STATE_WARN
    assert "camera source" in config_item.summary
