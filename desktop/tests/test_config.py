import dataclasses
import importlib.util
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pytest

from openvrcardboard import config as config_module
from openvrcardboard.camera_modes import DEFAULT_CAMERA_MODE
from openvrcardboard.config import (
    CONFIG_VERSION,
    AppConfig,
    load_config,
    save_config,
    validate_config,
)


def test_default_boards_use_disjoint_five_id_ranges():
    config = AppConfig()
    validate_config(config)
    assert CONFIG_VERSION == 8
    assert (config.tracking.hmd_marker_id, config.tracking.left_marker_id) == (0, 5)
    assert config.tracking.right_marker_id == 10
    assert config.camera.dictionary == "DICT_3X3_15"
    hmd = config.tracking.boards.hmd
    assert hmd.width_m == pytest.approx(0.200)
    assert hmd.height_m == pytest.approx(0.112)
    assert hmd.central_marker_m == pytest.approx(0.080)
    assert hmd.peripheral_marker_m == pytest.approx(0.040)
    assert (hmd.peripheral_x_m, hmd.peripheral_y_m) == pytest.approx((0.070, 0.026))


def test_synthetic_camera_forces_known_geometry():
    config = AppConfig()
    config.camera.source = "synthetic"
    warnings = validate_config(config)
    assert config.camera.horizontal_fov_deg == pytest.approx(65.0)
    assert config.camera.dictionary == "DICT_3X3_15"
    assert config.camera.position == [0.0, 1.02, -2.60]
    assert config.camera.rotation == [0.0, 1.0, 0.0, 0.0]
    assert config.camera.max_reprojection_error == pytest.approx(8.0)
    assert config.camera.marker_detection_width == 0
    assert any("synthetic camera forces" in warning for warning in warnings)


def test_phone_stream_defaults_to_120fps_and_ignores_removed_token(tmp_path):
    config = AppConfig()
    assert config.phone.fps == 120
    config.phone.fps = 240
    assert validate_config(config) == []
    assert config.phone.fps == 240

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "phone": {"fps": 120, "token": "stale-shared-token"},
            }
        ),
        encoding="utf-8",
    )
    loaded, warnings = load_config(path)
    assert loaded.phone.fps == 120
    assert not hasattr(loaded.phone, "token")
    assert not any("token" in warning for warning in warnings)


def test_phone_camera_defaults_and_port_collision():
    config = AppConfig()
    assert (
        config.camera.width,
        config.camera.height,
        config.camera.fps,
    ) == (
        DEFAULT_CAMERA_MODE.width,
        DEFAULT_CAMERA_MODE.height,
        DEFAULT_CAMERA_MODE.fps,
    )
    assert config.phone.camera_enabled is True
    assert config.phone.camera_port == 8766
    assert config.phone.camera_bitrate_mbps == pytest.approx(40.0)
    assert not hasattr(config.phone, "camera_width")
    assert not hasattr(config.phone, "camera_height")
    assert not hasattr(config.phone, "camera_fps")
    assert config.phone.camera_timeout_s == pytest.approx(0.5)
    assert validate_config(config) == []

    config.phone.camera_port = config.phone.video_port
    warnings = validate_config(config)
    assert config.phone.camera_enabled is False
    assert any("phone.camera_port must differ" in warning for warning in warnings)


def test_phone_camera_settings_are_clamped():
    config = AppConfig()
    config.phone.camera_port = 0
    config.phone.camera_bitrate_mbps = 500.0
    config.phone.camera_timeout_s = 0.0
    validate_config(config)
    assert config.phone.camera_port == 1
    assert config.phone.camera_bitrate_mbps == pytest.approx(200.0)
    assert config.phone.camera_timeout_s == pytest.approx(0.1)


def test_prediction_strength_is_clamped_and_legacy_field_ignored(tmp_path):
    config = AppConfig()
    assert config.tracking.pose_prediction_strength == 100
    assert not hasattr(config.tracking, "pose_prediction_ms")
    config.tracking.pose_prediction_strength = 500
    validate_config(config)
    assert config.tracking.pose_prediction_strength == 100
    config.tracking.pose_prediction_strength = -5
    validate_config(config)
    assert config.tracking.pose_prediction_strength == 0

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION - 1,
                "tracking": {"pose_prediction_ms": 35},
            }
        ),
        encoding="utf-8",
    )
    loaded, warnings = load_config(path)
    assert loaded.tracking.pose_prediction_strength == 100
    assert any("migrating configuration" in warning for warning in warnings)


def test_comfort_filter_settings_are_clamped():
    config = AppConfig()
    config.tracking.marker_static_noise_scale = 4.0
    config.tracking.marker_output_smoothing_hz = -3.0
    config.tracking.marker_process_noise = -1.0
    validate_config(config)
    assert config.tracking.marker_static_noise_scale == pytest.approx(1.0)
    assert config.tracking.marker_output_smoothing_hz == pytest.approx(0.0)
    assert config.tracking.marker_process_noise == pytest.approx(0.05)
    assert config.tracking.marker_adaptive_noise is True


def test_unknown_camera_source_falls_back_to_webcam():
    config = AppConfig()
    config.camera.source = "webcam"
    assert validate_config(config) == []
    config.camera.source = "hologram"
    warnings = validate_config(config)
    assert config.camera.source == "webcam"
    assert any("camera source" in warning for warning in warnings)


def test_openxr_capture_enables_bridge_and_forces_sbs():
    config = AppConfig()
    config.camera.source = "synthetic"
    config.openxr.enabled = False
    config.phone.capture_source = "openxr"
    config.phone.layout = "mono"
    warnings = validate_config(config)
    assert config.openxr.enabled is True
    assert config.phone.layout == "sbs"
    assert any("OpenXR capture requires" in warning for warning in warnings)
    assert config.openxr.remote_port == 4242
    assert config.openxr.capture_port == 39102
    assert config.openxr.manage_service is True


def test_openxr_ports_must_differ():
    config = AppConfig()
    config.openxr.enabled = True
    config.openxr.remote_port = 40000
    config.openxr.capture_port = 40000
    warnings = validate_config(config)
    assert (config.openxr.remote_port, config.openxr.capture_port) == (4242, 39102)
    assert any("ports are the same" in warning for warning in warnings)


def test_synthetic_gamepads_allow_shared_index():
    config = AppConfig()
    config.gamepad.synthetic = True
    config.gamepad.left_index = 0
    config.gamepad.right_index = 0
    warnings = validate_config(config)
    assert not any("same index" in warning for warning in warnings)


def test_overlapping_board_ids_are_repaired():
    config = AppConfig()
    config.tracking.left_marker_id = 1
    warnings = validate_config(config)
    assert (config.tracking.hmd_marker_id, config.tracking.left_marker_id) == (0, 5)
    assert config.tracking.right_marker_id == 10
    assert any("disjoint five-ID ranges" in warning for warning in warnings)


def test_board_ids_respect_dictionary_capacity():
    config = AppConfig()
    config.camera.dictionary = "DICT_4X4_50"
    config.tracking.right_marker_id = 48
    warnings = validate_config(config)
    assert config.tracking.right_marker_id == 10
    assert any("disjoint five-ID ranges" in warning for warning in warnings)


def test_impossible_board_geometry_falls_back_to_defaults():
    config = AppConfig()
    config.tracking.boards.hmd.peripheral_y_m = 0.06
    warnings = validate_config(config)
    assert config.tracking.boards.hmd.peripheral_y_m == pytest.approx(0.026)
    assert any("geometry is impossible" in warning for warning in warnings)


def test_board_geometry_rejects_horizontally_overlapping_peripherals():
    config = AppConfig()
    board = config.tracking.boards.hmd
    board.height_m = 0.2
    board.central_marker_m = 0.04
    board.peripheral_marker_m = 0.04
    board.peripheral_x_m = 0.015
    board.peripheral_y_m = 0.06
    warnings = validate_config(config)
    defaults = AppConfig().tracking.boards.hmd
    assert board.peripheral_x_m == pytest.approx(defaults.peripheral_x_m)
    assert board.peripheral_y_m == pytest.approx(defaults.peripheral_y_m)
    assert any("geometry is impossible" in warning for warning in warnings)


def test_board_mounting_rotation_is_normalised():
    config = AppConfig()
    config.tracking.boards.hmd.object_rotation = [2.0, 0.0, 0.0, 0.0]
    validate_config(config)
    assert config.tracking.boards.hmd.object_rotation == pytest.approx(
        [1.0, 0.0, 0.0, 0.0]
    )


def test_config_round_trips_board_geometry(tmp_path):
    config = AppConfig()
    config.tracking.boards.left.peripheral_x_m = 0.072
    config.tracking.boards.right.object_position = [0.0, -0.02, 0.01]
    path = save_config(config, tmp_path / "config.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["config_version"] == CONFIG_VERSION
    loaded, warnings = load_config(path)
    assert loaded.tracking.boards.left.peripheral_x_m == pytest.approx(0.072)
    assert loaded.tracking.boards.right.object_position == pytest.approx(
        [0.0, -0.02, 0.01]
    )
    assert not any("configuration version" in warning for warning in warnings)


def test_unknown_dictionary_falls_back_to_default():
    config = AppConfig()
    config.camera.dictionary = "DICT_QUANTUM_9"
    warnings = validate_config(config)
    assert config.camera.dictionary == "DICT_3X3_15"
    assert any("unknown ArUco dictionary" in warning for warning in warnings)


def test_phone_encoder_rejects_aliases():
    config = AppConfig()
    for alias in ("cpu", "libx264", "software"):
        config.phone.encoder = alias
        warnings = validate_config(config)
        assert config.phone.encoder == "auto"
        assert any("unknown phone encoder" in warning for warning in warnings)


def test_newer_config_version_starts_fresh(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION + 1,
                "camera": {"width": 1280},
            }
        ),
        encoding="utf-8",
    )
    config, warnings = load_config(path)
    assert config.camera.width == AppConfig().camera.width
    assert any("is newer than supported version" in warning for warning in warnings)


def test_malformed_config_values_are_ignored_without_crashing(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "camera": {
                    "width": "wide",
                    "position": [1.0, "bad", 3.0],
                    "mirror_preview": "yes",
                    "fourcc": 7,
                },
                "tracking": {
                    "tracker_roles": "waist",
                    "marker_offsets": {"hmd": "not-a-vector", "left": [1, 2, 3]},
                    "hands_enabled": 1,
                },
                "phone": {
                    "capture_region": "full",
                    "device": "ignored?",
                },
                "ui": "not-an-object",
            }
        ),
        encoding="utf-8",
    )
    config, warnings = load_config(path)
    defaults = AppConfig()
    assert config.camera.width == defaults.camera.width
    assert config.camera.position == defaults.camera.position
    assert config.camera.mirror_preview is defaults.camera.mirror_preview
    assert config.camera.fourcc == defaults.camera.fourcc
    assert config.tracking.tracker_roles[:6] == defaults.tracking.tracker_roles
    assert len(config.tracking.tracker_roles) == 16
    assert config.tracking.marker_offsets["left"] == pytest.approx([1.0, 2.0, 3.0])
    assert "hmd" not in config.tracking.marker_offsets
    assert config.tracking.hands_enabled is True
    assert config.phone.capture_region == []
    assert config.ui.preview_fps == defaults.ui.preview_fps
    assert any("camera.width" in warning for warning in warnings)
    assert any("ui" in warning for warning in warnings)
    # A malformed file must still produce a config that can be re-saved.
    save_config(config, tmp_path / "clean.json")


def test_load_config_handles_overflowing_numbers_without_crashing(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "camera": {
                    "focus": 10**400,
                    "position": [10**400, 1.0, 2.0],
                },
                "tracking": {
                    "smoothing_min_cutoff": -(10**400),
                    "marker_offsets": {
                        "hmd": [10**400, 1, 2],
                        "left": [1, 2, 3],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    config, warnings = load_config(path)
    defaults = AppConfig()
    assert config.camera.focus == pytest.approx(defaults.camera.focus)
    assert config.camera.position == defaults.camera.position
    assert config.tracking.smoothing_min_cutoff == pytest.approx(
        defaults.tracking.smoothing_min_cutoff
    )
    assert config.tracking.marker_offsets == {"left": [1.0, 2.0, 3.0]}
    assert (
        "ignoring invalid config value for camera.focus: expected float"
        in warnings
    )
    assert (
        "ignoring invalid config value for camera.position: expected list[float]"
        in warnings
    )
    assert (
        "ignoring invalid config value for tracking.smoothing_min_cutoff: "
        "expected float" in warnings
    )
    assert "ignoring invalid config entry tracking.marker_offsets['hmd']" in warnings
    clean = save_config(config, tmp_path / "clean.json")
    reloaded, reload_warnings = load_config(clean)
    assert reload_warnings == []
    assert dataclasses.asdict(reloaded) == dataclasses.asdict(config)


def test_load_config_non_finite_version_falls_back_to_migration(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        '{"config_version": 1e400, "camera": {"width": 1280}}',
        encoding="utf-8",
    )
    config, warnings = load_config(path)
    assert config.config_version == CONFIG_VERSION
    assert config.camera.width == 1280
    assert any(
        "migrating configuration from version 0" in warning
        for warning in warnings
    )


def test_validate_config_handles_overflowing_assigned_values():
    config = AppConfig()
    config.camera.focus = 10**400
    config.camera.width = float("inf")
    config.camera.height = float("-inf")
    config.phone.capture_region = [float("inf"), 0, 640, 480]
    config.camera.position = [10**400, 1.0, 2.0]
    config.tracking.marker_offsets = {
        "hmd": [10**400, 1.0, 2.0],
        "left": [1.0, 2.0, 3.0],
    }
    config.tracking.boards.hmd.object_rotation = [10**200, 0.0, 0.0, 0.0]
    warnings = validate_config(config)
    assert config.camera.focus == pytest.approx(-1.0)
    assert config.camera.width == 320
    assert config.camera.height == 240
    assert config.phone.capture_region == []
    assert config.camera.position == [0.0, 1.5, -1.5]
    assert config.tracking.marker_offsets == {"left": [1.0, 2.0, 3.0]}
    assert config.tracking.boards.hmd.object_rotation == pytest.approx(
        [1.0, 0.0, 0.0, 0.0]
    )
    assert any(
        "capture_region must contain integers" in warning
        for warning in warnings
    )
    assert validate_config(config) == []


def test_driver_and_imu_udp_port_collision_repairs_imu_port():
    config = AppConfig()
    config.phone.imu_port = config.driver.udp_port
    warnings = validate_config(config)
    assert config.driver.udp_port == 39100
    assert config.phone.imu_port != config.driver.udp_port
    assert config.phone.imu_port not in {
        config.phone.video_port,
        config.phone.camera_port,
        config.phone.discovery_port,
        config.openxr.remote_port,
        config.openxr.capture_port,
    }
    assert any(
        "driver.udp_port and phone.imu_port are both 39100" in warning
        and "using phone.imu_port=" in warning
        for warning in warnings
    )
    assert validate_config(config) == []


def test_phone_video_port_collision_with_imu_disables_video():
    config = AppConfig()
    config.phone.video_port = config.phone.imu_port
    warnings = validate_config(config)
    assert config.phone.video_enabled is False
    assert any(
        "phone.video_port must differ from phone.imu_port" in warning
        for warning in warnings
    )


@pytest.mark.parametrize("field", ("remote_port", "capture_port"))
def test_imu_port_collision_with_openxr_repairs_imu_port(field):
    config = AppConfig()
    config.openxr.enabled = True
    config.phone.imu_port = getattr(config.openxr, field)
    warnings = validate_config(config)
    assert config.phone.imu_port not in {
        config.driver.udp_port,
        config.phone.video_port,
        config.phone.camera_port,
        config.phone.discovery_port,
        config.openxr.remote_port,
        config.openxr.capture_port,
    }
    assert any(
        "phone.imu_port must differ from openxr.capture_port and "
        "openxr.remote_port" in warning
        for warning in warnings
    )
    assert validate_config(config) == []


def test_driver_udp_port_collision_disables_phone_discovery():
    config = AppConfig()
    config.phone.discovery_port = config.driver.udp_port
    warnings = validate_config(config)
    assert config.phone.discovery_enabled is False
    assert any(
        "phone.discovery_port must differ from driver.udp_port" in warning
        for warning in warnings
    )


@pytest.mark.parametrize(
    ("field", "openxr_field", "enabled_field", "service"),
    (
        ("camera_port", "remote_port", "camera_enabled", "phone.camera_port"),
        ("video_port", "capture_port", "video_enabled", "phone.video_port"),
        ("discovery_port", "remote_port", "discovery_enabled", "phone.discovery_port"),
    ),
)
def test_phone_tcp_service_collisions_with_openxr_are_disabled(
    field, openxr_field, enabled_field, service
):
    config = AppConfig()
    config.openxr.enabled = True
    setattr(config.phone, field, getattr(config.openxr, openxr_field))
    warnings = validate_config(config)
    assert getattr(config.phone, enabled_field) is False
    assert any(
        f"{service} must differ from openxr.capture_port and openxr.remote_port"
        in warning
        for warning in warnings
    )


def test_openxr_ports_do_not_disable_phone_services_when_openxr_is_off():
    config = AppConfig()
    config.openxr.enabled = False
    config.phone.camera_port = config.openxr.remote_port
    config.phone.video_port = config.openxr.capture_port
    warnings = validate_config(config)
    assert config.phone.camera_enabled is True
    assert config.phone.video_enabled is True
    assert config.phone.discovery_enabled is True
    assert warnings == []


def test_phone_discovery_defaults_avoid_other_service_ports():
    config = AppConfig()
    assert config.phone.discovery_enabled is True
    assert config.phone.discovery_port == 39103
    assert config.phone.usb_bridge is True
    assert config.phone.discovery_port != config.openxr.capture_port
    assert validate_config(config) == []


def test_phone_discovery_port_collisions_disable_discovery():
    config = AppConfig()
    config.phone.discovery_port = config.phone.imu_port
    warnings = validate_config(config)
    assert config.phone.discovery_enabled is False
    assert any("phone.discovery_port must differ from phone.imu_port" in w for w in warnings)

    config = AppConfig()
    config.openxr.enabled = True
    config.phone.discovery_port = config.openxr.capture_port
    warnings = validate_config(config)
    assert config.phone.discovery_enabled is False
    assert any("openxr.capture_port" in warning for warning in warnings)


def test_validate_config_preserves_auto_gamepad_profile():
    config = AppConfig()
    config.driver.controller_profile = "knuckles"
    assert config.gamepad.controller_profile == "auto"
    warnings = validate_config(config)
    assert warnings == []
    assert config.gamepad.controller_profile == "auto"
    assert config.driver.controller_profile == "knuckles"


def test_steamvr_capture_source_keeps_stereo_layout():
    config = AppConfig()
    config.camera.source = "synthetic"
    config.phone.capture_source = "steamvr"
    config.phone.layout = "top_bottom"
    warnings = validate_config(config)
    assert config.phone.capture_source == "steamvr"
    assert config.phone.layout == "top_bottom"
    assert not any("capture source" in warning for warning in warnings)


def test_load_config_coercion_warnings_and_unknown_keys_are_exact(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "camera": {
                    "width": "wide",
                    "fourcc": 7,
                    "position": [1.0, "bad", 3.0],
                    "mirror_preview": "yes",
                    "unknown_camera": 1,
                },
                "tracking": {
                    "tracker_roles": "waist",
                    "marker_offsets": {
                        "hmd": "not-a-vector",
                        "left": [1, 2, 3],
                        "broken": [1, "x", 3],
                        "short": [1, 2],
                    },
                    "hands_enabled": "yes",
                    "marker_hold_s": "slow",
                },
                "phone": {
                    "capture_region": "full",
                    "fps": "fast",
                    "lens": {"fov_deg": "wide"},
                    "unknown_phone": 5,
                },
                "ui": "not-an-object",
                "unknown_root": {"ignored": True},
            }
        ),
        encoding="utf-8",
    )
    config, warnings = load_config(path)
    assert warnings == [
        "ignoring invalid config value for camera.width: expected int",
        "ignoring invalid config value for camera.fourcc: expected str",
        "ignoring invalid config value for camera.position: expected list[float]",
        "ignoring invalid config value for camera.mirror_preview: expected bool",
        "ignoring invalid config value for tracking.hands_enabled: expected bool",
        "ignoring invalid config value for tracking.tracker_roles: expected list[str]",
        "ignoring invalid config entry tracking.marker_offsets['hmd']",
        "ignoring invalid config entry tracking.marker_offsets['broken']",
        "ignoring invalid config value for tracking.marker_hold_s: expected float",
        "ignoring invalid config value for phone.capture_region: expected list[int]",
        "ignoring invalid config value for phone.fps: expected int",
        "ignoring invalid config value for phone.lens.fov_deg: expected float",
        "ignoring invalid config value for ui: expected an object",
    ]
    assert config.camera.width == 1920
    assert config.camera.fourcc == "MJPG"
    assert config.camera.position == pytest.approx([0.0, 1.5, -1.5])
    assert config.camera.mirror_preview is False
    assert config.tracking.tracker_roles[:6] == AppConfig().tracking.tracker_roles
    assert len(config.tracking.tracker_roles) == 16
    assert config.tracking.marker_offsets == {"left": [1.0, 2.0, 3.0]}
    assert config.tracking.hands_enabled is False
    assert config.tracking.marker_hold_s == pytest.approx(0.22)
    assert config.phone.capture_region == []
    assert config.phone.fps == 120
    assert config.phone.lens.fov_deg == pytest.approx(90.0)
    assert not hasattr(config.camera, "unknown_camera")
    assert not hasattr(config.phone, "unknown_phone")

    saved = save_config(config, tmp_path / "saved.json")
    saved_payload = json.loads(saved.read_text(encoding="utf-8"))
    assert "unknown_root" not in saved_payload
    assert "unknown_camera" not in saved_payload["camera"]
    assert "unknown_phone" not in saved_payload["phone"]
    reloaded, reload_warnings = load_config(saved)
    assert reload_warnings == []
    assert dataclasses.asdict(reloaded) == dataclasses.asdict(config)


def test_load_config_returns_isolated_lists_and_vectors(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "camera": {"position": [0.1, 1.4, -1.8]},
                "tracking": {
                    "tracker_roles": ["waist", "chest"],
                    "marker_offsets": {"left": [1, 2, 3]},
                },
            }
        ),
        encoding="utf-8",
    )
    first, first_warnings = load_config(path)
    second, second_warnings = load_config(path)
    assert first_warnings == []
    assert second_warnings == []
    assert first.camera.position is not second.camera.position
    assert first.tracking.marker_offsets is not second.tracking.marker_offsets
    assert (
        first.tracking.marker_offsets["left"]
        is not second.tracking.marker_offsets["left"]
    )
    first.camera.position[0] = 99.0
    first.tracking.marker_offsets["left"].append(4.0)
    first.tracking.marker_offsets["new"] = [0.0, 0.0, 0.0]
    first.tracking.tracker_roles.append("bad")
    assert second.camera.position == pytest.approx([0.1, 1.4, -1.8])
    assert second.tracking.marker_offsets == {"left": [1.0, 2.0, 3.0]}
    assert "new" not in second.tracking.marker_offsets
    assert len(second.tracking.tracker_roles) == 16
    assert "bad" not in second.tracking.tracker_roles
    assert AppConfig().camera.position == [0.0, 1.5, -1.5]


def test_save_config_bytes_match_dataclasses_asdict(tmp_path):
    config = AppConfig()
    config.camera.position = [0.25, 1.75, -2.0]
    config.tracking.marker_offsets = {"left": [1.0, 2.0, 3.0]}
    config.phone.capture_region = [10, 20, 640, 480]
    path = save_config(config, tmp_path / "config.json")
    payload = dataclasses.asdict(config)
    payload["config_version"] = CONFIG_VERSION
    expected = json.dumps(payload, indent=2) + "\n"
    assert path.read_text(encoding="utf-8") == expected
    # Text-mode writes translate LF to the platform newline (CRLF on Windows).
    assert path.read_bytes() == expected.replace("\n", os.linesep).encode("utf-8")
    loaded, warnings = load_config(path)
    assert warnings == []
    assert dataclasses.asdict(loaded) == payload


def test_save_config_preserves_unrelated_temp_and_cleans_failed_write(
    tmp_path, monkeypatch
):
    target = tmp_path / "config.json"
    target.write_text("previous\n", encoding="utf-8")
    unrelated = tmp_path / "config.json.tmp"
    unrelated.write_text("keep me\n", encoding="utf-8")
    config = AppConfig()
    save_config(config, target)
    assert unrelated.read_text(encoding="utf-8") == "keep me\n"
    assert json.loads(target.read_text(encoding="utf-8"))["config_version"] == CONFIG_VERSION
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "config.json",
        "config.json.tmp",
    ]
    saved_before = target.read_text(encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr("openvrcardboard.fsutil.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        save_config(config, target)
    assert target.read_text(encoding="utf-8") == saved_before
    assert unrelated.read_text(encoding="utf-8") == "keep me\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "config.json",
        "config.json.tmp",
    ]


def test_merge_dataclass_generic_annotations_keep_fallback_semantics():

    @dataclass
    class Inner:
        value: int = 1

    @dataclass
    class Outer:
        anything: Any = 0
        maybe: Optional[int] = None
        payload: list[Any] = field(default_factory=list)
        nested: Inner = field(default_factory=Inner)

    incoming_payload = [{"a": [1]}, "x"]
    target = Outer()
    warnings: list[str] = []
    config_module._merge_dataclass(
        target,
        {
            "anything": "7",
            "maybe": "12",
            "payload": incoming_payload,
            "nested": {"value": "5"},
        },
        warnings,
    )
    assert warnings == []
    assert target.anything == 7
    assert type(target.anything) is int
    assert target.maybe == 12
    assert target.payload == [{"a": [1]}, "x"]
    assert target.nested.value == 5
    target.payload[0]["a"].append(2)
    assert incoming_payload == [{"a": [1]}, "x"]

    invalid = Outer()
    invalid_warnings: list[str] = []
    config_module._merge_dataclass(invalid, {"nested": 5}, invalid_warnings)
    assert invalid_warnings == [
        "ignoring invalid config value for nested: expected an object"
    ]
    assert invalid.nested.value == 1


def test_config_benchmark_harness_reports_finite_metrics():
    script = (
        Path(__file__).resolve().parents[2] / "scripts" / "benchmark_config.py"
    )
    spec = importlib.util.spec_from_file_location("_benchmark_config", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_benchmark(iterations=1, repeats=1)
    assert result["iterations"] == 1
    assert result["repeats"] == 1
    assert result["platform"]
    for name in (
        "validate_config_us",
        "asdict_default_us",
        "save_config_us",
        "load_config_default_us",
        "load_config_complex_us",
        "load_config_malformed_us",
    ):
        assert isinstance(result[name], float)
        assert math.isfinite(result[name])
        assert result[name] > 0
