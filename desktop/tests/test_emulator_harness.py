"""Unit coverage for the Android emulator harness' evidence extraction."""

import json
import os
from pathlib import Path

import pytest

from e2e.emulator import E2EConfig, EmulatorE2E


def _status(step: int) -> dict:
    return {
        "openxr": {
            "enabled": True,
            "capture": {
                "connected": True,
                "frames": 100 + step,
                "grab_left": 0.2 + step * 0.3,
                "grab_right": 0.4 + step * 0.3,
                "haptic_events": 3 + step,
            },
            "remote": {"connected": True, "packets": 500 + step},
        },
        "markers": {
            "0": {"valid": True, "position": [0.0, 1.6, 0.0]},
            "5": {"valid": True, "position": [-0.3, 1.2, -0.4]},
            "10": {"valid": True, "position": [0.3, 1.2, -0.4]},
            "100": {"valid": False, "position": [0.0, 1.0, 0.0]},
        },
        "body": {
            "waist": {"valid": True, "position": [0.0, 1.0, 0.0]},
        },
        "composed": {
            "hmd": {"valid": True, "position": [0.0 + step * 0.02, 1.6, 0.0]},
            "left": {"valid": True, "position": [-0.3, 1.2 - step * 0.01, -0.4]},
            "right": {"valid": True, "position": [0.3, 1.2, -0.4 + step * 0.03]},
        },
        "tracking": {
            "gamepads": {
                "haptics": {"count": 2 + step, "last": {"amplitude": 0.5}},
            }
        },
    }


def test_harness_extracts_openxr_evidence(tmp_path):
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    for step in range(4):
        harness._record_status(_status(step))

    assert harness.openxr_connected
    assert harness.openxr_frames == 103
    assert harness.remote_connected
    assert harness.remote_packets == 503
    assert harness.markers_seen == {0, 5, 10}
    assert harness.body_seen
    assert harness.max_grab_left > 0.75
    assert harness.max_grab_right > 0.75
    assert harness.haptic_events == 6
    assert harness.gamepad_haptics == 5
    motion = harness.pose_motion()
    assert motion["hmd"] > 0.05
    assert motion["left"] > 0.02
    assert motion["right"] > 0.08


def test_harness_uses_recent_grab_events_when_snapshots_miss_a_pulse(tmp_path):
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    payload = _status(0)
    payload["openxr"]["capture"]["grab_left"] = 0.0
    payload["openxr"]["capture"]["grab_right"] = 0.0
    payload["capture_events"] = [
        {"type": "grab", "hand": "left", "value": 1.0, "active": True},
        {"type": "grab", "hand": "right", "value": 0.8, "active": True},
        "malformed",
        {"type": "haptic", "hand": "left", "amplitude": 0.5},
    ]
    harness._record_status(payload)

    assert harness.max_grab_left == 1.0
    assert harness.max_grab_right == 0.8


def test_harness_config_uses_synthetic_openxr_stack(tmp_path):
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    harness._write_config()
    payload = json.loads((tmp_path / "app-config.json").read_text())

    assert payload["camera"]["source"] == "synthetic"
    assert "token" not in payload["phone"]
    pairing = json.loads((tmp_path / "phone_peers.json").read_text())
    assert pairing["desktop_id"] == harness.desktop_pairing_id
    assert pairing["peers"]["ovrc-e2e-phone"]["token"] == "ovrc-e2e-token"
    assert payload["tracking"]["hmd_source"] == "markers"
    assert payload["tracking"]["body_enabled"] is True
    assert payload["tracking"]["pose_max_age_s"] == 1.5
    assert payload["gamepad"]["synthetic"] is True
    assert payload["openxr"]["enabled"] is True
    assert payload["phone"]["capture_source"] == "openxr"
    assert payload["phone"]["layout"] == "sbs"
    assert (payload["phone"]["width"], payload["phone"]["height"]) == (600, 540)
    assert payload["phone"]["fps"] == 30
    assert payload["phone"]["codec"] == "h264"
    assert payload["phone"]["encoder"] == "x264"
    assert payload["openxr"]["manage_service"] is False
    assert payload["ui"]["start_tracking_on_launch"] is True
    assert harness.openxr_remote_port != harness.openxr_capture_port
    assert payload["openxr"]["remote_port"] == harness.openxr_remote_port
    assert payload["openxr"]["capture_port"] == harness.openxr_capture_port


def test_harness_phone_prefs_xml_seeds_paired_peer():
    import xml.etree.ElementTree as ET

    from e2e.emulator import _phone_prefs_xml

    xml = _phone_prefs_xml("phone-1", "desktop-1", "Desk", "token-123")
    root = ET.fromstring(xml)
    values = {
        entry.attrib["name"]: entry.text
        for entry in root.findall("string")
    }
    assert values["phone_id"] == "phone-1"
    peers = json.loads(values["desktop_peers"])
    assert peers == {"desktop-1": {"name": "Desk", "token": "token-123"}}


def test_harness_helpers_format_and_clip_text(tmp_path):
    from e2e.emulator import EmulatorE2E, _mean, _utc_now

    assert _mean([]) == 0.0
    assert _mean([1.0, 2.0]) == 1.5
    assert _utc_now().endswith("+00:00")

    path = tmp_path / "log.txt"
    path.write_text("one\ntwo\nthree\n")
    assert EmulatorE2E._read_text(path) == "one\ntwo\nthree\n"
    assert EmulatorE2E._tail(path, lines=2) == "two\nthree"
    assert EmulatorE2E._read_text(tmp_path / "missing") == ""


def test_harness_detects_display_and_ports(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from e2e.emulator import _display_ready, _free_port, _port_open

    monkeypatch.setattr(
        "e2e.emulator.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )
    assert _display_ready(":99")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("xdpyinfo", 5)

    monkeypatch.setattr("e2e.emulator.subprocess.run", timeout)
    assert not _display_ready(":99")

    port = _free_port()
    assert 0 < port < 65536
    assert not _port_open("127.0.0.1", port)


@pytest.mark.skipif(os.name == "nt", reason="the harness expects a Unix adb layout")
def test_harness_finds_an_android_sdk(monkeypatch, tmp_path):
    adb = tmp_path / "platform-tools" / "adb"
    adb.parent.mkdir(parents=True)
    adb.write_text("#!/bin/sh\n")
    monkeypatch.setenv("ANDROID_HOME", str(tmp_path))
    monkeypatch.delenv("ANDROID_SDK_ROOT", raising=False)
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path / "artifacts"))

    harness._find_sdk()
    assert harness.sdk == tmp_path
    assert harness.adb == str(adb)
    assert harness.env["ANDROID_HOME"] == str(tmp_path)
    assert str(adb.parent) in harness.env["PATH"].split(os.pathsep)


def test_harness_uses_an_explicit_apk(monkeypatch, tmp_path):
    apk = tmp_path / "app-debug.apk"
    apk.write_bytes(b"apk")
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path / "artifacts", apk=apk))

    harness._prepare_apk()
    assert harness.apk == apk


def test_harness_prepare_device_grants_local_network_permission(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from e2e.emulator import PACKAGE, EmulatorE2E

    apk = tmp_path / "app-debug.apk"
    apk.write_bytes(b"apk")
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path / "artifacts", apk=apk))
    harness._prepare_apk()
    commands: list[tuple[str, ...]] = []

    def fake_adb(*args, **kwargs):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout="Success", stderr="")

    harness._wait_for_package_manager = lambda: None  # type: ignore[method-assign]
    harness._adb = fake_adb  # type: ignore[method-assign]
    harness._prepare_device()

    assert ("shell", "pm", "clear", PACKAGE) in commands
    assert (
        "shell",
        "pm",
        "grant",
        PACKAGE,
        "android.permission.ACCESS_LOCAL_NETWORK",
    ) in commands
    assert harness._device_ready


def test_harness_enlarges_avd_resources(tmp_path):
    from e2e.emulator import EmulatorE2E, _size_to_bytes

    assert _size_to_bytes("6G") == 6 * 1024**3
    assert _size_to_bytes("800M") == 800 * 1024**2
    assert _size_to_bytes("not-a-size") == 0

    avd = tmp_path / "ovrc_e2e.avd"
    avd.mkdir()
    config = avd / "config.ini"
    config.write_text("hw.cpu.ncore=4\nhw.ramSize=1536M\ndisk.dataPartition.size=800M\n")
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path / "artifacts"))

    harness._ensure_avd_resources(avd)
    text = config.read_text()
    assert "hw.cpu.ncore=4" in text
    assert "hw.ramSize=4096M" in text
    assert "disk.dataPartition.size=6G" in text

    config.write_text("hw.ramSize=8G\ndisk.dataPartition.size=8G\n")
    harness._ensure_avd_resources(avd)
    assert config.read_text() == "hw.ramSize=8G\ndisk.dataPartition.size=8G\n"

    config.unlink()
    harness._ensure_avd_resources(avd)
    assert config.read_text() == "disk.dataPartition.size=6G\nhw.ramSize=4096M\n"


def test_harness_follows_exact_display_frame_count_between_screenshots(tmp_path):
    from e2e.emulator import EmulatorE2E

    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    harness.frames = 60
    harness._sample_status = lambda: None  # type: ignore[method-assign]
    harness._read_phone_log = lambda: (  # type: ignore[method-assign]
        "I OpenVRCardboard: display 6.5 fps · 68 frames · 1200x540 layout=1"
    )

    harness._wait_for_more_frames(5)
    assert harness.frames == 68


def test_harness_dismisses_warning_controls_before_screenshots(tmp_path):
    from types import SimpleNamespace

    from e2e.emulator import EmulatorE2E

    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    controls = (
        '<?xml version="1.0" encoding="UTF-8"?><hierarchy>'
        '<node resource-id="com.github.yeicor.openvrcardboard:id/controlsScreen" '
        'bounds="[0,0][1920,1080]">'
        '<node resource-id="com.github.yeicor.openvrcardboard:id/returnToViewerButton" '
        'bounds="[1600,60][1700,140]"/></node></hierarchy>'
    )
    viewer = (
        '<?xml version="1.0" encoding="UTF-8"?><hierarchy>'
        '<node resource-id="com.github.yeicor.openvrcardboard:id/viewerScreen" '
        'bounds="[0,0][1920,1080]"/></hierarchy>'
    )
    hierarchy = iter([controls, viewer])
    harness._ui_hierarchy = lambda: next(hierarchy, viewer)  # type: ignore[method-assign]
    commands: list[tuple[str, ...]] = []

    def fake_adb(*args, **kwargs):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    harness._adb = fake_adb  # type: ignore[method-assign]
    harness._ensure_viewer_visible()
    assert ("shell", "input", "tap", "1650", "100") in commands


def test_harness_caches_pure_viewer_between_screenshots(tmp_path):
    from e2e.emulator import EmulatorE2E

    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    viewer = (
        '<?xml version="1.0" encoding="UTF-8"?><hierarchy>'
        '<node resource-id="com.github.yeicor.openvrcardboard:id/viewerScreen" '
        'bounds="[0,0][1920,1080]"/></hierarchy>'
    )
    calls = 0

    def fake_hierarchy():
        nonlocal calls
        calls += 1
        return viewer

    harness._ui_hierarchy = fake_hierarchy  # type: ignore[method-assign]
    harness._ensure_viewer_visible()
    assert harness._viewer_visible() is True
    harness._ensure_viewer_visible()
    assert calls == 1


def test_harness_waits_for_pure_viewer_after_dismissing_controls(tmp_path):
    from types import SimpleNamespace

    from e2e.emulator import E2EError, EmulatorE2E

    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    controls = (
        '<?xml version="1.0" encoding="UTF-8"?><hierarchy>'
        '<node resource-id="com.github.yeicor.openvrcardboard:id/controlsScreen" '
        'bounds="[0,0][1920,1080]">'
        '<node resource-id="com.github.yeicor.openvrcardboard:id/returnToViewerButton" '
        'bounds="[1600,60][1700,140]"/></node></hierarchy>'
    )
    hierarchy = iter([controls, controls])
    harness._ui_hierarchy = lambda: next(hierarchy, controls)  # type: ignore[method-assign]
    harness._adb = lambda *args, **kwargs: SimpleNamespace(  # type: ignore[method-assign]
        returncode=0, stdout="", stderr=""
    )

    with pytest.raises(E2EError, match="did not become visible"):
        harness._ensure_viewer_visible(timeout=0.05)
    assert harness._viewer_visible_until == 0.0


def test_harness_viewer_capture_retries_when_warning_overlay_returns(tmp_path):
    from e2e.emulator import EmulatorE2E

    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    target = tmp_path / "screen.png"
    targets: list[Path] = []
    harness._ensure_viewer_visible = lambda timeout=10.0: None  # type: ignore[method-assign]
    harness._screencap = lambda path: (targets.append(path), path.write_bytes(b"png"))  # type: ignore[method-assign]
    visible = iter([False, True])
    harness._viewer_visible = lambda: next(visible, True)  # type: ignore[method-assign]

    harness._capture_viewer_screen(target)
    assert targets == [target, target]
    assert target.read_bytes() == b"png"


def test_harness_probe_time_samples_active_streaming_window():
    from e2e.emulator import _video_probe_time, _video_probe_times

    assert _video_probe_time(85.0, 69.0) == 69.0
    assert _video_probe_time(4.0, 100.0) == 3.5
    assert _video_probe_time(85.0) == 5.0
    assert _video_probe_time(1.0) == 0.5
    assert _video_probe_times(0.0) == []
    assert _video_probe_times(12.0, 30.0) == [11.5, 10.8, 9.0, 6.0, 3.0, 0.0]


def test_harness_video_probe_falls_back_when_active_frame_is_blank(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    from e2e.emulator import EmulatorE2E

    video = tmp_path / "android-emulator.mp4"
    video.write_bytes(b"video")
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path / "artifacts"))
    harness._record_started = 1.0
    harness._frames_ready_at = 31.0
    harness._probe_video = lambda path: {"duration": 12.0}  # type: ignore[method-assign]
    seen: list[str] = []

    def fake_exec(command, **kwargs):
        frame = harness.artifact_dir / command[-1]
        at = command[command.index("-ss") + 1]
        seen.append(at)
        if at in ("11.50", "10.80"):
            Image.new("RGB", (16, 16), (0, 0, 0)).save(frame)
        else:
            image = Image.new("RGB", (16, 16))
            for y in range(16):
                for x in range(16):
                    image.putpixel((x, y), (x * 16, y * 16, 128))
            image.save(frame)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    harness._exec = fake_exec  # type: ignore[method-assign]
    info = harness._probe_and_verify_video(video, "frame.png")

    assert seen[:3] == ["11.50", "10.80", "9.00"]
    assert info["frame_time"] == 9.0
    assert info["frame_mean"] > 6.0
    assert info["frame_std"] > 6.0
    assert (harness.artifact_dir / "frame.png").is_file()


def test_harness_video_probe_rejects_blank_and_missing_frames(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    from e2e.emulator import E2EError, EmulatorE2E

    video = tmp_path / "android-emulator.mp4"
    video.write_bytes(b"video")
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path / "artifacts"))
    harness._probe_video = lambda path: {"duration": 12.0}  # type: ignore[method-assign]

    def blank_exec(command, **kwargs):
        Image.new("RGB", (16, 16), (0, 0, 0)).save(harness.artifact_dir / command[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    harness._exec = blank_exec  # type: ignore[method-assign]
    with pytest.raises(E2EError, match="appears blank"):
        harness._probe_and_verify_video(video, "blank-frame.png")

    harness._exec = lambda command, **kwargs: SimpleNamespace(
        returncode=1, stdout="", stderr="invalid"
    )  # type: ignore[method-assign]
    with pytest.raises(E2EError, match="could not extract a frame"):
        harness._probe_and_verify_video(video, "missing-frame.png")


def test_harness_writes_summary_and_result(tmp_path):
    harness = EmulatorE2E(E2EConfig(artifacts=tmp_path))
    harness.markers_seen = {10, 0, 5}
    harness.screenshot_mean = 12.345
    harness._write_summary()

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "running"
    assert summary["package"] == "com.github.yeicor.openvrcardboard"
    assert summary["screenshots"]["mean"] == 12.35
    assert harness._result().markers_seen == [0, 5, 10]
    assert harness._result().summary == tmp_path / "summary.json"
