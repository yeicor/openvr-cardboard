"""ADB USB reverse-forward bridge tests."""

import stat
import threading

import pytest

from openvrcardboard import adb_bridge
from openvrcardboard.adb_bridge import AdbBridge
from openvrcardboard.config import PhoneConfig


class FakeAdb:
    def __init__(self, devices: str = "List of devices attached\n"):
        self.devices = devices
        self.calls: list[list[str]] = []
        self.fail: set[tuple[str, ...]] = set()

    def __call__(self, adb, args, timeout=3.0):
        arguments = list(args)
        self.calls.append(arguments)
        if arguments == ["devices"]:
            return self.devices
        if tuple(arguments) in self.fail:
            return None
        return ""

    def reverse_calls(self) -> list[list[str]]:
        return [call for call in self.calls if "reverse" in call]


def test_bridge_applies_reverse_for_connected_devices():
    config = PhoneConfig(
        discovery_port=39103,
        imu_port=39101,
        video_port=8765,
        camera_enabled=True,
        camera_port=8766,
    )
    bridge = AdbBridge(config, interval=0.2)
    fake = FakeAdb(
        "List of devices attached\n"
        "SERIAL1\tdevice\n"
        "SERIAL2\toffline\n"
    )
    bridge._adb_path = "adb"
    bridge._adb_checked = True
    bridge._run = fake

    bridge._tick()
    applied = fake.reverse_calls()
    assert [call[0:3] for call in applied] == [
        ["-s", "SERIAL1", "reverse"],
        ["-s", "SERIAL1", "reverse"],
        ["-s", "SERIAL1", "reverse"],
        ["-s", "SERIAL1", "reverse"],
    ]
    assert [call[3:] for call in applied] == [
        ["tcp:39103", "tcp:39103"],
        ["tcp:39101", "tcp:39101"],
        ["tcp:8765", "tcp:8765"],
        ["tcp:8766", "tcp:8766"],
    ]

    # A second tick must not repeat already-applied forwards.
    fake.calls.clear()
    bridge._tick()
    assert fake.reverse_calls() == []

    # Removing the device forgets its state; reconnecting re-applies.
    fake.devices = "List of devices attached\n"
    bridge._tick()
    assert fake.reverse_calls() == []
    fake.devices = "List of devices attached\nSERIAL1\tdevice\n"
    bridge._tick()
    assert len(fake.reverse_calls()) == 4


def test_bridge_skips_camera_port_when_camera_disabled():
    config = PhoneConfig(camera_enabled=False, camera_port=8766)
    bridge = AdbBridge(config, interval=0.2)
    assert 8766 not in bridge._ports()
    assert 39103 in bridge._ports()
    assert 39101 in bridge._ports()
    assert 8765 in bridge._ports()


def test_bridge_retries_failed_port_and_removes_on_stop():
    config = PhoneConfig(
        discovery_port=39103,
        imu_port=39101,
        video_port=8765,
        camera_enabled=False,
    )
    bridge = AdbBridge(config, interval=0.2)
    fake = FakeAdb("List of devices attached\nSERIAL1\tdevice\n")
    bridge._adb_path = "adb"
    bridge._adb_checked = True
    bridge._run = fake
    # Fail the second port (IMU) on the first attempt.
    fake.fail.add(("-s", "SERIAL1", "reverse", "tcp:39101", "tcp:39101"))

    bridge._tick()
    first = [call for call in fake.reverse_calls() if call[-2:] == ["tcp:39101", "tcp:39101"]]
    assert len(first) == 1
    # Discovery and video succeeded; camera is disabled.
    assert bridge._applied["SERIAL1"] == {39103, 8765}

    fake.calls.clear()
    fake.fail.clear()
    bridge._tick()
    retried = fake.reverse_calls()
    assert len(retried) == 1
    assert retried[0][:3] == ["-s", "SERIAL1", "reverse"]
    assert retried[0][-2:] == ["tcp:39101", "tcp:39101"]
    assert bridge._applied["SERIAL1"] == {39103, 8765, 39101}

    fake.calls.clear()
    bridge.stop()
    removed = fake.reverse_calls()
    assert len(removed) == 3
    assert all("--remove" in call for call in removed)
    assert {call[-1] for call in removed} == {
        "tcp:39103",
        "tcp:39101",
        "tcp:8765",
    }
    assert bridge._applied == {}

    # A second stop does not remove anything else.
    fake.calls.clear()
    bridge.stop()
    assert fake.reverse_calls() == []


def test_bridge_removes_forward_completed_after_stop_cleanup():
    config = PhoneConfig(
        discovery_port=39103,
        imu_port=39101,
        video_port=8765,
        camera_enabled=False,
    )
    bridge = AdbBridge(config, interval=0.2)
    bridge._adb_path = "adb"
    bridge._adb_checked = True
    started = threading.Event()
    release = threading.Event()
    calls: list[list[str]] = []

    def fake_run(adb, args, timeout=3.0):
        arguments = list(args)
        calls.append(arguments)
        if arguments == ["devices"]:
            return "List of devices attached\nSERIAL1\tdevice\n"
        if "reverse" in arguments and "--remove" not in arguments:
            started.set()
            assert release.wait(timeout=5.0)
        return ""

    bridge._run = fake_run
    tick_thread = threading.Thread(target=bridge._tick)
    tick_thread.start()
    try:
        assert started.wait(timeout=2.0)
        # Simulate stop() timing out on join and running _remove_all() while
        # the adb reverse command is still in flight.
        bridge._stop.set()
        bridge._remove_all()
        release.set()
        tick_thread.join(timeout=2.0)
        assert not tick_thread.is_alive()
    finally:
        release.set()
        tick_thread.join(timeout=2.0)

    removals = [call for call in calls if "--remove" in call]
    assert removals == [
        ["-s", "SERIAL1", "reverse", "--remove", "tcp:39103"]
    ]
    assert bridge._applied == {}


def test_bridge_tick_does_nothing_after_stop():
    config = PhoneConfig()
    bridge = AdbBridge(config, interval=0.2)
    calls: list[list[str]] = []
    bridge._adb_path = "adb"
    bridge._adb_checked = True

    def fake_run(adb, args, timeout=3.0):
        calls.append(list(args))
        return "List of devices attached\nSERIAL1\tdevice\n"

    bridge._run = fake_run
    bridge._stop.set()
    bridge._tick()
    assert calls == []
    assert bridge._applied == {}


def test_bridge_start_does_not_clear_stop_while_old_thread_alive():

    bridge = AdbBridge(PhoneConfig(), interval=0.05)
    bridge._adb_checked = True
    bridge._adb_path = None
    bridge._next_adb_check = float("inf")

    class StuckThread:
        def __init__(self):
            self.alive = True
            self.joins = []

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            self.joins.append(timeout)

    old = StuckThread()
    bridge._thread = old
    bridge._running = True
    bridge.stop()
    assert old.joins == [2.0]
    assert bridge._stop.is_set()
    assert bridge._thread is old

    bridge.start()
    assert bridge._stop.is_set()
    assert bridge._thread is old

    old.alive = False
    bridge.start()
    try:
        assert not bridge._stop.is_set()
        assert bridge._thread is not old
        assert bridge.running
    finally:
        bridge.stop()
    assert not bridge.running


def test_bridge_thread_starts_and_stops(monkeypatch):
    bridge = AdbBridge(PhoneConfig(), interval=0.05)
    calls = []
    bridge._tick = lambda: calls.append(1)
    bridge._adb_checked = True
    bridge._adb_path = None
    bridge.start()
    try:
        assert bridge.running
        import time

        deadline = time.monotonic() + 1.0
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert calls
    finally:
        bridge.stop()
    assert not bridge.running


def test_find_adb_honors_environment(tmp_path, monkeypatch):
    script = tmp_path / "adb"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ADB", str(script))
    assert adb_bridge.find_adb() == str(script)

    monkeypatch.setenv("ADB", str(tmp_path / "missing"))
    monkeypatch.setenv("ANDROID_HOME", str(tmp_path / "sdk"))
    platform_tools = tmp_path / "sdk" / "platform-tools"
    platform_tools.mkdir(parents=True)
    sdk_adb = platform_tools / "adb"
    sdk_adb.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sdk_adb.chmod(0o755)
    monkeypatch.setattr(adb_bridge.shutil, "which", lambda _name: None)
    assert adb_bridge.find_adb() == str(sdk_adb)


def test_find_adb_finds_projects_sdk(tmp_path, monkeypatch):
    monkeypatch.delenv("ADB", raising=False)
    monkeypatch.delenv("ANDROID_HOME", raising=False)
    monkeypatch.delenv("ANDROID_SDK_ROOT", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(adb_bridge.shutil, "which", lambda _name: None)
    platform_tools = tmp_path / "Projects" / "Android" / "Sdk" / "platform-tools"
    platform_tools.mkdir(parents=True)
    sdk_adb = platform_tools / "adb"
    sdk_adb.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sdk_adb.chmod(0o755)
    assert adb_bridge.find_adb() == str(sdk_adb)


def test_find_adb_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("ADB", raising=False)
    monkeypatch.delenv("ANDROID_HOME", raising=False)
    monkeypatch.delenv("ANDROID_SDK_ROOT", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(adb_bridge.shutil, "which", lambda _name: None)
    assert adb_bridge.find_adb() is None


def test_bridge_start_cleans_thread_when_start_fails(monkeypatch):
    from types import SimpleNamespace

    bridge = AdbBridge(PhoneConfig(), interval=0.2)

    class FailingThread:
        def __init__(self, target=None, name=None, daemon=None):
            self.target = target
            self.name = name

        def start(self):
            raise RuntimeError("cannot start thread")

    monkeypatch.setattr(
        adb_bridge,
        "threading",
        SimpleNamespace(Thread=FailingThread),
    )
    with pytest.raises(RuntimeError, match="cannot start thread"):
        bridge.start()
    assert bridge._thread is None
    assert bridge._stop.is_set()
    assert not bridge.running


def test_bridge_rediscovers_adb_after_it_is_installed(monkeypatch):
    from types import SimpleNamespace

    bridge = AdbBridge(PhoneConfig(), interval=0.2)
    found = [None]
    now = [0.0]
    monkeypatch.setattr(adb_bridge, "find_adb", lambda: found[0])
    monkeypatch.setattr(
        adb_bridge,
        "time",
        SimpleNamespace(monotonic=lambda: now[0]),
    )

    bridge._tick()
    assert bridge._adb_path is None
    found[0] = "adb"
    now[0] = 1.0
    bridge._tick()
    assert bridge._adb_path is None

    calls = []

    def fake_run(adb, args, timeout=3.0):
        calls.append((adb, list(args)))
        return "List of devices attached\n"

    bridge._run = fake_run
    now[0] = 5.0
    bridge._tick()
    assert bridge._adb_path == "adb"
    assert calls == [("adb", ["devices"])]


@pytest.mark.parametrize(
    ("serial", "transport"),
    [
        ("SERIAL1", adb_bridge.TRANSPORT_USB),
        ("emulator-5554", adb_bridge.TRANSPORT_USB),
        ("", adb_bridge.TRANSPORT_USB),
        ("192.168.1.20:5555", adb_bridge.TRANSPORT_WIRELESS),
        ("[fe80::1]:5555", adb_bridge.TRANSPORT_WIRELESS),
        ("adb-ABC123._adb-tls-connect._tcp", adb_bridge.TRANSPORT_WIRELESS),
        ("adb-ABC123._adb-tls-connect._tcp.", adb_bridge.TRANSPORT_WIRELESS),
        ("adb-ABC123._adb-tls-connect._tcp=fe80::1", adb_bridge.TRANSPORT_USB),
        ("[fe80::1]", adb_bridge.TRANSPORT_USB),
        ("host:notaport", adb_bridge.TRANSPORT_USB),
        ("host:99999", adb_bridge.TRANSPORT_USB),
    ],
)
def test_classify_adb_serial_detects_wireless_devices(serial, transport):
    assert adb_bridge.classify_adb_serial(serial) == transport


def test_parse_adb_devices_handles_headers_banners_and_states():
    output = (
        "* daemon not running; starting now at tcp:5037\n"
        "* daemon started successfully\n"
        "List of devices attached\n"
        "\n"
        "SERIAL1\tdevice\n"
        "192.168.1.20:5555\tdevice\n"
        "emulator-5554\toffline\n"
        "adb-XYZ._adb-tls-connect._tcp.\tunauthorized\n"
    )
    assert adb_bridge.parse_adb_devices(output) == {
        "SERIAL1": "device",
        "192.168.1.20:5555": "device",
        "emulator-5554": "offline",
        "adb-XYZ._adb-tls-connect._tcp.": "unauthorized",
    }


def test_bridge_forwards_usb_only_and_reports_wireless_devices():
    config = PhoneConfig(
        discovery_port=39103,
        imu_port=39101,
        video_port=8765,
        camera_enabled=False,
    )
    bridge = AdbBridge(config, interval=0.2)
    fake = FakeAdb(
        "List of devices attached\n"
        "SERIAL1\tdevice\n"
        "192.168.1.20:5555\tdevice\n"
        "adb-WIRELESS._adb-tls-connect._tcp.\tdevice\n"
        "SERIAL2\toffline\n"
    )
    bridge._adb_path = "adb"
    bridge._adb_checked = True
    bridge._run = fake

    bridge._tick()
    assert bridge.devices == {
        "SERIAL1": "usb",
        "192.168.1.20:5555": "wireless",
        "adb-WIRELESS._adb-tls-connect._tcp.": "wireless",
    }
    assert bridge.wireless_serials == [
        "192.168.1.20:5555",
        "adb-WIRELESS._adb-tls-connect._tcp.",
    ]
    reverse = fake.reverse_calls()
    assert reverse
    assert all(call[1] == "SERIAL1" for call in reverse)
    assert all(call[0:3] == ["-s", "SERIAL1", "reverse"] for call in reverse)
    assert bridge._applied == {"SERIAL1": {39103, 39101, 8765}}

    # Once the wired device disappears, only the wireless Phone remains and
    # no reverse forwarding is attempted for it.
    fake.calls.clear()
    fake.devices = (
        "List of devices attached\n"
        "192.168.1.20:5555\tdevice\n"
    )
    bridge._tick()
    assert fake.reverse_calls() == []
    assert bridge._applied == {}
    assert bridge.wireless_serials == ["192.168.1.20:5555"]
