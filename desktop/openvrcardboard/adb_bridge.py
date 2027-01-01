"""Best-effort USB bridge through ADB reverse port forwards.

ADB only supports TCP reverse forwards, so the desktop exposes its discovery
control port, the framed TCP IMU port and the two WebSocket ports on the
phone's loopback interface.  The phone probes ``127.0.0.1`` and uses the TCP
IMU transport when it connects this way.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

LOGGER = logging.getLogger(__name__)

TRANSPORT_USB = "usb"
TRANSPORT_WIRELESS = "wireless"


def classify_adb_serial(serial: str) -> str:
    """Return ``wireless`` for network ADB devices, otherwise ``usb``.

    Wired USB devices have a bare serial (or ``emulator-NNNN`` for Android
    emulators).  Wireless debugging devices are either ``host:port`` after
    ``adb connect`` or an mDNS TLS service name such as
    ``adb-XXXXX._adb-tls-connect._tcp``.  Applying ``adb reverse`` to a
    wireless device would make the phone's loopback probe succeed over the
    network and incorrectly report a USB connection, so those devices are
    deliberately left alone.
    """
    text = str(serial).strip().rstrip(".")
    if not text:
        return TRANSPORT_USB
    lowered = text.lower()
    if lowered.endswith("._adb-tls-connect._tcp"):
        return TRANSPORT_WIRELESS
    if text.startswith("["):
        # Bracketed IPv6: [fe80::1]:5555
        closing = text.find("]")
        if closing > 0 and closing + 1 < len(text) and text[closing + 1] == ":":
            port = text[closing + 2 :]
            if port.isdigit() and 0 < int(port) <= 65535:
                return TRANSPORT_WIRELESS
        return TRANSPORT_USB
    if text.count(":") == 1:
        host, port = text.rsplit(":", 1)
        if host and port.isdigit() and 0 < int(port) <= 65535:
            return TRANSPORT_WIRELESS
    return TRANSPORT_USB


def parse_adb_devices(output: str) -> dict[str, str]:
    """Parse ``adb devices`` output into ``{serial: state}``."""
    devices: dict[str, str] = {}
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("List of devices"):
            continue
        if stripped.startswith("*"):
            # daemon startup/status banner
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            devices[parts[0]] = parts[1]
    return devices


def find_adb() -> Optional[str]:
    override = os.environ.get("ADB", "").strip()
    if override:
        path = Path(override).expanduser()
        if path.exists():
            return str(path)
    found = shutil.which("adb")
    if found:
        return found
    home = Path.home()
    candidates: list[Path] = []
    for env_name in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.extend(
                [
                    Path(value) / "platform-tools" / "adb",
                    Path(value) / "platform-tools" / "adb.exe",
                ]
            )
    candidates.extend(
        [
            home / "Projects" / "Android" / "Sdk" / "platform-tools" / "adb",
            home / "Android" / "Sdk" / "platform-tools" / "adb",
            home / "Library" / "Android" / "sdk" / "platform-tools" / "adb",
        ]
    )
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidates.append(
            Path(local_app_data) / "Android" / "Sdk" / "platform-tools" / "adb.exe"
        )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


class AdbBridge:
    """Re-applies ``adb reverse`` for wired USB devices while the runtime runs.

    Wireless ADB devices are detected and skipped: they already reach the
    desktop directly over the LAN, and forwarding their ports to loopback
    would make the Android app misreport the connection as USB.
    """

    def __init__(self, config, interval: float = 2.0):
        self.config = config
        self.interval = max(0.2, float(interval))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._applied: dict[str, set[int]] = {}
        self._devices: dict[str, str] = {}
        self._transports: dict[str, str] = {}
        self._adb_path: Optional[str] = None
        self._adb_checked = False
        self._next_adb_check = 0.0

    @property
    def devices(self) -> dict[str, str]:
        """Snapshot of known ADB serials mapped to ``usb`` or ``wireless``."""
        with self._lock:
            return dict(self._transports)

    @property
    def wireless_serials(self) -> list[str]:
        with self._lock:
            return sorted(
                serial
                for serial, transport in self._transports.items()
                if transport == TRANSPORT_WIRELESS
            )

    def _ports(self) -> list[int]:
        ports = [int(getattr(self.config, "discovery_port", 39103))]
        ports.append(int(getattr(self.config, "imu_port", 39101)))
        ports.append(int(getattr(self.config, "video_port", 8765)))
        if getattr(self.config, "camera_enabled", True):
            ports.append(int(getattr(self.config, "camera_port", 8766)))
        return list(dict.fromkeys(port for port in ports if 1 <= port <= 65535))

    @property
    def running(self) -> bool:
        with self._lifecycle_lock:
            thread = self._thread
            return thread is not None and thread.is_alive()

    def start(self) -> None:
        with self._lifecycle_lock:
            thread = self._thread
            if thread is not None and thread.is_alive():
                return
            self._thread = None
            self._stop.clear()
            thread = threading.Thread(
                target=self._loop,
                name="openvrcardboard-adb-bridge",
                daemon=True,
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                if self._thread is thread:
                    self._thread = None
                self._stop.set()
                raise

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
            if self._thread is thread and (
                thread is None or not thread.is_alive()
            ):
                self._thread = None
            self._remove_all()

    def _run(self, adb: str, args: Iterable[str], timeout: float = 3.0) -> Optional[str]:
        try:
            result = subprocess.run(
                [adb, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self.interval)

    def _tick(self) -> None:
        if self._stop.is_set():
            return
        with self._lock:
            now = time.monotonic()
            if not self._adb_checked or (
                not self._adb_path and now >= self._next_adb_check
            ):
                self._adb_path = find_adb()
                self._adb_checked = True
                self._next_adb_check = now + 5.0 if not self._adb_path else 0.0
            adb = self._adb_path
        if not adb:
            return
        output = self._run(adb, ["devices"], timeout=3.0)
        if output is None or self._stop.is_set():
            return
        devices = parse_adb_devices(output)
        connected = {
            serial for serial, state in devices.items() if state == "device"
        }
        transports = {
            serial: classify_adb_serial(serial) for serial in connected
        }
        wired = {
            serial
            for serial, transport in transports.items()
            if transport == TRANSPORT_USB
        }
        with self._lock:
            self._devices = dict(devices)
            self._transports = transports
            for serial in list(self._applied):
                if serial not in wired:
                    self._applied.pop(serial, None)
        for serial in sorted(connected - wired):
            LOGGER.debug(
                "skipping adb reverse for wireless device %s", serial
            )
        ports = self._ports()
        for serial in sorted(wired):
            if self._stop.is_set():
                return
            for port in ports:
                with self._lock:
                    if self._stop.is_set():
                        return
                    if port in self._applied.get(serial, ()):
                        continue
                spec = f"tcp:{port}"
                if self._run(adb, ["-s", serial, "reverse", spec, spec]) is not None:
                    stale = False
                    with self._lock:
                        if self._stop.is_set():
                            stale = True
                        else:
                            self._applied.setdefault(serial, set()).add(port)
                    if stale:
                        # stop() may have sampled _applied while this adb
                        # command was in flight.  Remove the forward now so a
                        # late completion cannot leave an orphan behind.
                        self._run(
                            adb,
                            ["-s", serial, "reverse", "--remove", spec],
                            timeout=2.0,
                        )
                        return
                    LOGGER.debug("adb reverse %s ready for %s", spec, serial)
            with self._lock:
                applied = sorted(self._applied.get(serial, ()))
            if applied:
                LOGGER.debug(
                    "USB bridge active for %s on ports %s",
                    serial,
                    applied,
                )

    def _remove_all(self) -> None:
        with self._lock:
            adb = self._adb_path
            applied = {serial: set(ports) for serial, ports in self._applied.items()}
            self._applied.clear()
        if not adb:
            return
        for serial, ports in applied.items():
            for port in ports:
                self._run(
                    adb,
                    ["-s", serial, "reverse", "--remove", f"tcp:{port}"],
                    timeout=2.0,
                )
