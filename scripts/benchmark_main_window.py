#!/usr/bin/env python3
"""Measure MainWindow construction, open and first-page-visit costs.

Builds a real offscreen ``MainWindow`` with an isolated temporary runtime and
deterministic status snapshots (no camera, sockets, configuration files or
operating-system timing jitter), then records construction, the first show and
the first visit to each secondary page.  Deferred page construction is
accounted for explicitly in the first-visit and full-visit metrics.

Examples:

    cd desktop
    python ../scripts/benchmark_main_window.py
    QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_main_window.py \
        --repeats 7
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.runtime import Runtime  # noqa: E402
from openvrcardboard.setup_guide import SetupReport  # noqa: E402
from openvrcardboard.types import RuntimeStatus  # noqa: E402
from openvrcardboard.ui import theme  # noqa: E402
from openvrcardboard.ui.main_window import MainWindow  # noqa: E402


def _free_port() -> int:
    for _ in range(100):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.bind(("0.0.0.0", 0))
            port = int(udp.getsockname()[1])
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp:
                    tcp.bind(("0.0.0.0", port))
            except OSError:
                continue
            return port
    raise RuntimeError("could not find a free TCP/UDP port")


def _make_runtime(root: Path) -> Runtime:
    config = AppConfig()
    config.driver.udp_port = _free_port()
    config.phone.imu_port = _free_port()
    while config.phone.imu_port == config.driver.udp_port:
        config.phone.imu_port = _free_port()
    runtime = Runtime(config, config_path=root / "config.json")
    runtime._running = True
    runtime._started_at = time.monotonic()
    status = RuntimeStatus(
        driver_connected=True,
        phone_address="192.168.1.9:5555",
        phone_last_seen=time.monotonic() + 3600.0,
        phone_rate_hz=72.0,
        phone_accurate=True,
        marker_count=2,
        video_clients=1,
        notes=["runtime ready"],
    )
    tracking = {
        "running": True,
        "camera": {
            "opened": True,
            "source": "webcam",
            "width": 1280,
            "height": 720,
            "fps": 60.0,
            "frame_ms": 4.2,
        },
        "markers": True,
        "hands": False,
        "body": False,
        "phone_camera": {"enabled": True, "running": False},
    }
    runtime.status_snapshot = lambda: (status, tracking)
    runtime.setup_report = lambda *args, **kwargs: SetupReport((), None)
    runtime.stop = lambda: None

    class _FakePairingStore:
        def count(self) -> int:
            return 1

    runtime.pairing_store = _FakePairingStore()
    runtime.video = type("Video", (), {"running": True})()
    return runtime


def _measure_once(app: QApplication, root: Path) -> dict[str, float | int]:
    started = time.perf_counter()
    runtime = _make_runtime(root)
    window = MainWindow(runtime, start_tracking=False)
    constructed = time.perf_counter()
    widgets_at_start = len(window.findChildren(QWidget))
    window.show()
    app.processEvents()
    opened = time.perf_counter()
    first_visits: dict[str, float] = {}
    try:
        for key in ("phone", "diagnostics"):
            visit_started = time.perf_counter()
            assert window.select_page(key)
            app.processEvents()
            first_visits[key] = (time.perf_counter() - visit_started) * 1e6
        assert window.select_page("preview")
        app.processEvents()
        finished = time.perf_counter()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
    return {
        "construct_us": (constructed - started) * 1e6,
        "open_us": (opened - started) * 1e6,
        "widgets_at_start": widgets_at_start,
        "first_visit_phone_us": first_visits["phone"],
        "first_visit_diagnostics_us": first_visits["diagnostics"],
        "full_visit_us": (finished - started) * 1e6,
    }


def run_benchmark(*, repeats: int = 7) -> dict[str, float | int]:
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, True)
    with tempfile.TemporaryDirectory(prefix="openvrcardboard-window-bench-") as raw:
        root = Path(raw)
        _measure_once(app, root)
        samples: dict[str, list[float]] = {
            "construct_us": [],
            "open_us": [],
            "widgets_at_start": [],
            "first_visit_phone_us": [],
            "first_visit_diagnostics_us": [],
            "full_visit_us": [],
        }
        for _ in range(max(1, repeats)):
            result = _measure_once(app, root)
            for key in samples:
                samples[key].append(float(result[key]))
    report: dict[str, float | int] = {"repeats": max(1, repeats)}
    for key, values in samples.items():
        median = statistics.median(values)
        report[key] = int(median) if key == "widgets_at_start" else round(median, 1)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = run_benchmark(repeats=max(1, int(args.repeats)))
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
