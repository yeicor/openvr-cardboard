#!/usr/bin/env python3
"""Measure desktop preview refreshes, lock traffic and hidden-page wake-ups.

Runs entirely offscreen with a real ``MainWindow``/``Runtime`` pair in a
temporary directory, so it exercises the same Qt timer and preview code as the
application without opening a camera, network port or configuration file.

Examples:

    cd desktop
    uv run python ../scripts/benchmark_ui.py
    QT_QPA_PLATFORM=offscreen uv run python ../scripts/benchmark_ui.py \
        --iterations 2000 --timer-seconds 1.0
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.runtime import Runtime  # noqa: E402
from openvrcardboard.setup_guide import SetupReport  # noqa: E402
from openvrcardboard.types import RuntimeStatus  # noqa: E402
from openvrcardboard.ui import theme  # noqa: E402
from openvrcardboard.ui.main_window import MainWindow  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.bind(("0.0.0.0", 0))
        return int(udp.getsockname()[1])


class _CountingLock:
    """Wrap an RLock and count successful ``with`` acquisitions."""

    def __init__(self, lock) -> None:
        self._lock = lock
        self.acquires = 0

    def __enter__(self):
        self.acquires += 1
        return self._lock.__enter__()

    def __exit__(self, *args):
        return self._lock.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self._lock, name)


def _pump(app: QApplication, seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)


def measure(iterations: int, timer_seconds: float) -> dict:
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, True)
    with tempfile.TemporaryDirectory() as directory:
        config = AppConfig()
        config.driver.udp_port = _free_port()
        config.phone.imu_port = _free_port()
        while config.phone.imu_port == config.driver.udp_port:
            config.phone.imu_port = _free_port()
        runtime = Runtime(config, config_path=Path(directory) / "config.json")
        runtime.start = lambda start_tracking=None: []
        runtime.setup_report = lambda *args, **kwargs: SetupReport((), None)
        window = MainWindow(runtime, start_tracking=False)
        window.show()
        try:
            _pump(app, 0.2)
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            runtime.state.set_preview(image, 1.0)
            window._refresh_preview()
            app.processEvents()
            for _ in range(50):
                window._refresh_preview()

            real_lock = runtime.state._lock
            counter = _CountingLock(real_lock)
            runtime.state._lock = counter
            try:
                started = time.perf_counter()
                for _ in range(iterations):
                    window._refresh_preview()
                elapsed = time.perf_counter() - started
            finally:
                runtime.state._lock = real_lock
            preview_refresh_us = elapsed / max(1, iterations) * 1e6
            locks_per_refresh = counter.acquires / max(1, iterations)

            # Hidden preview pages must not keep a timer or queued wake-up
            # channel alive.
            wakeups = 0

            def count_wakeup() -> None:
                nonlocal wakeups
                wakeups += 1

            window.preview_updated.connect(count_wakeup)
            window.select_page("phone")
            app.processEvents()
            timer_ticks = 0

            def count_tick() -> None:
                nonlocal timer_ticks
                timer_ticks += 1

            window._preview_timer.timeout.connect(count_tick)
            _pump(app, timer_seconds)
            timer_wakeups_per_s = (
                timer_ticks / timer_seconds if timer_seconds > 0 else 0.0
            )
            timer_active_off_preview = window._preview_timer.isActive()

            wakeups = 0
            publications = 100
            for index in range(publications):
                runtime.state.set_preview(image, 2.0 + index)
            app.processEvents()
            off_page_wakeups = wakeups

            # Status refresh cost also benefits from the single preview read.
            runtime.status_snapshot = lambda: (
                RuntimeStatus(),
                {"running": False, "camera": {}, "phone_camera": {}},
            )
            for _ in range(20):
                window._refresh()
            started = time.perf_counter()
            for _ in range(iterations):
                window._refresh()
            refresh_us = (
                (time.perf_counter() - started) / max(1, iterations) * 1e6
            )
            return {
                "preview_refresh_us": round(preview_refresh_us, 2),
                "state_locks_per_preview_refresh": round(locks_per_refresh, 2),
                "timer_wakeups_per_s_off_preview": round(timer_wakeups_per_s, 2),
                "timer_active_off_preview": timer_active_off_preview,
                "off_page_wakeups": off_page_wakeups,
                "off_page_publications": publications,
                "status_refresh_us": round(refresh_us, 2),
            }
        finally:
            window.close()
            app.processEvents()
            runtime.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--timer-seconds", type=float, default=0.5)
    args = parser.parse_args()
    result = measure(max(1, args.iterations), max(0.0, args.timer_seconds))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
