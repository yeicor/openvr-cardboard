#!/usr/bin/env python3
"""Measure desktop status-refresh, page rendering and formatting hot paths.

The 4 Hz status timer samples runtime snapshots and updates the visible page.
This harness drives a real offscreen ``MainWindow`` with a deterministic rich
telemetry snapshot so the same UI formatting and Qt label-update paths can be
compared on one machine without a camera, sockets or operating-system timing
jitter.  It also measures the protocol independently at steady state and while
telemetry values change on every refresh.

Example:

    cd desktop
    python ../scripts/benchmark_ui_status.py
    QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_ui_status.py \
        --iterations 600 --repeats 7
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

from PySide6.QtWidgets import QApplication  # noqa: E402

from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.runtime import Runtime  # noqa: E402
from openvrcardboard.setup_guide import SetupReport  # noqa: E402
from openvrcardboard.tuning import (  # noqa: E402
    smoothness_from_params,
    smoothness_params,
)
from openvrcardboard.types import RuntimeStatus  # noqa: E402
from openvrcardboard.ui import formatting, theme  # noqa: E402
from openvrcardboard.ui.main_window import MainWindow  # noqa: E402

_STATUSES = 16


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


def _make_status(index: int = 0) -> RuntimeStatus:
    # A future timestamp keeps the synthetic phone "connected" for the whole
    # run while avoiding dependence on the wall clock for the steady checks.
    return RuntimeStatus(
        driver_connected=True,
        driver_packets=123456 + index,
        driver_status={"device_count": 3, "state_rate_hz": 250.0},
        phone_address="192.168.1.9:5555",
        phone_last_seen=time.monotonic() + 3600.0,
        phone_rate_hz=72.0,
        phone_accurate=True,
        video_clients=1,
        video_fps=30.0,
        video_frames=9999 + index,
        marker_count=2,
        hands_visible=True,
        body_visible=False,
        gamepads=["left: Pad", "right: Pad"],
        notes=["runtime ready", "camera opened"],
        openxr={
            "enabled": True,
            "service": {"running": True, "managed": True, "pid": 1234},
            "remote": {"connected": True, "running": True, "packets": 4321},
            "capture": {"connected": True, "running": True, "frames": 4321},
        },
    )


def _make_tracking(index: int = 0) -> dict:
    return {
        "running": True,
        "camera": {
            "opened": True,
            "source": "webcam",
            "width": 1280,
            "height": 720,
            "fps": 59.5 + (index % 4) * 0.1,
            "frame_ms": 4.2,
            "fourcc": "MJPG",
            "mode_ok": True,
            "inference_ms": 8.5,
            "processed_fps": 59.5 + (index % 4) * 0.1,
            "capture_age_ms": 12.3,
            "detected_markers": 2,
            "visible_markers": 3,
            "brightness": 0.47,
            "auto_control": True,
            "exposure": 25.0,
            "gain": 10.0,
        },
        "markers": True,
        "hands": True,
        "body": False,
        "marker_status": {
            "backend": "cuda",
            "detection_ms": 2.3,
            "dictionary": "DICT_4X4_50",
            "boards": [
                {"name": "hmd", "state": "TRACKING"},
                {"name": "left", "state": "TRACKING"},
                {"name": "right", "state": "LOST"},
            ],
        },
        "hand_status": {"delegate": "cpu", "inference_ms": 8.5},
        "body_status": {"model": "lite", "delegate": "gpu"},
        "gamepads": {"error": ""},
        "phone_camera": {
            "enabled": True,
            "running": True,
            "connected": True,
            "camera_name": "Rear camera",
            "address": "192.168.1.9:5555",
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "frames": 1000 + index,
            "decoder": "h264_cuvid",
            "cuda": True,
        },
        "driver": {
            "prediction_ms": 28.4,
            "prediction_strength": 100,
        },
        "openxr": {"enabled": True},
    }


def _measure(fn, iterations: int, repeats: int) -> float:
    for _ in range(min(50, max(1, iterations // 10))):
        fn()
    samples: list[float] = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return float(statistics.median(samples))


def run_benchmark(
    iterations: int = 600,
    repeats: int = 7,
) -> dict[str, float | int]:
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

        class _FakePairingStore:
            def count(self) -> int:
                return 1

        runtime.pairing_store = _FakePairingStore()
        runtime.video = type("Video", (), {"running": True})()
        window = MainWindow(runtime, start_tracking=False)
        window.show()
        try:
            app.processEvents()
            status = _make_status()
            tracking = _make_tracking()
            snapshot = (status, tracking)
            runtime.status_snapshot = lambda: snapshot
            window._refresh(refresh_preview=False)
            app.processEvents()

            results: dict[str, float | int] = {
                "iterations": iterations,
                "repeats": repeats,
                "refresh_all_pages_us": round(
                    _measure(
                        lambda: window._refresh(refresh_preview=False),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "page_home_us": round(
                    _measure(
                        lambda: window.home_page.update_status(
                            status, tracking, runtime
                        ),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "page_phone_us": round(
                    _measure(
                        lambda: window.phone_page.update_status(
                            status, tracking, runtime
                        ),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "page_diagnostics_us": round(
                    _measure(
                        lambda: window.diagnostics_page.update_status(
                            status, tracking, runtime
                        ),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "motion_tuning_us": round(
                    _measure(runtime.motion_tuning, iterations, repeats), 3
                ),
                "smoothness_from_params_us": round(
                    _measure(
                        lambda: smoothness_from_params(1.0, 2.0, 0.0),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "smoothness_params_us": round(
                    _measure(
                        lambda: smoothness_params(50),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "finite_float_us": round(
                    _measure(
                        lambda: formatting.finite_float(59.5),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "finite_int_us": round(
                    _measure(
                        lambda: formatting.finite_int(1280),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "camera_summary_us": round(
                    _measure(
                        lambda: formatting.camera_summary(tracking),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "phone_summary_us": round(
                    _measure(
                        lambda: formatting.phone_summary(status, runtime),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "link_summary_us": round(
                    _measure(
                        lambda: formatting.link_summary(status),
                        iterations,
                        repeats,
                    ),
                    3,
                ),
                "theme_color_us": round(
                    _measure(lambda: theme.color("ok"), iterations, repeats),
                    3,
                ),
            }

            statuses = [_make_status(index) for index in range(_STATUSES)]
            trackings = [_make_tracking(index) for index in range(_STATUSES)]
            state = {"index": 0}

            def changing_snapshot():
                index = state["index"]
                state["index"] = (index + 1) % _STATUSES
                return statuses[index], trackings[index]

            runtime.status_snapshot = changing_snapshot
            results["refresh_changing_us"] = round(
                _measure(
                    lambda: window._refresh(refresh_preview=False),
                    iterations,
                    repeats,
                ),
                3,
            )
            # Re-measure the three pages with telemetry values changing on every
            # call.  The closure advances a deterministic variant ring.
            page_state = {"index": 0}

            def next_pair():
                index = page_state["index"]
                page_state["index"] = (index + 1) % _STATUSES
                return statuses[index], trackings[index]

            results["page_home_changing_us"] = round(
                _measure(
                    lambda: window.home_page.update_status(
                        *next_pair(), runtime
                    ),
                    iterations,
                    repeats,
                ),
                3,
            )
            results["page_phone_changing_us"] = round(
                _measure(
                    lambda: window.phone_page.update_status(
                        *next_pair(), runtime
                    ),
                    iterations,
                    repeats,
                ),
                3,
            )
            results["page_diagnostics_changing_us"] = round(
                _measure(
                    lambda: window.diagnostics_page.update_status(
                        *next_pair(), runtime
                    ),
                    iterations,
                    repeats,
                ),
                3,
            )
            return results
        finally:
            window.close()
            app.processEvents()
            runtime.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--iterations and --repeats must be positive")
    result = run_benchmark(args.iterations, args.repeats)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
