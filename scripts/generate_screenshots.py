#!/usr/bin/env python3
"""Render deterministic desktop screenshots for the README.

The screenshots use an isolated synthetic scene and fixture runtime values, so
they never read the user's configuration, open a camera, contact a phone or
include personal hardware details. The GUI is rendered offscreen with Qt.

Example:

    python scripts/generate_screenshots.py
    uv run --directory desktop --locked --all-extras python ../scripts/generate_screenshots.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

# Make offscreen rendering the default before importing Qt. The tracking
# preview and UI depend on OpenCV and PySide6, installed by desktop[all].
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("OPENVRCARDBOARD_DISABLE_GPU", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.markers import BoardTracker, LabelLayout  # noqa: E402
from openvrcardboard.overlay import OverlayScene, SceneCv2  # noqa: E402
from openvrcardboard.setup_guide import SetupItem, SetupReport  # noqa: E402
from openvrcardboard.state import SharedState  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402
from openvrcardboard.types import RuntimeStatus  # noqa: E402

SCREENSHOT_NAMES = ("preview.png", "phone.png", "diagnostics.png", "settings.png")
WINDOW_SIZE = (1240, 820)
SETTINGS_SIZE = (1020, 740)

PHONE_ADDRESS = "192.168.1.42"
OPENXR_STATUS = {
    "enabled": True,
    "service": {
        "running": True,
        "managed": True,
        "external": False,
        "pid": 12345,
        "last_error": "",
    },
    "remote": {
        "running": True,
        "connected": True,
        "packets": 18432,
        "last_error": "",
    },
    "capture": {
        "running": True,
        "connected": True,
        "frames": 3721,
        "last_error": "",
    },
}
LOG_NOTES = (
    "Loaded configuration (defaults)",
    "Synthetic camera ready (1280×720 at 60 fps)",
    "Marker dictionary DICT_3X3_15 loaded",
    "SteamVR driver link connected",
    "OpenXR service started (managed)",
)


class _SyntheticTracking:
    running = True


class _SyntheticVideo:
    running = True


class _SyntheticPairingStore:
    def count(self) -> int:
        return 1


class _SyntheticPhoneCalibrations:
    def count(self) -> int:
        return 1

    def get(self, *_args) -> object:
        return object()


class _ScreenshotRuntime:
    """Duck-typed runtime that supplies fixed, generic UI fixture data."""

    def __init__(self, state: SharedState, base_dir: Path) -> None:
        config = AppConfig()
        config.camera.source = "synthetic"
        config.camera.width = 1280
        config.camera.height = 720
        config.camera.fps = 60
        config.ui.preview_width = 1280
        config.ui.dark_theme = True
        self.config = config
        self.state = state
        self.base_dir = base_dir
        self.running = True
        self.tracking = _SyntheticTracking()
        self.video = _SyntheticVideo()
        self.pairing_store = _SyntheticPairingStore()
        self.phone_calibrations = _SyntheticPhoneCalibrations()
        self._pair_request_handler = None

    def set_pair_request_handler(self, handler) -> None:
        self._pair_request_handler = handler

    def status(self) -> RuntimeStatus:
        return RuntimeStatus(
            camera_fps=60.0,
            camera_frame_ms=16.6,
            camera_resolution=(1280, 720),
            inference_ms=3.2,
            processed_fps=59.8,
            capture_age_ms=21.4,
            prediction_ms=33.3,
            marker_count=3,
            hands_visible=False,
            body_visible=True,
            phone_rate_hz=250.0,
            phone_address=PHONE_ADDRESS,
            phone_last_seen=time.monotonic(),
            phone_accurate=True,
            gamepads=[
                "left: Xbox Controller",
                "right: Xbox Controller",
            ],
            openxr=dict(OPENXR_STATUS),
            driver_connected=True,
            driver_packets=18432,
            driver_status={
                "device_count": 9,
                "uptime_ms": 1842000,
                "state_packets": 18432,
                "parse_errors": 0,
            },
            video_clients=1,
            video_fps=60.0,
            video_frames=8421,
            video_last_error="",
            notes=list(LOG_NOTES),
        )

    def tracking_status(self) -> dict:
        return {
            "running": True,
            "camera": {
                "fps": 60.0,
                "frame_ms": 16.6,
                "width": 1280,
                "height": 720,
                "frames": 8421,
                "error": "",
                "opened": True,
                "fourcc": "MJPG",
                "mode_ok": True,
                "requested_width": 1280,
                "requested_height": 720,
                "requested_fps": 60,
                "inference_ms": 3.2,
                "source": "synthetic",
                "device": "Synthetic scene",
                "dropped_frames": 0,
                "detected_markers": 15,
                "visible_markers": 15,
                "auto_control": True,
                "exposure": 4.0,
                "gain": 1.0,
                "brightness": 0.52,
                "auto_actions": 0,
                "processed_fps": 59.8,
                "capture_age_ms": 21.4,
                "frames_processed": 8421,
                "frames_skipped": 2,
            },
            "phone_camera": {
                "enabled": True,
                "running": True,
                "connected": True,
                "camera_name": "Rear wide camera",
                "address": PHONE_ADDRESS,
                "width": 1920,
                "height": 1080,
                "fps": 60.0,
                "camera_key": "rear-0",
                "frames": 8421,
                "decoder": "h264",
                "cuda": True,
            },
            "markers": True,
            "hands": False,
            "body": True,
            "marker_status": {
                "backend": "opencv-cpu",
                "dictionary": "DICT_3X3_15",
                "detection_ms": 4.6,
                "detection_mean_ms": 4.4,
                "detection_p95_ms": 5.1,
                "error": "",
                "boards": [
                    {"name": "hmd", "state": "TRACKING"},
                    {"name": "left", "state": "TRACKING"},
                    {"name": "right", "state": "TRACKING"},
                ],
            },
            "hand_status": {"delegate": "cpu", "inference_ms": 6.8},
            "body_status": {"delegate": "gpu", "model": "full", "inference_ms": 11.2},
            "gamepads": {"error": ""},
            "phone": {
                "rate_hz": 250.0,
                "address": PHONE_ADDRESS,
                "samples": 18432,
            },
            "driver": {
                "connected": True,
                "packets": 18432,
                "prediction_ms": 33.3,
                "prediction_strength": 100,
                "capture_age_ms": 21.4,
                "processed_fps": 59.8,
            },
            "openxr": dict(OPENXR_STATUS),
        }

    def setup_report(self, *, status=None, tracking=None, **kwargs) -> SetupReport:
        items = (
            SetupItem("camera", "Camera", "ok", "1280×720 at 60 fps", "Ready"),
            SetupItem("markers", "Marker tracking", "ok", "3 boards detected", "Ready"),
            SetupItem("steamvr", "SteamVR driver", "ok", "Connected", "Ready"),
            SetupItem("openxr", "OpenXR runtime", "ok", "Running", "Ready"),
            SetupItem("phone", "Phone", "ok", "1 phone paired", "Ready"),
        )
        return SetupReport(items=items, next_item=None, warnings=())

    def invalidate_setup(self) -> None:
        pass

    def save(self) -> Path:
        return self.base_dir / "config.json"

    def recenter(self) -> None:
        pass

    def start(self, *_args, **_kwargs):
        return [], "started", []

    def start_tracking(self):
        return [], "started", []

    def stop_tracking(self):
        return [], "stopped", []

    def stop(self, *_args, **_kwargs) -> None:
        pass

    def motion_tuning(self) -> tuple[int, int]:
        return (100, 50)

    def set_motion_tuning(
        self, *, prediction_strength=None, smoothness=None
    ) -> tuple[int, int]:
        return self.motion_tuning()

    def apply_config(self, _config) -> list[str]:
        return []

    def diagnostics(self) -> dict:
        return {}

    def toggle_video(self) -> bool:
        return True

    def start_video(self) -> None:
        pass


def _synthetic_preview_state() -> SharedState:
    """Track one deterministic synthetic frame and publish it to shared state."""
    scene = SyntheticScene(width=1280, height=720)
    tracker = BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=scene.boards,
        dictionary=scene.dictionary,
    )
    frame = None
    detections = {}
    base_time = 1.25
    for index in range(5):
        timestamp = base_time + index * 0.033
        frame = scene.render(base_time + index * 0.033)
        detections = tracker.detect(frame, timestamp)
    assert frame is not None

    overlay = OverlayScene(width=1280, height=720)
    import cv2

    canvas = SceneCv2(overlay, cv2)
    tracker.draw(
        frame,
        detections,
        now=base_time + 4 * 0.033 + 0.016,
        driver_poses=None,
        marker_devices={0: 0, 5: 1, 10: 2},
        cv2_module=canvas,
        model=scene.model,
        label_layout=LabelLayout(),
    )
    state = SharedState()
    state.set_markers(detections, base_time + 4 * 0.033)
    state.set_marker_tracker(tracker)
    state.set_preview(
        frame,
        base_time + 4 * 0.033,
        scene=overlay,
        display_image=frame,
    )
    state.set_preview_enabled(False)
    return state


def _stop_timers(window) -> None:
    for name in ("_timer", "_setup_timer", "_preview_timer"):
        timer = getattr(window, name, None)
        if timer is not None:
            timer.stop()


def _save_png(widget, target: Path) -> None:
    if not widget.grab().save(str(target), "PNG"):
        raise RuntimeError(f"could not write screenshot: {target}")
    try:
        target.chmod(0o644)
    except OSError:
        pass


def generate_screenshots(output_dir: Path) -> list[Path]:
    """Render all README screenshots into *output_dir* and return their paths."""
    from PySide6.QtWidgets import QApplication

    from openvrcardboard.ui.main_window import MainWindow
    from openvrcardboard.ui.settings_dialog import SettingsDialog

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(["openvrcardboard-screenshots"])
    base_dir = Path(tempfile.gettempdir()) / "openvrcardboard-screenshots"
    runtime = _ScreenshotRuntime(_synthetic_preview_state(), base_dir)
    window = MainWindow(runtime, start_tracking=False)
    window.resize(*WINDOW_SIZE)
    _stop_timers(window)
    window.show()
    app.processEvents()

    paths: list[Path] = []
    for page in ("preview", "phone", "diagnostics"):
        window.select_page(page)
        _stop_timers(window)
        window._refresh(update_all_pages=True)
        window._refresh_setup()
        app.processEvents()
        target = output_dir / f"{page}.png"
        _save_png(window, target)
        paths.append(target)

    dialog = SettingsDialog(
        runtime.config,
        runtime=runtime,
        base_dir=base_dir,
        initial_section="tracking",
    )
    dialog.resize(*SETTINGS_SIZE)
    dialog.show()
    app.processEvents()
    target = output_dir / "settings.png"
    _save_png(dialog, target)
    paths.append(target)

    dialog.hide()
    dialog.deleteLater()
    window.hide()
    window.deleteLater()
    app.processEvents()
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "screenshots",
        help="Directory for the generated PNG screenshots",
    )
    args = parser.parse_args(argv)
    for path in generate_screenshots(args.output):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
