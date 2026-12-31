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
from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from openvrcardboard.calibration import CameraModel  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.overlay import (  # noqa: E402
    CircleOp,
    LineOp,
    OverlayScene,
    PolylineOp,
    RectOp,
    TextOp,
)
from openvrcardboard.pipeline import (  # noqa: E402
    TrackingWorker,
    _bake_preview_overlays,
    _downscale_preview,
    _preview_surface_bgra,
    _PreviewJob,
    _scale_preview_surface_bgra,
)
from openvrcardboard.runtime import Runtime  # noqa: E402
from openvrcardboard.setup_guide import SetupReport  # noqa: E402
from openvrcardboard.types import RuntimeStatus  # noqa: E402
from openvrcardboard.ui import theme  # noqa: E402
from openvrcardboard.ui.components import _fit_rect  # noqa: E402
from openvrcardboard.ui.home_page import _numpy_to_qimage  # noqa: E402
from openvrcardboard.ui.main_window import MainWindow  # noqa: E402
from openvrcardboard.ui.overlay_painter import paint_overlay_scene  # noqa: E402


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


def _representative_scene() -> OverlayScene:
    """Scene with the op mix recorded by a three-board tracking preview."""
    ops = [
        LineOp((80.0 + 7 * index, 120.0), (200.0 + 5 * index, 280.0), (40, 220, 40), 2)
        for index in range(21)
    ]
    ops.extend(
        PolylineOp(
            (
                (120.0 + 12 * index, 150.0),
                (210.0 + 9 * index, 130.0),
                (260.0 + 8 * index, 220.0),
                (150.0 + 12 * index, 260.0),
            ),
            (0, 200, 255),
            2,
            True,
        )
        for index in range(18)
    )
    ops.extend(
        TextOp(
            "DRIVER HMD markers +35ms",
            (60.0, 90.0 + 24 * index),
            0.6,
            (255, 255, 255),
            1,
            200,
        )
        for index in range(12)
    )
    ops.extend(
        CircleOp((300.0 + 25 * index, 350.0), 6.0, (0, 0, 255), 2)
        for index in range(5)
    )
    ops.append(RectOp((40.0, 40.0), (260.0, 130.0), (60, 60, 60), -1))
    return OverlayScene(width=1280, height=720, ops=ops)


def _measure_overlay_paint_us(iterations: int) -> float:
    scene = _representative_scene()
    canvas = QImage(1120, 630, QImage.Format.Format_ARGB32_Premultiplied)
    target = QRectF(0.0, 0.0, 1120.0, 630.0)

    def paint() -> None:
        painter = QPainter(canvas)
        paint_overlay_scene(painter, scene, target)
        painter.end()

    for _ in range(20):
        paint()
    started = time.perf_counter()
    for _ in range(iterations):
        paint()
    return (time.perf_counter() - started) / max(1, iterations) * 1e6


def _preview_image() -> np.ndarray:
    height, width = 720, 1280
    y, x = np.mgrid[0:height, 0:width]
    return np.ascontiguousarray(
        np.stack(
            [
                (x * 255 // width).astype(np.uint8),
                (y * 255 // height).astype(np.uint8),
                ((x + y) * 255 // (width + height)).astype(np.uint8),
            ],
            axis=2,
        )
    )


def _measure_preview_paint_us(widget, iterations: int) -> float:
    canvas = QImage(
        widget._image.size(),
        QImage.Format.Format_ARGB32_Premultiplied,
    )

    def paint() -> None:
        widget._image.render(canvas)

    for _ in range(10):
        paint()
    started = time.perf_counter()
    for _ in range(max(1, iterations)):
        paint()
    return (time.perf_counter() - started) / max(1, iterations) * 1e6


def _measure_preview_gui_us(
    widget,
    display,
    iterations: int,
    *,
    scene: OverlayScene | None = None,
    overlay_baked: bool = False,
) -> float:
    """Time converting, uploading and painting one published preview frame."""
    canvas = QImage(
        widget._image.size(),
        QImage.Format.Format_ARGB32_Premultiplied,
    )

    def refresh() -> None:
        qimage = _numpy_to_qimage(display, copy=False)
        if qimage is None:
            return
        widget.set_frame(
            qimage,
            scene,
            overlay_baked=overlay_baked,
        )
        widget._image.render(canvas)

    for _ in range(5):
        refresh()
    started = time.perf_counter()
    for _ in range(max(1, iterations)):
        refresh()
    return (time.perf_counter() - started) / max(1, iterations) * 1e6


def _measure_preview_bake_us(
    display,
    scene: OverlayScene,
    iterations: int,
) -> float:
    """Time painting the representative vector scene into a BGRA surface."""
    height, width = int(display.shape[0]), int(display.shape[1])

    def bake() -> bool:
        return _bake_preview_overlays(display, scene, width, height)

    for _ in range(5):
        bake()
    started = time.perf_counter()
    for _ in range(max(1, iterations)):
        bake()
    return (time.perf_counter() - started) / max(1, iterations) * 1e6


def _measure_preview_surface_us(
    source,
    target_width: int,
    target_height: int,
    *,
    mirrored: bool,
    iterations: int,
) -> tuple[float | None, float | None]:
    """Compare legacy resize+BGRA with the single-pass warp surface path."""
    try:
        import cv2
    except ImportError:
        return None, None

    def legacy():
        if mirrored:
            frame = cv2.flip(source, 1)
        else:
            frame = source.copy()
        scaled = _downscale_preview(cv2, frame, target_width, target_height)
        return _preview_surface_bgra(cv2, scaled)

    def warp():
        # The pipeline still publishes the full-resolution preview image, so
        # both paths pay the same copy/flip; the comparison isolates the
        # scaled BGRA display surface.
        if mirrored:
            cv2.flip(source, 1)
        else:
            source.copy()
        return _scale_preview_surface_bgra(
            cv2,
            source,
            target_width,
            target_height,
            mirrored=mirrored,
        )

    if warp() is None:
        return None, None
    for _ in range(5):
        legacy()
        warp()
    count = max(1, iterations)
    started = time.perf_counter()
    for _ in range(count):
        legacy()
    legacy_us = (time.perf_counter() - started) / count * 1e6
    started = time.perf_counter()
    for _ in range(count):
        warp()
    warp_us = (time.perf_counter() - started) / count * 1e6
    return legacy_us, warp_us


def measure(iterations: int, timer_seconds: float) -> dict:
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, True)
    overlay_paint_us = _measure_overlay_paint_us(min(iterations, 500))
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

            # Feed two real preview publications through the pipeline.  The
            # first lets the Preview widget report its paint rectangle; the
            # second shows whether the pipeline scales the display copy to
            # that exact rectangle so the widget can blit 1:1.
            preview_widget = window.home_page.preview_widget
            frame_model = CameraModel.estimate(1280, 720, 60.0)
            worker = TrackingWorker(
                runtime.state,
                config,
                frame_model,
                [0.0, 1.5, -1.5],
                [0.0, 1.0, 0.0, 0.0],
                camera=object(),
            )
            preview_image = _preview_image()
            job = _PreviewJob(
                image=preview_image,
                timestamp=1.0,
                model=frame_model,
                detections={},
                hands={},
                body=None,
            )
            worker._render_preview(job)
            window._refresh_preview()
            app.processEvents()
            worker._render_preview(job)
            window._refresh_preview()
            app.processEvents()
            display, _ = runtime.state.preview_display()
            display_shape = (
                (int(display.shape[0]), int(display.shape[1]))
                if display is not None
                else (0, 0)
            )
            canvas_size = preview_widget._image.size()
            surface = _fit_rect(
                1280,
                720,
                canvas_size.width(),
                canvas_size.height(),
            )
            surface_height = int(surface.height())
            surface_width = int(surface.width())
            display_matches_surface = display_shape == (
                surface_height,
                surface_width,
            )
            preview_paint_us = _measure_preview_paint_us(
                preview_widget,
                min(max(1, iterations), 300),
            )
            preview_gui_us = _measure_preview_gui_us(
                preview_widget,
                display if display is not None else surface,
                min(max(1, iterations), 200),
            )
            preview_gui_vector_us = None
            preview_gui_baked_us = None
            preview_bake_us = None
            if display is not None:
                scene = _representative_scene()
                baked_display = display.copy()
                bake_iterations = min(max(1, iterations), 200)
                preview_bake_us = _measure_preview_bake_us(
                    baked_display,
                    scene,
                    bake_iterations,
                )
                preview_gui_vector_us = _measure_preview_gui_us(
                    preview_widget,
                    display,
                    bake_iterations,
                    scene=scene,
                    overlay_baked=False,
                )
                preview_gui_baked_us = _measure_preview_gui_us(
                    preview_widget,
                    baked_display,
                    bake_iterations,
                    scene=scene,
                    overlay_baked=True,
                )
            display_channels = (
                int(display.shape[2])
                if display is not None and display.ndim == 3
                else (1 if display is not None else 0)
            )
            preview_surface_legacy_us = None
            preview_surface_warp_us = None
            preview_surface_mirrored_legacy_us = None
            preview_surface_mirrored_warp_us = None
            if surface_width > 0 and surface_height > 0:
                scale_iterations = min(max(1, iterations), 200)
                (
                    preview_surface_legacy_us,
                    preview_surface_warp_us,
                ) = _measure_preview_surface_us(
                    preview_image,
                    surface_width,
                    surface_height,
                    mirrored=False,
                    iterations=scale_iterations,
                )
                (
                    preview_surface_mirrored_legacy_us,
                    preview_surface_mirrored_warp_us,
                ) = _measure_preview_surface_us(
                    preview_image,
                    surface_width,
                    surface_height,
                    mirrored=True,
                    iterations=scale_iterations,
                )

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
            preview_enabled_off_preview = bool(runtime.state.preview_enabled)

            # One status timer tick on the Phone page must update that page
            # only; hidden pages refresh immediately when navigated back to.
            status_update_counts = {
                "preview": 0,
                "phone": 0,
                "diagnostics": 0,
            }
            original_updates = {
                "preview": window.home_page.update_status,
                "phone": window.phone_page.update_status,
                "diagnostics": window.diagnostics_page.update_status,
            }
            try:
                for key, original in original_updates.items():
                    def record_update(*args, _key=key, _original=original, **kwargs):
                        status_update_counts[_key] += 1
                        return _original(*args, **kwargs)

                    if key == "preview":
                        window.home_page.update_status = record_update
                    elif key == "phone":
                        window.phone_page.update_status = record_update
                    else:
                        window.diagnostics_page.update_status = record_update
                window._timer.timeout.emit()
            finally:
                window.home_page.update_status = original_updates["preview"]
                window.phone_page.update_status = original_updates["phone"]
                window.diagnostics_page.update_status = original_updates[
                    "diagnostics"
                ]
            hidden_page_status_updates_per_refresh = (
                status_update_counts["preview"] + status_update_counts["diagnostics"]
            )
            visible_page_status_updates_per_refresh = status_update_counts["phone"]

            setup_refreshes_off_preview = 0
            original_setup_report = runtime.setup_report

            def count_setup_report(*args, **kwargs):
                nonlocal setup_refreshes_off_preview
                setup_refreshes_off_preview += 1
                return original_setup_report(*args, **kwargs)

            runtime.setup_report = count_setup_report
            try:
                window._setup_timer.timeout.emit()
            finally:
                runtime.setup_report = original_setup_report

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
            # Hidden or minimized windows cannot show status or setup state;
            # their polling timers should stop and resume on show/restore.
            window.hide()
            app.processEvents()
            status_timer_active_hidden = window._timer.isActive()
            setup_timer_active_hidden = window._setup_timer.isActive()
            return {
                "preview_refresh_us": round(preview_refresh_us, 2),
                "state_locks_per_preview_refresh": round(locks_per_refresh, 2),
                "timer_wakeups_per_s_off_preview": round(timer_wakeups_per_s, 2),
                "timer_active_off_preview": timer_active_off_preview,
                "preview_enabled_off_preview": preview_enabled_off_preview,
                "hidden_page_status_updates_per_refresh": (
                    hidden_page_status_updates_per_refresh
                ),
                "visible_page_status_updates_per_refresh": (
                    visible_page_status_updates_per_refresh
                ),
                "setup_refreshes_off_preview": setup_refreshes_off_preview,
                "status_timer_active_hidden": status_timer_active_hidden,
                "setup_timer_active_hidden": setup_timer_active_hidden,
                "off_page_wakeups": off_page_wakeups,
                "off_page_publications": publications,
                "overlay_paint_us": round(overlay_paint_us, 2),
                "status_refresh_us": round(refresh_us, 2),
                "preview_surface_width": surface_width,
                "preview_surface_height": surface_height,
                "preview_display_height": display_shape[0],
                "preview_display_width": display_shape[1],
                "preview_display_channels": display_channels,
                "preview_display_matches_surface": display_matches_surface,
                "preview_paint_us": round(preview_paint_us, 2),
                "preview_gui_us": round(preview_gui_us, 2),
                "preview_gui_vector_us": (
                    round(preview_gui_vector_us, 2)
                    if preview_gui_vector_us is not None
                    else None
                ),
                "preview_gui_baked_us": (
                    round(preview_gui_baked_us, 2)
                    if preview_gui_baked_us is not None
                    else None
                ),
                "preview_bake_us": (
                    round(preview_bake_us, 2)
                    if preview_bake_us is not None
                    else None
                ),
                "preview_surface_legacy_us": (
                    round(preview_surface_legacy_us, 2)
                    if preview_surface_legacy_us is not None
                    else None
                ),
                "preview_surface_warp_us": (
                    round(preview_surface_warp_us, 2)
                    if preview_surface_warp_us is not None
                    else None
                ),
                "preview_surface_mirrored_legacy_us": (
                    round(preview_surface_mirrored_legacy_us, 2)
                    if preview_surface_mirrored_legacy_us is not None
                    else None
                ),
                "preview_surface_mirrored_warp_us": (
                    round(preview_surface_mirrored_warp_us, 2)
                    if preview_surface_mirrored_warp_us is not None
                    else None
                ),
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
