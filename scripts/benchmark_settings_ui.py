#!/usr/bin/env python3
"""Measure Settings dialog open and first-visit construction costs.

Builds the real offscreen ``SettingsDialog`` with a deterministic camera-mode
probe (no hardware access) and records how long it takes to construct, show
and process events for the default and common setup-guide entry points.  It
also opens a fresh dialog and visits every section once so deferred page work
is accounted for instead of merely disappearing from the opening metric.

Examples:

    cd desktop
    QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_settings_ui.py
    QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_settings_ui.py --repeats 7
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

DESKTOP_ROOT = Path(__file__).resolve().parents[1] / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from openvrcardboard.camera_modes import CameraMode  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.ui import settings_dialog as settings_dialog_module  # noqa: E402
from openvrcardboard.ui import theme  # noqa: E402
from openvrcardboard.ui.settings_dialog import (  # noqa: E402
    SECTION_DEFINITIONS,
    SettingsDialog,
)

_MODE_PROBE = (
    CameraMode(1920, 1080, 60),
    CameraMode(1280, 720, 120),
    CameraMode(1280, 720, 60),
)


def _dispose(app: QApplication, dialog: SettingsDialog) -> None:
    dialog.close()
    dialog.deleteLater()
    app.processEvents()


def _open_measurement(
    app: QApplication, initial_section: str | None
) -> tuple[float, float, int]:
    started = time.perf_counter()
    dialog = SettingsDialog(AppConfig(), initial_section=initial_section)
    constructed = time.perf_counter()
    dialog.show()
    app.processEvents()
    finished = time.perf_counter()
    widget_count = len(dialog.findChildren(QWidget))
    open_us = (finished - started) * 1e6
    construct_us = (constructed - started) * 1e6
    _dispose(app, dialog)
    return open_us, construct_us, widget_count


def _full_visit_measurement(app: QApplication) -> tuple[float, dict[str, float]]:
    started = time.perf_counter()
    dialog = SettingsDialog(AppConfig())
    dialog.show()
    app.processEvents()
    first_visit: dict[str, float] = {}
    for key, title in SECTION_DEFINITIONS:
        visit_started = time.perf_counter()
        assert dialog.select_section(title)
        app.processEvents()
        first_visit[key] = (time.perf_counter() - visit_started) * 1e6
    total_us = (time.perf_counter() - started) * 1e6
    _dispose(app, dialog)
    return total_us, first_visit


def measure(repeats: int) -> dict:
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, True)
    settings_dialog_module.probe_camera_modes = lambda **kwargs: list(_MODE_PROBE)

    # Warm Qt's style, font and internal allocators so the first sample does
    # not include one-off process startup work.
    _open_measurement(app, None)

    scenarios = (
        ("default", None),
        ("tracking", "tracking"),
        ("phone", "phone"),
    )
    samples: dict[str, dict[str, list[float]]] = {
        name: {"open_us": [], "construct_us": [], "widgets": []}
        for name, _ in scenarios
    }
    for _ in range(repeats):
        for name, initial in scenarios:
            open_us, construct_us, widgets = _open_measurement(app, initial)
            samples[name]["open_us"].append(open_us)
            samples[name]["construct_us"].append(construct_us)
            samples[name]["widgets"].append(float(widgets))

    full_visit_totals: list[float] = []
    visits: dict[str, list[float]] = {key: [] for key, _ in SECTION_DEFINITIONS}
    for _ in range(repeats):
        total_us, first_visit = _full_visit_measurement(app)
        full_visit_totals.append(total_us)
        for key, value in first_visit.items():
            visits[key].append(value)

    report: dict = {
        "repeats": repeats,
        "widgets_at_open": {
            name: int(statistics.median(values["widgets"]))
            for name, values in samples.items()
        },
        "open_us": {},
        "construct_us": {},
        "full_visit_total_us": round(statistics.median(full_visit_totals), 1),
        "first_visit_us": {
            key: round(statistics.median(values), 1)
            for key, values in visits.items()
        },
    }
    for name, values in samples.items():
        report["open_us"][name] = round(statistics.median(values["open_us"]), 1)
        report["construct_us"][name] = round(
            statistics.median(values["construct_us"]), 1
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = measure(max(1, int(args.repeats)))
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
