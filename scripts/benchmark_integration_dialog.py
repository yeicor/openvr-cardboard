#!/usr/bin/env python3
"""Benchmark IntegrationDialog opening, status refresh and XR discovery.

The harness isolates HOME, XDG data/config directories and application
integration state inside temporary directories and populates deterministic
SteamVR and desktop-entry fixtures. It records main-thread construction time,
time until discovered XR applications are ready, and repeated status refreshes
without reading or modifying the user's real configuration or installations.

Example:

    cd desktop
    QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_integration_dialog.py
    QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_integration_dialog.py \\
        --iterations 20 --repeats 7
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))


def _desktop_entry(name: str, categories: str, *, xr: bool = False) -> str:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        f"Name={name}",
        f"Exec=/usr/bin/{name.lower().replace(' ', '-')} %U",
        f"Categories={categories};",
        "Terminal=false",
    ]
    if xr:
        lines.extend(("X-XR-Plugin=true", "X-XR-Plugin-Exec=fixture-xr --openxr %U"))
    return "\n".join(lines) + "\n"


def _write_xr_fixture(root: Path, *, count: int, xr: bool, offset: int = 0) -> None:
    applications = root / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        number = offset + index
        (applications / f"fixture-{number:03d}.desktop").write_text(
            _desktop_entry(f"Fixture App {number}", "Graphics;Utility"),
            encoding="utf-8",
        )
    if xr:
        (applications / "fixture-xr.desktop").write_text(
            _desktop_entry("Fixture XR", "Graphics;XR", xr=True),
            encoding="utf-8",
        )


def _make_steamvr(home: Path) -> None:
    steam = home / ".steam" / "steam"
    library = home / "SteamLibrary"
    (library / "steamapps" / "common" / "SteamVR" / "drivers").mkdir(
        parents=True
    )
    (library / "steamapps" / "common" / "SteamVR" / "bin").mkdir()
    (steam / "steamapps").mkdir(parents=True)
    (steam / "config").mkdir()
    folder_list = (
        '"libraryfolders"\n{\n'
        f'\t"0" {{ "path" "{steam}" }}\n'
        f'\t"1" {{ "path" "{library}" }}\n'
        "}\n"
    )
    for vdf in (
        steam / "steamapps" / "libraryfolders.vdf",
        steam / "config" / "libraryfolders.vdf",
    ):
        vdf.write_text(folder_list, encoding="utf-8")


@contextmanager
def _isolated_environment(values: dict[str, str]):
    previous = {key: os.environ.get(key) for key in values}
    cleared = ("OPENVRCARDBOARD_STEAMVR", "STEAMVR_HOME")
    previous_cleared = {key: os.environ.get(key) for key in cleared}
    for key in cleared:
        os.environ.pop(key, None)
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        for key, value in previous_cleared.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_benchmark(*, iterations: int = 20, repeats: int = 5) -> dict:
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from openvrcardboard.config import AppConfig
    from openvrcardboard.ui import theme
    from openvrcardboard.ui.integration_dialog import IntegrationDialog

    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, True)
    with tempfile.TemporaryDirectory(
        prefix="openvrcardboard-integration-bench-"
    ) as raw:
        root = Path(raw)
        home_data = root / "home-data"
        system_data = root / "system-data"
        xr_data = root / "xr-data"
        _write_xr_fixture(home_data, count=60, xr=False)
        _write_xr_fixture(system_data, count=180, xr=False, offset=60)
        _write_xr_fixture(xr_data, count=0, xr=True)
        home = root / "home"
        home.mkdir()
        _make_steamvr(home)
        app_dir = root / "app"
        env = {
            "HOME": str(home),
            "XDG_DATA_HOME": str(home_data),
            "XDG_DATA_DIRS": f"{system_data}:{xr_data}",
            "XDG_CONFIG_HOME": str(root / "xdg-config"),
            "OPENVRCARDBOARD_CONFIG_DIR": str(root / "app-config"),
            "OPENVRCARDBOARD_INTEGRATION_STATE": str(root / "integration.json"),
        }

        def open_dialog():
            started = time.perf_counter()
            dialog = IntegrationDialog(
                AppConfig(), app_dir, platform="linux"
            )
            constructed = time.perf_counter()

            def ready() -> bool:
                return (
                    dialog.xr_app_combo.count() == 1
                    and dialog._last_state is not None
                )

            loop = QEventLoop()
            timed_out = {"value": False}

            def on_timeout() -> None:
                timed_out["value"] = True
                loop.quit()

            status_signal = getattr(dialog, "status_loaded", None)
            xr_signal = getattr(dialog, "xr_apps_loaded", None)
            if status_signal is not None:
                status_signal.connect(lambda *args: loop.quit())
            if xr_signal is not None:
                xr_signal.connect(lambda *args: loop.quit())

            dialog.show()
            app.processEvents()
            if not ready():
                timeout = QTimer()
                timeout.setSingleShot(True)
                timeout.timeout.connect(on_timeout)
                timeout.start(5000)
                while not ready() and not timed_out["value"]:
                    loop.exec()
                timeout.stop()
                if not ready():
                    raise RuntimeError(
                        "benchmark fixture did not discover its XR entry"
                    )
            ready_at = time.perf_counter()
            return (
                dialog,
                (constructed - started) * 1e6,
                (ready_at - started) * 1e6,
            )

        with _isolated_environment(env):
            # Warm Qt's style, font and module import caches.
            warm, _, _ = open_dialog()
            warm.close()
            warm.deleteLater()
            app.processEvents()

            construct_samples: list[float] = []
            ready_samples: list[float] = []
            refresh_samples: list[float] = []
            for _ in range(max(1, repeats)):
                dialog, construct_us, ready_us = open_dialog()
                try:
                    construct_samples.append(construct_us)
                    ready_samples.append(ready_us)
                    started = time.perf_counter()
                    for _ in range(max(1, iterations)):
                        dialog._refresh()
                    refresh_samples.append(
                        (time.perf_counter() - started)
                        / max(1, iterations)
                        * 1e6
                    )
                finally:
                    dialog.close()
                    dialog.deleteLater()
                    app.processEvents()

    return {
        "iterations": max(1, iterations),
        "repeats": max(1, repeats),
        "platform": sys.platform,
        "xr_entries": 241,
        "construct_us": round(statistics.median(construct_samples), 1),
        "xr_ready_us": round(statistics.median(ready_samples), 1),
        "status_refresh_us": round(statistics.median(refresh_samples), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--iterations and --repeats must be positive")
    result = run_benchmark(
        iterations=args.iterations, repeats=args.repeats
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
