#!/usr/bin/env python3
"""Benchmark setup-guide evaluation and SteamVR integration discovery.

The harness isolates HOME, XDG_CONFIG_HOME and the application config/state
paths inside temporary directories, then measures SteamVR discovery, integration
status and full setup reports with and without a SteamVR fixture. No real user
configuration or Steam installation is read or modified.

Example:

    cd desktop
    python ../scripts/benchmark_setup_guide.py
    python ../scripts/benchmark_setup_guide.py --iterations 20 --repeats 7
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

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard import integration  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.setup_guide import evaluate_setup  # noqa: E402


def _quiet_config() -> AppConfig:
    config = AppConfig()
    config.camera.source = "synthetic"
    config.tracking.markers_enabled = False
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    config.phone.video_enabled = False
    config.phone.camera_enabled = False
    config.gamepad.enabled = False
    config.openxr.enabled = False
    return config


@contextmanager
def _isolated_environment(home: Path):
    values = {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / "xdg-config"),
        "OPENVRCARDBOARD_CONFIG_DIR": str(home / "app-config"),
        "OPENVRCARDBOARD_INTEGRATION_STATE": str(home / "integration.json"),
    }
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


def _measure(fn, iterations: int, repeats: int, warmups: int = 2) -> float:
    for _ in range(min(warmups, iterations)):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return round(float(statistics.median(samples)), 3)


def _measure_environment(
    home: Path,
    config: AppConfig,
    iterations: int,
    repeats: int,
    *,
    found: bool,
) -> dict[str, float]:
    suffix = "found" if found else "missing"
    with _isolated_environment(home):
        base_dir = home / "app"
        state_path = home / "missing-integration.json"
        results = {
            f"find_steamvr_{suffix}_us": _measure(
                lambda: integration.find_steamvr(None), iterations, repeats
            ),
            f"integration_status_{suffix}_us": _measure(
                lambda: integration.status(state_path), iterations, repeats
            ),
            f"evaluate_setup_integration_{suffix}_us": _measure(
                lambda: evaluate_setup(
                    config,
                    base_dir=base_dir,
                    integration_state_path=state_path,
                    validation_warnings=[],
                    status=object(),
                ),
                iterations,
                repeats,
            ),
            f"evaluate_setup_full_{suffix}_us": _measure(
                lambda: evaluate_setup(
                    config,
                    base_dir=base_dir,
                    integration_state_path=state_path,
                    status=object(),
                ),
                iterations,
                repeats,
            ),
        }
    return results


def run_benchmark(
    iterations: int = 30, repeats: int = 7
) -> dict[str, float | int | str]:
    config = _quiet_config()
    with tempfile.TemporaryDirectory(prefix="openvrcardboard-setup-bench-") as raw:
        root = Path(raw)
        missing_home = root / "missing"
        missing_home.mkdir()
        found_home = root / "found"
        _make_steamvr(found_home)

        results: dict[str, float | int | str] = {
            "iterations": iterations,
            "repeats": repeats,
            "platform": sys.platform,
        }
        with _isolated_environment(missing_home):
            results["evaluate_setup_live_us"] = _measure(
                lambda: evaluate_setup(
                    config,
                    base_dir=missing_home / "app",
                    validation_warnings=[],
                    check_integration=False,
                    status=object(),
                ),
                iterations,
                repeats,
            )
            results["evaluate_setup_validation_live_us"] = _measure(
                lambda: evaluate_setup(
                    config,
                    base_dir=missing_home / "app",
                    check_integration=False,
                    status=object(),
                ),
                iterations,
                repeats,
            )
        results.update(
            _measure_environment(
                missing_home, config, iterations, repeats, found=False
            )
        )
        results.update(
            _measure_environment(
                found_home, config, iterations, repeats, found=True
            )
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--iterations and --repeats must be positive")
    result = run_benchmark(args.iterations, args.repeats)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
