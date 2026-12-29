#!/usr/bin/env python3
"""Benchmark the desktop built-in stereo game renderer.

The harness drives deterministic 60 FPS frames through
:class:`openvrcardboard.game.StereoGameSource` across mono, SBS and
top-bottom layouts at 720p and the default 1200x1080 per-eye phone size. It
includes both raw rendering and the full ``read_encoded`` JPEG path.

Examples:

    cd desktop
    python ../scripts/benchmark_game_render.py
    python ../scripts/benchmark_game_render.py --json --iterations 10 --repeats 5
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard import game as game_module  # noqa: E402
from openvrcardboard.game import StereoGameSource  # noqa: E402


def _measure(
    source: StereoGameSource,
    operation,
    iterations: int,
    repeats: int,
    warmups: int = 2,
) -> float:
    clock = [1000.0]

    def tick() -> float:
        value = clock[0]
        clock[0] += 1.0 / 60.0
        return value

    with mock.patch.object(game_module.time, "monotonic", side_effect=tick):
        source.open()
        for _ in range(warmups):
            operation(source)
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            for _ in range(iterations):
                operation(source)
            samples.append((time.perf_counter() - started) * 1000.0 / iterations)
    return round(float(statistics.median(samples)), 3)


def measure(iterations: int, repeats: int) -> dict[str, float]:
    metrics: dict[str, float] = {}

    def render(layout: str, width: int, height: int, encoded: bool = False):
        source = StereoGameSource(layout, width, height)

        def operation(instance: StereoGameSource):
            if encoded:
                return instance.read_encoded(layout, width, height, 65)
            return instance.read()

        return _measure(source, operation, iterations, repeats)

    metrics["read_sbs_640x360"] = render("sbs", 640, 360)
    metrics["read_sbs_1280x720"] = render("sbs", 1280, 720)
    metrics["read_sbs_1200x1080"] = render("sbs", 1200, 1080)
    metrics["read_top_bottom_1200x1080"] = render("top_bottom", 1200, 1080)
    metrics["read_mono_1200x1080"] = render("mono", 1200, 1080)
    metrics["read_encoded_sbs_1200x1080"] = render(
        "sbs", 1200, 1080, encoded=True
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    iterations = max(1, args.iterations)
    repeats = max(1, args.repeats)
    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "iterations": iterations,
        "repeats": repeats,
        "metrics_ms": measure(iterations, repeats),
    }
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return
    print(f"Python {report['environment']['python']}")
    for name, value in report["metrics_ms"].items():
        print(f"{name:40s} {value:9.3f} ms")


if __name__ == "__main__":
    main()
