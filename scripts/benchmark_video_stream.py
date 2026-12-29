#!/usr/bin/env python3
"""Benchmark the desktop phone-video JPEG streaming path.

The harness measures the CPU work between a capture source and a compressed
phone frame without sockets or hardware: color-channel conversion in the
camera/screen sources, mono/stereo composition, full source ``read_encoded``
paths and RGB-to-JPEG encoding at 720p and the default 2400x1080 SBS size.

Examples:

    cd desktop
    python ../scripts/benchmark_video_stream.py
    python ../scripts/benchmark_video_stream.py --json --iterations 5 --repeats 5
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

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard import video as video_module  # noqa: E402
from openvrcardboard.video import (  # noqa: E402
    CameraSource,
    ScreenSource,
    TestPatternSource,
    compose_image,
    encode_jpeg,
)


def _rgb_image(width: int, height: int) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width]
    array = np.empty((height, width, 3), dtype=np.uint8)
    array[:, :, 0] = (x * 255 // max(1, width - 1)).astype(np.uint8)
    array[:, :, 1] = (y * 255 // max(1, height - 1)).astype(np.uint8)
    array[:, :, 2] = ((x + y) * 255 // max(1, width + height - 2)).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _bgr_frame(width: int, height: int) -> np.ndarray:
    rgb = np.asarray(_rgb_image(width, height), dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _bgra_frame(width: int, height: int) -> np.ndarray:
    bgr = _bgr_frame(width, height)
    bgra = np.empty((height, width, 4), dtype=np.uint8)
    bgra[:, :, :3] = bgr
    bgra[:, :, 3] = 255
    return bgra


class _FixedCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame

    def read(self) -> tuple[bool, np.ndarray]:
        return True, self.frame

    def release(self) -> None:
        pass


class _FixedMSS:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.monitors = [{"left": 0, "top": 0, "width": 1, "height": 1}]

    def grab(self, capture) -> np.ndarray:
        return self.frame

    def close(self) -> None:
        pass


def _measure(fn, iterations: int, repeats: int, warmups: int = 2) -> float:
    for _ in range(warmups):
        fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) * 1000.0 / iterations)
    return round(float(statistics.median(samples)), 3)


def measure(iterations: int, repeats: int) -> dict:
    image_720p = _rgb_image(1280, 720)
    image_sbs = _rgb_image(2400, 1080)
    image_eye = _rgb_image(1200, 1080)
    bgr_720p = _bgr_frame(1280, 720)
    bgra_1080p = _bgra_frame(1920, 1080)

    camera = CameraSource(1, 1280, 720, 30)
    camera._capture = _FixedCapture(bgr_720p)
    screen = ScreenSource(monitor=1)
    screen._mss = _FixedMSS(bgra_1080p)
    screen._capture = object()
    pattern = TestPatternSource(1200, 1080, "grid")

    metrics: dict[str, float] = {}
    metrics["encode_jpeg_1280x720_rgb"] = _measure(
        lambda: encode_jpeg(image_720p, 65), iterations, repeats
    )
    metrics["encode_jpeg_2400x1080_rgb"] = _measure(
        lambda: encode_jpeg(image_sbs, 65), iterations, repeats
    )
    metrics["compose_image_sbs_1200x1080"] = _measure(
        lambda: compose_image(image_eye, "sbs", 1200, 1080),
        iterations,
        repeats,
    )
    metrics["camera_source_read_1280x720"] = _measure(
        lambda: camera.read(), iterations, repeats
    )
    metrics["camera_source_read_encoded_sbs_1280x720"] = _measure(
        lambda: camera.read_encoded("sbs", 1280, 720, 65), iterations, repeats
    )
    metrics["screen_source_read_1920x1080"] = _measure(
        lambda: screen.read(), iterations, repeats
    )
    metrics["screen_source_read_encoded_mono_1920x1080"] = _measure(
        lambda: screen.read_encoded("mono", 1920, 1080, 65),
        iterations,
        repeats,
    )
    metrics["screen_source_read_encoded_sbs_1200x1080"] = _measure(
        lambda: screen.read_encoded("sbs", 1200, 1080, 65),
        iterations,
        repeats,
    )
    with (
        mock.patch.object(video_module.time, "monotonic", return_value=100.0),
        mock.patch.object(video_module.time, "strftime", return_value="12:00:00"),
    ):
        metrics["test_pattern_read_encoded_sbs_1200x1080"] = _measure(
            lambda: pattern.read_encoded("sbs", 1200, 1080, 65),
            iterations,
            repeats,
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    iterations = max(1, args.iterations)
    repeats = max(1, args.repeats)
    cv2 = video_module._cv2_encoder()
    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": getattr(cv2, "__version__", None),
        },
        "iterations": iterations,
        "repeats": repeats,
        "metrics_ms": measure(iterations, repeats),
    }
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return
    print(f"Python {report['environment']['python']} / OpenCV {report['environment']['opencv']}")
    for name, value in report["metrics_ms"].items():
        print(f"{name:44s} {value:9.3f} ms")


if __name__ == "__main__":
    main()
