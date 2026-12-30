#!/usr/bin/env python3
"""Measure vector overlay recording for a three-board preview frame.

The desktop preview no longer rasterises annotations into camera pixels: the
tracking loop records them into an ``OverlayScene`` for the native QPainter
renderer.  This harness builds a deterministic synthetic three-board scene and
the same driver previews the live application publishes, then times
``BoardTracker.draw`` recording into ``SceneCv2`` at 1280x720 without opening a
camera or touching user configuration.

Example:

    cd desktop
    python ../scripts/benchmark_overlay_recording.py
    python ../scripts/benchmark_overlay_recording.py --iterations 500 --repeats 7
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from openvrcardboard.boards import boards_from_config  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.fusion import DriverPosePreview  # noqa: E402
from openvrcardboard.markers import BoardTracker  # noqa: E402
from openvrcardboard.mathutil import normalize  # noqa: E402
from openvrcardboard.overlay import (  # noqa: E402
    LabelLayout,
    OverlayScene,
    SceneCv2,
)
from openvrcardboard.protocol import DeviceId  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402
from openvrcardboard.types import Pose  # noqa: E402

_WIDTH = 1280
_HEIGHT = 720


def _fixture():
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(_WIDTH, _HEIGHT, boards=boards)
    scene.camera_position = np.array([0.0, 1.20, -2.00], dtype=np.float64)
    tracker = BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=boards,
        dictionary=config.camera.dictionary,
        max_reprojection_error=config.camera.max_reprojection_error,
    )
    marker_devices = {
        int(config.tracking.hmd_marker_id): int(DeviceId.HMD),
        int(config.tracking.left_marker_id): int(DeviceId.LEFT),
        int(config.tracking.right_marker_id): int(DeviceId.RIGHT),
    }
    frame = scene.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    previews = {}
    for marker_id, device_id in marker_devices.items():
        detection = detections[marker_id]
        position = np.asarray(
            detection.raw_position, dtype=np.float64
        ) + np.array([0.001, 0.0, 0.0], dtype=np.float64)
        pose = Pose(
            position=position,
            rotation=normalize(detection.raw_rotation),
            timestamp=0.0,
            valid=True,
            source="markers",
        )
        previews[int(device_id)] = DriverPosePreview(
            device_id=int(device_id),
            pose=pose,
            source="markers",
            prediction_ms=35.0,
            age_ms=10.0,
            horizon_ms=35.0,
            stale=False,
        )
    return scene, tracker, frame, detections, previews, marker_devices


def _measure_us(fn, iterations: int, repeats: int, warmups: int = 3) -> float:
    for _ in range(min(warmups, iterations)):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return round(float(statistics.median(samples)), 3)


def run_benchmark(iterations: int = 500, repeats: int = 7) -> dict:
    scene, tracker, frame, detections, previews, marker_devices = _fixture()
    layout = LabelLayout()
    frame_index = 0

    def record() -> int:
        nonlocal frame_index
        stamp = frame_index / 30.0
        frame_index += 1
        layout.begin_frame(stamp, _WIDTH, _HEIGHT)
        overlay = OverlayScene(width=_WIDTH, height=_HEIGHT)
        canvas = SceneCv2(overlay, cv2)
        tracker.draw(
            frame,
            detections,
            now=stamp,
            driver_poses=previews,
            marker_devices=marker_devices,
            cv2_module=canvas,
            model=scene.model,
            label_layout=layout,
        )
        return len(overlay.ops)

    record_us = _measure_us(record, iterations, repeats, warmups=10)
    return {
        "iterations": iterations,
        "repeats": repeats,
        "platform": sys.platform,
        "overlay_record_3boards_720p_us": record_us,
        "overlay_record_3boards_720p_ms": round(record_us / 1000.0, 4),
        "recorded_ops": record(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--iterations and --repeats must be positive")
    result = run_benchmark(args.iterations, args.repeats)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
