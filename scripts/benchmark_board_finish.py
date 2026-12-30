#!/usr/bin/env python3
"""Measure board pose solving and filter updates from prepared corners.

``BoardTracker._finish_detection`` consumes the ArUco corner result and does
the per-board PnP, outlier check, covariance/confidence calculation and EKF
update on the tracking thread.  This harness renders one deterministic 1280x720
three-board scene, prepares its corners once off the timed path, and measures
``_finish_detection`` without opening a camera or touching user configuration.

Example:

    cd desktop
    python ../scripts/benchmark_board_finish.py
    python ../scripts/benchmark_board_finish.py --iterations 500 --repeats 7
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

import numpy as np  # noqa: E402

from openvrcardboard.boards import boards_from_config  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.markers import BoardTracker  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402

_WIDTH = 1280
_HEIGHT = 720


def _fixture():
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(
        _WIDTH,
        _HEIGHT,
        horizontal_fov_deg=60.0,
        dictionary=config.camera.dictionary,
        boards=boards,
    )
    scene.camera_position = np.asarray((0.0, 1.20, -2.00), dtype=np.float64)
    tracker = BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=boards,
        dictionary=config.camera.dictionary,
        detection_width=0,
        refine_pose=config.camera.marker_refine_pose,
        max_reprojection_error=config.camera.max_reprojection_error,
        hold_time_s=config.tracking.marker_hold_s,
        lost_timeout_s=config.tracking.marker_lost_s,
        reacquire_frames=config.tracking.marker_reacquire_frames,
        process_noise=config.tracking.marker_process_noise,
        angular_process_noise=config.tracking.marker_angular_noise,
        exposure_s=config.tracking.marker_exposure_s,
        min_markers_tracking=config.tracking.marker_min_markers,
        min_confidence=config.tracking.marker_min_confidence,
        lost_position_sigma_m=config.tracking.marker_lost_position_sigma_m,
        lost_orientation_sigma_deg=config.tracking.marker_lost_orientation_sigma_deg,
        reinitialize_gap_s=config.tracking.marker_reinitialize_gap_s,
    )
    frame = scene.render(0.0)
    prepared = tracker._prepare_detection(frame, timestamp=0.0)
    if prepared is None or prepared.failed:
        raise RuntimeError("synthetic board detection failed to prepare")
    return tracker, prepared


def _measure_us(fn, iterations: int, repeats: int, warmups: int = 10) -> float:
    for _ in range(min(warmups, iterations)):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return round(float(statistics.median(samples)), 3)


def run_benchmark(iterations: int = 400, repeats: int = 7) -> dict:
    tracker, prepared = _fixture()
    detections = tracker._finish_detection(prepared)
    finish_us = _measure_us(
        lambda: tracker._finish_detection(prepared),
        iterations,
        repeats,
    )
    return {
        "iterations": iterations,
        "repeats": repeats,
        "platform": sys.platform,
        "board_finish_3boards_720p_us": finish_us,
        "board_finish_3boards_720p_ms": round(finish_us / 1000.0, 4),
        "detected_boards": len(detections),
        "detected_marker_counts": sorted(
            int(item.marker_count) for item in detections.values()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=400)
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
