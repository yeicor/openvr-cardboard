#!/usr/bin/env python3
"""Measure chessboard detection, solving and calibration preview packaging.

The live calibration wizard detects a chessboard as fast as possible while
saving precise corners for captured views.  This harness builds a deterministic
synthetic chessboard and corner set so detection speed, clean multi-view solve
time and annotated-frame packaging can be compared on the same machine without
a camera or touching any user configuration.

Example:

    cd desktop
    python ../scripts/benchmark_calibration.py
    python ../scripts/benchmark_calibration.py --iterations 3 --repeats 3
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

from openvrcardboard.calibration import (  # noqa: E402
    _distortion_coefficients,
    _undistort_normalized,
    calibrate_camera_views,
    checkerboard_object_points,
    detect_chessboard,
)
from openvrcardboard.ui import calibration_dialog  # noqa: E402

_COLS = 9
_ROWS = 6
_SQUARE_MM = 25.0
_UNDISTORT_COEFFICIENTS = _distortion_coefficients(
    [-0.18, 0.04, 0.001, -0.002, 0.01]
)
_UNDISTORT_POINTS = tuple(
    ((column - 3.5) / 5.0, (row - 3.5) / 5.0)
    for row in range(8)
    for column in range(8)
)


def _chessboard_frame() -> np.ndarray:
    """Render a tilted 9x6-inner-corner chessboard on a 1280x720 canvas."""
    cols, rows = _COLS, _ROWS
    square_px = 80
    width = (cols + 2) * square_px
    height = (rows + 2) * square_px
    board = np.full((height, width), 255, dtype=np.uint8)
    for row in range(rows + 1):
        for column in range(cols + 1):
            if (row + column) % 2:
                y0 = (row + 1) * square_px
                x0 = (column + 1) * square_px
                board[y0 : y0 + square_px, x0 : x0 + square_px] = 0
    source = np.float32(
        [[0, 0], [width, 0], [width, height], [0, height]]
    )
    destination = np.float32(
        [[300, 140], [980, 180], [940, 580], [340, 600]]
    )
    homography = cv2.getPerspectiveTransform(source, destination)
    warped = cv2.warpPerspective(board, homography, (1280, 720), borderValue=120)
    mask = cv2.warpPerspective(
        np.full_like(board, 255), homography, (1280, 720)
    )
    frame = np.full((720, 1280), 120, dtype=np.uint8)
    frame[mask > 0] = warped[mask > 0]
    return frame


def _clean_views() -> list[np.ndarray]:
    cols, rows, square = 5, 4, 30.0
    truth = np.array(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
    )
    points = checkerboard_object_points(cols, rows, square).astype(np.float64)
    poses = (
        (np.zeros(3), np.array([0.0, 0.0, 600.0])),
        (np.array([0.5, 0.0, 0.0]), np.array([-40.0, 10.0, 650.0])),
        (np.array([0.0, 0.6, 0.0]), np.array([30.0, -20.0, 700.0])),
        (np.array([0.4, 0.5, 0.0]), np.array([0.0, 30.0, 750.0])),
        (np.array([-0.5, 0.3, 0.0]), np.array([20.0, 0.0, 680.0])),
        (np.array([0.2, -0.6, 0.0]), np.array([-20.0, -30.0, 620.0])),
        (np.array([0.3, 0.3, 0.0]), np.array([10.0, 20.0, 720.0])),
    )
    views: list[np.ndarray] = []
    for rotation, translation in poses:
        projected, _ = cv2.projectPoints(
            points, rotation, translation, truth, np.zeros(5)
        )
        views.append(projected.astype(np.float32))
    return views


def _measure_us(fn, iterations: int, repeats: int, warmups: int = 1) -> float:
    for _ in range(min(warmups, iterations)):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return round(float(statistics.median(samples)), 3)


def run_benchmark(iterations: int = 3, repeats: int = 3) -> dict:
    board = _chessboard_frame()
    views = _clean_views()
    preview_frame = np.full((1080, 1920, 3), 96, dtype=np.uint8)
    original_detector = calibration_dialog.detect_chessboard
    calibration_dialog.detect_chessboard = lambda gray, cols, rows: None
    try:
        preview_us = _measure_us(
            lambda: calibration_dialog._detect_frame(
                preview_frame, _COLS, _ROWS, False
            ),
            max(10, iterations * 10),
            max(3, repeats),
            warmups=3,
        )
    finally:
        calibration_dialog.detect_chessboard = original_detector

    def undistort_all() -> float:
        total = 0.0
        for x, y in _UNDISTORT_POINTS:
            total += _undistort_normalized(
                x, y, _UNDISTORT_COEFFICIENTS
            )[0]
        return total

    return {
        "iterations": iterations,
        "repeats": repeats,
        "platform": sys.platform,
        "detect_chessboard_1280x720_ms": round(
            _measure_us(
                lambda: detect_chessboard(board, _COLS, _ROWS),
                iterations,
                repeats,
                warmups=1,
            )
            / 1000.0,
            3,
        ),
        "detect_chessboard_accurate_1280x720_ms": round(
            _measure_us(
                lambda: detect_chessboard(board, _COLS, _ROWS, accurate=True),
                iterations,
                repeats,
                warmups=1,
            )
            / 1000.0,
            3,
        ),
        "calibrate_clean_views_ms": round(
            _measure_us(
                lambda: calibrate_camera_views(
                    views, (640, 480), 5, 4, 30.0
                ),
                max(2, iterations),
                max(3, repeats),
                warmups=1,
            )
            / 1000.0,
            3,
        ),
        "undistort_normalized_us": round(
            _measure_us(
                undistort_all,
                max(10, iterations * 10),
                max(3, repeats),
                warmups=2,
            )
            / len(_UNDISTORT_POINTS),
            4,
        ),
        "detect_frame_no_board_1080p_ms": round(preview_us / 1000.0, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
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
