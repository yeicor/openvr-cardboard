#!/usr/bin/env python3
"""Measure hand/body landmark-to-pose and preview geometry throughput.

The geometry stage converts MediaPipe's 21 hand and 33 body image landmarks
into play-space poses on every tracked frame. This harness isolates that
Python/NumPy work from MediaPipe inference with deterministic synthetic
landmarks so optimizations can be compared on the same machine.

Example:

    cd desktop
    python ../scripts/benchmark_pose_tracking.py
    python ../scripts/benchmark_pose_tracking.py --iterations 20000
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

from openvrcardboard.calibration import CameraModel, camera_pose  # noqa: E402
from openvrcardboard.config import CameraConfig  # noqa: E402
from openvrcardboard.pose_geometry import (  # noqa: E402
    _body_depth,
    _yaw_from_direction,
    body_pose_from_landmarks,
    hand_inputs_from_landmarks,
    hand_model_points,
    hand_pose_from_landmarks,
)


def _hand_landmarks(pixels_width: float = 60.0) -> np.ndarray:
    points = np.zeros((21, 2), dtype=np.float64)
    wrist = np.array([640.0, 520.0])
    index_mcp = np.array([640.0 + pixels_width / 2, 420.0])
    pinky_mcp = np.array([640.0 - pixels_width / 2, 420.0])
    middle_mcp = np.array([640.0, 410.0])
    ring_mcp = np.array([620.0, 420.0])
    points[0] = wrist
    points[5] = index_mcp
    points[9] = middle_mcp
    points[13] = ring_mcp
    points[17] = pinky_mcp
    for base, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        points[tip] = points[base] + np.array([0.0, -170.0])
    points[4] = np.array([740.0, 470.0])
    points[1:4] = [
        points[4] + np.array([-12.0, 12.0]),
        points[4] + np.array([-6.0, 18.0]),
        points[4],
    ]
    return points


def _body_landmarks() -> np.ndarray:
    points = np.full((33, 2), 0.5, dtype=np.float64)
    points[11] = (740.0, 300.0)
    points[12] = (540.0, 300.0)
    points[23] = (710.0, 450.0)
    points[24] = (570.0, 450.0)
    points[25] = (710.0, 540.0)
    points[26] = (570.0, 540.0)
    points[27] = (700.0, 650.0)
    points[28] = (580.0, 650.0)
    points[29] = (700.0, 675.0)
    points[30] = (580.0, 675.0)
    points[31] = (730.0, 660.0)
    points[32] = (550.0, 660.0)
    points[15] = (760.0, 430.0)
    points[16] = (520.0, 430.0)
    points[0] = (640.0, 160.0)
    return points


def _measure(fn, iterations: int, repeats: int) -> float:
    for _ in range(min(20, max(1, iterations // 10))):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return float(statistics.median(samples))


def run_benchmark(
    iterations: int = 2000, repeats: int = 7
) -> dict[str, float | int]:
    model = CameraModel.estimate(1280, 720)
    position, rotation = camera_pose(CameraConfig())
    hand = _hand_landmarks()
    body = _body_landmarks()
    visibility = np.ones(33, dtype=np.float64)
    # Keep both eyes/ears in the visibly tracked range while occluding the
    # feet occasionally, mirroring the post-filter body tracker input.
    visibility[[29, 30, 31, 32]] = 0.5

    hand_result = hand_pose_from_landmarks(hand, model, position, rotation)
    body_result = body_pose_from_landmarks(
        body,
        model,
        position,
        rotation,
        visibility=visibility,
        min_visibility=0.45,
    )
    assert hand_result is not None and body_result is not None

    cases = {
        "hand_pose_us": lambda: hand_pose_from_landmarks(
            hand, model, position, rotation
        ),
        "hand_inputs_us": lambda: hand_inputs_from_landmarks(hand),
        "hand_model_points_us": lambda: hand_model_points(0.085, 0.3, 0.2, "right"),
        "body_depth_us": lambda: _body_depth(
            body,
            model,
            0.40,
            0.32,
            visibility=visibility,
            min_visibility=0.45,
        ),
        "body_pose_estimated_depth_us": lambda: body_pose_from_landmarks(
            body,
            model,
            position,
            rotation,
            visibility=visibility,
            min_visibility=0.45,
        ),
        "body_pose_given_depth_us": lambda: body_pose_from_landmarks(
            body,
            model,
            position,
            rotation,
            visibility=visibility,
            min_visibility=0.45,
            depth=1.7,
        ),
        "yaw_from_direction_us": lambda: _yaw_from_direction((1.0, 2.0, -3.0)),
    }
    results: dict[str, float | int] = {
        "iterations": iterations,
        "repeats": repeats,
    }
    for name, fn in cases.items():
        results[name] = round(_measure(fn, iterations, repeats), 3)

    # The per-frame geometry cost for one body plus two hands as used by
    # BodyTracker.process and HandTracker.process.
    def frame_geometry() -> None:
        hand_pose_from_landmarks(hand, model, position, rotation, side="left")
        hand_pose_from_landmarks(hand, model, position, rotation, side="right")
        depth = _body_depth(
            body,
            model,
            0.40,
            0.32,
            visibility=visibility,
            min_visibility=0.45,
        )
        assert depth is not None
        body_pose_from_landmarks(
            body,
            model,
            position,
            rotation,
            visibility=visibility,
            min_visibility=0.45,
            depth=depth,
        )

    results["frame_geometry_us"] = round(
        _measure(frame_geometry, max(1, iterations // 4), repeats), 3
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--iterations and --repeats must be positive")
    result = run_benchmark(args.iterations, args.repeats)
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
