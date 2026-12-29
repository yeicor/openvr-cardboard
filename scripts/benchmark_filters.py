#!/usr/bin/env python3
"""Measure temporal filter throughput on deterministic tracking inputs.

These filters sit on every hand/body landmark frame and on every composed
device pose.  The harness uses fixed synthetic landmark tables, 3-vectors and
quaternions with monotonically increasing timestamps so optimizations can be
compared on one machine without cameras, inference or hardware noise.

Example:

    cd desktop
    python ../scripts/benchmark_filters.py
    python ../scripts/benchmark_filters.py --iterations 400 --repeats 9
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

from openvrcardboard.filters import (  # noqa: E402
    AdaptiveQuaternionFilter,
    LandmarkSmoother,
    OneEuroFilter,
    OneEuroVec3,
)
from openvrcardboard.fusion import PoseSmoother  # noqa: E402
from openvrcardboard.mathutil import from_axis_angle  # noqa: E402
from openvrcardboard.types import Pose  # noqa: E402


def run_benchmark(
    iterations: int = 3000, repeats: int = 7
) -> dict[str, float | int]:
    rng = np.random.default_rng(20241229)
    hand_base = rng.uniform(100.0, 900.0, size=(21, 2))
    body_base = rng.uniform(100.0, 900.0, size=(33, 2))
    body_weights = np.linspace(0.1, 1.0, 33)
    vectors = rng.normal(size=(4096, 3)).astype(np.float64)
    rotations = np.array(
        [
            from_axis_angle((0.0, 1.0, 0.0), 0.2 * index / 4096)
            for index in range(4096)
        ],
        dtype=np.float64,
    )
    position = np.array([0.1, 1.2, -1.5], dtype=np.float64)
    poses = [
        Pose(
            position=position,
            rotation=rotations[index],
            velocity=np.array([0.1, 0.2, 0.3], dtype=np.float64),
            angular_velocity=np.array([0.02, 0.01, 0.03], dtype=np.float64),
            timestamp=index / 60.0,
        )
        for index in range(256)
    ]

    def scalar_window() -> None:
        filter_ = OneEuroFilter(6.0, 0.6, 1.5)
        for index in range(iterations):
            filter_.filter(
                100.0 + 0.5 * (index & 1) + 0.01 * index, index / 60.0
            )

    def vec3_window() -> None:
        filter_ = OneEuroVec3(1.5, 0.08)
        for index in range(iterations):
            filter_.filter(vectors[index & 4095], index / 60.0)

    def quaternion_window() -> None:
        filter_ = AdaptiveQuaternionFilter(3.0, 0.5)
        for index in range(iterations):
            filter_.filter(rotations[index & 4095], index / 60.0)

    def hand_window() -> None:
        smoother = LandmarkSmoother(21, 2, min_cutoff=6.0, beta=0.6)
        for index in range(iterations):
            points = hand_base + 0.01 * (index % 200)
            smoother.filter(points, index / 60.0)

    def body_window() -> None:
        smoother = LandmarkSmoother(33, 2, min_cutoff=6.0, beta=0.6)
        for index in range(iterations):
            points = body_base + 0.01 * (index % 200)
            smoother.filter(
                points,
                index / 60.0,
                weights=body_weights,
                min_weight=0.2,
            )

    def pose_smoother_window() -> None:
        smoother = PoseSmoother(1.5, 0.08, 3.0, 0.5)
        for index in range(iterations):
            sample = poses[index & 255]
            smoother.update(sample, index / 60.0)

    windows = (
        ("one_euro_filter_us", scalar_window),
        ("one_euro_vec3_us", vec3_window),
        ("adaptive_quaternion_filter_us", quaternion_window),
        ("landmark_smoother_hand_us", hand_window),
        ("landmark_smoother_body_us", body_window),
        ("pose_smoother_update_us", pose_smoother_window),
    )
    results: dict[str, float | int] = {
        "iterations": iterations,
        "repeats": repeats,
    }
    for key, window in windows:
        # Every timed block builds a fresh filter and runs the same deterministic
        # sequence, so seeding and filter state are identical across repeats.
        samples: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            window()
            samples.append((time.perf_counter() - started) / iterations * 1e6)
        results[key] = round(float(statistics.median(samples)), 3)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    results = run_benchmark(max(1, args.iterations), max(1, args.repeats))
    text = json.dumps(results, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
