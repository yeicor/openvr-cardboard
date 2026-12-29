#!/usr/bin/env python3
"""Measure the 250 Hz fusion composition and phone IMU pose hot paths.

The fusion worker runs a phone IMU update (nominally 240 Hz), a marker/phone
yaw alignment and a full pose composition on every 250 Hz tick.  This harness
uses a deterministic warmed-up synthetic board tracker and phone samples so the
same Python paths can be compared on one machine without sockets, cameras or
hardware timing noise.

Example:

    cd desktop
    python ../scripts/benchmark_fusion.py
    python ../scripts/benchmark_fusion.py --iterations 400 --repeats 7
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
from openvrcardboard.fusion import (  # noqa: E402
    PhonePoseEstimator,
    PoseComposer,
    _finite_quaternion_components,
    _quat_slerp_components,
)
from openvrcardboard.markers import BoardTracker  # noqa: E402
from openvrcardboard.pipeline import FusionWorker  # noqa: E402
from openvrcardboard.state import SharedState  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402
from openvrcardboard.types import PhoneSample  # noqa: E402


class _StubDriver:
    def update_frame(self, frame, now=None, prediction_ms=None) -> None:
        return None

    def stats(self, now=None):
        return type(
            "Stats",
            (),
            {
                "running": True,
                "connected": True,
                "send_packets": 100,
                "prediction_ms": 0.0,
            },
        )()


def _measure(fn, iterations: int, repeats: int) -> float:
    for _ in range(min(100, max(1, iterations // 10))):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return float(statistics.median(samples))


def _measure_stateful(fn, iterations: int, repeats: int) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return float(statistics.median(samples))


def _phone_sample(sequence: int, timestamp: float) -> PhoneSample:
    return PhoneSample(
        sequence=sequence,
        timestamp=timestamp,
        quaternion=np.array(
            [0.0, 0.0, 0.0, 1.0], dtype=np.float64
        ),
        gyroscope=np.array([0.01, -0.02, 0.1], dtype=np.float64),
        acceleration=np.array([0.0, 0.0, 9.8], dtype=np.float64),
        accuracy=3,
        received_at=timestamp,
    )


def _make_tracker_and_scene(config: AppConfig):
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(1280, 720, boards=boards)
    scene.camera_position = np.array([0.0, 1.2, -2.0], dtype=np.float64)
    frame = scene.render(0.0)
    tracker = BoardTracker(
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        boards=boards,
        dictionary=config.camera.dictionary,
        max_reprojection_error=config.camera.max_reprojection_error,
    )
    return boards, scene, frame, tracker


def _warm_fusion_worker(config: AppConfig, iterations: int):
    boards, scene, frame, tracker = _make_tracker_and_scene(config)
    state = SharedState()
    state.set_marker_tracker(tracker)
    state.set_tracking_timing(20.0, 60.0)
    estimator = PhonePoseEstimator()
    composer = PoseComposer(config.tracking, tracker_count=0, phone_estimator=estimator)
    worker = FusionWorker(
        state, config, composer, estimator, _StubDriver(), rate_hz=250
    )
    stamp = 1000.0
    sequence = 0
    for index in range(iterations):
        stamp = 1000.0 + index / 120.0
        detections = tracker.detect(frame, timestamp=stamp)
        state.set_markers(detections, timestamp=stamp)
        sequence += 1
        state.set_phone(_phone_sample(sequence, stamp))
        worker.step(stamp)
    return state, estimator, composer, worker, tracker, frame, stamp, sequence


def run_benchmark(
    iterations: int = 3000, repeats: int = 7
) -> dict[str, float | int]:
    config = AppConfig()
    # Warm up the tracker and fusion state into steady TRACKING with a live
    # phone sample (about one second of 120 Hz camera frames).
    (
        state,
        estimator,
        composer,
        worker,
        tracker,
        frame,
        stamp,
        sequence,
    ) = _warm_fusion_worker(config, 320)

    # Full 250 Hz worker tick with a fresh phone sample each tick.  Tracker
    # measurements are refreshed between timed blocks (outside the timer), just
    # like the real tracking thread publishing asynchronously.
    step_samples: list[float] = []
    phone = state.phone(copy=False)
    assert phone is not None
    step_count = max(1, iterations)
    tick_stamp = stamp
    for repeat in range(repeats):
        block_total = 0.0
        block_ticks = step_count
        for index in range(block_ticks):
            if index % 120 == 0:
                tick_stamp = max(tick_stamp, stamp) + 0.001
                detections = tracker.detect(frame, timestamp=tick_stamp)
                state.set_markers(detections, timestamp=tick_stamp)
            tick_stamp += 0.004
            sequence += 1
            phone.sequence = sequence
            phone.timestamp = tick_stamp
            phone.received_at = tick_stamp
            started = time.perf_counter()
            worker.step(tick_stamp)
            block_total += time.perf_counter() - started
        step_samples.append(block_total / block_ticks * 1e6)
    fusion_step_us = float(statistics.median(step_samples))

    # Microbenchmarks: use the warmed steady state where possible and fresh
    # isolated callables for pure helpers.
    markers = state._snapshot_for_composer(tick_stamp).markers
    marker_rotation = next(iter(markers.values())).rotation
    now = tick_stamp
    align_state = {"stamp": now}

    def align_call():
        align_state["stamp"] += 0.004
        return estimator.align_to_marker_orientation(
            marker_rotation, align_state["stamp"]
        )

    pose_state = {"stamp": now}

    def pose_call():
        pose_state["stamp"] += 0.004
        return estimator.pose(pose_state["stamp"])

    update_estimator = PhonePoseEstimator()
    update_sample = _phone_sample(1, now)
    update_estimator.update(update_sample, now)
    update_state = {"stamp": now, "sequence": 1}

    def update_call():
        update_state["stamp"] += 1.0 / 240.0
        update_state["sequence"] += 1
        update_sample.sequence = update_state["sequence"]
        update_sample.timestamp = update_state["stamp"]
        update_sample.received_at = update_state["stamp"]
        return update_estimator.update(update_sample, update_state["stamp"])

    snapshot_now = {"stamp": now}

    def snapshot_call():
        snapshot_now["stamp"] += 0.004
        return state._snapshot_for_composer(snapshot_now["stamp"])

    snapshot = state._snapshot_for_composer(now)
    composer_now = {"stamp": now}

    def composer_call():
        composer_now["stamp"] += 0.004
        return composer.update(snapshot, composer_now["stamp"])

    slerp_a = (0.0, 0.0, 0.0, 1.0)
    slerp_b = (0.0, 0.0001, 0.0, 0.999999995)

    results: dict[str, float | int] = {
        "iterations": iterations,
        "repeats": repeats,
        "fusion_step_us": round(fusion_step_us, 3),
        "phone_update_us": round(
            _measure_stateful(update_call, iterations, repeats), 3
        ),
        "phone_pose_us": round(_measure_stateful(pose_call, iterations, repeats), 3),
        "align_to_marker_us": round(
            _measure_stateful(align_call, iterations, repeats), 3
        ),
        "snapshot_for_composer_us": round(
            _measure_stateful(snapshot_call, iterations, repeats), 3
        ),
        "composer_update_us": round(
            _measure_stateful(composer_call, iterations, repeats), 3
        ),
        "finite_quaternion_components_us": round(
            _measure(
                lambda: _finite_quaternion_components(marker_rotation),
                iterations,
                repeats,
            ),
            3,
        ),
        "quat_slerp_components_us": round(
            _measure(
                lambda: _quat_slerp_components(slerp_a, slerp_b, 0.5),
                iterations,
                repeats,
            ),
            3,
        ),
    }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=3000)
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
