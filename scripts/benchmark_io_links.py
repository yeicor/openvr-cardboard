#!/usr/bin/env python3
"""Measure driver STATE and phone IMU packet hot-path throughput.

The 250 Hz driver link serialises a composed frame into a STATE datagram and
the phone IMU receiver validates/orders incoming 240 Hz samples. This harness
isolates those Python packet paths from sockets and real hardware with
deterministic synthetic frames and IMU packets so optimizations can be compared
on the same machine.

Example:

    cd desktop
    python ../scripts/benchmark_io_links.py
    python ../scripts/benchmark_io_links.py --iterations 5000 --repeats 9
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

from openvrcardboard.driver_link import build_state_packet  # noqa: E402
from openvrcardboard.fusion import ComposedFrame  # noqa: E402
from openvrcardboard.phone_link import PhoneImuReceiver  # noqa: E402
from openvrcardboard.protocol import (  # noqa: E402
    ControllerInput,
    DeviceFlags,
    DeviceId,
    DevicePose,
    pack_imu,
    pack_state,
    parse_packet,
    unpack_imu,
)
from openvrcardboard.types import Pose  # noqa: E402

PHONE_ADDRESS = ("192.168.1.20", 5555)


def _pose(position, rotation) -> Pose:
    return Pose(
        position=np.array(position, dtype=np.float64),
        rotation=np.array(rotation, dtype=np.float64),
        velocity=np.array([0.1, 0.2, 0.3], dtype=np.float64),
        angular_velocity=np.array([0.4, 0.5, 0.6], dtype=np.float64),
        timestamp=1.0,
        valid=True,
        source="markers",
    )


def _measure(fn, iterations: int, repeats: int) -> float:
    for _ in range(min(50, max(1, iterations // 10))):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return float(statistics.median(samples))


def _run_phone_packets(packets: list[bytes]) -> float:
    receiver = PhoneImuReceiver(port=0)
    try:
        started = time.perf_counter()
        for index, packet in enumerate(packets):
            receiver.handle_datagram(
                packet,
                PHONE_ADDRESS,
                now=10.0 + index * 0.004 + 0.01,
            )
        elapsed = time.perf_counter() - started
    finally:
        receiver.stop()
    return elapsed / len(packets) * 1e6


def run_benchmark(
    iterations: int = 3000, repeats: int = 7, packets: int = 1200
) -> dict[str, float | int]:
    frame = ComposedFrame(
        hmd=_pose((0.1, 1.2, -1.5), (0.9, 0.1, 0.2, 0.3)),
        left_controller=_pose((-0.2, 1.1, -1.2), (0.0, 0.0, 0.0, 1.0)),
        right_controller=_pose((0.2, 1.1, -1.2), (0.0, 0.0, 0.0, 1.0)),
        inputs={
            int(DeviceId.LEFT): ControllerInput(
                DeviceId.LEFT, trigger=0.5, grip=0.25
            ),
            int(DeviceId.RIGHT): ControllerInput(
                DeviceId.RIGHT, trigger=0.75, joystick_y=-0.5
            ),
        },
        sources={"hmd": "markers"},
    )
    devices = [
        DevicePose(
            device_id=int(DeviceId.HMD),
            position=(0.1, 1.2, -1.5),
            rotation=(0.9, 0.1, 0.2, 0.3),
            velocity=(0.1, 0.2, 0.3),
            angular_velocity=(0.4, 0.5, 0.6),
            flags=DeviceFlags.CONNECTED | DeviceFlags.POSE_VALID,
        ),
        DevicePose(device_id=int(DeviceId.LEFT), position=(-0.2, 1.1, -1.2)),
        DevicePose(device_id=int(DeviceId.RIGHT), position=(0.2, 1.1, -1.2)),
    ]
    inputs = list(frame.inputs.values())
    imu_packets = [
        pack_imu(
            1000 + index,
            10.0 + index * 0.004,
            (0.1, 0.2, 0.3, 0.9273618495495703),
            (0.01, -0.02, 0.03),
            (0.0, 0.1, 9.8),
            3,
            screen_rotation=1,
        )
        for index in range(packets)
    ]
    imu_packet = imu_packets[0]

    for _ in range(min(3, repeats)):
        _run_phone_packets(imu_packets)
    phone_samples = [_run_phone_packets(imu_packets) for _ in range(repeats)]

    results: dict[str, float | int] = {
        "iterations": iterations,
        "repeats": repeats,
        "packets": packets,
        "build_state_packet_us": round(
            _measure(
                lambda: build_state_packet(frame, 7, 12.5, 35.0),
                iterations,
                repeats,
            ),
            3,
        ),
        "composed_frame_copy_us": round(
            _measure(frame.copy, iterations, repeats), 3
        ),
        "pose_copy_us": round(
            _measure(frame.hmd.copy, iterations, repeats), 3  # type: ignore[union-attr]
        ),
        "pack_state_us": round(
            _measure(
                lambda: pack_state(7, 12.5, devices, inputs, 35.0),
                iterations,
                repeats,
            ),
            3,
        ),
        "parse_packet_imu_us": round(
            _measure(lambda: parse_packet(imu_packet), iterations, repeats), 3
        ),
        "unpack_imu_us": round(
            _measure(lambda: unpack_imu(imu_packet), iterations, repeats), 3
        ),
        "handle_datagram_us": round(float(statistics.median(phone_samples)), 3),
    }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--packets", type=int, default=1200)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1 or args.packets < 1:
        raise SystemExit("--iterations, --repeats and --packets must be positive")
    result = run_benchmark(args.iterations, args.repeats, args.packets)
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
