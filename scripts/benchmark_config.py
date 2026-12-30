#!/usr/bin/env python3
"""Benchmark desktop configuration validation, serialization and loading.

The harness writes every fixture and temporary configuration inside a temporary
directory, so the real user configuration is never read or modified.

Example:

    cd desktop
    python ../scripts/benchmark_config.py
    python ../scripts/benchmark_config.py --iterations 50 --repeats 7
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard.config import (  # noqa: E402
    CONFIG_VERSION,
    AppConfig,
    load_config,
    save_config,
    validate_config,
)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _default_payload() -> dict:
    payload = dataclasses.asdict(AppConfig())
    payload["config_version"] = CONFIG_VERSION
    return payload


def _complex_payload() -> dict:
    payload = _default_payload()
    payload["camera"].update(
        {
            "source": "webcam",
            "index": 2,
            "width": 1920,
            "height": 1080,
            "fps": 60,
            "backend": "v4l2",
            "fourcc": "YUYV",
            "focus": 42.0,
            "exposure": 120.0,
            "gain": 8.0,
            "position": [0.1, 1.4, -1.8],
            "rotation": [0.0, 0.995, 0.0, 0.1],
            "dictionary": "DICT_4X4_50",
            "marker_detection_width": 1920,
            "calibration_file": "calibration.json",
            "phone_calibration_file": "phones.json",
        }
    )
    payload["tracking"].update(
        {
            "hands_enabled": True,
            "body_enabled": True,
            "hmd_source": "markers",
            "left_source": "markers",
            "right_source": "markers",
            "hmd_marker_id": 0,
            "left_marker_id": 5,
            "right_marker_id": 10,
            "tracker_roles": [
                "waist",
                "chest",
                "left_foot",
                "right_foot",
                "left_shoulder",
                "right_shoulder",
            ],
            "marker_offsets": {
                f"device_{index:02d}": [
                    index * 0.001,
                    -index * 0.002,
                    index * 0.003,
                ]
                for index in range(24)
            },
            "marker_rotation_offsets": {
                f"device_{index:02d}": [0.0, 1.0, 0.0, 0.0]
                for index in range(12)
            },
            "hand_offsets": {
                f"hand_{index:02d}": [index * 0.01, 0.0, -index * 0.01]
                for index in range(12)
            },
            "pose_offsets": {
                f"pose_{index:02d}": [0.0, index * 0.001, 0.0]
                for index in range(12)
            },
            "manual_hmd_position": [0.0, 1.6, 0.1],
            "controller_offset_left": [-0.2, 1.2, -0.3],
            "controller_offset_right": [0.2, 1.2, -0.3],
            "body_position_offset": [0.0, 0.05, 0.0],
        }
    )
    payload["tracking"]["boards"]["left"]["object_position"] = [
        0.01,
        -0.02,
        0.03,
    ]
    payload["tracking"]["boards"]["right"]["object_rotation"] = [
        0.0,
        1.0,
        0.0,
        0.0,
    ]
    payload["phone"].update(
        {
            "imu_port": 39101,
            "video_port": 8765,
            "camera_port": 8766,
            "discovery_port": 39103,
            "layout": "sbs",
            "capture_source": "screen",
            "capture_monitor": 2,
            "capture_region": [10, 20, 1920, 1080],
            "width": 1200,
            "height": 1080,
            "fps": 120,
            "codec": "hevc",
            "encoder": "nvenc",
            "jpeg_quality": 72,
            "stream_on_launch": True,
        }
    )
    payload["phone"]["lens"].update(
        {
            "lens_separation_mm": 64.0,
            "eye_screen_distance_mm": 46.0,
            "fov_deg": 88.0,
            "distortion_k1": -0.05,
            "overscan": 0.02,
        }
    )
    payload["gamepad"].update({"backend": "evdev", "deadzone": 0.15})
    payload["openxr"].update({"remote_port": 4242, "capture_port": 39102})
    payload["ui"].update({"preview_width": 1280, "preview_fps": 30})
    return payload


def _malformed_payload() -> dict:
    payload = _default_payload()
    payload["camera"].update(
        {
            "width": "wide",
            "position": [1.0, "bad", 3.0],
            "mirror_preview": "yes",
            "fourcc": 7,
            "focus": "not-a-number",
        }
    )
    payload["tracking"].update(
        {
            "tracker_roles": "waist",
            "marker_offsets": {
                "hmd": "not-a-vector",
                "left": [1, 2, 3],
                "broken": ["x", 2, 3],
            },
            "hands_enabled": 1,
            "manual_hmd_position": [0.0, 1.6],
            "marker_hold_s": "slow",
        }
    )
    payload["phone"].update(
        {
            "capture_region": "full",
            "fps": "fast",
            "lens": {"fov_deg": "wide"},
        }
    )
    payload["ui"] = "not-an-object"
    return payload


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


def run_benchmark(
    iterations: int = 50, repeats: int = 7
) -> dict[str, float | int | str]:
    with tempfile.TemporaryDirectory(prefix="openvrcardboard-config-bench-") as raw:
        root = Path(raw)
        default_path = root / "default.json"
        complex_path = root / "complex.json"
        malformed_path = root / "malformed.json"
        save_path = root / "saved.json"
        _write_json(default_path, _default_payload())
        _write_json(complex_path, _complex_payload())
        _write_json(malformed_path, _malformed_payload())

        config = AppConfig()
        validate_config(config)
        results: dict[str, float | int | str] = {
            "iterations": iterations,
            "repeats": repeats,
            "platform": sys.platform,
            "validate_config_us": _measure(
                lambda: validate_config(config), iterations, repeats
            ),
            "asdict_default_us": _measure(
                lambda: dataclasses.asdict(AppConfig()), iterations, repeats
            ),
            "save_config_us": _measure(
                lambda: save_config(config, save_path), iterations, repeats
            ),
            "load_config_default_us": _measure(
                lambda: load_config(default_path), iterations, repeats
            ),
            "load_config_complex_us": _measure(
                lambda: load_config(complex_path), iterations, repeats
            ),
            "load_config_malformed_us": _measure(
                lambda: load_config(malformed_path), iterations, repeats
            ),
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=50)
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
