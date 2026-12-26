#!/usr/bin/env python3
"""End-to-end throughput proof for the phone-camera path.

This harness encodes a deterministic five-marker scene as an Annex-B H.264
clip, sends it over the real ``/camera`` WebSocket into
:class:`PhoneCameraReceiver`, and tracks the decoded frames through the real
:class:`TrackingWorker`. It exercises the WebSocket transport, the CUDA/NVDEC
decoder with its fused preprocessing kernel (or the ffmpeg fallback when no
CUDA extension/GPU is available), bounded ordered frame queue, marker
detection, filtering and the decoupled preview worker at sustained 240+ FPS,
including bursty delivery.

Examples:

    python scripts/benchmark_phone_camera.py
    python scripts/benchmark_phone_camera.py --width 1920 --height 1080 --fps 240
    python scripts/benchmark_phone_camera.py --width 1920 --height 1080 --fps 240 --require-cuda
    python scripts/benchmark_phone_camera.py --fps 240 --burst 4 --duration 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard.boards import boards_from_config  # noqa: E402
from openvrcardboard.camera import CameraStats  # noqa: E402
from openvrcardboard.config import AppConfig, PhoneConfig  # noqa: E402
from openvrcardboard.gpu import find_ffmpeg  # noqa: E402
from openvrcardboard.phone_camera import (  # noqa: E402
    PhoneCameraReceiver,
    pack_camera_frame,
)
from openvrcardboard.pipeline import TrackingWorker  # noqa: E402
from openvrcardboard.state import SharedState  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
WIDTH = DEFAULT_WIDTH
HEIGHT = DEFAULT_HEIGHT


def _nal_units(data: bytes):
    """Split an Annex-B stream into ``(nal_type, bytes)`` NAL units."""
    starts: list[tuple[int, int]] = []
    index = 0
    total = len(data)
    while index < total - 3:
        if data[index] == 0 and data[index + 1] == 0:
            if data[index + 2] == 1:
                starts.append((index, 3))
                index += 3
                continue
            if index < total - 4 and data[index + 2] == 0 and data[index + 3] == 1:
                starts.append((index, 4))
                index += 4
                continue
        index += 1
    units = []
    for position, (offset, prefix) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else total
        payload = data[offset + prefix : end]
        if payload:
            units.append((payload[0] & 0x1F, payload))
    return units


def _access_units(data: bytes) -> list[tuple[bytes, bool]]:
    """Group NAL units into access units using the H.264 AUD delimiter."""
    units = _nal_units(data)
    if not any(kind == 9 for kind, _ in units):
        raise RuntimeError("encoded clip has no access-unit delimiters")
    grouped: list[list[tuple[int, bytes]]] = []
    current: list[tuple[int, bytes]] = []
    for kind, payload in units:
        if kind == 9 and current:
            grouped.append(current)
            current = []
        current.append((kind, payload))
    if current:
        grouped.append(current)
    result = []
    for group in grouped:
        keyframe = any(kind == 5 for kind, _ in group)
        # Reconstruct Annex-B start codes so the receiver sees a normal stream.
        payload = b"".join(b"\x00\x00\x00\x01" + nal for _, nal in group)
        result.append((payload, keyframe))
    return result


def _encode_clip(
    ffmpeg: str,
    frames: int,
    directory: Path,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> Path:
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(
        width,
        height,
        dictionary=config.camera.dictionary,
        boards=boards,
    )
    output = directory / f"scene{width}x{height}.h264"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        "120",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-g",
        "30",
        "-bf",
        "0",
        "-crf",
        "20",
        "-x264-params",
        "aud=1",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "h264",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index in range(frames):
            process.stdin.write(scene.render(index / 120.0).tobytes())
    finally:
        process.stdin.close()
    code = process.wait()
    if code != 0 or not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg failed to encode the benchmark clip ({code})")
    return output


class _IdleBaseCamera:
    """Local fallback camera that never publishes its own frames."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(source="webcam")
        self.running = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def latest(self):
        return None

    def stats(self) -> CameraStats:
        return CameraStats(
            running=self.running,
            opened=False,
            fps=0.0,
            frame_ms=0.0,
            width=0,
            height=0,
            frames=0,
            source="webcam",
        )

    def report_marker_detection(self, detected: int, visible: int) -> None:
        return None


def run_benchmark(
    fps: float,
    duration: float,
    warmup: float,
    burst: int,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
    require_cuda: bool = False,
) -> dict:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise SystemExit("ffmpeg is required for the phone-camera benchmark")
    if width < 16 or height < 16 or width % 2 or height % 2:
        raise SystemExit("--width and --height must be even integers >= 16")
    config = AppConfig()
    config.tracking.markers_enabled = True
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    config.camera.mirror_preview = False
    config.ui.preview_fps = 30
    config.phone.camera_timeout_s = 1.0

    scene = SyntheticScene(
        width,
        height,
        dictionary=config.camera.dictionary,
        boards=boards_from_config(config.tracking),
    )
    with tempfile.TemporaryDirectory(prefix="ovrc-camera-bench-") as temp:
        clip_path = _encode_clip(
            ffmpeg, 120, Path(temp), width=width, height=height
        )
        clip_bytes = clip_path.stat().st_size
        access_units = _access_units(clip_path.read_bytes())
    if not access_units:
        raise SystemExit("benchmark clip has no access units")

    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0),
        host="127.0.0.1",
    )
    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        camera=_IdleBaseCamera(),
        phone_camera=receiver,
    )
    receiver.start()
    port = receiver.local_port
    worker.start()
    from websockets.sync.client import connect

    url = f"ws://127.0.0.1:{port}/camera"
    stop = threading.Event()
    sent = 0
    send_errors: list[object] = []
    try:
        with connect(
            url,
            open_timeout=5.0,
            close_timeout=2.0,
            max_size=8 << 20,
        ) as connection:
            welcome = json.loads(connection.recv(timeout=2.0))
            if welcome.get("type") != "camera_welcome":
                raise RuntimeError(f"unexpected camera greeting: {welcome}")
            connection.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": width,
                        "height": height,
                        "fps": int(round(fps)),
                        "codec": "h264",
                        "camera_id": "0",
                        "device": "Benchmark",
                    }
                )
            )

            def sender() -> None:
                nonlocal sent
                started = time.monotonic()
                deadline = started
                sent_here = 0
                try:
                    while not stop.is_set():
                        now = time.monotonic()
                        if now < deadline:
                            stop.wait(deadline - now)
                            continue
                        for _ in range(burst):
                            payload, keyframe = access_units[sent_here % len(access_units)]
                            connection.send(
                                pack_camera_frame(
                                    sent_here,
                                    sent_here / fps,
                                    width,
                                    height,
                                    payload,
                                    keyframe,
                                )
                            )
                            sent_here += 1
                        sent = sent_here
                        deadline = started + sent_here / fps
                        if deadline < time.monotonic():
                            deadline = time.monotonic()
                except Exception as exc:  # recorded and reported below
                    send_errors.append(exc)

            thread = threading.Thread(target=sender, name="bench-sender", daemon=True)
            thread.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not receiver.frame_if_active(1.0):
                time.sleep(0.02)
            time.sleep(warmup)
            status0 = receiver.status()
            processed0 = worker.frames_processed
            skipped0 = worker.frames_skipped
            sent0 = sent
            started = time.monotonic()
            time.sleep(duration)
            elapsed = time.monotonic() - started
            status = receiver.status()
            receiver_stats = receiver.stats()
            processed = worker.frames_processed - processed0
            skipped = worker.frames_skipped - skipped0
            sent_delta = sent - sent0
            marker = worker.markers.status() if worker.markers is not None else {}
            preview_stats = worker.preview_stats()
    finally:
        stop.set()
        worker.stop()
        receiver.stop()

    delivered = status["frames"] - status0["frames"]
    dropped = status["dropped"] - status0["dropped"]
    board_states = {
        str(board["name"]): board["state"]
        for board in marker.get("boards", [])
    }
    result = {
        "target_fps": fps,
        "burst": burst,
        "duration_s": round(elapsed, 3),
        "resolution": [width, height],
        "clip_frames": len(access_units),
        "clip_bytes": clip_bytes,
        "send_errors": len(send_errors),
        "sender_fps": round(sent_delta / max(0.001, elapsed), 2),
        "receiver_frames": int(delivered),
        "receiver_fps": round(delivered / max(0.001, elapsed), 2),
        "reported_receiver_fps": round(float(status["fps"]), 2),
        "decoder": str(status.get("decoder") or ""),
        "cuda": bool(status.get("cuda")),
        "cuda_required": bool(require_cuda),
        "decoder_frame_ms": round(float(receiver_stats.frame_ms), 3),
        "artifact_rates": list(status.get("artifact_rates") or []),
        "receiver_dropped": int(dropped),
        "worker_processed": int(processed),
        "worker_fps": round(processed / max(0.001, elapsed), 2),
        "worker_processed_fraction": round(processed / max(1, delivered), 4),
        "worker_skipped": int(skipped),
        "full_detect_mean_ms": marker.get("full_detect_mean_ms"),
        "full_detect_p95_ms": marker.get("full_detect_p95_ms"),
        "preview_ms": preview_stats,
        "board_states": board_states,
        "tracked_markers": state.status().marker_count,
        "receiver_error": status["error"],
    }
    checks = {
        "no_send_errors": len(send_errors) == 0,
        "receiver_alive": not status["error"] and delivered > 0,
        "worker_target_fps": processed / max(0.001, elapsed) >= 0.95 * fps,
        "worker_frame_utilization": processed / max(1, delivered) >= 0.95,
        "receiver_drop_rate": dropped <= max(2, int(0.01 * max(1, delivered))),
        "all_boards_tracking": (
            len(board_states) == 3
            and set(board_states.values()) == {"TRACKING"}
        ),
        "preview_updates": preview_stats["count"] > 0,
    }
    if require_cuda:
        checks["cuda_decoder"] = bool(status.get("cuda"))
    result["checks"] = checks
    result["passed"] = all(checks.values())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fps", type=float, default=240.0)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--warmup", type=float, default=0.75)
    parser.add_argument("--burst", type=int, default=1)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="fail unless the real CUDA/NVDEC decoder produced the frames",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="always exit 0 even when a performance gate fails",
    )
    args = parser.parse_args(argv)
    if args.duration <= 0.0 or args.warmup < 0.0:
        raise SystemExit("--duration must be positive and --warmup non-negative")
    if args.fps <= 0.0 or args.burst < 1:
        raise SystemExit("--fps must be positive and --burst must be >= 1")
    if args.width < 16 or args.height < 16:
        raise SystemExit("--width and --height must be >= 16")
    result = run_benchmark(
        args.fps,
        args.duration,
        args.warmup,
        args.burst,
        width=args.width,
        height=args.height,
        require_cuda=args.require_cuda,
    )
    print(
        f"{args.width}x{args.height} @ {result['target_fps']:.0f} FPS "
        f"burst={result['burst']} decoder={result['decoder']} "
        f"cuda={result['cuda']} frame={result['decoder_frame_ms']:.2f} ms: "
        f"receiver {result['receiver_fps']:.1f} fps, "
        f"worker {result['worker_fps']:.1f} fps, "
        f"skipped {result['worker_skipped']}, "
        f"dropped {result['receiver_dropped']}, "
        f"boards {result['board_states']}, "
        f"preview p95 {result['preview_ms']['p95_ms']:.2f} ms -> "
        f"{'PASS' if result['passed'] else 'FAIL'}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"] and not args.no_strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
