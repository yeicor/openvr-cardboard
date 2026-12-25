#!/usr/bin/env python3
"""Compare the CUDA ArUco marker pipeline with an independent OpenCV CPU baseline.

The GPU path includes NVDEC decode, GPU marker processing and host marker
postprocessing.  The CPU baseline independently decodes its own copy of the same
clip, converts to gray, preprocesses/refines and runs OpenCV detection, so both
sides cover the complete frame pipeline.  The harness reports marker ID
agreement, ground-truth false positives/misses and corner error.

Inputs can be the synthetic scene (default, with a physically motivated
camera model), a recorded video file (raw H.264/HEVC Annex-B or any format
OpenCV can decode), a directory of images or a webcam.  Non-H.264/HEVC inputs
are encoded to H.264 once by ffmpeg so they can run through the real NVDEC/CUDA
decoder path.

Full-resolution detection uses adaptive marker windows derived from the marker
size and horizontal FOV and skips the full-resolution gray D2H copy when the
marker header is valid (``--copy-gray`` forces copying).  Optional CUDA-event
stage profiling is enabled with ``--profile-gpu``.

The default ``--camera-profile realistic`` renders each synthetic frame through
motion-blur exposure integration, rolling shutter, lens blur, vignetting, a
Bayer sensor, photon shot/read/row noise, PRNU, auto-exposure drift, flicker and
H.264 compression.  ``--camera-profile ideal`` keeps the deterministic ideal
pinhole renderer.

Examples:

    python scripts/benchmark_gpu_markers.py --frames 60
    python scripts/benchmark_gpu_markers.py --width 1920 --height 1080 \\
        --fps 240 --frames 30
    python scripts/benchmark_gpu_markers.py --camera-profile ideal --frames 30
    python scripts/benchmark_gpu_markers.py --video recording.mp4 --frames 120
    python scripts/benchmark_gpu_markers.py --video clip.hevc --width 7680 \\
        --height 4320 --frames 3
    python scripts/benchmark_gpu_markers.py --images frames/ --frames 90 \\
        --det-width 640 --det-height 360
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from benchmark_phone_camera import _access_units  # noqa: E402

from openvrcardboard.aruco import get_dictionary  # noqa: E402
from openvrcardboard.boards import boards_from_config  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.gpu import find_ffmpeg  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402
from openvrcardboard.synthetic_camera import (  # noqa: E402
    CameraPhysics,
    SyntheticCamera,
    marker_ground_truth,
)


def _hevc_access_units(data: bytes) -> list[tuple[bytes, bool]]:
    """Group Annex-B HEVC NAL units into access units using AUD markers."""
    starts: list[tuple[int, int]] = []
    index = 0
    total = len(data)
    while index < total - 3:
        if data[index] == 0 and data[index + 1] == 0:
            if data[index + 2] == 1:
                starts.append((index, 3))
                index += 3
                continue
            if (
                index < total - 4
                and data[index + 2] == 0
                and data[index + 3] == 1
            ):
                starts.append((index, 4))
                index += 4
                continue
        index += 1
    units: list[tuple[int, bytes]] = []
    for position, (offset, prefix) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else total
        payload = data[offset + prefix : end]
        if payload:
            units.append((((payload[0] >> 1) & 0x3F), payload))
    if not any(kind == 35 for kind, _ in units):
        raise RuntimeError("encoded HEVC clip has no access-unit delimiters")
    grouped: list[list[tuple[int, bytes]]] = []
    current: list[tuple[int, bytes]] = []
    for kind, payload in units:
        if kind == 35 and current:
            grouped.append(current)
            current = []
        current.append((kind, payload))
    if current:
        grouped.append(current)
    result = []
    for group in grouped:
        keyframe = any(16 <= kind <= 23 for kind, _ in group)
        payload = b"".join(
            b"\x00\x00\x00\x01" + nal for _, nal in group
        )
        result.append((payload, keyframe))
    return result


MARKER_MAGIC = 0x4D4B5254
MARKER_HEADER = struct.Struct("<Iiiiiif9i")
MARKER_ENTRY = np.dtype(
    [("id", "<i4"), ("corners", "<f4", (8,)), ("refine_win", "<i4")]
)
MARKER_HEADER_BYTES = MARKER_HEADER.size
MARKER_ENTRY_BYTES = MARKER_ENTRY.itemsize
MARKER_MAX_RESULTS = 1024


def _import_cuda():
    try:
        import openvrcardboard._cuda as cuda_module
    except Exception as exc:  # pragma: no cover - depends on the host GPU
        raise SystemExit(f"the CUDA decoder extension is not available: {exc}")
    if not hasattr(cuda_module, "CudaDecoder"):
        raise SystemExit("openvrcardboard._cuda has no CudaDecoder")
    return cuda_module


def _parse_marker_region(buffer, offset):
    raw = memoryview(buffer)
    if raw.ndim != 1 or raw.format != "B":
        raw = raw.cast("B")
    if offset < 0 or offset + MARKER_HEADER_BYTES > len(raw):
        return None
    try:
        (
            magic,
            status,
            overflow,
            count,
            analysis_width,
            analysis_height,
            scale,
            *_reserved,
        ) = MARKER_HEADER.unpack_from(raw, offset)
    except struct.error:
        return None
    if magic != MARKER_MAGIC or not math.isfinite(scale) or scale <= 0.0:
        return None
    count = max(0, min(int(count), MARKER_MAX_RESULTS))
    entry_start = offset + MARKER_HEADER_BYTES
    available = max(0, (len(raw) - entry_start) // MARKER_ENTRY_BYTES)
    count = min(count, available)
    if count:
        records = np.frombuffer(
            raw,
            dtype=MARKER_ENTRY,
            count=count,
            offset=entry_start,
        )
        ids = np.asarray(records["id"], dtype=np.int32).copy()
        corners = (
            np.asarray(records["corners"], dtype=np.float32)
            .reshape(count, 4, 2)
            .astype(np.float64)
        )
    else:
        ids = np.empty((0,), dtype=np.int32)
        corners = np.empty((0, 4, 2), dtype=np.float64)
    return {
        "ids": ids,
        "corners": corners,
        "scale": float(scale),
        "width": int(analysis_width),
        "height": int(analysis_height),
        "status": int(status),
        "overflow": int(overflow),
    }


def _encode_frames(
    ffmpeg,
    frames,
    output: Path,
    width: int,
    height: int,
    fps: float = 120.0,
    crf: float = 20.0,
) -> None:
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
        f"{max(1.0, float(fps)):g}",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-g",
        str(max(1, int(round(float(fps))))),
        "-bf",
        "0",
        "-crf",
        f"{float(crf):g}",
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
        for frame in frames:
            array = np.asarray(frame)
            if array.ndim == 2:
                array = np.repeat(array[:, :, None], 3, axis=2)
            if array.shape[0] != height or array.shape[1] != width:
                raise SystemExit(
                    f"frame shape {array.shape[:2]} does not match "
                    f"{width}x{height}"
                )
            process.stdin.write(np.ascontiguousarray(array, dtype=np.uint8).tobytes())
    finally:
        process.stdin.close()
    code = process.wait()
    if code != 0 or not output.exists() or output.stat().st_size == 0:
        raise SystemExit(f"ffmpeg failed to encode the benchmark clip ({code})")


def _load_source(args):
    """Load or render a clip and return a source description dictionary."""
    if args.video is not None and args.video.suffix.lower() in {
        ".h264",
        ".264",
        ".hevc",
        ".h265",
    }:
        if args.width is None or args.height is None:
            raise SystemExit(
                "--width and --height are required for raw video input"
            )
        codec = (
            "hevc"
            if args.video.suffix.lower() in {".hevc", ".h265"}
            else "h264"
        )
        raw = args.video.read_bytes()
        access_units = (
            _hevc_access_units(raw) if codec == "hevc" else _access_units(raw)
        )
        if not access_units:
            raise SystemExit("raw video input has no access units")
        if int(args.frames) > 0:
            access_units = access_units[: int(args.frames)]
        clip_bytes = b"".join(payload for payload, _key in access_units)
        return {
            "width": int(args.width),
            "height": int(args.height),
            "access_units": access_units,
            "clip_bytes": clip_bytes,
            "description": f"{codec}:{args.video}",
            "source_kind": codec,
            "codec": codec,
            "truth": None,
            "camera_physics": None,
            "encoder": None,
        }

    cv2 = __import__("cv2")
    frames = None
    truth = None
    camera_physics = None
    description = ""
    if args.images is not None:
        frames = []
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        paths = sorted(
            path
            for path in args.images.iterdir()
            if path.suffix.lower() in extensions
        )
        if args.frames > 0:
            paths = paths[: args.frames]
        if not paths:
            raise SystemExit(f"no image frames found in {args.images}")
        for path in paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                buffer = np.fromfile(str(path), dtype=np.uint8)
                frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is None:
                raise SystemExit(f"could not read image {path}")
            frames.append(frame)
        height, width = frames[0].shape[:2]
        description = f"images:{args.images} ({len(frames)} frames)"
    elif args.video is not None:
        frames = []
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise SystemExit(f"could not open video {args.video}")
        try:
            while args.frames <= 0 or len(frames) < args.frames:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()
        if not frames:
            raise SystemExit(f"video {args.video} produced no frames")
        height, width = frames[0].shape[:2]
        description = f"video:{args.video} ({len(frames)} frames)"
    elif args.webcam is not None:
        frames = []
        capture = cv2.VideoCapture(int(args.webcam))
        if not capture.isOpened():
            raise SystemExit(f"could not open webcam {args.webcam}")
        try:
            if args.width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
            if args.height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))
            # Let exposure and white balance settle before recording frames.
            for _ in range(5):
                capture.read()
            target = args.frames if args.frames > 0 else 60
            while len(frames) < target:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()
        if not frames:
            raise SystemExit(f"webcam {args.webcam} produced no frames")
        height, width = frames[0].shape[:2]
        description = f"webcam:{args.webcam} ({len(frames)} frames)"
    else:
        width = int(args.width or 1280)
        height = int(args.height or 720)
        if width < 16 or height < 16 or width % 2 or height % 2:
            raise SystemExit("synthetic width/height must be even integers >= 16")
        config = AppConfig()
        scene = SyntheticScene(
            width,
            height,
            dictionary=config.camera.dictionary,
            boards=boards_from_config(config.tracking),
        )
        count = args.frames if args.frames > 0 else 60
        fps = max(1.0, float(args.fps))
        profile = str(getattr(args, "camera_profile", "realistic") or "realistic")
        if profile not in {"realistic", "ideal"}:
            raise SystemExit("--camera-profile must be 'realistic' or 'ideal'")
        camera = None
        if profile == "realistic":
            physics_kwargs = {"fps": fps}
            if getattr(args, "exposure_ms", None) is not None:
                physics_kwargs["exposure_s"] = float(args.exposure_ms) / 1000.0
            if getattr(args, "shutter_samples", None) is not None:
                physics_kwargs["shutter_samples"] = int(args.shutter_samples)
            if getattr(args, "rolling_shutter_fraction", None) is not None:
                physics_kwargs["rolling_shutter_fraction"] = float(
                    args.rolling_shutter_fraction
                )
            if getattr(args, "lens_blur", None) is not None:
                physics_kwargs["lens_blur_sigma_1080p_px"] = float(
                    args.lens_blur
                )
            if getattr(args, "vignette", None) is not None:
                physics_kwargs["vignette_strength"] = float(args.vignette)
            if getattr(args, "full_well", None) is not None:
                physics_kwargs["full_well_electrons"] = float(args.full_well)
            if getattr(args, "read_noise", None) is not None:
                physics_kwargs["read_noise_electrons"] = float(args.read_noise)
            if getattr(args, "prnu", None) is not None:
                physics_kwargs["prnu_rms"] = float(args.prnu)
            if getattr(args, "flicker_fraction", None) is not None:
                physics_kwargs["flicker_fraction"] = float(
                    args.flicker_fraction
                )
            if getattr(args, "noise_seed", None) is not None:
                physics_kwargs["noise_seed"] = int(args.noise_seed)
            physics = CameraPhysics(**physics_kwargs)
            camera = SyntheticCamera(scene, physics)
            camera_physics = physics.to_dict(width=width)
            camera_physics["lens_blur_sigma_px"] = camera_physics[
                "effective_lens_blur_sigma_px_at_current_width"
            ]
            camera_physics["width"] = width
            camera_physics["height"] = height
        truth = []

        def frame_iterator():
            for index in range(count):
                elapsed = index / fps
                frame = (
                    camera.render(elapsed)
                    if camera is not None
                    else scene.render(elapsed)
                )
                truth.append(marker_ground_truth(scene, elapsed))
                yield frame

        frames = frame_iterator()
        description = (
            f"synthetic-{profile} ({count} frames, "
            f"{width}x{height}@{fps:g}fps)"
        )

    if width % 2 or height % 2:
        raise SystemExit(f"video dimensions must be even, got {width}x{height}")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise SystemExit("ffmpeg is required to encode the benchmark clip")
    crf = float(getattr(args, "crf", 20.0))
    fps = max(1.0, float(args.fps))
    with tempfile.TemporaryDirectory(prefix="ovrc-marker-bench-") as temp:
        clip = Path(temp) / "frames.h264"
        _encode_frames(
            ffmpeg,
            frames,
            clip,
            width,
            height,
            fps=fps,
            crf=crf,
        )
        clip_size = clip.stat().st_size
        clip_data = clip.read_bytes()
        access_units = _access_units(clip_data)
    if not access_units:
        raise SystemExit("encoded benchmark clip has no access units")
    return {
        "width": width,
        "height": height,
        "access_units": access_units,
        "clip_bytes": clip_data,
        "description": description,
        "source_kind": (
            "synthetic"
            if camera_physics is not None or truth is not None
            else "encoded"
        ),
        "truth": truth,
        "camera_physics": camera_physics,
        "codec": "h264",
        "encoder": {
            "codec": "libx264",
            "preset": "ultrafast",
            "crf": crf,
            "fps": fps,
            "clip_bytes": clip_size,
        },
    }


def _make_cpu_detector(cv2, dictionary_name: str, cpu_threads: int = 0):
    dictionary = get_dictionary(cv2, dictionary_name)
    parameters = cv2.aruco.DetectorParameters()
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 23
    parameters.adaptiveThreshWinSizeStep = 20
    parameters.minMarkerPerimeterRate = 0.012
    parameters.maxMarkerPerimeterRate = 4.0
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 5
    parameters.cornerRefinementMaxIterations = 50
    parameters.cornerRefinementMinAccuracy = 0.01
    parameters.polygonalApproxAccuracyRate = 0.04
    parameters.minOtsuStdDev = 3.0
    parameters.perspectiveRemovePixelPerCell = 4
    parameters.perspectiveRemoveIgnoredMarginPerCell = 0.13
    if int(cpu_threads) > 0:
        threads = int(cpu_threads)
    else:
        threads = max(1, os.cpu_count() or 1)
    try:
        cv2.setNumThreads(threads)
    except Exception:
        pass
    return cv2.aruco.ArucoDetector(dictionary, parameters), threads


def _refine_full_res_corners(cv2, gray, corners):
    if not corners:
        return corners
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        20,
        0.05,
    )
    try:
        flat = np.concatenate(corners, axis=0).astype(np.float32)
        refined = cv2.cornerSubPix(
            gray,
            flat.reshape(-1, 1, 2),
            (3, 3),
            (-1, -1),
            criteria,
        ).reshape(-1, 4, 2)
        candidate = [row.astype(np.float64) for row in refined]
        if all(np.isfinite(row).all() for row in candidate):
            return candidate
    except Exception:
        pass
    return corners


def _detect_cpu(cv2, detector, gray, det_width, empty_count, timings=None):
    """Run the OpenCV CPU baseline and optionally record stage timings.

    ``timings`` is updated with ``preprocess``, ``detect``, ``refine`` and
    ``postprocess`` milliseconds.  ``detect`` includes OpenCV's adaptive
    threshold, candidate extraction, identification and (when detection runs
    at full resolution) its internal sub-pixel corner refinement.
    """
    height, width = gray.shape[:2]
    scale = 1.0
    detection_image = gray
    preprocess_ms = 0.0
    detect_ms = 0.0
    refine_ms = 0.0
    postprocess_ms = 0.0
    started = time.perf_counter()
    if det_width and det_width > 0 and width > det_width:
        scale = det_width / float(width)
        target_height = max(1, int(round(height * scale)))
        integer_ratio = width % int(det_width) == 0
        detection_image = cv2.resize(
            gray,
            (int(det_width), target_height),
            interpolation=(
                cv2.INTER_AREA if integer_ratio else cv2.INTER_LINEAR
            ),
        )
    preprocess_ms += (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    corners, ids, _ = detector.detectMarkers(detection_image)
    detect_ms += (time.perf_counter() - started) * 1000.0
    if ids is None or len(ids) == 0:
        if scale < 1.0 and empty_count % 3 == 2:
            started = time.perf_counter()
            corners, ids, _ = detector.detectMarkers(gray)
            detect_ms += (time.perf_counter() - started) * 1000.0
            scale = 1.0
        if ids is None or len(ids) == 0:
            if timings is not None:
                timings["preprocess"] = timings.get("preprocess", 0.0) + preprocess_ms
                timings["detect"] = timings.get("detect", 0.0) + detect_ms
                timings["refine"] = timings.get("refine", 0.0) + refine_ms
                timings["postprocess"] = timings.get("postprocess", 0.0) + postprocess_ms
            return {}, True
    started = time.perf_counter()
    kept_corners = []
    kept_ids = []
    for corner, marker_id in zip(corners, np.asarray(ids).reshape(-1)):
        points = np.asarray(corner, dtype=np.float64).reshape(4, 2)
        if scale != 1.0:
            points = points / scale
        kept_corners.append(points)
        kept_ids.append(int(marker_id))
    postprocess_ms += (time.perf_counter() - started) * 1000.0
    if scale < 1.0:
        started = time.perf_counter()
        kept_corners = _refine_full_res_corners(
            cv2, gray, kept_corners
        )
        refine_ms += (time.perf_counter() - started) * 1000.0
    if timings is not None:
        timings["preprocess"] = timings.get("preprocess", 0.0) + preprocess_ms
        timings["detect"] = timings.get("detect", 0.0) + detect_ms
        timings["refine"] = timings.get("refine", 0.0) + refine_ms
        timings["postprocess"] = timings.get("postprocess", 0.0) + postprocess_ms
    return (
        {marker_id: points for marker_id, points in zip(kept_ids, kept_corners)},
        False,
    )


def _postprocess_gpu(cv2, gray, result, timings=None):
    if result is None:
        return {}, True
    ids = result["ids"]
    corners = result["corners"]
    scale = result["scale"]
    if ids.size == 0:
        return {}, True
    refine_ms = 0.0
    postprocess_ms = 0.0
    started = time.perf_counter()
    kept_corners = []
    kept_ids = []
    for corner, marker_id in zip(corners, ids):
        points = np.asarray(corner, dtype=np.float64).reshape(4, 2)
        if scale != 1.0:
            points = points / scale
        kept_corners.append(points)
        kept_ids.append(int(marker_id))
    postprocess_ms += (time.perf_counter() - started) * 1000.0
    if scale < 1.0:
        started = time.perf_counter()
        kept_corners = _refine_full_res_corners(cv2, gray, kept_corners)
        refine_ms += (time.perf_counter() - started) * 1000.0
    if timings is not None:
        timings["refine"] = timings.get("refine", 0.0) + refine_ms
        timings["postprocess"] = timings.get("postprocess", 0.0) + postprocess_ms
    return (
        {marker_id: points for marker_id, points in zip(kept_ids, kept_corners)},
        False,
    )


def _open_cpu_capture(cv2, clip_bytes, codec, directory):
    """Open an independent CPU decode stream for the benchmark clip."""
    suffix = ".hevc" if codec == "hevc" else ".h264"
    path = Path(directory) / f"cpu_clip{suffix}"
    path.write_bytes(clip_bytes)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"could not open CPU reference clip {path}")
    return capture


def _percentiles(values):
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": round(float(array.mean()), 3),
        "p50_ms": round(float(np.percentile(array, 50)), 3),
        "p95_ms": round(float(np.percentile(array, 95)), 3),
        "min_ms": round(float(array.min()), 3),
        "max_ms": round(float(array.max()), 3),
    }


def _corner_stats(values):
    if not values:
        return {
            "mean_px": 0.0,
            "p50_px": 0.0,
            "p95_px": 0.0,
            "max_px": 0.0,
            "samples": 0,
        }
    return {
        "mean_px": round(float(np.mean(values)), 5),
        "p50_px": round(float(np.percentile(values, 50)), 5),
        "p95_px": round(float(np.percentile(values, 95)), 5),
        "max_px": round(float(max(values)), 5),
        "samples": len(values),
    }


def run_benchmark(args) -> dict:
    cv2 = __import__("cv2")
    cuda_module = _import_cuda()
    source = _load_source(args)
    width = int(source["width"])
    height = int(source["height"])
    access_units = source["access_units"]
    description = source["description"]
    source_kind = source["source_kind"]
    truth_by_index = source["truth"]
    config = AppConfig()
    dictionary_name = args.dictionary or config.camera.dictionary
    detector, cpu_threads = _make_cpu_detector(
        cv2, dictionary_name, getattr(args, "cpu_threads", 0)
    )

    det_width = max(0, int(args.det_width))
    det_height = max(0, int(args.det_height))
    if (det_width == 0) != (det_height == 0):
        raise SystemExit("--det-width and --det-height must be given together")
    if det_width and det_width >= width:
        det_width = 0
        det_height = 0
    codec_name = str(source.get("codec") or "h264")
    clip_bytes = source.get("clip_bytes")
    if not clip_bytes:
        raise SystemExit("benchmark source did not retain encoded clip bytes")
    marker_size = float(getattr(args, "marker_size", 0.08) or 0.08)
    horizontal_fov = float(getattr(args, "horizontal_fov", 60.0) or 60.0)
    decoder_kwargs = {
        "marker_size": marker_size,
        "horizontal_fov_deg": horizontal_fov,
    }
    if codec_name != "h264":
        decoder_kwargs["codec"] = codec_name
    try:
        decoder = cuda_module.CudaDecoder(
            width, height, det_width, det_height, 0, 0, **decoder_kwargs
        )
    except TypeError:
        # Compatibility with older native builds that predate marker geometry
        # or HEVC codec selection.
        legacy_kwargs = {}
        if codec_name != "h264":
            legacy_kwargs["codec"] = codec_name
        try:
            decoder = cuda_module.CudaDecoder(
                width, height, det_width, det_height, 0, 0, **legacy_kwargs
            )
        except TypeError:
            decoder = cuda_module.CudaDecoder(
                width, height, det_width, det_height, 0, 0
            )
    offsets = tuple(int(value) for value in decoder.plane_offsets)
    off_gray = offsets[0]
    marker_offset = int(getattr(decoder, "marker_offset"))
    frame_index = 0
    gpu_empty_count = 0
    cpu_empty_count = 0
    gpu_decode_ms = []
    gpu_post_ms = []
    gpu_refine_ms = []
    gpu_total_ms = []
    cpu_decode_ms = []
    cpu_gray_ms = []
    cpu_preprocess_ms = []
    cpu_detect_ms = []
    cpu_refine_ms = []
    cpu_post_ms = []
    cpu_total_ms = []
    gpu_ids_per_frame = []
    cpu_ids_per_frame = []
    gpu_corner_map_per_frame = []
    cpu_corner_map_per_frame = []
    truth_per_frame = []
    overflow_frames = 0
    scale_values = []
    warmup = max(0, int(args.warmup))
    profile_gpu = bool(getattr(args, "profile_gpu", False))
    gpu_profile_frames = 0
    gpu_profile_stages: dict[str, list[float]] = {}
    cpu_temp = tempfile.TemporaryDirectory(prefix="ovrc-cpu-bench-")
    cpu_capture = _open_cpu_capture(cv2, clip_bytes, codec_name, cpu_temp.name)

    def _drain_profiles():
        if not profile_gpu:
            return []
        try:
            drained = decoder.take_profiles()
        except Exception:
            return []
        return list(drained or [])

    def _record_profile(entries):
        nonlocal gpu_profile_frames
        if not profile_gpu or not entries:
            return
        gpu_profile_frames += 1
        for name, value in entries:
            gpu_profile_stages.setdefault(str(name), []).append(float(value))

    def consume(result, decode_share_ms, profile_entries=None):
        nonlocal frame_index, gpu_empty_count, cpu_empty_count, overflow_frames
        raw, _brightness, _pts = result
        raw_view = memoryview(raw)
        if raw_view.ndim != 1 or raw_view.format != "B":
            raw_view = raw_view.cast("B")
        if len(raw_view) < off_gray + width * height:
            return
        started_post = time.perf_counter()
        gray = np.frombuffer(
            raw_view,
            dtype=np.uint8,
            count=width * height,
            offset=off_gray,
        ).reshape(height, width)
        gpu_result = _parse_marker_region(raw_view, marker_offset)
        gpu_stage_timings: dict[str, float] = {}
        gpu_detections, gpu_empty = _postprocess_gpu(
            cv2, gray, gpu_result, gpu_stage_timings
        )
        post_ms = (time.perf_counter() - started_post) * 1000.0
        gpu_stage_timings["postprocess"] = (
            gpu_stage_timings.get("postprocess", 0.0) + post_ms
        )
        gpu_stage_timings["refine"] = gpu_stage_timings.get("refine", 0.0)

        # Fair CPU baseline: decode and convert its own copy of the same clip
        # instead of reusing the GPU gray plane.
        started_cpu_decode = time.perf_counter()
        ok, cpu_bgr = cpu_capture.read()
        cpu_decode_frame_ms = (time.perf_counter() - started_cpu_decode) * 1000.0
        if not ok or cpu_bgr is None:
            raise RuntimeError(
                f"CPU reference decoder ended before frame {frame_index}"
            )
        started_cpu_gray = time.perf_counter()
        cpu_gray = cv2.cvtColor(cpu_bgr, cv2.COLOR_BGR2GRAY)
        cpu_gray_frame_ms = (time.perf_counter() - started_cpu_gray) * 1000.0
        cpu_stage_timings: dict[str, float] = {}
        cpu_detections, cpu_empty = _detect_cpu(
            cv2,
            detector,
            cpu_gray,
            det_width,
            cpu_empty_count,
            cpu_stage_timings,
        )
        cpu_total_frame_ms = (
            cpu_decode_frame_ms
            + cpu_gray_frame_ms
            + cpu_stage_timings.get("preprocess", 0.0)
            + cpu_stage_timings.get("detect", 0.0)
            + cpu_stage_timings.get("refine", 0.0)
            + cpu_stage_timings.get("postprocess", 0.0)
        )

        if gpu_result is not None:
            if gpu_result["overflow"]:
                overflow_frames += 1
            scale_values.append(gpu_result["scale"])
        if gpu_empty:
            gpu_empty_count += 1
        else:
            gpu_empty_count = 0
        if cpu_empty:
            cpu_empty_count += 1
        else:
            cpu_empty_count = 0

        if frame_index >= warmup:
            gpu_decode_ms.append(decode_share_ms)
            gpu_post_ms.append(post_ms)
            gpu_refine_ms.append(gpu_stage_timings.get("refine", 0.0))
            gpu_total_ms.append(decode_share_ms + post_ms)
            cpu_decode_ms.append(cpu_decode_frame_ms)
            cpu_gray_ms.append(cpu_gray_frame_ms)
            cpu_preprocess_ms.append(cpu_stage_timings.get("preprocess", 0.0))
            cpu_detect_ms.append(cpu_stage_timings.get("detect", 0.0))
            cpu_refine_ms.append(cpu_stage_timings.get("refine", 0.0))
            cpu_post_ms.append(cpu_stage_timings.get("postprocess", 0.0))
            cpu_total_ms.append(cpu_total_frame_ms)
            _record_profile(profile_entries)
            gpu_ids_per_frame.append(sorted(gpu_detections))
            cpu_ids_per_frame.append(sorted(cpu_detections))
            gpu_corner_map_per_frame.append(gpu_detections)
            cpu_corner_map_per_frame.append(cpu_detections)
            truth = None
            if truth_by_index is not None:
                source_index = int(_pts)
                if not (0 <= source_index < len(truth_by_index)):
                    source_index = frame_index
                if 0 <= source_index < len(truth_by_index):
                    truth = truth_by_index[source_index]
            truth_per_frame.append(truth)
        frame_index += 1

    try:
        if profile_gpu:
            setter = getattr(decoder, "set_profiling", None)
            if setter is None:
                raise SystemExit(
                    "this CUDA decoder build does not support GPU profiling"
                )
            setter(True)
        for pts, (payload, keyframe) in enumerate(access_units):
            retry_allowed = bool(
                det_width
                and det_width < width
                and gpu_empty_count % 3 == 2
            )
            started = time.perf_counter()
            decode_kwargs = {"color": False, "inference": False}
            if retry_allowed:
                decode_kwargs["retry_allowed"] = True
            if det_width == 0 and not bool(getattr(args, "copy_gray", False)):
                decode_kwargs["copy_gray"] = False
            while True:
                try:
                    results = list(
                        decoder.decode(payload, pts, keyframe, **decode_kwargs)
                    )
                    break
                except TypeError:
                    if "copy_gray" in decode_kwargs:
                        decode_kwargs.pop("copy_gray")
                        continue
                    if "retry_allowed" in decode_kwargs:
                        decode_kwargs.pop("retry_allowed")
                        continue
                    raise
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            profiles = _drain_profiles()
            if not results:
                continue
            share_ms = elapsed_ms / max(1, len(results))
            for index, result in enumerate(results):
                profile_entry = profiles[index] if index < len(profiles) else None
                consume(result, share_ms, profile_entry)
        # Drain delayed frames.
        started_flush = time.perf_counter()
        try:
            flushed = list(decoder.flush())
        except Exception:
            flushed = []
        flush_ms = (time.perf_counter() - started_flush) * 1000.0
        flush_profiles = _drain_profiles()
        flush_share_ms = flush_ms / max(1, len(flushed))
        for index, result in enumerate(flushed):
            profile_entry = (
                flush_profiles[index] if index < len(flush_profiles) else None
            )
            consume(result, flush_share_ms, profile_entry)
    finally:
        try:
            cpu_capture.release()
        except Exception:
            pass
        cpu_temp.cleanup()
        try:
            decoder.close()
        except Exception:
            pass

    frames = len(gpu_ids_per_frame)
    total_gpu_markers = 0
    total_cpu_markers = 0
    matched = 0
    missing = 0
    extra = 0
    exact_id_frames = 0
    corner_errors = []
    for gpu_ids, cpu_ids, gpu_map, cpu_map in zip(
        gpu_ids_per_frame,
        cpu_ids_per_frame,
        gpu_corner_map_per_frame,
        cpu_corner_map_per_frame,
    ):
        total_gpu_markers += len(gpu_ids)
        total_cpu_markers += len(cpu_ids)
        if gpu_ids == cpu_ids:
            exact_id_frames += 1
        gpu_set = set(gpu_ids)
        cpu_set = set(cpu_ids)
        common = gpu_set & cpu_set
        matched += len(common)
        extra += len(gpu_set - cpu_set)
        missing += len(cpu_set - gpu_set)
        for marker_id in sorted(common):
            error = float(np.abs(gpu_map[marker_id] - cpu_map[marker_id]).max())
            corner_errors.append(error)

    # Absolute ground-truth comparison for synthetic scenes.
    gt_frames = 0
    gt_expected_total = 0
    gt_gpu_matched = 0
    gt_gpu_extra = 0
    gt_gpu_miss = 0
    gt_cpu_matched = 0
    gt_cpu_extra = 0
    gt_cpu_miss = 0
    gt_gpu_exact_frames = 0
    gt_cpu_exact_frames = 0
    gt_gpu_corner_errors = []
    gt_cpu_corner_errors = []
    for truth, gpu_map, cpu_map in zip(
        truth_per_frame, gpu_corner_map_per_frame, cpu_corner_map_per_frame
    ):
        if truth is None:
            continue
        gt_frames += 1
        expected = set(truth)
        gt_expected_total += len(expected)
        gpu_ids = set(gpu_map)
        cpu_ids = set(cpu_map)
        if gpu_ids == expected:
            gt_gpu_exact_frames += 1
        if cpu_ids == expected:
            gt_cpu_exact_frames += 1
        gpu_common = expected & gpu_ids
        cpu_common = expected & cpu_ids
        gt_gpu_matched += len(gpu_common)
        gt_gpu_extra += len(gpu_ids - expected)
        gt_gpu_miss += len(expected - gpu_ids)
        gt_cpu_matched += len(cpu_common)
        gt_cpu_extra += len(cpu_ids - expected)
        gt_cpu_miss += len(expected - cpu_ids)
        for marker_id in sorted(gpu_common):
            gt_gpu_corner_errors.append(
                float(np.abs(gpu_map[marker_id] - truth[marker_id]).max())
            )
        for marker_id in sorted(cpu_common):
            gt_cpu_corner_errors.append(
                float(np.abs(cpu_map[marker_id] - truth[marker_id]).max())
            )

    frame_ms = 1000.0 / max(1.0, float(args.fps))
    gpu_stats = _percentiles(gpu_total_ms)
    cpu_total_stats = _percentiles(cpu_total_ms)
    cpu_detect_stats = _percentiles(cpu_detect_ms)
    gpu_profile = None
    if profile_gpu:
        profile_stages = {}
        for name in sorted(gpu_profile_stages):
            values = gpu_profile_stages[name]
            percentiles = _percentiles(values)
            profile_stages[name] = {
                "mean_ms": percentiles["mean_ms"],
                "p50_ms": percentiles["p50_ms"],
                "p95_ms": percentiles["p95_ms"],
                "max_ms": percentiles["max_ms"],
                "total_ms": round(float(sum(values)), 3),
                "samples": len(values),
            }
        gpu_profile = {
            "frames": gpu_profile_frames,
            "stages": profile_stages,
        }
    result = {
        "source": description,
        "source_kind": source_kind,
        "codec": codec_name,
        "resolution": [width, height],
        "detection_resolution": [det_width, det_height],
        "dictionary": dictionary_name,
        "marker_geometry": {
            "marker_size_m": marker_size,
            "horizontal_fov_deg": horizontal_fov,
        },
        "frames": frames,
        "total_decoded_frames": frame_index,
        "warmup_frames": warmup,
        "fps": float(args.fps),
        "frame_budget_ms": round(frame_ms, 3),
        "cpu_threads": cpu_threads,
        "encoder": source.get("encoder"),
        "camera_physics": source.get("camera_physics"),
        "gpu": {
            "decode_marker": _percentiles(gpu_decode_ms),
            "postprocess": _percentiles(gpu_post_ms),
            "refine": _percentiles(gpu_refine_ms),
            "total": gpu_stats,
            "frame_budget_ratio": round(gpu_stats["p95_ms"] / frame_ms, 3),
            "markers_total": total_gpu_markers,
            "overflow_frames": overflow_frames,
            "scale_values": sorted(set(scale_values)),
            "profile": gpu_profile,
        },
        "cpu": {
            "decode": _percentiles(cpu_decode_ms),
            "gray": _percentiles(cpu_gray_ms),
            "preprocess": _percentiles(cpu_preprocess_ms),
            "detect": cpu_detect_stats,
            "refine": _percentiles(cpu_refine_ms),
            "postprocess": _percentiles(cpu_post_ms),
            "total": cpu_total_stats,
            "frame_budget_ratio": round(cpu_total_stats["p95_ms"] / frame_ms, 3),
            "markers_total": total_cpu_markers,
            "stage_note": (
                "detect is OpenCV ArucoDetector.detectMarkers and includes "
                "OpenCV's internal corner refinement at full resolution; "
                "total also includes independent CPU decode and gray conversion"
            ),
        },
        "accuracy": {
            "exact_id_set_frames": exact_id_frames,
            "exact_id_set_rate": round(exact_id_frames / max(1, frames), 5),
            "matched_markers": matched,
            "gpu_false_positives": extra,
            "gpu_misses": missing,
            "corner_error": _corner_stats(corner_errors),
            "frames_gpu_empty": sum(1 for ids in gpu_ids_per_frame if not ids),
            "frames_cpu_empty": sum(1 for ids in cpu_ids_per_frame if not ids),
            "ground_truth": {
                "frames": gt_frames,
                "expected_markers": gt_expected_total,
                "gpu": {
                    "matched_markers": gt_gpu_matched,
                    "false_positives": gt_gpu_extra,
                    "misses": gt_gpu_miss,
                    "recall": round(
                        gt_gpu_matched / max(1, gt_expected_total), 5
                    ),
                    "exact_id_set_frames": gt_gpu_exact_frames,
                    "exact_id_set_rate": round(
                        gt_gpu_exact_frames / max(1, gt_frames), 5
                    ),
                    "corner_error": _corner_stats(gt_gpu_corner_errors),
                },
                "cpu": {
                    "matched_markers": gt_cpu_matched,
                    "false_positives": gt_cpu_extra,
                    "misses": gt_cpu_miss,
                    "recall": round(
                        gt_cpu_matched / max(1, gt_expected_total), 5
                    ),
                    "exact_id_set_frames": gt_cpu_exact_frames,
                    "exact_id_set_rate": round(
                        gt_cpu_exact_frames / max(1, gt_frames), 5
                    ),
                    "corner_error": _corner_stats(gt_cpu_corner_errors),
                },
            },
        },
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--webcam", type=int, default=None)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--fps", type=float, default=120.0)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--det-width", type=int, default=0)
    parser.add_argument("--det-height", type=int, default=0)
    parser.add_argument("--dictionary", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--camera-profile",
        choices=("realistic", "ideal"),
        default="realistic",
        help="synthetic camera model (default: realistic physical camera)",
    )
    parser.add_argument("--exposure-ms", type=float, default=None)
    parser.add_argument("--shutter-samples", type=int, default=None)
    parser.add_argument("--rolling-shutter-fraction", type=float, default=None)
    parser.add_argument("--lens-blur", type=float, default=None)
    parser.add_argument("--vignette", type=float, default=None)
    parser.add_argument("--full-well", type=float, default=None)
    parser.add_argument("--read-noise", type=float, default=None)
    parser.add_argument("--prnu", type=float, default=None)
    parser.add_argument("--flicker-fraction", type=float, default=None)
    parser.add_argument("--noise-seed", type=int, default=None)
    parser.add_argument("--crf", type=float, default=20.0)
    parser.add_argument(
        "--marker-size",
        type=float,
        default=0.08,
        help="marker side length in metres for adaptive full-res windows",
    )
    parser.add_argument(
        "--horizontal-fov",
        type=float,
        default=60.0,
        help="camera horizontal field of view in degrees",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="OpenCV CPU threads; 0 uses every logical core",
    )
    parser.add_argument(
        "--copy-gray",
        action="store_true",
        help="always copy the full gray plane for full-resolution GPU detection",
    )
    parser.add_argument(
        "--profile-gpu",
        action="store_true",
        help="enable CUDA-event per-stage profiling (disabled for clean timing)",
    )
    args = parser.parse_args(argv)
    if args.frames == 0:
        raise SystemExit("--frames must be positive or negative for all frames")
    result = run_benchmark(args)
    accuracy = result["accuracy"]
    gpu_ms = result["gpu"]["total"]["mean_ms"]
    gpu_p95 = result["gpu"]["total"]["p95_ms"]
    cpu_ms = result["cpu"]["total"]["mean_ms"]
    cpu_p95 = result["cpu"]["total"]["p95_ms"]
    cpu_detect_ms = result["cpu"]["detect"]["mean_ms"]
    speedup = cpu_ms / gpu_ms if gpu_ms > 0 else 0.0
    gt = accuracy["ground_truth"]
    extra_gt = ""
    if gt["frames"]:
        extra_gt = (
            f", GT recall GPU/CPU "
            f"{gt['gpu']['recall'] * 100:.1f}%/"
            f"{gt['cpu']['recall'] * 100:.1f}% "
            f"(FP GPU/CPU {gt['gpu']['false_positives']}/"
            f"{gt['cpu']['false_positives']}, "
            f"miss {gt['gpu']['misses']}/{gt['cpu']['misses']})"
        )
    print(
        f"{result['source']} {result['resolution'][0]}x{result['resolution'][1]} "
        f"det={result['detection_resolution'][0]}x{result['detection_resolution'][1]} "
        f"frames={result['frames']}: "
        f"GPU {gpu_ms:.3f} ms (p95 {gpu_p95:.3f}), "
        f"CPU {cpu_ms:.3f} ms (p95 {cpu_p95:.3f}; "
        f"detect {cpu_detect_ms:.3f} ms), "
        f"GPU/CPU speedup {speedup:.2f}x, "
        f"exact-ID {accuracy['exact_id_set_rate'] * 100:.1f}%, "
        f"extra={accuracy['gpu_false_positives']} "
        f"miss={accuracy['gpu_misses']} "
        f"corner mean/p95/max="
        f"{accuracy['corner_error']['mean_px']:.4f}/"
        f"{accuracy['corner_error']['p95_px']:.4f}/"
        f"{accuracy['corner_error']['max_px']:.4f}px"
        f"{extra_gt}"
    )
    profile = result["gpu"].get("profile")
    if profile and profile.get("stages"):
        stages = " ".join(
            f"{name}={stage['mean_ms']:.3f}"
            for name, stage in profile["stages"].items()
            if name != "host_total"
        )
        print(
            f"GPU profile ({profile['frames']} frames, mean ms/frame): {stages}"
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
