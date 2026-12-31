"""CUDA/NVDEC phone-camera backend and fused-kernel tests.

The real-device tests skip automatically when the optional ``_cuda``
extension, an NVIDIA driver/GPU or a CUVID-capable ffmpeg build is missing.
Pure-Python tests cover the receiver/wrapper lifecycle without requiring a GPU.
"""

from __future__ import annotations

import importlib
import json
import struct
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openvrcardboard.boards import boards_from_config
from openvrcardboard.config import AppConfig, PhoneConfig
from openvrcardboard.gpu import cuda_extension_status, find_ffmpeg
from openvrcardboard.phone_camera import (
    _CUDA_QUEUE_DEPTH,
    PhoneCameraError,
    PhoneCameraReceiver,
    _CudaH264Decoder,
    _FlushRequest,
    pack_camera_frame,
)
from openvrcardboard.synthetic import SyntheticScene


@pytest.fixture(autouse=True)
def _allow_cuda_in_this_module(monkeypatch):
    """Override the suite-wide CPU-only default for CUDA backend tests."""
    monkeypatch.delenv("OPENVRCARDBOARD_DISABLE_GPU", raising=False)
    monkeypatch.delenv("OPENVRCARDBOARD_DISABLE_CUDA", raising=False)


def _cuda_module_or_skip():
    available, reason = cuda_extension_status()
    if not available:
        pytest.skip(f"CUDA extension unavailable: {reason}")
    module = importlib.import_module("openvrcardboard._cuda")
    try:
        probe = module.CudaDecoder(64, 64)
    except Exception as exc:  # pragma: no cover - depends on host GPU
        pytest.skip(f"CUDA device unavailable: {exc}")
    else:
        probe.close()
    return module


@pytest.fixture(scope="module")
def cuda_module():
    return _cuda_module_or_skip()


def _wait_for(predicate, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    return predicate()


def _nal_units(data: bytes) -> list[tuple[int, bytes]]:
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
    """Group NAL units into Annex-B access units using H.264 AUD markers."""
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
        payload = b"".join(b"\x00\x00\x00\x01" + nal for _, nal in group)
        result.append((payload, keyframe))
    return result


def _encode_scene(
    tmp_path: Path,
    frames: list[np.ndarray],
    *,
    fps: int = 120,
    lossless: bool = True,
    extra_args: list[str] | None = None,
) -> tuple[Path, list[tuple[bytes, bool]]]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg is required for the CUDA decoder tests")
    height, width = frames[0].shape[:2]
    output = tmp_path / "clip.h264"
    rate_args = ["-qp", "0"] if lossless else ["-crf", "18"]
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
        str(fps),
        "-i",
        "pipe:0",
        *(extra_args or []),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-g",
        "1000",
        "-bf",
        "0",
        *rate_args,
        "-x264-params",
        "aud=1",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "h264",
        str(output),
    ]
    raw = b"".join(np.ascontiguousarray(frame).tobytes() for frame in frames)
    completed = subprocess.run(
        command,
        input=raw,
        capture_output=True,
        timeout=60,
    )
    if completed.returncode != 0 or not output.is_file():
        pytest.skip(
            "ffmpeg could not encode the CUDA test clip: "
            + completed.stderr.decode(errors="replace")[-400:]
        )
    return output, _access_units(output.read_bytes())


def _decode_reference(
    ffmpeg: str, clip: Path, pixel_format: str, width: int, height: int
) -> np.ndarray:
    completed = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            str(clip),
            "-f",
            "rawvideo",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            pixel_format,
            "pipe:1",
        ],
        capture_output=True,
        timeout=60,
    )
    if completed.returncode != 0 or not completed.stdout:
        pytest.skip("ffmpeg could not decode the CUDA reference clip")
    channels = 1 if pixel_format == "gray" else 3
    shape = (
        (-1, height, width)
        if channels == 1
        else (-1, height, width, channels)
    )
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(shape)


def _scene_frames(width: int = 320, height: int = 240, count: int = 6):
    config = AppConfig()
    scene = SyntheticScene(
        width,
        height,
        dictionary=config.camera.dictionary,
        boards=boards_from_config(config.tracking),
    )
    return scene, [scene.render(index / 120.0) for index in range(count)]


def _decode_clip(cuda_module, clip: Path, width: int, height: int,
                 det_width: int, det_height: int, inf_width: int, inf_height: int):
    access_units = _access_units(clip.read_bytes())
    decoder = cuda_module.CudaDecoder(
        width,
        height,
        det_width,
        det_height,
        inf_width,
        inf_height,
    )
    outputs = []
    try:
        for index, (payload, keyframe) in enumerate(access_units):
            for buffer, brightness, pts in decoder.decode(
                payload, index, keyframe
            ):
                outputs.append((bytes(buffer), brightness, pts))
        for buffer, brightness, pts in decoder.flush():
            outputs.append((bytes(buffer), brightness, pts))
    finally:
        decoder.close()
    return outputs


def test_cuda_fused_planes_match_ffmpeg_reference(cuda_module, tmp_path):
    import cv2

    width, height = 320, 240
    det_width, det_height = 160, 120
    inf_width, inf_height = 160, 120
    _scene, frames = _scene_frames(width, height)
    clip, access_units = _encode_scene(tmp_path, frames)
    assert len(access_units) == len(frames)
    ffmpeg = find_ffmpeg()
    assert ffmpeg
    ref_gray = _decode_reference(ffmpeg, clip, "gray", width, height)
    ref_bgr = _decode_reference(ffmpeg, clip, "bgr24", width, height)

    decoder = cuda_module.CudaDecoder(
        width,
        height,
        det_width,
        det_height,
        inf_width,
        inf_height,
    )
    offsets = tuple(int(value) for value in decoder.plane_offsets)
    assert len(offsets) == 6
    (
        off_gray,
        off_det,
        off_bgr,
        off_inf,
        off_stats,
        total_bytes,
    ) = offsets
    assert 0 <= off_gray < off_det < off_bgr < off_inf < off_stats < total_bytes
    assert total_bytes >= off_inf + inf_width * inf_height * 3

    decoded = []
    try:
        for index, (payload, keyframe) in enumerate(access_units):
            for buffer, brightness, pts in decoder.decode(
                payload, index, keyframe
            ):
                decoded.append((bytes(buffer), float(brightness), int(pts)))
        for buffer, brightness, pts in decoder.flush():
            decoded.append((bytes(buffer), float(brightness), int(pts)))
    finally:
        decoder.close()

    assert len(decoded) == len(frames)
    assert [pts for _, _, pts in decoded] == list(range(len(frames)))
    for frame_index, (raw_bytes, brightness, _pts) in enumerate(decoded):
        raw = np.frombuffer(raw_bytes, dtype=np.uint8)
        assert raw.size == total_bytes
        gray = raw[off_gray : off_gray + width * height].reshape(height, width)
        detection = raw[
            off_det : off_det + det_width * det_height
        ].reshape(det_height, det_width)
        bgr = raw[off_bgr : off_bgr + width * height * 3].reshape(
            height, width, 3
        )
        rgb = raw[
            off_inf : off_inf + inf_width * inf_height * 3
        ].reshape(inf_height, inf_width, 3)

        # Luma is converted with ffmpeg's range mapping: bit-exact for the
        # standard SDR streams the phone encoder produces.
        gray_diff = np.abs(
            gray.astype(np.int16) - ref_gray[frame_index].astype(np.int16)
        )
        assert gray_diff.max() <= 1

        # BGR preview conversion tracks ffmpeg swscale to within rounding of
        # the chroma/colour matrix calculation.
        bgr_diff = np.abs(
            bgr.astype(np.int16) - ref_bgr[frame_index].astype(np.int16)
        )
        assert bgr_diff.mean() <= 2.0
        assert bgr_diff.max() <= 6

        expected_detection = cv2.resize(
            ref_gray[frame_index],
            (det_width, det_height),
            interpolation=cv2.INTER_AREA,
        )
        detection_diff = np.abs(
            detection.astype(np.int16) - expected_detection.astype(np.int16)
        )
        assert detection_diff.max() <= 1

        # The inference plane is area-averaged in YUV and then converted to
        # RGB (higher precision than averaging clamped 8-bit RGB pixels), so
        # it matches the CPU INTER_AREA reference closely on average.
        expected_rgb = cv2.resize(
            ref_bgr[frame_index],
            (inf_width, inf_height),
            interpolation=cv2.INTER_AREA,
        )[:, :, ::-1]
        rgb_diff = np.abs(
            rgb.astype(np.int16) - expected_rgb.astype(np.int16)
        )
        assert rgb_diff.mean() <= 2.5
        assert np.percentile(rgb_diff, 99.5) <= 16

        expected_brightness = float(ref_gray[frame_index].mean()) / 255.0
        assert brightness == pytest.approx(expected_brightness, abs=0.01)


def test_cuda_fused_planes_support_colorspace_metadata(cuda_module, tmp_path):
    """Explicit BT.709 TV-range VUI still produces correct luma/BGR planes."""
    import cv2

    width, height = 320, 240
    _scene, frames = _scene_frames(width, height, count=2)
    clip, _access = _encode_scene(
        tmp_path,
        frames,
        extra_args=["-color_range", "tv", "-colorspace", "bt709"],
    )
    ffmpeg = find_ffmpeg()
    assert ffmpeg
    ref_bgr = _decode_reference(ffmpeg, clip, "bgr24", width, height)
    raw_outputs = _decode_clip(cuda_module, clip, width, height, 0, 0, 0, 0)
    assert len(raw_outputs) == len(frames)

    decoder = cuda_module.CudaDecoder(width, height, 0, 0, 0, 0)
    offsets = tuple(int(value) for value in decoder.plane_offsets)
    decoder.close()
    off_gray, _off_det, off_bgr = offsets[:3]
    for frame_index, (raw_bytes, _brightness, _pts) in enumerate(raw_outputs):
        raw = np.frombuffer(raw_bytes, dtype=np.uint8)
        gray = raw[off_gray : off_gray + width * height].reshape(height, width)
        bgr = raw[off_bgr : off_bgr + width * height * 3].reshape(
            height, width, 3
        )
        # Grayscale should be pure luma: a small, bounded deviation from
        # cv2's BGR2GRAY on the BT.709 swscale preview, never a brightness
        # shift from ignoring the range metadata.
        cpu_gray = cv2.cvtColor(ref_bgr[frame_index], cv2.COLOR_BGR2GRAY)
        difference = np.abs(
            gray.astype(np.int16) - cpu_gray.astype(np.int16)
        )
        assert difference.mean() <= 2.5
        assert np.abs(
            bgr.astype(np.int16) - ref_bgr[frame_index].astype(np.int16)
        ).max() <= 6


def test_cuda_decoder_validates_arguments_and_closes(cuda_module):
    with pytest.raises(ValueError):
        cuda_module.CudaDecoder(8, 8)
    with pytest.raises(ValueError):
        cuda_module.CudaDecoder(160, 120, 80, 0)
    with pytest.raises(ValueError):
        cuda_module.CudaDecoder(160, 120, 0, 0, 80, 0)
    decoder = cuda_module.CudaDecoder(160, 120)
    assert decoder.closed is False
    decoder.close()
    assert decoder.closed is True
    decoder.close()
    with pytest.raises(RuntimeError):
        decoder.decode(b"\x00\x00\x00\x01", 0, True)
    with pytest.raises(RuntimeError):
        decoder.flush()


def test_cuda_extension_status_can_be_disabled(monkeypatch):
    monkeypatch.setenv("OPENVRCARDBOARD_DISABLE_CUDA", "1")
    available, reason = cuda_extension_status()
    assert not available
    assert "OPENVRCARDBOARD_DISABLE_CUDA" in reason
    monkeypatch.delenv("OPENVRCARDBOARD_DISABLE_CUDA")
    monkeypatch.setenv("OPENVRCARDBOARD_DISABLE_GPU", "yes")
    available, reason = cuda_extension_status()
    assert not available
    assert "OPENVRCARDBOARD_DISABLE_GPU" in reason


def test_cuda_decoder_dimensions_scale_to_configured_targets():
    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0),
        detection_width=1280,
        inference_width=960,
        inference_height=0,
    )
    assert receiver._cuda_decoder_dimensions(1920, 1080) == (1280, 720, 960, 540)
    assert receiver._cuda_decoder_dimensions(1280, 720) == (0, 0, 960, 540)
    assert receiver._cuda_decoder_dimensions(1920, 1080) == (1280, 720, 960, 540)

    full = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0),
        detection_width=0,
        inference_width=1920,
        inference_height=1080,
    )
    assert full._cuda_decoder_dimensions(1920, 1080) == (0, 0, 0, 0)
    capped = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0),
        detection_width=640,
        inference_width=320,
        inference_height=180,
    )
    assert capped._cuda_decoder_dimensions(1920, 1080) == (640, 360, 320, 180)


class _FakeNativeDecoder:
    width = 4
    height = 4
    plane_offsets = (0, 16, 32, 80, 92, 156)
    marker_offset = 92

    def __init__(self, payload: bytes | None = None):
        self.payload = bytearray(
            payload
            if payload is not None
            else bytes(index % 256 for index in range(156))
        )
        self.closed = False
        self.failed = False
        self.calls: list[tuple[bytes, int, bool, bool, bool]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.raise_error: str | None = None

    def decode(
        self,
        data: bytes,
        pts: int,
        keyframe: bool,
        *,
        color: bool = True,
        inference: bool = True,
        retry_allowed: bool = False,
        copy_gray: bool = True,
        pipeline: bool = False,
    ):
        self.calls.append(
            (bytes(data), int(pts), bool(keyframe), bool(color), bool(inference))
        )
        self.started.set()
        if not self.release.wait(2.0):
            raise RuntimeError("timed out waiting for test release")
        if self.raise_error:
            raise RuntimeError(self.raise_error)
        return [(memoryview(self.payload), 0.5, int(pts))]

    def flush_pending(self):
        return []

    def flush(self):
        return []

    def close(self):
        self.closed = True


def _fake_cuda_module(decoder: _FakeNativeDecoder | None = None):
    created: list[_FakeNativeDecoder] = []

    def factory(
        width,
        height,
        det_width,
        det_height,
        inf_width,
        inf_height,
        **_marker_geometry,
    ):
        assert (width, height) == (4, 4)
        assert (det_width, det_height) == (2, 2)
        assert (inf_width, inf_height) == (2, 2)
        instance = decoder if decoder is not None else _FakeNativeDecoder()
        created.append(instance)
        return instance

    module = SimpleNamespace(available=1, CudaDecoder=factory)
    return module, created


def test_cuda_wrapper_builds_zero_copy_plane_views():
    native = _FakeNativeDecoder()
    module, created = _fake_cuda_module(native)
    started = threading.Event()
    received = []
    errors: list[str] = []

    def on_frame(image, elapsed_ms, artifacts):
        received.append((image, artifacts, elapsed_ms))
        started.set()

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        on_error=errors.append,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"\x00\x00\x00\x01key", True)
        assert started.wait(2.0)
        assert not errors
        assert created == [native]
        assert native.calls == [(b"\x00\x00\x00\x01key", 0, True, True, True)]
        image, artifacts, _elapsed = received[0]
        raw = np.frombuffer(bytes(native.payload), dtype=np.uint8)
        assert image.shape == (4, 4, 3)
        assert artifacts.gray.shape == (4, 4)
        assert artifacts.detection_gray is not None
        assert artifacts.detection_gray.shape == (2, 2)
        assert artifacts.inference_rgb is not None
        assert artifacts.inference_rgb.shape == (2, 2, 3)
        assert artifacts.brightness == pytest.approx(0.5)
        assert np.array_equal(artifacts.gray.ravel(), raw[0:16])
        assert np.array_equal(artifacts.image.ravel(), raw[32:80])
        assert np.array_equal(artifacts.detection_gray.ravel(), raw[16:20])
        assert np.array_equal(artifacts.inference_rgb.ravel(), raw[80:92])
        assert decoder.frames >= 1
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_output_plane_cadence():
    # 0 = every frame, >0 = maximum Hz, <0 = never.
    assert _CudaH264Decoder._rate_due(0.0, 5.0, 0.0) == (True, 0.0)
    assert _CudaH264Decoder._rate_due(-1.0, 5.0, 0.0) == (False, 0.0)
    due, next_time = _CudaH264Decoder._rate_due(30.0, 10.0, 0.0)
    assert due is True and next_time == pytest.approx(10.0 + 1.0 / 30.0)
    due, next_time = _CudaH264Decoder._rate_due(30.0, 10.02, next_time)
    assert due is False and next_time == pytest.approx(10.0 + 1.0 / 30.0)
    due, next_time = _CudaH264Decoder._rate_due(30.0, 10.034, next_time)
    assert due is True
    assert next_time == pytest.approx(10.0 + 2.0 / 30.0)

    native = _FakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    started = threading.Event()
    received = []

    def on_frame(image, _elapsed_ms, artifacts):
        received.append((image, artifacts))
        started.set()

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
        color_fps=-1.0,
        inference_fps=0.0,
    )
    try:
        decoder.feed(b"frame-0", True)
        assert started.wait(2.0)
        image, artifacts = received[0]
        assert image is None
        assert artifacts.image is None
        assert artifacts.gray is not None
        assert artifacts.detection_gray is not None
        assert artifacts.inference_rgb is not None
        assert native.calls[0][3:] == (False, True)
        decoder.set_artifact_rates(-1.0, -1.0)
        started.clear()
        decoder.feed(b"frame-1", False)
        assert started.wait(2.0)
        image, artifacts = received[1]
        assert image is None
        assert artifacts.inference_rgb is None
        assert native.calls[1][3:] == (False, False)
    finally:
        decoder.close()
    assert native.closed


def test_cuda_decoder_skips_unrequested_planes(cuda_module, tmp_path):
    width, height = 320, 240
    _scene, frames = _scene_frames(width, height, count=7)
    clip, access_units = _encode_scene(tmp_path, frames)
    ffmpeg = find_ffmpeg()
    assert ffmpeg
    ref_gray = _decode_reference(ffmpeg, clip, "gray", width, height)
    received = []
    decoder = _CudaH264Decoder(
        width,
        height,
        lambda image, _elapsed, artifacts: received.append((image, artifacts)),
        detection_width=160,
        detection_height=120,
        inference_width=160,
        inference_height=120,
        cuda_module=cuda_module,
        color_fps=-1.0,
        inference_fps=-1.0,
    )
    try:
        for index, (payload, keyframe) in enumerate(access_units):
            decoder.feed(payload, keyframe)
            deadline = time.monotonic() + 2.0
            while len(received) <= index and time.monotonic() < deadline:
                time.sleep(0.005)
        expected = len(access_units) - 1
        deadline = time.monotonic() + 2.0
        while len(received) < expected and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(received) >= expected
        for index in range(expected):
            image, artifacts = received[index]
            assert image is None
            assert artifacts.image is None
            assert artifacts.inference_rgb is None
            assert artifacts.gray is not None
            assert artifacts.detection_gray is not None
            diff = np.abs(
                artifacts.gray.astype(np.int16)
                - ref_gray[index].astype(np.int16)
            )
            assert diff.max() <= 1
    finally:
        decoder.close()


class _PlaneOnlyCamera:
    """Publishes one CUDA-style frame without a full-resolution BGR image."""

    def __init__(self, frame):
        self.frame = frame
        self.running = False
        self.config = SimpleNamespace(source="webcam")

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def latest(self):
        return self.frame if self.running else None

    def stats(self):
        from openvrcardboard.camera import CameraStats

        return CameraStats(
            running=self.running,
            opened=self.running,
            width=self.frame.width,
            height=self.frame.height,
            source="phone",
        )

    def report_marker_detection(self, detected, visible):
        return None


def test_tracking_worker_uses_gray_and_detection_planes_without_bgr():
    import cv2

    from openvrcardboard.camera import CameraFrame
    from openvrcardboard.pipeline import TrackingWorker
    from openvrcardboard.state import SharedState

    config = AppConfig()
    config.tracking.markers_enabled = True
    config.tracking.hands_enabled = False
    config.tracking.body_enabled = False
    config.camera.mirror_preview = False
    config.camera.marker_detection_width = 640
    boards = boards_from_config(config.tracking)
    scene = SyntheticScene(1280, 720, boards=boards)
    bgr = scene.render(0.0)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detection_gray = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    frame = CameraFrame(
        image=None,
        timestamp=time.monotonic(),
        sequence=1,
        width=1280,
        height=720,
        source="phone",
        gray=gray,
        detection_gray=detection_gray,
        brightness=0.5,
    )
    state = SharedState()
    worker = TrackingWorker(
        state,
        config,
        scene.model,
        scene.camera_position,
        scene.camera_rotation,
        camera=_PlaneOnlyCamera(frame),
    )
    worker.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if worker.frames_processed > 0 and state.marker_details():
                break
            time.sleep(0.01)
        assert worker.frames_processed > 0
        assert state.marker_details()
        # No full-resolution BGR plane means no preview is scheduled or
        # rendered, while marker tracking still updates from the GPU planes.
        assert worker.preview_stats()["count"] == 0
        assert state.preview()[0] is None
    finally:
        worker.stop()


def test_cuda_wrapper_rejects_bad_module_and_offsets():
    with pytest.raises(PhoneCameraError):
        _CudaH264Decoder(
            4,
            4,
            lambda *_args: None,
            cuda_module=SimpleNamespace(available=0, CudaDecoder=None),
        )

    class BadOffsets(_FakeNativeDecoder):
        plane_offsets = (0, 16, 32)

    module, _created = _fake_cuda_module(BadOffsets())
    with pytest.raises(PhoneCameraError):
        _CudaH264Decoder(4, 4, lambda *_args: None, cuda_module=module)


def test_cuda_wrapper_closes_native_decoder_when_thread_start_fails(monkeypatch):
    native = _FakeNativeDecoder()
    module, _created = _fake_cuda_module(native)

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("could not start decode thread")

    monkeypatch.setattr(threading, "Thread", FailingThread)
    with pytest.raises(RuntimeError, match="could not start decode thread"):
        _CudaH264Decoder(
            4,
            4,
            lambda *_args: None,
            detection_width=2,
            detection_height=2,
            inference_width=2,
            inference_height=2,
            cuda_module=module,
        )
    assert native.closed


def test_cuda_wrapper_cadence_change_applies_to_next_frame():
    native = _FakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    received = []

    def on_frame(image, _elapsed_ms, artifacts):
        received.append((image, artifacts))

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
        color_fps=1.0,
        inference_fps=0.0,
    )
    try:
        decoder.feed(b"frame-0", True)
        assert _wait_for(lambda: len(native.calls) == 1)
        assert native.calls[0][3] is True
        decoder.feed(b"frame-1", False)
        assert _wait_for(lambda: len(native.calls) == 2)
        assert native.calls[1][3] is False

        # Changing the cadence must not wait for the old one-second deadline.
        decoder.set_artifact_rates(30.0, 0.0)
        decoder.feed(b"frame-2", False)
        assert _wait_for(lambda: len(native.calls) == 3)
        assert native.calls[2][3] is True
        assert _wait_for(lambda: len(received) == 3)
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_reset_stream_drops_inflight_and_queued_frames():
    native = _FakeNativeDecoder()
    native.release.clear()
    module, _created = _fake_cuda_module(native)
    received = []
    errors: list[str] = []

    def on_frame(image, _elapsed_ms, artifacts):
        received.append(image)

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        on_error=errors.append,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"old-inflight", True)
        assert native.started.wait(2.0)
        decoder.feed(b"old-queued", False)
        decoder.reset_stream()
        # The in-flight old-session frame completes after the takeover but
        # must not be published; only a new-session keyframe gets through.
        native.release.set()
        decoder.feed(b"stale-delta", False)
        decoder.feed(b"new-key", True)
        assert _wait_for(lambda: len(received) >= 1)
        time.sleep(0.05)
        assert len(received) == 1
        assert native.calls[0][0] == b"old-inflight"
        assert [call[0] for call in native.calls].count(b"old-queued") == 0
        assert native.calls[-1][0] == b"new-key"
        assert not errors
    finally:
        native.release.set()
        decoder.close()
    assert native.closed


def test_cuda_wrapper_flush_drops_remaining_results_after_stream_reset():
    class MultiFlushNative(_FakeNativeDecoder):
        def decode(self, data, pts, keyframe, **kwargs):
            self.calls.append(
                (bytes(data), int(pts), bool(keyframe), True, True)
            )
            return []

        def flush(self):
            return [
                (memoryview(self.payload), 0.5, 0),
                (memoryview(self.payload), 0.5, 1),
            ]

    native = MultiFlushNative()
    module, _created = _fake_cuda_module(native)
    received: list[float] = []

    def on_frame(_image, _elapsed_ms, artifacts):
        received.append(float(artifacts.brightness))
        decoder.reset_stream()

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"first", True)
        decoder.feed(b"second", False)
        assert _wait_for(lambda: len(native.calls) == 2)
        assert decoder.flush(timeout=2.0) == 1
        assert received == [pytest.approx(0.5)]
        assert decoder.frames == 1
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_requests_keyframe_after_overflow():
    native = _FakeNativeDecoder()
    native.release.clear()
    module, _created = _fake_cuda_module(native)
    decoded: list[int] = []
    keyframe_requests = []

    def on_frame(_image, _elapsed_ms, artifacts):
        decoded.append(int(artifacts.brightness * 1000))

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        on_keyframe_request=lambda: keyframe_requests.append(True),
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"frame-0", True)
        assert native.started.wait(2.0)
        # One access unit is currently blocked in decode; fill the queue and
        # overflow it by two more frames.
        for index in range(1, _CUDA_QUEUE_DEPTH + 4):
            decoder.feed(f"frame-{index}".encode(), False)
        assert keyframe_requests
        overflow_dropped = decoder.dropped
        assert overflow_dropped >= 2
        # Until a keyframe arrives, every non-keyframe is dropped.
        decoder.feed(b"stale", False)
        assert decoder.dropped > overflow_dropped
        decoder.feed(b"new-key", True)
        native.release.set()
        assert _wait_for(
            lambda: len(decoded) >= 2, timeout=3.0
        )
        assert native.calls[0][0] == b"frame-0"
        assert native.calls[-1][0] == b"new-key"
        assert native.calls[-1][1] > native.calls[0][1]
    finally:
        native.release.set()
        decoder.close()
    assert native.closed


def test_cuda_wrapper_overflow_wakes_flush_and_keeps_incoming_keyframe():
    import queue

    decoder = _CudaH264Decoder.__new__(_CudaH264Decoder)
    decoder._stop = threading.Event()
    decoder._lock = threading.Lock()
    decoder._failed = False
    decoder._queue = queue.Queue(maxsize=2)
    decoder._waiting_keyframe = False
    decoder._pts = 0
    decoder._generation = 7
    decoder.dropped = 0
    decoder._last_keyframe_request = 0.0
    requests: list[bool] = []
    decoder.on_keyframe_request = lambda: requests.append(True)

    pending = _FlushRequest()
    decoder._queue.put(pending)
    decoder.feed(b"old-delta", False)
    decoder.feed(b"new-key", True)
    assert pending.done.is_set()
    assert "overflow" in pending.error
    assert decoder.dropped == 1
    assert not decoder._waiting_keyframe
    assert not requests
    assert decoder._queue.qsize() == 1
    data, pts, keyframe, generation = decoder._queue.get_nowait()
    assert data == b"new-key"
    assert pts == 1
    assert keyframe is True
    assert generation == 7

    decoder.feed(b"delta-0", False)
    decoder.feed(b"delta-1", False)
    decoder.feed(b"delta-2", False)
    assert decoder._queue.empty()
    assert decoder._waiting_keyframe
    assert decoder.dropped == 4
    assert len(requests) == 1


def test_cuda_wrapper_failure_wakes_pending_flush():
    import queue

    decoder = _CudaH264Decoder.__new__(_CudaH264Decoder)
    decoder._lock = threading.Lock()
    decoder._queue = queue.Queue(maxsize=4)
    decoder._error = ""
    decoder._failed = False
    decoder._closed = False
    decoder._stop = threading.Event()
    decoder._thread = None
    errors: list[str] = []
    decoder.on_error = errors.append
    pending = _FlushRequest()
    decoder._queue.put(pending)
    decoder._fail("hardware fault")
    assert pending.done.is_set()
    assert pending.error == "hardware fault"
    assert decoder.failed
    assert errors == ["hardware fault"]


def test_cuda_wrapper_reports_decode_failure():
    native = _FakeNativeDecoder()
    native.raise_error = "hardware fault"
    module, _created = _fake_cuda_module(native)
    errors: list[str] = []
    decoder = _CudaH264Decoder(
        4,
        4,
        lambda *_args: None,
        on_error=errors.append,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"bad-key", True)
        assert _wait_for(lambda: decoder.failed, timeout=2.0)
        assert decoder.error
        assert "hardware fault" in decoder.error
        assert errors
        assert "hardware fault" in errors[0]
    finally:
        decoder.close()
    assert native.closed


def test_receiver_uses_cuda_decoder_and_publishes_artifacts(cuda_module, tmp_path):
    width, height = 320, 240
    _scene, frames = _scene_frames(width, height, count=7)
    clip, access_units = _encode_scene(tmp_path, frames)
    ffmpeg = find_ffmpeg()
    assert ffmpeg
    ref_gray = _decode_reference(ffmpeg, clip, "gray", width, height)
    ref_bgr = _decode_reference(ffmpeg, clip, "bgr24", width, height)

    receiver = PhoneCameraReceiver(
        PhoneConfig(camera_enabled=True, camera_port=0),
        host="127.0.0.1",
        detection_width=160,
        inference_width=160,
        inference_height=0,
    )
    try:
        receiver.start()
        from websockets.sync.client import connect

        with connect(
            f"ws://127.0.0.1:{receiver.local_port}/camera",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "camera_welcome"
            connection.send(
                json.dumps(
                    {
                        "type": "camera_hello",
                        "width": width,
                        "height": height,
                        "fps": 120,
                        "codec": "h264",
                        "camera_id": "0",
                        "device": "CUDA Test",
                    }
                )
            )
            for index, (payload, keyframe) in enumerate(access_units):
                connection.send(
                    pack_camera_frame(
                        index,
                        index / 120.0,
                        width,
                        height,
                        payload,
                        keyframe,
                    )
                )
            # cuvid holds one access unit until the next packet arrives, so
            # the stream publishes len(access_units) - 1 frames without an
            # explicit flush. The trailing frame is drained by flush() on
            # shutdown.
            expected_frames = len(access_units) - 1
            frames_out = []
            last_sequence = 0
            for _ in range(expected_frames):
                frame = receiver.wait_frame(last_sequence, timeout=5.0)
                assert frame is not None
                last_sequence = frame.sequence
                frames_out.append(frame)
            assert len(frames_out) == expected_frames
            first = frames_out[0]
            assert first.image.shape == (height, width, 3)
            assert first.gray is not None and first.gray.shape == (height, width)
            assert first.detection_gray is not None
            assert first.detection_gray.shape == (120, 160)
            assert first.inference_rgb is not None
            assert first.inference_rgb.shape == (120, 160, 3)
            assert first.brightness == pytest.approx(
                float(ref_gray[0].mean()) / 255.0, abs=0.01
            )
            status = receiver.status()
            assert status["decoder"] == "cuda"
            assert status["cuda"] is True
            assert status["error"] == ""
            for frame_index, frame in enumerate(frames_out):
                gray_diff = np.abs(
                    frame.gray.astype(np.int16)
                    - ref_gray[frame_index].astype(np.int16)
                )
                assert gray_diff.max() <= 1
                image_diff = np.abs(
                    frame.image.astype(np.int16)
                    - ref_bgr[frame_index].astype(np.int16)
                )
                assert image_diff.mean() <= 2.0
    finally:
        receiver.stop()
    assert receiver.status()["decoder"] == ""


class _MarkerFakeNativeDecoder(_FakeNativeDecoder):
    """Fake native decoder with a valid marker result region."""

    plane_offsets = (0, 16, 32, 80, 92, 400)
    marker_offset = 256

    def __init__(self, payload: bytes | None = None):
        super().__init__(payload if payload is not None else bytes(400))
        self.retry_calls: list[bool] = []

    def decode(
        self,
        data: bytes,
        pts: int,
        keyframe: bool,
        *,
        color: bool = True,
        inference: bool = True,
        retry_allowed: bool = False,
        copy_gray: bool = True,
        pipeline: bool = False,
    ):
        self.retry_calls.append(bool(retry_allowed))
        return super().decode(
            data,
            pts,
            keyframe,
            color=color,
            inference=inference,
            retry_allowed=retry_allowed,
            copy_gray=copy_gray,
            pipeline=pipeline,
        )


def _marker_frame(
    ids: list[int],
    corners: np.ndarray | None = None,
    *,
    scale: float = 0.5,
    width: int = 2,
    height: int = 2,
    status: int = 0,
    overflow: int = 0,
) -> bytes:
    from openvrcardboard.phone_camera import (
        _MARKER_ENTRY_DTYPE,
        _MARKER_HEADER,
        _MARKER_MAGIC,
    )

    payload = bytearray(bytes(index % 256 for index in range(400)))
    payload[256 : 256 + _MARKER_HEADER.size] = _MARKER_HEADER.pack(
        _MARKER_MAGIC,
        status,
        overflow,
        len(ids),
        width,
        height,
        scale,
        *([0] * 9),
    )
    if ids:
        assert corners is not None
        records = np.zeros(len(ids), dtype=_MARKER_ENTRY_DTYPE)
        records["id"] = np.asarray(ids, dtype=np.int32)
        records["corners"] = np.asarray(corners, dtype=np.float32).reshape(
            len(ids), 8
        )
        records["refine_win"] = 3
        start = 256 + _MARKER_HEADER.size
        payload[start : start + records.nbytes] = records.tobytes()
    return bytes(payload)


def test_cuda_wrapper_parses_gpu_marker_results():
    corners = np.arange(2 * 4 * 2, dtype=np.float32).reshape(2, 4, 2) * 0.5
    native = _MarkerFakeNativeDecoder(_marker_frame([7, 5], corners))
    module, _created = _fake_cuda_module(native)
    received = []

    def on_frame(_image, _elapsed_ms, artifacts):
        received.append(artifacts)

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"marker-key", True)
        assert _wait_for(lambda: len(received) == 1)
        artifacts = received[0]
        assert artifacts.marker_ids is not None
        assert artifacts.marker_ids.dtype == np.int32
        assert artifacts.marker_ids.tolist() == [7, 5]
        assert artifacts.marker_corners is not None
        assert artifacts.marker_corners.shape == (2, 4, 2)
        np.testing.assert_allclose(artifacts.marker_corners, corners)
        assert artifacts.marker_scale == pytest.approx(0.5)
        assert artifacts.gray[0, 0] == 0
        assert decoder._marker_empty_count == 0
        assert native.retry_calls == [False]
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_ignores_malformed_marker_header():
    for payload in (
        _marker_frame([], scale=0.0),
        b"\x00" * 400,
        bytes(
            bytearray(_marker_frame([]))[:256]
            + b"\x00\x00\x00\x00"
            + bytes(bytearray(_marker_frame([]))[260:])
        ),
    ):
        native = _MarkerFakeNativeDecoder(payload)
        module, _created = _fake_cuda_module(native)
        received = []
        decoder = _CudaH264Decoder(
            4,
            4,
            lambda _image, _elapsed, artifacts: received.append(artifacts),
            detection_width=2,
            detection_height=2,
            inference_width=2,
            inference_height=2,
            cuda_module=module,
        )
        try:
            decoder.feed(b"marker-key", True)
            assert _wait_for(lambda: len(received) == 1)
            artifacts = received[0]
            assert artifacts.marker_ids is None
            assert artifacts.marker_corners is None
            assert artifacts.marker_scale is None
        finally:
            decoder.close()


def test_cuda_wrapper_retry_cadence_tracks_empty_marker_frames():
    native = _MarkerFakeNativeDecoder(_marker_frame([]))
    module, _created = _fake_cuda_module(native)
    received = []
    decoder = _CudaH264Decoder(
        4,
        4,
        lambda _image, _elapsed, artifacts: received.append(artifacts),
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        for index in range(6):
            decoder.feed(f"frame-{index}".encode(), index == 0)
            assert _wait_for(lambda: len(received) == index + 1)
        assert native.retry_calls == [False, False, True, False, False, True]
        decoder.reset_stream()
        decoder.feed(b"fresh-key", True)
        assert _wait_for(lambda: len(received) == 7)
        assert native.retry_calls[-1] is False

        # A non-empty GPU result resets the empty-frame cadence.
        corners = np.zeros((1, 4, 2), dtype=np.float32)
        native.payload = bytearray(_marker_frame([7], corners))
        for index in range(3):
            decoder.feed(f"present-{index}".encode(), False)
            assert _wait_for(lambda: len(received) == index + 8)
        assert native.retry_calls[-3:] == [False, False, False]
        assert decoder._marker_empty_count == 0
    finally:
        decoder.close()


def test_prepare_gpu_markers_scales_filters_and_refines():
    import cv2

    from openvrcardboard.markers import BoardTracker

    tracker = BoardTracker.__new__(BoardTracker)
    tracker._marker_to_board = {0: "left", 5: "hmd"}
    calls = []

    def corner_subpix(gray, flat, win, zero_zone, criteria):
        calls.append((gray, flat.copy(), win, zero_zone, criteria))
        return flat + np.float32(0.25)

    fake_cv2 = SimpleNamespace(
        TERM_CRITERIA_EPS=cv2.TERM_CRITERIA_EPS,
        TERM_CRITERIA_MAX_ITER=cv2.TERM_CRITERIA_MAX_ITER,
        cornerSubPix=corner_subpix,
    )
    gray = np.zeros((40, 40), dtype=np.uint8)
    corners = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2) + 10.0
    ids = np.array([[99], [5], [0]], dtype=np.int32)
    kept, kept_ids = tracker._prepare_gpu_markers(
        fake_cv2, gray, ids, corners, 0.5
    )
    assert kept_ids.tolist() == [[5], [0]]
    assert len(calls) == 1
    call_gray, flat, win, zero_zone, criteria = calls[0]
    assert call_gray is gray
    assert win == (3, 3)
    assert zero_zone == (-1, -1)
    assert criteria == (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        20,
        0.05,
    )
    expected = (
        np.concatenate([corners[1] / 0.5, corners[2] / 0.5], axis=0)
        .astype(np.float32)
        .reshape(-1, 1, 2)
    )
    np.testing.assert_allclose(flat, expected)
    refined = (expected + np.float32(0.25)).reshape(-1, 4, 2)
    assert len(kept) == 2
    for index, row in enumerate(refined):
        np.testing.assert_allclose(kept[index], row)

    # Full-resolution results are already refined and need no extra pass.
    calls.clear()
    kept_full, ids_full = tracker._prepare_gpu_markers(
        fake_cv2, gray, np.array([[5]], dtype=np.int32), corners[1:2], 1.0
    )
    assert calls == []
    assert ids_full.tolist() == [[5]]
    np.testing.assert_allclose(kept_full[0], corners[1])

    with pytest.raises(ValueError):
        tracker._prepare_gpu_markers(
            fake_cv2, gray, np.array([[5], [0]], dtype=np.int32),
            corners[1:2], 0.5,
        )
    with pytest.raises(ValueError):
        tracker._prepare_gpu_markers(
            fake_cv2, gray, np.array([[5]], dtype=np.int32), corners[1:2],
            float("nan"),
        )
    nonfinite = corners[1:2].copy()
    nonfinite[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        tracker._prepare_gpu_markers(
            fake_cv2, gray, np.array([[5]], dtype=np.int32), nonfinite, 1.0,
        )


def test_prepare_detection_trusts_empty_gpu_result_and_falls_back_when_malformed():
    import cv2

    from openvrcardboard.markers import BoardTracker

    tracker = BoardTracker.__new__(BoardTracker)
    tracker.model = SimpleNamespace(scaled=lambda _width, _height: "scaled")
    tracker.detection_width = 0
    tracker.detector = None
    tracker._load_cv2 = lambda: cv2
    tracker._marker_to_board = {0: "left"}
    cpu_calls = []

    def fake_detect(*_args, **_kwargs):
        cpu_calls.append(True)
        return [], None

    tracker._detect_corners = fake_detect
    gray = np.zeros((16, 16), dtype=np.uint8)

    # A valid empty GPU result is authoritative: do not rerun on the CPU.
    prepared = tracker._prepare_detection(
        None,
        gray=gray,
        marker_ids=np.empty((0,), dtype=np.int32),
        marker_corners=np.empty((0, 4, 2), dtype=np.float32),
        marker_scale=0.5,
    )
    assert prepared is not None
    assert prepared.corners == []
    assert prepared.ids is None
    assert cpu_calls == []

    # Malformed GPU data falls back to the CPU detector.
    for marker_ids, marker_corners, marker_scale in (
        (
            np.array([0], dtype=np.int32),
            np.zeros((1, 4, 2), dtype=np.float32),
            0.0,
        ),
        (
            np.array([0, 1], dtype=np.int32),
            np.zeros((1, 4, 2), dtype=np.float32),
            0.5,
        ),
        (
            np.array([0], dtype=np.int32),
            None,
            0.5,
        ),
    ):
        cpu_calls.clear()
        prepared = tracker._prepare_detection(
            None,
            gray=gray,
            marker_ids=marker_ids,
            marker_corners=marker_corners,
            marker_scale=marker_scale,
        )
        assert prepared is not None
        assert cpu_calls == [True]


def _decode_access_units_with_markers(
    cuda_module,
    access_units,
    width: int,
    height: int,
    det_width: int = 0,
    det_height: int = 0,
    retry_allowed: bool = False,
):
    decoder = cuda_module.CudaDecoder(
        width, height, det_width, det_height, 0, 0
    )
    offsets = tuple(int(value) for value in decoder.plane_offsets)
    marker_offset = int(decoder.marker_offset)
    outputs = []
    try:
        for index, (payload, keyframe) in enumerate(access_units):
            for buffer, brightness, pts in decoder.decode(
                payload,
                index,
                keyframe,
                retry_allowed=retry_allowed,
            ):
                outputs.append((bytes(buffer), brightness, pts))
        for buffer, brightness, pts in decoder.flush():
            outputs.append((bytes(buffer), brightness, pts))
    finally:
        decoder.close()
    return offsets, marker_offset, outputs


def _parse_marker_region(raw_bytes: bytes, marker_offset: int):
    from openvrcardboard.phone_camera import (
        _MARKER_ENTRY_DTYPE,
        _MARKER_HEADER,
        _MARKER_MAGIC,
    )

    (
        magic,
        status,
        overflow,
        count,
        width,
        height,
        scale,
        *reserved,
    ) = _MARKER_HEADER.unpack_from(raw_bytes, marker_offset)
    assert magic == _MARKER_MAGIC
    assert status == 0
    assert all(value == 0 for value in reserved)
    entry_offset = marker_offset + _MARKER_HEADER.size
    if count:
        records = np.frombuffer(
            raw_bytes,
            dtype=_MARKER_ENTRY_DTYPE,
            count=count,
            offset=entry_offset,
        )
        ids = records["id"].astype(np.int32).copy()
        corners = records["corners"].reshape(count, 4, 2).astype(
            np.float32
        ).copy()
    else:
        ids = np.empty((0,), dtype=np.int32)
        corners = np.empty((0, 4, 2), dtype=np.float32)
    return ids, corners, scale, width, height, overflow


def test_cuda_marker_kernel_handles_rejected_four_point_contours(
    cuda_module, tmp_path
):
    """Warp lanes stay converged when a 4-point contour fails filtering.

    A thin dark rectangle simplifies to four RDP vertices but violates the
    minimum corner distance.  The candidate rejection must not let lane 0 skip
    the trailing warp barrier, which used to deadlock on detailed camera frames.
    """
    width, height = 320, 240
    frame = np.full((height, width, 3), 245, dtype=np.uint8)
    frame[100:105, 20:280] = 10
    clip, _access = _encode_scene(tmp_path, [frame], lossless=True)
    decoder = cuda_module.CudaDecoder(width, height, 0, 0, 0, 0)
    try:
        marker_offset = int(decoder.marker_offset)
        outputs = []
        for index, (payload, keyframe) in enumerate(
            _access_units(clip.read_bytes())
        ):
            for buffer, _brightness, _pts in decoder.decode(
                payload,
                index,
                keyframe,
                color=False,
                inference=False,
            ):
                outputs.append(bytes(buffer))
        for buffer, _brightness, _pts in decoder.flush():
            outputs.append(bytes(buffer))
    finally:
        decoder.close()
    assert len(outputs) == 1
    header = struct.Struct("<Iiiiiif9i").unpack_from(
        outputs[0], marker_offset
    )
    assert header[0] == 0x4D4B5254
    assert header[3] == 0
    assert header[4:6] == (width, height)


def test_cuda_marker_pipeline_matches_opencv_and_retries_full_resolution(
    cuda_module, tmp_path
):
    import cv2

    from openvrcardboard.aruco import get_dictionary

    width, height = 640, 480
    det_width, det_height = 80, 60
    config = AppConfig()
    _scene, frames = _scene_frames(width, height, count=3)
    clip, access_units = _encode_scene(tmp_path, frames)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshWinSizeStep = 20
    params.minMarkerPerimeterRate = 0.012
    params.maxMarkerPerimeterRate = 4.0
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    params.polygonalApproxAccuracyRate = 0.04
    params.minOtsuStdDev = 3.0
    params.perspectiveRemovePixelPerCell = 4
    params.perspectiveRemoveIgnoredMarginPerCell = 0.13
    detector = cv2.aruco.ArucoDetector(
        get_dictionary(cv2, config.camera.dictionary), params
    )

    offsets, marker_offset, full_outputs = (
        _decode_access_units_with_markers(
            cuda_module, access_units, width, height
        )
    )
    assert len(full_outputs) == len(frames)
    off_gray, off_det, off_bgr, off_inf, off_stats, total_bytes = offsets
    assert 0 <= off_gray <= off_det <= off_bgr <= off_inf <= off_stats
    assert off_stats < marker_offset < total_bytes
    assert marker_offset + 64 <= total_bytes
    full_markers = []
    for index, (raw_bytes, _brightness, _pts) in enumerate(full_outputs):
        ids, corners, scale, marker_width, marker_height, overflow = (
            _parse_marker_region(raw_bytes, marker_offset)
        )
        assert scale == pytest.approx(1.0)
        assert (marker_width, marker_height) == (width, height)
        assert overflow == 0
        raw = np.frombuffer(raw_bytes, dtype=np.uint8)
        gray = raw[off_gray : off_gray + width * height].reshape(
            height, width
        )
        cpu_corners, cpu_ids, _ = detector.detectMarkers(gray)
        assert cpu_ids is not None
        expected_ids = sorted(int(value) for value in cpu_ids.reshape(-1))
        assert ids.tolist() == expected_ids
        by_id = {
            int(cpu_ids[item]): np.asarray(cpu_corners[item]).reshape(4, 2)
            for item in range(len(cpu_ids))
        }
        for corner, marker_id in zip(corners, ids):
            difference = np.abs(
                corner.astype(np.float64) - by_id[int(marker_id)]
            ).max()
            assert difference <= 0.1
        full_markers.append((ids, corners))

    # Without retry, the 80x60 detection plane is too small for the markers.
    _, marker_offset, small_outputs = _decode_access_units_with_markers(
        cuda_module,
        access_units,
        width,
        height,
        det_width,
        det_height,
        retry_allowed=False,
    )
    assert len(small_outputs) == len(frames)
    for raw_bytes, _brightness, _pts in small_outputs:
        ids, corners, scale, marker_width, marker_height, _overflow = (
            _parse_marker_region(raw_bytes, marker_offset)
        )
        assert ids.size == 0 and corners.shape == (0, 4, 2)
        assert scale == pytest.approx(det_width / width)
        assert (marker_width, marker_height) == (det_width, det_height)

    # Retry runs the detector on the full-resolution gray plane and reports
    # full-resolution dimensions and scale. Flush() deliberately disables the
    # retry so the trailing frame stays on the analysis plane.
    _, marker_offset, retry_outputs = _decode_access_units_with_markers(
        cuda_module,
        access_units,
        width,
        height,
        det_width,
        det_height,
        retry_allowed=True,
    )
    assert len(retry_outputs) == len(frames)
    for index in range(len(frames) - 1):
        raw_bytes, _brightness, _pts = retry_outputs[index]
        ids, corners, scale, marker_width, marker_height, _overflow = (
            _parse_marker_region(raw_bytes, marker_offset)
        )
        assert scale == pytest.approx(1.0)
        assert (marker_width, marker_height) == (width, height)
        expected_ids, expected_corners = full_markers[index]
        assert ids.tolist() == expected_ids.tolist()
        np.testing.assert_allclose(corners, expected_corners, atol=0.1)
    trailing = retry_outputs[-1][0]
    ids, corners, scale, marker_width, marker_height, _overflow = (
        _parse_marker_region(trailing, marker_offset)
    )
    assert ids.size == 0 and corners.shape == (0, 4, 2)
    assert scale == pytest.approx(det_width / width)
    assert (marker_width, marker_height) == (det_width, det_height)


def test_cuda_adaptive_marker_windows_keep_small_marker_parity(
    cuda_module, tmp_path
):
    """Extra adaptive windows must not change standard window 3/23 results.

    Passing a large marker size forces the geometric ladder beyond 23 px at a
    small image size, while the rendered markers are still only a few pixels
    wide.  The GPU must keep OpenCV's default 3/23 semantics for those small
    markers (no extra near-border artifacts) and match CPU marker-for-marker.
    """
    import cv2

    from openvrcardboard.aruco import get_dictionary

    width, height = 640, 480
    config = AppConfig()
    _scene, frames = _scene_frames(width, height, count=2)
    _clip, access_units = _encode_scene(tmp_path, frames)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshWinSizeStep = 20
    params.minMarkerPerimeterRate = 0.012
    params.maxMarkerPerimeterRate = 4.0
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    params.polygonalApproxAccuracyRate = 0.04
    params.minOtsuStdDev = 3.0
    params.perspectiveRemovePixelPerCell = 4
    params.perspectiveRemoveIgnoredMarginPerCell = 0.13
    detector = cv2.aruco.ArucoDetector(
        get_dictionary(cv2, config.camera.dictionary), params
    )
    decoder = cuda_module.CudaDecoder(
        width,
        height,
        0,
        0,
        0,
        0,
        marker_size=3.0,
        horizontal_fov_deg=60.0,
    )
    marker_offset = int(decoder.marker_offset)
    outputs = []
    try:
        for index, (payload, keyframe) in enumerate(access_units):
            for buffer, _brightness, _pts in decoder.decode(
                payload,
                index,
                keyframe,
                color=False,
                inference=False,
            ):
                outputs.append(bytes(buffer))
        for buffer, _brightness, _pts in decoder.flush():
            outputs.append(bytes(buffer))
    finally:
        decoder.close()
    assert len(outputs) == len(frames)
    for raw_bytes, frame in zip(outputs, frames):
        ids, corners, scale, marker_width, marker_height, overflow = (
            _parse_marker_region(raw_bytes, marker_offset)
        )
        assert scale == pytest.approx(1.0)
        assert (marker_width, marker_height) == (width, height)
        assert overflow == 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cpu_corners, cpu_ids, _ = detector.detectMarkers(gray)
        assert cpu_ids is not None
        expected_ids = sorted(int(value) for value in cpu_ids.reshape(-1))
        assert ids.tolist() == expected_ids
        by_id = {
            int(cpu_ids[item]): np.asarray(cpu_corners[item]).reshape(4, 2)
            for item in range(len(cpu_ids))
        }
        for corner, marker_id in zip(corners, ids):
            difference = np.abs(
                corner.astype(np.float64) - by_id[int(marker_id)]
            ).max()
            assert difference <= 0.1


def test_cuda_skips_gray_copy_for_valid_full_resolution_markers(
    cuda_module, tmp_path
):
    width, height = 320, 240
    _scene, frames = _scene_frames(width, height, count=3)
    _clip, access_units = _encode_scene(tmp_path, frames)

    def decode_first(copy_gray: bool, det_width: int = 0, det_height: int = 0):
        decoder = cuda_module.CudaDecoder(
            width, height, det_width, det_height, 0, 0
        )
        marker_offset = int(decoder.marker_offset)
        outputs = []
        try:
            for index, (payload, keyframe) in enumerate(access_units[:2]):
                for buffer, _brightness, pts in decoder.decode(
                    payload,
                    index,
                    keyframe,
                    color=False,
                    inference=False,
                    copy_gray=copy_gray,
                ):
                    outputs.append((bytes(buffer), marker_offset))
        finally:
            decoder.close()
        assert outputs
        return outputs[0]

    copied_raw, copied_marker_offset = decode_first(True)
    skipped_raw, skipped_marker_offset = decode_first(False)
    copied_header = struct.Struct("<Iiiiiif9i").unpack_from(
        copied_raw, copied_marker_offset
    )
    skipped_header = struct.Struct("<Iiiiiif9i").unpack_from(
        skipped_raw, skipped_marker_offset
    )
    assert copied_header[0] == skipped_header[0] == 0x4D4B5254
    assert all(value == 0 for value in copied_header[7:])
    assert skipped_header[7] == 1
    assert skipped_header[8:] == (0,) * 8
    assert skipped_header[3:7] == copied_header[3:7]
    count = skipped_header[3]
    entry_bytes = count * 40
    copied_entries = copied_raw[
        copied_marker_offset + 64 : copied_marker_offset + 64 + entry_bytes
    ]
    skipped_entries = skipped_raw[
        skipped_marker_offset + 64 : skipped_marker_offset + 64 + entry_bytes
    ]
    assert copied_entries == skipped_entries

    # Downscaled analysis keeps the gray plane so CPU fallback/refinement can
    # use it even when copy_gray=False is requested.
    downscaled_raw, downscaled_offset = decode_first(
        False, width // 2, height // 2
    )
    downscaled_header = struct.Struct("<Iiiiiif9i").unpack_from(
        downscaled_raw, downscaled_offset
    )
    assert downscaled_header[6] == pytest.approx(0.5)
    assert all(value == 0 for value in downscaled_header[7:])


def test_cuda_wrapper_skip_gray_flag_hides_stale_gray_plane():
    corners = np.arange(4 * 2, dtype=np.float32).reshape(1, 4, 2) * 0.5
    payload = bytearray(_marker_frame([7], corners, scale=1.0))
    struct.pack_into("<i", payload, 256 + 28, 1)
    native = _MarkerFakeNativeDecoder(bytes(payload))
    copy_gray_calls = []

    def decode(
        data,
        pts,
        keyframe,
        *,
        color=True,
        inference=True,
        retry_allowed=False,
        copy_gray=True,
        pipeline=False,
    ):
        copy_gray_calls.append(bool(copy_gray))
        return _FakeNativeDecoder.decode(
            native,
            data,
            pts,
            keyframe,
            color=color,
            inference=inference,
            retry_allowed=retry_allowed,
            copy_gray=copy_gray,
            pipeline=pipeline,
        )

    native.decode = decode  # type: ignore[method-assign]
    module, _created = _fake_cuda_module(native)
    received = []
    decoder = _CudaH264Decoder(
        4,
        4,
        lambda _image, _elapsed, artifacts: received.append(artifacts),
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
        copy_gray=False,
    )
    try:
        decoder.feed(b"marker-key", True)
        assert _wait_for(lambda: len(received) == 1)
        artifacts = received[0]
        assert copy_gray_calls == [False]
        assert artifacts.gray is None
        assert artifacts.marker_ids is not None
        assert artifacts.marker_ids.tolist() == [7]
        assert artifacts.marker_scale == pytest.approx(1.0)
        assert (artifacts.width, artifacts.height) == (4, 4)
    finally:
        decoder.close()


def test_prepare_detection_accepts_full_res_gpu_markers_without_gray():
    import cv2

    from openvrcardboard.markers import BoardTracker

    tracker = BoardTracker.__new__(BoardTracker)
    tracker.model = SimpleNamespace(
        scaled=lambda width, height: (int(width), int(height))
    )
    tracker.detection_width = 0
    tracker.detector = None
    tracker._load_cv2 = lambda: cv2
    tracker._marker_to_board = {0: "left"}
    corners = np.array(
        [[[1.0, 2.0], [9.0, 2.0], [9.0, 10.0], [1.0, 10.0]]],
        dtype=np.float32,
    )
    prepared = tracker._prepare_detection(
        None,
        gray=None,
        marker_ids=np.array([0], dtype=np.int32),
        marker_corners=corners,
        marker_scale=1.0,
        width=16,
        height=12,
    )
    assert prepared is not None and not prepared.failed
    assert prepared.model == (16, 12)
    assert prepared.ids is not None and prepared.ids.tolist() == [[0]]
    assert len(prepared.corners) == 1
    np.testing.assert_allclose(prepared.corners[0], corners[0])

    # Downscaled markers need the full-resolution gray plane for refinement.
    downscaled = tracker._prepare_detection(
        None,
        gray=None,
        marker_ids=np.array([0], dtype=np.int32),
        marker_corners=corners,
        marker_scale=0.5,
        width=16,
        height=12,
    )
    assert downscaled is not None and downscaled.failed
    assert "gray plane is unavailable" in downscaled.error


class _FlaggedBuffer(bytearray):
    """Pinned-buffer test double carrying per-launch plane metadata."""

    def __init__(self, payload: bytes, has_color: bool, has_inference: bool):
        super().__init__(payload)
        self.has_color = bool(has_color)
        self.has_inference = bool(has_inference)


class _PipelineFakeNativeDecoder:
    """Native-decoder test double with one-frame pipeline semantics."""

    width = 4
    height = 4
    plane_offsets = (0, 16, 32, 80, 92, 156)
    marker_offset = 92

    def __init__(self):
        self.closed = False
        self.failed = False
        self.pending = None
        self.calls: list[tuple[bytes, int, bool, bool, bool, bool]] = []
        self.flush_pending_calls = 0
        self.flush_calls = 0

    @staticmethod
    def _result(pts: int, color: bool, inference: bool):
        payload = bytes(index % 256 for index in range(156))
        return (
            _FlaggedBuffer(payload, color, inference),
            float(pts),
            int(pts),
        )

    def decode(
        self,
        data: bytes,
        pts: int,
        keyframe: bool,
        *,
        color: bool = True,
        inference: bool = True,
        retry_allowed: bool = False,
        copy_gray: bool = True,
        pipeline: bool = False,
    ):
        self.calls.append(
            (
                bytes(data),
                int(pts),
                bool(keyframe),
                bool(color),
                bool(inference),
                bool(pipeline),
            )
        )
        if pipeline:
            results = []
            if self.pending is not None:
                results.append(self.pending)
                self.pending = None
            self.pending = self._result(int(pts), bool(color), bool(inference))
            return results
        return [self._result(int(pts), bool(color), bool(inference))]

    def flush_pending(self):
        self.flush_pending_calls += 1
        if self.pending is None:
            return []
        result = self.pending
        self.pending = None
        return [result]

    def flush(self):
        self.flush_calls += 1
        if self.pending is None:
            return []
        result = self.pending
        self.pending = None
        return [result]

    def close(self):
        self.closed = True


def test_cuda_wrapper_pipeline_forwards_capture_timestamps(monkeypatch):
    from openvrcardboard import phone_camera

    monkeypatch.setattr(phone_camera, "_PIPELINE_IDLE_FLUSH_S", 5.0)
    native = _PipelineFakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    received = []

    def on_frame(*_args):
        raise AssertionError("timestamped callback should be preferred")

    def on_frame_timestamped(_image, _elapsed_ms, _artifacts, capture_time):
        received.append(capture_time)

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        on_frame_timestamped=on_frame_timestamped,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"frame-0", True, 10.25)
        assert _wait_for(lambda: len(native.calls) == 1)
        assert received == []
        decoder.feed(b"frame-1", False, 10.333333)
        assert _wait_for(lambda: len(received) == 1)
        assert received == [pytest.approx(10.25)]
        assert decoder.flush(timeout=2.0) == 1
        assert received == [pytest.approx(10.25), pytest.approx(10.333333)]
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_can_publish_each_frame_without_pending_hold():
    native = _PipelineFakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    received = []

    decoder = _CudaH264Decoder(
        4,
        4,
        lambda _image, _elapsed, artifacts: received.append(artifacts),
        pipeline_decode=False,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"frame-0", True)
        assert _wait_for(lambda: len(received) == 1)
        assert native.calls[0][5] is False
        assert native.flush_pending_calls == 0
        decoder.feed(b"frame-1", False)
        assert _wait_for(lambda: len(received) == 2)
        assert [artifacts.brightness for artifacts in received] == [
            pytest.approx(0.0),
            pytest.approx(1.0),
        ]
        assert native.flush_pending_calls == 0
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_pipeline_holds_frame_until_explicit_flush(monkeypatch):
    from openvrcardboard import phone_camera

    monkeypatch.setattr(phone_camera, "_PIPELINE_IDLE_FLUSH_S", 5.0)
    native = _PipelineFakeNativeDecoder()
    module, created = _fake_cuda_module(native)
    received = []

    def on_frame(image, _elapsed_ms, artifacts):
        received.append((image, artifacts))

    decoder = _CudaH264Decoder(
        4,
        4,
        on_frame,
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"frame-0", True)
        assert _wait_for(lambda: len(native.calls) == 1)
        assert native.calls[0][3:] == (True, True, True)
        time.sleep(0.05)
        assert received == []

        decoder.feed(b"frame-1", False)
        assert _wait_for(lambda: len(received) == 1)
        # The frame launched by the first decode is published when the second
        # access unit is submitted; the newest frame stays pending.
        assert received[0][1].brightness == pytest.approx(0.0)
        assert len(native.calls) == 2
        assert native.calls[1][5] is True
        assert native.flush_pending_calls == 0

        assert decoder.flush(timeout=2.0) == 1
        assert [artifacts.brightness for _image, artifacts in received] == [
            pytest.approx(0.0),
            pytest.approx(1.0),
        ]
        assert native.flush_pending_calls == 1
        assert native.flush_calls == 1
        assert created == [native]
        assert decoder.frames == 2
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_pipeline_idle_flush_publishes_held_frame():
    from openvrcardboard import phone_camera

    assert phone_camera._PIPELINE_IDLE_FLUSH_S == pytest.approx(0.05)
    native = _PipelineFakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    received = []

    decoder = _CudaH264Decoder(
        4,
        4,
        lambda _image, _elapsed, artifacts: received.append(artifacts),
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        started = time.monotonic()
        decoder.feed(b"frame-0", True)
        assert _wait_for(lambda: len(received) == 1)
        elapsed = time.monotonic() - started
        assert elapsed >= phone_camera._PIPELINE_IDLE_FLUSH_S * 0.5
        assert elapsed < 2.0
        assert received[0].brightness == pytest.approx(0.0)
        assert native.flush_pending_calls == 1
        assert native.flush_calls == 0
        # No stale buffered frame remains after the idle flush.
        assert decoder.flush(timeout=0.5) == 0
        assert native.flush_calls == 1
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_pipeline_uses_launch_plane_flags_for_delayed_frames(
    monkeypatch,
):
    from openvrcardboard import phone_camera

    monkeypatch.setattr(phone_camera, "_PIPELINE_IDLE_FLUSH_S", 5.0)
    native = _PipelineFakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    received = []

    decoder = _CudaH264Decoder(
        4,
        4,
        lambda _image, _elapsed, artifacts: received.append(artifacts),
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
        color_fps=0.5,
        inference_fps=-1.0,
    )
    try:
        decoder.feed(b"frame-0", True)
        assert _wait_for(lambda: len(native.calls) == 1)
        # First frame: BGR due, inference disabled.
        assert native.calls[0][3:] == (True, False, True)

        decoder.feed(b"frame-1", False)
        assert _wait_for(lambda: len(native.calls) == 2)
        # Second frame: cadence suppresses BGR; inference stays disabled.
        assert native.calls[1][3:] == (False, False, True)

        # Frame 0 is finalized while frame 1's (color=False, inference=False)
        # flags are current, but it was launched with color=True. Its buffer
        # metadata must decide which planes exist.
        assert _wait_for(lambda: len(received) == 1)
        first = received[0]
        assert first.image is not None
        assert first.inference_rgb is None
        assert first.gray is not None

        # Frame 1 is finalized by flush() which asks for all planes; its
        # launch-time metadata must still suppress the omitted planes.
        assert decoder.flush(timeout=2.0) == 1
        assert len(received) == 2
        second = received[1]
        assert second.image is None
        assert second.inference_rgb is None
        assert second.gray is not None
    finally:
        decoder.close()
    assert native.closed


def test_cuda_wrapper_pipeline_reset_stream_discards_held_frame(monkeypatch):
    from openvrcardboard import phone_camera

    monkeypatch.setattr(phone_camera, "_PIPELINE_IDLE_FLUSH_S", 0.05)
    native = _PipelineFakeNativeDecoder()
    module, _created = _fake_cuda_module(native)
    received = []

    decoder = _CudaH264Decoder(
        4,
        4,
        lambda _image, _elapsed, artifacts: received.append(artifacts),
        detection_width=2,
        detection_height=2,
        inference_width=2,
        inference_height=2,
        cuda_module=module,
    )
    try:
        decoder.feed(b"old-key", True)
        assert _wait_for(lambda: len(native.calls) == 1)
        decoder.reset_stream()
        # The old generation's held frame is finalized by the idle flush but
        # must never be published.
        assert _wait_for(lambda: native.flush_pending_calls == 1)
        time.sleep(0.1)
        assert received == []

        decoder.feed(b"new-key", True)
        assert _wait_for(lambda: len(received) == 1)
        # The new generation's first frame is published with its own pts.
        assert received[0].brightness == pytest.approx(1.0)
        assert decoder.frames == 1
    finally:
        decoder.close()
    assert native.closed


def test_cuda_native_pipeline_overlaps_and_flushes(cuda_module, tmp_path):
    width, height = 320, 240
    _scene, frames = _scene_frames(width, height, count=6)
    _clip, access_units = _encode_scene(tmp_path, frames)
    total = len(access_units)
    assert total >= 4
    decoder = cuda_module.CudaDecoder(
        width, height, 0, 0, width // 4, height // 4
    )
    outputs: list[int] = []
    flags: list[tuple[int, bool, bool]] = []

    def collect(results):
        for raw_buffer, _brightness, pts in results:
            outputs.append(int(pts))
            flags.append(
                (
                    int(pts),
                    bool(raw_buffer.has_color),
                    bool(raw_buffer.has_inference),
                )
            )

    try:
        for index, (payload, keyframe) in enumerate(access_units):
            collect(
                decoder.decode(
                    payload,
                    index,
                    keyframe,
                    color=index % 2 == 0,
                    inference=index % 3 == 0,
                    pipeline=True,
                )
            )
        # One decoded frame is held for marker/preprocessing overlap with the
        # next packet, so two frames remain unpublished before the flush.
        assert outputs == list(range(total - 2))
        pending = decoder.flush_pending()
        assert len(pending) == 1
        collect(pending)
        assert outputs[-1] == total - 2
        flushed = decoder.flush()
        assert len(flushed) == 1
        collect(flushed)
        assert outputs[-1] == total - 1
    finally:
        decoder.close()

    assert outputs == list(range(total))
    for pts, has_color, has_inference in flags:
        if pts == total - 1:
            # The implicit flush launches the final frame with all planes.
            expected_color = True
            expected_inference = True
        else:
            launch_call = pts + 1
            expected_color = launch_call % 2 == 0
            expected_inference = launch_call % 3 == 0
        assert has_color is expected_color
        assert has_inference is expected_inference


def test_cuda_render_i420_compositor_layouts_and_pixel_formats(cuda_module):
    width = 32
    height = 32
    eye_w = 16
    eye_h = 16
    red = np.zeros((height, width, 4), dtype=np.uint8)
    red[:, :, 0] = 255
    red[:, :, 3] = 255
    green = np.zeros((height, width, 4), dtype=np.uint8)
    green[:, :, 1] = 255
    green[:, :, 3] = 255

    def render(
        left,
        right,
        layout,
        out_w,
        out_h,
        pixel_format=0,
        src_width=width,
        src_height=height,
    ):
        out = np.empty(out_w * out_h * 3 // 2, dtype=np.uint8)
        cuda_module.render_i420(
            left,
            right,
            src_width,
            src_height,
            pixel_format,
            layout,
            eye_w,
            eye_h,
            out,
        )
        return out

    mono = render(red, green, 0, eye_w, eye_h)
    y_plane, uv = np.split(mono, [eye_w * eye_h])
    u_plane, v_plane = np.split(uv, [uv.size // 2])
    assert np.all(y_plane == 82)
    assert np.all(u_plane == 90)
    assert np.all(v_plane == 240)

    sbs = render(red, green, 1, eye_w * 2, eye_h)
    y_plane, uv = np.split(sbs, [eye_w * 2 * eye_h])
    y_plane = y_plane.reshape(eye_h, eye_w * 2)
    assert np.all(y_plane[:, :eye_w] == 82)
    assert np.all(y_plane[:, eye_w:] == 144)
    u_plane, v_plane = np.split(uv, [uv.size // 2])
    u_plane = u_plane.reshape(eye_h // 2, eye_w)
    v_plane = v_plane.reshape(eye_h // 2, eye_w)
    assert np.all(u_plane[:, : eye_w // 2] == 90)
    assert np.all(u_plane[:, eye_w // 2 :] == 54)
    assert np.all(v_plane[:, : eye_w // 2] == 240)
    assert np.all(v_plane[:, eye_w // 2 :] == 34)

    top_bottom = render(red, green, 2, eye_w, eye_h * 2)
    y_plane, uv = np.split(top_bottom, [eye_w * eye_h * 2])
    y_plane = y_plane.reshape(eye_h * 2, eye_w)
    assert np.all(y_plane[:eye_h] == 82)
    assert np.all(y_plane[eye_h:] == 144)
    u_plane, v_plane = np.split(uv, [uv.size // 2])
    u_plane = u_plane.reshape(eye_h, eye_w // 2)
    v_plane = v_plane.reshape(eye_h, eye_w // 2)
    assert np.all(u_plane[: eye_h // 2] == 90)
    assert np.all(u_plane[eye_h // 2 :] == 54)
    assert np.all(v_plane[: eye_h // 2] == 240)
    assert np.all(v_plane[eye_h // 2 :] == 34)

    bgra_red = np.zeros((height, width, 4), dtype=np.uint8)
    bgra_red[:, :, 2] = 255
    bgra_red[:, :, 3] = 255
    bgra = render(bgra_red, bgra_red, 0, eye_w, eye_h, pixel_format=1)
    assert np.array_equal(bgra, mono)

    letterbox_source = np.zeros((16, width, 4), dtype=np.uint8)
    letterbox_source[:, :, 0] = 255
    letterbox_source[:, :, 3] = 255
    letterboxed = render(
        letterbox_source,
        letterbox_source,
        0,
        eye_w,
        eye_h,
        src_height=16,
    )
    y_plane, uv = np.split(letterboxed, [eye_w * eye_h])
    y_plane = y_plane.reshape(eye_h, eye_w)
    # 16x32 source aspect-fits into 16x8 rows centered in 16x16.
    assert np.all(y_plane[:4] == 16)
    assert np.all(y_plane[4:12] == 82)
    assert np.all(y_plane[12:] == 16)
    u_plane, v_plane = np.split(uv, [uv.size // 2])
    u_plane = u_plane.reshape(eye_h // 2, eye_w // 2)
    v_plane = v_plane.reshape(eye_h // 2, eye_w // 2)
    assert np.all(u_plane[:2] == 128)
    assert np.all(u_plane[2:6] == 90)
    assert np.all(u_plane[6:] == 128)
    assert np.all(v_plane[:2] == 128)
    assert np.all(v_plane[2:6] == 240)
    assert np.all(v_plane[6:] == 128)

    with pytest.raises(ValueError, match="even"):
        out = np.empty(15 * 16 * 3 // 2, dtype=np.uint8)
        cuda_module.render_i420(red, red, width, height, 0, 0, 15, 16, out)
