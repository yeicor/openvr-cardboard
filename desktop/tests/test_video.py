import io
import json
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageOps

from openvrcardboard.config import PhoneConfig
from openvrcardboard.openxr import CaptureFrame
from openvrcardboard.protocol import (
    VideoLayout,
    pack_video_frame,
    unpack_video_frame_details,
)
from openvrcardboard.video import (
    CameraSource,
    EncodedFrame,
    OpenXRCaptureSource,
    ScreenSource,
    SteamVRFrameSource,
    TestPatternSource,
    VideoSource,
    VideoSourceError,
    _fit,
    compose_image,
    create_source,
    encode_jpeg,
    frame_dimensions,
    steamvr_frame_ring_path,
)
from openvrcardboard.video_server import VideoStreamServer


class FakeCapture:
    """Minimal stand-in for OpenXRCaptureServer.latest()."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.calls = 0

    def latest(self, after_sequence=None, timeout=2.0):
        if not self.frames:
            return None
        if after_sequence is None:
            self.calls += 1
            return self.frames[0]
        self.calls += 1
        if self.calls > 200:
            return None
        base = self.frames[self.calls % len(self.frames)]
        return CaptureFrame(
            sequence=(after_sequence or 0) + 1,
            timestamp=time.monotonic(),
            width=base.width,
            height=base.height,
            jpeg=base.jpeg,
        )


def _sbs_frame(eye_width=160, eye_height=90, sequence=1):
    image = TestPatternSource(eye_width, eye_height, "grid").read()
    sbs = compose_image(image, "sbs", eye_width, eye_height)
    return CaptureFrame(
        sequence=sequence,
        timestamp=time.monotonic(),
        width=sbs.width,
        height=sbs.height,
        jpeg=encode_jpeg(sbs, 70),
    )


def test_openxr_source_forwards_matching_jpeg_without_reencoding():
    frame = _sbs_frame()
    source = OpenXRCaptureSource(FakeCapture([frame]))
    source.open()
    encoded = source.read_encoded("sbs", 160, 90, 60)
    assert encoded.raw
    assert encoded.jpeg is frame.jpeg
    assert (encoded.width, encoded.height) == (320, 90)


def test_openxr_source_resizes_when_layout_or_size_changes():
    frame = _sbs_frame()
    source = OpenXRCaptureSource(FakeCapture([frame]))
    source.open()
    encoded = source.read_encoded("sbs", 80, 45, 60)
    assert not encoded.raw
    assert (encoded.width, encoded.height) == (160, 45)
    decoded = Image.open(io.BytesIO(encoded.jpeg))
    assert decoded.size == (160, 45)

    source = OpenXRCaptureSource(FakeCapture([frame]))
    source.open()
    encoded = source.read_encoded("top_bottom", 160, 90, 60)
    assert not encoded.raw
    assert (encoded.width, encoded.height) == (160, 180)


def test_video_server_counts_raw_openxr_passthrough_frames():
    frame = _sbs_frame()
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="sbs",
        capture_source="openxr",
        width=160,
        height=90,
        fps=15,
        jpeg_quality=55,
    )
    from openvrcardboard.pairing import TokenRegistry

    server = VideoStreamServer(
        config,
        host="127.0.0.1",
        capture_provider=FakeCapture([frame]),
        token_registry=TokenRegistry(["secret"]),
    )
    server.start(timeout=5.0)
    try:
        connect = websocket_client()
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video?token=secret",
            open_timeout=2.0,
            max_size=1 << 20,
        ) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
            packet = connection.recv(timeout=3.0)
            assert isinstance(packet, bytes)
            layout, width, height, _, _, jpeg, _, _, _ = unpack_video_frame_details(packet)
            assert layout == VideoLayout.SBS
            assert (width, height) == (320, 90)
            assert jpeg == frame.jpeg
            deadline = time.monotonic() + 2.0
            stats = server.stats()
            while time.monotonic() < deadline and stats.raw_frames == 0:
                time.sleep(0.05)
                stats = server.stats()
            assert stats.raw_frames >= 1
            assert stats.composed_frames == 0
    finally:
        server.stop()



def websocket_client():
    from websockets.sync.client import connect

    return connect


def test_video_frame_flags_carry_codec_keyframe_and_config():
    packet = pack_video_frame(
        7,
        12.5,
        VideoLayout.SBS,
        2400,
        1080,
        b"\x00\x00\x01\x26payload",
        codec="hevc",
        keyframe=True,
        config=False,
    )
    (
        layout,
        width,
        height,
        sequence,
        timestamp,
        payload,
        codec,
        keyframe,
        config,
    ) = unpack_video_frame_details(packet)
    assert layout == VideoLayout.SBS
    assert (width, height) == (2400, 1080)
    assert sequence == 7
    assert timestamp == pytest.approx(12.5)
    assert payload == b"\x00\x00\x01\x26payload"
    assert codec == "hevc"
    assert keyframe
    assert not config


def test_frame_dimensions():
    assert frame_dimensions("mono", 1280, 720) == (1280, 720)
    assert frame_dimensions("sbs", 1280, 720) == (2560, 720)
    assert frame_dimensions("top_bottom", 1280, 720) == (1280, 1440)


def test_screen_source_releases_mss_instance_on_invalid_region(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(region=[0, 0, 0, 10], backend="mss")
    with pytest.raises(VideoSourceError, match="invalid size"):
        source.open()
    assert len(instances) == 1
    assert instances[0].closed
    assert source._mss is None
    assert source._capture is None


def test_screen_source_rejects_overflowing_region_coordinates(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(region=[0, 0, float("inf"), 10], backend="mss")
    with pytest.raises(VideoSourceError, match="invalid coordinates"):
        source.open()
    assert instances[0].closed
    assert source._mss is None
    assert source._capture is None


def test_kwin_screen_capture_rejects_overflowing_region_coordinates():
    source = ScreenSource(region=[0, 0, float("inf"), 10], backend="kwin")
    with pytest.raises(VideoSourceError, match="invalid coordinates"):
        source.open()


def test_screen_source_rejects_empty_monitor_list(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = []
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(monitor=1, backend="mss")
    with pytest.raises(VideoSourceError, match="no monitors"):
        source.open()
    assert instances[0].closed
    assert source._mss is None
    assert source._capture is None


def test_screen_source_reopen_closes_previous_instance(monkeypatch):
    import sys
    from types import SimpleNamespace

    instances = []

    class FakeMSS:
        def __init__(self):
            self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(region=[0, 0, 20, 10], backend="mss")
    source.open()
    first = source._mss
    source.open()
    second = source._mss
    assert first is not second
    assert first.closed
    assert second is not None and not second.closed
    assert source._capture == {
        "left": 0,
        "top": 0,
        "width": 20,
        "height": 10,
    }
    source.close()
    assert second.closed
    assert source._mss is None


def test_kwin_metadata_accepts_busctl_json_and_jeepney_variants():
    from openvrcardboard.video import _parse_kwin_metadata, _parse_kwin_metadata_map

    payload = {
        "type": "a{sv}",
        "data": [
            {
                "format": {"type": "u", "data": 16},
                "height": {"type": "u", "data": 2},
                "stride": {"type": "u", "data": 16},
                "type": {"type": "s", "data": "raw"},
                "width": {"type": "u", "data": 2},
            }
        ],
    }
    assert _parse_kwin_metadata(json.dumps(payload)) == (2, 2, 16, 16)
    assert _parse_kwin_metadata_map(
        {
            "format": ("u", 16),
            "height": ("u", 2),
            "stride": ("u", 16),
            "type": ("s", "raw"),
            "width": ("u", 2),
        }
    ) == (2, 2, 16, 16)
    with pytest.raises(VideoSourceError, match="unsupported type"):
        _parse_kwin_metadata_map(
            {
                "format": ("u", 16),
                "height": ("u", 2),
                "stride": ("u", 16),
                "type": ("s", "jpeg"),
                "width": ("u", 2),
            }
        )
    with pytest.raises(VideoSourceError, match="invalid frame dimensions"):
        _parse_kwin_metadata_map(
            {
                "format": ("u", 16),
                "height": ("u", 2),
                "stride": ("u", 4),
                "type": ("s", "raw"),
                "width": ("u", 2),
            }
        )


def test_decode_kwin_frame_channel_order_and_stride():
    from openvrcardboard.video import _decode_kwin_frame

    rgbx = bytes([10, 20, 30, 255, 40, 50, 60, 255, 99, 98, 97, 96])
    image = _decode_kwin_frame(rgbx, 2, 1, 12, 16)
    assert image.mode == "RGB"
    assert image.size == (2, 1)
    assert image.getpixel((0, 0)) == (10, 20, 30)
    assert image.getpixel((1, 0)) == (40, 50, 60)

    bgra = bytes([30, 20, 10, 255, 60, 50, 40, 255, 0, 0, 0, 0])
    image = _decode_kwin_frame(bgra, 2, 1, 12, 4)
    assert image.getpixel((0, 0)) == (10, 20, 30)
    assert image.getpixel((1, 0)) == (40, 50, 60)

    with pytest.raises(VideoSourceError, match="incomplete frame"):
        _decode_kwin_frame(rgbx[:-1], 2, 1, 12, 16)
    with pytest.raises(VideoSourceError, match="unsupported pixel format"):
        _decode_kwin_frame(rgbx, 2, 1, 12, 99)


def test_kwin_screen_names_orders_enabled_outputs_by_priority(monkeypatch):
    from openvrcardboard import video as video_module

    output = {
        "outputs": [
            {"name": "HDMI-1", "enabled": True, "connected": True, "priority": 5},
            {"name": "disabled", "enabled": False, "connected": True, "priority": 1},
            {"name": "eDP-1", "enabled": True, "connected": True, "priority": 2},
        ]
    }

    class FakeProcess:
        returncode = 0
        stdout = json.dumps(output) + "\nextra"

    monkeypatch.setattr(
        video_module.shutil,
        "which",
        lambda name: "/usr/bin/kscreen-doctor" if name == "kscreen-doctor" else None,
    )
    monkeypatch.setattr(video_module.subprocess, "run", lambda *args, **kwargs: FakeProcess())
    assert video_module._kwin_screen_names() == ["eDP-1", "HDMI-1"]


def test_screen_source_auto_prefers_kwin_and_closes_it(monkeypatch):
    from openvrcardboard import video as video_module

    instances = []

    class FakeKWin:
        def __init__(self, monitor, region):
            self.monitor = monitor
            self.region = region
            self.opened = False
            self.closed = False
            instances.append(self)

        def open(self):
            self.opened = True

        def grab(self):
            return Image.new("RGB", (1, 1), (1, 2, 3))

        def close(self):
            self.closed = True

    monkeypatch.setattr(video_module, "_wayland_kwin_available", lambda: True)
    monkeypatch.setattr(video_module, "_KWinScreenCapture", FakeKWin)
    source = ScreenSource(monitor=2, region=[0, 0, 10, 10])
    source.open()
    assert len(instances) == 1
    assert instances[0].opened
    assert (instances[0].monitor, instances[0].region) == (2, [0, 0, 10, 10])
    assert source.read().getpixel((0, 0)) == (1, 2, 3)
    source.open()
    assert instances[0].closed
    assert len(instances) == 2
    source.close()
    assert instances[1].closed
    assert source._kwin is None


def test_screen_source_auto_falls_back_to_mss_when_kwin_open_fails(monkeypatch):
    import sys
    from types import SimpleNamespace

    from openvrcardboard import video as video_module

    class FailingKWin:
        def __init__(self, monitor, region):
            self.closed = False

        def open(self):
            raise VideoSourceError("no kwin")

        def close(self):
            self.closed = True

    class FakeMSS:
        def __init__(self):
            self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(video_module, "_wayland_kwin_available", lambda: True)
    monkeypatch.setattr(video_module, "_KWinScreenCapture", FailingKWin)
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=FakeMSS))
    source = ScreenSource(region=[0, 0, 20, 10])
    source.open()
    assert source._kwin is None
    assert source._mss is not None
    source.close()
    assert source._mss is None


def test_screen_source_explicit_kwin_reports_invalid_region():
    source = ScreenSource(region=[0, 0, 0, 10], backend="kwin")
    with pytest.raises(VideoSourceError, match="invalid size"):
        source.open()


def test_screen_source_explicit_kwin_closes_capture_when_open_fails(monkeypatch):
    from openvrcardboard import video as video_module

    instances = []

    class FailingKWin:
        def __init__(self, monitor, region):
            self.closed = False
            instances.append(self)

        def open(self):
            raise VideoSourceError("no kwin")

        def close(self):
            self.closed = True

    monkeypatch.setattr(video_module, "_KWinScreenCapture", FailingKWin)
    source = ScreenSource(monitor=2, region=[0, 0, 10, 10], backend="kwin")
    with pytest.raises(VideoSourceError, match="no kwin"):
        source.open()
    assert len(instances) == 1
    assert instances[0].closed
    assert source._kwin is None


def test_camera_source_reopen_releases_previous_capture(monkeypatch):
    import sys

    captures = []

    class FakeCapture:
        def __init__(self, index):
            self.index = index
            self.released = False
            captures.append(self)

        def isOpened(self):
            return True

        def set(self, prop, value):
            pass

        def release(self):
            self.released = True

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=FakeCapture,
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            CAP_PROP_FPS=5,
        ),
    )
    source = CameraSource(index=1, width=160, height=120, fps=30)
    source.open()
    first = source._capture
    source.open()
    assert first is captures[0]
    assert first.released
    assert source._capture is captures[1]
    source.close()
    assert captures[1].released


def test_compose_image_duplicates_eyes():
    source = TestPatternSource(160, 90, "grid").read()
    sbs = compose_image(source, "sbs", 160, 90)
    assert sbs.size == (320, 90)
    assert sbs.getpixel((10, 10)) == sbs.getpixel((170, 10))

    top_bottom = compose_image(source, "top_bottom", 160, 90)
    assert top_bottom.size == (160, 180)
    assert top_bottom.getpixel((10, 10)) == top_bottom.getpixel((10, 100))

    mono = compose_image(source, "mono", 320, 180)
    assert mono.size == (320, 180)


def test_font_loading_is_cached_across_annotated_frames():
    from openvrcardboard import video as video_module

    first = video_module._load_font(29, bold=True)
    second = video_module._load_font(29, bold=True)
    assert first is second


def test_compose_preserves_aspect_with_letterbox():
    source = Image.new("RGB", (160, 90), (255, 0, 0))
    output = compose_image(source, "mono", 100, 100)
    assert output.size == (100, 100)
    # Top and bottom are padded black, centre is the red source.
    assert output.getpixel((50, 5)) == (0, 0, 0)
    assert output.getpixel((50, 50)) == (255, 0, 0)


def test_encode_jpeg_is_decodable():
    image = TestPatternSource(120, 80, "bars").read()
    data = encode_jpeg(image, quality=60)
    assert data[:2] == b"\xff\xd8"
    decoded = Image.open(io.BytesIO(data))
    assert decoded.size == (120, 80)


def test_encode_jpeg_matches_numpy_channel_swap_reference():
    from openvrcardboard import video as video_module

    cv2 = video_module._cv2_encoder()
    if cv2 is None:
        pytest.skip("OpenCV is not installed")
    rng = np.random.default_rng(701)
    for height, width in ((48, 64), (24, 32)):
        array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        image = Image.fromarray(array, mode="RGB")
        for quality in (20, 65, 95):
            expected_bgr = np.ascontiguousarray(
                np.asarray(image)[:, :, ::-1]
            )
            ok, buffer = cv2.imencode(
                ".jpg",
                expected_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), quality],
            )
            assert ok
            assert encode_jpeg(image, quality) == buffer.tobytes()


def test_encode_jpeg_falls_back_to_pillow_without_opencv(monkeypatch):
    from openvrcardboard import video as video_module

    monkeypatch.setattr(video_module, "_CV2", False)
    image = TestPatternSource(120, 80, "bars").read()
    data = encode_jpeg(image, quality=55)
    assert data[:2] == b"\xff\xd8"
    assert Image.open(io.BytesIO(data)).size == (120, 80)


def test_fit_preserves_pillow_pad_pixels_for_rgb():
    rng = np.random.default_rng(702)
    image = Image.fromarray(
        rng.integers(0, 256, size=(54, 96, 3), dtype=np.uint8),
        mode="RGB",
    )
    expected = ImageOps.pad(
        image,
        (64, 36),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )
    fitted = _fit(image, (64, 36))
    assert fitted.size == expected.size
    assert fitted.tobytes() == expected.tobytes()


class _StillCapture:
    def __init__(self, frame):
        self.frame = frame
        self.released = False

    def read(self):
        return True, self.frame

    def release(self):
        self.released = True


class _StillMSS:
    def __init__(self, frame):
        self.frame = frame
        self.closed = False

    def grab(self, capture):
        return self.frame

    def close(self):
        self.closed = True


def test_camera_source_read_and_encoded_match_pil_reference():
    rng = np.random.default_rng(703)
    bgr = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    source = CameraSource(index=1, width=64, height=48, fps=30)
    source._capture = _StillCapture(bgr)
    expected_rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    read_image = source.read()
    assert read_image.size == (64, 48)
    assert read_image.tobytes() == expected_rgb.tobytes()
    for layout, eye_width, eye_height, annotate in (
        ("mono", 64, 48, False),
        ("sbs", 64, 48, False),
        ("top_bottom", 64, 48, False),
        ("sbs", 64, 48, True),
        ("sbs", 32, 24, False),
    ):
        expected = encode_jpeg(
            compose_image(
                source.read(),
                layout,
                eye_width,
                eye_height,
                annotate_eyes=annotate,
            ),
            65,
        )
        encoded = source.read_encoded(
            layout,
            eye_width,
            eye_height,
            65,
            annotate_eyes=annotate,
        )
        assert encoded.jpeg == expected
        assert (encoded.width, encoded.height) == frame_dimensions(
            layout, eye_width, eye_height
        )


def test_screen_source_read_and_encoded_match_pil_reference():
    rng = np.random.default_rng(704)
    bgra = rng.integers(0, 256, size=(54, 96, 4), dtype=np.uint8)
    source = ScreenSource(monitor=1)
    source._mss = _StillMSS(bgra)
    source._capture = object()
    expected_rgb = np.ascontiguousarray(bgra[:, :, [2, 1, 0]])
    read_image = source.read()
    assert read_image.size == (96, 54)
    assert read_image.tobytes() == expected_rgb.tobytes()
    for layout, eye_width, eye_height, annotate in (
        ("mono", 96, 54, False),
        ("sbs", 96, 54, False),
        ("sbs", 48, 27, False),
        ("top_bottom", 64, 36, True),
    ):
        expected = encode_jpeg(
            compose_image(
                source.read(),
                layout,
                eye_width,
                eye_height,
                annotate_eyes=annotate,
            ),
            65,
        )
        encoded = source.read_encoded(
            layout,
            eye_width,
            eye_height,
            65,
            annotate_eyes=annotate,
        )
        assert encoded.jpeg == expected
        assert (encoded.width, encoded.height) == frame_dimensions(
            layout, eye_width, eye_height
        )


def test_compose_bgr_frame_matches_compose_image_pixels():
    from openvrcardboard.video import _compose_bgr_frame

    rng = np.random.default_rng(706)
    cases = (
        ((96, 54), (64, 64)),
        ((48, 64), (64, 48)),
        ((64, 36), (64, 36)),
        ((40, 30), (17, 19)),
    )
    for (source_width, source_height), (eye_width, eye_height) in cases:
        array = rng.integers(
            0, 256, size=(source_height, source_width, 3), dtype=np.uint8
        )
        image = Image.fromarray(array, mode="RGB")
        for layout in ("mono", "sbs", "top_bottom"):
            expected = compose_image(
                image, layout, eye_width, eye_height
            )
            expected_bgr = np.ascontiguousarray(
                np.asarray(expected)[:, :, ::-1]
            )
            actual = _compose_bgr_frame(
                image, layout, eye_width, eye_height
            )
            assert actual is not None
            assert actual.flags.c_contiguous
            assert np.array_equal(actual, expected_bgr)


@pytest.mark.parametrize("source_kind", ["camera", "screen"])
@pytest.mark.parametrize("layout", ["mono", "sbs", "top_bottom"])
def test_fast_encoded_mismatched_sources_match_pil_reference(
    monkeypatch, source_kind, layout
):
    from openvrcardboard import video as video_module

    rng = np.random.default_rng(707)
    for (source_width, source_height), (eye_width, eye_height) in (
        ((96, 54), (64, 64)),
        ((48, 64), (64, 48)),
        ((64, 36), (40, 30)),
    ):
        if source_kind == "camera":
            frame = rng.integers(
                0,
                256,
                size=(source_height, source_width, 3),
                dtype=np.uint8,
            )
            source = CameraSource(index=1, width=64, height=48, fps=30)
            source._capture = _StillCapture(frame)
        else:
            frame = rng.integers(
                0,
                256,
                size=(source_height, source_width, 4),
                dtype=np.uint8,
            )
            source = ScreenSource(monitor=1)
            source._mss = _StillMSS(frame)
            source._capture = object()
        for quality in (20, 65, 95):
            expected = encode_jpeg(
                compose_image(
                    source.read(), layout, eye_width, eye_height
                ),
                quality,
            )
            encoded = source.read_encoded(
                layout, eye_width, eye_height, quality
            )
            assert encoded.jpeg == expected
            assert (encoded.width, encoded.height) == frame_dimensions(
                layout, eye_width, eye_height
            )
        monkeypatch.setattr(video_module, "_CV2", False)
        expected = encode_jpeg(
            compose_image(source.read(), layout, eye_width, eye_height),
            65,
        )
        encoded = source.read_encoded(layout, eye_width, eye_height, 65)
        assert encoded.jpeg == expected
        monkeypatch.setattr(video_module, "_CV2", None)


@pytest.mark.parametrize("source_kind", ["camera", "screen"])
def test_fast_encoded_sources_clamp_quality_and_fall_back_without_opencv(
    monkeypatch, source_kind
):
    from openvrcardboard import video as video_module

    rng = np.random.default_rng(705)
    if source_kind == "camera":
        frame = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        source = CameraSource(index=1, width=64, height=48, fps=30)
        source._capture = _StillCapture(frame)
        layout = "sbs"
        eye_width, eye_height = 64, 48
    else:
        frame = rng.integers(0, 256, size=(48, 64, 4), dtype=np.uint8)
        source = ScreenSource(monitor=1)
        source._mss = _StillMSS(frame)
        source._capture = object()
        layout = "mono"
        eye_width, eye_height = 64, 48

    for quality in (5, 65, 200):
        expected = encode_jpeg(
            compose_image(source.read(), layout, eye_width, eye_height),
            quality,
        )
        encoded = source.read_encoded(layout, eye_width, eye_height, quality)
        assert encoded.jpeg == expected

    monkeypatch.setattr(video_module, "_CV2", False)
    expected = encode_jpeg(
        compose_image(source.read(), layout, eye_width, eye_height),
        65,
    )
    encoded = source.read_encoded(layout, eye_width, eye_height, 65)
    assert encoded.jpeg == expected


def test_video_server_streams_frames_and_answers_ping():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="sbs",
        capture_source="test",
        test_pattern="grid",
        width=160,
        height=90,
        fps=15,
        jpeg_quality=55,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server.start(timeout=5.0)
    try:
        connect = websocket_client()
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
            max_size=1 << 20,
        ) as connection:
            welcome = json.loads(connection.recv(timeout=2.0))
            assert welcome["type"] == "welcome"
            assert welcome["video"]["layout"] == "sbs"
            assert welcome["video"]["width"] == 320
            assert welcome["video"]["height"] == 90

            packet = connection.recv(timeout=3.0)
            assert isinstance(packet, bytes)
            layout, width, height, sequence, timestamp, jpeg, _, _, _ = unpack_video_frame_details(packet)
            assert layout == VideoLayout.SBS
            assert (width, height) == (320, 90)
            assert jpeg[:2] == b"\xff\xd8"
            assert timestamp > 0.0

            connection.send(json.dumps({"type": "ping", "t": 42.5}))
            deadline = time.monotonic() + 2.0
            pong = None
            while time.monotonic() < deadline:
                message = connection.recv(timeout=2.0)
                if isinstance(message, str):
                    parsed = json.loads(message)
                    if parsed.get("type") == "pong":
                        pong = parsed
                        break
            assert pong is not None
            assert pong["t"] == 42.5

            stats = server.stats()
            assert stats.running
            assert stats.clients == 1
            assert stats.frames >= 1
            assert stats.last_error == ""
            assert stats.width == 320
            assert stats.height == 90
    finally:
        server.stop()


def test_video_server_rejects_bad_token():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    from openvrcardboard.pairing import TokenRegistry

    server = VideoStreamServer(
        config, host="127.0.0.1", token_registry=TokenRegistry(["secret"])
    )
    server.start(timeout=5.0)
    try:
        connect = websocket_client()
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
        ) as connection:
            message = json.loads(connection.recv(timeout=2.0))
            assert message["type"] == "error"
            assert "token" in message["message"]
    finally:
        server.stop()


def test_video_server_registers_client_before_sending_welcome():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    server._video_ready.set()

    class Connection:
        def __init__(self):
            self.request = SimpleNamespace(path="/video")
            self.remote_address = ("127.0.0.1", 1)
            self.registered_at_welcome = None
            self.closed = False

        def send(self, message):
            if json.loads(message).get("type") == "welcome":
                with server._clients_lock:
                    self.registered_at_welcome = len(server._clients)

        def recv(self, timeout=None):
            raise ConnectionError("client done")

        def close(self):
            self.closed = True

    connection = Connection()
    server._handle_client(connection)
    assert connection.registered_at_welcome == 1
    assert connection.closed
    assert server.recenter() == 0


def test_video_server_broadcast_recenter():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server.start(timeout=5.0)
    try:
        connect = websocket_client()
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
        ) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
            assert server.recenter() == 1
            deadline = time.monotonic() + 2.0
            found = False
            while time.monotonic() < deadline:
                message = connection.recv(timeout=2.0)
                if isinstance(message, str) and json.loads(message).get("type") == "recenter":
                    found = True
                    break
            assert found
    finally:
        server.stop()


def test_video_server_uses_paired_tokens_from_registry():
    from openvrcardboard.pairing import TokenRegistry

    registry = TokenRegistry(["paired-token"])
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(
        config, host="127.0.0.1", token_registry=registry
    )
    server.start(timeout=5.0)
    try:
        connect = websocket_client()
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video?token=unpaired-token",
            open_timeout=2.0,
        ) as rejected:
            message = json.loads(rejected.recv(timeout=2.0))
            assert message["type"] == "error"
            assert "token" in message["message"]

        with connect(
            f"ws://127.0.0.1:{server.local_port}/video?token=paired-token",
            open_timeout=2.0,
            max_size=1 << 20,
        ) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
    finally:
        server.stop()


class _FakeCaptureSource:
    name = "fake"

    def __init__(self):
        self.opens = 0
        self.closed = 0
        self.reads = 0
        self.fail_read = False

    def open(self):
        self.opens += 1

    def close(self):
        self.closed += 1

    def read_frame(self, layout, width, height, annotate_eyes=False):
        self.reads += 1
        if self.fail_read:
            raise RuntimeError("source read failed")
        return object()

    def read_encoded(self, layout, width, height, quality, annotate_eyes=False):
        self.reads += 1
        if self.fail_read:
            raise RuntimeError("source read failed")
        return EncodedFrame(jpeg=b"\xff\xd8fake", width=width, height=height)


class _FakeEncoder:
    def __init__(self, codec="hevc", fail_after=None):
        self.codec = codec
        self.fail_after = fail_after
        self.encodes = 0
        self.closed = 0

    def encode(self, image, timeout=0.25):
        self.encodes += 1
        if self.fail_after is not None and self.encodes > self.fail_after:
            raise RuntimeError("encoder failed")
        return [
            SimpleNamespace(
                data=b"frame",
                width=80,
                height=60,
                codec=self.codec,
                keyframe=False,
                timestamp=time.monotonic(),
            )
        ]

    def close(self):
        self.closed += 1


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met in time")


def test_video_server_encoder_uses_array_frames(monkeypatch):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    frames = []
    closed = 0

    class ArraySource:
        name = "array"

        def open(self):
            pass

        def read_frame_array(self, layout, width, height, annotate_eyes=False):
            frames.append((layout, width, height))
            return np.zeros((height, width, 3), dtype=np.uint8)

        def read_frame(self, layout, width, height, annotate_eyes=False):
            raise AssertionError("PIL frame path should not be used")

        def close(self):
            nonlocal closed
            closed += 1

    encoder = _FakeEncoder("hevc")
    monkeypatch.setattr(video_server, "create_source", lambda *args: ArraySource())
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.stats().frames >= 2)
        assert frames
        assert frames[0] == ("mono", 80, 60)
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert closed == 1


def test_video_server_source_failure_recovers_without_encoder_fallback(monkeypatch):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    source = _FakeCaptureSource()
    encoder = _FakeEncoder("hevc")
    encoders_created = []
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)

    def make_encoder(*args):
        encoders_created.append(args)
        return encoder

    monkeypatch.setattr(video_server, "create_stream_encoder", make_encoder)
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.stats().frames >= 1)
        source.fail_read = True
        _wait_until(lambda: source.closed >= 1)
        source.fail_read = False
        _wait_until(lambda: source.opens >= 2)
        frames_after_restart = server.stats().frames
        _wait_until(lambda: server.stats().frames > frames_after_restart)
        assert encoder.closed == 0
        assert len(encoders_created) == 1
        assert server.stats().codec == "hevc"
        assert all(payload.get("codec") != "jpeg" for payload in announcements)
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_encoder_failure_falls_back_to_jpeg_and_announces(
    monkeypatch,
):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    source = _FakeCaptureSource()
    encoder = _FakeEncoder("hevc", fail_after=1)
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(
            lambda: any(
                payload.get("codec") == "jpeg" for payload in announcements
            )
        )
        assert encoder.closed >= 1
        assert source.closed == 0
        _wait_until(lambda: server.stats().frames >= 2)
        jpeg_config = next(
            payload for payload in announcements if payload.get("codec") == "jpeg"
        )
        assert jpeg_config == {
            "type": "video_config",
            "codec": "jpeg",
            "csd": "",
        }
        assert server.stats().codec == "jpeg"
        assert server.stats().encoder_error
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_announces_av1_codec_selection(monkeypatch):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    source = _FakeCaptureSource()
    encoder = _FakeEncoder("av1")
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.stats().frames >= 1)
        assert {
            "type": "video_config",
            "codec": "av1",
            "csd": "",
        } in announcements
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_sender_shutdown_unblocks_and_control_queue_is_nonblocking():
    from openvrcardboard.video_server import _Client

    class BlockingConnection:
        def __init__(self):
            self.started = threading.Event()
            self.closed = threading.Event()

        def send(self, item):
            self.started.set()
            self.closed.wait(2.0)
            if self.closed.is_set():
                raise ConnectionError("closed")

        def close(self):
            self.closed.set()

        def close_socket(self):
            self.closed.set()

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    connection = BlockingConnection()
    client = _Client(
        connection=connection,
        queue=__import__("queue").Queue(maxsize=1),
        send_lock=threading.Lock(),
    )
    client.queue.put(b"frame")
    sender = threading.Thread(
        target=server._client_sender, args=(client,), daemon=True
    )
    sender.start()
    try:
        assert connection.started.wait(1.0)
        started = time.monotonic()
        server._client_send_text(client, {"type": "recenter"})
        assert time.monotonic() - started < 0.2
        assert client.control.qsize() == 1

        client.active = False
        client.wake.set()
        started = time.monotonic()
        server._abort_connection(connection)
        sender.join(timeout=1.5)
        assert not sender.is_alive()
        assert time.monotonic() - started < 1.0
        assert connection.closed.is_set()
    finally:
        server._running = False
        connection.closed.set()
        sender.join(timeout=1.0)


def test_video_server_slow_source_welcome_then_video_config():
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    waits = []

    class SlowReady:
        def is_set(self):
            return False

        def wait(self, timeout=None):
            waits.append(timeout)
            return False

        def set(self):
            pass

    server._video_ready = SlowReady()
    closed = threading.Event()

    class Connection:
        def __init__(self):
            self.request = SimpleNamespace(path="/video")
            self.remote_address = ("127.0.0.1", 2)
            self.messages = []

        def send(self, message):
            self.messages.append(json.loads(message))

        def recv(self, timeout=None):
            if closed.wait(min(timeout or 0.05, 0.05)):
                raise ConnectionError("closed")
            raise TimeoutError()

        def close(self):
            closed.set()

    connection = Connection()
    thread = threading.Thread(
        target=server._handle_client, args=(connection,), daemon=True
    )
    thread.start()
    try:
        _wait_until(lambda: len(connection.messages) >= 1)
        assert connection.messages[0]["type"] == "welcome"
        assert connection.messages[0]["video"]["codec"] == "jpeg"
        assert waits == [2.0]
        with server._format_lock:
            server._codec = "av1"
            server._csd = b""
        server._announce_format_if_needed()
        _wait_until(
            lambda: any(
                message.get("type") == "video_config"
                for message in connection.messages
            )
        )
        config_message = next(
            message
            for message in connection.messages
            if message.get("type") == "video_config"
        )
        assert config_message["codec"] == "av1"
        assert config_message["csd"] == ""
        assert connection.messages[0]["type"] == "welcome"
    finally:
        server._running = False
        closed.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_video_server_handle_client_cleans_up_when_sender_start_fails(monkeypatch):
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=5,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._running = True
    aborted = threading.Event()

    class Connection:
        def __init__(self):
            self.request = SimpleNamespace(path="/video")
            self.remote_address = ("127.0.0.1", 2)
            self.messages = []

        def send(self, message):
            self.messages.append(json.loads(message))

        def recv(self, timeout=None):
            raise ConnectionError("stopped")

        def close(self):
            aborted.set()

        def close_socket(self):
            aborted.set()

    connection = Connection()

    def fail_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    try:
        with pytest.raises(RuntimeError) as exc_info:
            server._handle_client(connection)
    finally:
        server._running = False

    assert str(exc_info.value) == "can't start new thread"
    assert aborted.is_set()
    assert server._clients == []


_STEAMVR_HEADER_SIZE = 4096
_STEAMVR_SLOT_HEADER_SIZE = 64


def _steamvr_pixel_bytes(
    rgb: tuple[int, int, int], pixel_format: int
) -> bytes:
    red, green, blue = rgb
    if pixel_format == 1:
        return bytes([blue, green, red, 255])
    return bytes([red, green, blue, 255])


def _steamvr_eye_bytes(
    pixels: list[list[tuple[int, int, int]]], pixel_format: int
) -> bytes:
    return b"".join(
        _steamvr_pixel_bytes(pixel, pixel_format)
        for row in pixels
        for pixel in row
    )


def _create_steamvr_ring(
    path,
    left_pixels,
    right_pixels,
    *,
    pixel_format=0,
    frame_id=1,
    slot=0,
    slot_count=3,
    header_size=_STEAMVR_HEADER_SIZE,
    magic=0x4F565243,
    version=1,
):
    height = len(left_pixels)
    width = len(left_pixels[0])
    eye_bytes = width * height * 4
    slot_stride = (64 + 2 * eye_bytes + 15) // 16 * 16
    data = bytearray(header_size + slot_count * slot_stride)
    offsets = [header_size + i * slot_stride for i in range(slot_count)]
    import struct

    struct.pack_into(
        "<IIIIQIIQQQ",
        data,
        0,
        magic,
        version,
        header_size,
        slot_count,
        slot_stride,
        slot,
        0,
        1,
        123,
        1,
    )
    struct.pack_into(f"<{slot_count}Q", data, 64, *offsets)
    left = _steamvr_eye_bytes(left_pixels, pixel_format)
    right = _steamvr_eye_bytes(right_pixels, pixel_format)
    slot_offset = offsets[slot]
    struct.pack_into(
        "<QQQIIIIQQ",
        data,
        slot_offset,
        2,
        123,
        frame_id,
        width,
        height,
        pixel_format,
        eye_bytes,
        slot_offset + 64,
        slot_offset + 64 + eye_bytes,
    )
    data[slot_offset + 64 : slot_offset + 64 + eye_bytes] = left
    data[
        slot_offset + 64 + eye_bytes : slot_offset + 64 + 2 * eye_bytes
    ] = right
    path.write_bytes(data)
    return slot_stride


def _write_steamvr_ring_slot(
    path,
    left_pixels,
    right_pixels,
    *,
    pixel_format=0,
    frame_id=2,
    slot=1,
    sequence=2,
    update_latest=True,
):
    import struct

    data = bytearray(path.read_bytes())
    header = struct.unpack_from("<IIIIQIIQQQ", data, 0)
    slot_count = header[3]
    offsets = struct.unpack_from(f"<{slot_count}Q", data, 64)
    height = len(left_pixels)
    width = len(left_pixels[0])
    eye_bytes = width * height * 4
    left = _steamvr_eye_bytes(left_pixels, pixel_format)
    right = _steamvr_eye_bytes(right_pixels, pixel_format)
    slot_offset = offsets[slot]
    struct.pack_into(
        "<QQQIIIIQQ",
        data,
        slot_offset,
        sequence,
        456,
        frame_id,
        width,
        height,
        pixel_format,
        eye_bytes,
        slot_offset + 64,
        slot_offset + 64 + eye_bytes,
    )
    data[slot_offset + 64 : slot_offset + 64 + eye_bytes] = left
    data[
        slot_offset + 64 + eye_bytes : slot_offset + 64 + 2 * eye_bytes
    ] = right
    if update_latest:
        struct.pack_into("<I", data, 24, slot)
    with path.open("r+b") as handle:
        handle.write(data)


def _solid_eye(
    rgb: tuple[int, int, int], width: int = 16, height: int = 16
) -> list[list[tuple[int, int, int]]]:
    return [[rgb for _ in range(width)] for _ in range(height)]


def test_steamvr_source_reads_layouts_and_converts_bgra(tmp_path):
    path = tmp_path / "steamvr-ring"
    red = (10, 20, 30)
    green = (40, 50, 60)
    _create_steamvr_ring(
        path,
        _solid_eye(red),
        _solid_eye(green),
        pixel_format=1,
    )
    source = SteamVRFrameSource(path=str(path), timeout=0.2)
    source.open()
    try:
        sbs = source.read_frame("sbs", 16, 16)
        assert sbs.size == (32, 16)
        assert sbs.getpixel((0, 0)) == red
        assert sbs.getpixel((16, 0)) == green

        _write_steamvr_ring_slot(
            path,
            _solid_eye(red),
            _solid_eye(green),
            pixel_format=1,
            frame_id=2,
            slot=1,
        )
        top_bottom = source.read_frame("top_bottom", 16, 16)
        assert top_bottom.size == (16, 32)
        assert top_bottom.getpixel((0, 0)) == red
        assert top_bottom.getpixel((0, 16)) == green

        _write_steamvr_ring_slot(
            path,
            _solid_eye(red),
            _solid_eye(green),
            pixel_format=1,
            frame_id=3,
            slot=2,
        )
        mono = source.read_frame("mono", 16, 16)
        assert mono.size == (16, 16)
        assert mono.getpixel((0, 0)) == red

        _write_steamvr_ring_slot(
            path,
            _solid_eye(red),
            _solid_eye(green),
            pixel_format=1,
            frame_id=4,
            slot=0,
        )
        raw = source.read()
        assert raw.size == (32, 16)
        assert raw.getpixel((0, 0)) == red
        assert raw.getpixel((16, 0)) == green
    finally:
        source.close()


def test_steamvr_source_array_fast_path_converts_and_letterboxes(tmp_path):
    path = tmp_path / "steamvr-ring"
    red = (10, 20, 30)
    green = (40, 50, 60)
    _create_steamvr_ring(
        path,
        [[red] * 32 for _ in range(16)],
        [[green] * 32 for _ in range(16)],
        pixel_format=0,
    )
    source = SteamVRFrameSource(path=str(path), timeout=0.2)
    source.open()
    try:
        frame = source.read_frame_array("sbs", 16, 16)
        assert frame.shape == (16, 32, 3)
        assert frame.dtype == np.uint8
        assert frame.flags.c_contiguous
        # 32x16 eyes are aspect-fit to 16x8 and centered vertically.
        assert tuple(frame[0, 0]) == (0, 0, 0)
        assert tuple(frame[4, 0]) == red
        assert tuple(frame[4, 16]) == green
        assert tuple(frame[15, 31]) == (0, 0, 0)

        _write_steamvr_ring_slot(
            path,
            _solid_eye(red),
            _solid_eye(green),
            pixel_format=1,
            frame_id=2,
            slot=1,
        )
        top_bottom = source.read_frame_array("top_bottom", 16, 16)
        assert top_bottom.shape == (32, 16, 3)
        assert tuple(top_bottom[0, 0]) == red
        assert tuple(top_bottom[16, 0]) == green

        _write_steamvr_ring_slot(
            path,
            _solid_eye(red),
            _solid_eye(green),
            pixel_format=1,
            frame_id=3,
            slot=2,
        )
        mono = source.read_frame_array("mono", 16, 16)
        assert mono.shape == (16, 16, 3)
        assert tuple(mono[0, 0]) == red
    finally:
        source.close()


def test_steamvr_source_waits_for_next_frame_id(tmp_path):
    path = tmp_path / "steamvr-ring"
    _create_steamvr_ring(
        path,
        _solid_eye((255, 0, 0)),
        _solid_eye((0, 255, 0)),
        frame_id=7,
    )
    source = SteamVRFrameSource(path=str(path), timeout=0.05)
    source.open()
    try:
        first = source.read_frame("sbs", 16, 16)
        assert first.getpixel((0, 0)) == (255, 0, 0)
        with pytest.raises(VideoSourceError, match="stopped producing"):
            source.read_frame("sbs", 16, 16)

        _write_steamvr_ring_slot(
            path,
            _solid_eye((0, 0, 255)),
            _solid_eye((255, 255, 0)),
            frame_id=8,
            slot=1,
        )
        second = source.read_frame("sbs", 16, 16)
        assert second.getpixel((0, 0)) == (0, 0, 255)
        assert second.getpixel((16, 0)) == (255, 255, 0)
    finally:
        source.close()


def test_steamvr_source_ignores_torn_sequence_and_validates_ring(tmp_path):
    path = tmp_path / "steamvr-ring"
    _create_steamvr_ring(
        path,
        _solid_eye((255, 0, 0)),
        _solid_eye((0, 255, 0)),
        frame_id=1,
    )
    source = SteamVRFrameSource(path=str(path), timeout=0.05)
    source.open()
    try:
        assert source.read_frame("sbs", 16, 16).getpixel((0, 0)) == (255, 0, 0)
        _write_steamvr_ring_slot(
            path,
            _solid_eye((9, 9, 9)),
            _solid_eye((9, 9, 9)),
            frame_id=2,
            slot=1,
            sequence=3,
        )
        with pytest.raises(VideoSourceError, match="stopped producing"):
            source.read_frame("sbs", 16, 16)
    finally:
        source.close()

    bad_magic = tmp_path / "bad-magic"
    _create_steamvr_ring(
        bad_magic,
        _solid_eye((255, 0, 0)),
        _solid_eye((0, 255, 0)),
        magic=0x11223344,
    )
    with pytest.raises(VideoSourceError, match="invalid magic"):
        SteamVRFrameSource(path=str(bad_magic), timeout=0.05).open()

    bad_version = tmp_path / "bad-version"
    _create_steamvr_ring(
        bad_version,
        _solid_eye((255, 0, 0)),
        _solid_eye((0, 255, 0)),
        version=99,
    )
    with pytest.raises(VideoSourceError, match="unsupported version"):
        SteamVRFrameSource(path=str(bad_version), timeout=0.05).open()

    with pytest.raises(VideoSourceError, match="waiting for SteamVR frames"):
        SteamVRFrameSource(path=str(tmp_path / "missing")).open()


def test_steamvr_source_read_frame_i420_matches_cpu_and_waits(tmp_path, monkeypatch):
    import cv2

    from openvrcardboard import video as video_module

    monkeypatch.setattr(video_module, "_cuda_i420_renderer", lambda: None)
    path = tmp_path / "steamvr-ring"
    _create_steamvr_ring(
        path,
        [[(10, 20, 30)] * 32 for _ in range(16)],
        [[(40, 50, 60)] * 32 for _ in range(16)],
        pixel_format=0,
    )
    source = SteamVRFrameSource(path=str(path), timeout=0.05)
    source.open()
    try:
        raw = source._initial_raw
        assert raw is not None
        expected_rgb = source._render_frame_buffers(
            raw[0], raw[1], raw[2], raw[3], raw[4], "sbs", 16, 16, False
        )
        expected = np.ascontiguousarray(
            cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2YUV_I420)
        ).reshape(-1)
        first = source.read_frame_i420("sbs", 16, 16)
        assert first.dtype == np.uint8
        assert first.shape == (32 * 16 * 3 // 2,)
        assert np.array_equal(first, expected)

        _write_steamvr_ring_slot(
            path,
            _solid_eye((0, 0, 255)),
            _solid_eye((255, 255, 0)),
            pixel_format=0,
            frame_id=2,
            slot=1,
        )
        second = source.read_frame_i420("sbs", 16, 16)
        assert second.shape == first.shape
        assert not np.array_equal(second, first)
        with pytest.raises(VideoSourceError, match="stopped producing"):
            source.read_frame_i420("sbs", 16, 16)
    finally:
        source.close()


def test_steamvr_source_read_frame_i420_uses_cuda_and_falls_back(
    tmp_path, monkeypatch
):
    from openvrcardboard import video as video_module

    path = tmp_path / "steamvr-ring"
    _create_steamvr_ring(
        path,
        _solid_eye((10, 20, 30)),
        _solid_eye((40, 50, 60)),
        pixel_format=1,
    )
    calls = []

    def fake_renderer(
        left,
        right,
        src_width,
        src_height,
        pixel_format,
        layout,
        eye_width,
        eye_height,
        out,
    ):
        calls.append(
            (src_width, src_height, pixel_format, layout, eye_width, eye_height)
        )
        out[:] = 0x5A

    monkeypatch.setattr(video_module, "_CUDA_RENDER_FAILED", False)
    monkeypatch.setattr(video_module, "_cuda_i420_renderer", lambda: fake_renderer)
    source = SteamVRFrameSource(path=str(path), timeout=0.2)
    source.open()
    try:
        first = source.read_frame_i420("sbs", 16, 16)
        assert calls == [(16, 16, 1, 1, 16, 16)]
        assert first.shape == (32 * 16 * 3 // 2,)
        assert np.all(first == 0x5A)

        def failing_renderer(*args):
            raise RuntimeError("cuda failed")

        monkeypatch.setattr(
            video_module, "_cuda_i420_renderer", lambda: failing_renderer
        )
        _write_steamvr_ring_slot(
            path,
            _solid_eye((0, 0, 255)),
            _solid_eye((255, 255, 0)),
            pixel_format=1,
            frame_id=2,
            slot=1,
        )
        second = source.read_frame_i420("sbs", 16, 16)
        assert not np.all(second == 0x5A)
        assert video_module._CUDA_RENDER_FAILED is True
    finally:
        source.close()


def test_i420_stream_pipeline_streams_packets_and_reports_errors():
    import queue

    from openvrcardboard.video_server import _I420StreamPipeline

    class Encoder:
        def __init__(self):
            self.payloads = []
            self.packets = queue.Queue()

        def submit_payload(self, payload):
            data = bytes(payload)
            self.payloads.append(data)
            self.packets.put(
                SimpleNamespace(data=b"pkt:" + data, timestamp=time.monotonic())
            )

        def collect_packets(self, timeout=0.0):
            packets = []
            if timeout > 0.0:
                try:
                    packets.append(self.packets.get(timeout=timeout))
                except queue.Empty:
                    return packets
            while True:
                try:
                    packets.append(self.packets.get_nowait())
                except queue.Empty:
                    return packets

    encoder = Encoder()
    published = []
    pipeline = _I420StreamPipeline(encoder, published.append)
    pipeline.start()
    try:
        for index in range(4):
            pipeline.submit(f"frame-{index}".encode())
            _wait_until(lambda index=index: len(published) >= index + 1)
        assert pipeline.error == ""
        assert [packet.data for packet in published] == [
            b"pkt:frame-0",
            b"pkt:frame-1",
            b"pkt:frame-2",
            b"pkt:frame-3",
        ]
    finally:
        pipeline.stop()
    assert not pipeline._writer.is_alive()
    assert not pipeline._drainer.is_alive()

    class FailingEncoder(Encoder):
        def submit_payload(self, payload):
            raise RuntimeError("submit failed")

    pipeline = _I420StreamPipeline(FailingEncoder(), published.append)
    pipeline.start()
    try:
        pipeline.submit(b"frame")
        _wait_until(lambda: pipeline.error == "submit failed")
    finally:
        pipeline.stop()


def test_i420_stream_pipeline_keeps_latest_frames_when_writer_is_slow():
    from openvrcardboard.video_server import _I420StreamPipeline

    started = threading.Event()
    release = threading.Event()
    payloads = []

    class SlowEncoder:
        def submit_payload(self, payload):
            data = bytes(payload)
            payloads.append(data)
            if data == b"first":
                started.set()
                release.wait(2.0)

        def collect_packets(self, timeout=0.0):
            time.sleep(0.005)
            return []

    pipeline = _I420StreamPipeline(SlowEncoder(), lambda packet: None)
    pipeline.start()
    try:
        pipeline.submit(b"first")
        assert started.wait(1.0)
        pipeline.submit(b"second")
        pipeline.submit(b"third")
        pipeline.submit(b"fourth")
        release.set()
        _wait_until(lambda: payloads and payloads[-1] == b"fourth")
        assert payloads[0] == b"first"
        assert b"second" not in payloads
        assert len(payloads) <= 3
    finally:
        release.set()
        pipeline.stop()


def test_video_server_uses_i420_pipeline_for_cuda_source(monkeypatch):
    import queue

    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )
    closed = 0
    calls = []

    class PipelineSource(VideoSource):
        name = "array"

        def open(self):
            pass

        def read_frame_i420(
            self, layout, eye_width, eye_height, annotate_eyes=False
        ):
            calls.append((layout, eye_width, eye_height, annotate_eyes))
            return np.zeros(eye_width * eye_height * 3 // 2, dtype=np.uint8)

        def read_frame_array(self, *args, **kwargs):
            raise AssertionError("CPU array renderer should not be used")

        def close(self):
            nonlocal closed
            closed += 1

    class PipelineEncoder:
        codec = "hevc"
        _use_i420 = True
        width = 80
        height = 60

        def __init__(self):
            self.payloads = []
            self.packets = queue.Queue()
            self.closed = 0

        def submit_payload(self, payload):
            self.payloads.append(bytes(payload))
            self.packets.put(
                SimpleNamespace(
                    data=b"hevc-frame",
                    width=80,
                    height=60,
                    codec="hevc",
                    keyframe=True,
                    timestamp=time.monotonic(),
                )
            )

        def collect_packets(self, timeout=0.0):
            packets = []
            if timeout > 0.0:
                try:
                    packets.append(self.packets.get(timeout=timeout))
                except queue.Empty:
                    return packets
            while True:
                try:
                    packets.append(self.packets.get_nowait())
                except queue.Empty:
                    return packets

        def close(self):
            self.closed += 1

    source = PipelineSource()
    encoder = PipelineEncoder()
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.stats().frames >= 2)
        assert calls
        assert calls[0] == ("mono", 80, 60, False)
        assert len(encoder.payloads[0]) == 80 * 60 * 3 // 2
        assert server.stats().codec == "hevc"
        assert server.stats().encoder_error == ""
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert closed == 1
    assert encoder.closed >= 1


def test_video_server_pipeline_failure_falls_back_to_jpeg(monkeypatch):
    from openvrcardboard import video_server

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        width=80,
        height=60,
        fps=50,
    )

    class PipelineSource(VideoSource):
        name = "array"

        def open(self):
            pass

        def read_frame_i420(
            self, layout, eye_width, eye_height, annotate_eyes=False
        ):
            return np.zeros(eye_width * eye_height * 3 // 2, dtype=np.uint8)

        def read(self):
            return Image.new("RGB", (320, 240), (12, 34, 56))

        def close(self):
            pass

    class FailingPipelineEncoder:
        codec = "hevc"
        _use_i420 = True
        width = 80
        height = 60

        def __init__(self):
            self.closed = 0

        def submit_payload(self, payload):
            raise RuntimeError("pipeline broke")

        def collect_packets(self, timeout=0.0):
            time.sleep(0.005)
            return []

        def close(self):
            self.closed += 1

    source = PipelineSource()
    encoder = FailingPipelineEncoder()
    monkeypatch.setattr(video_server, "create_source", lambda *args: source)
    monkeypatch.setattr(
        video_server, "create_stream_encoder", lambda *args: encoder
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    announcements = []
    original_broadcast = server.broadcast_control

    def record_broadcast(payload):
        announcements.append(payload)
        return original_broadcast(payload)

    server.broadcast_control = record_broadcast
    thread = threading.Thread(target=server._capture_loop, daemon=True)
    thread.start()
    try:
        _wait_until(
            lambda: any(
                payload.get("codec") == "jpeg" for payload in announcements
            )
        )
        _wait_until(lambda: server.stats().frames >= 1)
        assert encoder.closed >= 1
        assert server.stats().codec == "jpeg"
        assert "pipeline broke" in server.stats().encoder_error
    finally:
        server._stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_steamvr_source_factory_and_ring_path(monkeypatch, tmp_path):
    path = tmp_path / "env-ring"
    monkeypatch.setenv("OVRC_STEAMVR_FRAME_PATH", str(path))
    assert steamvr_frame_ring_path() == str(path)
    _create_steamvr_ring(
        path,
        _solid_eye((1, 2, 3)),
        _solid_eye((4, 5, 6)),
    )
    source = create_source(PhoneConfig(capture_source="steamvr"))
    assert isinstance(source, SteamVRFrameSource)
    source.open()
    try:
        frame = source.read_frame("sbs", 16, 16)
        assert frame.getpixel((0, 0)) == (1, 2, 3)
    finally:
        source.close()
    monkeypatch.delenv("OVRC_STEAMVR_FRAME_PATH")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    uid = os.getuid() if hasattr(os, "getuid") else 0
    assert steamvr_frame_ring_path() == f"/tmp/openvrcardboard-steamvr-frames-{uid}"
