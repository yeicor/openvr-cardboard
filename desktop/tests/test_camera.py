import numpy as np
import pytest

from openvrcardboard.camera import (
    CameraCapture,
    FrameRateMeter,
    _fourcc_text,
    _fourcc_value,
)
from openvrcardboard.config import CameraConfig


class FakeCv2:
    CAP_PROP_FOURCC = 1
    CAP_PROP_FRAME_WIDTH = 2
    CAP_PROP_FRAME_HEIGHT = 3
    CAP_PROP_FPS = 4
    CAP_PROP_BUFFERSIZE = 5
    CAP_PROP_AUTOFOCUS = 6
    CAP_PROP_FOCUS = 7
    CAP_PROP_AUTO_EXPOSURE = 8
    CAP_PROP_EXPOSURE = 9
    CAP_PROP_GAIN = 10
    CAP_PROP_AUTO_WB = 11
    CAP_PROP_WB_TEMPERATURE = 12
    COLOR_BGR2GRAY = 13

    def __init__(self, results):
        self.results = list(results)
        self.created = []

    def VideoCapture(self, index, backend=None):
        device = FakeDevice(self, index, self.results.pop(0))
        self.created.append(device)
        return device

    def cvtColor(self, image, code):
        return image.mean(axis=2).astype(np.uint8)


class FakeDevice:
    def __init__(self, cv2, index, result):
        self.cv2 = cv2
        self.index = index
        self.result = result
        self.sets = []
        self.released = False

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.sets.append((prop, value))
        return True

    def get(self, prop):
        width, height, fps, fourcc = self.result
        return {
            self.cv2.CAP_PROP_FRAME_WIDTH: width,
            self.cv2.CAP_PROP_FRAME_HEIGHT: height,
            self.cv2.CAP_PROP_FPS: fps,
            self.cv2.CAP_PROP_FOURCC: _fourcc_value(None, fourcc) if fourcc else 0,
        }.get(prop, 0)

    def read(self):
        return True, np.zeros((self.result[1], self.result[0], 3), dtype=np.uint8)

    def release(self):
        self.released = True


def test_fourcc_roundtrip():
    value = _fourcc_value(None, "MJPG")
    assert isinstance(value, int)
    assert _fourcc_text(None, value) == "MJPG"
    assert _fourcc_value(None, "bad") == 0


def test_frame_rate_meter_accepts_zero_start_time():
    meter = FrameRateMeter(window_s=0.5)
    assert meter.update(0.0) == pytest.approx(0.0)
    assert meter.update(0.25) == pytest.approx(0.0)
    assert meter.update(0.5) == pytest.approx(4.0)


def test_frame_rate_meter_stays_bounded_under_bursty_delivery():
    meter = FrameRateMeter(window_s=0.5)
    now = 100.0
    rates = []
    # 120 fps delivered as bursts of four frames every 1/30 s.
    for _ in range(120):
        for _ in range(4):
            rates.append(meter.update(now))
        now += 4.0 / 120.0
    assert rates[-1] == pytest.approx(120.0, rel=0.05)
    assert max(rates) < 130.0


def test_frame_rate_meter_ignores_stalled_intervals():
    meter = FrameRateMeter(window_s=0.5)
    for index in range(10):
        meter.update(10.0 + index / 120.0)
    assert meter.rate == 0.0
    # A long stall followed by a burst must not report an astronomical FPS.
    for _ in range(4):
        meter.update(11.0)
    assert meter.rate <= 10.0


def test_frame_rate_meter_ignores_invalid_and_backward_samples():
    meter = FrameRateMeter(window_s=0.5)
    assert meter.update(float("nan")) == pytest.approx(0.0)
    assert meter.update(float("inf")) == pytest.approx(0.0)
    assert meter.update(0.0) == pytest.approx(0.0)
    assert meter.update(0.25) == pytest.approx(0.0)
    assert meter.update(0.5) == pytest.approx(4.0)

    rate = meter.rate
    assert meter.update(0.25) == pytest.approx(rate)
    assert meter.update(float("nan")) == pytest.approx(rate)
    assert meter.update(0.75) == pytest.approx(4.0)


def test_camera_sets_fourcc_before_frame_geometry():
    cv2 = FakeCv2([(1920, 1080, 60.0, "MJPG")])
    config = CameraConfig(index=2, width=1920, height=1080, fps=60, fourcc="MJPG")
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    device = cv2.created[0]
    assert device.index == 2
    properties = [prop for prop, _ in device.sets]
    assert properties.index(cv2.CAP_PROP_FOURCC) < properties.index(cv2.CAP_PROP_FRAME_WIDTH)
    assert properties.index(cv2.CAP_PROP_FRAME_WIDTH) < properties.index(cv2.CAP_PROP_FRAME_HEIGHT)
    assert properties.index(cv2.CAP_PROP_FRAME_HEIGHT) < properties.index(cv2.CAP_PROP_FPS)
    assert dict(device.sets)[cv2.CAP_PROP_BUFFERSIZE] == 2
    stats = capture.stats()
    assert stats.mode_ok
    assert stats.fourcc == "MJPG"
    assert (stats.requested_width, stats.requested_height, stats.requested_fps) == (
        1920,
        1080,
        60,
    )


def test_camera_retries_a_lower_mode_when_negotiation_fails():
    cv2 = FakeCv2([(1280, 720, 30.0, "MJPG"), (1280, 720, 60.0, "MJPG")])
    config = CameraConfig(width=1920, height=1080, fps=60, fourcc="MJPG")
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    assert len(cv2.created) == 2
    assert cv2.created[0].released
    stats = capture.stats()
    assert (stats.width, stats.height) == (1280, 720)
    assert stats.mode_ok is False


def test_camera_falls_back_to_1080p30_before_720p30():
    cv2 = FakeCv2(
        [
            (1920, 1080, 30.0, "MJPG"),
            (1280, 720, 30.0, "MJPG"),
            (1920, 1080, 30.0, "MJPG"),
        ]
    )
    config = CameraConfig(width=1920, height=1080, fps=60, fourcc="MJPG")
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    assert len(cv2.created) == 3
    stats = capture.stats()
    assert (stats.width, stats.height, stats.requested_fps) == (1920, 1080, 60)
    assert stats.mode_ok is False
    third_sets = dict(cv2.created[2].sets)
    assert third_sets[cv2.CAP_PROP_FPS] == 30.0


def test_camera_fallback_order_uses_the_shared_ladder():
    attempts = CameraCapture._fallback_attempts(("MJPG", 1920, 1080, 60))
    assert attempts == [
        ("MJPG", 1280, 720, 60),
        ("MJPG", 1920, 1080, 30),
        ("MJPG", 1280, 720, 30),
    ]


def test_camera_default_fallback_starts_at_1080p120():
    attempts = CameraCapture._fallback_attempts(("MJPG", 1920, 1080, 120))
    assert attempts[:4] == [
        ("MJPG", 1280, 720, 120),
        ("MJPG", 1920, 1080, 90),
        ("MJPG", 1280, 720, 90),
        ("MJPG", 1920, 1080, 60),
    ]


def test_camera_fallback_never_upscales_a_lower_request():
    attempts = CameraCapture._fallback_attempts(("MJPG", 1280, 720, 60))
    assert all((width, height) != (1920, 1080) for _, width, height, _ in attempts)
    assert attempts[0] == ("MJPG", 1280, 720, 30)


def test_camera_fallback_defaults_stay_within_the_requested_mode():
    assert CameraCapture._fallback_attempts(("MJPG", 640, 480, 60)) == []
    assert CameraCapture._fallback_attempts(("MJPG", 1920, 1080, 15)) == []


def test_camera_accepts_whatever_the_last_resort_negotiates():
    cv2 = FakeCv2([(640, 480, 15.0, "MJPG")] * 5)
    config = CameraConfig(width=1920, height=1080, fps=60, fourcc="MJPG")
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    assert len(cv2.created) == 5
    stats = capture.stats()
    assert (stats.width, stats.height) == (640, 480)
    assert stats.mode_ok is False


def test_camera_controls_only_apply_when_automatic_is_off():
    cv2 = FakeCv2([(1280, 720, 60.0, "MJPG")])
    config = CameraConfig(
        width=1280,
        height=720,
        fps=60,
        fourcc="MJPG",
        autofocus=False,
        focus=10.0,
        auto_exposure=False,
        exposure=5.0,
        gain=2.0,
        auto_white_balance=False,
        white_balance=4500.0,
    )
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    sets = dict(cv2.created[0].sets)
    assert sets[cv2.CAP_PROP_AUTOFOCUS] == 0.0
    assert sets[cv2.CAP_PROP_FOCUS] == 10.0
    assert sets[cv2.CAP_PROP_AUTO_EXPOSURE] == 1.0
    assert sets[cv2.CAP_PROP_EXPOSURE] == 5.0
    assert sets[cv2.CAP_PROP_GAIN] == 2.0
    assert sets[cv2.CAP_PROP_AUTO_WB] == 0.0
    assert sets[cv2.CAP_PROP_WB_TEMPERATURE] == 4500.0


def test_camera_mode_matching_accepts_unknown_fps():
    assert CameraCapture._mode_matches((1920, 1080, 0.0, ""), (1920, 1080, 60))
    assert not CameraCapture._mode_matches((1280, 720, 30.0, ""), (1920, 1080, 60))
    assert not CameraCapture._mode_matches((1280, 720, 30.0, ""), (1280, 720, 60))
    assert CameraCapture._mode_matches((1920, 1080, 30.0, ""), (1920, 1080, 30))


def test_marker_auto_control_stops_after_board_leaves_view():
    capture = CameraCapture(
        CameraConfig(auto_marker_control=True, camera_aggressiveness=1.0)
    )
    capture.report_marker_detection(5, 5)
    capture._last_visible_time -= 2.0
    capture.report_marker_detection(0, 0)
    capture._maybe_adapt_camera(FakeCv2([]), np.zeros((8, 8, 3), np.uint8), capture._last_detection_time)
    assert capture._last_auto_action == 0.0


def test_marker_auto_control_recovers_a_dark_frame_before_any_marker():
    cv2 = FakeCv2([(1280, 720, 30.0, "MJPG")])
    config = CameraConfig(
        width=1280,
        height=720,
        fps=30,
        fourcc="MJPG",
        auto_exposure=True,
        exposure=13.0,
        auto_marker_control=True,
        camera_aggressiveness=0.5,
    )
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    device = cv2.created[0]
    frame = np.zeros((16, 16, 3), np.uint8)
    for step in range(20):
        capture._maybe_adapt_camera(cv2, frame, 10.0 + step)
    assert capture._gain_level == config.camera_max_gain
    assert capture._exposure_level > 13.0
    assert device.sets[-1][0] == cv2.CAP_PROP_EXPOSURE
    assert device.sets[-1][1] == capture._exposure_level
    assert capture.stats().auto_actions >= 1
    assert capture.stats().brightness == 0.0


def test_marker_auto_control_uses_exposure_when_gain_is_unsupported():
    class NoGainDevice(FakeDevice):
        def set(self, prop, value):
            if prop == self.cv2.CAP_PROP_GAIN:
                return False
            return super().set(prop, value)

    class NoGainCv2(FakeCv2):
        def VideoCapture(self, index, backend=None):
            device = NoGainDevice(self, index, self.results.pop(0))
            self.created.append(device)
            return device

    cv2 = NoGainCv2([(1280, 720, 30.0, "MJPG")])
    config = CameraConfig(
        width=1280,
        height=720,
        fps=30,
        fourcc="MJPG",
        auto_exposure=False,
        exposure=80.0,
        auto_marker_control=True,
    )
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    capture._maybe_adapt_camera(cv2, np.zeros((16, 16, 3), np.uint8), 10.0)
    assert capture._exposure_level > 80.0
    assert dict(cv2.created[0].sets)[cv2.CAP_PROP_EXPOSURE] == capture._exposure_level


def test_marker_auto_control_keeps_sensor_auto_exposure_without_gain_control():
    class NoGainDevice(FakeDevice):
        def set(self, prop, value):
            if prop == self.cv2.CAP_PROP_GAIN:
                return False
            return super().set(prop, value)

        def get(self, prop):
            if prop == self.cv2.CAP_PROP_GAIN:
                return -1.0
            return super().get(prop)

    class NoGainCv2(FakeCv2):
        def VideoCapture(self, index, backend=None):
            device = NoGainDevice(self, index, self.results.pop(0))
            self.created.append(device)
            return device

    cv2 = NoGainCv2([(1280, 720, 30.0, "MJPG")])
    config = CameraConfig(
        width=1280,
        height=720,
        fps=30,
        fourcc="MJPG",
        auto_exposure=True,
        exposure=156.0,
        auto_marker_control=True,
    )
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    device = cv2.created[0]
    sets = dict(device.sets)
    assert sets[cv2.CAP_PROP_AUTO_EXPOSURE] == 3.0
    assert cv2.CAP_PROP_EXPOSURE not in sets
    assert capture._marker_control_enabled is False
    assert capture.stats().auto_control is False
    before = list(device.sets)
    capture._maybe_adapt_camera(cv2, np.zeros((16, 16, 3), np.uint8), 10.0)
    assert device.sets == before
    assert capture.stats().auto_actions == 0
    assert capture.stats().brightness == 0.0


def test_marker_auto_control_takes_manual_exposure_when_gain_is_available():
    cv2 = FakeCv2([(1280, 720, 30.0, "MJPG")])
    config = CameraConfig(
        width=1280,
        height=720,
        fps=30,
        fourcc="MJPG",
        auto_exposure=True,
        auto_marker_control=True,
        camera_aggressiveness=0.5,
    )
    capture = CameraCapture(config)
    capture._cv2 = cv2
    assert capture._open()
    sets = dict(cv2.created[0].sets)
    assert sets[cv2.CAP_PROP_AUTO_EXPOSURE] == 1.0
    assert capture._marker_control_enabled is True
    assert capture.stats().auto_control is True


def test_linux_disables_exposure_dynamic_framerate(monkeypatch):
    import types

    from openvrcardboard import camera as camera_module

    calls = []

    def record(index, control_id, value):
        calls.append((index, control_id, value))
        return True

    monkeypatch.setattr(camera_module, "_set_v4l2_control", record)
    capture = CameraCapture(CameraConfig(index=3, backend="v4l2"))
    capture._disable_dynamic_framerate(types.SimpleNamespace(CAP_V4L2=200))
    assert calls == [(3, camera_module._V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)]
    assert capture._dynamic_framerate_disabled


def test_dynamic_framerate_control_is_v4l2_only(monkeypatch):
    import types

    from openvrcardboard import camera as camera_module

    calls = []
    monkeypatch.setattr(
        camera_module, "_set_v4l2_control", lambda *args: calls.append(args) or True
    )
    capture = CameraCapture(CameraConfig(index=0, backend="dshow"))
    capture._disable_dynamic_framerate(types.SimpleNamespace(CAP_V4L2=200))
    capture._disable_dynamic_framerate(types.SimpleNamespace())
    assert calls == []
    assert capture._dynamic_framerate_disabled is False


def test_mirror_preview_keeps_tracking_frame_unmirrored():
    capture = CameraCapture(CameraConfig(mirror_preview=True))
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    capture._publish_frame(image.copy(), 1.0, 1.0)
    frame = capture.latest()
    assert frame is not None
    assert np.array_equal(frame.image, image)
    copied = capture.latest_copy()
    assert copied is not None
    assert copied.source == "webcam"
    assert np.array_equal(copied.image, image)


def test_camera_stop_clears_latest_frame():
    capture = CameraCapture(CameraConfig())
    image = np.full((4, 6, 3), 7, dtype=np.uint8)
    capture._publish_frame(image, 1.0, 1.0)
    assert capture.latest() is not None
    capture.stop()
    assert capture.latest() is None
    # A late frame from a stopped capture must not repopulate the stale pose.
    capture._publish_frame(image, 1.0, 2.0)
    assert capture.latest() is None


class _StuckThread:
    def __init__(self):
        self.alive = True
        self.joins = []

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.joins.append(timeout)


class _TrackedDevice(FakeDevice):
    def __init__(self, cv2, index, result):
        super().__init__(cv2, index, result)
        self.read_block = None

    def read(self):
        if self.read_block is not None:
            self.read_block.wait(2.0)
        return True, np.zeros((self.result[1], self.result[0], 3), dtype=np.uint8)


def test_camera_stop_defers_release_and_restart_while_thread_alive(monkeypatch):
    device = _TrackedDevice(None, 0, (640, 480, 30.0, "MJPG"))
    capture = CameraCapture(CameraConfig(width=640, height=480, fps=30))
    capture._capture = device
    capture._running = True
    stuck = _StuckThread()
    capture._thread = stuck
    assert capture.stopping

    capture.stop()
    assert stuck.joins == [2.0]
    # A live capture thread still owns the device; stop must not release it
    # underneath read() and must not drop the thread handle.
    assert not device.released
    assert capture._thread is stuck
    assert capture.stopping

    # start() must refuse to create a second overlapping capture thread.
    capture.start()
    assert capture._thread is stuck
    assert not capture.running

    stuck.alive = False
    assert not capture.stopping
    capture.stop()
    assert device.released
    assert capture._thread is None
    assert not capture.stopping


def test_camera_start_failure_resets_running_state(monkeypatch):
    from types import SimpleNamespace

    import openvrcardboard.camera as camera_module

    capture = CameraCapture(CameraConfig())

    class FailingThread:
        def __init__(self, target=None, name=None, daemon=None):
            self.target = target
            self.name = name
            self.daemon = daemon

        def start(self):
            raise RuntimeError("cannot allocate thread")

    monkeypatch.setattr(
        camera_module,
        "threading",
        SimpleNamespace(
            Thread=FailingThread,
            current_thread=camera_module.threading.current_thread,
        ),
    )
    with pytest.raises(RuntimeError, match="cannot allocate thread"):
        capture.start()
    assert not capture.running
    assert capture._thread is None
    assert capture._stop.is_set()
    stats = capture.stats()
    assert not stats.running
    assert not stats.opened


def test_camera_capture_stopping_tracks_unwinding_thread():
    capture = CameraCapture(CameraConfig())
    assert not capture.stopping
    capture._thread = _StuckThread()
    capture._running = True
    assert capture.stopping
    capture._thread.alive = False
    assert not capture.stopping
    capture._running = False
    capture._thread = None


def test_camera_router_waits_for_stopping_local_camera():
    import time

    from openvrcardboard.camera import CameraRouter

    class StubBase:
        def __init__(self):
            self.running = False
            self.stopping = True
            self.starts = 0
            self.stops = 0
            self.config = type("Config", (), {"source": "webcam"})()

        def start(self):
            assert not self.stopping
            self.running = True
            self.starts += 1

        def stop(self):
            self.running = False
            self.stops += 1

        def latest(self):
            return object() if self.running else None

    base = StubBase()
    router = CameraRouter(base, None, timeout_s=0.2)
    try:
        router.start()
        assert router.latest() is None
        time.sleep(0.15)
        assert base.starts == 0
        assert not base.running
        base.stopping = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not base.running:
            time.sleep(0.01)
        assert base.running
        assert base.starts == 1
        assert router.latest() is not None
    finally:
        router.stop()
    assert not base.running


def test_frame_rate_meter_ignores_overflowing_timestamp():
    meter = FrameRateMeter(window_s=0.5)
    assert meter.update(0.0) == pytest.approx(0.0)
    assert meter.update(10**400) == pytest.approx(0.0)


def test_frame_rate_meter_restart_keeps_rate_until_a_fresh_window():
    meter = FrameRateMeter(window_s=0.5)
    now = 10.0
    for _ in range(20):
        rate = meter.update(now)
        now += 1.0 / 30.0
    assert rate == pytest.approx(30.0, rel=0.1)
    previous = meter.rate
    # A long stall ends with a restart: the old rate is held until the new
    # window has collected enough samples instead of dipping for 0.5 s.
    restarted = meter.restart(now + 0.35)
    assert restarted == pytest.approx(previous)
    assert meter.rate == pytest.approx(previous)
    assert meter.update(now + 0.351) == pytest.approx(previous)
    assert meter.update(float("nan")) == pytest.approx(previous)
    assert meter.restart(float("inf")) == pytest.approx(previous)
