import pytest

from openvrcardboard.config import GamepadConfig
from openvrcardboard.gamepad import map_gamepad, normalize_trigger
from openvrcardboard.protocol import Buttons, DeviceId


def test_trigger_normalisation():
    assert normalize_trigger(0.0) == pytest.approx(0.0)
    assert normalize_trigger(1.0) == pytest.approx(1.0)
    assert normalize_trigger(-1.0) == pytest.approx(0.0)
    assert normalize_trigger(-0.5) == pytest.approx(0.25)
    assert normalize_trigger(2.0) == pytest.approx(1.0)


def test_left_pad_maps_to_left_controller():
    config = GamepadConfig(deadzone=0.1, trigger_threshold=0.5)
    item = map_gamepad(
        int(DeviceId.LEFT),
        config,
        left_stick=(0.5, -0.8),
        right_stick=(-0.4, 0.2),
        trigger=0.7,
        grip=0.1,
        pressed={"a", "dpad_up"},
    )
    assert item.device_id == DeviceId.LEFT
    assert item.trigger == pytest.approx(0.7)
    assert item.grip == pytest.approx(0.1)
    assert item.joystick_x == pytest.approx((0.5 - 0.1) / 0.9)
    # default left Y is inverted so pushing up gives +1
    assert item.joystick_y > 0.0
    assert item.trackpad_x < 0.0
    assert int(item.buttons) & int(Buttons.TRIGGER_CLICK)
    assert not int(item.buttons) & int(Buttons.GRIP_CLICK)
    assert int(item.buttons) & int(Buttons.A)
    assert int(item.buttons) & int(Buttons.DPAD_UP)
    assert int(item.buttons) & int(Buttons.TRIGGER_TOUCH)


def test_right_pad_uses_right_trigger_and_grip():
    config = GamepadConfig(deadzone=0.0, trigger_threshold=0.5)
    item = map_gamepad(
        int(DeviceId.RIGHT),
        config,
        left_stick=(0.0, 0.0),
        right_stick=(0.0, 0.0),
        trigger=0.2,
        grip=0.9,
        pressed={"b", "right_shoulder", "start"},
    )
    assert item.trigger == pytest.approx(0.2)
    assert item.grip == pytest.approx(0.9)
    assert int(item.buttons) & int(Buttons.GRIP_CLICK)
    assert not int(item.buttons) & int(Buttons.TRIGGER_CLICK)
    assert int(item.buttons) & int(Buttons.B)
    assert int(item.buttons) & int(Buttons.START)
    assert int(item.buttons) & int(Buttons.GRIP_TOUCH)


def test_deadzone_zeroes_small_stick_values():
    config = GamepadConfig(deadzone=0.2)
    item = map_gamepad(
        int(DeviceId.LEFT),
        config,
        left_stick=(0.1, -0.15),
        right_stick=(0.0, 0.0),
        trigger=0.0,
        grip=0.0,
        pressed=set(),
    )
    assert item.joystick_x == pytest.approx(0.0)
    assert item.joystick_y == pytest.approx(0.0)
    assert item.buttons == Buttons(0)


def test_synthetic_script_pulses_both_triggers_above_grab_threshold():
    from openvrcardboard.gamepad import synthetic_gamepad_state

    left = [synthetic_gamepad_state(t / 40.0, "left") for t in range(320)]
    right = [synthetic_gamepad_state(t / 40.0, "right") for t in range(320)]
    assert max(item["trigger"] for item in left) > 0.75
    assert max(item["trigger"] for item in right) > 0.75
    assert any("a" in item["pressed"] for item in left)
    assert any("guide" in item["pressed"] for item in right)
    assert any("left_stick" in item["pressed"] for item in left)
    assert any("right_stick" in item["pressed"] for item in left)
    assert any("right_stick" in item["pressed"] for item in right)
    assert any("grip" in item and item["grip"] > 0.0 for item in right)
    assert max(abs(item["left_stick"][0]) for item in left) > 0.3
    assert max(abs(item["right_stick"][1]) for item in right) > 0.3


def test_synthetic_gamepad_manager_publishes_inputs_and_records_haptics():
    import time

    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    state = SharedState()
    manager = GamepadManager(state, GamepadConfig(synthetic=True), poll_hz=100)
    manager.start()
    try:
        deadline = time.monotonic() + 3.0
        snapshot = state.snapshot()
        while time.monotonic() < deadline and len(snapshot.gamepads) < 2:
            time.sleep(0.02)
            snapshot = state.snapshot()
        assert set(snapshot.gamepads) == {int(DeviceId.LEFT), int(DeviceId.RIGHT)}
        assert manager.status()["synthetic"] is True
        assert set(manager.status()["pads"]) == {"left", "right"}

        assert manager.rumble(DeviceId.LEFT, 0.6, 0.0, 0.05)
        deadline = time.monotonic() + 2.0
        status = manager.status()
        while time.monotonic() < deadline and status["haptics"]["count"] < 1:
            time.sleep(0.02)
            status = manager.status()
        haptics = status["haptics"]
        assert haptics["count"] == 1
        assert haptics["left"] == 1
        assert haptics["last"]["side"] == "left"
        assert haptics["last"]["amplitude"] == pytest.approx(0.6)
        assert haptics["last"]["duration_ms"] == 50
    finally:
        manager.stop()
    assert not manager.running


def test_gamepad_hotplug_scan_is_rate_limited_without_pads(monkeypatch):
    """An empty joystick list must not re-init SDL on every poll iteration."""
    import time
    from types import SimpleNamespace

    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    class FakeJoystick:
        @staticmethod
        def init():
            return None

        @staticmethod
        def quit():
            return None

        @staticmethod
        def get_count():
            return 0

    class FakeEvent:
        @staticmethod
        def pump():
            return None

    pygame = SimpleNamespace(
        init=lambda: None,
        joystick=FakeJoystick,
        event=FakeEvent,
    )
    manager = GamepadManager(
        SharedState(),
        GamepadConfig(synthetic=False, hotplug_interval_s=1.0),
        poll_hz=250,
    )
    calls: list[float] = []
    monkeypatch.setattr(manager, "_load_pygame", lambda: pygame)
    monkeypatch.setattr(manager, "_scan", lambda: calls.append(time.monotonic()))
    manager.start()
    try:
        time.sleep(0.2)
    finally:
        manager.stop()
    assert 1 <= len(calls) <= 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_gamepad_inputs_are_sanitised(bad):
    assert normalize_trigger(bad) == 0.0
    config = GamepadConfig(deadzone=bad, trigger_threshold=bad)
    item = map_gamepad(
        int(DeviceId.LEFT),
        config,
        left_stick=(bad, bad),
        right_stick=(-bad, bad),
        trigger=bad,
        grip=bad,
        pressed={"a"},
    )
    assert item.joystick_x == 0.0
    assert item.joystick_y == 0.0
    assert item.trackpad_x == 0.0
    assert item.trackpad_y == 0.0
    assert item.trigger == 0.0
    assert item.grip == 0.0
    assert int(item.buttons) == int(Buttons.A)


def test_gamepad_rumble_rejects_nonfinite_and_malformed_requests():
    import math
    from types import SimpleNamespace

    from openvrcardboard.gamepad import GamepadManager, SyntheticJoystick
    from openvrcardboard.state import SharedState

    joystick = SyntheticJoystick("left", 0)
    manager = GamepadManager(SharedState(), GamepadConfig(synthetic=True))
    manager._pads["left"] = SimpleNamespace(joystick=joystick)
    for amplitude, duration in (
        (math.nan, 0.05),
        (math.inf, 0.05),
        (0.5, math.nan),
        (0.5, math.inf),
        ("bad", 0.05),
        (0.5, "bad"),
    ):
        assert manager.rumble(DeviceId.LEFT, amplitude, 0.0, duration) is False
    assert joystick.rumble_events == []

    assert manager.rumble(DeviceId.LEFT, 0.6, 0.0, 0.05) is True
    assert len(joystick.rumble_events) == 1
    event = joystick.rumble_events[0]
    assert event.side == "left"
    assert event.amplitude == pytest.approx(0.6)
    assert event.duration_ms == 50


def test_gamepad_scan_error_clears_after_recovery():
    from types import SimpleNamespace

    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    manager = GamepadManager(
        SharedState(), GamepadConfig(synthetic=False), poll_hz=50
    )

    def fail_init():
        raise RuntimeError("sdl failed")

    manager._pygame = SimpleNamespace(
        joystick=SimpleNamespace(quit=lambda: None, init=fail_init, get_count=lambda: 0)
    )
    manager._scan()
    assert "sdl failed" in manager.error

    manager._pygame = SimpleNamespace(
        joystick=SimpleNamespace(quit=lambda: None, init=lambda: None, get_count=lambda: 0)
    )
    manager._scan()
    assert manager.error == ""


def test_gamepad_event_mode_uses_joystick_events_instead_of_periodic_scans(
    monkeypatch,
):
    import time
    from types import SimpleNamespace

    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    class FakeJoystick:
        @staticmethod
        def init():
            return None

        @staticmethod
        def quit():
            return None

        @staticmethod
        def get_count():
            return 0

    event_state = {"pending": False, "calls": 0, "requested": []}

    def get_events(types):
        event_state["calls"] += 1
        if event_state["pending"]:
            event_state["pending"] = False
            event_state["requested"].append(tuple(types))
            return [SimpleNamespace(type=1541)]
        return []

    class FakeEvent:
        @staticmethod
        def pump():
            return None

        @staticmethod
        def get(types):
            return get_events(types)

    pygame = SimpleNamespace(
        init=lambda: None,
        joystick=FakeJoystick,
        event=FakeEvent,
        JOYDEVICEADDED=1541,
        JOYDEVICEREMOVED=1542,
    )
    manager = GamepadManager(
        SharedState(),
        GamepadConfig(synthetic=False, hotplug_interval_s=0.05),
        poll_hz=250,
    )
    calls: list[float] = []
    monkeypatch.setattr(manager, "_load_pygame", lambda: pygame)
    monkeypatch.setattr(manager, "_scan", lambda: calls.append(time.monotonic()))
    manager.start()
    try:
        deadline = time.monotonic() + 2.0
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 1
        # With event support no periodic SDL joystick re-init scan runs.
        time.sleep(0.35)
        assert len(calls) == 1
        assert event_state["calls"] > 5

        event_state["pending"] = True
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 2
        assert event_state["requested"]
        assert set(event_state["requested"][0]) == {1541, 1542}
        time.sleep(0.1)
        assert len(calls) == 2
    finally:
        manager.stop()


def test_gamepad_without_event_support_keeps_periodic_rescans(monkeypatch):
    import time
    from types import SimpleNamespace

    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    class FakeJoystick:
        @staticmethod
        def init():
            return None

        @staticmethod
        def quit():
            return None

        @staticmethod
        def get_count():
            return 0

    class FakeEvent:
        @staticmethod
        def pump():
            return None

        @staticmethod
        def get(types):
            return []

    # Older pygame/SDL builds without joystick hotplug event constants.
    pygame = SimpleNamespace(
        init=lambda: None,
        joystick=FakeJoystick,
        event=FakeEvent,
    )
    manager = GamepadManager(
        SharedState(),
        GamepadConfig(synthetic=False, hotplug_interval_s=1.0),
        poll_hz=250,
    )
    manager.hotplug_interval_s = 0.05
    calls: list[float] = []
    monkeypatch.setattr(manager, "_load_pygame", lambda: pygame)
    monkeypatch.setattr(manager, "_scan", lambda: calls.append(time.monotonic()))
    manager.start()
    try:
        deadline = time.monotonic() + 2.0
        while len(calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) >= 3
        # Rescans stay rate-limited instead of running every poll iteration.
        assert calls[1] - calls[0] >= 0.03
        assert calls[2] - calls[1] >= 0.03
    finally:
        manager.stop()


def test_gamepad_reads_module_level_pygame_controller_constants():
    from types import SimpleNamespace

    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    class FakeJoystick:
        def __init__(self, axes, buttons):
            self.axes = axes
            self.buttons = buttons

        def get_axis(self, index):
            return self.axes.get(index, 0.0)

        def get_button(self, index):
            return index in self.buttons

    # pygame exposes CONTROLLER_AXIS_*/CONTROLLER_BUTTON_* at module level;
    # there is no pygame.CONTROLLER_AXIS namespace.
    pygame = SimpleNamespace(
        CONTROLLER_AXIS_LEFTX=0,
        CONTROLLER_AXIS_LEFTY=1,
        CONTROLLER_AXIS_RIGHTX=2,
        CONTROLLER_AXIS_RIGHTY=3,
        CONTROLLER_AXIS_TRIGGERLEFT=4,
        CONTROLLER_AXIS_TRIGGERRIGHT=5,
        CONTROLLER_BUTTON_A=0,
        CONTROLLER_BUTTON_B=1,
        CONTROLLER_BUTTON_BACK=4,
        CONTROLLER_BUTTON_GUIDE=5,
        CONTROLLER_BUTTON_START=6,
        CONTROLLER_BUTTON_LEFTSTICK=7,
        CONTROLLER_BUTTON_RIGHTSTICK=8,
        CONTROLLER_BUTTON_LEFTSHOULDER=9,
        CONTROLLER_BUTTON_RIGHTSHOULDER=10,
        CONTROLLER_BUTTON_DPAD_UP=11,
    )
    manager = GamepadManager(
        SharedState(),
        GamepadConfig(deadzone=0.0, trigger_threshold=0.5, invert_left_y=True),
    )
    manager._pygame = pygame
    left = SimpleNamespace(
        side="left",
        name="Left Pad",
        joystick=FakeJoystick(
            {0: 0.5, 1: 0.8, 2: -0.4, 3: 0.2, 4: 1.0},
            {0, 4, 9, 11},
        ),
    )
    item = manager._read_pad(left, int(DeviceId.LEFT))
    assert item.device_id == DeviceId.LEFT
    assert item.joystick_x == pytest.approx(0.5)
    assert item.joystick_y == pytest.approx(-0.8)
    assert item.trackpad_x == pytest.approx(-0.4)
    assert item.trackpad_y == pytest.approx(-0.2)
    assert item.trigger == pytest.approx(1.0)
    assert item.grip == pytest.approx(1.0)
    for button in (
        Buttons.A,
        Buttons.TRIGGER_CLICK,
        Buttons.TRIGGER_TOUCH,
        Buttons.GRIP_CLICK,
        Buttons.GRIP_TOUCH,
        Buttons.SELECT,
        Buttons.DPAD_UP,
    ):
        assert int(item.buttons) & int(button)

    right = SimpleNamespace(
        side="right",
        name="Right Pad",
        joystick=FakeJoystick({2: 0.25, 5: 0.3}, {1, 6, 10}),
    )
    item = manager._read_pad(right, int(DeviceId.RIGHT))
    assert item.device_id == DeviceId.RIGHT
    assert item.trigger == pytest.approx(0.3)
    assert item.grip == pytest.approx(1.0)
    assert int(item.buttons) & int(Buttons.B)
    assert int(item.buttons) & int(Buttons.START)
    assert int(item.buttons) & int(Buttons.GRIP_CLICK)
    assert not int(item.buttons) & int(Buttons.TRIGGER_CLICK)


def test_gamepad_manager_does_not_overlap_after_stop_timeout():
    from openvrcardboard.gamepad import GamepadManager
    from openvrcardboard.state import SharedState

    class StuckThread:
        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            pass

    manager = GamepadManager(
        SharedState(), GamepadConfig(synthetic=True), poll_hz=100
    )
    stuck = StuckThread()
    manager._running = True
    manager._thread = stuck
    manager.stop()
    assert manager._thread is stuck
    assert manager._stop.is_set()

    manager.start()
    assert manager._thread is stuck
    assert not manager.running
    assert manager._stop.is_set()

    stuck.alive = False
    manager.start()
    try:
        assert manager.running
        assert manager._thread is not stuck
        assert not manager._stop.is_set()
    finally:
        manager.stop()
    assert not manager.running


def test_overflowing_gamepad_inputs_are_sanitised():
    assert normalize_trigger(10**400) == 0.0
    config = GamepadConfig(deadzone=0.1, trigger_threshold=0.5)
    item = map_gamepad(
        int(DeviceId.LEFT),
        config,
        left_stick=(10**400, -(10**400)),
        right_stick=(10**400, 10**400),
        trigger=10**400,
        grip=-(10**400),
        pressed=set(),
    )
    assert item.joystick_x == 0.0
    assert item.joystick_y == 0.0
    assert item.trackpad_x == 0.0
    assert item.trackpad_y == 0.0
    assert item.trigger == 0.0
    assert item.grip == 0.0
