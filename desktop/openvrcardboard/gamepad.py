"""Xbox-style gamepad polling and VR controller input mapping.

Each physical gamepad drives one virtual controller: the left one by default
feeds the left hand and the right one the right hand. Inputs are published to
:class:`SharedState`, which the fusion worker merges under webcam/hand inputs
(real gamepads win). Driver haptics are routed back to the matching pad.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from .config import GamepadConfig
from .mathutil import clamp
from .protocol import Buttons, ControllerInput, DeviceId
from .state import SharedState

LOGGER = logging.getLogger(__name__)


class GamepadUnavailable(RuntimeError):
    """Raised when pygame is not installed."""


@dataclass(slots=True)
class GamepadInfo:
    index: int
    name: str
    side: str = ""
    guid: str = ""


@dataclass(slots=True)
class _Pad:
    index: int
    side: str
    joystick: Any
    name: str = ""


@dataclass(slots=True)
class SyntheticRumble:
    """One rumble request received by a synthetic controller."""

    time: float
    side: str
    amplitude: float
    duration_ms: int


class SyntheticJoystick:
    """Minimal joystick object used by the deterministic gamepad script."""

    AXIS_LEFT_X = 0
    AXIS_LEFT_Y = 1
    AXIS_RIGHT_X = 2
    AXIS_RIGHT_Y = 3
    AXIS_TRIGGER_LEFT = 4
    AXIS_TRIGGER_RIGHT = 5
    AXIS_COUNT = 6
    BUTTON_A = 0
    BUTTON_B = 1
    BUTTON_X = 2
    BUTTON_Y = 3
    BUTTON_LEFT_SHOULDER = 9
    BUTTON_RIGHT_SHOULDER = 10
    BUTTON_LEFT_STICK = 7
    BUTTON_RIGHT_STICK = 8
    BUTTON_COUNT = 16

    def __init__(self, side: str, index: int):
        self.side = side
        self.index = int(index)
        self.name = f"Synthetic Xbox Controller ({side})"
        self.guid = "ovrc-synthetic-xbox"
        self.axes = [0.0] * self.AXIS_COUNT
        self.buttons = [False] * self.BUTTON_COUNT
        self.rumble_events: list[SyntheticRumble] = []
        self._lock = threading.Lock()

    def init(self) -> None:
        pass

    def get_name(self) -> str:
        return self.name

    def get_guid(self) -> str:
        return self.guid

    def get_axis(self, index: int) -> float:
        with self._lock:
            if 0 <= int(index) < len(self.axes):
                return float(self.axes[int(index)])
        return 0.0

    def get_button(self, index: int) -> bool:
        with self._lock:
            if 0 <= int(index) < len(self.buttons):
                return bool(self.buttons[int(index)])
        return False

    def set_state(self, axes: list[float], buttons: set[int]) -> None:
        with self._lock:
            self.axes = [float(value) for value in axes]
            self.buttons = [index in buttons for index in range(self.BUTTON_COUNT)]

    def rumble(self, low: float, high: float, duration_ms: int) -> bool:
        self.record_rumble(max(float(low), float(high)), duration_ms)
        return True

    def record_rumble(self, amplitude: float, duration_ms: int) -> None:
        event = SyntheticRumble(
            time=time.monotonic(),
            side=self.side,
            amplitude=clamp(amplitude, 0.0, 1.0),
            duration_ms=int(duration_ms),
        )
        with self._lock:
            self.rumble_events.append(event)
            del self.rumble_events[:-200]

    def stop_rumble(self) -> None:
        pass


SYNTHETIC_CYCLE_S = 8.0


def _pulse(phase: float, start: float, length: float) -> float:
    """Smooth pulse between 0 and 1 with a soft top."""
    if phase < start or phase > start + length:
        return 0.0
    position = (phase - start) / max(1e-6, length)
    return math.sin(math.pi * max(0.0, min(1.0, position))) ** 0.25


def synthetic_gamepad_state(elapsed: float, side: str) -> dict:
    """Deterministic Xbox controller script: sticks, buttons and deep triggers.

    Each 8 s cycle moves both sticks and presses buttons. The trigger pulses
    stay above 0.75 for about half a second, which is the threshold the
    ``openxr-simple-example`` demo uses to request haptic feedback.
    """
    t = float(elapsed)
    phase = t % SYNTHETIC_CYCLE_S
    offset = 0.0 if side == "left" else 4.0
    local = (phase + offset) % SYNTHETIC_CYCLE_S

    left_stick = (
        0.62 * math.sin(1.10 * t + (0.0 if side == "left" else 0.9)),
        0.48 * math.sin(0.70 * t + (0.4 if side == "left" else 1.8)),
    )
    right_stick = (
        0.55 * math.sin(0.90 * t + 1.2 + (0.0 if side == "left" else 1.1)),
        0.60 * math.cos(0.50 * t + (0.0 if side == "left" else 1.4)),
    )
    trigger = max(
        _pulse(local, 0.6, 1.4),
        0.0 if side == "left" else _pulse(local, 2.2, 0.9) * 0.4,
    )
    grip = 0.7 if 5.4 <= local <= 5.9 else 0.0

    pressed: set[str] = set()
    if 0.2 <= local <= 0.4:
        pressed.add("left_stick")
    if 2.45 <= local <= 2.7:
        pressed.add("guide")
    if 2.8 <= local <= 3.3:
        pressed.add("a")
    if 6.2 <= local <= 6.6:
        pressed.add("b")
    if 1.8 <= local <= 2.2:
        pressed.add("x")
    if 3.7 <= local <= 4.1:
        pressed.add("y")
    if 5.4 <= local <= 5.9:
        pressed.add("left_shoulder" if side == "left" else "right_shoulder")
    if 6.55 <= local <= 7.35:
        pressed.add("right_stick")
    if 7.0 <= local <= 7.3:
        pressed.add("dpad_left" if side == "left" else "dpad_right")
    if 4.4 <= local <= 4.6:
        pressed.add("start")

    return {
        "left_stick": left_stick,
        "right_stick": right_stick,
        "trigger": trigger,
        "grip": grip,
        "pressed": pressed,
    }


def normalize_trigger(value: float) -> float:
    """Map SDL trigger axes (-1..1 rest or 0..1 rest) to 0..1."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    if value < 0.0:
        return clamp((value + 1.0) / 2.0, 0.0, 1.0)
    return clamp(value, 0.0, 1.0)


def _finite(value: float, fallback: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return value if math.isfinite(value) else fallback


_BUTTON_MAP = {
    "a": Buttons.A,
    "b": Buttons.B,
    "x": Buttons.X,
    "y": Buttons.Y,
    "left_shoulder": Buttons.GRIP_CLICK,
    "right_shoulder": Buttons.GRIP_CLICK,
    "left_stick": Buttons.JOYSTICK_CLICK,
    "right_stick": Buttons.TRACKPAD_CLICK,
    "dpad_up": Buttons.DPAD_UP,
    "dpad_down": Buttons.DPAD_DOWN,
    "dpad_left": Buttons.DPAD_LEFT,
    "dpad_right": Buttons.DPAD_RIGHT,
    "start": Buttons.START,
    "back": Buttons.SELECT,
    "guide": Buttons.SYSTEM,
    "menu": Buttons.APPLICATION_MENU,
}

_BUTTON_BINDINGS = (
    ("CONTROLLER_BUTTON_A", 0, "a"),
    ("CONTROLLER_BUTTON_B", 1, "b"),
    ("CONTROLLER_BUTTON_X", 2, "x"),
    ("CONTROLLER_BUTTON_Y", 3, "y"),
    ("CONTROLLER_BUTTON_BACK", 4, "back"),
    ("CONTROLLER_BUTTON_GUIDE", 5, "guide"),
    ("CONTROLLER_BUTTON_START", 6, "start"),
    ("CONTROLLER_BUTTON_LEFTSTICK", 7, "left_stick"),
    ("CONTROLLER_BUTTON_RIGHTSTICK", 8, "right_stick"),
    ("CONTROLLER_BUTTON_LEFTSHOULDER", 9, "left_shoulder"),
    ("CONTROLLER_BUTTON_RIGHTSHOULDER", 10, "right_shoulder"),
    ("CONTROLLER_BUTTON_DPAD_UP", 11, "dpad_up"),
    ("CONTROLLER_BUTTON_DPAD_DOWN", 12, "dpad_down"),
    ("CONTROLLER_BUTTON_DPAD_LEFT", 13, "dpad_left"),
    ("CONTROLLER_BUTTON_DPAD_RIGHT", 14, "dpad_right"),
)

_AXIS_BINDINGS = (
    ("CONTROLLER_AXIS_LEFTX", 0),
    ("CONTROLLER_AXIS_LEFTY", 1),
    ("CONTROLLER_AXIS_RIGHTX", 2),
    ("CONTROLLER_AXIS_RIGHTY", 3),
)


def _read_axis(joystick: Any, index: Any) -> float:
    try:
        return float(joystick.get_axis(index))
    except Exception:
        return 0.0


def _apply_deadzone_finite(value: float, deadzone: float) -> float:
    """``apply_deadzone`` for values already converted to finite floats."""
    if deadzone <= 0.0:
        return -1.0 if value < -1.0 else 1.0 if value > 1.0 else value
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    scaled = (magnitude - deadzone) / (1.0 - deadzone)
    return math.copysign(1.0 if scaled > 1.0 else scaled, value)


def map_gamepad(
    device_id: int,
    config: GamepadConfig,
    left_stick: tuple[float, float],
    right_stick: tuple[float, float],
    trigger: float,
    grip: float,
    pressed: set[str],
) -> ControllerInput:
    """Convert semantic gamepad values to a driver controller input."""
    deadzone_value = _finite(config.deadzone, 0.0)
    deadzone = (
        0.0
        if deadzone_value < 0.0
        else 0.6 if deadzone_value > 0.6 else deadzone_value
    )
    threshold_value = _finite(config.trigger_threshold, 0.5)
    threshold = (
        0.0
        if threshold_value < 0.0
        else 1.0 if threshold_value > 1.0 else threshold_value
    )
    invert_y = config.invert_left_y if device_id == DeviceId.LEFT else config.invert_right_y
    stick_x = _apply_deadzone_finite(_finite(left_stick[0]), deadzone)
    stick_y = _apply_deadzone_finite(_finite(left_stick[1]), deadzone)
    if invert_y:
        stick_y = -stick_y
    pad_x = _apply_deadzone_finite(_finite(right_stick[0]), deadzone)
    pad_y = _apply_deadzone_finite(_finite(right_stick[1]), deadzone)
    if invert_y:
        pad_y = -pad_y

    trigger_value = _finite(trigger, 0.0)
    if trigger_value < 0.0:
        trigger_value = 0.0
    elif trigger_value > 1.0:
        trigger_value = 1.0
    grip_value = _finite(grip, 0.0)
    if grip_value < 0.0:
        grip_value = 0.0
    elif grip_value > 1.0:
        grip_value = 1.0
    buttons = Buttons(0)
    if trigger_value >= threshold:
        buttons |= Buttons.TRIGGER_CLICK
    if grip_value >= threshold:
        buttons |= Buttons.GRIP_CLICK
    if trigger_value > 0.0:
        buttons |= Buttons.TRIGGER_TOUCH
    if grip_value > 0.0:
        buttons |= Buttons.GRIP_TOUCH

    for name in pressed:
        flag = _BUTTON_MAP.get(name.lower())
        if flag is not None:
            buttons |= flag

    return ControllerInput(
        device_id,
        buttons,
        trigger_value,
        grip_value,
        stick_x,
        stick_y,
        pad_x,
        pad_y,
    )


class GamepadManager:
    """Polls pygame joysticks and publishes controller inputs."""

    def __init__(
        self,
        state: SharedState,
        config: GamepadConfig,
        poll_hz: Optional[int] = None,
    ):
        self.state = state
        self.config = config
        if poll_hz is None:
            poll_hz = int(getattr(config, "poll_hz", 250))
        self.poll_hz = max(20, int(poll_hz))
        self.hotplug_interval_s = max(
            0.25, float(getattr(config, "hotplug_interval_s", 1.0))
        )
        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._pygame: Any = None
        self._pads: dict[str, _Pad] = {}
        self._all: list[GamepadInfo] = []
        self._error = ""
        self._last_scan = 0.0
        self._synthetic_started = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    @property
    def error(self) -> str:
        return self._error

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            old = self._thread
            if old is not None:
                if old.is_alive():
                    LOGGER.warning(
                        "gamepad manager is still stopping; not starting another poller"
                    )
                    return
                self._thread = None
            self._stop.clear()
            self._running = True
            self._error = ""
            self._last_scan = 0.0
            thread = threading.Thread(
                target=self._loop, name="openvrcardboard-gamepad", daemon=True
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                self._running = False
                self._stop.set()
                raise
        LOGGER.info(
            "gamepad manager started (%s)",
            "synthetic controllers" if self.config.synthetic else "pygame joysticks",
        )

    def stop(self) -> None:
        with self._lifecycle_lock:
            thread = self._thread
            if not self._running and thread is None:
                return
            self._running = False
            self._stop.set()
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
                if not thread.is_alive():
                    self._thread = None
            self._pads.clear()
            try:
                self.state.set_gamepads({}, {}, timestamp=time.monotonic())
            except Exception:
                pass
            LOGGER.info("gamepad manager stopped")

    def __enter__(self) -> "GamepadManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # pygame plumbing
    # ------------------------------------------------------------------
    @staticmethod
    def _load_pygame():
        try:
            import pygame
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise GamepadUnavailable(
                "gamepad support needs the 'pygame' package"
            ) from exc
        return pygame

    def _scan(self) -> None:
        pygame = self._pygame
        try:
            pygame.joystick.quit()
            pygame.joystick.init()
        except Exception as exc:
            self._error = f"could not initialise joysticks: {exc}"
            return

        count = 0
        try:
            count = int(pygame.joystick.get_count())
        except Exception:
            count = 0

        infos: list[GamepadInfo] = []
        pads: dict[str, _Pad] = {}
        scan_error = ""
        for index in range(count):
            try:
                joystick = pygame.joystick.Joystick(index)
                joystick.init()
            except Exception as exc:
                LOGGER.debug("could not open gamepad %d: %s", index, exc)
                if not scan_error:
                    scan_error = f"could not open gamepad {index}: {exc}"
                continue
            name = ""
            guid = ""
            try:
                name = joystick.get_name()
                guid = joystick.get_guid()
            except Exception:
                pass
            infos.append(GamepadInfo(index=index, name=name or f"gamepad {index}", guid=guid))
        self._all = infos

        wanted = {
            "left": int(self.config.left_index),
            "right": int(self.config.right_index),
        }
        for side, wanted_index in wanted.items():
            chosen: Optional[GamepadInfo] = None
            for info in infos:
                if info.index == wanted_index:
                    chosen = info
                    break
            if chosen is None:
                # Use the first pad not already bound to the other side.
                used = {pad.index for pad in pads.values()}
                available = [info for info in infos if info.index not in used]
                if available:
                    chosen = available[0]
            if chosen is None:
                continue
            try:
                joystick = pygame.joystick.Joystick(chosen.index)
                joystick.init()
            except Exception as exc:
                scan_error = f"could not open gamepad {chosen.index}: {exc}"
                continue
            pads[side] = _Pad(index=chosen.index, side=side, joystick=joystick, name=chosen.name)
            chosen.side = side

        self._error = scan_error
        changed = {side: pad.index for side, pad in pads.items()} != {
            side: pad.index for side, pad in self._pads.items()
        }
        self._pads = pads
        if changed:
            names = {pad.index: pad.name for pad in pads.values()}
            self.state.set_gamepads({}, names, timestamp=time.monotonic())
            LOGGER.info(
                "gamepads: %s",
                ", ".join(f"{side}={pad.name}" for side, pad in pads.items()) or "none",
            )

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------
    def _synthetic_loop(self) -> None:
        left_index = int(self.config.left_index)
        right_index = int(self.config.right_index)
        self._pads = {
            "left": _Pad(
                index=left_index,
                side="left",
                joystick=SyntheticJoystick("left", left_index),
                name=f"Synthetic Xbox Controller ({left_index})",
            ),
            "right": _Pad(
                index=right_index,
                side="right",
                joystick=SyntheticJoystick("right", right_index),
                name=f"Synthetic Xbox Controller ({right_index})",
            ),
        }
        self._all = [
            GamepadInfo(index=left_index, name=self._pads["left"].name, side="left", guid="ovrc-synthetic-xbox"),
            GamepadInfo(index=right_index, name=self._pads["right"].name, side="right", guid="ovrc-synthetic-xbox"),
        ]
        names = {
            int(DeviceId.LEFT): self._pads["left"].name,
            int(DeviceId.RIGHT): self._pads["right"].name,
        }
        self._error = ""
        self.state.set_gamepads({}, names, timestamp=time.monotonic())
        LOGGER.info("synthetic Xbox controllers active")

        self._synthetic_started = time.monotonic()
        period = 1.0 / self.poll_hz
        next_time = self._synthetic_started
        button_ids = {
            "a": SyntheticJoystick.BUTTON_A,
            "b": SyntheticJoystick.BUTTON_B,
            "x": SyntheticJoystick.BUTTON_X,
            "y": SyntheticJoystick.BUTTON_Y,
            "left_stick": SyntheticJoystick.BUTTON_LEFT_STICK,
            "right_stick": SyntheticJoystick.BUTTON_RIGHT_STICK,
        }
        while not self._stop.is_set():
            now = time.monotonic()
            elapsed = now - self._synthetic_started
            inputs: dict[int, ControllerInput] = {}
            for side, pad in list(self._pads.items()):
                scripted = synthetic_gamepad_state(elapsed, side)
                shoulder = (
                    SyntheticJoystick.BUTTON_LEFT_SHOULDER
                    if side == "left"
                    else SyntheticJoystick.BUTTON_RIGHT_SHOULDER
                )
                pressed_ids = {
                    button_ids[name]
                    for name in scripted["pressed"]
                    if name in button_ids
                }
                if scripted["grip"] > 0.0:
                    pressed_ids.add(shoulder)
                pad.joystick.set_state(
                    [
                        scripted["left_stick"][0],
                        scripted["left_stick"][1],
                        scripted["right_stick"][0],
                        scripted["right_stick"][1],
                        scripted["trigger"],
                        scripted["trigger"],
                    ],
                    pressed_ids,
                )
                device_id = int(
                    DeviceId.LEFT if side == "left" else DeviceId.RIGHT
                )
                inputs[device_id] = map_gamepad(
                    device_id,
                    self.config,
                    scripted["left_stick"],
                    scripted["right_stick"],
                    scripted["trigger"],
                    scripted["grip"],
                    scripted["pressed"],
                )
            self.state.set_gamepads(inputs, names, timestamp=now)

            next_time += period
            delay = next_time - time.monotonic()
            if delay > 0.0:
                self._stop.wait(delay)
            else:
                next_time = time.monotonic()

    def _supports_hotplug_events(self, pygame: Any) -> bool:
        event = getattr(pygame, "event", None)
        return (
            callable(getattr(event, "get", None))
            and getattr(pygame, "JOYDEVICEADDED", None) is not None
            and getattr(pygame, "JOYDEVICEREMOVED", None) is not None
        )

    def _poll_hotplug_events(self, pygame: Any) -> bool:
        """Return whether SDL queued a joystick add/remove event."""
        event = getattr(pygame, "event", None)
        getter = getattr(event, "get", None)
        added = getattr(pygame, "JOYDEVICEADDED", None)
        removed = getattr(pygame, "JOYDEVICEREMOVED", None)
        if not callable(getter) or added is None or removed is None:
            return False
        try:
            events = getter([int(added), int(removed)])
        except Exception:
            return False
        return bool(events)

    def _loop(self) -> None:
        if self.config.synthetic:
            self._synthetic_loop()
            return
        try:
            pygame = self._load_pygame()
        except GamepadUnavailable as exc:
            self._error = str(exc)
            self.state.add_note(str(exc))
            LOGGER.warning("%s", exc)
            self._running = False
            return
        self._pygame = pygame
        try:
            pygame.init()
            pygame.joystick.init()
        except Exception as exc:
            self._error = f"could not initialise pygame: {exc}"
            self.state.add_note(self._error)
            LOGGER.warning("%s", exc)
            self._running = False
            return

        hotplug_events = self._supports_hotplug_events(pygame)
        period = 1.0 / self.poll_hz
        next_time = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            # Hotplug scans are rate-limited even when no pad is connected.
            # Re-initialising SDL's joystick subsystem on every poll iteration
            # burned a full CPU core and starved the Qt event loop; on SDL2
            # event builds even a once-per-second full re-init can stall for
            # ~100 ms, so prefer joystick add/remove events there.
            if self._last_scan == 0.0 or (
                not hotplug_events
                and now - self._last_scan >= self.hotplug_interval_s
            ):
                self._last_scan = now
                try:
                    self._scan()
                except Exception as exc:
                    self._error = f"gamepad scan failed: {exc}"
                    LOGGER.debug("gamepad scan failed: %s", exc)
            try:
                pygame.event.pump()
            except Exception:
                pass
            if hotplug_events and self._poll_hotplug_events(pygame):
                self._last_scan = time.monotonic()
                try:
                    self._scan()
                except Exception as exc:
                    self._error = f"gamepad scan failed: {exc}"
                    LOGGER.debug("gamepad scan failed: %s", exc)

            inputs: dict[int, ControllerInput] = {}
            names: dict[int, str] = {}
            for side, pad in list(self._pads.items()):
                device_id = int(DeviceId.LEFT if side == "left" else DeviceId.RIGHT)
                try:
                    inputs[device_id] = self._read_pad(pad, device_id)
                except Exception as exc:
                    LOGGER.debug("gamepad %s read failed: %s", pad.name, exc)
                names[device_id] = pad.name
            self.state.set_gamepads(inputs, names, timestamp=now)

            next_time += period
            delay = next_time - time.monotonic()
            if delay > 0.0:
                self._stop.wait(delay)
            else:
                next_time = time.monotonic()

    def _read_pad(self, pad: _Pad, device_id: int) -> ControllerInput:
        pygame = self._pygame
        joystick = pad.joystick

        axes: list[float] = []
        for attr_name, fallback in _AXIS_BINDINGS:
            index = getattr(pygame, attr_name, None)
            if index is None:
                index = fallback
            axes.append(_read_axis(joystick, index))
        if pad.side == "left":
            trigger_attr = "CONTROLLER_AXIS_TRIGGERLEFT"
            trigger_fallback = 4
        else:
            trigger_attr = "CONTROLLER_AXIS_TRIGGERRIGHT"
            trigger_fallback = 5
        trigger_index = getattr(pygame, trigger_attr, None)
        if trigger_index is None:
            trigger_index = trigger_fallback
        trigger = normalize_trigger(_read_axis(joystick, trigger_index))

        pressed: set[str] = set()
        for attr_name, fallback, binding in _BUTTON_BINDINGS:
            index = getattr(pygame, attr_name, None)
            if index is None:
                index = fallback
            try:
                selected = bool(joystick.get_button(index))
            except Exception:
                selected = False
            if selected:
                pressed.add(binding)

        grip = 1.0 if f"{pad.side}_shoulder" in pressed else 0.0
        return map_gamepad(
            device_id,
            self.config,
            (axes[0], axes[1]),
            (axes[2], axes[3]),
            trigger,
            grip,
            pressed,
        )

    # ------------------------------------------------------------------
    # Haptics
    # ------------------------------------------------------------------
    def rumble(self, device_id: int, amplitude: float, frequency: float = 0.0, duration: float = 0.05) -> bool:
        side = "left" if int(device_id) == int(DeviceId.LEFT) else "right"
        pad = self._pads.get(side)
        if pad is None or not self.config.rumble:
            return False
        amplitude_value = _finite(amplitude, math.nan)
        duration_value = _finite(duration, math.nan)
        if not math.isfinite(amplitude_value) or not math.isfinite(duration_value):
            return False
        amplitude = clamp(amplitude_value, 0.0, 1.0)
        duration_ms = int(max(10.0, min(2000.0, duration_value * 1000.0)))
        try:
            return bool(pad.joystick.rumble(amplitude, amplitude, duration_ms))
        except Exception as exc:
            LOGGER.debug("gamepad rumble failed: %s", exc)
        return False

    def stop_rumble(self) -> None:
        for pad in self._pads.values():
            try:
                pad.joystick.stop_rumble()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def devices(self) -> list[GamepadInfo]:
        return [
            GamepadInfo(index=info.index, name=info.name, side=info.side, guid=info.guid)
            for info in self._all
        ]

    def status(self) -> dict:
        haptics = self._haptic_status()
        return {
            "running": self._running,
            "error": self._error,
            "synthetic": bool(self.config.synthetic),
            "pads": {
                side: {"index": pad.index, "name": pad.name}
                for side, pad in self._pads.items()
            },
            "haptics": haptics,
        }

    def _haptic_status(self) -> dict:
        events: list[SyntheticRumble] = []
        for pad in self._pads.values():
            joystick = pad.joystick
            if isinstance(joystick, SyntheticJoystick):
                events.extend(joystick.rumble_events)
        events.sort(key=lambda item: item.time)
        counts = {
            "left": sum(1 for event in events if event.side == "left"),
            "right": sum(1 for event in events if event.side == "right"),
        }
        last = events[-1] if events else None
        return {
            "supported": bool(self.config.rumble),
            "count": len(events),
            "left": counts["left"],
            "right": counts["right"],
            "last": (
                {
                    "side": last.side,
                    "amplitude": round(last.amplitude, 3),
                    "duration_ms": last.duration_ms,
                    "age_s": round(max(0.0, time.monotonic() - last.time), 3),
                }
                if last is not None
                else None
            ),
            "events": [
                {
                    "side": event.side,
                    "amplitude": round(event.amplitude, 3),
                    "duration_ms": event.duration_ms,
                }
                for event in events[-20:]
            ],
        }
