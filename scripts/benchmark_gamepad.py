#!/usr/bin/env python3
"""Measure gamepad polling, mapping and state-publication hot paths.

The effect of this optimization is tiny, but the benchmark numbers still
matter for regression tracking.  This harness uses deterministic fake joystick
objects and pygame constants so the same Python paths can be compared on one
machine without hardware or timer jitter.

Example:

    cd desktop
    python ../scripts/benchmark_gamepad.py
    python ../scripts/benchmark_gamepad.py --iterations 5000 --repeats 9
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard.config import GamepadConfig  # noqa: E402
from openvrcardboard.gamepad import GamepadManager, map_gamepad  # noqa: E402
from openvrcardboard.protocol import DeviceId  # noqa: E402
from openvrcardboard.state import SharedState  # noqa: E402


class _FakeJoystick:
    def __init__(self, side: str) -> None:
        self.side = side
        self.axes = {
            0: 0.5,
            1: 0.8,
            2: -0.4,
            3: 0.2,
            4: 1.0 if side == "left" else -1.0,
            5: 0.3,
        }
        self.buttons = {0, 4, 9, 11} if side == "left" else {1, 6, 10}

    def get_axis(self, index: int) -> float:
        return self.axes.get(index, 0.0)

    def get_button(self, index: int) -> bool:
        return index in self.buttons


_PYGAME = SimpleNamespace(
    CONTROLLER_AXIS_LEFTX=0,
    CONTROLLER_AXIS_LEFTY=1,
    CONTROLLER_AXIS_RIGHTX=2,
    CONTROLLER_AXIS_RIGHTY=3,
    CONTROLLER_AXIS_TRIGGERLEFT=4,
    CONTROLLER_AXIS_TRIGGERRIGHT=5,
    CONTROLLER_BUTTON_A=0,
    CONTROLLER_BUTTON_B=1,
    CONTROLLER_BUTTON_X=2,
    CONTROLLER_BUTTON_Y=3,
    CONTROLLER_BUTTON_BACK=4,
    CONTROLLER_BUTTON_GUIDE=5,
    CONTROLLER_BUTTON_START=6,
    CONTROLLER_BUTTON_LEFTSTICK=7,
    CONTROLLER_BUTTON_RIGHTSTICK=8,
    CONTROLLER_BUTTON_LEFTSHOULDER=9,
    CONTROLLER_BUTTON_RIGHTSHOULDER=10,
    CONTROLLER_BUTTON_DPAD_UP=11,
    CONTROLLER_BUTTON_DPAD_DOWN=12,
    CONTROLLER_BUTTON_DPAD_LEFT=13,
    CONTROLLER_BUTTON_DPAD_RIGHT=14,
)


def _measure(fn, iterations: int, repeats: int) -> float:
    for _ in range(min(200, max(1, iterations // 10))):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return float(statistics.median(samples))


def run_benchmark(
    iterations: int = 5000, repeats: int = 7
) -> dict[str, float | int]:
    state = SharedState()
    config = GamepadConfig(
        deadzone=0.1,
        trigger_threshold=0.5,
        invert_left_y=True,
        invert_right_y=True,
    )
    manager = GamepadManager(state, config)
    manager._pygame = _PYGAME
    left = SimpleNamespace(
        side="left",
        name="Left Pad",
        joystick=_FakeJoystick("left"),
    )
    right = SimpleNamespace(
        side="right",
        name="Right Pad",
        joystick=_FakeJoystick("right"),
    )
    left_id = int(DeviceId.LEFT)
    right_id = int(DeviceId.RIGHT)
    names = {left_id: "Left Pad", right_id: "Right Pad"}
    pressed = {"a", "back"}

    def two_reads():
        return (
            manager._read_pad(left, left_id),
            manager._read_pad(right, right_id),
        )

    inputs = {
        left_id: manager._read_pad(left, left_id),
        right_id: manager._read_pad(right, right_id),
    }
    stamp = [1.0]

    def publish():
        stamp[0] += 0.004
        state.set_gamepads(inputs, names, timestamp=stamp[0])

    def poll_cycle():
        stamp[0] += 0.004
        current_inputs = {
            left_id: manager._read_pad(left, left_id),
            right_id: manager._read_pad(right, right_id),
        }
        state.set_gamepads(current_inputs, names, timestamp=stamp[0])

    results: dict[str, float | int] = {
        "iterations": iterations,
        "repeats": repeats,
        "read_pad_left_us": round(
            _measure(lambda: manager._read_pad(left, left_id), iterations, repeats),
            3,
        ),
        "read_pad_right_us": round(
            _measure(lambda: manager._read_pad(right, right_id), iterations, repeats),
            3,
        ),
        "read_two_pads_us": round(_measure(two_reads, iterations, repeats), 3),
        "map_gamepad_us": round(
            _measure(
                lambda: map_gamepad(
                    left_id,
                    config,
                    (0.5, 0.8),
                    (-0.4, 0.2),
                    1.0,
                    0.0,
                    pressed,
                ),
                iterations,
                repeats,
            ),
            3,
        ),
        "set_gamepads_us": round(_measure(publish, iterations, repeats), 3),
        "poll_cycle_us": round(_measure(poll_cycle, iterations, repeats), 3),
    }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=5000)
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
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
