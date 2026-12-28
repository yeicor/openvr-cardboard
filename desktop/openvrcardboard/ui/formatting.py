"""Pure helpers that turn live runtime snapshots into glanceable summaries."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional


def _finite_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _finite_int(value, default: int = 0) -> int:
    return int(_finite_float(value, default))


@dataclass(frozen=True, slots=True)
class Summary:
    value: str
    detail: str = ""
    tone: str = "muted"


def phone_is_connected(status, now: Optional[float] = None) -> bool:
    address = str(getattr(status, "phone_address", "") or "")
    last_seen = float(getattr(status, "phone_last_seen", 0.0) or 0.0)
    current = time.monotonic() if now is None else float(now)
    return (
        bool(address)
        and math.isfinite(last_seen)
        and last_seen > 0.0
        and math.isfinite(current)
        and (current - last_seen) <= 3.0
    )


def camera_summary(tracking: dict) -> Summary:
    camera = tracking.get("camera") or {}
    running = bool(tracking.get("running", False))
    if camera.get("error"):
        return Summary("Camera error", str(camera["error"]), "bad")
    if camera.get("opened"):
        source = str(camera.get("source") or "webcam")
        fourcc = str(camera.get("fourcc") or "")
        width = _finite_int(camera.get("width"))
        height = _finite_int(camera.get("height"))
        fps = _finite_float(camera.get("fps"))
        detail_parts = []
        if width and height:
            detail_parts.append(f"{width}×{height}")
        detail_parts.append(source)
        if fourcc:
            detail_parts.append(fourcc)
        dropped = _finite_int(camera.get("dropped_frames"))
        if dropped:
            detail_parts.append(f"{dropped} dropped")
        mode_ok = bool(camera.get("mode_ok", True))
        if not mode_ok:
            detail_parts.append("fallback mode")
        return Summary(
            f"{fps:.0f} fps",
            " · ".join(detail_parts),
            "ok" if mode_ok else "warn",
        )
    if running:
        return Summary("Waiting for camera", "Opening the capture device…", "warn")
    return Summary("Paused", "Tracking is stopped", "muted")


def tracker_summary(status, tracking: dict) -> Summary:
    marker_info = tracking.get("marker_status") or {}
    hands_enabled = bool(tracking.get("hands"))
    body_enabled = bool(tracking.get("body"))
    extras = []
    if hands_enabled:
        extras.append("hands " + ("visible" if status.hands_visible else "ready"))
    if body_enabled:
        extras.append("body " + ("visible" if status.body_visible else "ready"))

    if not tracking.get("markers"):
        detail = " · ".join(extras) if extras else "Hands and body tracking are off"
        return Summary("Markers off", detail, "muted")
    if marker_info.get("error"):
        return Summary("Tracker error", str(marker_info["error"]), "bad")
    if not tracking.get("running"):
        return Summary("Paused", "Tracking is stopped", "muted")

    marker_count = _finite_int(getattr(status, "marker_count", 0))
    boards = list(marker_info.get("boards") or [])
    if marker_count <= 0:
        detail = " · ".join(extras) if extras else "Show a marker board to the camera"
        return Summary("No boards visible", detail, "warn")

    states = []
    degraded = False
    for board in boards:
        name = str(board.get("name") or "?")
        state = str(board.get("state") or "?")
        states.append(f"{name.upper()} {state}")
        if state != "TRACKING":
            degraded = True
    detail_parts = []
    if states:
        detail_parts.append(" · ".join(states))
    detail_parts.extend(extras)
    total_boards = len(boards) if boards else 3
    return Summary(
        f"{marker_count} / {total_boards} boards",
        " · ".join(detail_parts) if detail_parts else "Board poses are streaming",
        "warn" if degraded else "ok",
    )


def phone_summary(
    status, runtime=None, *, now: Optional[float] = None
) -> Summary:
    if phone_is_connected(status, now=now):
        address = str(status.phone_address)
        rate = _finite_float(status.phone_rate_hz)
        accurate = bool(getattr(status, "phone_accurate", True))
        accuracy = "accurate" if accurate else "low accuracy"
        tone = "ok" if rate > 5.0 and accurate else "warn"
        return Summary(f"{rate:.0f} Hz", f"{address} · {accuracy}", tone)
    paired = 0
    store = getattr(runtime, "pairing_store", None)
    if store is not None:
        try:
            paired = int(store.count())
        except Exception:
            paired = 0
    if paired:
        return Summary("Not connected", f"{paired} paired phone(s) remembered", "muted")
    return Summary("No phone", "Pair the Android app to connect", "muted")


def link_summary(status) -> Summary:
    if status.driver_connected:
        info = status.driver_status or {}
        devices = info.get("device_count", "?")
        return Summary(
            "SteamVR connected",
            f"{devices} tracked device(s) · {status.driver_packets} state packets",
            "ok",
        )
    detail = f"{status.driver_packets} state packets sent"
    if status.driver_status:
        detail += " · waiting for SteamVR"
    return Summary("Waiting for SteamVR", detail, "warn")


def board_state_text(marker_info: dict) -> str:
    states = []
    for board in marker_info.get("boards") or []:
        name = str(board.get("name") or "?")
        state = str(board.get("state") or "?")
        states.append(f"{name.upper()}: {state}")
    return " · ".join(states)


__all__ = [
    "Summary",
    "board_state_text",
    "camera_summary",
    "link_summary",
    "phone_is_connected",
    "phone_summary",
    "tracker_summary",
]
