"""User-facing setup checks for the desktop application.

The runtime already exposes low-level counters (camera frame rate, phone rate,
driver connection, ...).  This module turns the configuration and live runtime
state into a short, ordered report: what is ready, what needs attention, and
which one-click action fixes it.  The preview page overlays only the warnings
and errors; diagnostics and the CLI can inspect the full report.

It is deliberately Qt-free so it can be exercised from the CLI, diagnostics
JSON and unit tests without a display server.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import integration
from .config import AppConfig, resolve_relative, validate_config

SETUP_STATE_OK = "ok"
SETUP_STATE_INFO = "info"
SETUP_STATE_WARN = "warn"
SETUP_STATE_BAD = "bad"

_NEEDS_ACTION = (SETUP_STATE_BAD, SETUP_STATE_WARN)


@dataclass(frozen=True, slots=True)
class SetupItem:
    """One checklist row for the desktop setup guide."""

    id: str
    title: str
    state: str
    summary: str
    guidance: str = ""
    action: str = ""
    action_label: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "state": self.state,
            "summary": self.summary,
            "guidance": self.guidance,
            "action": self.action,
            "action_label": self.action_label,
        }


@dataclass(frozen=True, slots=True)
class SetupReport:
    """Ordered checklist, the recommended next step and status counts."""

    items: tuple[SetupItem, ...]
    next_item: Optional[SetupItem] = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok_count(self) -> int:
        return sum(1 for item in self.items if item.state == SETUP_STATE_OK)

    @property
    def action_count(self) -> int:
        return sum(1 for item in self.items if item.state in _NEEDS_ACTION)

    @property
    def total_count(self) -> int:
        return len(self.items)

    @property
    def summary(self) -> str:
        if self.action_count:
            return f"{self.action_count} setup item(s) need attention"
        return f"{self.ok_count}/{self.total_count} checks ready"

    def item(self, item_id: str) -> Optional[SetupItem]:
        for item in self.items:
            if item.id == item_id:
                return item
        return None

    def items_by_state(self, state: str) -> tuple[SetupItem, ...]:
        return tuple(item for item in self.items if item.state == state)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "ok_count": self.ok_count,
            "action_count": self.action_count,
            "total_count": self.total_count,
            "next_item": self.next_item.to_dict() if self.next_item else None,
            "warnings": list(self.warnings),
            "items": [item.to_dict() for item in self.items],
        }


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _safe_status(runtime, status, tracking):
    if status is not None and tracking is not None:
        return status, tracking
    try:
        if status is None:
            status = runtime.status()
    except Exception:
        status = None
    try:
        if tracking is None:
            tracking = runtime.tracking_status()
    except Exception:
        tracking = None
    return status, tracking


def _camera_calibration_warning(warnings: list[str]) -> bool:
    return any(
        "could not load camera calibration" in warning
        or ("camera calibration" in warning and "unusable" in warning)
        for warning in warnings
    )


def _call_optional(obj, name: str, default=None):
    getter = getattr(obj, name, None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            return default
    return getattr(obj, name, default)


def _phone_camera_fov(receiver, config: AppConfig) -> float:
    try:
        fov = float(_call_optional(receiver, "horizontal_fov", 0.0) or 0.0)
    except (TypeError, ValueError, OverflowError):
        fov = 0.0
    if 10.0 <= fov <= 150.0:
        return fov
    try:
        configured = float(getattr(config.camera, "horizontal_fov_deg", 65.0))
    except (TypeError, ValueError, OverflowError):
        configured = 65.0
    return configured if 10.0 <= configured <= 150.0 else 65.0


def _phone_calibration_active(store, camera_key: str, width=1, height=1) -> bool:
    if store is None or not camera_key:
        return False
    checker = getattr(store, "get", None)
    if not callable(checker):
        return False
    try:
        frame_width = max(1, int(width or 1))
        frame_height = max(1, int(height or 1))
        return checker(camera_key, frame_width, frame_height) is not None
    except Exception:
        return False


def _phone_calibration_count(store) -> int:
    if store is None:
        return 0
    counter = getattr(store, "count", None)
    if callable(counter):
        try:
            return int(counter())
        except Exception:
            return 0
    entries = getattr(store, "_entries", {})
    try:
        return len(entries)
    except Exception:
        return 0


def _integration_state_path(
    base_dir: Path, integration_state_path: Optional[Path]
) -> Path:
    if integration_state_path is not None:
        return Path(integration_state_path).expanduser()
    return base_dir / "integration.json"


def _bundled_openxr_prefix() -> Optional[Path]:
    try:
        _driver, prefix = integration.bundled_paths()
    except Exception:
        return None
    return Path(prefix) if prefix is not None else None


def _missing_openxr_guidance() -> str:
    return (
        "The bundled OpenXR runtime files are missing. Install the complete "
        "portable Linux package that includes the runtime, then open the "
        "integration dialog and register it."
    )


def _shallow_dataclass_copy(value: Any) -> Any:
    clone = object.__new__(type(value))
    clone.__dict__.update(value.__dict__)
    return clone


def _clone_config_for_validation(config: AppConfig) -> AppConfig:
    """Copy the dataclass tree without deep-copying untouched value lists."""
    clone = _shallow_dataclass_copy(config)
    clone.driver = _shallow_dataclass_copy(config.driver)
    clone.camera = _shallow_dataclass_copy(config.camera)
    clone.tracking = _shallow_dataclass_copy(config.tracking)
    boards = config.tracking.boards
    boards_clone = _shallow_dataclass_copy(boards)
    boards_clone.hmd = _shallow_dataclass_copy(boards.hmd)
    boards_clone.left = _shallow_dataclass_copy(boards.left)
    boards_clone.right = _shallow_dataclass_copy(boards.right)
    clone.tracking.boards = boards_clone
    clone.phone = _shallow_dataclass_copy(config.phone)
    clone.phone.lens = _shallow_dataclass_copy(config.phone.lens)
    clone.gamepad = _shallow_dataclass_copy(config.gamepad)
    clone.openxr = _shallow_dataclass_copy(config.openxr)
    clone.ui = _shallow_dataclass_copy(config.ui)
    return clone


def _integration_status_is_default() -> bool:
    status_fn = getattr(integration, "status", None)
    return (
        getattr(status_fn, "__module__", None) == integration.__name__
        and getattr(status_fn, "__qualname__", None) == "status"
    )


def evaluate_setup(
    config: AppConfig,
    *,
    runtime=None,
    base_dir: Optional[Path] = None,
    status=None,
    tracking: Optional[dict] = None,
    validation_warnings: Optional[list[str]] = None,
    integration_state_path: Optional[Path] = None,
    check_integration: bool = True,
    steamvr: Optional[Path | str] = None,
) -> SetupReport:
    """Build the setup checklist from *config* and optional live *runtime*."""
    cfg = config
    base = (
        Path(base_dir)
        if base_dir is not None
        else Path(getattr(runtime, "base_dir", Path.cwd()))
    )
    if validation_warnings is None:
        probe = _clone_config_for_validation(cfg)
        try:
            validation_warnings = validate_config(probe)
        except Exception as exc:  # pragma: no cover - defensive
            validation_warnings = [f"configuration validation failed: {exc}"]
    warnings = [str(item) for item in (validation_warnings or [])]
    runtime_warnings = [str(item) for item in getattr(runtime, "warnings", []) or []]
    status, tracking = _safe_status(runtime, status, tracking)
    tracking = tracking or {}
    camera_info = dict(tracking.get("camera") or {})
    runtime_running = bool(getattr(runtime, "running", False))
    tracking_running = bool(tracking.get("running", False))

    items: list[SetupItem] = []

    if warnings:
        items.append(
            SetupItem(
                id="config",
                title="Configuration warnings",
                state=SETUP_STATE_WARN,
                summary="; ".join(warnings[:3])
                + ("…" if len(warnings) > 3 else ""),
                guidance="Review the values in Settings; invalid entries were "
                "clamped to safe defaults.",
                action="open_settings",
                action_label="Open settings…",
            )
        )

    # -- Camera -----------------------------------------------------------
    if camera_info.get("error"):
        camera_item = SetupItem(
            id="camera",
            title="Camera",
            state=SETUP_STATE_BAD,
            summary=str(camera_info["error"]),
            guidance="Check that the camera is connected and not used by "
            "another application, or choose another capture device in Settings.",
            action="settings_camera",
            action_label="Camera settings…",
        )
    elif runtime is not None and runtime_running and tracking_running:
        if camera_info.get("opened"):
            source = str(camera_info.get("source") or cfg.camera.source or "webcam")
            resolution = (
                f"{camera_info.get('width', 0)}×{camera_info.get('height', 0)}"
                if camera_info.get("width")
                else ""
            )
            detail = f"{source}"
            if resolution:
                detail += f" · {resolution}"
            fps = _finite_float(camera_info.get("fps"))
            if fps:
                detail += f" · {fps:.1f} fps"
            camera_item = SetupItem(
                id="camera",
                title="Camera",
                state=SETUP_STATE_OK,
                summary=f"Streaming from {detail}",
                action="settings_camera",
                action_label="Camera settings…",
            )
        else:
            camera_item = SetupItem(
                id="camera",
                title="Camera",
                state=SETUP_STATE_WARN,
                summary="Waiting for the first camera frame",
                guidance="The camera has not delivered a frame yet. Give it a "
                "moment, check the connection, or pick another device in Settings.",
                action="settings_camera",
                action_label="Camera settings…",
            )
    elif runtime is not None and runtime_running and not tracking_running:
        camera_item = SetupItem(
            id="camera",
            title="Camera",
            state=SETUP_STATE_INFO,
            summary="Tracking is paused",
            guidance="Press Start tracking to open the camera and resume marker, "
            "hand and body tracking.",
            action="start_tracking",
            action_label="Start tracking",
        )
    else:
        camera_item = SetupItem(
            id="camera",
            title="Camera",
            state=SETUP_STATE_INFO,
            summary=f"Configured for {cfg.camera.source} "
            f"{cfg.camera.width}×{cfg.camera.height} @ {cfg.camera.fps} fps",
            guidance="Live camera health is checked once tracking starts.",
            action="settings_camera",
            action_label="Camera settings…",
        )
    items.append(camera_item)

    # -- Camera calibration ----------------------------------------------
    active_source = str(camera_info.get("source") or "")
    if cfg.camera.source == "synthetic":
        calibration_item = SetupItem(
            id="calibration",
            title="Camera calibration",
            state=SETUP_STATE_OK,
            summary="Built-in synthetic scene (known lens model)",
            guidance="The synthetic camera already uses exact intrinsics, so no "
            "chessboard calibration is needed.",
        )
    elif active_source == "phone":
        receiver = getattr(runtime, "phone_camera", None)
        store = getattr(runtime, "phone_calibrations", None)
        camera_key = str(_call_optional(receiver, "camera_key", "") or "").strip()
        phone_name = str(
            _call_optional(receiver, "camera_name", "") or "Phone camera"
        ).strip()
        calibrated = _phone_calibration_active(
            store,
            camera_key,
            camera_info.get("width", 1),
            camera_info.get("height", 1),
        )
        if calibrated:
            calibration_item = SetupItem(
                id="calibration",
                title="Camera calibration",
                state=SETUP_STATE_OK,
                summary=f"Using saved calibration for {phone_name}",
                guidance="The phone's calibrated lens intrinsics are active for "
                "tracking. Recalibrate if its focus, zoom or resolution changes.",
                action="calibrate_phone_camera",
                action_label="Recalibrate phone…",
            )
        else:
            phone_fov = _phone_camera_fov(receiver, cfg)
            calibration_item = SetupItem(
                id="calibration",
                title="Camera calibration",
                state=SETUP_STATE_OK,
                summary=(
                    f"Default phone calibration active ({phone_fov:.1f}° FOV)"
                ),
                guidance="The uncalibrated phone uses centered default pinhole "
                "intrinsics derived from its field of view. Run the chessboard "
                "calibration later for the best depth accuracy.",
                action="calibrate_phone_camera",
                action_label="Calibrate phone…",
            )
    else:
        calibration_path = resolve_relative(cfg.camera.calibration_file, base)
        fov = _finite_float(cfg.camera.horizontal_fov_deg, 65.0)
        if _camera_calibration_warning(runtime_warnings):
            calibration_item = SetupItem(
                id="calibration",
                title="Camera calibration",
                state=SETUP_STATE_OK,
                summary=(
                    f"Default camera calibration active ({fov:g}° FOV; "
                    f"ignored {calibration_path.name})"
                ),
                guidance="The saved calibration file is not usable for this "
                "camera, so the default centered pinhole intrinsics are active. "
                "Recalibrate whenever convenient for more accurate depth.",
                action="calibrate_camera",
                action_label="Recalibrate…",
            )
        elif calibration_path.is_file():
            calibration_item = SetupItem(
                id="calibration",
                title="Camera calibration",
                state=SETUP_STATE_OK,
                summary=f"Using {calibration_path.name}",
                guidance="Lens intrinsics are loaded. Recalibrate if the camera, "
                "resolution or focus distance changes.",
                action="calibrate_camera",
                action_label="Recalibrate…",
            )
        else:
            calibration_item = SetupItem(
                id="calibration",
                title="Camera calibration",
                state=SETUP_STATE_OK,
                summary=f"Default camera calibration active ({fov:g}° FOV)",
                guidance="No saved calibration is needed to start; the default "
                "centered pinhole intrinsics remain active. Calibrate the camera "
                "with a printed chessboard for the best marker, hand and body "
                "poses.",
                action="calibrate_camera",
                action_label="Calibrate camera…",
            )
    items.append(calibration_item)

    # -- Tracking engines ------------------------------------------------
    if runtime is not None:
        unavailable: list[str] = []
        enabled: list[str] = []

        def engine_ready(engine: str, package: str) -> bool:
            # While the tracking worker runs, its availability methods are
            # authoritative (they also catch model/dictionary init failures).
            # Before Start the trackers are created lazily, so inspect the
            # optional dependency instead of reporting a false failure.
            if tracking_running:
                probe = getattr(runtime, f"{engine}_available", None)
                if callable(probe):
                    try:
                        return bool(probe())
                    except Exception:
                        return False
            if engine == "markers":
                try:
                    import cv2

                    return hasattr(cv2, "aruco")
                except Exception:
                    return False
            try:
                return importlib.util.find_spec(package) is not None
            except Exception:
                return False

        if cfg.tracking.markers_enabled:
            enabled.append("Markers")
            if not engine_ready("markers", "cv2"):
                unavailable.append("ArUco markers (OpenCV contrib)")
        if cfg.tracking.hands_enabled:
            enabled.append("Hands")
            if not engine_ready("hands", "mediapipe"):
                unavailable.append("MediaPipe hands")
        if cfg.tracking.body_enabled:
            enabled.append("Body")
            if not engine_ready("body", "mediapipe"):
                unavailable.append("MediaPipe body")
        if unavailable:
            items.append(
                SetupItem(
                    id="tracking_engines",
                    title="Tracking engines",
                    state=SETUP_STATE_BAD,
                    summary="Unavailable: " + ", ".join(unavailable),
                    guidance="Install the desktop 'tracking' extra "
                    "(opencv-contrib-python and mediapipe) in the same environment "
                    "as the app, or disable the affected tracker in Settings.",
                    action="settings_tracking",
                    action_label="Tracking settings…",
                )
            )
        elif enabled:
            items.append(
                SetupItem(
                    id="tracking_engines",
                    title="Tracking engines",
                    state=SETUP_STATE_OK,
                    summary=", ".join(enabled) + " ready",
                )
            )
        else:
            items.append(
                SetupItem(
                    id="tracking_engines",
                    title="Tracking engines",
                    state=SETUP_STATE_INFO,
                    summary="All tracking modes are disabled",
                    guidance="Enable markers, hands or body tracking in Settings "
                    "to get 6DoF poses.",
                    action="settings_tracking",
                    action_label="Tracking settings…",
                )
            )

    # -- Marker boards ---------------------------------------------------
    if not cfg.tracking.markers_enabled:
        items.append(
            SetupItem(
                id="boards",
                title="Marker boards",
                state=SETUP_STATE_INFO,
                summary="Marker tracking is off",
                guidance="Hands, body or the phone IMU can still drive tracking.",
                action="settings_tracking",
                action_label="Tracking settings…",
            )
        )
    else:
        board_warnings = [
            warning
            for warning in warnings
            if "board" in warning.lower() or "marker" in warning.lower()
        ]
        if board_warnings:
            items.append(
                SetupItem(
                    id="boards",
                    title="Marker boards",
                    state=SETUP_STATE_WARN,
                    summary=board_warnings[0],
                    guidance="Fix the board geometry or marker ID ranges in the "
                    "Boards tab so the printed scale matches the tracker.",
                    action="settings_boards",
                    action_label="Board settings…",
                )
            )
        else:
            items.append(
                SetupItem(
                    id="boards",
                    title="Marker boards",
                    state=SETUP_STATE_OK,
                    summary="Print-ready 15-marker layout configured "
                    f"({cfg.camera.dictionary})",
                    guidance="Print the HMD, left-controller and right-controller "
                    "boards at 100% / actual size and measure the printed scale "
                    "before first use. The left and right boards drive both "
                    "controllers independently in 6DoF; marker IDs start at "
                    f"{cfg.tracking.left_marker_id} (left) and "
                    f"{cfg.tracking.right_marker_id} (right). "
                    f"Calibration target: {cfg.camera.calibration_board_cols}×"
                    f"{cfg.camera.calibration_board_rows} inner corners, "
                    f"{cfg.camera.calibration_square_mm:g} mm squares.",
                    action="generate_markers",
                    action_label="Print boards…",
                )
            )

    # -- Phone and phone video ------------------------------------------
    pairing_store = getattr(runtime, "pairing_store", None)
    paired_count = 0
    if pairing_store is not None:
        counter = getattr(pairing_store, "count", None)
        if callable(counter):
            try:
                paired_count = int(counter())
            except Exception:
                paired_count = 0
    phone_address = str(getattr(status, "phone_address", "") or "")
    phone_last_seen = _finite_float(getattr(status, "phone_last_seen", 0.0))
    phone_rate = _finite_float(getattr(status, "phone_rate_hz", 0.0))
    phone_connected = bool(phone_address) and (
        phone_last_seen > 0.0 and (time.monotonic() - phone_last_seen) <= 3.0
    )
    discovery = getattr(runtime, "discovery", None)
    discovery_running = bool(getattr(discovery, "running", False))
    if phone_connected:
        accuracy = "accurate" if bool(getattr(status, "phone_accurate", True)) else "low accuracy"
        detail = f"{phone_address}"
        if phone_rate > 0:
            detail += f" · {phone_rate:.0f} Hz"
        detail += f" · {accuracy}"
        phone_item = SetupItem(
            id="phone",
            title="Phone connection",
            state=SETUP_STATE_OK,
            summary=detail,
            guidance="The phone is connected and streaming. Tapping Start on the "
            "phone again reconnects; paired phones do not need a new pairing code.",
            action="settings_phone",
            action_label="Phone settings…",
        )
    elif not cfg.phone.discovery_enabled:
        phone_item = SetupItem(
            id="phone",
            title="Phone connection",
            state=SETUP_STATE_WARN,
            summary="Automatic phone discovery is disabled",
            guidance="Enable 'Allow phones to discover this desktop' in Settings "
            "or use Manual host and ports on the phone.",
            action="settings_phone",
            action_label="Phone settings…",
        )
    elif runtime is not None and runtime_running and not discovery_running:
        phone_item = SetupItem(
            id="phone",
            title="Phone connection",
            state=SETUP_STATE_WARN,
            summary="Discovery listener is not running",
            guidance="The discovery port may already be in use by another "
            "program. Check the port in Settings → Phone.",
            action="settings_phone",
            action_label="Phone settings…",
        )
    elif paired_count > 0:
        phone_item = SetupItem(
            id="phone",
            title="Phone connection",
            state=SETUP_STATE_INFO,
            summary=f"{paired_count} paired phone(s) remembered — not connected",
            guidance="Open the OpenVR Cardboard app on the phone, choose Headset "
            "or Camera and tap Start over the same Wi‑Fi/Ethernet or USB.",
            action="settings_phone",
            action_label="Phone settings…",
        )
    else:
        phone_item = SetupItem(
            id="phone",
            title="Phone connection",
            state=SETUP_STATE_INFO,
            summary="No phone paired yet",
            guidance="Install the Android app, keep the desktop running, then tap "
            "Start on the phone. Both screens show the same 6-digit code for "
            "first-time pairing.",
            action="phone_help",
            action_label="Pairing guide…",
        )
    items.append(phone_item)

    if cfg.phone.video_enabled:
        video = getattr(runtime, "video", None)
        video_running = bool(video is not None and getattr(video, "running", False))
        video_error = str(getattr(status, "video_last_error", "") or "")
        video_clients = int(_finite_float(getattr(status, "video_clients", 0)))
        if video_error:
            video_item = SetupItem(
                id="phone_video",
                title="Phone stereo video",
                state=SETUP_STATE_BAD,
                summary=video_error,
                guidance="Check the selected capture source and encoder in "
                "Settings → Phone, then press Start phone video again.",
                action="settings_phone",
                action_label="Phone video settings…",
            )
        elif video_running and video_clients:
            video_item = SetupItem(
                id="phone_video",
                title="Phone stereo video",
                state=SETUP_STATE_OK,
                summary=f"Streaming to {video_clients} phone(s) · "
                f"{_finite_float(getattr(status, 'video_fps', 0.0)):.1f} fps",
                action="toggle_video",
                action_label="Stop phone video",
            )
        elif video_running:
            video_item = SetupItem(
                id="phone_video",
                title="Phone stereo video",
                state=SETUP_STATE_OK,
                summary="Video server ready — waiting for the phone",
                guidance="Choose Headset mode on the phone and tap Start.",
                action="toggle_video",
                action_label="Stop phone video",
            )
        elif runtime is not None and runtime_running:
            video_item = SetupItem(
                id="phone_video",
                title="Phone stereo video",
                state=SETUP_STATE_WARN,
                summary="Video server is stopped",
                guidance="Press Start phone video before connecting the phone in "
                "Headset mode, or enable 'Start streaming on launch'.",
                action="start_video",
                action_label="Start phone video",
            )
        else:
            video_item = SetupItem(
                id="phone_video",
                title="Phone stereo video",
                state=SETUP_STATE_INFO,
                summary="Video server starts on demand",
                guidance="Use Start phone video or connect the Android app in "
                "Headset mode after starting the desktop app.",
                action="start_video",
                action_label="Start phone video",
            )
        items.append(video_item)
    else:
        items.append(
            SetupItem(
                id="phone_video",
                title="Phone stereo video",
                state=SETUP_STATE_INFO,
                summary="Phone video streaming is disabled",
                guidance="Camera mode still works. Enable phone video in Settings "
                "to use the phone as a stereo headset.",
                action="settings_phone",
                action_label="Phone settings…",
            )
        )

    if cfg.phone.camera_enabled:
        receiver = getattr(runtime, "phone_camera", None)
        receiver_info: dict = {}
        if receiver is not None:
            getter = getattr(receiver, "status", None)
            if callable(getter):
                try:
                    receiver_info = dict(getter() or {})
                except Exception:
                    receiver_info = {}
        receiver_running = bool(receiver_info.get("running", False))
        receiver_connected = bool(receiver_info.get("connected", False))
        camera_key = ""
        if receiver is not None:
            get_key = getattr(receiver, "camera_key", None)
            if callable(get_key):
                try:
                    camera_key = str(get_key() or "").strip()
                except Exception:
                    camera_key = ""
        store = getattr(runtime, "phone_calibrations", None)
        calibration_count = _phone_calibration_count(store)
        receiver_error = str(receiver_info.get("error") or "").strip()
        if receiver_error:
            items.append(
                SetupItem(
                    id="phone_camera",
                    title="Phone as tracking camera",
                    state=SETUP_STATE_BAD,
                    summary=receiver_error,
                    guidance="Reconnect the phone in Camera mode. If the error "
                    "persists, check the camera port in Settings → Phone and "
                    "restart the desktop app.",
                    action="settings_phone",
                    action_label="Phone settings…",
                )
            )
        elif runtime is not None and runtime_running and not receiver_running:
            items.append(
                SetupItem(
                    id="phone_camera",
                    title="Phone as tracking camera",
                    state=SETUP_STATE_WARN,
                    summary="Phone camera listener is not running",
                    guidance="Check that the phone camera port is free and "
                    "restart the desktop app, or disable phone camera mode.",
                    action="settings_phone",
                    action_label="Phone settings…",
                )
            )
        elif receiver_connected:
            get_name = getattr(receiver, "camera_name", None)
            camera_name = ""
            if callable(get_name):
                try:
                    camera_name = str(get_name() or "").strip()
                except Exception:
                    camera_name = ""
            label = camera_name or "Phone camera"
            if camera_key:
                calibrated = _phone_calibration_active(
                    store,
                    camera_key,
                    receiver_info.get("width", 1),
                    receiver_info.get("height", 1),
                )
                if calibrated:
                    items.append(
                        SetupItem(
                            id="phone_camera",
                            title="Phone as tracking camera",
                            state=SETUP_STATE_OK,
                            summary=f"{label} connected · calibrated",
                            guidance="The phone's lens calibration is used for "
                            "tracking whenever fresh phone frames arrive.",
                            action="calibrate_phone_camera",
                            action_label="Recalibrate phone…",
                        )
                    )
                else:
                    phone_fov = _phone_camera_fov(receiver, cfg)
                    items.append(
                        SetupItem(
                            id="phone_camera",
                            title="Phone as tracking camera",
                            state=SETUP_STATE_OK,
                            summary=(
                                f"{label} connected · default calibration "
                                f"({phone_fov:.1f}° FOV)"
                            ),
                            guidance="The phone is using centered default "
                            "pinhole intrinsics derived from its reported field "
                            "of view. Calibrate it later for the best depth "
                            "accuracy while streaming.",
                            action="calibrate_phone_camera",
                            action_label="Calibrate phone…",
                        )
                    )
            else:
                items.append(
                    SetupItem(
                        id="phone_camera",
                        title="Phone as tracking camera",
                        state=SETUP_STATE_INFO,
                        summary=f"{label} connected",
                        guidance=f"{calibration_count} phone camera calibration(s) "
                        "saved. Update the Android app so it reports its camera ID "
                        "for per-lens calibration.",
                        action="calibrate_phone_camera",
                        action_label="Calibrate phone…",
                    )
                )
        else:
            items.append(
                SetupItem(
                    id="phone_camera",
                    title="Phone as tracking camera",
                    state=SETUP_STATE_INFO,
                    summary="Ready — waiting for the phone in Camera mode",
                    guidance="Choose Camera mode on the phone and tap Start. The "
                    "desktop releases its local webcam while phone frames arrive. "
                    f"{calibration_count} phone camera calibration(s) saved.",
                    action="settings_phone",
                    action_label="Phone settings…",
                )
            )

    # -- Gamepads --------------------------------------------------------
    if not cfg.gamepad.enabled:
        items.append(
            SetupItem(
                id="gamepads",
                title="Gamepad controllers",
                state=SETUP_STATE_INFO,
                summary="Gamepad emulation is off",
                guidance="Marker boards and the phone still provide poses "
                "without gamepads, and hand tracking can supply pinch "
                "trigger/grip. Enable gamepad emulation for sticks, face "
                "buttons, triggers, grip and haptics.",
                action="settings_gamepad",
                action_label="Gamepad settings…",
            )
        )
    else:
        pads = list(getattr(status, "gamepads", []) or [])
        gamepad_error = ""
        if runtime is not None:
            manager = getattr(runtime, "gamepads", None)
            getter = getattr(manager, "status", None)
            if callable(getter):
                try:
                    gamepad_error = str(dict(getter() or {}).get("error", "") or "")
                except Exception:
                    gamepad_error = ""
        if gamepad_error:
            items.append(
                SetupItem(
                    id="gamepads",
                    title="Gamepad controllers",
                    state=SETUP_STATE_WARN,
                    summary=gamepad_error,
                    guidance="Install the desktop 'gamepad' extra (pygame-ce) and "
                    "make sure the user can read the input devices.",
                    action="settings_gamepad",
                    action_label="Gamepad settings…",
                )
            )
        elif pads:
            items.append(
                SetupItem(
                    id="gamepads",
                    title="Gamepad controllers",
                    state=SETUP_STATE_OK,
                    summary=" · ".join(pads),
                    action="settings_gamepad",
                    action_label="Settings…",
                )
            )
        else:
            items.append(
                SetupItem(
                    id="gamepads",
                    title="Gamepad controllers",
                    state=SETUP_STATE_INFO,
                    summary="Optional — no Xbox-style pads detected",
                    guidance="Marker boards already track both controllers in "
                    "6DoF. Connect one Xbox-style pad per hand for sticks, "
                    "buttons, triggers, grip and haptics; they pair with the "
                    "marker-tracked left and right controllers. Hand tracking "
                    "can supply pinch trigger/grip without pads.",
                    action="settings_gamepad",
                    action_label="Gamepad settings…",
                )
            )

    # -- Integration: SteamVR driver and OpenXR runtime ------------------
    install_state = None
    steamvr_root: Optional[Path] = None
    if check_integration:
        state_file = _integration_state_path(base, integration_state_path)
        if _integration_status_is_default():
            try:
                install_state, steamvr_root = (
                    integration.status_and_steamvr(
                        state_file, steamvr=steamvr
                    )
                )
            except Exception:
                install_state = integration.InstallState()
                try:
                    steamvr_root = integration.find_steamvr(steamvr)
                except Exception:
                    steamvr_root = None
        else:
            try:
                install_state = integration.status(state_file, steamvr=steamvr)
            except Exception:
                install_state = integration.InstallState()
            try:
                steamvr_root = integration.find_steamvr(steamvr)
            except Exception:
                steamvr_root = None

    if check_integration and install_state is not None and install_state.driver_present:
        driver_path = Path(install_state.driver)
        connected = bool(getattr(status, "driver_connected", False))
        if connected:
            summary = "Installed and connected to SteamVR"
            guidance = "This SteamVR session is receiving tracked device poses."
        else:
            summary = f"Installed at {driver_path}"
            guidance = "Start or restart SteamVR to load the driver; the "
            "desktop will then show it as connected."
        items.append(
            SetupItem(
                id="steamvr_driver",
                title="SteamVR driver",
                state=SETUP_STATE_OK,
                summary=summary,
                guidance=guidance,
                action="open_integration",
                action_label="Integration…",
            )
        )
    elif check_integration and install_state is not None and install_state.driver:
        driver_path = Path(install_state.driver)
        items.append(
            SetupItem(
                id="steamvr_driver",
                title="SteamVR driver",
                state=SETUP_STATE_WARN,
                summary=f"Installed path is missing: {driver_path}",
                guidance="Reinstall the bundled driver from the integration "
                "dialog, then restart SteamVR.",
                action="open_integration",
                action_label="Repair integration…",
            )
        )
    elif check_integration and steamvr_root is not None:
        foreign_driver = getattr(install_state, "foreign_driver", "") if install_state else ""
        if foreign_driver:
            summary = (
                f"SteamVR found at {steamvr_root}, but "
                f"{foreign_driver} belongs to another driver"
            )
            guidance = (
                "Open the integration dialog to back up and replace the "
                "existing driver folder (reversible), or keep your current "
                "driver and skip OpenVR Cardboard's SteamVR driver."
            )
        else:
            summary = f"SteamVR found at {steamvr_root}, driver not installed"
            guidance = (
                "Install the bundled driver into SteamVR from the integration "
                "dialog (reversible), then restart SteamVR."
            )
        items.append(
            SetupItem(
                id="steamvr_driver",
                title="SteamVR driver",
                state=SETUP_STATE_WARN,
                summary=summary,
                guidance=guidance,
                action="open_integration",
                action_label="Set up integration…",
            )
        )
    elif check_integration:
        items.append(
            SetupItem(
                id="steamvr_driver",
                title="SteamVR driver",
                state=SETUP_STATE_INFO,
                summary="SteamVR not detected",
                guidance="SteamVR is required for OpenVR games. OpenXR and phone "
                "video still work; install SteamVR and then use the integration "
                "dialog to add the driver.",
                action="open_integration",
                action_label="Integration status…",
            )
        )

    if install_state is not None:
        if not cfg.openxr.enabled:
            items.append(
                SetupItem(
                    id="openxr",
                    title="OpenXR runtime",
                    state=SETUP_STATE_INFO,
                    summary="Bundled OpenXR runtime is disabled",
                    guidance="Enable it in Settings → OpenXR if you want "
                    "applications launched while the desktop runs to see the "
                    "tracked headset and controllers.",
                    action="settings_openxr",
                    action_label="OpenXR settings…",
                )
            )
        elif install_state.openxr_registered:
            active = Path(install_state.openxr_active_runtime)
            items.append(
                SetupItem(
                    id="openxr",
                    title="OpenXR runtime",
                    state=SETUP_STATE_OK,
                    summary=f"Registered at {active}",
                    guidance="OpenXR applications use the bundled Monado "
                    "runtime while the desktop app is running.",
                    action="open_integration",
                    action_label="Integration…",
                )
            )
        elif install_state.foreign_openxr_runtime:
            active = Path(install_state.foreign_openxr_runtime)
            on_windows = sys.platform.startswith("win")
            bundled = None if on_windows else _bundled_openxr_prefix()
            if on_windows:
                guidance = (
                    "On Windows, use SteamVR as the active OpenXR runtime or "
                    "run the optional OpenXR demo package."
                )
                action_label = "Set up integration…"
            elif bundled is not None:
                guidance = (
                    "Register the bundled Monado runtime to use OpenXR "
                    "applications with this headset. The existing runtime "
                    f"registration at {active} is backed up first and restored "
                    "on uninstall."
                )
                action_label = "Register OpenXR runtime…"
            else:
                guidance = _missing_openxr_guidance()
                action_label = "OpenXR setup…"
            items.append(
                SetupItem(
                    id="openxr",
                    title="OpenXR runtime",
                    state=SETUP_STATE_WARN,
                    summary=f"Another OpenXR runtime is registered at {active}",
                    guidance=guidance,
                    action="open_integration",
                    action_label=action_label,
                )
            )
        elif install_state.openxr_active_runtime:
            active = Path(install_state.openxr_active_runtime)
            on_windows = sys.platform.startswith("win")
            bundled = None if on_windows else _bundled_openxr_prefix()
            if on_windows:
                guidance = (
                    "On Windows, use SteamVR as the active OpenXR runtime "
                    "or run the optional OpenXR demo package."
                )
                action_label = "Set up integration…"
            elif bundled is not None:
                guidance = (
                    "The bundled Monado runtime is available. Open the "
                    "integration dialog and press Repair OpenXR runtime to "
                    "rewrite the registration (reversible)."
                )
                action_label = "Repair OpenXR runtime…"
            else:
                guidance = _missing_openxr_guidance()
                action_label = "OpenXR setup…"
            items.append(
                SetupItem(
                    id="openxr",
                    title="OpenXR runtime",
                    state=SETUP_STATE_WARN,
                    summary=f"Registration file is missing: {active}",
                    guidance=guidance,
                    action="open_integration",
                    action_label=action_label,
                )
            )
        else:
            on_windows = sys.platform.startswith("win")
            if on_windows:
                summary = "Bundled OpenXR runtime is not registered"
                guidance = (
                    "On Windows, use SteamVR as the active OpenXR runtime or "
                    "run the optional OpenXR demo package. On Linux the bundled "
                    "integration registers Monado automatically."
                )
                action_label = "Set up integration…"
            else:
                bundled = _bundled_openxr_prefix()
                if bundled is not None:
                    summary = "Bundled OpenXR runtime is not registered"
                    guidance = (
                        "The bundled Monado runtime is available but not "
                        "registered. Open the integration dialog and press "
                        "Register OpenXR runtime so OpenXR applications see the "
                        "tracked headset and controllers (reversible)."
                    )
                    action_label = "Register OpenXR runtime…"
                else:
                    summary = "Bundled OpenXR runtime files are missing"
                    guidance = _missing_openxr_guidance()
                    action_label = "OpenXR setup…"
            items.append(
                SetupItem(
                    id="openxr",
                    title="OpenXR runtime",
                    state=SETUP_STATE_WARN,
                    summary=summary,
                    guidance=guidance,
                    action="open_integration",
                    action_label=action_label,
                )
            )

    next_item: Optional[SetupItem] = None
    for item in items:
        if item.state in _NEEDS_ACTION and item.action:
            next_item = item
            break
    if next_item is None:
        for item in items:
            if item.state in _NEEDS_ACTION:
                next_item = item
                break

    return SetupReport(
        items=tuple(items),
        next_item=next_item,
        warnings=tuple(warnings),
    )
