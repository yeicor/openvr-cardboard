"""Persistent desktop configuration."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import types
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple, Optional, Union, get_args, get_origin, get_type_hints

from .camera_modes import DEFAULT_CAMERA_MODE
from .fsutil import atomic_write_text

APP_NAME = "openvrcardboard"
CONFIG_VERSION = 8

# The project ships a custom 3x3 dictionary. Its larger modules survive motion
# blur and distance better than any predefined 4x4/5x5 dictionary, and fifteen
# codes cover the HMD and both hand boards exactly.
CUSTOM_DICTIONARY_3X3 = "DICT_3X3_15"

# Dictionaries accepted by the ArUco detector. Keep this list in sync with the
# UI and with OpenCV's cv2.aruco module.
ARUCO_DICTIONARIES = (
    CUSTOM_DICTIONARY_3X3,
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_4X4_1000",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_5X5_1000",
    "DICT_6X6_50",
    "DICT_6X6_100",
    "DICT_6X6_250",
    "DICT_6X6_1000",
    "DICT_ARUCO_ORIGINAL",
    "DICT_APRILTAG_16H5",
    "DICT_APRILTAG_25H9",
    "DICT_APRILTAG_36H10",
    "DICT_APRILTAG_36H11",
)

DICTIONARY_CAPACITY = {
    CUSTOM_DICTIONARY_3X3: 15,
    "DICT_4X4_50": 50,
    "DICT_4X4_100": 100,
    "DICT_4X4_250": 250,
    "DICT_4X4_1000": 1000,
    "DICT_5X5_50": 50,
    "DICT_5X5_100": 100,
    "DICT_5X5_250": 250,
    "DICT_5X5_1000": 1000,
    "DICT_6X6_50": 50,
    "DICT_6X6_100": 100,
    "DICT_6X6_250": 250,
    "DICT_6X6_1000": 1000,
    "DICT_ARUCO_ORIGINAL": 1024,
    "DICT_APRILTAG_16H5": 30,
    "DICT_APRILTAG_25H9": 35,
    "DICT_APRILTAG_36H10": 2320,
    "DICT_APRILTAG_36H11": 587,
}


def default_config_dir() -> Path:
    override = os.environ.get("OPENVRCARDBOARD_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "OpenVR Cardboard"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "OpenVR Cardboard"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "openvrcardboard"


def default_config_path() -> Path:
    return default_config_dir() / "config.json"


@dataclass
class DriverConfig:
    udp_host: str = "127.0.0.1"
    udp_port: int = 39100
    state_rate_hz: int = 250
    pose_timeout_ms: int = 1000
    enable_virtual_hmd: bool = True
    controller_profile: str = "vive_controller"
    tracker_count: int = 6


# 3x3 markers need one full module (size / 5) of white quiet zone between
# neighbours.  The 112 mm board height leaves 12 mm between the peripheral
# pairs and 10 mm to the cut line at the default 40 mm marker size.
DEFAULT_BOARD_WIDTH_M = 0.200
DEFAULT_BOARD_HEIGHT_M = 0.112
DEFAULT_BOARD_CENTRAL_M = 0.080
DEFAULT_BOARD_PERIPHERAL_M = 0.040
DEFAULT_BOARD_PERIPHERAL_X_M = 0.070
DEFAULT_BOARD_PERIPHERAL_Y_M = 0.026


@dataclass
class BoardConfig:
    """Physical geometry of one rigid five-marker board.

    All distances are metres measured from the board origin at the centre of
    the large marker: ``+X`` right, ``+Y`` up and ``+Z`` out of the printed
    face. The four peripheral markers sit at ``(+/-x, +/-y)``.
    """

    width_m: float = DEFAULT_BOARD_WIDTH_M
    height_m: float = DEFAULT_BOARD_HEIGHT_M
    central_marker_m: float = DEFAULT_BOARD_CENTRAL_M
    peripheral_marker_m: float = DEFAULT_BOARD_PERIPHERAL_M
    peripheral_x_m: float = DEFAULT_BOARD_PERIPHERAL_X_M
    peripheral_y_m: float = DEFAULT_BOARD_PERIPHERAL_Y_M
    # Pose of the board frame in the tracked object frame. Calibrate these per
    # device; the default puts the board origin at the object origin, facing
    # forward (board +Z is the printed face, device forward is -Z).
    object_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    object_rotation: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0, 0.0])


@dataclass
class BoardsConfig:
    hmd: BoardConfig = field(default_factory=BoardConfig)
    left: BoardConfig = field(default_factory=BoardConfig)
    right: BoardConfig = field(default_factory=BoardConfig)


@dataclass
class CameraConfig:
    source: str = "webcam"  # webcam, synthetic
    index: int = 0
    # Start at the top of the shared fallback ladder. Cameras that cannot
    # deliver 1080p240 are retried at 720p240, 1080p120, 720p120, 1080p90, ...
    # before the negotiated mode is accepted.
    width: int = DEFAULT_CAMERA_MODE.width
    height: int = DEFAULT_CAMERA_MODE.height
    fps: int = DEFAULT_CAMERA_MODE.fps
    backend: str = "auto"  # auto, v4l2, dshow, msmf, any
    # MJPG is what makes 1080p60 possible on most USB 2/3 webcams. It must be
    # selected *before* the resolution and frame rate; the driver negotiates
    # its mode list from the pixel format.
    fourcc: str = "MJPG"
    allow_mode_fallback: bool = True
    verify_mode: bool = True
    autofocus: bool = True
    focus: float = -1.0
    auto_exposure: bool = True
    exposure: float = -1.0
    gain: float = -1.0
    # Marker-aware automatic camera control. When enabled it replaces the
    # camera's own exposure loop: the capture thread shortens exposure for the
    # least motion blur that still detects every marker the scene offers, and
    # raises gain just enough to keep the image usable. Aggressiveness scales
    # both the step size and how often the loop acts; 0 disables adaptation
    # and leaves the manual/automatic controls untouched.
    auto_marker_control: bool = True
    camera_aggressiveness: float = 0.5
    camera_target_brightness: float = 0.52
    camera_max_gain: float = 64.0
    # Constant correction subtracted from the camera timestamp. Positive
    # values move poses earlier (towards the start of exposure). POS_MSEC is
    # used when the backend provides a usable clock; otherwise the timestamp
    # is taken from the read call and corrected by this value.
    camera_timestamp_offset_ms: float = 0.0
    camera_timestamp_source: str = "auto"  # auto, pos_msec, read
    auto_white_balance: bool = True
    white_balance: float = -1.0
    calibration_file: str = "camera_calibration.json"
    # Phone cameras are calibrated per reported camera key so switching phones
    # never overwrites another device's intrinsics.
    phone_calibration_file: str = "phone_calibrations.json"
    horizontal_fov_deg: float = 65.0
    # Camera pose in play space. Identity rotation looks down -Z with +Y up,
    # matching OpenVR HMD axes. The default camera sits in front of the player
    # and looks back toward the origin.
    position: list[float] = field(default_factory=lambda: [0.0, 1.5, -1.5])
    rotation: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0, 0.0])
    # The shipped 3x3 dictionary has exactly fifteen codes: five for each of
    # the HMD, left hand and right hand. Body tracking is MediaPipe-only.
    dictionary: str = CUSTOM_DICTIONARY_3X3
    # ArUco search runs at full capture resolution by default so large markers
    # and fine module detail at 4K/8K are detected without losing accuracy.
    # The CUDA marker pipeline derives an adaptive multi-window schedule from
    # the marker size and camera FOV, so full-resolution detection covers
    # boards from 0.5 m to 3 m without manual tuning.  A positive value caps
    # the search width and enables the full-resolution retry fallback for
    # distant boards.
    marker_detection_width: int = 0
    marker_refine_pose: bool = True
    max_reprojection_error: float = 4.0
    mirror_preview: bool = False
    # Camera calibration board. The defaults match the 9x6-inner-corner
    # chessboard used by the calibration wizard.
    calibration_board_cols: int = 9
    calibration_board_rows: int = 6
    calibration_square_mm: float = 25.0
    calibration_min_views: int = 12


@dataclass
class TrackingConfig:
    markers_enabled: bool = True
    hands_enabled: bool = False
    body_enabled: bool = True
    hmd_source: str = "auto"  # auto, phone, markers, body, manual
    left_source: str = "auto"  # auto, markers, hands, body, synthetic
    right_source: str = "auto"
    hmd_marker_id: int = 0
    left_marker_id: int = 5
    right_marker_id: int = 10
    # Each device board uses five consecutive IDs starting at the value above;
    # the first ID is the large central marker and the key used by fusion.
    # The three five-ID ranges cover the entire 15-code dictionary. Body
    # trackers are driven by MediaPipe and never claim marker IDs.
    boards: BoardsConfig = field(default_factory=BoardsConfig)
    tracker_roles: list[str] = field(
        default_factory=lambda: [
            "waist",
            "chest",
            "left_foot",
            "right_foot",
            "left_shoulder",
            "right_shoulder",
        ]
    )
    marker_offsets: dict[str, list[float]] = field(default_factory=dict)
    marker_rotation_offsets: dict[str, list[float]] = field(default_factory=dict)
    hand_offsets: dict[str, list[float]] = field(default_factory=dict)
    hand_swap: bool = False
    mediapipe_max_fps: int = 30
    # MediaPipe's models see a 256x256 crop internally, so running inference on
    # a 1080p frame only costs RGB conversion and cache misses. 960 px keeps
    # small hands detectable while making 60 FPS inference practical.
    inference_width: int = 960
    inference_height: int = 0  # 0 = preserve aspect ratio
    # MediaPipe Tasks model selection. The hand landmarker has a single model;
    # the pose landmarker trades latency for accuracy with lite/full/heavy.
    body_model: str = "full"  # lite, full, heavy
    mediapipe_delegate: str = "auto"  # auto, gpu, cpu
    model_dir: str = ""  # empty = the per-user cache or bundled models
    pose_max_age_s: float = 0.25
    # One-Euro pose filtering for MediaPipe hands/body. Board-tracked devices
    # are filtered once by their own error-state Kalman filter, so the composer
    # does not run One Euro on top of a board pose.
    smoothing_min_cutoff: float = 2.0
    smoothing_beta: float = 0.25
    orientation_cutoff: float = 4.0
    # The driver is the single prediction owner. Poses already arrive
    # propagated to the composition tick, so the prediction horizon is derived
    # adaptively from the actual processed pipeline frame interval only, then
    # scaled by this 0-100% strength and sent as the STATE packet horizon
    # (mapped to ``poseTimeOffset`` by the driver). Neither the composer nor
    # the tracker adds capture latency a second time.
    pose_prediction_strength: int = 100
    # Board tracker: hold/lost timeouts, state-machine reacquisition, filter
    # noise and measurement quality thresholds.
    marker_hold_s: float = 0.22
    marker_lost_s: float = 1.0
    marker_reacquire_frames: int = 3
    marker_process_noise: float = 1.0
    marker_angular_noise: float = 2.0
    # The filter normally uses the full process noise while the board moves
    # and scales it down when the object is nearly still.  This removes most
    # static jitter without adding lag to real motion.
    marker_adaptive_noise: bool = True
    marker_static_noise_scale: float = 0.2
    # Optional extra One-Euro smoothing of the final board pose.  It is off
    # by default because the Kalman filter already smooths the signal; users
    # who prefer a softer image can enable it and accept the added latency.
    marker_output_smoothing_hz: float = 0.0
    marker_exposure_s: float = 0.005
    marker_min_markers: int = 3
    marker_min_confidence: float = 0.25
    marker_lost_position_sigma_m: float = 0.5
    marker_lost_orientation_sigma_deg: float = 30.0
    marker_reinitialize_gap_s: float = 0.30
    body_min_visibility: float = 0.45
    landmark_cutoff: float = 6.0
    landmark_beta: float = 0.6
    hand_inputs: bool = True
    hand_trigger_pinch: float = 0.35
    manual_hmd_position: list[float] = field(default_factory=lambda: [0.0, 1.65, 0.0])
    manual_hmd_rotation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    controller_offset_left: list[float] = field(default_factory=lambda: [-0.25, 1.25, -0.35])
    controller_offset_right: list[float] = field(default_factory=lambda: [0.25, 1.25, -0.35])
    phone_auto_recenter: bool = True
    phone_recenter_on_start: bool = True
    body_scale: float = 1.0
    body_position_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    pose_offsets: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class LensConfig:
    """Cardboard lens/display geometry sent to the phone.

    These values let the phone align the two eye images with the physical
    lenses. They do not change tracking; they only affect the displayed image.
    """

    lens_separation_mm: float = 63.0
    eye_screen_distance_mm: float = 45.0
    screen_width_mm: float = 0.0  # 0 = use the phone's reported panel size
    screen_height_mm: float = 0.0
    fov_deg: float = 90.0
    distortion_k1: float = 0.0
    distortion_k2: float = 0.0
    chromatic_aberration: float = 0.0
    image_scale: float = 1.0
    eye_offset_x: float = 0.0  # fraction of one eye width
    eye_offset_y: float = 0.0  # fraction of the eye height
    overscan: float = 0.0


@dataclass
class PhoneConfig:
    imu_port: int = 39101
    video_enabled: bool = True
    video_port: int = 8765
    # Phone-as-webcam: the phone uploads H.264 access units to this WebSocket
    # port and the desktop uses them as the tracking camera while connected.
    camera_enabled: bool = True
    camera_port: int = 8766
    camera_bitrate_mbps: float = 40.0
    # The phone chooses its own camera resolution and frame rate from the
    # modes its hardware supports.
    # Fall back to the configured camera when no phone frame arrived for this
    # long (covers Wi-Fi stalls as well as an explicit disconnect).
    camera_timeout_s: float = 0.5
    # LAN/USB discovery and mutual first-time pairing. Discovery uses UDP and
    # TCP on discovery_port; usb_bridge installs adb reverse forwards for USB.
    discovery_enabled: bool = True
    discovery_port: int = 39103
    usb_bridge: bool = True
    layout: str = "sbs"  # mono, sbs, top_bottom
    capture_source: str = "test"  # test, screen, camera, game, openxr, steamvr
    capture_monitor: int = 1
    capture_region: list[int] = field(default_factory=list)  # x, y, w, h; empty = monitor
    # Per-eye dimensions for stereo layouts; full frame dimensions for mono.
    # 1200x1080 per eye is 2400x1080 in the panel once side-by-side, which is
    # the native landscape resolution of a modern 1080p phone.
    width: int = 1200
    height: int = 1080
    fps: int = 120
    # auto uses NVENC HEVC/AV1 when an NVIDIA GPU and ffmpeg are available and
    # falls back to the JPEG path everywhere else (including CI). Explicit
    # h264 can use the CPU libx264 backend when phone.encoder allows it.
    codec: str = "auto"  # auto, jpeg, hevc, av1, h264
    bitrate_mbps: float = 40.0
    keyframe_interval_s: float = 1.0
    encoder: str = "auto"  # auto, nvenc, x264
    jpeg_quality: int = 65
    test_pattern: str = "sbs"  # sbs, grid, bars
    camera_index: int = 1
    stream_on_launch: bool = False
    lens: LensConfig = field(default_factory=LensConfig)


@dataclass
class GamepadConfig:
    enabled: bool = True
    backend: str = "auto"  # auto, pygame, evdev
    synthetic: bool = False
    poll_hz: int = 250
    hotplug_interval_s: float = 1.0
    deadzone: float = 0.12
    trigger_threshold: float = 0.5
    left_index: int = 0
    right_index: int = 1
    rumble: bool = True
    invert_left_y: bool = True
    invert_right_y: bool = True
    controller_profile: str = "auto"


@dataclass
class OpenXRConfig:
    """Loopback links to Monado and the OpenXR capture shim."""

    enabled: bool = True
    remote_host: str = "127.0.0.1"
    remote_port: int = 4242
    capture_host: str = "127.0.0.1"
    capture_port: int = 39102
    send_rate_hz: int = 100
    view_width: int = 2400
    view_height: int = 1080
    ipd_m: float = 0.063
    # Start the bundled monado-service while the desktop app runs so other
    # OpenXR applications can use the registered runtime. Disable this when an
    # external service (for example the recorded E2E harness) owns the runtime.
    manage_service: bool = True


@dataclass
class UIConfig:
    preview_width: int = 1280
    preview_fps: int = 30
    dark_theme: bool = True
    start_tracking_on_launch: bool = True
    minimize_to_tray: bool = False


@dataclass
class AppConfig:
    config_version: int = CONFIG_VERSION
    driver: DriverConfig = field(default_factory=DriverConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    phone: PhoneConfig = field(default_factory=PhoneConfig)
    gamepad: GamepadConfig = field(default_factory=GamepadConfig)
    openxr: OpenXRConfig = field(default_factory=OpenXRConfig)
    ui: UIConfig = field(default_factory=UIConfig)


_INVALID = object()
_MISSING = object()

_KIND_BOOL = 0
_KIND_INT = 1
_KIND_FLOAT = 2
_KIND_STR = 3
_KIND_LIST = 4
_KIND_DICT_LIST = 5
_KIND_DATACLASS = 6
_KIND_GENERIC = 7


class _FieldSpec(NamedTuple):
    name: str
    annotation: Any
    kind: int
    item_kind: int
    annotation_name: str
    dataclass_type: type[Any] | None


_TYPE_HINTS_CACHE: dict[type[Any], dict[str, Any]] = {}
_FIELD_SPECS_CACHE: dict[type[Any], tuple[_FieldSpec, ...]] = {}


def _field_type_hints(cls: type[Any]) -> dict[str, Any]:
    cached = _TYPE_HINTS_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        hints = get_type_hints(cls)
    except Exception:
        hints = {}
    _TYPE_HINTS_CACHE[cls] = hints
    return hints


def _annotation_name(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin is not None:
        args = ", ".join(_annotation_name(arg) for arg in get_args(annotation))
        return f"{getattr(origin, '__name__', origin)}[{args}]"
    if annotation is Any:
        return "any JSON value"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


def _coerce_bool(incoming: Any) -> Any:
    if isinstance(incoming, bool):
        return incoming
    if isinstance(incoming, int) and incoming in (0, 1):
        return bool(incoming)
    return _INVALID


def _coerce_int(incoming: Any) -> Any:
    if type(incoming) is int:
        return incoming
    if isinstance(incoming, bool):
        return _INVALID
    if isinstance(incoming, int):
        return incoming
    if isinstance(incoming, float):
        if math.isfinite(incoming) and incoming.is_integer():
            return int(incoming)
        return _INVALID
    if isinstance(incoming, str):
        try:
            return int(incoming.strip())
        except ValueError:
            return _INVALID
    return _INVALID


def _coerce_float(incoming: Any) -> Any:
    if type(incoming) is float:
        return incoming if math.isfinite(incoming) else _INVALID
    if type(incoming) is int:
        try:
            value = float(incoming)
        except OverflowError:
            return _INVALID
        return value if math.isfinite(value) else _INVALID
    if isinstance(incoming, bool):
        return _INVALID
    if isinstance(incoming, (int, float)):
        try:
            value = float(incoming)
        except (OverflowError, ValueError):
            return _INVALID
        return value if math.isfinite(value) else _INVALID
    if isinstance(incoming, str):
        try:
            value = float(incoming.strip())
        except (ValueError, OverflowError):
            return _INVALID
        return value if math.isfinite(value) else _INVALID
    return _INVALID


def _coerce_str(incoming: Any) -> Any:
    return incoming if isinstance(incoming, str) else _INVALID


_SCALAR_COERCERS = (_coerce_bool, _coerce_int, _coerce_float, _coerce_str)


def _coerce_scalar(annotation: Any, incoming: Any) -> Any:
    if annotation is bool:
        return _coerce_bool(incoming)
    if annotation is int:
        return _coerce_int(incoming)
    if annotation is float:
        return _coerce_float(incoming)
    if annotation is str:
        return _coerce_str(incoming)
    return _INVALID


def _scalar_kind(annotation: Any) -> int:
    if annotation is bool:
        return _KIND_BOOL
    if annotation is int:
        return _KIND_INT
    if annotation is float:
        return _KIND_FLOAT
    if annotation is str:
        return _KIND_STR
    return -1


def _classify_annotation(annotation: Any) -> tuple[int, int, type[Any] | None]:
    scalar = _scalar_kind(annotation)
    if scalar >= 0:
        return scalar, -1, None
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        if len(args) == 1:
            item_kind = _scalar_kind(args[0])
            if item_kind >= 0:
                return _KIND_LIST, item_kind, None
        return _KIND_GENERIC, -1, None
    if origin is dict:
        args = get_args(annotation)
        if len(args) == 2 and args[0] is str:
            value_annotation = args[1]
            if get_origin(value_annotation) is list:
                value_args = get_args(value_annotation)
                if len(value_args) == 1:
                    item_kind = _scalar_kind(value_args[0])
                    if item_kind >= 0:
                        return _KIND_DICT_LIST, item_kind, None
        return _KIND_GENERIC, -1, None
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _KIND_DATACLASS, -1, annotation
    return _KIND_GENERIC, -1, None


def _field_specs(cls: type[Any]) -> tuple[_FieldSpec, ...]:
    cached = _FIELD_SPECS_CACHE.get(cls)
    if cached is not None:
        return cached
    hints = _field_type_hints(cls)
    specs: list[_FieldSpec] = []
    for item in fields(cls):
        annotation = hints.get(item.name, Any)
        kind, item_kind, dataclass_type = _classify_annotation(annotation)
        specs.append(
            _FieldSpec(
                item.name,
                annotation,
                kind,
                item_kind,
                _annotation_name(annotation),
                dataclass_type,
            )
        )
    result = tuple(specs)
    _FIELD_SPECS_CACHE[cls] = result
    return result


def _coerce_value(
    annotation: Any,
    incoming: Any,
    path: str,
    warnings: Optional[list[str]],
) -> Any:
    """Coerce one JSON value to the type declared by a config field."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        union_args = [arg for arg in get_args(annotation) if arg is not type(None)]
        for arg in union_args:
            result = _coerce_value(arg, incoming, path, None)
            if result is not _INVALID:
                return result
        return _INVALID
    if annotation is Any:
        if isinstance(incoming, (dict, list)):
            return copy.deepcopy(incoming)
        return copy.deepcopy(incoming)
    if origin is list:
        if not isinstance(incoming, list):
            return _INVALID
        item_type = get_args(annotation)[0] if get_args(annotation) else Any
        result = []
        for index, item in enumerate(incoming):
            coerced = _coerce_value(
                item_type, item, f"{path}[{index}]", None
            )
            if coerced is _INVALID:
                return _INVALID
            result.append(coerced)
        return result
    if origin is dict:
        if not isinstance(incoming, dict):
            return _INVALID
        dict_args = get_args(annotation)
        key_type = dict_args[0] if len(dict_args) > 0 else Any
        value_type = dict_args[1] if len(dict_args) > 1 else Any
        result_dict: dict[Any, Any] = {}
        for key, value in incoming.items():
            coerced_key = _coerce_value(key_type, key, path, None)
            if coerced_key is _INVALID:
                if warnings is not None:
                    warnings.append(
                        f"ignoring invalid config entry {path}[{key!r}]"
                    )
                continue
            coerced_value = _coerce_value(
                value_type, value, f"{path}[{key!r}]", None
            )
            if coerced_value is _INVALID:
                if warnings is not None:
                    warnings.append(
                        f"ignoring invalid config entry {path}[{key!r}]"
                    )
                continue
            result_dict[coerced_key] = coerced_value
        return result_dict
    return _coerce_scalar(annotation, incoming)


def _merge_dataclass(
    target: Any,
    values: dict[str, Any],
    warnings: Optional[list[str]] = None,
    prefix: str = "",
) -> None:
    if not isinstance(values, dict):
        return
    for spec in _field_specs(type(target)):
        name = spec.name
        incoming = values.get(name, _MISSING)
        if incoming is _MISSING:
            continue
        kind = spec.kind
        if kind == _KIND_DATACLASS or kind == _KIND_GENERIC:
            current = getattr(target, name)
            if is_dataclass(current):
                if isinstance(incoming, dict):
                    path = f"{prefix}{name}"
                    _merge_dataclass(current, incoming, warnings, f"{path}.")
                elif warnings is not None:
                    warnings.append(
                        f"ignoring invalid config value for {prefix}{name}: "
                        "expected an object"
                    )
                continue
            if kind == _KIND_GENERIC:
                path = f"{prefix}{name}"
                annotation = spec.annotation
                if annotation is Any:
                    annotation = _resolve_runtime_annotation(current)
                coerced = _coerce_value(annotation, incoming, path, warnings)
                if coerced is _INVALID:
                    if warnings is not None:
                        warnings.append(
                            f"ignoring invalid config value for {path}: expected "
                            f"{_annotation_name(annotation)}"
                        )
                    continue
                setattr(target, name, coerced)
                continue
            if warnings is not None:
                warnings.append(
                    f"ignoring invalid config value for {prefix}{name}: expected "
                    f"{spec.annotation_name}"
                )
            continue
        if kind < _KIND_LIST:
            coerced = _SCALAR_COERCERS[kind](incoming)
        elif kind == _KIND_LIST:
            if not isinstance(incoming, list):
                coerced = _INVALID
            else:
                coercer = _SCALAR_COERCERS[spec.item_kind]
                converted = []
                for item in incoming:
                    value = coercer(item)
                    if value is _INVALID:
                        coerced = _INVALID
                        break
                    converted.append(value)
                else:
                    coerced = converted
        else:
            if not isinstance(incoming, dict):
                coerced = _INVALID
            else:
                coercer = _SCALAR_COERCERS[spec.item_kind]
                converted_dict: dict[str, list[Any]] = {}
                for key, value in incoming.items():
                    if not isinstance(key, str) or not isinstance(value, list):
                        if warnings is not None:
                            warnings.append(
                                f"ignoring invalid config entry "
                                f"{prefix}{name}[{key!r}]"
                            )
                        continue
                    converted_items = []
                    item_valid = True
                    for item in value:
                        converted_item = coercer(item)
                        if converted_item is _INVALID:
                            item_valid = False
                            break
                        converted_items.append(converted_item)
                    if not item_valid:
                        if warnings is not None:
                            warnings.append(
                                f"ignoring invalid config entry "
                                f"{prefix}{name}[{key!r}]"
                            )
                        continue
                    converted_dict[key] = converted_items
                coerced = converted_dict
        if coerced is _INVALID:
            if warnings is not None:
                warnings.append(
                    f"ignoring invalid config value for {prefix}{name}: expected "
                    f"{spec.annotation_name}"
                )
            continue
        setattr(target, name, coerced)


def _resolve_runtime_annotation(current: Any) -> Any:
    if isinstance(current, bool):
        return bool
    if isinstance(current, int):
        return int
    if isinstance(current, float):
        return float
    if isinstance(current, str):
        return str
    if isinstance(current, list):
        return list[Any]
    if isinstance(current, dict):
        return dict[str, Any]
    return Any


def _float_list(value: Any, length: int, fallback: list[float]) -> list[float]:
    if isinstance(value, (str, bytes, bytearray)) or not hasattr(value, "__iter__"):
        return list(fallback)
    try:
        if isinstance(value, (list, tuple)):
            result = [float(v) for v in value]
        else:
            result = [float(v) for v in list(value)]
    except (TypeError, ValueError, OverflowError):
        return list(fallback)
    if len(result) != length or not all(map(math.isfinite, result)):
        return list(fallback)
    return result


def _vector_dict(value: Any, length: int) -> dict[str, list[float]]:
    """Normalise a ``name -> vector`` mapping, dropping invalid entries."""
    if not isinstance(value, dict):
        return {}
    result: dict[str, list[float]] = {}
    for key, vector in value.items():
        if isinstance(vector, (str, bytes, bytearray)):
            continue
        try:
            if isinstance(vector, (list, tuple)):
                numbers = [float(v) for v in vector]
            else:
                numbers = [float(v) for v in list(vector)]
        except (TypeError, ValueError, OverflowError):
            continue
        if len(numbers) != length or not all(map(math.isfinite, numbers)):
            continue
        result[str(key)] = numbers
    return result


def _clamp(value: int | float, low: int | float, high: int | float, cast=float):
    if cast is float:
        if type(value) is float:
            pass
        elif type(value) is int:
            try:
                value = float(value)
            except OverflowError:
                value = float(low)
        else:
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                value = float(low)
        if not math.isfinite(value):
            value = float(low)
    elif cast is int:
        if type(value) is not int:
            try:
                value = int(value)
            except (TypeError, ValueError, OverflowError):
                value = int(low)
    else:
        try:
            value = cast(value)
        except (TypeError, ValueError, OverflowError):
            value = cast(low)
        if isinstance(value, float) and not math.isfinite(value):
            value = cast(low)
    if value <= low:
        return low
    if value >= high:
        return low if low > high else high
    return value


def _board_geometry_valid(board: BoardConfig) -> bool:
    """Check that every marker fits, and no two markers overlap."""
    half_w = board.width_m * 0.5
    half_h = board.height_m * 0.5
    central = board.central_marker_m * 0.5
    peripheral = board.peripheral_marker_m * 0.5
    px = abs(board.peripheral_x_m)
    py = abs(board.peripheral_y_m)
    if not (half_w > central and half_h > central):
        return False
    if peripheral <= 0.0 or px <= 0.0 or py <= 0.0:
        return False
    # Every peripheral black square must stay inside the board outline.
    if px + peripheral > half_w or py + peripheral > half_h:
        return False
    # Central versus peripheral: rectangles are separate when either axis is.
    if px < central + peripheral and py < central + peripheral:
        return False
    # Adjacent peripherals on the same side must not overlap horizontally or
    # vertically.
    if px < peripheral or py < peripheral:
        return False
    return True


def _reset_board_geometry(board: BoardConfig, warnings: list[str], name: str) -> None:
    defaults = BoardConfig()
    warnings.append(
        f"board {name!r} geometry is impossible or overlapping; using the "
        f"default {defaults.width_m * 1000:.0f}x{defaults.height_m * 1000:.0f} mm layout"
    )
    board.width_m = defaults.width_m
    board.height_m = defaults.height_m
    board.central_marker_m = defaults.central_marker_m
    board.peripheral_marker_m = defaults.peripheral_marker_m
    board.peripheral_x_m = defaults.peripheral_x_m
    board.peripheral_y_m = defaults.peripheral_y_m


def _validate_board(board: BoardConfig, name: str, warnings: list[str]) -> None:
    board.width_m = _clamp(board.width_m, 0.05, 3.0, float)
    board.height_m = _clamp(board.height_m, 0.03, 2.0, float)
    board.central_marker_m = _clamp(board.central_marker_m, 0.005, min(board.width_m, board.height_m), float)
    board.peripheral_marker_m = _clamp(board.peripheral_marker_m, 0.004, board.central_marker_m, float)
    board.peripheral_x_m = _clamp(board.peripheral_x_m, 0.005, board.width_m * 0.5, float)
    board.peripheral_y_m = _clamp(board.peripheral_y_m, 0.004, board.height_m * 0.5, float)
    board.object_position = _float_list(board.object_position, 3, [0.0, 0.0, 0.0])
    board.object_rotation = _float_list(board.object_rotation, 4, [0.0, 1.0, 0.0, 0.0])
    norm = math.sqrt(sum(value * value for value in board.object_rotation))
    if math.isinf(norm):
        # Squaring very large finite components overflows even though the
        # normalized rotation is representable. Rescale first so the result
        # stays a unit quaternion.
        scale = max(abs(value) for value in board.object_rotation)
        scaled = [value / scale for value in board.object_rotation]
        norm = math.sqrt(sum(value * value for value in scaled))
        board.object_rotation = [value / norm for value in scaled]
    elif norm < 1e-6:
        board.object_rotation = [0.0, 1.0, 0.0, 0.0]
    else:
        board.object_rotation = [value / norm for value in board.object_rotation]
    if not _board_geometry_valid(board):
        _reset_board_geometry(board, warnings, name)


def validate_config(config: AppConfig) -> list[str]:
    """Clamp values and normalise lists. Returns human-readable warnings."""
    warnings: list[str] = []
    cfg = config

    cfg.driver.udp_port = int(_clamp(cfg.driver.udp_port, 1, 65535, int))
    cfg.openxr.remote_port = int(_clamp(cfg.openxr.remote_port, 1, 65535, int))
    cfg.openxr.capture_port = int(_clamp(cfg.openxr.capture_port, 1, 65535, int))
    cfg.driver.state_rate_hz = int(_clamp(cfg.driver.state_rate_hz, 30, 500, int))
    cfg.driver.pose_timeout_ms = int(_clamp(cfg.driver.pose_timeout_ms, 100, 10000, int))
    if cfg.driver.controller_profile not in ("vive_controller", "knuckles", "oculus_touch"):
        warnings.append(f"unknown controller profile {cfg.driver.controller_profile!r}; using vive_controller")
        cfg.driver.controller_profile = "vive_controller"
    cfg.driver.tracker_count = int(_clamp(cfg.driver.tracker_count, 0, 16, int))

    cfg.camera.index = int(_clamp(cfg.camera.index, 0, 32, int))
    if cfg.camera.source not in ("webcam", "synthetic"):
        warnings.append(f"unknown camera source {cfg.camera.source!r}; using webcam")
        cfg.camera.source = "webcam"
    cfg.camera.width = int(_clamp(cfg.camera.width, 320, 7680, int))
    cfg.camera.height = int(_clamp(cfg.camera.height, 240, 4320, int))
    cfg.camera.fps = int(_clamp(cfg.camera.fps, 5, 240, int))
    cfg.camera.fourcc = str(cfg.camera.fourcc or "").strip()[:4]
    cfg.camera.allow_mode_fallback = bool(cfg.camera.allow_mode_fallback)
    cfg.camera.verify_mode = bool(cfg.camera.verify_mode)
    cfg.camera.autofocus = bool(cfg.camera.autofocus)
    cfg.camera.focus = _clamp(cfg.camera.focus, -1.0, 1023.0, float)
    cfg.camera.auto_exposure = bool(cfg.camera.auto_exposure)
    cfg.camera.exposure = _clamp(cfg.camera.exposure, -1.0, 100000.0, float)
    cfg.camera.gain = _clamp(cfg.camera.gain, -1.0, 1024.0, float)
    cfg.camera.auto_white_balance = bool(cfg.camera.auto_white_balance)
    cfg.camera.white_balance = _clamp(cfg.camera.white_balance, -1.0, 10000.0, float)
    cfg.camera.auto_marker_control = bool(cfg.camera.auto_marker_control)
    cfg.camera.camera_aggressiveness = _clamp(
        cfg.camera.camera_aggressiveness, 0.0, 1.0, float
    )
    cfg.camera.camera_target_brightness = _clamp(
        cfg.camera.camera_target_brightness, 0.1, 0.9, float
    )
    cfg.camera.camera_max_gain = _clamp(cfg.camera.camera_max_gain, 0.0, 1024.0, float)
    cfg.camera.camera_timestamp_offset_ms = _clamp(
        cfg.camera.camera_timestamp_offset_ms, -1000.0, 1000.0, float
    )
    cfg.camera.camera_timestamp_source = str(
        cfg.camera.camera_timestamp_source or "auto"
    ).strip().lower()
    if cfg.camera.camera_timestamp_source not in ("auto", "pos_msec", "read"):
        warnings.append(
            f"unknown camera timestamp source {cfg.camera.camera_timestamp_source!r}; "
            "using auto"
        )
        cfg.camera.camera_timestamp_source = "auto"
    cfg.camera.position = _float_list(cfg.camera.position, 3, [0.0, 1.5, -1.5])
    cfg.camera.rotation = _float_list(cfg.camera.rotation, 4, [0.0, 1.0, 0.0, 0.0])
    dictionary = str(cfg.camera.dictionary or CUSTOM_DICTIONARY_3X3).strip().upper()
    if dictionary not in ARUCO_DICTIONARIES:
        warnings.append(
            f"unknown ArUco dictionary {cfg.camera.dictionary!r}; using "
            f"{CUSTOM_DICTIONARY_3X3}"
        )
        dictionary = CUSTOM_DICTIONARY_3X3
    cfg.camera.dictionary = dictionary
    cfg.camera.marker_detection_width = int(
        _clamp(cfg.camera.marker_detection_width, 0, 3840, int)
    )
    cfg.camera.marker_refine_pose = bool(cfg.camera.marker_refine_pose)
    cfg.camera.max_reprojection_error = _clamp(cfg.camera.max_reprojection_error, 0.1, 100.0, float)
    cfg.camera.mirror_preview = bool(cfg.camera.mirror_preview)
    cfg.camera.horizontal_fov_deg = _clamp(cfg.camera.horizontal_fov_deg, 10.0, 150.0, float)
    cfg.camera.calibration_file = (
        str(cfg.camera.calibration_file or "").strip()
        or "camera_calibration.json"
    )
    cfg.camera.phone_calibration_file = (
        str(cfg.camera.phone_calibration_file or "").strip()
        or "phone_calibrations.json"
    )
    cfg.camera.calibration_board_cols = int(
        _clamp(cfg.camera.calibration_board_cols, 3, 20, int)
    )
    cfg.camera.calibration_board_rows = int(
        _clamp(cfg.camera.calibration_board_rows, 3, 20, int)
    )
    cfg.camera.calibration_square_mm = _clamp(
        cfg.camera.calibration_square_mm, 5.0, 200.0, float
    )
    cfg.camera.calibration_min_views = int(
        _clamp(cfg.camera.calibration_min_views, 4, 60, int)
    )
    if cfg.camera.source == "synthetic":
        # The synthetic scene is rendered with known, fixed geometry. Forcing
        # these values guarantees that marker poses match play space instead
        # of depending on a real camera calibration.
        forced = {
            "horizontal_fov_deg": (65.0, cfg.camera.horizontal_fov_deg),
            "dictionary": (CUSTOM_DICTIONARY_3X3, cfg.camera.dictionary),
            "position": ([0.0, 1.02, -2.60], list(cfg.camera.position)),
            "rotation": ([0.0, 1.0, 0.0, 0.0], list(cfg.camera.rotation)),
            "max_reprojection_error": (8.0, cfg.camera.max_reprojection_error),
            "marker_detection_width": (0, cfg.camera.marker_detection_width),
        }
        for name, (value, current) in forced.items():
            if current != value:
                warnings.append(
                    f"synthetic camera forces {name}={value!r} (was {current!r})"
                )
                setattr(cfg.camera, name, value)

    cfg.tracking.pose_max_age_s = _clamp(cfg.tracking.pose_max_age_s, 0.05, 5.0, float)
    cfg.tracking.mediapipe_max_fps = int(_clamp(cfg.tracking.mediapipe_max_fps, 1, 120, int))
    cfg.tracking.inference_width = int(_clamp(cfg.tracking.inference_width, 0, 3840, int))
    cfg.tracking.inference_height = int(_clamp(cfg.tracking.inference_height, 0, 2160, int))
    cfg.tracking.body_model = str(cfg.tracking.body_model or "full").strip().lower()
    if cfg.tracking.body_model not in ("lite", "full", "heavy"):
        warnings.append(f"unknown body model {cfg.tracking.body_model!r}; using full")
        cfg.tracking.body_model = "full"
    cfg.tracking.mediapipe_delegate = str(
        cfg.tracking.mediapipe_delegate or "auto"
    ).strip().lower()
    if cfg.tracking.mediapipe_delegate not in ("auto", "gpu", "cpu"):
        warnings.append(
            f"unknown MediaPipe delegate {cfg.tracking.mediapipe_delegate!r}; using auto"
        )
        cfg.tracking.mediapipe_delegate = "auto"
    cfg.tracking.model_dir = str(cfg.tracking.model_dir or "").strip()
    cfg.tracking.marker_offsets = _vector_dict(cfg.tracking.marker_offsets, 3)
    cfg.tracking.marker_rotation_offsets = _vector_dict(
        cfg.tracking.marker_rotation_offsets, 4
    )
    cfg.tracking.hand_offsets = _vector_dict(cfg.tracking.hand_offsets, 3)
    cfg.tracking.pose_offsets = _vector_dict(cfg.tracking.pose_offsets, 3)
    cfg.tracking.smoothing_min_cutoff = _clamp(cfg.tracking.smoothing_min_cutoff, 0.0, 100.0, float)
    cfg.tracking.smoothing_beta = _clamp(cfg.tracking.smoothing_beta, 0.0, 10.0, float)
    cfg.tracking.orientation_cutoff = _clamp(cfg.tracking.orientation_cutoff, 0.0, 100.0, float)
    cfg.tracking.pose_prediction_strength = int(
        _clamp(cfg.tracking.pose_prediction_strength, 0, 100, int)
    )
    cfg.tracking.marker_hold_s = _clamp(cfg.tracking.marker_hold_s, 0.02, 2.0, float)
    cfg.tracking.marker_lost_s = _clamp(
        cfg.tracking.marker_lost_s, cfg.tracking.marker_hold_s, 10.0, float
    )
    cfg.tracking.marker_reacquire_frames = int(
        _clamp(cfg.tracking.marker_reacquire_frames, 1, 60, int)
    )
    cfg.tracking.marker_process_noise = _clamp(
        cfg.tracking.marker_process_noise, 0.05, 100.0, float
    )
    cfg.tracking.marker_angular_noise = _clamp(
        cfg.tracking.marker_angular_noise, 0.05, 400.0, float
    )
    cfg.tracking.marker_adaptive_noise = bool(cfg.tracking.marker_adaptive_noise)
    cfg.tracking.marker_static_noise_scale = _clamp(
        cfg.tracking.marker_static_noise_scale, 0.0, 1.0, float
    )
    cfg.tracking.marker_output_smoothing_hz = _clamp(
        cfg.tracking.marker_output_smoothing_hz, 0.0, 60.0, float
    )
    cfg.tracking.marker_exposure_s = _clamp(
        cfg.tracking.marker_exposure_s, 0.0, 0.05, float
    )
    cfg.tracking.marker_min_markers = int(
        _clamp(cfg.tracking.marker_min_markers, 1, 5, int)
    )
    cfg.tracking.marker_min_confidence = _clamp(
        cfg.tracking.marker_min_confidence, 0.0, 1.0, float
    )
    cfg.tracking.marker_lost_position_sigma_m = _clamp(
        cfg.tracking.marker_lost_position_sigma_m, 0.01, 10.0, float
    )
    cfg.tracking.marker_lost_orientation_sigma_deg = _clamp(
        cfg.tracking.marker_lost_orientation_sigma_deg, 0.1, 180.0, float
    )
    cfg.tracking.marker_reinitialize_gap_s = _clamp(
        cfg.tracking.marker_reinitialize_gap_s, 0.0, 5.0, float
    )
    cfg.tracking.body_min_visibility = _clamp(cfg.tracking.body_min_visibility, 0.0, 1.0, float)
    cfg.tracking.landmark_cutoff = _clamp(cfg.tracking.landmark_cutoff, 0.0, 100.0, float)
    cfg.tracking.landmark_beta = _clamp(cfg.tracking.landmark_beta, 0.0, 10.0, float)
    cfg.tracking.hand_trigger_pinch = _clamp(cfg.tracking.hand_trigger_pinch, 0.05, 0.95, float)
    cfg.tracking.manual_hmd_position = _float_list(
        cfg.tracking.manual_hmd_position, 3, [0.0, 1.65, 0.0]
    )
    cfg.tracking.manual_hmd_rotation = _float_list(
        cfg.tracking.manual_hmd_rotation, 4, [0.0, 0.0, 0.0, 1.0]
    )
    cfg.tracking.controller_offset_left = _float_list(
        cfg.tracking.controller_offset_left, 3, [-0.25, 1.25, -0.35]
    )
    cfg.tracking.controller_offset_right = _float_list(
        cfg.tracking.controller_offset_right, 3, [0.25, 1.25, -0.35]
    )
    cfg.tracking.body_scale = _clamp(cfg.tracking.body_scale, 0.2, 3.0, float)
    cfg.tracking.body_position_offset = _float_list(
        cfg.tracking.body_position_offset, 3, [0.0, 0.0, 0.0]
    )
    allowed_roles = {
        "waist",
        "chest",
        "left_foot",
        "right_foot",
        "left_shoulder",
        "right_shoulder",
        "left_hand",
        "right_hand",
    }
    raw_roles = cfg.tracking.tracker_roles
    if not isinstance(raw_roles, (list, tuple)):
        warnings.append(
            "tracking.tracker_roles must be a list; using default roles"
        )
        raw_roles = []
    cleaned_roles = [
        role if isinstance(role, str) and role in allowed_roles else "waist"
        for role in raw_roles[:16]
    ]
    while len(cleaned_roles) < 16:
        cleaned_roles.append("waist")
    cfg.tracking.tracker_roles = cleaned_roles
    for board_name in ("hmd", "left", "right"):
        _validate_board(
            getattr(cfg.tracking.boards, board_name), board_name, warnings
        )

    capacity = DICTIONARY_CAPACITY.get(cfg.camera.dictionary, 0)
    default_bases = {"hmd": 0, "left": 5, "right": 10}
    bases: dict[str, int] = {}
    for name in ("hmd", "left", "right"):
        bases[name] = int(
            _clamp(
                getattr(cfg.tracking, f"{name}_marker_id"),
                0,
                max(0, capacity - 1),
                int,
            )
        )
    spans = {name: set(range(base, base + 5)) for name, base in bases.items()}
    invalid_boards = capacity < 15 or any(
        max(span) >= capacity for span in spans.values()
    )
    overlapping = len(spans["hmd"] | spans["left"] | spans["right"]) != 15
    if invalid_boards or overlapping:
        warnings.append(
            "the HMD, left and right boards need three disjoint five-ID ranges "
            f"inside {cfg.camera.dictionary} (IDs 0-{max(0, capacity - 1)}); "
            "using 0-14"
        )
        if capacity < 15:
            cfg.camera.dictionary = CUSTOM_DICTIONARY_3X3
            capacity = 15
        bases = dict(default_bases)
    for name, base in bases.items():
        setattr(cfg.tracking, f"{name}_marker_id", base)

    cfg.phone.imu_port = int(_clamp(cfg.phone.imu_port, 1, 65535, int))
    cfg.phone.video_port = int(_clamp(cfg.phone.video_port, 1, 65535, int))
    cfg.phone.discovery_port = int(_clamp(cfg.phone.discovery_port, 1, 65535, int))
    cfg.phone.discovery_enabled = bool(cfg.phone.discovery_enabled)
    cfg.phone.usb_bridge = bool(cfg.phone.usb_bridge)
    cfg.phone.camera_enabled = bool(cfg.phone.camera_enabled)
    cfg.phone.camera_port = int(_clamp(cfg.phone.camera_port, 1, 65535, int))
    cfg.phone.camera_bitrate_mbps = _clamp(
        cfg.phone.camera_bitrate_mbps, 1.0, 200.0, float
    )
    cfg.phone.camera_timeout_s = _clamp(cfg.phone.camera_timeout_s, 0.1, 10.0, float)
    if cfg.driver.udp_port == cfg.phone.imu_port:
        used_ports = {
            cfg.driver.udp_port,
            cfg.phone.video_port,
            cfg.phone.camera_port,
            cfg.phone.discovery_port,
            cfg.openxr.remote_port,
            cfg.openxr.capture_port,
        }
        old_imu_port = cfg.phone.imu_port
        replacement = 39101
        while replacement in used_ports:
            replacement += 1
        cfg.phone.imu_port = replacement
        warnings.append(
            f"driver.udp_port and phone.imu_port are both {old_imu_port}; "
            f"using phone.imu_port={replacement}"
        )
    if cfg.phone.camera_enabled and cfg.phone.camera_port in (
        cfg.phone.imu_port,
        cfg.phone.video_port,
    ):
        warnings.append(
            "phone.camera_port must differ from phone.imu_port and "
            "phone.video_port; phone camera disabled"
        )
        cfg.phone.camera_enabled = False
    if cfg.phone.video_enabled and cfg.phone.video_port == cfg.phone.imu_port:
        warnings.append(
            "phone.video_port must differ from phone.imu_port; phone video disabled"
        )
        cfg.phone.video_enabled = False
    if cfg.phone.discovery_enabled and cfg.phone.discovery_port in (
        cfg.phone.imu_port,
        cfg.phone.video_port,
        cfg.phone.camera_port,
    ):
        warnings.append(
            "phone.discovery_port must differ from phone.imu_port, "
            "phone.video_port and phone.camera_port; discovery disabled"
        )
        cfg.phone.discovery_enabled = False
    if cfg.phone.discovery_enabled and cfg.phone.discovery_port == cfg.driver.udp_port:
        warnings.append(
            "phone.discovery_port must differ from driver.udp_port; "
            "discovery disabled"
        )
        cfg.phone.discovery_enabled = False
    if cfg.phone.layout not in ("mono", "sbs", "top_bottom"):
        warnings.append(f"unknown phone layout {cfg.phone.layout!r}; using sbs")
        cfg.phone.layout = "sbs"
    if cfg.phone.capture_source == "openxr" and cfg.phone.layout != "sbs":
        warnings.append("OpenXR eye capture is side-by-side; forcing phone layout sbs")
        cfg.phone.layout = "sbs"
    if cfg.phone.capture_source not in ("test", "screen", "camera", "game", "openxr", "steamvr"):
        warnings.append(f"unknown capture source {cfg.phone.capture_source!r}; using test")
        cfg.phone.capture_source = "test"
    if cfg.phone.capture_source == "openxr" and not cfg.openxr.enabled:
        warnings.append("OpenXR capture requires openxr.enabled; enabling it")
        cfg.openxr.enabled = True
    cfg.phone.width = int(_clamp(cfg.phone.width, 160, 3840, int))
    cfg.phone.height = int(_clamp(cfg.phone.height, 120, 2160, int))
    cfg.phone.fps = int(_clamp(cfg.phone.fps, 1, 240, int))
    if cfg.phone.codec not in ("auto", "jpeg", "hevc", "av1", "h264"):
        warnings.append(f"unknown phone codec {cfg.phone.codec!r}; using auto")
        cfg.phone.codec = "auto"
    if cfg.phone.encoder not in ("auto", "nvenc", "x264"):
        warnings.append(f"unknown phone encoder {cfg.phone.encoder!r}; using auto")
        cfg.phone.encoder = "auto"
    cfg.phone.bitrate_mbps = _clamp(cfg.phone.bitrate_mbps, 1.0, 200.0, float)
    cfg.phone.keyframe_interval_s = _clamp(cfg.phone.keyframe_interval_s, 0.1, 10.0, float)
    cfg.phone.jpeg_quality = int(_clamp(cfg.phone.jpeg_quality, 20, 95, int))
    lens = cfg.phone.lens
    lens.lens_separation_mm = _clamp(lens.lens_separation_mm, 20.0, 120.0, float)
    lens.eye_screen_distance_mm = _clamp(lens.eye_screen_distance_mm, 10.0, 200.0, float)
    lens.screen_width_mm = _clamp(lens.screen_width_mm, 0.0, 400.0, float)
    lens.screen_height_mm = _clamp(lens.screen_height_mm, 0.0, 400.0, float)
    lens.fov_deg = _clamp(lens.fov_deg, 30.0, 150.0, float)
    lens.distortion_k1 = _clamp(lens.distortion_k1, -1.0, 1.0, float)
    lens.distortion_k2 = _clamp(lens.distortion_k2, -1.0, 1.0, float)
    lens.chromatic_aberration = _clamp(lens.chromatic_aberration, 0.0, 0.1, float)
    lens.image_scale = _clamp(lens.image_scale, 0.5, 1.5, float)
    lens.eye_offset_x = _clamp(lens.eye_offset_x, -0.25, 0.25, float)
    lens.eye_offset_y = _clamp(lens.eye_offset_y, -0.25, 0.25, float)
    lens.overscan = _clamp(lens.overscan, 0.0, 0.25, float)
    raw_region = cfg.phone.capture_region
    if isinstance(raw_region, (list, tuple)):
        try:
            region = [int(v) for v in raw_region[:4]]
        except (TypeError, ValueError, OverflowError):
            warnings.append("phone.capture_region must contain integers; ignoring it")
            region = []
        if region and len(region) != 4:
            warnings.append(
                "phone.capture_region needs x, y, width and height; ignoring it"
            )
            region = []
    else:
        if raw_region not in (None, []):
            warnings.append(
                "phone.capture_region needs x, y, width and height; ignoring it"
            )
        region = []
    cfg.phone.capture_region = region

    cfg.gamepad.synthetic = bool(cfg.gamepad.synthetic)
    cfg.gamepad.poll_hz = int(_clamp(cfg.gamepad.poll_hz, 50, 1000, int))
    cfg.gamepad.hotplug_interval_s = _clamp(
        cfg.gamepad.hotplug_interval_s, 0.25, 10.0, float
    )
    cfg.gamepad.deadzone = _clamp(cfg.gamepad.deadzone, 0.0, 0.6, float)
    cfg.gamepad.trigger_threshold = _clamp(cfg.gamepad.trigger_threshold, 0.05, 0.95, float)
    cfg.gamepad.left_index = int(_clamp(cfg.gamepad.left_index, 0, 15, int))
    cfg.gamepad.right_index = int(_clamp(cfg.gamepad.right_index, 0, 15, int))
    if cfg.gamepad.left_index == cfg.gamepad.right_index and not cfg.gamepad.synthetic:
        warnings.append("left and right gamepads use the same index")
    cfg.openxr.enabled = bool(cfg.openxr.enabled)
    cfg.openxr.manage_service = bool(cfg.openxr.manage_service)
    cfg.openxr.send_rate_hz = int(_clamp(cfg.openxr.send_rate_hz, 20, 250, int))
    cfg.openxr.view_width = int(_clamp(cfg.openxr.view_width, 320, 7680, int))
    cfg.openxr.view_height = int(_clamp(cfg.openxr.view_height, 240, 4320, int))
    cfg.openxr.ipd_m = _clamp(cfg.openxr.ipd_m, 0.03, 0.1, float)
    cfg.openxr.remote_host = str(cfg.openxr.remote_host or "127.0.0.1")
    cfg.openxr.capture_host = str(cfg.openxr.capture_host or "127.0.0.1")
    if cfg.openxr.capture_port == cfg.openxr.remote_port:
        warnings.append("OpenXR capture and remote ports are the same; using 39102/4242")
        cfg.openxr.capture_port = 39102
        cfg.openxr.remote_port = 4242
    openxr_ports = (cfg.openxr.capture_port, cfg.openxr.remote_port)
    if (
        cfg.phone.discovery_enabled
        and cfg.openxr.enabled
        and cfg.phone.discovery_port in openxr_ports
    ):
        warnings.append(
            "phone.discovery_port must differ from openxr.capture_port and "
            "openxr.remote_port; discovery disabled"
        )
        cfg.phone.discovery_enabled = False
    if (
        cfg.phone.camera_enabled
        and cfg.openxr.enabled
        and cfg.phone.camera_port in openxr_ports
    ):
        warnings.append(
            "phone.camera_port must differ from openxr.capture_port and "
            "openxr.remote_port; phone camera disabled"
        )
        cfg.phone.camera_enabled = False
    if (
        cfg.phone.video_enabled
        and cfg.openxr.enabled
        and cfg.phone.video_port in openxr_ports
    ):
        warnings.append(
            "phone.video_port must differ from openxr.capture_port and "
            "openxr.remote_port; phone video disabled"
        )
        cfg.phone.video_enabled = False
    if cfg.openxr.enabled and cfg.phone.imu_port in openxr_ports:
        used_ports = {
            cfg.driver.udp_port,
            cfg.phone.video_port,
            cfg.phone.camera_port,
            cfg.phone.discovery_port,
            *openxr_ports,
        }
        replacement = 39101
        while replacement in used_ports:
            replacement += 1
        cfg.phone.imu_port = replacement
        warnings.append(
            "phone.imu_port must differ from openxr.capture_port and "
            f"openxr.remote_port; using phone.imu_port={replacement}"
        )

    cfg.ui.preview_width = int(_clamp(cfg.ui.preview_width, 240, 1920, int))
    cfg.ui.preview_fps = int(_clamp(cfg.ui.preview_fps, 1, 60, int))
    cfg.ui.dark_theme = bool(cfg.ui.dark_theme)
    cfg.ui.start_tracking_on_launch = bool(cfg.ui.start_tracking_on_launch)
    cfg.ui.minimize_to_tray = bool(cfg.ui.minimize_to_tray)
    return warnings


def load_config(path: str | Path | None = None) -> tuple[AppConfig, list[str]]:
    config = AppConfig()
    warnings: list[str] = []
    target = Path(path).expanduser() if path else default_config_path()
    if target.exists():
        try:
            values = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                warnings.append(f"config root is not an object: {target}")
            else:
                try:
                    version = int(values.get("config_version", 0))
                except (TypeError, ValueError, OverflowError):
                    version = 0
                if version > CONFIG_VERSION:
                    warnings.append(
                        f"configuration version {version} at {target} is newer "
                        f"than supported version {CONFIG_VERSION}; starting fresh"
                    )
                else:
                    if version != CONFIG_VERSION:
                        warnings.append(
                            f"migrating configuration from version {version} to "
                            f"{CONFIG_VERSION} at {target}"
                        )
                    _merge_dataclass(config, values, warnings)
                    config.config_version = CONFIG_VERSION
        except (OSError, ValueError) as exc:
            warnings.append(f"could not read config {target}: {exc}")
    warnings.extend(validate_config(config))
    return config, warnings


def _config_payload(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        result: dict[str, Any] = {}
        for spec in _field_specs(type(value)):
            field_value = getattr(value, spec.name)
            kind = spec.kind
            if kind < _KIND_LIST:
                result[spec.name] = field_value
            elif kind == _KIND_LIST:
                result[spec.name] = list(field_value)
            elif kind == _KIND_DICT_LIST:
                result[spec.name] = {
                    key: list(items) for key, items in field_value.items()
                }
            else:
                result[spec.name] = _config_payload(field_value)
        return result
    if isinstance(value, list):
        return [_config_payload(item) for item in value]
    if isinstance(value, dict):
        return {
            _config_payload(key): _config_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        if hasattr(value, "_fields"):
            return type(value)(*(_config_payload(item) for item in value))
        return tuple(_config_payload(item) for item in value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return copy.deepcopy(value)


def save_config(config: AppConfig, path: str | Path | None = None) -> Path:
    validate_config(config)
    target = Path(path).expanduser() if path else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _config_payload(config)
    payload["config_version"] = CONFIG_VERSION
    return atomic_write_text(
        target, json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def config_dir_for(path: str | Path | None) -> Path:
    return (Path(path).expanduser().parent if path else default_config_path().parent)


def resolve_relative(path_value: str, base_dir: Path) -> Path:
    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()
