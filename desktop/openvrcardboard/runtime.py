"""Application runtime: wires capture, tracking, fusion, driver and phone."""

from __future__ import annotations

import dataclasses
import logging
import math
import numbers
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from . import integration
from .adb_bridge import AdbBridge
from .calibration import (
    CameraCalibrationStore,
    camera_model_for_config,
    camera_pose,
)
from .config import (
    AppConfig,
    config_dir_for,
    load_config,
    resolve_relative,
    save_config,
    validate_config,
)
from .discovery import PairRequest, PhoneDiscoveryServer
from .driver_link import DriverLink
from .fusion import PhonePoseEstimator, PoseComposer, prediction_horizon_ms
from .game import GameInput
from .gamepad import GamepadManager
from .openxr import OpenXRManager
from .pairing import PairingStore, TokenRegistry
from .phone_camera import PhoneCameraReceiver
from .phone_link import PhoneImuReceiver
from .pipeline import FusionWorker, TrackingWorker, gpu_artifact_rates
from .protocol import DeviceId
from .setup_guide import SetupReport, evaluate_setup
from .state import SharedState
from .tuning import (
    PREDICTION_STRENGTH_DEFAULT,
    apply_smoothness,
    clamp_prediction_strength,
    motion_smoothness,
)
from .types import PhoneSample, RuntimeStatus
from .video import VideoError
from .video_server import VideoStreamServer

LOGGER = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite numbers so the result is strict JSON."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))
    return value


class Runtime:
    """Owns every background component and exposes lifecycle/status."""

    def __init__(self, config: AppConfig, config_path: Optional[Path] = None):
        self.config = config
        self.config_path = Path(config_path) if config_path else None
        self.base_dir = config_dir_for(self.config_path)
        warnings: list[str] = []

        self.model, model_warnings = camera_model_for_config(
            config.camera, self.base_dir
        )
        warnings.extend(model_warnings)
        self.camera_position, self.camera_rotation = camera_pose(config.camera)
        phone_calibration_path = resolve_relative(
            str(
                getattr(config.camera, "phone_calibration_file", "")
                or "phone_calibrations.json"
            ),
            self.base_dir,
        )
        self.phone_calibrations = CameraCalibrationStore(phone_calibration_path)

        self.state = SharedState()
        for warning in warnings:
            self.state.add_note(warning)
        self._warnings = warnings

        self.pairing_store = PairingStore(self.base_dir / "phone_peers.json")
        self.token_registry = TokenRegistry()
        self._pair_request_handler = None
        self._refresh_phone_tokens()

        initial_prediction_ms = prediction_horizon_ms(
            0.0,
            0.0,
            config.tracking.pose_prediction_strength,
            fallback_fps=float(config.camera.fps or 60.0),
        )
        self.driver = DriverLink(
            host=config.driver.udp_host,
            port=config.driver.udp_port,
            rate_hz=config.driver.state_rate_hz,
            # The fusion worker replaces this with the adaptive per-frame
            # horizon before the first STATE packet is sent.
            prediction_ms=initial_prediction_ms,
            on_haptic=self._on_haptic,
        )
        self.phone = PhoneImuReceiver(
            port=config.phone.imu_port,
            token_registry=self.token_registry,
            tcp=True,
            on_sample=self._on_phone_sample,
        )
        artifact_color_fps, artifact_inference_fps = gpu_artifact_rates(config)
        boards = config.tracking.boards
        marker_size = max(
            float(getattr(board, "central_marker_m", 0.08))
            for board in (boards.hmd, boards.left, boards.right)
        )
        self.phone_camera = PhoneCameraReceiver(
            config.phone,
            token_registry=self.token_registry,
            detection_width=config.camera.marker_detection_width,
            inference_width=config.tracking.inference_width,
            inference_height=config.tracking.inference_height,
            color_fps=artifact_color_fps,
            inference_fps=artifact_inference_fps,
            marker_size=marker_size,
            horizontal_fov_deg=config.camera.horizontal_fov_deg,
            copy_gray=False,
        )
        self.discovery = PhoneDiscoveryServer(
            config.phone,
            self.pairing_store,
            token_registry=self.token_registry,
            on_pair_request=self._handle_pair_request,
            on_peers_changed=self._refresh_phone_tokens,
            on_event=self._on_phone_event,
        )
        self.adb_bridge = AdbBridge(config.phone)
        self.estimator = PhonePoseEstimator(
            neutral_position=config.tracking.manual_hmd_position,
            recenter_on_start=config.tracking.phone_recenter_on_start,
            auto_recenter=config.tracking.phone_auto_recenter,
        )
        self.composer = PoseComposer(
            config.tracking,
            config.driver.tracker_count,
            phone_estimator=self.estimator,
        )
        self.gamepads = GamepadManager(self.state, config.gamepad)
        self.openxr = OpenXRManager(config.openxr, on_haptic=self._on_openxr_haptic)
        self.tracking = TrackingWorker(
            self.state,
            config,
            self.model,
            self.camera_position,
            self.camera_rotation,
            phone_camera=self.phone_camera if config.phone.camera_enabled else None,
            phone_calibrations=self.phone_calibrations,
        )
        self.fusion = FusionWorker(
            self.state,
            config,
            self.composer,
            self.estimator,
            self.driver,
            rate_hz=config.driver.state_rate_hz,
            on_frame=self.openxr.update_frame,
        )
        self.video: Optional[VideoStreamServer] = None

        self._lock = threading.RLock()
        self._running = False
        self._video_error = ""
        self._started_at = 0.0
        self._setup_lock = threading.Lock()
        self._setup_cache: Optional[SetupReport] = None
        self._setup_cache_at = 0.0
        self._setup_cache_integration = False
        self._xr_processes: list = []
        self._xr_capture_activations = 0
        self._xr_capture_previous_source: Optional[str] = None
        self._xr_capture_video_was_running = False
        self._xr_capture_started_video = False
        self._capture_request_stop = threading.Event()
        self._capture_request_thread: Optional[threading.Thread] = None

    @classmethod
    def _construct(
        cls,
        config: AppConfig,
        config_path: Optional[Path] = None,
    ) -> "Runtime":
        """Build a runtime and release any sockets if construction fails.

        Components bind sockets in their constructors (the phone IMU link and
        driver UDP socket).  If a later component raises, garbage collection
        is not prompt enough to guarantee the port is free before
        ``apply_config`` tries to restore the previous runtime.
        """
        runtime = cls.__new__(cls)
        try:
            runtime.__init__(config, config_path)  # type: ignore[misc]
        except Exception:
            runtime._cleanup_partial()
            raise
        return runtime

    def _cleanup_partial(self) -> None:
        for name in (
            "tracking",
            "fusion",
            "gamepads",
            "openxr",
            "adb_bridge",
            "discovery",
            "phone_camera",
            "phone",
            "driver",
            "video",
        ):
            component = getattr(self, name, None)
            if component is None:
                continue
            stop = getattr(component, "stop", None)
            if not callable(stop):
                continue
            try:
                stop()
            except Exception:
                LOGGER.debug(
                    "failed to clean up partial %s", name, exc_info=True
                )

    def _bind_callbacks(self) -> None:
        """Point component callbacks at this runtime after a dict swap.

        ``apply_config`` moves components from a freshly constructed runtime
        into ``self`` with ``__dict__.update``.  Bound methods installed by
        the temporary instance would otherwise keep it alive and read stale
        attribute snapshots if the runtime changes again.
        """
        driver = getattr(self, "driver", None)
        if driver is not None:
            driver.on_haptic = self._on_haptic
        phone = getattr(self, "phone", None)
        if phone is not None:
            phone.on_sample = self._on_phone_sample
        discovery = getattr(self, "discovery", None)
        if discovery is not None:
            discovery.on_pair_request = self._handle_pair_request
            discovery.on_peers_changed = self._refresh_phone_tokens
            discovery.on_event = self._on_phone_event
        fusion = getattr(self, "fusion", None)
        openxr = getattr(self, "openxr", None)
        if fusion is not None and openxr is not None:
            fusion.on_frame = self.openxr.update_frame
        if openxr is not None:
            capture = getattr(openxr, "capture", None)
            if capture is not None:
                capture.on_haptic = self._on_openxr_haptic

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    @property
    def warnings(self) -> list[str]:
        return list(self._warnings)

    def start(self, start_tracking: Optional[bool] = None) -> list[str]:
        """Start all components. Returns notes for anything that failed."""
        problems: list[str] = []
        with self._lock:
            if self._running:
                return problems
            self._running = True
            self._started_at = time.monotonic()

            try:
                self.driver.start()
            except Exception as exc:
                problems.append(f"driver link: {exc}")
                self.state.set_status(last_error=f"driver link: {exc}")
            if self.config.phone.discovery_enabled:
                try:
                    self.discovery.start()
                except Exception as exc:
                    problems.append(f"phone discovery: {exc}")
                    self.state.set_status(last_error=f"phone discovery: {exc}")
            if self.config.phone.usb_bridge:
                try:
                    self.adb_bridge.start()
                except Exception as exc:
                    problems.append(f"USB bridge: {exc}")
                    self.state.set_status(last_error=f"USB bridge: {exc}")
            try:
                self.phone.start()
            except Exception as exc:
                problems.append(f"phone IMU: {exc}")
                self.state.set_status(last_error=f"phone IMU: {exc}")

            if self.config.phone.camera_enabled:
                try:
                    self.phone_camera.start()
                    self.state.add_note(
                        f"phone camera listening on port "
                        f"{self.phone_camera.local_port}"
                    )
                except Exception as exc:
                    problems.append(f"phone camera: {exc}")
                    self.state.set_status(last_error=f"phone camera: {exc}")
            else:
                self.state.add_note("phone camera mode is disabled")

            if self.config.openxr.enabled:
                try:
                    integration.refresh_openxr_runtime(
                        self.base_dir / "integration.json"
                    )
                except Exception:
                    LOGGER.debug("could not refresh stable OpenXR runtime", exc_info=True)
                try:
                    self.openxr.start()
                except Exception as exc:
                    problems.append(f"OpenXR bridge: {exc}")
                    self.state.set_status(last_error=f"OpenXR bridge: {exc}")

            if self.config.gamepad.enabled:
                try:
                    self.gamepads.start()
                except Exception as exc:
                    problems.append(f"gamepads: {exc}")
                    self.state.set_status(last_error=f"gamepads: {exc}")
            else:
                self.state.add_note("gamepad emulation is disabled")

            should_track = (
                self.config.ui.start_tracking_on_launch
                if start_tracking is None
                else bool(start_tracking)
            )
            if should_track:
                try:
                    self.tracking.start()
                except Exception as exc:
                    problems.append(f"tracking: {exc}")
                    self.state.set_status(last_error=f"tracking: {exc}")

            try:
                self.fusion.start()
            except Exception as exc:
                problems.append(f"fusion: {exc}")
                self.state.set_status(last_error=f"fusion: {exc}")

            if self.config.phone.stream_on_launch and self.config.phone.video_enabled:
                try:
                    self.start_video()
                except Exception as exc:
                    problems.append(f"video: {exc}")
                    self._video_error = str(exc)
            self._capture_request_stop.clear()
            if self._capture_request_thread is None or not self._capture_request_thread.is_alive():
                thread = threading.Thread(
                    target=self._watch_capture_requests,
                    name="openvrcardboard-xr-capture-requests",
                    daemon=True,
                )
                self._capture_request_thread = thread
                thread.start()
        for problem in problems:
            self.state.add_note(problem)
            LOGGER.warning("%s", problem)
        LOGGER.info("runtime started")
        return problems

    def stop(self) -> None:
        with self._lock:
            if not any(
                (
                    self._running,
                    self.tracking.running,
                    self.fusion.running,
                    self.gamepads.running,
                    self.openxr.running,
                    self.phone.local_port,
                    self.phone_camera.running,
                    self.discovery.running,
                    self.adb_bridge.running,
                    self.driver.local_port,
                    self.video is not None,
                    bool(self._xr_processes),
                )
            ):
                return
            self._running = False
            processes = list(self._xr_processes)
            self._xr_processes = []
            for process in processes:
                try:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=3.0)
                        except Exception:
                            process.kill()
                except Exception:
                    LOGGER.debug("could not stop XR application", exc_info=True)
            self._capture_request_stop.set()
            request_thread = self._capture_request_thread
            self._capture_request_thread = None
            if (
                request_thread is not None
                and request_thread is not threading.current_thread()
            ):
                try:
                    request_thread.join(timeout=1.0)
                except RuntimeError:
                    pass
            self.stop_video()
            if self._xr_capture_activations > 0:
                self._xr_capture_activations = 1
                self._release_openxr_capture(restore_video=False)
            for name, component in (
                ("USB bridge", self.adb_bridge),
                ("phone discovery", self.discovery),
                ("fusion worker", self.fusion),
                ("tracking worker", self.tracking),
                ("gamepad manager", self.gamepads),
                ("OpenXR bridge", self.openxr),
                ("phone camera", self.phone_camera),
                ("phone IMU", self.phone),
                ("driver link", self.driver),
            ):
                stop = getattr(component, "stop", None)
                if not callable(stop):
                    continue
                try:
                    stop()
                except Exception as exc:
                    LOGGER.warning("failed to stop %s: %s", name, exc)
                    self.state.add_note(f"failed to stop {name}: {exc}")
        LOGGER.info("runtime stopped")

    def __enter__(self) -> "Runtime":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Tracking controls
    # ------------------------------------------------------------------
    def start_tracking(self) -> list[str]:
        problems: list[str] = []
        try:
            self.tracking.start()
        except Exception as exc:
            problems.append(f"tracking: {exc}")
        self.state.set_hand_input_options(
            self.config.tracking.hand_inputs,
            self.config.tracking.hand_trigger_pinch,
        )
        return problems

    def stop_tracking(self) -> None:
        self.tracking.stop()
        self.state.clear_markers()
        self.state.clear_hands()
        self.state.set_body(None)
        self.state.set_preview(None)

    def recenter(self) -> None:
        """Re-zero the phone orientation and ask the phone to recenter too."""
        self.state.request_recenter()
        if self.video is not None:
            try:
                self.video.recenter()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Video
    # ------------------------------------------------------------------
    @property
    def video_error(self) -> str:
        return self._video_error

    def start_video(self) -> None:
        if self.config.phone.video_enabled is False:
            error = "phone video is disabled in the configuration"
            self._video_error = error
            raise VideoError(error)
        with self._lock:
            if self.video is not None and self.video.running:
                return
            stale = self.video
            if stale is not None:
                self.video = None
                try:
                    stale.stop()
                except Exception as exc:
                    LOGGER.debug("stale video stop failed: %s", exc)
            try:
                server = VideoStreamServer(
                    self.config.phone,
                    view_provider=self._game_input,
                    capture_provider=self.openxr.capture,
                    token_registry=self.token_registry,
                )
                try:
                    server.start()
                except BaseException:
                    try:
                        server.stop()
                    except Exception:
                        LOGGER.debug("failed to clean up video server", exc_info=True)
                    raise
            except Exception as exc:
                self._video_error = str(exc)
                raise
            self.video = server
            self._video_error = ""
            self.state.add_note(
                f"phone video streaming on port {server.local_port}"
            )

    def stop_video(self) -> None:
        with self._lock:
            self._video_error = ""
            video = self.video
            self.video = None
            if video is None:
                return
            try:
                video.stop()
            except Exception as exc:
                LOGGER.debug("video stop failed: %s", exc)

    def toggle_video(self) -> bool:
        if self.video is not None and self.video.running:
            self.stop_video()
            return False
        self.start_video()
        return True

    def _game_input(self) -> GameInput:
        orientation, steer_x, steer_y, trigger = self.state.game_inputs()
        return GameInput(
            orientation=orientation,
            steer_x=steer_x,
            steer_y=steer_y,
            trigger=trigger,
        )

    def video_stats(self):
        video = self.video
        return video.stats() if video is not None else None

    # ------------------------------------------------------------------
    # Pairing / discovery callbacks
    # ------------------------------------------------------------------
    def set_pair_request_handler(self, handler) -> None:
        """Install the UI callback that approves phone pairing requests."""
        self._pair_request_handler = handler
        discovery = getattr(self, "discovery", None)
        if discovery is not None:
            discovery.set_pair_request_handler(self._handle_pair_request)

    def _handle_pair_request(self, request: PairRequest) -> bool:
        handler = self._pair_request_handler
        if handler is None:
            LOGGER.info(
                "declining pairing request from %s (%s): no desktop UI",
                request.phone_name,
                request.address,
            )
            self.state.add_note(
                f"pairing request from {request.phone_name} declined (no approval UI)"
            )
            return False
        try:
            return bool(handler(request))
        except Exception:
            LOGGER.exception("pairing confirmation failed")
            return False

    def _refresh_phone_tokens(self) -> None:
        self.token_registry.update(self.pairing_store.all_tokens())

    def _on_phone_event(self, message: str, detail: dict) -> None:
        LOGGER.info("%s", message)
        self.state.add_note(message)

    def clear_paired_phones(self) -> int:
        removed = self.pairing_store.clear_peers()
        self._refresh_phone_tokens()
        if removed:
            self.state.add_note(f"forgot {removed} paired phone(s)")
            self.invalidate_setup()
        return removed

    # ------------------------------------------------------------------
    # User-facing setup / health guidance
    # ------------------------------------------------------------------
    def invalidate_setup(self) -> None:
        """Force the next setup report to re-run integration discovery."""
        with self._setup_lock:
            self._setup_cache = None
            self._setup_cache_at = 0.0
            self._setup_cache_integration = False

    def setup_report(
        self,
        *,
        max_age_s: float = 2.5,
        check_integration: bool = True,
        status: Optional[RuntimeStatus] = None,
        tracking: Optional[dict] = None,
    ) -> SetupReport:
        """Return the ordered setup/health checklist for the UI.

        Live camera/phone state is cheap, while discovering SteamVR and reading
        the integration record touches the filesystem. The full report is
        therefore cached for a couple of seconds so the main window can refresh
        often without doing I/O on every timer tick. Callers that already
        sampled a live snapshot can pass it so the report does not sample the
        components again.
        """
        now = time.monotonic()
        with self._setup_lock:
            cached = self._setup_cache
            if (
                cached is not None
                and max_age_s > 0
                and (now - self._setup_cache_at) <= max_age_s
                and (not check_integration or self._setup_cache_integration)
            ):
                # Reports built without integration still contain the live
                # items; callers that only need camera/phone state can reuse
                # whatever was computed most recently.
                return cached
        report = evaluate_setup(
            self.config,
            runtime=self,
            base_dir=self.base_dir,
            check_integration=check_integration,
            status=status,
            tracking=tracking,
        )
        with self._setup_lock:
            self._setup_cache = report
            self._setup_cache_at = time.monotonic()
            self._setup_cache_integration = bool(check_integration)
        return report

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    def save(self) -> Path:
        target = save_config(self.config, self.config_path)
        self.state.add_note(f"configuration saved to {target}")
        return target

    def motion_tuning(self) -> tuple[int, int]:
        """Return ``(prediction_strength, movement_smoothness)`` percentages."""
        tracking = self.config.tracking
        return (
            clamp_prediction_strength(
                getattr(
                    tracking,
                    "pose_prediction_strength",
                    PREDICTION_STRENGTH_DEFAULT,
                )
            ),
            motion_smoothness(tracking),
        )

    def set_motion_tuning(
        self,
        *,
        prediction_strength: Optional[float] = None,
        smoothness: Optional[float] = None,
    ) -> tuple[int, int]:
        """Apply live tracking-feel changes without restarting components.

        Prediction strength is read by the fusion worker on every frame, so
        updating the shared tracking config takes effect immediately.  The
        smoothness slider rewrites the board filter fields and pushes the new
        process noise into an already running board tracker; when tracking is
        stopped the next start picks the fields up normally.
        """
        tracking = self.config.tracking
        if prediction_strength is not None:
            tracking.pose_prediction_strength = clamp_prediction_strength(
                prediction_strength
            )
        if smoothness is not None:
            apply_smoothness(tracking, smoothness)
            markers = getattr(getattr(self, "tracking", None), "markers", None)
            update_noise = getattr(markers, "set_process_noise", None)
            if callable(update_noise):
                update_noise(
                    tracking.marker_process_noise,
                    tracking.marker_angular_noise,
                )
        return self.motion_tuning()

    def apply_config(self, config: AppConfig) -> list[str]:
        """Replace config and restart components so changes take effect."""
        warnings = validate_config(config)
        old_config = self.config
        pair_request_handler = self._pair_request_handler
        was_running = self._running
        was_tracking = self.tracking.running
        was_video = self.video is not None and self.video.running
        # The phone IMU receiver binds its UDP and TCP ports in the
        # constructor, so the previous runtime must be stopped before the
        # replacement is built.
        self.stop()
        try:
            new_runtime = Runtime._construct(config, self.config_path)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("could not rebuild runtime")
            warnings.append(f"could not apply configuration: {exc}")
            try:
                restored = Runtime._construct(old_config, self.config_path)
            except Exception as restore_exc:
                LOGGER.exception("could not restore previous runtime")
                warnings.append(
                    f"could not restore previous configuration: {restore_exc}"
                )
                for warning in warnings:
                    self.state.add_note(warning)
                return warnings
            restored.set_pair_request_handler(pair_request_handler)
            self.__dict__.update(restored.__dict__)
            self._bind_callbacks()
            for warning in warnings:
                self.state.add_note(warning)
            if was_running:
                warnings.extend(self.start(start_tracking=was_tracking))
            self._restore_video(was_video, warnings)
            return warnings
        new_runtime.set_pair_request_handler(pair_request_handler)
        # Move the freshly built components into this instance so callers
        # holding a Runtime reference keep working.
        self.__dict__.update(new_runtime.__dict__)
        self._bind_callbacks()
        for warning in warnings:
            self.state.add_note(warning)
        if was_running:
            # Do not silently start a camera the user had stopped; the driver,
            # phone link and video follow their own configuration.
            warnings.extend(self.start(start_tracking=was_tracking))
        self._restore_video(was_video, warnings)
        return warnings

    def _restore_video(self, was_video: bool, warnings: list[str]) -> None:
        """Restart manually-started video after a config reload."""
        if not was_video or self.video is not None:
            return
        if not self.config.phone.video_enabled:
            return
        try:
            self.start_video()
        except Exception as exc:
            warnings.append(f"video: {exc}")
            self.state.add_note(f"video: {exc}")

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def _status_from_samples(
        self,
        state_status: RuntimeStatus,
        phone_stats,
        driver_stats,
        video_stats,
        gamepad_status: dict,
        openxr_stats: dict,
    ) -> RuntimeStatus:
        status = state_status
        status.phone_rate_hz = phone_stats.rate_hz
        status.phone_address = phone_stats.address
        status.phone_last_seen = phone_stats.last_seen
        status.phone_accurate = phone_stats.accurate
        status.driver_connected = driver_stats.connected
        status.driver_packets = driver_stats.send_packets
        if driver_stats.last_status is not None:
            last = driver_stats.last_status
            status.driver_status = {
                "device_count": int(last.device_count),
                "uptime_ms": int(last.uptime_ms),
                "state_packets": int(last.state_packets),
                "parse_errors": int(last.parse_errors),
            }
        if video_stats is not None:
            status.video_clients = video_stats.clients
            status.video_fps = video_stats.fps
            status.video_frames = video_stats.frames
            status.video_last_error = video_stats.last_error
        status.gamepads = [
            f"{side}: {info['name']}"
            for side, info in gamepad_status.get("pads", {}).items()
        ]
        status.openxr = openxr_stats
        if self._video_error:
            status.video_last_error = self._video_error
        return status

    def _tracking_from_samples(
        self,
        state_status: RuntimeStatus,
        camera,
        phone_stats,
        driver_stats,
        gamepad_status: dict,
        openxr_stats: dict,
    ) -> dict:
        frames_processed = self.tracking.frames_processed
        frames_skipped = self.tracking.frames_skipped
        processed_fps = self.tracking.processed_fps
        capture_age_ms = self.tracking.capture_age_ms
        return {
            "running": self.tracking.running,
            "camera": {
                "fps": camera.fps,
                "frame_ms": camera.frame_ms,
                "width": camera.width,
                "height": camera.height,
                "frames": camera.frames,
                "error": camera.last_error,
                "opened": camera.opened,
                "fourcc": camera.fourcc,
                "mode_ok": camera.mode_ok,
                "requested_width": camera.requested_width,
                "requested_height": camera.requested_height,
                "requested_fps": camera.requested_fps,
                "inference_ms": state_status.inference_ms,
                "timestamp_source": camera.timestamp_source,
                "exposure": camera.exposure,
                "gain": camera.gain,
                "brightness": camera.brightness,
                "detected_markers": camera.detected_markers,
                "visible_markers": camera.visible_markers,
                "auto_control": camera.auto_control,
                "auto_actions": camera.auto_actions,
                "source": camera.source,
                "device": camera.device,
                "dropped_frames": camera.dropped_frames,
                "phone_connected": camera.phone_connected,
                "phone_active": camera.phone_active,
                "frames_processed": frames_processed,
                "frames_skipped": frames_skipped,
                "processed_fps": processed_fps,
                "capture_age_ms": capture_age_ms,
            },
            "phone_camera": self.phone_camera.status(),
            "markers": self.markers_available(),
            "hands": self.hands_available(),
            "body": self.body_available(),
            "marker_status": (
                self.tracking.markers.status()
                if self.tracking.markers is not None
                else {}
            ),
            "hand_status": (
                self.tracking.hands.status()
                if self.tracking.hands is not None
                else {}
            ),
            "body_status": (
                self.tracking.body.status()
                if self.tracking.body is not None
                else {}
            ),
            "gamepads": gamepad_status,
            "phone": {
                "rate_hz": phone_stats.rate_hz,
                "address": phone_stats.address,
                "samples": phone_stats.samples,
            },
            "driver": {
                "connected": driver_stats.connected,
                "packets": driver_stats.send_packets,
                "prediction_ms": driver_stats.prediction_ms,
                "prediction_strength": self.config.tracking.pose_prediction_strength,
                "capture_age_ms": capture_age_ms,
                "processed_fps": processed_fps,
            },
            "openxr": openxr_stats,
        }

    def status(self) -> RuntimeStatus:
        state_status = self.state.status()
        phone_stats = self.phone.stats()
        driver_stats = self.driver.stats()
        video_stats = self.video_stats()
        gamepad_status = self.gamepads.status()
        openxr_stats = self.openxr.stats()
        return self._status_from_samples(
            state_status,
            phone_stats,
            driver_stats,
            video_stats,
            gamepad_status,
            openxr_stats,
        )

    def tracking_status(self) -> dict:
        state_status = self.state.status()
        camera = self.tracking.camera.stats()
        phone_stats = self.phone.stats()
        driver_stats = self.driver.stats()
        gamepad_status = self.gamepads.status()
        openxr_stats = self.openxr.stats()
        return self._tracking_from_samples(
            state_status,
            camera,
            phone_stats,
            driver_stats,
            gamepad_status,
            openxr_stats,
        )

    def status_snapshot(self) -> tuple[RuntimeStatus, dict]:
        """Return status and tracking snapshots from one component sample.

        The UI refreshes both views on the same timer tick; sampling each
        component once avoids taking their locks and walking gamepad state
        twice while keeping both views consistent at the same instant.
        """
        state_status = self.state.status()
        camera = self.tracking.camera.stats()
        phone_stats = self.phone.stats()
        driver_stats = self.driver.stats()
        video_stats = self.video_stats()
        gamepad_status = self.gamepads.status()
        openxr_stats = self.openxr.stats()
        tracking = self._tracking_from_samples(
            state_status,
            camera,
            phone_stats,
            driver_stats,
            gamepad_status,
            openxr_stats,
        )
        status = self._status_from_samples(
            state_status,
            phone_stats,
            driver_stats,
            video_stats,
            gamepad_status,
            openxr_stats,
        )
        return status, tracking

    def markers_available(self) -> bool:
        return self.tracking.markers is not None

    def hands_available(self) -> bool:
        return self.tracking.hands is not None

    def body_available(self) -> bool:
        return self.tracking.body is not None

    def integration_state(self) -> integration.InstallState:
        """Return the integration record merged with the actual disk state."""
        return integration.status(self.base_dir / "integration.json")

    # ------------------------------------------------------------------
    # Generic OpenXR application launching
    # ------------------------------------------------------------------
    def _watch_capture_requests(self) -> None:
        """Watch for local capture activation requests and capture clients.

        ``openvrcardboard --launch-xr`` can reuse an already-running runtime
        (its Monado and capture ports are open) without owning the video
        server. It creates an empty request file while the XR application is
        running. Independently, an OpenXR application launched outside this
        app (for example WayVR from the desktop menu) connects directly to
        the capture shim server; treat that connection as a request too.
        This loop temporarily switches the running video server to the OpenXR
        capture source and restores it when both the request and the client
        disappear.
        """
        directory = self.base_dir / "xr-capture-requests"
        held: set[str] = set()
        client_request = "__openxr_capture_client__"
        while not self._capture_request_stop.wait(0.15):
            try:
                if directory.is_dir():
                    names = {
                        entry.name
                        for entry in directory.iterdir()
                        if entry.name.endswith(".req")
                    }
                else:
                    names = set()
            except OSError:
                continue
            try:
                capture_connected = bool(
                    self.config.openxr.enabled
                    and self.openxr.capture.stats().connected
                )
            except Exception:
                capture_connected = False
            if capture_connected:
                names.add(client_request)
            if self._capture_request_stop.is_set():
                break
            for name in sorted(names - held):
                if self._capture_request_stop.is_set():
                    break
                try:
                    self._activate_openxr_capture()
                except Exception as exc:
                    LOGGER.warning(
                        "could not activate OpenXR capture for %s: %s", name, exc
                    )
                    continue
                held.add(name)
            for name in sorted(held - names):
                held.discard(name)
                self._release_openxr_capture()

    def _activate_openxr_capture(self) -> None:
        """Temporarily route phone video from the OpenXR capture shim.

        The user's configured capture source is only overridden in memory for
        the duration of an XR launch; the video server is restarted so an
        already-running stream picks up the new source immediately.
        """
        with self._lock:
            if not self._running:
                return
            if self._xr_capture_activations > 0:
                self._xr_capture_activations += 1
                return
            previous_source = self.config.phone.capture_source
            video_was_running = bool(
                self.video is not None
                and getattr(self.video, "running", True)
            )
            started_video = False
            changed_source = False
            if self.config.phone.video_enabled:
                changed_source = previous_source != "openxr"
                if changed_source:
                    self.config.phone.capture_source = "openxr"
                try:
                    if video_was_running and changed_source:
                        self.stop_video()
                        self.start_video()
                    elif not video_was_running:
                        self.start_video()
                        started_video = True
                except Exception:
                    if changed_source:
                        self.config.phone.capture_source = previous_source
                    if video_was_running and self.video is None:
                        try:
                            self.start_video()
                        except Exception:
                            LOGGER.debug(
                                "could not restore phone video after capture activation failed",
                                exc_info=True,
                            )
                    raise
            self._xr_capture_activations = 1
            self._xr_capture_previous_source = previous_source
            self._xr_capture_video_was_running = video_was_running
            self._xr_capture_started_video = started_video
            if changed_source:
                self.state.add_note(
                    "phone video capture switched to OpenXR for the XR application"
                )

    def _release_openxr_capture(self, *, restore_video: bool = True) -> None:
        """Release one temporary OpenXR capture activation."""
        with self._lock:
            if self._xr_capture_activations <= 0:
                return
            self._xr_capture_activations -= 1
            if self._xr_capture_activations > 0:
                return
            previous_source = self._xr_capture_previous_source
            video_was_running = self._xr_capture_video_was_running
            started_video = self._xr_capture_started_video
            self._xr_capture_previous_source = None
            self._xr_capture_video_was_running = False
            self._xr_capture_started_video = False
            if previous_source is None:
                return
            if (
                self.config.phone.capture_source == "openxr"
                and previous_source != "openxr"
            ):
                self.config.phone.capture_source = previous_source
            if not restore_video or not self.config.phone.video_enabled:
                return
            video_running = bool(
                self.video is not None
                and getattr(self.video, "running", True)
            )
            try:
                if started_video and not video_was_running:
                    if video_running:
                        self.stop_video()
                elif video_was_running:
                    if video_running:
                        self.stop_video()
                    self.start_video()
            except Exception as exc:
                LOGGER.warning("could not restore phone video capture: %s", exc)
                self.state.add_note(f"phone video restore failed: {exc}")

    def _watch_xr_process(self, process) -> None:
        try:
            process.wait()
        except Exception:
            pass
        finally:
            self._release_openxr_capture()

    def xr_environment(self, env: Optional[dict] = None) -> dict[str, str]:
        """Environment for any OpenXR application launched by this runtime."""
        from . import xr_apps

        base_env = dict(os.environ)
        if env is not None:
            base_env.update(env)
        try:
            service = getattr(self.openxr, "service", None)
            getter = getattr(service, "client_runtime_directory", None)
            if callable(getter):
                base_env["XDG_RUNTIME_DIR"] = str(getter())
        except Exception:
            LOGGER.debug("could not resolve Monado runtime directory", exc_info=True)
        return xr_apps.build_openxr_environment(
            self.config,
            base_env=base_env,
            state_path=self.base_dir / "integration.json",
        )

    def launch_xr_application(
        self,
        target,
        *,
        wait: bool = False,
        detach: bool = False,
        log_path: Optional[Path | str] = None,
    ):
        """Launch any OpenXR application using the active runtime setup.

        ``target`` may be a discovered :class:`~openvrcardboard.xr_apps.XRApplication`,
        an application ID/name, or a freeform command line. Returns the child
        process, or its exit code when ``wait`` is true.
        """
        from . import xr_apps

        if not self.config.openxr.enabled:
            raise xr_apps.XRLaunchError(
                "OpenXR is disabled in Settings → OpenXR; enable it before "
                "launching OpenXR applications"
            )
        if not self.running:
            problems = self.start(start_tracking=True)
            service_error = ""
            try:
                service_error = str(self.openxr.service.stats().last_error or "")
            except Exception:
                service_error = ""
            if service_error:
                raise xr_apps.XRLaunchError(
                    f"OpenXR runtime service failed to start: {service_error}"
                )
            for problem in problems:
                if "OpenXR" in problem or "tracking" in problem:
                    raise xr_apps.XRLaunchError(problem)
        env = self.xr_environment()
        self._activate_openxr_capture()
        try:
            if wait:
                try:
                    return xr_apps.launch_xr_application(
                        target,
                        env=env,
                        wait=True,
                        log_path=log_path,
                    )
                finally:
                    self._release_openxr_capture()
            process = xr_apps.launch_xr_application(
                target,
                env=env,
                wait=False,
                log_path=log_path,
                detach=detach,
            )
        except BaseException:
            self._release_openxr_capture()
            raise
        with self._lock:
            self._xr_processes = [
                item for item in self._xr_processes if item.poll() is None
            ]
            self._xr_processes.append(process)
        if hasattr(process, "wait"):
            watcher = threading.Thread(
                target=self._watch_xr_process,
                args=(process,),
                name="openvrcardboard-xr-capture",
                daemon=True,
            )
            watcher.start()
        else:
            self._release_openxr_capture()
        return process

    def xr_process_status(self) -> list[dict]:
        """Snapshot of OpenXR applications launched by this runtime."""
        with self._lock:
            self._xr_processes = [
                item for item in self._xr_processes if item.poll() is None
            ]
            processes = list(self._xr_processes)
        return [
            {"pid": int(item.pid), "running": item.poll() is None}
            for item in processes
        ]

    def diagnostics(self) -> dict:
        """JSON-safe snapshot used by ``--status-json`` and the E2E harness."""
        now = time.monotonic()
        status, tracking = self.status_snapshot()
        snapshot = self.state.snapshot(now)
        frame = self.fusion.last_frame

        def pose_dict(pose) -> Optional[dict]:
            if pose is None:
                return None
            return {
                "position": [round(float(value), 5) for value in pose.position],
                "rotation": [round(float(value), 5) for value in pose.rotation],
                "valid": bool(pose.valid),
                "orientation_only": bool(pose.orientation_only),
                "source": pose.source,
                "age_s": round(max(0.0, now - pose.timestamp), 3),
            }

        markers = {}
        for marker_id, pose in snapshot.markers.items():
            markers[str(marker_id)] = pose_dict(pose)
        body = {
            name: pose_dict(pose) for name, pose in snapshot.body.items()
        }
        inputs = {}
        for device_id, item in snapshot.gamepads.items():
            inputs[str(device_id)] = dataclasses.asdict(item)
        composed = None
        if frame is not None:
            composed = {
                "hmd": pose_dict(frame.hmd),
                "left": pose_dict(frame.left_controller),
                "right": pose_dict(frame.right_controller),
                "trackers": {
                    str(device_id): pose_dict(pose)
                    for device_id, pose in frame.trackers.items()
                },
                "inputs": {
                    str(device_id): dataclasses.asdict(item)
                    for device_id, item in frame.inputs.items()
                },
                "sources": dict(frame.sources),
            }
        capture_events = self.openxr.capture.events()
        try:
            integration_payload = self.integration_state().to_dict()
        except Exception as exc:  # pragma: no cover - defensive
            integration_payload = {"error": str(exc)}
        # Diagnostics can be requested right after a state change; a setup
        # report cached for the UI preview may describe the previous snapshot.
        self.invalidate_setup()
        setup_payload = self.setup_report(
            status=status, tracking=tracking
        ).to_dict()
        return _json_safe(
            {
                "time": time.time(),
                "monotonic": now,
                "status": dataclasses.asdict(status),
                "tracking": tracking,
                "openxr": status.openxr,
                "capture_events": capture_events[-40:],
                "markers": markers,
                "marker_details": self.state.marker_details(),
                "body": body,
                "gamepad_inputs": inputs,
                "composed": composed,
                "integration": integration_payload,
                "xr_applications": self.xr_process_status(),
                "setup": setup_payload,
            }
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _on_haptic(self, event) -> None:
        try:
            self.gamepads.rumble(
                event.device_id, event.amplitude, event.frequency, event.duration
            )
        except Exception:
            LOGGER.debug("could not route haptic event", exc_info=True)

    def _on_openxr_haptic(self, hand: str, amplitude: float, duration: float) -> None:
        device_id = DeviceId.LEFT if hand == "left" else DeviceId.RIGHT
        try:
            self.gamepads.rumble(device_id, amplitude, 0.0, duration)
        except Exception:
            LOGGER.debug("could not route OpenXR haptic", exc_info=True)

    def _on_phone_sample(self, sample: PhoneSample) -> None:
        self.state.set_phone(sample)


def create_runtime(path: Optional[str] = None) -> Runtime:
    config, warnings = load_config(path)
    runtime = Runtime._construct(config, Path(path) if path else None)
    for warning in warnings:
        runtime.state.add_note(warning)
    return runtime
