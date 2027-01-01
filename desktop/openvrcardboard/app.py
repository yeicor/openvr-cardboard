"""CLI entry point for the OpenVR Cardboard desktop app."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from . import __version__

if TYPE_CHECKING:
    from .config import AppConfig
    from .runtime import Runtime

LOGGER = logging.getLogger(__name__)

_LAZY_CONFIG_NAMES = {
    "AppConfig",
    "config_dir_for",
    "load_config",
    "save_config",
    "validate_config",
}


def __getattr__(name: str):
    """Keep historical module attributes available without eager imports."""
    if name == "Runtime":
        from .runtime import Runtime

        return Runtime
    if name in _LAZY_CONFIG_NAMES:
        from . import config as config_module

        return getattr(config_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openvrcardboard",
        description=(
            "Webcam headset/hand tracking, gamepad VR controllers and phone "
            "video streaming for SteamVR (Linux and Windows)."
        ),
    )
    parser.add_argument("--config", metavar="PATH", help="configuration file to use")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without the Qt user interface",
    )
    parser.add_argument(
        "--no-start",
        action="store_true",
        help="start with tracking stopped (driver/phone links still run)",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="start phone video streaming immediately",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="do not start phone video streaming",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=5.0,
        metavar="SECONDS",
        help="headless status print interval (0 disables)",
    )
    parser.add_argument(
        "--status-json",
        metavar="PATH",
        help="write periodic JSON diagnostics (used by the end-to-end test)",
    )
    parser.add_argument(
        "--status-json-interval",
        type=float,
        default=0.5,
        metavar="SECONDS",
        help="JSON diagnostics write interval",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the effective configuration and exit",
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="write the effective configuration and exit",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="import optional dependencies and exit (diagnose a portable build)",
    )
    parser.add_argument(
        "--print-vulkan-icd",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--print-openxr-vulkan-icd",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--list-xr-apps",
        action="store_true",
        help="list discovered XR applications that can be launched",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON for --list-xr-apps",
    )
    parser.add_argument(
        "--launch-xr",
        metavar="APP",
        nargs=argparse.REMAINDER,
        help=(
            "launch any OpenXR application by installed app ID/name or a "
            "freeform command; runtime, shim and Vulkan environment are set up "
            "automatically"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("debug", "info", "warning", "error"),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def apply_overrides(config: AppConfig, args: argparse.Namespace) -> list[str]:
    from .config import validate_config

    if args.video:
        config.phone.video_enabled = True
    if args.no_video:
        config.phone.video_enabled = False
        config.phone.stream_on_launch = False
    if args.video and not args.no_video:
        config.phone.stream_on_launch = True
    if args.no_start:
        config.ui.start_tracking_on_launch = False
    return validate_config(config)


def run_self_test() -> int:
    """Import and exercise the optional stacks, then report versions."""
    checks: dict[str, str] = {}
    failures: list[str] = []

    def check(name: str, action) -> None:
        try:
            checks[name] = str(action())
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")

    def opencv() -> str:
        import cv2

        if not hasattr(cv2, "aruco"):
            raise RuntimeError("cv2.aruco (opencv-contrib) is missing")
        return cv2.__version__

    def mediapipe() -> str:
        import mediapipe

        try:
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError("the MediaPipe Tasks API is missing") from exc
        if not hasattr(vision, "HandLandmarker") or not hasattr(
            vision, "PoseLandmarker"
        ):
            raise RuntimeError("the hand/pose landmarkers are missing")
        return mediapipe.__version__

    def pygame_version() -> str:
        import pygame

        return pygame.version.ver

    def mss_version() -> str:
        import mss

        return str(getattr(mss, "__version__", "available"))

    def video_codec() -> str:
        from .config import PhoneConfig
        from .encoder import choose_stream_codec
        from .gpu import detect_gpu

        caps = detect_gpu()
        codec, reason = choose_stream_codec(PhoneConfig())
        suffix = f"ffmpeg={caps.ffmpeg}" if caps.ffmpeg else "no ffmpeg"
        return f"{codec} ({reason}; {suffix})"

    def cuda_pipeline() -> str:
        from .gpu import cuda_extension_status, detect_gpu

        available, reason = cuda_extension_status()
        if not available:
            return f"unavailable ({reason})"
        caps = detect_gpu()
        return f"{caps.name or 'NVIDIA GPU'} (NVDEC + fused preprocessing)"

    def qt_version() -> str:
        from PySide6 import QtCore
        from PySide6.QtWidgets import QApplication

        application = QApplication.instance()
        created = application is None
        if application is None:
            old_platform = os.environ.get("QT_QPA_PLATFORM")
            if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
                os.environ["QT_QPA_PLATFORM"] = "offscreen"
            application = QApplication([])
        else:
            old_platform = None
        try:
            return str(QtCore.qVersion())
        finally:
            if created and application is not None:
                application.quit()
                if old_platform is None:
                    os.environ.pop("QT_QPA_PLATFORM", None)
                else:
                    os.environ["QT_QPA_PLATFORM"] = old_platform

    check("opencv", opencv)
    check("mediapipe", mediapipe)
    check("pygame", pygame_version)
    check("mss", mss_version)
    check("video", video_codec)
    check("cuda", cuda_pipeline)
    check("qt", qt_version)
    import json

    print(json.dumps({"version": __version__, "checks": checks, "failures": failures}, indent=2))
    return 0 if not failures else 1


def print_config(config: AppConfig, path: Optional[Path]) -> None:
    import dataclasses
    import json

    payload = dataclasses.asdict(config)
    print(json.dumps(payload, indent=2))
    if path is not None:
        print(f"# config path: {path}", file=sys.stderr)


def _install_signal_handlers(stop_event) -> None:
    def handler(signum, frame):
        LOGGER.info("received signal %s; shutting down", signum)
        stop_event.set()

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
    if os.name == "nt":
        sigbreak = getattr(signal, "SIGBREAK", None)
        if sigbreak is not None:
            try:
                signal.signal(sigbreak, handler)
            except (ValueError, OSError):
                pass


class StatusJsonWriter:
    """Periodically writes ``Runtime.diagnostics()`` for tests and tooling."""

    def __init__(self, runtime: Runtime, path: Path, interval: float = 0.5):
        self.runtime = runtime
        self.path = Path(path).expanduser()
        self.interval = max(0.1, float(interval))
        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._error = ""

    def start(self) -> None:
        with self._lifecycle_lock:
            old = self._thread
            if old is not None and old.is_alive():
                return
            self._thread = None
            self._stop.clear()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            thread = threading.Thread(
                target=self._loop, name="openvrcardboard-status-json", daemon=True
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                self._stop.set()
                raise

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
                if not thread.is_alive():
                    self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._write()

    def _write(self) -> None:
        try:
            import json

            from .fsutil import atomic_write_text

            payload = self.runtime.diagnostics()
            atomic_write_text(
                self.path, json.dumps(payload, separators=(",", ":")) + "\n"
            )
            self._error = ""
        except Exception as exc:  # never take the app down for diagnostics
            self._error = f"{type(exc).__name__}: {exc}"
            LOGGER.debug("status JSON write failed: %s", exc)


def run_headless(runtime: Runtime, status_interval: float = 5.0) -> int:
    import threading

    stop_event = threading.Event()
    _install_signal_handlers(stop_event)
    try:
        problems = runtime.start()
        for problem in problems:
            print(f"warning: {problem}", file=sys.stderr)
        print(
            "OpenVR Cardboard running headless. Press Ctrl+C to stop.\n"
            f"driver UDP {runtime.config.driver.udp_host}:{runtime.config.driver.udp_port}, "
            f"phone IMU {runtime.config.phone.imu_port}, "
            f"video {'on' if runtime.video else 'off'}"
        )
        last_print = 0.0
        while not stop_event.wait(0.25):
            if status_interval <= 0:
                continue
            now = time.monotonic()
            if now - last_print >= status_interval:
                last_print = now
                status = runtime.status()
                print(
                    f"camera {status.camera_fps:5.1f} fps "
                    f"{status.camera_resolution[0]}x{status.camera_resolution[1]} | "
                    f"markers {status.marker_count} | "
                    f"hands {'yes' if status.hands_visible else 'no'} | "
                    f"body {'yes' if status.body_visible else 'no'} | "
                    f"phone {status.phone_address or '-'} {status.phone_rate_hz:4.1f} Hz | "
                    f"driver {'connected' if status.driver_connected else 'waiting'} "
                    f"({status.driver_packets} packets) | "
                    f"video {status.video_clients} clients, {status.video_fps:4.1f} fps"
                )
                if status.last_error:
                    print(f"  last error: {status.last_error}")
    finally:
        runtime.stop()
    return 0


def run_gui(runtime: Runtime, start_tracking: bool) -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        runtime.stop()
        print(
            "PySide6 is not installed. Install the desktop extra with\n"
            "  pip install -e '.[ui]'\n"
            "or run with --headless.",
            file=sys.stderr,
        )
        return 2

    from .ui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("OpenVR Cardboard")
    app.setApplicationVersion(__version__)
    try:
        window = MainWindow(runtime, start_tracking=start_tracking)
        window.show()
        return int(app.exec())
    finally:
        runtime.stop()


def run_list_xr_apps(as_json: bool = False) -> int:
    from . import xr_apps

    apps = xr_apps.discover_xr_applications()
    if as_json:
        import json

        print(
            json.dumps(
                {"applications": [item.to_dict() for item in apps]}, indent=2
            )
        )
    elif apps:
        print(xr_apps.format_application_list(apps))
    else:
        print(
            "No XR applications found. Entries with X-XR-Plugin=true in "
            "~/.local/share/applications or /usr/share/applications appear here.",
            file=sys.stderr,
        )
    return 0


def _resolve_cli_xr_command(tokens: list[str]) -> tuple[str, ...]:
    from . import xr_apps

    values = list(tokens)
    if values and values[0] == "--":
        values = values[1:]
    if not values:
        raise xr_apps.XRLaunchError(
            "usage: openvrcardboard --launch-xr APP [arguments...]"
        )
    if len(values) == 1 and any(char.isspace() for char in values[0]):
        # A quoted freeform command (``--launch-xr "app --flag"``) arrives as
        # one token; resolve/split it like any other command line.
        command, app = xr_apps.resolve_launch_target(values[0])
        if app is not None:
            base = app.command
            if command[: len(base)] == base:
                return _merge_plugin_args(app, command[len(base) :])
        return command
    first = values[0]
    app = None if "/" in first else xr_apps.find_xr_application(first)
    if app is None:
        return tuple(values)
    if len(values) == 1:
        return tuple(app.command)
    return _merge_plugin_args(app, values[1:])


def _merge_plugin_args(
    app, extra: list[str] | tuple[str, ...]
) -> tuple[str, ...]:
    merged = list(app.command)
    for argument in extra:
        # Avoid duplicating flags already supplied by the desktop entry's
        # plugin command (for example the ``--openxr`` launch mode). Only
        # flags participate in deduplication: positional arguments and option
        # values that happen to match plugin tokens remain meaningful extras.
        if (
            argument.startswith("-")
            and argument in app.command[1:]
            and argument in merged
        ):
            continue
        merged.append(argument)
    return tuple(merged)


def _begin_xr_capture_request(
    config: AppConfig, config_path: Optional[Path]
) -> Optional[Path]:
    if not getattr(config.phone, "video_enabled", True):
        return None
    from .config import config_dir_for

    directory = config_dir_for(config_path) / "xr-capture-requests"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{os.getpid()}-{os.urandom(4).hex()}.req"
        path.write_text(str(os.getpid()), encoding="utf-8")
        return path
    except OSError:
        LOGGER.debug("could not create OpenXR capture request", exc_info=True)
        return None


def _end_xr_capture_request(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass
    try:
        path.parent.rmdir()
    except OSError:
        pass


def run_xr_launch(
    tokens: list[str], config: AppConfig, config_path: Optional[Path]
) -> int:
    from . import openxr as openxr_module
    from . import xr_apps
    from .config import config_dir_for

    command = _resolve_cli_xr_command(tokens)
    if not config.openxr.enabled:
        print(
            "OpenXR is disabled in Settings → OpenXR; enable it before "
            "launching XR applications.",
            file=sys.stderr,
        )
        return 2
    remote_open = openxr_module._port_is_open(
        config.openxr.remote_host, config.openxr.remote_port
    )
    capture_open = openxr_module._port_is_open(
        config.openxr.capture_host, config.openxr.capture_port
    )
    if remote_open and capture_open:
        try:
            state_path = (
                config_dir_for(config_path) / "integration.json"
                if config_path is not None
                else None
            )
            env = xr_apps.build_openxr_environment(
                config, state_path=state_path
            )
            request = _begin_xr_capture_request(config, config_path)
            try:
                result = xr_apps.launch_xr_application(
                    command, env=env, state_path=state_path, wait=True
                )
            finally:
                _end_xr_capture_request(request)
            return result if isinstance(result, int) else 0
        except xr_apps.XRLaunchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    from .runtime import Runtime

    runtime = Runtime(config, config_path)
    for warning in runtime.warnings:
        LOGGER.info("%s", warning)
    try:
        problems = runtime.start(start_tracking=True)
        for problem in problems:
            print(f"warning: {problem}", file=sys.stderr)
        service = runtime.openxr.service.stats()
        if service.last_error:
            raise xr_apps.XRLaunchError(
                f"OpenXR runtime service failed to start: {service.last_error}"
            )
        for problem in problems:
            if "OpenXR" in problem or "tracking" in problem:
                raise xr_apps.XRLaunchError(problem)
        process = runtime.launch_xr_application(command)
        if isinstance(process, int):
            return process
        return int(process.wait())
    except xr_apps.XRLaunchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        runtime.stop()


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    if args.print_vulkan_icd:
        from .openxr_stack import choose_vulkan_icd

        icd = choose_vulkan_icd()
        if icd is not None:
            print(icd)
        return 0

    if args.print_openxr_vulkan_icd:
        import os as _os

        from .openxr_stack import apply_openxr_vulkan_environment

        probe_env: dict[str, str] = {}
        if _os.environ.get("VK_DRIVER_FILES"):
            probe_env["VK_DRIVER_FILES"] = _os.environ["VK_DRIVER_FILES"]
        selected = apply_openxr_vulkan_environment(probe_env)
        if selected:
            print(selected)
        return 0

    if args.list_xr_apps:
        return run_list_xr_apps(args.json)

    if args.self_test:
        return run_self_test()

    from .config import load_config, save_config

    config_path = Path(args.config).expanduser() if args.config else None
    config, warnings = load_config(config_path)
    warnings.extend(apply_overrides(config, args))
    for warning in warnings:
        LOGGER.warning("%s", warning)

    if args.launch_xr is not None:
        return run_xr_launch(args.launch_xr, config, config_path)

    if args.print_config or args.save_config:
        if args.save_config:
            target = save_config(config, config_path)
            print(target)
        if args.print_config:
            print_config(config, config_path or None)
        return 0

    from .runtime import Runtime

    runtime = Runtime(config, config_path)
    for warning in runtime.warnings:
        LOGGER.info("%s", warning)

    writer = None
    if args.status_json:
        writer = StatusJsonWriter(
            runtime, Path(args.status_json), args.status_json_interval
        )
        writer.start()
    try:
        if args.headless:
            return run_headless(runtime, args.status_interval)
        return run_gui(runtime, config.ui.start_tracking_on_launch)
    finally:
        if writer is not None:
            writer.stop()


if __name__ == "__main__":
    raise SystemExit(main())
