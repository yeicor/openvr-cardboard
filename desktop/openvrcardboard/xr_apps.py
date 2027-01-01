"""Generic OpenXR application discovery and launcher.

The desktop app does not special-case any particular XR application. It finds
applications that declare themselves as OpenXR/XR plugins in standard XDG
desktop entries (``X-XR-Plugin=true``, ``X-XR-Plugin-Exec=...``) and can also
launch an explicit command line. Every launch receives the same environment:

* ``XR_RUNTIME_JSON`` pointing at the installed OpenXR runtime manifest;
* ``LD_PRELOAD`` with the capture shim so any OpenXR app's swapchains, actions
  and haptics reach the desktop app;
* the matching Vulkan ICD (and PRIME offload on hybrid NVIDIA systems);
* the capture server host/port/size settings and Monado remote configuration.

No application-specific branches live here; every OpenXR application,
including the bundled example, goes through exactly the same path.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from . import integration, openxr_stack
from .config import AppConfig
from .monado_ipc import discover_monado_runtime_directory, monado_socket_fits

_FIELD_CODE_RE = re.compile(r"%[fFuUdDnNickvm]")
_CONTINUATION_RE = re.compile(rb"(?<!\\)\\(?:\r\n|\r|\n)")
# Cheap prefilter for desktop entries that might declare an XR application.
# The full parser still makes every decision; this only skips parsing the
# hundreds of unrelated entries installed on a typical desktop.
_XR_CANDIDATE_RE = re.compile(
    rb"(?m)^[ \t]*(?:x-xr-plugin(?:-exec)?|x-openxr|x-xr-application)[ \t]*="
    rb"|^[ \t]*categories[ \t]*=[^\r\n]*(?:[=;])[ \t]*(?:xr|openxr|vr|x-xr)"
    rb"[ \t]*(?:;|\r?$)"
)
_SKIPPED_FIELD_CODES = {
    "%f",
    "%F",
    "%u",
    "%U",
    "%d",
    "%D",
    "%n",
    "%N",
    "%i",
    "%c",
    "%k",
    "%v",
    "%m",
}


class XRLaunchError(RuntimeError):
    """Raised when an XR application cannot be discovered or launched."""


@dataclass(frozen=True, slots=True)
class XRApplication:
    """One launchable XR application."""

    id: str
    name: str
    command: tuple[str, ...]
    source: str = "desktop"
    desktop_file: str = ""
    icon: str = ""
    comment: str = ""
    terminal: bool = False

    @property
    def executable(self) -> str:
        return self.command[0] if self.command else ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "command": list(self.command),
            "source": self.source,
            "desktop_file": self.desktop_file,
            "icon": self.icon,
            "comment": self.comment,
            "terminal": self.terminal,
        }


def parse_exec_command(value: str) -> tuple[str, ...]:
    """Parse a freedesktop ``Exec`` value into an argv tuple."""
    text = (value or "").strip()
    if not text:
        return ()
    # Protect escaped percent signs while stripping field codes.
    sentinel = "\x00OVRC_PERCENT\x00"
    text = text.replace("%%", sentinel)
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        tokens = text.split()
    command: list[str] = []
    for token in tokens:
        if token in _SKIPPED_FIELD_CODES:
            continue
        restored = _FIELD_CODE_RE.sub("", token).replace(sentinel, "%")
        if restored:
            command.append(restored)
    return tuple(command)


def _parse_desktop_file(path: Path) -> dict[str, str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    return _parse_desktop_text(text)


def _parse_desktop_text(text: str) -> dict[str, str]:
    lines = text.splitlines()
    section = ""
    values: dict[str, str] = {}
    pending = ""
    for raw in lines:
        line = pending + raw
        if line.endswith("\\") and not line.endswith("\\\\"):
            pending = line[:-1]
            continue
        pending = ""
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1]
            continue
        if section != "Desktop Entry" or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if "[" in key:
            # Localized key such as Name[en]; the unlocalized Name is used.
            continue
        values[key] = value.strip()
    return values


def _truthy(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _is_xr_entry(values: Mapping[str, str]) -> bool:
    if _truthy(values.get("X-XR-Plugin")):
        return True
    if str(values.get("X-XR-Plugin-Exec") or "").strip():
        return True
    if _truthy(values.get("X-OpenXR")) or _truthy(values.get("X-XR-Application")):
        return True
    categories = {
        item.strip().lower()
        for item in str(values.get("Categories") or "").split(";")
        if item.strip()
    }
    return bool(categories & {"xr", "openxr", "vr", "x-xr"})


def _application_dirs() -> list[Path]:
    directories: list[Path] = []
    home = os.environ.get("XDG_DATA_HOME")
    if home:
        directories.append(Path(home).expanduser())
    else:
        directories.append(Path.home() / ".local" / "share")
    data_dirs = os.environ.get("XDG_DATA_DIRS")
    if not data_dirs:
        data_dirs = "/usr/local/share:/usr/share"
    for entry in data_dirs.split(":"):
        if not entry:
            continue
        path = Path(entry).expanduser()
        if path not in directories:
            directories.append(path)
    return directories


def _entry_to_application(
    path: Path,
    desktop_id: str,
    values: Optional[Mapping[str, str]] = None,
) -> Optional[XRApplication]:
    if values is None:
        values = _parse_desktop_file(path)
    if not values or values.get("Type", "Application") != "Application":
        return None
    if _truthy(values.get("Hidden")):
        return None
    xr_entry = _is_xr_entry(values)
    if _truthy(values.get("NoDisplay")) and not xr_entry:
        return None
    if not xr_entry:
        return None
    try_exec = str(values.get("TryExec") or "").strip()
    if try_exec and shutil.which(try_exec) is None:
        candidate = Path(try_exec)
        if not candidate.is_file():
            return None
    plugin_exec = str(values.get("X-XR-Plugin-Exec") or "").strip()
    command = parse_exec_command(plugin_exec or values.get("Exec", ""))
    if not command:
        return None
    name = str(values.get("Name") or desktop_id).strip() or desktop_id
    return XRApplication(
        id=desktop_id,
        name=name,
        command=command,
        source="desktop",
        desktop_file=str(path),
        icon=str(values.get("Icon") or ""),
        comment=str(values.get("Comment") or ""),
        terminal=_truthy(values.get("Terminal")),
    )


def discover_xr_applications(
    application_dirs: Optional[Sequence[Path]] = None,
) -> list[XRApplication]:
    """Return launchable XR applications from installed desktop entries.

    Higher-priority XDG data directories override entries with the same
    desktop-file ID. The result is sorted by display name.
    """
    roots = (
        [Path(item).expanduser() for item in application_dirs]
        if application_dirs is not None
        else _application_dirs()
    )
    seen: set[str] = set()
    apps: list[XRApplication] = []
    for root in roots:
        applications = root / "applications"
        if not applications.is_dir():
            continue
        entries: list[tuple[tuple[str, ...], str, str, str]] = []
        try:
            for directory, _dirnames, filenames in os.walk(applications):
                relative_dir = os.path.relpath(directory, applications)
                for filename in filenames:
                    if not filename.endswith(".desktop"):
                        continue
                    relative = (
                        filename
                        if relative_dir == "."
                        else os.path.join(relative_dir, filename)
                    )
                    # Preserve Path.rglob ordering (including case-folded
                    # comparison on Windows) without constructing Path objects
                    # for every unrelated desktop entry.
                    key = tuple(
                        os.path.normcase(part) for part in relative.split(os.sep)
                    )
                    entries.append((key, directory, filename, relative))
        except OSError:
            continue
        entries.sort(key=lambda item: item[0])
        for _key, directory, filename, relative in entries:
            desktop_id = relative.replace(os.sep, "/").replace("/", "-")
            if desktop_id in seen:
                continue
            seen.add(desktop_id)
            path_text = os.path.join(directory, filename)
            try:
                with open(path_text, "rb") as handle:
                    raw = handle.read()
            except OSError:
                continue
            prefilter = raw
            if b"\\\n" in prefilter or b"\\\r" in prefilter:
                prefilter = _CONTINUATION_RE.sub(b"", prefilter)
            lowered = prefilter.lower()
            if b"xr" not in lowered and b"vr" not in lowered:
                continue
            if not _XR_CANDIDATE_RE.search(lowered):
                continue
            app = _entry_to_application(
                Path(path_text),
                desktop_id,
                _parse_desktop_text(raw.decode("utf-8", errors="replace")),
            )
            if app is not None:
                apps.append(app)
    apps.sort(key=lambda item: (item.name.casefold(), item.id.casefold()))
    return apps


def find_xr_application(
    identifier: str,
    applications: Optional[Sequence[XRApplication]] = None,
) -> Optional[XRApplication]:
    """Find a discovered application by ID, desktop basename, name or binary."""
    text = str(identifier or "").strip()
    if not text:
        return None
    apps = list(applications) if applications is not None else discover_xr_applications()
    lowered = text.casefold()
    basename = Path(text).name
    for app in apps:
        if lowered in {
            app.id.casefold(),
            Path(app.id).stem.casefold(),
            app.name.casefold(),
        }:
            return app
        if app.desktop_file and lowered == Path(app.desktop_file).name.casefold():
            return app
        if basename and app.executable and basename == Path(app.executable).name:
            return app
    return None


def _folded_prefix_end(text: str, folded_prefix: str) -> int:
    """Return the original text index after ``folded_prefix`` or 0."""
    if not folded_prefix:
        return 0
    folded = ""
    for index, character in enumerate(text):
        folded += character.casefold()
        if folded == folded_prefix:
            return index + 1
        if not folded_prefix.startswith(folded):
            return 0
    return 0


def resolve_launch_target(
    target: XRApplication | str | Sequence[str],
    applications: Optional[Sequence[XRApplication]] = None,
) -> tuple[tuple[str, ...], Optional[XRApplication]]:
    """Resolve an app ID, desktop name or freeform command into argv."""
    if isinstance(target, XRApplication):
        if not target.command:
            raise XRLaunchError(f"XR application {target.id!r} has no command")
        return tuple(target.command), target
    if isinstance(target, (list, tuple)):
        command = tuple(str(item) for item in target if str(item))
        if not command:
            raise XRLaunchError("empty launch command")
        return command, None
    text = str(target or "").strip()
    if not text:
        raise XRLaunchError("empty launch target")
    apps = (
        list(applications)
        if applications is not None
        else discover_xr_applications()
    )
    # Try the whole string first so multi-word display names resolve before
    # the text is split into shell-like tokens.
    if "/" not in text:
        whole_app = find_xr_application(text, apps)
        if whole_app is not None:
            return tuple(whole_app.command), whole_app
        # A multi-word display name may be followed by extra arguments.
        for candidate in apps:
            prefix = candidate.name.casefold() + " "
            if not prefix.strip():
                continue
            end = _folded_prefix_end(text, prefix)
            if end:
                remainder = text[end:].strip()
                try:
                    extra = shlex.split(remainder, posix=True)
                except ValueError as exc:
                    raise XRLaunchError(f"invalid launch command: {exc}") from exc
                return tuple(candidate.command) + tuple(extra), candidate
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError as exc:
        raise XRLaunchError(f"invalid launch command: {exc}") from exc
    if not tokens:
        raise XRLaunchError("empty launch command")
    app = find_xr_application(tokens[0], apps) if "/" not in tokens[0] else None
    if app is not None:
        if len(tokens) == 1:
            return tuple(app.command), app
        if tokens[0] == app.command[0]:
            return tuple(tokens), app
        return tuple(app.command) + tuple(tokens[1:]), app
    return tuple(tokens), None


def _choose_runtime_prefix(
    prefix: Optional[Path] = None,
    state_path: Optional[Path] = None,
) -> Optional[Path]:
    if prefix is not None:
        candidate = Path(prefix).expanduser()
        return candidate if candidate.is_dir() else None
    try:
        installed = integration.openxr_installed_runtime(state_path)
    except Exception:
        installed = None
    if installed is not None:
        return installed
    try:
        _driver, bundled = integration.bundled_paths()
    except Exception:
        bundled = None
    if bundled is not None:
        candidate = Path(bundled).expanduser()
        if candidate.is_dir():
            return candidate
    if state_path is not None:
        candidate = Path(state_path).expanduser().parent / "openxr" / "runtime"
        if candidate.is_dir():
            return candidate
    return None


def find_runtime_manifest(
    prefix: Optional[Path] = None,
    state_path: Optional[Path] = None,
) -> Optional[Path]:
    """Locate the OpenXR runtime manifest that clients should use."""
    if prefix is not None:
        manifest = (
            Path(prefix).expanduser()
            / "share"
            / "openxr"
            / "1"
            / "openxr_monado.json"
        )
        return manifest if manifest.is_file() else None
    state_file = (
        Path(state_path).expanduser()
        if state_path is not None
        else integration.default_state_path()
    )
    try:
        state = integration.status(state_file)
    except Exception:
        state = integration.InstallState()
    for value in (state.openxr_manifest,):
        if value:
            manifest = Path(value).expanduser()
            if manifest.is_file():
                return manifest
    if state.openxr_active_runtime:
        active = Path(state.openxr_active_runtime).expanduser()
        if active.is_file() and integration._is_our_runtime_manifest(active):
            return active
    runtime_prefix = _choose_runtime_prefix(None, state_file)
    if runtime_prefix is not None:
        manifest = (
            runtime_prefix / "share" / "openxr" / "1" / "openxr_monado.json"
        )
        if manifest.is_file():
            return manifest
    return None


def find_capture_shim(
    prefix: Optional[Path] = None,
    state_path: Optional[Path] = None,
) -> Optional[Path]:
    runtime_prefix = _choose_runtime_prefix(prefix, state_path)
    if runtime_prefix is None:
        return None
    shim = runtime_prefix / "lib" / "libovrc_xr_capture.so"
    return shim if shim.is_file() else None


def _prepend_preload(existing: str, library: str) -> str:
    entries = [
        item
        for item in re.split(r"[:\s]+", str(existing or "").strip())
        if item
    ]
    if library in entries:
        return existing
    return f"{library}:{existing}" if existing else library


def _manifest_uses_capture_shim(manifest: Path, shim: Path) -> bool:
    """Check whether a runtime manifest already loads the capture shim."""
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        runtime = payload.get("runtime", {})
        library = str(runtime.get("library_path") or "")
    except (OSError, ValueError, AttributeError, TypeError):
        return False
    if not library:
        return False
    candidate = Path(library).expanduser()
    if not candidate.is_absolute():
        candidate = manifest.parent / candidate
    try:
        return candidate.resolve() == shim.resolve()
    except OSError:
        return False


def build_openxr_environment(
    config: Optional[AppConfig] = None,
    *,
    base_env: Optional[Mapping[str, str]] = None,
    prefix: Optional[Path] = None,
    state_path: Optional[Path] = None,
    require_runtime: bool = True,
) -> dict[str, str]:
    """Build the environment for any OpenXR client application."""
    env = dict(base_env if base_env is not None else os.environ)
    if not env.get("XR_RUNTIME_JSON"):
        manifest = find_runtime_manifest(prefix=prefix, state_path=state_path)
        if manifest is None:
            if require_runtime:
                raise XRLaunchError(
                    "OpenXR runtime is not installed or registered; open the "
                    "integration dialog and register the bundled OpenXR runtime"
                )
        else:
            env["XR_RUNTIME_JSON"] = str(manifest)
    shim = find_capture_shim(prefix=prefix, state_path=state_path)
    if shim is None:
        if require_runtime:
            raise XRLaunchError(
                "the OpenXR capture shim is missing; reinstall or repair the "
                "bundled OpenXR runtime"
            )
    elif not _manifest_uses_capture_shim(
        Path(env.get("XR_RUNTIME_JSON", "")).expanduser(), shim
    ):
        env["LD_PRELOAD"] = _prepend_preload(
            env.get("LD_PRELOAD", ""), str(shim)
        )
    openxr = getattr(config, "openxr", None) if config is not None else None
    capture_host = str(getattr(openxr, "capture_host", "127.0.0.1") or "127.0.0.1")
    capture_port = int(getattr(openxr, "capture_port", 39102))
    view_width = int(getattr(openxr, "view_width", 2400))
    view_height = int(getattr(openxr, "view_height", 1080))
    defaults = {
        "OVRC_CAPTURE_HOST": capture_host,
        "OVRC_CAPTURE_PORT": str(capture_port),
        "OVRC_CAPTURE_FPS": "120",
        "OVRC_CAPTURE_QUALITY": "65",
        "OVRC_CAPTURE_EYE_WIDTH": str(max(1, view_width // 2)),
        "OVRC_CAPTURE_EYE_HEIGHT": str(max(1, view_height)),
        "P_OVERRIDE_ACTIVE_CONFIG": "remote",
        "XRT_COMPOSITOR_NULL": "1",
    }
    for key, value in defaults.items():
        if not str(env.get(key) or "").strip():
            env[key] = value
    runtime_dir = str(env.get("XDG_RUNTIME_DIR") or "").strip()
    if not runtime_dir or not monado_socket_fits(runtime_dir):
        discovered = discover_monado_runtime_directory()
        if discovered is not None:
            env["XDG_RUNTIME_DIR"] = str(discovered)
    openxr_stack.apply_openxr_vulkan_environment(env)
    return env


def launch_xr_application(
    target: XRApplication | str | Sequence[str],
    *,
    config: Optional[AppConfig] = None,
    env: Optional[Mapping[str, str]] = None,
    prefix: Optional[Path] = None,
    state_path: Optional[Path] = None,
    wait: bool = False,
    log_path: Optional[Path | str] = None,
    cwd: Optional[Path | str] = None,
    detach: bool = False,
    applications: Optional[Sequence[XRApplication]] = None,
) -> subprocess.Popen | int:
    """Launch an XR application with the configured runtime environment.

    Returns the child process when ``wait`` is false, otherwise its exit code.
    """
    command, _application = resolve_launch_target(target, applications)
    merged_env = None
    if env is not None:
        # Treat an explicit mapping as overrides on top of the caller's
        # environment so partial env dicts still inherit PATH/HOME/etc.
        merged_env = dict(os.environ)
        merged_env.update(env)
    launch_env = build_openxr_environment(
        config,
        base_env=merged_env,
        prefix=prefix,
        state_path=state_path,
    )
    executable = command[0]
    if "/" not in executable and shutil.which(executable, path=launch_env.get("PATH")) is None:
        raise XRLaunchError(f"XR application not found: {executable}")
    resolved_path = executable
    if "/" in executable:
        candidate = Path(executable).expanduser()
        if not candidate.is_file():
            raise XRLaunchError(f"XR application not found: {executable}")
        resolved_path = str(candidate)
    argv = [resolved_path, *command[1:]]
    open_log = None
    stdout = None
    stderr = None
    if log_path is not None:
        log_file = Path(log_path).expanduser()
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            open_log = log_file.open("ab")
        except OSError as exc:
            raise XRLaunchError(
                f"could not open launch log {log_file}: {exc}"
            ) from exc
        stdout = open_log
        stderr = subprocess.STDOUT
    try:
        if wait:
            completed = subprocess.run(
                argv,
                env=launch_env,
                cwd=str(cwd) if cwd is not None else None,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
            return completed.returncode
        process = subprocess.Popen(
            argv,
            env=launch_env,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=bool(detach),
        )
        return process
    except OSError as exc:
        raise XRLaunchError(f"could not launch {argv[0]}: {exc}") from exc
    finally:
        if open_log is not None:
            open_log.close()


def format_application_list(apps: Iterable[XRApplication]) -> str:
    """Human-readable one-line-per-app listing used by the CLI."""
    lines = []
    for app in apps:
        lines.append(
            f"{app.id}\t{app.name}\t{' '.join(shlex.quote(part) for part in app.command)}"
        )
    return "\n".join(lines)


__all__ = [
    "XRApplication",
    "XRLaunchError",
    "build_openxr_environment",
    "discover_xr_applications",
    "find_capture_shim",
    "find_runtime_manifest",
    "find_xr_application",
    "format_application_list",
    "launch_xr_application",
    "parse_exec_command",
    "resolve_launch_target",
]
