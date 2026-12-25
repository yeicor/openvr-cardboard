"""Reversible desktop integration: SteamVR driver and OpenXR runtime.

The portable build keeps every file it needs inside its own folder, but two
things must live outside that folder for other applications to find them:

* the SteamVR driver under ``<SteamVR>/drivers/openvrcardboard``;
* the user-level OpenXR active runtime and Monado remote-driver configuration.

On Linux it also applies the SteamVR desktop-mode compatibility fixes needed
by the virtual HMD: the compositor launcher runs under X11/XWayland, SteamVR
falls back to its desktop mirror window, and the known SteamVR 2.19.7
``vrcompositor`` build is patched to initialise its desktop-mode swapchain
frequency. The binary is only modified when its SHA-256 matches a known build;
unknown builds are left untouched.

Everything this module changes is recorded in ``integration.json`` next to the
application configuration. Original files are backed up before they are
replaced, and :func:`uninstall` restores them and removes the generated driver
folder. No registry keys, environment variables or system-wide directories are
modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

from .config import default_config_dir

DRIVER_NAME = "openvrcardboard"
BACKUP_DIRNAME = ".openvrcardboard-backups"
OPENXR_MANIFEST_NAME = "openvrcardboard_runtime.json"
DEFAULT_OPENXR_VIEW_WIDTH = 2400
DEFAULT_OPENXR_VIEW_HEIGHT = 1080
DEFAULT_OPENXR_REMOTE_PORT = 4242

# SteamVR 2.19.7 desktop fallback compatibility. The launcher fix is textual
# and idempotent; the vrcompositor patch is accepted only for the exact
# checksums of the known original/patched 2.19.7 Linux x86_64 build.
LAUNCHER_X11_MARKER = "unset GAMESCOPE_WAYLAND_DISPLAY WAYLAND_DISPLAY"
VRCOMPOSITOR_ORIGINAL_SHA256 = (
    "d04f6b6c9254b89ff24a538f2eba36c6d9b0e6d529b022b55a089391735edd6f"
)
VRCOMPOSITOR_PATCHED_SHA256 = (
    "8feeebeb6c6ae661bdc768e621b24771e62339e8d1d04cd7f465fb4604a679ee"
)
VRCOMPOSITOR_PATCHES: tuple[tuple[int, bytes, bytes], ...] = (
    (
        0x1ECA8C,
        bytes.fromhex("b9 07 00 00 00"),
        bytes.fromhex("b9 0a 00 00 00"),
    ),
    (
        0x1ECAA8,
        bytes.fromhex("49 8d bc 24 10 02 00 00"),
        bytes.fromhex("49 8d bc 24 00 02 00 00"),
    ),
    (
        0x1ECBAE,
        bytes.fromhex("49 c7 84 24 48 02 00 00 00 00 00 00"),
        bytes.fromhex("41 c7 84 24 08 02 00 00 00 00 b4 42"),
    ),
)


class IntegrationError(RuntimeError):
    """Raised when an integration step cannot be completed safely."""


def platform_dir() -> str:
    if sys.platform.startswith("win"):
        return "win64"
    if sys.platform == "darwin":
        return "osx64"
    return "linux64"


def library_name() -> str:
    if sys.platform.startswith("win"):
        return "driver_openvrcardboard.dll"
    if sys.platform == "darwin":
        return "driver_openvrcardboard.dylib"
    return "driver_openvrcardboard.so"


def default_state_path() -> Path:
    override = os.environ.get("OPENVRCARDBOARD_INTEGRATION_STATE")
    if override:
        return Path(override).expanduser()
    return default_config_dir() / "integration.json"


def default_xdg_config_home() -> Path:
    return Path(
        os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    ).expanduser()


def _timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _same_file_content(path: Path, text: str) -> bool:
    try:
        return path.read_text(encoding="utf-8") == text
    except OSError:
        return False


def _backup_file(path: Path, backup_root: Path, label: str) -> str:
    """Copy *path* into *backup_root* and return the backup path."""
    if not path.is_file():
        return ""
    backup_root.mkdir(parents=True, exist_ok=True)
    destination = backup_root / f"{label}-{_timestamp()}"
    counter = 1
    while destination.exists():
        destination = backup_root / f"{label}-{_timestamp()}-{counter}"
        counter += 1
    shutil.copy2(path, destination)
    return str(destination)


@dataclass
class InstallState:
    version: int = 1
    steamvr: str = ""
    driver: str = ""
    driver_backup: str = ""
    openxr_manifest: str = ""
    openxr_active_runtime: str = ""
    openxr_active_backup: str = ""
    monado_config: str = ""
    monado_config_backup: str = ""
    steamvr_launcher: str = ""
    steamvr_launcher_backup: str = ""
    steamvr_settings: str = ""
    steamvr_settings_backup: str = ""
    steamvr_compositor: str = ""
    steamvr_compositor_backup: str = ""
    installed_at: str = ""

    @property
    def installed(self) -> bool:
        return bool(
            self.driver
            or self.openxr_manifest
            or self.openxr_active_runtime
            or self.monado_config
            or self.steamvr_launcher
            or self.steamvr_settings
            or self.steamvr_compositor
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary.write_text(
                json.dumps(asdict(self), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Path) -> "InstallState":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(payload, dict):
            return cls()
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})


# ---------------------------------------------------------------------------
# SteamVR discovery
# ---------------------------------------------------------------------------
def _steam_library_roots() -> list[Path]:
    """Read Steam library folders without depending on a full VDF parser."""
    candidates: list[Path] = []
    home = Path.home()
    if sys.platform.startswith("win"):
        roots = [
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
            / "Steam",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Steam",
        ]
        try:
            import winreg
        except ImportError:  # pragma: no cover - only on Windows
            winreg = None
        if winreg is not None:
            for hive, subkey in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam"),
            ):
                try:
                    with winreg.OpenKey(hive, subkey) as key:
                        value, _ = winreg.QueryValueEx(key, "SteamPath")
                        roots.append(Path(value))
                except OSError:
                    continue
        candidates.extend(roots)
    else:
        candidates.extend(
            [
                home / ".steam" / "steam",
                home / ".steam" / "root",
                home / ".local" / "share" / "Steam",
                home / ".var" / "app" / "com.valvesoftware.Steam" / "data" / "Steam",
            ]
        )

    libraries: list[Path] = []
    for root in candidates:
        if root not in libraries:
            libraries.append(root)
        for vdf in (
            root / "steamapps" / "libraryfolders.vdf",
            root / "config" / "libraryfolders.vdf",
        ):
            try:
                text = vdf.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for match in re.finditer(r'"path"\s+"([^"]+)"', text):
                path = Path(match.group(1).replace("\\\\", "\\"))
                if path not in libraries:
                    libraries.append(path)
    return libraries


def find_steamvr(explicit: Optional[Path | str] = None) -> Optional[Path]:
    """Return a SteamVR root containing ``drivers`` and ``bin``."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for variable in ("OPENVRCARDBOARD_STEAMVR", "STEAMVR_HOME"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value).expanduser())
    for library in _steam_library_roots():
        candidates.append(library / "steamapps" / "common" / "SteamVR")

    checked: set[Path] = set()
    for candidate in candidates:
        for variant in (
            candidate,
            candidate / "SteamVR",
            candidate / "steamapps" / "common" / "SteamVR",
        ):
            resolved = variant.resolve() if variant.exists() else variant
            if resolved in checked:
                continue
            checked.add(resolved)
            if (variant / "drivers").is_dir() and (variant / "bin").is_dir():
                return variant
    return None


# ---------------------------------------------------------------------------
# SteamVR Linux desktop-mode compatibility
# ---------------------------------------------------------------------------
def _steam_root_for_steamvr(steamvr: Path) -> Optional[Path]:
    if (
        steamvr.name == "SteamVR"
        and steamvr.parent.name == "common"
        and steamvr.parent.parent.name == "steamapps"
    ):
        return steamvr.parents[2]
    return None


def _steamvr_settings_path(steamvr: Path) -> Optional[Path]:
    root = _steam_root_for_steamvr(steamvr)
    if root is None:
        return None
    config_dir = root / "config"
    if not config_dir.is_dir():
        return None
    return config_dir / "steamvr.vrsettings"


def _write_file_preserving_mode(path: Path, data: bytes) -> None:
    mode: Optional[int] = None
    try:
        mode = path.stat().st_mode & 0o7777
    except OSError:
        pass
    temporary = path.with_name(f".{path.name}.openvrcardboard-{os.getpid()}")
    try:
        temporary.write_bytes(data)
        if mode is not None:
            os.chmod(temporary, mode)
        temporary.replace(path)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _backup_once(
    path: Path, backup_root: Path, label: str, existing_backup: str
) -> str:
    if existing_backup and Path(existing_backup).is_file():
        return existing_backup
    return _backup_file(path, backup_root, label)


def _patch_steamvr_launcher(
    steamvr: Path,
    state: InstallState,
    state_file: Path,
    backup_root: Path,
) -> None:
    path = steamvr / "bin" / "linux64" / "vrcompositor-launcher.sh"
    if not path.is_file():
        return
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return
    if LAUNCHER_X11_MARKER in text:
        return
    match = re.search(
        r"(?m)^([ \t]*export[ \t]+SDL_VIDEODRIVER=x11[ \t]*)$", text
    )
    if match is None:
        return
    updated = (
        text[: match.end()]
        + f"\n{LAUNCHER_X11_MARKER}"
        + text[match.end() :]
    )
    backup = _backup_once(
        path,
        backup_root,
        "vrcompositor-launcher",
        state.steamvr_launcher_backup,
    )
    state.steamvr_launcher = str(path)
    state.steamvr_launcher_backup = backup
    state.save(state_file)
    _write_file_preserving_mode(path, updated.encode("utf-8"))


def _patch_steamvr_settings(
    steamvr: Path,
    state: InstallState,
    state_file: Path,
    backup_root: Path,
) -> None:
    path = _steamvr_settings_path(steamvr)
    if path is None:
        return
    payload: dict = {}
    if path.is_file():
        try:
            existing_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        if existing_text.strip():
            try:
                loaded = json.loads(existing_text)
            except ValueError:
                return
            if not isinstance(loaded, dict):
                return
            payload = loaded
    direct = payload.get("direct_mode")
    if not isinstance(direct, dict):
        direct = {}
    steamvr_section = payload.get("steamvr")
    if not isinstance(steamvr_section, dict):
        steamvr_section = {}
    if (
        direct.get("enable") is False
        and steamvr_section.get("allowFallbackMirrorWindowLinux") is True
    ):
        return
    direct["enable"] = False
    steamvr_section["allowFallbackMirrorWindowLinux"] = True
    payload["direct_mode"] = direct
    payload["steamvr"] = steamvr_section
    backup = ""
    if path.is_file():
        backup = _backup_once(
            path,
            backup_root,
            "steamvr-vrsettings",
            state.steamvr_settings_backup,
        )
    state.steamvr_settings = str(path)
    state.steamvr_settings_backup = backup
    state.save(state_file)
    text = json.dumps(payload, indent=3) + "\n"
    _write_file_preserving_mode(path, text.encode("utf-8"))


def _patch_vrcompositor(
    steamvr: Path,
    state: InstallState,
    state_file: Path,
    backup_root: Path,
) -> None:
    path = steamvr / "bin" / "linux64" / "vrcompositor"
    if not path.is_file():
        return
    try:
        raw = path.read_bytes()
    except OSError:
        return
    digest = hashlib.sha256(raw).hexdigest()
    if digest == VRCOMPOSITOR_PATCHED_SHA256:
        return
    if digest != VRCOMPOSITOR_ORIGINAL_SHA256:
        return
    patched = bytearray(raw)
    for offset, original, replacement in VRCOMPOSITOR_PATCHES:
        end = offset + len(original)
        if bytes(patched[offset:end]) != original:
            return
        patched[offset:end] = replacement
    patched_bytes = bytes(patched)
    if hashlib.sha256(patched_bytes).hexdigest() != VRCOMPOSITOR_PATCHED_SHA256:
        return
    backup = _backup_once(
        path,
        backup_root,
        "vrcompositor",
        state.steamvr_compositor_backup,
    )
    state.steamvr_compositor = str(path)
    state.steamvr_compositor_backup = backup
    state.save(state_file)
    _write_file_preserving_mode(path, patched_bytes)


def _install_steamvr_compat(
    steamvr: Path,
    state: InstallState,
    state_file: Path,
    state_backup_root: Path,
) -> None:
    if not sys.platform.startswith("linux"):
        return
    steamvr_backup_root = steamvr / BACKUP_DIRNAME
    _patch_steamvr_launcher(
        steamvr, state, state_file, steamvr_backup_root
    )
    _patch_vrcompositor(
        steamvr, state, state_file, steamvr_backup_root
    )
    _patch_steamvr_settings(
        steamvr, state, state_file, state_backup_root
    )


def _uninstall_steamvr_compat(state: InstallState) -> None:
    if state.steamvr_launcher:
        _restore_or_remove(
            Path(state.steamvr_launcher),
            state.steamvr_launcher_backup,
        )
    if state.steamvr_compositor:
        _restore_or_remove(
            Path(state.steamvr_compositor),
            state.steamvr_compositor_backup,
        )
    if state.steamvr_settings:
        _restore_or_remove(
            Path(state.steamvr_settings),
            state.steamvr_settings_backup,
        )


def _prune_empty_dir(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def validate_driver_source(source: Path) -> None:
    manifest = source / "driver.vrdrivermanifest"
    binary = source / "bin" / platform_dir() / library_name()
    if not manifest.is_file():
        raise IntegrationError(f"missing {manifest}; build the driver first")
    if not binary.is_file():
        raise IntegrationError(f"missing {binary}; build the driver first")


def _is_our_driver(path: Path) -> bool:
    return (path / "driver.vrdrivermanifest").is_file()


def _install_driver(
    source: Path,
    steamvr: Path,
    state: InstallState,
    backup_root: Path,
    force: bool,
) -> tuple[Path, str]:
    validate_driver_source(source)
    drivers_dir = steamvr / "drivers"
    destination = drivers_dir / DRIVER_NAME
    drivers_dir.mkdir(parents=True, exist_ok=True)
    backup = state.driver_backup
    if destination.exists() and not _is_our_driver(destination) and not force:
        raise IntegrationError(
            f"{destination} exists but does not look like a driver; "
            "use --force to replace it"
        )

    staging = drivers_dir / f".{DRIVER_NAME}-staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        shutil.copytree(source, staging)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    moved_original = False
    previous: Optional[Path] = None
    try:
        if destination.exists():
            if not backup:
                backup_root.mkdir(parents=True, exist_ok=True)
                candidate = backup_root / f"driver-{_timestamp()}"
                counter = 1
                while candidate.exists():
                    candidate = backup_root / f"driver-{_timestamp()}-{counter}"
                    counter += 1
                shutil.move(str(destination), str(candidate))
                backup = str(candidate)
                moved_original = True
            else:
                # The original driver is already safe in the backup. Move our
                # previous installation aside so a failed swap can be undone
                # without losing the original backup.
                previous = drivers_dir / f".{DRIVER_NAME}-previous-{os.getpid()}"
                if previous.exists():
                    shutil.rmtree(previous)
                destination.rename(previous)
        staging.rename(destination)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if not destination.exists():
            if moved_original and backup and Path(backup).exists():
                shutil.move(backup, destination)
                try:
                    backup_root.rmdir()
                except OSError:
                    pass
            elif previous is not None and previous.exists():
                previous.rename(destination)
        raise
    if previous is not None:
        shutil.rmtree(previous, ignore_errors=True)
    return destination, backup


def _uninstall_driver(
    state: InstallState, steamvr: Optional[Path], force: bool
) -> None:
    destination = Path(state.driver) if state.driver else None
    if destination is None and steamvr is not None:
        destination = steamvr / "drivers" / DRIVER_NAME
    if destination is not None and destination.exists():
        if not _is_our_driver(destination) and not force:
            raise IntegrationError(
                f"{destination} no longer looks like an OpenVR Cardboard driver; "
                "use --force to remove it"
            )
        shutil.rmtree(destination)
    backup = Path(state.driver_backup) if state.driver_backup else None
    if backup is not None and backup.exists():
        if destination is None:
            raise IntegrationError("cannot restore the driver backup without a destination")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(backup), str(destination))
        backup_root = backup.parent
        try:
            backup_root.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# OpenXR
# ---------------------------------------------------------------------------
def _pick_openxr_library(prefix: Path) -> Path:
    candidates = [
        prefix / "lib" / "libopenxr_monado.so",
        prefix / "bin" / "libopenxr_monado.so",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise IntegrationError(
        f"no Monado OpenXR runtime library under {prefix}; "
        "build it with scripts/build-openxr.sh"
    )


def _pick_monado_library(prefix: Path) -> Optional[Path]:
    for name in ("libmonado.so.25", "libmonado.so"):
        candidate = prefix / "lib" / name
        if candidate.is_file():
            return candidate
    matches = sorted((prefix / "lib").glob("libmonado.so.*"))
    return matches[-1] if matches else None


def _runtime_manifest(prefix: Path) -> str:
    runtime = {
        "name": "OpenVR Cardboard Monado",
        "library_path": str(_pick_openxr_library(prefix).resolve()),
    }
    monado = _pick_monado_library(prefix)
    if monado is not None:
        runtime["MND_libmonado_path"] = str(monado.resolve())
    return (
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "runtime": runtime,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _monado_config(
    view_width: int = DEFAULT_OPENXR_VIEW_WIDTH,
    view_height: int = DEFAULT_OPENXR_VIEW_HEIGHT,
    remote_port: int = DEFAULT_OPENXR_REMOTE_PORT,
    existing_text: str = "",
) -> str:
    data: dict = {}
    if existing_text.strip():
        try:
            loaded = json.loads(existing_text)
            if isinstance(loaded, dict):
                data = loaded
        except ValueError:
            data = {}
    data["active"] = "remote"
    remote = data.get("remote")
    if not isinstance(remote, dict):
        remote = {}
    remote.update(
        {
            "version": 0,
            "port": int(remote_port),
            "view_count": 2,
            "w_pixels": int(view_width),
            "h_pixels": int(view_height),
            "w_meters": 0.13,
            "h_meters": 0.07,
        }
    )
    data["remote"] = remote
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _install_openxr(
    prefix: Path,
    config_home: Path,
    state: InstallState,
    backup_root: Path,
    view_width: int,
    view_height: int,
    remote_port: int,
    state_file: Path,
    manifest_text: Optional[str] = None,
) -> tuple[str, str, str, str, str]:
    if manifest_text is None:
        manifest_text = _runtime_manifest(prefix)
    manifest_path = default_config_dir() / "openxr" / OPENXR_MANIFEST_NAME
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    state.openxr_manifest = str(manifest_path)
    state.save(state_file)
    manifest_path.write_text(manifest_text, encoding="utf-8")

    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True, exist_ok=True)
    active_backup = state.openxr_active_backup
    if active.is_file() and not _same_file_content(active, manifest_text):
        if not active_backup:
            active_backup = _backup_file(
                active, backup_root, "openxr-active-runtime"
            )
    state.openxr_active_runtime = str(active)
    state.openxr_active_backup = active_backup
    state.save(state_file)
    active.write_text(manifest_text, encoding="utf-8")

    monado = config_home / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True, exist_ok=True)
    existing_text = ""
    if monado.is_file():
        try:
            existing_text = monado.read_text(encoding="utf-8")
        except OSError:
            existing_text = ""
    monado_backup = state.monado_config_backup
    monado_text = _monado_config(
        view_width=view_width,
        view_height=view_height,
        remote_port=remote_port,
        existing_text=existing_text,
    )
    if monado.is_file() and not _same_file_content(monado, monado_text):
        if not monado_backup:
            monado_backup = _backup_file(monado, backup_root, "monado-config")
    state.monado_config = str(monado)
    state.monado_config_backup = monado_backup
    state.save(state_file)
    monado.write_text(monado_text, encoding="utf-8")
    return (
        str(manifest_path),
        str(active),
        active_backup,
        str(monado),
        monado_backup,
    )


def _restore_or_remove(path: Path, backup: str) -> None:
    backup_path = Path(backup) if backup else None
    if backup_path is not None and backup_path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup_path, path)
        backup_path.unlink()
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _uninstall_openxr(state: InstallState) -> None:
    if state.openxr_active_runtime:
        _restore_or_remove(
            Path(state.openxr_active_runtime), state.openxr_active_backup
        )
    if state.monado_config:
        _restore_or_remove(Path(state.monado_config), state.monado_config_backup)
    if state.openxr_manifest:
        try:
            Path(state.openxr_manifest).unlink()
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def install(
    driver_source: Optional[Path] = None,
    steamvr: Optional[Path | str] = None,
    openxr_prefix: Optional[Path] = None,
    register_openxr: bool = True,
    install_driver: bool = True,
    force: bool = False,
    state_path: Optional[Path] = None,
    config_home: Optional[Path] = None,
    view_width: int = DEFAULT_OPENXR_VIEW_WIDTH,
    view_height: int = DEFAULT_OPENXR_VIEW_HEIGHT,
    remote_port: int = DEFAULT_OPENXR_REMOTE_PORT,
) -> InstallState:
    """Install the driver and/or OpenXR runtime, recording every change."""
    state_file = Path(state_path).expanduser() if state_path else default_state_path()
    state = InstallState.load(state_file)
    backup_root = state_file.parent / "backups"

    driver_source_path: Optional[Path] = None
    steamvr_root: Optional[Path] = None
    if install_driver:
        if driver_source is None:
            raise IntegrationError("a driver source folder is required")
        driver_source_path = Path(driver_source)
        validate_driver_source(driver_source_path)
        steamvr_root = find_steamvr(steamvr)
        if steamvr_root is None:
            raise IntegrationError(
                "could not find SteamVR; pass --steamvr PATH or --no-driver"
            )
        destination = steamvr_root / "drivers" / DRIVER_NAME
        if destination.exists() and not _is_our_driver(destination) and not force:
            raise IntegrationError(
                f"{destination} exists but does not look like a driver; "
                "use --force to replace it"
            )

    prefix: Optional[Path] = None
    manifest_text: Optional[str] = None
    xdg_config_home: Optional[Path] = None
    if register_openxr:
        if openxr_prefix is None:
            raise IntegrationError("an OpenXR runtime prefix is required")
        prefix = Path(openxr_prefix)
        if not prefix.is_dir():
            raise IntegrationError(f"OpenXR runtime folder does not exist: {prefix}")
        manifest_text = _runtime_manifest(prefix)
        xdg_config_home = (
            Path(config_home).expanduser() if config_home else default_xdg_config_home()
        )

    if driver_source_path is not None and steamvr_root is not None:
        destination_path, backup = _install_driver(
            driver_source_path,
            steamvr_root,
            state,
            steamvr_root / BACKUP_DIRNAME,
            force,
        )
        state.steamvr = str(steamvr_root)
        state.driver = str(destination_path)
        state.driver_backup = backup
        state.save(state_file)
        _install_steamvr_compat(steamvr_root, state, state_file, backup_root)

    if prefix is not None and xdg_config_home is not None:
        (
            state.openxr_manifest,
            state.openxr_active_runtime,
            state.openxr_active_backup,
            state.monado_config,
            state.monado_config_backup,
        ) = _install_openxr(
            prefix,
            xdg_config_home,
            state,
            backup_root,
            view_width,
            view_height,
            remote_port,
            state_file,
            manifest_text=manifest_text,
        )

    state.installed_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state.save(state_file)
    return state


def uninstall(
    state_path: Optional[Path] = None,
    force: bool = False,
) -> InstallState:
    """Undo everything :func:`install` changed and remove the state file."""
    state_file = Path(state_path).expanduser() if state_path else default_state_path()
    state = InstallState.load(state_file)
    if not state.installed:
        return state
    steamvr = Path(state.steamvr) if state.steamvr else None
    _uninstall_driver(state, steamvr, force)
    _uninstall_steamvr_compat(state)
    _uninstall_openxr(state)
    try:
        state_file.unlink()
    except FileNotFoundError:
        pass
    backup_root = state_file.parent / "backups"
    _prune_empty_dir(backup_root)
    if steamvr is not None:
        _prune_empty_dir(steamvr / BACKUP_DIRNAME)
    return state


def status(state_path: Optional[Path] = None) -> InstallState:
    path = Path(state_path).expanduser() if state_path else default_state_path()
    return InstallState.load(path)


def openxr_build_command() -> str:
    """Return a ready-to-paste command that builds the bundled OpenXR runtime.

    Only source checkouts contain ``scripts/build-openxr.sh``; frozen portable
    builds either already bundle the runtime or need to be reinstalled from a
    complete package.
    """
    if getattr(sys, "frozen", False):
        return ""
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "build-openxr.sh"
    if not script.is_file():
        return ""
    return f"cd {shlex.quote(str(root))} && scripts/build-openxr.sh"


def bundled_paths() -> tuple[Optional[Path], Optional[Path]]:
    """Return ``(driver_source, openxr_prefix)`` from a portable build."""
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parents[2]
    driver_candidates = [
        root / "driver",
        root / "driver" / "build" / "openvrcardboard",
    ]
    openxr_candidates = [
        root / "openxr",
        root / "out" / "openxr",
    ]
    binary_rel = Path("bin") / platform_dir() / library_name()
    driver = next(
        (
            path
            for path in driver_candidates
            if (path / "driver.vrdrivermanifest").is_file()
            and (path / binary_rel).is_file()
        ),
        None,
    )
    openxr = next(
        (
            path
            for path in openxr_candidates
            if (path / "lib" / "libopenxr_monado.so").is_file()
        ),
        None,
    )
    return driver, openxr
