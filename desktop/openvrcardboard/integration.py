"""Reversible desktop integration: SteamVR driver and OpenXR runtime.

The portable build keeps every file it needs inside its own folder, but two
things must live outside that folder for other applications to find them:

* the SteamVR driver under ``<SteamVR>/drivers/openvrcardboard``;
* the user-level OpenXR active runtime and Monado remote-driver configuration.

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
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional, cast

from .config import default_config_dir
from .fsutil import atomic_write_text

DRIVER_NAME = "openvrcardboard"
BACKUP_DIRNAME = ".openvrcardboard-backups"
OPENXR_MANIFEST_NAME = "openvrcardboard_runtime.json"
OPENXR_RUNTIME_DIRNAME = "runtime"
DEFAULT_OPENXR_VIEW_WIDTH = 2400
DEFAULT_OPENXR_VIEW_HEIGHT = 1080
DEFAULT_OPENXR_REMOTE_PORT = 4242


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


def _path_present(path: Path) -> bool:
    """True for regular files, directories and dangling symlinks alike."""
    return path.exists() or path.is_symlink()


def _backup_file(path: Path, backup_root: Path, label: str) -> str:
    """Copy *path* into *backup_root* and return the backup path.

    Symlinks are backed up as symlinks. Writing through an existing symlink
    (for example the user's OpenXR registration) would otherwise modify the
    file the link points at, such as SteamVR's own runtime manifest.
    """
    if not _path_present(path):
        return ""
    backup_root.mkdir(parents=True, exist_ok=True)
    destination = backup_root / f"{label}-{_timestamp()}"
    counter = 1
    while _path_present(destination):
        destination = backup_root / f"{label}-{_timestamp()}-{counter}"
        counter += 1
    if path.is_symlink():
        os.symlink(os.readlink(path), destination)
    elif path.is_file():
        shutil.copy2(path, destination)
    else:
        return ""
    return str(destination)


def _write_replacing(path: Path, text: str) -> None:
    """Atomically write *text* to *path*, replacing symlinks without following."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    )
    try:
        temporary.write_text(text, encoding="utf-8")
        if path.is_file() and not path.is_symlink():
            try:
                shutil.copymode(path, temporary)
            except OSError:
                pass
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _unlink_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        raise IntegrationError(f"{path} is not a file; refusing to remove it")


def _matches_backup(path: Path, backup: Path) -> bool:
    """True when *path* already has the same content as *backup*."""
    if not _path_present(path) or not _path_present(backup):
        return False
    if path.is_symlink() or backup.is_symlink():
        return (
            path.is_symlink()
            and backup.is_symlink()
            and os.readlink(path) == os.readlink(backup)
        )
    if path.is_file() and backup.is_file():
        try:
            return path.read_bytes() == backup.read_bytes()
        except OSError:
            return False
    return False


def _read_json_object(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _is_our_driver(path: Path) -> bool:
    """True for a SteamVR driver folder installed by OpenVR Cardboard.

    A manifest that explicitly names another driver is foreign even if it
    sits at our usual destination, which matters after restoring a previous
    folder from backup.  Missing or legacy manifests with no name are accepted
    so older OpenVR Cardboard builds remain recognisable.
    """
    manifest = path / "driver.vrdrivermanifest"
    if not path.is_dir() or not manifest.is_file():
        return False
    name = str(_read_json_object(manifest).get("name") or "").strip()
    return not name or name == DRIVER_NAME


OPENXR_RUNTIME_NAME = "OpenVR Cardboard Monado"


def _is_our_runtime_manifest(path: Path) -> bool:
    """Recognise the Monado runtime descriptor written by this app."""
    if not path.is_file():
        return False
    payload = _read_json_object(path)
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict):
        return False
    name = str(runtime.get("name") or "")
    if name == OPENXR_RUNTIME_NAME:
        return True
    library = str(runtime.get("library_path") or "")
    return "openvrcardboard" in library.lower()


def _is_our_monado_config(path: Path) -> bool:
    """Recognise the Monado remote configuration written by this app.

    The check stays conservative so a pre-existing remote configuration for a
    different service is never mistaken for an app-managed file when the
    integration record is missing.
    """
    payload = _read_json_object(path)
    if str(payload.get("active") or "") != "remote":
        return False
    remote = payload.get("remote")
    if not isinstance(remote, dict):
        return False
    try:
        return (
            int(remote.get("view_count", 0)) == 2
            and abs(float(remote.get("w_meters", 0.0)) - 0.13) < 1e-6
            and abs(float(remote.get("h_meters", 0.0)) - 0.07) < 1e-6
        )
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass
class InstallState:
    version: int = 1
    steamvr: str = ""
    driver: str = ""
    driver_backup: str = ""
    openxr_manifest: str = ""
    openxr_runtime: str = ""
    openxr_active_runtime: str = ""
    openxr_active_backup: str = ""
    monado_config: str = ""
    monado_config_backup: str = ""
    installed_at: str = ""
    # Paths of recognised files that belong to someone else.  They are
    # reported for clarity and are never modified by a clean uninstall.
    foreign_driver: str = ""
    foreign_openxr_runtime: str = ""
    foreign_monado_config: str = ""

    @property
    def installed(self) -> bool:
        """True only when app-managed files are actually present on disk.

        Recorded paths that disappeared are still available for repair
        guidance, but do not make the integration count as installed.
        """
        return bool(
            self.driver_present
            or self.openxr_registered
            or self.monado_configured
        )

    @property
    def driver_present(self) -> bool:
        return bool(
            self.driver
            and _is_our_driver(Path(self.driver).expanduser())
        )

    @property
    def openxr_runtime_present(self) -> bool:
        return bool(
            self.openxr_runtime
            and _is_openxr_runtime(Path(self.openxr_runtime).expanduser())
        )

    @property
    def openxr_registered(self) -> bool:
        return bool(
            self.openxr_active_runtime
            and _is_our_runtime_manifest(
                Path(self.openxr_active_runtime).expanduser()
            )
        )

    @property
    def monado_configured(self) -> bool:
        return bool(
            self.monado_config
            and _is_our_monado_config(Path(self.monado_config).expanduser())
        )

    @property
    def openxr_manifest_present(self) -> bool:
        return bool(
            self.openxr_manifest
            and _is_our_runtime_manifest(
                Path(self.openxr_manifest).expanduser()
            )
        )

    @property
    def driver_backup_present(self) -> bool:
        return bool(
            self.driver_backup
            and _path_present(Path(self.driver_backup).expanduser())
        )

    @property
    def openxr_active_backup_present(self) -> bool:
        return bool(
            self.openxr_active_backup
            and _path_present(Path(self.openxr_active_backup).expanduser())
        )

    @property
    def monado_config_backup_present(self) -> bool:
        return bool(
            self.monado_config_backup
            and _path_present(Path(self.monado_config_backup).expanduser())
        )

    @property
    def cleanup_available(self) -> bool:
        """Whether there is anything an uninstall can safely remove/restore."""
        return bool(
            self.installed
            or self.openxr_manifest_present
            or self.openxr_runtime_present
            or self.driver_backup_present
            or self.openxr_active_backup_present
            or self.monado_config_backup_present
        )

    def to_dict(self) -> dict:
        """JSON-safe snapshot with the actual-state flags included."""
        payload = asdict(self)
        for name in (
            "installed",
            "driver_present",
            "openxr_runtime_present",
            "openxr_registered",
            "monado_configured",
            "openxr_manifest_present",
            "driver_backup_present",
            "openxr_active_backup_present",
            "monado_config_backup_present",
            "cleanup_available",
        ):
            payload[name] = bool(getattr(self, name))
        return payload

    def save(self, path: Path) -> None:
        atomic_write_text(
            path,
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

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
_VDF_PATH_PATTERN = re.compile(r'"path"\s+"([^"]+)"')


def _steam_library_roots() -> list[Path]:
    """Read Steam library folders without depending on a full VDF parser."""
    candidates: list[str] = []
    home = str(Path.home())
    if sys.platform.startswith("win"):
        roots = [
            os.path.join(
                os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                "Steam",
            ),
            os.path.join(
                os.environ.get("PROGRAMFILES", r"C:\Program Files"), "Steam"
            ),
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
                        roots.append(str(Path(value)))
                except OSError:
                    continue
        candidates.extend(roots)
    else:
        candidates.extend(
            [
                os.path.join(home, ".steam", "steam"),
                os.path.join(home, ".steam", "root"),
                os.path.join(home, ".local", "share", "Steam"),
                os.path.join(
                    home,
                    ".var",
                    "app",
                    "com.valvesoftware.Steam",
                    "data",
                    "Steam",
                ),
            ]
        )

    libraries: list[Path] = []
    for root in candidates:
        root_path = Path(root)
        if root_path not in libraries:
            libraries.append(root_path)
        if not os.path.isdir(root):
            continue
        for vdf in (
            os.path.join(root, "steamapps", "libraryfolders.vdf"),
            os.path.join(root, "config", "libraryfolders.vdf"),
        ):
            try:
                with open(vdf, encoding="utf-8", errors="replace") as handle:
                    text = handle.read()
            except OSError:
                continue
            for match in _VDF_PATH_PATTERN.finditer(text):
                path = Path(match.group(1).replace("\\\\", "\\"))
                if path not in libraries:
                    libraries.append(path)
    return libraries


def find_steamvr(explicit: Optional[Path | str] = None) -> Optional[Path]:
    """Return a SteamVR root containing ``drivers`` and ``bin``."""
    candidates: list[str] = []
    if explicit:
        candidates.append(str(Path(explicit).expanduser()))
    for variable in ("OPENVRCARDBOARD_STEAMVR", "STEAMVR_HOME"):
        value = os.environ.get(variable)
        if value:
            candidates.append(str(Path(value).expanduser()))
    for library in _steam_library_roots():
        candidates.append(
            os.path.join(str(library), "steamapps", "common", "SteamVR")
        )

    checked: set[str] = set()
    for candidate in candidates:
        for variant in (
            candidate,
            os.path.join(candidate, "SteamVR"),
            os.path.join(candidate, "steamapps", "common", "SteamVR"),
        ):
            key = os.path.normcase(variant)
            if key in checked:
                continue
            checked.add(key)
            if os.path.isdir(
                os.path.join(variant, "drivers")
            ) and os.path.isdir(os.path.join(variant, "bin")):
                return Path(variant)
    return None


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
    if _path_present(destination) and not _is_our_driver(destination) and not force:
        raise IntegrationError(
            f"{destination} exists but does not look like a driver; "
            "use --force to replace it"
        )

    staging = Path(
        tempfile.mkdtemp(prefix=f".{DRIVER_NAME}-staging-", dir=drivers_dir)
    )
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    moved_original = False
    previous_holder: Optional[Path] = None
    previous: Optional[Path] = None
    try:
        if _path_present(destination):
            # Preserve any existing folder before replacing it unless an
            # original backup is already recorded. A previous OpenVR Cardboard
            # build is backed up too so uninstall can restore it exactly.
            needs_backup = not backup
            if needs_backup:
                backup_root.mkdir(parents=True, exist_ok=True)
                candidate = backup_root / f"driver-{_timestamp()}"
                counter = 1
                while _path_present(candidate):
                    candidate = backup_root / f"driver-{_timestamp()}-{counter}"
                    counter += 1
                shutil.move(str(destination), str(candidate))
                backup = str(candidate)
                moved_original = True
            else:
                # The original driver is already safe in the backup (or this
                # is an earlier copy of our own driver). Move the previous
                # installation aside so a failed swap can be undone.
                previous_holder = Path(
                    tempfile.mkdtemp(
                        prefix=f".{DRIVER_NAME}-previous-", dir=drivers_dir
                    )
                )
                previous = previous_holder / destination.name
                destination.rename(previous)
        staging.rename(destination)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if not _path_present(destination):
            if moved_original and backup and _path_present(Path(backup)):
                shutil.move(backup, destination)
                try:
                    backup_root.rmdir()
                except OSError:
                    pass
            elif previous is not None and _path_present(previous):
                previous.rename(destination)
                if previous_holder is not None:
                    try:
                        previous_holder.rmdir()
                    except OSError:
                        pass
        raise
    if previous_holder is not None:
        shutil.rmtree(previous_holder, ignore_errors=True)
    return destination, backup


# ---------------------------------------------------------------------------
# OpenXR
# ---------------------------------------------------------------------------
def _is_openxr_runtime(path: Path) -> bool:
    """True when *path* is a self-contained copied OpenXR runtime tree."""
    return (
        path.is_dir()
        and (path / "lib" / "libopenxr_monado.so").is_file()
    )


def openxr_installed_runtime(state_path: Optional[Path] = None) -> Optional[Path]:
    """Return the app-owned stable OpenXR runtime copy when present."""
    path = Path(state_path).expanduser() if state_path else default_state_path()
    runtime = path.parent / "openxr" / OPENXR_RUNTIME_DIRNAME
    return runtime if _is_openxr_runtime(runtime) else None


def _pick_openxr_library(prefix: Path) -> Path:
    candidates = [
        prefix / "lib" / "libopenxr_monado.so",
        prefix / "bin" / "libopenxr_monado.so",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise IntegrationError(
        f"no Monado OpenXR runtime library under {prefix}"
    )


def _pick_monado_library(prefix: Path) -> Optional[Path]:
    for name in ("libmonado.so.25", "libmonado.so"):
        candidate = prefix / "lib" / name
        if candidate.is_file():
            return candidate
    matches = sorted((prefix / "lib").glob("libmonado.so.*"))
    return matches[-1] if matches else None


def _pick_openxr_runtime_entry(prefix: Path) -> Path:
    """Return the library the runtime manifest should load.

    Prefer the capture shim when it is present: it negotiates with the loader
    as a runtime wrapper and forwards to the real Monado runtime while
    installing its capture hooks. That way OpenXR applications launched
    directly (without the generated wrapper scripts or ``LD_PRELOAD``) still
    stream their frames to the phone.
    """
    shim = prefix / "lib" / "libovrc_xr_capture.so"
    if shim.is_file():
        return shim
    return _pick_openxr_library(prefix)


def _runtime_manifest(prefix: Path) -> str:
    runtime = {
        "name": "OpenVR Cardboard Monado",
        "library_path": str(_pick_openxr_runtime_entry(prefix).resolve()),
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


def _copy_openxr_runtime(source: Path, destination: Path) -> None:
    """Copy the bundled runtime to the app-owned stable location.

    The AppImage is mounted at a new temporary path on every launch, so the
    OpenXR manifest must never point into the packaged folder.  Copy the
    runtime once, like the SteamVR driver, and point all generated files at
    this stable tree instead.
    """
    if source.resolve() == destination.resolve():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}-staging-", dir=destination.parent
        )
    )
    try:
        shutil.copytree(
            source,
            staging,
            symlinks=False,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "src", "build", ".git", "__pycache__", "*.pyc"
            ),
        )
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    moved_original = False
    previous_holder: Optional[Path] = None
    previous: Optional[Path] = None
    try:
        if _path_present(destination):
            previous_holder = Path(
                tempfile.mkdtemp(
                    prefix=f".{destination.name}-previous-",
                    dir=destination.parent,
                )
            )
            previous = previous_holder / destination.name
            destination.rename(previous)
            moved_original = True
        staging.rename(destination)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if (
            moved_original
            and not _path_present(destination)
            and previous is not None
            and _path_present(previous)
        ):
            previous.rename(destination)
            if previous_holder is not None:
                try:
                    previous_holder.rmdir()
                except OSError:
                    pass
        raise
    if previous_holder is not None:
        shutil.rmtree(previous_holder, ignore_errors=True)


def _runtime_file_fingerprint(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "unreadable"


def _openxr_runtime_fingerprint(root: Path) -> Optional[dict[str, str]]:
    """Fingerprint the runtime pieces that can change between builds.

    Hashing every bundled shared library on every launch would be wasteful; the
    capture shim, Monado library/wrapper, runtime library and service binary
    are the files that are actually upgraded by this project.
    """
    if not root.is_dir():
        return None
    entries: dict[str, str] = {}
    lib = root / "lib"
    if lib.is_dir():
        try:
            candidates = sorted(lib.iterdir())
        except OSError:
            candidates = []
        for path in candidates:
            name = path.name
            if not path.is_file():
                continue
            if (
                name.startswith("libmonado")
                or name.startswith("libovrc")
                or name == "libopenxr_monado.so"
            ):
                entries[f"lib/{name}"] = _runtime_file_fingerprint(path)
    binary = root / "bin" / "monado-service"
    if binary.is_file():
        entries["bin/monado-service"] = _runtime_file_fingerprint(binary)
    return entries


def refresh_openxr_runtime(
    state_path: Optional[Path] = None,
    openxr_prefix: Optional[Path] = None,
) -> bool:
    """Refresh the app-owned stable runtime copy from the bundled prefix.

    The stable copy makes the active OpenXR registration independent of the
    AppImage mount path. When a newer build ships an updated capture shim or
    Monado compatibility wrapper, existing installations still point at the
    old copy; this refreshes the copy and regenerates our manifest/registration
    without touching backups or foreign runtimes.

    Returns ``True`` when the stable runtime was updated.
    """
    state_file = (
        Path(state_path).expanduser() if state_path else default_state_path()
    )
    state = InstallState.load(state_file)
    runtime = (
        Path(state.openxr_runtime).expanduser()
        if state.openxr_runtime
        else state_file.parent / "openxr" / OPENXR_RUNTIME_DIRNAME
    )
    if not runtime.is_dir():
        return False
    source: Optional[Path]
    if openxr_prefix is not None:
        source = Path(openxr_prefix).expanduser()
    else:
        try:
            _driver, bundled = bundled_paths()
        except Exception:
            bundled = None
        source = Path(bundled).expanduser() if bundled is not None else None
    if source is None or not source.is_dir():
        return False
    try:
        if source.resolve() == runtime.resolve():
            return False
        _pick_openxr_library(source)
    except (OSError, IntegrationError):
        return False
    source_fingerprint = _openxr_runtime_fingerprint(source)
    destination_fingerprint = _openxr_runtime_fingerprint(runtime)
    if source_fingerprint is None or source_fingerprint == destination_fingerprint:
        return False
    _copy_openxr_runtime(source, runtime)

    manifest_text = _runtime_manifest(runtime)
    manifest_candidates: list[Path] = []
    if state.openxr_manifest:
        manifest_candidates.append(Path(state.openxr_manifest).expanduser())
    default_manifest = state_file.parent / "openxr" / OPENXR_MANIFEST_NAME
    if default_manifest not in manifest_candidates:
        manifest_candidates.append(default_manifest)
    for manifest_path in manifest_candidates:
        if _path_present(manifest_path) and not _is_our_runtime_manifest(
            manifest_path
        ):
            continue
        if not _same_file_content(manifest_path, manifest_text):
            _write_replacing(manifest_path, manifest_text)
    if state.openxr_active_runtime:
        active = Path(state.openxr_active_runtime).expanduser()
        if _is_our_runtime_manifest(active) and not _same_file_content(
            active, manifest_text
        ):
            _write_replacing(active, manifest_text)
    return True


def _install_openxr(
    prefix: Path,
    config_home: Path,
    state: InstallState,
    backup_root: Path,
    view_width: int,
    view_height: int,
    remote_port: int,
    state_file: Path,
) -> tuple[str, str, str, str, str]:
    runtime_destination = (
        state_file.parent / "openxr" / OPENXR_RUNTIME_DIRNAME
    )
    _copy_openxr_runtime(prefix, runtime_destination)
    state.openxr_runtime = str(runtime_destination)
    state.save(state_file)
    manifest_text = _runtime_manifest(runtime_destination)
    # Keep the generated descriptor next to the integration record. In the
    # app's default configuration this is the same user config directory as
    # before, while custom state locations and tests stay self-contained.
    manifest_path = state_file.parent / "openxr" / OPENXR_MANIFEST_NAME
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    state.openxr_manifest = str(manifest_path)
    state.save(state_file)
    _write_replacing(manifest_path, manifest_text)

    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True, exist_ok=True)
    active_backup = state.openxr_active_backup
    if _path_present(active) and (
        active.is_symlink() or not _same_file_content(active, manifest_text)
    ):
        if not active_backup:
            active_backup = _backup_file(
                active, backup_root, "openxr-active-runtime"
            )
    state.openxr_active_runtime = str(active)
    state.openxr_active_backup = active_backup
    state.save(state_file)
    _write_replacing(active, manifest_text)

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
    if _path_present(monado) and (
        monado.is_symlink() or not _same_file_content(monado, monado_text)
    ):
        if not monado_backup:
            monado_backup = _backup_file(monado, backup_root, "monado-config")
    state.monado_config = str(monado)
    state.monado_config_backup = monado_backup
    state.save(state_file)
    _write_replacing(monado, monado_text)
    return (
        str(manifest_path),
        str(active),
        active_backup,
        str(monado),
        monado_backup,
    )


def _restore_or_remove(path: Path, backup: str) -> bool:
    """Restore *backup* over *path* (or remove our file when no backup).

    Unknown backup types and unrelated directories are left untouched instead
    of being clobbered.  Returns ``True`` when the target was changed.
    """
    backup_path = Path(backup).expanduser() if backup else None
    backup_valid = bool(
        backup_path is not None
        and _path_present(backup_path)
        and (backup_path.is_symlink() or backup_path.is_file())
    )
    if backup_path is not None and _path_present(backup_path) and not backup_valid:
        return False
    if backup_valid and backup_path is not None:
        if _path_present(path) and path.is_dir() and not path.is_symlink():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        if _path_present(path):
            _unlink_path(path)
        if backup_path.is_symlink():
            os.symlink(os.readlink(backup_path), path)
            backup_path.unlink()
        else:
            shutil.copy2(backup_path, path)
            backup_path.unlink()
        return True
    if not _path_present(path):
        return False
    if path.is_dir() and not path.is_symlink():
        return False
    _unlink_path(path)
    return True


# ---------------------------------------------------------------------------
# Actual-state detection
# ---------------------------------------------------------------------------
def _copy_state(state: InstallState) -> InstallState:
    return InstallState(
        **{item.name: getattr(state, item.name) for item in fields(state)}
    )


def _backup_entries(backup_root: Path, prefix: str) -> list[Path]:
    try:
        entries = [
            entry
            for entry in backup_root.iterdir()
            if entry.name.startswith(prefix)
        ]
    except OSError:
        return []
    # Timestamped names sort oldest first; the earliest backup is the closest
    # to the state before OpenVR Cardboard was first installed.
    return sorted(entries, key=lambda entry: entry.name)


_UNSET = object()


def _steamvr_roots_for(
    state: InstallState,
    explicit: Optional[Path | str],
    *,
    allow_global: bool,
    discovered: object = _UNSET,
) -> list[Path]:
    roots: list[Path] = []
    if state.steamvr:
        recorded = Path(state.steamvr).expanduser()
        if recorded.is_dir():
            roots.append(recorded)
    if discovered is _UNSET:
        found: Optional[Path] = None
        if explicit is not None:
            found = find_steamvr(explicit)
        elif allow_global:
            found = find_steamvr(None)
    else:
        found = cast(Optional[Path], discovered)
    if found is not None and found not in roots:
        roots.append(found)
    return roots


def _detect_managed_file(
    candidates: list[Path], is_ours
) -> tuple[Optional[Path], Optional[Path]]:
    """Return the first app-managed candidate and the first foreign file."""
    found: Optional[Path] = None
    foreign: Optional[Path] = None
    for candidate in candidates:
        if not _path_present(candidate):
            continue
        if is_ours(candidate):
            found = candidate
            break
        # A regular file (including a symlink to a file) is another app's
        # file. A directory is invalid/missing, not foreign.
        if candidate.is_file() and foreign is None:
            foreign = candidate
    return found, foreign


def _detect_state(
    state: InstallState,
    state_file: Path,
    *,
    steamvr: Optional[Path | str] = None,
    config_home: Optional[Path] = None,
    steamvr_root: object = _UNSET,
) -> InstallState:
    """Merge the recorded state with what is actually present on disk.

    This is the single actual-state detector used by setup guidance, the
    integration dialog, the CLI and uninstall. It also works when
    ``integration.json`` is missing entirely, for example after a manual
    driver copy or when only a backup survived an older installation.
    """
    state = _copy_state(state)
    state.foreign_driver = ""
    state.foreign_openxr_runtime = ""
    state.foreign_monado_config = ""

    roots = _steamvr_roots_for(
        state,
        steamvr,
        allow_global=steamvr is None,
        discovered=steamvr_root,
    )
    recorded_driver = Path(state.driver).expanduser() if state.driver else None
    if recorded_driver is not None and recorded_driver.parent.name == "drivers":
        candidate_root = recorded_driver.parent.parent
        if candidate_root.is_dir() and candidate_root not in roots:
            roots.append(candidate_root)

    # -- SteamVR driver ---------------------------------------------------
    found_driver: Optional[Path] = None
    foreign_driver: Optional[Path] = None
    missing_driver: Optional[Path] = None
    if recorded_driver is not None and _path_present(recorded_driver):
        if _is_our_driver(recorded_driver):
            found_driver = recorded_driver
        elif (
            recorded_driver.is_dir()
            and not recorded_driver.is_symlink()
            and any(recorded_driver.iterdir())
        ):
            foreign_driver = recorded_driver
        else:
            # An empty or broken directory at a recorded path is an incomplete
            # installation, not another application's driver.
            missing_driver = recorded_driver
    for root in roots:
        destination = root / "drivers" / DRIVER_NAME
        if found_driver is None and _is_our_driver(destination):
            found_driver = destination
            state.steamvr = str(root)
        elif (
            _path_present(destination)
            and not _is_our_driver(destination)
            and foreign_driver is None
        ):
            if destination.is_dir() and not destination.is_symlink() and any(
                destination.iterdir()
            ):
                foreign_driver = destination
            elif missing_driver is None:
                missing_driver = destination
    if found_driver is not None:
        state.driver = str(found_driver)
        if found_driver.parent.name == "drivers":
            candidate_root = found_driver.parent.parent
            if (candidate_root / "bin").is_dir():
                state.steamvr = str(candidate_root)
    elif foreign_driver is not None:
        state.driver = ""
    elif missing_driver is not None and not state.driver:
        state.driver = str(missing_driver)
    if foreign_driver is not None and foreign_driver != found_driver:
        state.foreign_driver = str(foreign_driver)

    # Locate driver backups even when the record was lost.
    if state.driver_backup and not _path_present(
        Path(state.driver_backup).expanduser()
    ):
        state.driver_backup = ""
    if not state.driver_backup:
        for root in roots:
            entries = _backup_entries(root / BACKUP_DIRNAME, "driver-")
            if entries:
                state.driver_backup = str(entries[0])
                break

    # -- OpenXR registration --------------------------------------------
    xdg_home = (
        Path(config_home).expanduser()
        if config_home is not None
        else default_xdg_config_home()
    )
    default_active = xdg_home / "openxr" / "1" / "active_runtime.json"
    active_candidates: list[Path] = []
    if state.openxr_active_runtime:
        active_candidates.append(
            Path(state.openxr_active_runtime).expanduser()
        )
    if default_active not in active_candidates:
        active_candidates.append(default_active)
    found_active, foreign_active = _detect_managed_file(
        active_candidates, _is_our_runtime_manifest
    )
    if found_active is not None:
        state.openxr_active_runtime = str(found_active)
    if foreign_active is not None:
        state.foreign_openxr_runtime = str(foreign_active)

    manifest_candidates: list[Path] = []
    for value in (
        state.openxr_manifest,
        str(state_file.parent / "openxr" / OPENXR_MANIFEST_NAME),
    ):
        if value:
            candidate = Path(value).expanduser()
            if candidate not in manifest_candidates:
                manifest_candidates.append(candidate)
    try:
        default_candidate = (
            default_config_dir() / "openxr" / OPENXR_MANIFEST_NAME
        )
        if default_candidate not in manifest_candidates:
            manifest_candidates.append(default_candidate)
    except Exception:  # pragma: no cover - defensive
        pass
    found_manifest, _ = _detect_managed_file(
        manifest_candidates, _is_our_runtime_manifest
    )
    if found_manifest is not None:
        state.openxr_manifest = str(found_manifest)

    runtime_candidates: list[Path] = []
    for value in (
        state.openxr_runtime,
        str(state_file.parent / "openxr" / OPENXR_RUNTIME_DIRNAME),
    ):
        if value:
            candidate = Path(value).expanduser()
            if candidate not in runtime_candidates:
                runtime_candidates.append(candidate)
    try:
        default_runtime = (
            default_config_dir() / "openxr" / OPENXR_RUNTIME_DIRNAME
        )
        if default_runtime not in runtime_candidates:
            runtime_candidates.append(default_runtime)
    except Exception:  # pragma: no cover - defensive
        pass
    found_runtime = next(
        (
            candidate
            for candidate in runtime_candidates
            if _is_openxr_runtime(candidate)
        ),
        None,
    )
    if found_runtime is not None:
        state.openxr_runtime = str(found_runtime)
    elif state.openxr_runtime and not _path_present(
        Path(state.openxr_runtime).expanduser()
    ):
        state.openxr_runtime = ""

    # -- Monado remote configuration ------------------------------------
    default_monado = xdg_home / "monado" / "config_v0.json"
    monado_candidates: list[Path] = []
    if state.monado_config:
        candidate = Path(state.monado_config).expanduser()
        if candidate not in monado_candidates:
            monado_candidates.append(candidate)
    if default_monado not in monado_candidates:
        monado_candidates.append(default_monado)
    found_monado, foreign_monado = _detect_managed_file(
        monado_candidates, _is_our_monado_config
    )
    if found_monado is not None:
        state.monado_config = str(found_monado)
    if foreign_monado is not None:
        state.foreign_monado_config = str(foreign_monado)

    # -- App-owned backups ------------------------------------------------
    backup_root = state_file.parent / "backups"
    if state.openxr_active_backup and not _path_present(
        Path(state.openxr_active_backup).expanduser()
    ):
        state.openxr_active_backup = ""
    if not state.openxr_active_backup:
        entries = _backup_entries(backup_root, "openxr-active-runtime-")
        if entries:
            state.openxr_active_backup = str(entries[0])
    if state.monado_config_backup and not _path_present(
        Path(state.monado_config_backup).expanduser()
    ):
        state.monado_config_backup = ""
    if not state.monado_config_backup:
        entries = _backup_entries(backup_root, "monado-config-")
        if entries:
            state.monado_config_backup = str(entries[0])
    return state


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
    # Recover existing backups even when the integration record was lost so a
    # reinstall never replaces an original backup with our own files.
    detected = _detect_state(
        _copy_state(state),
        state_file,
        steamvr=steamvr,
        config_home=config_home,
    )
    state.driver_backup = detected.driver_backup
    state.openxr_active_backup = detected.openxr_active_backup
    state.monado_config_backup = detected.monado_config_backup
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
        if (
            _path_present(destination)
            and not _is_our_driver(destination)
            and not force
        ):
            raise IntegrationError(
                f"{destination} exists but does not look like a driver; "
                "use --force to replace it"
            )

    prefix: Optional[Path] = None
    xdg_config_home: Optional[Path] = None
    if register_openxr:
        if openxr_prefix is None:
            raise IntegrationError("an OpenXR runtime prefix is required")
        prefix = Path(openxr_prefix)
        if not prefix.is_dir():
            raise IntegrationError(f"OpenXR runtime folder does not exist: {prefix}")
        # Validate the source runtime before touching the SteamVR driver so a
        # failed preflight leaves the existing installation untouched.
        _pick_openxr_library(prefix)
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
        )

    state.installed_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state.save(state_file)
    return state


def _remove_driver_destination(destination: Path, force: bool) -> bool:
    """Remove *destination* if it is ours (or force is set).

    Returns ``True`` when the path is gone and can receive a restored backup,
    ``False`` when a foreign folder was intentionally left untouched.
    """
    if not _path_present(destination):
        return True
    if not _is_our_driver(destination) and not force:
        return False
    if destination.is_dir() and not destination.is_symlink():
        shutil.rmtree(destination)
    else:
        _unlink_path(destination)
    return True


def _driver_backup_for(
    root: Path, state: InstallState, recorded: InstallState
) -> Optional[Path]:
    backup_root = root / BACKUP_DIRNAME
    for value in (state.driver_backup, recorded.driver_backup):
        if not value:
            continue
        candidate = Path(value).expanduser()
        if candidate.parent == backup_root and _path_present(candidate):
            return candidate
    entries = _backup_entries(backup_root, "driver-")
    return entries[0] if entries else None


def uninstall(
    state_path: Optional[Path] = None,
    force: bool = False,
    *,
    steamvr: Optional[Path | str] = None,
    config_home: Optional[Path] = None,
) -> InstallState:
    """Undo everything the integration added, restoring previous files.

    Works both from the recorded ``integration.json`` and from the files
    actually present on disk, so a manually installed driver or a lost record
    can still be cleaned up completely. Files that do not belong to OpenVR
    Cardboard are left untouched (and their backups preserved) unless *force*
    is given. Returns the actual state remaining afterwards.
    """
    state_file = (
        Path(state_path).expanduser() if state_path else default_state_path()
    )
    recorded = InstallState.load(state_file)
    state = _detect_state(
        _copy_state(recorded),
        state_file,
        steamvr=steamvr,
        config_home=config_home,
    )
    if not state.cleanup_available:
        try:
            state_file.unlink()
        except FileNotFoundError:
            pass
        return _detect_state(
            InstallState(),
            state_file,
            steamvr=steamvr,
            config_home=config_home,
        )

    # -- SteamVR driver ---------------------------------------------------
    roots = _steamvr_roots_for(state, steamvr, allow_global=steamvr is None)
    for value in (recorded.steamvr, state.steamvr):
        if value:
            candidate = Path(value).expanduser()
            if candidate.is_dir() and candidate not in roots:
                roots.append(candidate)
    for value in (recorded.driver, state.driver):
        if value:
            candidate = Path(value).expanduser()
            if candidate.parent.name == "drivers":
                root = candidate.parent.parent
                if root.is_dir() and root not in roots:
                    roots.append(root)

    destinations: list[tuple[Path, Path]] = []

    def add_destination(destination: Path, root: Path) -> None:
        pair = (destination, root)
        if pair not in destinations:
            destinations.append(pair)

    for value in (recorded.driver, state.driver):
        if value:
            candidate = Path(value).expanduser()
            add_destination(candidate, candidate.parent.parent)
    for root in roots:
        destination = root / "drivers" / DRIVER_NAME
        if _is_our_driver(destination) or _backup_entries(
            root / BACKUP_DIRNAME, "driver-"
        ):
            add_destination(destination, root)

    preserve_backup_dirs: set[Path] = set()
    backup_dirs: set[Path] = set()
    for destination, root in destinations:
        backup_dir = root / BACKUP_DIRNAME
        backup_dirs.add(backup_dir)
        backup = _driver_backup_for(root, state, recorded)
        if _path_present(destination):
            if not _remove_driver_destination(destination, force):
                preserve_backup_dirs.add(backup_dir)
                continue
        if backup is not None and _path_present(backup):
            if _path_present(destination):
                preserve_backup_dirs.add(backup_dir)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(backup), str(destination))
    for value in (recorded.driver_backup, state.driver_backup):
        if value:
            backup_dir = Path(value).expanduser().parent
            if backup_dir.name == BACKUP_DIRNAME:
                backup_dirs.add(backup_dir)
    for backup_dir in backup_dirs:
        if backup_dir in preserve_backup_dirs:
            continue
        if backup_dir.is_dir():
            try:
                backup_dir.rmdir()
            except OSError:
                pass

    # -- OpenXR / Monado --------------------------------------------------
    xdg_home = (
        Path(config_home).expanduser()
        if config_home is not None
        else default_xdg_config_home()
    )

    def add_unique_entry(
        entries: list[tuple[Path, str]], path_value: str, backup: str
    ) -> None:
        if not path_value:
            return
        path = Path(path_value).expanduser()
        for index, (existing, existing_backup) in enumerate(entries):
            if existing == path:
                if not existing_backup and backup:
                    entries[index] = (existing, backup)
                return
        entries.append((path, backup))

    active_entries: list[tuple[Path, str]] = []
    default_active = xdg_home / "openxr" / "1" / "active_runtime.json"
    add_unique_entry(
        active_entries,
        recorded.openxr_active_runtime,
        recorded.openxr_active_backup,
    )
    add_unique_entry(
        active_entries,
        state.openxr_active_runtime,
        state.openxr_active_backup,
    )
    if not state.openxr_active_runtime and state.openxr_active_backup:
        add_unique_entry(
            active_entries, str(default_active), state.openxr_active_backup
        )
    add_unique_entry(active_entries, str(default_active), "")

    def reconcile_file_entries(entries, is_managed) -> None:
        for path, backup_value in entries:
            backup_path = (
                Path(backup_value).expanduser() if backup_value else None
            )
            if not _path_present(path):
                if backup_path is not None and _path_present(backup_path):
                    _restore_or_remove(path, backup_value)
            elif is_managed(path) or force:
                _restore_or_remove(path, backup_value)
            elif (
                backup_path is not None
                and _matches_backup(path, backup_path)
                and not backup_path.is_dir()
            ):
                # The path already holds the original file again (for example
                # restored manually); only the duplicate backup remains.
                backup_path.unlink()

    reconcile_file_entries(active_entries, _is_our_runtime_manifest)

    manifest_entries: list[Path] = []

    def add_manifest(value: str) -> None:
        if not value:
            return
        candidate = Path(value).expanduser()
        if candidate not in manifest_entries:
            manifest_entries.append(candidate)

    add_manifest(recorded.openxr_manifest)
    add_manifest(state.openxr_manifest)
    add_manifest(str(state_file.parent / "openxr" / OPENXR_MANIFEST_NAME))
    try:
        add_manifest(
            str(default_config_dir() / "openxr" / OPENXR_MANIFEST_NAME)
        )
    except Exception:  # pragma: no cover - defensive
        pass
    for path in manifest_entries:
        if _path_present(path) and _is_our_runtime_manifest(path):
            _unlink_path(path)

    runtime_entries: list[Path] = []
    for value in (
        recorded.openxr_runtime,
        state.openxr_runtime,
        str(state_file.parent / "openxr" / OPENXR_RUNTIME_DIRNAME),
    ):
        if not value:
            continue
        candidate = Path(value).expanduser()
        if candidate not in runtime_entries:
            runtime_entries.append(candidate)
    try:
        default_runtime = (
            default_config_dir() / "openxr" / OPENXR_RUNTIME_DIRNAME
        )
        if default_runtime not in runtime_entries:
            runtime_entries.append(default_runtime)
    except Exception:  # pragma: no cover - defensive
        pass
    for path in runtime_entries:
        if not _path_present(path):
            continue
        if path.is_dir() and not path.is_symlink():
            if _is_openxr_runtime(path) or force:
                shutil.rmtree(path)
        elif force or path.is_file() or path.is_symlink():
            _unlink_path(path)

    monado_entries: list[tuple[Path, str]] = []
    default_monado = xdg_home / "monado" / "config_v0.json"
    add_unique_entry(
        monado_entries, recorded.monado_config, recorded.monado_config_backup
    )
    add_unique_entry(
        monado_entries, state.monado_config, state.monado_config_backup
    )
    if not state.monado_config and state.monado_config_backup:
        add_unique_entry(
            monado_entries, str(default_monado), state.monado_config_backup
        )
    add_unique_entry(monado_entries, str(default_monado), "")
    reconcile_file_entries(monado_entries, _is_our_monado_config)

    # Remove the app-owned backup directory (only when empty after restores).
    backups = state_file.parent / "backups"
    if backups.is_dir():
        try:
            backups.rmdir()
        except OSError:
            pass
    cleanup_dirs = {state_file.parent / "openxr"}
    try:
        cleanup_dirs.add(default_config_dir() / "openxr")
    except Exception:  # pragma: no cover - defensive
        pass
    for directory in cleanup_dirs:
        try:
            directory.rmdir()
        except OSError:
            pass
    try:
        state_file.unlink()
    except FileNotFoundError:
        pass
    return _detect_state(
        InstallState(),
        state_file,
        steamvr=steamvr,
        config_home=config_home,
    )


def status(
    state_path: Optional[Path] = None,
    *,
    steamvr: Optional[Path | str] = None,
    config_home: Optional[Path] = None,
) -> InstallState:
    """Return recorded state merged with the actual on-disk installation."""
    path = Path(state_path).expanduser() if state_path else default_state_path()
    state = InstallState.load(path)
    return _detect_state(
        state, path, steamvr=steamvr, config_home=config_home
    )


def status_and_steamvr(
    state_path: Optional[Path] = None,
    *,
    steamvr: Optional[Path | str] = None,
    config_home: Optional[Path] = None,
) -> tuple[InstallState, Optional[Path]]:
    """Return :func:`status` together with the SteamVR root it discovered."""
    path = Path(state_path).expanduser() if state_path else default_state_path()
    state = InstallState.load(path)
    discovered = find_steamvr(steamvr)
    detected = _detect_state(
        state,
        path,
        steamvr=steamvr,
        config_home=config_home,
        steamvr_root=discovered,
    )
    return detected, discovered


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
    if sys.platform.startswith("linux"):
        # A source checkout run after the packaged app installed the
        # integration can reuse the stable app-owned runtime copy too.
        installed_runtime = openxr_installed_runtime()
        if installed_runtime is not None:
            openxr_candidates.append(installed_runtime)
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
            if _is_openxr_runtime(path)
        ),
        None,
    )
    return driver, openxr
