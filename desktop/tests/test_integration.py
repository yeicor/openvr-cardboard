import json
import sys
from pathlib import Path

import pytest

from openvrcardboard.integration import (
    InstallState,
    IntegrationError,
    install,
    library_name,
    platform_dir,
    status,
    uninstall,
)


def _make_driver(root: Path, version: str = "new") -> Path:
    driver = root / "driver"
    binary = driver / "bin" / platform_dir() / library_name()
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(f"binary-{version}".encode())
    (driver / "driver.vrdrivermanifest").write_text(
        json.dumps({"name": "openvrcardboard", "version": version}),
        encoding="utf-8",
    )
    return driver


def _make_steamvr(root: Path) -> Path:
    steamvr = root / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin").mkdir(parents=True)
    return steamvr


def _make_openxr(root: Path) -> Path:
    prefix = root / "openxr"
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    (prefix / "lib" / "libopenxr_monado.so").write_bytes(b"runtime")
    (prefix / "lib" / "libmonado.so.25").write_bytes(b"monado")
    return prefix


def test_install_and_uninstall_restore_every_file(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    previous_driver = steamvr / "drivers" / "openvrcardboard"
    previous_driver.mkdir()
    (previous_driver / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )

    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True)
    active.write_text('{"runtime": "previous"}', encoding="utf-8")
    monado = config_home / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True)
    monado.write_text('{"active": "other", "keep": true}', encoding="utf-8")

    state_path = tmp_path / "app" / "integration.json"
    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        openxr_prefix=_make_openxr(tmp_path),
        state_path=state_path,
        config_home=config_home,
        remote_port=4444,
        view_width=2000,
        view_height=1000,
    )

    assert state.driver == str(steamvr / "drivers" / "openvrcardboard")
    assert Path(state.driver, "bin", platform_dir(), library_name()).read_bytes() == b"binary-new"
    assert Path(state.driver_backup).parent == steamvr / ".openvrcardboard-backups"
    assert Path(state.driver_backup).is_dir()
    assert status(state_path).installed
    runtime = json.loads(active.read_text(encoding="utf-8"))
    assert runtime["runtime"]["name"] == "OpenVR Cardboard Monado"
    assert runtime["runtime"]["library_path"].endswith("libopenxr_monado.so")
    monado_payload = json.loads(monado.read_text(encoding="utf-8"))
    assert monado_payload["active"] == "remote"
    assert monado_payload["keep"] is True
    assert monado_payload["remote"]["port"] == 4444
    assert monado_payload["remote"]["w_pixels"] == 2000

    # A second install must keep the original backups instead of treating our
    # own files as user data.
    state = install(
        driver_source=_make_driver(tmp_path, version="newer"),
        steamvr=steamvr,
        openxr_prefix=_make_openxr(tmp_path),
        state_path=state_path,
        config_home=config_home,
        remote_port=4444,
        view_width=2000,
        view_height=1000,
    )
    assert Path(state.driver_backup).is_dir()

    uninstall(state_path=state_path)
    assert not state_path.exists()
    assert previous_driver.is_dir()
    assert not (
        previous_driver / "bin" / platform_dir() / library_name()
    ).exists()
    assert (previous_driver / "driver.vrdrivermanifest").read_text() == '{"name": "previous"}'
    assert active.read_text(encoding="utf-8") == '{"runtime": "previous"}'
    assert monado.read_text(encoding="utf-8") == '{"active": "other", "keep": true}'
    assert not (state_path.parent / "backups").exists()
    assert not (steamvr / ".openvrcardboard-backups").exists()


def test_install_and_uninstall_openxr_without_steamvr_or_driver(tmp_path):
    config_home = tmp_path / "config"
    state_path = tmp_path / "state" / "integration.json"
    state = install(
        driver_source=None,
        openxr_prefix=_make_openxr(tmp_path),
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    assert state.driver == ""
    assert state.steamvr == ""
    active = config_home / "openxr" / "1" / "active_runtime.json"
    assert active.is_file()
    assert Path(state.openxr_active_runtime) == active
    assert state.openxr_manifest and Path(state.openxr_manifest).is_file()
    assert (config_home / "monado" / "config_v0.json").is_file()
    assert status(state_path).installed

    uninstall(state_path=state_path)
    assert not active.exists()
    assert not state.openxr_manifest or not Path(state.openxr_manifest).exists()
    assert not state_path.exists()


def test_install_rejects_foreign_driver_without_force(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    foreign = steamvr / "drivers" / "openvrcardboard"
    foreign.mkdir()
    (foreign / "important.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(IntegrationError):
        install(
            driver_source=_make_driver(tmp_path),
            steamvr=steamvr,
            register_openxr=False,
            state_path=tmp_path / "state.json",
        )
    assert (foreign / "important.txt").read_text(encoding="utf-8") == "keep me"


def test_state_roundtrip_ignores_unknown_keys(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps({"driver": "/tmp/driver", "future": 1}), encoding="utf-8"
    )
    state = InstallState.load(path)
    assert state.driver == "/tmp/driver"
    state.save(path)
    assert json.loads(path.read_text())["driver"] == "/tmp/driver"


def test_install_preflights_openxr_before_touching_driver(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    previous_driver = steamvr / "drivers" / "openvrcardboard"
    previous_driver.mkdir()
    (previous_driver / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )
    driver_source = _make_driver(tmp_path)
    state_path = tmp_path / "app" / "integration.json"

    with pytest.raises(IntegrationError, match="does not exist"):
        install(
            driver_source=driver_source,
            steamvr=steamvr,
            openxr_prefix=tmp_path / "missing-openxr",
            state_path=state_path,
            config_home=tmp_path / "config",
        )

    missing_library = tmp_path / "empty-openxr"
    (missing_library / "lib").mkdir(parents=True)
    with pytest.raises(IntegrationError, match="no Monado OpenXR runtime library"):
        install(
            driver_source=driver_source,
            steamvr=steamvr,
            openxr_prefix=missing_library,
            state_path=state_path,
            config_home=tmp_path / "config",
        )

    assert (
        previous_driver / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "previous"}'
    assert not (steamvr / ".openvrcardboard-backups").exists()
    assert not state_path.exists()


def test_install_persists_progress_when_openxr_write_fails_and_uninstall_recovers(
    tmp_path, monkeypatch
):
    steamvr = _make_steamvr(tmp_path)
    previous_driver = steamvr / "drivers" / "openvrcardboard"
    previous_driver.mkdir()
    (previous_driver / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )
    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True)
    active.write_text('{"runtime": "previous"}', encoding="utf-8")
    monado = config_home / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True)
    monado.write_text('{"active": "other", "keep": true}', encoding="utf-8")
    state_path = tmp_path / "app" / "integration.json"
    driver_source = _make_driver(tmp_path)
    openxr_prefix = _make_openxr(tmp_path)

    original_write_text = Path.write_text

    def failing_write_text(self, data, *args, **kwargs):
        if self == active:
            raise OSError("disk full")
        return original_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_write_text)

    with pytest.raises(OSError, match="disk full"):
        install(
            driver_source=driver_source,
            steamvr=steamvr,
            openxr_prefix=openxr_prefix,
            state_path=state_path,
            config_home=config_home,
        )

    recorded = status(state_path)
    assert recorded.driver == str(previous_driver)
    assert recorded.driver_backup
    assert Path(recorded.driver_backup).is_dir()
    assert recorded.openxr_manifest
    assert Path(recorded.openxr_manifest).is_file()
    assert recorded.openxr_active_runtime == str(active)
    assert recorded.openxr_active_backup
    assert Path(recorded.openxr_active_backup).is_file()
    assert active.read_text(encoding="utf-8") == '{"runtime": "previous"}'
    assert monado.read_text(encoding="utf-8") == '{"active": "other", "keep": true}'

    uninstall(state_path=state_path)

    assert not state_path.exists()
    assert (
        previous_driver / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "previous"}'
    assert not (previous_driver / "bin").exists()
    assert active.read_text(encoding="utf-8") == '{"runtime": "previous"}'
    assert monado.read_text(encoding="utf-8") == '{"active": "other", "keep": true}'
    assert not Path(recorded.openxr_manifest).exists()
    assert not (state_path.parent / "backups").exists()
    assert not (steamvr / ".openvrcardboard-backups").exists()


def test_reinstall_driver_copy_failure_preserves_existing_installation(
    tmp_path, monkeypatch
):
    from openvrcardboard import integration

    steamvr = _make_steamvr(tmp_path)
    previous_driver = steamvr / "drivers" / "openvrcardboard"
    previous_driver.mkdir()
    (previous_driver / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )
    state_path = tmp_path / "app" / "integration.json"
    first = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )
    assert first.driver_backup

    def failing_copytree(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(integration.shutil, "copytree", failing_copytree)
    with pytest.raises(OSError, match="disk full"):
        install(
            driver_source=_make_driver(tmp_path, version="newer"),
            steamvr=steamvr,
            register_openxr=False,
            state_path=state_path,
        )

    manifest = steamvr / "drivers" / "openvrcardboard" / "driver.vrdrivermanifest"
    assert json.loads(manifest.read_text(encoding="utf-8"))["version"] == "new"
    assert Path(first.driver_backup).is_dir()
    assert status(state_path).driver_backup == first.driver_backup

    uninstall(state_path=state_path)
    assert (
        previous_driver / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "previous"}'
    assert not (previous_driver / "bin").exists()


linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux SteamVR compatibility"
)


def _make_steamvr_install(root: Path) -> Path:
    steamvr = root / "Steam" / "steamapps" / "common" / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin" / "linux64").mkdir(parents=True)
    (root / "Steam" / "config").mkdir(parents=True)
    return steamvr


@linux_only
def test_linux_compat_patches_launcher_and_settings_and_restores(tmp_path):
    steamvr = _make_steamvr_install(tmp_path)
    launcher = steamvr / "bin" / "linux64" / "vrcompositor-launcher.sh"
    original_launcher = (
        "#!/bin/bash\n"
        "export SDL_VIDEODRIVER=x11\n"
        'log exec "$ROOT/vrcompositor-launcher" "$@"\n'
    )
    launcher.write_text(original_launcher, encoding="utf-8")
    launcher.chmod(0o755)
    settings = tmp_path / "Steam" / "config" / "steamvr.vrsettings"
    original_settings = json.dumps(
        {"steamvr": {"installID": "keep-me"}, "other": {"keep": True}},
        indent=3,
    ) + "\n"
    settings.write_text(original_settings, encoding="utf-8")
    state_path = tmp_path / "app" / "integration.json"

    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )

    patched_launcher = launcher.read_text(encoding="utf-8")
    marker = "unset GAMESCOPE_WAYLAND_DISPLAY WAYLAND_DISPLAY"
    assert patched_launcher.count(marker) == 1
    assert patched_launcher.index(marker) > patched_launcher.index(
        "export SDL_VIDEODRIVER=x11"
    )
    assert launcher.stat().st_mode & 0o777 == 0o755
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload["direct_mode"]["enable"] is False
    assert payload["steamvr"]["allowFallbackMirrorWindowLinux"] is True
    assert "disableLinuxWaitForPresent" not in payload["steamvr"]
    assert payload["steamvr"]["installID"] == "keep-me"
    assert payload["other"] == {"keep": True}
    assert state.steamvr_launcher == str(launcher)
    assert Path(state.steamvr_launcher_backup).is_file()
    assert state.steamvr_settings == str(settings)
    assert Path(state.steamvr_settings_backup).read_text(
        encoding="utf-8"
    ) == original_settings
    backup_dir = steamvr / ".openvrcardboard-backups"
    assert Path(state.steamvr_launcher_backup).parent == backup_dir
    assert Path(state.steamvr_settings_backup).parent == state_path.parent / "backups"

    # Reinstalling is idempotent and keeps the original backups.
    second = install(
        driver_source=_make_driver(tmp_path, version="newer"),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )
    assert launcher.read_text(encoding="utf-8") == patched_launcher
    assert second.steamvr_launcher_backup == state.steamvr_launcher_backup
    assert second.steamvr_settings_backup == state.steamvr_settings_backup

    uninstall(state_path=state_path)

    assert launcher.read_text(encoding="utf-8") == original_launcher
    assert launcher.stat().st_mode & 0o777 == 0o755
    assert settings.read_text(encoding="utf-8") == original_settings
    assert not Path(state.steamvr_launcher_backup).exists()
    assert not Path(state.steamvr_settings_backup).exists()
    assert not backup_dir.exists()
    assert not (state_path.parent / "backups").exists()


@linux_only
def test_linux_compat_creates_settings_when_missing_and_removes_it(tmp_path):
    steamvr = _make_steamvr_install(tmp_path)
    settings = tmp_path / "Steam" / "config" / "steamvr.vrsettings"
    state_path = tmp_path / "app" / "integration.json"

    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )

    assert settings.is_file()
    assert state.steamvr_settings == str(settings)
    assert state.steamvr_settings_backup == ""
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload == {
        "direct_mode": {"enable": False},
        "steamvr": {"allowFallbackMirrorWindowLinux": True},
    }

    uninstall(state_path=state_path)
    assert not settings.exists()


@linux_only
def test_linux_compat_patches_known_vrcompositor_and_restores_it(
    tmp_path, monkeypatch
):
    import hashlib

    from openvrcardboard import integration

    steamvr = _make_steamvr_install(tmp_path)
    compositor = steamvr / "bin" / "linux64" / "vrcompositor"
    original = bytearray(0x1ECBC0)
    patched = bytearray(original)
    for offset, before, after in integration.VRCOMPOSITOR_PATCHES:
        original[offset : offset + len(before)] = before
        patched[offset : offset + len(before)] = after
    original_bytes = bytes(original)
    patched_bytes = bytes(patched)
    monkeypatch.setattr(
        integration,
        "VRCOMPOSITOR_ORIGINAL_SHA256",
        hashlib.sha256(original_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        integration,
        "VRCOMPOSITOR_PATCHED_SHA256",
        hashlib.sha256(patched_bytes).hexdigest(),
    )
    compositor.write_bytes(original_bytes)
    compositor.chmod(0o755)
    state_path = tmp_path / "app" / "integration.json"

    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )

    assert compositor.read_bytes() == patched_bytes
    assert compositor.stat().st_mode & 0o777 == 0o755
    assert state.steamvr_compositor == str(compositor)
    assert Path(state.steamvr_compositor_backup).read_bytes() == original_bytes

    uninstall(state_path=state_path)

    assert compositor.read_bytes() == original_bytes
    assert compositor.stat().st_mode & 0o777 == 0o755
    assert not Path(state.steamvr_compositor_backup).exists()
    assert not (steamvr / ".openvrcardboard-backups").exists()


@linux_only
def test_linux_compat_leaves_unknown_vrcompositor_untouched(tmp_path, monkeypatch):
    import hashlib

    from openvrcardboard import integration

    steamvr = _make_steamvr_install(tmp_path)
    compositor = steamvr / "bin" / "linux64" / "vrcompositor"
    unknown = b"future steamvr binary"
    monkeypatch.setattr(
        integration,
        "VRCOMPOSITOR_ORIGINAL_SHA256",
        hashlib.sha256(b"different original").hexdigest(),
    )
    monkeypatch.setattr(
        integration,
        "VRCOMPOSITOR_PATCHED_SHA256",
        hashlib.sha256(b"different patched").hexdigest(),
    )
    compositor.write_bytes(unknown)
    state_path = tmp_path / "app" / "integration.json"

    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )

    assert compositor.read_bytes() == unknown
    assert state.steamvr_compositor == ""
    assert state.steamvr_compositor_backup == ""


@linux_only
def test_linux_compat_ignores_malformed_settings(tmp_path):
    steamvr = _make_steamvr_install(tmp_path)
    settings = tmp_path / "Steam" / "config" / "steamvr.vrsettings"
    settings.write_text("{not json", encoding="utf-8")
    state_path = tmp_path / "app" / "integration.json"

    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )

    assert settings.read_text(encoding="utf-8") == "{not json"
    assert state.steamvr_settings == ""
    assert state.steamvr_settings_backup == ""
