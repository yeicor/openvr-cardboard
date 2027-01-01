import json
import os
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


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("OPENVRCARDBOARD_CONFIG_DIR", str(tmp_path / "app-config"))
    monkeypatch.delenv("OPENVRCARDBOARD_INTEGRATION_STATE", raising=False)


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
        '{"name": "openvrcardboard", "version": "previous"}', encoding="utf-8"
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
        force=True,
    )

    assert state.driver == str(steamvr / "drivers" / "openvrcardboard")
    assert Path(state.driver, "bin", platform_dir(), library_name()).read_bytes() == b"binary-new"
    assert Path(state.driver_backup).parent == steamvr / ".openvrcardboard-backups"
    assert Path(state.driver_backup).is_dir()
    assert status(state_path).installed
    runtime_tree = state_path.parent / "openxr" / "runtime"
    assert state.openxr_runtime == str(runtime_tree)
    assert (runtime_tree / "lib" / "libopenxr_monado.so").is_file()
    assert (runtime_tree / "lib" / "libmonado.so.25").is_file()
    manifest = json.loads(Path(state.openxr_manifest).read_text(encoding="utf-8"))
    library_path = Path(manifest["runtime"]["library_path"])
    assert library_path == runtime_tree / "lib" / "libopenxr_monado.so"
    assert Path(manifest["runtime"]["MND_libmonado_path"]) == (
        runtime_tree / "lib" / "libmonado.so.25"
    )
    runtime = json.loads(active.read_text(encoding="utf-8"))
    assert runtime["runtime"]["name"] == "OpenVR Cardboard Monado"
    assert runtime["runtime"]["library_path"].endswith("libopenxr_monado.so")
    # The stable copy is used even when the original bundle disappears, as it
    # does when an AppImage mount is replaced.
    import shutil

    shutil.rmtree(tmp_path / "openxr")
    assert status(state_path).openxr_runtime_present
    assert Path(state.openxr_runtime, "lib", "libopenxr_monado.so").is_file()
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
    assert (previous_driver / "driver.vrdrivermanifest").read_text() == '{"name": "openvrcardboard", "version": "previous"}'
    assert active.read_text(encoding="utf-8") == '{"runtime": "previous"}'
    assert monado.read_text(encoding="utf-8") == '{"active": "other", "keep": true}'
    assert not (state_path.parent / "backups").exists()
    assert not (steamvr / ".openvrcardboard-backups").exists()
    assert not (state_path.parent / "openxr").exists()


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
    assert Path(state.openxr_runtime, "lib", "libopenxr_monado.so").is_file()
    assert (config_home / "monado" / "config_v0.json").is_file()
    assert status(state_path).installed
    assert status(state_path).openxr_runtime_present

    uninstall(state_path=state_path)
    assert not active.exists()
    assert not state.openxr_manifest or not Path(state.openxr_manifest).exists()
    assert not Path(state.openxr_runtime).exists()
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


def test_state_save_preserves_unrelated_temp_file(tmp_path):
    path = tmp_path / "state.json"
    stale = tmp_path / "state.json.tmp"
    stale.write_text("keep me", encoding="utf-8")
    state = InstallState(driver="/tmp/driver")
    state.save(path)
    assert stale.read_text(encoding="utf-8") == "keep me"
    assert json.loads(path.read_text(encoding="utf-8"))["driver"] == "/tmp/driver"


def test_install_preflights_openxr_before_touching_driver(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    previous_driver = steamvr / "drivers" / "openvrcardboard"
    previous_driver.mkdir()
    (previous_driver / "driver.vrdrivermanifest").write_text(
        '{"name": "openvrcardboard", "version": "previous"}', encoding="utf-8"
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
            force=True,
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
            force=True,
        )

    assert (
        previous_driver / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "openvrcardboard", "version": "previous"}'
    assert not (steamvr / ".openvrcardboard-backups").exists()
    assert not state_path.exists()


def test_install_persists_progress_when_openxr_write_fails_and_uninstall_recovers(
    tmp_path, monkeypatch
):
    steamvr = _make_steamvr(tmp_path)
    previous_driver = steamvr / "drivers" / "openvrcardboard"
    previous_driver.mkdir()
    (previous_driver / "driver.vrdrivermanifest").write_text(
        '{"name": "openvrcardboard", "version": "previous"}', encoding="utf-8"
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
        if self == active or (
            self.parent == active.parent
            and self.name.startswith(f".{active.name}.")
        ):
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
            force=True,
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
    ).read_text(encoding="utf-8") == '{"name": "openvrcardboard", "version": "previous"}'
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
        '{"name": "openvrcardboard", "version": "previous"}', encoding="utf-8"
    )
    state_path = tmp_path / "app" / "integration.json"
    first = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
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
    ).read_text(encoding="utf-8") == '{"name": "openvrcardboard", "version": "previous"}'
    assert not (previous_driver / "bin").exists()


def test_actual_state_detects_manual_install_and_cleans_up_without_record(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    driver = steamvr / "drivers" / "openvrcardboard"
    (driver / "bin" / platform_dir()).mkdir(parents=True)
    (driver / "bin" / platform_dir() / library_name()).write_bytes(b"manual")
    (driver / "driver.vrdrivermanifest").write_text(
        '{"name": "openvrcardboard"}', encoding="utf-8"
    )
    config_home = tmp_path / "config"
    state_path = tmp_path / "state" / "integration.json"

    active = config_home / "openxr" / "1" / "active_runtime.json"
    with pytest.raises(IntegrationError):
        install(
            driver_source=None,
            openxr_prefix=tmp_path / "missing",
            install_driver=False,
            register_openxr=True,
            state_path=state_path,
            config_home=config_home,
        )
    assert not active.exists()
    from openvrcardboard import integration

    manifest = state_path.parent / "openxr" / integration.OPENXR_MANIFEST_NAME
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '{"runtime": {"name": "OpenVR Cardboard Monado", '
        '"library_path": "/tmp/libopenxr_monado.so"}}',
        encoding="utf-8",
    )
    active.parent.mkdir(parents=True, exist_ok=True)
    active.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
    monado = config_home / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True, exist_ok=True)
    monado.write_text(
        '{"active": "remote", "remote": {"version": 0, "port": 4242, '
        '"view_count": 2, "w_pixels": 2400, "h_pixels": 1080, '
        '"w_meters": 0.13, "h_meters": 0.07}}',
        encoding="utf-8",
    )

    state = status(state_path, steamvr=steamvr, config_home=config_home)
    assert state.driver_present
    assert state.driver == str(driver)
    assert state.openxr_registered
    assert state.monado_configured
    assert state.installed
    assert state.cleanup_available

    remaining = uninstall(
        state_path=state_path, steamvr=steamvr, config_home=config_home
    )
    assert not remaining.installed
    assert not remaining.cleanup_available
    assert not driver.exists()
    assert not active.exists()
    assert not manifest.exists()
    assert not monado.exists()
    assert not state_path.exists()


def test_foreign_monado_config_with_overflowing_numbers_is_ignored(tmp_path):
    from openvrcardboard.integration import _is_our_monado_config

    config = tmp_path / "config_v0.json"
    huge = "1" + "0" * 400
    config.write_text(
        '{"active": "remote", "remote": {"view_count": 2, '
        f'"w_meters": {huge}, "h_meters": 0.07}}}}',
        encoding="utf-8",
    )
    assert not _is_our_monado_config(config)
    config.write_text(
        '{"active": "remote", "remote": {"view_count": 1e400, '
        '"w_meters": 0.13, "h_meters": 0.07}}',
        encoding="utf-8",
    )
    assert not _is_our_monado_config(config)


def test_actual_state_detects_foreign_files_without_touching_them(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    foreign_driver = steamvr / "drivers" / "openvrcardboard"
    foreign_driver.mkdir()
    (foreign_driver / "keep.txt").write_text("driver", encoding="utf-8")
    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True)
    active.write_text('{"runtime": {"name": "SteamVR"}}', encoding="utf-8")
    monado = config_home / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True)
    monado.write_text('{"active": "other"}', encoding="utf-8")
    state_path = tmp_path / "state" / "integration.json"

    state = status(state_path, steamvr=steamvr, config_home=config_home)
    assert not state.installed
    assert not state.cleanup_available
    assert state.foreign_driver == str(foreign_driver)
    assert state.foreign_openxr_runtime == str(active)
    assert state.foreign_monado_config == str(monado)

    remaining = uninstall(
        state_path=state_path, steamvr=steamvr, config_home=config_home
    )
    assert not remaining.cleanup_available
    assert (foreign_driver / "keep.txt").read_text(encoding="utf-8") == "driver"
    assert active.read_text(encoding="utf-8") == '{"runtime": {"name": "SteamVR"}}'
    assert monado.read_text(encoding="utf-8") == '{"active": "other"}'


def test_backup_only_state_is_cleaned_up_and_restores_original(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    previous = steamvr / "drivers" / "openvrcardboard"
    previous.mkdir()
    (previous / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )
    state_path = tmp_path / "state" / "integration.json"
    install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
    )
    # Simulate a lost record and an interrupted installation that only left the
    # backup behind.
    installed = steamvr / "drivers" / "openvrcardboard"
    for child in sorted(installed.rglob("*"), reverse=True):
        child.unlink() if child.is_file() else child.rmdir()
    installed.rmdir()
    state_path.unlink()

    state = status(state_path, steamvr=steamvr)
    assert not state.installed
    assert state.driver_backup_present
    assert state.cleanup_available

    remaining = uninstall(state_path=state_path, steamvr=steamvr)
    assert not remaining.cleanup_available
    assert remaining.foreign_driver == str(previous)
    assert (
        previous / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "previous"}'
    assert not (steamvr / ".openvrcardboard-backups").exists()


def test_uninstall_preserves_foreign_conflict_then_force_restores_backup(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    previous = steamvr / "drivers" / "openvrcardboard"
    previous.mkdir()
    (previous / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )
    state_path = tmp_path / "state" / "integration.json"
    install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
    )
    installed = steamvr / "drivers" / "openvrcardboard"
    for child in sorted(installed.rglob("*"), reverse=True):
        child.unlink() if child.is_file() else child.rmdir()
    installed.rmdir()
    installed.mkdir()
    (installed / "keep.txt").write_text("other app", encoding="utf-8")

    state = status(state_path, steamvr=steamvr)
    assert state.foreign_driver == str(installed)
    assert not state.installed
    assert state.driver_backup_present
    assert state.cleanup_available

    remaining = uninstall(state_path=state_path, steamvr=steamvr)
    assert remaining.cleanup_available
    assert remaining.foreign_driver == str(installed)
    assert (installed / "keep.txt").read_text(encoding="utf-8") == "other app"
    assert remaining.driver_backup_present

    remaining = uninstall(state_path=state_path, force=True, steamvr=steamvr)
    assert not remaining.cleanup_available
    assert not (installed / "keep.txt").exists()
    assert remaining.foreign_driver == str(installed)
    assert (
        installed / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "previous"}'
    assert not (steamvr / ".openvrcardboard-backups").exists()


def test_openxr_symlink_registration_is_backed_up_and_restored(tmp_path):
    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True)
    target = tmp_path / "steamvr_runtime.json"
    target.write_text('{"runtime": {"name": "SteamVR"}}', encoding="utf-8")
    active.symlink_to(target)
    state_path = tmp_path / "state" / "integration.json"

    install(
        driver_source=None,
        openxr_prefix=_make_openxr(tmp_path),
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    assert active.is_file() and not active.is_symlink()
    state = status(state_path, config_home=config_home)
    assert state.openxr_registered
    assert state.openxr_active_backup_present
    backup = Path(state.openxr_active_backup)
    assert backup.is_symlink()
    assert os.path.samefile(backup, target)

    uninstall(state_path=state_path, config_home=config_home)
    assert active.is_symlink()
    assert os.path.samefile(active, target)
    assert target.read_text(encoding="utf-8") == '{"runtime": {"name": "SteamVR"}}'
    assert not backup.exists()


def test_openxr_symlink_with_matching_content_is_still_backed_up(
    tmp_path, monkeypatch
):
    import openvrcardboard.integration as integration_module

    manifest_text = '{"runtime": {"name": "OpenVR Cardboard Monado"}}\n'
    monkeypatch.setattr(
        integration_module, "_runtime_manifest", lambda prefix: manifest_text
    )
    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True)
    target = tmp_path / "steamvr_runtime.json"
    target.write_text(manifest_text, encoding="utf-8")
    active.symlink_to(target)
    state_path = tmp_path / "state" / "integration.json"

    install(
        driver_source=None,
        openxr_prefix=_make_openxr(tmp_path),
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    assert active.is_file() and not active.is_symlink()
    state = status(state_path, config_home=config_home)
    backup = Path(state.openxr_active_backup)
    assert backup.is_symlink()
    assert os.path.samefile(backup, target)

    uninstall(state_path=state_path, config_home=config_home)
    assert active.is_symlink()
    assert os.path.samefile(active, target)
    assert not backup.exists()


def test_write_replacing_is_atomic_and_keeps_symlinks_on_failure(
    tmp_path, monkeypatch
):
    import openvrcardboard.integration as integration_module

    target = tmp_path / "target.json"
    target.write_text("original", encoding="utf-8")
    link = tmp_path / "active.json"
    link.symlink_to(target)

    def fail_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(integration_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        integration_module._write_replacing(link, "new")
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "original"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "active.json",
        "target.json",
    ]


def test_reinstall_after_lost_record_keeps_original_backup(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    previous = steamvr / "drivers" / "openvrcardboard"
    previous.mkdir()
    (previous / "driver.vrdrivermanifest").write_text(
        '{"name": "previous"}', encoding="utf-8"
    )
    state_path = tmp_path / "state" / "integration.json"
    install(
        driver_source=_make_driver(tmp_path, version="new"),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
    )
    state_path.unlink()

    install(
        driver_source=_make_driver(tmp_path, version="newer"),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )
    backups = list((steamvr / ".openvrcardboard-backups").iterdir())
    assert len(backups) == 1
    state = status(state_path, steamvr=steamvr)
    assert state.driver_backup == str(backups[0])

    remaining = uninstall(state_path=state_path, steamvr=steamvr)
    assert not remaining.cleanup_available
    assert (
        previous / "driver.vrdrivermanifest"
    ).read_text(encoding="utf-8") == '{"name": "previous"}'


def test_uninstall_force_replaces_conflicting_openxr_and_monado_files(tmp_path):
    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.parent.mkdir(parents=True)
    active.write_text('{"runtime": {"name": "SteamVR"}}', encoding="utf-8")
    monado = config_home / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True)
    monado.write_text('{"active": "other", "keep": true}', encoding="utf-8")
    state_path = tmp_path / "state" / "integration.json"

    install(
        driver_source=None,
        openxr_prefix=_make_openxr(tmp_path),
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    active.write_text(
        '{"runtime": {"name": "OtherRuntime"}}', encoding="utf-8"
    )
    monado.write_text('{"active": "other2"}', encoding="utf-8")

    remaining = uninstall(state_path=state_path, config_home=config_home)
    assert remaining.cleanup_available
    assert remaining.foreign_openxr_runtime == str(active)
    assert remaining.foreign_monado_config == str(monado)
    assert active.read_text(encoding="utf-8") == (
        '{"runtime": {"name": "OtherRuntime"}}'
    )
    assert monado.read_text(encoding="utf-8") == '{"active": "other2"}'
    assert (state_path.parent / "backups").is_dir()

    remaining = uninstall(
        state_path=state_path, force=True, config_home=config_home
    )
    assert not remaining.cleanup_available
    assert active.read_text(encoding="utf-8") == (
        '{"runtime": {"name": "SteamVR"}}'
    )
    assert monado.read_text(encoding="utf-8") == (
        '{"active": "other", "keep": true}'
    )
    assert not (state_path.parent / "backups").exists()


def test_orphaned_openxr_manifest_is_detected_and_cleaned_up(tmp_path):
    state_path = tmp_path / "state" / "integration.json"
    manifest = (
        state_path.parent / "openxr" / "openvrcardboard_runtime.json"
    )
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '{"runtime": {"name": "OpenVR Cardboard Monado"}}', encoding="utf-8"
    )
    config_home = tmp_path / "config"

    state = status(state_path, config_home=config_home)
    assert not state.installed
    assert state.openxr_manifest_present
    assert state.cleanup_available

    remaining = uninstall(state_path=state_path, config_home=config_home)
    assert not remaining.cleanup_available
    assert not manifest.exists()


def test_directory_at_runtime_path_is_missing_not_foreign(tmp_path):
    config_home = tmp_path / "config"
    active = config_home / "openxr" / "1" / "active_runtime.json"
    active.mkdir(parents=True)
    state_path = tmp_path / "state" / "integration.json"
    state = status(state_path, config_home=config_home)
    assert not state.openxr_registered
    assert not state.foreign_openxr_runtime
    assert not state.installed
    assert not state.cleanup_available
    uninstall(state_path=state_path, config_home=config_home)
    assert active.is_dir()


def _make_full_openxr(root: Path, marker: bytes = b"v1") -> Path:
    prefix = root / "openxr-source"
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    (prefix / "lib" / "libopenxr_monado.so").write_bytes(b"runtime" + marker)
    (prefix / "lib" / "libmonado.so.25").write_bytes(b"wrapper" + marker)
    (prefix / "lib" / "libmonado-real.so.25").write_bytes(b"real" + marker)
    (prefix / "lib" / "libovrc_xr_capture.so").write_bytes(b"shim" + marker)
    (prefix / "bin" / "monado-service").write_bytes(b"service" + marker)
    return prefix


def test_refresh_openxr_runtime_updates_owned_copy_and_manifest(tmp_path):
    from openvrcardboard.integration import refresh_openxr_runtime

    source = _make_full_openxr(tmp_path)
    state_path = tmp_path / "state" / "integration.json"
    config_home = tmp_path / "xdg-config"
    state = install(
        driver_source=None,
        openxr_prefix=source,
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    runtime = Path(state.openxr_runtime)
    manifest = Path(state.openxr_manifest)
    active = Path(state.openxr_active_runtime)
    assert (runtime / "lib" / "libovrc_xr_capture.so").read_bytes() == b"shimv1"

    # Unchanged trees do not get copied again.
    assert refresh_openxr_runtime(state_path, source) is False

    # Simulate a newer bundled build with an updated shim/wrapper.
    new_source = _make_full_openxr(tmp_path, marker=b"v2")
    # Corrupt our own manifest path to prove refresh rewrites it.
    manifest.write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "runtime": {
                    "name": "OpenVR Cardboard Monado",
                    "library_path": "/stale/libopenxr_monado.so",
                },
            }
        ),
        encoding="utf-8",
    )
    assert refresh_openxr_runtime(state_path, new_source) is True
    assert (runtime / "lib" / "libovrc_xr_capture.so").read_bytes() == b"shimv2"
    assert (runtime / "lib" / "libmonado.so.25").read_bytes() == b"wrapperv2"
    assert (runtime / "lib" / "libmonado-real.so.25").read_bytes() == b"realv2"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert Path(payload["runtime"]["library_path"]) == (
        runtime / "lib" / "libovrc_xr_capture.so"
    )
    assert Path(payload["runtime"]["MND_libmonado_path"]) == (
        runtime / "lib" / "libmonado.so.25"
    )
    assert json.loads(active.read_text(encoding="utf-8")) == payload
    assert refresh_openxr_runtime(state_path, new_source) is False


def test_refresh_openxr_runtime_leaves_foreign_files_untouched(tmp_path):
    from openvrcardboard.integration import refresh_openxr_runtime

    source = _make_full_openxr(tmp_path)
    state_path = tmp_path / "state" / "integration.json"
    config_home = tmp_path / "xdg-config"
    state = install(
        driver_source=None,
        openxr_prefix=source,
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    runtime = Path(state.openxr_runtime)
    foreign_active = Path(state.openxr_active_runtime)
    foreign_active.write_text('{"runtime": {"name": "SteamVR"}}', encoding="utf-8")
    foreign_manifest = tmp_path / "foreign-manifest.json"
    foreign_manifest.write_text('{"runtime": {"name": "SteamVR"}}', encoding="utf-8")
    state.openxr_manifest = str(foreign_manifest)
    state.save(state_path)

    new_source = _make_full_openxr(tmp_path, marker=b"v2")
    assert refresh_openxr_runtime(state_path, new_source) is True
    assert (runtime / "lib" / "libovrc_xr_capture.so").read_bytes() == b"shimv2"
    # Foreign registration/manifest files are never overwritten.
    assert foreign_active.read_text(encoding="utf-8") == (
        '{"runtime": {"name": "SteamVR"}}'
    )
    assert foreign_manifest.read_text(encoding="utf-8") == (
        '{"runtime": {"name": "SteamVR"}}'
    )


def test_refresh_openxr_runtime_handles_missing_runtime_and_same_path(tmp_path):
    from openvrcardboard.integration import refresh_openxr_runtime

    source = _make_full_openxr(tmp_path)
    state_path = tmp_path / "state" / "integration.json"
    assert refresh_openxr_runtime(state_path, source) is False

    config_home = tmp_path / "xdg-config"
    state = install(
        driver_source=None,
        openxr_prefix=source,
        install_driver=False,
        register_openxr=True,
        state_path=state_path,
        config_home=config_home,
    )
    runtime = Path(state.openxr_runtime)
    assert refresh_openxr_runtime(state_path, runtime) is False
    assert refresh_openxr_runtime(state_path, tmp_path / "missing") is False


def test_status_and_steamvr_discovers_once_and_matches_status(tmp_path, monkeypatch):
    from openvrcardboard import integration as integration_module

    steamvr = _make_steamvr(tmp_path)
    state_path = tmp_path / "state" / "integration.json"
    calls = []
    original = integration_module.find_steamvr

    def counting_find(explicit=None):
        calls.append(explicit)
        return original(explicit)

    monkeypatch.setattr(integration_module, "find_steamvr", counting_find)
    state, root = integration_module.status_and_steamvr(
        state_path, steamvr=steamvr
    )
    assert calls == [steamvr]
    assert root == steamvr
    assert state == status(state_path, steamvr=steamvr)

    monkeypatch.delenv("OPENVRCARDBOARD_STEAMVR", raising=False)
    monkeypatch.delenv("STEAMVR_HOME", raising=False)
    env_root = _make_steamvr(tmp_path / "env")
    monkeypatch.setenv("OPENVRCARDBOARD_STEAMVR", str(env_root))
    calls.clear()
    state, root = integration_module.status_and_steamvr(state_path)
    assert calls == [None]
    assert root == env_root
    assert state == status(state_path)


def test_find_steamvr_precedence_and_symlink_candidate(tmp_path, monkeypatch):
    from openvrcardboard import integration as integration_module

    monkeypatch.setattr(integration_module, "_steam_library_roots", lambda: [])
    monkeypatch.delenv("OPENVRCARDBOARD_STEAMVR", raising=False)
    monkeypatch.delenv("STEAMVR_HOME", raising=False)
    assert integration_module.find_steamvr(None) is None

    explicit = _make_steamvr(tmp_path / "explicit")
    env_root = _make_steamvr(tmp_path / "env")
    other_root = _make_steamvr(tmp_path / "other")
    monkeypatch.setenv("OPENVRCARDBOARD_STEAMVR", str(env_root))
    monkeypatch.setenv("STEAMVR_HOME", str(other_root))
    assert integration_module.find_steamvr(explicit) == explicit
    assert integration_module.find_steamvr(tmp_path / "missing") == env_root

    # A symlinked SteamVR root is returned at its candidate path.
    symlink = tmp_path / "linked_steamvr"
    try:
        symlink.symlink_to(env_root, target_is_directory=True)
    except OSError as exc:  # pragma: no cover - symlink privileges on Windows
        pytest.skip(f"symlinks unavailable: {exc}")
    assert integration_module.find_steamvr(symlink) == symlink
    assert integration_module.find_steamvr(symlink).is_symlink()

    monkeypatch.delenv("OPENVRCARDBOARD_STEAMVR")
    assert integration_module.find_steamvr(tmp_path / "missing") == other_root


def test_steam_library_roots_candidate_order_and_vdf(tmp_path, monkeypatch):
    from openvrcardboard import integration as integration_module

    library = tmp_path / "SteamLibrary"
    library_steamvr = _make_steamvr(library / "steamapps" / "common")
    if sys.platform.startswith("win"):
        first = tmp_path / "first" / "Steam"
        second = tmp_path / "second" / "Steam"
        monkeypatch.setenv("PROGRAMFILES(X86)", str(first.parent))
        monkeypatch.setenv("PROGRAMFILES", str(second.parent))
        import winreg

        def missing_key(*args, **kwargs):
            raise OSError("missing registry key")

        monkeypatch.setattr(winreg, "OpenKey", missing_key)
        expected = [first, library, second]
    else:
        home = Path(os.environ["HOME"])
        home.mkdir(parents=True, exist_ok=True)
        first = home / ".steam" / "steam"
        second = home / ".steam" / "root"
        expected = [
            first,
            library,
            second,
            home / ".local" / "share" / "Steam",
            home
            / ".var"
            / "app"
            / "com.valvesoftware.Steam"
            / "data"
            / "Steam",
        ]
    (first / "steamapps").mkdir(parents=True)
    (first / "config").mkdir()
    vdf_text = (
        '"libraryfolders"\n{\n'
        f'\t"0" {{ "path" "{first}" }}\n'
        f'\t"1" {{ "path" "{library}" }}\n'
        "}\n"
    )
    for vdf in (
        first / "steamapps" / "libraryfolders.vdf",
        first / "config" / "libraryfolders.vdf",
    ):
        vdf.write_text(vdf_text, encoding="utf-8")
    assert integration_module._steam_library_roots() == expected
    monkeypatch.delenv("OPENVRCARDBOARD_STEAMVR", raising=False)
    monkeypatch.delenv("STEAMVR_HOME", raising=False)
    assert integration_module.find_steamvr(None) == library_steamvr


def test_integration_staging_preserves_same_pid_directories(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    drivers = steamvr / "drivers"
    state_path = tmp_path / "app" / "integration.json"
    install(
        driver_source=_make_driver(tmp_path, version="first"),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
    )
    stale_paths = []
    sentinels = []
    for prefix in (
        f".openvrcardboard-staging-{os.getpid()}",
        f".openvrcardboard-previous-{os.getpid()}",
    ):
        stale = drivers / prefix
        stale.mkdir()
        sentinel = stale / "in-use.txt"
        sentinel.write_text("keep me", encoding="utf-8")
        stale_paths.append(stale)
        sentinels.append(sentinel)

    install(
        driver_source=_make_driver(tmp_path, version="second"),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
    )

    assert all(path.read_text(encoding="utf-8") == "keep me" for path in sentinels)
    leftovers = [
        path.name
        for path in drivers.iterdir()
        if path.name.startswith(".openvrcardboard-") and path not in stale_paths
    ]
    assert leftovers == []


def test_openxr_runtime_staging_preserves_same_pid_directories(tmp_path):
    state_path = tmp_path / "app" / "integration.json"
    openxr_dir = state_path.parent / "openxr"
    stale_paths = []
    sentinels = []
    for prefix in (
        f".runtime-staging-{os.getpid()}",
        f".runtime-previous-{os.getpid()}",
    ):
        stale = openxr_dir / prefix
        stale.mkdir(parents=True)
        sentinel = stale / "in-use.txt"
        sentinel.write_text("keep me", encoding="utf-8")
        stale_paths.append(stale)
        sentinels.append(sentinel)

    state = install(
        driver_source=None,
        install_driver=False,
        openxr_prefix=_make_openxr(tmp_path),
        register_openxr=True,
        state_path=state_path,
        config_home=tmp_path / "config",
    )

    runtime = Path(state.openxr_runtime)
    assert runtime.is_dir()
    assert (runtime / "lib" / "libopenxr_monado.so").is_file()
    assert all(path.read_text(encoding="utf-8") == "keep me" for path in sentinels)
    leftovers = [
        path.name
        for path in openxr_dir.iterdir()
        if path.name.startswith(".runtime-") and path not in stale_paths
    ]
    assert leftovers == []


def test_install_handles_dangling_driver_symlink(tmp_path):
    steamvr = _make_steamvr(tmp_path)
    destination = steamvr / "drivers" / "openvrcardboard"
    try:
        destination.symlink_to(tmp_path / "missing-driver")
    except OSError as exc:  # pragma: no cover - symlink privileges on Windows
        pytest.skip(f"symlinks unavailable: {exc}")
    state_path = tmp_path / "app" / "integration.json"

    with pytest.raises(IntegrationError):
        install(
            driver_source=_make_driver(tmp_path),
            steamvr=steamvr,
            register_openxr=False,
            state_path=state_path,
        )
    assert destination.is_symlink()

    state = install(
        driver_source=_make_driver(tmp_path),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
    )
    assert destination.is_dir()
    assert not destination.is_symlink()
    assert Path(state.driver_backup).is_symlink()


def test_install_replaces_dangling_runtime_symlink(tmp_path):
    state_path = tmp_path / "app" / "integration.json"
    runtime = state_path.parent / "openxr" / "runtime"
    runtime.parent.mkdir(parents=True)
    try:
        runtime.symlink_to(tmp_path / "missing-runtime")
    except OSError as exc:  # pragma: no cover - symlink privileges on Windows
        pytest.skip(f"symlinks unavailable: {exc}")

    state = install(
        driver_source=None,
        install_driver=False,
        openxr_prefix=_make_openxr(tmp_path),
        register_openxr=True,
        state_path=state_path,
        config_home=tmp_path / "config",
    )

    assert runtime.is_dir()
    assert not runtime.is_symlink()
    assert (runtime / "lib" / "libopenxr_monado.so").is_file()
    assert state.openxr_runtime == str(runtime)


def test_reinstall_driver_swap_failure_restores_previous_installation(
    tmp_path, monkeypatch
):
    steamvr = _make_steamvr(tmp_path)
    state_path = tmp_path / "app" / "integration.json"
    install(
        driver_source=_make_driver(tmp_path, version="first"),
        steamvr=steamvr,
        register_openxr=False,
        state_path=state_path,
        force=True,
    )
    destination = steamvr / "drivers" / "openvrcardboard"
    original_rename = Path.rename

    def failing_rename(self, target):
        if (
            self.parent == destination.parent
            and self.name.startswith(".openvrcardboard-staging-")
            and Path(target) == destination
        ):
            raise OSError("rename failed")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="rename failed"):
        install(
            driver_source=_make_driver(tmp_path, version="second"),
            steamvr=steamvr,
            register_openxr=False,
            state_path=state_path,
        )

    manifest = destination / "driver.vrdrivermanifest"
    assert json.loads(manifest.read_text(encoding="utf-8"))["version"] == "first"
    leftovers = [
        path.name
        for path in destination.parent.iterdir()
        if path.name.startswith(".openvrcardboard-")
    ]
    assert leftovers == []
