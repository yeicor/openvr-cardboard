"""Packaging helpers that do not need PyInstaller or appimagetool."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _package_module():
    spec = importlib.util.spec_from_file_location(
        "openvrcardboard_package", ROOT / "scripts" / "package.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="AppImage creation is Linux-only"
)
def test_appimage_has_a_top_level_png_icon(tmp_path, monkeypatch):
    package = _package_module()
    folder = tmp_path / "openvrcardboard"
    folder.mkdir()
    executable = folder / "openvrcardboard"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    listing = tmp_path / "appdir-files.txt"
    tool = tmp_path / "appimagetool"
    tool.write_text(
        "#!/bin/sh\n"
        'find "$2" -maxdepth 1 -type f | sort > "$APPIMAGE_LISTING"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    monkeypatch.setenv("APPIMAGETOOL", str(tool))
    monkeypatch.setenv("APPIMAGE_LISTING", str(listing))

    target = package.make_appimage(folder, tmp_path / "out", "openvrcardboard")

    assert target is not None
    files = listing.read_text(encoding="utf-8").splitlines()
    assert any(path.endswith("/openvrcardboard.png") for path in files)
    assert any(path.endswith("/openvrcardboard.desktop") for path in files)
    assert any(path.endswith("/AppRun") for path in files)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="portable launchers are Linux-only"
)
def test_prepare_folder_openxr_launcher_sets_matching_icd(tmp_path):
    package = _package_module()
    folder = tmp_path / "openvrcardboard"
    folder.mkdir()
    executable = folder / "openvrcardboard"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    openxr = tmp_path / "openxr"
    (openxr / "lib").mkdir(parents=True)
    (openxr / "lib" / "libopenxr_monado.so").write_bytes(b"runtime")
    manifest_dir = openxr / "share" / "openxr" / "1"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "openxr_monado.json").write_text("{}", encoding="utf-8")

    package.prepare_folder(folder, "openvrcardboard", None, openxr)

    openxr_text = (folder / "openvrcardboard-openxr").read_text(
        encoding="utf-8"
    )
    assert "--print-vulkan-icd" in openxr_text
    assert "--print-openxr-vulkan-icd" in openxr_text
    assert "VK_DRIVER_FILES" in openxr_text
    assert "VK_ICD_FILENAMES" not in openxr_text
    assert "__NV_PRIME_RENDER_OFFLOAD" in openxr_text
    assert "__GLX_VENDOR_LIBRARY_NAME" in openxr_text

    demo_text = (folder / "openvrcardboard-demo").read_text(encoding="utf-8")
    assert "openxr/bin/openxr-example" in demo_text
    assert "XR_RUNTIME_JSON" in demo_text
    assert "ovrc_apply_openxr_vulkan_environment" in demo_text
    assert "VK_DRIVER_FILES" in demo_text
    assert "__NV_PRIME_RENDER_OFFLOAD" in demo_text
    assert "__GLX_VENDOR_LIBRARY_NAME" in demo_text
    assert "libovrc_xr_capture.so" in demo_text
