"""Runtime drawer selection in the Python-free OpenXR demo launchers."""

from __future__ import annotations

import importlib.util
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts" / "openxr-runtime-env.sh"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Linux launchers use POSIX sh",
)


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _icd_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "icd.d"
    directory.mkdir()
    for name in (
        "nvidia_icd.json",
        "radeon_icd.json",
        "intel_icd.json",
        "lvp_icd.json",
        "swrast_icd.json",
    ):
        (directory / name).write_text("{}", encoding="utf-8")
    return directory


def _fake_glxinfo(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "glxinfo",
        "#!/bin/sh\n"
        "printf '    Vendor: %s\\n' \"${FAKE_GL_VENDOR:-}\"\n"
        "printf 'OpenGL vendor string: %s\\n' \"${FAKE_GL_VENDOR:-}\"\n",
    )
    return bin_dir


def _launcher_env(
    tmp_path: Path,
    *,
    vendor: str,
    nvidia_marker: bool,
    explicit_icd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    icd = _icd_dir(tmp_path)
    marker = tmp_path / "nvidia-present"
    if nvidia_marker:
        marker.write_text("", encoding="utf-8")
    env = {
        "PATH": f"{_fake_glxinfo(tmp_path)}:/usr/bin:/bin",
        "FAKE_GL_VENDOR": vendor,
        "OVRC_OPENXR_VULKAN_ICD_DIRS": str(icd),
        "OVRC_OPENXR_NVIDIA_MARKERS": str(marker),
    }
    if explicit_icd is not None:
        env["VK_DRIVER_FILES"] = str(icd / explicit_icd.name)
    if extra_env:
        env.update(extra_env)
    return env


def _run_helper(tmp_path: Path, env: dict[str, str]) -> dict[str, str]:
    script = (
        f". {shlex.quote(str(HELPER))}\n"
        "ovrc_apply_openxr_vulkan_environment\n"
        "printf 'ICD=%s\\n' \"${VK_DRIVER_FILES-}\"\n"
        "printf 'PRIME=%s\\n' \"${__NV_PRIME_RENDER_OFFLOAD-}\"\n"
        "printf 'GLX=%s\\n' \"${__GLX_VENDOR_LIBRARY_NAME-}\"\n"
    )
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines())


@pytest.mark.parametrize(
    ("vendor", "nvidia_marker", "explicit", "expected_icd", "prime", "glx"),
    (
        ("Intel (0x8086)", False, None, "intel_icd.json", "", ""),
        ("AMD", False, None, "radeon_icd.json", "", ""),
        ("Intel (0x8086)", True, None, "nvidia_icd.json", "1", "nvidia"),
        ("NVIDIA Corporation", False, None, "nvidia_icd.json", "1", "nvidia"),
        ("", False, None, "lvp_icd.json", "", ""),
        ("Intel (0x8086)", True, "intel_icd.json", "intel_icd.json", "", ""),
        ("Intel (0x8086)", True, "nvidia_icd.json", "nvidia_icd.json", "1", "nvidia"),
    ),
)
def test_shell_helper_matches_openxr_runtime_environment(
    tmp_path, vendor, nvidia_marker, explicit, expected_icd, prime, glx
):
    env = _launcher_env(
        tmp_path,
        vendor=vendor,
        nvidia_marker=nvidia_marker,
        explicit_icd=Path(explicit) if explicit else None,
    )
    selected = _run_helper(tmp_path, env)
    assert selected["ICD"].endswith(expected_icd)
    assert selected["PRIME"] == prime
    assert selected["GLX"] == glx


def test_shell_helper_matches_openxr_runtime_nvidia_overrides(tmp_path):
    env = _launcher_env(
        tmp_path,
        vendor="Intel (0x8086)",
        nvidia_marker=True,
        extra_env={
            "__NV_PRIME_RENDER_OFFLOAD": "0",
            "__GLX_VENDOR_LIBRARY_NAME": "intel",
        },
    )
    selected = _run_helper(tmp_path, env)
    assert selected["ICD"].endswith("nvidia_icd.json")
    assert selected["PRIME"] == "0"
    assert selected["GLX"] == "nvidia"


def _runtime_dumper(path: Path) -> None:
    _write_executable(
        path,
        "#!/bin/sh\n"
        "printf 'ICD=%s\\n' \"${VK_DRIVER_FILES-}\"\n"
        "printf 'PRIME=%s\\n' \"${__NV_PRIME_RENDER_OFFLOAD-}\"\n"
        "printf 'GLX=%s\\n' \"${__GLX_VENDOR_LIBRARY_NAME-}\"\n"
        "printf 'XR=%s\\n' \"${XR_RUNTIME_JSON-}\"\n"
        "printf 'PRELOAD=%s\\n' \"${LD_PRELOAD-}\"\n"
        "printf 'HOST=%s\\n' \"${OVRC_CAPTURE_HOST-}\"\n"
        "printf 'PORT=%s\\n' \"${OVRC_CAPTURE_PORT-}\"\n"
        "printf 'FPS=%s\\n' \"${OVRC_CAPTURE_FPS-}\"\n"
        "printf 'QUALITY=%s\\n' \"${OVRC_CAPTURE_QUALITY-}\"\n"
        "printf 'WIDTH=%s\\n' \"${OVRC_CAPTURE_EYE_WIDTH-}\"\n"
        "printf 'HEIGHT=%s\\n' \"${OVRC_CAPTURE_EYE_HEIGHT-}\"\n"
        "printf 'ARG=%s\\n' \"${1-}\"\n",
    )


def _assert_capture_defaults(selected: dict[str, str], shim_name: str) -> None:
    assert selected["PRELOAD"].endswith(shim_name)
    assert selected["HOST"] == "127.0.0.1"
    assert selected["PORT"] == "39102"
    assert selected["FPS"] == "120"
    assert selected["QUALITY"] == "65"
    assert selected["WIDTH"] == "1200"
    assert selected["HEIGHT"] == "1080"


def _wrapper_output(path: Path, env: dict[str, str], cwd: Path) -> dict[str, str]:
    result = subprocess.run(
        [str(path), "--probe"],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines())


@pytest.mark.skipif(sys.platform == "win32", reason="standalone archive is POSIX")
def test_standalone_demo_launcher_selects_matching_runtime_driver(tmp_path):
    prefix = tmp_path / "openxr"
    (prefix / "bin").mkdir(parents=True)
    _runtime_dumper(prefix / "bin" / "openxr-example")
    _write_executable(prefix / "bin" / "monado-service", "#!/bin/sh\n")
    (prefix / "lib").mkdir()
    for name in (
        "libopenxr_loader.so.1",
        "libopenxr_monado.so",
        "libmonado.so",
        "libovrc_xr_capture.so",
    ):
        (prefix / "lib" / name).write_bytes(b"library")
    manifest = prefix / "share" / "openxr" / "1" / "openxr_monado.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    output = tmp_path / "demo.tar.gz"
    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / "package_demo_linux.sh"),
            "--root",
            str(prefix),
            "--output",
            str(output),
        ],
        check=True,
    )
    extracted = tmp_path / "extracted"
    with tarfile.open(output) as archive:
        archive.extractall(extracted, filter="data")

    env = _launcher_env(tmp_path, vendor="Intel (0x8086)", nvidia_marker=True)
    selected = _wrapper_output(
        extracted / "openxr-simple-example" / "openxr-example",
        env,
        extracted / "openxr-simple-example",
    )
    assert selected["ICD"].endswith("nvidia_icd.json")
    assert selected["PRIME"] == "1"
    assert selected["GLX"] == "nvidia"
    assert selected["XR"].endswith("share/openxr/1/openxr_monado.json")
    assert selected["ARG"] == "--probe"
    _assert_capture_defaults(selected, "lib/libovrc_xr_capture.so")


@pytest.mark.skipif(sys.platform == "win32", reason="portable launcher is POSIX")
def test_portable_demo_launcher_selects_matching_runtime_driver(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "openvrcardboard_package_launcher_env", ROOT / "scripts" / "package.py"
    )
    package = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(package)

    folder = tmp_path / "openvrcardboard"
    folder.mkdir()
    _write_executable(folder / "openvrcardboard", "#!/bin/sh\n")
    openxr = tmp_path / "openxr-src"
    (openxr / "bin").mkdir(parents=True)
    (openxr / "lib").mkdir()
    (openxr / "share" / "openxr" / "1").mkdir(parents=True)
    _runtime_dumper(openxr / "bin" / "openxr-example")
    (openxr / "lib" / "libopenxr_monado.so").write_bytes(b"runtime")
    (openxr / "lib" / "libovrc_xr_capture.so").write_bytes(b"shim")
    (openxr / "share" / "openxr" / "1" / "openxr_monado.json").write_text(
        "{}", encoding="utf-8"
    )

    package.prepare_folder(folder, "openvrcardboard", None, openxr)

    env = _launcher_env(tmp_path, vendor="Intel (0x8086)", nvidia_marker=True)
    selected = _wrapper_output(folder / "openvrcardboard-demo", env, folder)
    assert selected["ICD"].endswith("nvidia_icd.json")
    assert selected["PRIME"] == "1"
    assert selected["GLX"] == "nvidia"
    assert selected["XR"].endswith("openxr/share/openxr/1/openxr_monado.json")
    assert selected["ARG"] == "--probe"
    _assert_capture_defaults(selected, "openxr/lib/libovrc_xr_capture.so")
