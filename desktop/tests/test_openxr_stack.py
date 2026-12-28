"""Failure-cleanup tests for the OpenXR test-stack supervisor."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from openvrcardboard import openxr_stack as stack_module
from openvrcardboard.openxr_stack import OpenXRStack, OpenXRStackError

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="the fake OpenXR service scripts use POSIX shebangs",
)

READY_SERVICE = (
    "import time\n"
    "print('Config selected remote', flush=True)\n"
    "print('null_compositor', flush=True)\n"
    "while True:\n"
    "    time.sleep(1)\n"
)


def _make_prefix(tmp_path: Path, service_body: str, example_executable: bool = False) -> Path:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "lib").mkdir(parents=True)
    (prefix / "share" / "openxr" / "1").mkdir(parents=True)
    service = prefix / "bin" / "monado-service"
    service.write_text(f"#!{sys.executable}\n{service_body}", encoding="utf-8")
    service.chmod(0o755)
    example = prefix / "bin" / "openxr-example"
    example.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    example.chmod(0o755 if example_executable else 0o644)
    (prefix / "lib" / "libovrc_xr_capture.so").write_bytes(b"")
    (prefix / "share" / "openxr" / "1" / "openxr_monado.json").write_text(
        "{}", encoding="utf-8"
    )
    return prefix


def _track_popen(monkeypatch):
    created = []
    real_popen = subprocess.Popen

    def tracking_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        created.append(process)
        return process

    monkeypatch.setattr(stack_module.subprocess, "Popen", tracking_popen)
    return created


def test_stack_start_failure_stops_service_and_records_error(tmp_path, monkeypatch):
    monkeypatch.setenv("VK_DRIVER_FILES", "dummy.json")
    prefix = _make_prefix(tmp_path, READY_SERVICE)
    created = _track_popen(monkeypatch)
    stack = OpenXRStack(prefix=prefix, work_dir=tmp_path / "work")

    with pytest.raises(OSError):
        stack.start(timeout=2.0)

    assert len(created) == 1
    assert created[0].poll() is not None
    stats = stack.stats
    assert not stats.running
    assert stats.service_pid == 0
    assert stats.example_pid == 0
    assert stats.error
    assert stack._service is None
    assert stack._example is None


def test_stack_start_service_exit_cleans_temporary_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("VK_DRIVER_FILES", "dummy.json")
    prefix = _make_prefix(
        tmp_path,
        "import sys\nprint('startup failed', flush=True)\nsys.exit(3)\n",
    )
    created = _track_popen(monkeypatch)
    temporary_dirs = []
    real_mkdtemp = stack_module.tempfile.mkdtemp

    def tracking_mkdtemp(*args, **kwargs):
        path = Path(real_mkdtemp(*args, **kwargs))
        temporary_dirs.append(path)
        return str(path)

    monkeypatch.setattr(stack_module.tempfile, "mkdtemp", tracking_mkdtemp)
    work_dir = tmp_path / ("w" * 120)
    stack = OpenXRStack(prefix=prefix, work_dir=work_dir)

    with pytest.raises(OpenXRStackError, match="exited during startup"):
        stack.start(timeout=2.0)

    assert created and created[0].poll() is not None
    assert temporary_dirs and not temporary_dirs[0].exists()
    assert stack._temporary_runtime_dir is None
    stats = stack.stats
    assert not stats.running
    assert "exited during startup" in stats.error


def test_stack_start_timeout_stops_service_and_records_error(tmp_path, monkeypatch):
    monkeypatch.setenv("VK_DRIVER_FILES", "dummy.json")
    prefix = _make_prefix(
        tmp_path,
        "import time\nwhile True:\n    time.sleep(1)\n",
    )
    created = _track_popen(monkeypatch)
    stack = OpenXRStack(prefix=prefix, work_dir=tmp_path / "work")

    with pytest.raises(OpenXRStackError, match="did not become ready"):
        stack.start(timeout=0.3)

    assert created and created[0].poll() is not None
    stats = stack.stats
    assert not stats.running
    assert stats.error
    assert "did not become ready" in stats.error


def test_stack_stop_completes_cleanup_when_terminate_fails(tmp_path):
    class FakeStdin:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self, name):
            self.name = name
            self.stdin = FakeStdin()
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            raise ProcessLookupError("already gone")

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def kill(self):
            raise AssertionError("kill should not be needed")

    stack = OpenXRStack(
        prefix=_make_prefix(tmp_path, READY_SERVICE),
        work_dir=tmp_path / "work",
    )
    example = FakeProcess("example")
    service = FakeProcess("service")
    temporary = tmp_path / "temporary-runtime"
    temporary.mkdir()
    stack._example = example
    stack._service = service
    stack._temporary_runtime_dir = temporary

    stack.stop()

    assert example.stdin.closed
    assert service.stdin.closed
    assert example.returncode == service.returncode == 0
    assert not temporary.exists()
    assert stack._example is None
    assert stack._service is None
    assert stack._temporary_runtime_dir is None


def test_find_openxr_prefix_prefers_the_installed_stable_runtime(
    tmp_path, monkeypatch
):
    config_dir = tmp_path / "config" / "openvrcardboard"
    runtime = config_dir / "openxr" / "runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "bin" / "openxr-example").write_text("", encoding="utf-8")
    (runtime / "bin" / "monado-service").write_text("", encoding="utf-8")
    monkeypatch.delenv("OVRC_OPENXR_ROOT", raising=False)
    monkeypatch.setenv("OPENVRCARDBOARD_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(
        stack_module, "_repository_root", lambda: tmp_path / "repo"
    )

    assert stack_module.find_openxr_prefix() == runtime.resolve()


def _make_icd_dir(tmp_path):
    directory = tmp_path / "icd.d"
    directory.mkdir()
    for name in (
        "nvidia_icd.json",
        "radeon_icd.json",
        "intel_icd.json",
        "lvp_icd.json",
    ):
        (directory / name).write_text("{}", encoding="utf-8")
    return directory


def test_choose_vulkan_icd_matches_gl_vendor(tmp_path, monkeypatch):
    directory = _make_icd_dir(tmp_path)
    monkeypatch.setattr(stack_module, "_VULKAN_ICD_DIRS", (directory,))
    cases = (
        ("nvidia corporation", "nvidia_icd.json"),
        ("amd", "radeon_icd.json"),
        ("ati technologies", "radeon_icd.json"),
        ("intel", "intel_icd.json"),
        ("mesa/x.org", "lvp_icd.json"),
        ("", "lvp_icd.json"),
    )
    for vendor, expected in cases:
        monkeypatch.setattr(
            stack_module, "_opengl_vendor", lambda vendor=vendor: vendor
        )
        assert stack_module.choose_vulkan_icd() == directory / expected


def test_apply_vulkan_icd_environment_selects_and_preserves(tmp_path, monkeypatch):
    selected = tmp_path / "intel_icd.json"
    monkeypatch.setattr(stack_module, "choose_vulkan_icd", lambda: selected)
    env = {}
    assert stack_module.apply_vulkan_icd_environment(env) == str(selected)
    assert env == {"VK_DRIVER_FILES": str(selected)}

    existing = {"VK_DRIVER_FILES": "/existing_icd.json"}
    assert (
        stack_module.apply_vulkan_icd_environment(existing)
        == "/existing_icd.json"
    )
    assert existing == {"VK_DRIVER_FILES": "/existing_icd.json"}

    monkeypatch.setattr(stack_module, "choose_vulkan_icd", lambda: None)
    empty = {}
    assert stack_module.apply_vulkan_icd_environment(empty) == ""
    assert empty == {}


def test_apply_openxr_vulkan_environment_prefers_nvidia_on_hybrid(
    tmp_path, monkeypatch
):
    directory = _make_icd_dir(tmp_path)
    monkeypatch.setattr(stack_module, "_VULKAN_ICD_DIRS", (directory,))
    monkeypatch.setattr(
        stack_module, "_opengl_vendor", lambda: "intel open source technology center"
    )
    monkeypatch.setattr(stack_module, "_nvidia_gpu_present", lambda: True)
    env = {}
    assert stack_module.apply_openxr_vulkan_environment(env) == str(
        directory / "nvidia_icd.json"
    )
    assert env["VK_DRIVER_FILES"] == str(directory / "nvidia_icd.json")
    assert env["__NV_PRIME_RENDER_OFFLOAD"] == "1"
    assert env["__GLX_VENDOR_LIBRARY_NAME"] == "nvidia"


def test_apply_openxr_vulkan_environment_respects_explicit_icd(
    tmp_path, monkeypatch
):
    directory = _make_icd_dir(tmp_path)
    monkeypatch.setattr(stack_module, "_VULKAN_ICD_DIRS", (directory,))
    monkeypatch.setattr(stack_module, "_opengl_vendor", lambda: "intel")
    monkeypatch.setattr(stack_module, "_nvidia_gpu_present", lambda: True)
    explicit = str(directory / "intel_icd.json")
    env = {"VK_DRIVER_FILES": explicit}
    assert stack_module.apply_openxr_vulkan_environment(env) == explicit
    assert env == {"VK_DRIVER_FILES": explicit}

    # An explicitly selected NVIDIA ICD still enables PRIME so GL and Vulkan
    # land on the same device on hybrid laptops.
    nvidia = str(directory / "nvidia_icd.json")
    env = {"VK_DRIVER_FILES": nvidia}
    assert stack_module.apply_openxr_vulkan_environment(env) == nvidia
    assert env["__NV_PRIME_RENDER_OFFLOAD"] == "1"
    assert env["__GLX_VENDOR_LIBRARY_NAME"] == "nvidia"


def test_apply_openxr_vulkan_environment_matches_legacy_without_nvidia(
    tmp_path, monkeypatch
):
    directory = _make_icd_dir(tmp_path)
    monkeypatch.setattr(stack_module, "_VULKAN_ICD_DIRS", (directory,))
    monkeypatch.setattr(stack_module, "_opengl_vendor", lambda: "intel")
    monkeypatch.setattr(stack_module, "_nvidia_gpu_present", lambda: False)
    env = {}
    assert stack_module.apply_openxr_vulkan_environment(env) == str(
        directory / "intel_icd.json"
    )
    assert env == {"VK_DRIVER_FILES": str(directory / "intel_icd.json")}

    monkeypatch.setattr(stack_module, "choose_vulkan_icd", lambda: None)
    empty = {}
    assert stack_module.apply_openxr_vulkan_environment(empty) == ""
    assert empty == {}
