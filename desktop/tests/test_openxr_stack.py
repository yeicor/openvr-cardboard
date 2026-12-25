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
    monkeypatch.setenv("VK_ICD_FILENAMES", "dummy.json")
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
    monkeypatch.setenv("VK_ICD_FILENAMES", "dummy.json")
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
    monkeypatch.setenv("VK_ICD_FILENAMES", "dummy.json")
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


def test_apply_vulkan_icd_environment_selects_and_mirrors(tmp_path, monkeypatch):
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    selected = tmp_path / "intel_icd.json"
    monkeypatch.setattr(stack_module, "choose_vulkan_icd", lambda: selected)
    env = {}
    assert stack_module.apply_vulkan_icd_environment(env) == str(selected)
    assert env == {
        "VK_DRIVER_FILES": str(selected),
        "VK_ICD_FILENAMES": str(selected),
    }

    legacy = {"VK_ICD_FILENAMES": "/legacy_icd.json"}
    assert (
        stack_module.apply_vulkan_icd_environment(legacy)
        == "/legacy_icd.json"
    )
    assert legacy == {
        "VK_DRIVER_FILES": "/legacy_icd.json",
        "VK_ICD_FILENAMES": "/legacy_icd.json",
    }

    modern = {"VK_DRIVER_FILES": "/modern_icd.json"}
    assert (
        stack_module.apply_vulkan_icd_environment(modern)
        == "/modern_icd.json"
    )
    assert modern == {
        "VK_DRIVER_FILES": "/modern_icd.json",
        "VK_ICD_FILENAMES": "/modern_icd.json",
    }

    # Modern VK_DRIVER_FILES wins and both variables are reconciled.
    conflict = {
        "VK_DRIVER_FILES": "/modern_icd.json",
        "VK_ICD_FILENAMES": "/legacy_icd.json",
    }
    assert (
        stack_module.apply_vulkan_icd_environment(conflict)
        == "/modern_icd.json"
    )
    assert conflict["VK_ICD_FILENAMES"] == "/modern_icd.json"

    monkeypatch.setattr(stack_module, "choose_vulkan_icd", lambda: None)
    empty = {}
    assert stack_module.apply_vulkan_icd_environment(empty) == ""
    assert empty == {}
