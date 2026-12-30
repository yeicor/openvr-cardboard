from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

DESKTOP = Path(__file__).resolve().parents[1]


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key, directory in (
        ("HOME", tmp_path / "home"),
        ("XDG_CONFIG_HOME", tmp_path / "config"),
        ("XDG_DATA_HOME", tmp_path / "data"),
        ("XDG_CACHE_HOME", tmp_path / "cache"),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    env["XDG_DATA_DIRS"] = str(tmp_path / "data-dirs")
    (tmp_path / "data-dirs").mkdir(parents=True, exist_ok=True)
    env.pop("OPENVRCARDBOARD_CONFIG_DIR", None)
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def _child_command(code: str, *arguments: str) -> list[str]:
    return [sys.executable, "-c", code, *arguments]


def test_app_module_defers_runtime_and_config_imports(tmp_path):
    code = """
import sys
from openvrcardboard import app
from openvrcardboard import config
assert "openvrcardboard.runtime" not in sys.modules
assert app.AppConfig is config.AppConfig
assert app.load_config is config.load_config
assert app.save_config is config.save_config
assert app.validate_config is config.validate_config
assert app.config_dir_for is config.config_dir_for
assert "openvrcardboard.runtime" not in sys.modules
assert app.Runtime is not None
from openvrcardboard.app import Runtime
from openvrcardboard.runtime import Runtime as DirectRuntime
assert Runtime is DirectRuntime
assert "openvrcardboard.runtime" in sys.modules
"""
    env = _isolated_env(tmp_path)
    env["PYTHONPATH"] = str(DESKTOP)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(DESKTOP),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("arguments", "expected_output"),
    (
        (["--version"], "version"),
        (["--help"], "usage"),
        (["--print-config"], "config"),
        (["--save-config"], "save"),
        (["--list-xr-apps", "--json"], "apps"),
    ),
)
def test_quick_cli_commands_do_not_import_runtime(tmp_path, arguments, expected_output):
    config_path = tmp_path / f"{expected_output}.json"
    args = list(arguments)
    if expected_output in {"config", "save"}:
        args = ["--config", str(config_path), *args]
    code = """
import sys
from openvrcardboard import app
try:
    result = app.main(sys.argv[1:])
except SystemExit as exc:
    result = exc.code
assert result == 0, result
assert "openvrcardboard.runtime" not in sys.modules, sorted(
    name for name in sys.modules if name.startswith("openvrcardboard")
)
"""
    completed = subprocess.run(
        _child_command(code, *args),
        cwd=str(DESKTOP),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    if expected_output == "version":
        from openvrcardboard import __version__

        assert __version__ in completed.stdout
    elif expected_output == "help":
        assert "usage:" in completed.stdout
    elif expected_output == "config":
        payload = json.loads(completed.stdout)
        assert isinstance(payload, dict)
        assert "config_version" in payload
    elif expected_output == "save":
        assert config_path.is_file()
        assert config_path.read_text(encoding="utf-8").strip().startswith("{")
    elif expected_output == "apps":
        payload = json.loads(completed.stdout)
        assert payload == {"applications": []}


def test_startup_benchmark_reports_finite_medians(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_startup.py"
    assert script.is_file()
    spec = importlib.util.spec_from_file_location("_benchmark_startup", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.measure(DESKTOP.parent, samples=1, warmups=0)
    assert result["samples"] == 1
    assert result["warmups"] == 0
    expected = {
        "version",
        "help",
        "print_config",
        "save_config",
        "list_xr_apps",
    }
    assert set(result["commands"]) == expected
    assert set(result["medians_ms"]) == expected
    for name in expected:
        value = result["medians_ms"][name]
        assert isinstance(value, float)
        assert math.isfinite(value)
        assert value > 0
