from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "generate_screenshots.py"
EXPECTED = {"preview.png", "phone.png", "diagnostics.png", "settings.png"}


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _isolated_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key, directory in (
        ("HOME", root / "home"),
        ("USERPROFILE", root / "home"),
        ("XDG_CONFIG_HOME", root / "config"),
        ("XDG_DATA_HOME", root / "data"),
        ("XDG_CACHE_HOME", root / "cache"),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["SDL_VIDEODRIVER"] = "dummy"
    env["SDL_AUDIODRIVER"] = "dummy"
    env["OPENVRCARDBOARD_DISABLE_GPU"] = "1"
    env.pop("OPENVRCARDBOARD_CONFIG_DIR", None)
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    return env


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="README screenshots are rendered on the Linux CI runner",
)
def test_generate_screenshots_offscreen(tmp_path):
    output = tmp_path / "screenshots"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=tmp_path,
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert {path.name for path in output.iterdir()} == EXPECTED
    for name in EXPECTED:
        path = output / name
        width, height = _png_size(path)
        assert width >= 1000
        assert height >= 700
        assert path.stat().st_size > 20_000
        assert path.stat().st_mode & 0o777 == 0o644
    assert not (tmp_path / "config" / "openvrcardboard").exists()
    assert not (tmp_path / "home" / ".config" / "openvrcardboard").exists()
