#!/usr/bin/env python3
"""Measure cold CLI startup for quick desktop commands.

Each command runs in a fresh Python process with isolated HOME/XDG directories
and a temporary configuration path, so the real user configuration is never
read or modified. The harness reports median subprocess wall time (process
launch, imports and command execution) for version/help, configuration and XR
listing commands.

Examples:

    cd desktop
    python ../scripts/benchmark_startup.py
    python ../scripts/benchmark_startup.py --repo /path/to/checkout --samples 9
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"


def _isolated_env(desktop_root: Path, root: Path) -> dict[str, str]:
    home = root / "home"
    config = root / "config"
    data_home = root / "data"
    data_dirs = root / "data-dirs"
    cache = root / "cache"
    for directory in (home, config, data_home, data_dirs, cache):
        directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(desktop_root) + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["APPDATA"] = str(home / "AppData" / "Roaming")
    env["LOCALAPPDATA"] = str(home / "AppData" / "Local")
    env["XDG_CONFIG_HOME"] = str(config)
    env["XDG_DATA_HOME"] = str(data_home)
    env["XDG_DATA_DIRS"] = str(data_dirs)
    env["XDG_CACHE_HOME"] = str(cache)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("OPENVRCARDBOARD_CONFIG_DIR", None)
    return env


def _run_command(
    command: list[str], *, desktop_root: Path, env: dict[str, str]
) -> float:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(desktop_root),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}: "
            + " ".join(command)
        )
    return elapsed_ms


def measure(
    repo_root: Path,
    *,
    samples: int = 7,
    warmups: int = 1,
) -> dict[str, object]:
    desktop_root = (repo_root / "desktop").resolve()
    if not (desktop_root / "openvrcardboard").is_dir():
        raise RuntimeError(f"desktop package not found under {repo_root}")
    with tempfile.TemporaryDirectory(prefix="openvrcardboard-startup-bench-") as raw:
        root = Path(raw)
        env = _isolated_env(desktop_root, root)
        config_path = root / "config" / "config.json"
        save_path = root / "config" / "saved.json"
        commands: dict[str, list[str]] = {
            "version": [sys.executable, "-m", "openvrcardboard", "--version"],
            "help": [sys.executable, "-m", "openvrcardboard", "--help"],
            "print_config": [
                sys.executable,
                "-m",
                "openvrcardboard",
                "--config",
                str(config_path),
                "--print-config",
            ],
            "save_config": [
                sys.executable,
                "-m",
                "openvrcardboard",
                "--config",
                str(save_path),
                "--save-config",
            ],
            "list_xr_apps": [
                sys.executable,
                "-m",
                "openvrcardboard",
                "--list-xr-apps",
                "--json",
            ],
        }
        timings: dict[str, list[float]] = {name: [] for name in commands}
        for _ in range(max(0, warmups)):
            for command in commands.values():
                _run_command(command, desktop_root=desktop_root, env=env)
        for _ in range(max(1, samples)):
            for name, command in commands.items():
                timings[name].append(
                    _run_command(command, desktop_root=desktop_root, env=env)
                )
    report: dict[str, object] = {
        "samples": max(1, samples),
        "warmups": max(0, warmups),
        "commands": {},
        "medians_ms": {},
    }
    command_report: dict[str, dict[str, object]] = {}
    medians: dict[str, float] = {}
    for name, values in timings.items():
        median = round(float(statistics.median(values)), 3)
        medians[name] = median
        command_report[name] = {
            "median_ms": median,
            "min_ms": round(min(values), 3),
            "max_ms": round(max(values), 3),
            "samples_ms": [round(value, 3) for value in values],
        }
    report["commands"] = command_report
    report["medians_ms"] = medians
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = measure(
        args.repo,
        samples=max(1, int(args.samples)),
        warmups=max(0, int(args.warmups)),
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
