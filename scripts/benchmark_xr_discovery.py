#!/usr/bin/env python3
"""Benchmark generic XR application discovery from XDG desktop entries.

The harness creates a deterministic tree of generic and XR desktop entries in
temporary directories, then measures ``discover_xr_applications`` on that tree.
It never reads the user's real application list or configuration.

Example:

    cd desktop
    python ../scripts/benchmark_xr_discovery.py
    python ../scripts/benchmark_xr_discovery.py --iterations 10 --repeats 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _desktop_entry(name: str, categories: str, *, xr: bool = False) -> str:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        f"Name={name}",
        f"Name[de]={name} (DE)",
        f"Name[fr]={name} (FR)",
        f"Comment=Generic application fixture {name}",
        f"Comment[de]=Allgemeine Anwendung {name}",
        f"Comment[fr]=Application générique {name}",
        f"Exec=/usr/bin/{name.lower().replace(' ', '-')} %U",
        f"Categories={categories};",
        "StartupNotify=true",
        "Terminal=false",
        f"Icon={name.lower().replace(' ', '-')}",
    ]
    for locale in ("de", "fr", "es", "it", "pt", "ru", "ja", "zh"):
        lines.append(f"GenericName[{locale}]=Fixture {locale}")
        lines.append(f"Keywords[{locale}]=fixture;{locale};desktop;")
        lines.append(f"Comment[{locale}]=Generated desktop entry {locale}")
    if xr:
        lines.extend(("X-XR-Plugin=true", "X-XR-Plugin-Exec=fixture-xr --openxr %U"))
    return "\n".join(lines) + "\n"


def _write_fixture(root: Path, *, count: int, offset: int = 0) -> None:
    applications = root / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        number = offset + index
        nested = index % 5 == 0
        directory = applications / f"vendor{index % 7}" if nested else applications
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"fixture-{number:03d}.desktop"
        (directory / filename).write_text(
            _desktop_entry(f"Fixture App {number}", "Graphics;Utility"),
            encoding="utf-8",
        )
    xr_dir = root.parent / "xr-data"
    xr_apps = xr_dir / "applications"
    xr_apps.mkdir(parents=True, exist_ok=True)
    (xr_apps / "fixture-xr.desktop").write_text(
        _desktop_entry("Fixture XR", "Graphics;XR", xr=True),
        encoding="utf-8",
    )


def _measure_us(fn, iterations: int, repeats: int, warmups: int = 1) -> float:
    for _ in range(min(warmups, iterations)):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - started) / iterations * 1e6)
    return round(float(statistics.median(samples)), 3)


def run_benchmark(
    repo_root: Path = REPO_ROOT,
    *,
    iterations: int = 5,
    repeats: int = 3,
) -> dict:
    desktop_root = (repo_root / "desktop").resolve()
    if not (desktop_root / "openvrcardboard").is_dir():
        raise RuntimeError(f"desktop package not found under {repo_root}")
    if str(desktop_root) not in sys.path:
        sys.path.insert(0, str(desktop_root))
    from openvrcardboard import xr_apps

    with tempfile.TemporaryDirectory(prefix="openvrcardboard-xr-bench-") as raw:
        root = Path(raw)
        home = root / "home-data"
        system = root / "system-data"
        _write_fixture(home, count=60)
        _write_fixture(system, count=180, offset=60)
        xr_root = root / "xr-data"
        dirs = [home, system, xr_root]
        apps = xr_apps.discover_xr_applications(dirs)
        if [item.id for item in apps] != ["fixture-xr.desktop"]:
            raise RuntimeError("benchmark fixture did not discover its XR entry")
        discover_us = _measure_us(
            lambda: xr_apps.discover_xr_applications(dirs),
            iterations,
            repeats,
        )
    return {
        "iterations": iterations,
        "repeats": repeats,
        "platform": sys.platform,
        "entries": 241,
        "discover_us": discover_us,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--iterations and --repeats must be positive")
    result = run_benchmark(
        args.repo,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
