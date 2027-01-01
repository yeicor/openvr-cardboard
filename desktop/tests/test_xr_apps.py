"""Generic XR application discovery, environment and launch tests."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest

from openvrcardboard import xr_apps
from openvrcardboard.config import AppConfig


def _desktop_entry(
    root: Path,
    desktop_id: str,
    name: str,
    exec_line: str,
    *,
    extra: str = "",
) -> Path:
    directory = root / "applications"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / desktop_id
    path.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={name}\n"
        f"Exec={exec_line}\n"
        f"{extra}",
        encoding="utf-8",
    )
    return path


def _fake_openxr_prefix(tmp_path: Path) -> Path:
    prefix = tmp_path / "openxr"
    (prefix / "lib").mkdir(parents=True)
    (prefix / "lib" / "libovrc_xr_capture.so").write_bytes(b"shim")
    manifest = prefix / "share" / "openxr" / "1" / "openxr_monado.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"runtime": {"library_path": "/runtime.so"}}\n', encoding="utf-8")
    return prefix


def test_parse_exec_command_handles_quotes_and_field_codes():
    assert xr_apps.parse_exec_command(
        'env FOO=bar "/opt/My App/run" --openxr %U --title "two words" %%'
    ) == (
        "env",
        "FOO=bar",
        "/opt/My App/run",
        "--openxr",
        "--title",
        "two words",
        "%",
    )
    assert xr_apps.parse_exec_command("") == ()
    assert xr_apps.parse_exec_command("app %F %f %u %i %c %k") == ("app",)


def test_discover_xr_applications_filters_precedence_and_sorting(tmp_path):
    home = tmp_path / "home-data"
    system = tmp_path / "system-data"
    # Higher-priority XDG data dir overrides the same desktop ID.
    _desktop_entry(
        home,
        "samplexr.desktop",
        "Sample XR",
        "sample-xr --openxr",
        extra="X-XR-Plugin=true\nCategories=Game;\n",
    )
    _desktop_entry(
        system,
        "samplexr.desktop",
        "Sample XR system copy",
        "system-sample-xr",
        extra="X-XR-Plugin=true\n",
    )
    _desktop_entry(
        system,
        "alpha.desktop",
        "Alpha Viewer",
        "alpha-viewer",
        extra="Categories=Graphics;XR;\n",
    )
    _desktop_entry(
        system,
        "plugin.desktop",
        "Plugin App",
        "ignored-generic",
        extra="X-XR-Plugin-Exec=plugin-run %U\n",
    )
    _desktop_entry(system, "plain.desktop", "Plain", "plain-app")
    _desktop_entry(
        system,
        "hidden.desktop",
        "Hidden XR",
        "hidden",
        extra="X-XR-Plugin=true\nHidden=true\n",
    )
    _desktop_entry(
        system,
        "missing.desktop",
        "Missing TryExec",
        "missing",
        extra="X-XR-Plugin=true\nTryExec=does-not-exist-ovrc\n",
    )
    # Nested desktop IDs follow the XDG dash convention.
    nested = system / "applications" / "vendor"
    nested.mkdir()
    (nested / "nested.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Nested XR\n"
        "Exec=nested-run\nX-OpenXR=true\n",
        encoding="utf-8",
    )

    apps = xr_apps.discover_xr_applications([home, system])

    assert [item.name for item in apps] == [
        "Alpha Viewer",
        "Nested XR",
        "Plugin App",
        "Sample XR",
    ]
    by_id = {item.id: item for item in apps}
    assert by_id["samplexr.desktop"].command == ("sample-xr", "--openxr")
    assert by_id["plugin.desktop"].command == ("plugin-run",)
    assert by_id["vendor-nested.desktop"].command == ("nested-run",)
    assert "hidden.desktop" not in by_id
    assert "missing.desktop" not in by_id


def test_discover_prefilter_matches_parser_edge_cases(tmp_path):
    home = tmp_path / "home-data"
    system = tmp_path / "system-data"
    # A non-XR entry in a higher-priority directory still shadows a lower one.
    _desktop_entry(home, "shadowed.desktop", "Plain override", "plain")
    _desktop_entry(
        system,
        "shadowed.desktop",
        "Shadowed XR",
        "shadowed-xr",
        extra="X-XR-Plugin=true\n",
    )
    # Categories are matched case-insensitively and may contain spaces.
    _desktop_entry(
        system,
        "category.desktop",
        "Category XR",
        "category-xr",
        extra="Categories = Graphics;OpenXR;\n",
    )
    # Line continuations are joined before parsing, including split keywords
    # and categories values.
    directory = system / "applications"
    (directory / "continued.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Continued XR\n"
        "Exec=continued-xr\n"
        "X-XR-\\\n"
        "Application=true\n",
        encoding="utf-8",
    )
    (directory / "continued-category.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Continued Category XR\n"
        "Exec=continued-category-xr\n"
        "Categories=Graphics;X\\\n"
        "R;\n",
        encoding="utf-8",
    )
    # A double backslash is not a continuation, so the next line is parsed
    # independently.
    (directory / "double-backslash.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Double Backslash XR\n"
        "Exec=double-backslash-xr\n"
        "Comment=ends with a literal backslash\\\\\n"
        "X-XR-Plugin=true\n",
        encoding="utf-8",
    )
    # Localized and commented category lines are ignored by the parser.
    _desktop_entry(
        system,
        "localized.desktop",
        "Localized Only",
        "localized-only",
        extra="Categories[fr]=XR;\n# Categories=VR;\n",
    )

    apps = xr_apps.discover_xr_applications([home, system])
    assert [item.name for item in apps] == [
        "Category XR",
        "Continued Category XR",
        "Continued XR",
        "Double Backslash XR",
    ]
    assert "shadowed.desktop" not in {item.id for item in apps}
    assert "localized.desktop" not in {item.id for item in apps}


def test_discover_keeps_sorted_path_precedence_for_same_root_ids(tmp_path):
    data = tmp_path / "data"
    applications = data / "applications"
    nested = applications / "vendor"
    nested.mkdir(parents=True)
    (applications / "vendor-shadow.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Top-level XR\n"
        "Exec=top-xr\nX-XR-Plugin=true\n",
        encoding="utf-8",
    )
    (nested / "shadow.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Nested XR\n"
        "Exec=nested-xr\nX-XR-Plugin=true\n",
        encoding="utf-8",
    )

    apps = xr_apps.discover_xr_applications([data])
    assert [item.name for item in apps] == ["Nested XR"]


def test_find_and_resolve_launch_targets(tmp_path):
    app = xr_apps.XRApplication(
        id="com.example.xr.desktop",
        name="Example XR",
        command=("example-xr", "--openxr"),
    )
    assert xr_apps.find_xr_application("com.example.xr.desktop", [app]) is app
    assert xr_apps.find_xr_application("com.example.xr", [app]) is app
    assert xr_apps.find_xr_application("example xr", [app]) is app
    assert xr_apps.find_xr_application("example-xr", [app]) is app
    assert xr_apps.find_xr_application("", [app]) is None

    assert xr_apps.resolve_launch_target(app) == (("example-xr", "--openxr"), app)
    command, found = xr_apps.resolve_launch_target("Example XR", [app])
    assert command == ("example-xr", "--openxr") and found is app
    command, found = xr_apps.resolve_launch_target(
        "Example XR --fullscreen", [app]
    )
    assert command == ("example-xr", "--openxr", "--fullscreen")
    assert found is app
    command, found = xr_apps.resolve_launch_target("example-xr --direct", [app])
    assert command == ("example-xr", "--direct") and found is app
    command, found = xr_apps.resolve_launch_target("/bin/custom --flag", [app])
    assert command == ("/bin/custom", "--flag") and found is None
    command, found = xr_apps.resolve_launch_target(["run-me", "arg"], [app])
    assert command == ("run-me", "arg") and found is None
    with pytest.raises(xr_apps.XRLaunchError):
        xr_apps.resolve_launch_target("  ")
    with pytest.raises(xr_apps.XRLaunchError):
        xr_apps.resolve_launch_target('"unterminated')

    unicode_app = xr_apps.XRApplication(
        id="unicode.desktop",
        name="Straße XR",
        command=("strasse-xr",),
    )
    assert xr_apps.resolve_launch_target(
        "STRASSE XR --fullscreen", [unicode_app]
    ) == (("strasse-xr", "--fullscreen"), unicode_app)


def test_build_openxr_environment_sets_runtime_shim_and_defaults(tmp_path):
    prefix = _fake_openxr_prefix(tmp_path)
    config = AppConfig()
    config.openxr.capture_host = "127.0.0.5"
    config.openxr.capture_port = 39999
    config.openxr.view_width = 2000
    config.openxr.view_height = 1000
    env = xr_apps.build_openxr_environment(
        config,
        prefix=prefix,
        base_env={
            "PATH": "/usr/bin",
            "LD_PRELOAD": "/custom/preload.so",
            "VK_DRIVER_FILES": "/custom/icd.json",
        },
    )
    manifest = prefix / "share" / "openxr" / "1" / "openxr_monado.json"
    shim = prefix / "lib" / "libovrc_xr_capture.so"
    assert env["XR_RUNTIME_JSON"] == str(manifest)
    assert env["LD_PRELOAD"] == f"{shim}:/custom/preload.so"
    assert env["OVRC_CAPTURE_HOST"] == "127.0.0.5"
    assert env["OVRC_CAPTURE_PORT"] == "39999"
    assert env["OVRC_CAPTURE_EYE_WIDTH"] == "1000"
    assert env["OVRC_CAPTURE_EYE_HEIGHT"] == "1000"
    assert env["OVRC_CAPTURE_FPS"] == "120"
    assert env["P_OVERRIDE_ACTIVE_CONFIG"] == "remote"
    assert env["XRT_COMPOSITOR_NULL"] == "1"
    assert env["VK_DRIVER_FILES"] == "/custom/icd.json"
    assert env["PATH"] == "/usr/bin"


def test_build_openxr_environment_preserves_explicit_runtime_and_errors(
    tmp_path,
):
    prefix = _fake_openxr_prefix(tmp_path)
    explicit = tmp_path / "custom-runtime.json"
    explicit.write_text("{}", encoding="utf-8")
    env = xr_apps.build_openxr_environment(
        None,
        prefix=prefix,
        base_env={"XR_RUNTIME_JSON": str(explicit)},
    )
    assert env["XR_RUNTIME_JSON"] == str(explicit)

    missing = tmp_path / "missing"
    with pytest.raises(xr_apps.XRLaunchError, match="not installed"):
        xr_apps.build_openxr_environment(None, prefix=missing, base_env={})

    no_shim = tmp_path / "no-shim"
    (no_shim / "share" / "openxr" / "1").mkdir(parents=True)
    (no_shim / "share" / "openxr" / "1" / "openxr_monado.json").write_text(
        "{}", encoding="utf-8"
    )
    with pytest.raises(xr_apps.XRLaunchError, match="capture shim"):
        xr_apps.build_openxr_environment(None, prefix=no_shim, base_env={})


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="Monado's Unix socket path limit does not apply on Windows",
)
def test_build_openxr_environment_discovers_short_monado_runtime_dir(
    tmp_path, monkeypatch
):
    prefix = _fake_openxr_prefix(tmp_path)
    short = tmp_path / "short-runtime"
    short.mkdir()
    monkeypatch.setattr(
        xr_apps, "discover_monado_runtime_directory", lambda: short
    )
    long_dir = str(tmp_path / ("x" * 120))
    env = xr_apps.build_openxr_environment(
        None,
        prefix=prefix,
        base_env={"XDG_RUNTIME_DIR": long_dir},
    )
    assert env["XDG_RUNTIME_DIR"] == str(short)

    # A fitting caller directory is left alone.
    fitting = tmp_path / "fit"
    fitting.mkdir()
    env = xr_apps.build_openxr_environment(
        None,
        prefix=prefix,
        base_env={"XDG_RUNTIME_DIR": str(fitting)},
    )
    assert env["XDG_RUNTIME_DIR"] == str(fitting)


def test_launch_xr_application_runs_with_built_environment(tmp_path):
    prefix = _fake_openxr_prefix(tmp_path)
    # The generated environment preloads the capture shim; point it at a real
    # shared library so the loader accepts the preload in this Python test.
    shim = prefix / "lib" / "libovrc_xr_capture.so"
    libc = next(
        (
            Path(candidate)
            for candidate in (
                "/lib/x86_64-linux-gnu/libc.so.6",
                "/lib64/libc.so.6",
                "/usr/lib/libc.so.6",
            )
            if Path(candidate).is_file()
        ),
        None,
    )
    if libc is None:
        pytest.skip("no system libc path available for a safe LD_PRELOAD stub")
    shim.unlink()
    shim.symlink_to(libc)
    output = tmp_path / "logs" / "app.log"
    marker = tmp_path / "env.txt"
    script = (
        "import os, pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_text("
        "os.environ.get('XR_RUNTIME_JSON','') + '|' + os.environ.get('OVRC_CAPTURE_PORT','')\n"
        ")\n"
        "print('launched ok')\n"
        "raise SystemExit(3)\n"
    )
    config = AppConfig()
    config.openxr.capture_port = 39123
    code = xr_apps.launch_xr_application(
        [sys.executable, "-c", script],
        config=config,
        env={
            "PATH": os.environ.get("PATH", ""),
            "VK_DRIVER_FILES": "/custom/icd.json",
        },
        prefix=prefix,
        wait=True,
        log_path=output,
    )
    assert code == 3
    manifest = prefix / "share" / "openxr" / "1" / "openxr_monado.json"
    assert marker.read_text(encoding="utf-8") == f"{manifest}|39123"
    assert "launched ok" in output.read_text(encoding="utf-8")


def test_launch_xr_application_reports_unusable_log_path(tmp_path):
    from openvrcardboard.xr_apps import XRLaunchError

    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(XRLaunchError, match="could not open launch log"):
        xr_apps.launch_xr_application(
            [sys.executable, "-c", "pass"],
            prefix=_fake_openxr_prefix(tmp_path),
            log_path=blocker / "launch.log",
        )


def test_launch_xr_application_reports_missing_executable(tmp_path):
    prefix = _fake_openxr_prefix(tmp_path)
    with pytest.raises(xr_apps.XRLaunchError, match="not found"):
        xr_apps.launch_xr_application(
            "definitely-not-an-installed-xr-app-ovrc",
            prefix=prefix,
            env={"PATH": "/nonexistent", "VK_DRIVER_FILES": "/icd.json"},
            wait=True,
        )


def test_format_application_list_is_human_readable():
    apps = [
        xr_apps.XRApplication("a.desktop", "Alpha", ("alpha", "--x")),
        xr_apps.XRApplication("b.desktop", "Beta", ("beta", "with space")),
    ]
    assert xr_apps.format_application_list(apps).splitlines() == [
        "a.desktop\tAlpha\talpha --x",
        "b.desktop\tBeta\tbeta 'with space'",
    ]


def test_xr_discovery_benchmark_reports_finite_metrics(tmp_path):
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "benchmark_xr_discovery.py"
    )
    assert script.is_file()
    spec = importlib.util.spec_from_file_location("_benchmark_xr", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_benchmark(
        Path(__file__).resolve().parents[2],
        iterations=1,
        repeats=1,
    )
    assert result["entries"] == 241
    assert isinstance(result["discover_us"], float)
    assert math.isfinite(result["discover_us"])
    assert result["discover_us"] > 0.0


def test_build_openxr_environment_does_not_preload_shim_when_manifest_uses_it(tmp_path):
    prefix = _fake_openxr_prefix(tmp_path)
    shim = prefix / "lib" / "libovrc_xr_capture.so"
    manifest = prefix / "share" / "openxr" / "1" / "openxr_monado.json"
    manifest.write_text(
        json.dumps({"runtime": {"library_path": str(shim)}}) + "\n",
        encoding="utf-8",
    )
    env = xr_apps.build_openxr_environment(
        AppConfig(), prefix=prefix, base_env={"PATH": "/usr/bin"}
    )
    assert env["XR_RUNTIME_JSON"] == str(manifest)
    assert "LD_PRELOAD" not in env
