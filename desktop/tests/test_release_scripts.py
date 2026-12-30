"""Unit coverage for the release asset and SBOM generators."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_release_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


prepare_release = _load("prepare_release")
generate_sbom = _load("generate_sbom")
install_driver = _load("install_driver")


def _fixture_assets(tmp_path: Path) -> Path:
    assets = tmp_path / "build-assets"

    def write(relative: str, content: bytes = b"data") -> None:
        path = assets / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    write("package-windows/OpenVR-Cardboard-1.2.3-Setup.exe")
    write("package-windows/openvrcardboard.zip")
    write("package-linux/openvrcardboard.tar.gz")
    write("package-linux/openvrcardboard-1.2.3-linux-x86_64.AppImage")
    write("desktop-package/openvrcardboard-1.2.3-py3-none-any.whl")
    write("desktop-package/openvrcardboard-1.2.3.tar.gz")
    write("demo-linux/openxr-simple-example-linux-x64.tar.gz")
    write("demo-windows/openxr-simple-example-windows-x64.zip")
    # upload-artifact strips the uploaded directory, so CI driver artifacts
    # contain these files at their root rather than under openvrcardboard/.
    write("driver-linux-x64/driver.vrdrivermanifest")
    write("driver-windows-x64/driver.vrdrivermanifest")
    return assets


def test_prepare_release_flattens_names_and_archives_drivers(tmp_path):
    assets = _fixture_assets(tmp_path)
    apk = tmp_path / "app-release.apk"
    apk.write_bytes(b"apk")
    output = tmp_path / "release-upload"

    paths = prepare_release.collect(assets, apk, output, "1.2.3")
    names = {path.name for path in paths}

    assert len(paths) == 10
    assert "OpenVR-Cardboard-1.2.3-windows-x64-Setup.exe" in names
    assert "OpenVR-Cardboard-1.2.3-linux-x86_64.AppImage" in names
    assert "OpenVR-Cardboard-1.2.3-android.apk" in names
    assert "openvrcardboard-1.2.3.tar.gz" in names
    assert not any(name.endswith(".whl") for name in names)
    assert "openxr-simple-example-1.2.3-linux-x86_64.tar.gz" in names
    assert "openxr-simple-example-1.2.3-windows-x64.zip" in names
    assert "openvrcardboard-steamvr-driver-1.2.3-linux-x64.tar.gz" in names
    assert "openvrcardboard-steamvr-driver-1.2.3-windows-x64.zip" in names
    assert all(path.parent == output for path in paths)

    with tarfile.open(output / "openvrcardboard-steamvr-driver-1.2.3-linux-x64.tar.gz") as archive:
        assert "openvrcardboard/driver.vrdrivermanifest" in archive.getnames()
    with zipfile.ZipFile(output / "openvrcardboard-steamvr-driver-1.2.3-windows-x64.zip") as archive:
        assert "openvrcardboard/driver.vrdrivermanifest" in archive.namelist()


def test_prepare_release_ignores_python_wheel(tmp_path):
    assets = _fixture_assets(tmp_path)
    pure_wheel = assets / "desktop-package" / "openvrcardboard-1.2.3-py3-none-any.whl"
    pure_wheel.unlink()
    pure_wheel.with_name(
        "openvrcardboard-1.2.3-cp312-cp312-linux_x86_64.whl"
    ).write_bytes(b"wheel")
    output = tmp_path / "out"
    prepare_release.collect(assets, None, output, "1.2.3")
    assert not list(output.glob("*.whl"))
    assert (output / "openvrcardboard-1.2.3.tar.gz").is_file()


def test_prepare_release_reports_missing_linux_demo(tmp_path):
    assets = _fixture_assets(tmp_path)
    (assets / "demo-linux" / "openxr-simple-example-linux-x64.tar.gz").unlink()
    with pytest.raises(prepare_release.ReleaseError, match="Linux OpenXR demo"):
        prepare_release.collect(assets, None, tmp_path / "out", "1.2.3")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="package_demo_linux.sh runs under a POSIX bash/tar environment",
)
def test_package_demo_linux_script_creates_standalone_bundle(tmp_path):
    prefix = tmp_path / "openxr"
    (prefix / "bin").mkdir(parents=True)
    for name in ("openxr-example", "monado-service"):
        binary = prefix / "bin" / name
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        binary.chmod(0o755)
    (prefix / "lib").mkdir()
    for name in ("libopenxr_loader.so.1", "libopenxr_monado.so", "libmonado.so"):
        (prefix / "lib" / name).write_bytes(b"library")
    manifest = prefix / "share" / "openxr" / "1" / "openxr_monado.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    docs = prefix / "share" / "doc" / "openxr-simple-example"
    docs.mkdir(parents=True)
    (docs / "LICENSE").write_text("license", encoding="utf-8")
    (docs / "Readme.md").write_text("readme", encoding="utf-8")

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

    assert output.is_file()
    with tarfile.open(output) as archive:
        members = {member.name: member for member in archive.getmembers()}
        root = "openxr-simple-example"
        for name in (
            f"{root}/openxr-example",
            f"{root}/bin/openxr-example",
            f"{root}/bin/monado-service",
            f"{root}/lib/libopenxr_loader.so.1",
            f"{root}/share/openxr/1/openxr_monado.json",
            f"{root}/LICENSE",
            f"{root}/Readme.md",
            f"{root}/README.txt",
        ):
            assert name in members
        assert members[f"{root}/openxr-example"].mode & 0o111
        assert members[f"{root}/bin/openxr-example"].mode & 0o111
        wrapper = archive.extractfile(f"{root}/openxr-example")
        assert wrapper is not None
        text = wrapper.read().decode("utf-8")
        assert "XR_RUNTIME_JSON" in text
        assert "bin/openxr-example" in text
        assert "ovrc_apply_openxr_vulkan_environment" in text
        assert "VK_DRIVER_FILES" in text
        assert "__NV_PRIME_RENDER_OFFLOAD" in text
        assert "__GLX_VENDOR_LIBRARY_NAME" in text
        assert "libovrc_xr_capture.so" in text


def test_prepare_release_reports_missing_windows_installer(tmp_path):
    assets = _fixture_assets(tmp_path)
    (assets / "package-windows" / "OpenVR-Cardboard-1.2.3-Setup.exe").unlink()
    with pytest.raises(prepare_release.ReleaseError, match="Windows installer"):
        prepare_release.collect(assets, None, tmp_path / "out", "1.2.3")


def test_prepare_release_accepts_nested_driver_artifact(tmp_path):
    assets = _fixture_assets(tmp_path)
    nested = assets / "driver-linux-x64" / "openvrcardboard"
    manifest = assets / "driver-linux-x64" / "driver.vrdrivermanifest"
    nested.mkdir()
    manifest.rename(nested / manifest.name)

    output = tmp_path / "out"
    prepare_release.collect(assets, None, output, "1.2.3")
    with tarfile.open(
        output / "openvrcardboard-steamvr-driver-1.2.3-linux-x64.tar.gz"
    ) as archive:
        assert "openvrcardboard/driver.vrdrivermanifest" in archive.getnames()


def test_prepare_release_reports_missing_driver(tmp_path):
    assets = _fixture_assets(tmp_path)
    (assets / "driver-linux-x64" / "driver.vrdrivermanifest").unlink()
    with pytest.raises(prepare_release.ReleaseError, match="SteamVR driver"):
        prepare_release.collect(assets, None, tmp_path / "out", "1.2.3")


def test_prepare_release_main_reports_errors(tmp_path, capsys):
    assert prepare_release.main(
        [
            "--build-assets",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "out"),
            "--version",
            "1.2.3",
        ]
    ) == 2
    assert "error:" in capsys.readouterr().err


def test_sbom_components_are_sorted_and_have_purls(tmp_path):
    lock = tmp_path / "uv.lock"
    lock.write_text(
        """
version = 1
[[package]]
name = "zeta"
version = "2.0"

[[package]]
name = "alpha_pkg"
version = "1.0"
"""
    )
    components = generate_sbom.components_from_lock(lock)
    assert [item["name"] for item in components] == ["alpha_pkg", "zeta"]
    assert components[0]["purl"] == "pkg:pypi/alpha-pkg@1.0"


def test_sbom_is_deterministic(tmp_path):
    components = [{"type": "library", "name": "a", "version": "1", "purl": "pkg:pypi/a@1"}]
    first = generate_sbom.build_sbom(components, "1.2.3")
    second = generate_sbom.build_sbom(components, "1.2.3")
    assert first == second
    assert first["serialNumber"].startswith("urn:uuid:")
    assert first["metadata"]["component"]["version"] == "1.2.3"
    assert (
        generate_sbom.build_sbom(components, "1.2.4")["serialNumber"]
        != first["serialNumber"]
    )


def test_sbom_normalizes_purl_names_per_pep_503():
    assert (
        generate_sbom._purl("Alpha..Pkg__Core", "2.0")
        == "pkg:pypi/alpha-pkg-core@2.0"
    )


def test_calibrate_camera_rejects_non_positive_capture_dimensions():
    calibrate_camera = _load("calibrate_camera")
    with pytest.raises(SystemExit, match="--width and --height must be positive"):
        calibrate_camera.main(["--width", "0"])
    with pytest.raises(SystemExit, match="--fps must be positive"):
        calibrate_camera.main(["--fps", "0"])


def test_calibrate_camera_writes_calibration_atomically(tmp_path, monkeypatch):
    calibrate_camera = _load("calibrate_camera")
    target = tmp_path / "nested" / "camera_calibration.json"
    matrix = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
    distortion = [0.1, -0.2, 0.0, 0.0, 0.0]

    assert (
        calibrate_camera.write_calibration(
            target, 640, 480, matrix, distortion
        )
        == target
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["width"] == 640
    assert payload["height"] == 480
    assert payload["camera_matrix"] == matrix
    assert payload["distortion_coefficients"] == distortion
    assert list(target.parent.iterdir()) == [target]

    target.write_text("previous\n", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(calibrate_camera.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        calibrate_camera.write_calibration(
            target, 640, 480, matrix, distortion
        )
    assert target.read_text(encoding="utf-8") == "previous\n"
    assert list(target.parent.iterdir()) == [target]


def test_calibrate_camera_refines_capture_and_reports_outliers(
    tmp_path, monkeypatch, capsys
):
    import numpy as np

    from openvrcardboard.calibration import CalibrationResult, CameraModel

    calibrate_camera = _load("calibrate_camera")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    keys = iter([32] * 9)
    calls: list[bool] = []
    fast = np.zeros((54, 1, 2), dtype=np.float32)
    refined = np.ones((54, 1, 2), dtype=np.float32) * 7.5
    calibrate_calls: list[tuple] = []
    refine_failed = False

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, prop, value):
            return True

        def read(self):
            return True, frame

        def release(self):
            return None

    fake_cv2 = type(
        "FakeCV2",
        (),
        {
            "COLOR_BGR2GRAY": 6,
            "FONT_HERSHEY_SIMPLEX": 0,
            "LINE_AA": 16,
            "CAP_PROP_FRAME_WIDTH": 3,
            "CAP_PROP_FRAME_HEIGHT": 4,
            "CAP_PROP_FPS": 5,
            "error": RuntimeError,
            "VideoCapture": staticmethod(lambda index: FakeCapture()),
            "cvtColor": staticmethod(lambda image, code: image[:, :, 0]),
            "drawChessboardCorners": staticmethod(lambda *args: None),
            "putText": staticmethod(lambda *args: None),
            "imshow": staticmethod(lambda *args: None),
            "destroyAllWindows": staticmethod(lambda: None),
            "waitKey": staticmethod(lambda delay: next(keys)),
        },
    )

    def detect(gray, cols, rows, *, accurate=False):
        nonlocal refine_failed
        calls.append(bool(accurate))
        if accurate and not refine_failed:
            refine_failed = True
            return None
        return refined if accurate else fast

    def solve(views, image_size, cols, rows, square_mm):
        calibrate_calls.append((len(views), image_size, cols, rows, square_mm))
        assert all(np.array_equal(view, refined) for view in views)
        model = CameraModel(160, 120, 130.0, 130.0, 80.0, 60.0)
        return CalibrationResult(
            model,
            0.42,
            np.full(len(views), 0.42),
            rejected_indices=(1,),
        )

    output = tmp_path / "camera_calibration.json"
    monkeypatch.setattr(calibrate_camera, "load_cv2", lambda: fake_cv2)
    monkeypatch.setattr(calibrate_camera, "detect_chessboard", detect)
    monkeypatch.setattr(calibrate_camera, "calibrate_camera_views", solve)
    assert calibrate_camera.main(
        [
            "--width",
            "160",
            "--height",
            "120",
            "--cols",
            "9",
            "--rows",
            "6",
            "--samples",
            "8",
            "--output",
            str(output),
        ]
    ) == 0
    assert calls == [False, True] + [False, True] * 8
    assert calibrate_calls == [(8, (160, 120), 9, 6, 25.0)]
    assert output.is_file()
    text = capsys.readouterr().out
    assert "board moved while refining corners" in text
    assert "wrote " in text
    assert "reprojection RMS error: 0.420 px" in text
    assert "ignored 1 outlier view from the solve (2)" in text


def test_sbom_main_writes_json_and_rejects_a_missing_lock(tmp_path, capsys):
    lock = tmp_path / "uv.lock"
    lock.write_text(
        """
version = 1
[[package]]
name = "numpy"
version = "2.0"
"""
    )
    output = tmp_path / "sbom.json"
    assert generate_sbom.main(
        ["--lock", str(lock), "--version", "1.2.3", "--output", str(output)]
    ) == 0
    payload = json.loads(output.read_text())
    assert payload["bomFormat"] == "CycloneDX"
    assert payload["components"][0]["name"] == "numpy"
    assert generate_sbom.main(
        [
            "--lock",
            str(tmp_path / "missing.lock"),
            "--version",
            "1.2.3",
            "--output",
            str(output),
        ]
    ) == 2
    assert "could not read" in capsys.readouterr().err


def _driver_fixture(root: Path, version: str) -> Path:
    root.mkdir(parents=True)
    (root / "driver.vrdrivermanifest").write_text(
        json.dumps({"name": "openvrcardboard", "version": version}),
        encoding="utf-8",
    )
    (root / "bin").mkdir()
    (root / "bin" / "driver.so").write_bytes(version.encode("utf-8"))
    return root


def test_install_driver_backs_up_without_overwriting_older_backups(tmp_path):
    source = _driver_fixture(tmp_path / "source", "new")
    drivers = tmp_path / "SteamVR" / "drivers"
    destination = _driver_fixture(drivers / "openvrcardboard", "old")

    installed = install_driver.install(source, drivers, force=True)
    assert installed == destination
    assert json.loads(
        (destination / "driver.vrdrivermanifest").read_text(encoding="utf-8")
    )["version"] == "new"

    second_source = _driver_fixture(tmp_path / "source-2", "newer")
    install_driver.install(second_source, drivers, force=True)
    backups = sorted((drivers.parent / ".openvrcardboard-backups").iterdir())
    assert len(backups) == 2
    versions = {
        json.loads((backup / "driver.vrdrivermanifest").read_text(encoding="utf-8"))[
            "version"
        ]
        for backup in backups
    }
    assert versions == {"old", "new"}


def test_install_driver_copy_failure_preserves_destination_and_cleans_staging(
    tmp_path, monkeypatch
):
    source = _driver_fixture(tmp_path / "source", "new")
    drivers = tmp_path / "SteamVR" / "drivers"
    destination = _driver_fixture(drivers / "openvrcardboard", "old")

    def fail_copy(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(install_driver.shutil, "copytree", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        install_driver.install(source, drivers, force=True)

    assert json.loads(
        (destination / "driver.vrdrivermanifest").read_text(encoding="utf-8")
    )["version"] == "old"
    assert not list(drivers.glob(".openvrcardboard-staging-*"))
    assert not (drivers.parent / ".openvrcardboard-backups").exists()


def test_install_driver_restores_backup_when_swap_fails(tmp_path, monkeypatch):
    source = _driver_fixture(tmp_path / "source", "new")
    destination = tmp_path / "custom" / "my-driver"
    _driver_fixture(destination, "old")

    def fail_rename(self, target):
        raise OSError("rename failed")

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError, match="rename failed"):
        install_driver._install_directory(
            source,
            destination,
            force=True,
            require_manifest=False,
            staging_name=".staging-test",
            backup_root=destination.parent / ".openvrcardboard-backups",
        )

    assert json.loads(
        (destination / "driver.vrdrivermanifest").read_text(encoding="utf-8")
    )["version"] == "old"
    assert not (destination.parent / ".staging-test").exists()
    backups = destination.parent / ".openvrcardboard-backups"
    assert not backups.exists() or not list(backups.iterdir())
