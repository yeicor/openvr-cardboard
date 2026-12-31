import json
import os
from pathlib import Path

import numpy as np
import pytest

from openvrcardboard.calibration import (
    CalibrationResult,
    CameraCalibrationStore,
    CameraModel,
    _distort_normalized,
    _distortion_coefficients,
    _undistort_normalized,
    assess_calibration_coverage,
    calibrate_camera_views,
    camera_model_for_config,
    camera_pose,
    checkerboard_object_points,
    detect_chessboard,
    direction_from_pixel,
    local_point_from_pixel,
    optical_point_to_play,
)
from openvrcardboard.config import CameraConfig
from openvrcardboard.mathutil import OPTICAL_TO_VIEW, rotate

BASE = Path(__file__).resolve().parent


def test_estimate_centres_principal_point_and_fov():
    model = CameraModel.estimate(1280, 720, 90.0)
    assert model.cx == pytest.approx(640.0)
    assert model.cy == pytest.approx(360.0)
    # A 90° horizontal FOV means fx equals half the width.
    assert model.fx == pytest.approx(640.0)
    assert model.fy == pytest.approx(640.0)


def test_project_and_unproject_roundtrip():
    model = CameraModel.estimate(640, 480)
    optical = np.array([0.2, -0.15, 2.5])
    u, v = model.project(optical)
    recovered = model.unproject(u, v, 2.5)
    assert recovered == pytest.approx(optical)


def test_scale_changes_intrinsics_proportionally():
    model = CameraModel.estimate(1280, 720)
    scaled = model.scaled(640, 360)
    assert scaled.width == 640
    assert scaled.height == 360
    assert scaled.fx == pytest.approx(model.fx / 2)
    assert scaled.fy == pytest.approx(model.fy / 2)
    assert scaled.cx == pytest.approx(model.cx / 2)
    assert scaled.cy == pytest.approx(model.cy / 2)


def test_save_load_roundtrip_and_scaling(tmp_path):
    model = CameraModel(1280, 720, 900.0, 910.0, 640.0, 360.0, [0.1, -0.2, 0.0, 0.0, 0.05])
    path = model.save(tmp_path / "camera_calibration.json")
    values = json.loads(path.read_text())
    assert values["camera_matrix"][0][0] == pytest.approx(900.0)

    loaded = CameraModel.load(path, 1280, 720)
    assert loaded.fx == pytest.approx(900.0)
    assert loaded.distortion[:2] == pytest.approx([0.1, -0.2])

    smaller = CameraModel.load(path, 640, 360)
    assert smaller.fx == pytest.approx(450.0)
    assert smaller.cx == pytest.approx(320.0)


def test_load_file_without_dimensions_is_rejected(tmp_path):
    path = tmp_path / "missing_dimensions.json"
    path.write_text(
        json.dumps(
            {
                "camera_matrix": [
                    [900.0, 0.0, 640.0],
                    [0.0, 910.0, 360.0],
                    [0.0, 0.0, 1.0],
                ],
                "distortion_coefficients": [0.1, -0.2, 0.0, 0.0, 0.05],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="width and height"):
        CameraModel.load(path, 640, 360)


def test_store_rejects_entry_without_dimensions(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "cameras": {
                    "phone:Missing:0": {
                        "camera_matrix": [
                            [900.0, 0.0, 640.0],
                            [0.0, 910.0, 360.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "distortion_coefficients": [0.0] * 5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    store = CameraCalibrationStore(path)
    assert store.get("phone:Missing:0", 640, 360) is None


def test_direct_constructor_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="invalid calibration dimensions"):
        CameraModel(0, -5, 900.0, 900.0, 10.0, 10.0)


def test_checkerboard_object_points_are_row_major():
    points = checkerboard_object_points(cols=3, rows=2, square_mm=25.0)
    assert points.shape == (6, 3)
    # OpenCV returns chessboard corners row by row, so X varies fastest.
    np.testing.assert_allclose(
        points[:3, :2], [[0.0, 0.0], [25.0, 0.0], [50.0, 0.0]]
    )
    np.testing.assert_allclose(
        points[3:, :2], [[0.0, 25.0], [25.0, 25.0], [50.0, 25.0]]
    )
    assert np.all(points[:, 2] == 0.0)


def test_calibrate_camera_views_recovers_synthetic_intrinsics():
    cv2 = pytest.importorskip("cv2")
    cols, rows, square = 5, 4, 30.0
    truth = CameraModel(640, 480, 600.0, 600.0, 320.0, 240.0)
    object_points = checkerboard_object_points(cols, rows, square).astype(np.float64)
    poses = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 600.0])),
        (np.array([0.5, 0.0, 0.0]), np.array([-40.0, 10.0, 650.0])),
        (np.array([0.0, 0.6, 0.0]), np.array([30.0, -20.0, 700.0])),
        (np.array([0.4, 0.5, 0.0]), np.array([0.0, 30.0, 750.0])),
        (np.array([-0.5, 0.3, 0.0]), np.array([20.0, 0.0, 680.0])),
        (np.array([0.2, -0.6, 0.0]), np.array([-20.0, -30.0, 620.0])),
    ]
    views = []
    for rvec, tvec in poses:
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, truth.matrix, np.zeros(5)
        )
        views.append(projected.astype(np.float32))
    model, rms, errors = calibrate_camera_views(views, (640, 480), cols, rows, square)
    # The old column-major object points produced an rms of ~5e5 and nonsense
    # intrinsics for these exact synthetic views.
    assert rms < 0.1
    assert np.max(errors) < 0.1
    assert model.fx == pytest.approx(600.0, rel=1e-3)
    assert model.fy == pytest.approx(600.0, rel=1e-3)
    assert model.cx == pytest.approx(320.0, abs=0.5)
    assert model.cy == pytest.approx(240.0, abs=0.5)


def _synthetic_chessboard_views(include_corruption: bool = False):
    cv2 = pytest.importorskip("cv2")
    cols, rows, square = 5, 4, 30.0
    truth = CameraModel(640, 480, 600.0, 600.0, 320.0, 240.0)
    object_points = checkerboard_object_points(cols, rows, square).astype(
        np.float64
    )
    poses = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 600.0])),
        (np.array([0.5, 0.0, 0.0]), np.array([-40.0, 10.0, 650.0])),
        (np.array([0.0, 0.6, 0.0]), np.array([30.0, -20.0, 700.0])),
        (np.array([0.4, 0.5, 0.0]), np.array([0.0, 30.0, 750.0])),
        (np.array([-0.5, 0.3, 0.0]), np.array([20.0, 0.0, 680.0])),
        (np.array([0.2, -0.6, 0.0]), np.array([-20.0, -30.0, 620.0])),
        (np.array([0.3, 0.3, 0.0]), np.array([10.0, 20.0, 720.0])),
    ]
    views = []
    for rvec, tvec in poses:
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, truth.matrix, np.zeros(5)
        )
        views.append(projected.astype(np.float32))
    if include_corruption:
        rng = np.random.default_rng(1)
        views[3] = views[3] + rng.normal(0.0, 8.0, views[3].shape).astype(
            np.float32
        )
    return cv2, cols, rows, square, object_points, views


def test_calibrate_camera_views_rejects_gross_outlier_view():
    cv2, cols, rows, square, object_points, views = _synthetic_chessboard_views(
        include_corruption=True
    )
    result = calibrate_camera_views(
        views, (640, 480), cols, rows, square
    )
    assert isinstance(result, CalibrationResult)
    assert isinstance(result, tuple)
    assert len(result) == 3
    model, rms, errors = result
    assert result.rejected_indices == (3,)
    assert errors.shape == (len(views),)
    assert errors[3] > 2.0
    assert rms < 0.1
    assert model.fx == pytest.approx(600.0, rel=1e-3)
    assert model.fy == pytest.approx(600.0, rel=1e-3)
    assert model.cx == pytest.approx(320.0, abs=0.5)
    assert model.cy == pytest.approx(240.0, abs=0.5)

    # Solving all views without outlier rejection is strongly biased by the
    # same bad capture; the robust solve above must be much closer to truth.
    object_views = [object_points.astype(np.float32) for _ in views]
    naive_rms, naive_matrix, _, _, _ = cv2.calibrateCamera(
        object_views, views, (640, 480), None, None
    )
    assert naive_rms > 1.0
    assert abs(float(naive_matrix[0, 0]) - 600.0) > 10.0


def test_calibrate_camera_views_keeps_last_three_views():
    _, cols, rows, square, _, views = _synthetic_chessboard_views(
        include_corruption=True
    )
    result = calibrate_camera_views(views[:3], (640, 480), cols, rows, square)
    assert result.rejected_indices == ()
    assert result[2].shape == (3,)


def _quad_grid_view(quad, cols=5, rows=4):
    top_left, top_right, bottom_left, bottom_right = (
        np.asarray(point, dtype=np.float64) for point in quad
    )
    points = []
    for row in range(rows):
        vertical = row / (rows - 1)
        for column in range(cols):
            horizontal = column / (cols - 1)
            top = top_left + (top_right - top_left) * horizontal
            bottom = bottom_left + (bottom_right - bottom_left) * horizontal
            points.append(top + (bottom - top) * vertical)
    return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)


def test_calibration_rejects_non_object_root_payloads():
    for payload in (None, [], ["width", 640, "height", 480]):
        with pytest.raises(ValueError, match="root is not an object"):
            CameraModel.from_dict(payload)


def test_assess_calibration_coverage_ignores_overflowing_views():
    coverage = assess_calibration_coverage(
        [[[10**400, 0.0], [1.0, 2.0]]], (640, 480), 5, 4
    )
    assert coverage.zone_count == 0
    assert coverage.min_scale == 0.0


def test_assess_calibration_coverage_tracks_zones_tilt_and_scale():
    # Top-left tilted board, centre board and a larger bottom-right close-up.
    top_left = _quad_grid_view(
        [(20, 10), (150, 30), (10, 100), (120, 130)]
    )
    centre = _quad_grid_view(
        [(240, 190), (400, 210), (250, 310), (390, 330)]
    )
    bottom_right = _quad_grid_view(
        [(430, 300), (630, 320), (410, 470), (610, 480)]
    )
    coverage = assess_calibration_coverage(
        [top_left, centre, bottom_right], (640, 480), 5, 4
    )
    assert coverage.zone_count == 3
    assert coverage.zones[0] and coverage.zones[4] and coverage.zones[8]
    assert coverage.tilt_directions >= 2
    assert 0.0 < coverage.min_scale < coverage.max_scale
    # Non-finite/malformed views are ignored rather than poisoning the hint.
    bad = np.full((20, 1, 2), np.nan, dtype=np.float32)
    same = assess_calibration_coverage([bad], (640, 480), 5, 4)
    assert same.zone_count == 0
    assert same.min_scale == 0.0


def _chessboard_board(width=1280, height=720, square=80):
    cols, rows = 9, 6
    board = np.full((height, width), 255, dtype=np.uint8)
    x0 = (width - (cols + 1) * square) // 2
    y0 = (height - (rows + 1) * square) // 2
    for row in range(rows + 1):
        for column in range(cols + 1):
            if (row + column) % 2:
                y = y0 + row * square
                x = x0 + column * square
                board[y : y + square, x : x + square] = 0
    return board


def test_detect_chessboard_downscales_live_preview_and_refines(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    calls: list[tuple[tuple[int, ...], int]] = []
    refine_calls: list[tuple[int, ...]] = []
    original = cv2.findChessboardCornersSB
    original_subpix = cv2.cornerSubPix

    def recording_detector(image, pattern, flags=0):
        calls.append((tuple(image.shape), flags))
        return original(image, pattern, flags=flags)

    def recording_subpix(image, corners, *args):
        refine_calls.append(tuple(image.shape))
        return original_subpix(image, corners, *args)

    board = _chessboard_board()
    monkeypatch.setattr(cv2, "findChessboardCornersSB", recording_detector)
    monkeypatch.setattr(cv2, "cornerSubPix", recording_subpix)
    fast = detect_chessboard(board, 9, 6)
    accurate = detect_chessboard(board, 9, 6, accurate=True)
    assert fast is not None and accurate is not None
    assert fast.shape == (54, 1, 2)
    assert accurate.shape == (54, 1, 2)
    # Live preview detects at a capped 640 px long side, then refines the
    # scaled-back corners on the full-resolution grayscale frame.
    assert calls[0][0] == (360, 640)
    assert refine_calls[0] == (720, 1280)
    # Captures search the full-resolution frame directly and still refine.
    assert calls[1][0] == (720, 1280)
    assert refine_calls[1] == (720, 1280)
    accuracy_bit = int(getattr(cv2, "CALIB_CB_ACCURACY", 0))
    assert all(flags & accuracy_bit == 0 for _, flags in calls)
    assert np.max(np.abs(fast - accurate)) < 1.0


def test_detect_chessboard_falls_back_to_full_resolution(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    calls: list[tuple[int, ...]] = []
    original = cv2.findChessboardCornersSB

    def recording_detector(image, pattern, flags=0):
        calls.append(tuple(image.shape))
        if image.shape[1] <= 640:
            return False, None
        return original(image, pattern, flags=flags)

    board = _chessboard_board()
    monkeypatch.setattr(cv2, "findChessboardCornersSB", recording_detector)
    corners = detect_chessboard(board, 9, 6)
    assert corners is not None
    assert corners.shape == (54, 1, 2)
    # A distant/small board that the downscaled pass misses still triggers a
    # full-resolution attempt instead of failing the preview.
    assert calls == [(360, 640), (720, 1280)]


def test_load_rejects_implausible_intrinsics_and_falls_back(tmp_path):
    path = tmp_path / "camera_calibration.json"
    path.write_text(
        json.dumps(
            {
                "width": 1280,
                "height": 720,
                "camera_matrix": [
                    [810.448, 0.0, 770.047],
                    [0.0, 174.475, 87.916],
                    [0.0, 0.0, 1.0],
                ],
                "distortion_coefficients": [
                    0.773607,
                    -0.039455,
                    0.197843,
                    -0.511797,
                    0.0,
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="implausible"):
        CameraModel.load(path, 1280, 720)

    config = CameraConfig(
        width=1280,
        height=720,
        calibration_file=str(path),
        horizontal_fov_deg=90.0,
    )
    model, warnings = camera_model_for_config(config, tmp_path)
    assert model.fx == pytest.approx(640.0)
    assert model.fy == pytest.approx(640.0)
    assert any("unusable" in text and "default" in text for text in warnings)


def test_store_get_rejects_implausible_calibration(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "cameras": {
                    "phone:Bad:0": {
                        "width": 1280,
                        "height": 720,
                        "camera_matrix": [
                            [810.448, 0.0, 770.047],
                            [0.0, 174.475, 87.916],
                            [0.0, 0.0, 1.0],
                        ],
                        "distortion_coefficients": [0.0] * 5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    store = CameraCalibrationStore(path)
    assert store.get("phone:Bad:0", 1280, 720) is None


@pytest.mark.parametrize(
    "intrinsics",
    [
        (900.0, 900.0, float("nan"), 360.0),
        (0.0, 900.0, 640.0, 360.0),
        (900.0, 900.0, -5000.0, 360.0),
    ],
    ids=("non-finite", "non-positive-focal", "far-principal-point"),
)
def test_direct_constructor_validates_intrinsics(intrinsics):
    fx, fy, cx, cy = intrinsics
    with pytest.raises(ValueError):
        CameraModel(1280, 720, fx, fy, cx, cy)


def test_load_rejects_bad_matrix(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"width": 100, "height": 100, "camera_matrix": [[1, 2]]}))
    with pytest.raises(ValueError):
        CameraModel.load(path, 100, 100)


def test_model_for_config_falls_back_with_warning(tmp_path):
    config = CameraConfig(
        width=800, height=600, calibration_file="missing.json", horizontal_fov_deg=90.0
    )
    model, warnings = camera_model_for_config(config, tmp_path)
    assert model.width == 800
    assert model.height == 600
    assert model.fx == pytest.approx(400.0)
    assert warnings


def test_model_for_config_loads_file(tmp_path):
    CameraModel(800, 600, 500.0, 500.0, 400.0, 300.0).save(
        tmp_path / "camera_calibration.json"
    )
    config = CameraConfig(width=800, height=600)
    model, warnings = camera_model_for_config(config, tmp_path)
    assert not warnings
    assert model.fx == pytest.approx(500.0)


def test_calibration_store_keeps_one_entry_per_camera(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    store = CameraCalibrationStore(path)
    first = CameraModel(1280, 720, 900.0, 910.0, 640.0, 360.0, [0.1, 0.0, 0.0, 0.0, 0.0])
    second = CameraModel(1280, 720, 1000.0, 1010.0, 650.0, 370.0)
    assert store.count() == 0
    store.save("phone:One:0", first, "One rear camera")
    store.save("phone:Two:1", second, "Two rear camera")
    assert store.count() == 2

    reloaded = CameraCalibrationStore(path)
    assert reloaded.count() == 2
    one = reloaded.get("phone:One:0", 1280, 720)
    two = reloaded.get("phone:Two:1", 1280, 720)
    assert one is not None and one.fx == pytest.approx(900.0)
    assert two is not None and two.fx == pytest.approx(1000.0)
    assert reloaded.get("phone:Two:1", 640, 360).fx == pytest.approx(500.0)

    values = json.loads(path.read_text())
    assert values["version"] == 1
    assert values["cameras"]["phone:One:0"]["name"] == "One rear camera"
    assert not (tmp_path / "phone_calibrations.json.tmp").exists()


def test_calibration_store_reloads_external_changes(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    reader = CameraCalibrationStore(path)
    assert reader.get("phone:Test:0", 1280, 720) is None
    writer = CameraCalibrationStore(path)
    writer.save(
        "phone:Test:0",
        CameraModel(1280, 720, 950.0, 950.0, 640.0, 360.0),
    )
    model = reader.get("phone:Test:0", 640, 360)
    assert model is not None
    assert model.fx == pytest.approx(475.0)


def test_calibration_store_caches_models_and_invalidates(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    store = CameraCalibrationStore(path)
    store.save(
        "phone:Cache:0",
        CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0),
    )
    first = store.get("phone:Cache:0", 1280, 720)
    assert first is not None
    assert store.get("phone:Cache:0", 1280, 720) is first
    scaled = store.get("phone:Cache:0", 640, 360)
    assert scaled is not None and scaled is not first
    assert scaled.fx == pytest.approx(450.0)
    assert scaled.cx == pytest.approx(320.0)
    assert store.get("phone:Cache:0", 640, 360) is scaled

    writer = CameraCalibrationStore(path)
    writer.save(
        "phone:Cache:0",
        CameraModel(1280, 720, 1000.0, 1000.0, 640.0, 360.0),
    )
    refreshed = store.get("phone:Cache:0", 1280, 720)
    assert refreshed is not None and refreshed is not first
    assert refreshed.fx == pytest.approx(1000.0)


def test_calibration_store_revision_tracks_unreadable_files(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    store = CameraCalibrationStore(path)
    store.save(
        "phone:Rev:0",
        CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0),
    )
    valid_revision = store.revision
    path.write_text("{not json", encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert store.revision != valid_revision
    assert store.count() == 0
    assert store.get("phone:Rev:0", 1280, 720) is None


def test_calibration_store_transient_read_error_preserves_entries(
    tmp_path, monkeypatch
):
    path = tmp_path / "phone_calibrations.json"
    store = CameraCalibrationStore(path)
    store.save(
        "phone:One:0",
        CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0),
    )
    store.save(
        "phone:Two:1",
        CameraModel(1280, 720, 1000.0, 1000.0, 640.0, 360.0),
    )
    original_read_text = Path.read_text
    failures = {"remaining": 1}

    def flaky_read_text(self, *args, **kwargs):
        if self == path and failures["remaining"] > 0:
            failures["remaining"] -= 1
            raise OSError("temporary I/O failure")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read_text)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert store.count() == 0
    assert failures["remaining"] == 0
    # The store does not cache the failed read, so the next access retries
    # and recovers the existing entries without moving the file aside.
    assert store.count() == 2
    store.save(
        "phone:Three:2",
        CameraModel(1280, 720, 1100.0, 1100.0, 640.0, 360.0),
    )
    assert not list(tmp_path.glob("phone_calibrations.json.corrupt-*"))
    reloaded = CameraCalibrationStore(path)
    assert reloaded.count() == 3
    for key, fx in (
        ("phone:One:0", 900.0),
        ("phone:Two:1", 1000.0),
        ("phone:Three:2", 1100.0),
    ):
        model = reloaded.get(key, 1280, 720)
        assert model is not None and model.fx == pytest.approx(fx)


def test_calibration_store_unreadable_file_refuses_save(tmp_path, monkeypatch):
    path = tmp_path / "phone_calibrations.json"
    store = CameraCalibrationStore(path)
    store.save(
        "phone:One:0",
        CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0),
    )
    original_bytes = path.read_bytes()
    original_read_text = Path.read_text

    def failing_read_text(self, *args, **kwargs):
        if self == path:
            raise OSError("permission denied")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert store.count() == 0
    with pytest.raises(OSError, match="permission denied"):
        store.save(
            "phone:Two:1",
            CameraModel(1280, 720, 1000.0, 1000.0, 640.0, 360.0),
        )
    assert path.read_bytes() == original_bytes
    assert not list(tmp_path.glob("phone_calibrations.json.corrupt-*"))


def test_calibration_store_moves_a_corrupt_file_aside(tmp_path):
    path = tmp_path / "phone_calibrations.json"
    path.write_text("{not json", encoding="utf-8")
    store = CameraCalibrationStore(path)
    assert store.get("phone:Test:0", 1280, 720) is None
    store.save(
        "phone:Test:0",
        CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0),
    )
    backups = list(tmp_path.glob("phone_calibrations.json.corrupt-*"))
    assert len(backups) == 1
    assert backups[0].read_text() == "{not json"
    assert json.loads(path.read_text())["cameras"]["phone:Test:0"]
    assert list(tmp_path.glob(".*.tmp")) == []


def test_calibration_store_backup_avoids_existing_name_collision(
    tmp_path, monkeypatch
):
    path = tmp_path / "phone_calibrations.json"
    path.write_text("{not json", encoding="utf-8")
    stamp = "20260102-030405"
    monkeypatch.setattr(
        "openvrcardboard.calibration.time.strftime",
        lambda format_string: stamp,
    )
    existing_backup = tmp_path / f"{path.name}.corrupt-{stamp}"
    existing_backup.write_text("previous corrupt file", encoding="utf-8")
    store = CameraCalibrationStore(path)
    assert store.get("phone:Test:0", 1280, 720) is None
    store.save(
        "phone:Test:0",
        CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0),
    )
    assert existing_backup.read_text(encoding="utf-8") == "previous corrupt file"
    backups = [
        backup
        for backup in tmp_path.glob(f"{path.name}.corrupt-*")
        if backup != existing_backup
    ]
    assert [backup.name for backup in backups] == [
        f"{path.name}.corrupt-{stamp}-1"
    ]
    assert backups[0].read_text(encoding="utf-8") == "{not json"
    assert json.loads(path.read_text())["cameras"]["phone:Test:0"]


def test_camera_pose_default_looks_towards_origin():
    position, rotation = camera_pose(CameraConfig())
    assert position == pytest.approx([0.0, 1.5, -1.5])
    # Camera at -Z looking towards +Z means 180° around Y.
    forward = rotate(rotation, np.array([0.0, 0.0, -1.0]))
    assert forward == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)


def test_optical_to_play_maps_centre_ray_forward():
    position, rotation = camera_pose(CameraConfig())
    optical = np.array([0.0, 0.0, 2.0])
    world = optical_point_to_play(position, rotation, optical)
    # 2 m in front of the camera at z=-1.5 is z=+0.5 at camera height.
    assert world == pytest.approx([0.0, 1.5, 0.5], abs=1e-9)


def test_optical_down_is_world_down():
    position, rotation = camera_pose(CameraConfig())
    optical = np.array([0.0, 0.5, 2.0])  # +Y is down in optical coordinates
    world = optical_point_to_play(position, rotation, optical)
    assert world == pytest.approx([0.0, 1.0, 0.5], abs=1e-9)


def test_local_point_from_pixel_uses_intrinsics():
    position, rotation = camera_pose(CameraConfig())
    model = CameraModel.estimate(1280, 720)
    centre = local_point_from_pixel(model, position, rotation, 640, 360, 2.0)
    assert centre == pytest.approx([0.0, 1.5, 0.5], abs=1e-9)
    offset = local_point_from_pixel(model, position, rotation, 740, 360, 2.0)
    # Pixels to the right of the image are to the camera's right, which is
    # world -X for the default camera looking back at the player.
    assert offset[0] < centre[0]


def test_direction_from_pixel_points_into_play_space():
    _, rotation = camera_pose(CameraConfig())
    model = CameraModel.estimate(1280, 720)
    centre = direction_from_pixel(model, rotation, 640, 360)
    assert centre == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    right = direction_from_pixel(model, rotation, 1200, 360)
    # The default camera looks back at the player from -Z, so its right side
    # is world -X.
    assert right[0] < 0.0
    up = direction_from_pixel(model, rotation, 640, 100)
    assert up[1] > 0.0
    assert np.linalg.norm(right) == pytest.approx(1.0)


def test_optical_to_view_rotates_180_about_x():
    rotated = rotate(OPTICAL_TO_VIEW, np.array([0.0, 1.0, 0.0]))
    assert rotated == pytest.approx([0.0, -1.0, 0.0])
    rotated = rotate(OPTICAL_TO_VIEW, np.array([0.0, 0.0, 1.0]))
    assert rotated == pytest.approx([0.0, 0.0, -1.0])


@pytest.mark.parametrize(
    "distortion",
    [
        [-0.18, 0.04, 0.001, -0.002, 0.01],
        [-0.12, 0.02, -0.0005, 0.001, 0.0, 0.01, -0.003, 0.0008],
    ],
    ids=("plumb-bob", "rational"),
)
def test_distorted_project_and_unproject_roundtrip(distortion):
    model = CameraModel(640, 480, 600.0, 610.0, 320.0, 240.0, distortion)
    optical = np.array([0.45, -0.35, 2.5])
    u, v = model.project(optical)
    assert np.isfinite([u, v]).all()
    recovered = model.unproject(u, v, 2.5)
    assert recovered == pytest.approx(optical, abs=1e-9)
    # Distortion actually changed the pinhole pixel.
    assert abs(u - (model.fx * optical[0] / optical[2] + model.cx)) > 0.1
    ray = model.unproject(u, v, 1.0)
    assert ray[:2] == pytest.approx(optical[:2] / optical[2], abs=1e-9)


def test_direction_from_pixel_returns_unit_vector_for_extreme_and_bad_pixels():
    _, rotation = camera_pose(CameraConfig())
    model = CameraModel(
        1280, 720, 900.0, 900.0, 640.0, 360.0,
        [0.1, -0.2, 0.01, -0.02, 0.05],
    )
    for u, v in (
        (1e308, 1e308),
        (-1e308, 0.0),
        (float("nan"), 360.0),
        (640.0, float("inf")),
    ):
        direction = direction_from_pixel(model, rotation, u, v)
        assert np.isfinite(direction).all()
        assert np.linalg.norm(direction) == pytest.approx(1.0)
    # A huge finite pixel still points toward its actual ray quadrant rather
    # than collapsing to the zero vector or a NaN placeholder.
    extreme = direction_from_pixel(model, rotation, 1e308, 1e308)
    assert abs(extreme[0]) == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-9)
    assert abs(extreme[1]) == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-9)
    assert abs(extreme[2]) < 1e-12


def test_direction_from_pixel_uses_calibrated_distortion():
    _, rotation = camera_pose(CameraConfig())
    model = CameraModel(
        640, 480, 600.0, 600.0, 320.0, 240.0,
        [-0.2, 0.05, 0.002, -0.001, 0.01],
    )
    direction = direction_from_pixel(model, rotation, 520.0, 180.0)
    ray = model.unproject(520.0, 180.0, 1.0)
    expected = rotate(
        OPTICAL_TO_VIEW,
        ray / np.linalg.norm(ray),
    )
    # For the default camera rotation, the optical ray is rotated by 180 deg
    # about X before entering play space.
    expected = rotate(rotation, expected)
    assert direction == pytest.approx(expected, abs=1e-9)


def test_distortion_projection_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    distortion = np.array([-0.18, 0.04, 0.001, -0.002, 0.01])
    model = CameraModel(640, 480, 600.0, 610.0, 320.0, 240.0, distortion)
    points = np.array([[0.45, -0.35, 2.5], [-0.3, 0.2, 1.8]], dtype=np.float64)
    rvec = np.zeros(3, dtype=np.float64)
    tvec = np.zeros(3, dtype=np.float64)
    projected, _ = cv2.projectPoints(points, rvec, tvec, model.matrix, distortion)
    for point, expected in zip(points, projected.reshape(-1, 2)):
        assert model.project(point) == pytest.approx(expected, abs=1e-8)


def test_undistortion_returns_best_iterate_for_extreme_pixels():
    # Strong barrel distortion folds over outside the image. The inverse must
    # stay finite and never return an iterate worse than the input guess.
    coefficients = _distortion_coefficients([-0.45, 0.2, 0.0, 0.0, -0.05])
    for xd, yd in (
        (2.0, 0.0),
        (0.0, 2.0),
        (3.5, -2.5),
        (-4.0, 4.0),
        (10.0, 0.5),
    ):
        x, y = _undistort_normalized(xd, yd, coefficients)
        assert np.isfinite([x, y]).all()
        fx, fy = _distort_normalized(x, y, coefficients)
        assert np.isfinite([fx, fy]).all()
        initial_fx, initial_fy = _distort_normalized(xd, yd, coefficients)
        best_residual = max(abs(fx - xd), abs(fy - yd))
        initial_residual = max(abs(initial_fx - xd), abs(initial_fy - yd))
        assert best_residual <= initial_residual + 1e-9


def test_calibration_store_failed_save_keeps_previous_entry_and_cache(
    tmp_path, monkeypatch
):
    path = tmp_path / "phone_calibrations.json"
    store = CameraCalibrationStore(path)
    first = CameraModel(1280, 720, 900.0, 900.0, 640.0, 360.0)
    store.save("phone:Rollback:0", first)
    cached = store.get("phone:Rollback:0", 1280, 720)
    revision = store.revision
    assert cached is not None

    def fail_write():
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write_locked", fail_write)
    with pytest.raises(OSError, match="disk full"):
        store.save(
            "phone:Rollback:0",
            CameraModel(1280, 720, 1200.0, 1200.0, 640.0, 360.0),
        )
    assert store.revision == revision
    assert store.get("phone:Rollback:0", 1280, 720) is cached
    reloaded = CameraCalibrationStore(path).get("phone:Rollback:0", 1280, 720)
    assert reloaded is not None
    assert reloaded.fx == pytest.approx(900.0)


@pytest.mark.parametrize(
    "matrix",
    [
        [[900.0, 0.5, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
        [[900.0, 0.0, 640.0], [0.25, 900.0, 360.0], [0.0, 0.0, 1.0]],
        [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.1, 0.0, 1.0]],
        [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 2.0]],
        [[900.0, 0.0, 640.0], [0.0, float("nan"), 360.0], [0.0, 0.0, 1.0]],
    ],
    ids=("skew", "lower-left", "bottom-left", "bottom-scale", "non-finite"),
)
def test_from_dict_rejects_unsupported_camera_matrix_terms(matrix):
    with pytest.raises(ValueError, match="camera_matrix"):
        CameraModel.from_dict(
            {
                "width": 1280,
                "height": 720,
                "camera_matrix": matrix,
                "distortion_coefficients": [0.0] * 5,
            }
        )


def test_calibration_rejects_overflowing_numeric_values(tmp_path):
    huge = 10**400
    with pytest.raises(ValueError, match="intrinsics"):
        CameraModel(640, 480, huge, 480.0, 320.0, 240.0)
    with pytest.raises(ValueError, match="camera_matrix"):
        CameraModel.from_dict(
            {
                "width": 640,
                "height": 480,
                "camera_matrix": [[huge, 0, 320], [0, 480, 240], [0, 0, 1]],
                "distortion_coefficients": [0.0] * 5,
            }
        )
    with pytest.raises(ValueError, match="intrinsics"):
        CameraModel.from_dict(
            {"width": 640, "height": 480, "fx": huge, "cx": 320, "cy": 240}
        )
    with pytest.raises(ValueError, match="distortion"):
        CameraModel.from_dict(
            {
                "width": 640,
                "height": 480,
                "camera_matrix": [[480, 0, 320], [0, 480, 240], [0, 0, 1]],
                "distortion_coefficients": [huge],
            }
        )
    path = tmp_path / "phone_calibrations.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "cameras": {
                    "phone:x:0": {
                        "width": 640,
                        "height": 480,
                        "fx": huge,
                        "cx": 320,
                        "cy": 240,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    store = CameraCalibrationStore(path)
    assert store.get("phone:x:0", 640, 480) is None


def test_camera_model_has_distortion_tracks_coefficients():
    zeros = CameraModel(640, 480, 600.0, 610.0, 320.0, 240.0)
    assert zeros.has_distortion is False
    assert CameraModel(
        640, 480, 600.0, 610.0, 320.0, 240.0, [0.0] * 5
    ).has_distortion is False
    distorted = CameraModel(
        640, 480, 600.0, 610.0, 320.0, 240.0, [0.0, 0.02, 0.0, 0.0, 0.0]
    )
    assert distorted.has_distortion is True
    assert distorted.scaled(320, 240).has_distortion is True
