"""Native Qt camera overlays: vector scene recording and QPainter rendering."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from openvrcardboard.boards import boards_from_config  # noqa: E402
from openvrcardboard.config import AppConfig  # noqa: E402
from openvrcardboard.fusion import DriverPosePreview  # noqa: E402
from openvrcardboard.markers import (  # noqa: E402
    DRIVER_AXIS_COLOR,
    RAW_AXIS_COLOR,
    BoardTracker,
)
from openvrcardboard.mathutil import normalize  # noqa: E402
from openvrcardboard.overlay import (  # noqa: E402
    CircleOp,
    LineOp,
    OverlayScene,
    RectOp,
    SceneCv2,
    TextOp,
)
from openvrcardboard.protocol import DeviceId  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402
from openvrcardboard.types import Pose  # noqa: E402
from openvrcardboard.ui.components import PreviewWidget  # noqa: E402
from openvrcardboard.ui.home_page import HomePage  # noqa: E402
from openvrcardboard.ui.overlay_painter import paint_overlay_scene  # noqa: E402

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV aruco module is required for overlay tests", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def app():
    application = QApplication.instance() or QApplication([])
    yield application
    for widget in application.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    application.processEvents()


def _render_scene(scene: OverlayScene, width=800, height=400) -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(0, 0, 0))
    painter = QPainter(image)
    paint_overlay_scene(painter, scene, QRectF(0, 0, width, height))
    painter.end()
    return image


def _is_blue(image: QImage, x: int, y: int) -> bool:
    color = QColor(image.pixel(x, y))
    return color.blue() > 180 and color.red() < 60 and color.green() < 60


def test_scene_cv2_records_tracker_primitives_without_touching_camera_pixels():
    config = AppConfig()
    boards = boards_from_config(config.tracking)
    synthetic = SyntheticScene(1280, 720, boards=boards)
    synthetic.camera_position = np.array([0.0, 1.20, -2.00], dtype=np.float64)
    tracker = BoardTracker(
        synthetic.model,
        synthetic.camera_position,
        synthetic.camera_rotation,
        boards=boards,
        dictionary=config.camera.dictionary,
        max_reprojection_error=config.camera.max_reprojection_error,
    )
    frame = synthetic.render(0.0).copy()
    detections = tracker.detect(frame, timestamp=0.0)
    marker_devices = {
        int(config.tracking.hmd_marker_id): int(DeviceId.HMD),
        int(config.tracking.left_marker_id): int(DeviceId.LEFT),
        int(config.tracking.right_marker_id): int(DeviceId.RIGHT),
    }
    previews = {}
    for marker_id, device_id in marker_devices.items():
        detection = detections[marker_id]
        previews[int(device_id)] = DriverPosePreview(
            device_id=int(device_id),
            pose=Pose(
                position=np.asarray(detection.raw_position, dtype=np.float64).copy(),
                rotation=normalize(detection.raw_rotation),
                timestamp=0.0,
                valid=True,
                source="markers",
            ),
            source="markers",
            prediction_ms=35.0,
            age_ms=10.0,
            horizon_ms=35.0,
            stale=False,
        )
    original = frame.copy()
    overlay_scene = OverlayScene(1280, 720, mirrored=True)
    recorder = SceneCv2(overlay_scene, cv2)
    tracker.draw(
        frame,
        detections,
        now=0.0,
        driver_poses=previews,
        marker_devices=marker_devices,
        cv2_module=recorder,
    )

    # Recording never mutates the camera frame; the Qt preview paints the
    # vector scene instead of baking raster annotations into the image.
    assert np.array_equal(frame, original)
    assert overlay_scene.mirrored is True
    lines = [op for op in overlay_scene.ops if isinstance(op, LineOp)]
    assert any(op.color == RAW_AXIS_COLOR for op in lines)
    assert any(op.color == DRIVER_AXIS_COLOR for op in lines)
    texts = [op.text for op in overlay_scene.ops if isinstance(op, TextOp)]
    assert "RAW current detection" in texts
    assert any(text.startswith("DRIVER HMD markers +") for text in texts)

    # The recorded scene renders natively at any output resolution.
    rendered = _render_scene(overlay_scene, 640, 360)
    assert any(rendered.pixel(x, y) != 0xFF000000 for x in range(0, 640, 17) for y in range(0, 360, 13))


def test_native_scene_renderer_mirrors_geometry_and_fills_shapes(app):
    block = (255, 0, 0)  # BGR blue
    scene = OverlayScene(
        width=100,
        height=50,
        mirrored=True,
        ops=[
            LineOp((10.0, 10.0), (20.0, 10.0), block, 2),
            CircleOp((30.0, 30.0), 4.0, (0, 255, 0), -1),
            RectOp((50.0, 5.0), (60.0, 15.0), (0, 0, 255), -1),
        ],
    )
    rendered = _render_scene(scene, 400, 200)
    scale = 4.0
    # Line: source x 10..20 maps to mirrored x 99-10=89 .. 99-20=79.
    assert _is_blue(rendered, int(89 * scale), int(10 * scale))
    assert not _is_blue(rendered, int(10 * scale), int(10 * scale))
    # Filled circle at mirrored x = 99-30 = 69, y = 30.
    circle = QColor(rendered.pixel(int(69 * scale), int(30 * scale)))
    assert circle.green() > 180 and circle.red() < 60 and circle.blue() < 60
    # Filled rectangle from x 50..60 maps to mirrored 49..39.
    rect = QColor(rendered.pixel(int(44 * scale), int(10 * scale)))
    assert rect.red() > 180 and rect.blue() < 60 and rect.green() < 60


def test_native_text_stays_upright_when_preview_is_mirrored(app):
    width = 240
    text = "DRIVER HMD +35ms"
    _size, _baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    )
    text_width = int(_size[0])
    # Mirroring maps a text box to the other side while keeping glyphs
    # upright.  Choose an origin whose mirrored left edge is x=0; the
    # unmirrored render at x=0 must therefore be pixel-identical.
    mirrored_origin = width - 1.0 - text_width
    plain = OverlayScene(
        width=width,
        height=80,
        mirrored=False,
        ops=[
            TextOp(
                text,
                (0.0, 45.0),
                0.7,
                (255, 255, 255),
                2,
                text_width,
            )
        ],
    )
    mirrored = OverlayScene(
        width=width,
        height=80,
        mirrored=True,
        ops=[
            TextOp(
                text,
                (mirrored_origin, 45.0),
                0.7,
                (255, 255, 255),
                2,
                text_width,
            )
        ],
    )
    plain_image = _render_scene(plain, 720, 240)
    mirrored_image = _render_scene(mirrored, 720, 240)
    assert any(
        plain_image.pixel(x, y) != 0xFF000000
        for x in range(0, 720, 9)
        for y in range(0, 240, 7)
    )
    assert plain_image == mirrored_image


def test_preview_widget_paints_scene_at_widget_resolution(app):
    widget = PreviewWidget()
    widget.resize(640, 360)
    widget.show()
    app.processEvents()
    base = QImage(1280, 720, QImage.Format.Format_RGB32)
    base.fill(QColor(0, 0, 0))
    scene = OverlayScene(
        width=1280,
        height=720,
        ops=[LineOp((0.0, 360.0), (1280.0, 360.0), (255, 0, 0), 16)],
    )
    widget.set_frame(base, scene)
    app.processEvents()
    canvas = widget._image
    assert canvas._scene is scene
    target = canvas._target
    rendered = canvas.grab().toImage()
    y = int(round(target.top() + target.height() * 0.5))
    for x in (
        int(round(target.left() + target.width() * 0.25)),
        int(round(target.left() + target.width() * 0.75)),
    ):
        assert _is_blue(rendered, x, y)
    widget.close()


def test_home_page_passes_scene_to_preview_widget(app):
    home = HomePage()
    home.resize(700, 420)
    home.show()
    app.processEvents()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene = OverlayScene(width=1280, height=720, ops=[CircleOp((640.0, 360.0), 40.0, (0, 255, 0), -1)])
    home.update_preview(image, 1, max_width=560, scene=scene)
    app.processEvents()
    assert home.preview_widget.has_frame()
    assert home.preview_widget._scene is scene
    home.close()
