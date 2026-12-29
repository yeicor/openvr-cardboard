"""Native Qt camera overlays: vector scene recording and QPainter rendering."""

from __future__ import annotations

import math
import os
import threading

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from openvrcardboard.boards import boards_from_config  # noqa: E402
from openvrcardboard.calibration import CameraModel  # noqa: E402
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
    PolylineOp,
    RectOp,
    SceneCv2,
    TextOp,
)
from openvrcardboard.pipeline import (  # noqa: E402
    TrackingWorker,
    _bake_preview_overlays,
    _PreviewJob,
)
from openvrcardboard.protocol import DeviceId  # noqa: E402
from openvrcardboard.state import SharedState  # noqa: E402
from openvrcardboard.synthetic import SyntheticScene  # noqa: E402
from openvrcardboard.types import Pose  # noqa: E402
from openvrcardboard.ui.components import PreviewWidget  # noqa: E402
from openvrcardboard.ui.home_page import HomePage, _numpy_to_qimage  # noqa: E402
from openvrcardboard.ui.overlay_painter import (  # noqa: E402
    ARROW_ANGLE_RAD,
    FONT_FAMILY,
    FONT_PIXELS_PER_SCALE,
    _flat_pen,
    _font,
    _pen,
    _qcolor,
    paint_overlay_scene,
)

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


def test_native_painter_applies_fractional_target_origin(app):
    scene = OverlayScene(
        width=100,
        height=100,
        ops=[
            RectOp((50.0, 10.0), (70.0, 30.0), (0, 0, 255), -1),
            LineOp((10.0, 50.0), (30.0, 50.0), (255, 0, 0), 2),
        ],
    )
    width, height = 240, 210
    target = QRectF(20.5, 10.25, 200.0, 200.0)
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(0, 0, 0))
    painter = QPainter(image)
    paint_overlay_scene(painter, scene, target)
    painter.end()
    # Rect x 50..70 maps to 120.5..160.5 at y 30.25..70.25.
    assert QColor(image.pixel(140, 50)).red() > 180
    assert QColor(image.pixel(118, 50)).red() < 60
    assert QColor(image.pixel(163, 50)).red() < 60
    # Line x 10..30 maps to 40.5..80.5 at y 110.25.
    assert QColor(image.pixel(60, 110)).blue() > 180
    assert QColor(image.pixel(34, 110)).blue() < 60
    assert QColor(image.pixel(84, 110)).blue() < 60

    mirrored = OverlayScene(
        width=100,
        height=100,
        mirrored=True,
        ops=[RectOp((10.0, 10.0), (30.0, 30.0), (0, 0, 255), -1)],
    )
    image.fill(QColor(0, 0, 0))
    painter = QPainter(image)
    paint_overlay_scene(painter, mirrored, target)
    painter.end()
    # Mirrored source x 10..30 maps to 158.5..198.5.
    assert QColor(image.pixel(178, 50)).red() > 180
    assert QColor(image.pixel(155, 50)).red() < 60
    assert QColor(image.pixel(201, 50)).red() < 60


def test_fast_thick_polyline_keeps_round_joins_and_square_caps(app):
    blue = (255, 0, 0)
    open_corner = OverlayScene(
        width=100,
        height=100,
        ops=[
            PolylineOp(
                ((30.0, 30.0), (70.0, 30.0), (70.0, 70.0)),
                blue,
                4,
                False,
            )
        ],
    )
    rendered = _render_scene(open_corner, 400, 400)
    # The interior 90-degree vertex is at target (280, 120), pen width 16.
    # A round join fills the diagonal corner outside both butt-ended strips.
    assert _is_blue(rendered, 284, 116)
    # It must not extend as far as a square cap on the outside diagonal.
    assert not _is_blue(rendered, 291, 109)
    # The open start at target (120, 120) has a square end extending 8 px
    # backwards along the segment.
    assert _is_blue(rendered, 115, 120)
    assert not _is_blue(rendered, 107, 120)

    closed = OverlayScene(
        width=100,
        height=100,
        ops=[
            PolylineOp(
                ((20.0, 20.0), (80.0, 20.0), (80.0, 80.0), (20.0, 80.0)),
                blue,
                4,
                True,
            )
        ],
    )
    rendered = _render_scene(closed, 400, 400)
    for x, y in ((200, 80), (320, 200), (200, 320), (80, 200)):
        assert _is_blue(rendered, x, y)
    # The closed corner at target (320, 80) still fills the rounded join.
    assert _is_blue(rendered, 324, 76)
    assert not _is_blue(rendered, 331, 69)


def test_native_line_batching_matches_individual_lines(app):
    red = (0, 0, 255)
    green = (0, 255, 0)
    ops = [
        LineOp((10.0, 12.0), (60.0, 12.0), red, 2),
        LineOp((10.0, 22.0), (60.0, 22.0), red, 2),
        LineOp((10.0, 32.0), (60.0, 32.0), red, 2),
        LineOp((10.0, 42.0), (50.0, 42.0), green, 2),
        LineOp((10.0, 52.0), (50.0, 52.0), green, 2, arrow=True, tip_length=0.2),
        LineOp((10.0, 62.0), (50.0, 62.0), green, 2),
    ]
    for mirrored in (False, True):
        scene = OverlayScene(80, 80, mirrored=mirrored, ops=ops)
        rendered = _render_scene(scene, 320, 320)
        reference = QImage(320, 320, QImage.Format.Format_RGB32)
        reference.fill(QColor(0, 0, 0))
        painter = QPainter(reference)
        for op in ops:
            paint_overlay_scene(
                painter,
                OverlayScene(80, 80, mirrored=mirrored, ops=[op]),
                QRectF(0, 0, 320, 320),
            )
        painter.end()
        got = _image_pixels(rendered)
        assert np.array_equal(got, _image_pixels(reference))


def test_native_thick_polyline_batching_matches_individual_shapes(app):
    blue = (255, 0, 0)
    ops = [
        PolylineOp(
            ((10.0, 10.0), (40.0, 12.0), (38.0, 42.0), (8.0, 40.0)),
            blue,
            3,
            True,
        ),
        PolylineOp(
            ((50.0, 10.0), (80.0, 14.0), (76.0, 44.0), (46.0, 40.0)),
            blue,
            3,
            True,
        ),
        PolylineOp(
            ((20.0, 50.0), (60.0, 55.0), (72.0, 76.0)),
            blue,
            3,
            False,
        ),
    ]
    for mirrored in (False, True):
        scene = OverlayScene(90, 90, mirrored=mirrored, ops=ops)
        rendered = _render_scene(scene, 360, 360)
        reference = QImage(360, 360, QImage.Format.Format_RGB32)
        reference.fill(QColor(0, 0, 0))
        painter = QPainter(reference)
        for op in ops:
            paint_overlay_scene(
                painter,
                OverlayScene(90, 90, mirrored=mirrored, ops=[op]),
                QRectF(0, 0, 360, 360),
            )
        painter.end()
        assert np.array_equal(_image_pixels(rendered), _image_pixels(reference))


def test_native_qlinef_strokes_match_qpointf_reference(app):
    def reference_image(scene: OverlayScene, width: int, height: int, target: QRectF):
        image = QImage(width, height, QImage.Format.Format_RGB32)
        image.fill(QColor(0, 0, 0))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        left, top = float(target.left()), float(target.top())
        sx = float(target.width()) / scene.width
        sy = float(target.height()) / scene.height
        scale = (sx + sy) * 0.5
        flip = scene.width - 1.0 if scene.mirrored else 0.0
        for op in scene.ops:
            if isinstance(op, LineOp):
                width_px = max(1.0, float(op.thickness) * scale)
                painter.setPen(_pen(op.color, width_px))
                if scene.mirrored:
                    x1 = left + (flip - op.start[0]) * sx
                    x2 = left + (flip - op.end[0]) * sx
                else:
                    x1 = left + op.start[0] * sx
                    x2 = left + op.end[0] * sx
                start = QPointF(x1, top + op.start[1] * sy)
                end = QPointF(x2, top + op.end[1] * sy)
                painter.drawLine(start, end)
                if op.arrow:
                    dx = end.x() - start.x()
                    dy = end.y() - start.y()
                    length = math.hypot(dx, dy)
                    if length >= 0.5:
                        tip = max(
                            2.0,
                            length * max(0.01, min(1.0, float(op.tip_length))),
                        )
                        angle = math.atan2(dy, dx)
                        for offset in (ARROW_ANGLE_RAD, -ARROW_ANGLE_RAD):
                            painter.drawLine(
                                end,
                                QPointF(
                                    end.x() - tip * math.cos(angle + offset),
                                    end.y() - tip * math.sin(angle + offset),
                                ),
                            )
            elif isinstance(op, PolylineOp):
                width_px = max(1.0, float(op.thickness) * scale)
                painter.setPen(_flat_pen(op.color, width_px))
                if scene.mirrored:
                    points = [
                        QPointF(left + (flip - x) * sx, top + y * sy)
                        for x, y in op.points
                    ]
                else:
                    points = [
                        QPointF(left + x * sx, top + y * sy)
                        for x, y in op.points
                    ]
                count = len(points)
                if op.closed:
                    for index in range(count - 1):
                        painter.drawLine(points[index], points[index + 1])
                    painter.drawLine(points[count - 1], points[0])
                    join_points = points
                else:
                    for index in range(count - 1):
                        painter.drawLine(points[index], points[index + 1])
                    join_points = points[1:-1]
                    for anchor, neighbor in (
                        (points[0], points[1]),
                        (points[-1], points[-2]),
                    ):
                        dx = anchor.x() - neighbor.x()
                        dy = anchor.y() - neighbor.y()
                        length = math.hypot(dx, dy)
                        if length > 0.0:
                            painter.drawLine(
                                anchor,
                                QPointF(
                                    anchor.x()
                                    + dx / length * width_px * 0.5,
                                    anchor.y()
                                    + dy / length * width_px * 0.5,
                                ),
                            )
                if join_points:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(_qcolor(op.color))
                    radius = width_px * 0.5
                    for point in join_points:
                        painter.drawEllipse(point, radius, radius)
        painter.end()
        return image

    scenes = [
        (OverlayScene(80, 60, False, [LineOp((10.25, 12.5), (63.75, 28.25), (255, 0, 0), 2)])),
        (
            OverlayScene(
                80,
                60,
                True,
                [LineOp((10.25, 12.5), (63.75, 28.25), (0, 255, 0), 3, True, 0.25)],
            )
        ),
        (
            OverlayScene(
                80,
                60,
                False,
                [PolylineOp(((10.5, 10.25), (60.25, 14.5), (55.75, 45.5), (8.25, 40.75)), (0, 0, 255), 3, True)],
            )
        ),
        (
            OverlayScene(
                80,
                60,
                True,
                [PolylineOp(((12.25, 15.5), (62.75, 19.25), (52.5, 48.75)), (255, 255, 0), 4, False)],
            )
        ),
        (
            OverlayScene(
                80,
                60,
                True,
                [PolylineOp(((14.75, 12.5), (66.25, 18.25), (58.5, 49.5), (10.25, 41.75)), (0, 255, 255), 3, True)],
            )
        ),
    ]
    target = QRectF(3.25, 2.75, 315.5, 235.25)
    for scene in scenes:
        rendered = QImage(321, 241, QImage.Format.Format_RGB32)
        rendered.fill(QColor(0, 0, 0))
        painter = QPainter(rendered)
        paint_overlay_scene(painter, scene, target)
        painter.end()
        expected = reference_image(scene, 321, 241, target)
        assert np.array_equal(_image_pixels(rendered), _image_pixels(expected))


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


def test_native_text_cache_matches_baseline_draw_text(app):
    width, height = 420, 260
    target = QRectF(7.5, 4.0, 373.0, 210.5)
    text = "DRIVER <HMD> & +35ms"
    scene = OverlayScene(
        width=360,
        height=180,
        mirrored=True,
        ops=[
            TextOp(text, (42.0, 96.0), 0.72, (255, 220, 0), 2, 190),
        ],
    )
    rendered = QImage(width, height, QImage.Format.Format_RGB32)
    rendered.fill(0)
    painter = QPainter(rendered)
    paint_overlay_scene(painter, scene, target)
    painter.end()

    # Repeating the paint exercises the cached QStaticText path while the
    # reference below draws directly with QPainter.drawText at the baseline.
    repeated = QImage(width, height, QImage.Format.Format_RGB32)
    repeated.fill(0)
    painter = QPainter(repeated)
    paint_overlay_scene(painter, scene, target)
    painter.end()
    assert np.array_equal(_image_pixels(rendered), _image_pixels(repeated))

    reference = QImage(width, height, QImage.Format.Format_RGB32)
    reference.fill(0)
    painter = QPainter(reference)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
    sx = target.width() / scene.width
    sy = target.height() / scene.height
    pixel_size = max(1, int(round(0.72 * FONT_PIXELS_PER_SCALE * sy)))
    painter.setFont(_font(pixel_size, FONT_FAMILY))
    painter.setPen(_qcolor((255, 220, 0)))
    source_x = scene.width - 1.0 - 42.0 - 190.0
    painter.drawText(
        QPointF(
            target.left() + source_x * sx,
            target.top() + 96.0 * sy,
        ),
        text,
    )
    painter.restore()
    painter.end()
    assert np.array_equal(_image_pixels(rendered), _image_pixels(reference))


def test_concurrent_overlay_bakes_use_independent_text_caches(app):
    width, height = 321, 181
    surface = np.zeros((height, width, 4), dtype=np.uint8)
    surface[..., 3] = 255
    scene = OverlayScene(
        width=width,
        height=height,
        ops=[
            LineOp((10.0, 20.0), (290.0, 150.0), (40, 220, 40), 3),
            TextOp("DRIVER HMD +35ms", (30.0, 120.0), 0.6, (255, 255, 255), 1, 180),
        ],
    )
    expected = surface.copy()
    assert _bake_preview_overlays(expected, scene, width, height)

    results = [surface.copy(), surface.copy()]
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            assert _bake_preview_overlays(results[index], scene, width, height)
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert np.array_equal(results[0], expected)
    assert np.array_equal(results[1], expected)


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


def _image_pixels(image: QImage) -> np.ndarray:
    converted = image.convertToFormat(QImage.Format.Format_ARGB32)
    return np.frombuffer(
        converted.constBits(),
        dtype=np.uint8,
    ).reshape(converted.height(), converted.width(), 4).copy()


def test_off_thread_baked_preview_matches_gui_vector_paint(app):
    width, height = 320, 180
    rng = np.random.default_rng(11)
    surface = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
    surface[..., 3] = 255
    scene = OverlayScene(
        width=width,
        height=height,
        mirrored=True,
        ops=[
            LineOp((20.0, 30.0), (280.0, 150.0), (40, 220, 40), 3, True, 0.12),
            PolylineOp(
                ((30.0, 40.0), (140.0, 25.0), (260.0, 90.0), (90.0, 160.0)),
                (0, 200, 255),
                4,
                True,
            ),
            CircleOp((180.0, 90.0), 16.0, (0, 0, 255), 3),
            RectOp((10.0, 10.0), (80.0, 50.0), (60, 60, 60), -1),
            TextOp("DRIVER HMD +35ms", (40.0, 130.0), 0.6, (255, 255, 255), 1, 180),
        ],
    )
    offset_x, offset_y = 13, 7
    canvas_w, canvas_h = width + 40, height + 30
    base_qimage = _numpy_to_qimage(surface, copy=False)
    assert base_qimage is not None
    base_pixmap = QPixmap.fromImage(base_qimage)

    direct = QImage(canvas_w, canvas_h, QImage.Format.Format_ARGB32_Premultiplied)
    direct.fill(0)
    painter = QPainter(direct)
    painter.drawPixmap(offset_x, offset_y, base_pixmap)
    paint_overlay_scene(
        painter,
        scene,
        QRectF(offset_x, offset_y, width, height),
    )
    painter.end()

    baked_surface = surface.copy()
    assert _bake_preview_overlays(baked_surface, scene, width, height)
    assert np.all(baked_surface[..., 3] == 255)
    baked_qimage = _numpy_to_qimage(baked_surface, copy=False)
    assert baked_qimage is not None
    baked_pixmap = QPixmap.fromImage(baked_qimage)
    composited = QImage(
        canvas_w,
        canvas_h,
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    composited.fill(0)
    painter = QPainter(composited)
    painter.drawPixmap(offset_x, offset_y, baked_pixmap)
    painter.end()
    assert np.array_equal(_image_pixels(direct), _image_pixels(composited))
    assert not _bake_preview_overlays(
        baked_surface,
        OverlayScene(width=width, height=height),
        width,
        height,
    )


def test_off_thread_overlay_bake_in_worker_thread_matches_gui(app):
    width, height = 321, 181
    rng = np.random.default_rng(23)
    surface = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
    surface[..., 3] = 255
    scene = OverlayScene(
        width=width,
        height=height,
        ops=[
            PolylineOp(
                ((20.0, 30.0), (150.0, 15.0), (290.0, 90.0), (70.0, 160.0)),
                (10, 200, 255),
                3,
                True,
            ),
            TextOp("Background thread +35 ms", (30.0, 120.0), 0.55, (255, 255, 255), 1, 190),
        ],
    )
    worker_surface = surface.copy()
    outcome: list[bool] = []
    errors: list[BaseException] = []

    def bake_in_worker() -> None:
        try:
            outcome.append(
                _bake_preview_overlays(worker_surface, scene, width, height)
            )
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    thread = threading.Thread(target=bake_in_worker)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert not errors
    assert outcome == [True]

    expected = surface.copy()
    assert _bake_preview_overlays(expected, scene, width, height)
    assert np.array_equal(worker_surface, expected)
    assert np.all(worker_surface[..., 3] == 255)


def test_tracking_preview_publishes_baked_overlays_for_matching_surface(app):
    config = AppConfig()
    config.ui.preview_width = 1280
    state = SharedState()
    state.set_preview_target(80, 45)
    model = CameraModel.estimate(160, 90, 60.0)
    worker = TrackingWorker(
        state,
        config,
        model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=object(),
    )

    class _FakeMarkers:
        def draw(self, image, detections, **kwargs):
            cv2_module = kwargs["cv2_module"]
            cv2_module.line(image, (10, 10), (150, 80), (0, 255, 0), 4)

    worker.markers = _FakeMarkers()  # type: ignore[assignment]
    job = _PreviewJob(
        image=np.zeros((90, 160, 3), dtype=np.uint8),
        timestamp=1.0,
        model=model,
        detections={1: object()},
        hands={},
        body=None,
    )
    worker._render_preview(job)
    bundle = state.preview_bundle()
    preview, display, scene, _, sequence = bundle
    assert sequence == 1
    assert preview is not None and preview.shape == (90, 160, 3)
    assert scene is not None and scene.ops
    assert display is not None and display.shape == (45, 80, 4)
    assert bundle.overlays_baked is True
    assert int(display[..., 1].max()) > 0
    assert np.all(display[..., 3] == 255)


def test_tracking_preview_falls_back_to_gui_overlay_on_bake_failure(
    app, monkeypatch
):
    config = AppConfig()
    config.ui.preview_width = 1280
    state = SharedState()
    state.set_preview_target(80, 45)
    model = CameraModel.estimate(160, 90, 60.0)
    worker = TrackingWorker(
        state,
        config,
        model,
        [0.0, 1.5, -1.5],
        [0.0, 1.0, 0.0, 0.0],
        camera=object(),
    )

    class _FakeMarkers:
        def draw(self, image, detections, **kwargs):
            cv2_module = kwargs["cv2_module"]
            cv2_module.line(image, (10, 10), (150, 80), (0, 255, 0), 4)

    worker.markers = _FakeMarkers()  # type: ignore[assignment]
    job = _PreviewJob(
        image=np.zeros((90, 160, 3), dtype=np.uint8),
        timestamp=1.0,
        model=model,
        detections={1: object()},
        hands={},
        body=None,
    )

    def fail_bake(*args, **kwargs):
        raise RuntimeError("bake failed")

    monkeypatch.setattr(
        "openvrcardboard.pipeline._bake_preview_overlays",
        fail_bake,
    )
    worker._render_preview(job)
    bundle = state.preview_bundle()
    preview, display, scene, _, sequence = bundle
    assert sequence == 1
    assert bundle.overlays_baked is False
    assert display is preview
    assert preview is not None and preview.shape == (90, 160, 3)
    assert scene is not None and scene.ops


def test_scene_cv2_normalizes_numpy_polylines_and_colors():
    scene = OverlayScene(100, 100)
    recorder = SceneCv2(scene, cv2)
    recorder.polylines(
        None,
        [
            np.array([[1, 2], [3, 4]], dtype=np.float32),
            [[5, 6], [7, 8]],
            [[[9, 10], [11, 12]]],
        ],
        False,
        (10, 20, 30),
        2,
        cv2.LINE_AA,
    )
    assert len(scene.ops) == 3
    assert [op.points for op in scene.ops] == [
        ((1.0, 2.0), (3.0, 4.0)),
        ((5.0, 6.0), (7.0, 8.0)),
        ((9.0, 10.0), (11.0, 12.0)),
    ]
    assert all(
        type(coordinate) is float
        for op in scene.ops
        for point in op.points
        for coordinate in point
    )
    assert all(op.color == (10, 20, 30) for op in scene.ops)
    recorder.line(None, (0, 0), (1, 1), 9, 1)
    assert scene.ops[-1].color == (9, 9, 9)
    recorder.circle(None, (2, 2), 3, [4, 5, 6, 7], 1)
    assert scene.ops[-1].color == (4, 5, 6)
