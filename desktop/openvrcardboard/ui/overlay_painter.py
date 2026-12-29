"""Native QPainter renderer for camera overlay scenes.

The tracking pipeline records OpenCV-style drawing primitives into an
:class:`~openvrcardboard.overlay.OverlayScene` without touching the camera
pixels.  This renderer projects those vector primitives onto the preview
widget at its actual display resolution: antialiased shapes, pen widths and
text glyphs are rasterised natively by Qt, so annotations stay sharp whether
the camera runs at 720p, 1080p or 4K.
"""

from __future__ import annotations

import math
import threading
from functools import lru_cache

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPen,
    QPolygonF,
    QStaticText,
)

from ..overlay import (
    CircleOp,
    LineOp,
    OverlayScene,
    PolylineOp,
    RectOp,
    TextOp,
)

# OpenCV's Hershey Simplex at scale 1.0 is close to a 25 px sans-serif font.
FONT_PIXELS_PER_SCALE = 25.0
FONT_FAMILY = "DejaVu Sans"
ARROW_ANGLE_RAD = 0.45
_NO_PEN = Qt.PenStyle.NoPen
_NO_BRUSH = Qt.BrushStyle.NoBrush


@lru_cache(maxsize=128)
def _qcolor(color: tuple[int, int, int]) -> QColor:
    """Convert an OpenCV BGR triple to an RGB ``QColor``."""
    return QColor(int(color[2]), int(color[1]), int(color[0]))


@lru_cache(maxsize=256)
def _pen(color: tuple[int, int, int], width: float) -> QPen:
    # QPen/QColor are copy-on-write in Qt; the painter copies the pen state,
    # so caching avoids allocating Python/Qt objects for every vector op on
    # every 30 Hz repaint.  SquareCap avoids Qt's raster path-stroker slow path
    # for wide antialiased RoundCap lines (about 8x slower for 2 px axis and
    # skeleton segments) while keeping full line-end coverage; joins stay
    # rounded for smooth polylines.
    pen = QPen(_qcolor(color))
    pen.setWidthF(max(1.0, float(width)))
    pen.setCapStyle(Qt.PenCapStyle.SquareCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


@lru_cache(maxsize=256)
def _flat_pen(color: tuple[int, int, int], width: float) -> QPen:
    """Pen with flat caps for the segment-wise thick polyline fast path.

    Qt's anti-aliased generic polygon/polyline stroker takes an outline-path
    code path for pens wider than one pixel, even for tiny four-point marker
    quads.  Drawing the individual segments with a flat-capped pen uses the
    fast span rasteriser; explicit join discs and square end extensions then
    restore the rounded joins and square caps of the regular pen.
    """
    pen = QPen(_qcolor(color))
    pen.setWidthF(max(1.0, float(width)))
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


@lru_cache(maxsize=64)
def _font(pixel_size: int, family: str) -> QFont:
    font = QFont(family)
    font.setPixelSize(int(pixel_size))
    font.setWeight(QFont.Weight.DemiBold)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


@lru_cache(maxsize=64)
def _font_with_ascent(pixel_size: int, family: str) -> tuple[QFont, float]:
    font = _font(pixel_size, family)
    return font, float(QFontMetricsF(font).ascent())


_TEXT_CACHE = threading.local()


def _static_text(text: str, pixel_size: int, family: str) -> QStaticText:
    """Cache shaped text layouts for repeated overlay labels.

    ``QStaticText`` avoids re-laying out glyphs on every 30 Hz repaint; using
    plain-text mode keeps rendering identical to ``QPainter.drawText`` even if
    a label happens to start with markup-like characters.  Qt only guarantees
    reentrancy (not concurrent shared-instance access) for ``QStaticText``,
    and the preview worker can bake overlays while the GUI paints another
    frame, so the cache is kept per thread.
    """
    lookup = getattr(_TEXT_CACHE, "lookup", None)
    if lookup is None:

        @lru_cache(maxsize=512)
        def _cached_static_text(
            text: str, pixel_size: int, family: str
        ) -> QStaticText:
            static = QStaticText(text)
            static.setTextFormat(Qt.TextFormat.PlainText)
            return static

        _TEXT_CACHE.lookup = _cached_static_text
        lookup = _cached_static_text
    return lookup(text, pixel_size, family)


def paint_overlay_scene(
    painter: QPainter,
    scene: OverlayScene | None,
    target: QRectF,
    *,
    font_family: str = FONT_FAMILY,
) -> None:
    """Paint ``scene`` inside ``target`` (the letterboxed camera rectangle)."""
    if scene is None or not scene.ops or target.width() <= 0 or target.height() <= 0:
        return
    source_width = max(1, int(scene.width))
    source_height = max(1, int(scene.height))
    left = float(target.left())
    top = float(target.top())
    sx = float(target.width()) / source_width
    sy = float(target.height()) / source_height
    # The camera aspect ratio is preserved, so sx and sy are within a rounding
    # pixel of each other.  Use the mean for radially symmetric sizes.
    scale = (sx + sy) * 0.5
    mirrored = bool(scene.mirrored)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
    # Consecutive vector ops usually share a pen, font or brush (axis triads,
    # board outlines, labels).  Track the last object identity so the painter
    # state is only changed when it actually differs; cached pens/colors/fonts
    # make identity comparisons cheap and keep rendering pixel-identical.
    state = _PainterState()
    state.brush = _NO_BRUSH
    painter.setBrush(_NO_BRUSH)

    ops = scene.ops
    index = 0
    op_count = len(ops)
    while index < op_count:
        op = ops[index]
        if isinstance(op, PolylineOp):
            width = (
                max(1.0, float(op.thickness) * scale)
                if len(op.points) >= 2
                else 0.0
            )
            if width > 1.0:
                # Consecutive thick polylines sharing one colour and width are
                # common for marker quads and board outlines.  Draw all their
                # flat-capped segments in one QPainter call, then their round
                # join discs with one pen/brush switch instead of switching
                # the painter state for every quad.  Same-colour overlap is
                # order-independent, so the pixels stay identical.
                end = index + 1
                while end < op_count:
                    next_op = ops[end]
                    if not isinstance(next_op, PolylineOp) or len(next_op.points) < 2:
                        break
                    if next_op.color != op.color:
                        break
                    if max(1.0, float(next_op.thickness) * scale) != width:
                        break
                    end += 1
                if end - index > 1:
                    _paint_thick_polylines(
                        painter,
                        state,
                        ops,
                        index,
                        end,
                        op.color,
                        width,
                        left,
                        top,
                        sx,
                        sy,
                        source_width,
                        mirrored,
                    )
                    index = end
                    continue
            _paint_polyline(
                painter,
                state,
                op,
                left,
                top,
                sx,
                sy,
                source_width,
                mirrored,
                scale,
            )
        elif isinstance(op, LineOp):
            if not op.arrow:
                width = max(1.0, float(op.thickness) * scale)
                end = index + 1
                while end < op_count:
                    next_op = ops[end]
                    if not isinstance(next_op, LineOp) or next_op.arrow:
                        break
                    if next_op.color != op.color:
                        break
                    if max(1.0, float(next_op.thickness) * scale) != width:
                        break
                    end += 1
                if end - index > 1:
                    _paint_lines(
                        painter,
                        state,
                        ops,
                        index,
                        end,
                        op.color,
                        width,
                        left,
                        top,
                        sx,
                        sy,
                        source_width,
                        mirrored,
                    )
                    index = end
                    continue
            _paint_line(
                painter,
                state,
                op,
                left,
                top,
                sx,
                sy,
                source_width,
                mirrored,
                scale,
            )
        elif isinstance(op, CircleOp):
            _paint_circle(
                painter,
                state,
                op,
                left,
                top,
                sx,
                sy,
                source_width,
                mirrored,
                scale,
            )
        elif isinstance(op, RectOp):
            _paint_rect(
                painter,
                state,
                op,
                left,
                top,
                sx,
                sy,
                source_width,
                mirrored,
                scale,
            )
        elif isinstance(op, TextOp):
            _paint_text(
                painter,
                state,
                op,
                scene,
                left,
                top,
                sx,
                sy,
                mirrored,
                font_family,
            )
        index += 1

    painter.restore()


class _PainterState:
    """Identity of the pen, brush and font last applied to the painter."""

    __slots__ = ("pen", "brush", "font")

    pen: object | None
    brush: object | None
    font: object | None

    def __init__(self) -> None:
        self.pen = None
        self.brush = None
        self.font = None


def _paint_lines(
    painter: QPainter,
    state: _PainterState,
    ops,
    start: int,
    end: int,
    color: tuple[int, int, int],
    width: float,
    left: float,
    top: float,
    sx: float,
    sy: float,
    source_width: int,
    mirrored: bool,
) -> None:
    """Draw a run of same-colour plain lines in one QPainter call."""
    pen = _pen(color, width)
    if state.pen is not pen:
        painter.setPen(pen)
        state.pen = pen
    if state.brush is not _NO_BRUSH:
        painter.setBrush(_NO_BRUSH)
        state.brush = _NO_BRUSH
    if mirrored:
        flip = source_width - 1.0
        lines = [
            QLineF(
                left + (flip - op.start[0]) * sx,
                top + op.start[1] * sy,
                left + (flip - op.end[0]) * sx,
                top + op.end[1] * sy,
            )
            for op in ops[start:end]
        ]
    else:
        lines = [
            QLineF(
                left + op.start[0] * sx,
                top + op.start[1] * sy,
                left + op.end[0] * sx,
                top + op.end[1] * sy,
            )
            for op in ops[start:end]
        ]
    painter.drawLines(lines)


def _paint_line(
    painter: QPainter,
    state: _PainterState,
    op: LineOp,
    left: float,
    top: float,
    sx: float,
    sy: float,
    source_width: int,
    mirrored: bool,
    scale: float,
) -> None:
    width = max(1.0, float(op.thickness) * scale)
    pen = _pen(op.color, width)
    if state.pen is not pen:
        painter.setPen(pen)
        state.pen = pen
    if state.brush is not _NO_BRUSH:
        painter.setBrush(_NO_BRUSH)
        state.brush = _NO_BRUSH
    if mirrored:
        flip = source_width - 1.0
        start_x = left + (flip - op.start[0]) * sx
        end_x = left + (flip - op.end[0]) * sx
    else:
        start_x = left + op.start[0] * sx
        end_x = left + op.end[0] * sx
    start_y = top + op.start[1] * sy
    end_y = top + op.end[1] * sy
    painter.drawLine(QLineF(start_x, start_y, end_x, end_y))
    if not op.arrow:
        return
    dx = end_x - start_x
    dy = end_y - start_y
    length = math.hypot(dx, dy)
    if length < 0.5:
        return
    tip = max(2.0, length * max(0.01, min(1.0, float(op.tip_length))))
    angle = math.atan2(dy, dx)
    for offset in (ARROW_ANGLE_RAD, -ARROW_ANGLE_RAD):
        painter.drawLine(
            QLineF(
                end_x,
                end_y,
                end_x - tip * math.cos(angle + offset),
                end_y - tip * math.sin(angle + offset),
            )
        )


def _paint_thick_polylines(
    painter: QPainter,
    state: _PainterState,
    ops,
    start: int,
    end: int,
    color: tuple[int, int, int],
    width: float,
    left: float,
    top: float,
    sx: float,
    sy: float,
    source_width: int,
    mirrored: bool,
) -> None:
    pen = _flat_pen(color, width)
    if state.pen is not pen:
        painter.setPen(pen)
        state.pen = pen
    if state.brush is not _NO_BRUSH:
        painter.setBrush(_NO_BRUSH)
        state.brush = _NO_BRUSH
    line_points: list[QPointF] = []
    append_line = line_points.append
    join_points: list[QPointF] = []
    flip = source_width - 1.0 if mirrored else 0.0
    half_width = width * 0.5
    for index in range(start, end):
        op = ops[index]
        points_tuple = op.points
        if op.closed and len(points_tuple) == 4:
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = points_tuple
            if mirrored:
                p0 = QPointF(left + (flip - x0) * sx, top + y0 * sy)
                p1 = QPointF(left + (flip - x1) * sx, top + y1 * sy)
                p2 = QPointF(left + (flip - x2) * sx, top + y2 * sy)
                p3 = QPointF(left + (flip - x3) * sx, top + y3 * sy)
            else:
                p0 = QPointF(left + x0 * sx, top + y0 * sy)
                p1 = QPointF(left + x1 * sx, top + y1 * sy)
                p2 = QPointF(left + x2 * sx, top + y2 * sy)
                p3 = QPointF(left + x3 * sx, top + y3 * sy)
            # Order matches the generic closed-polyline path: segment pairs
            # first, then the four join discs.
            line_points.extend((p0, p1, p1, p2, p2, p3, p3, p0))
            join_points.extend((p0, p1, p2, p3))
            continue
        if mirrored:
            points = [
                QPointF(left + (flip - x) * sx, top + y * sy)
                for x, y in points_tuple
            ]
        else:
            points = [
                QPointF(left + x * sx, top + y * sy)
                for x, y in points_tuple
            ]
        count = len(points)
        for point_index in range(count - 1):
            append_line(points[point_index])
            append_line(points[point_index + 1])
        if op.closed:
            append_line(points[count - 1])
            append_line(points[0])
            join_points.extend(points)
        else:
            join_points.extend(points[1:-1])
            for anchor, neighbor in (
                (points[0], points[1]),
                (points[-1], points[-2]),
            ):
                dx = anchor.x() - neighbor.x()
                dy = anchor.y() - neighbor.y()
                length = math.hypot(dx, dy)
                if length > 0.0:
                    extension = QPointF(
                        anchor.x() + dx / length * half_width,
                        anchor.y() + dy / length * half_width,
                    )
                    append_line(anchor)
                    append_line(extension)
    if line_points:
        painter.drawLines(line_points)
    if not join_points:
        return
    painter.setPen(_NO_PEN)
    state.pen = _NO_PEN
    brush = _qcolor(color)
    if state.brush is not brush:
        painter.setBrush(brush)
        state.brush = brush
    radius = width * 0.5
    draw_ellipse = painter.drawEllipse
    for point in join_points:
        draw_ellipse(point, radius, radius)


def _paint_polyline(
    painter: QPainter,
    state: _PainterState,
    op: PolylineOp,
    left: float,
    top: float,
    sx: float,
    sy: float,
    source_width: int,
    mirrored: bool,
    scale: float,
) -> None:
    if len(op.points) < 2:
        return
    width = max(1.0, float(op.thickness) * scale)
    if mirrored:
        flip = source_width - 1.0
        points = [
            QPointF(left + (flip - x) * sx, top + y * sy)
            for x, y in op.points
        ]
    else:
        points = [
            QPointF(left + x * sx, top + y * sy)
            for x, y in op.points
        ]
    if width <= 1.0:
        # Up to one pixel wide, Qt's native polyline/polygon path already uses
        # the fast span rasteriser and needs no join reconstruction.
        pen = _pen(op.color, width)
        if state.pen is not pen:
            painter.setPen(pen)
            state.pen = pen
        if state.brush is not _NO_BRUSH:
            painter.setBrush(_NO_BRUSH)
            state.brush = _NO_BRUSH
        polygon = QPolygonF(points)
        if op.closed:
            painter.drawPolygon(polygon)
        else:
            painter.drawPolyline(polygon)
        return

    # Qt's anti-aliased polygon stroker switches to a much slower outline-path
    # rasteriser as soon as the pen is wider than one device pixel, even for
    # tiny four-point marker quads.  Draw each segment as a fast flat-capped
    # line, extend the two ends of open polylines by half a pen width to form
    # square caps, and fill the vertices with discs to reproduce round joins.
    pen = _flat_pen(op.color, width)
    if state.pen is not pen:
        painter.setPen(pen)
        state.pen = pen
    if state.brush is not _NO_BRUSH:
        painter.setBrush(_NO_BRUSH)
        state.brush = _NO_BRUSH
    count = len(points)
    draw_line = painter.drawLine
    if op.closed:
        for index in range(count - 1):
            draw_line(QLineF(points[index], points[index + 1]))
        draw_line(QLineF(points[count - 1], points[0]))
        join_points = points
    else:
        for index in range(count - 1):
            draw_line(QLineF(points[index], points[index + 1]))
        join_points = points[1:-1]
        half_width = width * 0.5
        for anchor, neighbor in ((points[0], points[1]), (points[-1], points[-2])):
            dx = anchor.x() - neighbor.x()
            dy = anchor.y() - neighbor.y()
            length = math.hypot(dx, dy)
            if length > 0.0:
                draw_line(
                    QLineF(
                        anchor.x(),
                        anchor.y(),
                        anchor.x() + dx / length * half_width,
                        anchor.y() + dy / length * half_width,
                    )
                )
    if not join_points:
        return
    painter.setPen(_NO_PEN)
    state.pen = _NO_PEN
    brush = _qcolor(op.color)
    if state.brush is not brush:
        painter.setBrush(brush)
        state.brush = brush
    radius = width * 0.5
    draw_ellipse = painter.drawEllipse
    for point in join_points:
        draw_ellipse(point, radius, radius)


def _paint_circle(
    painter: QPainter,
    state: _PainterState,
    op: CircleOp,
    left: float,
    top: float,
    sx: float,
    sy: float,
    source_width: int,
    mirrored: bool,
    scale: float,
) -> None:
    color = _qcolor(op.color)
    if mirrored:
        cx = left + (source_width - 1.0 - op.center[0]) * sx
    else:
        cx = left + op.center[0] * sx
    cy = top + op.center[1] * sy
    radius = max(0.5, float(op.radius) * scale)
    rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
    if op.thickness < 0:
        if state.pen is not _NO_PEN:
            painter.setPen(_NO_PEN)
            state.pen = _NO_PEN
        if state.brush is not color:
            painter.setBrush(color)
            state.brush = color
    else:
        pen = _pen(op.color, max(1.0, float(op.thickness) * scale))
        if state.pen is not pen:
            painter.setPen(pen)
            state.pen = pen
        if state.brush is not _NO_BRUSH:
            painter.setBrush(_NO_BRUSH)
            state.brush = _NO_BRUSH
    painter.drawEllipse(rect)


def _paint_rect(
    painter: QPainter,
    state: _PainterState,
    op: RectOp,
    left: float,
    top: float,
    sx: float,
    sy: float,
    source_width: int,
    mirrored: bool,
    scale: float,
) -> None:
    color = _qcolor(op.color)
    if mirrored:
        flip = source_width - 1.0
        x1 = left + (flip - op.start[0]) * sx
        x2 = left + (flip - op.end[0]) * sx
    else:
        x1 = left + op.start[0] * sx
        x2 = left + op.end[0] * sx
    y1 = top + op.start[1] * sy
    y2 = top + op.end[1] * sy
    rect = QRectF(
        min(x1, x2),
        min(y1, y2),
        abs(x2 - x1),
        abs(y2 - y1),
    )
    if op.thickness < 0:
        if state.pen is not _NO_PEN:
            painter.setPen(_NO_PEN)
            state.pen = _NO_PEN
        if state.brush is not color:
            painter.setBrush(color)
            state.brush = color
    else:
        pen = _pen(op.color, max(1.0, float(op.thickness) * scale))
        if state.pen is not pen:
            painter.setPen(pen)
            state.pen = pen
        if state.brush is not _NO_BRUSH:
            painter.setBrush(_NO_BRUSH)
            state.brush = _NO_BRUSH
    painter.drawRect(rect)


def _paint_text(
    painter: QPainter,
    state: _PainterState,
    op: TextOp,
    scene: OverlayScene,
    left: float,
    top: float,
    sx: float,
    sy: float,
    mirrored: bool,
    font_family: str,
) -> None:
    pixel_size = max(1, int(round(float(op.font_scale) * FONT_PIXELS_PER_SCALE * sy)))
    font, ascent = _font_with_ascent(pixel_size, font_family)
    if state.font is not font:
        painter.setFont(font)
        state.font = font
    color = _qcolor(op.color)
    if state.pen is not color:
        painter.setPen(color)
        state.pen = color
    if mirrored:
        source_x = scene.width - 1.0 - float(op.origin[0]) - float(op.width)
    else:
        source_x = float(op.origin[0])
    x = left + source_x * sx
    # QPainter.drawText treats the given point as the baseline, while
    # QStaticText is positioned by its top-left corner.
    y = top + float(op.origin[1]) * sy - ascent
    painter.drawStaticText(
        QPointF(x, y),
        _static_text(op.text, pixel_size, font_family),
    )


__all__ = ["FONT_FAMILY", "FONT_PIXELS_PER_SCALE", "paint_overlay_scene"]
