"""Reusable styled widgets shared by the desktop UI."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..overlay import OverlayScene
from . import theme
from .overlay_painter import paint_overlay_scene

TONE_ALIASES = {
    "good": "ok",
    "success": "ok",
    "warning": "warn",
    "error": "bad",
    "danger": "bad",
    "accent": "accent",
    "info": "info",
    "muted": "muted",
    "ok": "ok",
    "warn": "warn",
    "bad": "bad",
}

SETUP_TONES = {
    "ok": "ok",
    "warn": "warn",
    "bad": "bad",
    "info": "muted",
}


def repolish(widget: QWidget) -> None:
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def configure_dialog_default(dialog: QWidget, primary: QPushButton) -> None:
    """Route Enter from input fields to *primary* instead of another button.

    Qt gives dialog push buttons ``autoDefault`` behaviour unless told
    otherwise, which makes Return in a line edit pick whichever button happens
    to come first in the focus chain.  Keep only the intended primary action
    as the default and stop secondary actions from stealing Enter.
    """
    for button in dialog.findChildren(QPushButton):
        button.setDefault(False)
        button.setAutoDefault(False)
    primary.setAutoDefault(True)
    primary.setDefault(True)


def set_text_if_changed(widget, text: str) -> None:
    """Set *text* on a QLabel/QPushButton only when it differs."""
    cache = getattr(widget, "_text_cache", None)
    if cache is not None:
        if cache != text:
            widget.setText(text)
    elif widget.text() != text:
        widget.setText(text)


def set_enabled_if_changed(widget, enabled: bool) -> None:
    """Set a widget's explicit enabled flag only when it changes."""
    enabled = bool(enabled)
    cache = getattr(widget, "_enabled_cache", None)
    if cache is not None:
        if cache != enabled:
            widget.setEnabled(enabled)
    elif widget.isEnabled() != enabled:
        widget.setEnabled(enabled)


class CachedLabel(QLabel):
    """Label that remembers the text applied through ``setText``.

    Status refreshes check whether a label changed on every timer tick.  Qt
    still owns the authoritative string; caching the last string written from
    Python avoids a Qt getter round-trip on the common unchanged path while
    direct ``setText`` callers keep the cache in sync.
    """

    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self._text_cache = super().text()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        super().setText(text)
        self._text_cache = super().text()


class CachedButton(QPushButton):
    """Push button with cached text and explicit enabled state."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self._text_cache = super().text()
        self._enabled_cache = True

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        super().setText(text)
        self._text_cache = super().text()

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802 - Qt override
        super().setEnabled(enabled)
        self._enabled_cache = bool(enabled)

    def setDisabled(self, disabled: bool) -> None:  # noqa: N802 - Qt override
        super().setDisabled(disabled)
        self._enabled_cache = not bool(disabled)


class StatusPill(CachedLabel):
    """Small rounded status chip with semantic colouring."""

    def __init__(self, text: str = "", tone: str = "muted", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setObjectName("statusPill")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._tone = "muted"
        self._property_tone: Optional[str] = None
        self.set_status(text, tone)

    def setProperty(self, name: str, value) -> bool:  # noqa: N802 - Qt override
        result = super().setProperty(name, value)
        if name == "tone":
            self._property_tone = value
        return result

    def set_status(self, text: str, tone: str = "muted") -> None:
        if text != self._text_cache:
            self.setText(text)
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        normalized = TONE_ALIASES.get(tone, "muted")
        if normalized == self._tone and self._property_tone == normalized:
            return
        self._tone = normalized
        self.setProperty("tone", normalized)
        repolish(self)

    def tone(self) -> str:
        return self._tone


class ToggleSwitch(QCheckBox):
    """Compact painted on/off switch (keeps QCheckBox's checkable API)."""

    WIDTH = 42
    HEIGHT = 24

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(self.WIDTH, self.HEIGHT)
        self.toggled.connect(lambda _checked: self.update())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(self.WIDTH, self.HEIGHT)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(self.WIDTH, self.HEIGHT)

    def hitButton(self, pos) -> bool:  # noqa: N802 - Qt override
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        palette = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        checked = self.isChecked()
        track = QRectF(1.0, 3.0, self.WIDTH - 2.0, self.HEIGHT - 6.0)
        if checked:
            track_color = QColor(theme.color("accent"))
        else:
            track_color = QColor(palette["border_strong"])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(track, track.height() / 2.0, track.height() / 2.0)
        knob_d = 16.0
        knob_x = (self.WIDTH - 2.0 - knob_d - 2.0) if checked else 4.0
        knob = QRectF(knob_x, (self.HEIGHT - knob_d) / 2.0, knob_d, knob_d)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(knob)
        if self.hasFocus():
            pen = QPen(QColor(theme.color("accent")))
            pen.setWidthF(1.5)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                QRectF(0.75, 0.75, self.WIDTH - 1.5, self.HEIGHT - 1.5),
                self.HEIGHT / 2.0,
                self.HEIGHT / 2.0,
            )
        painter.end()


class SliderField(QWidget):
    """Labelled integer slider with a live value readout.

    Exposes the same ``minimum()``/``maximum()``/``value()``/``setValue()``
    surface as Qt's numeric inputs so it can be used directly in the settings
    binding table as well as in the compact preview tuning bar.
    """

    valueChanged = Signal(int)
    sliderReleased = Signal()

    def __init__(
        self,
        label: str = "",
        minimum: int = 0,
        maximum: int = 100,
        suffix: str = "%",
        *,
        value: Optional[int] = None,
        value_formatter=None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._minimum = int(minimum)
        self._maximum = max(self._minimum, int(maximum))
        self._suffix = str(suffix)
        self._formatter = value_formatter
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.label = QLabel(str(label))
        self.label.setObjectName("tuningTitle")
        self.label.setVisible(bool(label))
        header.addWidget(self.label)
        header.addStretch(1)
        self.value_label = CachedLabel("")
        self.value_label.setObjectName("tuningValue")
        self.value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        header.addWidget(self.value_label)
        layout.addLayout(header)
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setObjectName("tuningSlider")
        self.slider.setRange(self._minimum, self._maximum)
        span = max(1, self._maximum - self._minimum)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, span // 10))
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
        if label:
            self.slider.setAccessibleName(str(label))
        layout.addWidget(self.slider)
        self._value = int(self.slider.value())
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderReleased.connect(self.sliderReleased.emit)
        if value is not None:
            self.slider.setValue(int(value))
        self._update_value_label(self._value)

    # -- Numeric-input compatibility -------------------------------
    def minimum(self) -> int:
        return self._minimum

    def maximum(self) -> int:
        return self._maximum

    def value(self) -> int:
        return self._value

    def setValue(self, value: int) -> None:  # noqa: N802 - Qt naming
        self.slider.setValue(int(value))

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt override
        super().setToolTip(text)
        slider = getattr(self, "slider", None)
        if slider is not None:
            slider.setToolTip(text)

    # -- Internals -------------------------------------------------
    def _update_value_label(self, value: int) -> None:
        if self._formatter is not None:
            text = self._formatter(int(value))
        else:
            text = f"{int(value)}{self._suffix}"
        set_text_if_changed(self.value_label, text)
        description = f"Current value: {text}"
        if self.slider.accessibleDescription() != description:
            self.slider.setAccessibleDescription(description)

    def _on_slider_changed(self, value: int) -> None:
        self._value = int(value)
        self._update_value_label(self._value)
        self.valueChanged.emit(self._value)


class BrandMark(QWidget):
    """Painted application mark for the sidebar."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(34, 34)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, 33.0, 33.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        painter.fillPath(path, QColor(theme.color("accent")))
        pen = QPen(QColor("#ffffff"))
        pen.setWidthF(2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Two lenses joined by a bridge — a small headset silhouette.
        painter.drawRoundedRect(QRectF(8.2, 11.0, 7.6, 11.0), 3.2, 3.2)
        painter.drawRoundedRect(QRectF(18.2, 11.0, 7.6, 11.0), 3.2, 3.2)
        painter.drawLine(QPointF(15.8, 16.5), QPointF(18.2, 16.5))
        painter.end()


class Card(QFrame):
    """Rounded surface panel with a vertical content layout."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        margins: tuple[int, int, int, int] = (18, 16, 18, 16),
        spacing: int = 10,
    ):
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(spacing)

    def add_widget(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self.body.addWidget(widget, stretch)
        return widget

    def add_layout(self, layout, stretch: int = 0):
        self.body.addLayout(layout, stretch)
        return layout


class SectionCard(Card):
    """Card with a consistent title/subtitle header."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        parent: Optional[QWidget] = None,
        *,
        margins: tuple[int, int, int, int] = (18, 16, 18, 16),
        spacing: int = 10,
    ):
        super().__init__(parent, margins=margins, spacing=spacing)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        titles = QVBoxLayout()
        titles.setContentsMargins(0, 0, 0, 0)
        titles.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")
        titles.addWidget(self.title_label)
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("cardSubtitle")
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        titles.addWidget(self.subtitle_label)
        header.addLayout(titles, 1)
        self.header_extra = QHBoxLayout()
        self.header_extra.setContentsMargins(0, 0, 0, 0)
        self.header_extra.setSpacing(8)
        header.addLayout(self.header_extra)
        self.body.addLayout(header)


class StatCard(QFrame):
    """Glanceable metric tile used on the diagnostics page."""

    def __init__(self, label: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("statCard")
        self._title = str(label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        self.label = QLabel(label.upper())
        self.label.setObjectName("statLabel")
        self.dot = QLabel()
        self.dot.setFixedSize(8, 8)
        top.addWidget(self.label)
        top.addStretch(1)
        top.addWidget(self.dot)
        layout.addLayout(top)
        self.value = CachedLabel("—")
        self.value.setObjectName("statValue")
        self.value.setWordWrap(False)
        layout.addWidget(self.value)
        self.detail = CachedLabel("")
        self.detail.setObjectName("statDetail")
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(28)
        layout.addWidget(self.detail)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._value_cache: Optional[tuple[str, str, str]] = None
        self._tone_color = ""
        self.set_value("—", "", "muted")

    def set_value(self, value: str, detail: str = "", tone: str = "muted") -> None:
        color = theme.color(tone)
        key = (value, detail, color)
        if key == self._value_cache:
            return
        self._value_cache = key
        set_text_if_changed(self.value, value)
        set_text_if_changed(self.detail, detail)
        accessible = f"{self._title}: {value}"
        if detail:
            accessible += f" — {detail}"
        if self.accessibleName() != accessible:
            self.setAccessibleName(accessible)
        if color != self._tone_color:
            self._tone_color = color
            self.dot.setStyleSheet(f"background: {color}; border-radius: 4px;")


class _PreviewCanvas(QLabel):
    """Canvas that paints the preview background, frame and native overlays."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._target = QRectF()
        self._scene: Optional[OverlayScene] = None
        self._overlay_baked = False
        self._opaque = False
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def set_surface(
        self,
        pixmap: QPixmap,
        target: QRectF,
        scene: Optional[OverlayScene],
        *,
        overlay_baked: bool = False,
        opaque: bool = False,
    ) -> None:
        self._pixmap = pixmap
        self._target = QRectF(target)
        self._scene = scene
        self._overlay_baked = bool(overlay_baked)
        self._opaque = bool(opaque)
        self.update()

    def clear_surface(self) -> None:
        self._pixmap = None
        self._target = QRectF()
        self._scene = None
        self._overlay_baked = False
        self._opaque = False
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        painter = QPainter(self)
        pixmap = self._pixmap
        target = self._target
        if pixmap is None or pixmap.isNull() or target.isEmpty():
            # Paint the solid preview background directly instead of routing
            # through QLabel's stylesheet machinery on every 30 Hz frame.  The
            # stylesheet only fills this label with preview_bg (its radius is
            # not visible in Qt's QLabel background fill), so the pixels are
            # identical.
            painter.fillRect(self.rect(), QColor(theme.color("preview_bg")))
            painter.end()
            return
        target_width = int(round(target.width()))
        target_height = int(round(target.height()))
        target_left = int(round(target.left()))
        target_top = int(round(target.top()))
        if (
            pixmap.width() == target_width
            and pixmap.height() == target_height
            and target.left() == target_left
            and target.top() == target_top
        ):
            # The pipeline already scaled the frame to this exact surface, so
            # a pixel-aligned blit avoids the smooth-transform path.  Opaque
            # frames also cover their target completely, so only the
            # letterbox bars need the theme background instead of the whole
            # canvas.
            if not self._opaque:
                painter.fillRect(self.rect(), QColor(theme.color("preview_bg")))
            elif (
                target_left > 0
                or target_top > 0
                or target_left + target_width < self.width()
                or target_top + target_height < self.height()
            ):
                background = QColor(theme.color("preview_bg"))
                if target_left > 0:
                    painter.fillRect(0, 0, target_left, self.height(), background)
                right = target_left + target_width
                if right < self.width():
                    painter.fillRect(
                        right, 0, self.width() - right, self.height(), background
                    )
                if target_top > 0:
                    painter.fillRect(0, 0, self.width(), target_top, background)
                bottom = target_top + target_height
                if bottom < self.height():
                    painter.fillRect(
                        0, bottom, self.width(), self.height() - bottom, background
                    )
            painter.drawPixmap(target_left, target_top, pixmap)
        else:
            painter.fillRect(self.rect(), QColor(theme.color("preview_bg")))
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))
        if not self._overlay_baked:
            paint_overlay_scene(painter, self._scene, target)
        painter.end()


def _fit_rect(source_width: int, source_height: int, area_width: int, area_height: int) -> QRectF:
    if source_width <= 0 or source_height <= 0 or area_width <= 0 or area_height <= 0:
        return QRectF()
    scale = min(area_width / float(source_width), area_height / float(source_height))
    width = max(1, int(round(source_width * scale)))
    height = max(1, int(round(source_height * scale)))
    x = (area_width - width) // 2
    y = (area_height - height) // 2
    return QRectF(float(x), float(y), float(width), float(height))


class PreviewWidget(QFrame):
    """Camera viewport with placeholder, live badge and overlay widgets."""

    surface_resized = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("previewFrame")
        self.setMinimumSize(360, 202)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(0)
        self._image = _PreviewCanvas(self)
        self._image.setObjectName("previewLabel")
        self._image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image.setMinimumSize(200, 112)
        self._image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image.setAccessibleName("Camera preview")
        self._image.installEventFilter(self)
        layout.addWidget(self._image, 1)

        self._badge = QLabel(self._image)
        self._badge.setObjectName("previewBadge")
        self._badge.setProperty("tone", "muted")
        self._badge.hide()
        self._info = QLabel(self._image)
        self._info.setObjectName("previewBadge")
        self._info.setProperty("tone", "muted")
        self._info.hide()
        self._placeholder_title = QLabel(self._image)
        self._placeholder_title.setObjectName("previewTitle")
        self._placeholder_title.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
        self._placeholder_subtitle = QLabel(self._image)
        self._placeholder_subtitle.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self._placeholder_subtitle.setWordWrap(True)
        self._placeholder_subtitle.setObjectName("previewSubtitle")
        self._source_pixmap: Optional[QPixmap] = None
        self._source_qimage: Optional[QImage] = None
        self._source_size: tuple[int, int] = (0, 0)
        self._source_opaque = False
        self._surface_size: tuple[int, int] = (0, 0)
        self._scene: Optional[OverlayScene] = None
        self._overlay_baked = False
        self._badge_key: Optional[tuple[str, str]] = None
        self._info_key: Optional[str] = None
        self._placeholder_key: Optional[tuple[str, str]] = None
        self._accessible_description = ""
        self._custom_overlays: list[tuple[QWidget, Qt.AlignmentFlag, int]] = []

    # -- API -----------------------------------------------------------
    def add_overlay(
        self,
        widget: QWidget,
        alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignRight
        | Qt.AlignmentFlag.AlignBottom,
        margin: int = 12,
    ) -> None:
        """Place *widget* above the preview image at a corner."""
        widget.setParent(self._image)
        self._custom_overlays.append((widget, alignment, int(margin)))
        self._layout_overlays()

    def layout_overlays(self) -> None:
        self._layout_overlays()

    def _update_accessible_description(self) -> None:
        parts: list[str] = []
        if self._badge_key is not None and self._badge_key[0]:
            parts.append(self._badge_key[0])
        if self._info_key:
            parts.append(self._info_key)
        if self._source_pixmap is None and self._placeholder_key is not None:
            title, subtitle = self._placeholder_key
            if title:
                parts.append(title)
            if subtitle:
                parts.append(subtitle)
        description = ". ".join(parts)
        if description == self._accessible_description:
            return
        self._accessible_description = description
        self._image.setAccessibleDescription(description)

    def set_frame(
        self,
        image: QImage,
        scene: Optional[OverlayScene] = None,
        *,
        overlay_baked: bool = False,
    ) -> None:
        if (
            image is None
            or image.isNull()
            or image.width() <= 0
            or image.height() <= 0
        ):
            self.clear_frame()
            return
        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            self.clear_frame()
            return
        self._source_pixmap = pixmap
        # QPixmap can share a native-format QImage buffer without copying, so
        # retain the Python QImage (and its NumPy owner) while it is painted.
        self._source_qimage = image
        self._scene = scene
        self._overlay_baked = bool(overlay_baked)
        if scene is not None and scene.width > 0 and scene.height > 0:
            self._source_size = (int(scene.width), int(scene.height))
        else:
            self._source_size = (image.width(), image.height())
        self._source_opaque = not image.hasAlphaChannel()
        self._placeholder_title.hide()
        self._placeholder_subtitle.hide()
        self._placeholder_key = None
        self._update_accessible_description()
        self._rescale()

    def clear_frame(self) -> None:
        if (
            self._source_pixmap is None
            and self._source_qimage is None
            and self._scene is None
            and self._source_size == (0, 0)
        ):
            return
        self._source_pixmap = None
        self._source_qimage = None
        self._scene = None
        self._overlay_baked = False
        self._source_size = (0, 0)
        self._source_opaque = False
        self._placeholder_key = None
        self._update_accessible_description()
        self._image.clear_surface()

    def set_placeholder(self, title: str, subtitle: str = "") -> None:
        key = (title, subtitle)
        changed = key != self._placeholder_key
        if changed:
            self._placeholder_key = key
            if self._placeholder_title.text() != title:
                self._placeholder_title.setText(title)
            if self._placeholder_subtitle.text() != subtitle:
                self._placeholder_subtitle.setText(subtitle)
            self._update_accessible_description()
        if self._source_pixmap is None:
            title_hidden = self._placeholder_title.isHidden()
            subtitle_hidden = self._placeholder_subtitle.isHidden()
            subtitle_visible = bool(subtitle)
            subtitle_changed = subtitle_hidden == subtitle_visible
            if title_hidden:
                self._placeholder_title.show()
            if subtitle_changed:
                self._placeholder_subtitle.setVisible(subtitle_visible)
            if changed or title_hidden or subtitle_changed:
                self._layout_overlays()

    def set_badge(self, text: str, tone: str = "muted") -> None:
        normalized = TONE_ALIASES.get(tone, "muted")
        key = (text, normalized)
        if key == self._badge_key:
            return
        self._badge_key = key
        if self._badge.text() != text:
            self._badge.setText(text)
        if self._badge.property("tone") != normalized:
            self._badge.setProperty("tone", normalized)
            repolish(self._badge)
        self._badge.setVisible(bool(text))
        self._update_accessible_description()
        self._layout_overlays()

    def set_info(self, text: str) -> None:
        if text == self._info_key:
            return
        self._info_key = text
        if self._info.text() != text:
            self._info.setText(text)
        self._info.setVisible(bool(text))
        self._update_accessible_description()
        self._layout_overlays()

    def has_frame(self) -> bool:
        return self._source_pixmap is not None and not self._source_pixmap.isNull()

    # -- Layout --------------------------------------------------------
    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt override
        if watched is self._image and event.type() == QEvent.Type.Resize:
            self._rescale()
            self._layout_overlays()
        return super().eventFilter(watched, event)

    def _rescale(self) -> None:
        pixmap = self._source_pixmap
        if pixmap is None or pixmap.isNull():
            return
        size = self._image.size()
        if size.width() <= 1 or size.height() <= 1:
            return
        source_width, source_height = self._source_size
        if source_width <= 0 or source_height <= 0:
            source_width, source_height = pixmap.width(), pixmap.height()
        target = _fit_rect(
            source_width,
            source_height,
            size.width(),
            size.height(),
        )
        if target.isEmpty():
            return
        self._image.set_surface(
            pixmap,
            target,
            self._scene,
            overlay_baked=self._overlay_baked,
            opaque=self._source_opaque,
        )
        surface_size = (int(target.width()), int(target.height()))
        if surface_size != self._surface_size:
            self._surface_size = surface_size
            self.surface_resized.emit(surface_size[0], surface_size[1])

    def _layout_overlays(self) -> None:
        width = self._image.width()
        height = self._image.height()
        margin = 12
        if not self._badge.isHidden():
            self._badge.adjustSize()
            self._badge.move(margin, margin)
            self._badge.raise_()
        if not self._info.isHidden():
            self._info.adjustSize()
            self._info.move(max(margin, width - self._info.width() - margin), margin)
            self._info.raise_()
        if not self._placeholder_title.isHidden() or not self._placeholder_subtitle.isHidden():
            usable = max(80, width - 64)
            title_h = 26
            subtitle_h = 44
            total = title_h + (subtitle_h if not self._placeholder_subtitle.isHidden() else 0) + 4
            top = max(20, (height - total) // 2)
            self._placeholder_title.setGeometry((width - usable) // 2, top, usable, title_h)
            self._placeholder_subtitle.setGeometry(
                (width - usable) // 2, top + title_h + 4, usable, subtitle_h
            )
            self._placeholder_title.raise_()
            self._placeholder_subtitle.raise_()

        bottom_right: list[QWidget] = []
        bottom_left: list[tuple[QWidget, int]] = []
        for widget, alignment, widget_margin in self._custom_overlays:
            if widget.isHidden():
                continue
            if alignment & Qt.AlignmentFlag.AlignBottom:
                if alignment & Qt.AlignmentFlag.AlignRight:
                    bottom_right.append(widget)
                else:
                    bottom_left.append((widget, widget_margin))

        reserved_right = 0
        for widget in bottom_right:
            widget.adjustSize()
            w = widget.width()
            h = widget.height()
            x = max(margin, width - w - margin)
            y = max(margin, height - h - margin)
            widget.move(x, y)
            widget.raise_()
            reserved_right = max(
                reserved_right, width - x + margin
            )

        for widget, widget_margin in bottom_left:
            available = max(
                120,
                width - widget_margin - reserved_right - widget_margin,
            )
            available = min(available, widget.maximumWidth())
            if widget.hasHeightForWidth():
                h = widget.heightForWidth(available)
            else:
                h = widget.sizeHint().height()
            if h <= 0:
                h = widget.sizeHint().height()
            h = max(1, min(h, max(1, height - widget_margin - margin)))
            y = max(margin, height - h - widget_margin)
            widget.setGeometry(widget_margin, y, available, h)
            widget.raise_()

        for widget, alignment, widget_margin in self._custom_overlays:
            if widget.isHidden():
                continue
            if alignment & Qt.AlignmentFlag.AlignBottom:
                continue
            widget.adjustSize()
            w = widget.width()
            h = widget.height()
            if alignment & Qt.AlignmentFlag.AlignRight:
                x = max(margin, width - w - widget_margin)
            elif alignment & Qt.AlignmentFlag.AlignHCenter:
                x = max(margin, (width - w) // 2)
            else:
                x = widget_margin
            if alignment & Qt.AlignmentFlag.AlignVCenter:
                y = max(margin, (height - h) // 2)
            elif alignment & Qt.AlignmentFlag.AlignBottom:
                y = max(margin, height - h - widget_margin)
            else:
                y = widget_margin
            widget.move(x, y)
            widget.raise_()


class AlertBanner(QFrame):
    """Inline dismissible notification bar."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("alertBanner")
        self.setProperty("tone", "info")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 8, 8)
        layout.setSpacing(8)
        self._dot = QLabel()
        self._dot.setFixedSize(8, 8)
        layout.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.label, 1)
        self.close_button = QPushButton("×")
        self.close_button.setProperty("variant", "ghost")
        self.close_button.setProperty("compact", "true")
        self.close_button.setFixedSize(24, 24)
        self.close_button.setToolTip("Dismiss")
        self.close_button.setAccessibleName("Dismiss notification")
        self.close_button.clicked.connect(self.hide)
        layout.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)
        self._tone_color = ""
        self.hide()

    def text(self) -> str:
        return self.label.text()

    def show_message(self, text: str, tone: str = "info", timeout_ms: int = 0) -> None:
        tone = TONE_ALIASES.get(tone, "info")
        tone_changed = self.property("tone") != tone
        if tone_changed:
            self.setProperty("tone", tone)
            repolish(self)
        color = theme.color(tone)
        if tone_changed or color != self._tone_color:
            self._tone_color = color
            self._dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        if self.label.text() != text:
            self.label.setText(text)
        tone_label = {
            "ok": "Success",
            "warn": "Warning",
            "bad": "Error",
        }.get(tone, "Notice")
        accessible = f"{tone_label}: {text}" if text else tone_label
        if self.label.accessibleName() != accessible:
            self.label.setAccessibleName(accessible)
        if self.isHidden():
            self.show()
        self._hide_timer.stop()
        if timeout_ms > 0:
            self._hide_timer.start(int(timeout_ms))


class IssueRow(QFrame):
    """One warning/error with an optional one-click solution."""

    action_clicked = Signal(str)

    def __init__(self, item_id: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.item_id = item_id
        self._action = ""
        self._content_key: Optional[tuple] = None
        self._tone_color = ""
        self.setObjectName("issueRow")
        self.setProperty("setup_id", item_id)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setSpacing(10)
        self.dot = QLabel("●")
        self.dot.setFixedWidth(12)
        self.dot.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignTop)
        text_column = QVBoxLayout()
        text_column.setContentsMargins(0, 0, 0, 0)
        text_column.setSpacing(2)
        self.title_label = QLabel("")
        self.title_label.setStyleSheet("font-weight: 600;")
        self.summary_label = QLabel("")
        self.summary_label.setObjectName("mutedLabel")
        self.summary_label.setWordWrap(True)
        text_column.addWidget(self.title_label)
        text_column.addWidget(self.summary_label)
        layout.addLayout(text_column, 1)
        self.button = QPushButton("Open")
        self.button.setProperty("compact", "true")
        self.button.clicked.connect(self._clicked)
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignTop)

    def _clicked(self) -> None:
        if self._action:
            self.action_clicked.emit(self._action)

    def set_enabled(self, enabled: bool) -> None:
        target = bool(enabled) and bool(self._action)
        if self.button.isEnabled() != target:
            self.button.setEnabled(target)

    def set_content(
        self,
        title: str,
        summary: str,
        *,
        tone: str = "warn",
        action: str = "",
        action_label: str = "Open",
        tooltip: str = "",
    ) -> bool:
        tone = TONE_ALIASES.get(tone, "warn")
        color = theme.color(tone)
        key = (color, title, summary, action, action_label, tooltip)
        if key == self._content_key:
            return False
        self._content_key = key
        if color != self._tone_color:
            self._tone_color = color
            self.dot.setStyleSheet(f"color: {color}; font-size: 13px;")
        if self.title_label.text() != title:
            self.title_label.setText(title)
        if self.summary_label.text() != summary:
            self.summary_label.setText(summary)
        accessible_row = f"{title}: {summary}" if title and summary else title or summary
        if self.accessibleName() != accessible_row:
            self.setAccessibleName(accessible_row)
        tip = tooltip or summary
        if self.toolTip() != tip:
            self.setToolTip(tip)
        self._action = action
        if self.button.text() != action_label:
            self.button.setText(action_label)
        accessible_name = (
            f"{action_label}: {title}" if title else action_label
        )
        if self.button.accessibleName() != accessible_name:
            self.button.setAccessibleName(accessible_name)
        if self.button.accessibleDescription() != tip:
            self.button.setAccessibleDescription(tip)
        enabled = bool(action)
        if self.button.isHidden() == enabled:
            self.button.setVisible(enabled)
        if self.button.isEnabled() != enabled:
            self.button.setEnabled(enabled)
        return True

    def update_item(self, item) -> bool:
        parts = [item.summary]
        if item.guidance:
            parts.append(item.guidance)
        return self.set_content(
            item.title,
            " — ".join(part for part in parts if part),
            tone=getattr(item, "state", "warn"),
            action=item.action or "",
            action_label=item.action_label or "Open",
            tooltip=item.guidance or item.summary,
        )


__all__ = [
    "AlertBanner",
    "BrandMark",
    "CachedButton",
    "CachedLabel",
    "Card",
    "IssueRow",
    "PreviewWidget",
    "SectionCard",
    "StatCard",
    "StatusPill",
    "ToggleSwitch",
    "repolish",
    "set_enabled_if_changed",
    "set_text_if_changed",
]
