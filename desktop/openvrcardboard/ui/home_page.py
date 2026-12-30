"""Preview page: live camera view with warning/error overlays."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..setup_guide import SETUP_STATE_BAD, SETUP_STATE_WARN, SetupReport
from ..tuning import (
    PREDICTION_STRENGTH_DEFAULT,
    SMOOTHNESS_DEFAULT,
    smoothness_label,
)
from . import formatting
from .components import (
    CachedButton,
    IssueRow,
    PreviewWidget,
    SliderField,
    set_enabled_if_changed,
)


def _keep_qimage_buffer(image: QImage, buffer: np.ndarray) -> QImage:
    """Tie a NumPy buffer's lifetime to the Python ``QImage`` wrapper."""
    setattr(image, "_numpy_buffer", buffer)
    return image


def _numpy_to_qimage(
    array: np.ndarray, max_width: Optional[int] = None, *, copy: bool = True
) -> Optional[QImage]:
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[2] == 4:
        height, width = array.shape[:2]
        if height <= 0 or width <= 0:
            return None
        converted = not array.flags.c_contiguous
        contiguous = (
            array if array.flags.c_contiguous else np.ascontiguousarray(array)
        )
        # Pipeline preview surfaces are BGRA bytes, which match the native
        # little-endian Format_RGB32 layout.  QPixmap.fromImage() can share
        # this buffer directly, avoiding a full-frame GUI-thread conversion.
        image = QImage(
            contiguous.data,
            width,
            height,
            contiguous.strides[0],
            QImage.Format.Format_RGB32,
        )
        if max_width is not None and max_width > 0 and width > max_width:
            return image.scaledToWidth(
                int(max_width), Qt.TransformationMode.SmoothTransformation
            )
        if copy or converted:
            return image.copy()
        return _keep_qimage_buffer(image, contiguous)
    if array.ndim == 3 and array.shape[2] == 3:
        height, width = array.shape[:2]
        if height <= 0 or width <= 0:
            return None
        bgr_format = getattr(QImage.Format, "Format_BGR888", None)
        contiguous = (
            array if array.flags.c_contiguous else np.ascontiguousarray(array)
        )
        converted = contiguous is not array or bgr_format is None
        if bgr_format is not None:
            image = QImage(
                contiguous.data,
                width,
                height,
                contiguous.strides[0],
                bgr_format,
            )
        else:
            rgb = np.ascontiguousarray(array[:, :, ::-1])
            image = QImage(
                rgb.data,
                width,
                height,
                rgb.strides[0],
                QImage.Format.Format_RGB888,
            )
        if max_width is not None and max_width > 0 and width > max_width:
            return image.scaledToWidth(
                int(max_width), Qt.TransformationMode.SmoothTransformation
            )
        if copy or converted:
            return image.copy()
        # QImage does not own caller-provided buffers; keep the NumPy owner
        # alive (and detach copied buffers when a conversion was required).
        return _keep_qimage_buffer(image, contiguous)
    if array.ndim == 2:
        height, width = array.shape[:2]
        if height <= 0 or width <= 0:
            return None
        converted = not array.flags.c_contiguous
        contiguous = (
            array if array.flags.c_contiguous else np.ascontiguousarray(array)
        )
        image = QImage(
            contiguous.data,
            width,
            height,
            contiguous.strides[0],
            QImage.Format.Format_Grayscale8,
        )
        if max_width is not None and max_width > 0 and width > max_width:
            return image.scaledToWidth(
                int(max_width), Qt.TransformationMode.SmoothTransformation
            )
        if copy or converted:
            return image.copy()
        return _keep_qimage_buffer(image, contiguous)
    return None


def _set_enabled(widget: QWidget, enabled: bool) -> None:
    set_enabled_if_changed(widget, enabled)


def _set_visible(widget: QWidget, visible: bool) -> None:
    visible = bool(visible)
    # isHidden() is the explicit flag, so a parent being hidden does not make
    # every refresh re-show its children.
    if widget.isHidden() == visible:
        widget.setVisible(visible)


class HomePage(QWidget):
    """Camera preview with compact overlays for warnings and quick actions."""

    setup_action = Signal(str)
    recenter_requested = Signal()
    prediction_changed = Signal(int)
    smoothness_changed = Signal(int)
    tuning_committed = Signal()
    preview_surface_resized = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._last_preview_sequence = -1
        self._busy = False
        self._issues_minimized = False
        self._issue_counts = {"bad": 0, "warn": 0}
        self._shown_issue_ids: tuple[str, ...] = ()
        self._displayed_issue_tone: Optional[str] = None
        self._displayed_issue_counts = {"bad": 0, "warn": 0}
        self.issue_rows: dict[str, IssueRow] = {}
        self._build_ui()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(0)

        self.preview_widget = PreviewWidget()
        self.preview_widget.surface_resized.connect(
            self.preview_surface_resized.emit
        )
        layout.addWidget(self.preview_widget, 1)

        self.tuning_bar = QFrame()
        self.tuning_bar.setObjectName("tuningBar")
        tuning_layout = QHBoxLayout(self.tuning_bar)
        tuning_layout.setContentsMargins(14, 7, 14, 9)
        tuning_layout.setSpacing(24)
        self.prediction_slider = SliderField(
            "Prediction strength",
            0,
            100,
            "%",
            value=PREDICTION_STRENGTH_DEFAULT,
        )
        self.prediction_slider.setToolTip(
            "Scales the adaptive driver prediction horizon from 0% (poses "
            "sent exactly as measured) to 100%."
        )
        self.prediction_slider.valueChanged.connect(self.prediction_changed.emit)
        self.prediction_slider.sliderReleased.connect(self.tuning_committed.emit)
        tuning_layout.addWidget(self.prediction_slider, 1)
        self.smoothness_slider = SliderField(
            "Movement smoothness",
            0,
            100,
            "%",
            value=SMOOTHNESS_DEFAULT,
            value_formatter=smoothness_label,
        )
        self.smoothness_slider.setToolTip(
            "Smooths tracked board movement: 0% Responsive, 50% Balanced "
            "(default), 100% Comfort. Lower is more responsive; higher is steadier."
        )
        self.smoothness_slider.valueChanged.connect(self.smoothness_changed.emit)
        self.smoothness_slider.sliderReleased.connect(self.tuning_committed.emit)
        tuning_layout.addWidget(self.smoothness_slider, 1)
        layout.addSpacing(10)
        layout.addWidget(self.tuning_bar)

        self.issue_overlay = QFrame()
        self.issue_overlay.setObjectName("previewIssues")
        self.issue_overlay.setMaximumWidth(760)
        self.issue_overlay.setProperty("tone", "warn")
        self._issue_outer = QVBoxLayout(self.issue_overlay)
        self._issue_outer.setContentsMargins(6, 5, 6, 6)
        self._issue_outer.setSpacing(2)

        self.issue_summary_bar = QWidget(self.issue_overlay)
        self.issue_summary_bar.setObjectName("issueSummaryBar")
        summary_layout = QHBoxLayout(self.issue_summary_bar)
        summary_layout.setContentsMargins(4, 1, 0, 1)
        summary_layout.setSpacing(8)
        self.issue_overlay.setAccessibleName("Setup warnings and errors")
        self.issue_title = QLabel("Needs attention", self.issue_summary_bar)
        self.issue_title.setObjectName("issueSummaryTitle")
        summary_layout.addWidget(self.issue_title)
        summary_layout.addStretch(1)
        self.issue_bad_count = QLabel("", self.issue_summary_bar)
        self.issue_bad_count.setObjectName("issueCountBad")
        self.issue_bad_count.setToolTip("Errors")
        summary_layout.addWidget(self.issue_bad_count)
        self.issue_warn_count = QLabel("", self.issue_summary_bar)
        self.issue_warn_count.setObjectName("issueCountWarn")
        self.issue_warn_count.setToolTip("Warnings")
        summary_layout.addWidget(self.issue_warn_count)
        self.minimize_button = QPushButton("−", self.issue_summary_bar)
        self.minimize_button.setObjectName("issueToggle")
        self.minimize_button.setFixedSize(22, 22)
        self.minimize_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.minimize_button.setToolTip("Minimize warnings")
        self.minimize_button.setAccessibleName("Minimize warnings")
        self.minimize_button.clicked.connect(self.toggle_minimized)
        summary_layout.addWidget(self.minimize_button)
        self._issue_outer.addWidget(self.issue_summary_bar)

        self._issue_body = QWidget(self.issue_overlay)
        self._issue_layout = QVBoxLayout(self._issue_body)
        self._issue_layout.setContentsMargins(0, 0, 0, 0)
        self._issue_layout.setSpacing(2)
        self._issue_outer.addWidget(self._issue_body)
        self.issue_overlay.hide()
        self.preview_widget.add_overlay(
            self.issue_overlay,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
        )

        self.recenter_button = CachedButton("Recenter view")
        self.recenter_button.setProperty("compact", "true")
        self.recenter_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.recenter_button.setToolTip(
            "Re-zero the phone headset orientation (Ctrl+R)"
        )
        self.recenter_button.setAccessibleName("Recenter view")
        self.recenter_button.setAccessibleDescription(
            "Re-zero the phone headset orientation (Ctrl+R)"
        )
        self.recenter_button.clicked.connect(self.recenter_requested.emit)
        self.preview_widget.add_overlay(
            self.recenter_button,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )

    # ------------------------------------------------------------------
    # Warning/error overlays
    # ------------------------------------------------------------------
    def set_setup_report(self, report: SetupReport) -> None:
        issues = [
            item
            for item in report.items
            if item.state in (SETUP_STATE_BAD, SETUP_STATE_WARN)
        ]
        self._show_issues(issues)

    def show_setup_error(self, exc: Exception) -> None:
        row = self._ensure_issue_row("setup_check")
        changed = row.set_content(
            "Setup check failed",
            f"{type(exc).__name__}: {exc}",
            tone="bad",
        )
        row.set_enabled(False)
        self._issue_counts = {"bad": 1, "warn": 0}
        self._show_issue_rows([row], tone="bad", content_changed=changed)

    def _show_issues(self, issues) -> None:
        rows: list[IssueRow] = []
        counts = {"bad": 0, "warn": 0}
        content_changed = False
        for item in issues:
            row = self._ensure_issue_row(item.id)
            content_changed = row.update_item(item) or content_changed
            row.set_enabled(not self._busy)
            rows.append(row)
            state = getattr(item, "state", SETUP_STATE_WARN)
            counts["bad" if state == SETUP_STATE_BAD else "warn"] += 1
        tone = "bad" if counts["bad"] else "warn"
        if not issues:
            self._issue_counts = {"bad": 0, "warn": 0}
            if (
                not self.issue_rows
                and not self._shown_issue_ids
                and self.issue_overlay.isHidden()
                and not self._issues_minimized
            ):
                return
            self.issue_overlay.hide()
            self._shown_issue_ids = ()
            self._displayed_issue_tone = None
            self._displayed_issue_counts = {"bad": 0, "warn": 0}
            self._set_minimized(False)
            for row in self.issue_rows.values():
                self._issue_layout.removeWidget(row)
                row.setParent(None)
                row.deleteLater()
            self.issue_rows.clear()
            self.preview_widget.layout_overlays()
            return
        self._issue_counts = counts
        self._show_issue_rows(rows, tone=tone, content_changed=content_changed)

    def _show_issue_rows(
        self,
        rows: list[IssueRow],
        *,
        tone: str,
        content_changed: bool = False,
    ) -> None:
        desired_ids = tuple(row.item_id for row in rows)
        layout_matches = (
            desired_ids == self._shown_issue_ids
            and self._issue_layout.count() == len(rows)
            and all(
                (item := self._issue_layout.itemAt(index)) is not None
                and item.widget() is row
                for index, row in enumerate(rows)
            )
        )
        counts_changed = dict(self._issue_counts) != self._displayed_issue_counts
        tone_changed = (
            tone != self._displayed_issue_tone
            or self.issue_overlay.property("tone") != tone
        )
        if layout_matches and not counts_changed and not tone_changed:
            # Periodic setup refreshes usually return the same report.  Keep
            # the existing rows and widgets in place instead of re-polishing
            # styles and rebuilding the layout every two seconds, which also
            # avoids dropping hover/focus on an issue's action button.
            if content_changed:
                self.preview_widget.layout_overlays()
            if self.issue_overlay.isHidden():
                self.issue_overlay.show()
            return
        if not layout_matches:
            active_ids = set(desired_ids)
            for item_id, row in list(self.issue_rows.items()):
                if item_id in active_ids:
                    continue
                self._issue_layout.removeWidget(row)
                row.setParent(None)
                row.deleteLater()
                del self.issue_rows[item_id]
            while self._issue_layout.count():
                item = self._issue_layout.takeAt(0)
                widget = item.widget() if item is not None else None
                if widget is not None:
                    widget.setParent(None)
            for row in rows:
                self._issue_layout.addWidget(row)
                row.show()
        self._update_issue_summary(tone)
        if tone_changed:
            if self.issue_overlay.property("tone") != tone:
                self.issue_overlay.setProperty("tone", tone)
            style = self.issue_overlay.style()
            if style is not None:
                style.unpolish(self.issue_overlay)
                style.polish(self.issue_overlay)
            self.issue_overlay.update()
        if self.issue_overlay.isHidden():
            self.issue_overlay.show()
        self.preview_widget.layout_overlays()
        self._shown_issue_ids = desired_ids
        self._displayed_issue_tone = tone
        self._displayed_issue_counts = dict(self._issue_counts)

    def _update_issue_summary(self, tone: Optional[str] = None) -> None:
        bad = int(self._issue_counts.get("bad", 0))
        warn = int(self._issue_counts.get("warn", 0))
        bad_text = f"✕ {bad}" if bad else ""
        if self.issue_bad_count.text() != bad_text:
            self.issue_bad_count.setText(bad_text)
        _set_visible(self.issue_bad_count, bad > 0)
        bad_description = (
            f"{bad} {'error' if bad == 1 else 'errors'}" if bad else ""
        )
        if self.issue_bad_count.accessibleName() != bad_description:
            self.issue_bad_count.setAccessibleName(bad_description)
        if self.issue_bad_count.toolTip() != bad_description:
            self.issue_bad_count.setToolTip(bad_description)
        warn_text = f"⚠ {warn}" if warn else ""
        if self.issue_warn_count.text() != warn_text:
            self.issue_warn_count.setText(warn_text)
        _set_visible(self.issue_warn_count, warn > 0)
        warn_description = (
            f"{warn} {'warning' if warn == 1 else 'warnings'}" if warn else ""
        )
        if self.issue_warn_count.accessibleName() != warn_description:
            self.issue_warn_count.setAccessibleName(warn_description)
        if self.issue_warn_count.toolTip() != warn_description:
            self.issue_warn_count.setToolTip(warn_description)
        _set_visible(self.issue_title, not self._issues_minimized)
        _set_visible(self._issue_body, not self._issues_minimized)
        minimize_text = "+" if self._issues_minimized else "−"
        if self.minimize_button.text() != minimize_text:
            self.minimize_button.setText(minimize_text)
        minimize_tip = (
            "Expand warnings" if self._issues_minimized else "Minimize warnings"
        )
        if self.minimize_button.toolTip() != minimize_tip:
            self.minimize_button.setToolTip(minimize_tip)
        if self.minimize_button.accessibleName() != minimize_tip:
            self.minimize_button.setAccessibleName(minimize_tip)
        if self._issues_minimized:
            self.issue_summary_bar.adjustSize()
            compact_width = max(
                68, int(self.issue_summary_bar.sizeHint().width()) + 12
            )
            if self.issue_overlay.maximumWidth() != compact_width:
                self.issue_overlay.setMaximumWidth(compact_width)
        elif self.issue_overlay.maximumWidth() != 760:
            self.issue_overlay.setMaximumWidth(760)
        if tone is not None and self.issue_overlay.property("tone") != tone:
            self.issue_overlay.setProperty("tone", tone)

    def toggle_minimized(self) -> None:
        self._set_minimized(not self._issues_minimized)

    def _set_minimized(self, minimized: bool) -> None:
        minimized = bool(minimized)
        if minimized == self._issues_minimized:
            return
        self._issues_minimized = minimized
        self._update_issue_summary()
        self.issue_overlay.adjustSize()
        self.preview_widget.layout_overlays()

    def is_issue_overlay_minimized(self) -> bool:
        return self._issues_minimized

    def _ensure_issue_row(self, item_id: str) -> IssueRow:
        row = self.issue_rows.get(item_id)
        if row is None:
            row = IssueRow(item_id)
            row.action_clicked.connect(self.setup_action.emit)
            self.issue_rows[item_id] = row
        return row

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        enabled = not self._busy
        for row in self.issue_rows.values():
            row.set_enabled(enabled)
        _set_enabled(self.recenter_button, enabled)
        _set_enabled(self.prediction_slider, enabled)
        _set_enabled(self.smoothness_slider, enabled)

    def sync_tuning(self, prediction_strength: int, smoothness: int) -> None:
        """Sync the preview sliders with runtime config without re-emitting."""
        finite_int = formatting.finite_int
        for slider, value in (
            (self.prediction_slider, prediction_strength),
            (self.smoothness_slider, smoothness),
        ):
            target = max(
                slider.minimum(),
                min(slider.maximum(), finite_int(value)),
            )
            if slider.value() == target:
                continue
            previous = slider.blockSignals(True)
            try:
                slider.setValue(target)
            finally:
                slider.blockSignals(previous)

    # ------------------------------------------------------------------
    # Live status
    # ------------------------------------------------------------------
    def update_status(self, status, tracking: dict, runtime=None) -> None:
        preview_widget = self.preview_widget
        info = tracking.get("camera") or {}
        running = bool(tracking.get("running", False))
        if not running:
            preview_widget.clear_frame()
            preview_widget.set_placeholder(
                "Tracking paused",
                "Press Start tracking in the top bar to open the camera and "
                "start tracking.",
            )
            preview_widget.set_badge("PAUSED", "muted")
            preview_widget.set_info("")
        elif info.get("error"):
            preview_widget.clear_frame()
            preview_widget.set_placeholder("Camera unavailable", str(info["error"]))
            preview_widget.set_badge("ERROR", "bad")
            preview_widget.set_info("")
        elif not info.get("opened"):
            preview_widget.clear_frame()
            preview_widget.set_placeholder(
                "Opening camera", "Connecting to the capture device…"
            )
            preview_widget.set_badge("STARTING", "warn")
            preview_widget.set_info("")
        else:
            width = formatting.finite_int(info.get("width"))
            height = formatting.finite_int(info.get("height"))
            fps = formatting.format_float_0(info.get("fps"))
            preview_widget.set_badge("LIVE", "ok")
            preview_widget.set_info(
                f"{width}×{height} · {fps} fps" if width and height else f"{fps} fps"
            )
            if not preview_widget.has_frame():
                preview_widget.set_placeholder(
                    "Waiting for first frame",
                    "The live preview appears here as soon as the camera delivers a frame.",
                )

        _set_enabled(self.recenter_button, not self._busy)

    def update_preview(
        self,
        image,
        sequence: int,
        *,
        max_width: Optional[int] = None,
        scene=None,
        overlay_baked: bool = False,
    ) -> None:
        if image is None:
            if sequence != self._last_preview_sequence:
                self._last_preview_sequence = sequence
                self.preview_widget.clear_frame()
            return
        if sequence == self._last_preview_sequence:
            return
        self._last_preview_sequence = sequence
        # The image is converted to a QPixmap immediately, which copies the
        # pixels; avoid a redundant full-frame QImage copy first.
        qimage = _numpy_to_qimage(image, max_width=max_width, copy=False)
        if qimage is None:
            self.preview_widget.clear_frame()
            return
        self.preview_widget.set_frame(
            qimage,
            scene,
            overlay_baked=overlay_baked,
        )


__all__ = ["HomePage"]
