"""Setup page: live camera preview and the next action to take."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..setup_guide import SETUP_STATE_BAD, SETUP_STATE_WARN, SetupReport
from .components import (
    ChecklistRow,
    PreviewWidget,
    SectionCard,
    StatusPill,
)


def _numpy_to_qimage(
    array: np.ndarray, max_width: Optional[int] = None
) -> Optional[QImage]:
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[2] == 3:
        height, width = array.shape[:2]
        contiguous = array if array.flags.c_contiguous else np.ascontiguousarray(array)
        bgr_format = getattr(QImage.Format, "Format_BGR888", None)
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
        if max_width and width > max_width:
            return image.scaledToWidth(
                max(1, int(max_width)), Qt.TransformationMode.SmoothTransformation
            )
        return image.copy()
    if array.ndim == 2:
        contiguous = np.ascontiguousarray(array)
        height, width = contiguous.shape[:2]
        image = QImage(
            contiguous.data,
            width,
            height,
            contiguous.strides[0],
            QImage.Format.Format_Grayscale8,
        )
        if max_width and width > max_width:
            return image.scaledToWidth(
                max(1, int(max_width)), Qt.TransformationMode.SmoothTransformation
            )
        return image.copy()
    return None


class HomePage(QWidget):
    """First screen: camera preview, guided setup and status summaries."""

    setup_action = Signal(str)
    recenter_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._last_preview_sequence = -1
        self._busy = False
        self._next_action = ""
        self._setup_order: list[str] = []
        self._setup_states: dict[str, str] = {}
        self.setup_rows: dict[str, ChecklistRow] = {}
        self.hub_buttons: dict[str, QPushButton] = {}
        self._build_ui()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)

        upper = QHBoxLayout()
        upper.setSpacing(16)

        # -- Camera preview ------------------------------------------------
        preview_card = SectionCard("Camera", "Live annotated preview")
        preview_card.setMinimumWidth(380)
        self.preview_widget = PreviewWidget()
        preview_card.add_widget(self.preview_widget, 1)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)
        self.recenter_button = QPushButton("Recenter view")
        self.recenter_button.setToolTip("Re-zero the phone headset orientation")
        self.recenter_button.clicked.connect(self.recenter_requested.emit)
        controls.addWidget(self.recenter_button)
        controls.addStretch(1)
        preview_card.add_layout(controls)
        upper.addWidget(preview_card, 3)

        # -- Setup ---------------------------------------------------------
        setup_card = SectionCard(
            "Setup",
            "Your next step, plus anything else that needs attention",
        )
        setup_card.setMinimumWidth(300)
        self.setup_summary = StatusPill("Checking setup…", "muted")
        setup_card.header_extra.addWidget(self.setup_summary)
        self.setup_progress = QProgressBar()
        self.setup_progress.setRange(0, 1)
        self.setup_progress.setValue(0)
        self.setup_progress.setTextVisible(False)
        setup_card.add_widget(self.setup_progress)

        self.next_step_frame = QFrame()
        self.next_step_frame.setObjectName("nextStep")
        next_layout = QVBoxLayout(self.next_step_frame)
        next_layout.setContentsMargins(14, 12, 14, 12)
        next_layout.setSpacing(6)
        self.setup_next_title = QLabel("NEXT STEP")
        self.setup_next_title.setObjectName("eyebrowLabel")
        next_layout.addWidget(self.setup_next_title)
        next_row = QHBoxLayout()
        next_row.setContentsMargins(0, 0, 0, 0)
        next_row.setSpacing(10)
        self.setup_next = QLabel("Checking what your setup needs…")
        self.setup_next.setWordWrap(True)
        next_row.addWidget(self.setup_next, 1)
        self.setup_fix_button = QPushButton("Fix next step")
        self.setup_fix_button.setProperty("variant", "primary")
        self.setup_fix_button.clicked.connect(self._run_next_action)
        self.setup_fix_button.setEnabled(False)
        next_row.addWidget(self.setup_fix_button, 0, Qt.AlignmentFlag.AlignTop)
        next_layout.addLayout(next_row)
        setup_card.add_widget(self.next_step_frame)

        self.setup_all_button = QPushButton("Show all checks")
        self.setup_all_button.setProperty("variant", "ghost")
        self.setup_all_button.setProperty("compact", "true")
        self.setup_all_button.setCheckable(True)
        self.setup_all_button.toggled.connect(self._apply_setup_filter)
        self.setup_all_button.setVisible(False)
        setup_card.add_widget(self.setup_all_button)

        self.setup_scroll = QScrollArea()
        self.setup_scroll.setWidgetResizable(True)
        self.setup_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.setup_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        rows_container = QWidget()
        self._setup_rows_layout = QVBoxLayout(rows_container)
        self._setup_rows_layout.setContentsMargins(0, 0, 4, 0)
        self._setup_rows_layout.setSpacing(2)
        self._setup_rows_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setup_scroll.setWidget(rows_container)
        self.setup_scroll.setVisible(False)
        setup_card.add_widget(self.setup_scroll, 1)
        upper.addWidget(setup_card, 2)
        layout.addLayout(upper, 1)

        # -- Setup & integration hub --------------------------------------
        hub_card = SectionCard(
            "Setup & integration",
            "Single home for calibration, printing, settings and VR integration.",
        )
        hub_row = QHBoxLayout()
        hub_row.setContentsMargins(0, 0, 0, 0)
        hub_row.setSpacing(24)
        hub_row.addLayout(
            self._build_hub_column(
                "Calibration & printing",
                "Print at 100% scale. Calibration adapts to the active camera.",
                (
                    (
                        "Calibrate camera…",
                        "calibrate_camera",
                        "Open the webcam chessboard calibration wizard.",
                    ),
                    (
                        "Calibrate phone camera…",
                        "calibrate_phone_camera",
                        "Calibrate the connected phone lens in Camera mode.",
                    ),
                    (
                        "Print marker boards…",
                        "generate_markers",
                        "Generate the printable HMD and controller marker sheets.",
                    ),
                    (
                        "Print calibration board…",
                        "generate_calibration_board",
                        "Generate the chessboard matching Camera settings.",
                    ),
                ),
            ),
            1,
        )
        hub_row.addLayout(
            self._build_hub_column(
                "Settings & system integration",
                "Change a related option or manage the SteamVR/OpenXR link.",
                (
                    (
                        "Camera settings…",
                        "settings_camera",
                        "Capture device, calibration parameters and exposure.",
                    ),
                    (
                        "Board settings…",
                        "settings_boards",
                        "Printed board sizes and marker geometry.",
                    ),
                    (
                        "Tracking settings…",
                        "settings_tracking",
                        "Tracking sources, smoothing, hands and body.",
                    ),
                    (
                        "Phone settings…",
                        "settings_phone",
                        "Phone video, camera mode and connection ports.",
                    ),
                    (
                        "Driver settings…",
                        "settings_driver",
                        "SteamVR driver profile and transport.",
                    ),
                    (
                        "OpenXR settings…",
                        "settings_openxr",
                        "Bundled Monado runtime and stereo view.",
                    ),
                    (
                        "SteamVR & OpenXR integration…",
                        "open_integration",
                        "Install, repair or fully uninstall the driver and runtime.",
                    ),
                ),
            ),
            1,
        )
        hub_card.add_layout(hub_row)
        layout.addWidget(hub_card)

    def _build_hub_column(self, title: str, description: str, entries) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        heading = QLabel(title)
        heading.setObjectName("settingTitle")
        column.addWidget(heading)
        hint = QLabel(description)
        hint.setObjectName("settingDescription")
        hint.setWordWrap(True)
        column.addWidget(hint)
        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        for index, (label, action, tooltip) in enumerate(entries):
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda _checked=False, a=action: self.setup_action.emit(a)
            )
            self.hub_buttons[action] = button
            if action == "open_integration" and len(entries) % 2:
                grid.addWidget(button, index // 2, 0, 1, 2)
            else:
                grid.addWidget(button, index // 2, index % 2)
        column.addLayout(grid)
        return column

    # ------------------------------------------------------------------
    # Setup checklist
    # ------------------------------------------------------------------
    def set_setup_report(self, report: SetupReport) -> None:
        needs_action = report.action_count > 0
        self.setup_summary.set_status(
            report.summary, "warn" if needs_action else "ok"
        )
        self.setup_progress.setRange(0, max(1, report.total_count))
        self.setup_progress.setValue(report.ok_count)

        next_item = report.next_item
        if next_item is not None:
            self.setup_next_title.setText(f"NEXT STEP · {next_item.title.upper()}")
            self.setup_next.setText(next_item.guidance or next_item.summary)
            self.setup_fix_button.setText(next_item.action_label or "Fix next step")
            self.setup_fix_button.setVisible(bool(next_item.action))
            self.setup_fix_button.setEnabled(bool(next_item.action) and not self._busy)
            self._next_action = next_item.action or ""
        else:
            self.setup_next_title.setText("ALL SET")
            self.setup_next.setText(
                "Every check passed. Start tracking, then launch SteamVR or an "
                "OpenXR application."
            )
            self.setup_fix_button.setVisible(False)
            self.setup_fix_button.setEnabled(False)
            self._next_action = ""

        new_order = [item.id for item in report.items]
        if new_order != self._setup_order:
            for row in self.setup_rows.values():
                row.setVisible(False)
                self._setup_rows_layout.removeWidget(row)
            for item_id in new_order:
                row = self._ensure_row(item_id)
                self._setup_rows_layout.addWidget(row)
            self._setup_order = new_order
        self._setup_states = {item.id: item.state for item in report.items}
        for item in report.items:
            row = self._ensure_row(item.id)
            row.update_item(item)
            row.set_enabled(not self._busy)
        self.setup_all_button.setVisible(bool(report.items))
        self._apply_setup_filter()
        if next_item is not None:
            self.setup_fix_button.setEnabled(bool(next_item.action) and not self._busy)

    def _apply_setup_filter(self, *_args) -> None:
        show_all = self.setup_all_button.isChecked()
        visible = 0
        for item_id, row in self.setup_rows.items():
            state = self._setup_states.get(item_id, SETUP_STATE_WARN)
            keep = show_all or state in (SETUP_STATE_BAD, SETUP_STATE_WARN)
            row.setVisible(keep)
            if keep:
                visible += 1
        total = len(self._setup_states)
        self.setup_all_button.setText(
            "Show only issues" if show_all else f"Show all checks ({total})"
        )
        self.setup_all_button.setVisible(total > 0 and (show_all or visible < total))
        self.setup_scroll.setVisible(visible > 0)

    def show_setup_error(self, exc: Exception) -> None:
        self.setup_summary.set_status("Setup check failed", "bad")
        self.setup_next_title.setText("SETUP CHECK FAILED")
        self.setup_next.setText(f"{type(exc).__name__}: {exc}")
        self.setup_fix_button.setVisible(False)
        self.setup_fix_button.setEnabled(False)
        self.setup_all_button.setVisible(False)
        self.setup_scroll.setVisible(False)
        self._next_action = ""

    def _ensure_row(self, item_id: str) -> ChecklistRow:
        row = self.setup_rows.get(item_id)
        if row is None:
            row = ChecklistRow(item_id)
            row.action_clicked.connect(self.setup_action.emit)
            self.setup_rows[item_id] = row
        return row

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.setup_fix_button.setEnabled(bool(self._next_action) and not self._busy)
        for row in self.setup_rows.values():
            row.set_enabled(not self._busy)
        self.recenter_button.setEnabled(not self._busy)
        self.setup_all_button.setEnabled(not self._busy)
        for button in self.hub_buttons.values():
            button.setEnabled(not self._busy)

    def _run_next_action(self) -> None:
        if self._next_action and not self._busy:
            self.setup_action.emit(self._next_action)

    # ------------------------------------------------------------------
    # Live status
    # ------------------------------------------------------------------
    def update_status(self, status, tracking: dict, runtime=None) -> None:
        info = tracking.get("camera") or {}
        running = bool(tracking.get("running", False))
        if not running:
            self.preview_widget.clear_frame()
            self.preview_widget.set_placeholder(
                "Tracking paused",
                "Press Start tracking in the top bar to open the camera and "
                "start tracking.",
            )
            self.preview_widget.set_badge("PAUSED", "muted")
            self.preview_widget.set_info("")
        elif info.get("error"):
            self.preview_widget.clear_frame()
            self.preview_widget.set_placeholder("Camera unavailable", str(info["error"]))
            self.preview_widget.set_badge("ERROR", "bad")
            self.preview_widget.set_info("")
        elif not info.get("opened"):
            self.preview_widget.clear_frame()
            self.preview_widget.set_placeholder(
                "Opening camera", "Connecting to the capture device…"
            )
            self.preview_widget.set_badge("STARTING", "warn")
            self.preview_widget.set_info("")
        else:
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            fps = float(info.get("fps") or 0.0)
            self.preview_widget.set_badge("LIVE", "ok")
            self.preview_widget.set_info(
                f"{width}×{height} · {fps:.0f} fps" if width and height else f"{fps:.0f} fps"
            )
            if not self.preview_widget.has_frame():
                self.preview_widget.set_placeholder(
                    "Waiting for first frame",
                    "The live preview appears here as soon as the camera delivers a frame.",
                )

        self.recenter_button.setEnabled(not self._busy)

    def update_preview(
        self,
        image,
        sequence: int,
        *,
        max_width: Optional[int] = None,
    ) -> None:
        if image is None:
            if sequence != self._last_preview_sequence:
                self._last_preview_sequence = sequence
                self.preview_widget.clear_frame()
            return
        if sequence == self._last_preview_sequence:
            return
        self._last_preview_sequence = sequence
        qimage = _numpy_to_qimage(image, max_width=max_width)
        if qimage is None:
            return
        self.preview_widget.set_frame(qimage)


__all__ = ["HomePage"]
