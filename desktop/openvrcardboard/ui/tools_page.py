"""Tools page: calibration wizards, printable boards and integration links."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .components import SectionCard


class ToolsPage(QWidget):
    """One place for calibration, printing and system integration helpers."""

    calibrate_camera_requested = Signal()
    calibrate_phone_requested = Signal()
    generate_markers_requested = Signal()
    generate_calibration_board_requested = Signal()
    pairing_guide_requested = Signal()
    forget_phones_requested = Signal()
    integration_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._busy = False
        self._paired = 0
        self._build_ui()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        columns = QHBoxLayout()
        columns.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(16)

        camera_card = SectionCard(
            "Camera calibration",
            "Remove lens distortion and measure the focal length of the "
            "webcam for accurate marker depth.",
        )
        camera_card.add_widget(
            self._description(
                "Print a chessboard, capture views from different angles and "
                "solve the pinhole intrinsics with OpenCV. Aim for an RMS "
                "reprojection error below 1 px."
            )
        )
        self.calibrate_camera_button = QPushButton("Calibrate camera…")
        self.calibrate_camera_button.setProperty("variant", "primary")
        self.calibrate_camera_button.clicked.connect(
            self.calibrate_camera_requested.emit
        )
        camera_card.add_widget(self._action_row(self.calibrate_camera_button))
        left.addWidget(camera_card)

        phone_card = SectionCard(
            "Phone camera calibration",
            "Calibrate each lens of the connected phone camera in Camera mode.",
        )
        self.phone_calibration_detail = self._description(
            "The desktop keeps a separate profile for every reported phone "
            "camera ID, so rear and front lenses stay accurate."
        )
        phone_card.add_widget(self.phone_calibration_detail)
        self.calibrate_phone_button = QPushButton("Calibrate phone camera…")
        self.calibrate_phone_button.clicked.connect(
            self.calibrate_phone_requested.emit
        )
        phone_card.add_widget(self._action_row(self.calibrate_phone_button))
        left.addWidget(phone_card)

        pairing_card = SectionCard(
            "Phones & pairing",
            "Connect the Android companion app and manage remembered phones.",
        )
        self.paired_detail = self._description(
            "No phones are paired with this desktop yet."
        )
        pairing_card.add_widget(self.paired_detail)
        self.guide_button = QPushButton("Pairing guide…")
        self.guide_button.setProperty("variant", "ghost")
        self.guide_button.clicked.connect(self.pairing_guide_requested.emit)
        self.forget_button = QPushButton("Forget paired phones")
        self.forget_button.setProperty("variant", "danger")
        self.forget_button.setEnabled(False)
        self.forget_button.clicked.connect(self.forget_phones_requested.emit)
        pairing_card.add_widget(
            self._action_row(self.guide_button, self.forget_button)
        )
        left.addWidget(pairing_card)
        left.addStretch(1)
        columns.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(16)

        markers_card = SectionCard(
            "Printable marker boards",
            "Print the boards the tracker expects for the headset and both "
            "controllers.",
        )
        markers_card.add_widget(
            self._description(
                "Writes print-ready marker sheets at 100% scale. Measure the "
                "100 mm ruler on the sheet before cutting the boards out."
            )
        )
        self.markers_button = QPushButton("Generate marker boards…")
        self.markers_button.clicked.connect(self.generate_markers_requested.emit)
        markers_card.add_widget(self._action_row(self.markers_button))
        right.addWidget(markers_card)

        board_card = SectionCard(
            "Printable calibration board",
            "A chessboard matching the dimensions used by the calibration "
            "wizard.",
        )
        self.board_detail = self._description(
            "Uses the inner-corner and square size values from Camera settings."
        )
        board_card.add_widget(self.board_detail)
        self.board_button = QPushButton("Generate calibration board…")
        self.board_button.clicked.connect(
            self.generate_calibration_board_requested.emit
        )
        board_card.add_widget(self._action_row(self.board_button))
        right.addWidget(board_card)

        integration_card = SectionCard(
            "SteamVR & OpenXR integration",
            "Connect this app to SteamVR and register the bundled OpenXR "
            "runtime.",
        )
        integration_card.add_widget(
            self._description(
                "Installing writes the SteamVR driver folder and user-level "
                "OpenXR configuration, backs up replaced files and can be "
                "removed completely."
            )
        )
        self.integration_button = QPushButton("Open integration manager…")
        self.integration_button.clicked.connect(self.integration_requested.emit)
        integration_card.add_widget(self._action_row(self.integration_button))
        right.addWidget(integration_card)
        right.addStretch(1)
        columns.addLayout(right, 1)

        layout.addLayout(columns)
        layout.addStretch(1)

    def _description(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("mutedLabel")
        label.setWordWrap(True)
        return label

    def _action_row(self, *widgets: QWidget) -> QWidget:
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 6, 0, 0)
        row.setSpacing(8)
        for widget in widgets:
            row.addWidget(widget)
        row.addStretch(1)
        return container

    # ------------------------------------------------------------------
    # Live state
    # ------------------------------------------------------------------
    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        for button in (
            self.calibrate_camera_button,
            self.calibrate_phone_button,
            self.guide_button,
            self.markers_button,
            self.board_button,
            self.integration_button,
        ):
            button.setEnabled(not self._busy)
        self.forget_button.setEnabled(not self._busy and self._paired > 0)

    def update_status(self, status, tracking: dict, runtime) -> None:
        paired = 0
        store = getattr(runtime, "pairing_store", None)
        if store is not None:
            try:
                paired = int(store.count())
            except Exception:
                paired = 0
        self._paired = paired
        if paired:
            self.paired_detail.setText(
                f"{paired} phone(s) are paired with this desktop and reconnect "
                "automatically."
            )
        else:
            self.paired_detail.setText(
                "No phones are paired with this desktop yet."
            )
        self.forget_button.setText(
            f"Forget paired phones ({paired})" if paired else "Forget paired phones"
        )
        self.forget_button.setEnabled(paired > 0 and not self._busy)

        camera = getattr(getattr(runtime, "config", None), "camera", None)
        if camera is not None:
            cols = int(getattr(camera, "calibration_board_cols", 9))
            rows = int(getattr(camera, "calibration_board_rows", 6))
            square = float(getattr(camera, "calibration_square_mm", 25.0))
            self.board_detail.setText(
                f"Current settings: {cols} × {rows} inner corners · "
                f"{square:g} mm squares."
            )

        phone_camera = tracking.get("phone_camera") or {}
        if phone_camera.get("connected"):
            name = str(
                phone_camera.get("camera_name")
                or phone_camera.get("camera_key")
                or "Phone camera"
            )
            self.phone_calibration_detail.setText(
                f"Connected: {name}. Capture a chessboard from several angles "
                "to create or refresh this lens profile."
            )
        elif phone_camera.get("running"):
            self.phone_calibration_detail.setText(
                "Waiting for the phone in Camera mode. The desktop keeps a "
                "separate profile for every reported phone camera ID."
            )
        else:
            self.phone_calibration_detail.setText(
                "The phone camera listener is stopped. Enable phone camera "
                "mode in Settings and restart the app."
            )


__all__ = ["ToolsPage"]
