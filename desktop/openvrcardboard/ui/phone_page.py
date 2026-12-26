"""Phone page: connection, stereo video and phone-camera controls."""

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

from . import formatting
from .components import SectionCard, StatusPill


class PhonePage(QWidget):
    """The Android companion app, kept to a few clear actions."""

    video_toggle_requested = Signal()
    recenter_requested = Signal()
    setup_requested = Signal()
    pairing_guide_requested = Signal()
    forget_phones_requested = Signal()
    settings_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._busy = False
        self._paired = 0
        self._build_ui()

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

        connect = SectionCard(
            "Phone",
            "Open the Android app and choose Headset or Camera. It finds this "
            "desktop automatically over Wi-Fi, Ethernet or USB (adb).",
        )
        self.link_pill = StatusPill("Not connected", "muted")
        connect.header_extra.addWidget(self.link_pill)
        self.link_detail = QLabel("Waiting for the Android app to connect.")
        self.link_detail.setObjectName("mutedLabel")
        self.link_detail.setWordWrap(True)
        connect.add_widget(self.link_detail)
        self.video_status_label = QLabel("Phone video is stopped.")
        self.video_status_label.setObjectName("mutedLabel")
        self.video_status_label.setWordWrap(True)
        connect.add_widget(self.video_status_label)
        help_label = QLabel(
            "On first connection, confirm the same 6-digit code on both screens. "
            "Paired phones reconnect automatically."
        )
        help_label.setObjectName("mutedLabel")
        help_label.setWordWrap(True)
        connect.add_widget(help_label)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 4, 0, 0)
        actions.setSpacing(8)
        self.video_button = QPushButton("Start phone video")
        self.video_button.setProperty("variant", "primary")
        self.video_button.clicked.connect(self.video_toggle_requested.emit)
        self.recenter_button = QPushButton("Recenter view")
        self.recenter_button.clicked.connect(self.recenter_requested.emit)
        self.guide_button = QPushButton("Pairing guide…")
        self.guide_button.setProperty("variant", "ghost")
        self.guide_button.clicked.connect(self.pairing_guide_requested.emit)
        self.settings_button = QPushButton("Phone settings…")
        self.settings_button.setProperty("variant", "ghost")
        self.settings_button.clicked.connect(self.settings_requested.emit)
        actions.addWidget(self.video_button)
        actions.addWidget(self.recenter_button)
        actions.addStretch(1)
        actions.addWidget(self.guide_button)
        actions.addWidget(self.settings_button)
        connect.add_layout(actions)
        layout.addWidget(connect)

        camera_card = SectionCard(
            "Phone as tracking camera",
            "Use the phone camera instead of the webcam while its frames arrive.",
        )
        self.camera_pill = StatusPill("Waiting", "muted")
        camera_card.header_extra.addWidget(self.camera_pill)
        self.camera_detail = QLabel(
            "Choose Camera mode on the phone and tap Start. Each lens keeps "
            "its own chessboard calibration."
        )
        self.camera_detail.setObjectName("mutedLabel")
        self.camera_detail.setWordWrap(True)
        camera_card.add_widget(self.camera_detail)
        camera_actions = QHBoxLayout()
        camera_actions.setContentsMargins(0, 4, 0, 0)
        self.setup_calibration_button = QPushButton("Calibration on Setup…")
        self.setup_calibration_button.setProperty("variant", "ghost")
        self.setup_calibration_button.setToolTip(
            "Phone camera calibration lives in the Setup hub."
        )
        self.setup_calibration_button.clicked.connect(self.setup_requested.emit)
        camera_actions.addWidget(self.setup_calibration_button)
        camera_actions.addStretch(1)
        camera_card.add_layout(camera_actions)
        layout.addWidget(camera_card)

        paired_card = SectionCard(
            "Remembered phones",
            "Paired phones skip the confirmation code next time.",
        )
        self.paired_detail = QLabel("No phones are paired with this desktop yet.")
        self.paired_detail.setObjectName("mutedLabel")
        self.paired_detail.setWordWrap(True)
        paired_card.add_widget(self.paired_detail)
        paired_actions = QHBoxLayout()
        paired_actions.setContentsMargins(0, 4, 0, 0)
        self.forget_button = QPushButton("Forget paired phones")
        self.forget_button.setProperty("variant", "danger")
        self.forget_button.clicked.connect(self.forget_phones_requested.emit)
        self.forget_button.setEnabled(False)
        paired_actions.addWidget(self.forget_button)
        paired_actions.addStretch(1)
        paired_card.add_layout(paired_actions)
        layout.addWidget(paired_card)
        layout.addStretch(1)

    # ------------------------------------------------------------------
    # Live updates
    # ------------------------------------------------------------------
    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.settings_button.setEnabled(not self._busy)
        self.guide_button.setEnabled(not self._busy)
        self.video_button.setEnabled(not self._busy)
        self.recenter_button.setEnabled(not self._busy)
        self.setup_calibration_button.setEnabled(not self._busy)
        self.forget_button.setEnabled(not self._busy and self._paired > 0)

    def update_status(self, status, tracking: dict, runtime) -> None:
        # -- Phone link ------------------------------------------------------
        if formatting.phone_is_connected(status):
            address = str(status.phone_address)
            rate = float(status.phone_rate_hz or 0.0)
            accuracy = "accurate" if status.phone_accurate else "low accuracy"
            self.link_pill.set_status("Connected", "ok" if status.phone_accurate else "warn")
            self.link_detail.setText(f"{address} · {rate:.0f} Hz · {accuracy}")
        else:
            self.link_pill.set_status("Not connected", "muted")
            self.link_detail.setText("Waiting for the Android app to connect.")

        # -- Video -----------------------------------------------------------
        video = getattr(runtime, "video", None)
        video_running = bool(video is not None and getattr(video, "running", False))
        video_error = str(getattr(status, "video_last_error", "") or "")
        clients = int(getattr(status, "video_clients", 0) or 0)
        fps = float(getattr(status, "video_fps", 0.0) or 0.0)
        if video_error:
            self.video_status_label.setText(video_error)
        elif video_running and clients:
            self.video_status_label.setText(
                f"Streaming to {clients} phone(s) at {fps:.1f} fps."
            )
        elif video_running:
            self.video_status_label.setText(
                "Phone video is ready. Choose Headset mode on the phone and tap Start."
            )
        else:
            self.video_status_label.setText(
                "Phone video is stopped. Start it before using Headset mode."
            )
        self.video_button.setText(
            "Stop phone video" if video_running else "Start phone video"
        )
        self.video_button.setEnabled(not self._busy)
        self.recenter_button.setEnabled(not self._busy)

        # -- Phone camera ----------------------------------------------------
        receiver_info = tracking.get("phone_camera") or {}
        camera_cfg = getattr(runtime.config, "phone", None)
        camera_enabled = bool(getattr(camera_cfg, "camera_enabled", True))
        if not camera_enabled:
            self.camera_pill.set_status("Disabled", "muted")
            self.camera_detail.setText(
                "Enable phone camera mode in Settings to use the phone as the "
                "desktop tracking camera."
            )
        elif not receiver_info.get("enabled", True):
            self.camera_pill.set_status("Disabled", "muted")
            self.camera_detail.setText(
                "The phone camera listener is turned off. Enable phone camera "
                "mode in Settings to use the phone as the desktop tracking camera."
            )
        elif not receiver_info.get("running", False):
            self.camera_pill.set_status("Offline", "warn")
            self.camera_detail.setText(
                "The phone camera listener is not running. Check the configured "
                "port or restart the desktop app."
            )
        elif receiver_info.get("connected", False):
            name = str(receiver_info.get("camera_name") or "Phone camera")
            width = int(receiver_info.get("width") or 0)
            height = int(receiver_info.get("height") or 0)
            cam_fps = float(receiver_info.get("fps") or 0.0)
            camera_key = str(receiver_info.get("camera_key") or "").strip()
            calibrated = False
            if camera_key:
                store = getattr(runtime, "phone_calibrations", None)
                getter = getattr(store, "get", None)
                if callable(getter):
                    try:
                        calibrated = getter(camera_key, 1, 1) is not None
                    except Exception:
                        calibrated = False
            detail_bits = []
            if width and height:
                detail_bits.append(f"{width}×{height}")
            if cam_fps:
                detail_bits.append(f"{cam_fps:.0f} fps")
            detail_bits.append("calibrated" if calibrated else "default calibration")
            self.camera_pill.set_status(
                "Calibrated" if calibrated else "Connected",
                "ok",
            )
            self.camera_detail.setText(
                f"{name} is connected and streaming ({' · '.join(detail_bits)}). "
                + (
                    "Its saved lens calibration is in use."
                    if calibrated
                    else "Default pinhole intrinsics from its field of view are "
                    "in use; run the chessboard calibration later for the best depth "
                    "accuracy."
                )
                + (" The desktop webcam is released while frames arrive." if width else "")
            )
        else:
            store = getattr(runtime, "phone_calibrations", None)
            calibration_count = 0
            if store is not None:
                counter = getattr(store, "count", None)
                if callable(counter):
                    try:
                        calibration_count = int(counter())
                    except Exception:
                        calibration_count = 0
            self.camera_pill.set_status("Waiting", "muted")
            self.camera_detail.setText(
                "Choose Camera mode on the phone and tap Start. The desktop "
                "releases its webcam while fresh phone frames arrive and reopens "
                f"it after the phone stops. {calibration_count} saved calibration(s)."
            )
        self.setup_calibration_button.setEnabled(not self._busy)

        # -- Paired phones ---------------------------------------------------
        paired = 0
        store = getattr(runtime, "pairing_store", None)
        if store is not None:
            try:
                paired = int(store.count())
            except Exception:
                paired = 0
        self._paired = paired
        self.paired_detail.setText(
            f"{paired} phone(s) are paired with this desktop. Forgetting them "
            "requires a fresh 6-digit confirmation next time."
            if paired
            else "No phones are paired yet. Pairing happens automatically the "
            "first time the Android app connects."
        )
        self.forget_button.setText(
            f"Forget paired phones ({paired})" if paired else "Forget paired phones"
        )
        self.forget_button.setEnabled(paired > 0 and not self._busy)


__all__ = ["PhonePage"]
