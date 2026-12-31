"""Phone page: connection, stereo video and phone-camera controls."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import formatting
from .components import (
    CachedButton,
    CachedLabel,
    SectionCard,
    StatusPill,
    set_enabled_if_changed,
    set_text_if_changed,
)

_set_text = set_text_if_changed
_set_enabled = set_enabled_if_changed


def _sync_pill_accessibility(pill: StatusPill, prefix: str, detail: str) -> None:
    name = f"{prefix}: {pill.text()}"
    if pill.accessibleName() != name:
        pill.setAccessibleName(name)
    if pill.accessibleDescription() != detail:
        pill.setAccessibleDescription(detail)


class PhonePage(QWidget):
    """The Android companion app, kept to a few clear actions."""

    video_toggle_requested = Signal()
    recenter_requested = Signal()
    pairing_guide_requested = Signal()
    forget_phones_requested = Signal()
    settings_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._busy = False
        self._paired = -1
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
        self.link_detail = CachedLabel("Waiting for the Android app to connect.")
        self.link_detail.setObjectName("mutedLabel")
        self.link_detail.setWordWrap(True)
        connect.add_widget(self.link_detail)
        self.video_status_label = CachedLabel("Phone video is stopped.")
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
        self.video_button = CachedButton("Start phone video")
        self.video_button.setProperty("variant", "primary")
        self.video_button.setAccessibleName("Start or stop phone video")
        self.video_button.setAccessibleDescription(
            "Start or stop streaming phone video over the local network"
        )
        self.video_button.clicked.connect(self.video_toggle_requested.emit)
        self.recenter_button = CachedButton("Recenter view")
        self.recenter_button.setToolTip(
            "Re-zero the phone headset orientation (Ctrl+R)"
        )
        self.recenter_button.setAccessibleName("Recenter view")
        self.recenter_button.setAccessibleDescription(
            "Re-zero the phone headset orientation (Ctrl+R)"
        )
        self.recenter_button.clicked.connect(self.recenter_requested.emit)
        self.guide_button = CachedButton("Pairing guide…")
        self.guide_button.setProperty("variant", "ghost")
        self.guide_button.setAccessibleName("Open pairing guide")
        self.guide_button.setAccessibleDescription(
            "Open the phone pairing instructions"
        )
        self.guide_button.clicked.connect(self.pairing_guide_requested.emit)
        self.settings_button = CachedButton("Phone settings…")
        self.settings_button.setProperty("variant", "ghost")
        self.settings_button.setAccessibleName("Open phone settings")
        self.settings_button.setAccessibleDescription("Open phone settings")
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
        self.camera_detail = CachedLabel(
            "Choose Camera mode on the phone and tap Start. Each lens keeps "
            "its own chessboard calibration."
        )
        self.camera_detail.setObjectName("mutedLabel")
        self.camera_detail.setWordWrap(True)
        camera_card.add_widget(self.camera_detail)
        layout.addWidget(camera_card)

        paired_card = SectionCard(
            "Remembered phones",
            "Paired phones skip the confirmation code next time.",
        )
        self.paired_detail = CachedLabel("No phones are paired with this desktop yet.")
        self.paired_detail.setObjectName("mutedLabel")
        self.paired_detail.setWordWrap(True)
        paired_card.add_widget(self.paired_detail)
        paired_actions = QHBoxLayout()
        paired_actions.setContentsMargins(0, 4, 0, 0)
        self.forget_button = CachedButton("Forget paired phones")
        self.forget_button.setProperty("variant", "danger")
        self.forget_button.setAccessibleName("Forget paired phones")
        self.forget_button.setAccessibleDescription(
            "Remove all phones remembered for automatic pairing"
        )
        self.forget_button.clicked.connect(self.forget_phones_requested.emit)
        self.forget_button.setEnabled(False)
        paired_actions.addWidget(self.forget_button)
        paired_actions.addStretch(1)
        paired_card.add_layout(paired_actions)
        layout.addWidget(paired_card)
        layout.addStretch(1)
        _sync_pill_accessibility(
            self.link_pill, "Phone connection", self.link_detail.text()
        )
        _sync_pill_accessibility(
            self.camera_pill, "Phone camera", self.camera_detail.text()
        )

    # ------------------------------------------------------------------
    # Live updates
    # ------------------------------------------------------------------
    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        enabled = not self._busy
        _set_enabled(self.settings_button, enabled)
        _set_enabled(self.guide_button, enabled)
        _set_enabled(self.video_button, enabled)
        _set_enabled(self.recenter_button, enabled)
        _set_enabled(self.forget_button, enabled and self._paired > 0)

    def update_status(self, status, tracking: dict, runtime) -> None:
        finite_float = formatting.finite_float
        finite_int = formatting.finite_int
        format_float_0 = formatting.format_float_0
        format_float_1 = formatting.format_float_1
        # -- Phone link ------------------------------------------------------
        if formatting.phone_is_connected(status):
            address = str(status.phone_address)
            rate = finite_float(status.phone_rate_hz)
            accurate = bool(getattr(status, "phone_accurate", True))
            accuracy = "accurate" if accurate else "low accuracy"
            self.link_pill.set_status(
                "Connected", "ok" if rate > 5.0 and accurate else "warn"
            )
            _set_text(
                self.link_detail,
                f"{address} · {format_float_0(rate)} Hz · {accuracy}",
            )
        else:
            self.link_pill.set_status("Not connected", "muted")
            _set_text(self.link_detail, "Waiting for the Android app to connect.")
        _sync_pill_accessibility(
            self.link_pill, "Phone connection", self.link_detail.text()
        )

        # -- Video -----------------------------------------------------------
        video = getattr(runtime, "video", None)
        video_running = bool(video is not None and getattr(video, "running", False))
        video_error = str(getattr(status, "video_last_error", "") or "")
        clients = finite_int(getattr(status, "video_clients", 0))
        fps = finite_float(getattr(status, "video_fps", 0.0))
        if video_error:
            _set_text(self.video_status_label, video_error)
        elif video_running and clients:
            _set_text(
                self.video_status_label,
                f"Streaming to {clients} phone(s) at {format_float_1(fps)} fps.",
            )
        elif video_running:
            _set_text(
                self.video_status_label,
                "Phone video is ready. Choose Headset mode on the phone and tap Start.",
            )
        else:
            _set_text(
                self.video_status_label,
                "Phone video is stopped. Start it before using Headset mode.",
            )
        video_accessible = f"Phone video status: {self.video_status_label.text()}"
        if self.video_status_label.accessibleName() != video_accessible:
            self.video_status_label.setAccessibleName(video_accessible)
        video_label = "Stop phone video" if video_running else "Start phone video"
        _set_text(self.video_button, video_label)
        busy = self._busy
        _set_enabled(self.video_button, not busy)
        _set_enabled(self.recenter_button, not busy)

        # -- Phone camera ----------------------------------------------------
        receiver_info = tracking.get("phone_camera") or {}
        camera_cfg = getattr(runtime.config, "phone", None)
        camera_enabled = bool(getattr(camera_cfg, "camera_enabled", True))
        if not camera_enabled:
            self.camera_pill.set_status("Disabled", "muted")
            _set_text(
                self.camera_detail,
                "Enable phone camera mode in Settings to use the phone as the "
                "desktop tracking camera.",
            )
        elif not receiver_info.get("enabled", True):
            self.camera_pill.set_status("Disabled", "muted")
            _set_text(
                self.camera_detail,
                "The phone camera listener is turned off. Enable phone camera "
                "mode in Settings to use the phone as the desktop tracking camera.",
            )
        elif not receiver_info.get("running", False):
            self.camera_pill.set_status("Offline", "warn")
            _set_text(
                self.camera_detail,
                "The phone camera listener is not running. Check the configured "
                "port or restart the desktop app.",
            )
        elif receiver_info.get("connected", False):
            name = str(receiver_info.get("camera_name") or "Phone camera")
            width = finite_int(receiver_info.get("width"))
            height = finite_int(receiver_info.get("height"))
            cam_fps = finite_float(receiver_info.get("fps"))
            camera_key = str(receiver_info.get("camera_key") or "").strip()
            calibrated = False
            if camera_key:
                store = getattr(runtime, "phone_calibrations", None)
                getter = getattr(store, "get", None)
                if callable(getter):
                    try:
                        calibrated = (
                            getter(camera_key, width or 1, height or 1) is not None
                        )
                    except Exception:
                        calibrated = False
            detail_bits = []
            if width and height:
                detail_bits.append(f"{width}×{height}")
            if cam_fps:
                detail_bits.append(f"{format_float_0(cam_fps)} fps")
            detail_bits.append("calibrated" if calibrated else "default calibration")
            self.camera_pill.set_status(
                "Calibrated" if calibrated else "Connected",
                "ok",
            )
            _set_text(
                self.camera_detail,
                f"{name} is connected and streaming ({' · '.join(detail_bits)}). "
                + (
                    "Its saved lens calibration is in use."
                    if calibrated
                    else "Default pinhole intrinsics from its field of view are "
                    "in use; run the chessboard calibration from Settings → "
                    "Phone later for the best depth accuracy."
                )
                + (
                    " The desktop webcam is released while frames arrive."
                    if width
                    else ""
                ),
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
            _set_text(
                self.camera_detail,
                "Choose Camera mode on the phone and tap Start. The desktop "
                "releases its webcam while fresh phone frames arrive and reopens "
                f"it after the phone stops. {calibration_count} saved calibration(s).",
            )
        _sync_pill_accessibility(
            self.camera_pill, "Phone camera", self.camera_detail.text()
        )

        # -- Paired phones ---------------------------------------------------
        paired = 0
        store = getattr(runtime, "pairing_store", None)
        if store is not None:
            try:
                paired = int(store.count())
            except Exception:
                paired = 0
        paired_changed = paired != self._paired
        self._paired = paired
        if paired_changed:
            _set_text(
                self.paired_detail,
                f"{paired} phone(s) are paired with this desktop. Forgetting them "
                "requires a fresh 6-digit confirmation next time."
                if paired
                else "No phones are paired yet. Pairing happens automatically the "
                "first time the Android app connects.",
            )
            forget_label = (
                f"Forget paired phones ({paired})"
                if paired
                else "Forget paired phones"
            )
            _set_text(self.forget_button, forget_label)
            forget_description = (
                f"Remove all paired phones ({paired}) remembered for automatic pairing"
                if paired
                else "Remove all phones remembered for automatic pairing"
            )
            if self.forget_button.accessibleName() != forget_label:
                self.forget_button.setAccessibleName(forget_label)
            if self.forget_button.accessibleDescription() != forget_description:
                self.forget_button.setAccessibleDescription(forget_description)
        _set_enabled(self.forget_button, paired > 0 and not busy)


__all__ = ["PhonePage"]
