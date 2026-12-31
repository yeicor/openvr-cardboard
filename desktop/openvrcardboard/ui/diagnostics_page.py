"""Diagnostics page: live telemetry and the shared activity log."""

from __future__ import annotations

import time
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import formatting, theme
from .components import (
    CachedButton,
    CachedLabel,
    SectionCard,
    StatCard,
    set_enabled_if_changed,
    set_text_if_changed,
)


def _text(value, fallback: str = "—") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


class TelemetryRow(QFrame):
    """One labelled live metric with a semantic status dot."""

    def __init__(self, title: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("settingRow")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 7, 0, 7)
        layout.setSpacing(10)
        self._title = title
        self.dot = QLabel()
        self.dot.setFixedSize(8, 8)
        layout.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignTop)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("settingTitle")
        self.title_label.setFixedWidth(132)
        self.title_label.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        layout.addWidget(self.title_label)
        self.value_label = CachedLabel("—")
        self.value_label.setWordWrap(True)
        self.value_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.value_label, 1)
        self._value_cache: Optional[tuple[str, str]] = None
        self._tone_color = ""
        self.set_value("—", "muted")

    def set_value(self, text: str, tone: str = "muted") -> None:
        color = theme.color(tone)
        key = (text, color)
        if key == self._value_cache:
            return
        self._value_cache = key
        set_text_if_changed(self.value_label, text)
        accessible = f"{self._title}: {text}"
        if self.value_label.accessibleName() != accessible:
            self.value_label.setAccessibleName(accessible)
        if color != self._tone_color:
            self._tone_color = color
            self.dot.setStyleSheet(f"background: {color}; border-radius: 4px;")


class DiagnosticsPage(QWidget):
    """Live camera, tracker, phone, driver and OpenXR counters plus the log."""

    _MAX_APPENDED_LINES = 200

    video_toggle_requested = Signal()
    copy_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._busy = False
        self._last_notes: list[str] = []
        self._appended_log: list[str] = []
        self.rows: dict[str, TelemetryRow] = {}
        self.status_labels: dict[str, QLabel] = {}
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

        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.camera_stat = StatCard("Camera")
        self.driver_stat = StatCard("VR link")
        self.phone_stat = StatCard("Phone")
        self.openxr_stat = StatCard("OpenXR")
        for card in (
            self.camera_stat,
            self.driver_stat,
            self.phone_stat,
            self.openxr_stat,
        ):
            stats.addWidget(card, 1)
        layout.addLayout(stats)

        telemetry_card = SectionCard(
            "Live telemetry",
            "Sampled from the runtime while the app is open. Select any value "
            "to copy it.",
        )
        self.video_button = CachedButton("Start phone video")
        self.video_button.setProperty("compact", "true")
        self.video_button.setAccessibleName("Start or stop phone video")
        self.video_button.setAccessibleDescription(
            "Start or stop streaming phone video over the local network"
        )
        self.video_button.clicked.connect(self.video_toggle_requested.emit)
        telemetry_card.header_extra.addWidget(self.video_button)
        for key, title in (
            ("camera", "Camera"),
            ("markers", "Markers"),
            ("hands", "Hands"),
            ("body", "Body"),
            ("phone", "Phone IMU"),
            ("gamepads", "Gamepads"),
            ("video", "Phone video"),
            ("driver", "SteamVR driver"),
            ("phone_camera", "Phone camera"),
            ("openxr", "OpenXR runtime"),
        ):
            row = TelemetryRow(title)
            self.rows[key] = row
            self.status_labels[key] = row.value_label
            telemetry_card.add_widget(row)
        layout.addWidget(telemetry_card)

        log_card = SectionCard(
            "Activity log",
            "Startup notes, warnings and runtime events.",
        )
        self.copy_button = CachedButton("Copy diagnostics")
        self.copy_button.setProperty("variant", "ghost")
        self.copy_button.setProperty("compact", "true")
        self.copy_button.setAccessibleName("Copy diagnostics")
        self.copy_button.setToolTip(
            "Copy the runtime, tracking and setup snapshot to the clipboard."
        )
        self.copy_button.setAccessibleDescription(
            "Copy the runtime, tracking and setup snapshot to the clipboard."
        )
        self.copy_button.clicked.connect(self.copy_requested.emit)
        log_card.header_extra.addWidget(self.copy_button)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(0)
        self.log_view.setMinimumHeight(220)
        self.log_view.setPlaceholderText(
            "Startup notes and warnings appear here."
        )
        self.log_view.setAccessibleName("Activity log")
        self.notes = self.log_view
        log_card.add_widget(self.log_view, 1)
        layout.addWidget(log_card, 1)
        layout.addStretch(1)

    # ------------------------------------------------------------------
    # Live updates
    # ------------------------------------------------------------------
    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        enabled = not self._busy
        set_enabled_if_changed(self.video_button, enabled)
        set_enabled_if_changed(self.copy_button, enabled)

    def _render_log(self) -> None:
        lines = [*self._last_notes, *self._appended_log]
        self.log_view.setPlainText("\n".join(lines))

    def set_notes(self, notes) -> None:
        current = [str(note) for note in (notes or [])]
        if current == self._last_notes:
            return
        self._last_notes = current
        self._render_log()

    def append_log(self, text: str) -> None:
        if not text:
            return
        lines = str(text).split("\n")
        self._appended_log.extend(lines)
        for line in lines:
            self.log_view.appendPlainText(line)
        overflow = len(self._appended_log) - self._MAX_APPENDED_LINES
        if overflow <= 0:
            return
        del self._appended_log[:overflow]
        document = self.log_view.document()
        start_number = max(0, document.blockCount() - len(self._appended_log) - overflow)
        start_block = document.findBlockByNumber(start_number)
        if not start_block.isValid():
            return
        cursor = QTextCursor(start_block)
        cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock)
        end_block = document.findBlockByNumber(start_number + overflow)
        if end_block.isValid():
            cursor.setPosition(end_block.position(), QTextCursor.MoveMode.KeepAnchor)
        else:
            cursor.movePosition(
                QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor
            )
        cursor.removeSelectedText()

    def _set_status(self, key: str, text: str, tone: str) -> None:
        row = self.rows.get(key)
        if row is not None:
            row.set_value(text, tone)

    def update_status(self, status, tracking: dict, runtime=None) -> None:
        finite_float = formatting.finite_float
        finite_int = formatting.finite_int
        format_float_0 = formatting.format_float_0
        format_float_1 = formatting.format_float_1
        now = time.monotonic()
        camera_summary = formatting.camera_summary(tracking)
        link_summary = formatting.link_summary(status)
        phone_summary = formatting.phone_summary(status, runtime, now=now)
        self.camera_stat.set_value(
            camera_summary.value, camera_summary.detail, camera_summary.tone
        )
        self.driver_stat.set_value(
            link_summary.value, link_summary.detail, link_summary.tone
        )
        self.phone_stat.set_value(
            phone_summary.value, phone_summary.detail, phone_summary.tone
        )
        self._update_openxr(status, tracking)
        set_status = self._set_status
        tracking_get = tracking.get

        camera = tracking_get("camera") or {}
        if camera.get("error"):
            set_status("camera", str(camera["error"]), "bad")
        elif camera.get("opened"):
            source = camera.get("source") or "webcam"
            detail = (
                f"{source} · {format_float_1(camera.get('fps'))} fps · "
                f"{finite_int(camera.get('width'))}×"
                f"{finite_int(camera.get('height'))}"
                f" · {format_float_1(camera.get('frame_ms'))} ms"
            )
            fourcc = camera.get("fourcc") or ""
            if fourcc:
                detail += f" · {fourcc}"
            dropped = finite_int(camera.get("dropped_frames"))
            if dropped:
                detail += f" · dropped {dropped}"
            mode_ok = camera.get("mode_ok", True)
            if not mode_ok:
                requested = (
                    f"{camera.get('requested_width', '?')}×"
                    f"{camera.get('requested_height', '?')}@"
                    f"{camera.get('requested_fps', '?')}"
                )
                detail += f" (requested {requested}; camera chose a lower mode)"
            inference = finite_float(camera.get("inference_ms"))
            if inference:
                detail += f" · inference {format_float_1(inference)} ms"
            processed = finite_float(camera.get("processed_fps"))
            if processed:
                detail += f" · processed {format_float_1(processed)} fps"
            capture_age = finite_float(camera.get("capture_age_ms"))
            if capture_age:
                detail += f" · capture age {format_float_1(capture_age)} ms"
            if camera.get("auto_control"):
                exposure = finite_float(camera.get("exposure"), -1.0)
                gain = finite_float(camera.get("gain"), -1.0)
                detected = finite_int(camera.get("detected_markers"))
                visible = finite_int(camera.get("visible_markers"))
                detail += (
                    f" · auto exp {format_float_1(exposure)} "
                    f"gain {format_float_1(gain)}"
                    f" · markers {detected}/{max(visible, detected)}"
                    f" · brightness "
                    f"{format_float_0(finite_float(camera.get('brightness')) * 100)}%"
                )
            set_status("camera", detail, "warn" if not mode_ok else "ok")
        elif tracking_get("running"):
            set_status("camera", "waiting for camera", "warn")
        else:
            set_status("camera", "tracking stopped", "muted")

        marker_count = finite_int(getattr(status, "marker_count", 0))
        marker_info = tracking_get("marker_status") or {}
        backend = _text(marker_info.get("backend"), "")
        hardware = ""
        if backend == "opencv-cpu":
            hardware = " · OpenCV CPU"
        elif backend:
            hardware = f" · {backend}"
        if marker_info.get("error"):
            set_status("markers", str(marker_info["error"]), "bad")
        elif marker_count:
            boards = list(marker_info.get("boards") or [])
            total_boards = len(boards) if boards else 3
            detail = f"{marker_count}/{total_boards} boards visible{hardware}"
            if marker_info.get("detection_ms"):
                detail += (
                    f" · {format_float_1(marker_info['detection_ms'])} ms"
                )
            states = []
            degraded = False
            for board in boards:
                state = board.get("state", "?")
                states.append(f"{board.get('name', '?')}:{state}")
                if state != "TRACKING":
                    degraded = True
            if states:
                detail += " · " + ", ".join(states)
            set_status("markers", detail, "warn" if degraded else "ok")
        elif not tracking_get("markers"):
            set_status("markers", "disabled", "muted")
        elif not tracking_get("running"):
            set_status("markers", "tracking stopped", "muted")
        else:
            dictionary = marker_info.get("dictionary", "ArUco")
            set_status(
                "markers",
                f"none visible{hardware} · {dictionary}",
                "muted",
            )

        hands_info = tracking_get("hand_status") or {}
        hand_delegate = str(hands_info.get("delegate") or "")
        if status.hands_visible:
            detail = "visible"
            if hand_delegate:
                detail += f" · {hand_delegate.upper()}"
            if hands_info.get("inference_ms"):
                detail += (
                    f" · {format_float_1(hands_info['inference_ms'])} ms"
                )
            set_status("hands", detail, "ok")
        elif not tracking_get("hands"):
            set_status("hands", "disabled", "muted")
        elif hands_info.get("error"):
            set_status("hands", str(hands_info["error"]), "bad")
        else:
            detail = "not visible"
            if hand_delegate:
                detail += f" · {hand_delegate.upper()}"
            set_status("hands", detail, "muted")

        body_info = tracking_get("body_status") or {}
        body_delegate = str(body_info.get("delegate") or "")
        if status.body_visible:
            detail = "visible"
            if body_info.get("model"):
                detail += f" · {body_info['model']}"
            if body_delegate:
                detail += f" · {body_delegate.upper()}"
            if body_info.get("inference_ms"):
                detail += (
                    f" · {format_float_1(body_info['inference_ms'])} ms"
                )
            set_status("body", detail, "ok")
        elif not tracking_get("body"):
            set_status("body", "disabled", "muted")
        elif body_info.get("error"):
            set_status("body", str(body_info["error"]), "bad")
        else:
            detail = "not visible"
            if body_info.get("model"):
                detail += f" · {body_info['model']}"
            if body_delegate:
                detail += f" · {body_delegate.upper()}"
            set_status("body", detail, "muted")

        if formatting.phone_is_connected(status, now=now):
            accurate = bool(getattr(status, "phone_accurate", True))
            accuracy = "accurate" if accurate else "low accuracy"
            rate = finite_float(status.phone_rate_hz)
            set_status(
                "phone",
                f"{status.phone_address} · {format_float_1(rate)} Hz · {accuracy}",
                "ok" if rate > 5 and accurate else "warn",
            )
        elif status.phone_address:
            last_seen = finite_float(getattr(status, "phone_last_seen", 0.0))
            age = (
                f" · last seen "
                f"{format_float_0(max(0.0, now - last_seen))}s ago"
                if last_seen > 0.0
                else ""
            )
            set_status(
                "phone", f"{status.phone_address} · not connected{age}", "warn"
            )
        else:
            set_status("phone", "waiting for phone", "muted")

        gamepad_info = tracking_get("gamepads") or {}
        gamepad_error = str(gamepad_info.get("error") or "")
        gamepads = list(status.gamepads or [])
        if gamepad_error:
            detail = " · ".join(gamepads)
            detail = f"{detail} · {gamepad_error}" if detail else gamepad_error
            set_status("gamepads", detail, "bad")
        else:
            set_status(
                "gamepads",
                " · ".join(gamepads) if gamepads else "none detected",
                "ok" if gamepads else "warn",
            )

        video_running = bool(
            runtime is not None
            and getattr(runtime, "video", None) is not None
            and getattr(runtime.video, "running", False)
        )
        if status.video_last_error:
            set_status("video", str(status.video_last_error), "bad")
        elif status.video_clients:
            set_status(
                "video",
                f"{finite_int(status.video_clients)} client(s) · "
                f"{format_float_1(status.video_fps)} fps · "
                f"{finite_int(status.video_frames)} frames",
                "ok",
            )
        elif video_running:
            set_status("video", "stream running, no phone", "warn")
        else:
            set_status("video", "stopped", "muted")

        link_status = status.driver_status or {}
        driver_info = tracking_get("driver") or {}
        prediction_detail = ""
        prediction_ms = driver_info.get("prediction_ms")
        if prediction_ms is not None:
            prediction_detail = (
                f" · prediction {format_float_1(prediction_ms)} ms"
            )
            strength = driver_info.get("prediction_strength")
            if strength is not None:
                prediction_detail += f" ({finite_int(strength)}%)"
        if status.driver_connected and link_status:
            set_status(
                "driver",
                f"connected · {link_status.get('device_count', '?')} devices · "
                f"{status.driver_packets} state packets{prediction_detail}",
                "ok",
            )
        elif status.driver_connected:
            set_status("driver", f"connected{prediction_detail}", "ok")
        else:
            set_status(
                "driver",
                f"waiting · {status.driver_packets} packets sent{prediction_detail}",
                "warn",
            )

        self._update_phone_camera(tracking_get("phone_camera") or {})
        video_label = "Stop phone video" if video_running else "Start phone video"
        set_text_if_changed(self.video_button, video_label)
        set_enabled_if_changed(self.video_button, not self._busy)
        self.set_notes(getattr(status, "notes", []))

    def _update_openxr(self, status, tracking: dict) -> None:
        finite_int = formatting.finite_int
        set_status = self._set_status
        set_stat = self.openxr_stat.set_value
        info = status.openxr if isinstance(status.openxr, dict) else {}
        if not info:
            info = tracking.get("openxr") or {}
        enabled = bool(info.get("enabled", False))
        service = info.get("service") or {}
        capture = info.get("capture") or {}
        remote = info.get("remote") or {}
        service_running = bool(service.get("running", False))
        remote_connected = bool(remote.get("connected", False))
        capture_connected = bool(capture.get("connected", False))
        service_error = str(service.get("last_error") or "")
        remote_error = str(remote.get("last_error") or "")
        capture_error = str(capture.get("last_error") or "")

        if not enabled:
            set_stat("Disabled", "Enable the bundled runtime in Settings", "muted")
            set_status("openxr", "disabled", "muted")
            return

        if service_running:
            mode = "managed" if service.get("managed") else (
                "external" if service.get("external") else "running"
            )
            pid = finite_int(service.get("pid"))
        else:
            mode = ""
            pid = 0
        if service_error:
            set_stat("Service error", service_error, "bad")
        elif service_running:
            detail = f"service {mode}" + (f" · pid {pid}" if pid else "")
            set_stat(
                "Running",
                detail,
                "ok" if (remote_connected or capture_connected) else "warn",
            )
        else:
            set_stat("Not running", "No OpenXR service detected", "muted")

        parts = []
        if service_running:
            parts.append(f"service {mode}" + (f" pid {pid}" if pid else ""))
        else:
            parts.append("service stopped")
        if remote_connected:
            parts.append(
                f"remote connected · "
                f"{finite_int(remote.get('packets'))} packets"
            )
        elif remote.get("running"):
            parts.append("remote waiting for Monado")
        if capture_connected:
            parts.append(
                f"capture connected · "
                f"{finite_int(capture.get('frames'))} frames"
            )
        elif capture.get("running"):
            parts.append("capture waiting for app")
        errors = [error for error in (service_error, remote_error, capture_error) if error]
        if errors:
            parts.append("errors: " + "; ".join(errors))
            tone = "bad"
        elif service_running and (remote_connected or capture_connected):
            tone = "ok"
        elif service_running:
            tone = "warn"
        else:
            tone = "muted"
        set_status("openxr", " · ".join(parts), tone)

    def _update_phone_camera(self, info: dict) -> None:
        finite_float = formatting.finite_float
        finite_int = formatting.finite_int
        format_float_1 = formatting.format_float_1
        set_status = self._set_status
        if not info:
            set_status("phone_camera", "unavailable", "muted")
            return
        if not info.get("enabled", True):
            set_status("phone_camera", "disabled", "muted")
            return
        if info.get("error"):
            set_status("phone_camera", str(info["error"]), "bad")
            return
        if not info.get("running", False):
            set_status("phone_camera", "listener stopped", "warn")
            return
        if info.get("connected", False):
            name = _text(info.get("camera_name"), "Phone camera")
            width = finite_int(info.get("width"))
            height = finite_int(info.get("height"))
            fps = finite_float(info.get("fps"))
            bits = [name]
            if info.get("address"):
                bits.append(str(info["address"]))
            if width and height:
                bits.append(f"{width}×{height}")
            if fps:
                bits.append(f"{format_float_1(fps)} fps")
            bits.append(f"{finite_int(info.get('frames'))} frames")
            decoder = str(info.get("decoder") or "")
            if decoder:
                bits.append("CUDA" if info.get("cuda") else decoder)
            set_status("phone_camera", " · ".join(bits), "ok")
        else:
            port = info.get("port")
            port_text = f" on port {port}" if port else ""
            set_status(
                "phone_camera",
                f"listening{port_text} · waiting for Camera mode",
                "muted",
            )


__all__ = ["DiagnosticsPage", "TelemetryRow"]
