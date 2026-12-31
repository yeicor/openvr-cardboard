"""Main window for the OpenVR Cardboard desktop app."""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config import validate_config
from ..discovery import PairRequest
from ..runtime import Runtime
from ..setup_guide import SetupReport
from . import formatting, theme
from .components import (
    BrandMark,
    CachedButton,
    StatusPill,
    set_enabled_if_changed,
    set_text_if_changed,
)
from .diagnostics_page import DiagnosticsPage
from .home_page import HomePage
from .phone_page import PhonePage, _sync_pill_accessibility
from .settings_dialog import SettingsDialog

LOGGER = logging.getLogger(__name__)

SETTINGS_SECTION_FOR_ACTION = {
    "open_settings": None,
    "settings_camera": "camera",
    "settings_boards": "boards",
    "settings_tracking": "tracking",
    "settings_phone": "phone",
    "settings_gamepad": "gamepad",
    "settings_driver": "driver",
    "settings_openxr": "openxr",
}

HELP_TEXT = """\
Markers: print the marker boards at 100% scale and measure the black squares. \
Put board IDs 0-4 on the headset, 5-9 on the left controller and 10-14 on the \
right controller. Keep the whole board and its white border visible. If \
markers look tilted or distances are wrong, calibrate the camera with the \
printed chessboard.

Hands/body: MediaPipe tracks bare hands and a sparse body skeleton. Enable them \
in Settings and allow a moment for the models to load. Inference runs on a \
downscaled copy of the camera frame, so high-frame-rate capture stays practical.

Phone: install the Android app and keep the desktop app running. The phone \
finds this desktop automatically over Wi‑Fi, Ethernet or USB (adb reverse). \
First-time pairing shows the same 6-digit code on both screens for approval; \
paired phones are remembered. Use manual host/ports on the phone for custom \
networks such as Tailscale. The phone sends IMU and can either display stereo \
video or stream its rear/front camera as the desktop tracking camera.

OpenXR: leave the bundled OpenXR integration enabled to run OpenXR \
applications through Monado on Linux. SteamVR games use the native OpenVR \
driver installed or removed from the integration manager in Settings.

Shortcuts: Ctrl+1 Preview, Ctrl+2 Phone, Ctrl+3 Diagnostics, Ctrl+T start/stop \
tracking, Ctrl+R recenter view, Ctrl+, Settings, Ctrl+S save configuration, \
F1 help, Ctrl+Q quit.
"""


NAV_SHORTCUTS = {
    "preview": "Ctrl+1",
    "phone": "Ctrl+2",
    "diagnostics": "Ctrl+3",
}

TRACKING_SHORTCUT = "Ctrl+T"
RECENTER_SHORTCUT = "Ctrl+R"
SETTINGS_SHORTCUT = "Ctrl+,"
HELP_SHORTCUT = "F1"

# Refresh cadence. The setup checklist is cached for a couple of seconds by
# the runtime; ticking faster than that lets most ticks reuse the cached report
# instead of re-running integration discovery.
STATUS_REFRESH_MS = 250
SETUP_REFRESH_MS = 1000


class PairingDialog(QDialog):
    """Confirmation dialog for a new phone pairing request."""

    def __init__(self, request: PairRequest, parent: Optional[QWidget] = None):
        super().__init__(parent)
        theme.ensure_theme()
        self.accepted_by_user = False
        self.request = request
        self.setWindowTitle("Pair with phone")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(470)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(12)

        heading = QLabel("Phone wants to pair")
        heading.setObjectName("pageTitle")
        layout.addWidget(heading)

        phone_name = str(request.phone_name or "Unknown phone")
        address = str(request.address or "unknown address")
        self.name_label = QLabel(phone_name)
        self.name_label.setObjectName("phoneName")
        layout.addWidget(self.name_label)
        self.address_label = QLabel(address)
        self.address_label.setObjectName("mutedLabel")
        layout.addWidget(self.address_label)

        message = QLabel(
            "Compare this code with the one shown on the phone. Approve only "
            "if both codes match — approving remembers this phone for "
            "automatic reconnects."
        )
        message.setWordWrap(True)
        message.setObjectName("mutedLabel")
        layout.addWidget(message)

        code = str(request.code or "")
        grouped_code = " ".join(
            code[index : index + 3] for index in range(0, len(code), 3)
        )
        self.code_label = QLabel(grouped_code)
        self.code_label.setObjectName("pairCode")
        self.code_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.code_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.code_label.setToolTip("Confirmation code shown on both devices")
        self.code_label.setAccessibleName("Pairing code")
        self.code_label.setAccessibleDescription(
            f"{grouped_code}. Confirmation code shown on both devices"
        )
        layout.addWidget(self.code_label)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 6, 0, 0)
        buttons.setSpacing(8)
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAccessibleName("Cancel pairing")
        self.cancel_button.setAccessibleDescription(
            "Reject this phone pairing request"
        )
        self.cancel_button.clicked.connect(self.reject)
        self.pair_button = QPushButton("Pair")
        self.pair_button.setProperty("variant", "primary")
        self.pair_button.setAccessibleName("Approve and pair phone")
        self.pair_button.setAccessibleDescription(
            "Approve the matching code and remember this phone"
        )
        self.pair_button.clicked.connect(self.accept)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.pair_button)
        layout.addLayout(buttons)
        self.cancel_button.setDefault(True)
        self.pair_button.setAutoDefault(False)

    def accept(self) -> None:  # noqa: D401 - Qt override
        self.accepted_by_user = True
        super().accept()

    def reject(self) -> None:  # noqa: D401 - Qt override
        self.accepted_by_user = False
        super().reject()


class MainWindow(QMainWindow):
    _PAGE_KEYS = ("preview", "phone", "diagnostics")

    # Emitted from a worker thread when a slow runtime action finishes. Qt
    # delivers it on the GUI thread through a queued connection.
    action_finished = Signal(object, object, object)
    # Emitted when the phone requests pairing. The discovery server blocks
    # its worker thread on holder["event"] until the dialog on the GUI thread
    # records the approval decision.
    pairing_requested = Signal(object, object)
    pairing_dismissed = Signal(object)
    # Coalesced wake-up from the pipeline preview publisher. Emitted from a
    # worker thread and delivered on the GUI thread as a queued connection.
    preview_updated = Signal()

    def __init__(self, runtime: Runtime, start_tracking: bool = True):
        super().__init__()
        self.runtime = runtime
        self._start_tracking = bool(start_tracking)
        self._busy = False
        self._closing = False
        self._action_finished_callback: Optional[
            Callable[[list[str], str], None]
        ] = None
        self._pairing_holder: Optional[dict[str, Any]] = None
        self._setup_report: Optional[SetupReport] = None
        self._last_status_snapshot: Any = None
        self._last_tracking_snapshot: Optional[dict] = None
        self._last_preview_sequence = -1
        self._theme_applied = False
        self._preview_notify_lock = threading.Lock()
        self._preview_notify_pending = False
        self._pending_diagnostics_log: list[str] = []
        # Set while the preview page is visible and not minimized. Preview
        # workers check this before queueing a GUI wake-up so hidden pages do
        # not receive 30 needless queued signals per second.
        self._preview_updates_enabled = False

        self._apply_theme_for_config()
        self.setWindowTitle("OpenVR Cardboard")
        self.resize(1240, 820)
        self.setMinimumSize(960, 640)
        self._build_ui()
        self._build_menu()
        self._build_shortcuts()

        self.action_finished.connect(self._on_action_finished)
        self.pairing_requested.connect(self._present_pair_request)
        self.pairing_dismissed.connect(self._dismiss_pair_request)
        self.preview_updated.connect(self._on_preview_published)
        self.runtime.set_pair_request_handler(self._approve_pair_request)
        add_listener = getattr(self.runtime.state, "add_preview_listener", None)
        if callable(add_listener):
            add_listener(self._notify_preview_threadsafe)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_active_page)
        self._timer.start(STATUS_REFRESH_MS)
        self._setup_timer = QTimer(self)
        self._setup_timer.timeout.connect(self._refresh_setup_if_visible)
        self._setup_timer.start(SETUP_REFRESH_MS)
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._configure_preview_timer()
        self._tuning_save_timer = QTimer(self)
        self._tuning_save_timer.setSingleShot(True)
        self._tuning_save_timer.setInterval(400)
        self._tuning_save_timer.timeout.connect(self._persist_tuning_config)
        QTimer.singleShot(0, self._initial_start)
        QTimer.singleShot(0, self._refresh_setup)

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------
    def _apply_theme_for_config(self) -> None:
        dark = bool(getattr(self.runtime.config.ui, "dark_theme", True))
        app = QApplication.instance()
        if isinstance(app, QApplication) and (
            not app.styleSheet() or theme.is_dark() != dark
        ):
            theme.apply_theme(app, dark)
        else:
            theme.ensure_theme(dark)
        self._theme_applied = True

    def _sync_theme_after_apply(self) -> None:
        dark = bool(getattr(self.runtime.config.ui, "dark_theme", True))
        if dark == theme.is_dark():
            return
        app = QApplication.instance()
        if app is not None:
            theme.apply_theme(app, dark)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_top_bar())

        self.pages = QStackedWidget()
        self.pages.setObjectName("pages")
        self.home_page = HomePage()
        self._page_widgets: dict[
            str, HomePage | PhonePage | DiagnosticsPage
        ] = {"preview": self.home_page}
        self.pages.addWidget(self.home_page)
        root.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self._connect_page_signals()

        self.statusBar().showMessage("Ready")
        self.select_page("preview")

    def _ensure_phone_page(self, *, apply_status: bool = True) -> PhonePage:
        page = self._page_widgets.get("phone")
        if isinstance(page, PhonePage):
            return page
        page = PhonePage()
        self._add_lazy_page("phone", page, apply_status=apply_status)
        return page

    def _ensure_diagnostics_page(
        self, *, apply_status: bool = True
    ) -> DiagnosticsPage:
        page = self._page_widgets.get("diagnostics")
        if isinstance(page, DiagnosticsPage):
            return page
        page = DiagnosticsPage()
        self._add_lazy_page("diagnostics", page, apply_status=apply_status)
        return page

    def _add_lazy_page(
        self,
        key: str,
        page: HomePage | PhonePage | DiagnosticsPage,
        *,
        apply_status: bool = True,
    ) -> None:
        self._page_widgets[key] = page
        self.pages.addWidget(page)
        if isinstance(page, PhonePage):
            page.video_toggle_requested.connect(self._toggle_video)
            page.recenter_requested.connect(self._recenter_clicked)
            page.pairing_guide_requested.connect(self._show_phone_pairing_guide)
            page.forget_phones_requested.connect(self._forget_paired_phones)
            page.settings_requested.connect(lambda: self._open_settings("phone"))
        elif isinstance(page, DiagnosticsPage):
            page.video_toggle_requested.connect(self._toggle_video)
            page.copy_requested.connect(self._copy_diagnostics)
            if self._pending_diagnostics_log:
                page.append_log("\n".join(self._pending_diagnostics_log))
                self._pending_diagnostics_log.clear()
        if self._busy:
            page.set_busy(True)
        if apply_status and self._last_status_snapshot is not None:
            page.update_status(
                self._last_status_snapshot,
                self._last_tracking_snapshot or {},
                self.runtime,
            )

    @property
    def phone_page(self) -> PhonePage:
        return self._ensure_phone_page()

    @property
    def diagnostics_page(self) -> DiagnosticsPage:
        return self._ensure_diagnostics_page()

    def _build_top_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("topBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 12, 20, 12)
        layout.setSpacing(10)

        brand = BrandMark()
        layout.addWidget(brand, 0, Qt.AlignmentFlag.AlignVCenter)
        brand_label = QLabel("OpenVR Cardboard")
        brand_label.setObjectName("brandTitle")
        layout.addWidget(brand_label)
        layout.addSpacing(12)

        self.nav_buttons: dict[str, QPushButton] = {}
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        for key, label in (
            ("preview", "Preview"),
            ("phone", "Phone"),
            ("diagnostics", "Diagnostics"),
        ):
            button = QPushButton(label)
            button.setProperty("topTab", "true")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            shortcut = NAV_SHORTCUTS.get(key, "")
            button.setToolTip(
                f"Show the {label.lower()} page ({shortcut})"
                if shortcut
                else f"Show the {label.lower()} page"
            )
            button.setAccessibleName(f"{label} page")
            button.setAccessibleDescription(
                f"Switch to the {label.lower()} page"
            )
            button.clicked.connect(
                lambda _checked=False, page_key=key: self.select_page(page_key)
            )
            self._nav_group.addButton(button)
            self.nav_buttons[key] = button
            layout.addWidget(button)

        layout.addStretch(1)
        self.driver_pill = StatusPill("Checking SteamVR…", "muted")
        self.driver_pill.setToolTip("SteamVR driver link status")
        _sync_pill_accessibility(
            self.driver_pill,
            "SteamVR driver status",
            "Current connection state of the SteamVR driver link",
        )
        self.tracking_pill = StatusPill("Tracking paused", "muted")
        self.tracking_pill.setToolTip("Camera and tracking pipeline status")
        _sync_pill_accessibility(
            self.tracking_pill,
            "Camera tracking status",
            "Current camera and tracking pipeline state",
        )
        layout.addWidget(self.driver_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.tracking_pill, 0, Qt.AlignmentFlag.AlignVCenter)

        self.tracking_button = CachedButton("Start tracking")
        self.tracking_button.setProperty("variant", "primary")
        self.tracking_button.setToolTip(
            f"Start or stop camera tracking ({TRACKING_SHORTCUT})"
        )
        self.tracking_button.setAccessibleName("Toggle camera tracking")
        self.tracking_button.setAccessibleDescription(
            f"Start or stop camera tracking ({TRACKING_SHORTCUT})"
        )
        self.tracking_button.clicked.connect(self._toggle_tracking_clicked)
        layout.addWidget(self.tracking_button)

        self.settings_button = QPushButton("Settings")
        self.settings_button.setToolTip(
            f"Configure cameras, tracking, phone and VR ({SETTINGS_SHORTCUT})"
        )
        self.settings_button.setAccessibleName("Open settings")
        self.settings_button.setAccessibleDescription(
            f"Configure cameras, tracking, phone and VR ({SETTINGS_SHORTCUT})"
        )
        self.settings_button.clicked.connect(lambda: self._open_settings())
        layout.addWidget(self.settings_button)

        self.more_button = QToolButton()
        self.more_button.setText("More")
        self.more_button.setToolTip("Save configuration, About and Quit")
        self.more_button.setAccessibleName("More actions")
        self.more_button.setAccessibleDescription(
            "Open the menu for saving configuration, About and Quit"
        )
        self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        layout.addWidget(self.more_button)
        return bar

    def _connect_page_signals(self) -> None:
        self.home_page.setup_action.connect(self._run_setup_action)
        self.home_page.recenter_requested.connect(self._recenter_clicked)
        self.home_page.prediction_changed.connect(
            self._prediction_tuning_changed
        )
        self.home_page.smoothness_changed.connect(
            self._smoothness_tuning_changed
        )
        self.home_page.tuning_committed.connect(self._flush_tuning_save)
        self.home_page.preview_surface_resized.connect(
            self._preview_surface_resized
        )

    def _build_menu(self) -> None:
        menu = QMenu(self)
        menu.setObjectName("moreMenu")
        save_action = QAction("Save configuration", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._save_config)
        menu.addAction(save_action)

        about_action = QAction("About OpenVR Cardboard", self)
        about_action.setShortcut(HELP_SHORTCUT)
        about_action.triggered.connect(self._about)
        menu.addAction(about_action)
        menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

        for action in (save_action, about_action, quit_action):
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            self.addAction(action)
        self.more_menu = menu
        self.save_action = save_action
        self.about_action = about_action
        self._quit_action = quit_action
        self._menu_actions = [save_action, about_action]
        self.more_button.setMenu(menu)

    def _build_shortcuts(self) -> None:
        """Register window-level keyboard shortcuts for fast navigation."""
        actions: list[QAction] = []
        self.page_shortcut_actions: dict[str, QAction] = {}
        for key, label in (
            ("preview", "Preview"),
            ("phone", "Phone"),
            ("diagnostics", "Diagnostics"),
        ):
            action = QAction(f"Show {label}", self)
            action.setShortcut(NAV_SHORTCUTS[key])
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            action.setToolTip(f"Show the {label.lower()} page")
            action.triggered.connect(
                lambda _checked=False, page_key=key: self.select_page(page_key)
            )
            self.addAction(action)
            self.page_shortcut_actions[key] = action
            actions.append(action)
        settings_action = QAction("Open settings", self)
        settings_action.setShortcut(SETTINGS_SHORTCUT)
        settings_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        settings_action.triggered.connect(lambda: self._open_settings())
        self.addAction(settings_action)
        actions.append(settings_action)
        tracking_action = QAction("Toggle tracking", self)
        tracking_action.setShortcut(TRACKING_SHORTCUT)
        tracking_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        tracking_action.triggered.connect(self._toggle_tracking_clicked)
        self.addAction(tracking_action)
        actions.append(tracking_action)
        recenter_action = QAction("Recenter view", self)
        recenter_action.setShortcut(RECENTER_SHORTCUT)
        recenter_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        recenter_action.setToolTip("Re-zero the phone headset orientation")
        recenter_action.triggered.connect(self._recenter_clicked)
        self.addAction(recenter_action)
        actions.append(recenter_action)
        self.settings_shortcut_action = settings_action
        self.tracking_shortcut_action = tracking_action
        self.recenter_shortcut_action = recenter_action
        self._shortcut_actions = actions

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def select_page(self, key: str) -> bool:
        widget: HomePage | PhonePage | DiagnosticsPage
        if key == "preview":
            widget = self.home_page
        elif key == "phone":
            # select_page refreshes the newly shown page below; avoid paying
            # for a second status pass during materialization.
            widget = self._ensure_phone_page(apply_status=False)
        elif key == "diagnostics":
            widget = self._ensure_diagnostics_page(apply_status=False)
        else:
            return False
        self.pages.setCurrentWidget(widget)
        self._nav_group.setExclusive(False)
        for page_key, button in self.nav_buttons.items():
            button.setChecked(page_key == key)
        self._nav_group.setExclusive(True)
        if hasattr(self, "_preview_timer"):
            if key == "preview":
                self._configure_preview_timer()
                self._refresh_preview()
            else:
                self._sync_preview_timer()
            if not self._closing:
                # Bring the newly visible page up to date immediately; the
                # periodic timer only refreshes whichever page is on screen.
                self._refresh_active_page(refresh_preview=False)
                self._refresh_setup_if_visible()
        return True

    @property
    def current_page(self) -> str:
        current = self.pages.currentWidget()
        for key, widget in self._page_widgets.items():
            if widget is current:
                return key
        return ""

    # ------------------------------------------------------------------
    # Setup status
    # ------------------------------------------------------------------
    def _refresh_setup_if_visible(self) -> None:
        """Refresh the setup checklist only while the Preview page is shown."""
        if self._closing:
            return
        if self.pages.currentWidget() is not self.home_page:
            return
        if not self.isVisible() or self.isMinimized():
            return
        self._refresh_setup()

    def _refresh_setup(self, invalidate: bool = False) -> None:
        if self._closing:
            return
        if invalidate:
            invalidate_fn = getattr(self.runtime, "invalidate_setup", None)
            if callable(invalidate_fn):
                try:
                    invalidate_fn()
                except Exception:
                    pass
        try:
            report = self.runtime.setup_report(
                status=self._last_status_snapshot,
                tracking=self._last_tracking_snapshot,
            )
        except Exception as exc:
            self._show_setup_error(exc)
            return
        self._setup_report = report
        self.home_page.set_setup_report(report)

    def _show_setup_error(self, exc: Exception) -> None:
        self._setup_report = None
        self.home_page.show_setup_error(exc)

    def _run_setup_action(self, action: str) -> None:
        if action in SETTINGS_SECTION_FOR_ACTION:
            self._open_settings(SETTINGS_SECTION_FOR_ACTION[action])
        elif action == "calibrate_camera":
            self._calibrate_camera()
        elif action == "calibrate_phone_camera":
            self._calibrate_phone_camera()
        elif action == "generate_markers":
            self._generate_marker_boards()
        elif action == "generate_calibration_board":
            self._generate_calibration_board()
        elif action == "start_tracking":
            self._start_clicked()
        elif action == "toggle_video":
            self._toggle_video()
        elif action == "start_video":
            self._start_video()
        elif action == "open_integration":
            self._open_integration()
        elif action == "phone_help":
            self._show_phone_pairing_guide()
        elif action == "forget_phones":
            self._forget_paired_phones()
        else:
            LOGGER.info("unknown setup action %r", action)

    def _show_phone_pairing_guide(self) -> None:
        if self._reject_if_busy():
            return
        paired = self.runtime.pairing_store.count()
        paired_text = (
            f"{paired} phone(s) are paired with this desktop."
            if paired
            else "No phones are paired yet."
        )
        QMessageBox.information(
            self,
            "Pair a phone",
            "Connect the Android app in four steps:\n\n"
            "1. Start this desktop app and keep it running. Phones can find it "
            "automatically over the same Wi‑Fi/Ethernet network, or over USB "
            "with USB debugging enabled and adb installed.\n"
            "2. Open the OpenVR Cardboard app on the phone, choose Headset or "
            "Camera, and tap Start.\n"
            "3. On first connection both screens show the same 6-digit code. "
            "Confirm only when the two codes match.\n"
            "4. Paired phones are remembered; later sessions reconnect without "
            "a new code. Use Manual mode on the phone only for custom networks "
            "such as Tailscale.\n\n"
            f"{paired_text} Manage or forget pairings on the Phone page.",
        )

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _initial_start(self) -> None:
        # The driver, phone links and gamepads always come up with the window.
        # ``--no-start`` / ui.start_tracking_on_launch only leave the camera
        # and tracking worker stopped.
        if self._closing:
            return
        if self.runtime.running:
            if self._start_tracking:
                self._run_async(
                    self.runtime.start_tracking,
                    "Tracking started",
                    "Starting tracking…",
                )
            else:
                self._refresh()
        else:
            self._run_async(
                lambda: self.runtime.start(start_tracking=self._start_tracking),
                "Tracking started" if self._start_tracking else "Runtime started",
                "Starting tracking…" if self._start_tracking else "Starting services…",
            )

    def _toggle_tracking_clicked(self) -> None:
        try:
            running = bool(self.runtime.tracking.running)
        except Exception:
            running = False
        if running:
            self._stop_clicked()
        else:
            self._start_clicked()

    def _start_clicked(self) -> None:
        if self.runtime.running:
            self._run_async(
                self.runtime.start_tracking, "Tracking started", "Starting tracking…"
            )
        else:
            self._run_async(
                lambda: self.runtime.start(start_tracking=True),
                "Tracking started",
                "Starting tracking…",
            )

    def _stop_clicked(self) -> None:
        self._run_async(
            self.runtime.stop_tracking, "Tracking stopped", "Stopping tracking…"
        )

    def _run_async(
        self,
        action,
        success: str,
        busy_message: str,
        on_finished: Optional[Callable[[list[str], str], None]] = None,
    ) -> None:
        """Run a slow runtime action without blocking the Qt event loop.

        Opening the camera, initialising MediaPipe (which may download and
        load models) and starting the OpenXR service can take seconds. Running
        them on the GUI thread leaves the window painted but frozen, so they
        go to a worker and report back through ``action_finished``. An optional
        ``on_finished`` callback runs on the GUI thread after the busy state is
        cleared, which keeps modal result dialogs off the worker thread.
        """
        if self._closing:
            return
        if self._busy:
            self.statusBar().showMessage("An operation is already running", 3000)
            return
        self._action_finished_callback = on_finished
        self._set_busy(True)
        self.statusBar().showMessage(busy_message)

        def worker() -> None:
            notes: list[str] = []
            try:
                result = action()
                if isinstance(result, tuple) and len(result) == 3:
                    problems, message, notes = result
                elif isinstance(result, tuple) and len(result) == 2:
                    problems, message = result
                else:
                    problems, message = result or [], success
            except Exception as exc:
                LOGGER.exception("runtime action failed")
                problems, message = [f"{type(exc).__name__}: {exc}"], success
            if self._closing:
                return
            try:
                self.action_finished.emit(list(problems), message, list(notes))
            except RuntimeError:
                # The window was destroyed while the worker was running.
                pass

        threading.Thread(
            target=worker, name="openvrcardboard-ui-action", daemon=True
        ).start()

    def _on_action_finished(self, problems, message, notes) -> None:
        if self._closing:
            return
        callback = self._action_finished_callback
        self._action_finished_callback = None
        problem_list = list(problems or [])
        self._set_busy(False)
        self._sync_theme_after_apply()
        self._refresh_setup(invalidate=True)
        if notes:
            self._append_diagnostics_log("\n".join(str(note) for note in notes))
        self._report(problem_list, str(message))
        self._configure_preview_timer()
        self._refresh()
        if callback is not None:
            try:
                callback(problem_list, str(message))
            except Exception:
                # A UI callback failure must not escape a queued signal slot.
                LOGGER.exception("post-action UI callback failed")

    def _reject_if_busy(self) -> bool:
        if not self._busy:
            return False
        self.statusBar().showMessage("An operation is already running", 3000)
        return True

    def _append_diagnostics_log(self, text: str) -> None:
        if not text:
            return
        page = self._page_widgets.get("diagnostics")
        if isinstance(page, DiagnosticsPage):
            page.append_log(text)
            return
        self._pending_diagnostics_log.extend(str(text).split("\n"))
        overflow = (
            len(self._pending_diagnostics_log)
            - DiagnosticsPage._MAX_APPENDED_LINES
        )
        if overflow > 0:
            del self._pending_diagnostics_log[:overflow]

    def _set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.home_page.set_busy(self._busy)
        for key in ("phone", "diagnostics"):
            page = self._page_widgets.get(key)
            if page is not None:
                page.set_busy(self._busy)
        enabled = not self._busy
        for button in self.nav_buttons.values():
            if button.isEnabled() != enabled:
                button.setEnabled(enabled)
        if self.settings_button.isEnabled() != enabled:
            self.settings_button.setEnabled(enabled)
        if self.more_button.isEnabled() != enabled:
            self.more_button.setEnabled(enabled)
        for action in getattr(self, "_menu_actions", []):
            if action.isEnabled() != enabled:
                action.setEnabled(enabled)
        for action in getattr(self, "_shortcut_actions", []):
            if action.isEnabled() != enabled:
                action.setEnabled(enabled)
        self._set_top_buttons_enabled(enabled)

    def _set_top_buttons_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        set_enabled_if_changed(self.tracking_button, enabled)
        if not enabled:
            return
        try:
            tracking_running = bool(self.runtime.tracking.running)
        except Exception:
            tracking_running = False
        label = "Stop tracking" if tracking_running else "Start tracking"
        set_text_if_changed(self.tracking_button, label)

    def _report(self, problems: list[str], success: str) -> None:
        if problems:
            self.statusBar().showMessage(" · ".join(problems), 8000)
        else:
            self.statusBar().showMessage(success, 3000)

    def _recenter_clicked(self) -> None:
        if self._reject_if_busy():
            return
        self.runtime.recenter()
        self.statusBar().showMessage("Recentered phone view", 2000)

    # ------------------------------------------------------------------
    # Live tracking feel (preview sliders)
    # ------------------------------------------------------------------
    def _prediction_tuning_changed(self, value: int) -> None:
        self._set_motion_tuning(prediction_strength=value)

    def _smoothness_tuning_changed(self, value: int) -> None:
        self._set_motion_tuning(smoothness=value)

    def _set_motion_tuning(
        self,
        *,
        prediction_strength: Optional[int] = None,
        smoothness: Optional[int] = None,
    ) -> None:
        if self._closing:
            return
        try:
            prediction_value, smoothness_value = self.runtime.set_motion_tuning(
                prediction_strength=prediction_strength,
                smoothness=smoothness,
            )
        except Exception:
            LOGGER.exception("could not apply tracking tuning")
            return
        self.home_page.sync_tuning(prediction_value, smoothness_value)
        self._tuning_save_timer.start()

    def _flush_tuning_save(self) -> None:
        if not self._tuning_save_timer.isActive():
            return
        self._tuning_save_timer.stop()
        self._persist_tuning_config()

    def _persist_tuning_config(self, announce: bool = True) -> None:
        try:
            self.runtime.save()
        except Exception as exc:
            LOGGER.warning("could not save tracking tuning: %s", exc)
            if announce:
                self.statusBar().showMessage(
                    f"Could not save tracking tuning: {exc}", 4000
                )
            return
        if announce:
            self.statusBar().showMessage("Saved tracking tuning", 2000)

    def _calibrate_camera(self) -> None:
        if self._reject_if_busy():
            return
        from .calibration_dialog import CalibrationDialog

        config = copy.deepcopy(self.runtime.config)
        was_tracking = bool(self.runtime.tracking.running)
        rms: float | None = None
        self._set_busy(True)
        try:
            if was_tracking:
                self.runtime.stop_tracking()
            try:
                dialog = CalibrationDialog(
                    config.camera,
                    base_dir=self.runtime.base_dir,
                    output=config.camera.calibration_file or None,
                    parent=self,
                )
                if (
                    dialog.exec() != QDialog.DialogCode.Accepted
                    or not dialog.calibration_file
                ):
                    rms = None
                else:
                    config.camera.calibration_file = str(dialog.calibration_file)
                    config.camera.calibration_board_cols = dialog.board_cols.value()
                    config.camera.calibration_board_rows = dialog.board_rows.value()
                    config.camera.calibration_square_mm = dialog.square_mm.value()
                    rms = float(dialog.rms_error)
            except Exception as exc:
                QMessageBox.critical(self, "Calibrate camera", str(exc))
                rms = None
        finally:
            self._set_busy(False)

        if rms is None:
            if was_tracking:
                self._run_async(
                    self.runtime.start_tracking,
                    "Tracking started",
                    "Restarting tracking…",
                )
            else:
                self._refresh()
            return

        def action():
            notes: list[str] = []
            try:
                notes = self.runtime.apply_config(config)
                self.runtime.save()
            finally:
                if was_tracking and not self.runtime.tracking.running:
                    self.runtime.start_tracking()
            return [], f"Camera calibrated ({rms:.2f} px RMS)", notes

        self._run_async(action, "Camera calibrated", "Applying calibration…")

    def _calibrate_phone_camera(self) -> None:
        if self._reject_if_busy():
            return
        from .calibration_dialog import calibrate_phone_camera

        was_tracking = bool(self.runtime.tracking.running)
        rms: float | None = None
        self._set_busy(True)
        try:
            rms = calibrate_phone_camera(
                self.runtime, self, restart_tracking=False
            )
        except Exception as exc:
            QMessageBox.critical(self, "Calibrate phone camera", str(exc))
        finally:
            self._set_busy(False)

        if rms is not None:
            self._append_diagnostics_log(
                f"Phone camera calibration saved ({rms:.2f} px RMS)"
            )
            self.statusBar().showMessage(
                f"Phone camera calibrated ({rms:.2f} px RMS)", 5000
            )
        if was_tracking and not bool(self.runtime.tracking.running):
            success = (
                f"Phone camera calibrated ({rms:.2f} px RMS); tracking restarted"
                if rms is not None
                else "Tracking restarted"
            )
            self._run_async(
                self.runtime.start_tracking,
                success,
                "Restarting tracking…",
            )
            return
        self._refresh()
        self._refresh_setup(invalidate=True)

    def _generate_marker_boards(self) -> None:
        if self._reject_if_busy():
            return
        from ..boards import boards_from_config
        from ..printables import PrintableError, generate_boards

        directory = QFileDialog.getExistingDirectory(
            self, "Choose a folder for the printable marker boards"
        )
        if not directory:
            return
        config = self.runtime.config
        boards = boards_from_config(config.tracking)
        dictionary = config.camera.dictionary
        result = {"sheet": ""}

        def action():
            try:
                result["sheet"] = str(
                    generate_boards(Path(directory), boards, dictionary)
                )
            except (PrintableError, OSError) as exc:
                return [str(exc)], ""
            return [], f"Marker boards written to {directory}"

        def finished(problems, _message):
            if problems:
                QMessageBox.critical(self, "Marker boards", problems[0])
                return
            QMessageBox.information(
                self,
                "Marker boards",
                f"Wrote {Path(result['sheet']).parent}:\n"
                "  boards.pdf — preferred vector print (A4 portrait)\n"
                "  boards.html — browser print (A4/Letter landscape)\n\n"
                "Print at 100% / actual size and measure the 100 mm ruler "
                "before cutting.",
            )
            self.statusBar().showMessage(
                f"Marker boards written to {directory}", 5000
            )

        self._run_async(
            action,
            f"Marker boards written to {directory}",
            "Generating marker boards…",
            on_finished=finished,
        )

    def _generate_calibration_board(self) -> None:
        if self._reject_if_busy():
            return
        from ..printables import PrintableError, generate_calibration_board

        directory = QFileDialog.getExistingDirectory(
            self, "Choose a folder for the printable calibration board"
        )
        if not directory:
            return
        camera = self.runtime.config.camera
        cols = camera.calibration_board_cols
        rows = camera.calibration_board_rows
        square_mm = camera.calibration_square_mm
        result = {"sheet": ""}

        def action():
            try:
                result["sheet"] = str(
                    generate_calibration_board(
                        Path(directory), cols, rows, square_mm
                    )
                )
            except (PrintableError, OSError) as exc:
                return [str(exc)], ""
            return [], f"Calibration board written to {directory}"

        def finished(problems, _message):
            if problems:
                QMessageBox.critical(self, "Calibration board", problems[0])
                return
            QMessageBox.information(
                self,
                "Calibration board",
                f"Wrote {result['sheet']}\n\nPrint at 100% / actual size on "
                "A4/Letter landscape and measure one square before calibrating.",
            )
            self.statusBar().showMessage(
                f"Calibration board written to {directory}", 5000
            )

        self._run_async(
            action,
            f"Calibration board written to {directory}",
            "Generating calibration board…",
            on_finished=finished,
        )

    def _start_video(self) -> None:
        def action():
            self.runtime.start_video()
            return [], "Phone video started"

        self._run_async(action, "Phone video started", "Starting phone video…")

    def _toggle_video(self) -> None:
        video = self.runtime.video
        stopping = bool(video is not None and getattr(video, "running", False))

        def action():
            running = self.runtime.toggle_video()
            return [], (
                "Phone video stopped" if not running else "Phone video started"
            )

        self._run_async(
            action,
            "Phone video updated",
            "Stopping phone video…" if stopping else "Starting phone video…",
        )

    def _copy_diagnostics(self) -> None:
        try:
            snapshot = self.runtime.diagnostics()
            text = json.dumps(snapshot, indent=2, sort_keys=True, default=str)
        except Exception as exc:
            text = f"Could not collect diagnostics: {type(exc).__name__}: {exc}"
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.statusBar().showMessage("Diagnostics copied to clipboard", 3000)

    def _open_integration(self) -> None:
        if self._reject_if_busy():
            return
        from .integration_dialog import IntegrationDialog

        self._set_busy(True)
        try:
            dialog = IntegrationDialog(
                copy.deepcopy(self.runtime.config),
                self.runtime.base_dir,
                parent=self,
            )
            dialog.attach_runtime(self.runtime)
            dialog.exec()
        finally:
            self._set_busy(False)
        self._refresh_setup(invalidate=True)
        self._refresh()

    # ------------------------------------------------------------------
    # Phone pairing approval
    # ------------------------------------------------------------------
    def _approve_pair_request(self, request: PairRequest) -> bool:
        """Called on the discovery worker thread; block until the UI decides."""
        if self._closing or self._pairing_holder is not None:
            return False
        holder: dict[str, Any] = {
            "approved": False,
            "event": threading.Event(),
            "dialog": None,
            "resolved": False,
        }
        self._pairing_holder = holder
        if threading.current_thread() is threading.main_thread():
            # Modal callers should not deadlock the GUI thread waiting on a
            # dialog that needs that same thread to process input.
            self._present_pair_request(request, holder)
            application = QApplication.instance()
            deadline = time.monotonic() + 180.0
            while (
                not holder["event"].is_set()
                and time.monotonic() < deadline
                and not self._closing
            ):
                if application is not None:
                    application.processEvents()
                holder["event"].wait(0.01)
            if not holder["event"].is_set():
                self._dismiss_pair_request(holder)
                return False
            return bool(holder["approved"])
        self.pairing_requested.emit(request, holder)
        if holder["event"].wait(timeout=180.0):
            return bool(holder["approved"])
        if not self._closing:
            self.pairing_dismissed.emit(holder)
        return False

    def _present_pair_request(self, request: PairRequest, holder: dict) -> None:
        if holder is not self._pairing_holder or self._closing:
            self._resolve_pair_request(holder, False)
            return
        dialog = PairingDialog(request, self)
        holder["dialog"] = dialog
        dialog.finished.connect(
            lambda _result, current=dialog, target=holder: (
                self._resolve_pair_request(target, current.accepted_by_user)
            )
        )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _resolve_pair_request(self, holder: dict, approved: bool) -> None:
        if holder.get("resolved"):
            return
        holder["resolved"] = True
        event = holder.get("event")
        if event is not None and not event.is_set():
            holder["approved"] = bool(approved)
            event.set()
        if self._pairing_holder is holder:
            self._pairing_holder = None
        dialog = holder.pop("dialog", None)
        if dialog is not None:
            try:
                dialog.deleteLater()
            except RuntimeError:
                pass

    def _dismiss_pair_request(self, holder: dict) -> None:
        if holder is not self._pairing_holder:
            return
        dialog = holder.get("dialog")
        if dialog is not None:
            try:
                dialog.reject()
            except RuntimeError:
                pass
        self._resolve_pair_request(holder, False)

    def _forget_paired_phones(self) -> None:
        if self._reject_if_busy():
            return
        count = self.runtime.pairing_store.count()
        if count <= 0:
            QMessageBox.information(
                self, "Paired phones", "No phones are paired with this desktop."
            )
            return
        answer = QMessageBox.question(
            self,
            "Forget paired phones",
            f"Forget {count} paired phone(s)?\n\n"
            "Each phone will need to confirm a new pairing code the next time "
            "it connects.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        removed = self.runtime.clear_paired_phones()
        self._append_diagnostics_log(f"Forgot {removed} paired phone(s)")
        self.statusBar().showMessage(f"Forgot {removed} paired phone(s)", 5000)
        self._refresh()
        self._refresh_setup(invalidate=True)

    def _save_config(self) -> None:
        if self._reject_if_busy():
            return
        try:
            target = self.runtime.save()
            self.statusBar().showMessage(f"Saved {target}", 4000)
        except Exception as exc:
            QMessageBox.warning(self, "Save configuration", str(exc))

    def _open_settings(self, initial_section: Optional[str] = None) -> None:
        if self._reject_if_busy():
            return
        dialog = SettingsDialog(
            copy.deepcopy(self.runtime.config),
            self,
            runtime=self.runtime,
            base_dir=self.runtime.base_dir,
            initial_section=initial_section,
        )
        self._set_busy(True)
        try:
            result = dialog.exec()
        finally:
            self._set_busy(False)
        target = getattr(dialog, "navigation_target", None)
        if target:
            self._navigate_from_settings(target)
            return
        if result != QDialog.DialogCode.Accepted:
            return
        try:
            config = dialog.result_config()
            validate_config(config)
        except Exception as exc:
            QMessageBox.warning(self, "Settings", str(exc))
            return

        def action():
            # apply_config restarts the runtime and, when tracking was active,
            # reopens the camera and reloads MediaPipe. Keep that off the GUI
            # thread so the window stays responsive while settings are applied.
            notes = self.runtime.apply_config(config)
            self.runtime.save()
            return [], "Settings applied", notes

        self._run_async(action, "Settings applied", "Applying settings…")

    def _navigate_from_settings(self, target: str) -> None:
        """Open the canonical page, dialog or action requested from Settings."""
        if target in self._PAGE_KEYS:
            self.select_page(target)
            return
        if target == "integration":
            self._run_setup_action("open_integration")
            return
        if target in SETTINGS_SECTION_FOR_ACTION:
            self._open_settings(SETTINGS_SECTION_FOR_ACTION[target])
            return
        self._run_setup_action(target)

    def _about(self) -> None:
        QMessageBox.information(
            self,
            "About OpenVR Cardboard",
            f"OpenVR Cardboard {__version__}\n\n"
            "Webcam tracking, gamepad controllers and phone HMD streaming for "
            "OpenVR and OpenXR.\n\n" + HELP_TEXT,
        )

    # ------------------------------------------------------------------
    # Periodic refresh
    # ------------------------------------------------------------------
    def _sample_runtime_status(self):
        runtime = self.runtime
        snapshot = getattr(runtime, "status_snapshot", None)
        status_method = getattr(runtime, "status", None)
        tracking_method = getattr(runtime, "tracking_status", None)
        if (
            callable(snapshot)
            and getattr(type(runtime), "status", None) is Runtime.status
            and getattr(type(runtime), "tracking_status", None)
            is Runtime.tracking_status
            and getattr(status_method, "__func__", None) is Runtime.status
            and getattr(tracking_method, "__func__", None)
            is Runtime.tracking_status
        ):
            return snapshot()
        return status_method(), tracking_method()

    def _refresh_active_page(self, *, refresh_preview: bool = True) -> None:
        """Timer tick that only updates the page currently on screen."""
        self._refresh(update_all_pages=False, refresh_preview=refresh_preview)

    def _refresh(
        self,
        *,
        update_all_pages: bool = True,
        refresh_preview: bool = True,
    ) -> None:
        if self._closing:
            return
        try:
            status, tracking = self._sample_runtime_status()
        except Exception as exc:
            self.statusBar().showMessage(f"Status error: {exc}", 5000)
            return
        self._last_status_snapshot = status
        self._last_tracking_snapshot = tracking

        if status.driver_connected:
            self.driver_pill.set_status("SteamVR connected", "ok")
        else:
            self.driver_pill.set_status("Waiting for SteamVR", "warn")

        camera = tracking.get("camera") or {}
        if tracking.get("running"):
            if camera.get("error"):
                self.tracking_pill.set_status("Camera error", "bad")
            elif camera.get("opened"):
                fps = formatting.format_float_0(camera.get("fps"))
                self.tracking_pill.set_status(f"Tracking · {fps} fps", "ok")
            else:
                self.tracking_pill.set_status("Starting camera", "warn")
        else:
            self.tracking_pill.set_status("Tracking paused", "muted")
        _sync_pill_accessibility(
            self.driver_pill,
            "SteamVR driver status",
            "Current connection state of the SteamVR driver link",
        )
        _sync_pill_accessibility(
            self.tracking_pill,
            "Camera tracking status",
            "Current camera and tracking pipeline state",
        )

        current = self.pages.currentWidget()
        if update_all_pages or current is self.home_page:
            self.home_page.update_status(status, tracking, self.runtime)
            try:
                prediction, smoothness = self.runtime.motion_tuning()
            except Exception:
                pass
            else:
                self.home_page.sync_tuning(prediction, smoothness)
        if update_all_pages or current is self._page_widgets.get("phone"):
            phone = self._page_widgets.get("phone")
            if phone is not None:
                phone.update_status(status, tracking, self.runtime)
        if update_all_pages or current is self._page_widgets.get("diagnostics"):
            diagnostics = self._page_widgets.get("diagnostics")
            if diagnostics is not None:
                diagnostics.update_status(status, tracking, self.runtime)

        if not self._busy:
            self._set_top_buttons_enabled(True)
        if refresh_preview:
            self._refresh_preview()

    def _preview_timer_should_run(self) -> bool:
        return (
            not self._closing
            and self.pages.currentWidget() is self.home_page
            and self.isVisible()
            and not self.isMinimized()
        )

    def _sync_preview_timer(self) -> None:
        active = self._preview_timer_should_run()
        self._preview_updates_enabled = active
        self.runtime.state.set_preview_enabled(active)
        if active:
            if not self._preview_timer.isActive():
                self._preview_timer.start()
        elif self._preview_timer.isActive():
            self._preview_timer.stop()

    def _configure_preview_timer(self) -> None:
        ui_config = getattr(getattr(self.runtime, "config", None), "ui", None)
        try:
            fps = int(getattr(ui_config, "preview_fps", 30) or 30)
        except (TypeError, ValueError, OverflowError):
            fps = 30
        fps = max(1, min(60, fps))
        interval = max(16, int(round(1000.0 / fps)))
        if self._preview_timer.interval() != interval:
            self._preview_timer.setInterval(interval)
        self._sync_preview_timer()

    def _notify_preview_threadsafe(self) -> None:
        """Coalesce preview publications into one queued GUI wake-up."""
        if self._closing or not self._preview_updates_enabled:
            return
        with self._preview_notify_lock:
            if self._preview_notify_pending:
                return
            self._preview_notify_pending = True
        try:
            self.preview_updated.emit()
        except RuntimeError:
            with self._preview_notify_lock:
                self._preview_notify_pending = False

    def _on_preview_published(self) -> None:
        with self._preview_notify_lock:
            self._preview_notify_pending = False
        if self._closing:
            return
        self._refresh_preview()

    def _preview_surface_resized(self, width: int, height: int) -> None:
        setter = getattr(self.runtime.state, "set_preview_target", None)
        if callable(setter):
            setter(width, height)

    def _refresh_preview(self) -> None:
        if self._closing or self.pages.currentWidget() is not self.home_page:
            return
        # Minimized or hidden windows cannot show the preview.  Skip the
        # QImage/QPixmap conversion until the window is visible again so a
        # backgrounded app does not burn CPU scaling 30 preview frames/s.
        if not self.isVisible() or self.isMinimized():
            return
        bundle = self.runtime.state.preview_bundle()
        image, display_image, scene, _, sequence = bundle
        ui_config = getattr(getattr(self.runtime, "config", None), "ui", None)
        try:
            max_width = int(getattr(ui_config, "preview_width", 1280) or 0)
        except (TypeError, ValueError, OverflowError):
            max_width = 0
        # States published by external callers may omit the pre-scaled display
        # copy; fall back to the full frame instead of blanking the preview.
        surface = display_image if display_image is not None else image
        overlay_baked = bool(
            image is not None
            and display_image is not None
            and getattr(bundle, "overlays_baked", False)
        )
        self.home_page.update_preview(
            surface,
            sequence,
            max_width=max_width or None,
            scene=scene if image is not None else None,
            overlay_baked=overlay_baked,
        )

    def _sync_background_timers(self) -> None:
        """Pause status/setup polling while the window cannot be seen."""
        active = not self._closing and self.isVisible() and not self.isMinimized()
        for name in ("_timer", "_setup_timer"):
            timer = getattr(self, name, None)
            if timer is None:
                continue
            if active:
                if not timer.isActive():
                    timer.start(timer.interval())
            elif timer.isActive():
                timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._closing:
            return
        if hasattr(self, "_preview_timer"):
            self._configure_preview_timer()
        self._sync_background_timers()
        if self.pages.currentWidget() is self.home_page:
            self._refresh_preview()
            if self._setup_report is not None:
                self._refresh_setup_if_visible()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().hideEvent(event)
        if hasattr(self, "_preview_timer"):
            self._sync_preview_timer()
        else:
            self._preview_updates_enabled = False
        self._sync_background_timers()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if event.type() != QEvent.Type.WindowStateChange or self._closing:
            return
        timer = getattr(self, "_preview_timer", None)
        if timer is not None:
            self._sync_preview_timer()
        self._sync_background_timers()
        if (
            self.isVisible()
            and not self.isMinimized()
            and self.pages.currentWidget() is self.home_page
        ):
            self._refresh_preview()
            if self._setup_report is not None:
                self._refresh_setup_if_visible()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._closing = True
        self._preview_updates_enabled = False
        self.runtime.state.set_preview_enabled(False)
        remove_listener = getattr(self.runtime.state, "remove_preview_listener", None)
        if callable(remove_listener):
            remove_listener(self._notify_preview_threadsafe)
        if self._pairing_holder is not None:
            self._dismiss_pair_request(self._pairing_holder)
        self._timer.stop()
        self._setup_timer.stop()
        self._preview_timer.stop()
        if self._tuning_save_timer.isActive():
            self._tuning_save_timer.stop()
            self._persist_tuning_config(announce=False)
        # run_gui() stops the runtime after the event loop exits. Do it here
        # as well, off the GUI thread, so links close promptly without making
        # the window wait on a slow camera or startup action.
        threading.Thread(
            target=self.runtime.stop,
            name="openvrcardboard-ui-shutdown",
            daemon=True,
        ).start()
        event.accept()


__all__ = ["MainWindow", "PairingDialog"]
