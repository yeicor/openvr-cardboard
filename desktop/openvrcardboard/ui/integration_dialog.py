"""SteamVR driver and OpenXR runtime integration window.

The integration itself lives in :mod:`openvrcardboard.integration` and is
completely reversible. This window makes it discoverable from the desktop
app: it shows what was detected, installs or repairs the bundled pieces, and
removes everything again with one click.
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import integration
from ..config import AppConfig
from . import theme
from .components import (
    AlertBanner,
    SectionCard,
    StatusPill,
    ToggleSwitch,
    configure_dialog_default,
)

LOGGER = logging.getLogger(__name__)


class _SummaryStatusPill(StatusPill):
    """Integration summary pill that exposes its live status to assistive tech."""

    def __init__(
        self,
        text: str = "",
        tone: str = "muted",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(text, tone, parent)
        self._sync_accessible_name()

    def set_status(self, text: str, tone: str = "muted") -> None:
        super().set_status(text, tone)
        self._sync_accessible_name()

    def _sync_accessible_name(self) -> None:
        name = f"Integration status: {self.text()}"
        if self.accessibleName() != name:
            self.setAccessibleName(name)


class _StatusValueLabel(QLabel):
    """Status text that exposes its row title and current value to assistive tech."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self._row_title = ""
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

    def set_row_title(self, title: str) -> None:
        self._row_title = str(title)
        self._sync_accessible_name()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        super().setText(text)
        self._sync_accessible_name()

    def _sync_accessible_name(self) -> None:
        if not self._row_title:
            return
        text = self.text()
        accessible = f"{self._row_title}: {text}" if text else self._row_title
        if self.accessibleName() != accessible:
            self.setAccessibleName(accessible)


def _integration_status_is_default() -> bool:
    status_fn = getattr(integration, "status", None)
    return (
        getattr(status_fn, "__module__", None) == integration.__name__
        and getattr(status_fn, "__qualname__", None) == "status"
    )


class IntegrationDialog(QDialog):
    """Shows and edits the reversible SteamVR/OpenXR integration."""

    operation_finished = Signal(object, str, str)
    status_loaded = Signal(int, object, object, object, object, object)
    xr_apps_loaded = Signal(int, object, object)

    def __init__(
        self,
        config: AppConfig,
        base_dir: Path,
        platform: Optional[str] = None,
        config_home: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        theme.ensure_theme()
        self.config = config
        self.base_dir = Path(base_dir)
        self.state_path = self.base_dir / "integration.json"
        self._config_home = (
            Path(config_home).expanduser() if config_home is not None else None
        )
        self._platform = platform or sys.platform
        self._busy = False
        self._refresh_warning_active = False
        self._runtime = None
        self._last_state: Optional[integration.InstallState] = None
        self._driver_source: Optional[Path] = None
        self._openxr_prefix: Optional[Path] = None
        self.setWindowTitle("SteamVR & OpenXR integration")
        self.resize(780, 680)
        self.setMinimumSize(640, 520)
        self._xr_apps: list = []
        self._status_generation = 0
        self._xr_generation = 0
        self._build_ui()
        self.operation_finished.connect(self._on_operation_finished)
        self.status_loaded.connect(self._on_status_loaded)
        self.xr_apps_loaded.connect(self._on_xr_apps_loaded)
        self._update_action_buttons()
        QTimer.singleShot(0, self, self._start_initial_loading)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("SteamVR & OpenXR integration")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "OpenVR games use the SteamVR driver; OpenXR applications use the "
            "bundled Monado runtime on Linux. Installing writes only the "
            "driver folder and user-level OpenXR configuration, backs up any "
            "replaced file, and can be removed without leaving files behind."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles, 1)
        self.summary_pill = _SummaryStatusPill("Checking…", "muted")
        header.addWidget(self.summary_pill, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(14)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        status_card = SectionCard(
            "Detected components",
            "What is actually present on this machine right now.",
        )
        self.steamvr_status = self._status_label("Checking…")
        self.driver_status = self._status_label("Checking…")
        self.openxr_status = self._status_label("Checking…")
        self.monado_status = self._status_label("Checking…")
        self.backup_status = self._status_label("Checking…")
        status_card.add_widget(self._status_row("SteamVR", self.steamvr_status))
        status_card.add_widget(self._status_row("SteamVR driver", self.driver_status))
        status_card.add_widget(self._status_row("OpenXR runtime", self.openxr_status))
        status_card.add_widget(self._status_row("Monado config", self.monado_status))
        status_card.add_widget(self._status_row("Backups", self.backup_status))
        self._openxr_action_mode = ""
        self._openxr_action_label = ""
        self.openxr_hint = self._status_label("")
        self.openxr_hint.set_row_title("OpenXR runtime guidance")
        self.openxr_hint.setObjectName("settingDescription")
        self.openxr_hint.hide()
        status_card.add_widget(self.openxr_hint)
        self.openxr_button = QPushButton("")
        self.openxr_button.hide()
        self.openxr_button.setAccessibleName("OpenXR runtime action")
        self.openxr_button.clicked.connect(self._openxr_action_clicked)
        status_card.add_widget(self.openxr_button)
        layout.addWidget(status_card)

        files_card = SectionCard(
            "Bundled components & live link",
            "The portable package ships the driver and OpenXR runtime. The live "
            "link shows whether SteamVR is currently connected.",
        )
        self.bundled_status = self._status_label("Checking…")
        self.connectivity_status = self._status_label("Checking…")
        files_card.add_widget(self._status_row("Bundled files", self.bundled_status))
        files_card.add_widget(self._status_row("Live link", self.connectivity_status))
        layout.addWidget(files_card)

        xr_card = SectionCard(
            "XR applications",
            "Launch any installed OpenXR application with the same runtime, "
            "capture shim and Vulkan setup. Applications that declare "
            "X-XR-Plugin=true in a desktop entry appear here automatically.",
        )
        xr_description = (
            "Discovered from installed desktop entries, or launch any "
            "command with: openvrcardboard --launch-xr <command>."
        )
        self.xr_app_combo = QComboBox()
        self.xr_app_combo.setMinimumWidth(260)
        self.xr_app_combo.setAccessibleName("OpenXR application")
        self.xr_app_combo.setAccessibleDescription(xr_description)
        self.xr_refresh_button = QPushButton("Scan")
        self.xr_refresh_button.setAccessibleName("Scan XR applications")
        self.xr_refresh_button.setAccessibleDescription(
            "Refresh the list of installed OpenXR applications from desktop "
            "entries."
        )
        self.xr_refresh_button.clicked.connect(self._refresh_xr_apps)
        self.xr_launch_button = QPushButton("Launch")
        self.xr_launch_button.setProperty("variant", "primary")
        self.xr_launch_button.setAccessibleName("Launch XR application")
        self.xr_launch_button.setAccessibleDescription(
            "Launch the selected OpenXR application with the same runtime, "
            "capture shim and Vulkan setup."
        )
        self.xr_launch_button.clicked.connect(self._launch_xr_app)
        xr_row = QHBoxLayout()
        xr_row.setContentsMargins(0, 0, 0, 0)
        xr_row.setSpacing(8)
        xr_row.addWidget(self.xr_app_combo, 1)
        xr_row.addWidget(self.xr_refresh_button)
        xr_row.addWidget(self.xr_launch_button)
        xr_card.add_widget(
            self._labelled_row(
                "OpenXR application",
                xr_description,
                xr_row,
            )
        )
        self.xr_app_status = self._status_label("Scanning…")
        self.xr_app_status.set_row_title("XR application status")
        self.xr_app_status.setObjectName("settingDescription")
        xr_card.add_widget(self.xr_app_status)
        layout.addWidget(xr_card)

        location_card = SectionCard(
            "Installation options",
            "SteamVR is auto-detected across usual library folders. Only enter "
            "a path when yours lives in a custom location.",
        )
        steamvr_description = (
            "Leave empty to auto-detect, or choose the folder containing "
            "bin/ and drivers/."
        )
        self.steamvr_path = QLineEdit()
        self.steamvr_path.setPlaceholderText(
            "Auto-detected — paste a custom SteamVR folder only if needed"
        )
        self.steamvr_path.setToolTip(
            "Optional. Leave empty to search the usual Steam library folders, "
            "or point at the folder containing bin/ and drivers/."
        )
        self.steamvr_path.setAccessibleName("SteamVR folder")
        self.steamvr_path.setAccessibleDescription(steamvr_description)
        self.browse_button = QPushButton("Browse…")
        self.browse_button.setAccessibleName("Browse for SteamVR folder")
        self.browse_button.setAccessibleDescription(
            "Choose the SteamVR folder containing bin/ and drivers/."
        )
        self.browse_button.clicked.connect(self._browse_steamvr)
        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(8)
        path_row.addWidget(self.steamvr_path, 1)
        path_row.addWidget(self.browse_button)
        location_card.add_widget(
            self._labelled_row(
                "SteamVR folder",
                steamvr_description,
                path_row,
            )
        )
        self.force_checkbox = ToggleSwitch()
        self.force_checkbox.setAccessibleName("Replace conflicting files")
        self.force_checkbox.setToolTip(
            "Normally files not created by this app are left untouched. Enable "
            "only after checking what is there: installing backs up and "
            "replaces a conflicting driver folder, while uninstalling replaces "
            "conflicting files from the saved backups or removes them."
        )
        location_card.add_widget(
            self._labelled_row(
                "Replace conflicting files",
                "Optional: back up and replace an existing SteamVR driver "
                "folder when installing, or replace conflicting files during a "
                "full clean uninstall. Use only after checking what is there.",
                self.force_checkbox,
            )
        )
        layout.addWidget(location_card)
        layout.addStretch(1)

        self.result_banner = AlertBanner()
        self.result_label = self.result_banner.label
        outer.addWidget(self.result_banner)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.install_button = QPushButton("Install / repair integration")
        self.install_button.setProperty("variant", "primary")
        self.install_button.setAccessibleName("Install or repair integration")
        self.install_button.setAccessibleDescription(
            "Install the bundled SteamVR driver and, on Linux, register the "
            "bundled OpenXR runtime. Existing files are backed up first."
        )
        self.install_button.clicked.connect(self._install_clicked)
        self.uninstall_button = QPushButton("Remove integration")
        self.uninstall_button.setProperty("variant", "danger")
        uninstall_tooltip = (
            "Full clean uninstall: removes everything this app added, restores "
            "original files from backups and deletes the backup folders."
        )
        self.uninstall_button.setToolTip(uninstall_tooltip)
        self.uninstall_button.setAccessibleName("Remove integration")
        self.uninstall_button.setAccessibleDescription(uninstall_tooltip)
        self.uninstall_button.clicked.connect(self._uninstall_clicked)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setProperty("variant", "ghost")
        self.refresh_button.setAccessibleName("Refresh integration status")
        self.refresh_button.setAccessibleDescription(
            "Re-check installed files, SteamVR detection and the live driver "
            "link."
        )
        self.refresh_button.clicked.connect(self._refresh)
        self.close_button = QPushButton("Close")
        self.close_button.setAccessibleName("Close integration window")
        self.close_button.setAccessibleDescription(
            "Close this window once no integration operation is running."
        )
        self.close_button.clicked.connect(self.accept)
        buttons.addWidget(self.install_button)
        buttons.addWidget(self.uninstall_button)
        buttons.addWidget(self.refresh_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        outer.addLayout(buttons)
        configure_dialog_default(self, self.close_button)

    def _status_label(self, text: str) -> _StatusValueLabel:
        label = _StatusValueLabel(text)
        label.setWordWrap(True)
        return label

    def _status_row(self, title: str, value: QLabel) -> QFrame:
        frame = QFrame()
        frame.setObjectName("settingRow")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(16)
        name = QLabel(title)
        name.setObjectName("settingTitle")
        name.setFixedWidth(130)
        name.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        if isinstance(value, _StatusValueLabel):
            value.set_row_title(title)
        layout.addWidget(name)
        layout.addWidget(value, 1)
        return frame

    def _labelled_row(
        self, title: str, description: str, widget
    ) -> QFrame:
        frame = QFrame()
        frame.setObjectName("settingRow")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(16)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        title_label = QLabel(title)
        title_label.setObjectName("settingTitle")
        hint = QLabel(description)
        hint.setObjectName("settingDescription")
        hint.setWordWrap(True)
        column.addWidget(title_label)
        column.addWidget(hint)
        layout.addLayout(column, 1)
        targets = []
        if isinstance(widget, QHBoxLayout):
            container = QWidget()
            container.setLayout(widget)
            layout.addWidget(container, 1, Qt.AlignmentFlag.AlignVCenter)
            for index in range(widget.count()):
                item = widget.itemAt(index)
                child = item.widget() if item is not None else None
                if child is not None:
                    targets.append(child)
        else:
            layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
            targets.append(widget)
        # Mirror settings rows: promote the visible label and hint to
        # accessibility metadata without overriding explicit control names.
        for target in targets:
            if title and not target.accessibleName():
                target.setAccessibleName(title)
            if description and not target.accessibleDescription():
                target.setAccessibleDescription(description)
        return frame

    def _show_result(self, message: str, tone: str = "info") -> None:
        self._refresh_warning_active = False
        if not message:
            self.result_banner.hide()
            self.result_label.setText("")
            return
        self.result_banner.show_message(message, tone)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def _steamvr_override(self) -> Optional[Path]:
        text = self.steamvr_path.text().strip()
        return Path(text).expanduser() if text else None

    def _is_linux(self) -> bool:
        return self._platform.startswith("linux")

    def _load_status_snapshot(
        self, steamvr_override: Optional[Path]
    ) -> tuple[object, object, object, object, str]:
        error = ""
        try:
            if _integration_status_is_default():
                state, steamvr = integration.status_and_steamvr(
                    self.state_path,
                    steamvr=steamvr_override,
                    config_home=self._config_home,
                )
            else:
                state = integration.status(
                    self.state_path,
                    steamvr=steamvr_override,
                    config_home=self._config_home,
                )
                try:
                    steamvr = integration.find_steamvr(steamvr_override)
                except Exception:
                    steamvr = None
        except Exception as exc:  # pragma: no cover - defensive
            state = integration.InstallState()
            try:
                steamvr = integration.find_steamvr(steamvr_override)
            except Exception:
                steamvr = None
            error = f"Could not read integration state: {exc}"
        try:
            driver_source, openxr_prefix = integration.bundled_paths()
        except Exception:
            driver_source, openxr_prefix = None, None
        return state, steamvr, driver_source, openxr_prefix, error

    def _start_initial_loading(self) -> None:
        self._request_initial_status()
        self._request_initial_xr_apps()

    def _refresh(self) -> None:
        self._status_generation += 1
        snapshot = self._load_status_snapshot(self._steamvr_override())
        self._apply_status_snapshot(*snapshot)

    def _request_initial_status(self) -> None:
        self._status_generation += 1
        token = self._status_generation
        steamvr_override = self._steamvr_override()

        def worker() -> None:
            snapshot = self._load_status_snapshot(steamvr_override)
            self._emit_status_loaded(token, *snapshot)

        threading.Thread(
            target=worker,
            name="openvrcardboard-integration-status",
            daemon=True,
        ).start()

    def _emit_status_loaded(self, token: int, *snapshot) -> None:
        try:
            self.status_loaded.emit(token, *snapshot)
        except RuntimeError:
            LOGGER.debug("integration dialog closed before status finished")

    def _on_status_loaded(
        self,
        token: int,
        state,
        steamvr,
        driver_source,
        openxr_prefix,
        error: str,
    ) -> None:
        if token != self._status_generation:
            return
        self._apply_status_snapshot(
            state, steamvr, driver_source, openxr_prefix, error
        )

    def _apply_status_snapshot(
        self,
        state,
        steamvr,
        driver_source,
        openxr_prefix,
        error: str,
    ) -> None:
        if error:
            self._show_result(error, "warn")
            self._refresh_warning_active = True
        elif self._refresh_warning_active:
            self._show_result("")
        self._last_state = state
        self._driver_source = driver_source
        self._openxr_prefix = openxr_prefix
        if state.installed:
            self.summary_pill.set_status("Installed", "ok")
        elif state.cleanup_available:
            self.summary_pill.set_status("Cleanup available", "warn")
        else:
            self.summary_pill.set_status("Not installed", "muted")

        if steamvr is not None:
            self.steamvr_status.setText(f"Found at {steamvr}")
        else:
            self.steamvr_status.setText(
                "Not detected. Install SteamVR from Steam, or enter its folder "
                "above if it is in a custom location."
            )

        if state.driver_present:
            self.driver_status.setText(f"Installed at {state.driver}")
        elif state.foreign_driver:
            self.driver_status.setText(
                f"Existing folder at {state.foreign_driver} belongs to another "
                "driver. Enable Replace conflicting files to back it up and "
                "install OpenVR Cardboard's driver."
            )
        elif state.driver:
            self.driver_status.setText(
                f"Recorded at {state.driver}, but the files are missing — "
                "press Install / repair."
            )
        else:
            self.driver_status.setText("Not installed")

        bundled_openxr = self._is_linux() and openxr_prefix is not None
        if state.openxr_registered:
            self.openxr_status.setText(
                f"Registered at {state.openxr_active_runtime}"
            )
            self._set_openxr_guidance("", "", "")
        elif state.foreign_openxr_runtime:
            self.openxr_status.setText(
                "Another OpenXR runtime is registered at "
                f"{state.foreign_openxr_runtime}"
            )
            if bundled_openxr:
                self._set_openxr_guidance(
                    "Registering the bundled Monado runtime backs up the "
                    "existing registration first and restores it on uninstall.",
                    "register",
                    "Register OpenXR runtime",
                )
            elif self._is_linux():
                self._set_openxr_guidance(
                    self._missing_openxr_message(), "", ""
                )
            else:
                self._set_openxr_guidance(
                    "On Windows, use SteamVR as the active OpenXR runtime; "
                    "OpenXR registration is only available in the Linux package.",
                    "",
                    "",
                )
        elif state.openxr_active_runtime:
            self.openxr_status.setText(
                f"Recorded at {state.openxr_active_runtime}, but the file is "
                "missing — press Install / repair."
            )
            if bundled_openxr:
                self._set_openxr_guidance(
                    "The registration points to a missing file. Repair it to "
                    "rewrite the registration from the bundled Monado runtime.",
                    "repair",
                    "Repair OpenXR runtime",
                )
            elif self._is_linux():
                self._set_openxr_guidance(
                    self._missing_openxr_message(), "", ""
                )
            else:
                self._set_openxr_guidance(
                    "On Windows, use SteamVR as the active OpenXR runtime; "
                    "OpenXR registration is only available in the Linux package.",
                    "",
                    "",
                )
        else:
            if self._is_linux():
                if bundled_openxr:
                    self.openxr_status.setText("Not registered")
                    self._set_openxr_guidance(
                        "The bundled OpenXR runtime is available but not "
                        "registered. Register it so OpenXR applications can use "
                        "the tracked headset and controllers while this app runs.",
                        "register",
                        "Register OpenXR runtime",
                    )
                else:
                    self.openxr_status.setText(
                        "Not registered — bundled runtime files missing"
                    )
                    self._set_openxr_guidance(
                        self._missing_openxr_message(), "", ""
                    )
            else:
                self.openxr_status.setText("Not registered")
                self._set_openxr_guidance(
                    "On Windows, use SteamVR as the active OpenXR runtime; "
                    "OpenXR registration is only available in the Linux package.",
                    "",
                    "",
                )

        if state.monado_configured:
            self.monado_status.setText(f"Configured at {state.monado_config}")
        elif state.foreign_monado_config:
            self.monado_status.setText(
                f"Existing configuration at {state.foreign_monado_config}; "
                "installing backs it up first and restores it on uninstall."
            )
        elif state.monado_config:
            self.monado_status.setText(
                f"Recorded at {state.monado_config}, but the file is missing — "
                "press Install / repair."
            )
        else:
            self.monado_status.setText("Not configured")

        backups: list[tuple[str, str]] = []
        if state.driver_backup_present:
            backups.append(("SteamVR driver", state.driver_backup))
        if state.openxr_active_backup_present:
            backups.append(("OpenXR registration", state.openxr_active_backup))
        if state.monado_config_backup_present:
            backups.append(("Monado configuration", state.monado_config_backup))
        if backups:
            backup_text = "Original files backed up: " + ", ".join(
                label for label, _path in backups
            )
            if not state.installed:
                backup_text += (
                    " — press Remove integration to finish cleaning up."
                )
            self.backup_status.setText(backup_text)
            self.backup_status.setToolTip(
                "\n".join(f"{label}: {path}" for label, path in backups)
            )
        elif state.cleanup_available:
            self.backup_status.setText(
                "No original files were replaced; removal deletes the installed "
                "pieces."
            )
            self.backup_status.setToolTip("")
        else:
            self.backup_status.setText("None")
            self.backup_status.setToolTip("")

        driver_text = (
            "bundled driver available"
            if driver_source is not None
            else "no bundled driver found (use the portable package or build the driver)"
        )
        if openxr_prefix is not None:
            openxr_text = f"bundled OpenXR runtime available at {openxr_prefix}"
        elif self._is_linux():
            openxr_text = (
                "no bundled OpenXR runtime found (use a complete portable "
                "Linux package that includes it)"
            )
        else:
            openxr_text = "OpenXR registration is intended for the Linux package"
        self.bundled_status.setText(f"{driver_text}; {openxr_text}")
        self._update_action_buttons()
        if self._runtime is not None:
            self._refresh_connectivity(self._runtime)

    @staticmethod
    def _missing_openxr_message() -> str:
        return (
            "The bundled OpenXR runtime files are missing, so there is nothing "
            "to register yet. Install the complete portable Linux package that "
            "includes the runtime, then press Refresh."
        )

    def _set_openxr_guidance(self, text: str, mode: str, label: str) -> None:
        self._openxr_action_mode = mode
        self._openxr_action_label = label
        self.openxr_hint.setText(text)
        self.openxr_hint.setVisible(bool(text))
        self.openxr_button.setText(label)
        if label:
            self.openxr_button.setAccessibleName(label)
        if text:
            self.openxr_button.setAccessibleDescription(text)
        self.openxr_button.setVisible(bool(mode and label))

    def _refresh_connectivity(self, runtime=None) -> None:
        if runtime is None:
            self.connectivity_status.setText(
                "The desktop window updates this after the dialog closes."
            )
            return
        try:
            status = runtime.status()
        except Exception as exc:
            self.connectivity_status.setText(f"Unknown: {exc}")
            return
        if status.driver_connected:
            devices = int((status.driver_status or {}).get("device_count", 0))
            self.connectivity_status.setText(
                f"SteamVR driver connected · {devices} tracked device(s)"
            )
        elif self._last_state is not None and self._last_state.driver_present:
            self.connectivity_status.setText(
                "Installed, but SteamVR has not connected yet — restart SteamVR."
            )
        else:
            self.connectivity_status.setText("Not connected")

        config_warning = ""
        if not self.config.openxr.enabled:
            config_warning = (
                " Note: OpenXR is disabled in Settings → OpenXR, so the bundled "
                "runtime will not start with the app."
            )
        if config_warning:
            self.connectivity_status.setText(
                self.connectivity_status.text() + config_warning
            )

    def attach_runtime(self, runtime) -> None:
        """Show live driver state from *runtime* (called by MainWindow)."""
        self._runtime = runtime
        self._refresh_connectivity(runtime)

    def _invalidate_runtime_setup(self) -> None:
        runtime = self._runtime
        if runtime is None:
            return
        invalidate = getattr(runtime, "invalidate_setup", None)
        if callable(invalidate):
            try:
                invalidate()
            except Exception:
                LOGGER.debug("runtime setup invalidation failed", exc_info=True)

    # ------------------------------------------------------------------
    # Generic XR applications
    # ------------------------------------------------------------------
    @staticmethod
    def _discover_xr_applications() -> tuple[object, str]:
        from .. import xr_apps

        try:
            return list(xr_apps.discover_xr_applications()), ""
        except Exception as exc:  # pragma: no cover - defensive
            return None, str(exc)

    def _apply_xr_apps(self, apps, selected_id: str = "") -> None:
        self._xr_apps = list(apps)
        self.xr_app_combo.clear()
        for app in self._xr_apps:
            self.xr_app_combo.addItem(app.name, app)
        if selected_id:
            for index in range(self.xr_app_combo.count()):
                item = self.xr_app_combo.itemData(index)
                if getattr(item, "id", "") == selected_id:
                    self.xr_app_combo.setCurrentIndex(index)
                    break
        if self._xr_apps:
            self.xr_app_status.setText(
                f"{len(self._xr_apps)} XR application(s) ready to launch."
            )
        else:
            self.xr_app_status.setText(
                "No XR applications detected yet. Install an application that "
                "registers an X-XR-Plugin desktop entry or use the CLI launcher."
            )
        self._update_action_buttons()

    def _refresh_xr_apps(self) -> None:
        self._xr_generation += 1
        selected = self.xr_app_combo.currentData()
        selected_id = getattr(selected, "id", "") if selected is not None else ""
        apps, error = self._discover_xr_applications()
        if error:
            # Keep the previous list usable if a rescan fails.
            self.xr_app_status.setText(f"Could not scan XR applications: {error}")
            self._update_action_buttons()
            return
        self._apply_xr_apps(apps, selected_id)

    def _request_initial_xr_apps(self) -> None:
        self._xr_generation += 1
        token = self._xr_generation
        self.xr_app_status.setText("Scanning…")

        def worker() -> None:
            apps, error = self._discover_xr_applications()
            self._emit_xr_apps_loaded(token, apps, error)

        threading.Thread(
            target=worker,
            name="openvrcardboard-integration-xr-apps",
            daemon=True,
        ).start()

    def _emit_xr_apps_loaded(self, token: int, apps, error: str) -> None:
        try:
            self.xr_apps_loaded.emit(token, apps, error)
        except RuntimeError:
            LOGGER.debug("integration dialog closed before XR scan finished")

    def _on_xr_apps_loaded(self, token: int, apps, error: str) -> None:
        if token != self._xr_generation:
            return
        if error:
            self.xr_app_status.setText(f"Could not scan XR applications: {error}")
            self._update_action_buttons()
            return
        self._apply_xr_apps(apps or ())

    def _launch_xr_app(self) -> None:
        if self._busy:
            return
        app = self.xr_app_combo.currentData()
        if app is None:
            self._show_result(
                "No XR application selected. Install one or use the CLI "
                "--launch-xr command.",
                "warn",
            )
            return
        from .. import xr_apps

        try:
            if self._runtime is not None and hasattr(
                self._runtime, "launch_xr_application"
            ):
                result = self._runtime.launch_xr_application(app)
            else:
                result = xr_apps.launch_xr_application(
                    app, config=self.config, state_path=self.state_path
                )
        except Exception as exc:
            self._show_result(f"Could not launch {app.name}: {exc}", "error")
            self.xr_app_status.setText(str(exc))
            return
        if isinstance(result, int):
            self.xr_app_status.setText(
                f"{app.name} finished with exit code {result}."
            )
        else:
            pid = getattr(result, "pid", 0)
            self.xr_app_status.setText(
                f"{app.name} launched" + (f" (pid {pid})." if pid else ".")
            )
        self._show_result(f"Launched {app.name}.", "ok")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _browse_steamvr(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Choose the SteamVR folder (contains bin and drivers)"
        )
        if directory:
            self.steamvr_path.setText(directory)
            self._refresh()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for button in (
            self.install_button,
            self.uninstall_button,
            self.openxr_button,
            self.refresh_button,
            self.browse_button,
            self.close_button,
            self.xr_refresh_button,
            self.xr_launch_button,
        ):
            button.setEnabled(not busy)
        self.steamvr_path.setEnabled(not busy)
        self.force_checkbox.setEnabled(not busy)
        if not busy:
            self._update_action_buttons()

    def accept(self) -> None:  # noqa: D401 - Qt override
        if self._busy:
            self._show_result(
                "Wait for the current integration operation to finish…", "info"
            )
            return
        super().accept()

    def reject(self) -> None:  # noqa: D401 - Qt override
        if self._busy:
            self._show_result(
                "Wait for the current integration operation to finish…", "info"
            )
            return
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._busy:
            self._show_result(
                "Wait for the current integration operation to finish…", "info"
            )
            event.ignore()
            return
        super().closeEvent(event)

    def _emit_operation(self, state, message: str, error: str) -> None:
        try:
            self.operation_finished.emit(state, message, error)
        except RuntimeError:
            # The dialog was destroyed while its worker was still running.
            LOGGER.debug("integration dialog closed before operation finished")

    def _update_action_buttons(self) -> None:
        has_bundled = bool(self._driver_source or self._openxr_prefix)
        self.install_button.setEnabled(not self._busy and has_bundled)
        cleanup_available = bool(
            self._last_state is not None
            and getattr(
                self._last_state,
                "cleanup_available",
                self._last_state.installed,
            )
        )
        self.uninstall_button.setEnabled(not self._busy and cleanup_available)
        self.openxr_button.setEnabled(
            not self._busy and bool(self._openxr_action_mode)
        )
        if hasattr(self, "xr_launch_button"):
            self.xr_launch_button.setEnabled(
                not self._busy and bool(getattr(self, "_xr_apps", []))
            )

    def _openxr_action_clicked(self) -> None:
        if self._busy:
            return
        if self._openxr_action_mode in ("register", "repair"):
            self._install_clicked(openxr_only=True)

    def _install_clicked(self, openxr_only: bool = False) -> None:
        if self._busy:
            return
        driver_source = None if openxr_only else self._driver_source
        openxr_prefix = self._openxr_prefix
        steamvr = None
        if not openxr_only:
            steamvr_override = self._steamvr_override()
            steamvr = integration.find_steamvr(steamvr_override)
            if steamvr_override is not None and steamvr is None:
                QMessageBox.warning(
                    self,
                    "SteamVR & OpenXR integration",
                    f"SteamVR was not found at {steamvr_override}. Pick the folder "
                    "that contains bin/ and drivers/, or clear the field to "
                    "auto-detect.",
                )
                return
        install_driver = driver_source is not None and steamvr is not None
        register_openxr = openxr_prefix is not None and self._is_linux()
        if openxr_only and not register_openxr:
            QMessageBox.information(
                self,
                "SteamVR & OpenXR integration",
                "The bundled OpenXR runtime files are missing.\n\n"
                + self._missing_openxr_message(),
            )
            return
        if not install_driver and not register_openxr:
            QMessageBox.information(
                self,
                "SteamVR & OpenXR integration",
                "There is nothing bundled to install here.\n\n"
                + (
                    "SteamVR was not detected. Start SteamVR or enter its folder; "
                    "OpenXR registration can still be installed on Linux."
                    if driver_source is not None
                    else "No bundled driver or OpenXR runtime was found. Use "
                    "the complete portable package (openvrcardboard-install) "
                    "that includes both components."
                )
                + " Install the complete release package that includes the "
                "missing component, then reopen the integration manager.",
            )
            return
        force = self.force_checkbox.isChecked() if not openxr_only else False
        if force:
            answer = QMessageBox.question(
                self,
                "Replace conflicting files",
                "This replaces an existing SteamVR driver folder that does not "
                "look like OpenVR Cardboard's. The existing folder is backed up "
                "first and restored on uninstall. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        steer = (
            f"the driver at {steamvr}"
            if install_driver
            else "the bundled OpenXR runtime"
        )
        if install_driver and register_openxr:
            steer = f"the driver at {steamvr} and the bundled OpenXR runtime"
        self._set_busy(True)
        self._show_result(f"Installing {steer}…", "info")
        state_path = self.state_path
        config_home = self._config_home

        def worker() -> None:
            try:
                state = integration.install(
                    driver_source=driver_source if install_driver else None,
                    steamvr=steamvr if install_driver else None,
                    openxr_prefix=openxr_prefix if register_openxr else None,
                    register_openxr=register_openxr,
                    install_driver=install_driver,
                    force=force,
                    state_path=state_path,
                    config_home=config_home,
                )
                skipped = []
                if driver_source is not None and not install_driver:
                    skipped.append("SteamVR driver (SteamVR not found)")
                if openxr_prefix is not None and not register_openxr:
                    skipped.append("OpenXR runtime")
                message = "Integration installed. Restart SteamVR and OpenXR applications."
                if skipped:
                    message += " Skipped: " + ", ".join(skipped) + "."
                if not install_driver and not register_openxr:
                    # Should have been caught above; guard against a race.
                    raise integration.IntegrationError(
                        "No integration steps could be performed."
                    )
                self._emit_operation(state, message, "")
            except Exception as exc:
                LOGGER.info("integration install failed: %s", exc)
                self._emit_operation(None, "", str(exc))

        threading.Thread(
            target=worker, name="openvrcardboard-integration-install", daemon=True
        ).start()

    def _uninstall_clicked(self) -> None:
        if self._busy:
            return
        if self._last_state is None or not getattr(
            self._last_state,
            "cleanup_available",
            self._last_state.installed,
        ):
            return
        force = self.force_checkbox.isChecked()
        if force:
            prompt = (
                "Replace conflicting files during the full clean uninstall?\n\n"
                "Files from another application that conflict with the OpenVR "
                "Cardboard driver or OpenXR configuration will be replaced by "
                "any saved original backup or removed when there is no backup. "
                "Use this only after checking what is there."
            )
        else:
            prompt = (
                "Full clean uninstall?\n\nThis removes the SteamVR driver and "
                "OpenXR/Monado files added by OpenVR Cardboard, restores any "
                "original files from backups and deletes empty backup folders. "
                "Files belonging to other applications are left untouched."
            )
        answer = QMessageBox.question(
            self,
            "Remove integration",
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._set_busy(True)
        self._show_result("Removing integration and restoring backups…", "info")
        state_path = self.state_path
        steamvr_override = self._steamvr_override()
        config_home = self._config_home

        def worker() -> None:
            try:
                state = integration.uninstall(
                    state_path=state_path,
                    force=force,
                    steamvr=steamvr_override,
                    config_home=config_home,
                )
                remaining = bool(
                    getattr(state, "cleanup_available", state.installed)
                )
                message = (
                    "Integration removed, but conflicting files or backups "
                    "remain untouched. Enable Replace conflicting files and "
                    "press Remove integration again to finish."
                    if remaining
                    else "Integration removed, original files restored and "
                    "backups cleaned up."
                )
                self._emit_operation(state, message, "")
            except Exception as exc:
                LOGGER.info("integration uninstall failed: %s", exc)
                self._emit_operation(None, "", str(exc))

        threading.Thread(
            target=worker, name="openvrcardboard-integration-remove", daemon=True
        ).start()

    def _on_operation_finished(self, state, message: str, error: str) -> None:
        self._set_busy(False)
        self._invalidate_runtime_setup()
        if error:
            self._show_result(f"Could not complete: {error}", "bad")
            QMessageBox.critical(self, "SteamVR & OpenXR integration", error)
            self._refresh()
        else:
            remaining = bool(
                state is not None
                and getattr(state, "cleanup_available", state.installed)
            )
            self._show_result(message, "warn" if remaining else "ok")
            self._refresh()
        self._update_action_buttons()


__all__ = ["IntegrationDialog"]
