"""Modern settings window for the OpenVR Cardboard desktop app.

Every option lives in a small declarative binding (config path -> widget), so
loading, resetting and collecting a configuration stays consistent across all
sections.  The navigation rail splits the options into task-focused areas and
a single disclosure toggle reveals advanced tuning without ever hiding it
permanently.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..camera_probe import format_camera_mode, probe_camera_modes
from ..config import ARUCO_DICTIONARIES, AppConfig, validate_config
from ..runtime import Runtime
from ..tuning import (
    BOARD_PRESETS,
    smoothness_from_params,
    smoothness_label,
    smoothness_params,
)
from . import theme
from .components import (
    SectionCard,
    SliderField,
    ToggleSwitch,
    configure_dialog_default,
)

CUSTOM_CAMERA_MODE_LABEL = "Custom…"

SMOOTHING_PRESETS = {
    "Responsive": (4.0, 0.4, 7.0),
    "Balanced": (2.0, 0.25, 4.0),
    "Stable": (1.0, 0.15, 2.0),
}

SECTION_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("camera", "Camera"),
    ("boards", "Boards"),
    ("tracking", "Tracking"),
    ("phone", "Phone"),
    ("display", "Lens & display"),
    ("gamepad", "Gamepad"),
    ("driver", "Driver"),
    ("openxr", "OpenXR"),
    ("interface", "Interface"),
)

# Everyday settings stay visible; tuning and system integration sections are
# revealed by the single Advanced toggle so the dialog stays approachable.
BASIC_SECTION_KEYS = frozenset({"camera", "tracking", "phone"})

def _vector_text(values) -> str:
    return ", ".join(f"{float(value):g}" for value in values)


def _parse_vector(text: str, length: int) -> list[float]:
    parts = [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]
    values = [float(part) for part in parts]
    if len(values) != length:
        raise ValueError(f"expected {length} comma-separated numbers")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("numbers must be finite")
    return values


def _smoothing_preset(cutoff: float, beta: float, orientation: float) -> str:
    for name, values in SMOOTHING_PRESETS.items():
        if all(abs(a - b) < 1e-6 for a, b in zip(values, (cutoff, beta, orientation))):
            return name
    return "Custom"


def _board_preset(process_noise: float, angular_noise: float, output_hz: float) -> str:
    values = (process_noise, angular_noise, output_hz)
    for name, preset in BOARD_PRESETS.items():
        if all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(preset, values)):
            return name
    return "Custom"


def _get_path(config: Any, path: str) -> Any:
    current = config
    for part in path.split("."):
        current = getattr(current, part)
    return current


def _set_path(config: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    current = config
    for part in parts[:-1]:
        current = getattr(current, part)
    setattr(current, parts[-1], value)


@dataclass(slots=True)
class _Binding:
    path: str
    widget: Any
    kind: str
    scale: float = 1.0
    length: int = 0
    label: str = ""


def _accessible_targets(widget: QWidget) -> list[QWidget]:
    """Return the controls that should inherit a row's accessibility metadata.

    Rows often wrap paired spin boxes or action buttons in a plain container so
    they align on one line. Screen readers focus the inner controls, not the
    layout container, so propagate metadata to them without overriding any
    explicit per-control names or descriptions.
    """
    layout = widget.layout()
    if type(widget) is QWidget and layout is not None:
        targets: list[QWidget] = []
        for index in range(layout.count()):
            item = layout.itemAt(index)
            child = item.widget() if item is not None else None
            if child is not None:
                targets.extend(_accessible_targets(child))
        if targets:
            return targets
    return [widget]


class _Section:
    """A titled card with consistently aligned setting rows."""

    def __init__(
        self,
        dialog: "SettingsDialog",
        page_layout: QVBoxLayout,
        title: str,
        subtitle: str = "",
    ) -> None:
        self.dialog = dialog
        self.card = SectionCard(title, subtitle)
        page_layout.addWidget(self.card)

    def row(
        self,
        label: str,
        widget: QWidget,
        description: str = "",
        *,
        advanced: bool = False,
    ) -> QFrame:
        frame = QFrame()
        frame.setObjectName("settingRow")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 7, 0, 7)
        layout.setSpacing(16)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        if label:
            title = QLabel(label)
            title.setObjectName("settingTitle")
            title.setWordWrap(True)
            column.addWidget(title)
        if description:
            hint = QLabel(description)
            hint.setObjectName("settingDescription")
            hint.setWordWrap(True)
            column.addWidget(hint)
        layout.addLayout(column, 1)
        layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        for target in _accessible_targets(widget):
            if label and not target.accessibleName():
                target.setAccessibleName(label)
            if description and not target.accessibleDescription():
                target.setAccessibleDescription(description)
        self.card.body.addWidget(frame)
        if advanced:
            self.dialog._register_advanced(frame)
        return frame


class SettingsDialog(QDialog):
    """Edits every configuration section with a navigation rail and pages."""

    navigation_requested = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        runtime: Optional[Runtime] = None,
        base_dir: Optional[Path] = None,
        initial_section: Optional[str] = None,
    ):
        super().__init__(parent)
        theme.ensure_theme(bool(config.ui.dark_theme))
        self._base_config = copy.deepcopy(config)
        self.runtime = runtime
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        self.initial_section = initial_section
        self.navigation_target: Optional[str] = None
        self._binding_map: dict[str, _Binding] = {}
        self._advanced_widgets: list[QWidget] = []
        self._built_pages: set[str] = set()
        self._building_pages: set[str] = set()
        self._loading = True
        self._initial_config = copy.deepcopy(config)
        self._updating_camera_mode = False
        self._camera_probe_identity: Optional[tuple[str, int, str, str]] = None
        self._camera_probe_modes: list[Any] = []
        self._updating_smoothing = False
        self._updating_board = False
        self._updating_motion_smoothing = False

        self.setWindowTitle("Settings — OpenVR Cardboard")
        self.resize(1020, 740)
        self.setMinimumSize(780, 540)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(16)

        outer.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(18)
        self.nav_list = QListWidget()
        self.nav_list.setObjectName("settingsNav")
        self.nav_list.setAccessibleName("Settings sections")
        self.nav_list.setAccessibleDescription(
            "Choose a settings category to edit"
        )
        self.nav_list.setFixedWidth(205)
        self.nav_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.section_keys: list[str] = []
        self.section_titles: list[str] = []
        self._page_scrolls: dict[str, QScrollArea] = {}
        self._stack = QStackedWidget()
        for key, title in SECTION_DEFINITIONS:
            self.section_keys.append(key)
            self.section_titles.append(title)
            self.nav_list.addItem(title)
            scroll, _layout = self._new_page()
            self._page_scrolls[key] = scroll
            self._stack.addWidget(scroll)
        self.nav_list.currentRowChanged.connect(self._activate_section)
        body.addWidget(self.nav_list)
        body.addWidget(self._stack, 1)
        outer.addLayout(body, 1)

        outer.addLayout(self._build_footer())
        configure_dialog_default(self, self.apply_button)

        self._apply_advanced_visibility(self.show_advanced.isChecked())
        self._loading = False

        if self.initial_section is None or not self.select_section(self.initial_section):
            self.nav_list.setCurrentRow(0)
            self._activate_section(0)
        try:
            self._initial_config = self.result_config()
        except ValueError:
            self._initial_config = copy.deepcopy(config)
        self._initial_config_ready = True

    @property
    def _bindings(self) -> dict[str, _Binding]:
        """Return every setting binding, building outstanding pages on demand."""
        self._ensure_all_pages()
        return self._binding_map

    @property
    def _advanced_sections(self) -> list[QWidget]:
        self._ensure_all_pages()
        return self._advanced_widgets

    def __getattr__(self, name: str) -> Any:
        # Page widgets are created lazily, so direct attribute access (public
        # page-screen helpers and tests) must still materialize them.
        if name.startswith("__") or "_built_pages" not in self.__dict__:
            raise AttributeError(name)
        self._ensure_all_pages()
        if name in self.__dict__:
            return self.__dict__[name]
        raise AttributeError(name)

    # ------------------------------------------------------------------
    # Shell
    # ------------------------------------------------------------------
    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "Common settings first. Turn on advanced options for tuning and "
            "VR integration."
        )
        subtitle.setObjectName("pageSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles, 1)

        advanced_label = QLabel("Advanced tuning")
        advanced_label.setObjectName("settingTitle")
        self.show_advanced = ToggleSwitch()
        self.show_advanced.setAccessibleName("Advanced tuning")
        advanced_description = (
            "Reveal low-level timing, filtering, encoder and transport options."
        )
        self.show_advanced.setToolTip(advanced_description)
        self.show_advanced.setAccessibleDescription(advanced_description)
        self.show_advanced.toggled.connect(self._apply_advanced_visibility)
        header.addWidget(advanced_label, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.show_advanced, 0, Qt.AlignmentFlag.AlignVCenter)
        return header

    def _build_footer(self) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.reset_button = QPushButton("Reset to defaults")
        self.reset_button.setProperty("variant", "ghost")
        reset_description = (
            "Restore every setting to its default. Nothing is saved until you apply."
        )
        self.reset_button.setToolTip(reset_description)
        self.reset_button.setAccessibleDescription(reset_description)
        self.reset_button.clicked.connect(self._reset_defaults)
        footer.addWidget(self.reset_button)
        footer.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAccessibleDescription(
            "Close settings without saving changes."
        )
        self.cancel_button.clicked.connect(self._cancel_clicked)
        self.apply_button = QPushButton("Apply settings")
        self.apply_button.setProperty("variant", "primary")
        self.apply_button.setAccessibleDescription(
            "Validate and save the edited settings."
        )
        self.apply_button.clicked.connect(self.accept)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.apply_button)
        return footer

    def _new_page(self) -> tuple[QScrollArea, QVBoxLayout]:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 0, 10, 20)
        layout.setSpacing(14)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        scroll.setObjectName("settingsPage")
        return scroll, layout

    def _activate_section(self, row: int) -> None:
        if row < 0 or row >= len(self.section_keys):
            return
        self._ensure_page(self.section_keys[row])
        if self._stack.currentIndex() != row:
            self._stack.setCurrentIndex(row)

    def _ensure_all_pages(self) -> None:
        if len(self._built_pages) == len(SECTION_DEFINITIONS):
            return
        for key, _title in SECTION_DEFINITIONS:
            self._ensure_page(key)

    def _ensure_page(self, key: str) -> None:
        if key in self._built_pages or key in self._building_pages:
            return
        self._building_pages.add(key)
        previous_loading = self._loading
        self._loading = True
        advanced_start = len(self._advanced_widgets)
        binding_start = len(self._binding_map)
        try:
            scroll = self._page_scrolls[key]
            page = scroll.widget()
            assert page is not None
            layout = page.layout()
            assert isinstance(layout, QVBoxLayout)
            builder = getattr(self, f"_build_{key}_page")
            builder(layout)
            new_bindings = list(self._binding_map.items())[binding_start:]
            for _path, binding in new_bindings:
                self._load_binding(binding, self._base_config)
            if self.__dict__.get("_initial_config_ready", False):
                # A lazily created page must compare equal to the opening
                # configuration after loading, even if a spin box rounds an
                # otherwise valid stored value to its display precision.
                # Normalize the initial baseline through the widget while
                # restoring the active widget value afterwards.
                for _path, binding in new_bindings:
                    try:
                        initial = _get_path(self._initial_config, binding.path)
                        self._load_binding_value(binding, initial)
                        normalized = self._collect_binding(binding)
                        _set_path(self._initial_config, binding.path, normalized)
                    except ValueError:
                        pass
                    self._load_binding(binding, self._base_config)
            if key == "tracking":
                self._sync_presets()
            elif key == "camera":
                self._refresh_camera_modes()
            if not self.show_advanced.isChecked():
                for widget in self._advanced_widgets[advanced_start:]:
                    widget.setVisible(False)
            self._built_pages.add(key)
        finally:
            self._loading = previous_loading
            self._building_pages.discard(key)

    def _build_page(self, key: str) -> QScrollArea:
        self._ensure_page(key)
        return self._page_scrolls[key]

    def _register_advanced(self, widget: QWidget) -> None:
        self._advanced_widgets.append(widget)

    def _apply_advanced_visibility(self, visible: bool) -> None:
        visible = bool(visible)
        for section in self._advanced_widgets:
            section.setVisible(visible)
        for row, key in enumerate(self.section_keys):
            self.nav_list.setRowHidden(
                row, not visible and key not in BASIC_SECTION_KEYS
            )
        current = self.current_section
        if not visible and current and current not in BASIC_SECTION_KEYS:
            for row, key in enumerate(self.section_keys):
                if key in BASIC_SECTION_KEYS:
                    self.nav_list.setCurrentRow(row)
                    break

    def _page(
        self, key: str
    ) -> tuple[QVBoxLayout, Callable[..., _Section]]:
        scroll = self._page_scrolls[key]
        page = scroll.widget()
        assert page is not None
        layout = page.layout()
        assert isinstance(layout, QVBoxLayout)

        def section(title: str, subtitle: str = "") -> _Section:
            return _Section(self, layout, title, subtitle)

        return layout, section

    def select_section(self, name: Optional[str]) -> bool:
        """Select a section by key or title (used by setup-guide shortcuts)."""
        if not name:
            return False
        needle = str(name).strip().lower()
        for index, (key, title) in enumerate(
            zip(self.section_keys, self.section_titles)
        ):
            if needle in (key.lower(), title.lower()):
                if self.nav_list.isRowHidden(index):
                    self.show_advanced.setChecked(True)
                self.nav_list.setCurrentRow(index)
                self._activate_section(index)
                return True
        return False

    @property
    def current_section(self) -> str:
        row = self.nav_list.currentRow()
        if 0 <= row < len(self.section_keys):
            return self.section_keys[row]
        return ""

    def _navigate(self, target: str) -> None:
        """Close Settings and open the canonical page or dialog *target*."""
        if not self._confirm_discard_changes():
            return
        self.navigation_target = target
        self.navigation_requested.emit(target)
        self.reject()

    # ------------------------------------------------------------------
    # Widget + binding helpers
    # ------------------------------------------------------------------
    def _bind(
        self,
        path: str,
        widget: QWidget,
        kind: str,
        *,
        scale: float = 1.0,
        length: int = 0,
        label: str = "",
    ) -> Any:
        self._binding_map[path] = _Binding(path, widget, kind, scale, length, label)
        return widget

    def field(self, path: str) -> Any:
        """Return the widget bound to *path* (for example ``camera.source``)."""
        binding = self._binding_map.get(path)
        if binding is None:
            self._ensure_all_pages()
            binding = self._binding_map[path]
        return binding.widget

    def _spin(
        self,
        minimum: int,
        maximum: int,
        suffix: str = "",
        *,
        special: str = "",
        width: int = 140,
    ) -> QSpinBox:
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        if suffix:
            widget.setSuffix(suffix)
        if special:
            widget.setSpecialValueText(special)
        widget.setMinimumWidth(width)
        return widget

    def _double(
        self,
        minimum: float,
        maximum: float,
        suffix: str = "",
        decimals: int = 3,
        *,
        special: str = "",
        width: int = 140,
    ) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        if suffix:
            widget.setSuffix(suffix)
        if special:
            widget.setSpecialValueText(special)
        widget.setMinimumWidth(width)
        return widget

    def _bool_field(self, path: str) -> ToggleSwitch:
        widget = ToggleSwitch()
        return self._bind(path, widget, "bool")

    def _int_field(
        self,
        path: str,
        minimum: int,
        maximum: int,
        suffix: str = "",
        *,
        special: str = "",
        width: int = 140,
    ) -> QSpinBox:
        widget = self._spin(minimum, maximum, suffix, special=special, width=width)
        return self._bind(path, widget, "int")

    def _double_field(
        self,
        path: str,
        minimum: float,
        maximum: float,
        suffix: str = "",
        decimals: int = 3,
        *,
        special: str = "",
        scale: float = 1.0,
        width: int = 140,
    ) -> QDoubleSpinBox:
        widget = self._double(
            minimum,
            maximum,
            suffix,
            decimals,
            special=special,
            width=width,
        )
        return self._bind(path, widget, "float", scale=scale)

    def _choice_field(
        self,
        path: str,
        items: list[str] | tuple[str, ...],
        *,
        width: int = 190,
    ) -> QComboBox:
        widget = QComboBox()
        widget.addItems(list(items))
        widget.setMinimumWidth(width)
        return self._bind(path, widget, "choice")

    def _text_field(
        self,
        path: str,
        placeholder: str = "",
        *,
        password: bool = False,
        width: int = 240,
    ) -> QLineEdit:
        widget = QLineEdit()
        widget.setPlaceholderText(placeholder)
        widget.setMinimumWidth(width)
        if password:
            widget.setEchoMode(QLineEdit.EchoMode.Password)
        return self._bind(path, widget, "text")

    def _vector_field(
        self,
        path: str,
        length: int,
        label: str,
        *,
        width: int = 240,
    ) -> QLineEdit:
        widget = QLineEdit()
        widget.setPlaceholderText("comma-separated numbers")
        widget.setMinimumWidth(width)
        return self._bind(path, widget, "vector", length=length, label=label)

    def _list_field(self, path: str, placeholder: str = "") -> QLineEdit:
        widget = QLineEdit()
        widget.setPlaceholderText(placeholder)
        widget.setMinimumWidth(240)
        return self._bind(path, widget, "list_text")

    def _pair(
        self,
        left: QWidget,
        right: QWidget,
        names: Optional[tuple[str, str]] = None,
    ) -> QWidget:
        if names is not None:
            left_name, right_name = names
            if left_name and not left.accessibleName():
                left.setAccessibleName(left_name)
            if right_name and not right.accessibleName():
                right.setAccessibleName(right_name)
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(left)
        layout.addWidget(right)
        return container

    def _button_container(self, *buttons: QPushButton) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for button in buttons:
            layout.addWidget(button)
        return container

    # ------------------------------------------------------------------
    # Config <-> widgets
    # ------------------------------------------------------------------
    def _load_binding_value(self, binding: _Binding, value: Any) -> None:
        widget = binding.widget
        kind = binding.kind
        if kind == "bool":
            widget.setChecked(bool(value))
        elif kind == "int":
            widget.setValue(int(value))
        elif kind == "float":
            widget.setValue(float(value) * binding.scale)
        elif kind == "choice":
            _set_combo(widget, str(value))
        elif kind == "text":
            widget.setText(str(value))
        elif kind == "vector":
            widget.setText(_vector_text(value or []))
        elif kind == "list_text":
            widget.setText(", ".join(str(item) for item in (value or [])))

    def _load_binding(self, binding: _Binding, config: AppConfig) -> None:
        self._load_binding_value(binding, _get_path(config, binding.path))

    def _load_bindings(self, config: AppConfig) -> None:
        for binding in self._binding_map.values():
            self._load_binding(binding, config)

    def _collect_binding(self, binding: _Binding) -> Any:
        widget = binding.widget
        kind = binding.kind
        if kind == "bool":
            return bool(widget.isChecked())
        if kind == "int":
            return int(widget.value())
        if kind == "float":
            return (
                float(widget.value()) / binding.scale
                if binding.scale
                else float(widget.value())
            )
        if kind == "choice":
            return widget.currentText()
        if kind == "text":
            return widget.text().strip()
        if kind == "vector":
            try:
                return _parse_vector(widget.text(), binding.length)
            except ValueError as exc:
                raise ValueError(
                    f"{binding.label or binding.path}: {exc}"
                ) from exc
        if kind == "list_text":
            return [
                part.strip()
                for part in widget.text().split(",")
                if part.strip()
            ]
        return None  # pragma: no cover - defensive

    def _collect_into(self, config: AppConfig) -> None:
        for binding in self._binding_map.values():
            value = self._collect_binding(binding)
            if value is None:  # pragma: no cover - defensive
                continue
            _set_path(config, binding.path, value)

    def result_config(self) -> AppConfig:
        config = copy.deepcopy(self._base_config)
        self._collect_into(config)
        return config

    def _has_unsaved_changes(self) -> bool:
        """Return True when a widget differs from the loaded configuration."""
        try:
            return self.result_config() != self._initial_config
        except ValueError:
            # An incomplete vector/text field is a pending edit, not a reason
            # to silently throw the user's changes away.
            return True

    def _confirm_discard_changes(self) -> bool:
        if not self._has_unsaved_changes():
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "Your settings changes have not been applied. "
            "Discard them and close?",
            QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Discard

    def _cancel_clicked(self) -> None:
        if self._confirm_discard_changes():
            self.reject()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.key() == Qt.Key.Key_Escape:
            if self._confirm_discard_changes():
                self.reject()
            else:
                event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        # Programmatic close() calls (tests, window teardown, page changes)
        # should not block on a modal prompt.  A user-initiated window close
        # arrives as a spontaneous event and gets the unsaved-changes guard.
        if event.spontaneous() and not self._confirm_discard_changes():
            event.ignore()
            return
        super().closeEvent(event)

    def accept(self) -> None:  # noqa: D401 - Qt override
        """Validate before closing so bad input keeps the editor open."""
        try:
            validate_config(self.result_config())
        except ValueError as exc:
            QMessageBox.warning(self, "Settings", str(exc))
            return
        super().accept()

    def _reset_defaults(self) -> None:
        defaults = AppConfig()
        self._base_config = defaults
        current = self.current_section
        self._loading = True
        try:
            self._load_bindings(defaults)
            if "tracking" in self._built_pages:
                self._sync_presets()
        finally:
            self._loading = False
        if "camera" in self._built_pages:
            self._refresh_camera_modes()
        if current:
            self.select_section(current)

    # ------------------------------------------------------------------
    # Camera page
    # ------------------------------------------------------------------
    def _build_camera_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("camera")

        capture = section(
            "Capture device",
            "Select the camera and the mode it should open. Probed modes come "
            "from the selected device; Custom accepts any supported target.",
        )
        capture.row(
            "Camera source",
            self._choice_field("camera.source", ["webcam", "synthetic"]),
            "Synthetic renders a known test scene without a physical camera.",
        )
        capture.row("Camera index", self._int_field("camera.index", 0, 32))
        self.camera_mode = QComboBox()
        self.camera_mode.setMinimumWidth(210)
        self.camera_mode.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.camera_mode.setToolTip(
            "Modes advertised by the selected camera. Choose Custom… to enter "
            "any width, height and frame rate the driver accepts."
        )
        self.camera_mode.currentIndexChanged.connect(self._camera_mode_changed)
        capture.row("Camera mode", self.camera_mode)

        self.camera_width = self._int_field("camera.width", 320, 7680)
        self.camera_height = self._int_field("camera.height", 240, 4320)
        self.camera_fps = self._int_field("camera.fps", 5, 240, " fps")
        for spin in (self.camera_width, self.camera_height, self.camera_fps):
            spin.valueChanged.connect(self._camera_spins_changed)
        self.camera_custom_mode = QWidget()
        custom_layout = QHBoxLayout(self.camera_custom_mode)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        custom_layout.setSpacing(6)
        custom_layout.addWidget(self.camera_width)
        custom_layout.addWidget(QLabel("×"))
        custom_layout.addWidget(self.camera_height)
        custom_layout.addWidget(QLabel("@"))
        custom_layout.addWidget(self.camera_fps)
        self._camera_custom_row = capture.row(
            "Custom mode",
            self.camera_custom_mode,
            "Width × height @ frame rate for a custom target mode.",
        )
        capture.row(
            "Pixel format (FourCC)",
            self._text_field("camera.fourcc", "MJPG, YUYV, or blank", width=180),
            "MJPG enables high frame rates on most USB webcams.",
        )
        capture.row(
            "Backend",
            self._choice_field(
                "camera.backend", ["auto", "v4l2", "dshow", "msmf", "any"]
            ),
        )
        capture.row(
            "Read back negotiated mode",
            self._bool_field("camera.verify_mode"),
            "Verify the camera actually opened the requested resolution and rate.",
        )
        capture.row(
            "Accept lower camera mode",
            self._bool_field("camera.allow_mode_fallback"),
            "Fall back to a supported mode when the requested one is unavailable.",
        )
        capture.row(
            "Mirror camera preview",
            self._bool_field("camera.mirror_preview"),
            "Preview only; tracking always uses the original image orientation.",
        )

        identity_source = self.field("camera.source")
        identity_backend = self.field("camera.backend")
        identity_index = self.field("camera.index")
        identity_fourcc = self.field("camera.fourcc")
        identity_source.currentTextChanged.connect(self._camera_identity_changed)
        identity_backend.currentTextChanged.connect(self._camera_identity_changed)
        identity_index.valueChanged.connect(self._camera_identity_changed)
        identity_fourcc.editingFinished.connect(self._camera_identity_changed)

        calibration = section(
            "Calibration & printed chessboard",
            "Print the calibration chessboard at 100% / actual size and measure "
            "a square; then run the wizard here.",
        )
        self.calibrate_camera_button = QPushButton("Calibrate camera…")
        self.calibrate_camera_button.setAccessibleName("Calibrate camera")
        self.calibrate_camera_button.setAccessibleDescription(
            "Open the guided camera calibration wizard"
        )
        self.calibrate_camera_button.clicked.connect(
            lambda: self._navigate("calibrate_camera")
        )
        self.print_calibration_board_button = QPushButton(
            "Print calibration board…"
        )
        self.print_calibration_board_button.setAccessibleName(
            "Print calibration board"
        )
        self.print_calibration_board_button.setAccessibleDescription(
            "Open the printable chessboard page"
        )
        self.print_calibration_board_button.clicked.connect(
            lambda: self._navigate("generate_calibration_board")
        )
        calibration.row(
            "Camera calibration",
            self._button_container(
                self.calibrate_camera_button,
                self.print_calibration_board_button,
            ),
            "Measures lens distortion and focal length. Recalibrate whenever "
            "the camera, resolution or focus changes.",
        )
        self.camera_board_cols = self._int_field(
            "camera.calibration_board_cols", 3, 20, " cols"
        )
        self.camera_board_rows = self._int_field(
            "camera.calibration_board_rows", 3, 20, " rows"
        )
        calibration.row(
            "Board inner corners",
            self._pair(
                self.camera_board_cols,
                self.camera_board_rows,
                ("Board inner corner columns", "Board inner corner rows"),
            ),
            "Count inner corners, not squares.",
        )
        self.camera_board_square = self._double_field(
            "camera.calibration_square_mm", 5.0, 200.0, " mm", 1
        )
        calibration.row(
            "Square size",
            self.camera_board_square,
            "Measured edge length of one printed square.",
        )

        exposure = section(
            "Focus, exposure & timing",
            "Marker-aware mode keeps exposure short to suppress motion blur.",
        )
        exposure.row(
            "Autofocus",
            self._bool_field("camera.autofocus"),
            advanced=True,
        )
        exposure.row(
            "Focus (manual)",
            self._double_field("camera.focus", -1.0, 1023.0, decimals=1),
            "−1 leaves focus at the camera default.",
            advanced=True,
        )
        exposure.row(
            "Camera automatic exposure",
            self._bool_field("camera.auto_exposure"),
            advanced=True,
        )
        exposure.row(
            "Exposure (manual)",
            self._double_field("camera.exposure", -1.0, 100000.0, decimals=2),
            "V4L2 absolute units or DirectShow log2 seconds; −1 keeps current.",
            advanced=True,
        )
        exposure.row(
            "Gain",
            self._double_field("camera.gain", -1.0, 1024.0, decimals=1),
            advanced=True,
        )
        exposure.row(
            "Marker-aware exposure & gain",
            self._bool_field("camera.auto_marker_control"),
            "Shortens exposure for the least blur that still sees every marker.",
            advanced=True,
        )
        exposure.row(
            "Adaptation aggressiveness",
            self._double_field("camera.camera_aggressiveness", 0.0, 1.0, decimals=2),
            "How quickly the marker-aware loop adapts (0 disables, 1 is fast).",
            advanced=True,
        )
        exposure.row(
            "Target brightness",
            self._double_field(
                "camera.camera_target_brightness", 0.1, 0.9, decimals=2
            ),
            advanced=True,
        )
        exposure.row(
            "Maximum auto gain",
            self._double_field("camera.camera_max_gain", 0.0, 1024.0, decimals=1),
            advanced=True,
        )
        exposure.row(
            "Timestamp source",
            self._choice_field(
                "camera.camera_timestamp_source", ["auto", "pos_msec", "read"]
            ),
            advanced=True,
        )
        exposure.row(
            "Timestamp offset",
            self._double_field(
                "camera.camera_timestamp_offset_ms",
                -1000.0,
                1000.0,
                " ms",
                1,
            ),
            advanced=True,
        )
        exposure.row(
            "Automatic white balance",
            self._bool_field("camera.auto_white_balance"),
            advanced=True,
        )
        exposure.row(
            "White balance (manual)",
            self._double_field(
                "camera.white_balance",
                -1.0,
                10000.0,
                " K",
                0,
                special="camera default",
            ),
            advanced=True,
        )

        markers = section(
            "Marker detection",
            "ArUco dictionary and sub-pixel refinement for the printed boards.",
        )
        markers.row(
            "ArUco dictionary",
            self._choice_field("camera.dictionary", ARUCO_DICTIONARIES),
            "Must match the printed boards. DICT_3X3_15 is the default.",
            advanced=True,
        )
        markers.row(
            "Marker detection width",
            self._int_field(
                "camera.marker_detection_width",
                0,
                3840,
                " px",
                special="full resolution",
            ),
            "0 detects at full capture resolution; 960 px is a faster 720p/1080p choice.",
            advanced=True,
        )
        markers.row(
            "Refine board pose (Levenberg–Marquardt)",
            self._bool_field("camera.marker_refine_pose"),
            advanced=True,
        )
        markers.row(
            "Maximum reprojection error",
            self._double_field(
                "camera.max_reprojection_error", 0.1, 100.0, " px", 1
            ),
            advanced=True,
        )

        files = section(
            "Calibration file, lens estimate & pose",
            "Advanced: stored calibration paths, fallback field of view and "
            "camera extrinsics in play space.",
        )
        files.row(
            "Calibration file",
            self._text_field("camera.calibration_file"),
            advanced=True,
        )
        files.row(
            "Minimum calibration views",
            self._int_field("camera.calibration_min_views", 4, 60),
            advanced=True,
        )
        files.row(
            "Horizontal FOV (fallback)",
            self._double_field("camera.horizontal_fov_deg", 10.0, 150.0, "°", 1),
            "Used only when no calibration file is available.",
            advanced=True,
        )
        files.row(
            "Phone calibration store",
            self._text_field("camera.phone_calibration_file"),
            advanced=True,
        )
        files.row(
            "Camera position (x, y, z)",
            self._vector_field("camera.position", 3, "Camera position (x, y, z)"),
            "Metres in play space.",
            advanced=True,
        )
        files.row(
            "Camera rotation (x, y, z, w)",
            self._vector_field("camera.rotation", 4, "Camera rotation (x, y, z, w)"),
            "Quaternion in play space.",
            advanced=True,
        )

    # ------------------------------------------------------------------
    # Camera mode helpers
    # ------------------------------------------------------------------
    def _set_camera_spin_values(self, values) -> None:
        self._updating_camera_mode = True
        try:
            for widget, value in zip(
                (self.camera_width, self.camera_height, self.camera_fps), values
            ):
                widget.setValue(int(value))
        finally:
            self._updating_camera_mode = False

    def _set_camera_custom_visible(self, visible: bool) -> None:
        self._camera_custom_row.setVisible(bool(visible))

    def _refresh_camera_modes(self, _value=None) -> None:
        if not hasattr(self, "camera_mode"):
            return
        target = (
            self.camera_width.value(),
            self.camera_height.value(),
            self.camera_fps.value(),
        )
        source = self.field("camera.source").currentText()
        index = int(self.field("camera.index").value())
        backend = self.field("camera.backend").currentText()
        fourcc = self.field("camera.fourcc").text().strip()
        identity = (source, index, backend, fourcc)
        if identity == self._camera_probe_identity:
            modes = list(self._camera_probe_modes)
        else:
            try:
                modes = list(
                    probe_camera_modes(
                        source=source,
                        index=index,
                        backend=backend,
                        fourcc=fourcc,
                    )
                )
            except Exception:
                modes = []
            self._camera_probe_identity = identity
            self._camera_probe_modes = list(modes)
        self._updating_camera_mode = True
        try:
            self.camera_mode.blockSignals(True)
            try:
                self.camera_mode.clear()
                for mode in modes:
                    self.camera_mode.addItem(
                        format_camera_mode(mode),
                        (int(mode.width), int(mode.height), int(mode.fps)),
                    )
                self.camera_mode.addItem(CUSTOM_CAMERA_MODE_LABEL, None)
                selected = len(modes)
                for index, mode in enumerate(modes):
                    if (
                        int(mode.width),
                        int(mode.height),
                        int(mode.fps),
                    ) == target:
                        selected = index
                        break
                self.camera_mode.setCurrentIndex(selected)
            finally:
                self.camera_mode.blockSignals(False)
            self._set_camera_custom_visible(selected == len(modes))
        finally:
            self._updating_camera_mode = False

    def _camera_identity_changed(self, _value=None) -> None:
        if self._loading or self._updating_camera_mode:
            return
        self._refresh_camera_modes()

    def _camera_mode_changed(self, index: int) -> None:
        if self._loading or self._updating_camera_mode:
            return
        data = self.camera_mode.itemData(index)
        if data is None:
            self._set_camera_custom_visible(True)
            return
        self._set_camera_spin_values(data)
        self._set_camera_custom_visible(False)

    def _camera_spins_changed(self, _value=None) -> None:
        if self._loading or self._updating_camera_mode:
            return
        if self.camera_mode.currentData() is None:
            return
        target = (
            self.camera_width.value(),
            self.camera_height.value(),
            self.camera_fps.value(),
        )
        for index in range(self.camera_mode.count()):
            data = self.camera_mode.itemData(index)
            if data is not None and tuple(int(value) for value in data) == target:
                self._updating_camera_mode = True
                try:
                    self.camera_mode.setCurrentIndex(index)
                    self._set_camera_custom_visible(False)
                finally:
                    self._updating_camera_mode = False
                return
        self._updating_camera_mode = True
        try:
            self.camera_mode.setCurrentIndex(self.camera_mode.count() - 1)
            self._set_camera_custom_visible(True)
        finally:
            self._updating_camera_mode = False

    # ------------------------------------------------------------------
    # Boards page
    # ------------------------------------------------------------------
    def _build_boards_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("boards")
        intro = section(
            "Printed marker boards",
            "All dimensions are millimetres on the printed sheet. Print at 100% "
            "scale and measure the 100 mm ruler before cutting. Marker IDs are "
            "set in Tracking.",
        )
        self.print_marker_boards_button = QPushButton("Print marker boards…")
        self.print_marker_boards_button.clicked.connect(
            lambda: self._navigate("generate_markers")
        )
        intro.row(
            "Printable sheets",
            self.print_marker_boards_button,
            "Write the HMD and controller boards (PDF, HTML and marker PNGs) "
            "to a folder.",
        )
        for name, label in (
            ("hmd", "HMD"),
            ("left", "Left controller"),
            ("right", "Right controller"),
        ):
            card = section(
                f"{label} board",
                "Width and marker geometry. The validator falls back to a safe "
                "layout if markers overlap or leave the plate.",
            )
            card.row(
                "Plate width",
                self._double_field(
                    f"tracking.boards.{name}.width_m",
                    50.0,
                    3000.0,
                    " mm",
                    1,
                    scale=1000.0,
                ),
            )
            card.row(
                "Plate height",
                self._double_field(
                    f"tracking.boards.{name}.height_m",
                    30.0,
                    2000.0,
                    " mm",
                    1,
                    scale=1000.0,
                ),
            )
            card.row(
                "Central marker",
                self._double_field(
                    f"tracking.boards.{name}.central_marker_m",
                    5.0,
                    2000.0,
                    " mm",
                    1,
                    scale=1000.0,
                ),
                "Edge length of the large central marker.",
            )
            card.row(
                "Peripheral marker",
                self._double_field(
                    f"tracking.boards.{name}.peripheral_marker_m",
                    4.0,
                    2000.0,
                    " mm",
                    1,
                    scale=1000.0,
                ),
                "Edge length of each of the four corner markers.",
            )
            card.row(
                "Peripheral X offset",
                self._double_field(
                    f"tracking.boards.{name}.peripheral_x_m",
                    5.0,
                    1500.0,
                    " mm",
                    1,
                    scale=1000.0,
                ),
                advanced=True,
            )
            card.row(
                "Peripheral Y offset",
                self._double_field(
                    f"tracking.boards.{name}.peripheral_y_m",
                    4.0,
                    1000.0,
                    " mm",
                    1,
                    scale=1000.0,
                ),
                advanced=True,
            )
            card.row(
                "Object offset (x, y, z)",
                self._vector_field(
                    f"tracking.boards.{name}.object_position",
                    3,
                    f"{label} board object offset",
                ),
                "Board origin in the tracked object frame, in metres.",
                advanced=True,
            )
            card.row(
                "Object rotation (x, y, z, w)",
                self._vector_field(
                    f"tracking.boards.{name}.object_rotation",
                    4,
                    f"{label} board object rotation",
                ),
                "Board orientation in the tracked object frame.",
                advanced=True,
            )

    # ------------------------------------------------------------------
    # Tracking page
    # ------------------------------------------------------------------
    def _build_tracking_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("tracking")

        modes = section(
            "Tracking modes & sources",
            "Choose which trackers run and which source drives the headset and "
            "each controller.",
        )
        modes.row(
            "ArUco marker tracking",
            self._bool_field("tracking.markers_enabled"),
            "Detects the printed marker boards and solves 6DoF board poses.",
        )
        modes.row(
            "MediaPipe hand tracking",
            self._bool_field("tracking.hands_enabled"),
            "Tracks bare hands and can drive controller inputs.",
        )
        modes.row(
            "MediaPipe body tracking",
            self._bool_field("tracking.body_enabled"),
            "Tracks a sparse body skeleton for generic VR trackers.",
        )
        modes.row(
            "HMD source",
            self._choice_field(
                "tracking.hmd_source",
                ["auto", "markers", "body", "phone", "manual"],
            ),
        )
        modes.row(
            "Left controller source",
            self._choice_field(
                "tracking.left_source",
                ["auto", "markers", "hands", "body", "synthetic"],
            ),
        )
        modes.row(
            "Right controller source",
            self._choice_field(
                "tracking.right_source",
                ["auto", "markers", "hands", "body", "synthetic"],
            ),
        )
        modes.row(
            "HMD marker ID",
            self._int_field("tracking.hmd_marker_id", 0, 999),
            "First of five consecutive marker IDs on the HMD board.",
        )
        modes.row(
            "Left marker ID",
            self._int_field("tracking.left_marker_id", 0, 999),
            "First of five consecutive marker IDs on the left controller board.",
        )
        modes.row(
            "Right marker ID",
            self._int_field("tracking.right_marker_id", 0, 999),
            "First of five consecutive marker IDs on the right controller board.",
        )

        smoothing = section(
            "Pose smoothing & prediction",
            "Prediction strength and movement smoothness are independent. "
            "The driver owns the single prediction horizon, derived adaptively "
            "from measured capture latency and the actual processed frame rate.",
        )
        self.prediction_strength_slider = SliderField("", 0, 100, "%")
        self.prediction_strength_slider.slider.setAccessibleName(
            "Prediction strength"
        )
        self.prediction_strength_slider.setMinimumWidth(240)
        self._bind(
            "tracking.pose_prediction_strength",
            self.prediction_strength_slider,
            "int",
        )
        smoothing.row(
            "Prediction strength",
            self.prediction_strength_slider,
            "Scales the adaptive latency/frame-rate horizon from 0% (poses "
            "sent exactly as measured) to 100%.",
        )
        self.motion_smoothness_slider = SliderField(
            "", 0, 100, "%", value_formatter=smoothness_label
        )
        self.motion_smoothness_slider.slider.setAccessibleName(
            "Movement smoothness"
        )
        self.motion_smoothness_slider.setMinimumWidth(240)
        self.motion_smoothness_slider.setToolTip(
            "0% Responsive, 50% Balanced, 100% Comfort. Maps to the board "
            "filter below; also adjustable live from the Preview page."
        )
        self.motion_smoothness_slider.valueChanged.connect(
            self._apply_motion_smoothness
        )
        smoothing.row(
            "Movement smoothness",
            self.motion_smoothness_slider,
            "Lower is more responsive; higher is steadier. Also adjustable "
            "live from the Preview page.",
        )
        self.smoothing_preset = QComboBox()
        self.smoothing_preset.addItems(["Balanced", "Responsive", "Stable", "Custom"])
        self.smoothing_preset.setMinimumWidth(160)
        self.smoothing_preset.setToolTip(
            "Presets only change the smoothing fields; the board detector is "
            "never masked by extra filtering."
        )
        self.smoothing_preset.currentTextChanged.connect(self._apply_smoothing_preset)
        smoothing.row(
            "Camera smoothing preset",
            self.smoothing_preset,
            "Applies to MediaPipe hand/body poses only.",
        )
        self.track_smoothing = self._double_field(
            "tracking.smoothing_min_cutoff", 0.0, 100.0, " Hz", 2
        )
        self.track_beta = self._double_field(
            "tracking.smoothing_beta", 0.0, 10.0, decimals=3
        )
        self.track_orientation = self._double_field(
            "tracking.orientation_cutoff", 0.0, 100.0, " Hz", 2
        )
        smoothing.row(
            "Position smoothing",
            self.track_smoothing,
            "Lower cutoff is smoother; higher is more responsive.",
            advanced=True,
        )
        smoothing.row("Smoothing beta", self.track_beta, advanced=True)
        smoothing.row("Orientation smoothing", self.track_orientation, advanced=True)

        self.board_preset = QComboBox()
        self.board_preset.addItems(["Balanced", "Comfort", "Responsive", "Custom"])
        self.board_preset.setMinimumWidth(160)
        self.board_preset.setToolTip(
            "Comfort uses quieter board filtering and output smoothing; "
            "Responsive follows fast motion with higher process noise."
        )
        self.board_preset.currentTextChanged.connect(self._apply_board_preset)
        smoothing.row(
            "Board tracking preset",
            self.board_preset,
            "Quick anchors for the movement smoothness slider: Comfort (100%), "
            "Balanced (50%) and Responsive (0%).",
        )
        self.track_marker_process = self._double_field(
            "tracking.marker_process_noise", 0.05, 100.0, decimals=2
        )
        self.track_marker_angular = self._double_field(
            "tracking.marker_angular_noise", 0.05, 400.0, decimals=2
        )
        self.track_marker_output = self._double_field(
            "tracking.marker_output_smoothing_hz", 0.0, 60.0, " Hz", 1
        )
        for field_widget in (
            self.track_marker_process,
            self.track_marker_angular,
            self.track_marker_output,
        ):
            field_widget.valueChanged.connect(self._board_edited)
        smoothing.row("Board process noise", self.track_marker_process, advanced=True)
        smoothing.row("Board rotation noise", self.track_marker_angular, advanced=True)
        smoothing.row(
            "Board output smoothing", self.track_marker_output, advanced=True
        )
        smoothing.row(
            "Adaptive board noise at rest",
            self._bool_field("tracking.marker_adaptive_noise"),
            "Uses full process noise only while the board moves.",
            advanced=True,
        )
        smoothing.row(
            "Idle noise scale",
            self._double_field(
                "tracking.marker_static_noise_scale", 0.0, 1.0, decimals=2
            ),
            advanced=True,
        )
        smoothing.row(
            "Board hold time",
            self._double_field("tracking.marker_hold_s", 0.02, 2.0, " s", 2),
            advanced=True,
        )
        smoothing.row(
            "Board lost timeout",
            self._double_field("tracking.marker_lost_s", 0.05, 10.0, " s", 2),
            advanced=True,
        )
        smoothing.row(
            "Reacquisition frames",
            self._int_field("tracking.marker_reacquire_frames", 1, 60),
            advanced=True,
        )
        smoothing.row(
            "Minimum board markers",
            self._int_field("tracking.marker_min_markers", 1, 5),
            advanced=True,
        )
        smoothing.row(
            "Minimum board confidence",
            self._double_field(
                "tracking.marker_min_confidence", 0.0, 1.0, decimals=2
            ),
            advanced=True,
        )
        smoothing.row(
            "Marker exposure window",
            self._double_field(
                "tracking.marker_exposure_s", 0.0, 0.05, " s", 3
            ),
            advanced=True,
        )
        smoothing.row(
            "Marker loss position uncertainty",
            self._double_field(
                "tracking.marker_lost_position_sigma_m", 0.01, 10.0, decimals=2
            ),
            advanced=True,
        )
        smoothing.row(
            "Marker loss orientation uncertainty",
            self._double_field(
                "tracking.marker_lost_orientation_sigma_deg",
                0.1,
                180.0,
                "°",
                1,
            ),
            advanced=True,
        )
        smoothing.row(
            "Reinitialize gap",
            self._double_field(
                "tracking.marker_reinitialize_gap_s", 0.0, 5.0, " s", 2
            ),
            advanced=True,
        )
        smoothing.row(
            "Pose max age",
            self._double_field("tracking.pose_max_age_s", 0.05, 5.0, " s", 2),
            advanced=True,
        )

        hands = section(
            "Hands & body (MediaPipe)",
            "Landmark tracking runs on a downscaled copy of the camera frame. "
            "GPU is preferred when available and falls back to CPU automatically.",
        )
        hands.row(
            "Pinch threshold",
            self._double_field(
                "tracking.hand_trigger_pinch", 0.05, 0.95, decimals=2
            ),
            advanced=True,
        )
        hands.row(
            "Pinch/grip drives controller inputs",
            self._bool_field("tracking.hand_inputs"),
            advanced=True,
        )
        hands.row(
            "Swap left/right hands",
            self._bool_field("tracking.hand_swap"),
            advanced=True,
        )
        hands.row(
            "Body minimum visibility",
            self._double_field("tracking.body_min_visibility", 0.0, 1.0, decimals=2),
            advanced=True,
        )
        hands.row(
            "Landmark smoothing",
            self._double_field("tracking.landmark_cutoff", 0.0, 100.0, " Hz", 2),
            advanced=True,
        )
        hands.row(
            "Landmark beta",
            self._double_field("tracking.landmark_beta", 0.0, 10.0, decimals=3),
            advanced=True,
        )
        hands.row(
            "Body scale",
            self._double_field("tracking.body_scale", 0.2, 3.0, decimals=2),
            advanced=True,
        )
        hands.row(
            "MediaPipe rate",
            self._int_field("tracking.mediapipe_max_fps", 1, 120, " fps"),
            advanced=True,
        )
        inference_width = self._int_field("tracking.inference_width", 0, 3840, " px")
        inference_height = self._int_field(
            "tracking.inference_height", 0, 2160, " px"
        )
        hands.row(
            "Inference size (0 = no limit)",
            self._pair(
                inference_width,
                inference_height,
                ("Inference width", "Inference height"),
            ),
            advanced=True,
        )
        hands.row(
            "Body tracker roles",
            self._list_field(
                "tracking.tracker_roles", "waist, chest, left_foot, right_foot"
            ),
            "Comma-separated roles assigned to generic body trackers.",
            advanced=True,
        )
        hands.row(
            "Pose model",
            self._choice_field("tracking.body_model", ["lite", "full", "heavy"]),
            "Lite is fastest; heavy is most accurate.",
        )
        hands.row(
            "MediaPipe delegate",
            self._choice_field(
                "tracking.mediapipe_delegate", ["auto", "gpu", "cpu"]
            ),
            "Auto prefers the GPU delegate and always falls back to CPU.",
        )
        hands.row(
            "Model directory",
            self._text_field(
                "tracking.model_dir",
                "empty = per-user cache or bundled models",
            ),
            advanced=True,
        )

        offsets = section(
            "Manual poses & recentering",
            "Advanced fallbacks used when a source is missing or when tuning "
            "phone and body alignment.",
        )
        offsets.row(
            "Manual HMD position (x, y, z)",
            self._vector_field(
                "tracking.manual_hmd_position", 3, "Manual HMD position"
            ),
            advanced=True,
        )
        offsets.row(
            "Manual HMD rotation (x, y, z, w)",
            self._vector_field(
                "tracking.manual_hmd_rotation", 4, "Manual HMD rotation"
            ),
            advanced=True,
        )
        offsets.row(
            "Left controller offset (x, y, z)",
            self._vector_field(
                "tracking.controller_offset_left", 3, "Left controller offset"
            ),
            advanced=True,
        )
        offsets.row(
            "Right controller offset (x, y, z)",
            self._vector_field(
                "tracking.controller_offset_right", 3, "Right controller offset"
            ),
            advanced=True,
        )
        offsets.row(
            "Body position offset (x, y, z)",
            self._vector_field(
                "tracking.body_position_offset", 3, "Body position offset"
            ),
            advanced=True,
        )
        offsets.row(
            "Phone auto recenter",
            self._bool_field("tracking.phone_auto_recenter"),
            advanced=True,
        )
        offsets.row(
            "Phone recenter on start",
            self._bool_field("tracking.phone_recenter_on_start"),
            advanced=True,
        )

        for field_widget in (
            self.track_smoothing,
            self.track_beta,
            self.track_orientation,
        ):
            field_widget.valueChanged.connect(self._smoothing_edited)

    def _sync_presets(self) -> None:
        self._updating_smoothing = True
        try:
            name = _smoothing_preset(
                self.field("tracking.smoothing_min_cutoff").value(),
                self.field("tracking.smoothing_beta").value(),
                self.field("tracking.orientation_cutoff").value(),
            )
            _set_combo(self.smoothing_preset, name)
        finally:
            self._updating_smoothing = False
        self._updating_board = True
        try:
            board_name = _board_preset(
                self.field("tracking.marker_process_noise").value(),
                self.field("tracking.marker_angular_noise").value(),
                self.field("tracking.marker_output_smoothing_hz").value(),
            )
            _set_combo(self.board_preset, board_name)
        finally:
            self._updating_board = False
        self._sync_motion_smoothness()

    def _set_board_fields(
        self, process_noise: float, angular_noise: float, output_hz: float
    ) -> None:
        for widget, value in (
            (self.track_marker_process, process_noise),
            (self.track_marker_angular, angular_noise),
            (self.track_marker_output, output_hz),
        ):
            previous = widget.blockSignals(True)
            try:
                widget.setValue(float(value))
            finally:
                widget.blockSignals(previous)

    def _apply_motion_smoothness(self, value: int) -> None:
        if self._loading or self._updating_motion_smoothing:
            return
        self._updating_motion_smoothing = True
        try:
            process, angular, output = smoothness_params(value)
            self._set_board_fields(process, angular, output)
            self._updating_board = True
            try:
                _set_combo(
                    self.board_preset,
                    _board_preset(process, angular, output),
                )
            finally:
                self._updating_board = False
        finally:
            self._updating_motion_smoothing = False

    def _sync_motion_smoothness(self) -> None:
        if self._updating_motion_smoothing:
            return
        value = smoothness_from_params(
            self.track_marker_process.value(),
            self.track_marker_angular.value(),
            self.track_marker_output.value(),
        )
        if self.motion_smoothness_slider.value() == value:
            return
        self._updating_motion_smoothing = True
        try:
            previous = self.motion_smoothness_slider.blockSignals(True)
            try:
                self.motion_smoothness_slider.setValue(value)
            finally:
                self.motion_smoothness_slider.blockSignals(previous)
        finally:
            self._updating_motion_smoothing = False

    def _apply_smoothing_preset(self, name: str) -> None:
        if self._loading or self._updating_smoothing:
            return
        values = SMOOTHING_PRESETS.get(name)
        if values is None:
            return
        self._updating_smoothing = True
        try:
            for widget, value in zip(
                (self.track_smoothing, self.track_beta, self.track_orientation),
                values,
            ):
                widget.setValue(value)
        finally:
            self._updating_smoothing = False

    def _smoothing_edited(self, _value=None) -> None:
        if self._loading or self._updating_smoothing:
            return
        name = _smoothing_preset(
            self.track_smoothing.value(),
            self.track_beta.value(),
            self.track_orientation.value(),
        )
        if self.smoothing_preset.currentText() != name:
            self._updating_smoothing = True
            try:
                _set_combo(self.smoothing_preset, name)
            finally:
                self._updating_smoothing = False

    def _apply_board_preset(self, name: str) -> None:
        if self._loading or self._updating_board:
            return
        values = BOARD_PRESETS.get(name)
        if values is None:
            return
        self._updating_board = True
        try:
            self._set_board_fields(*values)
        finally:
            self._updating_board = False
        self._sync_motion_smoothness()

    def _board_edited(self, _value=None) -> None:
        if self._loading or self._updating_board:
            return
        name = _board_preset(
            self.track_marker_process.value(),
            self.track_marker_angular.value(),
            self.track_marker_output.value(),
        )
        if self.board_preset.currentText() != name:
            self._updating_board = True
            try:
                _set_combo(self.board_preset, name)
            finally:
                self._updating_board = False
        self._sync_motion_smoothness()

    # ------------------------------------------------------------------
    # Phone page
    # ------------------------------------------------------------------
    def _build_phone_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("phone")

        connection = section(
            "Phone connection",
            "The Android app finds this desktop automatically over Wi‑Fi, "
            "Ethernet or USB (adb reverse). First-time pairing shows the same "
            "6-digit code on both devices; paired phones are remembered.",
        )
        connection.row(
            "Enable phone video streaming",
            self._bool_field("phone.video_enabled"),
            "Desktop-to-phone stereo or mono video for Headset mode.",
        )
        connection.row(
            "Start streaming on launch",
            self._bool_field("phone.stream_on_launch"),
            "Open the phone video server automatically with the app.",
        )
        connection.row(
            "Use the phone camera as the tracking camera",
            self._bool_field("phone.camera_enabled"),
            "Fresh phone frames replace the local webcam for marker tracking.",
        )
        connection.row(
            "Allow phones to discover this desktop",
            self._bool_field("phone.discovery_enabled"),
            "Runs the UDP/TCP discovery responder on the discovery port.",
        )
        connection.row(
            "Set up USB automatically with adb reverse",
            self._bool_field("phone.usb_bridge"),
            "Requires adb from the Android SDK while a USB device is connected.",
        )
        self.manage_phones_button = QPushButton("Manage paired phones…")
        self.manage_phones_button.clicked.connect(lambda: self._navigate("phone"))
        connection.row(
            "Remembered phones",
            self.manage_phones_button,
            "Paired phones are listed and forgotten on the Phone page.",
        )

        camera = section(
            "Phone tracking camera",
            "While fresh phone-camera frames arrive the desktop releases its "
            "local webcam and reopens it after the fallback timeout. "
            "Resolution, frame rate and lens are chosen on the phone.",
        )
        camera.row(
            "Phone camera upload bitrate",
            self._double_field(
                "phone.camera_bitrate_mbps", 1.0, 200.0, " Mbps", 1
            ),
            "H.264 upload rate. 40–80 Mbps keeps 1080p or 720p crisp.",
        )
        camera.row(
            "Local webcam fallback timeout",
            self._double_field("phone.camera_timeout_s", 0.1, 10.0, " s", 2),
            "How long without phone frames before reopening the local webcam.",
        )
        self.phone_calibration_button = QPushButton("Calibrate phone camera…")
        self.phone_calibration_button.clicked.connect(
            lambda: self._navigate("calibrate_phone_camera")
        )
        camera.row(
            "Phone camera calibration",
            self.phone_calibration_button,
            "Uses the connected phone lens and stores a separate chessboard "
            "calibration per camera.",
        )

        stream = section(
            "Desktop-to-phone video",
            "Encoded stereo or mono output sent to the phone display. Defaults "
            "work for most phones and links.",
        )
        stream.row(
            "Stereo layout",
            self._choice_field(
                "phone.layout", ["sbs", "mono", "top_bottom"]
            ),
            advanced=True,
        )
        stream.row(
            "Per-eye width / height",
            self._pair(
                self._int_field("phone.width", 160, 3840),
                self._int_field("phone.height", 120, 2160),
                ("Per-eye width", "Per-eye height"),
            ),
            advanced=True,
        )
        stream.row(
            "Stream rate",
            self._int_field("phone.fps", 1, 240, " fps"),
            advanced=True,
        )
        stream.row(
            "Video codec",
            self._choice_field(
                "phone.codec", ["auto", "jpeg", "hevc", "av1", "h264"]
            ),
            advanced=True,
        )
        stream.row(
            "Encoder backend",
            self._choice_field("phone.encoder", ["auto", "nvenc", "x264"]),
            advanced=True,
        )
        stream.row(
            "Target bitrate",
            self._double_field("phone.bitrate_mbps", 1.0, 200.0, " Mbps", 1),
            "Desktop-to-phone bitrate. Raise for USB, lower for congested Wi‑Fi.",
            advanced=True,
        )
        stream.row(
            "Keyframe interval",
            self._double_field(
                "phone.keyframe_interval_s", 0.1, 10.0, " s", 2
            ),
            advanced=True,
        )
        stream.row(
            "JPEG quality (fallback)",
            self._int_field("phone.jpeg_quality", 20, 95),
            advanced=True,
        )
        stream.row(
            "Capture source",
            self._choice_field(
                "phone.capture_source",
                ["test", "screen", "camera", "game", "openxr", "steamvr"],
            ),
            advanced=True,
        )
        stream.row(
            "Test pattern",
            self._choice_field(
                "phone.test_pattern", ["sbs", "grid", "bars"]
            ),
            advanced=True,
        )
        stream.row(
            "Monitor index",
            self._int_field("phone.capture_monitor", 0, 16),
            advanced=True,
        )
        stream.row(
            "Desktop capture camera index",
            self._int_field("phone.camera_index", 0, 32),
            advanced=True,
        )

        advanced = section(
            "Advanced connection (manual / Tailscale)",
            "Only needed for custom networks such as Tailscale or when automatic "
            "discovery is blocked. Defaults match the Android app's automatic mode.",
        )
        advanced.row(
            "Discovery port",
            self._int_field("phone.discovery_port", 1, 65535),
            advanced=True,
        )
        advanced.row(
            "IMU UDP port",
            self._int_field("phone.imu_port", 1, 65535),
            advanced=True,
        )
        advanced.row(
            "Video WebSocket port",
            self._int_field("phone.video_port", 1, 65535),
            advanced=True,
        )
        advanced.row(
            "Phone camera WebSocket port",
            self._int_field("phone.camera_port", 1, 65535),
            advanced=True,
        )

    # ------------------------------------------------------------------
    # Lens & display page
    # ------------------------------------------------------------------
    def _build_display_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("display")
        geometry = section(
            "Cardboard geometry",
            "How the two eye images align with the lenses and the phone panel. "
            "These values only affect the displayed image, not tracking.",
        )
        geometry.row(
            "Lens separation",
            self._double_field(
                "phone.lens.lens_separation_mm", 20.0, 120.0, " mm", 1
            ),
        )
        geometry.row(
            "Eye-to-screen distance",
            self._double_field(
                "phone.lens.eye_screen_distance_mm", 10.0, 200.0, " mm", 1
            ),
        )
        geometry.row(
            "Panel width",
            self._double_field(
                "phone.lens.screen_width_mm",
                0.0,
                400.0,
                " mm",
                1,
                special="Phone reports it",
            ),
            "0 uses the panel size reported by the phone.",
        )
        geometry.row(
            "Panel height",
            self._double_field(
                "phone.lens.screen_height_mm",
                0.0,
                400.0,
                " mm",
                1,
                special="Phone reports it",
            ),
        )
        geometry.row(
            "Nominal field of view",
            self._double_field("phone.lens.fov_deg", 30.0, 150.0, "°", 1),
        )
        geometry.row(
            "Image scale",
            self._double_field("phone.lens.image_scale", 0.5, 1.5, decimals=3),
        )
        geometry.row(
            "Eye offset X",
            self._double_field("phone.lens.eye_offset_x", -0.25, 0.25, decimals=3),
        )
        geometry.row(
            "Eye offset Y",
            self._double_field("phone.lens.eye_offset_y", -0.25, 0.25, decimals=3),
        )
        geometry.row(
            "Overscan",
            self._double_field("phone.lens.overscan", 0.0, 0.25, decimals=3),
        )

        distortion = section(
            "Lens distortion",
            "Optional barrel distortion and chromatic correction for custom "
            "Cardboard lenses. Zero uses a plain perspective view.",
        )
        distortion.row(
            "Barrel distortion k1",
            self._double_field("phone.lens.distortion_k1", -1.0, 1.0, decimals=3),
        )
        distortion.row(
            "Barrel distortion k2",
            self._double_field("phone.lens.distortion_k2", -1.0, 1.0, decimals=3),
        )
        distortion.row(
            "Chromatic aberration",
            self._double_field(
                "phone.lens.chromatic_aberration", 0.0, 0.1, decimals=3
            ),
        )

    # ------------------------------------------------------------------
    # Gamepad page
    # ------------------------------------------------------------------
    def _build_gamepad_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("gamepad")
        controllers = section(
            "Gamepad controllers",
            "Plug in one Xbox-style pad per hand. Pads can supplement or replace "
            "hand tracking for controller inputs.",
        )
        controllers.row(
            "Emulate controllers from gamepads",
            self._bool_field("gamepad.enabled"),
        )
        controllers.row(
            "Route haptics to gamepad rumble",
            self._bool_field("gamepad.rumble"),
        )
        controllers.row(
            "Left gamepad index",
            self._int_field("gamepad.left_index", 0, 15),
        )
        controllers.row(
            "Right gamepad index",
            self._int_field("gamepad.right_index", 0, 15),
        )

        tuning = section(
            "Stick & polling tuning",
            "Adjust only if a pad drifts or feels too twitchy.",
        )
        tuning.row(
            "Backend",
            self._choice_field("gamepad.backend", ["auto", "pygame", "evdev"]),
            advanced=True,
        )
        tuning.row(
            "Controller profile",
            self._choice_field(
                "gamepad.controller_profile",
                ["auto", "vive_controller", "knuckles", "oculus_touch"],
            ),
            "Auto follows the SteamVR driver controller profile.",
            advanced=True,
        )
        tuning.row(
            "Synthetic test gamepad",
            self._bool_field("gamepad.synthetic"),
            advanced=True,
        )
        tuning.row(
            "Stick deadzone",
            self._double_field("gamepad.deadzone", 0.0, 0.6, decimals=2),
            advanced=True,
        )
        tuning.row(
            "Trigger/grip click threshold",
            self._double_field(
                "gamepad.trigger_threshold", 0.05, 0.95, decimals=2
            ),
            advanced=True,
        )
        tuning.row(
            "Polling rate",
            self._int_field("gamepad.poll_hz", 50, 1000, " Hz"),
            advanced=True,
        )
        tuning.row(
            "Hotplug rescan interval",
            self._double_field(
                "gamepad.hotplug_interval_s", 0.25, 10.0, " s", 2
            ),
            advanced=True,
        )
        tuning.row(
            "Invert left stick Y",
            self._bool_field("gamepad.invert_left_y"),
            advanced=True,
        )
        tuning.row(
            "Invert right stick Y",
            self._bool_field("gamepad.invert_right_y"),
            advanced=True,
        )

    # ------------------------------------------------------------------
    # Driver page
    # ------------------------------------------------------------------
    def _build_driver_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("driver")
        driver = section(
            "SteamVR driver",
            "Poses are sent to the installed SteamVR driver. Install, repair or "
            "fully remove it with the integration manager.",
        )
        driver.row(
            "Controller profile",
            self._choice_field(
                "driver.controller_profile",
                ["vive_controller", "knuckles", "oculus_touch"],
            ),
        )
        driver.row(
            "Create a virtual HMD",
            self._bool_field("driver.enable_virtual_hmd"),
        )
        driver.row(
            "Generic tracker count",
            self._int_field("driver.tracker_count", 0, 16),
        )
        self.driver_integration_button = QPushButton("Open integration manager…")
        self.driver_integration_button.clicked.connect(
            lambda: self._navigate("integration")
        )
        driver.row(
            "SteamVR integration",
            self.driver_integration_button,
            "Bundled driver installation, repair and full clean uninstall.",
        )

        transport = section(
            "Driver transport",
            "Internal UDP link between the desktop app and the SteamVR driver "
            "process. Defaults work unless another service uses the same port.",
        )
        transport.row(
            "Driver UDP host",
            self._text_field("driver.udp_host", width=180),
            advanced=True,
        )
        transport.row(
            "Driver UDP port",
            self._int_field("driver.udp_port", 1, 65535),
            advanced=True,
        )
        transport.row(
            "State rate",
            self._int_field("driver.state_rate_hz", 30, 500, " Hz"),
            advanced=True,
        )
        transport.row(
            "Pose timeout",
            self._int_field("driver.pose_timeout_ms", 100, 10000, " ms"),
            advanced=True,
        )

    # ------------------------------------------------------------------
    # OpenXR page
    # ------------------------------------------------------------------
    def _build_openxr_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("openxr")
        runtime = section(
            "Bundled OpenXR runtime",
            "On Linux, OpenXR applications can use the bundled Monado runtime "
            "alongside SteamVR games. Register or remove it with the "
            "integration manager.",
        )
        runtime.row(
            "Run the bundled OpenXR runtime (Monado)",
            self._bool_field("openxr.enabled"),
        )
        runtime.row(
            "Start the Monado service with the desktop app",
            self._bool_field("openxr.manage_service"),
        )
        self.openxr_integration_button = QPushButton("Open integration manager…")
        self.openxr_integration_button.clicked.connect(
            lambda: self._navigate("integration")
        )
        runtime.row(
            "OpenXR integration",
            self.openxr_integration_button,
            "Bundled runtime registration, repair and full clean uninstall.",
        )

        transport = section(
            "OpenXR transport & stereo view",
            "Internal IPC ports, pose rate and runtime view size. Defaults match "
            "the bundled integration.",
        )
        transport.row(
            "Remote driver host",
            self._text_field("openxr.remote_host", width=180),
            advanced=True,
        )
        transport.row(
            "Remote driver port",
            self._int_field("openxr.remote_port", 1, 65535),
            advanced=True,
        )
        transport.row(
            "Capture shim host",
            self._text_field("openxr.capture_host", width=180),
            advanced=True,
        )
        transport.row(
            "Capture shim port",
            self._int_field("openxr.capture_port", 1, 65535),
            advanced=True,
        )
        transport.row(
            "Pose send rate",
            self._int_field("openxr.send_rate_hz", 20, 250, " Hz"),
            advanced=True,
        )
        transport.row(
            "Stereo view size",
            self._pair(
                self._int_field("openxr.view_width", 320, 7680),
                self._int_field("openxr.view_height", 240, 4320),
                ("Stereo view width", "Stereo view height"),
            ),
            advanced=True,
        )
        transport.row(
            "IPD",
            self._double_field(
                "openxr.ipd_m", 30.0, 100.0, " mm", 1, scale=1000.0
            ),
            advanced=True,
        )

    # ------------------------------------------------------------------
    # Interface page
    # ------------------------------------------------------------------
    def _build_interface_page(self, layout: QVBoxLayout) -> None:
        _, section = self._page("interface")
        appearance = section(
            "Appearance & startup",
            "Interface preferences are stored with the rest of the configuration.",
        )
        appearance.row(
            "Dark theme",
            self._bool_field("ui.dark_theme"),
            "Takes effect when the settings are applied.",
        )
        appearance.row(
            "Start tracking on launch",
            self._bool_field("ui.start_tracking_on_launch"),
            "Open the camera and start tracking as soon as the app opens.",
        )
        appearance.row(
            "Minimize to tray",
            self._bool_field("ui.minimize_to_tray"),
        )

        preview = section(
            "Preview pipeline",
            "Advanced: resolution and frame cap of the camera preview.",
        )
        preview.row(
            "Preview width",
            self._int_field("ui.preview_width", 240, 1920, " px"),
            advanced=True,
        )
        preview.row(
            "Preview frame rate",
            self._int_field("ui.preview_fps", 1, 60, " fps"),
            advanced=True,
        )


def _set_combo(combo: QComboBox, value: str) -> None:
    index = combo.findText(value)
    if index < 0:
        combo.addItem(value)
        index = combo.count() - 1
    combo.setCurrentIndex(index)


__all__ = [
    "CUSTOM_CAMERA_MODE_LABEL",
    "SECTION_DEFINITIONS",
    "SettingsDialog",
]
