"""Desktop UI tests for the rebuilt interface.

Coverage spans the navigation shell, declarative settings bindings, pairing
flow, preview overlays, diagnostics, settings navigation, integration manager
and calibration wizard.  Every Qt test runs offscreen so it also works in
headless CI.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import shutil
import socket
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
)

from openvrcardboard import integration, printables  # noqa: E402
from openvrcardboard.calibration import (  # noqa: E402
    CalibrationResult,
    CameraCalibrationStore,
    CameraModel,
)
from openvrcardboard.camera_modes import CameraMode  # noqa: E402
from openvrcardboard.config import (  # noqa: E402
    AppConfig,
    CameraConfig,
    load_config,
    validate_config,
)
from openvrcardboard.discovery import PairRequest  # noqa: E402
from openvrcardboard.overlay import LineOp, OverlayScene  # noqa: E402
from openvrcardboard.runtime import Runtime  # noqa: E402
from openvrcardboard.setup_guide import SetupItem, SetupReport  # noqa: E402
from openvrcardboard.types import RuntimeStatus  # noqa: E402
from openvrcardboard.ui import calibration_dialog as calibration_dialog_module  # noqa: E402
from openvrcardboard.ui import diagnostics_page as diagnostics_page_module  # noqa: E402
from openvrcardboard.ui import main_window as main_window_module  # noqa: E402
from openvrcardboard.ui import settings_dialog as settings_dialog_module  # noqa: E402
from openvrcardboard.ui import theme  # noqa: E402
from openvrcardboard.ui.calibration_dialog import (  # noqa: E402
    CalibrationDialog,
    PhoneCameraCalibrationSource,
    calibrate_phone_camera,
)
from openvrcardboard.ui.components import PreviewWidget  # noqa: E402
from openvrcardboard.ui.home_page import _numpy_to_qimage  # noqa: E402
from openvrcardboard.ui.integration_dialog import IntegrationDialog  # noqa: E402
from openvrcardboard.ui.main_window import (  # noqa: E402
    SETTINGS_SECTION_FOR_ACTION,
    MainWindow,
    PairingDialog,
)
from openvrcardboard.ui.settings_dialog import (  # noqa: E402
    CUSTOM_CAMERA_MODE_LABEL,
    SECTION_DEFINITIONS,
    SettingsDialog,
    _get_path,
)

_UNSET = object()


@pytest.fixture(scope="module", autouse=True)
def app():
    application = QApplication.instance() or QApplication([])
    theme.apply_theme(application, True)
    yield application
    for widget in application.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    _flush_deletes(application)
    theme.apply_theme(application, True)


@pytest.fixture(autouse=True)
def cleanup_widgets(app):
    yield
    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    _flush_deletes(app)


@pytest.fixture(autouse=True)
def no_camera_probe(monkeypatch):
    monkeypatch.setattr(
        settings_dialog_module, "probe_camera_modes", lambda **kwargs: []
    )


def _dialog(app, config=None, **kwargs):
    dialog = SettingsDialog(
        copy.deepcopy(config) if config is not None else AppConfig(), **kwargs
    )
    dialog.show()
    app.processEvents()
    return dialog


def _free_port() -> int:
    for _ in range(100):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.bind(("0.0.0.0", 0))
            port = int(udp.getsockname()[1])
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp:
                    tcp.bind(("0.0.0.0", port))
            except OSError:
                continue
            return port
    raise RuntimeError("could not find a free TCP/UDP port")


def _make_runtime(tmp_path, config=None):
    cfg = copy.deepcopy(config) if config is not None else AppConfig()
    cfg.driver.udp_port = _free_port()
    cfg.phone.imu_port = _free_port()
    while cfg.phone.imu_port == cfg.driver.udp_port:
        cfg.phone.imu_port = _free_port()
    return Runtime(cfg, config_path=tmp_path / "config.json")


@pytest.fixture
def make_window(app, tmp_path, monkeypatch):
    created: list[tuple[Runtime, MainWindow]] = []

    def factory(
        config=None,
        *,
        start_tracking: bool = False,
        setup_report=_UNSET,
        real_setup: bool = False,
    ):
        runtime = _make_runtime(tmp_path, config)
        if not real_setup:
            report = (
                SetupReport(items=(), next_item=None)
                if setup_report is _UNSET
                else setup_report
            )
            monkeypatch.setattr(
                runtime, "setup_report", lambda *args, **kwargs: report
            )
        monkeypatch.setattr(runtime, "start", lambda start_tracking=None: [])
        window = MainWindow(runtime, start_tracking=start_tracking)
        window.show()
        deadline = time.monotonic() + 3.0
        while (
            window._busy or window._setup_report is None
        ) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert not window._busy
        assert window._setup_report is not None
        created.append((runtime, window))
        return runtime, window

    yield factory
    for runtime, window in reversed(created):
        if not getattr(window, "_closing", False):
            window.close()
        app.processEvents()
        runtime.stop()


class _PairStore:
    def __init__(self, count: int = 0):
        self._count = count

    def count(self) -> int:
        return self._count

    def clear_peers(self) -> int:
        removed = self._count
        self._count = 0
        return removed


class _ForgetRuntime:
    def __init__(self, count: int = 0):
        self.pairing_store = _PairStore(count)
        self.cleared: list[int] = []

    def clear_paired_phones(self) -> int:
        removed = self.pairing_store.clear_peers()
        self.cleared.append(removed)
        return removed


def _recorder(target: list):
    def record(*args, **kwargs):
        target.append((args[1], args[2]))

    return record


def _flush_deletes(app) -> None:
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _wait_for_pairing_dialog(app, window, timeout: float = 2.0) -> PairingDialog:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        for dialog in window.findChildren(PairingDialog):
            if dialog.isVisible():
                return dialog
        time.sleep(0.01)
    raise AssertionError("pairing dialog did not appear")


def _pump_until(app, predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    return bool(predicate())


def _wait_for_integration_dialog(app, dialog, timeout: float = 3.0) -> None:
    assert _pump_until(
        app,
        lambda: dialog._last_state is not None
        and dialog.xr_app_status.text() != "Scanning…",
        timeout=timeout,
    ), "integration dialog did not finish loading"


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------


def test_theme_tokens_and_stylesheets(app):
    assert theme.is_dark()
    assert theme.color("accent") == theme.DARK["accent"]
    assert theme.color("ok") == theme.DARK["success"]
    assert theme.color("good") == theme.DARK["success"]
    assert theme.color("warn") == theme.DARK["warning"]
    assert theme.color("bad") == theme.DARK["danger"]
    assert theme.color("#123456") == "#123456"
    assert theme.tone_colors("bad") == (
        theme.DARK["danger"],
        theme.DARK["danger_soft"],
        theme.DARK["danger_border"],
    )
    assert theme.DARK["bg"] in theme.stylesheet(True)
    assert theme.LIGHT["bg"] in theme.stylesheet(False)

    try:
        theme.apply_theme(app, False)
        assert not theme.is_dark()
        assert theme.color("accent") == theme.LIGHT["accent"]
        assert app.styleSheet() == theme.stylesheet(False)
        theme.ensure_theme(True)
        assert not theme.is_dark()
        theme.apply_theme(app, True)
        assert theme.is_dark()
    finally:
        theme.apply_theme(app, True)


def test_theme_palette_meets_text_contrast_on_surfaces():
    def luminance(value: str) -> float:
        raw = value.lstrip("#")
        channels = [int(raw[index : index + 2], 16) / 255.0 for index in (0, 2, 4)]
        linear = [
            item / 12.92 if item <= 0.04045 else ((item + 0.055) / 1.055) ** 2.4
            for item in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    def contrast(first: str, second: str) -> float:
        high, low = sorted((luminance(first), luminance(second)), reverse=True)
        return (high + 0.05) / (low + 0.05)

    for palette in (theme.DARK, theme.LIGHT):
        for surface in ("bg", "surface", "surface_alt"):
            for token in (
                "text",
                "text_muted",
                "text_subtle",
                "accent",
                "success",
                "warning",
                "danger",
                "info",
            ):
                ratio = contrast(palette[token], palette[surface])
                assert ratio >= 4.5, (
                    f"{token} on {surface} in "
                    f"{'dark' if palette['dark'] else 'light'} theme: {ratio:.2f}"
                )


def test_main_window_syncs_theme_with_config(app, make_window):
    config = AppConfig()
    config.ui.dark_theme = False
    runtime, window = make_window(config)
    try:
        assert not theme.is_dark()
        assert app.styleSheet() == theme.stylesheet(False)
        runtime.config.ui.dark_theme = True
        window._sync_theme_after_apply()
        assert theme.is_dark()
        assert app.styleSheet() == theme.stylesheet(True)
        runtime.config.ui.dark_theme = False
        window._sync_theme_after_apply()
        assert not theme.is_dark()
    finally:
        theme.apply_theme(app, True)


# ---------------------------------------------------------------------------
# Settings dialog
# ---------------------------------------------------------------------------


def test_settings_sections_navigation_reset_and_footer(app):
    dialog = _dialog(app)
    try:
        expected_titles = [
            "Camera",
            "Boards",
            "Tracking",
            "Phone",
            "Lens & display",
            "Gamepad",
            "Driver",
            "OpenXR",
            "Interface",
        ]
        assert dialog.section_keys == [key for key, _ in SECTION_DEFINITIONS]
        assert dialog.section_titles == expected_titles
        assert dialog.nav_list.count() == len(SECTION_DEFINITIONS)
        assert dialog.current_section == "camera"
        assert dialog._stack.currentIndex() == 0
        for scroll in dialog._page_scrolls.values():
            assert isinstance(scroll, QScrollArea)
        assert dialog.reset_button.text() == "Reset to defaults"
        assert dialog.reset_button.isEnabled()
        assert dialog.cancel_button.text() == "Cancel"
        assert dialog.apply_button.text() == "Apply settings"

        assert dialog.select_section("OpenXR") is True
        assert dialog.current_section == "openxr"
        assert dialog.nav_list.currentRow() == dialog.section_keys.index("openxr")
        assert dialog._stack.currentIndex() == dialog.section_keys.index("openxr")
        assert dialog.select_section("Lens & display") is True
        assert dialog.current_section == "display"
        assert dialog.select_section("missing") is False
        assert dialog.current_section == "display"

        # Change values across sections, then reset while keeping the section.
        dialog.select_section("openxr")
        dialog.field("camera.source").setCurrentText("synthetic")
        dialog.camera_fps.setValue(90)
        dialog.field("camera.auto_marker_control").setChecked(False)
        dialog.field("camera.exposure").setValue(250.0)
        dialog.field("tracking.markers_enabled").setChecked(False)
        dialog.field("tracking.mediapipe_delegate").setCurrentText("cpu")
        dialog.smoothing_preset.setCurrentText("Stable")
        dialog.field("phone.codec").setCurrentText("h264")
        dialog.field("openxr.send_rate_hz").setValue(120)
        dialog.field("tracking.boards.hmd.width_m").setValue(222.0)

        dialog.reset_button.click()
        app.processEvents()

        defaults = AppConfig()
        cfg = dialog.result_config()
        assert cfg == defaults
        assert dialog.field("camera.source").currentText() == defaults.camera.source
        assert dialog.camera_fps.value() == defaults.camera.fps
        assert (
            dialog.field("camera.auto_marker_control").isChecked()
            == defaults.camera.auto_marker_control
        )
        assert (
            dialog.field("tracking.mediapipe_delegate").currentText()
            == defaults.tracking.mediapipe_delegate
        )
        assert dialog.smoothing_preset.currentText() == "Balanced"
        assert dialog.field("phone.codec").currentText() == defaults.phone.codec
        assert (
            dialog.field("openxr.send_rate_hz").value() == defaults.openxr.send_rate_hz
        )
        assert dialog.field("tracking.boards.hmd.width_m").value() == pytest.approx(
            defaults.tracking.boards.hmd.width_m * 1000.0
        )
        assert dialog.current_section == "openxr"
    finally:
        dialog.close()

    titled = _dialog(app, initial_section="Phone")
    try:
        assert titled.current_section == "phone"
    finally:
        titled.close()

    keyed = _dialog(app, initial_section="interface")
    try:
        assert keyed.current_section == "interface"
    finally:
        keyed.close()

    unknown = _dialog(app, initial_section="no such section")
    try:
        assert unknown.current_section == "camera"
    finally:
        unknown.close()

    cancelled = _dialog(app)
    try:
        cancelled.cancel_button.click()
        app.processEvents()
        assert cancelled.result() == QDialog.DialogCode.Rejected
    finally:
        cancelled.close()

    accepted = _dialog(app)
    try:
        accepted.apply_button.click()
        app.processEvents()
        assert accepted.result() == QDialog.DialogCode.Accepted
    finally:
        accepted.close()


def test_settings_enter_applies_primary_action(app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    prompts: list[tuple] = []
    warnings: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (
            prompts.append(args),
            QMessageBox.StandardButton.Cancel,
        )[1],
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append(args),
    )
    dialog = _dialog(app)
    try:
        assert dialog.apply_button.isDefault()
        assert dialog.apply_button.autoDefault()
        assert not dialog.reset_button.autoDefault()
        assert not dialog.cancel_button.autoDefault()

        field = dialog.field("camera.calibration_file")
        field.setText("custom-calibration.json")
        field.setFocus()
        app.processEvents()
        QTest.keyClick(field, Qt.Key.Key_Return)
        app.processEvents()

        assert dialog.result() == QDialog.DialogCode.Accepted
        assert not dialog.isVisible()
        assert prompts == []
        assert warnings == []
        assert (
            dialog.result_config().camera.calibration_file
            == "custom-calibration.json"
        )
    finally:
        dialog.close()


def test_settings_unsaved_changes_guard_escape_and_cancel(app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    answers = [
        QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Discard,
    ]
    prompts: list[tuple[str, str]] = []

    def question(parent, title, text, buttons, default):
        prompts.append((title, text))
        return answers.pop(0)

    monkeypatch.setattr(QMessageBox, "question", question)
    clean = _dialog(app)
    dialog = _dialog(app)
    try:
        clean.cancel_button.click()
        app.processEvents()
        assert clean.result() == QDialog.DialogCode.Rejected
        assert prompts == []

        dialog.field("camera.fps").setValue(90)
        assert dialog._has_unsaved_changes()
        escape = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        )
        dialog.keyPressEvent(escape)
        assert len(prompts) == 1
        assert dialog.isVisible()
        dialog.cancel_button.click()
        app.processEvents()
        assert len(prompts) == 2
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert not dialog.isVisible()

    finally:
        clean.close()
        dialog.close()

    # Programmatic close() discards without a blocking prompt.
    closed = _dialog(app)
    try:
        closed.field("camera.fps").setValue(90)
        closed.close()
        app.processEvents()
        assert len(prompts) == 2
    finally:
        closed.close()


def test_settings_apply_validates_before_closing(app, monkeypatch):
    warnings: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: warnings.append(args)
    )
    dialog = _dialog(app)
    try:
        dialog.field("camera.position").setText("1, 2")
        dialog.apply_button.click()
        app.processEvents()
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert warnings
        assert "expected 3 comma-separated numbers" in warnings[-1][2]
        assert dialog.isVisible()

        dialog.field("camera.position").setText("nan, 0, 1")
        dialog.apply_button.click()
        app.processEvents()
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert len(warnings) == 2
        assert "numbers must be finite" in warnings[-1][2]

        dialog.field("camera.position").setText("0, 1.5, -1.5")
        dialog.apply_button.click()
        app.processEvents()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert len(warnings) == 2
    finally:
        dialog.close()


def test_settings_every_binding_round_trips_and_units(app):
    base = AppConfig()
    dialog = _dialog(app, base)
    try:
        for path, binding in dialog._bindings.items():
            widget = binding.widget
            kind = binding.kind
            if kind == "bool":
                widget.setChecked(not widget.isChecked())
            elif kind == "int":
                value = widget.value()
                widget.setValue(
                    value + 1 if value < widget.maximum() else value - 1
                )
            elif kind == "float":
                step = 10 ** (-widget.decimals())
                value = widget.value()
                if value + step <= widget.maximum():
                    widget.setValue(value + step)
                elif value - step >= widget.minimum():
                    widget.setValue(value - step)
                else:
                    widget.setValue((widget.minimum() + widget.maximum()) / 2.0)
            elif kind == "choice":
                assert widget.count() > 1, path
                widget.setCurrentIndex(
                    0 if widget.currentIndex() == widget.count() - 1 else widget.currentIndex() + 1
                )
            elif kind == "text":
                widget.setText(f"changed-{path}")
            elif kind == "vector":
                values = [float(part.strip()) for part in widget.text().split(",")]
                values[0] += 0.5
                widget.setText(", ".join(f"{value:g}" for value in values))
            elif kind == "list_text":
                widget.setText("waist, chest")
            else:  # pragma: no cover - defensive
                raise AssertionError(f"unexpected binding kind {kind}")

        cfg = dialog.result_config()
        for path in dialog._bindings:
            before = _get_path(base, path)
            after = _get_path(cfg, path)
            if isinstance(before, float):
                assert not math.isclose(
                    before, after, rel_tol=0.0, abs_tol=1e-9
                ), path
            elif isinstance(before, list):
                assert before != after, path
            else:
                assert before != after, path
        assert cfg.tracking.tracker_roles == ["waist", "chest"]

        # Millimetre widgets convert to/from metres in the config.
        dialog.field("tracking.boards.hmd.width_m").setValue(222.0)
        dialog.field("openxr.ipd_m").setValue(66.0)
        cfg = dialog.result_config()
        assert cfg.tracking.boards.hmd.width_m == pytest.approx(0.222)
        assert cfg.openxr.ipd_m == pytest.approx(0.066)

        # Bad vector input is rejected with the visible field label.
        dialog.field("camera.position").setText("1, 2")
        with pytest.raises(ValueError, match="expected 3 comma-separated numbers"):
            dialog.result_config()
    finally:
        dialog.close()


def test_settings_board_markers_accept_full_validated_range(app):
    config = AppConfig()
    for name in ("hmd", "left", "right"):
        board = getattr(config.tracking.boards, name)
        board.width_m = 1.2
        board.height_m = 1.0
        board.central_marker_m = 0.6
        board.peripheral_marker_m = 0.2
        board.peripheral_x_m = 0.45
        board.peripheral_y_m = 0.35
    assert validate_config(copy.deepcopy(config)) == []

    dialog = _dialog(app, config)
    try:
        for name in ("hmd", "left", "right"):
            central = dialog.field(f"tracking.boards.{name}.central_marker_m")
            peripheral = dialog.field(f"tracking.boards.{name}.peripheral_marker_m")
            assert central.maximum() == pytest.approx(2000.0)
            assert peripheral.maximum() == pytest.approx(2000.0)
            assert central.value() == pytest.approx(600.0)
            assert peripheral.value() == pytest.approx(200.0)
        cfg = dialog.result_config()
        for name in ("hmd", "left", "right"):
            board = getattr(cfg.tracking.boards, name)
            assert board.central_marker_m == pytest.approx(0.6)
            assert board.peripheral_marker_m == pytest.approx(0.2)
        assert validate_config(cfg) == []
    finally:
        dialog.close()


def test_settings_camera_mode_probe_and_custom(app, monkeypatch):
    probed = [
        CameraMode(1920, 1080, 60),
        CameraMode(1280, 720, 120),
    ]
    calls: list[dict] = []

    def fake_probe(**kwargs):
        calls.append(kwargs)
        return list(probed)

    monkeypatch.setattr(settings_dialog_module, "probe_camera_modes", fake_probe)
    config = AppConfig()
    config.camera.source = "webcam"
    config.camera.width = 1920
    config.camera.height = 1080
    config.camera.fps = 120
    dialog = SettingsDialog(config)
    dialog.show()
    app.processEvents()
    try:
        labels = [
            dialog.camera_mode.itemText(index)
            for index in range(dialog.camera_mode.count())
        ]
        assert labels == [
            "1920 × 1080 @ 60 fps",
            "1280 × 720 @ 120 fps",
            CUSTOM_CAMERA_MODE_LABEL,
        ]
        assert dialog.camera_mode.currentText() == CUSTOM_CAMERA_MODE_LABEL
        assert (
            dialog.camera_width.value(),
            dialog.camera_height.value(),
            dialog.camera_fps.value(),
        ) == (1920, 1080, 120)
        assert not dialog._camera_custom_row.isHidden()
        assert calls

        dialog.camera_mode.setCurrentIndex(1)
        assert (
            dialog.camera_width.value(),
            dialog.camera_height.value(),
            dialog.camera_fps.value(),
        ) == (1280, 720, 120)
        assert dialog._camera_custom_row.isHidden()
        cfg = dialog.result_config()
        assert (cfg.camera.width, cfg.camera.height, cfg.camera.fps) == (
            1280,
            720,
            120,
        )

        dialog.camera_mode.setCurrentText(CUSTOM_CAMERA_MODE_LABEL)
        assert not dialog._camera_custom_row.isHidden()
        dialog.camera_width.setValue(1600)
        dialog.camera_height.setValue(900)
        dialog.camera_fps.setValue(75)
        assert dialog.camera_mode.currentText() == CUSTOM_CAMERA_MODE_LABEL
        cfg = dialog.result_config()
        assert (cfg.camera.width, cfg.camera.height, cfg.camera.fps) == (
            1600,
            900,
            75,
        )

        dialog.field("camera.index").setValue(3)
        assert calls[-1]["index"] == 3
        dialog.field("camera.source").setCurrentText("synthetic")
        assert calls[-1]["source"] == "synthetic"
        probe_count = len(calls)
        dialog._refresh_camera_modes()
        dialog.field("camera.fourcc").editingFinished.emit()
        assert len(calls) == probe_count
    finally:
        dialog.close()


def test_settings_rows_propagate_accessible_metadata_to_nested_controls(app):
    dialog = _dialog(app)
    try:
        assert dialog.nav_list.accessibleName() == "Settings sections"
        assert "category" in dialog.nav_list.accessibleDescription().lower()
        assert "timing" in dialog.show_advanced.accessibleDescription().lower()
        assert "default" in dialog.reset_button.accessibleDescription().lower()
        assert "without saving" in dialog.cancel_button.accessibleDescription().lower()
        assert "save" in dialog.apply_button.accessibleDescription().lower()
        assert (
            dialog.prediction_strength_slider.slider.accessibleName()
            == "Prediction strength"
        )
        assert (
            dialog.motion_smoothness_slider.slider.accessibleName()
            == "Movement smoothness"
        )

        cols = dialog.field("camera.calibration_board_cols")
        rows = dialog.field("camera.calibration_board_rows")
        assert cols.accessibleName() == "Board inner corner columns"
        assert rows.accessibleName() == "Board inner corner rows"
        assert "inner corners" in cols.accessibleDescription().lower()
        assert "inner corners" in rows.accessibleDescription().lower()

        dialog.show_advanced.setChecked(True)
        app.processEvents()
        view_width = dialog.field("openxr.view_width")
        view_height = dialog.field("openxr.view_height")
        assert view_width.accessibleName() == "Stereo view width"
        assert view_height.accessibleName() == "Stereo view height"
        inference_width = dialog.field("tracking.inference_width")
        inference_height = dialog.field("tracking.inference_height")
        assert inference_width.accessibleName() == "Inference width"
        assert inference_height.accessibleName() == "Inference height"
        phone_width = dialog.field("phone.width")
        phone_height = dialog.field("phone.height")
        assert phone_width.accessibleName() == "Per-eye width"
        assert phone_height.accessibleName() == "Per-eye height"

        assert (
            dialog.calibrate_camera_button.accessibleName()
            == "Calibrate camera"
        )
        assert (
            "wizard"
            in dialog.calibrate_camera_button.accessibleDescription().lower()
        )
        assert (
            dialog.print_calibration_board_button.accessibleName()
            == "Print calibration board"
        )
        assert (
            "chessboard"
            in dialog.print_calibration_board_button.accessibleDescription().lower()
        )
    finally:
        dialog.close()


def test_settings_presets_and_advanced_disclosure(app):
    dialog = _dialog(app)
    try:
        basic = {"camera", "tracking", "phone"}
        assert dialog.current_section == "camera"
        for row, key in enumerate(dialog.section_keys):
            assert dialog.nav_list.isRowHidden(row) is (key not in basic)
        assert dialog._advanced_sections
        assert all(section.isHidden() for section in dialog._advanced_sections)
        assert not dialog.field("openxr.remote_port").isVisibleTo(dialog)

        # Opening an advanced section from a setup action reveals advanced
        # options automatically.
        assert dialog.select_section("OpenXR") is True
        assert dialog.current_section == "openxr"
        assert dialog.show_advanced.isChecked()
        for row, key in enumerate(dialog.section_keys):
            assert not dialog.nav_list.isRowHidden(row)

        dialog.smoothing_preset.setCurrentText("Stable")
        assert dialog.track_smoothing.value() == pytest.approx(1.0)
        assert dialog.track_beta.value() == pytest.approx(0.15)
        assert dialog.track_orientation.value() == pytest.approx(2.0)
        dialog.track_smoothing.setValue(1.7)
        assert dialog.smoothing_preset.currentText() == "Custom"
        dialog.smoothing_preset.setCurrentText("Responsive")
        assert dialog.track_smoothing.value() == pytest.approx(4.0)
        assert dialog.track_beta.value() == pytest.approx(0.4)
        assert dialog.track_orientation.value() == pytest.approx(7.0)

        assert dialog.board_preset.currentText() == "Balanced"
        dialog.board_preset.setCurrentText("Comfort")
        assert dialog.track_marker_process.value() == pytest.approx(0.5)
        assert dialog.track_marker_angular.value() == pytest.approx(1.0)
        assert dialog.track_marker_output.value() == pytest.approx(6.0)
        dialog.track_marker_process.setValue(1.25)
        assert dialog.board_preset.currentText() == "Custom"
        dialog.board_preset.setCurrentText("Responsive")
        assert dialog.board_preset.currentText() == "Responsive"
        assert dialog.track_marker_process.value() == pytest.approx(2.0)
        assert dialog.track_marker_angular.value() == pytest.approx(4.0)
        assert dialog.track_marker_output.value() == pytest.approx(0.0)

        assert all(not section.isHidden() for section in dialog._advanced_sections)
        assert dialog.field("openxr.remote_port").isVisibleTo(dialog)
        dialog.field("openxr.remote_port").setValue(4777)

        dialog.show_advanced.setChecked(False)
        app.processEvents()
        assert all(section.isHidden() for section in dialog._advanced_sections)
        assert dialog.current_section in basic
        assert not dialog.field("openxr.remote_port").isVisibleTo(dialog)
        assert dialog.result_config().openxr.remote_port == 4777
    finally:
        dialog.close()


def test_settings_choices_and_ranges_match_tracking_and_validation(app):
    dialog = _dialog(app)
    try:
        hmd_source = dialog.field("tracking.hmd_source")
        assert [hmd_source.itemText(i) for i in range(hmd_source.count())] == [
            "auto",
            "markers",
            "body",
            "phone",
            "manual",
        ]
        for path in ("tracking.left_source", "tracking.right_source"):
            combo = dialog.field(path)
            assert [
                combo.itemText(i) for i in range(combo.count())
            ] == ["auto", "markers", "hands", "body", "synthetic"]

        error = dialog.field("camera.max_reprojection_error")
        assert error.maximum() == pytest.approx(100.0)
        error.setValue(100.0)
        bitrate = dialog.field("phone.bitrate_mbps")
        assert bitrate.minimum() == pytest.approx(1.0)
        assert bitrate.maximum() == pytest.approx(200.0)
        bitrate.setValue(200.0)

        cfg = dialog.result_config()
        assert cfg.camera.max_reprojection_error == pytest.approx(100.0)
        assert cfg.phone.bitrate_mbps == pytest.approx(200.0)
        assert validate_config(cfg) == []
        assert cfg.camera.max_reprojection_error == pytest.approx(100.0)
        assert cfg.phone.bitrate_mbps == pytest.approx(200.0)
    finally:
        dialog.close()


def test_settings_phone_controls(app):
    dialog = _dialog(app)
    try:
        assert dialog.field("phone.discovery_enabled").isChecked() is True
        assert dialog.field("phone.usb_bridge").isChecked() is True
        assert dialog.field("phone.discovery_port").value() == 39103
        dialog.field("phone.video_enabled").setChecked(False)
        dialog.field("phone.stream_on_launch").setChecked(True)
        dialog.field("phone.camera_enabled").setChecked(False)
        dialog.field("phone.discovery_enabled").setChecked(False)
        dialog.field("phone.usb_bridge").setChecked(False)
        dialog.field("phone.discovery_port").setValue(39112)
        dialog.field("phone.imu_port").setValue(39201)
        dialog.field("phone.video_port").setValue(8865)
        dialog.field("phone.camera_port").setValue(8866)
        cfg = dialog.result_config()
        assert cfg.phone.video_enabled is False
        assert cfg.phone.stream_on_launch is True
        assert cfg.phone.camera_enabled is False
        assert cfg.phone.discovery_enabled is False
        assert cfg.phone.usb_bridge is False
        assert cfg.phone.discovery_port == 39112
        assert cfg.phone.imu_port == 39201
        assert cfg.phone.video_port == 8865
        assert cfg.phone.camera_port == 8866
    finally:
        dialog.close()


@pytest.mark.parametrize(
    "section, button_name, target",
    [
        ("camera", "calibrate_camera_button", "calibrate_camera"),
        ("camera", "print_calibration_board_button", "generate_calibration_board"),
        ("boards", "print_marker_boards_button", "generate_markers"),
        ("phone", "manage_phones_button", "phone"),
        ("phone", "phone_calibration_button", "calibrate_phone_camera"),
        ("driver", "driver_integration_button", "integration"),
        ("openxr", "openxr_integration_button", "integration"),
    ],
)
def test_settings_navigation_links_to_canonical_pages(
    app, section, button_name, target
):
    dialog = _dialog(app, initial_section=section)
    targets: list[str] = []
    dialog.navigation_requested.connect(targets.append)
    try:
        assert dialog.navigation_target is None
        button = getattr(dialog, button_name)
        button.click()
        app.processEvents()
        assert dialog.navigation_target == target
        assert targets == [target]
        assert not dialog.isVisible()
    finally:
        dialog.close()


def test_settings_driver_and_openxr_copy_points_to_integration(app):
    dialog = _dialog(app)
    try:
        assert "driver" not in dialog._built_pages
        assert "openxr" not in dialog._built_pages
        assert dialog.select_section("Driver") is True
        driver_labels = " ".join(
            label.text() for label in dialog.findChildren(QLabel)
        )
        assert dialog.select_section("OpenXR") is True
        labels = " ".join(
            label.text() for label in dialog.findChildren(QLabel)
        )
        for text in (driver_labels, labels):
            assert "Integration page" not in text
            assert "Setup & integration" not in text
            assert "Setup hub" not in text
            assert "with the integration manager." in text
        assert (
            "Install, repair or fully remove it with the integration manager."
            in labels
        )
        assert (
            "Register or remove it with the integration manager." in labels
        )
    finally:
        dialog.close()


def test_settings_opens_lazily_and_keeps_edits_and_baseline(app):
    config = AppConfig()
    config.tracking.marker_process_noise = 1.234
    config.tracking.tracker_roles = ["waist", "chest"]
    config.tracking.boards.hmd.width_m = 0.222
    dialog = _dialog(app, config)
    try:
        assert "camera" in dialog._built_pages
        assert "driver" not in dialog._built_pages
        assert "openxr" not in dialog._built_pages
        assert "tracking" not in dialog._built_pages
        assert "boards" not in dialog._built_pages
        assert "interface" not in dialog._built_pages
        assert not dialog._has_unsaved_changes()

        assert dialog.select_section("Tracking") is True
        assert "tracking" in dialog._built_pages
        assert "boards" not in dialog._built_pages
        # A stored value rounded by the spin box must not look like a pending
        # edit just because its page was built lazily.
        assert not dialog._has_unsaved_changes()
        assert dialog.track_marker_process.value() == pytest.approx(1.23)

        dialog.track_marker_process.setValue(2.0)
        assert dialog._has_unsaved_changes()
        dialog.select_section("Phone")
        dialog.select_section("Tracking")
        assert dialog.track_marker_process.value() == pytest.approx(2.0)

        cfg = dialog.result_config()
        assert cfg.tracking.marker_process_noise == pytest.approx(2.0)
        assert cfg.tracking.tracker_roles == ["waist", "chest"]
        assert cfg.tracking.boards.hmd.width_m == pytest.approx(0.222)

        # Visiting an unbuilt page later loads the original configuration,
        # not another page's pending edits.
        dialog.select_section("Boards")
        assert "boards" in dialog._built_pages
        assert dialog.field("tracking.boards.hmd.width_m").value() == pytest.approx(
            222.0
        )
        assert dialog._has_unsaved_changes()
        assert dialog.result_config().tracking.boards.hmd.width_m == pytest.approx(
            0.222
        )
    finally:
        dialog.close()


def test_settings_direct_entry_point_only_builds_requested_page(app):
    for entry, expected in (
        ("tracking", "tracking"),
        ("Phone", "phone"),
        ("interface", "interface"),
        ("no such section", "camera"),
    ):
        dialog = _dialog(app, initial_section=entry)
        try:
            assert dialog.current_section == expected
            assert dialog._built_pages == {expected}
        finally:
            dialog.close()


def test_settings_lazy_pages_follow_advanced_visibility_and_reset(app):
    config = AppConfig()
    config.tracking.markers_enabled = False
    config.tracking.boards.hmd.width_m = 0.222
    dialog = _dialog(app, config)
    try:
        assert "gamepad" not in dialog._built_pages
        assert dialog.select_section("Tracking") is True
        assert "gamepad" not in dialog._built_pages
        assert dialog.show_advanced.isChecked() is False

        assert dialog.select_section("Gamepad") is True
        assert dialog.show_advanced.isChecked() is True
        assert "gamepad" in dialog._built_pages
        assert "boards" not in dialog._built_pages
        assert dialog.field("gamepad.poll_hz").isVisibleTo(dialog)

        dialog.show_advanced.setChecked(False)
        app.processEvents()
        assert dialog.current_section in {"camera", "tracking", "phone"}
        assert not dialog.field("gamepad.poll_hz").isVisibleTo(dialog)

        # Reset applies to built and unvisited pages alike.
        dialog.reset_button.click()
        app.processEvents()
        assert "boards" not in dialog._built_pages
        assert dialog.select_section("Boards") is True
        assert dialog.show_advanced.isChecked() is True
        assert dialog.field("tracking.boards.hmd.width_m").value() == pytest.approx(
            AppConfig().tracking.boards.hmd.width_m * 1000.0
        )
        assert dialog.result_config() == AppConfig()

        # A page first built while advanced mode is hidden stays hidden until
        # the disclosure is turned back on.
        dialog.show_advanced.setChecked(False)
        app.processEvents()
        assert "interface" not in dialog._built_pages
        hidden_field = dialog.field("ui.preview_width")
        assert "interface" in dialog._built_pages
        interface_page = dialog._page_scrolls["interface"].widget()
        assert not hidden_field.isVisibleTo(interface_page)
        dialog.show_advanced.setChecked(True)
        assert hidden_field.isVisibleTo(interface_page)
    finally:
        dialog.close()


# ---------------------------------------------------------------------------
# Main window shell, navigation and setup checklist
# ---------------------------------------------------------------------------


def _status(**overrides) -> RuntimeStatus:
    status = RuntimeStatus()
    for key, value in overrides.items():
        setattr(status, key, value)
    return status


def test_main_window_shell_navigation_and_menus(app, make_window):
    runtime, window = make_window()
    assert window.windowTitle() == "OpenVR Cardboard"
    assert window.nav_buttons and set(window.nav_buttons) == {
        "preview",
        "phone",
        "diagnostics",
    }
    assert window.nav_buttons["preview"].text() == "Preview"
    assert window.nav_buttons["phone"].text() == "Phone"
    assert window.nav_buttons["diagnostics"].text() == "Diagnostics"
    assert window.current_page == "preview"
    assert window.nav_buttons["preview"].isChecked()
    assert not window.nav_buttons["phone"].isChecked()
    assert not window.nav_buttons["diagnostics"].isChecked()
    assert window.settings_button.text() == "Settings"
    assert window.more_button.text() == "More"
    assert window.diagnostics_page.notes
    assert window.home_page.preview_widget is not None
    assert window.home_page.issue_overlay is not None
    assert window.home_page.issue_rows == {}

    for key in ("phone", "diagnostics", "preview"):
        assert window.select_page(key) is True
        app.processEvents()
        assert window.current_page == key
        assert window.pages.currentWidget() is window._page_widgets[key]
        if key in window.nav_buttons:
            assert window.nav_buttons[key].isChecked()
    assert window.select_page("nope") is False
    assert window.current_page == "preview"

    menu_texts = [
        action.text()
        for action in window.more_menu.actions()
        if not action.isSeparator()
    ]
    assert menu_texts == [
        "Save configuration",
        "About OpenVR Cardboard",
        "Quit",
    ]
    assert window.save_action.text() == "Save configuration"
    assert window.about_action.text() == "About OpenVR Cardboard"
    window.nav_buttons["diagnostics"].click()
    assert window.current_page == "diagnostics"
    window.nav_buttons["phone"].click()
    assert window.current_page == "phone"
    assert window.select_page("tools") is False
    assert window.select_page("overview") is False

    # The top bar reflects tracking state and busy gating.
    window._set_top_buttons_enabled(False)
    assert not window.tracking_button.isEnabled()
    window._set_top_buttons_enabled(True)
    assert window.tracking_button.isEnabled()
    assert window.tracking_button.text() == "Start tracking"
    runtime.tracking._running = True
    window._set_top_buttons_enabled(True)
    assert window.tracking_button.text() == "Stop tracking"
    assert window.home_page.recenter_button.isEnabled()


def test_main_window_keyboard_shortcuts_and_accessibility(app, make_window):
    runtime, window = make_window()
    try:
        assert window.page_shortcut_actions["preview"].shortcut().toString() == "Ctrl+1"
        assert window.page_shortcut_actions["phone"].shortcut().toString() == "Ctrl+2"
        assert window.page_shortcut_actions["diagnostics"].shortcut().toString() == "Ctrl+3"
        assert window.tracking_shortcut_action.shortcut().toString() == "Ctrl+T"
        assert window.recenter_shortcut_action.shortcut().toString() == "Ctrl+R"
        assert window.settings_shortcut_action.shortcut().toString() == "Ctrl+,"
        assert window.about_action.shortcut().toString() == "F1"
        assert window.about_action in window.actions()
        assert window.about_action.shortcutContext() == Qt.ShortcutContext.WindowShortcut
        assert window.recenter_shortcut_action in window.actions()
        assert (
            window.recenter_shortcut_action.shortcutContext()
            == Qt.ShortcutContext.WindowShortcut
        )
        assert window.save_action in window.actions()
        assert window._quit_action in window.actions()
        assert "(Ctrl+R)" in window.home_page.recenter_button.toolTip()
        assert "(Ctrl+R)" in window.phone_page.recenter_button.toolTip()

        assert window.nav_buttons["preview"].toolTip() == "Show the preview page (Ctrl+1)"
        assert window.nav_buttons["phone"].accessibleName() == "Phone page"
        assert window.nav_buttons["diagnostics"].accessibleName() == "Diagnostics page"
        assert window.tracking_button.accessibleName() == "Toggle camera tracking"
        assert "(Ctrl+T)" in window.tracking_button.accessibleDescription()
        assert window.settings_button.accessibleName() == "Open settings"
        assert "(Ctrl+,)" in window.settings_button.accessibleDescription()
        assert (
            window.driver_pill.accessibleName()
            == f"SteamVR driver status: {window.driver_pill.text()}"
        )
        assert (
            "driver link"
            in window.driver_pill.accessibleDescription().lower()
        )
        assert (
            window.tracking_pill.accessibleName()
            == f"Camera tracking status: {window.tracking_pill.text()}"
        )
        assert (
            "tracking pipeline"
            in window.tracking_pill.accessibleDescription().lower()
        )
        assert window.more_button.accessibleName() == "More actions"
        assert (
            "saving configuration"
            in window.more_button.accessibleDescription().lower()
        )
        assert (
            window.home_page.minimize_button.accessibleName()
            == "Minimize warnings"
        )
        assert window.home_page.recenter_button.accessibleName() == "Recenter view"
        assert "Ctrl+R" in window.home_page.recenter_button.accessibleDescription()
        assert window.phone_page.recenter_button.accessibleName() == "Recenter view"
        assert "Ctrl+R" in window.phone_page.recenter_button.accessibleDescription()
        assert (
            window.phone_page.video_button.accessibleName()
            == "Start or stop phone video"
        )
        assert (
            "streaming phone video"
            in window.phone_page.video_button.accessibleDescription()
        )
        assert window.phone_page.guide_button.accessibleName() == "Open pairing guide"
        assert (
            window.phone_page.settings_button.accessibleName()
            == "Open phone settings"
        )
        assert (
            window.phone_page.forget_button.accessibleName()
            == "Forget paired phones"
        )
        assert window.diagnostics_page.log_view.accessibleName() == "Activity log"
        assert (
            window.diagnostics_page.video_button.accessibleName()
            == "Start or stop phone video"
        )
        assert (
            window.diagnostics_page.copy_button.accessibleName()
            == "Copy diagnostics"
        )
        assert (
            "clipboard"
            in window.diagnostics_page.copy_button.accessibleDescription()
        )
        assert "(Ctrl+T)" in window.tracking_button.toolTip()
        assert "(Ctrl+,)" in window.settings_button.toolTip()

        for key in ("phone", "diagnostics", "preview"):
            window.page_shortcut_actions[key].trigger()
            app.processEvents()
            assert window.current_page == key
            assert window.nav_buttons[key].isChecked()

        recenter_count = runtime.state.recenter_count
        window.recenter_shortcut_action.trigger()
        app.processEvents()
        assert runtime.state.recenter_count == recenter_count + 1
        assert "Recentered" in window.statusBar().currentMessage()

        window._set_busy(True)
        assert all(not action.isEnabled() for action in window._shortcut_actions)
        window._set_busy(False)
        assert all(action.isEnabled() for action in window._shortcut_actions)
    finally:
        window.close()


def test_preview_updates_pause_while_window_is_hidden_or_minimized(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        runtime.state.set_preview(image, 1.0)
        calls: list[int] = []
        original = window.home_page.update_preview

        def record_update(image_arg, sequence, **kwargs):
            calls.append(sequence)
            return original(image_arg, sequence, **kwargs)

        monkeypatch.setattr(window.home_page, "update_preview", record_update)
        calls.clear()
        window.hide()
        app.processEvents()
        assert not window.isVisible()
        window._refresh_preview()
        assert calls == []
        window.show()
        app.processEvents()
        assert window.isVisible()
        assert calls, "showing the window should refresh the latest preview"
        calls.clear()

        monkeypatch.setattr(window, "isMinimized", lambda: True)
        window._refresh_preview()
        assert calls == []
    finally:
        window.close()


def test_preview_status_skips_unchanged_badge_info_and_placeholder_layouts(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        preview = window.home_page.preview_widget
        layout_calls: list[bool] = []
        original_layout = preview._layout_overlays

        def record_layout():
            layout_calls.append(True)
            return original_layout()

        monkeypatch.setattr(preview, "_layout_overlays", record_layout)
        preview.clear_frame()
        preview.set_placeholder("Tracking paused", "Press Start tracking")
        preview.set_badge("PAUSED", "muted")
        preview.set_info("")
        app.processEvents()
        layout_calls.clear()

        preview.set_placeholder("Tracking paused", "Press Start tracking")
        preview.set_badge("PAUSED", "muted")
        preview.set_info("")
        preview.clear_frame()
        app.processEvents()
        assert layout_calls == []

        preview.set_badge("LIVE", "ok")
        assert layout_calls == [True]
        layout_calls.clear()
        preview.set_info("1920×1080 · 30 fps")
        assert layout_calls == [True]
        layout_calls.clear()
        preview.set_info("1920×1080 · 30 fps")
        assert layout_calls == []
    finally:
        window.close()


def test_preview_surfaces_accessible_status_description(app):
    preview = PreviewWidget()
    try:
        assert preview._image.accessibleName() == "Camera preview"
        assert preview._image.accessibleDescription() == ""
        preview.set_placeholder("Tracking paused", "Press Start tracking")
        preview.set_badge("PAUSED", "muted")
        assert (
            preview._image.accessibleDescription()
            == "PAUSED. Tracking paused. Press Start tracking"
        )
        preview.set_info("1280×720 · 30 fps")
        assert (
            preview._image.accessibleDescription()
            == "PAUSED. 1280×720 · 30 fps. Tracking paused. Press Start tracking"
        )
        image = QImage(6, 4, QImage.Format.Format_RGB32)
        image.fill(QColor("black"))
        preview.set_frame(image)
        assert (
            preview._image.accessibleDescription()
            == "PAUSED. 1280×720 · 30 fps"
        )
        preview.set_badge("LIVE", "ok")
        assert (
            preview._image.accessibleDescription()
            == "LIVE. 1280×720 · 30 fps"
        )
        preview.clear_frame()
        assert (
            preview._image.accessibleDescription()
            == "LIVE. 1280×720 · 30 fps"
        )
    finally:
        preview.close()


def test_preview_overlays_reposition_while_widget_is_hidden(app):
    preview = PreviewWidget()
    preview.resize(420, 300)
    assert preview.isHidden()
    preview.set_badge("LIVE", "ok")
    preview.set_info("1920×1080 · 60 fps")
    width = preview._image.width()
    assert (preview._badge.x(), preview._badge.y()) == (12, 12)
    assert preview._info.x() == max(12, width - preview._info.width() - 12)
    assert preview._info.y() == 12

    preview.show()
    app.processEvents()
    preview.hide()
    app.processEvents()
    assert not preview.isVisible()
    preview.set_badge("HIDDEN", "warn")
    preview.set_info("updated info")
    width = preview._image.width()
    assert (preview._badge.x(), preview._badge.y()) == (12, 12)
    assert preview._info.x() == max(12, width - preview._info.width() - 12)
    assert preview._info.y() == 12


def test_preview_issue_overlay_reuses_rows_for_unchanged_reports(
    app, make_window, monkeypatch
):
    camera = SetupItem(
        id="camera",
        title="Camera",
        state="bad",
        summary="No camera detected",
        guidance="Check the cable or pick another device.",
        action="settings_camera",
        action_label="Camera settings…",
    )
    integration = SetupItem(
        id="integration",
        title="SteamVR integration",
        state="warn",
        summary="Driver not installed",
        guidance="Open the integration manager to install it.",
        action="open_integration",
        action_label="Set up integration…",
    )
    report = SetupReport(items=(camera, integration), next_item=camera)
    runtime, window = make_window(setup_report=report)
    home = window.home_page
    row = home.issue_rows["camera"]
    layout_calls: list[bool] = []
    original_layout = home.preview_widget.layout_overlays

    def record_layout():
        layout_calls.append(True)
        return original_layout()

    monkeypatch.setattr(home.preview_widget, "layout_overlays", record_layout)
    home.set_setup_report(SetupReport(items=(camera, integration), next_item=camera))
    app.processEvents()
    assert home.issue_rows["camera"] is row
    assert home._issue_layout.itemAt(0).widget() is row
    assert layout_calls == []

    changed_camera = SetupItem(
        id="camera",
        title="Camera",
        state="bad",
        summary="Camera busy",
        guidance="Close the other application using it.",
        action="settings_camera",
        action_label="Camera settings…",
    )
    home.set_setup_report(
        SetupReport(items=(changed_camera, integration), next_item=changed_camera)
    )
    app.processEvents()
    assert home.issue_rows["camera"] is row
    assert "Camera busy" in row.summary_label.text()
    assert home._issue_layout.itemAt(0).widget() is row
    assert layout_calls == [True]


def test_phone_page_forgets_paired_phones(app, make_window, monkeypatch):
    runtime, window = make_window()
    runtime.pairing_store.add_peer("phone-1", "Test Phone", "token-1")
    window._refresh()
    assert window.phone_page.forget_button.isEnabled()
    assert "(1)" in window.phone_page.forget_button.text()
    questions: list[tuple] = []
    answer = {"value": QMessageBox.StandardButton.No}
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (questions.append(args), answer["value"])[1],
    )
    window.phone_page.forget_button.click()
    app.processEvents()
    assert runtime.pairing_store.count() == 1
    assert window.phone_page.forget_button.isEnabled()

    answer["value"] = QMessageBox.StandardButton.Yes
    window.phone_page.forget_button.click()
    app.processEvents()
    assert runtime.pairing_store.count() == 0
    assert not window.phone_page.forget_button.isEnabled()
    assert questions
    assert "Forgot 1 paired phone(s)" in window.statusBar().currentMessage()


def test_phone_page_refreshes_empty_paired_state(app, make_window):
    _runtime, window = make_window()
    phone = window.phone_page
    phone.set_busy(True)
    assert not phone.forget_button.isEnabled()
    window._refresh()
    assert "No phones are paired yet." in phone.paired_detail.text()
    assert phone.forget_button.text() == "Forget paired phones"
    assert not phone.forget_button.isEnabled()


def test_phone_page_paired_controls_expose_current_count(app, make_window):
    runtime, window = make_window()
    phone = window.phone_page
    window._refresh()
    assert phone.forget_button.accessibleName() == "Forget paired phones"
    assert phone.forget_button.accessibleDescription() == (
        "Remove all phones remembered for automatic pairing"
    )
    runtime.pairing_store.add_peer("phone-1", "Test Phone", "token-1")
    window._refresh()
    assert phone.forget_button.accessibleName() == "Forget paired phones (1)"
    assert "(1)" in phone.forget_button.accessibleDescription()
    runtime.pairing_store.add_peer("phone-2", "Second Phone", "token-2")
    window._refresh()
    assert phone.forget_button.accessibleName() == "Forget paired phones (2)"
    assert "(2)" in phone.forget_button.accessibleDescription()


def test_home_page_preview_downscales_to_configured_width(app):
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    scaled = _numpy_to_qimage(image, max_width=80)
    assert scaled is not None
    assert (scaled.width(), scaled.height()) == (80, 60)
    unscaled = _numpy_to_qimage(image, max_width=200)
    assert unscaled is not None
    assert (unscaled.width(), unscaled.height()) == (160, 120)
    gray = np.zeros((30, 40), dtype=np.uint8)
    gray_scaled = _numpy_to_qimage(gray, max_width=20)
    assert gray_scaled is not None
    assert (gray_scaled.width(), gray_scaled.height()) == (20, 15)
    for max_width in (0, -1, -80):
        unscaled_bgr = _numpy_to_qimage(image, max_width=max_width)
        assert unscaled_bgr is not None
        assert (unscaled_bgr.width(), unscaled_bgr.height()) == (160, 120)
        unscaled_gray = _numpy_to_qimage(gray, max_width=max_width)
        assert unscaled_gray is not None
        assert (unscaled_gray.width(), unscaled_gray.height()) == (40, 30)


def test_numpy_to_qimage_rejects_empty_frames(app):
    assert _numpy_to_qimage(np.zeros((0, 6, 3), dtype=np.uint8)) is None
    assert _numpy_to_qimage(np.zeros((6, 0, 3), dtype=np.uint8)) is None
    assert _numpy_to_qimage(np.zeros((0, 6), dtype=np.uint8)) is None
    assert _numpy_to_qimage(np.zeros((6, 0), dtype=np.uint8)) is None
    assert _numpy_to_qimage(np.zeros((0, 6, 4), dtype=np.uint8)) is None
    assert _numpy_to_qimage(np.zeros((6, 0, 4), dtype=np.uint8)) is None


def test_numpy_to_qimage_wraps_native_bgra_and_keeps_buffer_alive(app):
    buffer = np.zeros((4, 6, 4), dtype=np.uint8)
    buffer[..., 0] = 11
    buffer[..., 1] = 22
    buffer[..., 2] = 33
    buffer[..., 3] = 255
    owner = weakref.ref(buffer)
    image = _numpy_to_qimage(buffer, copy=False)
    assert image is not None
    assert image.format() == QImage.Format.Format_RGB32
    del buffer
    import gc

    gc.collect()
    assert owner() is not None
    color = image.pixelColor(2, 1)
    assert (color.red(), color.green(), color.blue()) == (33, 22, 11)
    scaled = _numpy_to_qimage(owner(), max_width=3)
    assert scaled is not None
    assert (scaled.width(), scaled.height()) == (3, 2)


def test_preview_widget_treats_empty_frames_as_cleared(app):
    preview = PreviewWidget()
    image = QImage(8, 6, QImage.Format.Format_RGB888)
    image.fill(0)
    preview.set_frame(image)
    assert preview.has_frame()
    preview.set_frame(QImage())
    assert not preview.has_frame()


def test_preview_canvas_paints_theme_background_and_bgra_surface(app):
    theme.apply_theme(app, True)
    preview = PreviewWidget()
    preview.resize(240, 160)
    preview.show()
    app.processEvents()
    background = theme.color("preview_bg").lower()
    corner = preview._image.grab().toImage().pixelColor(0, 0)
    assert corner.name().lower() == background

    surface = np.zeros((90, 160, 4), dtype=np.uint8)
    surface[..., 0] = 10
    surface[..., 1] = 20
    surface[..., 2] = 30
    surface[..., 3] = 255
    image = _numpy_to_qimage(surface, copy=False)
    assert image is not None
    preview.set_frame(image)
    app.processEvents()
    rendered = preview._image.grab().toImage()
    target = preview._image._target
    center = rendered.pixelColor(int(target.center().x()), int(target.center().y()))
    assert (center.red(), center.green(), center.blue()) == (30, 20, 10)
    corner = rendered.pixelColor(0, 0)
    assert corner.name().lower() == background
    preview.close()


def test_preview_canvas_clears_letterbox_bars_when_frame_aspect_changes(app):
    theme.apply_theme(app, True)
    preview = PreviewWidget()
    preview.resize(240, 160)
    preview.show()
    app.processEvents()
    background = theme.color("preview_bg").lower()

    # Prime with a square frame that fills the full canvas height, then switch
    # to an ultrawide frame so stale pixels would show in the new top/bottom
    # bars if the letterbox area were not repainted.
    square = QImage(200, 200, QImage.Format.Format_RGB32)
    square.fill(QColor(0, 255, 255))
    preview.set_frame(square)
    app.processEvents()
    preview._image.grab()

    landscape = QImage(300, 80, QImage.Format.Format_RGB32)
    landscape.fill(QColor(0, 255, 0))
    preview.set_frame(landscape)
    app.processEvents()
    rendered = preview._image.grab().toImage()
    target = preview._image._target
    assert target.top() > 1.0
    above = rendered.pixelColor(int(target.center().x()), 0)
    assert above.name().lower() == background
    center = rendered.pixelColor(int(target.center().x()), int(target.center().y()))
    assert (center.red(), center.green(), center.blue()) == (0, 255, 0)

    # A tall frame in the wide canvas must repaint the side bars too.
    preview.set_frame(square)
    app.processEvents()
    preview._image.grab()
    portrait = QImage(80, 300, QImage.Format.Format_RGB32)
    portrait.fill(QColor(255, 0, 255))
    preview.set_frame(portrait)
    app.processEvents()
    rendered = preview._image.grab().toImage()
    target = preview._image._target
    assert target.left() > 1.0
    side = rendered.pixelColor(0, int(target.center().y()))
    assert side.name().lower() == background
    center = rendered.pixelColor(int(target.center().x()), int(target.center().y()))
    assert (center.red(), center.green(), center.blue()) == (255, 0, 255)
    preview.close()


def test_preview_canvas_keeps_background_under_translucent_frames(app):
    theme.apply_theme(app, True)
    preview = PreviewWidget()
    preview.resize(240, 160)
    preview.show()
    app.processEvents()
    background = theme.color("preview_bg").lower()

    opaque = QImage(160, 90, QImage.Format.Format_RGB32)
    opaque.fill(QColor(255, 255, 255))
    preview.set_frame(opaque)
    app.processEvents()
    preview._image.grab()

    # Fully transparent ARGB32 frames must still expose preview_bg rather
    # than the previous opaque frame.
    transparent = QImage(160, 90, QImage.Format.Format_ARGB32)
    transparent.fill(QColor(255, 255, 255, 0))
    preview.set_frame(transparent)
    app.processEvents()
    rendered = preview._image.grab().toImage()
    target = preview._image._target
    center = rendered.pixelColor(int(target.center().x()), int(target.center().y()))
    assert center.name().lower() == background
    preview.close()


def test_preview_widget_skips_vector_overlay_when_baked(app):
    preview = PreviewWidget()
    preview.resize(240, 160)
    preview.show()
    app.processEvents()
    surface = np.zeros((90, 160, 4), dtype=np.uint8)
    surface[..., 0] = 200
    surface[..., 3] = 255
    image = _numpy_to_qimage(surface, copy=False)
    assert image is not None
    scene = OverlayScene(
        width=160,
        height=90,
        ops=[LineOp((0.0, 45.0), (160.0, 45.0), (0, 0, 255), 10)],
    )

    preview.set_frame(image, scene)
    app.processEvents()
    target = preview._image._target
    center_x = int(target.center().x())
    center_y = int(target.center().y())
    painted = preview._image.grab().toImage().pixelColor(center_x, center_y)
    assert painted.red() > 180

    # When the pipeline has already baked the same overlay into the surface,
    # the canvas keeps the scene for source geometry but does not double-paint.
    preview.set_frame(image, scene, overlay_baked=True)
    app.processEvents()
    assert preview._image._scene is scene
    baked = preview._image.grab().toImage().pixelColor(center_x, center_y)
    assert (baked.red(), baked.green(), baked.blue()) == (0, 0, 200)
    preview.close()


def test_preview_widget_reports_fitted_surface_size_once(app):
    preview = PreviewWidget()
    preview.resize(640, 360)
    preview.show()
    app.processEvents()
    sizes: list[tuple[int, int]] = []
    preview.surface_resized.connect(lambda width, height: sizes.append((width, height)))
    image = QImage(1280, 720, QImage.Format.Format_RGB32)
    image.fill(0)
    scene = OverlayScene(width=1280, height=720)
    preview.set_frame(image, scene)
    app.processEvents()
    assert sizes
    assert sizes[-1] == preview._surface_size
    assert sizes[-1][0] <= preview._image.width()
    assert sizes[-1][1] <= preview._image.height()
    count = len(sizes)
    preview.set_frame(image, scene)
    app.processEvents()
    assert len(sizes) == count

    # A different source aspect ratio changes the fitted rectangle.
    preview.set_frame(image, OverlayScene(width=720, height=1280))
    app.processEvents()
    assert len(sizes) == count + 1
    assert sizes[-1] == preview._surface_size
    assert sizes[-1][0] < sizes[-1][1]
    preview.close()


def test_home_page_clears_stale_preview_on_empty_frame(app, make_window):
    runtime, window = make_window()
    try:
        home = window.home_page
        home.update_preview(np.zeros((8, 6, 3), dtype=np.uint8), 1)
        assert home.preview_widget.has_frame()
        home.update_preview(np.zeros((0, 6, 3), dtype=np.uint8), 2)
        assert not home.preview_widget.has_frame()
    finally:
        window.close()


@pytest.mark.parametrize("channels", [3, 4, 1])
def test_numpy_to_qimage_copy_false_detaches_converted_buffers(
    app, monkeypatch, channels
):
    from openvrcardboard.ui import home_page as home_page_module

    if channels == 3:
        source = np.empty((8, 6, 3), dtype=np.uint8)
        source[..., 0] = 11
        source[..., 1] = 22
        source[..., 2] = 33
        view = source[:, ::2, :]
        expected = (3, 8)
    elif channels == 4:
        source = np.empty((8, 6, 4), dtype=np.uint8)
        source[..., 0] = 11
        source[..., 1] = 22
        source[..., 2] = 33
        source[..., 3] = 255
        view = source[:, ::2, :]
        expected = (3, 8)
    else:
        source = np.full((8, 6), 17, dtype=np.uint8)
        view = source[:, ::2]
        expected = (3, 8)

    original_ascontiguousarray = np.ascontiguousarray
    converted: list[np.ndarray] = []

    def track_conversion(value, *args, **kwargs):
        result = original_ascontiguousarray(value, *args, **kwargs)
        converted.append(result)
        return result

    monkeypatch.setattr(
        home_page_module.np, "ascontiguousarray", track_conversion
    )
    image = _numpy_to_qimage(view, copy=False)
    assert image is not None
    assert (image.width(), image.height()) == expected
    color = image.pixelColor(0, 0)
    if channels in (3, 4):
        assert (color.red(), color.green(), color.blue()) == (33, 22, 11)
    else:
        assert (color.red(), color.green(), color.blue()) == (17, 17, 17)

    assert converted
    for buffer in converted:
        buffer.fill(255)
    color = image.pixelColor(0, 0)
    if channels in (3, 4):
        assert (color.red(), color.green(), color.blue()) == (33, 22, 11)
    else:
        assert (color.red(), color.green(), color.blue()) == (17, 17, 17)


def test_main_window_preview_timer_follows_preview_config(
    app, make_window, monkeypatch
):
    config = AppConfig()
    config.ui.preview_fps = 10
    config.ui.preview_width = 240
    runtime, window = make_window(config=config)
    try:
        assert window._preview_timer.isActive()
        assert window._preview_timer.interval() == 100
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        monkeypatch.setattr(
            runtime.state,
            "preview_bundle",
            lambda: (image, image, None, 0.0, 3),
        )
        calls: list[tuple] = []
        original = window.home_page.update_preview

        def record_update(image_arg, sequence, **kwargs):
            calls.append((image_arg.shape, sequence, kwargs.get("max_width")))
            return original(image_arg, sequence, **kwargs)

        monkeypatch.setattr(window.home_page, "update_preview", record_update)
        window.select_page("phone")
        window._refresh_preview()
        assert calls == []
        window.select_page("preview")
        assert calls
        assert calls[-1] == ((4, 6, 3), 3, 240)
    finally:
        window.close()


def test_main_window_forwards_baked_overlay_metadata(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        full = np.zeros((120, 160, 3), dtype=np.uint8)
        display = np.zeros((60, 80, 4), dtype=np.uint8)
        scene = OverlayScene(
            width=160,
            height=120,
            ops=[LineOp((0.0, 0.0), (160.0, 120.0), (0, 255, 0), 2)],
        )
        runtime.state.set_preview(
            full,
            1.0,
            scene=scene,
            display_image=display,
            overlays_baked=True,
        )
        calls: list[dict] = []
        original = window.home_page.update_preview

        def record_update(image_arg, sequence, **kwargs):
            calls.append(kwargs)
            return original(image_arg, sequence, **kwargs)

        monkeypatch.setattr(window.home_page, "update_preview", record_update)
        window.select_page("preview")
        # The paused runtime status clears the placeholder frame during page
        # refresh; force the published sequence to repaint once it is live.
        window.home_page._last_preview_sequence = -1
        calls.clear()
        window._refresh_preview()
        assert len(calls) == 1
        assert calls[0]["overlay_baked"] is True
        assert calls[0]["scene"] is scene
        assert window.home_page.preview_widget._overlay_baked is True
    finally:
        window.close()


def test_main_window_preview_uses_prescaled_display_image(
    app, make_window, monkeypatch
):
    config = AppConfig()
    config.ui.preview_width = 240
    runtime, window = make_window(config=config)
    try:
        full = np.zeros((120, 160, 3), dtype=np.uint8)
        display = np.zeros((60, 80, 3), dtype=np.uint8)
        scene = OverlayScene(width=160, height=120)
        runtime.state.set_preview(full, 1.0, scene=scene, display_image=display)
        calls: list[tuple] = []
        original = window.home_page.update_preview

        def record_update(image_arg, sequence, **kwargs):
            calls.append(
                (
                    image_arg,
                    sequence,
                    kwargs.get("max_width"),
                    kwargs.get("scene"),
                    kwargs.get("overlay_baked"),
                )
            )
            return original(image_arg, sequence, **kwargs)

        monkeypatch.setattr(window.home_page, "update_preview", record_update)
        window.select_page("preview")
        calls.clear()
        window._refresh_preview()
        assert len(calls) == 1
        image_arg, sequence, max_width, scene_arg, overlay_baked = calls[-1]
        assert image_arg is display
        assert sequence == runtime.state.preview()[2]
        assert max_width == 240
        assert scene_arg is scene
        assert overlay_baked is False
        assert (
            runtime.state.preview_target()
            == window.home_page.preview_widget._surface_size
        )
    finally:
        window.close()


def test_main_window_preview_falls_back_to_full_frame_without_display(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        full = np.zeros((60, 80, 3), dtype=np.uint8)
        runtime.state.set_preview(full, 1.0)
        calls: list[object] = []
        original = window.home_page.update_preview

        def record_update(image_arg, sequence, **kwargs):
            calls.append(image_arg)
            return original(image_arg, sequence, **kwargs)

        monkeypatch.setattr(window.home_page, "update_preview", record_update)
        window.select_page("preview")
        calls.clear()
        window._refresh_preview()
        assert calls == [full]
    finally:
        window.close()


def test_main_window_preview_timer_stops_off_preview_and_while_hidden(
    app, make_window
):
    config = AppConfig()
    config.ui.preview_fps = 10
    runtime, window = make_window(config=config)
    try:
        assert window.current_page == "preview"
        assert window.isVisible()
        assert window._preview_timer.isActive()
        assert runtime.state.preview_enabled

        # Leaving the preview page stops the 10 Hz timer entirely instead of
        # waking the event loop only to return from _refresh_preview, and lets
        # the tracking pipeline skip preview mirroring/overlay work.
        window.select_page("phone")
        assert not window._preview_timer.isActive()
        assert not runtime.state.preview_enabled
        window.select_page("diagnostics")
        assert not window._preview_timer.isActive()
        assert not runtime.state.preview_enabled

        # Returning to preview restarts at the configured cadence.
        window.select_page("preview")
        assert window._preview_timer.isActive()
        assert window._preview_timer.interval() == 100
        assert runtime.state.preview_enabled

        # Hiding the window also suspends polling; showing resumes it.
        window.hide()
        app.processEvents()
        assert not window._preview_timer.isActive()
        assert not runtime.state.preview_enabled
        window.show()
        app.processEvents()
        assert window._preview_timer.isActive()
        assert runtime.state.preview_enabled

        # Reconfiguring FPS while off the preview page must not revive the timer.
        window.select_page("phone")
        runtime.config.ui.preview_fps = 20
        window._configure_preview_timer()
        assert not window._preview_timer.isActive()
        assert window._preview_timer.interval() == 50
        assert not runtime.state.preview_enabled
    finally:
        window.close()


def test_main_window_builds_secondary_pages_on_first_use(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        assert set(window._page_widgets) == {"preview"}
        assert window.pages.count() == 1

        window._append_diagnostics_log("pending event")
        window._set_busy(True)
        status = _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=time.monotonic() + 60.0,
            phone_rate_hz=72.0,
            phone_accurate=True,
            notes=["runtime ready"],
        )
        tracking = {"running": False, "camera": {}, "phone_camera": {}}
        monkeypatch.setattr(runtime, "status", lambda: status)
        monkeypatch.setattr(runtime, "tracking_status", lambda: tracking)
        window._refresh()
        assert set(window._page_widgets) == {"preview"}

        phone = window.phone_page
        assert set(window._page_widgets) == {"preview", "phone"}
        assert window.pages.count() == 2
        assert phone.link_pill.text() == "Connected"
        assert not phone.video_button.isEnabled()
        assert window.current_page == "preview"

        assert window.select_page("diagnostics") is True
        assert set(window._page_widgets) == {
            "preview",
            "phone",
            "diagnostics",
        }
        diagnostics = window.diagnostics_page
        assert window.pages.currentWidget() is diagnostics
        assert "pending event" in diagnostics.log_view.toPlainText()
        assert "runtime ready" in diagnostics.log_view.toPlainText()
        assert not diagnostics.copy_button.isEnabled()

        window._set_busy(False)
        assert phone.video_button.isEnabled()
        assert diagnostics.copy_button.isEnabled()
    finally:
        window.close()


def test_main_window_benchmark_reports_finite_metrics():
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "benchmark_main_window.py"
    )
    assert script.is_file()
    spec = importlib.util.spec_from_file_location("_benchmark_main_window", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_benchmark(repeats=1)
    assert result["repeats"] == 1
    assert isinstance(result["widgets_at_start"], int)
    assert result["widgets_at_start"] > 0
    for key in (
        "construct_us",
        "open_us",
        "first_visit_phone_us",
        "first_visit_diagnostics_us",
        "full_visit_us",
    ):
        assert isinstance(result[key], float)
        assert math.isfinite(result[key])
        assert result[key] > 0.0


def test_main_window_status_timer_updates_only_visible_page(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        counts = {"preview": 0, "phone": 0, "diagnostics": 0}
        pages = {
            "preview": window.home_page,
            "phone": window.phone_page,
            "diagnostics": window.diagnostics_page,
        }
        for key, page in pages.items():
            original = page.update_status

            def record(*args, _key=key, _original=original, **kwargs):
                counts[_key] += 1
                return _original(*args, **kwargs)

            monkeypatch.setattr(page, "update_status", record)

        window.select_page("phone")
        counts.update(preview=0, phone=0, diagnostics=0)
        window._timer.timeout.emit()
        assert counts == {"preview": 0, "phone": 1, "diagnostics": 0}

        # Direct _refresh() remains the full refresh used after startup and
        # explicit actions, so hidden pages are still brought up to date.
        window._refresh()
        assert counts == {"preview": 1, "phone": 2, "diagnostics": 1}

        # Navigating back to a page catches it up immediately instead of
        # waiting up to one status timer interval.
        counts.update(preview=0, phone=0, diagnostics=0)
        window.select_page("diagnostics")
        assert counts["diagnostics"] == 1
        assert counts["preview"] == 0
        assert counts["phone"] == 0
    finally:
        window.close()


def test_main_window_setup_timer_only_refreshes_preview_page(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        calls: list[dict] = []
        original = runtime.setup_report

        def record(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(runtime, "setup_report", record)
        window.select_page("phone")
        calls.clear()
        window._setup_timer.timeout.emit()
        assert calls == []

        window.select_page("preview")
        calls.clear()
        window._setup_timer.timeout.emit()
        assert len(calls) == 1
    finally:
        window.close()


def test_main_window_background_timers_pause_when_hidden_or_minimized(
    app, make_window, monkeypatch
):
    _runtime, window = make_window()
    try:
        assert window._timer.isActive()
        assert window._setup_timer.isActive()
        window.hide()
        app.processEvents()
        assert not window._timer.isActive()
        assert not window._setup_timer.isActive()
        window.show()
        app.processEvents()
        assert window._timer.isActive()
        assert window._setup_timer.isActive()

        event = QEvent(QEvent.Type.WindowStateChange)
        monkeypatch.setattr(window, "isMinimized", lambda: True)
        QApplication.sendEvent(window, event)
        assert not window._timer.isActive()
        assert not window._setup_timer.isActive()
        monkeypatch.setattr(window, "isMinimized", lambda: False)
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowStateChange))
        assert window._timer.isActive()
        assert window._setup_timer.isActive()
    finally:
        window.close()


def test_main_window_preview_publications_skip_wakeups_off_preview(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        published: list[bool] = []
        window.preview_updated.connect(lambda: published.append(True))
        window.select_page("phone")

        worker = threading.Thread(
            target=runtime.state.set_preview, args=(image, 1.0)
        )
        worker.start()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        app.processEvents()
        assert published == []
        assert not window._preview_updates_enabled

        # Returning to the preview page still shows the newest publication
        # immediately, without relying on a queued wake-up that was skipped.
        calls: list[int] = []
        original = window.home_page.update_preview

        def record_update(image_arg, sequence, **kwargs):
            calls.append(sequence)
            return original(image_arg, sequence, **kwargs)

        monkeypatch.setattr(window.home_page, "update_preview", record_update)
        window.select_page("preview")
        assert calls[-1] == runtime.state.preview_bundle()[4]
        assert window._preview_updates_enabled

        # Hiding the window suppresses queued wake-ups as well.
        published.clear()
        window.hide()
        app.processEvents()
        worker = threading.Thread(
            target=runtime.state.set_preview, args=(image, 2.0)
        )
        worker.start()
        worker.join(timeout=2.0)
        app.processEvents()
        assert published == []
        assert not window._preview_updates_enabled
    finally:
        window.close()


def test_main_window_preview_uses_one_atomic_state_read(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        full = np.zeros((120, 160, 3), dtype=np.uint8)
        display = np.zeros((60, 80, 3), dtype=np.uint8)
        scene = OverlayScene(width=160, height=120)
        runtime.state.set_preview(
            full, 1.0, scene=scene, display_image=display
        )
        calls: list[tuple] = []

        def bundle():
            calls.append(("bundle",))
            return full, display, scene, 1.0, 7

        monkeypatch.setattr(runtime.state, "preview_bundle", bundle)
        monkeypatch.setattr(
            runtime.state,
            "preview",
            lambda: (_ for _ in ()).throw(
                AssertionError("split preview reader should not be used")
            ),
        )
        monkeypatch.setattr(
            runtime.state,
            "preview_display",
            lambda: (_ for _ in ()).throw(
                AssertionError("split display reader should not be used")
            ),
        )
        monkeypatch.setattr(
            runtime.state,
            "preview_scene",
            lambda: (_ for _ in ()).throw(
                AssertionError("split scene reader should not be used")
            ),
        )
        window._refresh_preview()
        assert calls == [("bundle",)]
        assert window.home_page.preview_widget._scene is scene
    finally:
        window.close()


def test_main_window_preview_publication_wakes_ui_without_poll_wait(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    window.select_page("preview")
    # Stop the periodic refresh timer so only publication wake-ups are tested;
    # a timer tick arriving during the joins below would refresh a second time.
    window._preview_timer.stop()
    app.processEvents()
    calls: list[int] = []
    original = window.home_page.update_preview

    def record_update(image_arg, sequence, **kwargs):
        calls.append(sequence)
        return original(image_arg, sequence, **kwargs)

    monkeypatch.setattr(window.home_page, "update_preview", record_update)
    try:
        listener = window._notify_preview_threadsafe
        assert listener in runtime.state._preview_listeners
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        worker = threading.Thread(target=runtime.state.set_preview, args=(image,))
        worker.start()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        app.processEvents()
        assert len(calls) == 1
        assert calls[0] == runtime.state.preview()[2]

        # Several publications before the event loop runs coalesce into a
        # single queued wake-up; the refresh still reads the newest frame.
        calls.clear()
        workers = [
            threading.Thread(target=runtime.state.set_preview, args=(image,))
            for _ in range(4)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=2.0)
        app.processEvents()
        assert len(calls) == 1
        assert calls[0] == runtime.state.preview()[2]
    finally:
        window.close()
    assert listener not in runtime.state._preview_listeners


def test_main_window_preview_overlays_warnings_and_dispatches_actions(
    app, make_window, monkeypatch
):
    items = (
        SetupItem(
            id="camera",
            title="Camera",
            state="bad",
            summary="No camera detected",
            guidance="Check the cable or pick another device.",
            action="settings_camera",
            action_label="Camera settings…",
        ),
        SetupItem(
            id="calibration",
            title="Camera calibration",
            state="ok",
            summary="Using camera_calibration.json",
            action="calibrate_camera",
            action_label="Recalibrate…",
        ),
        SetupItem(
            id="integration",
            title="SteamVR integration",
            state="warn",
            summary="Driver not installed",
            guidance="Open the integration manager to install it.",
            action="open_integration",
            action_label="Set up integration…",
        ),
    )
    report = SetupReport(items=items, next_item=items[0])
    runtime, window = make_window(setup_report=report)
    assert window._setup_report is report
    home = window.home_page
    assert home.issue_overlay.isVisibleTo(window)
    assert home.issue_overlay.property("tone") == "bad"
    assert set(home.issue_rows) == {"camera", "integration"}
    camera_row = home.issue_rows["camera"]
    assert camera_row.title_label.text() == "Camera"
    assert "No camera detected" in camera_row.summary_label.text()
    assert "Check the cable" in camera_row.summary_label.text()
    assert camera_row.button.text() == "Camera settings…"
    assert camera_row.button.isEnabled()
    integration_row = home.issue_rows["integration"]
    assert integration_row.title_label.text() == "SteamVR integration"
    assert integration_row.button.text() == "Set up integration…"
    assert integration_row.button.isEnabled()

    # A report with only warnings uses warning styling, and a healthy report
    # leaves the preview unobstructed.
    home.set_setup_report(
        SetupReport(items=(items[2],), next_item=items[2])
    )
    app.processEvents()
    assert home.issue_overlay.isVisibleTo(window)
    assert home.issue_overlay.property("tone") == "warn"
    assert set(home.issue_rows) == {"integration"}
    home.set_setup_report(SetupReport(items=(items[1],), next_item=None))
    app.processEvents()
    assert not home.issue_overlay.isVisibleTo(window)
    assert home.issue_rows == {}

    home.set_setup_report(report)
    app.processEvents()
    camera_row = home.issue_rows["camera"]
    integration_row = home.issue_rows["integration"]

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        window, "_open_settings", lambda section=None: calls.append(("settings", section))
    )
    monkeypatch.setattr(
        window, "_open_integration", lambda: calls.append(("integration", None))
    )
    camera_row.button.click()
    assert calls[-1] == ("settings", "camera")
    integration_row.button.click()
    assert calls[-1] == ("integration", None)

    # Every action id maps to the intended handler.
    handlers = {
        "calibrate_camera": "_calibrate_camera",
        "calibrate_phone_camera": "_calibrate_phone_camera",
        "generate_markers": "_generate_marker_boards",
        "generate_calibration_board": "_generate_calibration_board",
        "start_tracking": "_start_clicked",
        "toggle_video": "_toggle_video",
        "start_video": "_start_video",
        "open_integration": "_open_integration",
        "phone_help": "_show_phone_pairing_guide",
        "forget_phones": "_forget_paired_phones",
    }
    for action, method_name in handlers.items():
        monkeypatch.setattr(
            window,
            method_name,
            lambda _action=action, _name=method_name: calls.append((_name, None)),
        )
    calls.clear()
    for action, section in SETTINGS_SECTION_FOR_ACTION.items():
        window._run_setup_action(action)
        assert calls[-1] == ("settings", section)
    for action, method_name in handlers.items():
        window._run_setup_action(action)
        assert calls[-1] == (method_name, None)
    # Unknown actions are ignored safely.
    window._run_setup_action("something-new")
    assert calls[-1] == (method_name, None)

    # Busy gating disables the overlay actions and recenter control.
    home.set_busy(True)
    assert not home.recenter_button.isEnabled()
    assert not camera_row.button.isEnabled()
    assert not integration_row.button.isEnabled()
    home.set_busy(False)
    assert home.recenter_button.isEnabled()
    assert camera_row.button.isEnabled()
    assert integration_row.button.isEnabled()


def test_preview_issue_overlay_minimizes_to_compact_summary(
    app, make_window, monkeypatch
):
    items = (
        SetupItem(
            id="camera",
            title="Camera",
            state="bad",
            summary="No camera detected",
            action="settings_camera",
            action_label="Camera settings…",
        ),
        SetupItem(
            id="integration",
            title="SteamVR integration",
            state="warn",
            summary="Driver not installed",
            action="open_integration",
            action_label="Set up integration…",
        ),
    )
    runtime, window = make_window(
        setup_report=SetupReport(items=items, next_item=items[0])
    )
    home = window.home_page
    overlay = home.issue_overlay
    assert overlay.isVisibleTo(window)
    assert theme.DARK["preview_issue_bg"].startswith("rgba(")
    assert theme.LIGHT["preview_issue_bg"].startswith("rgba(")
    assert "rgba(" in theme.stylesheet(True)
    assert home.issue_title.isVisibleTo(window)
    assert home._issue_body.isVisibleTo(window)
    assert home.issue_bad_count.text() == "✕ 1"
    assert home.issue_warn_count.text() == "⚠ 1"
    assert home.issue_overlay.accessibleName() == "Setup warnings and errors"
    assert home.issue_bad_count.accessibleName() == "1 error"
    assert home.issue_warn_count.accessibleName() == "1 warning"
    assert home.issue_bad_count.toolTip() == "1 error"
    assert home.issue_warn_count.toolTip() == "1 warning"
    assert home.minimize_button.text() == "−"

    home.minimize_button.click()
    app.processEvents()
    assert home.is_issue_overlay_minimized()
    assert home.minimize_button.text() == "+"
    assert home.minimize_button.toolTip() == "Expand warnings"
    assert not home.issue_title.isVisibleTo(window)
    assert not home._issue_body.isVisibleTo(window)
    assert home.issue_bad_count.isVisibleTo(window)
    assert home.issue_warn_count.isVisibleTo(window)
    assert home.issue_bad_count.text() == "✕ 1"
    assert home.issue_warn_count.text() == "⚠ 1"
    # The collapsed overlay shrinks to a single compact row with icons/counts.
    assert overlay.height() <= 48
    assert overlay.width() <= 160
    # Quick actions still dispatch and stay busy-gated while minimized.
    calls: list[tuple[str, object]] = []
    actions: list[str] = []
    monkeypatch.setattr(
        window,
        "_open_settings",
        lambda section=None: calls.append(("settings", section)),
    )
    home.setup_action.connect(actions.append)
    home.set_busy(True)
    assert not home.issue_rows["camera"].button.isEnabled()
    home.issue_rows["camera"].button.click()
    assert actions == []
    assert calls == []
    home.set_busy(False)
    home.issue_rows["camera"].button.click()
    assert actions == ["settings_camera"]
    assert calls == [("settings", "camera")]

    # Updating the report while minimized keeps the compact summary accurate.
    home.set_setup_report(SetupReport(items=(items[1],), next_item=items[1]))
    app.processEvents()
    assert home.is_issue_overlay_minimized()
    assert home.issue_bad_count.isHidden()
    assert home.issue_warn_count.text() == "⚠ 1"
    assert home.issue_bad_count.accessibleName() == ""
    assert home.issue_bad_count.toolTip() == ""
    assert home.issue_warn_count.accessibleName() == "1 warning"
    assert home.issue_warn_count.toolTip() == "1 warning"

    home.minimize_button.click()
    app.processEvents()
    assert not home.is_issue_overlay_minimized()
    assert home.issue_title.isVisibleTo(window)
    assert home._issue_body.isVisibleTo(window)
    assert overlay.maximumWidth() == 760


def test_main_window_setup_error_and_healthy_preview(app, make_window, monkeypatch):
    runtime, window = make_window()
    home = window.home_page
    home.set_setup_report(SetupReport(items=(), next_item=None))
    assert not home.issue_overlay.isVisibleTo(window)
    assert home.issue_rows == {}

    def broken_report(*args, **kwargs):
        raise RuntimeError("setup exploded")

    monkeypatch.setattr(runtime, "setup_report", broken_report)
    window._refresh_setup()
    assert window._setup_report is None
    assert home.issue_overlay.isVisibleTo(window)
    assert home.issue_overlay.property("tone") == "bad"
    row = home.issue_rows["setup_check"]
    assert row.title_label.text() == "Setup check failed"
    assert "RuntimeError: setup exploded" in row.summary_label.text()
    assert row.button.isHidden()
    assert not row.button.isEnabled()


# ---------------------------------------------------------------------------
# Live status, pages and diagnostics
# ---------------------------------------------------------------------------


def test_main_window_refresh_updates_pages_and_status_pills(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    runtime.pairing_store.add_peer("phone-1", "Test Phone", "token-1")
    runtime.video = SimpleNamespace(
        running=True,
        stop=lambda: None,
        stats=lambda: SimpleNamespace(
            clients=1, fps=59.5, frames=120, last_error=""
        ),
    )
    now = time.monotonic()
    status = _status(
        driver_connected=True,
        driver_packets=42,
        driver_status={"device_count": 3, "uptime_ms": 100, "state_packets": 42},
        marker_count=2,
        hands_visible=True,
        body_visible=False,
        phone_address="192.168.1.9:5555",
        phone_last_seen=now,
        phone_rate_hz=72.0,
        phone_accurate=True,
        gamepads=["left: Pad", "right: Pad"],
        video_clients=1,
        video_fps=59.5,
        video_frames=120,
        notes=["runtime ready", "camera opened"],
        openxr={
            "enabled": True,
            "service": {"running": True, "managed": True, "pid": 4321},
            "remote": {"connected": True, "packets": 12},
            "capture": {"connected": False, "running": True},
        },
    )
    tracking = {
        "running": True,
        "camera": {
            "opened": True,
            "source": "webcam",
            "width": 1920,
            "height": 1080,
            "fps": 60.0,
            "frame_ms": 4.2,
            "fourcc": "MJPG",
            "mode_ok": True,
        },
        "markers": True,
        "hands": True,
        "body": True,
        "marker_status": {
            "backend": "opencv-cpu",
            "dictionary": "DICT_3X3_15",
            "detection_ms": 3.0,
            "boards": [
                {"name": "hmd", "state": "TRACKING"},
                {"name": "left", "state": "TRACKING"},
            ],
        },
        "hand_status": {"delegate": "gpu", "inference_ms": 5.0},
        "body_status": {"model": "full", "delegate": "gpu"},
        "phone_camera": {
            "enabled": True,
            "running": True,
            "connected": True,
            "camera_name": "Rear camera",
            "camera_key": "phone-rear",
            "address": "192.168.1.9",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "frames": 9,
        },
    }
    monkeypatch.setattr(runtime, "status", lambda: status)
    monkeypatch.setattr(runtime, "tracking_status", lambda: tracking)
    monkeypatch.setattr(
        runtime.state, "preview_bundle", lambda: (None, None, None, 0.0, 0)
    )
    window._refresh()

    assert window.driver_pill.text() == "SteamVR connected"
    assert window.driver_pill.tone() == "ok"
    assert (
        window.driver_pill.accessibleName()
        == "SteamVR driver status: SteamVR connected"
    )
    assert window.tracking_pill.text() == "Tracking · 60 fps"
    assert window.tracking_pill.tone() == "ok"
    assert (
        window.tracking_pill.accessibleName()
        == "Camera tracking status: Tracking · 60 fps"
    )
    home = window.home_page
    assert home.preview_widget.has_frame() is False

    phone = window.phone_page
    assert phone.link_pill.text() == "Connected"
    assert phone.link_pill.accessibleName() == "Phone connection: Connected"
    assert phone.link_pill.accessibleDescription() == phone.link_detail.text()
    assert "72 Hz" in phone.link_detail.text()
    assert phone.camera_pill.text() == "Connected"
    assert phone.camera_pill.accessibleName() == "Phone camera: Connected"
    assert phone.camera_pill.accessibleDescription() == phone.camera_detail.text()
    assert "Rear camera" in phone.camera_detail.text()
    assert phone.video_status_label.accessibleName().startswith(
        "Phone video status:"
    )
    assert "Streaming to 1 phone" in phone.video_status_label.accessibleName()
    assert "1 phone(s) are paired" in phone.paired_detail.text()
    assert phone.forget_button.isEnabled()
    assert "(1)" in phone.forget_button.text()
    assert "Streaming to 1 phone" in phone.video_status_label.text()

    diagnostics = window.diagnostics_page
    assert diagnostics.rows["camera"].value_label.text().startswith("webcam")
    assert diagnostics.camera_stat.value.text() == "60 fps"
    assert "2/2 boards visible" in diagnostics.rows["markers"].value_label.text()
    assert diagnostics.rows["hands"].value_label.text().startswith("visible")
    assert diagnostics.rows["body"].value_label.text().startswith("not visible")
    assert "192.168.1.9" in diagnostics.rows["phone"].value_label.text()
    assert "left: Pad" in diagnostics.rows["gamepads"].value_label.text()
    assert "1 client" in diagnostics.rows["video"].value_label.text()
    assert "connected" in diagnostics.rows["driver"].value_label.text()
    assert "Rear camera" in diagnostics.rows["phone_camera"].value_label.text()
    assert "service managed" in diagnostics.rows["openxr"].value_label.text()
    assert diagnostics.openxr_stat.value.text() == "Running"
    assert diagnostics.log_view.toPlainText() == "runtime ready\ncamera opened"


def test_status_pages_use_phone_freshness_and_busy_controls(app, make_window):
    runtime, window = make_window()
    stale = time.monotonic() - 10.0
    status = _status(
        phone_address="192.168.1.9:5555",
        phone_last_seen=stale,
        phone_rate_hz=72.0,
        phone_accurate=True,
    )
    tracking = {"running": False, "camera": {}, "phone_camera": {}}
    window.home_page.update_status(status, tracking, runtime)
    window.phone_page.update_status(status, tracking, runtime)
    window.diagnostics_page.update_status(status, tracking, runtime)

    assert window.phone_page.link_pill.text() == "Not connected"
    phone_row = window.diagnostics_page.rows["phone"].value_label.text()
    assert "not connected" in phone_row
    assert "last seen" in phone_row
    assert "accurate" not in phone_row

    # A disabled phone-camera listener must replace any stale detail text.
    runtime.config.phone.camera_enabled = True
    connected = {
        "running": True,
        "phone_camera": {
            "enabled": True,
            "running": True,
            "connected": True,
            "camera_name": "Rear camera",
        },
    }
    window.phone_page.update_status(status, connected, runtime)
    assert "Rear camera is connected" in window.phone_page.camera_detail.text()
    disabled = {
        "running": True,
        "phone_camera": {
            "enabled": False,
            "running": False,
            "connected": False,
        },
    }
    window.phone_page.update_status(status, disabled, runtime)
    detail = window.phone_page.camera_detail.text()
    assert "Rear camera" not in detail
    assert "turned off" in detail

    # Busy gating disables page actions and survives periodic status refreshes.
    window.home_page.set_busy(True)
    window.phone_page.set_busy(True)
    assert not window.home_page.recenter_button.isEnabled()
    assert not window.phone_page.recenter_button.isEnabled()
    window.home_page.update_status(status, tracking, runtime)
    window.phone_page.update_status(status, tracking, runtime)
    assert not window.home_page.recenter_button.isEnabled()
    assert not window.phone_page.recenter_button.isEnabled()
    window.home_page.set_busy(False)
    window.phone_page.set_busy(False)
    assert window.home_page.recenter_button.isEnabled()
    assert window.phone_page.recenter_button.isEnabled()


def test_diagnostics_video_telemetry_distinguishes_stopped_server(app, make_window):
    runtime, window = make_window()
    page = window.diagnostics_page
    status = _status()
    tracking = {"running": False, "phone_camera": {}}

    runtime.video = SimpleNamespace(running=False, stop=lambda: None)
    page.update_status(status, tracking, runtime)
    assert page.rows["video"].value_label.text() == "stopped"
    assert theme.color("muted") in page.rows["video"].dot.styleSheet()
    assert page.video_button.text() == "Start phone video"

    runtime.video.running = True
    page.update_status(status, tracking, runtime)
    assert page.rows["video"].value_label.text() == "stream running, no phone"
    assert theme.color("warn") in page.rows["video"].dot.styleSheet()
    assert page.video_button.text() == "Stop phone video"

    failed = _status(
        video_clients=1,
        video_fps=0.0,
        video_frames=0,
        video_last_error="video source unavailable",
    )
    page.update_status(failed, tracking, runtime)
    assert page.rows["video"].value_label.text() == "video source unavailable"
    assert theme.color("bad") in page.rows["video"].dot.styleSheet()


def test_diagnostics_phone_telemetry_marks_low_accuracy_as_warning(app, make_window):
    runtime, window = make_window()
    page = window.diagnostics_page
    tracking = {"running": False, "camera": {}, "phone_camera": {}}
    status = _status(
        phone_address="192.168.1.9:5555",
        phone_last_seen=time.monotonic(),
        phone_rate_hz=72.0,
        phone_accurate=True,
    )
    page.update_status(status, tracking, runtime)
    row = page.rows["phone"]
    assert "accurate" in row.value_label.text()
    assert theme.color("ok") in row.dot.styleSheet()

    status = _status(
        phone_address="192.168.1.9:5555",
        phone_last_seen=time.monotonic(),
        phone_rate_hz=72.0,
        phone_accurate=False,
    )
    page.update_status(status, tracking, runtime)
    row = page.rows["phone"]
    assert "low accuracy" in row.value_label.text()
    assert theme.color("warn") in row.dot.styleSheet()

    # The phone page uses the same rate-aware warning tone as diagnostics.
    low_rate = _status(
        phone_address="192.168.1.9:5555",
        phone_last_seen=time.monotonic(),
        phone_rate_hz=2.0,
        phone_accurate=True,
    )
    window.phone_page.update_status(
        low_rate, {"running": False, "camera": {}, "phone_camera": {}}, runtime
    )
    assert window.phone_page.link_pill.text() == "Connected"
    assert window.phone_page.link_pill.tone() == "warn"


def test_diagnostics_prefers_marker_error_and_samples_phone_once(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        page = window.diagnostics_page
        now = 100.0
        calls: list[float] = []
        monkeypatch.setattr(
            diagnostics_page_module.time,
            "monotonic",
            lambda: (calls.append(now), now)[1],
        )
        status = _status(
            marker_count=2,
            phone_address="192.168.1.9:5555",
            phone_last_seen=now,
            phone_rate_hz=72.0,
            phone_accurate=True,
        )
        tracking = {
            "running": True,
            "camera": {},
            "phone_camera": {"enabled": True},
            "markers": True,
            "marker_status": {"error": "marker tracker crashed"},
        }
        page.update_status(status, tracking, runtime)
        assert page.rows["markers"].value_label.text() == "marker tracker crashed"
        assert theme.color("bad") in page.rows["markers"].dot.styleSheet()
        assert len(calls) == 1
    finally:
        window.close()


def test_stat_cards_and_telemetry_rows_skip_unchanged_tone_styles(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        page = window.diagnostics_page
        status = _status(
            driver_connected=True,
            phone_address="192.168.1.9:5555",
            phone_last_seen=time.monotonic(),
            phone_rate_hz=72.0,
            phone_accurate=True,
        )
        tracking = {
            "running": True,
            "camera": {
                "opened": True,
                "source": "webcam",
                "width": 1920,
                "height": 1080,
                "fps": 60.0,
                "mode_ok": True,
            },
            "phone_camera": {"enabled": True},
        }
        page.update_status(status, tracking, runtime)

        card_styles: list[str] = []
        row_styles: list[str] = []
        original_card_style = page.camera_stat.dot.setStyleSheet
        original_row_style = page.rows["camera"].dot.setStyleSheet

        def record_card_style(css):
            card_styles.append(css)
            return original_card_style(css)

        def record_row_style(css):
            row_styles.append(css)
            return original_row_style(css)

        monkeypatch.setattr(page.camera_stat.dot, "setStyleSheet", record_card_style)
        monkeypatch.setattr(page.rows["camera"].dot, "setStyleSheet", record_row_style)

        tracking["camera"]["fps"] = 61.0
        page.update_status(status, tracking, runtime)
        assert page.camera_stat.value.text() == "61 fps"
        assert page.camera_stat.accessibleName().startswith("Camera: 61 fps")
        assert "1920×1080" in page.camera_stat.accessibleName()
        assert page.rows["camera"].value_label.text().startswith("webcam")
        assert card_styles == []
        assert row_styles == []

        tracking["camera"]["mode_ok"] = False
        page.update_status(status, tracking, runtime)
        assert len(card_styles) == 1
        assert len(row_styles) == 1
    finally:
        window.close()


def test_cached_widget_helpers_and_status_pill_preserve_sync(app, monkeypatch):
    from openvrcardboard.ui import components
    from openvrcardboard.ui.components import (
        CachedButton,
        CachedLabel,
        StatusPill,
        set_enabled_if_changed,
        set_text_if_changed,
    )

    label = CachedLabel("Ready")
    try:
        text_writes: list[str] = []
        original_text = label.setText

        def record_text(text):
            text_writes.append(text)
            return original_text(text)

        monkeypatch.setattr(label, "setText", record_text)
        set_text_if_changed(label, "Ready")
        assert text_writes == []
        set_text_if_changed(label, "Busy")
        assert text_writes == ["Busy"]
        label.setText("Done")
        assert text_writes == ["Busy", "Done"]
        set_text_if_changed(label, "Done")
        assert text_writes == ["Busy", "Done"]
    finally:
        label.close()

    button = CachedButton("Start")
    try:
        button_text_writes: list[str] = []
        original_button_text = button.setText

        def record_button_text(text):
            button_text_writes.append(text)
            return original_button_text(text)

        monkeypatch.setattr(button, "setText", record_button_text)
        set_text_if_changed(button, "Start")
        assert button_text_writes == []
        set_text_if_changed(button, "Stop")
        assert button_text_writes == ["Stop"]
        button.setText("Start")
        assert button_text_writes == ["Stop", "Start"]
        set_text_if_changed(button, "Start")
        assert button_text_writes == ["Stop", "Start"]

        enabled_writes: list[bool] = []
        original_enabled = button.setEnabled

        def record_enabled(enabled):
            enabled_writes.append(enabled)
            return original_enabled(enabled)

        monkeypatch.setattr(button, "setEnabled", record_enabled)
        set_enabled_if_changed(button, True)
        assert enabled_writes == []
        set_enabled_if_changed(button, False)
        assert enabled_writes == [False]
        button.setDisabled(False)
        enabled_writes.clear()
        set_enabled_if_changed(button, True)
        assert enabled_writes == []
        button.setEnabled(False)
        assert enabled_writes == [False]
        enabled_writes.clear()
        set_enabled_if_changed(button, False)
        assert enabled_writes == []
        button.setDisabled(True)
        enabled_writes.clear()
        set_enabled_if_changed(button, False)
        assert enabled_writes == []
    finally:
        button.close()

    pill = StatusPill("Ready", "ok")
    try:
        pill_text_writes: list[str] = []
        original_pill_text = pill.setText

        def record_pill_text(text):
            pill_text_writes.append(text)
            return original_pill_text(text)

        monkeypatch.setattr(pill, "setText", record_pill_text)
        repolish_calls: list[object] = []
        original_repolish = components.repolish

        def record_repolish(widget):
            repolish_calls.append(widget)
            return original_repolish(widget)

        monkeypatch.setattr(components, "repolish", record_repolish)
        pill.set_status("Ready", "ok")
        assert pill_text_writes == []
        assert repolish_calls == []
        pill.set_status("Ready", "warn")
        assert pill_text_writes == []
        assert repolish_calls == [pill]
        assert pill.tone() == "warn"
        assert pill.property("tone") == "warn"
        pill.set_status("Busy", "warn")
        assert pill_text_writes == ["Busy"]
        assert repolish_calls == [pill]
        pill.setText("Idle")
        assert pill_text_writes == ["Busy", "Idle"]
        pill.set_status("Idle", "warn")
        assert pill_text_writes == ["Busy", "Idle"]
        assert repolish_calls == [pill]
        # External property writes stay authoritative for the next tone sync.
        pill.setProperty("tone", "bad")
        repolish_calls.clear()
        pill.set_tone("warn")
        assert repolish_calls == [pill]
        assert pill.property("tone") == "warn"
    finally:
        pill.close()


def test_diagnostics_and_phone_format_exact_strings_and_changes(
    app, make_window
):
    runtime, window = make_window()
    try:
        now = time.monotonic()
        status = _status(
            driver_connected=True,
            driver_packets=7,
            driver_status={"device_count": 2},
            phone_address="192.168.1.9:5555",
            phone_last_seen=now,
            phone_rate_hz=72.4,
            phone_accurate=True,
            marker_count=2,
            hands_visible=True,
            body_visible=False,
            gamepads=["left: Pad"],
            video_clients=2,
            video_fps=59.96,
            video_frames=120,
        )
        tracking = {
            "running": True,
            "camera": {
                "opened": True,
                "source": "webcam",
                "width": 1280,
                "height": "720",
                "fps": float("nan"),
                "frame_ms": float("inf"),
                "auto_control": True,
                "exposure": float("nan"),
                "gain": float("inf"),
                "brightness": 0.5,
            },
            "markers": True,
            "marker_status": {
                "backend": "cuda",
                "detection_ms": float("inf"),
                "boards": [
                    {"name": "hmd", "state": "TRACKING"},
                    {"name": "left"},
                ],
            },
            "hands": True,
            "hand_status": {"delegate": "cpu", "inference_ms": float("inf")},
            "body": False,
            "body_status": {},
            "gamepads": {},
            "phone_camera": {
                "enabled": True,
                "running": True,
                "connected": False,
            },
            "openxr": {"enabled": False},
            "driver": {"prediction_ms": 12.34, "prediction_strength": 100},
        }
        runtime.video = SimpleNamespace(running=False)
        page = window.diagnostics_page
        page.update_status(status, tracking, runtime)
        assert page.camera_stat.value.text() == "0 fps"
        assert page.camera_stat.detail.text() == "1280×720 · webcam"
        assert page.rows["camera"].value_label.text() == (
            "webcam · 0.0 fps · 1280×720 · 0.0 ms · auto exp -1.0 "
            "gain -1.0 · markers 0/0 · brightness 50%"
        )
        assert page.rows["camera"].value_label.accessibleName().startswith(
            "Camera: webcam"
        )
        assert page.rows["markers"].value_label.text() == (
            "2/2 boards visible · cuda · 0.0 ms · hmd:TRACKING, left:?"
        )
        assert theme.color("warn") in page.rows["markers"].dot.styleSheet()
        assert page.rows["hands"].value_label.text() == (
            "visible · CPU · 0.0 ms"
        )
        assert page.rows["phone"].value_label.text() == (
            "192.168.1.9:5555 · 72.4 Hz · accurate"
        )
        assert page.rows["video"].value_label.text() == (
            "2 client(s) · 60.0 fps · 120 frames"
        )
        assert page.rows["driver"].value_label.text() == (
            "connected · 2 devices · 7 state packets · prediction 12.3 ms (100%)"
        )
        assert page.rows["openxr"].value_label.text() == "disabled"
        assert page.openxr_stat.value.text() == "Disabled"

        phone = window.phone_page
        phone.update_status(status, tracking, runtime)
        assert phone.link_pill.text() == "Connected"
        assert phone.link_pill.tone() == "ok"
        assert phone.link_detail.text() == (
            "192.168.1.9:5555 · 72 Hz · accurate"
        )
        assert phone.video_status_label.text() == (
            "Phone video is stopped. Start it before using Headset mode."
        )
        assert phone.video_button.text() == "Start phone video"
        assert "Choose Camera mode" in phone.camera_detail.text()
        assert phone.paired_detail.text().startswith("No phones are paired yet.")

        status.phone_rate_hz = 4.0
        status.video_fps = 30.04
        tracking["camera"]["fps"] = 59.5
        tracking["driver"]["prediction_ms"] = 5.0
        page.update_status(status, tracking, runtime)
        assert page.rows["camera"].value_label.text().startswith(
            "webcam · 59.5 fps · 1280×720 · 0.0 ms"
        )
        assert page.rows["phone"].value_label.text() == (
            "192.168.1.9:5555 · 4.0 Hz · accurate"
        )
        assert page.rows["video"].value_label.text() == (
            "2 client(s) · 30.0 fps · 120 frames"
        )
        assert page.rows["driver"].value_label.text() == (
            "connected · 2 devices · 7 state packets · prediction 5.0 ms (100%)"
        )
        phone.update_status(status, tracking, runtime)
        assert phone.link_pill.tone() == "warn"
        assert phone.link_detail.text() == (
            "192.168.1.9:5555 · 4 Hz · accurate"
        )
    finally:
        window.close()


def test_repeated_status_refreshes_skip_unchanged_widget_writes(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        status = _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=time.monotonic(),
            phone_rate_hz=72.0,
            phone_accurate=True,
            driver_connected=True,
        )
        tracking = {
            "running": True,
            "camera": {
                "opened": True,
                "fps": 60.0,
                "width": 1920,
                "height": 1080,
            },
            "phone_camera": {
                "enabled": True,
                "running": True,
                "connected": False,
            },
        }
        page = window.diagnostics_page
        home = window.home_page
        phone = window.phone_page
        page.update_status(status, tracking, runtime)
        home.update_status(status, tracking, runtime)
        phone.update_status(status, tracking, runtime)

        writes: list[tuple[str, object]] = []
        for widget, method_name, label in (
            (page.video_button, "setText", "diagnostics_video_text"),
            (page.video_button, "setEnabled", "diagnostics_video_enabled"),
            (page.copy_button, "setEnabled", "diagnostics_copy_enabled"),
            (home.recenter_button, "setEnabled", "home_recenter_enabled"),
            (phone.video_button, "setText", "phone_video_text"),
            (phone.video_button, "setEnabled", "phone_video_enabled"),
            (phone.recenter_button, "setEnabled", "phone_recenter_enabled"),
        ):
            original = getattr(widget, method_name)

            def record(value, _original=original, _label=label):
                writes.append((_label, value))
                return _original(value)

            monkeypatch.setattr(widget, method_name, record)

        page.update_status(status, tracking, runtime)
        page.set_busy(False)
        home.update_status(status, tracking, runtime)
        home.set_busy(False)
        phone.update_status(status, tracking, runtime)
        phone.set_busy(False)
        assert writes == []

        top_writes: list[tuple[str, object]] = []
        original_text = window.tracking_button.setText
        original_enabled = window.tracking_button.setEnabled

        def record_text(text):
            top_writes.append(("text", text))
            return original_text(text)

        def record_enabled(enabled):
            top_writes.append(("enabled", enabled))
            return original_enabled(enabled)

        monkeypatch.setattr(window.tracking_button, "setText", record_text)
        monkeypatch.setattr(window.tracking_button, "setEnabled", record_enabled)
        window._set_top_buttons_enabled(True)
        window._set_busy(False)
        assert top_writes == []

        runtime.tracking._running = True
        try:
            window._set_top_buttons_enabled(True)
            assert top_writes == [("text", "Stop tracking")]
        finally:
            runtime.tracking._running = False
    finally:
        window.close()


def test_main_window_refresh_uses_shared_runtime_snapshot(app, make_window, monkeypatch):
    runtime, window = make_window()
    try:
        status = _status()
        tracking = {"running": False, "camera": {}, "phone_camera": {}}
        calls: list[str] = []

        def snapshot():
            calls.append("snapshot")
            return status, tracking

        monkeypatch.setattr(runtime, "status_snapshot", snapshot)
        window._refresh()
        assert calls == ["snapshot"]

        status_calls: list[str] = []

        def only_status():
            status_calls.append("status")
            return status

        monkeypatch.setattr(runtime, "status", only_status)
        monkeypatch.setattr(
            runtime,
            "status_snapshot",
            lambda: (_ for _ in ()).throw(AssertionError("snapshot should be skipped")),
        )
        window._refresh()
        assert status_calls == ["status"]
    finally:
        window.close()


def test_alert_banner_and_slider_skip_unchanged_updates(app, monkeypatch):
    from openvrcardboard.ui import components
    from openvrcardboard.ui.components import AlertBanner, SliderField

    banner = AlertBanner()
    assert banner.close_button.accessibleName() == "Dismiss notification"
    banner.show()
    try:
        polish_calls: list[object] = []
        original_repolish = components.repolish

        def record_repolish(widget):
            polish_calls.append(widget)
            return original_repolish(widget)

        text_calls: list[str] = []
        original_set_text = banner.label.setText

        def record_set_text(text):
            text_calls.append(text)
            return original_set_text(text)

        monkeypatch.setattr(components, "repolish", record_repolish)
        monkeypatch.setattr(banner.label, "setText", record_set_text)
        banner.show_message("Ready", "ok")
        banner.show_message("Ready", "ok")
        assert len(polish_calls) == 1
        assert text_calls == ["Ready"]
        assert banner.label.accessibleName() == "Success: Ready"
        banner.show_message("Ready", "warn")
        assert len(polish_calls) == 2
        assert text_calls == ["Ready"]
        assert banner.label.accessibleName() == "Warning: Ready"
    finally:
        banner.close()

    slider = SliderField("Strength", 0, 100, "%", value=50)
    try:
        label_calls: list[str] = []
        original_label_text = slider.value_label.setText

        def record_label_text(text):
            label_calls.append(text)
            return original_label_text(text)

        monkeypatch.setattr(slider.value_label, "setText", record_label_text)
        slider._update_value_label(50)
        assert label_calls == []
        slider._update_value_label(51)
        assert label_calls == ["51%"]
    finally:
        slider.close()


def test_issue_row_updates_only_changed_fields_and_tone_style(app, monkeypatch):
    from openvrcardboard.ui import theme
    from openvrcardboard.ui.components import IssueRow

    row = IssueRow("camera")
    row.show()
    try:
        assert row.set_content(
            "Camera",
            "No camera detected",
            tone="bad",
            action="settings_camera",
            action_label="Camera settings…",
            tooltip="Check the cable",
        )
        assert not row.set_content(
            "Camera",
            "No camera detected",
            tone="bad",
            action="settings_camera",
            action_label="Camera settings…",
            tooltip="Check the cable",
        )

        writes: list[tuple[str, object]] = []
        for widget, method_name, label in (
            (row.dot, "setStyleSheet", "style"),
            (row.title_label, "setText", "title"),
            (row.summary_label, "setText", "summary"),
            (row, "setToolTip", "tooltip"),
            (row.button, "setText", "button_text"),
            (row.button, "setVisible", "button_visible"),
            (row.button, "setEnabled", "button_enabled"),
        ):
            original = getattr(widget, method_name)

            def record(value, _original=original, _label=label):
                writes.append((_label, value))
                return _original(value)

            monkeypatch.setattr(widget, method_name, record)

        assert row.set_content(
            "Camera",
            "No camera detected",
            tone="bad",
            action="settings_camera",
            action_label="Retry",
            tooltip="Check the cable",
        )
        assert writes == [("button_text", "Retry")]

        writes.clear()
        assert row.set_content(
            "Camera",
            "Still missing",
            tone="warn",
            action="",
            action_label="Retry",
            tooltip="",
        )
        assert writes == [
            ("style", f"color: {theme.color('warn')}; font-size: 13px;"),
            ("summary", "Still missing"),
            ("tooltip", "Still missing"),
            ("button_visible", False),
            ("button_enabled", False),
        ]
        assert row._action == ""
        assert row.accessibleName() == "Camera: Still missing"
        assert row.button.accessibleName() == "Retry: Camera"
        assert row.button.accessibleDescription() == "Still missing"
    finally:
        row.close()


def test_diagnostics_surface_gamepad_and_openxr_component_errors(app, make_window):
    runtime, window = make_window()
    status = _status(
        gamepads=[],
        openxr={
            "enabled": True,
            "service": {"running": True, "managed": True, "pid": 42},
            "remote": {"connected": True, "packets": 5},
            "capture": {
                "connected": False,
                "running": True,
                "last_error": "ConnectionError: capture connection closed",
            },
        },
    )
    tracking = {
        "running": False,
        "camera": {},
        "phone_camera": {},
        "gamepads": {
            "running": False,
            "error": "gamepad support needs the 'pygame' package",
        },
    }
    page = window.diagnostics_page
    page.update_status(status, tracking, runtime)
    gamepads_row = page.rows["gamepads"]
    assert "pygame" in gamepads_row.value_label.text()
    assert theme.color("bad") in gamepads_row.dot.styleSheet()
    openxr_row = page.rows["openxr"]
    assert "capture connection closed" in openxr_row.value_label.text()
    assert theme.color("bad") in openxr_row.dot.styleSheet()
    assert page.openxr_stat.value.text() == "Running"


def test_diagnostics_log_keeps_notes_when_appended_history_rolls(
    app, make_window
):
    runtime, window = make_window()
    page = window.diagnostics_page
    page.set_notes(["note one", "note two"])
    for index in range(250):
        page.append_log(f"event {index}")
    lines = page.log_view.toPlainText().splitlines()
    assert lines[:2] == ["note one", "note two"]
    assert len(lines) == 202
    assert lines[2] == "event 50"
    assert lines[-1] == "event 249"

    page.append_log("multi line\nnotice")
    lines = page.log_view.toPlainText().splitlines()
    assert lines[-2:] == ["multi line", "notice"]
    assert len(lines) == 202

    page.set_notes(["fresh note"])
    lines = page.log_view.toPlainText().splitlines()
    assert lines[0] == "fresh note"
    assert lines[1] == "event 52"
    assert lines[-1] == "notice"


def test_diagnostics_log_rollover_preserves_scroll_and_cursor(app, make_window):
    runtime, window = make_window()
    try:
        page = window.diagnostics_page
        window.select_page("diagnostics")
        app.processEvents()
        page.set_notes(["note one", "note two"])
        for index in range(200):
            page.append_log(f"event {index}")
        app.processEvents()

        document = page.log_view.document()
        cursor_block = next(
            document.findBlockByNumber(number)
            for number in range(document.blockCount())
            if document.findBlockByNumber(number).text() == "event 50"
        )
        cursor = page.log_view.textCursor()
        cursor.setPosition(cursor_block.position())
        page.log_view.setTextCursor(cursor)
        scrollbar = page.log_view.verticalScrollBar()
        assert scrollbar.maximum() > 2
        target = scrollbar.maximum() // 2
        scrollbar.setValue(target)
        app.processEvents()
        assert scrollbar.value() == target

        page.append_log("event 200")
        app.processEvents()
        lines = page.log_view.toPlainText().splitlines()
        assert len(lines) == 202
        assert lines[:3] == ["note one", "note two", "event 1"]
        assert lines[-1] == "event 200"
        assert scrollbar.value() == target
        assert page.log_view.textCursor().block().text() == "event 50"
    finally:
        window.close()


def test_diagnostics_log_and_clipboard_copy(app, make_window, monkeypatch):
    runtime, window = make_window()
    page = window.diagnostics_page
    page.set_notes(["first note", "second note"])
    assert page.log_view.toPlainText() == "first note\nsecond note"
    page.set_notes(["first note", "second note"])
    assert page.log_view.toPlainText() == "first note\nsecond note"
    page.append_log("")
    assert page.log_view.toPlainText() == "first note\nsecond note"
    page.append_log("extra event")
    assert page.log_view.toPlainText().endswith("extra event")
    assert window.diagnostics_page.notes.toPlainText() == page.log_view.toPlainText()
    # Periodic status refreshes replace runtime notes without wiping events
    # appended by completed actions.
    page.set_notes(["first note", "third note"])
    assert page.log_view.toPlainText() == (
        "first note\nthird note\nextra event"
    )
    page.set_notes([])
    assert page.log_view.toPlainText() == "extra event"

    snapshot = {"status": {"driver_connected": True}, "setup": {"summary": "ok"}}
    monkeypatch.setattr(runtime, "diagnostics", lambda: snapshot)
    page.copy_button.click()
    app.processEvents()
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    copied = clipboard.text()
    assert '"driver_connected": true' in copied
    assert "Diagnostics copied to clipboard" in window.statusBar().currentMessage()

    monkeypatch.setattr(
        runtime,
        "diagnostics",
        lambda: (_ for _ in ()).throw(RuntimeError("no snapshot")),
    )
    page.copy_button.click()
    app.processEvents()
    assert "Could not collect diagnostics: RuntimeError: no snapshot" in clipboard.text()


def test_page_signals_and_busy_states(app, make_window, monkeypatch):
    runtime, window = make_window()
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        window, "_open_settings", lambda section=None: calls.append(("settings", section))
    )
    monkeypatch.setattr(
        window, "_calibrate_camera", lambda: calls.append(("calibrate_camera", None))
    )
    monkeypatch.setattr(
        window,
        "_calibrate_phone_camera",
        lambda: calls.append(("calibrate_phone_camera", None)),
    )
    monkeypatch.setattr(
        window, "_show_phone_pairing_guide", lambda: calls.append(("guide", None))
    )
    monkeypatch.setattr(
        window,
        "_generate_marker_boards",
        lambda: calls.append(("markers", None)),
    )
    monkeypatch.setattr(
        window,
        "_generate_calibration_board",
        lambda: calls.append(("board", None)),
    )
    monkeypatch.setattr(
        window, "_forget_paired_phones", lambda: calls.append(("forget", None))
    )
    monkeypatch.setattr(
        window, "_open_integration", lambda: calls.append(("integration", None))
    )
    monkeypatch.setattr(
        window,
        "_recenter_clicked",
        lambda: calls.append(("recenter", None)),
    )

    window.home_page.recenter_button.click()
    assert calls[-1] == ("recenter", None)

    window.phone_page.settings_button.click()
    window.phone_page.guide_button.click()
    window.phone_page.recenter_button.click()
    assert calls[-3:] == [
        ("settings", "phone"),
        ("guide", None),
        ("recenter", None),
    ]

    # Busy state disables action buttons across pages.
    window.home_page.set_busy(True)
    window.phone_page.set_busy(True)
    window.diagnostics_page.set_busy(True)
    assert not window.phone_page.video_button.isEnabled()
    assert not window.phone_page.settings_button.isEnabled()
    assert not window.phone_page.guide_button.isEnabled()
    assert not window.home_page.recenter_button.isEnabled()
    assert not window.diagnostics_page.video_button.isEnabled()
    assert not window.diagnostics_page.copy_button.isEnabled()
    assert not window.phone_page.forget_button.isEnabled()
    window.home_page.set_busy(False)
    window.phone_page.set_busy(False)
    window.diagnostics_page.set_busy(False)
    assert window.phone_page.video_button.isEnabled()
    assert window.phone_page.settings_button.isEnabled()
    assert window.phone_page.guide_button.isEnabled()
    assert window.home_page.recenter_button.isEnabled()
    assert window.diagnostics_page.video_button.isEnabled()
    assert window.diagnostics_page.copy_button.isEnabled()


# ---------------------------------------------------------------------------
# Pairing approval flow
# ---------------------------------------------------------------------------


def _pair_request(**overrides) -> PairRequest:
    values = {
        "phone_id": "phone-1",
        "phone_name": "Test Phone",
        "code": "123456",
        "address": "192.168.1.50:5555",
    }
    values.update(overrides)
    return PairRequest(**values)


def test_pairing_dialog_approves_request_from_worker(app, make_window):
    _runtime, window = make_window()
    request = _pair_request()
    results: list[bool] = []

    worker = threading.Thread(
        target=lambda: results.append(window._approve_pair_request(request))
    )
    worker.start()
    dialog = _wait_for_pairing_dialog(app, window)
    assert dialog.windowTitle() == "Pair with phone"
    assert dialog.name_label.text() == "Test Phone"
    assert dialog.address_label.text() == "192.168.1.50:5555"
    assert dialog.code_label.text() == "123 456"
    assert dialog.code_label.accessibleName() == "Pairing code"
    assert "123 456" in dialog.code_label.accessibleDescription()
    assert dialog.cancel_button.text() == "Cancel"
    assert dialog.cancel_button.accessibleName() == "Cancel pairing"
    assert dialog.pair_button.text() == "Pair"
    assert dialog.pair_button.accessibleName() == "Approve and pair phone"
    assert dialog.accepted_by_user is False
    # A second request while one is pending is refused without blocking.
    assert window._approve_pair_request(_pair_request(phone_id="other")) is False

    dialog.pair_button.click()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert results == [True]
    assert dialog.accepted_by_user is True
    _flush_deletes(app)
    assert window._pairing_holder is None


def test_pairing_dialog_denies_and_close_denies_pending(app, make_window):
    _runtime, window = make_window()
    denied: list[bool] = []
    worker = threading.Thread(
        target=lambda: denied.append(window._approve_pair_request(_pair_request()))
    )
    worker.start()
    dialog = _wait_for_pairing_dialog(app, window)
    dialog.cancel_button.click()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert denied == [False]
    assert dialog.accepted_by_user is False
    _flush_deletes(app)
    assert window._pairing_holder is None

    closed: list[bool] = []
    worker = threading.Thread(
        target=lambda: closed.append(window._approve_pair_request(_pair_request()))
    )
    worker.start()
    dialog = _wait_for_pairing_dialog(app, window)
    begin = time.monotonic()
    window.close()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert time.monotonic() - begin < 1.5
    assert closed == [False]
    assert dialog.accepted_by_user is False
    assert window._closing is True
    assert window._pairing_holder is None


# ---------------------------------------------------------------------------
# Async actions and settings apply
# ---------------------------------------------------------------------------


def test_main_window_start_does_not_block_the_event_loop(
    app, tmp_path, monkeypatch
):
    runtime = _make_runtime(tmp_path)
    started = threading.Event()

    def slow_start(start_tracking=None):
        time.sleep(0.4)
        runtime._running = True
        started.set()
        return []

    monkeypatch.setattr(runtime, "start", slow_start)
    monkeypatch.setattr(runtime, "setup_report", lambda *a, **k: SetupReport((), None))
    window = MainWindow(runtime, start_tracking=True)
    window.show()
    try:
        begin = time.monotonic()
        until = begin + 0.15
        while time.monotonic() < until:
            app.processEvents()
            time.sleep(0.01)
        assert time.monotonic() - begin < 0.3
        assert window._busy
        assert not started.is_set()
        assert not window.tracking_button.isEnabled()
        assert not window.home_page.recenter_button.isEnabled()
        assert not window.phone_page.video_button.isEnabled()

        assert _pump_until(app, started.is_set)
        assert _pump_until(app, lambda: not window._busy)
        assert window.tracking_button.isEnabled()
        assert window.home_page.recenter_button.isEnabled()
    finally:
        window.close()
        app.processEvents()
        runtime.stop()


def test_main_window_settings_apply_does_not_block_and_cancels(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    applied = threading.Event()
    constructor_args: list[tuple] = []
    mode = {"result": QDialog.DialogCode.Accepted}

    def slow_apply(config):
        time.sleep(0.35)
        applied.set()
        return ["calibration loaded"]

    class FakeDialog:
        def __init__(self, *args, **kwargs):
            constructor_args.append((args, kwargs))

        def exec(self):
            return mode["result"]

        def result_config(self):
            return copy.deepcopy(AppConfig())

    monkeypatch.setattr(main_window_module, "SettingsDialog", FakeDialog)
    monkeypatch.setattr(runtime, "apply_config", slow_apply)
    monkeypatch.setattr(runtime, "save", lambda: Path("config.json"))

    mode["result"] = QDialog.DialogCode.Rejected
    window._open_settings("phone")
    app.processEvents()
    assert not window._busy
    assert not applied.is_set()
    args, kwargs = constructor_args[-1]
    assert args[0] == runtime.config
    assert kwargs["initial_section"] == "phone"
    assert kwargs["runtime"] is runtime
    assert kwargs["base_dir"] == runtime.base_dir

    mode["result"] = QDialog.DialogCode.Accepted
    begin = time.monotonic()
    window._open_settings()
    assert time.monotonic() - begin < 0.25
    assert window._busy
    assert not applied.is_set()
    assert not window.tracking_button.isEnabled()
    assert _pump_until(app, applied.is_set)
    assert _pump_until(app, lambda: not window._busy)
    assert "calibration loaded" in window.diagnostics_page.log_view.toPlainText()
    assert window.statusBar().currentMessage() == "Settings applied"
    assert window.tracking_button.isEnabled()


def test_main_window_async_errors_are_reported(app, make_window, monkeypatch):
    runtime, window = make_window()
    monkeypatch.setattr(
        runtime,
        "toggle_video",
        lambda: (_ for _ in ()).throw(RuntimeError("video broken")),
    )
    window._toggle_video()
    assert window._busy
    assert _pump_until(app, lambda: not window._busy)
    assert "RuntimeError: video broken" in window.statusBar().currentMessage()
    assert window.tracking_button.isEnabled()


def test_main_window_reports_all_action_problems(app, make_window):
    _runtime, window = make_window()
    window._report(["first warning", "second warning"], "Settings applied")
    message = window.statusBar().currentMessage()
    assert "first warning" in message
    assert "second warning" in message


def test_main_window_follows_settings_navigation_links(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    calls: list[str] = []

    class NavDialog:
        navigation_target = "integration"

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(main_window_module, "SettingsDialog", NavDialog)
    monkeypatch.setattr(
        window, "_open_integration", lambda: calls.append("integration")
    )
    window._open_settings()
    assert calls == ["integration"]
    assert not window._busy

    class PhoneDialog(NavDialog):
        navigation_target = "phone"

    monkeypatch.setattr(main_window_module, "SettingsDialog", PhoneDialog)
    window._open_settings()
    assert window.current_page == "phone"
    assert not window._busy

    class CalibrateDialog(NavDialog):
        navigation_target = "calibrate_camera"

    monkeypatch.setattr(
        window, "_calibrate_camera", lambda: calls.append("calibrate_camera")
    )
    monkeypatch.setattr(main_window_module, "SettingsDialog", CalibrateDialog)
    window._open_settings()
    assert calls == ["integration", "calibrate_camera"]
    assert not window._busy

    class PreviewDialog(NavDialog):
        navigation_target = "preview"

    monkeypatch.setattr(main_window_module, "SettingsDialog", PreviewDialog)
    window._open_settings()
    assert window.current_page == "preview"
    assert not window._busy


# ---------------------------------------------------------------------------
# Printable generation actions
# ---------------------------------------------------------------------------


def test_main_window_generates_printable_boards_and_calibration_board(
    app, make_window, tmp_path, monkeypatch
):
    runtime, window = make_window()
    marker_dir = tmp_path / "markers"
    board_dir = tmp_path / "board"
    marker_dir.mkdir()
    board_dir.mkdir()
    choices = [str(marker_dir), str(board_dir)]
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: choices.pop(0) if choices else ""),
    )
    info: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args, **kwargs: info.append(args)
    )

    window._generate_marker_boards()
    assert window._busy
    assert _pump_until(app, lambda: not window._busy)
    assert (marker_dir / "boards.html").is_file()
    assert (marker_dir / "boards.pdf").is_file()
    assert (marker_dir / "README.txt").is_file()
    assert "boards.html" in (marker_dir / "README.txt").read_text(encoding="utf-8")
    assert info[-1][1] == "Marker boards"
    assert "Wrote" in info[-1][2]
    assert "Marker boards written" in window.statusBar().currentMessage()

    window._generate_calibration_board()
    assert window._busy
    assert _pump_until(app, lambda: not window._busy)
    assert (board_dir / "calibration-board.html").is_file()
    validate_config(runtime.config)
    html = (board_dir / "calibration-board.html").read_text(encoding="utf-8")
    assert "9 × 6 inner corners" in html
    assert "25.0 mm squares" in html
    assert info[-1][1] == "Calibration board"
    assert "Calibration board written" in window.statusBar().currentMessage()

    # Cancelling the folder picker does nothing.
    count = len(info)
    window._generate_marker_boards()
    window._generate_calibration_board()
    assert len(info) == count

    # Errors are surfaced instead of crashing the action.
    errors: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: errors.append(args)
    )
    monkeypatch.setattr(
        printables,
        "generate_calibration_board",
        lambda *a, **k: (_ for _ in ()).throw(printables.PrintableError("disk full")),
    )
    choices.append(str(board_dir))
    window._generate_calibration_board()
    assert _pump_until(app, lambda: not window._busy)
    assert errors and errors[-1][1] == "Calibration board"
    assert "disk full" in errors[-1][2]

    monkeypatch.setattr(
        printables,
        "generate_boards",
        lambda *a, **k: (_ for _ in ()).throw(printables.PrintableError("no space")),
    )
    choices.append(str(marker_dir))
    window._generate_marker_boards()
    assert _pump_until(app, lambda: not window._busy)
    assert errors and errors[-1][1] == "Marker boards"
    assert "no space" in errors[-1][2]


# ---------------------------------------------------------------------------
# SteamVR / OpenXR integration manager
# ---------------------------------------------------------------------------


@pytest.fixture
def integration_env(tmp_path, monkeypatch):
    xdg = tmp_path / "xdg"
    app_dir = tmp_path / "appconfig"
    xdg.mkdir()
    app_dir.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setenv("OPENVRCARDBOARD_CONFIG_DIR", str(app_dir))

    steamvr = tmp_path / "SteamVR"
    (steamvr / "drivers").mkdir(parents=True)
    (steamvr / "bin").mkdir()

    driver_source = tmp_path / "bundle_driver"
    binary = (
        driver_source
        / "bin"
        / integration.platform_dir()
        / integration.library_name()
    )
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake-driver-binary")
    (driver_source / "driver.vrdrivermanifest").write_text(
        '{"name": "openvrcardboard"}\n', encoding="utf-8"
    )

    openxr_prefix = tmp_path / "bundle_openxr"
    (openxr_prefix / "lib").mkdir(parents=True)
    (openxr_prefix / "lib" / "libopenxr_monado.so").write_bytes(b"runtime")
    (openxr_prefix / "lib" / "libmonado.so.25").write_bytes(b"monado")

    def fake_find_steamvr(explicit=None):
        if explicit is None:
            return steamvr
        candidate = Path(explicit).expanduser()
        if (candidate / "drivers").is_dir() and (candidate / "bin").is_dir():
            return candidate
        return None

    monkeypatch.setattr(integration, "find_steamvr", fake_find_steamvr)
    monkeypatch.setattr(
        integration, "bundled_paths", lambda: (driver_source, openxr_prefix)
    )
    return SimpleNamespace(
        base_dir=app_dir,
        state_path=app_dir / "integration.json",
        steamvr=steamvr,
        driver_source=driver_source,
        openxr_prefix=openxr_prefix,
        active_runtime=xdg / "openxr" / "1" / "active_runtime.json",
        xdg=xdg,
    )


def test_integration_dialog_exposes_accessible_names_and_descriptions(
    app, integration_env
):
    dialog = IntegrationDialog(
        AppConfig(), integration_env.base_dir, platform="linux"
    )
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    try:
        assert dialog.steamvr_status.accessibleName().startswith(
            "SteamVR: "
        )
        assert dialog.steamvr_status.accessibleName().endswith(
            dialog.steamvr_status.text()
        )
        assert dialog.summary_pill.accessibleName() == (
            f"Integration status: {dialog.summary_pill.text()}"
        )
        assert dialog.xr_app_status.accessibleName() == (
            f"XR application status: {dialog.xr_app_status.text()}"
        )
        assert dialog.openxr_hint.accessibleName() == (
            f"OpenXR runtime guidance: {dialog.openxr_hint.text()}"
        )
        assert dialog.xr_app_combo.accessibleName() == "OpenXR application"
        assert "desktop entries" in dialog.xr_app_combo.accessibleDescription()
        assert (
            dialog.xr_refresh_button.accessibleName()
            == "Scan XR applications"
        )
        assert (
            "desktop entries"
            in dialog.xr_refresh_button.accessibleDescription()
        )
        assert (
            dialog.xr_launch_button.accessibleName()
            == "Launch XR application"
        )
        assert "runtime" in dialog.xr_launch_button.accessibleDescription()
        assert dialog.steamvr_path.accessibleName() == "SteamVR folder"
        assert (
            "bin/ and drivers/"
            in dialog.steamvr_path.accessibleDescription()
        )
        assert (
            dialog.browse_button.accessibleName()
            == "Browse for SteamVR folder"
        )
        assert (
            "SteamVR folder"
            in dialog.browse_button.accessibleDescription()
        )
        assert (
            dialog.force_checkbox.accessibleName()
            == "Replace conflicting files"
        )
        assert (
            "back up and replace"
            in dialog.force_checkbox.accessibleDescription().lower()
        )
        assert (
            dialog.install_button.accessibleName()
            == "Install or repair integration"
        )
        assert "SteamVR driver" in dialog.install_button.accessibleDescription()
        assert dialog.uninstall_button.accessibleName() == "Remove integration"
        assert (
            "Full clean uninstall"
            in dialog.uninstall_button.accessibleDescription()
        )
        assert (
            dialog.refresh_button.accessibleName()
            == "Refresh integration status"
        )
        assert (
            "SteamVR detection"
            in dialog.refresh_button.accessibleDescription()
        )
        assert (
            dialog.close_button.accessibleName()
            == "Close integration window"
        )
        assert (
            "integration operation"
            in dialog.close_button.accessibleDescription()
        )

        probe = QPushButton("Probe")
        probe_row = dialog._labelled_row(
            "Probe label", "Probe description", probe
        )
        assert probe.accessibleName() == "Probe label"
        assert probe.accessibleDescription() == "Probe description"
        probe_row.deleteLater()

        dialog._set_openxr_guidance(
            "Register it so OpenXR applications can use it.",
            "register",
            "Register OpenXR runtime",
        )
        assert (
            dialog.openxr_button.accessibleName()
            == "Register OpenXR runtime"
        )
        assert (
            dialog.openxr_button.accessibleDescription()
            == "Register it so OpenXR applications can use it."
        )
        assert dialog.openxr_hint.accessibleName() == (
            "OpenXR runtime guidance: "
            "Register it so OpenXR applications can use it."
        )
    finally:
        dialog.close()


def test_integration_dialog_clears_refresh_warning_after_recovery(
    app, integration_env, monkeypatch
):
    env = integration_env
    original_status = integration.status
    failure = {"active": True}

    def flaky_status(*args, **kwargs):
        if failure["active"]:
            raise RuntimeError("state unreadable")
        return original_status(*args, **kwargs)

    monkeypatch.setattr(integration, "status", flaky_status)
    dialog = IntegrationDialog(AppConfig(), env.base_dir, platform="linux")
    dialog.show()
    try:
        _wait_for_integration_dialog(app, dialog)
        assert (
            "Could not read integration state: state unreadable"
            in dialog.result_label.text()
        )
        assert not dialog.result_banner.isHidden()
        failure["active"] = False
        dialog.refresh_button.click()
        app.processEvents()
        assert dialog.result_label.text() == ""
        assert dialog.result_banner.isHidden()

        dialog._show_result("Integration installed.", "ok")
        dialog.refresh_button.click()
        app.processEvents()
        assert dialog.result_label.text() == "Integration installed."
        assert not dialog.result_banner.isHidden()
    finally:
        dialog.close()


def test_integration_dialog_discovers_steamvr_once_per_refresh(
    app, integration_env, monkeypatch
):
    env = integration_env
    calls = []
    real_find = integration.find_steamvr

    def counting_find(explicit=None):
        calls.append(explicit)
        return real_find(explicit)

    monkeypatch.setattr(integration, "find_steamvr", counting_find)
    dialog = IntegrationDialog(AppConfig(), env.base_dir, platform="linux")
    try:
        _wait_for_integration_dialog(app, dialog)
        assert calls == [None]
        assert f"Found at {env.steamvr}" in dialog.steamvr_status.text()
        dialog.refresh_button.click()
        assert calls == [None, None]
        assert f"Found at {env.steamvr}" in dialog.steamvr_status.text()
    finally:
        dialog.close()


def test_integration_dialog_opening_is_async_and_ignores_stale_results(
    app, integration_env, monkeypatch
):
    from openvrcardboard import xr_apps

    env = integration_env
    real_status_and_steamvr = integration.status_and_steamvr
    status_calls: list[int] = []
    status_started = threading.Event()
    release_status = threading.Event()

    def slow_status_and_steamvr(*args, **kwargs):
        status_calls.append(1)
        if len(status_calls) == 1:
            status_started.set()
            release_status.wait(5.0)
            return integration.InstallState(installed=True), env.steamvr
        return real_status_and_steamvr(*args, **kwargs)

    monkeypatch.setattr(
        integration, "status_and_steamvr", slow_status_and_steamvr
    )

    fresh = xr_apps.XRApplication("fresh.desktop", "Fresh XR", ("fresh-xr",))
    stale = xr_apps.XRApplication("stale.desktop", "Stale XR", ("stale-xr",))
    xr_calls: list[int] = []
    xr_started = threading.Event()
    release_xr = threading.Event()

    def slow_discover():
        xr_calls.append(1)
        if len(xr_calls) == 1:
            xr_started.set()
            release_xr.wait(5.0)
            return [stale]
        return [fresh]

    monkeypatch.setattr(xr_apps, "discover_xr_applications", slow_discover)
    status_emitted = threading.Event()
    xr_emitted = threading.Event()
    dialog = IntegrationDialog(AppConfig(), env.base_dir, platform="linux")
    dialog.status_loaded.connect(lambda *args: status_emitted.set())
    dialog.xr_apps_loaded.connect(lambda *args: xr_emitted.set())
    try:
        # Construction returns before either background scan even starts.
        assert dialog.summary_pill.text() == "Checking…"
        assert dialog.xr_app_status.text() == "Scanning…"
        assert not dialog.install_button.isEnabled()
        assert not dialog.uninstall_button.isEnabled()
        assert not dialog.xr_launch_button.isEnabled()
        app.processEvents()
        # The event loop starts both background scans, which block here.
        assert status_started.wait(1.0)
        assert xr_started.wait(1.0)
        assert dialog.summary_pill.text() == "Checking…"
        assert dialog.xr_app_status.text() == "Scanning…"
        assert not dialog.install_button.isEnabled()
        assert not dialog.uninstall_button.isEnabled()
        assert not dialog.xr_launch_button.isEnabled()

        # Manual actions stay synchronous and supersede the pending scans.
        dialog.refresh_button.click()
        assert dialog.summary_pill.text() == "Not installed"
        assert f"Found at {env.steamvr}" in dialog.steamvr_status.text()
        dialog.xr_refresh_button.click()
        assert dialog.xr_app_combo.count() == 1
        assert dialog.xr_app_combo.currentText() == "Fresh XR"

        # Releasing the stale initial scans must not overwrite newer results.
        release_status.set()
        release_xr.set()
        assert _pump_until(
            app, lambda: status_emitted.is_set() and xr_emitted.is_set()
        )
        app.processEvents()
        assert dialog.summary_pill.text() == "Not installed"
        assert dialog.xr_app_combo.count() == 1
        assert dialog.xr_app_combo.currentText() == "Fresh XR"
    finally:
        release_status.set()
        release_xr.set()
        dialog.close()


def test_integration_dialog_reports_initial_xr_scan_failure(
    app, integration_env, monkeypatch
):
    from openvrcardboard import xr_apps

    def fail():
        raise RuntimeError("scan failed")

    monkeypatch.setattr(xr_apps, "discover_xr_applications", fail)
    dialog = IntegrationDialog(
        AppConfig(), integration_env.base_dir, platform="linux"
    )
    try:
        assert _pump_until(
            app,
            lambda: "Could not scan XR applications: scan failed"
            in dialog.xr_app_status.text(),
        )
        assert not dialog.xr_launch_button.isEnabled()
    finally:
        dialog.close()


def test_integration_dialog_installs_and_uninstalls(
    app, integration_env, monkeypatch
):
    env = integration_env
    config = AppConfig()
    dialog = IntegrationDialog(config, env.base_dir, platform="linux")
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    try:
        assert dialog.state_path == env.state_path
        assert dialog.summary_pill.text() == "Not installed"
        assert dialog.summary_pill.tone() == "muted"
        assert f"Found at {env.steamvr}" in dialog.steamvr_status.text()
        assert dialog.driver_status.text() == "Not installed"
        assert dialog.openxr_status.text() == "Not registered"
        assert not dialog.openxr_hint.isHidden()
        assert "available but not registered" in dialog.openxr_hint.text()
        assert not dialog.openxr_button.isHidden()
        assert dialog.openxr_button.text() == "Register OpenXR runtime"
        assert "bundled driver available" in dialog.bundled_status.text()
        assert "bundled OpenXR runtime available" in dialog.bundled_status.text()
        assert dialog.install_button.isEnabled()
        assert not dialog.uninstall_button.isEnabled()
        assert dialog.connectivity_status.text() == "Checking…"
        assert dialog._busy is False
        assert dialog._last_state is not None and not dialog._last_state.installed

        connected_status = _status(
            driver_connected=True, driver_status={"device_count": 2}
        )
        live_status = {"value": connected_status}
        dialog.attach_runtime(
            SimpleNamespace(status=lambda: live_status["value"])
        )
        assert "SteamVR driver connected" in dialog.connectivity_status.text()
        assert "2 tracked device(s)" in dialog.connectivity_status.text()
        assert "OpenXR is disabled" not in dialog.connectivity_status.text()
        live_status["value"] = _status(driver_connected=False)
        dialog.refresh_button.click()
        assert dialog.connectivity_status.text() == "Not connected"
        live_status["value"] = connected_status
        dialog.refresh_button.click()
        assert "SteamVR driver connected" in dialog.connectivity_status.text()

        warning_calls: list[tuple] = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *args, **kwargs: warning_calls.append(args)
        )
        dialog.steamvr_path.setText(str(env.base_dir / "missing-steamvr"))
        dialog.refresh_button.click()
        assert "Not detected" in dialog.steamvr_status.text()
        dialog.install_button.click()
        assert warning_calls and "was not found" in warning_calls[-1][2]
        assert not dialog._busy
        dialog.steamvr_path.clear()
        dialog.refresh_button.click()
        assert f"Found at {env.steamvr}" in dialog.steamvr_status.text()

        questions: list[int] = []
        answer = {"value": QMessageBox.StandardButton.Yes}
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *args, **kwargs: (questions.append(1), answer["value"])[1],
        )
        critical: list[tuple] = []
        monkeypatch.setattr(
            QMessageBox, "critical", lambda *args, **kwargs: critical.append(args)
        )

        dialog.install_button.click()
        assert dialog._busy
        assert not dialog.install_button.isEnabled()
        assert not dialog.uninstall_button.isEnabled()
        assert not dialog.refresh_button.isEnabled()
        assert not dialog.close_button.isEnabled()
        dialog.close()
        assert dialog.isVisible()
        assert dialog._busy
        assert "Wait for the current integration operation" in dialog.result_label.text()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert dialog.close_button.isEnabled()
        assert not critical
        state = integration.status(env.state_path)
        assert state.installed
        assert Path(state.driver, "driver.vrdrivermanifest").is_file()
        assert env.active_runtime.is_file()
        assert dialog.summary_pill.text() == "Installed"
        assert dialog.summary_pill.tone() == "ok"
        assert dialog.driver_status.text().startswith("Installed at")
        assert dialog.openxr_status.text().startswith("Registered at")
        assert dialog.openxr_hint.isHidden()
        assert dialog.openxr_button.isHidden()
        assert dialog.install_button.isEnabled()
        assert dialog.uninstall_button.isEnabled()
        assert "Integration installed" in dialog.result_label.text()
        assert "Integration installed" in dialog.result_label.text()

        # Declining removal keeps everything installed.
        answer["value"] = QMessageBox.StandardButton.No
        dialog.uninstall_button.click()
        app.processEvents()
        assert not dialog._busy
        assert env.state_path.exists()
        assert dialog.summary_pill.text() == "Installed"

        answer["value"] = QMessageBox.StandardButton.Yes
        dialog.uninstall_button.click()
        assert dialog._busy
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert not env.state_path.exists()
        assert not (env.steamvr / "drivers" / "openvrcardboard").exists()
        assert not env.active_runtime.exists()
        assert dialog.summary_pill.text() == "Not installed"
        assert dialog.driver_status.text() == "Not installed"
        assert dialog.openxr_status.text() == "Not registered"
        assert not dialog.uninstall_button.isEnabled()
        assert "removed" in dialog.result_label.text().lower()
        assert questions
    finally:
        dialog.close()



def test_integration_dialog_missing_bundle_and_failure(
    app, integration_env, tmp_path, monkeypatch
):
    env = integration_env
    monkeypatch.setattr(integration, "bundled_paths", lambda: (None, None))
    bundled_missing = IntegrationDialog(AppConfig(), env.base_dir, platform="linux")
    try:
        _wait_for_integration_dialog(app, bundled_missing)
        assert "no bundled driver found" in bundled_missing.bundled_status.text()
        assert "no bundled OpenXR runtime found" in bundled_missing.bundled_status.text()
        assert "missing" in bundled_missing.openxr_status.text()
        assert not bundled_missing.openxr_hint.isHidden()
        hint = bundled_missing.openxr_hint.text().lower()
        assert "portable" in hint
        assert "build" not in hint
        assert bundled_missing.openxr_button.isHidden()
        assert not bundled_missing.install_button.isEnabled()
        assert not bundled_missing.uninstall_button.isEnabled()
    finally:
        bundled_missing.close()

    # Restore bundled paths and create a conflicting foreign driver folder.
    monkeypatch.setattr(
        integration,
        "bundled_paths",
        lambda: (env.driver_source, env.openxr_prefix),
    )
    foreign = env.steamvr / "drivers" / "openvrcardboard"
    foreign.mkdir()
    (foreign / "important.txt").write_text("keep me", encoding="utf-8")

    critical: list[tuple] = []
    warning: list[tuple] = []
    questions: list[tuple] = []
    answer = {"value": QMessageBox.StandardButton.Yes}
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: critical.append(args)
    )
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: warning.append(args)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (questions.append(args), answer["value"])[1],
    )

    config = AppConfig()
    config.openxr.enabled = False
    dialog = IntegrationDialog(config, env.base_dir, platform="linux")
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    try:
        assert not warning and not critical
        dialog.install_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert critical
        assert "Could not complete" in dialog.result_label.text()
        assert (foreign / "important.txt").read_text(encoding="utf-8") == "keep me"
        assert "Not installed" in dialog.summary_pill.text()

        # Forcing replacement asks for confirmation and then installs.
        dialog.force_checkbox.setChecked(True)
        dialog.install_button.click()
        assert questions and "replaces an existing SteamVR driver folder" in questions[-1][2]
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert dialog.summary_pill.text() == "Installed"
        assert not (foreign / "important.txt").exists()
        assert dialog._last_state is not None
        assert dialog._last_state.driver_backup

        status = _status(driver_connected=True)
        dialog.attach_runtime(SimpleNamespace(status=lambda: status))
        assert "OpenXR is disabled" in dialog.connectivity_status.text()
    finally:
        dialog.close()


def test_integration_dialog_registers_openxr_without_steamvr(
    app, integration_env, monkeypatch
):
    env = integration_env
    # Registration must work even when SteamVR is absent; the project's
    # entrypoint documents OpenXR as a standalone integration step.
    monkeypatch.setattr(integration, "find_steamvr", lambda *args, **kwargs: None)
    dialog = IntegrationDialog(AppConfig(), env.base_dir, platform="linux")
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    try:
        assert "Not detected" in dialog.steamvr_status.text()
        assert dialog.openxr_status.text() == "Not registered"
        assert dialog.openxr_button.text() == "Register OpenXR runtime"
        dialog.openxr_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        state = integration.status(env.state_path)
        assert state.openxr_active_runtime
        assert env.active_runtime.is_file()
        assert not state.driver
        assert dialog.openxr_status.text().startswith("Registered at")
        assert dialog.openxr_button.isHidden()
    finally:
        dialog.close()


def test_integration_dialog_treats_directory_runtime_as_missing_and_blocks_accept_when_busy(
    app, integration_env, monkeypatch
):
    env = integration_env
    active_directory = env.xdg / "openxr" / "1" / "active_runtime.json"
    active_directory.mkdir(parents=True)
    integration.InstallState(openxr_active_runtime=str(active_directory)).save(
        env.state_path
    )
    dialog = IntegrationDialog(AppConfig(), env.base_dir, platform="linux")
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    release = threading.Event()
    try:
        assert "file is missing" in dialog.openxr_status.text()
        assert dialog.summary_pill.text() == "Not installed"
        assert dialog.summary_pill.tone() == "muted"
        assert not dialog.uninstall_button.isEnabled()

        started = threading.Event()

        def slow_install(**kwargs):
            started.set()
            release.wait(2.0)
            return integration.InstallState()

        monkeypatch.setattr(integration, "install", slow_install)
        dialog.install_button.click()
        assert started.wait(1.0)
        assert dialog._busy
        dialog.accept()
        assert dialog.isVisible()
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert "Wait for the current integration operation" in dialog.result_label.text()
        release.set()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
    finally:
        release.set()
        dialog.close()


def test_integration_dialog_worker_emit_after_destroy_is_safe(
    app, integration_env
):
    dialog = IntegrationDialog(
        AppConfig(), integration_env.base_dir, platform="linux"
    )
    _wait_for_integration_dialog(app, dialog)
    emit_operation = dialog._emit_operation
    emit_status = dialog._emit_status_loaded
    emit_xr = dialog._emit_xr_apps_loaded
    dialog.deleteLater()
    _flush_deletes(app)
    # Workers finishing after the dialog was destroyed must not raise.
    emit_operation(None, "", "late failure")
    emit_status(
        1,
        integration.InstallState(),
        None,
        None,
        None,
        "",
    )
    emit_xr(1, [], "")


_OUR_RUNTIME_MANIFEST = (
    '{"runtime": {"name": "OpenVR Cardboard Monado", '
    '"library_path": "/tmp/libopenxr_monado.so"}}\n'
)
_OUR_MONADO_CONFIG = (
    '{"active": "remote", "remote": {"version": 0, "port": 4242, '
    '"view_count": 2, "w_pixels": 2400, "h_pixels": 1080, '
    '"w_meters": 0.13, "h_meters": 0.07}}\n'
)


def test_integration_dialog_detects_manual_install_without_record_and_cleans_up(
    app, integration_env, monkeypatch
):
    env = integration_env
    driver = env.steamvr / "drivers" / "openvrcardboard"
    binary = driver / "bin" / integration.platform_dir() / integration.library_name()
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"manual")
    (driver / "driver.vrdrivermanifest").write_text(
        '{"name": "openvrcardboard"}', encoding="utf-8"
    )
    env.active_runtime.parent.mkdir(parents=True)
    env.active_runtime.write_text(_OUR_RUNTIME_MANIFEST, encoding="utf-8")
    monado = env.xdg / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True)
    monado.write_text(_OUR_MONADO_CONFIG, encoding="utf-8")
    assert not env.state_path.exists()

    config = AppConfig()
    config.openxr.enabled = True
    dialog = IntegrationDialog(
        config, env.base_dir, platform="linux", config_home=env.xdg
    )
    invalidated: list[bool] = []

    class Runtime:
        def status(self):
            return _status()

        def invalidate_setup(self):
            invalidated.append(True)

    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    dialog.attach_runtime(Runtime())
    critical: list[tuple] = []
    prompts: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: critical.append(args)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (
            prompts.append(args),
            QMessageBox.StandardButton.Yes,
        )[1],
    )
    try:
        assert dialog.summary_pill.text() == "Installed"
        assert dialog.summary_pill.tone() == "ok"
        assert dialog.driver_status.text() == f"Installed at {driver}"
        assert dialog.openxr_status.text() == (
            f"Registered at {env.active_runtime}"
        )
        assert dialog.monado_status.text() == f"Configured at {monado}"
        assert "No original files were replaced" in dialog.backup_status.text()
        assert dialog.uninstall_button.isEnabled()

        dialog.uninstall_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert not critical
        assert prompts and "Full clean uninstall?" in prompts[-1][2]
        assert invalidated == [True]
        assert not env.state_path.exists()
        assert not driver.exists()
        assert not env.active_runtime.exists()
        assert not monado.exists()
        assert not dialog.uninstall_button.isEnabled()
        assert dialog.summary_pill.text() == "Not installed"
        assert "backups cleaned up" in dialog.result_label.text()
    finally:
        dialog.close()


def test_integration_dialog_foreign_files_and_optional_force_uninstall(
    app, integration_env, monkeypatch
):
    env = integration_env
    driver = env.steamvr / "drivers" / "openvrcardboard"
    driver.mkdir()
    (driver / "driver.vrdrivermanifest").write_text(
        '{"name": "other-driver"}', encoding="utf-8"
    )
    (driver / "keep.txt").write_text("original", encoding="utf-8")
    env.active_runtime.parent.mkdir(parents=True)
    env.active_runtime.write_text(
        '{"runtime": {"name": "SteamVR"}}', encoding="utf-8"
    )
    monado = env.xdg / "monado" / "config_v0.json"
    monado.parent.mkdir(parents=True)
    monado.write_text('{"active": "other", "keep": true}', encoding="utf-8")

    config = AppConfig()
    config.openxr.enabled = True
    dialog = IntegrationDialog(
        config, env.base_dir, platform="linux", config_home=env.xdg
    )
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    critical: list[tuple] = []
    prompts: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: critical.append(args)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (
            prompts.append(args),
            QMessageBox.StandardButton.Yes,
        )[1],
    )
    try:
        assert dialog.summary_pill.text() == "Not installed"
        assert "belongs to another driver" in dialog.driver_status.text()
        assert "Replace conflicting files" in dialog.driver_status.text()
        assert "Another OpenXR runtime is registered" in dialog.openxr_status.text()
        assert "Existing configuration at" in dialog.monado_status.text()
        assert dialog.backup_status.text() == "None"
        assert not dialog.uninstall_button.isEnabled()

        dialog.force_checkbox.setChecked(True)
        dialog.install_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert not critical
        assert prompts and (
            "replaces an existing SteamVR driver folder" in prompts[-1][2]
        )
        assert dialog.summary_pill.text() == "Installed"
        assert "backups cleaned up" not in dialog.result_label.text()
        assert (
            "Original files backed up: SteamVR driver, OpenXR registration, "
            "Monado configuration"
        ) in dialog.backup_status.text()
        state = integration.status(
            env.state_path, steamvr=env.steamvr, config_home=env.xdg
        )
        assert state.driver_present and state.driver_backup
        assert state.openxr_registered and state.openxr_active_backup
        assert state.monado_configured and state.monado_config_backup

        # Conflicting files appear again after installation. Without opting in
        # to replacement, uninstall leaves them and keeps the saved backups.
        shutil.rmtree(driver)
        driver.mkdir()
        (driver / "driver.vrdrivermanifest").write_text(
            '{"name": "intruder"}', encoding="utf-8"
        )
        (driver / "keep.txt").write_text("intruder", encoding="utf-8")
        env.active_runtime.write_text(
            '{"runtime": {"name": "OtherRuntime"}}', encoding="utf-8"
        )
        monado.write_text('{"active": "other2"}', encoding="utf-8")
        dialog.refresh_button.click()
        app.processEvents()
        assert dialog.summary_pill.text() == "Cleanup available"
        assert dialog.summary_pill.tone() == "warn"

        dialog.force_checkbox.setChecked(False)
        dialog.uninstall_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert not critical
        assert "Full clean uninstall?" in prompts[-1][2]
        assert (
            "conflicting files or backups remain untouched"
            in dialog.result_label.text()
        )
        assert dialog.summary_pill.text() == "Cleanup available"
        assert (driver / "keep.txt").read_text(encoding="utf-8") == "intruder"
        assert env.active_runtime.read_text(encoding="utf-8") == (
            '{"runtime": {"name": "OtherRuntime"}}'
        )
        assert monado.read_text(encoding="utf-8") == '{"active": "other2"}'
        assert dialog.uninstall_button.isEnabled()

        dialog.force_checkbox.setChecked(True)
        dialog.uninstall_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert not critical
        assert "Replace conflicting files during the full clean uninstall?" in (
            prompts[-1][2]
        )
        assert "backups cleaned up" in dialog.result_label.text()
        assert not env.state_path.exists()
        assert (driver / "keep.txt").read_text(encoding="utf-8") == "original"
        assert (driver / "driver.vrdrivermanifest").read_text(
            encoding="utf-8"
        ) == '{"name": "other-driver"}'
        assert env.active_runtime.read_text(encoding="utf-8") == (
            '{"runtime": {"name": "SteamVR"}}'
        )
        assert monado.read_text(encoding="utf-8") == (
            '{"active": "other", "keep": true}'
        )
        assert not (env.steamvr / ".openvrcardboard-backups").exists()
        assert not (env.base_dir / "backups").exists()
        assert dialog.summary_pill.text() == "Not installed"
        assert dialog.backup_status.text() == "None"
        assert not dialog.uninstall_button.isEnabled()
    finally:
        dialog.close()


def test_integration_dialog_offers_cleanup_for_backup_only_state(
    app, integration_env, monkeypatch
):
    env = integration_env
    previous = env.steamvr / "drivers" / "openvrcardboard"
    previous.mkdir()
    (previous / "driver.vrdrivermanifest").write_text(
        '{"name": "previous-driver"}', encoding="utf-8"
    )
    integration.install(
        driver_source=env.driver_source,
        steamvr=env.steamvr,
        install_driver=True,
        register_openxr=False,
        force=True,
        state_path=env.state_path,
        config_home=env.xdg,
    )
    installed = env.steamvr / "drivers" / "openvrcardboard"
    shutil.rmtree(installed)
    env.state_path.unlink()
    assert not installed.exists()

    dialog = IntegrationDialog(
        AppConfig(), env.base_dir, platform="linux", config_home=env.xdg
    )
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    critical: list[tuple] = []
    prompts: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: critical.append(args)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (
            prompts.append(args),
            QMessageBox.StandardButton.Yes,
        )[1],
    )
    try:
        assert dialog.summary_pill.text() == "Cleanup available"
        assert dialog.summary_pill.tone() == "warn"
        assert dialog.driver_status.text() == "Not installed"
        assert "press Remove integration to finish cleaning up" in (
            dialog.backup_status.text()
        )
        assert dialog.uninstall_button.isEnabled()

        dialog.uninstall_button.click()
        assert _pump_until(app, lambda: not dialog._busy, timeout=5.0)
        assert not critical
        assert prompts and "Full clean uninstall?" in prompts[-1][2]
        assert (
            previous / "driver.vrdrivermanifest"
        ).read_text(encoding="utf-8") == '{"name": "previous-driver"}'
        assert not (env.steamvr / ".openvrcardboard-backups").exists()
        assert not env.state_path.exists()
        assert dialog.summary_pill.text() == "Not installed"
        assert dialog.backup_status.text() == "None"
        assert not dialog.uninstall_button.isEnabled()
        assert "backups cleaned up" in dialog.result_label.text()
    finally:
        dialog.close()


# ---------------------------------------------------------------------------
# Calibration wizard and phone camera calibration
# ---------------------------------------------------------------------------


class _FakeCalibrationSource:
    def __init__(self, frame=None, error: str = ""):
        self.frame = frame
        self.error = error
        self.started = 0
        self.stopped = 0

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def latest_copy(self):
        return self.frame

    def stats(self):
        return SimpleNamespace(last_error=self.error)


def _wait_for_ui(app, predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for UI work"
        app.processEvents()
        time.sleep(0.005)


def _corners(offset: float = 0.0) -> np.ndarray:
    points = np.zeros((54, 1, 2), dtype=np.float32)
    points[:, 0, 0] = np.linspace(20.0, 300.0, 54) + offset
    points[:, 0, 1] = np.linspace(10.0, 200.0, 54)
    return points


def test_calibration_dialog_rejects_synthetic_camera():
    with pytest.raises(RuntimeError, match="synthetic"):
        CalibrationDialog(CameraConfig(source="synthetic"))


def test_calibration_dialog_enter_does_not_cancel(app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    dialog.show()
    app.processEvents()
    try:
        assert dialog.finish_button.isDefault()
        assert dialog.finish_button.autoDefault()
        assert not dialog.cancel_button.autoDefault()
        assert not dialog.capture_button.autoDefault()
        assert not dialog.reset_button.autoDefault()
        dialog.board_cols.setFocus()
        app.processEvents()
        QTest.keyClick(dialog.board_cols.lineEdit(), Qt.Key.Key_Return)
        app.processEvents()
        assert dialog.isVisible()
        assert dialog.board_cols.value() == config.calibration_board_cols
    finally:
        dialog.close()


def test_calibration_dialog_c_key_captures_current_view(app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    dialog.show()
    dialog.activateWindow()
    app.processEvents()
    try:
        dialog._last_corners = _corners()
        dialog.board_cols.setFocus()
        app.processEvents()
        QTest.keyClick(dialog, Qt.Key.Key_C)
        app.processEvents()
        assert len(dialog.views) == 1
        assert dialog.board_cols.value() == config.calibration_board_cols
        assert "C" in dialog.capture_button.toolTip()
        assert dialog.capture_button.accessibleName() == "Capture view"
        assert "C" in dialog.capture_button.accessibleDescription()
        assert dialog.reset_button.accessibleName() == "Reset views"
        assert dialog.board_cols.accessibleName() == "Board inner corner columns"
        assert dialog.board_rows.accessibleName() == "Board inner corner rows"
        assert (
            "inner corners"
            in dialog.board_cols.accessibleDescription().lower()
        )
        assert (
            "inner corners"
            in dialog.board_rows.accessibleDescription().lower()
        )
        assert dialog.square_mm.accessibleName() == "Chessboard square edge length"
        assert (
            "ruler"
            in dialog.square_mm.accessibleDescription().lower()
        )
        assert dialog.min_views.accessibleName() == "Minimum calibration views"
        assert (
            dialog.preview.accessibleName() == "Chessboard calibration preview"
        )
        assert (
            dialog.progress.accessibleName() == "Calibration capture progress"
        )
        assert "1 of" in dialog.progress.accessibleDescription()
        assert dialog.views_label.text() == "1"
        assert dialog.status_pill.accessibleName() == "Calibration status: Starting"
        assert dialog.quality_pill.accessibleName() == (
            "Calibration quality: Need 3+"
        )
        assert dialog.views_label.accessibleName() == "Views captured: 1"
        assert dialog.status.accessibleName() == (
            f"Calibration message: {dialog.status.text()}"
        )
        assert dialog.quality_hint.accessibleName() == (
            f"Coverage guidance: {dialog.quality_hint.text()}"
        )
    finally:
        dialog.close()


def test_calibration_dialog_collects_resets_and_auto_captures(app, tmp_path):
    config = CameraConfig(
        source="webcam",
        width=640,
        height=480,
        calibration_board_cols=9,
        calibration_board_rows=6,
        calibration_square_mm=25.0,
        calibration_min_views=4,
    )
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(
        config,
        base_dir=tmp_path,
        source=source,
        waiting_message="Waiting for the phone camera stream…",
    )
    dialog.show()
    app.processEvents()
    try:
        assert source.started == 1
        assert dialog.windowTitle() == "Camera calibration"
        assert dialog.board_cols.value() == 9
        assert dialog.board_rows.value() == 6
        assert dialog.square_mm.value() == pytest.approx(25.0)
        assert dialog.min_views.value() == 4
        assert dialog.views_label.text() == "0"
        assert dialog.progress.maximum() == 4
        assert dialog.progress.value() == 0
        assert not dialog.finish_button.isEnabled()
        assert dialog.quality_pill.text() == "Need 3+"
        assert dialog.quality_pill.accessibleName() == (
            "Calibration quality: Need 3+"
        )
        assert "Waiting for the phone camera stream" in dialog.status.text()
        assert dialog.auto_capture.isChecked() is True

        corners = _corners()
        for index in range(3):
            dialog._add_view(corners + index)
        assert dialog.views_label.text() == "3"
        assert dialog.views_label.accessibleName() == "Views captured: 3"
        assert dialog.progress.value() == 3
        assert dialog.quality_pill.text() == "Collecting"
        assert dialog.quality_pill.accessibleName() == (
            "Calibration quality: Collecting"
        )
        assert dialog.status.accessibleName() == (
            f"Calibration message: {dialog.status.text()}"
        )
        assert dialog.quality_hint.accessibleName() == (
            f"Coverage guidance: {dialog.quality_hint.text()}"
        )
        assert dialog.finish_button.isEnabled()
        assert "1 more for a solid calibration" in dialog.status.text()
        dialog._add_view(corners + 3)
        assert dialog.quality_pill.text() == "Ready"
        assert dialog.quality_pill.accessibleName() == (
            "Calibration quality: Ready"
        )
        assert dialog.progress.value() == 4
        assert "ready to calibrate" in dialog.status.text()

        dialog.reset_button.click()
        assert dialog.views == []
        assert dialog.views_label.text() == "0"
        assert dialog.views_label.accessibleName() == "Views captured: 0"
        assert dialog.progress.value() == 0
        assert dialog.quality_pill.text() == "Need 3+"
        assert dialog.quality_pill.accessibleName() == (
            "Calibration quality: Need 3+"
        )
        assert not dialog.finish_button.isEnabled()

        # Automatic capture needs three stable frames after the first sample.
        dialog._last_capture_time = 0.0
        for _ in range(3):
            dialog._consider_capture(corners)
            assert dialog.views == []
        dialog._consider_capture(corners)
        assert len(dialog.views) == 1
        assert dialog.views_label.text() == "1"

        # Manual mode never captures on its own.
        dialog.reset_button.click()
        dialog.auto_capture.setChecked(False)
        dialog._last_capture_time = 0.0
        for _ in range(5):
            dialog._consider_capture(corners)
        assert dialog.views == []
    finally:
        dialog.close()


def test_calibration_dialog_reset_clears_capture_cooldown(app, tmp_path):
    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    dialog.show()
    app.processEvents()
    try:
        dialog._last_corners = _corners()
        dialog._stable_frames = 2
        dialog._last_capture_time = time.monotonic()
        dialog.reset_button.click()
        assert dialog.views == []
        assert dialog._last_corners is None
        assert dialog._stable_frames == 0
        assert dialog._last_capture_time == 0.0
    finally:
        dialog.close()


def test_calibration_dialog_board_size_change_clears_views_and_fixes_bgr(
    app, tmp_path
):
    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    try:
        corners = _corners()
        dialog._add_view(corners)
        dialog._last_corners = corners
        dialog.board_cols.setValue(dialog.board_cols.value() + 1)
        assert dialog.views == []
        assert dialog._last_corners is None
        assert dialog.views_label.text() == "0"
        assert not dialog.finish_button.isEnabled()

        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[:, :, 0] = 255  # OpenCV BGR blue
        qimage = calibration_dialog_module._qimage(image)
        pixel = qimage.pixelColor(0, 0)
        assert (pixel.red(), pixel.green(), pixel.blue()) == (0, 0, 255)
    finally:
        dialog.close()


def test_calibration_dialog_board_change_discards_pending_detection(
    app, tmp_path
):
    from concurrent.futures import Future

    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    try:
        future: Future = Future()
        assert future.set_running_or_notify_cancel()
        dialog._detect_future = future
        dialog.board_cols.setValue(dialog.board_cols.value() + 1)
        assert dialog._detect_future is None

        # A result from the old board dimensions must not be consumed.
        future.set_result((_corners(), np.zeros((2, 2, 3), dtype=np.uint8)))
        dialog._consume_detection(future)
        dialog._on_detection_finished(
            (
                dialog._generation,
                future,
                (_corners(), np.zeros((2, 2, 3), dtype=np.uint8)),
            )
        )
        assert dialog._last_corners is None
        assert dialog.views == []
        assert dialog.views_label.text() == "0"
    finally:
        dialog.close()


def test_calibration_dialog_tick_preview_error_and_board_detection(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource(error="camera disconnected")
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog.show()
    app.processEvents()
    # Drive the frame loop explicitly so queued worker signals are consumed
    # deterministically instead of racing the 80 ms timer.
    dialog._timer.stop()
    try:
        dialog._tick()
        assert dialog.status.text() == "camera disconnected"
        assert dialog.status_pill.text() == "Camera error"
        assert dialog.status_pill.tone() == "bad"

        frame = SimpleNamespace(
            image=np.zeros((120, 160, 3), dtype=np.uint8),
            width=160,
            height=120,
            timestamp=0.0,
            sequence=1,
            source="phone",
        )
        source.frame = frame
        source.error = ""
        monkeypatch.setattr(
            calibration_dialog_module,
            "detect_chessboard",
            lambda gray, cols, rows: _corners(),
        )
        for _ in range(4):
            dialog._tick()
            _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert dialog.status_pill.text() == "Board detected"
        assert dialog.status_pill.tone() == "ok"
        assert len(dialog.views) == 1
        assert dialog.views_label.text() == "1"
        assert dialog.preview.has_frame() is True

        monkeypatch.setattr(
            calibration_dialog_module,
            "detect_chessboard",
            lambda gray, cols, rows: None,
        )
        dialog._tick()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert dialog.status_pill.text() == "Searching"
        assert dialog.status_pill.tone() == "warn"
        # Losing the board clears manual capture corners so an old pose is
        # never added to the collection.
        assert dialog._last_corners is None
        dialog.auto_capture.setChecked(False)
        views_before = len(dialog.views)
        dialog.capture_button.click()
        assert len(dialog.views) == views_before
        assert "No chessboard detected" in dialog.status.text()
    finally:
        dialog.close()


def test_calibration_dialog_clears_stale_corners_when_frames_stop(
    app, tmp_path
):
    config = CameraConfig(source="webcam", width=160, height=120)
    frame = SimpleNamespace(
        image=np.zeros((120, 160, 3), dtype=np.uint8),
        width=160,
        height=120,
        timestamp=0.0,
        sequence=1,
        source="phone",
    )
    source = _FakeCalibrationSource(frame=frame, error="camera disconnected")
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    try:
        dialog._last_corners = _corners()
        dialog._stable_frames = 2
        source.frame = None
        dialog._tick()
        assert dialog.status.text() == "camera disconnected"
        assert dialog._last_corners is None
        assert dialog._stable_frames == 0

        dialog._last_corners = _corners()
        dialog._stable_frames = 1
        source.error = ""
        dialog._tick()
        assert dialog._last_corners is None
        assert dialog._stable_frames == 0
    finally:
        dialog.close()


def test_calibration_dialog_clears_stale_corners_on_detection_failure(
    app, tmp_path
):
    from concurrent.futures import Future

    config = CameraConfig(source="webcam", width=160, height=120)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    try:
        dialog._last_corners = _corners()
        dialog._stable_frames = 2
        future: Future = Future()
        future.set_exception(RuntimeError("detector crashed"))
        dialog._detect_future = future
        dialog._consume_detection(future)
        assert dialog._detect_future is None
        assert dialog._last_corners is None
        assert dialog._stable_frames == 0
        assert "Calibration frame failed: detector crashed" in dialog.status.text()
        assert dialog.status_pill.tone() == "bad"
    finally:
        dialog.close()


def test_calibration_dialog_offloads_detection_and_solving(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    source = _FakeCalibrationSource(
        frame=SimpleNamespace(
            image=np.zeros((120, 160, 3), dtype=np.uint8),
            width=160,
            height=120,
            timestamp=0.0,
            sequence=1,
            source="phone",
        )
    )
    store = CameraCalibrationStore(tmp_path / "phone_calibrations.json")
    dialog = CalibrationDialog(
        config,
        base_dir=tmp_path,
        source=source,
        store=store,
        camera_key="phone-rear-0",
        camera_name="Rear camera",
    )
    dialog._timer.stop()
    main_ident = threading.get_ident()
    detect_threads: list[int] = []

    def fake_detect(gray, cols, rows):
        detect_threads.append(threading.get_ident())
        return _corners()

    monkeypatch.setattr(
        calibration_dialog_module, "detect_chessboard", fake_detect
    )
    release = threading.Event()
    solve_threads: list[int] = []

    def fake_calibrate(*args):
        solve_threads.append(threading.get_ident())
        assert release.wait(2.0)
        return (
            CameraModel(160, 120, 130.0, 130.0, 80.0, 60.0),
            0.4,
            np.array([0.4, 0.4, 0.4]),
        )

    monkeypatch.setattr(
        calibration_dialog_module, "calibrate_camera_views", fake_calibrate
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    try:
        dialog._tick()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert detect_threads and detect_threads[0] != main_ident
        assert dialog.preview.has_frame() is True

        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        # Solving runs in the background: the click returns immediately while
        # the worker is still blocked.
        dialog.finish_button.click()
        assert dialog._busy_solving is True
        assert not dialog.finish_button.isEnabled()
        assert "Solving camera intrinsics" in dialog.status.text()
        assert not solve_threads or solve_threads[0] != main_ident
        release.set()
        _wait_for_ui(
            app, lambda: dialog.result() == QDialog.DialogCode.Accepted
        )
        assert solve_threads and solve_threads[0] != main_ident
    finally:
        release.set()
        dialog.close()


def test_calibration_dialog_reports_solver_failure_without_blocking(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    errors: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: errors.append(args)
    )

    def failing_calibrate(*args):
        raise ValueError("not enough varied views")

    monkeypatch.setattr(
        calibration_dialog_module, "calibrate_camera_views", failing_calibrate
    )
    try:
        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        dialog.finish_button.click()
        _wait_for_ui(app, lambda: not dialog._busy_solving)
        assert errors and "not enough varied views" in errors[-1][2]
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert dialog.finish_button.isEnabled()
        assert dialog.capture_button.isEnabled()
        assert dialog.reset_button.isEnabled()
    finally:
        dialog.close()


def test_calibration_dialog_saves_to_store_and_accepts(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=640,
        height=480,
        calibration_min_views=3,
    )
    source = _FakeCalibrationSource()
    store = CameraCalibrationStore(tmp_path / "phone_calibrations.json")
    calls: list[tuple] = []

    def fake_calibrate(views, image_size, cols, rows, square_mm):
        calls.append((len(views), image_size, cols, rows, square_mm))
        model = CameraModel(640, 480, 520.0, 520.0, 320.0, 240.0)
        return model, 0.42, np.array([0.40, 0.42, 0.44])

    monkeypatch.setattr(
        calibration_dialog_module, "calibrate_camera_views", fake_calibrate
    )
    info: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args, **kwargs: info.append(args)
    )
    dialog = CalibrationDialog(
        config,
        base_dir=tmp_path,
        source=source,
        store=store,
        camera_key="phone-rear-0",
        camera_name="Rear camera",
    )
    try:
        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        dialog.finish_button.click()
        _wait_for_ui(
            app, lambda: dialog.result() == QDialog.DialogCode.Accepted
        )
        assert calls == [(3, (640, 480), config.calibration_board_cols, config.calibration_board_rows, config.calibration_square_mm)]
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.rms_error == pytest.approx(0.42)
        assert dialog.calibration_key == "phone-rear-0"
        assert dialog.calibration_file == store.path
        assert store.count() == 1
        assert store.get("phone-rear-0", 640, 480) is not None
        assert info and info[-1][1] == "Camera calibration"
        assert "Rear camera" in info[-1][2]
        assert "0.42 px" in info[-1][2]
        assert "excellent" in info[-1][2]
        # The injected source is owned by the caller and must not be stopped.
        assert source.stopped == 0
    finally:
        dialog.close()


def test_calibration_dialog_saves_to_file_and_warns_on_few_views(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=640,
        height=480,
        calibration_min_views=5,
    )
    source = _FakeCalibrationSource()
    output = tmp_path / "camera_calibration.json"
    model = CameraModel(640, 480, 510.0, 510.0, 321.0, 239.0)

    monkeypatch.setattr(
        calibration_dialog_module,
        "calibrate_camera_views",
        lambda *args: (model, 0.65, np.array([0.6, 0.65, 0.7])),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(output), "JSON (*.json)")),
    )
    info: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args, **kwargs: info.append(args)
    )
    questions: list[tuple] = []
    answer = {"value": QMessageBox.StandardButton.No}
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (questions.append(args), answer["value"])[1],
    )
    dialog = CalibrationDialog(
        config,
        base_dir=tmp_path,
        output=str(output),
        source=source,
    )
    try:
        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        dialog.finish_button.click()
        assert questions and "Only 3 views" in questions[-1][2]
        assert dialog.calibration_file is None
        assert not output.exists()

        answer["value"] = QMessageBox.StandardButton.Yes
        dialog.finish_button.click()
        _wait_for_ui(
            app, lambda: dialog.result() == QDialog.DialogCode.Accepted
        )
        assert output.is_file()
        assert dialog.calibration_file == output
        assert dialog.rms_error == pytest.approx(0.65)
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert info and "Calibration saved" in info[-1][2]
        assert "0.65 px" in info[-1][2]
        assert CameraModel.load(output, 640, 480).fx == pytest.approx(510.0)
    finally:
        dialog.close()


def test_calibration_dialog_resumes_capture_after_cancelled_save(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=640,
        height=480,
        calibration_min_views=3,
    )
    source = _FakeCalibrationSource()
    model = CameraModel(640, 480, 510.0, 510.0, 321.0, 239.0)
    monkeypatch.setattr(
        calibration_dialog_module,
        "calibrate_camera_views",
        lambda *args: (model, 0.65, np.array([0.6, 0.65, 0.7])),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: ("", "JSON (*.json)")),
    )
    dialog = CalibrationDialog(
        config,
        base_dir=tmp_path,
        source=source,
    )
    try:
        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        dialog.finish_button.click()
        _wait_for_ui(app, lambda: not dialog._busy_solving)
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert dialog._timer.isActive()
        assert dialog.finish_button.isEnabled()
        assert dialog.capture_button.isEnabled()
        assert dialog.reset_button.isEnabled()
        assert "3 views captured" in dialog.status.text()
    finally:
        dialog.close()


def test_calibration_dialog_discards_stale_detection_after_solver_failure(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    source = _FakeCalibrationSource(
        frame=SimpleNamespace(
            image=np.zeros((120, 160, 3), dtype=np.uint8),
            width=160,
            height=120,
            timestamp=0.0,
            sequence=1,
            source="phone",
        )
    )
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    release_second = threading.Event()
    detect_calls: list[int] = []

    def detect(gray, cols, rows):
        call = len(detect_calls)
        detect_calls.append(call)
        if call == 0:
            first_started.set()
            assert release_first.wait(2.0)
            return _corners(0.0)
        second_started.set()
        assert release_second.wait(2.0)
        return _corners(10.0)

    monkeypatch.setattr(calibration_dialog_module, "detect_chessboard", detect)
    monkeypatch.setattr(
        calibration_dialog_module,
        "calibrate_camera_views",
        lambda *args: (_ for _ in ()).throw(ValueError("not enough varied views")),
    )
    errors: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *args, **kwargs: errors.append(args)
    )
    try:
        dialog._tick()
        assert first_started.wait(2.0)
        old_future = dialog._detect_future
        assert old_future is not None and not old_future.done()
        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        dialog.finish_button.click()
        assert dialog._busy_solving is True
        assert dialog._detect_future is None
        release_first.set()
        _wait_for_ui(app, lambda: not dialog._busy_solving)
        dialog._timer.stop()
        assert errors and "not enough varied views" in errors[-1][2]
        assert old_future.done()
        app.processEvents()
        assert dialog._detect_future is None
        assert dialog._last_corners is None
        assert dialog.preview.has_frame() is False

        dialog._tick()
        assert second_started.wait(2.0)
        # While the fresh detection is still in flight, the stale result must
        # not have been rendered or fed into auto-capture.
        assert dialog._last_corners is None
        assert dialog.preview.has_frame() is False
        new_future = dialog._detect_future
        assert new_future is not None and new_future is not old_future
        release_second.set()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert dialog._last_corners is not None
        assert dialog.preview.has_frame() is True
    finally:
        release_first.set()
        release_second.set()
        dialog.close()


def _grid_view_in_rect(
    left: float,
    top: float,
    right: float,
    bottom: float,
    *,
    top_inset: float = 0.0,
    bottom_inset: float = 0.0,
) -> np.ndarray:
    points = []
    cols, rows = 9, 6
    for row in range(rows):
        vertical = row / (rows - 1)
        inset = top_inset + (bottom_inset - top_inset) * vertical
        for column in range(cols):
            horizontal = column / (cols - 1)
            x = (left + inset) + (
                right - left - 2.0 * inset
            ) * horizontal
            y = top + (bottom - top) * vertical
            points.append((x, y))
    return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)


def test_calibration_detect_frame_copies_only_when_needed(app, monkeypatch):
    calls: list[bool] = []

    def detector(gray, cols, rows, **kwargs):
        calls.append(bool(kwargs.get("accurate", False)))
        return None

    monkeypatch.setattr(calibration_dialog_module, "detect_chessboard", detector)
    frame = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
    corners, preview = calibration_dialog_module._detect_frame(
        frame, 9, 6, False
    )
    assert corners is None
    assert preview is frame

    _, accurate_preview = calibration_dialog_module._detect_frame(
        frame, 9, 6, False, accurate=True
    )
    assert accurate_preview is frame
    assert calls == [False, True]

    _, mirrored = calibration_dialog_module._detect_frame(
        frame, 9, 6, True
    )
    assert mirrored is not frame
    assert np.array_equal(mirrored, frame[:, ::-1])

    # Three-argument test/plugin detector stubs still work in accurate mode.
    monkeypatch.setattr(
        calibration_dialog_module,
        "detect_chessboard",
        lambda gray, cols, rows: _corners(),
    )
    corners, annotated = calibration_dialog_module._detect_frame(
        frame, 9, 6, False, accurate=True
    )
    assert corners is not None
    assert annotated is not frame
    expected = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
    assert np.array_equal(frame, expected)


def test_calibration_qimage_shared_buffer_and_detached_default(app):
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    shared = calibration_dialog_module._qimage(image, copy=False)
    assert getattr(shared, "_numpy_buffer", None) is not None
    detached = calibration_dialog_module._qimage(image)
    image[:, :, :] = 0
    detached_pixel = detached.pixelColor(0, 0)
    assert (detached_pixel.red(), detached_pixel.green(), detached_pixel.blue()) == (
        0,
        0,
        255,
    )
    shared_pixel = shared.pixelColor(0, 0)
    assert (shared_pixel.red(), shared_pixel.green(), shared_pixel.blue()) == (
        0,
        0,
        0,
    )


def test_calibration_dialog_coverage_hint_updates_with_views(app, tmp_path):
    config = CameraConfig(source="webcam", width=640, height=480)
    source = _FakeCalibrationSource()
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    try:
        assert "Cover the centre" in dialog.quality_hint.text()
        top_left = _grid_view_in_rect(20, 20, 240, 160)
        bottom_right = _grid_view_in_rect(400, 280, 620, 450)
        dialog._add_view(top_left)
        assert "Coverage 1/9 zones" in dialog.quality_hint.text()
        dialog._add_view(bottom_right)
        hint = dialog.quality_hint.text()
        assert "Coverage 2/9 zones" in hint
        assert "tilt" in hint
        assert "closer and farther" in hint
        dialog.reset_button.click()
        assert "Cover the centre" in dialog.quality_hint.text()
    finally:
        dialog.close()


def test_calibration_dialog_uses_accurate_detection_for_auto_capture(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    frame = SimpleNamespace(
        image=np.zeros((120, 160, 3), dtype=np.uint8),
        width=160,
        height=120,
        timestamp=0.0,
        sequence=1,
        source="phone",
    )
    source = _FakeCalibrationSource(frame=frame)
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    calls: list[bool] = []

    def detect(gray, cols, rows, **kwargs):
        calls.append(bool(kwargs.get("accurate", False)))
        return _corners()

    monkeypatch.setattr(calibration_dialog_module, "detect_chessboard", detect)
    try:
        for _ in range(4):
            dialog._tick()
            _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert calls == [False, False, False, True]
        assert len(dialog.views) == 1
    finally:
        dialog.close()


def test_calibration_dialog_manual_capture_refines_with_accurate_detection(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    frame = SimpleNamespace(
        image=np.zeros((120, 160, 3), dtype=np.uint8),
        width=160,
        height=120,
        timestamp=0.0,
        sequence=1,
        source="phone",
    )
    source = _FakeCalibrationSource(frame=frame)
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    calls: list[bool] = []
    fast = _corners(0.0)
    refined = _corners(37.5)

    def detect(gray, cols, rows, **kwargs):
        accurate = bool(kwargs.get("accurate", False))
        calls.append(accurate)
        return refined if accurate else fast

    monkeypatch.setattr(calibration_dialog_module, "detect_chessboard", detect)
    try:
        dialog.auto_capture.setChecked(False)
        dialog._tick()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert calls == [False]
        assert dialog._last_corners is not None
        assert dialog.views == []

        dialog.capture_button.click()
        assert not dialog.capture_button.isEnabled()
        assert "Refining" in dialog.status.text()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert calls == [False, True]
        assert len(dialog.views) == 1
        assert np.array_equal(dialog.views[0], refined)
        assert dialog.capture_button.isEnabled()
        assert dialog.views_label.text() == "1"
        assert "1 view(s) captured" in dialog.status.text()
    finally:
        dialog.close()


def test_calibration_dialog_manual_capture_waits_for_inflight_preview(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    frame = SimpleNamespace(
        image=np.zeros((120, 160, 3), dtype=np.uint8),
        width=160,
        height=120,
        timestamp=0.0,
        sequence=1,
        source="phone",
    )
    source = _FakeCalibrationSource(frame=frame)
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    preview_started = threading.Event()
    release_preview = threading.Event()
    calls: list[bool] = []
    fast = _corners(0.0)
    refined = _corners(19.0)

    def detect(gray, cols, rows, **kwargs):
        accurate = bool(kwargs.get("accurate", False))
        calls.append(accurate)
        if len(calls) == 2:
            preview_started.set()
            assert release_preview.wait(2.0)
        return refined if accurate else fast

    monkeypatch.setattr(calibration_dialog_module, "detect_chessboard", detect)
    try:
        dialog.auto_capture.setChecked(False)
        dialog._tick()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert dialog._last_corners is not None
        # Start another live preview and click Capture while it is in flight.
        dialog._tick()
        assert preview_started.wait(2.0)
        dialog.capture_button.click()
        assert dialog._manual_capture_pending is True
        assert not dialog.capture_button.isEnabled()
        # The in-flight fast preview must not add a view; the pending manual
        # request starts a refined detection once that preview finishes.
        release_preview.set()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert calls == [False, False, True]
        assert len(dialog.views) == 1
        assert np.array_equal(dialog.views[0], refined)
    finally:
        release_preview.set()
        dialog.close()


def test_calibration_dialog_manual_capture_failure_and_reset_are_safe(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=160,
        height=120,
        calibration_min_views=3,
    )
    frame = SimpleNamespace(
        image=np.zeros((120, 160, 3), dtype=np.uint8),
        width=160,
        height=120,
        timestamp=0.0,
        sequence=1,
        source="phone",
    )
    source = _FakeCalibrationSource(frame=frame)
    dialog = CalibrationDialog(config, base_dir=tmp_path, source=source)
    dialog._timer.stop()
    refined = {"found": False}

    def detect(gray, cols, rows, **kwargs):
        if kwargs.get("accurate", False):
            return _corners(11.0) if refined["found"] else None
        return _corners(0.0)

    monkeypatch.setattr(calibration_dialog_module, "detect_chessboard", detect)
    try:
        dialog.auto_capture.setChecked(False)
        dialog._tick()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        dialog.capture_button.click()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        assert dialog.views == []
        assert dialog.capture_button.isEnabled()
        assert dialog._manual_capture_pending is False
        assert "No chessboard detected while refining" in dialog.status.text()

        # A reset while a refined capture is still running must drop it.
        first_started = threading.Event()
        release = threading.Event()
        calls = {"count": 0}

        def blocking_detect(gray, cols, rows, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _corners(0.0)
            first_started.set()
            assert release.wait(2.0)
            return _corners(22.0)

        monkeypatch.setattr(
            calibration_dialog_module, "detect_chessboard", blocking_detect
        )
        dialog._tick()
        _wait_for_ui(app, lambda: dialog._detect_future is None)
        dialog.capture_button.click()
        assert first_started.wait(2.0)
        dialog.reset_button.click()
        assert dialog._manual_capture_pending is False
        assert dialog.capture_button.isEnabled()
        release.set()
        app.processEvents()
        time.sleep(0.02)
        app.processEvents()
        assert dialog.views == []
        assert dialog._detect_future is None
    finally:
        dialog.close()


def test_calibration_dialog_reports_ignored_outlier_views(
    app, tmp_path, monkeypatch
):
    config = CameraConfig(
        source="webcam",
        width=640,
        height=480,
        calibration_min_views=3,
    )
    source = _FakeCalibrationSource()
    store = CameraCalibrationStore(tmp_path / "phone_calibrations.json")
    model = CameraModel(640, 480, 520.0, 520.0, 320.0, 240.0)

    def fake_calibrate(*args):
        return CalibrationResult(
            model,
            0.42,
            np.array([0.40, 8.50, 0.44]),
            rejected_indices=(1,),
        )

    monkeypatch.setattr(
        calibration_dialog_module, "calibrate_camera_views", fake_calibrate
    )
    info: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args, **kwargs: info.append(args)
    )
    dialog = CalibrationDialog(
        config,
        base_dir=tmp_path,
        source=source,
        store=store,
        camera_key="phone-rear-0",
        camera_name="Rear camera",
    )
    try:
        for index in range(3):
            dialog._add_view(_corners(index * 10.0))
        dialog.finish_button.click()
        _wait_for_ui(app, lambda: dialog.result() == QDialog.DialogCode.Accepted)
        assert info
        message = info[-1][2]
        assert "Ignored 1 outlier view from the solve." in message
        assert "0.42 px" in message
    finally:
        dialog.close()


class _FakeCalibrationTimer:
    def __init__(self, parent=None):
        self.active = False
        self.started: list[int] = []
        self.stopped = 0

        class _Timeout:
            def connect(self, callback):
                self.callback = callback

        self.timeout = _Timeout()
        type(self).instances.append(self)

    instances: list["_FakeCalibrationTimer"] = []

    def start(self, interval: int) -> None:
        self.active = True
        self.started.append(interval)

    def stop(self) -> None:
        self.active = False
        self.stopped += 1


class _FakeCalibrationExecutor:
    def __init__(self):
        self.shutdown_calls: list[tuple] = []

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self.shutdown_calls.append((wait, cancel_futures))


def test_calibration_dialog_constructor_cleans_up_on_capture_start_failure(
    app, tmp_path, monkeypatch
):
    _FakeCalibrationTimer.instances.clear()
    executors: list[_FakeCalibrationExecutor] = []

    def make_executor(**kwargs):
        executor = _FakeCalibrationExecutor()
        executors.append(executor)
        return executor

    class FailingCapture:
        instances: list["FailingCapture"] = []

        def __init__(self, config):
            self.starts = 0
            self.stops = 0
            type(self).instances.append(self)

        def start(self) -> None:
            self.starts += 1
            raise RuntimeError("camera unavailable")

        def stop(self) -> None:
            self.stops += 1

    monkeypatch.setattr(calibration_dialog_module, "QTimer", _FakeCalibrationTimer)
    monkeypatch.setattr(
        calibration_dialog_module, "ThreadPoolExecutor", make_executor
    )
    monkeypatch.setattr(calibration_dialog_module, "CameraCapture", FailingCapture)
    with pytest.raises(RuntimeError, match="camera unavailable"):
        CalibrationDialog(CameraConfig(source="webcam"), base_dir=tmp_path)
    assert len(executors) == 1
    assert executors[0].shutdown_calls == [(False, True)]
    assert len(_FakeCalibrationTimer.instances) == 1
    assert _FakeCalibrationTimer.instances[0].active is False
    assert _FakeCalibrationTimer.instances[0].stopped >= 1
    assert len(FailingCapture.instances) == 1
    assert FailingCapture.instances[0].starts == 1
    assert FailingCapture.instances[0].stops == 1


def test_calibration_dialog_checks_cv2_before_starting_resources(
    app, tmp_path, monkeypatch
):
    import builtins

    source = _FakeCalibrationSource()
    real_import = builtins.__import__

    def fail_cv2_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("No module named 'cv2'")
        return real_import(name, *args, **kwargs)

    created: list[dict] = []

    def make_executor(**kwargs):
        created.append(kwargs)
        raise AssertionError("executor should not be created before cv2 check")

    monkeypatch.setattr(builtins, "__import__", fail_cv2_import)
    monkeypatch.setattr(
        calibration_dialog_module, "ThreadPoolExecutor", make_executor
    )
    with pytest.raises(RuntimeError, match="opencv-python"):
        CalibrationDialog(
            CameraConfig(source="webcam"), base_dir=tmp_path, source=source
        )
    assert source.started == 0
    assert created == []


class _FakePhoneReceiver:
    def __init__(self):
        self.running = True
        self.connected = True
        self.camera_key = "phone-rear-0"
        self.camera_name = "Rear camera"
        self.fresh = True
        self.sentinel_frame = object()
        self.sentinel_stats = object()

    def active(self, timeout=None):
        return self.fresh

    def latest_copy(self):
        return self.sentinel_frame

    def stats(self):
        return self.sentinel_stats

    def status(self):
        return {"info": {}}


class _FakePhoneCalibrationRuntime:
    def __init__(self, receiver, store, base_dir, camera_enabled=True):
        self.config = AppConfig()
        self.config.phone.camera_enabled = camera_enabled
        self.phone_camera = receiver
        self.phone_calibrations = store
        self.base_dir = base_dir
        self.tracking = SimpleNamespace(running=True)
        self.stops: list[int] = []
        self.starts: list[int] = []

    def stop_tracking(self) -> None:
        self.stops.append(1)
        self.tracking.running = False

    def start_tracking(self) -> None:
        self.starts.append(1)
        self.tracking.running = True


def test_phone_camera_calibration_source_is_passive_adapter():
    receiver = _FakePhoneReceiver()
    source = PhoneCameraCalibrationSource(receiver)
    assert source.start() is None
    assert source.stop() is None
    assert source.latest_copy() is receiver.sentinel_frame
    assert source.stats() is receiver.sentinel_stats
    assert receiver.running is True


def test_calibrate_phone_camera_guards_and_runs_dialog(
    app, tmp_path, monkeypatch
):
    store = CameraCalibrationStore(tmp_path / "phone_calibrations.json")
    receiver = _FakePhoneReceiver()
    runtime = _FakePhoneCalibrationRuntime(receiver, store, tmp_path)
    messages: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args, **kwargs: messages.append(args)
    )

    no_support = _FakePhoneCalibrationRuntime(None, None, tmp_path)
    assert calibrate_phone_camera(no_support) is None
    assert "not available" in messages[-1][2]

    runtime.config.phone.camera_enabled = False
    assert calibrate_phone_camera(runtime) is None
    assert "Enable the phone camera" in messages[-1][2]
    runtime.config.phone.camera_enabled = True

    receiver.running = False
    assert calibrate_phone_camera(runtime) is None
    assert "not running" in messages[-1][2]
    receiver.running = True

    receiver.connected = False
    assert calibrate_phone_camera(runtime) is None
    assert "Connect the Android app" in messages[-1][2]
    receiver.connected = True

    receiver.camera_key = ""
    assert calibrate_phone_camera(runtime) is None
    assert "did not report its camera ID" in messages[-1][2]
    receiver.camera_key = "phone-rear-0"

    receiver.fresh = False
    assert calibrate_phone_camera(runtime) is None
    assert "not sending frames yet" in messages[-1][2]
    receiver.fresh = True
    assert runtime.stops == []

    created: list[tuple] = []
    mode = {"result": QDialog.DialogCode.Accepted}

    class FakeCalibrationDialog:
        def __init__(self, config, **kwargs):
            created.append((config, kwargs))
            self.rms_error = 0.75

        def exec(self):
            return mode["result"]

    monkeypatch.setattr(
        calibration_dialog_module, "CalibrationDialog", FakeCalibrationDialog
    )
    result = calibrate_phone_camera(runtime)
    assert result == pytest.approx(0.75)
    assert runtime.stops == [1]
    assert runtime.starts == [1]
    config, kwargs = created[-1]
    assert config is runtime.config.camera
    assert isinstance(kwargs["source"], PhoneCameraCalibrationSource)
    assert kwargs["source"].receiver is receiver
    assert kwargs["store"] is store
    assert kwargs["camera_key"] == "phone-rear-0"
    assert kwargs["camera_name"] == "Rear camera"
    assert kwargs["base_dir"] == tmp_path
    assert "Waiting for the phone camera" in kwargs["waiting_message"]

    # Cancelling the wizard returns None and restores tracking if it was running.
    mode["result"] = QDialog.DialogCode.Rejected
    runtime.tracking.running = True
    assert calibrate_phone_camera(runtime) is None
    assert runtime.stops == [1, 1]
    assert runtime.starts == [1, 1]

    # When tracking was already stopped, it stays stopped.
    runtime.tracking.running = False
    assert calibrate_phone_camera(runtime) is None
    assert runtime.stops == [1, 1]
    assert runtime.starts == [1, 1]

    # The UI can leave restarting tracking to its async action worker.
    runtime.tracking.running = True
    mode["result"] = QDialog.DialogCode.Accepted
    assert calibrate_phone_camera(runtime, restart_tracking=False) == pytest.approx(
        0.75
    )
    assert runtime.stops == [1, 1, 1]
    assert runtime.starts == [1, 1]
    assert runtime.tracking.running is False


def test_main_window_phone_calibration_restarts_tracking_async(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    runtime.tracking._running = True
    events: list[str] = []

    def fake_calibrate(target, parent=None, *, restart_tracking=True):
        assert target is runtime
        assert restart_tracking is False
        events.append("calibrated")
        runtime.tracking._running = False
        return 0.5

    monkeypatch.setattr(
        calibration_dialog_module, "calibrate_phone_camera", fake_calibrate
    )
    started = threading.Event()

    def slow_start_tracking():
        time.sleep(0.15)
        runtime.tracking._running = True
        events.append("restarted")
        started.set()
        return []

    monkeypatch.setattr(runtime, "start_tracking", slow_start_tracking)
    window._calibrate_phone_camera()
    assert events == ["calibrated"]
    assert window._busy
    assert "Phone camera calibration saved" in (
        window.diagnostics_page.log_view.toPlainText()
    )
    assert _pump_until(app, started.is_set)
    assert _pump_until(app, lambda: not window._busy)
    assert events == ["calibrated", "restarted"]
    assert window.tracking_button.isEnabled() is True
    assert window.tracking_button.text() == "Stop tracking"


def test_main_window_busy_gates_navigation_menus_and_actions(
    app, make_window, monkeypatch
):
    runtime, window = make_window()

    class UnexpectedCall(AssertionError):
        pass

    monkeypatch.setattr(
        main_window_module,
        "SettingsDialog",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            UnexpectedCall("settings dialog opened while busy")
        ),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(
                UnexpectedCall("file dialog opened while busy")
            )
        ),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(
                UnexpectedCall("message box opened while busy")
            )
        ),
    )
    monkeypatch.setattr(
        runtime,
        "recenter",
        lambda: (_ for _ in ()).throw(
            UnexpectedCall("recentered while busy")
        ),
    )
    monkeypatch.setattr(
        runtime,
        "save",
        lambda: (_ for _ in ()).throw(
            UnexpectedCall("saved while busy")
        ),
    )

    window._set_busy(True)
    assert window._busy
    assert not window.settings_button.isEnabled()
    assert not window.more_button.isEnabled()
    assert window._quit_action.isEnabled()
    for button in window.nav_buttons.values():
        assert not button.isEnabled()
    for action in window._menu_actions:
        assert not action.isEnabled()
    assert window.diagnostics_page.copy_button.isEnabled() is False

    for method in (
        window._recenter_clicked,
        window._calibrate_camera,
        window._calibrate_phone_camera,
        window._generate_marker_boards,
        window._generate_calibration_board,
        window._show_phone_pairing_guide,
        window._forget_paired_phones,
        window._save_config,
        window._open_settings,
        window._open_integration,
    ):
        method()
    assert "An operation is already running" in window.statusBar().currentMessage()

    window._set_busy(False)
    assert window.settings_button.isEnabled()
    assert window.more_button.isEnabled()
    for button in window.nav_buttons.values():
        assert button.isEnabled()
    for action in window._menu_actions:
        assert action.isEnabled()
    assert window.diagnostics_page.copy_button.isEnabled()


def test_settings_tracking_sliders_sync_with_board_presets(app):
    dialog = _dialog(app)
    try:
        assert dialog.prediction_strength_slider.value() == 100
        assert dialog.prediction_strength_slider.value_label.text() == "100%"
        assert dialog.motion_smoothness_slider.value() == 50
        assert dialog.motion_smoothness_slider.value_label.text() == "Balanced · 50%"

        dialog.prediction_strength_slider.setValue(35)
        dialog.motion_smoothness_slider.setValue(100)
        assert dialog.board_preset.currentText() == "Comfort"
        assert dialog.track_marker_process.value() == pytest.approx(0.5)
        assert dialog.track_marker_angular.value() == pytest.approx(1.0)
        assert dialog.track_marker_output.value() == pytest.approx(6.0)
        assert dialog.motion_smoothness_slider.value_label.text() == "Comfort · 100%"

        cfg = dialog.result_config()
        assert cfg.tracking.pose_prediction_strength == 35
        assert cfg.tracking.marker_process_noise == pytest.approx(0.5)
        assert cfg.tracking.marker_angular_noise == pytest.approx(1.0)
        assert cfg.tracking.marker_output_smoothing_hz == pytest.approx(6.0)

        # Presets and manual spin-box edits stay synchronized with the slider.
        dialog.board_preset.setCurrentText("Responsive")
        assert dialog.motion_smoothness_slider.value() == 0
        assert dialog.motion_smoothness_slider.value_label.text() == "Responsive · 0%"
        dialog.board_preset.setCurrentText("Comfort")
        assert dialog.motion_smoothness_slider.value() == 100
        for widget, value in (
            (dialog.track_marker_process, 1.0),
            (dialog.track_marker_angular, 2.0),
            (dialog.track_marker_output, 0.0),
        ):
            widget.setValue(value)
        assert dialog.board_preset.currentText() == "Balanced"
        assert dialog.motion_smoothness_slider.value() == 50
        assert dialog.motion_smoothness_slider.value_label.text() == "Balanced · 50%"

        dialog.motion_smoothness_slider.setValue(25)
        assert dialog.board_preset.currentText() == "Custom"
        assert dialog.motion_smoothness_slider.value_label.text() == "25%"
        cfg = dialog.result_config()
        assert cfg.tracking.marker_process_noise == pytest.approx(1.41)
        assert cfg.tracking.marker_angular_noise == pytest.approx(2.83)
        assert cfg.tracking.marker_output_smoothing_hz == pytest.approx(0.0)

        dialog.reset_button.click()
        app.processEvents()
        assert dialog.prediction_strength_slider.value() == 100
        assert dialog.motion_smoothness_slider.value() == 50
        assert dialog.board_preset.currentText() == "Balanced"
    finally:
        dialog.close()


def test_preview_quick_sliders_are_separate_and_busy_gated(app, make_window):
    runtime, window = make_window()
    try:
        home = window.home_page
        assert home.prediction_slider.minimum() == 0
        assert home.prediction_slider.maximum() == 100
        assert home.smoothness_slider.minimum() == 0
        assert home.smoothness_slider.maximum() == 100
        assert home.prediction_slider.value() == 100
        assert home.smoothness_slider.value() == 50
        assert home.prediction_slider.value_label.text() == "100%"
        assert home.smoothness_slider.value_label.text() == "Balanced · 50%"
        assert (
            home.prediction_slider.slider.accessibleName() == "Prediction strength"
        )
        assert (
            home.smoothness_slider.slider.accessibleName() == "Movement smoothness"
        )
        assert (
            home.prediction_slider.slider.accessibleDescription()
            == "Current value: 100%"
        )
        assert (
            home.smoothness_slider.slider.accessibleDescription()
            == "Current value: Balanced · 50%"
        )
        assert home.tuning_bar.isVisibleTo(window)
        assert home.preview_widget.isVisibleTo(window)
        assert home.recenter_button.isVisibleTo(window)

        events: list[tuple[str, int]] = []
        home.prediction_changed.connect(lambda value: events.append(("p", value)))
        home.smoothness_changed.connect(lambda value: events.append(("s", value)))
        home.sync_tuning(20, 100)
        assert home.prediction_slider.value() == 20
        assert home.smoothness_slider.value() == 100
        assert home.prediction_slider.value_label.text() == "20%"
        assert home.smoothness_slider.value_label.text() == "Comfort · 100%"
        assert events == []

        home.sync_tuning(-50, 999)
        assert home.prediction_slider.value() == 0
        assert home.smoothness_slider.value() == 100
        home.prediction_slider.setValue(30)
        home.smoothness_slider.setValue(0)
        assert events == [("p", 30), ("s", 0)]
        assert home.smoothness_slider.value_label.text() == "Responsive · 0%"
        assert (
            home.smoothness_slider.slider.accessibleDescription()
            == "Current value: Responsive · 0%"
        )

        home.set_busy(True)
        assert not home.prediction_slider.isEnabled()
        assert not home.smoothness_slider.isEnabled()
        assert not home.recenter_button.isEnabled()
        home.set_busy(False)
        assert home.prediction_slider.isEnabled()
        assert home.smoothness_slider.isEnabled()
        assert home.recenter_button.isEnabled()
    finally:
        window.close()


def test_main_window_preview_sliders_apply_live_and_persist(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        home = window.home_page
        tracking_worker = runtime.tracking
        fusion_worker = runtime.fusion
        monkeypatch.setattr(
            runtime,
            "apply_config",
            lambda config: (_ for _ in ()).throw(
                AssertionError("sliders must not restart the runtime")
            ),
        )

        home.smoothness_slider.setValue(100)
        app.processEvents()
        assert runtime.config.tracking.marker_process_noise == pytest.approx(0.5)
        assert runtime.config.tracking.marker_angular_noise == pytest.approx(1.0)
        assert runtime.config.tracking.marker_output_smoothing_hz == pytest.approx(6.0)
        assert runtime.config.tracking.pose_prediction_strength == 100
        assert runtime.motion_tuning() == (100, 100)
        assert home.smoothness_slider.value_label.text() == "Comfort · 100%"

        # Prediction strength is independent from movement smoothness.
        home.prediction_slider.setValue(25)
        app.processEvents()
        assert runtime.motion_tuning() == (25, 100)
        assert runtime.config.tracking.marker_process_noise == pytest.approx(0.5)
        assert runtime.tracking is tracking_worker
        assert runtime.fusion is fusion_worker
        assert window._tuning_save_timer.isActive()

        window._flush_tuning_save()
        assert not window._tuning_save_timer.isActive()
        loaded, warnings = load_config(runtime.config_path)
        assert warnings == []
        assert loaded.tracking.pose_prediction_strength == 25
        assert loaded.tracking.marker_process_noise == pytest.approx(0.5)
        assert loaded.tracking.marker_angular_noise == pytest.approx(1.0)
        assert loaded.tracking.marker_output_smoothing_hz == pytest.approx(6.0)

        # Releasing a slider commits immediately without waiting for debounce.
        home.prediction_slider.setValue(40)
        assert window._tuning_save_timer.isActive()
        home.prediction_slider.sliderReleased.emit()
        assert not window._tuning_save_timer.isActive()
        loaded, _ = load_config(runtime.config_path)
        assert loaded.tracking.pose_prediction_strength == 40
    finally:
        window.close()


def test_main_window_setup_timer_ticks_faster_than_report_cache(
    app, make_window, monkeypatch
):
    runtime, window = make_window()
    try:
        assert window._setup_timer.isActive()
        interval = window._setup_timer.interval()
        assert interval == main_window_module.SETUP_REFRESH_MS
        # Runtime.setup_report() caches for a couple of seconds; a faster timer
        # lets most ticks reuse the report instead of running integration
        # discovery on every wake-up.
        assert 0 < interval < 2000
        assert main_window_module.STATUS_REFRESH_MS == 250

        seen: list[dict] = []

        def fake_setup_report(**kwargs):
            seen.append(kwargs)
            return SetupReport(items=(), next_item=None)

        monkeypatch.setattr(runtime, "setup_report", fake_setup_report)
        status = _status(
            phone_address="192.168.1.9:5555",
            phone_last_seen=time.monotonic(),
            phone_rate_hz=72.0,
            phone_accurate=True,
        )
        tracking = {
            "running": False,
            "camera": {},
            "phone_camera": {"enabled": True},
        }
        monkeypatch.setattr(runtime, "status", lambda: status)
        monkeypatch.setattr(runtime, "tracking_status", lambda: tracking)
        window._refresh()
        window._refresh_setup()
        assert seen and seen[-1]["status"] is status
        assert seen[-1]["tracking"] is tracking
    finally:
        window.close()


def test_integration_dialog_lists_and_launches_generic_xr_apps(
    app, integration_env, monkeypatch
):
    from openvrcardboard import xr_apps

    sample = [
        xr_apps.XRApplication("demo.desktop", "Demo XR", ("demo-xr", "--openxr")),
        xr_apps.XRApplication("other.desktop", "Other XR", ("other-xr",)),
    ]
    monkeypatch.setattr(
        xr_apps, "discover_xr_applications", lambda: sample
    )
    launched = []

    def fake_launch(target, **kwargs):
        launched.append((target, kwargs))
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(xr_apps, "launch_xr_application", fake_launch)
    dialog = IntegrationDialog(
        AppConfig(), integration_env.base_dir, platform="linux"
    )
    dialog.show()
    _wait_for_integration_dialog(app, dialog)
    try:
        assert dialog.close_button.isDefault()
        assert not dialog.install_button.autoDefault()
        assert not dialog.uninstall_button.autoDefault()
        assert dialog.xr_app_combo.count() == 2
        assert dialog.xr_app_combo.currentText() == "Demo XR"
        assert "2 XR application(s) ready" in dialog.xr_app_status.text()
        assert dialog.xr_app_status.accessibleName() == (
            f"XR application status: {dialog.xr_app_status.text()}"
        )
        assert dialog.xr_launch_button.isEnabled()

        dialog.xr_launch_button.click()
        app.processEvents()
        assert launched and launched[-1][0].id == "demo.desktop"
        assert "pid 4321" in dialog.xr_app_status.text()
        assert dialog.xr_app_status.accessibleName() == (
            f"XR application status: {dialog.xr_app_status.text()}"
        )

        # Refreshing keeps the current selection when the app still exists.
        dialog.xr_app_combo.setCurrentIndex(1)
        sample.reverse()
        dialog.xr_refresh_button.click()
        app.processEvents()
        assert dialog.xr_app_combo.currentText() == "Other XR"

        # A scan failure is reported without replacing the prior state.
        def fail():
            raise RuntimeError("scan failed")

        monkeypatch.setattr(xr_apps, "discover_xr_applications", fail)
        dialog.xr_refresh_button.click()
        app.processEvents()
        assert "Could not scan XR applications" in dialog.xr_app_status.text()
    finally:
        dialog.close()


def test_status_pages_sanitize_malformed_live_values(app, make_window):
    runtime, window = make_window()
    bad = "bad"
    huge = 10**400
    now = time.monotonic()
    status = _status(
        phone_address="192.168.1.9:5555",
        phone_last_seen=now,
        phone_rate_hz=bad,
        phone_accurate=True,
        marker_count=bad,
        video_clients=1,
        video_fps=bad,
        video_frames=huge,
        hands_visible=True,
        body_visible=True,
        openxr={
            "enabled": True,
            "service": {"running": True, "managed": True, "pid": bad},
            "remote": {"connected": True, "packets": bad},
            "capture": {"connected": True, "frames": huge},
        },
    )
    tracking = {
        "running": True,
        "markers": True,
        "hands": True,
        "body": True,
        "camera": {
            "opened": True,
            "source": "webcam",
            "width": bad,
            "height": huge,
            "fps": bad,
            "frame_ms": bad,
            "dropped_frames": bad,
            "inference_ms": bad,
            "processed_fps": bad,
            "capture_age_ms": bad,
            "auto_control": True,
            "exposure": bad,
            "gain": bad,
            "detected_markers": bad,
            "visible_markers": bad,
            "brightness": bad,
            "mode_ok": True,
        },
        "marker_status": {
            "boards": [{"name": "hmd", "state": "TRACKING"}],
            "detection_ms": bad,
            "dictionary": "ArUco",
        },
        "hand_status": {"inference_ms": bad},
        "body_status": {"inference_ms": bad},
        "phone_camera": {
            "enabled": True,
            "running": True,
            "connected": True,
            "camera_name": "Cam",
            "width": bad,
            "height": huge,
            "fps": bad,
            "frames": bad,
        },
        "driver": {"prediction_ms": bad, "prediction_strength": bad},
    }
    window.home_page.update_status(status, tracking, runtime)
    window.phone_page.update_status(status, tracking, runtime)
    window.diagnostics_page.update_status(status, tracking, runtime)
    assert window.home_page.preview_widget._info.text() == "0 fps"
    for key, row in window.diagnostics_page.rows.items():
        text = row.value_label.text().lower()
        assert "nan" not in text, key
        assert "inf" not in text, key
