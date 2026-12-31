"""Guided chessboard camera-calibration dialog.

The wizard opens the configured webcam (or an injected source such as the
phone camera receiver), detects a printed chessboard, collects views from
different angles and solves the pinhole intrinsics with OpenCV.  Both camera
and phone calibration launch from Settings so recalibrating after moving or
refocusing a camera stays one click away.

All calibration maths lives in :mod:`openvrcardboard.calibration`; this module
only adds the Qt workflow and camera loop.
"""

from __future__ import annotations

import copy
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..calibration import (
    CameraCalibrationStore,
    assess_calibration_coverage,
    calibrate_camera_views,
    detect_chessboard,
)
from ..camera import CameraCapture
from ..config import CameraConfig
from . import theme
from .components import (
    PreviewWidget,
    SectionCard,
    StatusPill,
    ToggleSwitch,
    configure_dialog_default,
)

LOGGER = logging.getLogger(__name__)


class _CalibrationBridge(QObject):
    """Carries worker results back to the Qt UI thread via queued signals."""

    detection_finished = Signal(object)
    solve_finished = Signal(object)


class _NamedStatusPill(StatusPill):
    """Status pill whose accessible name includes its live text and context."""

    def __init__(
        self,
        prefix: str,
        text: str = "",
        tone: str = "muted",
        parent: Optional[QWidget] = None,
    ):
        self._accessible_prefix = str(prefix)
        super().__init__(text, tone, parent)
        self._sync_accessible_name()

    def set_status(self, text: str, tone: str = "muted") -> None:
        super().set_status(text, tone)
        self._sync_accessible_name()

    def _sync_accessible_name(self) -> None:
        name = f"{self._accessible_prefix}: {self.text()}"
        if self.accessibleName() != name:
            self.setAccessibleName(name)


class _NamedLabel(QLabel):
    """Label whose accessible name includes its live text and context."""

    def __init__(self, prefix: str, text: str = ""):
        super().__init__(text)
        self._accessible_prefix = str(prefix)
        self._sync_accessible_name()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        super().setText(text)
        self._sync_accessible_name()

    def _sync_accessible_name(self) -> None:
        name = f"{self._accessible_prefix}: {self.text()}"
        if self.accessibleName() != name:
            self.setAccessibleName(name)


def _detect_corners(
    gray: np.ndarray, cols: int, rows: int, accurate: bool
) -> Optional[np.ndarray]:
    """Call the detector without breaking 3-argument test/plugin stubs."""
    if not accurate:
        return detect_chessboard(gray, cols, rows)
    try:
        return detect_chessboard(gray, cols, rows, accurate=True)
    except TypeError as exc:
        if "accurate" not in str(exc):
            raise
        return detect_chessboard(gray, cols, rows)


def _detect_frame(
    image: np.ndarray,
    cols: int,
    rows: int,
    mirror: bool,
    *,
    accurate: bool = False,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Convert, detect and annotate one frame; safe to run off the UI thread.

    When no corners are drawn and mirroring is off the input frame is returned
    unchanged instead of copying a full-resolution buffer every tick. The
    ``QImage`` conversion in :func:`_qimage` retains that buffer for as long as
    Qt needs it.
    """
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners = _detect_corners(gray, cols, rows, accurate)
    if corners is not None:
        preview = image.copy()
        cv2.drawChessboardCorners(preview, (cols, rows), corners, True)
    else:
        preview = image
    if mirror:
        preview = np.ascontiguousarray(preview[:, ::-1])
    return corners, preview


def _qimage(image: np.ndarray, *, copy: bool = True):
    """Convert an OpenCV/NumPy frame into a ``QImage``.

    By default the result is detached from ``image``. Internal preview paths
    pass ``copy=False`` so Qt shares the already-owned frame buffer; the buffer
    is attached to the ``QImage`` to keep its Python lifetime alive.
    """
    from PySide6.QtGui import QImage

    def _finish(qimage: QImage, owner: Optional[np.ndarray] = None):
        if copy:
            return qimage.copy()
        if owner is not None:
            setattr(qimage, "_numpy_buffer", owner)
        return qimage

    array = np.asarray(image)
    if array.ndim == 3:
        height, width = array.shape[:2]
        contiguous = (
            array if array.flags.c_contiguous else np.ascontiguousarray(array)
        )
        bgr_format = getattr(QImage.Format, "Format_BGR888", None)
        if bgr_format is not None:
            return _finish(
                QImage(
                    contiguous.data,
                    width,
                    height,
                    contiguous.strides[0],
                    bgr_format,
                ),
                contiguous,
            )
        rgb = np.ascontiguousarray(array[:, :, ::-1])
        return _finish(
            QImage(
                rgb.data,
                width,
                height,
                rgb.strides[0],
                QImage.Format.Format_RGB888,
            ),
            rgb,
        )
    height, width = array.shape[:2]
    contiguous = np.ascontiguousarray(array)
    return _finish(
        QImage(
            contiguous.data,
            width,
            height,
            width,
            QImage.Format.Format_Grayscale8,
        ),
        contiguous,
    )


class CalibrationDialog(QDialog):
    """Collects chessboard views and writes a :class:`CameraModel` JSON file."""

    def __init__(
        self,
        config: CameraConfig,
        base_dir: Optional[Path] = None,
        output: Optional[str] = None,
        parent: Optional[QWidget] = None,
        *,
        source=None,
        store: Optional[CameraCalibrationStore] = None,
        camera_key: str = "",
        camera_name: str = "",
        waiting_message: str = "",
    ):
        super().__init__(parent)
        if source is None and getattr(config, "source", "webcam") == "synthetic":
            raise RuntimeError(
                "the synthetic camera has known intrinsics and cannot be "
                "calibrated; switch the camera source to 'webcam' first"
            )
        try:
            __import__("cv2")
        except ImportError as exc:
            raise RuntimeError(
                "camera calibration needs the 'opencv-python' package"
            ) from exc
        theme.ensure_theme()
        self.config = copy.deepcopy(config)
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        default_name = output or "camera-calibration.json"
        path = Path(default_name).expanduser()
        self.output_path = path if path.is_absolute() else self.base_dir / path
        self.views: list[np.ndarray] = []
        self.calibration_file: Optional[Path] = None
        self.calibration_key = ""
        self.rms_error = 0.0
        self._store = store
        self._camera_key = str(camera_key or "").strip()
        self._camera_name = str(camera_name or "").strip()
        self._waiting_message = str(waiting_message or "").strip()
        self._source = source
        self._owns_source = source is None
        self._last_corners: Optional[np.ndarray] = None
        self._stable_frames = 0
        self._last_capture_time = 0.0
        self._latest_image: Optional[np.ndarray] = None
        self._manual_capture_pending = False
        self._manual_capture_inflight = False
        self._capture = None
        self._frame_size = (
            int(self.config.width),
            int(self.config.height),
        )
        self._shutdown_done = False
        self._detect_future: Optional[
            Future[tuple[Optional[np.ndarray], np.ndarray]]
        ] = None
        self._solve_future: Optional[Future] = None
        self._generation = 0
        self._busy_solving = False

        title = "Camera calibration"
        if self._camera_name:
            title = f"{title} — {self._camera_name}"
        self.setWindowTitle(title)
        self.resize(1060, 720)
        self.setMinimumSize(860, 600)
        self._build_ui(title)

        try:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="openvrcardboard-calibration"
            )
            self._bridge = _CalibrationBridge(self)
            self._bridge.detection_finished.connect(self._on_detection_finished)
            self._bridge.solve_finished.connect(self._on_solve_finished)
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(80)
            if self._source is None:
                self._capture = CameraCapture(self.config)
            else:
                self._capture = self._source
            self._capture.start()
        except Exception:
            self._shutdown()
            raise

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self, title: str) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title_label = QLabel(title)
        title_label.setObjectName("pageTitle")
        subtitle = QLabel(
            "Print the chessboard at 100% / actual size, hold it flat and "
            "capture views from different angles and distances."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        titles.addWidget(title_label)
        titles.addWidget(subtitle)
        header.addLayout(titles, 1)
        self.status_pill = _NamedStatusPill("Calibration status", "Starting", "muted")
        header.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)

        # -- Live preview ---------------------------------------------------
        preview_card = SectionCard(
            "Live preview",
            "Detected corners are drawn on the frame as soon as the board is visible.",
        )
        self.preview = PreviewWidget()
        self.preview.setMinimumSize(520, 300)
        self.preview.setAccessibleName("Chessboard calibration preview")
        self.preview.set_placeholder(
            self._waiting_message or "Opening camera…",
            "Point the camera at the printed chessboard.",
        )
        self.preview.set_badge("STARTING", "warn")
        preview_card.add_widget(self.preview, 1)

        self.status = _NamedLabel(
            "Calibration message",
            self._waiting_message or "Looking for the chessboard…",
        )
        self.status.setObjectName("mutedLabel")
        self.status.setWordWrap(True)
        preview_card.add_widget(self.status)

        self.progress = QProgressBar()
        self.progress.setRange(0, max(3, int(self.config.calibration_min_views)))
        self.progress.setValue(0)
        self.progress.setAccessibleName("Calibration capture progress")
        preview_card.add_widget(self.progress)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 2, 0, 0)
        actions.setSpacing(8)
        auto_label = QLabel("Capture automatically")
        auto_label.setObjectName("settingTitle")
        self.auto_capture = ToggleSwitch()
        self.auto_capture.setAccessibleName("Capture automatically")
        self.auto_capture.setChecked(True)
        self.auto_capture.setToolTip(
            "Add a view automatically when the board is still and has moved "
            "since the previous view."
        )
        actions.addWidget(auto_label)
        actions.addWidget(self.auto_capture)
        actions.addSpacing(8)
        self.capture_button = QPushButton("Capture view")
        self.capture_button.setToolTip(
            "Capture the current view at full resolution (C)"
        )
        self.capture_button.setAccessibleName("Capture view")
        self.capture_button.setAccessibleDescription(
            "Capture the current chessboard view at full resolution (C)"
        )
        self.capture_button.clicked.connect(self._capture_clicked)
        self.capture_shortcut = QShortcut(QKeySequence("C"), self)
        self.capture_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.capture_shortcut.setAutoRepeat(False)
        self.capture_shortcut.activated.connect(self._capture_clicked)
        self.reset_button = QPushButton("Reset views")
        self.reset_button.setProperty("variant", "ghost")
        self.reset_button.setAccessibleName("Reset views")
        self.reset_button.setAccessibleDescription(
            "Discard all captured chessboard views"
        )
        self.reset_button.clicked.connect(self._reset_clicked)
        actions.addWidget(self.capture_button)
        actions.addWidget(self.reset_button)
        actions.addStretch(1)
        preview_card.add_layout(actions)
        body.addWidget(preview_card, 3)

        # -- Guide & settings side panel -----------------------------------
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        side_scroll.setFixedWidth(320)
        side_content = QWidget()
        side_layout = QVBoxLayout(side_content)
        side_layout.setContentsMargins(0, 0, 6, 0)
        side_layout.setSpacing(14)
        side_scroll.setWidget(side_content)

        count_card = SectionCard(
            "Collected views",
            "Aim for at least 8–12 varied views and an RMS error below 1 px.",
        )
        count_row = QHBoxLayout()
        count_row.setContentsMargins(0, 0, 0, 0)
        count_row.setSpacing(10)
        count_column = QVBoxLayout()
        count_column.setSpacing(0)
        self.views_label = _NamedLabel("Views captured", "0")
        self.views_label.setObjectName("statValue")
        count_caption = QLabel("views captured")
        count_caption.setObjectName("mutedLabel")
        count_column.addWidget(self.views_label)
        count_column.addWidget(count_caption)
        count_row.addLayout(count_column, 1)
        self.quality_pill = _NamedStatusPill(
            "Calibration quality", "Need 3+", "muted"
        )
        count_row.addWidget(self.quality_pill, 0, Qt.AlignmentFlag.AlignTop)
        count_card.add_layout(count_row)
        self.quality_hint = _NamedLabel(
            "Coverage guidance",
            "Cover the centre, all four corners, close-ups and angled views.",
        )
        self.quality_hint.setObjectName("mutedLabel")
        self.quality_hint.setWordWrap(True)
        count_card.add_widget(self.quality_hint)
        side_layout.addWidget(count_card)

        board_card = SectionCard(
            "Board & target",
            "Match these values to the chessboard you printed.",
        )
        self.board_cols = QSpinBox()
        self.board_cols.setRange(3, 20)
        self.board_cols.setValue(int(self.config.calibration_board_cols))
        self.board_cols.setSuffix(" cols")
        self.board_cols.setToolTip("Inner corners, not squares.")
        self.board_cols.setAccessibleName("Board inner corner columns")
        self.board_rows = QSpinBox()
        self.board_rows.setRange(3, 20)
        self.board_rows.setValue(int(self.config.calibration_board_rows))
        self.board_rows.setSuffix(" rows")
        self.board_rows.setToolTip("Inner corners, not squares.")
        self.board_rows.setAccessibleName("Board inner corner rows")
        self.board_cols.valueChanged.connect(self._board_dimensions_changed)
        self.board_rows.valueChanged.connect(self._board_dimensions_changed)
        self.square_mm = QDoubleSpinBox()
        self.square_mm.setRange(5.0, 200.0)
        self.square_mm.setDecimals(1)
        self.square_mm.setSuffix(" mm")
        self.square_mm.setValue(float(self.config.calibration_square_mm))
        self.square_mm.setToolTip("Measured square edge length on the printed board.")
        self.square_mm.setAccessibleName("Chessboard square edge length")
        self.min_views = QSpinBox()
        self.min_views.setRange(3, 60)
        self.min_views.setValue(int(self.config.calibration_min_views))
        self.min_views.setSuffix(" views")
        self.min_views.setAccessibleName("Minimum calibration views")
        self.min_views.valueChanged.connect(self._update_progress)

        board_card.add_widget(
            self._field_row(
                "Inner corners",
                "Count inner corners, not squares.",
                self._pair(self.board_cols, self.board_rows),
            )
        )
        board_card.add_widget(
            self._field_row(
                "Square edge",
                "Measure one printed square with a ruler.",
                self.square_mm,
            )
        )
        board_card.add_widget(
            self._field_row(
                "Minimum target",
                "Warn before calibrating with fewer views.",
                self.min_views,
            )
        )
        side_layout.addWidget(board_card)

        guide_card = SectionCard("How to capture good views")
        for number, heading, text in (
            (
                "1",
                "Print at actual size",
                "Use 100% / actual size and verify the printed square size.",
            ),
            (
                "2",
                "Keep the board flat",
                "Show every square and the white border in the frame.",
            ),
            (
                "3",
                "Vary the angle",
                "Cover the centre, corners, a close-up and tilted views.",
            ),
            (
                "4",
                "Hold still",
                "A view is captured when the board is still and has moved, "
                "or press C to capture one now.",
            ),
        ):
            guide_card.add_widget(self._step(number, heading, text))
        side_layout.addWidget(guide_card)
        side_layout.addStretch(1)
        body.addWidget(side_scroll, 0)
        outer.addLayout(body, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.finish_button = QPushButton("Calibrate and save…")
        self.finish_button.setProperty("variant", "primary")
        self.finish_button.setEnabled(False)
        self.finish_button.clicked.connect(self._finish_clicked)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.finish_button)
        outer.addLayout(footer)
        configure_dialog_default(self, self.finish_button)

        self.progress.setRange(0, max(3, int(self.config.calibration_min_views)))
        self.progress.setAccessibleDescription(
            f"0 of {max(3, int(self.config.calibration_min_views))} required views captured"
        )
        self.views_label.setText("0")
        self.quality_pill.set_status("Need 3+", "muted")
        if not self._waiting_message:
            self.status.setText(
                "0 view(s) captured · capture at least 3 views to calibrate. "
                "Cover corners and tilt the board."
            )

    def _accessible_targets(self, widget: QWidget) -> list[QWidget]:
        """Return inner controls when a row wraps fields in a plain container."""
        layout = widget.layout()
        if type(widget) is QWidget and layout is not None:
            targets: list[QWidget] = []
            for index in range(layout.count()):
                item = layout.itemAt(index)
                child = item.widget() if item is not None else None
                if child is not None:
                    targets.extend(self._accessible_targets(child))
            if targets:
                return targets
        return [widget]

    def _field_row(self, label: str, description: str, widget: QWidget) -> QFrame:
        frame = QFrame()
        frame.setObjectName("settingRow")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 7, 0, 7)
        layout.setSpacing(12)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(1)
        title = QLabel(label)
        title.setObjectName("settingTitle")
        hint = QLabel(description)
        hint.setObjectName("settingDescription")
        hint.setWordWrap(True)
        column.addWidget(title)
        column.addWidget(hint)
        layout.addLayout(column, 1)
        layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        for target in self._accessible_targets(widget):
            if label and not target.accessibleName():
                target.setAccessibleName(label)
            if description and not target.accessibleDescription():
                target.setAccessibleDescription(description)
        return frame

    def _pair(self, left: QWidget, right: QWidget) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(left)
        layout.addWidget(right)
        return container

    def _step(self, number: str, heading: str, text: str) -> QWidget:
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(10)
        badge = QLabel(number)
        badge.setObjectName("stepBadge")
        badge.setFixedSize(22, 22)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(1)
        heading_label = QLabel(heading)
        heading_label.setStyleSheet("font-weight: 600;")
        text_label = QLabel(text)
        text_label.setObjectName("mutedLabel")
        text_label.setWordWrap(True)
        column.addWidget(heading_label)
        column.addWidget(text_label)
        row.addLayout(column, 1)
        return widget

    # ------------------------------------------------------------------
    # Camera loop
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if self._capture is None or self._shutdown_done or self._busy_solving:
            return
        if self._detect_future is not None:
            # A result signal may not have been delivered yet (for example
            # when tests drive _tick directly), so consume a completed future
            # here and keep at most one detection in flight.
            if self._detect_future.done():
                self._consume_detection(self._detect_future)
            if self._detect_future is not None:
                return
        if self._manual_capture_pending:
            image = self._latest_image
            if image is not None:
                self._start_detection(image, accurate=True, manual=True)
                return
            self._manual_capture_pending = False
            self.capture_button.setEnabled(True)
        frame = self._capture.latest_copy()
        if frame is None:
            self._last_corners = None
            self._stable_frames = 0
            self._latest_image = None
            try:
                stats = self._capture.stats()
            except Exception:
                stats = None
            if stats is not None and stats.last_error:
                if self.status.text() != stats.last_error:
                    self.status.setText(stats.last_error)
                self.status_pill.set_status("Camera error", "bad")
                self.preview.set_badge("ERROR", "bad")
            elif self._waiting_message and self.status.text() != self._waiting_message:
                self.status.setText(self._waiting_message)
            return
        image = frame.image
        if image is None:
            return
        self._frame_size = (int(frame.width), int(frame.height))
        # Preview detections search a downscaled copy and refine the corners
        # on the full-resolution frame. Once the board has been still for two
        # frames the third detection (the one that auto-captures) searches the
        # full-resolution frame so stored corners use the original pixels.
        accurate = bool(
            self.auto_capture.isChecked() and self._stable_frames == 2
        )
        self._start_detection(image, accurate=accurate)

    def _start_detection(
        self,
        image: np.ndarray,
        *,
        accurate: bool,
        manual: bool = False,
    ) -> None:
        if not manual:
            self._latest_image = image
        self._generation += 1
        generation = self._generation
        self._manual_capture_inflight = bool(manual)
        future = self._executor.submit(
            _detect_frame,
            image,
            self.board_cols.value(),
            self.board_rows.value(),
            bool(getattr(self.config, "mirror_preview", False)),
            accurate=accurate,
        )
        self._detect_future = future

        def _finished(
            done: Future[tuple[Optional[np.ndarray], np.ndarray]],
        ) -> None:
            self._emit_detection(generation, done)

        future.add_done_callback(_finished)

    def _emit_detection(
        self,
        generation: int,
        future: Future[tuple[Optional[np.ndarray], np.ndarray]],
    ) -> None:
        try:
            result: Any = future.result()
        except Exception as exc:  # pragma: no cover - defensive worker guard
            result = exc
        try:
            self._bridge.detection_finished.emit((generation, future, result))
        except RuntimeError:
            # The dialog was destroyed while a frame was being processed.
            pass

    def _consume_detection(
        self,
        future: Future[tuple[Optional[np.ndarray], np.ndarray]],
    ) -> None:
        if future is not self._detect_future:
            return
        self._detect_future = None
        manual_inflight = self._manual_capture_inflight
        self._manual_capture_inflight = False
        if self._shutdown_done or self._busy_solving:
            self._manual_capture_pending = False
            return
        try:
            result = future.result()
        except Exception as exc:  # pragma: no cover - defensive worker guard
            self._last_corners = None
            self._stable_frames = 0
            self._manual_capture_pending = False
            self.capture_button.setEnabled(True)
            self.status.setText(f"Calibration frame failed: {exc}")
            self.status_pill.set_status("Error", "bad")
            self.preview.set_badge("ERROR", "bad")
            return
        corners, preview = result
        if manual_inflight:
            # Manual captures re-detect the displayed frame at full resolution
            # so their stored corners match auto-captured ones instead of the
            # fast preview detection.
            self._manual_capture_pending = False
            self.capture_button.setEnabled(True)
            if corners is None:
                self._last_corners = None
                self._stable_frames = 0
                self.preview.set_badge("SEARCHING", "warn")
                self.status_pill.set_status("Searching", "warn")
                self.preview.set_info("")
                self.status.setText(
                    "No chessboard detected while refining corners. Hold the "
                    "board still and capture again."
                )
            else:
                self._add_view(corners)
                self.preview.set_badge("BOARD FOUND", "ok")
                self.status_pill.set_status("Board detected", "ok")
                self.preview.set_info(f"{len(self.views)} view(s)")
            self._show(preview)
            return
        if self._manual_capture_pending:
            # A manual capture was requested while this fast preview was in
            # flight. Discard it for capture purposes and refine the same
            # displayed frame accurately instead of auto-capturing it.
            if corners is None:
                self._last_corners = None
                self._stable_frames = 0
                self._manual_capture_pending = False
                self.capture_button.setEnabled(True)
                self.preview.set_badge("SEARCHING", "warn")
                self.status_pill.set_status("Searching", "warn")
                self.preview.set_info("")
                self.status.setText(
                    "No chessboard detected in the current frame."
                )
                self._show(preview)
                return
            self.preview.set_badge("BOARD FOUND", "ok")
            self.status_pill.set_status("Board detected", "ok")
            self.preview.set_info(f"{len(self.views)} view(s)")
            self._show(preview)
            image = self._latest_image
            if image is not None:
                self._start_detection(image, accurate=True, manual=True)
            else:
                self._manual_capture_pending = False
                self.capture_button.setEnabled(True)
                self._add_view(corners)
            return
        if corners is not None:
            self._consider_capture(corners)
            self.preview.set_badge("BOARD FOUND", "ok")
            self.status_pill.set_status("Board detected", "ok")
            self.preview.set_info(f"{len(self.views)} view(s)")
        else:
            self._last_corners = None
            self._stable_frames = 0
            self.preview.set_badge("SEARCHING", "warn")
            self.status_pill.set_status("Searching", "warn")
            self.preview.set_info("")
        self._show(preview)

    def _on_detection_finished(self, payload) -> None:
        generation, future, _result = payload
        if self._shutdown_done:
            return
        current = self._detect_future
        if future is None or current is None:
            return
        if generation != self._generation or future is not current:
            return
        self._consume_detection(current)

    def _show(self, image: np.ndarray) -> None:
        self.preview.set_frame(_qimage(image, copy=False))

    def _consider_capture(self, corners: np.ndarray) -> None:
        import time

        previous = self._last_corners
        if previous is not None and previous.shape == corners.shape:
            movement = float(
                np.mean(
                    np.linalg.norm(
                        previous.reshape(-1, 2) - corners.reshape(-1, 2), axis=1
                    )
                )
            )
        else:
            movement = float("inf")
        self._last_corners = corners.copy()
        self._stable_frames = self._stable_frames + 1 if movement < 3.0 else 0
        if not self.auto_capture.isChecked() or self._stable_frames < 3:
            return
        now = time.monotonic()
        if now - self._last_capture_time < 0.45:
            return
        if self.views:
            last = self.views[-1]
            if last.shape == corners.shape:
                moved = float(
                    np.mean(
                        np.linalg.norm(
                            last.reshape(-1, 2) - corners.reshape(-1, 2), axis=1
                        )
                    )
                )
                if moved < 22.0:
                    return
        self._add_view(corners)

    def _add_view(self, corners: np.ndarray) -> None:
        import time

        self.views.append(corners.copy())
        self._last_capture_time = time.monotonic()
        self._stable_frames = 0
        self._update_progress()

    def _update_progress(self, *_args) -> None:
        count = len(self.views)
        target = max(3, self.min_views.value())
        self.progress.setRange(0, target)
        captured = min(count, target)
        self.progress.setValue(captured)
        self.progress.setAccessibleDescription(
            f"{captured} of {target} required views captured"
        )
        self.views_label.setText(str(count))
        if count < 3:
            self.quality_pill.set_status("Need 3+", "muted")
        elif count < target:
            self.quality_pill.set_status("Collecting", "warn")
        else:
            self.quality_pill.set_status("Ready", "ok")
        if count < 3:
            self.status.setText(
                f"{count} view(s) captured · capture at least 3 views to "
                "calibrate. Cover corners and tilt the board."
            )
        elif count < target:
            remaining = target - count
            self.status.setText(
                f"{count} view(s) captured · {remaining} more for a solid "
                "calibration. Cover corners and tilt the board."
            )
        else:
            self.status.setText(
                f"{count} views captured — ready to calibrate. Move the board "
                "somewhere new for extra coverage, or press Calibrate and save. "
                "Aim for an RMS below 1 px."
            )
        self.finish_button.setEnabled(count >= 3)
        self.quality_hint.setText(self._coverage_hint(count))

    def _coverage_hint(self, count: int) -> str:
        if count == 0:
            return (
                "Cover the centre, all four corners, close-ups and angled views."
            )
        coverage = assess_calibration_coverage(
            self.views,
            self._frame_size,
            self.board_cols.value(),
            self.board_rows.value(),
        )
        parts = [f"Coverage {coverage.zone_count}/9 zones"]
        if coverage.zone_count < 5:
            parts.append("move the board toward the edges and corners")
        elif coverage.zone_count < 8:
            parts.append("add views in the missing edge and corner zones")
        else:
            parts.append("good image spread")
        if coverage.tilt_directions < 2:
            parts.append("tilt the board in another direction")
        min_scale = coverage.min_scale
        if (
            min_scale <= 0.0
            or coverage.max_scale < 1.6 * min_scale
        ):
            parts.append("include both closer and farther views")
        return " · ".join(parts) + "."

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------
    def _capture_clicked(self) -> None:
        if self._shutdown_done or self._busy_solving or self._manual_capture_pending:
            return
        if self._last_corners is None:
            self.status.setText("No chessboard detected in the current frame.")
            return
        image = self._latest_image
        if image is None:
            # Tests and adapters without a frame buffer can still add the
            # exact corners that were detected for the current view.
            self._add_view(self._last_corners)
            return
        self._manual_capture_pending = True
        self.capture_button.setEnabled(False)
        self.status.setText("Refining chessboard corners…")
        if self._detect_future is None:
            self._start_detection(image, accurate=True, manual=True)

    def _board_dimensions_changed(self, *_args) -> None:
        if self._shutdown_done or self._busy_solving:
            return
        if not self.views and self._last_corners is None and self._detect_future is None:
            return
        self._discard_detection()
        self.views.clear()
        self._last_corners = None
        self._stable_frames = 0
        self._last_capture_time = 0.0
        self._update_progress()

    def _reset_clicked(self) -> None:
        self._discard_detection()
        self.views.clear()
        self._last_corners = None
        self._stable_frames = 0
        self._last_capture_time = 0.0
        self._update_progress()

    def _finish_clicked(self) -> None:
        if self._busy_solving or self._shutdown_done:
            return
        if len(self.views) < 3:
            QMessageBox.warning(
                self, "Camera calibration", "Capture at least three views first."
            )
            return
        if len(self.views) < self.min_views.value():
            answer = QMessageBox.question(
                self,
                "Camera calibration",
                f"Only {len(self.views)} views are captured. A calibration "
                f"normally needs {self.min_views.value()}. Continue anyway?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        width, height = getattr(
            self, "_frame_size", (self.config.width, self.config.height)
        )
        views = [view.copy() for view in self.views]
        cols = self.board_cols.value()
        rows = self.board_rows.value()
        square_mm = self.square_mm.value()
        self._busy_solving = True
        self._generation += 1
        self._timer.stop()
        self._discard_detection()
        self.finish_button.setEnabled(False)
        self.capture_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.status_pill.set_status("Calibrating", "warn")
        self.status.setText(
            "Solving camera intrinsics from the captured views…"
        )
        future = self._executor.submit(
            calibrate_camera_views,
            views,
            (width, height),
            cols,
            rows,
            square_mm,
        )
        self._solve_future = future
        future.add_done_callback(
            lambda done: self._emit_solve(done)
        )

    def _emit_solve(self, future: Future) -> None:
        try:
            result = future.result()
        except Exception as exc:
            result = exc
        try:
            self._bridge.solve_finished.emit((future, result))
        except RuntimeError:
            pass

    def _on_solve_finished(self, payload) -> None:
        future, result = payload
        if self._shutdown_done or future is not self._solve_future:
            return
        self._solve_future = None
        self._busy_solving = False
        self.finish_button.setEnabled(len(self.views) >= 3)
        self.capture_button.setEnabled(True)
        self.reset_button.setEnabled(True)
        if isinstance(result, Exception):
            self._resume_capture()
            QMessageBox.critical(self, "Camera calibration", str(result))
            return
        model, rms, errors = result
        rejected = tuple(getattr(result, "rejected_indices", ()))
        self._save_and_finish(model, rms, errors, rejected)

    def _discard_detection(self) -> None:
        """Drop any in-flight frame detection from before a solve/resume."""
        future = self._detect_future
        self._detect_future = None
        self._manual_capture_pending = False
        self._manual_capture_inflight = False
        if future is not None:
            future.cancel()
        if not self._shutdown_done and not self._busy_solving:
            self.capture_button.setEnabled(True)

    def _resume_capture(self) -> None:
        """Restore the live preview after solving is cancelled or fails."""
        if self._shutdown_done:
            return
        self._discard_detection()
        self.finish_button.setEnabled(len(self.views) >= 3)
        self.capture_button.setEnabled(True)
        self.reset_button.setEnabled(True)
        self._update_progress()
        self._timer.start(80)

    def _save_and_finish(
        self,
        model,
        rms,
        errors,
        rejected_indices: tuple[int, ...] = (),
    ) -> None:
        suffix = ""
        if errors.size:
            suffix = (
                f"\nPer-view error: mean {errors.mean():.2f} px, "
                f"worst {errors.max():.2f} px."
            )
        if rejected_indices:
            noun = "view" if len(rejected_indices) == 1 else "views"
            suffix += (
                f"\nIgnored {len(rejected_indices)} outlier {noun} from the "
                "solve."
            )
        quality = (
            "excellent"
            if rms <= 0.5
            else "good"
            if rms <= 1.0
            else "acceptable"
            if rms <= 2.0
            else "poor"
        )
        if self._store is not None and self._camera_key:
            try:
                target = self._store.save(
                    self._camera_key, model, self._camera_name
                )
            except (OSError, ValueError) as exc:
                self._resume_capture()
                QMessageBox.critical(
                    self, "Camera calibration", f"Could not save: {exc}"
                )
                return
            self.calibration_file = target
            self.calibration_key = self._camera_key
            self.rms_error = float(rms)
            label = self._camera_name or self._camera_key
            QMessageBox.information(
                self,
                "Camera calibration",
                f"Calibration for {label} saved to {target}.\n\n"
                f"RMS reprojection error: {rms:.2f} px ({quality}).{suffix}",
            )
            self.accept()
            return
        path_text, _ = QFileDialog.getSaveFileName(
            self,
            "Save camera calibration",
            str(self.output_path),
            "JSON (*.json);;All files (*)",
        )
        if not path_text:
            self._resume_capture()
            return
        target = Path(path_text).expanduser()
        try:
            model.save(target)
        except OSError as exc:
            self._resume_capture()
            QMessageBox.critical(self, "Camera calibration", f"Could not save: {exc}")
            return
        self.calibration_file = target
        self.rms_error = float(rms)
        QMessageBox.information(
            self,
            "Camera calibration",
            f"Calibration saved to {target}.\n\n"
            f"RMS reprojection error: {rms:.2f} px ({quality}).{suffix}",
        )
        self.accept()

    def reject(self) -> None:  # noqa: D401 - Qt override
        self._shutdown()
        super().reject()

    def accept(self) -> None:  # noqa: D401 - Qt override
        self._shutdown()
        super().accept()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._shutdown()
        event.accept()

    def _shutdown(self) -> None:
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        self._generation += 1
        self._manual_capture_pending = False
        self._manual_capture_inflight = False
        self._latest_image = None
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        capture = getattr(self, "_capture", None)
        if capture is not None and getattr(self, "_owns_source", False):
            try:
                capture.stop()
            except Exception:
                LOGGER.debug("camera stop failed during calibration", exc_info=True)
        self._capture = None


class PhoneCameraCalibrationSource:
    """Adapter exposing the runtime's phone receiver as a calibration source.

    The receiver is started with the runtime and may keep streaming while
    tracking is stopped for calibration, so the adapter deliberately does not
    own or stop it.
    """

    def __init__(self, receiver):
        self.receiver = receiver

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def latest_copy(self):
        return self.receiver.latest_copy()

    def stats(self):
        return self.receiver.stats()


def _as_bool(value) -> bool:
    try:
        return bool(value() if callable(value) else value)
    except Exception:
        return False


def calibrate_phone_camera(
    runtime,
    parent: Optional[QWidget] = None,
    *,
    restart_tracking: bool = True,
) -> Optional[float]:
    """Run the chessboard wizard against the connected phone camera.

    Returns the RMS reprojection error when a calibration was saved, or
    ``None`` when the user cancelled or the phone was not ready. The runtime's
    shared calibration store is updated immediately, so the tracking worker
    picks up the new intrinsics without rebuilding the runtime.
    """
    receiver = getattr(runtime, "phone_camera", None)
    store = getattr(runtime, "phone_calibrations", None)
    if receiver is None or store is None:
        QMessageBox.information(
            parent,
            "Calibrate phone camera",
            "Phone camera support is not available in this build.",
        )
        return None
    if not bool(getattr(runtime.config.phone, "camera_enabled", True)):
        QMessageBox.information(
            parent,
            "Calibrate phone camera",
            "Enable the phone camera in Settings → Phone, apply the settings, "
            "then reconnect the phone in Camera mode.",
        )
        return None
    if not _as_bool(getattr(receiver, "running", False)):
        QMessageBox.information(
            parent,
            "Calibrate phone camera",
            "The phone camera receiver is not running. Enable phone camera "
            "mode and restart tracking first.",
        )
        return None
    if not _as_bool(getattr(receiver, "connected", False)):
        QMessageBox.information(
            parent,
            "Calibrate phone camera",
            "Connect the Android app in Camera mode before calibrating.",
        )
        return None
    get_key = getattr(receiver, "camera_key", None)
    camera_key = str(get_key() if callable(get_key) else get_key or "").strip()
    if not camera_key:
        QMessageBox.information(
            parent,
            "Calibrate phone camera",
            "The connected app did not report its camera ID. Install the "
            "current Android release and reconnect in Camera mode. Without an "
            "ID the desktop keeps using the reported field of view.",
        )
        return None
    get_active = getattr(receiver, "active", None)
    if callable(get_active):
        try:
            fresh = bool(get_active(2.0))
        except TypeError:
            fresh = _as_bool(get_active)
    else:
        fresh = _as_bool(get_active)
    if not fresh:
        QMessageBox.information(
            parent,
            "Calibrate phone camera",
            "The phone is connected but not sending frames yet. Wait for the "
            "camera preview to update, then try again.",
        )
        return None
    get_name = getattr(receiver, "camera_name", None)
    camera_name = str(get_name() if callable(get_name) else get_name or "").strip()
    if not camera_name:
        try:
            info = receiver.status().get("info", {})
            camera_name = str(
                info.get("camera_name") or info.get("name") or ""
            ).strip()
        except Exception:
            camera_name = ""
    camera_name = camera_name or camera_key

    was_tracking = _as_bool(
        getattr(getattr(runtime, "tracking", None), "running", False)
    )
    if was_tracking:
        runtime.stop_tracking()
    try:
        dialog = CalibrationDialog(
            runtime.config.camera,
            base_dir=getattr(runtime, "base_dir", Path.cwd()),
            parent=parent,
            source=PhoneCameraCalibrationSource(receiver),
            store=store,
            camera_key=camera_key,
            camera_name=camera_name,
            waiting_message="Waiting for the phone camera stream…",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return float(dialog.rms_error)
    finally:
        if (
            restart_tracking
            and was_tracking
            and not _as_bool(runtime.tracking.running)
        ):
            runtime.start_tracking()


__all__ = [
    "CalibrationDialog",
    "PhoneCameraCalibrationSource",
    "calibrate_phone_camera",
]
