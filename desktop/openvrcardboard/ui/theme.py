"""Design tokens and application-wide Qt styling.

The UI is built around a small set of semantic colours, spacing and type
styles.  Everything is generated from :data:`DARK` / :data:`LIGHT` so custom
painted widgets and Qt stylesheets always agree, and switching themes is one
call to :func:`apply_theme`.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtGui import QColor, QFont, QPalette

DARK: dict[str, Any] = {
    "dark": True,
    "bg": "#0b1017",
    "sidebar": "#0e141d",
    "surface": "#131b26",
    "surface_alt": "#182231",
    "surface_hover": "#1e2a3b",
    "input": "#0d141e",
    "border": "#243144",
    "border_strong": "#35465e",
    "text": "#e8eef7",
    "text_muted": "#93a2b7",
    "text_subtle": "#6c7c92",
    "accent": "#4f8cff",
    "accent_hover": "#6aa1ff",
    "accent_pressed": "#3b76e8",
    "accent_soft": "rgba(79, 140, 255, 0.15)",
    "accent_border": "rgba(79, 140, 255, 0.42)",
    "on_accent": "#ffffff",
    "success": "#4ec978",
    "success_soft": "rgba(78, 201, 120, 0.14)",
    "success_border": "rgba(78, 201, 120, 0.36)",
    "warning": "#e5ad45",
    "warning_soft": "rgba(229, 173, 69, 0.14)",
    "warning_border": "rgba(229, 173, 69, 0.36)",
    "danger": "#f4736a",
    "danger_soft": "rgba(244, 115, 106, 0.14)",
    "danger_border": "rgba(244, 115, 106, 0.36)",
    "info": "#64a8f5",
    "info_soft": "rgba(100, 168, 245, 0.14)",
    "info_border": "rgba(100, 168, 245, 0.36)",
    "preview_bg": "#05090e",
    "preview_issue_bg": "rgba(14, 20, 30, 0.80)",
    "preview_issue_row_hover": "rgba(30, 42, 59, 0.62)",
    "scroll_handle": "#2d3c52",
    "mono": "#c8d4e3",
}

LIGHT: dict[str, Any] = {
    "dark": False,
    "bg": "#f2f5f9",
    "sidebar": "#ffffff",
    "surface": "#ffffff",
    "surface_alt": "#f6f8fb",
    "surface_hover": "#eaf0f7",
    "input": "#ffffff",
    "border": "#dce4ee",
    "border_strong": "#c2cedf",
    "text": "#172131",
    "text_muted": "#5b6b7f",
    "text_subtle": "#7f8da0",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "accent_pressed": "#1e40af",
    "accent_soft": "rgba(37, 99, 235, 0.10)",
    "accent_border": "rgba(37, 99, 235, 0.34)",
    "on_accent": "#ffffff",
    "success": "#1d9a55",
    "success_soft": "rgba(29, 154, 85, 0.11)",
    "success_border": "rgba(29, 154, 85, 0.30)",
    "warning": "#b57a17",
    "warning_soft": "rgba(181, 122, 23, 0.12)",
    "warning_border": "rgba(181, 122, 23, 0.32)",
    "danger": "#d6453b",
    "danger_soft": "rgba(214, 69, 59, 0.10)",
    "danger_border": "rgba(214, 69, 59, 0.30)",
    "info": "#2b73c9",
    "info_soft": "rgba(43, 115, 201, 0.10)",
    "info_border": "rgba(43, 115, 201, 0.30)",
    "preview_bg": "#111720",
    "preview_issue_bg": "rgba(255, 255, 255, 0.84)",
    "preview_issue_row_hover": "rgba(234, 240, 247, 0.72)",
    "scroll_handle": "#c5d0de",
    "mono": "#3f4d60",
}

_current: dict[str, Any] = DARK

TONE_COLORS = {
    "ok": "success",
    "good": "success",
    "success": "success",
    "warn": "warning",
    "warning": "warning",
    "bad": "danger",
    "error": "danger",
    "danger": "danger",
    "info": "info",
    "accent": "accent",
    "muted": "text_muted",
}


def current() -> dict[str, Any]:
    return _current


def is_dark() -> bool:
    return bool(_current.get("dark", True))


def color(token: str) -> str:
    """Resolve a semantic colour token or return a literal colour."""
    tone = TONE_COLORS.get(token)
    if tone is not None:
        token = tone
    return str(_current.get(token, token))


def tone_colors(tone: str) -> tuple[str, str, str]:
    """Return ``(foreground, soft background, border)`` for a status tone."""
    tone = TONE_COLORS.get(tone, tone)
    if tone == "accent":
        return (
            color("accent"),
            color("accent_soft"),
            color("accent_border"),
        )
    if tone in ("success", "warning", "danger", "info"):
        return (
            color(tone),
            color(f"{tone}_soft"),
            color(f"{tone}_border"),
        )
    return (
        color("text_muted"),
        color("surface_alt"),
        color("border"),
    )


def stylesheet(dark: bool = True) -> str:
    p = DARK if dark else LIGHT
    return f"""
    * {{
        outline: 0;
    }}
    QMainWindow, QDialog {{
        background: {p['bg']};
        color: {p['text']};
    }}
    QWidget {{
        color: {p['text']};
        font-family: "Inter", "Segoe UI", "Noto Sans", "Ubuntu", sans-serif;
        font-size: 13px;
    }}
    QLabel {{
        background: transparent;
        color: {p['text']};
    }}
    QLabel#pageTitle {{
        font-size: 21px;
        font-weight: 700;
        color: {p['text']};
    }}
    QLabel#pageSubtitle {{
        font-size: 12px;
        color: {p['text_muted']};
    }}
    QLabel#cardTitle {{
        font-size: 14px;
        font-weight: 650;
        color: {p['text']};
    }}
    QLabel#cardSubtitle, QLabel#mutedLabel {{
        color: {p['text_muted']};
        font-size: 12px;
    }}
    QLabel#subtleLabel {{
        color: {p['text_subtle']};
        font-size: 11px;
    }}
    QLabel#sectionTitle {{
        font-size: 15px;
        font-weight: 650;
        color: {p['text']};
    }}
    QLabel#brandTitle {{
        font-size: 14px;
        font-weight: 700;
        color: {p['text']};
    }}
    QLabel#brandSubtitle {{
        font-size: 10px;
        color: {p['text_subtle']};
    }}
    QLabel#sidebarHeading {{
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1px;
        color: {p['text_subtle']};
        padding: 8px 4px 4px 4px;
    }}
    QLabel#phoneName {{
        font-size: 16px;
        font-weight: 650;
        color: {p['text']};
    }}
    QLabel#versionLabel {{
        font-size: 11px;
        color: {p['text_subtle']};
    }}
    QLabel#eyebrowLabel {{
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.8px;
        color: {p['accent']};
    }}
    QLabel#stepBadge {{
        background: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['accent_border']};
        border-radius: 12px;
        font-weight: 700;
        font-size: 11px;
    }}
    QLabel#previewLabel {{
        background: {p['preview_bg']};
        border-radius: 9px;
    }}
    QLabel#previewTitle {{
        color: #f2f6fb;
        font-size: 16px;
        font-weight: 650;
    }}
    QLabel#previewSubtitle {{
        color: #aebbd0;
        font-size: 12px;
    }}
    QStatusBar {{
        background: {p['sidebar']};
        color: {p['text_muted']};
        border-top: 1px solid {p['border']};
        font-size: 11px;
    }}
    QStatusBar::item {{
        border: none;
    }}
    QLabel#statLabel {{
        font-size: 11px;
        font-weight: 600;
        color: {p['text_muted']};
    }}
    QLabel#statValue {{
        font-size: 18px;
        font-weight: 700;
        color: {p['text']};
    }}
    QLabel#statDetail {{
        font-size: 11px;
        color: {p['text_muted']};
    }}
    QLabel#settingTitle {{
        font-size: 13px;
        font-weight: 550;
        color: {p['text']};
    }}
    QLabel#settingDescription {{
        font-size: 11px;
        color: {p['text_muted']};
    }}
    QLabel#pairCode {{
        font-family: "JetBrains Mono", "Cascadia Mono", "DejaVu Sans Mono", monospace;
        font-size: 34px;
        font-weight: 700;
        letter-spacing: 5px;
        color: {p['accent']};
        background: {p['accent_soft']};
        border: 1px solid {p['accent_border']};
        border-radius: 12px;
        padding: 18px 12px;
    }}
    QLabel#statusPill {{
        border-radius: 11px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#statusPill[tone="ok"] {{
        color: {p['success']};
        background: {p['success_soft']};
        border: 1px solid {p['success_border']};
    }}
    QLabel#statusPill[tone="warn"] {{
        color: {p['warning']};
        background: {p['warning_soft']};
        border: 1px solid {p['warning_border']};
    }}
    QLabel#statusPill[tone="bad"] {{
        color: {p['danger']};
        background: {p['danger_soft']};
        border: 1px solid {p['danger_border']};
    }}
    QLabel#statusPill[tone="info"] {{
        color: {p['info']};
        background: {p['info_soft']};
        border: 1px solid {p['info_border']};
    }}
    QLabel#statusPill[tone="accent"] {{
        color: {p['accent']};
        background: {p['accent_soft']};
        border: 1px solid {p['accent_border']};
    }}
    QLabel#statusPill[tone="muted"] {{
        color: {p['text_muted']};
        background: {p['surface_alt']};
        border: 1px solid {p['border']};
    }}
    QLabel#previewBadge {{
        border-radius: 10px;
        padding: 4px 9px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.6px;
    }}
    QLabel#previewBadge[tone="ok"] {{
        color: #ffffff;
        background: rgba(22, 133, 66, 0.86);
    }}
    QLabel#previewBadge[tone="warn"] {{
        color: #ffffff;
        background: rgba(166, 112, 16, 0.88);
    }}
    QLabel#previewBadge[tone="bad"] {{
        color: #ffffff;
        background: rgba(190, 51, 43, 0.88);
    }}
    QLabel#previewBadge[tone="muted"], QLabel#previewBadge[tone="info"] {{
        color: #eef4fb;
        background: rgba(13, 20, 30, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.14);
    }}
    QFrame#sidebar {{
        background: {p['sidebar']};
        border-right: 1px solid {p['border']};
    }}
    QFrame#topBar {{
        background: {p['bg']};
        border-bottom: 1px solid {p['border']};
    }}
    QFrame#card, QFrame#statCard, QFrame#settingsSection, QFrame#telemetryCard {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 14px;
    }}
    QFrame#statCard {{
        border-radius: 12px;
    }}
    QFrame#previewFrame {{
        background: {p['preview_bg']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}
    QFrame#tuningBar {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}
    QLabel#tuningTitle {{
        font-size: 11px;
        font-weight: 600;
        color: {p['text_muted']};
    }}
    QLabel#tuningValue {{
        font-size: 11px;
        font-weight: 650;
        color: {p['accent']};
    }}
    QSlider#tuningSlider {{
        min-height: 18px;
    }}
    QSlider#tuningSlider::groove:horizontal {{
        height: 4px;
        background: {p['input']};
        border: 1px solid {p['border']};
        border-radius: 3px;
        margin: 0px 2px;
    }}
    QSlider#tuningSlider::sub-page:horizontal {{
        background: {p['accent']};
        border: 1px solid {p['accent']};
        border-radius: 3px;
        margin: 0px 2px;
    }}
    QSlider#tuningSlider::add-page:horizontal {{
        background: {p['input']};
        border: 1px solid {p['border']};
        border-radius: 3px;
        margin: 0px 2px;
    }}
    QSlider#tuningSlider::handle:horizontal {{
        background: {p['on_accent']};
        border: 2px solid {p['accent']};
        width: 12px;
        margin: -6px 0px;
        border-radius: 8px;
    }}
    QSlider#tuningSlider::handle:horizontal:hover,
    QSlider#tuningSlider:focus::handle:horizontal {{
        border-color: {p['accent_hover']};
    }}
    QSlider#tuningSlider::handle:horizontal:disabled {{
        background: {p['surface_hover']};
        border-color: {p['border_strong']};
    }}
    QSlider#tuningSlider:disabled::sub-page:horizontal {{
        background: {p['border_strong']};
        border-color: {p['border_strong']};
    }}
    QFrame#previewIssues {{
        background: {p['preview_issue_bg']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}
    QFrame#previewIssues[tone="warn"] {{
        border-color: {p['warning_border']};
    }}
    QFrame#previewIssues[tone="bad"] {{
        border-color: {p['danger_border']};
    }}
    QFrame#issueRow, QFrame#settingRow {{
        background: transparent;
        border: none;
        border-bottom: 1px solid {p['border']};
    }}
    QFrame#issueRow {{
        border-bottom: 1px solid transparent;
        border-radius: 8px;
    }}
    QFrame#issueRow:hover {{
        background: {p['preview_issue_row_hover']};
    }}
    QLabel#issueCountBad {{
        color: {p['danger']};
        font-weight: 700;
        font-size: 12px;
    }}
    QLabel#issueCountWarn {{
        color: {p['warning']};
        font-weight: 700;
        font-size: 12px;
    }}
    QLabel#issueSummaryTitle {{
        color: {p['text']};
        font-weight: 600;
        font-size: 12px;
    }}
    QPushButton#issueToggle {{
        background: transparent;
        border: none;
        border-radius: 6px;
        padding: 0px;
        min-height: 0px;
        color: {p['text_muted']};
        font-weight: 700;
    }}
    QPushButton#issueToggle:hover {{
        background: {p['surface_hover']};
        color: {p['text']};
    }}
    QFrame#alertBanner {{
        border-radius: 10px;
        border: 1px solid {p['border']};
        background: {p['surface_alt']};
    }}
    QFrame#alertBanner[tone="info"] {{
        background: {p['info_soft']};
        border-color: {p['info_border']};
    }}
    QFrame#alertBanner[tone="ok"], QFrame#alertBanner[tone="success"] {{
        background: {p['success_soft']};
        border-color: {p['success_border']};
    }}
    QFrame#alertBanner[tone="warn"], QFrame#alertBanner[tone="warning"] {{
        background: {p['warning_soft']};
        border-color: {p['warning_border']};
    }}
    QFrame#alertBanner[tone="bad"], QFrame#alertBanner[tone="error"] {{
        background: {p['danger_soft']};
        border-color: {p['danger_border']};
    }}
    QFrame#alertBanner QLabel {{
        color: {p['text']};
    }}
    QFrame#separator {{
        background: {p['border']};
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}
    QPushButton {{
        background: {p['surface_alt']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        padding: 7px 14px;
        font-weight: 550;
        min-height: 18px;
    }}
    QPushButton:hover {{
        background: {p['surface_hover']};
        border-color: {p['border_strong']};
    }}
    QPushButton:pressed {{
        background: {p['surface']};
    }}
    QPushButton:focus {{
        border-color: {p['accent']};
    }}
    QPushButton:disabled {{
        color: {p['text_subtle']};
        background: {p['surface_alt']};
        border-color: {p['border']};
    }}
    QPushButton[variant="primary"] {{
        background: {p['accent']};
        color: {p['on_accent']};
        border: 1px solid {p['accent']};
        font-weight: 650;
    }}
    QPushButton[variant="primary"]:hover {{
        background: {p['accent_hover']};
        border-color: {p['accent_hover']};
    }}
    QPushButton[variant="primary"]:pressed {{
        background: {p['accent_pressed']};
    }}
    QPushButton[variant="primary"]:disabled {{
        background: {p['surface_hover']};
        color: {p['text_subtle']};
        border-color: {p['border']};
    }}
    QPushButton[variant="danger"] {{
        color: {p['danger']};
        background: {p['danger_soft']};
        border: 1px solid {p['danger_border']};
    }}
    QPushButton[variant="danger"]:hover {{
        background: {p['danger']};
        color: #ffffff;
        border-color: {p['danger']};
    }}
    QPushButton[variant="danger"]:disabled {{
        color: {p['text_subtle']};
        background: {p['surface_alt']};
        border-color: {p['border']};
    }}
    QPushButton[variant="ghost"] {{
        background: transparent;
        border: 1px solid transparent;
        color: {p['text_muted']};
    }}
    QPushButton[variant="ghost"]:hover {{
        background: {p['surface_hover']};
        color: {p['text']};
    }}
    QPushButton[variant="link"] {{
        background: transparent;
        border: none;
        color: {p['accent']};
        padding: 4px 6px;
        font-weight: 550;
    }}
    QPushButton[variant="link"]:hover {{
        color: {p['accent_hover']};
        text-decoration: underline;
    }}
    QPushButton[compact="true"] {{
        padding: 4px 10px;
        font-size: 11px;
        border-radius: 7px;
        min-height: 16px;
    }}
    QPushButton[nav="true"] {{
        background: transparent;
        border: none;
        border-left: 3px solid transparent;
        border-radius: 8px;
        color: {p['text_muted']};
        text-align: left;
        padding: 10px 14px;
        font-weight: 550;
        font-size: 13px;
    }}
    QPushButton[nav="true"]:hover {{
        background: {p['surface_hover']};
        color: {p['text']};
    }}
    QPushButton[nav="true"]:checked {{
        background: {p['accent_soft']};
        color: {p['accent']};
        border-left: 3px solid {p['accent']};
        font-weight: 650;
    }}
    QPushButton[nav="true"]:disabled {{
        color: {p['text_subtle']};
        background: transparent;
    }}
    QPushButton[topTab="true"] {{
        background: transparent;
        border: none;
        border-radius: 8px;
        color: {p['text_muted']};
        padding: 7px 14px;
        font-weight: 600;
        font-size: 13px;
    }}
    QPushButton[topTab="true"]:hover {{
        background: {p['surface_hover']};
        color: {p['text']};
    }}
    QPushButton[topTab="true"]:checked {{
        background: {p['accent_soft']};
        color: {p['accent']};
        font-weight: 650;
    }}
    QPushButton[topTab="true"]:disabled {{
        color: {p['text_subtle']};
    }}
    QToolButton {{
        background: transparent;
        border: 1px solid {p['border']};
        border-radius: 8px;
        color: {p['text_muted']};
        padding: 6px 10px;
        font-weight: 550;
    }}
    QToolButton:hover {{
        background: {p['surface_hover']};
        color: {p['text']};
    }}
    QToolButton:disabled {{
        color: {p['text_subtle']};
        border-color: {p['border']};
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background: {p['input']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        padding: 6px 9px;
        selection-background-color: {p['accent']};
        selection-color: {p['on_accent']};
        min-height: 20px;
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {p['border_strong']};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {p['accent']};
    }}
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
        color: {p['text_subtle']};
        background: {p['surface_alt']};
    }}
    QComboBox {{
        padding-right: 24px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox QAbstractItemView {{
        background: {p['surface']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        border-radius: 8px;
        selection-background-color: {p['accent_soft']};
        selection-color: {p['text']};
        outline: 0;
        padding: 4px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        background: transparent;
        border: none;
        width: 18px;
    }}
    QCheckBox {{
        color: {p['text']};
        spacing: 8px;
    }}
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['scroll_handle']};
        border-radius: 4px;
        min-height: 32px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p['border_strong']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        background: none;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p['scroll_handle']};
        border-radius: 4px;
        min-width: 32px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        background: none;
    }}
    QProgressBar {{
        background: {p['surface_alt']};
        border: none;
        border-radius: 4px;
        min-height: 8px;
        max-height: 8px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background: {p['accent']};
        border-radius: 4px;
    }}
    QPlainTextEdit, QTextEdit {{
        background: {p['input']};
        color: {p['mono']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        padding: 8px;
        font-family: "JetBrains Mono", "Cascadia Mono", "DejaVu Sans Mono", monospace;
        font-size: 11px;
        selection-background-color: {p['accent']};
    }}
    QToolTip {{
        background: {p['surface']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        border-radius: 6px;
        padding: 5px 8px;
    }}
    QMessageBox {{
        background: {p['surface']};
    }}
    QMessageBox QLabel {{
        color: {p['text']};
    }}
    QListWidget {{
        background: transparent;
        border: none;
        outline: 0;
    }}
    QListWidget::item {{
        border-radius: 8px;
        padding: 9px 12px;
        color: {p['text_muted']};
    }}
    QListWidget::item:selected {{
        background: {p['accent_soft']};
        color: {p['accent']};
    }}
    """


def apply_theme(app, dark: bool = True) -> None:
    """Apply the application stylesheet, palette and font."""
    global _current
    _current = DARK if dark else LIGHT
    p = _current
    try:
        app.setStyle("Fusion")
    except Exception:
        pass
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(p["bg"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(p["text"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(p["input"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(p["surface_alt"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(p["text"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(p["surface_alt"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(p["text"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(p["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(p["on_accent"]))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(p["surface"]))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(p["text"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(p["text_subtle"]))
    app.setPalette(palette)
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(stylesheet(dark))
    try:
        for widget in app.allWidgets():
            widget.update()
    except Exception:
        pass


def ensure_theme(dark: bool = True) -> None:
    """Apply the theme if the running application has none yet."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if isinstance(app, QApplication) and not app.styleSheet():
        apply_theme(app, dark)


__all__ = [
    "DARK",
    "LIGHT",
    "TONE_COLORS",
    "apply_theme",
    "color",
    "current",
    "ensure_theme",
    "is_dark",
    "stylesheet",
    "tone_colors",
]
