"""Colours and the application style sheet. ``COLORS`` is updated in place when the theme changes."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

from . import icons
from .icons import icon

THEMES = {
    "dark": {
        "bg": "#14171c", "panel": "#1b1f26", "raised": "#262b34", "hover": "#2f3540", "border": "#30363f",
        "text": "#e3e7ed", "muted": "#939dab", "disabled": "#5a6370",
        "accent": "#4fc3b0", "accent_text": "#0b1f1c", "accent_soft": "#213c3c",
        "danger": "#ef6f6c", "warning": "#e9b252", "ok": "#6cc887", "field": "#15181e",
    },
    "light": {
        "bg": "#e8ebef", "panel": "#f7f8fa", "raised": "#ffffff", "hover": "#e4e9ee", "border": "#ced5dd",
        "text": "#1e252e", "muted": "#5d6875", "disabled": "#a3acb7",
        "accent": "#0c7f72", "accent_text": "#ffffff", "accent_soft": "#d3ebe7",
        "danger": "#c23b3b", "warning": "#9a6700", "ok": "#2b7f47", "field": "#ffffff",
    },
}
COLORS: dict[str, str] = dict(THEMES["dark"])
_current = "dark"


def current_theme() -> str:
    return _current


def _asset_dir() -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.GenericCacheLocation)
    for root in ([Path(base)] if base else []) + [Path(tempfile.gettempdir())]:
        try:
            d = root / "interacti" / "theme"
            d.mkdir(parents=True, exist_ok=True)
            return d
        except OSError:
            continue
    return Path(tempfile.mkdtemp())


def _image(name: str, token: str) -> str:
    """Style sheets can only reference files, so the few glyphs they need are written to the cache."""
    path = _asset_dir() / f"{name}-{COLORS[token].lstrip('#')}.svg"
    data = icons.svg(name, COLORS[token], width=2.4)
    try:
        if not path.exists() or path.read_text() != data:
            path.write_text(data)
    except OSError:
        return "none"
    return f'url("{path.as_posix()}")'


def style_sheet() -> str:
    c = COLORS
    return f"""
* {{ outline: none; }}
QWidget {{ color: {c['text']}; }}
QMainWindow, QDialog, QMessageBox {{ background: {c['panel']}; }}
QMainWindow::separator {{ background: {c['bg']}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {c['accent']}; }}
QToolTip {{ background: {c['raised']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 5px 7px; }}
QLabel {{ background: transparent; }}
QLabel[muted="true"] {{ color: {c['muted']}; }}
QLabel[heading="true"] {{ font-size: 15px; font-weight: 600; }}
QLabel[title="true"] {{ font-size: 19px; font-weight: 600; }}
QLabel:disabled, QCheckBox:disabled, QRadioButton:disabled {{ color: {c['disabled']}; }}

QMenuBar {{ background: {c['panel']}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 4px 10px; border-radius: 5px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['hover']}; }}
QMenu {{ background: {c['raised']}; border: 1px solid {c['border']}; padding: 5px; }}
QMenu::item {{ padding: 6px 26px 6px 10px; border-radius: 5px; }}
QMenu::item:selected {{ background: {c['accent_soft']}; }}
QMenu::item:disabled {{ color: {c['disabled']}; }}
QMenu::icon {{ padding-left: 8px; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 5px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; margin-left: 8px; }}
QMenu::indicator:checked {{ image: {_image('check', 'accent')}; }}

QPushButton, QToolButton {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 5px 12px; }}
QToolButton {{ padding: 4px; background: transparent; border-color: transparent; }}
QPushButton:hover, QToolButton:hover {{ background: {c['hover']}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {c['border']}; }}
QPushButton:checked, QToolButton:checked {{ background: {c['accent_soft']}; border-color: {c['accent']}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {c['accent']}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {c['disabled']}; }}
QPushButton:default, QPushButton[primary="true"] {{ background: {c['accent']}; color: {c['accent_text']}; border-color: {c['accent']}; font-weight: 600; }}
QPushButton[primary="true"]:hover, QPushButton:default:hover {{ background: {QColor(c['accent']).lighter(112).name()}; }}
QPushButton[primary="true"]:focus {{ border-color: {c['text']}; }}
QPushButton[primary="true"]:disabled {{ background: {c['raised']}; color: {c['disabled']}; border-color: {c['border']}; }}
QPushButton[flat="true"] {{ background: transparent; border-color: transparent; }}
QPushButton[danger="true"] {{ color: {c['danger']}; }}
QPushButton::menu-indicator, QToolButton::menu-indicator {{ image: none; width: 0; }}

QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
  background: {c['field']}; border: 1px solid {c['border']}; border-radius: 5px; padding: 4px 7px;
  selection-background-color: {c['accent']}; selection-color: {c['accent_text']}; }}
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{ border-color: {c['muted']}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {c['accent']}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{ color: {c['disabled']}; background: {c['panel']}; }}
QAbstractSpinBox {{ padding-right: 18px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 17px; border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {c['hover']}; }}
QAbstractSpinBox::up-arrow {{ image: {_image('chevron_up', 'muted')}; width: 11px; height: 11px; }}
QAbstractSpinBox::down-arrow {{ image: {_image('chevron_down', 'muted')}; width: 11px; height: 11px; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: {_image('chevron_down', 'muted')}; width: 13px; height: 13px; }}
QComboBox QAbstractItemView {{ background: {c['raised']}; border: 1px solid {c['border']}; padding: 3px;
  selection-background-color: {c['accent_soft']}; selection-color: {c['text']}; }}

QCheckBox, QRadioButton {{ spacing: 7px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {c['muted']}; background: {c['field']}; border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover, QCheckBox:focus::indicator {{ border-color: {c['accent']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: {_image('check', 'accent_text')}; }}
QRadioButton::indicator:checked {{ background: {c['accent']}; border: 4px solid {c['field']}; }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {c['border']}; }}

QSlider {{ background: transparent; min-height: 20px; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {c['border']}; }}
QSlider::sub-page:horizontal {{ height: 4px; border-radius: 2px; background: {c['accent']}; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {c['text']}; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {c['accent']}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: {c['disabled']}; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {c['border']}; background: {c['panel']}; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 8px 14px 7px 14px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {c['text']}; }}
QTabBar::tab:selected {{ color: {c['text']}; border-bottom-color: {c['accent']}; font-weight: 600; }}
QTabBar::tab:focus {{ color: {c['accent']}; }}

QTreeView, QListView, QTableView {{ background: {c['panel']}; border: none; alternate-background-color: {c['raised']};
  selection-background-color: {c['accent_soft']}; selection-color: {c['text']}; }}
QTreeView::item {{ height: 26px; border: none; }}
QTreeView::item:hover, QListView::item:hover {{ background: {c['hover']}; }}
QTreeView::item:selected, QListView::item:selected {{ background: {c['accent_soft']}; color: {c['text']}; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:selected {{ background: {c['accent_soft']}; }}
QTreeView::branch:has-children:closed {{ image: {_image('chevron_right', 'muted')}; }}
QTreeView::branch:has-children:open {{ image: {_image('chevron_down', 'muted')}; }}
QTreeView QLineEdit {{ padding: 0 4px; }}
QHeaderView::section {{ background: {c['panel']}; color: {c['muted']}; border: none; border-bottom: 1px solid {c['border']}; padding: 5px; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar {{ background: transparent; border: none; }}
QScrollBar:vertical {{ width: 10px; }} QScrollBar:horizontal {{ height: 10px; }}
QScrollBar::handle {{ background: {c['border']}; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }} QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:hover {{ background: {c['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QProgressBar {{ background: {c['field']}; border: none; border-radius: 3px; height: 6px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 3px; }}
QStatusBar {{ background: {c['panel']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
QStatusBar QLabel {{ color: {c['muted']}; padding: 0 6px; }}
QStatusBar::item {{ border: none; }}
QDockWidget {{ background: {c['panel']}; }}
QSplitter::handle {{ background: {c['bg']}; }}

#TopBar {{ background: {c['panel']}; border-top: 1px solid {c['border']}; border-bottom: 1px solid {c['border']}; }}
#Dock {{ background: {c['panel']}; }}
#DockTitle {{ color: {c['muted']}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
#Divider {{ background: {c['border']}; }}
#Segment {{ background: {c['field']}; border: 1px solid {c['border']}; border-radius: 7px; }}
#Segment QToolButton {{ padding: 3px 10px; border: 1px solid transparent; border-radius: 5px; color: {c['muted']}; }}
#Segment QToolButton:hover {{ color: {c['text']}; background: transparent; }}
#Segment QToolButton:checked {{ background: {c['raised']}; color: {c['text']}; border-color: {c['border']}; }}
#Segment QToolButton:focus {{ border-color: {c['accent']}; }}
#BarButton {{ padding: 4px 10px; border: 1px solid {c['border']}; background: {c['raised']}; }}
#BarButton:hover {{ background: {c['hover']}; }}
#TimeLabel {{ font-size: 13px; }}
#Card {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 10px; }}
#Toast {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 8px; }}
#ChoiceRow, #ExampleCard {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 8px; text-align: left; }}
#ChoiceRow:hover, #ExampleCard:hover, #ChoiceRow:focus, #ExampleCard:focus {{ background: {c['accent_soft']}; border-color: {c['accent']}; }}
#RecentRow {{ background: transparent; border: 1px solid transparent; border-radius: 6px; text-align: left; padding: 2px 8px; }}
#RecentRow:hover, #RecentRow:focus {{ background: {c['accent_soft']}; border-color: {c['accent']}; }}
"""


def apply_theme(app: QApplication, theme: str = "dark") -> None:
    global _current
    _current = theme if theme in THEMES else "dark"
    COLORS.update(THEMES[_current])
    c = {k: QColor(v) for k, v in COLORS.items()}
    if app.style().objectName().lower() != "fusion":
        app.setStyle(QStyleFactory.create("Fusion"))
    font = QFont(app.font())
    font.setPixelSize(13)
    app.setFont(font)
    p = QPalette()
    for role, name in (
        (QPalette.Window, "panel"), (QPalette.WindowText, "text"), (QPalette.Base, "field"),
        (QPalette.AlternateBase, "raised"), (QPalette.Text, "text"), (QPalette.Button, "raised"),
        (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"), (QPalette.HighlightedText, "accent_text"),
        (QPalette.ToolTipBase, "raised"), (QPalette.ToolTipText, "text"), (QPalette.PlaceholderText, "muted"),
        (QPalette.Link, "accent"), (QPalette.Mid, "border"), (QPalette.Dark, "bg"), (QPalette.Light, "hover"),
    ):
        p.setColor(role, c[name])
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c["disabled"])
    app.setPalette(p)
    app.setStyleSheet(style_sheet())
    icons.retint()


__all__ = ["COLORS", "THEMES", "apply_theme", "current_theme", "icon", "style_sheet"]
