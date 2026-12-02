"""样式管理"""
from pathlib import Path


def load_stylesheet(theme: str = "light") -> str:
    """加载QSS样式"""
    # 使用内置样式
    if theme == "light":
        return get_light_style()
    elif theme == "dark":
        return get_dark_style()
    return ""


def get_light_style() -> str:
    return """
    QMainWindow {
        background-color: #f5f5f5;
    }
    QScrollArea#pageScrollArea {
        background-color: #f5f5f5;
        border: none;
    }
    QScrollArea#pageScrollArea > QWidget > QWidget {
        background-color: #f5f5f5;
    }
    QWidget {
        font-family: "Microsoft YaHei", "SimHei", sans-serif;
        color: #333333;
    }
    QDialog {
        background-color: #f5f5f5;
        color: #333333;
    }
    QInputDialog {
        background-color: #f5f5f5;
    }
    QMessageBox {
        background-color: #f5f5f5;
    }
    QLabel {
        color: #333333;
    }
    QCheckBox {
        color: #333333;
    }
    QRadioButton {
        color: #333333;
    }
    QGroupBox::title {
        color: #333333;
    }
    QGroupBox {
        border: 1px solid #ccc;
        border-radius: 4px;
        margin-top: 8px;
        padding-top: 12px;
        font-weight: bold;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 5px;
    }
    QPushButton {
        background-color: #4a90d9;
        color: white;
        border: none;
        padding: 6px 16px;
        border-radius: 3px;
        min-height: 24px;
    }
    QPushButton:hover {
        background-color: #357abd;
    }
    QPushButton:pressed {
        background-color: #2a5f9e;
    }
    QPushButton:disabled {
        background-color: #bbb;
    }
    QPushButton#stopBtn {
        background-color: #d9534f;
    }
    QPushButton#stopBtn:hover {
        background-color: #c9302c;
    }
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
        border: 1px solid #ccc;
        border-radius: 3px;
        padding: 4px 8px;
        min-height: 22px;
        background-color: white;
    }
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
        border-color: #4a90d9;
    }
    QTabWidget::pane {
        border: 1px solid #ccc;
        border-radius: 3px;
    }
    QTabBar::tab {
        padding: 6px 14px;
        border: 1px solid #ccc;
        border-bottom: none;
        border-top-left-radius: 3px;
        border-top-right-radius: 3px;
        margin-right: 2px;
    }
    QTabBar::tab:selected {
        background-color: white;
        border-bottom: 2px solid #4a90d9;
    }
    QTabBar::tab:!selected {
        background-color: #e8e8e8;
    }
    QListWidget {
        border: 1px solid #ccc;
        border-radius: 3px;
        color: #333333;
        background-color: #ffffff;
    }
    QListWidget::item {
        color: #333333;
    }
    QListWidget::item:selected {
        background-color: #4a90d9;
        color: white;
    }
    QTableWidget {
        border: 1px solid #ccc;
        gridline-color: #eee;
    }
    QTableWidget::item:selected {
        background-color: #4a90d9;
        color: white;
    }
    QHeaderView::section {
        background-color: #f0f0f0;
        padding: 4px;
        border: 1px solid #ddd;
        font-weight: bold;
    }
    QProgressBar {
        border: 1px solid #ccc;
        border-radius: 3px;
        text-align: center;
        min-height: 18px;
    }
    QProgressBar::chunk {
        background-color: #4a90d9;
        border-radius: 2px;
    }
    QStatusBar {
        background-color: #e8e8e8;
    }
    QToolBar {
        spacing: 4px;
        padding: 2px;
        border-bottom: 1px solid #ddd;
        background-color: #f0f0f0;
    }
    QToolBar QToolButton {
        color: #333333;
    }
    QToolButton#languageButton {
        color: #1f4f82;
        background-color: #e8f1fb;
        border: 1px solid #a9c6e5;
        border-radius: 3px;
        padding: 3px 8px;
        font-weight: bold;
    }
    QToolButton#languageButton:hover {
        background-color: #d8e8f8;
        border-color: #4a90d9;
    }
    QMenuBar {
        color: #333333;
        background-color: #f0f0f0;
    }
    QMenuBar::item {
        color: #333333;
    }
    QSplitter::handle {
        background-color: #ddd;
    }
    QTextEdit {
        background-color: #ffffff;
        color: #333333;
        border: 1px solid #ccc;
        border-radius: 3px;
    }
    QComboBox {
        background-color: #ffffff;
        color: #333333;
    }
    QComboBox QAbstractItemView {
        background-color: #ffffff;
        color: #333333;
        selection-background-color: #4a90d9;
        selection-color: #ffffff;
        border: 1px solid #ccc;
    }
    QComboBox::drop-down {
        border: none;
    }
    QScrollBar:vertical {
        width: 10px;
    }
    QScrollBar:horizontal {
        height: 10px;
    }
    """


def get_dark_style() -> str:
    return """
    QMainWindow { background-color: #2b2b2b; color: #ddd; }
    QWidget { color: #ddd; }
    QPushButton { background-color: #4a6fa5; color: white; border: none; padding: 6px 16px; border-radius: 3px; }
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #3c3c3c; border: 1px solid #555; color: #ddd; padding: 4px; border-radius: 3px; }
    QGroupBox { border: 1px solid #555; border-radius: 4px; margin-top: 8px; padding-top: 12px; }
    QTabWidget::pane { border: 1px solid #555; }
    QTabBar::tab { padding: 6px 14px; background-color: #3c3c3c; border: 1px solid #555; }
    QTabBar::tab:selected { background-color: #2b2b2b; }
    """
