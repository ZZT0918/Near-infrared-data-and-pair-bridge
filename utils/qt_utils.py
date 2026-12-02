"""Qt工具"""
from PySide6.QtWidgets import QMessageBox, QFileDialog
from PySide6.QtCore import Qt


def show_info(parent, title, message):
    QMessageBox.information(parent, title, message)


def show_error(parent, title, message):
    QMessageBox.critical(parent, title, message)


def show_warning(parent, title, message):
    QMessageBox.warning(parent, title, message)


def ask_confirm(parent, title, message) -> bool:
    reply = QMessageBox.question(parent, title, message,
                                QMessageBox.Yes | QMessageBox.No)
    return reply == QMessageBox.Yes


def select_directory(parent, title="选择目录") -> str:
    return QFileDialog.getExistingDirectory(parent, title)


def select_file(parent, title="选择文件", filters="所有文件 (*)") -> str:
    path, _ = QFileDialog.getOpenFileName(parent, title, "", filters)
    return path
