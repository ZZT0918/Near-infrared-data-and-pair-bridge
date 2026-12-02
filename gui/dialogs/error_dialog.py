"""错误对话框"""
from PySide6.QtWidgets import QMessageBox


def error_dialog(parent, title, message):
    QMessageBox.critical(parent, title, message)


def warning_dialog(parent, title, message):
    QMessageBox.warning(parent, title, message)


def info_dialog(parent, title, message):
    QMessageBox.information(parent, title, message)
