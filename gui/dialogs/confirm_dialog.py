"""确认对话框"""
from PySide6.QtWidgets import QMessageBox


def confirm_dialog(parent, title, message) -> bool:
    reply = QMessageBox.question(parent, title, message,
                                QMessageBox.Yes | QMessageBox.No)
    return reply == QMessageBox.Yes
