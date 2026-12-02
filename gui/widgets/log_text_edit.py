"""彩色日志显示控件"""
from PySide6.QtWidgets import QTextEdit
from PySide6.QtGui import QColor, QTextCharFormat, QFont, QTextCursor
from PySide6.QtCore import Qt, Slot
from gui.i18n import tr


class LogTextEdit(QTextEdit):
    """支持彩色日志的文本框"""
    
    COLORS = {
        "INFO": QColor("#333333"),
        "WARNING": QColor("#cc7700"),
        "ERROR": QColor("#cc0000"),
        "SUCCESS": QColor("#008800"),
        "DEBUG": QColor("#666666"),
    }
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._entries = []
        self._rendering = False
        self.setReadOnly(True)
        self.setFont(QFont("Consolas", 9))
        self.setMaximumBlockCount(5000)
        self.setLineWrapMode(QTextEdit.NoWrap)
    
    def setMaximumBlockCount(self, count):
        self.document().setMaximumBlockCount(count)
    
    @Slot(str, str)
    def append_log(self, message: str, level: str = "INFO"):
        """追加日志消息"""
        self._entries.append((str(message), str(level).upper()))
        color = self.COLORS.get(level.upper(), self.COLORS["INFO"])
        fmt = QTextCharFormat()
        fmt.setForeground(color)
        if level.upper() == "ERROR":
            fmt.setFontWeight(QFont.Bold)
        
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(tr(str(message)) + "\n", fmt)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def retranslate_language(self):
        """Re-render stored log entries in the active language."""
        if self._rendering or not self._entries:
            return
        self._rendering = True
        try:
            QTextEdit.clear(self)
            for message, level in self._entries:
                color = self.COLORS.get(
                    level, self.COLORS["INFO"]
                )
                fmt = QTextCharFormat()
                fmt.setForeground(color)
                if level == "ERROR":
                    fmt.setFontWeight(QFont.Bold)
                cursor = self.textCursor()
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.insertText(tr(message) + "\n", fmt)
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.ensureCursorVisible()
        finally:
            self._rendering = False

    def clear(self):
        """Clear log contents and their translation source entries."""
        if not self._rendering:
            self._entries.clear()
        super().clear()
    
    def clear_log(self):
        """清空日志"""
        self.clear()
