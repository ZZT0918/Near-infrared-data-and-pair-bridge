"""最近任务列表"""
from PySide6.QtWidgets import QWidget, QVBoxLayout, QListWidget, QListWidgetItem
from PySide6.QtCore import Signal


class RecentTaskWidget(QWidget):
    """最近任务列表"""
    task_selected = Signal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(self._on_select)
        layout.addWidget(self.list_widget)
        
        self._records = []
    
    def set_records(self, records: list):
        self._records = records
        self.list_widget.clear()
        for r in records:
            text = f"{r.get('timestamp', '')[:16]} - {r.get('category', '')}"
            self.list_widget.addItem(QListWidgetItem(text))
    
    def _on_select(self, item):
        idx = self.list_widget.row(item)
        if idx < len(self._records):
            self.task_selected.emit(self._records[idx])
