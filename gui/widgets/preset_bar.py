"""参数预设选择与保存控件。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QWidget


class PresetBar(QWidget):
    """用于加载、保存和删除当前阶段的参数预设。"""

    preset_selected = Signal(str)
    save_requested = Signal()
    delete_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(120)
        self.combo.addItem("当前参数", "")
        self.save_btn = QPushButton("保存预设")
        self.delete_btn = QPushButton("删除")
        layout.addWidget(self.combo, 1)
        layout.addWidget(self.save_btn)
        layout.addWidget(self.delete_btn)
        self.combo.currentIndexChanged.connect(self._emit_selected)
        self.save_btn.clicked.connect(self.save_requested)
        self.delete_btn.clicked.connect(self.delete_requested)

    def _emit_selected(self, _index):
        name = self.combo.currentData()
        if name:
            self.preset_selected.emit(str(name))

    def set_names(self, names):
        current = self.combo.currentData()
        self.combo.blockSignals(True)
        try:
            self.combo.clear()
            self.combo.addItem("选择参数预设", "")
            for name in names:
                self.combo.addItem(name, name)
            index = self.combo.findData(current)
            self.combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.combo.blockSignals(False)

    def current_name(self):
        return str(self.combo.currentData() or "")
