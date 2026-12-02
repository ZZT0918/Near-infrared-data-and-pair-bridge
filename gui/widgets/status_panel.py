"""状态显示组件"""
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel
from gui.i18n import retranslate_widget


class StatusPanel(QWidget):
    """状态面板"""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        
        self.labels = {}
        for name in ["文件", "尺寸", "候选区域", "有效种子", "分组"]:
            lbl = QLabel(f"{name}: -")
            lbl.setStyleSheet("font-size: 10px; color: #555;")
            layout.addWidget(lbl)
            self.labels[name] = lbl
        self._values = {name: "-" for name in self.labels}
        layout.addStretch()
        self.retranslate_language()
    
    def update_info(self, info: dict):
        for key, value in info.items():
            if key in self.labels:
                self._values[key] = value
                self.labels[key].setText(f"{key}: {value}")
                retranslate_widget(self.labels[key])

    def retranslate_language(self):
        for key, label in self.labels.items():
            label.setText(f"{key}: {self._values.get(key, '-')}")
            retranslate_widget(label)
