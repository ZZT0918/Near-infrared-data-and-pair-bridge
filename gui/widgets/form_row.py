"""表单统一布局"""
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel


class FormRow(QWidget):
    """表单行：标签 + 控件"""
    def __init__(self, label_text: str, widget, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)
        
        label = QLabel(label_text)
        label.setFixedWidth(100)
        layout.addWidget(label)
        layout.addWidget(widget, 1)
