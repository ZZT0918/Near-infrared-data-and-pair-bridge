"""关于对话框"""
from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton
from PySide6.QtCore import Qt
from core.constants import APP_NAME


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("关于")
        self.setFixedSize(400, 250)
        
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<h2>{APP_NAME}</h2>"))
        layout.addWidget(QLabel("版本: 1.0.0"))
        layout.addWidget(QLabel(""))
        layout.addWidget(QLabel("功能: 数据提取 | 模型训练 | 数据校正 | 模型判断"))
        layout.addWidget(QLabel("框架: PySide6 + scikit-learn + numpy"))
        layout.addWidget(QLabel(""))
        layout.addStretch()
        
        btn = QPushButton("确定")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn, alignment=Qt.AlignCenter)
