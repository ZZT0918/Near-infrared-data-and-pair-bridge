"""页面通用按钮区域"""
from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton
from PySide6.QtCore import Signal


class TaskToolbar(QWidget):
    """任务操作工具栏"""
    start_clicked = Signal()
    stop_clicked = Signal()
    open_output_clicked = Signal()
    
    def __init__(self, start_text="开始", parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        
        self.start_btn = QPushButton(start_text)
        self.start_btn.clicked.connect(self.start_clicked.emit)
        layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        layout.addWidget(self.stop_btn)
        
        layout.addStretch()
        
        self.output_btn = QPushButton("打开输出目录")
        self.output_btn.clicked.connect(self.open_output_clicked.emit)
        layout.addWidget(self.output_btn)
    
    def set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
