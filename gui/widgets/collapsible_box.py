"""可折叠参数区域"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QToolButton, 
                                QFrame, QSizePolicy)
from PySide6.QtCore import Qt, QPropertyAnimation, QParallelAnimationGroup


class CollapsibleBox(QWidget):
    """可折叠的参数区域"""
    
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        
        self.toggle_button = QToolButton()
        self.toggle_button.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(Qt.RightArrow)
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.clicked.connect(self._toggle)
        
        self.content_area = QFrame()
        self.content_area.setFrameShape(QFrame.StyledPanel)
        self.content_area.setMaximumHeight(0)
        self.content_area.setMinimumHeight(0)
        self.content_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        
        self.content_layout = QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(8, 4, 8, 4)
        
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.toggle_button)
        main_layout.addWidget(self.content_area)
    
    def _toggle(self, checked):
        self.toggle_button.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        if checked:
            self.content_area.setMaximumHeight(16777215)
        else:
            self.content_area.setMaximumHeight(0)
    
    def set_content_layout(self, layout):
        """设置内容布局"""
        # 清除旧布局
        while self.content_layout.count():
            self.content_layout.takeAt(0)
        
        # 将layout中的所有widget添加到content_layout
        if layout is not None:
            temp = QWidget()
            temp.setLayout(layout)
            self.content_layout.addWidget(temp)
    
    def add_widget(self, widget):
        """添加控件到内容区"""
        self.content_layout.addWidget(widget)
    
    def expand(self):
        self.toggle_button.setChecked(True)
        self._toggle(True)
