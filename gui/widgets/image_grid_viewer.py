"""四图网格预览"""
import numpy as np
from PySide6.QtWidgets import QWidget, QGridLayout, QLabel
from PySide6.QtCore import Signal
from .image_viewer import ImageViewer


class ImageGridViewer(QWidget):
    """四图网格预览，点击放大"""
    image_clicked = Signal(int)  # 图像索引
    image_double_clicked = Signal(int)
    
    def __init__(self, titles=None, parent=None):
        super().__init__(parent)
        if titles is None:
            titles = ["参考波段图", "二值化结果", "分割轮廓图", "编号结果图"]
        
        layout = QGridLayout(self)
        layout.setSpacing(4)
        layout.setContentsMargins(2, 2, 2, 2)
        
        self.viewers = []
        self.labels = []
        
        for i, title in enumerate(titles):
            label = QLabel(title)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("font-size: 10px; color: #555;")
            
            viewer = ImageViewer()
            viewer.setMinimumSize(150, 120)
            
            row, col = divmod(i, 2)
            layout.addWidget(label, row * 2, col)
            layout.addWidget(viewer, row * 2 + 1, col)
            
            # 连接信号
            idx = i
            viewer.clicked.connect(lambda idx=idx: self.image_clicked.emit(idx))
            viewer.double_clicked.connect(lambda idx=idx: self.image_double_clicked.emit(idx))
            
            self.viewers.append(viewer)
            self.labels.append(label)
    
    def set_images(self, images: list):
        """设置四张图像"""
        for i, img in enumerate(images):
            if i < len(self.viewers) and img is not None:
                self.viewers[i].set_image(img)
    
    def set_image(self, index: int, img):
        """设置单张图像"""
        if 0 <= index < len(self.viewers):
            self.viewers[index].set_image(img)
    
    def get_image(self, index: int):
        """获取图像"""
        if 0 <= index < len(self.viewers):
            return self.viewers[index].get_numpy_image()
        return None


from PySide6.QtCore import Qt
