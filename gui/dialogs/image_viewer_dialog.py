"""放大图片查看对话框"""
import numpy as np
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, 
                                QPushButton, QFileDialog)
from PySide6.QtCore import Qt
from gui.widgets.image_viewer import ImageViewer
from gui.i18n import tr


class ImageViewerDialog(QDialog):
    """独立放大图片窗口"""
    
    def __init__(self, title="图像查看", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(800, 600)
        self.resize(1000, 750)
        
        layout = QVBoxLayout(self)
        
        # 图像查看器
        self.viewer = ImageViewer()
        layout.addWidget(self.viewer)
        
        # 底部按钮
        btn_layout = QHBoxLayout()
        
        fit_btn = QPushButton("适应窗口")
        fit_btn.clicked.connect(self._fit)
        btn_layout.addWidget(fit_btn)
        
        export_btn = QPushButton("导出PNG")
        export_btn.clicked.connect(self._export)
        btn_layout.addWidget(export_btn)
        
        btn_layout.addStretch()
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
    
    def set_image(self, img):
        """设置图像"""
        self.viewer.set_image(img)
    
    def _fit(self):
        self.viewer._fit_to_widget()
        self.viewer.update()
    
    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("导出图像"),
            "",
            tr("PNG图像 (*.png)"),
        )
        if path:
            img = self.viewer.get_numpy_image()
            if img is not None:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(12, 10))
                if len(img.shape) == 2:
                    ax.imshow(img, cmap='gray')
                else:
                    ax.imshow(img)
                ax.axis('off')
                fig.savefig(path, dpi=200, bbox_inches='tight')
                plt.close(fig)
