"""图像查看器 - 支持缩放、拖拽、双击适应"""
import numpy as np
from PySide6.QtWidgets import QLabel, QScrollArea, QWidget, QVBoxLayout, QMenu
from PySide6.QtGui import (QPixmap, QImage, QPainter, QWheelEvent, QMouseEvent,
                           QAction, QPen, QColor)
from PySide6.QtCore import Qt, Signal, QPoint, QSize, QRect
from utils.image_utils import numpy_to_qpixmap


class ImageViewer(QWidget):
    """单图查看器，支持缩放、拖拽"""
    clicked = Signal()
    double_clicked = Signal()
    point_clicked = Signal(float, float)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._scale = 1.0
        self._min_scale = 0.1
        self._max_scale = 10.0
        self._drag_start = QPoint()
        self._dragging = False
        self._offset = QPoint(0, 0)
        self._numpy_img = None
        self._draw_rect = QRect()
        self._selection_points = []
        
        self.setMinimumSize(100, 100)
        self.setMouseTracking(True)
        self.setCursor(Qt.OpenHandCursor)
    
    def set_image(self, img):
        """设置图像 (numpy array 或 QPixmap)"""
        if isinstance(img, np.ndarray):
            self._numpy_img = img
            self._pixmap = numpy_to_qpixmap(img)
        elif isinstance(img, QPixmap):
            self._pixmap = img
            self._numpy_img = None
        else:
            return
        
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        self._selection_points = []
        self._fit_to_widget()
        self.update()
    
    def get_numpy_image(self):
        return self._numpy_img

    def clear_image(self):
        """清空当前图像及选区。"""
        self._pixmap = QPixmap()
        self._numpy_img = None
        self._selection_points = []
        self._draw_rect = QRect()
        self.update()

    def set_image_from_file(self, file_path: str):
        """从文件加载图像"""
        pixmap = QPixmap(file_path)
        if not pixmap.isNull():
            self._pixmap = pixmap
            self._numpy_img = None
            self._scale = 1.0
            self._offset = QPoint(0, 0)
            self._selection_points = []
            self._fit_to_widget()
            self.update()

    def set_selection_points(self, points):
        """设置需要高亮的图像坐标点 [(x, y, label), ...]。"""
        self._selection_points = list(points)
        self.update()

    def clear_selection_points(self):
        self._selection_points = []
        self.update()
    
    def _fit_to_widget(self):
        """适应窗口大小"""
        if self._pixmap.isNull():
            return
        w_ratio = self.width() / self._pixmap.width()
        h_ratio = self.height() / self._pixmap.height()
        self._scale = min(w_ratio, h_ratio, 1.0)
        self._offset = QPoint(0, 0)
    
    def paintEvent(self, event):
        if self._pixmap.isNull():
            return
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # 计算绘制位置
        scaled_w = int(self._pixmap.width() * self._scale)
        scaled_h = int(self._pixmap.height() * self._scale)
        
        x = (self.width() - scaled_w) // 2 + self._offset.x()
        y = (self.height() - scaled_h) // 2 + self._offset.y()
        
        scaled = self._pixmap.scaled(scaled_w, scaled_h, Qt.KeepAspectRatio, 
                                    Qt.SmoothTransformation)
        painter.drawPixmap(x, y, scaled)
        self._draw_rect = QRect(x, y, scaled.width(), scaled.height())

        if self._selection_points and not self._draw_rect.isEmpty():
            painter.setRenderHint(QPainter.Antialiasing)
            x_scale = self._draw_rect.width() / self._pixmap.width()
            y_scale = self._draw_rect.height() / self._pixmap.height()
            painter.setPen(QPen(QColor("#ff3b30"), 3))
            for image_x, image_y, _label in self._selection_points:
                center_x = self._draw_rect.x() + image_x * x_scale
                center_y = self._draw_rect.y() + image_y * y_scale
                painter.drawEllipse(QPoint(int(center_x), int(center_y)), 10, 10)
    
    def wheelEvent(self, event: QWheelEvent):
        """鼠标滚轮缩放"""
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 0.87
        new_scale = self._scale * factor
        
        if self._min_scale <= new_scale <= self._max_scale:
            self._scale = new_scale
            self.update()
    
    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            self._drag_start = event.pos()
            self._dragging = True
            self.setCursor(Qt.ClosedHandCursor)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        if self._dragging:
            delta = event.pos() - self._drag_start
            self._offset += delta
            self._drag_start = event.pos()
            self.update()
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            self._dragging = False
            self.setCursor(Qt.OpenHandCursor)
            if (event.pos() - self._drag_start).manhattanLength() < 5:
                self.clicked.emit()
                if (self._draw_rect.contains(event.pos())
                        and not self._pixmap.isNull()):
                    image_x = (
                        (event.pos().x() - self._draw_rect.x())
                        / self._draw_rect.width() * self._pixmap.width()
                    )
                    image_y = (
                        (event.pos().y() - self._draw_rect.y())
                        / self._draw_rect.height() * self._pixmap.height()
                    )
                    self.point_clicked.emit(float(image_x), float(image_y))
    
    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
    
    def resizeEvent(self, event):
        if not self._pixmap.isNull():
            self._fit_to_widget()
        super().resizeEvent(event)
    
    def contextMenuEvent(self, event):
        menu = QMenu(self)
        fit_action = QAction("适应窗口", self)
        fit_action.triggered.connect(self._fit_to_widget)
        fit_action.triggered.connect(self.update)
        menu.addAction(fit_action)
        
        reset_action = QAction("原始大小", self)
        reset_action.triggered.connect(lambda: setattr(self, '_scale', 1.0))
        reset_action.triggered.connect(self.update)
        menu.addAction(reset_action)
        
        menu.exec_(event.globalPos())
