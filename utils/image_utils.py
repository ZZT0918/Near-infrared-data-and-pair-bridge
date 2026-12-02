"""图像工具"""
import numpy as np
from PySide6.QtGui import QImage, QPixmap


def numpy_to_qimage(img: np.ndarray) -> QImage:
    """numpy数组转QImage"""
    if img is None:
        return QImage()
    
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
    
    if len(img.shape) == 2:
        h, w = img.shape
        return QImage(img.data, w, h, w, QImage.Format_Grayscale8).copy()
    elif img.shape[2] == 3:
        h, w, _ = img.shape
        return QImage(img.data, w, h, w * 3, QImage.Format_RGB888).copy()
    elif img.shape[2] == 4:
        h, w, _ = img.shape
        return QImage(img.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
    
    return QImage()


def numpy_to_qpixmap(img: np.ndarray) -> QPixmap:
    """numpy数组转QPixmap"""
    qimage = numpy_to_qimage(img)
    return QPixmap.fromImage(qimage)
