"""通用图像读取"""
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ImageReader:
    """通用图像读取工具"""
    
    @staticmethod
    def read_image(path: str) -> np.ndarray:
        """读取普通图像"""
        try:
            import matplotlib.pyplot as plt
            img = plt.imread(path)
            return img
        except Exception as e:
            logger.error(f"读取图像失败: {e}")
            return None
    
    @staticmethod
    def normalize_for_display(img: np.ndarray) -> np.ndarray:
        """归一化到0-255用于显示"""
        if img is None:
            return None
        display = img.astype(np.float64, copy=False)
        finite = np.isfinite(display)
        if not finite.any():
            return np.zeros_like(display, dtype=np.uint8)

        finite_values = display[finite]
        vmin, vmax = np.percentile(finite_values, [2, 98])
        span = float(vmax - vmin)
        scale = max(float(np.abs(vmin)), float(np.abs(vmax)), 1.0)
        if not np.isfinite(span) or span <= scale * 1e-12:
            return np.zeros_like(display, dtype=np.uint8)

        normalized = np.zeros_like(display, dtype=np.float64)
        normalized[finite] = np.clip(
            (display[finite] - vmin) / span,
            0.0,
            1.0,
        )
        return np.rint(normalized * 255).astype(np.uint8)
