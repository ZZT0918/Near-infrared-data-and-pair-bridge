"""快速预览加载器 - 仅读取所需波段"""
import numpy as np
from typing import List, Optional
import logging

from core.io.envi_reader import EnviReader
from core.io.image_reader import ImageReader

logger = logging.getLogger(__name__)


class PreviewLoader:
    """快速预览，仅读取选定波段，支持下采样"""
    
    def __init__(self):
        self.reader = EnviReader()
        self.last_data_issue = None
    
    def load_preview(self, hdr_path: str, data_path: str,
                    mode: str = "single_band",
                    reference_band: int = 50,
                    rgb_bands: List[int] = None,
                    downsample_ratio: float = 1.0) -> np.ndarray:
        """
        加载预览图像
        mode: 'single_band' 或 'rgb'
        """
        # 读取header信息
        self.reader.read_header(hdr_path, data_path=data_path)
        self.last_data_issue = None
        
        if mode == "rgb" and rgb_bands and len(rgb_bands) == 3:
            # RGB三波段预览
            valid_bands = [min(b, self.reader.n_bands - 1) for b in rgb_bands]
            img = self.reader.read_preview(
                data_path,
                rgb_indices=valid_bands,
                downsample=downsample_ratio,
                allow_format_fallback=True,
            )
        else:
            # 单波段预览
            band_idx = min(reference_band, self.reader.n_bands - 1)
            img = self.reader.read_preview(
                data_path,
                band_index=band_idx,
                downsample=downsample_ratio,
                allow_format_fallback=True,
            )

        self.last_data_issue = self.reader.last_data_issue
        
        return img
    
    def get_display_image(self, img: np.ndarray) -> np.ndarray:
        """转换为可显示的uint8图像"""
        return ImageReader.normalize_for_display(img)
    
    def get_image_info(self) -> dict:
        """获取当前图像信息"""
        return self.reader.get_info()
    
    def get_wavelengths(self) -> List[float]:
        """获取波长列表"""
        return self.reader.wavelengths
    
    def get_n_bands(self) -> int:
        """获取波段数"""
        return self.reader.n_bands

    def get_data_issue(self):
        """Return the format warning detected during the last preview."""
        return self.last_data_issue
