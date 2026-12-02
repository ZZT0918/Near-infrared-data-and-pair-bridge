"""光谱提取"""
import numpy as np
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class SpectrumExtractor:
    """对每个区域提取平均光谱反射率"""

    def __init__(self, chunk_rows: int = 16):
        self.chunk_rows = max(1, int(chunk_rows))

    @staticmethod
    def _masked_mean_spectrum(cube: np.ndarray, mask: np.ndarray,
                              chunk_rows: int = 16):
        """Calculate a masked mean without gathering the full cube."""
        mask = np.asarray(mask, dtype=bool)
        if cube.ndim != 3 or mask.shape != cube.shape[:2]:
            return None, 0

        rows, cols = np.where(mask)
        if rows.size == 0:
            return None, 0

        row_start, row_stop = int(rows.min()), int(rows.max()) + 1
        col_start, col_stop = int(cols.min()), int(cols.max()) + 1
        spectrum_sum = np.zeros(cube.shape[2], dtype=np.float64)
        pixel_count = 0
        chunk_rows = max(1, int(chunk_rows))

        for start in range(row_start, row_stop, chunk_rows):
            stop = min(start + chunk_rows, row_stop)
            block_mask = mask[start:stop, col_start:col_stop]
            if not block_mask.any():
                continue
            block = cube[start:stop, col_start:col_stop, :]
            selected = block[block_mask]
            spectrum_sum += selected.sum(axis=0, dtype=np.float64)
            pixel_count += int(selected.shape[0])

        if pixel_count == 0:
            return None, 0
        return spectrum_sum / pixel_count, pixel_count
    
    def extract(self, cube: np.ndarray, labeled: np.ndarray,
               region_props: List[Dict]) -> np.ndarray:
        """
        提取每个区域的平均光谱
        cube: (H, W, B) 三维数据立方体
        labeled: 标记图
        region_props: 排序后的区域属性
        返回: (n_regions, n_bands)
        """
        n_regions = len(region_props)
        n_bands = cube.shape[2]
        spectra = np.zeros((n_regions, n_bands), dtype=np.float64)
        
        for i, prop in enumerate(region_props):
            # 获取原始region_id对应的mask
            if "sorted_id" in prop:
                # 使用sorted后的新编号来获取mask
                region_mask = (labeled == prop["sorted_id"])
            else:
                region_mask = (labeled == prop.get("id", i + 1))
            
            spectrum, pixel_count = self._masked_mean_spectrum(
                cube,
                region_mask,
                self.chunk_rows,
            )
            if pixel_count == 0:
                continue
            spectra[i] = spectrum
        
        logger.info(f"提取完成: {n_regions}个区域, {n_bands}个波段")
        return spectra
