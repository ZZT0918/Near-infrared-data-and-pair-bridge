"""图像分割"""
import numpy as np
from scipy import ndimage
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class Segmenter:
    """阈值分割、形态学操作、连通域分析"""
    
    def __init__(self, threshold_method="otsu", fixed_threshold=0.3,
                 open_kernel=3, close_kernel=5, fill_holes=True,
                 distance_threshold=0.5):
        self.threshold_method = threshold_method
        self.fixed_threshold = fixed_threshold
        self.open_kernel = open_kernel
        self.close_kernel = close_kernel
        self.fill_holes = fill_holes
        self.distance_threshold = distance_threshold
    
    def segment(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        执行分割
        返回: (binary_mask, labeled_regions)
        """
        # 归一化到0-1
        img = image.astype(np.float64)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        
        # 阈值分割
        binary = self._threshold(img)
        
        # 形态学操作
        binary = self._morphology(binary)
        
        # 填孔
        if self.fill_holes:
            binary = ndimage.binary_fill_holes(binary)
        
        # 连通域标记
        labeled, n_objects = ndimage.label(binary)
        
        logger.info(f"分割完成: 检测到{n_objects}个连通域")
        return binary.astype(np.uint8), labeled
    
    def _threshold(self, img: np.ndarray) -> np.ndarray:
        """阈值处理"""
        if self.threshold_method == "otsu":
            threshold = self._otsu_threshold(img)
        elif self.threshold_method == "fixed":
            threshold = self.fixed_threshold
        elif self.threshold_method == "adaptive":
            return self._adaptive_threshold(img)
        else:
            threshold = self._otsu_threshold(img)
        
        return (img > threshold).astype(np.uint8)
    
    def _otsu_threshold(self, img: np.ndarray) -> float:
        """Otsu阈值"""
        hist, bin_edges = np.histogram(img.ravel(), bins=256, range=(0, 1))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        total = hist.sum()
        if total == 0:
            return 0.5
        
        sum_total = (hist * bin_centers).sum()
        sum_bg = 0.0
        weight_bg = 0.0
        max_variance = 0.0
        threshold = 0.5
        
        for i in range(256):
            weight_bg += hist[i]
            if weight_bg == 0:
                continue
            weight_fg = total - weight_bg
            if weight_fg == 0:
                break
            
            sum_bg += hist[i] * bin_centers[i]
            mean_bg = sum_bg / weight_bg
            mean_fg = (sum_total - sum_bg) / weight_fg
            
            variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
            if variance > max_variance:
                max_variance = variance
                threshold = bin_centers[i]
        
        return threshold
    
    def _adaptive_threshold(self, img: np.ndarray) -> np.ndarray:
        """自适应阈值"""
        # 使用局部均值
        kernel_size = 51
        local_mean = ndimage.uniform_filter(img, size=kernel_size)
        return (img > local_mean - 0.05).astype(np.uint8)
    
    def _morphology(self, binary: np.ndarray) -> np.ndarray:
        """形态学操作"""
        # 开运算去噪
        if self.open_kernel > 0:
            struct = np.ones((self.open_kernel, self.open_kernel))
            binary = ndimage.binary_opening(binary, structure=struct)
        
        # 闭运算填补
        if self.close_kernel > 0:
            struct = np.ones((self.close_kernel, self.close_kernel))
            binary = ndimage.binary_closing(binary, structure=struct)
        
        return binary.astype(np.uint8)
    
    def watershed_segment(self, binary: np.ndarray) -> np.ndarray:
        """基于距离变换的watershed分割"""
        distance = ndimage.distance_transform_edt(binary)
        
        # 找局部极大值作为种子
        threshold = self.distance_threshold * distance.max()
        markers = (distance > threshold).astype(np.int32)
        markers, _ = ndimage.label(markers)
        
        # 简化版watershed（使用标记扩展）
        labeled = ndimage.watershed_ift(
            (255 - (distance / distance.max() * 255)).astype(np.uint8),
            markers
        )
        
        # 只保留在binary内的区域
        labeled = labeled * binary
        
        return labeled
