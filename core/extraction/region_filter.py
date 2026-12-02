"""区域筛选"""
import numpy as np
from scipy import ndimage
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class RegionFilter:
    """筛选候选区域"""
    
    def __init__(self, min_area=100, max_area=50000, remove_edge=True):
        self.min_area = min_area
        self.max_area = max_area
        self.remove_edge = remove_edge
    
    def filter_regions(self, labeled: np.ndarray) -> tuple:
        """
        筛选区域
        返回: (filtered_labeled, region_props)
        """
        n_regions = labeled.max()
        h, w = labeled.shape
        
        valid_regions = []
        region_props = []
        
        for region_id in range(1, n_regions + 1):
            mask = (labeled == region_id)
            area = mask.sum()
            
            # 面积筛选
            if area < self.min_area or area > self.max_area:
                continue
            
            # 边缘筛选
            if self.remove_edge:
                rows, cols = np.where(mask)
                if (rows.min() <= 1 or rows.max() >= h - 2 or
                    cols.min() <= 1 or cols.max() >= w - 2):
                    continue
            
            # 计算属性
            rows, cols = np.where(mask)
            centroid_y = rows.mean()
            centroid_x = cols.mean()
            bbox = (rows.min(), cols.min(), rows.max(), cols.max())
            
            valid_regions.append(region_id)
            region_props.append({
                "id": region_id,
                "area": int(area),
                "centroid": (float(centroid_y), float(centroid_x)),
                "bbox": bbox
            })
        
        # 创建新的标记图，并更新props中的id为新编号
        filtered = np.zeros_like(labeled)
        for new_id, old_id in enumerate(valid_regions, 1):
            filtered[labeled == old_id] = new_id

        # 更新region_props中的id为filtered标记图中的新编号
        for i, prop in enumerate(region_props):
            prop["id"] = i + 1  # 与filtered中的编号一致

        logger.info(f"区域筛选: {n_regions}个 -> {len(valid_regions)}个有效区域")
        return filtered, region_props
