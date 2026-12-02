"""区域排序 - 抗旋转，从上到下从左到右编号"""
import numpy as np
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class RegionSorter:
    """按行列规则排序区域（自动校正旋转）
    
    核心思路：
    1. 已知每行固定N个样品（items_per_row）
    2. 找到网格行方向（近似水平方向）
    3. 沿垂直于行方向投影 → 分行
    4. 行内按平行于行方向投影 → 排序
    
    角度检测方法：尝试一系列候选角度，选择使行内方差最小的角度。
    """
    
    def __init__(self, items_per_row: int = 10, allow_gaps: bool = False):
        self.items_per_row = items_per_row
        self.allow_gaps = allow_gaps
    
    def sort(self, region_props: List[Dict]) -> List[Dict]:
        if not region_props:
            return []
        
        n = len(region_props)
        if n == 1:
            prop = region_props[0].copy()
            prop["sorted_id"] = 1
            return [prop]
        
        # 提取质心 (y, x)
        centroids = np.array([[p["centroid"][0], p["centroid"][1]] for p in region_props])
        
        if self.allow_gaps:
            # 有空缺时不能按固定数量硬切行，改为按实际行间距分组。
            best_angle = self._find_best_gap_aware_angle(centroids)
            sorted_indices = self._project_and_sort_with_gaps(centroids, best_angle)
        else:
            # 检测最优角度
            best_angle = self._find_best_angle(centroids)
            
            # 用最优角度做投影排序
            sorted_indices = self._project_and_sort(centroids, best_angle)
        
        # 重建props
        sorted_props = []
        for new_id, orig_idx in enumerate(sorted_indices, 1):
            prop = region_props[orig_idx].copy()
            prop["sorted_id"] = new_id
            sorted_props.append(prop)
        
        mode = "允许空缺位" if self.allow_gaps else "固定每行数量"
        logger.info(f"排序完成: {len(sorted_props)}个区域, "
                    f"{mode}, 每行最多{self.items_per_row}个, "
                    f"网格旋转角≈{best_angle:.1f}°")
        return sorted_props

    def _find_best_gap_aware_angle(self, centroids: np.ndarray) -> float:
        """在允许空缺位时，用实际行间距寻找最佳网格角度。"""
        xs = centroids[:, 1]
        ys = centroids[:, 0]
        gap_threshold = self._estimate_row_gap_threshold(centroids)
        expected_rows = max(1, int(np.ceil(len(centroids) / self.items_per_row)))

        best_angle = 0.0
        best_score = float("inf")

        for angle_deg in np.arange(-45, 46, 2):
            score = self._score_gap_aware_angle(
                xs, ys, angle_deg, gap_threshold, expected_rows
            )
            if score < best_score:
                best_score = score
                best_angle = angle_deg

        fine_start = best_angle - 3
        fine_end = best_angle + 3
        for angle_deg in np.arange(fine_start, fine_end + 0.1, 0.25):
            score = self._score_gap_aware_angle(
                xs, ys, angle_deg, gap_threshold, expected_rows
            )
            if score < best_score:
                best_score = score
                best_angle = angle_deg

        return best_angle

    @staticmethod
    def _estimate_row_gap_threshold(centroids: np.ndarray) -> float:
        """用最近邻间距估计行间切分阈值。"""
        if len(centroids) < 2:
            return float("inf")

        deltas = centroids[:, None, :] - centroids[None, :, :]
        distances = np.sqrt(np.sum(deltas * deltas, axis=2))
        np.fill_diagonal(distances, np.inf)
        nearest_distances = np.min(distances, axis=1)
        pitch = float(np.median(nearest_distances))
        span = float(np.ptp(centroids, axis=0).max())

        # 最近邻通常是同一行/列内的相邻点，半间距可把真实行间隔分开。
        return max(pitch * 0.5, span * 0.002, 1e-6)

    def _score_gap_aware_angle(self, xs: np.ndarray, ys: np.ndarray,
                               angle_deg: float, gap_threshold: float,
                               expected_rows: int) -> float:
        """评估角度：同组投影应尽量紧凑，且行数不能少于理论下限。"""
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        row_proj = -xs * sin_a + ys * cos_a
        order = np.argsort(row_proj)
        values = row_proj[order]
        groups = self._split_projected_rows(values, gap_threshold)

        row_count = len(groups)
        variance = 0.0
        oversized = 0
        for start, end in groups:
            size = end - start
            if size > 1:
                variance += float(np.var(values[start:end]))
            if size > self.items_per_row:
                oversized += size - self.items_per_row

        pitch = max(gap_threshold * 2.0, 1e-6)
        row_count_penalty = (max(0, expected_rows - row_count) ** 2) * pitch * pitch
        oversized_penalty = oversized * pitch * pitch * 10.0

        # 略微惩罚无必要的碎片行，避免错误角度把一行拆成多行。
        fragment_penalty = max(0, row_count - expected_rows) * pitch * pitch * 0.02
        return variance + row_count_penalty + oversized_penalty + fragment_penalty

    @staticmethod
    def _split_projected_rows(values: np.ndarray,
                              gap_threshold: float) -> List[tuple]:
        """按投影方向上的大间隔切分实际行。"""
        if len(values) == 0:
            return []

        groups = []
        start = 0
        for i in range(1, len(values)):
            if values[i] - values[i - 1] > gap_threshold:
                groups.append((start, i))
                start = i
        groups.append((start, len(values)))
        return groups

    def _project_and_sort_with_gaps(self, centroids: np.ndarray,
                                    angle_deg: float) -> List[int]:
        """按实际行间距分组，行内从左到右排序。"""
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        xs = centroids[:, 1]
        ys = centroids[:, 0]
        row_proj = -xs * sin_a + ys * cos_a
        col_proj = xs * cos_a + ys * sin_a

        gap_threshold = self._estimate_row_gap_threshold(centroids)
        order_by_row = np.argsort(row_proj)
        sorted_row_proj = row_proj[order_by_row]
        groups = self._split_projected_rows(sorted_row_proj, gap_threshold)

        result = []
        for start, end in groups:
            row_indices = order_by_row[start:end]
            row_parts = self._limit_oversized_row(row_indices, row_proj, gap_threshold)
            for part in row_parts:
                row_sorted = sorted(part, key=lambda idx: col_proj[idx])
                result.extend(int(idx) for idx in row_sorted)

        return result

    def _limit_oversized_row(self, row_indices: np.ndarray,
                             row_proj: np.ndarray,
                             gap_threshold: float) -> List[np.ndarray]:
        """兜底拆分意外合并的行，保证任何实际行不超过设定数量。"""
        if len(row_indices) <= self.items_per_row:
            return [row_indices]

        ordered = row_indices[np.argsort(row_proj[row_indices])]
        values = row_proj[ordered]
        local_groups = self._split_projected_rows(values, gap_threshold)

        parts = []
        for start, end in local_groups:
            part = ordered[start:end]
            if len(part) <= self.items_per_row:
                parts.append(part)
                continue

            # 没有明显间隔时，按最大内部间隔递归拆开。
            split_at = int(np.argmax(np.diff(row_proj[part]))) + 1
            parts.extend(self._limit_oversized_row(
                part[:split_at], row_proj, gap_threshold
            ))
            parts.extend(self._limit_oversized_row(
                part[split_at:], row_proj, gap_threshold
            ))
        return parts
    
    def _find_best_angle(self, centroids: np.ndarray) -> float:
        """
        暴力搜索最优角度：尝试-45°到+45°，步长0.5°。
        对每个角度，按垂直于行方向投影排序后，将点每items_per_row个分一行，
        计算行内垂直方向方差之和。最优角度使行内方差最小（同一行的点投影值应一致）。
        """
        n = len(centroids)
        items = self.items_per_row
        n_rows = max(1, round(n / items))  # 预估行数
        
        xs = centroids[:, 1]
        ys = centroids[:, 0]
        
        best_angle = 0.0
        best_score = float('inf')
        
        # 粗搜：-45到45，步长2度
        for angle_deg in np.arange(-45, 46, 2):
            score = self._score_angle(xs, ys, angle_deg, items)
            if score < best_score:
                best_score = score
                best_angle = angle_deg
        
        # 精搜：在粗搜结果附近 ±3°，步长0.25°
        fine_start = best_angle - 3
        fine_end = best_angle + 3
        for angle_deg in np.arange(fine_start, fine_end + 0.1, 0.25):
            score = self._score_angle(xs, ys, angle_deg, items)
            if score < best_score:
                best_score = score
                best_angle = angle_deg
        
        return best_angle
    
    def _score_angle(self, xs: np.ndarray, ys: np.ndarray, 
                     angle_deg: float, items_per_row: int) -> float:
        """
        评估某个角度的好坏。
        将点投影到垂直于行方向的轴（row_proj），按此排序后每items_per_row个一组，
        计算每组内row_proj的方差之和。越小=行越整齐。
        """
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # row_proj: 垂直于行方向的投影（区分不同行）
        row_proj = -xs * sin_a + ys * cos_a
        
        # 按row_proj排序
        order = np.argsort(row_proj)
        sorted_row_proj = row_proj[order]
        
        # 每items_per_row个一行，计算行内方差
        n = len(xs)
        total_var = 0.0
        for i in range(0, n, items_per_row):
            group = sorted_row_proj[i:i+items_per_row]
            if len(group) > 1:
                total_var += np.var(group)
        
        return total_var
    
    def _project_and_sort(self, centroids: np.ndarray, angle_deg: float) -> List[int]:
        """用给定角度投影，分行排序"""
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        xs = centroids[:, 1]
        ys = centroids[:, 0]
        
        # row_proj: 垂直行方向 (区分行)
        # col_proj: 平行行方向 (行内排序)
        row_proj = -xs * sin_a + ys * cos_a
        col_proj = xs * cos_a + ys * sin_a
        
        # 按row_proj排序 → 每items_per_row个自然是一行
        order_by_row = np.argsort(row_proj)
        
        # 分行
        n = len(centroids)
        result = []
        for i in range(0, n, self.items_per_row):
            row_indices = order_by_row[i:i+self.items_per_row]
            # 行内按col_proj排序(从左到右)
            row_sorted = sorted(row_indices, key=lambda idx: col_proj[idx])
            result.extend(row_sorted)
        
        return result
