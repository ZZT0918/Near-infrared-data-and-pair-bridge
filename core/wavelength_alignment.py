"""波长对齐工具 - 支持跨仪器光谱数据对齐"""
import numpy as np
from scipy.interpolate import interp1d
import logging

logger = logging.getLogger(__name__)


class WavelengthAligner:
    """波长对齐器 - 使用插值将不同仪器的波长对齐到参考波长"""

    def __init__(self, reference_wavelengths: list):
        """
        初始化对齐器

        Args:
            reference_wavelengths: 参考波长列表（训练模型使用的波长）
        """
        self.reference_wavelengths = np.array(reference_wavelengths, dtype=np.float64)
        self.wl_min = self.reference_wavelengths.min()
        self.wl_max = self.reference_wavelengths.max()

    def align(self, X: np.ndarray, target_wavelengths: list,
              method='linear', fill_value='extrapolate') -> np.ndarray:
        """
        将目标波长的光谱数据对齐到参考波长

        Args:
            X: 光谱数据矩阵 (n_samples, n_target_wavelengths)
            target_wavelengths: 目标数据的波长列表
            method: 插值方法 ('linear', 'cubic', 'nearest')
            fill_value: 超出范围的填充方式

        Returns:
            对齐后的光谱数据 (n_samples, n_reference_wavelengths)
        """
        target_wl = np.array(target_wavelengths, dtype=np.float64)

        # 检查波长范围是否基本一致
        target_min = target_wl.min()
        target_max = target_wl.max()

        # 如果波长完全相同（长度和数值都相同），直接返回
        if len(target_wl) == len(self.reference_wavelengths) and np.allclose(target_wl, self.reference_wavelengths):
            logger.info("波长完全匹配，无需对齐")
            return X.copy()

        # 检查波长范围覆盖度
        overlap_ratio = self._calculate_overlap(target_min, target_max)
        if overlap_ratio < 0.8:
            logger.warning(
                f"波长范围覆盖度较低 ({overlap_ratio:.2%}): "
                f"参考[{self.wl_min:.2f}-{self.wl_max:.2f}] vs "
                f"目标[{target_min:.2f}-{target_max:.2f}]"
            )

        # 对每个样本进行插值
        aligned_X = np.zeros((X.shape[0], len(self.reference_wavelengths)), dtype=np.float64)

        for i in range(X.shape[0]):
            # 创建插值函数
            f = interp1d(target_wl, X[i], kind=method,
                        fill_value=fill_value, bounds_error=False)
            # 插值到参考波长
            aligned_X[i] = f(self.reference_wavelengths)

        logger.info(
            f"波长对齐完成: {len(target_wl)}波段 → {len(self.reference_wavelengths)}波段 "
            f"(方法: {method})"
        )

        return aligned_X

    def _calculate_overlap(self, target_min: float, target_max: float) -> float:
        """计算波长范围重叠比例"""
        overlap_min = max(self.wl_min, target_min)
        overlap_max = min(self.wl_max, target_max)

        if overlap_max <= overlap_min:
            return 0.0

        overlap_range = overlap_max - overlap_min
        reference_range = self.wl_max - self.wl_min

        return overlap_range / reference_range if reference_range > 0 else 0.0

    def check_compatibility(self, target_wavelengths: list,
                          min_overlap: float = 0.8) -> tuple:
        """
        检查目标波长是否与参考波长兼容

        Args:
            target_wavelengths: 目标波长列表
            min_overlap: 最小重叠比例阈值

        Returns:
            (is_compatible, overlap_ratio, message)
        """
        target_wl = np.array(target_wavelengths, dtype=np.float64)
        target_min = target_wl.min()
        target_max = target_wl.max()

        overlap_ratio = self._calculate_overlap(target_min, target_max)

        if overlap_ratio < min_overlap:
            msg = (
                f"波长范围重叠不足 ({overlap_ratio:.2%} < {min_overlap:.2%}): "
                f"参考[{self.wl_min:.2f}-{self.wl_max:.2f}] vs "
                f"目标[{target_min:.2f}-{target_max:.2f}]"
            )
            return False, overlap_ratio, msg

        return True, overlap_ratio, f"波长兼容 (重叠度: {overlap_ratio:.2%})"

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "reference_wavelengths": self.reference_wavelengths.tolist(),
            "wl_min": float(self.wl_min),
            "wl_max": float(self.wl_max),
        }

    @classmethod
    def from_dict(cls, data: dict):
        """从字典反序列化"""
        return cls(data["reference_wavelengths"])


def align_spectra_auto(X_source: np.ndarray, source_wavelengths: list,
                       X_target: np.ndarray, target_wavelengths: list,
                       method='linear') -> tuple:
    """
    自动对齐源域和目标域光谱数据到公共波长

    如果波长不同，选择波长范围更小的作为参考（更保守）

    Args:
        X_source: 源域光谱数据
        source_wavelengths: 源域波长
        X_target: 目标域光谱数据
        target_wavelengths: 目标域波长
        method: 插值方法

    Returns:
        (X_source_aligned, X_target_aligned, common_wavelengths)
    """
    source_wl = np.array(source_wavelengths, dtype=np.float64)
    target_wl = np.array(target_wavelengths, dtype=np.float64)

    # 如果波长完全相同（长度和数值都相同），直接返回
    if len(source_wl) == len(target_wl) and np.allclose(source_wl, target_wl):
        return X_source.copy(), X_target.copy(), source_wavelengths

    # 选择波长范围：取交集范围
    common_min = max(source_wl.min(), target_wl.min())
    common_max = min(source_wl.max(), target_wl.max())

    # 使用源域波长作为参考，但限制在交集范围内
    common_wavelengths = source_wl[(source_wl >= common_min) & (source_wl <= common_max)]

    if len(common_wavelengths) < 10:
        raise ValueError(
            f"波长交集过少 ({len(common_wavelengths)}个): "
            f"源域[{source_wl.min():.2f}-{source_wl.max():.2f}] vs "
            f"目标[{target_wl.min():.2f}-{target_wl.max():.2f}]"
        )

    # 创建对齐器
    aligner = WavelengthAligner(common_wavelengths.tolist())

    # 对齐源域和目标域 - 确保传入 list
    X_source_aligned = aligner.align(X_source, list(source_wavelengths), method=method)
    X_target_aligned = aligner.align(X_target, list(target_wavelengths), method=method)

    logger.info(
        f"自动对齐完成: 源域{len(source_wl)}波段, 目标{len(target_wl)}波段 → "
        f"公共{len(common_wavelengths)}波段 [{common_min:.2f}-{common_max:.2f}]"
    )

    return X_source_aligned, X_target_aligned, common_wavelengths.tolist()
